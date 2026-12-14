"""Preparation service and bounded asynchronous Supervisor preflight adapter."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import time

from .configuration.service import ConfigurationError, ConfigurationService
from .contracts import ResourceRequest
from .db import DEFAULT_EXPERIMENT_ID
from .input_files import digest
from .input_snapshots import SnapshotStore
from .paths import WorkspacePaths
from .preflight_helper import PreflightRunner, ProbeUnavailable
from .repository import Conflict, TrainSubmission
from .worker_io import utc_now


def failure(code):
    return {"passed": False, "checked_at": utc_now(), "scope": "static_and_environment_no_model_execution",
            "errors": [{"code": code}], "warnings": [], "unverified": [{"code": "CHECK_INCOMPLETE"}], "wait_reasons": []}


class PreflightService:
    def __init__(self, workspace, *, configuration=None, runner=None, gate=None, settings=None):
        self.paths = workspace if isinstance(workspace, WorkspacePaths) else WorkspacePaths(workspace)
        self.configuration = configuration or ConfigurationService(self.paths)
        self.runner = runner or PreflightRunner()
        self.store = SnapshotStore(self.paths)
        self.gate = gate
        self.settings = settings

    def _ready(self):
        if self.gate:
            self.gate()

    def _inspect(self, payload, schema_hash, trusted, resume=None, policy=None):
        request = {"configuration": payload, "workspace": str(self.paths.root), "trusted_weight_paths": trusted}
        if policy is not None:
            request['execution_policy'] = policy['values']
        if resume is not None:
            request["managed_resume"] = resume
        result = self.runner.run(request)
        report = result["report"]
        report.update(schema_hash=schema_hash, preflight_revision=self.runner.loaded_revision)
        if report["passed"]:
            report["fingerprints"].update(schema_hash=schema_hash, preflight_revision=self.runner.loaded_revision)
            report["fingerprint"] = digest(report["fingerprints"])
        return result

    def prepare(self, request, *, trusted_weight_paths=(), persist=False, resume=None, retry=None):
        self._ready()
        if request.get("mode", "train") != "train":
            raise ValueError("Training preflight requires train mode")
        # Reuse the P1-07 single-source/schema boundary; helper itself calls the
        # same authoritative Python resolver, without a second merge engine.
        payload, schema, source = self.configuration._prepare(request)
        policy = self.settings.snapshot() if self.settings is not None else None
        try:
            result = self._inspect(payload, schema["schema_hash"], list(trusted_weight_paths), resume, policy)
        except ProbeUnavailable as error:
            return {"preparation_id": None, "report": failure(error.code)}
        self.configuration._ready()
        record = {"schema_version": 1, "configuration": payload, "schema_hash": schema["schema_hash"],
                  "source_revision": schema["pipeline_revision"], "preset": source,
                  "trusted_weight_paths": list(trusted_weight_paths), "result": result}
        if policy is not None:
            record['execution_policy'] = policy
        if retry is not None:
            record['retry'] = retry
        if resume is not None:
            record["resume"] = deepcopy(resume)
        if persist and result["report"]["passed"]:
            record = self.store.save(record)
        return self.public(record)

    @staticmethod
    def public(record):
        result = deepcopy(record["result"])
        for manifest in result.get("datasets", {}).get("manifests", []):
            manifest.pop("bytes_base64", None)
        return {"preparation_id": record.get("id"), 'execution_policy': record.get('execution_policy'), **result}

    def get(self, identifier):
        self._ready()
        return self.public(self.store.get(identifier))

    def submission(self, identifier, *, experiment_id=DEFAULT_EXPERIMENT_ID, priority=0):
        self._ready()
        record = self.store.get(identifier)
        result, resolution = record["result"], record["result"]["resolution"]
        extra = {}
        if record.get("resume"):
            extra = {"parent_run_id": record["resume"]["parent_run_id"], "resume_artifact_id": record["resume"]["artifact_id"]}
        elif record.get('retry'):
            extra = {'parent_run_id': record['retry']['parent_run_id']}
        snapshot = {"preparation_id": identifier, "fingerprint": result["report"]["fingerprint"],
                    "manifests": result["datasets"]["manifests"], "weights": result["environment"]["weights"],
                    "environment": result["environment"]}
        if record.get("resume"):
            snapshot["resume"] = record["resume"]
        if record.get('retry'):
            snapshot['retry'] = record['retry']
        if record.get('execution_policy') is not None:
            snapshot['execution_policy'] = record['execution_policy']
        return TrainSubmission(experiment_id=experiment_id, priority=priority, **extra,
            model_name=record["configuration"]["model_name"], pipeline_type=resolution["resolved_config"]["pipeline"]["type"],
            input_config=record["configuration"], resolved_config=resolution["resolved_config"],
            provenance={"fields": resolution["provenance"], "input": resolution["input_provenance"], "preset": record["preset"]},
            input_snapshot=snapshot,
            schema_hash=record["schema_hash"], config_digest=resolution["config_digest"], source_revision=record["source_revision"],
            resource=ResourceRequest(**result["environment"]["resource"]))

    def check_submission(self, payload):
        try:
            identifier = payload["input_snapshot"]["preparation_id"]
            record = self.store.get(identifier)
            expected = self.submission(identifier, experiment_id=payload["experiment_id"], priority=payload["priority"]).model_dump(mode="json")
            if any(payload.get(key) != value for key, value in expected.items()):
                return failure("FROZEN_SUBMISSION_MISMATCH")
            schema = self.configuration.schema(payload["model_name"], "train")
            if record["schema_hash"] != schema["schema_hash"]:
                return failure("SCHEMA_CHANGED")
            if record.get("resume"):
                from .resume import check_reference
                from .db import Database
                check_reference(Database(self.paths), record["resume"])
            current = self._inspect(record["configuration"], record["schema_hash"], record["trusted_weight_paths"], record.get("resume"), record.get('execution_policy'))
            report = current["report"]
            if report["passed"] and report["fingerprint"] != record["result"]["report"]["fingerprint"]:
                report["passed"] = False
                report["errors"].append({"code": "FROZEN_INPUTS_CHANGED"})
            return report
        except ProbeUnavailable as error:
            return failure(error.code)
        except (KeyError, ValueError, OSError, TypeError, ConfigurationError, Conflict):
            return failure("PREPARATION_MISSING_OR_INVALID")


class PreflightPending(RuntimeError):
    pass


class BackgroundPreflight:
    """Actor polls results; no helper/CSV/CUDA operation blocks its stop queue.

    Stage-specific keys force a new observation at submit and dispatch. A short
    cache avoids continuous disk scans while tasks wait for a resource.
    """
    execution_enabled = True  # Fixed adapters; managed resume requires a verified pin.

    def __init__(self, service):
        self.service = service
        self.pool = None
        self.pending = {}
        self.completed = {}

    def poll(self, key, payload):
        now = time.monotonic()
        for completed_key, future in list(self.pending.items()):
            if future.done():
                self.pending.pop(completed_key)
                try:
                    result = future.result()
                except Exception:
                    result = failure("PREFLIGHT_ERROR")
                if any(item.get("code") == "PREFLIGHT_BUSY" for item in result.get("errors", [])):
                    continue  # Temporary helper capacity is not invalid input.
                self.completed[completed_key] = (now, result)
        for old, (when, _) in list(self.completed.items()):
            if now - when >= 5:
                self.completed.pop(old)
        if key in self.completed:
            return deepcopy(self.completed[key][1])
        future = self.pending.get(key)
        if future is None and len(self.pending) < 2:
            if self.pool is None:
                self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="workbench-preflight")
            self.pending[key] = self.pool.submit(self.service.check_submission, deepcopy(payload))
        raise PreflightPending()

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=False, cancel_futures=True)
