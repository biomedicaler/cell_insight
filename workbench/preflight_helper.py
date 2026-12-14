"""Fixed bounded process for explicit Static / Environment Preflight."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

from .configuration.revision import SOURCE_FILES, SOURCE_ROOT
from .input_files import digest

FILES = tuple(dict.fromkeys((*SOURCE_FILES,
    "src/models/registry.py", "src/models/cellpose/model.py", "src/models/unet/model.py",
    "src/dataloader/csv_dataset.py", "src/dataloader/csv_data_manager.py", "tools/validate_dataset.py",
    "src/pipeline/base_pipeline.py", "src/pipeline/unet/unet_pipeline.py", "src/pipeline/cellpose/cellpose_pipeline.py",
    "src/training/execution_hooks.py", "src/training/runner.py", "src/inference/predictor.py",
    "workbench/adapters/training.py", "workbench/worker.py",
    "workbench/contracts.py", "workbench/reconcile.py", "workbench/events.py",
    "src/training/checkpoint_manager.py", "src/training/checkpoint_bundle.py", "src/utils/atomic_files.py", "src/utils/run_record.py", "src/utils/local_paths.py",
    "workbench/catalog.py", "workbench/input_files.py", "workbench/dataset_selection.py",
    "workbench/environment_probe.py", "workbench/preflight_helper.py", "workbench/preflight.py",
    "workbench/input_snapshots.py", "workbench/api/selections.py", "workbench/resume.py", "workbench/resume_validation.py", "workbench/settings.py")))
INPUT_LIMIT, OUTPUT_LIMIT = 1024 * 1024, 24 * 1024 * 1024


def revision():
    return digest({name: hashlib.sha256((SOURCE_ROOT / name).read_bytes()).hexdigest() for name in FILES})


class ProbeUnavailable(RuntimeError):
    def __init__(self, code="PREFLIGHT_HELPER_UNAVAILABLE"):
        self.code = code
        super().__init__(code)


def inspect_request(request):
    from .configuration.resolution import resolve_document
    from .dataset_selection import inspect_datasets
    from .environment_probe import probe_environment
    from .worker_io import utc_now
    resolved = resolve_document(request["configuration"])
    report = {"checked_at": utc_now(), "scope": "static_and_environment_no_model_execution",
              "errors": [], "warnings": [], "unverified": [], "wait_reasons": [], "passed": False}
    result = {"resolution": resolved, "report": report}
    if not resolved["valid"]:
        report["errors"] = resolved["errors"]
        return result
    config = resolved["resolved_config"]
    from .settings import RuntimePolicy, require_input_root
    policy = RuntimePolicy.model_validate(request.get('execution_policy', {}))
    try:
        for value in (config['csv']['data_root'], config['csv']['csv_path'], config['csv']['secondary_csv'],
                      *request.get('trusted_weight_paths', [])):
            if value:
                require_input_root(value, policy.allowed_input_roots)
        for value in (config['model'].get('pretrained_model'), config['model'].get('hiera_checkpoint')):
            if value and policy.allowed_input_roots:
                require_input_root(value, policy.allowed_input_roots)
    except (ValueError, OSError):
        report['errors'].append({'code':'INPUT_ROOT_REJECTED', 'message':'Input must be under an allowed local root.'})
        return result
    try:
        datasets = inspect_datasets(config, allowed_roots=policy.allowed_input_roots, max_rows=policy.max_manifest_rows)
        result["datasets"] = datasets
        report["errors"] += datasets["errors"]
        report["warnings"] += datasets["warnings"]
    except Exception:
        report["errors"].append({"code": "DATASET_INSPECTION_FAILED"})
    try:
        resume = request.get("managed_resume")
        environment = probe_environment(config, request["workspace"], request.get("trusted_weight_paths", []),
                                        **({"managed_resume": True} if resume is not None else {}))
        result["environment"] = environment
        for key in ("errors", "warnings", "unverified", "wait_reasons"):
            report[key] += environment[key]
    except Exception:
        report["errors"].append({"code": "ENVIRONMENT_INSPECTION_FAILED"})
    if request.get("managed_resume"):
        try:
            from .resume_validation import inspect_resume
            result["resume"] = inspect_resume(config, request["workspace"], request["managed_resume"])
            report["scope"] = "static_environment_and_restricted_checkpoint_inspection"
        except Exception as error:
            report["errors"].append({"code": "RESUME_INCOMPATIBLE", "message": str(error)[:1000]})
    report["passed"] = not report["errors"]
    if report["passed"]:
        # Exclude time, available memory/disk and GPU busy hints: these are
        # observations, not stable input identity or reasons to reject a queue.
        fingerprints = {"config_digest": resolved["config_digest"],
            "datasets": [{k: v for k, v in item.items() if k not in {"bytes_base64", "sample_preview"}}
                         for item in datasets["manifests"]],
            "weights": environment["weights"], "python": environment["python"],
            "packages": environment["packages"], "resource": environment["resource"]}
        report["fingerprints"] = fingerprints
        if request.get("managed_resume"):
            fingerprints["resume"] = {"reference": request["managed_resume"], "inspection": result["resume"]}
        report["fingerprint"] = digest(fingerprints)
    return result


class PreflightRunner:
    def __init__(self, timeout=20.0):
        if type(timeout) not in (int, float) or not .1 <= timeout <= 30:
            raise ValueError("Invalid preflight timeout")
        self.timeout = timeout
        self.loaded_revision = revision()
        self.slots = threading.BoundedSemaphore(2)

    def run(self, request):
        if revision() != self.loaded_revision:
            raise ProbeUnavailable("PREFLIGHT_CODE_CHANGED")
        raw = json.dumps({"revision": self.loaded_revision, "request": request}, ensure_ascii=False, allow_nan=False).encode("utf-8")
        if len(raw) > INPUT_LIMIT:
            raise ProbeUnavailable("PREFLIGHT_REQUEST_TOO_LARGE")
        if not self.slots.acquire(blocking=False):
            raise ProbeUnavailable("PREFLIGHT_BUSY")
        try:
            try:
                policy = request.get('execution_policy', {})
                child = subprocess.run([policy.get('python_executable', sys.executable), "-B", "-m", "workbench.preflight_helper"], cwd=SOURCE_ROOT,
                    input=raw, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=policy.get('preflight_timeout_seconds', self.timeout),
                    shell=False, close_fds=True, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                    env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8"))
            except subprocess.TimeoutExpired:
                raise ProbeUnavailable("PREFLIGHT_TIMEOUT") from None
            except OSError:
                raise ProbeUnavailable() from None
            if child.returncode or len(child.stdout) > OUTPUT_LIMIT:
                raise ProbeUnavailable()
            try:
                result = json.loads(child.stdout)
                json.dumps(result, allow_nan=False)
                if result["revision"] != self.loaded_revision or revision() != self.loaded_revision:
                    raise ProbeUnavailable("PREFLIGHT_CODE_CHANGED")
                result = result["result"]
                if type(result["report"]["passed"]) is not bool:
                    raise ValueError()
                return result
            except (ValueError, KeyError, TypeError):
                raise ProbeUnavailable() from None
        finally:
            self.slots.release()


def main():
    watchdog = threading.Timer(45, lambda: os._exit(124))
    watchdog.daemon = True
    watchdog.start()
    try:
        raw = sys.stdin.buffer.read(INPUT_LIMIT + 1)
        if len(raw) > INPUT_LIMIT:
            return 2
        envelope = json.loads(raw)
        expected = revision()
        if envelope["revision"] != expected:
            return 2
        # Existing utilities may print summaries. The wire remains pure JSON.
        with contextlib.redirect_stdout(io.StringIO()):
            result = inspect_request(envelope["request"])
        if revision() != expected:
            return 2
        data = json.dumps({"revision": expected, "result": result}, ensure_ascii=False, allow_nan=False).encode("utf-8")
        if len(data) > OUTPUT_LIMIT:
            return 2
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()
        return 0
    except Exception:
        return 2
    finally:
        watchdog.cancel()


if __name__ == "__main__":
    raise SystemExit(main())
