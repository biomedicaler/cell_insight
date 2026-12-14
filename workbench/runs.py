"""Bounded, read-only Run evidence and basic Experiment/Run organization."""
import json
import math
from pathlib import Path
from typing import Annotated

from pydantic import Field, StrictBool, StrictStr

from .contracts import Contract, UUIDString, UTCTimestamp
from .repository import NotFound, Repository


class ExperimentInput(Contract):
    name: Annotated[StrictStr, Field(min_length=1, max_length=120)]
    description: Annotated[StrictStr, Field(max_length=4000)] = ""
    tags: Annotated[list[Annotated[StrictStr, Field(min_length=1, max_length=80)]], Field(max_length=32)] = Field(default_factory=list)


class ExperimentUpdate(Contract):
    expected_updated_at: UTCTimestamp
    name: Annotated[StrictStr, Field(min_length=1, max_length=120)] | None = None
    description: Annotated[StrictStr, Field(max_length=4000)] | None = None
    tags: Annotated[list[Annotated[StrictStr, Field(min_length=1, max_length=80)]], Field(max_length=32)] | None = None
    archived: StrictBool | None = None


class RunUpdate(Contract):
    experiment_id: UUIDString | None = None
    archived: StrictBool | None = None


def page(limit, offset):
    if type(limit) is not int or not 1 <= limit <= 500 or type(offset) is not int or offset < 0:
        raise ValueError("Invalid page")


def experiment_value(row):
    value = dict(row)
    value["tags"] = json.loads(value.pop("tags_json"))
    return value


class RunService:
    def __init__(self, database, supervisor, artifacts, gate=None):
        self.database, self.supervisor, self.artifacts, self.gate = database, supervisor, artifacts, gate
        self.repository = Repository(database)

    def ready(self):
        if self.gate:
            self.gate()

    def list(self, *, experiment_id=None, status=None, archived=False, limit=100, offset=0):
        self.ready()
        page(limit, offset)
        filters, values = ["archived_at IS " + ("NOT NULL" if archived else "NULL")], []
        for key, value in (("experiment_id", experiment_id), ("status", status)):
            if value is not None:
                filters.append(key + "=?")
                values.append(value)
        with self.database.read() as connection:
            rows = connection.execute("SELECT id FROM runs WHERE " + " AND ".join(filters) +
                " ORDER BY created_at DESC,id LIMIT ? OFFSET ?", (*values, limit, offset)).fetchall()
            items = [self.repository._run(connection, row[0]) for row in rows]
        return {"items": items, "limit": limit, "offset": offset}

    def _row(self, run_id):
        self.ready()
        with self.database.read() as connection:
            run = self.repository._run(connection, run_id)
            task = connection.execute("SELECT * FROM tasks WHERE run_id=?", (run_id,)).fetchone()
        return run, dict(task) if task else None

    def get(self, run_id):
        run, task = self._row(run_id)
        return {"run": run, "task": self.repository._task_dto(task) if task else None,
                "error": json.loads(task["error_json"]) if task and task["error_json"] else None}

    def _record(self, run, task, name):
        if not run.run_dir or not task or not task["attempt_nonce"]:
            return {"status": "UNBOUND", "data": None, "nonfinite": []}
        try:
            from src.training.checkpoint_bundle import safe_path
            relative = Path(run.run_dir).relative_to(self.database.workspace.root)
            expected = Path("tasks") / task["id"] / "attempts" / task["attempt_nonce"] / "pipeline_runs" / run.pipeline_run_id
            if relative != expected:
                raise ValueError("Run directory is outside its bound attempt")
            self.database.workspace.resolve((relative / name).as_posix(), for_write=True)
            path = safe_path(self.database.workspace.root, (relative / name).as_posix())
            with path.open("rb") as stream:
                raw = stream.read(4 * 1024 * 1024 + 1)
            if len(raw) > 4 * 1024 * 1024:
                return {"status": "TOO_LARGE", "data": None, "nonfinite": []}
            def pairs(items):
                result = {}
                for key, value in items:
                    if key in result:
                        raise ValueError("Duplicate report key")
                    result[key] = value
                return result
            value = json.loads(raw, object_pairs_hook=pairs)
            if not isinstance(value, dict):
                raise ValueError("Run report must be an object")
            notes, nodes = [], 0
            def clean(value, pointer="", depth=0):
                nonlocal nodes
                nodes += 1
                if nodes > 100000 or depth > 48:
                    raise ValueError("Report complexity exceeds limit")
                if isinstance(value, float) and not math.isfinite(value):
                    notes.append({"path": pointer, "value_status": "NONFINITE"})
                    return None
                if isinstance(value, dict):
                    return {key: clean(child, pointer + "/" + key.replace("~", "~0").replace("/", "~1"), depth+1) for key, child in value.items()}
                if isinstance(value, list):
                    return [clean(child, pointer + "/" + str(i), depth+1) for i, child in enumerate(value)]
                return value
            return {"status": "AVAILABLE", "data": clean(value), "nonfinite": notes}
        except FileNotFoundError:
            return {"status": "MISSING", "data": None, "nonfinite": []}
        except (OSError, ValueError, RecursionError, UnicodeError):
            return {"status": "INVALID_OR_UNREADABLE", "data": None, "nonfinite": []}

    def configuration(self, run_id):
        run, task = self._row(run_id)
        return {"input_config": run.input_config, "resolved_config": run.resolved_config,
                "provenance": run.provenance, "input_snapshot": run.input_snapshot,
                "schema_hash": run.schema_hash, "config_digest": run.config_digest,
                "source_revision": run.source_revision, "execution_input": self._record(run, task, "execution_input.json")}

    def result(self, run_id):
        run, task = self._row(run_id)
        local = self._record(run, task, "run.json")
        local_status = (local["data"] or {}).get("status")
        return {"run_id": run.id, "status": run.status, "pipeline_record": local,
                "training_results": self._record(run, task, "training_results.json"),
                "status_disagreement": local_status is not None and str(run.status.value).lower() != local_status,
                "error": json.loads(task["error_json"]) if task and task["error_json"] else None,
                "execution_outcome": task["execution_outcome"] if task else None,
                "exit_code": task["exit_code"] if task else None,
                "parent_run_id": run.parent_run_id, "resume_artifact_id": run.resume_artifact_id,
                "environment": run.environment}

    def environment(self, run_id):
        run, task = self._row(run_id)
        return {"preflight_observation": run.environment, "source_revision": run.source_revision,
                "pipeline_record": self._record(run, task, "run.json")}

    def update(self, run_id, request):
        self.ready()
        return self.supervisor.call("organize_run", run_id=run_id, request=RunUpdate.model_validate(request))

    def list_experiments(self, *, archived=False, limit=100, offset=0):
        self.ready()
        page(limit, offset)
        with self.database.read() as connection:
            rows = connection.execute("SELECT * FROM experiments WHERE archived_at IS " + ("NOT NULL" if archived else "NULL") +
                " ORDER BY created_at,id LIMIT ? OFFSET ?", (limit, offset)).fetchall()
        return {"items": [experiment_value(row) for row in rows], "limit": limit, "offset": offset}

    def get_experiment(self, identifier):
        self.ready()
        with self.database.read() as connection:
            row = connection.execute("SELECT * FROM experiments WHERE id=?", (identifier,)).fetchone()
        if row is None:
            raise NotFound("Experiment not found")
        return experiment_value(row)

    def create_experiment(self, request):
        self.ready()
        return self.supervisor.call("create_experiment", request=ExperimentInput.model_validate(request))

    def update_experiment(self, identifier, request):
        self.ready()
        return self.supervisor.call("update_experiment", identifier=identifier, request=ExperimentUpdate.model_validate(request))
