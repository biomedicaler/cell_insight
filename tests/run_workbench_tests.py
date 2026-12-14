"""Workbench tests, including explicit synthetic CPU training; no GPU or G0 host matrix."""
import importlib.util
from pathlib import Path
import sys
import unittest


def main():
    root = Path(__file__).resolve().parents[1]
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root))
    missing = [name for name in ("fastapi", "starlette", "pydantic", "uvicorn", "httpx", "anyio", "websockets", "yaml", "jsonschema", "psutil")
               if importlib.util.find_spec(name) is None]
    if missing:
        print("Missing optional Workbench test dependencies: " + ", ".join(missing), file=sys.stderr)
        return 2
    suite = unittest.TestSuite()
    # Explicit patterns keep the G0 visible-window/host matrix opt-in. P1-03
    # tests use bounded hidden processes; Windows skips are not OS validation.
    for pattern in ("test_contracts.py", "test_paths.py", "test_app.py",
                    "test_task_state.py", "test_db.py", "test_persistence.py",
                    "test_worker_io.py", "test_processes.py", "test_worker_protocol.py",
                    "test_task_repository.py", "test_reconcile.py", "test_tasks_api.py",
                    "test_task_app.py", "test_supervisor.py", "test_event_replay.py",
                    "test_metrics_logs.py", "test_event_stream.py", "test_event_integration.py",
                    "test_configuration_compat.py", "test_schema_contract.py", "test_configuration_resolution.py",
                    "test_configuration_presets.py", "test_configuration_diff.py", "test_configuration_service.py",
                    "test_preflight.py", "test_artifact_pin.py", "test_training_adapter.py",
                    "test_run_results.py", "test_resume_run.py", "test_workspace_ui_api.py",
                    "test_fault_injection.py", "test_training_workspace.py", "test_release.py"):
        suite.addTests(unittest.defaultTestLoader.discover(str(root / "workbench_tests"), pattern=pattern))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
