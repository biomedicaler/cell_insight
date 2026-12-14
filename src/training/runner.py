"""Shared synchronous training orchestration; no Web/Worker dependencies.

The caller supplies one authoritative ResolvedConfig. Only the dedicated
Worker adapter supplies control/events; the ordinary CLI keeps its contract.
"""
import logging
from pathlib import Path
import sys
import time

from ..models.registry import ModelRegistry
from ..utils.config import ResolvedConfig, model_settings, resolve_config
from ..utils.run_record import create_run, finish_run, write_record
from ..utils.local_paths import io_path
from .execution_hooks import close_loaders


def setup_logging(config, model_name):
    directory = Path(config["logging"]["log_dir"])
    io_path(directory).mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    root.setLevel(getattr(logging, config["logging"]["level"]))
    for handler in (logging.FileHandler(io_path(directory / "training.log"), encoding="utf-8"),
                    logging.StreamHandler(sys.stdout)):
        handler.setFormatter(formatter)
        root.addHandler(handler)
    return logging.getLogger(f"{model_name}_trainer")


def _unstarted_stop(control, run_dir):
    receipt = control.receipt("runner_initialization", "not_started" if control.pending.save_checkpoint else "not_requested")
    write_record(run_dir, "stop_receipt.json", receipt.to_dict())
    control.apply(receipt)
    return {"outcome": "cancelled", "completion_reason": "boundary_stop", "stop": receipt.to_dict(),
            "epochs_trained": 0, "train_loss_history": [], "val_metrics": []}


def run_training(config, *, command=None, control=None, sink=None, on_run_created=None,
                 run_metadata=None, registry=None, logging_setup=None, force_config=False):
    """Return a durable report after cleanup; propagate all execution failures.

    registry/logging_setup are internal Python seams for CLI compatibility and
    tests, never selectable by configuration or a Worker launch document.
    """
    if not isinstance(config, ResolvedConfig):
        raise TypeError("run_training requires the authoritative ResolvedConfig")
    model_name = config["model"]["name"]
    config = resolve_config(model_name, config, mode="train")  # validates, preserves identity/provenance
    registry = registry or ModelRegistry
    pipeline = run_dir = None
    root = logging.getLogger()
    prior_handlers, prior_level = tuple(root.handlers), root.level
    started = time.perf_counter()
    try:
        try:
            run_dir = create_run(config, "train", command)
            if on_run_created is not None:
                on_run_created(run_dir, config)
            if run_metadata is not None:
                write_record(run_dir, "execution_input.json", run_metadata)
            logger = (logging_setup or setup_logging)(config, model_name)
            if force_config:
                logger.warning("--force_config is deprecated; precedence is always defaults < YAML < CLI")
            logger.info("Run directory: %s", run_dir)
            logger.info("Resolved device=%s, seed=%s, csv=%s, batch=%s, epochs=%s, scheduler_max_epochs=%s",
                config["device"], config["seed"], config["csv"]["csv_path"], config["training"]["batch_size"],
                config["training"]["epochs"], config["lr_scheduler"]["config"]["max_epochs"])
            if control is not None and control.poll("before_pipeline_creation"):
                results = _unstarted_stop(control, run_dir)
            else:
                pipeline = registry.create_pipeline(config["pipeline"]["type"], config)
                pipeline.run_dir = run_dir
                if control is not None:
                    pipeline.set_execution_control(control)
                if sink is not None:
                    pipeline.set_execution_sink(sink)
                if control is None or not control.poll("before_model_creation"):
                    model = registry.create_model(model_name, model_settings(config))
                    # setup_model has its own before/after safe points.
                    pipeline.setup_model(model)
                started = time.perf_counter()
                results = pipeline.train(config)
            training_time = time.perf_counter() - started
            if not isinstance(results, dict) or results.get("success") is False or "error" in results:
                raise RuntimeError("Pipeline returned an invalid or failed training result")
            if results.get("outcome") not in (None, "cancelled"):
                raise RuntimeError("Pipeline returned an unsupported outcome")
            if results.get("outcome") == "cancelled" and (
                    control is None or control.applied is None or results.get("stop") != control.applied.to_dict()):
                raise RuntimeError("Pipeline cancellation lacks its matching applied receipt")
            if control is not None and control.applied is not None and results.get("outcome") != "cancelled":
                raise RuntimeError("Pipeline returned completion after applying a stop")
        finally:
            original = sys.exc_info()[1]
            errors = []
            if pipeline is not None:
                manager = getattr(pipeline, "data_manager", None)
                try:
                    close_loaders([getattr(manager, name, None) for name in ("train_loader", "val_loader", "test_loader")])
                except BaseException as error:
                    errors.append(error)
                tracker = getattr(pipeline, "tracker", None)
                if tracker is not None:
                    try:
                        tracker.finish()
                    except BaseException as error:
                        errors.append(error)
            for handler in list(root.handlers):
                if handler not in prior_handlers:
                    root.removeHandler(handler)
                    for cleanup in (handler.flush, handler.close):
                        try:
                            cleanup()
                        except BaseException as error:
                            errors.append(error)
            root.setLevel(prior_level)
            if errors:
                if original is None:
                    raise RuntimeError("Training runner cleanup failed") from errors[0]
                original.add_note(f"Training runner cleanup failed: {errors[0]}")
        report = {"model_name": model_name, "run_dir": str(run_dir), "training_time": training_time,
                  "config": config, "results": results, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
        write_record(run_dir, "training_results.json", report)
        finish_run(run_dir, outcome=results.get("outcome"), stop=results.get("stop"))
        return report
    except BaseException as error:
        if run_dir is not None:
            try:
                finish_run(run_dir, error)
            except BaseException as record_error:
                error.add_note(f"Failed to persist training failure: {record_error}")
        raise
