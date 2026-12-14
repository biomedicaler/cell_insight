"""Optional local scalar observations; no Workbench, W&B or transport dependency.

The sink has the signature ``sink(event_type, payload)`` (WorkerContext.emit or
EventWriter.append). It must persist locally, never wait for a Web request. A
sink error aborts execution: continuing would conceal a gap in the durable log.
Control is cooperative and local: a receipt proves a Pipeline boundary, never
a Worker control-file acknowledgement or OS process exit.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from collections.abc import Callable, Mapping
from typing import Any
from uuid import UUID


EventSink = Callable[[str, dict[str, Any]], Any]


class ExecutionObservationError(RuntimeError):
    """The local event sink failed; its original exception is retained as cause."""


def _now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class StopRequest:
    request_id: str
    requested_at: str
    save_checkpoint: bool = True
    mode: str = "boundary"

    def __post_init__(self):
        if str(UUID(self.request_id)) != self.request_id:
            raise ValueError("Stop request requires a canonical UUID")
        if datetime.fromisoformat(self.requested_at.replace("Z", "+00:00")).tzinfo is None:
            raise ValueError("Stop request requires a timezone")
        if self.mode != "boundary" or type(self.save_checkpoint) is not bool:
            raise ValueError("Only a boundary stop is supported; force belongs to the OS controller")


@dataclass(frozen=True)
class StopReceipt:
    request_id: str
    requested_at: str
    seen_at: str
    applied_at: str
    boundary: str
    save_checkpoint: bool
    checkpoint_status: str
    checkpoint_path: str | None = None
    checkpoint_artifact_id: str | None = None

    def to_dict(self):
        return asdict(self)


class ExecutionControl:
    """Latch one immutable request; apply only after a consistent boundary.

    Source must be a trusted local callable returning StopRequest or None. It
    must not mutate optimizer/RNG state. P1-12 owns translation to Worker ack
    files and final result; task.progress here is not task.stop_acknowledged.
    """
    def __init__(self, source, sink=None):
        if not callable(source) or (sink is not None and not callable(sink)):
            raise TypeError("Control source and optional sink must be callable")
        self.source, self.sink = source, sink
        self.pending = None
        self.seen_at = None
        self.applied = None
        self.sealed = False

    def _progress(self, stage, **payload):
        if self.sink is not None:
            self.sink("task.progress", {"phase": "stopping", "stage": stage, **payload})

    def poll(self, boundary):
        if self.applied is not None or self.sealed:
            return self.pending if self.applied is not None else None
        request = self.source()
        if request is not None:
            if not isinstance(request, StopRequest):
                raise TypeError("Control source must return StopRequest or None")
            if self.pending is not None and request != self.pending:
                raise ValueError("A pending stop request cannot change")
            if self.pending is None:
                self.pending, self.seen_at = request, _now()
                self._progress("stop_seen", request_id=request.request_id, seen_at=self.seen_at,
                               requested_at=request.requested_at, observed_boundary=boundary)
        return self.pending

    def receipt(self, boundary, checkpoint_status, *, checkpoint_path=None, checkpoint_artifact_id=None):
        if self.pending is None or self.applied is not None or self.sealed:
            raise RuntimeError("No unapplied boundary stop")
        if checkpoint_status not in {"saved", "not_requested", "checkpoint_disabled", "not_started"}:
            raise ValueError("Invalid stop checkpoint status")
        if (checkpoint_status == "saved") != (checkpoint_path is not None and checkpoint_artifact_id is not None):
            raise ValueError("A saved stop needs a complete checkpoint identity")
        return StopReceipt(self.pending.request_id, self.pending.requested_at, self.seen_at, _now(), boundary,
                           self.pending.save_checkpoint, checkpoint_status, checkpoint_path, checkpoint_artifact_id)

    def apply(self, receipt):
        if self.applied is not None or self.pending is None or receipt.request_id != self.pending.request_id:
            raise RuntimeError("Invalid stop application")
        self._progress("stop_applied", **receipt.to_dict())
        self.applied = receipt
        self.sealed = True

    def seal(self):
        """Natural completion won; later requests belong to the outer adapter."""
        if self.pending is not None and self.applied is None:
            raise RuntimeError("Cannot complete with an unapplied stop")
        self.sealed = True


def close_iterator(iterator):
    """Close a known iterator, including PyTorch's nonpersistent workers."""
    shutdown = getattr(iterator, "_shutdown_workers", None)
    close = shutdown if shutdown is not None else getattr(iterator, "close", None)
    if close is not None:
        close()


class TrackedLoader:
    """Retain unfinished iterators for finally cleanup without changing batches.

    In particular a nonpersistent DataLoader does not cache its iterator on the
    loader. An exception traceback can keep it alive after the loop exits.
    Normally exhausted iterators are released without shutting persistent
    workers down between epochs; the original loader remains their owner.
    """
    def __init__(self, loader, active):
        self.loader, self.active = loader, active

    def __len__(self):
        return len(self.loader)

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def __iter__(self):
        iterator = iter(self.loader)
        self.active[id(iterator)] = iterator
        yield from iterator
        self.active.pop(id(iterator), None)


def close_loaders(loaders, iterators=()):
    """Release tracked and cached PyTorch iterators; OS Job proof is separate.

    SeededDataLoader exposes its underlying dataloader. PyTorch has no public
    close API, so this guarded hook is isolated and tested; errors propagate.
    """
    visited, errors = set(), []
    for iterator in list(iterators):
        if id(iterator) in visited:
            continue
        visited.add(id(iterator))
        try:
            close_iterator(iterator)
        except BaseException as error:
            errors.append(error)
    for loader in loaders:
        loader = getattr(loader, "dataloader", loader)
        if loader is None or id(loader) in visited:
            continue
        visited.add(id(loader))
        iterator = getattr(loader, "_iterator", None)
        if iterator is not None and hasattr(iterator, "_shutdown_workers"):
            try:
                if id(iterator) not in visited:
                    close_iterator(iterator)
                    visited.add(id(iterator))
                loader._iterator = None
            except BaseException as error:
                errors.append(error)
    if errors:
        raise RuntimeError("DataLoader cleanup failed") from errors[0]


def batch_samples(batch):
    """Count delivered items, including partial batches, without reading tensors.

    Pipeline CSV batches use image; input and tuple batches support small local
    adapters. Unknown layouts remain unknown, never inferred from configuration.
    """
    if isinstance(batch, Mapping):
        value = batch.get("image", batch.get("input"))
    elif isinstance(batch, (tuple, list)) and batch:
        value = batch[0]
    else:
        return None
    shape = getattr(value, "shape", ())
    return int(shape[0]) if len(shape) else None


class ObservedLoader:
    """Transparent iterable proxy: yields the original batches exactly once."""

    def __init__(self, loader):
        self.loader = loader
        self.batches = 0
        self.samples = 0

    def __len__(self):
        return len(self.loader)

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def __iter__(self):
        for batch in self.loader:
            self.batches += 1
            count = batch_samples(batch)
            self.samples = self.samples + count if self.samples is not None and count is not None else None
            yield batch


class ExecutionObserver:
    """Run-invocation optimizer axis, independent of the legacy callback axis.

    Supported by the Pipeline's ordinary (non-fused) Adam/AdamW/SGD optimizers.
    GradScaler overflow skips optimizer.step, hence the post-hook does not fire.
    A resumed invocation starts at zero: historical checkpoint global_step may
    include skipped updates and cannot serve as an exact optimizer-step offset.
    """

    def __init__(self, sink: EventSink, optimizer, step_frequency: int):
        self.sink = sink
        self.optimizer = optimizer
        self.step_frequency = step_frequency
        self.global_step = 0
        self.epoch = None
        self.total_batches = 0
        self.total_samples = 0
        self.epochs_completed = 0
        self._handle = None

    def attach(self):
        if self.optimizer is None or not hasattr(self.optimizer, "register_step_post_hook"):
            raise ExecutionObservationError("Optimizer does not support execution observations")
        if any(group.get("fused") for group in self.optimizer.param_groups):
            raise ExecutionObservationError("Fused optimizer step counting is not verified")
        self._handle = self.optimizer.register_step_post_hook(self._optimizer_step)

    def close(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def _optimizer_step(self, optimizer, args, kwargs):
        self.global_step += 1

    def emit(self, event_type, payload):
        try:
            self.sink(event_type, payload)
        except Exception as error:
            raise ExecutionObservationError(f"Local execution sink failed for {event_type}") from error

    def progress(self, phase, **values):
        self.emit("task.progress", {"observation_version": 1, "phase": phase,
                  "global_step_scope": "run_invocation", "global_step": self.global_step,
                  "epoch_index": self.epoch, **values})

    def point(self, name, value, *, split, axis, aggregation):
        if value is None:
            status = "UNAVAILABLE"
        elif type(value) not in (int, float):
            raise TypeError(f"Observation {name} must be a Python number or None")
        else:
            value = float(value)
            status = "VALID" if math.isfinite(value) else "NONFINITE"
            if status != "VALID":
                value = None
        return {"series_key": f"{split}/{name}/{axis}/{aggregation}", "name": name,
                "split": split, "axis": axis, "aggregation": aggregation,
                "axis_value": self.global_step if axis == "optimizer_step" else self.epoch if axis == "epoch" else 0,
                "epoch": self.epoch, "global_step": self.global_step,
                "value": value, "value_status": status}

    def metrics(self, points):
        for start in range(0, len(points), 256):
            self.emit("metric.batch", {"metrics": points[start:start + 256]})

    def learning_rates(self):
        return [group["lr"] for group in self.optimizer.param_groups]

    def begin_epoch(self, epoch, pipeline_global_step):
        self.epoch = epoch
        self.batches = 0
        self.samples = 0
        self.window_loss = 0.0
        self.window_batches = 0
        self.progress("training", stage="epoch_start", pipeline_global_step=pipeline_global_step)

    def batch(self, batch, loss):
        self.batches += 1
        self.total_batches += 1
        count = batch_samples(batch)
        self.samples = self.samples + count if self.samples is not None and count is not None else None
        self.total_samples = self.total_samples + count if self.total_samples is not None and count is not None else None
        self.window_loss += loss
        self.window_batches += 1

    def before_update(self):
        self._previous_step = self.global_step
        self._applied_lrs = self.learning_rates()

    def after_update(self, pipeline_global_step):
        updated = self.global_step > self._previous_step
        if updated and self.global_step % self.step_frequency == 0:
            points = [self.point("loss", self.window_loss / self.window_batches,
                      split="train", axis="optimizer_step", aggregation="microbatch_mean")]
            points += [self.point(f"lr/group_{index}", lr, split="optimizer",
                       axis="optimizer_step", aggregation="applied") for index, lr in enumerate(self._applied_lrs)]
            self.metrics(points)
        self.progress("training", stage="optimizer_boundary", optimizer_updated=updated,
                      pipeline_global_step=pipeline_global_step,
                      batches_completed=self.batches, samples_processed=self.samples)
        self.window_loss = 0.0
        self.window_batches = 0

    def validate(self, callback, loader, split):
        observed = ObservedLoader(loader)
        self.progress("validating", stage="start", split=split)
        started = time.perf_counter()
        result = callback(observed, split=split)
        elapsed = time.perf_counter() - started
        points = [self.point(name, value, split=f"{split}_eval", axis="epoch",
                            aggregation="validation_result") for name, value in result.items()]
        points += [self.point(name, value, split=f"{split}_eval", axis="epoch", aggregation="actual")
                   for name, value in (("batches", observed.batches), ("samples", observed.samples), ("wall_seconds", elapsed))]
        self.metrics(points)
        self.progress("validating", stage="finished", split=split,
                      batches_completed=observed.batches, samples_processed=observed.samples)
        return result

    def end_epoch(self, loss_sum, elapsed, pipeline_global_step):
        points = [self.point("loss", loss_sum / self.batches if self.batches else None,
                            split="train", axis="epoch", aggregation="batch_mean")]
        points += [self.point(name, value, split="train", axis="epoch", aggregation="actual")
                   for name, value in (("batches", self.batches), ("samples", self.samples),
                                       ("wall_seconds", elapsed))]
        points += [self.point(f"lr/group_{index}", lr, split="optimizer", axis="epoch", aggregation="next_epoch")
                   for index, lr in enumerate(self.learning_rates())]
        self.metrics(points)
        self.epochs_completed += 1
        self.progress("training", stage="epoch_finished", pipeline_global_step=pipeline_global_step,
                      batches_completed=self.batches, samples_processed=self.samples)

    def training_finished(self, pipeline_global_step, *, cancelled=False):
        self.metrics([self.point(name, value, split="train", axis="summary", aggregation="actual")
                      for name, value in (("optimizer_steps", self.global_step), ("batches", self.total_batches),
                                          ("samples", self.total_samples), ("epochs", self.epochs_completed))])
        self.progress("training", stage="loop_cancelled" if cancelled else "loop_finished", pipeline_global_step=pipeline_global_step)

    def checkpoint_committed(self, commit):
        from uuid import UUID
        manifest = commit["manifest"]
        self.emit("artifact.committed", {"artifact_id": str(UUID(hex=manifest["version"])),
                  "kind": "checkpoint", "logical_name": manifest["entrypoint"], "version": manifest["version"],
                  "path": commit["manifest_path"], "size_bytes": commit["size_bytes"], "sha256": commit["sha256"],
                  "media_type": "application/json", "metadata": {},
                  "bundle_manifest": {"format": manifest["format"]}})
