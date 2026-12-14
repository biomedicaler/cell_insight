"""Task transition topology from architecture section 5.2.

This module only validates an edge in the nine-state lifecycle. A permitted
edge is not proof that its operational prerequisites hold: callers must check
version, launch/stop/exit evidence, and update Task, Run and event atomically.
No state transition here releases a reservation or controls an OS process.
"""
from __future__ import annotations

from .contracts import TaskState


class InvalidTransition(ValueError):
    """An unknown state or an edge outside the supported task lifecycle."""


TERMINAL_STATES = frozenset({
    TaskState.COMPLETED, TaskState.FAILED, TaskState.CANCELLED, TaskState.INTERRUPTED,
})

_ALLOWED = {
    TaskState.CREATED: frozenset({TaskState.PREFLIGHT, TaskState.CANCELLED}),
    TaskState.PREFLIGHT: frozenset({TaskState.QUEUED, TaskState.FAILED, TaskState.CANCELLED}),
    TaskState.QUEUED: frozenset({TaskState.PREFLIGHT, TaskState.RUNNING, TaskState.FAILED, TaskState.CANCELLED}),
    TaskState.RUNNING: frozenset({TaskState.FINALIZING}),
    TaskState.FINALIZING: TERMINAL_STATES,
}


def _state(value: TaskState | str) -> TaskState:
    if not isinstance(value, (TaskState, str)):
        raise InvalidTransition("Task state must be a TaskState or string")
    try:
        return TaskState(value)
    except ValueError:
        raise InvalidTransition("Unknown task state") from None


def require_transition(current: TaskState | str, target: TaskState | str) -> None:
    """Accept a legal edge or raise InvalidTransition, without side effects.

    Self-transitions are not lifecycle transitions. Idempotent request retries
    and same-state metadata updates need their own repository operations; they
    must not manufacture another state-change event by passing this guard.
    Retry/resume after a terminal outcome creates a new Task/Run.
    """
    previous, following = _state(current), _state(target)
    if following not in _ALLOWED.get(previous, frozenset()):
        raise InvalidTransition(f"Task transition {previous.value} -> {following.value} is not allowed")
