"""Lifecycle policy tests; no persistence, workers, model imports or training."""
from __future__ import annotations

import unittest

from workbench.contracts import TaskState
from workbench.task_state import InvalidTransition, TERMINAL_STATES, require_transition


class TaskStateTests(unittest.TestCase):
    def test_all_nine_state_pairs_follow_architecture_edges(self):
        # Independent acceptance table from the architecture's labelled edges.
        # The test never reads the implementation's transition mapping.
        allowed = {
            ("CREATED", "PREFLIGHT"), ("CREATED", "CANCELLED"),
            ("PREFLIGHT", "QUEUED"), ("PREFLIGHT", "FAILED"), ("PREFLIGHT", "CANCELLED"),
            ("QUEUED", "PREFLIGHT"), ("QUEUED", "RUNNING"), ("QUEUED", "FAILED"), ("QUEUED", "CANCELLED"),
            ("RUNNING", "FINALIZING"),
            ("FINALIZING", "COMPLETED"), ("FINALIZING", "FAILED"),
            ("FINALIZING", "CANCELLED"), ("FINALIZING", "INTERRUPTED"),
        }
        self.assertEqual(len(TaskState), 9)
        for current in TaskState:
            for target in TaskState:
                with self.subTest(current=current.value, target=target.value):
                    if (current.value, target.value) in allowed:
                        self.assertIsNone(require_transition(current, target))
                    else:
                        with self.assertRaises(InvalidTransition):
                            require_transition(current, target)

    def test_submission_and_changed_inputs_can_reenter_preflight(self):
        journey = ["CREATED", "PREFLIGHT", "QUEUED", "PREFLIGHT", "QUEUED", "RUNNING", "FINALIZING", "COMPLETED"]
        for current, target in zip(journey, journey[1:]):
            self.assertIsNone(require_transition(current, target))
        with self.assertRaises(InvalidTransition):
            require_transition("CREATED", "RUNNING")

    def test_running_never_jumps_directly_to_any_terminal_outcome(self):
        self.assertEqual({state.value for state in TERMINAL_STATES},
                         {"COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"})
        for outcome in TERMINAL_STATES:
            with self.subTest(outcome=outcome):
                with self.assertRaises(InvalidTransition):
                    require_transition(TaskState.RUNNING, outcome)
                self.assertIsNone(require_transition(TaskState.FINALIZING, outcome))

    def test_terminal_retry_requires_a_new_task_instead_of_revival(self):
        for outcome in TERMINAL_STATES:
            for target in (TaskState.CREATED, TaskState.PREFLIGHT, TaskState.QUEUED, TaskState.RUNNING):
                with self.subTest(outcome=outcome, target=target), self.assertRaises(InvalidTransition):
                    require_transition(outcome, target)

    def test_repeated_state_is_not_a_new_state_transition(self):
        for state in TaskState:
            with self.subTest(state=state), self.assertRaises(InvalidTransition):
                require_transition(state, state)

    def test_pause_unknown_and_non_string_inputs_are_rejected(self):
        for invalid in ("PAUSED", "stopping", "running", "", "UNKNOWN", None, True, 1, [], {}):
            with self.subTest(invalid=invalid):
                with self.assertRaises(InvalidTransition):
                    require_transition(TaskState.RUNNING, invalid)
                with self.assertRaises(InvalidTransition):
                    require_transition(invalid, TaskState.RUNNING)

    def test_cancellation_before_execution_and_finalization_are_distinct(self):
        for state in (TaskState.CREATED, TaskState.PREFLIGHT, TaskState.QUEUED):
            self.assertIsNone(require_transition(state, TaskState.CANCELLED))
        with self.assertRaises(InvalidTransition):
            require_transition(TaskState.RUNNING, TaskState.CANCELLED)
        self.assertIsNone(require_transition(TaskState.RUNNING, TaskState.FINALIZING))
        self.assertIsNone(require_transition(TaskState.FINALIZING, TaskState.CANCELLED))


if __name__ == "__main__":
    unittest.main()
