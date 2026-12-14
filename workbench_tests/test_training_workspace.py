"""G5 production CPU Worker + actual Windows DataLoader spawn/Job cleanup."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch
from uuid import uuid4


@unittest.skipUnless(os.name == 'nt', 'Requires real Windows Job/DataLoader evidence')
class TrainingWorkspaceTests(unittest.TestCase):
    def test_force_stop_cleans_actual_persistent_dataloader_before_releasing_slot(self):
        import psutil
        from workbench_tests.test_training_adapter import TrainingAdapterTests
        from workbench.processes.windows import launch_worker
        from workbench.processes.identity import observe, observe_spawn, inspect
        from workbench.supervisor import Supervisor
        from workbench.preflight import BackgroundPreflight
        from workbench.repository import VersionConflict
        from workbench.worker_io import AttemptFiles

        fixture = TrainingAdapterTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        fixture.authored['training'].update(epochs=200, num_workers=1, persistent_workers=True)
        fixture.authored['checkpoint']['enabled'] = False
        fixture.authored['inference'] = {'run_after_train': False}
        def launch(launch, workspace):
            child = launch_worker(launch, workspace)
            fixture.children.append((child, observe_spawn(child, launch.executable),
                                     AttemptFiles(workspace, launch.task_id, launch.attempt_nonce)))
            return child
        with patch.dict(os.environ, {'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}):
            actor = Supervisor(fixture.workspace, preflight=BackgroundPreflight(fixture.preparation),
                               launcher=launch, poll_interval=.03)
            fixture.actors.append(actor)
            actor.start()
            identifier, _ = fixture.submit(actor)
            def trained():
                with actor.database.read() as connection:
                    return connection.execute('SELECT id FROM metrics LIMIT 1').fetchone()
            fixture.wait(trained)
            root_identity = fixture.children[0][1]
            identities = []
            spawn_pids = []
            for child in psutil.Process(root_identity.pid).children(recursive=True):
                try:
                    identities.append(observe(child.pid))
                    command = ' '.join(child.cmdline())
                    if 'multiprocessing.spawn' in command and '--multiprocessing-fork' in command:
                        spawn_pids.append(child.pid)
                except (ProcessLookupError, psutil.NoSuchProcess):
                    pass
            self.assertGreaterEqual(len(spawn_pids), 1, 'Must observe a real spawned DataLoader, not just its configuration')
            request_id = str(uuid4())
            for _ in range(40):
                task = actor.call('get_task', task_id=identifier)
                try:
                    actor.call('stop', task_id=identifier, expected_version=task.version,
                        request_id=request_id, mode='force', save_checkpoint=False)
                    break
                except VersionConflict:
                    continue
            else:
                self.fail('Stop remained version-conflicted')
            final = fixture.terminal(actor, identifier)
            self.assertEqual(final.state.value, 'CANCELLED', fixture.diagnostics(actor, identifier))
            self.assertIsNone(final.stop_ack_at, 'Forced termination is not a safe-boundary acknowledgement')
            self.assertIsNone(final.reserved_resource)
            observations = [{'identity': asdict(i), 'state': inspect(i).state} for i in [root_identity, *identities]]
            for item in observations:
                self.assertIn(item['state'], ('exited', 'mismatch'))
            output = Path(__file__).resolve().parents[1] / 'frontend/.local/p116-evidence'
            output.mkdir(parents=True, exist_ok=True)
            (output / 'force-real-loader.json').write_text(json.dumps({
                'task': final.model_dump(mode='json'), 'processes': observations, 'dataloader_spawn_pids': spawn_pids,
                'exit': actor.repository.payload(identifier).get('finalizing_exit')}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    unittest.main(verbosity=2)
