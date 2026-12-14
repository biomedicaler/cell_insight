"""P1-15 settings, retry, actions and resources; synthetic files, no training."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
from workbench.app import AppSettings, create_app
from workbench.artifacts import ArtifactService
from workbench.contracts import TaskDTO
from workbench.resources import ResourceService, collect
from workbench.settings import RuntimePolicy, require_input_root, write_settings
from workbench_tests import test_run_results as results_fixture
from workbench_tests import test_preflight as preflight_fixture
from workbench_tests import test_contracts as contracts_fixture


class Actor(results_fixture.Actor):
    def call(self, action, **values):
        if action == 'update_settings':
            return write_settings(self.database, **values)
        return super().call(action, **values)


class WorkspaceApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='ci p115 ')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.token = 'p115_' + 'a' * 40
        self.app = create_app(AppSettings(self.root / 'workspace', session_token=self.token,
            enable_task_management=True), supervisor_factory=Actor)
        self.client = self.enterContext(TestClient(self.app, base_url='http://127.0.0.1:8765',
            client=('127.0.0.1', 51000)))
        self.headers = {'X-Workbench-Session': self.token}
        self.actor = self.app.state.supervisor
        self.service = self.app.state.preflight_service
        self.service.runner = preflight_fixture.DirectRunner()
        self.data = self.root / '数据集'
        self.data.mkdir()
        (self.data / 'image.png').write_bytes(b'fixture')
        (self.data / 'mask.png').write_bytes(b'fixture')
        self.csv = self.data / 'input.csv'
        self.csv.write_text('image_path,mask_path,split\nimage.png,mask.png,train\nimage.png,mask.png,val\n')

    def policy(self, **changes):
        return {**RuntimePolicy().model_dump(), **changes}

    def update(self, version=0, **changes):
        return self.client.patch('/api/v1/settings', headers=self.headers,
            json={'expected_version': version, 'values': self.policy(**changes)})

    def prepare(self):
        schema = self.service.configuration.schema('unet', 'train')
        result = self.service.prepare({'model_name':'unet', 'schema_hash':schema['schema_hash'],
            'authored':{'device':'cpu','model':{'pretrained_model':None},
            'csv':{'csv_path':str(self.csv),'data_root':str(self.data)}}}, persist=True)
        return result

    def create(self):
        prepared = self.prepare()
        self.assertTrue(prepared['report']['passed'], prepared)
        return self.actor.repository.create_train(self.service.submission(prepared['preparation_id']),
            idempotency_key=str(uuid4()))

    def test_settings_authenticated_cas_persistence_validation_and_schema(self):
        self.assertEqual(self.client.get('/api/v1/settings').status_code, 401)
        first = self.client.get('/api/v1/settings', headers=self.headers).json()
        self.assertEqual(first['version'], 0)
        self.assertIn('max_manifest_rows', first['schema']['properties'])
        updated = self.update(allowed_input_roots=[str(self.data)], max_manifest_rows=2)
        self.assertEqual(updated.status_code, 200, updated.text)
        self.assertEqual(updated.json()['version'], 1)
        self.assertEqual(self.update().status_code, 409)
        for values in ({'max_manifest_rows':0}, {'preflight_timeout_seconds':31},
                       {'python_executable':str(self.root / 'no-python.exe')},
                       {'allowed_input_roots':[str(self.root / 'absent')]}):
            self.assertEqual(self.update(1, **values).status_code, 422)
        with self.actor.database.read() as connection:
            row = connection.execute("SELECT * FROM settings WHERE key='execution'").fetchone()
        self.assertEqual(row['version'], 1)
        self.assertEqual(json.loads(row['value_json'])['allowed_input_roots'], [str(self.data)])

    def test_policy_frozen_at_preparation_and_new_inputs_use_new_limits(self):
        old = self.prepare()
        submission = self.service.submission(old['preparation_id'])
        self.assertEqual(submission.input_snapshot['execution_policy']['version'], 0)
        self.assertEqual(self.update(max_manifest_rows=1).status_code, 200)
        current = self.prepare()
        self.assertFalse(current['report']['passed'])
        self.assertEqual(current['execution_policy']['version'], 1)
        check = self.service.check_submission(submission.model_dump(mode='json'))
        self.assertTrue(check['passed'], check)
        self.assertEqual(submission.input_snapshot['execution_policy']['values']['python_executable'], str(Path(sys.executable).resolve()))

    def test_roots_reject_manifest_and_row_escape_before_execution(self):
        self.assertEqual(self.update(allowed_input_roots=[str(self.data)]).status_code, 200)
        self.assertTrue(self.prepare()['report']['passed'])
        outside = self.root / 'outside.png'
        outside.write_bytes(b'outside')
        with self.assertRaises(ValueError):
            require_input_root(str(outside), [str(self.data)])
        self.csv.write_text('image_path,mask_path,split\n../outside.png,mask.png,train\n')
        self.assertFalse(self.prepare()['report']['passed'])
        self.update(1, allowed_input_roots=[str(self.root / 'workspace')])
        self.assertEqual(self.prepare()['report']['errors'][0]['code'], 'INPUT_ROOT_REJECTED')

    def test_retry_is_fresh_lineaged_preflight_and_idempotent(self):
        original = self.create()
        url = f'/api/v1/tasks/{original.task.id}/retry'
        headers = {**self.headers,'Idempotency-Key':'same-retry'}
        self.assertEqual(self.client.post(url, headers=headers, json={'expected_version':1}).status_code, 409)
        with self.actor.database.write() as connection:
            connection.execute("UPDATE tasks SET state='CANCELLED',version=2 WHERE id=?", (original.task.id,))
            connection.execute("UPDATE runs SET status='CANCELLED' WHERE id=?", (original.run.id,))
        self.update(max_manifest_rows=100)
        response = self.client.post(url, headers=headers, json={'expected_version':2})
        self.assertEqual(response.status_code, 201, response.text)
        created = response.json()
        self.assertNotEqual(created['run']['id'], original.run.id)
        self.assertEqual(created['run']['parent_run_id'], original.run.id)
        self.assertIsNone(created['run']['resume_artifact_id'])
        self.assertEqual(created['run']['input_snapshot']['execution_policy']['version'], 1)
        self.assertNotEqual(created['run']['input_snapshot']['preparation_id'], original.run.input_snapshot['preparation_id'])
        # Response lost: same identity replays even if original version changed later.
        with self.actor.database.write() as connection:
            connection.execute('UPDATE tasks SET version=3 WHERE id=?', (original.task.id,))
        replay = self.client.post(url, headers=headers, json={'expected_version':2})
        self.assertEqual(replay.status_code, 200)
        self.assertEqual(replay.json()['task']['id'], created['task']['id'])
        self.assertTrue(replay.json()['replayed'])
        self.assertEqual(self.client.post(url, headers=headers, json={'expected_version':3}).status_code, 409)

    def test_retry_stale_version_or_failed_preflight_never_creates_run(self):
        original = self.create()
        with self.actor.database.write() as connection:
            connection.execute("UPDATE tasks SET state='FAILED',version=2 WHERE id=?", (original.task.id,))
        url = f'/api/v1/tasks/{original.task.id}/retry'
        headers = {**self.headers,'Idempotency-Key':'retry-rejected'}
        self.assertEqual(self.client.post(url, headers=headers, json={'expected_version':1}).status_code, 409)
        self.csv.unlink()
        self.assertEqual(self.client.post(url, headers=headers, json={'expected_version':2}).status_code, 422)
        with self.actor.database.read() as connection:
            self.assertEqual(connection.execute('SELECT COUNT(*) FROM runs').fetchone()[0], 1)

    def test_action_permissions_safe_stop_escalation_finalizing_and_asset(self):
        task = contracts_fixture.task
        self.assertEqual(TaskDTO(**task()).allowed_actions, ['submit','cancel'])
        self.assertEqual(TaskDTO(**task(state='QUEUED')).allowed_actions, ['cancel'])
        running = task(state='RUNNING', attempt_nonce=str(uuid4()))
        self.assertEqual(TaskDTO(**running).allowed_actions, ['stop','force_stop'])
        running.update(stop_request_id=str(uuid4()), stop_mode='boundary', stop_requested_at=contracts_fixture.NOW)
        self.assertEqual(TaskDTO(**running).allowed_actions, ['force_stop'])
        running['state'] = 'FINALIZING'
        self.assertEqual(TaskDTO(**running).allowed_actions, [])
        for state in ('COMPLETED','CANCELLED','FAILED','INTERRUPTED'):
            self.assertEqual(TaskDTO(**task(state=state)).allowed_actions, ['retry'])
        self.assertEqual(TaskDTO(**task(state='FAILED',kind='asset_prepare',run_id=None)).allowed_actions, [])

    def test_resource_nonblocking_single_sample_cache_and_unknown(self):
        ready, release = threading.Event(), threading.Event()
        calls = []
        def slow(root):
            calls.append(root)
            ready.set()
            release.wait(3)
            raise OSError('unavailable')
        service = ResourceService(self.actor.database, collector=slow)
        self.addCleanup(service.close)
        self.addCleanup(release.set)
        first = service.get()
        self.assertIsNone(first['ram_available_bytes'])
        self.assertTrue(first['refreshing'])
        self.assertTrue(ready.wait(2))
        for _ in range(30):
            self.assertTrue(service.get()['refreshing'])
        self.assertEqual(len(calls),1)
        release.set()
        try:
            service.pending.result(timeout=3)
        except OSError:
            pass
        final = service.get()
        self.assertIsNone(final['disk_free_bytes'])
        self.assertEqual(final['errors'], ['RESOURCE_OBSERVATION_FAILED'])
        self.assertFalse(final['refreshing'])
        service.get()
        self.assertEqual(len(calls),1)

    def test_nvidia_missing_na_or_timeout_is_never_zero(self):
        with patch('workbench.resources.shutil.which', return_value=None):
            value = collect(self.root)
            self.assertEqual(value['gpu_status'], 'unavailable')
            self.assertEqual(value['gpus'], [])
        response = subprocess.CompletedProcess([],0,b'GPU-x, Test GPU, N/A, 4096, [Not Supported]\n',b'')
        with patch('workbench.resources.shutil.which', return_value='nvidia-smi'), patch('workbench.resources.subprocess.run', return_value=response):
            value = collect(self.root)
            self.assertIsNone(value['gpus'][0]['memory_used_mib'])
            self.assertIsNone(value['gpus'][0]['utilization_percent'])
        with patch('workbench.resources.shutil.which', return_value='nvidia-smi'), patch('workbench.resources.subprocess.run', side_effect=subprocess.TimeoutExpired('smi',2)):
            self.assertEqual(collect(self.root)['gpu_status'],'unavailable')

    def test_artifacts_include_only_own_committed_pins_and_server_actions(self):
        original, other = self.create(), self.create()
        ids = [str(uuid4()) for _ in range(5)]
        with self.actor.database.write() as connection:
            for ident, run, pinned, state, source in ((ids[0],original.run.id,0,'COMMITTED',None),
                (ids[1],None,1,'COMMITTED',ids[0]),(ids[2],other.run.id,0,'COMMITTED',None),
                (ids[3],None,1,'COMMITTED',ids[2]),(ids[4],original.run.id,0,'MISSING',None)):
                connection.execute('INSERT INTO artifacts(id,run_id,kind,logical_name,version,media_type,path,status,sha256,metadata_json,bundle_manifest_json,pinned,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (ident,run,'checkpoint','checkpoint','v1','application/json',f'artifacts/{ident}/bundle.json',state,'a'*64,
                     json.dumps({'source_kind':'artifact','source_artifact_id':source}) if source else '{}',
                     '{"format":"cell-insight-bundle-v1"}',pinned,contracts_fixture.NOW))
        response = self.client.get(f'/api/v1/artifacts?run_id={original.run.id}&include_pins=true',headers=self.headers)
        self.assertEqual(response.status_code,200,response.text)
        values = {item['id']:item for item in response.json()['items']}
        self.assertEqual(set(values), {ids[0],ids[1],ids[4]})
        self.assertEqual(values[ids[0]]['allowed_actions'], ['pin'])
        self.assertEqual(values[ids[1]]['allowed_actions'], ['resume'])
        self.assertEqual(values[ids[4]]['allowed_actions'], [])


if __name__ == '__main__':
    unittest.main()
