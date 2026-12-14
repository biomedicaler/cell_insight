"""Explicit from-start retry: new Run, new preflight, preserved parent lineage."""
from copy import deepcopy
from .input_files import digest
from .repository import Repository, Conflict, VersionConflict
from .resume import ResumeRejected


class RetryService:
    def __init__(self, database, supervisor, preflight, gate=None):
        self.database, self.supervisor, self.preflight, self.gate = database, supervisor, preflight, gate

    def create(self, task_id, expected_version, *, idempotency_key):
        if self.gate:
            self.gate()
        repository = Repository(self.database)
        identity = digest({'task_id':task_id,'expected_version':expected_version})
        request_hash = digest({'retry':identity})
        previous = repository.creation_by_key(idempotency_key, request_hash)
        if previous:
            return previous
        task = repository.get_task(task_id)
        if task.version != expected_version:
            raise VersionConflict('Task changed; reload before retry')
        if 'retry' not in task.allowed_actions:
            raise Conflict('Only terminal training tasks may be retried')
        parent = repository.get_run(task.run_id)
        record = self.preflight.store.get(parent.input_snapshot['preparation_id'])
        authored = deepcopy(record['result']['resolution']['canonical_authored'])
        if isinstance(authored.get('checkpoint'), dict):
            authored['checkpoint'].pop('load_checkpoint', None)
        schema = self.preflight.configuration.schema(parent.model_name, 'train')
        prepared = self.preflight.prepare({'model_name':parent.model_name, 'mode':'train',
            'schema_hash':schema['schema_hash'], 'authored':authored},
            trusted_weight_paths=record['trusted_weight_paths'], persist=True,
            retry={'parent_run_id':parent.id,'request_hash':identity})
        if not prepared['report']['passed']:
            raise ResumeRejected(prepared['report'])
        submission = self.preflight.submission(prepared['preparation_id'], experiment_id=parent.experiment_id)
        return self.supervisor.call('create_retry', submission=submission, idempotency_key=idempotency_key, request_hash=request_hash)
