-- Phase 1 only. Foreign keys are never disabled while applying this migration.
CREATE TABLE experiments (
    id TEXT PRIMARY KEY NOT NULL,
    name TEXT NOT NULL CHECK (length(name) > 0),
    description TEXT NOT NULL DEFAULT '',
    tags_json TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(tags_json) AND json_type(tags_json) = 'array'),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    archived_at TEXT
);

CREATE TABLE runs (
    id TEXT PRIMARY KEY NOT NULL,
    experiment_id TEXT NOT NULL REFERENCES experiments(id) ON DELETE RESTRICT,
    parent_run_id TEXT REFERENCES runs(id) ON DELETE RESTRICT,
    resume_artifact_id TEXT REFERENCES artifacts(id) ON DELETE RESTRICT,
    kind TEXT NOT NULL DEFAULT 'train' CHECK (kind = 'train'),
    status TEXT NOT NULL DEFAULT 'CREATED' CHECK (status IN ('CREATED','PREFLIGHT','QUEUED','RUNNING','FINALIZING','COMPLETED','FAILED','CANCELLED','INTERRUPTED')),
    model_name TEXT NOT NULL CHECK (length(model_name) > 0),
    pipeline_type TEXT NOT NULL CHECK (length(pipeline_type) > 0),
    input_config_json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(input_config_json) AND json_type(input_config_json) = 'object'),
    resolved_config_json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(resolved_config_json) AND json_type(resolved_config_json) = 'object'),
    provenance_json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(provenance_json) AND json_type(provenance_json) = 'object'),
    input_snapshot_json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(input_snapshot_json) AND json_type(input_snapshot_json) = 'object'),
    schema_hash TEXT,
    config_digest TEXT,
    source_revision TEXT,
    environment_json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(environment_json) AND json_type(environment_json) = 'object'),
    summary_json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(summary_json) AND json_type(summary_json) = 'object'),
    pipeline_run_id TEXT UNIQUE,
    run_dir TEXT UNIQUE,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    archived_at TEXT,
    CHECK (parent_run_id IS NULL OR parent_run_id <> id),
    CHECK ((pipeline_run_id IS NULL) = (run_dir IS NULL))
);

CREATE TABLE tasks (
    id TEXT PRIMARY KEY NOT NULL,
    run_id TEXT UNIQUE REFERENCES runs(id) ON DELETE RESTRICT,
    kind TEXT NOT NULL CHECK (kind IN ('train','asset_prepare')),
    state TEXT NOT NULL DEFAULT 'CREATED' CHECK (state IN ('CREATED','PREFLIGHT','QUEUED','RUNNING','FINALIZING','COMPLETED','FAILED','CANCELLED','INTERRUPTED')),
    phase TEXT CHECK (phase IN ('initializing','preflight','training','validating','predicting','stopping','finalizing')),
    health TEXT NOT NULL DEFAULT 'unknown' CHECK (health IN ('unknown','healthy','unresponsive','blocked')),
    priority INTEGER NOT NULL DEFAULT 0 CHECK (typeof(priority) = 'integer'),
    version INTEGER NOT NULL DEFAULT 1 CHECK (typeof(version) = 'integer' AND version >= 1),
    payload_json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(payload_json) AND json_type(payload_json) = 'object'),
    preflight_report_json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(preflight_report_json) AND json_type(preflight_report_json) = 'object'),
    idempotency_key TEXT NOT NULL UNIQUE CHECK (length(idempotency_key) > 0),
    request_hash TEXT NOT NULL CHECK (length(request_hash) > 0),
    attempt_nonce TEXT UNIQUE,
    worker_pid INTEGER CHECK (worker_pid IS NULL OR (typeof(worker_pid) = 'integer' AND worker_pid > 0)),
    process_create_time TEXT,
    executable TEXT,
    cwd TEXT,
    launch_digest TEXT,
    host_boot_id TEXT,
    worker_identity_json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(worker_identity_json) AND json_type(worker_identity_json) = 'object'),
    reserved_resource TEXT UNIQUE CHECK (reserved_resource IS NULL OR reserved_resource = 'cpu:heavy' OR (length(reserved_resource) = 40 AND substr(reserved_resource,1,4) = 'gpu:' AND length(replace(substr(reserved_resource,5),'-','')) = 32 AND replace(substr(reserved_resource,5),'-','') NOT GLOB '*[^0-9a-f]*' AND substr(reserved_resource,13,1) = '-' AND substr(reserved_resource,18,1) = '-' AND substr(reserved_resource,23,1) = '-' AND substr(reserved_resource,28,1) = '-')),
    event_generation TEXT NOT NULL DEFAULT '',
    ingest_byte_offset INTEGER NOT NULL DEFAULT 0 CHECK (typeof(ingest_byte_offset) = 'integer' AND ingest_byte_offset >= 0),
    last_source_seq INTEGER NOT NULL DEFAULT 0 CHECK (typeof(last_source_seq) = 'integer' AND last_source_seq >= 0),
    stop_request_id TEXT,
    stop_mode TEXT CHECK (stop_mode IN ('boundary','force')),
    stop_requested_at TEXT,
    stop_seen_at TEXT,
    stop_ack_at TEXT,
    exit_code INTEGER CHECK (exit_code IS NULL OR typeof(exit_code) = 'integer'),
    execution_outcome TEXT CHECK (execution_outcome IN ('success','failed','cancelled','interrupted')),
    error_json TEXT CHECK (error_json IS NULL OR (json_valid(error_json) AND json_type(error_json) = 'object')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    queued_at TEXT,
    started_at TEXT,
    heartbeat_at TEXT,
    finished_at TEXT,
    CHECK ((kind = 'train' AND run_id IS NOT NULL) OR (kind = 'asset_prepare' AND run_id IS NULL)),
    CHECK ((stop_request_id IS NULL AND stop_mode IS NULL AND stop_requested_at IS NULL) OR (stop_request_id IS NOT NULL AND stop_mode IS NOT NULL AND stop_requested_at IS NOT NULL)),
    CHECK ((stop_seen_at IS NULL AND stop_ack_at IS NULL) OR stop_request_id IS NOT NULL),
    CHECK (stop_ack_at IS NULL OR stop_mode = 'boundary')
);

CREATE TABLE task_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE RESTRICT,
    producer_id TEXT NOT NULL CHECK (length(producer_id) > 0),
    source_seq INTEGER NOT NULL CHECK (typeof(source_seq) = 'integer' AND source_seq > 0),
    type TEXT NOT NULL CHECK (type IN ('worker.ready','task.state_changed','task.progress','task.health_changed','task.stop_requested','task.stop_seen','task.stop_acknowledged','task.resource_reserved','task.resource_released','run.created','run.bound','metric.batch','artifact.committed','artifact.unavailable')),
    payload_json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(payload_json) AND json_type(payload_json) = 'object'),
    created_at TEXT NOT NULL,
    UNIQUE (producer_id, source_seq)
);

CREATE TABLE metrics (
    id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE RESTRICT,
    event_id INTEGER NOT NULL REFERENCES task_events(id) ON DELETE RESTRICT,
    series_key TEXT NOT NULL CHECK (length(series_key) > 0),
    name TEXT NOT NULL CHECK (length(name) > 0),
    split TEXT NOT NULL,
    axis TEXT NOT NULL CHECK (axis IN ('optimizer_step','epoch','summary')),
    aggregation TEXT NOT NULL CHECK (length(aggregation) > 0),
    axis_value INTEGER NOT NULL CHECK (typeof(axis_value) = 'integer' AND axis_value >= 0),
    epoch INTEGER CHECK (epoch IS NULL OR (typeof(epoch) = 'integer' AND epoch >= 0)),
    global_step INTEGER CHECK (global_step IS NULL OR (typeof(global_step) = 'integer' AND global_step >= 0)),
    value REAL,
    value_status TEXT NOT NULL CHECK (value_status IN ('VALID','UNAVAILABLE','NONFINITE')),
    observed_at TEXT NOT NULL,
    UNIQUE (event_id, series_key),
    CHECK (axis <> 'summary' OR axis_value = 0),
    CHECK ((value_status = 'VALID' AND value IS NOT NULL AND typeof(value) IN ('integer','real') AND abs(value) <= 1.7976931348623157e308) OR (value_status IN ('UNAVAILABLE','NONFINITE') AND value IS NULL))
);

CREATE TABLE artifacts (
    id TEXT PRIMARY KEY NOT NULL,
    run_id TEXT REFERENCES runs(id) ON DELETE RESTRICT,
    task_id TEXT REFERENCES tasks(id) ON DELETE RESTRICT,
    kind TEXT NOT NULL CHECK (length(kind) > 0),
    logical_name TEXT NOT NULL CHECK (length(logical_name) > 0),
    version TEXT NOT NULL CHECK (length(version) > 0),
    path TEXT NOT NULL CHECK (length(path) > 0),
    media_type TEXT NOT NULL CHECK (length(media_type) > 0),
    size_bytes INTEGER NOT NULL DEFAULT 0 CHECK (typeof(size_bytes) = 'integer' AND size_bytes >= 0),
    sha256 TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(metadata_json) AND json_type(metadata_json) = 'object'),
    bundle_manifest_json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(bundle_manifest_json) AND json_type(bundle_manifest_json) = 'object'),
    status TEXT NOT NULL DEFAULT 'WRITING' CHECK (status IN ('WRITING','COMMITTED','CORRUPT','MISSING','DELETED')),
    pinned INTEGER NOT NULL DEFAULT 0 CHECK (typeof(pinned) = 'integer' AND pinned IN (0,1)),
    created_at TEXT NOT NULL,
    committed_at TEXT,
    deleted_at TEXT,
    UNIQUE (path, version)
);

CREATE TABLE settings (
    key TEXT PRIMARY KEY NOT NULL CHECK (length(key) > 0),
    value_json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(value_json)),
    version INTEGER NOT NULL DEFAULT 1 CHECK (typeof(version) = 'integer' AND version >= 1),
    updated_at TEXT NOT NULL
);

CREATE INDEX tasks_queue_idx ON tasks(state, priority, queued_at, id);
CREATE INDEX runs_experiment_idx ON runs(experiment_id, created_at);
CREATE INDEX runs_parent_idx ON runs(parent_run_id);
CREATE INDEX runs_resume_artifact_idx ON runs(resume_artifact_id);
CREATE INDEX metrics_series_idx ON metrics(run_id, series_key, axis_value, id);
CREATE INDEX task_events_task_idx ON task_events(task_id, id);
CREATE INDEX artifacts_run_idx ON artifacts(run_id, kind, status);
CREATE INDEX artifacts_task_idx ON artifacts(task_id);
