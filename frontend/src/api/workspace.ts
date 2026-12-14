import { z } from "zod";
import { object, taskContract } from "./types";
export const taskList = z.object({
  items: z.array(taskContract),
  limit: z.number(),
  offset: z.number(),
});
export const operationCreation = z.object({
  task: taskContract,
  run: z.object({ id: z.string() }).loose().nullable(),
  replayed: z.boolean(),
});
export const runContract = z
  .object({
    id: z.string(),
    experiment_id: z.string(),
    status: z.string(),
    model_name: z.string(),
    pipeline_type: z.string(),
    created_at: z.string(),
    parent_run_id: z.string().nullable(),
    resume_artifact_id: z.string().nullable(),
    summary: object,
  })
  .loose();
export const runList = z.object({ items: z.array(runContract) }).loose();
export const runDetail = z.object({
  run: runContract,
  task: taskContract.nullable(),
  error: object.nullable(),
});
export const record = z.object({
  status: z.string(),
  data: object.nullable(),
  nonfinite: z.array(object),
});
export const resultsContract = z.object({
  run_id: z.string(),
  status: z.string(),
  pipeline_record: record,
  training_results: record,
  status_disagreement: z.boolean(),
  error: object.nullable(),
  execution_outcome: z.string().nullable(),
  exit_code: z.number().nullable(),
  parent_run_id: z.string().nullable(),
  resume_artifact_id: z.string().nullable(),
  environment: object,
});
export const artifactContract = z
  .object({
    id: z.string(),
    run_id: z.string().nullable(),
    task_id: z.string().nullable(),
    kind: z.string(),
    logical_name: z.string(),
    status: z.string(),
    pinned: z.boolean(),
    path: z.string(),
    sha256: z.string().nullable(),
    metadata: object,
    bundle_manifest: object,
  })
  .loose();
export type Artifact = z.infer<typeof artifactContract>;
export const artifactList = z
  .object({ items: z.array(artifactContract) })
  .loose();
export const metric = z
  .object({
    id: z.number(),
    series_key: z.string(),
    name: z.string(),
    split: z.string(),
    axis: z.enum(["epoch", "optimizer_step", "summary"]),
    axis_value: z.number(),
    value: z.number().nullable(),
    value_status: z.string(),
  })
  .loose();
export type Metric = z.infer<typeof metric>;
export const metricPage = z
  .object({
    points: z.array(metric),
    has_more: z.boolean(),
    next_cursor: z.number(),
    raw_count: z.number(),
  })
  .loose();
export const logPage = z
  .object({
    available: z.boolean(),
    generation: z.string().nullable(),
    text: z.string(),
    next_offset: z.number(),
    end_offset: z.number(),
    has_more: z.boolean(),
    gap: object.nullable(),
    pending_utf8: z.boolean(),
  })
  .loose();
export const ticketContract = z
  .object({ ticket: z.string(), protocol: z.literal("cell-insight.v1") })
  .loose();
export const eventContract = z
  .object({
    type: z.string(),
    event_id: z.number().nullable(),
    payload: object,
    task_id: z.string().nullable(),
    run_id: z.string().nullable(),
    ephemeral: z.boolean(),
  })
  .loose();
export type Event = z.infer<typeof eventContract>;
export const snapshotContract = z
  .object({
    type: z.literal("snapshot"),
    high_watermark: z.number(),
    tasks: z.array(taskContract),
    ingest_gaps: z.array(object),
  })
  .loose();
export const resourcesContract = z.object({
  sampled_at: z.string().nullable(),
  ram_available_bytes: z.number().nullable(),
  disk_free_bytes: z.number().nullable(),
  gpu_status: z.string(),
  gpus: z.array(
    z.object({
      uuid: z.string(),
      name: z.string(),
      memory_used_mib: z.number().nullable(),
      memory_total_mib: z.number().nullable(),
      utilization_percent: z.number().nullable(),
    }),
  ),
  refreshing: z.boolean(),
  errors: z.array(z.string()),
  reservations: z.array(object),
});
export const policy = z.object({
  python_executable: z.string(),
  allowed_input_roots: z.array(z.string()),
  preflight_timeout_seconds: z.number(),
  max_manifest_rows: z.number(),
});
export const settingsContract = z
  .object({
    version: z.number(),
    values: policy,
    updated_at: z.string().nullable(),
    schema: object.optional(),
    control_python: z.string().optional(),
  })
  .loose();
