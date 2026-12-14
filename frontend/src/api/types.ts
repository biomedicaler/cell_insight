import { z } from "zod";

// Transport contracts only. Python remains the authority for training rules.
export const object = z.record(z.string(), z.unknown());
export const diagnostic = z
  .object({
    path: z.string().optional(),
    code: z.string(),
    message: z.string().default(""),
    related_paths: z.array(z.string()).optional(),
  })
  .loose();
export type Diagnostic = z.infer<typeof diagnostic>;
export interface FieldSchema {
  type: string | string[];
  default?: unknown;
  properties?: Record<string, FieldSchema>;
  additionalProperties?: boolean;
  enum?: unknown[];
  readOnly?: boolean;
  minimum?: number;
  maximum?: number;
  "x-field-path"?: string;
}
const field: z.ZodType<FieldSchema> = z.lazy(() =>
  z
    .object({
      type: z.union([z.string(), z.array(z.string())]),
      default: z.unknown().optional(),
      properties: z.record(z.string(), field).optional(),
      additionalProperties: z.boolean().optional(),
      enum: z.array(z.unknown()).optional(),
      readOnly: z.boolean().optional(),
      minimum: z.number().optional(),
      maximum: z.number().optional(),
      "x-field-path": z.string().optional(),
    })
    .loose(),
);
export const schemaContract = z
  .object({
    schema_version: z.literal(1),
    model_name: z.string(),
    mode: z.string(),
    schema_hash: z.string(),
    pipeline_revision: z.string(),
    json_schema: field,
    ui_schema: z.object({
      groups: z.array(
        z.object({ id: z.string(), label: z.string(), order: z.number() }),
      ),
      fields: z.record(
        z.string(),
        z.object({
          label: z.string(),
          group: z.string(),
          order: z.number(),
          widget: z.string(),
          advanced: z.boolean(),
          description: z.string().optional(),
        }),
      ),
    }),
  })
  .loose();
export type Schema = z.infer<typeof schemaContract>;
export interface ConfigurationInput {
  model_name: string;
  mode: "train";
  schema_hash: string;
  yaml_text?: string;
  authored?: Record<string, unknown>;
  overrides: Record<string, unknown>;
}
export const resolutionContract = z
  .object({
    valid: z.boolean(),
    errors: z.array(diagnostic),
    warnings: z.array(diagnostic),
    schema_hash: z.string().optional(),
    resolved_config: object.nullish(),
    canonical_authored: object.nullish(),
    config_digest: z.string().nullish(),
    provenance: object.optional(),
  })
  .loose();
export type Resolution = z.infer<typeof resolutionContract>;
export const catalogContract = z.object({
  items: z.array(
    z
      .object({
        name: z.string(),
        pipeline_type: z.string().nullable(),
        configuration_available: z.boolean(),
        training_declared: z.boolean(),
        runtime_verified: z.boolean(),
      })
      .loose(),
  ),
});
export const presetMetadata = z
  .object({
    id: z.string(),
    name: z.string(),
    description: z.string(),
    model_name: z.string(),
    schema_hash: z.string(),
    created_at: z.string(),
  })
  .loose();
export const presetListContract = z.object({
  items: z.array(presetMetadata),
  has_more: z.boolean(),
});
export const presetContract = z
  .object({ metadata: presetMetadata, yaml_text: z.string() })
  .loose();
export const savedPresetContract = z
  .object({
    metadata: presetMetadata,
    warnings: z.array(diagnostic),
    omitted_paths: z.array(z.string()),
  })
  .loose();
export const exportContract = z
  .object({
    yaml_text: z.string(),
    omitted_paths: z.array(z.string()),
    warnings: z.array(diagnostic),
  })
  .loose();
export const diffContract = z
  .object({
    valid: z.boolean(),
    diff_available: z.boolean(),
    changes: z
      .array(
        z
          .object({
            path: z.string(),
            operation: z.string(),
            before_present: z.boolean(),
            after_present: z.boolean(),
            before: z.unknown().optional(),
            after: z.unknown().optional(),
            source_changed: z.boolean(),
          })
          .loose(),
      )
      .optional(),
    context_changes: z.array(object).optional(),
    before: object,
    after: object,
  })
  .loose();
export type Diff = z.infer<typeof diffContract>;
export const preparationContract = z
  .object({
    preparation_id: z.string().nullable(),
    resolution: resolutionContract.optional(),
    report: z
      .object({
        passed: z.boolean(),
        errors: z.array(diagnostic),
        warnings: z.array(diagnostic),
        unverified: z.array(diagnostic),
        wait_reasons: z.array(
          z.union([
            diagnostic,
            z.string().transform((code) => ({ code, message: "" })),
          ]),
        ),
      })
      .loose(),
    datasets: z
      .object({
        unique_images: z.number(),
        unique_train_images: z.number(),
        estimated_samples_per_epoch: z.number().nullable(),
        manifests: z.array(object),
      })
      .loose()
      .nullish(),
    environment: object.nullish(),
  })
  .loose();
export type Preparation = z.infer<typeof preparationContract>;
export const taskContract = z
  .object({
    id: z.string(),
    run_id: z.string().nullable(),
    state: z.enum([
      "CREATED",
      "PREFLIGHT",
      "QUEUED",
      "RUNNING",
      "FINALIZING",
      "COMPLETED",
      "FAILED",
      "CANCELLED",
      "INTERRUPTED",
    ]),
    version: z.number(),
    kind: z.enum(["train", "asset_prepare"]).default("train"),
    allowed_actions: z
      .array(z.enum(["submit", "cancel", "stop", "force_stop", "retry"]))
      .default([]),
    phase: z.string().nullable().optional(),
    health: z.string().optional(),
    priority: z.number().optional(),
    created_at: z.string().optional(),
    stop_requested_at: z.string().nullable().optional(),
    stop_seen_at: z.string().nullable().optional(),
    stop_ack_at: z.string().nullable().optional(),
    reserved_resource: z.string().nullable().optional(),
  })
  .loose();
export type Task = z.infer<typeof taskContract>;
export const creationContract = z.object({
  task: taskContract,
  run: z.object({ id: z.string() }).loose(),
  replayed: z.boolean(),
});
export const experimentsContract = z
  .object({
    items: z.array(z.object({ id: z.string(), name: z.string() }).loose()),
  })
  .loose();
