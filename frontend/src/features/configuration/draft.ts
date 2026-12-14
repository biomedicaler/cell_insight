import { z } from "zod";
import type { ConfigurationInput, FieldSchema, Schema } from "../../api/types";

export const editContract = z.object({
  mode: z.enum(["inherit", "null", "value"]),
  text: z.string(),
});
export type Edit = z.infer<typeof editContract>;
export const ticketContract = z.object({
  preparationId: z.string(),
  key: z.string(),
  experimentId: z.string(),
  taskId: z.string().optional(),
});
export type Ticket = z.infer<typeof ticketContract>;
const draftContract = z.object({
  version: z.literal(1),
  model: z.string(),
  schemaHash: z.string(),
  yaml: z.string(),
  edits: z.record(z.string(), editContract),
  trustedPaths: z.string(),
  ticket: ticketContract.optional(),
});
export type Draft = z.infer<typeof draftContract>;
export function registeredEdits(
  values: Record<string, Edit | undefined>,
): Record<string, Edit> {
  // RHF can emit undefined entries while resetting/remounting controllers.
  return Object.fromEntries(
    Object.entries(values).filter(
      (item): item is [string, Edit] => item[1] !== undefined,
    ),
  );
}
export function draftStamp(draft: Draft): string {
  // Mounting another group registers inherited controls without changing input.
  return JSON.stringify({
    model: draft.model,
    schemaHash: draft.schemaHash,
    yaml: draft.yaml,
    trustedPaths: draft.trustedPaths,
    edits: Object.fromEntries(
      Object.entries(draft.edits)
        .filter(([, edit]) => edit.mode !== "inherit")
        .sort(([a], [b]) => a.localeCompare(b)),
    ),
  });
}
export const emptyEdit: Edit = { mode: "inherit", text: "" };
export const fieldKey = (path: string) =>
  encodeURIComponent(path).replaceAll(".", "%2E");
export const fieldPath = (key: string) => decodeURIComponent(key);
export interface Field {
  path: string;
  key: string;
  schema: FieldSchema;
  ui: Schema["ui_schema"]["fields"][string];
}
export function fieldsOf(schema: Schema): Field[] {
  const fields: Field[] = [];
  function visit(node: FieldSchema, path: string, advanced = false) {
    const ui = schema.ui_schema.fields[path];
    const hidden = advanced || ui?.advanced || false;
    const types = Array.isArray(node.type) ? node.type : [node.type];
    if (
      node.properties &&
      types.length === 1 &&
      types[0] === "object" &&
      ui?.widget !== "json"
    ) {
      for (const [key, child] of Object.entries(node.properties))
        visit(child, path ? `${path}.${key}` : key, hidden);
    } else if (path)
      fields.push({
        path,
        key: fieldKey(path),
        schema: node,
        ui: {
          ...(ui ?? {
            label: path,
            group: "general",
            order: 0,
            widget: "json",
          }),
          advanced: hidden,
        },
      });
  }
  visit(schema.json_schema, "");
  return fields.sort((a, b) => a.ui.order - b.ui.order);
}
export function inputKind(
  field: Field,
): "text" | "boolean" | "number" | "json" | "select" {
  if (field.schema.enum) return "select";
  const types = (
    Array.isArray(field.schema.type) ? field.schema.type : [field.schema.type]
  ).filter((t) => t !== "null");
  if (field.ui.widget === "json" || types.length !== 1) return "json";
  if (types[0] === "string") return "text";
  if (types[0] === "boolean") return "boolean";
  if (types[0] === "number" || types[0] === "integer") return "number";
  return "json";
}
export function valueText(field: Field, value: unknown): string {
  return inputKind(field) === "text"
    ? String(value ?? "")
    : JSON.stringify(value ?? null);
}
export function parseEdit(edit: Edit, field?: Field): unknown {
  if (edit.mode === "null") return null;
  if (field && inputKind(field) === "text") return edit.text;
  const value: unknown = JSON.parse(edit.text);
  function finite(v: unknown): boolean {
    if (typeof v === "number")
      return (
        Number.isFinite(v) && (!Number.isInteger(v) || Number.isSafeInteger(v))
      );
    if (v && typeof v === "object") return Object.values(v).every(finite);
    return true;
  }
  if (!finite(value))
    throw new Error("数值超出浏览器可精确传输范围，请在 YAML 原文中编辑。");
  return value;
}
export function buildInput(draft: Draft, schema: Schema): ConfigurationInput {
  const fields = new Map(fieldsOf(schema).map((f) => [f.key, f]));
  const overrides: Record<string, unknown> = Object.create(null);
  for (const [key, edit] of Object.entries(draft.edits))
    if (edit.mode !== "inherit") {
      try {
        overrides[fieldPath(key)] = parseEdit(edit, fields.get(key));
      } catch {
        throw new Error(
          `${fieldPath(key)}：请输入有效 JSON / 有限数值（字符串字段直接输入文字）。`,
        );
      }
    }
  return {
    model_name: draft.model,
    mode: "train",
    schema_hash: draft.schemaHash,
    ...(draft.yaml.trim() ? { yaml_text: draft.yaml } : { authored: {} }),
    overrides,
  };
}
const storageKey = (model: string) => `cell-insight.config.v1.${model}`;
export function loadDraft(model: string, schemaHash: string): Draft {
  try {
    const data = draftContract.safeParse(
      JSON.parse(localStorage.getItem(storageKey(model)) ?? "null"),
    );
    if (data.success && data.data.model === model) return data.data;
  } catch {
    /* A blocked storage provider must not stop editing. */
  }
  return {
    version: 1,
    model,
    schemaHash,
    yaml: "",
    edits: {},
    trustedPaths: "",
  };
}
export function saveDraft(draft: Draft): boolean {
  try {
    const text = JSON.stringify(draft);
    if (text.length > 1_000_000) return false;
    localStorage.setItem(storageKey(draft.model), text);
    return true;
  } catch {
    return false;
  }
}
export function pointerPath(pointer: string): string {
  return pointer
    .replace(/^\//, "")
    .split("/")
    .map((x) => x.replaceAll("~1", "/").replaceAll("~0", "~"))
    .join(".");
}
export function getPath(
  value: Record<string, unknown> | null | undefined,
  path: string,
): unknown {
  return path
    .split(".")
    .reduce<unknown>(
      (v, k) =>
        v && typeof v === "object" && Object.hasOwn(v, k)
          ? (v as Record<string, unknown>)[k]
          : undefined,
      value,
    );
}
