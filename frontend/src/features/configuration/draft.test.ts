import { describe, expect, it } from "vitest";
import { schemaContract, preparationContract } from "../../api/types";
import unet from "../../test/fixtures/unet-schema.json";
import cellpose from "../../test/fixtures/cellpose-schema.json";
import {
  buildInput,
  draftStamp,
  registeredEdits,
  fieldsOf,
  fieldKey,
  inputKind,
  loadDraft,
  parseEdit,
  pointerPath,
  saveDraft,
  type Draft,
} from "./draft";

const schema = schemaContract.parse(unet);
const base = (): Draft => ({
  version: 1,
  model: "unet",
  schemaHash: schema.schema_hash,
  yaml: "",
  edits: {},
  trustedPaths: "",
});
describe("Python schema contracts and draft semantics", () => {
  it("handles transient undefined controller entries without losing explicit values", () => {
    const draft = base();
    draft.edits = registeredEdits({
      unused: undefined,
      seed: { mode: "value", text: "0" },
      [fieldKey("wandb.enabled")]: { mode: "value", text: "false" },
    });
    expect(() => draftStamp(draft)).not.toThrow();
    expect(buildInput(draft, schema).overrides).toEqual({
      seed: 0,
      "wandb.enabled": false,
    });
    expect(saveDraft(draft)).toBe(true);
    expect(loadDraft("unet", schema.schema_hash)).toEqual(draft);
  });
  it("does not invalidate preflight when inherited controls mount", () => {
    const draft = base();
    const before = draftStamp(draft);
    draft.edits[fieldKey("seed")] = { mode: "inherit", text: "4" };
    expect(draftStamp(draft)).toBe(before);
    draft.edits[fieldKey("seed")] = { mode: "value", text: "0" };
    expect(draftStamp(draft)).not.toBe(before);
  });
  it.each([unet, cellpose])(
    "accepts the actual exported $model_name schema without a frontend field registry",
    (raw) => {
      const spec = schemaContract.parse(raw);
      const fields = fieldsOf(spec);
      expect(fields.length).toBeGreaterThan(70);
      expect(fields.every((f) => !!f.path && f.schema.type)).toBe(true);
      expect(new Set(fields.map((f) => f.path)).size).toBe(fields.length);
    },
  );
  it("never materializes default values into authored configuration", () => {
    expect(buildInput(base(), schema)).toEqual({
      model_name: "unet",
      mode: "train",
      schema_hash: schema.schema_hash,
      authored: {},
      overrides: {},
    });
  });
  it("retains false, zero, explicit null, arrays and open mappings", () => {
    const draft = base();
    draft.edits = {
      [fieldKey("wandb.enabled")]: { mode: "value", text: "false" },
      [fieldKey("seed")]: { mode: "value", text: "0" },
      [fieldKey("model.pretrained_model")]: { mode: "null", text: "" },
      [fieldKey("transform.target_size")]: { mode: "value", text: "[32,64]" },
      [fieldKey("csv.filter_config")]: {
        mode: "value",
        text: '{"subset":["a"]}',
      },
    };
    expect(buildInput(draft, schema).overrides).toEqual({
      "wandb.enabled": false,
      seed: 0,
      "model.pretrained_model": null,
      "transform.target_size": [32, 64],
      "csv.filter_config": { subset: ["a"] },
    });
  });
  it("preserves YAML source, variables, unknown fields and explicit empty strings", () => {
    const draft = base();
    draft.yaml =
      "# keep comment\nexperiment:\n  name: ${model_name}\nunknown_key: 12\n";
    draft.edits[fieldKey("experiment.name")] = { mode: "value", text: "" };
    const input = buildInput(draft, schema);
    expect(input.yaml_text).toBe(draft.yaml);
    expect(input.overrides["experiment.name"]).toBe("");
    expect(input.authored).toBeUndefined();
  });
  it("inherit removes only an override and retains YAML", () => {
    const draft = base();
    draft.yaml = "seed: 2\n";
    draft.edits[fieldKey("seed")] = { mode: "inherit", text: "8" };
    expect(buildInput(draft, schema)).toMatchObject({
      yaml_text: "seed: 2\n",
      overrides: {},
    });
  });
  it("renders mapping/array/mixed union atomically and inherits parent advanced flags", () => {
    const fields = fieldsOf(schema);
    expect(inputKind(fields.find((f) => f.path === "csv.filter_config")!)).toBe(
      "json",
    );
    expect(
      inputKind(fields.find((f) => f.path === "transform.target_size")!),
    ).toBe("json");
    expect(
      fields
        .filter((f) => f.path.startsWith("checkpoint.load_checkpoint."))
        .every((f) => f.ui.advanced),
    ).toBe(true);
    const mixed = {
      ...fields[0],
      schema: { type: ["string", "number"] },
      ui: { ...fields[0].ui, widget: "json" },
    };
    expect(inputKind(mixed)).toBe("json");
    expect(parseEdit({ mode: "value", text: '"auto"' }, mixed)).toBe("auto");
  });
  it.each(["NaN", "1e9999", "9007199254740993", "{broken"])(
    "rejects lossy/non-JSON transport %s",
    (text) => {
      expect(() => parseEdit({ mode: "value", text })).toThrow();
    },
  );
  it("preserves unmapped fields on schema drift instead of dropping them", () => {
    const draft = base();
    draft.edits[fieldKey("removed.field")] = { mode: "value", text: "false" };
    expect(buildInput(draft, schema).overrides["removed.field"]).toBe(false);
  });
  it("restores model-specific dirty drafts, old hashes and creation identities on refresh", () => {
    const draft = base();
    draft.schemaHash = "old";
    draft.yaml = "seed: 0";
    draft.ticket = {
      preparationId: "p",
      key: "k",
      experimentId: "e",
      taskId: "t",
    };
    expect(saveDraft(draft)).toBe(true);
    expect(loadDraft("cellpose", "new").yaml).toBe("");
    expect(loadDraft("unet", "new")).toEqual(draft);
  });
  it("contains no session credential in persisted drafts", () => {
    saveDraft(base());
    expect(localStorage.getItem("cell-insight.config.v1.unet")).not.toMatch(
      /token|session/i,
    );
  });
  it("maps escaped JSON pointers to field paths", () => {
    expect(pointerPath("/csv/filter_config/a~1b~0c")).toBe(
      "csv.filter_config.a/b~c",
    );
  });
  it("accepts incomplete preflight and GPU wait reasons without fabricating success", () => {
    const report = {
      passed: false,
      errors: [{ code: "PROBE_FAILED" }],
      warnings: [],
      unverified: [],
      wait_reasons: ["GPU_BUSY"],
    };
    const parsed = preparationContract.parse({ preparation_id: null, report });
    expect(parsed.report.passed).toBe(false);
    expect(parsed.report.wait_reasons[0].code).toBe("GPU_BUSY");
    expect(parsed.datasets).toBeUndefined();
  });
});
