import { useForm, useWatch } from "react-hook-form";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, expect, it } from "vitest";
import { schemaContract } from "../../api/types";
import unet from "../../test/fixtures/unet-schema.json";
import { useUI } from "../../app/ui";
import { SchemaForm, type FormValues } from "./SchemaForm";
import { fieldKey } from "./draft";
const schema = schemaContract.parse(unet);
function Harness() {
  const { control } = useForm<FormValues>({
    shouldUnregister: false,
    defaultValues: {
      yaml: "",
      trustedPaths: "",
      edits: {
        [fieldKey("seed")]: { mode: "value", text: "0" },
        [fieldKey("checkpoint.load_checkpoint.enabled")]: {
          mode: "value",
          text: "false",
        },
      },
    },
  });
  const values = useWatch({ control });
  return (
    <>
      <SchemaForm
        schema={schema}
        control={control}
        errors={[
          {
            path: "/seed",
            code: "SERVER_RULE",
            message: "来自 Python 的约束错误",
          },
        ]}
        disabled={false}
      />
      <output data-testid="values">{JSON.stringify(values)}</output>
    </>
  );
}
beforeEach(() =>
  useUI.setState({ group: "general", search: "", advanced: false }),
);
it("renders server errors beside the matching field and keeps zero editable", () => {
  render(<Harness />);
  expect(screen.getByLabelText("seed 值")).toHaveProperty("value", "0");
  expect(screen.getByRole("alert").textContent).toContain("来自 Python");
});
it("preserves hidden edits across search, groups and advanced visibility", async () => {
  render(<Harness />);
  fireEvent.change(screen.getByLabelText("seed 值"), {
    target: { value: "41" },
  });
  fireEvent.click(screen.getByRole("button", { name: /^训练$/ }));
  expect(screen.queryByLabelText("seed 值")).toBeNull();
  fireEvent.change(screen.getByLabelText("搜索配置字段"), {
    target: { value: "load_checkpoint.enabled" },
  });
  expect(
    screen.queryByLabelText("checkpoint.load_checkpoint.enabled 值"),
  ).toBeNull();
  fireEvent.click(screen.getByRole("switch"));
  await waitFor(() =>
    expect(
      screen.getByLabelText("checkpoint.load_checkpoint.enabled 值"),
    ).toBeTruthy(),
  );
  const values = JSON.parse(screen.getByTestId("values").textContent!);
  expect(values.edits[fieldKey("seed")].text).toBe("41");
  expect(
    values.edits[fieldKey("checkpoint.load_checkpoint.enabled")].text,
  ).toBe("false");
});
