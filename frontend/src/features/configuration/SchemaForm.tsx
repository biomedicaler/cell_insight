import { Controller, type Control } from "react-hook-form";
import { Input, Select, Switch, Tag } from "antd";
import type { Diagnostic, Resolution, Schema } from "../../api/types";
import {
  emptyEdit,
  fieldsOf,
  getPath,
  inputKind,
  pointerPath,
  valueText,
  type Edit,
} from "./draft";
import { useUI } from "../../app/ui";

export interface FormValues {
  edits: Record<string, Edit>;
  yaml: string;
  trustedPaths: string;
}
export function SchemaForm({
  schema,
  control,
  errors,
  resolution,
  disabled,
}: {
  schema: Schema;
  control: Control<FormValues>;
  errors: Diagnostic[];
  resolution?: Resolution;
  disabled: boolean;
}) {
  const { group, setGroup, search, setSearch, advanced, setAdvanced } = useUI();
  const fields = fieldsOf(schema);
  const visible = fields.filter(
    (f) =>
      (advanced || !f.ui.advanced) &&
      (search
        ? (f.path + " " + f.ui.label)
            .toLowerCase()
            .includes(search.toLowerCase())
        : f.ui.group === group),
  );
  return (
    <div className="schema-form">
      <div className="form-toolbar">
        <Input
          aria-label="搜索配置字段"
          placeholder="搜索字段名称或路径…"
          value={search}
          allowClear
          onChange={(e) => setSearch(e.target.value)}
        />
        <label className="advanced">
          <Switch size="small" checked={advanced} onChange={setAdvanced} />{" "}
          高级字段
        </label>
      </div>
      <div className="field-layout">
        <nav className="groups" aria-label="配置分组">
          {schema.ui_schema.groups.map((g) => (
            <button
              key={g.id}
              type="button"
              className={!search && g.id === group ? "selected" : ""}
              onClick={() => {
                setSearch("");
                setGroup(g.id);
              }}
            >
              {g.label}
            </button>
          ))}
        </nav>
        <div className="fields">
          <div className="group-heading">
            <h3>
              {search
                ? "搜索结果"
                : (schema.ui_schema.groups.find((g) => g.id === group)?.label ??
                  "配置项")}
            </h3>
            <span>{visible.length} 个字段</span>
          </div>
          {visible.length === 0 && (
            <p className="muted">没有匹配的字段；可以开启高级字段。</p>
          )}
          {visible.map((f) => {
            const error = errors.filter(
              (e) =>
                e.path &&
                (pointerPath(e.path) === f.path ||
                  e.related_paths?.some((p) => pointerPath(p) === f.path)),
            );
            const inherited = getPath(resolution?.canonical_authored, f.path);
            const kind = inputKind(f);
            const nullable = (
              Array.isArray(f.schema.type) ? f.schema.type : [f.schema.type]
            ).includes("null");
            return (
              <Controller
                key={f.key}
                name={`edits.${f.key}`}
                control={control}
                defaultValue={emptyEdit}
                render={({ field }) => {
                  const edit = field.value ?? emptyEdit;
                  const blocked = disabled || f.schema.readOnly;
                  const update = (text: string) =>
                    field.onChange({ ...edit, text });
                  const valueLabel = `${f.path} 值`;
                  return (
                    <section
                      className={`config-field ${error.length ? "field-error" : ""}`}
                      data-field={f.path}
                    >
                      <div className="field-label">
                        <label htmlFor={`value-${f.key}`}>{f.ui.label}</label>
                        {f.ui.advanced && <Tag variant="filled">高级</Tag>}
                        <Select
                          aria-label={`${f.path} 来源`}
                          value={edit.mode}
                          disabled={blocked}
                          popupMatchSelectWidth={false}
                          options={[
                            { value: "inherit", label: "继承 YAML / 默认值" },
                            ...(nullable
                              ? [{ value: "null", label: "显式 null" }]
                              : []),
                            { value: "value", label: "设置值" },
                          ]}
                          onChange={(mode) =>
                            field.onChange({
                              mode,
                              text:
                                edit.mode === "inherit"
                                  ? valueText(
                                      f,
                                      inherited === undefined
                                        ? f.schema.default
                                        : inherited,
                                    )
                                  : edit.text,
                            })
                          }
                        />
                      </div>
                      <code className="field-path">{f.path}</code>
                      {f.ui.description && (
                        <p className="field-description">{f.ui.description}</p>
                      )}
                      {edit.mode === "value" &&
                        (kind === "select" ? (
                          <Select
                            aria-label={valueLabel}
                            id={`value-${f.key}`}
                            value={edit.text}
                            disabled={blocked}
                            onChange={update}
                            options={f.schema
                              .enum!.filter((v) => v !== null)
                              .map((v) => ({
                                value: JSON.stringify(v),
                                label: String(v),
                              }))}
                          />
                        ) : kind === "boolean" ? (
                          <Select
                            aria-label={valueLabel}
                            id={`value-${f.key}`}
                            value={edit.text}
                            disabled={blocked}
                            onChange={update}
                            options={[
                              { value: "true", label: "true · 开启" },
                              { value: "false", label: "false · 关闭" },
                            ]}
                          />
                        ) : kind === "json" ? (
                          <Input.TextArea
                            id={`value-${f.key}`}
                            aria-label={valueLabel}
                            className="code-input"
                            value={edit.text}
                            disabled={blocked}
                            onChange={(e) => update(e.target.value)}
                            autoSize={{ minRows: 3, maxRows: 12 }}
                          />
                        ) : (
                          <Input
                            id={`value-${f.key}`}
                            aria-label={valueLabel}
                            value={edit.text}
                            disabled={blocked}
                            inputMode={
                              kind === "number" ? "decimal" : undefined
                            }
                            onChange={(e) => update(e.target.value)}
                          />
                        ))}
                      {edit.mode === "null" && (
                        <div className="inherited">
                          null <span>显式空值，将交由 Python 校验</span>
                        </div>
                      )}
                      {edit.mode === "inherit" && (
                        <div className="inherited">
                          <span>
                            {inherited === undefined
                              ? "默认参考"
                              : "YAML 解析值"}
                          </span>
                          <code>
                            {JSON.stringify(
                              inherited === undefined
                                ? f.schema.default
                                : inherited,
                            ) ?? "未指定"}
                          </code>
                        </div>
                      )}
                      {error.map((e, i) => (
                        <p key={i} role="alert" className="error-text">
                          {e.message}
                        </p>
                      ))}
                    </section>
                  );
                }}
              />
            );
          })}
          <p className="muted form-note">
            “继承”仅移除该字段的表单覆盖；YAML 中的值仍有效。所有训练约束由后端
            Python 校验。
          </p>
        </div>
      </div>
    </div>
  );
}
