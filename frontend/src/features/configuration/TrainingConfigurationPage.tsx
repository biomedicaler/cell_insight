import { useEffect, useMemo, useRef, useState } from "react";
import { Controller, useForm, useWatch } from "react-hook-form";
import { Link, useSearchParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Alert, Button, Input, Select, Spin, Tabs, Tag } from "antd";
import { request, ApiError } from "../../api/client";
import {
  catalogContract,
  creationContract,
  experimentsContract,
  exportContract,
  preparationContract,
  resolutionContract,
  schemaContract,
  taskContract,
  type ConfigurationInput,
  type Schema,
} from "../../api/types";
import { useUI } from "../../app/ui";
import {
  buildInput,
  draftStamp,
  registeredEdits,
  fieldsOf,
  loadDraft,
  pointerPath,
  saveDraft,
  type Draft,
  type Ticket,
} from "./draft";
import { SchemaForm, type FormValues } from "./SchemaForm";
import { ConfigurationDiff } from "./ConfigurationDiff";
import { PreflightPanel, Diagnostics } from "./PreflightPanel";
import { PresetPanel } from "./PresetPanel";

export function TrainingConfigurationPage() {
  const token = useUI((s) => s.token);
  const [params, setParams] = useSearchParams();
  const model = params.get("model") ?? "";
  const setModel = (name: string) =>
    setParams({ model: name }, { replace: true });
  const catalog = useQuery({
    queryKey: ["catalog"],
    queryFn: () => request(token, "/catalog/models", catalogContract),
    enabled: !!token,
  });
  const selected =
    model ||
    catalog.data?.items.find((m) => m.configuration_available)?.name ||
    "";
  const schema = useQuery({
    queryKey: ["schema", selected],
    queryFn: () =>
      request(
        token,
        `/configurations/schema?model_name=${encodeURIComponent(selected)}&mode=train`,
        schemaContract,
      ),
    enabled: !!token && !!selected,
  });
  const [loaded, setLoaded] = useState<{ model: string; id: number }>();
  const [loadError, setLoadError] = useState("");
  return (
    <main className="page">
      {loadError && (
        <Alert
          type="error"
          title={loadError}
          closable
          onClose={() => setLoadError("")}
        />
      )}
      <div className="page-heading">
        <div>
          <div className="eyebrow">TRAINING WORKSPACE</div>
          <h1>配置一次，清晰地开始训练</h1>
          <p>从 Python 配置到独立 Worker，每一步都有可检查的依据。</p>
        </div>
        <Tag color="purple" variant="filled">
          Phase 1 · 配置工作区
        </Tag>
      </div>
      <div className="workflow">
        <span>
          <b>01</b> 选择与配置
        </span>
        <span>
          <b>02</b> 解析与预检
        </span>
        <span>
          <b>03</b> 创建并提交
        </span>
      </div>
      {!token ? (
        <div className="connection-empty">
          <span className="empty-symbol">◌</span>
          <h2>连接你的本地训练环境</h2>
          <p>使用右上角“连接后端”设置会话密钥，再读取模型与配置 Schema。</p>
          <code>
            python -B -m workbench --workspace &lt;绝对路径&gt;
            --enable-task-management
            <br />
            --dev-origin http://127.0.0.1:5173
          </code>
        </div>
      ) : (
        <>
          <div className="model-bar">
            <label htmlFor="model-select">模型</label>
            <Select
              id="model-select"
              virtual={false}
              aria-label="模型"
              value={selected || undefined}
              onChange={setModel}
              options={catalog.data?.items.map((m) => ({
                value: m.name,
                label: m.name,
                disabled: !m.configuration_available || !m.training_declared,
              }))}
            />
            <span className="muted">已注册 Pipeline</span>
            <Tag>
              {catalog.data?.items.find((m) => m.name === selected)
                ?.pipeline_type ?? "等待读取"}
            </Tag>
            <span className="model-note">
              模型声明可用性由后端提供；运行时能力以预检和执行结果为准。
            </span>
          </div>
          {[catalog.error, schema.error].filter(Boolean).map((e, i) => (
            <Alert
              key={i}
              type="error"
              title={e!.message}
              action={
                <Button
                  onClick={() => {
                    void catalog.refetch();
                    void schema.refetch();
                  }}
                >
                  重试
                </Button>
              }
            />
          ))}
          {schema.isPending ? (
            <Spin />
          ) : (
            schema.data && (
              <ConfigurationWorkspace
                key={`${selected}:${token}:${loaded?.model === selected ? loaded.id : 0}`}
                token={token}
                schema={schema.data}
                onReload={async () => (await schema.refetch()).data}
                onPreset={(m, yaml, hash) => {
                  const previous = loadDraft(m, hash);
                  if (previous.ticket) {
                    setLoadError(
                      `${m} 存在已冻结或待确认的创建请求。请先切换该模型并显式复制到新草稿。`,
                    );
                    return;
                  }
                  if (
                    !saveDraft({
                      ...previous,
                      yaml,
                      edits: {},
                      schemaHash: hash,
                      ticket: undefined,
                    })
                  ) {
                    setLoadError("无法保存模板草稿，请检查浏览器本地存储。");
                    return;
                  }
                  setLoaded({ model: m, id: Date.now() });
                  setModel(m);
                }}
              />
            )
          )}
        </>
      )}
    </main>
  );
}

function ConfigurationWorkspace({
  token,
  schema,
  onReload,
  onPreset,
}: {
  token: string;
  schema: Schema;
  onReload: () => Promise<Schema | undefined>;
  onPreset: (model: string, yaml: string, hash: string) => void;
}) {
  const client = useQueryClient();
  const { setSearch, setAdvanced } = useUI();
  const [initial] = useState(() =>
    loadDraft(schema.model_name, schema.schema_hash),
  );
  const [schemaHash, setSchemaHash] = useState(initial.schemaHash);
  const [ticket, setTicket] = useState<Ticket | undefined>(initial.ticket);
  const { control, reset } = useForm<FormValues>({
    defaultValues: {
      yaml: initial.yaml,
      edits: initial.edits,
      trustedPaths: initial.trustedPaths,
    },
    shouldUnregister: false,
  });
  const values = useWatch({ control }) as FormValues;
  const draft: Draft = useMemo(
    () => ({
      version: 1,
      model: schema.model_name,
      schemaHash,
      yaml: values.yaml ?? "",
      edits: registeredEdits(values.edits ?? {}),
      trustedPaths: values.trustedPaths ?? "",
      ...(ticket ? { ticket } : {}),
    }),
    [schema.model_name, schemaHash, values, ticket],
  );
  const [stored, setStored] = useState(true);
  const [notice, setNotice] = useState("");
  const [tab, setTab] = useState("form");
  const stamp = draftStamp(draft);
  const latestDraft = useRef(draft);
  latestDraft.current = draft;
  useEffect(() => {
    setStored(saveDraft(draft));
  }, [draft]);
  const parsed = useMemo(() => {
    try {
      return { input: buildInput(draft, schema), error: "" };
    } catch (e) {
      return { input: undefined, error: (e as Error).message };
    }
  }, [draft, schema]);
  const stale = schemaHash !== schema.schema_hash;
  const locked = !!ticket;
  const [baseline, setBaseline] = useState<ConfigurationInput>(() => ({
    model_name: schema.model_name,
    mode: "train",
    schema_hash: schema.schema_hash,
    ...(initial.yaml ? { yaml_text: initial.yaml } : { authored: {} }),
    overrides: {},
  }));
  const resolve = useMutation({
    mutationFn: async (v: { stamp: string; input: ConfigurationInput }) => ({
      stamp: v.stamp,
      value: await request(
        token,
        "/configurations/resolve",
        resolutionContract,
        v.input,
      ),
    }),
  });
  const resolved =
    resolve.data?.stamp === stamp ? resolve.data.value : undefined;
  const prepare = useMutation({
    mutationFn: async (v: {
      stamp: string;
      input: ConfigurationInput;
      trusted: string[];
    }) => ({
      stamp: v.stamp,
      value: await request(token, "/training-inputs", preparationContract, {
        configuration: v.input,
        trusted_weight_paths: v.trusted,
      }),
    }),
  });
  const prepared =
    prepare.data?.stamp === stamp ? prepare.data.value : undefined;
  const exportYaml = useMutation({
    mutationFn: () =>
      request(token, "/configurations/export", exportContract, {
        configuration: parsed.input,
        kind: "template",
        include_resume: false,
      }),
    onSuccess: (data) => {
      const url = URL.createObjectURL(
        new Blob([data.yaml_text], { type: "application/yaml;charset=utf-8" }),
      );
      const a = document.createElement("a");
      a.href = url;
      a.download = `${schema.model_name}-template.yaml`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      setNotice(
        `YAML 模板已导出${data.omitted_paths.length ? "；已省略 " + data.omitted_paths.join(", ") : ""}`,
      );
    },
  });
  const experiments = useQuery({
    queryKey: ["experiments"],
    queryFn: () =>
      request(
        token,
        "/experiments?archived=false&limit=100&offset=0",
        experimentsContract,
      ),
  });
  const [experiment, setExperiment] = useState("");
  const experimentId = experiment || experiments.data?.items[0]?.id || "";
  const task = useQuery({
    queryKey: ["task", ticket?.taskId],
    queryFn: () => request(token, `/tasks/${ticket!.taskId}`, taskContract),
    enabled: !!ticket?.taskId,
    refetchInterval: (q) =>
      q.state.data &&
      ["COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"].includes(
        q.state.data.state,
      )
        ? false
        : 2000,
  });
  const create = useMutation({
    mutationFn: async (t: Ticket) =>
      request(
        token,
        `/training-inputs/${t.preparationId}/tasks`,
        creationContract,
        { experiment_id: t.experimentId, priority: 0 },
        { "Idempotency-Key": t.key },
      ),
    onSuccess: (data, t) => {
      const next = { ...t, taskId: data.task.id };
      saveDraft({ ...latestDraft.current, ticket: next });
      setTicket(next);
      client.setQueryData(["task", data.task.id], data.task);
    },
  });
  const submit = useMutation({
    mutationFn: async () => {
      const fresh = await request(
        token,
        `/tasks/${ticket!.taskId}`,
        taskContract,
      );
      if (fresh.state !== "CREATED") return fresh;
      return request(token, `/tasks/${fresh.id}/submit`, taskContract, {
        expected_version: fresh.version,
      });
    },
    onSuccess: (data) => {
      client.setQueryData(["task", data.id], data);
      void task.refetch();
    },
    onError: () => {
      void task.refetch();
    },
  });
  const busy =
    resolve.isPending ||
    prepare.isPending ||
    create.isPending ||
    submit.isPending;
  const disabled = locked || busy;
  const serverError = [
    resolve.error,
    prepare.error,
    exportYaml.error,
    create.error,
    submit.error,
    task.error,
    experiments.error,
  ].find(Boolean);
  const errors =
    resolved?.errors ??
    (serverError instanceof ApiError ? serverError.details : []);
  const locate = (path: string) => {
    setAdvanced(true);
    setSearch(pointerPath(path));
    setTab("form");
  };
  const known = new Set(fieldsOf(schema).map((f) => f.key));
  const unknown = Object.keys(draft.edits).filter((k) => !known.has(k));
  function createTask() {
    const t =
      ticket ??
      (prepared?.preparation_id && experimentId
        ? {
            preparationId: prepared.preparation_id,
            key: crypto.randomUUID(),
            experimentId,
          }
        : undefined);
    if (!t) return;
    if (!saveDraft({ ...draft, ticket: t })) {
      setNotice(
        "浏览器无法保存创建请求身份，暂未发送请求。请启用本地存储后重试。",
      );
      return;
    }
    setTicket(t);
    create.mutate(t);
  }
  function newDraft() {
    setTicket(undefined);
    reset({
      yaml: draft.yaml,
      edits: draft.edits,
      trustedPaths: draft.trustedPaths,
    });
    resolve.reset();
    prepare.reset();
    create.reset();
    submit.reset();
    setNotice("已新建草稿。已有任务保持原状；修改后请重新解析与预检。");
  }
  return (
    <>
      <div className="draft-bar">
        <div>
          <span className={`status-dot ${resolved?.valid ? "ok" : ""}`} />
          {locked
            ? "已冻结的任务输入"
            : resolved?.valid
              ? "当前配置已解析"
              : "草稿 · 待解析"}
          <small>
            {stored ? "已保存到此浏览器" : "本地保存失败，请导出 YAML"} · Schema{" "}
            {schemaHash.slice(0, 8)}
          </small>
        </div>
        <div className="button-row">
          <PresetPanel
            token={token}
            configuration={parsed.input}
            disabled={disabled || stale}
            onLoad={onPreset}
          />
          <Button
            disabled={disabled || stale || !parsed.input}
            loading={exportYaml.isPending}
            onClick={() => exportYaml.mutate()}
          >
            导出 YAML
          </Button>
          <Button
            disabled={disabled}
            onClick={() => {
              reset({ yaml: "", edits: {}, trustedPaths: "" });
              setNotice("本模型草稿已清空。");
            }}
          >
            清空草稿
          </Button>
        </div>
      </div>
      {notice && (
        <Alert
          closable
          onClose={() => setNotice("")}
          title={notice}
          type="info"
        />
      )}
      {stale && (
        <Alert
          type="warning"
          title="草稿 Schema 已过期"
          description="保留全部字段和 YAML；载入当前 Schema 后必须重新解析、预检。"
          action={
            <Button
              disabled={locked}
              onClick={async () => {
                const current = await onReload();
                if (current) setSchemaHash(current.schema_hash);
                resolve.reset();
                prepare.reset();
              }}
            >
              采用当前 Schema
            </Button>
          }
        />
      )}
      {serverError && (
        <Alert
          type="error"
          title={serverError.message}
          action={
            serverError instanceof ApiError &&
            ["SCHEMA_CHANGED", "CONFIGURATION_CODE_CHANGED"].includes(
              serverError.code,
            ) ? (
              <Button
                disabled={locked}
                onClick={() => {
                  void onReload();
                }}
              >
                重新读取 Schema
              </Button>
            ) : undefined
          }
          description={
            serverError instanceof ApiError
              ? `${serverError.code}${serverError.requestId ? " · " + serverError.requestId : ""}`
              : undefined
          }
        />
      )}{" "}
      {parsed.error && <Alert type="error" title={parsed.error} />}
      <div className="configuration-grid">
        <section className="editor-card">
          <div className="card-heading">
            <h2>训练配置</h2>
            <span className="muted">
              Python Schema · {fieldsOf(schema).length} 个可编辑字段
            </span>
          </div>
          <Tabs
            tabBarGutter={18}
            activeKey={tab}
            onChange={setTab}
            items={[
              {
                key: "form",
                label: "动态表单",
                children: (
                  <>
                    <SchemaForm
                      schema={schema}
                      control={control}
                      errors={errors}
                      resolution={resolved}
                      disabled={disabled}
                    />
                    {unknown.length > 0 && (
                      <Alert
                        type="warning"
                        title="保留了当前 Schema 未识别的覆盖值"
                        description={
                          <pre>
                            {JSON.stringify(
                              Object.fromEntries(
                                unknown.map((k) => [k, draft.edits[k]]),
                              ),
                              null,
                              2,
                            )}
                          </pre>
                        }
                      />
                    )}
                  </>
                ),
              },
              {
                key: "yaml",
                label: "YAML 源配置",
                children: (
                  <div className="yaml-panel">
                    <label
                      className={`file-button ${disabled ? "disabled" : ""}`}
                    >
                      导入本地 YAML
                      <input
                        type="file"
                        accept=".yaml,.yml,text/yaml,application/yaml"
                        disabled={disabled}
                        onChange={async (e) => {
                          const file = e.target.files?.[0];
                          e.target.value = "";
                          if (!file) return;
                          if (file.size > 1_000_000) {
                            setNotice("YAML 超过 1 MB，请使用较小模板。");
                            return;
                          }
                          const text = await file.text();
                          reset({ ...values, yaml: text, edits: {} });
                          setNotice(
                            "YAML 已导入，表单覆盖已重置；请解析以检查字段和来源。",
                          );
                        }}
                      />
                    </label>
                    <p className="muted">
                      原文交由 Python
                      处理别名与变量。编辑源配置不会自动移除表单覆盖；导入文件会重置覆盖。
                    </p>
                    <Controller
                      name="yaml"
                      control={control}
                      render={({ field }) => (
                        <Input.TextArea
                          {...field}
                          aria-label="YAML 源配置"
                          className="code-input yaml-editor"
                          disabled={disabled}
                          spellCheck={false}
                          placeholder="# 粘贴 YAML，或使用动态表单编辑覆盖值"
                          autoSize={{ minRows: 20, maxRows: 40 }}
                        />
                      )}
                    />
                    <details>
                      <summary>当前表单覆盖</summary>
                      <pre>
                        {JSON.stringify(parsed.input?.overrides, null, 2)}
                      </pre>
                    </details>
                  </div>
                ),
              },
              {
                key: "resolved",
                label: "解析结果",
                children: (
                  <div className="yaml-panel">
                    {resolved ? (
                      <>
                        <Alert
                          type={resolved.valid ? "success" : "error"}
                          title={
                            resolved.valid ? "Python 校验通过" : "配置存在错误"
                          }
                        />
                        <Diagnostics
                          items={resolved.errors}
                          onLocate={locate}
                        />
                        <Diagnostics items={resolved.warnings} />
                        <h3>完整解析配置</h3>
                        <pre className="result-json">
                          {JSON.stringify(resolved.resolved_config, null, 2)}
                        </pre>
                        <details>
                          <summary>字段来源</summary>
                          <pre>
                            {JSON.stringify(resolved.provenance, null, 2)}
                          </pre>
                        </details>
                      </>
                    ) : (
                      <p className="muted">
                        先点击“解析配置”，此处仅显示与当前草稿一致的结果。
                      </p>
                    )}
                  </div>
                ),
              },
              {
                key: "diff",
                label: "配置 Diff",
                children: parsed.input ? (
                  <ConfigurationDiff
                    key={JSON.stringify(parsed.input)}
                    token={token}
                    before={baseline}
                    after={parsed.input}
                    onBaseline={() => setBaseline(parsed.input!)}
                    disabled={stale || busy}
                  />
                ) : (
                  <p className="muted">先修正输入语法。</p>
                ),
              },
            ]}
          />
        </section>
        <aside className="review-card">
          <div className="card-heading">
            <h2>检查与启动</h2>
            <Tag variant="filled">新 Run</Tag>
          </div>
          <div className="review-content">
            <h3>
              <span className="step-number">1</span> 解析配置
            </h3>
            <p className="muted">
              合并 Python 默认值、YAML 和表单覆盖，检查类型与跨字段约束。
            </p>
            <Button
              block
              disabled={disabled || stale || !parsed.input}
              loading={resolve.isPending}
              onClick={() => resolve.mutate({ stamp, input: parsed.input! })}
            >
              解析配置
            </Button>
            {resolved && (
              <div className="inline-result">
                <Tag color={resolved.valid ? "success" : "error"}>
                  {resolved.valid
                    ? "配置有效"
                    : `${resolved.errors.length} 项错误`}
                </Tag>
                <Button
                  type="link"
                  size="small"
                  onClick={() => setTab("resolved")}
                >
                  查看解析
                </Button>
              </div>
            )}
            {errors.length > 0 && (
              <Diagnostics items={errors} onLocate={locate} />
            )}
            <hr />
            <h3>
              <span className="step-number">2</span> Preflight
            </h3>
            <p className="muted">
              扫描主 / 辅 CSV、检查权重、路径和运行环境；通过后保存输入快照。
            </p>
            <details>
              <summary>显式信任本地权重路径</summary>
              <p className="muted">
                仅添加你信任的本地权重，每行一个绝对路径；路径同时应填写在配置的权重字段中。
              </p>
              <Controller
                name="trustedPaths"
                control={control}
                render={({ field }) => (
                  <Input.TextArea
                    {...field}
                    disabled={disabled}
                    aria-label="可信权重路径"
                    autoSize={{ minRows: 3, maxRows: 8 }}
                  />
                )}
              />
            </details>
            <Button
              block
              disabled={disabled || stale || !resolved?.valid}
              loading={prepare.isPending}
              onClick={() =>
                prepare.mutate({
                  stamp,
                  input: parsed.input!,
                  trusted: draft.trustedPaths
                    .split(/\r?\n/)
                    .map((s) => s.trim())
                    .filter(Boolean),
                })
              }
            >
              执行 Preflight
            </Button>
            {prepared && <PreflightPanel value={prepared} />}
            <hr />
            <h3>
              <span className="step-number">3</span> 创建与提交
            </h3>
            <label htmlFor="experiment-select">所属 Experiment</label>
            <Select
              id="experiment-select"
              aria-label="所属 Experiment"
              className="full-width spaced"
              disabled={disabled}
              value={experimentId || undefined}
              onChange={setExperiment}
              options={experiments.data?.items.map((e) => ({
                value: e.id,
                label: e.name,
              }))}
            />
            <div className="managed-note">
              <strong>输出由 Worker 托管</strong>
              <p>
                实际
                Run、Checkpoint、日志与结果目录在启动时分配。解析配置中的目录仅是提交输入；执行时会记录托管路径差异。
              </p>
            </div>
            {!ticket ? (
              <Button
                block
                type="primary"
                disabled={
                  busy ||
                  stale ||
                  !prepared?.report.passed ||
                  !prepared.preparation_id ||
                  !experimentId
                }
                onClick={createTask}
              >
                创建任务
              </Button>
            ) : (
              <>
                <Alert
                  type="info"
                  title={
                    ticket.taskId ? "任务已创建，输入已冻结" : "创建结果待确认"
                  }
                  description={
                    ticket.taskId ? (
                      <code>{ticket.taskId}</code>
                    ) : (
                      "重试将使用同一 preparation 与幂等键。"
                    )
                  }
                />
                {!ticket.taskId && (
                  <Button block loading={create.isPending} onClick={createTask}>
                    重试创建同一任务
                  </Button>
                )}
                {task.data && (
                  <div className="task-summary">
                    <Tag
                      color={
                        task.data.state === "COMPLETED" ? "success" : "blue"
                      }
                    >
                      {task.data.state}
                    </Tag>
                    <small>Run {task.data.run_id}</small>
                  </div>
                )}
                {ticket.taskId && (
                  <Button
                    block
                    type="primary"
                    loading={submit.isPending}
                    disabled={!task.data?.allowed_actions.includes("submit")}
                    onClick={() => submit.mutate()}
                  >
                    提交并启动
                  </Button>
                )}
                {ticket.taskId && (
                  <Link
                    className="block spaced"
                    to={`/training/tasks/${ticket.taskId}`}
                  >
                    进入训练监控
                  </Link>
                )}
                <Button
                  block
                  className="spaced"
                  disabled={busy}
                  onClick={newDraft}
                >
                  复制输入到新草稿
                </Button>
              </>
            )}
            <p className="privacy-note">
              草稿与创建请求身份保存在此浏览器。会话密钥不落盘；重新连接不会自动提交任务。
            </p>
          </div>
        </aside>
      </div>
    </>
  );
}
