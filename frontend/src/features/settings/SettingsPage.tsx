import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Alert, Button, Input, InputNumber } from "antd";
import { request } from "../../api/client";
import { settingsContract } from "../../api/workspace";
import { useUI } from "../../app/ui";
import { ApiFailure } from "../../components/ApiFailure";
import { JsonEvidence } from "../../components/JsonEvidence";
import type { z } from "zod";
export function SettingsPage() {
  const token = useUI((s) => s.token);
  const settings = useQuery({
    queryKey: ["settings"],
    queryFn: () => request(token, "/settings", settingsContract),
    enabled: !!token,
  });
  return (
    <main className="page">
      <div className="eyebrow">LOCAL SETTINGS</div>
      <h1>基础 Settings</h1>
      <p className="muted">
        执行偏好在之后的预检中冻结；已准备、排队和运行中的任务继续使用原快照。
      </p>
      <ApiFailure error={settings.error} />
      {!token && <p>请先连接本地后端。</p>}
      {settings.data && (
        <SettingsForm
          key={`${token}:${settings.data.version}`}
          token={token}
          settings={settings.data}
        />
      )}
    </main>
  );
}
function SettingsForm({
  token,
  settings,
}: {
  token: string;
  settings: z.infer<typeof settingsContract>;
}) {
  const cache = useQueryClient();
  const [python, setPython] = useState(settings.values.python_executable),
    [roots, setRoots] = useState(
      settings.values.allowed_input_roots.join("\n"),
    ),
    [timeout, setTimeoutValue] = useState<number | null>(
      settings.values.preflight_timeout_seconds,
    ),
    [rows, setRows] = useState<number | null>(
      settings.values.max_manifest_rows,
    );
  const save = useMutation({
    mutationFn: () =>
      request(
        token,
        "/settings",
        settingsContract,
        {
          expected_version: settings.version,
          values: {
            python_executable: python,
            allowed_input_roots: roots
              .split(/\r?\n/)
              .map((x) => x.trim())
              .filter(Boolean),
            preflight_timeout_seconds: timeout,
            max_manifest_rows: rows,
          },
        },
        undefined,
        { method: "PATCH" },
      ),
    onSuccess: () => void cache.invalidateQueries({ queryKey: ["settings"] }),
  });
  return (
    <section className="panel settings-form">
      <Alert
        type="info"
        title={`当前版本 ${settings.version} · 保存只影响后续预检`}
        description="解释器更改会执行一个固定的 Python 版本探针；依赖与设备仍由 Preflight 核验。不会重启当前 Worker。"
      />
      <label>
        训练 Python 解释器
        <Input
          aria-label="训练 Python 解释器"
          value={python}
          onChange={(e) => setPython(e.target.value)}
        />
      </label>
      <p className="muted">
        API / 控制进程解释器：{settings.control_python ?? "未知"}
      </p>
      <label>
        允许的输入根目录（每行一个）
        <Input.TextArea
          aria-label="允许的输入根目录"
          value={roots}
          onChange={(e) => setRoots(e.target.value)}
          rows={4}
        />
      </label>
      <p className="muted">
        为空时沿用现有本地路径规则。设置后，训练预检约束
        CSV、原始图像／标签及本地权重；托管工作区输出不属于外部输入。
      </p>
      <label>
        预检超时（秒）
        <InputNumber
          aria-label="预检超时"
          value={timeout}
          onChange={setTimeoutValue}
        />
      </label>
      <label>
        单个 Manifest 最大行数
        <InputNumber
          aria-label="Manifest 最大行数"
          value={rows}
          onChange={setRows}
        />
      </label>
      <ApiFailure error={save.error} />
      <Button
        type="primary"
        loading={save.isPending}
        onClick={() => save.mutate()}
      >
        保存后续任务设置
      </Button>
      <Button
        className="spaced"
        onClick={() => void cache.invalidateQueries({ queryKey: ["settings"] })}
      >
        重新读取设置
      </Button>
      <JsonEvidence title="后端 Settings 字段规格" value={settings.schema} />
    </section>
  );
}
