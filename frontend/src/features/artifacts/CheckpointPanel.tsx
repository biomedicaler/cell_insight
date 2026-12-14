import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Alert, Button, Input, Modal, Select, Space, Table, Tag } from "antd";
import { Link, useNavigate } from "react-router-dom";
import { request } from "../../api/client";
import { durableCreate, pendingCreation } from "../../api/durable";
import { artifactList, type Artifact } from "../../api/workspace";
import { taskContract, type Task } from "../../api/types";
import { TaskActions } from "../../components/TaskActions";
import { TaskStatus } from "../../components/TaskStatus";
import { ApiFailure } from "../../components/ApiFailure";
import { JsonEvidence } from "../../components/JsonEvidence";
export function CheckpointPanel({
  token,
  runId,
}: {
  token: string;
  runId: string;
}) {
  const cache = useQueryClient(),
    navigate = useNavigate();
  const [offset, setOffset] = useState(0),
    [selected, setSelected] = useState<Artifact | null>(null),
    [mode, setMode] = useState("full"),
    [overrides, setOverrides] = useState("{}");
  const [pinId, setPinId] = useState(() =>
    localStorage.getItem(`cell-insight.pin-job.${runId}`),
  );
  const artifacts = useQuery({
    queryKey: ["artifacts", runId, offset],
    queryFn: () =>
      request(
        token,
        `/artifacts?run_id=${runId}&include_pins=true&limit=20&offset=${offset}`,
        artifactList,
      ),
    enabled: !!token,
    refetchInterval: 2000,
  });
  const job = useQuery({
    queryKey: ["task", pinId],
    queryFn: () => request(token, `/tasks/${pinId}`, taskContract),
    enabled: !!token && !!pinId,
    refetchInterval: 2000,
  });
  const pin = useMutation({
    mutationFn: (id: string) =>
      durableCreate(token, `/artifacts/${id}/pin`, {}, `pin.${id}`),
    onSuccess: (data) => {
      setPinId(data.task.id);
      localStorage.setItem(`cell-insight.pin-job.${runId}`, data.task.id);
      cache.setQueryData(["task", data.task.id], data.task);
    },
  });
  const resume = useMutation({
    mutationFn: async () => {
      const edits: unknown = JSON.parse(overrides);
      if (!edits || typeof edits !== "object" || Array.isArray(edits))
        throw new Error("覆盖配置必须是 JSON 对象。");
      return durableCreate(
        token,
        `/runs/${runId}/resume`,
        { checkpoint_artifact_id: selected!.id, mode, overrides: edits },
        `resume.${runId}.${selected!.id}`,
      );
    },
    onSuccess: (data) => {
      setSelected(null);
      navigate(`/training/tasks/${data.task.id}`);
    },
  });
  return (
    <section className="panel">
      <div className="panel-title">
        <h2>Checkpoints / Artifacts</h2>
        <Button onClick={() => void artifacts.refetch()}>刷新产物</Button>
      </div>
      <p className="muted">
        COMMITTED 表示提交时字节已核验。先固定所选版本，再从该 pin 创建恢复
        Run；full 兼容性由后端预检判定。
      </p>
      <ApiFailure error={artifacts.error ?? pin.error} />
      <Table
        rowKey="id"
        pagination={false}
        dataSource={artifacts.data?.items}
        scroll={{ x: 750 }}
        columns={[
          {
            title: "名称 / 身份",
            render: (_, a) => (
              <>
                <strong>{a.logical_name}</strong>
                <small className="block muted">{a.id}</small>
              </>
            ),
          },
          {
            title: "状态",
            render: (_, a) => (
              <>
                <Tag>{a.status}</Tag>
                {a.pinned && <Tag color="purple">PINNED</Tag>}
              </>
            ),
          },
          {
            title: "操作",
            render: (_, a) => {
              const actions = (a.allowed_actions ?? []) as string[];
              return (
                <Space>
                  {actions.includes("pin") && (
                    <Button
                      loading={pin.isPending}
                      onClick={() => pin.mutate(a.id)}
                    >
                      固定此版本
                    </Button>
                  )}
                  {actions.includes("resume") && (
                    <Button
                      onClick={() => {
                        const pending = pendingCreation(
                          `resume.${runId}.${a.id}`,
                        );
                        setSelected(a);
                        setMode(String(pending?.body.mode ?? "full"));
                        setOverrides(
                          JSON.stringify(
                            pending?.body.overrides ?? {},
                            null,
                            2,
                          ),
                        );
                        resume.reset();
                      }}
                    >
                      创建恢复 Run
                    </Button>
                  )}
                  <JsonEvidence title="元数据" value={a} />
                </Space>
              );
            },
          },
        ]}
      />
      <Space className="spaced">
        <Button
          disabled={!offset}
          onClick={() => setOffset((x) => Math.max(0, x - 20))}
        >
          上一页
        </Button>
        <Button
          disabled={artifacts.data?.items.length !== 20}
          onClick={() => setOffset((x) => x + 20)}
        >
          下一页
        </Button>
      </Space>
      {job.data && (
        <div className="pin-job">
          <h3>所选版本的 pin 任务</h3>
          <TaskStatus task={job.data} />
          <TaskActions token={token} task={job.data} />
          <Link to={`/training/tasks/${job.data.id}`}>查看 pin 执行日志</Link>
        </div>
      )}
      <ApiFailure error={job.error} />
      <Modal
        title="从选定 Checkpoint 创建新 Run"
        open={!!selected}
        onCancel={() => setSelected(null)}
        onOk={() => resume.mutate()}
        okText="预检并创建恢复 Run"
        confirmLoading={resume.isPending}
      >
        <p>
          选定 pin：<code>{selected?.id}</code>
        </p>
        <Select
          virtual={false}
          aria-label="恢复模式"
          className="full-width"
          value={mode}
          onChange={setMode}
          options={[
            { value: "full", label: "full · 恢复优化器、调度器与 epoch" },
            {
              value: "weights_only",
              label: "weights-only · 仅加载权重，从头计数",
            },
          ]}
        />
        <p className="muted">
          这是一个新 Run，不是进程内暂停。覆盖使用 dotted path JSON；full 的总
          epochs 应大于已完成 epoch。最终规则与兼容性由 Python 校验。
        </p>
        <Input.TextArea
          aria-label="恢复配置覆盖"
          value={overrides}
          onChange={(e) => setOverrides(e.target.value)}
          autoSize={{ minRows: 5, maxRows: 16 }}
        />
        <ApiFailure error={resume.error} />
      </Modal>
    </section>
  );
}
