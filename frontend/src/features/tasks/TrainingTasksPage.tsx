import { useQuery } from "@tanstack/react-query";
import { Button, Select, Space, Table } from "antd";
import { Link, useSearchParams } from "react-router-dom";
import { request } from "../../api/client";
import { taskList } from "../../api/workspace";
import { useUI } from "../../app/ui";
import { TaskStatus } from "../../components/TaskStatus";
import { TaskActions } from "../../components/TaskActions";
import { ApiFailure } from "../../components/ApiFailure";
export function TrainingTasksPage() {
  const token = useUI((s) => s.token);
  const [params, setParams] = useSearchParams();
  const state = params.get("state") ?? "";
  const offset = Math.max(0, Number(params.get("offset")) || 0);
  const tasks = useQuery({
    queryKey: ["tasks", state, offset],
    queryFn: () =>
      request(
        token,
        `/tasks?limit=20&offset=${offset}${state ? `&state=${state}` : ""}`,
        taskList,
      ),
    enabled: !!token,
    refetchInterval: 2000,
  });
  return (
    <main className="page">
      <div className="page-heading">
        <div>
          <div className="eyebrow">TRAINING TASKS</div>
          <h1>训练任务</h1>
          <p className="muted">
            创建、排队、执行与收尾均以服务端状态为准。列表按服务端优先级和排队时间排序；资源等待原因在任务监控中查看。
          </p>
        </div>
        <Link to="/training/new">
          <Button type="primary">新建训练</Button>
        </Link>
      </div>
      {!token && <p>请先连接本地后端。</p>}
      <Space className="spaced" wrap>
        <Select
          virtual={false}
          style={{ width: 180 }}
          aria-label="任务状态筛选"
          value={state}
          onChange={(s) => setParams(s ? { state: s } : {})}
          options={[
            "",
            "CREATED",
            "PREFLIGHT",
            "QUEUED",
            "RUNNING",
            "FINALIZING",
            "COMPLETED",
            "FAILED",
            "CANCELLED",
            "INTERRUPTED",
          ].map((value) => ({ value, label: value || "全部状态" }))}
        />
        <Button onClick={() => void tasks.refetch()}>刷新</Button>
        <Button onClick={() => setParams({ state: "QUEUED" })}>
          查看等待队列
        </Button>
      </Space>
      <ApiFailure error={tasks.error} />
      <div className="panel">
        <Table
          rowKey="id"
          dataSource={tasks.data?.items}
          pagination={false}
          scroll={{ x: 960 }}
          columns={[
            {
              title: "任务 / Run",
              dataIndex: "id",
              render: (_, t) => (
                <>
                  <Link to={`/training/tasks/${t.id}`}>{t.id.slice(0, 8)}</Link>
                  <small className="block muted">
                    {t.kind} · {t.run_id?.slice(0, 8) ?? "无 Run"}
                  </small>
                </>
              ),
            },
            { title: "状态", render: (_, t) => <TaskStatus task={t} /> },
            { title: "优先级", dataIndex: "priority" },
            { title: "创建时间", dataIndex: "created_at" },
            {
              title: "操作",
              render: (_, t) => <TaskActions token={token} task={t} />,
            },
          ]}
          loading={tasks.isPending && !!token}
        />
        <Space className="spaced">
          <Button
            disabled={!offset}
            onClick={() =>
              setParams({ state, offset: String(Math.max(0, offset - 20)) })
            }
          >
            上一页
          </Button>
          <Button
            disabled={tasks.data?.items.length !== 20}
            onClick={() => setParams({ state, offset: String(offset + 20) })}
          >
            下一页
          </Button>
        </Space>
      </div>
    </main>
  );
}
