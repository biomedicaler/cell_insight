import { useQuery } from "@tanstack/react-query";
import { Alert, Tag } from "antd";
import { useParams } from "react-router-dom";
import { request } from "../../api/client";
import { object, taskContract } from "../../api/types";
import { useTaskEvents } from "../../api/events";
import { useUI } from "../../app/ui";
import { TaskStatus } from "../../components/TaskStatus";
import { TaskActions } from "../../components/TaskActions";
import { LogViewer } from "../../components/LogViewer";
import { MetricChart } from "../../components/MetricChart";
import { JsonEvidence } from "../../components/JsonEvidence";
import { ApiFailure } from "../../components/ApiFailure";
import { ResourcePanel } from "../../components/ResourcePanel";
export function TrainingMonitorPage() {
  const { taskId = "" } = useParams();
  const token = useUI((s) => s.token);
  const task = useQuery({
    queryKey: ["task", taskId],
    queryFn: () => request(token, `/tasks/${taskId}`, taskContract),
    enabled: !!token,
    refetchInterval: 2000,
  });
  const preflight = useQuery({
    queryKey: ["preflight", taskId],
    queryFn: () => request(token, `/tasks/${taskId}/preflight`, object),
    enabled: !!token,
    refetchInterval: 3000,
  });
  const stream = useTaskEvents(token, taskId);
  return (
    <main className="page">
      <div className="eyebrow">TRAINING MONITOR</div>
      <h1>训练监控</h1>
      <p className="muted">Task {taskId}</p>
      {!token && (
        <Alert
          type="info"
          title="请连接本地后端。重新连接不会自动启动或停止训练。"
        />
      )}
      <ApiFailure error={task.error} />
      {task.data && (
        <section className="panel">
          <div className="panel-title">
            <TaskStatus task={task.data} />
            <Tag color={stream.connection === "live" ? "green" : "gold"}>
              事件连接 · {stream.connection}
            </Tag>
          </div>
          <TaskActions key={taskId} token={token} task={task.data} />
          <div className="stop-evidence">
            <span>停止请求：{task.data.stop_requested_at ?? "未请求"}</span>
            <span>Worker 已收到：{task.data.stop_seen_at ?? "尚无确认"}</span>
            <span>安全边界确认：{task.data.stop_ack_at ?? "尚无确认"}</span>
          </div>
          <p className="muted">
            安全确认不等于进程已退出；FINALIZING
            期间仍需核验进程树与产物。关闭页面不停止训练。
          </p>
        </section>
      )}
      {stream.connection === "offline" && (
        <Alert
          type="warning"
          title="实时连接断开，正在重连并补偿历史；训练状态未知，保留最后一次观察。"
        />
      )}
      {stream.gap && (
        <Alert
          type="warning"
          title="检测到事件缺口／游标重置，已请求权威快照；缺口不是训练停止。"
        />
      )}
      {token && (
        <>
          {task.data?.run_id && (
            <MetricChart token={token} runId={task.data.run_id} />
          )}
          <LogViewer key={taskId} token={token} taskId={taskId} />
          <ResourcePanel token={token} />
          <section className="panel">
            <JsonEvidence
              title="Preflight / 排队等待原因"
              value={preflight.data}
            />
            <JsonEvidence
              title={`最近 ${stream.events.length} 条持久事件 · 游标 ${stream.cursor}`}
              value={stream.events}
            />
          </section>
        </>
      )}
    </main>
  );
}
