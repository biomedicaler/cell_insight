import { useQuery } from "@tanstack/react-query";
import { Alert, Tag } from "antd";
import { request } from "../api/client";
import { resourcesContract } from "../api/workspace";
import { ApiFailure } from "./ApiFailure";
const bytes = (n: number | null | undefined) =>
  n == null ? "未知" : `${(n / 1024 ** 3).toFixed(1)} GiB`;
export function ResourcePanel({ token }: { token: string }) {
  const resources = useQuery({
    queryKey: ["resources"],
    queryFn: () => request(token, "/resources", resourcesContract),
    enabled: !!token,
    refetchInterval: 3000,
  });
  return (
    <section className="panel">
      <div className="panel-title">
        <h2>资源观察</h2>
        <small>{resources.data?.sampled_at ?? "尚未采样"}</small>
      </div>
      <ApiFailure error={resources.error} />
      <div className="resource-grid">
        <div>
          <span>可用内存</span>
          <strong>{bytes(resources.data?.ram_available_bytes)}</strong>
        </div>
        <div>
          <span>工作区可用磁盘</span>
          <strong>{bytes(resources.data?.disk_free_bytes)}</strong>
        </div>
        {resources.data?.gpus.map((g) => (
          <div key={g.uuid}>
            <span>{g.name}</span>
            <strong>
              {g.utilization_percent == null
                ? "未知"
                : `${g.utilization_percent}%`}
            </strong>
            <small>
              显存 {g.memory_used_mib ?? "未知"} /{" "}
              {g.memory_total_mib ?? "未知"} MiB
            </small>
          </div>
        ))}
      </div>
      {resources.data?.gpu_status !== "observed" && (
        <Tag>GPU 数据未知 / 无可用观察</Tag>
      )}
      {resources.data?.reservations.map((r, i) => (
        <Tag key={i} color="blue">
          {String(r.reserved_resource)} · {String(r.task_id)}
        </Tag>
      ))}
      <p className="muted">
        资源观察不代表可调度许可；执行资源以服务端互斥锁与 reservation
        为准。离线或采样失败不显示为 0。
      </p>
      {resources.data?.errors.map((e) => (
        <Alert type="warning" title={e} key={e} />
      ))}
    </section>
  );
}
