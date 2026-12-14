import { useEffect, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Alert, Button, Segmented, Space } from "antd";
import { request } from "../api/client";
import { logPage } from "../api/workspace";
import { ApiFailure } from "./ApiFailure";
export const LOG_LIMIT = 200000;
export function appendLog(old: string, chunk: string) {
  return (old + chunk).slice(-LOG_LIMIT);
}
type Buffer = {
  text: string;
  offset: number;
  generation: string | null;
  hasMore: boolean;
  gap: string | null;
  trimmed: boolean;
  available: boolean;
};
export function LogViewer({
  token,
  taskId,
}: {
  token: string;
  taskId: string;
}) {
  const cache = useQueryClient(),
    [stream, setStream] = useState("stdout"),
    [follow, setFollow] = useState(true);
  const box = useRef<HTMLPreElement>(null);
  const key = ["logs", taskId, stream];
  const log = useQuery<Buffer>({
    queryKey: key,
    queryFn: async () => {
      const previous = cache.getQueryData<Buffer>(key);
      const params = new URLSearchParams({
        stream,
        offset: String(previous?.offset ?? 0),
        max_bytes: "65536",
      });
      if (previous?.generation) params.set("generation", previous.generation);
      const page = await request(
        token,
        `/tasks/${taskId}/logs?${params}`,
        logPage,
      );
      if (page.gap)
        return {
          text: "",
          offset: 0,
          generation: page.generation,
          hasMore: true,
          gap: String(page.gap.reason),
          trimmed: false,
          available: page.available,
        };
      const combined = (previous?.text ?? "") + page.text;
      return {
        text: appendLog(previous?.text ?? "", page.text),
        offset: page.next_offset,
        generation: page.generation,
        hasMore: page.has_more,
        gap: previous?.gap ?? null,
        trimmed: !!previous?.trimmed || combined.length > LOG_LIMIT,
        available: page.available,
      };
    },
    enabled: !!token,
    refetchInterval: (q) => (q.state.data?.hasMore ? 250 : 1500),
    gcTime: 60000,
  });
  useEffect(() => {
    if (follow && box.current) box.current.scrollTop = box.current.scrollHeight;
  }, [log.data?.text, follow]);
  return (
    <section className="panel">
      <div className="panel-title">
        <h2>训练日志</h2>
        <Space>
          <Segmented
            aria-label="日志流"
            options={["stdout", "stderr"]}
            value={stream}
            onChange={(v) => setStream(String(v))}
          />
          <Button onClick={() => setFollow(!follow)}>
            {follow ? "暂停自动滚动" : "跟随最新日志"}
          </Button>
        </Space>
      </div>
      <p className="muted">
        仅控制页面滚动；日志继续读取，训练继续执行。按字节游标补偿，最多保留最近{" "}
        {LOG_LIMIT.toLocaleString()} 个字符。
      </p>
      <ApiFailure error={log.error} />
      {log.data?.gap && (
        <Alert
          type="warning"
          title={`日志发生代际变化，已重新读取：${log.data.gap}`}
        />
      )}
      <pre
        ref={box}
        className="log-view"
        aria-label={`${stream} 日志`}
        onScroll={() => {
          if (
            box.current &&
            box.current.scrollHeight -
              box.current.scrollTop -
              box.current.clientHeight >
              50
          )
            setFollow(false);
        }}
      >
        {log.data?.text ||
          (log.data?.available ? "等待新日志…" : "尚无此日志文件")}
      </pre>
      {log.data?.trimmed && (
        <small className="muted">仅显示尾部；原始日志仍保存在任务目录。</small>
      )}
    </section>
  );
}
