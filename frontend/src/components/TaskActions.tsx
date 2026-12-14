import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Button, Checkbox, Modal, Space } from "antd";
import { Link, useNavigate } from "react-router-dom";
import { request, ApiError } from "../api/client";
import { taskContract, type Task } from "../api/types";
import { operationCreation } from "../api/workspace";
import { definitiveRejection } from "../api/durable";
import { ApiFailure } from "./ApiFailure";
export function TaskActions({ token, task }: { token: string; task: Task }) {
  const cache = useQueryClient(),
    navigate = useNavigate();
  const [selected, setSelected] = useState<"stop" | "force_stop" | null>(null);
  const [save, setSave] = useState(true);
  const [pending, setPending] = useState<{
    action: string;
    key: string;
    body: Record<string, unknown>;
  } | null>(null);
  const action = useMutation({
    mutationFn: async (name: string) => {
      const storedKey = `cell-insight.action.${task.id}.${name}`;
      let operation = pending?.action === name ? pending : null;
      if (!operation) {
        try {
          operation = JSON.parse(localStorage.getItem(storedKey) ?? "null");
        } catch {
          /* no request yet */
        }
      }
      if (!operation) {
        const fresh = await request(token, `/tasks/${task.id}`, taskContract);
        if (
          !fresh.allowed_actions.includes(
            name as Task["allowed_actions"][number],
          )
        )
          throw new Error("任务状态已变更，请刷新后重试。");
        const key = crypto.randomUUID();
        operation = {
          action: name,
          key,
          body: {
            expected_version: fresh.version,
            ...(name === "cancel" || name === "stop" || name === "force_stop"
              ? { request_id: key }
              : {}),
            ...(name === "stop" || name === "force_stop"
              ? {
                  mode: name === "force_stop" ? "force" : "boundary",
                  save_checkpoint: name === "force_stop" ? false : save,
                }
              : {}),
          },
        };
      }
      localStorage.setItem(storedKey, JSON.stringify(operation));
      setPending(operation);
      if (name === "retry") {
        const created = await request(
          token,
          `/tasks/${task.id}/retry`,
          operationCreation,
          operation.body,
          { "Idempotency-Key": operation.key },
        );
        localStorage.removeItem(storedKey);
        navigate(`/training/tasks/${created.task.id}`);
        return created.task;
      }
      const endpoint = name === "force_stop" ? "stop" : name;
      for (let attempt = 0; attempt < 3; attempt++) {
        try {
          const result = await request(
            token,
            `/tasks/${task.id}/${endpoint}`,
            taskContract,
            operation.body,
          );
          localStorage.removeItem(storedKey);
          return result;
        } catch (error) {
          // Only an explicit CAS rejection proves this request did not commit.
          // Keep the request ID and stop choices; never rebase ambiguous errors.
          if (
            !(error instanceof ApiError) ||
            error.code !== "TASK_VERSION_CONFLICT" ||
            attempt === 2
          )
            throw error;
          const fresh = await request(token, `/tasks/${task.id}`, taskContract);
          cache.setQueryData(["task", task.id], fresh);
          if (
            !fresh.allowed_actions.includes(
              name as Task["allowed_actions"][number],
            )
          )
            throw error;
          operation = {
            ...operation,
            body: { ...operation.body, expected_version: fresh.version },
          };
          localStorage.setItem(storedKey, JSON.stringify(operation));
          setPending(operation);
        }
      }
      throw new Error("任务状态持续变化，请重新读取后操作。");
    },
    onSuccess: (result) => {
      setPending(null);
      setSelected(null);
      cache.setQueryData(["task", result.id], result);
      void cache.invalidateQueries({ queryKey: ["tasks"] });
    },
    onError: () => {
      void cache.invalidateQueries({ queryKey: ["task", task.id] });
      void cache.invalidateQueries({ queryKey: ["tasks"] });
    },
  });
  const labels: Record<string, string> = {
    submit: "提交并启动",
    cancel: "取消任务",
    stop: "请求安全停止",
    force_stop: "强制停止",
    retry: "从头重试（新 Run）",
  };
  return (
    <>
      <Space wrap>
        {task.allowed_actions.map((name) => (
          <Button
            key={name}
            disabled={action.isPending}
            type={name === "submit" ? "primary" : "default"}
            danger={name === "force_stop"}
            onClick={() =>
              name === "stop" || name === "force_stop"
                ? (() => {
                    const saved = localStorage.getItem(
                      `cell-insight.action.${task.id}.${name}`,
                    );
                    if (saved) {
                      const operation = JSON.parse(saved);
                      setPending(operation);
                      if (name === "stop")
                        setSave(operation.body.save_checkpoint === true);
                    }
                    setSelected(name);
                  })()
                : action.mutate(name)
            }
          >
            {labels[name]}
          </Button>
        ))}
        {task.run_id && (
          <Link to={`/runs/${task.run_id}`}>结果与 Checkpoint</Link>
        )}
      </Space>
      <ApiFailure error={action.error} />
      {pending && action.error && !definitiveRejection(action.error) && (
        <Button
          disabled={action.isPending}
          onClick={() => action.mutate(pending.action)}
        >
          重试同一请求
        </Button>
      )}
      {pending && action.error && definitiveRejection(action.error) && (
        <Button
          onClick={() => {
            localStorage.removeItem(
              `cell-insight.action.${task.id}.${pending.action}`,
            );
            setPending(null);
            action.reset();
          }}
        >
          重新读取版本后再操作
        </Button>
      )}
      <Modal
        title={
          selected === "force_stop" ? "强制结束 Worker" : "请求安全边界停止"
        }
        open={!!selected}
        onCancel={() => setSelected(null)}
        onOk={() => {
          if (selected) action.mutate(selected);
        }}
        confirmLoading={action.isPending}
        okText="发送停止请求"
      >
        <p>
          {selected === "force_stop"
            ? "将核验进程身份并结束所属进程树，不能保证新 Checkpoint；这可能造成当前进度丢失。"
            : "请求会持久化并交由 Worker 在安全边界处理。收到请求、确认停止与进程退出是不同阶段；此操作不是暂停。"}
        </p>
        {selected === "stop" && (
          <Checkbox
            checked={save}
            disabled={!!pending}
            onChange={(e) => setSave(e.target.checked)}
          >
            在可保存的安全边界尝试保存 Checkpoint
          </Checkbox>
        )}
      </Modal>
    </>
  );
}
