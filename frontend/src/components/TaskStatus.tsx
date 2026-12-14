import { Tag } from "antd";
import type { Task } from "../api/types";
export function TaskStatus({ task }: { task: Task }) {
  return (
    <div>
      <Tag
        color={
          task.state === "COMPLETED"
            ? "success"
            : task.state === "FAILED"
              ? "error"
              : ["CANCELLED", "INTERRUPTED"].includes(task.state)
                ? "warning"
                : "processing"
        }
      >
        {task.state}
      </Tag>
      {task.phase && <Tag>{task.phase}</Tag>}
      {task.health && task.health !== "healthy" && (
        <Tag color="gold">{task.health}</Tag>
      )}
    </div>
  );
}
