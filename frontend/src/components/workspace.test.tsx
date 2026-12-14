import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter, Routes, Route } from "react-router-dom";
import { expect, it, vi } from "vitest";
import { chartSeries, mergeMetrics, METRIC_LIMIT } from "./MetricChart";
import { appendLog, LOG_LIMIT, LogViewer } from "./LogViewer";
import { TaskActions } from "./TaskActions";
import { ResourcePanel } from "./ResourcePanel";
import { taskContract } from "../api/types";
import type { Metric } from "../api/workspace";
import type { ReactNode } from "react";
import { RunResultPage } from "../features/runs/RunResultPage";
import { useUI } from "../app/ui";
const point = (
  id: number,
  epoch: number,
  series = "train/loss",
  value: number | null = 1,
): Metric => ({
  id,
  axis: "epoch",
  axis_value: epoch,
  series_key: series,
  name: "loss",
  split: series.split("/")[0],
  value,
  value_status: value === null ? "UNAVAILABLE" : "VALID",
});
const task = (state = "RUNNING", actions = ["stop", "force_stop"]) =>
  taskContract.parse({
    id: "task",
    run_id: "run",
    state,
    version: 4,
    allowed_actions: actions,
  });
function show(children: ReactNode) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  const view = render(
    <QueryClientProvider client={client}>
      <MemoryRouter>{children}</MemoryRouter>
    </QueryClientProvider>,
  );
  return { ...view, client };
}
it("caps logs and metric pages, deduplicates IDs and preserves missing val / nonfinite gaps", () => {
  expect(appendLog("x".repeat(LOG_LIMIT), "tail")).toHaveLength(LOG_LIMIT);
  expect(appendLog("x".repeat(LOG_LIMIT), "tail").endsWith("tail")).toBe(true);
  const points = Array.from({ length: METRIC_LIMIT + 500 }, (_, i) =>
    point(i, i),
  );
  const merged = mergeMetrics(points, [point(5499, 5499)]);
  expect(merged).toHaveLength(METRIC_LIMIT);
  expect(merged[0].id).toBe(500);
  const series = chartSeries([
    point(1, 1),
    point(2, 2),
    point(3, 3),
    point(4, 1, "val/loss", 2),
    point(5, 3, "val/loss", null),
  ]);
  expect(series[1].data).toEqual([
    [1, 2],
    [2, null],
    [3, null],
  ]);
  expect(series[1].connectNulls).toBe(false);
  expect(chartSeries([point(1, 1)])).toHaveLength(1); // no fabricated validation series
});
it("renders actions only from server permissions, including no stop in finalizing and no pause", () => {
  const view = show(
    <TaskActions token="token" task={task("FINALIZING", [])} />,
  );
  expect(screen.queryByRole("button")).toBeNull();
  view.unmount();
  view.client.clear();
  const cancelled = show(
    <TaskActions token="token" task={task("CANCELLED", ["retry"])} />,
  );
  expect(
    screen.getByRole("button", { name: "从头重试（新 Run）" }),
  ).toBeTruthy();
  expect(screen.queryByText("暂停训练")).toBeNull();
  cancelled.unmount();
  cancelled.client.clear();
});
it("replays the identical safe-stop body after a lost response and page remount", async () => {
  const bodies: string[] = [];
  let fail = true;
  vi.spyOn(globalThis, "fetch").mockImplementation(async (_url, init) => {
    if (init?.method === "GET") return new Response(JSON.stringify(task()));
    bodies.push(String(init?.body));
    if (fail) throw new Error("connection lost");
    return new Response(JSON.stringify(task("RUNNING", ["force_stop"])));
  });
  const view = show(<TaskActions token="token" task={task()} />);
  fireEvent.click(screen.getByRole("button", { name: "请求安全停止" }));
  fireEvent.click(screen.getByRole("checkbox")); // opt out of checkpoint
  fireEvent.click(screen.getByRole("button", { name: "发送停止请求" }));
  await screen.findByRole("button", { name: "重试同一请求" });
  expect(JSON.parse(bodies[0]).save_checkpoint).toBe(false);
  view.unmount();
  view.client.clear();
  fail = false;
  const again = show(<TaskActions token="token" task={task()} />);
  fireEvent.click(screen.getByRole("button", { name: "请求安全停止" }));
  fireEvent.click(screen.getByRole("button", { name: "发送停止请求" }));
  await waitFor(() => expect(bodies).toHaveLength(2));
  expect(bodies[1]).toBe(bodies[0]);
  await waitFor(() =>
    expect(localStorage.getItem("cell-insight.action.task.stop")).toBeNull(),
  );
  again.unmount();
  again.client.clear();
});
it("unknown resource observations never appear as zero capacity", async () => {
  vi.spyOn(globalThis, "fetch").mockResolvedValue(
    new Response(
      JSON.stringify({
        sampled_at: null,
        ram_available_bytes: null,
        disk_free_bytes: null,
        gpu_status: "unavailable",
        gpus: [],
        refreshing: false,
        errors: [],
        reservations: [],
      }),
    ),
  );
  const view = show(<ResourcePanel token="token" />);
  await screen.findByText("GPU 数据未知 / 无可用观察");
  expect(screen.getAllByText("未知")).toHaveLength(2);
  expect(screen.queryByText("0.0 GiB")).toBeNull();
  view.unmount();
  view.client.clear();
});
it("manual scrolling pauses the viewport while log cursors recover a changed generation", async () => {
  const urls: string[] = [];
  let count = 0;
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    urls.push(String(input));
    count++;
    return new Response(
      JSON.stringify({
        available: true,
        generation: count === 1 ? "one" : "two",
        text: count === 1 ? "first log" : count === 2 ? "" : "中文",
        next_offset: count === 1 ? 9 : count === 2 ? 0 : 6,
        end_offset: count === 1 ? 9 : 6,
        has_more: false,
        pending_utf8: false,
        gap:
          count === 2
            ? { reason: "GENERATION_CHANGED", restart_offset: 0 }
            : null,
      }),
    );
  });
  const view = show(<LogViewer token="token" taskId="task" />);
  const output = await screen.findByText("first log");
  Object.defineProperties(output, {
    scrollHeight: { value: 500 },
    clientHeight: { value: 100 },
    scrollTop: { value: 0, writable: true },
  });
  fireEvent.scroll(output);
  expect(screen.getByRole("button", { name: "跟随最新日志" })).toBeTruthy();
  await act(async () => {
    await view.client.invalidateQueries({
      queryKey: ["logs", "task", "stdout"],
    });
  });
  await screen.findByText("中文");
  expect(urls[1]).toContain("offset=9");
  expect(urls[1]).toContain("generation=one");
  expect(urls[2]).toContain("offset=0");
  expect(urls[2]).toContain("generation=two");
  expect(screen.getByRole("button", { name: "跟随最新日志" })).toBeTruthy();
  expect(screen.getByText(/GENERATION_CHANGED/)).toBeTruthy();
  view.unmount();
  view.client.clear();
});
it("rebases an explicitly rejected stop CAS while preserving the same request identity", async () => {
  const bodies: Record<string, unknown>[] = [];
  let version = 4;
  vi.spyOn(globalThis, "fetch").mockImplementation(async (_url, init) => {
    if (init?.method === "GET")
      return new Response(JSON.stringify({ ...task(), version }));
    bodies.push(JSON.parse(String(init?.body)));
    if (bodies.length === 1) {
      version = 5;
      return new Response(
        JSON.stringify({
          code: "TASK_VERSION_CONFLICT",
          message: "changed",
          details: [],
        }),
        { status: 409 },
      );
    }
    return new Response(JSON.stringify(task("RUNNING", ["force_stop"])));
  });
  const view = show(<TaskActions token="token" task={task()} />);
  fireEvent.click(screen.getByRole("button", { name: "请求安全停止" }));
  fireEvent.click(screen.getByRole("button", { name: "发送停止请求" }));
  await waitFor(() => expect(bodies).toHaveLength(2));
  expect(bodies[0].expected_version).toBe(4);
  expect(bodies[1]).toEqual({ ...bodies[0], expected_version: 5 });
  await waitFor(() =>
    expect(localStorage.getItem("cell-insight.action.task.stop")).toBeNull(),
  );
  view.unmount();
  view.client.clear();
});
it("interrupted Run results retain missing evidence and errors without claiming success", async () => {
  useUI.setState({ token: "token" });
  const run = {
    id: "run",
    experiment_id: "experiment",
    model_name: "unet",
    pipeline_type: "unet",
    status: "INTERRUPTED",
    created_at: "now",
    parent_run_id: null,
    resume_artifact_id: null,
    summary: {},
  };
  const record = { status: "UNBOUND", data: null, nonfinite: [] };
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = String(input);
    let value: unknown = {};
    if (url.endsWith("/runs/run"))
      value = {
        run,
        task: task("INTERRUPTED", ["retry"]),
        error: { code: "WORKER_LOST" },
      };
    if (url.endsWith("/results"))
      value = {
        run_id: "run",
        status: "INTERRUPTED",
        pipeline_record: record,
        training_results: record,
        status_disagreement: false,
        error: { code: "WORKER_LOST" },
        execution_outcome: "interrupted",
        exit_code: null,
        parent_run_id: null,
        resume_artifact_id: null,
        environment: {},
      };
    if (url.includes("/artifacts?")) value = { items: [] };
    return new Response(JSON.stringify(value));
  });
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const view = render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={["/runs/run"]}>
        <Routes>
          <Route path="/runs/:runId" element={<RunResultPage />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  );
  await screen.findByText("INTERRUPTED", { exact: true });
  await screen.findAllByText(/WORKER_LOST/);
  expect(screen.getByText(/Pipeline 记录：UNBOUND/)).toBeTruthy();
  expect(screen.queryByText("COMPLETED", { exact: true })).toBeNull();
  expect(screen.queryByText(/协议不兼容/)).toBeNull();
  view.unmount();
  client.clear();
  useUI.setState({ token: "" });
});
