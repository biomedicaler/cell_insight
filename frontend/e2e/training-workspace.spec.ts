import { test, expect } from "@playwright/test";
import { spawn } from "node:child_process";
import { randomBytes, randomUUID, createHash } from "node:crypto";
import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";

// Explicit opt-in: ordinary browser regression must not silently take one hour.
const seconds = Number(process.env.P116_SOAK_SECONDS ?? 0);
test("G5 real browser bounded telemetry soak", async ({ page, context }) => {
  test.skip(
    !seconds,
    "Set P116_SOAK_SECONDS=3600 for the one-hour acceptance gate",
  );
  expect(seconds).toBeGreaterThanOrEqual(10);
  expect(seconds).toBeLessThanOrEqual(3600);
  test.setTimeout((seconds + 150) * 1000);
  const python = process.env.WORKBENCH_TEST_PYTHON!;
  expect(python).toBeTruthy();
  const root = path.resolve(
    ".local",
    `p116-soak-${Date.now()}-${randomBytes(3).toString("hex")}`,
  );
  await mkdir(root, { recursive: true });
  const token = randomBytes(32).toString("hex");
  const child = spawn(
    python,
    [
      "-B",
      "../workbench_tests/fixtures/acceptance_server.py",
      "--root",
      root,
      "--seconds",
      String(seconds + 120),
    ],
    {
      windowsHide: true,
      stdio: ["ignore", "pipe", "pipe"],
      env: {
        ...process.env,
        CELL_INSIGHT_WORKBENCH_SESSION: token,
        PYTHONIOENCODING: "utf-8",
      },
    },
  );
  let log = "";
  for (const stream of [child.stdout, child.stderr])
    stream.on("data", (c) => {
      log = (log + c).slice(-15000);
    });
  const api = async (route: string, body?: unknown) => {
    const response = await fetch(`http://127.0.0.1:18765/api/v1${route}`, {
      method: body === undefined ? "GET" : "POST",
      headers: {
        "X-Workbench-Session": token,
        "Content-Type": "application/json",
        "Idempotency-Key": randomUUID(),
      },
      body: body === undefined ? undefined : JSON.stringify(body),
      signal: AbortSignal.timeout(10000),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(JSON.stringify(result));
    return result;
  };
  let task: any, attempt: string | undefined;
  const samples: any[] = [],
    apiMs: number[] = [],
    errors: string[] = [];
  let started = 0;
  page.on("pageerror", (error) => errors.push(error.message));
  try {
    await expect
      .poll(
        async () => {
          try {
            return (await api("/health")).status;
          } catch {
            return "waiting";
          }
        },
        { timeout: 30000 },
      )
      .toBe("ready");
    const config = { fixture: "p116 soak" };
    const created = await api("/tasks", {
      model_name: "fake",
      pipeline_type: "fake",
      input_config: config,
      resolved_config: config,
      config_digest: createHash("sha256")
        .update(JSON.stringify(config))
        .digest("hex"),
      resource: { requires_gpu: true, gpu_uuid: randomUUID() },
    });
    task = created.task;
    await api(`/tasks/${task.id}/submit`, { expected_version: task.version });
    await expect
      .poll(async () => {
        task = await api(`/tasks/${task.id}`);
        return task.state;
      })
      .toBe("RUNNING");
    attempt = path.join(
      root,
      "workspace",
      "tasks",
      task.id,
      "attempts",
      task.attempt_nonce,
    );
    await page.goto(`/training/tasks/${task.id}`);
    await page.getByRole("button", { name: "连接后端", exact: true }).click();
    await page.getByLabel("会话密钥", { exact: true }).fill(token);
    await page.getByRole("button", { name: "连接", exact: true }).click();
    await expect(page.getByText("事件连接 · live")).toBeVisible();
    await page.locator("summary").filter({ hasText: "条持久事件" }).click();
    await expect(
      page
        .locator("details")
        .filter({
          has: page.locator("summary").filter({ hasText: "条持久事件" }),
        })
        .locator("pre"),
    ).toBeVisible();
    await page.evaluate(() => {
      const state = { last: 0, latencies: [] as number[], samples: 0 };
      (window as any).__p116 = state;
      const pre = [...document.querySelectorAll("details")]
        .find((d) =>
          d.querySelector("summary")?.textContent?.includes("条持久事件"),
        )!
        .querySelector("pre")!;
      new MutationObserver(() => {
        const events = JSON.parse(pre.textContent || "[]");
        for (const e of events) {
          if (e.event_id > state.last && e.type === "metric.batch") {
            state.samples++;
            if (state.samples % 10 === 0)
              state.latencies.push(Date.now() - Date.parse(e.timestamp));
          }
          state.last = Math.max(state.last, e.event_id);
        }
      }).observe(pre, { childList: true, characterData: true, subtree: true });
    });
    const cdp = await context.newCDPSession(page);
    await cdp.send("HeapProfiler.enable");
    started = Date.now();
    while (Date.now() - started < seconds * 1000) {
      for (const route of ["/tasks?limit=50", `/tasks/${task.id}`]) {
        const before = performance.now();
        const value = await api(route);
        apiMs.push(performance.now() - before);
        if (route === `/tasks/${task.id}`) expect(value.state).toBe("RUNNING");
      }
      await cdp.send("HeapProfiler.collectGarbage");
      const heap = await cdp.send("Runtime.getHeapUsage");
      const dom = await page.evaluate(async () => {
        const modulePath = "/node_modules/.vite/deps/echarts_core.js";
        const echarts = await import(/* @vite-ignore */ modulePath);
        const host = document.querySelector(".metric-chart");
        const option = host
          ? echarts.getInstanceByDom(host)?.getOption()
          : null;
        const detail = [...document.querySelectorAll("details")].find((d) =>
          d.querySelector("summary")?.textContent?.includes("条持久事件"),
        );
        const text =
          document
            .querySelector(".metric-chart")
            ?.parentElement?.querySelector("p")?.textContent ?? "";
        return {
          rawPoints: Number(text.match(/原始点 (\d+)/)?.[1] ?? 0),
          logs: document.querySelector(".log-view")?.textContent?.length ?? 0,
          events: JSON.parse(detail?.querySelector("pre")?.textContent || "[]")
            .length,
          chartPoints: Math.max(
            0,
            ...(option?.series ?? []).map((s: any) => s.data.length),
          ),
          text: document
            .querySelector(".metric-chart")
            ?.parentElement?.querySelector("p")?.textContent,
        };
      });
      if (samples.length)
        expect(dom.rawPoints).toBeGreaterThan(samples.at(-1).rawPoints);
      samples.push({
        elapsed: (Date.now() - started) / 1000,
        heap: heap.usedSize,
        ...dom,
      });
      expect(dom.logs).toBeLessThanOrEqual(200000);
      expect(dom.events).toBeLessThanOrEqual(100);
      expect(dom.chartPoints).toBeLessThanOrEqual(5000);
      await writeFile(
        path.join(root, "progress.json"),
        JSON.stringify({ seconds, samples, apiMs }),
      );
      await new Promise((resolve) =>
        setTimeout(
          resolve,
          Math.min(10000, Math.max(1, seconds * 1000 - (Date.now() - started))),
        ),
      );
    }
    const ui = await page.evaluate(() => (window as any).__p116);
    const percentile = (xs: number[], p: number) =>
      [...xs].sort((a, b) => a - b)[Math.ceil(xs.length * p) - 1];
    const stable = samples.filter(
      (s) => s.elapsed >= Math.min(600, seconds / 3),
    );
    const first = stable
      .slice(0, Math.max(1, Math.floor(stable.length / 3)))
      .map((s) => s.heap);
    const last = stable
      .slice(-Math.max(1, Math.floor(stable.length / 3)))
      .map((s) => s.heap);
    const report = {
      durationSeconds: (Date.now() - started) / 1000,
      oneHourGate: seconds === 3600,
      apiP95Ms: percentile(apiMs, 0.95),
      eventDomP95Ms: percentile(ui.latencies, 0.95),
      eventSamples: ui.samples,
      measuredLatencySamples: ui.latencies.length,
      heapMedianGrowthBytes: percentile(last, 0.5) - percentile(first, 0.5),
      samples,
      apiMs,
      eventDomLatencyMs: ui.latencies,
      errors,
    };
    await writeFile(
      path.join(root, "soak-report.json"),
      JSON.stringify(report, null, 2),
    );
    expect(report.apiP95Ms).toBeLessThan(300);
    expect(report.eventDomP95Ms).toBeLessThan(2000);
    expect(report.heapMedianGrowthBytes).toBeLessThan(64 * 1024 * 1024);
    expect(errors).toEqual([]);
  } finally {
    await page.close();
    try {
      if (attempt) {
        await writeFile(path.join(attempt, "fixture.release"), "release");
        await expect
          .poll(
            async () => {
              const current = await api(`/tasks/${task.id}`);
              return {
                state: current.state,
                reserved_resource: current.reserved_resource,
              };
            },
            {
              timeout: 30000,
            },
          )
          .toEqual({ state: "COMPLETED", reserved_resource: null });
        const final = await api(`/tasks/${task.id}`);
        expect(final.reserved_resource).toBeNull();
        await writeFile(
          path.join(root, "terminal-task.json"),
          JSON.stringify(final, null, 2),
        );
      }
    } finally {
      await writeFile(path.join(root, "shutdown"), "stop");
      await expect
        .poll(() => child.exitCode, { timeout: 20000 })
        .not.toBeNull();
      const cleanup = spawn(
        python,
        ["-B", "../workbench_tests/cleanup_acceptance.py", "--root", root],
        {
          windowsHide: true,
          stdio: ["ignore", "pipe", "pipe"],
          env: { ...process.env, PYTHONIOENCODING: "utf-8" },
        },
      );
      for (const stream of [cleanup.stdout, cleanup.stderr])
        stream.on("data", (c) => {
          log = (log + c).slice(-15000);
        });
      await expect
        .poll(() => cleanup.exitCode, { timeout: 40000 })
        .not.toBeNull();
      await writeFile(path.join(root, "backend.log"), log);
      expect(cleanup.exitCode, log).toBe(0);
      expect(child.exitCode, log).toBe(0);
      console.log(`P1-16 evidence: ${root}`);
    }
  }
});
