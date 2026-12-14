import { test, expect, connect } from "./fixtures";
import type { Page } from "@playwright/test";
import { readFile, writeFile } from "node:fs/promises";
import path from "node:path";

async function create(page: Page, yaml: string) {
  await page.getByRole("tab", { name: "YAML 源配置", exact: true }).click();
  await page
    .getByRole("textbox", { name: "YAML 源配置", exact: true })
    .fill(yaml);
  await page.getByRole("button", { name: "解析配置", exact: true }).click();
  await expect(page.getByText("配置有效", { exact: true })).toBeVisible();
  await page
    .getByRole("button", { name: "执行 Preflight", exact: true })
    .click();
  await expect(page.getByText("静态与资源预检通过")).toBeVisible({
    timeout: 60000,
  });
  await page.getByRole("button", { name: "创建任务", exact: true }).click();
  await expect(page.getByText("任务已创建，输入已冻结")).toBeVisible();
  await page.getByRole("link", { name: "进入训练监控" }).click();
  await expect(
    page.getByRole("heading", { name: "训练监控", exact: true }),
  ).toBeVisible();
  return page.url().split("/").at(-1)!;
}

test("real Windows CPU Worker: monitoring, safe stop, pin, full and weights-only resume, results and Settings", async ({
  page,
  backend,
}) => {
  test.setTimeout(420000);
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto("/training/new?model=unet");
  await connect(page, backend.token);
  const yaml =
    backend.yaml
      .replaceAll("\r\n", "\n")
      .replace("epochs: 1", "epochs: 200")
      .replace("level: WARNING", "level: INFO")
      .replace(
        "checkpoint:\n  enabled: false",
        "checkpoint:\n  enabled: true\n  save_frequency: 999\n  save_best: false",
      ) + "\nlr_scheduler:\n  config:\n    max_epochs: 200\n";
  const taskId = await create(page, yaml);
  await expect(page.getByText("事件连接 · live")).toBeVisible();
  await page.getByRole("button", { name: "提交并启动", exact: true }).click();
  const original = await backend.api(`/tasks/${taskId}`);
  expect(
    (await backend.api(`/runs/${original.run_id}/configuration`))
      .resolved_config.checkpoint.enabled,
  ).toBe(true);
  await expect
    .poll(
      async () =>
        (await backend.api(`/runs/${original.run_id}/metrics?axis=epoch`))
          .raw_count,
      { timeout: 120000 },
    )
    .toBeGreaterThan(0);
  await expect(
    page.getByRole("button", { name: "请求安全停止", exact: true }),
  ).toBeVisible();
  await expect(page.getByLabel("stdout 日志")).not.toContainText(
    "尚无此日志文件",
  );
  await page.getByRole("button", { name: "暂停自动滚动" }).click();
  await expect(
    page.getByRole("button", { name: "跟随最新日志" }),
  ).toBeVisible();
  expect((await backend.api(`/tasks/${taskId}`)).state).toBe("RUNNING");
  // Disconnect the page: the actual worker is left running and logs keep persisting.
  await page.context().setOffline(true);
  await expect(page.getByText(/实时连接断开/)).toBeVisible({ timeout: 15000 });
  expect((await backend.api(`/tasks/${taskId}`)).state).toBe("RUNNING");
  await page.context().setOffline(false);
  await expect(page.getByText("事件连接 · live")).toBeVisible({
    timeout: 20000,
  });
  await page.getByRole("button", { name: "请求安全停止", exact: true }).click();
  await page.getByRole("button", { name: "发送停止请求" }).click();
  await expect
    .poll(
      async () => {
        const current = await backend.api(`/tasks/${taskId}`);
        return { state: current.state, resource: current.reserved_resource };
      },
      { timeout: 120000 },
    )
    .toEqual({ state: "CANCELLED", resource: null });
  await expect(page.getByText("CANCELLED", { exact: true })).toBeVisible();
  const stopped = await backend.api(`/tasks/${taskId}`);
  expect(stopped.stop_ack_at).not.toBeNull();
  expect(stopped.reserved_resource).toBeNull();
  await page.screenshot({
    path: path.join(backend.root, "monitor-desktop.png"),
    fullPage: true,
  });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({
    path: path.join(backend.root, "monitor-mobile.png"),
    fullPage: true,
  });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.getByRole("link", { name: "结果与 Checkpoint" }).click();
  await expect(
    page.getByRole("heading", { name: "完整执行结果" }),
  ).toBeVisible();
  const result = await backend.api(`/runs/${original.run_id}/results`);
  expect(result.execution_outcome).toBe("cancelled");
  await page.getByRole("button", { name: "固定此版本" }).last().click();
  const pinJob = page.locator(".pin-job");
  await pinJob.getByRole("button", { name: "提交并启动" }).click();
  await expect(pinJob.getByText("COMPLETED", { exact: true })).toBeVisible({
    timeout: 120000,
  });
  await expect(
    page.getByRole("button", { name: "创建恢复 Run" }),
  ).toBeVisible();
  const artifacts = await backend.api(
    `/artifacts?run_id=${original.run_id}&include_pins=true`,
  );
  const pin = artifacts.items.find((item: any) =>
    item.allowed_actions.includes("resume"),
  );
  expect(pin).toBeTruthy();
  const resumed: string[] = [];
  for (const mode of ["full", "weights_only"]) {
    if (mode === "weights_only") {
      await page.locator(`a[href="/runs/${original.run_id}"]`).click();
      await expect(
        page.getByRole("button", { name: "创建恢复 Run" }),
      ).toBeVisible();
    }
    await page.getByRole("button", { name: "创建恢复 Run" }).click();
    if (mode === "weights_only") {
      await page.getByRole("combobox", { name: "恢复模式" }).click();
      await page
        .getByRole("option", { name: "weights-only · 仅加载权重，从头计数" })
        .click();
    }
    const epochs =
      mode === "full"
        ? result.training_results.data.results.epochs_trained + 1
        : 1;
    await page
      .getByRole("textbox", { name: "恢复配置覆盖" })
      .fill(JSON.stringify({ "training.epochs": epochs }));
    await page.getByRole("button", { name: "预检并创建恢复 Run" }).click();
    await expect(
      page.getByRole("heading", { name: "训练监控", exact: true }),
    ).toBeVisible({ timeout: 60000 });
    const resumedId = page.url().split("/").at(-1)!;
    resumed.push(resumedId);
    const created = await backend.api(`/tasks/${resumedId}`);
    const { run } = await backend.api(`/runs/${created.run_id}`);
    expect(run.resume_artifact_id).toBe(pin.id);
    expect(run.parent_run_id).toBe(original.run_id);
    await page.getByRole("button", { name: "提交并启动" }).click();
    await expect
      .poll(
        async () => {
          const current = await backend.api(`/tasks/${resumedId}`);
          return { state: current.state, resource: current.reserved_resource };
        },
        { timeout: 120000 },
      )
      .toEqual({ state: "COMPLETED", resource: null });
    await page.getByRole("link", { name: "结果与 Checkpoint" }).click();
    await expect(page.getByText("COMPLETED", { exact: true })).toBeVisible();
    const evidence = await backend.api(`/runs/${created.run_id}/results`);
    expect(evidence.training_results.data.results.epochs_trained).toBe(epochs);
    expect(evidence.status_disagreement).toBe(false);
  }
  await page.screenshot({
    path: path.join(backend.root, "results-desktop.png"),
    fullPage: true,
  });
  await page.getByRole("link", { name: "Settings", exact: false }).click();
  await expect(
    page.getByRole("heading", { name: "基础 Settings" }),
  ).toBeVisible();
  const before = await backend.api("/settings");
  await page
    .getByLabel("允许的输入根目录", { exact: true })
    .fill(path.join(backend.root, "原始数据"));
  await page.getByLabel("Manifest 最大行数", { exact: true }).fill("100");
  await page.getByRole("button", { name: "保存后续任务设置" }).click();
  await expect(
    page.getByText(`当前版本 ${before.version + 1} · 保存只影响后续预检`),
  ).toBeVisible();
  const { run: old } = await backend.api(`/runs/${original.run_id}`);
  expect(old.input_snapshot.execution_policy.version).toBe(before.version);
  await page.getByRole("link", { name: "概览", exact: false }).click();
  await page.getByLabel("新 Experiment 名称").fill("P1-15 browser CPU");
  await page.getByRole("button", { name: "创建 Experiment" }).click();
  await expect(page.getByText(/已有分组：.*P1-15 browser CPU/)).toBeVisible();
  await page.getByRole("link", { name: "训练任务", exact: false }).click();
  await page.getByRole("combobox", { name: "任务状态筛选" }).click();
  await page.getByRole("option", { name: "CANCELLED", exact: true }).click();
  await expect(page).toHaveURL(/state=CANCELLED/);
  await page.getByRole("heading", { name: "训练任务", exact: true }).click();
  await expect(page.locator(".ant-spin-spinning")).toHaveCount(0);
  await expect(
    page.getByRole("link", { name: taskId.slice(0, 8), exact: true }),
  ).toBeVisible();
  await page.screenshot({
    path: path.join(backend.root, "tasks-desktop.png"),
    fullPage: true,
  });
  await writeFile(
    path.join(backend.root, "p115-browser-evidence.json"),
    JSON.stringify(
      {
        stopped,
        result,
        pin,
        resumed,
        settings: await backend.api("/settings"),
        errors,
      },
      null,
      2,
    ),
  );
  expect(errors).toEqual([]);
});

test("cancel before launch, failed preflight results, and from-start retry with a lost response", async ({
  page,
  backend,
}) => {
  await page.goto("/training/new?model=unet");
  await connect(page, backend.token);
  const id = await create(page, backend.yaml);
  await page.getByRole("button", { name: "取消任务", exact: true }).click();
  await expect(page.getByText("CANCELLED", { exact: true })).toBeVisible();
  expect((await backend.api(`/tasks/${id}`)).attempt_nonce).toBeNull();
  let lost = false;
  await page.route("**/api/v1/tasks/*/retry", async (route) => {
    if (!lost) {
      lost = true;
      await route.fetch();
      await route.abort("failed");
    } else await route.continue();
  });
  await page.getByRole("button", { name: "从头重试（新 Run）" }).click();
  await page.getByRole("button", { name: "重试同一请求" }).click();
  await expect.poll(() => page.url()).not.toContain(id);
  const newId = page.url().split("/").at(-1)!;
  const csv = path.join(backend.root, "原始数据", "input.csv");
  const saved = await readFile(csv);
  try {
    await writeFile(
      csv,
      "image_path,mask_path,split\nmissing.tif,label0.tif,train\n",
    );
    await page.getByRole("button", { name: "提交并启动" }).click();
    await expect(page.getByText("FAILED", { exact: true })).toBeVisible({
      timeout: 60000,
    });
    await page.getByRole("link", { name: "结果与 Checkpoint" }).click();
    await expect(page.getByText("执行错误", { exact: true })).toBeVisible();
    await expect(page.getByText(/Pipeline 记录：UNBOUND/)).toBeVisible();
    const child = await backend.api(`/tasks/${newId}`),
      parent = await backend.api(`/tasks/${id}`);
    expect((await backend.api(`/runs/${child.run_id}`)).run.parent_run_id).toBe(
      parent.run_id,
    );
    expect(child.attempt_nonce).toBeNull();
    await page.screenshot({
      path: path.join(backend.root, "failed-results.png"),
      fullPage: true,
    });
  } finally {
    await writeFile(csv, saved);
  }
});
