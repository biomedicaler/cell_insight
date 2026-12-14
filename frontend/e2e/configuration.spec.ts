import { test, expect, connect } from "./fixtures";
import { writeFile } from "node:fs/promises";
import path from "node:path";

test("real API: drafts, model switch, schema drift, preset, diff, preflight and CPU Worker submission", async ({
  page,
  backend,
}) => {
  const browserErrors: string[] = [];
  page.on("pageerror", (error) => browserErrors.push(error.message));
  await page.goto("/training/new?model=unet");
  await connect(page, backend.token);
  await page.getByRole("tab", { name: "YAML 源配置", exact: true }).click();
  await page
    .locator("input[type=file]")
    .setInputFiles(path.join(backend.root, "input.yaml"));
  await expect(
    page.getByRole("textbox", { name: "YAML 源配置", exact: true }),
  ).toHaveValue(backend.yaml.replaceAll("\r\n", "\n"));
  await page.getByRole("button", { name: "解析配置", exact: true }).click();
  await expect(page.getByText("配置有效", { exact: true })).toBeVisible();
  await page.getByRole("tab", { name: "动态表单", exact: true }).click();
  await page.getByRole("combobox", { name: "seed 来源" }).click();
  await page.getByRole("option", { name: "设置值", exact: true }).click();
  await page.getByLabel("seed 值", { exact: true }).fill("0");
  await expect(page.getByText("草稿 · 待解析", { exact: false })).toBeVisible();
  await page.getByRole("combobox", { name: "模型", exact: true }).click();
  await page.getByRole("option", { name: "cellpose", exact: true }).click();
  await expect(page.getByText("已注册 Pipeline")).toBeVisible();
  await page.getByRole("combobox", { name: "模型", exact: true }).click();
  await page.getByRole("option", { name: "unet", exact: true }).click();
  await expect(page.getByLabel("seed 值", { exact: true })).toHaveValue("0");
  await page.evaluate(() => {
    const key = "cell-insight.config.v1.unet";
    const draft = JSON.parse(localStorage.getItem(key)!);
    draft.schemaHash = "obsolete";
    localStorage.setItem(key, JSON.stringify(draft));
  });
  await page.reload();
  await expect(page.getByText("等待连接")).toBeVisible();
  expect(await page.evaluate(() => JSON.stringify(localStorage))).not.toContain(
    backend.token,
  );
  await connect(page, backend.token);
  await expect(page.getByText("草稿 Schema 已过期")).toBeVisible();
  await expect(
    page.getByRole("button", { name: "解析配置", exact: true }),
  ).toBeDisabled();
  await page.getByRole("button", { name: "采用当前 Schema" }).click();
  await page.getByRole("button", { name: "解析配置", exact: true }).click();
  await expect(page.getByText("配置有效", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "配置模板", exact: true }).click();
  await page.getByLabel("模板名称").fill("P1-14 browser CPU");
  await page.getByRole("button", { name: "保存新模板" }).click();
  await expect(page.getByText("模板已保存")).toBeVisible();
  await page.getByRole("button", { name: "关闭", exact: true }).click();
  const downloadPromise = page.waitForEvent("download");
  await page.getByRole("button", { name: "导出 YAML" }).click();
  const download = await downloadPromise;
  expect(download.suggestedFilename()).toBe("unet-template.yaml");
  await page.getByRole("tab", { name: "配置 Diff", exact: true }).click();
  await page.getByRole("button", { name: "计算两个 Diff" }).click();
  await expect(page.locator(".diff-table")).toContainText("/seed");
  await page.getByRole("tab", { name: "Resolved · 完整解析" }).click();
  await expect(
    page
      .getByRole("tabpanel", { name: "Resolved · 完整解析", exact: true })
      .locator(".diff-table"),
  ).toContainText("/seed");
  await page.getByRole("tab", { name: "动态表单", exact: true }).click();
  await page
    .getByRole("button", { name: "执行 Preflight", exact: true })
    .click();
  await expect(page.getByText("静态与资源预检通过")).toBeVisible({
    timeout: 60000,
  });
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({
    path: path.join(backend.root, "desktop.png"),
    fullPage: true,
  });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({
    path: path.join(backend.root, "mobile.png"),
    fullPage: true,
  });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
  await page.setViewportSize({ width: 1440, height: 1000 });
  // The server commits, but the first response is lost: replay the same identity.
  let lostResponse = false;
  await page.route("**/api/v1/training-inputs/*/tasks", async (route) => {
    if (!lostResponse) {
      lostResponse = true;
      await route.fetch();
      await route.abort("failed");
    } else await route.continue();
  });
  await page.getByRole("button", { name: "创建任务", exact: true }).click();
  await expect(page.getByText("创建结果待确认")).toBeVisible();
  await expect(page.getByText(/无法连接本地后端/)).toBeVisible();
  const pending = await page.evaluate(
    () =>
      JSON.parse(localStorage.getItem("cell-insight.config.v1.unet")!).ticket,
  );
  await page.getByRole("button", { name: "重试创建同一任务" }).click();
  await expect(page.getByText("任务已创建，输入已冻结")).toBeVisible();
  const draft = await page.evaluate(() =>
    JSON.parse(localStorage.getItem("cell-insight.config.v1.unet")!),
  );
  const taskId = draft.ticket.taskId;
  expect(draft.ticket.key).toBe(pending.key);
  expect(taskId).toBeTruthy();
  // Reload preserves the creation identity but obtains fresh task state from API.
  await page.reload();
  await connect(page, backend.token);
  await expect(page.getByText("任务已创建，输入已冻结")).toBeVisible();
  await page.getByRole("button", { name: "提交并启动", exact: true }).click();
  await expect
    .poll(
      async () => {
        const current = await backend.api(`/tasks/${taskId}`);
        return { state: current.state, resource: current.reserved_resource };
      },
      { timeout: 120000 },
    )
    .toEqual({ state: "COMPLETED", resource: null });
  const task = await backend.api(`/tasks/${taskId}`);
  const result = await backend.api(`/runs/${task.run_id}/results`);
  expect(result.training_results.data.results.epochs_trained).toBe(1);
  expect(result.training_results.data.config.seed).toBe(0);
  expect(result.training_results.data.config.device).toBe("cpu");
  expect(result.status_disagreement).toBe(false);
  expect(task.reserved_resource).toBeNull();
  await writeFile(
    path.join(backend.root, "browser-results.json"),
    JSON.stringify(result, null, 2),
  );
  await writeFile(
    path.join(backend.root, "browser-task.json"),
    JSON.stringify(task, null, 2),
  );
  await expect(page.getByText("COMPLETED", { exact: true })).toBeVisible();
  expect((await backend.api("/tasks")).items).toHaveLength(1);
  expect(browserErrors).toEqual([]);
});

test("server field errors, incomplete datasets and connection errors stay actionable", async ({
  page,
  backend,
}) => {
  await page.goto("/training/new?model=unet");
  await connect(page, backend.token);
  await page.getByRole("tab", { name: "YAML 源配置", exact: true }).click();
  await page
    .getByRole("textbox", { name: "YAML 源配置", exact: true })
    .fill("seed: invalid\n");
  await page.getByRole("button", { name: "解析配置", exact: true }).click();
  await expect(page.locator(".diagnostics")).toContainText("/seed");
  await page
    .locator(".review-card .diagnostics button")
    .filter({ hasText: "/seed" })
    .first()
    .click();
  await expect(page.locator('[data-field="seed"] .error-text')).toBeVisible();
  await page.getByRole("tab", { name: "YAML 源配置", exact: true }).click();
  await page
    .getByRole("textbox", { name: "YAML 源配置", exact: true })
    .fill(
      backend.yaml.replace(/csv_path: .*/, "csv_path: Z:/does-not-exist.csv"),
    );
  await page.getByRole("button", { name: "解析配置", exact: true }).click();
  await expect(page.getByText("配置有效", { exact: true })).toBeVisible();
  await page
    .getByRole("button", { name: "执行 Preflight", exact: true })
    .click();
  await expect(page.getByText("预检未通过", { exact: true })).toBeVisible({
    timeout: 60000,
  });
  await expect(
    page.getByRole("button", { name: "创建任务", exact: true }),
  ).toBeDisabled();
  await page.getByRole("button", { name: "连接后端", exact: true }).click();
  await page.getByLabel("会话密钥", { exact: true }).fill("x".repeat(32));
  await page.getByRole("button", { name: "连接", exact: true }).click();
  await expect(
    page.getByText("A valid local session is required.").first(),
  ).toBeVisible();
});

test("preset reload replaces authored input and survives a browser refresh", async ({
  page,
  backend,
}) => {
  const schema = await backend.api(
    "/configurations/schema?model_name=unet&mode=train",
  );
  const saved = await backend.api("/configuration-presets", {
    configuration: {
      model_name: "unet",
      mode: "train",
      schema_hash: schema.schema_hash,
      yaml_text: backend.yaml,
      overrides: { seed: 0 },
    },
    name: "Preset read-back",
    description: "Real API fixture",
    include_resume: false,
  });
  const expected = await backend.api(
    `/configuration-presets/${saved.metadata.id}`,
  );
  await page.goto("/training/new?model=unet");
  await connect(page, backend.token);
  await page.getByRole("button", { name: "配置模板", exact: true }).click();
  await page
    .locator(".preset-list li")
    .filter({ hasText: "Preset read-back" })
    .getByRole("button", { name: "加载", exact: true })
    .click();
  await page.getByRole("tab", { name: "YAML 源配置", exact: true }).click();
  await expect(
    page.getByRole("textbox", { name: "YAML 源配置", exact: true }),
  ).toHaveValue(expected.yaml_text.replaceAll("\r\n", "\n"));
  const draft = await page.evaluate(() =>
    JSON.parse(localStorage.getItem("cell-insight.config.v1.unet")!),
  );
  expect(
    Object.values(draft.edits).every((edit: any) => edit.mode === "inherit"),
  ).toBe(true);
  await page.reload();
  await connect(page, backend.token);
  await page.getByRole("button", { name: "解析配置", exact: true }).click();
  await expect(page.getByText("配置有效", { exact: true })).toBeVisible();
  await page.getByRole("tab", { name: "YAML 源配置", exact: true }).click();
  await expect(
    page.getByRole("textbox", { name: "YAML 源配置", exact: true }),
  ).toHaveValue(expected.yaml_text.replaceAll("\r\n", "\n"));
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole("tab", { name: "动态表单", exact: true }).click();
  await page.evaluate(() => window.scrollTo(0, 0));
  await expect(
    page.getByRole("tab", { name: "配置 Diff", exact: true }),
  ).toBeInViewport({ ratio: 1 });
  await page.screenshot({
    path: path.join(backend.root, "mobile-tabs.png"),
    fullPage: true,
  });
});
