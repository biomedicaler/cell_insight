import { test, expect } from "@playwright/test";
import { spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";

test("installed CLI serves built UI, deep links and same-origin authenticated websocket", async ({
  page,
}) => {
  const installed = process.env.P117_INSTALL_DIR;
  const python = process.env.WORKBENCH_TEST_PYTHON;
  test.skip(
    !installed || !python,
    "Set P117_INSTALL_DIR and WORKBENCH_TEST_PYTHON for installed release acceptance",
  );
  const root = path.resolve(
    ".local",
    `p117-ui-${Date.now()}-${randomBytes(3).toString("hex")}`,
  );
  await mkdir(root, { recursive: true });
  const token = randomBytes(32).toString("hex");
  const origin = "http://127.0.0.1:18766";
  let log = "";
  const child = spawn(
    python!,
    [
      "-B",
      "-m",
      "workbench",
      "--workspace",
      path.join(root, "workspace"),
      "--enable-task-management",
      "--serve-ui",
      "--port",
      "18766",
    ],
    {
      cwd: installed,
      windowsHide: true,
      stdio: ["ignore", "pipe", "pipe"],
      env: {
        ...process.env,
        PYTHONPATH: installed,
        CELL_INSIGHT_WORKBENCH_SESSION: token,
        PYTHONIOENCODING: "utf-8",
      },
    },
  );
  for (const stream of [child.stdout, child.stderr])
    stream.on("data", (part) => {
      log = (log + part).slice(-20000);
    });
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  try {
    await expect
      .poll(
        async () => {
          if (child.exitCode !== null) throw new Error(log);
          try {
            return (await (await fetch(`${origin}/api/v1/health`)).json())
              .status;
          } catch {
            return "waiting";
          }
        },
        { timeout: 30000 },
      )
      .toBe("ready");
    const html = await fetch(`${origin}/training/new`);
    expect(html.headers.get("content-security-policy")).toContain(
      "frame-ancestors 'none'",
    );
    expect((await fetch(`${origin}/api/v1/settings`)).status).toBe(401);
    await page.goto(`${origin}/training/new?model=unet`);
    await page.getByRole("button", { name: "连接后端", exact: true }).click();
    await page.getByLabel("会话密钥", { exact: true }).fill(token);
    await page.getByRole("button", { name: "连接", exact: true }).click();
    await expect(
      page.getByRole("combobox", { name: "模型", exact: true }),
    ).toBeVisible();
    await page.getByRole("combobox", { name: "模型", exact: true }).click();
    await expect(
      page.getByRole("option", { name: "cellpose", exact: true }),
    ).toBeVisible();
    await page.getByRole("option", { name: "cellpose", exact: true }).click();
    await expect(page.getByText("已注册 Pipeline")).toBeVisible();
    const protocol = await page.evaluate(async (session) => {
      const response = await fetch("/api/v1/ws/tickets", {
        method: "POST",
        headers: { "X-Workbench-Session": session },
      });
      const { ticket } = await response.json();
      return new Promise<string>((resolve, reject) => {
        const socket = new WebSocket(`ws://${location.host}/api/v1/ws/events`, [
          "cell-insight.v1",
          `ticket.${ticket}`,
        ]);
        const timeout = setTimeout(() => {
          socket.close();
          reject(new Error("WebSocket timed out"));
        }, 10000);
        socket.onopen = () => {
          clearTimeout(timeout);
          resolve(socket.protocol);
          socket.close();
        };
        socket.onerror = () => {
          clearTimeout(timeout);
          reject(new Error("WebSocket failed"));
        };
      });
    }, token);
    expect(protocol).toBe("cell-insight.v1");
    await page.getByRole("link", { name: "Settings", exact: false }).click();
    await expect(
      page.getByRole("heading", { name: "基础 Settings" }),
    ).toBeVisible();
    await page.reload();
    await expect(page.getByText("等待连接")).toBeVisible();
    expect(
      await page.evaluate(() => JSON.stringify(localStorage)),
    ).not.toContain(token);
    expect(errors).toEqual([]);
    await page.screenshot({
      path: path.join(root, "installed-ui.png"),
      fullPage: true,
    });
    await writeFile(
      path.join(root, "report.json"),
      JSON.stringify({ installed, protocol, errors, passed: true }, null, 2),
    );
  } finally {
    await page.close();
    if (child.exitCode === null) child.kill(); // Only this Popen handle; no Workers were created.
    await expect
      .poll(() => child.exitCode !== null || child.signalCode !== null, {
        timeout: 15000,
      })
      .toBe(true);
    await writeFile(path.join(root, "api.log"), log);
  }
});
