import { test as base, expect, type Page } from "@playwright/test";
import { spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
type Backend = {
  token: string;
  root: string;
  yaml: string;
  api: (route: string, body?: unknown) => Promise<any>;
};
export const test = base.extend<{}, { backend: Backend }>({
  backend: [
    async ({}, use) => {
      const python = process.env.WORKBENCH_TEST_PYTHON;
      if (!python)
        throw new Error(
          "Set WORKBENCH_TEST_PYTHON to the training environment python.exe",
        );
      const token = randomBytes(32).toString("hex");
      const root = path.resolve(
        ".local",
        `p115-${Date.now()}-${randomBytes(3).toString("hex")}`,
      );
      await mkdir(path.dirname(root), { recursive: true });
      const child = spawn(
        python,
        ["-B", "tools/e2e_backend.py", "--root", root],
        {
          cwd: process.cwd(),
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
        stream.on("data", (chunk) => {
          log = (log + chunk.toString()).slice(-15000);
        });
      const api = async (route: string, body?: unknown) => {
        const response = await fetch(`http://127.0.0.1:18765/api/v1${route}`, {
          method: body === undefined ? "GET" : "POST",
          headers: {
            "X-Workbench-Session": token,
            "Content-Type": "application/json",
          },
          body: body === undefined ? undefined : JSON.stringify(body),
        });
        const value = await response.json();
        if (!response.ok) throw new Error(JSON.stringify(value));
        return value;
      };
      try {
        await expect
          .poll(
            async () => {
              if (child.exitCode !== null)
                throw new Error(`Backend exited: ${log}`);
              try {
                return (await api("/health")).status;
              } catch {
                return "waiting";
              }
            },
            { timeout: 60000 },
          )
          .toBe("ready");
        await use({
          token,
          root,
          yaml: await readFile(path.join(root, "input.yaml"), "utf8"),
          api,
        });
      } finally {
        // A failed browser assertion must not leave a long synthetic run active.
        // Only this fixture's authenticated backend/workspace is affected.
        try {
          const active = await api("/tasks?limit=500");
          for (const task of active.items) {
            const action = task.allowed_actions.includes("cancel")
              ? "cancel"
              : task.allowed_actions.includes("stop")
                ? "stop"
                : null;
            if (action)
              await api(`/tasks/${task.id}/${action}`, {
                expected_version: task.version,
                request_id: crypto.randomUUID(),
                ...(action === "stop"
                  ? { mode: "boundary", save_checkpoint: false }
                  : {}),
              }).catch(() => {});
          }
        } catch {
          /* sentinel below retains an unreachable/active server for recovery */
        }
        await writeFile(path.join(root, "shutdown"), "stop");
        await expect
          .poll(() => child.exitCode, { timeout: 195000 })
          .not.toBeNull();
        await writeFile(path.join(root, "backend.log"), log);
        expect(child.exitCode, log).toBe(0);
      }
    },
    { scope: "worker", timeout: 240000 },
  ],
});
export { expect };
export async function connect(page: Page, token: string) {
  await page.getByRole("button", { name: "连接后端", exact: true }).click();
  await page.getByLabel("会话密钥", { exact: true }).fill(token);
  await page.getByRole("button", { name: "连接", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "训练配置", exact: true }),
  ).toBeVisible();
}
