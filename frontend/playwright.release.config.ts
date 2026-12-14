import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./e2e",
  testMatch: "release.spec.ts",
  workers: 1,
  timeout: 90000,
  use: { browserName: "chromium", headless: true },
});
