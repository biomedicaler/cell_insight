import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

const target = new URL(
  process.env.WORKBENCH_API_TARGET ?? "http://127.0.0.1:8765",
);
if (
  !["127.0.0.1", "localhost"].includes(target.hostname) ||
  !["http:", "https:"].includes(target.protocol) ||
  target.username ||
  target.password ||
  target.pathname !== "/" ||
  target.search ||
  target.hash
) {
  throw new Error("WORKBENCH_API_TARGET must be a loopback HTTP(S) origin");
}
export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    strictPort: true,
    // Watchers can hold directory handles and prevent atomic rename on Windows.
    // Runtime workspaces / browser evidence must never be watched as UI source.
    watch: {
      ignored: [
        "**/.local",
        "**/.local/**",
        "**/test-results",
        "**/test-results/**",
        "**/playwright-report/**",
      ],
    },
    proxy: {
      "/api": { target: target.origin, changeOrigin: true, ws: true },
    },
  },
  preview: {
    host: "127.0.0.1",
    port: 5173,
    strictPort: true,
    proxy: { "/api": { target: target.origin, changeOrigin: true, ws: true } },
  },
  test: {
    environment: "jsdom",
    setupFiles: ["./src/test/setup.ts"],
    include: ["src/**/*.test.{ts,tsx}"],
    testTimeout: 15000,
    maxWorkers: 2,
  },
});
