import { expect, it, vi } from "vitest";
import { durableCreate, pendingCreation } from "./durable";
const created = {
  task: { id: "task", run_id: "run", state: "CREATED", version: 1 },
  run: { id: "run" },
  replayed: true,
};
it("preserves body and key across ambiguous responses, then clears after replay", async () => {
  const call = vi
    .spyOn(globalThis, "fetch")
    .mockRejectedValueOnce(new Error("lost"))
    .mockResolvedValueOnce(new Response(JSON.stringify(created)));
  const body = { mode: "full", overrides: { "training.epochs": 4 } };
  await expect(
    durableCreate("session", "/runs/run/resume", body, "resume"),
  ).rejects.toThrow();
  expect(pendingCreation("resume")?.body).toEqual(body);
  await expect(
    durableCreate("session", "/runs/run/resume", {}, "resume"),
  ).rejects.toThrow("待确认");
  const result = await durableCreate(
    "session",
    "/runs/run/resume",
    body,
    "resume",
  );
  expect(result.replayed).toBe(true);
  expect(call.mock.calls[0][1]?.headers).toEqual(
    call.mock.calls[1][1]?.headers,
  );
  expect(pendingCreation("resume")).toBeNull();
});
it("definitive invalid input allows corrected overrides with a fresh key", async () => {
  vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
    new Response(
      JSON.stringify({
        code: "RESUME_REJECTED",
        message: "invalid epochs",
        details: [],
      }),
      { status: 422 },
    ),
  );
  await expect(
    durableCreate("session", "/runs/run/resume", {}, "resume"),
  ).rejects.toThrow("invalid epochs");
  expect(pendingCreation("resume")).toBeNull();
});
