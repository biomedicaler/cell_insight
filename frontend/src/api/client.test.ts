import { expect, it, vi } from "vitest";
import { z } from "zod";
import { request, ApiError } from "./client";
it("sends credentials only in the header, with same-origin API paths and no redirects", async () => {
  const fetcher = vi.spyOn(globalThis, "fetch").mockResolvedValue(
    new Response('{"ok":true}', {
      status: 200,
      headers: { "content-type": "application/json" },
    }),
  );
  await request("local-secret", "/test", z.object({ ok: z.boolean() }), {
    zero: 0,
    flag: false,
  });
  const [url, options] = fetcher.mock.calls[0];
  expect(url).toBe("/api/v1/test");
  expect(options?.headers).toMatchObject({
    "X-Workbench-Session": "local-secret",
  });
  expect(options?.body).toBe('{"zero":0,"flag":false}');
  expect(options?.redirect).toBe("error");
});
it("preserves field error pointers and request identity", async () => {
  vi.spyOn(globalThis, "fetch").mockResolvedValue(
    new Response(
      JSON.stringify({
        code: "INVALID",
        message: "bad field",
        request_id: "rid",
        details: [{ code: "TYPE", path: "/seed", message: "expected integer" }],
      }),
      { status: 422 },
    ),
  );
  try {
    await request("secret", "/test", z.unknown());
    throw new Error("expected failure");
  } catch (e) {
    expect(e).toBeInstanceOf(ApiError);
    expect(e).toMatchObject({ requestId: "rid", details: [{ path: "/seed" }] });
  }
});
it("fails closed on response contract mismatch", async () => {
  vi.spyOn(globalThis, "fetch").mockResolvedValue(
    new Response('{"ok":"false"}'),
  );
  await expect(
    request("", "/test", z.object({ ok: z.boolean() })),
  ).rejects.toMatchObject({ code: "CONTRACT_MISMATCH" });
});
it("does not retry ambiguous POST failures automatically", async () => {
  const fetcher = vi
    .spyOn(globalThis, "fetch")
    .mockRejectedValue(new TypeError("offline"));
  await expect(request("", "/test", z.unknown(), {})).rejects.toMatchObject({
    code: "NETWORK_ERROR",
  });
  expect(fetcher).toHaveBeenCalledTimes(1);
});
it("rejects protocol-relative exfiltration paths", async () => {
  await expect(request("secret", "//example.com", z.unknown())).rejects.toThrow(
    "relative",
  );
});
