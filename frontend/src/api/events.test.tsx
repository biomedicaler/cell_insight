import { act, renderHook, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, expect, it, vi } from "vitest";
import type { PropsWithChildren } from "react";
import { appendEvents, useTaskEvents } from "./events";
import type { Event } from "./workspace";

const event = (id: number | null, type = "task.state_changed"): Event => ({
  event_id: id,
  type,
  ephemeral: id === null,
  task_id: "task",
  run_id: "run",
  payload: {},
});
class Socket {
  static all: Socket[] = [];
  onopen: (() => void) | null = null;
  onclose: (() => void) | null = null;
  onerror: (() => void) | null = null;
  onmessage: ((e: { data: string }) => void) | null = null;
  sent: string[] = [];
  constructor(
    public url: string,
    public protocols: string[],
  ) {
    Socket.all.push(this);
  }
  send(value: string) {
    this.sent.push(value);
  }
  close() {
    this.onclose?.();
  }
  emit(value: unknown) {
    this.onmessage?.({ data: JSON.stringify(value) });
  }
}
afterEach(() => {
  vi.unstubAllGlobals();
  Socket.all = [];
});
it("bounds persistent events and ignores duplicated or ephemeral events", () => {
  let list: Event[] = [];
  for (let i = 1; i <= 1000; i++) list = appendEvents(list, event(i));
  expect(list).toHaveLength(100);
  expect(list[0].event_id).toBe(901);
  expect(appendEvents(list, event(1000))).toBe(list);
  expect(appendEvents(list, event(null))).toBe(list);
});
it("reconnects from delivered cursor with a new one-use ticket, then compensates and deduplicates", async () => {
  vi.stubGlobal("WebSocket", Socket);
  let tickets = 0;
  vi.spyOn(globalThis, "fetch").mockImplementation(
    async (input) =>
      new Response(
        JSON.stringify(
          String(input).includes("tickets")
            ? { ticket: `secret-${++tickets}`, protocol: "cell-insight.v1" }
            : {
                type: "snapshot",
                high_watermark: 10,
                tasks: [],
                ingest_gaps: [],
              },
        ),
      ),
  );
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const wrapper = ({ children }: PropsWithChildren) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  );
  const view = renderHook(() => useTaskEvents("session-secret", "task"), {
    wrapper,
  });
  await waitFor(() => expect(Socket.all).toHaveLength(1));
  const first = Socket.all[0];
  act(() => first.onopen?.());
  expect(JSON.parse(first.sent[0]).after_event_id).toBe(10);
  expect(first.url).not.toContain("secret");
  expect(first.protocols).toContain("ticket.secret-1");
  act(() => {
    first.emit(event(11));
    first.emit(event(11));
    first.emit({ type: "replay_complete", after_event_id: 12 });
  });
  await waitFor(() => expect(view.result.current.cursor).toBe(12));
  expect(view.result.current.events).toHaveLength(1);
  act(() => first.close());
  await waitFor(() => expect(view.result.current.connection).toBe("offline"));
  await waitFor(() => expect(Socket.all).toHaveLength(2));
  const second = Socket.all[1];
  act(() => second.onopen?.());
  expect(JSON.parse(second.sent[0]).after_event_id).toBe(12);
  expect(second.protocols).toContain("ticket.secret-2");
  act(() =>
    second.emit({
      type: "snapshot",
      high_watermark: 20,
      tasks: [],
      ingest_gaps: [],
    }),
  );
  expect(view.result.current.cursor).toBe(12); // snapshot is not replay acknowledgement
  act(() => {
    second.emit(event(13));
    second.emit(event(13));
    second.emit({ type: "replay_complete", after_event_id: 20 });
  });
  await waitFor(() => expect(view.result.current.cursor).toBe(20));
  expect(view.result.current.events).toHaveLength(2);
  act(() => window.dispatchEvent(new window.Event("offline")));
  await waitFor(() => expect(view.result.current.connection).toBe("offline"));
  expect(view.result.current.cursor).toBe(20);
  act(() => window.dispatchEvent(new window.Event("online")));
  await waitFor(() => expect(Socket.all).toHaveLength(3));
  act(() => {
    Socket.all[2].onopen?.();
    Socket.all[2].emit(event(null, "resync_required"));
  });
  await waitFor(() => expect(view.result.current.gap).toBe(true));
  view.unmount();
  client.clear();
});
