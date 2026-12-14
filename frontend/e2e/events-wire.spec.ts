import { test, expect } from "./fixtures";
test("browser websocket through Vite retains the backend origin and ticket boundary", async ({
  page,
  backend,
}) => {
  await page.goto("/overview");
  const evidence = await page.evaluate(async (token) => {
    const results = [];
    for (const origin of [
      location.origin.replace("http:", "ws:"),
      "ws://127.0.0.1:18765",
    ]) {
      const response = await fetch("/api/v1/ws/tickets", {
        method: "POST",
        headers: { "X-Workbench-Session": token },
      });
      const data = await response.json();
      results.push(
        await new Promise((resolve) => {
          const socket = new WebSocket(origin + "/api/v1/ws/events", [
            data.protocol,
            `ticket.${data.ticket}`,
          ]);
          const timer = setTimeout(() => {
            socket.close();
            resolve({ origin, status: "timeout" });
          }, 5000);
          socket.onopen = () =>
            socket.send(
              JSON.stringify({
                op: "subscribe",
                task_ids: [],
                run_ids: [],
                after_event_id: 0,
              }),
            );
          socket.onmessage = (message) => {
            clearTimeout(timer);
            resolve({
              origin,
              status: "received",
              type: JSON.parse(message.data).type,
            });
            socket.close();
          };
          socket.onclose = (e) => {
            clearTimeout(timer);
            resolve({
              origin,
              status: "closed",
              code: e.code,
              reason: e.reason,
            });
          };
        }),
      );
    }
    return results;
  }, backend.token);
  expect(evidence).toEqual([
    { origin: "ws://127.0.0.1:5173", status: "received", type: "snapshot" },
    { origin: "ws://127.0.0.1:18765", status: "received", type: "snapshot" },
  ]);
});
