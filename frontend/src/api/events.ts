import { useEffect } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { z } from "zod";
import { request } from "./client";
import {
  eventContract,
  snapshotContract,
  ticketContract,
  type Event,
} from "./workspace";
import type { Task } from "./types";

export function appendEvents(
  previous: Event[],
  event: Event,
  limit = 100,
): Event[] {
  if (event.event_id === null) return previous;
  if (previous.some((e) => e.event_id === event.event_id)) return previous;
  return [...previous, event]
    .sort((a, b) => a.event_id! - b.event_id!)
    .slice(-limit);
}
export interface StreamState {
  connection: "connecting" | "live" | "offline" | "replaying";
  cursor: number;
  events: Event[];
  gap: boolean;
}
export function useTaskEvents(token: string, taskId: string) {
  const client = useQueryClient();
  const key = ["stream", taskId];
  const state = useQuery<StreamState>({
    queryKey: key,
    queryFn: () =>
      client.getQueryData<StreamState>(key) ?? {
        connection: "connecting",
        cursor: 0,
        events: [],
        gap: false,
      },
    enabled: false,
    initialData: {
      connection: "connecting",
      cursor: 0,
      events: [],
      gap: false,
    },
    gcTime: 60000,
  });
  useEffect(() => {
    if (!token || !taskId) return;
    let stopped = false,
      socket: WebSocket | undefined,
      timer: ReturnType<typeof setTimeout> | undefined,
      refresh: ReturnType<typeof setTimeout> | undefined;
    let cursor = 0,
      failures = 0;
    const update = (patch: Partial<StreamState>) =>
      client.setQueryData<StreamState>(key, (old) => ({ ...old!, ...patch }));
    const invalidate = () => {
      if (refresh) return;
      refresh = setTimeout(() => {
        refresh = undefined;
        for (const prefix of [
          "task",
          "tasks",
          "runs",
          "results",
          "artifacts",
          "preflight",
        ])
          void client.invalidateQueries({ queryKey: [prefix] });
      }, 400);
    };
    const snapshot = (data: z.infer<typeof snapshotContract>) => {
      for (const task of data.tasks)
        client.setQueryData<Task>(["task", task.id], (old) =>
          old && old.version > task.version ? old : task,
        );
      if (data.ingest_gaps.length) update({ gap: true });
    };
    const reconnect = () => {
      if (stopped) return;
      update({ connection: "offline" });
      timer = setTimeout(
        () => {
          void open();
        },
        Math.min(15000, 500 * 2 ** Math.min(failures++, 5)),
      );
    };
    async function open() {
      if (stopped) return;
      if (!navigator.onLine) {
        update({ connection: "offline" });
        return;
      }
      try {
        update({ connection: "connecting" });
        if (cursor === 0) {
          const initial = await request(
            token,
            `/events/snapshot?task_id=${taskId}`,
            snapshotContract,
          );
          if (stopped) return;
          snapshot(initial);
          cursor = initial.high_watermark;
          update({ cursor });
          invalidate();
        }
        const ticket = await request(token, "/ws/tickets", ticketContract, {});
        if (stopped || !navigator.onLine) return;
        const url = new URL("/api/v1/ws/events", window.location.href);
        url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
        socket = new WebSocket(url, [
          ticket.protocol,
          `ticket.${ticket.ticket}`,
        ]);
        socket.onopen = () => {
          failures = 0;
          update({ connection: "replaying" });
          socket?.send(
            JSON.stringify({
              op: "subscribe",
              task_ids: [taskId],
              run_ids: [],
              after_event_id: cursor,
            }),
          );
        };
        socket.onmessage = (message) => {
          if (stopped) return;
          try {
            const raw = JSON.parse(String(message.data));
            if (raw.type === "snapshot") {
              snapshot(snapshotContract.parse(raw));
              return;
            }
            if (raw.type === "replay_complete") {
              cursor = Math.max(
                cursor,
                z.number().int().nonnegative().parse(raw.after_event_id),
              );
              update({ connection: "live", cursor });
              invalidate();
              return;
            }
            const event = eventContract.parse(raw);
            if (event.type === "resync_required") {
              cursor = 0;
              update({ gap: true, events: [] });
              socket?.close();
              return;
            }
            if (event.type === "stream.gap") {
              update({ gap: true });
              invalidate();
              return;
            }
            if (event.event_id === null || event.event_id <= cursor) return;
            cursor = event.event_id;
            client.setQueryData<StreamState>(key, (old) => ({
              ...old!,
              cursor,
              events: appendEvents(old?.events ?? [], event),
            }));
            invalidate();
          } catch {
            cursor = 0;
            update({ gap: true });
            socket?.close();
          }
        };
        socket.onclose = reconnect;
        socket.onerror = () => socket?.close();
      } catch {
        reconnect();
      }
    }
    const offline = () => {
      clearTimeout(timer);
      if (socket) {
        socket.onclose = null;
        socket.onmessage = null;
        socket.close();
        socket = undefined;
      }
      update({ connection: "offline" });
    };
    const online = () => {
      clearTimeout(timer);
      void open();
    };
    window.addEventListener("offline", offline);
    window.addEventListener("online", online);
    void open();
    return () => {
      stopped = true;
      clearTimeout(timer);
      clearTimeout(refresh);
      window.removeEventListener("offline", offline);
      window.removeEventListener("online", online);
      if (socket) {
        socket.onclose = null;
        socket.close();
      }
    };
  }, [token, taskId, client]);
  return state.data!;
}
