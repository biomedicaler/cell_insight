"""Durable SQLite replay and bounded per-connection live delivery.

There is no in-memory event bus: committed SQLite rows bridge the gap between
snapshot and polling. A slow connection must resume from its durable cursor.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import secrets
import threading
import time
from typing import Callable, Literal

from pydantic import Field, TypeAdapter
from starlette.websockets import WebSocketDisconnect

from .contracts import Contract, EventEnvelope, NonNegativeInt, UUIDString
from .db import Database
from .repository import NotFound, Repository


class Subscription(Contract):
    op: Literal["subscribe"] = "subscribe"
    task_ids: list[UUIDString] = Field(default_factory=list, max_length=100)
    run_ids: list[UUIDString] = Field(default_factory=list, max_length=100)
    after_event_id: NonNegativeInt = 0


class CursorError(ValueError):
    def __init__(self, code: str, watermark: int, floor: int):
        super().__init__(code)
        self.code, self.watermark, self.floor = code, watermark, floor


class ScopeTooLarge(ValueError):
    pass


class TicketStore:
    """Process-local tickets expire on restart and are consumed at handshake.

    A full store rejects new tickets instead of evicting a still-valid ticket.
    Neither tickets nor the HTTP session token belong in a URL or a log.
    """
    def __init__(self, *, ttl: float = 30, capacity: int = 256, clock=time.monotonic):
        if isinstance(ttl, bool) or not math.isfinite(ttl) or not 0 < ttl <= 300:
            raise ValueError("Ticket lifetime must be positive and at most 300 seconds")
        if type(capacity) is not int or not 1 <= capacity <= 4096:
            raise ValueError("Invalid ticket capacity")
        self.ttl, self.capacity, self.clock = ttl, capacity, clock
        self._lock = threading.Lock()
        self._entries: dict[str, float] = {}

    def issue(self) -> str:
        with self._lock:
            now = self.clock()
            self._entries = {key: expiry for key, expiry in self._entries.items() if expiry > now}
            if len(self._entries) >= self.capacity:
                raise OverflowError("Ticket store is full")
            ticket = secrets.token_urlsafe(32)
            self._entries[ticket] = now + self.ttl
            return ticket

    def consume(self, ticket: str) -> bool:
        with self._lock:
            expiry = self._entries.pop(ticket, None)
            return expiry is not None and expiry > self.clock()


class EventReader:
    """Read-only queries use one SQLite snapshot per call, never hold a writer.

    Filters use OR across task_ids and run_ids. A cursor is GLOBAL, including
    when a filter is present. Zero explicitly requests a fresh available replay.
    No retention is implemented; floor detection permits future prefix pruning.
    """
    def __init__(self, database: Database, *, snapshot_limit: int = 500):
        if type(snapshot_limit) is not int or not 1 <= snapshot_limit <= 5000:
            raise ValueError("Invalid snapshot task limit")
        self.database = database
        self.snapshot_limit = snapshot_limit

    @staticmethod
    def _bounds(connection):
        row = connection.execute("SELECT MIN(id),MAX(id) FROM task_events").fetchone()
        sequence = connection.execute("SELECT seq FROM sqlite_sequence WHERE name='task_events'").fetchone()
        watermark = max(row[1] or 0, sequence[0] if sequence else 0)
        floor = row[0] - 1 if row[0] is not None else watermark
        return watermark, floor

    @staticmethod
    def _cursor(after: int, watermark: int, floor: int):
        TypeAdapter(NonNegativeInt).validate_python(after)
        if after > watermark:
            raise CursorError("CURSOR_AHEAD", watermark, floor)
        if after != 0 and after < floor:
            raise CursorError("CURSOR_EXPIRED", watermark, floor)

    @staticmethod
    def _scope(connection, subscription: Subscription):
        clauses, parameters = [], []
        for values, table, column in ((subscription.task_ids, "tasks", "t.id"),
                                       (subscription.run_ids, "runs", "t.run_id")):
            ids = sorted(set(values))
            if ids:
                placeholders = ",".join("?" for _ in ids)
                found = connection.execute(f"SELECT id FROM {table} WHERE id IN ({placeholders})", ids).fetchall()
                if len(found) != len(ids):
                    raise NotFound("Event scope was not found")
                clauses.append(f"{column} IN ({placeholders})")
                parameters.extend(ids)
        return "(" + " OR ".join(clauses) + ")" if clauses else "1=1", parameters

    @staticmethod
    def _envelope(row):
        return EventEnvelope(event_id=row["id"], type=row["type"], task_id=row["task_id"],
                             run_id=row["run_id"], timestamp=row["created_at"],
                             payload=json.loads(row["payload_json"])).model_dump(mode="json")

    def _gaps(self, connection, scope, parameters):
        rows = connection.execute(
            f"SELECT t.id,t.run_id,json_extract(t.payload_json,'$.ingest_gap') AS gap "
            f"FROM tasks t WHERE {scope} AND json_type(t.payload_json,'$.ingest_gap') IS NOT NULL "
            "ORDER BY t.id LIMIT ?", (*parameters, self.snapshot_limit + 1)).fetchall()
        if len(rows) > self.snapshot_limit:
            raise ScopeTooLarge("Select fewer tasks or runs")
        return [{"task_id": row["id"], "run_id": row["run_id"], "gap": json.loads(row["gap"])} for row in rows]

    def snapshot(self, subscription: Subscription) -> dict:
        subscription = Subscription.model_validate(subscription.model_dump())
        with self.database.read() as connection:
            watermark, floor = self._bounds(connection)
            self._cursor(subscription.after_event_id, watermark, floor)
            scope, parameters = self._scope(connection, subscription)
            rows = connection.execute(f"SELECT t.* FROM tasks t WHERE {scope} ORDER BY t.id LIMIT ?",
                                      (*parameters, self.snapshot_limit + 1)).fetchall()
            if len(rows) > self.snapshot_limit:
                raise ScopeTooLarge("Select fewer tasks or runs")
            gaps = []
            for row in rows:
                gap = json.loads(row["payload_json"]).get("ingest_gap")
                if gap:
                    gaps.append({"task_id": row["id"], "run_id": row["run_id"], "gap": gap})
            return {"schema_version": 1, "type": "snapshot", "high_watermark": watermark,
                    "retention_floor": floor, "after_event_id": subscription.after_event_id,
                    "tasks": [Repository._task_dto(row).model_dump(mode="json") for row in rows],
                    "ingest_gaps": gaps}

    def page(self, subscription: Subscription, *, after: int | None = None, limit: int = 100,
             through: int | None = None) -> dict:
        subscription = Subscription.model_validate(subscription.model_dump())
        if type(limit) is not int or not 1 <= limit <= 500:
            raise ValueError("Event page must contain 1 to 500 items")
        after = subscription.after_event_id if after is None else after
        with self.database.read() as connection:
            watermark, floor = self._bounds(connection)
            self._cursor(after, watermark, floor)
            ceiling = watermark if through is None else through
            TypeAdapter(NonNegativeInt).validate_python(ceiling)
            if not after <= ceiling <= watermark:
                raise CursorError("CURSOR_AHEAD", watermark, floor)
            scope, parameters = self._scope(connection, subscription)
            rows = connection.execute(
                f"SELECT e.*,t.run_id FROM task_events e JOIN tasks t ON t.id=e.task_id "
                f"WHERE e.id>? AND e.id<=? AND {scope} ORDER BY e.id LIMIT ?",
                (after, ceiling, *parameters, limit + 1)).fetchall()
            more = len(rows) > limit
            items = [self._envelope(row) for row in rows[:limit]]
            cursor = items[-1]["event_id"] if more else ceiling
            return {"schema_version": 1, "items": items, "next_after_event_id": cursor,
                    "high_watermark": ceiling, "retention_floor": floor, "has_more": more,
                    "ingest_gaps": self._gaps(connection, scope, parameters)}


@dataclass(frozen=True)
class StreamOptions:
    queue_size: int = 256
    page_size: int = 100
    poll_interval: float = 0.1
    send_timeout: float = 2.0
    subscribe_timeout: float = 5.0

    def __post_init__(self):
        if type(self.queue_size) is not int or not 1 <= self.queue_size <= 4096:
            raise ValueError("Invalid connection queue capacity")
        if type(self.page_size) is not int or not 1 <= self.page_size <= 500:
            raise ValueError("Invalid replay page size")
        for value in (self.poll_interval, self.send_timeout, self.subscribe_timeout):
            if isinstance(value, bool) or not math.isfinite(value) or not 0 < value <= 60:
                raise ValueError("Stream deadlines must be bounded and positive")


def ephemeral_event(kind: str, payload: dict, *, task_id=None, run_id=None) -> dict:
    return EventEnvelope(event_id=None, type=kind, task_id=task_id, run_id=run_id,
                         timestamp=datetime.now(timezone.utc).isoformat(), ephemeral=True,
                         payload=payload).model_dump(mode="json")


async def stream_events(websocket, reader: EventReader, subscription: Subscription, *,
                        options: StreamOptions | None = None, gate: Callable | None = None,
                        ephemeral_source: Callable | None = None):
    """Send snapshot -> fixed replay -> live, with explicit overflow recovery.

    ephemeral_source is an optional trusted, bounded read-only provider. Its
    notifications are coalesced by type/task/run and never advance event cursors.
    The caller owns authentication, accept, and the initial subscribe message.
    """
    options = options or StreamOptions()
    queue = asyncio.Queue(maxsize=options.queue_size)
    stopped = asyncio.Event()
    failure = {"code": None}
    ephemeral = {}
    last_sent = subscription.after_event_id
    producer = receiver = None

    async def close(code, reason):
        try:
            await asyncio.wait_for(websocket.close(code=code, reason=reason), options.send_timeout)
        except (TimeoutError, WebSocketDisconnect, RuntimeError, OSError):
            pass

    async def send(value):
        if failure["code"]:
            raise OverflowError(failure["code"])
        await asyncio.wait_for(websocket.send_json(value), options.send_timeout)

    async def resync(code, **details):
        try:
            await asyncio.wait_for(websocket.send_json(ephemeral_event("resync_required", {
                "code": code, "after_event_id": last_sent, **details})), options.send_timeout)
        except (TimeoutError, WebSocketDisconnect, RuntimeError, OSError):
            pass
        await close(1008 if code == "SUBSCRIPTION_ALREADY_SET" else 1013,
                    "Reconnect using the last received durable cursor.")

    async def checked(operation):
        def invoke():
            if gate:
                gate()
            return operation()
        return await asyncio.to_thread(invoke)

    async def listen():
        try:
            message = await websocket.receive()
            failure["code"] = "CLIENT_DISCONNECTED" if message["type"] == "websocket.disconnect" else "SUBSCRIPTION_ALREADY_SET"
        except (WebSocketDisconnect, RuntimeError, OSError):
            failure["code"] = "CLIENT_DISCONNECTED"
        finally:
            stopped.set()

    async def tail(after, initial_gaps):
        known_gaps = {(gap["task_id"], gap["run_id"]): gap["gap"] for gap in initial_gaps}
        try:
            while True:
                page = await checked(lambda: reader.page(subscription, after=after, limit=options.page_size))
                current_gaps = {(gap["task_id"], gap["run_id"]): gap["gap"] for gap in page["ingest_gaps"]}
                notifications = []
                for key in sorted(current_gaps.keys() | known_gaps.keys()):
                    if current_gaps.get(key) != known_gaps.get(key):
                        notifications.append(ephemeral_event("stream.gap", current_gaps.get(key, {"cleared": True}),
                                                             task_id=key[0], run_id=key[1]))
                for event in page["items"] + notifications:
                    try:
                        queue.put_nowait(event)
                    except asyncio.QueueFull:
                        failure["code"] = "SLOW_CONSUMER"
                        stopped.set()
                        return
                known_gaps = current_gaps
                after = page["next_after_event_id"]
                if ephemeral_source:
                    hints = await checked(lambda: ephemeral_source(subscription))
                    for hint in hints[:128]:
                        event = EventEnvelope.model_validate(hint)
                        if not event.ephemeral or event.type not in {"log.available", "resource.sample"}:
                            raise ValueError("Live hints must be ephemeral observations")
                        key = (event.type, event.task_id, event.run_id)
                        if len(ephemeral) < 128 or key in ephemeral:
                            ephemeral[key] = event.model_dump(mode="json")
                if not page["has_more"]:
                    await asyncio.sleep(options.poll_interval)
        except asyncio.CancelledError:
            raise
        except Exception:
            failure["code"] = "STREAM_UNAVAILABLE"
            stopped.set()

    try:
        snapshot = await checked(lambda: reader.snapshot(subscription))
        watermark = snapshot["high_watermark"]
        producer = asyncio.create_task(tail(watermark, snapshot["ingest_gaps"]), name="workbench-event-tail")
        receiver = asyncio.create_task(listen(), name="workbench-event-disconnect")
        await send(snapshot)
        for gap in snapshot["ingest_gaps"]:
            await send(ephemeral_event("stream.gap", gap["gap"], task_id=gap["task_id"], run_id=gap["run_id"]))
        after = subscription.after_event_id
        while after < watermark:
            page = await checked(lambda: reader.page(subscription, after=after, limit=options.page_size, through=watermark))
            for event in page["items"]:
                await send(event)
                last_sent = event["event_id"]
            after = page["next_after_event_id"]
        await send({"schema_version": 1, "type": "replay_complete", "after_event_id": watermark})
        last_sent = watermark
        while not stopped.is_set():
            try:
                event = await asyncio.wait_for(queue.get(), options.poll_interval)
            except TimeoutError:
                event = None
            if event is not None:
                await send(event)
                if event["event_id"] is not None:
                    last_sent = event["event_id"]
            if ephemeral:
                _, hint = ephemeral.popitem()
                await send(hint)
        if failure["code"] != "CLIENT_DISCONNECTED":
            raise OverflowError(failure["code"])
    except CursorError as error:
        await resync(error.code, high_watermark=error.watermark, retention_floor=error.floor)
    except NotFound:
        await close(1008, "Event scope was not found.")
    except ScopeTooLarge:
        await resync("EVENT_SCOPE_TOO_LARGE")
    except TimeoutError:
        await resync("SLOW_CONSUMER")
    except WebSocketDisconnect:
        pass
    except asyncio.CancelledError:
        raise
    except Exception:
        code = failure["code"] or "STREAM_UNAVAILABLE"
        if code == "CLIENT_DISCONNECTED":
            return
        await resync(code)
    finally:
        pending = [task for task in (producer, receiver) if task is not None]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
