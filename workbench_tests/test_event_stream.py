"""P1-05 SQLite + in-process ASGI; no TCP listener or training process."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from workbench.api.events import create_events_router
from workbench.contracts import ErrorResponse
from workbench.db import Database
from workbench.repository import NotFound, Repository, TrainSubmission
from workbench.security import LocalBoundary
from workbench.streams import (CursorError, EventReader, ScopeTooLarge, StreamOptions,
                               Subscription, TicketStore, ephemeral_event, stream_events)
from workbench.tasks import SupervisorUnavailable


ORIGIN = "http://127.0.0.1:8765"
TOKEN = "event_session_" + "a" * 40
NOW = "2026-12-11T00:00:00Z"


class EventFixture(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cellinsight event replay ")
        self.addCleanup(self.temporary.cleanup)
        self.database = Database(Path(self.temporary.name).resolve())
        self.database.initialize()
        self.repository = Repository(self.database)
        self.reader = EventReader(self.database)
        self.task = self.create()

    def create(self):
        return self.repository.create_train(TrainSubmission(model_name="fake", pipeline_type="fake"),
                                            idempotency_key=str(uuid4())).task

    def append(self, count=1, task=None):
        task = task or self.task
        producer = str(uuid4())
        ids = []
        with self.database.write() as connection:
            for sequence in range(1, count + 1):
                cursor = connection.execute("INSERT INTO task_events(task_id,producer_id,source_seq,type,payload_json,created_at) "
                    "VALUES (?,?,?,?,?,?)", (task.id, producer, sequence, "task.progress", json.dumps({"sequence": sequence}), NOW))
                ids.append(cursor.lastrowid)
        return ids

    def set_gap(self, gap):
        with self.database.write() as connection:
            payload = json.loads(connection.execute("SELECT payload_json FROM tasks WHERE id=?", (self.task.id,)).fetchone()[0])
            if gap is None:
                payload.pop("ingest_gap", None)
            else:
                payload["ingest_gap"] = gap
            connection.execute("UPDATE tasks SET payload_json=? WHERE id=?", (json.dumps(payload), self.task.id))


class EventReaderTests(EventFixture):
    def test_global_cursor_pages_and_filtered_holes(self):
        self.append(5)
        other = self.create()
        self.append(4, other)
        scope = Subscription(task_ids=[self.task.id])
        expected = [item.event_id for item in self.repository.list_events(self.task.id)]
        seen, after = [], 0
        while True:
            page = self.reader.page(scope, after=after, limit=2)
            seen.extend(item["event_id"] for item in page["items"])
            after = page["next_after_event_id"]
            if not page["has_more"]:
                break
        self.assertEqual(expected, seen)
        self.assertEqual(after, self.reader.snapshot(scope)["high_watermark"])
        self.assertEqual([], self.reader.page(scope, after=after)["items"])

    def test_scope_union_and_run_filter(self):
        other = self.create()
        unrelated = self.create()
        page = self.reader.page(Subscription(task_ids=[self.task.id], run_ids=[other.run_id]))
        self.assertEqual({self.task.id, other.id}, {item["task_id"] for item in page["items"]})
        self.assertNotIn(unrelated.id, {item["task_id"] for item in page["items"]})

    def test_unknown_scope_is_not_silently_empty(self):
        with self.assertRaises(NotFound):
            self.reader.page(Subscription(task_ids=[str(uuid4())]))
        with self.assertRaises(NotFound):
            self.reader.snapshot(Subscription(run_ids=[str(uuid4())]))

    def test_fixed_watermark_does_not_replay_new_commits(self):
        snapshot = self.reader.snapshot(Subscription())
        late = self.append(3)
        page = self.reader.page(Subscription(), through=snapshot["high_watermark"])
        self.assertFalse(set(late) & {item["event_id"] for item in page["items"]})
        self.assertEqual(late, [item["event_id"] for item in self.reader.page(
            Subscription(), after=page["next_after_event_id"])["items"]])

    def test_future_and_expired_cursor_are_explicit(self):
        self.append(5)
        with self.assertRaises(CursorError) as raised:
            self.reader.page(Subscription(after_event_id=10000))
        self.assertEqual("CURSOR_AHEAD", raised.exception.code)
        with self.database.write() as connection:
            connection.execute("DELETE FROM task_events WHERE id<4")
        with self.assertRaises(CursorError) as raised:
            self.reader.snapshot(Subscription(after_event_id=1))
        self.assertEqual("CURSOR_EXPIRED", raised.exception.code)
        self.assertEqual(3, self.reader.page(Subscription())["retention_floor"])

    def test_all_pruned_history_preserves_allocated_watermark(self):
        watermark = self.reader.snapshot(Subscription())["high_watermark"]
        with self.database.write() as connection:
            connection.execute("DELETE FROM task_events")
        snapshot = self.reader.snapshot(Subscription())
        self.assertEqual(watermark, snapshot["high_watermark"])
        self.assertEqual(watermark, snapshot["retention_floor"])

    def test_snapshot_exposes_durable_gap_and_bounds_task_count(self):
        self.set_gap({"code": "CORRUPT_INTERIOR", "offset": 42, "expected_source_seq": 2})
        snapshot = self.reader.snapshot(Subscription())
        self.assertEqual("CORRUPT_INTERIOR", snapshot["ingest_gaps"][0]["gap"]["code"])
        self.assertEqual(snapshot["ingest_gaps"], self.reader.page(Subscription())["ingest_gaps"])
        self.create()
        with self.assertRaises(ScopeTooLarge):
            EventReader(self.database, snapshot_limit=1).snapshot(Subscription())


class TicketTests(unittest.TestCase):
    def test_ticket_is_short_lived_single_use_and_bounded(self):
        now = [1.0]
        tickets = TicketStore(ttl=5, capacity=1, clock=lambda: now[0])
        ticket = tickets.issue()
        self.assertEqual(43, len(ticket))
        with self.assertRaises(OverflowError):
            tickets.issue()
        self.assertTrue(tickets.consume(ticket))
        self.assertFalse(tickets.consume(ticket))
        expired = tickets.issue()
        now[0] = 6.0
        self.assertFalse(tickets.consume(expired))
        self.assertFalse(TicketStore().consume(tickets.issue()))


class EventAPITests(EventFixture):
    def app(self, *, enabled=True, gate=None, tickets=None):
        app = FastAPI()
        self.tickets = tickets or TicketStore()
        app.include_router(create_events_router(self.reader, self.tickets, gate=gate,
            stream_options=StreamOptions(poll_interval=0.01)))
        app.add_middleware(LocalBoundary, port=8765, session_token=TOKEN, origins=(ORIGIN,),
                           enable_websocket_events=enabled)
        return app

    def client(self, app):
        return TestClient(app, base_url=ORIGIN, client=("127.0.0.1", 50000))

    def ticket(self, client):
        response = client.post("/api/v1/ws/tickets", headers={"X-Workbench-Session": TOKEN})
        self.assertEqual(201, response.status_code)
        self.assertEqual("no-store", response.headers["cache-control"])
        return response.json()["ticket"]

    def connect(self, client, ticket, **kwargs):
        return client.websocket_connect("ws://127.0.0.1:8765/api/v1/ws/events", subprotocols=["cell-insight.v1", "ticket." + ticket],
                                        headers={"origin": ORIGIN}, **kwargs)

    def test_http_history_ticket_auth_and_cursor_error_contract(self):
        with self.client(self.app()) as client:
            self.assertEqual(401, client.get("/api/v1/events").status_code)
            self.assertEqual(401, client.post("/api/v1/ws/tickets").status_code)
            headers = {"X-Workbench-Session": TOKEN}
            page = client.get(f"/api/v1/tasks/{self.task.id}/events?limit=1", headers=headers)
            self.assertEqual(200, page.status_code)
            self.assertEqual(1, len(page.json()["items"]))
            snapshot = client.get("/api/v1/events/snapshot", headers=headers).json()
            self.assertIn("ingest_gaps", snapshot)
            response = client.get("/api/v1/events?after_event_id=999999", headers=headers)
            self.assertEqual(409, response.status_code)
            self.assertEqual("CURSOR_AHEAD", ErrorResponse.model_validate(response.json()).code)
            self.assertEqual(422, client.get("/api/v1/events?limit=501", headers=headers).status_code)

    def test_ticket_cannot_be_replayed_or_negotiated_back(self):
        with self.client(self.app()) as client:
            ticket = self.ticket(client)
            with self.connect(client, ticket) as websocket:
                self.assertEqual("cell-insight.v1", websocket.accepted_subprotocol)
                websocket.send_json({"op": "subscribe", "task_ids": [self.task.id]})
                self.assertEqual("snapshot", websocket.receive_json()["type"])
            with self.assertRaises(WebSocketDisconnect) as raised:
                with self.connect(client, ticket):
                    pass
            self.assertEqual(1008, raised.exception.code)

    def test_boundary_rejects_missing_origin_cookie_url_token_and_foreign_host(self):
        with self.client(self.app()) as client:
            cases = [({}, "/api/v1/ws/events"),
                     ({"origin": "https://attacker.example"}, "/api/v1/ws/events"),
                     ({"origin": ORIGIN, "cookie": "session=x"}, "/api/v1/ws/events"),
                     ({"origin": ORIGIN}, "/api/v1/ws/events?token=anything"),
                     ({"origin": ORIGIN, "host": "evil.example:8765"}, "/api/v1/ws/events"),
                     ({"origin": ORIGIN, "X-Workbench-Session": TOKEN}, "/api/v1/ws/events")]
            for headers, path in cases:
                with self.subTest(path=path, headers=list(headers)):
                    ticket = self.ticket(client)
                    with self.assertRaises(WebSocketDisconnect) as raised:
                        with client.websocket_connect("ws://127.0.0.1:8765" + path, headers=headers,
                            subprotocols=["cell-insight.v1", "ticket." + ticket]):
                            pass
                    self.assertEqual(1008, raised.exception.code)

    def test_disabled_and_invalid_ticket_are_closed(self):
        for enabled in (False, True):
            with self.client(self.app(enabled=enabled)) as client:
                with self.assertRaises(WebSocketDisconnect) as raised:
                    with self.connect(client, "x" * 43 if enabled else self.ticket(client)):
                        pass
                self.assertEqual(1008, raised.exception.code)

    def test_expired_ticket_and_nonloopback_peer_are_rejected(self):
        now = [0]
        store = TicketStore(ttl=1, clock=lambda: now[0])
        app = self.app(tickets=store)
        with self.client(app) as client:
            ticket = self.ticket(client)
            now[0] = 1
            with self.assertRaises(WebSocketDisconnect) as raised:
                with self.connect(client, ticket):
                    pass
            self.assertEqual(1008, raised.exception.code)
        ticket = store.issue()
        with TestClient(app, base_url=ORIGIN, client=("203.0.113.1", 50000)) as client:
            with self.assertRaises(WebSocketDisconnect) as raised:
                with self.connect(client, ticket):
                    pass
            self.assertEqual(1008, raised.exception.code)

    def test_duplicate_origin_host_and_subprotocol_fail_closed(self):
        async def scenario():
            forwarded, messages = [], []
            async def app(scope, receive, send):
                forwarded.append(scope)
            async def receive():
                return {"type": "websocket.connect"}
            async def send(message):
                messages.append(message)
            boundary = LocalBoundary(app, port=8765, session_token=TOKEN, origins=(ORIGIN,),
                                     enable_websocket_events=True)
            base = [(b"host", b"127.0.0.1:8765"), (b"origin", ORIGIN.encode()),
                    (b"sec-websocket-protocol", b"cell-insight.v1, ticket." + b"x" * 43)]
            for duplicate in base:
                scope = {"type": "websocket", "path": "/api/v1/ws/events", "client": ("127.0.0.1", 50000),
                         "headers": base + [duplicate], "subprotocols": ["cell-insight.v1", "ticket." + "x" * 43]}
                await boundary(scope, receive, send)
            self.assertEqual([], forwarded)
            self.assertEqual([1008, 1008, 1008], [message["code"] for message in messages])
        asyncio.run(scenario())

    def test_sansio_unsplit_protocol_line_is_normalized_with_same_strict_boundary(self):
        async def scenario():
            forwarded, messages = [], []
            async def app(scope, receive, send):
                forwarded.append(scope)
            async def receive():
                return {"type":"websocket.connect"}
            async def send(message):
                messages.append(message)
            boundary = LocalBoundary(app, port=8765, session_token=TOKEN, origins=(ORIGIN,), enable_websocket_events=True)
            valid = b'cell-insight.v1, ticket.' + b'x' * 43
            for raw in (valid, valid+b', extra', valid+b',', b'cell-insight.v1, ticket.'+b'x'*42,
                        b'x'*257, valid+b'\xff'):
                scope = {'type':'websocket','path':'/api/v1/ws/events','client':('127.0.0.1',50000),
                    'headers':[(b'host',b'127.0.0.1:8765'),(b'origin',ORIGIN.encode()),(b'sec-websocket-protocol',raw)],
                    'subprotocols':[raw.decode('latin1')]}
                await boundary(scope, receive, send)
            self.assertEqual(len(forwarded),1)
            self.assertEqual(forwarded[0]['subprotocols'],['cell-insight.v1','ticket.'+'x'*43])
            self.assertEqual(forwarded[0]['state']['websocket_ticket'],'x'*43)
            self.assertEqual([message['code'] for message in messages],[1008]*5)
        asyncio.run(scenario())

    def test_replay_live_new_commit_and_reconnect_exactly_once(self):
        self.append(7)
        with self.client(self.app()) as client:
            with self.connect(client, self.ticket(client)) as websocket:
                websocket.send_json({"op": "subscribe", "task_ids": [self.task.id]})
                snapshot = websocket.receive_json()
                late = self.append(2)
                seen = []
                while True:
                    message = websocket.receive_json()
                    if message["type"] == "replay_complete":
                        self.assertEqual(snapshot["high_watermark"], message["after_event_id"])
                        break
                    seen.append(message["event_id"])
                self.assertTrue(all(item <= snapshot["high_watermark"] for item in seen))
                seen.extend(websocket.receive_json()["event_id"] for _ in late)
                self.assertEqual(late, seen[-2:])
                self.assertEqual(sorted(set(seen)), seen)
                cursor = seen[-1]
            missed = self.append(3)
            with self.connect(client, self.ticket(client)) as websocket:
                websocket.send_json({"op": "subscribe", "task_ids": [self.task.id], "after_event_id": cursor})
                websocket.receive_json()
                replayed = []
                while True:
                    message = websocket.receive_json()
                    if message["type"] == "replay_complete":
                        break
                    replayed.append(message["event_id"])
                self.assertEqual(missed, replayed)

    def test_future_cursor_signals_resync_then_close(self):
        with self.client(self.app()) as client:
            with self.connect(client, self.ticket(client)) as websocket:
                websocket.send_json({"op": "subscribe", "after_event_id": 999999})
                message = websocket.receive_json()
                self.assertEqual("resync_required", message["type"])
                self.assertEqual("CURSOR_AHEAD", message["payload"]["code"])
                self.assertIsNone(message["event_id"])
                with self.assertRaises(WebSocketDisconnect) as raised:
                    websocket.receive_json()
                self.assertEqual(1013, raised.exception.code)

    def test_invalid_subscription_and_unavailable_service(self):
        with self.client(self.app()) as client:
            with self.connect(client, self.ticket(client)) as websocket:
                websocket.send_json({"op": "pause"})
                with self.assertRaises(WebSocketDisconnect) as raised:
                    websocket.receive_json()
                self.assertEqual(1008, raised.exception.code)
        def unavailable():
            raise SupervisorUnavailable()
        with self.client(self.app(gate=unavailable)) as client:
            response = client.get("/api/v1/events", headers={"X-Workbench-Session": TOKEN})
            self.assertEqual(503, response.status_code)
            ErrorResponse.model_validate(response.json())


class FakeSocket:
    """Deterministic bounded send/backpressure, without TestClient buffering."""
    def __init__(self, on_send=None):
        self.messages = []
        self.incoming = asyncio.Queue()
        self.close_code = None
        self.on_send = on_send

    async def receive(self):
        return await self.incoming.get()

    async def send_json(self, message):
        if self.on_send:
            await self.on_send(message)
        self.messages.append(message)

    async def close(self, *, code, reason):
        self.close_code = code

    def disconnect(self):
        self.incoming.put_nowait({"type": "websocket.disconnect", "code": 1000})


class StreamBackpressureTests(EventFixture):
    def run_async(self, scenario):
        async def run():
            await asyncio.wait_for(scenario(), 5)
            leftovers = [task for task in asyncio.all_tasks() if task.get_name().startswith("workbench-event-")]
            self.assertEqual([], leftovers, "Connection must cancel its producer and disconnect watcher")
        asyncio.run(run())

    def test_replay_commit_is_buffered_and_delivered_after_complete(self):
        async def scenario():
            late = []
            async def on_send(message):
                if message["type"] == "snapshot":
                    late.extend(await asyncio.to_thread(self.append, 3))
                    await asyncio.sleep(0.05)
                if message.get("event_id") == (late[-1] if late else None):
                    socket.disconnect()
            socket = FakeSocket(on_send)
            await stream_events(socket, self.reader, Subscription(), options=StreamOptions(poll_interval=0.01))
            types = [message["type"] for message in socket.messages]
            split = types.index("replay_complete")
            live = [message["event_id"] for message in socket.messages[split + 1:]]
            self.assertEqual(late, live)
        self.run_async(scenario)

    def test_slow_consumer_overflow_requires_resync_without_silent_drop(self):
        async def scenario():
            async def on_send(message):
                if message["type"] == "snapshot":
                    await asyncio.to_thread(self.append, 5)
                    await asyncio.sleep(0.1)
            socket = FakeSocket(on_send)
            await stream_events(socket, self.reader, Subscription(),
                options=StreamOptions(queue_size=1, poll_interval=0.01))
            self.assertEqual(1013, socket.close_code)
            gap = socket.messages[-1]
            self.assertEqual("resync_required", gap["type"])
            self.assertEqual("SLOW_CONSUMER", gap["payload"]["code"])
            replay = self.reader.page(Subscription(after_event_id=gap["payload"]["after_event_id"]))
            self.assertGreaterEqual(len(replay["items"]), 5)
        self.run_async(scenario)

    def test_blocked_transport_has_bounded_deadline(self):
        async def scenario():
            async def on_send(message):
                await asyncio.Event().wait()
            socket = FakeSocket(on_send)
            await stream_events(socket, self.reader, Subscription(),
                options=StreamOptions(send_timeout=0.03, poll_interval=0.01))
            self.assertEqual(1013, socket.close_code)
        self.run_async(scenario)

    def test_idle_disconnect_and_actor_shutdown_cancel_connection_tasks(self):
        for shutdown in (False, True):
            async def scenario():
                ready = [True]
                def gate():
                    if not ready[0]:
                        raise SupervisorUnavailable()
                async def on_send(message):
                    if message["type"] == "replay_complete":
                        if shutdown:
                            ready[0] = False
                        else:
                            socket.disconnect()
                socket = FakeSocket(on_send)
                await stream_events(socket, self.reader, Subscription(), gate=gate,
                    options=StreamOptions(poll_interval=0.01))
                if shutdown:
                    self.assertEqual("STREAM_UNAVAILABLE", socket.messages[-1]["payload"]["code"])
                    self.assertEqual(1013, socket.close_code)
            self.run_async(scenario)

    def test_ephemeral_hints_never_claim_a_durable_cursor(self):
        # This is a provider extension contract test, not a resource sampler or
        # a real log watcher. Those producers are intentionally not fabricated.
        async def scenario():
            hint = ephemeral_event("log.available", {"stream": "stdout", "end_offset": 42},
                                   task_id=self.task.id, run_id=self.task.run_id)
            async def on_send(message):
                if message["type"] == "log.available":
                    socket.disconnect()
            socket = FakeSocket(on_send)
            await stream_events(socket, self.reader, Subscription(), ephemeral_source=lambda _: [hint],
                options=StreamOptions(poll_interval=0.01))
            delivered = [message for message in socket.messages if message["type"] == "log.available"]
            self.assertTrue(delivered)
            self.assertTrue(all(message["ephemeral"] and message["event_id"] is None for message in delivered))
        self.run_async(scenario)

    def test_live_gap_appears_and_clears_without_advancing_event_cursor(self):
        async def scenario():
            expected = {"code": "CORRUPT_INTERIOR", "offset": 42, "expected_source_seq": 2}
            original = self.reader.snapshot(Subscription())["high_watermark"]
            async def on_send(message):
                if message["type"] == "replay_complete":
                    await asyncio.to_thread(self.set_gap, expected)
                elif message["type"] == "stream.gap":
                    if message["payload"].get("cleared"):
                        socket.disconnect()
                    else:
                        await asyncio.to_thread(self.set_gap, None)
            socket = FakeSocket(on_send)
            await stream_events(socket, self.reader, Subscription(), options=StreamOptions(poll_interval=0.01))
            gaps = [message for message in socket.messages if message["type"] == "stream.gap"]
            self.assertEqual([expected, {"cleared": True}], [message["payload"] for message in gaps])
            self.assertTrue(all(message["event_id"] is None and message["ephemeral"] for message in gaps))
            self.assertEqual(original, self.reader.snapshot(Subscription())["high_watermark"])
        self.run_async(scenario)


if __name__ == "__main__":
    unittest.main()
