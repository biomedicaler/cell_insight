"""Authenticated persistent history and browser-compatible ticketed WebSocket."""
from __future__ import annotations

import asyncio
import json
from typing import Annotated, Callable

from fastapi import APIRouter, Query, Request, WebSocket
from pydantic import ValidationError
from starlette.websockets import WebSocketDisconnect

from ..contracts import UUIDString
from ..repository import NotFound
from ..security import error_response
from ..streams import (CursorError, EventReader, ScopeTooLarge, StreamOptions,
                       Subscription, TicketStore, stream_events)
from ..tasks import TaskServiceUnavailable


def create_events_router(reader: EventReader, tickets: TicketStore, *, gate: Callable | None = None,
                         stream_options: StreamOptions | None = None,
                         ephemeral_source: Callable | None = None) -> APIRouter:
    """Mount only when task management is explicitly enabled.

    LocalBoundary supplies HTTP session authorization and validates the WS
    loopback/Host/Origin/subprotocol boundary. No cookie or URL credential exists.
    """
    router = APIRouter(prefix="/api/v1", tags=["events"])
    options = stream_options or StreamOptions()

    def invoke(request, operation):
        try:
            if gate:
                gate()
            return operation()
        except TaskServiceUnavailable:
            return error_response(503, "SUPERVISOR_UNAVAILABLE", "Event service is not ready.", request.state.request_id)
        except NotFound:
            return error_response(404, "EVENT_SCOPE_NOT_FOUND", "Task or Run was not found.", request.state.request_id)
        except CursorError as error:
            return error_response(409, error.code, "Reload the snapshot and replay from zero.",
                                  request.state.request_id, [{"path": "after_event_id", "code": error.code,
                                    "message": f"Available cursor bounds: {error.floor} to {error.watermark}."}])
        except ScopeTooLarge:
            return error_response(413, "EVENT_SCOPE_TOO_LARGE", "Select fewer tasks or runs.", request.state.request_id)
        except OverflowError:
            return error_response(503, "WS_TICKET_CAPACITY", "Retry ticket creation after existing tickets expire.", request.state.request_id)

    @router.post("/ws/tickets", status_code=201)
    def issue_ticket(request: Request):
        return invoke(request, lambda: {"ticket": tickets.issue(), "expires_in": tickets.ttl,
                                        "protocol": "cell-insight.v1"})

    @router.get("/events/snapshot")
    def snapshot(request: Request,
                 task_id: Annotated[list[UUIDString] | None, Query(max_length=100)] = None,
                 run_id: Annotated[list[UUIDString] | None, Query(max_length=100)] = None,
                 after_event_id: Annotated[int, Query(ge=0)] = 0):
        subscription = Subscription(task_ids=task_id or [], run_ids=run_id or [], after_event_id=after_event_id)
        return invoke(request, lambda: reader.snapshot(subscription))

    @router.get("/events")
    def events(request: Request,
               task_id: Annotated[list[UUIDString] | None, Query(max_length=100)] = None,
               run_id: Annotated[list[UUIDString] | None, Query(max_length=100)] = None,
               after_event_id: Annotated[int, Query(ge=0)] = 0,
               limit: Annotated[int, Query(ge=1, le=500)] = 100):
        subscription = Subscription(task_ids=task_id or [], run_ids=run_id or [], after_event_id=after_event_id)
        return invoke(request, lambda: reader.page(subscription, limit=limit))

    @router.get("/tasks/{task_id}/events")
    def task_events(task_id: UUIDString, request: Request,
                    after_event_id: Annotated[int, Query(ge=0)] = 0,
                    limit: Annotated[int, Query(ge=1, le=500)] = 100):
        subscription = Subscription(task_ids=[task_id], after_event_id=after_event_id)
        return invoke(request, lambda: reader.page(subscription, limit=limit))

    @router.websocket("/ws/events")
    async def websocket_events(websocket: WebSocket):
        # The boundary, not a query parameter or arbitrary client header,
        # supplies this value. Consume before accept; retries need a new ticket.
        ticket = websocket.scope.get("state", {}).pop("websocket_ticket", None)
        if ticket is None or not tickets.consume(ticket):
            await websocket.close(code=1008, reason="WebSocket authorization rejected.")
            return
        try:
            if gate:
                await asyncio.to_thread(gate)
        except TaskServiceUnavailable:
            await websocket.close(code=1013, reason="Event service is not ready.")
            return
        await websocket.accept(subprotocol="cell-insight.v1")
        try:
            message = await asyncio.wait_for(websocket.receive_text(), options.subscribe_timeout)
            if len(message.encode("utf-8")) > 16384:
                raise ValueError("Subscription exceeds bounded message size")
            data = json.loads(message)
            if not isinstance(data, dict) or data.get("op") != "subscribe":
                raise ValueError("An explicit subscribe operation is required")
            subscription = Subscription.model_validate_json(message)
        except WebSocketDisconnect:
            return
        except (TimeoutError, ValueError, KeyError, ValidationError):
            await websocket.close(code=1008, reason="Supply one valid bounded subscription.")
            return
        await stream_events(websocket, reader, subscription, options=options, gate=gate,
                            ephemeral_source=ephemeral_source)

    return router
