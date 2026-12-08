"""Background-delegation control for the API server: stop ONE ``delegate_task`` unit by its id.

``/v1/runs/{id}/stop`` ends a turn and ``interrupt_for_session`` every delegation of a conversation;
neither can stop a single background unit, which outlives the turn that started it."""

from __future__ import annotations

import asyncio
import re
from typing import Any

from aiohttp import web

_DELEGATION_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


def _http_routes(adapter) -> list[tuple[str, str, Any]]:
    async def stop(request: web.Request) -> web.Response:
        return await handle_stop_delegation(adapter, request)

    return [("POST", "/v1/delegations/{delegation_id}/stop", stop)]


def _stop(delegation_id: str) -> tuple[int, dict[str, Any]]:
    from agent.subagents.background import get_durable_delegation, interrupt_delegation

    body: dict[str, Any] = {"delegation_id": delegation_id}
    # The registry is process-wide and the ledger is per profile: a unit this profile's ledger
    # does not hold belongs to another profile, whose key this caller did not present.
    if get_durable_delegation(delegation_id) is None:
        return 404, {**body, "status": "not_found"}
    outcome = interrupt_delegation(delegation_id, reason="api_server")
    if outcome == "stopping":
        return 202, {**body, "status": outcome}
    # Read again: it may have ended between the two. Never "stopped" unless the ledger says so.
    state = (get_durable_delegation(delegation_id) or {}).get("state")
    return 409, {**body, "status": outcome, "state": state}


async def handle_stop_delegation(adapter, request: web.Request) -> web.Response:
    """POST /v1/delegations/{delegation_id}/stop — ask one background unit to stop. 202 means asked, not
    stopped: the unit's ledger row says how it ended (``interrupted`` once it has stopped)."""
    if (auth_err := adapter._check_auth(request)) is not None:
        return auth_err
    delegation_id = request.match_info["delegation_id"]
    if not _DELEGATION_ID.fullmatch(delegation_id):
        return web.json_response({"delegation_id": delegation_id, "status": "not_found"}, status=404)
    status, body = await asyncio.to_thread(_stop, delegation_id)
    return web.json_response(body, status=status)
