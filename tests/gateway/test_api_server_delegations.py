"""POST /v1/delegations/{id}/stop, through the adapter's own route table."""

import threading

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from agent.subagents import background as ad

KEY = "sk-delegation-stop-key-0123456789"
AUTH = {"Authorization": f"Bearer {KEY}"}


@pytest.fixture(autouse=True)
def _clean(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    ad._reset_for_tests()
    yield
    ad._reset_for_tests()


def _client():
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={"key": KEY}))
    app = web.Application()
    rows = [r for r in adapter._http_route_table() if "/v1/delegations/" in r[1]]
    assert rows, "the route is not in the table connect() registers"
    for method, path, handler in rows:
        app.router.add_route(method, path, handler)
    return TestClient(TestServer(app))


def _start(name):
    stopped = threading.Event()

    def run():
        stopped.wait(10)
        return {"results": [{"task_index": 0, "status": "interrupted"}]}

    out = ad.dispatch_async_delegation_batch(
        goals=["g"], context=None, toolsets=None, role="leaf", model=None, session_key="moe",
        parent_session_id="s", runner=run, interrupt_fn=stopped.set, delegation_id=name, max_async_children=4)
    assert out["status"] == "dispatched"
    return stopped


@pytest.mark.asyncio
async def test_stops_one_and_only_with_the_key():
    a, b = _start("deleg_a"), _start("deleg_b")
    try:
        async with _client() as cli:
            assert (await cli.post("/v1/delegations/deleg_a/stop")).status == 401
            assert not a.is_set()
            resp = await cli.post("/v1/delegations/deleg_a/stop", headers=AUTH)
            assert resp.status == 202
            assert (await resp.json())["status"] == "stopping"
            assert a.is_set() and not b.is_set()
    finally:
        b.set()


@pytest.mark.asyncio
async def test_a_job_this_profile_does_not_hold_is_not_found(tmp_path, monkeypatch):
    other = _start("deleg_other")
    try:
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "another-profile"))
        (tmp_path / "another-profile").mkdir()
        async with _client() as cli:
            resp = await cli.post("/v1/delegations/deleg_other/stop", headers=AUTH)
            assert resp.status == 404
        assert not other.is_set()
    finally:
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        other.set()


@pytest.mark.asyncio
async def test_a_finished_job_says_how_it_ended():
    _start("deleg_done").set()
    import asyncio
    for _ in range(200):
        if ad.get_durable_delegation("deleg_done")["state"] != "running":
            break
        await asyncio.sleep(0.02)
    for _ in range(200):
        if ad._records["deleg_done"]["status"] not in ad._LIVE_STATES:
            break
        await asyncio.sleep(0.02)
    async with _client() as cli:
        resp = await cli.post("/v1/delegations/deleg_done/stop", headers=AUTH)
        assert resp.status == 409
        body = await resp.json()
        assert (body["status"], body["state"]) == ("not_running", "error")


@pytest.mark.asyncio
async def test_a_wrong_key_signals_nothing():
    job = _start("deleg_key")
    try:
        async with _client() as cli:
            resp = await cli.post("/v1/delegations/deleg_key/stop", headers={"Authorization": "Bearer wrong"})
            assert resp.status == 401
        assert not job.is_set() and not ad.stop_requested("deleg_key")
    finally:
        job.set()


@pytest.mark.asyncio
async def test_a_failed_signal_is_a_conflict():
    job = _start("deleg_broken")

    def _raise():
        raise RuntimeError("no")

    ad._records["deleg_broken"]["interrupt_fn"] = _raise
    try:
        async with _client() as cli:
            resp = await cli.post("/v1/delegations/deleg_broken/stop", headers=AUTH)
            assert resp.status == 409
            body = await resp.json()
            assert (body["status"], body["state"]) == ("failed", "running")
    finally:
        job.set()


@pytest.mark.asyncio
async def test_a_stranger_id_is_not_found():
    async with _client() as cli:
        assert (await cli.post("/v1/delegations/deleg_nobody/stop", headers=AUTH)).status == 404
