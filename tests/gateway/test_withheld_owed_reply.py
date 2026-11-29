"""(fork) An owed reply whose whole stored text is Memoe's Slack cleanup marker is never sent.

A crash between a turn settling and its marker clearing lets the cleanup replace the saved reply, and
recovery then ledgers the cleanup's text as the reply the chat is owed. These drive the real recovery,
claim and redelivery code over a real store; only the adapter is fake.
"""

import asyncio
import logging
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway import delivery_ledger as dl
from gateway.config import GatewayConfig, Platform
from gateway.run import GatewayRunner
from gateway.session import SessionSource, SessionStore
from persistence.authority.coordination import OBLIGATION_WITHHELD_SLACK_TEXT as MARKER
from persistence.sqlite.gateway import _delivery_ledger as sqlite_ledger
from persistence_assembly import profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.gateway.fixtures.storage_handles import storage_handle

FORMS = [MARKER, MARKER + " ", MARKER + "\n", "\n " + MARKER + " \n"]
DAY = dl.STALE_AFTER_SECONDS


@pytest.fixture(autouse=True)
def _store_home(tmp_path, monkeypatch):
    home = tmp_path / "ledger"
    home.mkdir()
    monkeypatch.setattr(dl, "_scope", lambda: profile_scope(home=home))
    sqlite_ledger._withheld_logged.clear()


def _sql(sql, params=()):
    raw_holder(storage_handle(dl._scope().profile_dir))._execute_write(lambda conn: conn.execute(sql, params))


def _row(oid):
    with raw_holder(storage_handle(dl._scope().profile_dir))._read_ctx() as conn:
        return dict(conn.execute("SELECT * FROM delivery_obligations WHERE obligation_id=?", (oid,)).fetchone())


def _record(oid, content, *, platform="slack", chat="C1", state="pending", error=None, dead=True):
    dl.record_obligation(obligation_id=oid, session_key=f"agent:main:{platform}:channel:{chat}", platform=platform,
                         chat_id=chat, thread_id=None, content=content)
    if state == "attempting":
        dl.mark_attempting(oid)
    elif state == "failed":
        dl.mark_failed(oid, error or "boom")
    if dead:
        _orphan()


def _orphan():
    """The process that owned every unsettled row is gone, as after a crash."""
    _sql("UPDATE delivery_obligations SET owner_pid=NULL, owner_started_at=NULL WHERE state!='delivered'")


def _runner(*platforms):
    runner = object.__new__(GatewayRunner)
    adapters = {p: MagicMock(send=AsyncMock(return_value=SimpleNamespace(success=True, error=""))) for p in platforms}
    runner.adapters, runner._profile_adapters, runner.session_store = adapters, {}, None
    runner._active_profile_name = lambda: "default"
    runner._async_session_store = MagicMock(clear_resume_pending=AsyncMock(), _store=None)
    return runner


def _sent(runner, platform=Platform.SLACK):
    return [call.kwargs["content"] for call in runner.adapters[platform].send.await_args_list]


def test_the_marker_is_exactly_the_cleanups():
    assert len(MARKER) == 77 and [c for c in MARKER if not c.isascii()] == ["—"]


@pytest.mark.asyncio
@pytest.mark.parametrize("content", FORMS)
@pytest.mark.parametrize("state,error", [("pending", None), ("attempting", None), ("failed", "boom"),
                                         ("failed", "flood_control:0.001"), ("failed", "flood_control:900")])
async def test_startup_never_sends_or_changes_it_even_after_another_restart(content, state, error, caplog):
    """``boom``/``attempting`` would carry the recovered prefix, a flood row the flood one, or be adopted."""
    _record("before", "the reply before", state="attempting")
    _record("gone", content, state=state, error=error)
    _record("after", "the reply after")
    _record("other-chat", "another chat's reply", chat="C2")
    _record("telegram", "a telegram reply", platform="telegram", chat="42")
    await asyncio.sleep(0.01)  # past the 1 ms flood wait
    kept = _row("gone")
    runner = _runner(Platform.SLACK, Platform.TELEGRAM)
    with caplog.at_level(logging.INFO):
        for _restart in range(2):
            await runner._redeliver_pending_obligations()
            _orphan()
            kept["owner_pid"] = kept["owner_started_at"] = None
            assert _row("gone") == kept
    assert sorted(_sent(runner)) == sorted(
        [dl.RECOVERED_MARKER + "the reply before", "the reply after", "another chat's reply"])
    assert _sent(runner, Platform.TELEGRAM) == ["a telegram reply"]
    lines = [r.getMessage() for r in caplog.records if "withheld" in r.getMessage()]
    assert len(lines) == 1 and "gone" in lines[0] and MARKER not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("content", FORMS)
@pytest.mark.parametrize("error", ["send_path_degraded", "flood_control:0.001", "boom"])
async def test_reconnects_and_retry_timers_never_send_or_change_it(content, error, monkeypatch):
    _record("gone", content, state="failed", error=error, dead=False)
    _record("real", "the real reply", state="failed", error="send_path_degraded", dead=False)
    _sql("UPDATE delivery_obligations SET updated_at=updated_at-60")  # every wait has passed
    kept = _row("gone")
    runner = _runner(Platform.SLACK)
    assert dl.pending_retries() == []  # no timer: it would fire every few seconds for a row nothing claims
    for _reconnect in range(2):
        await runner._redeliver_failed_obligations_for_platform(Platform.SLACK)
        assert _row("gone") == kept
    assert _sent(runner) == [dl.RECONNECTED_MARKER + "the real reply"]


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", [None, dl.RECOVERED_MARKER, dl.RECONNECTED_MARKER, dl.FLOOD_MARKER])
async def test_one_that_reaches_the_send_is_not_sent_or_settled(prefix):
    """The check reads the stored text, so no recovered-reply prefix can hide it."""
    _record("gone", MARKER, dead=False)
    dl.mark_attempting("gone")
    kept = _row("gone")
    runner = _runner(Platform.SLACK)
    row = {"obligation_id": "gone", "session_key": "k", "platform": "slack", "chat_id": "C1", "thread_id": None,
           "content": MARKER, "profile": "default", "attempts": 1, "needs_marker": prefix is not None}
    if prefix:
        row["marker"] = prefix
    assert await runner._redeliver_claimed_obligations([row]) == 0
    assert _sent(runner) == [] and _row("gone") == kept and kept["state"] == "attempting"


@pytest.mark.asyncio
@pytest.mark.parametrize("content,platform", [
    (f"Slack shows this: {MARKER}", "slack"), (f"{MARKER}\n\nThat is the note you asked about.", "slack"),
    (f"> {MARKER}", "slack"), (MARKER[:-1], "slack"), (MARKER, "telegram"), (MARKER + "\n", "telegram")])
async def test_a_reply_that_quotes_it_and_other_platforms_are_unchanged(content, platform):
    _record("ob", content, platform=platform)
    runner = _runner(Platform.SLACK, Platform.TELEGRAM)
    assert await runner._redeliver_pending_obligations() == 1
    assert _sent(runner, Platform(platform)) == [content]
    assert _row("ob")["state"] == "delivered"


@pytest.mark.parametrize("connected", [True, False])
def test_the_existing_limits_still_abandon_it_and_keep_its_text(connected):
    targets = {"slack"} if connected else set()
    _record("old", MARKER)
    _record("spent", MARKER, chat="C2")
    _sql("UPDATE delivery_obligations SET attempts=? WHERE obligation_id='spent'", (dl.MAX_ATTEMPTS,))
    kept = _row("old")
    created = kept["created_at"]
    assert dl.sweep_recoverable(created + DAY - 1, deliverable_platforms=targets) == []
    assert _row("old") == kept and _row("spent")["state"] == "abandoned"
    assert dl.sweep_recoverable(created + DAY + 1, deliverable_platforms=targets) == []
    assert _row("old") == {**kept, "state": "abandoned", "updated_at": created + DAY + 1}


def test_a_live_owners_row_is_abandoned_by_the_reconnect_sweep_after_the_limit():
    _record("old", MARKER, state="failed", error="send_path_degraded", dead=False)
    kept = _row("old")
    assert dl.sweep_failed_for_runtime("slack", now=kept["created_at"] + DAY - 1) == []
    assert _row("old") == kept
    late = kept["created_at"] + DAY + 1
    assert dl.sweep_failed_for_runtime("slack", now=late) == []
    assert _row("old") == {**kept, "state": "abandoned", "updated_at": late}


def _direct_source():
    return SessionSource(platform=Platform.SLACK, chat_id="D1", user_id="U1", chat_type="dm")


def _relay_source():
    from gateway.relay.ws_transport import _event_from_wire
    event = _event_from_wire({"text": "hi", "message_id": "1.1", "source": {
        "platform": "slack", "chat_id": "D1", "user_id": "U1", "chat_type": "dm"}})
    assert event.source.delivered_via_upstream_relay
    return event.source


@pytest.mark.asyncio
@pytest.mark.parametrize("make_source", [_direct_source, _relay_source], ids=["direct", "relay"])
async def test_a_crash_left_marker_is_ledgered_as_slack_and_not_resumed_or_sent(tmp_path, make_source):
    """The crash itself: the cleanup replaced the saved reply before the turn's marker was cleared."""
    runner = _runner(Platform.SLACK)
    store = runner.session_store = SessionStore(sessions_dir=tmp_path / "sessions", config=GatewayConfig())
    runner._async_session_store = None
    runner.__dict__.pop("_async_session_store")
    source = make_source()
    entry = store.get_or_create_session(source)
    store.mark_turn_active(entry.session_key)
    store.append_to_transcript(entry.session_id, {"role": "user", "content": MARKER})
    store.append_to_transcript(entry.session_id, {"role": "assistant", "content": MARKER})
    try:
        assert await runner._recover_unclean_sessions() == (0, 1)
        with store._lock:
            entry = store._entries[entry.session_key]
        assert (entry.resume_pending, entry.active_turn_token) == (False, None)
        with raw_holder(storage_handle(dl._scope().profile_dir))._read_ctx() as conn:
            (oid, platform, content), = [tuple(r) for r in conn.execute(
                "SELECT obligation_id, platform, content FROM delivery_obligations")]
        assert (platform, content) == ("slack", MARKER)
        kept, saved = _row(oid), store.load_transcript(entry.session_id)
        for _restart in range(2):
            assert await runner._redeliver_pending_obligations() == 0
        assert _sent(runner) == [] and _row(oid) == kept
        assert store.load_transcript(entry.session_id) == saved
    finally:
        store.close_all_db_handles()


def test_withheld_rows_still_count_against_nothing_else():
    """Retention and the row cap treat it as any other unsettled row: a later record does not drop it."""
    _record("gone", MARKER)
    _sql("UPDATE delivery_obligations SET updated_at=?", (time.time() - 30 * DAY,))
    _record("later", "a later reply", dead=False)
    assert _row("gone")["content"] == MARKER and _row("gone")["state"] == "pending"
