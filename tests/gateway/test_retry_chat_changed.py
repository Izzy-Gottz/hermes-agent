"""``/retry`` reads a chat, then writes most of it back. If any stored value changed in between (Memoe's Slack
cleanup replaces words in place, so row ids stay the same), the write must refuse and change nothing.

Same rig as ``test_retry_withheld_message``: the real adapter base, GatewayRunner, authority and SQLite
store. Only the model turn and the outgoing send are fakes.
"""
import asyncio
import copy
import gc
import logging
import pickle
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from agent.i18n import SUPPORTED_LANGUAGES, t
from gateway.config import Platform
from gateway.platforms.base import MessageEvent
from gateway.session_authorities import active_authority
from persistence.conversation.active_rows import ActiveRows
from tests.gateway.test_retry_replacement import _composite_carrier
from tests.gateway.test_retry_withheld_message import LONG, NOT_KEPT, chat  # noqa: F401 -- fixture
from tests.waiting import async_wait_until

CHANGED = "This chat changed while I was getting ready to retry, so I didn't do anything. Please try again."
BOTH_ROUTES = pytest.mark.parametrize("owned", [True, False], ids=["authority", "no-authority"])
OLD = (("user", "zebrafish question"), ("assistant", "walrusword reply"))


def _between(c, change):
    """Run *change* after ``/retry`` has read the chat and before it writes, once."""
    original, after = c.runner._retry_readmission_reply, []

    def wrapped(source, text):
        if not after:
            change()
            after.append(_everything(c))
        return original(source, text)

    c.runner._retry_readmission_reply = wrapped
    return after


def _everything(c):
    """The chat's rows, sessions, admissions and both search indexes."""
    db = c._db()
    try:
        found = [tuple(r) for r in db.execute("SELECT count(*) FROM session_admissions")]
        for word in ("zebrafish", "walrusword"):
            found += [tuple(r) for table in ("messages_fts", "messages_fts_trigram")
                      for r in db.execute(f"SELECT count(*) FROM {table} WHERE {table} MATCH ?", (word,))]
            found.append(db.execute("SELECT count(*) FROM messages WHERE content LIKE ?", (f"%{word}%",)).fetchone()[0])
        ids = [tuple(r) for r in db.execute("SELECT id FROM sessions ORDER BY id")]
    finally:
        db.close()
    return c.rows(), found, ids


def _sql(c, statement, *args):
    db = c._db()
    with db:
        done = db.execute(statement, args).rowcount
    db.close()
    return done


@pytest.mark.asyncio
@BOTH_ROUTES
@pytest.mark.parametrize("last", ["plain", "summary"])
async def test_words_cleaned_after_the_read_are_not_put_back(chat, owned, last):
    """Before the fix, both old messages came back as new rows and in both indexes."""
    c = await chat(owned=owned)
    ask = _composite_carrier("book the dentist")["content"] if last == "summary" else "book the dentist"
    c.save(*OLD, ("user", ask), ("assistant", "done"))
    cleaned_ids = list(c.ids_of([content for _role, content in OLD]).values())
    assert len(cleaned_ids) == 2
    after = _between(c, lambda: c.clean_rows(cleaned_ids))  # the last turn itself is untouched

    assert await c.say("/retry") == [CHANGED]
    assert c.calls == [] and len(after) == 1
    assert _everything(c) == after[0]
    assert after[0][1][1:] == [(0,), (0,), 0] * 2
    # Nothing is left behind: asked again, it runs.
    assert await c.say("/retry", message_id="m-2") == ["the new answer"]
    assert c.calls == ["book the dentist"]
    assert _everything(c)[1][1:] == [(0,), (0,), 0] * 2


@pytest.mark.asyncio
@BOTH_ROUTES
async def test_the_whole_chat_cleaned_after_the_read_gets_the_marker_reply(chat, owned):
    c = await chat(owned=owned)
    c.save(*OLD, ("user", "book the dentist"), ("assistant", "done"))
    after = _between(c, c.clean)
    assert await c.say("/retry") == [NOT_KEPT]
    assert c.calls == [] and _everything(c) == after[0]


@pytest.mark.asyncio
@BOTH_ROUTES
async def test_a_failed_second_look_says_the_chat_changed(chat, owned, monkeypatch):
    c = await chat(owned=owned)
    c.save(*OLD, ("user", "book the dentist"), ("assistant", "done"))

    def change():
        c.clean_rows([c.ids_of(["zebrafish question"])["zebrafish question"]])
        monkeypatch.setattr(type(c.runner.session_store._persistence_for_session_id(c.sid).lineage),
                            "resume_lineage_ids", lambda *_a: 1 / 0)

    _between(c, change)
    assert await c.say("/retry") == [CHANGED]
    assert c.calls == []


@pytest.mark.asyncio
@BOTH_ROUTES
async def test_a_change_to_any_column_is_refused(chat, owned):
    """Every column in the real table, each in turn, read from the database so a new one is covered too."""
    c = await chat(owned=owned)
    c.save(*OLD, ("user", "book the dentist"), ("assistant", "done"))
    db = c._db()
    columns = [row["name"] for row in db.execute("PRAGMA table_info(messages)")]
    db.close()
    assert {"content", "display_metadata", "reasoning_details", "tool_calls", "absorbed_message_uids",
            "platform_message_id", "timestamp", "api_content"} <= set(columns)
    row_id = c.ids_of(["zebrafish question"])["zebrafish question"]
    read = c.runner.session_store._persistence_for_session_id(c.sid).messages
    for column in (name for name in columns if name not in {"id", "session_id", "active"}):
        held = read.read_active_rows(c.sid)
        [(old,)] = [tuple(r) for r in _query(c, f"SELECT {column} FROM messages WHERE id=?", row_id)]
        new = "assistant" if column == "role" else 7 if isinstance(old, (int, float)) and old != 7 else "changed"
        assert _sql(c, f"UPDATE messages SET {column}=? WHERE id=?", new, row_id) == 1
        with pytest.raises(Exception) as refused:
            _write(c, held)
        assert type(refused.value).__name__ == "ActiveRowsChanged", column
        assert _sql(c, f"UPDATE messages SET {column}=? WHERE id=?", old, row_id) == 1
        held.clear()


def _query(c, statement, *args):
    db = c._db()
    try:
        return db.execute(statement, args).fetchall()
    finally:
        db.close()


def _write(c, held):
    c.runner.session_store.rewrite_transcript(c.sid, [{"role": "user", "content": "x"}], active_only=True,
                                              reject_active_turn_lease=True, expected_rows=held)


ROW_CHANGES = {
    "a new row": lambda c, _row: c.save(("assistant", "later")),
    "a removed row": lambda c, row: _sql(c, "DELETE FROM messages WHERE id=?", row),
    "a hidden row": lambda c, row: _sql(c, "UPDATE messages SET active=0 WHERE id=?", row),
    "a value that is now empty": lambda c, row: _sql(c, "UPDATE messages SET content=NULL WHERE id=?", row),
    "only the type": lambda c, row: _sql(c, "UPDATE messages SET content=CAST(content AS BLOB) WHERE id=?", row),
    "a new column": lambda c, _row: _sql(c, "ALTER TABLE messages ADD COLUMN added_later TEXT DEFAULT 'x'"),
}


@pytest.mark.asyncio
@BOTH_ROUTES
@pytest.mark.parametrize("change", list(ROW_CHANGES))
async def test_rows_and_columns_that_come_go_or_change_type_are_refused(chat, owned, change):
    c = await chat(owned=owned)
    c.save(*OLD, ("user", "book the dentist"), ("assistant", "done"))
    row_id = c.ids_of(["zebrafish question"])["zebrafish question"]
    after = _between(c, lambda: ROW_CHANGES[change](c, row_id))
    replies = await c.say("/retry")
    assert len(replies) == 1 and replies[0] in {CHANGED, t("gateway.retry.failed_unchanged", lang="en")}
    assert c.calls == [] and _everything(c) == after[0]


@pytest.mark.asyncio
@BOTH_ROUTES
async def test_a_chat_that_moved_to_a_new_session_is_refused(chat, owned):
    c = await chat(owned=owned)
    c.save(*OLD, ("user", "book the dentist"), ("assistant", "done"))
    moved = c.runner.session_store._persistence_for_session_id(c.sid)
    before = c.sid

    def change():
        c.runner.session_store._lazy("_transcript_reroutes", dict)[before] = "elsewhere"

    after = _between(c, change)
    replies = await c.say("/retry")
    assert moved is not None and replies == [CHANGED]
    assert c.calls == [] and c.rows() == after[0][0]


@pytest.mark.asyncio
@BOTH_ROUTES
@pytest.mark.parametrize("platform", [Platform.SLACK, Platform.TELEGRAM], ids=lambda p: p.value)
async def test_ordinary_retries_keep_working_twice_in_a_row(chat, owned, platform):
    c = await chat(platform, owned=owned)
    assert await c.say("book the dentist") == ["the new answer"]
    c.save(("user", "book the dentist"), ("assistant", "done"))
    for n in (2, 3):
        assert (await c.say("/retry", message_id=f"m-{n}"))[-1:] == ["the new answer"]
        c.save(("user", "book the dentist"), ("assistant", "done again"))
    assert c.calls == ["book the dentist"] * 3


@pytest.mark.asyncio
@BOTH_ROUTES
async def test_a_turn_without_a_reply_retries(chat, owned):
    c = await chat(owned=owned)
    c.save(*OLD, ("user", "book the dentist"))
    assert await c.say("/retry") == ["the new answer"]
    assert c.calls == ["book the dentist"]


@pytest.mark.asyncio
@BOTH_ROUTES
async def test_a_chat_compressed_to_new_sessions_still_retries(chat, owned):
    """An admission names the first session of a compressed chat and the rewrite names the newest one."""
    c = await chat(owned=owned)
    first = c.sid
    c.save(*LONG, ("user", "book the dentist"), ("assistant", "done"))
    await c.compress(in_place=False)
    assert c.sid != first
    assert await c.say("/retry") == ["the new answer"]
    assert c.calls == ["book the dentist"]


@pytest.mark.asyncio
@BOTH_ROUTES
@pytest.mark.parametrize("changes", [True, False], ids=["refused", "runs"])
async def test_the_copy_is_freed_and_its_text_is_never_printed_or_logged(chat, owned, changes, monkeypatch, caplog):
    c = await chat(owned=owned)
    c.save(*OLD, ("user", "book the dentist"), ("assistant", "done"))
    made, real = [], ActiveRows.__init__

    def keep(self, *args):
        real(self, *args)
        made.append(self)

    monkeypatch.setattr(ActiveRows, "__init__", keep)
    caplog.set_level(logging.DEBUG)
    if changes:
        _between(c, lambda: c.clean_rows([c.ids_of(["zebrafish question"])["zebrafish question"]]))
    held_during_turn = []
    real_run = c.runner._run_agent

    async def run_agent(**kwargs):
        held_during_turn.append([rows._held for rows in made])
        return await real_run(**kwargs)

    c.runner._run_agent = run_agent
    await c.say("/retry")
    assert len(made) == 1 and made[0]._held is None
    assert held_during_turn == ([] if changes else [[None]])
    assert not [r for r in caplog.records if "zebrafish" in r.getMessage() or "walrusword" in r.getMessage()
                or (r.exc_info and "zebrafish" in str(r.exc_info[1]))]
    from gateway.session_retry_admission import RetryRewrite
    gc.collect()
    assert [r for r in gc.get_objects() if isinstance(r, RetryRewrite) and r.rewrite is not None] == []


@pytest.mark.asyncio
async def test_a_cancelled_retry_does_not_free_the_copy_its_write_still_needs(chat):
    """The admission write is shielded, so it commits and frees the copy itself."""
    c = await chat()
    c.save(*OLD, ("user", "book the dentist"), ("assistant", "done"))
    from gateway import session_retry_admission as binding
    store = c.runner.session_store._persistence_for_session_id(c.sid)
    rows = store.messages.read_active_rows(c.sid)
    from persistence.authority.admissions import ActiveReplace
    source = object()
    rewrite = binding.RetryRewrite(store=store, rewrite=ActiveReplace(c.sid, (), (), rows), source=source,
                                   on_commit=lambda: None)
    token = binding.bind(rewrite)
    try:
        event = type("Event", (), {"source": source})()
        assert binding.take(event, store) is rewrite
    finally:
        binding.unbind(token)
    rows.clear()
    assert rows._held is not None
    rewrite.release()
    assert rows._held is None and rewrite.rewrite is None


@pytest.mark.asyncio
@BOTH_ROUTES
@pytest.mark.parametrize("in_place", [True, False], ids=["in-place", "new-session"])
async def test_compression_after_the_last_check_is_refused_by_the_write(chat, owned, in_place, monkeypatch):
    """Every check before the write has passed; compression commits just before the write starts."""
    c = await chat(owned=owned)
    c.grow()
    c.save(*OLD, ("user", "book the dentist"), ("assistant", "done"))
    store = c.runner.session_store._persistence_for_session_id(c.sid)
    target, name = (store.admissions, "admit") if owned else (store.messages, "replace_transcript")
    real, after = getattr(target, name), []

    def late(*args, **kwargs):
        if not after:
            before = _everything(c)
            with ThreadPoolExecutor(1) as pool:  # this can be the loop's own thread
                pool.submit(lambda: asyncio.run(c.compress(in_place=in_place))).result(60)
            after.append(_everything(c))
            assert after[0] != before, "the compression must have saved something"
        return real(*args, **kwargs)

    monkeypatch.setattr(type(target), name, lambda _self, *args, **kwargs: late(*args, **kwargs))
    reply = await c.say("/retry")
    assert len(after) == 1, "the compression never ran"
    assert c.calls == [] and reply in ([CHANGED], ["Retry failed; transcript was not changed."])
    assert _everything(c) == after[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("cleaned", [True, False], ids=["cleaned-meanwhile", "unchanged"])
async def test_a_retry_cancelled_during_its_write_still_checks_and_frees_the_copy(chat, cleaned, monkeypatch):
    """The real handler and admission write: the caller is cancelled while the write is still to run."""
    c = await chat()
    c.save(*OLD, ("user", "book the dentist"), ("assistant", "done"))
    made, real_init = [], ActiveRows.__init__

    def keep(self, *args):
        real_init(self, *args)
        made.append(self)

    monkeypatch.setattr(ActiveRows, "__init__", keep)
    authority = active_authority(c.runner)
    real_write, started, go, ended = authority._admit_native_write, threading.Event(), threading.Event(), []

    def write(**kwargs):
        started.set()
        assert go.wait(20)
        try:
            return real_write(**kwargs)
        except BaseException as exc:
            ended.append(type(exc).__name__)
            raise
        finally:
            ended.append("done")

    monkeypatch.setattr(authority, "_admit_native_write", write)
    retry = asyncio.create_task(c.runner._handle_retry_command(
        MessageEvent(text="/retry", source=c.source, message_id="m-1")))
    try:
        assert await asyncio.to_thread(started.wait, 20)
        retry.cancel()
        with pytest.raises(asyncio.CancelledError):
            await retry
        assert len(made) == 1 and made[0]._held is not None, "the write still needs its copy"
        if cleaned:
            c.clean_rows([c.ids_of([text])[text] for _role, text in OLD])
        before = _everything(c)
    finally:
        go.set()
    await async_wait_until(lambda: "done" in ended, timeout=20, what="the admission write")
    assert made[0]._held is None
    if cleaned:
        assert ended == ["ActiveRowsChanged", "done"]
        assert _everything(c) == before and c.calls == []
    else:
        assert ended == ["done"]
        await async_wait_until(lambda: c.calls == ["book the dentist"], timeout=20, what="the resent turn")


def test_the_copy_compares_exactly_and_cannot_be_saved_or_printed():
    rows = ActiveRows("db", "s", ("id", "content"), [(1, "secret"), (2, None)])
    same = [(1, "secret"), (2, None)]
    assert rows.matches("db", "s", ("id", "content"), iter(same))
    for origin, session, columns, now in (
            ("other", "s", ("id", "content"), same), ("db", "t", ("id", "content"), same),
            ("db", "s", ("id", "text"), same), ("db", "s", ("id", "content"), same[:1]),
            ("db", "s", ("id", "content"), [*same, (3, "x")]), ("db", "s", ("id", "content"), same[::-1]),
            ("db", "s", ("id", "content"), [(1.0, "secret"), (2, None)]),
            ("db", "s", ("id", "content"), [(1, "secret"), (2, "")])):
        assert not rows.matches(origin, session, columns, now)
    assert "secret" not in repr(rows) and "secret" not in str(rows)
    for save in (pickle.dumps, copy.copy, copy.deepcopy):
        with pytest.raises(TypeError):
            save(rows)
    from persistence.authority.admissions import ActiveReplace, CarrierRewind
    assert "expected_rows" not in repr(ActiveReplace("s", (), (), rows)) + repr(CarrierRewind("s", 1, (), "", rows))
    rows.clear()
    assert not rows.matches("db", "s", ("id", "content"), iter(same))
    empty = ActiveRows("db", "s", (), [])
    empty.clear()
    assert not empty.matches("db", "s", (), [])


def test_the_planned_rewrites_never_print_the_chats_text():
    from persistence.authority.admissions import ActiveReplace, CarrierRewind
    replace = ActiveReplace("s", ({"role": "user", "content": "zebrafish"},), (1,))
    rewind = CarrierRewind("s", 1, (1,), "zebrafish")
    assert replace.messages and rewind.expected_target_content == "zebrafish"
    for planned in (replace, rewind):
        for printed in (repr(planned), str(planned), f"{planned}", "%s" % (planned,)):
            assert "zebrafish" not in printed and type(planned).__name__ in printed


def test_every_language_has_the_changed_reply():
    assert t("gateway.retry.changed", lang="en") == CHANGED
    for lang in SUPPORTED_LANGUAGES:
        reply = t("gateway.retry.changed", lang=lang)
        assert reply != "gateway.retry.changed" and (lang == "en" or reply != CHANGED), lang
