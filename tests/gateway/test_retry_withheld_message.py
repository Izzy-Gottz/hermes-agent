"""Memoe's Slack cleanup replaces a saved message's words with a marker. ``/retry`` must not run that
marker as if the person had written it: no model call, no change to the history, one plain reply.

The command arrives as a chat message and goes through the real adapter base, GatewayRunner, session
authority and SQLite store. Only the model turn and the outgoing send are fakes.
"""
import asyncio
import sqlite3

import pytest

from agent.i18n import SUPPORTED_LANGUAGES, t
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from persistence.authority.coordination import OBLIGATION_WITHHELD_SLACK_TEXT as MARKER
from tests.gateway.test_native_redelivery_after_restart import _settled

NOT_KEPT = ("I don't keep the original text of Slack messages, so I can't try that one again. "
            "Please send it again, including any attachments.")

PART_NOT_KEPT = ("I don't keep the original text of Slack messages, and part of that one is gone, so I can't try "
                 "it again. Please send the whole message again, including any attachments.")


class _Chat:
    def __init__(self, tmp_path, monkeypatch, platform, owned):
        self.home, self.monkeypatch, self.platform, self.owned = tmp_path, monkeypatch, platform, owned
        self.sent, self.calls, self.hold = [], [], None

    async def open(self):
        from gateway.platforms.base import SendResult
        from gateway.run import GatewayRunner
        from gateway.session_authority import initialize_session_authority
        from gateway.session_ingress_context import register_transport_home
        from tests.gateway.test_command_bypass_active_session import _StubAdapter

        self.monkeypatch.setenv("HERMES_HOME", str(self.home))
        self.monkeypatch.setenv(f"{self.platform.name}_ALLOWED_USERS", "42")
        self.monkeypatch.setattr("gateway.run._hermes_home", self.home)
        self.runner = runner = GatewayRunner(GatewayConfig(multiplex_profiles=False, sessions_dir=self.home / "sessions"))
        self.adapter = adapter = _StubAdapter(
            PlatformConfig(enabled=True, token="fixture", typing_indicator=False), self.platform)

        async def send(chat_id, content, **kwargs):
            self.sent.append(content)
            return SendResult(success=True, message_id=str(len(self.sent)))

        async def run_agent(**kwargs):
            self.calls.append(kwargs.get("message"))
            if self.hold is not None:
                await self.hold.wait()
            return {"final_response": "the new answer", "messages": [], "tools": [], "history_offset": 0,
                    "last_prompt_tokens": 0}

        self.monkeypatch.setattr(adapter, "send", send)
        runner._run_agent = run_agent
        adapter.gateway_runner = runner
        runner.adapters = {self.platform: adapter}
        register_transport_home(runner, None, self.home)
        if self.owned:
            await initialize_session_authority(runner, profile_id=str(self.home), instance_id="retry-test")
        runner._wire_adapter_handlers(adapter)
        self.source = adapter.build_source(chat_id="42", chat_type="dm", user_id="42")
        self.sid = (await runner.async_session_store.get_or_create_session(self.source)).session_id
        return self

    def save(self, *rows):
        for role, content in rows:
            self.runner.session_store.append_to_transcript(self.sid, {"role": role, "content": content})

    def _db(self):
        db = sqlite3.connect(next(self.home.glob("**/state.db")))
        db.row_factory = sqlite3.Row
        return db

    def clean(self, with_space=""):
        """The statement Memoe's cleanup handler runs on a session's messages."""
        db = self._db()
        with db:
            db.execute("UPDATE messages SET content=?, reasoning=NULL, reasoning_content=NULL,"
                       " reasoning_details=NULL, api_content=NULL WHERE session_id=?"
                       " AND role IN ('user','assistant') AND content IS NOT NULL", (MARKER + with_space, self.sid))
        db.close()

    def ids_of(self, contents):
        db = self._db()
        try:
            return {r["content"]: r["id"] for r in db.execute("SELECT id, content FROM messages ORDER BY id")
                    if r["content"] in contents}
        finally:
            db.close()

    def clean_rows(self, ids):
        db = self._db()
        with db:
            for row_id in ids:
                db.execute("UPDATE messages SET content=? WHERE id=?", (MARKER, row_id))
        db.close()

    def grow(self):
        """More turns before the last one, so a second compression has something to summarise."""
        store = self.runner.session_store._persistence_for_session_id(self.sid)
        from persistence.conversation.messages import ConversationRequest, NewMessage, ReplaceMode
        held = [m.as_openai_message() for m in store.messages.read_conversation(
            self.sid, ConversationRequest(repair_alternation=True))]
        more = [{"role": role, "content": content} for role, content in LONG]
        store.messages.replace_transcript(self.sid, [NewMessage.from_live(m) for m in [*held[:-2], *more, *held[-2:]]],
                                          ReplaceMode.ARCHIVE_DROPPED)

    def last_user(self):
        return [m for m in self.runner.session_store.load_transcript(self.sid) if m["role"] == "user"][-1]["content"]

    def forget_ids(self):
        """Rows saved before ids existed, which the store's backfill has not reached."""
        db = self._db()
        with db:
            assert db.execute("UPDATE messages SET message_uid=NULL").rowcount
        db.close()

    def compact(self):
        """What in-place compaction commits: a summary, then the recent messages as they were read (joined)."""
        from persistence.conversation.messages import ConversationRequest, NewMessage
        store = self.runner.session_store._persistence_for_session_id(self.sid)
        held = [m.as_openai_message() for m in store.messages.read_conversation(
            self.sid, ConversationRequest(repair_alternation=True))]
        tail = held[-2:]
        assert tail[0]["role"] == "user"
        store.messages.compact(self.sid, [NewMessage(role="user", content="[CONTEXT COMPACTION] earlier"),
                                          NewMessage(role="assistant", content="noted"),
                                          *(NewMessage.from_live(m) for m in tail)], carried_tail_count=2)

    async def compress(self, *, in_place):
        """Real compression by a real agent on this chat's store; only the summary request is fake."""
        from unittest.mock import MagicMock
        from agent.conversation_compression import compress_context
        from persistence.conversation.messages import ConversationRequest
        from run_agent import AIAgent

        store, asked = self.runner.session_store._persistence_for_session_id(self.sid), []

        def call_llm(*_args, **_kwargs):
            asked.append(1)
            reply = MagicMock(model="fake")
            reply.choices = [MagicMock(finish_reason="stop")]
            reply.choices[0].message.content, reply.choices[0].message.tool_calls = "## Goal\nsummary only", None
            return reply

        self.monkeypatch.setattr("agent.context_compressor.call_llm", call_llm)
        agent = AIAgent(persistence=store, api_key="k", base_url="https://openrouter.ai/api/v1", model="test/model",
                        quiet_mode=True, session_id=self.sid, skip_context_files=True, skip_memory=True)
        agent.compression_in_place = in_place
        held = [m.as_openai_message() for m in store.messages.read_conversation(
            self.sid, ConversationRequest(repair_alternation=True))]
        out, _ = compress_context(agent, held, approx_tokens=200_000, system_message="sys", force=True)
        assert asked and len(out) < len(held), "compression must really have run"
        assert (agent.session_id == self.sid) is in_place
        if not in_place:  # as the gateway does after a turn that moved the chat
            entry = await self.runner.async_session_store.get_or_create_session(self.source)
            entry.session_id = self.sid = agent.session_id
            self.runner.session_store._save()

    def rows(self):
        db = self._db()
        try:
            return [tuple(r) for r in db.execute("SELECT * FROM messages ORDER BY id")]
        finally:
            db.close()

    async def say(self, text, *, want=None, message_id="m-1"):
        before = len(self.sent)
        await self.adapter.handle_message(MessageEvent(text=text, source=self.source, message_id=message_id))
        await _settled(self.adapter, self.sent, self.calls, want=want or (lambda: len(self.replies(before)) > 0))
        return self.replies(before)

    def replies(self, start=0):
        return [text for text in self.sent[start:] if "home channel" not in text]


@pytest.fixture
def chat(tmp_path, monkeypatch):
    opened = []

    async def open_chat(platform=Platform.SLACK, owned=True):
        opened.append(await _Chat(tmp_path, monkeypatch, platform, owned).open())
        return opened[-1]

    yield open_chat
    for c in opened:
        c.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize("owned", [True, False], ids=["authority", "no-authority"])
@pytest.mark.parametrize("space", ["", " ", "\n"], ids=["exact", "space", "newline"])
async def test_a_cleaned_slack_message_is_not_run_again(chat, owned, space):
    c = await chat(owned=owned)
    c.save(("user", "book the dentist"), ("assistant", "done"))
    c.clean(space)
    before = c.rows()
    assert len(before) == 2

    assert await c.say("/retry") == [NOT_KEPT]
    assert c.calls == []
    assert c.rows() == before


JOINED = {
    "marker-real": ([MARKER, "the rest"], PART_NOT_KEPT),
    "real-marker": (["the start", MARKER], PART_NOT_KEPT),
    "two-markers": ([MARKER, MARKER], NOT_KEPT),
    "three-with-one-marker": (["the start", MARKER + "\n", "the end"], PART_NOT_KEPT),
    "three-markers": ([MARKER, MARKER, MARKER], NOT_KEPT),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("owned", [True, False], ids=["authority", "no-authority"])
@pytest.mark.parametrize("parts,reply", JOINED.values(), ids=JOINED)
@pytest.mark.parametrize("ids", ["ids", "no-ids"])
async def test_a_turn_read_from_joined_rows_is_not_run_when_any_row_is_the_marker(chat, owned, parts, reply, ids):
    """A message whose turn got no reply is read joined to the next one. The rows the join recorded
    decide; rows an older store has not given ids to yet fall back to refusing."""
    c = await chat(owned=owned)
    c.save(("user", "one"), ("assistant", "1"), *(("user", part) for part in parts), ("assistant", "2"))
    if ids == "no-ids":
        c.forget_ids()
    before = c.rows()
    assert await c.say("/retry") == [reply]
    assert c.calls == [] and c.rows() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("owned", [True, False], ids=["authority", "no-authority"])
@pytest.mark.parametrize("platform,parts", [
    (Platform.SLACK, ["the start", "the end"]),
    (Platform.SLACK, [f"why did you say {MARKER}?", "answer me"]),
    (Platform.SLACK, [f"{MARKER} is what I got", "why?"]),
    (Platform.SLACK, [f"{MARKER}\n\n{MARKER}"]),
    (Platform.SLACK, [f"{MARKER}\n\nwhat does that mean?"]),
    (Platform.TELEGRAM, [MARKER, "the rest"]),
], ids=["normal", "quotes", "starts-with", "one-pasted-message", "one-pasted-question", "telegram"])
async def test_other_joined_or_pasted_messages_still_run_whole(chat, owned, platform, parts):
    c = await chat(platform, owned)
    c.save(("user", "one"), ("assistant", "1"), *(("user", part) for part in parts), ("assistant", "2"))
    assert await c.say("/retry") == ["the new answer"]
    assert c.calls == ["\n\n".join(parts)]


@pytest.mark.asyncio
@pytest.mark.parametrize("owned", [True, False], ids=["authority", "no-authority"])
async def test_an_ordinary_joined_turn_of_a_chat_without_ids_still_runs(chat, owned):
    c = await chat(owned=owned)
    c.save(("user", "one"), ("assistant", "1"), ("user", "the start"), ("user", "the end"), ("assistant", "2"))
    c.forget_ids()
    assert await c.say("/retry") == ["the new answer"]
    assert c.calls == ["the start\n\nthe end"]


@pytest.mark.asyncio
@pytest.mark.parametrize("owned", [True, False], ids=["authority", "no-authority"])
@pytest.mark.parametrize("parts,replies", [([MARKER, "the rest"], [PART_NOT_KEPT]),
                                           ([f"{MARKER}\n\npasted"], ["the new answer"])], ids=["joined", "pasted"])
@pytest.mark.parametrize("moved", ["restart", "branch", "compaction"])
async def test_the_rows_behind_a_turn_are_still_known_after(chat, owned, moved, parts, replies):
    """The pasted message is the control: only the recorded ids tell it from a joined one. /branch saves a
    joined turn as one new row without them, so there the two look the same and both are refused."""
    if moved == "branch":
        replies = [PART_NOT_KEPT]
    c = await chat(owned=owned)
    c.save(("user", "one"), ("assistant", "1"), *(("user", part) for part in parts), ("assistant", "2"))
    if moved == "restart":
        c.runner.session_store.close_all_db_handles()
        c = await chat(owned=owned)
    elif moved == "branch":
        old = c.sid
        assert len(await c.say("/branch other")) == 1
        c.sid = (await c.runner.async_session_store.get_or_create_session(c.source)).session_id
        assert c.sid != old
    else:
        c.compact()
    before = c.rows()
    assert await c.say("/retry", message_id="m-2") == replies
    if replies == [PART_NOT_KEPT]:
        assert c.calls == [] and c.rows() == before
    else:
        assert c.calls == parts


@pytest.mark.asyncio
@pytest.mark.parametrize("owned", [True, False], ids=["authority", "no-authority"])
@pytest.mark.parametrize("in_place", [True, False], ids=["in-place", "new-session"])
@pytest.mark.parametrize("times", [1, 2])
@pytest.mark.parametrize("parts,cleaned,reply", [
    (["the start", "the end"], ["the start"], PART_NOT_KEPT),
    (["the start", "the end"], ["the start", "the end"], NOT_KEPT),
    (["one message"], ["one message"], NOT_KEPT),
    (["the start", "the end"], [], "the new answer"),
], ids=["one-of-two", "both", "single", "none"])
async def test_an_original_row_cleaned_after_compression_counts(chat, owned, in_place, times, parts, cleaned, reply):
    """Compression copies the words (joined) into a new row. A cleanup that has reached only the rows it was
    copied from must still stop the words the copy has."""
    c = await chat(owned=owned)
    c.save(*LONG, *(("user", part) for part in parts), ("assistant", "2"))
    first = c.ids_of(parts)
    assert len(first) == len(parts)
    for n in range(times):
        if n:
            c.grow()
        await c.compress(in_place=in_place)
    c.clean_rows([first[part] for part in cleaned])
    assert c.last_user() == "\n\n".join(parts), "the copy still has the words"
    before = c.rows()
    assert await c.say("/retry") == [reply]
    if cleaned:
        assert c.calls == [] and c.rows() == before
    else:
        assert c.calls == ["\n\n".join(parts)]


@pytest.mark.asyncio
@pytest.mark.parametrize("owned", [True, False], ids=["authority", "no-authority"])
@pytest.mark.parametrize("broken", ["rows", "session"])
@pytest.mark.parametrize("parts,reply", [
    ([MARKER], NOT_KEPT), ([MARKER, "the rest"], PART_NOT_KEPT), (["the start", "the end"], "the new answer"),
    ([f"why {MARKER}?"], "the new answer"),
], ids=["marker", "joined-marker", "joined", "quoted"])
async def test_when_the_saved_rows_cannot_be_read_the_text_decides(chat, caplog, owned, broken, parts, reply):
    import logging
    c = await chat(owned=owned)
    c.save(("user", "earlier"), ("assistant", "1"), *(("user", part) for part in parts))
    store_type = type(c.runner.session_store)
    real, asked = store_type.withheld_turn, []

    def unreadable(self, *args):
        store = self._persistence_for_session_id(c.sid)
        target, name = (store.messages, "read_transcript") if broken == "rows" else (store.sessions, "get")

        def fail(*_args, **_kwargs):
            asked.append(name)
            raise RuntimeError("PRIVATE-WORDS")

        with c.monkeypatch.context() as patch:
            patch.setattr(type(target), name, fail)
            return real(self, *args)

    c.monkeypatch.setattr(store_type, "withheld_turn", unreadable)
    with caplog.at_level(logging.DEBUG):
        assert await c.say("/retry") == [reply]
    assert asked, "the read must really have failed"
    assert c.calls == ([] if MARKER in parts else ["\n\n".join(parts)])
    assert "PRIVATE-WORDS" not in caplog.text


@pytest.mark.asyncio
async def test_other_channels_never_read_the_saved_rows_for_this(chat, monkeypatch):
    c = await chat(platform=Platform.TELEGRAM)
    asked = []
    monkeypatch.setattr(type(c.runner.session_store), "withheld_turn", lambda *a: asked.append(a))
    c.save(("user", MARKER), ("assistant", "1"))
    assert await c.say("/retry") == ["the new answer"]
    assert asked == []


@pytest.mark.parametrize("copied", [False, True])
def test_a_moved_joined_turn_without_its_original_rows_is_judged_by_its_text(copied):
    """Compression to a new session carries only the joined row; the rule does not depend on a parent."""
    from types import SimpleNamespace
    from persistence.authority.coordination import withheld_slack_turn

    def judge(text, saved=None):
        row = SimpleNamespace(role="user", message_uid="a", absorbed_message_uids='["b"]', content=saved or text)
        return withheld_slack_turn([row], {"message_uid": "a", "_absorbed_message_uids": ["b"]}, text, copied=copied)

    assert judge(f"{MARKER}\n\nthe rest") == judge(f"the start\n\n{MARKER}") == "part"
    assert judge(f"{MARKER}\n\n{MARKER}") == judge(MARKER) == "all"
    assert judge("the start\n\nthe end") is judge(f"it said {MARKER}\n\nwhy?") is None


@pytest.mark.parametrize("absorbed", [["b"], None], ids=["ids-in-the-message", "ids-in-the-row-only"])
def test_a_joined_row_never_shows_that_a_message_was_kept(absorbed):
    """The joined row has the first message's id. If that message's own row is gone, its id is unproven."""
    from types import SimpleNamespace
    from persistence.authority.coordination import withheld_slack_turn

    def row(uid, content, joined=None):
        return SimpleNamespace(role="user", message_uid=uid, absorbed_message_uids=joined, content=content)

    text = f"{MARKER}\n\nthe rest"
    message = {"message_uid": "a", "_absorbed_message_uids": absorbed}
    assert withheld_slack_turn([row("a", text, '["b"]'), row("b", "the rest")], message, text) == "part"


@pytest.mark.asyncio
@pytest.mark.parametrize("owned", [True, False], ids=["authority", "no-authority"])
async def test_after_compression_the_joined_row_does_not_stand_in_for_a_missing_original(chat, owned):
    c = await chat(owned=owned)
    c.save(*LONG, ("user", MARKER), ("user", "the rest"), ("assistant", "2"))
    await c.compress(in_place=True)
    db = c._db()
    with db:
        assert db.execute("DELETE FROM messages WHERE content=?", (MARKER,)).rowcount == 1
    db.close()
    assert c.ids_of(["the rest"]) and c.last_user() == f"{MARKER}\n\nthe rest"
    before = c.rows()
    assert await c.say("/retry") == [PART_NOT_KEPT]
    assert c.calls == [] and c.rows() == before


LONG = [(role, f"{role} {i} " + "filler " * 900) for i in range(9) for role in ("user", "assistant")]


@pytest.mark.asyncio
@pytest.mark.parametrize("owned", [True, False], ids=["authority", "no-authority"])
@pytest.mark.parametrize("in_place", [True, False], ids=["in-place", "new-session"])
@pytest.mark.parametrize("parts,reply", [
    ([MARKER, "the rest"], PART_NOT_KEPT), ([MARKER, MARKER], NOT_KEPT), (["the start", "the end"], "the new answer"),
    (["one message"], "the new answer"),
], ids=["part", "all", "joined", "plain"])
async def test_after_real_compression(chat, owned, in_place, parts, reply):
    c = await chat(owned=owned)
    c.save(*LONG, *(("user", part) for part in parts), ("assistant", "2"))
    await c.compress(in_place=in_place)
    before = c.rows()
    assert await c.say("/retry") == [reply]
    if reply == "the new answer":
        assert c.calls == ["\n\n".join(parts)]
    else:
        assert c.calls == [] and c.rows() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("owned", [True, False], ids=["authority", "no-authority"])
@pytest.mark.parametrize("parts", [["hello"], ["the start", "the end"], [f"why {MARKER}?"]],
                         ids=["plain", "joined", "quotes"])
async def test_a_reset_chat_has_a_parent_and_still_retries(chat, owned, parts):
    c = await chat(owned=owned)
    c.save(("user", "old"), ("assistant", "old reply"))
    old = c.sid
    entry = c.runner.session_store.reset_session(c.runner._session_key_for_source(c.source))
    assert entry.session_id != old
    c.sid = entry.session_id
    db = c._db()
    assert db.execute("SELECT parent_session_id FROM sessions WHERE id=?", (c.sid,)).fetchone()[0] == old
    db.close()
    c.save(*(("user", part) for part in parts), ("assistant", "2"))
    assert await c.say("/retry") == ["the new answer"]
    assert c.calls == ["\n\n".join(parts)]


@pytest.mark.asyncio
async def test_an_ordinary_joined_turn_of_a_branch_still_runs(chat):
    c = await chat()
    c.save(("user", "one"), ("assistant", "1"), ("user", "the start"), ("user", f"it said {MARKER}"), ("assistant", "2"))
    await c.say("/branch other")
    assert await c.say("/retry", message_id="m-2") == ["the new answer"]
    assert c.calls == [f"the start\n\nit said {MARKER}"]


@pytest.mark.asyncio
async def test_a_message_that_had_an_attachment_is_cleaned_to_the_same_marker(chat):
    c = await chat()
    c.save(("user", [{"type": "text", "text": "what is this?"},
                     {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]), ("assistant", "a cat"))
    c.clean()
    before = c.rows()
    assert await c.say("/retry") == [NOT_KEPT]
    assert c.calls == [] and c.rows() == before


@pytest.mark.asyncio
async def test_a_marker_beside_an_attachment_is_still_refused_as_media(chat):
    """The cleanup never writes this; the existing refusal answers it, before any change."""
    c = await chat()
    c.save(("user", [{"type": "text", "text": MARKER},
                     {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]), ("assistant", "a cat"))
    before = c.rows()
    replies = await c.say("/retry")
    assert len(replies) == 1 and replies[0].startswith("Cannot retry that message safely") and MARKER not in replies[0]
    assert c.calls == [] and c.rows() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("owned", [True, False], ids=["authority", "no-authority"])
@pytest.mark.parametrize("platform,text", [
    (Platform.SLACK, "book the dentist"),
    (Platform.SLACK, f"why did you say {MARKER}"),
    (Platform.SLACK, f"{MARKER} what is this?"),
    (Platform.TELEGRAM, MARKER),
], ids=["kept", "quotes", "starts-with", "telegram"])
async def test_every_other_retry_runs_once_and_is_answered_once(chat, platform, text, owned):
    c = await chat(platform, owned)
    c.save(("user", text), ("assistant", "the old answer"))
    assert await c.say("/retry", want=lambda: "the new answer" in c.sent) == ["the new answer"]
    assert c.calls == [text]


@pytest.mark.asyncio
async def test_a_failed_turn_whose_words_are_still_saved_is_retried(chat):
    """An earlier message was cleaned; the last one, which got no answer, was not."""
    c = await chat()
    c.save(("user", "first"), ("assistant", "one"))
    c.clean()
    c.save(("user", "the one that failed"))
    assert await c.say("/retry", want=lambda: "the new answer" in c.sent) == ["the new answer"]
    assert c.calls == ["the one that failed"]


@pytest.mark.asyncio
async def test_retry_while_busy_never_runs_the_marker(chat):
    c = await chat()
    c.save(("user", "book the dentist"), ("assistant", "done"))
    c.clean()
    c.hold = asyncio.Event()
    await c.adapter.handle_message(MessageEvent(text="a new ask", source=c.source, message_id="m-0"))
    for _ in range(100):
        if c.calls:
            break
        await asyncio.sleep(0.02)  # health: allow HX013 -- polls the fake turn until it has started
    assert c.calls == ["a new ask"]
    await c.adapter.handle_message(MessageEvent(text="/retry", source=c.source, message_id="m-2"))
    for _ in range(100):
        if c.replies():
            break
        await asyncio.sleep(0.02)  # health: allow HX013 -- polls for the mid-turn refusal
    refused = c.replies()
    assert len(refused) == 1 and "/retry" in refused[0] and "the new answer" not in refused[0], refused
    c.hold.set()
    await _settled(c.adapter, c.sent, c.calls, want=lambda: "the new answer" in c.sent)
    assert c.calls == ["a new ask"]
    assert not any(MARKER in text for text in c.sent)


@pytest.mark.asyncio
@pytest.mark.parametrize("owned", [True, False], ids=["authority", "no-authority"])
async def test_a_cleanup_between_the_two_reads_of_a_summary_row_runs_nothing(chat, owned):
    """A row that is a compaction summary plus the live ask is read twice. Cleaned in between, it is
    the marker alone by the second read: no summary row any more, so both routes refuse before any change."""
    from tests.gateway.test_retry_replacement import _composite_carrier

    c = await chat(owned=owned)
    c.save(("user", _composite_carrier("book the dentist")["content"]), ("assistant", "done"))
    cleaned, first_check = [], c.runner._retry_readmission_reply

    def clean_after_first_read(source, text):
        assert text == "book the dentist"
        c.clean()
        cleaned.append(c.rows())
        return first_check(source, text)

    c.runner._retry_readmission_reply = clean_after_first_read
    replies = await c.say("/retry")
    assert len(cleaned) == 1 and len(replies) == 1
    assert replies == [t("gateway.retry.failed_unchanged", lang="en")] and c.calls == []
    assert c.rows() == cleaned[0]


def test_every_language_has_the_reply_and_none_shows_the_marker():
    for key, english in (("not_kept", NOT_KEPT), ("part_not_kept", PART_NOT_KEPT)):
        for lang in SUPPORTED_LANGUAGES:
            reply = t(f"gateway.retry.{key}", lang=lang)
            assert "Slack" in reply and MARKER not in reply and reply != f"gateway.retry.{key}", (key, lang)
            assert lang == "en" or reply != english, (key, lang)
        assert t(f"gateway.retry.{key}", lang="en") == english
