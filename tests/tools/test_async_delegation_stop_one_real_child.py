"""Stopping one background job through the real ``delegate_task``: only the model is scripted. The child build,
batch runner, result entries, store, run records and the resume scheduler are real, so a changed status word or
result shape fails here. A stopped job never restarts by itself; asked for, ``continue`` works."""

import json
import threading
from unittest.mock import patch

import pytest

from tests.tools.test_delegate_auto_resume import _AlwaysLimited, _enable, _scheduler
from tests.tools.test_delegate_continue import _completion, _parent, _ScriptedModel
from tests.tools.test_delegate_continue import _empty_completion_queue  # noqa: F401  (autouse)
from tests.tools.test_delegate_resumable import _db_rows
from tests.waiting import wait_until
from agent.subagents import background as ad


@pytest.fixture(autouse=True)
def _clean():
    ad._reset_for_tests()
    yield
    ad._reset_for_tests()


class _WorksUntilStopped(_ScriptedModel):
    """A child that works until its real interrupt arrives, then ends the way the loop reports it (``ending``)."""

    def __init__(self, ending=None, before_return=None):
        super().__init__()
        self.ending = ending or {"interrupted": True, "final_response": "Operation interrupted.", "completed": False}
        self.before_return, self.started, self.holding = before_return, [], True

    def __call__(self, **kw):
        child, stopped = super().__call__(**kw), threading.Event()
        ok = child.run_conversation.side_effect
        child.interrupt.side_effect = lambda *a, **k: stopped.set()
        child.hard_interrupt.side_effect = lambda *a, **k: stopped.set()
        child._stopped = stopped

        def run_conversation(user_message, conversation_history=None, **rest):
            result = ok(user_message, conversation_history=conversation_history, **rest)
            if not self.holding:
                return result
            self.started.append(child)
            assert stopped.wait(10), "the stop never reached the child"
            if self.before_return:
                self.before_return(child)
            return {**result, **self.ending}
        child.run_conversation.side_effect = run_conversation
        return child


def _start(parent, *goals):
    from agent.subagents.spawn import delegate_task
    out = json.loads(delegate_task(tasks=[{"goal": g} for g in goals], background=True, parent_agent=parent))
    assert out.get("status") == "dispatched", out
    return out


def test_one_real_job_is_stopped_and_only_that_one():
    model, parent = _WorksUntilStopped(), _parent()
    with patch("run_agent.AIAgent", side_effect=model):
        a, b = _start(parent, "draft the letter"), _start(parent, "read the paper")
        wait_until(lambda: len(model.started) == 2, what="both children to start")
        assert ad.interrupt_delegation(a["delegation_id"]) == "stopping"
        evt = _completion(a["delegation_id"])
        # What the loop, ``_build_result_entry`` and the batch runner really produce.
        assert [r["status"] for r in evt["results"]] == ["interrupted"]
        assert (evt["status"], evt["stopped_on_request"]) == ("interrupted", True)
        row = ad.get_durable_delegation(a["delegation_id"])
        assert row["state"] == "interrupted"
        assert sum(child._stopped.is_set() for child in model.started) == 1
        assert ad.get_durable_delegation(b["delegation_id"])["state"] == "running"
        assert ad.interrupt_delegation(b["delegation_id"]) == "stopping"
        _completion(b["delegation_id"])


def test_a_batch_where_one_child_finished_first_is_interrupted_and_keeps_its_result():
    model, parent = _WorksUntilStopped(), _parent()
    inner = model.__class__.__call__
    built = []

    def build(**kw):
        child = inner(model, **kw)
        if not built:
            child.run_conversation.side_effect = lambda *a, **k: {
                "final_response": "the first answer", "completed": True, "api_calls": 1}
        built.append(child)
        return child

    with patch("run_agent.AIAgent", side_effect=build):
        out = _start(parent, "answer the quick question", "write the long report")
        wait_until(lambda: len(model.started) == 1 and ad._records[out["delegation_id"]].get("_finished_children"),
                   what="one child done, one working")
        assert ad.interrupt_delegation(out["delegation_id"]) == "stopping"
        evt = _completion(out["delegation_id"])
    assert sorted(r["status"] for r in evt["results"]) == ["completed", "interrupted"]
    assert evt["status"] == "interrupted"
    assert "the first answer" in json.dumps(evt["results"])


_LIMITED = {"completed": False, "failed": True, "error": "limit", "failure_reason": "rate_limit",
            "failure_resets_at": 1.0}


def _shutdown(child):
    from tools.delegate_tool_resumable import note_gateway_shutdown
    note_gateway_shutdown()


@pytest.mark.parametrize("ending, before", [
    (None, None), (_LIMITED, None), (None, _shutdown)], ids=["interrupted", "provider-limit", "gateway-shutdown"])
def test_a_stopped_job_never_restarts_by_itself_and_continues_when_asked(ending, before):
    from agent.subagents.spawn import delegate_task
    from tools.delegate_tool_auto_resume import tick

    _enable(worktree_isolation=False)
    model, parent, dispatched = _WorksUntilStopped(ending, before), _parent(), []
    with patch("run_agent.AIAgent", side_effect=model):
        out = _start(parent, "draft the letter")
        sid = out["subagent_ids"][0]
        wait_until(lambda: model.started, what="the child to start")
        assert ad.interrupt_delegation(out["delegation_id"]) == "stopping"
        evt = _completion(out["delegation_id"])  # never silent, never "waiting to resume"
        assert "auto_resume" not in json.dumps(evt["results"])
        wait_until(lambda: _db_rows(parent)[sid][0] != "running", what="the run record to close")
        with patch("tools.delegate_tool_auto_resume._due", return_value=True):  # as after a restart
            assert tick(_scheduler(parent, dispatched), capacity=3) == [] and dispatched == []
        assert len(model.turns) == 1

        model.holding = False
        again = json.loads(delegate_task(action="continue", subagent_id=sid, message="carry on after all",
                                         background=True, parent_agent=parent))
        assert again.get("status") == "dispatched", again
        done = _completion(again["delegation_id"])
    assert "done: carry on after all" in json.dumps(done)
    assert "stopped_on_request" not in done


def test_the_same_limit_does_resume_when_nobody_stopped_the_job():
    """The control for the case above: the scheduler, the due check and the records really do resume."""
    from tools.delegate_tool_auto_resume import tick
    from tests.tools.test_delegate_auto_resume import _settled

    _enable(worktree_isolation=False)
    model, parent, dispatched = _AlwaysLimited(), _parent(), []
    with patch("run_agent.AIAgent", side_effect=model):
        out = _start(parent, "draft the letter")
        _settled(out["delegation_id"])
        assert tick(_scheduler(parent, dispatched), capacity=3) == out["subagent_ids"]
        _settled(dispatched[-1])


def test_a_crash_after_the_stop_is_not_resumed_at_the_next_start():
    """The opt-out is on disk as soon as the stop was signalled, before the child has answered it."""
    from tools.delegate_tool_auto_resume import boot_notice

    _enable(worktree_isolation=False)
    release = threading.Event()
    model, parent = _WorksUntilStopped(before_return=lambda child: release.wait(10)), _parent()
    with patch("run_agent.AIAgent", side_effect=model):
        out = _start(parent, "draft the letter")
        sid = out["subagent_ids"][0]
        wait_until(lambda: model.started and sid in _db_rows(parent), what="the child's run record")
        assert boot_notice([sid], {sid: _db_rows(parent)[sid][2]})[1] == [sid]  # unstopped, it would be resumed
        assert ad.interrupt_delegation(out["delegation_id"]) == "stopping"
        state, _pinned, record = _db_rows(parent)[sid]
        assert (state, record["auto_off"]) == ("running", "the person stopped its job")
        assert boot_notice([sid], {sid: record}) == ("", [])
        release.set()
        _completion(out["delegation_id"])


def test_a_child_that_starts_after_the_stop_opts_out_in_its_first_record():
    from tools import delegate_tool_resumable as durable

    _enable(worktree_isolation=False)
    release, real = threading.Event(), durable.record_start
    model, parent = _WorksUntilStopped(before_return=lambda child: release.wait(10)), _parent()

    def stopped_first(run):
        assert ad.interrupt_delegation(run.child._delegation_unit_id) == "stopping"
        return real(run)

    with patch("run_agent.AIAgent", side_effect=model), patch.object(durable, "record_start", stopped_first):
        out = _start(parent, "draft the letter")
        sid = out["subagent_ids"][0]
        wait_until(lambda: model.started, what="the child to start")
        state, _pinned, record = _db_rows(parent)[sid]
        assert (state, record["auto_off"]) == ("running", "the person stopped its job")
        release.set()
        _completion(out["delegation_id"])


def test_a_stop_after_the_resume_was_promised_takes_the_promise_back():
    from tools import delegate_tool_resumable as durable
    from tools.delegate_tool_auto_resume import tick

    _enable(worktree_isolation=False)
    real, dispatched = durable.stamp_entry, []
    model, parent = _AlwaysLimited(), _parent()

    def then_stopped(run, entry):
        real(run, entry)
        assert "auto_resume" in entry
        assert ad.interrupt_delegation(run.child._delegation_unit_id) == "stopping"

    with patch("run_agent.AIAgent", side_effect=model), patch.object(durable, "stamp_entry", then_stopped):
        out = _start(parent, "draft the letter")
        sid = out["subagent_ids"][0]
        evt = _completion(out["delegation_id"])  # delivered, not silent
        assert "auto_resume" not in evt["results"][0]
        wait_until(lambda: _db_rows(parent)[sid][0] != "running", what="the run record to close")
        record = _db_rows(parent)[sid][2]
        assert (record["auto_off"], record["auto_promised"]) == ("the person stopped its job", False)
        assert tick(_scheduler(parent, dispatched), capacity=3) == [] and dispatched == []
    assert len(model.turns) == 1
