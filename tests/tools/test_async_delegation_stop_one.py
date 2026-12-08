"""Stopping ONE background delegation: its siblings keep running, and only a unit that really
came back cut short is recorded as ``interrupted``."""

import threading
import time

import pytest

from agent.subagents import background as ad
from terminal_backends.process_registry import process_registry
from tools.process_registry_notifications import format_process_notification


@pytest.fixture(autouse=True)
def _clean(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    ad._reset_for_tests()
    while not process_registry.completion_queue.empty():
        process_registry.completion_queue.get_nowait()
    yield
    ad._reset_for_tests()


def _until(check, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.02)
    return False


class _Job:
    """A batch unit that runs until told to stop, then returns ``cut`` (or finishes with ``done``)."""

    def __init__(self, name, *, cut=None, done=None, deaf=False):
        self.id = f"deleg_{name}"
        self.stop, self.finish, self.signals = threading.Event(), threading.Event(), 0
        self._cut = cut or [{"task_index": 0, "status": "interrupted", "summary": "half a draft"}]
        self._done = done or [{"task_index": 0, "status": "completed", "summary": "done"}]
        self._deaf = deaf

    def _interrupt(self):
        self.signals += 1
        self.stop.set()

    def _run(self):
        while not self.finish.is_set():
            if self.stop.is_set() and not self._deaf:
                return {"results": self._cut}
            time.sleep(0.01)
        return {"results": self._done}

    def start(self):
        out = ad.dispatch_async_delegation_batch(
            goals=["write it"], context=None, toolsets=None, role="leaf", model=None, session_key="moe",
            parent_session_id="one-conversation", runner=self._run, interrupt_fn=self._interrupt,
            delegation_id=self.id, max_async_children=4)
        assert out["status"] == "dispatched"
        return self

    def state(self):
        return ad.get_durable_delegation(self.id)["state"]


def test_only_the_named_job_is_stopped():
    a, b = _Job("a").start(), _Job("b").start()
    try:
        assert ad.interrupt_delegation(a.id) == "stopping"
        assert _until(lambda: a.state() == "interrupted")
        assert (b.signals, b.state()) == (0, "running")
    finally:
        b.finish.set()
    assert _until(lambda: b.state() == "completed")


def test_asked_is_not_stopped_while_it_still_runs():
    job = _Job("deaf", deaf=True).start()
    try:
        assert ad.interrupt_delegation(job.id) == "stopping"
        time.sleep(0.15)
        assert job.state() == "running"
    finally:
        job.finish.set()
    # It ignored the stop and finished its work: its own result, never "stopped".
    assert _until(lambda: job.state() == "completed")


def test_a_worker_left_behind_is_not_called_stopped():
    cut = [{"task_index": 0, "status": "interrupted"}, {"task_index": 1, "status": "timeout"}]
    job = _Job("left", cut=cut).start()
    assert ad.interrupt_delegation(job.id) == "stopping"
    assert _until(lambda: job.state() not in ("running", "finalizing"))
    assert job.state() != "interrupted"


def test_partly_finished_batch_that_was_cut_short_is_interrupted():
    cut = [{"task_index": 0, "status": "completed", "summary": "one"}, {"task_index": 1, "status": "interrupted"}]
    job = _Job("partly", cut=cut).start()
    assert ad.interrupt_delegation(job.id) == "stopping"
    assert _until(lambda: job.state() == "interrupted")


def test_a_failed_signal_is_reported_and_leaves_no_mark():
    job = _Job("broken")

    def _raise():
        raise RuntimeError("no")

    job._interrupt = _raise
    job.start()
    try:
        assert ad.interrupt_delegation(job.id) == "failed"
        assert not ad._records[job.id]["_stop_requested"]
    finally:
        job.finish.set()


def test_unknown_and_finished_jobs_are_not_running():
    assert ad.interrupt_delegation("deleg_nobody") == "not_running"
    job = _Job("over").start()
    job.finish.set()
    assert _until(lambda: job.state() == "completed")
    assert _until(lambda: ad._records[job.id]["status"] == "completed")
    assert ad.interrupt_delegation(job.id) == "not_running"


def test_the_model_is_told_it_was_stopped_on_purpose():
    job = _Job("told").start()
    ad.interrupt_delegation(job.id)
    assert _until(lambda: not process_registry.completion_queue.empty())
    evt = process_registry.completion_queue.get_nowait()
    assert evt["status"] == "interrupted"
    assert "stopped this task on purpose" in format_process_notification(evt)


def test_an_interrupt_nobody_asked_for_by_name_keeps_its_old_status():
    job = _Job("session").start()
    ad.interrupt_for_session(parent_session_id="one-conversation")
    assert _until(lambda: not process_registry.completion_queue.empty())
    evt = process_registry.completion_queue.get_nowait()
    assert evt["status"] == "error"
    assert "stopped_on_request" not in evt


def _event(delegation_id):
    """This job's own completion: an earlier test's job may still be pushing its event into the shared queue."""
    found = []

    def look():
        while not process_registry.completion_queue.empty():
            evt = process_registry.completion_queue.get_nowait()
            if evt.get("delegation_id") == delegation_id:
                found.append(evt)
        return bool(found)
    assert _until(look)
    return found[0]


def _ended(job):
    return _event(job.id)


def test_interrupt_all_keeps_its_old_status_too():
    job = _Job("all").start()
    assert ad.interrupt_all() == 1
    evt = _ended(job)
    assert evt["status"] == job.state() == "error"
    assert "stopped_on_request" not in evt


def test_a_job_the_stall_monitor_gave_up_on_is_stalled_not_stopped():
    job = _Job("stalled", deaf=True).start()
    try:
        assert ad.interrupt_delegation(job.id) == "stopping"
        ad._finalize(job.id, lambda rec: ad._stalled_result(job.id, rec), "stalled")
        evt = _ended(job)
        assert evt["status"] == job.state() == "stalled"
        assert "stopped_on_request" not in evt
    finally:
        job.finish.set()


def test_a_child_that_returns_inside_its_own_signal_is_still_stopped():
    job = _Job("quick")

    def _interrupt():
        job.stop.set()
        assert _until(lambda: ad._records[job.id]["status"] not in ad._ACTIVE_STATES)

    job._interrupt = _interrupt
    job.start()
    assert ad.interrupt_delegation(job.id) == "stopping"
    evt = _ended(job)
    assert evt["status"] == job.state() == "interrupted" and evt["stopped_on_request"] is True


def test_a_failed_signal_puts_back_an_earlier_request():
    job = _Job("twice", deaf=True).start()
    try:
        assert ad.interrupt_delegation(job.id) == "stopping"

        def _raise():
            raise RuntimeError("no")
        ad._records[job.id]["interrupt_fn"] = _raise
        assert ad.interrupt_delegation(job.id) == "failed"
        assert ad.stop_requested(job.id) is True
    finally:
        job.finish.set()


def test_a_single_job_that_is_not_a_batch():
    stop = threading.Event()

    def run():
        assert stop.wait(5)
        return {"status": "interrupted", "summary": "half", "exit_reason": "interrupted"}

    out = ad.dispatch_async_delegation(
        goal="one", context=None, toolsets=None, role="leaf", model=None, session_key="moe",
        parent_session_id="p", runner=run, interrupt_fn=stop.set, max_async_children=4)
    did = out["delegation_id"]
    assert ad.interrupt_delegation(did) == "stopping"
    evt = _event(did)
    assert (evt["status"], evt["stopped_on_request"]) == ("interrupted", True)
    assert ad.get_durable_delegation(did)["state"] == "interrupted"
    assert "stopped this task on purpose" in format_process_notification(evt)
