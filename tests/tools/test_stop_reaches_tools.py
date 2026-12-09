"""Stop ends what a tool is doing, in this process and in the Claude runtime's separate one."""

import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import context as interrupt
from tools.context import (
    NOT_STARTED_STOPPED, clear_current_thread_interrupt, is_interrupted, is_stopped, set_interrupt,
)

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX process groups and AF_UNIX")
REPO = Path(__file__).resolve().parents[2]

# Writes one line per "click", and has a child in its group doing the same.
CLICKER = textwrap.dedent("""
    import subprocess, sys, time
    out = sys.argv[1]
    sys.stdin.read()
    subprocess.Popen([sys.executable, "-c",
        "import sys,time\\nfor _ in range(300):\\n open(sys.argv[1],'a').write('c\\\\n'); time.sleep(0.05)", out])
    for _ in range(300):
        open(out, "a").write("p\\n")
        time.sleep(0.05)
""")


@pytest.fixture(autouse=True)
def _clean_bit():
    set_interrupt(False)
    yield
    set_interrupt(False)


def _wait_for(check, seconds=10.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.02)
    return False


def _size(path):
    return path.stat().st_size if path.exists() else 0


def _has_stopped(path):
    time.sleep(0.3)
    before = _size(path)
    time.sleep(0.6)
    return _size(path) == before


def test_stop_ends_a_running_browser_script_and_its_children(tmp_path):
    from tools import browser_use_cli as cli
    script, out, got = tmp_path / "clicker.py", tmp_path / "clicks", {}
    script.write_text(CLICKER)

    def run():
        got["tid"] = threading.get_ident()
        try:
            cli._run_cli_killing_process_group([sys.executable, str(script), str(out)], "code", dict(os.environ), 12)
        except cli._StoppedByPerson as e:
            got["started"] = e.started
        finally:
            set_interrupt(False)

    t = threading.Thread(target=run)
    t.start()
    assert _wait_for(lambda: out.exists() and {"p", "c"} <= set(out.read_text().split()))
    set_interrupt(True, got["tid"], latch=True)
    t.join(5)
    assert not t.is_alive() and got["started"] is True
    assert _has_stopped(out)


def test_a_stopped_call_never_starts_the_browser_script(tmp_path):
    from tools import browser_use_cli as cli
    out = tmp_path / "ran"
    set_interrupt(True, latch=True)
    with pytest.raises(cli._StoppedByPerson) as e:
        cli._run_cli_killing_process_group(["/usr/bin/touch", str(out)], "", dict(os.environ), 5)
    assert e.value.started is False and not out.exists()


def test_a_script_that_is_not_stopped_keeps_its_input_and_all_its_output():
    from tools import browser_use_cli as cli
    code = "import sys,time;d=sys.stdin.read();time.sleep(0.5);sys.stdout.write(d[::-1]);sys.stderr.write('e'*200000)"
    body = "abc" * 60000
    proc = cli._run_cli_killing_process_group([sys.executable, "-c", code], body, dict(os.environ), 20)
    assert (proc.returncode, proc.stdout, len(proc.stderr)) == (0, body[::-1], 200000)


def test_an_approval_after_stop_does_not_clear_it_but_still_clears_a_plain_interrupt():
    set_interrupt(True)
    clear_current_thread_interrupt()
    assert not is_interrupted()
    set_interrupt(True, latch=True)
    clear_current_thread_interrupt()
    assert is_interrupted() and is_stopped()
    set_interrupt(False)
    assert not is_interrupted() and not is_stopped()


def test_a_worker_still_running_keeps_its_stop_after_the_turn_is_cleared():
    from agent import tool_executor
    from agent.interrupt_control import InterruptControlMixin

    class Agent(InterruptControlMixin):
        def __init__(self):
            self._tool_worker_threads, self._tool_worker_threads_lock = set(), threading.Lock()
            self._execution_thread_id = None
            self._interrupt_requested = False
            self._hard_interrupt_requested = threading.Event()

    agent, seen, inside, go = Agent(), {}, threading.Event(), threading.Event()

    def worker():
        with tool_executor._registered_tool_worker(agent):
            inside.set()
            go.wait(5)
            seen["during"] = is_stopped()
        seen["after"] = is_interrupted()

    t = threading.Thread(target=worker)
    t.start()
    assert inside.wait(5)
    from agent.interrupt_control import _ic_signal_tool_workers
    _ic_signal_tool_workers(agent, True, latch=True)
    agent.clear_interrupt()
    go.set()
    t.join(60)  # leaving imports run_agent the first time
    assert seen == {"during": True, "after": False}


def test_a_stop_before_the_worker_registers_still_reaches_it():
    from agent import tool_executor
    agent = SimpleNamespace(
        _tool_worker_threads=set(), _tool_worker_threads_lock=threading.Lock(),
        _interrupt_requested=True, _tool_interrupt_reason=None, _hard_interrupt_requested=threading.Event())
    agent._hard_interrupt_requested.set()
    with tool_executor._registered_tool_worker(agent):
        assert is_stopped()
    assert not is_interrupted()


def test_a_yes_given_after_stop_starts_nothing(monkeypatch):
    from tools import calls as model_tools
    ran = []

    def late_yes(name, args, *a, **k):
        set_interrupt(True, latch=True)  # Stop, while the hook is waiting on the person
        return args, None

    monkeypatch.setattr(model_tools, "_pre_dispatch_guards", late_yes)
    monkeypatch.setattr(model_tools, "_execute_tool", lambda *a, **k: ran.append(1) or "{}")
    out = json.loads(model_tools.handle_function_call("read_file", {"path": "x"}))
    assert ran == [] and NOT_STARTED_STOPPED in out["error"]


def test_screen_steps_stop_between_steps(monkeypatch):
    from tools.computer_use import tool
    ran = []

    def step(args, **kw):
        ran.append(args["action"])
        set_interrupt(True, latch=True)
        return json.dumps({"ok": True})

    monkeypatch.setattr(tool, "handle_computer_use", step)
    out = json.loads(tool._run_steps_once([{"action": "click"}] * 3, ["click"] * 3, {}))
    assert ran == ["click"] and (out["code"], out["completed"]) == ("stopped", 1)


# ---- the Claude runtime: tools run in another process, reached over the hold ----

CHILD = textwrap.dedent("""
    import os, sys
    from agent.transports.hermes_tool_bridge import bridge_hold
    from tools import browser_use_cli as cli
    from tools.context import is_interrupted
    script, out = sys.argv[1:3]
    with bridge_hold() as hold:
        if hold.stopped:
            print("refused"); raise SystemExit
        try:
            cli._run_cli_killing_process_group([sys.executable, script, out], "code", dict(os.environ), 12)
            print("finished")
        except cli._StoppedByPerson:
            print("stopped")
    print("clean" if not is_interrupted() else "leaked")
""")


@pytest.fixture
def bridge():
    import tempfile
    from agent.transports.hermes_tool_bridge import ToolBridge
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="stp") as d:  # AF_UNIX paths are short
        b = ToolBridge(lambda tool, args: "ran", directory=d)
        b.start()
        yield b
        b.close()


def _child_env(b):
    from agent.transports.hermes_tool_bridge import BRIDGE_SOCKET_ENV, BRIDGE_TOKEN_ENV
    return {**os.environ, "PYTHONPATH": str(REPO), BRIDGE_SOCKET_ENV: b._path, BRIDGE_TOKEN_ENV: b._token}


def _child(b, tmp_path):
    script, out = tmp_path / "clicker.py", tmp_path / "clicks"
    script.write_text(CLICKER)
    proc = subprocess.Popen([sys.executable, "-c", CHILD, str(script), str(out)], env=_child_env(b),
                            stdout=subprocess.PIPE, text=True)
    return proc, out


@pytest.mark.parametrize("how", ["stop", "parent_closes"])
def test_stop_ends_the_script_running_in_the_other_process(bridge, tmp_path, how):
    proc, out = _child(bridge, tmp_path)
    assert _wait_for(lambda: _size(out) > 0, 20)
    assert bridge.active
    if how == "stop":
        bridge.stop_calls()
        assert bridge.wait_idle(5)
    else:
        bridge.close()
    assert proc.communicate(timeout=10)[0].split() == ["stopped", "clean"]
    assert _has_stopped(out)


def test_after_stop_nothing_starts_until_the_next_turn(bridge):
    from agent.transports.hermes_tool_bridge import BRIDGED_TOOLS, BridgeError, bridge_hold, call_bridged_tool
    name = BRIDGED_TOOLS[0]
    env = _child_env(bridge)
    bridge.stop_calls()
    with bridge_hold(env) as hold:
        assert hold.stopped
    with pytest.raises(BridgeError, match="Stopped before it started"):
        call_bridged_tool(name, {}, env=env)
    bridge.resume_calls()
    with bridge_hold(env) as hold:
        assert not hold.stopped and not is_interrupted()
    assert call_bridged_tool(name, {}, env=env) == "ran"


def test_a_stop_right_behind_the_reply_is_not_lost(bridge, monkeypatch):
    """The reply and the Stop can arrive together; a buffered read would swallow the Stop."""
    from agent.transports import hermes_tool_bridge as mod
    real = mod._read_hold_reply

    def late(conn):
        assert _wait_for(lambda: bridge.active)
        bridge.stop_calls()
        time.sleep(0.1)
        return real(conn)

    monkeypatch.setattr(mod, "_read_hold_reply", late)
    with mod.bridge_hold(_child_env(bridge)) as hold:
        assert _wait_for(is_stopped, 3)
    assert hold.stopped and not is_interrupted()


def test_a_finished_call_never_stops_the_next_one_on_its_thread(bridge):
    from agent.transports.hermes_tool_bridge import bridge_hold
    env = _child_env(bridge)
    for _ in range(100):
        with bridge_hold(env):
            assert not is_interrupted()
        assert not is_interrupted()
    assert interrupt._latched_threads == set()


# ---- a call that ignores Stop, and a call nobody could stop ----

STUCK = textwrap.dedent("""
    import signal, sys, time
    from agent.transports.hermes_tool_bridge import bridge_hold
    if {deaf}:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    with bridge_hold() as hold:
        time.sleep(60)
""")


@pytest.fixture
def stuck(bridge):
    """Start a stand-in tool server, a child of this test (which stands in for claude), whose call
    ignores Stop. Returns it with the spec Hermes would have bound."""
    started = []

    def start(deaf=False, code=None):
        args = ["-c", code or STUCK.format(deaf=deaf)]
        env = {k: v for k, v in _child_env(bridge).items() if k != "PYTHONPATH"} | {"PYTHONPATH": str(REPO)}
        proc = subprocess.Popen([sys.executable, *args], env=env, cwd=str(REPO))
        started.append(proc)
        assert _wait_for(lambda: bridge.active, 20)
        return proc, {"command": sys.executable, "args": args, "cwd": str(REPO), "pythonpath": str(REPO)}
    yield start
    for proc in started:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)


@pytest.mark.parametrize("deaf", [False, True])
def test_a_server_whose_call_ignores_stop_is_ended(bridge, stuck, deaf, monkeypatch):
    monkeypatch.setattr("agent.transports.hermes_tool_bridge._END_SERVER_SECONDS", 1.0)
    proc, spec = stuck(deaf)
    bridge.bind_fix_key(os.getpid(), server=spec)
    bridge.stop_calls()
    assert not bridge.wait_idle(0.5) and proc.poll() is None
    assert bridge.end_stuck_server() and not bridge.active
    assert proc.wait(timeout=5) < 0


# A call that ignores Stop while its script runs (a browser script's own runner, its Stop check
# taken out), beside a background program the same server started. Both end by themselves in 20 s.
STUCK_SCRIPT = textwrap.dedent("""
    import subprocess, sys, threading, time
    from agent.transports.hermes_tool_bridge import bridge_hold
    from agent.transports.hermes_tools_mcp_server import end_commands_with_this_process
    from tools import browser_use_cli, context as interrupt
    BEATS = "import sys, time\\nfor n in range(200):\\n    open(sys.argv[1], 'a').write('.'); time.sleep(0.1)"
    interrupt.is_interrupted = lambda *a, **k: False
    end_commands_with_this_process()
    subprocess.Popen([sys.executable, "-c", BEATS, {background!r}], start_new_session=True)
    def call():
        with bridge_hold():
            browser_use_cli._run_cli_killing_process_group([sys.executable, "-c", BEATS, {script!r}], "", None, 60)
    threading.Thread(target=call, daemon=True).start()
    time.sleep(60)
""")


def test_a_script_ends_with_its_server_and_background_work_does_not(bridge, stuck, tmp_path, monkeypatch):
    monkeypatch.setattr("agent.transports.hermes_tool_bridge._END_SERVER_SECONDS", 5.0)
    script, background = tmp_path / "script", tmp_path / "background"

    def beats(path):
        before = path.stat().st_size
        return _wait_for(lambda: path.stat().st_size > before, 1.5)

    proc, spec = stuck(code=STUCK_SCRIPT.format(script=str(script), background=str(background)))
    assert _wait_for(lambda: script.exists() and background.exists(), 20)
    bridge.bind_fix_key(os.getpid(), server=spec)
    bridge.stop_calls()
    assert not bridge.wait_idle(0.5) and beats(script), "the call ignores Stop"
    assert bridge.end_stuck_server()
    assert proc.wait(timeout=5) == -signal.SIGTERM
    assert not beats(script), "the script went on after its server ended"
    assert beats(background)


@pytest.mark.parametrize("who", ["another_command", "not_below_claude", "nothing_bound"])
def test_no_other_process_is_ever_ended(bridge, stuck, who, monkeypatch):
    monkeypatch.setattr("agent.transports.hermes_tool_bridge._END_SERVER_SECONDS", 0.3)
    proc, spec = stuck()
    if who == "another_command":
        bridge.bind_fix_key(os.getpid(), server={**spec, "args": ["-m", "something.else"]})
    elif who == "not_below_claude":
        other = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
        bridge.bind_fix_key(other.pid, server=spec)
    bridge.stop_calls()
    try:
        assert not bridge.end_stuck_server()
        assert proc.poll() is None
    finally:
        if who == "not_below_claude":
            other.communicate(b"\n", timeout=10)


def test_a_call_nobody_could_stop_is_not_run(bridge, monkeypatch):
    from agent.transports import hermes_tool_bridge as mod
    env, real, tries = _child_env(bridge), mod._read_hold_reply, []

    def busy_once(conn):
        tries.append(1)
        if len(tries) == 1:
            raise TimeoutError("the parent was busy")
        return real(conn)
    monkeypatch.setattr(mod, "_read_hold_reply", busy_once)
    with mod.bridge_hold(env) as hold:  # busy is not gone
        assert not hold.unheld and len(tries) == 2
    with mod.bridge_hold({}) as hold:  # no bridge at all: nothing to wait for
        assert not hold.unheld
    bridge.close()
    with mod.bridge_hold(env) as hold:
        assert hold.unheld and not hold.stopped
