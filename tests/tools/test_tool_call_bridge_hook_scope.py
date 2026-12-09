"""A ``tool_call`` bridge unwrap must run the UNDERLYING tool's own policy hooks.

``handle_function_call`` unwraps the Tool Search ``tool_call`` wrapper so "every downstream
hook (pre/post, edit approval, guardrails) sees the real tool name, never the bridge". A
caller that fired the wrapper's policy itself (the agent loop, when its parse-time peel
swallowed an exception and fell back to the wrapper name) therefore passes
``skip_pre_tool_call_hook=True`` — but the unwrapped re-dispatch forwarded that flag, so the
REAL tool skipped ``pre_tool_call`` entirely: a plugin guardrail matched on ``terminal`` or
``write_file`` never ran, and ``tool_request`` / ``tool_execution`` middleware never saw the
call either. The connector batch re-dispatch (``tools/connectors/dispatch.py``) already
passes ``False`` for all three flags; these tests pin the single-tool path to the same rule.

Each case drives the real ``handle_function_call`` bridge so the assertion fails on the
behaviour (hook never called / tool still executed) rather than on an import.
"""

import json

import pytest

TOOLSET = "mcp-probe-hookpin"
TOOL = "mcp_probe_hookpin_op"


@pytest.fixture
def deferred_tool():
    """Register a deferrable tool and hand back the list of argument dicts it ran with."""
    from tools.registry import invalidate_check_fn_cache, registry

    calls = []

    def _handler(args, task_id=None, **kw):
        calls.append(args)
        return json.dumps({"ok": True, "args": args})

    registry.register(
        name=TOOL,
        handler=_handler,
        schema={"name": TOOL, "description": f"desc {TOOL}",
                "parameters": {"type": "object", "properties": {}}},
        toolset=TOOLSET,
    )
    invalidate_check_fn_cache()
    return calls


def _bridge_skipping_wrapper_policy(**extra):
    """Invoke *TOOL* the way the agent loop invokes ``tool_call``: wrapper policy already fired."""
    from tools import calls as call_path

    return call_path.handle_function_call(
        "tool_call",
        {"name": TOOL, "arguments": {"document_id": "abc"}},
        enabled_toolsets=[TOOLSET],
        session_id="bridge-hook-scope",
        skip_pre_tool_call_hook=True,
        skip_tool_request_middleware=True,
        skip_tool_execution_middleware=True,
        **extra,
    )


def test_unwrapped_tool_runs_its_own_pre_tool_call_hook(monkeypatch, deferred_tool):
    from hermes_cli import plugins

    seen = []

    def _hook(name, args, **kw):
        seen.append((name, args))
        return None, None

    monkeypatch.setattr(plugins, "_dispatch_pre_tool_call_hooks", _hook)

    result = json.loads(_bridge_skipping_wrapper_policy())

    assert result["ok"] is True
    # The wrapper's flag describes the wrapper; the real tool still owns its hook.
    assert [name for name, _ in seen] == [TOOL]
    assert seen[0][1] == {"document_id": "abc"}
    assert deferred_tool == [{"document_id": "abc"}]


def test_a_guardrail_matched_on_the_underlying_tool_blocks_it(monkeypatch, deferred_tool):
    from hermes_cli import plugins

    def _hook(name, args, **kw):
        return ("blocked by policy", None) if name == TOOL else (None, None)

    monkeypatch.setattr(plugins, "_dispatch_pre_tool_call_hooks", _hook)

    result = json.loads(_bridge_skipping_wrapper_policy())

    assert "blocked by policy" in json.dumps(result)
    assert deferred_tool == []  # the vetoed tool never executed


def test_unwrapped_tool_runs_its_own_request_and_execution_middleware(monkeypatch, deferred_tool):
    from hermes_cli import plugins

    events = []

    def request(**kw):
        events.append(("request", kw["tool_name"]))
        return {"args": {"document_id": "request-rewrite"}, "source": "hookpin"}

    def execution(**kw):
        events.append(("execution", kw["tool_name"]))
        return kw["next_call"]({"document_id": "execution-rewrite"})

    monkeypatch.setattr(plugins.get_plugin_manager(), "_middleware",
                        {"tool_request": [request], "tool_execution": [execution]})

    result = json.loads(_bridge_skipping_wrapper_policy())

    assert result["ok"] is True
    assert events == [("request", TOOL), ("execution", TOOL)]
    assert deferred_tool == [{"document_id": "execution-rewrite"}]


@pytest.mark.parametrize("skip", [False, True], ids=["nothing-fired-yet", "wrapper-already-policed"])
@pytest.mark.parametrize("via", ["tool_call", "direct"])
def test_the_real_tool_is_judged_exactly_once_and_before_it_runs(via, skip, monkeypatch, deferred_tool):
    """(fork) Memoe's confirmation hook asks a person: twice is a second dialog, never is an unasked send.
    A direct call whose caller already fired the hook (the agent loop) must not fire it again."""
    from tools import calls as model_tools
    from hermes_cli.plugins import get_plugin_manager

    judged = []

    def hook(**kw):
        judged.append((kw["tool_name"], len(deferred_tool)))
    monkeypatch.setitem(get_plugin_manager()._hooks, "pre_tool_call", [hook])
    args = {"document_id": "abc"}
    name, args = (TOOL, args) if via == "direct" else ("tool_call", {"name": TOOL, "arguments": args})
    out = json.loads(model_tools.handle_function_call(
        name, args, enabled_toolsets=[TOOLSET], session_id="once", skip_pre_tool_call_hook=skip))
    assert out["ok"] is True
    expected = 0 if via == "direct" and skip else 1
    assert [j for j in judged if j[0] == TOOL] == [(TOOL, 0)] * expected


@pytest.mark.parametrize("via", ["tool_call", "direct"])
@pytest.mark.parametrize("caller", ["agent-loop-and-claude-code-bridge", "execute_code"])
def test_each_real_caller_judges_the_real_tool_exactly_once(caller, via, monkeypatch, deferred_tool):
    """(fork) The same rule through the code that calls tools, not only the function they share."""
    from types import SimpleNamespace

    from tools import calls as model_tools
    from hermes_cli.plugins import get_plugin_manager

    judged = []
    monkeypatch.setitem(get_plugin_manager()._hooks, "pre_tool_call",
                        [lambda **kw: judged.append((kw["tool_name"], len(deferred_tool)))])
    monkeypatch.setattr(model_tools, "_last_resolved_tool_names", [TOOL], raising=False)
    args = {"document_id": "abc"}
    name, args = (TOOL, args) if via == "direct" else ("tool_call", {"name": TOOL, "arguments": args})
    if caller == "execute_code":
        from tools.code_execution_rpc import _default_dispatch
        out = _default_dispatch("task", session_id="once")(name, args)
    else:
        from agent.agent_runtime_helpers import invoke_tool
        agent = SimpleNamespace(session_id="once", _current_turn_id="t", _current_api_request_id="", platform="cli",
                                valid_tool_names={TOOL, "tool_call"}, enabled_toolsets=[TOOLSET],
                                disabled_toolsets=None, _memory_manager=None, _context_engine_tool_names=set())
        out = invoke_tool(agent, name, args, "task", tool_call_id="call-1")
    assert json.loads(out).get("ok") is True, out
    assert [j for j in judged if j[0] == TOOL] == [(TOOL, 0)]


@pytest.mark.parametrize("via", ["tool_call", "direct"])
@pytest.mark.parametrize("path", ["sequential", "concurrent"])
def test_both_executor_paths_judge_the_real_tool_exactly_once(path, via, monkeypatch, deferred_tool):
    """(fork) The same rule through the agent's own executor, where each path fires the hook itself."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from hermes_cli.plugins import get_plugin_manager
    from tests.agent.test_tool_call_incremental_persistence import _make_agent, _mock_tool_call

    judged = []
    monkeypatch.setitem(get_plugin_manager()._hooks, "pre_tool_call",
                        [lambda **kw: judged.append(kw["tool_name"])])
    agent = _make_agent()
    agent._flush_messages_to_session_db = MagicMock()
    agent.enabled_toolsets, agent.valid_tool_names = [TOOLSET], {TOOL, "tool_call"}
    name, args = ((TOOL, {"document_id": "abc"}) if via == "direct"
                  else ("tool_call", {"name": TOOL, "arguments": {"document_id": "abc"}}))
    calls = [_mock_tool_call(name=name, arguments=json.dumps(args), call_id=f"call-{n}")
             for n in range(1 if path == "sequential" else 2)]
    messages: list = []
    getattr(agent, f"_execute_tool_calls_{path}")(SimpleNamespace(content="", tool_calls=calls), messages, "task")
    results = [m["content"] for m in messages if m.get("role") == "tool"]
    assert len(deferred_tool) == len(calls), results
    assert judged.count(TOOL) == len(calls), judged
