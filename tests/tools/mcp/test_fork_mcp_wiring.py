"""(fork) The fork's MCP behaviours are reached from v1.0.0's call sites, not only defined.

v1.0.0 moved the MCP client into ``tools/mcp/`` and the fork re-implemented its behaviours
there. The behaviour suites (``test_mcp_composio_proxy.py``, ``test_mcp_lazy_when_cached.py``)
call the helpers directly, so a merge that dropped a call site left every one of them green.
These tests drive the call sites: remove one and the matching test goes red.
"""

import asyncio
from types import SimpleNamespace

import pytest

from tools import mcp_composio_proxy as proxy
from tools.mcp import connection as conn
from tools.mcp import manager


def _tool(name):
    return SimpleNamespace(name=name, description="", inputSchema={"type": "object", "properties": {}})


MARK = _tool("COMPOSIO_NAMED_TOOL_ADDED_BY_AUGMENT")


@pytest.fixture
def augment_marks(monkeypatch):
    seen = []

    async def augment(server, listed):
        seen.append(server)
        return list(listed) + [MARK]

    monkeypatch.setattr(proxy, "augment", augment)
    return seen


def _task(listed):
    task = object.__new__(conn.MCPServerTask)
    task.name = "composio"
    task.session = SimpleNamespace(list_tools=None)
    task._rpc_lock = asyncio.Lock()
    task._refresh_lock = asyncio.Lock()
    task._generation = 0
    task._config = {}
    task._tools = []
    task._registered_tool_names = []
    task._advertises_tools = lambda: True
    return task


def _listing(monkeypatch, listed):
    async def paginate(list_method, items_attr, server_name, **kw):
        return list(listed)

    monkeypatch.setattr(conn, "_paginate_full_list", paginate)


def test_discovery_offers_the_configured_composio_tools(monkeypatch, augment_marks):
    """MCPServerTask._discover_tools: the listed tools go through proxy.augment."""
    _listing(monkeypatch, [_tool("COMPOSIO_MULTI_EXECUTE_TOOL")])
    task = _task(())
    task._register_discovered_tools_if_needed = lambda: None
    asyncio.run(task._discover_tools())
    assert augment_marks == [task]
    assert MARK in task._tools


def test_a_tools_list_changed_refresh_keeps_them(monkeypatch, augment_marks):
    """MCPServerTask._refresh_tools (notifications/tools/list_changed): the same, or a refresh
    silently drops every named Composio tool the server does not list itself."""
    _listing(monkeypatch, [_tool("COMPOSIO_MULTI_EXECUTE_TOOL")])
    task = _task(())
    task._deregister_owned = lambda names: None
    registered = []

    def register(name, server, config):
        registered.append([t.name for t in server._tools])
        return [t.name for t in server._tools]

    monkeypatch.setattr(conn._registration, "_register_server_tools", register)
    asyncio.run(task._refresh_tools())
    assert augment_marks == [task]
    assert registered and MARK.name in registered[0]


def test_an_explicit_reconnect_discovers_eagerly(monkeypatch):
    """restart_mcp_servers_with_new_inputs marks the names it reconnects as eager for the
    duration of the discovery it runs, and clears them afterwards."""
    server = SimpleNamespace(_resolved_identity="old")
    key = manager._server_key("srv", manager._models._mcp_registry_scope(), current=False)
    monkeypatch.setattr(manager._config, "_load_mcp_config", lambda: {"srv": {"url": "https://example.test/mcp"}})
    monkeypatch.setattr(manager._registration, "_adopter_identity_digest", lambda name, cfg: "new")
    monkeypatch.setattr(manager._lifecycle, "shutdown_mcp_servers", lambda **kw: None)
    during = []
    monkeypatch.setattr(manager, "discover_mcp_tools", lambda *a, **k: during.append(set(manager._RECONNECT_EAGER)))
    monkeypatch.setitem(manager._store.servers, key, server)
    assert manager.restart_mcp_servers_with_new_inputs({"srv"}) == ["srv"]
    assert during == [{"srv"}]
    assert "srv" not in manager._RECONNECT_EAGER


def test_the_claude_code_tool_server_serves_the_external_servers(monkeypatch):
    """agent/transports/hermes_tools_mcp_server.discover_external_mcp_servers returns what
    v1.0.0's discover_mcp_tools registered (it imported a module v1.0.0 removed, and an
    ImportError there reads exactly like "no servers configured")."""
    from agent.transports import hermes_tools_mcp_server as m

    monkeypatch.setattr(manager, "discover_mcp_tools", lambda: ["mcp__pulse__person_card"])
    assert m.discover_external_mcp_servers() == ["mcp__pulse__person_card"]
