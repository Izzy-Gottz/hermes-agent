"""(fork) The pre-v1.0 ``tools.mcp_tool`` ledger names, read from v1.0's ``MCPRuntimeStore``.

Upstream v1.0 replaced twenty module globals (``_servers``, ``_server_trust_levels``, ...) with one
typed store (``tools/mcp/models.py::MCPRuntimeStore``) and spread the functions over
``connection`` / ``handlers`` / ``manager`` / ``runtime`` / ``models``. The fork's MCP tests
(alwaysLoad pins, Composio defaults and proxy, the schema-cache field rename) drive the live
handlers through those names; this module hands them the SAME objects the code reads -- the
store's own dicts, not copies -- so ``patch.dict`` and ``monkeypatch.setitem`` on them reach
the code under test. Functions resolve to the module that owns them now.
"""

import importlib

from tools.mcp.models import get_runtime_store

_STORE_FIELDS = {
    "_servers": "servers",
    "_server_scope_keys": "scope_keys",
    "_server_tool_scopes": "tool_scopes",
    "_server_connecting": "connecting",
    "_server_connect_errors": "connect_errors",
    "_server_connect_retry_after": "connect_retry_after",
    "_server_connect_failures": "connect_failures",
    "_server_error_counts": "error_counts",
    "_server_breaker_opened_at": "breaker_opened_at",
    "_lazy_server_configs": "lazy_configs",
    "_lazy_server_fingerprints": "lazy_fingerprints",
    "_lazy_server_tool_names": "lazy_tool_names",
    "_mcp_tool_server_names": "tool_server_names",
    "_orphaned_adopters": "orphaned_adopters",
    "_parallel_safe_servers": "parallel_safe",
    "_server_trust_levels": "trust_levels",
    "_tool_read_only_hints": "tool_read_only_hints",
    "_lock": "lock",
}

_OWNERS = ("tools.mcp.models", "tools.mcp.connection", "tools.mcp.handlers", "tools.mcp.manager",
           "tools.mcp.runtime", "tools.mcp.transport", "tools.mcp.schema", "tools.mcp.policy")


def __getattr__(name: str):
    field = _STORE_FIELDS.get(name)
    if field is not None:
        return getattr(get_runtime_store(), field)
    for owner in _OWNERS:
        mod = importlib.import_module(owner)
        if name in vars(mod):
            return vars(mod)[name]
    raise AttributeError(f"{__name__!r} has no attribute {name!r} (not in the v1.0 MCP modules either)")
