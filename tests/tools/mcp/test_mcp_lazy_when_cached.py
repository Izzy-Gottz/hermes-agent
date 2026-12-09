"""(fork) A server whose manifest we already hold does not block startup for it.

``tools/mcp/manager.py::_resolve_server_lazy``: with no ``lazy:`` key, a server with a
fingerprint-matching, unexpired schema-cache entry registers from the cache and connects on
first use; an explicit reconnect stays eager; ``HERMES_MCP_LAZY_WHEN_CACHED=0`` restores the
upstream default. Upstream's own lazy-start tests live in the consolidated MCP suites.
"""

from unittest.mock import patch

import tools.mcp.schema as msc


class TestLazyDefaultsToTheCachedManifest:
    """A server we already hold a fingerprint-matching manifest for is lazy
    unless its config says otherwise.

    The eager connect for such a server fetches the manifest that is already
    on disk, written by a live connect against this very config — and it does
    it inside every `claude` child the claude_code runtime spawns, i.e. on
    every new conversation and every subagent. Measured on a four-server
    config: 3.32 s eager against 0.58 s from cache.
    """

    def _cfg(self):
        return {"url": "https://example.test/mcp"}

    def _isolate(self, tmp_path, monkeypatch):
        monkeypatch.setattr(msc, "_cache_path", lambda: tmp_path / "cache.json")
        monkeypatch.delenv("HERMES_MCP_LAZY_WHEN_CACHED", raising=False)

    def test_no_cached_manifest_still_connects_eagerly(self, tmp_path, monkeypatch):
        from tools.mcp.manager import _resolve_server_lazy

        self._isolate(tmp_path, monkeypatch)
        assert _resolve_server_lazy("srv", self._cfg()) is False

    def test_a_cached_manifest_makes_it_lazy(self, tmp_path, monkeypatch):
        from tools.mcp.manager import _resolve_server_lazy

        self._isolate(tmp_path, monkeypatch)
        cfg = self._cfg()
        msc.write_cache_entry("srv", msc.config_fingerprint(cfg), tools=[{"name": "t"}])
        assert _resolve_server_lazy("srv", cfg) is True

    def test_a_manifest_for_a_DIFFERENT_config_does_not_count(self, tmp_path, monkeypatch):
        from tools.mcp.manager import _resolve_server_lazy

        self._isolate(tmp_path, monkeypatch)
        cfg = self._cfg()
        msc.write_cache_entry("srv", msc.config_fingerprint(cfg), tools=[{"name": "t"}])
        moved = {"url": "https://elsewhere.test/mcp"}
        assert _resolve_server_lazy("srv", moved) is False

    def test_an_expired_manifest_does_not_count(self, tmp_path, monkeypatch):
        from tools.mcp.manager import _resolve_server_lazy

        self._isolate(tmp_path, monkeypatch)
        cfg = self._cfg()
        msc.write_cache_entry(
            "srv", msc.config_fingerprint(cfg), tools=[{"name": "t"}], ttl_ms=1
        )
        monkeypatch.setattr(msc.time, "time", lambda: 1e12)
        assert _resolve_server_lazy("srv", cfg) is False

    def test_explicit_config_always_wins(self, tmp_path, monkeypatch):
        from tools.mcp.manager import _resolve_server_lazy

        self._isolate(tmp_path, monkeypatch)
        cfg = self._cfg()
        msc.write_cache_entry("srv", msc.config_fingerprint(cfg), tools=[{"name": "t"}])
        assert _resolve_server_lazy("srv", {**cfg, "lazy": False}) is False
        assert _resolve_server_lazy("srv", {"url": "https://cold.test", "lazy": True}) is True

    def test_an_explicit_reconnect_is_never_lazy_by_default(self, tmp_path, monkeypatch):
        """restart_mcp_servers_with_new_inputs promises a live server on the new inputs; the
        cached-manifest default would hand it a registration with no session instead. An
        explicit ``lazy: true`` still wins."""
        from tools.mcp import manager as disc

        self._isolate(tmp_path, monkeypatch)
        cfg = self._cfg()
        msc.write_cache_entry("srv", msc.config_fingerprint(cfg), tools=[{"name": "t"}])
        monkeypatch.setattr(disc, "_RECONNECT_EAGER", {"srv"})
        assert disc._resolve_server_lazy("srv", cfg) is False
        assert disc._resolve_server_lazy("other", cfg) is False  # not being reconnected, no manifest
        assert disc._resolve_server_lazy("srv", {**cfg, "lazy": True}) is True

    def test_the_env_escape_hatch_restores_the_old_default(self, tmp_path, monkeypatch):
        from tools.mcp.manager import _resolve_server_lazy

        self._isolate(tmp_path, monkeypatch)
        cfg = self._cfg()
        msc.write_cache_entry("srv", msc.config_fingerprint(cfg), tools=[{"name": "t"}])
        monkeypatch.setenv("HERMES_MCP_LAZY_WHEN_CACHED", "0")
        assert _resolve_server_lazy("srv", cfg) is False


class TestRegistrationFollowsTheDefault:
    """End to end through ``_register_lazy_from_cache``: an unmarked server with a cached
    manifest is registered from it and is not connected; with no manifest it stays eager."""

    def _isolate(self, tmp_path, monkeypatch):
        monkeypatch.setattr(msc, "_cache_path", lambda: tmp_path / "cache.json")
        monkeypatch.delenv("HERMES_MCP_LAZY_WHEN_CACHED", raising=False)

    def test_an_unmarked_server_with_a_cached_manifest_is_registered_lazily(self, tmp_path, monkeypatch):
        from tools.mcp import manager

        self._isolate(tmp_path, monkeypatch)
        cfg = {"command": "npx", "args": []}
        msc.write_cache_entry("playwright", msc.config_fingerprint(cfg), tools=[{"name": "browser_navigate"}])
        with patch.object(manager._registration, "_register_from_cache_sync",
                          return_value=["mcp_playwright_browser_navigate"]) as reg:
            eager, tools, servers = manager._register_lazy_from_cache({"playwright": cfg})
        reg.assert_called_once()
        assert eager == {} and tools == 1 and servers == 1

    def test_no_manifest_leaves_it_eager(self, tmp_path, monkeypatch):
        from tools.mcp import manager

        self._isolate(tmp_path, monkeypatch)
        cfg = {"command": "npx", "args": []}
        with patch.object(manager._registration, "_register_from_cache_sync") as reg:
            eager, tools, servers = manager._register_lazy_from_cache({"playwright": cfg})
        reg.assert_not_called()
        assert eager == {"playwright": cfg} and tools == 0 and servers == 0
