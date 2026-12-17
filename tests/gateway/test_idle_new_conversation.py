"""Memoe: a chat app's conversation left quiet past ``idle_new_conversation_hours`` starts fresh.

Measured 2026-12-08 on a Memoe away machine: one Telegram session had been open since 2026-11-15, held
129 live messages, and sent ~138,000 input tokens with every message — at a 5-minute cache TTL most of
them as a full cache write. Upstream retired timed resets (``session_reset``); this is the opt-in that
brings back the one rule Memoe wants: a new conversation after hours of quiet, said to nobody.
"""
from datetime import datetime, timedelta

from gateway.config import GatewayConfig, Platform
from gateway.run import _AUTO_RESET_CONTEXT_NOTES
from gateway.session import SessionSource, SessionStore, build_channel_continuity_note


def _store(tmp_path, hours):
    return SessionStore(tmp_path / "sessions", GatewayConfig(idle_new_conversation_hours=hours))


def _quiet(store, entry, hours):
    entry.updated_at = datetime.now() - timedelta(hours=hours)
    entry.last_prompt_tokens = 1000
    store._save()


def test_a_chat_quiet_past_the_limit_starts_a_fresh_session(tmp_path):
    store = _store(tmp_path, 6)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="123", user_id="u1")
    first = store.get_or_create_session(source)
    _quiet(store, first, 7)
    second = store.get_or_create_session(source)
    assert second.session_id != first.session_id
    assert second.was_auto_reset is True
    assert second.auto_reset_reason == "idle"
    assert second.prev_session_id == first.session_id
    note = build_channel_continuity_note(second, source)
    assert note is not None and first.session_id in note


def test_a_chat_inside_the_limit_keeps_its_session(tmp_path):
    store = _store(tmp_path, 6)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="123", user_id="u1")
    first = store.get_or_create_session(source)
    _quiet(store, first, 5)
    assert store.get_or_create_session(source).session_id == first.session_id


def test_off_by_default_as_upstream(tmp_path):
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="123", user_id="u1")
    first = store.get_or_create_session(source)
    _quiet(store, first, 24 * 30)
    assert store.get_or_create_session(source).session_id == first.session_id


def test_the_app_socket_and_the_local_cli_never_restart_on_time(tmp_path):
    store = _store(tmp_path, 6)
    for platform in (Platform.API_SERVER, Platform.LOCAL):
        source = SessionSource(platform=platform, chat_id="c-%s" % platform.value, user_id="u1")
        first = store.get_or_create_session(source)
        _quiet(store, first, 48)
        assert store.get_or_create_session(source).session_id == first.session_id, platform


def test_a_turn_in_flight_is_never_restarted(tmp_path):
    store = _store(tmp_path, 6)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="123", user_id="u1")
    first = store.get_or_create_session(source)
    first.active_turn_token = "busy"
    _quiet(store, first, 7)
    assert store.get_or_create_session(source).session_id == first.session_id


def test_the_idle_restart_tells_the_agent_and_not_the_person():
    assert "idle" in _AUTO_RESET_CONTEXT_NOTES
    assert "session_search" in _AUTO_RESET_CONTEXT_NOTES["idle"]


def test_the_key_is_read_from_config_and_bounded():
    assert GatewayConfig.from_dict({"idle_new_conversation_hours": 6}).idle_new_conversation_hours == 6
    assert GatewayConfig.from_dict({"gateway": {"idle_new_conversation_hours": 3}}).idle_new_conversation_hours == 3
    assert GatewayConfig.from_dict({"idle_new_conversation_hours": "nonsense"}).idle_new_conversation_hours == 0
    assert GatewayConfig.from_dict({"idle_new_conversation_hours": -4}).idle_new_conversation_hours == 0


import pytest
from pathlib import Path

from gateway.config import load_gateway_config


@pytest.mark.parametrize("yaml_text", [
    "gateway:\n  idle_new_conversation_hours: 6\n  service_install_choice: decline\n",  # what Memoe writes
    "idle_new_conversation_hours: 6\n",
])
def test_the_key_reaches_the_loaded_gateway_config(tmp_path, monkeypatch, yaml_text):
    """The real startup path, not from_dict: load_gateway_config builds gw_data flat and forwards
    only the keys config_loader bridges. Before the bridge named this key, a config.yaml saying
    ``gateway.idle_new_conversation_hours: 6`` loaded as 0.0 and the idle reset never ran."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert load_gateway_config().idle_new_conversation_hours == 0
    (tmp_path / "config.yaml").write_text(yaml_text, encoding="utf-8")
    assert load_gateway_config().idle_new_conversation_hours == 6
