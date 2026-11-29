"""(fork) ``prompt_caching.warming: false``: no model call is made only for the cache's sake.

The client is fake and priced, so "would spend" is a recorded call. Each case first shows the default
makes the call, then that off makes none. Caching itself, its 5m -> 1h step and compression are unchanged."""

import time

import pytest

import agent.prompt_cache_lifecycle as pcl
from agent.prompt_cache_lifecycle.tier import maybe_upgrade_cache_tier
from tests.agent.prompt_cache_lifecycle.test_loop import (
    _WRITE_1H, _chat, _fire, _request, _respond, _setup, _warm_until_spent)  # noqa: F401  (_setup is autouse)

switch = pytest.mark.parametrize("off", [False, True], ids=["default", "off"])


@switch
@pytest.mark.parametrize("platform", ["cli", "telegram", "cron", "api_server"])
def test_keep_alives_during_a_tool_call(off, platform):
    agent = _chat(platform=platform, _executing_tools=True, _prompt_cache_warming_off=off)
    refused = _respond(agent, _request(), _WRITE_1H)
    if off:
        assert refused == "prompt_caching.warming is off"
        assert pcl.get_prompt_cache_warmer(agent)._run is None
    else:
        assert refused is None
        _fire(pcl.get_prompt_cache_warmer(agent))
    assert len(agent._anthropic_client.calls) == (0 if off else 1)


@switch
def test_keep_alives_while_a_reply_generates(off):
    from agent.prompt_cache_clock import attempt_facts
    agent = _chat(platform="api_server")
    _respond(agent, _request(), _WRITE_1H)
    agent._prompt_cache_warming_off = off
    request = _request()
    request["system"][0]["text"] = "word " * 120_000  # big enough to be worth keeping warm
    agent._prompt_cache_attempt = attempt_facts(request)
    warmer = pcl.get_prompt_cache_warmer(agent)
    refused = warmer.start_in_flight(request)
    if off:
        assert refused == "prompt_caching.warming is off" and warmer._run is None
    else:
        assert refused is None
        _fire(warmer)
    assert len(agent._anthropic_client.calls) == (0 if off else 1)


@switch
def test_idle_keep_alives_and_the_idle_summary(off):
    agent = _chat(_user_turn_count=1, _prompt_cache_warming_off=off)
    warmer = pcl.get_prompt_cache_warmer(agent)
    _respond(agent, _request(), _WRITE_1H)
    pcl.end_turn_prompt_cache_warming(agent)
    assert _warm_until_spent(agent) == (0 if off else pcl.WARM_BUDGET)
    assert len(agent._anthropic_client.calls) == (0 if off else pcl.WARM_BUDGET)
    now = agent._prompt_cache_clock.guaranteed_until
    claims = [warmer.claim_edge(now=now), warmer.claim_edge(now=now, releasing=True)]
    assert ("compact" in claims) is not off


def test_a_budget_spent_before_the_switch_still_summarizes_nothing():
    """The gate itself, not only that nothing was armed: every owner's claim goes through it."""
    for off, expected in ((False, "due"), (True, "warming_off")):
        agent = _chat(_user_turn_count=1)
        warmer = pcl.get_prompt_cache_warmer(agent)
        _respond(agent, _request(), _WRITE_1H)
        pcl.end_turn_prompt_cache_warming(agent)
        _warm_until_spent(agent)
        agent._prompt_cache_warming_off = off
        assert warmer.edge_decision(now=warmer._spent.due_at).compact == expected


@switch
def test_the_cache_tier_still_moves_to_one_hour(off):
    """Setting ``_skip_prompt_cache_warming`` instead would pin every chat to 5m."""
    agent = _chat(_cache_ttl="5m", _cache_ttl_auto=True, _cache_ttl_adaptive=True, _prompt_cache_warming_off=off)
    _respond(agent, _request("5m"), _WRITE_1H)
    assert maybe_upgrade_cache_tier(agent, now=time.time() + 8000) is True
    assert agent._cache_ttl == "1h"


@pytest.mark.parametrize("configured, off", [
    (None, False), ({}, False), ({"warming": True}, False), ({"warming": None}, False),
    ({"warming": False}, True), ({"warming": "off"}, True), ({"warming": "false"}, True),
])
@pytest.mark.parametrize("build", [
    {"platform": "cli"}, {"platform": "telegram"}, {"platform": "api_server"}, {"platform": "cron"},
    {"platform": "subagent"}])
def test_every_agent_reads_the_switch_and_keeps_its_caching(configured, off, build, tmp_path, monkeypatch):
    import hermes_cli.config as config
    from run_agent import AIAgent

    real = config.load_config_readonly
    loaded = dict(real())
    if configured is not None:
        loaded["prompt_caching"] = {**loaded["prompt_caching"], **configured}
    monkeypatch.setattr(config, "load_config_readonly", lambda *a, **k: loaded)
    agent = AIAgent(api_key="test", base_url="https://openrouter.ai/api/v1", provider="openrouter",
                    api_mode="chat_completions", model="anthropic/claude-sonnet-4.6", quiet_mode=True,
                    skip_context_files=True, skip_memory=True, save_trajectories=False,
                    enabled_toolsets=["file"], session_id="s", **build)
    try:
        assert agent._prompt_cache_warming_off is off
        assert agent._use_prompt_caching is True and agent._cache_disabled is False
        assert agent.compression_enabled is True
    finally:
        agent.close()


def test_changing_the_switch_rebuilds_a_cached_gateway_agent():
    from gateway.run import GatewayRunner
    signature = GatewayRunner._extract_cache_busting_config
    assert signature({}) == signature({"prompt_caching": {"warming": True}})
    assert signature({}) != signature({"prompt_caching": {"warming": False}})
