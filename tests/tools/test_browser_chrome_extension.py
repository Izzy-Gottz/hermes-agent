"""The Chrome-extension lane of browser_exec: lane choice, bot-wall detection, the bridge handshake,
the one-step host install, and the tool mapping (what the CLI is actually handed)."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from tools import browser_chrome_extension as lane
from tools import browser_use_cli as bu

ON = {"chrome_extension": {"enabled": True}}
REPO = Path(__file__).resolve().parents[2]

# Page text measured 2026-09-23 (browser_exec page_info + innerText), not invented:
SKYSCANNER_PX = ("{'url': 'https://www.skyscanner.com/sttc/px/captcha-v2/index.html?url=L3RyYW5zcG9ydC9m', "
                 "'title': 'Skyscanner'}\nAre you a person or a robot?\nPlease don’t take this personally")
PRODUCTHUNT_CF = "{'url': 'https://www.producthunt.com/products/moe-2', 'title': '\U0001F434 Just a moment...'}"
SANNYSOFT_OK = "{'url': 'https://bot.sannysoft.com/', 'title': 'Antibot'}\nIntoli.com tests + additions\nTest Name\tResult"
TRIP_OK = "{'url': 'https://www.trip.com/flights/', 'title': 'Cheap Flights, Airline Tickets & Plane Tickets | Trip.com'}"


def _bind(platform="api_server", origin="person", cron=""):
    """Bind a turn's session context the way the gateway does (contextvars, not env)."""
    from gateway.session_context import set_session_vars, set_turn_origin
    tokens = set_session_vars(platform=platform, cron_session=cron)
    return tokens, set_turn_origin(origin)


def _unbind(bound):
    from gateway.session_context import clear_session_vars, reset_turn_origin
    tokens, origin_token = bound
    reset_turn_origin(origin_token)
    clear_session_vars(tokens)


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_MCP_TOOL_PROFILE", raising=False)
    # lane_status reads Chrome's NativeMessagingHosts: a scratch one, never this Mac's.
    monkeypatch.setitem(lane.MAC_BROWSER_DIRS, "chrome", str(tmp_path / "Chrome"))
    for key in [k for k in lane.MAC_BROWSER_DIRS if k != "chrome"]:  # ...and no other browser of this Mac's
        monkeypatch.setitem(lane.MAC_BROWSER_DIRS, key, str(tmp_path / "browsers" / key))
    lane.reset_sticky_lanes()
    bound = _bind()  # by default: the person's own live turn in the Memoe app
    yield
    _unbind(bound)
    lane.reset_sticky_lanes()


def choose(where="", code="", cfg=ON, connected=True, session="", task="t"):
    return lane.choose_lane(where, code, task_id=task, session=session, browser_cfg=cfg, connected=connected)[0]


# ---- lane choice -------------------------------------------------------------------

def test_explicit_where_is_final_whatever_the_url():
    assert choose("chrome", 'new_tab("https://example.com")') == "chrome"
    assert choose("own", 'new_tab("https://www.skyscanner.com/")') == "own"


def test_disabled_lane_never_routes():
    assert choose("", 'new_tab("https://www.skyscanner.com/")', cfg={}) == "own"


def test_blocking_host_goes_to_chrome_only_when_connected_and_auto():
    code = 'new_tab("https://www.skyscanner.com/transport/flights/nyca/lond/")'
    assert choose("", code) == "chrome"
    assert choose("", code, connected=False) == "own"
    assert choose("", code, cfg={"chrome_extension": {"enabled": True, "auto_route": False}}) == "own"


def test_host_matching_is_by_domain_not_substring():
    assert choose("", 'goto_url("https://mobile.x.com/home")') == "chrome"
    assert choose("", 'goto_url("https://netflix.com/")') == "own"      # ends in "x.com" as text only
    assert choose("", 'goto_url("https://trip.com.evil.example/")') == "own"


def test_configured_and_learned_hosts_route():
    assert choose("", 'goto_url("https://www.kayak.com/")') == "own"
    assert choose("", 'goto_url("https://www.kayak.com/")', cfg={"chrome_extension": {"enabled": True, "sites": ["kayak.com"]}}) == "chrome"
    lane.remember_blocking_host("www.example-shop.test")
    assert choose("", 'goto_url("https://www.example-shop.test/cart")') == "chrome"


def test_learned_blockers_expire(tmp_path):
    t0 = 1_800_000_000.0
    lane.remember_blocking_host("www.example-shop.test", now=t0)
    assert lane.learned_blocking_hosts(now=t0 + lane.LEARNED_TTL_S - 60) == ["www.example-shop.test"]
    assert lane.learned_blocking_hosts(now=t0 + lane.LEARNED_TTL_S + 60) == []
    (tmp_path / "chrome-bridge" / "blocked-hosts.json").write_text('["legacy.example"]')  # old list format
    assert lane.learned_blocking_hosts() == []


@pytest.mark.parametrize("platform,origin,cron,why", [
    ("api_server", "person", "1", "a scheduled job"),
    ("webhook", "", "", "a webhook turn"),
    ("msgraph_webhook", "", "", "a msgraph webhook turn"),
    ("api_server", "background", "", "a background note from the app"),
    ("api_server", "", "", "an API turn whose client did not say a person started it"),
    ("", "", "", "a turn whose origin could not be established"),
])
def test_only_a_persons_live_turn_auto_routes_to_their_chrome(platform, origin, cron, why):
    code = 'new_tab("https://www.skyscanner.com/")'
    assert choose("", code) == "chrome"   # the fixture's live person turn
    bound = _bind(platform, origin, cron)
    try:
        assert lane.local_turn_presence() == {"live": False, "why": why}
        assert choose("", code) == "own"
    finally:
        _unbind(bound)


@pytest.mark.parametrize("platform", ["cli", "telegram"])
def test_a_person_at_the_cli_or_on_a_chat_channel_is_live(platform):
    bound = _bind(platform, "", "")
    try:
        assert lane.local_turn_presence()["live"] is True
    finally:
        _unbind(bound)


def test_single_query_marker_is_not_absence(monkeypatch):
    # The claude-code MCP server sets it on every turn; it means "no approval prompt", not "nobody here".
    monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", "1")
    assert lane.local_turn_presence()["live"] is True


def test_kanban_worker_is_not_live(monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t1")
    assert lane.local_turn_presence()["live"] is False


def test_inside_the_mcp_server_with_no_bridge_nothing_is_live(monkeypatch):
    monkeypatch.setenv("HERMES_MCP_TOOL_PROFILE", "claude-code")
    monkeypatch.delenv("HERMES_TOOL_BRIDGE_SOCKET", raising=False)
    assert lane.turn_presence()["live"] is False     # even though this thread's context says "person"


def test_a_call_without_a_url_stays_in_its_sessions_lane():
    assert choose("", "print(page_info())", session="s1") == "own"
    lane.record_lane("t", "s1", "chrome")
    assert choose("", "print(page_info())", session="s1") == "chrome"
    assert choose("", "print(page_info())", session="other") == "own"


# ---- bot walls -------------------------------------------------------------------------

@pytest.mark.parametrize("text,label", [(SKYSCANNER_PX, "perimeterx"), (PRODUCTHUNT_CF, "cloudflare"),
                                        (SANNYSOFT_OK, None), (TRIP_OK, None), ("", None)])
def test_detect_block_on_measured_pages(text, label):
    assert lane.detect_block(text) == label


# ---- the bridge handshake file -------------------------------------------------------------

def _write_bridge(tmp_path, **over):
    d = tmp_path / "chrome-bridge"
    d.mkdir(exist_ok=True)
    data = {"ws_url": "ws://127.0.0.1:5555/devtools/browser/abc", "pid": os.getpid(),
            "extension_origin": f"chrome-extension://{lane.EXTENSION_ID}/"}
    data.update(over)
    p = d / "bridge.json"
    p.write_text(json.dumps(data))
    os.chmod(p, 0o600)
    return p


def test_read_bridge_accepts_only_a_private_live_loopback_bridge_from_our_extension(tmp_path):
    p = _write_bridge(tmp_path)
    assert lane.read_bridge()["ws_url"].startswith("ws://127.0.0.1:")
    os.chmod(p, 0o644)
    assert lane.read_bridge() is None                                  # readable by others
    _write_bridge(tmp_path, ws_url="ws://10.0.0.5:5555/devtools/browser/abc")
    assert lane.read_bridge() is None                                  # not loopback
    _write_bridge(tmp_path, extension_origin="chrome-extension://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/")
    assert lane.read_bridge() is None                                  # some other extension's host
    _write_bridge(tmp_path, extension_origin="chrome-extension://nmdhnfjfpipnjbfbiligpbdnpfdkojjn/")
    assert lane.read_bridge() is not None                              # the Web Store build
    _write_bridge(tmp_path, extension_origin="chrome-extension://nmdhnfjfpipnjbfbiligpbdnpfdkojjn")
    assert lane.read_bridge() is not None                              # with or without the slash
    dead = subprocess.Popen(["true"])
    dead.wait()
    _write_bridge(tmp_path, pid=dead.pid)
    assert lane.read_bridge() is None                                  # host exited


# ---- lane_status: why the lane is or is not usable, for Moe to say -------------------------------

def _host(browser_dir, origins, launcher=None):
    d = browser_dir / "NativeMessagingHosts"
    d.mkdir(parents=True, exist_ok=True)
    if launcher is None:
        launcher = browser_dir / "launcher"
        launcher.write_text("#!/bin/sh\n")
        os.chmod(launcher, 0o700)
    (d / "app.memoe.chrome_bridge.json").write_text(json.dumps(
        {"name": "app.memoe.chrome_bridge", "path": str(launcher), "type": "stdio", "allowed_origins": origins}))


def _seen(tmp_path, origin="chrome-extension://nmdhnfjfpipnjbfbiligpbdnpfdkojjn/"):
    from tools.browser_chrome_bridge import write_seen
    return write_seen(tmp_path / "chrome-bridge", origin, {"extensionId": origin[19:51], "version": "0.2.2"})


def test_lane_status_names_each_way_the_lane_can_be_unreachable(tmp_path):
    chrome = tmp_path / "Chrome"
    on = {"chrome_extension": {"enabled": True}}
    st = lambda cfg=on: lane.lane_status(str(tmp_path), cfg, browser_dir=str(chrome))
    assert st({"chrome_extension": {"enabled": False}})["state"] == "off"
    assert st()["state"] == "host_missing"
    _host(chrome, ["chrome-extension://ljblhmlmgflmbffbfelamefleikodmjh/"])   # what every install before this wrote
    s = st()
    assert s["state"] == "host_outdated" and s["missing_ids"] == ["nmdhnfjfpipnjbfbiligpbdnpfdkojjn"]
    _host(chrome, list(lane.ALLOWED_ORIGINS), launcher=tmp_path / "gone")
    assert st()["state"] == "host_broken"
    _host(chrome, list(lane.ALLOWED_ORIGINS))
    assert st()["state"] == "not_installed"
    p = _seen(tmp_path)
    assert oct(p.stat().st_mode & 0o777) == "0o600"
    s = st()
    assert s["state"] == "installed_not_connected" and "different Chrome profile" in s["text"]
    assert s["last_seen"]["extension_id"] == "nmdhnfjfpipnjbfbiligpbdnpfdkojjn" and s["last_seen"]["version"] == "0.2.2"
    _write_bridge(tmp_path)
    assert st()["state"] == "connected"
    assert set(lane.LANE_STATES) >= {"off", "host_missing", "host_outdated", "host_broken", "not_installed",
                                     "installed_not_connected", "connected"}


def test_seen_from_some_other_extension_is_not_proof_ours_is_installed(tmp_path):
    chrome = tmp_path / "Chrome"
    _host(chrome, list(lane.ALLOWED_ORIGINS))
    _seen(tmp_path, origin="chrome-extension://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/")
    assert lane.lane_status(str(tmp_path), {"chrome_extension": {"enabled": True}},
                            browser_dir=str(chrome))["state"] == "not_installed"


# ---- install --------------------------------------------------------------------------------

def test_extension_id_is_the_one_its_manifest_key_produces():
    manifest = json.loads((REPO / "extensions" / "chrome" / "manifest.json").read_text())
    digest = hashlib.sha256(base64.b64decode(manifest["key"])).hexdigest()[:32]
    assert "".join(chr(ord("a") + int(c, 16)) for c in digest) == lane.EXTENSION_ID


def test_manifest_asks_only_for_the_permissions_it_uses():
    manifest = json.loads((REPO / "extensions" / "chrome" / "manifest.json").read_text())
    assert manifest["manifest_version"] == 3
    assert sorted(manifest["permissions"]) == ["debugger", "nativeMessaging", "storage", "tabGroups"]
    assert "host_permissions" not in manifest and "content_scripts" not in manifest


def test_install_writes_one_manifest_beside_the_profiles_and_nothing_inside_them(tmp_path):
    browser_dir = tmp_path / "Chrome"
    (browser_dir / "Default").mkdir(parents=True)
    (browser_dir / "Default" / "Preferences").write_text("{}")
    manifest, launcher = lane.install_native_host(str(browser_dir), hermes_home=str(tmp_path / "hh"), python="/usr/bin/python3")
    assert manifest == browser_dir / "NativeMessagingHosts" / "app.memoe.chrome_bridge.json"
    data = json.loads(manifest.read_text())
    # Both: the store build is what people install, the unpacked build is what a developer loads.
    assert data["allowed_origins"] == ["chrome-extension://nmdhnfjfpipnjbfbiligpbdnpfdkojjn/",
                                       "chrome-extension://ljblhmlmgflmbffbfelamefleikodmjh/"] and data["type"] == "stdio"
    assert data["path"] == str(launcher) and os.access(launcher, os.X_OK)
    assert oct(launcher.stat().st_mode & 0o777) == "0o700"
    assert sorted(p.name for p in browser_dir.iterdir()) == ["Default", "NativeMessagingHosts"]
    assert (browser_dir / "Default" / "Preferences").read_text() == "{}"
    assert "unset PYTHONPATH" in launcher.read_text() and "browser_chrome_bridge.py" in launcher.read_text()


# ---- tool mapping: what browser_exec hands the CLI ---------------------------------------------

@pytest.fixture()
def cli(monkeypatch):
    calls = {"route": 0}

    def fake_run(cmd, code, env, timeout):
        calls.update(cmd=cmd, code=code, env=dict(env))
        return subprocess.CompletedProcess(cmd, 0, calls.get("stdout", "ok\n"), "")

    def fake_route(env, session, task_id, local, **_kw):
        calls["route"] += 1
        return None

    monkeypatch.setattr(bu, "_find_cli", lambda: ["browser-use"])
    monkeypatch.setattr(bu, "_run_cli_killing_process_group", fake_run)
    monkeypatch.setattr(bu, "_route_backend", fake_route)
    monkeypatch.setattr(bu, "_attach_vault_supervisor", lambda env, task_id: None)
    monkeypatch.setattr(bu, "_workspace_dir", lambda task_id: None)
    monkeypatch.setattr(bu, "_read_browser_cfg", lambda: {"chrome_extension": {"enabled": True}})
    return calls


def test_where_chrome_points_the_harness_at_the_bridge_and_nowhere_else(tmp_path, cli):
    _write_bridge(tmp_path)
    out = json.loads(bu.browser_exec('new_tab("https://example.com")\nprint(page_info())', session="s1",
                                     task_id="t", where="chrome"))
    env = cli["env"]
    assert out["success"] and out["lane"] == "chrome"
    assert env["BU_CDP_WS"] == "ws://127.0.0.1:5555/devtools/browser/abc"
    assert env["BU_NAME"] == "chrome-s1"                  # its own daemon, never the own-browser one
    assert "BU_CDP_URL" not in env and "BU_BROWSER_ID" not in env
    assert cli["route"] == 0                              # the own-browser backend was never resolved
    assert "_hermes_ensure_own_tab" not in cli["code"]    # the relay's dedicated tab replaces the preamble


@pytest.mark.parametrize("where, recorded", [("chrome", []), ("own", ["T-1"])])
def test_only_moes_own_browser_moves_the_vaults_driven_tab(where, recorded, tmp_path, cli, monkeypatch):
    """The Chrome lane carries BU_CDP_WS too; recording its tab would re-point a later browser_vault fill."""
    from browser import supervisor as browser_supervisor
    _write_bridge(tmp_path)
    seen = []

    class Sup:
        def set_driven_target(self, target):
            seen.append(target)

    def route(env, *a, **kw):
        env["BU_CDP_WS"] = "ws://127.0.0.1:1/devtools/browser/own"

    monkeypatch.setattr(bu, "_route_backend", route)
    monkeypatch.setattr(browser_supervisor, "SUPERVISOR_REGISTRY", type("R", (), {"get": lambda self, t: Sup()})())
    monkeypatch.setattr(bu, "harness_current_target", lambda env: "T-1")
    assert json.loads(bu.browser_exec("print(1)", task_id="t", where=where))["lane"] == where
    assert cli["env"]["BU_CDP_WS"]
    assert seen == recorded


def test_where_chrome_without_the_extension_fails_closed_with_a_fix_code(cli):
    out = json.loads(bu.browser_exec('print(page_info())', task_id="t", where="chrome"))
    assert out["code"] == "browser_extension_missing" and out["owner"] == "app" and out["pane"] is None
    assert out["subject"] == "Memoe extension for Google Chrome" and out["retry"] is True
    assert out["extension_id"] == "nmdhnfjfpipnjbfbiligpbdnpfdkojjn" and out["native_host"] == "app.memoe.chrome_bridge"
    assert out["extension_ids"] == ["nmdhnfjfpipnjbfbiligpbdnpfdkojjn", "ljblhmlmgflmbffbfelamefleikodmjh"]
    assert out["lane_status"]["state"] == "host_missing"  # the scratch Chrome has no host manifest
    assert out["lane_status"]["text"] in out["error"]     # the why is in the words Moe reads, too
    assert "cmd" not in cli and cli["route"] == 0         # nothing ran anywhere


def test_where_chrome_with_the_lane_off_runs_nothing(monkeypatch, tmp_path, cli):
    _write_bridge(tmp_path)
    monkeypatch.setattr(bu, "_read_browser_cfg", lambda: {})
    out = json.loads(bu.browser_exec('print(1)', task_id="t", where="chrome"))
    assert "error" in out and "cmd" not in cli


def test_invalid_where_is_rejected(cli):
    assert "Invalid where" in json.loads(bu.browser_exec('print(1)', task_id="t", where="firefox"))["error"]


def test_a_bot_wall_in_the_own_lane_teaches_the_router_only_the_host_that_served_it(tmp_path, cli):
    _write_bridge(tmp_path)
    cli["stdout"] = SKYSCANNER_PX.replace("www.skyscanner.com", "www.skyscanner.co.il")
    code = 'new_tab("https://www.skyscanner.co.il/transport/flights/")\nfetch_other("https://api.innocent.example/")'
    out = json.loads(bu.browser_exec(code, task_id="t", where="own"))
    assert out["lane"] == "own" and out["blocked_by"] == "perimeterx" and 'where="chrome"' in out["hint"]
    assert cli["route"] == 1
    assert lane.learned_blocking_hosts() == ["www.skyscanner.co.il"]   # not api.innocent.example from the code
    assert choose("", 'goto_url("https://www.skyscanner.co.il/")') == "chrome"


@pytest.mark.parametrize("stdout", [
    "{'url': 'https://blog.example/post', 'title': 'How reCAPTCHA works'}\nverify you are human, unusual traffic, akamai",
    "{'url': 'https://news.example/', 'title': 'News'}\nAre you a robot? A quiz.",
])
def test_words_on_a_normal_page_hint_but_never_teach(tmp_path, cli, stdout):
    _write_bridge(tmp_path)
    cli["stdout"] = stdout
    out = json.loads(bu.browser_exec('new_tab("https://blog.example/post")', task_id="t", where="own"))
    assert out.get("blocked_by")          # a hint for the model is fine
    assert lane.learned_blocking_hosts() == []


@pytest.mark.parametrize("text,wall", [
    (SKYSCANNER_PX, ("perimeterx", "www.skyscanner.com")),
    (PRODUCTHUNT_CF, ("cloudflare", "www.producthunt.com")),
    ("{'url': 'https://shop.example/', 'title': 'Access Denied'}\nReference #18.abc", ("akamai", "shop.example")),
    ('{"url":"https://a.example/?__cf_chl_tk=x","title":"a"}', ("cloudflare", "a.example")),
    (SANNYSOFT_OK, None), (TRIP_OK, None),
    ("see https://www.skyscanner.com/sttc/px/captcha-v2/ in the docs", None),  # no page_info: not the page itself
])
def test_wall_host_is_signature_grade(text, wall):
    assert lane.wall_host(text) == wall


def test_no_person_present_explicit_chrome_is_refused_and_the_block_is_reported(monkeypatch, tmp_path, cli):
    _write_bridge(tmp_path)
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t1")
    out = json.loads(bu.browser_exec('print(1)', task_id="t", where="chrome"))
    assert "not the person's own live turn" in out["error"] and "cmd" not in cli
    cli["stdout"] = SKYSCANNER_PX
    out = json.loads(bu.browser_exec('new_tab("https://www.skyscanner.com/")', task_id="t"))
    assert out["lane"] == "own" and out["blocked_by"] == "perimeterx" and "Report the block" in out["hint"]


def test_auto_routing_reaches_the_bridge_for_a_known_blocker(tmp_path, cli):
    _write_bridge(tmp_path)
    out = json.loads(bu.browser_exec('new_tab("https://x.com/explore")', task_id="t"))
    assert out["lane"] == "chrome" and "x.com" in out["lane_reason"]
    assert cli["env"]["BU_CDP_WS"].startswith("ws://127.0.0.1:")


def test_where_is_in_the_schema_whether_the_lane_is_on_or_off(monkeypatch):
    # The schema is baked in when a session starts and nothing rebuilds it when the person connects the
    # extension mid-session: a where that appeared only with the lane on stayed missing for that session.
    monkeypatch.setattr(bu, "_real_profile_consented", lambda: False)
    monkeypatch.setattr(bu, "_description_header", lambda: "")
    schemas = []
    for cfg in ({}, {"chrome_extension": {"enabled": True}}):
        monkeypatch.setattr(bu, "_read_browser_cfg", lambda cfg=cfg: cfg)
        params = bu._dynamic_schema_overrides().get("parameters") or bu.BROWSER_EXEC_SCHEMA["parameters"]
        assert params["properties"]["where"]["enum"] == ["own", "chrome"]
        schemas.append(json.dumps(bu._dynamic_schema_overrides(), sort_keys=True))
    assert schemas[0] == schemas[1]  # byte-stable: toggling the lane never changes the tool list


def test_where_chrome_with_the_lane_off_says_how_to_turn_it_on(monkeypatch, cli):
    monkeypatch.setattr(bu, "_read_browser_cfg", lambda: {})
    out = json.loads(bu.browser_exec('print(1)', task_id="t", where="chrome"))
    assert "turned off" in out["error"] and "Connections" in out["error"] and out["lane_status"]["state"] == "off"
    assert "cmd" not in cli


# ---- several profiles, several browsers -------------------------------------------------------

def _write_host_bridge(tmp_path, pid, started, browser="chrome", profile=None):
    d = tmp_path / "chrome-bridge"
    d.mkdir(exist_ok=True)
    data = {"ws_url": f"ws://127.0.0.1:{5000 + started}/devtools/browser/t{started}", "pid": pid,
            "extension_origin": f"chrome-extension://{lane.STORE_EXTENSION_ID}/", "started_at": started,
            "browser": browser, "extension": {"version": "0.2.3"}}
    if profile:
        data["profile"] = profile
    p = d / f"bridge-{pid}.json"
    p.write_text(json.dumps(data))
    os.chmod(p, 0o600)
    return p


@pytest.fixture()
def two_live_pids():
    procs = [subprocess.Popen(["sleep", "60"]) for _ in range(2)]
    yield [p.pid for p in procs]
    for p in procs:
        p.kill()
        p.wait()


def test_with_two_profiles_connected_the_preferred_one_wins_else_the_newest(tmp_path, two_live_pids):
    a, b = two_live_pids
    _write_host_bridge(tmp_path, a, 1, profile={"dir": "Default", "name": "Personal"})
    _write_host_bridge(tmp_path, b, 2, browser="brave")
    assert [x["pid"] for x in lane.read_bridges()] == [b, a]                     # newest first
    assert lane.read_bridge()["pid"] == b
    assert lane.read_bridge(prefer="chrome:Default")["pid"] == a
    assert lane.read_bridge(browser_cfg={"chrome_extension": {"profile": "chrome"}})["pid"] == a
    assert lane.read_bridge(prefer="edge")["pid"] == b                           # not connected: newest
    st = lane.status(str(tmp_path), {"chrome_extension": {"enabled": True, "profile": "chrome:Default"}})
    assert st["connected"] and st["active_profile"] == "chrome:Default"
    assert [(p["key"], p["browser_name"], p["profile"]) for p in st["profiles"]] == [
        ("brave", "Brave", None), ("chrome:Default", "Google Chrome", "Personal")]
    assert all("ws_url" not in json.dumps(p) for p in st["profiles"])            # never the socket's secret
    ls = lane.lane_status(str(tmp_path), {"chrome_extension": {"enabled": True}})
    assert ls["state"] == "connected" and "2 browser profiles" in ls["text"]


def test_a_legacy_bridge_still_counts_but_not_twice(tmp_path, two_live_pids):
    a, b = two_live_pids
    _write_bridge(tmp_path, pid=a)
    assert [x["pid"] for x in lane.read_bridges()] == [a]
    _write_host_bridge(tmp_path, a, 5)
    assert [x["pid"] for x in lane.read_bridges()] == [a]


def test_install_all_writes_a_host_for_every_installed_chromium_browser_and_creates_none(tmp_path):
    (tmp_path / "Chrome").mkdir()
    (tmp_path / "browsers" / "brave").mkdir(parents=True)
    hosts = lane.install_all_hosts(hermes_home=str(tmp_path / "hh"), python="/usr/bin/python3")
    assert [h["browser"] for h in hosts] == ["chrome", "brave"]
    assert not (tmp_path / "browsers" / "edge").exists()                       # never made a browser's folder
    brave = json.loads((tmp_path / "browsers" / "brave" / "NativeMessagingHosts" / "app.memoe.chrome_bridge.json").read_text())
    launcher = Path(brave["path"])
    assert launcher.name == "memoe-chrome-host-brave" and "--browser 'brave'" in launcher.read_text()
    chrome = json.loads((tmp_path / "Chrome" / "NativeMessagingHosts" / "app.memoe.chrome_bridge.json").read_text())
    assert Path(chrome["path"]).name == "memoe-chrome-host"                    # the name every install wrote
    st = lane.host_statuses()
    assert set(st) == {"chrome", "brave"} and all(h["present"] for h in st.values())


def test_lane_status_finds_a_host_in_any_installed_browser(tmp_path):
    brave = tmp_path / "browsers" / "brave"
    brave.mkdir(parents=True)
    on = {"chrome_extension": {"enabled": True}}
    assert lane.lane_status(str(tmp_path), on)["state"] == "host_missing"
    _host(brave, list(lane.ALLOWED_ORIGINS))
    assert lane.lane_status(str(tmp_path), on)["state"] == "not_installed"     # host is fine; nothing seen yet


# ---- Moe's own browser could not start ------------------------------------------------------------

def _own_fails(monkeypatch, cli, msg="Moe's browser is still downloading"):
    def fail_route(env, session, task_id, local, **_kw):
        cli["route"] += 1
        env["BU_CDP_URL"] = "http://127.0.0.1:9/half-made"   # whatever a failed route left behind
        return msg
    monkeypatch.setattr(bu, "_route_backend", fail_route)


def test_own_browser_that_cannot_start_falls_back_to_the_connected_chrome(monkeypatch, tmp_path, cli):
    _write_bridge(tmp_path)
    _own_fails(monkeypatch, cli)
    out = json.loads(bu.browser_exec('new_tab("https://example.com/account")', session="s", task_id="t"))
    assert out["success"] and out["lane"] == "chrome" and "could not start" in out["lane_reason"]
    assert cli["env"]["BU_CDP_WS"].startswith("ws://127.0.0.1:5555") and "BU_CDP_URL" not in cli["env"]
    assert cli["env"]["BU_NAME"] == "chrome-s"


def test_explicit_own_or_no_person_never_falls_back_but_says_so(monkeypatch, tmp_path, cli):
    _write_bridge(tmp_path)
    _own_fails(monkeypatch, cli)
    out = json.loads(bu.browser_exec('new_tab("https://example.com/")', task_id="t", where="own"))
    assert "still downloading" in out["error"] and 'where="chrome"' in out["hint"] and "cmd" not in cli
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t1")
    out = json.loads(bu.browser_exec('new_tab("https://example.com/")', task_id="t"))
    assert "error" in out and "not used on its own" in out["hint"] and "cmd" not in cli


def test_own_browser_failure_without_the_extension_says_why_chrome_is_not_there(monkeypatch, cli):
    _own_fails(monkeypatch, cli)
    out = json.loads(bu.browser_exec('new_tab("https://example.com/")', task_id="t"))
    assert "still downloading" in out["error"] and "not connected either" in out["hint"] and "cmd" not in cli


def test_file_access_on_is_a_warning_for_the_app():
    assert lane.bridge_warnings({"extension": {"fileAccess": False}}) == []
    assert [w["code"] for w in lane.bridge_warnings({"extension": {"fileAccess": True}})] == ["file_access_on"]


@pytest.mark.parametrize("platform", ["email", "sms", "relay", "homeassistant", "wecom_callback", "brand_new_platform"])
def test_unlisted_platforms_are_not_live(platform):
    bound = _bind(platform, "", "")
    try:
        p = lane.local_turn_presence()
        assert p["live"] is False, p
        assert choose("", 'new_tab("https://x.com/explore")') == "own"
    finally:
        _unbind(bound)


def _presence_in_child(detached: bool):
    """Run a child exactly as delegate_task does: a copy_context() thread inside delegated_child_context,
    under the detached runner for background units."""
    import contextvars
    import threading
    from agent.delegation_context import delegated_child_context
    from tools import delegate_tool_dispatch as dispatch

    seen = {}

    def child():
        with delegated_child_context("child-1"):
            seen["p"] = lane.local_turn_presence()
            seen["lane"] = choose("", 'new_tab("https://x.com/explore")')

    def fake_execute(unit, honor_parent_interrupt=True):
        t = threading.Thread(target=contextvars.copy_context().run, args=(child,))
        t.start()
        t.join()
        return {}

    import types
    from agent.subagents import background as async_delegation

    def fake_registry(*, runner, **_kw):
        # The async registry runs the unit's runner later, on its own thread: whatever _dispatch_unit
        # wired in is what runs. Unwire _run_detached there and this child reads as the person's turn.
        t = threading.Thread(target=contextvars.copy_context().run, args=(runner,))
        t.start()
        t.join()
        return {"status": "dispatched"}

    unit = types.SimpleNamespace(children=[(0, {"goal": "g"}, object())], task_list=[{"goal": "g"}],
                                 context=None, top_role="leaf", creds={"model": "m"}, live_writers=[])
    orig, orig_reg = dispatch._execute_and_aggregate, async_delegation.dispatch_async_delegation_batch
    dispatch._execute_and_aggregate = fake_execute
    async_delegation.dispatch_async_delegation_batch = fake_registry
    try:
        if detached:
            dispatch._dispatch_unit(unit, "u1", "slot", {})   # the real background dispatch path
            assert seen, "the registry never ran the unit"
        else:
            fake_execute(object())              # the synchronous path: children joined inside the turn
    finally:
        dispatch._execute_and_aggregate = orig
        async_delegation.dispatch_async_delegation_batch = orig_reg
    return seen


def _bridge_agent():
    import contextvars
    import types
    agent = types.SimpleNamespace()
    agent._turn_context = contextvars.copy_context()   # snapshot of a person's live api_server turn
    return agent


def test_presence_through_the_bridge_is_live_only_while_the_turn_runs(monkeypatch):
    """The claude child outlives the turn; a native background subagent asking after it ended must not
    read the person's snapshot as live."""
    from agent import claude_code_runtime as rt
    from agent.transports.hermes_tool_bridge import TURN_PRESENCE_QUERY
    agent = _bridge_agent()
    dispatch = rt.make_tool_bridge_dispatch(agent)
    seen = {}

    def body(agent, **_kw):
        _kw["_on_locked"]()   # the real body calls this once it holds the turn lock
        seen["during"] = json.loads(dispatch(TURN_PRESENCE_QUERY, {}))
        return {}

    monkeypatch.setattr(rt, "_run_claude_code_turn_body", body)
    rt.run_claude_code_turn(agent, user_message="hi", original_user_message="hi", messages=[],
                            effective_task_id="t")
    assert seen["during"]["live"] is True
    after = json.loads(dispatch(TURN_PRESENCE_QUERY, {}))
    assert after == {"live": False, "why": "a turn that has already ended"}


def test_presence_through_the_bridge_fails_closed_when_the_turn_raised(monkeypatch):
    from agent import claude_code_runtime as rt
    from agent.transports.hermes_tool_bridge import TURN_PRESENCE_QUERY
    agent = _bridge_agent()

    def body(agent, **_kw):
        _kw["_on_locked"]()
        raise RuntimeError("child died")

    monkeypatch.setattr(rt, "_run_claude_code_turn_body", body)
    with pytest.raises(RuntimeError):
        rt.run_claude_code_turn(agent, user_message="hi", original_user_message="hi", messages=[],
                                effective_task_id="t")
    assert json.loads(rt.make_tool_bridge_dispatch(agent)(TURN_PRESENCE_QUERY, {}))["live"] is False


def test_presence_through_the_bridge_is_not_live_before_any_turn():
    from agent import claude_code_runtime as rt
    from agent.transports.hermes_tool_bridge import TURN_PRESENCE_QUERY
    assert json.loads(rt.make_tool_bridge_dispatch(_bridge_agent())(TURN_PRESENCE_QUERY, {}))["live"] is False


def test_a_detached_background_helper_is_not_live():
    seen = _presence_in_child(detached=True)
    assert seen["p"] == {"live": False, "why": "a background helper started earlier"}
    assert seen["lane"] == "own"


def test_a_synchronous_helper_of_a_live_turn_never_auto_routes_but_may_ask():
    seen = _presence_in_child(detached=False)
    assert seen["p"]["live"] is True and seen["p"]["auto"] is False
    assert seen["lane"] == "own"                          # no auto-routing from a helper
    assert lane.choose_lane("chrome", "print(1)", task_id="t", session="", browser_cfg=ON, connected=True,
                            presence=seen["p"])[0] == "chrome"


def test_explicit_chrome_from_a_synchronous_helper_runs(tmp_path, cli):
    from agent.delegation_context import delegated_child_context
    _write_bridge(tmp_path)
    with delegated_child_context("child-1"):
        out = json.loads(bu.browser_exec('print(1)', task_id="t", where="chrome"))
        auto = json.loads(bu.browser_exec('new_tab("https://x.com/explore")', task_id="t2"))
    assert out["lane"] == "chrome"
    assert auto["lane"] == "own"
