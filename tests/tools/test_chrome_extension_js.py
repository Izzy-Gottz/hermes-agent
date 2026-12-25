"""The extension's own guards, run for real: extensions/chrome/background.js under node, fake chrome.*.

tests/tools/chrome_extension_harness.js loads the shipped background.js into a VM with a fake
``chrome`` (one person's tab, ungrouped) and plays the native host. The mutation tests at the end
load a copy with a guard gutted and require the same harness to see the damage, so a harness that
cannot fail would be caught here.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
BACKGROUND = HERE.parents[1] / "extensions" / "chrome" / "background.js"
HARNESS = HERE / "chrome_extension_harness.js"


def _node():
    for cand in (shutil.which("node"), os.path.expanduser("~/.hermes/node/bin/node")):
        if cand and os.access(cand, os.X_OK):
            return cand
    return None


NODE = _node()
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")


def run(src: Path = BACKGROUND) -> dict:
    out = subprocess.run([NODE, str(HARNESS), str(src)], capture_output=True, text=True, timeout=60)
    report = json.loads(out.stdout or "{}")
    assert "crashed" not in report, report.get("crashed")
    return report


@pytest.fixture(scope="module")
def report():
    return run()


def test_the_persons_tab_is_refused_before_chrome_debugger_is_called(report):
    assert {k: v["error"] for k, v in report["foreign"].items()} == {"cdp": "not_owned", "attach": "not_owned", "close": "not_owned"}
    assert report["foreignDebuggerCalls"] == {"attach": 0, "send": 0}
    assert report["foreignStillOpen"] is True


def test_a_tab_dragged_out_of_the_group_is_the_persons_again(report):
    assert report["afterDragOut"]["error"] == "not_owned"
    assert report["create"]["result"]["tabId"] not in report["targets"]


def test_create_opens_only_http_https_about_blank(report):
    assert report["moeNavigate"] == [["Page.navigate", "https://example.com/"]]
    for url, r in report["createRefused"].items():
        assert r == {"error": "url_refused", "tabsMade": 0}, url


def test_every_command_rechecks_where_the_tab_is(report):
    assert report["moeRead"]["result"]["result"]["value"].endswith("https://example.com/")
    assert report["moeNavFile"]["error"] == "url_refused"
    # already on file: -> refused, nothing read, and the tab is NOT navigated away (a dragged-in
    # chrome:// tab is the person's to keep); Moe can still send it somewhere allowed
    assert report["moeOnFile"]["error"] == "url_refused"
    assert report["moeOnFileSends"] == []
    assert report["moeUrlAfter"] == "file:///etc/hosts"
    assert "result" in report["moeNavAway"] and "result" in report["moeReadAfterNavAway"]
    # the frame, not getTargets(), decides: an error page is refused even when the listing says http
    assert report["moeErrorPage"]["error"] == "url_refused"
    assert report["moeChromeErrorShown"]["error"] == "url_refused"
    # moved to chrome: while the command ran -> the result is withheld
    assert report["moeRace"]["error"] == "url_refused"


def test_moe_opens_its_group_in_the_persons_window_behind_their_tab(report):
    assert report["createWindows"] == []                              # never a window of its own
    assert report["windowsUpdated"] == []
    assert report["createdTab"] == [{"windowId": 10, "url": "about:blank", "active": False}]
    assert report["moeWindow"] == 10
    assert report["moeGroup"]["title"] == "Moe" and report["moeGroup"]["windowId"] == 10
    assert report["secondSameWindow"] is True
    assert report["activate"]["error"] == "unknown_op" and report["focusCallsAfterActivate"] == 0
    assert report["hello"]["result"]["fileAccess"] is False


def test_a_background_tab_is_told_to_act_as_if_in_front(report):
    # without this a hidden tab never answers a click (measured, Chrome for Testing, 2026-12-25)
    moe = report["create"]["result"]["tabId"]
    assert report["emulated"] == [{"tabId": moe, "params": {"enabled": True}}]


def test_the_group_is_followed_and_popups_and_incognito_are_never_used(report):
    assert report["followsGroup"] == {"window": 11, "sameGroup": True}
    assert report["incognitoFocused"] in (10, 11) and report["popupFocused"] in (10, 11)
    assert report["windowsOpenedSoFar"] == 0


def test_a_window_is_opened_only_when_the_profile_has_none(report):
    assert "result" in report["noWindow"]
    assert report["noWindowOpened"] == [{"url": "about:blank", "focused": False}]
    assert report["windowsUpdatedAtEnd"] == 0


def test_a_host_that_cannot_be_reached_is_shown_on_the_button_and_clears_when_it_answers(report):
    assert report["toolbarAfterHello"]["badge"] == ""                 # connected: nothing to see
    words = {"missing": "isn't set up for Chrome", "forbidden": "doesn't recognise this copy",
             "exited": "link for Chrome stopped"}
    for name, r in report["unreachable"].items():
        assert r["badge"] == "!" and r["color"] == "#C62828", name
        assert r["title"].startswith("Moe can't reach Memoe") and words[name] in r["title"], (name, r["title"])
        assert "Connections" in r["title"] or "reopen Memoe" in r["title"], name
        assert r["stored"], name                                     # the reason is kept, not swallowed
        assert r["retriedOnClick"] == 1, name                        # the button tries again at once
        assert r["after"] == {"badge": "", "color": "#C62828", "title": "Moe works in the Moe tab group",
                              "stored": None}, name


@pytest.mark.parametrize("anchor,gutted,expect", [
    ("async function requireOwned(tabId) {\n", "async function requireOwned(tabId) {\n  return;\n",
     lambda r: r["foreign"]["cdp"].get("error") is None and r["foreignDebuggerCalls"]["send"] > 0),
    ("function urlAllowed(url) {\n", "function urlAllowed(url) {\n  return true;\n",
     lambda r: r["createRefused"]["file:///etc/hosts"]["error"] is None),
    ("active: false });", "active: true });",
     lambda r: r["createdTab"][0]["active"] is True),
    ('await chrome.debugger.sendCommand({ tabId }, "Emulation.setFocusEmulationEnabled", { enabled: true });', "",
     lambda r: r["emulated"] == []),
    ("function showUnreachable(message) {\n", "function showUnreachable(message) {\n  return;\n",
     lambda r: r["unreachable"]["missing"]["badge"] != "!"),
])
def test_the_harness_goes_red_when_a_guard_is_gutted(tmp_path, anchor, gutted, expect):
    src = BACKGROUND.read_text()
    assert anchor in src
    mutant = tmp_path / "background.js"
    mutant.write_text(src.replace(anchor, gutted, 1))
    assert expect(run(mutant))
