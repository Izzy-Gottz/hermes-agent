"""(fork) ``/debug`` in a chat sends nothing unless asked, and asked it sends no content.

The real handler and the real summary run over marked log files; the uploader only records."""

import json
import socket

import pytest

from gateway.config import Platform
from tests.gateway.test_local_debug_never_uploads import _event, _runner

_KINDS = ("MESSAGE", "REPLY", "TOOLARGS", "GOAL", "CONTEXT", "RESULT", "LOGFILE", "SECRETNAME")
_MARKS = tuple(f"{kind}mark7f3a" for kind in _KINDS)
_LOGS = ("agent", "errors", "gateway", "gui", "desktop", "update", "handoff")


@pytest.fixture
def home(monkeypatch):
    from hermes_cli.logs import LOG_FILES
    from hermes_constants import get_hermes_home
    home = get_hermes_home()
    (home / "logs").mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(json.dumps({
        "toolsets": ["terminal", "SECRETNAMEmark7f3a"], "SECRETNAMEmark7f3a": 1,
        "terminal": {"cwd": "/Users/SECRETNAMEmark7f3a"},
        "mcp_servers": {"SECRETNAMEmark7f3a": {"command": "SECRETNAMEmark7f3a"}}}), encoding="utf-8")
    lines = []
    for mark in _MARKS:
        # As message text, and in each place the summary mines: logger, exception class, traceback tail, status.
        lines += [f"2026-11-29 10:00:00,000 INFO gateway.run: msg={mark}",
                  f"2026-11-29 10:00:00,000 WARNING [{mark}] agent.message_sanitization: (was: {{\"goal\": \"{mark}\"}})",
                  f"2026-11-29 10:00:00,000 ERROR {mark}.child: failed with {mark}Error HTTP 429",
                  f"2026-11-29 10:00:00,000 ERROR agent.{mark}: {mark}", f"agent.{mark}.{mark}Error: {mark}",
                  f"{mark.capitalize()}Error: {mark}"]
    for name in _LOGS:
        (home / "logs" / LOG_FILES.get(name, f"{name}.log")).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return home


@pytest.fixture
def sent(monkeypatch):
    """What each way off this machine was handed. No socket may connect."""
    sent = {"paste": [], "nous": [], "sweep": [], "delete": [], "socket": []}

    def record(way, answer=None):
        return lambda *args, **kwargs: sent[way].append((args, kwargs)) or answer

    def connect(*args, **kwargs):
        sent["socket"].append(args)
        raise OSError("no network in this test")

    monkeypatch.setattr("hermes_cli.debug.upload_to_pastebin", record("paste", "https://paste.invalid/x"))
    monkeypatch.setattr("hermes_cli.diagnostics_upload.share_to_nous", record("nous"))
    monkeypatch.setattr("hermes_cli.debug._best_effort_sweep_expired_pastes", record("sweep"))
    monkeypatch.setattr("hermes_cli.debug._schedule_auto_delete", record("delete"))
    for name in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, connect)
    return sent


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", [Platform.SLACK, Platform.TELEGRAM])
@pytest.mark.parametrize("text", ["/debug", "/debug local", "/debug nous upload", "/debug do not upload",
                                  "/debug local upload", "/debug MESSAGEmark7f3a"])
async def test_nothing_leaves_unless_the_upload_is_asked_for(home, sent, platform, text):
    reply = await _runner()._handle_debug_command(_event(platform, text))
    assert not any(sent.values()), sent
    assert reply and not any(mark in reply for mark in _MARKS)


@pytest.mark.asyncio
async def test_an_asked_for_upload_carries_counts_and_names_but_no_content(home, sent):
    reply = await _runner()._handle_debug_command(_event(Platform.SLACK, "/debug upload"))
    (args, kwargs), = sent["paste"]
    report = args[0]
    assert kwargs == {} and len(args) == 1 and not sent["nous"] and not sent["socket"]
    assert "WARNING" in report and "agent.message_sanitization" in report and "429" in report  # the logs were read
    for text in (report, reply):
        assert not [mark for mark in _MARKS if mark.lower() in text.lower()], text
        assert str(home) not in text
