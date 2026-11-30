"""(fork) A host that signs Hermes in itself sets ``HERMES_CLAUDE_CODE_CREDENTIALS=0`` and
``HERMES_CODEX_CLI_CREDENTIALS=0``: the person's own CLI logins are never read, refreshed or written. Their
refresh tokens are single-use, so spending one signs the person out of their own tools."""

import base64
import json
import time

import pytest


def _jwt(exp):
    def part(d):
        return base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode()
    return f"{part({'alg': 'none'})}.{part({'exp': int(exp)})}.sig"


@pytest.fixture
def claude_login(monkeypatch):
    from agent import anthropic_credentials as creds
    record = {"accessToken": "theirs", "refreshToken": "single-use", "expiresAt": (time.time() + 3600) * 1000}
    reads = []
    monkeypatch.setattr(creds, "_read_claude_code_credentials_from_keychain", lambda: reads.append("k") or None)
    monkeypatch.setattr(creds, "_read_claude_code_credentials_from_file", lambda: reads.append("f") or dict(record))
    monkeypatch.setattr("agent.credential_sources.adopt_external_logins_enabled", lambda: True)
    return creds, reads


@pytest.mark.parametrize("value, read", [(None, True), ("1", True), ("0", False), ("off", False)])
def test_the_claude_code_login_is_read_only_without_the_gate(claude_login, monkeypatch, value, read):
    creds, reads = claude_login
    monkeypatch.delenv("HERMES_CLAUDE_CODE_CREDENTIALS", raising=False)
    if value is not None:
        monkeypatch.setenv("HERMES_CLAUDE_CODE_CREDENTIALS", value)
    got = creds.read_claude_code_credentials()
    assert (bool(got), bool(reads)) == (read, read)


def test_the_claude_code_login_is_neither_refreshed_nor_written(claude_login, monkeypatch, tmp_path):
    creds, reads = claude_login
    path = tmp_path / ".credentials.json"
    monkeypatch.setattr(creds, "claude_code_credentials_path", lambda: path)
    monkeypatch.setenv("HERMES_CLAUDE_CODE_CREDENTIALS", "0")
    assert creds._refresh_oauth_token({"refreshToken": "single-use"}) is None
    creds._write_claude_code_credentials("new", "new-refresh", 1)
    assert reads == [] and not path.exists()
    monkeypatch.setenv("HERMES_CLAUDE_CODE_CREDENTIALS", "1")
    creds._write_claude_code_credentials("new", "new-refresh", 1)
    assert path.exists()  # the control: the writer works


@pytest.mark.parametrize("value, read", [(None, True), ("1", True), ("0", False), ("no", False)])
def test_the_codex_login_is_adopted_only_without_the_gate(monkeypatch, tmp_path, value, read):
    from hermes_cli.auth_codex import _import_codex_cli_tokens
    (tmp_path / "auth.json").write_text(json.dumps(
        {"tokens": {"access_token": _jwt(time.time() + 86400), "refresh_token": "single-use"}}))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_CODEX_CLI_CREDENTIALS", raising=False)
    if value is not None:
        monkeypatch.setenv("HERMES_CODEX_CLI_CREDENTIALS", value)
    assert bool(_import_codex_cli_tokens()) is read


def test_the_ticker_is_stale_only_after_three_missed_ticks(monkeypatch):
    from cron import jobs
    from hermes_cli.cron import _ticker_stale_after_seconds
    monkeypatch.setattr(jobs, "TICKER_INTERVAL_SECONDS", 10)
    assert _ticker_stale_after_seconds() == 50


@pytest.mark.parametrize("in_store", [False, True])
def test_an_installed_driver_app_is_used_and_not_counted_as_the_stores(monkeypatch, in_store):
    """A Mac already granted permissions to /Applications/CuaDriver.app: it is found, and not taken for PM's copy."""
    from types import SimpleNamespace

    import pm
    from hermes_cli.tools_config_cua import _pm_selects_cua_driver
    from tools.computer_use import cua_backend_driver as driver
    monkeypatch.setattr(driver.sys, "platform", "darwin")
    assert "/Applications/CuaDriver.app/Contents/MacOS/cua-driver" in driver._external_cua_driver_candidates()
    monkeypatch.setattr(pm, "installed_package",
                        lambda name: SimpleNamespace(binary="/store/cua-driver") if in_store else None)
    assert _pm_selects_cua_driver() is in_store
