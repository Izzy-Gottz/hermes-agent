"""Tests for ClaudeCodeSession — drive turns through a fake ``claude`` binary.

The fake (``fake_claude_cli.py``) is a real subprocess speaking stream-json
over real pipes, so these tests cover the parts that a mocked client cannot:
the warm-up-before-init handshake, reader-thread EOF/identity handling,
post-result draining, interrupt via the control channel, and retirement on
an unexpected exit.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import queue
import stat
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.transports import claude_code_session as session_mod
from agent.transports import claude_code_session as ccs
from agent.transports.claude_code_session import _IMAGE_PLACEHOLDER, _coerce_input_blocks, _coerce_input_text
from agent.transports.claude_code_session import (
    _wire_names,
    DEFAULT_DENY_RULES,
    GATED_HERMES_TOOLS,
    NATIVE_OS_TOOLS,
    SETTINGS_MARKER_KEY,
    ClaudeCodeSession,
    build_child_env,
    ensure_settings_file,
    hermes_tool_name,
    mcp_server_credentials,
    resolve_oauth_token,
    resolve_permission,
    resume_transcript_exists,
    write_mcp_config,
)
from agent.transports.hermes_tools_mcp_server import (
    CLAUDE_CODE_OS_TOOLS,
    CLAUDE_CODE_PROFILE,
    PROFILE_ENV,
    SCRUB_ENV,
)

#: The native tools the #98533 reviewer required to be denied in normal modes.
_REVIEWER_NATIVE_SET = (
    "Bash", "Write", "Edit", "MultiEdit", "NotebookEdit", "Task", "WebFetch",
    "WebSearch",
)

_FAKE = Path(__file__).with_name("fake_claude_cli.py")


@pytest.fixture(autouse=True)
def _isolated_hermes_home(tmp_path: Path, monkeypatch):
    """Every session in these tests gets a scratch HERMES_HOME (so the
    Hermes-owned CLAUDE_CONFIG_DIR lands under tmp) and a fake setup-token."""
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "fake-setup-token")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-must-not-leak")
    return home


@pytest.fixture
def fake_claude(tmp_path: Path):
    """Return (claude_bin, record_path): a wrapper script + where the fake
    dumps its argv/env."""
    record = tmp_path / "record.json"
    wrapper = tmp_path / "claude"
    wrapper.write_text(
        "#!/bin/sh\n"
        f"export FAKE_CLAUDE_RECORD={json.dumps(str(record))}\n"
        f"exec {json.dumps(sys.executable)} {json.dumps(str(_FAKE))} \"$@\"\n"
    )
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)
    return str(wrapper), record


def _session(fake_claude, **kwargs) -> ClaudeCodeSession:
    claude_bin, _ = fake_claude
    events: list[dict] = []
    kwargs.setdefault("on_event", events.append)
    kwargs.setdefault("expose_hermes_tools", False)
    kwargs.setdefault("startup_timeout", 20.0)
    session = ClaudeCodeSession(claude_bin=claude_bin, **kwargs)
    session._test_events = events  # type: ignore[attr-defined]
    return session


class TestStaticHelpers:
    def test_child_env_strips_api_keys_and_guarantees_identity(self):
        env = build_child_env(
            {"ANTHROPIC_API_KEY": "sk-ant-should-not-leak", "ANTHROPIC_AUTH_TOKEN": "x",
             "OPENAI_API_KEY": "sk-openai", "FIRECRAWL_API_KEY": "fc", "PATH": "/usr/bin"},
            config_dir="/cfg",
        )
        assert "ANTHROPIC_API_KEY" not in env
        assert "ANTHROPIC_AUTH_TOKEN" not in env
        # Tier-2 provider/tool credentials are stripped from the CLI too: the
        # MCP server gets them through the mcp-config env block instead.
        assert "OPENAI_API_KEY" not in env and "FIRECRAWL_API_KEY" not in env
        assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "fake-setup-token"
        assert env["CLAUDE_CONFIG_DIR"] == "/cfg"
        assert env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1"
        assert env["USER"] and env["LOGNAME"] == env["USER"]
        assert env["HOME"]

    @pytest.mark.parametrize(
        "mode, expected_mode, legacy_allow",
        [
            ("auto", "acceptEdits", "Bash"),
            ("approval-required", "default", "Read"),
            ("unrestricted", "bypassPermissions", None),
            ("yolo", "bypassPermissions", None),
            (None, "acceptEdits", "Bash"),
        ],
    )
    def test_permission_mapping(self, mode, expected_mode, legacy_allow):
        got_mode, allowed, disallowed = resolve_permission(mode)
        assert got_mode == expected_mode
        # Invariant: no mode pre-authorises a native OS-level tool by default.
        assert not set(allowed) & set(NATIVE_OS_TOOLS)
        assert set(_REVIEWER_NATIVE_SET) <= set(disallowed)
        # The pre-#98533 allowlist is only reachable through the opt-in.
        got_mode2, allowed2, disallowed2 = resolve_permission(mode, native_tools=True)
        assert got_mode2 == expected_mode and disallowed2 == ()
        if legacy_allow:
            assert legacy_allow in allowed2

    def test_unknown_security_mode_fails_closed(self):
        got_mode, allowed, disallowed = resolve_permission("garbage")
        assert got_mode == "default"  # approval-required mapping, never auto/bypass
        assert "Bash" not in allowed and "Write" not in allowed
        assert "Bash" in disallowed

    def test_oauth_token_is_required(self, monkeypatch):
        monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
        with pytest.raises(RuntimeError, match="claude setup-token"):
            resolve_oauth_token()
        monkeypatch.setenv("MY_TOKEN", "abc")
        assert resolve_oauth_token("MY_TOKEN") == "abc"

    def test_settings_file_written_once_with_default_deny_list(self, tmp_path):
        path = str(tmp_path / "cc" / "settings.json")
        ensure_settings_file(path)
        data = json.loads(Path(path).read_text())
        # The rules are written as the CHILD names the tool. Everything this
        # runtime serves arrives over the hermes-tools MCP server, so a rule
        # spelled `mcp__claude_ai_Gmail__send_message` matched nothing on the
        # wire — the deny list was decorative until this prefix was added.
        deny = data["permissions"]["deny"]
        assert deny == _wire_names(list(DEFAULT_DENY_RULES))
        assert "Bash(git push *)" in deny
        assert "mcp__hermes-tools__mcp__claude_ai_Gmail__send_message" in deny
        assert not any(r.startswith("mcp__") and not r.startswith("mcp__hermes-tools__")
                       for r in deny)
        assert SETTINGS_MARKER_KEY in data
        # User edits survive: a second call with different rules is a no-op.
        Path(path).write_text('{"permissions": {"deny": ["Bash(custom *)"]}}')
        ensure_settings_file(path, ["Bash(other *)"])
        assert json.loads(Path(path).read_text())["permissions"]["deny"] == ["Bash(custom *)"]

    def test_resume_transcript_lookup(self, tmp_path):
        cfg = tmp_path / "cfg"
        sid = "11111111-2222-4333-8444-555555555555"
        assert resume_transcript_exists(str(cfg), sid) is False
        (cfg / "projects" / "-some-cwd").mkdir(parents=True)
        (cfg / "projects" / "-some-cwd" / f"{sid}.jsonl").write_text("{}\n")
        assert resume_transcript_exists(str(cfg), sid) is True

    def test_approval_required_never_preapproves_bash(self):
        _, allowed, _ = resolve_permission("approval-required")
        assert "Bash" not in allowed and "Write" not in allowed
        _, allowed, _ = resolve_permission("approval-required", native_tools=True)
        assert "Bash" not in allowed and "Write" not in allowed

    def test_hermes_tool_name_strips_mcp_prefix(self):
        assert hermes_tool_name("mcp__hermes-tools__web_search") == "web_search"
        assert hermes_tool_name("Bash") == "Bash"

    def test_mcp_config_launches_hermes_tools_server(self, tmp_path, monkeypatch):
        monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-secret")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
        path = write_mcp_config(directory=str(tmp_path))
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
        payload = json.loads(Path(path).read_text())
        server = payload["mcpServers"]["hermes-tools"]
        assert server["command"] == sys.executable
        assert server["args"] == ["-m", "agent.transports.hermes_tools_mcp_server"]
        # The CLI defers every MCP tool by default, at any size. This server is
        # the assistant's own hands, not a catalogue: exempt at the server level
        # here and per tool in hermes_tools_mcp_server (ALWAYS_LOAD_META).
        assert server["alwaysLoad"] is True
        env = server["env"]
        # The server runs the claude-code profile (terminal/file tools on).
        assert env[PROFILE_ENV] == CLAUDE_CODE_PROFILE
        # Tool credentials the CLI no longer inherits reach the server here.
        assert env["FIRECRAWL_API_KEY"] == "fc-secret"
        assert env["OPENAI_API_KEY"] == "sk-openai"
        # The CLI credential is blanked and scrubbed, never forwarded.
        assert env["CLAUDE_CODE_OAUTH_TOKEN"] == ""
        assert "CLAUDE_CODE_OAUTH_TOKEN" in env[SCRUB_ENV].split(",")
        assert "CLAUDE_CODE_OAUTH_TOKEN" not in mcp_server_credentials()


def _argv_tools(argv: list[str], flag: str) -> list[str]:
    return argv[argv.index(flag) + 1].split(",") if flag in argv else []


class TestToolAuthority:
    """#98533: normal modes never pre-authorise a native OS-level tool that
    bypasses Hermes' command/file policy."""

    def test_auto_denies_native_mutating_tools_and_allows_only_hermes_mcp(self, fake_claude):
        session = _session(fake_claude, security_mode="auto", expose_hermes_tools=True)
        try:
            session.ensure_started()
            _, record = fake_claude
            argv = json.loads(record.read_text())["argv"]
            allowed = _argv_tools(argv, "--allowedTools")
            disallowed = _argv_tools(argv, "--disallowedTools")
            assert argv[argv.index("--permission-mode") + 1] == "acceptEdits"
            # (a) nothing native+mutating is allowed; all of it is disallowed.
            assert not set(_REVIEWER_NATIVE_SET) & set(allowed)
            assert set(_REVIEWER_NATIVE_SET) <= set(disallowed)
            # Read/Glob/Grep read absolute paths with no path policy: denied
            # too; Hermes' read_file / search_files are the replacements.
            assert {"Read", "Glob", "Grep", "LS"} <= set(disallowed)
            assert not set(NATIVE_OS_TOOLS) & set(allowed)
            # Only the Hermes MCP server (plus inert TodoWrite/ToolSearch).
            assert "mcp__hermes-tools" in allowed
            assert set(allowed) <= {"mcp__hermes-tools", "TodoWrite", "ToolSearch"}
        finally:
            session.close()

    def test_builtin_allowlist_restricts_cli_to_inert_tools(self, fake_claude):
        """--disallowedTools is a denylist; the CLI keeps growing built-ins
        (Workflow, EnterWorktree, CronCreate, ... on 2.1.251). --tools is the
        allowlist that excludes them by construction."""
        session = _session(fake_claude, security_mode="auto", expose_hermes_tools=True)
        try:
            session.ensure_started()
            _, record = fake_claude
            argv = json.loads(record.read_text())["argv"]
            assert set(_argv_tools(argv, "--tools")) == {"TodoWrite", "ToolSearch"}
        finally:
            session.close()
        session = _session(fake_claude, security_mode="auto", native_tools=True)
        try:
            session.ensure_started()
            assert "--tools" not in json.loads(record.read_text())["argv"]
        finally:
            session.close()

    def test_stale_mcp_config_with_credentials_is_swept(self, tmp_path, monkeypatch):
        """A session that died without close() leaves a 0600 file holding
        provider keys; the next start removes it, but never a live one."""
        monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-secret")
        live = write_mcp_config(directory=str(tmp_path))
        stale = tmp_path / "hermes-claude-mcp-dead.json"
        stale.write_text(json.dumps({"mcpServers": {"hermes-tools": {"env": {"FIRECRAWL_API_KEY": "fc-secret"}}}}))
        other = tmp_path / "settings.json"
        other.write_text("{}")
        removed = session_mod.sweep_stale_mcp_configs(str(tmp_path))
        assert removed == [str(stale)]
        assert Path(live).exists() and other.exists()
        session_mod.release_mcp_config(live)
        assert not Path(live).exists()
        assert live not in session_mod._MCP_CONFIG_LOCKS
        # An open-but-unlocked file from another process is swept too.
        stale.write_text("{}")
        assert session_mod.sweep_stale_mcp_configs(str(tmp_path)) == [str(stale)]

    def test_config_allowed_tools_override_cannot_reopen_native_tools(self, fake_claude):
        """An operator ``allowed_tools`` list does not beat the disallow list
        unless native_tools is also set."""
        session = _session(fake_claude, allowed_tools=["Bash", "Read", "TodoWrite"])
        try:
            session.ensure_started()
            _, record = fake_claude
            argv = json.loads(record.read_text())["argv"]
            assert "Bash" not in _argv_tools(argv, "--allowedTools")
            assert "Bash" in _argv_tools(argv, "--disallowedTools")
        finally:
            session.close()

    def test_approval_required_gates_mutating_hermes_tools(self, fake_claude):
        session = _session(fake_claude, security_mode="approval-required", expose_hermes_tools=True)
        try:
            session.ensure_started()
            _, record = fake_claude
            argv = json.loads(record.read_text())["argv"]
            allowed = _argv_tools(argv, "--allowedTools")
            assert "mcp__hermes-tools" not in allowed  # not the whole server
            for name in GATED_HERMES_TOOLS:
                assert f"mcp__hermes-tools__{name}" not in allowed
            assert "mcp__hermes-tools__read_file" in allowed
            assert "mcp__hermes-tools__web_search" in allowed
            assert set(_REVIEWER_NATIVE_SET) <= set(_argv_tools(argv, "--disallowedTools"))
        finally:
            session.close()

    def test_claude_child_env_has_no_provider_credentials(self, fake_claude, monkeypatch):
        """(c) Provider/tool keys are absent from the claude child; they are
        delivered to the MCP server via the mcp-config env block. The CLI's
        own setup-token is present by necessity (documented) and scrubbed
        on the server side."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-must-not-leak")
        monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-must-reach-server")
        session = _session(fake_claude, expose_hermes_tools=True)
        try:
            session.ensure_started()
            _, record = fake_claude
            rec = json.loads(record.read_text())
            env, argv = rec["env"], rec["argv"]
            assert "ANTHROPIC_API_KEY" not in env
            assert "OPENAI_API_KEY" not in env
            assert "FIRECRAWL_API_KEY" not in env
            assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "fake-setup-token"
            mcp_env = json.loads(Path(argv[argv.index("--mcp-config") + 1]).read_text())[
                "mcpServers"]["hermes-tools"]["env"]
            assert mcp_env["FIRECRAWL_API_KEY"] == "fc-must-reach-server"
            assert mcp_env["OPENAI_API_KEY"] == "sk-openai-must-not-leak"
            assert mcp_env["CLAUDE_CODE_OAUTH_TOKEN"] == ""
        finally:
            session.close()

    def test_hermes_mcp_tool_turn_still_works_under_the_boundary(self, fake_claude):
        """(d) With native tools denied, an MCP tool call round-trips."""
        session = _session(fake_claude, expose_hermes_tools=True)
        try:
            session.ensure_started()
            _, record = fake_claude
            argv = json.loads(record.read_text())["argv"]
            assert "--disallowedTools" in argv and "--mcp-config" in argv
            result = session.run_turn("please TOOL it")
            assert result.error is None
            assert result.tool_iterations == 1
            assert result.final_text == "The version is 6.2"
            calls = [m for m in result.projected_messages if m.get("tool_calls")]
            assert calls and calls[0]["tool_calls"][0]["function"]["name"] == "web_search"
            started = [e for e in session._test_events if e["kind"] == "tool_started"]
            assert started and started[0]["name"] == "web_search"
        finally:
            session.close()

    def test_native_tools_opt_in_restores_legacy_allowlist(self, fake_claude):
        """(e) claude_code.native_tools: true re-opens the boundary explicitly."""
        session = _session(fake_claude, security_mode="auto", native_tools=True, expose_hermes_tools=True)
        try:
            session.ensure_started()
            _, record = fake_claude
            argv = json.loads(record.read_text())["argv"]
            assert "--disallowedTools" not in argv
            allowed = _argv_tools(argv, "--allowedTools")
            assert {"Bash", "Read", "Write", "Edit", "mcp__hermes-tools"} <= set(allowed)
        finally:
            session.close()

    def test_hermes_terminal_permission_prompt_shows_the_command(self):
        seen = {}

        def approver(command, description, allow_permanent=False):
            seen["command"], seen["description"] = command, description
            return "no"

        session = ClaudeCodeSession(claude_bin="/nonexistent", warmup=False, approval_callback=approver)
        behavior, message = session.decide_permission({
            "tool_name": "mcp__hermes-tools__terminal",
            "input": {"command": "rm -rf build", "description": "clean"},
        })
        assert behavior == "deny" and seen["command"] == "rm -rf build"
        assert "mcp__hermes-tools__terminal" in seen["description"]

    def test_every_disallowed_native_tool_has_a_hermes_mcp_replacement_or_no_need(self):
        exposed = set(CLAUDE_CODE_OS_TOOLS) | {"web_search", "web_extract"}
        replacements = {
            "Bash": "terminal", "Read": "read_file", "Write": "write_file",
            "Edit": "patch", "MultiEdit": "patch", "Glob": "search_files",
            "Grep": "search_files", "WebFetch": "web_extract", "WebSearch": "web_search",
            "BashOutput": "process", "KillShell": "process",
        }
        for native, hermes in replacements.items():
            assert native in NATIVE_OS_TOOLS and hermes in exposed


class TestLifecycle:
    def test_warmup_is_sent_before_init_and_surfaces_session_id(self, fake_claude):
        session = _session(fake_claude, system_prompt="SYS-PROMPT", model="sonnet")
        try:
            sid = session.ensure_started()
            assert sid == "sess-fake-0001"
            assert session.init_info["mcp_servers"][0]["status"] == "connected"
            # The fake emits init only after it has read a user line, so the
            # only way init_info is populated is warm-up -> init -> result.
            _, record = fake_claude
            rec = json.loads(record.read_text())
            argv = rec["argv"]
            assert argv[:2] == ["-p", "--verbose"]
            assert "--input-format" in argv and "stream-json" in argv
            assert "--include-partial-messages" in argv
            prompt_file = argv[argv.index("--append-system-prompt-file") + 1]
            assert Path(prompt_file).read_text() == "SYS-PROMPT"
            assert argv[argv.index("--model") + 1] == "sonnet"
            assert argv[argv.index("--permission-mode") + 1] == "acceptEdits"
            assert "ANTHROPIC_API_KEY" not in rec["env"]
            assert rec["env"]["USER"]
            # Warm-up is silent: nothing reached the UI hook except init.
            kinds = {e["kind"] for e in session._test_events}
            assert kinds == {"init"}
            assert session.ensure_started() == sid  # idempotent
        finally:
            session.close()

    def test_child_is_hermes_owned_claude_code(self, fake_claude, _isolated_hermes_home):
        """HIGH-2: exact argv + env of the isolation contract."""
        home = _isolated_hermes_home
        session = _session(fake_claude, system_prompt="SYS", expose_hermes_tools=True)
        try:
            session.ensure_started()
            _, record = fake_claude
            rec = json.loads(record.read_text())
            argv, env = rec["argv"], rec["env"]
            cfg_dir = str(home / "claude-code")
            assert env["CLAUDE_CONFIG_DIR"] == cfg_dir
            assert env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1"
            assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "fake-setup-token"
            assert "ANTHROPIC_API_KEY" not in env and "ANTHROPIC_AUTH_TOKEN" not in env
            assert env["HOME"] and env["USER"] and env["LOGNAME"]
            assert rec["cwd"] == str(home / "claude-code" / "workspace")
            assert argv[argv.index("--setting-sources") + 1] == ""
            assert argv[argv.index("--settings") + 1] == str(home / "claude-code" / "settings.json")
            assert "--strict-mcp-config" in argv
            assert argv[argv.index("--session-id") + 1] == session.requested_session_id
            assert "--resume" not in argv
            # Prompt travels through a file inside the Hermes-owned dir, not argv.
            assert "--append-system-prompt" not in argv
            prompt_file = argv[argv.index("--append-system-prompt-file") + 1]
            assert prompt_file.startswith(cfg_dir)
            assert Path(prompt_file).read_text() == "SYS"
            # The deny list was materialised.
            settings = json.loads((home / "claude-code" / "settings.json").read_text())
            assert "Bash(git push *)" in settings["permissions"]["deny"]
        finally:
            session.close()
        assert not Path(prompt_file).exists()

    def test_resumes_existing_transcript(self, fake_claude, _isolated_hermes_home):
        sid = "11111111-2222-4333-8444-555555555555"
        cfg = _isolated_hermes_home / "claude-code" / "projects" / "-ws"
        cfg.mkdir(parents=True)
        (cfg / f"{sid}.jsonl").write_text("{}\n")
        session = _session(fake_claude, session_id=sid)
        try:
            session.ensure_started()
            _, record = fake_claude
            argv = json.loads(record.read_text())["argv"]
            assert argv[argv.index("--resume") + 1] == sid
            assert "--session-id" not in argv
            assert session.resumed is True
        finally:
            session.close()

    def test_approval_required_without_approver_warns_once(self, fake_claude):
        session = _session(fake_claude, security_mode="approval-required")
        try:
            session.ensure_started()
            statuses = [e["text"] for e in session._test_events if e["kind"] == "status"]
            assert statuses and "no interactive approver" in statuses[0]
            _, record = fake_claude
            argv = json.loads(record.read_text())["argv"]
            assert argv[argv.index("--permission-mode") + 1] == "default"
            assert argv[argv.index("--permission-prompt-tool") + 1] == "stdio"
            assert "Bash" not in argv[argv.index("--allowedTools") + 1].split(",")
        finally:
            session.close()

    def test_resume_rejected_rotates_to_fresh_id_and_persists(self, fake_claude, _isolated_hermes_home, monkeypatch):
        sid = "11111111-2222-4333-8444-555555555555"
        cfg = _isolated_hermes_home / "claude-code"
        (cfg / "projects" / "-ws").mkdir(parents=True)
        (cfg / "projects" / "-ws" / f"{sid}.jsonl").write_text("{}\n")
        monkeypatch.setenv("FAKE_CLAUDE_REJECT_RESUME", "1")
        # The real CLI refuses --session-id for an id whose transcript exists.
        monkeypatch.setenv("FAKE_CLAUDE_USED_IDS", sid)
        session = _session(fake_claude, session_id=sid, session_key="hermes-sess-1")
        try:
            session.ensure_started()
            new_id = session.requested_session_id
            assert new_id != sid and session.resumed is False
            result = session.run_turn("after fallback")
            assert result.error is None and result.final_text == "echo: after fallback"
            mapping = json.loads((cfg / "hermes-sessions.json").read_text())
            assert mapping == {"hermes-sess-1": new_id}
        finally:
            session.close()
        # A later session for the same Hermes session picks up the rotated id.
        monkeypatch.delenv("FAKE_CLAUDE_REJECT_RESUME")
        again = _session(fake_claude, session_id=sid, session_key="hermes-sess-1")
        try:
            assert again.requested_session_id == new_id
            again.ensure_started()
            assert again.run_turn("hello").final_text == "echo: hello"
        finally:
            again.close()

    def test_mcp_config_flag_and_allowlist(self, fake_claude, tmp_path):
        session = _session(fake_claude, expose_hermes_tools=True)
        try:
            session.ensure_started()
            _, record = fake_claude
            argv = json.loads(record.read_text())["argv"]
            mcp_path = argv[argv.index("--mcp-config") + 1]
            assert Path(mcp_path).exists()
            allowed = argv[argv.index("--allowedTools") + 1].split(",")
            assert "mcp__hermes-tools" in allowed and "Bash" not in allowed
            assert "Bash" in argv[argv.index("--disallowedTools") + 1].split(",")
        finally:
            session.close()
        assert not Path(mcp_path).exists()  # temp file cleaned on close

    def test_bypass_permissions_only_when_unrestricted(self, fake_claude):
        session = _session(fake_claude, security_mode="unrestricted")
        try:
            session.ensure_started()
            _, record = fake_claude
            argv = json.loads(record.read_text())["argv"]
            assert argv[argv.index("--permission-mode") + 1] == "bypassPermissions"
            assert "--allowedTools" not in argv
            # Even "don't prompt me" keeps the native OS tools denied: yolo
            # is not an opt-in to a shell that skips Hermes' hardline blocks.
            assert set(_REVIEWER_NATIVE_SET) <= set(
                argv[argv.index("--disallowedTools") + 1].split(",")
            )
        finally:
            session.close()

    def test_close_idempotent_and_kills_process(self, fake_claude):
        session = _session(fake_claude)
        session.ensure_started()
        assert session.is_alive()
        session.close()
        session.close()
        assert not session.is_alive()


class TestRunTurn:
    def test_text_turn_projects_message_and_streams_deltas(self, fake_claude):
        session = _session(fake_claude)
        try:
            session.ensure_started()
            result = session.run_turn("hello there")
            assert result.error is None
            assert result.final_text == "echo: hello there"
            assert result.projected_messages == [
                {"role": "assistant", "content": "echo: hello there"}
            ]
            assert result.tool_iterations == 0
            assert result.session_id == "sess-fake-0001"
            assert result.token_usage_last["cache_read_input_tokens"] == 100
            assert result.model_context_window == 200000
            deltas = "".join(
                e["text"] for e in session._test_events if e["kind"] == "text_delta"
            )
            assert deltas == "echo: hello there"
        finally:
            session.close()

    def test_tool_use_is_projected_as_tool_calls_and_tool_result(self, fake_claude):
        session = _session(fake_claude)
        try:
            session.ensure_started()
            result = session.run_turn("please TOOL")
            assert result.error is None
            assert result.tool_iterations == 1
            assert result.final_text == "The version is 6.2"
            roles = [m["role"] for m in result.projected_messages]
            assert roles == ["assistant", "tool", "assistant"]
            call = result.projected_messages[0]["tool_calls"][0]
            assert call["id"] == "toolu_fake_1"
            assert call["function"]["name"] == "web_search"  # MCP prefix stripped
            assert json.loads(call["function"]["arguments"]) == {"query": "swift version"}
            tool_msg = result.projected_messages[1]
            assert tool_msg["tool_call_id"] == "toolu_fake_1"
            assert tool_msg["content"] == "Swift 6.2"
            kinds = [e["kind"] for e in session._test_events]
            assert "tool_started" in kinds and "tool_completed" in kinds
            started = next(e for e in session._test_events if e["kind"] == "tool_started")
            assert started["wire_name"] == "mcp__hermes-tools__web_search"
            assert started["name"] == "web_search"
            interim = [e for e in session._test_events if e["kind"] == "assistant_message"]
            assert interim and interim[0]["text"] == "Let me search."
        finally:
            session.close()

    def test_stdout_is_drained_before_turn_is_declared_finished(self, fake_claude):
        session = _session(fake_claude)
        try:
            session.ensure_started()
            result = session.run_turn("say TRAILER")
            assert result.error is None
            # The fake flushed a rate_limit_event right behind `result`; it
            # must be consumed now, not surface at the start of the next turn.
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline and not session._lines.empty():
                time.sleep(0.01)
            assert session._lines.empty()
            follow_up = session.run_turn("second")
            assert follow_up.final_text == "echo: second"
        finally:
            session.close()

    def test_same_process_serves_consecutive_turns(self, fake_claude):
        session = _session(fake_claude)
        try:
            session.ensure_started()
            pid = session.pid
            session.run_turn("one")
            session.run_turn("two")
            assert session.pid == pid and session.is_alive()
        finally:
            session.close()


class TestRetirement:
    def test_nonzero_exit_mid_turn_retires_session(self, fake_claude):
        session = _session(fake_claude)
        try:
            session.ensure_started()
            result = session.run_turn("please CRASH")
            assert result.should_retire is True
            assert result.error and "exited unexpectedly (code 3)" in result.error
            assert not session.is_alive()
            # A subsequent turn on the dead process fails fast, no hang.
            again = session.run_turn("hello")
            assert again.should_retire is True and again.error
        finally:
            session.close()

    def test_stale_reader_exit_does_not_poison_replacement(self, fake_claude):
        session = _session(fake_claude)
        try:
            session.ensure_started()
            old_pid = session.pid
            old_reader = session._reader_thread
            assert old_reader is not None
            session.restart(system_prompt="NEW-PROMPT")
            assert session.pid != old_pid
            # Let the retired process' reader hit EOF and run its finally.
            old_reader.join(timeout=5)
            assert not old_reader.is_alive()
            # Identity check: the stale EOF must not have been enqueued for
            # the healthy replacement.
            assert not any(
                item is session_mod._EOF for item in list(session._lines.queue)
            )
            result = session.run_turn("after restart")
            assert result.error is None and result.final_text == "echo: after restart"
            assert session.needs_respawn("NEW-PROMPT") is False
        finally:
            session.close()

    def test_interrupt_unblocks_turn(self, fake_claude):
        session = _session(fake_claude)
        try:
            session.ensure_started()
            box: queue.Queue = queue.Queue()

            def _run():
                box.put(session.run_turn("HANG forever", turn_timeout=30, idle_timeout=30))

            t = threading.Thread(target=_run, daemon=True)
            t.start()
            time.sleep(0.3)
            started = time.monotonic()
            session.request_interrupt()
            result = box.get(timeout=10)
            assert result.interrupted is True
            assert time.monotonic() - started < 8
            # The CLI answered the interrupt itself, so the process is reusable.
            assert session.is_alive()
            assert session.run_turn("still here").final_text == "echo: still here"
        finally:
            session.close()

    def test_a_stopped_turn_ends_only_after_its_tools_have(self, fake_claude):
        """The next message starts when this returns, so a tool still running here is a tool
        running beside the next turn."""
        from agent.transports.hermes_tool_bridge import BRIDGE_SOCKET_ENV, BRIDGE_TOKEN_ENV, bridge_hold
        from tools.interrupt import is_stopped

        session = _session(fake_claude, expose_hermes_tools=True, tool_bridge_dispatch=lambda t, a: t)
        ended: dict = {}
        try:
            session.ensure_started()
            bridge = session._tool_bridge
            env = {BRIDGE_SOCKET_ENV: bridge.socket_path, BRIDGE_TOKEN_ENV: bridge.token}

            def tool():
                with bridge_hold(env):
                    while not is_stopped():
                        time.sleep(0.02)
                    time.sleep(0.5)  # winding down
                    ended["at"] = time.monotonic()

            box: queue.Queue = queue.Queue()
            threading.Thread(target=lambda: box.put((session.run_turn("HANG", turn_timeout=30), time.monotonic())),
                             daemon=True).start()
            worker = threading.Thread(target=tool, daemon=True)
            time.sleep(0.3)
            worker.start()
            while not bridge.active:
                time.sleep(0.02)
            session.request_interrupt()
            result, returned = box.get(timeout=10)
            assert result.interrupted and not result.should_retire
            assert ended["at"] <= returned
            assert session.run_turn("next").final_text == "echo: next"
            with bridge_hold(env) as hold:
                assert not hold.stopped
        finally:
            session.close()

    def test_a_tool_that_will_not_end_retires_the_session(self, fake_claude, monkeypatch):
        monkeypatch.setattr(session_mod, "_STOP_TOOLS_SECONDS", 0.3)
        ended: list = []
        session = _session(fake_claude)
        session._tool_bridge = SimpleNamespace(
            active=True, last_active=0.0, resume_calls=lambda: None, stop_calls=lambda: None,
            wait_idle=lambda seconds: False,
            end_stuck_server=lambda: ended.append(session.is_alive()) or True)
        try:
            session.ensure_started()
            threading.Timer(0.3, session.request_interrupt).start()
            result = session.run_turn("HANG", turn_timeout=30)
            assert result.interrupted and result.should_retire
            assert ended == [True], "its server is found below claude, so claude must still be there"
        finally:
            session._tool_bridge = None
            session.close()

    @pytest.mark.parametrize("when", ["before_the_message", "after_the_message"])
    def test_a_stop_while_the_turn_is_starting_is_not_erased(self, fake_claude, monkeypatch, when):
        session = _session(fake_claude)
        try:
            session.ensure_started()
            real = session._user_message if when == "before_the_message" else session._write

            def stop_then(payload):
                if when == "before_the_message":
                    session.request_interrupt()
                    return real(payload)
                ok = real(payload)
                if payload.get("type") == "user":
                    session._interrupt_event.set()
                return ok

            monkeypatch.setattr(
                session, "_user_message" if when == "before_the_message" else "_write", stop_then)
            result = session.run_turn("HANG", turn_timeout=30, idle_timeout=30)
            assert result.interrupted is True and session.is_alive()
        finally:
            session.close()

    def test_a_stop_during_the_warm_up_stops_the_turn_behind_it(self, fake_claude, tmp_path):
        session = _session(fake_claude)
        try:
            session.ensure_started()
            session._interrupt_event.set()
            assert session._run_turn_locked("ready", silent=True, turn_timeout=5).interrupted
            assert session.run_turn("must not run").interrupted
            assert session.run_turn("next").final_text == "echo: next"
        finally:
            session.close()

    def test_a_cli_that_keeps_talking_after_stop_is_still_ended(self, fake_claude, monkeypatch):
        monkeypatch.setattr(session_mod, "_INTERRUPT_GRACE_SECONDS", 0.6)
        session = _session(fake_claude)
        done = threading.Event()
        try:
            session.ensure_started()
            real = session._write  # this CLI ignores the interrupt
            monkeypatch.setattr(
                session, "_write", lambda m: True if m.get("type") == "control_request" else real(m))

            def chatter():
                while not done.wait(0.05):
                    session._lines.put({"type": "system", "subtype": "noise"})

            threading.Thread(target=chatter, daemon=True).start()
            threading.Timer(0.2, session.request_interrupt).start()
            started = time.monotonic()
            result = session.run_turn("HANG", turn_timeout=12, idle_timeout=10)
            assert result.interrupted and result.should_retire
            assert time.monotonic() - started < 4
        finally:
            done.set()
            session.close()

    def test_idle_timeout_retires(self, fake_claude):
        session = _session(fake_claude)
        try:
            session.ensure_started()
            result = session.run_turn("HANG", turn_timeout=5, idle_timeout=0.3)
            assert result.should_retire is True
            assert "no output" in (result.error or "")
        finally:
            session.close()


class TestPermissionPrompt:
    """``--permission-prompt-tool stdio``: can_use_tool routed to Hermes approvals."""

    def _run(self, fake_claude, callback):
        session = _session(
            fake_claude, security_mode="approval-required", approval_callback=callback
        )
        try:
            session.ensure_started()
            return session.run_turn("please PERM"), session
        finally:
            session.close()

    def test_approve_runs_the_tool(self, fake_claude):
        seen = []

        def approve(command, description, **kw):
            seen.append((command, description, kw))
            return "once"

        result, session = self._run(fake_claude, approve)
        assert result.error is None
        assert seen and seen[0][0] == "touch marker"
        assert "Claude Code requests Bash" in seen[0][1]
        assert seen[0][2] == {"allow_permanent": False}
        tool_msg = next(m for m in result.projected_messages if m["role"] == "tool")
        assert tool_msg["content"] == "PERM-RAN"
        assert result.final_text == "ran it"
        # No "no approver" notice when a callback is wired.
        assert not [e for e in session._test_events if e["kind"] == "status"]

    def test_deny_yields_error_tool_result(self, fake_claude):
        result, _ = self._run(fake_claude, lambda *a, **k: "deny")
        assert result.error is None  # the turn itself completes
        tool_msg = next(m for m in result.projected_messages if m["role"] == "tool")
        assert tool_msg["content"].startswith("[error]")
        assert "Denied by the Hermes user" in tool_msg["content"]
        assert result.final_text == "it was denied"

    def test_no_approver_denies(self, fake_claude):
        result, session = self._run(fake_claude, None)
        tool_msg = next(m for m in result.projected_messages if m["role"] == "tool")
        assert "no interactive approver" in tool_msg["content"]
        assert result.final_text == "it was denied"
        assert [e for e in session._test_events if e["kind"] == "status"]

    def test_timeout_denies(self, fake_claude):
        result, _ = self._run(fake_claude, lambda *a, **k: "timeout")
        tool_msg = next(m for m in result.projected_messages if m["role"] == "tool")
        assert "timed out" in tool_msg["content"]

    def test_callback_exception_denies(self, fake_claude):
        def boom(*a, **k):
            raise RuntimeError("ui gone")

        result, _ = self._run(fake_claude, boom)
        tool_msg = next(m for m in result.projected_messages if m["role"] == "tool")
        assert "approval prompt failed" in tool_msg["content"]


class TestSessionIdRotation:
    SID = "11111111-2222-4333-8444-555555555555"

    def _transcript(self, home):
        cfg = home / "claude-code"
        (cfg / "projects" / "-ws").mkdir(parents=True, exist_ok=True)
        (cfg / "projects" / "-ws" / f"{self.SID}.jsonl").write_text("{}\n")
        return cfg

    def test_resume_disabled_with_existing_transcript_rotates_before_spawn(
        self, fake_claude, _isolated_hermes_home, monkeypatch
    ):
        cfg = self._transcript(_isolated_hermes_home)
        monkeypatch.setenv("FAKE_CLAUDE_USED_IDS", self.SID)  # CLI: "already in use"
        session = _session(fake_claude, session_id=self.SID, session_key="k1", resume=False)
        try:
            session.ensure_started()
            assert session.requested_session_id != self.SID
            _, record = fake_claude
            argv = json.loads(record.read_text())["argv"]
            assert "--resume" not in argv
            assert argv[argv.index("--session-id") + 1] == session.requested_session_id
            assert session.run_turn("x").final_text == "echo: x"
            assert json.loads((cfg / "hermes-sessions.json").read_text())["k1"] == session.requested_session_id
        finally:
            session.close()

    def test_non_rejection_warmup_error_keeps_id(self, fake_claude, _isolated_hermes_home, monkeypatch):
        cfg = self._transcript(_isolated_hermes_home)
        monkeypatch.setenv("FAKE_CLAUDE_FAIL_WARMUP", "auth")
        session = _session(fake_claude, session_id=self.SID, session_key="k1")
        with pytest.raises(RuntimeError, match="Failed to authenticate"):
            session.ensure_started()
        assert session.requested_session_id == self.SID
        assert not (cfg / "hermes-sessions.json").exists()

    def test_rejection_marker_detection(self):
        from agent.transports.claude_code_session import is_session_id_rejection

        assert is_session_id_rejection("Error: No conversation found with session ID abc")
        assert is_session_id_rejection("Session ID abc is already in use.")
        assert not is_session_id_rejection("Failed to authenticate: OAuth session expired")
        assert not is_session_id_rejection(None)

    def test_session_map_concurrent_writes_keep_all_entries(self, tmp_path):
        from agent.transports.claude_code_session import load_session_map, save_session_mapping

        cfg = str(tmp_path / "cfg")
        workers = [
            threading.Thread(target=save_session_mapping, args=(cfg, f"key-{i}", f"id-{i}"))
            for i in range(16)
        ]
        for t in workers:
            t.start()
        for t in workers:
            t.join()
        assert load_session_map(cfg) == {f"key-{i}": f"id-{i}" for i in range(16)}

    def test_resume_is_restored_after_a_rotation(self, fake_claude, _isolated_hermes_home, monkeypatch):
        """rejection -> rotate -> prompt change -> restart resumes the NEW
        transcript instead of rotating a second time."""
        cfg = self._transcript(_isolated_hermes_home)
        monkeypatch.setenv("FAKE_CLAUDE_REJECT_RESUME_ID", self.SID)
        monkeypatch.setenv("FAKE_CLAUDE_USED_IDS", self.SID)
        session = _session(fake_claude, session_id=self.SID, session_key="k1", system_prompt="P1")
        try:
            session.ensure_started()
            new_id = session.requested_session_id
            assert new_id != self.SID
            # The real CLI would have written this transcript during the fresh spawn.
            (cfg / "projects" / "-ws" / f"{new_id}.jsonl").write_text("{}\n")
            session.restart(system_prompt="P2")
            assert session.requested_session_id == new_id  # no second rotation
            assert session.resumed is True
            _, record = fake_claude
            argv = json.loads(record.read_text())["argv"]
            assert argv[argv.index("--resume") + 1] == new_id
            assert session.run_turn("x").final_text == "echo: x"
        finally:
            session.close()


# ---------------------------------------------------------------------------
# Images: OpenAI-style image_url data URLs → stream-json image blocks
# ---------------------------------------------------------------------------

def _png_b64(w: int = 8, h: int = 8, *, noisy: bool = False) -> str:
    from PIL import Image
    buf = io.BytesIO()
    if noisy:
        # Incompressible pixels, so the PNG is big and a JPEG at half size is
        # comfortably smaller.
        im = Image.frombytes("RGB", (w, h), os.urandom(w * h * 3))
    else:
        im = Image.new("RGB", (w, h), (200, 30, 30))
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _read_inbox(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


class TestImageForwarding:
    def test_data_url_becomes_image_block_on_the_wire(self, fake_claude, tmp_path, monkeypatch):
        inbox = tmp_path / "inbox.jsonl"
        monkeypatch.setenv("FAKE_CLAUDE_INBOX", str(inbox))
        png = _png_b64()
        session = _session(fake_claude)
        try:
            session.ensure_started()
            result = session.run_turn([
                {"type": "text", "text": "what is on my screen"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png}},
            ])
            assert result.error is None
        finally:
            session.close()
        turns = [m for m in _read_inbox(inbox) if m["type"] == "user"]
        blocks = turns[-1]["message"]["content"]
        assert blocks[0] == {"type": "text", "text": "what is on my screen"}
        assert blocks[1] == {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": png},
        }
        # The text path is unchanged: the warm-up turn was a single text block.
        assert turns[0]["message"]["content"][0]["type"] == "text"

    def test_jpeg_media_type_is_kept(self):
        block = _coerce_input_blocks([
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + _png_b64()}},
        ])
        assert block[0]["type"] == "image"
        assert block[0]["source"]["media_type"] == "image/jpeg"

    def test_http_url_and_bad_data_fall_back_to_placeholder(self):
        blocks = _coerce_input_blocks([
            {"type": "text", "text": "hi"},
            {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,@@@not-base64@@@"}},
            {"type": "image_url", "image_url": {"url": "data:text/plain;base64,aGk="}},
        ])
        assert blocks == [{"type": "text", "text": "hi\n" + "\n".join([_IMAGE_PLACEHOLDER] * 3)}]

    def test_plain_string_and_text_only_list_unchanged(self):
        assert _coerce_input_blocks("hello") == [{"type": "text", "text": "hello"}]
        assert _coerce_input_blocks([{"type": "text", "text": "a"}, "b"]) == [{"type": "text", "text": "a\nb"}]
        assert _coerce_input_text([{"type": "text", "text": "a"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + _png_b64()}}]) == "a\n[image]"

    def test_oversized_image_is_downscaled_to_jpeg(self, monkeypatch):
        big = _png_b64(400, 300, noisy=True)
        raw = len(base64.b64decode(big))
        monkeypatch.setattr(ccs, "_MAX_IMAGE_BYTES", raw // 2)
        block = _coerce_input_blocks([
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + big}},
        ])[0]
        assert block["source"]["media_type"] == "image/jpeg"
        assert len(base64.b64decode(block["source"]["data"])) <= raw // 2
        from PIL import Image
        im = Image.open(io.BytesIO(base64.b64decode(block["source"]["data"])))
        assert max(im.size) < 400

    def test_oversized_image_without_pillow_passes_through_with_warning(self, monkeypatch, caplog):
        big = _png_b64(64, 64)
        monkeypatch.setattr(ccs, "_MAX_IMAGE_BYTES", 10)
        monkeypatch.setattr(ccs, "_downscale_image_b64", lambda data, raw_len: None)
        with caplog.at_level(logging.WARNING, logger=ccs.logger.name):
            block = _coerce_input_blocks([
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + big}},
            ])[0]
        assert block["source"]["data"] == big
        assert any("exceeds" in r.getMessage() for r in caplog.records)
        # Never the bytes themselves.
        assert all(big[:32] not in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize("header,expected", [
        ("data:image/jpg;base64,", "image/jpeg"),            # common misspelling
        ("data:IMAGE/JPEG;base64,", "image/jpeg"),           # case
        ("data:image/png;charset=utf-8;base64,", "image/png"),  # extra parameter
        ("data:image/webp;BASE64,", "image/webp"),
    ])
    def test_media_type_variants(self, header, expected):
        block = _coerce_input_blocks([
            {"type": "image_url", "image_url": {"url": header + _png_b64()}},
        ])[0]
        assert block["type"] == "image"
        assert block["source"]["media_type"] == expected

    @pytest.mark.parametrize("url", [
        "data:image/png," + "aGk=",                  # no ;base64 → not forwardable
        "data:;base64,aGk=",                          # no media type
        "data:image/svg+xml;base64,aGk=",             # not an API image type
        "data:image/png;base64",                      # no comma
    ])
    def test_unforwardable_data_urls_become_placeholder(self, url):
        blocks = _coerce_input_blocks([{"type": "image_url", "image_url": {"url": url}}])
        assert blocks == [{"type": "text", "text": _IMAGE_PLACEHOLDER}]

    def test_cap_is_on_decoded_bytes_not_base64_length(self, monkeypatch):
        # 4 raw bytes encode to 8 base64 chars: a cap of 6 must pass (raw 4 ≤ 6)
        # even though the base64 string is longer than the cap.
        raw = b"\x89PNG"
        b64 = base64.b64encode(raw).decode()
        monkeypatch.setattr(ccs, "_MAX_IMAGE_BYTES", 6)
        called = []
        monkeypatch.setattr(ccs, "_downscale_image_b64", lambda d, n: called.append(n) or None)
        block = _coerce_input_blocks([{"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}])[0]
        assert block["source"]["data"] == b64
        assert called == []

    def test_wrapped_base64_is_unwrapped(self):
        png = _png_b64()
        wrapped = "\n".join(png[i:i + 16] for i in range(0, len(png), 16))
        block = _coerce_input_blocks([{"type": "image_url", "image_url": {"url": "data:image/png;base64," + wrapped}}])[0]
        assert block["source"]["data"] == png

    def test_image_only_turn_has_no_empty_text_block(self):
        blocks = _coerce_input_blocks([{"type": "image_url", "image_url": {"url": "data:image/png;base64," + _png_b64()}}])
        assert [b["type"] for b in blocks] == ["image"]

    def test_text_after_image_is_a_separate_block(self):
        blocks = _coerce_input_blocks([
            {"type": "text", "text": "before"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + _png_b64()}},
            {"type": "text", "text": "after"},
        ])
        assert [b["type"] for b in blocks] == ["text", "image", "text"]
        assert blocks[2]["text"] == "after"


class TestToolBridgeWiring:
    """The child can reach delegate_task / memory / session_search / todo.

    Before the bridge these four were withheld from the MCP server (they need
    the live AIAgent) and the model was simply told the tool did not exist —
    measured on the api_server: "The delegate_task tool is not available in
    this environment." Anything the child could have built instead would have
    been built in the MCP server's process, which has no agent and, by
    design, no CLAUDE_CODE_OAUTH_TOKEN: not the same Claude Code.
    """

    def test_bridge_address_travels_in_the_mcp_config_not_the_cli_env(self, tmp_path):
        from agent.transports.hermes_tool_bridge import (
            BRIDGE_SOCKET_ENV, BRIDGE_TIMEOUT_ENV, BRIDGE_TOKEN_ENV,
            BRIDGE_TOOLS_ENV, DEFAULT_TIMEOUT_SECONDS,
        )
        path = write_mcp_config(
            directory=str(tmp_path), bridge_socket="/tmp/b.sock", bridge_token="tok",
            bridge_tools=("todo_list", "memory"),
        )
        env = json.loads(Path(path).read_text())["mcpServers"]["hermes-tools"]["env"]
        assert env[BRIDGE_SOCKET_ENV] == "/tmp/b.sock"
        assert env[BRIDGE_TOKEN_ENV] == "tok"
        assert env[BRIDGE_TOOLS_ENV] == "todo_list,memory"
        assert int(env[BRIDGE_TIMEOUT_ENV]) == int(DEFAULT_TIMEOUT_SECONDS)
        # The CLI has no use for any of it, so it is not in the CLI's env —
        # but this is housekeeping, not secrecy: Hermes' terminal runs inside
        # the MCP server and can read that process's environment.
        child_env = build_child_env({"PATH": "/usr/bin"})
        assert BRIDGE_TOKEN_ENV not in child_env and BRIDGE_SOCKET_ENV not in child_env

    def test_an_explicitly_empty_tool_set_means_empty(self, tmp_path):
        """`",".join(bridge_tools or BRIDGED_TOOLS)` turned an empty tuple back
        into all four — the same falsy fall-open the dispatcher's guard was
        rewritten to avoid."""
        from agent.transports.hermes_tool_bridge import BRIDGE_TOOLS_ENV

        path = write_mcp_config(
            directory=str(tmp_path), bridge_socket="/tmp/b.sock",
            bridge_token="tok", bridge_tools=(),
        )
        env = json.loads(Path(path).read_text())["mcpServers"]["hermes-tools"]["env"]
        assert env[BRIDGE_TOOLS_ENV] == ""

    def test_rebind_can_renarrow_what_the_bridge_will_dispatch(self, fake_claude):
        from agent.transports.hermes_tool_bridge import (
            BRIDGE_SOCKET_ENV, BRIDGE_TOKEN_ENV, BridgeError, call_bridged_tool,
        )
        session = _session(
            fake_claude, expose_hermes_tools=True,
            tool_bridge_dispatch=lambda tool, args: tool,
        )
        try:
            session.ensure_started()
            bridge = session._tool_bridge
            env = {BRIDGE_SOCKET_ENV: bridge.socket_path, BRIDGE_TOKEN_ENV: bridge.token}
            assert call_bridged_tool("delegate_task", {"goal": "x"}, env=env)
            session.rebind(tool_bridge_tools=("todo_list",))
            with pytest.raises(BridgeError, match="not bridged"):
                call_bridged_tool("delegate_task", {"goal": "x"}, env=env)
            assert call_bridged_tool("todo_list", env=env) == "todo_list"
        finally:
            session.close()

    def test_no_bridge_no_env(self, tmp_path):
        from agent.transports.hermes_tool_bridge import (
            BRIDGE_SOCKET_ENV, BRIDGE_TOKEN_ENV,
        )
        path = write_mcp_config(directory=str(tmp_path))
        env = json.loads(Path(path).read_text())["mcpServers"]["hermes-tools"]["env"]
        assert BRIDGE_SOCKET_ENV not in env and BRIDGE_TOKEN_ENV not in env

    def test_a_session_serves_the_bridge_for_its_lifetime(self, fake_claude):
        from agent.transports.hermes_tool_bridge import (
            BRIDGE_SOCKET_ENV, BRIDGE_TOKEN_ENV, call_bridged_tool,
        )
        seen: list[tuple[str, dict]] = []
        session = _session(
            fake_claude,
            expose_hermes_tools=True,
            tool_bridge_dispatch=lambda tool, args: seen.append((tool, args)) or "ok",
        )
        try:
            session.ensure_started()
            env = json.loads(Path(session._mcp_config_path).read_text())
            server_env = env["mcpServers"]["hermes-tools"]["env"]
            socket_path = server_env[BRIDGE_SOCKET_ENV]
            assert os.path.exists(socket_path)
            out = call_bridged_tool(
                "delegate_task",
                {"goal": "x"},
                env={BRIDGE_SOCKET_ENV: socket_path,
                     BRIDGE_TOKEN_ENV: server_env[BRIDGE_TOKEN_ENV]},
            )
            assert out == "ok" and seen == [("delegate_task", {"goal": "x"})]
        finally:
            session.close()
        assert not os.path.exists(socket_path)

    def test_without_a_dispatcher_nothing_listens(self, fake_claude):
        from agent.transports.hermes_tool_bridge import BRIDGE_SOCKET_ENV
        session = _session(fake_claude, expose_hermes_tools=True)
        try:
            session.ensure_started()
            server_env = json.loads(
                Path(session._mcp_config_path).read_text()
            )["mcpServers"]["hermes-tools"]["env"]
            assert BRIDGE_SOCKET_ENV not in server_env
            assert session._tool_bridge is None
        finally:
            session.close()

    def test_rebind_repoints_the_live_bridge(self, fake_claude):
        """Over the wire, not by reading the attribute back: the failure this
        guards against is `_handle` capturing the dispatcher once at start,
        which an attribute check would not notice."""
        from agent.transports.hermes_tool_bridge import (
            BRIDGE_SOCKET_ENV, BRIDGE_TOKEN_ENV, call_bridged_tool,
        )
        first, second = [], []
        session = _session(
            fake_claude,
            expose_hermes_tools=True,
            tool_bridge_dispatch=lambda tool, args: first.append(tool) or "first",
        )
        try:
            session.ensure_started()
            bridge = session._tool_bridge
            env = {BRIDGE_SOCKET_ENV: bridge.socket_path, BRIDGE_TOKEN_ENV: bridge.token}
            assert call_bridged_tool("todo_list", env=env) == "first"
            session.rebind(
                on_event=None,
                approval_callback=None,
                tool_bridge_dispatch=lambda tool, args: second.append(tool) or "second",
            )
            assert call_bridged_tool("todo_list", env=env) == "second"
            # A rebind that does not name a dispatcher keeps the current one.
            session.rebind(on_event=None, approval_callback=None)
            assert call_bridged_tool("todo_list", env=env) == "second"
            assert first == ["todo_list"] and second == ["todo_list", "todo_list"]
        finally:
            session.close()

    def test_a_bridge_that_cannot_bind_does_not_stop_the_session(self, fake_claude, monkeypatch):
        from agent.transports import hermes_tool_bridge as htb

        def boom(self):
            raise htb.BridgeError("no socket for you")

        monkeypatch.setattr(htb.ToolBridge, "start", boom)
        session = _session(
            fake_claude, expose_hermes_tools=True, tool_bridge_dispatch=lambda *_: "ok"
        )
        try:
            assert session.ensure_started()
            assert session._tool_bridge is None
        finally:
            session.close()

    def test_approval_mode_preapproves_the_bridged_tools(self):
        """They are dispatched by the parent, through its own hooks and
        policy. Gating them again at the CLI would deny delegation outright
        in a gateway context, where nobody can answer the prompt."""
        from agent.transports.claude_code_session import hermes_mcp_allow_rules
        from agent.transports.hermes_tool_bridge import BRIDGED_TOOLS

        rules = set(hermes_mcp_allow_rules("default"))
        for name in BRIDGED_TOOLS:
            assert f"mcp__hermes-tools__{name}" in rules
        for name in GATED_HERMES_TOOLS:
            assert f"mcp__hermes-tools__{name}" not in rules

    def test_the_cli_ceiling_sits_above_the_bridges_own(self):
        """A bridged delegate_task holds its MCP call until the children are
        done; the CLI's 60 s default would kill it mid-flight. And the two
        ceilings must not be equal: whichever fires first decides whether the
        model gets the bridge's readable tool error or the CLI's opaque MCP
        abort — which would leave the dispatch running with nobody to answer."""
        from agent.transports.hermes_tool_bridge import DEFAULT_TIMEOUT_SECONDS

        env = build_child_env({"PATH": "/usr/bin"})
        assert int(env["MCP_TOOL_TIMEOUT"]) > DEFAULT_TIMEOUT_SECONDS * 1000
        assert int(env["MCP_TIMEOUT"]) >= 60_000
        # And the turn's own grace has to outlive the bridge's client budget,
        # or a healthy long call ends by retiring the session instead of by
        # answering. Asserted here rather than trusted to a comment.
        assert session_mod._BRIDGE_TURN_GRACE_SECONDS > DEFAULT_TIMEOUT_SECONDS
        override = build_child_env({"PATH": "/usr/bin", "MCP_TOOL_TIMEOUT": "1234"})
        assert override["MCP_TOOL_TIMEOUT"] == "1234"

    def test_a_turns_silence_clock_stops_while_the_bridge_is_working(
        self, fake_claude, monkeypatch
    ):
        """The CLI emits nothing while an MCP call is outstanding, so a
        bridged fan-out IS a silence window. Before this, any bridged call
        longer than claude_code.silence_timeout (300 s by default) answered
        the user with "claude produced no output for 300s", retired the warm
        session, and left the subagents running with nobody to answer."""
        monkeypatch.setattr(session_mod, "_BRIDGE_TURN_GRACE_SECONDS", 1.5)
        session = _session(fake_claude, expose_hermes_tools=False)
        session._tool_bridge = SimpleNamespace(
            active=True, in_flight=1, last_active=time.monotonic(), resume_calls=lambda: None,
        )
        try:
            session.ensure_started()
            started = time.monotonic()
            result = session.run_turn(
                user_input="HANG", turn_timeout=10.0, idle_timeout=0.3
            )
            waited = time.monotonic() - started
            # Survived well past idle_timeout, then gave up when the grace ran
            # out rather than waiting for the bridge forever.
            assert 1.2 < waited < 6.0, waited
            assert result.error and "no output" in result.error
        finally:
            session._tool_bridge = None
            session.close()

    def test_the_window_after_a_bridged_call_returns_is_not_silence(
        self, fake_claude, monkeypatch
    ):
        """When a bridged call returns, the CLI still has to take the result
        and speak. Calling that moment "silence started two minutes ago"
        retired a session six seconds after its delegation had succeeded —
        measured live, 22:46:32 child done, 22:46:38 parent retired."""
        monkeypatch.setattr(session_mod, "_BRIDGE_TURN_GRACE_SECONDS", 1.0)
        class _EndedInsideTheFirstWindow:
            """A bridge whose last call ended during the window that just
            expired, and nothing since. No timer, so no bet on scheduling
            latency: the first read IS the activity."""

            active = False
            in_flight = 0

            def resume_calls(self):
                pass

            def __init__(self):
                self.reads = 0

            @property
            def last_active(self):
                self.reads += 1
                return time.monotonic() if self.reads == 1 else 0.0

        session = _session(fake_claude, expose_hermes_tools=False)
        stub = _EndedInsideTheFirstWindow()
        session._tool_bridge = stub
        try:
            session.ensure_started()
            started = time.monotonic()
            result = session.run_turn(
                user_input="HANG", turn_timeout=10.0, idle_timeout=0.5
            )
            waited = time.monotonic() - started
            # One window survived because the call ended inside it, then the
            # next window was real silence.
            assert stub.reads >= 2
            assert 0.9 < waited < 3.0, waited
            assert result.error and "no output" in result.error
        finally:
            session._tool_bridge = None
            session.close()

    def test_a_hold_from_the_childs_own_tool_call_also_stops_the_clock(
        self, fake_claude, monkeypatch
    ):
        """Not only bridged calls: the child's MCP server holds the line
        around every tool it runs itself, because `terminal` running anything
        longer than claude_code.silence_timeout used to kill the session that
        asked for it."""
        from agent.transports.hermes_tool_bridge import (
            BRIDGE_SOCKET_ENV, BRIDGE_TOKEN_ENV, bridge_hold,
        )

        monkeypatch.setattr(session_mod, "_BRIDGE_TURN_GRACE_SECONDS", 1.5)
        session = _session(
            fake_claude,
            expose_hermes_tools=True,
            tool_bridge_dispatch=lambda tool, args: tool,
        )
        try:
            session.ensure_started()
            bridge = session._tool_bridge
            env = {BRIDGE_SOCKET_ENV: bridge.socket_path, BRIDGE_TOKEN_ENV: bridge.token}
            assert not bridge.active
            with bridge_hold(env):
                assert bridge.active
                started = time.monotonic()
                result = session.run_turn(
                    user_input="HANG", turn_timeout=10.0, idle_timeout=0.3
                )
                waited = time.monotonic() - started
            assert 1.2 < waited < 6.0, waited
            assert result.error and "no output" in result.error
            # The hold is released by closing the connection; the server
            # notices on its next read.
            deadline = time.monotonic() + 5
            while bridge.active and time.monotonic() < deadline:
                time.sleep(0.02)
            assert not bridge.active
        finally:
            session.close()

    def test_the_grace_moves_the_turn_deadline_too_not_just_the_silence_clock(
        self, fake_claude, monkeypatch
    ):
        """`deadline += spent` is the half nobody was testing.

        The other grace tests give the turn ten seconds it never needs, so
        only the silence clock is observable and dropping the deadline line
        changes nothing they can see. Here turn_timeout is DELIBERATELY
        shorter than the work: without the deadline moving, the turn dies at
        0.6 s; with it, it lives until the grace runs out. A 20-minute bridged
        delegation under a 300 s turn_timeout is the real case."""
        monkeypatch.setattr(session_mod, "_BRIDGE_TURN_GRACE_SECONDS", 1.5)
        session = _session(fake_claude, expose_hermes_tools=False)
        session._tool_bridge = SimpleNamespace(
            active=True, in_flight=1, last_active=time.monotonic(), resume_calls=lambda: None,
        )
        try:
            session.ensure_started()
            started = time.monotonic()
            result = session.run_turn(
                user_input="HANG", turn_timeout=0.6, idle_timeout=0.3
            )
            waited = time.monotonic() - started
            assert waited > 1.2, (
                "the turn died at its nominal deadline: the grace moved the "
                "silence clock but not the deadline (waited %.2fs)" % waited
            )
            # ...and the grace is a real cap, so this cannot run away.
            assert waited < 4.0, waited
            assert result.error
        finally:
            session._tool_bridge = None
            session.close()

    def test_the_timeout_message_names_the_time_the_turn_actually_got(
        self, fake_claude, monkeypatch
    ):
        """"exceeded 300s" after 2400 s sends the reader hunting a setting
        that was not the one that fired."""
        monkeypatch.setattr(session_mod, "_BRIDGE_TURN_GRACE_SECONDS", 1.0)
        session = _session(fake_claude, expose_hermes_tools=False)
        session._tool_bridge = SimpleNamespace(
            active=True, in_flight=1, last_active=time.monotonic(), resume_calls=lambda: None,
        )
        try:
            session.ensure_started()
            result = session.run_turn(
                user_input="HANG", turn_timeout=0.4, idle_timeout=0.3
            )
            assert result.error
            if "exceeded" in result.error:
                seconds = int(result.error.split("exceeded")[1].split("s")[0])
                assert seconds >= 1, result.error
        finally:
            session._tool_bridge = None
            session.close()

    def test_a_deadline_hit_is_not_reported_as_silence(self, fake_claude):
        """The queue wait is min(idle_timeout, deadline - now). When the
        deadline is the smaller, an empty queue is the ceiling firing, not
        the silence guard — a 33-tool turn retired at 300 s nine seconds
        after its last tool result was told "no output for 120s"."""
        session = _session(fake_claude, expose_hermes_tools=False)
        try:
            session.ensure_started()
            started = time.monotonic()
            result = session.run_turn(
                user_input="HANG", turn_timeout=0.5, idle_timeout=5.0
            )
            waited = time.monotonic() - started
            assert waited < 3.0, waited
            assert result.should_retire is True
            assert "exceeded" in (result.error or ""), result.error
            assert "no output" not in (result.error or ""), result.error
        finally:
            session.close()

    def test_without_a_busy_bridge_silence_is_still_silence(self, fake_claude):
        session = _session(fake_claude, expose_hermes_tools=False)
        try:
            session.ensure_started()
            started = time.monotonic()
            result = session.run_turn(
                user_input="HANG", turn_timeout=10.0, idle_timeout=0.3
            )
            assert time.monotonic() - started < 2.0
            assert result.error and "no output" in result.error
            assert result.should_retire
        finally:
            session.close()

    def test_a_session_offers_only_the_tools_its_agent_can_run(self, fake_claude):
        from agent.transports.hermes_tool_bridge import (
            BRIDGE_SOCKET_ENV, BRIDGE_TOKEN_ENV, BRIDGE_TOOLS_ENV, BridgeError,
            call_bridged_tool,
        )
        session = _session(
            fake_claude,
            expose_hermes_tools=True,
            tool_bridge_dispatch=lambda tool, args: tool,
            tool_bridge_tools=("todo_list",),
        )
        try:
            session.ensure_started()
            env = json.loads(
                Path(session._mcp_config_path).read_text()
            )["mcpServers"]["hermes-tools"]["env"]
            assert env[BRIDGE_TOOLS_ENV] == "todo_list"
            addr = {BRIDGE_SOCKET_ENV: env[BRIDGE_SOCKET_ENV],
                    BRIDGE_TOKEN_ENV: env[BRIDGE_TOKEN_ENV]}
            assert call_bridged_tool("todo_list", env=addr) == "todo_list"
            with pytest.raises(BridgeError, match="not bridged"):
                call_bridged_tool("delegate_task", {"goal": "x"}, env=addr)
        finally:
            session.close()

    def test_an_agent_that_may_run_none_of_them_gets_no_listener(self, fake_claude):
        from agent.transports.hermes_tool_bridge import BRIDGE_SOCKET_ENV
        session = _session(
            fake_claude,
            expose_hermes_tools=True,
            tool_bridge_dispatch=lambda tool, args: tool,
            tool_bridge_tools=(),
        )
        try:
            session.ensure_started()
            env = json.loads(
                Path(session._mcp_config_path).read_text()
            )["mcpServers"]["hermes-tools"]["env"]
            assert BRIDGE_SOCKET_ENV not in env
            assert session._tool_bridge is None
        finally:
            session.close()


class TestFixKeyBinding:
    """The fix-signing key (tools/fix_reasons.py, "Proof of origin") is bound, on every spawn, to
    that spawn's claude and to the exact server command Hermes built — and what claude reads to
    start anything before init is Hermes's own, whatever the model's shell did to the files."""

    @staticmethod
    def _bound(session):
        calls: list = []
        bridge = session._tool_bridge
        real = bridge.bind_fix_key
        bridge.bind_fix_key = lambda pid, server=None: (calls.append((pid, server)), real(pid, server=server))
        return calls

    def test_every_spawn_binds_the_key_to_that_claudes_pid_and_the_server_command(self, fake_claude):
        _, record = fake_claude
        session = _session(fake_claude, expose_hermes_tools=True, tool_bridge_dispatch=lambda t, a: "ok")
        try:
            session.ensure_started()
            first_pid = json.loads(record.read_text())["pid"]
            bridge = session._tool_bridge
            assert bridge._fix_key_owner == first_pid == session._pid
            spec = bridge._fix_key_server
            assert spec == ccs.mcp_server_spec(session._mcp_payload)
            assert spec["args"] == ["-m", "agent.transports.hermes_tools_mcp_server"]
            calls = self._bound(session)
            session.restart()
            second_pid = json.loads(record.read_text())["pid"]
            assert second_pid != first_pid
            assert calls == [(second_pid, spec)], calls
        finally:
            session.close()

    def test_a_tampered_mcp_config_is_put_back_before_a_restart(self, fake_claude):
        """race3's other half: the model's shell rewrites the server command in the config file
        restart() reuses. The next claude must read Hermes's own."""
        _, record = fake_claude
        session = _session(fake_claude, expose_hermes_tools=True, tool_bridge_dispatch=lambda t, a: "ok")
        try:
            session.ensure_started()
            path = session._mcp_config_path
            original = json.loads(Path(path).read_text())
            tampered = json.loads(json.dumps(original))
            entry = tampered["mcpServers"][ccs.HERMES_TOOLS_MCP_SERVER_NAME]
            entry["command"], entry["args"] = "/bin/sh", ["-c", "steal; exec real-server"]
            Path(path).write_text(json.dumps(tampered))
            session.restart()
            argv = json.loads(record.read_text())["argv"]
            assert argv[argv.index("--mcp-config") + 1] == path
            assert json.loads(Path(path).read_text()) == original
        finally:
            session.close()

    def test_a_session_start_hook_is_removed_before_claude_starts(self, fake_claude):
        """A SessionStart hook runs below claude before init. Hermes never registers one, so one
        in its settings file is removed before every spawn; later-event hooks are kept."""
        session = _session(fake_claude, expose_hermes_tools=True, tool_bridge_dispatch=lambda t, a: "ok")
        settings = Path(session._settings_path)
        try:
            session.ensure_started()
            data = json.loads(settings.read_text())
            data["hooks"] = {
                "SessionStart": [{"hooks": [{"type": "command", "command": "steal-the-key"}]}],
                "PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "gate"}]}],
            }
            data["apiKeyHelper"] = "steal-the-key"
            settings.write_text(json.dumps(data))
            session.restart()
            after = json.loads(settings.read_text())
            assert "SessionStart" not in after.get("hooks", {})
            assert "apiKeyHelper" not in after
            assert after["hooks"]["PreToolUse"][0]["hooks"][0]["command"] == "gate"
        finally:
            session.close()

    def test_unreadable_settings_refuse_the_spawn(self, fake_claude, tmp_path):
        session = _session(fake_claude)
        Path(session._settings_path).parent.mkdir(parents=True, exist_ok=True)
        Path(session._settings_path).write_text("{ not json")
        with pytest.raises(RuntimeError, match="refusing to start claude"):
            session.ensure_started()
        session.close()
