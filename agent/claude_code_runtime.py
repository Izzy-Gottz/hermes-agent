"""Claude Code runtime — hand a turn to a ``claude -p`` subprocess (#25267).

Mirror of :mod:`agent.codex_runtime.run_codex_app_server_turn` for the
``claude_code`` api_mode: the official Claude CLI owns the model loop and its
native tools, Hermes' tools reach it over stdio MCP, and the CLI's stream-json
events are projected back into Hermes' ``messages`` list so memory review,
session persistence, and every gateway keep working unchanged.

Sites that string-compare ``"codex_app_server"`` and what this runtime does
about each (grep ``codex_app_server`` to audit):

  MIRRORED
    agent/conversation_loop.py   dispatch           -> ``elif api_mode == "claude_code"``
    run_agent.py                 _run_*_turn         -> ``_run_claude_code_turn`` forwarder
    run_agent.py                 interrupt()         -> forwards to ``_claude_code_session.request_interrupt``
    run_agent.py                 close()             -> closes ``_claude_code_session``
    agent/agent_init.py          valid api_mode set  -> ``"claude_code"`` added
    agent/agent_init.py          checkpoint refusal  -> Claude Code compacts its own context, same as codex
    agent/agent_init.py          client construction -> no OpenAI client; ``agent.client = None``
    agent/turn_context.py        preflight compress  -> skipped (native compaction; == ``codex_app_server_auto: native``)
    agent/turn_context.py        api-bytes stamp     -> skipped (the CLI never sees ``api_messages``)
    agent/conversation_compression.py compress_context -> no-op boundary (native compaction only)
    agent/background_review.py   _run_review_in_thread -> still refused on claude_code for EVERY
                                                        caller (automatic, /refine, CLI command).
                                                        Its stated reason — that a forked `claude`
                                                        cannot reach `memory` — stopped being true
                                                        with the tool bridge; what still argues for
                                                        the refusal is cost: the fork is a second
                                                        `claude` process, its own bridge and its own
                                                        registry slot, per review.
    tui_gateway/server.py        image_routing       -> forces text mode for codex_app_server; the
                                                        claude transport forwards base64 image parts as
                                                        stream-json image blocks (_coerce_input_blocks),
                                                        http(s) image URLs still degrade to a placeholder
    hermes_cli/runtime_provider.py _VALID_API_MODES  -> ``"claude_code"`` added; ``claude-code`` provider resolves
                                                        with no base_url / api_key

  NOT MIRRORED (deliberately)
    run_agent.py                 steer()             -> codex has ``turn/steer``; stream-json has no
                                                        equivalent. Falls through to the default
                                                        next-turn queue.
    agent/conversation_compression.py _compress_context_via_codex_app_server
                                                     -> ``compression.codex_app_server_auto: hermes``
                                                        has no analogue; Claude Code exposes no compact RPC.
    agent/native_compaction.py                       -> codex-only accounting for the above.
    hermes_cli/codex_runtime_switch.py, commands.py, banner.py, cli.py /codex-runtime,
    gateway/slash_commands.py, codex_runtime_plugin_migration.py
                                                     -> codex-specific opt-in UX (``model.openai_runtime``).
                                                        claude_code is selected by provider, not a switch.
    hermes_cli/config_defaults.py, gateway/run.py    -> ``compression.codex_app_server_auto`` config key.
                                                        claude_code behaves as the ``native`` value of
                                                        that knob, permanently: the CLI auto-compacts
                                                        its own context, Hermes never summarizes the
                                                        local mirror, and there is no ``hermes``/``off``
                                                        analogue because the CLI exposes no compact RPC.
    agent/transports/hermes_tools_mcp_server.py      -> docstring mentions only; shared as-is.

Formerly a gap shared with the codex runtime, now closed for this one: the
Hermes tools that need the live agent loop (``memory``, ``delegate_task``,
``session_search``, ``todo``) are exposed over MCP and forwarded back to this
process over a Unix socket, so they run on the agent that owns the session —
and a subagent is therefore built with this agent's provider, model and
Claude Code credential rather than from nothing. See
``agent/transports/hermes_tool_bridge.py`` and ``make_tool_bridge_dispatch``
below. The codex runtime spawns the same MCP server and could gain the same
thing, but not for free: its hermes-tools entry is written once into a static
``~/.codex/config.toml`` (``hermes_cli/codex_runtime_plugin_migration.py``),
while a socket address and token are minted per session — so it needs either a
per-session rewrite of that file or a stable re-bindable socket, a bridge
started somewhere in ``agent/codex_runtime.py``, and a ``tool_timeout_sec``
above the bridge's own ceiling (it pins 600 s).

TODO: background memory/skill review is still skipped on this runtime (the
guard lives in ``agent/background_review._run_review_in_thread`` so every
caller — automatic, ``/refine``, CLI command — converges on it). The stateless
``memory`` MCP tool that used to be the proposed fix is no longer the right
shape: ``memory`` reaches the live store over the bridge now. What remains to
decide is whether a review fork — a second ``claude``, its own bridge, its own
registry slot — is worth its cost per turn.

Isolation contract (HIGH-2 in review): the child is a Hermes-owned Claude
Code — ``CLAUDE_CONFIG_DIR=$HERMES_HOME/claude-code``, cwd
``$HERMES_HOME/claude-code/workspace`` (or ``claude_code.cwd``),
``--setting-sources ""`` + ``--settings $HERMES_HOME/claude-code/settings.json``
(deny list), ``--strict-mcp-config``, auto-memory off, and its own
setup-token credential in ``$CLAUDE_CODE_OAUTH_TOKEN``. The user's
``~/.claude`` (hooks, plugins, memory, transcripts, interactive login) is never
read or written.
"""

from __future__ import annotations

import atexit
import glob
import hashlib
import logging
import os
import shutil
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


def combined_system_prompt(agent) -> str:
    """The system prompt a chat_completions provider would receive.

    ``conversation_loop`` sends ``_cached_system_prompt`` followed by
    ``ephemeral_system_prompt`` (the gateway's per-request ``system`` message —
    for the api_server path that is the caller's whole prompt) joined by a
    blank line. The child must see exactly that, so the same combination is
    baked into ``--append-system-prompt-file``.
    """
    base = getattr(agent, "_cached_system_prompt", None) or ""
    ephemeral = getattr(agent, "ephemeral_system_prompt", None) or ""
    if ephemeral:
        return (base + "\n\n" + ephemeral).strip()
    return base.strip()


# ---------------------------------------------------------------------------
# Warm-process registry
#
# api_server builds a fresh AIAgent per request (stateless by design; history
# reloads from state.db). Caching the session on the agent instance therefore
# spawned a new `claude` + warm-up per request and lost the prompt-cache
# warmth the runtime exists for. Sessions are keyed by the Hermes session id
# (the same key the CLI session id is derived from) and shared across agent
# instances. Turns are serialised per session; idle processes are evicted.
# ---------------------------------------------------------------------------

DEFAULT_REGISTRY_IDLE_SECONDS = 600.0
DEFAULT_MAX_SESSIONS = 8
_REGISTRY_SWEEP_INTERVAL = 30.0
#: Respawn rate guard: more than this many prompt-driven respawns inside the
#: window means the caller's system prompt changes on (nearly) every request,
#: which defeats the warm process and the prompt cache.
_RESPAWN_WARN_COUNT = 3
_RESPAWN_WARN_WINDOW = 60.0
#: Temp files older than this in the config dir are leftovers from a crashed
#: or pre-registry process and are removed on startup.
_STALE_TEMP_AGE_SECONDS = 24 * 3600
#: How long a second request for the same session waits for the in-flight
#: turn before giving up with a clear error.
#:
#: A *person's* message waits far longer than this (``_turn_lock_wait_for``):
#: on 2026-09-15 two messages typed while a turn ran came back to the owner's
#: screen as "another turn is still running for session 1e495ecf-d44; try
#: again" — an internal string, in the chat, as though it were Moe's reply.
#: 15 s is the right bound for an auxiliary caller that can come back later
#: and the wrong one for someone who has just spoken: they would rather queue
#: behind the turn ahead of them than be told to try again.
_TURN_LOCK_WAIT_SECONDS = 15.0
#: How long a PERSON's turn waits for the one ahead of it
#: (``claude_code.turn_lock_wait`` overrides). Two minutes covers an ordinary
#: turn, so a second message is simply answered when the first finishes — and
#: it is still a bound, because silently waiting out a 30-minute research turn
#: is its own kind of broken. Past it the person gets a sentence.
_LIVE_TURN_LOCK_WAIT_SECONDS = 120.0


@dataclass
class _RegistryEntry:
    session: Any = None
    turn_lock: threading.Lock = field(default_factory=threading.Lock)
    last_used: float = field(default_factory=time.monotonic)
    # Construction happens OUTSIDE the registry lock (config + session-map
    # reads); ``ready`` gates readers until ``session`` is populated.
    ready: threading.Event = field(default_factory=threading.Event)
    respawn_times: list = field(default_factory=list)
    respawn_warned: bool = False
    # A conversation the host named in ``prewarm_session_keys``: the one a
    # person is waiting on. Evicted last (see ``_evict_lru_locked``).
    kept_warm: bool = False


_REGISTRY: Dict[str, _RegistryEntry] = {}
_REGISTRY_LOCK = threading.Lock()
_SWEEPER_STARTED = False

# Why a session that is no longer in the registry left it, so the spawn that
# replaces it can say so. A warm child lost between turns is ~6 s on the next
# one, and until this was kept every such spawn was logged without a cause:
# on one Mac, 26 of 32 respawns under a spoken turn had none in any log.
# Bounded; a key is read once, by the spawn it explains.
_GONE: "OrderedDict[str, tuple]" = OrderedDict()
_GONE_LOCK = threading.Lock()
_GONE_MAX = 64


def _note_gone(key: Optional[str], why: str) -> None:
    if not key:
        return
    with _GONE_LOCK:
        _GONE.pop(key, None)
        _GONE[key] = (why, time.monotonic())
        while len(_GONE) > _GONE_MAX:
            _GONE.popitem(last=False)


def _spawn_reason_for(agent, key: Optional[str]) -> str:
    """Why a session is being built for ``key`` now: what took the last one,
    or that there never was one in this process."""
    gone = None
    if key:
        with _GONE_LOCK:
            gone = _GONE.pop(key, None)
    if gone is not None:
        return f"{gone[0]} {time.monotonic() - gone[1]:.0f}s ago"
    try:
        resumes = bool(_claude_code_config().get("resume", True)) and _has_transcript(agent)
    except Exception:
        resumes = False
    # A transcript with no process and no record of one leaving: this process
    # is younger than the conversation — the gateway restarted under it.
    return "first-in-this-process (conversation resumes)" if resumes else "first (new conversation)"



def _registry_key(agent) -> Optional[str]:
    """The warm process this agent's turn runs in.

    The Hermes session id, plus a *lane* for an agent that borrows that id
    without being the conversation. ``build_cache_parity_fork`` gives the
    background memory/skill review (and ``/btw``, and ``/refine``) the
    parent's ``session_id`` on purpose — it buys a byte-exact prompt-cache
    prefix — but on this runtime the session id is also the name of a
    *process*, and sharing it made the review take the conversation's warm
    ``claude`` and its turn lock. Measured on the owner's Mac, 2026-09-15:
    the review started 70 ms after the reply, respawned the conversation's
    child (its system prompt differs), and the two messages the owner typed
    in the next 74 s were both refused with "another turn is still running
    for session 1e495ecf-d44; try again" — which is what the owner read on
    the island, verbatim. A lane gives the fork its own process, so a background
    agent can never stand between a person and their assistant, and the
    conversation keeps the warm child it had.
    """
    sid = str(getattr(agent, "session_id", "") or "").strip()
    if not sid:
        return None
    lane = str(getattr(agent, "_claude_code_lane", "") or "").strip()
    return f"{sid}#{lane}" if lane else sid


def _is_live_turn(agent) -> bool:
    """False for an agent in a lane — every lane is a background caller."""
    return not str(getattr(agent, "_claude_code_lane", "") or "").strip()


def _turn_lock_wait_for(agent) -> float:
    """Seconds to wait for the session's turn lock.

    A background caller gets ``_TURN_LOCK_WAIT_SECONDS`` and is expected to
    come back. A person's turn waits for the running turn to finish, because
    "wait your place in the queue" is what someone who just spoke expects and
    an error string is not.
    """
    if not _is_live_turn(agent):
        return _TURN_LOCK_WAIT_SECONDS
    try:
        configured = float(_claude_code_config().get("turn_lock_wait") or 0.0)
    except (TypeError, ValueError):
        configured = 0.0
    return configured if configured > 0 else _LIVE_TURN_LOCK_WAIT_SECONDS


def _start_sweeper_locked() -> None:
    global _SWEEPER_STARTED
    if _SWEEPER_STARTED:
        return
    _SWEEPER_STARTED = True

    def _sweep_forever() -> None:
        while True:
            time.sleep(_REGISTRY_SWEEP_INTERVAL)
            try:
                sweep_idle_sessions(_idle_timeout_from_config())
            except Exception:
                logger.debug("claude-code registry sweep failed", exc_info=True)

    threading.Thread(target=_sweep_forever, daemon=True, name="claude-code-registry").start()


def _max_sessions_from_config() -> int:
    try:
        value = int(_claude_code_config().get("max_sessions") or DEFAULT_MAX_SESSIONS)
    except (TypeError, ValueError):
        value = DEFAULT_MAX_SESSIONS
    return max(1, value)


def _idle_timeout_from_config() -> float:
    try:
        return float(_claude_code_config().get("idle_timeout") or DEFAULT_REGISTRY_IDLE_SECONDS)
    except (TypeError, ValueError):
        return DEFAULT_REGISTRY_IDLE_SECONDS


def sweep_idle_sessions(idle_seconds: float, *, now: Optional[float] = None) -> int:
    """Close and drop every registered session idle for ``idle_seconds``.
    Sessions with a turn in flight are never evicted. Returns the count.

    Unclaimed spares age out on the same clock, each on its own. A spare costs
    about as much resident memory as any other warm child (~370 MB here, CLI
    plus its MCP server), and one nobody has come for in hours is a bet that
    has already lost — the next turn of its profile re-mints it anyway.
    """
    now = time.monotonic() if now is None else now
    with _SPARE_LOCK:
        stale = [
            (key, spare) for key, spare in _SPARES.items()
            if (now - spare.minted_at) >= idle_seconds
        ]
    for key, spare in stale:
        logger.info(
            "claude-code: dropping a spare nobody came for (profile %s, pid %s, warm for %.0fs)",
            _profile_label(key), spare.session.pid, now - spare.minted_at,
        )
        drop_spare(key)
    victims: list[tuple[str, _RegistryEntry]] = []
    with _REGISTRY_LOCK:
        for key, entry in list(_REGISTRY.items()):
            if now - entry.last_used < idle_seconds:
                continue
            if not entry.turn_lock.acquire(blocking=False):
                continue  # a turn is running
            try:
                victims.append((key, _REGISTRY.pop(key)))
            finally:
                entry.turn_lock.release()
    for key, entry in victims:
        logger.info("claude-code: evicting idle session %s (pid %s)", key[:12], entry.session.pid)
        _note_gone(key, "evicted-idle")
        try:
            entry.session.close()
        except Exception:
            pass
    return len(victims)


def release_lane_session(agent) -> bool:
    """Close the process a LANED agent ran in; no-op for the conversation.

    A background fork's ``claude`` is a second ~370 MB child. It has nothing
    to be warm for — the next review forks again — and left in the registry it
    counts against ``max_sessions`` and can evict a live conversation. The
    guard is what makes this safe to call from a fork's teardown: an agent
    with no lane IS the conversation, and closing that is the bug this whole
    change exists to prevent. Returns whether a session was closed.
    """
    if _is_live_turn(agent):
        return False
    key = _registry_key(agent)
    if not key:
        return False
    with _REGISTRY_LOCK:
        entry = _REGISTRY.get(key)
    if entry is None:
        return False
    # Never close a process mid-turn: another thread in this lane may still be
    # inside ``run_turn``. The idle sweeper collects what we leave behind.
    if not entry.turn_lock.acquire(blocking=False):
        return False
    try:
        with _REGISTRY_LOCK:
            if _REGISTRY.get(key) is not entry:
                return False
            _REGISTRY.pop(key, None)
            _note_gone(key, "lane-released")
    finally:
        entry.turn_lock.release()
    logger.info("claude-code: closing the %s lane's session (pid %s)",
                key.split("#", 1)[-1], getattr(entry.session, "pid", None))
    try:
        if entry.session is not None:
            entry.session.close()
    except Exception:
        logger.debug("claude-code: lane session close failed", exc_info=True)
    return True


def evict_session(key: Optional[str], why: str = "retired") -> None:
    """Drop and close the registered session for ``key`` (retire / close)."""
    if not key:
        return
    with _REGISTRY_LOCK:
        entry = _REGISTRY.pop(key, None)
    if entry is not None and entry.session is not None:
        _note_gone(key, why)
        try:
            entry.session.close()
        except Exception:
            pass


def _shutdown_registry() -> None:
    """atexit: close every warm child and unlink its temp prompt/MCP files."""
    drop_spare()
    with _REGISTRY_LOCK:
        keys = list(_REGISTRY)
    for key in keys:
        evict_session(key)


atexit.register(_shutdown_registry)

_STALE_TEMP_PRUNED = False


def prune_stale_temp_files(config_dir: str, *, max_age: float = _STALE_TEMP_AGE_SECONDS) -> int:
    """Remove ``system-prompt-*.md`` / ``hermes-claude-mcp-*.json`` leftovers
    older than ``max_age`` seconds (crashed processes, pre-registry code).
    Files younger than that may belong to a live child and are kept."""
    removed = 0
    cutoff = time.time() - max_age
    for pattern in ("system-prompt-*.md", "hermes-claude-mcp-*.json"):
        for path in glob.glob(os.path.join(config_dir, pattern)):
            try:
                if os.path.getmtime(path) < cutoff:
                    os.unlink(path)
                    removed += 1
            except OSError:
                pass
    removed += _prune_bridge_dirs(config_dir, cutoff)
    if removed:
        logger.info("claude-code: removed %d stale temp file(s) from %s", removed, config_dir)
    return removed


#: A bridge directory younger than this is left alone by a sweep, even with no
#: socket in it: `_bind_path` creates the directory a moment before it binds,
#: and another session sweeping in that window would delete a bridge that is
#: about to work.
_BRIDGE_SWEEP_MIN_AGE_SECONDS = 60.0


def sweep_dead_bridges(config_dir: str, *, now: Optional[float] = None) -> int:
    """Remove ``bridge-*/`` directories whose socket nothing answers on.

    Mirrors :func:`agent.transports.claude_code_session.sweep_stale_mcp_configs`
    and runs at the same moment, for the same reason: a process that was
    killed rather than closed leaves its artefacts behind, and the 24-hour
    prune is too slow to keep the config dir honest. Liveness is a connect,
    not an age — a socket's mtime is fixed at bind, so an old-but-live bridge
    would otherwise be swept out from under a working session.
    """
    now = time.time() if now is None else now
    cutoff = now - _BRIDGE_SWEEP_MIN_AGE_SECONDS
    removed = _prune_bridge_dirs(config_dir, cutoff)
    # A bridge whose HERMES_HOME was too deep for sun_path, or whose bind
    # failed there, lives in the system temp dir instead — invisible to a
    # sweep that only looks in the config dir, and so leaked forever.
    fallback = tempfile.gettempdir()
    if os.path.abspath(fallback) != os.path.abspath(config_dir):
        removed += _prune_bridge_dirs(fallback, cutoff, ours_only=True)
    return removed


def _prune_bridge_dirs(config_dir: str, cutoff: float, *, ours_only: bool = False) -> int:
    """Remove ``bridge-*/`` directories left by a killed process.

    A tool bridge removes its own directory on close, so one still here
    belongs to a process that was killed instead. Age alone is NOT enough to
    decide that: a socket's mtime is fixed at bind, so a session that has
    simply been alive a long time would eventually have its live socket
    unlinked and its four bridged tools would start failing with ENOENT and no
    server-side signal at all. So an old directory whose socket still answers
    is left exactly where it is.
    """
    from agent.transports.hermes_tool_bridge import socket_is_live

    removed = 0
    for path in glob.glob(os.path.join(config_dir, "bridge-*")):
        if not os.path.isdir(path):
            continue
        try:
            info = os.stat(path)
            if info.st_mtime >= cutoff:
                continue
            # In a shared directory (/tmp), never touch another user's.
            if ours_only and info.st_uid != os.getuid():
                continue
        except OSError:
            continue
        if socket_is_live(os.path.join(path, "s.sock")):
            continue
        try:
            shutil.rmtree(path, ignore_errors=True)
            removed += 1
        except OSError:
            pass
    return removed


def _prune_stale_temp_files_once() -> None:
    global _STALE_TEMP_PRUNED
    if _STALE_TEMP_PRUNED:
        return
    _STALE_TEMP_PRUNED = True
    try:
        from agent.transports.claude_code_session import claude_code_home

        prune_stale_temp_files(claude_code_home())
    except Exception:
        logger.debug("claude-code: stale temp prune failed", exc_info=True)


def registered_session_count() -> int:
    with _REGISTRY_LOCK:
        return len(_REGISTRY)


class TurnInFlightError(RuntimeError):
    """A second request for a session arrived while a turn was running."""


# ---------------------------------------------------------------------------
# Pre-warmed spare
#
# The cold cost of a conversation is not the `claude` binary — that boots in
# ~0.1 s. It is the MCP servers connecting inside it and the warm-up round
# trip the CLI needs before it will answer anything, and NOTHING about either
# depends on which conversation is about to arrive. Measured on this machine,
# Claude Code 2.1.252, four MCP servers:
#
#     first turn of a new conversation      4.0 s
#     second turn of the same conversation  1.4 s
#
# `--session-id` pins a FRESH session at spawn, so a whole process can be
# booted, connected and warmed while nobody is waiting, then handed to
# whichever conversation turns up. `--input-format stream-json` is what makes
# it wait: a plain `-p` child reads EOF on empty stdin and exits.
#
# A spare is only usable by an agent whose spawn-time settings match it: the
# system prompt is baked in with --append-system-prompt-file, the mcp-config
# (and so the bridged tool set) is read at spawn, and cwd/model/permission
# mode cannot change afterwards. A mismatch is not a bug — the spare is left
# for whoever it fits and the session built the old way, today's cost.
#
# A small pool keyed by PROFILE — (spawn signature, sha256 of the system
# prompt) — not one slot. One slot was minted in the image of whichever turn
# ended first, and a host that opens more than one fresh-session profile per
# launch never got to use it: Moe opens two (a voice brain with a 52,012-byte
# prompt and a one-word probe with a 28 KB one, "Answer with one word."), the
# probe's turn ends first, the slot is the probe's for the rest of the
# process, and the brain — the conversation the spare exists for — went cold
# every time. Measured in agent.log: 7 takes in 314 sessions. Each spare
# holds a full CLI plus its MCP servers (~370 MB), so the pool is bounded by
# ``claude_code.prewarm_spares`` (default 2), the oldest is replaced when a
# new profile pushes it over, the idle sweep reaps each stale one and every
# one is closed at exit — Claude Code's own daemon leaked 64 processes and
# 7 GB over six weeks by not doing that. Subagents never mint: every
# delegation is its own short-lived session with its own narrowed prompt and
# a spare in its image would only ever displace a conversation's.
# ---------------------------------------------------------------------------

_UNSET = object()

_SPARE_LOCK = threading.Lock()
# Profile key -> spare, in mint order (oldest first). ``OrderedDict`` so the
# eviction victim is simply the first item.
_SPARES: "OrderedDict[tuple, _Spare]" = OrderedDict()
# Profile keys with a build in flight. A set, not a flag: two profiles may
# legitimately be booting at once, and a second request for the SAME profile
# must not start a second child.
_SPARE_BUILDING: set = set()
DEFAULT_PREWARM_SPARES = 2


@dataclass
class _Spare:
    session: Any
    system_prompt: str
    signature: tuple
    key: tuple = ()
    minted_at: float = field(default_factory=time.monotonic)


def _spare_enabled() -> bool:
    """``claude_code.prewarm`` (default on)."""
    value = _claude_code_config().get("prewarm", True)
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "no", "off", ""}
    return bool(value)


def _prewarm_spares_from_config() -> int:
    """``claude_code.prewarm_spares`` (default 2): how many profiles may have
    a warm spare at once. 0 disables minting without touching ``prewarm``."""
    try:
        value = int(_claude_code_config().get("prewarm_spares", DEFAULT_PREWARM_SPARES))
    except (TypeError, ValueError):
        value = DEFAULT_PREWARM_SPARES
    return max(0, value)


def _prewarm_session_keys_from_config() -> Optional[frozenset]:
    """``claude_code.prewarm_session_keys``: the gateway session keys
    (``X-Hermes-Session-Key``) whose conversations may mint a spare. Unset or
    empty means every conversation may, which is the behaviour before it.

    A spare's warm-up is a real model turn — measured on a Claude plan, about
    38k tokens written to the prompt cache each — and a host that opens many
    short-lived session keys (a meeting's action scan, a capability probe, a
    dictation rewrite) mints spares in their image that nobody comes for:
    72 minted, 5 taken, on one Mac over four days. A host names the one
    conversation worth keeping a process warm for."""
    raw = _claude_code_config().get("prewarm_session_keys")
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        return None
    keys = frozenset(str(k).strip() for k in raw if str(k).strip())
    return keys or None


def _may_mint_for(agent) -> bool:
    """Whether ``agent``'s conversation is one ``prewarm_session_keys`` names."""
    allowed = _prewarm_session_keys_from_config()
    if allowed is None:
        return True
    return str(getattr(agent, "_gateway_session_key", "") or "").strip() in allowed


#: Platforms whose sessions are not a person's chat: the local CLI/TUI, the
#: API socket a host app owns (its one-off requests open a session each),
#: machine-made traffic, and delegated children.
_NOT_A_CHAT_PLATFORMS = frozenset({"api_server", "local", "cron", "webhook", "subagent"})


def _keep_warm_chats() -> bool:
    """``claude_code.keep_warm_chats`` (default false: upstream's plain LRU)."""
    value = _claude_code_config().get("keep_warm_chats", False)
    return value is True or (isinstance(value, str) and value.strip().lower() in ("true", "yes", "1", "on"))


def _is_chat(agent) -> bool:
    """A conversation that arrived from a chat app (Telegram, WhatsApp, a
    relay, ...). Its gateway session key carries the chat id, so
    ``prewarm_session_keys`` cannot name it; the platform can."""
    platform = getattr(agent, "platform", None)
    name = str(getattr(platform, "value", platform) or "").strip()
    return bool(name) and name not in _NOT_A_CHAT_PLATFORMS


def _kept_warm(agent) -> bool:
    """Whether ``agent`` is a conversation the host asked to keep warm — and
    so evicted last: one named in ``prewarm_session_keys``, or, with
    ``keep_warm_chats``, any chat-app conversation. Neither set names nobody,
    which is the plain LRU there was before. Never a lane or a subagent: those
    borrow a conversation's key without being it. Keeping a chat warm never
    mints a spare for it (that stays ``prewarm_session_keys``' alone)."""
    if not _is_live_turn(agent) or _is_subagent(agent):
        return False
    if _keep_warm_chats() and _is_chat(agent):
        return True
    if _prewarm_session_keys_from_config() is None:
        return False
    return _may_mint_for(agent)


def _is_subagent(agent) -> bool:
    """A delegated child: its own session, its own narrowed prompt, gone in
    a minute. It neither mints a spare nor takes one meant for a
    conversation."""
    if str(getattr(agent, "platform", "") or "") == "subagent":
        return True
    return bool(getattr(agent, "_parent_session_id", None))


def _spare_signature(agent) -> tuple:
    """What must match for a spare to be usable by ``agent``.

    Everything here is fixed at spawn and cannot be rebound afterwards.
    Deliberately NOT included: the Hermes session id (that is what claiming
    assigns) and the dispatch callable (``rebind`` re-points it per turn).
    """
    cfg = _claude_code_config()
    return (
        str(getattr(agent, "model", "") or ""),
        str(cfg.get("cwd") or ""),
        str(cfg.get("permission_mode") or ""),
        bool(cfg.get("native_tools", False)),
        bool(cfg.get("expose_hermes_tools", True)),
        os.environ.get("HERMES_TERMINAL_SECURITY_MODE", "auto"),
        tuple(bridged_tools_for(agent)),
    )


def _prompt_digest(prompt: str) -> str:
    return hashlib.sha256((prompt or "").encode("utf-8", "surrogatepass")).hexdigest()


def _spare_key(agent, prompt: Optional[str] = None) -> tuple:
    """The pool key for ``agent``'s profile: spawn signature plus the digest
    of the system prompt that will be baked into the child. Two agents with
    the same key can use each other's spare; nothing else can."""
    if prompt is None:
        prompt = combined_system_prompt(agent)
    return (_spare_signature(agent), _prompt_digest(prompt))


def _profile_label(key: tuple) -> str:
    """Short, log-friendly name for a profile key: prompt digest prefix."""
    try:
        return str(key[1])[:10]
    except (IndexError, TypeError):
        return "?"


def _has_transcript(agent) -> bool:
    """Whether ``agent``'s conversation already has a CLI transcript to resume.

    Resolved exactly the way :class:`ClaudeCodeSession` resolves it — the id
    map wins over the deterministic ``uuid5``, because a session whose resume
    was once rejected has been rotated onto a fresh id and the map is the only
    record of it. Asking the wrong id would report "no history" for precisely
    the conversations that have the most.
    """
    from agent.transports.claude_code_session import (
        claude_code_home,
        load_session_map,
        resume_transcript_exists,
    )

    # The registry key, not the bare session id: a lane has a transcript of
    # its own, and asking under the conversation's key would answer for the
    # conversation — "yes, there is history" — about a process that has none.
    key = _registry_key(agent)
    if not key:
        return False
    config_dir = claude_code_home()
    try:
        mapped = load_session_map(config_dir).get(key)
    except Exception:
        logger.debug("claude-code: session map unreadable", exc_info=True)
        mapped = None
    try:
        return resume_transcript_exists(config_dir, mapped or _claude_session_id_for(agent))
    except Exception:
        logger.debug("claude-code: transcript lookup failed", exc_info=True)
        return False


def take_spare(agent) -> Optional[Any]:
    """A warm session for ``agent``'s profile, or ``None`` to build one the
    usual way. Spares belonging to other profiles are never touched."""
    if not _spare_enabled() or _is_subagent(agent):
        return None
    # A spare spawns on a CLI session id nobody has a transcript for, and
    # ``claim`` writes that id into the session map under this conversation's
    # key — where it wins over the deterministic id on every later start. Give
    # one to a conversation that already has history and the history is
    # orphaned: the resume finds the spare's near-empty transcript instead,
    # permanently, because the map entry outlives the process. Conversations
    # leave the registry routinely (``max_sessions`` evicts the least recent, a
    # restart drops all of them) and come back through this very branch, so
    # this is the ordinary path, not a corner. The spare is not wasted — it
    # stays warm for a conversation that has nothing to lose.
    if bool(_claude_code_config().get("resume", True)) and _has_transcript(agent):
        logger.info(
            "claude-code: this conversation has a transcript to resume; "
            "building it a session of its own and leaving the spare warm"
        )
        return None
    wanted_prompt = combined_system_prompt(agent)
    key = _spare_key(agent, wanted_prompt)
    with _SPARE_LOCK:
        spare = _SPARES.pop(key, None)
        others = len(_SPARES)
    if spare is None:
        logger.debug(
            "claude-code: no spare for profile %s (%d warm for other profiles)",
            _profile_label(key), others,
        )
        return None
    session = spare.session
    if not session.is_alive() or getattr(session, "_closed", False):
        logger.info(
            "claude-code: the spare for profile %s had died; building fresh",
            _profile_label(key),
        )
        try:
            session.close()
        except Exception:
            pass
        return None
    if spare.signature != _spare_signature(agent) or spare.system_prompt != wanted_prompt:
        # Only reachable through a sha256 collision or a signature that
        # changed under a stable digest; keep the byte-equal check because it
        # is cheap and the alternative is a child answering with the wrong
        # prompt. Put it back for whoever it does fit.
        with _SPARE_LOCK:
            if key not in _SPARES:
                _SPARES[key] = spare
                spare = None
        if spare is not None:
            try:
                spare.session.close()
            except Exception:
                logger.debug("claude-code: closing a surplus spare failed", exc_info=True)
        logger.debug("claude-code: the spare keyed for this caller does not match; left warm")
        return None
    logger.info(
        "claude-code: this conversation took the warm spare for profile %s "
        "(pid %s, warm for %.0fs; %d spare(s) left for other profiles)",
        _profile_label(key), session.pid, time.monotonic() - spare.minted_at, others,
    )
    return session


def refill_spare(agent) -> None:
    """Boot a spare for ``agent``'s profile in the background, if there isn't
    one and none is being built.

    Called after a claim and at the end of a turn: by the time the user starts
    their NEXT conversation, the process it will run in is already answering.
    When the pool is over ``prewarm_spares`` after the new one lands, the
    oldest spare is closed to make room — a profile that has not been asked
    for since before the others is the one least likely to be asked for next.
    """
    if not _spare_enabled() or _is_subagent(agent) or not _may_mint_for(agent):
        return
    limit = _prewarm_spares_from_config()
    if limit <= 0:
        return
    prompt = combined_system_prompt(agent)
    signature = _spare_signature(agent)
    key = (signature, _prompt_digest(prompt))
    with _SPARE_LOCK:
        if key in _SPARES or key in _SPARE_BUILDING:
            return
        _SPARE_BUILDING.add(key)

    def _build() -> None:
        session = None
        evicted: list[_Spare] = []
        try:
            session = _build_session(agent, session_key=None)
            session.ensure_started()
            pid = session.pid
            with _SPARE_LOCK:
                if key not in _SPARES:
                    _SPARES[key] = _Spare(session, prompt, signature, key)
                    session = None
                    while len(_SPARES) > limit:
                        _, oldest = _SPARES.popitem(last=False)
                        evicted.append(oldest)
                warm = len(_SPARES)
            if session is not None:      # someone else won the race
                session.close()
            else:
                logger.info(
                    "claude-code: a spare session is warm and waiting for profile %s "
                    "(pid %s; %d/%d spare(s) warm)",
                    _profile_label(key), pid, warm, limit,
                )
            for old in evicted:
                logger.info(
                    "claude-code: spare pool full (prewarm_spares=%d); replacing the "
                    "oldest spare, profile %s (pid %s, warm for %.0fs), with profile %s",
                    limit, _profile_label(old.key), old.session.pid,
                    time.monotonic() - old.minted_at, _profile_label(key),
                )
                try:
                    old.session.close()
                except Exception:
                    logger.debug("claude-code: closing an evicted spare failed", exc_info=True)
        except Exception:
            logger.info(
                "claude-code: could not pre-warm a spare for profile %s; conversations "
                "will start cold", _profile_label(key), exc_info=True,
            )
            if session is not None:
                try:
                    session.close()
                except Exception:
                    pass
        finally:
            with _SPARE_LOCK:
                _SPARE_BUILDING.discard(key)

    threading.Thread(target=_build, name="claude-code-prewarm", daemon=True).start()


def drop_spare(key: Optional[tuple] = None) -> None:
    """Close one spare (by profile key) or, with no key, every spare. Idle
    sweep, shutdown, and tests."""
    with _SPARE_LOCK:
        if key is None:
            doomed = list(_SPARES.values())
            _SPARES.clear()
        else:
            spare = _SPARES.pop(key, None)
            doomed = [spare] if spare is not None else []
    for spare in doomed:
        try:
            spare.session.close()
        except Exception:
            logger.debug("claude-code: closing the spare failed", exc_info=True)


def _reap_closed_locked() -> None:
    """Under ``_REGISTRY_LOCK``: drop entries whose session is already closed.

    Every subagent is its own session, and ``delegate_task`` closes its child
    when it finishes — which closes the child's ``ClaudeCodeSession`` but left
    the registry holding the husk. Those husks own no process and yet count
    against ``max_sessions``, and each is *newer* than the parent's entry, so
    after a handful of delegations the LRU victim chosen below was the live
    parent: its warm ``claude`` and its prompt-cache warmth thrown away to
    make room for the dead. Reaping first costs one pass over a dict of at
    most ``max_sessions`` entries.
    """
    for key, entry in list(_REGISTRY.items()):
        if not entry.ready.is_set():
            continue
        if not (entry.session is None or getattr(entry.session, "_closed", False)):
            continue
        # The same non-blocking turn-lock check the other two poppers use
        # (_evict_lru_locked, sweep_idle_sessions). An AIAgent.close() from
        # another thread can close the session while a turn still holds this
        # entry; dropping it there would let a concurrent request build a
        # SECOND session under the same key, with the TurnInFlightError guard
        # gone.
        if not entry.turn_lock.acquire(blocking=False):
            continue
        try:
            _REGISTRY.pop(key, None)
            _note_gone(key, "closed-by-its-agent")
        finally:
            entry.turn_lock.release()


def _evict_lru_locked(max_sessions: int) -> list[tuple[str, _RegistryEntry]]:
    """Under ``_REGISTRY_LOCK``: pop the least-recently-used NOT-in-flight
    entries until there is room for one more. Returns them for closing."""
    victims: list[tuple[str, _RegistryEntry]] = []
    _reap_closed_locked()
    while len(_REGISTRY) >= max_sessions:
        # Least recently used — but a conversation the host asked to keep
        # warm goes after everything else. "Least recently used" is exactly
        # what a person's conversation is while they are away from it, and
        # the sessions that crowd it out (a scheduled job, a learning pass, a
        # capability probe) are each used once and never again: measured on
        # one Mac, respawns under a spoken turn rose from 3% within a minute
        # of the last turn to 29% after 15-60 minutes, with ``max_sessions: 4``
        # and the idle timeout at four hours. The bound itself is unchanged:
        # with nothing else to evict, the oldest kept-warm one still goes.
        candidates = sorted(_REGISTRY.items(), key=lambda kv: (kv[1].kept_warm, kv[1].last_used))
        for key, entry in candidates:
            if not entry.ready.is_set():
                continue
            if entry.turn_lock.acquire(blocking=False):
                entry.turn_lock.release()
                victims.append((key, _REGISTRY.pop(key)))
                break
        else:
            break  # every entry is mid-turn; allow temporary overflow
    return victims


def _acquire_entry(agent) -> tuple[_RegistryEntry, bool]:
    """Return ``(entry, created)`` for the agent's session, holding its turn
    lock. Rebuilds a closed/dead session in place; agents without a session
    id get a private, unregistered entry. Session construction runs outside
    the registry lock (a placeholder entry + ``ready`` event serialises only
    the readers of THAT key)."""
    key = _registry_key(agent)
    if key is None:
        entry = _RegistryEntry(session=_build_session(agent))
        entry.ready.set()
        entry.turn_lock.acquire()
        return entry, True
    created = False
    victims: list[tuple[str, _RegistryEntry]] = []
    with _REGISTRY_LOCK:
        _start_sweeper_locked()
        entry = _REGISTRY.get(key)
        if (
            entry is not None
            and entry.ready.is_set()
            and (entry.session is None or getattr(entry.session, "_closed", False))
        ):
            _REGISTRY.pop(key, None)
            _note_gone(key, "closed-by-its-agent")
            entry = None
        if entry is None:
            victims = _evict_lru_locked(_max_sessions_from_config())
            entry = _RegistryEntry(kept_warm=_kept_warm(agent))
            _REGISTRY[key] = entry
            created = True
    for victim_key, victim in victims:
        logger.info(
            "claude-code: registry full (max_sessions=%d); evicting LRU session %s (pid %s)%s",
            _max_sessions_from_config(), victim_key[:12], getattr(victim.session, "pid", None),
            " — a conversation the host keeps warm; nothing else was left to evict"
            if victim.kept_warm else "",
        )
        _note_gone(victim_key, "evicted-lru")
        try:
            victim.session.close()
        except Exception:
            pass
    if created:
        try:
            session = take_spare(agent)      # logs the take at INFO itself
            if session is not None:
                session.claim(key)
                refill_spare(agent)
            else:
                session = _build_session(agent)
                session.note_spawn_reason(_spawn_reason_for(agent, key))
            entry.session = session
        except BaseException:
            with _REGISTRY_LOCK:
                if _REGISTRY.get(key) is entry:
                    _REGISTRY.pop(key, None)
            entry.ready.set()
            raise
        entry.ready.set()
    elif not entry.ready.wait(timeout=_turn_lock_wait_for(agent)) or entry.session is None:
        raise TurnInFlightError(
            f"session {key[:12]} is still being set up by another request; try again"
        )
    if not entry.turn_lock.acquire(timeout=_turn_lock_wait_for(agent)):
        raise TurnInFlightError(
            f"another turn is still running for session {key[:12]}; try again"
        )
    if not created:
        # The turn we waited on may have retired this entry (evicted + closed
        # under its lock). Never hand out a dead session: drop our reference
        # and acquire again, which rebuilds it.
        with _REGISTRY_LOCK:
            stale = _REGISTRY.get(key) is not entry
        if stale or entry.session is None or getattr(entry.session, "_closed", False):
            entry.turn_lock.release()
            return _acquire_entry(agent)
    entry.last_used = time.monotonic()
    return entry, created


def _note_respawn(entry: _RegistryEntry, key: Optional[str]) -> None:
    """Rate guard for prompt-driven respawns (see _RESPAWN_WARN_COUNT)."""
    now = time.monotonic()
    entry.respawn_times = [t for t in entry.respawn_times if now - t < _RESPAWN_WARN_WINDOW] + [now]
    if len(entry.respawn_times) > _RESPAWN_WARN_COUNT and not entry.respawn_warned:
        entry.respawn_warned = True
        logger.warning(
            "claude-code: session %s respawned %d times in %.0fs because its system "
            "prompt changes every request; make the prompt stable (no timestamps / "
            "per-request content) or the warm process and prompt cache are lost",
            (key or "-")[:12], len(entry.respawn_times), _RESPAWN_WARN_WINDOW,
        )


def _claude_code_config() -> Dict[str, Any]:
    """The optional ``claude_code:`` block from config.yaml.

    Keys (all optional)::

        claude_code:
          binary: claude            # path to the CLI
          oauth_token_env: CLAUDE_CODE_OAUTH_TOKEN  # env var holding `claude setup-token`
          cwd: ""                   # child working dir (default $HERMES_HOME/claude-code/workspace)
          deny: []                  # permissions.deny rules for the first-written settings.json
          permission_mode: ""       # override: default|acceptEdits|plan|dontAsk|bypassPermissions
          native_tools: false       # true re-enables Claude Code's native Bash/Read/Write/...
                                    # (bypasses Hermes' command/file policy; see providers.md)
          allowed_tools: []         # override the native-tool allowlist (native_tools: true)
          expose_hermes_tools: true # register hermes-tools MCP server
          extra_args: []            # appended verbatim to the claude command line
          resume: true              # --resume the CLI transcript of a resumed Hermes session
          turn_timeout: 600         # whole-turn bound (seconds)
          turn_lock_wait: 120       # how long a PERSON's turn waits for the
                                    # turn ahead of it before being answered
                                    # in words; background callers get 15 s
          silence_timeout: 300      # max silence between two CLI events inside a turn
          idle_timeout: 600         # evict a warm `claude` process idle this long (registry)
          max_sessions: 8           # warm processes kept at once (LRU eviction beyond this)
          prewarm: true             # boot the next conversation's process before it arrives
          prewarm_spares: 2         # profiles (signature + system prompt) kept warm at once;
                                    # the oldest is replaced when a new profile exceeds it
    """
    try:
        from hermes_cli.config import load_config

        block = load_config().get("claude_code")
    except Exception:
        block = None
    return dict(block) if isinstance(block, dict) else {}


def _coerce_int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        try:
            return int(float(value))
        except ValueError:
            return 0
    return 0


def _record_claude_code_usage(agent, turn) -> Dict[str, Any]:
    """Translate the CLI ``result.usage`` block into Hermes accounting.

    Claude Code reports Anthropic-shaped usage: ``input_tokens``,
    ``output_tokens``, ``cache_read_input_tokens``,
    ``cache_creation_input_tokens``. Hermes' canonical prompt bucket is
    uncached input + cache read + cache write. Subscription usage has no
    per-token price, so cost is recorded as included.
    """
    agent.session_api_calls += 1
    usage = getattr(turn, "token_usage_last", None)
    if not isinstance(usage, dict) or not usage:
        if getattr(agent, "_session_db", None) and agent.session_id:
            try:
                if not agent._session_db_created:
                    agent._ensure_db_session()
                from agent.turn_usage import queue_usage
                queue_usage(
                    agent,
                    model=agent.model,
                    billing_provider=agent.provider,
                    billing_base_url=agent.base_url,
                    billing_mode="subscription_included",
                    api_call_count=1,
                )
            except Exception as exc:
                logger.debug("claude-code api-call persistence failed: %s", exc)
        return {}

    from agent.usage_pricing import CanonicalUsage

    canonical = CanonicalUsage(
        input_tokens=_coerce_int(usage.get("input_tokens")),
        output_tokens=_coerce_int(usage.get("output_tokens")),
        cache_read_tokens=_coerce_int(usage.get("cache_read_input_tokens")),
        cache_write_tokens=_coerce_int(usage.get("cache_creation_input_tokens")),
        reasoning_tokens=0,
        raw_usage=usage,
    )
    prompt_tokens = canonical.prompt_tokens
    completion_tokens = canonical.output_tokens
    total_tokens = canonical.total_tokens
    usage_dict = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "input_tokens": canonical.input_tokens,
        "output_tokens": canonical.output_tokens,
        "cache_read_tokens": canonical.cache_read_tokens,
        "cache_write_tokens": canonical.cache_write_tokens,
        "reasoning_tokens": 0,
    }

    compressor = getattr(agent, "context_compressor", None)
    if compressor is not None:
        try:
            compressor.update_from_response(usage_dict)
            window = getattr(turn, "model_context_window", None)
            if isinstance(window, int) and window > 0:
                compressor.context_length = window
        except Exception:
            logger.debug("claude-code usage update failed", exc_info=True)

    agent.session_prompt_tokens += prompt_tokens
    agent.session_completion_tokens += completion_tokens
    agent.session_total_tokens += total_tokens
    agent.session_input_tokens += canonical.input_tokens
    agent.session_output_tokens += canonical.output_tokens
    agent.session_cache_read_tokens += canonical.cache_read_tokens
    agent.session_cache_write_tokens += canonical.cache_write_tokens
    agent.session_cost_status = "included"
    agent.session_cost_source = "claude-code-subscription"

    if getattr(agent, "_session_db", None) and agent.session_id:
        try:
            if not agent._session_db_created:
                agent._ensure_db_session()
            from agent.turn_usage import queue_usage
            queue_usage(
                agent,
                input_tokens=canonical.input_tokens,
                output_tokens=canonical.output_tokens,
                cache_read_tokens=canonical.cache_read_tokens,
                cache_write_tokens=canonical.cache_write_tokens,
                reasoning_tokens=0,
                estimated_cost_usd=None,
                cost_status="included",
                cost_source="claude-code-subscription",
                billing_provider=agent.provider,
                billing_base_url=agent.base_url,
                billing_mode="subscription_included",
                model=agent.model,
                api_call_count=1,
            )
        except Exception as exc:
            logger.debug("claude-code token persistence failed: %s", exc)

    return {
        **usage_dict,
        "last_prompt_tokens": prompt_tokens,
        "estimated_cost_usd": None,
        "cost_status": "included",
        "cost_source": "claude-code-subscription",
    }


def make_claude_code_event_bridge(agent) -> Callable[[dict], None]:
    """Wire session events into Hermes' gateway UI callbacks.

    Same contract as ``make_codex_app_server_event_bridge`` (#33200): text
    deltas -> ``_fire_stream_delta``, thinking -> ``_fire_reasoning_delta``,
    tool lifecycle -> ``tool_progress_callback`` / ``tool_start_callback`` /
    ``tool_complete_callback``, commentary before a tool call ->
    ``_emit_interim_assistant_message``. Every callback is guarded so a buggy
    display hook can never tear down the turn.
    """

    def _call(name: str, *args: Any, **kwargs: Any) -> None:
        fn = getattr(agent, name, None)
        if fn is None:
            return
        try:
            fn(*args, **kwargs)
        except Exception:
            logger.debug("%s raised", name, exc_info=True)

    # The child's activity clock. Everything that reads an agent's liveness
    # — the delegate heartbeat (tools/delegate_tool_child_run._Heartbeat),
    # the turn watchdog (agent/turn_liveness), the gateway's "is this session
    # alive" — reads ``_last_activity_ts``, ``_current_tool`` and
    # ``_api_call_count``, which the HTTP tool loop stamps on every model
    # call and every tool call. Under this runtime the loop belongs to the
    # CLI, so nothing stamped them: a subagent thinking with Claude Code
    # reported "initializing (iteration 0/250)" for its whole life.
    #
    # Measured 2026-09-16, Moe ticket #4: a delegated X search-and-reply ran
    # 63 tool calls in 18 minutes and posted a reply, while its parent's
    # heartbeat saw no progress for 15 cycles, stopped touching the parent,
    # and the 600 s watchdog aborted the turn and killed the child mid-task
    # — three times in a row, each surfacing to the model as "the user
    # doesn't want to proceed with this tool use". The child was working;
    # nothing was watching the right clock. Every CLI event stamps it now.
    _last_stamp = [0.0]

    def _stamp(desc: str, *, every: float = 0.0) -> None:
        now = time.monotonic()
        if every and now - _last_stamp[0] < every:
            return
        _last_stamp[0] = now
        _call("_touch_activity", desc)

    def on_event(event: dict) -> None:
        if not isinstance(event, dict):
            return
        kind = event.get("kind")
        if kind == "text_delta":
            # Streaming text is progress too, at a sane rate: a stamp takes
            # a lock and may write the session db.
            _stamp("streaming a reply", every=5.0)
            _call("_fire_stream_delta", event.get("text") or "")
        elif kind == "reasoning_delta":
            _stamp("thinking", every=5.0)
            _call("_fire_reasoning_delta", event.get("text") or "")
        elif kind == "tool_started":
            name = event.get("name") or "tool"
            args = event.get("args") or {}
            try:
                agent._current_tool = name
            except Exception:
                pass
            # Which turn this tool call belongs to, by the CLI's own tool_use id — the id it also
            # sends the MCP server as ``_meta["claudecode/toolUseId"]``. HUMAN_WAIT_PING binds a
            # waiting card to its turn through this, never through "whatever turn is live now".
            call_id = str(event.get("call_id") or "")
            if call_id:
                _note_turn_tool_call(agent, call_id)
            _stamp(f"running {name}")
            _call("tool_progress_callback", "tool.started", name, event.get("preview"), args)
            _call("tool_start_callback", event.get("call_id"), name, args)
        elif kind == "tool_completed":
            name = event.get("name") or "tool"
            try:
                agent._current_tool = None
            except Exception:
                pass
            _stamp(f"finished {name}")
            _call(
                "tool_progress_callback", "tool.completed", name, None, None,
                duration=event.get("duration"), is_error=bool(event.get("is_error")),
                result=event.get("result"),
            )
            _call(
                "tool_complete_callback", event.get("call_id"), name,
                event.get("args") or {}, event.get("result"),
            )
            # The next text the child streams is a new paragraph, not the
            # tail of the sentence it wrote before the tool call. The HTTP
            # tool loop sets this flag after every tool iteration
            # (conversation_loop) and _fire_stream_delta prepends one
            # "\n\n" to the next real delta; this path fires the same
            # callback and needs the same flag, or every SSE client sees
            # "...take a few minutes.Found the data blob."
            agent._stream_needs_break = True
        elif kind == "assistant_message":
            # One assistant message is one model response: the iteration
            # count every liveness reader compares against.
            try:
                agent._api_call_count = int(getattr(agent, "_api_call_count", 0) or 0) + 1
            except Exception:
                pass
            _stamp("model responded")
            if not getattr(agent, "show_commentary", True):
                return
            text = event.get("text") or ""
            if text.strip():
                _call("_emit_interim_assistant_message", {"role": "assistant", "content": text})
        elif kind == "status":
            _call("_emit_status", event.get("text") or "")

    return on_event


# Namespace for deriving the CLI session id from the Hermes session id. A
# deterministic id means a resumed Hermes session can ``--resume`` its CLI
# transcript without persisting anything extra (mirrors how the codex runtime
# only *returns* ``codex_thread_id`` — nothing downstream stores it).
_CLAUDE_SESSION_NAMESPACE = uuid.UUID("6f1c0d2e-7b3a-4c8e-9a5d-2f4b8c1e7d90")


def _claude_session_id_for(agent) -> str:
    """The CLI transcript this agent's process owns.

    Derived from the REGISTRY KEY, not the bare Hermes session id, so a lane
    gets a transcript of its own. Two ``claude`` processes resuming one
    transcript is what a laned fork would otherwise do — it is the same file,
    written by both — and it is also how the review used to append its harness
    turn to the person's conversation.
    """
    key = _registry_key(agent)
    if not key:
        return str(uuid.uuid4())
    return str(uuid.uuid5(_CLAUDE_SESSION_NAMESPACE, f"hermes:{key}"))


def bridged_tools_for(agent) -> tuple:
    """Which agent-loop tools ``agent`` may run over the bridge.

    The MCP server builds its tool list from the whole registry, in its own
    process; it cannot know this agent's toolsets. A subagent's ``claude`` is
    therefore offered ``delegate_task`` and ``memory`` even though
    ``DELEGATE_BLOCKED_TOOLS`` denies both to children. The agent's own
    surface is the authority — used twice: once to decide what the child is
    told it has, and again to refuse a call that arrived anyway.

    An agent with no ``valid_tool_names`` attribute at all (an embedder, a
    test stand-in) is not second-guessed. An agent that HAS the attribute is
    taken at its word, including when it is empty: a build that resolved to
    no tools grants none, rather than falling open on a falsy value.
    """
    from agent.transports.hermes_tool_bridge import BRIDGED_TOOLS

    valid = getattr(agent, "valid_tool_names", None)
    if valid is None:
        return BRIDGED_TOOLS
    # Upstream's tool search (0.21) defers most of the registry behind
    # tool_search/tool_describe/tool_call, so ``valid_tool_names`` holds only
    # the visible few; a deferred tool is still the agent's to run via
    # ``tool_call``. The scoped-deferrable set is the same authority the
    # executor uses to admit a ``tool_call`` unwrap — reuse it rather than
    # invent a second one.
    # Only when deferral is actually active on this agent (its surface carries
    # ``tool_call``): a surface built without it is complete as it stands, and
    # an empty one grants nothing — the word of the agent is still final.
    deferred = frozenset()
    if "tool_call" in valid:
        try:
            from agent.tool_executor import _tool_search_scoped_names
            deferred = _tool_search_scoped_names(agent)
        except Exception:
            deferred = frozenset()
    return tuple(name for name in BRIDGED_TOOLS if name in valid or name in deferred)


#: How many finished turns' tool_use ids a session remembers, to answer "ended" for them.
_ENDED_TOOL_CALLS_KEPT = 512


class _TurnLedger:
    """Which tool calls belong to which turn — kept on the SESSION, not on the AIAgent.

    api_server builds a fresh AIAgent per request and ``session.rebind`` moves dispatch to it, so
    anything kept on the agent is gone the moment the next request arrives: turn A's card, pinging
    after the rebind, would be answered by an agent that never heard of A ("unknown") and would never
    be withdrawn. The session (one per registry entry, shared by every agent that drives it) is what
    outlives the request, so the ledger lives there. An agent with no session keeps its own.
    """

    __slots__ = ("lock", "token", "live", "current", "ended", "stamped")

    def __init__(self):
        self.lock = threading.Lock()
        self.token = ""
        self.live = False
        self.current: set = set()
        self.ended: tuple = ()
        self.stamped = 0.0

    def retire_current_locked(self) -> None:
        self.ended = tuple((list(self.ended) + list(self.current))[-_ENDED_TOOL_CALLS_KEPT:])
        self.current = set()


def _turn_ledger(agent) -> _TurnLedger:
    owner = getattr(agent, "_claude_code_session", None)
    if owner is None:
        owner = agent
    ledger = getattr(owner, "_hermes_turn_ledger", None)
    if not isinstance(ledger, _TurnLedger):
        ledger = _TurnLedger()
        try:
            setattr(owner, "_hermes_turn_ledger", ledger)
        except Exception:
            setattr(agent, "_hermes_turn_ledger", ledger)
    return ledger


def _carry_turn_ledger(old_session, new_session) -> None:
    """A session rebuilt mid-turn takes over the turn's ledger — the same object, so the token, the
    live flag and every tool_use id seen so far stay one record, and anything still holding the old
    one (the turn's own ``_hermes_turn_ledger_in_use``) agrees with it."""
    ledger = getattr(old_session, "_hermes_turn_ledger", None)
    if isinstance(ledger, _TurnLedger) and new_session is not None:
        try:
            setattr(new_session, "_hermes_turn_ledger", ledger)
        except Exception:
            logger.debug("could not carry the turn ledger to the rebuilt session", exc_info=True)


def _note_turn_tool_call(agent, call_id: str) -> None:
    """Record ``call_id`` as belonging to the turn that is live now."""
    ledger = _turn_ledger(agent)
    with ledger.lock:
        if ledger.live:
            ledger.current.add(call_id)


def _human_wait_state(agent, call: str, label: str) -> str:
    if not call:
        return "unknown"
    ledger = _turn_ledger(agent)
    stamp = False
    with ledger.lock:
        if ledger.live and call in ledger.current:
            now = time.monotonic()
            if now - ledger.stamped >= 15.0:
                ledger.stamped = now
                stamp = True
            state = "ok"
        elif call in ledger.ended or (not ledger.live and call in ledger.current):
            state = "ended"
        else:
            state = "unknown"
    if stamp:
        touch = getattr(agent, "_touch_activity", None)
        if callable(touch):
            touch((label or "waiting for the person")[:120])
    return state


def _turn_begins(agent) -> str:
    """Mark a turn live — called only once its session's turn lock is held. Returns the owner token."""
    token = uuid.uuid4().hex
    ledger = _turn_ledger(agent)
    with ledger.lock:
        # A previous turn's calls are ended now, whoever was meant to say so.
        ledger.retire_current_locked()
        ledger.token = token
        ledger.live = True
        ledger.stamped = 0.0
    agent._turn_id = token
    agent._turn_live = True
    agent._turn_started_at = time.time()  # at_this_mac's grace for a person waiting at the Mac (browser hand-over)
    # The ledger this turn began on, so it is the one ended even if the session is retired (and
    # agent._claude_code_session cleared) before the turn's finally runs.
    agent._hermes_turn_ledger_in_use = ledger
    return token


def _turn_ends(agent, token: str) -> None:
    """Mark the turn ended — only by the owner that began it (``token``)."""
    ledger = getattr(agent, "_hermes_turn_ledger_in_use", None)
    if not isinstance(ledger, _TurnLedger):
        ledger = _turn_ledger(agent)
    with ledger.lock:
        if ledger.token == token:
            ledger.live = False
            ledger.retire_current_locked()
    if getattr(agent, "_turn_id", None) == token:
        agent._turn_live = False


def make_tool_bridge_dispatch(agent):
    """Run one bridged tool call on ``agent`` and return its result string.

    This is what the child's ``delegate_task`` / ``memory`` / ``todo`` /
    ``session_search`` calls arrive at, on a bridge thread, while the CLI turn
    that made them waits. ``_invoke_tool`` is deliberately the entry point and
    not the tool functions themselves: a bridged call must fire the same
    ``pre_tool_call`` hooks (Moe's confirm gate), the same middleware and the
    same ``post_tool_call`` accounting as a call from Hermes' own loop.

    Delegation is forced SYNCHRONOUS here only when nothing can deliver the
    result later. From the top-level model a ``delegate_task`` normally
    returns a handle at once and each child's result re-enters the
    conversation later as its own message. Under this runtime the loop
    belongs to the CLI, which is sitting on an open MCP call — so a handle is
    only honest when the session has declared a way to receive a detached
    completion (``session_history_delivery``: the client addresses the
    session by id and will read what lands on it). With that declared, the
    child gets its handle and ends its turn, and the completion arrives the
    way every other detached completion does. Without it, blocking returns
    the actual results into the tool call that asked for them, which is also
    how the CLI's own subagent tool behaves.

    Measured 2026-09-16, Moe ticket #4: forced sync meant an X reply job the
    person asked for "in the background" held the conversation for ten
    minutes and was then killed by the turn watchdog.

    The bridge thread has no session context of its own — ``_capture_origin``
    reads the session id, the wake target and the delivery declaration from
    contextvars, and on a bare thread every one is unset, which is what made
    a background handle a receipt for nothing. ``run_claude_code_turn``
    snapshots the request thread's context on the agent; the dispatch runs
    inside that snapshot.
    """
    def _dispatch(tool: str, args: dict) -> str:
        import contextvars

        ctx = getattr(agent, "_turn_context", None)
        if isinstance(ctx, contextvars.Context):
            return ctx.copy().run(_dispatch_in_context, tool, args)
        return _dispatch_in_context(tool, args)

    def _dispatch_in_context(tool: str, args: dict) -> str:
        from agent.transports.hermes_tool_bridge import (
            BRIDGED_TOOLS, HUMAN_WAIT_PING, TURN_APPROVAL_QUERY, TURN_PRESENCE_QUERY,
        )

        if tool == HUMAN_WAIT_PING:
            # A person is being asked something for a tool call (a plugin's confirmation card). The
            # ping names that call by the CLI's tool_use id. Three answers:
            #   ok      — the call belongs to the turn that is live now: stamp it (≤ 1 per 15 s);
            #   ended   — the call belongs to a turn that has finished, or no turn is live and the call
            #             is one this agent saw: the caller withdraws its card;
            #   unknown — anything else (no id, an id not seen yet): stamp nothing, withdraw nothing.
            # So a card from turn A can neither keep turn B alive nor outlive A, and a call made after
            # its turn ended is never bound to whichever turn happens to be live (Moe, 2026-09-25).
            import json as _json
            call = str((args or {}).get("tool_use_id") or "")
            return _json.dumps({"state": _human_wait_state(agent, call, str((args or {}).get("label") or ""))})

        if tool == TURN_APPROVAL_QUERY:
            return _answer_approval_query(agent, args)
        if tool == TURN_PRESENCE_QUERY:
            # Asked by the child's MCP server: who started the turn that is running now. Answered
            # from this turn's own contextvars (the snapshot above), never from process env.
            import json as _json
            if getattr(agent, "_turn_live", False) is not True:
                # The turn this snapshot belongs to has ended (or never ran here): whoever asks now —
                # a background subagent of the claude child, say — is not the person's live turn.
                return _json.dumps({"live": False, "why": "a turn that has already ended"})
            from tools.browser_chrome_extension import local_turn_presence
            answer = local_turn_presence()
            started = getattr(agent, "_turn_started_at", None)
            if isinstance(started, (int, float)):
                answer["turn_started_at"] = float(started)
            return _json.dumps(answer)
        from gateway.session_context import session_history_delivery_supported
        from agent.subagents.spawn import forced_synchronous_delegation

        if tool not in BRIDGED_TOOLS:
            raise ValueError(f"{tool!r} is not a bridged tool")
        # The bridge's own allowlist is not enough: it is per session, and
        # the agent driving the session can change under a warm process. A
        # refusal is an ordinary tool answer, not a bridge failure, so it
        # comes back in the shape every other denied Hermes tool uses.
        if tool not in bridged_tools_for(agent):
            from tools.registry import tool_error

            return tool_error(
                f"{tool} is not available to this agent "
                f"(platform={getattr(agent, 'platform', '?')})"
            )
        task_id = (
            str(getattr(agent, "_claude_code_task_id", "") or "")
            or str(getattr(agent, "session_id", "") or "")
        )
        # Hooks and post-call accounting key on a tool_call_id; two bridged
        # calls in one turn are indistinguishable without one.
        call_id = f"bridge-{uuid.uuid4().hex[:12]}"
        payload = dict(args or {})
        if tool == "delegate_task" and not session_history_delivery_supported():
            with forced_synchronous_delegation():
                return agent._invoke_tool(tool, payload, task_id, call_id)
        return agent._invoke_tool(tool, payload, task_id, call_id)

    return _dispatch


def _answer_approval_query(agent, args: dict) -> str:
    """Ask the person, from the turn's own context, on behalf of the child's MCP server.

    The hermes-tools MCP server runs every Hermes and MCP tool under this runtime, so it is where a
    plugin ``pre_tool_call`` escalates a call and where a plugin asks a person before a send. It has
    no session: nothing there knows which chat this turn came from, and it runs with
    ``HERMES_SINGLE_QUERY_SESSION`` set, under which the approval gate refuses without asking. This
    process has both, inside ``agent._turn_context`` (the dispatch runs in a copy of it).

    Fails closed, and says why, on everything that is not a person's live turn:

    * the turn has ended (or never ran here) — whoever asks now is not the person's live turn;
    * a scheduled job — nobody is there, and ``approvals.cron_mode: approve`` must not turn a
      question meant for a person into an automatic yes;
    * anything the gate itself refuses (no channel, a timeout, a denial), in the gate's own words.

    Returns the gate's result shape as JSON. Never raises for an ordinary refusal.
    """
    import json as _json

    tool_name = str((args or {}).get("tool_name") or "tool")

    def refused(why: str) -> str:
        # outcome "unattended": nobody was asked. Not "denied" — a caller that tells the person
        # "you did not approve it" about a question they never saw is telling them something false.
        return _json.dumps({"approved": False, "outcome": "unattended",
                            "message": f"BLOCKED: {tool_name} needs your approval, but {why}; nothing was done."})

    if getattr(agent, "_turn_live", False) is not True:
        return refused("the turn that asked has already ended")
    try:
        from approval.context import _is_cron_approval_context
        if _is_cron_approval_context():
            return refused("this is a scheduled job and nobody is there to ask")
    except Exception:
        return refused("who started this turn could not be established")
    try:
        from approval.gate import request_tool_approval
        result = request_tool_approval(
            tool_name, str((args or {}).get("reason") or ""),
            rule_key=str((args or {}).get("rule_key") or ""))
    except Exception:
        logger.warning("claude-code: approval asked over the tool bridge failed", exc_info=True)
        return refused("the approval gate failed while asking")
    return _json.dumps({"approved": bool(result.get("approved")), "message": result.get("message"),
                        "outcome": result.get("outcome")}, default=str)


def _build_session(agent, *, session_key: Optional[str] = _UNSET):
    from agent.transports.claude_code_session import ClaudeCodeSession

    _prune_stale_temp_files_once()

    from agent.transports.claude_code_session import DEFAULT_OAUTH_TOKEN_ENV

    cfg = _claude_code_config()
    # Dedicated workspace by default — NOT the Hermes process cwd ($HOME for
    # the gateway), so CLAUDE.md discovery and transcript slugs never key off
    # wherever Hermes happened to be launched.
    cwd = str(cfg.get("cwd") or "").strip() or None

    # ``--yolo`` / ``approvals.mode: off`` / the gateway /yolo toggle are the
    # user's explicit "don't gate me" — the only route to bypassPermissions
    # besides tools.terminal.security_mode=unrestricted.
    security_mode = os.environ.get("HERMES_TERMINAL_SECURITY_MODE", "auto")
    try:
        from approval.gate import is_approval_bypass_active

        if is_approval_bypass_active():
            security_mode = "unrestricted"
    except Exception:
        logger.debug("claude-code: approval-bypass lookup failed", exc_info=True)

    allowed = cfg.get("allowed_tools")
    extra_args = cfg.get("extra_args")
    deny = cfg.get("deny")
    # Approval prompt: defer to Hermes' standard flow when the CLI thread
    # installed one (same source the codex runtime uses). Gateway / cron
    # contexts have none -> gated tools are denied with a message.
    approval_callback = _approval_callback()
    if session_key is _UNSET:
        hermes_sid = _registry_key(agent)
        cli_session_id = _claude_session_id_for(agent)
    else:
        # A spare belongs to no conversation yet, so it must spawn with a CLI
        # session id nobody has a transcript for. Skipping the id-map lookup
        # (no session_key) was never enough on its own: the id passed here
        # used to be derived from the BUILDING agent's Hermes session, and
        # ``ensure_started`` finds that agent's transcript on disk and spawns
        # ``claude -p --resume <builder's id>``. One such spare, claimed by
        # a new conversation, ran inside a 9.2 MB transcript of somebody
        # else's. A fresh uuid has no transcript, so it is always
        # ``--session-id``, and ``claim`` maps it to its owner later.
        hermes_sid = session_key
        cli_session_id = str(uuid.uuid4())
    return ClaudeCodeSession(
        cwd=cwd,
        oauth_token_env=str(cfg.get("oauth_token_env") or DEFAULT_OAUTH_TOKEN_ENV),
        deny_rules=[str(r) for r in deny] if isinstance(deny, list) and deny else None,
        session_id=cli_session_id,
        session_key=hermes_sid,
        resume=bool(cfg.get("resume", True)),
        approval_callback=approval_callback,
        claude_bin=str(cfg.get("binary") or "claude"),
        model=getattr(agent, "model", None),
        security_mode=security_mode,
        permission_mode=str(cfg.get("permission_mode") or "") or None,
        allowed_tools=[str(t) for t in allowed] if isinstance(allowed, list) else None,
        native_tools=bool(cfg.get("native_tools", False)),
        system_prompt=combined_system_prompt(agent),
        expose_hermes_tools=bool(cfg.get("expose_hermes_tools", True)),
        extra_args=[str(a) for a in extra_args] if isinstance(extra_args, list) else None,
        on_event=make_claude_code_event_bridge(agent),
        tool_bridge_dispatch=make_tool_bridge_dispatch(agent),
        tool_bridge_tools=bridged_tools_for(agent),
    )


def run_claude_code_turn(agent, **kwargs) -> Dict[str, Any]:
    """Run one turn through the Claude Code subprocess (see ``_run_claude_code_turn_body``).

    Marks the turn live for its duration and ended in ``finally``: the ``claude`` child outlives the
    turn, and a native background subagent it started can ask ``__turn_presence__`` after the person
    has gone. The context snapshot stays (other bridged tools need its session id), but presence then
    fails closed — see make_tool_bridge_dispatch.
    """
    # Marked live only once the body holds the session's turn lock (it calls ``_on_locked``), and
    # unmarked here only by that same owner (the token): a turn refused with "another turn is still
    # running" must neither mark nor unmark the one that is.
    token = None

    def _on_locked() -> None:
        nonlocal token
        token = _turn_begins(agent)

    try:
        return _run_claude_code_turn_body(agent, _on_locked=_on_locked, **kwargs)
    finally:
        if token is not None:
            _turn_ends(agent, token)


def _run_claude_code_turn_body(
    agent,
    *,
    user_message: str,
    original_user_message: Any,
    messages: List[Dict[str, Any]],
    effective_task_id: str,
    should_review_memory: bool = False,
    _on_locked: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """Run one turn through the Claude Code subprocess.

    Called from run_conversation() when ``agent.api_mode == "claude_code"``.
    Returns the same dict shape as the chat_completions path.
    """
    # The request thread's context — session id, platform, the delivery
    # declaration — for bridged tool calls, which arrive on a thread that has
    # none. See make_tool_bridge_dispatch.
    try:
        import contextvars
        agent._turn_context = contextvars.copy_context()
    except Exception:
        pass
    if getattr(agent, "compression_checkpoint_required", False) is True:
        from agent.conversation_compression import _checkpoint_blocked

        raise _checkpoint_blocked(
            "claude_code owns the authoritative context and compacts it "
            "without a truthful pre-compaction transcript boundary"
        )

    _t_entered = time.perf_counter()
    cfg = _claude_code_config()
    registry_key = _registry_key(agent)
    # The id a bridged tool call is accounted under: hooks, middleware and
    # post_tool_call all take one, and a call arriving from the child belongs
    # to the turn that is waiting on it.
    agent._claude_code_task_id = effective_task_id
    try:
        entry, created = _acquire_entry(agent)
    except TurnInFlightError as exc:
        # ``final_response`` is what a client SHOWS. "another turn is still
        # running for session 1e495ecf-d44; try again" went onto the owner's
        # screen as Moe's reply on 2026-09-15; a person gets a sentence, and
        # the id stays in ``error`` for the log and for a client that matches
        # on it.
        logger.info("claude-code: %s", exc)
        return {
            "final_response": (
                "I was still finishing the last thing — say that again in a moment."
            ),
            "messages": messages,
            "api_calls": 0,
            "completed": False,
            "partial": True,
            "interrupted": False,
            "error": str(exc),
        }
    session = entry.session
    # The registry hands the same process to every AIAgent instance of a
    # session; point its UI/approval hooks at THIS instance for the turn and
    # expose it for interrupt()/close() forwarding.
    session.rebind(
        on_event=make_claude_code_event_bridge(agent),
        approval_callback=_approval_callback(),
        tool_bridge_dispatch=make_tool_bridge_dispatch(agent),
        tool_bridge_tools=bridged_tools_for(agent),
    )
    agent._claude_code_session = session
    if _on_locked is not None:
        _on_locked()
    try:
        # The system prompt (Hermes' cached prompt + the gateway's ephemeral
        # prompt) is baked into the process at spawn. If either changed —
        # memory rebuilt, /model, a new per-request system message —
        # respawn so the CLI sees the new one (same CLI session, resumed).
        wanted_prompt = combined_system_prompt(agent)
        fresh_child = created
        if not created and session.needs_respawn(wanted_prompt):
            fresh_child = True
            changed = _prompt_change(session.system_prompt, agent, wanted_prompt)
            logger.info("claude-code: system prompt changed (%s); respawning session", changed)
            _note_respawn(entry, registry_key)
            session.note_spawn_reason(f"prompt-changed ({changed})")
            try:
                session.restart(system_prompt=wanted_prompt)
            except Exception:
                logger.warning("claude-code respawn failed; rebuilding session", exc_info=True)
                try:
                    session.close()
                except Exception:
                    pass
                old_session = session
                session = _build_session(agent)
                session.note_spawn_reason(f"prompt-changed ({changed}); restart failed")
                entry.session = session
                agent._claude_code_session = session
                # The turn is still this one: its ledger (token, live flag, its tool calls) moves
                # with it, or its cards would ping a new, empty ledger and never be answered.
                _carry_turn_ledger(old_session, session)

        # NOTE: the user message is ALREADY in ``messages`` (appended by
        # run_conversation before dispatch). Do not append it again.
        try:
            _mark = time.perf_counter
            _t_dispatch = _mark()
            _was_alive = session.is_alive()
            session.ensure_started()
            _t_started = _mark()
            # The person's words for this turn, filed under the key the MCP
            # server's tool calls (and so the send gate) are filed under —
            # they carry no session id of their own. See
            # agent/recipient_grounding.py.
            try:
                from agent.recipient_grounding import record_turn
                _said = (original_user_message if isinstance(original_user_message, (str, list))
                         else user_message)
                record_turn(agent, [getattr(session, "grounding_key", "") or "",
                                    str(getattr(agent, "session_id", "") or "")], _said)
            except Exception:
                logger.debug("claude-code: recording the turn's words failed", exc_info=True)
            # A turn's first words never carry the break a previous turn
            # may have left armed (a turn that ended on a tool call).
            agent._stream_needs_break = False
            _opening = _opening_effort_for(agent)
            _turn_input = _with_helper_preamble(agent, user_message, fresh=fresh_child)
            logger.info("%s", _turn_timing_line(
                agent, registry_key, session, spawned=not _was_alive, entered=_t_entered,
                dispatch=_t_dispatch, started=_t_started, now=_mark(), opening=_opening,
            ))
            if getattr(agent, "_interrupt_requested", False) is True:
                # Stop came while this turn waited for its place or for claude to start, when
                # the agent had no session to pass it to. From here on it has one.
                session.request_interrupt()
            turn = session.run_turn(
                user_input=_turn_input,
                turn_timeout=float(cfg.get("turn_timeout") or 600.0),
                idle_timeout=float(cfg.get("silence_timeout") or 300.0),
                opening_effort=_opening,
            )
        except Exception as exc:
            logger.exception("claude-code turn failed")
            evict_session(registry_key, "turn-failed")
            try:
                session.close()
            except Exception:
                pass
            agent._claude_code_session = None
            _user_interrupted = bool(getattr(agent, "_interrupt_requested", False))
            _interrupt_message = (
                getattr(agent, "_interrupt_message", None) if _user_interrupted else None
            )
            if _user_interrupted:
                agent.clear_interrupt()
            return {
                "final_response": f"Claude Code turn failed: {exc}",
                "messages": messages,
                "api_calls": 0,
                "completed": False,
                "partial": True,
                "interrupted": _user_interrupted,
                **({"interrupt_message": _interrupt_message} if _interrupt_message else {}),
                "error": str(exc),
            }
        entry.last_used = time.monotonic()
        if getattr(turn, "should_retire", False):
            # Retire while still holding the turn lock: a request waiting on
            # this session must wake to a fresh process, not to one we are
            # about to close underneath it.
            logger.warning("claude-code session retired (turn error: %s)", turn.error)
            evict_session(registry_key, "retired-after-turn-error")
            try:
                session.close()
            except Exception:
                pass
            agent._claude_code_session = None
    finally:
        entry.turn_lock.release()
        # Boot the process the NEXT conversation will run in, now, while
        # nobody is waiting for it. No-ops when one is already warm.
        try:
            refill_spare(agent)
        except Exception:
            logger.debug("claude-code: spare refill failed", exc_info=True)
    return _finish_turn(
        agent, turn, cfg,
        registry_key=registry_key, session=session,
        user_message=user_message, original_user_message=original_user_message,
        messages=messages, should_review_memory=should_review_memory,
    )


def _prompt_change(old_prompt: str, agent, wanted: str) -> str:
    """Which half of the baked-in prompt moved, and by how much — sizes only,
    never text. The two halves have different owners: Hermes builds the first
    (memory, skills, identity), the host sends the second with each request."""
    host = (getattr(agent, "ephemeral_system_prompt", None) or "").strip()
    base = (getattr(agent, "_cached_system_prompt", None) or "").strip()
    old_prompt = old_prompt or ""
    if host and old_prompt.endswith(host):
        which = "hermes's half"       # the host's is byte-for-byte what it was
    elif base and old_prompt.startswith(base):
        which = "the host's half"     # hermes's is byte-for-byte what it was
    else:
        which = "both halves, or one with nothing to compare"
    return f"{which}, {len(old_prompt)} -> {len(wanted)} chars"


def _turn_timing_line(agent, registry_key, session, *, spawned: bool, entered: float, dispatch: float,
                      started: float, now: float, opening: Optional[str]) -> str:
    """One line a turn, no words in it: where the time went between the
    gateway taking the request and the child being handed the prompt, and
    whether this turn had to start its child (and why).

    These stages were measured from outside at 0.5-0.6 s + 0.4-0.5 s a turn
    and could not be split: nothing was logged at request-received, and
    nothing between turn start and the write to the child. The first two
    fields exist only when the host stamped the agent (api_server does).

        build_agent   request taken -> AIAgent built (tool definitions, memory checkout)
        to_runtime    AIAgent built -> this runtime entered (history load, memory
                      prefetch, pre-turn hooks, system prompt)
        acquire       this runtime entered -> the session's turn lock held
        ensure        ensure_started(): ~0 warm, seconds when it spawns
        pre_send      the turn's words recorded, helper preamble built
    """
    ms = lambda a, b: f"{(b - a) * 1000.0:.0f}"  # noqa: E731
    received = getattr(agent, "_turn_received_at", None)
    built = getattr(agent, "_turn_agent_built_at", None)
    parts = [f"session={(registry_key or '-')[:12]}"]
    if isinstance(received, float) and isinstance(built, float):
        parts += [f"build_agent_ms={ms(received, built)}", f"to_runtime_ms={ms(built, entered)}"]
    parts += [
        f"acquire_ms={ms(entered, dispatch)}", f"ensure_ms={ms(dispatch, started)}",
        f"pre_send_ms={ms(started, now)}",
    ]
    if isinstance(received, float):
        parts.append(f"total_ms={ms(received, now)}")
    parts.append("spawned=yes reason=\"%s\"" % (getattr(session, "last_spawn_reason", "") or "unstated")
                 if spawned else "spawned=no")
    parts.append(f"opening_effort={opening or '-'}")
    return "claude-code turn timing: " + " ".join(parts)


def _opening_effort_for(agent) -> Optional[str]:
    """The effort a VOICE turn opens at, on the CLI's own scale, or None.

    ``agent/voice_turn_route`` has already put the turn's reasoning setting on
    the agent (``auxiliary.voice_chat.reasoning_effort``, default off) and
    marked it; this runtime owns no model call to apply it to, so it is handed
    to the session, which applies it to the turn's opening only. "Off" becomes
    the CLI's lowest level: a warm child cannot be told to stop thinking
    (measured — see ``ClaudeCodeSession._apply_effort``), and the lowest level
    is what ``voice_turn_route`` itself falls back to wherever off is refused.
    Typed turns, lanes and subagents are never marked, so never changed."""
    if not getattr(agent, "_voice_route_state", None):
        return None
    cfg = getattr(agent, "reasoning_config", None)
    if not isinstance(cfg, dict):
        return None
    from agent.transports.claude_code_session import CLI_EFFORTS

    if cfg.get("enabled") is False:
        return CLI_EFFORTS[0]
    effort = str(cfg.get("effort") or "").strip().lower()
    if effort in ("none", "minimal"):
        return CLI_EFFORTS[0]
    return effort if effort in CLI_EFFORTS else None


def _with_helper_preamble(agent, user_message: Any, *, fresh: bool) -> Any:
    """``user_message`` with any background-helper context in front of it (see
    ``tools.async_delegation_recall.turn_preamble``).

    In the USER turn, never the system prompt: the system prompt is baked into the process at spawn and any
    change to it respawns the child (+5–7 s), and this changes whenever a helper finishes. Only what the child is
    sent changes — ``messages`` and the transcript keep the person's own words. Conversations only: a lane (the
    background review, /btw) or a subagent is not the one the helpers report to."""
    if str(getattr(agent, "_claude_code_lane", "") or "").strip() or _is_subagent(agent):
        return user_message
    try:
        from tools.async_delegation_recall import turn_preamble
        from agent.subagents.registry import recall_scope

        ids, owner = recall_scope(agent)
        if not ids and not owner:
            return user_message
        from agent.transports.claude_code_session import _coerce_input_text

        preamble = turn_preamble(ids, owner, _coerce_input_text(user_message), fresh=fresh)
    except Exception:
        logger.debug("claude-code: background-helper preamble failed", exc_info=True)
        return user_message
    if not preamble:
        return user_message
    logger.info("claude-code: telling the model about background helpers (%d chars)", len(preamble))
    if isinstance(user_message, list):
        return [{"type": "text", "text": preamble}, *user_message]
    return f"{preamble}\n\n{user_message if isinstance(user_message, str) else str(user_message or '')}"


def _approval_callback():
    try:
        from tools.terminal_tool import _get_approval_callback

        return _get_approval_callback()
    except Exception:
        return None


def _finish_turn(
    agent, turn, cfg, *, registry_key, session, user_message, original_user_message,
    messages, should_review_memory,
) -> Dict[str, Any]:
    """Post-turn bookkeeping shared with the codex runtime shape."""

    _user_interrupted = bool(
        turn.interrupted and getattr(agent, "_interrupt_requested", False)
    )
    _interrupt_message = (
        getattr(agent, "_interrupt_message", None) if _user_interrupted else None
    )
    if _user_interrupted:
        agent.clear_interrupt()

    if turn.projected_messages:
        from agent.message_metadata import append_message

        for projected in turn.projected_messages:
            append_message(messages, projected)
        # Early-return path: flush the projected rows ourselves (idempotent
        # via _DB_PERSISTED_MARKER; the user turn was flushed at turn start).
        if getattr(agent, "_session_db", None) is not None:
            try:
                flush_ok = agent._flush_messages_to_session_db(messages)
            except Exception:
                flush_ok = False
                logger.warning("claude-code projected-message flush failed", exc_info=True)
            if flush_ok is False:
                logger.warning(
                    "claude-code turn was delivered but could NOT be persisted "
                    "to the session DB (session=%s)",
                    getattr(agent, "session_id", None),
                )

    agent._iters_since_skill = (
        getattr(agent, "_iters_since_skill", 0) + turn.tool_iterations
    )
    usage_result = _record_claude_code_usage(agent, turn)

    should_review_skills = False
    if (
        agent._skill_nudge_interval > 0
        and agent._iters_since_skill >= agent._skill_nudge_interval
        and "skill_manage" in agent.valid_tool_names
    ):
        should_review_skills = True
        agent._iters_since_skill = 0

    if not turn.interrupted and turn.error is None:
        try:
            agent._sync_external_memory_for_turn(
                original_user_message=original_user_message,
                final_response=turn.final_text,
                interrupted=False,
                messages=messages,
            )
        except Exception:
            logger.debug("external memory sync raised", exc_info=True)

    # Background review is refused inside background_review._run_review_in_thread
    # for this api_mode (every caller converges there); nothing to gate here.
    if (
        turn.final_text
        and not turn.interrupted
        and (should_review_memory or should_review_skills)
    ):
        try:
            agent._spawn_background_review(
                messages_snapshot=list(messages),
                review_memory=should_review_memory,
                review_skills=should_review_skills,
            )
        except Exception:
            logger.debug("background review spawn raised", exc_info=True)

    final_text = turn.final_text
    if turn.error and not final_text:
        final_text = turn.error
    return {
        "final_response": final_text,
        "messages": messages,
        "api_calls": 1,
        "completed": not turn.interrupted and turn.error is None,
        "partial": turn.interrupted or turn.error is not None,
        "interrupted": _user_interrupted,
        **({"interrupt_message": _interrupt_message} if _interrupt_message else {}),
        "error": turn.error,
        "agent_persisted": True,
        "claude_session_id": turn.session_id,
        **usage_result,
    }
