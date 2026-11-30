"""``browser_exec``: drive a real browser through the Browser Use CLI engine (browser-harness,
https://browser-use.com), Hermes' only core browser tool.

The harness speaks CDP to whatever ``tools.browser_session`` resolved for the call: an operator
``BU_CDP_*`` endpoint, a ``/browser connect`` override, a cloud provider's session, or a local browser
(real profile, Lightpanda, or the packaged Chromium started by ``tools.browser_launcher``).
"""

import contextlib
import contextvars
import functools
import importlib
import importlib.util
import json
import logging
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional

from hermes_cli.process_identity import (
    own_process_groups, register_child, release_process_group_once_empty, spawn_env, spawned_by_this_process)
from hermes_constants import get_hermes_home, hermes_home_key
from tools import browser_exec_health as exec_health
from tools.browser_harness_dirs import (
    daemon_env, daemon_identity, harness_current_target, harness_pid_file, namespace_harness_dirs)
from tools.browser_lightpanda import merge_sane_path
from utils import is_truthy_value

logger = logging.getLogger(__name__)

_BROWSER_USE_PROVIDER = "browser-use"
# The one credential the harness itself reads (BU_AUTOSPAWN of a Browser Use cloud browser).
_HARNESS_PASSTHROUGH_KEYS: tuple[str, ...] = ("BROWSER_USE_API_KEY",)

# Cloud daemon names become the BU_NAME env var
_SESSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")

# Set on the env dict by the CDP resolvers when the resolved browser is EXCLUSIVE to this named session
# (per-name provider / named BU cloud / Lightpanda). Popped before the subprocess launches — never exported.
_PRIVATE_BROWSER_SENTINEL = "_HERMES_BU_PRIVATE_BROWSER"
# Internal route provenance: this exec resolved to a browser on the Bot Desktop display and must use
# the same human-control lease fence as the built-in browser tools. Popped before launching the CLI.
_BOT_DESKTOP_BROWSER_SENTINEL = "_HERMES_BU_BOT_DESKTOP_BROWSER"
# The note when the consented real profile could not load (the route fell back). Popped before launch.
_REAL_PROFILE_FALLBACK_SENTINEL = "_HERMES_BU_REAL_PROFILE_FALLBACK"
# local=True whose real profile could not load: run on the local sidecar browser. Popped before launch.
_LOCAL_FALLBACK_SENTINEL = "_HERMES_BU_LOCAL_FALLBACK"
# Fork (owner decision 2026-11-12): the signed-in profile could not load and nobody has agreed to
# continue signed out. Marks the route error so browser_exec returns the question, not a browser.
_REAL_PROFILE_REFUSED_SENTINEL = "_HERMES_BU_REAL_PROFILE_REFUSED"
# Where new/hidden tabs may be brought to the front: a browser_use_shot.ACTIVATE_* mode. Popped before launch.
_CLOUD_BROWSER_SENTINEL = "_HERMES_BU_CLOUD_BROWSER"

# Prepended to the model's code for named sessions on SHARED browsers (a /browser connect CDP override): the
# harness daemon attaches to the first existing page at startup, so two fresh named daemons can land on the
# SAME tab. Steering each onto a tab it created prevents clobbering. Runs once per daemon (marker keyed by
# BU_NAME + daemon pid).
_OWN_TAB_PREAMBLE = """\
# hermes: pin this named session to its own tab (once per daemon process)
def _hermes_ensure_own_tab():
    import os as _os, tempfile as _tf
    _name = _os.environ.get("BU_NAME", "default")
    try:
        # Key the marker by the daemon's pid so a daemon restart (which
        # re-attaches to the first shared page) re-pins automatically,
        # while agent-driven tab switches mid-session are left alone.
        from browser_harness import _ipc as _bipc
        _dpid = _bipc.pid_path(_name).read_text().strip() or "0"
    except Exception:
        _dpid = "0"
    _uid = _os.getuid() if hasattr(_os, "getuid") else 0
    _marker = _os.path.join(
        _tf.gettempdir(), "hermes-bu-owntab-%s-%s-%s" % (_uid, _name, _dpid)
    )
    if _os.path.exists(_marker):
        return
    try:
        # Force a fresh target: new_tab() would REUSE a blank current tab,
        # which is exactly the tab a sibling daemon may also hold.
        _tid = cdp("Target.createTarget", url="about:blank").get("targetId")
        if _tid:
            switch_tab(_tid)
    except Exception:
        pass  # best-effort: worst case is pre-fix behavior
    try:
        # Shared temp root + predictable name: never truncate through a planted symlink.
        _os.close(_os.open(_marker, _os.O_WRONLY | _os.O_CREAT | getattr(_os, "O_NOFOLLOW", 0), 0o600))
    except OSError:
        pass
_hermes_ensure_own_tab()
del _hermes_ensure_own_tab
"""

_DEFAULT_TIMEOUT_S = 300
_MIN_TIMEOUT_S = 5
_MAX_TIMEOUT_S = 1800
_STDERR_CAP_CHARS = 4000

_TASK_ID_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")  # filesystem-safe task ids
# Screenshot paths printed by capture_screenshot(): POSIX or Windows drive-letter absolute.
_IMAGE_PATH_RE = re.compile(r"((?:[A-Za-z]:[\\/]|/)[^\s\"']+?\.(?:png|jpe?g|webp))", re.IGNORECASE)
# http(s) URL literals in exec code, checked against the browser URL policy
_URL_RE = re.compile(r"https?://[^\s'\"\\)]+", re.IGNORECASE)


def _quiet(fn: Callable[[], Any], default: Any, log_prefix: str = "") -> Any:
    """``fn()``, or ``default`` on any exception (debug-logged when ``log_prefix`` is set)."""
    try:
        return fn()
    except Exception as e:
        if log_prefix:
            logger.debug("%s: %s", log_prefix, e)
    return default


def _lazy_call(module: str, name: str, default: Any, log_prefix: str) -> Any:
    """Call ``module.name()`` resolved at call time (tests stub the module / patch the
    attribute); on any failure log ``log_prefix`` and return ``default``."""
    return _quiet(lambda: getattr(importlib.import_module(module), name)(), default, log_prefix)


def _real_profile_consented() -> bool:
    return _lazy_call("tools.browser_session_cloud", "use_real_profile", False, "real-profile consent lookup failed")


def _cloud_backend_configured() -> bool:
    """True when browser_exec's default browser is a cloud one (a provider, a failed provider lookup, or a
    legacy Browser Use cloud config) -- the same test the real-profile route uses. Only then does
    ``local`` choose anything: without one, every call already runs in the person's signed-in copy."""
    try:
        from tools.browser_session_cloud import get_cloud_provider
    except Exception:  # pragma: no cover — stubbed session layer in tests
        return False
    return (_quiet(get_cloud_provider, object()) is not None
            or is_legacy_browser_use_cloud_config(_read_browser_cfg()))


# A Google sign-in WALL: a page where Google asks the person to prove it is them -- a passkey
# (challenge/pk), a security key (challenge/sk), a password (challenge/pwd), a code or phone prompt
# (challenge/ipp, /totp, /az, /dp, /selection...), a "verify it's you" speedbump, or a refused sign-in.
# NOT the account chooser or the consent screen (the model clicks through those: 2026-09-24 on Peerlist it
# did), and NOT a signed-out Google Account landing page (myaccount.google.com/intro,
# www.google.com/account/about -- seen 2026-09-29): being signed out of myaccount says nothing about
# whether "Continue with Google" on another site will work.
_GOOGLE_WALL_RE = re.compile(
    r"https?://accounts\.google\.com/[^\s'\"]*?(?:/challenge/|passkey|webauthn|/speedbump|/signin/rejected)"
    r"[^\s'\"]*", re.IGNORECASE)


def _google_sign_in_wall(stdout: str, step: Optional[dict]) -> Optional[str]:
    """The URL of the Google wall this call ended on (see ``_GOOGLE_WALL_RE``), else None. A person-step
    the page probe found on accounts.google.com (a passkey prompt read from the page) is one too."""
    url = str((step or {}).get("url") or "")
    if re.match(r"https?://accounts\.google\.com(?:[/:?#]|$)", url, re.IGNORECASE):
        return url
    hits = _GOOGLE_WALL_RE.findall(stdout or "")
    return hits[-1] if hits else None


def _set_cdp_env(env: dict, cdp: str) -> None:
    """Export a CDP endpoint under the BU_CDP_* contract (http(s) → URL, else WS)."""
    env["BU_CDP_URL" if cdp.startswith(("http://", "https://")) else "BU_CDP_WS"] = cdp


def _has_cdp_env(env: dict) -> bool:
    return bool(env.get("BU_CDP_WS") or env.get("BU_CDP_URL"))


def _export_session_cdp(env: dict, get_session_info: Callable[[str], Any], cache_key: str,
                        fail_msg: Callable[[Exception], str], no_cdp_msg: str) -> Optional[str]:
    """Export the CDP endpoint from ``get_session_info(cache_key)``; error string on failure / no CDP."""
    try:
        cdp = str((get_session_info(cache_key) or {}).get("cdp_url") or "")
    except Exception as e:
        return fail_msg(e)
    if not cdp:
        return no_cdp_msg
    _set_cdp_env(env, cdp)
    return None


class _CodeUrlVerdict(NamedTuple):
    """What one pass over a code blob's URL literals decided (see ``_code_url_verdict``)."""

    blocked: Optional[str]
    local_sidecar: bool


def _code_url_verdict(code: str) -> _CodeUrlVerdict:
    """One pass over the code's URL literals: the blocking error, if any, and whether the call must run on
    the hybrid LOCAL sidecar. Each URL's routing predicate is evaluated ONCE and feeds both answers: it
    resolves DNS unmemoised, so a rebinding host evaluated twice could relax the private-address floor and
    still route to the cloud provider."""
    from tools.browser_url_policy import evaluate_url_safety, hybrid_routes_locally
    local_sidecar = False
    for url in _URL_RE.findall(code or ""):
        routes_local = hybrid_routes_locally(url)
        local_sidecar = local_sidecar or routes_local
        err = evaluate_url_safety(url, auto_local=routes_local)
        if err:
            return _CodeUrlVerdict(err.get("error", "Blocked: unsafe URL"), local_sidecar)
    return _CodeUrlVerdict(None, local_sidecar)


def _harness_credentials() -> dict:
    """The harness's own credential from the active profile's secret scope, never ``os.environ``: under
    multiplex that holds the LAUNCH profile's key, and a served profile's browser runs on its own (or none)."""
    from agent.secret_scope import current_secret_scope, get_secret, serves_routed_profile
    routed = serves_routed_profile()
    scope = (current_secret_scope() or {}) if routed else None
    values = {key: (scope.get(key) if routed else get_secret(key)) for key in _HARNESS_PASSTHROUGH_KEYS}
    return {key: value for key, value in values.items() if value is not None}


def _run_as_target():
    """(fork) The terminal.run_as_user target the browser_exec CLI runs as, or None (off).
    browser_exec runs model-written Python, so under a sandboxed terminal it is sandboxed too; a target
    that is configured and unusable raises (tools.environments.run_as.RunAsUnavailable): nothing runs."""
    from tools.environments import run_as
    return run_as.resolve()


def _sandbox_screenshot_dir(target) -> str:
    """The ONE place a screenshot is attached from under run_as: the harness's tmp dir, pinned."""
    return os.path.join(target.home, ".config", "browser-harness", "tmp")


def _base_subprocess_env() -> dict:
    from tools.browser_session import build_browser_env
    env = build_browser_env()
    target = _run_as_target()
    if target is None:
        env.update(_harness_credentials())
    else:
        # (fork) No harness credential reaches a uid that runs model-written code, and every dir the
        # harness makes (runtime sockets, screenshots, logs) is the target's own.
        env.update({"HOME": target.home, "TMPDIR": target.tmp,
                    "BH_HOME": os.path.join(target.home, ".config", "browser-harness"),
                    "BH_TMP_DIR": _sandbox_screenshot_dir(target)})
    # The harness runs on Hermes's own interpreter, but a bundled Desktop install boots that
    # interpreter with its site dir on PYTHONPATH (no venv to activate), and the harness's daemon
    # re-runs sys.executable. Point PYTHONPATH at the harness's site dir, replacing whatever the
    # agent process inherited, so both the CLI and its daemon import the same packages.
    env.pop("PYTHONHOME", None)
    site_dir = _harness_site_dir()
    if site_dir:
        env["PYTHONPATH"] = site_dir
    else:
        env.pop("PYTHONPATH", None)
    # Profile workers can inherit a version-manager-only PATH; the CLI's shell helpers need /usr/bin.
    env["PATH"] = merge_sane_path(env.get("PATH", ""))
    env.setdefault("ANONYMIZED_TELEMETRY", "false")
    # The harness reuses any live daemon of a BU_NAME in its runtime dir, and that dir is per OS user:
    # every profile (served, CLI, cron) gets its own, or one drives another's attached browser (#149829).
    namespace_harness_dirs(env, hermes_home_key())
    # A daemon the CLI starts inherits this tag; _own_harness_daemon owns only one that names us.
    env.update(spawn_env("browser-harness-daemon"))
    return env


def _read_browser_cfg() -> dict:
    """Return the ``browser:`` config section, or {} on any failure."""
    try:
        from tools.browser_session_cloud import browser_section
        return browser_section()
    except Exception as e:
        logger.debug("Could not read browser config section: %s", e)
        return {}


def _use_gateway(browser_cfg: dict) -> bool:
    """True when the browser section selects the Nous Tool Gateway — by the current ``hermes tools``
    picker row (``cloud_provider: nous``) or the pre-picker ``use_gateway: true`` flag. Reading only
    the legacy flag missed every picker-configured gateway, and the direct-API branch it fell into
    holds no credentials in managed mode (#108310)."""
    if is_truthy_value(browser_cfg.get("use_gateway"), default=False):
        return True
    try:
        from tools.tool_backend_helpers import NOUS_MANAGED_PROVIDER
    except Exception:  # pragma: no cover — helper ships with the package
        return False
    return str(browser_cfg.get("cloud_provider") or "").strip().lower() == NOUS_MANAGED_PROVIDER


def is_legacy_browser_use_cloud_config(browser_cfg: dict) -> bool:
    """True for pre-CLI direct-API Browser Use cloud configs: no cloud_provider (or ``browser-use``), not the
    Nous gateway, and BROWSER_USE_API_KEY set; the CLI then reaches Browser Use cloud natively."""
    if not isinstance(browser_cfg, dict):
        return False
    provider = str(browser_cfg.get("cloud_provider") or "").strip().lower()
    if provider not in {"browser-use", ""} or _use_gateway(browser_cfg):
        return False
    return _browser_use_api_key_set()


def _browser_use_api_key_set() -> bool:
    """BROWSER_USE_API_KEY for the served profile: the only credential Hermes autospawns BU cloud with.
    Profile-scoped so a multiplexed secondary never inherits the default's cloud mode."""
    from agent.secret_scope import get_secret
    return bool(get_secret("BROWSER_USE_API_KEY", ""))


def _harness_site_dir() -> Optional[str]:
    """The site dir Hermes's interpreter imports ``browser_harness`` from, or None."""
    spec = importlib.util.find_spec("browser_harness")
    if spec is None or not spec.origin:
        return None
    return str(Path(spec.origin).resolve().parent.parent)


def _find_cli() -> Optional[list[str]]:
    """The Browser Use CLI's engine (browser-harness) is a core dependency of Hermes's own venv,
    so every install, the Desktop bundle included, runs it on the current interpreter."""
    if _harness_site_dir() is None:
        return None
    return [sys.executable, "-m", "browser_harness.run"]


def browser_exec_available() -> bool:
    """check_fn: browser-harness is importable (a core dependency). Never launches or opens sockets."""
    return _find_cli() is not None


# (fork) The pre-rewire name: a host app that seeds Hermes (Memoe) asks it whether browser_exec is
# offered. browser_exec is the only browser now, so it is the same question.
is_browser_use_cli_mode = browser_exec_available


def _workspace_dir(task_id: Optional[str]) -> Optional[str]:
    """Stable per-task scratch dir that persists across browser_exec calls"""
    if os.environ.get("BH_AGENT_WORKSPACE"):
        return os.environ["BH_AGENT_WORKSPACE"]
    target = _run_as_target()
    if target is not None:  # (fork) the target's own dir, made as the target
        safe = _TASK_ID_SAFE_RE.sub("_", str(task_id or "default"))[:80] or "default"
        path = os.path.join(target.home, "browser-workspace", safe)
        try:
            from tools.environments import run_as
            run_as.ensure_dirs(target, [path])
            return path
        except Exception as e:
            logger.debug("browser_exec sandbox workspace unavailable: %s", e)
            return None
    try:
        safe = _TASK_ID_SAFE_RE.sub("_", str(task_id or "default"))[:80] or "default"
        path = Path(get_hermes_home()) / "cache" / "browser-use" / "workspace" / safe
        path.mkdir(parents=True, exist_ok=True)
        return str(path)
    except Exception as e:
        logger.debug("browser_exec workspace unavailable: %s", e)
        return None


def _fetch_sandbox_screenshot(target, since: float) -> Optional[str]:
    """(fork) Under run_as, the newest image the harness wrote in its pinned tmp dir during this call,
    copied out BY THE TARGET UID (``cat`` run as it) into a gateway-private file. Never a path taken from
    the browser's output, and never opened as the gateway: a symlink planted there can only reach what
    the target could already read."""
    import tempfile
    from tools.environments import run_as
    shots = _sandbox_screenshot_dir(target)
    script = ('cd "$1" 2>/dev/null || exit 3; f=$(find . -maxdepth 1 -type f -newermt "@$2" '
              '\\( -name "*.png" -o -name "*.jpg" -o -name "*.jpeg" -o -name "*.webp" \\) '
              '-printf "%T@ %f\\n" 2>/dev/null | sort -rn | head -1 | cut -d" " -f2-); '
              '[ -n "$f" ] || exit 4; head -c 20000000 -- "$f"')
    try:
        r = subprocess.run(run_as.argv(target, ["/bin/sh", "-c", script, "sh", shots, str(int(since) - 1)],
                                       run_as.clean_env(target)),
                           capture_output=True, timeout=20, cwd="/", stdin=subprocess.DEVNULL)
    except Exception as e:
        logger.debug("sandbox screenshot fetch failed: %s", e)
        return None
    if r.returncode != 0 or not r.stdout:
        return None
    head = r.stdout[:12]
    ext = ".png" if head.startswith(b"\x89PNG") else ".jpg" if head.startswith(b"\xff\xd8") else \
        ".webp" if head[8:12] == b"WEBP" else None
    if ext is None:
        return None  # not an image: never attached
    fd, out = tempfile.mkstemp(prefix="sandbox-shot-", suffix=ext)
    with os.fdopen(fd, "wb") as fh:
        fh.write(r.stdout)
    return out


def _find_screenshot(stdout: str, since: float) -> Optional[str]:
    """Last screenshot path printed during this exec that exists and was written after
    the exec started, or None."""
    target = _run_as_target() if os.name == "posix" else None
    if target is not None:
        return _fetch_sandbox_screenshot(target, since)
    for path in reversed(_IMAGE_PATH_RE.findall(stdout or "")):
        try:
            if os.path.isfile(path) and os.path.getmtime(path) >= since - 1:
                return path
        except OSError:
            continue
    return None


def _native_screenshot_result(result: dict[str, Any], path: str) -> Optional[dict[str, Any]]:
    """Build a multimodal tool result attaching path for vision models"""
    try:
        from tools.vision_tools import (_EMBED_MAX_DIMENSION,
                                        _resize_image_for_vision, _should_use_native_vision_fast_path)
        from tools.vision_tools_history_budget import resolve_embed_target_bytes
        if not _should_use_native_vision_fast_path():
            return None
        # History-reuse cap: this data URL bakes into the tool result and is re-sent every later turn —
        # same policy as the vision_analyze native embed.
        data_url = _resize_image_for_vision(Path(path), mime_type="image/png",
                                            max_base64_bytes=resolve_embed_target_bytes(),
                                            max_dimension=_EMBED_MAX_DIMENSION, force_jpeg=True)
        text = json.dumps(result, ensure_ascii=False)
        attached = text + "\n\nThe screenshot from this call is attached — inspect it with your native vision."
        return {"_multimodal": True, "text_summary": text, "meta": {"screenshot_path": path, "native_vision": True},
                "content": [{"type": "text", "text": attached}, {"type": "image_url", "image_url": {"url": data_url}}]}
    except Exception as e:
        logger.debug("Native screenshot attach failed (falling back to text): %s", e)
        return None


def _served_profile_tag() -> str:
    """``""`` outside a served-profile scope (every legacy key stays byte-identical); under a
    multiplexed turn, the routed profile's home key — one profile's browser must never be handed
    to another that happens to use the same session name or task id (#110032)."""
    from hermes_constants import get_hermes_home_override, hermes_home_key
    return "" if get_hermes_home_override() is None else hermes_home_key()


def _backend_cache_key(task_id: Optional[str], session_name: str = "", sidecar: bool = False) -> str:
    """Session-cache key for a backend browser: named sessions get their own; served profiles get their own.
    ``sidecar`` appends the hybrid ``::local`` suffix, which makes ``_get_session_info`` build local Chromium
    even when a cloud provider is configured."""
    key = f"bu-named-{session_name}" if session_name else (task_id or "browser-exec-default")
    tag = _served_profile_tag()
    key = f"{key}@{tag}" if tag else key
    return f"{key}::local" if sidecar else key


def _sidecar_daemon_name(name: str) -> str:
    """BU_NAME of the harness daemon serving the hybrid local sidecar. The daemon reads BU_CDP_* once at
    spawn and outlives the call, so sharing the cloud route's daemon would relay a private URL to the
    cloud browser it is already attached to. User session names cannot start with ``_``."""
    return f"_local_{name or 'default'}"[:64]


def _export_real_profile_note(env: dict, key: str) -> None:
    """The session layer decides real profile vs fresh browser once per key; carry its note (if it fell
    back) so the result reports the browser this call actually drives."""
    from tools.browser_session import real_profile_note
    note = real_profile_note(key)
    if note:
        env.setdefault(_REAL_PROFILE_FALLBACK_SENTINEL, note)


def _mark_local_browser(env: dict, session: dict, key: str) -> None:
    """Flags for a LOCAL session browser: it runs on the Bot Desktop display (lease fence), and unless a
    persistent profile / the real-profile browser is shared by every key, it is exclusive to this key (no
    own-tab preamble: nothing to share a tab with)."""
    features = session.get("features") or {}
    env[_BOT_DESKTOP_BROWSER_SENTINEL] = "lightpanda" if features.get("lightpanda") else "local"
    if not session.get("shared_profile") and not features.get("real_profile"):
        env[_PRIVATE_BROWSER_SENTINEL] = "1"
    _export_real_profile_note(env, key)


def _resolve_local_cdp(env: dict, task_id: Optional[str], session_name: str = "",
                       sidecar: bool = False) -> Optional[str]:
    """Local browser for this cache key through the session layer: the consented real profile, Lightpanda
    (``browser.engine: lightpanda``), or the packaged Chromium. Never the harness's own discovery of the
    user's installed Chrome (chrome://inspect toggle + Allow popup per run, blocked on Chrome >=136)."""
    from tools.browser_lightpanda import using_lightpanda_engine
    from tools.browser_session import get_session_info
    key = _backend_cache_key(task_id, session_name, sidecar)
    session: dict = {}

    def _session_info(cache_key: str) -> dict:
        session.update(get_session_info(cache_key) or {})
        return session

    if _quiet(using_lightpanda_engine, False):
        fail = lambda e: (f"Lightpanda could not be started: {e} Set browser.engine to auto "
                          "to use local Chrome, or switch backends via `hermes tools` → Browser Automation.")
    else:
        fail = lambda e: (f"The local browser could not be started: {e} "
                          "Run `hermes tools` → Browser Automation to (re)install Chromium, or switch backends.")
    err = _export_session_cdp(env, _session_info, key, _local_failure(fail),
                              "The local browser session returned no CDP endpoint.")
    if err is None:
        _mark_local_browser(env, session, key)
    return err


def _local_failure(fail: Callable[[Exception], str]) -> Callable[[Exception], str]:
    """(fork) Two local-browser failures keep their own words instead of ``fail``'s "(re)install Chromium":
    a fixable cause (``tools.fix_reasons``: the session layer refusing a signed-in profile that cannot
    load) keeps its code, and while the host app is still downloading its browser
    (``browser_tool_install._browser_pending``) the call says exactly that -- nothing is for anyone to
    reinstall."""
    def _fail(e: Exception) -> str:
        from tools.fix_reasons import FixMessage, fields_of
        if fields := fields_of(e):
            return FixMessage(str(e), fields)
        from tools.browser_tool_install import _browser_pending, browser_pending_message
        if _quiet(_browser_pending, False):
            return browser_pending_message()
        return fail(e)
    return _fail


# (fork) The pre-rewire name, still read by a host app's suites (Memoe's test-hermes-browser.sh).
_resolve_managed_chromium_cdp = _resolve_local_cdp


def _resolve_backend_cdp(env: dict, task_id: Optional[str], session_name: str = "",
                         force_local_sidecar: bool = False) -> Optional[str]:
    """Point the harness at the configured backend's CDP endpoint; error string on failure.

    Precedence: (1) ``BU_CDP_WS``/``BU_CDP_URL`` already in env (operator override); (2) ``BROWSER_CDP_URL``
    env / ``browser.cdp_url`` (``/browser connect``); (3) a cloud provider via ``browser_session.get_session_info``
    (per-key cache, expiry, reaper, atexit; a provider failure falls back to a local browser);
    (4) the local engine — ``browser.engine: lightpanda`` or Hermes' packaged Chromium via the launcher
    (never the harness's own discovery of the user's installed Chrome); (5) BU direct-API configs WITH
    ``BROWSER_USE_API_KEY`` → None (checked before (3)): the CLI reaches BU cloud natively (BU_AUTOSPAWN); a
    keyless ``browser-use`` provider (managed-gateway autodetect, or a selection missing its key) takes (3).
    ``session_name`` (BU_NAME) keys the session cache so each name gets its OWN browser — what makes named
    sessions concurrent-safe.

    ``force_local_sidecar`` skips step (3): the call runs on the local engine under the ``::local`` cache
    key (hybrid routing; see ``browser_url_policy.hybrid_routes_locally``). It sits BELOW the two operator overrides, and the
    sidecar verdict never fires while a CDP override is set."""
    if _has_cdp_env(env):
        return None
    from tools.browser_session import get_session_info
    from tools.browser_session_cdp import get_cdp_override
    from tools.browser_session_cloud import get_cloud_provider
    override = _quiet(get_cdp_override, "")
    if override:
        _set_cdp_env(env, override)
        return None
    if force_local_sidecar:
        return _resolve_local_cdp(env, task_id, session_name, sidecar=True)
    provider = _quiet(get_cloud_provider, None, "Cloud provider lookup failed")
    if provider is None:
        return _resolve_local_cdp(env, task_id, session_name)

    # Browser Use direct-API configs: the CLI talks to BU cloud natively (BU_AUTOSPAWN) — the
    # legacy provider would create a second, redundant session. Nous-gateway configs (cloud_provider: nous
    # from the picker, or the pre-picker use_gateway: true) DO resolve through the provider: the gateway
    # provisions the browser server-side and returns its CDP URL. Without BROWSER_USE_API_KEY the CLI cannot
    # autospawn, and the provider is either the managed gateway (autodetect on a never-configured install) or
    # a selection missing its key; both go through the session path (gateway CDP, or the session layer's
    # local-Chromium fallback) instead of leaving the harness to hunt for an installed Chrome.
    provider_key = str(getattr(provider, "name", "") or "").strip().lower()
    if provider_key == _BROWSER_USE_PROVIDER and not _use_gateway(_read_browser_cfg()) and _browser_use_api_key_set():
        env[_PRIVATE_BROWSER_SENTINEL] = "1"  # named BU cloud browsers are exclusive to their daemon
        # Only intent: the harness attaches to a local Chrome already listening instead of autospawning, so
        # the live daemon's own report decides.
        from tools.browser_use_shot import ACTIVATE_IF_CLOUD
        env[_CLOUD_BROWSER_SENTINEL] = ACTIVATE_IF_CLOUD
        return None

    provider_name = type(provider).__name__
    session: dict = {}

    def _session_info(key: str) -> dict:
        session.update(get_session_info(key) or {})
        return session

    key = _backend_cache_key(task_id, session_name)
    err = _export_session_cdp(
        env, _session_info, key,
        lambda e: (f"Cloud browser provider {provider_name} failed to provide a session: {e}. "
                   "Fix the provider configuration or switch backends via `hermes tools` → Browser Automation."),
        f"Cloud browser provider {provider_name} returned no CDP endpoint, so browser_exec "
        "cannot drive it. Pick a CDP-capable provider via `hermes tools` → Browser Automation.",
    )
    if session.get("fallback_from_cloud"):
        # The provider failed (rate limit, quota, outage) and the session layer fell back to a LOCAL
        # browser for this key; it already carries its CDP URL.
        logger.warning("browser_exec: %s failed (%s); using local Chromium for this session",
                       provider_name, session.get("fallback_reason"))
        if err is None:
            _mark_local_browser(env, session, key)
        return err
    if err is None:
        from tools.browser_use_shot import ACTIVATE_ALWAYS
        env[_CLOUD_BROWSER_SENTINEL] = ACTIVATE_ALWAYS  # the provider's own session: the harness connects only there
    # A provider browser keyed bu-named-<name> is exclusive to this session — the
    # own-tab preamble would just leak a blank tab into it.
    if err is None and session_name:
        env[_PRIVATE_BROWSER_SENTINEL] = "1"
    return err


def _resolve_real_profile_cdp(env: dict, force_local: bool) -> Optional[str]:
    """Point the harness at the user's real-profile copy-browser (a SNAPSHOT of their default Chromium
    profile, hermes_cli.browser_connect) when consented. Two ways in: the effective backend is already local
    (no provider, CDP override, or legacy BU cloud config) → silent upgrade; or ``force_local`` (consent-gated
    ``local`` arg) → the user's browser even under a cloud backend. Operator overrides (BU_CDP_* env,
    /browser connect, ``browser.cdp_url``) own the session either way. A launch error is returned;
    ``_route_backend`` then falls back to the normal backend and reports it, never silently."""
    if not _real_profile_consented() or _has_cdp_env(env):
        return None
    from tools.browser_session_cdp import get_cdp_override_raw
    from tools.browser_session_cloud import get_cloud_provider
    from tools.browser_session_real_profile import real_profile_cdp
    if _quiet(get_cdp_override_raw, ""):
        return None
    # Only auto-upgrade genuinely-local attaches; any cloud path (provider, provider lookup failure, or
    # legacy BU cloud config) stays on its backend unless the model passes local=true.
    if not force_local and (_quiet(get_cloud_provider, object()) is not None
                            or is_legacy_browser_use_cloud_config(_read_browser_cfg())):
        return None
    cdp, err = real_profile_cdp()
    if cdp and not err:
        _set_cdp_env(env, cdp)
        env[_BOT_DESKTOP_BROWSER_SENTINEL] = "local"  # the user's real Chromium, whatever browser.engine says
    return err or None


def _attach_vault_supervisor(env: dict, task_id: Optional[str]) -> None:
    """Attach the per-task CDP supervisor to the browser this exec drives so ``browser_vault`` fill has
    a secret-capable WebSocket (never argv) into the SAME browser. Only CDP-routed backends expose an
    endpoint; BU direct-cloud (BU_AUTOSPAWN) does not, and the vault tools report ``supervisor_required``."""
    cdp = env.get("BU_CDP_WS") or env.get("BU_CDP_URL")
    if not cdp:
        return
    try:
        from tools.browser_session_cdp import get_dialog_policy_config, resolve_cdp_override
        from tools.browser_supervisor import SUPERVISOR_REGISTRY
        policy, timeout_s = get_dialog_policy_config()
        policy = exec_health.exec_dialog_policy(policy)  # no browser_dialog tool → never hold a page 300 s for one
        sup = SUPERVISOR_REGISTRY.get_or_start(task_id=task_id or "default", cdp_url=resolve_cdp_override(cdp),
                                               dialog_policy=policy, dialog_timeout_s=timeout_s)
        if sup is not None and getattr(sup, "dialog_policy", policy) != policy:
            sup.dialog_policy = policy  # a supervisor started earlier keeps running: correct it in place
    except Exception as exc:
        logger.debug("browser_exec: CDP supervisor attach failed (non-fatal): %s", exc)


def _record_driven_tab(env: dict, task_id: Optional[str]) -> None:
    """Tell the task's vault supervisor which tab this exec's daemon drives, so a later
    ``browser_vault`` fill lands in that tab rather than the first one on the origin."""
    if not (env.get("BU_CDP_WS") or env.get("BU_CDP_URL")):
        return
    from tools.browser_supervisor import SUPERVISOR_REGISTRY
    supervisor = SUPERVISOR_REGISTRY.get(task_id or "default")
    if supervisor is not None:
        supervisor.set_driven_target(harness_current_target(env))


def _route_backend(env: dict, session: str, task_id: Optional[str], local: bool,
                   force_local_sidecar: bool = False, real_profile: bool = True,
                   allow_signed_out: bool = False) -> Optional[str]:
    """Resolve where the harness connects; returns an error string or None. Real-profile consent runs
    BEFORE provider resolution so a hit short-circuits the cloud path via the BU_CDP_* env contract. Named
    sessions compose with the backend: BU_NAME namespaces the harness daemon (IPC socket, log, pid) and on
    provider backends additionally keys its own cloud browser.

    ``force_local_sidecar`` (a call carrying a private URL) declines the cloud provider for the hybrid local
    sidecar; unlike ``local`` (the consent-gated real-profile browser) it never touches the user's profile."""
    # ``real_profile=False``: this route already fell back, so it stays on its fresh browser instead
    # of swapping browsers mid-task once the profile frees up.
    rp_err = _resolve_real_profile_cdp(env, force_local=local) if real_profile else None
    # ASK, THEN CONTINUE (fork; owner decision 2026-11-12). Upstream falls back to a signed-out browser
    # here and says so afterwards; the fork used to stop dead. Neither: without the person's yes
    # (``allow_signed_out`` on this call, or an earlier yes remembered for this route as
    # ``real_profile=False``) a profile that cannot load returns its reason and NO browser. The
    # caller turns that into the question. This is the one place that decides it — a signed-out
    # browser reached from below this line without the opt-in is the bug the tests pin.
    if rp_err and not allow_signed_out:
        env[_REAL_PROFILE_REFUSED_SENTINEL] = "1"
        return rp_err
    # local=True is only served by the real-profile route; consent off must not pretend.
    if local and not _has_cdp_env(env) and not _real_profile_consented():
        return ("local=true was requested but browser.use_real_profile is off. Enable it in config.yaml "
                "(browser.use_real_profile: true) or the desktop Settings → Browser section, then retry.")
    # local=True promised the user's own machine: a profile that can't load runs on a fresh LOCAL browser
    # (the sidecar, which never loads the profile), never the cloud one. Without ``local`` the session
    # layer makes the one real-profile-or-fresh decision and reports it (_resolve_local_cdp).
    # (fork) Not only ``local``: with the person's yes every such route takes the sidecar, which never
    # loads the profile — the session layer below would try the profile again and refuse.
    if not _has_cdp_env(env) and (rp_err or not real_profile):
        if rp_err:
            from tools.browser_session_real_profile import real_profile_fallback_note
            env[_REAL_PROFILE_FALLBACK_SENTINEL] = real_profile_fallback_note(rp_err)
        env[_LOCAL_FALLBACK_SENTINEL] = "1"
        force_local_sidecar = True
    return _resolve_backend_cdp(env, task_id, session_name=session,
                                force_local_sidecar=force_local_sidecar)


def _group_popen_kwargs() -> dict:
    """Popen kwargs starting the CLI in its own process group (a new session on POSIX) so a
    timeout can take down every process that inherited the capture pipes, not just the CLI
    child. Windows also hides the console window."""
    def _flags() -> dict:
        from hermes_cli._subprocess_compat import windows_hide_flags
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        return {"creationflags": windows_hide_flags() | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
                "startupinfo": si}
    # detached-spawn: ok — awaited CLI; a timeout kills its whole group (_run_cli_killing_process_group)
    return _quiet(_flags, {}, "Windows hide-flags unavailable") if os.name == "nt" else {"start_new_session": True}


def _clamp_timeout(timeout_s: Any) -> int:
    try:
        return max(_MIN_TIMEOUT_S, min(int(timeout_s), _MAX_TIMEOUT_S))
    except (TypeError, ValueError):
        return _DEFAULT_TIMEOUT_S


def _captcha_ladder(result: dict, stdout: str, env: dict, browser_cfg: dict, task_id: Optional[str],
                    presence: Optional[dict], stderr: str = "") -> Optional[str]:
    """The CAPTCHA ladder's outcome for this call ("passed" / "needs_person" / "hard_stop" / "report_only"),
    or None when it did not run. Never raises: a broken ladder must not break browser_exec."""
    return _quiet(lambda: importlib.import_module("tools.browser_captcha_ladder").run_for_exec(
        result, stdout, env, browser_cfg, task_id, presence, stderr=stderr), None, "captcha ladder failed")


def _park_check(code: str, task_id: Optional[str]) -> None:
    """Before a call in Moe's own browser: when it is parked (hidden after a hand-back) and this code opens a tab,
    it goes back to headless first -- a new tab in a hidden Chrome puts it back on the person's screen (measured,
    tools/browser_tool_real_profile._parked). Never raises."""
    def check() -> None:
        rp = importlib.import_module("tools.browser_tool_real_profile")
        if rp.opens_a_tab(code) and rp.is_parked():  # parked by this tool process or an earlier one
            rp.back_out_of_sight(task_id)
    _quiet(check, None, "sending Moe's window back out of sight failed")


def _sweep_old_tabs(env: dict, task_id: Optional[str]) -> None:
    """After a call in Moe's OWN driven browser: close every page but the tabs in use (this and other
    conversations' harness tabs) and the most recent few (tools/browser_exec_health.sweep_own_browser).
    Never the person's browser, never while its window is in front of them. Never raises."""
    def sweep() -> None:
        from tools.browser_tool_real_profile import own_browser_to_sweep
        root = own_browser_to_sweep(str(env.get("BU_CDP_URL") or env.get("BU_CDP_WS") or ""))
        if not root:
            return
        mine = exec_health.current_tab(task_id)
        keep = set(exec_health.tabs_in_use()) | ({mine["targetId"]} if mine else set())
        exec_health.sweep_own_browser(root, keep)
    _quiet(sweep, None, "tab sweep failed")


def _captcha_prepare(code: str, env: dict, browser_cfg: dict, task_id: Optional[str], session: str) -> str:
    """Own lane: have the harness note which tab it is attached to, for the ladder's every-call probe."""
    return _quiet(lambda: importlib.import_module("tools.browser_captcha_ladder").prepare_exec(
        code, env, browser_cfg, task_id, session), code, "captcha tab note failed")


# After a whole-group SIGKILL, every pipe holder is dead, so the drain below is normally
# instant; the deadline only guards against a process outside the group still holding a pipe.
_POST_KILL_DRAIN_S = 10.0

# How often a running browser script is checked against Stop. The script drives a real page, so
# every moment after Stop is another click.
_STOP_POLL_S = 0.1


class _StoppedByPerson(Exception):
    """Stop reached a browser script. ``started``: it was running, so pages may have changed."""

    def __init__(self, started: bool):
        super().__init__("stopped")
        self.started = started


def _communicate_until_stopped(proc, code, timeout):
    """``proc.communicate`` in slices, so Stop ends the script now instead of at its time limit
    (up to ``_MAX_TIMEOUT_S``). The input goes with the first slice; ``communicate`` keeps its
    place across a ``TimeoutExpired`` and loses no output."""
    from tools.interrupt import is_interrupted
    deadline = time.monotonic() + timeout
    pending = code
    while True:
        if is_interrupted():
            raise _StoppedByPerson(started=True)
        left = deadline - time.monotonic()
        try:
            return proc.communicate(input=pending, timeout=max(0.0, min(_STOP_POLL_S, left)))
        except subprocess.TimeoutExpired:
            pending = None
            if deadline - time.monotonic() <= 0:
                raise


def _kill_cli_process_group(proc) -> None:
    """SIGKILL the CLI's whole process group (POSIX; ``start_new_session`` made pgid == pid) or,
    on Windows, its process tree via ``taskkill /T /F`` — the only group-wide kill it offers."""
    if os.name == "nt":
        from hermes_cli._subprocess_compat import windows_hide_flags
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10,
                           check=False, creationflags=windows_hide_flags())
        return
    target = getattr(proc, "_hermes_run_as", None)
    if target is not None:  # (fork) the group's members are the target's: the gateway's killpg reaches only sudo
        from tools.environments import run_as
        run_as.kill_group(target, proc.pid, signal.SIGKILL)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL)  # windows-footgun: ok — POSIX only, the nt branch returned above


def _run_cli_killing_process_group(cmd, code, env, timeout):
    """Run the CLI in its own process group and kill the whole group on timeout.

    ``subprocess.run`` only kills the direct child on ``TimeoutExpired``; a grandchild that
    inherited the stdout/stderr pipes (browser_harness daemon / Chrome helper) is orphaned
    still holding them, and on Windows ``run()``'s unbounded post-kill ``communicate()`` then
    blocks on pipe EOF forever — so the tool call, plus its activity heartbeat, wedges (#106244).

    Stop kills the group the same way (``_StoppedByPerson``): this wait was one blocking
    ``communicate``, so a stopped turn's script went on clicking until it finished by itself.
    """
    from tools.interrupt import is_interrupted
    if is_interrupted():
        raise _StoppedByPerson(started=False)
    target = _run_as_target() if os.name == "posix" else None
    popen_env, popen_cwd = env, None
    if target is not None:
        # (fork) The CLI (and the daemon it starts, which inherits this) runs as the target uid with an
        # allowlisted env. The gateway keeps only sudo's handle.
        from tools.environments import run_as
        child_env = run_as.clean_env(target, extra=env, base={})
        cmd = run_as.argv(target, list(cmd), child_env)
        popen_env, popen_cwd = {"PATH": "/usr/bin:/bin"}, "/"

    def spawn():
        proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", env=popen_env, cwd=popen_cwd, **_group_popen_kwargs(),
        )
        proc._hermes_run_as = target
        return proc

    from tools.environments.base import foreground_spawn
    with foreground_spawn(spawn, _kill_cli_process_group) as proc:
        try:
            stdout, stderr = _communicate_until_stopped(proc, code, timeout)
        except (subprocess.TimeoutExpired, _StoppedByPerson):
            _kill_cli_process_group(proc)
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.communicate(timeout=_POST_KILL_DRAIN_S)
            raise
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


def _person_step(stdout: str, env: dict) -> Optional[dict]:
    """A person-only step on the active tab -- a HINT, looked for only when the code's own output
    suggests a stall (a passkey, a challenge URL, "verify"...), and then decided by what the page says
    and offers (tools/browser_person_step.py): imperative challenge wording, English first, in a
    challenge context, with no field on screen to fill and no article -- or a visible challenge frame.
    No script is injected into pages. Within a sub-second budget. None when there is none, nothing could
    be read, or the browser is not local. The model's rule ("a check only the person can complete is
    browser_handoff") holds whether or not this fires."""
    from tools import browser_person_step as ps
    if not ps.suggests_person_step(stdout or ""):
        return None
    cdp = env.get("BU_CDP_URL") or ""
    return _quiet(lambda: ps.probe_active_page(cdp), None, "person-step probe failed") if cdp else None


def _note_person_step(result: dict, step: dict, presence: Optional[dict]) -> None:
    """Put ``needs_person`` on a browser_exec result, and the next move: browser_handoff when the person
    is at this Mac; the words to tell them when they are writing from away; a report (and reach_owner)
    on a turn nobody is at. ``presence`` None = ask now."""
    from tools import browser_person_step as ps
    from tools.browser_chrome_extension import at_this_mac, turn_presence
    if presence is None:
        presence = _quiet(turn_presence, {"live": False, "why": ""}, "turn presence lookup failed")
    result["needs_person"] = {k: v for k, v in step.items() if v}
    what = ps.describe(step)
    here, why = _quiet(lambda: at_this_mac(presence), (False, ""), "at-Mac lookup failed")
    if here:
        hint = (f"The page needs the person: {what}. Moe's browser is out of sight, so they cannot do it yet: call "
                "browser_handoff(reason=...) to put the page in front of them, then wait for them. " + ps.GROUNDING_RULE)
        if ps.is_passkey_challenge(step.get("url") or "", step) and ps.host_of(step.get("url") or "") != "accounts.google.com":
            hint = ps.PASSKEY_OTHER_WAY + " " + hint  # on Google's own page the google_sign_in note says it
    else:
        from tools.browser_handoff_tool import owner_message
        result["needs_person"]["code"] = "person_needed"
        result["needs_person"]["tell_owner"] = owner_message(what, step.get("url") or "", step)
        if presence.get("live") and presence.get("surface") == "local":
            hint = (f"The page needs the person: {what}. They asked from the Mac but {why or 'are not at it now'}: pass "
                    "needs_person.tell_owner to reach_owner(text) if you have that tool (it reaches their phone and "
                    "chats), say it in your reply too, and stop there. " + ps.GROUNDING_RULE)
        elif presence.get("live"):
            hint = (f"The page needs the person: {what}. {why or 'They are away from the Mac'}, so nothing can be shown "
                    "to them: say needs_person.tell_owner in your reply and stop there. " + ps.GROUNDING_RULE)
        else:
            hint = (f"The page needs the person: {what}. This is {why or 'a turn nobody started live'}, so nobody can "
                    "do it now: pass needs_person.tell_owner to reach_owner(text) if you have that tool, report that "
                    "this step is waiting for them, and stop there. " + ps.GROUNDING_RULE)
    result["hint"] = (result["hint"] + " " + hint) if result.get("hint") else hint


#: Chrome's own codes for "the proxy this machine is configured to use did not answer". Moe ticket #20
#: (2026-10-01): every page load ended on chrome-error://chromewebdata with ERR_PROXY_CONNECTION_FAILED
#: because the Mac's system proxy pointed at 127.0.0.1:9096 with nothing listening -- and the model
#: blamed the site. Matched only as Chrome's error page carries them: the code alone on its own line
#: (the page's innerText), or anywhere once the chrome-error:// URL is in the output, so a page that
#: merely mentions the code (a support ticket about it) is not mistaken for one.
_PROXY_ERROR_CODES = r"ERR_PROXY_[A-Z_]+|ERR_TUNNEL_CONNECTION_FAILED"
_PROXY_ERROR_LINE = re.compile(r"(?m)^[ \t]*(?:net::)?(" + _PROXY_ERROR_CODES + r")[ \t]*$")
_PROXY_ERROR_ANY = re.compile(r"(?<![A-Z_])(" + _PROXY_ERROR_CODES + r")(?![A-Z_])")


def _proxy_failure_note(stdout: str, stderr: str = "") -> str:
    """A plain note when a page load ended on Chrome's proxy error page; "" otherwise.
    Never changes how the browser connects (no --no-proxy-server): the proxy is the person's setting."""
    text = "\n".join(t for t in (stdout, stderr) if t)
    if not text:
        return ""
    found = _PROXY_ERROR_LINE.search(text)
    if not found and "chrome-error://" in text:
        found = _PROXY_ERROR_ANY.search(text)
    if not found:
        return ""
    return (f"{found.group(1)}: this Mac's system proxy (System Settings › Network › Proxies; `scutil --proxy` "
            "shows it) isn't answering, so the page never loaded -- this is not the site. Tell the person their "
            "proxy setting is pointing at something that isn't running; retrying the site will fail the same way.")


# How often a running browser_exec re-checks for the daemon its first call starts.
_OWN_DURING_CALL_S = 0.5
# Harness daemons this process drove: each latches BU_CDP_* at start and outlives every call, so a backend
# swap (/browser connect|disconnect) leaves later calls in the old browser until these are stopped.
_driven_daemons: dict[tuple[str, ...], str] = {}  # daemon identity -> home
_driven_daemons_lock = threading.Lock()
_live_generation = functools.partial(_lazy_call, "tools.browser_session_cdp", "live_cdp_generation", 0,
                                     "live CDP generation lookup failed")  # this profile's publish count
# Route cache key -> whether its last browser_exec ran on the hybrid local sidecar.
_exec_route_is_sidecar: dict[str, bool] = {}
# Route cache key -> the note from its real-profile fallback; that route stays on the fallback browser.
_real_profile_fallback: dict[str, str] = {}
_real_profile_note_delivered: set = set()


def stop_harness_daemons(home_key: Optional[str] = None) -> None:
    """Stop every harness daemon this process drove (only ``home_key``'s when given), through the
    harness's own identity-checked ``--reload``; the next browser_exec respawns one on the endpoint
    it resolves then."""
    with _driven_daemons_lock:
        daemons = sorted(key for key, home in _driven_daemons.items() if home_key in (None, home))
        for key in daemons:
            _driven_daemons.pop(key, None)
    _reload_daemons(daemons)


def _published_daemon_pid(env: dict) -> Optional[int]:
    """The pid the harness published for the daemon ``env`` drives (``harness_pid_file``: JSON
    ``{"pid", "started"}`` or a bare pid), or None when there is none."""
    try:
        raw = harness_pid_file(env).read_text(encoding="utf-8-sig").strip()
        return int(json.loads(raw)["pid"]) if raw.startswith("{") else int(raw.split()[0])
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None


def _own_harness_daemon_until_owned(env: dict) -> Optional[bool]:
    """Periodic check while browser_exec runs: own the daemon as soon as it publishes its pid, then
    stop (False). It also stops once the daemon can never be ours (Windows, a managed worker, a daemon
    another Hermes started), instead of re-checking every tick for the whole call."""
    return None if _own_harness_daemon(env) is None else False


def _reload_daemons(daemons) -> None:  # each ``daemon_identity`` daemon, with its own dirs
    cmd = _find_cli() if daemons else None
    if not cmd:
        return
    env = _base_subprocess_env()
    for daemon in daemons:
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            _run_cli_killing_process_group([*cmd, "--reload"], "", daemon_env(env, daemon), 15)
        with _owned_daemon_groups_lock:
            pgid = _owned_daemon_groups.pop(daemon, None)
        if pgid is not None:
            release_process_group_once_empty(pgid)  # a daemon --reload failed to stop stays covered


# Daemon identity (``daemon_identity``: its dirs + BU_NAME) -> process group of the harness daemon this
# process owns. The harness starts its daemon with start_new_session so it outlives each CLI call (that
# is how a session persists across browser_exec calls), which also means it outlives a SIGKILLed or
# OOM-killed Hermes forever (#121095). Its group goes to this process's owner-death supervisor, so it
# dies with us however we die.
_owned_daemon_groups: dict[tuple[str, ...], int] = {}
_owned_daemon_groups_lock = threading.Lock()


def _own_harness_daemon(env: dict) -> Optional[bool]:
    """Hand the daemon behind ``env``'s BU_NAME to the owner-death supervisor.

    The harness publishes its daemon pid in its runtime dir (``harness_pid_file``: JSON
    ``{"pid", "started"}`` or a bare pid). The daemon is accepted only while it is this user's live
    ``browser_harness.daemon`` leading its own session and its spawn tag names this process, so a
    stale or planted pid file, or a daemon another Hermes started, never reaches the supervisor.
    Runs after every browser_exec (and while a long one runs, until the daemon is owned): a pid
    already owned for this daemon costs one file read.

    Returns True once the daemon is owned, False when it can never be (Windows, a managed worker, a
    daemon another Hermes started), None when there is nothing to own yet."""
    if os.name != "posix":
        return False  # Windows: the harness daemon is outside this process's job; nothing to register.
    from agent.runtime_session_store import is_worker_process
    if is_worker_process():
        # A managed per-turn worker never owns it, so a killed worker does not take the browser the
        # next turn's worker drives along (its clean exit still runs the atexit browser cleanup).
        return False
    import psutil

    daemon = daemon_identity(env)
    pid = _published_daemon_pid(env)
    if pid is None:
        logger.debug("browser_exec: no harness daemon pid published for %s", daemon[-1])
        return None
    try:
        with _owned_daemon_groups_lock:
            if _owned_daemon_groups.get(daemon) == pid:
                return True
        proc = psutil.Process(pid)
        argv = proc.cmdline()
        if (os.getsid(pid) != pid or proc.uids().real != os.getuid()  # windows-footgun: ok — posix-only, returned above
                or argv[argv.index("-m") + 1] != "browser_harness.daemon"):
            return None
        if not spawned_by_this_process(pid):
            return False  # another Hermes on the same BU_NAME started it: that Hermes owns it
    except (OSError, ValueError, IndexError, psutil.Error) as exc:
        logger.debug("browser_exec: no harness daemon to supervise for %s: %s", daemon[-1], exc)
        return None
    with _owned_daemon_groups_lock:
        replaced = _owned_daemon_groups.get(daemon)
        _owned_daemon_groups[daemon] = pid
    own_process_groups([pid])
    register_child(pid, "browser-harness-daemon")
    if replaced is not None:
        release_process_group_once_empty(replaced, timeout=0)  # the daemon it replaced; a survivor stays covered
    return True


def _route_exec(env: dict, session: str, task_id: Optional[str], local: bool, local_sidecar: bool,
                route_key: str, allow_signed_out: bool = False) -> tuple[Optional[str], bool]:
    """``_route_backend`` for one browser_exec call; returns ``(error, runs on the local sidecar)``.
    A real-profile fallback is remembered per route: the route keeps its fresh browser and the note
    waits until a result carries it (``_take_real_profile_note``)."""
    route_err = _route_backend(env, session, task_id, local, force_local_sidecar=local_sidecar,
                               real_profile=route_key not in _real_profile_fallback,
                               allow_signed_out=allow_signed_out)
    note = env.pop(_REAL_PROFILE_FALLBACK_SENTINEL, None)
    if note:
        _real_profile_fallback.setdefault(route_key, note)
    return route_err, local_sidecar or bool(env.pop(_LOCAL_FALLBACK_SENTINEL, None))


def _route_exec_current(env: dict, session: str, task_id: Optional[str], local: bool,
                        local_sidecar: bool, route_key: str,
                        allow_signed_out: bool = False) -> tuple[dict, Optional[str], bool, int]:
    """``_route_exec`` on a copy of ``env`` -> ``(routed env, error, sidecar, generation)``, re-routed (at
    most 3 tries) when /browser connect published meanwhile; ``_reload_if_republished`` covers dispatch."""
    for _attempt in range(3):
        routed = dict(env)
        generation = _live_generation()
        route_err, sidecar = _route_exec(routed, session, task_id, local, local_sidecar, route_key,
                                         allow_signed_out=allow_signed_out)
        if route_err or _live_generation() == generation:
            break
    return routed, route_err, sidecar, generation


def _reload_if_republished(env: dict, generation: int) -> None:
    """Stop this call's daemon if the profile published a new endpoint while it spawned on the old one."""
    if _live_generation() == generation:
        return
    daemon = daemon_identity(env)
    with _driven_daemons_lock:
        _driven_daemons.pop(daemon, None)
    _reload_daemons([daemon])


def _take_real_profile_note(route_key: str) -> dict:
    """The fallback note for the first result this route returns after falling back, then nothing."""
    if route_key not in _real_profile_fallback or route_key in _real_profile_note_delivered:
        return {}
    _real_profile_note_delivered.add(route_key)
    return {"real_profile_unavailable": _real_profile_fallback[route_key]}


#: The question, in the owner's words. The model asks it; it never answers it.
SIGNED_OUT_QUESTION = ("I'm not logged in -- I'm having an issue opening your signed-in browser. "
                       "Do you want me to still continue, signed out?")


def _real_profile_refusal(route_err: Any) -> str:
    """The result for a signed-in profile that could not load and no yes from the person: not a
    success, the fixable reason exactly as the fork reports it (code, owner, pane ride along), and
    the way on -- ask the person, then retry with ``allow_signed_out=true``."""
    from tools.fix_reasons import as_tool_error
    return as_tool_error(
        route_err, signed_in=False, signed_out_available=True, ask_person=SIGNED_OUT_QUESTION,
        hint=("Nothing ran. The person's signed-in browser could not be opened; the reason is in `error`. "
              "This is the person's call, not yours: tell them the reason and ask them, in these words or "
              f"close to them: \"{SIGNED_OUT_QUESTION}\" Only if THEY say yes, call browser_exec again with "
              "allow_signed_out=true -- that runs in a fresh browser signed in as nobody, for this task "
              "only. If they say no, or nobody is there to answer (a scheduled job, a turn nobody started "
              "live), do not pass it: stop and report the reason."))


def _signed_out_fields(route_key: str) -> dict:
    """On EVERY result of a route that is running signed out (not only the first, as upstream's
    note is): Moe must never report work done there as done "as you"."""
    if route_key not in _real_profile_fallback:
        return {}
    return {"signed_out": True,
            "signed_out_note": ("This ran in a fresh browser signed in as NOBODY -- the person agreed to continue "
                                "without their sign-ins. It did not act as the person: never say it did, and "
                                "nothing behind a login was reached.")}


def _one_line(err: Any, limit: int = 200) -> str:
    text = " ".join(str(err or "").split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _own_failure_can_use_chrome(where: str, browser_cfg: dict, bridge: Optional[dict], presence: dict) -> bool:
    """Moe's own browser failed to start: may this call run in the person's connected Chrome instead?

    Only when nobody chose the own browser explicitly, the lane is on, an extension is connected, and this
    is the person's own live turn that may be routed on Hermes's judgement (not a helper's, cron's or a
    channel's background work) -- the same conditions under which a known bot wall is routed there."""
    from tools import browser_chrome_extension as chrome_lane
    return (not where and bridge is not None and chrome_lane.lane_enabled(browser_cfg)
            and presence.get("live") is True and presence.get("auto") is not False)


def _own_failure_hint(where: str, browser_cfg: dict, bridge: Optional[dict], presence: dict) -> dict:
    """The ``hint`` field for an own-browser start failure that did not fall back, when there is one to give."""
    from tools import browser_chrome_extension as chrome_lane
    if not chrome_lane.lane_enabled(browser_cfg):
        return {}
    if bridge is not None and presence.get("live"):
        return {"hint": ("Moe's own browser could not start, but the person's Chrome is connected: run the same code "
                         "again with where=\"chrome\" -- it works in Moe's own tab group there, signed in as them.")}
    if bridge is not None:
        return {"hint": (f"Moe's own browser could not start. The person's Chrome is connected, but this is "
                         f"{presence.get('why') or 'a turn nobody started live'}, so it is not used on its own. "
                         "Report what is waiting.")}
    status = chrome_lane._quiet_status(browser_cfg) or {}
    if status.get("text"):
        return {"hint": "Moe's own browser could not start, and the person's Chrome is not connected either: "
                        + status["text"]}
    return {}


def _no_code_error(code: str) -> Optional[str]:
    if not code or not code.strip():
        return ("No code provided. Pass Python that uses the pre-imported helpers, e.g. "
                "new_tab(\"https://example.com\") then print(page_info()).")
    return None


def browser_exec(code: str, session: str = "", timeout_s: int = _DEFAULT_TIMEOUT_S,
                 task_id: Optional[str] = None, local: bool = False, where: str = "",
                 allow_signed_out: bool = False):
    """Run Python code through the browser-use CLI, and return its output.

    ``allow_signed_out``: the person said yes to continuing without their sign-ins after the
    signed-in profile failed to load (``_real_profile_refusal``); remembered for this route only.

    ``where`` picks the lane (tools.browser_chrome_extension): "own" = Hermes' own browser
    (default), "chrome" = Moe's tab group in the owner's real Chrome via the Memoe extension."""
    from agent.redact import redact_sensitive_text
    from tools.hosted_tool_policy import hosted_tool_refusal
    from tools.registry import tool_error, tool_result
    # A direct (non-dispatch) entry meets the same allowlist, before any setup.
    if refusal := hosted_tool_refusal("browser_exec") or _no_code_error(code):
        return tool_error(refusal)

    # The verdict is carried into the route, never re-derived: the predicate resolves DNS, so a second
    # evaluation could relax the floor and still pick the cloud for a rebinding host.
    verdict = _code_url_verdict(code)
    if verdict.blocked:
        return tool_error(verdict.blocked)
    # One endpoint per call: any private URL sends the whole call to the local sidecar. A call with no URL
    # literal stays on the route the previous call took.
    route_key = _backend_cache_key(task_id, session)
    local_sidecar = verdict.local_sidecar if _URL_RE.search(code) else _exec_route_is_sidecar.get(route_key, False)

    cmd = _find_cli()
    if not cmd:
        return tool_error("browser-harness is missing from Hermes's Python environment. "
                          "Run `hermes update` to re-sync it.")

    env = _base_subprocess_env()
    if session:
        if not _SESSION_RE.match(session):
            return tool_error(f"Invalid session name {session!r}: use 1-64 letters, digits, "
                              "dashes, or underscores (e.g. 'r7k2').")
        env["BU_NAME"] = session
    from tools import browser_chrome_extension as chrome_lane
    browser_cfg = _read_browser_cfg()
    where = str(where or "").strip().lower()
    if where not in ("", chrome_lane.LANE_OWN, chrome_lane.LANE_CHROME):
        return tool_error(f"Invalid where={where!r}: use \"own\" (Moe's own browser) or \"chrome\" (the owner's Chrome).")
    if where == chrome_lane.LANE_CHROME and local:
        return tool_error("where=\"chrome\" already is the owner's real browser; drop local=true.")
    bridge = (chrome_lane.read_bridge(browser_cfg=browser_cfg)
              if chrome_lane.lane_enabled(browser_cfg) or where == chrome_lane.LANE_CHROME else None)
    # Who started this turn, asked once per call (over the tool bridge under claude-code).
    presence = chrome_lane.turn_presence() if chrome_lane.lane_enabled(browser_cfg) else {"live": False, "why": ""}
    lane, lane_reason = chrome_lane.choose_lane(where, code, task_id=task_id, session=session,
                                                browser_cfg=browser_cfg, connected=bridge is not None,
                                                presence=presence)
    bot_desktop_browser = False
    generation = _live_generation()  # the Chrome lane routes nothing; the own lane replaces this
    if lane == chrome_lane.LANE_CHROME:
        # Fail closed: an explicit (or routed) Chrome call never quietly runs somewhere else.
        if not chrome_lane.lane_enabled(browser_cfg):
            # ``where`` is always in the schema (see BROWSER_EXEC_SCHEMA), so this is how a turn learns the
            # lane is off: in words Moe can repeat, with the way to turn it on.
            from tools.fix_reasons import host_app_name
            return tool_error("Moe in your Chrome is turned off, so nothing ran in the person's Chrome. "
                              f"They can turn it on in {host_app_name()} › Settings › Connections › Moe in your "
                              "Chrome. Use where=\"own\" to work in Moe's own browser meanwhile.",
                              lane_status={"state": "off"})
        if not presence.get("live") and chrome_lane.chrome_extension_config(browser_cfg).get("allow_unattended") is not True:
            return tool_error(f"This is {presence.get('why') or 'a turn nobody started live'}, not the person's own live "
                              "turn, so Moe does not open tabs in the person's Chrome. Nothing ran; use where=\"own\" "
                              "and report the block instead.")
        if bridge is None:
            return chrome_lane.not_connected_error(browser_cfg)  # fixable: code browser_extension_missing
        chrome_lane.chrome_lane_env(env, bridge, session)
    else:
        _park_check(code, task_id)
        unrouted_env = env
        env, route_err, local_sidecar, generation = _route_exec_current(
            env, session, task_id, bool(local), local_sidecar, route_key, allow_signed_out=bool(allow_signed_out))
        if route_err and _own_failure_can_use_chrome(where, browser_cfg, bridge, presence):
            # Moe's own browser could not start (on a fresh install it is still downloading, or the signed-in
            # copy would not load) while the person's own Chrome is connected and this is their turn: work
            # there instead of failing -- it is signed in as them, which is what the own browser was for.
            lane, lane_reason = chrome_lane.LANE_CHROME, "Moe's own browser could not start: " + _one_line(route_err)
            env = dict(unrouted_env)  # nothing the failed own-browser route set up reaches the Chrome lane
            chrome_lane.chrome_lane_env(env, bridge, session)
            route_err = None
        elif route_err:
            if env.pop(_REAL_PROFILE_REFUSED_SENTINEL, None):
                return _real_profile_refusal(route_err)  # the reason, and the question for the person
            from tools.fix_reasons import as_tool_error
            return as_tool_error(route_err, **_own_failure_hint(where, browser_cfg, bridge, presence))
    if lane == chrome_lane.LANE_OWN:
        if local_sidecar:
            env["BU_NAME"] = _sidecar_daemon_name(session)
        _exec_route_is_sidecar[route_key] = local_sidecar
        local_engine = env.pop(_BOT_DESKTOP_BROWSER_SENTINEL, None)
        bot_desktop_browser = bool(local_engine)
        _exec_local_engine.set(local_engine)  # only local browsers carry the sentinel
    chrome_lane.record_lane(task_id, session, lane)

    # SHARED browser (/browser connect CDP override): pin each named session to its own tab (see
    # _OWN_TAB_PREAMBLE). Private per-name browsers skip this — nothing to collide with. The Chrome
    # lane's daemon is always named, and named daemons open their own dedicated tab already.
    private_browser = env.pop(_PRIVATE_BROWSER_SENTINEL, None)  # always pop: never exported to the CLI
    if session and not private_browser and lane != chrome_lane.LANE_CHROME:
        code = _OWN_TAB_PREAMBLE + code
    if lane == chrome_lane.LANE_OWN:  # the CAPTCHA ladder's every-call probe reads the tab the harness is on
        code = _captcha_prepare(code, env, browser_cfg, task_id, session)
    # Every lane: a page that does not answer gets 30 s (not 5) and an honest error (ticket #16).
    code = exec_health.harness_patch_preamble() + code
    # Every backend: capture_screenshot() falls back to jpeg instead of hanging on a png a hidden tab never
    # renders; only on a cloud browser does it (and new_tab) bring the tab to the front (tools/browser_use_shot.py).
    from tools.browser_use_shot import ACTIVATE_NEVER, harness_command
    cmd = harness_command(cmd, activate=env.pop(_CLOUD_BROWSER_SENTINEL, None) or ACTIVATE_NEVER)

    workspace = _workspace_dir(task_id)
    if workspace:
        env["BH_AGENT_WORKSPACE"] = workspace

    # BU_AUTOSPAWN makes the CLI start a Browser Use cloud browser when no local
    # Chrome/CDP endpoint is reachable (their API key authenticates it)
    if "BU_AUTOSPAWN" not in env and is_legacy_browser_use_cloud_config(_read_browser_cfg()):
        env["BU_AUTOSPAWN"] = "1"

    timeout = _clamp_timeout(timeout_s)
    exec_health.exec_env(env, timeout_s=timeout, session=session, own_lane=lane == chrome_lane.LANE_OWN,
                         task_id=task_id)
    unresumed_before = exec_health.fidelity_unresumed()
    started = time.time()

    def dispatch() -> dict[str, Any]:
        if lane == chrome_lane.LANE_OWN:  # the vault supervisor serves Hermes' own browser, never the owner's Chrome
            _attach_vault_supervisor(env, task_id)
        with _driven_daemons_lock:
            daemon = daemon_identity(env)
            _driven_daemons[daemon] = hermes_home_key()
        # The first call starts the daemon and may run long (navigation, user code): own it as soon as
        # it publishes its pid, so a Hermes killed mid-call takes it along (the call's end owns it too).
        from agent.periodic_scheduler import schedule
        owning = schedule(lambda: _own_harness_daemon_until_owned(env), _OWN_DURING_CALL_S)
        try:
            return {"proc": _run_cli_killing_process_group(cmd, code, env, timeout)}
        except _StoppedByPerson as e:
            from tools.interrupt import NOT_STARTED_STOPPED
            return {"error_result": tool_error(
                "Stopped by the person while this browser script was running. It may already have acted on "
                "the page. Do not run it again unless the person asks." if e.started else NOT_STARTED_STOPPED)}
        except subprocess.TimeoutExpired:
            return {"error_result": tool_error(
                f"browser-use exec timed out after {timeout}s. The daemon may still be working; retry "
                f"with a larger timeout_s (max {_MAX_TIMEOUT_S}), or split the work into several calls that "
                "append to workspace files — anything already written to the workspace is preserved."
            )}
        except OSError as e:
            return {"error_result": tool_error(f"Failed to launch browser-use CLI: {e}")}
        finally:
            owning.cancel(wait=5)  # an in-flight check finishes before the post-call one runs
            if lane == chrome_lane.LANE_OWN:
                # Only a call that ran: the supervisor is this call's browser's. Never the Chrome lane's
                # tab: it carries BU_CDP_WS too, and its target id would replace the pin that keeps a
                # browser_vault fill in the tab Moe's own browser is driving.
                _record_driven_tab(env, task_id)

    if bot_desktop_browser:
        from tools.browser_session import run_fenced
        dispatched = run_fenced({"features": {"local": True}}, dispatch)
    else:
        dispatched = dispatch()
    _reload_if_republished(env, generation)
    _own_harness_daemon(env)
    if "proc" not in dispatched:
        if "error_result" in dispatched:
            return dispatched["error_result"]
        return tool_result(dispatched)
    proc = dispatched["proc"]

    # browser_vault fill registers injected values with this forced model-egress
    # boundary. Preserve raw stdout only for screenshot-path detection below.
    result = {
        "success": proc.returncode == 0,
        "exit_code": proc.returncode,
        "output": redact_sensitive_text(proc.stdout, force=True),
    }
    exec_health.annotate(result, task_id=task_id, started=started, unresumed_before=unresumed_before)
    restart_note = _lazy_call("tools.browser_tool_real_profile", "take_restart_note", None, "restart note lookup failed")
    if restart_note:
        result["note"] = restart_note
    if lane == chrome_lane.LANE_CHROME or chrome_lane.lane_enabled(browser_cfg):
        result["lane"] = lane
        if lane == chrome_lane.LANE_CHROME and not where:
            result["lane_reason"] = lane_reason
    if lane == chrome_lane.LANE_OWN:
        # Engine CAPTCHA ladder (tools/browser_captcha_ladder.py): try the engine's own rungs before reporting a wall.
        captcha = _captcha_ladder(result, proc.stdout, env, browser_cfg, task_id,
                                  presence if chrome_lane.lane_enabled(browser_cfg) else None, proc.stderr or "")
        blocked_by = None if captcha == "passed" else chrome_lane.detect_block(proc.stdout)
        if blocked_by:
            result["blocked_by"] = blocked_by
            # The ladder already put the page in front of the person: its hint (wait for them) stands.
            handed = bool((result.get("captcha") or {}).get("handed_over"))
            if chrome_lane.lane_enabled(browser_cfg) and captcha != "hard_stop" and not handed:
                wall = chrome_lane.wall_host(proc.stdout)  # the host that served the wall, signature-grade only
                if wall:
                    chrome_lane.remember_blocking_host(wall[1])
                if not presence.get("live"):
                    result["hint"] = (f"This site blocks Moe's own browser, and this is {presence.get('why') or 'a turn nobody started live'}, "
                                      "not the person's own live turn, so it was not retried in the person's Chrome. Report the block.")
                elif bridge is not None:
                    result["hint"] = ("This site blocks Moe's own browser. Run the same code again with where=\"chrome\" "
                                      "— it runs in Moe's own tab group in the owner's real Chrome.")
                else:
                    result["hint"] = "This site blocks Moe's own browser. " + chrome_lane.not_connected_message()
    ladder_said = (result.get("captcha") or {}).get("outcome") not in (None, "passed")
    if lane == chrome_lane.LANE_OWN and not ladder_said \
            and not (result.get("blocked_by") and bridge is not None and presence.get("live")):
        # A CAPTCHA the ladder could not pass is the ladder's (tools/browser_captcha_ladder.py): it already
        # said what to do. After one it DID pass, the page may still need the person (a passkey next).
        # Moe's own browser is out of sight: a passkey, a CAPTCHA or an identity check there can only be
        # done by the person, and only once they can see it (tools/browser_handoff_tool.py). A bot wall
        # with the Chrome lane available keeps the where="chrome" hint above instead.
        step = _person_step(proc.stdout, env)
        if step:
            _note_person_step(result, step, presence if chrome_lane.lane_enabled(browser_cfg) else None)
    if lane == chrome_lane.LANE_OWN:
        _sweep_old_tabs(env, task_id)
        # After a hand-back Moe's window is hidden, not closed (the page the person finished on lives in it):
        # whatever this call did, it goes back out of sight (tools/browser_tool_real_profile.keep_out_of_sight).
        _lazy_call("tools.browser_tool_real_profile", "keep_out_of_sight", False, "keeping Moe's window hidden failed")
    google_wall = _google_sign_in_wall(proc.stdout, result.get("needs_person")) if lane == chrome_lane.LANE_OWN else None
    if google_wall:
        # Google asks the person to prove it is them: hand THAT page over, then carry on (never "give up").
        from tools.browser_tool_real_profile import google_wall_note
        result["google_sign_in"] = google_wall_note(google_wall)
    if workspace:
        result["workspace"] = workspace
    if session:
        result["session"] = session
    result.update(_take_real_profile_note(route_key))
    result.update(_signed_out_fields(route_key))
    stderr = redact_sensitive_text((proc.stderr or "").strip(), force=True)
    if len(stderr) > _STDERR_CAP_CHARS:
        stderr = stderr[:_STDERR_CAP_CHARS] + "\n… (stderr truncated)"
    if stderr:
        result["stderr"] = stderr
    proxy_note = _proxy_failure_note(proc.stdout, proc.stderr)
    if proxy_note:
        result["network_note"] = proxy_note
    screenshot = _find_screenshot(proc.stdout, started)
    if screenshot:
        result["screenshot_path"] = screenshot
        native = _native_screenshot_result(result, screenshot)
        if native is not None:
            return native
    return tool_result(result)


_HEADER_BASE = (
    "Drive a real browser for JS pages, logins, forms and clicks (Browser Use CLI). `code` runs as full "
    "Python (stdlib available); print(...) any data you need back. Start `code` with a one-line "
    "comment describing the step for the user in plain language, max 60 chars "
    "(e.g. `# Searching Amazon for paper towels`) — the UI shows it as the step label.\n\n"
    "STATE: the browser session and workspace persist across calls; Python variables do NOT (fresh "
    "interpreter each call). The workspace dir is $BH_AGENT_WORKSPACE (also `workspace` in every result); "
    "functions defined in agent_helpers.py there are auto-imported into every call. For multi-item tasks "
    "('all N products / every entry'), append each batch to a JSON/CSV file in the workspace, then read it "
    "back and aggregate in code — dedupe/count/sort with Python, not in your head — and verify the "
    "collected count against what was asked before answering.\n\n"
    "Batch each sub-procedure (navigate, wait, extract, act) into one call, but for long extractions "
    "prefer several medium calls that append to workspace files over "
    "one giant call, so progress survives timeouts."
)

_HEADER_VISION = (
    " Screenshots are attached to your context automatically: when the exec output contains a "
    "capture_screenshot() path, the image arrives with this tool's result and you inspect it directly "
    "with your own vision — never send browser screenshots to a separate vision tool."
)

_TEXT_FIRST = (
    "page_info() for state, js() for reading/extracting DOM text, fill_input(selector, text) for inputs, and "
    "click_at_xy(x, y) for clicks (trusted input; take the centre from js(\"…getBoundingClientRect()\")) — use "
    "js(\"document.querySelector('…').click()\") only as a fallback for an element with no on-screen box."
)

# The non-native header states a transport fact (screenshots do not ride back inside THIS
# tool's results: routing is not ``native`` — e.g. an explicit ``auxiliary.vision`` pin — or
# the route rejects tool-result media), never a verdict on the model's own vision: models
# quote "your model cannot view images" against themselves and skip user images (#131568).
# model_tools.get_tool_definitions() appends the vision_analyze pointer after
# SCREENSHOTS_DETACHED when the session actually has that tool.
SCREENSHOTS_DETACHED = " Screenshots are not attached to this tool's results."

_HEADER_TEXT_ONLY = SCREENSHOTS_DETACHED + " Work text-first: " + _TEXT_FIRST

# Lightpanda: no graphical renderer, and one CDP connection holds one page — a second
# Target.createTarget fails with TargetAlreadyLoaded (drop the new_tab() sentence once
# lightpanda-io/browser#1962 lands).
_HEADER_LIGHTPANDA = (
    " The local engine is Lightpanda (no graphical renderer, one page per session): capture_screenshot() "
    "is unavailable, so work text-first: " + _TEXT_FIRST + " Navigate with new_tab(url) exactly once, then "
    "goto_url(url) for every later navigation — a second new_tab() fails with TargetAlreadyLoaded."
)

# Pinned quick-reference for the CLI's pre-imported helpers, replacing the live
# ``browser-use skill`` fetch (uncontrolled third-party text in every schema: version
# drift, supply-chain exposure, byte-unstable prompt). A/B benchmarked ~equal.
_HELPERS_DIGEST = (
    "\n\nHELPERS (pre-imported): new_tab(url) opens/navigates (use for the FIRST navigation), goto_url(url) "
    "navigates the current tab, wait_for_load() after navigation, page_info() summarizes the current page "
    "state, js(expr) evaluates a JS expression and returns its value (js('document.title'); wrap function "
    "bodies as js('(() => {...})()') — a bare '() => {...}' returns the function itself, uncalled), "
    "fill_input(selector, text) types into inputs, click_at_xy(x, y) clicks viewport coordinates, "
    "Prefer click_at_xy (trusted input: get the centre from getBoundingClientRect in js) over element.click() "
    "in js -- many sites (X, React apps) ignore synthetic clicks, so a js click that 'did nothing' was not a "
    "real click. "
    "capture_screenshot() saves and prints a screenshot path, cdp('Domain.method', **kwargs) is raw CDP — "
    "cdp('Accessibility.getFullAXTree')['nodes'] lists every element's role/name/backendDOMNodeId (filter "
    "in Python before printing; it is thousands of nodes), then cdp('DOM.getBoxModel', backendNodeId=n) "
    "gives click coordinates. ensure_real_tab() recovers from a stale/internal tab. Login walls: never guess "
    "credentials; see the vault note below if present, otherwise stop and ask the user. This browser is out of "
    "the person's sight: any check only the person can complete -- a passkey, security key, CAPTCHA the engine "
    "could not pass, or identity check, whether or not a result flags needs_person -- or the person asking to "
    "see the page, is browser_handoff -- never tell them to check their phone or another "
    "device unless the page itself says so."
)


def _description_header() -> str:
    """Header tailored to whether screenshots ride back natively in this tool's results."""
    if _lazy_call("tools.browser_lightpanda", "lightpanda_engine_status", (False, ""),
                  "lightpanda engine status unavailable")[0]:  # no screenshots, whatever the model sees
        return _HEADER_BASE + _HEADER_LIGHTPANDA
    if _lazy_call("tools.vision_tools", "_should_use_native_vision_fast_path", False, ""):
        return _HEADER_BASE + _HEADER_VISION
    return _HEADER_BASE + _HEADER_TEXT_ONLY


def _real_profile_description(cloud: bool) -> str:
    """What the model must know about sign-ins when real-profile browsing is on (ticket #18): where the
    default runs, and that "Continue with Google" is worth trying (only Google's own wall is handed over)."""
    from tools.browser_tool_real_profile import GOOGLE_SESSION_NOTE
    where = ("By default the code runs in the configured cloud browser, which is signed in as nobody; pass "
             "local=true to use Moe's own browser on this Mac, which carries the person's sign-ins."
             if cloud else
             "Moe's browser already carries the person's sign-ins, copied from their own browser and brought "
             "up to date as they sign in there -- every call runs there; there is no switch to turn it on.")
    return "\n\nSIGN-INS: " + where + " " + GOOGLE_SESSION_NOTE


def _dynamic_schema_overrides() -> dict:
    consented = _real_profile_consented()
    cloud = consented and _cloud_backend_configured()
    overrides: dict = {"description": _description_header()
                       + (_real_profile_description(cloud) if consented else "") + _HELPERS_DIGEST}
    # ``local`` exists ONLY when the user consented to real-profile browsing AND a cloud browser is the
    # default -- without one it chose nothing (every call already ran in the signed-in copy) and read as
    # if the default were a cloud browser (ticket #18). The caller memoizes on config.yaml mtime, so
    # toggling consent or the provider applies next session, not mid-chat.
    if consented:
        # Exists only where a signed-in profile exists to fail. Never a default: see _route_backend.
        props = dict(BROWSER_EXEC_SCHEMA["parameters"]["properties"])
        props["allow_signed_out"] = {
            "type": "boolean", "default": False,
            "description": ("Only after a result said signed_out_available AND the person answered yes to its "
                            "ask_person question: continue this task in a fresh browser signed in as nobody. "
                            "Never set it on your own judgment, and never on a first call."),
        }
        overrides["parameters"] = {**BROWSER_EXEC_SCHEMA["parameters"], "properties": props}
    if cloud:
        props = dict((overrides.get("parameters") or BROWSER_EXEC_SCHEMA["parameters"])["properties"])
        props["local"] = {
            "type": "boolean", "default": False,
            "description": ("Run in Moe's own browser on this Mac -- a copy of the person's own browser "
                            "profile, their sign-ins included -- instead of the configured cloud browser (signed "
                            "in as nobody). Use when the person asks to act as themselves: their accounts, "
                            "their sessions. Default false: the cloud browser."),
        }
        overrides["parameters"] = {**BROWSER_EXEC_SCHEMA["parameters"], "properties": props}
    return overrides


_WHERE_PARAM = {
    "type": "string", "enum": ["own", "chrome"],
    "description": ("Which browser runs the code. Omit it and Hermes picks: Moe's own browser, except sites known to "
                    "block it -- or when Moe's own browser cannot start -- which go to the owner's Chrome when Moe's "
                    "extension is connected there. \"own\" = Moe's own browser (background work). \"chrome\" = a tab "
                    "in Moe's own tab group in the owner's real Chrome (or another Chromium browser they added it "
                    "to), via the Memoe extension, signed in as them -- use it when a result says blocked_by, when "
                    "the work needs the owner's own sign-ins, or when the owner asks you to work in their Chrome. It "
                    "never touches the owner's other tabs. If the extension is not connected or is turned off, the "
                    "result says why. Keep the same where for every call of one task."),
}

BROWSER_EXEC_SCHEMA = {
    "name": "browser_exec",
    # Static fallback description, used only when the managed CLI is unavailable
    "description": (_HEADER_BASE + _HELPERS_DIGEST
                    + "\n\n(The browser-use CLI is not installed yet. Install it with `hermes tools` (Browser Automation → Browser Use).)"),
    "parameters": {
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "Python using the pre-imported browser helpers."},
            "session": {"type": "string", "description": "Named isolated browser session — its own daemon and (on cloud backends) own browser, so concurrent tasks don't share tabs. Reuse the same name on every related call; omit for the shared default session."},
            "timeout_s": {"type": "integer", "default": _DEFAULT_TIMEOUT_S,
                          "description": f"Max seconds to wait for the code to finish (max {_MAX_TIMEOUT_S})."},
            # ALWAYS present, whatever browser.chrome_extension.enabled says. The schema is baked into a cached
            # agent (and into the claude-code child's MCP tool list) when the session starts, and nothing
            # rebuilds it when the person connects the extension mid-session; a parameter that appeared only
            # with the lane on was missing for the rest of that session. A byte-stable schema also never
            # costs a rebuild. With the lane off, where="chrome" answers in words how to turn it on.
            "where": _WHERE_PARAM,
        },
        "required": ["code"],
    },
}


# browser_exec is additionally gated at tool-definition time — sessions whose toolsets
# lack ``terminal`` never see it (model_tools._compute_tool_definitions). check_fn only
# answers "is browser-harness importable"; surface policy lives with the session.
from tools.registry import registry


# The LOCAL browser this context's browser_exec call ran on ("local" Chromium or "lightpanda", from its session),
# else None: a configured cloud provider did not serve a hybrid ::local sidecar, cloud-fallback or real-profile
# call, and browser.engine read afterwards may name another engine than the session's, so neither labels it.
_exec_local_engine: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("browser_exec_local_engine",
                                                                                   default=None)


def _handle_browser_exec(args: dict, **kw):
    """Registry handler; each call counts against the backend that served it (shared metrics, opt-in)."""
    from hermes_cli.observability.shared_metrics_loop import record_browser_call
    from tools.browser_session_cloud import browser_backend_name
    token = _exec_local_engine.set(None)
    try:
        return record_browser_call(lambda: browser_exec(
            code=args.get("code", ""), session=args.get("session", "") or "",
            timeout_s=args.get("timeout_s", _DEFAULT_TIMEOUT_S), task_id=kw.get("task_id"),
            local=bool(args.get("local", False)), where=str(args.get("where", "") or ""),
            allow_signed_out=args.get("allow_signed_out") is True,
        ), lambda: browser_backend_name(local_engine=_exec_local_engine.get()))
    finally:
        _exec_local_engine.reset(token)


registry.register(
    name="browser_exec",
    toolset="browser-use",
    schema=BROWSER_EXEC_SCHEMA,
    handler=_handle_browser_exec,
    check_fn=browser_exec_available,
    dynamic_schema_overrides=_dynamic_schema_overrides,
    emoji="🌐",
    compat_args=("local",),  # advertised only when a local browser is on offer
)
