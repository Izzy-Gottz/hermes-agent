"""Capture side of the cua-driver backend: window discovery, capture-target selection and capture()/list_windows()/
list_apps()/focus_app() (mixed into ``CuaDriverBackend``). Logger name stays ``tools.computer_use.cua_backend`` so
log-based tests and operators see one backend logger."""

from __future__ import annotations

import base64
import logging
import os
import re
import subprocess
import sys
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Callable, Dict, Generator, List, Optional, Tuple

from tools.computer_use.backend import ActionResult, CaptureResult, UIElement
from tools.computer_use.cua_backend_input import _BTF_UNSUPPORTED_MSG
from tools.computer_use.cua_backend_parse import (
    _apps_from_windows, _degraded_reason_from, _image_dimensions_from_bytes, _image_from_tool_result, _ingest_windows,
    _is_placeholder_id,
    _is_real_app_window, _parse_elements_from_structured, _parse_elements_from_tree, _parse_xprop_net_active_window,
    _positive_int, _split_tree_text, _windows_from_tool_result, _z_index_uninformative,
)

logger = logging.getLogger("tools.computer_use.cua_backend")

# Whole-screen intents: app="screen"/... -> composited `get_desktop_state` (pixels only); app="desktop" -> the OS
# shell window via list_windows, WITH interactable elements (icons, taskbar).
_FULL_SCREEN_SENTINELS = {"screen", "fullscreen", "full screen", "all"}
_DESKTOP_SHELL_SENTINELS = {"desktop"}
# Shell window identifiers (substring of app_name + title, case-insensitive). Windows: Progman/WorkerW =
# desktop, Shell_TrayWnd = taskbar; macOS: Finder/Dock. The backdrop subset is preferred over the taskbar.
_DESKTOP_WINDOW_NAMES = ("progman", "workerw", "program manager", "shell_traywnd", "taskbar", "finder", "desktop", "dock")
_DESKTOP_BACKDROP_NAMES = ("progman", "workerw", "program manager", "finder", "desktop")
_NO_DESKTOP_WINDOW_MSG = ("<no desktop/shell window found for app={app!r}; cua-driver captures one window at a time "
                          "and exposes no whole-virtual-desktop or per-monitor capture. Call list_apps / "
                          "capture(app='<AppName>') to target a specific window instead. On Windows the taskbar is "
                          "'Shell_TrayWnd' and the desktop is 'Progman'.>")
_NO_DESKTOP_IMAGE_MSG = ("<get_desktop_state returned no image; the driver may predate the desktop capture lane — "
                         "try capture(app='<AppName>') for a specific window>")
_FULL_SCREEN_NOTE = ("full-screen capture has no interactable elements; to act on what you see, call "
                     "capture(app='<AppName>') for that app's clickable element list, or capture(app='desktop') for "
                     "the desktop shell (wallpaper icons / taskbar) with elements")

def _linux_x11_active_window_id() -> Optional[int]:
    """Best-effort read of ``_NET_ACTIVE_WINDOW`` via xprop. Never raises."""
    if sys.platform != "linux" or not os.environ.get("DISPLAY"):
        return None
    try:
        proc = subprocess.run(["xprop", "-root", "_NET_ACTIVE_WINDOW"], capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=2, check=False, stdin=subprocess.DEVNULL)
    except Exception:
        return None
    return _parse_xprop_net_active_window(proc.stdout or "") if proc.returncode == 0 else None

# The screen-control helper's own windows. When the standalone CuaDriver daemon runs it owns an
# on-screen, untitled, full-screen window on every Space — measured on macOS 27:
#   {"app_name":"Cua Driver","bounds":{"height":956,"width":1470,"x":0,"y":0},"is_on_screen":true,
#    "layer":0,"pid":69038,"title":"","window_id":405,...}
# and over the MCP transport with a session it is list_windows' index 0. get_window_state on it is
# refused, so every unqualified capture failed (7 times in 6 sessions, 2026-09-17 to 09-23).
_DRIVER_APP_NAMES = frozenset({"cuadriver"})  # normalised: whitespace, "_" and "-" removed
_DRIVER_BUNDLE_IDS = frozenset({"com.trycua.driver"})
_DRIVER_SELF_REFUSAL = "refuses operations that target its own authorization process"
_DRIVER_OWN_WINDOW_MSG = ("that window belongs to the screen-control helper itself ({app}, pid {pid}, window "
                          "{window_id}); capture another app — capture() with no target picks the frontmost other "
                          "window, or pass app='<AppName>'")
_ONLY_DRIVER_WINDOWS_MSG = ("<the only on-screen window belongs to the screen-control helper itself ({app}, pid {pid}); "
                            "there is no other app window on this Space to capture. Open or name the app to "
                            "capture with capture(app='<AppName>'), or capture(app='screen') for the whole screen.>")


def _driver_pids() -> frozenset:
    """PIDs of running cua-driver processes (the daemon whose windows are its own). Best-effort:
    list_apps cannot answer this — measured, it reports Cua Driver ``running: false, pid: 0``
    while the daemon runs — so this asks the process table. Empty on any failure."""
    try:
        import psutil
    except ImportError:
        return frozenset()
    pids = set()
    try:
        for proc in psutil.process_iter(["name", "exe"]):
            try:
                name = (proc.info.get("name") or "").lower()
                exe = proc.info.get("exe") or ""
            except Exception:
                continue
            if name == "cua-driver" or "/CuaDriver.app/" in exe:
                pids.add(proc.pid)
    except Exception as exc:
        logger.debug("cua-driver pid lookup failed: %s", exc)
    return frozenset(pids)


def _is_driver_window(w: Dict[str, Any], driver_pids: frozenset = frozenset()) -> bool:
    """True for a window the screen-control helper owns: its pid, app name or bundle id."""
    # Names normalised as upstream #94527 does ("Cua_Driver", "cua-driver", "Cua Driver" alike).
    return (w.get("pid") in driver_pids
            or re.sub(r"[\s_-]+", "", str(w.get("app_name") or "").strip().lower()) in _DRIVER_APP_NAMES
            or str(w.get("bundle_id") or "").strip().lower() in _DRIVER_BUNDLE_IDS)


# A window smaller than this in either dimension is a strip (toolbar, tab bar, title-bar
# accessory), not something a person means by "the screen". Measured 2026-09-23: Chrome window 3408,
# untitled, 1470x41, and cmux window 205, untitled, 1470x32, each sat above the app's real window.
_MIN_REAL_WINDOW_SIDE = 120.0


def _darwin_window_rank(w: Dict[str, Any]) -> int:
    """0 = titled, full-sized, layer-0 app window; then untitled full-sized; then titled strips;
    then untitled strips and non-zero layers. Missing size or layer counts as the good case, so a
    driver that omits them keeps the plain frontmost order."""
    b = w.get("bounds") or {}
    tiny = bool(b) and min(b.get("width", 0.0), b.get("height", 0.0)) < _MIN_REAL_WINDOW_SIDE
    titled = bool(str(w.get("title") or "").strip())
    if w.get("layer", 0) != 0:
        return 4
    return {(True, False): 0, (False, False): 1, (True, True): 2, (False, True): 3}[(titled, tiny)]


def _is_driver_self_refusal(exc: BaseException) -> bool:
    return _DRIVER_SELF_REFUSAL in str(exc)


def _capture_candidates(windows: List[Dict[str, Any]], *, app_requested: bool, exact_target: bool = False,
                        driver_pids: frozenset = frozenset()) -> List[Dict[str, Any]]:
    """Capture targets best-first from z-sorted (frontmost-first) list_windows output. Unqualified
    default captures (no app filter, no exact target) never pick the screen-control helper's own
    windows, on any platform; on macOS they prefer the frontmost app's titled, full-sized, layer-0 windows over
    its strips (``_darwin_window_rank``, within that app only); on Linux they also skip desktop/shell helper windows — targetable but
    capture as empty — and when every remaining candidate shares one ``z_index`` (the common X11 case)
    ``_NET_ACTIVE_WINDOW`` beats list order. Exact-target captures never pay for the ``xprop`` probe.
    Empty only when a default capture finds nothing but the helper's windows.

    Callers pass windows already sorted by ``z_index`` descending (higher = frontmost). When ordering is
    informative, keep that frontmost contract. See #58026.
    """
    pool = [w for w in windows if not w["off_screen"]]
    # Exact and app-filtered captures are the caller's choice and stay untouched (the fork's contract;
    # upstream #94527 skips the helper on app-filtered captures too).
    if exact_target or app_requested:
        return pool or windows[:1]
    pool = [w for w in (pool or windows[:1]) if not _is_driver_window(w, driver_pids)]
    if sys.platform == "darwin" and pool:
        # Rank WITHIN the frontmost app only: its toolbar strip must not beat its own real window,
        # but a titled window of an app further back must never beat the app the person is in
        # (an untitled Spotify window, a small Finder "Copy" dialog). Rank, never drop; stable.
        front_pid = pool[0].get("pid")
        front = sorted((w for w in pool if w.get("pid") == front_pid), key=_darwin_window_rank)
        pool = front + [w for w in pool if w.get("pid") != front_pid]
    if sys.platform == "linux":
        pool = [w for w in pool if _is_real_app_window(w)] or pool
        if pool and _z_index_uninformative(pool):
            active_id = _linux_x11_active_window_id()
            if active_id is not None and (hit := [w for w in pool if w.get("window_id") == active_id]):
                return hit + [w for w in pool if w is not hit[0]]
    return pool


def _select_capture_target(windows: List[Dict[str, Any]], *, app_requested: bool,
                           exact_target: bool = False, driver_pids: frozenset = frozenset()) -> Dict[str, Any]:
    """The best capture target (``_capture_candidates``' first); a helper-only screen yields the
    frontmost window, which ``capture`` then reports as the helper's own."""
    candidates = _capture_candidates(windows, app_requested=app_requested, exact_target=exact_target,
                                     driver_pids=driver_pids)
    if candidates:
        return candidates[0]
    pool = [w for w in windows if not w["off_screen"]]
    return pool[0] if pool else windows[0]

def _sorted_windows(out: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalised list_windows rows, ``z_index`` DESCENDING (frontmost first = default capture/focus target)."""
    return sorted(_ingest_windows(_windows_from_tool_result(out)), key=lambda w: w["z_index"], reverse=True)

def _tree_and_title(out: dict[str, Any]) -> tuple[str, str]:
    """``(tree_markdown, window_title)`` from a get_window_state result."""
    tree = _split_tree_text(data if isinstance((data := out.get("data")), str) else "")[1]
    title = (out.get("structuredContent") or {}).get("window_title")
    if not isinstance(title, str) or not title:
        title = match.group(1) if (match := re.search(r'AXWindow\s+"([^"]+)"', tree)) else ""
    return tree, title

def _gws_is_empty(out: dict[str, Any]) -> bool:
    """True when a get_window_state result carries neither a screenshot nor a parseable tree. Modern
    drivers put the payload in structuredContent with no markdown tree — that is NOT empty."""
    sc_ = out.get("structuredContent") or {}
    return not (out.get("images") or sc_.get("elements") or sc_.get("screenshot_png_b64")
                or _parse_elements_from_tree(_tree_and_title(out)[0]))

def _png_metrics(png_b64: str, width: int, height: int) -> tuple[int, int, int]:
    """``(png_bytes_len, width, height)``; the sniffed size wins when the bytes carry a readable PNG/JPEG header."""
    try:
        raw = base64.b64decode(png_b64, validate=False)
    except Exception:
        return len(png_b64) * 3 // 4, width, height
    detected_width, detected_height = _image_dimensions_from_bytes(raw)
    return len(raw), *((detected_width, detected_height) if detected_width and detected_height else (width, height))

def _is_desktop_window(w: dict[str, Any], names: tuple[str, ...] = _DESKTOP_WINDOW_NAMES) -> bool:
    return any(name in f"{w.get('app_name', '')} {w.get('title', '')}".lower() for name in names)


def _off_space_fix(app: str, window: Dict[str, Any]) -> Dict[str, Any]:
    """``window_other_space``: the window exists, on another desktop. Not a grant (owner/pane null);
    ``retry`` because the same call works once that desktop is the current one."""
    from tools.fix_reasons import WINDOW_OTHER_SPACE, fix_fields
    name = str(window.get("app_name") or app or "That app")
    from tools.fix_reasons_macos import THEN
    return {"error": (f"{name}'s window is on another desktop (Space), so I can't click in it from here. "
                      f"I can bring it here, which switches your screen to that desktop, or you can switch "
                      f"to it yourself, {THEN}."),
            **fix_fields(WINDOW_OTHER_SPACE, subject=name, retry=True, window_id=window.get("window_id"),
                         pid=window.get("pid"), space_ids=list(window.get("space_ids") or []))}


class _CaptureMixin:
    """capture()/list_windows()/list_apps()/focus_app() and their window-discovery helpers."""

    if TYPE_CHECKING:
        _session: Any
        _session_id: str
        _active_pid: Optional[int]
        _active_window_id: Optional[int]

        def _clear_active_target(self) -> None: ...
        def _set_active_target(self, target: dict[str, Any]) -> None: ...
        def bring_to_front(self, *, pid: int, window_id: Optional[int] = None) -> ActionResult: ...

    @contextmanager
    def _disarming(self) -> Generator[None, None, None]:
        """Forget the sticky target when the wrapped capture-stage step raises."""
        try:
            yield
        except Exception:
            self._clear_active_target()
            raise

    def _failed_capture(self, mode: str, message: str = "", fix: Optional[Dict[str, Any]] = None) -> CaptureResult:
        """Return an empty capture after disarming any prior target context."""
        self._clear_active_target()
        return CaptureResult(mode=mode, width=0, height=0, window_title=message, fix=fix)

    def _call_capture_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Call a capture-stage tool and disarm state on transport or logical failure."""
        with self._disarming():
            out = self._session.call_tool(name, args)
            if out.get("isError") is True:
                message = out.get("data")
                raise RuntimeError(f"cua-driver {name} failed"
                                   + (f": {message}" if isinstance(message, str) and message else ""))
        return out

    def _cli_refetch(self, name: str, args: dict[str, Any], timeout: float, what: str,
                     warning: str, *warning_args: Any) -> Optional[dict[str, Any]]:
        """MCP came back empty/imageless without raising: log *warning*, then a one-shot call over the CLI
        transport (different daemon socket). None on failure."""
        logger.warning(warning, *warning_args)
        try:
            cli_out = self._session._call_tool_via_cli(name, args, timeout)
        except Exception as cli_exc:
            logger.error("cua-driver CLI re-fetch for %s failed: %s", what, cli_exc)
            return None
        if cli_out.get("isError") is not True:
            return cli_out
        if name == "list_windows":
            logger.error("cua-driver CLI re-fetch for list_windows returned an error")
        self._clear_active_target()
        return None

    def _fetch_or_refetch(self, name: str, args: dict[str, Any], timeout: float, what: str,
                          empty: Callable[[dict[str, Any]], bool], warning: str, *warning_args: Any) -> dict[str, Any]:
        """``_call_capture_tool`` whose result, when *empty*, is replaced by a non-empty CLI re-fetch (the
        MCP result stands when the CLI fails too)."""
        out = self._call_capture_tool(name, args)
        cli_out = self._cli_refetch(name, args, timeout, what, warning, *warning_args) if empty(out) else None
        return cli_out if cli_out is not None and not empty(cli_out) else out

    def _load_windows(self) -> List[Dict[str, Any]]:
        """Visible windows frontmost-first, re-fetching over the CLI transport when MCP returns nothing.

        This is the *picker*: ``on_screen_only: True`` narrows to the active Space because you cannot
        click across a Space. ``list_windows`` (the model's discovery tool) deliberately does not use it."""
        return _sorted_windows(self._fetch_or_refetch(
            "list_windows", {"on_screen_only": True, "session": self._session_id}, 20.0, "list_windows",
            lambda out: not _sorted_windows(out),
            "cua-driver list_windows returned no windows over MCP; re-fetching via CLI transport"))

    def _load_windows_all_spaces(self) -> List[Dict[str, Any]]:
        """Every layer-0 window WindowServer knows, including other Spaces.

        ``_load_windows`` passes ``on_screen_only: True``, which cua-driver
        documents as "drop windows not on the current Space". That is the right
        default for *picking a target* — you cannot click what is not on the
        active desktop — but it makes an app sitting one Space away
        indistinguishable from an app that is not running, and the caller then
        gets told to check its localized name.

        This is the diagnostic counterpart: it never chooses a target, it only
        answers "does this window exist somewhere else?". Failures return an
        empty list so a diagnostic can never mask the original error.
        """
        return self._load_windows_all_spaces_checked()[0]

    def _load_windows_all_spaces_checked(self) -> Tuple[List[Dict[str, Any]], bool]:
        """As above, plus whether the fetch itself failed.

        An empty desktop and a dropped MCP session both look like ``[]``, and
        only the second is worth a fallback: retrying an honest empty costs a
        spurious warning and a 20 s CLI round-trip.
        """
        try:
            out = self._call_capture_tool("list_windows", {"on_screen_only": False, "session": self._session_id})
        except Exception as exc:
            logger.debug("cua-driver all-Spaces list_windows failed: %s", exc)
            return [], True
        return _ingest_windows(_windows_from_tool_result(out)), False

    def list_windows(self) -> List[Dict[str, Any]]:
        """Every window, including the ones on other macOS Spaces.

        Deliberately *not* ``_load_windows()``. That helper narrows to the
        active Space because it exists to choose a click target, and you cannot
        click across a Space. But ``list_windows`` is the model's discovery
        tool — the one it reaches for when a capture came back empty — and
        hiding the very windows that explain the emptiness is what turned a
        one-step recovery into a two-minute grope on 2026-09-03.

        cua-driver's own contract for this tool is "Includes off-screen windows
        (minimized, on another Space, hidden-launched)". We now match it, and
        mark each record so the caller can tell reachable from merely existing.
        Current-Space windows sort first so the frontmost stays at index 0.
        """
        windows, fetch_failed = self._load_windows_all_spaces_checked()
        if fetch_failed:
            # Only a real transport failure earns the fallback. Falling back on
            # a legitimately empty desktop costs a second MCP call, a spurious
            # "returned no windows over MCP" warning, and a 20 s CLI re-fetch.
            return self._load_windows()
        if not windows:
            return []

        # Measured on macOS 26.5 with 5 Spaces: 137 layer-0 windows, of which
        # 3 were on_current_space=True, 16 False, and 118 None — and every one
        # of those 118 was is_on_screen=False. They are hidden backing windows
        # (apps launched-but-never-shown, closed document shells). Handing the
        # model all 137 would bury the one window it is looking for under two
        # orders of magnitude of noise, which is a different way to lose the
        # same information. Keep what is locatable: anything on screen, plus
        # anything the driver can place on a named Space.
        def _locatable(w: Dict[str, Any]) -> bool:
            return not w["off_screen"] or w.get("on_current_space") is not None

        locatable = [w for w in windows if _locatable(w)]
        if not locatable:
            return []

        # Three tiers, because "on this Space" and "can receive a click" are
        # not the same claim. A minimized window is on the current Space and
        # still refuses input (`minimized_or_hidden_window`), so ranking it
        # beside a live window would teach the model the wrong reachability
        # test — which is the same class of mistake this whole change fixes.
        def _rank(w: Dict[str, Any]) -> int:
            if w.get("on_current_space") is False:
                return 2          # elsewhere: readable, not clickable
            if w["off_screen"]:
                return 1          # here but minimized/hidden: not clickable
            return 0              # live on this Space: clickable now

        locatable.sort(key=lambda w: (_rank(w), -w["z_index"]))
        return locatable

    def _no_match_reason(self, app: str) -> str:
        return self._no_match(app)[0]

    def _no_match(self, app: str) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Explain why ``app=`` matched nothing, distinguishing the causes.

        There are two very different reasons a filter comes back empty, and
        conflating them cost a real user an hour on 2026-09-03: the app is not
        running / is named something else, or the app IS running with its
        window one Space away. The old text only ever described the first,
        pointing at localized names, so the agent kept re-spelling "Calendar"
        while the window sat on the next desktop.

        Off-Space is reported first because it is both the more common macOS
        case and the one with a specific fix the caller can act on.
        """
        try:
            elsewhere = self._match_windows_for_app(self._load_windows_all_spaces(), app)
        except Exception as exc:  # a diagnostic must never mask the failure
            logger.debug("cua-driver off-Space diagnosis failed: %s", exc)
            elsewhere = []

        off_space = [w for w in elsewhere if w.get("on_current_space") is False]
        if off_space:
            w = off_space[0]
            spaces = ", ".join(str(x) for x in w.get("space_ids") or []) or "unknown"
            return ((
                f"<app={app!r} IS running, on another macOS Space "
                f"(window_id={w['window_id']}, pid={w['pid']}, "
                f"space_ids=[{spaces}]). This is NOT a naming problem; do not "
                f"retry with a different spelling. You can still READ it where "
                f"it is — cua-driver keeps observation available off-Space — "
                f"with capture(window_id={w['window_id']}, pid={w['pid']}, "
                f"mode='vision'); use 'vision' because an off-Space window "
                f"often cannot resolve its accessibility surface and 'som' "
                f"then returns a picture with an EMPTY element list. What you "
                f"CANNOT do is send it input: background input to a window "
                f"outside the process's current AXWindows is refused. To click "
                f"it, focus_app(app={app!r}, raise_window=true) first — that "
                f"switches the user's desktop to another Space mid-work, so "
                f"read in place unless you actually need to click. "
                f"{len(off_space)} window(s) of this app are off-Space.>"
            ), _off_space_fix(app, w))

        if elsewhere:
            return ((
                f"<app={app!r} is running but none of its {len(elsewhere)} "
                f"window(s) are on-screen (minimized or hidden). Input to a "
                f"minimized window is refused (minimized_or_hidden_window). "
                f"Un-minimize with focus_app(app={app!r}, raise_window=true), "
                f"or target one directly by window_id to read it.>"
            ), None)

        return ((
            f"<no window matched app={app!r} on any Space. Either it is not "
            f"running, or it is named something else here, or window discovery "
            f"itself came back empty this call. Call list_apps to see available "
            f"app names or bundle IDs (macOS reports localized names, e.g. "
            f"'計算機' instead of 'Calculator'; some Linux/Qt apps only resolve "
            f"via list_apps metadata). If the app should be running, launch it "
            f"first.>"
        ), None)

    def _match_windows_for_app(self, windows: list[dict[str, Any]], app: str) -> list[dict[str, Any]]:
        """Resolve ``app=``: exact window names, then exact list_apps aliases (Linux ``list_windows`` can
        omit the app name that ``list_apps`` keeps), then substrings — querying ``Code`` must not silently
        select ``Visual Studio Code`` because it is frontmost."""
        app_lower = app.strip().lower()
        _name = lambda w: str(w.get("app_name", "")).lower()
        direct_exact = [w for w in windows if app_lower and app_lower == _name(w).strip()]
        if not app_lower or direct_exact:
            return direct_exact
        try:
            running_apps = self.list_apps()
        except Exception as exc:
            # A title can still be the only usable identity on X11 when app enumeration is unavailable,
            # so keep the title fallback below.
            logger.debug("computer_use list_apps fallback failed for %r: %s", app, exc)
            running_apps = []
        exact_pids, partial_pids = set(), set()
        for raw_app in running_apps:
            pid = _positive_int(raw_app.get("pid")) if isinstance(raw_app, dict) else None
            if pid is not None and raw_app.get("running") is not False:
                aliases = {value.strip().lower() for key in ("bundle_id", "bundleId", "name", "app_name", "display_name")
                           if isinstance((value := raw_app.get(key)), str) and value.strip()}
                if app_lower in aliases:
                    exact_pids.add(pid)
                elif any(app_lower in alias for alias in aliases):
                    partial_pids.add(pid)
        # Some X11 backends expose a title but no app name. Restrict the final fallback to nameless rows so
        # a localized app name is not overridden merely because its title happens to be in the caller's language.
        tiers = ([w for w in windows if w.get("pid") in exact_pids],
                 [w for w in windows if app_lower in _name(w)],
                 [w for w in windows if w.get("pid") in partial_pids],
                 [w for w in windows if not _name(w).strip() and app_lower in str(w.get("title", "")).lower()])
        return next((matched for matched in tiers if matched), [])

    def _resolve_capture_windows(self, mode: str, app: Optional[str], pid: Optional[int],
                                 window_id: Optional[int]) -> list[dict[str, Any]] | CaptureResult:
        """Candidate windows for capture(), or a failed CaptureResult."""
        if pid is not None or window_id is not None:
            # An exact pid/window pair is both the stable capture_after target and the escape hatch when
            # discovery is unavailable on X11.
            if pid is None or window_id is None:
                return self._failed_capture(mode, "<capture targeting requires both pid and window_id>")
            if (target_pid := _positive_int(pid)) is None or (target_window_id := _positive_int(window_id)) is None:
                return self._failed_capture(mode, "<capture targeting requires positive integer pid and window_id>")
            return [{"app_name": app or "", "pid": target_pid, "window_id": target_window_id, "off_screen": False,
                     "title": "", "z_index": 0}]
        with self._disarming():
            windows = self._load_windows()
        if not windows:
            # Diagnose instead of a bare 0x0: the dominant real-world cause on Linux is a locked desktop session.
            from tools.computer_use import cua_backend as _cb
            return self._failed_capture(mode, _cb._empty_discovery_reason())
        if not app:
            return windows
        if app.strip().lower() in _DESKTOP_SHELL_SENTINELS:
            # Desktop-shell request: the OS shell window WITH its interactable elements (desktop icons), so
            # "click the taskbar" works. Prefer the backdrop (Progman/WorkerW/Finder) over the taskbar so the
            # capture shows the full desktop rather than the task strip.
            desktop = sorted((w for w in windows if _is_desktop_window(w)),
                             key=lambda w: not _is_desktop_window(w, _DESKTOP_BACKDROP_NAMES))
            return desktop or self._failed_capture(mode, _NO_DESKTOP_WINDOW_MSG.format(app=app))
        # When the filter matches nothing, say so instead of silently capturing the frontmost window — on
        # macOS list_windows returns the localized app name (e.g. "計算機"), so `app="Calculator"` legitimately misses.
        return self._match_windows_for_app(windows, app) or self._failed_capture(mode, *self._no_match(app))

    def _gws_args(self) -> dict[str, Any]:
        """``get_window_state`` args.

        ``max_elements`` bounds the DRIVER's accessibility walk, not just its response: tool.py caps the
        surfaced element window at ``_DEFAULT_MAX_ELEMENTS`` (100) and spills the rest to a cache file, so
        walking a 1,444-node Electron tree — or Finder's, whose AX surface is pathologically slow — buys
        latency and nothing else. The bounded tree is a prefix of the unbounded one, so the elements the
        model sees are unchanged. ``computer_use.ax_max_elements`` tunes it; 0 omits the override
        (Cua >= 0.35 defaults to 250 nodes, not an unlimited walk).
        """
        args: dict[str, Any] = {"pid": self._active_pid, "window_id": self._active_window_id,
                                "session": self._session_id}
        from tools.computer_use import cua_backend as _cb  # lazy: cua_backend imports this module at import time
        if capped := _cb._cua_configured_ax_max_elements():
            args["max_elements"] = capped
        # Cua >= 0.35 defaults to compact Markdown without tokens or frames.
        if self._session.supports_input_value("get_window_state", "tree_format", "elements"):
            args["tree_format"] = "elements"
        return args

    def _capture_vision(self) -> Tuple[Optional[str], Optional[str], List[UIElement], str, Optional[str]]:
        """Pixels only, ``elements`` always empty: ``(png_b64, mime, [], window_title, degraded_reason)``. Drivers advertising the
        cheaper standalone ``screenshot`` tool use it; current drivers folded PNG capture into ``get_window_state``
        (tree DISCARDED here). Before discovery ran we still try ``screenshot`` first and fall back, so the path
        self-heals on any driver version."""
        png_b64, image_mime_type, window_title, degraded_reason = None, None, "", None
        args = self._gws_args()
        args.pop("tree_format", None)
        if self._session._has_tool("screenshot") or not self._session.capabilities_discovered:
            png_b64, image_mime_type = _image_from_tool_result(self._call_capture_tool("screenshot", {
                "window_id": self._active_window_id, "format": "jpeg", "quality": 85, "session": self._session_id}))
        if not png_b64:
            # "Unknown tool: screenshot" or an empty image part -> get_window_state. The title is cheap
            # and useful; `elements` stays empty by contract. Keep the compact default on both transports.
            gws_out = self._call_capture_tool("get_window_state", args)
            (png_b64, image_mime_type), (_, window_title) = _image_from_tool_result(gws_out), _tree_and_title(gws_out)
            degraded_reason = _degraded_reason_from(gws_out)
        if not png_b64:
            cli_out = self._cli_refetch(
                "get_window_state", args, 30.0, "vision screenshot",
                "cua-driver vision capture returned no image over MCP (window_id=%s); re-fetching via CLI transport",
                self._active_window_id) or {}
            if cli_out.get("images"):
                png_b64, image_mime_type = cli_out["images"][0], "image/png"
        return png_b64, image_mime_type, [], window_title, degraded_reason

    def _capture_window_state(self) -> Tuple[Optional[str], Optional[str], List[UIElement], str, Optional[str]]:
        """AX tree + screenshot. Returns ``(png_b64, mime, elements, window_title, degraded_reason)``."""
        # A flaky bridge can return a degenerate result (no screenshot AND no parseable tree) WITHOUT raising
        # — a silent 0x0 to the model. Distinct from the EAGAIN path handled in call_tool: here MCP "succeeded".
        gws_out = self._fetch_or_refetch(
            "get_window_state", self._gws_args(), 30.0, "get_window_state", _gws_is_empty,
            "cua-driver get_window_state returned an empty result over MCP (pid=%s window_id=%s); re-fetching via CLI "
            "transport", self._active_pid, self._active_window_id)
        tree, window_title = _tree_and_title(gws_out)
        # Prefer the canonical structuredContent.elements (real frames); the markdown regex fallback yields
        # (0,0,0,0) bounds.
        # Surface 2 of NousResearch/hermes-agent#47072: prefer the canonical structuredContent.elements
        # array (trycua/cua#1961). Falls back to markdown regex parsing for cua-driver builds that didn't
        # carry the structured shape — those bounds come back (0,0,0,0); the structured path preserves real
        # frames.
        sc_elements = (gws_out.get("structuredContent") or {}).get("elements")
        elements = (_parse_elements_from_structured(sc_elements) if isinstance(sc_elements, list) and sc_elements
                    else _parse_elements_from_tree(tree) if tree else [])
        # Elements-only responses omit the Markdown that previously supplied the title.
        window_title = window_title or next((e.label for e in elements if e.role == "AXWindow"), "")
        # Tokens are tied to this snapshot: overwrite the whole map (and clear it when the new capture carries none).
        self._snapshot_tokens = {e.index: e.element_token for e in elements if e.element_token}
        # The driver accepts EITHER element_token OR element_index paired
        # with the snapshot_id it came from. Keeping only the tokens meant
        # that when a build stopped publishing per-element tokens there was
        # no second route, and every element click was refused with "bare
        # element_index is not accepted". Keep both.
        snap = (gws_out.get("structuredContent") or {}).get("snapshot_id")
        self._snapshot_id = snap if isinstance(snap, str) and snap else None
        return *_image_from_tool_result(gws_out), elements, window_title, _degraded_reason_from(gws_out)

    def capture(self, mode: str = "som", app: Optional[str] = None, pid: Optional[int] = None,
                window_id: Optional[int] = None) -> CaptureResult:
        """Capture the frontmost on-screen window or an exact known target: `list_windows` +
        `get_window_state` (ax/som) or `screenshot` (vision). Only the structured
        ``structuredContent.windows`` shape is supported."""
        # Schema-filler ids (models zero-fill optional properties) must not read as a targeting request.
        pid, window_id = [None if _is_placeholder_id(v) else v for v in (pid, window_id)]
        exact_target = pid is not None or window_id is not None
        # Full-screen lane bypasses enumeration entirely (also keeps screenshots working when Windows UIA
        # enumeration hangs). app='desktop' deliberately does NOT take it: desktop icons stay clickable.
        if not exact_target and app and app.strip().lower() in _FULL_SCREEN_SENTINELS:
            return self._capture_full_screen(mode)
        windows = self._resolve_capture_windows(mode, app, pid, window_id)
        if isinstance(windows, CaptureResult):
            return windows
        default_capture = not exact_target and not app
        driver_pids = _driver_pids() if default_capture else frozenset()
        candidates = _capture_candidates(windows, app_requested=bool(app), exact_target=exact_target,
                                         driver_pids=driver_pids)
        if not candidates:  # a default capture that found only the helper's own windows
            helper = next((w for w in windows if not w["off_screen"]), windows[0])
            return self._failed_capture(mode, _ONLY_DRIVER_WINDOWS_MSG.format(
                app=helper.get("app_name") or "cua-driver", pid=helper.get("pid")))
        for attempt, target in enumerate(candidates):
            self._set_active_target(target)
            try:
                png_b64, image_mime_type, elements, window_title, degraded_reason = (
                    self._capture_vision() if mode == "vision" else self._capture_window_state())
            except RuntimeError as exc:
                if not _is_driver_self_refusal(exc):
                    raise
                # The driver refused a window of its own that the name/pid filter could not recognise.
                if default_capture and attempt + 1 < len(candidates):
                    logger.info("cua-driver refused its own window (pid=%s window_id=%s); trying the next window",
                                target.get("pid"), target.get("window_id"))
                    continue
                self._clear_active_target()
                raise RuntimeError(_DRIVER_OWN_WINDOW_MSG.format(
                    app=target.get("app_name") or "cua-driver", pid=target.get("pid"),
                    window_id=target.get("window_id"))) from exc
            break
        app_name = target["app_name"]
        # Record the resolved app so capture_after= follow-ups re-target the same app rather than falling back
        # to the frontmost window. Only after the capture succeeded, so a refused window is never recorded.
        if app or not self._last_app:
            self._last_app = app_name or app or ""
        png_bytes_len, width, height = _png_metrics(png_b64, 0, 0) if png_b64 else (0, 0, 0)
        # An empty element list has to say why: the driver's own degraded_reason travels with the capture.
        return CaptureResult(mode=mode, width=width, height=height, png_b64=png_b64, elements=elements, app=app_name,
                             window_title=window_title, png_bytes_len=png_bytes_len, image_mime_type=image_mime_type,
                             degraded_reason=degraded_reason,
                             ax_max_elements=0 if mode == "vision" else self._gws_args().get("max_elements", 0))

    def _capture_full_screen(self, mode: str) -> CaptureResult:
        """Composited PrtScn-style grab via `get_desktop_state` (the shell window would only show wallpaper + icons).
        Never enumerates, so it also works when Windows UIA hangs. Pixels only — `elements` is empty and `note` points
        the model at the interactive lanes. ``capture_scope`` is switched to desktop for the call and restored afterwards.

        Bonus resilience (2ndNatureAI, #60081): this lane works even when Windows UIA enumeration
        (`list_windows` / `list_apps`) hangs (trycua/cua#2110/#2113), because it never enumerates.
        """
        self._clear_active_target()
        previous_scope: Optional[str] = None
        try:
            sc = self._session.call_tool("get_config", {"session": self._session_id}, timeout=10.0).get("structuredContent")
            previous_scope = sc["capture_scope"] if isinstance(sc, dict) and isinstance(sc.get("capture_scope"), str) else None
        except Exception as e:
            logger.debug("cua-driver get_config before full-screen capture failed: %s", e)
        _set_scope = lambda value: self._session.call_tool(
            "set_config", {"key": "capture_scope", "value": value, "session": self._session_id}, timeout=10.0)
        try:
            if previous_scope != "desktop":
                _set_scope("desktop")
            out = self._call_capture_tool("get_desktop_state", {"session": self._session_id})
        finally:
            if previous_scope and previous_scope != "desktop":
                try:
                    _set_scope(previous_scope)
                except Exception as e:
                    logger.debug("cua-driver restore capture_scope failed: %s", e)
        png_b64, image_mime_type = _image_from_tool_result(out)
        if not png_b64:
            return self._failed_capture(mode, _NO_DESKTOP_IMAGE_MSG)
        sc = out.get("structuredContent") or {}
        png_bytes_len, width, height = _png_metrics(png_b64, int(sc.get("screenshot_width") or sc.get("screen_width") or 0),
                                                    int(sc.get("screenshot_height") or sc.get("screen_height") or 0))
        return CaptureResult(mode="vision", width=width, height=height, png_b64=png_b64, app="screen",
                             window_title="Full screen (composited)", png_bytes_len=png_bytes_len,
                             image_mime_type=image_mime_type, note=_FULL_SCREEN_NOTE)

    def list_apps(self) -> list[dict[str, Any]]:
        out = self._session.call_tool("list_apps", {"session": self._session_id})
        structured, data = out.get("structuredContent"), out.get("data")
        # structuredContent is canonical; empty lists fall through so a populated compatibility envelope
        # (older drivers, CLI fallback) can still recover, then apps derived from the windows payload.
        candidates = (lambda: structured.get("apps") if isinstance(structured, dict) else None,
                      lambda: data, lambda: data.get("apps") if isinstance(data, dict) else None,
                      lambda: out.get("apps"), lambda: _apps_from_windows(_windows_from_tool_result(out)))
        for candidate in candidates:
            if isinstance((apps := candidate()), list) and apps:
                return apps
        # Old text-only drivers retain a small, name/PID-only fallback.
        return [{"name": m.group(1).strip(), "pid": int(m.group(2))}
                for m in map(re.compile(r'(.+?)\s+\(pid\s+(\d+)\)').search, data.splitlines()) if m] if isinstance(data, str) else []

    def focus_app(self, app: str, raise_window: bool = False) -> ActionResult:
        """Pure window-selector (store pid/window_id so later input hits the right process) — background
        automation never needs to raise a window. ``raise_window=True`` is explicit, separately approved,
        and uses the standalone ``bring_to_front`` tool."""
        with self._disarming():
            matched = self._match_windows_for_app(self._load_windows(), app)
            if not matched and raise_window:
                # Raising is explicitly approved and is what switches Spaces, so an app one Space away
                # is a valid target here: the off-Space advice (capture's text, window_other_space)
                # says exactly this, and refusing it would send the model round in a loop.
                matched = [w for w in self._match_windows_for_app(self._load_windows_all_spaces(), app)
                           if w.get("on_current_space") is False and w.get("space_ids")]
        # No silent fallback to the frontmost window: that hides the real failure (often a localized macOS
        # app-name mismatch).
        if not matched:
            self._clear_active_target()
            # "No on-screen window" is also what an app one Space away gets (``_load_windows`` is
            # current-Space only); say which, with the code, instead of implying it is not running.
            reason, fix = self._no_match(app)
            if fix is not None:
                return ActionResult(ok=False, action="focus_app", code=fix["code"], fix=fix,
                                    message=f"No on-screen window found for app '{app}'. {reason}")
            return ActionResult(ok=False, action="focus_app", message=f"No on-screen window found for app '{app}'.")
        self._set_active_target(target := matched[0])
        self._last_app = target["app_name"] or app  # retained for back-compat diagnostics
        if not raise_window:
            return ActionResult(ok=True, action="focus_app", message=f"Targeted {target['app_name']} (pid "
                                f"{self._active_pid}, window {self._active_window_id}) without raising window.")
        if not self._session._has_tool("bring_to_front"):
            return ActionResult(ok=False, action="focus_app", code="bring_to_front_unsupported", message=_BTF_UNSUPPORTED_MSG)
        pid = self._active_pid
        if pid is None:
            return ActionResult(ok=False, action="focus_app", message=f"No active pid for app '{app}'.")
        focused = self.bring_to_front(pid=pid, window_id=self._active_window_id)
        if focused.ok:
            focused.action = "focus_app"
            focused.meta["target_selected"] = True
        return focused
