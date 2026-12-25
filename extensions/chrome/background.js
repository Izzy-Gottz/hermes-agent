// Memoe — Moe in your Chrome. MV3 service worker.
//
// Moe drives the owner's REAL Chrome, but only inside a tab group of its own
// ("Moe"). The rule the whole extension enforces, in one place:
//
//     A tab is Moe's if and only if it sits in a group this extension created.
//
// Moe opens its tabs in that group, in the window the person already has open, behind
// the tab they are on. Nothing here ever focuses a window or switches the person's tab.
// The person can drag any tab INTO the group to share it with Moe ("look at this"), and
// drag a tab OUT to take it back — the debugger lets go the moment it leaves. Every command naming a tab outside the group is
// refused here, before chrome.debugger is ever called.
//
// Input is chrome.debugger (CDP Input.dispatchMouseEvent / dispatchKeyEvent),
// so clicks and keys arrive with isTrusted=true — content-script events are
// isTrusted=false, which is exactly what PerimeterX-class scripts check.
// The price is Chrome's "Memoe started debugging this browser" bar while a tab
// is attached; its Cancel button detaches everything (the owner's off switch).
//
// Transport: native messaging to the host `app.memoe.chrome_bridge`. Only an
// extension whose id is in the host manifest's allowed_origins can start it,
// and no web page can reach either end — there is no open port on this side.

const HOST = "app.memoe.chrome_bridge";
const GROUP_TITLE = "Moe";
const GROUP_COLOR = "purple";
const PROTOCOL = 1;

// The lane's one URL policy, the same as the relay's url_allowed(): http(s) and about:blank.
// Checked on every tab Moe opens, on every navigation it sends, and on the tab's current URL
// before and after every command — so a Moe tab that is somehow elsewhere is never read.
function urlAllowed(url) {
  if (typeof url !== "string") return false;
  if (url === "about:blank" || url.startsWith("about:blank#") || url.startsWith("about:blank?")) return true;
  let u;
  try { u = new URL(url); } catch { return false; }
  return (u.protocol === "http:" || u.protocol === "https:") && !!u.hostname;
}

function refuseUrl(url) {
  const err = new Error(`${String(url).slice(0, 80)} is refused in the owner's Chrome: Moe's tabs open only http, https and about:blank`);
  err.code = "url_refused";
  return err;
}

let port = null;
let retryMs = 1000;
const attached = new Set(); // tabIds this extension has chrome.debugger attached to

// ---- ownership -------------------------------------------------------------

async function ownedGroupIds() {
  const { moeGroups = [] } = await chrome.storage.session.get("moeGroups");
  return new Set(moeGroups);
}

async function rememberGroup(groupId) {
  const groups = await ownedGroupIds();
  groups.add(groupId);
  await chrome.storage.session.set({ moeGroups: [...groups] });
}

async function forgetGroup(groupId) {
  const groups = await ownedGroupIds();
  if (groups.delete(groupId)) await chrome.storage.session.set({ moeGroups: [...groups] });
}

async function isOwned(tabId) {
  if (typeof tabId !== "number") return false;
  let tab;
  try { tab = await chrome.tabs.get(tabId); } catch { return false; }
  if (tab.groupId === chrome.tabGroups.TAB_GROUP_ID_NONE) return false;
  return (await ownedGroupIds()).has(tab.groupId);
}

async function requireOwned(tabId) {
  if (!(await isOwned(tabId))) {
    const err = new Error(`tab ${tabId} is not in Moe's tab group; Moe never touches the person's own tabs`);
    err.code = "not_owned";
    throw err;
  }
}

async function moeGroup() {
  // The group Moe already has, wherever the person has put it: they may have dragged it into
  // another window, and new tabs follow it there.
  for (const gid of await ownedGroupIds()) {
    try { return await chrome.tabGroups.get(gid); } catch { await forgetGroup(gid); }
  }
  return null;
}

async function currentUrl(tabId) {
  const t = (await chrome.debugger.getTargets()).find((x) => x.tabId === tabId);
  return t ? t.url : null;
}

async function committedUrl(tabId) {
  // What the tab's main frame actually shows. getTargets() can still name the URL that was asked
  // for while the frame shows chrome-error://chromewebdata/ (security re-review, 2026-09-23); an
  // error page carries the failed URL in unreachableUrl.
  try {
    const { frameTree } = await chrome.debugger.sendCommand({ tabId }, "Page.getFrameTree", {});
    const f = (frameTree && frameTree.frame) || {};
    return f.unreachableUrl ? `chrome-error://${f.unreachableUrl}` : f.url;
  } catch {
    return null;
  }
}

async function requireAllowedUrl(tabId) {
  // Somewhere Moe may not be — refuse the command, and leave the tab where it is: a tab the
  // person dragged into the group from chrome:// (or anywhere else) is theirs to keep, not Moe's
  // to discard by navigating it away. Moe can still send it to an allowed URL (Page.navigate).
  const listed = await currentUrl(tabId);
  if (!urlAllowed(listed)) throw refuseUrl(listed);
  const shown = await committedUrl(tabId);
  if (!urlAllowed(shown)) throw refuseUrl(shown);
}

async function ownedTargets() {
  const targets = await chrome.debugger.getTargets();
  const out = [];
  for (const t of targets) {
    if (t.type !== "page" || typeof t.tabId !== "number") continue;
    if (!(await isOwned(t.tabId))) continue;
    if (!urlAllowed(t.url)) continue;
    out.push({ targetId: t.id, tabId: t.tabId, url: t.url || "", title: t.title || "", attached: attached.has(t.tabId) });
  }
  return out;
}

async function targetIdFor(tabId) {
  for (let i = 0; i < 20; i++) {
    const t = (await chrome.debugger.getTargets()).find((x) => x.tabId === tabId);
    if (t) return t.id;
    await new Promise((r) => setTimeout(r, 50));
  }
  throw new Error(`no debugger target for tab ${tabId}`);
}

// ---- operations the host may ask for ----------------------------------------

async function personsWindow() {
  // The browser window the person used last in this profile: never a popup or an app window, never
  // Incognito. Null when the profile has no such window open.
  const usable = (w) => w && w.type === "normal" && !w.incognito;
  try {
    const w = await chrome.windows.getLastFocused({ windowTypes: ["normal"] });
    if (usable(w)) return w;
  } catch { /* none focused yet */ }
  return (await chrome.windows.getAll({ windowTypes: ["normal"] })).find(usable) || null;
}

async function createTab({ url = "about:blank" }) {
  // Owner's decision (2026-12-25, replacing 2026-09-23's window of Moe's own): Moe's group sits in
  // the window the person already has open. The tab is never made active, so the page they are on
  // stays in front; attach() keeps a background tab working.
  if (!urlAllowed(url)) throw refuseUrl(url);
  const group = await moeGroup();
  const win = group ? { id: group.windowId } : await personsWindow();
  let tab;
  if (win) {
    tab = await chrome.tabs.create({ windowId: win.id, url: "about:blank", active: false });
  } else {
    // Chrome is running with no window in this profile: there is nothing to open a tab in.
    const w = await chrome.windows.create({ url: "about:blank", focused: false, width: 1280, height: 900 });
    tab = w.tabs[0];
  }
  if (group) {
    await chrome.tabs.group({ tabIds: [tab.id], groupId: group.id });
  } else {
    const gid = await chrome.tabs.group({ tabIds: [tab.id], createProperties: { windowId: tab.windowId } });
    await rememberGroup(gid);
    await chrome.tabGroups.update(gid, { title: GROUP_TITLE, color: GROUP_COLOR });
  }
  // A freshly created tab can sit "loading" with no committed document (Runtime.evaluate then
  // never answers) until something navigates it; a debugger navigation commits it.
  await attach({ tabId: tab.id });
  await chrome.debugger.sendCommand({ tabId: tab.id }, "Page.navigate", { url });
  await settled(tab.id);
  return { tabId: tab.id, targetId: await targetIdFor(tab.id) };
}

async function settled(tabId) {
  // A background tab's initial about:blank can sit with no committed document, and
  // Runtime.evaluate then waits forever for a context. Wait for "complete" first.
  for (let i = 0; i < 100; i++) {
    const t = await chrome.tabs.get(tabId);
    if (i === 0 || t.status === "complete") log("tab", tabId, "status", t.status, "discarded", t.discarded, "frozen", t.frozen);
    if (t.status === "complete") return;
    await new Promise((r) => setTimeout(r, 50));
  }
}

async function attach({ tabId }) {
  await requireOwned(tabId);
  if (!attached.has(tabId)) {
    await chrome.debugger.attach({ tabId }, "1.3");
    attached.add(tabId);
    // Moe's tab is behind the one the person is looking at, and Chrome does not draw a hidden tab:
    // measured on Chrome for Testing (2026-12-25), clicks and scrolling never answer and keys are
    // dropped. This makes the page act as if it were in front, also with the window minimised, and
    // it ends when the debugger lets go. It focuses nothing.
    await chrome.debugger.sendCommand({ tabId }, "Emulation.setFocusEmulationEnabled", { enabled: true });
  }
  return {};
}

async function detach({ tabId }) {
  if (attached.delete(tabId)) {
    try { await chrome.debugger.detach({ tabId }); } catch { /* already gone */ }
  }
  return {};
}

async function cdp({ tabId, method, params }) {
  await requireOwned(tabId);
  if (method === "Page.navigate" && !urlAllowed((params || {}).url)) throw refuseUrl((params || {}).url);
  if (!attached.has(tabId)) await attach({ tabId });
  // Navigating away from a forbidden page reads nothing from it, so only navigation skips the
  // before-check (its URL was checked above); every other command needs an allowed page.
  if (method !== "Page.navigate") await requireAllowedUrl(tabId);
  const result = (await chrome.debugger.sendCommand({ tabId }, method, params || {})) || {};
  // A result read from a tab that ended up somewhere Moe may not be is never handed back.
  if (method !== "Page.navigate") await requireAllowedUrl(tabId);
  return result;
}

async function closeTab({ tabId }) {
  await requireOwned(tabId);
  await detach({ tabId });
  await chrome.tabs.remove(tabId);
  return {};
}

// A random id for THIS profile's copy of the extension, kept in its own chrome.storage.local (no new
// permission). Every profile starts its own native host; the host finds which profile it serves by
// looking for this id in the profile's extension storage, so the app can name the profiles that are
// connected. Never sent anywhere but the local host.
async function profileId() {
  try {
    const { moeProfileId } = await chrome.storage.local.get("moeProfileId");
    if (typeof moeProfileId === "string" && moeProfileId) return moeProfileId;
    const id = crypto.randomUUID();
    await chrome.storage.local.set({ moeProfileId: id });
    return id;
  } catch (_) {
    return null;
  }
}

async function hello() {
  return {
    protocol: PROTOCOL,
    profileId: await profileId(),
    extensionId: chrome.runtime.id,
    version: chrome.runtime.getManifest().version,
    userAgent: navigator.userAgent,
    // "Allow access to file URLs" is a per-extension switch in chrome://extensions that a
    // manifest cannot set. Measured: TRUE for an unpacked load (--load-extension, Chrome for
    // Testing 153); a Web Store install starts with it off. Reported so the app can tell the
    // person to switch it off — the URL policy above refuses file: either way.
    fileAccess: await new Promise((r) => chrome.extension.isAllowedFileSchemeAccess(r)),
  };
}

// No "activate": nothing the host can send focuses a window or a tab.
const OPS = { hello, targets: ownedTargets, create: createTab, attach, detach, cdp, close: closeTab };

// ---- native messaging --------------------------------------------------------

function log(...parts) {
  post({ event: "log", text: parts.join(" ") });
}

function post(msg) {
  try { port && port.postMessage(msg); } catch { /* port died; onDisconnect reconnects */ }
}

// ---- what the person sees when Memoe can't be reached ------------------------------
// Chrome hands a failed connectNative only to onDisconnect, as chrome.runtime.lastError, and shows
// the person nothing — so for weeks "not connected" was silent on both ends. The toolbar button
// says it instead: a red "!" and a title naming what is wrong and where to fix it. It clears the
// moment the host speaks, and clicking the button tries again at once.
const DEFAULT_TITLE = "Moe works in the Moe tab group";
const ROW = "Memoe › Settings › Connections › Moe in your Chrome";

function unreachableText(message) {
  const m = String(message || "");
  if (/native messaging host not found/i.test(m)) {
    return `Moe can't reach Memoe: Memoe isn't set up for Chrome on this Mac. Install or open Memoe and go to ${ROW}. Click here to try again.`;
  }
  if (/forbidden/i.test(m)) {
    return "Moe can't reach Memoe: Memoe on this Mac doesn't recognise this copy of the extension yet. Quit and reopen Memoe, then click here to try again.";
  }
  if (/exited|communicating/i.test(m)) {
    return `Moe can't reach Memoe: its link for Chrome stopped. Make sure Memoe is open (${ROW}), then click here to try again.`;
  }
  return `Moe can't reach Memoe on this Mac${m ? ` (${m})` : ""}. Open ${ROW}, then click here to try again.`;
}

function quietly(p) {
  try { if (p && typeof p.catch === "function") p.catch(() => {}); } catch { /* best effort */ }
}

function showUnreachable(message) {
  const title = unreachableText(message);
  try {
    quietly(chrome.action.setBadgeBackgroundColor({ color: "#C62828" }));
    quietly(chrome.action.setBadgeText({ text: "!" }));
    quietly(chrome.action.setTitle({ title }));
  } catch { /* no toolbar button: nothing to show it on */ }
  quietly(chrome.storage.session.set({ lastHostError: { message: String(message || ""), at: Date.now() } }));
}

function showReachable() {
  try {
    quietly(chrome.action.setBadgeText({ text: "" }));
    quietly(chrome.action.setTitle({ title: DEFAULT_TITLE }));
  } catch { /* as above */ }
  quietly(chrome.storage.session.remove ? chrome.storage.session.remove("lastHostError") : null);
}

let reached = false;

async function onHostMessage(msg) {
  if (!reached) {
    reached = true;
    retryMs = 1000; // only an answer proves the host is there; a connectNative that returns does not
    showReachable();
  }
  const { id, op } = msg || {};
  // Never the arguments: they carry what is typed and the pages opened.
  log("op", id, op, (msg.args && msg.args.method) || "");
  const fn = OPS[op];
  if (!fn) return post({ id, error: { code: "unknown_op", message: `unknown op ${op}` } });
  try {
    const result = await fn(msg.args || {});
    log("done", id, op);
    post({ id, result });
  } catch (e) {
    log("fail", id, op, String(e && e.message || e));
    post({ id, error: { code: e.code || "failed", message: String(e && e.message || e) } });
  }
}

let retryTimer = null;

function retryLater() {
  if (retryTimer) return;
  retryTimer = setTimeout(() => { retryTimer = null; connect(); }, retryMs);
  retryMs = Math.min(retryMs * 2, 60000);
}

function connect() {
  if (port) return;
  if (retryTimer) { clearTimeout(retryTimer); retryTimer = null; }
  try {
    port = chrome.runtime.connectNative(HOST);
  } catch (e) {
    port = null;
    showUnreachable(e && e.message);
    retryLater();
    return;
  }
  port.onMessage.addListener(onHostMessage);
  port.onDisconnect.addListener(() => {
    // Read lastError here or Chrome logs "Unchecked runtime.lastError" and the reason is lost.
    const err = chrome.runtime.lastError;
    port = null;
    reached = false;
    for (const tabId of [...attached]) detach({ tabId });
    showUnreachable(err && err.message);
    retryLater();
  });
}

chrome.debugger.onEvent.addListener((source, method, params) => {
  if (typeof source.tabId === "number" && attached.has(source.tabId)) {
    post({ event: "cdp", tabId: source.tabId, method, params });
  }
});

chrome.debugger.onDetach.addListener((source, reason) => {
  // reason "canceled_by_user" = the person pressed Cancel on the debugging bar.
  if (attached.delete(source.tabId)) post({ event: "detached", tabId: source.tabId, reason });
});

chrome.tabs.onUpdated.addListener(async (tabId, changeInfo) => {
  if (!("groupId" in changeInfo) || !attached.has(tabId)) return;
  if (!(await isOwned(tabId))) {
    // Dragged out of the Moe group: it is the person's again, immediately.
    await detach({ tabId });
    post({ event: "released", tabId, reason: "left_group" });
  }
});

chrome.tabs.onRemoved.addListener((tabId) => {
  if (attached.delete(tabId)) post({ event: "released", tabId, reason: "closed" });
});

chrome.tabGroups.onRemoved.addListener((group) => { forgetGroup(group.id); });
chrome.runtime.onStartup.addListener(connect);
chrome.runtime.onInstalled.addListener(connect);
chrome.action.onClicked.addListener(connect);
connect();
