from __future__ import annotations

import json
import re
import shutil
import subprocess

import pytest

pytest.importorskip("open_webui_openrouter_pipe.plugins.pipe_dashboard")

from open_webui_openrouter_pipe.plugins.pipe_dashboard.commands.dashboard_cmd import (
    _build_dashboard_shell,
)
from open_webui_openrouter_pipe.streaming.fusion_embed import (
    FusionDeliberationState,
    build_fusion_embed_html,
)

_BROWSER = r"""
const ORIGIN = 'https://owui.example.com';
let now = 0, timerIds = 0;
const timers = new Map();
globalThis.setTimeout = (fn, ms) => { timers.set(++timerIds, {fn, at: now + (ms || 0)}); return timerIds; };
globalThis.setInterval = (fn, ms) => { timers.set(++timerIds, {fn, at: now + ms, every: ms}); return timerIds; };
globalThis.clearTimeout = globalThis.clearInterval = (id) => { timers.delete(id); };
const settle = async () => { for (let i = 0; i < 20; i++) await Promise.resolve(); };
const pass = async (ms) => {
  const end = now + ms;
  for (;;) {
    const due = [...timers.entries()].filter(([, t]) => t.at <= end).sort((a, b) => a[1].at - b[1].at)[0];
    if (!due) break;
    const [id, t] = due;
    now = t.at;
    if (t.every) t.at += t.every; else timers.delete(id);
    t.fn();
    await settle();
  }
  now = end;
};
const anything = () => new Proxy(function () {}, {
  get: (t, k) => k === Symbol.toPrimitive ? () => '' : k === Symbol.iterator ? undefined : k in t ? t[k] : (t[k] = anything()),
  set: (t, k, v) => { t[k] = v; return true; },
  apply: () => anything(),
  construct: () => anything(),
});
const elements = new Map();
const kept = new Map();
const page = {classList: {contains: () => false}};
globalThis.window = globalThis;
globalThis.origin = ORIGIN;
globalThis.parent = {document: {documentElement: page}, location: {origin: ORIGIN}, postMessage() {}};
globalThis.document = new Proxy({
  getElementById: (id) => { if (!elements.has(id)) elements.set(id, anything()); return elements.get(id); },
  documentElement: {classList: {toggle() {}, contains: () => false}},
  body: {scrollHeight: 1, offsetHeight: 1},
}, {get: (t, k) => k in t ? t[k] : (t[k] = anything())});
globalThis.localStorage = {getItem: (k) => kept.has(k) ? kept.get(k) : null, setItem: (k, v) => kept.set(k, v)};
globalThis.MutationObserver = class { observe() {} };
globalThis.requestAnimationFrame = () => 0;
globalThis.addEventListener = () => {};
const seen = {opened: 0, sentTokens: [], requests: [], connects: 0};
let socket = null, signedIn = true;
globalThis.fetch = async (url, init) => {
  seen.requests.push({url, headers: init.headers, body: JSON.parse(init.body)});
  return {ok: true, json: async () => ({choices: [{message: {content: '{"ok": true}'}}]})};
};
globalThis.io = (target, options) => {
  seen.opened += 1;
  if (options.auth) (typeof options.auth === 'function' ? options.auth((a) => seen.sentTokens.push(a)) : seen.sentTokens.push(options.auth));
  const on = {};
  socket = {
    connected: false, id: undefined,
    on: (name, fn) => { on[name] = fn; },
    emit: (name, data, ack) => {
      if (name === 'user-join' && data && data.auth) seen.sentTokens.push(data.auth);
      if (name === 'user-join' && ack) ack(signedIn ? {id: 'admin-1', name: 'Admin'} : null);
    },
    connect: () => { seen.connects += 1; },
    disconnect: () => { if (socket.connected) socket.close('io client disconnect'); },
    open: (id) => { socket.connected = true; socket.id = id; on.connect(); },
    close: (reason) => { socket.connected = false; socket.id = undefined; on.disconnect(reason); },
    receive: (name, data) => on[name](data),
  };
  return socket;
};
"""


def _watch(html: str, marker: str, steps: str) -> dict:
    node = shutil.which("node")
    assert node, "Node.js runs the panel's own script in this test"
    script = next(part.split("</script>")[0] for part in html.split("<script>")[1:] if marker in part)
    program = _BROWSER + script + "\n;(async () => {\n" + steps + "\nconsole.log(JSON.stringify(seen));\n})();"
    done = subprocess.run([node, "-"], input=program, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_the_dashboard_connects_and_signs_up_without_a_token_in_browser_storage():
    seen = _watch(
        _build_dashboard_shell("dash-1", "pipe-1"),
        "connectDashboard",
        "socket && socket.open('sid-1'); await settle();",
    )
    assert seen["opened"] == 1, "the panel never opened its connection"
    assert seen["sentTokens"] == []
    [request] = seen["requests"]
    assert json.loads(request["body"]["messages"][0]["content"]) == {
        "pipe_dashboard_panel": {"op": "sub", "sid": "sid-1"}
    }
    assert "Authorization" not in request["headers"]


def test_the_dashboard_comes_back_after_open_webui_drops_an_expired_login():
    seen = _watch(
        _build_dashboard_shell("dash-1", "pipe-1"),
        "connectDashboard",
        """
        socket && socket.open('sid-1'); await settle();
        socket && socket.close('io server disconnect');
        await pass(10000);
        if (seen.connects) { socket.open('sid-2'); await settle(); }
        """,
    )
    assert seen["connects"] == 1, "the panel stayed disconnected"
    assert [json.loads(r["body"]["messages"][0]["content"])["pipe_dashboard_panel"]["sid"] for r in seen["requests"]] == [
        "sid-1", "sid-2",
    ]


def test_the_dashboard_stops_trying_when_the_browser_is_signed_out():
    seen = _watch(
        _build_dashboard_shell("dash-1", "pipe-1"),
        "connectDashboard",
        """
        signedIn = false;
        for (let i = 0; i < 40 && socket; i++) { if (!socket.connected && (i === 0 || seen.connects > i - 1)) socket.open('sid-' + i); await pass(5000); }
        seen.notice = String(elements.get('dash-1-notice') && elements.get('dash-1-notice').textContent);
        """,
    )
    assert 1 <= seen["connects"] <= 20
    assert "sign" in seen["notice"].lower()
    assert seen["requests"] == []


def test_the_fusion_panel_streams_without_a_token_and_comes_back_after_a_dropped_login():
    seen = _watch(
        build_fusion_embed_html(FusionDeliberationState(), final=False),
        "fusionLiveSocket",
        """
        socket && socket.open('sid-1'); await settle();
        socket && socket.close('io server disconnect');
        await pass(10000);
        """,
    )
    assert seen["opened"] == 1, "the panel never opened its connection"
    assert seen["sentTokens"] == []
    assert seen["connects"] == 1, "the panel stayed disconnected"


@pytest.mark.parametrize("panel", ["dashboard", "fusion"])
def test_a_panel_declares_the_colour_scheme_its_own_colours_are_made_for(panel):
    from open_webui_openrouter_pipe.plugins.pipe_dashboard.commands.dashboard_cmd import _PD_CSS
    from open_webui_openrouter_pipe.streaming.fusion_embed import _FUSION_TEMPLATE_HTML

    css = _PD_CSS if panel == "dashboard" else _FUSION_TEMPLATE_HTML
    schemes = {
        selector: re.findall(r"color-scheme:\s*([\w ]+);", rules)
        for selector, rules in re.findall(r"^(:root(?:\.dark)?)\s*\{([^}]*)\}", css, re.MULTILINE)
    }
    assert schemes == {":root": ["light"], ":root.dark": ["dark"]}
