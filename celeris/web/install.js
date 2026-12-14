// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"use strict";
// The installer's window (install_page.py): asks the installer for what to show, sends the answers back, draws the map.
// Everything shown is set as text, never as HTML.

const $ = id => document.getElementById(id);
const SVG = { ok: "M4 10.5l4 4 8-9", warn: "M10 4.5v7M10 15v.2", fail: "M5.5 5.5l9 9M14.5 5.5l-9 9", run: "M10 3a7 7 0 1 1-7 7", wait: "" };

function el(tag, props, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) k in e ? e[k] = v : e.setAttribute(k, v);
  e.append(...kids.filter(k => k != null));
  return e;
}
function icon(name, size = 18) {
  const ns = "http://www.w3.org/2000/svg", s = document.createElementNS(ns, "svg"), p = document.createElementNS(ns, SVG[name] ? "path" : "circle");
  for (const [k, v] of Object.entries({ viewBox: "0 0 20 20", width: size, height: size, "aria-hidden": "true", fill: "none", stroke: "currentColor", "stroke-width": 2.2, "stroke-linecap": "round", "stroke-linejoin": "round" })) s.setAttribute(k, v);
  if (SVG[name]) p.setAttribute("d", SVG[name]); else for (const [k, v] of Object.entries({ cx: 10, cy: 10, r: 2.2, fill: "currentColor", stroke: "none" })) p.setAttribute(k, v);
  if (name === "run") s.classList.add("inst-spin");
  s.append(p);
  return s;
}
// a long folder name goes on in the next line after a separator, an option (--text) stays whole
function lines(s) {
  return s.split(/(--[a-z][a-z-]*)|(?<=[\\/])(?=[^\s\\/])/).filter(x => x).flatMap((x, i) => x.startsWith("--") ? [el("span", { className: "whole" }, x)] : i ? [el("wbr"), x] : [x]);
}
// a paragraph; web addresses in it become links
function text(t, cls = "") {
  const p = el("p", { className: "text " + cls });
  t.split(/(https:\/\/[^\s,;)]+[^\s,;).])/).forEach((s, i) => p.append(...(i % 2 ? [el("a", { href: s, target: "_blank", rel: "noopener noreferrer" }, s)] : lines(s))));
  return p;
}
async function send(name, body) {
  const r = await fetch(name, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  return r.ok ? r.json() : null;
}

// ------------------------------------------------------------------------------------------------ the screens
let shownKey = "", busy = false;

function answer(q, value) {
  if (busy) return;
  busy = true;
  document.querySelectorAll("#actions button").forEach(b => b.disabled = true);
  send("answer", { id: q.id, value }).catch(() => null).then(r => {
    busy = false;
    if (r || shownKey !== "ask" + q.id) return;
    document.querySelectorAll("#actions button").forEach(b => b.disabled = false);      // not taken: the question is still open
    if (!$("refused")) { const p = text("The answer did not reach the installer. Please try again.", "warn"); p.id = "refused"; p.setAttribute("role", "alert"); $("screen").append(p); }
  });
}
function found(rows) {
  return el("dl", { className: "found" }, ...rows.map(r => el("div", { className: r.label ? "" : "more" }, el("dt", {}, r.label),
    el("dd", {}, r.value.charAt(0).toUpperCase() + r.value.slice(1), r.mark ? el("span", { className: "mark " + r.state }, icon(r.state, 15), r.mark) : null))));
}
function question(v, q) {
  const out = [el("h1", {}, q.title)], act = [];
  if (q.text) out.push(text(q.text));
  for (const n of v.notes) out.push(text(n, q.kind === "folder" ? "warn" : ""));
  if (q.rows) out.push(found(v.rows));
  let value = () => "";
  if (q.terms) q.terms.forEach((t, i) => out.push(text(t, i ? "" : "first")));
  if (q.kind === "folder" || q.kind === "text") {
    const f = el("input", { type: "text", value: q.kind === "folder" ? q.folder : q.default, spellcheck: false, autocomplete: "off", maxLength: 4000 });
    f.setAttribute("aria-label", q.title);
    f.onkeydown = e => { if (e.key === "Enter" && !e.isComposing) { e.preventDefault(); answer(q, f.value); } };
    value = () => f.value;
    let pick = null;
    if (q.kind === "folder") {
      pick = el("button", { type: "button" }, "Browse");
      pick.onclick = async () => {
        pick.disabled = true;
        try { const r = await send("browse", { folder: f.value }); if (r && r.folder) f.value = r.folder; } catch (e) { /* the field still takes a typed folder */ }
        pick.disabled = false; f.focus();
      };
    }
    out.push(el("div", { className: "field" }, f, pick));
  }
  if (q.kind === "choice") {
    const set = el("fieldset", {}, el("legend", { className: "sr" }, q.title));
    for (const o of q.options) set.append(el("label", { className: "choice" }, el("input", { type: "radio", name: "choice", value: o.value, checked: o.value === q.default }), el("b", {}, o.label), el("span", {}, o.text)));
    value = () => (set.querySelector("input:checked") || {}).value || q.default;
    out.push(set);
  }
  const yes = { yesno: "y", accept: "", go: "" }[q.kind];
  act.push(el("button", { className: "go", type: "button", onclick: () => answer(q, yes === undefined ? value() : yes) }, q.ok));
  if (q.cancel) act.push(el("button", { className: "quiet", type: "button", onclick: () => answer(q, "n") }, q.cancel));
  return [out, act];
}
function working(v) {
  return [[el("h1", {}, "Installing Celeris"), text("You can use the computer meanwhile. The download is the longest part."),
    el("div", { className: "inst-bar", id: "bar", role: "progressbar", "aria-label": "Installation", "aria-valuemin": 0, "aria-valuemax": 100 }, el("i")),
    el("ol", { className: "steps", id: "steps" }), el("div", { id: "said" })], []];
}
const STATES = { wait: "waiting", run: "running", done: "done", fail: "failed" };
function work(v) {                                  // only what changed: the page stands still otherwise
  const p = Math.round(100 * v.progress);
  $("bar").setAttribute("aria-valuenow", p);
  $("bar").firstChild.style.transform = `scaleX(${v.progress})`;
  $("steps").replaceChildren(...v.steps.map(s => el("li", { className: s.state }, icon({ done: "ok" }[s.state] || s.state), el("span", {}, s.label, el("span", { className: "sr" }, ", " + STATES[s.state])), el("span", { className: "how" }, s.text))));
  const now = v.steps.find(s => s.state === "run");
  if (now && $("spoken").textContent !== now.label) $("spoken").textContent = now.label;
  $("said").replaceChildren(...v.notes.map(n => text(n)));
}
function ending(v) {
  const out = [el("h1", {}, v.title)], act = [];
  if (v.phase === "failed" && v.rows.length && !v.steps.length) out.push(...v.notes.map((n, i) => text(n, i ? "" : "first")), found(v.rows));
  else out.push(...v.notes.map((n, i) => text(n, i ? "" : "first")));
  if (v.phase === "failed") {
    const bad = v.steps.filter(s => s.state === "fail");
    if (bad.length) out.splice(1, 0, el("ol", { className: "steps" }, ...bad.map(s => el("li", { className: "fail" }, icon("fail"), el("span", {}, s.label), el("span", { className: "how" }, s.text)))));
  }
  const close = el("button", { className: "go", type: "button" }, "Close");
  close.onclick = () => { window.close(); setTimeout(() => close.replaceWith(text("You can close this tab now.")), 400); };
  act.push(close);
  if (v.phase === "failed" && v.log) {
    const copy = el("button", { type: "button" }, "Copy the log's file name");
    copy.onclick = () => navigator.clipboard.writeText(v.log).then(() => copy.textContent = "Copied", () => copy.textContent = v.log);
    act.push(copy);
  }
  return [out, act];
}
function render(v) {
  const q = v.phase === "ask" ? v.ask : null, key = q ? "ask" + q.id : v.phase === "look" && v.steps.length ? "work" : v.phase;
  if (key !== shownKey) {
    let parts;
    if (q) parts = question(v, q);
    else if (key === "work") parts = working(v);
    else if (key === "look") parts = [[el("h1", {}, "Looking at this computer"), el("div", { id: "said" })], []];
    else if (key === "gone") parts = [[el("h1", {}, "The installer continues in the terminal"), text("Go on in the window with the text. You can close this one.")], []];
    else parts = ending(v);
    // a moment between two questions: the last screen stays until there is something to say
    if (key === "look" && shownKey.startsWith("ask") && !v.notes.length) return;
    if (key === "look" && shownKey) parts[0][0] = el("h1", {}, "One moment");
    shownKey = key;
    $("screen").replaceChildren(...parts[0]);
    $("actions").replaceChildren(...parts[1]);
    $("screen").scrollTop = 0;
    $("spoken").textContent = parts[0][0].textContent;
    const go = $("actions").querySelector(".go"), field = $("screen").querySelector("input[type=text]");
    $("screen").tabIndex = $("screen").scrollHeight > $("screen").clientHeight + 1 ? 0 : -1;      // (longer than the window: scrolled with the keys)
    (field || go || $("screen")).focus({ preventScroll: true, focusVisible: false });
  }
  if (key === "work") work(v);
  if (key === "look" && $("said")) $("said").replaceChildren(...v.notes.filter(n => !/^Looking at/.test(n)).map(n => text(n)));
  const done = v.phase === "done";
  map.target = done ? 1 : key === "work" || v.steps.length ? v.progress : 0;
  if (map.wake) map.wake();
}
const ENDS = new Set(["done", "failed", "stopped", "gone"]);
const PAGE = Array.from(crypto.getRandomValues(new Uint32Array(4)), n => n.toString(36)).join("-");      // this page (a reload is another)
let last = null;
async function follow() {
  let after = -1, misses = 0;
  for (;;) {
    try {
      const r = await fetch(`state?after=${after}&page=${PAGE}`, { cache: "no-store" });
      if (!r.ok) throw new Error(r.status);
      const v = await r.json();
      misses = 0;
      if (v.seq !== after) { after = v.seq; last = v; render(v); }
      if (ENDS.has(v.phase)) { send("shown", { seq: v.seq }).catch(() => {}); return; }
    } catch (e) {
      if (++misses > 6) {
        shownKey = "off";
        $("screen").replaceChildren(el("h1", {}, "The installer has stopped"), text("It no longer answers. Run install again; it continues where it stopped."));
        $("actions").replaceChildren();
        return;
      }
      await new Promise(f => setTimeout(f, 700));
    }
  }
}
addEventListener("pagehide", () => { if (!last || !ENDS.has(last.phase)) fetch("closing", { method: "POST", keepalive: true, body: JSON.stringify({ page: PAGE }) }).catch(() => {}); });
addEventListener("beforeunload", e => { if (last && !ENDS.has(last.phase) && last.steps.length) e.preventDefault(); });

// ------------------------------------------------------------------------------------------------ the picture
// installmap.js: a protein's map computed from its atoms (installmap.bin), sharper as the installation goes on
const map = { target: 0 };
fetch("map.bin").then(r => r.ok ? r.arrayBuffer() : Promise.reject(r.status))
  .then(b => { if (!InstallMap.start($("map"), new Uint8Array(b), map)) $("map").hidden = true; })
  .catch(e => { console.warn("map:", e); $("map").hidden = true; });

// the dashboard's typeface, when the network gives it (never waited for)
document.head.append(el("link", { rel: "stylesheet", href: "https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible+Next:wght@400;600;700&display=swap" }));
if (innerWidth < 900 && matchMedia("(display-mode: standalone)").matches) try { resizeTo(1040, 700); } catch (e) { /* the window keeps its size */ }
follow();
