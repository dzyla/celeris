# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""What the session tells the user who is not looking at the Live page: it waits for a choice (a Select waiting, a
review pause, a stall only the user can end), it has ended (the collection is over and nothing is left to run), or
something failed (a stage's job failed, was given up, or the stage has an error). Part of the Live session
(livesession/__init__.py).

Each tick (`notify_step`, at its end) writes the open items to live.json `attention` ([{key, base, kind, text, t}]; a
key stays the same while its cause lasts). The dashboard shows them as a banner on every page and, with notifications turned on in
the browser, as a desktop notification once per key (web/notify.js) - nothing outside this machine is needed. A webhook
URL (`set_webhook`, live.json notify.webhook; none by default) is sent each new item once as JSON from the dashboard
process; nothing is ever sent unless the user set one."""
from __future__ import annotations

import json
import threading
import time
import urllib.parse
import urllib.request

from ..project import Project
from . import state as _state
from . import ticker as _ticker

__all__ = ("attention", "notify_step", "set_webhook", "send_test", "NOTIFY_KINDS", "SENT_KEPT", "WEBHOOK_TIMEOUT_S",
           "_post", "_spawn", "_webhook_errors", "_checked_url", "_short", "_host", "ENDED_SETTLE_S")
# (the names this part owns: livesession/__init__.py forwards them)

NOTIFY_KINDS = ("choice", "ended", "failed")
SENT_KEPT = 200              # keys already sent (live.json notify.sent): the newest this many
WEBHOOK_TIMEOUT_S = 10.0
ENDED_SETTLE_S = 180.0      # "ended" is told once the session has stayed so this long (livebranch.END_SETTLE_S + 60 s)
_webhook_errors: dict = {}   # project root -> the last webhook error not told yet (written by the sending thread)


def _short(text, n=160) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


def attention(project: Project, d: dict, prev: list | None = None) -> list[dict]:
    """The session's open items (see the module): [{key, base, kind, text, t}], kinds choice / failed / ended; base:
    the cause (a stage's stall, a job that failed ...), t: when it was first seen, key: both. prev: the items of the
    last tick - a cause still open keeps its time and key."""
    from ..livebranch import _all, _last, _title, is_branch
    old = {i.get("base"): i for i in prev or () if isinstance(i, dict)}
    now = time.time()
    out: list[dict] = []
    busy = False

    def add(base, kind, text):                   # (key: the cause and when it began - the same cause again later is
        t0 = float((old.get(base) or {}).get("t") or now)                      # a new item, told again)
        if not any(i["base"] == base for i in out):
            out.append(dict(key=f"{base}@{t0:.0f}", base=base, kind=kind, text=_short(text), t=t0))

    for k in _state._stages(d):
        s = d["stages"].get(k) or {}
        name = _state.NAMES.get(k, k)
        if s.get("state") not in ("running", "paused"):
            continue
        try:
            j = _state._stage_job(project, s)
        except (KeyError, ValueError, LookupError):
            j = None
        if j is not None and j.status in ("running", "queued"):
            busy = True
        if s.get("review_paused"):                # (one hold pauses ab initio and the refinement: one item)
            why = s.get("stall") or s.get("why") or "look at the flagged result and continue or change it"
            add(f"review:{why}", "choice", f"{name} is paused for review: {why}")
        elif s.get("state") != "running":
            continue
        elif j is not None and j.status == "waiting":
            add(f"choice:{j.name}", "choice", f"{name}: {s.get('why') or j.name + ' waits for your choice'}")
        elif s.get("stall") and isinstance(s["stall"], str):
            add(f"stall:{k}", "choice", f"{name}: {s['stall']}")
        if s.get("state") != "running":
            continue
        if j is not None and j.status == "failed":
            add(f"failed:{j.name}", "failed", f"{name}: {j.name} failed")
        if s.get("gave_up"):
            add(f"gave_up:{k}", "failed", f"{name}: {s['gave_up']}")
        if s.get("error"):
            add(f"error:{k}", "failed", f"{name}: {s['error']}")
    for bid, b in sorted(_all(d).items()):
        if not is_branch(bid) or not isinstance(b, dict):
            continue
        if b.get("state") == "paused" and b.get("review_paused"):     # (the review paused it: a choice)
            add(f"review:node:{bid}", "choice", f"{_title(b)} is paused for review: "
                f"{b.get('paused_why') or 'look at the flagged result and continue or change it'}")
            continue
        if b.get("state") != "running":
            continue
        try:
            last = _last(project, b)
        except (KeyError, ValueError, LookupError):
            last = None
        if last is not None and last.status in ("running", "queued"):
            busy = True
        if last is not None and last.status == "failed":          # (its stall says the same: one item)
            add(f"failed:{last.name}", "failed", f"{_title(b)}: {last.name} failed")
        elif last is not None and last.status == "waiting":
            add(f"choice:{last.name}", "choice", f"{_title(b)}: {last.name} waits for your choice")
        elif b.get("stall"):
            add(f"node:{bid}", "choice", f"{_title(b)}: {b['stall']}")
    waits = [i["base"].split(":", 1)[1] for i in out if i["base"].startswith("choice:")]
    out = [i for i in out if not (i["base"].startswith(("stall:", "node:")) and any(w in i["text"] for w in waits))]
    imp = d["stages"].get("import") or {}    # (a stall that names a job already waiting for you: the same choice)
    if imp.get("over") and not busy and not any(i["kind"] == "choice" for i in out) and \
            any((d["stages"].get(k) or {}).get("job") for k in _state._stages(d) if k != "import"):
        add("ended", "ended", "The session has ended: the collection is over and nothing is left to run")
    return out


def notify_step(t: _ticker._Tick):
    """At the end of a tick: the open items into live.json `attention`; each new one (a key not sent before) sent to
    the webhook when one is set; a webhook error said once in the events."""
    err = _webhook_errors.pop(t.p.root, None)
    if err:
        t.note(f"Notifications: the webhook could not be reached ({err}); check the URL on the Live page")
    prev = t.d.get("attention") or []
    items = attention(t.p, t.d, prev)
    idle0 = (t.d.get("notify") or {}).get("idle_at")
    idle = None
    if any(i["kind"] == "ended" for i in items):  # the end told once it has held for ENDED_SETTLE_S: a node's end
        idle = idle0 or time.time()               # round is made only after END_SETTLE_S with nothing under way
        if time.time() - float(idle) < ENDED_SETTLE_S:
            items = [i for i in items if i["kind"] != "ended"]
    if items == prev and idle == idle0:
        return
    with _state._locked(t.p):
        d = _state.load(t.p)
        n = d.setdefault("notify", {})
        n["idle_at"] = idle
        sent = list(n.get("sent") or [])
        new = [i for i in items if i["key"] not in sent]
        d["attention"] = items
        if new:
            n["sent"] = (sent + [i["key"] for i in new])[-SENT_KEPT:]
        url = n.get("webhook")
        _state.save(t.p, d)
    t.d["attention"] = items
    t.d.setdefault("notify", {})["idle_at"] = idle
    if url and new:
        name = (t.p.root.rstrip("/\\").replace("\\", "/").split("/") or [""])[-1]
        body = [dict(project=name, kind=i["kind"], text=i["text"], t=i["t"]) for i in new]
        _spawn(_post, t.p.root, url, body)


def _spawn(fn, *args):
    """fn(*args) in a thread of its own (a webhook never holds the tick)."""
    threading.Thread(target=fn, args=args, name="live-webhook", daemon=True).start()


def _post(root: str, url: str, items: list) -> str | None:
    """Each item POSTed as JSON ({project, kind, text, t, source: "celeris-live"}; also `text` alone for chat services
    that read only that); the first error is kept for the next tick to tell (None: all sent)."""
    err = None
    for it in items:
        data = json.dumps(dict(it, source="celeris-live")).encode()
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json",
                                                               "User-Agent": "celeris-live"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=WEBHOOK_TIMEOUT_S) as r:   # noqa: S310 - http(s) only (set_webhook)
                r.read(1024)
        except Exception as e:                   # noqa: BLE001 - a webhook never stops the session; the other
            err = err or f"{type(e).__name__}: {_short(e, 120)}"      # items are still tried
    if err:
        _webhook_errors[root] = err
    return err


def _host(url) -> str | None:
    """The webhook's host name alone (never its user, password, port or path: they may hold a token)."""
    if not url:
        return None
    try:
        return urllib.parse.urlsplit(url).hostname or "set"
    except ValueError:
        return "set"


def _checked_url(url) -> str | None:
    if url is None or (isinstance(url, str) and not url.strip()):
        return None
    if not isinstance(url, str) or len(url) > 2000:
        raise ValueError("the webhook must be an http:// or https:// address")
    u = urllib.parse.urlsplit(url.strip())
    if u.scheme not in ("http", "https") or not u.netloc:
        raise ValueError("the webhook must be an http:// or https:// address")
    return url.strip()


def set_webhook(project: Project, url: str | None) -> dict:
    """The session's webhook (an http(s) address; None or "" removes it). Each new item of `attention` is POSTed there
    once as JSON. Audited with the address's host only (its path may hold a token)."""
    url = _checked_url(url)
    with _state._locked(project):
        d = _state.load(project)
        n = d.setdefault("notify", {})
        if n.get("webhook") == url:
            return dict(webhook=bool(url))
        n["webhook"] = url
        n["sent"] = [i.get("key") for i in d.get("attention") or () if isinstance(i, dict)]   # (only what comes next)
        _state.event(d, "Notifications: a webhook is set - new items are sent to it" if url else
                     "Notifications: the webhook is removed - nothing is sent outside this machine")
        _state.save(project, d)
    from .. import audit
    audit.record(project, "live.session_changed", webhook=_host(url))
    return dict(webhook=bool(url))


def send_test(project: Project) -> dict:
    """One test item sent to the session's webhook now; refused without one. {ok, error}."""
    url = (_state.load(project).get("notify") or {}).get("webhook")
    if not url:
        raise ValueError("no webhook is set")
    name = (project.root.rstrip("/\\").replace("\\", "/").split("/") or [""])[-1]
    err = _post(project.root + "#test", url, [dict(project=name, kind="test", t=time.time(),
                                                   text="Celeris Live: a test notification")])
    _webhook_errors.pop(project.root + "#test", None)
    return dict(ok=err is None, error=err)
