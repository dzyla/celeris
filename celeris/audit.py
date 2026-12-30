# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The project's audit trail (docs/audit-trail.md): an append-only log of every change of record, in the catalog
(project.db, table `audit`), each entry chained to the one before by SHA-256 so that an edited, deleted or reordered
entry is detected by verify().

    audit(seq, t, action, job_id, actor, details, ext_key, prev, hash)
        seq      1, 2, 3 ... (no gaps)
        t        UTC time in integer microseconds since 1970 (utc() gives the ISO text)
        action   what happened, "<object>.<verb>" (ACTIONS lists them)
        job_id   the job it concerns, or NULL (project-wide)
        actor    canonical JSON: {user (OS account), frontend (dashboard / api / mcp / cli / queue / cluster / python),
                 login (the dashboard login name, when there is one), client (the browser's address), host, pid,
                 agent {name, client, model, session, entrypoint, source, declared} when an AI agent made it -
                 agent_info: allowlisted environment variables, the MCP client's clientInfo, identify; model unverified}
        details  canonical JSON of what changed (settings before / after, files moved to Trash, ...)
        ext_key  an event taken in from elsewhere (a cluster node's): its key there, so it is taken in once
        prev     the previous entry's hash (64 zeros for the first)
        hash     SHA-256 of json([prev, seq, t, action, job_id, actor, details, ext_key])

An entry is written in the same transaction as the change it records wherever the change is a catalog write (job made,
status changed, job deleted, ...): one more row per change, no read in the dashboard's polls. Writers serialise on
SQLite's write lock (BEGIN IMMEDIATE before the chain's head is read), so any number of processes append to one chain.

A cluster node never opens the project's catalog (cluster.py): there entries go to `audit_node` of its private copy,
unchained, and cluster.ingest appends them to the project's chain when it takes the copy in (ext_key = the node's
uid: once each).

The chain makes tampering detectable, not impossible: a user who can write project.db can rewrite the whole chain
from the first changed entry on. The anchors (audit/anchors.jsonl in the project, and CELERIS_AUDIT_ANCHOR_DIR when
set: put it on WORM or backed-up storage), the finalised records' manifests (records.py) and every export hold chain
heads (seq, hash) that verify() checks against the chain: a rewrite (or a cut tail) before the last head kept elsewhere
shows.
"""
from __future__ import annotations

import contextlib
import contextvars
import csv
import datetime
import getpass
import hashlib
import io
import json
import os
import socket
import threading
import time
import uuid

GENESIS = "0" * 64

SCHEMA = """
CREATE TABLE IF NOT EXISTS audit (
    seq INTEGER PRIMARY KEY, t INTEGER NOT NULL, action TEXT NOT NULL, job_id INTEGER, actor TEXT NOT NULL,
    details TEXT NOT NULL, ext_key TEXT, prev TEXT NOT NULL, hash TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS audit_job ON audit (job_id);
CREATE INDEX IF NOT EXISTS audit_action ON audit (action);
CREATE UNIQUE INDEX IF NOT EXISTS audit_ext ON audit (ext_key) WHERE ext_key IS NOT NULL;
CREATE TABLE IF NOT EXISTS audit_node (
    id INTEGER PRIMARY KEY, uid TEXT UNIQUE, t INTEGER, action TEXT, job_id INTEGER, actor TEXT, details TEXT);
CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY, path TEXT NOT NULL, job_id INTEGER, role TEXT, kind TEXT, size INTEGER, mtime_ns INTEGER,
    sha256 TEXT, status TEXT, registered REAL, hashed REAL, checked REAL, note TEXT, UNIQUE (path, job_id, role));
CREATE INDEX IF NOT EXISTS files_status ON files (status);
CREATE INDEX IF NOT EXISTS files_job ON files (job_id);
CREATE TABLE IF NOT EXISTS records (
    id INTEGER PRIMARY KEY, created REAL, path TEXT, title TEXT, manifest_sha256 TEXT, audit_seq INTEGER,
    audit_hash TEXT, status TEXT, review TEXT, superseded TEXT);
CREATE TABLE IF NOT EXISTS record_jobs (record_id INTEGER, job_id INTEGER, PRIMARY KEY (record_id, job_id));
CREATE INDEX IF NOT EXISTS record_jobs_job ON record_jobs (job_id);
CREATE TABLE IF NOT EXISTS signatures (
    id INTEGER PRIMARY KEY, record_id INTEGER, t INTEGER, signer TEXT, meaning TEXT, method TEXT, authenticated INTEGER,
    actor TEXT, comment TEXT, manifest_sha256 TEXT, sha256 TEXT);
"""
# files: integrity.py (checksums of inputs and outputs of record); records / record_jobs / signatures: records.py

# what is recorded (docs/audit-trail.md lists them with their details); a test checks that each is written somewhere
ACTIONS = {
    "project.created": "a new project",
    "audit.started": "the audit trail began in a project made before it (no history before this entry)",
    "audit.exported": "the audit trail exported (CSV / JSON)",
    "audit.verified": "the chain verified on request",
    "job.made": "a job made: type, label, inputs, settings, preset / workflow",
    "job.queued": "status -> queued", "job.waiting": "status -> waiting", "job.running": "status -> running",
    "job.finished": "status -> finished", "job.failed": "status -> failed (with the error)",
    "job.cancelled": "status -> cancelled (stopped by the user, or cancelled before it ran)",
    "job.started": "a job's process began: host, GPUs, code commit (+ local changes), package, Python, torch",
    "job.settings_changed": "settings of a job that had not started (or of a stopped one run again)",
    "job.inputs_changed": "new inputs: the job made again under a new number (a stopped / failed one: as itself)",
    "job.lane_changed": "where a job runs", "job.gpu_params_changed": "a job's GPU sharing limits",
    "job.summary_changed": "a finished job's key numbers written again (which keys)",
    "job.fsc_refreshed": "an older job's FSC set measured again from its half maps and mask (refreshdiag): files replaced, their originals' copies, the headline kept",
    "job.figures_redrawn": "figures of a finished job drawn again from its saved numbers (redraw): files replaced, their originals' copies; no number changed",
    "job.figures_redraw_undone": "redrawn figures taken back (redraw --undo): the job's own put back from their copies",
    "job.fsc_refresh_undone": "an FSC refresh taken back (refreshdiag --undo): the originals put back from their copies",
    "job.renamed": "a job's label", "job.marked_final": "marked / unmarked final (publication report)",
    "job.run_cleared": "a stopped / failed run's files moved to Trash (restart in place)",
    "job.run_restored": "a run moved to Trash by a run again put back (Restore of a cleared job)",
    "job.deleted": "a job moved to Trash", "job.tree_deleted": "a job and every job after it, to Trash",
    "data.purged": "a job's heavy files deleted (rebuildable)", "data.caches_cleared": "dashboard cache files deleted",
    "data.quarantined": "micrograph files moved aside", "data.restored": "quarantined files put back",
    "data.quarantine_emptied": "quarantined files deleted",
    "data.cleared": "a job's heavy files cleared to free disk space (to Trash, or deleted)",
    "data.clear_restored": "a cleared job's files put back from the Trash",
    "data.trash_emptied": "the project's Trash deleted",
    "data.storage_claimed": "linked folders on other disks marked as this project's (storage.claim_storage)",
    "data.storage_forgot_root": "an earlier place of the project forgotten by the user (storage.forget_earlier)",
    "picks.threshold_changed": "a picking job's threshold", "picks.review_confirmed": "picks gone through by hand, confirmed",
    "picks.review_reopened": "a confirmed pick review opened again",
    "picks.tomo_review_confirmed": "picks by hand in tomograms (models, reviewed candidates) confirmed",
    "picks.tomo_review_reopened": "confirmed picks by hand in tomograms opened again", "filaments.confirmed": "filaments drawn by hand, confirmed",
    "selection.made": "classes kept (a Select job)", "curation.confirmed": "micrograph verdicts confirmed",
    "curation.reopened": "a confirmed curation opened again",
    "curation.limits_changed": "a Live micrograph gate's limits changed (applied to every micrograph)",
    "mask.saved": "a mask from the mask editor", "model.edits_saved": "model edits saved as a new job",
    "model.residues_built": "residues built and kept in the model editor (Build here, Build missing parts: tool, residues)",
    "model.job_launched": "a job started from the model editor on its edited model (kind, type, edits, model file)",
    "import.movies": "movies registered (paths; checksums follow)", "import.files": "files a job reads from outside the project",
    "import.upload": "a file uploaded to the project",
    "export.files": "particles / maps written for another program", "report.exported": "a job report written",
    "deposition.started": "a deposition started at an external archive (wwPDB OneDep): site, deposition id, files sent",
    "software.updated": "the dashboard updated itself (commit before / after)",
    "dashboard.restarted": "the dashboard restarted itself when asked (Restart dashboard, celeris web restart: commit before / after, who asked)",
    "dashboard.update_setting": "an update setting of the account's dashboards changed from the page (update_requests: celeris web update allowed; update_auto: automatic updates), with who changed it",
    "software.update_refused": "an update, update check or restart onto new code refused by the administrator's policy (siteconfig: updates off / notify), with what was asked and who asked",
    "dashboard.stopped": "another dashboard of the same OS account stopped from the page (its process and port)",
    "integrity.checked": "checksums verified again", "file.mismatch": "a file of record changed or is missing",
    "file.completed_after_registration": "a movie registered while it was still being written (a share that stalled): "
                                         "recorded again when first read complete (size / time / SHA-256 at "
                                         "registration and at completion)",
    "record.finalised": "a job report frozen with its manifest", "record.signed": "an electronic signature",
    "record.review_requested": "a second person asked to review", "record.superseded": "a job of a finalised record changed",
    "cluster.submitted": "a script submitted to a cluster lane (each part, each resubmission): lane, cluster job id",
    "cluster.ingested": "a cluster job's final results taken in",
    "cluster.stop_acknowledged": "a job whose stop on a cluster could not be confirmed run again after its warning was "
                                 "confirmed: the submission's head, the cluster jobs cancelled before",
    "catalog.repaired": "the catalog file repaired after damage (catalogdb.repair): how, what was filled, the chain's check",
    "catalog.rebuilt": "the catalog made again from the job folders (catalogdb.rebuild): a new chain begins",
    "project.copied": "this project made as a copy of another (catalogdb.copy_project): the source, the head of its chain "
                      "as copied (the entries before this one are the source's), whether its users were kept",
    "project.copy_made": "a copy of this project made (catalogdb.copy_project): the copy's folder and the head copied",
    # the project's people (users.py): each list change carries the SHA-256 of the new list (list_sha256)
    "user.added": "a user of the project added (the first one, its owner, switches the logins on)",
    "user.changed": "a user's role or rights (can sign, can remove) changed",
    "user.disabled": "a user disabled (kept in the list: the trail still names them)",
    "user.enabled": "a disabled user enabled again",
    "user.password_reset": "a user's password reset by an owner",
    "user.password_changed": "a user changed their own password",
    "users.settings_changed": "the project's login settings (session timeout)",
    "users.confirmed": "an owner accepted a user list changed (or removed) outside Celeris",
    "project.handover": "another OS account runs the project from now on (old and new account, host, forced)",
    "lease.taken_over": "an owner took over another person's editing of a job (mask, model, picks, ...)",
    "lane.approved": "the OS account approved the commands of a cluster lane the project's project.json defines",
    # review gate (review.py): a result a check flagged, used anyway; a held job run anyway; the project's gate
    "review.accepted": "a flagged result marked as checked (the reasons accepted): with the project's review gate on, "
                       "the jobs held on it may start",
    "review.overridden": "a job's own review gate turned off (run although an input is flagged) or on again",
    "review.gate_changed": "the project's review gate turned on or off",
    "live.quota_changed": "the Live session's GPU quota changed (its GPUs, how many at once, jobs on other machines)",
    "live.node_changed": "a Live node added, removed, started / paused / stopped, or given a new trigger or settings",
    "live.stage_changed": "a Live stage changed by a person: started / paused / stopped, another job chosen for it, "
                          "its options (rules, thresholds, when it runs) or automatic running",
    "live.session_changed": "a choice of the Live session changed: its kind or route, jobs per GPU, GPU yielding, "
                            "round jobs in a chain or in parallel, an answer to its review step, ab initio run again",
    "live.stream_changed": "a running Live stream (Motion & CTF, picking, Extract) given new settings: from its next "
                           "item on, or every item again by a catch-up job",
}
# actions on a job that do not change it (a finalised record of the job stays valid)
NOT_A_CHANGE = ("record.", "audit.", "export.", "report.", "integrity.checked", "job.marked_final", "import.upload",
                "lease.", "review.")

_actor: contextvars.ContextVar = contextvars.ContextVar("celeris_audit_actor", default=None)
_default = dict(frontend=os.environ.get("CELERIS_AUDIT_FRONTEND") or "python")
_user = None


def os_user() -> str:
    global _user
    if _user is None:
        try:
            _user = getpass.getuser()
        except Exception:                               # noqa: BLE001 - no name for this uid (a container)
            _user = f"uid {os.getuid()}" if hasattr(os, "getuid") else "unknown"
    return _user


def set_default(frontend: str, overwrite: bool = True, **kw):
    """The front end this process acts for (webapp: dashboard, mcp_server: mcp, cli: cli, api: api, a job's process:
    queue); kw: more fields (login ...). overwrite False: only when nothing but the plain default is set."""
    if overwrite or _default.get("frontend") == "python":
        _default.clear()
        _default.update(frontend=frontend, **{k: v for k, v in kw.items() if v})


@contextlib.contextmanager
def acting(**kw):
    """with audit.acting(frontend="dashboard", login="ana", client="192.0.2.5"): entries written inside are theirs (a
    context variable: one request of the dashboard, a thread, an MCP tool call)."""
    cur = dict(_actor.get() or {})
    cur.update({k: v for k, v in kw.items() if v is not None})
    tok = _actor.set(cur)
    try:
        yield
    finally:
        _actor.reset(tok)


_making: contextvars.ContextVar = contextvars.ContextVar("celeris_audit_making", default=None)


@contextlib.contextmanager
def making(**kw):
    """with audit.making(preset="High resolution") / (workflow=..., workflow_key=...): jobs made inside record it in
    their job.made entry (the preset or workflow they came from)."""
    tok = _making.set({k: v for k, v in kw.items() if v not in (None, "")} or None)
    try:
        yield
    finally:
        _making.reset(tok)


def making_details() -> dict:
    return dict(_making.get() or {})


# ---------------------------------------------------------------------------------------------- AI agents
# An entry made by an AI agent says so in actor["agent"]: {name, client, model, session, entrypoint, source, declared}.
# Read from an ALLOWLIST of environment variables only (AGENT_ENV; never os.environ as a whole: the agent's own
# process holds tokens and sockets - CLAUDE_CODE_MESSAGING_TOKEN, ANTHROPIC_API_KEY - that must never reach the
# catalog), from an MCP client's initialize request (clientInfo: set_mcp_client) and from what the agent says itself
# (MCP tool identify, CELERIS_AGENT / CELERIS_AGENT_MODEL: declare). The model is never verified: MCP does not carry
# it, and the environment says only what the client was configured with.
AGENT_ENV = {
    # variable: (agent it marks or None, field it fills)
    "CELERIS_AGENT": (None, "name"),                    # set by the user / the agent itself (declared)
    "CELERIS_AGENT_MODEL": (None, "model"),
    "CELERIS_AGENT_SESSION": (None, "session"),
    "CLAUDECODE": ("Claude Code", None),                # 1 in every command Claude Code runs (and its MCP servers)
    "CLAUDE_CODE_ENTRYPOINT": ("Claude Code", "entrypoint"),   # cli / sdk-py / sdk-ts / ...
    "CLAUDE_CODE_SESSION_ID": ("Claude Code", "session"),
    "AI_AGENT": (None, "client"),                       # Claude Code: claude-code_<version>_agent
    "ANTHROPIC_MODEL": (None, "model"),                 # Claude Code's configured model, when set
    "CLAUDE_MODEL": (None, "model"),
    "GEMINI_CLI": ("Gemini CLI", None),                 # 1 in run_shell_command's commands (Gemini CLI docs/tools/shell.md)
    "CODEX_SANDBOX": ("Codex", None),                   # seatbelt: a Codex command in the macOS sandbox (codex-rs spawn.rs)
    "CODEX_SANDBOX_NETWORK_DISABLED": ("Codex", None),  # 1: a Codex command without network (codex-rs spawn.rs)
}
DECLARED_ENV = ("CELERIS_AGENT", "CELERIS_AGENT_MODEL", "CELERIS_AGENT_SESSION")
# front ends whose process acts for whoever started it: the dashboard, the queue's job processes, a cluster node and
# the background hasher act for the people of the project, even when an agent launched the dashboard
AGENT_FRONTENDS = ("python", "api", "cli", "mcp")
MCP_CLIENTS = {"claude-code": "Claude Code", "claude-ai": "Claude", "claude": "Claude", "codex": "Codex",
               "codex-mcp-client": "Codex", "gemini-cli-mcp-client": "Gemini CLI", "gemini-cli": "Gemini CLI",
               "cursor-vscode": "Cursor", "cursor": "Cursor"}
_SAFE = __import__("re").compile(r"[^A-Za-z0-9 ._:/@+()=,-]")
_mcp_client: dict = {}
_declared: dict = {}


def _clean(v, n: int = 80) -> str:
    """A short plain text (an identifier, a model name): anything else is cut out."""
    return _SAFE.sub("", str(v or "")).strip()[:n]


def agent_from_env(env=None) -> dict:
    """{name, model, session, entrypoint, client, source} from the allowlisted variables (AGENT_ENV) only."""
    env = os.environ if env is None else env
    out, src = {}, []
    for k, (marks, field) in AGENT_ENV.items():
        v = env.get(k)
        if v is None or str(v).strip() in ("", "0", "false"):
            continue
        v = _clean(v)
        if marks and "name" not in out:
            out["name"] = marks
        if field and v and field not in out:
            out[field] = v
        src.append(k)
    if src:
        out["source"] = "env " + ",".join(src)
        if any(k in src for k in DECLARED_ENV):
            out["declared"] = True
    if out.get("client") and not out.get("name") and out["client"].startswith("claude-code"):
        out["name"] = "Claude Code"
    return out if out.get("name") or out.get("model") else {}


def set_mcp_client(name: str, version: str = ""):
    """The MCP client of this server process (initialize's clientInfo; one client per stdio server)."""
    name, version = _clean(name, 60), _clean(version, 40)
    if not name or _mcp_client.get("client") == f"{name} {version}".strip():
        return
    _mcp_client.clear()
    _mcp_client.update(name=MCP_CLIENTS.get(name.lower(), name), client=f"{name} {version}".strip(),
                       source="mcp clientInfo")


def declare(agent: str = "", model: str = "", session: str = "", note: str = "") -> dict:
    """What the agent says it is (MCP identify): kept for the rest of this process, over the environment and the
    client info. Not verified. Empty values leave a field as it was."""
    for k, v, n in (("name", agent, 60), ("model", model, 80), ("session", session, 80), ("note", note, 200)):
        if _clean(v, n):
            _declared[k] = _clean(v, n)
    if _declared:
        _declared["declared"] = True
    return agent_info()


def agent_info(frontend: str | None = None) -> dict:
    """The agent behind entries made now (empty: a person, or a front end that acts for people)."""
    if frontend is None:
        frontend = (_actor.get() or {}).get("frontend") or _default.get("frontend")
    if frontend not in AGENT_FRONTENDS:
        return {}
    out = agent_from_env()
    srcs = [out["source"]] if out.get("source") else []
    for d in (_mcp_client, _declared):
        if d:
            for k, v in d.items():                     # (the client's own name over AI_AGENT, the declared over all)
                if k == "source":
                    srcs.append(v)
                else:
                    out[k] = v
    if _declared:
        srcs.append("identify")
    if srcs:
        out["source"] = "; ".join(dict.fromkeys(srcs))
    return out if out.get("name") or out.get("model") else {}


def agent_text(a: dict) -> str:
    """"Claude Code (model claude-opus-5-5, session 1a2b...)": the agent as the pages say it."""
    if not a:
        return ""
    bits = [f"model {a['model']}" if a.get("model") else "", f"client {a['client']}" if a.get("client") else "",
            f"session {a['session'][:12]}" if a.get("session") else ""]
    bits = [b for b in bits if b]
    return (a.get("name") or "an agent") + (f" ({', '.join(bits)})" if bits else "")


def actor() -> dict:
    a = dict(_default)
    a.update(_actor.get() or {})
    a.setdefault("user", os_user())
    a.setdefault("host", socket.gethostname())
    a.setdefault("pid", os.getpid())
    if "agent" not in a:
        ag = agent_info(a.get("frontend"))
        if ag:
            a["agent"] = ag
    return {k: v for k, v in a.items() if v not in (None, "", {})}


def requester() -> dict:
    """Who asks for a job made now (Project.new_job's params `requested_by`): the dashboard user logged in to the
    project (auth project_user, with its id), else the typed dashboard name, else the OS account; with the front end.
    The job itself runs as the OS account that serves the project."""
    a = actor()
    out = dict(name=a.get("login") or a.get("user") or "", os_user=a.get("user") or "", frontend=a.get("frontend") or "")
    if a.get("login_id"):
        out.update(id=a["login_id"], auth=a.get("auth") or "project_user")
    elif a.get("login"):
        out["auth"] = "typed"
    ag = a.get("agent") or {}
    if ag:                                              # made by an AI agent (agent_info): who / which client / model
        out["agent"] = {k: ag[k] for k in ("name", "model", "session", "client", "declared") if ag.get(k)}
    return out


def canon(obj) -> str:
    """The canonical JSON every hash is taken of (sorted keys, no spaces)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def entry_hash(prev: str, seq: int, t: int, action: str, job_id, actor_s: str, details_s: str, ext_key) -> str:
    return hashlib.sha256(canon([prev, int(seq), int(t), action, job_id, actor_s, details_s, ext_key]).encode()).hexdigest()


def now_us() -> int:
    return int(time.time() * 1e6)


def utc(t_us: int) -> str:
    return datetime.datetime.fromtimestamp(t_us / 1e6, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _trim(v, depth: int = 0):
    """Details kept bounded: long lists cut (their length noted), long strings cut."""
    if isinstance(v, dict):
        return {str(k): _trim(x, depth + 1) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        v = list(v)
        out = [_trim(x, depth + 1) for x in v[:MAX_LIST]]
        if len(v) > MAX_LIST:
            out.append(f"... {len(v) - MAX_LIST} more ({len(v)} in all)")
        return out
    if isinstance(v, str) and len(v) > MAX_STR:
        return v[:MAX_STR] + f"... ({len(v)} characters)"
    if isinstance(v, float) and v != v:
        return None
    return v


MAX_LIST = 200
MAX_STR = 4000


def _begin(c):
    """This connection in a write transaction: SQLite's write lock held before the head is read (an open transaction
    has written already - the change being recorded - so it holds the lock)."""
    if not c.in_transaction:
        c.execute("BEGIN IMMEDIATE")


def append(c, action: str, job=None, details: dict | None = None, remote: bool = False, who: dict | None = None,
           ext_key: str | None = None, t: int | None = None) -> int | None:
    """One entry, written on connection c (in its transaction: committed with the change). job: a Job or an id.
    remote: a cluster node's catalog copy - into audit_node, unchained (cluster.ingest takes it in). Returns its seq
    (None on a node, or when ext_key was taken in before)."""
    jid = None if job is None else int(getattr(job, "id", job))
    who = who or actor()
    a_s, d_s = canon(who), canon(_trim(details or {}))
    t = now_us() if t is None else int(t)
    _begin(c)
    if remote:
        c.execute("INSERT INTO audit_node (uid, t, action, job_id, actor, details) VALUES (?,?,?,?,?,?)",
                  (uuid.uuid4().hex, t, action, jid, a_s, d_s))
        return None
    if ext_key is not None and c.execute("SELECT 1 FROM audit WHERE ext_key=?", (ext_key,)).fetchone():
        return None
    r = c.execute("SELECT seq, hash FROM audit ORDER BY seq DESC LIMIT 1").fetchone()
    seq, prev = (r[0] + 1, r[1]) if r else (1, GENESIS)
    h = entry_hash(prev, seq, t, action, jid, a_s, d_s, ext_key)
    c.execute("INSERT INTO audit (seq, t, action, job_id, actor, details, ext_key, prev, hash) VALUES (?,?,?,?,?,?,?,?,?)",
              (seq, t, action, jid, a_s, d_s, ext_key, prev, h))
    if jid is not None and not action.startswith(NOT_A_CHANGE):
        _supersede(c, jid, seq, action, who)
    return seq


def _supersede(c, jid: int, seq: int, action: str, who: dict):
    """A change to a job of a finalised record: the record becomes superseded (its files are never touched)."""
    rows = c.execute("SELECT r.id FROM records r JOIN record_jobs j ON j.record_id = r.id WHERE j.job_id=? AND "
                     "r.status != 'superseded'", (jid,)).fetchall()
    for (rid,) in rows:
        info = dict(seq=seq, action=action, job_id=jid, utc=utc(now_us()))
        c.execute("UPDATE records SET status='superseded', superseded=? WHERE id=?", (canon(info), rid))
        append(c, "record.superseded", jid, dict(record=rid, by_seq=seq, by_action=action), who=who)


def supersede(project, job_ids, seq: int | None, action: str):
    """The finalised records of these jobs superseded by an entry about several of them (seq; a quarantine)."""
    if seq is None or not job_ids:
        return
    with project._db() as c:
        _begin(c)
        for j in sorted({int(x) for x in job_ids if x is not None}):
            _supersede(c, j, seq, action, actor())


def record(project, action: str, job=None, conn=None, **details) -> int | None:
    """An entry for project (its own transaction, or conn's). Never raises over the trail: the change it records has
    been made (a failed append is printed, and verify() then shows nothing wrong - only a missing entry)."""
    try:
        if conn is not None:
            return append(conn, action, job, details, remote=project.remote)
        with project._db() as c:
            return append(c, action, job, details, remote=project.remote)
    except Exception as e:                              # noqa: BLE001 - see above
        print(f"[audit] could not record {action}: {type(e).__name__}: {e}", flush=True)
        return None


def start_chain(project, created: bool):
    """The first entry of a project's chain: project.created for a new project, else audit.started (a project made
    before the trail: no history is invented for its jobs)."""
    with project._db() as c:
        if c.execute("SELECT 1 FROM audit LIMIT 1").fetchone():     # (every open: one read, no write lock)
            return
        c.execute("BEGIN IMMEDIATE")
        if c.execute("SELECT 1 FROM audit LIMIT 1").fetchone():     # another process began it meanwhile
            return
        n, last = c.execute("SELECT COUNT(*), MAX(id) FROM jobs").fetchone()
        if created and not n:
            append(c, "project.created", None, dict(root=project.root, name=os.path.basename(project.root)))
        else:
            append(c, "audit.started", None, dict(
                root=project.root, jobs_before=int(n or 0), last_job_before=last,
                note="the project existed before its audit trail: nothing before this entry is recorded"))


# ---------------------------------------------------------------------------------------------- reading
COLS = "seq, t, action, job_id, actor, details, ext_key, prev, hash"


def _row(r) -> dict:
    a, d = json.loads(r[4]), json.loads(r[5])
    return dict(seq=r[0], t=r[1], utc=utc(r[1]), action=r[2], job_id=r[3], actor=a, details=d, ext_key=r[6],
                prev=r[7], hash=r[8])


def entries(project, job=None, action: str | None = None, user: str | None = None, frontend: str | None = None,
            since: str | None = None, until: str | None = None, text: str | None = None, after: int | None = None,
            limit: int | None = None, newest_first: bool = False, conn=None, before: int | None = None,
            agent: str | None = None) -> list[dict]:
    """Entries, filtered: job (id / Job / name), action (exact, or a prefix ending in "."), user / frontend / login
    (OS user or dashboard login), since / until (ISO dates or times, UTC), text (in the details), after (seq), agent
    ("agents": entries an AI agent made, "people": the others, else an agent's name)."""
    q, a = f"SELECT {COLS} FROM audit WHERE 1=1", []
    if job is not None and job != "":
        jid = getattr(job, "id", None) or (project.job(job).id if not isinstance(job, int) else job)
        q += " AND job_id=?"
        a.append(int(jid))
    if action:
        if action.endswith("."):
            q += " AND action LIKE ?"
            a.append(action + "%")
        else:
            q += " AND action=?"
            a.append(action)
    if user:
        q += " AND (json_extract(actor, '$.user')=? OR json_extract(actor, '$.login')=?)"
        a += [user, user]
    if frontend:
        q += " AND json_extract(actor, '$.frontend')=?"
        a.append(frontend)
    if agent == "agents":
        q += " AND json_extract(actor, '$.agent') IS NOT NULL"
    elif agent == "people":
        q += " AND json_extract(actor, '$.agent') IS NULL"
    elif agent:
        q += " AND json_extract(actor, '$.agent.name')=?"
        a.append(agent)
    if since:
        q += " AND t>=?"
        a.append(_iso_us(since))
    if until:
        q += " AND t<=?"
        a.append(_iso_us(until, end=True))
    if text:
        q += " AND details LIKE ?"
        a.append(f"%{text}%")
    if after is not None:
        q += " AND seq>?"
        a.append(int(after))
    if before:
        q += " AND seq<?"
        a.append(int(before))
    q += " ORDER BY seq" + (" DESC" if newest_first else "")
    if limit:
        q += f" LIMIT {int(limit)}"
    if conn is not None:
        return [_row(r) for r in conn.execute(q, a)]
    with project._db() as c:
        return [_row(r) for r in c.execute(q, a)]


def _iso_us(s: str, end: bool = False) -> int:
    s = str(s).strip().replace("Z", "")
    d = datetime.datetime.fromisoformat(s)
    if len(s) <= 10 and end:
        d = d + datetime.timedelta(days=1) - datetime.timedelta(microseconds=1)
    if d.tzinfo is None:
        d = d.replace(tzinfo=datetime.timezone.utc)
    return int(d.timestamp() * 1e6)


def head(project, conn=None) -> dict:
    """{seq, hash} of the newest entry ({seq: 0, hash: GENESIS} for an empty chain)."""
    def q(c):
        r = c.execute("SELECT seq, hash, t FROM audit ORDER BY seq DESC LIMIT 1").fetchone()
        return dict(seq=r[0], hash=r[1], utc=utc(r[2])) if r else dict(seq=0, hash=GENESIS, utc="")
    if conn is not None:
        return q(conn)
    with project._db() as c:
        return q(c)


# ---------------------------------------------------------------------------------------------- verification
def verify(project, anchors: bool = True) -> dict:
    """Walk the chain: every entry's hash recomputed, each prev = the hash before, seq without gaps from 1. Then the
    heads kept elsewhere (the anchor files, every finalised record's manifest.json in records/ - read from the files,
    not the catalog) must still be in it. The heads are read before the chain, so a writer appending meanwhile cannot
    look like a cut. Returns {ok, entries, head, problems: [{seq, problem}], anchors: {checked, bad}}."""
    heads = (list(_anchor_heads(project)) + list(_record_heads(project))) if anchors else []
    problems = []
    n, prev, expect = 0, GENESIS, 1
    last = None
    have = {}
    with project._db() as c:
        cur = c.execute(f"SELECT {COLS} FROM audit ORDER BY seq")
        for r in cur:
            seq, t, action, jid, a_s, d_s, ext, p, h = r
            n += 1
            if seq != expect:
                problems.append(dict(seq=seq, problem=f"entries {expect}-{seq - 1} are missing (deleted)"
                                     if seq > expect else "sequence out of order"))
            if p != prev:
                problems.append(dict(seq=seq, problem="does not follow the entry before it (an entry before it was "
                                                      "deleted, changed or moved)"))
            if entry_hash(p, seq, t, action, jid, a_s, d_s, ext) != h:
                problems.append(dict(seq=seq, problem="its content does not match its hash (changed)"))
            prev, expect, last = h, seq + 1, (seq, h)
            have[seq] = h
            if len(problems) > 1000:
                problems.append(dict(seq=seq, problem="more than 1000 problems: stopped"))
                break
    out = dict(ok=not problems, entries=n, head=dict(seq=last[0], hash=last[1]) if last else dict(seq=0, hash=GENESIS),
               problems=problems)
    if anchors:
        checked, bad = 0, []
        for src, seq, h in heads:
            checked += 1
            if have.get(int(seq)) != h:
                bad.append(dict(source=src, seq=int(seq), problem="this head is no longer in the chain (entries were "
                                "rewritten, or the newest ones removed)" if int(seq) not in have else
                                "the chain's entry at this seq has another hash (rewritten)"))
        out["anchors"] = dict(checked=checked, bad=bad)
        out["ok"] = out["ok"] and not bad
    return out


def _record_heads(project):
    """(source, seq, hash) of every record's manifest.json under records/ (the files, whatever the catalog says)."""
    d = os.path.join(project.root, "records")
    try:
        names = sorted(os.listdir(d))
    except OSError:
        return
    for n in names:
        try:
            with open(os.path.join(d, n, "manifest.json"), encoding="utf-8") as f:
                h = json.load(f).get("audit") or {}
            if h.get("seq"):
                yield f"record {n}", int(h["seq"]), h["hash"]
        except (OSError, ValueError, KeyError, TypeError):
            continue


# ---------------------------------------------------------------------------------------------- anchors
ANCHOR_EVERY_S = 600.0      # the dashboard writes the head out at most this often (when it moved)
_anchored: dict = {}        # root -> (seq, monotonic time) last written by this process


def anchor_files(project) -> list[str]:
    out = [os.path.join(project.root, "audit", "anchors.jsonl")]
    ext = os.environ.get("CELERIS_AUDIT_ANCHOR_DIR", "").strip()
    if ext:
        key = hashlib.sha256(os.path.abspath(project.root).encode()).hexdigest()[:16]
        out.append(os.path.join(os.path.expanduser(ext), f"{os.path.basename(project.root)}_{key}.jsonl"))
    return out


def _anchor_heads(project):
    for f in anchor_files(project):
        try:
            with open(f, encoding="utf-8") as fh:
                for i, line in enumerate(fh):
                    try:
                        d = json.loads(line)
                        yield f"{os.path.basename(f)} line {i + 1}", int(d["seq"]), d["hash"]
                    except (ValueError, KeyError, TypeError):
                        continue
        except OSError:
            continue


def anchor(project, why: str = "", force: bool = True) -> dict | None:
    """The chain's head appended to the anchor files (one JSON line each): kept outside the catalog, so a rewrite of
    the chain before it is detected. force False: only when the head moved and ANCHOR_EVERY_S passed (the
    dashboard's loop). Returns the head written, or None."""
    if project.remote:
        return None
    h = head(project)
    if not h["seq"]:
        return None
    last = _anchored.get(project.root)
    if not force and last and (last[0] == h["seq"] or time.monotonic() - last[1] < ANCHOR_EVERY_S):
        return None
    line = canon(dict(seq=h["seq"], hash=h["hash"], utc=h["utc"], written=utc(now_us()), why=why)) + "\n"
    wrote = False
    for f in anchor_files(project):
        try:
            os.makedirs(os.path.dirname(f), exist_ok=True)
            with open(f, "a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())
            wrote = True
        except OSError as e:
            print(f"[audit] anchor not written to {f}: {e}", flush=True)
    _anchored[project.root] = (h["seq"], time.monotonic())
    return h if wrote else None


# ---------------------------------------------------------------------------------------------- export
EXPORT_COLS = ("seq", "utc", "action", "job", "user", "frontend", "login", "client", "host", "pid", "agent", "agent_model",
               "agent_client", "agent_session", "agent_source", "details", "prev", "hash")


def _cell(v):
    """A CSV cell a spreadsheet does not run as a formula (a login name typed as "=..."): a leading quote."""
    v = "" if v is None else str(v)
    return "'" + v if v[:1] in ("=", "+", "-", "@", "\t", "\r") else v


def export(project, fmt: str = "json", **filters) -> tuple[str, str]:
    """(text, media type) of the trail (filters as entries()) with the verification result and the head; recorded
    (audit.exported) and anchored, so the head the copy holds is also kept outside the catalog."""
    rows = entries(project, **filters)
    ver = verify(project)
    names = {}
    with project._db() as c:
        for i, n in c.execute("SELECT id, name FROM jobs"):
            names[i] = n
    if fmt == "csv":
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(EXPORT_COLS)
        for e in rows:
            a = e["actor"]
            ag = a.get("agent") or {}
            w.writerow([e["seq"]] + [_cell(v) for v in (
                e["utc"], e["action"], names.get(e["job_id"], e["job_id"] or ""), a.get("user", ""),
                a.get("frontend", ""), a.get("login", ""), a.get("client", ""), a.get("host", ""), a.get("pid", ""),
                ag.get("name", ""), ag.get("model", ""), ag.get("client", ""), ag.get("session", ""),
                ag.get("source", ""), canon(e["details"]), e["prev"], e["hash"])])        # (every text cell: a node's entries are its own)
        w.writerow([])
        w.writerow(["# chain", "ok" if ver["ok"] else "PROBLEMS", f"{ver['entries']} entries",
                    f"head {ver['head']['seq']} {ver['head']['hash']}"])
        text, mt = buf.getvalue(), "text/csv"
    else:
        for e in rows:
            e["job"] = names.get(e["job_id"])
        text = json.dumps(dict(project=project.root, exported=utc(now_us()), verification=ver, filters=filters,
                               entries=rows), indent=1, default=str)
        mt = "application/json"
    record(project, "audit.exported", None, format=fmt, entries=len(rows), head=ver["head"],
           filters={k: v for k, v in filters.items() if v not in (None, "")})
    anchor(project, why="export")
    return text, mt


# ---------------------------------------------------------------------------------------------- environment
_code: dict | None = None
_code_lock = threading.Lock()


def code_state() -> dict:
    """The code this process runs, for job.started: package version, commit, branch, local changes (git status of
    tracked files - only in a checkout this account owns, with fsmonitor off: another account's git config could run
    programs), Python, torch. Read once per process."""
    global _code
    with _code_lock:
        if _code is not None:
            return dict(_code)
        from .project import code_version
        v = code_version()
        out = dict(version=v.get("version") or "", commit=v.get("commit") or "", branch=v.get("branch") or "",
                   python=v.get("python") or "")
        try:
            from importlib.metadata import version
            out["torch"] = getattr(__import__("sys").modules.get("torch"), "__version__", None) or version("torch")
        except Exception:                               # noqa: BLE001 - no torch metadata
            out["torch"] = ""
        out["dirty"] = None
        try:
            from . import selfupdate
            inst = selfupdate.install()
            if inst.get("kind") == "checkout" and inst.get("owner_ok"):
                code, st, _ = selfupdate._git(inst["root"], "-c", "core.fsmonitor=false", "status", "--porcelain",
                                              "--untracked-files=no")
                if code == 0:
                    names = [ln[3:] for ln in st.splitlines() if ln.strip()]
                    out["dirty"] = bool(names)
                    if names:
                        out["changed_files"] = names[:50]
            elif inst.get("kind") != "checkout":
                out["dirty"] = False if out["version"] else None
                out["install"] = inst.get("kind")
        except Exception:                               # noqa: BLE001 - never stop a job over this
            pass
        _code = out
        return dict(out)


def run_environment(job=None) -> dict:
    """Where and with what a job's process runs (job.started)."""
    env = os.environ
    gpus = dict(cuda_visible=env.get("CUDA_VISIBLE_DEVICES", ""), gpu_map=env.get("CELERIS_GPU_MAP", ""),
                device=env.get("CELERIS_DEVICE") or "")
    if env.get("CELERIS_ENV_NAME"):
        gpus["environment"] = env["CELERIS_ENV_NAME"]
    if job is not None:
        p = getattr(job, "params", {}) or {}
        gpus.update(run_gpus=p.get("run_gpus"), run_device=p.get("run_device") or "", setting=p.get("gpus"))
    try:
        from .project import gpu_line
        gpus["seen"] = gpu_line()
    except Exception:                                   # noqa: BLE001
        pass
    return dict(host=socket.gethostname(), pid=os.getpid(), gpus={k: v for k, v in gpus.items() if v not in (None, "")},
                code=code_state(), cluster_id=(getattr(job, "params", {}) or {}).get("cluster_id") if job is not None else None)


def verify_and_record(project) -> dict:
    """verify(), then the result recorded (audit.verified) and the head anchored: a verification on request."""
    v = verify(project)
    record(project, "audit.verified", None, ok=v["ok"], entries=v["entries"], head=v["head"],
           problems=v["problems"][:20], anchors=v.get("anchors"))
    anchor(project, why="verified")
    return v


# ---------------------------------------------------------------------------------------------- command line
def cli(argv) -> int:
    """celeris audit ROOT [--verify] [--job J] [--action A] [--user U] [--since D] [--export FILE] [--format json|csv]
                          [--hash] [--check] [--integrity]
    celeris finalise ROOT JOB [JOB ...] [--title T] [--sign NAME] [--no-pdf]
    celeris sign ROOT RECORD --meaning authored|reviewed|approved|rejected [--signer NAME] [--comment C]
    (a dashboard password set in CELERIS_WEB_PASSWORD / _FILE is asked for when signing)."""
    import argparse
    from .project import Project
    cmd, rest = argv[0], argv[1:]
    if cmd in ("finalise", "finalize"):
        ap = argparse.ArgumentParser(prog="celeris finalise", description="freeze a job report as a signed record")
        ap.add_argument("root")
        ap.add_argument("jobs", nargs="+")
        ap.add_argument("--title", default="")
        ap.add_argument("--sign", default=None, help="sign as its author (your name)")
        ap.add_argument("--comment", default="")
        ap.add_argument("--no-pdf", action="store_true")
        a = ap.parse_args(rest)
        from . import records
        prj = Project(os.path.abspath(a.root))
        pw = _ask_password() if a.sign else None
        rec = records.finalise(prj, [int(j) if j.isdigit() else j for j in a.jobs], title=a.title, signer=a.sign,
                               password=pw, comment=a.comment, pdf=not a.no_pdf)
        print(f"record {rec['id']}: {rec['path']} ({rec['status']}; manifest {rec['manifest_sha256']})")
        return 0
    if cmd == "sign":
        ap = argparse.ArgumentParser(prog="celeris sign", description="sign a finalised record")
        ap.add_argument("root")
        ap.add_argument("record", type=int)
        ap.add_argument("--meaning", required=True, choices=("authored", "reviewed", "approved", "rejected"))
        ap.add_argument("--signer", default=None, help="your name (default: this OS account)")
        ap.add_argument("--comment", default="")
        a = ap.parse_args(rest)
        from . import records
        prj = Project(os.path.abspath(a.root))
        rec = records.sign(prj, a.record, a.signer or os_user(), a.meaning, password=_ask_password(), comment=a.comment)
        s = rec["signatures"][-1]
        print(f"record {rec['id']} signed: {s['signer']} {s['meaning']} {s['utc']} ({s['auth']['method']}"
              f"{'' if s['auth']['authenticated'] else ', UNAUTHENTICATED'}); status {rec['status']}")
        return 0
    ap = argparse.ArgumentParser(prog="celeris audit", description="a project's audit trail (docs/audit-trail.md)")
    ap.add_argument("root")
    ap.add_argument("--verify", action="store_true", help="walk the chain (exit 1 on a problem)")
    ap.add_argument("--job", default=None)
    ap.add_argument("--action", default=None, help="an action, or a prefix ending in '.' (job.)")
    ap.add_argument("--user", default=None)
    ap.add_argument("--since", default=None)
    ap.add_argument("--until", default=None)
    ap.add_argument("--limit", type=int, default=None, help="the newest N entries")
    ap.add_argument("--export", default=None, help="write the trail (with its verification) to this file")
    ap.add_argument("--format", default="json", choices=("json", "csv"))
    ap.add_argument("--integrity", action="store_true", help="the checksums' state")
    ap.add_argument("--hash", action="store_true", help="compute the pending checksums now")
    ap.add_argument("--check", action="store_true", help="read the files of record again and compare")
    a = ap.parse_args(rest)
    prj = Project(os.path.abspath(a.root))
    job = None if a.job is None else prj.job(int(a.job) if str(a.job).isdigit() else a.job).id
    code = 0
    if a.hash or a.check or a.integrity:
        from . import integrity
        if a.hash:
            r = integrity.hash_pending(prj, log=print)
            print(f"hashed {r['hashed']} files ({r['bytes'] / 1e9:.2f} GB); {r['left']} pending, {r['missing']} missing, "
                  f"{r['changed']} changed")
        if a.check:
            r = integrity.check(prj, job, log=print)
            print(f"checked {r['checked']}: {r['ok']} ok, {r['mismatch']} mismatch, {r['missing']} missing, "
                  f"{r['pending']} not hashed yet")
            code = 1 if r["mismatch"] or r["missing"] else code
        if a.integrity:
            print(json.dumps(integrity.status(prj, job), indent=1))
    if a.export:
        text, _ = export(prj, a.format, job=job, action=a.action, user=a.user, since=a.since, until=a.until)
        with open(a.export, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"written {a.export}")
    if a.verify:
        v = verify_and_record(prj)
        print(f"chain {'OK' if v['ok'] else 'PROBLEMS'}: {v['entries']} entries, head {v['head']['seq']} "
              f"{v['head']['hash'][:16]}; anchors checked {v.get('anchors', {}).get('checked', 0)}")
        for p in v["problems"][:50]:
            print(f"  entry {p['seq']}: {p['problem']}")
        for b in v.get("anchors", {}).get("bad", [])[:50]:
            print(f"  {b['source']} (entry {b['seq']}): {b['problem']}")
        code = 0 if v["ok"] and not code else 1
    if not (a.verify or a.export or a.hash or a.check or a.integrity):
        rows = entries(prj, job=job, action=a.action, user=a.user, since=a.since, until=a.until,
                       limit=a.limit, newest_first=bool(a.limit))
        if a.limit:
            rows = rows[::-1]
        for e in rows:
            w = e["actor"]
            who = w.get("user", "") + (f" ({w['login']})" if w.get("login") else "") + f" via {w.get('frontend', '?')}" + (
                f" [{w['agent'].get('name', 'agent')}]" if w.get("agent") else "")
            d = canon(e["details"])
            print(f"{e['seq']:>6} {e['utc'][:19]}Z {e['action']:<24} {('job ' + str(e['job_id'])) if e['job_id'] else '':<8} "
                  f"{who:<32} {d[:160]}")
    return code


def _ask_password():
    """The dashboard password, asked on the terminal when one is set (signing re-authenticates); None otherwise."""
    try:
        from .webapp import web_password
        if not web_password(None):
            return None
    except Exception:                                   # noqa: BLE001
        return None
    import getpass as gp
    return gp.getpass("Dashboard password (to sign): ")
