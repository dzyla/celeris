# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Frozen records and sign-off (docs/audit-trail.md "Finalised records"): a job report (jobreport.py) written once,
with a manifest of everything it describes, made read-only and recorded in the audit trail; electronic signatures
on it; a second person's review.

    records/R0001_<job name>/
        report.html          the job report (jobreport.render_html) with a sign-off / manifest block
        report.pdf           the same, printed (when a headless Chromium is there: jobreport.render_pdf)
        manifest.json        the jobs (parameters' and summary's SHA-256), every result file with its SHA-256, the input
                             files' recorded checksums, the report files' SHA-256, the audit chain's head and its check
        signatures/NNN.json  one per signature: signer, meaning, time, how it was authenticated, the manifest's SHA-256
        signoff.html         the sign-off sheet: the manifest's SHA-256 and every signature (made again per signature;
                             the report and manifest never change)

The catalog's `records` row holds the manifest's SHA-256 and status: final -> reviewed -> approved (or rejected);
superseded as soon as any of its jobs changes (audit.append: settings, status, threshold, deletion, a changed result
file ...). A superseded record keeps its files: finalise the job again for a new one.

Signatures: meaning authored / reviewed / approved / rejected. Authentication: the dashboard password typed again
("dashboard_password") - the only authenticated signature; without a dashboard password, a signer whose name is the OS
account the process runs as is recorded as "os_account" and any other as "none", both unauthenticated (no credential
is checked: any program of the account, an MCP client too, could sign so). A reviewer or approver must be another
person than every author (by name: with one shared dashboard password and one OS account for the dashboard, names are
what tell people apart - a procedural control, stated on the sheet).
"""
from __future__ import annotations

import hashlib
import hmac
import html
import json
import os
import shutil
import stat
import time

from . import audit, integrity

MEANINGS = ("authored", "reviewed", "approved", "rejected")
SIG_NOTE = ("An electronic signature here is the signer's name, the meaning of the signature and its time, bound to the "
            "record's manifest by SHA-256 and written to the project's audit trail. Records made with Celeris are "
            "designed to support data-integrity practice; they are not by themselves compliant with any regulation "
            "(that needs the organisation's validation, procedures and access control).")


def _sha_file(p: str) -> str:
    return integrity.sha256_file(p)


def _canon_sha(obj) -> str:
    return hashlib.sha256(audit.canon(obj).encode()).hexdigest()


def _norm(name: str) -> str:
    return " ".join(str(name or "").split()).casefold()


def _read_only(path: str):
    """Files 0444, folders 0555 (a protection against accidents, not against the account that owns them: keep
    records on WORM or backed-up storage too)."""
    for d, dirs, files in os.walk(path):
        for f in files:
            os.chmod(os.path.join(d, f), stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        os.chmod(d, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)


def _writable_dir(path: str):
    os.chmod(path, stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)


_lock = __import__("threading").Lock()


class _record_lock:
    """This process's lock and an flock on records/.lock: signatures written one at a time."""

    def __init__(self, project):
        self.path = os.path.join(project.root, "records", ".lock")

    def __enter__(self):
        _lock.acquire()
        self.fd = None
        try:
            from . import flocks as fcntl
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
            fcntl.flock(self.fd, fcntl.LOCK_EX)
        except BaseException:                           # (records/ not writable, no flock: every later sign() of
            if self.fd is not None:                     # this process waited for ever on the process lock)
                os.close(self.fd)
            _lock.release()
            raise
        return self

    def __exit__(self, *a):
        if self.fd is not None:
            os.close(self.fd)
        _lock.release()


# ---------------------------------------------------------------------------------------------- authentication
def authenticate(signer: str, password: str | None = None, dashboard_password: str | None = None,
                 login: str | None = None, user: dict | None = None) -> dict:
    """{method, authenticated, detail}: project_user (a project with users, users.py: the signer is the logged-in user
    and typed their own password again; authenticated), dashboard_password (the password typed again matches the
    dashboard's: the dashboard passes its own, other front ends read CELERIS_WEB_PASSWORD / _FILE; authenticated),
    os_account (no dashboard password, the signer is the OS account this process runs as - the API, CLI or MCP server,
    never a dashboard request; not authenticated: no credential was checked), or none (not authenticated)."""
    if user is not None:
        from . import users
        if not users.check_password(user, password or ""):
            time.sleep(1.0)
            raise PermissionError("wrong password: not signed (a signature asks for your own project password)")
        return dict(method="project_user", authenticated=True, user_id=user["id"],
                    detail=f"{user['name']} (project user {user['id']}, logged in) entered their own project password "
                           "again for this signature")
    if dashboard_password is None:
        try:
            from .webapp import web_password
            dashboard_password = web_password(None)
        except Exception:                               # noqa: BLE001 - no password file readable
            dashboard_password = ""
    if dashboard_password:
        if password is None:
            raise PermissionError("signing needs the dashboard password typed again")
        if not hmac.compare_digest(str(password).encode(), dashboard_password.encode()):
            time.sleep(1.0)
            raise PermissionError("wrong password: not signed")
        return dict(method="dashboard_password", authenticated=True,
                    detail="the dashboard password was entered again for this signature"
                           + (f" (session login {login})" if login else ""))
    if audit.actor().get("frontend") == "dashboard":    # (a browser on this machine is not this account: any local
        return dict(method="none", authenticated=False,  # user can reach a dashboard without a password)
                    detail="unauthenticated: the dashboard has no password, so nothing identifies who signed")
    if _norm(signer) == _norm(audit.os_user()):
        # the name matches the account, but nothing checked who typed it: any program of the account (an MCP client
        # too) can sign so - recorded as os_account, not authenticated
        return dict(method="os_account", authenticated=False,
                    detail=f"unauthenticated: signed under the name of the OS account {audit.os_user()} by a process "
                           "of that account; no credential was checked (a dashboard password authenticates signatures)")
    return dict(method="none", authenticated=False,
                detail="unauthenticated: no dashboard password is set and the signer is not this OS account")


# ---------------------------------------------------------------------------------------------- finalise
def _job_entry(project, j) -> dict:
    s = project.summary_of(j)
    params = {k: v for k, v in j.params.items() if k not in ("run_pid", "run_host", "run_proc")}
    return dict(id=j.id, name=j.name, type=j.type, status=j.status, params_sha256=_canon_sha(params),
                summary_sha256=_canon_sha(s), inputs=list(j.inputs))


def _signoff_block(manifest: dict, msha: str | None, signatures: list[dict], status: str = "final") -> str:
    e = html.escape
    jobs = ", ".join(f"{x['name']} ({x['type']})" for x in manifest["jobs"])
    rows = "".join(f"<tr><td>{e(s['meaning'])}</td><td>{e(s['signer'])}</td><td>{e(s['utc'])}</td>"
                   f"<td>{e(s['auth']['method'])}{'' if s['auth']['authenticated'] else ' (UNAUTHENTICATED)'}</td>"
                   f"<td>{e(s.get('comment') or '')}</td></tr>" for s in signatures) or \
        '<tr><td colspan="5">No signature yet: the record is signed on its sign-off sheet (signoff.html).</td></tr>'
    h = manifest["audit"]
    return f"""<section class="signoff" style="margin:28px 0 8px;padding:14px 16px;border:1.5px solid #555;border-radius:6px;
page-break-inside:avoid;font-size:12px"><h2 style="margin:0 0 6px;font-size:15px">Record and sign-off</h2>
<p style="margin:2px 0">Record <b>{e(manifest['record'])}</b>, frozen {e(manifest['created_utc'])} (UTC) by {e(manifest['by'].get('user', ''))}
{('(' + e(manifest['by'].get('login')) + ')') if manifest['by'].get('login') else ''} · status <b>{e(status)}</b></p>
<p style="margin:2px 0">Jobs: {e(jobs)}</p>
<p style="margin:2px 0">Manifest: {len(manifest['files'])} result files and {len(manifest['inputs'])} input files with their SHA-256 in
manifest.json{(' · SHA-256 of manifest.json <code>' + e(msha) + '</code>') if msha else ''}</p>
<p style="margin:2px 0">Audit trail head when frozen: entry {h['seq']} <code>{e(h['hash'])}</code> · chain
{'verified' if h.get('verified') else 'NOT verified: ' + e('; '.join(h.get('problems') or []))}</p>
<table style="border-collapse:collapse;margin-top:8px;width:100%" border="1" cellpadding="4"><tr><th>Meaning</th><th>Signer</th>
<th>Time (UTC)</th><th>Authentication</th><th>Comment</th></tr>{rows}</table>
<p style="margin:8px 0 0;color:#555">{e(SIG_NOTE)}</p></section>"""


def _insert_block(page: str, block: str) -> str:
    for tag in ("</main>", "</body>"):
        i = page.rfind(tag)
        if i >= 0:
            return page[:i] + block + page[i:]
    return page + block


def finalise(project, jobs, title: str = "", signer: str | None = None, password: str | None = None,
             comment: str = "", pdf: bool = True, options: dict | None = None, dashboard_password: str | None = None,
             login: str | None = None, user: dict | None = None) -> dict:
    """Freeze a report of these finished (or ended) jobs: report.html (+ report.pdf), manifest.json, read-only, in
    records/; recorded (record.finalised). signer: sign it as its author at once (sign()); user: the project user
    who signs (their own password). Returns the record."""
    from . import jobreport
    if user is not None and signer:
        signer = user["name"]
    ids = list(jobs) if isinstance(jobs, (list, tuple)) else [jobs]
    js = [project.job(i) for i in ids]
    if project.remote:
        raise RuntimeError("records are made on the dashboard's machine, not on a cluster node")
    for j in js:
        if j.status not in ("finished", "failed", "cancelled"):
            raise ValueError(f"{j.name} is {j.status}: only a job that has ended can be finalised")
        if project.is_running(j):
            raise ValueError(f"{j.name} is running")
    auth = authenticate(signer, password, dashboard_password, login, user=user) if signer else None
    title = title or f"Report of {', '.join(j.name for j in js)}"
    ver = audit.verify(project)
    for j in js:                                   # what changed since the results were hashed: entered first (it
        integrity.register_outputs(project, j, expected=False)   # supersedes earlier records, not this one)
    with project._db() as c:
        c.execute("BEGIN IMMEDIATE")
        rid = (c.execute("SELECT MAX(id) FROM records").fetchone()[0] or 0) + 1
        c.execute("INSERT INTO records (id, created, path, title, status) VALUES (?,?,?,?,?)",
                  (rid, time.time(), "", title, "making"))
        c.executemany("INSERT OR IGNORE INTO record_jobs VALUES (?,?)", [(rid, j.id) for j in js])  # (from now on
        #                       a change to one of its jobs supersedes it, also while it is made; then the snapshot)
    name = f"R{rid:04d}_{js[0].name}" + (f"_{len(js)}jobs" if len(js) > 1 else "")
    d = os.path.join(project.root, "records", name)
    try:
        js = [project.job(j.id) for j in js]
        snap = [_job_entry(project, j) for j in js]
        files, inputs = [], []                     # the results: hashed now (an explicit action: the user waits)
        for j in js:
            for p in integrity.output_files(project, j):
                try:
                    files.append(dict(job=j.id, path=integrity._key(project, p), size=os.path.getsize(p),
                                      sha256=_sha_file(p)))
                except OSError as e:
                    files.append(dict(job=j.id, path=integrity._key(project, p), error=str(e)))
            inputs += [dict(job=f["job"], path=f["path"], kind=f["kind"], size=f["size"], sha256=f["sha256"],
                            status=f["status"]) for f in integrity.files(project, j, role="input", limit=None)]
        os.makedirs(os.path.join(d, "signatures"))
        h = audit.head(project)
        manifest = dict(
            version=1, record=name, record_id=rid, title=title,
            created_utc=audit.utc(audit.now_us()), by=audit.actor(), project=project.root,
            jobs=snap, files=files, inputs=inputs,
            audit=dict(seq=h["seq"], hash=h["hash"], verified=ver["ok"], entries=ver["entries"],
                       problems=[f"{p['seq']}: {p['problem']}" for p in ver["problems"][:10]]
                       + [f"{b['source']}: {b['problem']}" for b in ver.get("anchors", {}).get("bad", [])[:10]]),
            code=audit.code_state(), report={})
        datas = [jobreport.build(project, j.id, jobreport.Options.of(project, options or {})) for j in js]
        page = jobreport.render_html(datas, jobreport.Pictures(project))
        page = _insert_block(page, _signoff_block(manifest, None, []))
        with open(os.path.join(d, "report.html"), "w", encoding="utf-8") as f:
            f.write(page)
        manifest["report"]["report.html"] = _sha_file(os.path.join(d, "report.html"))
        if pdf:
            try:
                jobreport.render_pdf(page, os.path.join(d, "report.pdf"))
                manifest["report"]["report.pdf"] = _sha_file(os.path.join(d, "report.pdf"))
            except Exception as e:                      # noqa: BLE001 - no Chromium: the HTML prints the same pages
                manifest["report"]["pdf_note"] = f"no PDF ({type(e).__name__}): print report.html to PDF"
        text = json.dumps(manifest, indent=1, sort_keys=True, default=str)
        with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8", newline="\n") as f:    # (the bytes hashed below)
            f.write(text)
        msha = hashlib.sha256(text.encode()).hexdigest()
        _write_sheet(d, manifest, msha, [], "final")
    except BaseException:
        shutil.rmtree(d, ignore_errors=True)
        with project._db() as c:
            c.execute("DELETE FROM records WHERE id=?", (rid,))
            c.execute("DELETE FROM record_jobs WHERE record_id=?", (rid,))
        raise
    with project._db() as c:
        c.execute("BEGIN IMMEDIATE")
        st = c.execute("SELECT status FROM records WHERE id=?", (rid,)).fetchone()[0]
        moved = [x["name"] for x, j in zip(manifest["jobs"], js) if _job_entry(project, project.job(j.id)) != x]
        c.execute("UPDATE records SET path=?, manifest_sha256=?, audit_seq=?, audit_hash=?, status=? WHERE id=?",
                  (project.rel(d), msha, h["seq"], h["hash"], "superseded" if st == "superseded" or moved else "final",
                   rid))
        if moved and st != "superseded":           # changed while the record was made (and nothing superseded it)
            c.execute("UPDATE records SET superseded=? WHERE id=?", (audit.canon(dict(
                seq=None, action="changed while it was being finalised", jobs=moved, utc=audit.utc(audit.now_us()))), rid))
        audit.append(c, "record.finalised", js[0].id, dict(
            record=rid, path=project.rel(d), jobs=[j.id for j in js], manifest_sha256=msha, files=len(files),
            inputs=len(inputs), audit_head=dict(seq=h["seq"], hash=h["hash"]), chain_ok=ver["ok"],
            report=manifest["report"]))
    _read_only(d)
    audit.anchor(project, why=f"record {rid}")
    if signer:
        sign(project, rid, signer, "authored", password=password, comment=comment, auth=auth, login=login, user=user)
    return get(project, rid)


def _write_sheet(d: str, manifest: dict, msha: str, sigs: list[dict], status: str):
    page = ("<!doctype html><html><head><meta charset='utf-8'><title>Sign-off " + html.escape(manifest["record"])
            + "</title></head><body style='font-family:system-ui,sans-serif;max-width:900px;margin:24px auto;color:#111'>"
            + _signoff_block(manifest, msha, sigs, status) + "</body></html>")
    p = os.path.join(d, "signoff.html")
    if os.path.exists(p):
        os.chmod(p, stat.S_IRUSR | stat.S_IWUSR)
    with open(p, "w", encoding="utf-8") as f:
        f.write(page)


# ---------------------------------------------------------------------------------------------- reading
def _sigs(c, rid: int) -> list[dict]:
    out = []
    for r in c.execute("SELECT id, t, signer, meaning, method, authenticated, actor, comment, manifest_sha256, sha256 "
                       "FROM signatures WHERE record_id=? ORDER BY id", (rid,)):
        out.append(dict(id=r[0], utc=audit.utc(r[1]), signer=r[2], meaning=r[3],
                        auth=dict(method=r[4], authenticated=bool(r[5])), actor=json.loads(r[6] or "{}"),
                        comment=r[7] or "", manifest_sha256=r[8], sha256=r[9]))
    return out


def get(project, rid: int) -> dict:
    with project._db() as c:
        r = c.execute("SELECT id, created, path, title, manifest_sha256, audit_seq, audit_hash, status, review, superseded "
                      "FROM records WHERE id=?", (int(rid),)).fetchone()
        if r is None:
            raise KeyError(f"no record {rid}")
        jobs = [x[0] for x in c.execute("SELECT job_id FROM record_jobs WHERE record_id=? ORDER BY job_id", (int(rid),))]
        sigs = _sigs(c, int(rid))
    return dict(id=r[0], created=r[1], path=r[2], title=r[3], manifest_sha256=r[4], audit_head=dict(seq=r[5], hash=r[6]),
                status=r[7], review=json.loads(r[8]) if r[8] else None, superseded=json.loads(r[9]) if r[9] else None,
                jobs=jobs, signatures=sigs,
                files=sorted(os.listdir(project.abs(r[2]))) if r[2] and os.path.isdir(project.abs(r[2])) else [])


def list_records(project, job=None) -> list[dict]:
    with project._db() as c:
        if job is None:
            ids = [x[0] for x in c.execute("SELECT id FROM records WHERE status != 'making' ORDER BY id")]
        else:
            ids = [x[0] for x in c.execute("SELECT r.id FROM records r JOIN record_jobs j ON j.record_id=r.id WHERE "
                                           "j.job_id=? AND r.status != 'making' ORDER BY r.id", (project.job(job).id,))]
    return [get(project, i) for i in ids]


# ---------------------------------------------------------------------------------------------- signing, review
def sign(project, rid: int, signer: str, meaning: str, password: str | None = None, comment: str = "",
         auth: dict | None = None, dashboard_password: str | None = None, login: str | None = None,
         user: dict | None = None) -> dict:
    """An electronic signature on a record: signer's name, meaning (authored / reviewed / approved / rejected), time,
    how it was authenticated (authenticate()); written as signatures/NNN.json in the record, a row, an audit entry
    (record.signed), and the sign-off sheet made again. A reviewer / approver must not be an author of it; approved
    needs a review first; a superseded record takes no signature. user: a project user (users.py) signs as
    themselves - their name whatever was typed, their own password, and the author / reviewer rule by user id too."""
    meaning = str(meaning).strip().lower()
    if meaning not in MEANINGS:
        raise ValueError(f"meaning must be one of {', '.join(MEANINGS)}")
    if user is not None:
        signer = user["name"]
    signer = " ".join(str(signer or "").split())
    if not signer:
        raise ValueError("the signer's name is needed")
    rec = get(project, rid)
    if rec["status"] == "making":
        raise ValueError(f"record {rid} is still being made: sign it when it is finished")
    if rec["status"] == "superseded":
        raise ValueError(f"record {rid} is superseded (a job of it changed after it was finalised): finalise the job "
                         "again and sign the new record")
    authors = {_norm(s["signer"]) for s in rec["signatures"] if s["meaning"] == "authored"}
    if meaning in ("reviewed", "approved", "rejected") and _norm(signer) in authors:
        raise ValueError(f"{signer} authored record {rid}: a review or approval must come from another person")
    if meaning == "approved" and not any(s["meaning"] == "reviewed" for s in rec["signatures"]):
        raise ValueError(f"record {rid} has no review yet: it is reviewed before it is approved")
    if meaning == "approved" and rec["status"] == "rejected":
        raise ValueError(f"record {rid} was rejected in review: finalise the job again for a new record")
    if any(_norm(s["signer"]) == _norm(signer) and s["meaning"] == meaning for s in rec["signatures"]):
        raise ValueError(f"{signer} has already signed record {rid} as {meaning}")
    uid = (user or {}).get("id")
    if uid:                                          # (by user id too: two people of one name are two people)
        _ids_check(rec["signatures"], uid, signer, meaning, rid)
    if auth is None:
        auth = authenticate(signer, password, dashboard_password, login, user=user)
    d = project.abs(rec["path"])
    who = audit.actor()
    if uid:
        who = dict(who, login=user["name"], login_id=uid)
    t = audit.now_us()
    body = dict(record=rid, record_path=rec["path"], manifest_sha256=rec["manifest_sha256"], signer=signer,
                meaning=meaning, utc=audit.utc(t), comment=comment or "", auth=dict(method=auth["method"],
                authenticated=auth["authenticated"], detail=auth["detail"]), actor=who)
    if uid:
        body["signer_id"] = uid
    ssha = _canon_sha(body)
    with project._db() as c:
        c.execute("BEGIN IMMEDIATE")
        cur = c.execute("SELECT status FROM records WHERE id=?", (rid,)).fetchone()[0]
        if cur == "superseded":
            raise ValueError(f"record {rid} was superseded just now")
        if cur == "making" or not rec["manifest_sha256"]:
            raise ValueError(f"record {rid} is still being made: sign it when it is finished")
        rows = c.execute("SELECT signer, meaning, actor FROM signatures WHERE record_id=?", (rid,)).fetchall()
        now = [(x[0], x[1]) for x in rows]
        if uid:                                      # (again under the write lock: two at once)
            _ids_check([dict(signer=x[0], meaning=x[1], actor=json.loads(x[2] or "{}")) for x in rows], uid, signer,
                       meaning, rid)
        if any(_norm(s) == _norm(signer) and m == meaning for s, m in now):     # (checked again under the write
            raise ValueError(f"{signer} has already signed record {rid} as {meaning}")   # lock: two at once)
        if meaning in ("reviewed", "approved", "rejected") and _norm(signer) in {_norm(s) for s, m in now
                                                                                 if m == "authored"}:
            raise ValueError(f"{signer} authored record {rid}: a review or approval must come from another person")
        if meaning == "authored" and _norm(signer) in {_norm(s) for s, m in now if m != "authored"}:
            raise ValueError(f"{signer} reviewed or approved record {rid}: they cannot also be its author")
        if meaning == "approved" and (cur == "rejected" or not any(m == "reviewed" for _, m in now)):
            raise ValueError(f"record {rid} is not reviewed (or was rejected): not approved")
        n = c.execute("INSERT INTO signatures (record_id, t, signer, meaning, method, authenticated, actor, comment, "
                      "manifest_sha256, sha256) VALUES (?,?,?,?,?,?,?,?,?,?)",
                      (rid, t, signer, meaning, auth["method"], int(auth["authenticated"]), audit.canon(who), comment,
                       rec["manifest_sha256"], ssha)).lastrowid
        rank = dict(final=0, reviewed=1, approved=2)
        new = "rejected" if meaning == "rejected" else meaning if meaning in rank and cur in rank and \
            rank[meaning] > rank[cur] else cur
        if new != cur:
            c.execute("UPDATE records SET status=? WHERE id=?", (new, rid))
        audit.append(c, "record.signed", rec["jobs"][0] if rec["jobs"] else None, dict(
            record=rid, signature=n, signer=signer, meaning=meaning, method=auth["method"],
            authenticated=auth["authenticated"], manifest_sha256=rec["manifest_sha256"], sha256=ssha, comment=comment,
            **({"signer_id": uid} if uid else {})))
    with _record_lock(project):                     # (one writer of a record's files at a time, in any process:
        _write_signature(project, rid, d, n, body, ssha)   # the sheet from the catalog as it is then)
    audit.anchor(project, why=f"signature on record {rid}")
    return get(project, rid)


def _ids_check(sigs: list[dict], uid: str, signer: str, meaning: str, rid: int):
    """The author / reviewer rules by project user id (signatures' actor login_id)."""
    def ids(pred):
        return {(s.get("actor") or {}).get("login_id") for s in sigs if pred(s["meaning"])} - {None}
    if meaning in ("reviewed", "approved", "rejected") and uid in ids(lambda m: m == "authored"):
        raise ValueError(f"{signer} authored record {rid}: a review or approval must come from another person")
    if meaning == "authored" and uid in ids(lambda m: m != "authored"):
        raise ValueError(f"{signer} reviewed or approved record {rid}: they cannot also be its author")
    if uid in ids(lambda m: m == meaning):
        raise ValueError(f"{signer} has already signed record {rid} as {meaning}")


def _write_signature(project, rid, d, n, body, ssha):
    _writable_dir(d)
    try:
        sd = os.path.join(d, "signatures")
        _writable_dir(sd)
        with open(os.path.join(sd, f"{n:03d}.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump(dict(body, sha256=ssha), f, indent=1, sort_keys=True)
        with open(os.path.join(d, "manifest.json"), encoding="utf-8") as f:
            manifest = json.load(f)
        now = get(project, rid)
        _write_sheet(d, manifest, now["manifest_sha256"], now["signatures"], now["status"])
    finally:
        _read_only(d)


def request_review(project, rid: int, reviewer: str, note: str = "") -> dict:
    """Ask another person to review a record (shown on the Audit page as waiting for them); recorded."""
    rec = get(project, rid)
    if rec["status"] == "superseded":
        raise ValueError(f"record {rid} is superseded")
    reviewer = " ".join(str(reviewer or "").split())
    if not reviewer:
        raise ValueError("whom to ask: a reviewer's name")
    if _norm(reviewer) in {_norm(s["signer"]) for s in rec["signatures"] if s["meaning"] == "authored"}:
        raise ValueError(f"{reviewer} authored record {rid}: ask another person")
    rv = dict(reviewer=reviewer, note=note, asked_by=audit.actor(), utc=audit.utc(audit.now_us()))
    with project._db() as c:
        c.execute("UPDATE records SET review=? WHERE id=?", (audit.canon(rv), rid))
        audit.append(c, "record.review_requested", rec["jobs"][0] if rec["jobs"] else None,
                     dict(record=rid, reviewer=reviewer, note=note))
    return get(project, rid)


def verify_record(project, rid: int) -> dict:
    """The record against its manifest and the project now: the manifest's SHA-256 (catalog row), the report files',
    each signature's, each result file's (changed / missing since it was frozen), and the audit head it holds still in
    the chain. {ok, problems: [...]}."""
    rec = get(project, rid)
    d = project.abs(rec["path"])
    problems = []
    try:
        with open(os.path.join(d, "manifest.json"), "rb") as f:
            raw = f.read()
        manifest = json.loads(raw)
    except (OSError, ValueError) as e:
        return dict(ok=False, record=rid, status=rec["status"], problems=[f"manifest.json unreadable: {e}"])
    msha = hashlib.sha256(raw).hexdigest()
    if msha != rec["manifest_sha256"]:
        problems.append("manifest.json was changed (its SHA-256 differs from the one recorded)")
    # the chain's own copy of the manifest's hash: the catalog row and the files can be rewritten together, the chain
    # not without verify() seeing it
    fin = [e for e in audit.entries(project, action="record.finalised") if e["details"].get("record") == rid]
    if not fin:
        problems.append("the audit trail has no record.finalised entry for it")
    elif fin[-1]["details"].get("manifest_sha256") != msha:
        problems.append("manifest.json is not the one the audit trail recorded when the record was made")
    ev = {e["action"] for e in audit.entries(project, action="record.") if e["details"].get("record") == rid}
    sigs = [x["meaning"] for x in rec["signatures"]]
    want = "superseded" if "record.superseded" in ev or rec["superseded"] else "rejected" if "rejected" in sigs else \
        "approved" if "approved" in sigs else "reviewed" if "reviewed" in sigs else "final"
    if rec["status"] != want:
        problems.append(f"its status {rec['status']} does not follow from its signatures and the audit trail ({want})")
    for name, sha in (manifest.get("report") or {}).items():
        if name.endswith((".html", ".pdf")):
            p = os.path.join(d, name)
            if not os.path.exists(p) or _sha_file(p) != sha:
                problems.append(f"{name} was changed or removed")
    # each signature three times: its row, its file in the record, its audit entry - they must agree
    logged = {e["details"].get("sha256"): e for e in audit.entries(project, action="record.signed")
              if e["details"].get("record") == rid}
    for s in rec["signatures"]:
        p = os.path.join(d, "signatures", f"{s['id']:03d}.json")
        try:
            with open(p, encoding="utf-8") as f:
                body = json.load(f)
            sha = body.pop("sha256", None)
            auth = body.get("auth") or {}
            if sha != s["sha256"] or _canon_sha(body) != sha:
                problems.append(f"signature {s['id']} ({s['signer']}, {s['meaning']}) does not match its hash")
            elif (body.get("signer"), body.get("meaning"), auth.get("method"), bool(auth.get("authenticated")),
                  body.get("comment") or "", body.get("manifest_sha256"), body.get("utc"), body.get("actor")) != (
                    s["signer"], s["meaning"], s["auth"]["method"], s["auth"]["authenticated"], s["comment"],
                    s["manifest_sha256"], s["utc"], s["actor"]):
                problems.append(f"signature {s['id']}: the catalog's row differs from its file")
            if body.get("manifest_sha256") != msha:
                problems.append(f"signature {s['id']} ({s['signer']}) was made on another manifest")
        except (OSError, ValueError):
            problems.append(f"signature {s['id']} ({s['signer']}) file missing or unreadable")
        e = logged.pop(s["sha256"], None)
        if e is None:
            problems.append(f"signature {s['id']} ({s['signer']}, {s['meaning']}) has no record.signed entry in the "
                            "audit trail")
        elif (e["details"].get("signer"), e["details"].get("meaning"), e["details"].get("method"),
              bool(e["details"].get("authenticated"))) != (s["signer"], s["meaning"], s["auth"]["method"],
                                                           s["auth"]["authenticated"]):
            problems.append(f"signature {s['id']}: the catalog's row differs from its audit entry {e['seq']}")
    for e in logged.values():
        problems.append(f"the signature of audit entry {e['seq']} ({e['details'].get('signer')}, "
                        f"{e['details'].get('meaning')}) is missing from the catalog")
    try:
        known = {f"{s['id']:03d}.json" for s in rec["signatures"]}
        extra = sorted(n for n in os.listdir(os.path.join(d, "signatures")) if n.endswith(".json") and n not in known)
        if extra:
            problems.append(f"signature files without a catalog row: {', '.join(extra)}")
    except OSError:
        pass
    for jj in manifest.get("jobs") or []:          # the job's summary since (Celeris rewrites it only through its own
        try:                                        # code; a change after the record is listed)
            if _canon_sha(project.summary_of(jj["id"])) != jj.get("summary_sha256"):
                problems.append(f"{jj['name']}'s summary changed since the record was frozen")
        except KeyError:
            problems.append(f"{jj['name']} is no longer in the project")
    inputs_bad = []                                 # the inputs' recorded checksums now (not read again: movies)
    with project._db() as c:
        for f in manifest.get("inputs") or []:
            r = c.execute("SELECT status, sha256 FROM files WHERE path=? AND job_id IS ? AND role='input'",
                          (f["path"], f.get("job"))).fetchone()
            if r is None or r[0] in ("mismatch", "missing", "purged", "trashed") or \
                    (f.get("sha256") and r[1] and r[1] != f["sha256"]):
                inputs_bad.append(dict(path=f["path"], status=r[0] if r else "no longer registered"))
    if inputs_bad:
        problems.append(f"{len(inputs_bad)} input file(s) changed, missing or moved since the record was frozen")
    since = []                                       # parameters written since (bookkeeping too: listed, not a problem;
    for jj in manifest.get("jobs") or []:            # a change of record supersedes the record by itself)
        try:
            if _job_entry(project, project.job(jj["id"]))["params_sha256"] != jj.get("params_sha256"):
                since.append(f"{jj['name']}'s parameters were written since (see its audit entries)")
        except KeyError:
            pass
    changed = []
    for f in manifest.get("files") or []:
        if "sha256" not in f:
            continue
        p = project.abs(f["path"])
        if not os.path.exists(p):
            changed.append(dict(path=f["path"], problem="missing"))
        elif os.path.getsize(p) != f["size"] or _sha_file(p) != f["sha256"]:
            changed.append(dict(path=f["path"], problem="changed"))
    if changed:
        problems.append(f"{len(changed)} result file(s) changed or missing since the record was frozen")
    with project._db() as c:
        r = c.execute("SELECT hash FROM audit WHERE seq=?", (manifest["audit"]["seq"],)).fetchone()
    if manifest["audit"]["seq"] and (r is None or r[0] != manifest["audit"]["hash"]):
        problems.append("the audit chain no longer holds the head this record was frozen at")
    return dict(ok=not problems, record=rid, status=rec["status"], problems=problems, files_changed=changed[:200],
                inputs_changed=inputs_bad[:200], notes=since, superseded=rec["superseded"])


def note_report(project, ids, fmt: str, path: str) -> str:
    """A job report written (jobreport.export): recorded (report.exported) with its file's SHA-256. Returns path."""
    try:
        sha = integrity.sha256_file(path) if os.path.isfile(path) else None
    except OSError:
        sha = None
    jobs = [project.job(i) for i in ids]
    audit.record(project, "report.exported", jobs[0] if jobs else None, jobs=[j.id for j in jobs], format=fmt,
                 path=integrity._key(project, path), sha256=sha)
    return path
