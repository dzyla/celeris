# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""`celeris jobs PROJECT` and `celeris job PROJECT N`: what was run in a project, read in a terminal.

Both only read: the catalog is opened read-only (no schema check, no audit entry, no map sync, no entry in the user's
project list) and the job folders are only listed, so a project a dashboard is running can be looked at.
"""
import argparse
import dataclasses
import json
import os
import shutil
import sqlite3
import time

HISTORY_BAD = ("failed", "cancelled")
MAIN_RESULTS = (".mrc", ".star", ".cs", ".csg", ".pdb", ".cif", ".mrcs", ".json", ".csv", ".png")


def _query(con, q: str) -> list:
    try:
        return con.execute(q).fetchall()
    finally:
        con.close()


def _select(db: str, q: str) -> list:
    """The live catalog through catalogdb's read-only connection (mode=ro: SQLite's locks and change detection kept,
    so a dashboard or job writing meanwhile is seen consistently; never immutable)."""
    from .catalogdb import connect
    return _query(connect(db, readonly=True, timeout=5), q)


class CatalogUnreadable(RuntimeError):
    """Neither a read-only connection nor a backup-API snapshot could read the catalog here."""


def _select_copy(db: str, q: str, why: str = "") -> list:
    """The catalog when a read-only connection to it fails (a WAL catalog whose shared memory cannot be mapped from
    here: a Windows drive seen from WSL, SMB, 9p): a consistent snapshot through SQLite's online backup API from a
    read-only connection (catalogdb.snapshot), read privately. When that cannot open the catalog either, the read is
    refused: a plain copy of the catalog and its WAL is not a consistent snapshot while a writer may commit, and equal
    sizes / times do not show that none did."""
    import tempfile
    from .catalogdb import snapshot
    with tempfile.TemporaryDirectory(prefix="celeris-jobs-") as d:
        dst = os.path.join(d, "project.db")
        try:
            snapshot(db, dst)
        except sqlite3.Error as e:
            raise CatalogUnreadable(f"the catalog {db} cannot be read consistently from here: a read-only connection failed "
                               f"({why or 'no shared memory'}) and so did a snapshot through SQLite's backup API "
                               f"({e}); run the command on the machine whose dashboard serves the project, or where "
                               f"the project's disk is local") from None
        return _query(sqlite3.connect(dst), q)


DASHBOARD_TIMEOUT_S = 5.0
COPY_TRIES = 5                  # _stable_copy: attempts at two byte-identical consecutive copies
COPY_PAUSE_S = 0.3


def _in_wsl() -> bool:
    try:
        with open("/proc/version", encoding="utf-8", errors="replace") as f:
            return "microsoft" in f.read().lower()
    except OSError:
        return False


def owner_live(rec: dict | None) -> bool:
    """catalogdb's liveness of an owner record, read from WSL too: WSL shares the Windows hostname, so a Windows
    dashboard's record looks like this machine's while its pid (a Windows pid) is not visible here - then the
    heartbeat rule (a beat within OWNER_STALE_S) decides, not the pid."""
    from . import catalogdb
    if not rec:
        return False
    if rec.get("host") == catalogdb._host() and _in_wsl() and not catalogdb._alive(rec):
        return time.time() - float(rec.get("beat") or 0) < catalogdb.OWNER_STALE_S
    return catalogdb._owner_live(rec)


def _sha(path: str):
    import hashlib
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _stable_copy(db: str, q: str) -> list:
    """The last resort: the catalog and its WAL copied twice into a private folder, read only when two consecutive
    copies are byte-identical (sha256 of the whole files: a commit or checkpoint during either copy changes the bytes;
    sizes and times are not compared), up to COPY_TRIES copies with a short pause. CatalogUnreadable otherwise."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix="celeris-jobs-") as d:
        prev = None
        for k in range(COPY_TRIES):
            dst = os.path.join(d, f"c{k}")
            os.makedirs(dst)
            for f in ("project.db", "project.db-wal"):
                if os.path.exists(os.path.join(os.path.dirname(db), f)):
                    shutil.copyfile(os.path.join(os.path.dirname(db), f), os.path.join(dst, f))
            cur = (_sha(os.path.join(dst, "project.db")), _sha(os.path.join(dst, "project.db-wal")))
            if prev is not None and cur == prev[0]:
                return _query(sqlite3.connect(os.path.join(dst, "project.db")), q)
            prev = (cur, dst)
            time.sleep(COPY_PAUSE_S)
    raise CatalogUnreadable(f"no two consecutive copies of the catalog and its WAL were identical in {COPY_TRIES} "
                            f"tries (it is being written)")


def _wsl_windows_hosts() -> list:
    """The Windows host's addresses as WSL sees them (the default gateway; resolv.conf's nameserver): a dashboard bound
    to localhost on Windows answers there when WSL's own localhost does not reach it."""
    out = []
    try:
        with open("/proc/net/route") as f:
            for ln in f.read().splitlines()[1:]:
                p = ln.split()
                if len(p) > 2 and p[1] == "00000000":
                    g = int(p[2], 16)
                    out.append(".".join(str((g >> (8 * i)) & 255) for i in range(4)))
    except (OSError, ValueError):
        pass
    try:
        with open("/etc/resolv.conf") as f:
            out += [ln.split()[1] for ln in f if ln.startswith("nameserver") and len(ln.split()) > 1]
    except OSError:
        pass
    return list(dict.fromkeys(x for x in out if x and not x.startswith("127.")))


def _dashboard_bases(url: str) -> list:
    """Base URLs to try for the dashboard recorded in the owner record (its url: http://HOST:PORT/project)."""
    from urllib.parse import urlsplit
    u = urlsplit(url)
    if not u.hostname or not u.port:
        return []
    hosts = [u.hostname]
    if u.hostname in ("0.0.0.0", "::", "127.0.0.1", "localhost", "::1"):
        hosts = ["127.0.0.1"] + _wsl_windows_hosts()
    return [f"{u.scheme or 'http'}://{h}:{u.port}" for h in hosts]


def _get_json(url: str):
    import urllib.request
    req = urllib.request.Request(url, headers={"Accept": "application/json", "Accept-Encoding": "identity"})
    with urllib.request.urlopen(req, timeout=DASHBOARD_TIMEOUT_S) as r:
        return json.loads(r.read().decode("utf-8"))


class _Dashboard:
    """The project's catalog read through the dashboard that serves it (catalogdb OWNER record): its read-only GET
    routes /api/project (the job list) and /api/project/job (one job's settings). For a catalog this machine cannot
    open consistently - a WAL catalog on a Windows drive seen from WSL, a Windows dashboard writing it."""

    def __init__(self, root: str):
        from . import catalogdb
        rec = catalogdb.owner(root)
        if not rec or not rec.get("url"):
            raise CatalogUnreadable("no dashboard is recorded as serving the project (.catalog-owner.json)")
        if not owner_live(rec):
            raise CatalogUnreadable(f"the dashboard recorded as serving the project ({rec.get('url')}, "
                                    f"{rec.get('host')}) is not running")
        why = []
        for base in _dashboard_bases(rec["url"]):
            try:
                d = _get_json(base + "/api/project")
            except Exception as e:                       # noqa: BLE001 - the next address, then a refusal
                why.append(f"{base}: {type(e).__name__}: {e}")
                continue
            got = str(d.get("root") or "").replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
            if not d.get("open", True) or got.lower() != os.path.basename(root.rstrip("/")).lower():
                why.append(f"{base}: it has another project open ({d.get('root')})")
                continue
            self.base, self.jobs = base, d.get("jobs") or []
            return
        raise CatalogUnreadable("the dashboard serving the project could not be read: " + "; ".join(why or
                                                                                             ["no address"]))

    def rows(self) -> list:
        num = lambda x: int(str(x).split("_", 1)[0]) if str(x).split("_", 1)[0].isdigit() else None   # noqa: E731
        return [dict(id=int(j["id"]), type=j["type"], name=j["name"], label=j.get("label") or "",
                     status=j.get("status") or "", inputs=[i for i in (num(x) for x in j.get("inputs") or [])
                                                           if i is not None],
                     params=None, created=float(j.get("created") or 0), updated=float(j.get("updated") or 0))
                for j in self.jobs]

    def params(self, n: int) -> dict:
        from urllib.parse import quote
        return _get_json(f"{self.base}/api/project/job?job={quote(str(n))}").get("params") or {}


class _Store:
    """A project's catalog and job folders, read only."""

    def __init__(self, root: str):
        self.root = os.path.abspath(os.path.expanduser(root))
        db = os.path.join(self.root, "project.db")
        if not os.path.isfile(db):
            raise FileNotFoundError(f"no Celeris project at {self.root}")
        self.db = db

    def rows(self, include_deleted: bool = False) -> list:
        q = "SELECT id, type, name, label, status, inputs, params, created, updated FROM jobs"
        q += "" if include_deleted else " WHERE status != 'deleted'"
        q += " ORDER BY id"
        try:
            try:
                out = _select(self.db, q)
            except sqlite3.OperationalError as e:
                out = _select_copy(self.db, q, str(e))
        except CatalogUnreadable as e:
            # the dashboard that serves the project (a Windows dashboard writing a WAL catalog on a Windows drive seen
            # from WSL): the job list through its read-only API; refused only when that fails too
            import sys
            try:
                self.remote = _Dashboard(self.root)
            except CatalogUnreadable as e2:
                # the last resort (a dashboard listening on Windows' localhost only is not reachable from WSL2):
                # two byte-identical consecutive copies of the catalog and its WAL
                try:
                    out = _stable_copy(self.db, q)
                except CatalogUnreadable as e3:
                    raise CatalogUnreadable(
                        f"{e}; {e2}; {e3}. To read it from here, start the dashboard with a --host this machine reaches "
                        f"(not localhost), or use WSL's mirrored networking, so its read-only API can be used") from None
                print("(the catalog was read from two identical consecutive copies of it and its WAL: this machine "
                      "cannot open it consistently)", file=sys.stderr)
            else:
                print(f"(the catalog was read through the dashboard serving the project, {self.remote.base}: this "
                      f"machine cannot open it consistently)", file=sys.stderr)
                rows = self.remote.rows()
                return [r for r in rows if include_deleted or r["status"] != "deleted"]
        return [dict(id=r[0], type=r[1], name=r[2], label=r[3], status=r[4], inputs=json.loads(r[5] or "[]"),
                     params=json.loads(r[6] or "{}"), created=float(r[7] or 0), updated=float(r[8] or 0))
                for r in out]

    remote = None

    def complete(self, row: dict) -> dict:
        """A row read through the dashboard: its settings fetched (one job's page); a catalog row as it is."""
        if row.get("params") is None:
            row["params"] = self.remote.params(row["id"]) if self.remote is not None else {}
        return row

    def job(self, row: dict):
        from .project import Job
        self.complete(row)
        return Job(row["id"], row["type"], row["name"], row["label"], row["params"], row["inputs"], row["status"],
                   self.root)

    def summary(self, row: dict) -> dict:
        p = os.path.join(self.root, "jobs", row["name"], "summary.json")
        try:
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}


def _registry() -> dict:
    from .jobs import registry
    from .moviejobs import movie_registry
    out = dict(movie_registry())
    out.update(registry())
    return out


def _clock(t: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(t)) if t else ""


def _finished(r: dict) -> str:
    return _clock(r["updated"]) if r["status"] in ("finished",) + HISTORY_BAD + ("deleted",) else ""


def _cut(s, n: int) -> str:
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:max(n - 1, 1)] + "…"


def _desc(reg: dict, t: str) -> str:
    sp = reg.get(t)
    return " ".join((sp.title if sp is not None else "").split())


def _nums(ids) -> str:
    return ",".join(str(i) for i in ids)


def table(project: str, type: str | None = None, status: str | None = None, include_deleted: bool = False,
          width: int | None = None, long: bool = False) -> str:
    from .jobspec import key_of
    from .uimeta import display_name
    st, reg = _Store(project), _registry()
    rows = st.rows(include_deleted)
    if type:
        want = {type.lower()}
        rows = [r for r in rows if r["type"].lower() in want or display_name(r["type"]).lower() in want]
    if status:
        rows = [r for r in rows if r["status"] == status]
    if not rows:
        return "no jobs" + (" match" if type or status else "") + f" in {st.root}"
    width = width or shutil.get_terminal_size((120, 24)).columns
    cells = [[f"{r['id']:03d}", display_name(r["type"]), r["label"], r["status"], key_of(r["type"], st.summary(r), reg),
              _nums(r["inputs"]), _finished(r)] for r in rows]
    head = ["No", "Type", "Label", "Status", "Key numbers", "From", "Finished"]
    w = [max(len(h), *(len(c[i]) for c in cells)) for i, h in enumerate(head)]
    gap = 2
    over = sum(w) + gap * (len(w) - 1) - width
    for i, floor in ((4, 16), (2, 10), (1, 10), (5, 4), (4, 6), (2, 5), (1, 5), (6, 10)):          # shrink the wide cells first
        if over <= 0:
            break
        cut = min(over, max(w[i] - floor, 0))
        w[i] -= cut
        over -= cut
    line = lambda c: (" " * gap).join(_cut(x, w[i]).ljust(w[i]) for i, x in enumerate(c)).rstrip()
    out = [line(head), line(["-" * n for n in w])] + [line(c) for c in cells]
    types = list(dict.fromkeys(r["type"] for r in rows))
    out.append("")
    for t in types:
        d = _desc(reg, t)
        if d:
            out.append(_cut(f"{display_name(t)}: {d}", width if not long else 10 ** 6))
    return "\n".join(out)


def table_json(project: str, type: str | None = None, status: str | None = None, include_deleted: bool = False):
    from .jobspec import key_of
    from .uimeta import display_name
    st, reg = _Store(project), _registry()
    out = []
    for r in st.rows(include_deleted):
        if type and type.lower() not in (r["type"].lower(), display_name(r["type"]).lower()):
            continue
        if status and r["status"] != status:
            continue
        out.append(dict(id=r["id"], name=r["name"], type=r["type"], type_name=display_name(r["type"]),
                        label=r["label"], status=r["status"], key=key_of(r["type"], st.summary(r), reg),
                        inputs=r["inputs"], created=_clock(r["created"]), finished=_finished(r),
                        description=_desc(reg, r["type"])))
    return out


def _changed(row: dict, st: _Store, reg: dict) -> dict:
    from .jobspec import settings_of
    sp = reg.get(row["type"])
    if sp is None:
        return {}
    try:
        cur = dataclasses.asdict(settings_of(st.job(row), sp.settings))
    except Exception:                                       # noqa: BLE001 - a job whose params no longer load
        return {}
    out = {}
    for f in dataclasses.fields(sp.settings):               # a required field (MotionCtf apix, Import movies) has no
        if f.name not in cur:                               # default: it is always the user's, so always listed
            continue
        if f.default is not dataclasses.MISSING:
            base = f.default
        elif f.default_factory is not dataclasses.MISSING:
            base = f.default_factory()
        else:
            out[f.name] = cur[f.name]
            continue
        if cur[f.name] != base:
            out[f.name] = cur[f.name]
    return out


def _results(row: dict, st: _Store) -> list:
    j = st.job(row)
    out = []
    for sub in ("", "maps", "figures", "data"):
        d = os.path.join(j.path, sub)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if not os.path.isfile(os.path.join(d, f)) or ".light." in f or f.endswith(".plot.json"):
                continue
            if os.path.splitext(f)[1].lower() in MAIN_RESULTS and not f.endswith(("run.log", "process.log", "_run.beat.json")) \
                    and f not in ("summary.json", "job.json", "progress.json") and "_run.status.json" not in f:
                out.append(os.path.join(sub, f))
    return out


def _log_tail(row: dict, st: _Store, n: int) -> list:
    p = os.path.join(st.root, "jobs", row["name"], f"j{row['id']:03d}_run.log")
    if n <= 0 or not os.path.isfile(p):
        return []
    with open(p, errors="replace", encoding="utf-8") as f:
        return f.read().splitlines()[-n:]


def one(project: str, n, log: int = 20, as_json: bool = False):
    from .jobspec import key_of
    from .uimeta import display_name
    st, reg = _Store(project), _registry()
    rows = {r["id"]: r for r in st.rows(True)}
    row = rows.get(int(n))
    if row is None:
        raise KeyError(f"no job {n} in {st.root}")
    summ = st.summary(row)
    changed = _changed(row, st, reg)
    ins = [rows[i] for i in row["inputs"] if i in rows]
    res, tail = _results(row, st), _log_tail(row, st, log)
    scalars = {k: v for k, v in summ.items() if isinstance(v, (int, float, str, bool)) and k != "error"}
    if as_json:
        return dict(id=row["id"], name=row["name"], type=row["type"], type_name=display_name(row["type"]),
                    description=_desc(reg, row["type"]), label=row["label"], status=row["status"],
                    created=_clock(row["created"]), finished=_finished(row), key=key_of(row["type"], summ, reg),
                    inputs=[dict(id=i["id"], type=i["type"], label=i["label"]) for i in ins],
                    settings_changed=changed, summary=summ, files=res, log=tail)
    out = [f"Job {row['id']:03d}  {display_name(row['type'])}  {row['label']}".rstrip(),
           f"  {_desc(reg, row['type'])}" if _desc(reg, row["type"]) else "",
           f"  status: {row['status']}   created: {_clock(row['created'])}   finished: {_finished(row) or '-'}"]
    out = [x for x in out if x]
    k = key_of(row["type"], summ, reg)
    if k:
        out.append(f"  key numbers: {k}")
    out.append("Inputs: " + ("none" if not ins else ""))
    out += [f"  {i['id']:03d}  {display_name(i['type'])}  {i['label']}".rstrip() for i in ins]
    out.append("Settings that differ from the defaults:" + ("" if changed else " none"))
    out += [f"  {a} = {b!r}" for a, b in changed.items()]
    out.append("  (other settings at their defaults)")
    if scalars:
        out.append("Summary:")
        out += [f"  {a}: {b}" for a, b in scalars.items()]
    out.append("Result files:" + ("" if res else " none"))
    out += [f"  jobs/{row['name']}/{f}" for f in res]
    if log > 0:
        out.append(f"Log (last {log} lines):" + ("" if tail else " empty"))
        out += [f"  {x}" for x in tail]
    return "\n".join(out)


def cli(args: list, prog: str = "jobs") -> int:
    one_job = prog == "job"
    ap = argparse.ArgumentParser(prog=f"celeris {prog}", description=(
        "One job of a project: type, inputs, settings that differ from the defaults, key numbers, files, log tail."
        if one_job else "The jobs of a project, oldest first, with their key numbers (read only)."))
    ap.add_argument("project")
    if one_job:
        ap.add_argument("number", type=int)
        ap.add_argument("--log", type=int, default=20, metavar="N", help="last N log lines (default 20; 0: none)")
    else:
        ap.add_argument("--type", help="only this job type (its name or its display name)")
        ap.add_argument("--status", help="only this status (finished, failed, running, ...)")
        ap.add_argument("--all", action="store_true", help="also jobs deleted from the project")
        ap.add_argument("--long", action="store_true", help="the full description of each job type")
    ap.add_argument("--json", action="store_true", help="print JSON")
    a = ap.parse_args(args)
    try:
        if one_job:
            r = one(a.project, a.number, a.log, a.json)
        elif a.json:
            r = table_json(a.project, a.type, a.status, a.all)
        else:
            r = table(a.project, a.type, a.status, a.all, long=a.long)
    except (FileNotFoundError, KeyError, RuntimeError) as e:
        print(str(e).strip("'\""))
        return 1
    print(json.dumps(r, indent=1, default=str) if a.json else r)
    return 0
