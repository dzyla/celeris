# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Report issue: one Markdown report of a job for a new GitHub issue - the error and its traceback with the frame in
Celeris code, the run log before it, the job (type, settings version, the settings changed from their defaults, the
types of its inputs, run time, GPUs, lane), the code (version, commit, local changes, install kind), the environment
(Python, PyTorch and its GPU build, driver, GPUs, OS, CPUs, memory) and the project's size.

Everything comes from what the job already wrote (run log, process log, summary.json, job.json, the catalog, the audit
trail's job.started entry) and from cheap facts about this machine: no GPU work, no git command beyond the version's
date, well under a second.

The text goes to GitHub, so it is scrubbed (`Scrubber`): the project folder -> <project>, the home folder -> ~, other
absolute folders -> <path>, the user name -> <user>, host names -> <host>, job labels -> <label>, the project's name ->
<project>, movie / micrograph stems -> <movie>, the sample record's names, sequences and ids -> <sample>, e-mail
addresses -> <email>, IP addresses -> <ip>, passwords / tokens / secrets / keys / authorization and cookie values
(settings by name; in text the whole value after such a name - bare, quoted, a list or object, in JSON / dictionaries
and in JSON held in a string; URL query parameters by their decoded names; credentials in URLs, GitHub tokens) ->
<hidden>, cluster lane names -> <lane>. The dialog still asks the user to read the text before sending it.

Front ends: GET /api/project/issuereport (issuereport_api.py, web/issuereport.js: the job page's Report issue),
`celeris report-issue ROOT JOB`, api `JobResult.issue_report()`, MCP `issue_report`.
"""
from __future__ import annotations

import getpass
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
from urllib.parse import quote

LOG_LINES = 150                 # run-log lines before the error
PROCESS_LINES = 40              # the process log's last lines, when the run log holds no failure
TAIL_BYTES = 2 << 20            # at most this much of the end of a log is read
TITLE_CHARS = 120
URL_BODY_CHARS = 6000           # the issue body as URL-encoded characters in issues/new?body= (GitHub refuses long URLs)
CUT_NOTE = "Full report copied to the clipboard: paste it here"
UPSTREAM_PRIVATE = False        # True while the repository is private (people without access get GitHub's 404): adds PRIVATE_NOTE
PRIVATE_NOTE = ("Opening the issue needs access to the Celeris repository, which is private; without access "
                "GitHub shows \"page not found\". The report can then be copied and sent to the developers another way.")
READ_NOTE = ("Read the report before sending it. Paths, user and host names, job labels, movie names, the sample "
             "record, e-mail and IP addresses and secrets were replaced, but the text is about your data: remove "
             "anything you do not want to share.")

_STAMP = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d ")
_FRAME = re.compile(r'^\s*File "([^"]+)", line (\d+), in (.+?)\s*$')
SECRET_WORDS = ("password", "passwd", "token", "secret", "key", "authoriz", "cookie", "credential")


def upstream() -> str:
    from .selfupdate import UPSTREAM            # (one place for the repository's address)
    return UPSTREAM


def new_issue_base() -> str:
    return upstream() + "/issues/new"


# ---------------------------------------------------------------------------------------------- scrubbing
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_URL_CRED = re.compile(r"\b([a-z][a-z0-9+.-]*://)[^/\s@]+@", re.I)
_SECRET_NAME = (r"[\w.-]*(?:password|passwd|token|secret|api[_-]?key|access[_-]?key|private[_-]?key|authorization"
                r"|cookie|credential)[\w.-]*")
# a secret's name (bare, or quoted - also with escaped quotes, as JSON held in a string prints it) and its separator;
# the value after it is found by _value_end (a quoted string, a whole bracketed container, or a bare word)
_KV_SECRET = re.compile(r"(?i)(?<![\w.-])(" + _SECRET_NAME + r")(\\*[\"']?\s*[=:]\s*)")
_AUTH_NAME = re.compile(r"(?i)(?:authorization|cookie)")
_AUTH_SCHEME = re.compile(r"(?i)(?:basic|bearer|token|digest|negotiate|ntlm|aws4-hmac-sha256)\s+")
_BARE = re.compile(r"(?:[^\s;)\]}&,\"'\\]|,(?=[^\s\"',]))+")
_AUTH = re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]{8,}")
_QUERY = re.compile(r"\?([^\s\"'<>`#]+)")
_GH_TOKEN = re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")
_IP_CAND = re.compile(r"(?<![\w.:])[0-9A-Fa-f:.]*[:.][0-9A-Fa-f:.]*(?![\w.:])")
_UNIX_PATH = re.compile(r"""(?<![\w:/.~<>*-])/(?:[^\s/'"`()\[\],;:<>|*?]+/)+[^\s/'"`()\[\],;:<>|*?]*""")
_HOME_PATH = re.compile(r"""(?<![\w/])~/(?:[^\s/'"`()\[\],;:<>|*?]+/)+([^\s/'"`()\[\],;:<>|*?]*)""")
_WIN_PATH = re.compile(r"""(?<![\w])[A-Za-z]:\\(?:[^\s\\'"`()\[\],;<>|*?]+\\)+[^\s\\'"`()\[\],;<>|*?]*""")
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+-]*")
_JOB_PREFIX = re.compile(r"^j\d{3}_")
# words of a sample record too common to scrub on their own (whole names are scrubbed whatever they hold)
_COMMON = {"protein", "proteins", "complex", "subunit", "chain", "chains", "domain", "alpha", "gamma", "delta", "heavy",
           "light", "human", "mouse", "fragment", "sample", "particle", "membrane", "nanodisc", "detergent", "ligand",
           "small", "large", "native", "wild", "type", "state", "bound", "apo", "dimer", "trimer", "tetramer",
           "monomer", "filament", "virus", "unknown", "other", "notes", "micelle", "liposome", "escherichia", "coli",
           "sapiens", "homo", "musculus"}


_GENERIC_FOLDERS = {"celeris", "jobs", "data", "maps", "models", "project", "projects", "torch", "python", "site-packages"}


def _quoted_end(s: str, i: int) -> int:
    """End (exclusive) of the quoted string starting at s[i] (its quote, after any backslashes that escape it: the
    same backslashes then end it); the end of the line when it does not close."""
    j = i
    while j < len(s) and s[j] == "\\":
        j += 1
    esc, q = s[i:j], s[j]
    k = j + 1
    while k < len(s):
        if s[k] == "\n":
            return k
        if s.startswith(esc + q, k) and (not esc or s[k - 1] != "\\"):
            return k + len(esc) + 1
        if not esc and s[k] == "\\":
            k += 2
            continue
        k += 1
    return len(s)


def _value_end(s: str, i: int, name: str) -> int:
    """End (exclusive) of the value of a secret named name that starts at s[i]: a quoted string (_quoted_end), a whole
    bracketed container ([..], {..}, (..), quotes inside respected; unbalanced: the end of the line), an
    authorization / cookie value to the end of the line, else a bare word (_BARE)."""
    if i >= len(s):
        return i
    m = re.match(r"\\*[\"']", s[i:])
    if m:
        return _quoted_end(s, i)
    if s[i] in "[{(":
        depth, k = 0, i
        while k < len(s):
            c = s[k]
            if c in "\"'" or (c == "\\" and re.match(r"\\+[\"']", s[k:])):
                k = _quoted_end(s, k)
                continue
            if c in "[{(":
                depth += 1
            elif c in "]})":
                depth -= 1
                if depth == 0:
                    return k + 1
            k += 1
        nl = s.find("\n", i)
        return len(s) if nl < 0 else nl
    if _AUTH_NAME.search(name):
        nl = s.find("\n", i)
        return len(s) if nl < 0 else nl
    m = _BARE.match(s, i)
    return m.end() if m else i


def _hide_secret_values(s: str) -> str:
    """Every value under a secret's name (_KV_SECRET) -> <hidden>, whole (_value_end); an authorization value keeps
    its scheme (Bearer <hidden>)."""
    out, pos = [], 0
    for m in _KV_SECRET.finditer(s):
        if m.start() < pos:                         # (inside a value already hidden)
            continue
        v0 = m.end()
        end = _value_end(s, v0, m.group(1))
        if end <= v0:
            continue
        keep = ""
        if _AUTH_NAME.search(m.group(1)) and not re.match(r"\\*[\"'\[{(]", s[v0:]):
            sch = _AUTH_SCHEME.match(s, v0)
            if sch and sch.end() < end:
                keep = sch.group(0)
        out.append(s[pos:v0] + keep + "<hidden>")
        pos = end
    out.append(s[pos:])
    return "".join(out)


def _hide_query_secrets(s: str) -> str:
    """URL queries (?a=1&api%5Fkey=...): each parameter whose percent-decoded name says it is a secret gets its whole
    value (to the next &) hidden."""
    from urllib.parse import unquote_plus

    def one(m: re.Match) -> str:
        parts = m.group(1).split("&")
        for n, p in enumerate(parts):
            name, eq, _ = p.partition("=")
            if eq and re.fullmatch(r"(?i)" + _SECRET_NAME, unquote_plus(name)):
                parts[n] = name + "=<hidden>"
        return "?" + "&".join(parts)
    return _QUERY.sub(one, s)


def _bounded(word: str, flags=0) -> re.Pattern:
    return re.compile(r"(?<![A-Za-z0-9])" + re.escape(word) + r"(?![A-Za-z0-9])", flags)


def _is_ip(s: str) -> bool:
    """An IPv4 address, or an IPv6 one of at least 3 groups (not a slice such as [::2])."""
    import ipaddress
    try:
        ip = ipaddress.ip_address(s)
    except ValueError:
        return False
    return ip.version == 4 or sum(1 for g in s.split(":") if g) >= 3


def _ip_sub(m: re.Match) -> str:
    s = m.group(0)
    if _is_ip(s):
        return "<ip>"
    head, _, port = s.rpartition(":")                   # 192.0.2.20:8765
    if port.isdigit() and "." in head and _is_ip(head):
        return "<ip>:" + port
    return s


class Scrubber:
    """Replaces what identifies the user, the machine, the project and its sample in a text (module docstring)."""

    def __init__(self, project=None, hosts=(), words=(), lanes=()):
        self.prefixes: list[tuple[str, str]] = []       # (absolute folder, its stand-in), longest first
        try:
            from .selfupdate import package_root
            self._prefix(package_root(), "<celeris>")
        except Exception:                               # noqa: BLE001 - no package root: paths stay <path>
            pass
        for p in {sys.prefix, sys.base_prefix, sys.exec_prefix}:
            self._prefix(p, "<python>")
        root = getattr(project, "root", None)
        if root:
            self._prefix(root, "<project>")
        home = os.path.expanduser("~")
        if home and home not in ("/", "~"):
            self._prefix(home, "~")
        self.prefixes.sort(key=lambda x: -len(x[0]))
        self.words: list[tuple[re.Pattern, str]] = []   # (bounded pattern, stand-in), applied in order
        if project is not None:
            self._project_words(project)
        for w in words:
            self._word(w, "<sample>")
        for ln in lanes:
            self._word(ln, "<lane>")
        users = {getpass_user(), os.path.basename(os.path.expanduser("~"))}
        self.at_words: list[tuple[re.Pattern, str]] = []   # (a user name shaped like an address: before the e-mail rule)
        for u in users:
            if u and len(u) >= 2 and u not in ("root",):
                if "@" in u:
                    self.at_words.append((_bounded(u), "<user>"))
                else:
                    self._word(u, "<user>")
        hs = {socket.gethostname(), *hosts}
        for h in list(hs):
            if h:
                hs.add(str(h).split(".")[0])
        for h in sorted((h for h in hs if h and len(h) >= 2 and h != "localhost"), key=len, reverse=True):
            self._word(h, "<host>", re.I)
        self.stems: set[str] = set()
        if project is not None:
            self._stems(project)

    # --- set up
    def _prefix(self, path: str, stand: str):
        if not path:
            return
        for p in {os.path.abspath(path), os.path.realpath(path)}:
            p = p.rstrip("/\\")
            if len(p) > 1:
                self.prefixes.append((p, stand))

    def _word(self, w, stand: str, flags=0):
        w = str(w or "").strip()
        if len(w) >= 2:
            self.words.append((_bounded(w, flags), stand))

    def _project_words(self, project):
        try:
            jobs = project.jobs(include_deleted=True)
        except Exception:                               # noqa: BLE001 - no catalog: nothing to add
            return
        names, labels = [], set()
        for r in jobs.itertuples():
            lab = str(getattr(r, "label", "") or "")
            if lab:
                labels.add(lab)
                full = str(r.name)
                names.append((full, full[:-len(lab) - 1] if full.endswith("_" + lab) else f"{int(r.id):03d}_{r.type}"))
        for full, short in sorted(names, key=lambda x: -len(x[0])):    # jobs/012_Refine3D_<label> -> 012_Refine3D
            self.words.append((_bounded(full), short))
        for lab in sorted(labels, key=len, reverse=True):
            if len(lab) >= 3:
                self._word(lab, "<label>", re.I)
        name = os.path.basename(os.path.normpath(project.root))
        if len(name) >= 3 and name.lower() not in _GENERIC_FOLDERS:
            self._word(name, "<project>", re.I)

    def _stems(self, project):
        try:
            with project._db() as c:
                rows = c.execute("SELECT stem FROM movies").fetchall()
        except Exception:                               # noqa: BLE001 - no catalog: no stems
            return
        for (s,) in rows:
            s = str(s or "")
            if len(s) >= 4 and (re.search(r"[A-Za-z]", s) or len(s) >= 6):
                self.stems.add(s)

    # --- apply
    def text(self, s) -> str:
        if s is None:
            return ""
        s = str(s)
        s = _URL_CRED.sub(r"\1<hidden>@", s)
        s = _hide_query_secrets(s)
        s = _AUTH.sub(r"\1<hidden>", s)
        s = _GH_TOKEN.sub("<hidden>", s)
        s = _hide_secret_values(s)
        for p, stand in self.prefixes:                  # known folders (also Windows-style ones as written)
            s = s.replace(p, stand)
            if "\\" in p:
                s = s.replace(p.replace("\\", "/"), stand)
        s = _UNIX_PATH.sub(self._other_path, s)
        s = _WIN_PATH.sub(self._other_path, s)
        s = _HOME_PATH.sub(lambda m: "~/<path>/" + m.group(1), s)
        for pat, stand in self.at_words:                # (this machine's user name user@site.example.org: <user>, not <email>)
            s = pat.sub(stand, s)
        s = _EMAIL.sub("<email>", s)                    # (after the paths: a folder named user@site.example.org - a cluster
        for pat, stand in self.words:                   # home - is part of its path, not an address)
            s = pat.sub(stand, s)
        if self.stems:
            s = _TOKEN.sub(self._stem_sub, s)
        s = _IP_CAND.sub(_ip_sub, s)
        return s

    @staticmethod
    def _other_path(m: re.Match) -> str:
        """An absolute path outside the known folders: its file name only (<path>/name)."""
        p = m.group(0)
        sep = "\\" if "\\" in p else "/"
        base = p.rstrip(sep).rsplit(sep, 1)[-1]
        return "<path>" + sep + base if p.endswith(base) and base else "<path>" + sep

    def _stem_sub(self, m: re.Match) -> str:
        t = m.group(0)
        cands, c = [t], t
        while "." in c:                                 # x.ps.png -> x.ps -> x
            c = c.rsplit(".", 1)[0]
            cands.append(c)
        cands += [_JOB_PREFIX.sub("", x) for x in list(cands)]
        cands += [re.sub(r"_\d+$", "", x) for x in list(cands)]     # a stem made unique (_2)
        for x in cands:
            if x in self.stems:
                return t.replace(x, "<movie>")
        return t

    def value(self, key: str, v):
        """A setting's value: hidden when its name says it is a secret, a file name reduced, other text scrubbed."""
        if any(w in str(key).lower() for w in SECRET_WORDS):
            return "<hidden>"
        if isinstance(v, (list, tuple)):
            return [self.value("", x) for x in v]
        if isinstance(v, dict):
            return {k: self.value(k, x) for k, x in v.items()}
        if isinstance(v, str):
            if ("/" in v or "\\" in v) and not v.startswith(("http://", "https://")):
                ext = os.path.splitext(v.rstrip("/\\"))[1]
                return "<file>" + (ext if re.fullmatch(r"\.[A-Za-z0-9]{1,6}", ext or "") else "")
            return self.text(v)
        return v


def getpass_user() -> str:
    try:
        return getpass.getuser()
    except Exception:                                   # noqa: BLE001 - no user name known
        return ""


def sample_words(project) -> list[str]:
    """The sample record's names, organisms, notes, sequences and ids (sample.py), to scrub."""
    try:
        from . import sample
        s = sample.read(project)
    except Exception:                                   # noqa: BLE001 - no sample record
        return []
    out: list[str] = []

    def add(v, words: bool = False):
        v = str(v or "").strip()
        if len(v) < 4:
            return
        out.append(v)
        if words:
            out.extend(w for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9-]{4,}", v) if w.lower() not in _COMMON)

    for k in ("name", "description", "organism", "expression_system", "membrane_mimetic", "notes"):
        add(s.get(k), words=k in ("name", "organism", "expression_system"))
    for c in s.get("components") or []:
        add(c.get("name"), True)
        for k in ("organism", "note", "uniprot", "structure", "sequence"):
            add(c.get(k), k == "organism")
        for h in c.get("hits") or []:
            for k in ("id", "title", "organism", "accession"):
                add(h.get(k))
    for lg in s.get("ligands") or []:
        add(lg.get("name"), True)
    from .sample import REF_KINDS
    for k in REF_KINDS:
        for x in s.get(k) or []:
            add(x)
            d = re.sub(r"\D", "", str(x))
            if k == "emdb" and d:                       # EMD-1234 also as emd_1234 / EMD_1234
                out += [f"emd_{d}", f"EMD_{d}", f"emd-{d}"]
            if k == "pdb":
                add(str(x).lower())
            if k == "alphafold":
                m = re.match(r"AF-(\w+)-F\d+", str(x))
                if m:
                    add(m[1])
    for k in (s.get("ref_info") or {}):
        add(k)
    for v in (s.get("collection") or {}).values():
        add(v)
    return sorted(set(out), key=len, reverse=True)


# ---------------------------------------------------------------------------------------------- reading the job
def _tail_lines(path: str | None, nbytes: int = TAIL_BYTES) -> list[str]:
    if not path or not os.path.isfile(path):
        return []
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - nbytes))
            data = f.read()
    except OSError:
        return []
    lines = data.decode("utf-8", errors="replace").splitlines()
    return lines[1:] if size > nbytes and lines else lines


def failure(lines: list[str]) -> dict:
    """From a run log's lines: {at (index of the FAILED line or -1), failed (that line), traceback [lines], before
    [lines]}. The last failure counts (a job run again appends to its log)."""
    at = next((i for i in range(len(lines) - 1, -1, -1) if "FAILED after" in lines[i] and _STAMP.match(lines[i])), -1)
    if at < 0:
        return dict(at=-1, failed="", traceback=[], before=lines[-LOG_LINES:])
    tb = []
    for ln in lines[at + 1:]:
        if _STAMP.match(ln):
            break
        tb.append(ln)
    while tb and not tb[-1].strip():
        tb.pop()
    return dict(at=at, failed=lines[at], traceback=tb, before=lines[max(0, at - LOG_LINES):at])


def process_traceback(lines: list[str]) -> list[str]:
    """The last Python traceback of a process log (a job that failed before its run log began, or was killed)."""
    at = next((i for i in range(len(lines) - 1, -1, -1) if lines[i].startswith("Traceback (most recent call last)")), -1)
    if at < 0:
        return []
    # (chained exceptions: go back to the first traceback of the chain)
    while at > 2 and lines[at - 2].startswith(("The above exception", "During handling of the above")):
        prev = next((i for i in range(at - 3, -1, -1) if lines[i].startswith("Traceback (most recent call last)")), -1)
        if prev < 0:
            break
        at = prev
    out = []
    for ln in lines[at:at + 400]:
        out.append(ln)
    while out and not out[-1].strip():
        out.pop()
    return out


_PACKAGE = os.path.dirname(os.path.abspath(__file__))          # this install's celeris package folder


def package_file(path: str) -> str | None:
    """path's name in the celeris package ("celeris/engine.py"), None for a file outside it. The package folder itself
    decides, not the last "/celeris/" of the path: a checkout at .../celeris/celeris/ (a CI runner's workspace) put its
    tests/ and scripts/ in "celeris/". A path from another machine (a cluster node's log) counts when the file after one
    of its "/celeris/" folders is a file of this package."""
    path = path.replace("\\", "/")
    pkg = _PACKAGE.replace("\\", "/").rstrip("/")
    if path.startswith(pkg + "/"):
        return "celeris/" + path[len(pkg) + 1:]
    k = path.find("/celeris/")
    while k >= 0:
        rest = path[k + len("/celeris/"):]
        if rest and os.path.isfile(os.path.join(_PACKAGE, *rest.split("/"))):
            return "celeris/" + rest
        k = path.find("/celeris/", k + 1)
    return None


def celeris_frame(tb: list[str]) -> dict | None:
    """The innermost frame of the traceback in Celeris code: {file (celeris/x.py), line, function, code}."""
    hit = None
    for i, ln in enumerate(tb):
        m = _FRAME.match(ln)
        if not m:
            continue
        name = package_file(m[1])
        if name is None:
            continue
        code = tb[i + 1].strip() if i + 1 < len(tb) and not _FRAME.match(tb[i + 1]) else ""
        hit = dict(file=name, line=int(m[2]), function=m[3], code=code)
    return hit


def exception_line(tb: list[str], fallback: str = "") -> str:
    """The traceback's 'Type: message' (its last unindented line), else fallback."""
    for ln in reversed(tb):
        s = ln.rstrip()
        if s and not s.startswith((" ", "\t", "Traceback", "The above", "During handling")) and not s.startswith("^"):
            return s
    return fallback


def _from_failed_line(failed: str) -> str:
    """'FAILED after 12.3 s: RuntimeError('x')' -> "RuntimeError: x" (the exception type and message, from its repr, for the report title)."""
    m = re.search(r"FAILED after [\d.]+ s: (\w[\w.]*)\((.*)\)\s*$", failed)
    if not m:
        return ""
    msg = m[2]
    if len(msg) >= 2 and msg[0] in "'\"" and msg[-1] == msg[0]:
        msg = msg[1:-1]
    return f"{m[1]}: {msg}" if msg else m[1]


def _audit_started(project, job) -> dict:
    try:
        from . import audit
        e = audit.entries(project, job=job.id, action="job.started", newest_first=True, limit=1)
        return e[0]["details"] if e else {}
    except Exception:                                   # noqa: BLE001 - no audit trail
        return {}


def _spec(job_type: str):
    try:
        from .jobpresets import _registry
        return _registry().get(job_type)
    except Exception:                                   # noqa: BLE001 - no registry (a broken install): no settings
        return None


def changed_settings(job, spec, scrub: Scrubber) -> tuple[dict, int | None, int | None]:
    """({setting: value} that differ from the type's defaults, without those that name jobs, scrubbed; the job's settings
    version; the current one)."""
    if spec is None:
        return {}, None, None
    from .jobspec import schema, version_of
    p = job.params or {}
    try:
        from .jobpresets import excluded
    except Exception:                                   # noqa: BLE001
        excluded = None                                 # noqa: N806
    inputs = {i.name for i in spec.inputs}
    out = {}
    for f in schema(spec.settings):
        k = f["name"]
        if k not in p or k in inputs:
            continue
        v, d = p[k], f["default"]
        if isinstance(v, tuple):
            v = list(v)
        if v == d or (isinstance(v, (int, float)) and isinstance(d, (int, float)) and not isinstance(v, bool)
                      and not isinstance(d, bool) and float(v) == float(d)):
            continue
        if excluded is not None:
            try:
                if excluded(spec, k, v):
                    out[k] = "<a job or file of the project>" if v not in (None, "", [], 0) else v
                    continue
            except Exception:                           # noqa: BLE001
                pass
        out[k] = scrub.value(k, v)
    try:
        stored = int(p.get("settings_version", 1))
    except (TypeError, ValueError):
        stored = None
    return out, stored, version_of(spec.settings)


# ---------------------------------------------------------------------------------------------- this machine
def _torch_info() -> dict:
    t = sys.modules.get("torch")
    out = {}
    if t is not None:
        out["version"] = str(getattr(t, "__version__", ""))
        v = getattr(t, "version", None)
        out["cuda"] = str(getattr(v, "cuda", "") or "") if v else ""
        out["hip"] = str(getattr(v, "hip", "") or "") if v else ""
        try:
            out["xpu"] = bool(hasattr(t, "xpu") and t.xpu.is_available())
        except Exception:                               # noqa: BLE001
            pass
    else:
        try:
            from importlib.metadata import version
            out["version"] = version("torch")
        except Exception:                               # noqa: BLE001 - torch not installed
            out["version"] = ""
    m = re.search(r"\+(cu|rocm|xpu|cpu)([\d.]*)", out.get("version", ""))
    if m and not (out.get("cuda") or out.get("hip")):
        out["build"] = m[1] + m[2]
    return out


def _driver() -> str:
    try:
        with open("/proc/driver/nvidia/version", encoding="utf-8", errors="replace") as f:
            m = re.search(r"Kernel Module\s+(?:for \S+\s+)?([\d.]+)", f.read())
            if m:
                return "NVIDIA " + m[1]
    except OSError:
        pass
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=3).stdout.strip()
            if out:
                return "NVIDIA " + out.splitlines()[0].strip()
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        with open("/sys/module/amdgpu/version", encoding="utf-8") as f:
            return "amdgpu " + f.read().strip()
    except OSError:
        return ""


def _gpus() -> list[str]:
    if not shutil.which("nvidia-smi"):
        try:
            from . import amdgpu
            return [f"{r['index']} {r['name']} ({round(r.get('total_gb') or 0)} GB)" for r in amdgpu.table()]
        except Exception:                               # noqa: BLE001
            return []
    try:
        from . import gpulock
        return [f"{r['index']} {r['name']} ({round(r['total_gb'] or 0)} GB)" for r in gpulock.gpu_table(60.0)]
    except Exception:                                   # noqa: BLE001
        return []


def _os() -> str:
    s = f"{platform.system()} {platform.release()}"
    try:
        if platform.system() == "Linux":
            rel = platform.freedesktop_os_release().get("PRETTY_NAME", "")
            s = f"{rel} (Linux {platform.release()})" if rel else s
        elif platform.system() == "Darwin":
            s = f"macOS {platform.mac_ver()[0]}"
        elif platform.system() == "Windows":
            s = f"Windows {platform.release()} ({platform.version()})"
    except Exception:                                   # noqa: BLE001 - no os-release
        pass
    wsl = "microsoft" in platform.release().lower() or os.environ.get("WSL_DISTRO_NAME")
    return s + (", WSL" if wsl else "") + f", {platform.machine()}"


def _ram_gb() -> float | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
    except (ValueError, OSError, AttributeError):
        try:
            import psutil
            return psutil.virtual_memory().total / 2 ** 30
        except Exception:                               # noqa: BLE001
            return None


def environment() -> dict:
    t = _torch_info()
    return dict(python=platform.python_version(), torch=t, driver=_driver(), gpus=_gpus(), os=_os(),
                cpus=os.cpu_count(), ram_gb=_ram_gb(), device=os.environ.get("CELERIS_DEVICE", ""))


def project_size(project) -> dict:
    try:
        with project._db() as c:
            movies = c.execute("SELECT COUNT(*) FROM movies").fetchone()[0]
            mics = c.execute("SELECT COUNT(DISTINCT movie_id) FROM micrographs").fetchone()[0]
            parts = c.execute("SELECT MAX(s) FROM (SELECT SUM(n) AS s FROM chunks GROUP BY job_id)").fetchone()[0]
            jobs = c.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
        return dict(movies=int(movies or 0), micrographs=int(mics or 0), particles=int(parts or 0), jobs=int(jobs or 0))
    except Exception:                                   # noqa: BLE001 - an odd catalog: no size
        return {}


# ---------------------------------------------------------------------------------------------- the report
def _code(lines: list[str]) -> str:
    body = "\n".join(lines).replace("```", "'''")
    return f"```text\n{body}\n```"


def _cut(s: str, n: int) -> str:
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n - 1].rstrip() + "…"


def _secs(v) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return ""
    return f"{v / 60:.1f} min" if v >= 120 else f"{v:.0f} s"


def code_lines(scrub: "Scrubber") -> tuple[list[str], dict]:
    """The report's lines on this Celeris (version, commit, branch, install kind) and selfupdate's version dict."""
    md: list[str] = []
    try:
        from . import selfupdate
        inst = selfupdate.install()
        v = selfupdate.describe_version(inst)
        kind = inst.get("how") if inst.get("how") == "release" else inst.get("kind")
        if not inst.get("version"):                     # (a checkout run from PYTHONPATH: no package metadata)
            m = re.search(r'^version\s*=\s*"([^"]+)"', selfupdate._read(os.path.join(inst["root"], "pyproject.toml")), re.M)
            inst["version"] = m[1] if m else ""
        md.append(f"- Version: {inst.get('version') or 'unknown'}"
                  + (f", commit {v['short']}" if v.get("short") else "")
                  + (f" ({v['date'][:10]})" if v.get("date") else "")
                  + (f", branch {scrub.text(inst['branch'])}" if inst.get("branch") else ""))
        md.append(f"- Install: {kind}" + (f" ({inst['how']})" if inst.get("how") and inst.get("how") != kind else ""))
    except Exception as e:                              # noqa: BLE001 - the version is not essential
        md.append(f"- Version: not known ({type(e).__name__})")
        v = {}
    return md, v


def environment_lines(scrub: "Scrubber", browser: str = "") -> list[str]:
    """The report's lines on this machine: Python, PyTorch and its GPU build, driver, GPUs, OS, CPUs, memory."""
    env = environment()
    t = env["torch"]
    build_ = (f"CUDA {t['cuda']}" if t.get("cuda") else f"ROCm {t['hip']}" if t.get("hip") else "XPU" if t.get("xpu")
              else t.get("build", ""))
    md = [f"- Python {env['python']}, PyTorch {t.get('version') or 'not installed'}" + (f" ({build_})" if build_ else ""),
          f"- GPU driver: {env['driver'] or 'not found'}",
          "- GPUs: " + ("; ".join(scrub.text(g) for g in env["gpus"]) if env["gpus"] else "none found")
          + (f" (CELERIS_DEVICE={env['device']})" if env["device"] else ""),
          f"- OS: {scrub.text(env['os'])}",
          f"- CPUs: {env['cpus'] or '?'}" + (f", memory {env['ram_gb']:.0f} GB" if env["ram_gb"] else "")]
    if browser:
        md.append(f"- Browser: {scrub.text(_cut(browser, 300))}")
    return md


def build(project, job, browser: str = "") -> dict:
    """The report of a job: {title, body, job, status, url, cut, private, read_note, private_note, repo, new_issue}."""
    j = project.job(job)
    summ = project.summary_of(j) or {}
    p = j.params or {}
    lane = p.get("lane") if isinstance(p.get("lane"), dict) else None
    started = _audit_started(project, j)
    hosts = {p.get("run_host"), started.get("host"), p.get("cluster_host")}
    scrub = Scrubber(project, hosts=[h for h in hosts if h], words=sample_words(project),
                     lanes=[lane.get("name")] if lane and lane.get("name") else [])
    from .scheduler import process_log
    run = _tail_lines(j.log_path)
    fail = failure(run)
    tb = fail["traceback"]
    proc = _tail_lines(process_log(j), 256 << 10)
    proc_tb = [] if tb else process_traceback(proc)
    tb = tb or proc_tb
    err = str(summ.get("error") or "")
    exc = exception_line(tb, "") or _from_failed_line(fail["failed"]) or (err.splitlines() or [""])[0]
    failed = j.status == "failed"
    spec = _spec(j.type)
    tname = j.type
    if failed:
        title = f"{tname} failed: {scrub.text(exc.splitlines()[0]) if exc else 'no error recorded'}"
    else:
        title = f"{tname} ({'stopped' if j.status == 'cancelled' else j.status}): "
    title = _cut(title, TITLE_CHARS)

    md: list[str] = ["### What happened", "", "<!-- What you did, what you expected, and anything unusual about the "
                     "data or the machine -->", ""]
    # error
    md += ["### Error", ""]
    if exc:
        md += [f"`{scrub.text(_cut(exc.splitlines()[0], 400))}`", ""]
    elif not failed:
        md += [f"The job did not fail (status: {j.status}).", ""]
    if err and err.splitlines()[0] != (exc.splitlines()[0] if exc else ""):
        md += [f"Recorded error: `{scrub.text(_cut(err, 600))}`", ""]
    fr = celeris_frame(tb)
    if fr:
        md += [f"In Celeris code: `{fr['file']}:{fr['line']}` in `{fr['function']}`"
               + (f": `{scrub.text(fr['code'])}`" if fr["code"] else ""), ""]
    if summ.get("hint"):
        md += [f"Hint shown on the job page: {scrub.text(summ['hint'])}", ""]
    if tb:
        md += ["Traceback" + (" (from the process log)" if proc_tb else "") + ":", "",
               _code([scrub.text(x) for x in tb[-300:]]), ""]
    elif failed:
        md += ["No traceback was written (the process may have been killed, for example for lack of memory).", ""]
    warns = summ.get("warnings") or []
    if isinstance(warns, list) and warns:
        md += ["Warnings of the job:", ""] + [f"- {scrub.text(_cut(w, 300))}" for w in warns[:10]] + [""]

    # job
    changed, sv, sv_now = changed_settings(j, spec, scrub)
    md += ["### Job", ""]
    md.append(f"- Type: {j.type}" + (f", settings version {sv}" if sv is not None else "")
              + (f" (current {sv_now})" if sv_now is not None and sv is not None and sv != sv_now else ""))
    md.append(f"- Status: {j.status}" + (f", ran {_secs(summ.get('seconds') or summ.get('seconds_total'))}"
                                         if _secs(summ.get("seconds") or summ.get("seconds_total")) else ""))
    ins = []
    for i in j.inputs or []:
        try:
            ins.append(f"{int(i):03d} {project.job(int(i)).type}")
        except Exception:                               # noqa: BLE001 - a deleted input
            ins.append(f"{i}")
    md.append("- Inputs: " + (", ".join(ins) if ins else "none"))
    where = "cluster lane" if (lane and p.get("run_device") == "cluster") or (lane and p.get("cluster_id")) else "local"
    gpus = p.get("run_gpus")
    md.append(f"- Ran on: {where}" + (f", device {p.get('run_device')}" if p.get("run_device") and p.get("run_device") != "cluster" else "")
              + (f", GPUs {gpus}" if gpus not in (None, "", []) else "")
              + (f" (setting {p.get('gpus')})" if p.get("gpus") not in (None, "", "auto") else ""))
    seen = next((ln for ln in reversed(run[:fail["at"]] if fail["at"] >= 0 else run) if " GPUs: " in ln[:40]), "")
    if seen:
        md.append(f"- The job's log: {scrub.text(_STAMP.sub('', seen))}")
    if changed:
        md.append("- Settings changed from the defaults:")
        for k, v in changed.items():
            md.append(f"  - `{k}` = `{_cut(v if isinstance(v, str) else repr(v), 200)}`")
    else:
        md.append("- Settings: all at their defaults")
    md.append("")

    # code
    md += ["### Celeris", ""]
    lines, v = code_lines(scrub)
    md += lines
    code = started.get("code") or {}
    if code:
        dirty = code.get("dirty")
        ch = "yes" if dirty else "no" if dirty is False else "not known"
        if dirty and code.get("changed_files"):
            ch += f" ({len(code['changed_files'])} files: " + ", ".join(scrub.text(x) for x in code["changed_files"][:8]) + ")"
        same = (code.get("commit") or "")[:7] == (v.get("short") or "")
        md.append(f"- The job ran: {code.get('version') or '?'}"
                  + (f", commit {code['commit'][:7]}" if code.get("commit") else "")
                  + ("" if same or not code.get("commit") else " (not the dashboard's commit)")
                  + f", local changes: {ch}")
    else:
        vl = next((ln for ln in run if " Celeris " in ln[:40] and "Python" in ln), "")
        if vl:
            md.append(f"- The job's log: {scrub.text(_STAMP.sub('', vl))}")
    md.append("")

    # environment
    md += ["### Environment (the machine of this report)", ""] + environment_lines(scrub, browser) + [""]

    size = project_size(project)
    if size:
        md += ["### Project", "", f"- {size['jobs']} jobs, {size['movies']} movies, {size['micrographs']} micrographs"
               + (f", largest particle set {size['particles']}" if size["particles"] else ""), ""]

    if fail["before"]:
        n = len(fail["before"])
        md += [f"### Run log ({'the last ' if fail['at'] < 0 else ''}{n} lines{' before the error' if fail['at'] >= 0 else ''})",
               "", _code([scrub.text(x) for x in fail["before"]]), ""]
    if not fail["failed"] and proc:
        tail = proc[-PROCESS_LINES:]
        md += [f"### Process output (last {len(tail)} lines)", "", _code([scrub.text(x) for x in tail]), ""]
    body = "\n".join(md).rstrip() + "\n"
    url, cut = issue_url(title, body)
    return dict(title=title, body=body, job=j.name[:3] + "_" + j.type, status=j.status, url=url, cut=cut,
                private=UPSTREAM_PRIVATE, read_note=READ_NOTE, private_note=PRIVATE_NOTE if UPSTREAM_PRIVATE else "",
                repo=upstream(), new_issue=new_issue_base(), limit=URL_BODY_CHARS, cut_note=CUT_NOTE)


def markdown(project, job) -> str:
    """The report as one Markdown text: the title as its heading."""
    r = build(project, job)
    return f"# {r['title']}\n\n{r['body']}"


# ---------------------------------------------------------------------------------------------- the issue link
def _enc(s: str) -> str:
    return quote(s, safe="!*'()~")                      # as the browser's encodeURIComponent


def cut_body(body: str, limit: int = URL_BODY_CHARS) -> tuple[str, bool]:
    """The body as it fits in limit URL-encoded characters: whole lines from the top, an open code block closed, then
    the note that the full report is on the clipboard. web/issuereport.js cutBody does the same."""
    if len(_enc(body)) <= limit:
        return body, False
    note = f"\n\n…\n\n**{CUT_NOTE}.**\n"
    budget = limit - len(_enc(note)) - len(_enc("```\n"))
    out, used, fence = [], 0, False
    for ln in body.split("\n"):
        n = len(_enc(ln + "\n"))
        if used + n > budget:
            break
        out.append(ln)
        used += n
        if ln.startswith("```"):
            fence = not fence
    text = "\n".join(out)
    if fence:
        text += "\n```"
    return text + note, True


def issue_url(title: str, body: str, limit: int = URL_BODY_CHARS) -> tuple[str, bool]:
    b, cut = cut_body(body, limit)
    return f"{new_issue_base()}?title={_enc(title)}&body={_enc(b)}", cut


# ---------------------------------------------------------------------------------------------- command line
def cli(argv) -> int:
    """celeris report-issue ROOT JOB: the report of a job, as Markdown on standard output."""
    import argparse
    ap = argparse.ArgumentParser(prog="celeris report-issue",
                                 description="a job's issue report (error, traceback, log, settings, version, "
                                             "environment), scrubbed of paths, names and ids, as Markdown")
    ap.add_argument("root", help="the project folder")
    ap.add_argument("job", help="job number or name")
    ap.add_argument("--url", action="store_true", help="print the GitHub new-issue link instead")
    a = ap.parse_args(argv)
    from .project import Project
    prj = Project(a.root, sync_maps=False)
    ref = int(a.job) if a.job.isdigit() else a.job
    if a.url:
        r = build(prj, ref)
        print(r["url"])
        if r["cut"]:
            print(f"(the body is cut to fit the link: paste the full report from `celeris report-issue {a.root} {a.job}`)",
                  file=sys.stderr)
    else:
        print(markdown(prj, ref))
    return 0
