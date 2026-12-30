# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""People of one project (docs/multi-user.md): the project's own user list, the dashboard's logins on it, the OS
account that serves it, and its handover to another account.

    <project>/.celeris/users.json      the user list (mode 0600): {version, settings, users: [{id, name, role, can_sign,
                                       can_remove, disabled, pw: {scrypt n r p, salt, hash}, gen, created, by}]}
    <project>/.celeris/logins.json     last login per user (time, client): not part of the list, so a login does not
                                       change the list's SHA-256
    <project>/.celeris/service.json    the OS account that runs the dashboard and the jobs of this project
    <project>/.celeris/users.lock      flock'ed while the list is changed (a dashboard and a `celeris users` at once)

Why a file of the project and not a table of project.db: the list holds password hashes, which belong to the account
that owns the files (0600) while the catalog is read by every job process, copied into backups/ and, in a lab group
setup, readable by the group; the list is also read on every request (one stat), and a catalog repair or rebuild must
never lose or resurrect a user list. The catalog keeps what the list must answer to: every change of it is an audit
entry carrying the SHA-256 of the new file (LIST_ACTIONS), so a list edited outside Celeris is seen (state(): mismatch)
and, until an owner confirms it, only owners and co-owners log in.

A project without users (no file) works as before: no login of its own. Adding the first user (who becomes its owner)
switches the logins on. Passwords are scrypt-hashed (hashlib.scrypt, a salt per user) and compared in constant time.
What this protects: the dashboard. What it does not: the files - whoever controls the OS account owning them can read
and change anything, the list included; Celeris records such a change (the audit chain, the list's hash), it cannot
prevent it.
"""
from __future__ import annotations

import base64
import contextlib
import getpass
import hashlib
import hmac
import json
import os
import sys
import secrets
import socket
import stat
import threading
import time
from . import pathmap

DIR = ".celeris"
FILE = "users.json"
LOGINS = "logins.json"
SERVICE = "service.json"
LOCK = "users.lock"
VERSION = 1

ROLES = ("owner", "co_owner", "editor", "viewer")
OWNERS = ("owner", "co_owner")
ROLE_NAMES = dict(owner="owner", co_owner="co-owner", editor="editor", viewer="viewer")
DEFAULT_ROLE = "editor"
SCRYPT = dict(n=2 ** 14, r=8, p=1, dklen=32)      # ~16 MB and ~50 ms a check: a guess costs that much offline too
SESSION_DAYS = 30                                 # a session without a timeout ends after this many days
REFRESH_S = 60                                    # with a timeout: the cookie's last-activity time renewed this often
MIN_PASSWORD = 8
NAME_MAX = 60

# audit actions that change the list: each carries list_sha256, the SHA-256 of the file after it (None: no file)
LIST_ACTIONS = ("user.added", "user.changed", "user.disabled", "user.enabled", "user.password_reset",
                "user.password_changed", "users.settings_changed", "users.confirmed", "project.handover")

_cache: dict = {}                     # root -> (stat key, parsed list, sha, owner uid of the opened file)
_state: dict = {}                     # root -> (stat key, catalog key, state)
_lock = threading.Lock()


# ---------------------------------------------------------------------------------------------- files
def folder(root: str) -> str:
    return os.path.join(os.path.abspath(root), DIR)


def path(root: str, name: str = FILE) -> str:
    return os.path.join(folder(root), name)


def group_shared(root: str) -> bool:
    """The project folder is group-writable (a lab group setup: setgid folders, umask 002)."""
    try:
        return bool(os.stat(root).st_mode & stat.S_IWGRP)
    except OSError:
        return False


def _ensure_dir(root: str) -> str:
    d = folder(root)
    if not os.path.isdir(d):
        os.makedirs(d, exist_ok=True)
        try:      # group-writable in a group-shared project (a handover's account replaces the files in it), else 0700
            # group-shared: the lab may list and add, but the sticky bit keeps another account from deleting or
            # replacing this account's files in it (the list, logins, service record)
            os.chmod(d, 0o3770 if group_shared(root) else 0o700)
        except OSError:
            pass
    return d


def _write_private(p: str, data: bytes, mode: int = 0o600):
    """data into p atomically, the file created with `mode` (never readable by others in between)."""
    tmp = f"{p}.tmp{os.getpid()}_{threading.get_ident()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, mode)                       # (the umask may have taken bits off: set them as asked)
        pathmap.replace(tmp, p)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp)
        raise


def _stat_key(p: str):
    try:
        k = _fd_key(os.stat(p))
    except OSError:
        return None
    if _WINDOWS:                             # (its owner: a change of owner there changes no field of the stat, and
        from . import winacl                 # the verdict on the list stayed cached - _read_raw adds the handle's)
        k = k + (winacl.owner_sid(p),)
    return k


def canon(d: dict) -> bytes:
    return (json.dumps(d, sort_keys=True, indent=1, ensure_ascii=False) + "\n").encode()


def sha_of(data: bytes | None) -> str | None:
    return None if data is None else hashlib.sha256(data).hexdigest()


def _fd_key(st) -> tuple:
    """What tells one state of a file from another: which file (device, inode), whose (uid), and when it or its
    inode changed (mtime, ctime: a chown changes neither content nor mtime - the owner judged before stayed cached)."""
    return (st.st_dev, st.st_ino, st.st_uid, st.st_mtime_ns, st.st_ctime_ns, st.st_size)


def _read_raw(root: str) -> tuple[dict | None, str | None, object]:
    """(list, SHA-256 of the file, stat key); (None, None, None) without a file. Cached by the file's stat. The file
    is opened once, never through a link, and its owner (owner_of) and stat key are those of the opened file: the
    content, the key and the owner are of one file - read by path one after the other, a file moved away between the
    read and the owner check passed as this account's."""
    p = path(root)
    key = _stat_key(p)
    if key is None:
        return None, None, None
    hit = _cache.get(root)
    if hit is not None and hit[0] == key:
        return hit[1], hit[2], key
    uid = None
    try:
        fd = os.open(p, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
        try:
            st = os.fstat(fd)
            key, uid = _fd_key(st), st.st_uid
            if _WINDOWS:                            # (the owner of the opened file: its handle's security descriptor,
                from . import winacl                # not the path's - another file could stand there by then)
                uid = ("problem", winacl.owner_problem_fd(fd))
                key = key + (winacl.owner_sid_fd(fd),)
            with os.fdopen(os.dup(fd), "rb") as f:
                raw = f.read()
        finally:
            os.close(fd)
        d = json.loads(raw)
        if not isinstance(d, dict):
            raise ValueError("not an object")
    except PermissionError:
        raise
    except FileNotFoundError:
        return None, None, None
    except (OSError, ValueError) as e:              # (a link in its place: ELOOP - unreadable, never followed)
        d = dict(version=VERSION, users=[], settings={}, unreadable=f"{type(e).__name__}: {e}")
        raw = b""
    out = (key, d, sha_of(raw), uid)
    _cache[root] = out
    return out[1], out[2], key


def owner_of(root: str, key):
    """The owner of the list file _read_raw read under this stat key: its uid (Windows: ("problem", why its owner
    is not this account - "" when it is)); None: not known - not that file any more, or it could not be opened."""
    hit = _cache.get(root)
    return hit[3] if hit is not None and hit[0] == key and len(hit) > 3 else None


_WINDOWS = os.name == "nt"
_fs_uid: dict = {}                    # (folder device, this uid) -> the uid files this account makes there show


_probe_left: set = set()              # probe files that could not be removed: tried again at the next look


def _probe_cleanup():
    for tmp in list(_probe_left):
        try:
            os.remove(tmp)
            _probe_left.discard(tmp)
        except FileNotFoundError:
            _probe_left.discard(tmp)
        except OSError:
            pass


def _own_uid_there(d: str) -> int | None:
    """The uid a file this account creates in folder d shows (a root-run dashboard on an NFS export that squashes root
    writes as "nobody": its own list is not owned by uid 0). Asked only when a list's owner is not this uid; one
    small file made and removed, once per file system. None when nothing can be made there (not this account's), and
    in a view-only server, which writes nothing into a project (the list then counts as another account's). A probe
    file that could not be removed is reported and removed at a later look."""
    import stat as _stat
    from .access import viewing
    if not viewing():                               # (a view-only server removes nothing either)
        _probe_cleanup()
    try:
        st = os.lstat(d)
        if not _stat.S_ISDIR(st.st_mode):           # (a link in the folder's place: nothing is made through it)
            return None
        dev = st.st_dev
    except OSError:
        return None
    k = (dev, os.getuid())
    if k not in _fs_uid:
        if viewing():
            return None
        import tempfile
        try:
            fd, tmp = tempfile.mkstemp(prefix=".owner-probe-", dir=d)
        except OSError:
            return None
        try:
            _fs_uid[k] = os.fstat(fd).st_uid
        except OSError:
            pass
        finally:
            os.close(fd)
            try:
                os.remove(tmp)
            except OSError as e:
                _probe_left.add(tmp)
                print(f"[users] the owner check's file {tmp} could not be removed ({e}): it is tried again",
                      file=sys.stderr, flush=True)
    return _fs_uid.get(k)


def _foreign(root: str, key) -> bool:
    """The list read under `key`, or its folder, is not this OS account's (fail closed: an owner that cannot be read
    is not this account's). POSIX: the uid of the opened list and of the .celeris folder (lstat) - this uid, or the
    uid this account's own new files show in that folder. Windows: the owner in the security descriptor of the opened
    list (its handle) and of the folder (winacl). Not seen: a share that shows every file as this account's (CIFS
    mounted with uid=, an export squashing all users to one) - the owner tells nothing there (docs/multi-user.md)."""
    own = owner_of(root, key)
    if _WINDOWS:
        from . import winacl
        return not (isinstance(own, tuple) and own[1] == "") or bool(winacl.owner_problem(folder(root)))
    if not hasattr(os, "getuid"):
        return False
    try:
        me = os.getuid()
        uid, fuid = own, os.lstat(folder(root)).st_uid
        if uid is None or isinstance(uid, tuple):
            return True
        if uid == me and fuid == me:
            return False
        mine = _own_uid_there(folder(root))         # (only this account's writes can show: the folder is writable
        return mine is None or uid != mine or fuid not in (me, mine)     # for it, and what it makes there shows so)
    except OSError:
        return True


class State(dict):
    """state()'s answer, with the parsed list it was judged on (`list`: not a key - the answer goes to pages, the list
    holds password records). A login reads its user from this list (user_of): the record that logs in is from the
    file whose owner and SHA-256 were judged, not from a second read that another file could answer."""
    list: dict | None = None


def user_of(st, name: str | None = None, uid: str | None = None) -> dict | None:
    """The user of that name / id in the list state() judged (st)."""
    us = (getattr(st, "list", None) or {}).get("users") or []
    if uid is not None:
        return next((u for u in us if u.get("id") == uid), None)
    return next((u for u in us if _norm(u["name"]) == _norm(name)), None)


def read(root: str) -> dict | None:
    """The user list of a project (None: it has none)."""
    root = os.path.abspath(root)
    try:
        return _read_raw(root)[0]
    except PermissionError:
        return dict(version=VERSION, users=[], settings={}, unreadable="no permission to read the user list")


def users_of(root: str) -> list[dict]:
    d = read(root)
    return list((d or {}).get("users") or [])


def public(u: dict) -> dict:
    """A user without the password hash (what pages and audit entries show)."""
    return {k: v for k, v in u.items() if k not in ("pw",)}


def pw_fingerprint(u: dict) -> str | None:
    """SHA-256 (16 hex) of a user's password record: in the audit trail's roster, so a list edited outside Celeris can
    be told apart from the one recorded - which owners may still log in (their record unchanged) - without the hash
    itself ever leaving the 0600 file."""
    rec = (u or {}).get("pw") or {}
    return hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()[:16] if rec.get("hash") else None


def roster(d: dict | None) -> list[dict]:
    return [dict(id=u["id"], name=u["name"], role=u["role"], can_sign=bool(u.get("can_sign")),
                 can_remove=bool(u.get("can_remove")), disabled=bool(u.get("disabled")), pw_fp=pw_fingerprint(u))
            for u in (d or {}).get("users", [])]


def _recorded_owner(st: dict, u: dict) -> bool:
    """While the list differs from the recorded one: u was an enabled owner / co-owner in the recorded roster, with
    the same password record (a role or password changed outside Celeris opens nothing)."""
    if st.get("foreign"):       # a list (or its folder) another OS account wrote: nobody's login - the recorded roster
        return False            # is read from the same folder's catalog, which that account could write as well
    for r in st.get("recorded_roster") or []:
        if r.get("id") == u.get("id"):
            return (r.get("role") in OWNERS and not r.get("disabled") and u.get("role") in OWNERS
                    and r.get("pw_fp") is not None and r.get("pw_fp") == pw_fingerprint(u))
    return False


# ---------------------------------------------------------------------------------------------- the list's state
def _recorded(root: str) -> tuple[bool, str | None, dict | None]:
    """(any list entry in the audit trail, the list_sha256 of the last one, that entry) from the catalog."""
    from . import catalogdb
    db = os.path.join(root, "project.db")
    if not os.path.isfile(db):
        return False, None, None
    try:
        c = catalogdb.connect(db, readonly=True)
    except Exception:                                   # noqa: BLE001 - no catalog: nothing recorded
        return False, None, None
    try:
        q = ",".join("?" * len(LIST_ACTIONS))
        r = c.execute(f"SELECT seq, t, action, actor, details FROM audit WHERE action IN ({q}) ORDER BY seq DESC LIMIT 1",
                      LIST_ACTIONS).fetchone()
    except Exception:                                   # noqa: BLE001 - a catalog without the audit table
        r = None
    finally:
        c.close()
    if r is None:
        return False, None, None
    d = json.loads(r[4] or "{}")
    return True, d.get("list_sha256"), dict(seq=r[0], t=r[1], action=r[2], actor=json.loads(r[3] or "{}"),
                                            roster=d.get("users") if isinstance(d.get("users"), list) else [])


_trail: dict = {}                     # root -> (catalog stat key, monotonic time, _recorded(root))
TRAIL_MIN_S = 2.0                     # the trail's list entry read again at most this often (when the catalog changed)


def _catalog_key(root: str):
    db = os.path.join(root, "project.db")
    return (_stat_key(db), _stat_key(db + "-wal"))


def _recorded_cached(root: str):
    key = _catalog_key(root)
    with _lock:
        hit = _trail.get(root)
    if hit is not None and (hit[0] == key or time.monotonic() - hit[1] < TRAIL_MIN_S):
        return hit[2]
    out = _recorded(root)
    with _lock:
        _trail[root] = (key, time.monotonic(), out)
    return out


def _folder_key(root: str):
    """The .celeris folder's identity and owner (not its times: every file written there changes them)."""
    try:
        st = os.lstat(folder(root))
        k = (st.st_dev, st.st_ino, st.st_uid, st.st_mode)
    except OSError:
        return None
    if _WINDOWS:
        from . import winacl
        k = k + (winacl.owner_sid(folder(root)),)
    return k


def state(root: str) -> dict:
    """{on, users (enabled ones), mismatch, missing, sha, recorded, timeout_min, unreadable}: on = the project has a
    user list (logins apply); mismatch = the file is not the one the audit trail last recorded (changed outside
    Celeris: only owners / co-owners recorded as such log in until one confirms), or not this account's (foreign: no
    one logs in - the account that runs the project writes the list, `celeris handover` makes it this one); missing = the trail's
    last list holds users but the file is gone, unreadable or empty (no one logs in until it is restored or `celeris
    users confirm` records its removal). The trail is always read (a removed .celeris folder must not switch logins
    off): cached on the catalog file's stat, at most every TRAIL_MIN_S; the result on both stats."""
    root = os.path.abspath(root)
    key = (_stat_key(path(root)), _catalog_key(root), _folder_key(root))
    with _lock:
        hit = _state.get(root)
    if hit is not None and hit[0] == key and time.monotonic() - hit[1] < 30.0:
        return hit[2]
    try:
        d, sha, lkey = _read_raw(root)
        unreadable = (d or {}).get("unreadable")
    except PermissionError:
        d, sha, lkey = dict(users=[]), None, None
        unreadable = "no permission to read the user list (another OS account owns it)"
    any_rec, rec_sha, last = _recorded_cached(root)
    users = [u for u in (d or {}).get("users") or []]
    expected = bool(any_rec and (last or {}).get("roster"))      # the trail's last list has users
    missing = expected and (d is None or not users or bool(unreadable))
    # written by another account: not this account's list. The list is written by the account that runs the project
    # only (_service_only; a handover writes a new folder), so no login counts on such a list: a folder anyone made,
    # named by a request (X-Celeris-Project), passed the dashboard's password with its own users and was served, its
    # "owner" holding the dashboard right
    foreign = bool(users) and _foreign(root, lkey)
    on = bool(users) or missing or bool(unreadable and d is not None)
    st = State(on=on, users=len([u for u in users if not u.get("disabled")]), sha=sha, recorded=rec_sha,
              mismatch=bool(users and (sha != rec_sha or foreign)), foreign=foreign, missing=missing,
              unreadable=unreadable, last_change={k: v for k, v in (last or {}).items() if k != "roster"} or None,
              recorded_roster=(last or {}).get("roster") or [],
              timeout_min=float(((d or {}).get("settings") or {}).get("session_timeout_min") or 0),
              project=os.path.basename(root.rstrip("/")) or root)
    st.list = d
    with _lock:
        _state[root] = (key, time.monotonic(), st)
    return st


def forget(root: str):
    with _lock:
        _state.pop(os.path.abspath(root), None)
        _trail.pop(os.path.abspath(root), None)
        _has.pop(os.path.abspath(root), None)
        _logins.pop(os.path.abspath(root), None)
    _cache.pop(os.path.abspath(root), None)


_has: dict = {}                       # root -> [monotonic time of the answer, answer, refreshing]
HAS_FRESH_S = 1.0                     # has_users answers from memory this long, then looks again on a thread
HAS_MAX_S = 30.0                      # ... an answer older than this (the look hung: a stalled disk) is looked at now


def _has_now(root: str) -> bool:
    return os.path.isfile(os.path.join(root, "project.db")) and state(root)["on"]


def _has_refresh(root: str):
    try:
        v = _has_now(root)
    except Exception:                    # noqa: BLE001 - the last answer stays until a look works
        with _lock:
            h = _has.get(root)
            if h is not None:
                h[2] = False
        return
    with _lock:
        _has[root] = [time.monotonic(), v, False]


def has_users(root: str) -> bool:
    """The project has a user list (logins apply). Asked by the dashboard's middleware on every request, in its event
    loop: the answer (about six stats of the user list, the catalog and its WAL - each a round trip on a network file
    system, all requests waiting behind one that stalls) is kept HAS_FRESH_S and then looked at again on a thread while
    the requests go on with it; a change made through Celeris (forget()) counts at once, one made by hand within about
    a second."""
    if not root:
        return False
    root = os.path.abspath(root)
    now = time.monotonic()
    with _lock:
        h = _has.get(root)
        if h is not None and now - h[0] < HAS_FRESH_S:
            return h[1]
        go = h is not None and now - h[0] < HAS_MAX_S and not h[2]
        if go:
            h[2] = True
    if h is None or now - h[0] >= HAS_MAX_S:
        v = _has_now(root)
        with _lock:
            _has[root] = [time.monotonic(), v, False]
        return v
    if go:
        import contextvars                          # (with the request's context: a view-only server's look writes
        ctx = contextvars.copy_context()            # nothing into the project on this thread either)
        threading.Thread(target=ctx.run, args=(_has_refresh, root), daemon=True, name="has-users").start()
    return h[1]


# ---------------------------------------------------------------------------------------------- passwords
def hash_password(pw: str) -> dict:
    salt = secrets.token_bytes(16)
    h = hashlib.scrypt(pw.encode(), salt=salt, maxmem=64 * 1024 * 1024, **SCRYPT)
    return dict(alg="scrypt", n=SCRYPT["n"], r=SCRYPT["r"], p=SCRYPT["p"], salt=base64.b64encode(salt).decode(),
                hash=base64.b64encode(h).decode())


def check_password(u: dict, pw: str) -> bool:
    rec = (u or {}).get("pw") or {}
    if rec.get("alg") != "scrypt" or not pw:
        hashlib.scrypt(b"x", salt=b"0" * 16, maxmem=64 * 1024 * 1024, **SCRYPT)     # (the same time either way)
        return False
    try:
        h = hashlib.scrypt(str(pw).encode(), salt=base64.b64decode(rec["salt"]), n=int(rec["n"]), r=int(rec["r"]),
                           p=int(rec["p"]), dklen=len(base64.b64decode(rec["hash"])), maxmem=64 * 1024 * 1024)
    except (KeyError, ValueError, TypeError):
        return False
    return hmac.compare_digest(h, base64.b64decode(rec["hash"]))


def _check_new_password(pw: str):
    if not isinstance(pw, str) or len(pw) < MIN_PASSWORD:
        raise ValueError(f"a password needs at least {MIN_PASSWORD} characters")


def _clean_name(name: str) -> str:
    n = " ".join(str(name or "").split())
    if not n:
        raise ValueError("a name is needed")
    if len(n) > NAME_MAX:
        raise ValueError(f"a name of at most {NAME_MAX} characters")
    return n


def _norm(name: str) -> str:
    return " ".join(str(name or "").split()).casefold()


# ---------------------------------------------------------------------------------------------- roles
def can(u: dict | None, perm: str) -> bool:
    """Whether an enabled user may: read, edit, remove, manage (users, the project's settings), sign, dashboard (open
    another project, update the software, the account's clusters and machine settings)."""
    if not u or u.get("disabled"):
        return False
    role = u.get("role")
    if perm == "read":
        return role in ROLES
    if perm == "edit":
        return role in ("owner", "co_owner", "editor")
    if perm == "remove":
        return role in OWNERS or (role == "editor" and bool(u.get("can_remove")))
    if perm in ("manage", "dashboard"):
        return role in OWNERS
    if perm == "sign":
        return role in OWNERS or bool(u.get("can_sign"))
    return False


def perms(u: dict | None) -> dict:
    return {p: can(u, p) for p in ("read", "edit", "remove", "manage", "sign", "dashboard")}


# ---------------------------------------------------------------------------------------------- changing the list
@contextlib.contextmanager
def _locked(root: str):
    _ensure_dir(root)
    mode = 0o660 if group_shared(root) else 0o600
    try:
        fd = os.open(path(root, LOCK), os.O_RDWR | os.O_CREAT, mode)
    except PermissionError:                           # another account's lock file (a handover): made anew
        with contextlib.suppress(OSError):
            os.remove(path(root, LOCK))
        fd = os.open(path(root, LOCK), os.O_RDWR | os.O_CREAT, mode)
    try:
        from . import flocks as fcntl
        fcntl.flock(fd, fcntl.LOCK_EX)
        with _lock_local:
            yield
    finally:
        os.close(fd)


_lock_local = threading.RLock()


def _project(root_or_project):
    from .project import Project
    if hasattr(root_or_project, "root") and hasattr(root_or_project, "_db"):
        return root_or_project
    return Project(os.path.abspath(root_or_project))


def _commit(project, d: dict | None, action: str, details: dict, job=None):
    """Write the list (None: remove the file) and its audit entry in one step: the entry first, in the catalog's write
    transaction, then the file; the transaction commits after the file is written, and the old file comes back when
    anything fails (no list without its entry, no entry without its list)."""
    from . import audit
    root = project.root
    p = path(root)
    try:
        with open(p, "rb") as f:
            old = f.read()
    except (FileNotFoundError, PermissionError):     # (none; or another account's, put aside by the handover)
        old = None
    data = None if d is None else canon(d)
    details = dict(details, list_sha256=sha_of(data), list_sha256_before=sha_of(old), users=roster(d))
    try:
        with project._db() as c:
            seq = audit.append(c, action, job, details, remote=project.remote)
            if data is None:
                with contextlib.suppress(FileNotFoundError):
                    os.remove(p)
            else:
                _write_private(p, data)
    except BaseException:
        if old is not None:
            _write_private(p, old)
        elif data is not None:
            with contextlib.suppress(FileNotFoundError):
                os.remove(p)
        forget(root)
        raise
    forget(root)
    return seq


def _service_only(root: str):
    """The user list is changed by the account that runs the project (its dashboard, or that account's command
    line); another account - a lab member with group write access - takes the project over with a handover instead."""
    s = service(root)
    if s and s.get("account") != os_account():
        raise PermissionError(f"the project is run by the OS account {s['account']}: only that account changes its users "
                              f"(another account takes it over with `celeris handover {root}`)")


def _blank() -> dict:
    return dict(version=VERSION, settings=dict(session_timeout_min=0), users=[])


def _next_id(d: dict) -> str:
    n = 0
    for u in d.get("users", []):
        with contextlib.suppress(ValueError, KeyError):
            n = max(n, int(str(u["id"]).lstrip("u")))
    return f"u{n + 1}"


def _owners_left(d: dict) -> int:
    return sum(1 for u in d.get("users", []) if u.get("role") in OWNERS and not u.get("disabled"))


def _by(by: dict | None) -> dict:
    from . import audit
    a = audit.actor()
    return dict(id=(by or {}).get("id") or a.get("login_id"), name=(by or {}).get("name") or a.get("login") or a.get("user"))


def add_user(project, name: str, password: str, role: str = DEFAULT_ROLE, can_sign: bool = False,
             can_remove: bool = False, by: dict | None = None) -> dict:
    """A new user (name, password, role; can_sign / can_remove flags). The first user of a project is its owner
    whatever role is asked: adding it switches the project's logins on, and the account running this becomes the
    project's service account (service.json). Returns the user (no hash)."""
    project = _project(project)
    name = _clean_name(name)
    _check_new_password(password)
    if role not in ROLES:
        raise ValueError(f"role: one of {', '.join(ROLES)}")
    _service_only(project.root)
    with _locked(project.root):
        d = read(project.root)
        if d and d.get("unreadable"):
            raise PermissionError(f"the user list cannot be read: {d['unreadable']}")
        d = json.loads(json.dumps(d)) if d else _blank()
        first = not d["users"]
        if any(_norm(u["name"]) == _norm(name) for u in d["users"]):
            raise ValueError(f"there is a user {name} already (names are unique; disabled users keep theirs)")
        if first:
            role = "owner"
        u = dict(id=_next_id(d), name=name, role=role, can_sign=bool(can_sign) or role in OWNERS,
                 can_remove=bool(can_remove) or role in OWNERS, disabled=False, pw=hash_password(password), gen=1,
                 created=time.time(), by=_by(by)["name"])
        d["users"].append(u)
        _commit(project, d, "user.added", dict(user=public(u), first=first))
        if first and not service(project.root):
            set_service(project.root)
        return public(u)


def update_user(project, uid: str, by: dict | None = None, **changes) -> dict:
    """role / can_sign / can_remove / disabled of a user. At least one enabled owner or co-owner always stays; a
    disabled user keeps its entry (the audit trail still names that person) and its sessions end."""
    project = _project(project)
    allowed = {"role", "can_sign", "can_remove", "disabled"}
    bad = set(changes) - allowed
    if bad:
        raise ValueError(f"cannot change {', '.join(sorted(bad))} (only {', '.join(sorted(allowed))})")
    _service_only(project.root)
    with _locked(project.root):
        d = json.loads(json.dumps(read(project.root) or _blank()))
        u = next((x for x in d["users"] if x["id"] == uid), None)
        if u is None:
            raise KeyError(f"no user {uid}")
        before = public(u)
        if "role" in changes and changes["role"] not in ROLES:
            raise ValueError(f"role: one of {', '.join(ROLES)}")
        for k, v in changes.items():
            u[k] = v if k == "role" else bool(v)
        if u["role"] in OWNERS:                     # (owners can always sign and remove)
            u["can_sign"] = u["can_remove"] = True
        if _owners_left(d) < 1:
            raise ValueError("the project needs at least one enabled owner or co-owner: make another one first")
        if before == public(u):
            return before
        if changes.get("disabled") is True or (before.get("disabled") and changes.get("disabled") is False):
            u["gen"] = int(u.get("gen") or 1) + 1   # (sessions of a disabled - or re-enabled - user end)
        action = ("user.disabled" if u["disabled"] and not before.get("disabled") else
                  "user.enabled" if before.get("disabled") and not u["disabled"] else "user.changed")
        _commit(project, d, action, dict(user=u["id"], name=u["name"], before=before, after=public(u)))
        return public(u)


def set_password(project, uid: str, new: str, old: str | None = None, by: dict | None = None,
                 full: dict | None = None) -> dict:
    """A user's password: changed by the user (old given and checked) or reset by an owner (old None: the caller has
    checked the owner's right). Every session of that user ends. full: filled with the record as this change wrote it
    (the caller's new session is of this change, not of a list read again after it)."""
    project = _project(project)
    _check_new_password(new)
    _service_only(project.root)
    with _locked(project.root):
        d = json.loads(json.dumps(read(project.root) or _blank()))
        u = next((x for x in d["users"] if x["id"] == uid), None)
        if u is None:
            raise KeyError(f"no user {uid}")
        if old is not None and not check_password(u, old):
            time.sleep(1.0)
            raise PermissionError("the current password is wrong")
        u["pw"] = hash_password(new)
        u["gen"] = int(u.get("gen") or 1) + 1
        u.pop("needs_reset", None)
        _commit(project, d, "user.password_changed" if old is not None else "user.password_reset",
                dict(user=u["id"], name=u["name"]))
        if full is not None:
            full.update(json.loads(json.dumps(u)))
        return public(u)


def set_settings(project, session_timeout_min: float | None = None) -> dict:
    """The project's login settings: session_timeout_min (0: off, the default) - a session not used for that long
    ends."""
    project = _project(project)
    _service_only(project.root)
    with _locked(project.root):
        d = json.loads(json.dumps(read(project.root) or _blank()))
        if not d["users"]:
            raise ValueError("the project has no users: add one first")
        before = dict(d.get("settings") or {})
        s = dict(before)
        if session_timeout_min is not None:
            v = float(session_timeout_min)
            if not (0 <= v <= 7 * 24 * 60):
                raise ValueError("session timeout: 0 (off) to 10080 minutes")
            s["session_timeout_min"] = v
        if s == before:
            return s
        d["settings"] = s
        _commit(project, d, "users.settings_changed", dict(before=before, after=s))
        return s


def confirm(project, note: str = "") -> dict:
    """An owner accepts the user list as it is now (after a change outside Celeris, or its removal): recorded with the
    old and new SHA-256 (users.confirmed); logins as usual again. The file is touched so every process sees it."""
    from . import audit
    project = _project(project)
    _service_only(project.root)
    with _locked(project.root):
        st = state(project.root)
        try:
            with open(path(project.root), "rb") as f:
                data = f.read()
        except FileNotFoundError:
            data = None
        d = None if data is None else json.loads(data)
        with project._db() as c:
            audit.append(c, "users.confirmed", None, dict(list_sha256=sha_of(data), recorded_before=st.get("recorded"),
                                                         users=roster(d), note=note, removed=data is None),
                         remote=project.remote)
        if data is not None:
            os.utime(path(project.root))
        forget(project.root)
        return state(project.root)


# ---------------------------------------------------------------------------------------------- logging in
def find(root: str, name: str) -> dict | None:
    return next((u for u in users_of(root) if _norm(u["name"]) == _norm(name)), None)


def get(root: str, uid: str) -> dict | None:
    return next((u for u in users_of(root) if u.get("id") == uid), None)


def authenticate(root: str, name: str, password: str, client: str = "") -> dict | None:
    """The enabled user of that name whose password this is (in a mismatch state only owners / co-owners), else None
    (the same time either way: a wrong name costs a hash too). client: the address the try came from - wrong passwords
    are counted per name and address, so the waits slow the source that guesses and nobody else: counted per name
    alone, one wrong try a minute from anywhere kept a user out, the right password refused with the rest."""
    root = os.path.abspath(root)
    key = (root, _norm(name), str(client or ""))
    n, last = _fails.get(key, (0, 0.0))
    if n >= FAIL_FREE and time.time() - last < min(FAIL_MAX_WAIT_S, 2.0 ** (n - FAIL_FREE)):
        return None                                 # (too many wrong passwords for this name from there: wait)
    st = state(root)                                # (one snapshot: the user is read from the list that was judged)
    u = user_of(st, name=name)
    ok = check_password(u, password) if u else check_password({}, password)
    if ok and u and not u.get("disabled") and not st["missing"] and not (st["mismatch"] and not _recorded_owner(st, u)):
        _fails.pop(key, None)
        return u
    if len(_fails) > 4096:
        _fails.clear()
    _fails[key] = (n + 1, time.time())
    return None


_fails: dict = {}                     # (root, name, client address) -> (wrong passwords in a row, time of the last)
FAIL_FREE = 5                         # after this many in a row, each try waits 1, 2, 4 ... s (at most FAIL_MAX_WAIT_S)
FAIL_MAX_WAIT_S = 60.0


def keys_dir() -> str:
    """Where this OS account keeps the session keys of the projects it serves: CELERIS_SESSION_KEYS, else
    session_keys/ in the user's Celeris folder (CELERIS_CONFIG_DIR, ~/.config/celeris). Outside the project on purpose:
    no file of the project (which the dashboard serves, and which a lab group may write) can give or plant the key."""
    d = os.environ.get("CELERIS_SESSION_KEYS") or os.path.join(
        os.environ.get("CELERIS_CONFIG_DIR") or os.path.join("~", ".config", "celeris"),
        "session_keys")
    return os.path.expanduser(d)


_keys: dict = {}


def session_key(root: str) -> bytes:
    """The key this account signs root's session cookies with (made on first use, mode 0600 in a 0700 folder; a key
    file another account owns or others can write is refused, not used)."""
    root = os.path.abspath(root)
    if root in _keys:
        return _keys[root]
    d = keys_dir()
    os.makedirs(d, mode=0o700, exist_ok=True)
    from . import winacl
    why = winacl.ensure(d)                  # (Windows: modes protect nothing - a private access list, or refused)
    if why:
        raise PermissionError(f"{why}: the session keys are not kept there")
    p = os.path.join(d, hashlib.sha256(root.encode()).hexdigest()[:32] + ".key")
    if not os.path.exists(p):
        try:
            fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            winacl.protect(p)
            with os.fdopen(fd, "w") as f:
                f.write(secrets.token_hex(32))
        except FileExistsError:
            pass
    st = os.stat(p)
    # POSIX only: Windows has no mode bits (os.stat reports every file as 0o666) and keeps the user's profile folder
    # private by its ACLs, so the check would refuse every key there
    if os.name != "nt" and ((hasattr(os, "getuid") and st.st_uid != os.getuid()) or st.st_mode & 0o077):
        raise PermissionError(f"the session key {p} is not this account's alone (owner or mode): refused")
    why = winacl.ensure(p)                  # (Windows: its owner and access list instead)
    if why:
        raise PermissionError(f"the session key {why}: refused")
    with open(p, encoding="utf-8") as f:
        k = f.read().strip().encode()
    if len(k) < 32:
        raise PermissionError(f"the session key {p} is empty or short: refused")
    _keys[root] = k
    return k


def new_session_key(root: str):
    """A new key for root: every session signed with the old one ends (a handover)."""
    root = os.path.abspath(root)
    _keys.pop(root, None)
    p = os.path.join(keys_dir(), hashlib.sha256(root.encode()).hexdigest()[:32] + ".key")
    with contextlib.suppress(OSError):
        os.remove(p)


def cookie_name(root: str) -> str:
    """Sessions are per project: the dashboard can switch projects, and a project with users needs its own login."""
    return "celeris_p_" + hashlib.sha256(os.path.abspath(root).encode()).hexdigest()[:12]


def _mac(key: bytes, payload: str) -> str:
    return hmac.new(key, payload.encode(), hashlib.sha256).hexdigest()[:40]


def make_token(root: str, u: dict, now: float | None = None, issued: float | None = None) -> str:
    now = time.time() if now is None else now
    issued = max(int(issued or now), not_before(root, u["id"]))    # (a login in the second of a logout is a new session)
    payload = f"{u['id']}.{int(u.get('gen') or 1)}.{issued}.{int(max(now, issued))}"
    return payload + "." + _mac(session_key(root), payload)


def read_token(root: str, token: str, now: float | None = None) -> tuple[dict | None, bool, int]:
    """(user, renew, issued) of a session token: the user when the token is genuine, the user enabled, its password
    not changed since (gen), within SESSION_DAYS and the project's timeout; renew: time to send a new cookie (the
    timeout's sliding window)."""
    now = time.time() if now is None else now
    try:
        uid, gen, issued, last, mac = str(token or "").split(".")
        payload = f"{uid}.{gen}.{issued}.{last}"
        issued, last = int(issued), int(last)
    except ValueError:
        return None, False, 0
    if not hmac.compare_digest(mac.encode("utf-8", "replace"), _mac(session_key(root), payload).encode()):
        return None, False, 0
    st = state(root)
    u = user_of(st, uid=uid)
    if u is None or u.get("disabled") or int(u.get("gen") or 1) != int(gen) or st["missing"]:
        return None, False, 0
    if st["mismatch"] and not _recorded_owner(st, u):
        return None, False, 0
    if now - issued > SESSION_DAYS * 86400 or issued < not_before(root, uid):      # (logged out since: end_sessions)
        return None, False, 0
    t = st["timeout_min"]
    if t and now - last > t * 60:
        return None, False, 0
    return u, bool(t) and now - last > REFRESH_S, issued


_logins: dict = {}                    # root -> (logins.json stat key, its content)


def _logins_cached(root: str) -> dict:
    p = path(root, LOGINS)
    key = _stat_key(p)
    with _lock:
        hit = _logins.get(root)
    if hit is not None and hit[0] == key:
        return hit[1]
    d = logins(root) if key is not None else {}
    d = d if isinstance(d, dict) else {}
    with _lock:
        _logins[root] = (key, d)
    return d


def not_before(root: str, uid: str) -> int:
    """Sessions of this user issued before this time (s) have ended (end_sessions); 0: none ended."""
    try:
        return int((_logins_cached(os.path.abspath(root)).get(uid) or {}).get("not_before") or 0)
    except (TypeError, ValueError, AttributeError):
        return 0


def end_sessions(root: str, u: dict):
    """Logout: every session of this user issued so far ends (in every browser: the cookie is a signed token, no
    record of one session is kept). Its time is kept beside the last login (logins.json: not part of the list, so the
    list's hash does not change with a logout); a password change ends them through the list (gen)."""
    root = os.path.abspath(root)
    p = path(root, LOGINS)
    with _locked(root):
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            d = {}
        d = d if isinstance(d, dict) else {}
        d[u["id"]] = dict(d.get(u["id"]) or {}, not_before=int(time.time()) + 1)
        _write_private(p, json.dumps(d, indent=1).encode())
    with _lock:
        _logins.pop(root, None)


def note_login(root: str, u: dict, client: str | None = None):
    """The user's last login (logins.json: outside the list, so its hash does not change with every login)."""
    p = path(root, LOGINS)
    with _locked(root):
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            d = {}
        d = d if isinstance(d, dict) else {}
        d[u["id"]] = dict(d.get(u["id"]) or {}, t=time.time(), client=client or "")      # (not_before kept)
        with contextlib.suppress(OSError):
            _write_private(p, json.dumps(d, indent=1).encode())


def logins(root: str) -> dict:
    try:
        with open(path(root, LOGINS), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


# ---------------------------------------------------------------------------------------------- the service account
def os_account() -> str:
    try:
        return getpass.getuser()
    except Exception:                                   # noqa: BLE001
        return f"uid {os.getuid()}" if hasattr(os, "getuid") else "unknown"


def service(root: str) -> dict | None:
    """{account, uid, host, since, by}: the OS account that runs this project's dashboard and jobs (set when its first
    user is added, changed only by a handover); None for a project without one."""
    try:
        with open(path(root, SERVICE), encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) and d.get("account") else None
    except (OSError, ValueError):
        return None


def set_service(root: str, account: str | None = None, why: str = "first user") -> dict:
    _ensure_dir(root)
    d = dict(account=account or os_account(), uid=os.getuid() if hasattr(os, "getuid") else None,
             host=socket.gethostname(), since=time.time(), why=why)
    _write_private(path(root, SERVICE), json.dumps(d, indent=1).encode(), 0o664 if group_shared(root) else 0o644)
    return d


def serve_refusal(root: str) -> str:
    """Why this OS account must not serve the project ("" when it may): a project with users is run by its service
    account only (a handover makes another account that)."""
    if not has_users(root):
        return ""
    s = service(root)
    if not s or s.get("account") == os_account():
        return ""
    return (f"the project {root} is run by the OS account {s['account']} (since "
            f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(float(s.get('since') or 0)))}): its dashboard and jobs run as "
            f"that account. Ask its owner, or take it over with `celeris handover {root}` (docs/multi-user.md)")


# ---------------------------------------------------------------------------------------------- group setup, umask
def apply_umask(root: str):
    """A group-shared project: files this process writes stay group-readable and -writable (umask 002)."""
    if group_shared(root):
        os.umask(0o002)


def share_with_group(root: str, group: str, log=print) -> dict:
    """The project's folders and files given to a group (your laboratory's, for example): group set, group read / write, folders setgid
    (new files inherit the group). Run as an account that belongs to the group."""
    import grp
    try:
        gid = grp.getgrnam(group).gr_gid
    except KeyError:
        raise ValueError(f"no group {group!r} on this machine") from None
    n, bad = 0, []
    for dp, dn, fn in os.walk(root):
        for x in [dp] + [os.path.join(dp, f) for f in fn]:
            try:
                if os.path.islink(x):
                    continue
                os.chown(x, -1, gid)
                m = os.stat(x).st_mode
                if stat.S_ISDIR(m):
                    os.chmod(x, (m | stat.S_IRWXG | stat.S_ISGID) & 0o7777)
                elif os.path.basename(x) in (FILE, LOGINS) and os.path.basename(dp).startswith(DIR):
                    pass                              # (password hashes: never group-readable, not even during the
                else:                                 # walk, nor in a handover's .celeris.before-handover-* copy)
                    os.chmod(x, (m | stat.S_IRGRP | stat.S_IWGRP) & 0o7777)
                n += 1
            except OSError as e:
                bad.append(f"{x}: {e.strerror}")
    for f in (FILE, LOGINS):                          # (the list stays the owner's alone)
        with contextlib.suppress(OSError):
            os.chmod(path(root, f), 0o600)
    with contextlib.suppress(OSError):
        if os.path.isdir(folder(root)):
            os.chmod(folder(root), 0o3770)
    apply_umask(root)
    if bad:
        log(f"[group] {len(bad)} not changed: {'; '.join(bad[:5])}")
    return dict(group=group, gid=gid, changed=n, problems=bad[:50])


# ---------------------------------------------------------------------------------------------- handover
def roster_from_audit(project) -> list[dict]:
    """The last recorded user list without passwords (each list entry carries it): what a handover rebuilds when the
    old account's list cannot be read."""
    from . import audit
    for e in audit.entries(project, newest_first=True, limit=2000):
        if e["action"] in LIST_ACTIONS and isinstance(e["details"].get("users"), list):
            return e["details"]["users"]
    return []


def handover(root: str, owner: str, password: str | None = None, force: bool = False, log=print) -> dict:
    """Make this OS account the one that runs the project's dashboard and jobs from now on (another account than the
    service account, with group write access to the project folder), recorded as project.handover (old and new
    account, host, time, forced). Refused while the old account's dashboard serves the project (catalog owner
    record) unless force. owner: the Celeris user who becomes the project's owner - an existing co-owner (password
    None: theirs stays) or a new name (password needed). The list is kept when this account can read it; otherwise it is
    rebuilt from the audit trail's last roster with every password cleared (each user's password is then reset by the
    new owner). A new session key ends every session."""
    from . import audit, catalogdb
    root = os.path.abspath(root)
    me = os_account()
    old = service(root)
    if old and old.get("account") == me:
        raise ValueError(f"the project is already run by {me}: nothing to hand over")
    for p in (root, os.path.join(root, "project.db"), os.path.join(root, "jobs")):
        if not os.access(p, os.W_OK):
            raise PermissionError(f"{me} cannot write {p}: the project folder must be group-writable for the lab group "
                                  "(docs/multi-user.md, 'Group setup')")
    rec = catalogdb.owner(root) or {}
    live = bool(rec) and catalogdb._owner_live(rec) and rec.get("user") != me
    if live and not force:
        raise RuntimeError(f"the dashboard of {rec.get('user') or 'another account'} (pid {rec.get('pid')} on "
                           f"{rec.get('host')}) still serves the project: stop it first, or --force")
    from .project import Project
    prj = Project(root)
    try:
        with open(path(root), "rb") as f:
            d = json.loads(f.read())
        kept = True
    except FileNotFoundError:
        d, kept = _blank(), True
    except (PermissionError, ValueError):
        users = roster_from_audit(prj)
        d = _blank()
        for u in users:
            d["users"].append(dict({k: v for k, v in u.items() if k != "pw_fp"}, pw={}, gen=1, needs_reset=True))
        kept = False
    owner = _clean_name(owner)
    u = next((x for x in d["users"] if _norm(x["name"]) == _norm(owner)), None)
    if u is None:
        if not password:
            raise ValueError(f"no user {owner}: a new owner needs a password")
        _check_new_password(password)
        u = dict(id=_next_id(d), name=owner, role="owner", can_sign=True, can_remove=True, disabled=False,
                 pw=hash_password(password), gen=1, created=time.time(), by=me)
        d["users"].append(u)
    else:
        if u.get("role") not in OWNERS and kept:
            raise ValueError(f"{owner} is a {u.get('role')}: only a co-owner (or a new user) takes the project over")
        if password:
            _check_new_password(password)
            u["pw"] = hash_password(password)
            u.pop("needs_reset", None)
        elif not (u.get("pw") or {}).get("hash"):
            raise ValueError(f"{owner}'s password could not be kept (the old list is not readable): give a new one")
        u.update(role="owner", can_sign=True, can_remove=True, disabled=False)
        u["gen"] = int(u.get("gen") or 1) + 1
    for x in d["users"]:                            # one owner: the others who were owners stay co-owners
        if x is not u and x.get("role") == "owner":
            x["role"] = "co_owner"
    aside = None
    if os.path.isdir(folder(root)):                 # the old account's folder - its files sticky, not replaceable one
        # by one - kept beside it whole; a new one is made for this account
        aside = folder(root) + f".before-handover-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
        pathmap.replace(folder(root), aside)
        forget(root)
    with _locked(root):
        new_session_key(root)                       # (a new key: every session of the old one ends)
        _commit(prj, d, "project.handover", dict(
            old_account=(old or {}).get("account") or rec.get("user") or None, new_account=me, host=socket.gethostname(),
            forced=bool(force and live), dashboard_was_live=live, owner=dict(id=u["id"], name=u["name"]),
            list_kept=kept, passwords_cleared=[x["name"] for x in d["users"] if x.get("needs_reset")],
            old_folder=os.path.basename(aside) if aside else None))
        set_service(root, me, why="handover")
    audit.anchor(prj, why="handover")
    log(f"[handover] {root} is now run by {me}; owner {u['name']}" + ("" if kept else
        f" (the old list was not readable: passwords of {', '.join(x['name'] for x in d['users'] if x.get('needs_reset'))} "
        "must be reset on Project > People)"))
    return dict(account=me, owner=public(u), list_kept=kept, forced=bool(force and live))


# ---------------------------------------------------------------------------------------------- command line
def cli(argv) -> int:
    """celeris users ROOT [list | add NAME [--role R] [--can-sign] [--can-remove] | reset NAME | disable NAME |
                          enable NAME | role NAME ROLE | timeout MINUTES | confirm [--note T]]
    celeris handover ROOT [--user NAME] [--force]
    celeris group ROOT GROUP
    (passwords are asked on the terminal; these run as the OS account, as the CLI always does)."""
    import argparse
    from . import audit
    audit.set_default("cli")
    cmd, rest = argv[0], argv[1:]
    if cmd == "handover":
        ap = argparse.ArgumentParser(prog="celeris handover", description="make this OS account the one that runs the "
                                     "project's dashboard and jobs (docs/multi-user.md)")
        ap.add_argument("root")
        ap.add_argument("--user", default=None, help="the Celeris user who becomes owner (an existing co-owner, or a new "
                                                   "name: its password is asked)")
        ap.add_argument("--force", action="store_true", help="even while the old account's dashboard serves it (recorded)")
        a = ap.parse_args(rest)
        name = a.user or input("Celeris user who becomes the owner (an existing co-owner, or a new name): ").strip()
        pw = None
        u = find(a.root, name) if read(a.root) and not (read(a.root) or {}).get("unreadable") else None
        if u is None or not (u.get("pw") or {}).get("hash"):
            pw = _ask_new(name)
        handover(a.root, name, pw, force=a.force)
        return 0
    if cmd == "group":
        ap = argparse.ArgumentParser(prog="celeris group", description="give the project folder to a group (your laboratory's, for example)")
        ap.add_argument("root")
        ap.add_argument("group")
        a = ap.parse_args(rest)
        r = share_with_group(os.path.abspath(a.root), a.group)
        print(f"{r['changed']} folders / files given to {a.group}; {len(r['problems'])} not")
        return 1 if r["problems"] else 0
    ap = argparse.ArgumentParser(prog="celeris users", description="the people of a project (docs/multi-user.md)")
    ap.add_argument("root")
    ap.add_argument("what", nargs="?", default="list",
                    choices=("list", "add", "reset", "disable", "enable", "role", "timeout", "confirm"))
    ap.add_argument("args", nargs="*")
    ap.add_argument("--role", default=DEFAULT_ROLE, choices=ROLES)
    ap.add_argument("--can-sign", action="store_true")
    ap.add_argument("--can-remove", action="store_true")
    ap.add_argument("--note", default="")
    a = ap.parse_args(rest)
    root = os.path.abspath(a.root)
    from .project import Project
    prj = Project(root)

    def who(name):
        u = find(root, name)
        if u is None:
            raise SystemExit(f"no user {name}")
        return u
    if a.what == "list":
        st = state(root)
        print(f"{root}: " + ("logins on" if st["on"] else "no users (no login)")
              + (" - THE LIST BELONGS TO ANOTHER OS ACCOUNT (no login until `celeris handover`)" if st.get("foreign")
                 else " - THE LIST WAS CHANGED OUTSIDE CELERIS (confirm it)" if st["mismatch"] else "")
              + (" - THE LIST IS MISSING (confirm to go on without users)" if st["missing"] else ""))
        last = logins(root)
        for u in (getattr(st, "list", None) or {}).get("users") or []:       # (the list that was judged above)
            t = (last.get(u["id"]) or {}).get("t")
            print(f"  {u['id']:<4} {u['name']:<24} {ROLE_NAMES.get(u['role'], u['role']):<9} "
                  f"{'sign ' if can(u, 'sign') else '     '}{'remove ' if can(u, 'remove') else '       '}"
                  f"{'DISABLED ' if u.get('disabled') else ''}"
                  f"{('last login ' + time.strftime('%Y-%m-%d %H:%M', time.localtime(t))) if t else ''}")
        s = service(root)
        if s:
            print(f"  runs as the OS account {s['account']}")
        return 0
    if a.what == "add":
        if not a.args:
            raise SystemExit("celeris users ROOT add NAME")
        u = add_user(prj, a.args[0], _ask_new(a.args[0]), a.role, a.can_sign, a.can_remove)
        print(f"added {u['name']} ({ROLE_NAMES[u['role']]})")
        return 0
    if a.what == "reset":
        u = who(a.args[0])
        set_password(prj, u["id"], _ask_new(u["name"]))
        print(f"password of {u['name']} reset; their sessions ended")
        return 0
    if a.what in ("disable", "enable"):
        u = who(a.args[0])
        update_user(prj, u["id"], disabled=a.what == "disable")
        print(f"{u['name']} {a.what}d")
        return 0
    if a.what == "role":
        u = who(a.args[0])
        update_user(prj, u["id"], role=a.args[1])
        print(f"{u['name']} is now {ROLE_NAMES[a.args[1]]}")
        return 0
    if a.what == "timeout":
        print(set_settings(prj, float(a.args[0])))
        return 0
    if a.what == "confirm":
        st = confirm(prj, a.note)
        print("confirmed: " + ("logins on" if st["on"] else "no users"))
        return 0
    return 1


def _ask_new(name: str) -> str:
    a = getpass.getpass(f"New password for {name}: ")
    b = getpass.getpass("The same again: ")
    if a != b:
        raise SystemExit("the two passwords differ")
    _check_new_password(a)
    return a
