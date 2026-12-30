# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard's password, its sessions and its login links (every
dashboard has a password).

Password. An explicit one - CELERIS_WEB_PASSWORD, else the first line of
CELERIS_WEB_PASSWORD_FILE (--password-file) - is used as given. Without one, a dashboard uses this account's generated
password: made once (four groups of five letters and digits, about 99 bits), kept in <config>/dashboard/password (mode
0600 in a 0700 folder; config = CELERIS_CONFIG_DIR, else ~/.config/celeris) and the same for every dashboard of the
account, so a restart (an update's exec, a crash, the same command again) keeps it. It is printed when the dashboard
starts at a terminal (a pipe, a file or a service manager's journal gets where to find it instead) and by `celeris web
--show-password`. CELERIS_WEB_NO_PASSWORD=1
starts a dashboard without one (tests, embedded use); the same-account check then guards localhost.

Sessions. A login gets a random session id, the cookie; the server keeps only its SHA-256, with the times it was made
and last used, in <config>/dashboard/sessions-<host>-<port>.json (0600). A restart therefore keeps the logins; Logout
ends the session it is sent with; a session unused for SESSION_IDLE_S, or older than SESSION_MAX_S, ends; another
password ends every session (the file holds a salted mark of the password it was made for).

Login links. /login?token=<expiry>.<nonce>.<mac>, mac = HMAC-SHA256(password, "<expiry>.<nonce>"): whoever knows the
password can make one (the start-up message, --open, --show-password); each is good once (its nonce is kept until it
expires) and only until its expiry. The page exchanges it for a session cookie and drops it from the address bar.

Scripts and tests that talk to a running dashboard send the password in an X-Celeris-Password header: client_headers()
(the explicit password of their environment, else the account's generated one), with X-Celeris-Client: a change with
neither an Origin nor a Referer is taken only with a header of the dashboard's own (webapp.change_allowed).
"""
from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import secrets
import socket
import stat
import threading
import time
from . import pathmap

NO_PASSWORD_ENV = "CELERIS_WEB_NO_PASSWORD"
SESSION_IDLE_S = 14 * 86400            # a session not used for two weeks ends (sliding: each use renews it)
SESSION_MAX_S = 90 * 86400             # and any session after 90 days
TOUCH_S = 3600.0                       # a session's last use is written at most once an hour
LEGACY_S = 30 * 86400                  # the cookies of before (HMAC of the password, max-age 30 days): taken for this
#                                        long after the first start with server-side sessions, each one exchanged for
#                                        a session on its first use (dashboards with a password see no change)
LINK_START_S = 24 * 3600               # the start-up message's login link
LINK_OPEN_S = 120                      # --open's (the browser opens it at once)
LINK_SHOW_S = 600                      # --show-password's
LINK_MAX_S = 7 * 86400                 # no link is taken that claims to live longer
MAX_SESSIONS = 500
ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"     # no i l o 0 1: read off a terminal and typed


# ---------------------------------------------------------------------------------------------- where
def config_dir() -> str:
    return os.path.expanduser(os.environ.get("CELERIS_CONFIG_DIR")
                              or os.path.join("~", ".config", "celeris"))


def private_dir(create: bool = True) -> str:
    """<config>/dashboard: this account's own folder (0700). An existing one that is a link or another account's is
    refused (PermissionError); one this account owns with wider rights is made 0700."""
    d = os.path.join(config_dir(), "dashboard")
    if create:
        os.makedirs(config_dir(), exist_ok=True)
        with contextlib.suppress(FileExistsError):
            os.mkdir(d, 0o700)
    st = os.lstat(d)
    if not stat.S_ISDIR(st.st_mode) or (hasattr(os, "getuid") and st.st_uid != os.getuid()):
        raise PermissionError(f"{d} is not a folder of this account: refused (remove it)")
    if st.st_mode & 0o077 and os.name != "nt":
        os.chmod(d, 0o700)
    from . import winacl
    why = winacl.ensure(d)                  # (Windows: modes protect nothing - its own private access list, repaired)
    if why:
        raise PermissionError(f"{why}: this folder holds the dashboard's password and logins, and could not be made "
                              "private to this account (fix its access rights, or set CELERIS_CONFIG_DIR elsewhere)")
    return d


def password_path() -> str:
    return os.path.join(config_dir(), "dashboard", "password")


def session_path(port) -> str:
    host = "".join(c if c.isalnum() or c in "-_." else "_" for c in socket.gethostname()) or "host"
    return os.path.join(private_dir(), f"sessions-{host}-{int(port)}.json")


def _own_file(p: str) -> bool:
    """p is a regular file of this account (not a link), private (made 0600 when it was wider)."""
    try:
        st = os.lstat(p)
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(st.st_mode) or (hasattr(os, "getuid") and st.st_uid != os.getuid()):
        raise PermissionError(f"{p} is not a file of this account: refused (remove it)")
    if st.st_mode & 0o077 and os.name != "nt":
        os.chmod(p, 0o600)
    from . import winacl
    why = winacl.ensure(p)                  # (Windows: another account's file, or one others may read: repaired or refused)
    if why:
        raise PermissionError(f"{why}: refused (remove it)")
    return True


def _write_private(p: str, text: str):
    """text into p atomically, mode 0600 from the start."""
    tmp = f"{p}.tmp{os.getpid()}.{threading.get_ident()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        from . import winacl
        winacl.protect(tmp)                 # (Windows: the private list before the secret is written into it)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        pathmap.replace(tmp, p)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp)
        raise


# ---------------------------------------------------------------------------------------------- the password
def explicit() -> str:
    """The password given to this process: CELERIS_WEB_PASSWORD, else the first line of the file
    CELERIS_WEB_PASSWORD_FILE names; "" when none."""
    pw = os.environ.get("CELERIS_WEB_PASSWORD") or ""
    f = os.environ.get("CELERIS_WEB_PASSWORD_FILE") or ""
    if not pw and f:
        with open(os.path.expanduser(f), encoding="utf-8") as fh:
            pw = fh.readline().strip()
    return pw


def opted_out() -> bool:
    """CELERIS_WEB_NO_PASSWORD asks for no password - ignored when the administrator's policy requires one
    (siteconfig: dashboard_password: required)."""
    v = os.environ.get(NO_PASSWORD_ENV) or ""
    if v.strip().lower() not in ("1", "true", "yes", "on"):
        return False
    from . import siteconfig
    return siteconfig.allowed("dashboard_password")


def new_password() -> str:
    return "-".join("".join(secrets.choice(ALPHABET) for _ in range(5)) for _ in range(4))


def generated(create: bool = True) -> str:
    """This account's dashboard password (made on first use when create); "" when there is none and not create."""
    p = password_path()
    if not _own_file(p):
        if not create:
            return ""
        private_dir()
        try:
            fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)   # (two dashboards starting at once: one makes it)
            from . import winacl
            winacl.protect(p)               # (Windows: the private list before the password is written into it)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(new_password() + "\n")
        except FileExistsError:
            pass
        _own_file(p)
    for _ in range(20):                     # (another dashboard made it a moment ago and has not written it yet: wait)
        with open(p, encoding="utf-8") as f:
            pw = f.readline().strip()
        if pw:
            break
        time.sleep(0.1)
    if len(pw) < 12:
        raise PermissionError(f"{p}: the password in it is empty or short: remove the file to make a new one")
    return pw


def resolve() -> tuple[str, str]:
    """(password, kind) a dashboard starts with: kind explicit (given), generated (this account's), or none
    (CELERIS_WEB_NO_PASSWORD)."""
    pw = explicit()
    if pw:
        return pw, "explicit"
    if opted_out():
        return "", "none"
    return generated(), "generated"


def client_password() -> str:
    """For scripts and tests talking to a running dashboard of this account: the explicit password of their
    environment, else the generated one ("" if none was ever made)."""
    try:
        return explicit() or generated(create=False)
    except OSError:
        return ""


SCRIPT_HEADER = "X-Celeris-Client"       # a script's changes carry it (webapp.change_allowed): no password needed


def client_headers() -> dict:
    """The headers of a script's requests to this account's dashboard: X-Celeris-Client (a change without an Origin is
    taken only with a header of the dashboard's own) and X-Celeris-Password when there is a password."""
    pw = client_password()
    return {SCRIPT_HEADER: "script", **({"X-Celeris-Password": pw} if pw else {})}


# ---------------------------------------------------------------------------------------------- login links
# A link travels in an address (browser history, a terminal's scroll-back, a proxy's log), so what signs it must not
# be the password itself: with HMAC(password, ...) one link seen allowed guessing a short password given with
# --password-file at the speed of a hash. The key is derived from the password by a memory-hard function, once per
# process and password: each guess against a link then costs what a guess against a stored password hash costs. A
# process of the same account that knows the password (--show-password, scripts: browser_login) makes the same key.
_LINK_KDF = dict(n=1 << 15, r=8, p=1, dklen=32, maxmem=1 << 26)
_link_keys: dict = {}
_link_keys_lock = threading.Lock()


def _link_key(password: str) -> bytes:
    with _link_keys_lock:
        k = _link_keys.get(password)
        if k is None:
            pw = password.encode()
            try:
                k = hashlib.scrypt(pw, salt=b"celeris-login-link", **_LINK_KDF)
            except (AttributeError, ValueError):       # (a Python built without it: the iterated hash)
                k = hashlib.pbkdf2_hmac("sha256", pw, b"celeris-login-link", 600_000)
            if len(_link_keys) > 16:                   # (a few passwords at most in one process)
                _link_keys.clear()
            _link_keys[password] = k
        return k


def _link_mac(password: str, body: str) -> str:
    return hmac.new(_link_key(password), b"celeris-login-link:" + body.encode(), hashlib.sha256).hexdigest()[:40]


def make_link(password: str, ttl_s: float, now: float | None = None) -> str:
    exp = int((time.time() if now is None else now) + ttl_s)
    body = f"{exp}.{secrets.token_hex(8)}"
    return f"{body}.{_link_mac(password, body)}"


def link_parts(password: str, token: str, now: float | None = None):
    """(nonce, expiry) of a genuine link token that has not expired, else None."""
    now = time.time() if now is None else now
    try:
        exp, nonce, mac = str(token or "").split(".")
        exp_i = int(exp)
    except ValueError:
        return None
    if not password or not hmac.compare_digest(mac.encode("utf-8", "replace"),
                                               _link_mac(password, f"{exp}.{nonce}").encode()):
        return None
    if exp_i < now or exp_i > now + LINK_MAX_S:
        return None
    return nonce, exp_i


def login_url(base: str, password: str, ttl_s: float, nxt: str = "/project") -> str:
    from urllib.parse import quote
    return f"{base.rstrip('/')}/login?token={make_link(password, ttl_s)}&next={quote(nxt)}"


def safe_to_print(stream) -> bool:
    """A secret may go to this output: a terminal only. A pipe or a file (a service manager's journal, > web.log) keeps
    it for as long as the log is kept, for whoever reads the log: it gets a note where to find the password instead."""
    try:
        return bool(stream.isatty())
    except (OSError, ValueError, AttributeError):
        return False


# ---------------------------------------------------------------------------------------------- sessions
def _hash(token: str) -> str:
    return hashlib.sha256(str(token).encode("utf-8", "replace")).hexdigest()


def _mark(salt: str, password: str) -> str:
    return hmac.new(salt.encode(), b"celeris-password:" + password.encode(), hashlib.sha256).hexdigest()


class Sessions:
    """The logins of one dashboard (see the module's text). path None: kept in memory only."""

    def __init__(self, path: str | None, password: str, legacy: bool = False, now: float | None = None):
        self.path, self.lock = path, threading.Lock()
        now = time.time() if now is None else now
        d, existed = self._read()
        salt = d.get("salt") if isinstance(d.get("salt"), str) else secrets.token_hex(16)
        mark = _mark(salt, password)
        if d.get("mark") != mark:                      # a new file, or another password: no session goes on
            d = dict(salt=salt, mark=mark, sessions={}, used={},
                     legacy_until=now + LEGACY_S if legacy and not existed else 0.0)
        self.d = d
        self.d.setdefault("sessions", {})
        self.d.setdefault("used", {})
        self.warned = False
        self._save()

    def _read(self):
        if not self.path:
            return {}, False
        try:
            if not _own_file(self.path):
                return {}, False
            with open(self.path, encoding="utf-8") as f:
                d = json.load(f)
            return (d if isinstance(d, dict) else {}), True
        except (OSError, ValueError):
            return {}, True

    def _save(self, now: float | None = None):
        now = time.time() if now is None else now
        s = self.d["sessions"]
        for h in [h for h, (t0, last, *_r) in s.items() if now - last > SESSION_IDLE_S or now - t0 > SESSION_MAX_S]:
            s.pop(h)
        if len(s) > MAX_SESSIONS:
            for h in sorted(s, key=lambda h: s[h][1])[:len(s) - MAX_SESSIONS]:
                s.pop(h)
        u = self.d["used"]
        for n in [n for n, exp in u.items() if exp < now]:
            u.pop(n)
        if not self.path:
            return
        try:
            _write_private(self.path, json.dumps(self.d))
        except OSError as e:
            if not self.warned:
                self.warned = True
                print(f"WARNING: the dashboard's logins could not be saved ({e}): they end when it restarts", flush=True)

    def new(self, now: float | None = None) -> str:
        now = time.time() if now is None else now
        tok = secrets.token_urlsafe(32)
        with self.lock:
            self.d["sessions"][_hash(tok)] = [now, now]
            self._save(now)
        return tok

    def valid(self, token: str, now: float | None = None) -> bool:
        if not token:
            return False
        now = time.time() if now is None else now
        h = _hash(token)
        with self.lock:
            rec = self.d["sessions"].get(h)
            if rec is None:
                return False
            if now - rec[1] > SESSION_IDLE_S or now - rec[0] > SESSION_MAX_S:
                self.d["sessions"].pop(h, None)
                self._save(now)
                return False
            if now - rec[1] > TOUCH_S:
                rec[1] = now
                self._save(now)
        return True

    def drop(self, token: str):
        with self.lock:
            if self.d["sessions"].pop(_hash(token or ""), None) is not None:
                self._save()

    def drop_all(self):
        with self.lock:
            self.d["sessions"].clear()
            self.d["legacy_until"] = 0.0
            self._save()

    def legacy_open(self, now: float | None = None) -> bool:
        return (time.time() if now is None else now) < float(self.d.get("legacy_until") or 0)

    def end_legacy(self):
        with self.lock:
            if self.d.get("legacy_until"):
                self.d["legacy_until"] = 0.0
                self._save()

    def use_link(self, password: str, token: str, now: float | None = None) -> bool:
        """A login link's token, good once: True (and spent) when genuine, unexpired and not used before."""
        now = time.time() if now is None else now
        got = link_parts(password, token, now)
        if got is None:
            return False
        nonce, exp = got
        with self.lock:
            if nonce in self.d["used"]:
                return False
            self.d["used"][nonce] = exp
            self._save(now)
        return True

    def count(self) -> int:
        return len(self.d["sessions"])


# ---------------------------------------------------------------------------------------------- scripts
def script_auth(base_url: str):
    """For a script talking to a running dashboard at base_url with urllib: every urllib.request.urlopen to that host
    and port carries X-Celeris-Client and X-Celeris-Password (client_password: this environment's explicit password,
    else the account's generated one; none without one); requests to anything else do not get them."""
    import urllib.parse
    import urllib.request
    pw = client_password()
    want = urllib.parse.urlsplit(base_url).netloc.lower()

    class _Auth(urllib.request.BaseHandler):
        handler_order = 100

        def http_request(self, req):
            if urllib.parse.urlsplit(req.full_url).netloc.lower() == want:
                if pw and not req.has_header("X-celeris-password"):
                    req.add_unredirected_header("X-Celeris-Password", pw)
                if not req.has_header(SCRIPT_HEADER.capitalize()):
                    req.add_unredirected_header(SCRIPT_HEADER, "script")
            return req
        https_request = http_request
    urllib.request.install_opener(urllib.request.build_opener(_Auth()))


def browser_login(context, base_url: str, ttl_s: float = 120) -> bool:
    """Log a Playwright browser context in to the dashboard at base_url with a one-time login link (its session
    cookie), so the password itself never goes into the browser's requests. False: no password here (none needed, or
    the dashboard's is not this environment's)."""
    pw = client_password()
    if not pw:
        return False
    page = context.new_page()
    try:
        page.goto(login_url(base_url, pw, ttl_s, "/favicon.svg"), wait_until="domcontentloaded")
    finally:
        page.close()
    return True
