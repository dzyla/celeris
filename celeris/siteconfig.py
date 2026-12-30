# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The machine-wide configuration an administrator sets for every account (docs/admin-config.md; a commented example:
docs/celeris.example.yaml). One file in a system folder that ordinary accounts can read but not write:

    Linux and other Unix   /etc/celeris/celeris.yaml
    macOS                  /Library/Application Support/Celeris/celeris.yaml
    Windows                <common application data>\\Celeris\\celeris.yaml   (C:\\ProgramData as Windows' shell reports it -
                                                                            never %ProgramData% of a process's environment)

Three parts:

    policy keys     (top level) what users cannot change: POLICY below - updates, dashboard_network, dashboard_password,
                    clusters, downloads, mcp - and `contact` (text shown with every refusal). Read from the file at each
                    use (policy()), never through the environment. A key not in the file: its permissive value
                    (Celeris as without a file). A file that exists but cannot be used - not readable, not parsed, an
                    unknown key or value, the file or a folder on its way owned by an account other than root (Windows:
                    Administrators, SYSTEM, TrustedInstaller) or changeable by others (mode bits; Windows: the access
                    list, _windows_problem) - gives every policy key its closed value (fail closed) and the
                    reason in `problem`; its defaults and locked settings are then not applied.
    defaults:       settings for every account that each account may still change for itself: any CELERIS_* environment
                    setting, and local.<key> of lanes.yaml's local section (LOCAL_KEYS)
    locked:         the same names; an account cannot change them

Precedence for a setting: admin locked > the user's environment > the user's own files (lanes.yaml) > admin default >
the built-in default. apply_env() (run once when the package is imported, celeris/__init__.py) is the one place this
is done for environment settings: a locked value is written into os.environ over the user's, a default only where the
user's environment has none; every reader of os.environ["CELERIS_..."] and every child process (jobs) then sees it.
A setting with a lanes.yaml twin (LOCAL_ENV: CELERIS_SCRATCH / local.scratch, ...) is given its default at the file
layer (lanes.local_settings / local_value through merge_local), so the user's lanes.yaml still wins over it; locked, it
is written into both. What apply_env set is kept in CELERIS_SITE_APPLIED, so a process started from this one (a job, a
dashboard's restart) tells an admin value from the user's own and follows a changed file.

CELERIS_UPDATES (off / notify / allowed) may tighten the `updates` policy for one process, never loosen it; a value it
does not know means off.

What a lock is and is not: it binds Celeris's own settings and code paths. An account that can write Celeris's code (its
own checkout) can change anything; an administrator who wants the policy to hold installs Celeris where users cannot
write (docs/admin-config.md "Installing for several users").

Standard library only, no import of the package: the installer (before any environment exists) and `_rescue.py` (which
must work when the package does not import; it loads this file by its path) read it too. Tests point `_TEST_PATH` at a
file and add their own account to `TRUSTED_UIDS` (module constants: never read from outside the process).
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import stat
import sys

FILE = "celeris.yaml"
MAX_BYTES = 256 * 1024
TRUSTED_UIDS = (0,)                             # owners the file and its folder may have (tests add their own)
_TEST_PATH = None                               # tests only: the file to read instead of the system one
APPLIED_ENV = "CELERIS_SITE_APPLIED"            # what apply_env wrote into the environment (JSON)
UPDATES_ENV = "CELERIS_UPDATES"                 # tightens `updates` for one process
MANAGED = "Managed by your administrator."

# key: (values, tightest first; the value without a file or without the key; the value of a file that cannot be used)
POLICY = {
    "updates": (("off", "notify", "allowed"), "allowed", "off"),
    "dashboard_network": (("off", "allowed"), "allowed", "off"),
    "dashboard_password": (("required", "optional"), "optional", "required"),
    "clusters": (("off", "allowed"), "allowed", "off"),
    "downloads": (("off", "allowed"), "allowed", "off"),
    "mcp": (("off", "allowed"), "allowed", "off"),
}
POLICY_HELP = {
    "updates": "off: no update check and no update (no contact with the update source); notify: checks and shows a newer "
               "version, never applies it; allowed: each account's own update settings decide",
    "dashboard_network": "off: a dashboard listens on this machine only (127.0.0.1, ::1, localhost); allowed: --host may "
                         "name a network address",
    "dashboard_password": "required: CELERIS_WEB_NO_PASSWORD is ignored (every dashboard asks for a password); optional: "
                          "an account may turn the password off",
    "clusters": "off: no cluster lanes (lanes.yaml and project lanes are not read, no submit / status / cancel command runs): "
                "jobs run on this machine; allowed: as configured by each account",
    "downloads": "off: no download from public archives the user starts (EMPIAR, PDB / wwPDB, EMDB, AlphaFold DB, UniProt, "
                 "InterPro, NCBI BLAST, the CZ cryoET portal, OneDep deposition, tutorials); allowed: as asked",
    "mcp": "off: celeris-mcp (the server agents use) does not start; allowed: it starts",
}
_ALIASES = {"false": "off", "no": "off", "disabled": "off", "disable": "off", "none": "off",
            "true": "allowed", "yes": "allowed", "on": "allowed", "allow": "allowed", "enabled": "allowed"}
TOP_KEYS = (*POLICY, "contact")
SECTIONS = ("defaults", "locked")
# lanes.yaml local keys: (type, the environment setting that wins over the file - its "twin", or "")
LOCAL_KEYS = {"scratch": (str, "CELERIS_SCRATCH"), "scratch_gb": (float, "CELERIS_SCRATCH_GB"),
              "gpu_locks": (str, "CELERIS_GPU_LOCKS"), "update_check": (bool, "CELERIS_UPDATE_CHECK"),
              "update_auto": (bool, "CELERIS_UPDATE_AUTO"), "update_requests": (bool, "CELERIS_UPDATE_REQUESTS"),
              "update_signed": (bool, "CELERIS_UPDATE_SIGNED"),
              "default_lane": (str, "")}
LOCAL_ENV = {twin: k for k, (_, twin) in LOCAL_KEYS.items() if twin}
# process state a dashboard or a job passes to its children: never an administrator's setting
INTERNAL = ("CELERIS_WEB_RESTART", "CELERIS_WEB_SUPERVISOR", "CELERIS_WEB_LISTEN_FD", "CELERIS_GPU_HELD",
            "CELERIS_GPU_SHARE", "CELERIS_GPU_HOLD_FDS", "CELERIS_GPU_HOLD_DIR", APPLIED_ENV, UPDATES_ENV,
            "CELERIS_OOM_ADJ")
_ENV_NAME = re.compile(r"CELERIS_[A-Z0-9_]+")
_BOOL = {"true": True, "yes": True, "on": True, "1": True, "false": False, "no": False, "off": False, "0": False}


class Refused(PermissionError):
    """An action the administrator's policy does not allow (an OSError: callers that handle a failed download or a
    failed command handle this too). .key: the policy key."""

    def __init__(self, key: str, text: str):
        super().__init__(text)
        self.key = key


# --------------------------------------------------------------------------------------------- where, and reading it
def _windows_program_data() -> str:
    """The common application data folder as Windows' shell knows it (CSIDL_COMMON_APPDATA, from the registry)."""
    try:
        import ctypes
        from ctypes import wintypes
        buf = ctypes.create_unicode_buffer(wintypes.MAX_PATH)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 0x23, None, 0, buf) == 0 and buf.value:
            return buf.value
    except Exception:                           # noqa: BLE001 - the usual place then
        pass
    return "C:\\ProgramData"


def system_path(platform: str | None = None) -> str:
    """Where the administrator's file lives (platform: sys.platform; given = for the docs and tests)."""
    p = platform or sys.platform
    if p.startswith("win"):
        base = _windows_program_data() if platform is None else "C:\\ProgramData"
        return base + "\\Celeris\\" + FILE
    if p == "darwin":
        return "/Library/Application Support/Celeris/" + FILE
    return "/etc/celeris/" + FILE


def path() -> str:
    return _TEST_PATH or system_path()


def _scalar(q: str, n: int) -> str:
    """A value: "quoted" or 'quoted' (a # inside is text), else up to a ' #' comment."""
    q = q.strip()
    if q.startswith("#"):
        return ""
    if q and q[0] in "\"'":
        end = q.find(q[0], 1)
        if end < 0:
            raise ValueError(f"line {n}: a quote is not closed")
        rest = q[end + 1:].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {n}: text after the quoted value")
        return q[1:end]
    v = re.split(r"\s#", q, maxsplit=1)[0].strip()
    if v[:1] in ("[", "{", "&", "*", "!", "|", ">", "@", "`", "%"):   # (YAML this reader does not read: quote such a value)
        raise ValueError(f"line {n}: a value starting with {v[0]!r} must be quoted")
    return v


def _policy_value(key: str, v: str, n: int) -> str:
    values = POLICY[key][0]
    low = v.strip().lower()
    if low not in values and _ALIASES.get(low) in values:
        low = _ALIASES[low]
    if low not in values:
        raise ValueError(f"line {n}: {key} must be {' or '.join(values)} (not {v!r})")
    return low


def _setting_name(name: str, n: int) -> str:
    """A defaults / locked name as kept: CELERIS_X, or local.<key> (a CELERIS_X with a lanes.yaml twin is kept as its
    local key: its default then sits under the user's file, as the precedence says)."""
    if name.startswith("local."):
        if name[6:] not in LOCAL_KEYS:
            raise ValueError(f"line {n}: {name}: lanes.yaml's local section has no key {name[6:]!r} "
                             f"(known: {', '.join(LOCAL_KEYS)})")
        return name
    if not _ENV_NAME.fullmatch(name):
        raise ValueError(f"line {n}: {name!r} is neither a CELERIS_ environment setting nor local.<key>")
    if name in INTERNAL:
        raise ValueError(f"line {n}: {name} is not a setting an administrator sets"
                         + (" (use the key updates)" if name == UPDATES_ENV else ""))
    return "local." + LOCAL_ENV[name] if name in LOCAL_ENV else name


def _local_value(key: str, v: str, n: int):
    typ = LOCAL_KEYS[key][0]
    if typ is bool:
        b = _BOOL.get(v.strip().lower())
        if b is None:
            raise ValueError(f"line {n}: local.{key} must be true or false (not {v!r})")
        return b
    if typ is float:
        try:
            x = float(v)
            if not math.isfinite(x) or x < 0:
                raise ValueError
            return x
        except ValueError:
            raise ValueError(f"line {n}: local.{key} must be a number (not {v!r})") from None
    return v


def parse(text: str) -> dict:
    """{policy: {key: value}, contact, defaults: {name: value}, locked: {name: value}} of the file's text: top-level
    `key: value` lines and the sections `defaults:` / `locked:` with indented `NAME: value` lines; # comments, blank
    lines. Raises ValueError with the line for anything else (an unknown or repeated key, a value it does not know)."""
    out = dict(policy={}, contact="", defaults={}, locked={})
    seen, section = set(), None
    bad = re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\x85\u2028\u2029]", text)
    if bad:                                     # (a NUL in a value, or a line break splitlines sees and an editor does not)
        raise ValueError(f"line {text.count(chr(10), 0, bad.start()) + 1}: a control character (code {ord(bad.group()):#x})")
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.rstrip()
        if n == 1:
            line = line.lstrip("\ufeff")
        body = line.strip()
        if not body or body.startswith("#") or body in ("---", "..."):
            continue
        if "\t" in line[:len(line) - len(line.lstrip())]:
            raise ValueError(f"line {n}: indent with spaces, not tabs")
        indented = line[:1] == " "
        if ":" not in body:
            raise ValueError(f"line {n} is not 'key: value'")
        key, _, val = body.partition(":")
        key = key.strip()
        if indented:
            if section is None:
                raise ValueError(f"line {n}: an indented line outside defaults: or locked:")
            if val.strip() == "":
                raise ValueError(f"line {n}: {key} has no value (write \"\" for an empty one)")
            name = _setting_name(key, n)
            v = _scalar(val, n)
            if name.startswith("local."):
                v = _local_value(name[6:], v, n)
            if name in out["defaults"] or name in out["locked"]:
                raise ValueError(f"line {n}: {key} is given twice")
            out[section][name] = v
            continue
        section = None
        if key in seen:
            raise ValueError(f"line {n}: {key} is given twice")
        seen.add(key)
        if key in SECTIONS:
            if _scalar(val, n):
                raise ValueError(f"line {n}: {key}: takes indented lines below it, not a value")
            section = key
        elif key in POLICY:
            out["policy"][key] = _policy_value(key, _scalar(val, n), n)
        elif key == "contact":
            out["contact"] = _scalar(val, n)[:300]
        else:
            raise ValueError(f"line {n}: unknown key {key!r} (known: {', '.join(TOP_KEYS + SECTIONS)})")
    return out


def _untrusted(p: str, st) -> str:
    """Why a file or folder another account than root could change cannot be trusted ("": it can). Windows: owners
    and access lists, _windows_problem."""
    if os.name == "nt" or not hasattr(os, "getuid"):
        return ""
    if st.st_uid not in TRUSTED_UIDS:
        try:
            import pwd
            who = pwd.getpwuid(st.st_uid).pw_name
        except (ImportError, KeyError):
            who = str(st.st_uid)
        return f"{p} belongs to {who}, not to root"
    if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        return f"{p} can be changed by other accounts (its group or everyone may write it)"
    return ""


def _untrusted_dir(d: str, st) -> str:
    """_untrusted for a folder on the way to the file: one everybody may write is allowed when it is sticky (/tmp: an
    entry there can be renamed or removed only by its owner) and belongs to root."""
    if os.name == "nt" or not hasattr(os, "getuid"):
        return ""
    if st.st_mode & stat.S_ISVTX and st.st_uid in TRUSTED_UIDS:
        return ""
    return _untrusted(d, st)


def _chain_problem(p: str) -> str:
    """Why another account could replace, move or hide the file through a folder on its way ("": none can): every folder
    from the root to the file, as written and with links followed."""
    seen = set()
    for start in (os.path.dirname(os.path.abspath(p)), os.path.dirname(os.path.realpath(p))):
        d = start
        while d not in seen:
            seen.add(d)
            why = _untrusted_dir(d, os.stat(d))
            if why:
                return why
            d = os.path.dirname(d)
    return ""


def _missing_problem(p: str) -> str:
    """Why a missing file cannot be taken as 'no administrator's configuration' ("": it can). No Celeris folder
    (/etc/celeris ...): no administrator made a policy here, so nothing above it matters. The folder there: it must be
    one no other account could have emptied (_untrusted: root's, not writable by others), and neither it nor the file's
    own path may be a link that names nothing."""
    full = os.path.abspath(p)
    d = os.path.dirname(full)
    try:
        os.lstat(d)
    except FileNotFoundError:
        return ""                               # (no folder: no administrator's configuration on this computer)
    except OSError as e:
        return f"{d} cannot be looked at ({e.strerror or e})"
    try:
        st = os.stat(d)
    except FileNotFoundError:
        return f"{d} is a link to something that does not exist"
    except OSError as e:
        return f"{d} cannot be looked at ({e.strerror or e})"
    if not stat.S_ISDIR(st.st_mode):
        return f"{d} is not a folder"
    try:
        if stat.S_ISLNK(os.lstat(full).st_mode):
            return f"{full} is a link to something that does not exist"
    except FileNotFoundError:
        pass
    except OSError as e:
        return f"{full} cannot be looked at ({e.strerror or e})"
    return _untrusted(d, st)


def _windows_link(p: str) -> str:
    """Windows: the file or its folder is a link or junction (a reparse point), which could name a folder another
    account controls ("": neither is). The folder's permissions are the installer's (write_updates)."""
    if os.name != "nt":
        return ""
    flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    for q in (p, os.path.dirname(p)):
        if getattr(os.lstat(q), "st_file_attributes", 0) & flag:
            return f"{q} is a link or junction"
    return ""


# --------------------------------------------------------------------------------------------- Windows: owners and ACLs
# Who may own the file and the folders on its way, and whose access entries do not count (Administrators, SYSTEM,
# TrustedInstaller; CREATOR OWNER / OWNER RIGHTS stand for the owner, checked itself).
WIN_TRUSTED_SIDS = {"S-1-5-32-544": "Administrators", "S-1-5-18": "SYSTEM",
                    "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464": "TrustedInstaller"}
_WIN_OWNER_SIDS = ("S-1-3-0", "S-1-3-4")
_WIN_NAMES = {"S-1-1-0": "Everyone", "S-1-5-11": "Authenticated Users", "S-1-5-32-545": "Users", "S-1-5-4": "INTERACTIVE"}
# rights that let an account replace, rename or remove what a folder holds, or change who may: DELETE_CHILD, DELETE,
# WRITE_DAC, WRITE_OWNER, GENERIC_ALL. Adding a file or folder (C:\ProgramData lets Users do that) is not among them: a
# file or folder such an account adds is its own, and its owner is refused.
_W_REPLACE = 0x40 | 0x10000 | 0x40000 | 0x80000 | 0x10000000
# the file itself and its own folder: also no writing, adding or changing attributes (FILE_WRITE_DATA / ADD_FILE,
# APPEND_DATA / ADD_SUBDIRECTORY, WRITE_EA, WRITE_ATTRIBUTES, GENERIC_WRITE)
_W_STRICT = _W_REPLACE | 0x2 | 0x4 | 0x10 | 0x100 | 0x40000000   # (+ WRITE_EA, WRITE_ATTRIBUTES)
_W_ALLOWED_TYPES = (0, 9)                       # ACCESS_ALLOWED_ACE, ACCESS_ALLOWED_CALLBACK_ACE (mask, then the SID)
_W_DENIED_TYPES = (1, 6, 10, 12)                # access denied (plain, object, callback, callback object): never widen
_WINDOWS = os.name == "nt"                      # (tests set it to run the Windows check with an ACL reader of theirs)


def _sid_name(sid: str) -> str:
    return WIN_TRUSTED_SIDS.get(sid) or _WIN_NAMES.get(sid) or _win_account(sid) or sid


def _win_account(sid: str) -> str:
    """DOMAIN\\name of a SID ("" when it cannot be looked up, or off Windows)."""
    if not _WINDOWS or os.name != "nt":
        return ""
    try:
        import ctypes
        from ctypes import wintypes
        adv = ctypes.WinDLL("advapi32", use_last_error=True)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        adv.ConvertStringSidToSidW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_void_p)]
        adv.ConvertStringSidToSidW.restype = wintypes.BOOL
        adv.LookupAccountSidW.argtypes = [wintypes.LPCWSTR, ctypes.c_void_p, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD),
                                          wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(ctypes.c_int)]
        adv.LookupAccountSidW.restype = wintypes.BOOL
        k32.LocalFree.argtypes = [ctypes.c_void_p]
        k32.LocalFree.restype = ctypes.c_void_p
        psid = ctypes.c_void_p()
        if not adv.ConvertStringSidToSidW(sid, ctypes.byref(psid)):
            return ""
        try:
            name, dom = ctypes.create_unicode_buffer(256), ctypes.create_unicode_buffer(256)
            n, d, use = wintypes.DWORD(256), wintypes.DWORD(256), ctypes.c_int()
            if not adv.LookupAccountSidW(None, psid, name, ctypes.byref(n), dom, ctypes.byref(d), ctypes.byref(use)):
                return ""
            return f"{dom.value}\\{name.value}" if dom.value else name.value
        finally:
            k32.LocalFree(psid)
    except Exception:                           # noqa: BLE001 - only a name for the message
        return ""


def _win_acl(q: str):
    """(owner SID, [(ace type, ace flags, access mask, SID or "")] of the DACL, or None when there is no DACL) of a file or
    folder (GetNamedSecurityInfoW, the ACEs by GetAce). Raises OSError."""
    import ctypes
    from ctypes import wintypes
    adv = ctypes.WinDLL("advapi32", use_last_error=True)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    pv = ctypes.POINTER(ctypes.c_void_p)
    adv.GetNamedSecurityInfoW.argtypes = [wintypes.LPCWSTR, ctypes.c_int, wintypes.DWORD, pv, pv, pv, pv, pv]
    adv.GetNamedSecurityInfoW.restype = wintypes.DWORD
    adv.GetAce.argtypes = [ctypes.c_void_p, wintypes.DWORD, pv]
    adv.GetAce.restype = wintypes.BOOL
    adv.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.LPWSTR)]
    adv.ConvertSidToStringSidW.restype = wintypes.BOOL
    k32.LocalFree.argtypes = [ctypes.c_void_p]
    k32.LocalFree.restype = ctypes.c_void_p
    owner, dacl, sd = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    rc = adv.GetNamedSecurityInfoW(q, 1, 0x1 | 0x4, ctypes.byref(owner), None, ctypes.byref(dacl), None, ctypes.byref(sd))
    if rc:                                      # (SE_FILE_OBJECT; OWNER_ and DACL_SECURITY_INFORMATION)
        e = ctypes.WinError(rc)
        e.filename = q
        raise e

    def sid_text(ptr) -> str:
        out = wintypes.LPWSTR()
        if not adv.ConvertSidToStringSidW(ptr, ctypes.byref(out)):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            return out.value
        finally:
            k32.LocalFree(ctypes.cast(out, ctypes.c_void_p))
    try:
        own = sid_text(owner)
        if not dacl.value:
            return own, None
        n = ctypes.c_ushort.from_address(dacl.value + 4).value    # ACL: revision, Sbz1, AclSize, AceCount, Sbz2
        aces = []
        for i in range(n):
            a = ctypes.c_void_p()
            if not adv.GetAce(dacl, i, ctypes.byref(a)):
                raise ctypes.WinError(ctypes.get_last_error())
            typ = ctypes.c_ubyte.from_address(a.value).value       # ACE_HEADER: AceType, AceFlags, AceSize; then Mask
            flags = ctypes.c_ubyte.from_address(a.value + 1).value
            size = ctypes.c_ushort.from_address(a.value + 2).value
            if typ not in _W_ALLOWED_TYPES + (1, 10):
                aces.append((typ, flags, 0, ""))                   # (another kind: _acl_problem decides, unread)
                continue
            n_sub = ctypes.c_ubyte.from_address(a.value + 9).value  # SID: Revision, SubAuthorityCount, 6 + 4 n bytes
            if size < 16 or ctypes.c_ubyte.from_address(a.value + 8).value != 1 or 8 + 8 + 4 * n_sub > size:
                raise OSError(f"{q}: an access entry that is not well formed")
            mask = ctypes.c_uint32.from_address(a.value + 4).value
            aces.append((typ, flags, mask, sid_text(a.value + 8)))
        return own, aces
    finally:
        k32.LocalFree(sd)


def _acl_problem(q: str, owner: str, aces, strict: bool) -> str:
    """Why another account than Administrators, SYSTEM and TrustedInstaller could change q ("": none can): its owner, or
    an access entry that gives another account _W_STRICT (the file and its folder) / _W_REPLACE (a folder further up)
    rights. Entries that only apply to what is created inside (INHERIT_ONLY) and denying entries do not count; an entry
    of another kind fails closed."""
    if owner not in WIN_TRUSTED_SIDS:
        return f"{q} belongs to {_sid_name(owner)}, not to Administrators, SYSTEM or TrustedInstaller"
    if aces is None:
        return f"{q} has no access list, so every account may change it"
    bad = _W_STRICT if strict else _W_REPLACE
    for typ, flags, mask, sid in aces:
        if flags & 0x08 or typ in _W_DENIED_TYPES:
            continue
        if typ not in _W_ALLOWED_TYPES:
            return f"{q} has an access entry of a kind this check does not read (type {typ})"
        if sid in WIN_TRUSTED_SIDS or sid in _WIN_OWNER_SIDS:
            continue
        if mask & bad:
            return f"{q} can be changed by {_sid_name(sid)} (its access list)"
    return ""


def _windows_problem(p: str, exists: bool = True, acl=None, lstat=None) -> str:
    """Windows: why another account could change, replace or hide the file ("": none can). Every component from the
    drive down to the file: not a link or junction (a reparse point: it could name a place another account controls),
    its owner and access list (_acl_problem: _W_STRICT for the file and its folder, _W_REPLACE further up). The file must
    be on this computer's disk (not a network share, whose own settings are not seen here). exists False (the file was
    not found): no Celeris folder = no administrator's configuration, whatever the folders above are; the folder there
    must be trusted (_W_STRICT) and neither it nor the file's path a link. Any other error, or a component that vanished,
    fails closed.
    acl, lstat: for tests (the ACL reader, os.lstat)."""
    if not _WINDOWS:
        return ""
    acl, lstat = acl or _win_acl, lstat or os.lstat
    full = os.path.abspath(p)
    if full.startswith(("\\\\", "//")):
        return f"{full} is on a network share: the file must be on this computer's own disk"
    reparse = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    if not exists:                              # (the file was not found: as _missing_problem)
        d = os.path.dirname(full)
        for q in (d, full):
            try:
                st = lstat(q)
            except FileNotFoundError:
                if q == d:
                    return ""                   # (no Celeris folder: no administrator's configuration on this computer)
                continue
            except OSError as e:
                return f"{q} cannot be looked at ({e.strerror or e})"
            if getattr(st, "st_file_attributes", 0) & reparse:
                return f"{q} is a link or junction"
        try:
            owner, aces = acl(d)
        except OSError as e:
            return f"{d}: its owner and access list cannot be read ({e.strerror or e})"
        return _acl_problem(d, owner, aces, strict=True)
    chain, q = [], full
    while True:
        chain.append(q)
        up = os.path.dirname(q)
        if up == q:
            break
        q = up
    chain.reverse()                                       # (the drive first)
    for i, q in enumerate(chain):
        try:
            st = lstat(q)
        except FileNotFoundError:
            return f"{q} vanished while it was checked"
        except OSError as e:
            return f"{q} cannot be looked at ({e.strerror or e})"
        if getattr(st, "st_file_attributes", 0) & reparse:
            return f"{q} is a link or junction"
        try:
            owner, aces = acl(q)
        except OSError as e:
            return f"{q}: its owner and access list cannot be read ({e.strerror or e})"
        why = _acl_problem(q, owner, aces, strict=i >= len(chain) - 2)
        if why:
            return why
    return ""


_CACHE: dict = {}


def _stat_key(p: str):
    def one(how, q):
        try:
            x = how(q)
        except OSError as e:
            return ("err", type(e).__name__)
        return (x.st_ino, x.st_dev, x.st_mtime_ns, x.st_ctime_ns, x.st_size, x.st_uid, x.st_mode)
    d, real = os.path.dirname(p), os.path.dirname(os.path.realpath(p))
    return (one(os.stat, p), one(os.lstat, p), one(os.stat, d), one(os.lstat, d), one(os.stat, real),
            one(os.stat, os.path.dirname(d)))


def read_file(p: str | None = None) -> dict:
    """{exists, problem, path, policy (every key: the file's value, its default when the file leaves it out, its closed
    value when the file cannot be used), given (the policy keys the file names), contact, defaults, locked} of the file
    alone (no environment). Cached on the file's and its folder's stat."""
    p = p or path()
    key = (p, _stat_key(p))
    hit = _CACHE.get(p)
    # Windows: an owner or access-list change leaves the stat as it was, so who may change the file is checked at every
    # reading; the parsed text is reused only when that answer is the one it was read with
    trust = _windows_problem(p, exists=key[1][0][0] != "err") if _WINDOWS else ""
    if hit and hit[0] == key and hit[2] == trust:
        return copy.deepcopy(hit[1])
    res = _read_file(p)
    _CACHE[p] = (key, res, trust)
    return copy.deepcopy(res)          # (a copy: changing it changes nothing for the next caller)


def _read_file(p: str) -> dict:
    res = dict(exists=False, problem="", path=p, policy={k: v[1] for k, v in POLICY.items()}, given=[], contact="",
               defaults={}, locked={})
    closed = {k: v[2] for k, v in POLICY.items()}
    try:
        st = os.stat(p)
    except FileNotFoundError:
        why = _missing_problem(p) or _windows_problem(p, exists=False)   # (absent only where no other account could have
        # removed or hidden it)
        if not why:
            return res
        return dict(res, exists=True, policy=closed, problem=f"the administrator's configuration {p} cannot be used "
                                                              f"({why}); until it is fixed, every policy key takes its closed value")
    except OSError as e:                        # (the folder cannot be looked into: what it holds is not known)
        return dict(res, exists=True, policy=closed, problem=f"{p} cannot be looked at ({e.strerror or e})")
    res["exists"] = True
    try:
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{p} is not a regular file")
        why = _untrusted(p, st) or _chain_problem(p) or _windows_link(p) or _windows_problem(p)
        if why:
            raise ValueError(why)
        if st.st_size > MAX_BYTES:
            raise ValueError(f"{p} is larger than {MAX_BYTES // 1024} KB")
        with open(p, "rb") as f:
            fs = os.fstat(f.fileno())
            if (fs.st_dev, fs.st_ino) != (st.st_dev, st.st_ino):     # (replaced between the check and the reading)
                raise ValueError(f"{p} changed while it was read")
            got = parse(f.read(MAX_BYTES + 1).decode("utf-8"))
        why = _windows_problem(p)                  # (again after the reading: an access list changed meanwhile)
        if why:
            raise ValueError(why)
    except (OSError, ValueError, UnicodeDecodeError) as e:
        text = e.strerror if isinstance(e, OSError) and e.strerror else str(e)
        return dict(res, policy={k: v[2] for k, v in POLICY.items()},
                    problem=f"the administrator's configuration {p} cannot be used ({text}); until it is fixed, every "
                            "policy key takes its closed value")
    res["policy"].update(got["policy"])
    return dict(res, given=sorted(got["policy"]), contact=got["contact"], defaults=got["defaults"], locked=got["locked"])


def _safe_read() -> dict:
    try:
        return read_file()
    except Exception as e:                      # noqa: BLE001 - fail closed
        return dict(exists=True, problem=f"the administrator's configuration could not be read ({e})", path=path(),
                    policy={k: v[2] for k, v in POLICY.items()}, given=list(POLICY), contact="", defaults={}, locked={})


# --------------------------------------------------------------------------------------------- the policy keys
def _tightest(key: str, a: str, b: str) -> str:
    vals = POLICY[key][0]
    return a if vals.index(a) <= vals.index(b) else b


def policy(key: str) -> dict:
    """One policy key for this process: {key, value, by ("file" / "env" / "": not set, the permissive value / "closed":
    the file cannot be used), path, contact, problem, text (what users are told when it refuses something; "" when the
    value is the permissive one)}. Never raises."""
    f = _safe_read()
    value = f["policy"][key]
    by = "closed" if f["problem"] else "file" if key in f["given"] else ""
    problem = f["problem"]
    if key == "updates":
        env = os.environ.get(UPDATES_ENV)
        if env is not None and env.strip():
            e = env.strip().lower()
            e = _ALIASES.get(e, e) if e not in POLICY[key][0] else e
            if e not in POLICY[key][0]:
                e = "off"
                problem = (problem + "; " if problem else "") + f"{UPDATES_ENV}={env!r} is not off, notify or allowed"
            new = _tightest(key, value, e)
            if new != value:
                value, by = new, "env"
    out = dict(key=key, value=value, by=by, path=f["path"], contact=f["contact"], problem=problem)
    out["text"] = describe(out)
    return out


def describe(p: dict) -> str:
    """What users are told under a policy key that is not its permissive value ("" otherwise)."""
    if p["value"] == POLICY[p["key"]][1]:
        return ""
    what = {("updates", "off"): "Celeris does not look for new versions and does not update itself here.",
            ("updates", "notify"): "Celeris may say that a new version exists, but it does not update itself here.",
            ("dashboard_network", "off"): "A dashboard listens on this machine only (127.0.0.1); reach it through an ssh tunnel.",
            ("dashboard_password", "required"): "Every dashboard asks for a password (CELERIS_WEB_NO_PASSWORD is ignored).",
            ("clusters", "off"): "Jobs run on this machine only: cluster lanes are off.",
            ("downloads", "off"): "Downloads from public archives (EMPIAR, PDB, EMDB, AlphaFold DB, UniProt, the CZ portal, "
                                  "tutorials) are off: give local files instead.",
            ("mcp", "off"): "The agent server celeris-mcp is off."}[(p["key"], p["value"])]
    where = (f" ({UPDATES_ENV} in this program's environment)" if p["by"] == "env" else f" (administrator's file {p['path']})")
    extra = f" {p['problem'].rstrip('.')}." if p.get("problem") else ""
    contact = f" Contact: {p['contact'].rstrip('.')}." if p.get("contact") else ""
    return f"{MANAGED} {what}{where}{extra}{contact}"


def value(key: str) -> str:
    return policy(key)["value"]


def allowed(key: str) -> bool:
    """The policy key has its permissive value (updates: "allowed"; dashboard_password: "optional")."""
    return value(key) == POLICY[key][1]


def require(key: str, doing: str = ""):
    """Raise Refused (a PermissionError) unless the policy key has its permissive value."""
    p = policy(key)
    if p["value"] != POLICY[key][1]:
        raise Refused(key, (f"{doing}: " if doing else "") + p["text"])


def update_policy() -> dict:
    """The `updates` key with its level under the names selfupdate uses: {level, by, path, contact, problem, text}."""
    p = policy("updates")
    return dict(p, level=p["value"])


def may_check_updates() -> bool:
    """May this process ask the update source (git ls-remote / fetch / pull, GitHub's release API)?"""
    return value("updates") != "off"


def may_apply_updates() -> bool:
    """May this process pull, install or restart onto an update?"""
    return value("updates") == "allowed"


# --------------------------------------------------------------------------------------------- defaults and locks
def _env_text(v) -> str:
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def env_plan(f: dict | None = None) -> tuple[dict, dict]:
    """(locked, defaults) as environment values: {CELERIS_X: text}. A local.<key> with a twin is locked in the
    environment too (the environment wins over lanes.yaml); its default stays at the file layer (merge_local)."""
    f = f if f is not None else _safe_read()
    if f["problem"]:
        return {}, {}
    locked, defaults = {}, {}
    for name, v in f["locked"].items():
        if name.startswith("local."):
            twin = LOCAL_KEYS[name[6:]][1]
            if twin:
                locked[twin] = _env_text(v)
        else:
            locked[name] = _env_text(v)
    for name, v in f["defaults"].items():
        if not name.startswith("local."):
            defaults[name] = _env_text(v)
    return locked, defaults


USER_ENV: dict = {}             # the user's own values of the names apply_env changed (None: not set), for `celeris config`


def apply_env(environ=None) -> dict:
    """Put the administrator's settings into the environment (os.environ, or environ): locked over the user's value,
    defaults where the user has none. Values this or an earlier process set (APPLIED_ENV) are taken back first, so a
    process started from this one, or a dashboard restarted by exec, follows a changed file and still knows the user's
    own values. Returns {set: {name: value}, user: {name: the user's value or None}}. Never raises."""
    env = os.environ if environ is None else environ
    try:
        set_before, user_before = _marker(env.get(APPLIED_ENV))
        for k, v in set_before.items():         # ours from before: back to the user's own value
            if env.get(k) == v:
                u = user_before.get(k)
                if u is None:
                    env.pop(k, None)
                else:
                    env[k] = u
    except Exception:                           # noqa: BLE001 - whatever the marker held, the locks below still apply
        pass
    try:
        locked, defaults = env_plan()
        done, user = {}, {}
        for k, v in locked.items():
            user[k] = env.get(k)
            env[k] = v
            done[k] = v
        for k, v in defaults.items():
            if k in locked:
                continue
            user[k] = env.get(k)
            if k not in env:
                env[k] = v
                done[k] = v
        if done:
            env[APPLIED_ENV] = json.dumps(dict(set=done, user={k: user[k] for k in done}), sort_keys=True)
        else:
            env.pop(APPLIED_ENV, None)
        if environ is None:
            USER_ENV.clear()
            USER_ENV.update(user)
        return dict(set=done, user=user)
    except Exception:                           # noqa: BLE001 - never stop an import
        return dict(set={}, user={})


def _marker(text) -> tuple[dict, dict]:
    """({name: value} apply_env set, {name: the user's value or None}) of APPLIED_ENV; anything else than that shape (a
    value the user wrote: null, a list, numbers) reads as no marker - it can only take back values equal to what it
    names, and the locks are written after it."""
    try:
        d = json.loads(text or "{}")
    except ValueError:
        return {}, {}
    if not isinstance(d, dict):
        return {}, {}
    st, us = d.get("set"), d.get("user")
    st = {k: v for k, v in st.items() if isinstance(k, str) and _ENV_NAME.fullmatch(k) and k not in INTERNAL
          and k != UPDATES_ENV and isinstance(v, str)} \
        if isinstance(st, dict) else {}
    us = {k: v for k, v in us.items() if isinstance(k, str) and (v is None or isinstance(v, str))} if isinstance(us, dict) else {}
    return st, us


def merge_local(user_local: dict | None) -> dict:
    """lanes.yaml's local section with the administrator's: locked keys over the user's, defaults where the user has
    none (lanes.local_settings / local_value / default_lane read through this)."""
    out = dict(user_local or {})
    f = _safe_read()
    if f["problem"]:
        return out
    for name, v in f["defaults"].items():
        if name.startswith("local.") and out.get(name[6:]) is None:
            out[name[6:]] = v
    for name, v in f["locked"].items():
        if name.startswith("local."):
            out[name[6:]] = v
    return out


def locked_local(key: str) -> bool:
    f = _safe_read()
    return not f["problem"] and ("local." + key) in f["locked"]


def locked_env(name: str) -> bool:
    return name in env_plan()[0]


# --------------------------------------------------------------------------------------------- what applies, and why
def report(user_local: dict | None = None, environ=None) -> dict:
    """Every policy key, every setting the administrator names, every CELERIS_* setting in the environment and every
    lanes.yaml local key: {file: {path, exists, problem}, policy: [{key, value, source, help, text}], settings: [{name,
    value, source, note}]}. source: "admin locked" / "admin default" / "user environment" / "user file (lanes.yaml)" /
    "built-in" / "closed (file not usable)"."""
    env = os.environ if environ is None else environ
    f = _safe_read()
    pol = []
    for k in POLICY:
        p = policy(k)
        src = {"file": "admin locked", "env": f"{UPDATES_ENV} (tightens)", "closed": "closed (file not usable)", "": "built-in"}[p["by"]]
        pol.append(dict(key=k, value=p["value"], source=src, help=POLICY_HELP[k], text=p["text"]))
    locked, defaults = env_plan(f)
    ours, theirs = _marker(env.get(APPLIED_ENV))
    rows = []
    names = sorted({*locked, *defaults, *(k for k in env if _ENV_NAME.fullmatch(k) and k not in INTERNAL)})
    for k in names:
        cur = env.get(k)
        user = USER_ENV.get(k, theirs.get(k)) if k in ours or k in locked else cur
        if k in locked:
            note = f"your value {user!r} is not used" if user is not None and user != locked[k] else ""
            rows.append(dict(name=k, value=locked[k], source="admin locked", note=note))
        elif k in ours and cur == ours[k]:
            rows.append(dict(name=k, value=cur, source="admin default", note=""))
        elif cur is not None:
            rows.append(dict(name=k, value=cur, source="user environment",
                             note=f"admin default {defaults[k]!r} not used" if k in defaults and defaults[k] != cur else ""))
        elif k in defaults:
            rows.append(dict(name=k, value=defaults[k], source="admin default", note=""))
    loc = dict(user_local or {})
    for key, (_, twin) in LOCAL_KEYS.items():
        name = "local." + key
        if not f["problem"] and name in f["locked"]:
            note = f"your lanes.yaml value {loc[key]!r} is not used" if loc.get(key) is not None else ""
            rows.append(dict(name=name, value=f["locked"][name], source="admin locked", note=note))
        elif loc.get(key) is not None:
            rows.append(dict(name=name, value=loc[key], source="user file (lanes.yaml)",
                             note=f"{twin} in the environment wins over it" if twin and env.get(twin) is not None else ""))
        elif not f["problem"] and name in f["defaults"]:
            rows.append(dict(name=name, value=f["defaults"][name], source="admin default",
                             note=f"{twin} in the environment wins over it" if twin and env.get(twin) is not None else ""))
        else:
            rows.append(dict(name=name, value=None, source="built-in", note=""))
    for r in rows:                              # (a password or token in the environment is never shown)
        if _SECRET.search(r["name"]) and r["value"] not in (None, ""):
            r["value"] = "(set)"
            r["note"] = "another value is set and not used" if r["note"] else ""
    return dict(file=dict(path=f["path"], exists=f["exists"], problem=f["problem"], contact=f["contact"]), policy=pol,
                settings=rows)


_SECRET = re.compile(r"PASSWORD|TOKEN|SECRET|_KEY|CREDENTIAL", re.I)


def unknown_names(names, package_dir: str | None = None) -> list[str]:
    """Those CELERIS_* names that no .py file of the package mentions (a misspelt setting does nothing): for `celeris
    config`, not for reading the file."""
    d = package_dir or os.path.dirname(os.path.abspath(__file__))
    text = []
    for root, dirs, files in os.walk(d):
        dirs[:] = [x for x in dirs if x != "__pycache__" and not x.startswith(".")]
        for fn in files:
            if fn.endswith(".py"):
                try:
                    with open(os.path.join(root, fn), encoding="utf-8", errors="replace") as fh:
                        text.append(fh.read())
                except OSError:
                    pass
    blob = "\n".join(text)
    return sorted(n for n in names if n.startswith("CELERIS_") and n not in blob)


def cli(argv=None, out=None) -> int:
    """celeris config [--json]: each setting in effect and where it comes from."""
    import argparse
    out = out or sys.stdout
    ap = argparse.ArgumentParser(prog="celeris config", description="The administrator's configuration and each setting "
                                 "in effect, with where it comes from (admin locked / admin default / user / built-in)")
    ap.add_argument("--json", action="store_true", help="as JSON")
    a = ap.parse_args(argv)
    try:
        from .lanes import _read_user
        loc = _read_user().get("local") or {}
    except Exception:                           # noqa: BLE001 - a broken lanes.yaml: shown as none
        loc = {}
    r = report(loc)
    unknown = unknown_names([s["name"] for s in r["settings"] if s["source"].startswith("admin")])
    if a.json:
        print(json.dumps(dict(r, unknown=unknown), indent=1, default=str), file=out)
        return 1 if r["file"]["problem"] else 0
    fi = r["file"]
    none = "none: no administrator's configuration on this computer; every policy key has its permissive value"
    print(f"Administrator's file: {fi['path']} ({'present' if fi['exists'] else none})",
          file=out)
    if fi["problem"]:
        print(f"  PROBLEM: {fi['problem']}", file=out)
    if fi["contact"]:
        print(f"  contact: {fi['contact']}", file=out)
    print("\nPolicy (only the administrator sets these):", file=out)
    for p in r["policy"]:
        print(f"  {p['key']:<20} {p['value']:<10} {p['source']}", file=out)
    print("\nSettings:", file=out)
    for s in r["settings"]:
        v = "-" if s["value"] is None else repr(s["value"]) if isinstance(s["value"], str) and not s["value"] else str(s["value"])
        print(f"  {s['name']:<30} {v:<30} {s['source']}" + (f"  ({s['note']})" if s["note"] else ""), file=out)
    for n in unknown:
        print(f"  note: {n} is not read by this version of Celeris", file=out)
    return 1 if fi["problem"] else 0


# --------------------------------------------------------------------------------------------- writing it (installer)
def file_text(updates: str, contact: str = "") -> str:
    """A new file holding the update policy, as the installer writes it (the other keys commented, for the
    administrator to fill in)."""
    if updates not in POLICY["updates"][0]:
        raise ValueError(f"updates must be one of {', '.join(POLICY['updates'][0])}")
    lines = ["# Celeris: the machine-wide configuration of the administrator (docs/admin-config.md).",
             "# Users can read this file but not change it; what it sets here they cannot override.",
             f"updates: {updates}            # off | notify | allowed",
             "# dashboard_network: allowed  # off: dashboards listen on this machine only",
             "# dashboard_password: optional  # required: no dashboard without a password",
             "# clusters: allowed           # off: no cluster lanes",
             "# downloads: allowed          # off: no downloads from public archives",
             "# mcp: allowed                # off: celeris-mcp does not start"]
    if contact:
        c = contact.replace("\n", " ").replace('"', "'")[:300]
        lines.append(f'contact: "{c}"')
    lines += ["", "defaults:                     # for every account; each may change them for itself",
              "#  CELERIS_VRAM_GB: 20", "#  local.scratch: /scratch/celeris", "",
              "locked:                       # for every account; no account can change them",
              "#  CELERIS_GPU_LOCKS: /var/lib/celeris/gpulocks"]
    text = "\n".join(lines) + "\n"
    parse(text)                                 # (what the installer writes must read back)
    return text


def admin_command(updates: str, platform: str | None = None) -> str:
    """The one command an administrator runs to write the file with this update policy (platform: sys.platform). An
    existing file is not replaced (its other keys would be lost): the command says so and stops."""
    p = platform or sys.platform
    if updates not in POLICY["updates"][0]:
        raise ValueError(f"updates must be one of {', '.join(POLICY['updates'][0])}")
    if p.startswith("win"):                    # (the folder the reader uses, not %ProgramData%; owner Administrators, its
        d = os.path.dirname(system_path(p))   #  permissions replaced: Administrators and SYSTEM change, Users read)
        return ("powershell -NoProfile -Command \"$d='" + d + "'; $f=Join-Path $d '" + FILE + "'; "
                "if (Test-Path $f) { 'exists: edit ' + $f } else { New-Item -ItemType Directory -Force $d | Out-Null; "
                "if ((Get-Item -Force $d).Attributes -band 'ReparsePoint') { 'refused: ' + $d + ' is a link' } else { "
                "icacls $d /setowner '*S-1-5-32-544' | Out-Null; icacls $d /reset | Out-Null; "
                "icacls $d /inheritance:r /grant:r '*S-1-5-32-544:(OI)(CI)F' '*S-1-5-18:(OI)(CI)F' '*S-1-5-32-545:(OI)(CI)RX' "
                f"| Out-Null; Set-Content -Encoding ascii $f 'updates: {updates}' }} }}\"   (run as administrator)")
    f = system_path(p)
    d = os.path.dirname(f)
    return (f"sudo sh -c 'test -e \"{f}\" && echo \"exists: edit {f}\" || {{ mkdir -p \"{d}\" && chmod 755 \"{d}\" && "
            f"printf \"updates: {updates}\\n\" > \"{f}\" && chmod 644 \"{f}\"; }}'")


def can_write_system() -> bool:
    """This process may write the system file (root on Linux and macOS, an administrator on Windows)."""
    if os.name == "nt":
        try:
            import ctypes
            return bool(ctypes.windll.shell32.IsUserAnAdmin())
        except Exception:                       # noqa: BLE001
            return False
    return hasattr(os, "geteuid") and os.geteuid() == 0


def write_updates(updates: str, contact: str = "", target: str | None = None) -> str:
    """Set the update policy in the administrator's file (the installer run as root / an administrator): a new file
    from file_text; an existing one keeps every other line, its `updates:` line replaced (or added) - and the result
    must parse. Folder 0755 and file 0644 (owned by the writer: root) on Linux and macOS; on Windows the folder's
    inheritance is cut, Administrators and SYSTEM full, Users read (icacls). Written to a temporary file and renamed.
    Returns the path. Raises OSError / ValueError."""
    p = target or system_path()
    d = os.path.dirname(p)
    os.makedirs(d, exist_ok=True)
    if os.name == "nt":
        import subprocess
        if _windows_link(os.path.join(d, FILE)) if os.path.exists(os.path.join(d, FILE)) else _windows_link(d + os.sep):
            raise ValueError(f"{d} or the file in it is a link or junction: not written")
        for cmd in (["/setowner", "*S-1-5-32-544"], ["/reset"],      # (owner Administrators; earlier grants removed)
                    ["/inheritance:r", "/grant:r", "*S-1-5-32-544:(OI)(CI)F", "*S-1-5-18:(OI)(CI)F", "*S-1-5-32-545:(OI)(CI)RX"]):
            subprocess.run(["icacls", d, *cmd], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
    else:
        os.chmod(d, 0o755)
    try:
        with open(p, encoding="utf-8") as fh:
            old = fh.read()
    except FileNotFoundError:
        old = None
    if old is None:
        text = file_text(updates, contact)
    else:
        lines, done = old.splitlines(), False
        for i, ln in enumerate(lines):
            if re.match(r"updates\s*:", ln):
                lines[i], done = f"updates: {updates}", True
        if not done:
            lines.insert(0, f"updates: {updates}")
        text = "\n".join(lines) + "\n"
        parse(text)
    tmp = p + f".{os.getpid()}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o644)   # (never through a link)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    if os.name != "nt":
        os.chmod(tmp, 0o644)
    _replace(tmp, p)
    return p


def _replace(src: str, dst: str):
    """os.replace, tried again on Windows for up to 10 s while a reader has dst open (pathmap.replace's rule; this module
    runs without the package, in the update guard)."""
    import time
    end = time.monotonic() + 10.0
    while True:
        try:
            return os.replace(src, dst)
        except PermissionError:
            if os.name != "nt" or time.monotonic() > end:
                raise
            time.sleep(0.1)


if __name__ == "__main__":
    raise SystemExit(cli())
