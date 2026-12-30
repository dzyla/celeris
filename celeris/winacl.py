# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Windows access lists for this account's private files: the dashboard password, its login sessions, the dashboards'
records (dashboards.py) and the projects' session keys (users.py). No-ops elsewhere (POSIX modes do that job:
webauth.private_dir, 0600 files).

On Windows a mode given to mkdir / open protects nothing (before Python 3.12.4 not at all; chmod cannot narrow an
existing access list), and a file inherits its folder's inheritable entries - a folder on another drive often lets
Authenticated Users change or read what is made in it, and an inherit-only entry (Everyone (OI)(IO) write) reaches
every new file while not touching the folder itself. So:

- `problem(path)`: why path is not private ("" when it is): its owner is not this account (Administrators only for an
  elevated member of it, as such accounts' new files are owned), or an entry allows anyone but this account, SYSTEM,
  Administrators, CREATOR OWNER and OWNER RIGHTS to read or change it or - inherit-only entries included - what is
  made in it. Deny entries are ignored (strict: a safe list may be refused, never the reverse).
- `protect(path)`: the explicit private list (this account, SYSTEM, Administrators: full; inheritable on a folder),
  protected from inheritance, this account the owner.
- `ensure(path)`: protect when not private (only this account's own files and folders), then problem() again.

Why: the records a start trusts and the password beside them lay in a folder whose
inheritable entries others could use.
"""
from __future__ import annotations

import os

SYSTEM, ADMINS, CREATOR_OWNER, OWNER_RIGHTS = "S-1-5-18", "S-1-5-32-544", "S-1-3-0", "S-1-3-4"
TRUSTED = (SYSTEM, ADMINS, CREATOR_OWNER, OWNER_RIGHTS)
READ_BITS = 0x1 | 0x8 | 0x80000000                              # read data / list, read EA, GENERIC_READ
WRITE_BITS = (0x2 | 0x4 | 0x10 | 0x40 | 0x100 | 0x10000 | 0x40000 | 0x80000   # write / add, append / subdir, EA,
              | 0x10000000 | 0x40000000)                        # delete child, attributes, DELETE, WRITE_DAC, WRITE_OWNER,
#                                                                 GENERIC_ALL, GENERIC_WRITE
ALLOW, DENY = 0, 1


def judge(owner: str, aces: list[tuple[int, int, int, str]], me: str, admin_owner_ok: bool = False) -> str:
    """The rule on a parsed list: owner SID string, aces [(type, flags, mask, sid)] - "" when private."""
    if owner != me and not (owner == ADMINS and admin_owner_ok):
        return f"its owner is {owner}, not this account"
    for kind, flags, mask, sid in aces:
        if kind == DENY:
            continue
        if kind != ALLOW:
            return f"it has an access entry this check does not read (type {kind})"
        if sid == me or sid in TRUSTED:
            continue
        if mask & (READ_BITS | WRITE_BITS):                     # (inherit-only too: it reaches what is made inside)
            what = "change" if mask & WRITE_BITS else "read"
            return f"another account ({sid}) may {what} it" + (" or what is made in it" if flags & 0x0B else "")
    return ""


# ---------------------------------------------------------------------------------------------- Win32
def _api():
    import ctypes
    from ctypes import wintypes
    adv = ctypes.WinDLL("advapi32", use_last_error=True)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    P = ctypes.POINTER
    adv.GetNamedSecurityInfoW.argtypes = [wintypes.LPCWSTR, ctypes.c_int, wintypes.DWORD] + [P(ctypes.c_void_p)] * 5
    adv.GetAce.argtypes = [ctypes.c_void_p, wintypes.DWORD, P(ctypes.c_void_p)]
    adv.GetLengthSid.argtypes = [ctypes.c_void_p]
    adv.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, P(wintypes.LPWSTR)]
    adv.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD,
                                                                         P(ctypes.c_void_p), P(wintypes.ULONG)]
    adv.SetNamedSecurityInfoW.argtypes = [wintypes.LPWSTR, ctypes.c_int, wintypes.DWORD, ctypes.c_void_p,
                                          ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    adv.GetSecurityDescriptorOwner.argtypes = [ctypes.c_void_p, P(ctypes.c_void_p), P(wintypes.BOOL)]
    adv.GetSecurityDescriptorDacl.argtypes = [ctypes.c_void_p, P(wintypes.BOOL), P(ctypes.c_void_p), P(wintypes.BOOL)]
    adv.GetSecurityDescriptorControl.argtypes = [ctypes.c_void_p, P(wintypes.WORD), P(wintypes.DWORD)]
    adv.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, P(wintypes.HANDLE)]
    adv.GetTokenInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
                                        P(wintypes.DWORD)]
    adv.CheckTokenMembership.argtypes = [wintypes.HANDLE, ctypes.c_void_p, P(wintypes.BOOL)]
    adv.ConvertStringSidToSidW.argtypes = [wintypes.LPCWSTR, P(ctypes.c_void_p)]
    k32.LocalFree.argtypes = [ctypes.c_void_p]
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    return ctypes, wintypes, adv, k32


def _sid_text(ctypes, wintypes, adv, k32, p) -> str:
    s = wintypes.LPWSTR()
    if not adv.ConvertSidToStringSidW(p, ctypes.byref(s)):
        return "?"
    try:
        return s.value
    finally:
        k32.LocalFree(s)


def _token_info(cls: int, use=None):
    """The current process token's information of class cls: use(buffer) called while the buffer is alive (pointers in
    it, such as TOKEN_USER's Sid, point into it - copying its bytes out and reading them later read freed memory);
    without use, its bytes (for classes without pointers). None when it cannot be read."""
    ctypes, wintypes, adv, k32 = _api()
    tok = wintypes.HANDLE()
    if not adv.OpenProcessToken(k32.GetCurrentProcess(), 0x0008, ctypes.byref(tok)):        # TOKEN_QUERY
        return None
    try:
        n = wintypes.DWORD()
        adv.GetTokenInformation(tok, cls, None, 0, ctypes.byref(n))
        if not n.value:
            return None
        buf = ctypes.create_string_buffer(n.value)
        if not adv.GetTokenInformation(tok, cls, buf, n, ctypes.byref(n)):
            return None
        return use(buf) if use is not None else buf.raw
    finally:
        k32.CloseHandle(tok)


def my_sid() -> str:
    """This process's user SID as text ("" when it cannot be read): converted while the token buffer is alive."""
    ctypes, wintypes, adv, k32 = _api()
    got = _token_info(1, lambda buf: _sid_text(ctypes, wintypes, adv, k32,          # TokenUser.User.Sid
                                               ctypes.cast(buf, ctypes.POINTER(ctypes.c_void_p))[0]))
    return got or ""


def elevated_admin() -> bool:
    """This process runs elevated as a member of Administrators (its new files are then owned by Administrators)."""
    ctypes, wintypes, adv, k32 = _api()
    raw = _token_info(20)                                                 # TokenElevation
    if not raw or not int.from_bytes(raw[:4], "little"):
        return False
    sid = ctypes.c_void_p()
    if not adv.ConvertStringSidToSidW(ADMINS, ctypes.byref(sid)):
        return False
    try:
        member = wintypes.BOOL()
        return bool(adv.CheckTokenMembership(None, sid, ctypes.byref(member)) and member.value)
    finally:
        k32.LocalFree(sid)


def read(path: str) -> tuple[str, list[tuple[int, int, int, str]]] | None:
    """(owner SID, [(type, flags, mask, sid)]) of path; None when it cannot be read; aces None-free (no list at all
    = a single allow-everything entry for Everyone)."""
    ctypes, wintypes, adv, k32 = _api()
    owner, dacl, sd = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    if adv.GetNamedSecurityInfoW(path, 1, 0x1 | 0x4, ctypes.byref(owner), None, ctypes.byref(dacl), None,
                                 ctypes.byref(sd)) != 0:
        return None
    try:
        o = _sid_text(ctypes, wintypes, adv, k32, owner.value) if owner.value else "?"
        if not dacl.value:
            return o, [(ALLOW, 0, 0x10000000, "S-1-1-0")]
        count = ctypes.cast(dacl.value + 4, ctypes.POINTER(ctypes.c_ushort))[0]      # ACL.AceCount
        aces = []
        for i in range(count):
            ace = ctypes.c_void_p()
            if not adv.GetAce(dacl.value, i, ctypes.byref(ace)):
                return None
            kind, flags = ctypes.string_at(ace.value, 2)
            if kind in (ALLOW, DENY):
                mask = ctypes.cast(ace.value + 4, ctypes.POINTER(ctypes.c_uint32))[0]
                aces.append((kind, flags, mask, _sid_text(ctypes, wintypes, adv, k32, ace.value + 8)))
            else:
                aces.append((kind, flags, 0, "?"))
        return o, aces
    finally:
        k32.LocalFree(sd)


def problem(path: str) -> str:
    """Why path (a file or folder of this account's private ones) is not private on Windows; "" when it is, and
    always "" elsewhere."""
    if os.name != "nt":
        return ""
    try:
        got, me = read(path), my_sid()
        if got is None or not me:
            return f"the access rights of {path} cannot be read"
        why = judge(got[0], got[1], me, admin_owner_ok=got[0] == ADMINS and elevated_admin())
        return f"{path}: {why}" if why else ""
    except Exception as e:                                # noqa: BLE001
        return f"the access rights of {path} cannot be read ({type(e).__name__})"


def private_sddl(me: str, folder: bool) -> str:
    """The private list: owner me; this account, SYSTEM, Administrators full control (inherited by what is made in a
    folder), protected from the parent's entries (P)."""
    inh = "OICI" if folder else ""
    return f"O:{me}D:P(A;{inh};FA;;;{me})(A;{inh};FA;;;SY)(A;{inh};FA;;;BA)"


def protect(path: str) -> bool:
    """Gives path the private list (private_sddl), protected from inheritance (SetNamedSecurityInfoW with
    PROTECTED_DACL_SECURITY_INFORMATION), this account its owner. Only for this account's own files: ensure() refuses
    a foreign owner before ever calling it. True when it was set."""
    if os.name != "nt":
        return True
    try:
        ctypes, wintypes, adv, k32 = _api()
        me = my_sid()
        if not me:
            return False
        sd, n = ctypes.c_void_p(), wintypes.ULONG()
        if not adv.ConvertStringSecurityDescriptorToSecurityDescriptorW(private_sddl(me, os.path.isdir(path)), 1,
                                                                        ctypes.byref(sd), ctypes.byref(n)):
            return False
        try:
            owner, dacl = ctypes.c_void_p(), ctypes.c_void_p()
            d1, d2, present = wintypes.BOOL(), wintypes.BOOL(), wintypes.BOOL()
            if not adv.GetSecurityDescriptorOwner(sd, ctypes.byref(owner), ctypes.byref(d1)) or \
                    not adv.GetSecurityDescriptorDacl(sd, ctypes.byref(present), ctypes.byref(dacl), ctypes.byref(d2)):
                return False
            # OWNER | DACL | PROTECTED_DACL
            return adv.SetNamedSecurityInfoW(path, 1, 0x1 | 0x4 | 0x80000000, owner, None, dacl, None) == 0
        finally:
            k32.LocalFree(sd)
    except Exception:                                     # noqa: BLE001
        return False


def dacl_protected(path: str) -> bool | None:
    """The access list of path is protected from inheritance (SE_DACL_PROTECTED); None when it cannot be read."""
    if os.name != "nt":
        return None
    ctypes, wintypes, adv, k32 = _api()
    dacl, sd = ctypes.c_void_p(), ctypes.c_void_p()
    if adv.GetNamedSecurityInfoW(path, 1, 0x4, None, None, ctypes.byref(dacl), None, ctypes.byref(sd)) != 0:
        return None
    try:
        ctl, rev = wintypes.WORD(), wintypes.DWORD()
        if not adv.GetSecurityDescriptorControl(sd, ctypes.byref(ctl), ctypes.byref(rev)):
            return None
        return bool(ctl.value & 0x1000)
    finally:
        k32.LocalFree(sd)


def owner_problem(path: str) -> str:
    """Why path's owner is not this account ("" when it is; Administrators for an elevated member of it)."""
    if os.name != "nt":
        return ""
    try:
        got, me = read(path), my_sid()
        if got is None or not me:
            return f"the owner of {path} cannot be read"
        if got[0] == me or (got[0] == ADMINS and elevated_admin()):
            return ""
        return f"{path}: its owner is {got[0]}, not this account"
    except Exception as e:                                # noqa: BLE001
        return f"the owner of {path} cannot be read ({type(e).__name__})"


def owner_sid(path: str) -> str | None:
    """The SID of path's owner; None when it cannot be read (and elsewhere)."""
    if os.name != "nt":
        return None
    try:
        got = read(path)
        return got[0] if got else None
    except Exception:                                     # noqa: BLE001
        return None


def owner_sid_fd(fd: int) -> str | None:
    """The SID of the owner of the file open as descriptor fd, read from the open handle (GetSecurityInfo): the owner
    of the file that was read, whatever stands at its path by now. None when it cannot be read (and elsewhere)."""
    if os.name != "nt":
        return None
    try:
        import msvcrt
        ctypes, wintypes, adv, k32 = _api()
        adv.GetSecurityInfo.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.DWORD] + [ctypes.POINTER(ctypes.c_void_p)] * 5
        adv.GetSecurityInfo.restype = wintypes.DWORD
        owner, sd = ctypes.c_void_p(), ctypes.c_void_p()
        if adv.GetSecurityInfo(wintypes.HANDLE(msvcrt.get_osfhandle(fd)), 1, 0x1, ctypes.byref(owner), None, None, None,
                               ctypes.byref(sd)) != 0 or not owner.value:
            return None
        try:
            return _sid_text(ctypes, wintypes, adv, k32, owner.value) or None
        finally:
            k32.LocalFree(sd)
    except Exception:                                     # noqa: BLE001
        return None


def owner_problem_fd(fd: int) -> str:
    """Why the owner of the file open as descriptor fd is not this account ("" when it is; Administrators for an
    elevated member of it): owner_sid_fd, so it is the owner of the file that was read."""
    if os.name != "nt":
        return ""
    try:
        got = owner_sid_fd(fd)
        if not got:
            return "the owner of the open file cannot be read"
        me = my_sid()
        if not me:
            return "this account's identity cannot be read"
        if got == me or (got == ADMINS and elevated_admin()):
            return ""
        return f"the open file's owner is {got}, not this account"
    except Exception as e:                                # noqa: BLE001
        return f"the owner of the open file cannot be read ({type(e).__name__})"


def ensure(path: str) -> str:
    """path made private when it is not (protect), then why it still is not ("" when it is). Elsewhere: ""."""
    if os.name != "nt":
        return ""
    why = problem(path)
    if not why:
        return ""
    foreign = owner_problem(path)
    if foreign:                             # (another account's file or folder is never adopted - its content not
        return foreign                      # trusted: refused as it is)
    if protect(path):
        why = problem(path)
    return why
