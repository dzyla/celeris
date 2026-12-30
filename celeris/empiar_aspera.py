# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""Download from EMPIAR (empiar.py), transfer with IBM Aspera's ascp."""
from __future__ import annotations

from . import modparts
modparts.part(__name__, "empiar")          # (this file's code runs in empiar's namespace: modparts.include)

import contextlib
import ftplib
import os
import re
import shutil
import subprocess
import threading
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from . import netssl
from .empiar_entry import (
    ASPERA_PORT, DownloadError, RETRIES, SETTLE_WAIT_MAX, Stopped, aspera_host, ftp_root, http_root)
from .empiar_listing import Item, _UNITS
from .empiar_files import Progress
from .empiar_verify import _already, _begin, _check, _forget, _head, _record, _remember, _settle_wait, _ver_tag
from .empiar_fetch import _pause


# ------------------------------------------------------------------------------------------------- aspera
ASCP_LINE = re.compile(r"^(?P<name>\S.*?)\s+(?P<pct>\d{1,3})%\s+(?P<amt>[\d.]+\s*[KMGT]?B)\s+(?P<rate>[\d.]+\s*[KMGT]?b/s)")


def check_aspera(ascp: str, key: str) -> list[str]:
    """What is missing for an aspera download (the user's own ascp program and key file)."""
    out = []
    a = os.path.expanduser(str(ascp or "").strip())
    k = os.path.expanduser(str(key or "").strip())
    if not a:
        out.append("give the path to your ascp program (ascp): Celeris does not download or ship it")
    elif not (os.path.isfile(a) and os.access(a, os.X_OK)):
        out.append(f"ascp {a}: not an executable file")
    if not k:
        out.append("give your Aspera key file (aspera_key): Celeris does not download or ship it")
    elif not os.path.isfile(k):
        out.append(f"aspera_key {k}: no such file")
    return out


def aspera_command(s, eid: str, list_file: str, dest_dir: str) -> list[str]:
    """The ascp command for the files of one folder (EMPIAR FAQ's flags; -k 2 resumes a partial file)."""
    netssl.allowed()                                    # (the administrator's policy: downloads)
    return [os.path.expanduser(s.ascp), "-QT", "-l", str(s.aspera_rate or "200M"), f"-P{ASPERA_PORT}", "-k", "2",
            "-i", os.path.expanduser(s.aspera_key), "--mode=recv", f"--host={aspera_host()}",
            f"--user={s.aspera_user or 'fasp-public'}", f"--file-list={list_file}", dest_dir]


def remote_path(eid: str, rel: str) -> str:
    return f"/empiar/world_availability/{eid}/{rel}"


def _exact_sizes(eid: str, items: list[Item], log) -> None:
    """Exact sizes of items with rounded ones (HEAD over https, 16 at once; FTP LIST of the folder when HEAD fails)."""
    need = [i for i in items if i.approx or i.size is None]
    if not need:
        return
    log(f"[empiar] exact sizes of {len(need)} files")

    def one(i):
        q = "/".join(urllib.parse.quote(p) for p in i.path.split("/"))
        n = _head(http_root(eid) + q)[0]
        if n is not None:
            i.size, i.approx = n, False
    with ThreadPoolExecutor(max_workers=16, thread_name_prefix="empiar-head") as pool:
        list(pool.map(one, need))
    left = {}
    for i in need:
        if i.approx:
            left.setdefault(i.path.rsplit("/", 1)[0] if "/" in i.path else "", []).append(i)
    for d, its in left.items():
        try:
            u = urllib.parse.urlparse(ftp_root(eid) + d)
            netssl.allowed()                            # (the administrator's policy: downloads)
            f = ftplib.FTP(u.hostname, timeout=30)
            f.login()
            lines = []
            f.retrlines("LIST " + u.path, lines.append)
            f.close()
            sizes = {}
            for ln in lines:
                parts = ln.split(None, 8)
                if len(parts) == 9 and parts[4].isdigit():
                    sizes[parts[8]] = int(parts[4])
            for i in its:
                n = sizes.get(i.path.rsplit("/", 1)[-1])
                if n is not None:
                    i.size, i.approx = n, False
        except Exception:                                # noqa: BLE001 - the rounded size then (checked within 2 %)
            pass


def _ascp_bytes(txt: str) -> float:
    m = re.match(r"([\d.]+)\s*([KMGT]?)", txt.strip())
    return float(m.group(1)) * _UNITS[m.group(2).upper()] if m else 0.0


def _download_aspera(eid, items, dest, s, stop, prog: Progress, ver, sums, manifest, log, set_cmd):
    miss = check_aspera(s.ascp, s.aspera_key)
    if miss:
        raise DownloadError("aspera: " + "; ".join(miss))
    errs = []
    groups: dict[str, list[Item]] = {}
    for it in items:
        full = os.path.join(dest, *it.path.split("/"))
        if _already(it.path, full, it, ver, sums, stop, manifest, prog, "aspera", remote_path(eid, it.path), log):
            continue
        groups.setdefault(it.path.rsplit("/", 1)[0] if "/" in it.path else "", []).append(it)
    work = os.path.join(dest, ".celeris_aspera")
    os.makedirs(work, exist_ok=True)
    n_sess = max(1, int(getattr(s, "connections", 1) or 1))
    units = []                                            # (folder, files): each folder's files dealt over the sessions
    for d, its in groups.items():
        k = min(n_sess, len(its))
        parts = [[] for _ in range(k)]
        load = [0] * k
        for it in sorted(its, key=lambda i: -(i.size or 0)):   # largest first onto the lightest list
            j = load.index(min(load))
            parts[j].append(it)
            load[j] += it.size or 0
        units += [(d, sorted(x, key=lambda i: i.path)) for x in parts if x]

    def one(gi, d, its):
        if stop.is_set():
            raise Stopped()
        waited = [0.0]                                    # (seconds this list's checks waited for files to settle)
        ddir = os.path.join(dest, *d.split("/")) if d else dest
        os.makedirs(ddir, exist_ok=True)
        lst = os.path.join(work, f"list{gi:04d}.txt")
        with open(lst, "w", encoding="utf-8") as fh:
            fh.write("".join(remote_path(eid, i.path) + "\n" for i in its))
        cmd = aspera_command(s, eid, lst, ddir)
        set_cmd(cmd)
        sizes = {i.path.rsplit("/", 1)[-1]: i for i in its}
        seen = {n: 0 for n in sizes}

        def on_disk(name):
            p = os.path.join(ddir, name)
            for q in (p, p + ".aspx", p + ".partial"):
                with contextlib.suppress(OSError):
                    return os.path.getsize(q)
            return 0
        for n, it in sizes.items():
            got = on_disk(n)
            seen[n] = got
            prog.have(got)
        last_err, ok = "", False
        for attempt in range(1, RETRIES + 1):
            log(f"[empiar] aspera, {len(its)} files into {ddir} (attempt {attempt}): {' '.join(cmd[:1] + ['...'] + cmd[-4:])}")
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            buf, lines = b"", []
            stop_t = threading.Thread(target=lambda: (stop.wait(), p.poll() is None and p.terminate()), daemon=True)
            stop_t.start()

            def take(text):
                m = ASCP_LINE.match(text.strip())
                if m and m.group("name").strip().rsplit("/", 1)[-1] in sizes:
                    name = m.group("name").strip().rsplit("/", 1)[-1]
                    it = sizes[name]
                    n = int(int(m.group("pct")) / 100 * (it.size or _ascp_bytes(m.group("amt"))))
                    n = max(n, on_disk(name))
                    if n > seen[name]:
                        prog.add(n - seen[name])
                        seen[name] = n
                    prog.start_file(it.path, seen[name], it.size)
                elif text.strip():
                    lines.append(text.strip())
            while True:
                b = p.stdout.read1(1 << 14) if hasattr(p.stdout, "read1") else p.stdout.read(1 << 14)
                if not b:
                    break
                buf += b
                parts = re.split(rb"[\r\n]", buf)
                buf = parts.pop()
                for x in parts:
                    take(x.decode("utf-8", "replace"))
            take(buf.decode("utf-8", "replace"))
            rc = p.wait()
            if stop.is_set():
                raise Stopped()
            for n in sizes:                               # what is on disk now (a resumed file, an unparsed line)
                got = on_disk(n)
                if got != seen[n]:
                    prog.add(got - seen[n])
                    seen[n] = got
            if rc == 0:
                ok = True
                break
            last_err = next((x for x in reversed(lines) if re.search(r"error|fail|denied|refused|timeout", x, re.I)),
                            lines[-1] if lines else f"exit code {rc}")
            log(f"[empiar] ascp ended with code {rc}: {last_err}")
            if re.search(r"authenticat|permission denied|key", last_err, re.I):
                break                                     # a key / login problem does not go away by retrying
            if _pause(stop, min(2 ** attempt, 60)):
                raise Stopped()
        for it in its:
            name = it.path.rsplit("/", 1)[-1]
            full = os.path.join(ddir, name)
            if not ok and not os.path.exists(full):
                errs.append(f"{it.path}: ascp: {last_err}")
                prog.end_file(it.path, False)
                continue
            try:
                n = os.path.getsize(full)
            except OSError:
                errs.append(f"{it.path}: not written by ascp ({last_err or 'no error given'})")
                prog.end_file(it.path, False)
                continue
            if it.size is not None and (n != it.size if not it.approx else abs(n - it.size) > 0.02 * it.size):
                errs.append(f"{it.path}: {n:,} bytes on disk, the host has {it.size:,}")
                prog.end_file(it.path, False)
                continue
            _forget(ver, it.path)
            waited[0] += _settle_wait(full, stop, ver, max(0.0, SETTLE_WAIT_MAX - waited[0]))   # (its mtime is never
            if stop.is_set():                             # set; at most SETTLE_WAIT_MAX in all for a file list)
                raise Stopped()
            before = _begin(full, ver)
            chk = _check(it.path, full, sums, stop)
            if chk.get("ok") is False:
                errs.append(f"{it.path}: " + (f"does not read as an image ({chk.get('why')})" if chk.get("by") == "decode"
                                              else f"{chk['algo']} does not match the published checksum"))
                prog.end_file(it.path, False)
                continue
            if it.approx:
                chk.setdefault("note", "size within 2 % of the listing's rounded size")
            _remember(ver, it.path, full, _ver_tag(chk), before)
            _record(manifest, it.path, full, n, chk, "aspera", f"{aspera_host()}:{remote_path(eid, it.path)}")
            prog.end_file(it.path, True)

    if n_sess > 1 and len(units) > 1:
        log(f"[empiar] aspera: {len(units)} file lists, {min(n_sess, len(units))} ascp sessions at once")
    with ThreadPoolExecutor(max_workers=min(n_sess, len(units)) or 1, thread_name_prefix="empiar-ascp") as pool:
        futs = [pool.submit(one, gi, d, its) for gi, (d, its) in enumerate(units)]
        first = None
        for f in futs:
            try:
                f.result()
            except BaseException as e:                    # noqa: BLE001 - the first one raised after all ended
                first = first or e
        if first is not None:
            raise first
    shutil.rmtree(work, ignore_errors=True)
    return errs
