# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""Download from EMPIAR (empiar.py), the entry: limits and waits, EBI's addresses, the entry's description from the
EMPIAR and EMDB APIs."""
from __future__ import annotations

from . import modparts
modparts.part(__name__, "empiar")          # (this file's code runs in empiar's namespace: modparts.include)

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request

from . import netssl
from . import tutorial as _tut

DownloadError, Stopped = _tut.DownloadError, _tut.Stopped
UA = "celeris/1.0 (EMPIAR download)"
TIMEOUT_S = 60                      # a connection silent this long is dropped and tried again
RETRIES = 6                         # failures in a row (no byte received) before a segment moves on (FTP, or gives up)
MAX_RESTARTS = 4                    # a file started again from byte 0 (the host ignored a range, its copy changed, the
                                    # move to FTP) this often in one run: failed, named - a host answering so every time
                                    # restarted it for ever
SEG_MIN = 32 << 20                  # a segment is at least this long; files under 2x are fetched in one piece
PUBLISH_S = 2.0                     # the summary's progress, this often
SETTLE_S = 2.0                      # .verified.json trusts a file by size and mtime: a file is remembered only when its mtime
                                    # was at least this old as its check began (_remember), so any later write moves the
                                    # mtime off the remembered one; a file this job wrote is checked once its mtime is this
                                    # old (_Settle; its mtime is never set: set SETTLE_S back, an incremental scan with a
                                    # cutoff missed a file published just after it). File systems stamp mtimes in steps
                                    # (Linux 5.15 + ext4: the 4 ms kernel tick; ext4 with small inodes 1 s, FAT 2 s): a
                                    # same-size rewrite within the step of the last write before the check kept size and
                                    # mtime and passed unread
SETTLE_WAIT_MAX = 10.0              # the longest a check waits for its file to settle (an mtime ahead of this clock: a
                                    # network file system's server; the file is then checked, not remembered)
UNKNOWN_CLOCK_S = 60.0              # a folder whose clock cannot be measured (no file can be made there) is taken as
                                    # this far behind this one: its files are remembered only when this much older
SETTLED = "settled"                 # .verified.json's fourth field: remembered under SETTLE_S. An older record (three
                                    # fields) is trusted when its file's mtime is SETTLE_S older than the record file's own
                                    # (_already); else checked again
LIST_TRIES = 5                      # a folder's listing for the page / MCP: tries (refused / dropped / 5xx), waiting
LIST_WAIT_S = 2.0                   # LIST_WAIT_S, 2x, 4x ... (at most 30 s) between them
JOB_LIST_TRIES = 6                  # in a download (job, CLI): tries over about 10 min, waiting 20, 40, 80, 160, 300 s
JOB_LIST_WAIT_S = 20.0              # (EBI's listing fails for minutes now and then: 30 s of waits is too short for
LIST_WAIT_MAX_S = 300.0             # a download of hours)
LISTING = "listing.json"            # a job's last good listing of each folder (data/jNNN_listing.json)
MAX_DIRS = 4000                     # folders listed for one selection at most
MANIFEST = "EMPIAR-{id}_manifest.json"
GB = 1e9
ASPERA_PORT = 33001
CHECKSUM_FILE = re.compile(r"(md5|sha1|sha256|sha-256|checksum)", re.I)
# movie files (moviejobs.MOVIE_EXT) and compressed ones as EMPIAR has them; "first N movies" counts these
MOVIE_EXT = (".tif", ".tiff", ".mrc", ".mrcs", ".eer", ".tif.bz2", ".tiff.bz2", ".mrc.bz2", ".mrcs.bz2", ".mrc.gz")


def _base(env: str, default: str) -> str:
    return (os.environ.get(env) or default).rstrip("/") + "/"


def http_root(eid: str) -> str:
    """The entry's public folder over https (CELERIS_EMPIAR_HTTP: another root, the tests' local server)."""
    return _base("CELERIS_EMPIAR_HTTP", "https://ftp.ebi.ac.uk/empiar/world_availability") + f"{eid}/"


def ftp_root(eid: str) -> str:
    return _base("CELERIS_EMPIAR_FTP", "ftp://ftp.ebi.ac.uk/empiar/world_availability") + f"{eid}/"


def aspera_host() -> str:
    return os.environ.get("CELERIS_EMPIAR_ASPERA_HOST") or "fasp.ebi.ac.uk"


def entry_id(entry) -> str:
    """'10204', 'EMPIAR-10204', 'empiar 10204' -> '10204'."""
    s = re.sub(r"^EMPIAR[-_ ]*", "", str(entry or "").strip().upper())
    if not re.fullmatch(r"\d{4,6}", s):
        raise ValueError(f"EMPIAR entry {entry!r}: expected a number such as 10204 or EMPIAR-10204")
    return s


def _gb(b) -> str:
    return f"{(b or 0) / GB:.2f} GB" if (b or 0) < 10 * GB else f"{(b or 0) / GB:.1f} GB"


def _urlopen(url: str, headers=None, method=None, timeout=TIMEOUT_S):
    req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})}, method=method)
    return netssl.urlopen(req, timeout=timeout)


def _get_json(url: str, timeout: float = 30):
    with _urlopen(url, {"Accept": "application/json"}, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


# ------------------------------------------------------------------------------------------------- metadata
def _num(x):
    if isinstance(x, dict):
        x = x.get("valueOf_", x.get("value"))
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _emdb_microscopy(d: dict) -> dict:
    """Voltage, Cs, total dose, detector, fitted models from an EMDB entry's JSON (the first microscopy record)."""
    out = {}
    try:
        sd = (d.get("structure_determination_list") or {}).get("structure_determination") or []
        mic = ((sd[0].get("microscopy_list") or {}).get("microscopy") or [{}])[0] if sd else {}
    except (AttributeError, IndexError, TypeError):
        mic = {}
    if mic:
        out["kv"] = _num(mic.get("acceleration_voltage"))
        out["cs_mm"] = _num(mic.get("nominal_cs"))
        rec = ((mic.get("image_recording_list") or {}).get("image_recording") or [{}])[0]
        out["dose_total"] = _num(rec.get("average_electron_dose_per_image"))
        det = rec.get("film_or_detector_model")
        out["detector"] = (det.get("valueOf_") if isinstance(det, dict) else det) or ""
        out["microscope"] = mic.get("microscope") or ""
    xr = d.get("crossreferences") or {}
    pdbs = ((xr.get("pdb_list") or {}).get("pdb_reference") or [])
    out["pdb"] = sorted({str(p.get("pdb_id") or "").upper() for p in pdbs if p.get("pdb_id")})
    adm = d.get("admin") or {}
    out["emdb_title"] = adm.get("title") or ""
    return {k: v for k, v in out.items() if v not in (None, "")}


def entry_info(entry, get=None) -> dict:
    """What EMPIAR (and the entry's first related EMDB entry) state about the data, each value with where it comes
    from. A network call (only when asked); `get(url)` -> JSON (the tests' stand-in)."""
    eid = entry_id(entry)
    get = get or _get_json
    api = _base("CELERIS_EMPIAR_API", "https://www.ebi.ac.uk/empiar/api/entry")
    d = get(f"{api}{eid}/")
    e = d.get(f"EMPIAR-{eid}") or (next(iter(d.values())) if isinstance(d, dict) and len(d) == 1 else d)
    sets = []
    for s in e.get("imagesets") or []:
        sets.append(dict(name=s.get("name") or "", directory=str(s.get("directory") or "").strip("/"),
                         category=s.get("category") or "", data_format=s.get("data_format") or "",
                         n=s.get("num_images_or_tilt_series"), frames=s.get("frames_per_image"),
                         apix=_num(s.get("pixel_width")), details=s.get("details") or "",
                         width=s.get("image_width"), height=s.get("image_height")))
    emdb = [x for x in (e.get("cross_references") or []) if str(x).upper().startswith("EMD-")]
    cits = e.get("citation") or []
    doi = next((c.get("doi") for c in cits if c.get("doi")), None)
    info = dict(entry=f"EMPIAR-{eid}", id=eid, title=e.get("title") or "", entry_doi=e.get("entry_doi") or "",
                dataset_size=e.get("dataset_size") or "", release_date=e.get("release_date") or "",
                authors=[(a.get("author") or {}).get("name") for a in e.get("authors") or [] if (a.get("author") or {}).get("name")],
                imagesets=sets, emdb=emdb, empiar_refs=list(e.get("empiar_references") or []), citation_doi=doi,
                experiment_type=e.get("experiment_type") or "", url=f"https://www.ebi.ac.uk/empiar/EMPIAR-{eid}/",
                values={}, notes=[])
    vals = info["values"]
    movies = [s for s in sets if "multiframe" in s["category"].lower() or "movie" in s["name"].lower()] or \
             [s for s in sets if "micrograph" in s["category"].lower()]
    if movies and movies[0]["apix"]:
        m = movies[0]
        vals["apix"] = dict(value=m["apix"], source=f"EMPIAR's image set '{m['name']}'")
        if len({s['apix'] for s in movies if s['apix']}) > 1:
            info["notes"].append("the image sets state different pixel sizes: check which one your movies have")
        if m.get("frames"):
            info["frames"] = m["frames"]
    if emdb:
        emdb_api = _base("CELERIS_EMDB_API", "https://www.ebi.ac.uk/emdb/api/entry")
        try:
            em = _emdb_microscopy(get(f"{emdb_api}{emdb[0]}"))
        except Exception as x:                       # noqa: BLE001 - the EMPIAR part stands on its own
            em = {}
            info["notes"].append(f"{emdb[0]} could not be read: {x}")
        src = emdb[0]                                # (the EMDB entry of this data)
        for k in ("kv", "cs_mm", "dose_total"):
            if em.get(k) is not None:
                vals[k] = dict(value=em[k], source=src)
        for k in ("detector", "microscope", "emdb_title"):
            if em.get(k):
                info[k] = em[k]
        info["pdb"] = em.get("pdb", [])
        if len(emdb) > 1:
            info["notes"].append(f"{len(emdb)} related EMDB entries; voltage, Cs and dose are those of {emdb[0]}")
    return info
