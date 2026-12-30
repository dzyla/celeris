# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""E2: prospective unattended Live panel (records/benchmarks/e2-unattended-panel.md; frozen list and
protocol in records/data/e2-unattended-panel-prereg.json). New public EMPIAR entries, each run as a Live session twice (select rule
"resolution", the default, and "auto"), unattended, scored against the deposited model.

    # selection (metadata only; before any movie is read)
    python scripts/e2_panel.py candidates SCAN.jsonl EMDB.jsonl EXCLUDED.json --out cands.json
    python scripts/e2_panel.py listing EMPIAR --out DIR/listing.json         # the entry's files (EBI HTTPS mirror)
    python scripts/e2_panel.py choose cands.json LISTINGS_DIR --out sets.json # the rule: rank, quotas, file checks
    # per entry (on the machine that holds the data)
    python scripts/e2_panel.py fetch sets.json EMPIAR --data DIR              # the chosen movies, gain, model, map
    python scripts/e2_panel.py config sets.json EMPIAR --data DIR --out cfg.json   # e2e_bench's config of the entry
    python scripts/e2_panel.py run cfg.json --arm resolution|auto --root DIR  # e2e_bench live, the frozen options
    python scripts/e2_panel.py score DIR                                      # map-model scores + the protocol's verdict
    # the record
    python scripts/e2_panel.py prereg EXCLUDED.json cands.json sets.json --out PREREG.json   # the frozen record
    python scripts/e2_panel.py record PREREG.json RESULTS_DIR --out RESULTS.json        # (after the runs)

The rules (selection, success, warnings, interventions, the S2 decision) are in RULES below and in the record; the
record keeps no paths (public_record)."""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

BASE = "https://ftp.ebi.ac.uk/empiar/world_availability/"
MOVIE_EXT = (".tif", ".tiff", ".eer", ".mrc", ".mrcs", ".tif.bz2")
FORMATS = ("TIFF", "EER", "MRC", "MRCS")

# ---------------------------------------------------------------------------------------------------------- the rules
RULES = dict(
    candidates=("EMPIAR entries 10001-13099 (EMPIAR REST API scan of 2026-11-27) with a 'micrographs - multiframe' image "
                "set of >= 300 movies in TIFF, EER, MRC or MRCS; no tilt-series set; exactly one EMDB cross reference, "
                "single particle, not helical, at least one fitted PDB model, reported resolution <= 4.5 A, 300 kV; "
                "released 2019 or later; not excluded"),
    excluded=("the 127 IDs excluded for E1 (75 named in the repository or in our own records, 74 cryoSPARC tutorial / "
              "benchmark / paper sets, 22 in both), the 10 E1 sets (9 run + the replacement), and every EMPIAR ID "
              "named in the repository or in our own records on 2026-11-30"),
    classes=dict(
        preferred_orientation="the EMPIAR image sets' names / details or the titles mention a tilted collection "
                              "(a stage tilt of 10-99 deg, tilted micrographs / movies) or preferred orientation "
                              "(TILTED below); the movie set used is the entry's largest, as for every class",
        small="< 150 kDa: the fitted model's weight (RCSB rcsb_entry_info.molecular_weight of the first fitted PDB "
              "entry; EMDB's sample weights mix units)",
        membrane="the model's PDB keywords hold MEMBRANE, or the EMDB / EMPIAR title, keywords or sample name name a "
                 "membrane protein (membrane, channel, transporter, GPCR, nanodisc, detergent, micelle, pump, "
                 "exchanger, porin, transmembrane, lipid, symporter, antiporter, G-protein-coupled, ATP synthase, "
                 "photosystem, complex I, cytochrome oxidase)",
        soluble_symmetric="none of the above, point group not C1",
        soluble_asymmetric="none of the above, C1"),
    class_order=("preferred_orientation", "small", "membrane", "soluble_symmetric", "soluble_asymmetric"),
    quota=dict(preferred_orientation=4, small=5, membrane=5, soluble_symmetric=5, soluble_asymmetric=5),
    format_cap=dict(TIFF=14, EER=6, MRC=6),
    rank="within a class, candidates in the order of sha256('e2-2026-11-30:' + EMPIAR ID) (a fixed pseudo-random "
         "order); the first that pass the file check and keep the format caps are taken (MRCS counts as MRC)",
    file_check=("the entry's file listing (EBI HTTPS mirror) holds >= 300 movie files of the set's format (> 20 MB "
                "each, not named as a gain) in one folder; at download the chosen movies must read (frames, size): "
                "an entry that does not is replaced by the next candidate of its class, recorded"),
    movies=("N movies evenly spaced over that folder's movies in name order: index round(i (M - 1) / (N - 1)); "
            "N = 300 for small, membrane and preferred-orientation entries, 200 otherwise; when N x the mean movie "
            "size exceeds 400 GB, N = max(100, floor(400 GB / mean size))"),
)
# what a user states about an entry (the Live page's job forms), from the deposition; everything else at its default
FACTS = dict(
    acquisition=("kV and Cs from EMDB; total dose from EMDB (average electron dose per image; 50 e per A^2 when missing, "
                 "recorded); amplitude contrast 0.1 (the default); pixel size: the EMPIAR image set's; movies wider than "
                 "7000 px are super-resolution: bin 2, and the pixel given is the EMPIAR one when it is < 0.75 x the "
                 "EMDB map's pixel, else half of it (a map pixel 2 x the EMPIAR one with counting-size movies is a "
                 "binned map: the EMPIAR pixel kept, noted); a phase plate stated in EMDB: phase_shift fit (the movies "
                 "carry no acquisition file saying so); EER at the default grouping / upsampling"),
    gain=("a gain reference deposited in the entry (a file named as a gain beside or above the movies; several: the "
          "one in the movies' folder, else the first in name order, recorded); none deposited: 'estimate' for TIFF / "
          "EER and for integer MRC, '' (gain-corrected) for float MRC"),
    diameter=("Pick diameter = the fitted model's longest dimension (all atoms, principal axes), rounded to 10 A, at "
              "least 50 A (e2e_bench.diameter_from_model, as the 2026-11 panel)"),
    symmetry="the EMDB entry's point group (the user's choice; never detected)",
    model="the EMDB entry's first fitted PDB model (scoring only)",
)
# the run and the verdicts, fixed before any movie is processed
PROTOCOL = dict(
    arms=dict(resolution="Live select rule 'resolution' (the default: class resolution <= 10 A, share >= 0.5 %)",
              auto="Live select rule 'auto' (autoselect.py: resolution + contrast, Otsu split)"),
    session=("e2e_bench.py live: a private dashboard ticks the session and runs the queue; movies arrive at 400 "
             "per hour (copy, renamed when complete; 2 there at the start); the Live page's Start all; every stage "
             "option at its default except the select rule of the arm; the review switch 'unattended' on (the first "
             "flagged result of a 'resolution' session is retried with the automatic rule by the session itself); "
             "the session ends when the refine stage's job ends after the collection is over (or has a map and nothing "
             "changes for 10 min), when nothing changes for 45 min after the last movie, or at 12 h"),
    holds=("a review hold that waits for the user (any flag in an 'auto' session; a second flag in a 'resolution' "
           "session) is answered 'continue' by the harness 60 s after it appears, so the session goes on and its result "
           "is scored; each such answer is an intervention"),
    hardware=("the cluster's LSF GPU queue, one job per session: 2 GPUs of one node (RTX 4500 Ada 24 GB, shared mode "
              "within the job), 16 cores; sessions on a workstation (2 x RTX PRO 4000 24 GB) only for both arms of an "
              "entry, recorded"),
    final_map="the refine stage's job at the end (its best round); none: the session made no refined map",
    scoring=("panel_run.PanelBench.score_jobs (as the 2026-11-21 panel re-run): the deposited model docked into the half "
             "maps' average (both hands), modelfit's global search where the docked model's map-model FSC 0.5 is "
             "coarser than 10 A; map-model FSC 0.5 in the model mask (sustained crossing for the global fit)"),
    correct=("map-model FSC 0.5 <= 2 x the map's reported resolution (corrected masked FSC 0.143) and <= 8 A (not 12 "
             "A: a map of the particle's size and shape that is not the protein reaches 11-14 A)"),
    success="correct, and map-model FSC 0.5 <= d_dep + 2.0 A (d_dep: the EMDB entry's reported resolution from all "
            "its data; also reported: within d_dep + 1.0 A)",
    unattended_success="success with no intervention",
    warning=("a review reason (review.CHECKS / half-set check at the frozen thresholds) on the session's selection, "
             "InitialModel or Refine3D jobs - a hold, the unattended retry, or a reason standing on the final map's "
             "job; other job warnings are recorded, not counted"),
    caught="the final map is not correct (or there is none) and a warning was raised in the session",
    missed="the final map is not correct and no warning was raised in the session",
    false_alarm=("a warning on a result that was right: a flagged map job whose map is correct, or a flagged selection "
                 "from which a correct map was made; a flag the unattended retry replaced is reported apart (not "
                 "judged)"),
    intervention=("any action beyond the stated facts (acquisition, gain, diameter, symmetry) and Start all: a review "
                  "answer, a restart or resume, a changed setting or limit, a resubmission of a failed session; the "
                  "unattended retry is the session's own action, not an intervention"),
    failure_causes="read from the session record (stage failures, stalls, the step whose map first went wrong)",
    time="per session: first movie to the final map's last round (wall), and GPU-hours of the LSF job",
    s2_rule=("per entry, auto vs resolution by: (1) outcome class success > correct > not correct / no map; (2) at the "
             "same class, map-model FSC 0.5 better by more than max(0.2 A, 5 %); (3) at the same, fewer interventions. "
             "auto is proposed as Live's default only if it is no worse on every entry and "
             "better on at least one; otherwise not. Entries where either arm failed for a reason outside Celeris "
             "(node loss, download) are run again, not judged"),
    one_run="one session per arm per entry: run-to-run spread is not measured (a limitation stated with the result)",
)
SALT = "e2-2026-11-30:"
MEMBRANE = re.compile(r"membrane|channel|transporter|\bGPCR|nanodisc|detergent|micelle|\bpump\b|exchanger|porin|"
                      r"transmembrane|lipid|symporter|antiporter|receptor.*(coupled|G protein|Gs|Gi|Gq)|"
                      r"(G[- ]protein[- ]coupled)|ATP synthase|photosystem|complex I\b|cytochrome (c )?oxidase",
                      re.I)
TILTED = re.compile(r"\b[1-9]\d\s*(°|º|deg\w*)\s*(stage[ -]?)?tilt|stage[ -]?tilt(ed)?\s*(of|=|at|angle of)?\s*[1-9]\d|"
                    r"\btilted,? (multi-?frame |unaligned |multiframes )*(micrographs|movies|collection|data)|"
                    r"collected (at|with) (a )?[1-9]\d\s*(°|º|deg\w*)|[-_]TILT\b|"
                    r"preferred orientation|preferential orientation", re.I)


def rank_key(eid) -> str:
    return hashlib.sha256(f"{SALT}{int(eid)}".encode()).hexdigest()


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def classify(r: dict, pdb: dict) -> str:
    """The class of a candidate by the rules (pdb: the RCSB facts of its first fitted model)."""
    e = r["e"]
    text = " ".join(str(x or "") for x in (e.get("title"), e.get("keywords"), e.get("sample"), r.get("title")))
    sets_text = " ".join(str(s.get(k) or "") for s in r["sets"] for k in ("name", "details")) + " " + text
    mw = _f(pdb.get("mw_kda"))
    if TILTED.search(sets_text):
        return "preferred_orientation"
    if mw is not None and 0 < mw < 150:
        return "small"
    if "MEMBRANE" in str(pdb.get("keywords") or "").upper() or MEMBRANE.search(text + " " + str(pdb.get("title"))):
        return "membrane"
    sym = str(e.get("sym") or "C1").upper()
    return "soluble_asymmetric" if sym == "C1" else "soluble_symmetric"


def eligible(r: dict, excluded: set) -> str:
    """'' when the candidate passes the rules, else why not."""
    e = r.get("e") or {}
    if int(r["id"]) in excluded:
        return "excluded"
    if len(r.get("emdb") or []) != 1:
        return "not exactly one EMDB entry"
    if e.get("err"):
        return "EMDB unreadable"
    if e.get("method") != "singleParticle" or e.get("helical"):
        return "not single particle"
    if not e.get("pdb"):
        return "no fitted model"
    res = _f(e.get("res"))
    if res is None or res > 4.5:
        return "resolution > 4.5 A or none"
    if _f(e.get("kv")) != 300.0:
        return "not 300 kV"
    if str(r.get("release") or "")[:4] < "2019":
        return "released before 2019"
    fm = [s for s in r["sets"] if (s.get("data_format") or "") in FORMATS
          and int(s.get("num_images_or_tilt_series") or 0) >= 300]
    if not fm:
        return "no movie set of >= 300 in TIFF / EER / MRC"
    return ""


def cmd_candidates(a):
    excluded = set(json.load(open(a.excluded))["all"])
    rows = [json.loads(x) for x in open(a.emdb)]
    rcsb = json.load(open(a.rcsb)) if a.rcsb else {}
    out = []
    why = {}
    for r in rows:
        w = eligible(r, excluded)
        if w:
            why[w] = why.get(w, 0) + 1
            continue
        ms = max((s for s in r["sets"] if (s.get("data_format") or "") in FORMATS),
                 key=lambda s: int(s.get("num_images_or_tilt_series") or 0))
        e = r["e"]
        pdb = rcsb.get(str(r["id"])) or {}
        out.append(dict(id=int(r["id"]), cls=classify(r, pdb), rank=rank_key(r["id"]), release=r["release"],
                        model_kda=_f(pdb.get("mw_kda")), pdb_keywords=pdb.get("keywords"),
                        title=r["title"], emdb=r["emdb"][0], pdb=e["pdb"], res_a=_f(e["res"]),
                        sym=e.get("sym") or "C1", mw_mda=_f(e.get("mw_mda")) or _f(e.get("mw_sum_mda")),
                        detector=e.get("detector"), dose=_f(e.get("dose")), cs_mm=_f(e.get("cs")), kv=_f(e.get("kv")),
                        format="MRC" if ms["data_format"] == "MRCS" else ms["data_format"],
                        movies=int(ms["num_images_or_tilt_series"]), frames=ms.get("frames_per_image"),
                        width=ms.get("image_width"), apix=ms.get("pixel_width"), directory=ms.get("directory"),
                        set_name=ms.get("name"), set_details=(ms.get("details") or "")[:600],
                        emdb_title=e.get("title"), sample=e.get("sample")))
    out.sort(key=lambda c: (RULES["class_order"].index(c["cls"]), c["rank"]))
    json.dump(dict(rules=RULES, left_out=why, n=len(out), candidates=out), open(a.out, "w"), indent=0)
    from collections import Counter
    print(len(rows), "scanned;", len(out), "eligible;", Counter(c["cls"] for c in out), Counter(c["format"] for c in out))
    print("left out:", why)


# ------------------------------------------------------------------------------------------------- listing / choose
UNIT = {"": 1, "K": 1e3, "M": 1e6, "G": 1e9, "T": 1e12}


def ls(url, depth=0, out=None, maxfiles=60000):
    """Recursive listing (path, bytes) of an EBI mirror directory."""
    out = [] if out is None else out
    for k in range(4):
        try:
            html = urllib.request.urlopen(url, timeout=90).read().decode("utf-8", "replace")
            break
        except Exception:                                      # noqa: BLE001
            time.sleep(5 * (k + 1))
    else:
        out.append((url, -1))
        return out
    for m in re.finditer(r'<a href="([^"?/][^"]*)">[^<]*</a>\s*</td><td[^>]*>[^<]*</td><td[^>]*>\s*([\d.]+[KMGT]?|-)\s*'
                         r'</td>', html):
        name, size = m.group(1), m.group(2)
        if name.endswith("/"):
            if depth < 6 and len(out) < maxfiles:
                ls(url + name, depth + 1, out)
        else:
            s = -1 if size == "-" else float(re.match(r"[\d.]+", size).group()) * UNIT[size[-1] if size[-1] in UNIT
                                                                                       else ""]
            out.append((url + name, s))
    return out


def ls_flat(url):
    """One directory's entries: (name, bytes) (a folder: name ending '/', bytes -1)."""
    for k in range(4):
        try:
            html = urllib.request.urlopen(url, timeout=90).read().decode("utf-8", "replace")
            break
        except Exception:                                      # noqa: BLE001
            time.sleep(5 * (k + 1))
    else:
        return []
    out = []
    for m in re.finditer(r'<a href="([^"?/][^"]*)">[^<]*</a>\s*</td><td[^>]*>[^<]*</td><td[^>]*>\s*([\d.]+[KMGT]?|-)\s*'
                         r'</td>', html):
        name, size = m.group(1), m.group(2)
        s = -1 if size == "-" else float(re.match(r"[\d.]+", size).group()) * UNIT[size[-1] if size[-1] in UNIT else ""]
        out.append((name, s))
    return out


def listing(eid, directory: str = "") -> list:
    """The files of an entry that matter here: the movie set's folder (recursive), and beside it (its parent's files
    and any sibling folder named as a gain / reference), as (EMPIAR path, bytes)."""
    eid = str(int(eid))
    d = (directory or "data").strip("/")
    files = [(u[len(BASE):], s) for u, s in ls(BASE + eid + "/" + d + "/")]
    parent = os.path.dirname(d)
    for name, s in ls_flat(BASE + eid + "/" + (parent + "/" if parent else "")):
        if not name.endswith("/"):
            files.append((f"{eid}/{parent + '/' if parent else ''}{name}", s))
        elif re.search(r"gain|ref|norm", name, re.I) and name.rstrip("/") != os.path.basename(d):
            files += [(u[len(BASE):], s2) for u, s2 in ls(BASE + eid + "/" + (parent + "/" if parent else "") + name)]
    return files


def cmd_listing(a):
    files = listing(a.empiar, getattr(a, "directory", ""))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(files, open(a.out, "w"))
    print(a.empiar, len(files), "files", round(sum(max(s, 0) for _, s in files) / 1e9, 1), "GB", flush=True)


GAIN = re.compile(r"gain|\bnorm|\.gain$|countref|CountRef|SuperRef", re.I)


def movie_files(files, fmt):
    """The movies of the entry's movie set: files with the format's extension, grouped by folder; the folder with the
    most of them (its files in name order)."""
    ext = {"TIFF": (".tif", ".tiff"), "EER": (".eer",), "MRC": (".mrc", ".mrcs")}[fmt]
    by = {}
    for p, s in files:
        b = os.path.basename(p)
        if b.lower().endswith(ext) and not GAIN.search(b) and s > 20e6:
            by.setdefault(os.path.dirname(p), []).append((p, s))
    if not by:
        return []
    best = max(by.values(), key=len)
    return sorted(best)


def gain_files(files):
    return [(p, s) for p, s in files if GAIN.search(os.path.basename(p))
            and os.path.basename(p).lower().endswith((".mrc", ".tif", ".tiff", ".dm4", ".gain", ".eer.gain"))
            and s < 2e9]


def n_movies(cls: str, mean_bytes: float) -> int:
    n = 300 if cls in ("small", "membrane", "preferred_orientation") else 200
    if n * mean_bytes > 400e9:
        n = max(100, int(400e9 // mean_bytes))
    return n


def spaced(m: int, n: int) -> list:
    n = min(n, m)
    return sorted({int(round(i * (m - 1) / max(n - 1, 1))) for i in range(n)})


def cmd_choose(a):
    """The rule: per class (rarest first) in rank order, the first candidates that pass the file check within the
    format caps; listings fetched as needed (cached in LISTINGS_DIR)."""
    c = json.load(open(a.cands))
    cands = c["candidates"]
    caps = dict(RULES["format_cap"])
    taken, looked = [], []
    import concurrent.futures as cf                            # (the first listings of each class fetched at once)
    pre = [r for cls in RULES["class_order"] for r in [x for x in cands if x["cls"] == cls][:a.prefetch]
           if not os.path.exists(os.path.join(a.listings, f"{r['id']}.json"))]
    with cf.ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda r: cmd_listing(argparse.Namespace(empiar=r["id"], directory=r.get("directory") or "",
                                                             out=os.path.join(a.listings, f"{r['id']}.json"))), pre))
    for cls in RULES["class_order"]:
        q = RULES["quota"][cls]
        got = 0
        for r in [x for x in cands if x["cls"] == cls]:
            if got >= q:
                break
            fmt = r["format"]
            if caps.get(fmt, 0) <= 0:
                looked.append(dict(id=r["id"], cls=cls, skip=f"format cap ({fmt})"))
                continue
            lf = os.path.join(a.listings, f"{r['id']}.json")
            if not os.path.exists(lf):
                cmd_listing(argparse.Namespace(empiar=r["id"], directory=r.get("directory") or "", out=lf))
            files = [(p, s) for p, s in json.load(open(lf))]
            mv = movie_files(files, fmt)
            if len(mv) < 300:
                looked.append(dict(id=r["id"], cls=cls, skip=f"{len(mv)} movie files found in the listing"))
                continue
            mean = sum(s for _, s in mv) / len(mv)
            n = n_movies(cls, mean)
            idx = spaced(len(mv), n)
            gains = gain_files(files)
            taken.append(dict(r, movies_listed=len(mv), n_use=len(idx), mean_movie_gb=round(mean / 1e9, 3),
                              use_gb=round(sum(mv[i][1] for i in idx) / 1e9, 1),
                              movie_paths=[mv[i][0] for i in idx], gain_candidates=[p for p, _ in gains][:6]))
            looked.append(dict(id=r["id"], cls=cls, taken=True))
            caps[fmt] -= 1
            got += 1
        print(cls, got, "of", q)
    json.dump(dict(rules=RULES, looked=looked, sets=taken), open(a.out, "w"), indent=1)
    from collections import Counter
    print(len(taken), "sets", Counter(t["format"] for t in taken), round(sum(t["use_gb"] for t in taken)), "GB")


# --------------------------------------------------------------------------------------------- per entry: data, config
def entry(sets_path: str, eid) -> dict:
    s = json.load(open(sets_path))
    for e in s["sets"]:
        if int(e["id"]) == int(eid):
            return e
    raise SystemExit(f"EMPIAR-{eid} is not in {sets_path}")


def gain_choice(e: dict) -> str:
    """The deposited gain file (relative EMPIAR path) by FACTS['gain'], or '' when none is deposited."""
    g = e.get("gain_candidates") or []
    if not g:
        return ""
    mdir = os.path.dirname(e["movie_paths"][0])
    near = [p for p in g if os.path.dirname(p) == mdir]
    return sorted(near or g)[0]


def cmd_fetchlist(a):
    """'URL DEST' lines of the entry's chosen movies and gain (the shell downloads them: wget -c)."""
    e = entry(a.sets, a.empiar)
    d = os.path.join(a.data, str(e["id"]))
    for p in e["movie_paths"]:
        print(BASE + p, os.path.join(d, "movies", os.path.basename(p)))
    g = gain_choice(e)
    if g:
        print(BASE + g, os.path.join(d, "gain", os.path.basename(g)))


def _read_one(path: str):
    """(frames, '') when the movie decodes whole (Celeris' own reader, every frame), else (0, why not)."""
    try:
        from celeris import preprocess as pp
        a = pp.read_movie(path, 40, 1)
        return (int(a.shape[0]), "") if a is not None and a.size else (0, "no frames")
    except Exception as e:                                     # noqa: BLE001
        return 0, f"{type(e).__name__}: {e}"[:300]


def cmd_check(a):
    """RULES file_check at download: every chosen movie of the entry decodes whole; prints the unreadable ones and
    exits 1 if there are any (the entry is then replaced: `replace`)."""
    import concurrent.futures as cf
    e = entry(a.sets, a.empiar)
    d = os.path.join(a.data, str(e["id"]), "movies")
    paths = [os.path.join(d, os.path.basename(p)) for p in e["movie_paths"]]
    with cf.ProcessPoolExecutor(a.workers) as ex:
        got = list(ex.map(_read_one, paths))
    import numpy as np
    med = float(np.median([n for n, w in got if not w] or [0]))
    bad = [(os.path.basename(p), w or f"{n} frames, the others {med:g} (cut short)") for p, (n, w) in zip(paths, got)
           if w or n < 0.8 * med]
    out = dict(empiar=e["id"], movies=len(paths), frames_median=med, unreadable=bad)
    with open(os.path.join(a.data, str(e["id"]), "readable.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out)[:2000])
    if bad:
        raise SystemExit(1)


def cmd_replace(a):
    """RULES file_check: an entry whose chosen movies do not all read is replaced by the next candidate of its class
    (rank order after the last candidate the choice looked at in that class), within the format caps as they stand
    without it; writes the new sets file."""
    c = json.load(open(a.cands))
    s = json.load(open(a.sets))
    gone = int(a.empiar)
    old = next(e for e in s["sets"] if int(e["id"]) == gone)
    cls = old["cls"]
    caps = dict(RULES["format_cap"])
    kept = [e for e in s["sets"] if int(e["id"]) != gone]
    for e in kept:
        caps[e["format"]] -= 1
    seen = {int(x["id"]) for x in s["looked"]}
    for r in [x for x in c["candidates"] if x["cls"] == cls and int(x["id"]) not in seen]:
        fmt = r["format"]
        if caps.get(fmt, 0) <= 0:
            s["looked"].append(dict(id=r["id"], cls=cls, skip=f"format cap ({fmt})", replacing=gone))
            continue
        lf = os.path.join(a.listings, f"{r['id']}.json")
        if not os.path.exists(lf):
            cmd_listing(argparse.Namespace(empiar=r["id"], directory=r.get("directory") or "", out=lf))
        files = [(p, sz) for p, sz in json.load(open(lf))]
        mv = movie_files(files, fmt)
        if len(mv) < 300:
            s["looked"].append(dict(id=r["id"], cls=cls, skip=f"{len(mv)} movie files found in the listing",
                                    replacing=gone))
            continue
        mean = sum(sz for _, sz in mv) / len(mv)
        idx = spaced(len(mv), n_movies(cls, mean))
        new = dict(r, movies_listed=len(mv), n_use=len(idx), mean_movie_gb=round(mean / 1e9, 3),
                   use_gb=round(sum(mv[i][1] for i in idx) / 1e9, 1), movie_paths=[mv[i][0] for i in idx],
                   gain_candidates=[p for p, _ in gain_files(files)][:6], replaces=gone)
        s["looked"].append(dict(id=r["id"], cls=cls, taken=True, replacing=gone))
        s["sets"] = [new if int(e["id"]) == gone else e for e in s["sets"]]
        s.setdefault("replaced", []).append(dict(id=gone, by=r["id"], why=a.why))
        with open(a.out, "w") as f:
            json.dump(s, f, indent=1)
        print(f"EMPIAR-{gone} replaced by EMPIAR-{r['id']} ({fmt}, {len(idx)} movies, {new['use_gb']} GB)")
        return
    raise SystemExit(f"no candidate left in class {cls}")


def movie_header(path: str) -> dict:
    """frames, height, width (and the MRC mode) of a movie: TIFF / EER pages, or the MRC header."""
    import numpy as np
    low = path.lower()
    if low.endswith((".tif", ".tiff", ".eer")):
        import tifffile
        with tifffile.TiffFile(path) as t:
            p0 = t.pages[0]
            return dict(frames=len(t.pages), height=int(p0.shape[0]), width=int(p0.shape[1]), dtype=str(p0.dtype))
    h = np.fromfile(path, dtype=np.int32, count=4)
    return dict(frames=int(h[2]), height=int(h[1]), width=int(h[0]), mode=int(h[3]))


def emdb_facts(emdb: str) -> dict:
    """map_pixel (A), detector_mode and phase_plate of an EMDB entry, from its API record (None where it says
    nothing or cannot be read)."""
    n = emdb.split("-")[1]
    try:
        with urllib.request.urlopen(f"https://www.ebi.ac.uk/emdb/api/entry/EMD-{n}", timeout=60) as f:
            return facts_of_emdb(json.load(f))
    except Exception:                                          # noqa: BLE001
        return dict(map_pixel=None, detector_mode=None, phase_plate=None)


def facts_of_emdb(d: dict) -> dict:
    """emdb_facts of an EMDB API record (the first microscopy and image recording)."""
    try:
        mp = float(d["map"]["pixel_spacing"]["x"]["valueOf_"])
    except (KeyError, TypeError, ValueError):
        mp = None
    mode = plate = None
    try:
        mic = d["structure_determination_list"]["structure_determination"][0]["microscopy_list"]["microscopy"][0]
        rec = ((mic.get("image_recording_list") or {}).get("image_recording") or [{}])[0]
        mode = rec.get("detector_mode") or None
        plate = (mic.get("specialist_optics") or {}).get("phase_plate") or None
    except (KeyError, IndexError, TypeError, AttributeError):
        pass
    return dict(map_pixel=mp, detector_mode=mode, phase_plate=plate)


def movie_pixel(apix: float, width: int, fmt: str, facts: dict) -> tuple[float, int, list[str]]:
    """The movies' pixel (A) and binning by FACTS["acquisition"] from the EMPIAR pixel, the frame width and the EMDB
    facts (emdb_facts), with the notes the config records. A map pixel 2 x the EMPIAR one with counting-size movies is
    a binned map, whatever the recording mode: the EMPIAR pixel is kept and the note says so (two small-protein panel
    entries: 0.4 A movies with a 0.8 A map, hand-processed at 0.4 A to 2.9 A against the model; 0.5265 A movies,
    recorded in super-resolution and binned once, with 1.053 A micrographs and map - panel amendment A11)."""
    mp = facts.get("map_pixel")
    mode = str(facts.get("detector_mode") or "")
    notes, bn = [], 1
    if fmt == "EER":
        return apix, bn, notes
    if width > 7000:
        bn = 2
        if not (mp and apix < 0.75 * mp):
            apix = apix / 2
        notes.append(f"super-resolution ({width} px): bin 2, movie pixel {apix:g} A (EMDB map pixel {mp})")
    elif mp and abs(mp / (2 * apix) - 1) < 0.03:
        notes.append(f"EMDB map pixel {mp} is 2 x the EMPIAR pixel ({width} px movies"
                     + (f", {mode.lower()} recording" if mode else "") + f"): the EMPIAR pixel {apix:g} A kept "
                     "(the map taken as binned)")
    return apix, bn, notes


def cmd_config(a):
    """e2e_bench's config of the entry by FACTS (the movies must be there; the model is fetched into models/)."""
    e = entry(a.sets, a.empiar)
    d = os.path.abspath(os.path.join(a.data, str(e["id"])))
    movies = sorted(glob.glob(os.path.join(d, "movies", "*")))
    want = {os.path.basename(p) for p in e["movie_paths"]}
    have = {os.path.basename(p) for p in movies}
    if want - have:
        raise SystemExit(f"EMPIAR-{e['id']}: {len(want - have)} of {len(want)} movies missing")
    hd = movie_header(movies[0])
    notes = []
    fmt = e["format"]
    ef = emdb_facts(e["emdb"])
    mp = ef["map_pixel"]
    apix, bn, pn = movie_pixel(float(e["apix"]), int(hd["width"]), fmt, ef)
    notes += pn
    acq_more = {}
    if ef.get("phase_plate"):
        acq_more["phase_shift"] = "fit"
        notes.append(f"phase plate stated in EMDB ({ef['phase_plate']}): phase_shift fit")
    g = gain_choice(e)
    if g:
        gain = os.path.join(d, "gain", os.path.basename(g))
    elif fmt == "MRC" and hd.get("mode") == 2:
        gain = ""
        notes.append("float MRC movies, no gain deposited: taken as gain-corrected")
    else:
        gain = "estimate"
        notes.append("no gain deposited: estimated from the movies")
    dose = e.get("dose")
    if not dose:
        dose = 50.0
        notes.append("no dose in EMDB: 50 e/A^2")
    ext = os.path.splitext(movies[0])[1]
    cfg = dict(name=f"EMPIAR-{e['id']}", movies=os.path.join(d, "movies", "*" + ext), gain=gain,
               acquisition=dict(apix=round(apix, 5), kv=float(e.get("kv") or 300.0), cs_mm=float(e.get("cs_mm") or 2.7),
                                dose_total=float(dose), amp_contrast=0.1, bin=bn, **acq_more),
               frames=hd["frames"], sym=str(e.get("sym") or "C1").upper(), model=e["pdb"][0],
               map=e["emdb"].split("-")[1], model_dir=os.path.join(d, "models"), res_dep_a=e["res_a"],
               cls=e["cls"], format=fmt, notes=notes, header=hd, emdb_map_pixel=mp)
    os.makedirs(cfg["model_dir"], exist_ok=True)
    import e2e_bench as eb
    b = eb.Bench.__new__(eb.Bench)                             # (only read_model / diameter_from_model: no project)
    import celeris as cel
    b.cel, b.cfg, b.root = cel, cfg, d
    cfg["diameter_a"] = b.diameter_from_model()
    with open(a.out, "w") as f:
        json.dump(cfg, f, indent=1)
    print(json.dumps({k: cfg[k] for k in ("name", "acquisition", "gain", "sym", "diameter_a", "frames", "notes")}))


def cmd_run(a):
    """The Live session of one arm, by PROTOCOL (e2e_bench live)."""
    root = os.path.abspath(a.root)
    os.makedirs(root, exist_ok=True)
    cmd = [sys.executable, os.path.join(HERE, "e2e_bench.py"), "live", a.config, "--root", root,
           "--out", os.path.join(root, "e2e_live.json"), "--per-hour", "400", "--copy", "rename", "--first", "2",
           "--stall-min", "45", "--max-h", "12", "--select-rule", a.arm, "--review", "unattended",
           "--on-hold", "continue", "--hold-wait-s", "60", "--no-score"]
    if a.gpus:
        cmd += ["--gpus", a.gpus]
    if a.resume:
        cmd += ["--resume"]
    print(" ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    if r.returncode:
        raise SystemExit(f"e2e_bench live ended with exit code {r.returncode}")


# ------------------------------------------------------------------------------------------------- scoring, verdicts
# The cap: below ~10 A the map-model FSC of a map with the particle's envelope alone crosses 0.5 at 11-14 A (a Live
# session's wrong maps: 13.4-14.0 A against the model, mean map-model FSC 8-3.5 A < 0.05), so the earlier 12 A let
# two wrong low-resolution maps of the 2026-12 panel count as correct (9.18 A at 7.55 A reported, 11.73 at 9.43).
CORRECT_CAP_A = 8.0


def _correct(row: dict) -> bool | None:
    mm, res = row.get("mm_fsc05_a"), row.get("resolution_a")
    if mm is None or res is None:
        return None
    return bool(mm <= 2.0 * float(res) and mm <= CORRECT_CAP_A)


def verdict(live: dict, scores: dict, res_dep: float) -> dict:
    """The protocol's verdicts of one session from its record (live.json) and the scores of its maps."""
    jobs = {int(j["id"]): j for j in live.get("jobs") or []}
    rows = {int(r["job"]): r for r in (scores or {}).get("rows") or [] if r.get("job") is not None}
    for jid, r in rows.items():
        r["correct"] = _correct(r)
    st = live.get("stages_end") or {}
    fj = (st.get("refine") or {}).get("job")
    fj = int(fj) if fj else None
    if fj is None or fj not in rows or rows[fj].get("mm_fsc05_a") is None:   # (the stage's job left: the newest map)
        cand = [j for j in sorted(jobs) if jobs[j]["type"] in ("Refine3D", "HeteroRefine") and j in rows
                and rows[j].get("mm_fsc05_a") is not None]
        fj = cand[-1] if cand else None
    final = rows.get(fj) if fj else None
    correct = bool(final and final.get("correct"))
    mm = final.get("mm_fsc05_a") if final else None
    success = bool(correct and mm is not None and mm <= res_dep + 2.0)
    within1 = bool(correct and mm is not None and mm <= res_dep + 1.0)
    ivs = [i for i in live.get("interventions") or [] if i.get("kind") not in ("input",)]
    n_iv = sum(1 for i in ivs if i.get("kind") in ("review_continue", "review_hold", "restart", "setting", "resubmit"))
    flagged = {int(j): jobs[j]["review"] for j in jobs if jobs[j].get("review")}
    holds = live.get("review_holds") or []
    # A5: the final map's job still needs review at the end (its flag never answered): the user must answer it before
    # using the map - one intervention, as a "continue" would have been
    open_final = bool(fj and fj in flagged and not jobs[fj].get("review_accepted")
                      and not any(str(h.get("job")) == str(fj) and h.get("answered_s") is not None for h in holds))
    n_iv += int(open_final)
    retry = live.get("review_auto_retry")
    raised = bool(flagged or holds or retry)
    fa, judged = [], []
    for jid, codes in flagged.items():
        j = jobs[jid]
        if j["type"] in ("Refine3D", "HeteroRefine", "InitialModel"):
            ok = (rows.get(jid) or {}).get("correct")
        else:                                                  # a selection / Class2D: the first map made from it
            ok = None
            for k in sorted(jobs):
                if k > jid and jobs[k]["type"] in ("InitialModel", "Refine3D") and k in rows:
                    ok = rows[k].get("correct")
                    break
        judged.append(dict(job=jid, type=j["type"], codes=[c["code"] for c in codes], map_correct=ok))
        if ok:
            fa.append(jid)
    shown = [i["what"][:200] for i in live.get("interventions") or [] if i.get("kind") in ("stall", "failure")]
    visible = final is None and bool(shown)                    # (A4: no map, and the Live page showed a stall / error)
    return dict(final_job=fj, final=final, correct=correct, success=success, within_1a=within1, mm_fsc05_a=mm,
                res_dep_a=res_dep, interventions=n_iv, unattended_success=success and n_iv == 0,
                warning_raised=raised, caught=(not correct) and (raised or visible),
                missed=(not correct) and not (raised or visible), visible_failure=visible, shown=shown[:6],
                final_needs_review=open_final,
                false_alarms=len(fa), flagged=judged, holds=holds, auto_retry=retry,
                end=live.get("end"), elapsed_s=live.get("elapsed_s"))


def cmd_score(a):
    """Map-model scores of a finished session's maps (every Refine3D / InitialModel job with half maps) and the
    verdicts -> ROOT/e2_result.json."""
    import panel_run as pr
    root = os.path.abspath(a.root)
    live = json.load(open(os.path.join(root, "e2e_live.json")))
    cfg = dict(live["config"])
    jobs = [int(j["id"]) for j in live.get("jobs") or []
            if j["type"] in ("Refine3D", "HeteroRefine", "InitialModel") and j.get("resolution_a")]
    sc = dict(rows=[])
    if jobs:
        b = pr.PanelBench(cfg, root, os.path.join(root, "e2_score_bench.json"))
        sc = b.score_jobs(jobs)
        sc["notes"] = b.res.get("notes")
    for r in sc["rows"]:
        j = next((x for x in live["jobs"] if int(x["id"]) == int(r["job"])), {})
        r.setdefault("resolution_a", j.get("resolution_a"))
        r["type"] = j.get("type")
    v = verdict(live, sc, float(cfg["res_dep_a"]))
    timing = dict(session_s=live.get("elapsed_s"), collection_over_s=live.get("collection_over_s"),
                  replay_s=(live.get("replay") or {}).get("seconds"))
    try:                                                       # the final map's last write, from the first movie
        import celeris as cel
        if v.get("final_job"):
            jd = os.path.dirname(cel.open(root).store.job(int(v["final_job"])).log_path)
            hm = [p for p in glob.glob(os.path.join(jd, "**", "*.mrc"), recursive=True) if "half" in os.path.basename(p)]
            if hm:
                timing["final_map_s"] = round(max(os.path.getmtime(p) for p in hm) - float(live["replay"]["started"]))
    except Exception as e:                                     # noqa: BLE001
        timing["error"] = f"{type(e).__name__}: {e}"[:200]
    out = dict(entry=cfg["name"], arm=a.arm, verdict=v, timing=timing, scores=sc)
    with open(os.path.join(root, "e2_result.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(json.dumps({k: v[k] for k in ("final_job", "mm_fsc05_a", "correct", "success", "interventions",
                                        "warning_raised", "false_alarms")}, default=str))


CLASS_RANK = {"success": 2, "correct": 1, "not correct": 0}


def outcome(v: dict) -> str:
    return "success" if v.get("success") else "correct" if v.get("correct") else "not correct"


def compare(auto: dict, res: dict) -> int:
    """PROTOCOL s2_rule: +1 auto better, -1 worse, 0 the same (verdicts of the two arms of one entry)."""
    ca, cr = CLASS_RANK[outcome(auto)], CLASS_RANK[outcome(res)]
    if ca != cr:
        return 1 if ca > cr else -1
    ma, mr = auto.get("mm_fsc05_a"), res.get("mm_fsc05_a")
    if ma is not None and mr is not None:
        tol = max(0.2, 0.05 * min(ma, mr))
        if abs(ma - mr) > tol:
            return 1 if ma < mr else -1
    ia, ir = auto.get("interventions") or 0, res.get("interventions") or 0
    return 0 if ia == ir else (1 if ia < ir else -1)


def cmd_record(a):
    """The result record (no paths) from each session's e2_result.json (RESULTS_DIR/<EMPIAR>/<arm>/) and the LSF logs'
    times; the S2 decision by PROTOCOL."""
    pre = json.load(open(a.prereg))
    rows, cmp_ = [], []
    for s in pre["sets"]:
        eid = str(s["id"])
        arms = {}
        for arm in ("resolution", "auto"):
            f = os.path.join(a.results, eid, arm, "e2_result.json")
            if not os.path.exists(f):
                continue
            r = json.load(open(f))
            lf = os.path.join(os.path.dirname(f), "e2e_live.json")
            if os.path.exists(lf):                         # (the verdict rules as they stand: amendments included)
                r["verdict"] = verdict(json.load(open(lf)), r.get("scores") or {}, float(s["res_a"]))
            v = dict(r["verdict"])
            v.pop("final", None)
            fin = r["verdict"].get("final") or {}
            v["final_map"] = {k: fin.get(k) for k in ("job", "type", "resolution_a", "mm_fsc05_a", "cc_mask", "docking",
                                                      "hand_mirrored", "correct")}
            v["lsf"] = (r.get("lsf") or {})
            v["timing"] = r.get("timing")
            arms[arm] = v
        row = dict(id=s["id"], cls=s["cls"], format=s["format"], res_dep_a=s["res_a"], sym=s["sym"], arms=arms)
        if len(arms) == 2:
            row["auto_vs_resolution"] = compare(arms["auto"], arms["resolution"])
            cmp_.append(row["auto_vs_resolution"])
        rows.append(row)
    summ = {}
    for arm in ("resolution", "auto"):
        vs = [r["arms"][arm] for r in rows if arm in r["arms"]]
        summ[arm] = dict(sessions=len(vs), success=sum(v["success"] for v in vs), correct=sum(v["correct"] for v in vs),
                         within_1a=sum(v["within_1a"] for v in vs),
                         unattended_success=sum(v["unattended_success"] for v in vs),
                         caught=sum(v["caught"] for v in vs), missed=sum(v["missed"] for v in vs),
                         false_alarms=sum(v["false_alarms"] for v in vs),
                         sessions_with_warning=sum(v["warning_raised"] for v in vs),
                         interventions=sum(v["interventions"] for v in vs),
                         sessions_with_intervention=sum(1 for v in vs if v["interventions"]))
    worse, better = sum(1 for c in cmp_ if c < 0), sum(1 for c in cmp_ if c > 0)
    s2 = dict(compared=len(cmp_), auto_better=better, auto_worse=worse, same=len(cmp_) - better - worse,
              propose_auto=bool(cmp_) and worse == 0 and better > 0 and len(cmp_) == len(pre["sets"]))
    rec = dict(record="E2 prospective unattended Live panel: results", prereg=os.path.basename(a.prereg),
               celeris=pre["celeris"], protocol=pre["protocol"], verdict_rule_now=PROTOCOL["correct"],
               summary=summ, s2=s2, entries=rows,
               amendments=a.amendments or [])
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=1, default=str)
    from public_record import leftovers
    print(json.dumps(dict(summary=summ, s2=s2), indent=1), "leftovers:", leftovers(rec)[:5])


def cmd_prereg(a):
    """The pre-registration record (no paths): rules, facts, protocol, the excluded IDs, the candidate counts, what the
    choice looked at, and the chosen sets (the movies by a hash of their names, in order)."""
    ex = json.load(open(a.excluded))
    c = json.load(open(a.cands))
    s = json.load(open(a.sets))
    keep = ("id", "cls", "format", "release", "emdb", "pdb", "res_a", "sym", "model_kda", "pdb_keywords", "detector",
            "dose", "kv", "cs_mm", "apix", "width", "frames", "movies", "movies_listed", "n_use", "mean_movie_gb",
            "use_gb", "title", "emdb_title")
    sets = []
    for e in s["sets"]:
        r = {k: (re.sub(r"\s*/\s*", " / ", v) if isinstance(v, str) else v) for k, v in ((k, e.get(k)) for k in keep)}
        names = [os.path.basename(p) for p in e["movie_paths"]]
        r["movie_names_sha256"] = hashlib.sha256("\n".join(names).encode()).hexdigest()
        r["gain_deposited"] = bool(e.get("gain_candidates"))
        r["rank"] = e["rank"][:16]
        sets.append(r)
    from collections import Counter
    rec = dict(
        record="E2 prospective unattended Live panel: pre-registration",
        frozen="2026-11-30, before any movie of these entries was downloaded or processed",
        celeris="tag bench-2026-11-30 (includes the Live review gate: needs-review "
                "state, Live review step and its unattended switch); the celeris package of every run is this tag's",
        harness=("e2e_bench.py live (with --review unattended and --on-hold continue) and e2_panel.py, both in the "
                 "repository's scripts folder at the commit that adds this record; later harness changes are listed "
                 "as amendments"),
        thresholds=("frozen at the tag: Live select rule 'resolution' max_res_a 10 A, min_share 0.5 % "
                    "(livesession.OPTIONS); autoselect.py's rule; every review.CHECKS check and the half-set check at "
                    "their thresholds in the tag; every other Live option at its default (OPTIONS)"),
        rules=RULES, facts=FACTS, protocol=PROTOCOL,
        excluded=dict(e1_127=sorted(ex["e127"]), e1_sets=sorted(ex["e1"]),
                      named_in_repository_or_memory=sorted(ex["named"]), all=sorted(ex["all"]), n=len(ex["all"])),
        candidates=dict(scanned=1706, eligible=c["n"], left_out=c["left_out"],
                        by_class=dict(Counter(x["cls"] for x in c["candidates"])),
                        by_format=dict(Counter(x["format"] for x in c["candidates"]))),
        looked=s["looked"], sets=sets,
        totals=dict(entries=len(sets), by_class=dict(Counter(x["cls"] for x in sets)),
                    by_format=dict(Counter(x["format"] for x in sets)),
                    movies=sum(x["n_use"] for x in sets), download_gb=round(sum(x["use_gb"] for x in sets))))
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=1)
    from public_record import leftovers
    lo = leftovers(rec)
    print(len(sets), "sets;", "leftovers:", lo[:5])


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("candidates")
    p.add_argument("scan")
    p.add_argument("emdb")
    p.add_argument("excluded")
    p.add_argument("--rcsb", default="", help="RCSB facts of each candidate's first fitted model")
    p.add_argument("--out", required=True)
    p = sub.add_parser("listing")
    p.add_argument("empiar")
    p.add_argument("--directory", default="")
    p.add_argument("--out", required=True)
    p = sub.add_parser("choose")
    p.add_argument("cands")
    p.add_argument("listings")
    p.add_argument("--prefetch", type=int, default=10)
    p.add_argument("--out", required=True)
    p = sub.add_parser("fetchlist")
    p.add_argument("sets")
    p.add_argument("empiar")
    p.add_argument("--data", required=True)
    p = sub.add_parser("check")
    p.add_argument("sets")
    p.add_argument("empiar")
    p.add_argument("--data", required=True)
    p.add_argument("--workers", type=int, default=8)
    p = sub.add_parser("replace")
    p.add_argument("cands")
    p.add_argument("sets")
    p.add_argument("empiar")
    p.add_argument("listings")
    p.add_argument("--why", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("config")
    p.add_argument("sets")
    p.add_argument("empiar")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("run")
    p.add_argument("config")
    p.add_argument("--arm", required=True, choices=("resolution", "auto"))
    p.add_argument("--root", required=True)
    p.add_argument("--gpus", default="")
    p.add_argument("--resume", action="store_true")
    p = sub.add_parser("score")
    p.add_argument("root")
    p.add_argument("--arm", default="")
    p = sub.add_parser("prereg")
    p.add_argument("excluded")
    p.add_argument("cands")
    p.add_argument("sets")
    p.add_argument("--out", required=True)
    p = sub.add_parser("record")
    p.add_argument("prereg")
    p.add_argument("results")
    p.add_argument("--amendments", nargs="*", default=[])
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dict(record=cmd_record, prereg=cmd_prereg, candidates=cmd_candidates, listing=cmd_listing, choose=cmd_choose, fetchlist=cmd_fetchlist, check=cmd_check, replace=cmd_replace, config=cmd_config,
         run=cmd_run, score=cmd_score)[a.cmd](a)


if __name__ == "__main__":
    main()
