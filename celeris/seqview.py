# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The sequence of a model, chain by chain, against the sample's sequences (the model page's sequence viewer): what a
viewer needs to draw each chain's residues with their numbers, gaps and labels, go to a residue on a click, and show
where the model departs from the expected sequence.

    view(model, x, metrics, refs)          per chain: residues (index r, number, name, one-letter, secondary structure,
                                           Q / CC / B, problems, the reference position and match), breaks, the best
                                           reference, identity / coverage, mismatches, insertions, unmodelled stretches
    live(eng, project, fasta="")           the same for a model being edited (worker op "sequence"): Q and problems
                                           from the problems list (modeltools.Checks, checked again near every edit), CC
                                           per residue from the incremental model map (modelstats.ModelCC), recomputed
                                           only for residues near atoms that moved since the last call
    from_job(project, job, fasta="")       the same from a finished job's files (report.json's per-residue table), no
                                           worker needed (GET /api/project/modelzone/sequence)
    references(project, fasta="")          the sequences to align against: the sample's components (Project > Sample:
                                           a FASTA given to `exemplar --sequence` lands there) and a FASTA text

Alignment: seqfind.align (BLOSUM62, gap open 11 / extend 1, free end gaps) of each chain's polymer residues against each
reference; the chosen reference is the one with most identical residues, and a chain matches when those are at least
max(8, half the chain) (sample.sequence_check's rule). Nucleic-acid chains are aligned with the same matrix on their
one-letter codes (identity is meaningful, the scores less so). Breaks: consecutive residues whose C-alphas (P for
nucleotides) are further apart than modelrestr._segments' limits (4.6 / 8 A), or whose numbers jump. Secondary
structure: modelrestr.secondary (modelgeom.js's assignment from C-alpha distances, P-SEA, Labesse et al. 1997): H helix, E strand, -.
"""
from __future__ import annotations

import contextlib
import os
import threading
import time

import numpy as np
from . import pathmap

CA_BREAK_A, P_BREAK_A = 4.6, 8.0
SS_CODE = {0: "-", 1: "H", 2: "E"}


def one_letter(name: str) -> str | None:
    from .sample import NUCLEOTIDE_1, RESIDUE_1
    n = str(name).strip().upper()
    return RESIDUE_1.get(n) or NUCLEOTIDE_1.get(n)


def references(project=None, fasta: str = "") -> list[dict]:
    """[{name, sequence, kind, source}] from the sample's components with a sequence and from a FASTA text."""
    from . import sample as sm
    out = []
    if project is not None:
        try:
            for c in sm.read(project).get("components") or []:
                if c.get("sequence"):
                    out.append(dict(name=c.get("name") or "component", sequence=c["sequence"], kind=c.get("kind") or "",
                                    source="sample"))
        except Exception:                      # noqa: BLE001 - a project without a sample record
            pass
    if fasta:                                  # (a text only: a request never names a file on the server)
        for k, e in enumerate(sm.parse_fasta(fasta)):
            out.append(dict(name=e["name"] or f"FASTA {k + 1}", sequence=e["sequence"], kind=e["kind"], source="fasta"))
    return out


END_RUN = 3                     # end_type: the end residue and this many inward on consecutive reference positions, identical


def end_type(eng, project=None, r: int = 0, side: int = 1, fasta: str = "") -> tuple:
    """The type the sequence has next to the chain end r (side +1: after it, -1: before it): (three-letter, why) when the
    chain matches a reference as the viewer aligns it (align_chain) and the end and END_RUN residues inward sit on
    consecutive reference positions with its types (one register); else (None, why)."""
    from .modelbuild import AMINO
    from .modelgeom import ONE
    m = eng.edited_model()
    a0 = int(eng.res_start[int(r)])
    ch, num = str(m.chain[a0]), str(m.resseq[a0]).strip()
    refs = references(project, fasta)
    if not refs:
        return None, "no sequence (the Sequence box or the sample's)"
    c = next((c for c in chains(m, eng.x) if c["chain"] == ch and num in c["num"]), None)
    if c is None:
        return None, f"{ch} {num} is not in a polymer chain"
    k = c["num"].index(num)
    al = align_chain(c, refs)
    if al.get("reference") is None:
        return None, f"chain {ch} {al.get('note') or 'matches none of the sequences'}"
    pos, ref, name = al["ref_pos"], al["reference_sequence"], al["reference"]
    p = pos[k]
    run = [k - side * t for t in range(END_RUN + 1) if 0 <= k - side * t < len(pos)]
    if p is None or any(pos[i] != p - (k - i) or c["one"][i] != ref[pos[i] - 1] for i in run):
        return None, f"chain {ch} at {num} does not match {name} in one register"
    q = p + side
    if not 1 <= q <= len(ref):
        return None, f"{name} ends at {ch} {num} (its {'last' if side > 0 else 'first'} residue)"
    if q in pos:
        return None, f"position {q} of {name} is modelled already"
    three = {ONE[a]: a for a in AMINO if a in ONE}.get(ref[q - 1])
    if three is None:
        return None, f"{ref[q - 1]} at position {q} of {name} is not an amino acid"
    return three, f"{name} position {q}"


def chains(model, x=None) -> list[dict]:
    """The model's polymer chains in file order: {chain, residues [r ...], one (letters), num [str], name [str], breaks
    [k: a break between residue k - 1 and k of the chain], missing [k: residues the numbering skips there]}."""
    from . import modelgeom as mg
    rr = mg.residues(model)
    x = np.asarray(model.xyz if x is None else x, np.float64)
    nm = model.name.astype(str)
    ar = rr["atom_res"]
    bb = np.full(len(rr["start"]), -1, np.int64)               # each residue's CA (protein) / P (nucleic)
    pick = ((nm == "CA") & (rr["kind"][ar] == "protein")) | ((nm == "P") & (rr["kind"][ar] == "nucleic"))
    for a in np.flatnonzero(pick)[::-1]:
        bb[ar[a]] = a
    nums = mg.resnum_int(rr["num"])
    out, cur = [], None
    for r in range(len(rr["start"])):
        c = one_letter(rr["name"][r])
        if c is None or rr["kind"][r] == "other":
            continue
        ch = str(rr["chain"][r])
        if cur is None or cur["chain"] != ch:
            cur = dict(chain=ch, residues=[], one=[], num=[], name=[], kind=str(rr["kind"][r]), breaks=[], missing={})
            out.append(cur)
        k = len(cur["residues"])
        if k:
            p = cur["residues"][-1]
            jump = int(nums[r] - nums[p]) - 1
            far = False
            if bb[r] >= 0 and bb[p] >= 0:
                lim = P_BREAK_A if rr["kind"][r] == "nucleic" else CA_BREAK_A
                far = float(np.linalg.norm(x[bb[r]] - x[bb[p]])) > lim
            if far or jump > 0:
                cur["breaks"].append(k)
                if jump > 0:
                    cur["missing"][k] = jump
        cur["residues"].append(r)
        cur["one"].append(c)
        cur["num"].append(str(rr["num"][r]))
        cur["name"].append(str(rr["name"][r]))
    for c in out:
        c["one"] = "".join(c["one"])
    return [c for c in out if len(c["residues"])]


def _ranges(pos: list) -> list[list[int]]:
    out = []
    for p in pos:
        if out and p == out[-1][1] + 1:
            out[-1][1] = p
        else:
            out.append([p, p])
    return out


def align_chain(c: dict, refs: list[dict], cache: dict | None = None) -> dict:
    """A chain against the references: the best one, identity / coverage, per chain position the reference position
    (1-based, None: an insertion), mismatches, insertions, unmodelled stretches of the reference."""
    from . import seqfind
    seq = c["one"]
    best = None
    for k, ref in enumerate(refs):
        key = (seq, ref["sequence"])
        a = cache.get(key) if cache is not None else None
        if a is None:
            a = seqfind.align(seq, ref["sequence"])
            if cache is not None:
                cache[key] = a
        if best is None or a["identical"] > best[1]["identical"]:
            best = (k, a)
    n = len(seq)
    none = dict(reference=None, identity=None, coverage=None, model_coverage=None, ref_pos=[None] * n, mismatches=[],
                insertions=[], unmodelled=[], reference_length=None, reference_sequence=None)
    if n < 4:
        return dict(none, note="too short to align" if refs else "no sequence to compare with")
    if best is None or best[1]["identical"] < max(min(8, n), 0.5 * n):     # (a chain under 8 residues: every one identical)
        return dict(none, note="matches none of the sequences" if refs else "no sequence to compare with")
    k, a = best
    ref = refs[k]["sequence"]
    pos = [None] * n
    for qi, ti in zip(a["qi"].tolist(), a["ti"].tolist()):
        pos[qi] = ti + 1
    mism = [dict(k=i, r=c["residues"][i], num=c["num"][i], model=seq[i], ref=ref[pos[i] - 1], ref_pos=pos[i])
            for i in range(n) if pos[i] is not None and seq[i] != ref[pos[i] - 1]]
    ins = [dict(start=c["num"][s], end=c["num"][e], k=[s, e], length=e - s + 1)
           for s, e in _ranges([i for i in range(n) if pos[i] is None])]
    seen = sorted(p for p in pos if p is not None)
    have = set(seen)
    gaps = []
    for s, e in _ranges([p for p in range(1, len(ref) + 1) if p not in have]):
        before = max((i for i in range(n) if pos[i] is not None and pos[i] < s), default=None, key=lambda i: pos[i])
        after = min((i for i in range(n) if pos[i] is not None and pos[i] > e), default=None, key=lambda i: pos[i])
        gaps.append(dict(start=s, end=e, length=e - s + 1, sequence=ref[s - 1:e],
                         where="N-terminus" if before is None else "C-terminus" if after is None else "internal",
                         after_num=None if before is None else c["num"][before], before_num=None if after is None else c["num"][after]))
    return dict(reference=refs[k]["name"], source=refs[k]["source"], reference_length=len(ref), reference_sequence=ref,
                identity=a["identity"], coverage=round(len(have) / len(ref), 4) if ref else None,
                model_coverage=a["coverage"], ref_pos=pos, mismatches=mism, insertions=ins, unmodelled=gaps)


def view(model, x=None, metrics: dict | None = None, refs: list | None = None, ss=None, cache: dict | None = None) -> dict:
    """Per chain: its residues {r, num, name, one, ss, q, cc, b, rotamer (Top8000 percentile, 0 - 1), problems, ref_pos,
    match ('=' same, 'x' mismatch, '+' not in the reference, '' no reference)}, breaks and numbering gaps, and its alignment
    (align_chain). metrics: {r: {q, cc, b, rotamer, problems}}; ss: per residue 0 / 1 / 2 (default: modelrestr.secondary at x)."""
    from . import modelrestr
    t0 = time.perf_counter()
    x = np.asarray(model.xyz if x is None else x, np.float64)
    metrics = metrics or {}
    refs = refs or []
    if ss is None:
        ss = modelrestr.secondary(x, model)
    out = []
    for c in chains(model, x):
        al = align_chain(c, refs, cache)
        pos = al.pop("ref_pos")
        ref_seq = al.get("reference_sequence")       # (the one aligned to: names need not be unique)
        rows = []
        for i, r in enumerate(c["residues"]):
            m = metrics.get(r, {})
            p = pos[i]
            match = "" if ref_seq is None else "+" if p is None else "=" if ref_seq[p - 1] == c["one"][i] else "x"
            rows.append(dict(r=int(r), num=c["num"][i], name=c["name"][i], one=c["one"][i], ss=SS_CODE.get(int(ss[r]), "-"),
                             q=m.get("q"), cc=m.get("cc"), b=m.get("b"), rotamer=m.get("rotamer"), problems=m.get("problems") or [],
                             ref_pos=p, match=match, gap_before=c["missing"].get(i, 0), break_before=i in c["breaks"]))
        out.append(dict(chain=c["chain"], kind=c["kind"], length=len(rows), sequence=c["one"], residues=rows,
                        breaks=len(c["breaks"]), **al))
    return dict(chains=out, references=[dict(name=r["name"], source=r["source"], length=len(r["sequence"])) for r in refs],
                seconds=round(time.perf_counter() - t0, 3))


# ------------------------------------------------------------------------------------------------- a model being edited
_CC_LOCK = threading.RLock()        # one making of the per-residue CC at a time (the worker's warm-up, a request)
CC_FILE = "residue_cc.npy"          # the per-residue CC of the model as the edit folder's now_numbers keep it


def residue_cc(eng) -> dict:
    """The engine's per-residue CC cache {topo, n, x, b, cc {r: value}, ss, align}: CC per residue from the incremental
    model map, kept between calls and measured again only for the residues near atoms that moved (modelstats.affected),
    all again after a topology change. The model's first values come from the edit folder (CC_FILE, keyed by the
    model's numbers key: modeltools.now_key) when an earlier process measured this very model - a 122k-atom model's
    22.5k residues at an atom radius of 8 A take ~15 s on 4 CPU threads."""
    from . import modelstats as ms
    from . import modeltools as mt
    with _CC_LOCK:
        _checks, cc = ms.ensure(eng)
        C = getattr(eng, "_seqview", None)
        if C is None or C["topo"] != eng.topo or C["n"] != eng.T.n:
            C = eng._seqview = dict(topo=eng.topo, n=eng.T.n, x=None, b=None, cc={}, ss=None, align={})
        x = eng.x
        redo = None
        if C["x"] is not None:
            moved = np.flatnonzero((np.abs(x - C["x"]).max(1) > 1e-6) | (np.abs(eng.b - C["b"]) > 1e-6))
            if len(moved):                     # a residue's CC sees the model map within the atom radius + the low-pass
                redo = set(ms.affected(eng, moved, C["x"], radius=eng.atom_radius + eng.res).tolist())
                for r in redo:
                    C["cc"].pop(r, None)
                C["ss"] = None
        C["redo"] = redo
        C["x"], C["b"] = x.copy(), eng.b.copy()
        path = os.path.join(getattr(eng, "edit_path", "") or "", CC_FILE) if getattr(eng, "edit_path", "") else ""
        key = None
        if not C["cc"] and path:               # (the whole model to measure: kept by an earlier process?)
            key = mt.now_key(eng)
            v = _read_cc(path, key, eng.nres)
            if v is not None:
                C["cc"] = {r: (None if not np.isfinite(v[r]) else round(float(v[r]), 4)) for r in range(eng.nres)}
        todo = np.asarray([r for r in range(eng.nres) if r not in C["cc"]], np.int64)
        if len(todo):                          # (every residue's CC in one pass: ModelCC.cc_groups)
            T = eng.T
            pos = np.full(eng.nres, -1, np.int64)
            pos[todo] = np.arange(len(todo))
            a = np.flatnonzero(pos[T.atom_res] >= 0)
            v = cc.cc_groups(x[a], pos[T.atom_res[a]], len(todo))
            for k, r in enumerate(todo.tolist()):
                C["cc"][r] = None if not np.isfinite(v[k]) else round(float(v[k]), 4)
            if path and len(todo) == eng.nres:
                _write_cc(path, key or mt.now_key(eng), np.array([np.nan if C["cc"][r] is None else C["cc"][r]
                                                                   for r in range(eng.nres)], np.float64))
        return C


def _read_cc(path: str, key: str, n: int):
    try:
        with open(path + ".key", encoding="utf-8") as fh:
            if fh.read().strip() != key:
                return None
        v = np.load(path, allow_pickle=False)
        return v if v.shape == (n,) else None
    except (OSError, ValueError):
        return None


def _write_cc(path: str, key: str, v: np.ndarray):
    try:
        tmp = f"{path}.{os.getpid()}.tmp.npy"
        np.save(tmp, v)
        pathmap.replace(tmp, path)
        with open(path + ".key.tmp", "w", encoding="utf-8") as fh:
            fh.write(key)
        pathmap.replace(path + ".key.tmp", path + ".key")
    except OSError:
        pass


def live(eng, project=None, fasta: str = "", wait: bool = True) -> dict:
    """view() of the engine's model now: Q and problem kinds from the problems list, B per residue (mean), CC per
    residue from the incremental model map (residue_cc). wait False: while the model map or the per-residue CC is being
    made (the worker's warm-up on a large model), the view without CC at once, cc_pending True (the page asks again)."""
    from . import modelgeom as mg
    from . import modelstats as ms
    t0 = time.perf_counter()
    if not wait and (getattr(eng, "cc", None) is None or not _CC_LOCK.acquire(blocking=False)):
        checks, _cc = ms.ensure(eng, cc=False)
        C = dict(cc={}, ss=None, align={})
        x, redo, pending = eng.x.copy(), None, True
    else:
        if not wait:
            _CC_LOCK.release()                 # (taken again below: an RLock)
        C, pending = None, False
    with (contextlib.nullcontext() if pending else _CC_LOCK):
        if not pending:
            C = residue_cc(eng)
            x = C["x"]
            redo = C.get("redo")
        checks = eng.checks
        T = eng.T
        bsum = np.bincount(T.atom_res, weights=eng.b, minlength=eng.nres)
        bn = np.bincount(T.atom_res, minlength=eng.nres)
        qnow, mnow, now = dict(checks.qnow), dict(checks.mnow), dict(checks.now)
        metrics = {}
        for r in range(eng.nres):
            q = qnow.get(r)
            rot = (mnow.get(r) or {}).get("rot")
            metrics[r] = dict(q=None if q is None else round(q, 4), cc=C["cc"].get(r), b=round(float(bsum[r] / bn[r]), 1) if bn[r] else None,
                              rotamer=None if rot is None else round(float(rot), 4),
                              problems=sorted(k for k in now.get(r, {}) if k not in mg.MINOR_KINDS))   # (not the minor kinds)
        if C["ss"] is None:
            from . import modelrestr
            C["ss"] = modelrestr.secondary(x, eng.model)
        ss, align = C["ss"], C["align"]
        model = eng.model
    refs = references(project, fasta)
    out = view(model, x, metrics, refs, ss, align)
    out.update(seconds=round(time.perf_counter() - t0, 3), remeasured=None if redo is None else len(redo))
    if pending:
        out["cc_pending"] = True
    return out


def report_flags(g) -> list:
    """A report.json residue's problem kinds as the live view names them: rama (outlier), rotamer (percentile under
    restraints.ROT_OUTLIER), clash. g(column) -> the residue's value."""
    from .restraints import ROT_OUTLIER
    flags = []
    if g("rama") == 0:
        flags.append("rama")
    rot = g("rotamer")
    if isinstance(rot, (int, float)) and rot < ROT_OUTLIER:
        flags.append("rotamer")
    if (g("clashes") or 0) > 0:
        flags.append("clash")
    return flags


def from_job(project, job, fasta: str = "") -> dict:
    """view() of a finished model job's model (fitted.cif; a ModelValidate's own model file) with the per-residue Q,
    CC, B and flags of its report.json (Ramachandran and rotamer outliers, clashes: report_flags); no worker."""
    import json
    from . import modelval as mv
    j = project.job(job)
    path = j.find("fitted.cif")
    if not path:
        s = project.summary_of(j) or {}
        p = s.get("model") or ""
        path = pathmap.join(project.root, p) if p else ""
    if not path or not os.path.isfile(path):
        raise ValueError(f"{j.name}: no model file to show the sequence of")
    m = mv.read_model(path)
    metrics = {}
    rp = j.find("report.json")
    if rp:
        with open(rp, encoding="utf-8") as f:
            R = (json.load(f) or {}).get("residues") or {}
        from . import modelgeom as mg
        idx = {k: r for r, k in enumerate(mg.residues(m)["key"].astype(str).tolist())}
        for i, k in enumerate(R.get("key") or []):
            r = idx.get(str(k))
            if r is None:
                continue
            g = lambda name: (R.get(name) or [None] * (i + 1))[i] if i < len(R.get(name) or []) else None   # noqa: E731
            metrics[r] = dict(q=g("q"), cc=g("cc"), b=g("b"), rotamer=g("rotamer"), problems=report_flags(g))
    return view(m, None, metrics, references(project, fasta))
