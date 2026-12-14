# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio's sequence viewer (web/studioseq.js; spec `sequence_view`): the open models' chains aligned, or an
alignment file (FASTA, A3M, Stockholm, Clustal) with the models' chains placed in it, each column linked to residues.

- Models (`sequence align #1 #2`): every protein / nucleic chain of the models named is a row; rows are grouped into
  blocks of one entity each (a chain joins the first block whose first row it matches: identical residues >= 30 % of
  the shorter chain, >= 10 aligned or half the shorter chain, and 12 points above its letters shuffled); each row aligned to its block's first by molcolor.global_align
  (Needleman-Wunsch, BLOSUM62 or +5 / -1 for bases, free end gaps) and the rows merged on the first (a star
  alignment: a residue another row inserts gets a column of its own, gaps in the rest). by structure: a mobile model's
  residues placed by the scene's superposition pairs of studio_align.compare (pdb_align's mapping, else sequence
  pairing), so the columns are residues that lie on each other; pairs that would run backwards dropped.
- A file (`sequence open NAME`): its rows as they are (the first 200 shown; conservation and identity over all); each
  model chain placed on the row it matches best (of the first 500; identical residues >= 30 % of the shorter) - a residue the row has no
  letter for is left out of the view (counted).
- Per column: conservation = molcolor.column_conservation (1 - entropy / ln K with Henikoff weights; None where gaps
  hold more than half the weight) and identity = the share of rows (gaps included) with the column's commonest letter.
Rows of models give, per column, the residue's index in that model's residue list (studio.model_trace's residues: heavy
atoms in file order), -1 for a gap; the page adds its object's first residue in the joined trace.
"""
from __future__ import annotations

import os
import re
from collections import OrderedDict

import numpy as np
from . import netssl

SHOWN_ROWS = 200
MATCH_ROWS = 500
MIN_IDENTITY, MIN_ALIGNED = 0.3, 10
MIN_ABOVE_CHANCE = 0.12             # identity above the best of the chain's shuffles (_chance)
MAX_COLUMNS = 50_000
BY = ("sequence", "structure")


def check_view(v, n_objects: int, errs: list):
    """viewspec: `sequence_view` - {objects [0-based model numbers] (none: every model), chains ['A', ...] (none:
    all; '#2/A': chain A of model 2 alone - chains_for), by sequence | structure, file (an alignment's name in
    studio/alignments or a project path)} or null."""
    if v is None:
        return None
    if not isinstance(v, dict) or set(v) - {"objects", "chains", "by", "file"}:
        errs.append(f"sequence_view: {{objects, chains, by, file}} expected, got {v!r}")
        return None
    o = {}
    if v.get("objects") is not None:
        x = v["objects"]
        if not isinstance(x, list) or not all(isinstance(k, int) and not isinstance(k, bool) and 0 <= k < max(n_objects, 1) for k in x):
            errs.append(f"sequence_view.objects: object numbers (0-based) of the scene, got {x!r}")
            return None
        o["objects"] = list(dict.fromkeys(x))
    if v.get("chains") is not None:
        x = v["chains"]
        if not isinstance(x, list) or not all(isinstance(c, str) and re.fullmatch(r"(#\d{1,3}/)?[A-Za-z0-9]{1,4}", c) for c in x):
            errs.append(f"sequence_view.chains: chain ids ('A', or '#2/A': chain A of model 2), got {x!r}")
            return None
        o["chains"] = list(dict.fromkeys(x))
    by = v.get("by") or "sequence"
    if by not in BY:
        errs.append(f"sequence_view.by: sequence or structure, got {by!r}")
        return None
    if by != "sequence":
        o["by"] = by
    if v.get("file") is not None:
        f = v["file"]
        if not isinstance(f, str) or not f.strip() or len(f) > 300 or ".." in f:
            errs.append(f"sequence_view.file: an alignment's name or a project path, got {f!r}")
            return None
        o["file"] = f.strip()
    return o


# ---------------------------------------------------------------------------------------------- the models' chains
def chains_of(m) -> list:
    """Polymer chains of a model (heavy atoms, as the trace): [{chain, kind protein | nucleic, seq (one letter), res
    (indices in the model's residue list)}] in file order."""
    from . import modelgeom
    from . import modelval as mv
    from .molcolor import ONE
    keep = ~np.isin(np.asarray(m.element).astype(str), ("H", "D"))
    rr = modelgeom.residues(mv.subset(m, keep))
    by = OrderedDict()
    for r, (c, nm, k) in enumerate(zip(rr["chain"], rr["name"], rr["kind"])):
        if k not in ("protein", "nucleic"):
            continue
        one = ONE.get(str(nm).upper())
        if one is None:
            one = "X" if k == "protein" else "N"
        e = by.setdefault((str(c), k), dict(chain=str(c), kind=k, seq=[], res=[], num=[]))
        e["seq"].append(one)
        e["res"].append(r)
        e["num"].append(str(rr["num"][r]).strip())
    out = []
    for e in by.values():
        e["seq"] = "".join(e["seq"])
        out.append(e)
    return out


def _identity(a: str, b: str, pos: np.ndarray, nucleic: bool = False) -> tuple:
    """(identity over the aligned residues, residues aligned, identity over the shorter sequence): the last decides a
    match - free end gaps line up unrelated chains of similar length at ~30 % over what they align (barnase and
    barstar: 32 % of 71 aligned, 26 % of the shorter)."""
    ok = pos >= 0
    n = int(ok.sum())
    unknown = "XN" if nucleic else "X"          # (N: asparagine in a protein, any base in a nucleic acid)
    same = sum(1 for i in np.flatnonzero(ok) if a[i] == b[pos[i]] and a[i] not in unknown)
    return (same / n if n else 0.0), n, same / max(1, min(len(a), len(b)))


def _chance(a: str, b: str, nucleic: bool) -> float:
    """The identity (over the shorter) a's own letters shuffled reach against b (the most of three fixed shuffles): free
    end gaps let a short chain find ~30 % identity in a long unrelated one (BPTI in adenylate kinase)."""
    from . import molcolor
    rng = np.random.default_rng(len(a) * 7919 + len(b))
    best = 0.0
    for _ in range(3):
        s = "".join(rng.permutation(list(a)))
        best = max(best, _identity(s, b, molcolor.global_align(s, b, nucleic=nucleic), nucleic)[2])
    return best


def _monotone(pos: np.ndarray) -> np.ndarray:
    """Keep the longest increasing run of aligned positions (structure pairs may cross): the rest -1."""
    idx = np.flatnonzero(pos >= 0)
    if len(idx) < 2:
        return pos
    v = pos[idx]
    # patience sorting (longest strictly increasing subsequence)
    tails, tail_i, prev = [], [], np.full(len(v), -1)
    import bisect
    for k, x in enumerate(v):
        j = bisect.bisect_left(tails, x)
        if j == len(tails):
            tails.append(x)
            tail_i.append(k)
        else:
            tails[j] = x
            tail_i[j] = k
        prev[k] = tail_i[j - 1] if j else -1
    keep = set()
    k = tail_i[-1]
    while k >= 0:
        keep.add(k)
        k = prev[k]
    out = np.full(len(pos), -1)
    for k in keep:
        out[idx[k]] = v[k]
    return out


def merge(ref_len: int, rows: list) -> tuple:
    """A star alignment: rows' positions on the reference (pos[i] = the reference residue of row residue i, -1: an
    insertion) -> (columns of the reference, per row the column of each of its residues). Insertions after reference
    residue p get columns of their own (as many as the longest), a row's leading residues end at its first aligned one."""
    ins = np.zeros(ref_len + 1, int)                      # ins[p + 1]: columns after reference residue p (ins[0]: before)
    for pos in rows:
        last, run = -1, 0
        for p in pos:
            if p < 0:
                run += 1
            else:
                k = p if last < 0 else last + 1           # (leading residues: the slot just before the first aligned one)
                ins[k] = max(ins[k], run)
                last, run = p, 0
        ins[last + 1] = max(ins[last + 1], run)
    start = np.zeros(ref_len + 1, int)                    # the first column of each insertion slot
    col_of_ref = np.zeros(ref_len, int)
    c = 0
    for p in range(ref_len + 1):
        start[p] = c
        c += ins[p]
        if p < ref_len:
            col_of_ref[p] = c
            c += 1
    ncol = c
    out = []
    for pos in rows:
        cols = np.full(len(pos), -1)
        last, pend = -1, []
        for i, p in enumerate(pos):
            if p < 0:
                pend.append(i)
                continue
            k = p if last < 0 else last + 1
            s, n = start[k], ins[k]
            off = n - len(pend) if last < 0 else 0          # (leading residues end at the first aligned one)
            for k, j in enumerate(pend):
                cols[j] = s + off + k
            cols[i] = col_of_ref[p]
            last, pend = p, []
        s = start[last + 1]
        for k, j in enumerate(pend):
            cols[j] = s + k
        out.append(cols)
    return col_of_ref, out, ncol


def column_stats(seqs: list, nucleic: bool) -> tuple:
    """Per column: conservation (molcolor.column_conservation; None where too gappy) and identity (share of rows with
    the commonest letter, gaps included)."""
    from . import molcolor
    if not seqs or not seqs[0]:
        return [], []
    rows = [(f"s{i}", s) for i, s in enumerate(seqs)]
    if len(rows) > 1:
        cons = molcolor.column_conservation(rows, nucleic=nucleic)
        cons = [None if not np.isfinite(x) else round(float(x), 3) for x in cons]
    else:
        cons = [None] * len(seqs[0])
    A = np.frombuffer("".join(seqs).encode("ascii"), np.uint8).reshape(len(seqs), -1)
    ident = []
    unknown = {ord("-"), ord("X")} if not nucleic else {ord("-"), ord("N")}
    for j in range(A.shape[1]):
        col = A[:, j]
        cnt = np.bincount(col, minlength=256)
        for u in unknown:
            cnt[u] = 0
        ident.append(round(float(cnt.max()) / len(col), 3) if cnt.max() else 0.0)
    return cons, ident


def _row(label, obj, ch, seq_cols, ncol):
    """A structure row: its aligned letters and residue per column."""
    s = ["-"] * ncol
    res = [-1] * ncol
    for letter, r, c in seq_cols:
        s[c] = letter
        res[c] = int(r)
    return dict(label=label, object=obj, chain=ch, kind="structure", seq="".join(s), res=res)


def _block(rows: list, nucleic: bool, notes=None) -> dict:
    cons, ident = column_stats([r["seq"] for r in rows], nucleic)
    return dict(rows=rows, conservation=cons, identity=ident, nucleic=bool(nucleic), columns=len(rows[0]["seq"]) if rows else 0)


def _models(prj, spec, objects) -> list:
    from . import studio, viewspec
    sp = viewspec.normalize({"objects": (spec or {}).get("objects") or []}, strict=False)
    objs = sp["objects"]
    if not objs:
        raise ValueError("the scene has no model")
    pick = objects if objects else [k for k, o in enumerate(objs) if o["type"] == "model"]
    out = []
    for k in pick:
        if not 0 <= k < len(objs) or objs[k]["type"] != "model":
            raise ValueError(f"#{k + 1} is not a model of the scene")
        p, _ = studio.model_path(prj, objs[k]["source"])
        out.append((k, p, studio.read_model(p)))
    if not out:
        raise ValueError("the scene has no model")
    return out


def chains_for(chains, k: int):
    """The chains of model k (0-based) a sequence_view's chains name: plain ids for every model, '#N/A' for model N
    alone; None: all of its chains (no plain id and none of its own named)."""
    if not chains:
        return None
    plain = {c for c in chains if not c.startswith("#")}
    own = {c.split("/", 1)[1] for c in chains if c.startswith(f"#{k + 1}/")}
    return (plain | own) or None


def align_models(prj, spec, objects=None, chains=None, by: str = "sequence") -> dict:
    """POST /api/project/studio/sequence (no file): the models' chains aligned into blocks (see the module docstring)."""
    from . import molcolor
    ms = _models(prj, spec, objects)
    entries = []
    multi = len(ms) > 1 or len((spec or {}).get("objects") or []) > 1
    for k, p, m in ms:
        want = chains_for(chains, k)
        for c in chains_of(m):
            if want is not None and c["chain"] not in want:
                continue
            c = dict(c, object=k, path=p, label=f"#{k + 1}/{c['chain']}" if multi else c["chain"])
            entries.append(c)
    if not entries:
        raise ValueError("no protein or nucleic acid chain" + (f" {', '.join(chains)}" if chains else "") + " in the models")
    notes = []
    blocks = []                                        # [{ref entry, members [(entry, pos)]}]
    struct_pairs = {}
    if by == "structure" and len(ms) > 1:
        from . import studio_align
        ref_k, ref_p = ms[0][0], ms[0][1]
        for k, p, _ in ms[1:]:
            try:
                r = studio_align.compare(ref_p, p, {})
            except Exception as e:                       # noqa: BLE001 - said; the row falls back to its sequence
                notes.append(f"#{k + 1} on #{ref_k + 1}: no superposition ({e}); aligned by sequence")
                continue
            pr = r.get("per_residue") or {}
            pairs = list(zip([tuple(x) for x in pr.get("ref", {}).get("keys", [])],
                             [tuple(x) for x in pr.get("mob", {}).get("keys", [])]))
            struct_pairs[k] = {b: a for a, b in pairs}
            notes.append(f"#{k + 1} on #{ref_k + 1}: {len(pairs)} residue pairs of the superposition ({r.get('method', '')})")
    for e in entries:
        placed = False
        for b in blocks:
            ref = b["ref"]
            if ref["kind"] != e["kind"]:
                continue
            nuc = e["kind"] == "nucleic"
            pos = None
            if e["object"] in struct_pairs and ref["object"] == ms[0][0]:
                mp = struct_pairs[e["object"]]
                where = {(ref["chain"], n): i for i, n in enumerate(ref["num"])}
                pos = np.array([where.get(mp.get((e["chain"], n), (None, None)), -1) for n in e["num"]])
                pos = _monotone(pos)
                if (pos >= 0).sum() < 3:
                    pos = None
            if pos is None:
                if len(e["seq"]) * len(ref["seq"]) > molcolor.MAX_DP:
                    continue
                pos = molcolor.global_align(e["seq"], ref["seq"], nucleic=nuc)
                _, n, short = _identity(e["seq"], ref["seq"], pos, nuc)
                if short < MIN_IDENTITY or n < min(MIN_ALIGNED, max(3, min(len(e["seq"]), len(ref["seq"])) // 2)) \
                        or short < _chance(e["seq"], ref["seq"], nuc) + MIN_ABOVE_CHANCE:
                    continue
            b["members"].append((e, pos))
            placed = True
            break
        if not placed:
            blocks.append(dict(ref=e, members=[(e, np.arange(len(e["seq"])))]))
    out = []
    for b in blocks:
        ref = b["ref"]
        col_of_ref, cols, ncol = merge(len(ref["seq"]), [pos for _, pos in b["members"]])
        if ncol > MAX_COLUMNS:
            raise ValueError(f"{ncol:,} columns: more than {MAX_COLUMNS:,}")
        rows = []
        for (e, _), cc in zip(b["members"], cols):
            rows.append(_row(e["label"], e["object"], e["chain"], [(e["seq"][i], e["res"][i], cc[i]) for i in range(len(cc))], ncol))
        blk = _block(rows, ref["kind"] == "nucleic")
        blk["title"] = ", ".join(r["label"] for r in rows[:6]) + (f" and {len(rows) - 6} more" if len(rows) > 6 else "")
        out.append(blk)
    return dict(blocks=out, notes=notes, by=by)


# ---------------------------------------------------------------------------------------------- an alignment file
def read_file(prj, name: str) -> tuple:
    """An alignment by name (studio/alignments/<name>.fasta, saved by the Studio) or a project path (any of the
    formats) -> (name, rows)."""
    from . import molcolor, studio
    n = str(name or "").strip()
    if not n:
        raise ValueError("an alignment's name or a project path")
    if studio.NAME.match(n) and ".." not in n and os.path.isfile(os.path.join(prj.root, studio.ALIGNMENTS, n + ".fasta")):
        rows, _ = studio.alignment(prj, n)
        return n, rows
    p = studio._in(prj, n)
    if p is None or not os.path.isfile(p):
        have = ", ".join(a["name"] for a in studio.alignments(prj)[:12]) or "none saved"
        raise ValueError(f"no alignment {n!r} (saved: {have}; or a file of the project)")
    if os.path.getsize(p) > molcolor.MAX_ALIGNMENT_BYTES:
        raise ValueError(f"{n}: larger than {molcolor.MAX_ALIGNMENT_BYTES // 1_000_000} MB")
    with open(p, encoding="utf-8", errors="replace") as fh:
        _, rows = molcolor.parse_alignment(fh.read(), molcolor.format_of(p))
    return os.path.basename(p), rows


def align_file(prj, spec, name: str, objects=None, chains=None) -> dict:
    """POST /api/project/studio/sequence {file}: an alignment's rows with the models' chains placed on their best
    rows (see the module docstring)."""
    from . import molcolor
    label, rows = read_file(prj, name)
    nuc = molcolor.is_nucleic(rows)
    ncol = len(rows[0][1])
    if ncol > MAX_COLUMNS:
        raise ValueError(f"{label}: {ncol:,} columns, more than {MAX_COLUMNS:,}")
    notes, srows = [], []
    try:
        ms = _models(prj, spec, objects)
    except ValueError:
        ms = []
    cand = rows[:MATCH_ROWS]
    ungapped = [(s.replace("-", ""), [j for j, ch in enumerate(s) if ch != "-"]) for _, s in cand]
    multi = len(ms) > 1 or len((spec or {}).get("objects") or []) > 1
    for k, p, m in ms:
        want = chains_for(chains, k)
        for c in chains_of(m):
            if want is not None and c["chain"] not in want:
                continue
            if (c["kind"] == "nucleic") != nuc:
                continue
            best = None
            for ri, (u, cols) in enumerate(ungapped):
                if not u or len(u) * len(c["seq"]) > molcolor.MAX_DP:
                    continue
                pos = molcolor.global_align(c["seq"], u, nucleic=nuc)
                ident, n, short = _identity(c["seq"], u, pos, nuc)
                if n >= min(MIN_ALIGNED, len(c["seq"])) and short >= MIN_IDENTITY and (best is None or ident > best[0] + 1e-9):
                    best = (ident, ri, pos, n)
                    if ident > 0.999:
                        break
            lab = f"#{k + 1}/{c['chain']}" if multi else c["chain"]
            if best is not None and _identity(c["seq"], ungapped[best[1]][0], best[2], nuc)[2] < \
                    _chance(c["seq"], ungapped[best[1]][0], nuc) + MIN_ABOVE_CHANCE:
                best = None
            if best is None:
                notes.append(f"{lab}: matches no row of {label} (30 % identical or more)")
                continue
            ident, ri, pos, n = best
            cols = ungapped[ri][1]
            placed = [(c["seq"][i], c["res"][i], cols[pos[i]]) for i in range(len(pos)) if pos[i] >= 0]
            left = len(c["seq"]) - len(placed)
            r = _row(lab, k, c["chain"], placed, ncol)
            r["match"] = dict(row=cand[ri][0], identity=round(100 * ident, 1))
            srows.append(r)
            notes.append(f"{lab} on {cand[ri][0]} ({100 * ident:.0f} % identical, {n} residues)"
                         + (f"; {left} residues have no column of the alignment" if left else ""))
    cons, ident = column_stats([s for _, s in rows], nuc)
    shown = [dict(label=nm, kind="sequence", seq=s) for nm, s in rows[:SHOWN_ROWS]]
    if len(rows) > SHOWN_ROWS:
        notes.append(f"{len(rows):,} sequences: the first {SHOWN_ROWS} shown, conservation and identity over all")
    blk = dict(rows=srows + shown, conservation=cons, identity=ident, nucleic=bool(nuc), columns=ncol,
               title=f"{label}: {len(rows):,} sequences, {ncol:,} columns", sequences=len(rows))
    return dict(blocks=[blk], notes=notes, file=label)


PFAM = re.compile(r"^PF\d{5}$")
PFAM_URL = "https://www.ebi.ac.uk/interpro/api/entry/pfam/{acc}/?annotation=alignment:seed"
MAX_FETCH_BYTES = 20_000_000


def fetch_pfam(prj, acc: str, log=print) -> dict:
    """A Pfam family's seed alignment (InterPro's, Stockholm) saved as studio/alignments/<PFxxxxx>.fasta -> its
    summary (studio.save_alignment)."""
    import gzip
    import urllib.request
    from . import molcolor, studio
    a = str(acc or "").strip().upper()
    if not PFAM.match(a):
        raise ValueError(f"{acc!r} is not a Pfam accession (PF followed by five digits, e.g. PF00406)")
    req = urllib.request.Request(PFAM_URL.format(acc=a), headers={"User-Agent": "celeris-studio"})
    try:
        with netssl.urlopen(req, timeout=60) as fh:
            raw = fh.read(MAX_FETCH_BYTES + 1)
    except OSError as e:
        raise ValueError(f"{a}: the seed alignment could not be fetched from InterPro ({e})")
    if len(raw) > MAX_FETCH_BYTES:
        raise ValueError(f"{a}: the seed alignment is larger than {MAX_FETCH_BYTES // 1_000_000} MB")
    if raw[:2] == b"\x1f\x8b":
        with gzip.GzipFile(fileobj=__import__("io").BytesIO(raw)) as g:
            raw = g.read(molcolor.MAX_ALIGNMENT_BYTES + 1)
    if not raw.strip():
        raise ValueError(f"{a}: InterPro has no seed alignment for it")
    text = raw.decode("utf-8", errors="replace")
    d = studio.save_alignment(prj, a, text, "stockholm")
    log(f"[studio] {a}: {d['sequences']} sequences, {d['columns']} columns (Pfam seed, InterPro)")
    return d


def view(prj, body: dict) -> dict:
    """POST /api/project/studio/sequence: {spec, view (a sequence_view)} -> blocks for the page."""
    errs: list = []
    v = check_view((body or {}).get("view") or {}, len(((body or {}).get("spec") or {}).get("objects") or []), errs)
    if errs:
        raise ValueError("; ".join(errs))
    v = v or {}
    spec = (body or {}).get("spec") or {}
    if v.get("file"):
        return align_file(prj, spec, v["file"], v.get("objects"), v.get("chains"))
    return align_models(prj, spec, v.get("objects"), v.get("chains"), v.get("by", "sequence"))


def add_routes(r, task, bad, gz, refuse) -> None:
    """studio_api.router's sequence routes: the viewer's alignment (read-only) and a Pfam fetch (writes the project's
    studio/alignments; refuse: the view-only server's refusal)."""
    from fastapi import Body

    @r.post("/api/project/studio/sequence")
    async def studio_sequence(body: dict = Body(...)):
        """The sequence viewer's alignment: the models' chains aligned, or an alignment file with them placed."""
        return await task("sequence", body, "aligning the sequences", bad(lambda prj: gz(view(prj, body))))

    @r.post("/api/project/studio/sequence/fetch")
    async def studio_sequence_fetch(body: dict = Body(...)):
        """{pfam: 'PF00406'}: the family's seed alignment from InterPro saved in the project (studio/alignments)."""
        refuse("fetching an alignment")
        return await task("sequence_fetch", body, "fetching the alignment",
                          bad(lambda prj: fetch_pfam(prj, str(body.get("pfam") or ""))), changes=True)
