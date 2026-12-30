# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Align and compare models in the Studio (studio.py scenes; web/studioalign.js the panel and the `align` command).

    r = compare(ref_path, mob_path, opts)        # {engine, transform (12: mobile -> reference, 3 x 4 row-major), metrics,
                                                 #  chain_mapping, domains, interface, cdr, per_residue, notes, ...}
    m2 = moved(m, transform)                     # a modelval.Model at R x + t (a model object's `transform` in a scene)

The engine is our pdb_align (github.com/dzyla/pdb_align, GPL-3.0-or-later; a default dependency, pyproject.toml;
imported, nothing of it is copied here): sequence-guided, sequence-free or automatic correspondence, automatic
multi-chain matching, flexible multi-domain fits, RMSD, TM-score, GDT_TS, lDDT-CA, coverage, DockQ for complexes and
per-CDR RMSD of antibodies (with ANARCI). Copies of one chain (a homotrimer) that pdb_align pairs crosswise are paired
again by superpose.match_chains and the model moved by that pairing's core fit (_repaired). Without pdb_align (a broken
install): superpose.match_chains - chains paired by sequence, copies told apart by their fit - and one iterative
least-squares fit on the matched core - RMSD only, and the result says so.

Per-residue values for the Studio's colouring (studio_attr.py) are computed here from the Studio's own C-alpha
coordinates and the transform that is drawn: the deviation |ref - (R mob + t)| (A) and lDDT-CA per residue (Mariani et al.
2013: 15 A inclusion radius, 0.5 / 1 / 2 / 4 A, over the matched residues; pooled over residues it is pdb_align's
lDDT-CA), on both models, keyed by (chain, residue number).

A scene keeps an alignment as its recipe (spec `comparisons`, normalised here) and the move as the mobile object's
`transform`, so a saved scene reopens with the model where it was and its metrics computed again (cached per file)."""
from __future__ import annotations

import importlib.util
import math
import os
import re
import shutil
import threading
from collections import OrderedDict

import numpy as np

MODES = {"auto": "auto", "sequence": "seq_guided", "structure": "seq_free_auto", "flexible": "flexible"}
MAX_COMPARISONS = 8
LDDT_RADIUS, LDDT_TOL = 15.0, (0.5, 1.0, 2.0, 4.0)
IDENTITY = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
CHAIN_SEL = r"^[A-Za-z0-9]{1,4}(?::-?\d*-?-?\d*)?$"            # A, A:10-150 (pdb_align's and superpose.rows_of's)
_cache: OrderedDict = OrderedDict()
_lock = threading.Lock()


# ---------------------------------------------------------------------------------------------- the engine
def have_pdb_align() -> bool:
    return importlib.util.find_spec("pdb_align") is not None


NEGATIVE_RANGE_NOTE = ("a residue range with a negative number is read by superpose.py (pdb_align does not read it): "
                       "RMSD only, from a sequence-paired least-squares fit")


def _negative_range(opts: dict) -> bool:
    """Whether a chain selection of opts holds a range with a negative bound (A:-5-4, A:-10--3): pdb_align refuses it."""
    for k in ("ref_chains", "mob_chains"):
        v = opts.get(k) or []
        for part in (v.split(",") if isinstance(v, str) else v):
            rng = str(part).split(":", 1)[1] if ":" in str(part) else ""
            if re.search(r"(^|-)-\d", rng.replace(" ", "")):
                return True
    return False


def engine(fallback: bool = False) -> dict:
    """{name, version, full (pdb_align: every metric), cdr (ANARCI + an HMMER hmmscan: CDR RMSD), note}. fallback:
    superpose.py's, for a comparison pdb_align cannot read (NEGATIVE_RANGE_NOTE)."""
    if fallback and have_pdb_align():
        return dict(name="superpose", version="", full=False, cdr=False, note=NEGATIVE_RANGE_NOTE)
    if have_pdb_align():
        import pdb_align
        cdr = importlib.util.find_spec("anarci") is not None and shutil.which("hmmscan") is not None
        return dict(name="pdb_align", version=getattr(pdb_align, "__version__", ""), full=True, cdr=cdr,
                    note="" if cdr else "CDR RMSD needs ANARCI and HMMER 3.3 (pip install anarci; "
                                        "conda install -c bioconda 'hmmer=3.3*')")
    return dict(name="superpose", version="", full=False, cdr=False,
                note="pdb_align is not installed: RMSD only, from a sequence-paired least-squares fit (Celeris installs "
                     "pdb_align: install Celeris again for TM-score, GDT_TS, lDDT, DockQ and flexible fits)")


# ---------------------------------------------------------------------------------------------- transforms
def as_matrix(T) -> tuple:
    """12 numbers (3 x 4 row-major: R | t) -> (R 3 x 3, t 3)."""
    a = np.asarray(T if T is not None else IDENTITY, np.float64).reshape(3, 4)
    return a[:, :3], a[:, 3]


def as_list(R, t) -> list:
    return [round(float(x), 6) for x in np.hstack([np.asarray(R, float), np.asarray(t, float).reshape(3, 1)]).ravel()]


def compose(T_outer, T_inner) -> list:
    """outer(inner(x)) as 12 numbers."""
    Ro, to = as_matrix(T_outer)
    Ri, ti = as_matrix(T_inner)
    return as_list(Ro @ Ri, Ro @ ti + to)


def is_identity(T) -> bool:
    return T is None or np.allclose(np.asarray(T, float), IDENTITY, atol=1e-9)


def check_transform(v, where: str, errs: list):
    """A model object's transform: 12 finite numbers (3 x 4 row-major), its 3 x 3 part a rotation (no mirror, no scale)."""
    if v is None:
        return None
    try:
        a = np.asarray(v, np.float64).reshape(-1)
    except (TypeError, ValueError):
        a = np.zeros(0)
    if a.size != 12 or not np.all(np.isfinite(a)):
        errs.append(f"{where}: 12 numbers expected (a 3 x 4 matrix, row by row: r11 r12 r13 t1 ...), got {v!r:.80}")
        return None
    R = a.reshape(3, 4)[:, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=2e-3) or np.linalg.det(R) < 0:
        errs.append(f"{where}: its 3 x 3 part is not a rotation")
        return None
    if np.abs(a.reshape(3, 4)[:, 3]).max() > 1e5:
        errs.append(f"{where}: a translation over 100000 A")
        return None
    return None if is_identity(a) else [round(float(x), 6) for x in a]


def moved(m, T):
    """Model m with every atom at R x + t (T: 12 numbers); m itself when T is the identity."""
    if is_identity(T):
        return m
    from dataclasses import replace
    R, t = as_matrix(T)
    x = np.asarray(m.xyz, np.float64) @ R.T + t
    return replace(m, xyz=x.astype(np.asarray(m.xyz).dtype))


# ---------------------------------------------------------------------------------------------- the scene's recipes
def check_comparisons(v, n_objects: int, errs: list) -> list:
    """spec comparisons: [{ref, mob (object indices), ref_chains, mob_chains ('A' | 'A:10-150'), mode, receptor, ligand,
    antibody, antigen (reference chain ids)}] - at most MAX_COMPARISONS; one per (ref, mob)."""
    import re
    if v in (None, []):
        return []
    if not isinstance(v, list):
        errs.append(f"comparisons: a list expected, got {v!r:.80}")
        return []
    out, seen = [], set()
    keys = {"ref", "mob", "ref_chains", "mob_chains", "mode", "receptor", "ligand", "antibody", "antigen"}
    for k, e in enumerate(v[:MAX_COMPARISONS]):
        w = f"comparisons[{k}]"
        if not isinstance(e, dict) or set(e) - keys or "ref" not in e or "mob" not in e:
            errs.append(f"{w}: {{ref, mob, ref_chains, mob_chains, mode, receptor, ligand, antibody, antigen}} expected, "
                        f"got {e!r:.80}")
            continue
        try:
            a, b = int(e["ref"]), int(e["mob"])
        except (TypeError, ValueError):
            errs.append(f"{w}: ref and mob are object numbers (0-based)")
            continue
        if isinstance(e["ref"], bool) or isinstance(e["mob"], bool) or a == b or min(a, b) < 0:
            errs.append(f"{w}: ref and mob are two different objects")
            continue
        if max(a, b) >= n_objects:                       # (an object closed since: the comparison goes with it)
            continue
        c = dict(ref=a, mob=b, mode=str(e.get("mode") or "auto"))
        if c["mode"] not in MODES:
            errs.append(f"{w}.mode: one of {', '.join(MODES)}, got {e.get('mode')!r}")
            continue
        bad = False
        for f in ("ref_chains", "mob_chains", "receptor", "ligand", "antibody", "antigen"):
            x = e.get(f) or []
            if isinstance(x, str):
                x = [s for s in re.split(r"[,\s]+", x) if s]
            if not isinstance(x, list) or len(x) > 64 or not all(isinstance(s, str) and re.match(CHAIN_SEL, s) for s in x):
                errs.append(f"{w}.{f}: chain ids (A) or ranges (A:10-150) expected, got {x!r:.80}")
                bad = True
                break
            if x:
                c[f] = list(x)
        if bad or (a, b) in seen:
            continue
        seen.add((a, b))
        out.append(c)
    if len(v) > MAX_COMPARISONS:
        errs.append(f"comparisons: at most {MAX_COMPARISONS}, got {len(v)}")
    return out


def remap(comparisons: list, keep: list) -> list:
    """The comparisons after objects were removed: keep[i] = the new index of object i, or None (removed)."""
    out = []
    for c in comparisons or []:
        a, b = (keep[c["ref"]] if c["ref"] < len(keep) else None), (keep[c["mob"]] if c["mob"] < len(keep) else None)
        if a is not None and b is not None:
            out.append(dict(c, ref=a, mob=b))
    return out


# ---------------------------------------------------------------------------------------------- C-alpha atoms
def _ca(m, chains=None, letters: bool = False):
    """{(chain, number): C-alpha xyz} of model m (chains: 'A' / 'A:10-150' selections, None = all); letters: also
    {(chain, number): one-letter residue type}."""
    from . import superpose
    rows = np.concatenate([superpose.rows_of(m, s) for s in chains]) if chains else np.arange(len(m))
    keys, seq, X = superpose.residues(m, rows)
    xyz = {k: X[i] for i, k in enumerate(keys)}
    return (xyz, {k: seq[i] for i, k in enumerate(keys)}) if letters else xyz


def _label_key(label: str) -> tuple:
    c, _, n = str(label).partition(":")
    return c, n.strip()


def lddt_per_residue(P: np.ndarray, Q: np.ndarray, radius: float = LDDT_RADIUS) -> tuple:
    """lDDT-CA of each matched residue (P reference, Q model C-alphas, matched rows; superposition-free) and the pooled
    lDDT over all (= pdb_align metrics.calculate_lddt). A residue with no neighbour within radius: None."""
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    n = len(P)
    pres, tot = np.zeros(n), np.zeros(n)
    for s in range(0, n, 512):
        e = min(n, s + 512)
        dp = np.linalg.norm(P[s:e, None] - P[None], axis=-1)
        dq = np.linalg.norm(Q[s:e, None] - Q[None], axis=-1)
        m = dp < radius
        m[np.arange(e - s), np.arange(s, e)] = False
        diff = np.abs(dp - dq)
        pres[s:e] = sum(((diff < t) & m).sum(1) for t in LDDT_TOL)
        tot[s:e] = 4 * m.sum(1)
    per = [float(p / t) if t else None for p, t in zip(pres, tot)]
    return per, (float(pres.sum() / tot.sum()) if tot.sum() else None)


# ---------------------------------------------------------------------------------------------- compare
def _key(ref_path: str, mob_path: str, opts: dict) -> tuple:
    st = lambda p: (os.path.abspath(p), os.stat(p).st_mtime_ns, os.stat(p).st_size)    # noqa: E731
    return st(ref_path), st(mob_path), tuple(sorted((k, str(v)) for k, v in opts.items())), have_pdb_align()


def _state_file(path: str, state, d: str, side: str = "") -> str:
    """The path pdb_align reads for a model at a state: the file itself (state 1), else that state written into d."""
    from . import studio
    if state in (None, 1, "all"):
        return path
    from . import modelval as mv
    out = os.path.join(d, f"{side}state{int(state)}_" + os.path.splitext(os.path.basename(path.removesuffix(".gz")))[0] + ".cif")
    mv.write_cif(out, studio.model_at(path, state))
    return out


def compare(ref_path: str, mob_path: str, opts: dict | None = None, ref_model=None, mob_model=None, log=None,
            states=(1, 1)) -> dict:
    """The mobile model superposed on the reference (both in their files' own frames): see the module docstring.
    opts: ref_chains, mob_chains, mode (MODES), receptor / ligand (DockQ), antibody / antigen (CDR RMSD, epitope).
    states: each file's state (a multi-model file: the state shown). Cached per files, states and options (8 kept)."""
    opts = {k: v for k, v in (opts or {}).items() if v not in (None, [], "")}
    for k in ("ref_chains", "mob_chains"):          # "A:-5-100, B": one selection per comma (a string was read by
        if isinstance(opts.get(k), str):            # character: A, :, -, ...)
            opts[k] = [x.strip() for x in opts[k].split(",") if x.strip()]
    mode = opts.get("mode", "auto")
    if mode not in MODES:
        raise ValueError(f"mode: one of {', '.join(MODES)}, got {mode!r}")
    states = tuple(k if isinstance(k, int) and k > 1 else 1 for k in (states or (1, 1)))
    key = _key(ref_path, mob_path, opts) + ((states,) if states != (1, 1) else ())
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    from . import studio
    mr = ref_model if ref_model is not None else studio.model_at(ref_path, states[0])
    mm = mob_model if mob_model is not None else studio.model_at(mob_path, states[1])
    fallback = _negative_range(opts)
    if have_pdb_align() and not fallback:
        import tempfile
        with tempfile.TemporaryDirectory(prefix="celeris-states-") as d:     # (pdb_align reads files: a state's own)
            out = _with_pdb_align(_aligner_file(_state_file(ref_path, states[0], d, "ref_"), mr, d, "ref_"),
                                  _aligner_file(_state_file(mob_path, states[1], d, "mob_"), mm, d, "mob_"), opts, mr, mm, log)
    else:
        out = _with_superpose(opts, mr, mm, fallback=fallback)
    out["engine"] = engine(fallback)
    out["mode"] = mode
    with _lock:
        _cache[key] = out
        while len(_cache) > 8:
            _cache.popitem(last=False)
    return out


def _aligner_file(path: str, m, d: str, side: str) -> str:
    """The file pdb_align reads for a model: the file itself, or - a PDB written by write_pdb whose chain ids are in the
    segment-id columns or its remarks (a many-chain assembly, ids like A-2) - the model as mmCIF in d, so that pdb_align
    (gemmi: columns 21-22) names the chains as Celeris does and a selection of chain A-2 finds it."""
    import gzip
    from . import modelval as mv
    low = str(path).lower()
    if not low.endswith((".pdb", ".ent", ".pdb.gz", ".ent.gz")):
        return path
    try:
        with (gzip.open(path, "rt", encoding="utf-8", errors="replace") if low.endswith(".gz")
              else open(path, encoding="utf-8", errors="replace")) as f:
            head = [f.readline() for _ in range(200)]
    except OSError:
        return path
    if not any(ln.startswith((mv.PDB_SEGID_REMARK, mv.PDB_CHAIN_ID_REMARK)) for ln in head):
        return path
    out = os.path.join(d, side + os.path.basename(path).split(".")[0] + ".cif")
    mv.write_cif(out, m)
    return out


def _whole_chains(pairs: list, mr, mm, notes: list) -> list:
    """Fitted on parts of chains (A:10-150): the matched pairs and every other residue of the same chains paired by
    sequence (superpose.pair_residues), so the deviation drawn covers the whole chains."""
    from . import superpose
    out, have_r, have_m = list(pairs), {a for a, _ in pairs}, {b for _, b in pairs}
    for a, b in dict.fromkeys((x[0], y[0]) for x, y in pairs):
        kr, sr, _ = superpose.residues(mr, superpose.rows_of(mr, a))
        km, sm, _ = superpose.residues(mm, superpose.rows_of(mm, b))
        for i, j in superpose.pair_residues(sr, sm):
            if kr[i] not in have_r and km[j] not in have_m:
                out.append((kr[i], km[j]))
                have_r.add(kr[i])
                have_m.add(km[j])
    notes.append("fitted on the residues named; the deviation and lDDT cover their whole chains")
    return out


def _metric(name, value, unit="", by="", digits=3):
    v = None if value is None or (isinstance(value, float) and not math.isfinite(value)) else float(value)
    if v is not None:
        v = float(f"{v:.3g}") if digits == "g" else round(v, digits)
    return dict(name=name, value=v, unit=unit, normalised_by=by)


def _pairs_values(pairs, cr, cm, R, t) -> dict:
    """Per-residue values of matched (ref key, mob key) pairs: deviation (A) after R, t and lDDT-CA, on both models."""
    ok = [(a, b) for a, b in pairs if a in cr and b in cm]
    if not ok:
        return dict(ref=dict(keys=[], deviation=[], lddt=[]), mob=dict(keys=[], deviation=[], lddt=[]), lddt=None)
    P = np.array([cr[a] for a, _ in ok])
    Q = np.array([cm[b] for _, b in ok])
    d = np.linalg.norm(P - (Q @ np.asarray(R).T + np.asarray(t)), axis=1)
    per, pooled = lddt_per_residue(P, Q)
    rd = [round(float(x), 3) for x in d]
    rl = [None if x is None else round(x, 4) for x in per]
    return dict(ref=dict(keys=[list(a) for a, _ in ok], deviation=rd, lddt=rl),
                mob=dict(keys=[list(b) for _, b in ok], deviation=rd, lddt=rl), lddt=pooled)


def _has_copies(chains: dict) -> bool:
    """Whether two chains of {name: (keys, sequence, xyz)} look like copies of one chain: half or more of their 5-residue
    words shared (a quick test before pairing chains by their fit)."""
    words = [{q[k:k + 5] for k in range(len(q) - 4)} for _, q, _ in chains.values()]
    for i in range(len(words)):
        for j in range(i + 1, len(words)):
            a, b = words[i], words[j]
            if a and b and len(a & b) >= 0.5 * min(len(a), len(b)):
                return True
    return False


def _core_by(c: dict) -> str:
    """What a core fit's RMSD is over (superpose.match_chains)."""
    return (f"{c['n']} of {c['n_pairs']} sequence-paired Cα pairs in the core of an iterative least-squares fit (pairs "
            f"farther than max(2 Å, 1.5 × RMSD) left out); {c['rmsd_all']:.3f} Å over all {c['n_pairs']} pairs")


def _chain_rmsd(pairs, pv, a: str, b: str):
    """RMSD of the deviations drawn (pv: _pairs_values) over the residue pairs of reference chain a and mobile chain b."""
    dev = dict(zip((tuple(k) for k in pv["ref"]["keys"]), pv["ref"]["deviation"]))
    d = [dev[x] for x, y in pairs if x[0] == a and y[0] == b and x in dev]
    return round(float(np.sqrt(np.mean(np.square(d)))), 3) if d else None


def _with_pdb_align(ref_path, mob_path, opts, mr, mm, log) -> dict:
    import pdb_align
    mode = opts.get("mode", "auto")
    al = pdb_align.PDBAligner()
    al.add_reference(ref_path, chains=opts.get("ref_chains"))
    al.add_mobile(mob_path, chains=opts.get("mob_chains"))
    res = al.align(mode=MODES[mode])
    notes = []
    res, core = _repaired(al, res, opts, mr, mm, notes)
    s = res.summary_stats()
    R0, t0 = np.asarray(res.rotation_matrix, float), np.asarray(res.translation_vector, float)
    if core is not None:                                 # (copies re-paired: moved by their core fit)
        R0, t0 = np.asarray(core["R"], float), np.asarray(core["t"], float)
    domains, domain_fits = [], []
    R, t = R0, t0
    if res.domains:
        # flexible: the mobile moved by its largest domain's fit (the domains' fits are on the first fit's frame)
        for d in res.domains:
            domains.append(dict(id=int(d.domain_id) + 1, chain=str(d.chain_id), start=int(d.residue_start),
                                end=int(d.residue_end), n=int(d.n_residues), rmsd=round(float(d.rmsd), 3)))
            Rd_, td_ = np.asarray(d.rotation, float), np.asarray(d.translation, float)    # (each domain's own move,
            domain_fits.append([(Rd_ @ R0).tolist(), (Rd_ @ t0 + td_).tolist()])         # mobile -> reference: Exemplar)
        big = max(res.domains, key=lambda d: d.n_residues)
        Rd, td = np.asarray(big.rotation, float), np.asarray(big.translation, float)
        R, t = Rd @ R0, Rd @ t0 + td
        notes.append(f"flexible: {len(domains)} rigid domains; the model is moved by the fit of domain "
                     f"{int(big.domain_id) + 1} ({big.n_residues} residues, the largest)")
    elif mode == "flexible":
        notes.append("flexible: no hinge found - one rigid fit")
    ref_df, mob_df = res.get_rmsd_df(on="reference"), res.get_rmsd_df(on="mobile")
    pairs = [(_label_key(a), _label_key(b)) for a, b in zip(ref_df["Residue"], mob_df["Residue"])]
    ranged = any(":" in x for x in (opts.get("ref_chains") or []) + (opts.get("mob_chains") or []))
    (cr, lr), (cm, lm) = _ca(mr, None if ranged else opts.get("ref_chains"), True), \
        _ca(mm, None if ranged else opts.get("mob_chains"), True)
    pv = _pairs_values(_whole_chains(pairs, mr, mm, notes) if ranged else pairs, cr, cm, R, t)
    if domains:                                          # (each matched residue's domain, both models)
        dom_of = {}
        for dm in domains:
            for (c, n) in (tuple(k) for k in pv["ref"]["keys"]):
                try:
                    v = int("".join(ch for ch in n if ch.isdigit() or ch == "-"))
                except ValueError:
                    continue
                if c == dm["chain"] and dm["start"] <= v <= dm["end"]:
                    dom_of[(c, n)] = dm["id"]
        pv["ref"]["domain"] = [dom_of.get(tuple(k)) for k in pv["ref"]["keys"]]
        pv["mob"]["domain"] = list(pv["ref"]["domain"])
    multi = s.get("tm_scope") == "complex"
    L = s.get("tm_normalization_length")
    n_al = s.get("n_aligned")
    metrics = [
        _metric("RMSD", res.rmsd, "Å", ("the per-domain fits combined in quadrature over their residues" if domains else
                                        f"{n_al} matched Cα pairs after the least-squares fit"), 3)
        if core is None else _metric("RMSD", core["rmsd"], "Å", _core_by(core), 3),
        _metric("TM-score", s.get("tm_score"), "", f"the reference length, L = {L} residues"
                + (" (the whole complex: per-chain values below)" if multi else "") + "; TM-optimal superposition", 4),
        _metric("GDT_TS", s.get("gdt_ts"), "", f"the reference selection's {L} residues (unaligned residues count as "
                "failures); one superposition" + (" (pdb_align's fit of every chain pair, not the core fit drawn)"
                                                  if core is not None else ""), 2),
        _metric("lDDT-Cα", s.get("lddt_ca"), "", f"the {n_al} matched residues (15 Å radius, 0.5 / 1 / 2 / 4 Å; "
                "superposition-free) - read with the coverage", 4),
        _metric("Coverage", s.get("coverage_pct"), "%", f"matched residues / the reference's {L} residues", 1),
        _metric("TM p-value", s.get("tm_pvalue"), "", "Xu & Zhang 2010 (unrelated structures score lower)", "g")]
    mapping = []
    per_chain = {}
    try:
        for r in res.per_chain.to_dict(orient="records"):
            per_chain[(str(r["chain_ref"]), str(r["chain_mob"]))] = r
    except Exception:                                  # noqa: BLE001 - no per-chain table
        pass
    tmc = s.get("tm_score_per_chain") or {}
    for p in s.get("chain_mapping") or []:
        pc = per_chain.get((str(p["ref"]), str(p["mob"]))) or {}
        if core is not None:                             # (the per-chain RMSD after the move drawn)
            pc = dict(pc, rmsd=_chain_rmsd(pairs, pv, str(p["ref"]), str(p["mob"])))
        mapping.append(dict(ref=str(p["ref"]), mob=str(p["mob"]), identity=p.get("identity"),
                            n=pc.get("n_residues"), rmsd=None if pc.get("rmsd") is None else round(float(pc["rmsd"]), 3),
                            tm=None if tmc.get(str(p["ref"])) is None else round(tmc[str(p["ref"])], 4)))
    if not mapping:                                      # (one chain each, or one chosen: the residues' own chains)
        dev = dict(zip((tuple(k) for k in pv["ref"]["keys"]), pv["ref"]["deviation"]))
        for (a, b) in dict.fromkeys((k[0][0], k[1][0]) for k in pairs):
            pp = [(x, y) for x, y in pairs if x[0] == a and y[0] == b]
            same = sum(1 for x, y in pp if x in lr and lr.get(x) == lm.get(y))
            d = [dev[x] for x, _ in pp if x in dev]
            mapping.append(dict(ref=a, mob=b, identity=round(100.0 * same / max(1, len(pp)), 1), n=len(pp),
                                rmsd=round(float(np.sqrt(np.mean(np.square(d)))), 3) if d else None,
                                tm=None if tmc.get(a) is None else round(tmc[a], 4)))
    notes += list(s.get("chain_mapping_warnings") or []) + list(s.get("candidate_failures") or [])
    q = res.quality
    out = dict(transform=as_list(R, t), metrics=metrics, chain_mapping=mapping, domains=domains, domain_fits=domain_fits,
               method=str(s.get("method") or ""), strategy=str(s.get("strategy") or ""), reason=str(s.get("reason") or ""),
               verdict=str(getattr(q, "verdict", "") or ""), quality=str(getattr(q, "band", "") or ""),
               warnings=[str(w) for w in (getattr(q, "warnings", None) or [])], notes=notes,
               per_residue=dict(ref=pv["ref"], mob=pv["mob"]), interface=None, cdr=None)
    out["interface"] = _interface(ref_path, mob_path, opts, mr, mapping, notes)
    out["cdr"] = _cdr(ref_path, mob_path, opts, notes)
    return out


def _repaired(al, res, opts, mr, mm, notes):
    """(result, core): pdb_align's result and None, or - when it paired copies of one chain crosswise - its multi-chain
    result built again on superpose.match_chains' pairing (strategy global: every chain pair in its metrics) and that
    pairing's iterative core fit {R, t, rmsd, n, n_pairs, rmsd_all}, by which the mobile is moved. pdb_align pairs chains
    by sequence identity and breaks ties by chain centroids, which cannot tell the copies of a symmetric complex apart (a
    homotrimer's three centroids fit in every order), and may then fit one chain pair alone (its local strategy);
    match_chains tries the pairings and judges each by the C-alpha core fit. Only mode auto with several chains on both
    sides (pdb_align's multi-chain path) and whole chains."""
    if opts.get("mode", "auto") != "auto" or any(":" in x for x in (opts.get("ref_chains") or []) + (opts.get("mob_chains") or [])):
        return res, None
    rsel = opts.get("ref_chains") or _protein_chains(mr)
    msel = opts.get("mob_chains") or _protein_chains(mm)
    if len(rsel) < 2 or len(msel) < 2:
        return res, None
    from . import superpose
    theirs = [(str(p["ref"]), str(p["mob"])) for p in (res.summary_stats().get("chain_mapping") or [])]
    try:
        rr, mr_ = _chain_residues(mr, rsel), _chain_residues(mm, msel)
        if not (_has_copies(rr) or _has_copies(mr_)):     # (no copies of a chain: nothing pdb_align could cross)
            return res, None
        ours = superpose.match_chains(rr, mr_)
    except Exception:                                   # noqa: BLE001 - the check is an addition: pdb_align's result stays
        return res, None
    plan = [(a, b) for a, b, _ in ours["plan"]]
    # re-paired when copies were told apart by the fit and pdb_align paired them otherwise (or fitted one pair alone,
    # its local strategy), never when that would drop a reference chain pdb_align matched
    if not ours["tied"] or len(plan) < 2 or not theirs or set(theirs) == set(plan) or len(plan) < len(theirs) \
            or not {a for a, _ in theirs} <= {a for a, _ in plan}:
        return res, None
    try:
        from pdb_align.chains import ChainMapping, align_multichain
        ref_chs = al.chains_ref or list(al.ref_seqs.keys())
        mob_chs = al.chains_mob or list(al.mob_seqs.keys())
        ref_sel, mob_sel = al._build_selections(ref_chs, mob_chs, 0.0, 0.0)
        used_r, used_m = {a for a, _ in plan}, {b for _, b in plan}
        mapping = ChainMapping(pairs=[(a, b, float(i), float(i)) for a, b, i in ours["plan"]],
                               unmatched_ref=[c for c in ref_sel.chain_order if c not in used_r],
                               unmatched_mob=[c for c in mob_sel.chain_order if c not in used_m], refined=True)
        try:                                            # (pdb_align's own notes on a mapping: weak identity, leftovers)
            from pdb_align.chains import _mapping_warnings
            mapping.warnings = _mapping_warnings(mapping, {c: al.ref_seqs[c] for c in ref_sel.chain_order if c in al.ref_seqs},
                                                 {c: al.mob_seqs[c] for c in mob_sel.chain_order if c in al.mob_seqs})
        except Exception:                               # noqa: BLE001 - without them the mapping stands
            pass
        subs = lambda sel: {c: sel.sub([i for i, r in enumerate(sel.residues) if r.chain_id == c])     # noqa: E731
                            for c in sel.chain_order}
        mc = align_multichain(al.ref_struct, al.mob_struct, mapping, strategy="global", atoms="CA",
                              ref_selections=subs(ref_sel), mob_selections=subs(mob_sel))
        out = al._multichain_to_result(mc, ref_sel, mob_sel)
    except Exception as e:                              # noqa: BLE001 - pdb_align's own pairing stays, and the note says why
        notes.append(f"copies of the same chain may be paired crosswise ({', '.join(f'{a}-{b}' for a, b in theirs)}); "
                     f"pairing them by the fit failed: {e}")
        return res, None
    notes.append(f"copies of the same chain were paired by the fit ({ours['tried']} pairings tried; pdb_align paired "
                 + ", ".join(f"{a}-{b}" for a, b in theirs) + "); the model is moved by the core fit of every chain pair")
    return out, dict(R=ours["R"], t=ours["t"], rmsd=ours["rmsd"], n=ours["n"], n_pairs=ours["n_pairs"],
                     rmsd_all=ours["rmsd_all"])


def _protein_chains(m) -> list:
    from .modelgeom import AA
    ch, rn = np.asarray(m.chain).astype(str), np.asarray(m.resname).astype(str)
    return list(dict.fromkeys(ch[np.isin(rn, AA)].tolist()))


def _interface(ref_path, mob_path, opts, mr, mapping, notes):
    """DockQ (pdb_align.compute_dockq) of the receptor / ligand chains given, else of a two-chain reference whose chains
    are both matched; epitope / paratope metrics with antibody + antigen."""
    from pdb_align import compute_dockq, evaluate_antibody_complex
    rec, lig = opts.get("receptor"), opts.get("ligand")
    ab, ag = opts.get("antibody"), opts.get("antigen")
    auto = False
    if ab and ag:
        rec, lig = ab, ag
    if not (rec and lig):
        pc = _protein_chains(mr)
        mapped = {p["ref"] for p in mapping}
        if len(pc) == 2 and set(pc) <= mapped:
            rec, lig, auto = [pc[0]], [pc[1]], True
        elif len(mapped) > 2:
            notes.append("DockQ: name the two sides (receptor A,B ligand C) for a complex of more than two chains")
            return None
        else:
            return None
    try:
        if ab and ag:
            r = evaluate_antibody_complex(ref_path, mob_path, ab, ag)
            dq, ep, pa = r.dockq, r.epitope.to_dict(), r.paratope.to_dict()
        else:
            dq, ep, pa = compute_dockq(ref_path, mob_path, rec, lig), None, None
    except (ValueError, RuntimeError, KeyError) as e:
        if not auto:
            notes.append(f"DockQ: {e}")
        return None
    d = dq.to_dict()
    out = dict(receptor=list(rec), ligand=list(lig), auto=auto, dockq=d.get("dockq"), capri=d.get("capri"),
               fnat=d.get("fnat"), fnonnat=d.get("fnonnat"), irmsd=d.get("irmsd"), lrmsd=d.get("lrmsd"),
               n_native_contacts=d.get("n_native_contacts"),
               definitions="DockQ (Basu & Wallner 2016): fnat = native interface contacts (heavy atoms < 5 Å) kept; "
                           "iRMSD = backbone RMSD of the 10 Å native interface; LRMSD = ligand backbone RMSD after "
                           "the receptor's fit")
    if ep is not None:
        out["epitope"] = {k: ep[k] for k in ("precision", "recall", "f1", "n_native", "n_model")}
        out["paratope"] = {k: pa[k] for k in ("precision", "recall", "f1", "n_native", "n_model")}
    return out


def _cdr(ref_path, mob_path, opts, notes):
    ab = opts.get("antibody")
    if not ab:
        return None
    e = engine()
    if not e["cdr"]:
        notes.append(e["note"])
        return None
    from pdb_align import cdr_rmsd
    try:
        r = cdr_rmsd(ref_path, mob_path, ab)
    except (ValueError, RuntimeError) as x:
        notes.append(f"CDR RMSD: {x}")
        return None
    d = r.to_dict()
    return dict(cdr_rmsd=d["cdr_rmsd"], n=d["cdr_n_residues"], framework_rmsd=d["framework_rmsd"],
                chain_types=d["chain_types"], definitions="IMGT CDRs (ANARCI); backbone RMSD of each CDR after the "
                                                          "framework's superposition")


def _chain_residues(m, sels) -> dict:
    """{selection: superpose.residues of it} for chain selections ('A', 'A:10-150'); whole chains read in one pass."""
    from . import superpose
    if any(":" in s for s in sels):
        return {s: superpose.residues(m, superpose.rows_of(m, s)) for s in sels}
    ch = np.asarray(m.chain).astype(str)
    keys, seq, X = superpose.residues(m, np.flatnonzero(np.isin(ch, list(sels))))
    by = np.array([k[0] for k in keys])
    out = {}
    for s in sels:
        i = np.flatnonzero(by == s)
        out[s] = ([keys[k] for k in i], "".join(seq[k] for k in i), X[i].reshape(-1, 3))
    return out


def _with_superpose(opts, mr, mm, fallback: bool = False) -> dict:
    """Without pdb_align (or fallback: a selection it cannot read): chains paired by sequence - as named, else by
    superpose.match_chains (copies of one chain, as in a homotrimer, told apart by trying their pairings and keeping
    the lowest core RMSD) - and one iterative least-squares fit on the matched core: RMSD only."""
    from . import superpose
    if opts.get("mode", "auto") not in ("auto", "sequence"):
        if fallback:
            raise ValueError(f"mode {opts['mode']}: pdb_align does not read a residue range with a negative number; "
                             "with such a range the alignment is sequence-guided (mode auto or sequence)")
        raise ValueError(f"mode {opts['mode']}: needs pdb_align, which is not installed (install Celeris again to get "
                         "it); without it the alignment is sequence-guided")
    rsel = opts.get("ref_chains") or _protein_chains(mr)
    msel = opts.get("mob_chains") or _protein_chains(mm)
    rr, mr_ = _chain_residues(mr, rsel), _chain_residues(mm, msel)
    given = list(zip(rsel, msel)) if opts.get("ref_chains") and opts.get("mob_chains") and len(rsel) == len(msel) else None
    mc = superpose.match_chains(rr, mr_, plan=given)
    pairs = mc["pairs"]
    cr = {k: X for s in rsel for k, X in zip(rr[s][0], rr[s][2])}
    cm = {k: X for s in msel for k, X in zip(mr_[s][0], mr_[s][2])}
    R, t = mc["R"], mc["t"]
    pv = _pairs_values(pairs, cr, cm, R, t)
    mapping, dist = [], np.asarray(mc["dist"])
    for (a, b, ident), (lo, hi) in zip(mc["plan"], mc["groups"]):
        d = dist[lo:hi]                                  # (this selection pair's residues after the fit drawn)
        mapping.append(dict(ref=a, mob=b, identity=ident, n=int(hi - lo),
                            rmsd=round(float(np.sqrt(np.mean(d ** 2))), 3) if hi > lo else None, tm=None))
    eng = engine(fallback)
    notes = [eng["note"]]
    if mc["tied"]:
        notes.append(f"copies of the same chain were paired by the fit: {mc['tried']} pairings tried, the best-fitting "
                     "one kept")
    return dict(transform=as_list(R, t), chain_mapping=mapping, domains=[], method="Sequence-guided (superpose.py)",
                strategy="global", reason="", verdict="", quality="", warnings=[], notes=notes,
                metrics=[_metric("RMSD", mc["rmsd"], "Å", _core_by(mc))],
                per_residue=dict(ref=pv["ref"], mob=pv["mob"]), interface=None, cdr=None)


# ---------------------------------------------------------------------------------------------- in a scene
def scene_comparisons(sp: dict, mpaths: dict, models: dict, warnings: list, log=None) -> list:
    """Every comparison of a normalised scene computed (cached): its result with the mobile's transform as the scene
    draws it (the reference's own transform composed), or {error}."""
    out = []
    for c in sp.get("comparisons") or []:
        a, b = c["ref"], c["mob"]
        if a not in mpaths or b not in mpaths:
            warnings.append(f"comparison #{a + 1} - #{b + 1}: both must be models")
            continue
        opts = {k: c[k] for k in ("ref_chains", "mob_chains", "mode", "receptor", "ligand", "antibody", "antigen") if k in c}
        try:
            r = compare(mpaths[a], mpaths[b], opts, log=log, states=_states_of(sp, mpaths, a, b))
        except Exception as e:                          # noqa: BLE001 - pdb_align's own errors: said, the scene drawn
            warnings.append(f"align #{b + 1} to #{a + 1}: {e}")
            out.append(dict(c, error=str(e)))
            continue
        scene_T = compose(sp["objects"][a].get("transform") or IDENTITY, r["transform"])
        out.append(dict(c, result={k: v for k, v in r.items() if k != "per_residue"}, scene_transform=scene_T,
                        moved=np.allclose(sp["objects"][b].get("transform") or IDENTITY, scene_T, atol=1e-3)))
    return out


def _states_of(sp: dict, mpaths: dict, a: int, b: int) -> tuple:
    """The shown states of objects a and b (multi-model files; 'all' compares state 1)."""
    from . import studio
    one = lambda k: studio.state_of(sp["objects"][k], studio.n_states(mpaths[k]))     # noqa: E731
    return tuple(x if isinstance(x, int) else 1 for x in (one(a), one(b)))


def _cache_lookup(c: dict, mpaths: dict, sp: dict | None = None):
    """The full result (per-residue values too) of a scene's comparison (compare's cache), None when it fails."""
    opts = {k: c[k] for k in ("ref_chains", "mob_chains", "mode", "receptor", "ligand", "antibody", "antigen") if k in c}
    try:
        return compare(mpaths[c["ref"]], mpaths[c["mob"]], opts,
                       states=_states_of(sp, mpaths, c["ref"], c["mob"]) if sp else (1, 1))
    except Exception:                                   # noqa: BLE001 - said by scene_comparisons
        return None


def align_objects(prj, spec, ref: int, mob: int, opts: dict | None = None, log=None) -> dict:
    """POST /api/project/studio/align: the mobile object superposed on the reference object as the scene shows it ->
    the result (per-residue values included) and the transform to give the mobile object (scene frame)."""
    from . import studio, viewspec
    sp = viewspec.normalize(spec)
    objs = sp["objects"]
    for k, w in ((ref, "reference"), (mob, "mobile")):
        if not isinstance(k, int) or isinstance(k, bool) or not 0 <= k < len(objs) or objs[k]["type"] != "model":
            raise ValueError(f"the {w} (#{k + 1 if isinstance(k, int) else k}) is not a model of the scene")
    if ref == mob:
        raise ValueError("align a model to another one, not to itself")
    errs = []
    c = check_comparisons([dict(opts or {}, ref=ref, mob=mob)], len(objs), errs)
    if errs or not c:
        raise ValueError("; ".join(errs) or "nothing to align")
    c = c[0]
    pr, _ = studio.model_path(prj, objs[ref]["source"])
    pm, _ = studio.model_path(prj, objs[mob]["source"])
    o = {k: c[k] for k in ("ref_chains", "mob_chains", "mode", "receptor", "ligand", "antibody", "antigen") if k in c}
    r = compare(pr, pm, o, log=log, states=_states_of({"objects": objs}, {ref: pr, mob: pm}, ref, mob))
    return dict(r, comparison=c, scene_transform=compose(objs[ref].get("transform") or IDENTITY, r["transform"]))


# ---------------------------------------------------------------------------------------------- routes
def add_routes(r, task, bad, gz) -> None:
    """studio_api.router's routes of alignments and attributes (read-only: nothing is written into the project)."""
    from fastapi import Body

    @r.get("/api/project/studio/align/engine")
    def studio_align_engine():
        """Which alignment engine the Studio uses (pdb_align when installed, else superpose.py: RMSD only)."""
        return engine()

    @r.post("/api/project/studio/align")
    async def studio_align(body: dict = Body(...)):
        """{spec, ref, mob (object numbers, 0-based), opts {ref_chains, mob_chains, mode, receptor, ligand, antibody,
        antigen}}: the mobile superposed on the reference -> metrics, chain mapping, per-residue values and the mobile's
        transform in the scene (scene_transform)."""
        return await task("align", body, "aligning the models",
                          bad(lambda prj: gz(align_objects(prj, body.get("spec") or {}, body.get("ref"), body.get("mob"),
                                                           body.get("opts") or {}))))

    @r.post("/api/project/studio/attribute/parse")
    async def studio_attribute_parse(body: dict = Body(...)):
        """{text, filename, name}: an attribute file (CSV chain, residue, value or defattr-like) -> {name, rows,
        notes} for a scene's `attributes` (the page keeps them in the scene: nothing is saved)."""
        from . import studio_attr
        return await task("attribute", {"n": len(str(body.get("text") or "")), "f": body.get("filename"),
                                        "h": hash(str(body.get("text") or ""))}, "reading the attribute file",
                          bad(lambda prj: studio_attr.parse(str(body.get("text") or ""), str(body.get("filename") or ""),
                                                            str(body.get("name") or ""))))
