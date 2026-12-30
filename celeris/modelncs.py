# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""NCS on the Refine model page's Edit tab (modelzone.ZoneEngine): copies of a chain found by sequence, their
superpositions (the page draws the other copies over the chain being looked at, as ghosts), and NCS
propagation - a residue range edited in one copy put onto the same residues of the others, then refined there.

    ncs = find(eng)                               # groups of chains with the same sequence, residue columns, operators
    z, x0, note = propagate_start(eng, residues, targets)   # a live refinement's zone and start (modelzone.live_start)

Copies are strict (two different antibodies share most of their framework and constant sequence, and their light or heavy
chains superpose within 1 A: a loose identity rule made one group of them). Two protein / nucleic chains are copies when
  - their residues pair by number (>= MIN_COVER of the shorter chain) or else by a global alignment of the one-letter
    sequences (`align`: Needleman-Wunsch, numpy rows), and the paired residues are >= MIN_IDENT the same;
  - no stretch differs: no WINDOW consecutive alignment columns hold WINDOW_MAX or more differences (a different residue,
    or a residue the other chain lacks inside the aligned part) - a different antibody's CDRs are such stretches, a point
    mutant or a few changed residues spread along the chain are not;
  - their structures agree residue by residue: >= MIN_LOCAL of the paired residues lie in a run of LOCAL_N C-alphas that
    superposes within LOCAL_RMSD (local windows: a Fab elbow or an IgG's Fc arrangement does not split copies; 1HZH's
    two heavy chains are 19.5 A apart overall, 0.4 A locally).
Each group keeps per member its identity, coverage, differences, worst stretch and local agreement against the group's
first chain (`members`), and chains that were close but not copies with the reason (`near`), for the page. The user can
split and join groups by hand (`ncs_set`: the edit folder's ncs_groups.json, groups given as chain lists; chains not
named there are grouped automatically). Each group's columns are the first chain's residues; operators map copy Y onto
copy X by the C-alphas of their shared columns (Kabsch), x_X = R x_Y + t.

Measured (scripts/ncs_eval.py; tests/test_modelncs_strict.py on synthetic copies): 1HZH (IgG b12: heavy H, K; light
L, M) with 1N8Z's Herceptin Fab (light P, heavy Q; the same IgG1 / kappa constant domains) placed beside it: {H, K}
(identity 1.00, local 0.97, 19.5 A apart overall), {L, M}, P and Q alone (P vs L: identity 0.78, 8 differences in 10
residues at 24-32, CDR-L1); a third Herceptin heavy chain with residues 99-103 of CDR-H3 changed: identity 0.977, alone
("5 differences in 10 residues"); one with a point mutation: with Q. 6CVM {A, B, C, D}, 6KFH {A - H}, a two-partner complex {B, C} as
before. A lab model with two antibodies bound: copies paired correctly; the other heavy chain (identity 0.52) and the
other light chain (identity 0.89, 3 differences in residues 1-10) alone - a rule of >= 0.9 the same by number, or
difflib's matching blocks over 0.7 of the shorter chain, joins that light chain to a group.

Propagation: for each other copy, FLANK residues either side of the source range (main-chain atoms N, CA, C, O present
in both; the range too when the flanks give fewer than MIN_FIT atoms) superposed onto that copy (a local fit, so a copy
that sits a little differently overall still gets the right local conformation), then every atom of each source residue
put on the copy's atom of the same name (a different residue type there: main chain and CB only). The copies' ranges, one residue more either side, are then refined together
(live: the page shows them settle, Accept keeps it as one edit, Undo takes it back).
"""
from __future__ import annotations

import json
import os

import numpy as np
from . import pathmap

MIN_IDENT, MIN_COVER = 0.95, 0.7    # copies: paired residues this much the same, covering this share of the shorter chain
WINDOW, WINDOW_MAX = 10, 3          # ... and no WINDOW alignment columns with WINDOW_MAX or more differences (a CDR's)
LOCAL_N, LOCAL_RMSD, MIN_LOCAL = 7, 1.5, 0.6   # ... and this share of paired residues in a LOCAL_N-C-alpha run within LOCAL_RMSD
NEAR_IDENT, NEAR_LEN = 0.5, 0.7     # chains this similar (and lengths within this ratio) but not copies: listed with the
                                    # reason, the page's Join (unrelated sequences align to ~0.5 identity;
                                    # a large chain and its small partner 0.63
                                    # at a length ratio of 0.28)
USER_FILE = "ncs_groups.json"       # the user's own groups (edit folder)
FLANK = 3
MIN_FIT = 12                    # main-chain atoms of the flanks needed for their fit alone
MAIN = ("N", "CA", "C", "O")


def kabsch(P: np.ndarray, Q: np.ndarray):
    """R, t minimising |R P + t - Q| (rows are points); and the rmsd."""
    P, Q = np.asarray(P, np.float64), np.asarray(Q, np.float64)
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    t = qc - R @ pc
    rmsd = float(np.sqrt(np.mean(np.sum((P @ R.T + t - Q) ** 2, axis=1)))) if len(P) else 0.0
    return R, t, rmsd


def _ca_table(eng) -> np.ndarray:
    """The C-alpha (protein) or P (nucleic) atom of every residue (-1: none), once per topology."""
    from . import modelgeom as mg
    C = getattr(eng, "_ncs_ca", None)
    if C is not None and C[0] == eng.topo:
        return C[1], C[2]
    rr = mg.residues(eng.model)
    nm = eng.model.name.astype(str)
    a = np.flatnonzero(np.isin(nm, ("CA", "P")))
    r = rr["atom_res"][a]
    ok = ((nm[a] == "CA") & (rr["kind"][r] == "protein")) | ((nm[a] == "P") & (rr["kind"][r] == "nucleic"))
    ca = np.full(len(rr["start"]), -1, np.int64)
    ca[r[ok][::-1]] = a[ok][::-1]                    # (the first such atom of a residue: assignments in reverse)
    eng._ncs_ca = (eng.topo, ca, rr)
    return ca, rr


def _chains(eng) -> dict:
    """Polymer chains: residue indices, numbers, names, CA (or P) atom per residue (-1: none)."""
    ca, rr = _ca_table(eng)
    out = {}
    for r in range(len(rr["start"])):
        if rr["kind"][r] not in ("protein", "nucleic"):
            continue
        c = out.setdefault(str(rr["chain"][r]), dict(res=[], num=[], name=[], ca=[]))
        c["res"].append(r), c["num"].append(str(rr["num"][r])), c["name"].append(str(rr["name"][r])), c["ca"].append(int(ca[r]))
    return out


def _one(names) -> str:
    from . import modelgeom as mg
    return "".join(mg.ONE.get(mg.AA_EXTRA.get(n, n), "X") if len(n) == 3 else (n[-1] if n else "X") for n in names)


def align(sa: str, sb: str, match_s: int = 2, mismatch: int = -1, gap: int = -2) -> list:
    """Global alignment (Needleman-Wunsch, linear gaps) of two one-letter sequences: the aligned pairs (i, j)."""
    n, m = len(sa), len(sb)
    if not n or not m:
        return []
    A = np.frombuffer(sa.encode("latin-1", "replace"), np.uint8)
    B = np.frombuffer(sb.encode("latin-1", "replace"), np.uint8)
    S = np.where(A[:, None] == B[None, :], match_s, mismatch).astype(np.int32)
    H = np.zeros((n + 1, m + 1), np.int32)
    H[0] = gap * np.arange(m + 1)
    H[:, 0] = gap * np.arange(n + 1)
    jj = np.arange(m + 1, dtype=np.int64)
    for i in range(1, n + 1):
        T = np.empty(m + 1, np.int64)
        T[0] = H[i, 0]
        T[1:] = np.maximum(H[i - 1, :-1] + S[i - 1], H[i - 1, 1:] + gap)
        H[i] = gap * jj + np.maximum.accumulate(T - gap * jj)          # (the row's horizontal gaps: a running max)
    i, j, out = n, m, []
    while i > 0 and j > 0:
        if H[i, j] == H[i - 1, j - 1] + S[i - 1, j - 1]:
            out.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif H[i, j] == H[i - 1, j] + gap:
            i -= 1
        else:
            j -= 1
    return out[::-1]


def _local_agreement(P: np.ndarray, Q: np.ndarray, ok_run: np.ndarray) -> float:
    """Share of paired residues in at least one run of LOCAL_N consecutive pairs (ok_run: pair k and k+1 neighbours in
    both chains) whose C-alphas superpose within LOCAL_RMSD."""
    k = len(P)
    if k < LOCAL_N:
        return 1.0 if k and kabsch(P, Q)[2] <= LOCAL_RMSD else 0.0
    W = np.lib.stride_tricks.sliding_window_view(np.arange(k), LOCAL_N)
    run = np.lib.stride_tricks.sliding_window_view(ok_run[:k - 1], LOCAL_N - 1).all(1) if k > 1 else np.zeros(0, bool)
    Pw, Qw = P[W], Q[W]                                          # (windows, n, 3)
    Pc, Qc = Pw - Pw.mean(1, keepdims=True), Qw - Qw.mean(1, keepdims=True)
    Hm = np.einsum("wni,wnj->wij", Pc, Qc)
    U, _S, Vt = np.linalg.svd(Hm)
    d = np.sign(np.linalg.det(np.einsum("wij,wjk->wik", np.transpose(Vt, (0, 2, 1)), np.transpose(U, (0, 2, 1)))))
    d[d == 0] = 1.0
    D = np.zeros((len(W), 3, 3))
    D[:, 0, 0] = D[:, 1, 1] = 1.0
    D[:, 2, 2] = d
    R = np.einsum("wji,wjk,wlk->wil", Vt, D, U)                  # R = V D U^T per window
    r = np.sqrt(((np.einsum("wij,wnj->wni", R, Pc) - Qc) ** 2).sum(2).mean(1))
    good = np.zeros(k, bool)
    for w in np.flatnonzero((r <= LOCAL_RMSD) & run):
        good[W[w]] = True
    return float(good.mean())


NEXT_CA, NEXT_P = 4.5, 8.0          # consecutive residues: their C-alphas (3.8 A) / a nucleic acid's P atoms (5.5 - 7.5 A)
                                    # this close


def _step(c: dict) -> float:
    """The largest distance between the C-alphas (P atoms: a chain of nucleotides) of two consecutive residues of chain c."""
    from . import modelgeom as mg
    nuc = sum(n in mg.NUCLEIC for n in c["name"])
    return NEXT_P if 2 * nuc > len(c["name"]) else NEXT_CA


def compare(a: dict, b: dict, x: np.ndarray | None = None, force: bool = False) -> dict:
    """Two chains: pairs (position in a, position in b), identity, coverage, differences, the worst stretch, local
    structural agreement, copy (bool) and why not."""
    short = min(len(a["num"]), len(b["num"]))
    out = dict(pairs=[], identity=0.0, coverage=0.0, differences=0, worst=0, worst_at=None, local=None, copy=False, why="")
    if short < 3:
        out["why"] = "too short"
        return out
    pos_b = {n: k for k, n in enumerate(b["num"])}
    pairs = [(k, pos_b[n]) for k, n in enumerate(a["num"]) if n in pos_b]
    by = "number"
    if not (pairs and len(pairs) >= MIN_COVER * short
            and sum(a["name"][i] == b["name"][j] for i, j in pairs) >= MIN_IDENT * len(pairs)):
        pairs, by = align(_one(a["name"]), _one(b["name"])), "alignment"
    if not pairs:
        out["why"] = "nothing aligned"
        return out
    same = np.array([a["name"][i] == b["name"][j] for i, j in pairs])
    # alignment columns from the first pair to the last: a pair (same / different) or a residue one chain lacks
    # (residues one copy has and the other lacks count as differences only when the other is continuous there - its
    # C-alphas either side 4.5 A apart or less: an insertion; a chain break there is residues left unmodelled)
    step_a, step_b = _step(a), _step(b)              # (a nucleic acid's P atoms: NEXT_P)

    def joined(c, p, q):
        if x is None:
            return True
        u, v = c["ca"][p], c["ca"][q]
        return u >= 0 and v >= 0 and float(np.linalg.norm(x[u] - x[v])) < (step_a if c is a else step_b)
    diff_cols, cols_at = [], []
    for k, (i, j) in enumerate(pairs):
        if k:
            pi, pj = pairs[k - 1]
            extra = (i - pi - 1 if joined(b, pj, j) else 0) + (j - pj - 1 if joined(a, pi, i) else 0)
            for _ in range(extra):
                diff_cols.append(1)
                cols_at.append(i)
        diff_cols.append(0 if same[k] else 1)
        cols_at.append(i)
    dc = np.asarray(diff_cols)
    if len(dc) >= WINDOW:
        win = np.convolve(dc, np.ones(WINDOW, int), "valid")
        w0 = int(np.argmax(win))
        worst, at = int(win[w0]), (cols_at[w0], cols_at[w0 + WINDOW - 1])
    else:
        worst, at = int(dc.sum()), (cols_at[0], cols_at[-1])
    out.update(pairs=pairs, by=by, identity=round(float(same.mean()), 4), coverage=round(len(pairs) / short, 4),
               differences=int(dc.sum()), worst=worst, worst_at=[a["num"][at[0]], a["num"][at[1]]])
    if x is not None:
        ia = np.array([a["ca"][i] for i, _ in pairs])
        ib = np.array([b["ca"][j] for _, j in pairs])
        ok = (ia >= 0) & (ib >= 0)
        if ok.sum() >= 3:
            # neighbours in both chains: consecutive in the sequences (pairs are positions in each chain's residue list)
            P, Q = x[ia[ok]], x[ib[ok]]
            sel = np.asarray(pairs)[ok]
            run = (np.diff(sel[:, 0]) == 1) & (np.diff(sel[:, 1]) == 1)
            run &= np.linalg.norm(np.diff(P, axis=0), axis=1) < step_a
            run &= np.linalg.norm(np.diff(Q, axis=0), axis=1) < step_b
            out["local"] = round(_local_agreement(P, Q, run), 4)
            out["rmsd"] = round(kabsch(P, Q)[2], 3)
    if force:
        out["copy"] = len(pairs) >= 3
        out["why"] = "" if out["copy"] else "nothing aligned"
        return out
    if out["coverage"] < MIN_COVER:
        out["why"] = f"only {out['coverage']:.0%} of the shorter chain aligned"
    elif worst >= WINDOW_MAX:                       # (named first: the differing stretch is what the page shows)
        out["why"] = f"{worst} differences in {WINDOW} residues ({out['worst_at'][0]}-{out['worst_at'][1]})"
        if out["identity"] < MIN_IDENT:
            out["why"] += f", {out['identity']:.0%} identical"
    elif out["identity"] < MIN_IDENT:
        out["why"] = f"{out['identity']:.0%} identical"
    elif out["local"] is not None and out["local"] < MIN_LOCAL:
        out["why"] = f"same sequence, other structure: {out['local']:.0%} of residues agree locally"
    else:
        out["copy"] = True
    return out


def _brief(c: dict) -> dict:
    return {k: c.get(k) for k in ("identity", "coverage", "differences", "worst", "worst_at", "local", "rmsd", "by", "why")}


def user_groups(eng) -> list:
    """The user's groups (lists of chains) from the edit folder's ncs_groups.json; [] when none."""
    g = getattr(eng, "ncs_user", None)
    if g is None:
        g = []
        d = getattr(eng, "edit_path", None)
        p = os.path.join(d, USER_FILE) if d else None
        if p and os.path.exists(p):
            try:
                with open(p, encoding="utf-8") as f:
                    g = [list(map(str, x)) for x in json.load(f).get("groups") or []]
            except (OSError, ValueError):
                g = []
        eng.ncs_user = g
    return g


def find(eng) -> dict:
    """Groups of copies: {groups: [{chains, cols: {chain: [residue index or -1 per column]}, ops: {"Y>X": (R, t, rmsd, n)},
    members: {chain: numbers vs the first}, near: [{chain, numbers, why}], user}], near: [...]}."""
    ch = _chains(eng)
    names = list(ch)
    groups = []
    if len(names) < 2:
        return dict(groups=[], topo=eng.topo, user=[])
    user = [[c for c in g if c in ch] for g in user_groups(eng)]
    fixed = {c for g in user for c in g}
    cache = {}

    def cmp(c, d, force=False):
        k = (c, d, force)
        if k not in cache:
            cache[k] = compare(ch[c], ch[d], eng.x, force=force)
        return cache[k]

    def group(mem: dict, is_user: bool):
        c = next(iter(mem))
        ncol = len(ch[c]["res"])
        cols = {}
        for d, p in mem.items():
            col = np.full(ncol, -1, np.int64)
            for k, kb in p:
                col[k] = ch[d]["res"][kb]
            cols[d] = col
        return dict(chains=list(mem), cols=cols, user=is_user, members={}, near=[])

    for g in user:                                   # the user's: every chain named joins its first (aligned regardless)
        if len(g) < 2:
            continue
        mem = {g[0]: [(k, k) for k in range(len(ch[g[0]]["res"]))]}
        info = {}
        for d in g[1:]:
            r = cmp(g[0], d, force=True)
            if r["copy"]:
                mem[d], info[d] = r["pairs"], _brief(r)
        if len(mem) > 1:
            G = group(mem, True)
            G["members"] = info
            groups.append(G)
    done = set(fixed)
    near_all = []
    auto = [c for c in names if c not in fixed]
    for i, c in enumerate(auto):
        if c in done:
            continue
        mem, info, near = {c: [(k, k) for k in range(len(ch[c]["res"]))]}, {}, []
        for d in auto[i + 1:]:
            if d in done:
                continue
            r = cmp(c, d)
            if r["copy"]:
                mem[d], info[d] = r["pairs"], _brief(r)
            elif (r["identity"] >= NEAR_IDENT and r["coverage"] >= 0.5
                  and min(len(ch[c]["num"]), len(ch[d]["num"])) >= NEAR_LEN * max(len(ch[c]["num"]), len(ch[d]["num"]))):
                near.append(dict(chain=d, of=c, **_brief(r)))
        near_all += near
        if len(mem) < 2:
            continue
        done |= set(mem)
        G = group(mem, False)
        G["members"], G["near"] = info, near
        groups.append(G)
    in_group = {c for g in groups for c in g["chains"]}
    for g in groups:                                 # a near miss listed once: under the group of the chain it nearly matched
        g["near"] = [x for x in near_all if x["of"] in g["chains"] and x["chain"] not in g["chains"]]
    lone = [x for x in near_all if x["of"] not in in_group]
    for g in groups:
        g["ops"] = {}
        for X in g["chains"]:
            for Y in g["chains"]:
                if X == Y:
                    continue
                a, b = _ca_of(eng, g["cols"][X]), _ca_of(eng, g["cols"][Y])
                ok = (a >= 0) & (b >= 0)
                if ok.sum() < 3:
                    continue
                R, t, rmsd = kabsch(eng.x[b[ok]], eng.x[a[ok]])
                g["ops"][f"{Y}>{X}"] = (R, t, rmsd, int(ok.sum()))
    return dict(groups=groups, topo=eng.topo, user=user, near=lone)


def set_user(eng, groups) -> list:
    """The user's groups (lists of chain ids; [] = automatic again) written to the edit folder; the NCS found again."""
    ch = _chains(eng)
    clean = []
    for g in groups or []:
        g = [str(c) for c in g if str(c) in ch]
        if g and not any(c in x for x in clean for c in g):
            clean.append(list(dict.fromkeys(g)))
        elif g:
            raise ValueError(f"chain {next(c for c in g if any(c in x for x in clean))} is in two groups")
    d = getattr(eng, "edit_path", None)
    if d:
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, USER_FILE)
        if clean:
            tmp = p + f".tmp{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(dict(groups=clean), f)
            pathmap.replace(tmp, p)
        elif os.path.exists(p):
            os.remove(p)
    eng.ncs_user = clean
    eng.ncs = None
    return clean


def _ca_of(eng, col: np.ndarray) -> np.ndarray:
    """The C-alpha (or P) atom of each column's residue (-1: none)."""
    ca, _ = _ca_table(eng)
    col = np.asarray(col, np.int64)
    out = np.full(len(col), -1, np.int64)
    ok = (col >= 0) & (col < len(ca))
    out[ok] = ca[col[ok]]
    return out


def ncs_of(eng, refresh: bool = False) -> dict:
    if refresh or eng.ncs is None or eng.ncs.get("topo") != eng.topo:
        eng.ncs = find(eng)
    return eng.ncs


def payload(eng, refresh: bool = False, N: dict | None = None) -> dict:
    """The page's copy of the NCS: groups, columns (residue indices), operators on the map file's voxels."""
    N = N if N is not None else ncs_of(eng, refresh)
    o, ap = eng.origin, eng.apix
    out = []
    for g in N["groups"]:
        ops = {}
        for k, (R, t, rmsd, n) in g["ops"].items():
            tv = (R @ o + t - o) / ap
            ops[k] = dict(R=np.round(R, 6).reshape(-1).tolist(), t=np.round(tv, 4).tolist(), rmsd=round(rmsd, 3), n=n)
        out.append(dict(chains=g["chains"], cols={c: v.tolist() for c, v in g["cols"].items()}, ops=ops,
                        members=g.get("members") or {}, near=g.get("near") or [], user=bool(g.get("user"))))
    return dict(ncs=dict(groups=out, topo=eng.topo, user=N.get("user") or [], near=N.get("near") or [],
                         rule=dict(min_identity=MIN_IDENT, min_coverage=MIN_COVER, window=WINDOW, window_max=WINDOW_MAX,
                                   local_n=LOCAL_N, local_rmsd_a=LOCAL_RMSD, min_local=MIN_LOCAL)))


class _FileModel:
    """find()'s view of a model read from its file (the page's /ncs before the editing process runs): heavy atoms as
    the editor and the page's trace keep them, so residue indices are the trace's."""
    def __init__(self, path: str, origin, apix: float, edit_path: str | None = None):
        from . import modelval as mv
        m = mv.read_model(path)
        keep = ~np.isin(np.asarray(m.element).astype(str), ("H", "D"))
        self.model = mv.subset(m, np.flatnonzero(keep))
        self.x = np.asarray(self.model.xyz, np.float64)
        self.topo = ("file", path)
        self.origin, self.apix = np.asarray(origin, np.float64), float(apix)
        self.ncs = None
        self.edit_path = edit_path


_FILE_CACHE: dict = {}


def from_file(path: str, origin, apix: float, edit_path: str | None = None) -> dict:
    """payload() of a model file without an editing process, kept per file (path, size, mtime): the page has the copies
    before the editor starts (seconds on a CPU for the first start; a single chain answers no copies at once)."""
    st = os.stat(path)
    up = os.path.join(edit_path, USER_FILE) if edit_path else None
    ust = os.stat(up).st_mtime_ns if up and os.path.exists(up) else None      # (the user's groups: their own key)
    key = (path, st.st_size, st.st_mtime_ns, tuple(np.round(np.asarray(origin, float), 4)), round(float(apix), 6), ust)
    hit = _FILE_CACHE.get(path)
    if hit is not None and hit[0] == key:
        return hit[1]
    kept = os.path.join(edit_path, FILE_CACHE) if edit_path and os.path.isdir(edit_path) else None
    out = _read_kept(kept, key)          # (a dashboard started again: a 122k-atom model's file took ~5 s to read and match)
    if out is None:
        fm = _FileModel(path, origin, apix, edit_path)
        out = payload(fm, N=find(fm))
        from .access import viewing
        if not viewing():                # (a view-only server: kept in memory only)
            _write_kept(kept, key, out)
    _FILE_CACHE[path] = (key, out)
    return out


FILE_CACHE = "ncs_file.pkl"             # from_file's answer for the job's model file, in the edit folder (keyed as _FILE_CACHE)


def _read_kept(path, key):
    from .safeload import pickle_load      # (the edit folder is the project's: arrays and plain values only)
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "rb") as fh:
            k, out = pickle_load(fh)
        return out if k == key else None
    except Exception:                      # noqa: BLE001 - another version's file: made again
        return None


def _write_kept(path, key, out):
    import pickle
    if not path:
        return
    try:
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "wb") as fh:
            pickle.dump((key, out), fh, protocol=pickle.HIGHEST_PROTOCOL)
        pathmap.replace(tmp, path)
    except OSError:
        pass


def _group_of(N: dict, chain: str):
    for g in N["groups"]:
        if chain in g["chains"]:
            return g
    return None


def propagate(eng, residues, targets=None) -> tuple[np.ndarray, list, dict]:
    """The source range's conformation put onto the other copies: (start coordinates of every atom, target residues,
    a note per target). residues: residue indices of one chain."""
    residues = sorted({int(r) for r in residues})
    if not residues:
        raise ValueError("choose residues of one chain")
    model = eng.model
    chain = model.chain.astype(str)
    nm = model.name.astype(str)
    rname = model.resname.astype(str)
    src_chain = {chain[eng.residue_atoms(r)[0]] for r in residues}
    if len(src_chain) != 1:
        raise ValueError("the residues to copy must be in one chain")
    sc = src_chain.pop()
    N = ncs_of(eng)
    g = _group_of(N, sc)
    if g is None:
        raise ValueError(f"chain {sc} has no NCS copy (no other chain with its sequence)")
    col_of = {int(r): k for k, r in enumerate(g["cols"][sc]) if r >= 0}
    cols = [col_of[r] for r in residues if r in col_of]
    if not cols:
        raise ValueError("these residues have no copies in the other chains")
    lo, hi = min(cols), max(cols)
    want = [c for c in g["chains"] if c != sc and (not targets or c in targets)]
    if not want:
        raise ValueError("no other copy chosen")
    xs = eng.x.copy()
    moved_res, notes = [], []

    def atoms_by_name(r):
        at = eng.residue_atoms(int(r))
        return {nm[a]: int(a) for a in at}
    for tc in want:
        tcol = g["cols"][tc]
        def mains(ks):                          # main-chain atoms of these columns present in both copies
            P_, Q_ = [], []
            for k in ks:
                if not 0 <= k < len(tcol):
                    continue
                rs, rt = g["cols"][sc][k], tcol[k]
                if rs < 0 or rt < 0:
                    continue
                A, B = atoms_by_name(rs), atoms_by_name(rt)
                for a in MAIN:
                    if a in A and a in B:
                        P_.append(eng.x[A[a]]), Q_.append(eng.x[B[a]])
            return P_, Q_
        # the flanks alone (the copy's range is what is wrong there), the range too when the flanks are short (a terminus)
        P, Q = mains(list(range(lo - FLANK, lo)) + list(range(hi + 1, hi + FLANK + 1)))
        if len(P) < MIN_FIT:
            P, Q = mains(range(lo - FLANK, hi + FLANK + 1))
        if len(P) < 6:
            notes.append(dict(chain=tc, skipped="too few shared main-chain atoms"))
            continue
        R, t, rmsd = kabsch(np.asarray(P), np.asarray(Q))
        n_at, shift = 0, []
        for k in range(lo, hi + 1):
            rs, rt = g["cols"][sc][k], tcol[k]
            if rs < 0 or rt < 0:
                continue
            A, B = atoms_by_name(rs), atoms_by_name(rt)
            same = rname[eng.residue_atoms(int(rs))[0]] == rname[eng.residue_atoms(int(rt))[0]]
            for a, ia in A.items():
                if a in B and (same or a in MAIN + ("CB",)):
                    new = R @ eng.x[ia] + t
                    shift.append(float(np.linalg.norm(new - xs[B[a]])))
                    xs[B[a]] = new
                    n_at += 1
            moved_res.append(int(rt))
        notes.append(dict(chain=tc, fit_rmsd_a=round(rmsd, 3), atoms=n_at,
                          moved_rms_a=round(float(np.sqrt(np.mean(np.square(shift)))) if shift else 0.0, 3)))
    if not moved_res:
        raise ValueError("nothing to copy: " + "; ".join(f"{n['chain']}: {n.get('skipped', '')}" for n in notes))
    return xs, sorted(set(moved_res)), dict(source=sc, columns=[lo, hi], targets=notes)


def propagate_start(eng, residues, targets=None) -> tuple[dict, np.ndarray, dict]:
    """The zone (the copies' ranges, one residue more either side along each chain) and its start coordinates."""
    xs, res, note = propagate(eng, residues, targets)
    ch = eng.model.chain.astype(str)
    first = {r: ch[eng.residue_atoms(r)[0]] for r in res}
    grow = set(res)
    for r in res:
        for d in (-1, 1):
            q = r + d
            if 0 <= q < eng.nres and ch[eng.residue_atoms(q)[0]] == first[r]:
                grow.add(q)
    z = eng.zone_of(sorted(grow), xs)
    z.update(chosen=res[:1], diameter_a=0.0)
    return z, xs, dict(ncs=note)


def handle(eng, op: str, q: dict) -> dict:
    """ncs (the groups and operators; refresh: made again from the present coordinates) | ncs_apply (a live refinement
    of the copies from the propagated start)."""
    if op == "ncs":
        return payload(eng, bool(q.get("refresh")))
    if op == "ncs_set":                              # the user's groups: [[chain, ...], ...]; [] = automatic again
        set_user(eng, q.get("groups") or [])
        return payload(eng, True)
    if op == "ncs_apply":
        if eng.live is not None or eng.pending is not None or eng.build_open is not None:
            raise ValueError("a refinement is running: accept or reject it first")
        z, xs, note = propagate_start(eng, q.get("residues") or [], q.get("targets"))
        return eng.live_start(z=z, x_start=xs, weight=q.get("weight"), what="NCS propagation", note=note)
    raise ValueError(f"unknown op {op}")
