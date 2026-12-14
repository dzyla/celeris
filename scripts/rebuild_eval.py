# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Delete-and-rebuild evaluation of Exemplar's stretch-building tools on a
deposited model in its EMDB map: stretches of the model (helices, strands, loops with clear density) are deleted and built
again with each tool, and the result compared with the deposited residues.

    python scripts/rebuild_eval.py --map MAP --half1 H1 --half2 H2 --model MODEL.cif --res 3.0 --case case_r30 \
        --work DIR --out result.json [--per-kind 2] [--device cuda]

Tools, per stretch (each from the model with the stretch deleted, everything undone after):
  copy     copy_from another chain of the same sequence (superposed by sequence, then refined) - oligomers only
  extend   the chain grown from the residue before the stretch with the stretch's sequence (Add residue + mutate, refined,
           stopping where the backbone leaves the density)
  helix    (helices) an ideal helix placed at the stretch's centre, threaded on the chain's sequence (offset found?), the
           sequence applied and refined
Numbers: C-alpha rmsd to the deposited residues, the share within 1 A, all-atom rmsd of matching atoms (side chains),
residues built, seconds. The result records no paths (scripts/public_record.public_arguments): --case names the data.
"""
from __future__ import annotations
import os as _os, sys as _sys  # (the helpers it imports are in scripts/)
_sys.path[:0] = [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../..', _d)) for _d in ('scripts',)]

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _keyed(m):
    """{(chain, number): {atom name: xyz}} and {(chain, number): residue name}."""
    at, rn = {}, {}
    ch, num, nm, res = (np.asarray(getattr(m, f)).astype(str) for f in ("chain", "resseq", "name", "resname"))
    for a in range(len(nm)):
        k = (ch[a], num[a].strip())
        at.setdefault(k, {})[nm[a].strip()] = np.asarray(m.xyz[a], np.float64)
        rn[k] = res[a]
    return at, rn


def compare(truth, built_at, keys_map) -> dict:
    """keys_map: [(truth key, built key)] -> CA rmsd, share within 1 A, all-atom rmsd of the atoms both have."""
    T, _ = truth
    d_ca, d_all, n = [], [], 0
    for tk, bk in keys_map:
        t, b = T.get(tk), built_at.get(bk)
        if not t or not b or "CA" not in t or "CA" not in b:
            continue
        n += 1
        d_ca.append(np.linalg.norm(t["CA"] - b["CA"]))
        d_all += [np.linalg.norm(t[a] - b[a]) for a in t if a in b]
    if not d_ca:
        return dict(n=0)
    d_ca = np.asarray(d_ca)
    return dict(n=n, ca_rmsd=round(float(np.sqrt((d_ca ** 2).mean())), 2), within_1a=round(float((d_ca <= 1.0).mean()), 2),
                all_rmsd=round(float(np.sqrt((np.asarray(d_all) ** 2).mean())), 2))


def segments(ed, per_kind: int, lengths=dict(helix=12, strand=6, loop=7)) -> list:
    """Stretches of the deposited model with clear density: the longest helix / strand runs (their middles) and loops,
    per chain kind up to per_kind each, whole stretches inside one chain with residues before and after."""
    from celeris import modelbuild as mb
    from celeris import modelgeom as mg
    eng = ed.eng
    m = ed.model()
    g = mg.geometry(m)
    phi, psi = np.asarray(g["phi"], float), np.asarray(g["psi"], float)
    ch = np.asarray(m.chain).astype(str)[eng.res_start]
    names = np.asarray(eng.T.res_name).astype(str)
    amino = np.isin(names, mb.AMINO)
    ss = np.full(eng.nres, "loop", object)
    ss[(phi > -100) & (phi < -30) & (psi > -80) & (psi < -10)] = "helix"
    ss[(phi < -80) & ((psi > 90) | (psi < -150))] = "strand"
    ca = np.array([eng.x[eng.T.res_atoms[r]["CA"]] if "CA" in eng.T.res_atoms[r] else np.full(3, np.nan) for r in range(eng.nres)])
    z = np.full(eng.nres, -9.0)
    ok = np.isfinite(ca).all(1)
    z[ok] = mb._density(eng, ca[ok])
    out = []
    first_chain = ch[np.flatnonzero(amino)[0]]
    for kind, L in lengths.items():
        runs, r = [], 0
        while r < eng.nres:
            if not (amino[r] and ch[r] == first_chain and (ss[r] == kind)):
                r += 1
                continue
            s = r
            while r < eng.nres and amino[r] and ch[r] == ch[s] and ss[r] == kind:
                r += 1
            runs.append((s, r))                                     # [s, r)
        if kind == "loop":                                           # loops: 5-10 residue runs between ordered parts
            runs = [(s, e) for s, e in runs if 5 <= e - s <= 10]
        cand = []
        for s, e in runs:
            if e - s < (L if kind != "loop" else 5):
                continue
            mid = (s + e) // 2
            a = max(s, mid - L // 2) if kind != "loop" else s
            b = min(a + (L if kind != "loop" else e - s), e)
            if a < 2 or b > eng.nres - 2 or ch[a - 1] != ch[a] or ch[b] != ch[a] or not (amino[a - 1] and amino[b]):
                continue
            if list(range(a, b)) != [x for x in range(a, b) if amino[x]]:
                continue
            cand.append((float(np.median(z[a:b])), a, b))
        cand.sort(reverse=True)
        for zz, a, b in cand[:per_kind]:
            if zz < 1.0:
                continue
            num = lambda r: str(m.resseq[eng.res_start[r]]).strip()   # noqa: E731
            out.append(dict(kind=kind, chain=str(ch[a]), lo=num(a), hi=num(b - 1), n=b - a, z_median=round(zz, 2)))
    return out


def same_sequence_chain(ed, chain: str) -> str | None:
    from celeris import superpose as sp
    m = ed.model()
    chains = list(dict.fromkeys(np.asarray(m.chain).astype(str).tolist()))
    _, s0, _ = sp.residues(m, sp.rows_of(m, chain))
    for c in chains:
        if c == chain:
            continue
        _, s, _ = sp.residues(m, sp.rows_of(m, c))
        if len(s) > 20 and s == s0:
            return c
    return None


def chain_sequence(ed, chain: str):
    from celeris import superpose as sp
    m = ed.model()
    keys, seq, _ = sp.residues(m, sp.rows_of(m, chain))
    return keys, seq


def undo_to(ed, n: int):
    if ed.eng.live is not None or ed.eng.pending is not None or ed.eng.build_open is not None:
        try:
            ed.reject()
        except Exception:                                            # noqa: BLE001
            pass
    while len(ed.eng.history) > n:
        ed.undo()


def run_case(a) -> dict:
    import torch
    from celeris import api, exemplar
    from celeris.modeledit_api import ModelEditor
    t0 = time.time()
    from celeris import modelval as mv
    m0 = mv.read_model(a.model)
    m1 = mv.one_conformer(m0)
    if m1 is not m0:                                                 # one conformer per residue (validation's rule)
        os.makedirs(a.work, exist_ok=True)
        one = os.path.join(a.work, f"{a.case}_one_conformer.cif")
        mv.write_cif(one, m1)
        a.model = one
    d = exemplar.start(a.map, a.model, a.half1, a.half2, resolution=a.res, name=a.case, base=a.work, place="none",
                       log=lambda *x: print(*x, flush=True))
    prj = api.open(d["root"])
    dev = torch.device(a.device)
    ed = ModelEditor(prj.store, d["jobs"]["edit"], device=dev, log=lambda *x: None)
    truth_model = ed.model()
    truth = _keyed(truth_model)
    segs = segments(ed, a.per_kind)
    print(f"{len(segs)} stretches: " + ", ".join(f"{s['kind']} {s['chain']}{s['lo']}-{s['hi']}" for s in segs), flush=True)
    rows = []
    for s in segs:
        ch, lo, hi = s["chain"], int(s["lo"]), int(s["hi"])
        tkeys = [(ch, str(k)) for k in range(lo, hi + 1)]
        base_n = len(ed.eng.history)
        rr = [ed.residue(f"{ch}:{k}") for k in range(lo, hi + 1)]
        keys, seq = chain_sequence(ed, ch)
        pos = {k: i for i, k in enumerate(keys)}
        seg_seq = "".join(seq[pos[k]] for k in tkeys)
        ref_chain = same_sequence_chain(ed, ch)

        def deleted():
            undo_to(ed, base_n)
            ed.delete(rr)

        if ref_chain and "copy" in a.tools:                          # copy from another chain
            deleted()
            t = time.perf_counter()
            try:
                out = ed.copy_from(ch, lo, hi, ref_chain=ref_chain)
                at, _ = _keyed(ed.model())
                rows.append(dict(s, tool="copy", seconds=round(time.perf_counter() - t, 1), superpose=out.get("superpose"),
                                 **compare(truth, at, list(zip(tkeys, tkeys)))))
            except Exception as e:                                   # noqa: BLE001
                rows.append(dict(s, tool="copy", error=str(e)))
            print(rows[-1], flush=True)
        variants = [("extend", True, None)] + ([("extend_noprior", False, None)] if "noprior" in a.tools else []) \
            + ([("extend_side", True, True)] if "side" in a.tools else []) \
            + ([("extend_look", True, "look")] if "look" in a.tools else []) \
            + ([("extend_hb", True, "hb")] if "hb" in a.tools else [])
        for name_, follow, ws in (variants if "extend" in a.tools else ()):   # extend from the residue before
            deleted()
            t = time.perf_counter()
            try:
                out = ed.extend(f"{ch}:{lo - 1}", types=seg_seq, side=+1, follow=follow,
                                with_side=None if ws in ("look", "hb") else ws, look=True if ws == "look" else None,
                                hbond=True if ws == "hb" else None)
                at, _ = _keyed(ed.model())
                rows.append(dict(s, tool=name_, seconds=round(time.perf_counter() - t, 1),
                                 built=out["built"], stopped=out["stopped"], z=[p["z"] for p in out["per"]],
                                 **compare(truth, at, list(zip(tkeys, tkeys)))))
            except Exception as e:                                   # noqa: BLE001
                rows.append(dict(s, tool=name_, error=str(e)))
            print(rows[-1], flush=True)
        if "gap" in a.tools:                                         # the stretch filled from both ends, closed
            deleted()
            t = time.perf_counter()
            try:
                out = ed.fill_gap(f"{ch}:{lo - 1}", types=seg_seq)
                at, _ = _keyed(ed.model())
                rows.append(dict(s, tool="gap", seconds=round(time.perf_counter() - t, 1), built_n=out["built_n"],
                                 built_c=out["built_c"], remaining=out["remaining"], closed=out["closed"], c_n_a=out["c_n_a"],
                                 closure=out.get("closure"), **compare(truth, at, list(zip(tkeys, tkeys)))))
            except Exception as e:                                   # noqa: BLE001
                rows.append(dict(s, tool="gap", error=str(e)))
            print(rows[-1], flush=True)
        if s["kind"] == "helix" and "helix" in a.tools:              # place a helix, thread it, apply
            deleted()
            t = time.perf_counter()
            try:
                point = np.mean([truth[0][k]["CA"] for k in tkeys], 0)
                nres0 = ed.eng.nres
                out = ed.place_helix(point.tolist(), n=len(tkeys))
                new = list(range(nres0, ed.eng.nres))
                fm = ed.model()
                fch = str(np.asarray(fm.chain).astype(str)[ed.eng.res_start[new[0]]])
                fat, _ = _keyed(fm)
                fkeys = [(fch, str(i + 1)) for i in range(len(new))]
                best = None                                          # the placement against the stretch: shift, direction
                for direction in (1, -1):
                    for sh in range(-3, 4):
                        pairs = [(tkeys[i + sh] if direction > 0 else tkeys[len(tkeys) - 1 - i - sh], fk)
                                 for i, fk in enumerate(fkeys) if 0 <= i + sh < len(tkeys)]
                        c = compare(truth, fat, pairs)
                        if c.get("n", 0) >= len(tkeys) - 3 and (best is None or c["ca_rmsd"] < best[2]["ca_rmsd"]):
                            best = (direction, sh, c)
                th = ed.thread(new, seq)
                true_off = pos[tkeys[0]]
                ok_dir = best is not None and best[0] == 1
                row = dict(s, tool="helix", place_seconds=round(time.perf_counter() - t, 1), search=out.get("search"),
                           placed_direction_right=ok_dir, placed_shift=best[1] if best else None,
                           placed=best[2] if best else None, thread_best=th["best"], thread_true=true_off,
                           thread_right=th["best"] == true_off, thread_z=th["z"], thread_level=th["level"],
                           thread_margin=th["margin"])
                try:
                    ed.apply_thread(new, seq, th["best"])
                    at, _ = _keyed(ed.model())
                    tk2 = [(fch, str(th["best"] + 1 + i)) for i in range(len(new))]
                    truth_for = [keys[th["best"] + i] for i in range(len(new))] if th["best"] + len(new) <= len(keys) else []
                    row["applied"] = compare(truth, at, list(zip(truth_for, tk2)))
                except Exception as e:                               # noqa: BLE001
                    row["apply_error"] = str(e)
                row["seconds"] = round(time.perf_counter() - t, 1)
                rows.append(row)
            except Exception as e:                                   # noqa: BLE001
                import traceback
                traceback.print_exc()
                rows.append(dict(s, tool="helix", error=str(e)))
            print(rows[-1], flush=True)
        undo_to(ed, base_n)
    return dict(case=a.case, resolution_a=a.res, stretches=len(segs), rows=rows, seconds=round(time.time() - t0, 1))


def main(argv=None):
    from public_record import public_arguments
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--map", required=True)
    ap.add_argument("--half1", default="")
    ap.add_argument("--half2", default="")
    ap.add_argument("--model", required=True)
    ap.add_argument("--res", type=float, required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-kind", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tools", default="copy,extend,helix", help="which tools: copy, extend (with and without the prior; side, look, hb variants), helix, gap")
    a = ap.parse_args(argv)
    r = run_case(a)
    r["arguments"] = public_arguments(a)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(r, f, indent=1, default=float)
    print(json.dumps({k: v for k, v in r.items() if k != "rows"}))


if __name__ == "__main__":
    main()
