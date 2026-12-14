# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Glycans and waters on a model built by Structor (or any protein model in its map): optional steps after the protein's
refinement, each with its own switch and a table of what it placed or left out.

    out = add_extras(model, vol, apix, res, half1=h1, half2=h2, glycans=True, waters=True)   # voxel 0 of the map at 0 A
    out["model"], out["rows"], out["summary"]

Glycans (`build_glycans`): every Asn of an N-X-S/T sequon (X not Pro, the three residues bonded in one chain) whose ND2
is built gets N-glycan trees grown sugar by sugar (modelzone._glycan_build -> modelbuild.next_sugar, trees "auto"),
each sugar placed only where the map supports it (density >= modelbuild.support_level: a share of the map at the
model's atoms and of the solvent's spread) - that is the "unexplained density beyond ND2" test - on a local excerpt of
the model (residues within EXCERPT_A of the ND2, the sugars built so far included). With half maps the sugars are built
against half map 1 and every ring is tested on half map 2 (as sidechains.py tests side chains): its density there
(z-weighted mean of the map at its atoms, the map low-passed and z-scored at the model's atoms as the refinement reads
it) must reach GLYCAN_TEST_MODEL x the map at the model's atoms and GLYCAN_TEST_NOISE x the solvent's spread; a sugar
whose parent was dropped is dropped too. Without half maps the test reads the same map (in-sample; said so). Kept
sugars are numbered after their chain's last residue and refined in their zone against the full map.

Waters (`build_waters`): map peaks (modelbuild.find_waters) above WATER_LEVEL map rmsd, 2.4 - 3.4 A from an N / O of
the model (protein and sugars), no atom nearer than 2.4 A, no carbon nearer than 3.0 A, 2.5 A apart: the first shell;
then, with those in place, the same search finds the second shell (sites whose only N / O partners are waters). Peaks
the model's atoms explain are left out by the distance rules (the waters are placed after the glycans). With half maps a
site must also read WATER_HALF_LEVEL rmsd in each half map (None: no half-map test). The waters are refined as one zone
(positions tethered, one B per water).

Each step logs counts and its time; rows: one per sequon, sugar and water considered (residue, kind, density, held-out
value, kept, reason); summary keys glycans_built, glycosylated_asn, sequons, waters_placed, waters_first_shell,
waters_second_shell, extras_seconds. Defaults and the measured numbers: the constants below and StructorSettings.
"""
from __future__ import annotations

import time

import numpy as np

GLYCAN_MODES = ("auto", "on", "off")      # auto: on when the sample's sequences were threaded (the residue names are known)
WATER_MODES = ("auto", "on", "off")       # auto: on at WATER_AUTO_RES_A or finer
WATER_AUTO_RES_A = 3.0
EXCERPT_A = 22.0                 # glycans are grown on the residues with an atom this close to the Asn ND2 (and its sugars)
GLYCAN_MAX = 12                  # at most this many sugars per Asn
GLYCAN_TEST_MODEL = 0.5          # held-out test: a sugar's density on the test map >= this x the map at the model's atoms
GLYCAN_TEST_NOISE = 1.0          # ... and >= this x the solvent's spread there (modelbuild.SUPPORT_MODEL / SUPPORT_NOISE)
WATER_LEVEL = 1.0                # find_waters' peak level (map rmsd around the model)
WATER_SECOND_SHELL = False       # a second pass with the first shell in place
WATER_HALF_LEVEL = 1.0           # with half maps: a site must read this (rmsd of each half) in both; None: not tested
WATER_SHAPE_R = 1.4             # a site's shape: the map 1.4 A from its peak in SHAPE_DIRS directions, as a share of the peak
WATER_SHAPE_MAX = 0.4            # a site whose mean share is above this is not a single atom's peak; None: not tested
WATER_REFINE_B = True            # one B per water (and positions, tethered) in one zone refinement
SUGAR_RING = ("C1", "C2", "C3", "C4", "C5", "O5")
ROW_KEYS = ("step", "residue", "kind", "parent", "density", "test_density", "test_level", "shell", "kept", "reason")


def _np(t):
    return t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)


def _dev(device=None):
    import torch
    from . import gpu
    if device is not None:
        return torch.device(device) if isinstance(device, str) else device
    d = gpu.default()
    return d if gpu.is_gpu(d) else torch.device("cpu")


def _heavy(m):
    from . import modelval as mv
    return mv.subset(m, np.flatnonzero(~np.isin(np.asarray(m.element).astype(str), ("H", "D"))))


def _label(m, i: int) -> str:
    return f"{str(m.chain[i]).strip()} {str(m.resseq[i]).strip()} {str(m.resname[i]).strip()}"


def mode_on(mode: str, kind: str, res: float = 0.0, registered: bool = False) -> bool:
    """Whether a step runs: on / off as given; auto: glycans when the residue names come from a sequence (registered),
    waters at WATER_AUTO_RES_A or finer."""
    mode = str(mode or "off").lower()
    if mode not in GLYCAN_MODES:
        raise ValueError(f"{kind}: {mode!r} - auto, on or off")
    if mode != "auto":
        return mode == "on"
    return bool(registered) if kind == "glycans" else bool(res and res <= WATER_AUTO_RES_A)


# ------------------------------------------------------------------------------------------------- sequons
def sequons(m) -> list:
    """Asn of N-X-S/T sequons (X not Pro; the three residues one chain, peptide-bonded: C - N < 2.0 A) whose ND2 is
    built: [dict(res: residue index in modelgeom.residues(m), nd2: atom row, label)]; also those without ND2, marked."""
    from . import modelgeom as mg
    r = mg.residues(m)
    nm = np.asarray(m.name).astype(str)
    names = r["name"].astype(str)
    out = []

    def atom(k, a):
        rows = np.arange(r["start"][k], r["end"][k])
        hit = rows[nm[rows] == a]
        return int(hit[0]) if len(hit) else -1

    def bonded(k):
        if k + 1 >= len(names) or r["chain"][k] != r["chain"][k + 1]:
            return False
        c, n = atom(k, "C"), atom(k + 1, "N")
        return c >= 0 and n >= 0 and float(np.linalg.norm(m.xyz[c] - m.xyz[n])) < 2.0
    for k in np.flatnonzero(names == "ASN"):
        k = int(k)
        if k + 2 >= len(names) or names[k + 1] == "PRO" or names[k + 2] not in ("SER", "THR"):
            continue
        if not (bonded(k) and bonded(k + 1)):
            continue
        out.append(dict(res=k, nd2=atom(k, "ND2"), label=f"{r['chain'][k]} {r['num'][k]} ASN"))
    return out


# ------------------------------------------------------------------------------------------------- map probes
class _Probe:
    """A map read as the refinement reads it (modelrefine.MapLevel: low-passed at the resolution, z-scored at the model's
    atoms) with the levels modelbuild.next_sugar compares against: the map at the atoms (median), the solvent's spread."""

    def __init__(self, vol, apix, origin, res, x_ref, dev):
        import torch
        from . import modelbuild as mb
        from . import modelrefine as mr
        self.dev = dev
        self.x = np.asarray(x_ref, np.float64)
        self.level = mr.MapLevel(np.asarray(vol, np.float32), apix, origin, res,
                                 torch.as_tensor(self.x, dtype=torch.float32, device=dev), dev)
        self.T = type("T", (), {"n": len(self.x)})()
        self.levels = mb.map_levels(self)

    def density(self, P) -> np.ndarray:
        from . import modelbuild as mb
        return mb._density(self, P)

    def support(self, f_model: float, f_noise: float) -> float:
        return max(f_model * self.levels["model"], f_noise * self.levels["noise"])


def _zw_mean(probe: _Probe, xyz, el) -> float:
    z = np.array([{"C": 6, "N": 7, "O": 8}.get(str(e), 6) for e in el], np.float64)
    return float((probe.density(np.asarray(xyz, np.float64)) * z).sum() / z.sum())


def _excerpt(m, centre, radius: float):
    """Whole residues with an atom within radius of centre: (sub-model, rows)."""
    from . import modelgeom as mg
    from . import modelval as mv
    r = mg.residues(m)
    near = np.linalg.norm(np.asarray(m.xyz) - np.asarray(centre)[None], axis=1) <= radius
    res = np.unique(r["atom_res"][near])
    rows = np.concatenate([np.arange(r["start"][k], r["end"][k]) for k in res]) if len(res) else np.zeros(0, int)
    return mv.subset(m, rows), rows


def _next_numbers(m, chain: str, n: int) -> list:
    num = np.asarray(m.resseq).astype(str)[np.asarray(m.chain).astype(str) == chain]
    ints = [int(s) for s in num if s.strip().lstrip("-").isdigit()]
    k = max(ints) + 1 if ints else 1
    return [str(k + i) for i in range(n)]


HALF_MATCH = 1.0                    # a half map whose median at the model's atoms is below this x its solvent sd does
                                    # not show the model: both halves are left out (an EMDB entry's deposited halves
                                    # mirrored about one axis read 0.07 vs sd 0.97; registered halves read 2.4 - 3.8 sd)


def usable_halves(m, vol, half1, half2, apix: float, origin, res: float, dev, log=print):
    """(half1, half2, note): the half maps when both show the model (HALF_MATCH), else (None, None, why) - the steps
    then build and test on the map itself, and the summary says so."""
    if half1 is None or half2 is None:
        return None, None, "no half maps"
    x = np.asarray(m.xyz, np.float64)
    for k, h in ((1, half1), (2, half2)):
        lv = _Probe(h, apix, origin, res, x, dev).levels
        if not lv["noise"] > 0 or lv["model"] < HALF_MATCH * lv["noise"]:
            why = (f"half map {k} does not show the model (median {lv['model']:.2f} at its atoms, solvent sd "
                   f"{lv['noise']:.2f}: mirrored or on another grid?) - the map itself is used")
            log(f"[extras] {why}")
            return None, None, why
    return half1, half2, "used"


# ------------------------------------------------------------------------------------------------- glycans
def build_glycans(model, vol, apix: float, origin, res: float, half1=None, half2=None, map_weight: float = 10.0,
                  device=None, asn=None, refine: bool = True, log=print) -> dict:
    """N-glycans on the model's sequon Asn (module docstring). asn: residue indices (modelgeom.residues) to try instead
    of the sequons (tests). Returns {model, rows, summary, sugars: [dict per sugar with its features]}."""
    import torch
    from . import modelbuild as mb
    from . import modelgeom as mg
    from . import modelval as mv
    from . import modelzone as mz
    t0 = time.perf_counter()
    dev = _dev(device)
    m = _heavy(model)
    half1, half2, half_note = usable_halves(m, vol, half1, half2, apix, origin, res, dev, log)
    held = half1 is not None and half2 is not None
    work = half1 if held else vol
    test = half2 if held else vol
    r = mg.residues(m)
    if asn is None:
        sites = sequons(m)
    else:
        nm = np.asarray(m.name).astype(str)
        sites = []
        for k in asn:
            rows = np.arange(r["start"][k], r["end"][k])
            hit = rows[nm[rows] == "ND2"]
            sites.append(dict(res=int(k), nd2=int(hit[0]) if len(hit) else -1, label=f"{r['chain'][k]} {r['num'][k]} {r['name'][k]}"))
    rows_out, sugars_out = [], []
    cur = m                                         # the model with the sugars kept so far
    added = []                                      # (chain, [new resseq]) of the kept sugars (for the zone refinement)
    n_try = n_sugar = n_asn = 0
    silent = lambda *a, **k: None                   # noqa: E731
    log(f"[extras] glycans: {len(sites)} sequon Asn" + (" (built against half map 1, tested on half map 2)" if held
                                                         else " (tested on the same map)"))
    for s in sites:
        row = dict(step="glycans", residue=s["label"], kind="sequon", parent="", density=None, test_density=None,
                   test_level=None, shell=None, kept=False, reason="")
        if s["nd2"] < 0:
            row["reason"] = "no ND2 (side chain not built)"
            rows_out.append(row)
            continue
        n_try += 1
        nd2 = np.asarray(m.xyz[s["nd2"]], np.float64)
        sub, _rows = _excerpt(cur, nd2, EXCERPT_A)
        try:
            eng = mz.ZoneEngine(sub, work, apix, origin, res, map_weight, device=dev, log=silent)
        except Exception as e:                       # noqa: BLE001 - one site's failure is that site's row
            row["reason"] = f"could not set up ({type(e).__name__}: {e})"
            rows_out.append(row)
            continue
        ch, num = s["label"].split()[:2]
        rr = [k for k in range(eng.nres) if str(eng.T.res_name[k]) == "ASN" and mb._residue_info(eng, k)["chain"] == ch
              and mb._residue_info(eng, k)["num"].strip() == num]
        if not rr:
            row["reason"] = "Asn not in its excerpt"
            rows_out.append(row)
            continue
        try:
            d = mz._glycan_build(eng, rr[0], "auto", most=GLYCAN_MAX)
        except ValueError as e:
            row["reason"] = f"no sugar: {e}"
            rows_out.append(row)
            continue
        new = d["new"]
        built = d["built"]
        probe = _Probe(test, apix, origin, res, eng.x, dev)
        lvl = probe.support(GLYCAN_TEST_MODEL, GLYCAN_TEST_NOISE)
        nch, nnum = np.asarray(new.chain).astype(str), np.asarray(new.resseq).astype(str)
        order = list(dict.fromkeys(zip(nch, nnum)))
        keep_res = {rr[0]}
        kept_rows = []
        order_of = {int(b["residue"]): i for i, b in enumerate(built)}
        for i, b in enumerate(built):
            key = order[i]
            ix = np.flatnonzero((nch == key[0]) & (nnum == key[1]))
            el = np.asarray(new.element).astype(str)[ix]
            dt = _zw_mean(probe, new.xyz[ix], el)
            ring = ix[np.isin(np.asarray(new.name).astype(str)[ix], SUGAR_RING)]
            dtr = _zw_mean(probe, new.xyz[ring], np.asarray(new.element).astype(str)[ring]) if len(ring) else dt
            ok_parent = int(b["parent"]) in keep_res
            ok = ok_parent and dt >= lvl
            if ok:
                keep_res.add(int(b["residue"]))
                kept_rows.append(ix)
            why = ("kept" if ok else ("parent dropped" if not ok_parent else
                                      f"held-out density {dt:.2f} below {lvl:.2f}"))
            sg = dict(asn=s["label"], order=i, parent_order=order_of.get(int(b["parent"]), -1), name=b["name"], link=b.get("link", ""), density=round(float(b["density"]), 3),
                      test_density=round(dt, 3), test_ring=round(dtr, 3), test_level=round(lvl, 3),
                      test_model=round(probe.levels["model"], 3), test_noise=round(probe.levels["noise"], 3),
                      kept=bool(ok), xyz=new.xyz[ix].tolist(), names=np.asarray(new.name).astype(str)[ix].tolist())
            sugars_out.append(sg)
            rows_out.append(dict(step="glycans", residue=f"{key[0]} {key[1]} {b['name']}", kind="sugar",
                                 parent=s["label"] if i == 0 else b.get("link", ""), density=sg["density"],
                                 test_density=sg["test_density"], test_level=sg["test_level"], shell=None, kept=bool(ok),
                                 reason=why))
        if kept_rows:
            piece = mv.subset(new, np.concatenate(kept_rows))
            keys = list(dict.fromkeys(zip(np.asarray(piece.chain).astype(str), np.asarray(piece.resseq).astype(str))))
            nums = _next_numbers(cur, ch, len(keys))
            ren = {k: n for k, n in zip(keys, nums)}
            piece.resseq = np.array([ren[(c, q)] for c, q in zip(np.asarray(piece.chain).astype(str),
                                                                 np.asarray(piece.resseq).astype(str))])
            piece.het = np.ones(len(piece), bool)
            cur = mz.cat_models([cur, piece])
            added.append((ch, nums))
            n_asn += 1
            n_sugar += len(keys)
        row.update(kept=bool(kept_rows), reason=f"{len(kept_rows)} of {len(built)} sugars kept" if built else "no sugar")
        rows_out.append(row)
    summ = dict(sequons=len(sites), sequons_tried=n_try, glycosylated_asn=n_asn, glycans_built=n_sugar,
                glycan_test=("half map 2" if held else "the same map"), glycan_half_maps=half_note)
    if added and refine:
        t1 = time.perf_counter()
        try:
            eng = mz.ZoneEngine(cur, vol, apix, origin, res, map_weight, device=dev, log=silent)
            want = {(c, n) for c, ns in added for n in ns}
            rs_ = [k for k in range(eng.nres) if (mb._residue_info(eng, k)["chain"], mb._residue_info(eng, k)["num"].strip()) in want]
            par = set()
            for k in rs_:                                # the Asn the trees hang on move with them
                info = mb._residue_info(eng, k)
                par.update(int(eng.T.atom_res[a]) for a in np.flatnonzero(np.linalg.norm(eng.x - eng.x[info["rows"]].mean(0), axis=1) < 4.0)
                           if str(eng.T.res_name[eng.T.atom_res[a]]) == "ASN")
            eng.refine(sorted(set(rs_) | par), None, 0.0, adp=True)
            eng.accept()
            cur = eng.edited_model(np.float64)
            summ["glycan_refine_seconds"] = round(time.perf_counter() - t1, 1)
        except Exception as e:                       # noqa: BLE001 - kept as fitted, said so
            log(f"[extras] glycans: zone refinement failed ({type(e).__name__}: {e}); the sugars stay as fitted")
            summ["glycan_refine"] = f"failed: {e}"
    summ["glycan_seconds"] = round(time.perf_counter() - t0, 1)
    log(f"[extras] glycans: {n_sugar} sugars on {n_asn} of {len(sites)} sequon Asn ({summ['glycan_seconds']} s)")
    return dict(model=cur, rows=rows_out, summary=summ, sugars=sugars_out)


# ------------------------------------------------------------------------------------------------- waters
def _box_stats(v, x, origin, apix) -> tuple:
    """mean / sd of the map in the model's box + 6 A (modelbuild._map_stats' region)."""
    n0 = np.asarray(v.shape[::-1], int)
    lo = np.clip(np.floor((x.min(0) - 6.0 - origin) / apix).astype(int), 1, n0 - 2)
    hi = np.clip(np.ceil((x.max(0) + 6.0 - origin) / apix).astype(int), 1, n0 - 2)
    w = v[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]]
    return (float(w.mean()), float(w.std())) if w.size else (float(v.mean()), float(v.std()))


def _rmsd_at(v, P, x, origin, apix) -> np.ndarray:
    from scipy import ndimage
    v = np.asarray(v, np.float32)
    mu, sd = _box_stats(v, x, np.asarray(origin, float), apix)
    zyx = ((np.asarray(P, np.float64).reshape(-1, 3) - np.asarray(origin, float)) / apix)[:, ::-1]
    return (ndimage.map_coordinates(v, zyx.T, order=1, mode="nearest") - mu) / max(sd, 1e-12)


def _dirs(n: int = 32) -> np.ndarray:
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)
    th = np.pi * (1 + 5 ** 0.5) * k
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


def shape_share(vol, P, x_model, origin, apix, height=None, r: float = WATER_SHAPE_R) -> tuple:
    """Per site (mean, max) of the map at r from it (SHAPE directions) over the map at the site, both in map rmsd above
    the mean around the model: an isolated atom's peak falls off on every side, a chain's (a lipid tail, an unbuilt side
    chain) stays high along it."""
    P = np.asarray(P, np.float64).reshape(-1, 3)
    if not len(P):
        return np.zeros(0), np.zeros(0)
    h = _rmsd_at(vol, P, x_model, origin, apix) if height is None else np.asarray(height, np.float64)
    D = _dirs()
    q = (P[:, None, :] + r * D[None]).reshape(-1, 3)
    v = _rmsd_at(vol, q, x_model, origin, apix).reshape(len(P), len(D))
    hh = np.maximum(h, 1e-6)[:, None]
    return (v / hh).mean(1), (v / hh).max(1)


def build_waters(model, vol, apix: float, origin, res: float, half1=None, half2=None, map_weight: float = 10.0,
                 device=None, level: float | None = None, second_shell: bool | None = None, half_level="default",
                 refine_b: bool | None = None, shape_max="default", log=print) -> dict:
    """Waters on the model (module docstring). Returns {model, rows, summary, waters: [dict per site with features]}."""
    from scipy.spatial import cKDTree
    from . import modelbuild as mb
    from . import modelgeom as mg
    from . import modelzone as mz
    t0 = time.perf_counter()
    dev = _dev(device)
    level = WATER_LEVEL if level is None else float(level)
    second_shell = WATER_SECOND_SHELL if second_shell is None else bool(second_shell)
    half_level = WATER_HALF_LEVEL if half_level == "default" else half_level
    refine_b = WATER_REFINE_B if refine_b is None else bool(refine_b)
    shape_max = WATER_SHAPE_MAX if shape_max == "default" else shape_max
    silent = lambda *a, **k: None                   # noqa: E731
    m = _heavy(model)
    half1, half2, half_note = usable_halves(m, vol, half1, half2, apix, origin, res, dev, log)
    held = half1 is not None and half2 is not None
    eng = mz.ZoneEngine(m, vol, apix, origin, res, map_weight, device=dev, log=silent)
    x_model = np.asarray(eng.x, np.float64).copy()
    rows, sites = [], []
    counts = dict(first=0, second=0, dropped=0)

    def place(shell: int):
        out = mb.find_waters(eng, level)
        P = np.asarray(out["points"], np.float64).reshape(-1, 3)
        H = np.asarray(out["heights"], np.float64)
        if not len(P):
            return 0
        el = np.asarray(eng.T.el).astype(str)
        rn = np.asarray(eng.T.res_name).astype(str)[np.asarray(eng.T.atom_res)]
        pol = np.flatnonzero(np.isin(el, ("N", "O")) & ~np.isin(rn, mg.WATER))
        d_pol = cKDTree(eng.x[pol]).query(P)[0] if len(pol) else np.full(len(P), 99.0)
        if shell == 2:
            keep = d_pol > mb.WATER_MAX_A
            P, H, d_pol = P[keep], H[keep], d_pol[keep]
        h1 = _rmsd_at(half1, P, x_model, origin, apix) if held else np.full(len(P), np.nan)
        h2 = _rmsd_at(half2, P, x_model, origin, apix) if held else np.full(len(P), np.nan)
        sh_mean, sh_max = shape_share(vol, P, x_model, origin, apix)
        ok = np.ones(len(P), bool)
        if shape_max is not None:
            ok &= sh_mean <= shape_max
        if held and half_level is not None:
            ok &= (h1 >= half_level) & (h2 >= half_level)
        for k in range(len(P)):
            sites.append(dict(xyz=P[k].tolist(), height=round(float(H[k]), 3), half1=round(float(h1[k]), 3),
                              half2=round(float(h2[k]), 3), d_polar=round(float(d_pol[k]), 3), shell=shell, kept=bool(ok[k]),
                              shape_mean=round(float(sh_mean[k]), 3), shape_max=round(float(sh_max[k]), 3)))
            rows.append(dict(step="waters", residue="", kind="water", parent="", density=round(float(H[k]), 2),
                             test_density=None if not held else round(float(min(h1[k], h2[k])), 2),
                             test_level=half_level if held else None, shell=shell, kept=bool(ok[k]),
                             reason="kept" if ok[k] else (f"not a single atom's peak (shape {sh_mean[k]:.2f})"
                                                          if shape_max is not None and sh_mean[k] > shape_max else
                                                          f"half maps {h1[k]:.2f} / {h2[k]:.2f} below {half_level}")))
        counts["dropped"] += int((~ok).sum())
        if ok.any():
            d_ = mb.add_atoms(eng, "HOH", P[ok])
            eng.apply_build(d_["a0"], d_["n_old"], d_["new"], d_["what"], accept=True)
            new = d_["new"]
            j = 0
            for rrow in rows[len(rows) - len(P):]:
                if rrow["kept"]:
                    rrow["residue"] = f"{str(new.chain[j]).strip()} {str(new.resseq[j]).strip()} HOH"
                    j += 1
        return int(ok.sum())
    counts["first"] = place(1)
    if second_shell and counts["first"]:
        counts["second"] = place(2)
    n = counts["first"] + counts["second"]
    summ = dict(waters_placed=n, waters_first_shell=counts["first"], waters_second_shell=counts["second"],
                waters_dropped=counts["dropped"], water_level=level, water_shape_max=shape_max,
                water_half_level=half_level if held else None, water_half_maps=half_note)
    if n and refine_b:
        t1 = time.perf_counter()
        try:
            wat = [k for k in range(eng.nres) if str(eng.T.res_name[k]) in mg.WATER]
            eng.refine(wat, None, 0.0, adp=True)
            eng.accept()
            summ["water_refine_seconds"] = round(time.perf_counter() - t1, 1)
        except Exception as e:                       # noqa: BLE001 - kept at their peaks, said so
            log(f"[extras] waters: refinement failed ({type(e).__name__}: {e}); the waters stay at their peaks")
            summ["water_refine"] = f"failed: {e}"
    summ["water_seconds"] = round(time.perf_counter() - t0, 1)
    log(f"[extras] waters: {counts['first']} first shell + {counts['second']} second shell at {level:g} rmsd"
        + (f", {counts['dropped']} dropped by the half-map / shape tests" if counts["dropped"] else "")
        + f" ({summ['water_seconds']} s)")
    return dict(model=eng.edited_model(np.float64), rows=rows, summary=summ, waters=sites)


# ------------------------------------------------------------------------------------------------- both
def add_extras(model, vol, apix: float, res: float, half1=None, half2=None, glycans: bool = False, waters: bool = False,
               map_weight: float = 10.0, origin=(0.0, 0.0, 0.0), device=None, log=print) -> dict:
    """Glycans, then waters (so peaks the sugars explain are not waters). {model, rows, summary}."""
    t0 = time.perf_counter()
    rows, summ = [], dict(glycans_built=0, glycosylated_asn=0, waters_placed=0)
    m = model
    if glycans:
        g = build_glycans(m, vol, apix, origin, res, half1, half2, map_weight, device, log=log)
        m, rows, summ = g["model"], rows + g["rows"], dict(summ, **g["summary"])
    if waters:
        w = build_waters(m, vol, apix, origin, res, half1, half2, map_weight, device, log=log)
        m, rows, summ = w["model"], rows + w["rows"], dict(summ, **w["summary"])
    summ["extras_seconds"] = round(time.perf_counter() - t0, 1)
    return dict(model=m, rows=rows, summary=summ)


ROWS_FILE = "structor_extras.csv"


def in_job(job, r: dict, model, vol, apix: float, res: float, half1, half2, s, sequences: bool, log=print) -> dict:
    """Structor's step after the refinement (structor.run_into): the switches of its settings `s` resolved (glycans auto:
    sequences given and residues threaded; waters auto: res <= WATER_AUTO_RES_A), the steps run on the refined model
    (voxel 0 of the map at 0 A), the table written as ROWS_FILE. {model, summary}."""
    from . import progress
    st = r.get("stats") or {}
    registered = bool(sequences) and int(st.get("residues_placed") or 0) > 0
    g = mode_on(getattr(s, "glycans", "off"), "glycans", res, registered)
    w = mode_on(getattr(s, "waters", "off"), "waters", res)
    summ = dict(glycans=("on" if g else "off"), waters=("on" if w else "off"))
    if not (g or w):
        return dict(model=model, summary=summ)
    if r.get("refined") is None:
        log("[extras] refine off: no glycans or waters (they are placed on the refined model)")
        return dict(model=model, summary=dict(summ, extras_skipped="refine off"))
    progress.stage("extras")
    rs = r.get("refine_stages") or {}
    wt = next((float(v["map_weight"]) for k in ("refine2", "refine1") for v in [rs.get(k)]
               if isinstance(v, dict) and v.get("map_weight")), 30.0)
    out = add_extras(model, vol, apix, res, half1, half2, glycans=g, waters=w, map_weight=wt, log=log)
    write_rows(job.out(ROWS_FILE), out["rows"])
    return dict(model=out["model"], summary=dict(summ, **out["summary"]))


def write_rows(path: str, rows: list):
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(ROW_KEYS)
        for r in rows:
            w.writerow(["" if r.get(k) is None else r.get(k) for k in ROW_KEYS])
