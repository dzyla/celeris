# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""StatePathway (statepath.py), what changes between the states' atomic models and maps: contacts, buried area,
strain, chain density and presence, the route's profile and its verdict."""
from __future__ import annotations

from . import modparts
modparts.part(__name__, "statepath")          # (this file's code runs in statepath's namespace: modparts.include)

import math

import numpy as np

from .statepath_grid import G_CAP


# ================================================================================================ structure
RADII = dict(C=1.70, N=1.55, O=1.52, S=1.80, P=1.80, SE=1.90, MG=1.73, ZN=1.39, K=2.75, NA=2.27, CA=2.31, FE=1.47)
PROBE_A = 1.4
DOTS = 48                       # dot-surface points per atom (Shrake & Rupley)
CONTACT_A = 4.0                 # older jobs' extras: residues of two chains closer than this (heavy atoms, A) are in contact
ANM_CUTOFF_A = 15.0             # ... elastic-network springs between C-alpha / P atoms closer than this (A)


def _sphere_points(n: int = DOTS) -> np.ndarray:
    k = np.arange(n) + 0.5
    phi = np.pi * (1 + 5 ** 0.5) * k
    z = 1 - 2 * k / n
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)


def heavy(m) -> np.ndarray:
    return ~np.isin(np.char.upper(np.asarray(m.element).astype(str)), ("H", "D"))


def _res_ids(m, keep):
    ch = np.asarray(m.chain).astype(str)[keep]
    return ch, np.char.add(np.char.add(ch, ":"), np.asarray(m.resseq).astype(str)[keep])


def chain_contacts(m, cutoff_a: float = 4.0) -> dict:
    """Residue pairs of different chains with heavy atoms closer than cutoff_a: {"A|B": {(residue of A, residue of B)}}."""
    from scipy.spatial import cKDTree
    keep = np.flatnonzero(heavy(m))
    xyz = np.asarray(m.xyz, np.float64)[keep]
    ch, rid = _res_ids(m, keep)
    pairs = cKDTree(xyz).query_pairs(cutoff_a, output_type="ndarray")
    out: dict = {}
    if not len(pairs):
        return out
    a, b = pairs[:, 0], pairs[:, 1]
    inter = ch[a] != ch[b]
    a, b = a[inter], b[inter]
    sw = ch[a] > ch[b]
    a, b = np.where(sw, b, a), np.where(sw, a, b)
    key = np.char.add(np.char.add(ch[a], "|"), ch[b])
    for k in np.unique(key):
        m_ = key == k
        out[str(k)] = set(zip(rid[a[m_]].tolist(), rid[b[m_]].tolist()))
    return out


def buried_area(m, near_a: float = 8.0, max_atoms: int = 400000) -> dict:
    """Buried surface area per chain pair (A^2, both sides summed): the solvent-accessible area (Shrake & Rupley 1973
    dot surface, probe 1.4 A, heavy atoms) of each chain alone that another chain covers, over the atoms within near_a
    of another chain (only those can be buried). A dot exposed in its own chain and inside an atom of another chain
    counts to the pair of that chain."""
    from scipy.spatial import cKDTree
    keep = np.flatnonzero(heavy(m))
    if len(keep) > max_atoms:
        return {}
    xyz = np.asarray(m.xyz, np.float64)[keep]
    ch = np.asarray(m.chain).astype(str)[keep]
    el = np.char.upper(np.asarray(m.element).astype(str)[keep])
    rad = np.array([RADII.get(e, 1.8) for e in el]) + PROBE_A
    names = sorted(set(ch.tolist()))
    cid = {c: k for k, c in enumerate(names)}
    ci = np.array([cid[c] for c in ch])
    tree = cKDTree(xyz)
    nb = tree.query(xyz, k=24, distance_upper_bound=near_a)[1]
    ok = nb < len(xyz)
    other = ((ci[np.where(ok, nb, 0)] != ci[:, None]) & ok).any(1)
    at = np.flatnonzero(other)
    out: dict = {}
    if not len(at):
        return out
    sph = _sphere_points()
    acc = np.zeros((len(names), len(names)))
    for s0 in range(0, len(at), 3000):
        a_ = at[s0:s0 + 3000]
        P = (xyz[a_, None, :] + rad[a_, None, None] * sph[None]).reshape(-1, 3)
        own = np.repeat(a_, len(sph))
        d, j = tree.query(P, k=12, distance_upper_bound=float(rad.max()))
        valid = j < len(xyz)
        jj = np.where(valid, j, 0)
        inside = valid & (d < rad[jj] - 1e-6) & (jj != own[:, None])
        same = inside & (ci[jj] == ci[own][:, None])
        diff = inside & ~same
        covered = ~same.any(1) & diff.any(1)
        if not covered.any():
            continue
        first = np.argmax(diff, axis=1)
        partner = ci[jj[np.arange(len(P)), first]]
        w = (4 * np.pi * rad[own] ** 2 / len(sph))
        np.add.at(acc, (ci[own][covered], partner[covered]), w[covered])
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            v = acc[i, j] + acc[j, i]
            if v > 0:
                out[f"{names[i]}|{names[j]}"] = round(float(v), 1)
    return out


def network_nodes(m) -> np.ndarray:
    """Indices of the elastic network's nodes: C-alpha (protein) and P (nucleic acid) atoms."""
    nm = np.asarray(m.name).astype(str)
    return np.flatnonzero(np.isin(nm, ("CA", "P")) & heavy(m))


def anm_strain(ref_xyz: np.ndarray, xyz: np.ndarray, chains: np.ndarray, cutoff_a: float = 15.0) -> dict:
    """Elastic-network (ANM, Atilgan et al. 2001) strain energy of a structure relative to a reference: unit springs
    between nodes closer than cutoff_a in the reference, E = 1/2 sum (d - d0)^2 in A^2 (structural, spring constant 1:
    not a free energy). Per chain: each spring's energy shared by its two nodes' chains."""
    from scipy.spatial import cKDTree
    pairs = cKDTree(ref_xyz).query_pairs(cutoff_a, output_type="ndarray")
    if not len(pairs):
        return dict(total=0.0, per_chain={}, springs=0)
    i, j = pairs[:, 0], pairs[:, 1]
    e = 0.5 * (np.linalg.norm(xyz[i] - xyz[j], axis=1) - np.linalg.norm(ref_xyz[i] - ref_xyz[j], axis=1)) ** 2
    names, inv = np.unique(np.asarray(chains).astype(str), return_inverse=True)
    per = np.bincount(inv[i], 0.5 * e, len(names)) + np.bincount(inv[j], 0.5 * e, len(names))
    return dict(total=round(float(e.sum()), 2), springs=int(len(e)),
                per_chain={str(c): round(float(v), 2) for c, v in zip(names, per)})


def clashes(m, overlap_a: float = 1.0) -> int:
    """Heavy-atom pairs of different, non-consecutive residues closer than the sum of their radii (RADII, no probe)
    less overlap_a: a count. Without hydrogens 1.0 A of overlap leaves hydrogen bonds (N-O 2.9 A) out; MolProbity's
    all-atom clashscore counts hydrogens too, so the two are not comparable."""
    from scipy.spatial import cKDTree
    keep = np.flatnonzero(heavy(m))
    xyz = np.asarray(m.xyz, np.float64)[keep]
    el = np.char.upper(np.asarray(m.element).astype(str)[keep])
    rad = np.array([RADII.get(e, 1.8) for e in el])
    ch = np.asarray(m.chain).astype(str)[keep]
    num = np.array([int("".join(c for c in str(r) if c.isdigit() or c == "-") or 0) for r in np.asarray(m.resseq)[keep]])
    pairs = cKDTree(xyz).query_pairs(max(2 * float(rad.max()) - overlap_a, 0.1), output_type="ndarray")
    if not len(pairs):
        return 0
    i, j = pairs[:, 0], pairs[:, 1]
    d = np.linalg.norm(xyz[i] - xyz[j], axis=1)
    near = (ch[i] == ch[j]) & (np.abs(num[i] - num[j]) <= 1)
    return int(((d < rad[i] + rad[j] - overlap_a) & ~near).sum())


def chain_zones(m, shape, apix: float, origin, radius_a: float = 3.0) -> dict:
    """Per chain the voxels (flat indices into a map of `shape`, z y x) within radius_a of its heavy atoms and nearer
    to them than to any other chain's: each atom visits the voxels of its own small cube (no grid-wide search; a
    ribosome in a 400^3 map in seconds)."""
    keep = np.flatnonzero(heavy(m))
    xyz = (np.asarray(m.xyz, np.float64)[keep] - np.asarray(origin, np.float64)[None]) / float(apix)   # voxel x, y, z
    ch = np.asarray(m.chain).astype(str)[keep]
    names, ci = np.unique(ch, return_inverse=True)
    shape = tuple(int(x) for x in shape)
    nz, ny, nx = shape
    r = float(radius_a) / float(apix)
    h = int(math.ceil(r))
    best_d = np.full(int(np.prod(shape)), np.inf, np.float32)
    best_c = np.full(int(np.prod(shape)), -1, np.int32)
    base = np.floor(xyz).astype(np.int64)
    rng_ = range(-h, h + 2)
    for ox in rng_:
        for oy in rng_:
            for oz in rng_:
                v = base + np.array([ox, oy, oz])
                d = np.sqrt(((v - xyz) ** 2).sum(1))
                ok = (d <= r) & (v[:, 0] >= 0) & (v[:, 0] < nx) & (v[:, 1] >= 0) & (v[:, 1] < ny) & (v[:, 2] >= 0) \
                    & (v[:, 2] < nz)
                if not ok.any():
                    continue
                f = (v[ok, 2] * ny + v[ok, 1]) * nx + v[ok, 0]
                dd, cc = d[ok].astype(np.float32), ci[ok]
                o = np.argsort(-dd, kind="stable")            # nearest last: fancy assignment keeps the last
                f, dd, cc = f[o], dd[o], cc[o]
                upd = dd < best_d[f]
                best_d[f[upd]] = dd[upd]
                best_c[f[upd]] = cc[upd]
    vox = np.flatnonzero(best_c >= 0)
    lab = best_c[vox]
    return {str(names[k]): vox[lab == k] for k in range(len(names)) if (lab == k).any()}


def chain_density(maps: list, zones: dict, ref: np.ndarray, min_voxels: int = 8) -> dict:
    """Per chain: the mean density in its zone in each map relative to the reference map (the latent model's mean),
    each map's ratios divided by their median over chains (so a map's overall scale does not count): {chain: [ratio
    per map]}. A ratio near 1: the chain's density is there as in the mean; near 0: absent. (Older jobs;
    new jobs measure presence on the states' own reconstructions: `core_occupancy`.)"""
    refm = {c: float(ref.ravel()[z].mean()) for c, z in zones.items() if len(z) >= min_voxels}
    refm = {c: v for c, v in refm.items() if v > 1e-12}
    out = {c: [] for c in refm}
    for v in maps:
        flat = np.asarray(v).ravel()
        r = {c: float(flat[zones[c]].mean()) / refm[c] for c in refm}
        med = float(np.median(list(r.values()))) if r else 1.0
        med = med if abs(med) > 1e-12 else 1.0
        for c in refm:
            out[c].append(r[c] / med)
    return out


def chain_names(path: str) -> dict:
    """Chain (auth_asym_id) -> its entity's description, from an mmCIF file (modelval.entity_names)."""
    from .modelval import entity_names
    return entity_names(path)


def frame_centre(shape, apix: float) -> np.ndarray:
    """The box centre (A, x y z) of a map of `shape` (z y x) at apix: voxel n // 2 along each axis."""
    return (np.asarray(shape, np.int64)[::-1] // 2) * float(apix)


PRESENT_LEVEL = 0.25            # a chain is "weak in every state" when its level never reaches this share of the typical chain's


def core_occupancy(models: list, maps: list, frame_shape, frame_apix: float, names: dict,
                   threshold: float = 0.5, min_voxels: int = 8) -> dict:
    """Which chains' density each state's own reconstruction holds. models[k]: state k's fitted model (A in the latent
    maps' frame, origin 0) or None; maps[k]: (volume, apix) of state k's core reconstruction (in the models' hand) or
    None (or a function returning it). The maps share the particle box's centre with the latent frame, so each model is moved by the difference of
    the box centres. Per state and chain: the mean density in the chain's zone of THAT state's model (it moves with
    the chain: a chain that only moves does not lose density), divided by the median over chains (level: 1 = a
    typical chain of that map). Per chain, relative = level / the chain's highest level over the states; present =
    relative >= threshold and level >= PRESENT_LEVEL. {chain: {name, level: [..], relative: [..], present: [..]}};
    states without a map: None entries."""
    nb = len(maps)
    lev = {}
    for k in range(nb):
        if maps[k] is None or models[k] is None:
            continue
        v, ap = maps[k]() if callable(maps[k]) else maps[k]       # (a loader: one large map in memory at a time)
        v = np.asarray(v, np.float32)
        m = models[k]
        from dataclasses import replace
        shift = frame_centre(v.shape, ap) - frame_centre(frame_shape, frame_apix)
        mk = replace(m, xyz=np.asarray(m.xyz, np.float64) + shift[None])
        zones = chain_zones(mk, v.shape, ap, (0.0, 0.0, 0.0))
        flat = v.ravel()
        raw = {c: float(flat[z].mean()) for c, z in zones.items() if len(z) >= min_voxels}
        pos = [x for x in raw.values() if x > 0]
        med = float(np.median(pos)) if pos else 1.0
        for c, x in raw.items():
            lev.setdefault(c, [None] * nb)[k] = x / med if med > 0 else None
    out = {}
    for c, row in lev.items():
        vals = [x for x in row if x is not None]
        top = max(vals) if vals else None
        rel = [None if x is None or not top or top <= 0 else x / top for x in row]
        pres = [None if x is None else bool(r is not None and r >= threshold and x >= PRESENT_LEVEL)
                for x, r in zip(row, rel)]
        out[c] = dict(name=names.get(c, ""), level=[None if x is None else round(float(x), 3) for x in row],
                      relative=[None if x is None else round(float(x), 3) for x in rel], present=pres)
    return out


def density_coefficients(mean: np.ndarray, basis_scaled: list, zones: dict, min_voxels: int = 8) -> dict:
    """A linear latent model's map at z is mean + sum_k z_k basis_k: each chain zone's mean density is then exactly
    linear in z, m_c(z) = m_c0 + sum_k z_k m_ck. {chain: [m_c0, m_c1, ...]} for zones of at least min_voxels; chains
    whose zone is not above the solvent in the mean map (m_c0 <= 5 % of the median) are left out."""
    fm = np.asarray(mean).ravel()
    fb = [np.asarray(b).ravel() for b in basis_scaled]
    co = {c: [float(fm[z].mean())] + [float(b[z].mean()) for b in fb] for c, z in zones.items() if len(z) >= min_voxels}
    pos = [v[0] for v in co.values() if v[0] > 0]
    med = float(np.median(pos)) if pos else 0.0
    return {c: v for c, v in co.items() if v[0] > 0.05 * med}


def density_curves(coef: dict, Z: np.ndarray) -> dict:
    """The chains' density along points Z (m, d) from density_coefficients: per chain raw(z) divided by the median
    over chains of raw(z) at the same point - the level of core_occupancy, 1 = a typical chain of that map, 0 = the
    solvent (the map's overall scale does not count, and a chain that is partly there in the mean map is not blown up
    by its own small mean). {chain: array (m,)}; a negative value means the linear model's map is below the solvent in
    that chain's zone there - extrapolation past where the model is physical."""
    Z = np.atleast_2d(np.asarray(Z, np.float64))
    keys = list(coef)
    if not keys:
        return {}
    C = np.asarray([coef[c] for c in keys], np.float64)               # (n_chain, 1 + d)
    raw = C[:, :1] + C[:, 1:1 + Z.shape[1]] @ Z.T                      # (n_chain, m)
    med = np.median(raw, axis=0)
    med = np.where(np.abs(med) > 1e-12, med, 1.0)
    rel = raw / med[None]
    return {c: rel[i] for i, c in enumerate(keys)}


def compare_structures(ref, new, contact_a: float = 4.0, anm_cutoff_a: float = 15.0, bsa_ref: dict | None = None,
                       bsa_new: dict | None = None, con_ref: dict | None = None, con_new: dict | None = None) -> dict:
    """What changes from model ref to model new (same atoms in the same order): rms (A), elastic-network strain
    (springs of ref, total A^2 and the rms change of a spring's length), contacts between chains (residue pairs
    formed / broken, chain pairs whose contacts change) and buried interface area per chain pair (median |change|,
    total, the largest changes). Precomputed buried areas / contacts may be passed (each costs ~1 min on a ribosome)."""
    xr, xn = np.asarray(ref.xyz, np.float64), np.asarray(new.xyz, np.float64)
    out = dict(rms_a=round(float(np.sqrt(((xr - xn) ** 2).sum(1).mean())), 3))
    nodes = network_nodes(ref)
    st = anm_strain(xr[nodes], xn[nodes], np.asarray(ref.chain).astype(str)[nodes], anm_cutoff_a)
    out["strain_total_a2"] = st["total"]
    out["springs"] = st["springs"]
    out["spring_rms_a"] = round(float(np.sqrt(2 * st["total"] / st["springs"])), 3) if st["springs"] else 0.0
    out["strain_top_chains"] = sorted(st["per_chain"].items(), key=lambda x: -x[1])[:10]
    cr = con_ref if con_ref is not None else chain_contacts(ref, contact_a)
    cn = con_new if con_new is not None else chain_contacts(new, contact_a)
    formed = broken = pairs = 0
    top = []
    for k in sorted(set(cr) | set(cn)):
        a, b = cr.get(k, set()), cn.get(k, set())
        if a ^ b:
            pairs += 1
            formed += len(b - a)
            broken += len(a - b)
            top.append(dict(pair=k, before=len(a), after=len(b), formed=len(b - a), broken=len(a - b)))
    top.sort(key=lambda x: -(x["formed"] + x["broken"]))
    out.update(contact_pairs_total=int(sum(len(v) for v in cr.values())), residue_pairs_formed=int(formed),
               residue_pairs_broken=int(broken), chain_pairs_changed=int(pairs), contacts_top=top[:15])
    br = bsa_ref if bsa_ref is not None else buried_area(ref)
    bn = bsa_new if bsa_new is not None else buried_area(new)
    if br or bn:
        keys = set(br) | set(bn)
        dlt = {k: bn.get(k, 0.0) - br.get(k, 0.0) for k in keys}
        out.update(buried_total_before_a2=round(float(sum(br.values())), 1), buried_total_after_a2=round(float(sum(bn.values())), 1),
                   buried_median_abs_change_a2=round(float(np.median(np.abs(list(dlt.values())))), 1) if dlt else 0.0,
                   buried_top=[dict(pair=k, before=round(br.get(k, 0.0), 1), after=round(bn.get(k, 0.0), 1),
                                    change_a2=round(v, 1)) for k, v in sorted(dlt.items(), key=lambda x: -abs(x[1]))[:15]])
    return out


def named_bodies(labels: np.ndarray, res: dict, names: dict, bodies: list | None = None, min_share: float = 0.1) -> dict:
    """The rigid bodies as named chains: per body every chain with residues in it (count, the share of that chain in
    this body), largest first; chains split between bodies (>= min_share of their residues in two or more)."""
    ch = np.asarray(res["chain"]).astype(str)
    out = []
    ids = [int(k) for k in sorted(set(np.asarray(labels).tolist())) if k >= 0]
    by = {b["domain"]: b for b in (bodies or [])}
    for k in ids:
        sel = labels == k
        cs, cnt = np.unique(ch[sel], return_counts=True)
        rows = []
        for c, n in sorted(zip(cs.tolist(), cnt.tolist()), key=lambda x: -x[1]):
            rows.append(dict(chain=c, name=names.get(c, ""), residues=int(n), share=round(n / max(int((ch == c).sum()), 1), 3)))
        b = by.get(k + 1, {})
        out.append(dict(body=k + 1, residues=int(sel.sum()), chains=rows, angle_deg=b.get("angle_deg"),
                        relative_to=b.get("relative_to")))
    split = []
    for c in dict.fromkeys(ch.tolist()):
        m = ch == c
        lab = np.asarray(labels)[m]
        lab = lab[lab >= 0]
        if not len(lab):
            continue
        sh = np.bincount(lab) / len(lab)
        if (sh >= min_share).sum() >= 2:
            split.append(dict(chain=c, name=names.get(c, ""),
                              shares={str(int(i) + 1): round(float(x), 3) for i, x in enumerate(sh) if x >= min_share}))
    return dict(bodies=out, split_chains=split)


def chain_motions_in_bodies(traj: np.ndarray, res: dict, labels: np.ndarray, names: dict, fa: int, fb: int) -> list:
    """Each chain's motion between frames fa and fb RELATIVE TO ITS OWN BODY (the body holding most of its residues,
    superposed first): what a chain does beyond the body it moves with. Measured against the largest
    chain instead, which itself spans two bodies on a ribosome, every small-subunit chain reads the
    body's own turn."""
    from . import modelmorph as mm
    ch = np.asarray(res["chain"]).astype(str)
    labels = np.asarray(labels)
    out = []
    for c in dict.fromkeys(ch.tolist()):
        sel = np.flatnonzero(ch == c)
        lab = labels[sel]
        lab = lab[lab >= 0]
        if len(sel) < 3 or not len(lab):
            continue
        body = int(np.bincount(lab).argmax())
        B = np.flatnonzero(labels == body)
        if len(B) < 3:
            continue
        m = mm.relative_motion(traj[fa][B], traj[fb][B], traj[fa][sel], traj[fb][sel])
        out.append(dict(chain=c, name=names.get(c, ""), body=body + 1, residues=int(len(sel)),
                        share_in_body=round(float((labels[sel] == body).mean()), 3),
                        angle_deg=round(float(m["angle_deg"]), 2), translation_a=round(float(m["translation_a"]), 2),
                        rms_after_fit_a=round(float(m["rms_after_fit_a"]), 2)))
    out.sort(key=lambda x: -x["angle_deg"])
    return out


def route_motion(ana: dict, labels_frames: list, x_frames: list, g_frames: list, kinds: list) -> dict:
    """Per frame of the route: each body's turn and shift relative to body 1 from the first frame, its residues' mean
    and 90th-percentile displacement, and all residues' median / 90th percentile / largest displacement - the motion
    against the route's position, for the route figure (no refit needed to draw it)."""
    disp = np.asarray(ana["disp0"], np.float64)                        # (F, R) from frame 0
    lab = np.asarray(ana["labels"])
    bodies = []
    for b in ana["bodies"]:
        k = b["domain"] - 1
        sel = lab == k
        rows = b["frames"]
        bodies.append(dict(body=b["domain"], residues=int(sel.sum()), relative_to=b["relative_to"],
                           angle_deg=[round(float(r["angle_deg"]), 3) for r in rows],
                           translation_a=[round(float(r["translation_a"]), 3) for r in rows],
                           disp_mean_a=[round(float(disp[f, sel].mean()), 3) if sel.any() else None for f in range(len(rows))],
                           disp_p90_a=[round(float(np.percentile(disp[f, sel], 90)), 3) if sel.any() else None
                                       for f in range(len(rows))]))
    return dict(frames=[dict(label=l_, kind=k_, x=round(float(x), 4), G_kT=None if g is None else round(float(g), 3))
                        for l_, x, g, k_ in zip(labels_frames, x_frames, g_frames, kinds)],
                bodies=bodies,
                residues=dict(disp_median_a=[round(float(np.median(r)), 3) for r in disp],
                              disp_p90_a=[round(float(np.percentile(r, 90)), 3) for r in disp],
                              disp_max_a=[round(float(r.max()), 3) for r in disp]),
                reference_frame=0)


def route_profile(L: dict, zhat: np.ndarray | None = None, max_points: int = 400) -> dict:
    """The free energy along the main route, for the route figure. 1D: the coordinate itself (every grid point); more
    dimensions: the arc length along the route (L['path']: straight lines between the connected states' centres, in
    the coordinates' units). Per point: the latent coordinates, G, its bootstrap sd, the measurements' own G (no
    deconvolution) and the state whose basin holds it (1-based; 0: none); the frames (states and the highest point
    between two states) at their positions on the same x, in 1D with the error of the saddle's position; the
    1st-99th percentile range of the measured coordinates along x (`data_range`: outside
    it a linear model's maps are extrapolated)."""
    grid = L["grid"]
    G = np.asarray(L["G"], np.float64).ravel()
    lab = np.asarray(L["labels"]).ravel()
    G_obs = None if L.get("G_obs") is None else np.asarray(L["G_obs"], np.float64).ravel()
    G_sd = None if L.get("G_boot") is None else np.asarray(L["G_boot"], np.float64).std(0).ravel()
    if grid.d == 1:
        Z = grid.axes()[0][:, None]
        x = Z[:, 0]
        kind = "coordinate"
    else:
        P = np.asarray(L.get("path") or [], np.float64).reshape(-1, grid.d)
        if len(P) < 2:
            return {}
        Z = P
        x = np.concatenate([[0.0], np.cumsum(np.sqrt((np.diff(P, axis=0) ** 2).sum(1)))])
        kind = "arc_length"
    flat = grid.index(Z)
    if len(x) > max_points:
        keep = np.unique(np.linspace(0, len(x) - 1, max_points).round().astype(int))
        Z, x, flat = Z[keep], x[keep], flat[keep]

    def at(point):
        p = np.asarray(point, np.float64)
        return float(p[0]) if grid.d == 1 else float(x[int(np.argmin(((Z - p[None]) ** 2).sum(1)))])
    fr = []
    for f in L.get("frames") or []:
        row = dict(kind=f["kind"], x=round(at(f["point"]), 4), point=[round(float(v), 4) for v in f["point"]])
        if f["kind"] == "state":
            row["state"] = int(f["state"]) + 1
        else:
            a, b = f["between"]
            row["between"] = [int(a) + 1, int(b) + 1]
            sd_ = next((s_ for s_ in L.get("saddles") or [] if {s_["a"], s_["b"]} == {a, b}), None)
            if sd_ is not None and grid.d == 1 and sd_.get("point_err"):
                row["x_err"] = round(float(sd_["point_err"][0]), 4)
        fr.append(row)
    rng_ = None
    if zhat is not None and len(zhat):
        zz = np.atleast_2d(np.asarray(zhat, np.float64))
        if grid.d == 1:
            rng_ = [round(float(np.percentile(zz[:, 0], 1)), 4), round(float(np.percentile(zz[:, 0], 99)), 4)]
        else:
            # along the path: the stretch whose points lie inside every axis' 1-99 % range
            lo, hi = np.percentile(zz, 1, axis=0), np.percentile(zz, 99, axis=0)
            ins = ((Z >= lo[None]) & (Z <= hi[None])).all(1)
            if ins.any():
                rng_ = [round(float(x[ins].min()), 4), round(float(x[ins].max()), 4)]
    r4 = lambda a: [None if not np.isfinite(v) or v >= G_CAP - 1e-6 else round(float(v), 4) for v in a]   # noqa: E731
    return dict(kind=kind, x=[round(float(v), 4) for v in x], z=[[round(float(v), 4) for v in p] for p in Z],
                G=r4(G[flat]), G_sd=None if G_sd is None else [round(float(v), 4) for v in G_sd[flat]],
                G_obs=None if G_obs is None else r4(G_obs[flat]),
                state=[int(v) + 1 if v >= 0 else 0 for v in lab[flat]], frames=fr, data_range=rng_)


def route_data(M: dict, prof: dict, route_frames: list, n_density: int = 6) -> dict:
    """What the route figure draws besides G, kept so that it needs no refit: per frame of the route its position x
    (route_profile's), G there, each rigid body's turn and shift from the first frame and the residues' displacement
    (route_motion), the bodies named by their chains; for a linear latent model the chains' density along the whole
    profile (the n_density chains changing most inside the data's range), with where it is extrapolated."""
    out = dict(frames_res_a=M.get("frames_res_a"), fit_steps=M.get("fit_steps"))
    if not prof:
        return out
    x = np.asarray(prof["x"], np.float64)
    G = np.asarray([np.nan if v is None else v for v in prof["G"]], np.float64)
    ok = np.isfinite(G)
    fx = [f["x"] for f in prof.get("frames") or []]
    mo = M.get("motion")
    if mo and len(fx) == len(mo["labels_frames"]) and len(fx) >= 2:
        gx = [float(np.interp(v, x[ok], G[ok])) if ok.any() else None for v in fx]
        rm = route_motion(mo["ana"], mo["labels_frames"], fx, gx, mo["kinds"])
        named = {b["body"]: b for b in M.get("bodies_named") or []}
        for b in rm["bodies"]:
            nb_ = named.get(b["body"])
            b["chains"] = [] if nb_ is None else [dict(chain=c["chain"], name=c["name"], share=c["share"])
                                                  for c in nb_["chains"][:6]]
        out["motion"] = rm
    dr = M.get("density_route") or {}
    coef = dr.get("coefficients") or {}
    if coef and prof.get("z"):
        cur = density_curves(coef, np.asarray(prof["z"], np.float64))
        rng_ = prof.get("data_range")
        inside = (x >= rng_[0]) & (x <= rng_[1]) if rng_ else np.ones(len(x), bool)
        if not inside.any():
            inside = np.ones(len(x), bool)
        spread = {c: float(np.ptp(v[inside])) for c, v in cur.items()}
        pick = sorted(spread, key=lambda c: -spread[c])[:n_density]
        names = M.get("chain_names") or {}
        below = np.zeros(len(x), bool)
        for c in pick:
            below |= cur[c] < 0
        out["density"] = dict(
            chains=[dict(chain=c, name=names.get(c, ""), spread=round(spread[c], 3),
                         values=[round(float(v), 4) for v in cur[c]]) for c in pick],
            below_zero=_runs(x, below), outside_data=_runs(x, ~inside),
            note="each chain's mean density in its zone of the states' models, the median chain = 1 at every point; "
                 "exact for a linear latent model (its map is linear in the coordinates). Below 0 or outside the "
                 "data's 1-99 % range the map is extrapolated: the direction of the change, not a structure.")
    return out


def _runs(x: np.ndarray, m: np.ndarray) -> list:
    """[x_start, x_end] of each run of True in m along x."""
    out, i, n = [], 0, len(m)
    while i < n:
        if m[i]:
            j = i
            while j + 1 < n and m[j + 1]:
                j += 1
            out.append([round(float(x[i]), 4), round(float(x[j]), 4)])
            i = j + 1
        else:
            i += 1
    return out


def presence_of(models: dict | None, threshold: float = 0.5) -> dict | None:
    """{chain: [present in state k]} from a job's models' occupancy: `present` (newer jobs: the states'
    own reconstructions in zones of each state's own model) or, older jobs, the ratio per state >= threshold."""
    occ = (models or {}).get("occupancy") or {}
    out = {}
    for c, v in occ.items():
        if "present" in v:
            out[c] = [bool(x) for x in v["present"]]
        elif "states" in v:
            out[c] = [x is not None and x >= threshold for x in v["states"]]
    return out or None


CLASS_TABLE_NOTE = ("particles / share: the state's core, the particles whose probability of that state is at least "
                    "core_probability (the rest are between states or uncertain), share = core / all particles; "
                    "population: the landscape's mass in the basin (noise deconvolved), the headline number.")

ASSUMPTIONS = [
    dict(key="equilibrium", text="The populations are those of an equilibrium ensemble at the temperature before "
         "vitrification, quenched faster than the states exchange. Blotting, the air-water interface and cooling can "
         "shift them; the population ratio is what is measured, and a free-energy difference (-kT ln ratio) holds only "
         "under this assumption."),
    dict(key="coordinates", text="The coordinates are those of the latent model's reproducible modes. A mode can also "
         "follow defocus, ice, view or another nuisance (the artefact check of the Modes3D job), and conformations it "
         "does not resolve are summed into the same point."),
    dict(key="noise", text="Each particle's measurement noise is its posterior variance in the latent model (unshrunk "
         "to the prior's scale). The deconvolution, and with it the depth of the basins, rests on that noise model; "
         "without it (the dashed curve) dips are shallower."),
    dict(key="dip", text="A dip in the density between two states is not a kinetic barrier: rates need a pre-factor "
         "(diffusion along the coordinate) that these data do not measure, and a coordinate that misses the slow "
         "motion lowers it."),
    dict(key="maps", text="The maps along the route are the latent model's (mean plus its modes at that point, low-pass "
         "filtered). For a linear model the change is linear in the coordinate: past the data's range, or where a "
         "chain's density falls below zero, the map is extrapolated."),
    dict(key="models", text="A chain's presence is measured with one placement of the docked model in every state's "
         "map (low-passed to the latent maps' resolution): a chain that moves far from that placement reads weaker "
         "than it is. The models of the states (a Model along a motion job) are fitted with restraints: their angles "
         "and displacements are lower bounds of the motion in the maps."),
]


def _sensitivity_1based(sv: dict | None) -> dict | None:
    if not sv:
        return sv
    out = dict(sv)
    out["boundary"] = [dict(r, a=r["a"] + 1, b=r["b"] + 1) for r in sv.get("boundary") or []]
    return out


def _basins_1based(basins: list) -> list:
    return [dict({k: v for k, v in b.items() if k != "index"}, state=b["index"] + 1) for b in basins]


def _along(axes: list) -> str:
    labs = [a.get("label") or a.get("key") for a in axes]
    return labs[0].lower() if len(labs) == 1 else "the route over " + " and ".join(x.lower() for x in labs)


def _pct(x) -> str:
    return f"{100 * x:.1f} %"


def verdict(L: dict, rec_rows: list, M: dict | None = None, axis_label: str = "", unit: str = "particles") -> dict:
    """The one-line result at the top of the page, in plain words: how many states, their populations with errors
    (as a ratio, not a free energy), the density dip between neighbours, whether the half sets and the bootstrap find
    the same states, and which of the job's own choices would change the number of states. unit: what the populations
    are shares of ("symmetry copies" for a landscape over copies)."""
    what = "particle" if unit == "particles" else "copies'"
    B, S = L["basins"], L["saddles"]
    nb = len(B)
    unc = L.get("uncertainty") or {}
    sv = L.get("sensitivity") or {}
    along = axis_label or "the route"
    flags = []
    for r in sv.get("min_barrier") or []:
        if r["states"] != nb:
            flags.append(f"{r['states']} state{'s' if r['states'] != 1 else ''} at a dip floor of "
                         f"{r['min_barrier_kt']:g} kT")
    for r in sv.get("smoothing") or []:
        if r["states"] != nb:
            flags.append(f"{r['states']} state{'s' if r['states'] != 1 else ''} at a smoothing of {r['smooth']:g} "
                         f"grid points")
    if nb < 2:
        text = (f"One state along {along}: the {unit}' coordinates form a single basin at this precision; no order "
                f"or route.")
        return dict(text=text, states=nb, populations=[1.0] if nb else [], fragile=flags)
    pops = [b["population"] for b in B]
    errs = [b["population_err"] or 0.0 for b in B]
    parts = [f"state {k + 1} {_pct(p)} ± {100 * e:.1f}" for k, (p, e) in enumerate(zip(pops, errs))]
    ref = int(np.argmax(pops))
    ratio = " : ".join(f"{p / pops[ref]:.2f}" for p in pops)
    dips = []
    for sd in S:
        ea = sd.get("barrier_from_a_err_kT")
        eb = sd.get("barrier_from_b_err_kT")
        dips.append(f"{sd['barrier_from_a_kT']:.2f}" + (f" ± {ea:.2f}" if ea is not None else "") + f" kT from state "
                    f"{sd['a'] + 1}, {sd['barrier_from_b_kT']:.2f}" + (f" ± {eb:.2f}" if eb is not None else "")
                    + f" kT from state {sd['b'] + 1}")
    rep = []
    if unc.get("halves_found"):
        h = unc["halves_found"]
        rep.append("both half sets find them" if all(h) else
                   ("one half set finds them" if any(h) else "neither half set alone finds them"))
    if unc.get("bootstrap"):
        rep.append(f"{unc.get('bootstrap_found', 0)} of {unc['bootstrap']} bootstrap replicas do")
    text = (f"{nb} states along {along}: " + ", ".join(parts) + f" of the {unit} (ratio {ratio}). "
            f"The {what} density dips between them by " + "; ".join(dips) + "."
            + (" " + ("; ".join(rep)).capitalize() + "." if rep else "")
            + (" The number of states depends on the analysis' choices: " + "; ".join(flags) + "." if flags else ""))
    return dict(text=text, states=nb, populations=[round(p, 4) for p in pops], population_err=[round(e, 4) for e in errs],
                ratio=ratio, fragile=flags, replicas=rep)


def profile_density(coef: dict, prof: dict, chains: list | None = None) -> dict:
    """A linear model's chain densities (density_coefficients) along the route profile's points: {chain: [value per
    point]} for the given chains (default all), the median over chains = 1 at each point (density_curves)."""
    if not coef or not prof or not prof.get("z"):
        return {}
    keys = [c for c in (chains or list(coef)) if c in coef]
    cur = density_curves({c: coef[c] for c in coef}, np.asarray(prof["z"], np.float64))
    return {c: [round(float(v), 4) for v in cur[c]] for c in keys}
