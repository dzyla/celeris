# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Wiki figures of the atomic-model pages: modelvalidate, modelmap, fitmodel, modelfromsequence,
interfaces, ligandreport, unexplained, refinemodel. Public models only: the PDB files in tests/data (common.read_atoms)
or entries named with their PDB / EMDB ID and fetched by nobody at draw time - a figure must regenerate without the
network. See common.py for the rules and movies.py / refine.py for worked examples.

Every figure here starts from one simulated reconstruction of bovine pancreatic trypsin inhibitor (BPTI, the
58-residue protein model of PDB 5PTI in tests/data/frag_bpti.pdb, hydrogens left out): the model's density from the
program's own five-Gaussian atoms (celeris.modelval.model_map, each atom's own B), blurred by a further B of B_SIGNAL,
plus independent white noise in two half maps, set so that their FSC crosses 0.143 near TARGET_A. The refinement
figures read that map through RefineModel's own map level (celeris.modelrefine.MapLevel) and restraint library
(celeris.restraints)."""
from __future__ import annotations

import functools
import math

import numpy as np
import torch

import common
from common import figure, new, save
from celeris import plotstyle
from celeris.plotstyle import T

CPU = torch.device("cpu")
APIX = 0.7                 # Å per voxel: RefineModel's map level resamples coarser maps to at most 0.7 Å
PAD_A = 12.0               # Å of solvent around the model
B_SIGNAL = 40.0            # Å^2: the fall-off of the reconstruction's signal beyond the atoms' own B
TARGET_A = 3.0             # half-map FSC 0.143 near here: the map's resolution d
RESIDUE = ("ARG", 39)      # the residue of the target and rotamer figures (a well-ordered surface arginine)


@functools.lru_cache(maxsize=1)
def bpti():
    """(model without hydrogens, its restraint topology)."""
    from celeris import modelval as mv, restraints as rs
    m = mv.read_model(f"{common.DATA}/frag_bpti.pdb")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    return m, rs.build(m)


@functools.lru_cache(maxsize=2)
def maps(seed: int = 5):
    """(truth, half 1, half 2, origin): the box n^3 at APIX Å, origin in Å (the model's frame)."""
    from celeris import modelval as mv
    m, _ = bpti()
    n = int((np.ptp(m.xyz, axis=0).max() + 2 * PAD_A) / APIX) // 2 * 2
    o = m.xyz.mean(0) - (n // 2) * APIX
    truth = mv.model_map(m, n, APIX, o).numpy().astype(float)
    s = np.arange(n // 2 + 2) / (n * APIX)
    truth = common.filter_shells(truth, np.exp(-B_SIGNAL * s ** 2 / 4))
    p = common.shell_power(truth)
    i = int(round(n * APIX / TARGET_A))
    noise_p = np.full(len(s), 6.0 * p[i - 1:i + 2].mean())            # half-map SNR 1/6 (FSC 0.143) at TARGET_A
    g = common.rng(seed)
    h = [truth + common.shell_noise(n, noise_p, g) for _ in range(2)]
    return truth, h[0], h[1], o


@functools.lru_cache(maxsize=8)
def level(res: float, blur=None, noise_free: bool = False):
    """RefineModel's map level (cut, blurred, z-scored at the atoms) of the full map (the halves' mean), or of the
    noise-free map (the model's own density), at resolution res."""
    from celeris import modelrefine as mr
    m, Tp = bpti()
    truth, h1, h2, o = maps()
    x = torch.as_tensor(Tp.x0, dtype=torch.float32)
    return mr.MapLevel(truth if noise_free else 0.5 * (h1 + h2), APIX, o, res, x, CPU, blur=blur)


def residue_atoms(Tp, name=RESIDUE):
    """{atom name: index} of the residue (name, number)."""
    m, _ = bpti()
    for r, at in enumerate(Tp.res_atoms):
        if Tp.res_name[r] == name[0]:
            i = next(iter(at.values()))
            if int(m.resseq[i]) == name[1]:
                return r, dict(at)
    raise KeyError(name)


def zweights(Tp) -> np.ndarray:
    """Atomic number over the model's mean (the map target's per-atom weight)."""
    from celeris.modelrefine import Z
    z = np.array([Z.get(str(e).upper(), 6) for e in Tp.el], float)
    return z / z.mean()


def plane_axes(p: np.ndarray):
    """Centre and the two main axes of a set of points (their best plane)."""
    c = p.mean(0)
    _, _, vt = np.linalg.svd(p - c)
    return c, vt[0], vt[1], vt[2]


def plane_image(lv, c, u, v, w, half: float = 6.0, step: float = 0.075, depth: float = 0.8):
    """The level's map on the plane c + a u + b v (a, b in -half .. half Å), the maximum over +-depth along w."""
    g = np.arange(-half, half + 1e-9, step)
    A, B = np.meshgrid(g, g, indexing="xy")
    best = None
    for t in np.linspace(-depth, depth, 5):
        pts = c + A[..., None] * u + B[..., None] * v + t * w
        val = lv.rho(torch.as_tensor(pts.reshape(-1, 3), dtype=torch.float32)).numpy().reshape(A.shape)
        best = val if best is None else np.maximum(best, val)
    return best, g


def bonds_within(Tp, idx):
    s = set(idx)
    return [(int(a), int(b)) for a, b in Tp.bonds if int(a) in s and int(b) in s]


def draw_residue(ax, Tp, xyz, idx, c, u, v, color, lw=1.6, ms=3.5, z=3):
    p = (xyz - c)
    for a, b in bonds_within(Tp, idx):
        ax.plot([p[a] @ u, p[b] @ u], [p[a] @ v, p[b] @ v], color=color, lw=lw, solid_capstyle="round", zorder=z)
    q = p[list(idx)]
    ax.plot(q @ u, q @ v, "o", color=color, ms=ms, zorder=z + 1)


def sample(lv, pts) -> np.ndarray:
    return lv.rho(torch.as_tensor(np.asarray(pts).reshape(-1, 3), dtype=torch.float32)).numpy()


def sphere_dirs(n: int = 64) -> np.ndarray:
    """n directions spread evenly on the sphere (Fibonacci)."""
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z * z)
    a = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([r * np.cos(a), r * np.sin(a), z], 1)


@figure("refinemodel-target", pages=("refinemodel",))
@plotstyle.themed
def refinemodel_target(path):
    """The map term of one residue: the map and the model's density at and between its atoms, and the term against a
    rigid shift of the residue at the three blur levels (the cascade's wide and narrow basins)."""
    m, Tp = bpti()
    r, at = residue_atoms(Tp)
    order = [a for a in ("N", "CA", "CB", "CG", "CD", "NE", "CZ", "NH1") if a in at]
    idx = [at[a] for a in order]
    x0 = Tp.x0.astype(float)
    zw = zweights(Tp)
    d = TARGET_A
    lv_map, lv_model = level(d, 0.15), level(d, 0.15, True)
    c, u, v, w = plane_axes(x0[idx])
    img, g = plane_image(lv_map, c, u, v, w)

    fig = plotstyle.plt.figure(figsize=(7.2, 4.7))
    gs = fig.add_gridspec(2, 2, width_ratios=(1.0, 1.45), left=0.015, right=0.985, top=0.93, bottom=0.1,
                          wspace=0.2, hspace=0.55)
    a_im = fig.add_subplot(gs[:, 0])
    hi = np.percentile(img, 99.5)
    a_im.imshow(img, cmap=plotstyle.GRAY, origin="lower", extent=(g[0], g[-1], g[0], g[-1]), vmin=-0.3 * hi,
                vmax=hi, interpolation="none")
    draw_residue(a_im, Tp, x0, list(at.values()), c, u, v, T.series[0])
    for a, dx, dy in (("CA", 0.0, -0.75), ("CZ", 0.0, 0.55)):
        p = x0[at[a]] - c
        a_im.text(p @ u + dx, p @ v + dy, a, color=T.series[0], fontsize=8, ha="center",
                  va="bottom" if dy > 0 else "top", bbox=dict(boxstyle="round,pad=0.12", fc=T.surface, ec="none",
                                                              alpha=0.8))
    plotstyle.image_axes(a_im)
    a_im.set_title("Arg 39 in the map (blurred, z-scored)", fontsize=9, loc="center")
    a_im.plot([g[0] + 0.6, g[0] + 2.6], [g[0] + 0.6] * 2, color=T.ink, lw=2)
    a_im.text(g[0] + 1.6, g[0] + 0.9, "2 Å", color=T.ink, fontsize=8, ha="center", va="bottom")

    # along the residue: a path through its atoms, N -> CA -> ... -> NH1
    ax = fig.add_subplot(gs[0, 1])
    seg = [np.linspace(x0[a], x0[b], 25, endpoint=False) for a, b in zip(idx[:-1], idx[1:])] + [x0[idx[-1]][None]]
    pts = np.concatenate(seg)
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    ax.plot(arc, sample(lv_model, pts), color=T.ink3, lw=1.3, ls="--", label="the model's own density")
    ax.plot(arc, sample(lv_map, pts), color=T.series[0], lw=1.6, label="the map")
    at_arc = arc[[25 * k for k in range(len(idx) - 1)] + [len(arc) - 1]]
    ax.plot(at_arc, sample(lv_map, x0[idx]), "o", color=T.series[0], ms=4)
    ax.set_xticks(at_arc, order, fontsize=8)
    ax.set_xlim(arc[0] - 0.2, arc[-1] + 0.2)
    ax.set_ylabel("map value (z)")
    ax.set_xlabel("along N - CA - CB - ... - NH1 (atoms 1.3 - 1.5 Å apart)", fontsize=8.5)
    plotstyle.grid_y(ax)
    common.legend(ax, loc="lower left", ncol=2)
    ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))

    # the target of all the residue's atoms against a rigid move of the residue, averaged over 64 directions
    ax = fig.add_subplot(gs[1, 1])
    t = np.linspace(0, 4, 41)
    every = list(at.values())
    xr, zr = x0[every], zw[every]
    dirs = sphere_dirs(64)
    for (res, blur, name), col in zip(((2 * d, None, "2d = 6 Å"), (1.4 * d, None, "1.4d = 4.2 Å"),
                                       (d, 0.15, "d = 3 Å, the last")), (T.series[2], T.series[1], T.series[0])):
        lv = level(res, blur)
        pts = xr[None, None] + t[:, None, None, None] * dirs[None, :, None, :]          # (shift, dir, atom, 3)
        val = (sample(lv, pts).reshape(len(t), len(dirs), len(every)) * zr).sum(-1) / zr.sum()
        prof = val.mean(1)
        ax.plot(t, prof, color=col, lw=1.7, label=f"level {name}")
    ax.set_xlim(0, t[-1])
    ax.set_xlabel("the residue moved by (Å), in any direction")
    ax.set_ylabel(r"map term $\sum \tilde{z}_i \hat{\rho}(x_i) \,/ \sum \tilde{z}_i$", fontsize=8.5)
    plotstyle.grid_y(ax)
    common.legend(ax, loc="lower left")
    save(fig, path)


def restraint_row(Tp, kind: str, atoms):
    """(target, sigma) of the bond or angle between these atom indices in the topology (the library's fixed values)."""
    if kind == "bond":
        for k, (a, b) in enumerate(Tp.bonds):
            if {int(a), int(b)} == set(atoms):
                return tuple(Tp.bond_v[k][:2])
    else:
        for k, (a, b, c) in enumerate(Tp.angles):
            if int(b) == atoms[1] and {int(a), int(c)} == {atoms[0], atoms[2]}:
                return tuple(Tp.ang_v[k][:2])
    raise KeyError(atoms)


def cdl_angle(phi: float, psi: float, term: str = "NAC", cls: str = "NonPGIV_nonxpro"):
    """(target, sigma) of a backbone angle in the conformation-dependent library at (phi, psi), binned to 10 degrees
    as restraints.cdl_update bins it."""
    from celeris import restraints as rs
    table, classes = rs.cdl_table()
    ip, iq = (round(phi / 10) + 18) % 36, (round(psi / 10) + 18) % 36
    return tuple(table[classes.index(cls), ip, iq, rs.CDL_TERMS.index(term)])


@figure("refinemodel-restraints", pages=("refinemodel",))
@plotstyle.themed
def refinemodel_restraints(path):
    """Three geometry terms as energies: a peptide bond, the N-CA-C angle (the library's fixed target and the CDL's at
    two conformations) and the Ramachandran term of the general class, with BPTI's residues."""
    from celeris import restraints as rs
    m, Tp = bpti()
    a, b = Tp.res_atoms[9], Tp.res_atoms[10]                 # Tyr 10 - Thr 11
    d0, sd = restraint_row(Tp, "bond", (a["C"], b["N"]))
    t0, st = restraint_row(Tp, "angle", (a["N"], a["CA"], a["C"]))
    fig = plotstyle.plt.figure(figsize=(7.2, 3.4))
    w = 0.235
    a1 = fig.add_axes([0.075, 0.33, w, 0.58])
    a2 = fig.add_axes([0.075 + w + 0.065, 0.33, w, 0.58])
    a3 = fig.add_axes([0.685, 0.33, 0.24, 0.58])
    # the bond
    d = np.linspace(d0 - 0.06, d0 + 0.06, 300)
    a1.plot(d, ((d - d0) / sd) ** 2, color=T.series[0], lw=1.7)
    a1.axvline(d0, color=T.ink3, lw=0.8, ls=":")
    a1.set_ylim(0, 12)
    a1.set_xlim(d[0], d[-1])
    a1.set_xticks([1.28, 1.30, 1.32, 1.34, 1.36, 1.38], ["1.28", "", "1.32", "", "1.36", ""])
    a1.set_xlabel("C - N distance (Å)")
    a1.set_ylabel(r"energy, $((x - x_0)/\sigma)^2$")
    a1.set_title("peptide bond", fontsize=9, loc="left")
    a1.text(0.5, -0.33, f"target $d_0$ = {d0:.3f} Å, $\\sigma$ = {sd:.3f} Å", transform=a1.transAxes, fontsize=8,
            color=T.ink2, ha="center", va="top")
    plotstyle.grid_y(a1)
    # the angle: the library's fixed target and the CDL at a helix and a strand residue
    th = np.linspace(100, 122, 400)
    a2.plot(th, ((th - t0) / st) ** 2, color=T.ink3, lw=1.3, ls="--", label=f"fixed: {t0:.1f} ± {st:.1f}°")
    for (ph, ps, name), col in (((-60, -40, "CDL, helix"), T.series[0]), ((-120, 130, "CDL, strand"), T.series[2])):
        c0, cs = cdl_angle(ph, ps)
        a2.plot(th, ((th - c0) / cs) ** 2, color=col, lw=1.7, label=f"{name}: {c0:.1f} ± {cs:.1f}°")
    a2.set_ylim(0, 12)
    a2.set_xlim(th[0], th[-1])
    a2.set_xlabel("N - CA - C angle (°)")
    a2.set_title("backbone angle", fontsize=9, loc="left")
    plotstyle.grid_y(a2)
    common.legend(a2, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    # the Ramachandran term, general class, and the model's general-class residues
    S = rs.rama_surfaces()[0]                                  # (phi, psi) on 2-degree cells, -K ln P
    im = a3.imshow(S.T, origin="lower", extent=(-180, 180, -180, 180), cmap=T.density.reversed(), vmin=0, vmax=12,
                   interpolation="none", aspect="equal")
    tt = rs.Tensors(Tp, CPU)
    x = torch.as_tensor(Tp.x0)
    ph = (rs.dihedral(x[tt.phi]) * 180 / math.pi).numpy()
    ps = (rs.dihedral(x[tt.psi]) * 180 / math.pi).numpy()
    gen = np.asarray(Tp.rama_cls) == "general"
    a3.plot(ph[gen], ps[gen], "o", ms=3.2, mfc=T.series[1], mec=T.surface, mew=0.5)
    a3.set_xticks([-180, -90, 0, 90, 180])
    a3.set_yticks([-180, -90, 0, 90, 180])
    a3.set_xlabel(r"$\phi$ (°)")
    a3.set_ylabel(r"$\psi$ (°)", labelpad=1)
    a3.set_title("Ramachandran", fontsize=9, loc="left")
    a3.text(0.5, -0.33, "dots: the model's residues", transform=a3.transAxes, fontsize=8, color=T.ink2, ha="center",
            va="top")
    cb = fig.colorbar(im, ax=a3, fraction=0.05, pad=0.03)
    cb.set_label(r"energy, $-K \ln P$", fontsize=8)
    cb.ax.tick_params(labelsize=8)
    save(fig, path)


def rotamer_poses(Tp, x, r: int):
    """Every Top8000 rotamer of residue r, built as RefineModel's rotamer search builds them (the side chain turned
    about its chi bonds to the rotamer's centre): (atom indices N, CA, CB, side..., poses (K, atoms, 3), rows)."""
    from celeris import restraints as rs
    from celeris.modelrefine import _downstream, _rot
    name = str(Tp.res_name[r])
    lib = rs.library()
    rows = lib["rotamers"][name]
    mon = lib["monomers"][name]
    names = list(mon["atoms"])
    bonds = [(names[a], names[b]) for a, b, _, _ in mon["bonds"]]
    side = [a for a in names if a not in ("N", "CA", "C", "O", "CB") and a in Tp.res_atoms[r]]
    local = ["N", "CA", "CB", *side]
    idx = [Tp.res_atoms[r][a] for a in local]
    pos = {a: i for i, a in enumerate(local)}
    Q = torch.as_tensor(np.repeat(x[idx][None], len(rows), 0), dtype=torch.float64)
    mus = torch.as_tensor([row[2] for row in rows], dtype=torch.float64) * math.pi / 180
    for k, c in enumerate(rs.CHI[name]):
        a, b, c2, d = (pos[q] for q in c.split())
        mv_ = [pos[q] for q in _downstream(bonds, local, local[b], local[c2]) if q in pos]
        cur = rs.dihedral(torch.stack([Q[:, a], Q[:, b], Q[:, c2], Q[:, d]], 1))
        ax = torch.nn.functional.normalize(Q[:, c2] - Q[:, b], dim=-1)
        o = Q[:, b]
        Q[:, mv_] = _rot(Q[:, mv_], o[:, None], ax[:, None], (mus[:, k] - cur)[:, None].expand(-1, len(mv_)))
    return idx, Q.numpy(), rows


def chis(Tp, x, r: int) -> np.ndarray:
    from celeris import restraints as rs
    name = str(Tp.res_name[r])
    at = Tp.res_atoms[r]
    q = torch.as_tensor(np.stack([[x[at[a]] for a in c.split()] for c in rs.CHI[name]]))
    return (rs.dihedral(q) * 180 / math.pi).numpy()


@functools.lru_cache(maxsize=1)
def rotamer_case():
    """Arg 39 put into the most frequent Top8000 rotamer whose chi1 differs from the deposited one (a misbuilt side
    chain), every rotamer's shortlist score as rotamer_search computes it (z-weighted map at the side-chain atoms past
    CB, less 3 x the squared overlaps with the 160 nearest atoms of other residues), and the search's own result."""
    from celeris import modelrefine as mr
    from celeris.restraints import RADII
    m, Tp = bpti()
    x0 = Tp.x0.astype(float)
    r, _ = residue_atoms(Tp)
    idx, Q, rows = rotamer_poses(Tp, x0, r)
    freq = np.array([row[1] for row in rows])
    chi1_dep = rows[int(np.argmin(np.sqrt(((Q[:, 3:] - x0[idx[3:]]) ** 2).sum(-1).mean(-1))))][0][0]
    wrong = max((k for k in range(len(rows)) if rows[k][0][0] != chi1_dep), key=lambda k: freq[k])
    x = x0.copy()
    x[idx[3:]] = Q[wrong, 3:]
    lv = level(TARGET_A, 0.15)
    zw = zweights(Tp)[idx[3:]]
    others = np.flatnonzero(np.asarray(Tp.atom_res) != r)
    near = others[np.argsort(np.linalg.norm(x[others] - x[idx[1]], axis=1))[:160]]
    r_env = np.array([RADII.get(str(Tp.el[i]).upper(), 1.6) for i in near])
    r_side = np.array([RADII.get(str(Tp.el[i]).upper(), 1.6) for i in idx[3:]])

    def score(side):                                              # side (K, S, 3): (density, overlap penalty)
        rho = sample(lv, side).reshape(side.shape[:2])
        dens = (rho * zw).sum(1) / zw.sum()
        dd = np.linalg.norm(side[:, :, None] - x[near][None, None], axis=-1)
        ov = np.clip(r_side[None, :, None] + r_env[None, None] - 0.75 - dd, 0, None)
        return dens, 3.0 * (ov ** 2).sum((1, 2))
    dens, pen = score(Q[:, 3:])
    d_now, p_now = score(x[idx[3:]][None])
    X, info = mr.rotamer_search(mr.Energy(Tp, CPU), torch.as_tensor(x, dtype=torch.float32), lv, w_map=30.0)
    X = X.numpy()
    rms = lambda a: float(np.sqrt(((a[idx[3:]] - x0[idx[3:]]) ** 2).sum(1).mean()))     # noqa: E731
    return dict(r=r, idx=idx, Q=Q, rows=rows, freq=freq, wrong=wrong, x=x, x_after=X, dens=dens, pen=pen,
                score=dens - pen, now=float(d_now[0] - p_now[0]),
                rms_before=rms(x), rms_after=rms(X), moved=info["moved"])


@figure("refinemodel-rotamer", pages=("refinemodel",))
@plotstyle.themed
def refinemodel_rotamer(path):
    """The rotamer search on one misbuilt side chain: the candidates over the map, and their shortlist scores against
    their frequency in the library (the density decides, not the frequency)."""
    m, Tp = bpti()
    c_ = rotamer_case()
    idx, Q, rows, freq = c_["idx"], c_["Q"], c_["rows"], c_["freq"]
    x0 = Tp.x0.astype(float)
    best = int(np.argmax(c_["score"]))
    lv = level(TARGET_A, 0.15)
    c, u, v, w = plane_axes(x0[idx])
    img, g = plane_image(lv, c, u, v, w, half=7.0, depth=1.2)
    fig = plotstyle.plt.figure(figsize=(7.2, 3.6))
    a_im = fig.add_axes([0.01, 0.04, 0.38, 0.8])
    ax = fig.add_axes([0.5, 0.14, 0.48, 0.62])
    hi = np.percentile(img, 99.5)
    a_im.imshow(img, cmap=plotstyle.GRAY, origin="lower", extent=(g[0], g[-1], g[0], g[-1]), vmin=-0.3 * hi,
                vmax=hi, interpolation="none")
    for k in np.argsort(-c_["score"])[1:11]:
        y = c_["x"].copy()
        y[idx[3:]] = Q[k, 3:]
        draw_residue(a_im, Tp, y, idx, c, u, v, T.ink3, lw=0.8, ms=0, z=2)
    draw_residue(a_im, Tp, c_["x"], idx, c, u, v, T.series[1], lw=1.6, ms=3, z=4)
    draw_residue(a_im, Tp, c_["x_after"], idx, c, u, v, T.series[0], lw=1.8, ms=3.5, z=5)
    a_im.set_xlim(g[0], g[-1])
    a_im.set_ylim(g[0], g[-1])
    plotstyle.image_axes(a_im)
    a_im.set_title("Arg 39: start (orange), result (blue)", fontsize=9, loc="center")
    a_im.plot([g[0] + 0.6, g[0] + 2.6], [g[0] + 0.6] * 2, color=T.ink, lw=2)
    a_im.text(g[0] + 1.6, g[0] + 0.9, "2 Å", color=T.ink, fontsize=8, ha="center", va="bottom")

    f = 100 * freq
    clash = c_["pen"] > 0.5
    others = np.array([k for k in range(len(rows)) if k not in (best, c_["wrong"])])
    o_ok, o_cl = others[~clash[others]], others[clash[others]]
    ax.plot(f[o_ok], c_["dens"][o_ok], "o", ms=3.8, color=T.ink3, label="other rotamers")
    ax.plot(f[o_cl], c_["dens"][o_cl], "o", ms=3.8, mfc="none", mec=T.ink3, mew=0.9,
            label="others, overlapping neighbours")
    ax.plot(f[c_["wrong"]], c_["dens"][c_["wrong"]], "o", ms=6.5, color=T.series[1],
            label=f"start: {rows[c_['wrong']][0]}")
    ax.plot(f[best], c_["dens"][best], "o", ms=6.5, color=T.series[0], label=f"best score: {rows[best][0]}")
    ax.axhline(c_["now"] + 0.25, color=T.ink3, lw=0.9, ls=":")
    ax.text(0.0115, c_["now"] + 0.3, "the start's score + 0.25", fontsize=8, color=T.ink2, va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(0.01, 30)
    ax.set_xticks([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"])
    ax.set_ylim(min(-0.6, c_["dens"].min() - 0.2), c_["dens"].max() + 0.5)
    ax.set_xlabel("frequency of the rotamer in the library (%)")
    ax.set_ylabel(r"map at the side chain, $\sum \tilde{z}_i \hat{\rho}(x_i) / \sum \tilde{z}_i$", fontsize=8.5)
    plotstyle.grid_y(ax)
    common.legend(ax, loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncol=2, columnspacing=1.0, handletextpad=0.3)
    save(fig, path)


@figure("model-map-fsc", pages=("modelvalidate",))
@plotstyle.themed
def model_map_fsc(path):
    """ModelValidate's map-model FSC on the simulated BPTI map: the deposited model, the same model with random
    coordinate errors, and the curve the half maps predict for a perfect model."""
    from celeris import modelval as mv
    from celeris.maputil import resolution_from_fsc
    m, _ = bpti()
    truth, h1, h2, o = maps()
    full = torch.as_tensor(0.5 * (h1 + h2), dtype=torch.float32)
    halves = [torch.as_tensor(h, dtype=torch.float32) for h in (h1, h2)]
    quiet = lambda *a, **k: None                                       # noqa: E731
    g = common.rng(3)
    bad = mv.subset(m, np.arange(len(m)))
    bad.xyz = m.xyz + g.normal(size=m.xyz.shape) * (0.6 / math.sqrt(3))      # 0.6 Å rms per atom
    good_r = mv.validate(full, m, APIX, *halves, origin_a=o, q=False, log=quiet)
    bad_r = mv.validate(full, bad, APIX, *halves, origin_a=o, q=False, log=quiet)
    box_a = good_r["box_a"]
    fig, ax = new(3.6)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.95, bottom=0.14)
    marks = [r for r in (20, 10, 6, 5, 4, 3, 2.5, 2, 1.7) if 1 / r <= 1 / (2 * APIX) + 1e-9]
    ax.set_xticks([1 / r for r in marks], [f"{r:g}" for r in marks])
    ax.set_xlabel("resolution (Å)")
    ax.set_ylabel("Fourier shell correlation")
    ax.axhline(0.5, color=T.ink3, lw=0.8, ls=":")
    ax.text(1 / 1.6 - 0.004, 0.515, "0.5", ha="right", va="bottom", fontsize=8, color=T.ink3)
    ax.axhline(0, color=T.axis, lw=0.8)
    c = good_r["curves"]
    s = np.arange(len(c["map_model_masked"])) / box_a
    ax.plot(s, c["expected_map_model"], color=T.ink3, lw=1.3, ls="--",
            label=r"expected of a perfect model, $\sqrt{2F_{half}/(1+F_{half})}$")
    for r_, col, name in ((good_r, T.series[0], "the model"),
                          (bad_r, T.series[1], "the model, atoms off by 0.6 Å rms")):
        f = r_["curves"]["map_model_masked"]
        d5 = resolution_from_fsc(f, box_a, 0.5)
        ax.plot(s, f, color=col, lw=1.8, label=f"{name}: FSC 0.5 at {d5:.2f} Å")
    ax.set_xlim(0, 1 / 1.6)
    ax.set_ylim(-0.1, 1.03)
    plotstyle.grid_y(ax)
    common.legend(ax, loc="lower left")
    save(fig, path)


def simulated_prediction(seed: int = 7):
    """A predicted aligned error matrix and pLDDT of a made-up 240-residue protein: three domains (1 - 85, 101 - 170,
    176 - 225) joined by a flexible linker (86 - 100) and a short hinge, with a disordered C-terminal tail. Within a
    domain the error is 1 - 4 Å, between domains 12 - 25 Å; the second and third domains pack loosely (8 - 11 Å)."""
    g = common.rng(seed)
    n = 240
    dom = np.full(n, -1)
    for k, (a, b) in enumerate(((0, 85), (100, 170), (175, 225))):
        dom[a:b] = k
    plddt = np.where(dom >= 0, 88 + 6 * g.standard_normal(n).clip(-1.5, 1.5), 42 + 8 * g.standard_normal(n))
    plddt[170:175] = 72 + 3 * g.standard_normal(5)                 # the hinge: confident, but between domains
    pair = np.array([[2.5, 18.0, 22.0], [18.0, 2.0, 9.5], [22.0, 9.5, 2.5]])
    base = np.where((dom[:, None] >= 0) & (dom[None] >= 0), pair[dom[:, None].clip(0), dom[None].clip(0)], 26.0)
    hinge = slice(170, 175)
    base[hinge, :] = np.minimum(base[hinge, :], np.where(dom >= 1, 6.0, 26.0)[None])
    base[:, hinge] = np.minimum(base[:, hinge], np.where(dom >= 1, 6.0, 26.0)[:, None])
    base[hinge, hinge] = 3.0
    off = np.abs(np.arange(n)[:, None] - np.arange(n)[None])
    pae = base * (1 + 0.12 * g.standard_normal((n, n))) + np.where(off < 3, -1.5, 0.0)
    pae = np.clip(pae, 0.3, 31.75)
    np.fill_diagonal(pae, 0.25)
    return pae, np.clip(plddt, 20, 98)


@figure("modelfromsequence-pae", pages=("modelfromsequence",), ext="png")
@plotstyle.themed
def modelfromsequence_pae(path):
    """The PAE domains of a simulated prediction: the PAE matrix with the domains fragments.pae_domains finds, and the
    pLDDT with the confidence cut."""
    from celeris.fragments import pae_domains
    pae, plddt = simulated_prediction()
    keep = np.flatnonzero(plddt >= 70)
    lab = pae_domains(pae, keep, cutoff=5.0)
    fig = plotstyle.plt.figure(figsize=(7.2, 3.5))
    ax = fig.add_axes([0.095, 0.14, 0.34, 0.74])
    cax = fig.add_axes([0.45, 0.14, 0.015, 0.74])
    a2 = fig.add_axes([0.64, 0.14, 0.34, 0.74])
    n = len(plddt)
    im = ax.imshow(pae, cmap=T.density.reversed(), vmin=0, vmax=30, origin="upper", extent=(0.5, n + 0.5, n + 0.5, 0.5),
                   interpolation="none")
    cols = (T.series[1], T.series[2], T.series[4])          # not blue: the matrix is drawn in the blue ramp
    for k in np.unique(lab):
        r = keep[lab == k] + 1
        a, b = r.min() - 0.5, r.max() + 0.5
        ax.add_patch(plotstyle.plt.Rectangle((a, a), b - a, b - a, fill=False, ec=cols[k % 3], lw=1.6))
    ax.set_xlabel("residue $j$, whose error is given")
    ax.set_ylabel("aligned on residue $i$")
    ax.set_title("predicted aligned error", fontsize=9, loc="left")
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("PAE (Å)", fontsize=8)
    cb.ax.tick_params(labelsize=8)
    x = np.arange(1, n + 1)
    a2.plot(x, plddt, color=T.ink3, lw=1.0)
    for k in np.unique(lab):
        r = keep[lab == k]
        a2.plot(r + 1, plddt[r], "o", ms=2.2, color=cols[k % 3],
                label=f"domain {k + 1}: residues {r.min() + 1} - {r.max() + 1}")
    a2.axhline(70, color=T.ink3, lw=0.9, ls=":")
    a2.text(n, 68, "plddt_min 70", ha="right", va="top", fontsize=8, color=T.ink2)
    a2.set_xlim(0, n + 1)
    a2.set_ylim(0, 100)
    a2.set_xlabel("residue")
    a2.set_ylabel("pLDDT")
    plotstyle.grid_y(a2)
    common.legend(a2, loc="lower left")
    save(fig, path)


DELETED = (44, 46)          # the residues left out of the model in the unexplained-density figure (Asn 44 - Lys 46)


@functools.lru_cache(maxsize=1)
def unexplained_case():
    """UnexplainedDensity's analysis (celeris.unexplained.analyse, defaults) of the simulated BPTI half maps against the
    model without residues DELETED."""
    from celeris import modelval as mv, unexplained as ux
    m, _ = bpti()
    truth, h1, h2, o = maps()
    num = m.resseq.astype(int)
    gone = (num >= DELETED[0]) & (num <= DELETED[1])
    r = ux.analyse(half1=h1, half2=h2, model=mv.subset(m, ~gone), apix=APIX, origin=o, res=TARGET_A,
                   log=lambda *a, **k: None)
    return m, gone, r, o


def grid_plane(vol, o, c, u, v, w, half=8.0, step=0.1, depth=0.0, order=1):
    """A map on the grid (z, y, x; voxel = (x - o) / APIX) sampled on the plane c + a u + b v (order 1: linear, 0:
    nearest), the maximum over +-depth along w."""
    from scipy.ndimage import map_coordinates
    g = np.arange(-half, half + 1e-9, step)
    A, B = np.meshgrid(g, g, indexing="xy")
    best = None
    for t in (np.linspace(-depth, depth, 5) if depth > 0 else (0.0,)):
        p = (c + A[..., None] * u + B[..., None] * v + t * w - o) / APIX
        val = map_coordinates(np.asarray(vol, float), [p[..., 2], p[..., 1], p[..., 0]], order=order, mode="nearest")
        best = val if best is None else np.maximum(best, val)
    return best, g


@figure("unexplained-deleted", pages=("unexplained",), ext="png")
@plotstyle.themed
def unexplained_deleted(path):
    """The map and the difference z-map where three residues were left out of the model, with the blob outline."""
    m, gone, r, o = unexplained_case()
    truth, h1, h2, _ = maps()
    xyz = m.xyz.astype(float)
    c, u, v, w = plane_axes(xyz[gone])
    y, g = grid_plane(0.5 * (h1 + h2), o, c, u, v, w, depth=1.0)
    z, _ = grid_plane(r["z"], o, c, u, v, w, depth=1.0)
    fig = plotstyle.plt.figure(figsize=(7.2, 3.55))
    axes = [fig.add_axes([0.01, 0.03, 0.42, 0.85]), fig.add_axes([0.47, 0.03, 0.42, 0.85])]
    cax = fig.add_axes([0.905, 0.08, 0.017, 0.75])
    hi = np.percentile(y, 99.5)
    axes[0].imshow(y, cmap=plotstyle.GRAY, origin="lower", extent=(g[0], g[-1], g[0], g[-1]), vmin=-0.3 * hi, vmax=hi,
                   interpolation="none")
    zl = 40.0
    im = axes[1].imshow(z, cmap=T.diverging_cmap, origin="lower", extent=(g[0], g[-1], g[0], g[-1]), vmin=-zl,
                        vmax=zl, interpolation="none")
    blob, _ = grid_plane((np.asarray(r["labels"]) > 0).astype(float), o, c, u, v, w, depth=1.0, order=0)
    axes[1].contour(g, g, blob, levels=[0.5], colors=[T.ink], linewidths=1.0)
    near = np.abs((xyz - c) @ w) < 2.0
    inside = (np.abs((xyz - c) @ u) < 8) & (np.abs((xyz - c) @ v) < 8)
    for ax, col_gone in zip(axes, (T.series[1], T.ink)):
        for sel, col, ms in ((near & inside & ~gone, T.ink3, 2.6), (gone, col_gone, 3.2)):
            p = xyz[sel] - c
            ax.plot(p @ u, p @ v, "o", ms=ms, color=col, mec=T.surface, mew=0.4)
        ax.set_xlim(g[0], g[-1])
        ax.set_ylim(g[0], g[-1])
        plotstyle.image_axes(ax)
        ax.plot([g[0] + 0.8, g[0] + 3.8], [g[0] + 0.8] * 2, color=T.ink, lw=2)
        ax.text(g[0] + 2.3, g[0] + 1.1, "3 Å", color=T.ink, fontsize=8, ha="center", va="bottom")
    axes[0].set_title("the map (half maps' mean)", fontsize=9, loc="center")
    axes[1].set_title("difference z and the detected blob", fontsize=9, loc="center")
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("z (noise sd)", fontsize=8)
    cb.ax.tick_params(labelsize=8)
    save(fig, path)


# ------------------------------------------------------------------------------------------------ map-to-model
# Two public maps built by Structor (weights structor-w2, its run settings, sequences given, half maps on the map's
# grid): EMD-36723 (2.45 Å, PDB 8JY8) and EMD-42797 (3.72 Å, PDB 8UYA), both CC0 (EMDB / wwPDB).
# tests/data/structor_emd*.npz.gz hold what the figures draw: the map's maximum over a 24 Å slab along z (8-bit,
# cropped to the models, binned to at most 320 px), the deposited C-alphas, the trace's kept and pruned C-alphas with
# their keep scores (the second stage's keep probability), and the refined model's C-alphas with per-residue Q-score
# (ModelValidate), keep score (refined_detector) and naming (0 sequence, 1 network guess, 2 poly-Ala). All coordinates
# in Å from the map's voxel 0.
MTM_MAPS = ("emd36723", "emd42797")


def mtm_data(name):
    import gzip
    import io
    with gzip.open(f"{common.DATA}/structor_{name}.npz.gz", "rb") as f:
        z = np.load(io.BytesIO(f.read()))
    return {k: z[k] for k in z.files}


def _near(a, b, r=3.0):
    """Per point of a: within r Å of any point of b."""
    from scipy.spatial import cKDTree
    if not len(a):
        return np.zeros(0, bool)
    return cKDTree(b).query(a, k=1)[0] <= r


@figure("map-to-model-trace", pages=("map-to-model",), ext="png")
@plotstyle.themed
def map_to_model_trace(path):
    """Each map's slab with the deposited C-alphas, the trace (placed in the sequence / not) and the pruned fragments."""
    fig = plotstyle.plt.figure(figsize=(7.2, 4.05))
    axes = [fig.add_axes([0.005, 0.17, 0.49, 0.75]), fig.add_axes([0.505, 0.17, 0.49, 0.75])]
    handles = None
    for ax, name in zip(axes, MTM_MAPS):
        d = mtm_data(name)
        z0, z1 = (float(v) for v in d["slab_z_a"])
        img, o, s = d["image"].astype(float) / 255.0, d["image_origin_a"], float(d["image_step_a"])
        h, w = img.shape
        ext = (o[0], o[0] + w * s, o[1], o[1] + h * s)
        ax.imshow(img, cmap=plotstyle.GRAY if T.name == "dark" else plotstyle.GRAY.reversed(), origin="lower",
                  extent=ext, vmin=0, vmax=1.15, interpolation="bilinear")
        ins = lambda p: (p[:, 2] >= z0) & (p[:, 2] <= z1)          # noqa: E731
        dep = d["deposited_ca"]
        hd = ax.plot(*dep[ins(dep)][:, :2].T, "o", ms=2.0, color=T.ink3, mew=0, zorder=2)[0]
        rc, ch, num = d["refined_ca"], d["refined_chain"], d["refined_num"]
        named = d["refined_named"]
        for c in np.unique(ch):
            k = np.flatnonzero(ch == c)
            k = k[np.argsort(num[k])]
            for a, b in zip(k[:-1], k[1:]):
                if num[b] == num[a] + 1 and ins(rc[[a, b]]).all() and np.linalg.norm(rc[a] - rc[b]) < 4.5:
                    col = T.series[0] if named[a] == 0 and named[b] == 0 else T.series[2]
                    ax.plot(*rc[[a, b], :2].T, "-", color=col, lw=1.3, zorder=3, solid_capstyle="round")
        sel = ins(rc)
        hs = ax.plot(*rc[sel & (named == 0)][:, :2].T, "o", ms=2.6, color=T.series[0], mew=0, zorder=4)[0]
        hu = ax.plot(*rc[sel & (named != 0)][:, :2].T, "o", ms=2.6, color=T.series[2], mew=0, zorder=4)[0]
        pr = d["pruned_ca"]
        hp = ax.plot(*pr[ins(pr)][:, :2].T, "x", ms=4.0, mew=1.1, color=T.series[1], zorder=5)[0]
        handles = (hd, hs, hu, hp)
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_aspect("equal")
        plotstyle.image_axes(ax)
        x0, y0 = ext[0] + 4, ext[2] + 4
        ax.plot([x0, x0 + 20], [y0, y0], color=T.ink, lw=2, zorder=6)
        ax.text(x0 + 10, y0 + 1.5, "20 Å", color=T.ink, fontsize=8, ha="center", va="bottom", zorder=6)
        ax.set_title(f"{d['emdb']} ({float(d['resolution_a']):.2f} Å), slab z {z0:.0f} - {z1:.0f} Å", fontsize=9)
    fig.legend(handles, ("deposited C-alpha", "built, placed in the sequence", "built, not placed (poly-Ala)",
                         "pruned fragment"), loc="lower center", ncol=4, fontsize=8, frameon=False,
               handletextpad=0.3, columnspacing=1.2)
    save(fig, path)


@figure("map-to-model-residues", pages=("map-to-model",))
@plotstyle.themed
def map_to_model_residues(path):
    """Left: share of C-alphas within 3 Å of a deposited C-alpha by keep score, kept vs pruned. Right: per-residue
    Q-score of the refined model along chain A."""
    fig, (a1, a2) = new(3.0, ncols=2, gridspec_kw=dict(wspace=0.3, left=0.085, right=0.985, bottom=0.17, top=0.9))
    edges = np.array([0.04, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    mid = 0.5 * (edges[:-1] + edges[1:])
    for name, col in zip(MTM_MAPS, (T.series[0], T.series[2])):
        d = mtm_data(name)
        dep = d["deposited_ca"]
        for ca, sc, mk, ls, lab in ((d["trace_ca"], d["trace_score"], "o", "-", "kept"),
                                    (d["pruned_ca"], d["pruned_score"], "s", ":", "pruned")):
            ok = _near(ca, dep)
            b = np.clip(np.digitize(sc, edges) - 1, 0, len(mid) - 1)
            n = np.bincount(b, minlength=len(mid))
            y = np.bincount(b, ok.astype(float), minlength=len(mid)) / np.maximum(n, 1)
            m = n >= 5
            a1.plot(mid[m], y[m], ls, marker=mk, ms=3.5, color=col, lw=1.2,
                    mfc=col if lab == "kept" else T.surface, label=f"{d['emdb']}, {lab}")
        k = np.flatnonzero(d["refined_chain"] == "A")
        k = k[np.argsort(d["refined_num"][k])]
        x = d["refined_num"][k].astype(float)
        q = d["refined_q"][k].astype(float)
        brk = np.flatnonzero(np.diff(x) > 1) + 1
        x, q = np.insert(x, brk, np.nan), np.insert(q, brk, np.nan)
        a2.plot(x, q, "-", lw=0.9, color=col, label=f"{d['emdb']} ({float(d['resolution_a']):.2f} Å)")
    a1.set_xlabel("keep score of the C-alpha")
    a1.set_ylabel("share within 3 Å of a deposited C-alpha")
    a1.set_ylim(0, 1.03)
    a1.set_xlim(0.0, 1.0)
    plotstyle.grid_y(a1)
    common.legend(a1, loc="lower right", fontsize=7.5)
    a2.set_xlabel("residue number, chain A")
    a2.set_ylabel("Q-score")
    a2.set_ylim(-0.2, 1.0)
    plotstyle.grid_y(a2)
    common.legend(a2, loc="lower right", fontsize=7.5)
    save(fig, path)


@figure("map-to-model-register", pages=("map-to-model",))
@plotstyle.themed
def map_to_model_register(path):
    """The register Viterbi (structor_trace.viterbi) of a simulated 12-residue fragment against a 150-residue sequence:
    best score by end position, both orientations, and the margin align() reports."""
    from celeris import structor_trace as tr
    g = common.rng(7)
    aa = np.array(list(tr.AA1))
    seq = "".join(g.choice(aa, size=150, p=tr.BG / tr.BG.sum()))
    idx = np.array([tr.AA1_INDEX[a] for a in seq])
    start, L = 60, 12
    true = idx[start:start + L]
    prob = np.full((L, 21), 0.0)
    for k, t in enumerate(true):                 # the right type at 0.3, the rest spread as noise (a 3.5-4 Å detector)
        p = g.dirichlet(np.full(20, 0.6)) * 0.7
        p[t] += 0.3
        prob[k, :20] = p
    ca = np.cumsum(np.c_[np.full(L, 3.8), np.zeros((L, 2))], axis=0)
    P = tr.RegisterParams()
    lo = tr.logodds(prob, P)
    fwd, _ = tr.viterbi(lo, ca, idx, P)
    rev, _ = tr.viterbi(lo[::-1], ca[::-1], idx, P)
    r = tr.align(lo, ca, {"entity 1": idx}, P)
    fig, ax = new(2.8, gridspec_kw=dict(left=0.085, right=0.985, bottom=0.18, top=0.93))
    j = np.arange(1, len(idx) + 1)
    ax.plot(j, fwd, "-", color=T.series[0], lw=1.2, label="as traced")
    ax.plot(j, rev - P.rev, "-", color=T.series[1], lw=1.0, label=f"read backwards (cost rev {P.rev:g})")
    ax.axhline(P.t_min, color=T.ink3, lw=0.9, ls=":")
    ax.text(len(idx), P.t_min + 0.4, f"t_min {P.t_min:g}", ha="right", va="bottom", fontsize=8, color=T.ink2)
    jb = int(np.argmax(fwd))
    ax.annotate(f"best end {jb + 1} (true {start + L})\nscore {r['score']:.1f}, margin {r['margin']:.1f}",
                xy=(jb + 1, fwd[jb]), xytext=(jb + 6, fwd[jb] - 2.0), fontsize=8, color=T.ink, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=T.ink3, lw=0.8))
    ax.set_xlim(1, len(idx))
    ax.set_ylim(float(min(fwd.min(), (rev - P.rev).min())) - 1, float(fwd[jb]) + 4)
    ax.set_xlabel("sequence position where the fragment's last residue lands")
    ax.set_ylabel("Viterbi score (log-odds)")
    plotstyle.grid_y(ax)
    common.legend(ax, loc="upper left")
    save(fig, path)
