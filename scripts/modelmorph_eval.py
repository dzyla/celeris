# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""ModelMorph ("Model along a motion") against a known motion: a real model with a hinge turned 0 -> 15 degrees.

    python scripts/modelmorph_eval.py maps  --model 6cvm.cif --out DIR [--res 4 6 8] [--noise 0 1] [--weights 0 0.3 1 3 10]
    python scripts/modelmorph_eval.py halves --model 6cvm.cif --out DIR [--res 4 6 8] [--noise 1 2]
    python scripts/modelmorph_eval.py chain --model 6cvm.cif --out DIR [--n 40000] [--filter 6] [--weights 0.3 1 3]

The truth: chain A of the model (6CVM: E. coli beta-galactosidase, waters left out), its domain 5 (residues >= 737,
a beta sandwich on a linker from domain 4; protein atoms only) turned about an axis through the C-alpha of
residue 736 by theta = 0 .. 15 degrees; the axis is the one (of 800 directions) whose turn makes the fewest new
contacts with the rest of the chain (a turn about an arbitrary axis runs the domain into its neighbours).

maps:  the frames are the true models' maps at theta = 0, 1.5, .., 15 (11 frames) low-passed to each resolution, with
       white noise low-passed to the same band at `noise` x the map's sd in the model's mask; ModelMorph's core
       (modelmorph.morph) fits the theta = 0 model into them, first frame fitted = the middle one (as a path's frame
       nearest the mean). Arms: start (the model at theta 0 - a first jump of 7.5 degrees - or at the middle frame's
       theta: the consensus model, as a model fitted to the mean map) x resolution x noise x elastic weight (network to
       the frame's rigid-body fit; + to the input model).
halves: each frame as two half maps with independent noise (`noise` x the map's sd per half; the full frame their
       mean), the job's default arm fitted to the full frames and to half 1 alone; CC_mask on both halves per frame.
chain: particles: the model maps at theta (uniform 0 - 15, 0.5 degree steps) projected at random poses with CTF and
       noise (box 128, 1.5 A/px, SNR ~0.1), Modes3D's solve (3 modes, `filter` A, both half sets), a project like
       scripts/latent_demo_project.py's, ModeMaps paths (straight along mode 1 between its 5th and 95th percentiles;
       through the mean coordinates of five theta bins) and ModelMorph jobs from the theta = 0 model.
Per frame: C-alpha rmsd to the true model (all, domain 5; after superposing each body on its truth: how much the body
was bent), the recovered hinge angle (domain 5 relative to the rest, from the input model) vs the true one, the axis
error; per arm the domains found (agreement with the truth) and the hinge residues found. Writes DIR/<tier>.json and
prints a table.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from celeris import gpu  # noqa: E402
from celeris import modelmorph as mm  # noqa: E402
from celeris import modelval as mv  # noqa: E402
from celeris.modelfit import lowpass  # noqa: E402

HINGE_RES = 736
APIX, BOX = 1.5, 128


def rotation(u, deg):
    u = np.asarray(u, float) / np.linalg.norm(u)
    th = math.radians(deg)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


class Hinge:
    """Chain A of the model (protein atoms), centred on voxel BOX // 2 of a BOX^3 grid at APIX (origin 0), its domain
    after residue `hinge` turned about an axis through that residue's C-alpha. The turned models are idealised:
    geometry-only minimisation (clashes, bonds at the hinge) with an elastic network to the rigidly turned model, so
    the truth is a model a restrained fit can reach (a rigid turn alone left 6x the start's clash energy at 7.5 deg)."""

    def __init__(self, path, chain="A", hinge=HINGE_RES, dev=None, ideal=True):
        from celeris.modelgeom import WATER, resnum_int
        from celeris.modelrefine import input_model
        m = input_model(mv.select_chains(mv.read_model(path), chain))
        m = mv.subset(m, np.flatnonzero(~np.isin(m.resname.astype(str), WATER) & ~m.het))   # protein only
        num = resnum_int(m.resseq)
        self.move = num > hinge
        self.m = mv.moved(m, np.eye(3), (BOX // 2) * APIX - m.xyz.mean(0))
        ca = (self.m.name.astype(str) == "CA") & (num == hinge)
        self.piv = self.m.xyz[np.flatnonzero(ca)[0]]
        self.res = mm.residue_atoms(self.m)
        rnum = resnum_int(self.res["num"])
        self.res_move = (rnum > hinge) & self.res["poly"]
        self.res_rest = (rnum <= hinge) & self.res["poly"]
        self.rnum = rnum
        self.axis, self.clashes = self._free_axis()
        self.dev = dev or gpu.default()
        self.ideal = ideal
        self._cache = {}
        self._energy = None

    def _free_axis(self, deg=15.0, n=400):
        """The axis through the pivot whose 0 -> deg turn of the domain makes the fewest new heavy-atom contacts
        (< 3 A) with the rest (a turn about an arbitrary axis drives the domain into its neighbours)."""
        from scipy.spatial import cKDTree
        tree = cKDTree(self.m.xyz[~self.move])
        dom = self.m.xyz[self.move] - self.piv
        k = np.arange(n) + 0.5
        phi, z = np.pi * (1 + 5 ** 0.5) * k, 1 - k / n            # a Fibonacci hemisphere x both signs = all axes
        axes = np.stack([np.sqrt(1 - z ** 2) * np.cos(phi), np.sqrt(1 - z ** 2) * np.sin(phi), z], 1)
        start = int(tree.query_ball_point(dom + self.piv, 3.0, return_length=True).sum())
        best = None
        for a in np.concatenate([axes, -axes]):
            cnt = 0
            for d in (deg / 3, 2 * deg / 3, deg):
                y = dom @ rotation(a, d).T + self.piv
                cnt += int(tree.query_ball_point(y, 3.0, return_length=True).sum()) - start
            move = float(np.sqrt(((dom @ rotation(a, deg).T - dom) ** 2).sum(1).mean()))
            key = (max(cnt, 0), -move)
            if best is None or key < best[0]:
                best = (key, a)
        return best[1], best[0][0]

    def rigid(self, deg):
        x = self.m.xyz.copy()
        x[self.move] = (self.m.xyz[self.move] - self.piv) @ rotation(self.axis, deg).T + self.piv
        return x

    def at(self, deg):
        deg = round(float(deg), 4)
        if deg not in self._cache:
            x = self.rigid(deg)
            if self.ideal and deg != 0:
                from celeris import modelrefine as mr
                from celeris import restraints as rs
                if self._energy is None:
                    self._energy = mr.Energy(rs.build(self.m), self.dev)
                e = self._energy
                xr = torch.as_tensor(x, device=self.dev, dtype=torch.float32)
                mm._elastic(e, xr, self.res["idx"][self.res["poly"]], 10.0, 1.0)
                x = mr.lbfgs(e, xr, None, 0.0, 150).cpu().numpy().astype(np.float64)
            self._cache[deg] = x
        y = mv.subset(self.m, np.arange(len(self.m)))
        y.xyz = self._cache[deg].copy()
        return y

    def true_angle(self, deg):
        """The idealised truth's own domain angle (relative to the rest, from theta 0)."""
        idx = self.res["idx"]
        P0, Q = self.m.xyz[idx], self.at(deg).xyz[idx]
        rel = mm.relative_motion(P0[self.res_rest], Q[self.res_rest], P0[self.res_move], Q[self.res_move])
        return float(rel["angle_deg"]), rel["axis"]

    def map(self, deg, res, dev):
        return lowpass(mv.model_map(self.at(deg), BOX, APIX, (0, 0, 0), dev=dev), APIX, res)


def score(H: Hinge, xyz_frames, truth_deg, ana=None) -> dict:
    """Per frame: rmsd to truth (all, domain 5), each body's rmsd after its own superposition, the hinge angle."""
    idx = H.res["idx"]
    P0 = H.m.xyz[idx]
    rows = []
    for x, th in zip(xyz_frames, truth_deg):
        t = H.at(th).xyz[idx]
        f = x[idx]
        d = np.sqrt(((f - t) ** 2).sum(1))
        bent = []
        for sel in (H.res_rest, H.res_move):
            R, tt = mm.kabsch(f[sel], t[sel])
            bent.append(float(np.sqrt((((f[sel] @ R.T + tt) - t[sel]) ** 2).sum(1).mean())))
        rel = mm.relative_motion(P0[H.res_rest], f[H.res_rest], P0[H.res_move], f[H.res_move])
        tt_, tax = H.true_angle(th)
        rows.append(dict(theta=round(float(th), 2), theta_true=round(tt_, 2), rmsd=round(float(np.sqrt((d[H.res["poly"]] ** 2).mean())), 3),
                         rmsd_d5=round(float(np.sqrt((d[H.res_move] ** 2).mean())), 3),
                         rmsd_rest=round(float(np.sqrt((d[H.res_rest] ** 2).mean())), 3),
                         bent_rest=round(bent[0], 3), bent_d5=round(bent[1], 3),
                         theta_fit=round(float(rel["angle_deg"]), 2),
                         axis_err=round(mm.axis_angle_deg(rel["axis"], tax), 1) if rel["angle_deg"] > 1 and tt_ > 1 else None))
    out = dict(frames=rows)
    if ana is not None:
        lab = ana["labels"]
        poly = H.res["poly"]
        truth = H.res_move[poly].astype(int)
        found = lab[poly]
        best = 0.0
        for k in set(found.tolist()):
            best = max(best, float(((found == k) == truth.astype(bool)).mean()))
        hz = np.flatnonzero(ana["hinge"])                       # strain hinges (not the bodies' contact surfaces)
        near = np.abs(H.rnum[hz] - HINGE_RES) <= 8
        out.update(domains=int(len(set(found.tolist()))), domain_agreement=round(best, 4),
                   hinge_near_truth=int(near.sum()), hinge_elsewhere=int((~near).sum()),
                   boundary_residues=int(ana["boundary"].sum()), hinges=ana["hinge_ranges"][:12],
                   boundaries=ana["boundary_ranges"][:12],
                   body_angle=[round(b["angle_deg"], 2) for b in ana["bodies"]])
    return out


def run_arm(H, frames, truth_deg, res, w, to, anchor, dev, log, start=None, rigid=mm.RIGID_LEVELS, coarse=True,
            link_sigma=mm.LINK_SIGMA_A, rigid_blur=2.0, link_max=mm.LINK_MAX_A, check=True, stop_a=None, skip_coarse=None,
            ss_weight=None, reference_weight=None):
    t0 = time.time()
    m0 = H.m if start is None else start
    r = mm.morph(m0, frames, res, anchor, w_elastic=w, elastic_to=to, rigid_levels=rigid, coarse_steps=coarse, link_sigma=link_sigma,
                 rigid_blur=rigid_blur, link_max_a=link_max, rigid_check=check, device=dev, stop_a=stop_a,
                 skip_coarse=skip_coarse, ss_weight=ss_weight, reference_weight=reference_weight,
                 log=lambda *a: None)
    traj = np.stack([x[H.res["idx"]] for x in r["xyz"]])
    ana = mm.motion_analysis(traj, H.res)
    xyz = r["xyz"]
    s = score(H, r["xyz"], truth_deg, ana)
    s.update(weight=r["weight"], seconds=round(time.time() - t0, 1), elastic_pairs=r["pairs"],
             bond_rmsd=max(h["bond_rmsd"] for h in r["history"]), clash=max(h.get("clash_score_riding", h.get("clash_score")) for h in r["history"]),
             rigid_stage=[(h.get("rigid_gain"), h.get("rigid_link_max_a"), h.get("rigid_kept", True)) for h in r["history"]],
             rigid_undone=sum(1 for h in r["history"] if h.get("rigid_kept") is False),
             rigid_link_max_a=max((h.get("rigid_link_max_a") or 0.0) for h in r["history"]),
             iterations=sum(sum(h.get("iterations") or []) for h in r["history"]),
             map_level_s=round(sum(h.get("map_level_s") or 0.0 for h in r["history"]), 1),
             hbonds_kept=[h.get("hbonds_kept") for h in sorted(r["history"], key=lambda h_: h_["frame"])],
             rama_outliers=max(h["rama_outliers_pct"] for h in r["history"]))
    q = []
    for f, (v, ap, o) in enumerate(frames):
        mf = mv.subset(r["model"], np.arange(len(r["model"])))
        mf.xyz = r["xyz"][f]
        fq = mm.fit_quality(mf, v, ap, o, res)
        q.append(round(float(fq["cc_mask"]), 4))
    s["cc_mask"] = q
    try:                                  # Rama-Z (modelgeom.rama_z) of the frames: whole-model z per frame
        from celeris.modelgeom import rama_z
        rz = []
        for f in range(len(frames)):
            mf = mv.subset(r["model"], np.arange(len(r["model"])))
            mf.xyz = r["xyz"][f]
            rz.append(rama_z(mf)["whole"]["z"])
        s["rama_z"] = rz
    except ImportError:
        s["rama_z"] = None
    s["traj"] = traj                     # (frames, residues, 3): the C-alpha path, saved apart (hinges can be re-analysed)
    s["xyz"] = xyz                       # every atom per frame (tier_halves; popped by the others)
    return s


def tier_maps(a):
    dev = gpu.default()
    H = Hinge(a.model)
    th = np.linspace(0, 15, a.frames)
    out = dict(model=os.path.basename(a.model), atoms=len(H.m), residues=int(H.res["poly"].sum()),
               d5_residues=int(H.res_move.sum()), theta=th.tolist(), arms=[])
    s15 = score(H, [H.m.xyz], [15.0])['frames'][0]
    print(f"{len(H.m)} atoms, domain 5 {int(H.res_move.sum())} residues, axis {np.round(H.axis, 3).tolist()} ({H.clashes} "
          f"new contacts); start rmsd to theta 15: {s15['rmsd']} A (domain 5 {s15['rmsd_d5']}), idealised truth's angle "
          f"{s15['theta_true']}", flush=True)
    out.update(axis=H.axis.tolist(), start_rmsd_15=s15)
    g = torch.Generator(device="cpu").manual_seed(0)
    mask = mv.model_mask(H.at(7.5), BOX, APIX, (0, 0, 0), radius_a=3.0, dev=dev) > 0.5
    for res in a.res:
        clean = [H.map(t, res, dev) for t in th]
        for noise in a.noise:
            frames = []
            for v in clean:
                sd = float(v[mask].std())
                nz = lowpass(torch.randn(v.shape, generator=g).to(dev), APIX, res)
                nz = nz / float(nz.std()) * noise * sd
                frames.append(((v + nz).cpu().numpy() if noise > 0 else v.cpu().numpy(), APIX, np.zeros(3)))
            levels = [mm._levels(x) for x in a.rigid] if a.rigid else [mm.RIGID_LEVELS]
            arms = [(st, w, "fit", lv, c == "coarse") for c in a.steps for lv in levels for st in a.start for w in a.weights
                    if c == "coarse" or len(lv) > 1]
            arms += [(st, w, "start", mm.RIGID_LEVELS, True) for st in a.start for w in a.previous]
            arms += [(st, w, "fit", (), True) for st in a.start for w in a.norigid]
            for st, w, to, rig, coarse in arms:
                s0 = H.at(th[len(th) // 2]) if st == "anchor" else None
                s = run_arm(H, frames, th, res, w, to, len(th) // 2, dev, print, s0, rig, coarse, a.link_sigma, a.rigid_blur,
                            a.link_max, not a.no_check)
                s.update(res=res, noise=noise, w=w, to=to, start=st, rigid=list(rig), coarse_steps=coarse,
                         link_sigma=a.link_sigma, link_max=a.link_max, check=not a.no_check)
                to = f"{to} start {st}" + (f" bodies {','.join(map(str, rig))}" if rig else " no rigid") + \
                    ("" if coarse or len(rig) < 2 else " every frame")
                s.pop("xyz")
                np.save(os.path.join(a.out, f"traj_{len(out['arms']):03d}.npy"), s.pop("traj").astype(np.float32))
                out["arms"].append(s)
                f = s["frames"]
                print(f"res {res} noise {noise} w {w} {to}: rmsd {np.round([x['rmsd'] for x in f], 2).tolist()} | d5 "
                      f"{np.round([x['rmsd_d5'] for x in f], 2).tolist()} | theta fit "
                      f"{[x['theta_fit'] for x in f]} | bent d5 max {max(x['bent_d5'] for x in f):.2f} rest "
                      f"{max(x['bent_rest'] for x in f):.2f} | domains {s['domains']} agree {s['domain_agreement']} | hinge "
                      f"near {s['hinge_near_truth']} else {s['hinge_elsewhere']} | CC {min(s['cc_mask']):.3f}-"
                      f"{max(s['cc_mask']):.3f} | {s['seconds']} s", flush=True)
                with open(os.path.join(a.out, "maps.json"), "w") as fo:
                    json.dump(out, fo, indent=1)


def tier_halves(a):
    """Frames as two half maps with independent noise (each `noise` x the map's sd; the full map = their mean, the
    noise down by sqrt 2): the default arm (anchor start, network to the fit, the job's rigid stage) fitted to the full
    frames and to half 1 alone. Per frame CC_mask on half 1 (work) and half 2 (free) and the rmsd to the truth."""
    dev = gpu.default()
    H = Hinge(a.model)
    th = np.linspace(0, 15, a.frames)
    out = dict(model=os.path.basename(a.model), theta=th.tolist(), arms=[])
    g = torch.Generator(device="cpu").manual_seed(a.seed)
    mask = mv.model_mask(H.at(7.5), BOX, APIX, (0, 0, 0), radius_a=3.0, dev=dev) > 0.5
    anchor = len(th) // 2
    for res in a.res:
        clean = [H.map(t, res, dev) for t in th]
        for noise in a.noise:
            halves = [[], []]
            for v in clean:
                sd = float(v[mask].std())
                for h in (0, 1):
                    nz = lowpass(torch.randn(v.shape, generator=g).to(dev), APIX, res)
                    halves[h].append((v + nz / float(nz.std()) * noise * sd).cpu().numpy())
            full = [((x + y) / 2, APIX, np.zeros(3)) for x, y in zip(*halves)]
            h1 = [(x, APIX, np.zeros(3)) for x in halves[0]]
            h2 = [(x, APIX, np.zeros(3)) for x in halves[1]]
            for arm, frames in (("full", full), ("half1", h1)):
                s = run_arm(H, frames, th, res, 1.0, "fit", anchor, dev, print, H.at(th[anchor]))
                s.pop("traj")
                xyz = s.pop("xyz")
                cw, cf = [], []
                for f in range(len(th)):
                    m = mv.subset(H.m, np.arange(len(H.m)))
                    m.xyz = xyz[f]
                    cw.append(round(float(mm.fit_quality(m, h1[f][0], APIX, np.zeros(3), res)["cc_mask"]), 4))
                    cf.append(round(float(mm.fit_quality(m, h2[f][0], APIX, np.zeros(3), res)["cc_mask"]), 4))
                s.update(res=res, noise=noise, fitted=arm, cc_mask_h1=cw, cc_mask_h2=cf)
                out["arms"].append(s)
                f_ = s["frames"]
                print(f"res {res} noise/half {noise} fitted {arm}: rmsd median {np.median([x['rmsd'] for x in f_]):.3f} "
                      f"max {max(x['rmsd'] for x in f_):.3f} | angle error mean "
                      f"{np.mean([abs(x['theta_fit'] - x['theta_true']) for x in f_]):.2f} deg | CC_mask h1 "
                      f"{np.median(cw):.4f} h2 {np.median(cf):.4f} (h1 - h2 {np.median(np.subtract(cw, cf)):+.4f}) | "
                      f"{s['seconds']} s", flush=True)
                with open(os.path.join(a.out, "halves.json"), "w") as fo:
                    json.dump(out, fo, indent=1)


def tier_speed(a):
    """The job's default arm (anchor start, network to the fit) with and without the speed options: the flexible fit
    stopped early (stop_a, A of C-alpha motion per STOP_CHUNK iterations) and the 2x level left out after the first
    frame (skip_coarse). Per arm angle error, rmsd, CC_mask, iterations and time."""
    dev = gpu.default()
    H = Hinge(a.model)
    th = np.linspace(0, 15, a.frames)
    out = dict(model=os.path.basename(a.model), theta=th.tolist(), arms=[])
    g = torch.Generator(device="cpu").manual_seed(a.seed)
    mask = mv.model_mask(H.at(7.5), BOX, APIX, (0, 0, 0), radius_a=3.0, dev=dev) > 0.5
    anchor = len(th) // 2
    arms = [(0.0, False), (a.stop_a, False), (0.0, True), (a.stop_a, True)]
    for res in a.res:
        clean = [H.map(t, res, dev) for t in th]
        for noise in a.noise:
            frames = []
            for v in clean:
                sd = float(v[mask].std())
                nz = lowpass(torch.randn(v.shape, generator=g).to(dev), APIX, res)
                frames.append(((v + nz / float(nz.std()) * noise * sd).cpu().numpy(), APIX, np.zeros(3)))
            for stop, skip in arms:
                s = run_arm(H, frames, th, res, 1.0, "fit", anchor, dev, print, H.at(th[anchor]), stop_a=stop,
                            skip_coarse=skip)
                s.pop("traj"), s.pop("xyz")
                s.update(res=res, noise=noise, stop_a=stop, skip_coarse=skip)
                out["arms"].append(s)
                f_ = s["frames"]
                err = [abs(x["theta_fit"] - x["theta_true"]) for x in f_]
                print(f"res {res} noise {noise} stop {stop} skip_coarse {skip}: angle error mean {np.mean(err):.2f} max "
                      f"{max(err):.2f} deg | rmsd median {np.median([x['rmsd'] for x in f_]):.3f} | CC "
                      f"{min(s['cc_mask']):.3f}-{max(s['cc_mask']):.3f} | iterations {s['iterations']} | map levels "
                      f"{s['map_level_s']} s | {s['seconds']} s", flush=True)
                with open(os.path.join(a.out, "speed.json"), "w") as fo:
                    json.dump(out, fo, indent=1)


def tier_ss(a):
    """The job's default arm with the input model's helix / strand H-bonds (ss) and reference pairs as restraints
    (modelmorph.restraint_terms) at the weights given, against none. Per arm angle error, rmsd, the share of the input's
    H-bonds kept per frame, Ramachandran outliers."""
    dev = gpu.default()
    H = Hinge(a.model)
    th = np.linspace(0, 15, a.frames)
    out = dict(model=os.path.basename(a.model), theta=th.tolist(), arms=[])
    g = torch.Generator(device="cpu").manual_seed(a.seed)
    mask = mv.model_mask(H.at(7.5), BOX, APIX, (0, 0, 0), radius_a=3.0, dev=dev) > 0.5
    anchor = len(th) // 2
    from celeris.modelgeom import rama_z
    out.update(rama_z_input=rama_z(H.m)["whole"]["z"], rama_z_truth15=rama_z(H.at(15.0))["whole"]["z"])
    print(f"Rama-Z of the input {out['rama_z_input']}, of the truth at 15 deg {out['rama_z_truth15']}", flush=True)
    arms = [(0.0, 0.0)] + [(w, 0.0) for w in a.ss] + [(0.0, w) for w in a.ref] + [(w, r) for w in a.ss[:1] for r in a.ref[:1]]
    for res in a.res:
        clean = [H.map(t, res, dev) for t in th]
        for noise in a.noise:
            frames = []
            for v in clean:
                sd = float(v[mask].std())
                nz = lowpass(torch.randn(v.shape, generator=g).to(dev), APIX, res)
                frames.append(((v + nz / float(nz.std()) * noise * sd).cpu().numpy() if noise > 0 else v.cpu().numpy(),
                               APIX, np.zeros(3)))
            for ws, wr in arms:
                s = run_arm(H, frames, th, res, 1.0, "fit", anchor, dev, print, H.at(th[anchor]), ss_weight=ws,
                            reference_weight=wr)
                s.pop("traj"), s.pop("xyz")
                s.update(res=res, noise=noise, ss_weight=ws, reference_weight=wr)
                out["arms"].append(s)
                f_ = s["frames"]
                err = [abs(x["theta_fit"] - x["theta_true"]) for x in f_]
                hk = [x for x in s["hbonds_kept"] if x is not None]
                rz = [x for x in (s.get("rama_z") or []) if x is not None]
                print(f"res {res} noise {noise} ss {ws} ref {wr}: angle error mean {np.mean(err):.2f} max {max(err):.2f} deg | "
                      f"rmsd median {np.median([x['rmsd'] for x in f_]):.3f} | H-bonds kept min {min(hk):.3f} median "
                      f"{np.median(hk):.3f} | rama out {s['rama_outliers']:.2f} % | Rama-Z median "
                      f"{np.median(rz) if rz else float('nan'):.2f} | CC {min(s['cc_mask']):.3f}-"
                      f"{max(s['cc_mask']):.3f} | {s['seconds']} s", flush=True)
                with open(os.path.join(a.out, "ss.json"), "w") as fo:
                    json.dump(out, fo, indent=1)


# ------------------------------------------------------------------------------------------------ the full chain
def simulate(H, n, noise, seed, dev, log, step=0.5):
    from celeris import abinitio as ab
    from celeris.engine import Optics, ctf_2d, freqs
    g = torch.Generator().manual_seed(seed)
    theta = torch.rand(n, generator=g) * 15.0
    state = torch.round(theta / step).long()
    rot, psi = torch.rand(n, generator=g) * 360 - 180, torch.rand(n, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1))
    A = ab.euler_to_matrix(rot, tilt, psi)
    t = (torch.rand(n, 2, generator=g) - 0.5) * 6.0
    df = 8000 + 17000 * torch.rand(n, generator=g)
    ctf_p = torch.stack([df, df * 1.02, torch.rand(n, generator=g) * 180, torch.zeros(n), torch.zeros(n), torch.ones(n)], 1)
    optics = Optics(300.0, 2.7, 0.1)
    fy, fx = freqs(BOX, dev)
    box_a = BOX * APIX
    data = torch.empty((n, BOX, BOX // 2 + 1), dtype=torch.complex64, device=dev)
    V = ab.Volume(BOX, dev)
    for k in range(int(state.max()) + 1):
        idx = torch.nonzero(state == k).flatten()
        if not len(idx):
            continue
        V.set_real(H.map(step * k, 2 * APIX, dev).to(dev))
        for i in range(0, len(idx), 500):
            s = idx[i:i + 500]
            AA, tt = A[s].to(dev), t[s].to(dev)
            e_t = torch.exp(-2j * np.pi / box_a * (fx[None, None, :] * tt[:, 0, None, None] + fy[None, :, None] * tt[:, 1, None, None]))
            ctf = ctf_2d(ctf_p[s].to(dev), optics, fy, fx, box_a)
            data[s.to(dev)] = V.project(AA) * ctf * e_t
    sd = 0.0
    for i in range(0, n, 2000):
        sd += float(torch.fft.irfft2(data[i:i + 2000], s=(BOX, BOX), norm="forward").pow(2).sum())
    sd = math.sqrt(sd / (n * BOX * BOX))
    for i in range(0, n, 2000):
        img = torch.fft.irfft2(data[i:i + 2000], s=(BOX, BOX), norm="forward") / sd
        img = img + noise * torch.randn(img.shape, generator=g).to(dev)
        data[i:i + 2000] = torch.fft.rfft2(img, norm="forward")
    log(f"simulated {n:,} particles (SNR {1 / noise ** 2:.3f})")
    return data, A, t, ctf_p, optics, theta.numpy(), dict(rot=rot.numpy(), tilt=tilt.numpy(), psi=psi.numpy())


def tier_chain(a):
    from types import SimpleNamespace

    from celeris import jobs
    from celeris import modes as md
    from celeris.engine import ft_resize
    from celeris.project import Project
    dev = gpu.default()
    H = Hinge(a.model)
    t0 = time.time()
    data, A, t, ctf_p, optics, theta, eul = simulate(H, a.n, a.particle_noise, a.seed, dev, print, a.step)
    n = a.n
    clf = SimpleNamespace(dev=torch.device(dev), box_a=BOX * APIX, optics=optics, ctf_p=ctf_p, bmax=BOX, N=n,
                          p=SimpleNamespace(diameter_a=150.0))
    clf._fetch = lambda j, dv, bb: ft_resize(data[j.to(dv)], bb)
    K, filt = 3, a.filter
    kw = dict(n_comp=K, filter_res_a=filt, n_iter=a.iters, log=print)
    res = md.solve(clf, torch.arange(n), A, t, **kw)
    half = np.arange(n) % 2
    hb = []
    for h in (0, 1):
        sel = torch.as_tensor(np.flatnonzero(half == h))
        hb.append(md.solve(clf, sel, A[sel], t[sel], mask=res["mask"], **dict(kw, log=lambda *x: None))["basis"])
    rep = md.half_reproducibility(res["basis"], hb[0], hb[1], res["box_a"])
    z = res["z"].numpy()
    r_theta = [round(float(np.corrcoef(z[:, k], theta)[0, 1]), 3) for k in range(K)]
    print(f"modes solved ({time.time() - t0:.0f} s): halves |cc| {rep['cc']}, r(z, theta) {r_theta}", flush=True)
    # ---- the project (as modes3d() writes it)
    prj = Project(os.path.join(a.out, "project"))
    uid = np.arange(1, n + 1, dtype=np.int64) * 7919 + 13
    movie = (np.arange(n) // 200).astype(np.int64) + 1
    ex = prj.new_job("Extract", dict(note="hinge simulation: uids only", box_px=BOX, apix=APIX), [], "sim")
    prj.table(ex, "particles").write(dict(uid=uid), movie)
    prj.set_status(ex, "finished", dict(particles=n))
    b, box_a = res["mean"].shape[0], BOX * APIX
    b_out = md._map_box(BOX, b, box_a, filt)
    a_out = box_a / b_out
    mean_o = md.upsample(res["mean"], b_out).cpu().numpy()
    basis_o = np.stack([md.upsample(res["basis"][k], b_out).cpu().numpy() for k in range(K)])
    nrm = np.sqrt((basis_o.reshape(K, -1).astype(np.float64) ** 2).sum(1))
    basis_o = (basis_o / nrm[:, None, None, None]).astype(np.float32)
    sd_o = res["sd"].numpy() * nrm
    mask_o = md.upsample(res["mask"], b_out).clamp(0, 1).cpu().numpy()
    ref = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "truth_poses")
    prj.table(ref, "particles").write(dict(uid=uid, rot=eul["rot"].astype(np.float32), tilt=eul["tilt"].astype(np.float32),
                                          psi=eul["psi"].astype(np.float32), shift_x_a=t[:, 0].numpy(),
                                          shift_y_a=t[:, 1].numpy(), half=half.astype(np.uint8)), movie)
    prj.write_mrc(ref.out("map.mrc"), mean_o, a_out)
    prj.set_status(ref, "finished", dict(particles=n, resolution_a=filt, sym="C1"))
    mj = prj.new_job("Modes3D", dict(method="covariance", n_modes=K, filter_res_a=filt, n_iter=a.iters, sym="C1", particles=ex.id, poses=ref.id,
                                     mask=None, half_check=True), [ex, ref], f"K{K}_hinge")
    prj.write_mrc(mj.out("mean.mrc"), mean_o, a_out)
    prj.write_mrc(mj.out("mask.mrc"), mask_o, a_out)
    for k in range(K):
        prj.write_mrc(mj.out(f"mode_{k + 1:02d}.mrc"), basis_o[k], a_out)
    prj.table(mj, "particles").write(dict(uid=uid, **{f"mode_{k + 1}": z[:, k].astype(np.float32) for k in range(K)},
                                          scale=res["scale"].numpy().astype(np.float32), true_theta=theta.astype(np.float32)),
                                     movie)
    mnorm = float(np.sqrt(((mean_o * mask_o) ** 2).sum()))
    shown = md.display_res(rep["cc"], rep["res_a"], filt)
    modes_ = [dict(mode=k + 1, sd=float(sd_o[k]), sd_rel_mean=float(sd_o[k]) / mnorm, z_sd=float(z[:, k].std()),
                   half_cc=rep["cc"][k], status=md.status(rep["cc"][k]), display_res_a=shown[k]) for k in range(K)]
    prj.set_status(mj, "finished", dict(particles=n, n_modes=K, modes=modes_, filter_res_a=filt, half_check=rep, sym="C1",
                                        box=b, apix=box_a / b, map_box=b_out, map_apix=a_out, r_theta=r_theta))
    out = dict(n=n, filter=filt, half_cc=rep["cc"], display_res_a=shown, r_theta=r_theta, paths={})
    # ---- paths: straight along mode 1 (5th - 95th percentile); through the mean coordinates of five theta bins
    k1 = int(np.argmax(np.abs(r_theta)))
    lo, hi = np.percentile(z[:, k1], [5, 95])
    p1 = np.zeros((2, K))
    p1[:, k1] = [lo, hi]
    fit = np.polyfit(z[:, k1], theta, 1)
    edges = np.linspace(0, 15, 6)
    knots = np.array([z[(theta >= edges[i]) & (theta < edges[i + 1])].mean(0) for i in range(5)])
    knot_theta = np.array([theta[(theta >= edges[i]) & (theta < edges[i + 1])].mean() for i in range(5)])
    from celeris.latent import path_text, resample_path
    for name, pts in (("straight", p1), ("binned", knots)):
        F = a.frames
        pj = md.mode_maps_job(prj, mj.id, md.ModeMapsSettings(kind="path", path=path_text(pts), n_frames=F), name)
        md.run_mode_maps(prj, pj, log=lambda *x: None)
        fp = resample_path(pts, F)
        if name == "straight":
            truth = np.polyval(fit, fp[:, k1])
        else:
            seg = np.sqrt((np.diff(pts, axis=0) ** 2).sum(1))
            s_k = np.concatenate([[0], np.cumsum(seg)])
            s_f = np.linspace(0, s_k[-1], F)
            truth = np.interp(s_f, s_k, knot_theta)
        truth = np.clip(truth, 0, 15)
        mpath = os.path.join(a.out, "start_theta0.pdb")
        mv.write_pdb(mpath, H.m)
        arms = []
        for w in a.weights:
            j = jobs.new_job(prj, "ModelMorph", {"frames": pj.id}, {"model": mpath, "elastic_weight": w}, f"{name}_w{w:g}")
            t1 = time.time()
            s = mm.run_model_morph(prj, j, log=lambda *x: None)
            xyz = [mv.read_model(os.path.join(prj.job(j.id).path, "frames", f"frame_{f:02d}.pdb")).xyz for f in range(F)]
            assert all(len(x) == len(H.m) for x in xyz), (len(xyz[0]), len(H.m))
            sc = score(H, xyz, truth)
            sc.update(w=w, seconds=round(time.time() - t1, 1), cc_mask=[r_["cc_mask"] for r_ in s["frames_table"]],
                      bodies=[dict(domain=b_["domain"], residues=b_["residues"], angle=b_["angle_deg"], ranges=b_["ranges"][:6])
                              for b_ in s["bodies"]], hinges=s["hinges"][:12], resolution_a=s["frames_res_a"],
                      weight=s["map_weight"], warnings=s.get("warnings"))
            arms.append(sc)
            f_ = sc["frames"]
            print(f"{name} w {w}: truth theta {np.round(truth, 1).tolist()} | fit theta {[x['theta_fit'] for x in f_]} | rmsd "
                  f"{[x['rmsd'] for x in f_]} | d5 {[x['rmsd_d5'] for x in f_]} | CC {sc['cc_mask']} | bodies "
                  f"{[(b_['residues'], b_['angle']) for b_ in sc['bodies']]} hinges {sc['hinges'][:6]} ({sc['seconds']} s)", flush=True)
        out["paths"][name] = dict(points=pts.tolist(), truth_theta=truth.tolist(), arms=arms,
                                  theta_fit_r=float(np.corrcoef(z[:, k1], theta)[0, 1]))
        with open(os.path.join(a.out, "chain.json"), "w") as fo:
            json.dump(out, fo, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("tier", choices=("maps", "chain", "halves", "speed", "ss"))
    ap.add_argument("--ss", type=float, nargs="*", default=[1.0], help="ss: H-bond restraint weights")
    ap.add_argument("--ref", type=float, nargs="*", default=[1.0], help="ss: reference restraint weights")
    ap.add_argument("--stop-a", type=float, default=0.02, help="speed: the early stop's C-alpha motion per piece (A)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=float, nargs="+", default=[4.0, 6.0, 8.0])
    ap.add_argument("--noise", type=float, nargs="+", default=[0.0, 1.0])
    ap.add_argument("--weights", type=float, nargs="+", default=[0.0, 0.3, 1.0, 3.0, 10.0])
    ap.add_argument("--previous", type=float, nargs="*", default=[1.0], help="weights with the network to the input model")
    ap.add_argument("--norigid", type=float, nargs="*", default=[1.0], help="weights without the rigid-body stage")
    ap.add_argument("--start", nargs="+", default=["anchor", "zero"], choices=("anchor", "zero"))
    ap.add_argument("--link-sigma", type=float, default=mm.LINK_SIGMA_A, help="rigid stage: links between bodies (A)")
    ap.add_argument("--link-max", type=float, default=mm.LINK_MAX_A, help="rigid stage undone past this link stretch")
    ap.add_argument("--no-check", action="store_true", help="never undo the rigid stage")
    ap.add_argument("--rigid-blur", type=float, default=2.0, help="rigid stage: the map blurred to this x the resolution")
    ap.add_argument("--steps", nargs="+", default=["coarse"], choices=("coarse", "all"),
                    help="frames after the first: the coarsest rigid level only (the job's way) or every level")
    ap.add_argument("--rigid", nargs="*", default=[], help="rigid-body levels to compare, e.g. 2,4 2 4 (default: the job's)")
    ap.add_argument("--n", type=int, default=40000)
    ap.add_argument("--filter", type=float, default=6.0)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--particle-noise", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames", type=int, default=11)
    ap.add_argument("--step", type=float, default=0.5, help="chain: simulated states every this many degrees")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dict(maps=tier_maps, chain=tier_chain, halves=tier_halves, speed=tier_speed, ss=tier_ss)[a.tier](a)


if __name__ == "__main__":
    main()
