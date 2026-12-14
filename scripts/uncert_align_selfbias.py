# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""H2 at fixed references: how much a particle's own images in its
half's reference bias its pose scores, and how much of a removed group's contribution survives density modification.

For a state (the poses: the truth, or the truth moved by --perturb deg) the training particles are back-projected in
K groups per half. For each of the first --n-groups groups of each half: the reference from the whole half and the
reference without the group (uncertalign.group_out), plain (FSC-weighted, masked, low-passed at the alignment band) and
density-modified (denmod.reference_prior, the other half as it is). Reported:
  map level, per resolution band: the power of D = ref(all) - ref(without g) and, with density modification, the
  power of D_dm and its projection on D (transfer = <D_dm, D> / <D, D>);
  score level, every particle of the group on the local grid (27 rotations x 9 shifts at --step): the bias
  b = ll(all) - ll(without g) at the particle's own pose, its mean over the other grid points, the "stickiness"
  b(own) - mean b(others) against the score's own spread there (best minus mean), the share of particles whose best
  grid point differs, and for those the angle to the truth of each choice.

    python scripts/uncert_align_eval.py selfbias SIM_DIR --groups 8 [--perturb 2] [--n-train 20000] [--denmod] \
        [--out OUT.jsonl]
"""
from __future__ import annotations

import json
import math

import numpy as np
import torch

from celeris import abinitio as ab
from celeris import uncertalign as ua
from celeris.validation import align_shell


def _bands_power(d: torch.Tensor, box_a: float, bands, other: torch.Tensor | None = None):
    n = d.shape[0]
    F = torch.fft.rfftn(d)
    k = torch.fft.fftfreq(n, d=box_a / n, device=d.device)
    kx = torch.fft.rfftfreq(n, d=box_a / n, device=d.device)
    s = torch.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kx[None, None, :] ** 2)
    G = None if other is None else torch.fft.rfftn(other)
    out = {}
    for lo, hi in bands:
        m = (s >= 1 / lo) & (s < 1 / hi)
        p = float((F[m].abs() ** 2).sum())
        out[f"{lo:g}-{hi:g}"] = p if G is None else (p, float((F[m] * G[m].conj()).real.sum()), float((G[m].abs() ** 2).sum()))
    return out


def cmd_selfbias(a):
    from celeris.cli import _hold_gpus
    from uncert_align_eval import envelope_mask, load, start_poses
    _hold_gpus([0], 1)
    s, clf, tr, mp = load(a.sim, 0, a.work + "/session")
    dev = clf.dev
    train = np.nonzero(~tr["heldout"])[0]
    if a.n_train and a.n_train < len(train):
        train = np.sort(np.random.default_rng(a.subset_seed).choice(train, a.n_train, replace=False))
    idx = torch.as_tensor(train)
    mask = envelope_mask(mp, dev)
    A_t = torch.as_tensor(tr["A"][train]).float()
    A0, t0 = start_poses(tr, train, a.start_err, 0.5 if a.start_err > 0 else 0.0, a.seed)
    half = torch.as_tensor(np.random.default_rng(a.seed).permutation(len(train)) % 2)
    rows = measure(clf, idx, A0, t0, half, mask, a.groups, a.n_groups, a.step, a.denmod, A_t,
                   dict(sim=a.sim, start_err=a.start_err))
    if a.out:
        with open(a.out, "a") as f:
            for rec in rows:
                f.write(json.dumps(rec) + "\n")
    return rows


def measure(clf, idx, A0, t0, half, mask, K, n_groups, step, denmod, A_t, tag: dict, pad: int = 2, res=None,
            h1: bool = False, sym: str = "C1"):
    """The self-bias statistics (and with h1, H1's r and changed share) at fixed poses A0, t0 (module docstring)."""
    from uncert_align_eval import Loop, log
    box_a, b = clf.box_a, clf.bmax
    bands = [(20, 8), (8, 5), (5, 4), (4, 3.4)]
    out_rows = []
    for dm in ([False, True] if denmod else [False]):
        L = Loop(clf, idx, half, A0, t0, None, mask, dict(groups=K, denmod=int(dm), pad=pad, sym=sym), 1)
        L.res = 2.2 * box_a / b
        halves, groups = L.backproject(final=True)
        L.solve(halves)
        L.measure(halves)
        res_ = L.res if res is None else max(res, L.res)
        k_al = align_shell(box_a, res_, b)
        refs_full, _ = L._refs_from(halves, k_al, 1)
        log(f"[selfbias] {'denmod' if dm else 'plain'}: {len(idx)} particles, K {K}, FSC resolution {L.res:.2f} A, "
            f"alignment shell {k_al:.1f} ({box_a / k_al:.2f} A)")
        rec = dict(tag, n_train=len(idx), K=K, denmod=dm, res=round(L.res, 3), k_al=round(float(k_al), 2), step=step,
                   pad=pad, groups=[])
        if h1 and not dm:
            Lh = Loop(clf, idx, half, A0, t0, None, mask, dict(h1="noise", pad=pad, sym=sym), 1)
            Lh.fsc, Lh.res = L.fsc, res_
            rf, uf = Lh.references(halves, None, k_al, 1)
            A_keep, t_keep = Lh.A.clone(), Lh.t.clone()
            Lh.search(rf, lambda h, g: None, k_al, step, 1)      # the noise model at these poses (sigma2)
            Lh.A, Lh.t = A_keep, t_keep
            moved = Lh.search(rf, uf, k_al, step, 1)
            rec["h1"] = dict(Lh.diag, moved=round(moved, 4),
                             r_shells=[round(float(v), 6) for v in
                                       (getattr(Lh, "r_shell", torch.zeros(1)))])
            log("   h1", json.dumps(rec["h1"]))
            del Lh, rf, uf
        for h in (0, 1):
            for g in range(min(n_groups, K)):
                if not dm:
                    gm = _group_match(halves[h], groups[h][g], groups[h][(g + 1) % K], box_a, bands)
                vo = ua.group_out(halves[h], groups[h][g])
                pair = [vo, halves[1]] if h == 0 else [halves[0], vo]
                L.hook = None
                if dm:
                    from celeris.denmod import reference_prior
                    L.hook = reference_prior(log=lambda *x: None)
                refs_out, _ = L._refs_from(pair, k_al, 2)
                d = refs_full[h].real() - refs_out[h].real()
                row = dict(half=h, group=g)
                if dm:
                    Lp = Loop(clf, idx, half, A0, t0, None, mask, dict(groups=K, pad=pad, sym=sym), 1)
                    Lp.fsc, Lp.res = L.fsc, L.res
                    rp_full, _ = Lp._refs_from(halves, k_al, 1)
                    rp_out, _ = Lp._refs_from(pair, k_al, 1)
                    dp = rp_full[h].real() - rp_out[h].real()
                    pw = _bands_power(d, box_a, bands, other=dp)
                    row["transfer"] = {k: round(c / max(p2, 1e-30), 4) for k, (p, c, p2) in pw.items()}
                    row["power_ratio"] = {k: round(p / max(p2, 1e-30), 4) for k, (p, c, p2) in pw.items()}
                    del rp_full, rp_out, dp
                else:
                    pw = _bands_power(d, box_a, bands)
                    sig = _bands_power(refs_full[h].real(), box_a, bands)
                    row["rel_power"] = {k: round(pw[k] / max(sig[k], 1e-30), 6) for k in pw}
                    row["match"] = gm
                sel = torch.nonzero((L.half == h) & (L.group == g)).squeeze(1)
                row.update(_grid_scores(L, sel, refs_full[h], refs_out[h], k_al, step, A_t))
                rec["groups"].append(row)
                log("   ", json.dumps(row))
                del vo, refs_out, d
        keys = [k for k, v in rec["groups"][0].items() if isinstance(v, (int, float)) and k not in ("half", "group")]
        rec["mean"] = {k: round(float(np.mean([r[k] for r in rec["groups"] if r.get(k) is not None])), 4)
                       for k in keys}
        for key in ("transfer", "power_ratio", "rel_power"):
            if key in rec["groups"][0]:
                rec["mean"][key] = {bk: round(float(np.median([r[key][bk] for r in rec["groups"]])), 4)
                                    for bk in rec["groups"][0][key]}
        if "match" in rec["groups"][0]:
            m0 = rec["groups"][0]["match"]
            rec["mean"]["match"] = {bk: {kk: round(float(np.median([r["match"][bk][kk] for r in rec["groups"]])), 4)
                                         for kk in m0[bk]} for bk in m0}
        log(json.dumps(dict(rec, groups=None)))
        out_rows.append(rec)
        del L, halves, groups, refs_full
    return out_rows


def _group_match(half, ga, gb, box_a: float, bands) -> dict:
    """How alike two groups' contributions to a half reconstruction are (H2 and its control remove one each): per
    band, the reconstruction weight of group b over group a (sum of den), and the correlation of their den over the
    band's voxels (Fourier coverage: views x CTF), with the coverage correlation of group a and the rest of the half."""
    for v in (half, ga, gb):
        v._finish()
    G, H = half.G, half.G // 2
    sh = ab._shells_at(G, half.pad, half.dev, 0, G, half=True).reshape(-1).float()
    da, db, dh = ga.den.reshape(-1), gb.den.reshape(-1), half.den.reshape(-1)
    wx = torch.full((G, G, H), 2.0, device=half.dev)
    wx[..., 0] = 1.0
    wx = wx.reshape(-1)
    out = {}
    for lo, hi in bands:
        sel = (sh >= box_a / lo) & (sh < box_a / hi)
        a_, b_, r_, w_ = da[sel], db[sel], dh[sel] - da[sel], wx[sel]

        def corr(p, q):
            p = p - (w_ * p).sum() / w_.sum()
            q = q - (w_ * q).sum() / w_.sum()
            return float((w_ * p * q).sum() / torch.sqrt((w_ * p * p).sum() * (w_ * q * q).sum()).clamp_min(1e-30))
        out[f"{lo:g}-{hi:g}"] = dict(weight_ratio=round(float((w_ * b_).sum() / (w_ * a_).sum().clamp_min(1e-30)), 4),
                                     coverage_corr=round(corr(a_, b_), 4), coverage_corr_rest=round(corr(a_, r_), 4))
    return out


def _load_real(a):
    """A finished refinement's particles (as Reconstruct takes them), poses, half sets and mask, loaded as the 3D jobs
    load (working box just past the alignment band of the job's resolution)."""
    from celeris import abinitio as ab_
    from celeris import jobs
    from celeris.jobinputs import images_of
    from celeris.maputil import read_mrc
    from celeris.project import Project
    from uncert_align_eval import log
    prj = Project(a.sim)
    job = prj.job(a.job)
    pj = images_of(prj, job)
    src, poses, t0, half, n_dup, dist, img = jobs._posed_particles(prj, job, pj, job, (), log, with_img=True)
    res_job = float((prj.summary_of(job) or {}).get("resolution_a") or a.res)
    b_t = min(src.box, 2 * int(math.ceil(1.15 * src.box * src.apix / res_job + 3)) + 10)
    max_res = 2.0 * src.apix * src.box / b_t
    ses, clf, info = jobs.session_3d(prj, job, src, a.diameter, max_res, "0", log)
    dev, b, box_a = clf.dev, clf.bmax, clf.box_a
    A0 = ab_.euler_to_matrix(torch.as_tensor(poses["rot"]), torch.as_tensor(poses["tilt"]),
                             torch.as_tensor(poses["psi"])).float()
    mpath = job.find("mask.mrc")
    mv, mapix = read_mrc(mpath)
    mask = jobs.map_to_box(torch.as_tensor(mv), mapix, b, box_a / b).to(dev).clamp(0, 1)
    sym = str(job.params.get("sym") or "C1")
    log(f"[real] {job.name}: {len(img):,} particles, {sym}, box {b} at {box_a / b:.3f} A/px, job resolution "
        f"{res_job:.2f} A, mask {mpath}")
    return dict(prj=prj, job=job, clf=clf, ses=ses, idx=torch.as_tensor(img), A0=A0, t0=torch.as_tensor(t0).float(),
                half=torch.as_tensor(np.asarray(half, np.int64)), mask=mask, sym=sym, res=res_job)


def cmd_real(a):
    """The same measurements at a finished refinement's poses and half sets (no truth: the pose-error columns compare
    with the refinement's own poses)."""
    from celeris.cli import _hold_gpus
    _hold_gpus([0], 1)
    R = _load_real(a)
    rows = measure(R["clf"], R["idx"], R["A0"], R["t0"], R["half"], R["mask"], a.groups, a.n_groups, a.step,
                   a.denmod, R["A0"].clone(), dict(sim=f"{a.sim}#{R['job'].name}", job_res=R["res"], sym=R["sym"]),
                   pad=a.pad, res=R["res"], h1=not a.no_h1, sym=R["sym"])
    if a.out:
        with open(a.out, "a") as f:
            for rec in rows:
                f.write(json.dumps(rec) + "\n")


def cmd_realrun(a):
    """Refinement arms on real particles: each arm starts from the job's poses moved by |N(0, start_err)| deg about a
    random axis (seeded), its half sets as they are, references from the start poses' own half reconstructions, then
    the loop's local search (steps as given); scored against a docked atomic model (map-model FSC in the model mask,
    modelval.validate) in two bands, plus the half maps' FSC and the poses' change from the job's."""
    from celeris import modelval
    from celeris.cli import _hold_gpus
    from uncert_align_eval import Loop, fsc_bands, log, parse_arm
    _hold_gpus([0], 1)
    R = _load_real(a)
    clf = R["clf"]
    box_a, b = clf.box_a, clf.bmax
    model = modelval.read_model(a.model)
    bands = [(8, 4), (a.band[0], a.band[1])]

    def band_mean(f, lo, hi):
        f = np.asarray(f)
        return float(np.nanmean(f[int(np.ceil(box_a / lo)):int(box_a / hi) + 1]))

    for spec in a.arm:
        label, arm = parse_arm(spec)
        seed = int(arm.get("seed", a.seed))
        err = float(arm.get("start_err", a.start_err))
        g = torch.Generator().manual_seed(2000 + seed)
        n = len(R["idx"])
        ax = torch.randn(n, 3, generator=g)
        ax = ax / ax.norm(dim=1, keepdim=True)
        ang = torch.deg2rad(torch.randn(n, generator=g).abs() * err)
        K_ = torch.zeros(n, 3, 3)
        K_[:, 0, 1], K_[:, 0, 2], K_[:, 1, 2] = -ax[:, 2], ax[:, 1], -ax[:, 0]
        K_ = K_ - K_.transpose(1, 2)
        Rp = torch.eye(3)[None] + torch.sin(ang)[:, None, None] * K_ + (1 - torch.cos(ang))[:, None, None] * K_ @ K_
        A_s = Rp @ R["A0"]
        t_s = R["t0"] + torch.randn(n, 2, generator=g) * float(arm.get("shift_err", 0.3 if err > 0 else 0.0))
        steps = [float(x) for x in str(arm.get("steps", a.steps)).split("/")]
        log(f"[realrun] arm {label}: {arm}, start error {err} deg, steps {steps}")
        L = Loop(clf, R["idx"], R["half"], A_s, t_s, None, R["mask"], dict(arm, sym=R["sym"], pad=a.pad),
                 len(steps), res_start=R["res"])
        L.steps = steps
        L.run()
        h1, h2 = L.maps
        avg = 0.5 * (h1 + h2)
        apix = box_a / b
        r = modelval.validate(avg.cpu().numpy(), model, apix, h1.cpu().numpy(), h2.cpu().numpy(), q=False,
                              log=lambda *x: None)
        c = r["curves"]
        f_h, _ = fsc_bands(h1, h2, R["mask"], box_a, [(8, 4), (a.band[0], a.band[1])])
        from celeris.maputil import fsc_crossing
        dA = ua.angle_deg(L.A.cpu(), R["A0"])
        out = dict(sim=f"{a.sim}#{R['job'].name}", arm=label, settings=arm, n=n, sym=R["sym"], start_err=err,
                   res=round(L.res, 3),
                   mm_band_hi=round(band_mean(c["map_model_masked"], *a.band), 4),
                   mm_band_8_4=round(band_mean(c["map_model_masked"], 8, 4), 4),
                   mm_fsc05_a=round(box_a / max(float(fsc_crossing(np.asarray(c["map_model_masked"]), 0.5)), 1e-6), 3),
                   half_fsc=f_h, cc_mask=r["summary"].get("cc_model_mask"),
                   change_from_job_med=round(float(dA.median()), 3),
                   seconds=round(L.seconds, 1), peak_gb=round(L.peak_gb, 2), history=L.history)
        log(json.dumps({k: v for k, v in out.items() if k != "history"}))
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(out) + "\n")
        del L, r
        gpu_empty()


def gpu_empty():
    from celeris import gpu
    try:
        gpu.empty_cache()
    except Exception:                                       # noqa: BLE001
        pass


def _grid_scores(L, sel, ref_full, ref_out, k_al, step, A_t):
    """Scores of particles sel on the local grid against both references; the bias statistics."""
    from celeris.engine import ctf_2d, has_bfactor
    b, dev = L.b, L.dev
    band = (L.kr >= 1) & (L.kr <= k_al)
    bix = torch.nonzero(band.reshape(-1)).squeeze(1)
    fyb = L.fy[:, None].expand(b, b // 2 + 1)[band]
    fxb = L.fx[None, :].expand(b, b // 2 + 1)[band]
    hwb = torch.where(fxb == 0, 0.5, 1.0)
    Rl = ab.local_rotations(step, 1).to(dev)
    dpsi = torch.arange(-1, 2, dtype=torch.float32) * step
    Rc = (ab.rotz(dpsi).to(dev)[:, None] @ Rl[None]).reshape(-1, 3, 3)
    J = len(Rc)
    ts = torch.tensor([-1.0, 0.0, 1.0], device=dev) * (L.box_a / b) * max(ab.LOCAL_SHIFT_MIN_PX, step / 3)
    sx, sy = torch.meshgrid(ts, ts, indexing="xy")
    sg = torch.stack([sx.reshape(-1), sy.reshape(-1)], 1)
    E = torch.exp(-1j * L.ph * (sg[:, 0, None] * fxb[None] + sg[:, 1, None] * fyb[None]))
    # noise: the residual against the full reference at the current poses (one pass, as the refinement's)
    s2 = None
    acc = dict(b_own=[], b_other=[], stick=[], spread=[], changed=[], err_full=[], err_out=[], err_cur=[],
               m_full=[], m_out=[], p_bf=[], p_bo=[], rank_bo=[], d_bias=[], ang=[], same_rot=[])
    for pass_ in (0, 1):
        rp = torch.zeros(int(L.kr.max()) + 2, device=dev)
        rc = torch.zeros_like(rp)
        shb = torch.round(L.kr[band]).long()
        for p0 in range(0, len(sel), 256):
            s_ = sel[p0:p0 + 256]
            j = L.idx[s_]
            nb = len(s_)
            x = L.clf._fetch_align(j, dev, b, kmax=k_al).flatten(1)[:, bix]
            ctf = ctf_2d(L.clf.ctf_p[j].to(dev), L.clf.optics, L.fy, L.fx, L.box_a,
                         bfactor=has_bfactor(L.clf.ctf_p)).flatten(1)[:, bix]
            Ai = L.A[s_.to(dev)]
            tt = L.t[s_.to(dev)]
            e_t = torch.exp(-1j * L.ph * (fxb * tt[:, 0, None] + fyb * tt[:, 1, None]))
            if pass_ == 0:
                P0 = ref_full.project(Ai, band)
                r = x - ctf * e_t * P0
                rp.index_add_(0, shb, (hwb * (r.real ** 2 + r.imag ** 2)).sum(0))
                rc.index_add_(0, shb, hwb * nb)
                continue
            Ac = Rc[None] @ Ai[:, None]
            Pf = ref_full.project(Ac.reshape(-1, 3, 3), band).reshape(nb, J, -1)
            Po = ref_out.project(Ac.reshape(-1, 3, 3), band).reshape(nb, J, -1)
            lf = ua.predictive_scores(Pf, None, x, ctf, e_t, E, s2[shb], hwb).reshape(nb, -1)
            lo = ua.predictive_scores(Po, None, x, ctf, e_t, E, s2[shb], hwb).reshape(nb, -1)
            bias = lf - lo
            own = (J // 2) * len(sg) + 4
            oth = torch.ones(bias.shape[1], dtype=torch.bool, device=dev)
            oth[own] = False
            acc["b_own"].append(bias[:, own].cpu())
            acc["b_other"].append(bias[:, oth].mean(1).cpu())
            acc["stick"].append((bias[:, own] - bias[:, oth].mean(1)).cpu())
            acc["spread"].append((lo.max(1).values - lo.mean(1)).cpu())
            bf, bo = lf.argmax(1), lo.argmax(1)
            acc["changed"].append((bf != bo).cpu())
            Af = Ac[torch.arange(nb, device=dev), bf // len(sg)].cpu()
            Ao = Ac[torch.arange(nb, device=dev), bo // len(sg)].cpu()
            At = A_t[s_]
            acc["err_full"].append(ua.angle_deg(Af, At))
            acc["err_out"].append(ua.angle_deg(Ao, At))
            acc["err_cur"].append(ua.angle_deg(Ai.cpu(), At))
            # switch diagnostics (all particles; read for the changed ones): margins in log-likelihood units (the
            # scores are half the log-likelihood, sigma2 = E|n|^2 per pixel), posteriors over the grid at T = 1
            ar = torch.arange(nb, device=dev)
            acc["m_full"].append((2 * (lf[ar, bf] - lf[ar, bo])).cpu())
            acc["m_out"].append((2 * (lo[ar, bo] - lo[ar, bf])).cpu())
            pf = torch.softmax(2 * lf, 1)
            acc["p_bf"].append(pf[ar, bf].cpu())
            acc["p_bo"].append(pf[ar, bo].cpu())
            acc["rank_bo"].append((lf > lf[ar, bo][:, None]).sum(1).cpu())
            acc["d_bias"].append((2 * (bias[ar, bf] - bias[ar, bo])).cpu())
            acc["ang"].append(ua.angle_deg(Af, Ao))
            acc["same_rot"].append((bf // len(sg) == bo // len(sg)).cpu())
        if pass_ == 0:
            s2 = rp / rc.clamp_min(1e-9)
            s2[rc == 0] = 1.0
    c = {k: torch.cat(v).float() for k, v in acc.items()}
    ch = c["changed"].bool()
    return dict(n=len(sel), bias_own=round(float(c["b_own"].mean()), 3), bias_other=round(float(c["b_other"].mean()), 3),
                stickiness=round(float(c["stick"].mean()), 3), stick_sd=round(float(c["stick"].std()), 3),
                score_spread=round(float(c["spread"].mean()), 3),
                changed_share=round(float(ch.float().mean()), 4),
                err_full_med=round(float(c["err_full"].median()), 3), err_out_med=round(float(c["err_out"].median()), 3),
                err_cur_med=round(float(c["err_cur"].median()), 3),
                err_full_changed=round(float(c["err_full"][ch].mean()), 3) if ch.any() else None,
                err_out_changed=round(float(c["err_out"][ch].mean()), 3) if ch.any() else None,
                p_best_med=round(float(c["p_bf"].median()), 4),
                **(_switch_stats(c, ch) if ch.any() else {}))


def _switch_stats(c: dict, ch: torch.Tensor) -> dict:
    """The changed particles' margins: m_full = 2 (s_full(best_full) - s_full(best_out)) (log-likelihood nats by which
    the full reference prefers its own choice), m_out the same for the reference without the group, d_bias the
    self-term's part of the gap, posteriors at T = 1 over the 243 grid points."""
    m = c["m_full"][ch]
    return dict(sw_m_full_med=round(float(m.median()), 3), sw_m_out_med=round(float(c["m_out"][ch].median()), 3),
                sw_tie_lt0p5=round(float((m < 0.5).float().mean()), 4), sw_tie_lt1=round(float((m < 1).float().mean()), 4),
                sw_clear_gt3=round(float((m > 3).float().mean()), 4),
                sw_p_bf_med=round(float(c["p_bf"][ch].median()), 4), sw_p_bo_med=round(float(c["p_bo"][ch].median()), 4),
                sw_p_bo_gt0p1=round(float((c["p_bo"][ch] > 0.1).float().mean()), 4),
                sw_bo_second=round(float((c["rank_bo"][ch] == 1).float().mean()), 4),
                sw_d_bias_med=round(float(c["d_bias"][ch].median()), 3),
                sw_ang_med=round(float(c["ang"][ch].median()), 3),
                sw_shift_only=round(float(c["same_rot"][ch].float().mean()), 4))
