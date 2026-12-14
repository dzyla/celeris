# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""CtfRefine's local CTF terms: astigmatism, phase shift, B-factor and scale per micrograph (astigmatism and phase shift
also per particle), fitted after the per-particle defocus against the same half-map projections.

Model. A particle's CTF phase chi and envelope env (ctfrefine's: its refined defocus, the even phase, Ewald or flat)
get the terms of theta:

    chi += pi lambda s^2 (dD + a1 cos 2 phi + a2 sin 2 phi) + p        env *= exp(-B s^2 / 4)

dD a defocus change (a nuisance: the per-particle search set the defocus; it is fitted with the astigmatism and the
phase, which trade with it), (a1, a2) a change of the astigmatism vector (A), p a phase shift (rad), B a relative
B-factor (A^2). Each particle has its best scale a (profiled: a = max(N / D, 0)), so its log-likelihood gain over no
signal is l = a N - a^2 D / 2 with N = sum_k w Re(conj x m), D = sum_k w |m|^2 (w: the noise weights of the defocus
search), and the micrograph's terms maximise the sum of l over its particles: Gauss-Newton with the profiled Fisher
matrix H = a^2 (G - M M^T / D), G_pq = sum w Re(conj m_p m_q), M_p = sum w Re(conj m m_p), gradient a X - a^2 M,
X_p = sum w Re(conj x m_p); m_p = g_p V for the phase-like terms (g_p their chi derivatives, V = m with sin and cos
turned by 90 deg: on the Ewald sphere env (cos chi S + i sin chi D)), m_B = -s^2 / 4 m. Steps damped (Levenberg) and
limited (STEP_MAX), weak Gaussian priors (PRIOR_SD).

Acceptance (held out by half sets, as optics.heldout_gain): each micrograph's terms are fitted on its half-set-1
particles and scored on its half-set-2 particles (their own half map), and the other way round; the gain per
micrograph (nats) over micrographs gives z = mean / (sd / sqrt M). Applied when z >= the job's optics_min_z; then
fitted on all particles. Per particle (astigmatism / phase_shift "particle"): each particle's terms about its
micrograph's with a Gaussian prior whose spread is the particles' spread less their measurement noise (method of
moments; no real spread: the micrograph's values). Scale: per micrograph sum N / sum D at the fitted terms, relative to
the median micrograph; B relative to the median micrograph (only differences weight a reconstruction).
"""
from __future__ import annotations

import math

import numpy as np
import torch

TERMS = ("defocus", "astig_c", "astig_s", "phase", "bfactor")
STEP_MAX = dict(defocus=150.0, astig_c=150.0, astig_s=150.0, phase=0.25, bfactor=30.0)
PRIOR_SD = dict(defocus=3000.0, astig_c=3000.0, astig_s=3000.0, phase=3.0, bfactor=500.0)
MODES = ("off", "micrograph", "particle")


def mode(v, allowed=MODES) -> str:
    t = str(v or "off").strip().lower()
    t = {"none": "off", "false": "off", "0": "off", "mic": "micrograph", "micrographs": "micrograph",
         "per_micrograph": "micrograph", "particles": "particle", "per_particle": "particle"}.get(t, t)
    if t not in allowed:
        raise ValueError(f"{v!r}: one of {', '.join(allowed)}")
    return t


def terms_for(astigmatism: str = "off", bfactor: str = "off", phase_shift: str = "off") -> list:
    """The terms a job fits (TERMS order); the defocus nuisance with the astigmatism or the phase."""
    a, b, p = mode(astigmatism), mode(bfactor, ("off", "micrograph")), mode(phase_shift)
    t = []
    if a != "off" or p != "off":
        t.append("defocus")
    if a != "off":
        t += ["astig_c", "astig_s"]
    if p != "off":
        t.append("phase")
    if b != "off":
        t.append("bfactor")
    return t


class Basis:
    """The terms' derivatives on the band's pixels: of chi for the phase-like terms (g), of ln env for the B-factor
    (h = -s^2 / 4)."""

    def __init__(self, names, s2: torch.Tensor, ang: torch.Tensor, lam: float):
        self.names = list(names)
        q = math.pi * lam * s2
        g = dict(defocus=q, astig_c=q * torch.cos(2 * ang), astig_s=q * torch.sin(2 * ang), phase=torch.ones_like(s2))
        self.d = [None if n == "bfactor" else g[n] for n in self.names]
        self.h = -s2 / 4

    def apply(self, chi, env, theta):
        """chi, env (nb, F) with the terms theta (nb, P) added."""
        for k, gk in enumerate(self.d):
            if gk is None:
                env = env * torch.exp(theta[:, k, None] * self.h)
            else:
                chi = chi + theta[:, k, None] * gk
        return chi, env


def particle_terms(x, Pm, chi, env, w, basis: Basis, theta):
    """Per particle of a batch: (l, N, D, grad (nb, P), H (nb, P, P)) at the terms theta (nb, P), float64 on the
    CPU. x (nb, F) data, Pm (nb, F) or (2, nb, F) (Ewald: S, D) projections, chi / env (nb, F) without the terms,
    w (F,) the noise weights."""
    nb, P = len(x), len(basis.names)
    chi, env = basis.apply(chi, env, theta.to(chi.device, chi.dtype))
    sn, cs = torch.sin(chi), torch.cos(chi)
    if Pm.dim() == 3:
        U = env * (Pm[0] * sn - 1j * Pm[1] * cs)
        V = env * (Pm[0] * cs + 1j * Pm[1] * sn)
    else:
        U, V = env * sn * Pm, env * cs * Pm
    del sn, cs, chi, env
    xc = x.conj()
    A1, A2 = w * (xc * V).real, w * (xc * U).real
    A3, A4, A5 = w * (U.conj() * V).real, w * U.abs() ** 2, w * V.abs() ** 2
    del U, V, xc
    N, D = A2.sum(1), A4.sum(1)
    h = basis.h
    X = torch.stack([A2 @ h if g is None else A1 @ g for g in basis.d], 1)
    M = torch.stack([A4 @ h if g is None else A3 @ g for g in basis.d], 1)
    G = torch.empty((nb, P, P), device=x.device)
    for p, gp in enumerate(basis.d):
        for q in range(p, P):
            gq = basis.d[q]
            if gp is None and gq is None:
                v = A4 @ (h * h)
            elif gp is None or gq is None:
                v = A3 @ ((gq if gp is None else gp) * h)
            else:
                v = A5 @ (gp * gq)
            G[:, p, q] = v
            G[:, q, p] = v
    N, D, X, M, G = (v.cpu().double() for v in (N, D, X, M, G))
    Dc = D.clamp_min(1e-30)
    a = (N / Dc).clamp_min(0)
    ll = a * N - 0.5 * a * a * D
    grad = a[:, None] * X - (a * a)[:, None] * M
    H = (a * a)[:, None, None] * (G - M[:, :, None] * M[:, None, :] / Dc[:, None, None])
    return ll, N, D, grad, H


def _limits(names):
    return torch.tensor([STEP_MAX[n] for n in names], dtype=torch.float64)


def _prior(names):
    return torch.tensor([1.0 / PRIOR_SD[n] ** 2 for n in names], dtype=torch.float64)


def fit_groups(pass_fn, group: np.ndarray, n_groups: int, names, iters: int = 6, start=None, log=None, what: str = ""):
    """theta (n_groups, P) maximising each group's sum of l over its particles (+ the weak priors): Levenberg-Marquardt
    per group, a step kept only where the group's sum rose (else the damping grows), one pass per iteration.
    pass_fn(theta_rows (n, P) float64) -> (l, N, D, grad, H) per particle (particle_terms over every row). Returns
    (theta, l0 (n,) at the start, l (n,) at theta)."""
    P = len(names)
    g_t = torch.as_tensor(np.asarray(group, np.int64))
    theta = torch.zeros((n_groups, P), dtype=torch.float64) if start is None else torch.as_tensor(start).double().clone()
    lim, pr = _limits(names), _prior(names)

    def gsum(v):
        return torch.zeros((n_groups,) + v.shape[1:], dtype=torch.float64).index_add_(0, g_t, v)

    ll, _, _, grad, H = pass_fn(theta[g_t])
    l0 = ll.clone()
    L = gsum(ll) - 0.5 * ((theta ** 2) * pr).sum(1)
    lam = torch.full((n_groups,), 1e-3, dtype=torch.float64)
    for it in range(iters):
        gg = gsum(grad) - theta * pr
        HH = gsum(H) + torch.diag_embed(pr.expand(n_groups, -1))
        dg = torch.diagonal(HH, dim1=1, dim2=2).clamp_min(1e-30)
        step = torch.linalg.solve(HH + torch.diag_embed(lam[:, None] * dg), gg[..., None])[..., 0]
        step = torch.maximum(torch.minimum(step, lim), -lim)
        trial = theta + step
        ll_t, _, _, grad_t, H_t = pass_fn(trial[g_t])
        L_t = gsum(ll_t) - 0.5 * ((trial ** 2) * pr).sum(1)
        ok = L_t >= L - 1e-9
        theta = torch.where(ok[:, None], trial, theta)
        L = torch.where(ok, L_t, L)
        r = ok[g_t]
        ll = torch.where(r, ll_t, ll)
        grad = torch.where(r[:, None], grad_t, grad)
        H = torch.where(r[:, None, None], H_t, H)
        lam = torch.where(ok, lam / 3, lam * 10).clamp(1e-6, 1e6)
        if log is not None:
            log(f"[ctf] local terms{what}: pass {it + 1}, gain {float((ll - l0).sum()):.1f} nats, "
                f"{float(ok.double().mean()) * 100:.0f}% of the groups moved, largest step "
                + ", ".join(f"{n} {float(step[ok, k].abs().max()) if bool(ok.any()) else 0.0:.3g}"
                            for k, n in enumerate(names)))
        if bool(((step.abs() / lim).amax(1) < 1e-3)[ok].all()) and bool(ok.all()):     # converged
            break
    return theta, l0, ll


def _z(d: np.ndarray) -> float:
    d = np.asarray(d, np.float64)
    if len(d) < 3:
        return 0.0
    sd = d.std(ddof=1)
    return float(d.mean() / (sd / math.sqrt(len(d)))) if sd > 0 else 0.0


def heldout(pass_fn, mic: np.ndarray, half: np.ndarray, names, iters: int = 6, log=None) -> dict:
    """Each micrograph's terms fitted on its half-set-1 particles and scored on its half-set-2 particles, and the other
    way round: the held-out gain per micrograph (nats; micrographs with particles in both halves) and its z."""
    mic, half = np.asarray(mic, np.int64), np.asarray(half, np.int64) % 2
    M = int(mic.max()) + 1 if len(mic) else 0
    th, l0, l_in = fit_groups(pass_fn, mic * 2 + half, 2 * M, names, iters=iters, log=log, what=" (half sets apart)")
    l_out = pass_fn(th[torch.as_tensor(mic * 2 + (1 - half))])[0]
    d = np.bincount(mic, weights=(l_out - l0).numpy(), minlength=M)
    h1 = np.bincount(mic, weights=half, minlength=M)
    cnt = np.bincount(mic, minlength=M)
    ok = (h1 > 0) & (h1 < cnt)
    dm = d[ok]
    return dict(theta_halves=th, z=_z(dm), gain_nats=float(dm.sum()), micrographs=int(ok.sum()),
                in_sample_nats=float((l_in - l0).sum()), improved_share=float((dm > 0).mean()) if len(dm) else 0.0,
                per_micrograph_nats=dm, l0=l0, l_out=l_out)


def particle_spread(grad, H, idx) -> tuple[np.ndarray, np.ndarray]:
    """Per term of idx: the particles' real spread about their micrograph's value (method of moments: the robust
    variance (MAD) of the one-step estimates less their median measurement variance; 0 when not above the noise),
    and that median measurement variance."""
    k = len(idx)
    sub = H[:, idx][:, :, idx]
    good = torch.linalg.eigvalsh(sub)[:, 0] > 1e-12 * sub.diagonal(dim1=1, dim2=2).abs().amax(1).clamp_min(1e-30)
    tau2, noise = np.zeros(k), np.full(k, np.inf)
    if int(good.sum()) < 10:
        return tau2, noise
    inv = torch.linalg.inv(sub[good])
    d = (inv @ grad[good][:, idx, None])[..., 0].numpy()
    var = torch.diagonal(inv, dim1=1, dim2=2).numpy()
    for j in range(k):
        mad = 1.4826 * np.median(np.abs(d[:, j] - np.median(d[:, j])))
        noise[j] = float(np.median(var[:, j]))
        tau2[j] = max(mad * mad - noise[j], 0.0)
    return tau2, noise


def fit_particles(pass_fn, mic: np.ndarray, theta_mic, names, sub: list, iters: int = 3, tau2=None):
    """Per-particle terms sub (names) about each particle's micrograph's theta_mic, with a Gaussian prior of the
    particles' real spread (particle_spread, or tau2 given); the other terms stay at the micrograph's. Newton steps
    with that prior, limited (STEP_MAX). Returns (theta (n, P), tau2 (len(sub),), noise variance (len(sub),))."""
    base = theta_mic[torch.as_tensor(np.asarray(mic, np.int64))].clone()
    idx = [names.index(n) for n in sub]
    noise = np.full(len(idx), np.nan)
    if tau2 is None:
        _, _, _, grad, H = pass_fn(base)
        tau2, noise = particle_spread(grad, H, idx)
    theta = base.clone()
    if not np.any(tau2 > 0):
        return theta, tau2, noise
    prec = torch.as_tensor(np.where(tau2 > 0, 1.0 / np.maximum(tau2, 1e-30), 1e12))
    lim = _limits([names[i] for i in idx])
    eye = torch.eye(len(idx), dtype=torch.float64)
    for _ in range(iters):
        _, _, _, grad, H = pass_fn(theta)
        dev = theta[:, idx] - base[:, idx]
        gg = grad[:, idx] - dev * prec
        HH = H[:, idx][:, :, idx] + torch.diag_embed(prec.expand(len(theta), -1))
        HH = HH + 1e-9 * eye * HH.diagonal(dim1=1, dim2=2).abs().amax(1).clamp_min(1e-30)[:, None, None]
        step = torch.linalg.solve(HH, gg[..., None])[..., 0]
        theta[:, idx] += torch.maximum(torch.minimum(step, lim), -lim)
    return theta, tau2, noise


def particle_heldout(pass_a, pass_b, mic: np.ndarray, theta_mic, names, sub: list, iters: int = 3) -> dict:
    """Per-particle terms held out by pixels: fitted on one random half of the band's pixels (pass_a), scored on the
    other half (pass_b) against the micrograph's terms, and the other way round (the noise of the two halves is
    independent). The gain per micrograph and its z."""
    mic = np.asarray(mic, np.int64)
    base = theta_mic[torch.as_tensor(mic)]
    th_a, t_a, _ = fit_particles(pass_a, mic, theta_mic, names, sub, iters)
    th_b, t_b, _ = fit_particles(pass_b, mic, theta_mic, names, sub, iters)
    g = (pass_b(th_a)[0] - pass_b(base)[0]) + (pass_a(th_b)[0] - pass_a(base)[0])
    M = int(mic.max()) + 1 if len(mic) else 0
    dm = np.bincount(mic, weights=g.numpy(), minlength=M)[np.bincount(mic, minlength=M) > 0]
    return dict(z=_z(dm), gain_nats=float(dm.sum()), micrographs=int(len(dm)),
                improved_share=float((dm > 0).mean()) if len(dm) else 0.0,
                spread_halves=[np.sqrt(t_a).tolist(), np.sqrt(t_b).tolist()])


FAMILIES = dict(astigmatism=("astig_c", "astig_s"), phase_shift=("phase",), bfactor=("bfactor",))


def _ordered(terms) -> list:
    return [t for t in TERMS if t in set(terms)]


def _per_mic(mic, v, ok):
    M = len(ok)
    return np.bincount(mic, weights=np.asarray(v, np.float64), minlength=M)[ok]


def refine(make_pass, mic: np.ndarray, half: np.ndarray, settings: dict, min_z: float = 3.0, iters: int = 5,
           log=print) -> dict | None:
    """The local terms of one CtfRefine job. make_pass(names, pixels) -> pass_fn (particle_terms over every particle
    for the terms names; pixels None = the band, "a" / "b" = two random halves of its pixels); mic (n,) micrograph index
    from 0, half (n,) half set; settings {astigmatism, phase_shift, bfactor}. Each family (astigmatism, phase shift,
    B-factor; the defocus nuisance with the first two) is tested held out by half sets apart and applied when its z
    >= min_z; the accepted ones are fitted again on all particles from the halves' mean; per-particle families then
    by pixel halves (particle_heldout); the scale per micrograph held out by half sets on its own. Returns None
    (nothing asked) or dict(names, theta (n, P) per particle, theta_mic (M, P), scale_mic (M,) or None, report,
    per_mic {name: (M,) values})."""
    modes = dict(astigmatism=mode(settings.get("astigmatism")), phase_shift=mode(settings.get("phase_shift")),
                 bfactor=mode(settings.get("bfactor"), ("off", "micrograph")))
    fams = [f for f in FAMILIES if modes[f] != "off"]
    if not fams:
        return None
    mic, half = np.asarray(mic, np.int64), np.asarray(half, np.int64) % 2
    n, M = len(mic), int(mic.max()) + 1
    names = terms_for(**modes)
    run = make_pass(names, None)
    log(f"[ctf] local CTF terms ({', '.join(names)}) on {n:,} particles in {M:,} micrographs: fitted per micrograph "
        f"on each half set, scored on the other")
    held = heldout(run, mic, half, names, iters=iters, log=log)
    th, l0 = held["theta_halves"], held["l0"]
    h1 = np.bincount(mic, weights=half, minlength=M)
    cnt = np.bincount(mic, minlength=M)
    ok = (h1 > 0) & (h1 < cnt)
    fam_rep, keep_terms = {}, []
    for f in fams:
        cols = list(FAMILIES[f]) + (["defocus"] if f != "bfactor" else [])
        if len(fams) == 1:
            dm = held["per_micrograph_nats"]
        else:                               # what the family adds out of sample: all terms against all but it, each
            rest = terms_for(**{g: (modes[g] if g != f else "off") for g in FAMILIES})     # fitted on the halves
            h_r = heldout(make_pass(rest, None), mic, half, rest, iters=iters, log=log) if rest else dict(l_out=l0)
            dm = _per_mic(mic, (held["l_out"] - h_r["l_out"]).numpy(), ok)
        z = _z(dm)
        fam_rep[f] = dict(mode=modes[f], z=round(z, 2), gain_nats=round(float(dm.sum()), 2),
                          improved_share=round(float((dm > 0).mean()) if len(dm) else 0.0, 4), applied=bool(z >= min_z))
        log(f"[ctf] {f} per micrograph, held out: gain {dm.sum():.1f} nats over {len(dm)} micrographs, z {z:.2f} "
            f"(needs {min_z:g}): {'applied' if z >= min_z else 'not applied'}")
        if z >= min_z:
            keep_terms += cols
    fin = _ordered(keep_terms)
    report = dict(settings=modes, terms=names, applied_terms=fin, min_z=float(min_z), micrographs=int(M),
                  heldout=dict(z=round(held["z"], 2), gain_nats=round(held["gain_nats"], 2), micrographs=held["micrographs"],
                               improved_share=round(held["improved_share"], 4),
                               in_sample_nats=round(held["in_sample_nats"], 2)),
                  families=fam_rep)
    theta_mic = torch.zeros((M, len(fin)), dtype=torch.float64)
    theta = torch.zeros((n, len(fin)), dtype=torch.float64)
    run_f = None
    if fin:
        ix = [names.index(t) for t in fin]
        n1 = torch.as_tensor(h1, dtype=torch.float64)[:, None]
        n0 = torch.as_tensor(cnt - h1, dtype=torch.float64)[:, None]
        start = (th[0::2][:, ix] * n0 + th[1::2][:, ix] * n1) / (n0 + n1).clamp_min(1)
        run_f = make_pass(fin, None)
        theta_mic, l0f, lf = fit_groups(run_f, mic, M, fin, iters=max(iters - 1, 2), start=start, log=log,
                                        what=" (all particles)")
        report["in_sample_nats"] = round(float((lf - l0f).sum()), 2)
        theta = theta_mic[torch.as_tensor(mic)].clone()
        sub_all = []
        for f in ("astigmatism", "phase_shift"):
            if modes.get(f) != "particle" or not fam_rep.get(f, {}).get("applied"):
                continue
            sub = list(FAMILIES[f])
            ph = particle_heldout(make_pass(fin, "a"), make_pass(fin, "b"), mic, theta_mic, fin, sub)
            ph["applied"] = bool(ph["z"] >= min_z)
            fam_rep[f]["particle"] = dict(z=round(ph["z"], 2), gain_nats=round(ph["gain_nats"], 2),
                                          improved_share=round(ph["improved_share"], 4), applied=ph["applied"],
                                          spread_pixel_halves=[[round(v, 4) for v in s_] for s_ in ph["spread_halves"]])
            log(f"[ctf] {f} per particle, held out by pixel halves: gain {ph['gain_nats']:.1f} nats, z {ph['z']:.2f}: "
                + ("applied" if ph["applied"] else "the micrographs' values kept"))
            if ph["applied"]:
                sub_all += sub
        if sub_all:
            theta, tau2, noise = fit_particles(run_f, mic, theta_mic, fin, _ordered(sub_all))
            for t_, v_, e_ in zip(_ordered(sub_all), tau2, noise):
                report.setdefault("particle_spread", {})[t_] = dict(spread=round(float(np.sqrt(v_)), 4),
                                                                    noise=round(float(np.sqrt(e_)), 4))
    scale_mic = None
    if modes["bfactor"] != "off":                   # the scale per micrograph, held out by half sets on its own
        _, N, D, _, _ = (run_f(theta) if run_f is not None else run(torch.zeros((n, len(names)), dtype=torch.float64)))
        N, D = N.numpy(), D.numpy()
        g = mic * 2 + half
        s_h = np.bincount(g, weights=N, minlength=2 * M) / np.maximum(np.bincount(g, weights=D, minlength=2 * M), 1e-30)
        c = float(N.sum() / max(D.sum(), 1e-30))
        a_o = s_h[mic * 2 + (1 - half)]

        def ll_(a):
            return a * N - 0.5 * a * a * D
        dm = _per_mic(mic, ll_(a_o) - ll_(np.full(n, c)), ok)
        z = _z(dm)
        s_m = np.bincount(mic, weights=N, minlength=M) / np.maximum(np.bincount(mic, weights=D, minlength=M), 1e-30)
        s_rel = s_m / max(float(np.median(s_m[cnt > 0])), 1e-30)
        applied = bool(z >= min_z)
        report["scale"] = dict(z=round(z, 2), gain_nats=round(float(dm.sum()), 2), applied=applied,
                               improved_share=round(float((dm > 0).mean()) if len(dm) else 0.0, 4),
                               p05_p95=[round(float(np.percentile(s_rel[cnt > 0], 5)), 4),
                                        round(float(np.percentile(s_rel[cnt > 0], 95)), 4)])
        log(f"[ctf] scale per micrograph, held out: gain {dm.sum():.1f} nats, z {z:.2f}, 5-95 % "
            f"{report['scale']['p05_p95'][0]:.3f} - {report['scale']['p05_p95'][1]:.3f}: "
            + ("applied" if applied else "not applied"))
        if applied:
            scale_mic = np.clip(s_rel, 0.05, 20.0)
    per_mic = {}
    tm = theta_mic.numpy().copy()
    if "astig_c" in fin:
        per_mic["astig_change_a"] = np.hypot(tm[:, fin.index("astig_c")], tm[:, fin.index("astig_s")])
    if "phase" in fin:
        per_mic["phase_deg"] = np.degrees(tm[:, fin.index("phase")])
    if "bfactor" in fin:
        b_ = tm[:, fin.index("bfactor")]
        b_ = b_ - np.median(b_[cnt > 0])
        theta[:, fin.index("bfactor")] = torch.as_tensor(b_)[torch.as_tensor(mic)]
        tm[:, fin.index("bfactor")] = b_
        per_mic["bfactor_a2"] = b_
    if scale_mic is not None:
        per_mic["scale"] = scale_mic
    if "defocus" in fin:
        per_mic["defocus_change_a"] = tm[:, fin.index("defocus")]
    for k, v in per_mic.items():
        v_ = np.asarray(v)[cnt > 0]
        report.setdefault("values", {})[k] = dict(median=round(float(np.median(v_)), 4),
                                                  p05=round(float(np.percentile(v_, 5)), 4),
                                                  p95=round(float(np.percentile(v_, 95)), 4))
    report["applied"] = bool(fin) or scale_mic is not None
    return dict(names=fin, theta=theta, theta_mic=torch.as_tensor(tm), scale_mic=scale_mic, report=report,
                per_mic=per_mic, gain_per_mic=held["per_micrograph_nats"], has=cnt > 0)


def per_particle(loc: dict | None, mic: np.ndarray) -> dict:
    """The terms of every particle (rows of mic) as arrays: defocus (A), astig_c / astig_s (A), phase (rad),
    bfactor (A^2, relative), scale (relative); zeros / ones where not applied."""
    n = len(mic)
    out = dict(defocus=np.zeros(n), astig_c=np.zeros(n), astig_s=np.zeros(n), phase=np.zeros(n),
               bfactor=np.zeros(n), scale=np.ones(n))
    if loc is None:
        return out
    th = loc["theta"].numpy()
    for k, t in enumerate(loc["names"]):
        out[t] = th[:, k].copy()
    if loc["scale_mic"] is not None:
        out["scale"] = np.asarray(loc["scale_mic"])[np.asarray(mic, np.int64)]
    return out


def per_micrograph(loc: dict | None, M: int) -> dict:
    """As per_particle, one row per micrograph (for particles without a pose on a fitted micrograph)."""
    return per_particle(None if loc is None else dict(loc, theta=loc["theta_mic"]), np.arange(M))


CTF_COLUMN = dict(phase_shift=3, ctf_bfactor=4, ctf_scale=5)      # their columns in a (n, 6) CTF parameter array


def extra_columns(ctf6) -> dict:
    """The table columns of a (n, 6) CTF parameter array beyond the defocus (phase_shift deg, ctf_bfactor A^2,
    ctf_scale) where any row differs from the default: what a job writing particles carries on."""
    c = np.asarray(ctf6, np.float64)
    out = {}
    if c.ndim == 2 and c.shape[1] > 3 and np.any(c[:, 3] != 0):
        out["phase_shift"] = c[:, 3].astype(np.float32)
    if c.ndim == 2 and c.shape[1] > 4 and np.any(c[:, 4] != 0):
        out["ctf_bfactor"] = c[:, 4].astype(np.float32)
    if c.ndim == 2 and c.shape[1] > 5 and np.any(c[:, 5] != 1):
        out["ctf_scale"] = c[:, 5].astype(np.float32)
    return out


def astig_columns(du, dv, ang_deg, a1, a2, dD):
    """(U, V, angle deg) after the astigmatism vector change (a1, a2) and the mean change dD (arrays)."""
    du, dv, a = (np.asarray(v, np.float64) for v in (du, dv, np.radians(ang_deg)))
    m, h = 0.5 * (du + dv) + dD, 0.5 * (du - dv)
    c, s = h * np.cos(2 * a) + a1, h * np.sin(2 * a) + a2
    h2 = np.hypot(c, s)
    a2_ = 0.5 * np.arctan2(s, c)
    return m + h2, m - h2, np.degrees(a2_)


def figure(path, loc: dict, title_: str):
    """ctf_local.png: the per-micrograph values that were applied and every held-out test's z against its threshold."""
    from .plotstyle import themed
    themed(_draw)(path, loc, title_)


def _draw(path, loc, title_):
    from .plotstyle import T, grid_y, note, plt, title
    rep, per_mic, has = loc["report"], loc["per_mic"], np.asarray(loc["has"], bool)
    keys = [k for k in ("defocus_change_a", "astig_change_a", "phase_deg", "bfactor_a2", "scale") if k in per_mic]
    n = len(keys) + 2
    fig, ax = plt.subplots(1, n, figsize=(4.0 * n, 4.0))
    fig.subplots_adjust(left=0.05, right=0.98, top=0.76, bottom=0.2, wspace=0.38)
    lab = dict(defocus_change_a=("Mean defocus (nuisance)", "change (Å)"),
               astig_change_a=("Astigmatism", "|change of the astigmatism vector| (Å)"),
               phase_deg=("Phase shift", "change (deg)"), bfactor_a2=("B-factor", "relative to the median (Å²)"),
               scale=("Scale", "relative to the median"))
    for a, k in zip(ax[:len(keys)], keys):
        v = np.asarray(per_mic[k], np.float64)[has]
        a.plot(np.arange(len(v)), v, "o", ms=2.5, color=T.series[0], alpha=0.7)
        a.set(xlabel="micrograph", ylabel=lab[k][1], title=lab[k][0] + " per micrograph")
        note(a, f"median {np.median(v):.3g}\n5-95 %: {np.percentile(v, 5):.3g} .. {np.percentile(v, 95):.3g}",
             "upper right")
        grid_y(a)
    a = ax[-2]
    g = np.asarray(loc.get("gain_per_mic") if loc.get("gain_per_mic") is not None else [0.0], np.float64)
    lim = float(np.percentile(np.abs(g), 99)) * 1.1 + 1e-6
    a.hist(np.clip(g, -lim, lim), bins=40, color=T.series[1])
    a.axvline(0, color=T.ink3, lw=1, ls="--")
    h = rep.get("heldout") or {}
    a.set(xlabel="held-out gain per micrograph (nats)", ylabel="micrographs", title="All terms, half sets apart")
    note(a, f"z {h.get('z', 0):.1f}\n{(g > 0).mean() * 100:.0f}% of micrographs gain", "upper right")
    grid_y(a)
    a = ax[-1]
    rows = []
    for f, r in (rep.get("families") or {}).items():
        rows.append((f.replace("_", " ") + " / mic", r["z"], r["applied"]))
        if "particle" in r:
            rows.append((f.replace("_", " ") + " / particle", r["particle"]["z"], r["particle"]["applied"]))
    if "scale" in rep:
        rows.append(("scale / mic", rep["scale"]["z"], rep["scale"]["applied"]))
    y = np.arange(len(rows))
    a.barh(y, [max(min(r[1], 50.0), -10.0) for r in rows],
           color=[T.series[2] if r[2] else T.ink3 for r in rows])
    a.axvline(rep.get("min_z", 3.0), color=T.series[3], lw=1.2, ls="--")
    a.set_yticks(y)
    a.set_yticklabels([r[0] for r in rows])
    a.invert_yaxis()
    a.set(xlabel="held-out z (clipped to -10 .. 50)", title=f"Tests (applied at z >= {rep.get('min_z', 3):g})")
    title(fig, "Local CTF terms" + (": " + ", ".join(rep.get("applied_terms") or []) if rep.get("applied_terms") else
                                    ": none applied"), title_)
    fig.savefig(path)
    plt.close(fig)
