# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""Held-out ("free") particles of a gold-standard half set, and the local regularisation's power chosen by their
likelihood (LocalRefine local_reg_choose "heldout"; abinitio.refine_particles(local_reg_heldout=)).

The free set: in each half set, FREE_FRAC of its physical particles (at most FREE_MAX, at least FREE_MIN, never more
than half of them; at least FREE_MIN when the half holds twice as many: on a small set more than a tenth), chosen by a
hash of the particle's identity - every row of one particle (symmetry copies, also
when each copy is loaded as an image of its own) free or not together, the same particles in every run of the same
input. While the power is being chosen these particles are left out of every reconstruction of their half, of the
half maps' noise groups and of the particle-weight fit; each free image's search (and its contrast scale and noise
residual) leaves one sector of its spectrum out (1 of SECTORS sectors of directions; a coefficient and its Friedel mate
in the same sector; the same sector for every row of a particle).

What "held out" means here: from the first iteration that chooses, the free particles are in none of the
reconstructions the candidate references are made from. They were not independent of the run before it: a
LocalRefine starts from a consensus refinement that held them, from poses refined against it and (with subtraction)
from images whose subtraction model was fitted to every particle. The first iteration's references (the consensus map
or its half maps) therefore still hold their data, and the other particles' poses of that first search were found
against them; from the next reconstruction on, the references are made without them. The scores test the candidate
references on the held-out sectors, which no search of the run has read. The pure-noise and phantom cases of
tests/test_refine_honesty.py measure what this leaves (12 of 12 on three seeds).

Each iteration and half (while the choice is open), every candidate power p gives a reference made as the E-step's
reference (localreg.local_regularise with that power, masked, padded, low-passed at the alignment band). Its score is
the mean held-out log-likelihood of that half's free images under the E-step's own local search: the rotation and
shift grid about the image's current pose, the pose priors and the hard limits,
    l_js = sum_k [ Re sum_{f in k} a conj(x_f) e_s e_t c_f P_j(R)_f / sigma2_k - a^2 sum_{f in k} c_f^2 |P_j(R)_f|^2 /
           (2 sigma2_k) ] + log prior_js
(a the image's contrast scale, c its CTF, the kx = 0 column at half weight; sigma2 that half's own residual noise
spectrum - nothing of the other half enters); the posterior over (j, s) from the kept coefficients (exp(TEMPERATURE
l_in)), the expected l over the held-out sector's interior (GUARD_PX inside its edges). The power with the highest
score makes that half's reference; scores that are not finite or do not differ are no evidence (the run's power, not
counted towards freezing).

Freezing, each half on its own: once a half chose the same power for STABLE consecutive iterations, that half's choice
is kept for the rest of the run and that half's free particles go back into its reconstructions and their sectors into
their searches. Nothing of the other half enters: neither the evidence, nor the moment a half's choice is frozen, nor the
moment its free particles return (the halves share the iteration count and the global per-shell FSC only); a run whose
choice is still open before its last search (scheduled, or a run about to stop early) ends it there (the last choice
kept), so every free particle is searched on its whole spectrum and eligible for the final reconstruction again (the
run's usual rejection of the worst-fitting particles, drop_frac, applies to it as to any other). Without freezing (a fixed free set to the end) the left-out
10 % cost the beta-gal half case 0.0025 in map-model FSC where the choice was the default power; a free set drawn again
each iteration chose the default power nearly everywhere (its images had been in earlier references, which then predict
them better) and failed a pure-noise honesty case.

Measured (research code, LocalRefine, ref_denmod on, map-model FSC in the focus region, 3 half splits each): HCN1
cytoplasmic region fixed power 1 / 4 / 9 +0.015 / +0.023 / +0.034 over no local_reg, the held-out choice +0.035
(chooses 9); CB1 receptor +0.015 / +0.013 / +0.009, held-out +0.007 (chooses 9); beta-gal half (chains A + B)
+0.001 / -0.006 / -0.016, held-out +0.001 (chooses 1). No fixed power was not worse than none on every case; fixed
power 4 failed the pure-noise honesty cases (7 of 12), 9 and the held-out choice passed (12 of 12). The defaults'
table (this code): docs/wiki/localrefine.md."""
from __future__ import annotations

import math

import numpy as np
import torch

FREE_FRAC = 0.10        # share of each half's particles held out while the power is chosen
FREE_MAX = 1500         # ... at most this many per half (the scoring's time and memory grow with it)
FREE_MIN = 100          # ... at least this many when the half has twice as many
SECTORS = 4             # a free image's held-out sector: 1 of this many sectors of directions (45 deg each)
GUARD_PX = 2.0          # the scores read a sector's coefficients at least this far (px) inside its edges
TEMPERATURE = 2.0       # factor on the half log-likelihood in the pose posterior (2: the full likelihood's)
POWERS = (1.0, 4.0, 6.0, 9.0)   # candidate local_reg powers (gain (2 s / (1 + 2 s)) ** power)
STABLE = 2              # successive iterations with the same choice in a half before it is frozen
SALT = 0x5EED_F2EE


def _splitmix(x: np.ndarray) -> np.ndarray:
    z = (x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    with np.errstate(over="ignore"):
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def select_free(groups, half, frac: float = FREE_FRAC, n_max: int = FREE_MAX, n_min: int = FREE_MIN,
                salt: int = SALT) -> torch.Tensor:
    """(n,) bool on the host: the free set - in each half set the particles (groups: each row's physical particle, e.g.
    its uid) whose hash is smallest, frac of the half's particles (between n_min and n_max, never more than half of
    them). Rows of one particle (symmetry copies) are free or not together."""
    g = np.asarray(torch.as_tensor(groups).cpu().numpy()).astype(np.int64)
    half = np.asarray(torch.as_tensor(half).cpu().numpy()).astype(np.int64)
    out = np.zeros(len(g), bool)
    for h in (0, 1):
        rows = np.nonzero(half == h)[0]
        if not len(rows):
            continue
        uq = np.unique(g[rows])
        cap = len(uq) // 2
        k = min(max(int(round(frac * len(uq))), min(n_min, cap)), int(n_max), cap)
        if k > 0:
            key = _splitmix(uq.astype(np.uint64) ^ np.uint64(salt))
            chosen = uq[np.argsort(key, kind="stable")[:k]]
            out[rows[np.isin(g[rows], chosen)]] = True
    return torch.as_tensor(out)


class HoldOut:
    """Each active row's held-out sector of its image spectrum (rows of one refine_particles call; groups: each row's
    physical particle - every row of a particle the same sector). keep(rows, d) -> (nb, b, b // 2 + 1) float: 0 on an
    active row's sector (its search does not read it), 1 elsewhere; inner(rows, d): 1 on the sector's interior
    (GUARD_PX from its edges), what the scores read."""

    def __init__(self, groups, active, b: int, n_sectors: int = SECTORS, guard_px: float = GUARD_PX,
                 salt: int = SALT + 7):
        from .engine import freqs
        g = np.asarray(torch.as_tensor(groups).cpu().numpy()).astype(np.int64)
        key = torch.as_tensor((_splitmix(g.astype(np.uint64) ^ np.uint64(salt)) >> np.uint64(2)).astype(np.int64))
        self.active = torch.as_tensor(active).bool().cpu()
        self.S, self.b = int(n_sectors), int(b)
        self.sector = torch.remainder(key, self.S)
        fy, fx = freqs(b, "cpu")
        FY, FX = fy[:, None].expand(b, b // 2 + 1), fx[None, :].expand(b, b // 2 + 1)
        # angle in [0, 180): a coefficient and its mate alike (the Nyquist column's mates are stored at +-ky: by |ky|)
        ang = torch.remainder(torch.rad2deg(torch.atan2(torch.where(FX == b // 2, FY.abs(), FY), FX)), 180.0)
        width = 180.0 / self.S
        sec = torch.clamp((ang / width).floor().long(), max=self.S - 1)
        dist = torch.deg2rad(torch.minimum(ang - sec * width, (sec + 1) * width - ang)) * torch.sqrt(FY ** 2 + FX ** 2)
        self.out = torch.stack([sec == k for k in range(self.S)]).float()                     # (S, b, bh)
        self.inn = torch.stack([(sec == k) & (dist >= guard_px) for k in range(self.S)]).float()
        self._dev = {}
        self._boxes = {}

    def _out_at(self, b: int, d):
        """The sectors (S, b, b // 2 + 1) at another box (they are angles: the same sectors at any box). A coefficient
        keeps the sector it has at the working box self.b: only that box's Nyquist column is read by |ky| (its mates),
        a cropped box's last column is an ordinary one there."""
        if int(b) == self.b:
            return self._on(d)[0]
        key = (int(b), str(torch.device(d)))
        if key not in self._boxes:
            from .engine import freqs
            fy, fx = freqs(int(b), "cpu")
            FY, FX = fy[:, None].expand(b, b // 2 + 1), fx[None, :].expand(b, b // 2 + 1)
            ang = torch.remainder(torch.rad2deg(torch.atan2(torch.where(FX == self.b // 2, FY.abs(), FY), FX)), 180.0)
            sec = torch.clamp((ang / (180.0 / self.S)).floor().long(), max=self.S - 1)
            self._boxes[key] = torch.stack([sec == k for k in range(self.S)]).float().to(d)
        return self._boxes[key]

    def _on(self, d):
        d = torch.device(d)
        if d not in self._dev:
            self._dev[d] = (self.out.to(d), self.inn.to(d))
        return self._dev[d]

    def set_active(self, active):
        """The rows whose sector is still held out (a half's rows leave it when that half's choice is frozen)."""
        self.active = torch.as_tensor(active).bool().cpu().clone()

    def keep(self, rows, d, b: int | None = None):
        rows = torch.as_tensor(rows).cpu().long()
        act = self.active[rows].to(d).float()[:, None, None]
        return 1.0 - act * self._out_at(self.b if b is None else b, d)[self.sector[rows].to(d)]

    def inner(self, rows, d):
        rows = torch.as_tensor(rows).cpu().long()
        return self._on(d)[1][self.sector[rows].to(d)]


class HeldOutImages:
    """The loaded images as refine_particles reads them while a held-out choice is open (is_open()): every read of a
    free image's spectrum - _fetch and _fetch_align, so every search, scale fit and noise estimate of the run - has its
    held-out sector set to zero first (before the alignment circle), at whatever box it is read. raw: the loaded set
    itself (the scorer's read of the held-out coefficients). Attributes are the loaded set's."""

    def __init__(self, clf, idx, hold: HoldOut, is_open):
        idx = torch.as_tensor(idx).cpu().long()
        rows = torch.nonzero(hold.active).squeeze(1)
        lut = torch.full((int(idx.max()) + 1 if len(idx) else 1,), -1, dtype=torch.long)
        lut[idx[rows]] = rows
        for k, v in dict(raw=clf, _lut=lut, _hold=hold, _is_open=is_open).items():
            object.__setattr__(self, k, v)

    def __getattr__(self, k):
        return getattr(object.__getattribute__(self, "raw"), k)

    def __setattr__(self, k, v):
        setattr(self.raw, k, v)

    def _keep(self, idx, b: int, d):
        """(positions in the batch of its free images, their keep masks (k, b, b // 2 + 1)), or None (choice closed, or
        no free image among them): masks for the free images only."""
        if not self._is_open():
            return None
        ii = torch.as_tensor(idx).cpu().long()
        r = torch.where(ii < len(self._lut), self._lut[ii.clamp(max=len(self._lut) - 1)], torch.full_like(ii, -1))
        sel = torch.nonzero((r >= 0) & self._hold.active[r.clamp(min=0)]).squeeze(1)    # (rows still held out)
        if not len(sel):
            return None
        return sel, self._hold.keep(r[sel], d, b)

    def _fetch(self, idx, dev, b, kmax=None):
        x = self.raw._fetch(idx, dev, b) if kmax is None else self.raw._fetch(idx, dev, b, kmax)
        k = self._keep(idx, x.shape[-2], x.device)
        if k is None:
            return x
        sel = k[0].to(x.device)
        x = x.clone()           # (a read may be a view of the loaded store: never changed in place)
        x[sel] = x[sel] * k[1]
        return x

    def _fetch_align(self, idx, dev, b, kmax=None, keep=None):
        k = self._keep(idx, b, dev)
        if k is not None:
            if keep is None:
                keep = k
            else:               # (the caller's dense mask, the free images' sectors applied to it)
                keep = keep.to(k[1].device).reshape(len(torch.as_tensor(idx)), b, b // 2 + 1).clone()
                keep[k[0].to(keep.device)] = keep[k[0].to(keep.device)] * k[1]
        kw = {} if kmax is None else {"kmax": kmax}
        if keep is not None:
            kw["keep"] = keep
        return self.raw._fetch_align(idx, dev, b, **kw)


def free_loglik(clf, idx, A, t, aa, sigma2, ref, b: int, box_a: float, k_al: float, Rc, sg, dev, hold, rows,
                terms=None, pad=2, grid_correct: bool = False, budget: float | None = None) -> float:
    """The mean held-out half log-likelihood per free image of the real b^3 reference ref, made as the E-step's
    reference (padded at pad / gridding correction, low-passed at k_al: abinitio.lowpass): hypotheses Rc (J, 3, 3)
    applied on the left of the images' current poses A (n, 3, 3) and shifts sg (Sh, 2) A added to t (n, 2) A - the
    E-step's local grid; terms(i, i2, Ac (nb, J, 3, 3), tt (nb, 2)) -> (nb, J, Sh) the log-priors of those hypotheses
    (-inf outside the hard limits), or None; aa (n,) the contrast scales; sigma2 the half's own noise spectrum per
    shell; posterior from the kept coefficients, the expected score over the held-out sectors' interiors (module
    docstring). idx: the images' indices in clf; rows: their rows in hold. Only shells where sigma2 is finite are
    scored (a half's own noise is known only where its own residuals were measured). NaN when the band holds no scored
    coefficient or a score is not finite. budget: bytes the batch may use (default: a quarter of the free memory)."""
    from .abinitio import TWO_PI, Volume, _kband, half_plane_weight, lowpass
    from .engine import ctf_2d, freqs, gpu_free, has_bfactor
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    sig = sigma2.to(dev).float()
    shk = torch.round(kr).long().clamp(max=len(sig) - 1)
    band = (kr >= 1) & (kr <= k_al) & torch.isfinite(sig[shk]) & (sig[shk] > 0) & (torch.round(kr) < len(sig))
    bix = torch.nonzero(band.reshape(-1)).squeeze(1)
    if not len(bix):
        return float("nan")
    shb = torch.round(kr[band]).long()
    isig = (1.0 / sig[shb]) * half_plane_weight(fx, band)
    fyb = fy[:, None].expand(b, b // 2 + 1)[band]
    fxb = fx[None, :].expand(b, b // 2 + 1)[band]
    ph = TWO_PI / box_a
    Rc, sg = Rc.to(dev).float(), sg.to(dev).float()
    J, Sh, F = len(Rc), len(sg), len(bix)
    E = torch.exp(-1j * ph * (sg[:, 0, None] * fxb[None] + sg[:, 1, None] * fyb[None]))      # (Sh, F)
    v = Volume(b, dev, pad=pad, grid_correct=grid_correct, spectrum=False)
    v.cl = True
    v.set_real(ref)
    lowpass(v, box_a / k_al, box_a)
    A, t, aa = A.to(dev).float(), t.to(dev).float(), aa.to(dev).float()
    per = max(1, J * Sh * F * 4 * 3 + J * F * 8 * 3)           # bytes per image: the shifted products and projections
    if budget is None:
        try:
            budget = 0.25 * float(gpu_free(dev))
        except Exception:                                      # noqa: BLE001 - a CPU run: a fixed small batch
            budget = 4 * per
    batch = int(max(1, min(16, budget // per)))
    total, n, n_sc = 0.0, len(idx), 0.0
    for i in range(0, n, batch):
        i2 = min(i + batch, n)
        j = torch.as_tensor(idx[i:i2]).cpu()
        nb = len(j)
        kf = hold.keep(rows[i:i2], dev)
        # the kept coefficients as the search reads them (the held-out sector zeroed before the alignment circle), the
        # held-out ones as loaded (no circle: it would mix the kept ones in)
        x = clf._fetch_align(j, dev, b, keep=kf, **_kband(clf, k_al)).flatten(1)[:, bix]               # (nb, F)
        xo = clf._fetch(j, dev, b, **_kband(clf, k_al)).flatten(1)[:, bix]
        ctf = ctf_2d(clf.ctf_p[j].to(dev), clf.optics, fy, fx, box_a, bfactor=has_bfactor(clf.ctf_p)).flatten(1)[:, bix]
        w_in = kf.reshape(nb, -1)[:, bix]
        del kf
        w_out = hold.inner(rows[i:i2], dev).reshape(nb, -1)[:, bix]
        n_sc += float(w_out.sum())
        e_t = torch.exp(-1j * ph * (fxb[None] * t[i:i2, 0, None] + fyb[None] * t[i:i2, 1, None]))
        q = x.conj() * e_t * ctf * isig
        qo = xo.conj() * e_t * ctf * isig
        Ac = Rc[None] @ A[i:i2, None]                                                                   # (nb, J, 3, 3)
        P = v.project(Ac.reshape(-1, 3, 3), band).reshape(nb, J, -1)                                    # (nb, J, F)
        a_ = aa[i:i2][:, None, None]
        pw = (P.real ** 2 + P.imag ** 2) * (ctf * ctf * isig)[:, None]                                   # (nb, J, F)
        l_in = torch.empty((nb, J, Sh), device=dev)
        l_out = torch.empty((nb, J, Sh), device=dev)
        Pq, Pqo = P * q[:, None], P * qo[:, None]
        for s_ in range(Sh):
            l_in[:, :, s_] = ((Pq * E[s_][None, None]).real * w_in[:, None]).sum(-1)
            l_out[:, :, s_] = ((Pqo * E[s_][None, None]).real * w_out[:, None]).sum(-1)
        del Pq, Pqo
        l_in = a_ * l_in - 0.5 * (a_ * a_) * (pw * w_in[:, None]).sum(-1)[:, :, None]
        l_out = a_ * l_out - 0.5 * (a_ * a_) * (pw * w_out[:, None]).sum(-1)[:, :, None]
        if terms is not None:
            lp_ = terms(i, i2, Ac, t[i:i2]).to(dev)
            l_in = l_in + lp_
            ok_ = torch.isfinite(lp_)
            l_out = torch.where(ok_, l_out, torch.zeros_like(l_out))
            del lp_, ok_
        post = torch.softmax(TEMPERATURE * l_in.reshape(nb, -1), 1).reshape(l_in.shape)
        part = float((post * l_out).sum())
        if not math.isfinite(part):             # an invalid reference: no score (never a winner)
            return float("nan")
        total += part
        del x, xo, ctf, w_in, w_out, e_t, q, qo, P, pw, l_in, l_out, post, Ac
    del v
    if n == 0 or n_sc <= 0:
        return float("nan")
    return total / n


class PowerChoice:
    """The held-out choice of the local regularisation's power over a run, each half on its own: candidates, each
    iteration's choice per half (None: no evidence in that half - scores not finite or all equal), and each half's
    frozen power (STABLE consecutive iterations with the same choice with evidence in that half). A half's free set
    goes back in when that half is frozen, whatever the other half chose."""

    def __init__(self, powers=POWERS, stable: int = STABLE):
        self.powers = tuple(float(p) for p in powers)
        self.stable = int(stable)
        self.history = []           # [(it, (power half 1 or None, power half 2 or None), [scores half 1], [scores half 2])]
        self.halves = [None, None]  # per half: (power, iteration, why) once frozen
        self.last_new = []          # the halves the last record() / freeze_last() froze

    @property
    def frozen(self):
        """(power half 1, power half 2) once both halves are frozen, else None."""
        return None if None in self.halves else (self.halves[0][0], self.halves[1][0])

    def half_frozen(self, h: int):
        return None if self.halves[h] is None else self.halves[h][0]

    @property
    def frozen_at(self):
        return None if None in self.halves else max(x[1] for x in self.halves)

    @property
    def frozen_why(self):
        if None in self.halves:
            return None
        w = sorted({x[2] for x in self.halves})
        return w[0] if len(w) == 1 else " / ".join(x[2] for x in self.halves)

    @staticmethod
    def best(scores, powers):
        """The power of the highest finite score, or None (no finite score, or none above the others)."""
        sc = [float(x) for x in scores]
        fin = [(x, p) for x, p in zip(sc, powers) if math.isfinite(x)]
        if not fin:
            return None
        hi = max(x for x, _ in fin)
        lo = min(x for x, _ in fin)
        if len(fin) < 2 or hi - lo <= 1e-9 * max(1.0, abs(hi)):
            return None
        return max(fin, key=lambda c: c[0])[1]

    def record(self, it: int, chosen, scores) -> bool:
        """Note iteration it's choices (power per half, None: no evidence in that half - it breaks that half's run of
        equal choices only); each half freezes on its own run of STABLE consecutive equal choices (the halves frozen by
        this call: last_new). True when this makes both halves frozen."""
        ch = tuple(None if c is None else float(c) for c in (chosen if chosen is not None else (None, None)))
        before = self.frozen
        self.last_new = []
        self.history.append((int(it), ch, [list(map(float, s)) for s in scores]))
        tail = self.history[-self.stable:]
        consecutive = len(tail) == self.stable and all(tail[k + 1][0] == tail[k][0] + 1 for k in range(len(tail) - 1))
        for h in (0, 1):
            if self.halves[h] is not None or not consecutive:
                continue
            last = [x[1][h] for x in tail]
            if last[0] is not None and all(c == last[0] for c in last):
                self.halves[h] = (last[0], int(it), "stable")
                self.last_new.append(h)
        return before is None and self.frozen is not None

    def freeze_last(self, it: int, default: float) -> tuple:
        """Before the run's last search with a half's choice still open: that half keeps its last choice with
        evidence (else the default power) - each half on its own (the halves frozen by it: last_new)."""
        self.last_new = []
        for h in (0, 1):
            if self.halves[h] is None:
                self.last_new.append(h)
                last = next((x[1][h] for x in reversed(self.history) if x[1][h] is not None), None)
                self.halves[h] = ((last, int(it), "last choice") if last is not None
                                  else (float(default), int(it), "no evidence"))
        return self.frozen

    def state(self):
        return (list(self.history), list(self.halves))

    def set_state(self, st):
        self.history, self.halves = list(st[0]), list(st[1])
        self.last_new = []

    def summary(self) -> dict:
        return dict(powers=list(self.powers), frozen=None if self.frozen is None else list(self.frozen),
                    frozen_after_iteration=self.frozen_at, frozen_why=self.frozen_why,
                    halves=[None if x is None else dict(power=x[0], iteration=x[1], why=x[2]) for x in self.halves],
                    choices=[dict(iteration=it, power=list(c),
                                  scores=[[round(x, 4) if math.isfinite(x) else None for x in s] for s in sc])
                             for it, c, sc in self.history])
