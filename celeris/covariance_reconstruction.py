# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Fixed-pose maps of single particles (ModeMaps kind "kernel").

Local constant kernel regression adapted from Gilles & Singer (RECOVAR, PNAS 2025,
https://pmc.ncbi.nlm.nih.gov/articles/PMC11892586/; their code was not consulted). The two halves are fitted
separately; support is chosen per target by held-out image prediction. kernel_method "ranked" (the default,
covariance_ranked) chooses among complete maps; "legacy" (experimental; version-1 jobs) writes those local maps.
Prefix (rank) selection, the shared mean at rank zero and the map choice are Celeris's own, on fixed poses: no
component is updated through coordinate-weighted projection and back-projection.
"""
from dataclasses import dataclass
import math
import time
from types import SimpleNamespace

import numpy as np
import torch

from . import abinitio as ab, covmodes, gpu, modes
from .engine import ctf_2d, freqs, has_bfactor


@dataclass
class Panel:
    clf: object
    idx: torch.Tensor
    A: torch.Tensor
    t: torch.Tensor
    box: int
    res: float
    mask: torch.Tensor | None
    output: int
    sym: str = "C1"
    highpass: float = 0.
    scale: bool = True

    def __post_init__(self):
        if len(torch.unique(self.idx)) != len(self.idx) or len(self.A) != len(self.idx) or len(self.t) != len(self.idx):
            raise ValueError("A kernel fit requires one pose per distinct image")
        self.limit = min(self.box / 2 - 2, self.clf.box_a / self.res)
        self.lo = math.floor(1.1*self.limit) + 2
        self.hi = self.output//2 - max(1, self.output//32)
        if self.lo == self.hi:
            self.lo -= 1  # keep a full annulus, still strictly above the coordinate band
        if self.lo > self.hi:
            raise ValueError(f"No held-out band between the modes' band (shell {self.limit:.0f}) and Nyquist of the "
                             f"{self.output}-pixel output grid: load a finer grid (max_res_a) or use a Modes3D job "
                             "with a coarser filter_res_a")

    def predict(self, model, rows, res=None):
        return covmodes.marginal_loglik(self.clf, self.idx[rows], self.A[rows], self.t[rows], model,
                                        res or self.res, self.highpass, self.scale, diagnostics=True)


def split(half, train, valid, queries):
    """Keep target, fit, rank validation and local prediction disjoint, preserving the supplied halves."""
    half = np.asarray(half)
    train, valid, queries = (np.asarray(x, dtype=np.int64) for x in (train, valid, queries))
    rows = np.r_[train, valid, queries]
    if (not len(queries) or len(np.unique(rows)) != len(rows) or rows.min() < 0 or rows.max() >= len(half)
            or not np.isin(half[rows], [0, 1]).all()):
        raise ValueError("Expected disjoint training, validation and target rows with assigned halves")
    out = []
    for h in (0, 1):
        fit = train[half[train] == h]
        v = valid[half[valid] == h]
        if len(fit) < 8 or len(v) < 4:
            raise ValueError("Each half needs at least eight fitting and four validation images")
        out.append((fit, v[::2], v[1::2]))
    return out


def choose_rank(scores):
    """Smallest predictive prefix within one paired SE of the best on the same validation rows."""
    n = len(next(iter(scores.values())))
    candidates = {}
    for cap, ll in scores.items():
        if n < 2 or ll.shape != (n, cap+1) or not np.isfinite(ll).all():
            raise ValueError("Expected paired finite prefix scores including the zero covariance")
        candidates.update({(k, cap): ll[:, k] for k in range(cap+1)})
    best = max(sorted(candidates), key=lambda key: candidates[key].mean())
    gaps = {}
    for key, values in candidates.items():
        diff = candidates[best] - values
        gaps[key] = (float(diff.mean()), float(diff.std(ddof=1)/np.sqrt(n)))
    k, cap = min(key for key, (gap, se) in gaps.items() if gap <= se)
    return dict(rank=k, cap=cap, best_rank=best[0], best_cap=best[1], n=n,
                loss_nats=gaps[k, cap][0], paired_se=gaps[k, cap][1],
                means={str(c): x.mean(0).tolist() for c, x in scores.items()})


def fit_family(p, train, validation, caps, steps, seed, log=lambda *_: None, *, peaks=None):
    """Fit each cap once. The validation images have no role in starts, masks or optimizer stopping."""
    train, validation = np.asarray(train), np.asarray(validation)
    rows = np.r_[train, validation]
    if (len(validation) < 2 or len(np.unique(rows)) != len(rows) or rows.min() < 0 or
            rows.max() >= len(p.idx) or not caps or min(caps) < 1 or
            list(caps) != sorted(set(caps)) or max(caps) >= len(train)):
        raise ValueError("Use increasing positive rank caps and separate validation rows")
    scores, fits, costs = {}, {}, []
    clf, dev = p.clf, p.clf.dev
    envelope = getattr(clf, "envelope_a", 0.)
    for cap in caps:
        gpu.synchronize(dev)
        if peaks is not None and gpu.is_gpu(dev):
            peaks.append(gpu.max_memory_allocated(dev)/1e9)
            gpu.reset_peak_memory_stats(dev)
        start = time.perf_counter()
        log(f"[kernel] fitting {len(train)} images, rank {cap}, seed {seed}")
        try:
            clf.envelope_a = 0.
            r = modes.solve(clf, p.idx[train], p.A[train], p.t[train], n_comp=cap, n_iter=steps, box=p.box,
                            filter_res_a=p.res, highpass_a=p.highpass, scale=p.scale, sym=p.sym, mask=p.mask,
                            seed=seed, log=lambda *_: None)
        finally:
            clf.envelope_a = envelope
        gpu.synchronize(dev)
        t_fit = time.perf_counter()-start
        fit_peak = gpu.max_memory_allocated(dev)/1e9 if peaks is not None and gpu.is_gpu(dev) else None
        scores[cap] = p.predict(r, validation)["ll"]
        gpu.synchronize(dev)
        costs.append(dict(cap=cap, fit_s=t_fit, validation_s=time.perf_counter()-start-t_fit,
                          steps=r["steps_kept"], seed=seed,
                          cumulative_gpu_gb=gpu.max_memory_allocated(dev)/1e9 if gpu.is_gpu(dev) else None))
        if peaks is not None:
            costs[-1]['fit_peak_gb'] = fit_peak
            if gpu.is_gpu(dev):
                costs[-1]['cumulative_gpu_gb'] = max(*peaks, costs[-1]['cumulative_gpu_gb'])
        fits[cap] = SimpleNamespace(model=r, train=train, rank_validation=validation, rank=cap, z=r["z"].numpy())
    report = choose_rank(scores)
    cap, k = report["cap"], report["rank"]
    sel = fits[cap]
    if k != cap:
        # The posterior of a prefix differs from a slice of a higher-rank posterior.
        r = sel.model
        small = dict(r, basis=r["basis"][:k], sd=r["sd"][:k])
        if k:
            pred = p.predict(small, train)
            z, var = pred["z"], pred["z_var"]
        else:
            z = var = np.empty((len(train), 0), np.float32)
        small.update(z=torch.from_numpy(z), z_var=torch.from_numpy(var))
        sel = SimpleNamespace(model=small, train=train, rank_validation=validation, rank=k, z=z)
    return SimpleNamespace(default=fits[caps[0]], selected=sel, largest=fits[caps[-1]], by_cap=fits,
                           report=report, costs=costs)


def embed(p, fit, rows):
    if fit.rank:
        return p.predict(fit.model, rows)
    # Score the mean using a single zero column so the projection routine never takes a zero-size FFT.
    model = fit.model
    null = dict(model, basis=torch.zeros_like(model["mean"])[None], sd=torch.zeros(1))
    pred = p.predict(null, rows)
    return dict(ll=pred["ll"][:, :1], z=pred["z"][:, :0], z_var=pred["z_var"][:, :0])


def neighbors(z, q, count):
    if not 0 < count <= len(z):
        raise ValueError("Invalid neighborhood size")
    d2 = np.sum((z-q)**2, axis=1)
    if not np.isfinite(d2).all():
        raise ValueError("Nonfinite kernel distances")
    rows = np.argpartition(d2, count-1)[:count]
    edge = float(d2[rows].max())
    return rows, np.exp(-2*d2[rows]/max(edge, 1e-20)), .5*math.sqrt(edge)


def pick_width(loss):
    if not loss or not np.isfinite(list(loss.values())).all():
        raise ValueError("Missing or nonfinite local validation losses")
    return min(loss, key=lambda k: (loss[k], -k))


def raw_map(p, rows, weights):
    """Unfiltered density for exactly one half. The weights enter both normal-equation sums once."""
    clf, b = p.clf, p.output
    dev = clf.dev
    fy, fx = freqs(b, dev)
    ops = ab.symmetry_ops(p.sym).to(dev)
    v = ab.Volume(b, dev, pad=ab.auto_pad(b, 1, dev), grid_correct=True, spectrum=False)
    v.clear()
    batch = max(16, min(1024, 20_000_000//(b*b)))
    for i in range(0, len(rows), batch):
        s = rows[i:i+batch]
        j = p.idx[s]
        ctf = ctf_2d(clf.ctf_p[j].to(dev), clf.optics, fy, fx, clf.box_a, bfactor=has_bfactor(clf.ctf_p))
        tx, ty = p.t[s].to(dev).T
        ramp = torch.exp((2j*math.pi/clf.box_a)*(tx[:, None, None]*fx[None, None, :] +
                                                  ty[:, None, None]*fy[None, :, None]))
        w = torch.as_tensor(weights[i:i+batch], device=dev, dtype=torch.float32)[:, None, None]
        v.insert(clf._fetch(j, dev, b)*ramp*ctf*w, ctf.square()*w, p.A[s].to(dev), kmax=b/2-1, ops=ops)
    ab._regularise_solve(v, .02)
    v.free_acc()
    return v.real()


def projector(p, volume):
    """The volume's Fourier grid for projections (a tensor, or a projector made before: returned as it is)."""
    if isinstance(volume, ab.Volume):
        return volume
    v = ab.Volume(p.output, p.clf.dev)
    v.set_real(volume)
    return v


def row_batch(p, n):
    """Held-out images projected at once: about ten image-sized complex arrays each, within half the planned free
    GPU memory (2 GB on the CPU), so any output box and any number of rows fit."""
    b, dev = p.output, p.clf.dev
    per = 10*b*(b//2+1)*8
    if gpu.is_gpu(dev):
        from .engine import gpu_free
        budget = gpu_free(dev)/2
    else:
        budget = 2e9
    return int(max(1, min(n, budget//per)))


def projection_components(p, volume, rows, common=None):
    """Share the exact projection, scale and scoring pixels with the contrast diagnostics. volume: a map or a
    projector (projector(p, map)); all rows at once - prediction_error batches them."""
    clf, b = p.clf, p.output
    dev = clf.dev
    fy, fx = freqs(b, dev)
    v = projector(p, volume)
    j = p.idx[rows]
    tx, ty = p.t[rows].to(dev).T
    c = ctf_2d(clf.ctf_p[j].to(dev), clf.optics, fy, fx, clf.box_a, bfactor=has_bfactor(clf.ctf_p))
    ramp = torch.exp((-2j*math.pi/clf.box_a)*(tx[:, None, None]*fx[None, None, :] +
                                               ty[:, None, None]*fy[None, :, None]))
    model = v.project(p.A[rows].to(dev))*c*ramp
    obs = clf._fetch(j, dev, b)
    freq = (fy[:, None]**2 + fx[None, :]**2).sqrt()
    low = (freq > 0) & (freq < (common if common is not None else p.lo-1))
    test = (freq >= p.lo) & (freq <= p.hi)
    scale = ((model[:, low].conj()*obs[:, low]).real.sum(1) /
             model[:, low].abs().square().sum(1).clamp_min(1e-20)).clamp_min(0.)
    return model, obs, scale, freq, test


def prediction_error(p, volume, rows, *, components=False, common=None, test_bands=None):
    """Excess Fourier squared error over a zero predictor, above all frequencies used to infer codes. The rows are
    projected in batches (row_batch); the result is the same as one pass over all of them."""
    rows = np.asarray(rows)
    v = projector(p, volume)
    k = row_batch(p, len(rows))
    if len(rows) <= k:
        return _prediction_error(p, v, rows, components, common, test_bands)
    parts = [_prediction_error(p, v, rows[i:i+k], components, common, test_bands) for i in range(0, len(rows), k)]
    if components:
        return {key: np.concatenate([x[key] for x in parts]) for key in parts[0]}
    if test_bands is None:
        return np.concatenate(parts)
    return np.concatenate([x[0] for x in parts]), np.concatenate([x[1] for x in parts])


def _prediction_error(p, volume, rows, components, common, test_bands):
    model, obs, scale, freq, test = projection_components(p, volume, rows, common)
    pred = model[:, test]*scale[:, None]
    if components:
        power = pred.abs().square().mean(1)
        cross = (obs[:, test].conj()*pred).real.mean(1)
        metrics = dict(power=power, cross=cross, scale=scale, high=power-2*cross)
        if common is not None:
            band = (freq >= common) & (freq <= p.limit)
            v = model[:, band]*scale[:, None]
            metrics["common"] = (v.abs().square()-2*(obs[:, band].conj()*v).real).mean(1)
        return {key: x.cpu().numpy().astype(np.float64) for key, x in metrics.items()}
    error = (pred.abs().square()-2*(obs[:, test].conj()*pred).real).mean(1).cpu().numpy()
    if test_bands is None:
        return error
    # Test the delivered map including projection leakage between adjacent extension bands.
    projected = model*scale[:, None, None]
    losses = projected.abs().square()-2*(obs.conj()*projected).real
    shell = freq.round()
    by_band = [losses[:, (shell >= lo) & (shell <= hi)].mean(1) for lo, hi in test_bands]
    return error, torch.stack(by_band, dim=1).cpu().numpy() if by_band else np.empty((len(rows), 0))


def local_estimates(p, fit, validation, queries, counts, n_val=64):
    """Yield (adaptive, widest) for each anchor. The untouched anchor supplies only low-band coordinates."""
    rows = np.r_[fit.train, fit.rank_validation, validation, queries]
    if (not len(validation) or not len(queries) or len(np.unique(rows)) != len(rows)
            or rows.min() < 0 or rows.max() >= len(p.idx)):
        raise ValueError("Kernel targets and bandwidth validation must be held out")
    if not fit.rank:
        n = len(fit.train)
        raw = raw_map(p, fit.train, np.ones(n, np.float32))
        result = dict(raw=raw, k=n, effective=float(n), width=None, losses={})
        for _ in queries:
            yield result, result
        return
    valid = embed(p, fit, validation)["z"]
    codes = embed(p, fit, queries)["z"]
    sizes = sorted({min(len(fit.train), k) for k in counts})
    if not sizes or min(sizes) <= 0:
        raise ValueError("Supply positive neighborhood sizes")
    for q in codes:
        near = neighbors(valid, q, min(n_val, len(valid)))[0]
        losses, best = {}, None
        for k in sizes:
            rows, w, width = neighbors(fit.z, q, k)
            raw = raw_map(p, fit.train[rows], w)
            loss = prediction_error(p, raw, validation[near])
            losses[k] = float(loss.mean())
            current = dict(raw=raw, k=k, effective=float(w.sum()**2/(w@w)), width=width, losses=losses)
            if pick_width(losses) == k:
                best = current
        yield best, current


def combine(p, left, right):
    """Only this last step sees both map estimates. Keep the raw half maps for FSC verification."""
    h1, h2 = left["raw"], right["raw"]
    b, field = p.output, p.clf.box_a
    mask = ab.sphere_mask(b, p.clf.p.diameter_a*b/(2*field), 3., h1.device)
    f = ab.corrected_masked_fsc(h1, h2, mask)
    a = ab.fsc_maps(h1, h2)
    gain = (2*f/(1+f).clamp_min(1e-6)).clamp(0, 1).nan_to_num().sqrt()
    k = torch.fft.fftfreq(b, device=h1.device)*b
    shell = (k[:, None, None]**2+k[None, :, None]**2+k[None, None, :b//2+1]**2).sqrt().round().long()
    filt = gain[shell.clamp_max(len(gain)-1)] * (shell < b//2)
    vol = torch.fft.irfftn(torch.fft.rfftn((h1+h2)*.5)*filt, s=h1.shape)
    meta = dict(resolution_a=float(ab.resolution_from_fsc(f, field)), fsc=f.nan_to_num().tolist(),
                unmasked=a.nan_to_num().tolist(), halves=[{k:v for k,v in x.items() if k != "raw"}
                                                         for x in (left, right)])
    return vol, mask, meta


def paired_maps(p, fits, parts, queries, counts):
    """Stream one target at a time. Return the selected and fixed-width controls at the same target."""
    streams = [local_estimates(p, fit, part[2], queries, counts) for fit, part in zip(fits, parts, strict=True)]
    for left, right in zip(*streams, strict=True):
        yield (left[0], right[0]), (left[1], right[1])


NEIGHBOURS = (64, 200, 500, 1000, 4000)     # legacy: neighbourhood sizes tried; ranked: the largest, 4,000


def kernel_caps(n_modes, rank_cap):
    """The rank caps of a kernel job's fits: the Modes3D rank, and rank_cap when it is set (0: none)."""
    if rank_cap and rank_cap < n_modes:
        raise ValueError(f"rank_cap {rank_cap}: 0 (none) or at least the Modes3D rank, {n_modes}")
    return sorted({int(n_modes), int(rank_cap or n_modes)})


def kernel_split(half, excluded, seed):
    """kernel_job's rows: in each half set 20 % of the particles that are not targets are held out (at least four;
    split() gives half of them to the rank choice, half to choosing and scoring maps), the rest are fitted."""
    half, excluded = np.asarray(half), np.asarray(excluded, bool)
    rng = np.random.default_rng(seed)
    train, valid = [], []
    for h in (0, 1):
        ids = rng.permutation(np.flatnonzero((half == h) & ~excluded))
        m = max(4, len(ids)//5)
        valid.extend(ids[:m])
        train.extend(ids[m:])
    return train, valid


def kernel_stream(p, half, train, valid, queries, caps, steps, seed, method, log=lambda *_: None,
                  save_candidate=None):
    """The maps of kernel_job on a Panel (the product path, also run by evaluation scripts on other data): the two
    halves' fit families, the union's (ranked; None for legacy) and the stream of per-target maps - ranked: (choices,
    info) from covariance_ranked.reconstructions; legacy: {"legacy": (map, sphere, details, pair)}."""
    parts = split(half, train, valid, queries)
    fits = [fit_family(p, tr, val, caps, steps, seed+h+1, log) for h, (tr, val, _) in enumerate(parts)]
    if method == "legacy":
        selected = [f.selected for f in fits]
        return fits, None, ({"legacy": (*combine(p, *pair), pair)}
                            for pair, _ in paired_maps(p, selected, parts, queries, NEIGHBOURS))
    if method != "ranked":
        raise ValueError(f"Unknown kernel_method {method!r}")
    from .covariance_ranked import reconstructions
    family = fit_family(p, np.asarray(train), np.r_[parts[0][1], parts[1][1]], caps, steps, seed, log)
    return fits, family, reconstructions(p, fits, parts, queries, max(NEIGHBOURS), family,
                                         save_candidate=save_candidate)


def kernel_job(project, job, s, v, vs, vsum, P, lat, row, log):
    """Re-fit in the parent frame without using its shared factors, posterior codes or mean."""
    from .jobs import session_3d, write_model_maps
    start = time.perf_counter()
    uid, _ = P.uid_copy()
    targets = modes.kernel_uid_ints(s.kernel_uids)
    if not targets or len(set(targets)) != len(targets) or len(np.unique(uid)) != P.n:
        raise ValueError("Use unique kernel target UIDs and unexpanded particles")
    caps = kernel_caps(vs.n_modes, s.rank_cap)
    lookup = {int(u): i for i, u in enumerate(uid)}
    if not all(u in lookup for u in targets):
        raise ValueError("Every target UID must occur in the Modes3D table")
    queries = np.array([lookup[u] for u in targets])
    half = np.asarray(lat["half"])[row] if "half" in lat else modes.row_halves(P)
    train, valid = kernel_split(half, np.isin(uid, targets), s.seed)
    ses, clf, _ = session_3d(project, job, P.src, vs.diameter_a, max(s.max_res_a, 2*P.src.apix), s.gpus, log)
    try:
        out = ab.working_box(clf, n_acc=2, n_ft=2, log=log)
        b = min(int(vsum["box"]), out)
        apix = clf.box_a/out
        A, t = P.tensors(clf.box_a/b, b)
        P.subtract(clf, log)
        mask, source = P.mask(v.params.get("mask"), b, clf.box_a/b)
        p = Panel(clf, P.idx(), A, t, b, vs.filter_res_a, mask, out, s.sym, vs.highpass_a, vs.per_particle_scale)

        def save_candidate(i, vol, sphere, pair):
            # Independent halves characterize only the local candidate.
            write_model_maps(job, vol, sphere, pair[0]["raw"], pair[1]["raw"], apix,
                             pre=f"kernel{i+1:02d}_candidate_", origin_a=P.origin_a(out, apix))

        fits, family, stream = kernel_stream(p, half, train, valid, queries, caps, vs.n_iter or 12, s.seed,
                                             s.kernel_method, log, save_candidate)
        if s.kernel_method == "ranked":
            from .covariance_ranked import HELD_OUT_ROWS, POLICY
        records = []
        for i, maps in enumerate(stream):
            if s.kernel_method == "ranked":
                choices, info = maps
                shared = info["choice"] == "shared"
                prefix = "shared_" if shared else f"kernel{i+1:02d}_"
                output = "shared_mean.mrc" if shared else prefix+"map.mrc"
                if not shared or i == 0:
                    project.write_mrc(job.out(output), choices["ranked"].cpu().numpy(), apix,
                                      origin_a=P.origin_a(out, apix))
                records.append(dict(uid=targets[i], method="ranked", policy=POLICY, output=output, prefix=prefix,
                                    decision=info, full_fit=family.report))
                continue
            vol, sphere, details, pair = maps["legacy"]
            prefix = f"kernel{i+1:02d}_"
            write_model_maps(job, vol, sphere, pair[0]["raw"], pair[1]["raw"], apix,
                             pre=prefix, origin_a=P.origin_a(out, apix))
            record = dict(uid=targets[i], prefix=prefix, method="legacy", **details)
            records.append(record)
        return dict(kind="kernel", kernel_method=s.kernel_method, modes3d=v.name, particles=P.n, box=out, apix=apix, mask_source=source,
                    fits=[dict(**f.report, costs=f.costs, training=len(tr), width_validation=len(w))
                          for f, (tr, _, w) in zip(fits, split(half, train, valid, queries))], kernel_maps=records,
                    prediction_band=[p.lo, p.hi], seconds=time.perf_counter()-start,
                    **(dict(held_out_rows=HELD_OUT_ROWS) if s.kernel_method == "ranked" else {}))
    finally:
        ses.unload()
