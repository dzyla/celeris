# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Training and benchmark of the micrograph denoiser (celeris/denoise.py, the shipped general network celeris/denoise.pt)
on real movies' even / odd frame sums.

    # 1. a project per data set: N movies spread evenly over the sorted list, MotionCtf keeping every even / odd sum
    #    (training/denoise/manifest.json: the entries, folders and acquisition values)
    python training/denoise/denoise_bench.py prep ROOT --movies 'EMPIAR-10204/data/Movies/*.tiff' --n 40 --apix 0.885 \
        --dose 62.6 --kv 200 --cs 1.4 --gain gain.mrc --gain-orientation 'rotate 270'
    # 2. the pairs as one file (even, odd, full sum at --apix, float16), the order the project made them
    python training/denoise/denoise_bench.py pairs ROOT --out cache/bgal.npz [--apix 2]
    # 3. a training variant on one or more data sets: train on the first --train micrographs of each, score the last
    #    --test (never trained on) with denoise.heldout_scores; --set NAME=VALUE overrides denoise.Recipe fields
    python training/denoise/denoise_bench.py bench cache/bgal.npz cache/t20s.npz --train 18 --test 6 --set width=48 levels=4
    # 4. a general model from several data sets (the last --test micrographs of each are left out of it); the shipped
    #    network: --set steps=100000 wiener=true levels=4 on the eight caches of manifest.json
    python training/denoise/denoise_bench.py pretrain cache/*.npz --out denoise.pt --set steps=100000 wiener=true levels=4 \
        --entries bgal=EMPIAR-10204 t20s=EMPIAR-10025 ...
    # 5. a pretrained network on a data set's held-out micrographs: as it is, fine-tuned on its training micrographs,
    #    and from scratch
    python training/denoise/denoise_bench.py transfer cache/glp1r.npz --network model.pt --train 18 --test 6
    # 6. pictures: raw / low-passed / denoised crops of a held-out micrograph from networks given as files
    python training/denoise/denoise_bench.py picture cache/bgal.npz --net a.pt --net b.pt --out bgal.png

The held-out score is the one the Denoise job reports (denoise.heldout_scores): the denoised even half against the raw
odd half, error against the unknown truth as a fraction of a raw half's noise, in dB. Every number printed is from
micrographs the network never saw. Reference: the best Gaussian low-pass of the even half scored the same way
(`lowpass_db`), the gain a linear filter reaches without any learning.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def _settings(pairs):
    out = {}
    for kv in pairs or []:
        k, v = kv.split("=", 1)
        try:
            out[k] = json.loads(v)
        except ValueError:
            out[k] = v
    return out


# --------------------------------------------------------------------------------------------- data
def cmd_prep(a):
    """A new project: N movies spread evenly over the sorted list, a MotionCtf job keeping all even / odd sums."""
    from celeris import scheduler
    from celeris.project import Project
    files = sorted(glob.glob(a.movies))
    if not files:
        raise SystemExit(f"no movies match {a.movies}")
    if a.n and len(files) > a.n:
        idx = np.unique(np.round(np.linspace(0, len(files) - 1, a.n)).astype(int))
        files = [files[i] for i in idx]
    p = Project(a.root)
    imp = p.import_movies(files, label="movies")
    p.set_status(imp, "finished", dict(movies=len(files)))
    st = dict(apix=a.apix, dose_total=a.dose, kv=a.kv, cs_mm=a.cs, gain=a.gain or "", flip_y=a.flip_y,
              keep_halves=-1, figures="none", dtype="float16", bin=a.bin)
    st.update(_settings(a.set))
    mc = scheduler.queue_job(p, "MotionCtf", dict(movies=imp.id), st,
                             params=dict(gain_orientation=a.gain_orientation) if a.gain_orientation else None)
    t0 = time.time()
    scheduler.run_job(p, mc)
    print(f"MotionCtf {p.job(mc.id).status} in {time.time() - t0:.0f} s: {len(files)} movies")


def cmd_pairs(a):
    """Even / odd / full sums of a project's MotionCtf job at a.apix (exact Fourier binning), float16, in the order
    the job made them (the movies' ids)."""
    import torch
    from celeris import denoise as dn
    from celeris import pipeline as pl
    from celeris.project import Project
    p = Project(a.root)
    jobs = p.jobs()
    mc = p.job(int(a.job or jobs[jobs["type"] == "MotionCtf"]["id"].max()))
    ev, od, fu, names = [], [], [], []
    for m in pl._ids_of(p, mc):
        mv = p.movie(int(m))
        hp = pl.halves_path(mc, mv)
        if not os.path.exists(hp):
            continue
        d, ah = dn._read_mrc(hp)
        r = p.micrograph(mc, int(m))
        f, af = dn._read_mrc(p.abs(r["path"]))
        e = dn.fourier_bin(torch.from_numpy(np.array(d[0], np.float32)), ah, a.apix)[0]
        o = dn.fourier_bin(torch.from_numpy(np.array(d[1], np.float32)), ah, a.apix)[0]
        x = dn.fourier_bin(torch.from_numpy(np.array(f, np.float32)), float(r["apix"]), a.apix)[0]
        n = min(e.shape[0], x.shape[0]), min(e.shape[1], x.shape[1])
        ev.append(e[:n[0], :n[1]].numpy().astype(np.float16))
        od.append(o[:n[0], :n[1]].numpy().astype(np.float16))
        fu.append(x[:n[0], :n[1]].numpy().astype(np.float16))
        names.append(mv["stem"])
    shp = min(x.shape[0] for x in ev), min(x.shape[1] for x in ev)
    cut = lambda L: np.stack([x[:shp[0], :shp[1]] for x in L])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, even=cut(ev), odd=cut(od), full=cut(fu), names=np.array(names), apix=np.float32(a.apix))
    print(f"{a.out}: {len(names)} micrographs {shp} at {a.apix} A")


def load(path: str):
    d = np.load(path)
    return dict(even=d["even"], odd=d["odd"], full=d["full"], names=list(d["names"]), apix=float(d["apix"]),
                name=os.path.splitext(os.path.basename(path))[0])


BALANCE = os.environ.get("DENOISE_BALANCE", "1") == "1"     # the halves made alike first, as the job does
                                                              # (denoise.balance_halves; 0: as dose weighting left them)


def _norm_pairs(ds, idx, apix_w):
    """(even, odd) of the micrographs idx, binned to apix_w, in half-noise units (denoise.normalise_pair); micrographs
    whose sums are not finite are left out."""
    import torch
    from celeris import denoise as dn
    out = []
    for i in idx:
        e = torch.from_numpy(ds["even"][i].astype(np.float32))
        o = torch.from_numpy(ds["odd"][i].astype(np.float32))
        if apix_w > ds["apix"] * 1.001:
            e, o = dn.fourier_bin(e, ds["apix"], apix_w)[0], dn.fourier_bin(o, ds["apix"], apix_w)[0]
        if not (bool(torch.isfinite(e).all()) and bool(torch.isfinite(o).all())):
            print(f"{ds['name']}: {ds['names'][i]} left out (not finite)", flush=True)
            continue
        en, on, _ = dn.normalise_pair(e, o, balance=BALANCE)
        out.append((en, on))
    return out


def _split(ds, n_train, n_test):
    n = len(ds["names"])
    test = list(range(n - n_test, n))
    train = list(range(min(n_train, n - n_test)))
    return train, test


# --------------------------------------------------------------------------------------------- scores
def lowpass_db(pairs, apix):
    """The best Gaussian low-pass of the even half scored like the network (same identity): the gain of a linear
    filter without learning (the best of 9 cutoffs per data set)."""
    import torch
    best = -math.inf
    for res in (10, 15, 20, 30, 40, 60, 80, 120, 160):
        r = []
        for e, o in pairs:
            ky = torch.fft.fftfreq(e.shape[0], apix)[:, None]
            kx = torch.fft.rfftfreq(e.shape[1], apix)[None, :]
            g = torch.exp(-0.5 * (ky ** 2 + kx ** 2) * (res / 2.0) ** 2)
            lp = lambda x: torch.fft.irfft2(torch.fft.rfft2(x.float()) * g, x.shape)
            n2 = 0.5 * float(((e - o) ** 2).mean())        # both directions, as denoise.heldout_scores
            r.append(0.5 * (float(((lp(e) - o) ** 2).mean()) + float(((lp(o) - e) ** 2).mean())) / n2 - 1)
        best = max(best, -10 * math.log10(max(np.mean(r), 1e-6)))
    return round(best, 2)


def wiener_db(pairs, n_shell=100):
    """The best isotropic linear filter per micrograph (an oracle: its shell weights S / (S + N) measured on the
    same pair - S the halves' cross power, N half their difference's power), as a gain in dB: the bound of any
    filter that treats every direction and place alike."""
    import torch
    from celeris import denoise as dn
    num = den = 0.0
    for e, o in pairs:
        E, O = torch.fft.rfft2(e.float()), torch.fft.rfft2(o.float())
        k = dn._kgrid(e.shape, e.device)
        sh = (k * n_shell).long().clamp_max(n_shell).flatten()
        w = torch.full_like(k, 2.0)
        w[..., 0] = 1.0
        w = w.flatten().double()
        S = torch.zeros(n_shell + 1, dtype=torch.float64).index_add_(0, sh, (E * O.conj()).real.flatten().double() * w)
        N = torch.zeros_like(S).index_add_(0, sh, (0.5 * (E - O).abs() ** 2).flatten().double() * w)
        S = S.clamp_min(0)
        num += float((N * S / (S + N).clamp_min(1e-30)).sum())
        den += float(N.sum())
    return round(-10 * math.log10(num / den), 2)


def noise_profile(pairs, n_shell=20):
    """Half the power of the halves' difference per shell (x Nyquist), in half-noise units (1 = the noise band's
    level): how far the noise is from white."""
    import torch
    from celeris import denoise as dn
    acc = np.zeros(n_shell)
    cnt = np.zeros(n_shell)
    for e, o in pairs:
        D = torch.fft.rfft2((e - o).float(), norm="ortho")
        k = dn._kgrid(e.shape, e.device)
        sh = (k * n_shell).long().clamp_max(n_shell - 1).flatten().numpy()
        acc += np.bincount(sh, weights=(0.5 * D.abs() ** 2).flatten().double().numpy(), minlength=n_shell)
        cnt += np.bincount(sh, minlength=n_shell)
    return [round(float(x), 3) for x in acc / np.maximum(cnt, 1)]


def wiener_self_db(pairs, smooth_px=2.0):
    """A linear filter each half makes from its own power spectrum alone (no other half: what a full micrograph
    allows): signal = the 2D power spectrum smoothed by a Gaussian of smooth_px Fourier pixels less white noise of
    the half's level (1 in half-noise units), weights S / (S + N); scored like the network (both directions)."""
    import torch
    from celeris import denoise as dn
    r = []
    for e, o in pairs:
        d = [dn.wiener_filter(x, smooth_px) for x in (e, o)]
        n2 = 0.5 * float(((e - o) ** 2).mean())
        r.append(0.5 * (float(((d[0] - o) ** 2).mean()) + float(((d[1] - e) ** 2).mean())) / n2 - 1)
    return round(-10 * math.log10(max(float(np.mean(r)), 1e-6)), 2)


def score(net, pairs, dev, apix, tta=False):
    from celeris import denoise as dn
    h = dn.heldout_scores(net, pairs, dev, apix, tta=tta) if tta else dn.heldout_scores(net, pairs, dev, apix)
    return dict(gain_db=h.get("gain_db"), items=[i["gain_db"] for i in h.get("items", [])],
                frc_mid=h.get("frc_mid"), frc_low=h.get("frc_low"))


def fourier_resize(x, shape):
    """x (2D) on another grid of the same field of view by exact Fourier cropping / zero padding (norm "forward":
    pixel values keep their scale)."""
    import torch
    ft = torch.fft.rfft2(x.float(), norm="forward")
    n0, n1 = x.shape
    m0, m1 = shape
    out = torch.zeros(m0, m1 // 2 + 1, dtype=ft.dtype)
    if (n0, n1) == (m0, m1):
        return x.float().clone()
    k0 = (min(n0, m0) - 1) // 2                     # rows +-1 .. k0 in pairs: the smaller grid's Nyquist row (and
    k1 = (min(n1, m1) - 1) // 2 + 1                 # column), which has no mate on the larger one, left out
    if n1 == m1:
        k1 = n1 // 2 + 1                            # (an axis of the same size: copied whole)
    out[:k0 + 1, :k1] = ft[:k0 + 1, :k1]
    if k0:
        out[m0 - k0:, :k1] = ft[n0 - k0:, :k1]
    if n0 == m0 and n0 % 2 == 0:
        out[n0 // 2, :k1] = ft[n0 // 2, :k1]
    return torch.fft.irfft2(out, s=shape, norm="forward")


def score_across(net, ds, idx, dev, apix_w, apix_s, tta=False):
    """The held-out score of a network working at apix_w measured on the grid of apix_s (so that different working
    pixels compare): each half denoised at apix_w, put back in the data's units and resampled to apix_s, then against
    the other half at apix_s - the same identity as denoise.heldout_scores (detail a coarser network cannot hold counts
    as error)."""
    import torch
    from celeris import denoise as dn
    ratios = []
    for i in idx:
        e2 = torch.from_numpy(ds["even"][i].astype(np.float32))
        o2 = torch.from_numpy(ds["odd"][i].astype(np.float32))
        es, os_ = (dn.fourier_bin(h, ds["apix"], apix_s)[0] if apix_s > ds["apix"] * 1.001 else h for h in (e2, o2))
        ew, ow = (dn.fourier_bin(h, ds["apix"], apix_w)[0] if apix_w > ds["apix"] * 1.001 else h for h in (e2, o2))
        en, on, st = dn.normalise_pair(ew, ow)
        sg = st["sigma_half"]
        r = []
        for src_n, src_raw, tgt in ((en, ew, os_), (on, ow, es)):
            d = dn.apply_net(net, src_n, dev, tta=tta) * sg + float(src_raw.mean())
            d = fourier_resize(d, tuple(es.shape))
            n2 = 0.5 * float((((es - es.mean()) - (os_ - os_.mean())) ** 2).mean())
            err = float((((d - d.mean()) - (tgt - tgt.mean())) ** 2).mean()) - n2
            r.append(err / n2)
        ratios.append(np.mean(r))
    return round(-10 * math.log10(max(float(np.mean(ratios)), 1e-6)), 2)


# --------------------------------------------------------------------------------------------- training variants
def _device(a):
    import torch
    return torch.device(a.device)


def cmd_bench(a):
    """One recipe (denoise.Recipe + --set) trained per data set on its first --train micrographs, scored on its last
    --test."""
    import torch
    from celeris import denoise as dn
    dev = _device(a)
    rows = []
    for path in a.data:
        ds = load(path)
        rec = dn.Recipe(**_settings(a.set))
        apix_w = max(ds["apix"], rec.apix_a or dn.DEFAULT_APIX_2D)
        tr, te = _split(ds, a.train, a.test)
        trn, tst = _norm_pairs(ds, tr, apix_w), _norm_pairs(ds, te, apix_w)
        t0 = time.time()
        net, hist = dn.train_recipe(rec, trn, dev, seed=a.seed, log=(print if a.verbose else lambda *x: None))
        t_train = time.time() - t0
        s = score(net, tst, dev, apix_w)
        st = score(net, tst, dev, apix_w, tta=True) if a.tta else {}
        t1 = time.time()
        full = torch.from_numpy(ds["full"][te[0]].astype(np.float32))
        if apix_w > ds["apix"] * 1.001:
            full = dn.fourier_bin(full, ds["apix"], apix_w)[0]
        xn, _ = dn.normalise_full(full)
        dn.apply_net(net, xn, dev, tta=rec.tta, noise=0.5)
        torch.cuda.synchronize() if dev.type == "cuda" else None
        t_item = time.time() - t1
        row = dict(data=ds["name"], gpu=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu", apix=apix_w, train=len(tr), test=len(te), gain_db=s["gain_db"],
                   tta_db=st.get("gain_db"), items=s["items"], frc_mid=s["frc_mid"], steps=hist.get("steps"),
                   best_step=hist.get("best_step"), train_s=round(t_train, 1), s_per_mic=round(t_item, 2),
                   lowpass_db=lowpass_db(tst, apix_w) if a.lowpass else None, set=a.set or [])
        if a.score_apix:
            row["score_apix"] = a.score_apix
            row["gain_at_db"] = score_across(net, ds, te, dev, apix_w, max(a.score_apix, ds["apix"]))
        rows.append(row)
        print(json.dumps(row), flush=True)
        if a.save:
            dn.save_network(a.save.replace("{data}", ds["name"]), net, dict(dim=2, apix=apix_w, recipe=a.set or []))
    if a.log:
        with open(a.log, "a") as fh:
            for r in rows:
                fh.write(json.dumps(dict(r, tag=a.tag)) + "\n")


def cmd_pretrain(a):
    """A general network from several data sets (the last --test micrographs of each left out), every data set
    sampled equally; saved small (float16 weights)."""
    from celeris import denoise as dn
    dev = _device(a)
    rec = dn.Recipe(**_settings(a.set))
    trn, names = [], []
    for path in a.data:
        ds = load(path)
        apix_w = max(ds["apix"], rec.apix_a or dn.DEFAULT_APIX_2D)
        tr, te = _split(ds, 10 ** 6, a.test)
        p = _norm_pairs(ds, tr, apix_w)
        trn.append(p)
        names.append(ds["name"])
        print(f"{ds['name']}: {len(p)} training micrographs at {apix_w} A", flush=True)
    t0 = time.time()
    # the checkpoint chosen on held-out strips of the training micrographs (train_recipe: held_out_strips), never on
    # the last --test micrographs of a data set, which bench / transfer score
    net, hist = dn.train_recipe(rec, trn, dev, seed=a.seed, log=print, groups=True)
    info = dict(dim=2, apix=float(rec.apix_a or dn.DEFAULT_APIX_2D), units="half-noise", version=dn.NET_VERSION,
                general=True, trained_on=names, steps=hist.get("steps"), seconds=round(time.time() - t0, 1),
                recipe=a.set or [])
    if a.entries:                                         # data set name -> its public accession, as shipped
        info["trained_on_entries"] = dict(kv.split("=", 1) for kv in a.entries)
    info.update(halves="balanced (balance_halves)" if BALANCE else "as dose weighting left them",
                checkpoint="held-out strips of the training micrographs")
    dn.save_network(a.out, net, info, half=True)
    val = [v for v in hist.get("val", []) if v is not None]
    if val:
        print(f"held-out strip loss: first {val[0]:.5f}, best {min(val):.5f} (step {hist.get('best_step')})")
    print(f"{a.out}: {os.path.getsize(a.out) / 1e6:.2f} MB, {hist.get('steps')} steps in {time.time() - t0:.0f} s")


def cmd_ref(a):
    """No training: on each data set's test micrographs the best Gaussian low-pass and the per-micrograph (oracle)
    Wiener filter, both scored as the network, the Wiener estimate a half makes of itself (denoise.wiener_filter) at
    several smoothings, and the noise's radial profile."""
    from celeris import denoise as dn
    for path in a.data:
        ds = load(path)
        _, te = _split(ds, 0, a.test)
        out = dict(data=ds["name"])
        pr = _norm_pairs(ds, te, 3.0)
        out["lowpass_db"] = lowpass_db(pr, 3.0)
        out["wiener_oracle_db"] = wiener_db(pr)
        for sm in (1.0, 2.0, 4.0):
            out[f"wiener_self_{sm:g}px_db"] = wiener_self_db(pr, sm)
        out["noise_profile"] = noise_profile(pr)
        print(json.dumps(out), flush=True)


def cmd_transfer(a):
    """A data set's held-out micrographs: the pretrained network as it is, fine-tuned on the data set's training
    micrographs (the recipe of --set; the job fine-tunes at denoise.FINETUNE_LR / FINETUNE_WARM for FINETUNE_TIME_S),
    and a network from scratch (--scratch-set) on the same training micrographs."""
    from celeris import denoise as dn
    dev = _device(a)
    rows = []
    for path in a.data:
        ds = load(path)
        g, info = dn.load_network(a.network, dev)
        apix_w = float(info.get("apix") or dn.DEFAULT_APIX_2D)
        tr, te = _split(ds, a.train, a.test)
        trn, tst = _norm_pairs(ds, tr, apix_w), _norm_pairs(ds, te, apix_w)
        rec = dn.Recipe(**_settings(a.set))
        out = dict(data=ds["name"], apix=apix_w, train=len(tr), test=len(te), network=os.path.basename(a.network))
        out["pretrained_db"] = score(g, tst, dev, apix_w)["gain_db"]
        if a.only_pretrained:
            rows.append(out)
            print(json.dumps(out), flush=True)
            continue
        t0 = time.time()
        ft, hist = dn.train_recipe(rec, trn, dev, seed=a.seed, start=g, log=lambda *x: None)
        out["finetuned_db"], out["finetune_s"] = score(ft, tst, dev, apix_w)["gain_db"], round(time.time() - t0, 1)
        out["finetune_steps"] = hist.get("steps")
        if a.save:
            dn.save_network(a.save.replace("{data}", ds["name"]), ft, dict(info, fine_tuned_on=ds["name"]))
        if not a.no_scratch:
            t0 = time.time()
            sc, hist = dn.train_recipe(dn.Recipe(**_settings(a.scratch_set)), trn, dev, seed=a.seed, log=lambda *x: None)
            out["scratch_db"], out["scratch_s"] = score(sc, tst, dev, apix_w)["gain_db"], round(time.time() - t0, 1)
        rows.append(out)
        print(json.dumps(out), flush=True)
    if a.log:
        with open(a.log, "a") as fh:
            for r in rows:
                fh.write(json.dumps(dict(r, tag=a.tag)) + "\n")


# --------------------------------------------------------------------------------------------- picking
def cmd_pick(a):
    """Downstream sanity: the automatic blob picker (picking.blob_auto_candidates) and DeepPick's general network
    on each micrograph of a picking-benchmark set (training/picknet/pb.py, env PICKBENCH) as it is and denoised by a
    network, both at 4 A, scored against the set's curated particles (AP, recall at 1x the truth's count, the picks
    the picker keeps)."""
    import torch
    from celeris import denoise as dn
    from celeris import picking as pk
    from celeris import picknet as pn
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "picknet"))
    import pb
    dev = _device(a)
    net, info = dn.load_network(a.network, dev)
    apix_w = float(info.get("apix") or dn.DEFAULT_APIX_2D)
    gen = pn.load(device=dev)
    for name in a.sets:
        st = pb.BenchSet(name)
        op = st.optics()
        rows = {k: {} for k in ("blob_raw", "blob_den", "deep_raw", "deep_den")}
        t_den = []
        for stem in st.stems():
            full, apix, ctf, r = st.full(stem)
            t0 = time.time()
            x = dn.fourier_bin(full, apix, apix_w)[0] if apix_w > apix * 1.001 else full
            xn, _ = dn.normalise_full(x)
            den = dn.apply_net(net, xn, dev, tta=a.tta, noise=0.5)
            t_den.append(time.time() - t0)
            raw4, a4, _, _ = st.load(stem, dev)
            den4, ad4 = dn.fourier_bin(den, apix_w, a4)[0] if a4 > apix_w * 1.001 else den, a4
            den4 = den4.to(dev)
            ok = lambda xy: ((xy[:, 0] / r.apix >= r.x0) & (xy[:, 0] / r.apix < r.x1) & (xy[:, 1] / r.apix >= r.y0)
                             & (xy[:, 1] / r.apix < r.y1))
            for tag, img, ap in (("raw", raw4, a4), ("den", den4, ad4)):
                c = pk.blob_auto_candidates(img, ap, st.diameter, ctf, op, st.meta["dark"],
                                            artefacts=tag == "raw")  # (off on denoised, as pick_on)
                rows["blob_" + tag][stem] = dict(xy_a=c.xy_a, score=c.score, keep=ok(c.xy_a) & (c.score >= c.default_threshold))
                im, wa = pn.prepare(img, ap, st.diameter, ctf, op, st.meta["dark"])
                prob = pn.score_map_multi(gen, img, ap, st.diameter, ctf, op, st.meta["dark"], im)
                cd = pn.candidates(prob, im, wa, st.diameter)
                xy, sc = np.asarray(cd.xy_a), np.asarray(cd.score)
                rows["deep_" + tag][stem] = dict(xy_a=xy, score=sc, keep=ok(xy) & (sc >= pn.GENERAL_THRESHOLD))
        out = dict(set=name, network=os.path.basename(a.network), s_per_mic=round(float(np.median(t_den)), 3))
        for k, rr in rows.items():
            q = pb.score_arm(rr, st.truth, st.stems(), st.diameter)
            out[k] = {m: q.get(m) for m in ("ap", "r1", "kept_recall", "kept_precision", "kept_per_truth")}
        print(json.dumps(out), flush=True)
        if a.log:
            with open(a.log, "a") as fh:
                fh.write(json.dumps(out) + "\n")


# --------------------------------------------------------------------------------------------- pictures
def cmd_picture(a):
    """A held-out micrograph's full sum: raw, low-passed to 20 A, and denoised by each network given; whole and a
    crop."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from celeris import denoise as dn
    dev = _device(a)
    nets = [dn.load_network(n, dev) for n in a.net]
    apix_w = float(nets[0][1].get("apix") or dn.DEFAULT_APIX_2D) if nets else dn.DEFAULT_APIX_2D
    if a.data.endswith(".mrc"):                      # a micrograph file (no halves needed: a picture only)
        d, apix_f = dn._read_mrc(a.data)
        apix_f = a.apix or apix_f
        ds = dict(name=a.name or os.path.basename(a.data), names=[os.path.basename(a.data)], apix=apix_f)
        i = 0
        full = torch.from_numpy(np.array(d, np.float32))
        src_apix = apix_f
    else:
        ds = load(a.data)
        i = len(ds["names"]) - 1 - a.item
        full = torch.from_numpy(ds["full"][i].astype(np.float32))
        src_apix = ds["apix"]
    if apix_w > src_apix * 1.001:
        full = dn.fourier_bin(full, src_apix, apix_w)[0]
    xn, _ = dn.normalise_full(full)
    x = xn.numpy()

    def lowpass(img, res):
        f = np.fft.rfft2(img)
        ky = np.fft.fftfreq(img.shape[0], apix_w)[:, None]
        kx = np.fft.rfftfreq(img.shape[1], apix_w)[None, :]
        return np.fft.irfft2(f * np.exp(-np.log(2) * (ky ** 2 + kx ** 2) * res ** 2), img.shape)   # 1/2 at 1 / res
    ims = [(x, "raw full sum"), (lowpass(x, 20.0), "raw, Gaussian low-pass (1/2 at 20 A)")]
    for (net, info), path, lab in zip(nets, a.net, a.label or [os.path.basename(n) for n in a.net]):
        ims.append((dn.apply_net(net, xn, dev, tta=a.tta, noise=0.5).numpy(), lab))
    c = min(a.crop, *x.shape)
    y0, x0 = (x.shape[0] - c) // 2, (x.shape[1] - c) // 2
    if a.at:                                         # the crop's centre as fractions of the image (y, x)
        fy, fx = (float(v) for v in a.at.split(","))
        y0 = int(min(max(0, fy * x.shape[0] - c / 2), x.shape[0] - c))
        x0 = int(min(max(0, fx * x.shape[1] - c / 2), x.shape[1] - c))
    n = len(ims)
    fig, ax = plt.subplots(2, n, figsize=(5 * n, 10.4))
    for k, (img, lab) in enumerate(ims):
        for r, sl in enumerate((np.s_[:, :], np.s_[y0:y0 + c, x0:x0 + c])):
            v = img[sl]
            lo, hi = np.percentile(v, [0.5, 99.5])
            ax[r, k].imshow(np.clip((v - lo) / max(hi - lo, 1e-9), 0, 1), cmap="gray", interpolation="lanczos")
            ax[r, k].axis("off")
            ax[r, k].set_title(lab if r == 0 else f"{c} px crop", fontsize=10)
    fig.suptitle(f"{ds['name']} · {ds['names'][i]}" + ("" if a.data.endswith(".mrc") else " (held out)")
                 + f" · {apix_w:g} A/px", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(a.out, dpi=a.dpi)
    print(a.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("prep")
    m.add_argument("root")
    m.add_argument("--movies", required=True)
    m.add_argument("--n", type=int, default=40)
    m.add_argument("--apix", type=float, required=True)
    m.add_argument("--dose", type=float, required=True)
    m.add_argument("--kv", type=float, default=300.0)
    m.add_argument("--cs", type=float, default=2.7)
    m.add_argument("--bin", type=float, default=1.0)
    m.add_argument("--gain", default="")
    m.add_argument("--gain-orientation", default="")
    m.add_argument("--flip-y", action="store_true")
    m.add_argument("--set", nargs="*")
    q = sub.add_parser("pairs")
    q.add_argument("root")
    q.add_argument("--out", required=True)
    q.add_argument("--apix", type=float, default=2.0)
    q.add_argument("--job", type=int, default=0)
    r = sub.add_parser("ref")
    r.add_argument("data", nargs="+")
    r.add_argument("--test", type=int, default=6)
    for name in ("bench", "pretrain", "transfer"):
        b = sub.add_parser(name)
        b.add_argument("data", nargs="+")
        b.add_argument("--test", type=int, default=6)
        b.add_argument("--set", nargs="*")
        b.add_argument("--seed", type=int, default=0)
        b.add_argument("--device", default="cuda")
        b.add_argument("--log", default="")
        b.add_argument("--tag", default="")
        if name != "pretrain":
            b.add_argument("--train", type=int, default=18)
        if name == "bench":
            b.add_argument("--tta", action="store_true")
            b.add_argument("--lowpass", action="store_true")
            b.add_argument("--save", default="")
            b.add_argument("--verbose", action="store_true")
            b.add_argument("--score-apix", type=float, default=0.0)
        if name == "pretrain":
            b.add_argument("--out", required=True)
            b.add_argument("--entries", nargs="*", default=[], help="NAME=ACCESSION per data set, stored in the file")
        if name == "transfer":
            b.add_argument("--network", required=True)
            b.add_argument("--no-scratch", action="store_true")
            b.add_argument("--only-pretrained", action="store_true")
            b.add_argument("--save", default="")
            b.add_argument("--scratch-set", nargs="*", default=["steps=6000"])
    pk_ = sub.add_parser("pick")
    pk_.add_argument("sets", nargs="+")
    pk_.add_argument("--network", required=True)
    pk_.add_argument("--tta", action="store_true")
    pk_.add_argument("--device", default="cuda")
    pk_.add_argument("--log", default="")
    pi = sub.add_parser("picture")
    pi.add_argument("data")
    pi.add_argument("--net", action="append", default=[])
    pi.add_argument("--label", action="append")
    pi.add_argument("--out", required=True)
    pi.add_argument("--item", type=int, default=0)
    pi.add_argument("--crop", type=int, default=400)
    pi.add_argument("--tta", action="store_true")
    pi.add_argument("--dpi", type=int, default=80)
    pi.add_argument("--apix", type=float, default=0.0)
    pi.add_argument("--name", default="")
    pi.add_argument("--at", default="")
    pi.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dict(prep=cmd_prep, pairs=cmd_pairs, ref=cmd_ref, pick=cmd_pick, bench=cmd_bench, pretrain=cmd_pretrain, transfer=cmd_transfer,
         picture=cmd_picture)[a.cmd](a)


if __name__ == "__main__":
    main()
