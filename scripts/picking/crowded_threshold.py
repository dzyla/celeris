# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The automatic blob threshold on crowded micrographs (records/benchmarks/picking-crowded-threshold.md): why the
count rule keeps too few picks there, and label-free threshold rules judged offline on the stored candidates.

$PICKBENCH as scripts/picking/h2h.py: a set's project with its blob Pick job (`h2h.py setup SET`, `h2h.py pick SET blob`).

    crowded_threshold.py dump SET           the blob job's candidates on the odd micrographs, made again with the job's
                                            settings, voted shape and per-micrograph seed, with the copies' peak
                                            scores and the job's filters -> diag/SET_blob.npz
    crowded_threshold.py table SET...       background peaks per copy peak (scores 1.75 - 2.5) and the excess E over the
                                            deposited count, by deposited-particle density; the occupancy estimate
    crowded_threshold.py sweep SET...       kept recall / precision of every rule in RULES
    crowded_threshold.py arms SET --rules own,occ_gate
                                            arms/SET/h2h_<rule>.npz (the stored candidates, the rule's keep) for
                                            `h2h.py chain SET <rule> own`
    crowded_threshold.py feat SET...        per odd micrograph the shipped junk network's junk share and the general
                                            learned picker's picks (1 and 4 scales), with their GPU times
                                            -> diag/SET_feat.npz (COUNT_RULES, DOOR_RULES read it)
    crowded_threshold.py counts SET...      the learned picker's count / the deposited count and the junk share by
                                            deposited-particle density
    crowded_threshold.py after SET... --rules own,door5_4 [--seeds 0,1,2]
                                            recall after 2D at precision .6 / .7 / .8 and the oracle's recall of the
                                            arms' h2h chains (results/SET/chain_<arm>_own[_s<seed>].json)
    --out JSON (table, sweep, counts, after): the numbers by case ID (private/cases.json; scripts/public_record).

Kept picks = candidates at or above the micrograph's threshold that pass the job's other filters (noise floor, region
limit, local std / mean); matched to the deposited particles one to one within 0.25 diameter, best score first.
The dump replays the job's final voted shape on every micrograph (the first SHAPE_VOTES micrographs were picked while
the vote was open) and leaves out the micrograph-edge `inside` limit; candidates the job's table does not hold get no
region value and pass the region limit. Check the first row of `sweep` against the job's own picks.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import pb  # noqa: E402

FDR, KEEP, Z, MIN_SCORE = 0.75, 4.0, 3.0, 1.75      # picking.BLOB_FDR, BLOB_KEEP, BLOB_EXCESS_Z, BLOB_MIN_SCORE (defaults)
OCC_Q = (0.3, 0.7)                                  # occupancy: copies' score quantiles of the low-score band
BAND = (1.75, 2.5)                                  # scores where background peaks are counted (table)


# ------------------------------------------------------------------------------------------------ the stored candidates
def dump(st):
    """The blob Pick job's candidates, made again as the job made them (pick_candidates with its settings and seed)."""
    import h2h
    from scipy.spatial import cKDTree
    from celeris import pipeline as pl
    from celeris.pipeline_jobs import noise_seed, pick_candidates, pick_settings_of
    from celeris.pipeline_movie import _load_mic
    s = pb.BenchSet(st)
    p = h2h.project(s)
    odd = h2h.mc_of(p, "odd")
    smap = h2h.stem_map(p, odd, s)
    job = h2h.by_label(p, "blob", "Pick")
    ps = pick_settings_of(job.params)
    z = p.table(job, "picks").read()
    opt = pl.optics_of(p, odd)
    out = {}
    for mid in p.micrographs(odd).movie_id:
        mid = int(mid)
        stem = smap.get(mid) or p.movie(mid)["stem"]
        img, apix, ctf = _load_mic(p, odd, mid)
        c = pick_candidates(p, ps, img, apix, ctf, opt, seed=noise_seed(p.movie(mid)["stem"]))
        k = z["movie"] == mid
        jx = np.stack([z["x_a"][k], z["y_a"][k]], 1)
        if len(jx):                                  # the job's region column by position (same candidates)
            d, j = cKDTree(jx).query(c.xy_a, k=1)
            region = np.where(d < 1.0, (z["region"][k] if "region" in z else np.ones(k.sum()))[j], np.nan)
        else:
            region = np.full(len(c.score), np.nan)
        out[stem] = dict(xy=c.xy_a, score=c.score, raw=c.raw, null_score=c.null_score, null_raw=c.null_raw,
                         noise_ok=(c.noise_ok if c.noise_ok is not None else np.ones(len(c.score), bool)),
                         local_std=c.local_std, local_mean=c.local_mean, th=np.float64(c.default_threshold),
                         copies=np.int64(c.null_copies), region=region)
        print(stem[:12], len(c.score), "threshold", round(float(c.default_threshold), 3), flush=True)
    flat = {f"{i}|{kk}": np.asarray(v) for i, d in enumerate(out.values()) for kk, v in d.items()}
    flat["stems"] = np.array(list(out))
    os.makedirs(os.path.join(pb.ROOT, "diag"), exist_ok=True)
    np.savez_compressed(os.path.join(pb.ROOT, "diag", f"{st}_blob.npz"), **flat)


def feat(st):
    """Per odd micrograph, what the shipped networks say: the junk network's junk share of the real area, and DeepPick's
    general model (one scale and the job's four) with its job filters (threshold, local std / mean, inside, region
    column with junk) -> its picks' positions and scores; the seconds each took (GPU) -> diag/SET_feat.npz."""
    import time
    import h2h
    import torch
    from celeris import gpu
    from celeris import picking as pk
    from celeris import picknet as pn
    from celeris import pipeline as pl
    from celeris import regions as rg
    from celeris.junknet import junk_prob
    from celeris.junkpicks import JUNK, region_column
    from celeris.pipeline_movie import _load_mic, inside_bounds
    s = pb.BenchSet(st)
    D, dark = s.diameter, bool(s.meta.get("dark", True))
    p = h2h.project(s)
    odd = h2h.mc_of(p, "odd")
    smap = h2h.stem_map(p, odd, s)
    opt = pl.optics_of(p, odd)
    dev = torch.device(gpu.default())
    net = pn.load(device=dev)
    out = {}

    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
    for mid in p.micrographs(odd).movie_id:
        mid = int(mid)
        stem = smap.get(mid) or p.movie(mid)["stem"]
        mic, apix, ctf = _load_mic(p, odd, mid)
        mic = torch.as_tensor(mic).to(dev).float()
        r = s.mics[s.mics.stem == stem].iloc[0]
        sync(); t0 = time.perf_counter()
        jm = junk_prob(mic, apix, dark)
        sync(); t_junk = time.perf_counter() - t0
        jp = jm.prob.cpu().numpy()
        hy, wy = jp.shape
        y0, y1 = int(r.y0 * float(r.apix) / jm.apix_y), int(np.ceil(r.y1 * float(r.apix) / jm.apix_y))
        x0, x1 = int(r.x0 * float(r.apix) / jm.apix_x), int(np.ceil(r.x1 * float(r.apix) / jm.apix_x))
        real = jp[max(0, y0):min(hy, y1), max(0, x0):min(wy, x1)]
        junk_share = float((real > JUNK).mean()) if real.size else 0.0
        rm = rg.region_map(mic, apix, dark=dark)
        dp = {}
        for tag, multi in (("dp1", False), ("dp4", True)):
            sync(); t0 = time.perf_counter()
            img, wa = pn.prepare(mic, apix, D, ctf, opt, dark)
            prob = pn.score_map_multi(net, mic, apix, D, ctf, opt, dark, img) if multi else pn.score_map(net, img)
            c = pn.candidates(prob, img, wa, D, 0.5)
            sync(); dt = time.perf_counter() - t0
            inside = np.asarray(inside_bounds(pk.valid_bounds(mic), apix, c.xy_a), bool)
            keep = np.zeros(len(c.score), bool)
            keep[pk.select(c, pn.GENERAL_THRESHOLD, 2.0, 3.0)] = True
            keep &= inside
            reg = region_column(rm, mic, apix, c.xy_a, c.score, keep, D, dark, jm=jm) if len(c.score) else np.zeros(0)
            dp[tag] = dict(xy=np.asarray(c.xy_a, np.float64).reshape(-1, 2), score=np.asarray(c.score, np.float32),
                           ok=(inside & (np.asarray(c.local_std) <= 2.0) & (np.abs(np.asarray(c.local_mean)) <= 3.0)
                               & (reg >= rg.MIN_ICE)), seconds=np.float64(dt))
        out[stem] = dict(junk_share=np.float64(junk_share), t_junk=np.float64(t_junk),
                         **{f"{t}_{k}": v for t, d in dp.items() for k, v in d.items()})
        print(stem[:12], "junk", round(junk_share, 3), "dp1", int((dp["dp1"]["ok"] & (dp["dp1"]["score"] >= 0.3)).sum()),
              "dp4", int((dp["dp4"]["ok"] & (dp["dp4"]["score"] >= 0.3)).sum()),
              "s", round(t_junk, 4), round(float(dp["dp1"]["seconds"]), 4), round(float(dp["dp4"]["seconds"]), 4), flush=True)
    flat = {f"{i}|{kk}": np.asarray(v) for i, d in enumerate(out.values()) for kk, v in d.items()}
    flat["stems"] = np.array(list(out))
    np.savez_compressed(os.path.join(pb.ROOT, "diag", f"{st}_feat.npz"), **flat)


def load(st):
    """A set's stored candidates: per odd micrograph its arrays, the deposited particles, which candidate matches one
    (hit), which pass the job's other filters (elig), the micrograph's real area in diameters^2."""
    s = pb.BenchSet(st)
    D = s.diameter
    z = np.load(os.path.join(pb.ROOT, "diag", f"{st}_blob.npz"), allow_pickle=False)
    out = []
    for i, stem in enumerate(str(x) for x in z["stems"]):
        m = {k.split("|", 1)[1]: z[k] for k in z.files if k.startswith(f"{i}|")}
        r = s.mics[s.mics.stem == stem].iloc[0]
        m["area"] = float((r.x1 - r.x0) * (r.y1 - r.y0)) * float(r.apix) ** 2 / D ** 2   # the real area (mics.csv)
        m["stem"], m["truth"] = stem, s.truth.get(stem, np.zeros((0, 2)))
        o = np.argsort(-m["score"], kind="stable")
        m["hit"] = np.zeros(len(o), bool)
        m["hit"][o] = pb.match_ranked(m["xy"][o], m["truth"], 0.25 * D)
        reg = np.nan_to_num(m["region"], nan=1.0)
        m["elig"] = (m["noise_ok"].astype(bool) & (reg >= 0.05) & (m["local_std"] <= 2.0) & (np.abs(m["local_mean"]) <= 3.0))
        out.append(m)
    fp = os.path.join(pb.ROOT, "diag", f"{st}_feat.npz")
    if os.path.exists(fp):                           # the networks' features (feat), by stem
        f = np.load(fp, allow_pickle=False)
        idx = {str(x): i for i, x in enumerate(f["stems"])}
        for m in out:
            i = idx[m["stem"]]
            m["feat"] = {k.split("|", 1)[1]: f[k] for k in f.files if k.startswith(f"{i}|")}
    return dict(set=st, D=D, mics=out)


# ------------------------------------------------------------------------------------------------ counts and rules
def curves(score, null, copies):
    """Real peaks sorted best first, R (rank) and N (the copies' peaks at or above each, per copy)."""
    o = np.sort(score)[::-1]
    return o, np.arange(1, len(o) + 1), (len(null) - np.searchsorted(np.sort(null), o)) / copies


def excess(score, null, copies, phi=0.0):
    """picking.excess_threshold's E with the copies' counts x (1 - phi): max over t of R - (1 - phi) N, where it is
    Z sigma above zero; 0 when nowhere."""
    o, real, n = curves(score, null, copies)
    if not len(o):
        return 0.0
    ex = real - (1 - phi) * n
    ok = ex >= Z * np.sqrt(real + (1 - phi) * n)
    return float(ex[ok].max()) if ok.any() and ex[ok].max() > 0 else 0.0


def fdr_th(score, null, copies):
    o, real, n = curves(score, null, copies)
    ok = np.nonzero(n <= FDR * real)[0]
    return float(o[ok[-1]]) if len(ok) else np.inf


def count_th(score, E):
    o = np.sort(score)[::-1]
    return float(o[min(len(o), max(1, round(KEEP * E))) - 1]) if E > 0 and len(o) else np.inf


def own_th(m, phi=0.0):
    """The automatic threshold (blob_auto_candidates): the lower of the null-ratio and count rules, floor MIN_SCORE;
    phi > 0: the count rule's excess with the copies' counts x (1 - phi)."""
    sc, nu, c = m["score"], m["null_score"], int(m["copies"])
    th = min(fdr_th(sc, nu, c), count_th(sc, excess(sc, nu, c, phi)))
    th = th if np.isfinite(th) else (float(sc.max()) + 1 if len(sc) else 0.0)
    return max(th, MIN_SCORE)


def occupancy(m, q=OCC_Q):
    """1 - (real peaks per copy peak) between the copies' q quantiles: the share of the copies' background peaks the
    micrograph has no room for (objects occupy it). Few particles score that low, so the real peaks there are
    background peaks."""
    sc, nu, c = m["score"], m["null_score"], int(m["copies"])
    if not len(nu):
        return 0.0
    ta, tb = np.quantile(nu, q[0]), np.quantile(nu, q[1])
    dn = ((nu >= ta) & (nu < tb)).sum() / c
    return float(1 - ((sc >= ta) & (sc < tb)).sum() / dn) if dn > 0 else 0.0


def rule_occ_gate(p=0.3, g=0.09):
    """Occupancy gate: where >= p of the copies' background peaks have no room and the excess is >= g per D^2, the
    count rule's excess with the copies' counts x (1 - occupancy)."""
    def f(m, S):
        t0 = own_th(m)
        phi = occupancy(m)
        if phi < p or excess(m["score"], m["null_score"], int(m["copies"])) / m["area"] < g:
            return t0
        return min(t0, own_th(m, min(phi, 0.8)))
    return f


def rule_median_cap(m, S):
    return min(own_th(m), S["median_th"])


def rule_occ_all(m, S):
    return min(own_th(m), own_th(m, min(max(occupancy(m), 0.0), 0.8)))


RULES = {"own": lambda m, S: own_th(m), "median_cap": rule_median_cap, "occ_all": rule_occ_all,
         "occ_gate": rule_occ_gate(), "occ_gate_g12": rule_occ_gate(0.3, 0.12)}


# ------------------------------------------------------------------------------------------------ rules with a count
def excess_f(score, null, copies, fac):
    """excess with the copies' counts x fac (the share of their area the micrograph's background peaks have room in)."""
    return excess(score, null, copies, 1.0 - fac)


def dp_count(m, tag="dp1", t=0.3):
    """DeepPick general's picks on the micrograph that pass its job's filters (region with junk, local std / mean,
    inside) at score t."""
    f = m["feat"]
    return int((f[f"{tag}_ok"].astype(bool) & (f[f"{tag}_score"] >= t)).sum())


def free_mask(m):
    """Candidates not on junk by the job's region column (no value: not on junk)."""
    return np.nan_to_num(m["region"], nan=1.0) >= 0.05


def th_count_eligible(m, n):
    """Score of the n-th best eligible candidate (inf when n < 1)."""
    s = np.sort(m["score"][m["elig"]])[::-1]
    n = int(np.ceil(n - 1e-9))
    return float(s[min(len(s), n) - 1]) if n >= 1 and len(s) else np.inf


def rule_count(k, src="dp1", t=0.3):
    """Keep at least k x the count (DeepPick's picks, or the deposited count for src "truth": the oracle) of the best
    eligible candidates; the automatic threshold where it keeps more; floor MIN_SCORE."""
    def f(m, S):
        c = len(m["truth"]) if src == "truth" else dp_count(m, src, t)
        return max(MIN_SCORE, min(own_th(m), th_count_eligible(m, k * c)))
    return f


def rule_phi(a, src="dp1", t=0.3, free=False):
    """The count rule with the copies' counts x (1 - a x count / area): the particles' area taken from the copies'
    room (count: DeepPick's picks, or the deposited count for src "truth"). free: real candidates on junk left out and
    the copies' room the junk-free share of the area minus that particle area."""
    def f(m, S):
        c = len(m["truth"]) if src == "truth" else dp_count(m, src, t)
        sc, nu, cp = m["score"], m["null_score"], int(m["copies"])
        fac = 1.0 - a * c / m["area"]
        if free:
            sc = sc[free_mask(m)]
            fac = (1.0 - float(m["feat"]["junk_share"])) - a * c / m["area"]
        fac = max(fac, 0.2)
        e = excess_f(sc, nu, cp, fac)
        th = min(fdr_th(m["score"], nu, cp), count_th(sc, e))
        th = th if np.isfinite(th) else (float(m["score"].max()) + 1 if len(m["score"]) else 0.0)
        return min(own_th(m), max(th, MIN_SCORE))
    return f


def occupancy_free(m, q=OCC_Q):
    """occupancy on the junk-free area: real candidates on junk (the job's region column) left out, the copies' peaks x
    the junk network's junk-free share (two junk estimates: an approximation)."""
    sc, nu, c = m["score"][free_mask(m)], m["null_score"], int(m["copies"])
    if not len(nu):
        return 0.0
    ta, tb = np.quantile(nu, q[0]), np.quantile(nu, q[1])
    dn = ((nu >= ta) & (nu < tb)).sum() / c * (1.0 - float(m["feat"]["junk_share"]))
    return float(1 - ((sc >= ta) & (sc < tb)).sum() / dn) if dn > 0 else 0.0


def rule_occ_free(cap=0.8):
    """The count rule on the junk-free area with the copies' room x (1 - its occupancy)."""
    def f(m, S):
        sc, nu, cp = m["score"][free_mask(m)], m["null_score"], int(m["copies"])
        js = float(m["feat"]["junk_share"])
        fac = (1.0 - js) * (1.0 - min(max(occupancy_free(m), 0.0), cap))
        e = excess_f(sc, nu, cp, max(fac, 0.2))
        th = min(fdr_th(m["score"], nu, cp), count_th(sc, e))
        th = th if np.isfinite(th) else (float(m["score"].max()) + 1 if len(m["score"]) else 0.0)
        return min(own_th(m), max(th, MIN_SCORE))
    return f


COUNT_RULES = {"tk1.5": rule_count(1.5, "truth"), "tk2": rule_count(2, "truth"), "tk3": rule_count(3, "truth"),
               "tphi1": rule_phi(1.0, "truth"), "tphi1.2": rule_phi(1.2, "truth"),
               "dpk1.5": rule_count(1.5), "dpk2": rule_count(2), "dpk3": rule_count(3),
               "dp4k1.5": rule_count(1.5, "dp4"), "dp4k2": rule_count(2, "dp4"), "dp4k3": rule_count(3, "dp4"),
               "dpk2t5": rule_count(2, "dp1", 0.5), "dpk3t5": rule_count(3, "dp1", 0.5),
               "dpphi1": rule_phi(1.0), "dpphi1.2": rule_phi(1.2), "dp4phi1": rule_phi(1.0, "dp4"),
               "dpphi1f": rule_phi(1.0, free=True), "occ_free": rule_occ_free()}


def dp_near(m, tag="dp1"):
    """For each blob candidate: the distance (in diameters) to the nearest DeepPick general pick that passes its job's
    filters, and that pick's score (0 where none within a diameter)."""
    from scipy.spatial import cKDTree
    key = f"_near_{tag}"
    if key not in m:
        f = m["feat"]
        ok = f[f"{tag}_ok"].astype(bool)
        xy, sc = f[f"{tag}_xy"][ok], f[f"{tag}_score"][ok]
        if len(xy) and len(m["xy"]):
            d, j = cKDTree(xy).query(m["xy"], k=1)
            d = d / m["D"]
            m[key] = (d, np.where(d <= 1.0, sc[np.minimum(j, len(sc) - 1)], 0.0))
        else:
            m[key] = (np.full(len(m["xy"]), np.inf), np.zeros(len(m["xy"])))
    return m[key]


def agreement(m, t=0.5, r=0.25, tag="dp4"):
    """Share of the micrograph's kept picks (the automatic threshold, eligible) that DeepPick's general model confirms
    (one of its picks with score >= t within r diameters); nan with fewer than 5 kept."""
    d, sc = dp_near(m, tag)
    k = m["elig"] & (m["score"] >= own_th(m))
    return float(((d <= r) & (sc >= t) & k).sum() / k.sum()) if k.sum() >= 5 else np.nan


def rule_door(t, r=0.25, tag="dp1", floor=True, gate=0.0, band=0.0):
    """Kept as now, and also the eligible candidates below the threshold that DeepPick's general model picks too (one of
    its picks with score >= t within r diameters); floor: those too at or above MIN_SCORE. gate > 0: only on a
    micrograph where the model confirms at least that share of the kept picks (agreement)."""
    def f(m, S):
        d, sc = dp_near(m, tag)
        door = (d <= r) & (sc >= t)
        if floor:
            door &= m["score"] >= MIN_SCORE
        if gate > 0 and not agreement(m, t, r, tag) >= gate:
            door[:] = False
        if band > 0:                                 # only within band (z) below the micrograph's threshold
            door &= m["score"] >= own_th(m) - band
        return (m["score"] >= own_th(m)) | door
    return f


DOOR_RULES = {"door3": rule_door(0.3), "door5": rule_door(0.5), "door7": rule_door(0.7),
              "door3_4": rule_door(0.3, tag="dp4"), "door5_4": rule_door(0.5, tag="dp4"), "door7_4": rule_door(0.7, tag="dp4"),
              "door5nf": rule_door(0.5, floor=False), "door5_4nf": rule_door(0.5, tag="dp4", floor=False),
              "door5r15": rule_door(0.5, 0.15), "door5_4r15": rule_door(0.5, 0.15, "dp4"),
              "door5_4g3": rule_door(0.5, tag="dp4", gate=0.3), "door5_4g4": rule_door(0.5, tag="dp4", gate=0.4),
              "door5_4g5": rule_door(0.5, tag="dp4", gate=0.5), "door5_4nfg4": rule_door(0.5, tag="dp4", floor=False, gate=0.4),
              "door5_4b25": rule_door(0.5, tag="dp4", band=0.25), "door5_4b5": rule_door(0.5, tag="dp4", band=0.5),
              "door5_4b25g4": rule_door(0.5, tag="dp4", band=0.25, gate=0.4),
              "door5_4b5g4": rule_door(0.5, tag="dp4", band=0.5, gate=0.4),
              "door7_4g4": rule_door(0.7, tag="dp4", gate=0.4), "door7_4b5g4": rule_door(0.7, tag="dp4", band=0.5, gate=0.4)}


def all_rules(S):
    return dict(RULES, **COUNT_RULES, **DOOR_RULES) if all("feat" in m for m in S["mics"]) else RULES


def kept(S, rule):
    S.setdefault("median_th", float(np.median([own_th(m) for m in S["mics"]])))
    f = all_rules(S)[rule]
    out = []
    for m in S["mics"]:
        m["D"] = S["D"]
        v = f(m, S)
        out.append(m["elig"] & (v if isinstance(v, np.ndarray) else (m["score"] >= v)))
    return out


def score(S, keeps):
    nt = sum(len(m["truth"]) for m in S["mics"])
    tp = sum(int((m["hit"] & k).sum()) for m, k in zip(S["mics"], keeps))
    nk = sum(int(k.sum()) for k in keeps)
    return dict(recall=round(tp / max(nt, 1), 4), precision=round(tp / max(nk, 1), 4), picks=nk, n_truth=nt, hits=tp)


# ------------------------------------------------------------------------------------------------ commands
def case_of(st):
    """The set's anonymous case ID (private/cases.json); a set without one is refused (results never name a data set)."""
    p = os.path.join(pb.ROOT, "private", "cases.json")
    c = {k: v["case"] for k, v in json.load(open(p)).items()} if os.path.exists(p) else {}
    if st not in c:
        sys.exit(f"{st} has no case ID in private/cases.json: add one, then run again.")
    return c[st]


def table(sets):
    out = {}
    for st in sets:
        S = load(st)
        rows = []
        for m in S["mics"]:
            sc, nu, c, h = m["score"], m["null_score"], int(m["copies"]), m["hit"]
            band = (sc >= BAND[0]) & (sc < BAND[1])
            rows.append((len(m["truth"]) / m["area"], (band & ~h).sum(), ((nu >= BAND[0]) & (nu < BAND[1])).sum() / c,
                         occupancy(m), excess(sc, nu, c), len(m["truth"])))
        X = np.array(rows)
        res = []
        for lo, hi in ((0, 0.05), (0.05, 0.2), (0.2, 9)):
            k = (X[:, 0] >= lo) & (X[:, 0] < hi)
            if k.sum() >= 2:
                res.append(dict(density=[lo, hi], micrographs=int(k.sum()), deposited_per_d2=round(float(X[k, 0].mean()), 3),
                                background_per_copy_peak=round(float(X[k, 1].sum() / X[k, 2].sum()), 3),
                                occupancy_median=round(float(np.median(X[k, 3])), 3),
                                excess_over_deposited=round(float(X[k, 4].sum() / max(X[k, 5].sum(), 1e-9)), 3)))
        out[case_of(st)] = res
        for r in res:
            print(case_of(st), r, flush=True)
    return out


def counts(sets):
    """DeepPick general's count (one scale / four, score .3) against the deposited count per micrograph: their ratio by
    deposited density band, the correlation within the set, the junk share; the networks' seconds per micrograph."""
    out = {}
    for st in sets:
        S = load(st)
        X = np.array([(len(m["truth"]) / m["area"], len(m["truth"]), dp_count(m, "dp1"), dp_count(m, "dp4"),
                       dp_count(m, "dp1", 0.5), float(m["feat"]["junk_share"]), occupancy(m), occupancy_free(m),
                       float(m["feat"]["t_junk"]), float(m["feat"]["dp1_seconds"]), float(m["feat"]["dp4_seconds"]))
                      for m in S["mics"]])
        res = dict(micrographs=len(X),
                   corr_dp1=round(float(np.corrcoef(X[:, 1], X[:, 2])[0, 1]), 3) if X[:, 1].std() > 0 else None,
                   corr_dp4=round(float(np.corrcoef(X[:, 1], X[:, 3])[0, 1]), 3) if X[:, 1].std() > 0 else None,
                   seconds_junk=round(float(np.median(X[:, 8])), 4), seconds_dp1=round(float(np.median(X[:, 9])), 4),
                   seconds_dp4=round(float(np.median(X[:, 10])), 4), bands=[])
        for lo, hi in ((0, 0.05), (0.05, 0.2), (0.2, 9)):
            k = (X[:, 0] >= lo) & (X[:, 0] < hi)
            if k.sum() >= 2:
                res["bands"].append(dict(density=[lo, hi], micrographs=int(k.sum()),
                                         dp1_over_deposited=round(float(X[k, 2].sum() / max(X[k, 1].sum(), 1)), 3),
                                         dp4_over_deposited=round(float(X[k, 3].sum() / max(X[k, 1].sum(), 1)), 3),
                                         dp1t5_over_deposited=round(float(X[k, 4].sum() / max(X[k, 1].sum(), 1)), 3),
                                         junk_share_median=round(float(np.median(X[k, 5])), 3),
                                         occupancy_median=round(float(np.median(X[k, 6])), 3),
                                         occupancy_free_median=round(float(np.median(X[k, 7])), 3)))
        out[case_of(st)] = res
        print(case_of(st), json.dumps(res), flush=True)
    return out


def sweep(sets):
    out = {}
    for st in sets:
        S = load(st)
        base = kept(S, "own")
        out[case_of(st)] = res = {}
        b0 = score(S, base)
        for rule in all_rules(S):
            k = kept(S, rule)
            res[rule] = dict(score(S, k), micrographs_changed=int(sum((a != b).any() for a, b in zip(k, base))))
            dk = res[rule]["picks"] - b0["picks"]                   # the precision of the picks the rule adds
            res[rule]["added_precision"] = round((res[rule]["hits"] - b0["hits"]) / dk, 3) if dk > 0 else None
            print(case_of(st), rule, res[rule], flush=True)
    return out


P_AFTER = (0.6, 0.7, 0.8)


def after(sets, arms, seeds=(0, 1, 2)):
    """The h2h chains of each arm (results/SET/chain_<arm>_own[_s<seed>].json): per seed and their mean, recall after 2D
    at precision P_AFTER (classes best resolution first) and the oracle's recall / precision (classes with at least
    half their particles on reference ones). An arm "a=b" reads the chains of b under the name a."""
    import h2h
    out = {}
    for st in sets:
        res = out[case_of(st)] = {}
        for arm in arms:
            name, src = arm.split("=") if "=" in arm else (arm, arm)
            rows, used = [], []
            for sd in seeds:
                f = os.path.join(pb.ROOT, "results", st, f"chain_{src}_own" + (f"_s{sd}" if sd else "") + ".json")
                if not os.path.exists(f):
                    continue
                ch = json.load(open(f))
                used.append(sd)
                rows.append([h2h.r_at(ch["curve"], q) for q in P_AFTER] + [ch["oracle"]["recall"], ch["oracle"]["precision"],
                             ch["before"]["recall"], ch["before"]["precision"]])
            if not rows:
                continue
            R = np.array(rows)
            keys = [f"r_at_{q}" for q in P_AFTER] + ["oracle_recall", "oracle_precision", "picks_recall", "picks_precision"]
            res[name] = dict(seeds=len(R), seed_ids=used, mean={k: round(float(v), 4) for k, v in zip(keys, R.mean(0))},
                             per_seed={k: [round(float(x), 4) for x in R[:, i]] for i, k in enumerate(keys[:4])})
            print(case_of(st), name, json.dumps(res[name]), flush=True)
    return out


def arms(st, rules):
    S = load(st)
    for rule in rules:
        k = kept(S, rule)
        rows = {m["stem"]: dict(xy_a=m["xy"].astype(np.float64), score=m["score"], keep=kk, ok=m["elig"].astype(np.float32))
                for m, kk in zip(S["mics"], k)}
        pb.save_arm(st, f"h2h_{rule}", rows, seconds=0.0, rule=rule)
        print(case_of(st), rule, score(S, k), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["dump", "feat", "counts", "table", "sweep", "arms", "after"])
    ap.add_argument("sets", nargs="+")
    ap.add_argument("--rules", default="own,occ_gate", help="arms: rules to write; after: arms to read (name=source)")
    ap.add_argument("--seeds", default="0,1,2", help="after: the Class2D seeds")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.what in ("dump", "feat"):
        for st in a.sets:
            (dump if a.what == "dump" else feat)(st)
        return
    if a.what == "arms":
        return arms(a.sets[0], a.rules.split(","))
    res = (table(a.sets) if a.what == "table" else counts(a.sets) if a.what == "counts"
           else after(a.sets, a.rules.split(","), tuple(int(x) for x in a.seeds.split(","))) if a.what == "after" else sweep(a.sets))
    if a.out:
        from public_record import public_arguments
        with open(a.out, "w") as f:
            json.dump(dict(arguments=public_arguments(dict(what=a.what, rules=a.rules, seeds=a.seeds)), results=res), f,
                      indent=1)


if __name__ == "__main__":
    main()
