# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Calibration and validation of the artefact check of modes (celeris/modecheck.py).

    python scripts/modecheck_eval.py synthetic OUT.json [--n 3000] [--seeds 1] [--cases a,b1,b2,c1,c2] [--iters 12]
    python scripts/modecheck_eval.py null OUT.json --from SYNTH.json [--runs 200]
    python scripts/modecheck_eval.py recheck --from SYNTH.json
    python scripts/modecheck_eval.py project ROOT JOB OUT.json [--null 100]
    python scripts/modecheck_eval.py demo ROOT [--case c1] [--n 4000]       (MODECHECK_ENV_B=5000 for a visible c1)

synthetic: particles simulated as in tests/test_modes.py (blob particle, box 64, 4 A/px, CTF, noise SNR ~0.4, true
poses), on 60 micrographs (defocus per micrograph 1-2.5 um, 4 beam-tilt groups), random pick scores and pose scores,
random half sets; then modes.solve (3 modes, 12 A) and the check. Cases:
  a   a real motion only: a domain slides by u x 24 A, u uniform, independent of everything
  b1  a defocus-dependent artefact only: an envelope exp(-B k^2 / 4) not in the CTF model, B = 0 at 1 um to ENV_B
      (2000 A^2; env MODECHECK_ENV_B) at 2.5 um (as an unmodelled spatial-coherence envelope)
  b2  a view-dependent artefact only: an extra density present in near-top views (|cos tilt| > 0.5, rising to full at
      top views), absent in side views (anisotropic sampling / interface damage)
  c1  a + b1     c2  a + b2
The check must flag b1 / b2 (and the artefact mode in c1 / c2) and not a (nor the motion's mode in c1 / c2).
null: the metadata of each synthetic set re-assigned at random - "full": each particle's row (with its micrograph) to
another particle; "mic": per-micrograph values moved to another micrograph, per-particle values permuted (the mode's
own micrograph structure kept) - how often a mode is flagged when no link exists (false-positive rate); --naive: every
test at the particle level, for comparison. recheck: the check again on a synthetic run's coordinates (no solve).
project: the check of a real job (the project only read: the full table goes beside OUT), and its null.
demo: a small project (movies, micrographs with their defocus, an extraction, true poses, the Modes3D job with its maps)
of one case, to look at the check on the dashboard; its Modes3D job makes no check itself (opened: made on request).
"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from celeris import abinitio as ab  # noqa: E402
from celeris import gpu  # noqa: E402
from celeris import modecheck as mc  # noqa: E402
from celeris import modes as md  # noqa: E402
from celeris.engine import Optics, ctf_2d, freqs, ft_resize  # noqa: E402

BOX, APIX, NOISE = 64, 4.0, 1.5
_r = np.random.default_rng(7)
BASE = [tuple(_r.uniform(-13, 13, 3)) + (_r.uniform(1.8, 3.5), _r.uniform(0.6, 1.2)) for _ in range(14)]
DOMAIN = [(17.0, 2.0, 0.0, 3.0, 1.2), (15.0, -4.0, 3.0, 2.6, 1.0), (19.0, -1.0, -4.0, 2.6, 1.0)]
MOVE = torch.tensor([0.0, 6.0, 0.0])
CAP = [(-6.0, -15.0, 8.0, 3.0, 1.3), (2.0, -16.0, 10.0, 2.8, 1.1)]     # the view-dependent extra density
N_MIC, N_GROUPS = 60, 4
ENV_B = float(os.environ.get("MODECHECK_ENV_B", 2000))    # A^2 of the unmodelled envelope at the highest defocus


def _volume(blobs, b=BOX):
    r = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(b, b, b)
    for cx, cy, cz, s, a in blobs:
        v += a * torch.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * s * s))
    return v


def simulate(n: int, case: str, seed: int = 0):
    """Spectra and a stand-in 2D engine (clf), true poses, and the metadata (truth columns too)."""
    dev = gpu.default()
    g = torch.Generator().manual_seed(1000 + seed)
    rng = np.random.default_rng(seed)
    motion = case in ("a", "c1", "c2")
    envelope = case in ("b1", "c1")
    cap = case in ("b2", "c2")
    u = torch.rand(n, generator=g) * 2 - 1 if motion else torch.zeros(n)
    vols = {}
    for k, blobs in (("base", BASE), ("dom", DOMAIN), ("cap", CAP)):
        V = ab.Volume(BOX, dev)
        V.set_real(_volume(blobs).to(dev))
        vols[k] = V
    rot, psi = torch.rand(n, generator=g) * 360 - 180, torch.rand(n, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1))
    A = ab.euler_to_matrix(rot, tilt, psi)
    t = (torch.rand(n, 2, generator=g) - 0.5) * 8.0
    mic = rng.integers(0, N_MIC, n)
    mic_df = rng.uniform(10000, 25000, N_MIC)
    df = torch.as_tensor(mic_df[mic] + rng.normal(0, 150, n), dtype=torch.float32)
    ctf_p = torch.stack([df, df * 1.02, torch.rand(n, generator=g) * 180, torch.zeros(n), torch.zeros(n), torch.ones(n)], 1)
    optics = Optics(300.0, 2.7, 0.1)
    fy, fx = freqs(BOX, dev)
    box_a = BOX * APIX
    k2 = ((fx[None, :] ** 2 + fy[:, None] ** 2) / box_a ** 2).to(dev)
    B = torch.clamp((df - 10000) / 15000, 0, 1) * ENV_B if envelope else torch.zeros(n)
    capw = torch.clamp((torch.cos(torch.deg2rad(tilt)).abs() - 0.5) / 0.5, 0, 1) if cap else torch.zeros(n)
    data = torch.empty((n, BOX, BOX // 2 + 1), dtype=torch.complex64, device=dev)
    for i in range(0, n, 500):
        s = slice(i, i + 500)
        AA, tt = A[s].to(dev), t[s].to(dev)
        e_t = torch.exp(-2j * np.pi / box_a * (fx[None, None, :] * tt[:, 0, None, None] + fy[None, :, None] * tt[:, 1, None, None]))
        ctf = ctf_2d(ctf_p[s].to(dev), optics, fy, fx, box_a)
        env = torch.exp(-B[s].to(dev)[:, None, None] * k2[None] / 4)
        dd = ((A[s] @ MOVE)[:, :2] * u[s, None]).to(dev)
        ramp = torch.exp(-2j * np.pi / BOX * (fx[None, None, :] * dd[:, 0, None, None] + fy[None, :, None] * dd[:, 1, None, None]))
        proj = vols["base"].project(AA) + vols["dom"].project(AA) * ramp + vols["cap"].project(AA) * capw[s].to(dev)[:, None, None]
        data[s] = proj * ctf * env * e_t
    img = torch.fft.irfft2(data, s=(BOX, BOX), norm="forward")
    img = img / img.std() + NOISE * torch.randn(img.shape, generator=g).to(dev)
    data = torch.fft.rfft2(img, norm="forward")
    clf = SimpleNamespace(dev=torch.device(dev), box_a=box_a, optics=optics, ctf_p=ctf_p, bmax=BOX, N=n,
                          p=SimpleNamespace(diameter_a=240.0))
    clf._fetch = lambda j, dv, bb: ft_resize(data[j.to(dv)], bb)
    groups = rng.integers(0, N_GROUPS, N_MIC)
    meta = dict(mic=mic, defocus=df.numpy().astype(np.float64), astigmatism=rng.uniform(50, 800, N_MIC)[mic],
                order=mic.astype(np.float64), group=groups[mic].astype(np.float64), rot=rot.numpy(), tilt=tilt.numpy(),
                fit=rng.normal(0, 1, n), score=rng.normal(0, 1, n), half=(np.arange(n) % 2).astype(np.float64),
                u=u.numpy(), B=B.numpy(), capw=capw.numpy())
    return clf, A, t, meta


def covariates(meta: dict, scale=None) -> dict:
    c = dict(defocus=dict(values=meta["defocus"], kind="continuous", label="defocus"),
             astigmatism=dict(values=meta["astigmatism"], kind="continuous", label="astigmatism"),
             micrograph=dict(values=meta["mic"].astype(np.float64), kind="category", label="the micrograph", level="particle"),
             order=dict(values=meta["order"], kind="continuous", label="the collection order"),
             beam_tilt_group=dict(values=meta["group"], kind="category", label="the beam-tilt group"),
             view=dict(values=np.stack([meta["rot"], meta["tilt"]], 1), kind="direction", label="the viewing direction", sym="C1"),
             tilt=dict(values=meta["tilt"], kind="continuous", label="the tilt angle"),
             fit=dict(values=meta["fit"], kind="continuous", label="pose confidence (fit)"),
             score=dict(values=meta["score"], kind="continuous", label="the pick score"),
             half=dict(values=meta["half"], kind="category", label="the half set"))
    if scale is not None:
        c["scale"] = dict(values=np.asarray(scale, np.float64), kind="continuous", label="the contrast scale")
    return c


def scrambled(cov: dict, mic: np.ndarray, rng, how: str = "full") -> tuple[dict, np.ndarray]:
    """The metadata re-assigned at random, the coordinates kept: no link can remain. how "full": every particle's
    metadata row (its micrograph and that micrograph's values with it) given to another particle; "mic": micrographs
    kept as groups of particles but given another micrograph's values (per-micrograph values move with them), per
    particle values permuted among particles - a mode that really varies between micrographs keeps that, and the test
    is whether a per-micrograph value is then found to explain it."""
    n = len(mic)
    perm = rng.permutation(n)
    if how == "full":
        return {k: dict(c, values=np.asarray(c["values"])[perm]) for k, c in cov.items()}, mic[perm]
    M = int(mic.max()) + 1
    pm = rng.permutation(M)
    out = {}
    for k, c in cov.items():
        v = np.asarray(c["values"])
        if c["kind"] != "direction" and v.ndim == 1:
            within, _ = mc._within_between(v.astype(np.float64), mic)
        else:
            within = 1.0
        if within < 1e-6:                            # per micrograph: micrograph m's value -> micrograph pm[m]
            per = np.full(M, np.nan)
            per[mic] = v
            nv = per[pm[mic]]
        else:
            nv = v[perm]
        out[k] = dict(c, values=nv)
    return out, pm[mic]


def run_case(n, case, seed, iters):
    t0 = time.time()
    clf, A, t, meta = simulate(n, case, seed)
    res = md.solve(clf, torch.arange(n), A, t, n_comp=3, filter_res_a=12.0, n_iter=iters, log=lambda *a: None)
    z = res["z"].numpy()
    t_solve = time.time() - t0
    chk = mc.check(z, covariates(meta, res["scale"].numpy()), meta["mic"])
    truth = {k: [round(float(abs(np.corrcoef(z[:, j], meta[k])[0, 1])), 3) if np.std(meta[k]) > 0 else None
                 for j in range(z.shape[1])] for k in ("u", "B", "capw")}
    row = dict(case=case, seed=seed, n=n, seconds_solve=round(t_solve, 1), truth_abs_r=truth,
               modes=[dict(name=m["name"], level=m["level"], verdict=m["verdict"]) for m in chk["modes"]],
               sd_rel=[round(float(x), 4) for x in (res["sd"] / res["mean_norm"]).numpy()])
    print(json.dumps(row), flush=True)
    return row, z, meta, res["scale"].numpy()


def main_synthetic(a):
    rows, keep = [], {}
    for seed in range(a.seeds):
        for case in a.cases.split(","):
            row, z, meta, scale = run_case(a.n, case, seed, a.iters)
            rows.append(row)
            keep[f"{case}_{seed}"] = dict(z=z.tolist(), scale=scale.tolist(),
                                          meta={k: np.asarray(v).tolist() for k, v in meta.items()})
    with open(a.out, "w") as f:
        json.dump(dict(rows=rows, sets=keep), f)


def null_runs(z, cov, mic, runs, seed=0, how="full"):
    """False positives on re-assigned metadata (scrambled): per run, any test with Holm p < ALPHA, modes flagged. With
    how "mic" the micrograph's own test is left out (that structure is the mode's, kept on purpose)."""
    rng = np.random.default_rng(seed)
    any_sig, levels, worst = 0, {"artefact": 0, "check": 0, "note": 0, "clear": 0}, []
    for r in range(runs):
        cv, mm = scrambled(cov, mic, rng, how)
        if how == "mic":
            cv = {k: c for k, c in cv.items() if k != "micrograph"}
        ch = mc.check(z, cv, mm, n_perm=199, seed=r)
        p = [t["p_adj"] for t in ch["tests"] if np.isfinite(t["p_adj"])]
        any_sig += int(min(p, default=1) < mc.ALPHA)
        for m in ch["modes"]:
            levels[m["level"]] = levels.get(m["level"], 0) + 1
        worst.append(max((t["eps2"] for t in ch["tests"] if np.isfinite(t["eps2"])), default=0))
    nm = runs * z.shape[1]
    return dict(how=how, runs=runs, modes=nm, any_test_significant=round(any_sig / runs, 4),
                modes_flagged=round((levels["artefact"] + levels["check"]) / nm, 4), levels=levels,
                largest_eps2_p95=round(float(np.percentile(worst, 95)), 4), largest_eps2_max=round(float(np.max(worst)), 4))


def main_null(a):
    with open(getattr(a, "from")) as f:
        d = json.load(f)
    out = {}
    for name, s in d["sets"].items():
        z = np.asarray(s["z"])
        meta = {k: np.asarray(v) for k, v in s["meta"].items()}
        meta["mic"] = meta["mic"].astype(np.int64)
        t0 = time.time()
        cov = covariates(meta, s["scale"])
        if a.naive:                                  # every test at the particle level (what the micrograph-level
            cov = {k: dict(c, level="particle") for k, c in cov.items()}    # permutation is for)
        for how in (("mic",) if a.naive else ("full", "mic")):
            out[f"{name}_{how}"] = null_runs(z, cov, meta["mic"], a.runs, how=how)
            out[f"{name}_{how}"]["seconds"] = round(time.time() - t0, 1)
            print(name, json.dumps(out[f"{name}_{how}"]), flush=True)
    with open(a.out, "w") as f:
        json.dump(out, f)


def main_recheck(a):
    """The check again on the coordinates of a synthetic run (no new solve)."""
    with open(getattr(a, "from")) as f:
        d = json.load(f)
    for name, s in d["sets"].items():
        z = np.asarray(s["z"])
        meta = {k: np.asarray(v) for k, v in s["meta"].items()}
        meta["mic"] = meta["mic"].astype(np.int64)
        ch = mc.check(z, covariates(meta, s["scale"]), meta["mic"])
        print(name, json.dumps([(m["level"], m["verdict"][:110]) for m in ch["modes"]]), json.dumps(ch["combined"][:2]))


def main_project(a):
    from celeris.project import Project
    prj = Project(a.root)
    t0 = time.time()
    g = mc.gather(prj, a.job)
    res = mc.check(g["Z"], g["covariates"], g["mic"], g["names"])
    out = dict(job=a.job, n=int(len(g["uid"])), covariates=sorted(g["covariates"]), skipped=g["skipped"],
               modes=[dict(name=m["name"], level=m["level"], verdict=m["verdict"], top=m["top"]) for m in res["modes"]],
               tests=[{k: t[k] for k in ("column", "label", "level", "eps2", "p", "p_adj") if k in t} for t in res["tests"]],
               seconds=round(time.time() - t0, 1))
    # the job's whole check as the job / page makes it (clusters / bins too); the full table beside OUT, never in the project
    out["summary"] = mc.run(prj, a.job, out=lambda name: a.out[:-5] + "_" + name, log=lambda *x: None)
    print(json.dumps(out["modes"], indent=1), flush=True)
    for r in out["summary"].get("clusters") or []:
        print(r["name"], r["level"], r["verdict"], flush=True)
    if a.null and g["mic"] is not None:
        out["null"] = [null_runs(g["Z"], g["covariates"], g["mic"], a.null, how=how) for how in ("full", "mic")]
        print(json.dumps(out["null"]), flush=True)
    with open(a.out, "w") as f:
        json.dump(mc._jsonable(out), f)


def main_demo(a):
    """A project of one simulated case (see the module docstring) that the dashboard can open."""
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.project import Project
    clf, A, t, meta = simulate(a.n, a.case, 0)
    n = a.n
    res = md.solve(clf, torch.arange(n), A, t, n_comp=3, filter_res_a=12.0, n_iter=a.iters, log=lambda *x: None)
    half = np.arange(n) % 2
    hb = []
    for h in (0, 1):
        sel = torch.as_tensor(np.flatnonzero(half == h))
        hb.append(md.solve(clf, sel, A[sel], t[sel], n_comp=3, filter_res_a=12.0, n_iter=a.iters, mask=res["mask"],
                           log=lambda *x: None)["basis"])
    rep = md.half_reproducibility(res["basis"], hb[0], hb[1], res["box_a"])
    z = res["z"].numpy()
    prj = Project(a.root)
    files = []
    for i in range(N_MIC):
        f = os.path.join(a.root, "movies", f"mic_{i:03d}.tif")
        os.makedirs(os.path.dirname(f), exist_ok=True)
        with open(f, "wb") as fh:
            fh.write(b"demo" * 128 + i.to_bytes(2, "little") * 32)
        files.append(f)
    imp = prj.import_movies(files)
    mcj = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, bin=1, dose_total=40, figures="none"))
    mids = [int(m) for m in prj.movies().set_index("path").loc[files]["id"]]
    mic = meta["mic"]
    mdf = np.array([meta["defocus"][mic == i].mean() if (mic == i).any() else 15000.0 for i in range(N_MIC)])
    for i, mid in enumerate(mids):
        prj.add_micrograph(mcj, mid, mcj.per_movie("Micrographs", prj.movie(mid), ".mrc"), APIX, (2048, 2048),
                           pp.CTFFit(mdf[i] + 100, mdf[i] - 100, 30.0, 6.0, 1.0, {}))
    prj.set_status(mcj, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mcj.id, box=16, out_apix=APIX, box_a_used=16 * APIX, particle_a=240.0,
                                     dark=False, picks=0), [mcj], f"demo_{a.case}")
    rng = np.random.default_rng(1)
    order = np.argsort(mic, kind="stable")             # particles grouped by micrograph, in that order everywhere
    uids, movie = [], []
    for i, mid in enumerate(mids):
        rows = order[mic[order] == i]
        if not len(rows):
            continue
        xy = np.stack([np.arange(len(rows)) * 30.0 + 50, np.full(len(rows), 400.0)], 1)
        uids.append(prj.add_particles(ex, mid, xy, rng.normal(size=(len(rows), 16, 16)).astype(np.float32), APIX,
                                      columns=dict(score=meta["score"][rows])))
        movie += [mid] * len(rows)
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=n, box=16, note="synthetic: stand-in images"))
    uid, movie = np.concatenate(uids), np.asarray(movie)
    zz, sc = z[order], res["scale"].numpy()[order]
    ref = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "true_poses")
    prj.table(ref, "particles").write(dict(uid=uid, rot=meta["rot"][order].astype(np.float32),
                                           tilt=meta["tilt"][order].astype(np.float32), psi=np.zeros(n, np.float32),
                                           shift_x_a=t[order, 0].numpy(), shift_y_a=t[order, 1].numpy(),
                                           half=half[order].astype(np.uint8), fit=meta["fit"][order].astype(np.float32)),
                                      movie)
    mean_r = res["mean"].cpu().numpy()
    prj.write_mrc(ref.out("map.mrc"), mean_r, APIX)
    prj.set_status(ref, "finished", dict(particles=n, resolution_a=12.0, sym="C1", note="the true poses"))
    K = 3
    mj = prj.new_job("Modes3D", dict(method="covariance", n_modes=K, filter_res_a=12.0, n_iter=a.iters, sym="C1", particles=ex.id,
                                     poses=ref.id, mask=None, half_check=True), [ex, ref], f"K3_{a.case}")
    basis, sd, mask = res["basis"].cpu().numpy(), res["sd"].numpy(), res["mask"].cpu().numpy()
    prj.write_mrc(mj.out("mean.mrc"), mean_r, APIX)
    prj.write_mrc(mj.out("mask.mrc"), mask, APIX)
    for k in range(K):
        prj.write_mrc(mj.out(f"mode_{k + 1:02d}.mrc"), basis[k], APIX)
    prj.table(mj, "particles").write(dict(uid=uid, **{f"mode_{k + 1}": zz[:, k].astype(np.float32) for k in range(K)},
                                          scale=sc.astype(np.float32), true_u=meta["u"][order].astype(np.float32),
                                          true_B=meta["B"][order].astype(np.float32),
                                          true_cap=meta["capw"][order].astype(np.float32)), movie)
    mnorm = float(np.sqrt(((mean_r * mask) ** 2).sum()))
    shown = md.display_res(rep["cc"], rep["res_a"], 12.0)
    modes_ = [dict(mode=k + 1, sd=round(float(sd[k]), 6), sd_rel_mean=round(float(sd[k]) / mnorm, 5),
                   half_cc=rep["cc"][k], status=md.status(rep["cc"][k]), display_res_a=shown[k]) for k in range(K)]
    prj.set_status(mj, "finished", dict(particles=n, n_modes=K, modes=modes_, filter_res_a=12.0,
                                        reproducible=sum(m["status"] == "reproducible" for m in modes_), sym="C1",
                                        box=BOX, apix=APIX, map_box=BOX, map_apix=APIX, half_check=rep,
                                        mean=prj.rel(mj.find("mean.mrc")), note=f"synthetic case {a.case}"))
    print(json.dumps(dict(root=prj.root, modes3d=mj.name, half_cc=rep["cc"])), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synthetic")
    s.add_argument("out")
    s.add_argument("--n", type=int, default=3000)
    s.add_argument("--seeds", type=int, default=1)
    s.add_argument("--cases", default="a,b1,b2,c1,c2")
    s.add_argument("--iters", type=int, default=12)
    s = sub.add_parser("null")
    s.add_argument("out")
    s.add_argument("--from", required=True)
    s.add_argument("--runs", type=int, default=200)
    s.add_argument("--naive", action="store_true", help="every test at the particle level (for comparison)")
    s = sub.add_parser("demo")
    s.add_argument("root")
    s.add_argument("--case", default="c1")
    s.add_argument("--n", type=int, default=4000)
    s.add_argument("--iters", type=int, default=12)
    s = sub.add_parser("recheck")
    s.add_argument("--from", required=True)
    s = sub.add_parser("project")
    s.add_argument("root")
    s.add_argument("job")
    s.add_argument("out")
    s.add_argument("--null", type=int, default=0)
    a = ap.parse_args(argv)
    {"synthetic": main_synthetic, "null": main_null, "recheck": main_recheck, "demo": main_demo, "project": main_project}[a.cmd](a)


if __name__ == "__main__":
    main()
