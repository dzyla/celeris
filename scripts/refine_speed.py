# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Refine3D speed: refine_particles timed section by section (CELERIS_PROFILE_3D=1) on a synthetic set, and the same
Refine3D with different settings on real projects, scored by resolution and map-model FSC.

    synth: a blob map (point group --sym) projected at random poses with CTF and white noise; the particle store on the
           GPU, in host RAM or in a disk-backed file (--store gpu|host|disk, as the loader keeps them); --copies k tiles
           the first n images k times (timing only). Times only: the map is synthetic.
        python scripts/refine_speed.py synth --n 20000 --box 360 --apix 0.939 --diameter 195 --sym C3 --iters 4 \\
            --store host --set marginalize=4,particle_scale=1,ref_denmod=1,rescue_frac=1.0,pad=1 --out s.jsonl
    kernels: Volume.insert / Volume.project per image, torch paths vs splat.py's fused kernels (and their difference).
        python scripts/refine_speed.py kernels --case 240:2:0.75:4096 --case 360:2:0.6:2048:C3 --out k.jsonl
    real:  Refine3D arms (inline, one process) from one refinement's poses and half maps, each scored like
           refine_presets_eval.py (corrected FSC, map-model FSC against --model docked once into the input's map).
        python scripts/refine_speed.py real --project P --refine 18 --sym D2 --model 6cvm.cif --band 3.5 2.8 \\
            --arm base:marginalize=4,ref_denmod=true --arm crop:marginalize=4,ref_denmod=true,... --out r.jsonl
A job with an arm's label that has finished is reused; one JSON line per arm is appended to --out.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def kv(text: str) -> dict:
    out = {}
    for part in (text or "").split(","):
        if not part.strip():
            continue
        k, v = part.split("=", 1)
        v = v.strip()
        if v.lower() in ("true", "false"):
            out[k.strip()] = v.lower() == "true"
        elif "/" in v:
            out[k.strip()] = tuple(int(x) for x in v.split("/") if x)
        else:
            try:
                out[k.strip()] = int(v) if v.lstrip("-").isdigit() else float(v)
            except ValueError:
                out[k.strip()] = v
    return out


# --------------------------------------------------------------------------- synthetic
def blob_map(b: int, apix: float, diameter: float, sym: str, n_blobs: int = 3000, seed: int = 3) -> torch.Tensor:
    """Point masses inside a sphere of 0.84 x the diameter, symmetrised by the point group, blurred by a 1.6 A
    Gaussian."""
    from celeris import abinitio as ab
    g = np.random.default_rng(seed)
    rad = 0.42 * diameter / apix
    p = g.uniform(-rad, rad, (4 * n_blobs, 3))
    p = p[np.linalg.norm(p, axis=1) < rad][:n_blobs]
    w = g.uniform(0.5, 1.0, len(p))
    v = torch.zeros(b * b * b, dtype=torch.float64)
    for S in ab.symmetry_ops(sym).numpy():
        q = np.rint(p @ S.T + b // 2).astype(np.int64).clip(0, b - 1)        # (x, y, z)
        v.index_add_(0, torch.as_tensor((q[:, 2] * b + q[:, 1]) * b + q[:, 0]), torch.as_tensor(w))
    v = v.reshape(b, b, b).float()
    k = torch.fft.fftfreq(b)
    k2 = k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2
    s = 1.6 / apix
    return torch.fft.ifftn(torch.fft.fftn(v) * torch.exp(-2 * math.pi ** 2 * s * s * k2)).real


class FakeParams:
    def __init__(self, diameter_a):
        self.diameter_a = diameter_a
        self.image_mask_a = -1.0


def synth_clf(n: int, b: int, apix: float, diameter: float, sym: str, store: str, copies: int, spill: str,
              snr: float, log=print):
    """A Classifier2D whose particle store holds simulated spectra (the engine's own _fetch / _fetch_align)."""
    from celeris import abinitio as ab, gpu
    from celeris.engine import Classifier2D, Optics, ctf_2d, freqs
    dev = gpu.default()
    box_a = b * apix
    vol = blob_map(b, apix, diameter, sym)
    V = ab.Volume(b, dev, pad=2)
    V.set_real(vol.to(dev))
    g = torch.Generator().manual_seed(4)
    rot, psi = torch.rand(n, generator=g) * 360 - 180, torch.rand(n, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1))
    A = ab.euler_to_matrix(rot, tilt, psi)
    t = (torch.rand(n, 2, generator=g) - 0.5) * 4.0
    du = torch.rand(n, generator=g) * 15000 + 8000
    ctf_p = torch.stack([du, du - 300, torch.full((n,), 30.0), torch.zeros(n), torch.zeros(n), torch.ones(n)], 1)
    optics = Optics(300.0, 2.7, 0.07)
    N = n * copies
    bh = b // 2 + 1
    shape = (N, b, bh, 2)
    clf = Classifier2D.__new__(Classifier2D)
    clf.dev, clf.devs = dev, [dev]
    clf.box_a, clf.bmax, clf.N, clf.Na = box_a, b, N, N
    clf.p = FakeParams(diameter)
    clf.radius_a = diameter / 2
    clf.half, clf.store_scale, clf.flip, clf.notch = True, float(b), False, None
    clf._n_loaded = N
    clf.optics = optics
    clf.ctf_p = ctf_p.repeat(copies, 1)
    if store == "gpu":
        data = torch.empty(shape, dtype=torch.float16, device=dev)
    elif store == "host":
        data = torch.empty(shape, dtype=torch.float16, pin_memory=True)
    else:
        import tempfile
        fd, path = tempfile.mkstemp(prefix="celeris_speed_", suffix=".f16", dir=spill)
        os.close(fd)
        arr = np.memmap(path, dtype=np.float16, mode="w+", shape=shape)
        os.unlink(path)
        data = torch.from_numpy(arr)
        clf._spill_arr = arr
    fy, fx = freqs(b, dev)
    ph = 2 * math.pi / box_a
    sig = None
    t0 = time.perf_counter()
    for i in range(0, n, 256):
        i2 = min(n, i + 256)
        P = V.project(A[i:i2].to(dev))
        c = ctf_2d(ctf_p[i:i2].to(dev), optics, fy, fx, box_a)
        tt = t[i:i2].to(dev)
        e = torch.exp(-1j * ph * (fx[None, None, :] * tt[:, 0, None, None] + fy[None, :, None] * tt[:, 1, None, None]))
        img = torch.fft.irfft2(P * c * e, s=(b, b), norm="forward")
        if sig is None:
            sig = float(img.std()) / math.sqrt(snr)
        img = img + sig * torch.randn(img.shape, device=dev)
        x = torch.fft.rfft2(img / sig, norm="forward")
        h = torch.view_as_real(x * b).half()
        for k in range(copies):
            data[k * n + i:k * n + i2] = h.to(data.device)
    clf.data = data
    log(f"[synth] {N} particles ({n} x {copies}), box {b} at {apix} A, store {store} ({data.numel() * 2 / 1e9:.1f} GB), "
        f"made in {time.perf_counter() - t0:.0f} s")
    return clf, vol, A.repeat(copies, 1, 1), t.repeat(copies, 1)


def perturb(A, t, deg: float, shift: float, seed: int = 5):
    from celeris import abinitio as ab
    g = torch.Generator().manual_seed(seed)
    n = len(A)
    ax = torch.randn(n, 3, generator=g)
    ax = ax / ax.norm(dim=1, keepdim=True)
    ang = torch.randn(n, generator=g).abs() * math.radians(deg)
    K = torch.zeros(n, 3, 3)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -ax[:, 2], ax[:, 1], -ax[:, 0]
    K = K - K.transpose(1, 2)
    R = torch.eye(3) + torch.sin(ang)[:, None, None] * K + (1 - torch.cos(ang))[:, None, None] * (K @ K)
    return R @ A, t + torch.randn(n, 2, generator=g) * shift


def run_synth(a):
    from celeris import abinitio as ab
    from celeris.jobs import Refine3DSettings, _ref_denmod_prior
    from celeris.refinecore import step_min_value
    os.environ.setdefault("CELERIS_PROFILE_3D", "1")
    clf, vol, A, t = synth_clf(a.n, a.box, a.apix, a.diameter, a.sym, a.store, a.copies, a.spill, a.snr)
    for arm in a.arm:
        name, _, sets = arm.partition(":")
        st = dict(kv(a.set), **kv(sets))
        s = Refine3DSettings(**{k: v for k, v in st.items() if k in Refine3DSettings.__dataclass_fields__})
        A0, t0 = perturb(A, t, 1.5, 0.5)
        lo = ab._to_box(vol, a.box, clf.dev)
        from celeris.abinitio import Volume, lowpass
        v_ = Volume(a.box, clf.dev, pad=1)
        v_.set_real(lo)
        lowpass(v_, 8.0, clf.box_a)
        lo = v_.real()
        del v_
        g = torch.Generator().manual_seed(9)
        half = torch.randperm(len(A0), generator=g) % 2
        extra = {k: v for k, v in st.items() if k not in Refine3DSettings.__dataclass_fields__}
        t_start = time.perf_counter()
        out = ab.refine_particles(clf, torch.arange(len(A0)), A0, t0, [(lo, lo.clone())], sym=a.sym, n_iter=a.iters,
                                  step_min=step_min_value(s)[0], step_min_auto=step_min_value(s)[1], res_start=8.0, n_local=s.n_local, box=a.box, half=half,
                                  solvent_mask="auto", grid_correct=s.grid_correct, ref_prior=_ref_denmod_prior(s),
                                  pad=s.pad or None, particle_scale=s.particle_scale, subpixel=s.subpixel,
                                  marginalize=s.marginalize, rescue_frac=s.rescue_frac, rescue_at=tuple(s.rescue_iters),
                                  rescue_shift=s.rescue_shift_a, rescue_res=s.rescue_res_a, rescue_topk=s.rescue_topk,
                                  **extra)
        sec = time.perf_counter() - t_start
        hist = ab.refine_particles.last_history
        row = dict(arm=name, n=len(A0), box=a.box, store=a.store, settings=st, seconds=round(sec, 1),
                   iter_seconds=[h.get("seconds") for h in hist], align_res=[h.get("align_res") for h in hist],
                   step=[h.get("step") for h in hist], res=float(ab.refine_particles.last_res_reported[0]),
                   profile=ab.refine_particles.last_profile)
        print("[speed] " + json.dumps(row, default=float), flush=True)
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(row, default=float) + "\n")
        del out


# --------------------------------------------------------------------------- kernels
def run_kernels(a):
    """Volume.insert and Volume.project timed with the torch paths (CELERIS_SPLAT=0) and splat.py's fused kernels, per
    image, at the boxes / pads / bands given; the largest difference between the two (relative to the largest value)."""
    from celeris import abinitio as ab, gpu
    dev = gpu.default()
    rows = []
    for spec in a.case:
        b, pad, kfrac, n, sym = (spec.split(":") + ["C1"])[:5]
        b, pad, kfrac, n = int(b), int(pad), float(kfrac), int(n)
        ops = ab.symmetry_ops(sym).to(dev) if sym != "C1" else None
        g = torch.Generator().manual_seed(0)
        A = ab.euler_to_matrix(torch.rand(n, generator=g) * 360, torch.rand(n, generator=g) * 180,
                               torch.rand(n, generator=g) * 360).to(dev)
        x = torch.randn(n, b, b // 2 + 1, dtype=torch.complex64, device=dev)
        w = torch.rand(n, b, b // 2 + 1, device=dev)
        kmax = kfrac * (b / 2 - 1)
        V = ab.Volume(b, dev, pad=pad, grid_correct=pad == 1)
        V.set_real(torch.randn(b, b, b, device=dev))
        V.projection_layout()
        keep = V.kr <= kmax
        row = dict(box=b, pad=pad, kmax=round(kmax, 1), n=n, sym=sym)
        out = {}
        for flag in ("0", "1"):
            os.environ["CELERIS_SPLAT"] = flag
            W = ab.Volume(b, dev, pad=pad, spectrum=False)
            W.insert(x[:8], w[:8], A[:8], kmax=kmax, ops=ops)          # warm-up (compilation)
            W.clear()
            gpu.synchronize(dev)
            t0 = time.perf_counter()
            for i in range(0, n, 256):
                W.insert(x[i:i + 256], w[i:i + 256], A[i:i + 256], kmax=kmax, ops=ops)
            gpu.synchronize(dev)
            ti = time.perf_counter() - t0
            V.project(A[:8], keep)
            gpu.synchronize(dev)
            t0 = time.perf_counter()
            P = []
            for i in range(0, n, 256):
                P.append(V.project(A[i:i + 256], keep))
            gpu.synchronize(dev)
            tp = time.perf_counter() - t0
            out[flag] = (W.acc.clone(), torch.cat(P))
            row[f"insert_ms_{'fused' if flag == '1' else 'torch'}"] = round(ti / n * 1e3, 4)
            row[f"project_ms_{'fused' if flag == '1' else 'torch'}"] = round(tp / n * 1e3, 4)
            del W, P
        # the local search's shape: 27 nearby orientations (1 deg grid) per particle (a kernel walking each
        # particle's 27 in one lane was no faster: 0.0055 vs 0.0056 ms at box 320)
        Rl = ab.local_rotations(1.0, 1)
        Rc = (ab.rotz(torch.arange(-1, 2, dtype=torch.float32))[:, None] @ Rl[None]).reshape(-1, 3, 3).to(dev)
        nl = max(1, n // 27)
        Al = Rc[None] @ A[:nl, None]
        os.environ["CELERIS_SPLAT"] = "1"
        for name, fn in (("project_local_ms_fused", lambda a_: V.project(a_.reshape(-1, 3, 3), keep)),):
            fn(Al[:4])
            gpu.synchronize(dev)
            t0 = time.perf_counter()
            for i in range(0, nl, 16):
                r_ = fn(Al[i:i + 16])
            gpu.synchronize(dev)
            row[name] = round((time.perf_counter() - t0) / (nl * 27) * 1e3, 4)
        row["insert_rel_diff"] = float((out["0"][0] - out["1"][0]).abs().max() / out["0"][0].abs().max())
        row["project_rel_diff"] = float((out["0"][1] - out["1"][1]).abs().max() / out["0"][1].abs().max())
        print("[kernels] " + json.dumps(row), flush=True)
        rows.append(row)
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(row) + "\n")
        del out, V, x, w
    os.environ.pop("CELERIS_SPLAT", None)


# --------------------------------------------------------------------------- real projects
def run_real(a):
    import celeris as cel
    from celeris import modelval
    import refine_presets_eval as rpe
    from refine_presets_eval import score, score_model, score_fixed
    prj = cel.open(a.project)
    st = prj.store
    rj = st.job(int(a.refine) if str(a.refine).isdigit() else a.refine)
    model = modelval.read_model(a.model) if a.model else None
    docked = None
    if model is not None:
        path = os.path.join(os.path.dirname(os.path.abspath(a.out)), f"docked_{os.path.basename(a.project)}_{rj.id}.cif")
        if os.path.exists(path):
            docked = modelval.read_model(path)
        else:
            if a.dock == "fit":
                import sieve_eval
                rpe.dock = sieve_eval.fit_dock
            h1, h2, apix = prj.job(rj.id).half_maps()
            docked = rpe.dock(model, 0.5 * (h1 + h2), apix, log=print)
            modelval.write_cif(path, docked)
    particles = a.particles or None
    for arm in a.arm:
        name, _, sets = arm.partition(":")
        rs = dict(kv(a.set), **kv(sets))
        env = {k[4:]: str(v) for k, v in rs.items() if k.startswith("env_")}
        rs = {k: v for k, v in rs.items() if not k.startswith("env_")}
        label = f"spd_{name}"
        have = st.jobs("Refine3D")
        have = have[(have["label"] == label) & (have["status"] == "finished")]
        if len(have):
            j = prj.job(int(have["id"].iloc[-1]))
        else:
            old = {k: os.environ.get(k) for k in env}
            os.environ.update(env)
            try:
                kw = dict(particles=int(particles) if particles else st.job(rj.params["particles"]).id)
                j = prj.run("Refine3D", poses=rj.id, sym=a.sym, label=label, inline=True, log=print, **kw, **rs)
            finally:
                for k, v in old.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
        row = dict(arm=name, settings=rs, env=env, **score(j, a.band))
        from celeris import abinitio as ab_
        row["profile"] = getattr(ab_.refine_particles, "last_profile", None) if not len(have) else None
        row["marg"] = [h.get("marginalization", {}).get("insertions") for h in j.summary.get("history", [])]
        sm = j.summary
        row["iter_seconds"] = [h.get("seconds") for h in sm.get("history", [])]
        row["align_res"] = [h.get("align_res") for h in sm.get("history", [])]
        row["step"] = [h.get("step") for h in sm.get("history", [])]
        row["pose_sd"] = [h.get("posterior_sd_steps") for h in sm.get("history", [])]
        row["change"] = [h.get("change_deg") for h in sm.get("history", [])]
        row["resolution_interp_a"] = sm.get("resolution_interp_a")
        if model is not None:
            score_model(j, row, model, a.band)
            score_fixed(j, row, docked, "", a.band)
        with open(a.out, "a") as f:
            f.write(json.dumps(row, default=float) + "\n")
        print("[speed] " + json.dumps({k: row.get(k) for k in (
            "arm", "job", "particles", "seconds", "fsc143_a", "resolution_interp_a", "fsc05_a", "half_band",
            "mm_fsc05_a", "mm_band", "fx_mmm_band", "iter_seconds")}, default=float), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synth")
    s.add_argument("--n", type=int, default=20000)
    s.add_argument("--copies", type=int, default=1)
    s.add_argument("--box", type=int, default=360)
    s.add_argument("--apix", type=float, default=0.939)
    s.add_argument("--diameter", type=float, default=195.0)
    s.add_argument("--sym", default="C3")
    s.add_argument("--iters", type=int, default=4)
    s.add_argument("--snr", type=float, default=0.05)
    s.add_argument("--store", default="host", choices=("gpu", "host", "disk"))
    s.add_argument("--spill", default=os.environ.get("TMPDIR", "/tmp"))
    s.add_argument("--set", default="")
    s.add_argument("--arm", action="append", default=[])
    s.add_argument("--out", default="")
    r = sub.add_parser("real")
    r.add_argument("--project", required=True)
    r.add_argument("--refine", required=True)
    r.add_argument("--particles", default="")
    r.add_argument("--sym", default="C1")
    r.add_argument("--model", default="")
    r.add_argument("--dock", default="align", choices=("align", "fit"))
    r.add_argument("--band", type=float, nargs=2, default=(3.5, 2.8))
    r.add_argument("--set", default="")
    r.add_argument("--arm", action="append", default=[])
    r.add_argument("--out", required=True)
    k = sub.add_parser("kernels")
    k.add_argument("--case", action="append", default=[], help="box:pad:kmax_fraction:n[:sym]")
    k.add_argument("--out", default="")
    a = ap.parse_args(argv)
    if a.cmd == "kernels":
        run_kernels(a)
    elif a.cmd == "synth":
        if not a.arm:
            a.arm = ["base:"]
        run_synth(a)
    else:
        run_real(a)


if __name__ == "__main__":
    main()
