# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""3D heterogeneity on data with known labels (records/benchmarks/heterogeneity.md): labelled synthetic
mixtures and EMPIAR-10076, Celeris Class3D / HeteroRefine against cryoSPARC (scripts/hetero_cs.py) and RELION
(`relion` writes the cluster bundle), every arm scored here the same way.

    hetero_bench.py maps MODEL.cif OUT                 the three state maps (box 128, 2.0 A/px) of PDB 6CVM's tetramer:
                                                       present (as deposited), hinged (chain A domain 5 turned 15 deg
                                                       about its freest axis), absent (chain A domain 5 removed)
    hetero_bench.py simulate MAPS OUT --mix m1 [--n 40000 --snr S --seed 0]
                                                       particles of a mixture: random poses, CTF per micrograph, B 50,
                                                       white noise at SNR S (variance ratio after CTF of the present
                                                       state over the box); particles.mrcs / .star (true poses, random
                                                       halves), truth.json (state per particle, the oracle's accuracy)
    hetero_bench.py e10076 META STACK OUT              EMPIAR-10076: the cryoDRGN filter's particles with a published
                                                       major class (0-4), the stack written at box 128 (Fourier crop of
                                                       320), a .cs with the published cryoSPARC poses
    hetero_bench.py celeris CASE ROOT ARM --seed s [--gpus 0]
                                                       ARM class3d | hetero: Celeris defaults, K = the case's states
    hetero_bench.py score CASE ARM SEED LABELS MAPS... --seconds T [--out ROW.json]
                                                       LABELS: .npy of a class per particle (the case star's order)
    hetero_bench.py collect DIR... --out RECORD.json   rows -> one record (per case and arm: seeds, mean, spread)
    hetero_bench.py relion CASE STAR REF OUT --seed s --mode align|noalign   RELION 4 Class3D command (GUI defaults)

Scores: adjusted Rand index of the classes vs the true states; classes matched one-to-one to states by the Hungarian
rule on the overlap; per state precision / recall of its class; each matched class map's FSC against its truth map
(synthetic: the state map; 10076: the reconstruction of that published class at the published poses), in a soft
mask of the union of the truth maps, the 0.5 crossing and the mean over 20 - 8 A / 8 - 5 A.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

BOX, APIX = 128, 2.0
HINGE_RES, HINGE_DEG = 736, 15.0
B_ENV = 50.0
KV, CS, Q0 = 300.0, 2.7, 0.07
PER_MIC = 200
MIXES = {                         # states, populations
    "m1": (("absent", "present"), (0.50, 0.50)),
    "m2": (("absent", "present"), (0.80, 0.20)),
    "m3": (("absent", "present"), (0.95, 0.05)),
    "m4": (("present", "hinged", "absent"), (0.60, 0.30, 0.10)),
    "m0": (("absent",), (1.00,)),             # null control: one state, classified with K 2
    "h1": (("present", "hinged"), (0.90, 0.10)),      # held out: made and scored only to confirm a fix
    "h2": (("absent", "present"), (0.95, 0.05)),
}
K_OF = {"m0": 2}                              # classes asked for (default: the number of states)
E10076_BOX = 128
E10076_DIAMETER = 280.0


# ------------------------------------------------------------------------------------------------------ maps
def _rotation(u, deg):
    u = np.asarray(u, float) / np.linalg.norm(u)
    th = math.radians(deg)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def _free_axis(xyz, move, piv, deg, n=400):
    """The axis through piv whose turn of the moving atoms by deg makes the fewest new contacts (< 3 A) with the
    rest of the particle (modelmorph_eval.Hinge's rule, here against the whole tetramer)."""
    from scipy.spatial import cKDTree
    tree = cKDTree(xyz[~move])
    dom = xyz[move] - piv
    k = np.arange(n) + 0.5
    phi, z = np.pi * (1 + 5 ** 0.5) * k, 1 - k / n
    axes = np.stack([np.sqrt(1 - z ** 2) * np.cos(phi), np.sqrt(1 - z ** 2) * np.sin(phi), z], 1)
    start = int(tree.query_ball_point(dom + piv, 3.0, return_length=True).sum())
    best = None
    for a in np.concatenate([axes, -axes]):
        cnt = sum(int(tree.query_ball_point(dom @ _rotation(a, d).T + piv, 3.0, return_length=True).sum()) - start
                  for d in (deg / 3, 2 * deg / 3, deg))
        mv_ = float(np.sqrt(((dom @ _rotation(a, deg).T - dom) ** 2).sum(1).mean()))
        key = (max(cnt, 0), -mv_)
        if best is None or key < best[0]:
            best = (key, a)
    return best[1], best[0][0]


def write_mrc(path, vol, apix):
    import mrcfile
    with mrcfile.new(path + ".tmp", overwrite=True) as f:
        f.set_data(np.ascontiguousarray(vol, np.float32))
        f.voxel_size = apix
    os.replace(path + ".tmp", path)


def read_mrc(path):
    import mrcfile
    with mrcfile.open(path, permissive=True) as f:
        return np.asarray(f.data, np.float32).copy(), float(f.voxel_size.x)


def cmd_maps(a):
    import torch
    from celeris import modelval as mv
    from celeris.modelgeom import WATER, resnum_int
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = mv.read_model(a.model)
    m = mv.subset(m, np.flatnonzero(~np.isin(m.resname.astype(str), WATER) & ~m.het))
    m = mv.moved(m, np.eye(3), (BOX // 2) * APIX - m.xyz.mean(0))
    num = resnum_int(m.resseq)
    chA = m.chain.astype(str) == "A"
    move = chA & (num > HINGE_RES)
    piv = m.xyz[np.flatnonzero(chA & (num == HINGE_RES) & (m.name.astype(str) == "CA"))[0]]
    axis, clashes = _free_axis(np.asarray(m.xyz, float), move, piv, HINGE_DEG)
    hinged = mv.subset(m, np.arange(len(m)))
    x = np.asarray(m.xyz, float).copy()
    x[move] = (x[move] - piv) @ _rotation(axis, HINGE_DEG).T + piv
    hinged.xyz = x
    absent = mv.subset(m, np.flatnonzero(~move))
    maps = {}
    for name, mod in (("present", m), ("hinged", hinged), ("absent", absent)):
        maps[name] = mv.model_map(mod, BOX, APIX, (0.0, 0.0, 0.0), dev=dev).float().cpu().numpy()
    s = float(maps["present"].std())
    for name, v in maps.items():
        write_mrc(os.path.join(a.out, f"{name}.mrc"), v / s, APIX)
    disp = np.sqrt(((x[move] - np.asarray(m.xyz, float)[move]) ** 2).sum(1))
    info = dict(box=BOX, apix=APIX, atoms=int(len(m)), moving_atoms=int(move.sum()),
                moving_mass_share=round(float(move.sum() / len(m)), 4), hinge_deg=HINGE_DEG,
                hinge_axis=[round(float(v), 4) for v in axis], new_contacts=int(clashes),
                domain_displacement_a=dict(mean=round(float(disp.mean()), 2), max=round(float(disp.max()), 2)))
    json.dump(info, open(os.path.join(a.out, "maps.json"), "w"), indent=1)
    print(json.dumps(info))


# ------------------------------------------------------------------------------------------------ simulate
def _star_lines(rows, apix, box):
    head = ("\n# version 30001\n\ndata_optics\n\nloop_\n_rlnOpticsGroup #1\n_rlnOpticsGroupName #2\n"
            "_rlnAmplitudeContrast #3\n_rlnSphericalAberration #4\n_rlnVoltage #5\n_rlnImagePixelSize #6\n"
            f"_rlnImageSize #7\n_rlnImageDimensionality #8\n1 opticsGroup1 {Q0} {CS} {KV} {apix:.5f} {box} 2\n\n"
            "\n# version 30001\n\ndata_particles\n\nloop_\n")
    cols = ("rlnImageName", "rlnMicrographName", "rlnCoordinateX", "rlnCoordinateY", "rlnDefocusU", "rlnDefocusV",
            "rlnDefocusAngle", "rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi", "rlnOriginXAngst", "rlnOriginYAngst",
            "rlnOpticsGroup", "rlnRandomSubset")
    head += "".join(f"_{c} #{i + 1}\n" for i, c in enumerate(cols))
    return head, rows


def cmd_simulate(a):
    import torch
    from celeris.abinitio import Volume, euler_to_matrix
    from celeris.engine import Optics, ctf_2d, freqs, TWO_PI
    states, frac = MIXES[a.mix]
    if a.states:
        states = tuple(a.states.split(","))
        frac = tuple(float(v) for v in a.frac.split(","))
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    rng = np.random.default_rng(a.seed)
    n = a.n
    vols = []
    for s in states:
        v, pa = read_mrc(os.path.join(a.maps, f"{s}.mrc"))
        assert v.shape == (BOX,) * 3 and abs(pa - APIX) < 1e-3
        V = Volume(BOX, dev)
        V.set_real(torch.as_tensor(v))
        vols.append(V)
    counts = np.round(np.asarray(frac) * n).astype(int)
    counts[0] += n - counts.sum()
    state = rng.permutation(np.repeat(np.arange(len(states)), counts))
    nmic = int(math.ceil(n / PER_MIC))
    mdu = rng.uniform(10000, 25000, nmic)
    mast = rng.uniform(0, 400, nmic)
    mang = rng.uniform(-180, 180, nmic)
    mic = np.arange(n) // PER_MIC
    du = (mdu[mic] + rng.normal(0, 100, n)).astype(np.float32)      # particle height in the ice
    dv = (du - mast[mic]).astype(np.float32)
    da = mang[mic].astype(np.float32)
    rot, psi = rng.uniform(-180, 180, n), rng.uniform(-180, 180, n)
    tilt = np.degrees(np.arccos(rng.uniform(-1, 1, n)))
    sh = rng.normal(0, 1.5 * APIX, (n, 2)).astype(np.float32)        # model shift t (A): particle = shift_t(A @ map)
    half = rng.permutation(np.arange(n) % 2)
    fy, fx = freqs(BOX, dev)
    box_a = BOX * APIX
    ph = TWO_PI / box_a
    opt = Optics(KV, CS, Q0)
    gen = torch.Generator(device=dev).manual_seed(int(a.seed) + 11)

    def images(j, which):
        A = euler_to_matrix(torch.tensor(rot[j]), torch.tensor(tilt[j]), torch.tensor(psi[j])).to(dev)
        p6 = torch.tensor(np.stack([du[j], dv[j], da[j], np.zeros(len(j)), np.full(len(j), B_ENV), np.ones(len(j))], 1),
                          device=dev, dtype=torch.float32)
        ctf = ctf_2d(p6, opt, fy, fx, box_a, bfactor=True)
        t = torch.tensor(sh[j], device=dev)
        e = torch.exp(-1j * ph * (fx[None, None, :] * t[:, 0, None, None] + fy[None, :, None] * t[:, 1, None, None]))
        out = []
        for k in which:
            out.append(torch.fft.irfft2(vols[k].project(A) * ctf * e, s=(BOX, BOX), norm="forward"))
        return out

    # the noise level: SNR of the present state (or the first state) over the box, after CTF, on 2,000 particles
    ref = states.index("present") if "present" in states else 0
    j0 = np.arange(min(2000, n))
    sig = float(images(j0, [ref])[0].std())
    sigma = sig / math.sqrt(a.snr)
    imgs = np.zeros((n, BOX, BOX), np.float32)
    K = len(states)
    hits_full = hits_band = 0
    conf = np.zeros((K, K), int)
    rr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (rr <= box_a / 8.0) & (rr >= 1)
    hw = torch.where(fx[None, :].expand_as(rr) == 0, 0.5, 1.0) * band
    logp = torch.log(torch.tensor(np.asarray(frac, np.float64), device=dev)).float()
    for i in range(0, n, 1000):
        j = np.arange(i, min(n, i + 1000))
        clean = torch.stack(images(j, range(K)), 1)                   # (b, K, BOX, BOX)
        st = torch.as_tensor(state[j], device=dev)
        x = clean[torch.arange(len(j), device=dev), st]
        x = x + torch.randn(x.shape, device=dev, generator=gen) * sigma
        imgs[j] = x.cpu().numpy()
        # the oracle: the true maps, poses, CTF and noise level; full band (real space) and to 8 A (Fourier)
        ll = -((x[:, None] - clean) ** 2).sum((-2, -1)) / (2 * sigma ** 2) + logp
        pred = ll.argmax(1)
        hits_full += int((pred == st).sum())
        X = torch.fft.rfft2(x)
        C = torch.fft.rfft2(clean)
        llb = -(hw * (X[:, None] - C).abs() ** 2).sum((-2, -1)) / (BOX * BOX * sigma ** 2) + logp
        pb = llb.argmax(1)
        hits_band += int((pb == st).sum())
        np.add.at(conf, (st.cpu().numpy(), pb.cpu().numpy()), 1)
    write_mrc(os.path.join(a.out, "particles.mrcs"), imgs, APIX)
    head, _ = _star_lines(None, APIX, BOX)
    with open(os.path.join(a.out, "particles.star"), "w") as fh:
        fh.write(head)
        for i in range(n):
            q = i % PER_MIC                     # picks 300 px (600 A) apart: no duplicates
            fh.write(f"{i + 1:06d}@particles.mrcs mic{mic[i]:04d}.mrc {200 + 300 * (q % 15)} {200 + 300 * (q // 15)} "
                     f"{du[i]:.1f} {dv[i]:.1f} {da[i]:.2f} {rot[i]:.4f} {tilt[i]:.4f} {psi[i]:.4f} "
                     f"{-sh[i, 0]:.4f} {-sh[i, 1]:.4f} 1 {half[i] + 1}\n")
    rec = dict(mix=a.mix, states=list(states), k=K_OF.get(a.mix, len(states)), populations=list(frac), counts=[int(c) for c in counts], n=n,
               snr=a.snr, seed=a.seed, box=BOX, apix=APIX, b_env=B_ENV, sigma=sigma,
               oracle_accuracy_full=round(hits_full / n, 4), oracle_accuracy_8a=round(hits_band / n, 4),
               oracle_recall_8a=[round(float(conf[k, k] / max(conf[k].sum(), 1)), 4) for k in range(K)])
    json.dump(rec, open(os.path.join(a.out, "truth.json"), "w"), indent=1)
    np.save(os.path.join(a.out, "state.npy"), state.astype(np.int16))
    print(json.dumps(rec))


# ------------------------------------------------------------------------------------------------- EMPIAR-10076
def _load_pkl(path):
    from hetero_real import load_pkl
    return np.asarray(load_pkl(path))


def cmd_e10076(a):
    """The particles of cryoDRGN's filter (87,327) that carry a published major class 0 - 4 (labels from the cryoDRGN
    deposit's published_labels_major), Fourier-cropped 320 -> 128 px; a .cs with their J33 poses and CTF."""
    import mrcfile
    os.makedirs(a.out, exist_ok=True)
    ind = np.sort(_load_pkl(os.path.join(a.meta, "filtered.ind.pkl")).astype(int))
    major = _load_pkl(os.path.join(a.meta, "published_labels_major.pkl")).astype(int)
    keep = ind[(major[ind] >= 0) & (major[ind] <= 4)]
    cs = np.load(os.path.join(a.meta, "cryosparc_P4_J33_004_particles.cs"))
    sub = cs[keep].copy()
    src = mrcfile.mmap(a.stack, mode="r", permissive=True)
    b0 = src.data.shape[-1]
    apix0 = float(sub["blob/psize_A"][0])
    b = E10076_BOX
    apix = apix0 * b0 / b
    out = os.path.join(a.out, "particles.mrcs")
    dst = mrcfile.new_mmap(out + ".tmp", shape=(len(keep), b, b), mrc_mode=2, overwrite=True)
    lo = (b0 - b) // 2
    t0 = time.time()
    order = sub["blob/idx"].astype(int)
    for i in range(0, len(keep), 2000):
        j = order[i:i + 2000]
        x = np.asarray(src.data[j], np.float32)
        F = np.fft.fftshift(np.fft.fft2(x), axes=(-2, -1))[:, lo:lo + b, lo:lo + b]
        dst.data[i:i + len(j)] = np.fft.ifft2(np.fft.ifftshift(F, axes=(-2, -1))).real * (b / b0) ** 2
        print(f"{i + len(j)} / {len(keep)} {time.time() - t0:.0f} s", flush=True)
    dst.voxel_size = apix
    dst.close()
    os.replace(out + ".tmp", out)
    sub["blob/path"] = np.array(["particles.mrcs"] * len(sub), dtype=sub["blob/path"].dtype)
    sub["blob/idx"] = np.arange(len(sub), dtype=sub["blob/idx"].dtype)
    sub["blob/shape"] = np.array([[b, b]] * len(sub), dtype=sub["blob/shape"].dtype)
    sub["blob/psize_A"] = apix
    sc = float(sub["alignments3D/psize_A"][0]) / apix          # shifts are in pixels of alignments3D/psize_A
    sub["alignments3D/shift"] = sub["alignments3D/shift"] * sc
    sub["alignments3D/psize_A"] = apix
    with open(os.path.join(a.out, "particles.cs"), "wb") as f:
        np.save(f, sub)
    np.save(os.path.join(a.out, "state.npy"), major[keep].astype(np.int16))
    cnt = np.bincount(major[keep], minlength=5)
    rec = dict(case="e10076", source="EMPIAR-10076 (cryoDRGN filter, published major classes 0-4)", n=int(len(keep)),
               counts=[int(c) for c in cnt], populations=[round(float(c / cnt.sum()), 4) for c in cnt],
               states=[f"major_{k}" for k in range(5)], box=b, apix=round(apix, 4), box_from=int(b0))
    json.dump(rec, open(os.path.join(a.out, "truth.json"), "w"), indent=1)
    print(json.dumps(rec))


def cmd_labelmaps(a):
    """The reference map of each labelled state (e10076): its particles' rows of the case star imported alone and
    reconstructed at their poses (Celeris Reconstruct, C1, unmasked map) -> CASE/<state>.mrc."""
    import glob
    import shutil
    import celeris as cel
    from celeris.star import read_star, write_star
    tr = _case(a.case)
    truth = np.load(os.path.join(a.case, "state.npy")).astype(int)
    blocks = read_star(os.path.join(a.case, "particles.star"))
    p = blocks["particles"]
    sl = np.array([int(str(s).split("@")[0]) - 1 for s in p["rlnImageName"]])
    prj = cel.open(a.root, create=True)
    for k, name in enumerate(tr["states"]):
        sub = os.path.join(a.case, f"labelmap_{name}.star")
        write_star(sub, dict(blocks, particles=p[truth[sl] == k].reset_index(drop=True)))
        imp = prj.run("ImportParticles", path=sub, invert="no", particle_a=a.diameter, label=f"lab_{name}", log=False,
                      inline=True)
        rc = prj.run("Reconstruct", particles=imp, gpus=a.gpus, label=f"lab_{name}_map", log=False, inline=True)
        hit = sorted(glob.glob(os.path.join(prj.root, "jobs", rc.name, "maps", "j*_map_nomask.mrc")))
        shutil.copy(hit[0], os.path.join(a.case, f"{name}.mrc"))
        print(name, int((truth == k).sum()), rc.status, (rc.summary or {}).get("resolution_a"))


# ------------------------------------------------------------------------------------------------ Celeris arms
def _case(path):
    return json.load(open(os.path.join(path, "truth.json")))


def cmd_celeris(a):
    """Import (once), Reconstruct at the given poses (once: the consensus map and the poses job), then the arm."""
    import celeris as cel
    tr = _case(a.case)
    K = tr.get("k", len(tr["states"]))
    prj = cel.open(a.root, create=True)

    def find(label, typ):
        for _, row in prj.jobs(type=typ).iterrows():
            if row.get("label") == label and row.get("status") == "finished":
                return prj.job(int(row["id"]))
        return None
    imp = find("hb_import", "ImportParticles")
    if imp is None:
        star = os.path.join(a.case, "particles.cs" if os.path.exists(os.path.join(a.case, "particles.cs"))
                            else "particles.star")
        kw = dict(project_dir=a.case) if star.endswith(".cs") else {}
        imp = prj.run("ImportParticles", path=star, invert="no", particle_a=a.diameter, label="hb_import", log=False,
                      inline=True, **kw)
        assert imp.status == "finished", imp.status
    rc = find("hb_consensus", "Reconstruct")
    if rc is None:
        rc = prj.run("Reconstruct", particles=imp, gpus=a.gpus, label="hb_consensus", log=False, inline=True)
        assert rc.status == "finished", rc.status
    t0 = time.time()
    if a.arm == "class3d":
        extra = json.loads(a.extra)
        pl = extra.pop("poses_label", None)          # (a diagnosis: the poses of the job labelled so, e.g. a HeteroRefine)
        pj = rc if pl is None else prj.job(max(int(row["id"]) for _, row in prj.jobs().iterrows()      # (the latest)
                                               if row.get("label") == pl and row.get("status") == "finished"))
        K_ = int(extra.pop("n_classes", K))           # (a diagnosis: more classes than the case's states)
        r = prj.run("Class3D", particles=imp, poses=pj, n_classes=K_, seed=a.seed, gpus=a.gpus,
                    label=f"hb_class3d{a.tag}_s{a.seed}", log=False, inline=True, **extra)
    elif a.arm == "hetero":
        extra = json.loads(a.extra)
        refs = extra.pop("references", None) or "initialmodel"   # (K different maps: HeteroRefine refuses one map K
        #                                                            times; a diagnosis: another job's)
        poses = extra.pop("poses", None)              # "none": no poses (every particle searched); "im": the
        im = None                                     # InitialModel's of references "initialmodel"; default: the consensus
        if isinstance(refs, str) and refs.startswith("label:"):        # "label:L" = the classes of the job labelled L
            src = next(int(row["id"]) for _, row in prj.jobs().iterrows() if row.get("label") == refs[6:])
            refs = [f"{src}:{k + 1}" for k in range(K)]
        elif isinstance(refs, str) and refs.startswith("files:"):      # "files:a,b" = the case's maps a.mrc, b.mrc
            ids = []
            for nm in refs[6:].split(","):
                j_ = find(f"hb_ref_{nm}", "ImportMap")
                if j_ is None:
                    j_ = prj.run("ImportMap", path=os.path.join(a.case, f"{nm}.mrc"), label=f"hb_ref_{nm}", log=False,
                                 inline=True)
                    assert j_.status == "finished", j_.status
                ids.append(str(j_.id))
            refs = ids
        elif isinstance(refs, str) and refs.startswith("initialmodel"):  # "initialmodel[:seed]": K ab initio models of
            ims = int(refs.partition(":")[2] or 0)                       # these particles (made once), one per class
            im = find(f"hb_im{K}_s{ims}", "InitialModel")
            if im is None:
                im = prj.run("InitialModel", class2d=imp, n_models=K, seed=ims, gpus=a.gpus,
                             label=f"hb_im{K}_s{ims}", log=False, inline=True)
                assert im.status == "finished", im.status
            refs = [f"{im.id}:{k + 1}" for k in range(K)]
        pj_ = rc if poses is None else "none" if poses == "none" else im if poses == "im" else poses
        r = prj.run("HeteroRefine", particles=imp, poses=pj_, references=refs, seed=a.seed, gpus=a.gpus,
                    label=f"hb_hetero{a.tag}_s{a.seed}", log=False, inline=True, **extra)
    else:
        raise SystemExit(f"unknown arm {a.arm}")
    wall = time.time() - t0
    print(r.name, r.status, f"{wall:.0f} s", flush=True)
    if r.status != "finished":
        raise SystemExit(1)
    os.makedirs(a.out, exist_ok=True)
    t = r.particles()
    n = tr["n"]
    lab = np.full(n, -1, np.int64)
    idx = np.array([int(str(s).split("@")[0]) - 1 for s in t["image"]])
    col = "cls" if "cls" in t else "class"
    lab[idx] = np.asarray(t[col], np.int64)
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, "labels.npy"), lab)
    import glob
    import shutil
    maps = []
    for k in range(K):                       # the unmasked class map (every program's class maps are scored unmasked),
        hit = sorted(glob.glob(os.path.join(prj.root, "jobs", r.name, "maps", f"j*_class{k + 1:02d}_map_nomask.mrc")))
        if hit:                              # copied next to the labels (scored on another machine too)
            shutil.copy(hit[0], os.path.join(a.out, f"class{k + 1:02d}.mrc"))
        maps.append(f"class{k + 1:02d}.mrc" if hit else "")
    summ = r.summary or {}
    json.dump(dict(job=r.name, wall_s=round(wall, 1), seconds=summ.get("seconds"), maps=maps,
                   reproducibility=summ.get("reproducibility")), open(os.path.join(a.out, "run.json"), "w"),
              indent=1, default=str)


# ------------------------------------------------------------------------------------------------------ scoring
def ari(a, b):
    from scipy.special import comb
    a = np.unique(a, return_inverse=True)[1]
    b = np.unique(b, return_inverse=True)[1]
    ct = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(ct, (a, b), 1)
    s = comb(ct, 2).sum()
    sa, sb = comb(ct.sum(1), 2).sum(), comb(ct.sum(0), 2).sum()
    e = sa * sb / comb(len(a), 2)
    return float((s - e) / (0.5 * (sa + sb) - e))


def match(truth, lab, K):
    """Classes matched one-to-one to states (Hungarian on the overlap); per state its class, precision, recall."""
    from scipy.optimize import linear_sum_assignment
    C = max(K, int(lab.max()) + 1)
    ct = np.zeros((K, C), int)
    ok = lab >= 0
    np.add.at(ct, (truth[ok], lab[ok]), 1)
    r, c = linear_sum_assignment(-ct)
    out = []
    for k in range(K):
        j = int(c[list(r).index(k)])
        tp = ct[k, j]
        out.append(dict(state=k, cls=j, size=int(ct[:, j].sum()), true=int(ct[k].sum()),
                        precision=round(float(tp / max(ct[:, j].sum(), 1)), 4),
                        recall=round(float(tp / max(ct[k].sum(), 1)), 4)))
    return out, ct


def fsc_curve(a, b, mask, apix):
    import torch
    A = torch.fft.rfftn(torch.as_tensor(a * mask))
    B = torch.fft.rfftn(torch.as_tensor(b * mask))
    n = a.shape[0]
    kz = torch.fft.fftfreq(n) * n
    kx = torch.arange(n // 2 + 1).float()
    r = torch.sqrt(kz[:, None, None] ** 2 + kz[None, :, None] ** 2 + kx[None, None, :] ** 2)
    sh = torch.round(r).long().clamp_max(n // 2 + 1)
    w = torch.where(kx[None, None, :].expand_as(r) == 0, 0.5, 1.0)
    num = torch.zeros(n // 2 + 2, dtype=torch.float64).index_add_(0, sh.flatten(), (w * (A * B.conj()).real).flatten().double())
    p1 = torch.zeros(n // 2 + 2, dtype=torch.float64).index_add_(0, sh.flatten(), (w * A.abs() ** 2).flatten().double())
    p2 = torch.zeros(n // 2 + 2, dtype=torch.float64).index_add_(0, sh.flatten(), (w * B.abs() ** 2).flatten().double())
    f = (num / (p1.sqrt() * p2.sqrt()).clamp_min(1e-30)).numpy()[: n // 2 + 1]
    res = np.r_[np.inf, n * apix / np.arange(1, n // 2 + 1)]
    return f, res


def _mask(maps, apix):
    """Soft mask: union of the truth maps above 10 % of the present map's peak... dilated 6 A, cosine edge 6 A."""
    from scipy import ndimage
    u = np.max(np.stack([m / np.abs(m).max() for m in maps]), 0)
    core = ndimage.gaussian_filter(u, 3.0 / apix) > 0.05
    d = ndimage.distance_transform_edt(~core) * apix
    return np.where(d <= 6, 1.0, np.where(d <= 12, 0.5 + 0.5 * np.cos(np.pi * (d - 6) / 6), 0.0)).astype(np.float32)


def _fit_box(v, apix, box, apix_t):
    """A class map onto the truth grid (same box and pixel expected; else Fourier crop / pad by the pixel ratio)."""
    if v.shape[0] == box and abs(apix - apix_t) < 1e-3:
        return v
    import torch
    from celeris.class3d import rebox
    n_t = int(round(v.shape[0] * apix / apix_t))
    w = rebox(torch.as_tensor(v), n_t, "cpu", values=True).numpy()
    if n_t != box:
        o = (n_t - box) // 2
        w = w[o:o + box, o:o + box, o:o + box] if n_t > box else np.pad(w, (((box - n_t) // 2,) * 2,) * 3)
    return w


def cmd_score(a):
    tr = _case(a.case)
    truth = np.load(os.path.join(a.case, "state.npy")).astype(int)
    K = len(tr["states"])
    if os.path.isdir(a.labels):              # an arm's output folder: labels.npy + run.json (maps, seconds)
        run = json.load(open(os.path.join(a.labels, "run.json")))
        a.maps = a.maps or [m if not m or os.path.isabs(m) or os.path.exists(m) else os.path.join(a.labels, m)
                            for m in run.get("maps", [])]
        a.seconds = a.seconds if a.seconds is not None else run.get("seconds")
        a.labels = os.path.join(a.labels, "labels.npy")
    lab = np.load(a.labels).astype(int)
    assert len(lab) == len(truth), (len(lab), len(truth))
    m, ct = match(truth, lab, K)
    ok = lab >= 0
    row = dict(case=tr.get("mix", tr.get("case")), arm=a.arm, seed=a.seed, n=int(len(truth)), assigned=int(ok.sum()),
               ari=round(ari(truth[ok], lab[ok]), 4), states=m, class_sizes=[int(v) for v in np.bincount(lab[ok])],
               seconds=a.seconds, hardware=a.hardware)
    if a.maps and all(os.path.exists(os.path.join(a.truth_maps or a.case, f"{s}.mrc")) for s in tr["states"]):
        tmaps = [read_mrc(os.path.join(a.truth_maps or a.case, f"{s}.mrc")) for s in tr["states"]]
        apix_t = tmaps[0][1]
        box = tmaps[0][0].shape[0]
        mask = _mask([t[0] for t in tmaps], apix_t)
        for s in m:
            p = a.maps[s["cls"]] if s["cls"] < len(a.maps) else ""
            if not p or not os.path.exists(p):
                continue
            v, ap = read_mrc(p)
            v = _fit_box(v, ap, box, apix_t)
            f, res = fsc_curve(v, tmaps[s["state"]][0], mask, apix_t)
            i5 = next((i for i in range(1, len(f)) if f[i] < 0.5), len(f) - 1)
            s["fsc_truth_0.5_a"] = round(float(res[max(i5 - 1, 1)]), 2)
            s["fsc_truth_20_8"] = round(float(f[(res <= 20) & (res >= 8)].mean()), 4)
            s["fsc_truth_8_5"] = round(float(f[(res < 8) & (res >= 5)].mean()), 4)
    print(json.dumps(row))
    if a.out:
        json.dump(row, open(a.out, "w"), indent=1)


def cmd_checkmap(a):
    """A program's reconstruction at the case's poses against the population-weighted mean of the truth maps: the
    import's conventions (poses, shifts, CTF, contrast) are right when the FSC is high and the correlation positive."""
    tr = _case(a.case)
    tm = [read_mrc(os.path.join(a.truth_maps or a.case, f"{s}.mrc"))[0] for s in tr["states"]]
    mean = sum(w * m for w, m in zip(tr["populations"], tm))
    v, ap = read_mrc(a.map)
    v = _fit_box(v, ap, mean.shape[0], read_mrc(os.path.join(a.truth_maps or a.case, f"{tr['states'][0]}.mrc"))[1])
    mask = _mask(tm, APIX if not a.truth_maps else ap)
    f, res = fsc_curve(v, mean, mask, ap)
    cc = float(np.corrcoef((v * mask).ravel(), (mean * mask).ravel())[0, 1])
    out = dict(map=os.path.basename(a.map), cc=round(cc, 4), fsc_20_8=round(float(f[(res <= 20) & (res >= 8)].mean()), 4),
               fsc_8_5=round(float(f[(res < 8) & (res >= 5)].mean()), 4))
    print(json.dumps(out))


def cmd_collect(a):
    from public_record import public_arguments
    rows = []
    for d in a.dirs:
        for root, _, files in os.walk(d):
            for f in files:
                if f == "score.json":
                    rows.append(json.load(open(os.path.join(root, f))))
    groups = {}
    for r in rows:
        groups.setdefault((r["case"], r["arm"]), []).append(r)
    summary = []
    for (case, arm), rs in sorted(groups.items()):
        v = np.array([r["ari"] for r in rs])
        K = len(rs[0]["states"])
        minority = min(range(K), key=lambda k: rs[0]["states"][k]["true"])
        rec = np.array([r["states"][minority]["recall"] for r in rs])
        pre = np.array([r["states"][minority]["precision"] for r in rs])
        fs = [r["states"][minority].get("fsc_truth_8_5") for r in rs]
        summary.append(dict(case=case, arm=arm, seeds=sorted(r["seed"] for r in rs), ari_mean=round(float(v.mean()), 4),
                            ari_min=round(float(v.min()), 4), ari_max=round(float(v.max()), 4),
                            ari_spread=round(float(v.max() - v.min()), 4), minority_state=minority,
                            minority_recall_mean=round(float(rec.mean()), 4),
                            minority_precision_mean=round(float(pre.mean()), 4),
                            minority_fsc_8_5_mean=round(float(np.mean([x for x in fs if x is not None])), 4)
                            if any(x is not None for x in fs) else None,
                            seconds_mean=round(float(np.mean([r["seconds"] or 0 for r in rs])), 1)))
    verdicts = []
    ext = ("R-align", "R-noalign", "S-hetero", "S-class3d")
    fixed = ("R-noalign", "S-class3d")
    by = {(s["case"], s["arm"]): s for s in summary}
    for case in sorted({s["case"] for s in summary}):
        for arm in sorted(x["arm"] for x in summary if x["case"] == case and x["arm"].startswith("C-")):
            me = by[(case, arm)]
            for metric, key, rng in (("ari", "ari_mean", "ari_spread"), ("minority_recall", "minority_recall_mean", None)):
                if metric == "minority_recall" and case in ("m1", "m0"):
                    continue
                for scope, pool in (("all", ext), ("same_kind", fixed if arm in ("C-class3d",) or "class3d" in arm
                                                    else tuple(x for x in ext if x not in fixed))):
                    cands = [by[(case, x)] for x in pool if (case, x) in by]
                    if not cands:
                        continue
                    best = max(cands, key=lambda x: x[key])

                    def spread_of(x):
                        if rng:
                            return x[rng]
                        vals = [r["states"][x["minority_state"]]["recall"] for r in rows if r["case"] == case and r["arm"] == x["arm"]]
                        return max(vals) - min(vals)
                    sp = max(spread_of(me), spread_of(best))
                    d = me[key] - best[key]
                    verdicts.append(dict(case=case, arm=arm, metric=metric, scope=scope, best=best["arm"],
                                         celeris=me[key], external=best[key], diff=round(d, 4), spread=round(sp, 4),
                                         verdict="behind" if d < -sp else ("ahead" if d > sp else "level")))
    rec = dict(arguments=public_arguments(dict(dirs=a.dirs)), rows=sorted(rows, key=lambda r: (r["case"], r["arm"], r["seed"])),
               summary=summary, verdicts=verdicts)
    json.dump(rec, open(a.out, "w"), indent=1)
    for s in summary:
        print(f"{s['case']:7s} {s['arm']:22s} ARI {s['ari_mean']:.3f} [{s['ari_min']:.3f}, {s['ari_max']:.3f}] "
              f"minority R {s['minority_recall_mean']:.3f} P {s['minority_precision_mean']:.3f} "
              f"FSC8-5 {s['minority_fsc_8_5_mean']} {s['seconds_mean']} s")
    for v in verdicts:
        print(f"{v['case']:7s} {v['arm']:10s} {v['metric']:16s} {v['scope']:9s} vs {v['best']:10s} {v['celeris']:.3f} - "
              f"{v['external']:.3f} = {v['diff']:+.3f} (spread {v['spread']:.3f}) {v['verdict']}")


# ------------------------------------------------------------------------------------------------------- RELION
def cmd_relion(a):
    """RELION 4 Class3D as its GUI's defaults run it: T 4, 25 iterations, initial low-pass 60 A, reference not on
    the absolute grey scale (first iteration CC), 7.5 deg sampling, offsets 5 px / step 1 px, flatten solvent, zero
    mask; noalign: --skip_align at the input poses. Run in the star's folder (RELION reads image names relative to
    the working directory)."""
    tr = _case(a.case)
    K = tr.get("k", len(tr["states"]))
    d = a.diameter or (E10076_DIAMETER if tr.get("case") == "e10076" else 230.0)
    cmd = (f"relion_refine --o {a.out}/run --i {a.star} --ref {a.ref} --firstiter_cc --ini_high 60 "
           f"--dont_combine_weights_via_disc --pool 30 --pad 2 --ctf --iter 25 --tau2_fudge 4 "
           f"--particle_diameter {d:.0f} --K {K} --flatten_solvent --zero_mask --oversampling 1 --sym C1 --norm --scale "
           f"--random_seed {a.seed + 1} --j 6")
    if a.mode == "noalign":
        cmd += " --skip_align"                  # (RELION runs no accelerator without alignment: CPU threads)
    else:
        cmd += " --healpix_order 2 --offset_range 5 --offset_step 2 --gpu \"\""
    print(cmd)


def cmd_relion_labels(a):
    """A finished RELION Class3D folder (run_itNNN_*; the last iteration) -> labels.npy (rlnClassNumber - 1 per particle,
    by its image's slice) + run.json (class maps, seconds from the bundle's time.json)."""
    import glob
    import re
    from celeris.star import read_star
    tr = _case(a.case)
    data = sorted(glob.glob(os.path.join(a.run, "run_it*_data.star")))[-1]
    it = re.search(r"run_it(\d+)_data", data).group(1)
    p = read_star(data)["particles"]
    idx = np.array([int(str(s).split("@")[0]) - 1 for s in p["rlnImageName"]])
    lab = np.full(int(tr["n"]), -1, np.int64)
    lab[idx] = p["rlnClassNumber"].to_numpy(int) - 1
    K = tr.get("k", len(tr["states"]))
    maps = [os.path.join(a.run, f"run_it{it}_class{k + 1:03d}.mrc") for k in range(K)]
    tj = json.load(open(os.path.join(a.run, "time.json")))
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, "labels.npy"), lab)
    json.dump(dict(iteration=int(it), seconds=tj["seconds"], gpu=tj.get("gpu"), maps=maps),
              open(os.path.join(a.out, "run.json"), "w"), indent=1)
    print(a.run, "iteration", it, np.bincount(lab[lab >= 0], minlength=K))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("maps"); p.add_argument("model"); p.add_argument("out")
    p = sub.add_parser("simulate"); p.add_argument("maps"); p.add_argument("out"); p.add_argument("--mix", required=True)
    p.add_argument("--n", type=int, default=40000); p.add_argument("--snr", type=float, required=True)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--states", default=""); p.add_argument("--frac", default="")
    p = sub.add_parser("e10076"); p.add_argument("meta"); p.add_argument("stack"); p.add_argument("out")
    p = sub.add_parser("celeris"); p.add_argument("case"); p.add_argument("root"); p.add_argument("arm")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--gpus", default="auto")
    p.add_argument("--diameter", type=float, default=0.0); p.add_argument("--out", required=True)
    p.add_argument("--extra", default="{}"); p.add_argument("--tag", default="")
    p = sub.add_parser("labelmaps"); p.add_argument("case"); p.add_argument("root")
    p.add_argument("--diameter", type=float, default=280.0); p.add_argument("--gpus", default="0")
    p = sub.add_parser("score"); p.add_argument("case"); p.add_argument("arm"); p.add_argument("seed", type=int)
    p.add_argument("labels"); p.add_argument("maps", nargs="*"); p.add_argument("--seconds", type=float, default=None)
    p.add_argument("--hardware", default=""); p.add_argument("--truth-maps", default=""); p.add_argument("--out", default="")
    p = sub.add_parser("relion_labels"); p.add_argument("case"); p.add_argument("run"); p.add_argument("--out", required=True)
    p = sub.add_parser("checkmap"); p.add_argument("case"); p.add_argument("map"); p.add_argument("--truth-maps", default="")
    p = sub.add_parser("collect"); p.add_argument("dirs", nargs="+"); p.add_argument("--out", required=True)
    p = sub.add_parser("relion"); p.add_argument("case"); p.add_argument("star"); p.add_argument("ref"); p.add_argument("out")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--mode", default="align"); p.add_argument("--diameter", type=float, default=0.0)
    a = ap.parse_args(argv)
    dict(maps=cmd_maps, simulate=cmd_simulate, e10076=cmd_e10076, celeris=cmd_celeris, labelmaps=cmd_labelmaps, score=cmd_score,
         collect=cmd_collect, checkmap=cmd_checkmap, relion_labels=cmd_relion_labels, relion=cmd_relion)[a.cmd](a)


if __name__ == "__main__":
    main()
