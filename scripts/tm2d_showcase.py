# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""2D template matching (TemplateMatch) on public single-particle data sets, measured against published processing and
against Leopard-EM on the same GPU (records/benchmarks/tm2d-spa-showcase.md).

Subcommands (each prints what it ran; the job chain resumes from a state file beside the project):

  chain    Celeris from movies to a validated map, default settings throughout:
           Import -> MotionCtf -> ModelMap (template from a model without the ligand) -> TemplateMatch -> Extract ->
           Reconstruct at the TemplateMatch poses -> Refine3D from those poses -> DensityModify; then FitModel of the
           deposited model (with its ligand) into the Refine3D map, ModelValidate (map-model FSC), Sharpen, and
           LigandReport on our maps and on the deposited map (ImportMap with its half maps, Celeris's own Sharpen),
           unsharpened and sharpened. --omit adds a second TemplateMatch with omit_sphere at the ligand site (the
           baited reconstruction check of tm2d.baited_check).
             python scripts/tm2d_showcase.py chain --project P --movies 'DIR/*/Data/*_Fractions.tif' --apix 0.68 \
                 --dose 65.53 --template-model protein_only.pdb --full-model deposited.pdb --sym D2 --gpus 1 \
                 --deposited-map emd.map --deposited-half1 h1.map --deposited-half2 h2.map --omit X,Y,Z,R
  leopard-prep   (Celeris env) inputs for Leopard-EM from a TemplateMatch job: each micrograph Fourier-cropped to the
           TemplateMatch working grid exactly as tm2d.whiten crops it, the job's own template.mrc, one YAML per
           micrograph with the job's angular steps, defocus planes and symmetry and the micrograph's CTF fit.
  leopard-run    (Leopard-EM env: imports only leopard_em / torch) match_template on one YAML, timed; peaks to CSV.
           --probe THETA PSI runs the same search at coarse steps (throughput probe for the batch size).
  compare  (Celeris env) Celeris picks vs Leopard-EM peaks per micrograph at one false-alarm threshold: recall of
           Leopard-EM's peaks by the Celeris picks (one-to-one within --radius A), z agreement of matched pairs.
  gpu-hold (Celeris env) run a command (Leopard-EM) holding one GPU in the Celeris ledger: gpu-hold 1 label -- cmd ...
  record   (Celeris env) the numbers of the named jobs into one JSON (paths through scripts/public_record).

Only Celeris defaults are used unless a setting is named on the command line; every choice is listed in the record.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------------------------------------------ chain
def _state(path):
    return json.load(open(path)) if os.path.exists(path) else {}


def _step(prj, st, path, name, fn):
    """Run fn() once: the job number is kept in the state file, a finished job is reused."""
    if name in st:
        r = prj.job(int(st[name]))
        if r.status == "finished":
            print(f"[{name}] job {r.id} ({r.name}) reused")
            return r
    t0 = time.time()
    r = fn()
    st[name] = int(r.id)
    json.dump(st, open(path, "w"), indent=1)
    print(f"[{name}] job {r.id} ({r.name}) {r.status} in {time.time() - t0:.0f} s")
    return r


def _avg_halves(h1, h2, out):
    import mrcfile
    import numpy as np
    with mrcfile.open(h1) as a, mrcfile.open(h2) as b:
        v = 0.5 * (a.data.astype(np.float32) + b.data.astype(np.float32))
        vs, org = a.voxel_size, a.header.origin
    with mrcfile.new(out, overwrite=True) as m:
        m.set_data(v)
        m.voxel_size = vs
        m.header.origin = org
    return out


def chain(a):
    import celeris as cel
    prj = cel.open(a.project, create=True)
    sp = a.state or a.project.rstrip("/") + ".steps.json"
    st = _state(sp)
    g = dict(gpus=a.gpus)
    mv = _step(prj, st, sp, "import", lambda: prj.import_movies(movies=a.movies, label="movies"))
    mc_kw = dict(apix=a.apix, dose_total=a.dose, **g)
    if a.gain:
        mc_kw["gain"] = a.gain
    if a.bin != 1:
        mc_kw["bin"] = a.bin
    mc = _step(prj, st, sp, "motionctf", lambda: prj.motion_ctf(movies=mv, **mc_kw))
    tmpl = _step(prj, st, sp, "template", lambda: prj.model_map(
        model=a.template_model, resolution_a=a.template_res, apix=a.template_apix, sym=a.sym, gpus=a.gpus,
        label="template_omit_ligand"))
    tm = _step(prj, st, sp, "templatematch", lambda: prj.template_match(
        micrographs=mc, template=tmpl, sym=a.sym, label="tm_default", **g))
    if a.omit:
        x, y, z, r = (float(v) for v in a.omit.split(","))
        _step(prj, st, sp, "templatematch_omit", lambda: prj.template_match(
            micrographs=mc, template=tmpl, sym=a.sym, omit_sphere=[x, y, z, r], label="tm_omit_ligand_site", **g))
    if a.stop_after == "templatematch":
        return
    ex = _step(prj, st, sp, "extract", lambda: prj.extract(picks=tm, label="tm_picks", **g))
    _step(prj, st, sp, "reconstruct", lambda: prj.reconstruct(particles=ex, poses=tm, sym=a.sym, label="at_tm_poses",
                                                              **g))
    ref = _step(prj, st, sp, "refine3d", lambda: prj.refine3d(particles=ex, poses=tm, sym=a.sym, label="from_tm_poses",
                                                              **g))
    _step(prj, st, sp, "densitymodify", lambda: prj.density_modify(maps=ref, **g))
    if not a.full_model:
        return
    fit = _step(prj, st, sp, "fitmodel", lambda: prj.fit_model(map=ref, model=a.full_model, label="deposited", **g))
    _step(prj, st, sp, "modelvalidate", lambda: prj.model_validate(map=ref, model_job=fit, label="deposited", **g))
    shp = _step(prj, st, sp, "sharpen", lambda: prj.sharpen(refine=ref, **g))
    fitted = _fitted_model(prj, fit)
    for sh in (False, True):
        _step(prj, st, sp, f"ligands_ours{'_sharp' if sh else ''}", lambda: prj.ligand_report(
            map=shp, model=fitted, use_sharpened=sh, label="ours_sharp" if sh else "ours", **g))
    if a.deposited_map:
        kw = dict(path=a.deposited_map, sym=a.sym)
        if a.deposited_half1:
            kw.update(half1=a.deposited_half1, half2=a.deposited_half2)
        imp = _step(prj, st, sp, "deposited", lambda: prj.import_map(label="deposited", **kw))
        # the deposited model sits in the cropped primary map's frame; the full-box map and its half maps carry no
        # offset to it, so the model is placed by the same FitModel as for our map
        fitd = _step(prj, st, sp, "fitmodel_deposited", lambda: prj.fit_model(
            map=imp, model=a.full_model, label="deposited_in_deposited", **g))
        _step(prj, st, sp, "modelvalidate_deposited", lambda: prj.model_validate(
            map=imp, model_job=fitd, label="deposited_map", **g))
        fitted_d = _fitted_model(prj, fitd)
        if a.deposited_half1:
            dsh = _step(prj, st, sp, "sharpen_deposited", lambda: prj.sharpen(refine=imp, **g))
            for sh in (False, True):
                _step(prj, st, sp, f"ligands_deposited{'_sharp' if sh else ''}", lambda: prj.ligand_report(
                    map=dsh, model=fitted_d, use_sharpened=sh, label="dep_sharp" if sh else "dep", **g))
        else:
            _step(prj, st, sp, "ligands_deposited", lambda: prj.ligand_report(
                map=imp, model=fitted_d, label="dep", **g))


def _fitted_model(prj, fit):
    root = os.path.join(prj.root, "jobs", fit.name)
    for pat in ("**/*fitted*.cif", "**/*fitted*.pdb", "**/*.cif", "**/*.pdb"):
        f = sorted(glob.glob(os.path.join(root, pat), recursive=True))
        if f:
            return f[0]
    raise FileNotFoundError(f"no fitted model in {fit.name}")


# ------------------------------------------------------------------------------------------------ Leopard-EM
def leopard_prep(a):
    import mrcfile
    import numpy as np
    import torch
    import yaml
    import celeris as cel
    from celeris.preprocess import crop_half
    prj = cel.open(a.project)
    tm = prj.job(a.tm_job)
    a.out = os.path.abspath(a.out)
    os.makedirs(a.out, exist_ok=True)
    tmpl = sorted(glob.glob(os.path.join(prj.root, "jobs", tm.name, "maps", "*template.mrc")))[0]
    with mrcfile.open(tmpl) as m:
        wa_t, bt = float(m.voxel_size.x), m.data.shape[0]
    mics = prj.job(a.mc_job).micrographs()
    only = {int(v) for v in a.movies.split(",")} if a.movies else None
    s = tm.settings
    info = []
    for _, r in mics.iterrows():
        if only and int(r.movie_id) not in only:
            continue
        img = mrcfile.read(os.path.join(prj.root, r.path)).astype(np.float32)
        ny, nx = img.shape[-2:]
        img = img.reshape(ny, nx)
        apix = float(r.apix)
        wa = max(apix, float(s["res_a"]) / 2)                       # tm2d.whiten's working grid
        my, mx = int(round(ny * apix / wa / 2)) * 2, int(round(nx * apix / wa / 2)) * 2
        wa = apix * ny / my
        F = torch.fft.rfft2(torch.as_tensor(img - img.mean()), norm="forward")
        b = torch.fft.irfft2(crop_half(F, my, mx), s=(my, mx), norm="forward").numpy().astype(np.float32)
        o = os.path.join(a.out, f"m{int(r.movie_id):05d}")
        with mrcfile.new(o + "_wa.mrc", overwrite=True) as m:
            m.set_data(b)
            m.voxel_size = wa
        res = {k: f"{o}_{k}.mrc" for k in ("mip", "scaled_mip", "psi", "theta", "phi", "defocus", "avg", "var")}
        cfg = dict(
            template_volume_path=tmpl, micrograph_path=o + "_wa.mrc",
            match_template_result=dict(
                allow_file_overwrite=True, mip_path=res["mip"], scaled_mip_path=res["scaled_mip"],
                orientation_psi_path=res["psi"], orientation_theta_path=res["theta"], orientation_phi_path=res["phi"],
                relative_defocus_path=res["defocus"], correlation_average_path=res["avg"],
                correlation_variance_path=res["var"]),
            optics_group=dict(
                label=f"m{int(r.movie_id)}", voltage=float(a.kv), pixel_size=round(wa, 6),
                defocus_u=float(r.defocus_u), defocus_v=float(r.defocus_v), astigmatism_angle=float(r.defocus_angle),
                spherical_aberration=float(a.cs), amplitude_contrast_ratio=float(a.amp), phase_shift=0.0,
                ctf_B_factor=0.0),
            defocus_search_config=dict(
                defocus_max=float(s["defocus_range_a"]), defocus_min=-float(s["defocus_range_a"]),
                defocus_step=float(s["defocus_step_a"]), enabled=True),
            orientation_search_config=dict(base_grid_method="uniform", psi_step=float(s["psi_step"]),
                                           theta_step=float(s["angle_step"]), symmetry=s["sym"]),
            preprocessing_filters=dict(
                whitening_filter=dict(enabled=True, do_power_spectrum=True, max_freq=0.5, num_freq_bins=None),
                bandpass_filter=dict(enabled=False, falloff=None, high_freq_cutoff=None, low_freq_cutoff=None)),
            fast_fft_padding=dict(enabled=True, allowed_factors=[2, 3]),
            computational_config=dict(gpu_ids=[0], num_cpus=1))
        with open(o + ".yaml", "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        info.append(dict(movie_id=int(r.movie_id), apix=apix, wa=wa, shape=[my, mx], template_apix=wa_t,
                         template_box=bt, defocus_u=float(r.defocus_u), defocus_v=float(r.defocus_v),
                         defocus_angle=float(r.defocus_angle)))
        print(info[-1])
    json.dump(info, open(os.path.join(a.out, "inputs.json"), "w"), indent=1)


def leopard_run(a):
    import torch
    import leopard_em
    from leopard_em.pydantic_models.managers import MatchTemplateManager
    from importlib.metadata import version
    t0 = time.perf_counter()
    mt = MatchTemplateManager.from_yaml(a.config)
    if a.probe:
        mt.orientation_search_config.theta_step = float(a.probe[0])
        mt.orientation_search_config.psi_step = float(a.probe[1])
    t_load = time.perf_counter() - t0
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    mt.run_match_template(orientation_batch_size=a.batch, do_result_export=not a.probe)
    torch.cuda.synchronize()
    t_search = time.perf_counter() - t1
    rec = dict(leopard_em=version("leopard_em"), torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
               orientation_batch_size=a.batch, probe=a.probe or None, load_s=round(t_load, 2),
               search_s=round(t_search, 2), total_projections=int(mt.match_template_result.total_projections),
               peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
    if not a.probe:
        t2 = time.perf_counter()
        df = mt.results_to_dataframe()
        df.to_csv(a.out + "_peaks.csv", index=True)
        rec.update(peaks_s=round(time.perf_counter() - t2, 2), peaks=int(len(df)))
    rec["wall_s"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(rec), flush=True)
    with open(a.out + ("_probe.jsonl" if a.probe else "_timing.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    del leopard_em


def _nms(zmap, th, radius_px):
    """Peaks of a z-map >= th, best first, none within radius_px of a better one (Leopard-EM's
    find_peaks_from_zscore rule: a disc of that radius masked about each kept peak). (rows, cols, z)."""
    import numpy as np
    ys, xs = np.nonzero(zmap >= th)
    z = zmap[ys, xs]
    o = np.argsort(-z)
    ys, xs, z = ys[o], xs[o], z[o]
    taken = np.zeros(len(z), bool)
    keep = []
    for i in range(len(z)):
        if taken[i]:
            continue
        keep.append(i)
        taken |= (ys - ys[i]) ** 2 + (xs - xs[i]) ** 2 <= radius_px ** 2
    keep = np.array(keep, int)
    return (ys[keep], xs[keep], z[keep]) if len(keep) else (ys[:0], xs[:0], z[:0])


def compare(a):
    """Recall of Leopard-EM's detections by the Celeris picks at one false-alarm threshold. Leopard-EM's detections
    are read from its own z-map (scaled_mip.mrc) with its own peak rule (a 10 px exclusion disc) at the threshold,
    and again with Celeris's spacing (min_dist_frac x diameter), since Celeris keeps one pick per particle there."""
    import mrcfile
    import numpy as np
    from scipy.special import erfcinv
    from scipy.spatial import cKDTree
    from celeris.picking import match
    from celeris.project import Project
    pr = Project(a.project)
    tmj = pr.job(a.tm_job)
    s = pr.job(a.tm_job).params if hasattr(pr.job(a.tm_job), "params") else {}
    summ = pr.summary_of(tmj)
    diam = float(summ.get("diameter_a") or a.diameter or 0)
    inputs = {d["movie_id"]: d for d in json.load(open(os.path.join(a.leopard, "inputs.json")))}
    out = dict(radius_a=a.radius, diameter_a=diam, micrographs=[])
    for m, d in sorted(inputs.items()):
        f = os.path.join(a.leopard, f"m{m:05d}_scaled_mip.mrc")
        tj = os.path.join(a.leopard, f"m{m:05d}_timing.jsonl")
        if not os.path.exists(f) or not os.path.exists(tj):
            continue
        timing = [json.loads(x) for x in open(tj)][-1]
        zmap = mrcfile.read(f).astype(np.float32)
        p = pr.picks(tmj, m)
        cz, cxy = np.asarray(p["score"], float), np.asarray(p["xy_a"], float)
        th_c = float(p["threshold"])
        n_ccg = float(zmap.size) * float(timing["total_projections"])
        th_l = float(np.sqrt(2.0) * erfcinv(2.0 / n_ccg))              # Leopard-EM's own cutoff (1 false positive)
        th = a.threshold or th_c                                       # one threshold for both
        rec = dict(movie_id=m, threshold=round(th, 3), celeris_threshold=round(th_c, 3),
                   leopard_threshold=round(th_l, 3), leopard_search_s=timing["search_s"],
                   leopard_total_projections=timing["total_projections"])
        Ck = cz >= th
        hb, (H, W) = d["template_box"] // 2, d["shape"]
        cpx = cxy[Ck] / d["wa"]
        inner = ((cpx[:, 0] >= hb) & (cpx[:, 0] <= W - 1 - hb) & (cpx[:, 1] >= hb) & (cpx[:, 1] <= H - 1 - hb))
        for tag, rad_px in (("leopard_rule", 10.0), ("celeris_spacing", a.min_dist_frac * diam / d["wa"])):
            ly, lx, lz = _nms(zmap, th, rad_px)
            # Leopard-EM's maps hold the valid correlations (image - template + 1): index = the template's corner;
            # the particle centre is half a template further (its CSV's pos_*_img)
            off = d["template_box"] // 2
            lxy = np.stack([lx + off, ly + off], 1).astype(float) * d["wa"]
            mp, ml = match(cxy[Ck], lxy, a.radius)
            pairs = []
            if Ck.any() and len(lz):
                dd, jj = cKDTree(cxy[Ck]).query(lxy, distance_upper_bound=a.radius)
                pairs = [(float(lz[i]), float(cz[Ck][j])) for i, (q, j) in enumerate(zip(dd, jj)) if np.isfinite(q)]
            pz = np.array(pairs) if pairs else np.zeros((0, 2))
            rec[tag] = dict(
                exclusion_px=round(float(rad_px), 1), leopard_peaks=int(len(lz)), celeris_picks=int(Ck.sum()),
                recall_of_leopard=round(float(ml.mean()), 4) if len(ml) else None,
                celeris_in_leopard=round(float(mp.mean()), 4) if len(mp) else None,
                z_pairs=int(len(pz)),
                z_r=round(float(np.corrcoef(pz[:, 0], pz[:, 1])[0, 1]), 3) if len(pz) > 2 else None,
                z_celeris_minus_leopard_median=round(float(np.median(pz[:, 1] - pz[:, 0])), 3) if len(pz) else None,
                z_celeris_minus_leopard_p5_p95=[round(float(v), 3) for v in np.percentile(pz[:, 1] - pz[:, 0], [5, 95])]
                if len(pz) else None,
                leopard_missed_z=[round(float(v), 2) for v in sorted(lz[~ml])] if len(ml) else [],
                celeris_only_z=[round(float(v), 2) for v in sorted(cz[Ck][~mp])] if len(mp) else [],
                # Leopard-EM correlates only where the whole template lies inside the image: picks nearer an edge
                # than half its box are outside its search
                celeris_only_inside_leopard_area_z=[round(float(v), 2) for v in sorted(cz[Ck][~mp & inner])]
                if len(mp) else [],
                celeris_picks_inside_leopard_area=int(inner.sum()))
        out["micrographs"].append(rec)
        print(json.dumps(rec))
    for tag in ("leopard_rule", "celeris_spacing"):
        ms = [r[tag] for r in out["micrographs"]]
        nl = sum(r["leopard_peaks"] for r in ms)
        if nl:
            out[f"recall_of_leopard_{tag}"] = round(sum((r["recall_of_leopard"] or 0) * r["leopard_peaks"]
                                                        for r in ms) / nl, 4)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "micrographs"}))
    del s


def record(a):
    sys.path.insert(0, HERE)
    from public_record import public_arguments
    import celeris as cel
    prj = cel.open(a.project)
    st = _state(a.state or a.project.rstrip("/") + ".steps.json")
    rec = dict(arguments=public_arguments(dict(project=a.project), case=a.case), jobs={})
    for name, jid in st.items():
        r = prj.job(int(jid))
        rec["jobs"][name] = dict(id=int(jid), type=r.type, status=r.status, settings_changed=_changed(r),
                                 summary=r.summary)
    json.dump(rec, open(a.out, "w"), indent=1, default=str)
    print(f"wrote {len(rec['jobs'])} jobs")


def _changed(r):
    try:
        from celeris.jobs import registry
        spec = registry()[r.type]
        d = spec.settings()
        return {k: v for k, v in (r.settings or {}).items() if hasattr(d, k) and getattr(d, k) != v}
    except Exception:                                    # noqa: BLE001 - a record without it
        return None


def gpu_hold(a):
    """Run a command while this process holds one GPU in the Celeris machine ledger (Celeris jobs wait for it)."""
    import subprocess
    from celeris import gpulock
    uuid = gpulock.uuid_of_index(a.gpu)
    hold = gpulock.process_hold(uuids=[uuid], label=a.label, timeout=24 * 3600)
    print(f"[hold] GPU {a.gpu} held: {hold is not None}", flush=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID")
    try:
        rc = subprocess.run(a.cmd, env=env).returncode
    finally:
        if hold is not None:
            hold.release()
    sys.exit(rc)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("chain")
    c.add_argument("--project", required=True)
    c.add_argument("--state", default="")
    c.add_argument("--movies", required=True)
    c.add_argument("--apix", type=float, required=True)
    c.add_argument("--dose", type=float, required=True)
    c.add_argument("--gain", default="")
    c.add_argument("--bin", type=float, default=1.0)
    c.add_argument("--template-model", required=True)
    c.add_argument("--template-res", type=float, default=3.0)
    c.add_argument("--template-apix", type=float, default=1.0)
    c.add_argument("--full-model", default="")
    c.add_argument("--sym", default="C1")
    c.add_argument("--gpus", default="auto")
    c.add_argument("--omit", default="", help="x,y,z,r (A from the template box centre): a baited TemplateMatch too")
    c.add_argument("--deposited-map", default="")
    c.add_argument("--deposited-half1", default="")
    c.add_argument("--deposited-half2", default="")
    c.add_argument("--stop-after", default="")
    c.set_defaults(fn=chain)
    c = sub.add_parser("leopard-prep")
    c.add_argument("--project", required=True)
    c.add_argument("--mc-job", type=int, required=True)
    c.add_argument("--tm-job", type=int, required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--movies", default="")
    c.add_argument("--amp", type=float, default=0.1, help="amplitude contrast (Celeris MotionCtf default 0.1)")
    c.add_argument("--kv", type=float, default=300.0)
    c.add_argument("--cs", type=float, default=2.7)
    c.set_defaults(fn=leopard_prep)
    c = sub.add_parser("leopard-run")
    c.add_argument("config")
    c.add_argument("--out", required=True)
    c.add_argument("--batch", type=int, default=20)
    c.add_argument("--probe", type=float, nargs=2, default=None)
    c.set_defaults(fn=leopard_run)
    c = sub.add_parser("compare")
    c.add_argument("--project", required=True)
    c.add_argument("--tm-job", type=int, required=True)
    c.add_argument("--leopard", required=True)
    c.add_argument("--radius", type=float, default=20.0)
    c.add_argument("--threshold", type=float, default=0.0, help="0: the Celeris job's per-micrograph threshold")
    c.add_argument("--min-dist-frac", type=float, default=0.4, help="Celeris's spacing (TemplateMatch min_dist_frac)")
    c.add_argument("--diameter", type=float, default=0.0, help="when the job's summary has none")
    c.add_argument("--out", default="")
    c.set_defaults(fn=compare)
    c = sub.add_parser("record")
    c.add_argument("--project", required=True)
    c.add_argument("--state", default="")
    c.add_argument("--case", required=True)
    c.add_argument("--out", required=True)
    c.set_defaults(fn=record)
    c = sub.add_parser("gpu-hold")
    c.add_argument("gpu", type=int)
    c.add_argument("label")
    c.add_argument("cmd", nargs=argparse.REMAINDER)
    c.set_defaults(fn=gpu_hold)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
