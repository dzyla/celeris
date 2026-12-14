# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""RELION 5 and Celeris on the same machine, GPU and particles (records/benchmarks/relion-compare.md).

usage (on the machine of the study; Celeris from this checkout on PYTHONPATH):
  python scripts/relion_compare.py setup SET                  # inputs: .star (subset for hcn1), start map on the particle grid
  python scripts/relion_compare.py celeris SET ARM [--tag _2] # ARM refine | class2d | abinitio, a queued job on --gpu
  python scripts/relion_compare.py export SET                 # RELION .star of the particles Celeris refined (its halves)
  python scripts/relion_compare.py relion SET STEP [--tag T]  # STEP refine3d | class2d | initialmodel | maskcreate
                                                              # (relion_pipeliner); refine3d arms by --tag: RELION_ARMS
  python scripts/relion_compare.py score SET                  # csbench_score (one mask, docked model) + relion_postprocess
  python scripts/relion_compare.py score2d SET | scoreim SET  # evaluate_frc on both programs' 2D poses | csbench_abinitio
  python scripts/relion_compare.py record OUT.json            # every row and score of the study as one record
  python scripts/relion_compare.py publish RUN.json [OUT]     # that record for records/data (paths -> placeholders)

Paths (environment): RELION_COMPARE_ROOT (--root) holds inputs/, celeris/<SET> (Celeris projects), relion/<SET> (RELION
projects), score/, rows.jsonl and jobfiles/ (note.txt / job.star / job.json copies). RELION_COMPARE_CS: the particle
stacks, .star files and start maps of the paper's comparison with cryoSPARC (docs/benchmark-vs-cryosparc.md);
RELION_COMPARE_MODELS: the deposited models; RELION_COMPARE_TUTORIAL: RELION 5's beta-gal tutorial project (its
MaskCreate threshold). RELION: RELION_COMPARE_RELION (--relion; bin/ of a RELION 5 build; its conda build env beside
it gives mpirun). GPU: --gpu (nvidia-smi number);
every job gets CUDA_VISIBLE_DEVICES=<that GPU's UUID>, and a RELION job runs under this process's hold of that GPU in the
machine's GPU ledger (gpulock.process_hold), so no other ledger job is placed there while it runs.
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

ROOT = os.environ.get("RELION_COMPARE_ROOT", "<run dir>")
CS = os.environ.get("RELION_COMPARE_CS", "<data>/csrerun")
RELION = os.environ.get("RELION_COMPARE_RELION", "<work>/relion5/bin")
MODELS = os.environ.get("RELION_COMPARE_MODELS", "<data>/models")

SETS = {
    "bgal": dict(star=f"{CS}/stars/bgal_particles.star", stacks=f"{CS}/stacks/bgal", map=f"{CS}/maps/bgal_ini.mrc",
                 sym="D2", model=f"{MODELS}/6cvm.cif", band=[4.0, 3.0], k2d=20, empiar="EMPIAR-10204"),
    "t20s": dict(star=f"{CS}/stars/t20s_013.star", stacks=f"{CS}/stacks/t20s", map=f"{CS}/maps/t20s_ini.mrc",
                 sym="D7", model=f"{MODELS}/3j9i.cif", band=[3.6, 2.9], k2d=50, empiar="EMPIAR-10025"),
    "hcn1": dict(star=f"{CS}/stars/hcn1_particles.star", stacks=f"{CS}/stacks/hcn1", map=f"{CS}/maps/hcn1_ini.mrc",
                 sym="C4", model=f"{MODELS}/5u6o.cif", band=[4.5, 3.6], k2d=50, empiar="EMPIAR-10081", subset=8000),
}
# the whole HCN1 set of the comparison with cryoSPARC (39,352 particles; record program-compare)
SETS["hcn1full"] = {k: v for k, v in SETS["hcn1"].items() if k != "subset"}
RELION_COMMON = dict(use_gpu="Yes", gpu_ids="0", do_preread_images="Yes", nr_pool="30")
# RELION refine3d arms (--tag): "" = GUI defaults from the 30 A start (the first run), "_repeat" = the same again on an
# idle GPU (clean time), "_mask" = with the solvent mask of `maskcreate` and solvent-corrected FSCs from the same 30 A
# start, "_mask_cont" = the usual RELION route: the same mask, started from the first refinement's map at ini_high 15,
# "_blush" = the default arm with "Use Blush regularisation?" Yes (--blush), "_mask_blush" = "_mask" with Blush
RELION_ARMS = {"": {}, "_repeat": {}, "_idle2": {}, "_idle3": {}, "_mask": dict(mask=True),
               "_mask_cont": dict(mask=True, ref="first", ini_high="15"), "_blush": dict(blush=True),
               "_mask_blush": dict(mask=True, blush=True)}
RELION_NAMES = {"": "RELION Refine3D", "_repeat": "RELION Refine3D repeat", "_idle2": "RELION Refine3D repeat 2",
                "_idle3": "RELION Refine3D repeat 3", "_mask": "RELION Refine3D mask from start",
                "_mask_cont": "RELION Refine3D mask from first map", "_blush": "RELION Refine3D Blush",
                "_mask_blush": "RELION Refine3D mask from start Blush"}
# Celeris Refine3D repeats (--tag of `celeris SET refine`): "" the first run, "_2" the study's second, "_idle2" /
# "_idle3" the idle-protocol repeats of record program-compare
CELERIS_TAGS = ("", "_2", "_idle2", "_idle3")
CELERIS_NAMES = {"": "Celeris Refine3D run 1", "_2": "Celeris Refine3D run 2", "_idle2": "Celeris Refine3D repeat 2",
                 "_idle3": "Celeris Refine3D repeat 3"}
# jobs that finished but whose output is not usable (kept in rows.jsonl and the record with this reason)
INVALID = {("hcn1", "Refine3D/job006/"): "the disk filled while RELION wrote its final maps: run_half2_class001_unfil.mrc "
                                        "is 0 bytes and the reported final resolution 2.62 A is Nyquist; run again as a new job"}
# RELION 5 tutorial's MaskCreate (job020 on Refine3D/job019): lowpass 15 A, --ini_threshold 0.01, extend 3, soft edge 8
TUTORIAL = os.environ.get("RELION_COMPARE_TUTORIAL", "<data>/relion50/Tutorial5.0")
MASK_OPTS = dict(lowpass_filter="15", extend_inimask="3", width_mask_edge="8", nr_threads="12")


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True, **kw).stdout


def gpu_uuid(i):
    for line in sh("nvidia-smi -L").splitlines():
        m = re.match(r"GPU (\d+): .*\(UUID: (GPU-[0-9a-f-]+)\)", line)
        if m and int(m.group(1)) == int(i):
            return m.group(2)
    raise SystemExit(f"no GPU {i}")


class Load(threading.Thread):
    """The 1-minute load average every 10 s while a job runs."""
    def __init__(self):
        super().__init__(daemon=True)
        self.v, self.stop = [], threading.Event()

    def run(self):
        while not self.stop.is_set():
            self.v.append(float(open("/proc/loadavg").read().split()[0]))
            self.stop.wait(10)

    def done(self):
        self.stop.set()
        v = self.v or [float("nan")]
        return dict(load1_mean=round(sum(v) / len(v), 2), load1_max=round(max(v), 2), load_samples=len(self.v))


class GpuMem(threading.Thread):
    """The GPU's used memory and each compute process's memory (nvidia-smi) every 2 s while a job runs."""
    def __init__(self, uuid):
        super().__init__(daemon=True)
        self.uuid, self.stop, self.total, self.procs = uuid, threading.Event(), [], {}

    def run(self):
        while not self.stop.is_set():
            try:
                for l in sh("nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits").splitlines():
                    u, m = [x.strip() for x in l.split(",")]
                    if u == self.uuid:
                        self.total.append(int(m))
                for l in sh("nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory "
                            "--format=csv,noheader,nounits").splitlines():
                    u, pid, m = [x.strip() for x in l.split(",")]
                    if u == self.uuid:
                        name = sh(f"ps -o args= -p {pid} || true").strip()[:100] or pid
                        self.procs[name] = max(self.procs.get(name, 0), int(m))
            except Exception:                                   # noqa: BLE001 - a missed sample
                pass
            self.stop.wait(2)

    def done(self):
        self.stop.set()
        return dict(gpu_mem_used_max_mib=max(self.total) if self.total else None, gpu_mem_samples=len(self.total),
                    gpu_mem_per_process_max_mib=self.procs)


def blush_versions(env):
    """relion_blush, torch and the Blush weights RELION's relion_python_blush uses (its python and TORCH_HOME)."""
    w = open(shutil.which("relion_python_blush", path=env["PATH"])).read()
    py = re.search(r'python_executable="([^"]+)"', w).group(1)
    th = re.search(r'torch_home="([^"]*)"', w).group(1)
    v = sh(f'{py} -c "import importlib.metadata as m, torch; print(m.version(\'relion_blush\'), torch.__version__, '
           f'torch.version.cuda)"', env=env).split()
    ck = os.path.join(th, "hub", "checkpoints", "relion_blush", "v1.0.ckpt")
    return dict(python=py, torch_home=th, relion_blush=v[0], torch=v[1], torch_cuda=v[2], weights=ck,
                weights_sha256=sh(f"sha256sum {ck}").split()[0])


def row(a, r):
    r.update(set=a.set, recorded=time.strftime("%Y-%m-%d %H:%M:%S"), commit=os.environ.get("CELERIS_COMMIT", ""))
    with open(os.path.join(a.root, "rows.jsonl"), "a") as f:
        f.write(json.dumps(r) + "\n")
    print("ROW", json.dumps(r), flush=True)


def inputs(a):
    return os.path.join(a.root, "inputs", a.set)


# ----------------------------------------------------------------------------------------------------------- setup
def setup(a):
    import numpy as np
    from celeris import voltools as vt
    from celeris.maputil import read_mrc, write_mrc
    s = SETS[a.set]
    d = inputs(a)
    os.makedirs(d, exist_ok=True)
    star = os.path.join(d, "particles_in.star")
    lines = open(s["star"]).read().splitlines(keepends=True)
    if s.get("subset"):                       # a seeded random subset of the particle rows, header kept
        rows_i = [i for i, l in enumerate(lines) if "@" in l]
        keep = set(np.sort(np.random.default_rng(0).choice(rows_i, s["subset"], replace=False)).tolist())
        lines = [l for i, l in enumerate(lines) if "@" not in l or i in keep]
    open(star, "w").writelines(lines)
    n = sum("@" in l for l in lines)
    opt = [l.split() for l in lines if l.startswith("opticsGroup")][0]
    apix, box = float(opt[7]), int(opt[8])
    v, a_in = read_mrc(s["map"])
    m, a_out = vt.resample(v, a_in, apix, box)
    write_mrc(os.path.join(d, "start.mrc"), m, apix)
    info = dict(particles=n, box=box, apix=apix, start_in=dict(path=s["map"], box=v.shape[0], apix=a_in),
                start_resampled_apix=round(float(a_out), 6), star=star)
    json.dump(info, open(os.path.join(d, "setup.json"), "w"), indent=1)
    print(info)


# --------------------------------------------------------------------------------------------------------- Celeris
def celeris(a):
    import celeris as cel
    s = SETS[a.set]
    info = json.load(open(os.path.join(inputs(a), "setup.json")))
    root = os.path.join(a.root, "celeris", a.set)
    prj = cel.open(root, create=True)

    def find(label, typ):
        for _, r in prj.jobs(type=typ).iterrows():
            if r.get("label") == label and r.get("status") == "finished":
                return prj.job(int(r["id"]))
        return None
    parts = find("rc_particles", "ImportParticles") or prj.run(
        "ImportParticles", path=info["star"], project_dir=s["stacks"], label="rc_particles", log=False)
    start = find("rc_start", "ImportMap") or prj.run(
        "ImportMap", path=os.path.join(inputs(a), "start.mrc"), sym=s["sym"], label="rc_start", log=False)
    label = f"rc_{a.arm}{a.tag}"
    if find(label, None) is not None:
        print("done already:", label)
        return
    ld = Load()
    ld.start()
    t0 = time.time()
    if a.arm == "refine":
        r = prj.run("Refine3D", particles=parts, reference=start, sym=s["sym"], gpus=str(a.gpu), label=label, log=False)
    elif a.arm == "class2d":
        r = prj.run("Class2D", particles=parts, n_classes=s["k2d"], gpus=str(a.gpu), label=label, log=False)
    elif a.arm == "abinitio":                 # from the particles, as RELION's InitialModel (not from 2D classes)
        r = prj.run("InitialModel", class2d=parts, start="particles", sym=s["sym"], gpus=str(a.gpu), label=label,
                    log=False)
    else:
        raise SystemExit(f"unknown arm {a.arm}")
    wall = time.time() - t0
    sm = r.summary or {}
    jdir = os.path.join(root, "jobs", r.name)
    dst = os.path.join(a.root, "jobfiles", f"{a.set}_celeris_{a.arm}{a.tag}_job.json")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy(os.path.join(jdir, "job.json"), dst)
    row(a, dict(program="Celeris", step=a.arm, tag=a.tag, job=r.name, status=r.status, job_seconds=sm.get("seconds"),
                wall_s=round(wall, 1), resolution_a=sm.get("resolution_a"),
                resolution_interp_a=sm.get("resolution_interp_a"), particles=sm.get("particles"),
                gpu=a.gpu, gpu_uuid=gpu_uuid(a.gpu), job_json=os.path.relpath(dst, a.root), **ld.done()))


def celeris_job(a, label):
    import celeris as cel
    prj = cel.open(os.path.join(a.root, "celeris", a.set))
    for _, r in prj.jobs().iterrows():
        if r.get("label") == label and r.get("status") == "finished":
            return prj, prj.job(int(r["id"]))
    raise SystemExit(f"no finished Celeris job {label} in {a.set}")


# ---------------------------------------------------------------------------------------------------------- export
def export(a):
    from celeris.export import relion_export_blocks, _star
    prj, j = celeris_job(a, "rc_refine")
    st = prj.store
    b, notes = relion_export_blocks(st, st.job(j.id))
    p = b["particles"].copy()
    drop = [c for c in p.columns if c.startswith(("rlnAngle", "rlnOrigin")) or c in
            ("rlnClassNumber", "rlnMaxValueProbDistribution", "rlnLogLikeliContribution", "rlnNrOfSignificantSamples",
             "rlnNormCorrection")]
    p = p.drop(columns=drop)

    def absolute(name):
        k, f = name.split("@", 1)
        return f"{k}@{f if os.path.isabs(f) else os.path.normpath(os.path.join(st.root, f))}"
    p["rlnImageName"] = [absolute(x) for x in p["rlnImageName"]]
    missing = sorted({x.split("@", 1)[1] for x in p["rlnImageName"]} - {f for f in
                     {x.split("@", 1)[1] for x in p["rlnImageName"]} if os.path.exists(f)})
    if missing:
        raise SystemExit(f"stacks not found: {missing[:3]}")
    b = dict(b)
    b["particles"] = p
    d = os.path.join(a.root, "relion", a.set)
    os.makedirs(d, exist_ok=True)
    _star(os.path.join(d, "particles.star"), b)
    shutil.copy(os.path.join(inputs(a), "start.mrc"), os.path.join(d, "start.mrc"))
    sub = p["rlnRandomSubset"].value_counts().to_dict() if "rlnRandomSubset" in p else None
    info = dict(rows=len(p), subsets={int(k): int(v) for k, v in (sub or {}).items()}, dropped=drop,
                columns=list(p.columns), notes=list(notes), from_job=j.name)
    json.dump(info, open(os.path.join(d, "export.json"), "w"), indent=1)
    print(info)


# ---------------------------------------------------------------------------------------------------------- RELION
def relion_env(a):
    env = dict(os.environ)
    benv = os.path.normpath(os.path.join(os.path.dirname(os.path.normpath(a.relion)), "..", "env_build"))
    cuda = os.path.normpath(os.path.join(os.path.dirname(os.path.normpath(a.relion)), "..", "cuda_root", "lib64"))
    env["PATH"] = f"{a.relion}:{benv}/bin:{env['PATH']}"
    env["LD_LIBRARY_PATH"] = f"{benv}/lib:{cuda}:{env.get('LD_LIBRARY_PATH', '')}"
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = gpu_uuid(a.gpu)
    env["OMPI_MCA_rmaps_base_oversubscribe"] = "1"
    return env


def lowpass_max(f, res_a=15.0):
    """Maximum of a map low-passed at res_a (a hard sphere in Fourier space, as RELION's mask_create filter's band)."""
    import numpy as np
    from celeris.maputil import read_mrc
    v, apix = read_mrc(f)
    k = np.sqrt(sum(g ** 2 for g in np.meshgrid(*[np.fft.fftfreq(n) for n in v.shape], indexing="ij"))) / apix
    return float(np.fft.ifftn(np.fft.fftn(v) * (k <= 1.0 / res_a)).real.max())


def mask_threshold(first_map):
    """The tutorial's binarisation threshold as a share of its map's 15 A low-pass maximum, applied to this map:
    0.01 / max(job019 low-passed) times max(our first refinement's map low-passed)."""
    tut = lowpass_max(f"{TUTORIAL}/Refine3D/job019/run_class001.mrc")
    ours = lowpass_max(first_map)
    return dict(threshold=round(0.01 / tut * ours, 5), tutorial_threshold=0.01, tutorial_lowpass_max=round(tut, 5),
                share_of_max=round(0.01 / tut, 3), map_lowpass_max=round(ours, 5),
                rule="tutorial MaskCreate/job020 --ini_threshold 0.01 as a share of its map's 15 A low-pass maximum")


def relion_options(a, step):
    s = SETS[a.set]
    diam = str(int(round(json.load(open(os.path.join(a.root, "relion", a.set, "diameter.json")))["particle_a"])))
    d = os.path.join(a.root, "relion", a.set)
    if step == "refine3d":
        arm = RELION_ARMS[a.tag]
        o = dict(fn_img="particles.star", fn_ref="start.mrc", ref_correct_greyscale="No", ini_high="30",
                 sym_name=s["sym"], particle_diameter=diam, nr_mpi="3", nr_threads="6", **RELION_COMMON)
        if arm.get("ref") == "first":       # RELION's own map: on its absolute grey scale (no --firstiter_cc)
            o.update(fn_ref=os.path.relpath(relion_job(a, "refine3d", "") + "run_class001.mrc", d),
                     ref_correct_greyscale="Yes", ini_high=arm["ini_high"])
        if arm.get("mask"):
            o.update(fn_mask=os.path.relpath(relion_job(a, "maskcreate") + "mask.mrc", d), do_solvent_fsc="Yes")
        if arm.get("blush"):
            o.update(do_blush="Yes")
        return "relion.refine3d", o
    if step == "maskcreate":
        first = relion_job(a, "refine3d", "") + "run_class001.mrc"
        a.mask_rule = mask_threshold(first)
        o = dict(fn_in=os.path.relpath(first, d), inimask_threshold=str(a.mask_rule["threshold"]), **MASK_OPTS)
        return "relion.maskcreate", o
    if step == "class2d":
        o = dict(fn_img="particles.star", nr_classes=str(s["k2d"]), particle_diameter=diam, nr_mpi="1",
                 nr_threads="6", **RELION_COMMON)
        return "relion.class2d", o
    if step == "initialmodel":
        o = dict(fn_img="particles.star", sym_name=s["sym"], particle_diameter=diam, nr_mpi="1", nr_threads="6",
                 **RELION_COMMON)
        return "relion.initialmodel", o
    raise SystemExit(f"unknown step {step}")


def relion(a):
    from celeris import gpulock
    d = os.path.join(a.root, "relion", a.set)
    if not os.path.exists(os.path.join(d, "diameter.json")):     # Celeris's particle size of these stacks
        prj, _ = celeris_job(a, "rc_refine")
        ex = [prj.job(int(r["id"])) for _, r in prj.jobs(type="Extract").iterrows()]
        if len(ex) != 1:
            raise SystemExit(f"expected one Extract job (the import's), got {len(ex)}")
        json.dump(dict(particle_a=ex[0]._job.params.get("particle_a"), from_extract=ex[0].name),
                  open(os.path.join(d, "diameter.json"), "w"))
    env = relion_env(a)
    pipe = os.path.join(d, "default_pipeline.star")
    if not os.path.exists(pipe):              # a new RELION project: the empty pipeline the GUI writes on first start
        shutil.rmtree(os.path.join(d, ".relion_lock"), ignore_errors=True)
        open(pipe, "w").write("\n# version 30001\n\ndata_pipeline_general\n\n_rlnPipeLineJobCounter                       1\n \n")
    version = sh("relion_refine --version", env=env).strip()
    jtype, opts = relion_options(a, a.step)
    optstr = ";".join(f"{k} == {v}" for k, v in opts.items())
    before = set(glob.glob(os.path.join(d, "*", "job*")))
    sh(f'relion_pipeliner --addJob {jtype} --addJobOptions "{optstr}"', cwd=d, env=env)
    new = sorted(set(glob.glob(os.path.join(d, "*", "job*"))) - before)
    if len(new) != 1:
        raise SystemExit(f"expected one new job, got {new}")
    jd = os.path.relpath(new[0], d) + "/"
    hold = None if a.step == "maskcreate" else gpulock.process_hold(
        uuids=[env["CUDA_VISIBLE_DEVICES"]], label=f"relion_compare {a.set} {a.step}{a.tag}", limit=1)
    print(f"[relion] {jd} hold={getattr(hold, 'gpus', None)} {version}", flush=True)
    ld = Load()
    ld.start()
    gm = GpuMem(env["CUDA_VISIBLE_DEVICES"])
    gm.start()
    t0 = time.time()
    p = subprocess.run(f'relion_pipeliner --RunJobs "{jd}"', shell=True, cwd=d, env=env, capture_output=True,
                       text=True)
    wall = time.time() - t0
    loads = ld.done()
    loads.update(gm.done())
    ok = os.path.exists(os.path.join(d, jd, "RELION_JOB_EXIT_SUCCESS"))
    note = open(os.path.join(d, jd, "note.txt")).read()
    m = re.findall(r"\+\+\+\+ Executing new job on (.+)", note)
    started = time.mktime(time.strptime(m[-1].strip(), "%a %b %d %H:%M:%S %Y")) if m else None
    end_f = os.path.join(d, jd, "RELION_JOB_EXIT_SUCCESS" if ok else "RELION_JOB_EXIT_FAILURE")
    ended = os.path.getmtime(end_f) if os.path.exists(end_f) else None
    cmd = [l.strip() for l in note.splitlines() if "`which relion_" in l][-1:]
    dst = os.path.join(a.root, "jobfiles")
    os.makedirs(dst, exist_ok=True)
    for f in ("note.txt", "job.star"):
        shutil.copy(os.path.join(d, jd, f), os.path.join(dst, f"{a.set}_relion_{a.step}{a.tag}_{f}"))
    extra = dict(mask_threshold_rule=a.mask_rule) if getattr(a, "mask_rule", None) else {}
    if opts.get("do_blush") == "Yes":
        extra["blush"] = blush_versions(env)
    if ok and a.step == "refine3d":         # intermediate iteration maps: not used by the study (disk)
        its = [f for f in glob.glob(os.path.join(d, jd, "run_it[0-9][0-9][0-9]_*.mrc")) if os.path.getsize(f) > 1 << 20]
        extra["deleted_iteration_maps_gb"] = round(sum(os.path.getsize(f) for f in its) / 1e9, 2)
        for f in its:
            os.remove(f)
    row(a, dict(program="RELION", step=a.step, tag=a.tag, job=jd, status="finished" if ok else "failed", version=version,
                job_seconds=None if started is None or ended is None else round(ended - started, 1),
                wall_s=round(wall, 1), command=cmd[0] if cmd else None, options=opts, job_type=jtype,
                mpi=int(opts.get("nr_mpi", 1)), threads=int(opts["nr_threads"]), gpu=a.gpu, gpu_uuid=env["CUDA_VISIBLE_DEVICES"],
                pipeliner_rc=p.returncode, note=os.path.relpath(
                    os.path.join(dst, f"{a.set}_relion_{a.step}{a.tag}_note.txt"), a.root), **extra, **loads))
    if not ok:
        print(p.stdout[-3000:], p.stderr[-3000:])
        raise SystemExit("RELION job failed")


def relion_job(a, step, tag=""):
    rs = [json.loads(l) for l in open(os.path.join(a.root, "rows.jsonl"))]
    rs = [r for r in rs if r["set"] == a.set and r["program"] == "RELION" and r["step"] == step
          and r["status"] == "finished" and r.get("tag", "") == tag and (r["set"], r["job"]) not in INVALID]
    if not rs:
        raise SystemExit(f"no RELION {step}{tag} for {a.set}")
    return os.path.join(a.root, "relion", a.set, rs[-1]["job"])


# ----------------------------------------------------------------------------------------------------------- score
def postprocess(a, h1, h2, mask, apix, out):
    os.makedirs(out, exist_ok=True)
    env = relion_env(a)
    cmd = (f"relion_postprocess --mask {mask} --i {h1} --i2 {h2} --o {out}/postprocess --angpix {apix} "
           f"--auto_bfac --autob_lowres 10")
    log = sh(cmd, env=env)
    open(os.path.join(out, "postprocess.log"), "w").write(cmd + "\n" + log)
    from celeris.star import read_star
    b = read_star(os.path.join(out, "postprocess.star"))
    gen = b["general"]
    fsc = b["fsc"]
    final = float(gen["rlnFinalResolution"].iloc[0]) if hasattr(gen, "iloc") else float(gen["rlnFinalResolution"])
    res = fsc["rlnResolution"].to_numpy(float)          # 1/A
    fc = fsc["rlnFourierShellCorrelationCorrected"].to_numpy(float)
    interp = None
    for i in range(1, len(fc)):
        if fc[i] < 0.143 <= fc[i - 1]:
            x = res[i - 1] + (0.143 - fc[i - 1]) / (fc[i] - fc[i - 1]) * (res[i] - res[i - 1])
            interp = round(1.0 / x, 3)
            break
    bf = gen["rlnBfactorUsedForSharpening"]
    return dict(relion_postprocess_res_a=round(final, 3), relion_postprocess_interp_a=interp,
                relion_b=round(float(bf.iloc[0] if hasattr(bf, "iloc") else bf), 1), command=cmd)


def score(a):
    import numpy as np
    from celeris.maputil import read_mrc, write_mrc
    from celeris import voltools as vt
    s = SETS[a.set]
    rd = relion_job(a, "refine3d")
    maps = {"RELION Refine3D": dict(h1=f"{rd}run_half1_class001_unfil.mrc", h2=f"{rd}run_half2_class001_unfil.mrc")}
    for tag in RELION_ARMS:
        if tag:
            try:
                rd = relion_job(a, "refine3d", tag)
            except SystemExit:
                continue
            maps[RELION_NAMES[tag]] = dict(h1=f"{rd}run_half1_class001_unfil.mrc", h2=f"{rd}run_half2_class001_unfil.mrc")
    for tag in CELERIS_TAGS:
        try:
            prj, j = celeris_job(a, f"rc_refine{tag}")
        except SystemExit:
            continue
        jm = os.path.join(prj.store.root, "jobs", j.name, "maps")
        h = sorted(glob.glob(os.path.join(jm, "*half1_unfil.mrc")))
        maps[CELERIS_NAMES[tag]] = dict(h1=h[0], h2=h[0].replace("half1", "half2"))
    out = os.path.join(a.root, "score", a.set)
    os.makedirs(out, exist_ok=True)
    # the common mask, matched B and the docking come from the maps without Blush; the Blush arms are scored in that
    # same mask and placement
    cfg = dict(name=a.set, sym=s["sym"], model=s["model"], band=s["band"], reference="RELION Refine3D", maps=maps,
               mask_from=[nm for nm in maps if "Blush" not in nm])
    cfgf = os.path.join(out, "csbench_cfg.json")
    json.dump(cfg, open(cfgf, "w"), indent=1)
    res_f = os.path.join(out, "csbench_score.json")
    if not os.path.exists(res_f):
        here = os.path.dirname(os.path.abspath(__file__))
        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu_uuid(a.gpu))
        p = subprocess.run([sys.executable, os.path.join(here, "csbench_score.py"), cfgf, res_f, "--no-refine",
                            "--dock-once"], env=env, capture_output=True, text=True)
        open(os.path.join(out, "csbench_score.log"), "w").write(p.stdout + p.stderr)
        if p.returncode:
            raise SystemExit(p.stderr[-3000:])
    sc = json.load(open(res_f))
    mask_f = res_f.replace(".json", "_mask.mrc")
    mask, apix = read_mrc(mask_f)
    flipped = bool(sc.get("hand_check", {}).get("flipped"))
    if flipped:                               # csbench_score flipped every map for the model: the mask back to the files
        mask = np.ascontiguousarray(vt.flip_hand(mask))
    mask_files = os.path.join(out, "common_mask_file_frame.mrc")
    write_mrc(mask_files, mask, apix)
    pp = {}
    for nm, m in maps.items():
        info = sc["maps"][nm]
        if info.get("moved") == "shifted (exact)" and not info.get("flipped"):
            # a shift only (a Cn map is free to slide along its axis): the same exact Fourier shift as csbench_score's,
            # written beside the score, so the halves sit in the common mask's frame
            import torch
            t_px = np.asarray(info["align_shift_a"], np.float64) / apix
            m = dict(m)
            for h in ("h1", "h2"):
                v, ap_ = read_mrc(m[h])
                f = os.path.join(out, f"moved_{nm.replace(' ', '_')}_{h}.mrc")
                write_mrc(f, vt.fourier_shift(torch.as_tensor(np.asarray(v, np.float32)), t_px).numpy(), ap_)
                m[h] = f
        elif info.get("moved"):
            raise SystemExit(f"{nm} was moved into the reference frame ({info}); postprocess needs the moved halves")
        pp[nm] = postprocess(a, m["h1"], m["h2"], mask_files, round(apix, 5), os.path.join(out, "pp_" + nm.replace(" ", "_")))
        if m is not maps[nm]:
            pp[nm]["halves_shifted_a"] = info["align_shift_a"]
        print(nm, pp[nm], flush=True)
    json.dump(dict(config=cfg, postprocess=pp, mask=mask_files, hand_flipped_for_model=flipped,
                   csbench=os.path.relpath(res_f, a.root)), open(os.path.join(out, "score.json"), "w"), indent=1)


def score2d(a):
    here = os.path.dirname(os.path.abspath(__file__))
    rd = relion_job(a, "class2d")
    its = sorted(glob.glob(f"{rd}run_it*_data.star"))
    out = os.path.join(a.root, "score", a.set)
    os.makedirs(out, exist_ok=True)
    prj, j = celeris_job(a, "rc_class2d")
    cstar = j.export("relion")
    res = {}
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu_uuid(a.gpu))
    for nm, star, pdir in (("RELION Class2D", its[-1], os.path.join(a.root, "relion", a.set)),
                           ("Celeris Class2D", cstar, prj.store.root)):
        p = subprocess.run([sys.executable, os.path.join(here, "evaluate_frc.py"), star, pdir], env=env,
                           capture_output=True, text=True)
        open(os.path.join(out, f"frc_{nm.split()[0]}.log"), "w").write(p.stdout + p.stderr)
        res[nm] = dict(star=star, tail=p.stdout.strip().splitlines()[-6:], rc=p.returncode)
        print(nm, res[nm], flush=True)
    json.dump(res, open(os.path.join(out, "score2d.json"), "w"), indent=1)


def scoreim(a):
    here = os.path.dirname(os.path.abspath(__file__))
    s = SETS[a.set]
    ref = relion_job(a, "refine3d") + "run_class001.mrc"
    rim = relion_job(a, "initialmodel")
    rmap = (glob.glob(f"{rim}initial_model.mrc") or sorted(glob.glob(f"{rim}run_it*_class001.mrc")))[-1]
    prj, j = celeris_job(a, "rc_abinitio")
    cm = sorted(glob.glob(os.path.join(prj.store.root, "jobs", j.name, "maps", "*_map.mrc")))[0]
    out = os.path.join(a.root, "score", a.set, "abinitio.json")
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu_uuid(a.gpu))
    p = subprocess.run([sys.executable, os.path.join(here, "csbench_abinitio.py"), ref, out, f"RELION={rmap}",
                        f"Celeris={cm}", "--model", s["model"], "--sym", s["sym"]], env=env, capture_output=True, text=True)
    open(out.replace(".json", ".log"), "w").write(p.stdout + p.stderr)
    if p.returncode:
        raise SystemExit(p.stderr[-3000:])
    print(open(out).read())


def details(a, r):
    """Values the page quotes from a job's own files: RELION's final and per-iteration resolution (run.out), a
    MaskCreate mask's volume, a Celeris refinement's membrane check (summary.json)."""
    if r["program"] == "RELION" and r.get("status") == "finished":
        jd = os.path.join(a.root, "relion", r["set"], r["job"])
        out = os.path.join(jd, "run.out")
        if r["step"] == "refine3d" and os.path.exists(out):
            t = open(out).read()
            fin = re.findall(r"Final resolution \((without masking|already with masking)\) is: ([\d.]+)", t)
            r["relion_log"] = dict(
                final_resolution_a=float(fin[-1][1]) if fin else None,
                final_with_masking=bool(fin) and fin[-1][0] == "already with masking",
                iteration_resolution_a=[float(x) for x in re.findall(r"Auto-refine: Resolution= ([\d.]+)", t)])
        if r["step"] == "maskcreate" and os.path.exists(os.path.join(jd, "mask.mrc")):
            import numpy as np
            from celeris.maputil import read_mrc
            m, apix = read_mrc(os.path.join(jd, "mask.mrc"))
            r["mask_volume_nm3"] = round(float(np.sum(m)) * apix ** 3 / 1e3, 1)
            r["mask_volume_above_half_nm3"] = round(float((m > 0.5).sum()) * apix ** 3 / 1e3, 1)
    if r["program"] == "Celeris" and r["step"] == "refine":
        f = os.path.join(a.root, "celeris", r["set"], "jobs", r["job"], "summary.json")
        if os.path.exists(f) and json.load(open(f)).get("membrane"):
            r["membrane_check"] = json.load(open(f))["membrane"]


def memory_gb():
    for l in open("/proc/meminfo"):
        if l.startswith("MemTotal:"):
            return round(int(l.split()[1]) / 1024 ** 2, 1)


def software(a):
    """Versions at record time: RELION and its MPI launcher, and the Python / torch of the Celeris environment."""
    import platform
    import torch
    out = dict(celeris_python=platform.python_version(), celeris_torch=torch.__version__,
               celeris_torch_cuda=torch.version.cuda)
    try:
        env = relion_env(a)
        out["relion"] = sh("relion_refine --version", env=env).strip().splitlines()[0]
        out["mpirun"] = sh("mpirun --version", env=env).strip().splitlines()[0]
    except Exception as e:                    # noqa: BLE001 - versions are a note, not a requirement
        out["relion_error"] = str(e)[:200]
    return out


def record(a):
    rows = [json.loads(l) for l in open(os.path.join(a.root, "rows.jsonl"))]
    scores = {}
    for f in glob.glob(os.path.join(a.root, "score", "*", "*.json")):
        k = os.path.relpath(f, os.path.join(a.root, "score"))
        scores[k] = json.load(open(f))
    setups = {s: json.load(open(f)) for s in SETS for f in [os.path.join(a.root, "inputs", s, "setup.json")]
              if os.path.exists(f)}
    for k, v in setups.items():               # the subset's source: its row count and the seed of the draw
        if SETS[k].get("subset") and os.path.exists(SETS[k]["star"]):
            v["subset_of"] = sum("@" in l for l in open(SETS[k]["star"]))
            v["subset_seed"] = 0
    exports = {s: json.load(open(f)) for s in SETS for f in [os.path.join(a.root, "relion", s, "export.json")]
               if os.path.exists(f)}
    # other programs on the study's GPU (logs/gpu2_apps.log: nvidia-smi compute apps every 30 s, started part way)
    foreign, seen = {}, None
    glog = os.path.join(a.root, "logs", "gpu2_apps.log")
    if os.path.exists(glog):
        for line in open(glog):
            t, pid, mem = line.split()[:3]
            seen = seen or t
            if "relion_refine" in line or "relion_compare" in line or "relion_blush" in line or "<defunct>" in line:
                continue
            ts = time.mktime(time.strptime(t, "%Y-%m-%d_%H:%M:%S"))
            f = foreign.setdefault(pid, dict(pid=pid, first=t, last=t, t0=ts, t1=ts, max_mib=0,
                                             command=" ".join(line.split()[5:])[:120]))
            f.update(last=t, t1=ts, max_mib=max(f["max_mib"], int(mem)))
    for r in rows:
        if (r["set"], r.get("job")) in INVALID:
            r["invalid"] = INVALID[(r["set"], r["job"])]
        details(a, r)
        if not r.get("wall_s"):
            continue
        t1 = time.mktime(time.strptime(r["recorded"], "%Y-%m-%d %H:%M:%S"))
        t0 = t1 - r["wall_s"]
        ov = [dict(pid=f["pid"], command=f["command"], max_mib=f["max_mib"],
                   seconds=round(max(0.0, min(t1, f["t1"] + 30) - max(t0, f["t0"])), 0))
              for f in foreign.values() if min(t1, f["t1"] + 30) > max(t0, f["t0"])]
        if ov:
            r["other_programs_on_gpu"] = ov
        if seen and t0 < time.mktime(time.strptime(seen, "%Y-%m-%d_%H:%M:%S")):
            r["gpu_log"] = "not logged (the GPU log started at " + seen + ")"
    rec = dict(case="relion_compare", protocol="records/benchmarks/relion-compare.md",
               script="scripts/relion_compare.py", script_commit=os.environ.get("CELERIS_COMMIT", ""),
               machine=dict(host=os.uname().nodename, gpu=sh("nvidia-smi --query-gpu=index,name,memory.total,driver_version "
                                                              "--format=csv,noheader").strip().splitlines(),
                            cpu_threads=os.cpu_count(), memory_gb=memory_gb()),
               software=software(a),
               sets={k: {kk: vv for kk, vv in v.items() if kk not in ("stacks", "star", "map")} for k, v in SETS.items()},
               setup=setups, relion_input=exports, rows=rows, scores=scores,
               other_programs_on_gpu={k: {kk: vv for kk, vv in v.items() if kk not in ("t0", "t1")}
                                      for k, v in foreign.items()})
    json.dump(rec, open(a.out, "w"), indent=1, default=str)
    print("wrote", a.out)


def table(a):
    """The summary table of a record (markdown): set, step, program, particles, resolution by the shared rule,
    map-model, wall and job time."""
    rec = json.load(open(a.set))
    sc = rec["scores"]
    print("| Set | Step | Program | Particles | Resolution (relion_postprocess, one mask; interp.) | Map-model band mean "
          "(model mask / common mask) | Wall s | Job s |")
    print("| :-- | :-- | :-- | --: | :-- | :-- | --: | --: |")
    for r in rec["rows"]:
        s = r["set"]
        res = mm = ""
        npart = r.get("particles") or rec.get("relion_input", {}).get(s, {}).get("rows", "")
        if r.get("invalid"):
            res = "not usable: " + r["invalid"][:60]
        elif r["step"] in ("refine", "refine3d"):
            key = RELION_NAMES[r.get("tag", "")] if r["program"] == "RELION" else \
                CELERIS_NAMES.get(r.get("tag", ""), f"Celeris Refine3D {r.get('tag')}")
            pp = sc.get(f"{s}/score.json", {}).get("postprocess", {}).get(key, {})
            if pp:
                res = f"{pp['relion_postprocess_res_a']:.2f} ({pp['relion_postprocess_interp_a']:.2f})"
            m = sc.get(f"{s}/csbench_score.json", {}).get("maps", {}).get(key, {}).get("dock_once", {})
            if m:
                mm = f"{m.get('map_model_band_mean')} / {m.get('map_model_band_mean_common_mask')}"
        print(f"| {s} | {r['step']} | {r['program']}{' ' + r['tag'] if r.get('tag') else ''} | {npart} | {res} | {mm} "
              f"| {r.get('wall_s')} | {r.get('job_seconds')} |")


def publish(a):
    """The run record (a.set) as published in records/data (a.out): machine paths, host, user and GPU UUIDs as
    placeholders, process ids dropped, RELION command lines replaced by the shipped note.txt that holds them, relative
    run-folder paths rooted at <run dir>/. Numbers are not touched; anything still path-like is an error."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from public_record import leftovers, pathlike
    rec = json.load(open(a.set))
    home = os.path.expanduser("~")
    subs = [(os.path.normpath(a.root), "<run dir>"), (os.path.normpath(CS), "<data>/csrerun"),
            (os.path.normpath(MODELS), "<data>/models"), (os.path.normpath(TUTORIAL), "<data>/relion50/Tutorial5.0"),
            (os.path.dirname(os.path.normpath(a.relion)).rsplit("/", 1)[0], "<work>"), (home, "<home>")]
    uuids = {}
    for l in sh("nvidia-smi --query-gpu=index,uuid --format=csv,noheader").splitlines():
        i, u = [x.strip() for x in l.split(",")]
        uuids[u[:12]] = f"<gpu {i}>"
    jobs = "records/jobs/relion-compare/"

    def text(v):
        for old, new in subs:
            v = v.replace(old, new)
        v = re.sub(r"(?<![\w<>])/(?:mnt|scratch|home|data|tmp)\w*/[^\s\"']*/([^/\s\"']+)", r"<work>/<other>/\1", v)
        v = re.sub(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}|GPU-[0-9a-f]{8}-?",     # nvidia-smi numbers
                   lambda m: uuids.get(m.group(0)[:12], "<gpu>"), v)
        v = v.replace(rec.get("machine", {}).get("host", "\0"), "<host>")
        return re.sub(r"\b(of|user) " + re.escape(os.path.basename(home)) + r"\b", r"\1 <user>", v)

    def walk(x):
        if isinstance(x, dict):
            return {text(k): walk(v) for k, v in x.items() if k not in ("pid", "pids") and not k.endswith("_pid")}
        if isinstance(x, list):
            return [walk(v) for v in x]
        return text(x) if isinstance(x, str) else x
    host = rec.get("machine", {}).get("host")
    rec = walk(rec)
    if host:
        rec["machine"]["host"] = "<host>"
    for r in rec["rows"]:
        for k in ("note", "job_json"):
            if r.get(k):
                r[k] = jobs + os.path.basename(r[k])
        if r.get("invalid") and r.get("note"):     # its job files were kept apart when the arm ran again
            r["note"] = r["note"].replace("_note.txt", f"_{r['job'].rstrip('/').split('/')[-1]}_invalid_note.txt")
        if r["program"] == "RELION":
            base = f"<run dir>/relion/{r['set']}/"
            r["job"] = base + r["job"]
            r["options"] = {k: base + v if pathlike(v) and not v.startswith("<") else v for k, v in r["options"].items()}
            if r.get("command"):
                r["command"] = r["note"] + " (the command line, as RELION wrote it)"
        r["other_programs_on_gpu"] = [dict(what="another GPU process outside the GPU ledger", max_mib=o["max_mib"],
                                           seconds=o["seconds"]) for o in r.get("other_programs_on_gpu", [])]
        if not r["other_programs_on_gpu"]:
            del r["other_programs_on_gpu"]
        if r.get("gpu_log"):
            r["gpu_log"] = "not logged, or only in part (the GPU log began after this job started)"
        if r.get("mask_threshold_rule"):
            r["mask_threshold_rule"]["rule"] = r["mask_threshold_rule"]["rule"].replace("/", " ")
    rec["other_programs_on_gpu"] = [dict(what="another GPU process outside the GPU ledger", max_mib=v["max_mib"])
                                    for v in rec.get("other_programs_on_gpu", {}).values()]
    for k, sc in rec["scores"].items():
        if isinstance(sc.get("csbench"), str):
            sc["csbench"] = "<run dir>/" + sc["csbench"]
        for pp in (sc.get("postprocess") or {}).values():
            if isinstance(pp, dict) and pp.get("command"):
                ap_ = re.search(r"--angpix (\S+)", pp["command"]).group(1)
                pp["command"] = (f"relion_postprocess --mask <common mask> --i <half1> --i2 <half2> --o <out> "
                                 f"--angpix {ap_} --auto_bfac --autob_lowres 10")
    left = [(w, v) for w, v in leftovers(rec)]
    for w, v in left:
        print("LEFTOVER", w, v[:120])
    json.dump(rec, open(a.out, "w"), indent=1)
    print("wrote", a.out, "leftovers", len(left))
    if left:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd")
    ap.add_argument("set", nargs="?", default="")
    ap.add_argument("what", nargs="?", default="")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--relion", default=RELION)
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    a.arm = a.step = a.what
    if a.cmd == "record":
        a.out = a.set
        return record(a)
    if a.cmd == "table":
        return table(a)
    if a.cmd == "publish":
        a.out = a.what or "records/data/relion-compare.json"
        return publish(a)
    {"setup": setup, "celeris": celeris, "export": export, "relion": relion, "score": score, "score2d": score2d,
     "scoreim": scoreim}[a.cmd](a)


if __name__ == "__main__":
    main()
