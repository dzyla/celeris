# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A hybrid chain across programs on one public data set, every hand-off checked: cryoSPARC preprocessing and particles ->
Celeris Refine3D (local regularisation, the default) -> RELION (reconstruction at the exported poses, and a local
auto-refine from them) and cryoSPARC (Homogeneous Reconstruct Only at the exported poses) -> map-model FSC of every
map against one deposited model, beside the map of the same particles refined in cryoSPARC alone.

    # 1 cryoSPARC (cryosparc-tools logged in): a NEW project of its own; movies imported in two halves (two exposure
    #   groups, so optics groups travel through every hand-off), the gain's orientation (choose_cs_gain: Celeris's
    #   test on the raw frames in Celeris's environment, --celeris-python, and cryoSPARC's 8 flip / rotate
    #   combinations; refused unless both decide), Patch Motion, Patch CTF, Blob Picker, Extract, 2D, classes chosen by
    #   eye as templates, Template Picker, Extract, 2D, classes by eye, Ab-Initio (1 class), NU Refinement (SYM)
    python scripts/hybrid_interop.py cs --out OUT --master URL --hostname HOST --gpu N --movies 'DIR/*.tiff' \
        --gain GAIN.mrc --project-dir DIR --apix 0.885 --kv 200 --cs 1.4 --dose 30.6 --diameter 150 --box 320 \
        --sym D2 --celeris-python PY [--template-classes 0,1,... --keep-classes 2,4,...] [--gain-flip FX,FY,ROT]
    # 2 Celeris (a new project): ImportParticles of the 2D selection and of the NU particles (poses), Reconstruct at
    #   cryoSPARC's poses (sign check), Refine3D from the selection (reference_map = the ab-initio map), Refine3D from
    #   cryoSPARC's poses, ExportParticles
    python scripts/hybrid_interop.py celeris --out OUT --root PROJECT --gpus 2 --sym D2 --diameter 150
    # 3 back to cryoSPARC: Import Particle Stack of the export (particles_cryosparc.star), Homogeneous Reconstruct Only
    python scripts/hybrid_interop.py cs-back --out OUT --master URL --hostname HOST --gpu N
    # 4 back to RELION: relion_reconstruct per half set (rlnRandomSubset) + relion_postprocess, and relion_refine
    #   (auto-refine, local searches only) from the exported poses + relion_postprocess
    python scripts/hybrid_interop.py relion --out OUT --relion-bin DIR --gpu UUID [--threads 8]
    # 5 map-model FSC of every map (scripts/e2e_bench.score: model docked, masked map-model FSC, bands) + record
    python scripts/hybrid_interop.py score --out OUT --root PROJECT --model 6CVM --model-dir DIR \
        --record RECORD.json --case EMPIAR-10204

OUT/state.json keeps every job made (a rerun reuses finished ones). Every hand-off check (rows, uids, optics groups,
half sets, signs, poses) is written into it and into the record. The record (step 5) holds settings and numbers only
(scripts/public_record.public_arguments): no paths, host names or project names.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# cryoSPARC's gain parameters (gainref_flip_x, gainref_flip_y, gainref_rotate_num): rotations by 0 / 90 deg with every flip
# = the 8 orientations of a square whatever order cryoSPARC applies them in (rotate_num 2 / 3 = these with both flips)
CS_COMBOS = [(fx, fy, rot) for rot in (0, 1) for fx in (False, True) for fy in (False, True)]
# Celeris's orientation (preprocess.GAIN_ORIENT, applied to the gain file as read, frames in file row order) -> cryoSPARC's
# parameters, where the frame conventions agree; pure flips only (EMPIAR-10204 TIFF: flip y = flip y). Rotations: the
# cryoSPARC test below decides, this table is not asked.
CELERIS_TO_CS = {"as is": (False, False, 0), "flip y": (False, True, 0), "flip x": (True, False, 0),
                 "rotate 180": (True, True, 0)}
GAIN_RATIO = 0.25          # the chosen cryoSPARC orientation leaves at most this share of the next one's detector pattern
GAIN_FLOOR = 0.01          # ... and the next one leaves at least this much (-r, pattern_left): else the test does not decide


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class State:
    def __init__(self, out):
        os.makedirs(out, exist_ok=True)
        self.path = os.path.join(out, "state.json")
        self.d = json.load(open(self.path)) if os.path.exists(self.path) else dict(cs={}, celeris={}, relion={},
                                                                                     checks={}, timings={}, notes=[])

    def save(self):
        """Merged into the file as it is now: the steps run as separate processes (cryoSPARC's environment, Celeris's,
        RELION's), and one must not drop what another wrote since it started."""
        if os.path.exists(self.path):              # (in place: callers hold references to the sections)
            disk = json.load(open(self.path))
            for k, v in disk.items():
                if k not in self.d:
                    self.d[k] = v
                elif isinstance(v, dict) and isinstance(self.d[k], dict):
                    for kk, vv in v.items():
                        self.d[k].setdefault(kk, vv)
                elif k == "notes":
                    self.d[k][:] = list(dict.fromkeys(v + self.d[k]))
        with open(self.path + ".tmp", "w") as f:
            json.dump(self.d, f, indent=1, default=str)
        os.replace(self.path + ".tmp", self.path)

    def check(self, name, ok, **values):
        self.d["checks"][name] = dict(ok=bool(ok), **values)
        self.save()
        log(f"[check] {name}: {'ok' if ok else 'FAILED'} {json.dumps(values, default=str)[:400]}")

    def note(self, text):
        self.d["notes"].append(text)
        self.save()
        log("[note]", text)


# ------------------------------------------------------------------------------------------------ cryoSPARC
def combo_key(c):
    fx, fy, rot = c
    return f"fx{int(fx)}_fy{int(fy)}_rot{int(rot)}"


ORIENT = {"as is": lambda g: g, "flip y": lambda g: g[::-1], "flip x": lambda g: g[:, ::-1],     # (= preprocess
          "rotate 180": lambda g: g[::-1, ::-1], "transpose": lambda g: g.T,                         # .GAIN_ORIENT,
          "rotate 90": lambda g: __import__("numpy").rot90(g, 1),                                    # which imports
          "rotate 270": lambda g: __import__("numpy").rot90(g, 3),                                   # torch)
          "anti-transpose": lambda g: __import__("numpy").rot90(g, 2).T}


def to_grid(g, shape):
    """A gain at an image's grid: as is, or by an integer factor (each pixel repeated: a physical-pixel gain for
    upsampled EER / super-resolution frames; or block-averaged: micrographs Fourier-cropped by an integer); None
    when the grids are not so related (the caller refuses: no guess)."""
    import numpy as np
    g = np.asarray(g)
    if g.shape == tuple(shape):
        return g
    (gy, gx), (ny, nx) = g.shape, tuple(shape)
    if ny % gy == 0 and nx % gx == 0 and ny // gy == nx // gx:
        k = ny // gy
        return np.repeat(np.repeat(g, k, 0), k, 1)
    if gy % ny == 0 and gx % nx == 0 and gy // ny == gx // nx:
        k = gy // ny
        return g.reshape(ny, k, nx, k).mean((1, 3))
    return None


def highpass(x, n=31):
    """x minus its n-px box mean (= scipy.ndimage.uniform_filter, mode reflect; numpy only)."""
    import numpy as np
    x = np.asarray(x, np.float64)
    c = np.pad(np.pad(x, n // 2 + 1, mode="symmetric").cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    H, W = x.shape
    box = (c[n + 1:n + 1 + H, n + 1:n + 1 + W] - c[1:1 + H, n + 1:n + 1 + W] - c[n + 1:n + 1 + H, 1:1 + W]
           + c[1:1 + H, 1:1 + W]) / n ** 2
    return x - box


def pattern_left(mic, gain):
    """How much of the detector's pattern a corrected image keeps. A gain is the reciprocal of the sensitivity, so a
    corrected image is ~ applied / true gain: the uncorrected sensitivity shows as a NEGATIVE correlation of its
    high-passed values with the high-passed gain in the true orientation (a wrong one also adds its own pattern, r > 0;
    the right one leaves only the gain file's estimation noise, r > 0 with itself). Returns (largest -r over the 8
    orientations that fit the image's grid (to_grid), at least 0; {orientation: r}); (None, {}) when none fits."""
    import numpy as np
    hm = highpass(mic)
    border = (slice(16, -16), slice(16, -16))                  # (the reflect padding's edge)
    a = hm[border].ravel()
    out = {}
    for name, f in ORIENT.items():
        g = to_grid(np.asarray(f(np.asarray(gain, np.float64))), np.shape(mic))
        if g is not None:
            out[name] = round(float(np.corrcoef(a, highpass(g)[border].ravel())[0, 1]), 4)
    return (max(0.0, -min(out.values())), out) if out else (None, out)


def decide_gain(left):
    """left: cryoSPARC combo key -> the pattern its micrographs kept (None: the job could not run, e.g. a rotation of
    a non-square gain). (key, why): key None when the test does not decide (the caller refuses)."""
    ok = sorted((v, k) for k, v in left.items() if v is not None)
    if len(ok) < 2:
        return None, f"{len(ok)} orientation(s) could be tested: nothing to compare"
    (b, kb), (r, kr) = ok[0], ok[1]
    if r < GAIN_FLOOR:
        return None, (f"no orientation leaves the detector's pattern clearly (next best {kr}: pattern left {r:.4f} < {GAIN_FLOOR}): "
                      f"the gain carries too little pattern to tell its orientation on these movies")
    if b > GAIN_RATIO * r:
        return None, (f"{kb} (pattern left {b:.4f}) is not clearly better than {kr} ({r:.4f}; needs <= {GAIN_RATIO} x)")
    return kb, f"{kb}: pattern left {b:.4f}, next {kr}: {r:.4f}"


def celeris_gain_verdict(movies, gain_path):
    """Celeris's own orientation test on the raw frames (preprocess.orientation_scores, MotionCtf's rule: 16
    orientations - 8 flips / rotations, each also inverted - chosen on a third of the frames and judged on the
    other two thirds by the fixed pattern it takes away; z >= ORIENT_Z and a lead >= ORIENT_MARGIN_Z over the next
    distinct one), per movie; the gain read as MotionCtf reads it (MRC, DM4, TIFF / .gain) and fitted to the frames'
    grid as there (2x either way)."""
    from celeris import preprocess as pp
    gain = pp.read_gain(gain_path)
    rows = []
    for i, m in enumerate(movies):
        fr = pp.read_movie(m)
        sc = pp.orientation_scores(gain, fr)
        name = sc["scores"][0][0] if sc["scores"] else None
        rows.append(dict(movie=i + 1, name=name, z=round(float(sc["z"]), 1),
                         margin_z=round(float(sc["margin_z"]), 1), runner_up=sc["runner_up"], reason=sc["reason"],
                         frames=tuple(int(x) for x in fr.shape)))
    names = {r["name"] for r in rows}
    clear = all(r["name"] and not r["reason"] and r["z"] >= pp.ORIENT_Z and r["margin_z"] >= pp.ORIENT_MARGIN_Z
                for r in rows)
    name = rows[0]["name"] if clear and len(names) == 1 else None
    return dict(name=name, movies=rows, gain_shape=list(gain.shape), frame_shape=list(rows[0]["frames"][1:]),
                rule=f"preprocess.orientation_scores per movie: z >= {pp.ORIENT_Z:g}, lead >= {pp.ORIENT_MARGIN_Z:g}, "
                     f"the same orientation in every movie")


def cmd_gain_score(a):
    """(Celeris's environment) the Celeris verdict on --movies, and / or the pattern each cryoSPARC combination's
    micrographs kept (--mics: a JSON {combo key: [micrograph paths]}); JSON to --result."""
    import numpy as np
    from celeris import preprocess as pp
    from celeris.maputil import read_mrc
    out = {}
    if a.movies:
        out["celeris"] = celeris_gain_verdict(a.movies, a.gain)
    if a.mics:
        gain = pp.read_gain(a.gain)
        left = {}
        for k, paths in json.load(open(a.mics)).items():
            if not paths:
                left[k] = None
                continue
            m = np.mean([np.asarray(read_mrc(p)[0], np.float64).squeeze() for p in paths], 0)
            left[k] = pattern_left(m, gain)
        out["cryosparc"] = {k: (dict(max=v[0], by_orientation=v[1]) if v else None) for k, v in left.items()}
    with open(a.result, "w") as f:
        json.dump(out, f, indent=1)


def celeris_env(celeris_python, *args):
    """Run this script's gain-score step in Celeris's environment (cryoSPARC's tools run in their own)."""
    r = subprocess.run([celeris_python, os.path.abspath(__file__), "gain-score", *args], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"gain-score in Celeris's environment failed:\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}")


def choose_cs_gain(run, project_dir, imp, movies, gain, work, celeris_python, log=log):
    """The gain's orientation for cryoSPARC, or SystemExit with the reason (the user then states it).
    1. Celeris's own test on the raw frames of 4 movies (celeris_gain_verdict): must decide, and not ask for a
       gain to divide by (cryoSPARC multiplies).
    2. cryoSPARC: Import Movies + Patch Motion of the 4 movies with each of the 8 parameter combinations (the
       rotations only when the gain can be turned onto the frames: square, or stored transposed); the combination
       whose corrected micrographs keep the least of the gain's pattern (pattern_left, every orientation) must
       leave at most GAIN_RATIO of the next one's (decide_gain). Where Celeris's frame and cryoSPARC's agree
       (CELERIS_TO_CS, pure flips) the two must name the same combination.
    run(key, type, connections, params, gpu) runs one cryoSPARC job and raises on failure. Returns ((fx, fy, rot),
    record)."""
    os.makedirs(work, exist_ok=True)
    d = os.path.join(work, "gaintest_movies")
    os.makedirs(d, exist_ok=True)
    for f in movies[:4]:
        if not os.path.lexists(os.path.join(d, os.path.basename(f))):
            os.symlink(os.path.abspath(f), os.path.join(d, os.path.basename(f)))
    res = os.path.join(work, "gain_celeris.json")
    if not os.path.exists(res):
        celeris_env(celeris_python, "--gain", gain, "--movies", *movies[:4], "--result", res)
    cel = json.load(open(res))["celeris"]
    rec = dict(celeris=cel)
    if not cel["name"]:
        raise SystemExit("the gain's orientation: Celeris's test on the raw frames does not decide it "
                         f"({json.dumps(cel['movies'])}): state it (--gain-flip FX,FY,ROT) or leave the gain out")
    if cel["name"].endswith(", inverted"):
        raise SystemExit(f"the gain reference has to divide the frames ({cel['name']}): cryoSPARC multiplies by it - "
                         "give it 1 / gain")
    import numpy as np
    g, f = cel["gain_shape"], cel["frame_shape"]
    turnable = g[0] == g[1] or to_grid(np.zeros(g[::-1]), f) is not None      # (a turned gain must fit the frames)
    mics = {}
    for c in CS_COMBOS:
        k = combo_key(c)
        if c[2] and not turnable:
            mics[k] = []
            continue
        p = dict(imp, blob_paths=os.path.join(d, "*" + os.path.splitext(movies[0])[1]), gainref_flip_x=c[0],
                 gainref_flip_y=c[1], gainref_rotate_num=c[2])
        try:
            ji = run(f"gain_import_{k}", "import_movies", None, p, False)
            jm = run(f"gain_motion_{k}", "patch_motion_correction_multi", {"movies": (ji.uid, "imported_movies")}, None,
                     True)
            mics[k] = [os.path.join(project_dir, str(x)) for x in jm.load_output("micrographs")["micrograph_blob/path"]]
        except (RuntimeError, SystemExit) as e:                # (an orientation cryoSPARC cannot apply)
            log(f"[gain] {k}: {e}")
            mics[k] = []
    mf = os.path.join(work, "gain_mics.json")
    with open(mf, "w") as fh:
        json.dump(mics, fh)
    res2 = os.path.join(work, "gain_cryosparc.json")
    celeris_env(celeris_python, "--gain", gain, "--mics", mf, "--result", res2)
    left = json.load(open(res2))["cryosparc"]
    rec["cryosparc"] = left
    best, why = decide_gain({k: (v["max"] if v else None) for k, v in left.items()})
    rec["why"] = why
    if best is None:
        raise SystemExit(f"the gain's orientation: cryoSPARC's corrected micrographs do not decide it ({why}): state it "
                         "(--gain-flip FX,FY,ROT) or leave the gain out")
    combo = next(c for c in CS_COMBOS if combo_key(c) == best)
    expect = CELERIS_TO_CS.get(cel["name"])
    if expect is not None and combo_key(expect) != best and combo[2] == 0:
        raise SystemExit(f"the gain's orientation: Celeris's test on the raw frames says {cel['name']} "
                         f"({combo_key(expect)} in cryoSPARC's terms), cryoSPARC's micrographs {best}: they disagree")
    rec.update(chosen=best, agrees_with_celeris=(None if expect is None else combo_key(expect) == best))
    return combo, rec


def montage(j, png, project_dir):
    """The 2D class averages of a cryoSPARC job as one picture, numbered as cryoSPARC numbers them (blob/idx)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from cryosparc import mrc                       # (cryosparc-tools' own MRC reader: this runs in its environment)
    cav = j.load_output("class_averages")
    im = np.asarray(mrc.read(os.path.join(project_dir, str(cav["blob/path"][0])))[1])
    idx, res = np.asarray(cav["blob/idx"]).astype(int), np.asarray(cav["blob/res_A"], float)
    cls = np.asarray(j.load_output("particles")["alignments2D/class"]).astype(int)
    cnt = np.bincount(cls, minlength=int(idx.max()) + 1)
    cols = 10
    fig, ax = plt.subplots((len(idx) + cols - 1) // cols, cols, figsize=(2 * cols, 2.1 * ((len(idx) + cols - 1) // cols)))
    for k, a_ in enumerate(np.ravel(ax)):
        a_.axis("off")
        if k < len(idx):
            a_.imshow(im[idx[k]], cmap="gray")
            a_.set_title(f"{idx[k]}: {cnt[idx[k]]} p, {res[k]:.0f} A", fontsize=9)
    plt.tight_layout()
    plt.savefig(png, dpi=60)
    plt.close(fig)


class CS:
    """Jobs in one project and workspace of this script's own (found by title under project_dir, else made)."""

    def __init__(self, a, st):
        from cryosparc.tools import CryoSPARC
        self.a, self.st, self.rec = a, st, st.d["cs"]
        self.c = CryoSPARC(a.master)
        if not self.rec.get("project"):
            for p in self.c.find_projects():
                if p.model.title == a.title and str(p.model.project_dir).startswith(a.project_dir):
                    self.rec["project"] = p.uid
                    break
            else:
                os.makedirs(a.project_dir, exist_ok=True)
                self.rec["project"] = self.c.api.projects.create(
                    title=a.title, description="Celeris hybrid interop check (scripts/hybrid_interop.py)",
                    parent_dir=a.project_dir).uid
            st.save()
        self.P = self.rec["project"]
        p = self.c.find_project(self.P)
        assert p.model.title == a.title, f"{self.P} is {p.model.title!r}, not this script's {a.title!r}"
        if not self.rec.get("workspace"):
            self.rec["workspace"] = self.c.create_workspace(self.P, "hybrid interop").uid
            st.save()
        self.W = self.rec["workspace"]
        self.rec.setdefault("jobs", {})
        self.dir = str(p.dir)

    def run(self, key, typ, conn=None, params=None, gpu=True):
        r = self.rec["jobs"].get(key)
        if r and r.get("status") == "completed":
            return self.c.find_job(self.P, r["uid"])
        if r and r.get("status") in ("queued", "launched", "started", "running", "waiting"):
            j = self.c.find_job(self.P, r["uid"])
        else:
            j = self.c.create_job(self.P, self.W, typ, connections=conn or {}, params=params or {}, title=key)
            self.rec["jobs"][key] = r = dict(uid=j.uid, type=typ, params=params or {}, status="queued")
            self.st.save()
            j.queue(hostname=self.a.hostname, gpus=[int(self.a.gpu)]) if gpu else j.queue(hostname=self.a.hostname)
            log(f"[cs] {key} {j.uid} {typ} queued")
        s = j.wait_for_done()
        m = self.c.find_job(self.P, j.uid).model
        sec = (m.completed_at - m.started_at).total_seconds() if m.completed_at and m.started_at else None
        r.update(status=str(s), seconds=sec)
        self.st.save()
        log(f"[cs] {key} {j.uid} {s} {sec} s")
        if str(s) != "completed":
            raise SystemExit(f"cryoSPARC {key} {j.uid} ended {s}: {self.tail(j.uid)}")
        return j

    def tail(self, uid, n=12):
        try:
            return "\n".join(str(getattr(e, "text", e))[:300] for e in list(self.c.api.jobs.get_event_logs(self.P, uid))[-n:])
        except Exception as e:                                 # noqa: BLE001
            return f"(no event log: {e})"

    def events(self, uid):
        try:
            return [str(getattr(e, "text", "")) for e in self.c.api.jobs.get_event_logs(self.P, uid)]
        except Exception:                                      # noqa: BLE001
            return []

    def volume_files(self, j):
        """Half maps, mask, map, pixel size and cryoSPARC's reported FSC 0.143 resolution of a refinement job."""
        v = j.load_output("volume")
        fields = list(v.fields())
        path = lambda f: os.path.join(self.dir, str(v[f][0])) if f in fields else None        # noqa: E731
        out = dict(map=path("map/path"), half1=path("map_half_A/path"), half2=path("map_half_B/path"),
                   mask=path("mask_fsc/path") or path("mask_fsc_auto/path") or path("mask_refine/path"),
                   apix=float(v["map/psize_A"][0]) if "map/psize_A" in fields else None)
        # cryoSPARC's own gold-standard resolution: the job record's radwn_resmask_A (FSC 0.143 in its tightened mask;
        # its event log has it only as a plot)
        try:
            k = re.findall(r'"radwn_resmask_A"\s*:\s*([0-9.]+)', open(os.path.join(self.dir, j.uid, "job.json")).read())
            if k:
                out["resolution_a"] = round(float(k[-1]), 3)
        except OSError:
            pass
        return out


def cmd_cs(a):
    import numpy as np
    st = State(a.out)
    s = CS(a, st)
    rec = s.rec
    movies = sorted(glob.glob(a.movies))
    if len(movies) < 8:
        raise SystemExit(f"{len(movies)} movies at {a.movies}")
    # the movies in two halves, each a folder of links: two Import Movies jobs = two exposure groups
    halves = []
    for k, part in enumerate((movies[: len(movies) // 2], movies[len(movies) // 2:])):
        d = os.path.join(a.out, f"movies_{k + 1}")
        os.makedirs(d, exist_ok=True)
        for f in part:
            if not os.path.lexists(os.path.join(d, os.path.basename(f))):
                os.symlink(f, os.path.join(d, os.path.basename(f)))
        halves.append(os.path.join(d, "*" + os.path.splitext(movies[0])[1]))
    imp = dict(psize_A=a.apix, accel_kv=a.kv, cs_mm=a.cs, total_dose_e_per_A2=a.dose, gainref_path=a.gain)
    if a.gain_flip:                                # the user's statement (recorded), no test
        rec["gain_flip"] = [bool(int(x)) for x in a.gain_flip.split(",")[:2]] + [int(a.gain_flip.split(",")[2])]
        rec["gain_test"] = dict(stated_by_user=a.gain_flip)
    elif a.gain and rec.get("gain_test", {}).get("version") != 2:
        old = rec.get("gain_flip")
        flip, gt = choose_cs_gain(lambda k, t, c, p, g: s.run(k, t, c, p, g), s.dir, imp, movies, a.gain,
                                  os.path.join(a.out, "gaintest"), a.celeris_python)
        rec["gain_test"] = dict(gt, version=2)
        rec["gain_flip"] = list(flip)
        st.save()
        if old is not None and list(old) != list(flip):
            raise SystemExit(f"the gain test now says {flip}, the chain was run with {old}: start the chain again")
    fx, fy, rot = rec.get("gain_flip") or (False, False, 0)
    imp.update(gainref_flip_x=bool(fx), gainref_flip_y=bool(fy), gainref_rotate_num=int(rot))
    j1 = s.run("import_1", "import_movies", params=dict(imp, blob_paths=halves[0]), gpu=False)
    j2 = s.run("import_2", "import_movies", params=dict(imp, blob_paths=halves[1]), gpu=False)
    groups = sorted({int(x) for j in (j1, j2) for x in j.load_output("imported_movies")["mscope_params/exp_group_id"]})
    rec["exposure_groups"] = groups
    st.save()
    j_mc = s.run("motion", "patch_motion_correction_multi", {"movies": [(j1.uid, "imported_movies"),
                                                                       (j2.uid, "imported_movies")]})
    j_ctf = s.run("ctf", "patch_ctf_estimation_multi", {"exposures": (j_mc.uid, "micrographs")})
    j_pk = s.run("pick", "blob_picker_gpu", {"micrographs": (j_ctf.uid, "exposures")},
                 dict(diameter=round(0.7 * a.diameter), diameter_max=round(a.diameter)))
    j_ex = s.run("extract", "extract_micrographs_multi", {"micrographs": (j_ctf.uid, "exposures"),
                                                          "particles": (j_pk.uid, "particles")},
                 dict(box_size_pix=int(a.box)))
    j_c2 = s.run("class2d", "class_2D_new", {"particles": (j_ex.uid, "particles")})
    montage(j_c2, os.path.join(a.out, "cs_class2d_round1.png"), s.dir)
    if not a.template_classes:
        raise SystemExit(f"look at {a.out}/cs_class2d_round1.png and give --template-classes (the user's Select 2D)")
    # round 2, as cryoSPARC's tutorial: the chosen classes as templates, Template Picker, Extract, 2D, the user's choice
    tcls = [int(x) for x in a.template_classes.split(",")]
    if not rec.get("templates", {}).get("uid") or rec["templates"]["classes"] != tcls:
        cav = j_c2.load_output("class_averages")
        t = cav.mask(np.isin(np.asarray(cav["blob/idx"]).astype(int), tcls))
        uid = s.c.save_external_result(s.P, s.W, t, type="template", name="templates",
                                       title=f"Select 2D (user, by eye): templates {a.template_classes}")
        rec["templates"] = dict(uid=uid, classes=tcls, n=len(t))
        st.save()
    j_tp = s.run("template_pick", "template_picker_gpu", {"micrographs": (j_ctf.uid, "exposures"),
                                                          "templates": (rec["templates"]["uid"], "templates")},
                 dict(diameter=round(a.diameter)))
    j_ex2 = s.run("extract_2", "extract_micrographs_multi", {"micrographs": (j_ctf.uid, "exposures"),
                                                             "particles": (j_tp.uid, "particles")},
                  dict(box_size_pix=int(a.box)))
    j_c22 = s.run("class2d_2", "class_2D_new", {"particles": (j_ex2.uid, "particles")})
    montage(j_c22, os.path.join(a.out, "cs_class2d_round2.png"), s.dir)
    if not a.keep_classes:
        raise SystemExit(f"look at {a.out}/cs_class2d_round2.png and give --keep-classes (the user's Select 2D)")
    keep = [int(x) for x in a.keep_classes.split(",")]
    if not rec.get("select", {}).get("uid") or rec["select"]["classes"] != keep:
        parts = j_c22.load_output("particles")
        cls = np.asarray(parts["alignments2D/class"]).astype(int)
        sel = parts.mask(np.isin(cls, keep))
        uid = s.c.save_external_result(s.P, s.W, sel, type="particle", name="particles",
                                       title=f"Select 2D (user, by eye): classes {a.keep_classes}")
        rec["select"] = dict(uid=uid, classes=keep, particles=len(sel), of=len(parts))
        rec["jobs"].pop("abinit", None)
        rec["jobs"].pop("nu", None)
        st.save()
    sel_uid = rec["select"]["uid"]
    j_ab = s.run("abinit", "homo_abinit", {"particles": (sel_uid, "particles")})
    j_nu = s.run("nu", "nonuniform_refine_new", {"particles": (sel_uid, "particles"),
                                                 "volume": (j_ab.uid, "volume_class_0")}, dict(refine_symmetry=a.sym))
    # cryoSPARC's half sets and the rows NU Refinement kept (its particles output; particles_rejected beside it), for
    # the Celeris step's comparison (that environment has no cryosparc-tools)
    pn, pr = j_nu.load_output("particles"), j_nu.load_output("particles_rejected")
    np.savez(os.path.join(a.out, "cs_nu_split.npz"), split=np.asarray(pn["alignments3D/split"]).astype(int),
             path=np.asarray([os.path.basename(str(x)) for x in pn["blob/path"]]), idx=np.asarray(pn["blob/idx"]))
    rec["nu_rows"] = dict(particles=len(pn), rejected=len(pr), input=rec["select"]["particles"])
    v_ab = j_ab.load_output("volume_class_0")
    nu_csg = os.path.join(s.dir, j_nu.uid, f"{j_nu.uid}_particles.csg")
    for _ in range(60):                              # (the job's .csg files appear shortly after it completes)
        if os.path.exists(nu_csg):
            break
        time.sleep(2)
    rec.setdefault("files", {}).update(project_dir=s.dir, nu=s.volume_files(j_nu),     # (cs-back adds "back")
                        abinit_map=os.path.join(s.dir, str(v_ab["map/path"][0])),
                        select_csg=sorted(glob.glob(os.path.join(s.dir, sel_uid, "*.csg"))), nu_csg=[nu_csg])
    st.save()
    log("[cs] done", json.dumps(rec["files"], default=str)[:600])


def cmd_cs_back(a):
    """The Celeris export into cryoSPARC: Import Particle Stack (particles_cryosparc.star: v5.0 refuses a .cs there),
    then Homogeneous Reconstruct Only at the exported poses, in the same project."""
    import numpy as np
    st = State(a.out)
    s = CS(a, st)
    exp = st.d["celeris"]["export_dir"]
    star = os.path.join(exp, "particles_cryosparc.star")
    data = next(os.path.join(exp, x) for x in ("stacks_corrected", "stacks_white", "stacks") if os.path.isdir(os.path.join(exp, x)))
    imp = s.run("back_import", "import_particles", params=dict(particle_meta_path=star, particle_blob_path=data), gpu=False)
    d = imp.load_output("imported_particles")
    cs_exp = np.load(os.path.join(exp, "particles.cs"))
    st.check("celeris_to_cs_import", len(d) == len(cs_exp), rows=len(d), exported=len(cs_exp),
             sign=sorted(set(np.asarray(d["blob/sign"]).tolist())),
             exposure_groups=sorted(set(np.asarray(d["ctf/exp_group_id"]).astype(int).tolist())),
             star_fields=sorted(set(f.split("/")[0] for f in d.fields())))
    j = s.run("back_reconstruct", "homo_reconstruct", {"particles": (imp.uid, "imported_particles")},
              dict(refine_symmetry=a.sym))
    p = j.load_output("particles")
    fields = list(p.fields())
    split = np.asarray(p["alignments3D/split"]).astype(int) if "alignments3D/split" in fields else None
    st.d["cs"]["files"]["back"] = s.volume_files(j)
    st.d["cs"]["back_split_counts"] = np.bincount(split).tolist() if split is not None else None
    st.save()
    # cryoSPARC's halves = the exported ones? Import Particle Stack gives new uids and file names (a uid prefix): the
    # rows are the export's in its order - shown by the slice and the defocus of every row - and the export's split is
    # its .cs's (rlnRandomSubset 1 / 2 = alignments3D/split 0 / 1)
    if split is not None:
        n = min(len(p), len(cs_exp))
        rows = bool(len(p) == len(cs_exp)
                    and (np.asarray(p["blob/idx"]).astype(int) == np.asarray(cs_exp["blob/idx"]).astype(int)).all()
                    and np.allclose(np.asarray(p["ctf/df1_A"], float), np.asarray(cs_exp["ctf/df1_A"], float), atol=0.5))
        same = np.asarray(split[:n]) == np.asarray(cs_exp["alignments3D/split"][:n]).astype(int)
        st.check("cs_back_half_sets", rows and bool(same.all()), same_rows_in_order=rows, same_half=int(same.sum()),
                 of=len(p))


# ------------------------------------------------------------------------------------------------ Celeris
def cmd_celeris(a):
    import numpy as np
    import celeris as cel
    st = State(a.out)
    files = st.d["cs"]["files"]
    rec = st.d["celeris"]
    prj = cel.open(a.root, create=True)
    gpus = [int(g) for g in a.gpus.split(",")] if a.gpus else None

    def job(key, typ, inputs=None, settings=None, inline=False):
        if rec.get(key):
            r = prj.job(rec[key])
            if r.status in ("queued", "running", "waiting"):
                log(f"[celeris] {key} job {r.id} {r.status}: waiting for it")
                r.wait(log=False)
                r = prj.job(rec[key])
            if r.status == "finished":
                return r
        t0 = time.time()
        r = prj.run(typ, inputs or {}, settings or {}, label=f"interop {key}", gpus=None if inline else gpus,
                    inline=inline, log=False)
        rec[key] = r.id
        st.d["timings"][f"celeris_{key}"] = round(time.time() - t0, 1)
        st.save()
        log(f"[celeris] {key} job {r.id} {r.type} {r.status} {st.d['timings'][f'celeris_{key}']} s")
        if r.status != "finished":
            raise SystemExit(f"Celeris {key} job {r.id} {r.status}: {r.log(tail=15)}")
        return r

    sel_csg = files["select_csg"][0]
    nu_csg = files["nu_csg"][0]
    imp_sel = job("import_select", "ImportParticles", settings=dict(path=sel_csg, particle_a=a.diameter))
    imp_nu = job("import_nu", "ImportParticles", settings=dict(path=nu_csg, particle_a=a.diameter, sym=a.sym))
    # hand-off 1 checks: rows, optics groups, contrast, poses and half sets as cryoSPARC wrote them
    ext_sel, ext_nu = (prj.job(j.summary["particles_job"]) for j in (imp_sel, imp_nu))   # the Extract jobs it made
    rec["particles_jobs"] = dict(select=ext_sel.id, nu=ext_nu.id)
    rec["import_summaries"] = {k: {x: j.summary.get(x) for x in ("particles", "micrographs", "box", "apix", "images",
                                                                 "inverted", "ctf", "optics_groups")}
                               for k, j in (("select", imp_sel), ("nu", imp_nu))}
    st.save()
    p_sel, p_nu = ext_sel.particles(), imp_nu.particles()
    n_sel_cs = st.d["cs"]["select"]["particles"]
    st.check("cs_to_celeris_rows", len(p_sel) == n_sel_cs, imported=len(p_sel), cryosparc=n_sel_cs)
    og = sorted(p_sel["optics_group"].unique().tolist()) if "optics_group" in p_sel else None
    st.check("cs_to_celeris_optics_groups", og is not None and len(og) == len(st.d["cs"]["exposure_groups"]),
             celeris=og, cryosparc=st.d["cs"]["exposure_groups"])
    sign = sorted(p_sel["sign"].unique().tolist()) if "sign" in p_sel else None
    st.check("cs_to_celeris_contrast", sign in ([1], [-1]), sign=sign, inverted=imp_sel.summary.get("inverted"),
             note="decided from the data on import (one sign for the set); the Reconstruct check below confirms it")
    # the NU particles: every row of cryoSPARC's output (NU Refinement's own rejects are not in it: nu_rows), each in
    # cryoSPARC's half set (matched by image: the stack file and its index; Celeris's uids are its own)
    sp = np.load(os.path.join(a.out, "cs_nu_split.npz"))
    cs_half = {(str(f), int(i)): int(h) for f, i, h in zip(sp["path"], sp["idx"], sp["split"])}
    ours = [(cs_half.get((os.path.basename(str(f)), int(i))), int(h))
            for f, i, h in zip(p_nu["stack_path"], p_nu["slice"], p_nu["half"])]
    matched = [x for x in ours if x[0] is not None]
    rows = st.d["cs"].get("nu_rows") or {}
    st.check("cs_to_celeris_half_sets", len(matched) == len(p_nu) == len(cs_half) and all(c == o for c, o in matched),
             rows=len(p_nu), cryosparc_rows=len(cs_half), matched_by_image=len(matched),
             same_half=sum(c == o for c, o in matched), other_half=sum(c != o for c, o in matched),
             cryosparc_nu_rows=rows, note="NU Refinement's rejected rows are in its particles_rejected output, not "
             "in the .csg imported: the import drops none")
    # pose sign check: Celeris Reconstruct at cryoSPARC's NU poses vs cryoSPARC's own NU map
    rec_nu = job("reconstruct_cs_poses", "Reconstruct", inputs=dict(particles=ext_nu.id, poses=imp_nu.id),
                 settings=dict(sym=a.sym))
    # the hybrid arm: Refine3D (local_reg on by default) of the 2D selection from cryoSPARC's ab-initio map (a file:
    # reference_map), the poses searched; and a continuation of cryoSPARC's NU refinement from its poses and map
    ref = job("refine3d", "Refine3D", inputs=dict(particles=ext_sel.id),
              settings=dict(sym=a.sym, reference_map=files["abinit_map"]))
    summ = lambda r: dict({k: r.summary.get(k) for k in ("resolution_a", "resolution_interp_a", "resolution_regularised_a",
                                                          "start", "particles", "duplicates_removed",
                                                          "orientation_change_over_10deg", "seconds")},
                          half_sets=(r.summary.get("validation") or {}).get("split"),
                          half_set_status=(r.summary.get("validation") or {}).get("status"))      # noqa: E731
    st.d["celeris"]["refine3d_summary"] = summ(ref)
    st.d["celeris"]["reconstruct_summary"] = {k: rec_nu.summary.get(k) for k in ("resolution_a", "particles")}
    # Celeris's reconstruction at cryoSPARC's poses against cryoSPARC's own map (same grid): correlation inside
    # cryoSPARC's FSC mask after a low-pass (the raw voxels differ by its filtering and the solvent: r ~0.3 even when
    # right), the z-mirror of ours as the control a sign error in the poses would land near, and the map-map FSC
    import celeris as cel
    from celeris.maputil import read_mrc
    v_cs, apix_cs = read_mrc(files["nu"]["map"])
    m_cs = read_mrc(files["nu"]["mask"])[0] if files["nu"].get("mask") else None
    h1, h2, apix = rec_nu.half_maps()
    v_c = 0.5 * (np.asarray(h1, np.float32) + np.asarray(h2, np.float32))
    vals = {}
    if v_cs.shape == v_c.shape and m_cs is not None:
        inside = np.asarray(m_cs) > 0.5
        for res in (8.0, 4.0):
            A, B = lowpass(np.asarray(v_cs, np.float32), apix, res), lowpass(v_c, apix, res)
            vals[f"cc_in_mask_{res:g}A"] = round(float(np.corrcoef(A[inside], B[inside])[0, 1]), 4)
            vals[f"cc_in_mask_{res:g}A_z_mirror_control"] = round(float(np.corrcoef(A[inside], B[::-1][inside])[0, 1]), 4)
        vals["map_map_fsc05_a"] = round(float(cel.fsc(v_cs, v_c, apix, mask=m_cs, threshold=0.5).resolution_a), 3)
    vals["celeris_reconstruct_resolution_a"] = rec_nu.summary.get("resolution_a")
    st.check("cs_poses_in_celeris", vals.get("cc_in_mask_4A", 0) > 0.9, **vals)
    exp = job("export", "ExportParticles", inputs=dict(particles=ref.id), settings=dict(format="both", stacks="link"),
              inline=True)
    rec["export_dir"] = os.path.join(prj.root, "jobs", exp.name, "export")
    if not os.path.isdir(rec["export_dir"]):
        raise SystemExit(f"ExportParticles job {exp.id}: no folder {rec['export_dir']}")
    st.save()
    log("[celeris] export at", rec["export_dir"])
    # a continuation of cryoSPARC's NU refinement in Celeris (local, from its poses and map): beside the hybrid arm
    ref_cs = job("refine3d_cs_poses", "Refine3D", inputs=dict(particles=ext_nu.id, poses=imp_nu.id),
                 settings=dict(sym=a.sym, reference_map=files["nu"]["map"]))
    st.d["celeris"]["refine3d_cs_poses_summary"] = summ(ref_cs)
    # pose_change (used on RELION's poses below) on a known case: Refine3D's own measure of how far its poses moved
    # from cryoSPARC's (orientation_change_over_10deg / _deg_median) must come out of it again
    m = imp_nu.particles().merge(ref_cs.particles(), on="uid", suffixes=("_c", "_r"))
    for sfx in "cr":
        m = m.rename(columns={f"{x}_{sfx}": f"rlnAngle{x.capitalize()}_{sfx}" for x in ("rot", "tilt", "psi")})
        m[f"rlnOriginXAngst_{sfx}"], m[f"rlnOriginYAngst_{sfx}"] = m[f"shift_x_a_{sfx}"], m[f"shift_y_a_{sfx}"]
    pc = pose_change(m, a.sym)
    want = (ref_cs.summary.get("orientation_change_over_10deg"), ref_cs.summary.get("orientation_change_deg_median"))
    st.check("pose_change_matches_refine3d", abs(pc["over_10deg_share"] - want[0]) < 0.002
             and abs(pc["angle_median_deg"] - want[1]) < 0.02, pose_change=pc, refine3d_over_10deg=want[0],
             refine3d_median_deg=want[1])
    st.check("cs_half_sets_kept_in_celeris_refine3d", st.d["celeris"]["refine3d_cs_poses_summary"]["half_sets"] == "kept",
             **{k: st.d["celeris"]["refine3d_cs_poses_summary"][k] for k in ("half_sets", "half_set_status")})
    st.save()


def lowpass(v, apix, res_a):
    """A hard low-pass of a cubic map to res_a."""
    import numpy as np
    n = v.shape[0]
    f = np.fft.fftfreq(n)
    k = np.sqrt(f[:, None, None] ** 2 + f[None, :, None] ** 2 + np.fft.rfftfreq(n)[None, None, :] ** 2) * n
    F = np.fft.rfftn(v)
    F[k > n * apix / res_a] = 0
    return np.fft.irfftn(F, v.shape).astype(np.float32)


# ------------------------------------------------------------------------------------------------ RELION
def cmd_relion(a):
    import numpy as np
    from celeris import star as starmod
    st = State(a.out)
    exp = st.d["celeris"]["export_dir"]
    src = os.path.join(exp, "particles.star")
    work = os.path.join(a.out, "relion")
    os.makedirs(work, exist_ok=True)
    blocks = starmod.read_star(src)
    opt, parts = blocks["optics"], blocks["particles"]
    st.check("celeris_to_relion_star", "rlnRandomSubset" in parts and "rlnAngleRot" in parts,
             particles=len(parts), optics_groups=len(opt), half_counts=parts["rlnRandomSubset"].astype(int)
             .value_counts().sort_index().tolist() if "rlnRandomSubset" in parts else None,
             optics_columns=sorted(opt.columns.tolist()), image_size=opt["rlnImageSize"].tolist(),
             pixel=opt["rlnImagePixelSize"].tolist())
    rb = lambda n: os.path.join(a.relion_bin, n)                                               # noqa: E731
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu or "")
    apix = float(opt["rlnImagePixelSize"].iloc[0])

    def run(key, cmd, cwd=work):
        if st.d["relion"].get(key, {}).get("rc") == 0:
            return
        t0 = time.time()
        with open(os.path.join(work, f"{key}.log"), "w") as f:
            rc = subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
        st.d["relion"][key] = dict(rc=rc, seconds=round(time.time() - t0, 1), cmd=[os.path.basename(cmd[0])] + cmd[1:])
        st.save()
        log(f"[relion] {key} rc {rc} {st.d['relion'][key]['seconds']} s")
        if rc:
            raise SystemExit(f"RELION {key} failed: see {work}/{key}.log")

    for h in (1, 2):
        run(f"reconstruct_half{h}", [rb("relion_reconstruct"), "--i", src, "--o", f"rec_half{h}.mrc", "--subset", str(h),
                                    "--ctf", "--sym", a.sym, "--j", str(a.threads)])
    # the mask: Celeris's refinement mask (the same grid), so the postprocess is comparable
    import celeris as cel
    prj = cel.open(a.root)
    mk, _ = prj.job(st.d["celeris"]["refine3d"]).mask()
    from celeris.maputil import write_mrc
    write_mrc(os.path.join(work, "mask.mrc"), np.asarray(mk, np.float32), apix)
    run("postprocess_reconstruct", [rb("relion_postprocess"), "--i", "rec_half1.mrc", "--i2", "rec_half2.mrc",
                                    "--mask", "mask.mrc", "--angpix", f"{apix}", "--auto_bfac", "--o", "pp_rec/postprocess"],)
    st.d["relion"]["files"] = dict(rec=(os.path.join(work, "rec_half1.mrc"), os.path.join(work, "rec_half2.mrc")),
                                   mask=os.path.join(work, "mask.mrc"))
    b = starmod.read_star(os.path.join(work, "pp_rec/postprocess.star"))
    st.d["relion"]["results"] = dict(reconstruct=dict(resolution_a=float(b["general"]["rlnFinalResolution"].iloc[0])))
    # the same half sets and the same maps? relion_reconstruct's half k against Celeris's half k (and the other one)
    r1, r2 = (cel.read_mrc(os.path.join(work, f"rec_half{h}.mrc"))[0] for h in (1, 2))
    c1, c2, _ = prj.job(st.d["celeris"]["refine3d"]).half_maps()
    f05 = lambda x, y: round(float(cel.fsc(x, y, apix, mask=mk, threshold=0.5).resolution_a), 3)    # noqa: E731
    same, other = (f05(r1, c1), f05(r2, c2)), (f05(r1, c2), f05(r2, c1))
    st.check("relion_reconstruct_is_celeris_halves", max(same) < 1.1 * 2 * apix and min(other) > max(same),
             fsc05_same_half_a=same, fsc05_other_half_a=other, nyquist_a=round(2 * apix, 3),
             relion_postprocess_a=st.d["relion"]["results"]["reconstruct"]["resolution_a"],
             celeris_refine3d_a=prj.job(st.d["celeris"]["refine3d"]).summary.get("resolution_a"))
    st.save()
    if a.no_refine:
        return
    os.makedirs(os.path.join(work, "refine"), exist_ok=True)
    # one RELION step after Celeris: 3D auto-refine with local searches only, from the exported poses and the Celeris map
    ref_map = os.path.join(work, "celeris_map.mrc")
    m, ap = prj.job(st.d["celeris"]["refine3d"]).map("map")
    write_mrc(ref_map, np.asarray(m, np.float32), ap)
    run("refine_local", ["mpirun", "-n", "3", rb("relion_refine_mpi"), "--o", "refine/run", "--auto_refine",
                         "--split_random_halves",
                         "--i", src, "--ref", ref_map, "--ini_high", "8", "--ctf", "--sym", a.sym,
                         "--particle_diameter", str(int(a.particle_mask)), "--zero_mask", "--flatten_solvent",
                         "--solvent_mask", "mask.mrc", "--solvent_correct_fsc", "--healpix_order", "4",
                         "--auto_local_healpix_order", "4", "--offset_range", "3", "--offset_step", "2",
                         "--firstiter_cc", "--pool", "30", "--pad", "2", "--j", str(a.threads), "--gpu", "",
                         "--dont_combine_weights_via_disc", "--low_resol_join_halves", "40", "--norm", "--scale",
                         "--oversampling", "1"])   # (ExportParticles' IMPORT.txt command, with the solvent mask)
    run("postprocess_refine", [rb("relion_postprocess"), "--i", "refine/run_half1_class001_unfil.mrc", "--mask",
                               "mask.mrc", "--angpix", f"{apix}", "--auto_bfac", "--o", "pp_refine/postprocess"])
    out = {}
    for k, pp in (("reconstruct", "pp_rec/postprocess.star"), ("refine_local", "pp_refine/postprocess.star")):
        b = starmod.read_star(os.path.join(work, pp))
        g = b.get("general")
        out[k] = dict(resolution_a=float(g["rlnFinalResolution"].iloc[0]) if g is not None else None)
    st.d["relion"]["results"] = out
    st.d["relion"]["files"] = dict(rec=(os.path.join(work, "rec_half1.mrc"), os.path.join(work, "rec_half2.mrc")),
                                   refine=(os.path.join(work, "refine/run_half1_class001_unfil.mrc"),
                                           os.path.join(work, "refine/run_half2_class001_unfil.mrc")),
                                   mask=os.path.join(work, "mask.mrc"))
    # RELION's refined poses against Celeris's: how far did the local refinement move them?
    try:
        rd = starmod.read_star(os.path.join(work, "refine/run_data.star"))["particles"]
        name = lambda df: df["rlnImageName"].astype(str).map(                                  # noqa: E731
            lambda x: x.split("@")[0].lstrip("0") + "@" + os.path.basename(x.split("@")[-1]))    # (a copy elsewhere)
        m_ = parts.assign(k=name(parts)).merge(rd.assign(k=name(rd)), on="k", suffixes=("_c", "_r"))
        if len(m_) != len(parts):
            raise ValueError(f"{len(m_)} of {len(parts)} particles matched by image name")
        st.d["relion"]["half_sets_kept"] = bool((m_["rlnRandomSubset_c"].astype(int) == m_["rlnRandomSubset_r"].astype(int)).all())
        st.d["relion"]["pose_change"] = pose_change(m_, a.sym)
    except Exception as e:                                     # noqa: BLE001
        st.note(f"RELION pose comparison not made: {e}")
    st.save()


def pose_change(m, sym):
    """Angle (deg; the smallest over the point group's mates, A g against B: RELION's convention) and shift (A)
    between Celeris's and RELION's poses: median, 80th / 90th percentiles, share beyond 10 deg."""
    import numpy as np
    from celeris.abinitio import euler_to_matrix, symmetry_ops

    def mats(df, s):
        e = [df[f"rlnAngle{x}_{s}"].to_numpy(float) for x in ("Rot", "Tilt", "Psi")]
        return euler_to_matrix(*e).double().numpy()
    A, B = mats(m, "c"), mats(m, "r")
    G = np.asarray(symmetry_ops(sym), float)
    best = None
    for g in G:
        tr = np.einsum("nij,jk,nik->n", A, g, B)               # trace(A g B^T)
        ang = np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))
        best = ang if best is None else np.minimum(best, ang)
    dx = m["rlnOriginXAngst_c"].astype(float) - m["rlnOriginXAngst_r"].astype(float)
    dy = m["rlnOriginYAngst_c"].astype(float) - m["rlnOriginYAngst_r"].astype(float)
    sh = np.hypot(dx, dy)
    return dict(n=len(m), angle_median_deg=round(float(np.median(best)), 3), angle_p80_deg=round(float(np.percentile(best, 80)), 3),
                angle_p90_deg=round(float(np.percentile(best, 90)), 3), over_10deg_share=round(float((best > 10).mean()), 4),
                shift_median_a=round(float(np.median(sh)), 3), shift_p90_a=round(float(np.percentile(sh, 90)), 3))


# ------------------------------------------------------------------------------------------------ scores + record
def half_fsc_same_mask(st, root, mask_path):
    """Corrected masked FSC 0.143 / 0.5 (A; cel.fsc: phase randomisation as RELION's PostProcess) of every arm's half
    maps in ONE mask (the Celeris refinement's, the same grid): the half-map numbers side by side, whatever mask each
    program reports with."""
    import celeris as cel
    mk = cel.read_mrc(mask_path)[0] if mask_path else None
    out = {}
    f, rl = st.d["cs"]["files"], st.d["relion"].get("files") or {}
    pairs = dict(cryosparc_nu=(f["nu"]["half1"], f["nu"]["half2"]))
    if f.get("back"):
        pairs["cryosparc_reconstruct_celeris_poses"] = (f["back"]["half1"], f["back"]["half2"])
    for k in ("rec", "refine"):
        if rl.get(k):
            pairs[f"relion_{k}"] = tuple(rl[k])
    prj = cel.open(root)
    for k, name in (("reconstruct_cs_poses", "celeris_reconstruct_cs_poses"), ("refine3d", "celeris_refine3d_localreg"),
                    ("refine3d_cs_poses", "celeris_refine3d_localreg_from_cs_poses")):
        if st.d["celeris"].get(k):
            h1, h2, _ = prj.job(st.d["celeris"][k]).half_maps()
            pairs[name] = (h1, h2)
    for name, (p1, p2) in pairs.items():
        h1, apix = (cel.read_mrc(p1) if isinstance(p1, str) else (p1, None))
        h2 = cel.read_mrc(p2)[0] if isinstance(p2, str) else p2
        apix = apix or float(st.d["cs"]["files"]["nu"]["apix"])
        if mk is not None and mk.shape != h1.shape:
            out[name] = dict(note=f"grid {h1.shape} differs from the mask's {mk.shape}")
            continue
        r = cel.fsc(h1, h2, apix, mask=mk)
        r5 = cel.fsc(h1, h2, apix, mask=mk, threshold=0.5)
        out[name] = dict(fsc0143_a=round(float(r.resolution_a), 3), fsc05_a=round(float(r5.resolution_a), 3))
        log(f"[score] half maps {name}: {out[name]}")
    return out


def cmd_score(a):
    import e2e_bench
    from public_record import public_arguments
    st = State(a.out)
    f = st.d["cs"]["files"]
    rl = st.d["relion"].get("files") or {}
    mask = rl.get("mask") or ""
    # every arm's map-model scores (one docking each), kept in OUT/scores_cache.json so that an arm added later is the
    # only one scored again; the cryoSPARC and RELION half maps all in the Celeris refinement's mask (same grid)
    halves = dict(cryosparc_nu=(f["nu"]["half1"], f["nu"]["half2"]))
    if f.get("back"):
        halves["cryosparc_reconstruct_celeris_poses"] = (f["back"]["half1"], f["back"]["half2"])
    for k in ("rec", "refine"):
        if rl.get(k):
            halves[f"relion_{k}"] = tuple(rl[k])
    arms = {name: ([], [f"{name}=" + ",".join(list(h) + ([mask] if mask else []))]) for name, h in halves.items()}
    for k, name in (("reconstruct_cs_poses", "celeris_reconstruct_cs_poses"), ("refine3d", "celeris_refine3d_localreg"),
                    ("refine3d_cs_poses", "celeris_refine3d_localreg_from_cs_poses")):
        if st.d["celeris"].get(k):
            arms[name] = ([st.d["celeris"][k]], [])
    cfg = dict(model=a.model, model_dir=a.model_dir, bands=[[8, 5], [5, 4], [4, 3.5], [3.5, 3.0]])
    cache_f = os.path.join(a.out, "scores_cache.json")
    cache = json.load(open(cache_f)) if os.path.exists(cache_f) else {}
    bands = None
    for name, (jobs, specs) in arms.items():
        if name in cache and not a.rescore:
            continue
        res = e2e_bench.score(cfg, a.root, jobs, specs, os.path.join(a.out, f"scores_{name}.json"), hold=not a.no_hold)
        r = dict(res["rows"][0], name=name)
        for k in ("job", "dock_log", "type"):
            r.pop(k, None)
        cache[name] = r
        bands = res["bands"]
        with open(cache_f, "w") as fh:
            json.dump(cache, fh, indent=1, default=float)
    rows = [cache[n] for n in arms if n in cache]
    half = half_fsc_same_mask(st, a.root, mask)
    reported = dict(cryosparc_nu=f["nu"].get("resolution_a"), cryosparc_reconstruct_celeris_poses=(f.get("back") or {}).get("resolution_a"),
                    celeris_refine3d_localreg=(st.d["celeris"].get("refine3d_summary") or {}).get("resolution_a"),
                    relion_rec=(st.d["relion"].get("results") or {}).get("reconstruct", {}).get("resolution_a"),
                    relion_refine=(st.d["relion"].get("results") or {}).get("refine_local", {}).get("resolution_a"))
    cs_jobs = {k: dict(type=v["type"], seconds=v.get("seconds")) for k, v in st.d["cs"].get("jobs", {}).items()}
    out = dict(record="hybrid interop check", script="scripts/hybrid_interop.py", date=time.strftime("%F"),
               arguments=public_arguments(a, case=a.case),
               data=dict(case=a.case, model=a.model, note="RELION tutorial movies (24, EMPIAR-10204 subset); model "
                         "6CVM (beta-galactosidase, other data, independent of these particles)"),
               chain=["cryoSPARC: Import Movies (2 exposure groups, gain orientation tested) -> Patch Motion -> Patch CTF "
                      "-> Blob Picker -> Extract -> 2D -> classes by eye as templates -> Template Picker -> Extract -> 2D "
                      "-> classes by eye -> Ab-Initio (1 class) -> NU Refinement",
                      "Celeris: ImportParticles (.csg) -> Refine3D (local_reg on, start = cryoSPARC's ab-initio map, "
                      "poses searched) -> ExportParticles (.star + .cs); beside it: Reconstruct and Refine3D from "
                      "cryoSPARC's NU poses (its half sets)",
                      "RELION: relion_reconstruct per half + relion_postprocess; relion_refine local auto-refine + postprocess",
                      "cryoSPARC: Import Particle Stack (Celeris export) -> Homogeneous Reconstruct Only"],
               gain_test=st.d["cs"].get("gain_test"), exposure_groups=st.d["cs"].get("exposure_groups"),
               select=st.d["cs"].get("select"), checks=st.d["checks"], reported_resolution_a=reported,
               celeris_refine3d=st.d["celeris"].get("refine3d_summary"),
               celeris_refine3d_cs_poses=st.d["celeris"].get("refine3d_cs_poses_summary"),
               relion_pose_change=st.d["relion"].get("pose_change"), relion_half_sets_kept=st.d["relion"].get("half_sets_kept"),
               cryosparc_jobs=cs_jobs, celeris_seconds={k: v for k, v in st.d["timings"].items()},
               relion_seconds={k: v.get("seconds") for k, v in st.d["relion"].items() if isinstance(v, dict) and "rc" in v},
               half_fsc_same_mask=half, bands=bands or cfg["bands"], scores=rows, notes=st.d["notes"])
    with open(a.record, "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    log("[score] record", a.record)
    from public_record import leftovers
    for where, v in leftovers(out):
        log("[score] path-like value in the record:", where, v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("cs", "cs-back", "celeris", "relion", "score"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--sym", default="D2")
        if name in ("cs", "cs-back"):
            p.add_argument("--master", required=True)
            p.add_argument("--hostname", required=True)
            p.add_argument("--gpu", type=int, required=True)
            p.add_argument("--project-dir", default="")
            p.add_argument("--title", default="Celeris interop check (untimed)")
        if name == "cs":
            p.add_argument("--movies", required=True)
            p.add_argument("--gain", default="")
            p.add_argument("--apix", type=float, required=True)
            p.add_argument("--kv", type=float, required=True)
            p.add_argument("--cs", type=float, required=True)
            p.add_argument("--dose", type=float, required=True)
            p.add_argument("--diameter", type=float, required=True)
            p.add_argument("--box", type=int, required=True)
            p.add_argument("--template-classes", default="", help="round-1 2D classes (cryoSPARC numbers) chosen by eye "
                           "as Template Picker templates")
            p.add_argument("--keep-classes", default="", help="round-2 2D classes chosen by eye (the Select 2D)")
            p.add_argument("--gain-flip", default="", help="FX,FY,ROT: cryoSPARC's gain parameters as the user states "
                           "them (no test)")
            p.add_argument("--celeris-python", default=os.environ.get("CELERIS_PYTHON", ""),
                           help="the Python of an environment with Celeris (the gain test reads movies and gains there)")
        if name in ("celeris", "relion", "score"):
            p.add_argument("--root", required=True)
        if name == "celeris":
            p.add_argument("--gpus", default="")
            p.add_argument("--diameter", type=float, required=True)
        if name == "relion":
            p.add_argument("--relion-bin", required=True)
            p.add_argument("--gpu", default="", help="a GPU UUID for relion_refine (CUDA_VISIBLE_DEVICES)")
            p.add_argument("--threads", type=int, default=8)
            p.add_argument("--particle-mask", type=float, default=200.0)
            p.add_argument("--no-refine", action="store_true", help="stop after the reconstruction (no GPU needed)")
        if name == "score":
            p.add_argument("--model", required=True)
            p.add_argument("--model-dir", required=True)
            p.add_argument("--record", required=True)
            p.add_argument("--case", required=True)
            p.add_argument("--rescore", action="store_true", help="score every arm again (default: only new ones)")
            p.add_argument("--no-hold", action="store_true", help="no GPU hold (CELERIS_DEVICE=cpu, or a hold kept "
                           "by the caller)")
    g = sub.add_parser("gain-score")
    g.add_argument("--gain", required=True)
    g.add_argument("--movies", nargs="*", default=[])
    g.add_argument("--mics", default="")
    g.add_argument("--result", required=True)
    a = ap.parse_args()
    if a.cmd == "gain-score":
        return cmd_gain_score(a)
    if a.cmd == "cs" and a.gain and not a.gain_flip and not a.celeris_python:
        ap.error("--celeris-python (or CELERIS_PYTHON) is needed for the gain test, or state --gain-flip")
    if a.cmd in ("cs", "cs-back") and not a.project_dir:
        a.project_dir = os.path.join(os.path.abspath(a.out), "cs_project")
    {"cs": cmd_cs, "cs-back": cmd_cs_back, "celeris": cmd_celeris, "relion": cmd_relion, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
