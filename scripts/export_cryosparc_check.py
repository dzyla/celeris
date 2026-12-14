# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The ExportParticles .cs into cryoSPARC, for when the host is reachable; run where cryosparc-tools is installed
(an environment of its own) with the export folder visible to the cryoSPARC master. It writes ONLY to the project and workspace given
(the benchmark's: P2 W1), and queues on the lane / GPU given. Import Particle Stack (via particles_cryosparc.star; v5.0 refuses a .cs), then
Homogeneous Reconstruct Only at the exported poses; prints each job's result.

    python scripts/export_cryosparc_check.py EXPORT_FOLDER --project P2 --workspace W1 \
        --host HOST --url http://HOST:39000 --gpu 0 [--sym D2] [--dry]

--dry reads the .cs with cryosparc.dataset.Dataset and checks its fields against the ones a real cryoSPARC job writes, and
stops there (no connection). The login token comes from cryosparc-tools' own configuration, never from here.
"""
import argparse
import os
import sys

import numpy as np

# fields and shapes of a real Import Particle Stack output (CS-torah1/J1/imported_particles_0000.cs, v4), and defaults
REAL = {"uid": ("<u8", ()), "blob/path": (None, ()), "blob/idx": ("<u4", ()), "blob/shape": ("<u4", (2,)), "blob/psize_A": ("<f4", ()),
        "blob/sign": ("<f4", ()), "blob/import_sig": ("<u8", ()), "ctf/type": (None, ()), "ctf/exp_group_id": ("<u4", ()),
        "ctf/accel_kv": ("<f4", ()), "ctf/cs_mm": ("<f4", ()), "ctf/amp_contrast": ("<f4", ()), "ctf/df1_A": ("<f4", ()),
        "ctf/df2_A": ("<f4", ()), "ctf/df_angle_rad": ("<f4", ()), "ctf/phase_shift_rad": ("<f4", ()), "ctf/scale": ("<f4", ()),
        "ctf/scale_const": ("<f4", ()), "ctf/shift_A": ("<f4", (2,)), "ctf/tilt_A": ("<f4", (2,)), "ctf/trefoil_A": ("<f4", (2,)),
        "ctf/tetra_A": ("<f4", (4,)), "ctf/anisomag": ("<f4", (4,)), "ctf/bfactor": ("<f4", ()),
        "location/micrograph_uid": ("<u8", ()), "location/exp_group_id": ("<u4", ()), "location/micrograph_path": (None, ()),
        "location/micrograph_shape": ("<u4", (2,)), "location/micrograph_psize_A": ("<f4", ()),
        "location/center_x_frac": ("<f4", ()), "location/center_y_frac": ("<f4", ())}
REAL_3D = {"alignments3D/split": ("<u4", ()), "alignments3D/shift": ("<f4", (2,)), "alignments3D/pose": ("<f4", (3,)),
           "alignments3D/psize_A": ("<f4", ()), "alignments3D/class_posterior": ("<f4", ()), "alignments3D/class": ("<u4", ()),
           "alignments3D/alpha": ("<f4", ()), "alignments3D/weight": ("<f4", ())}


def dry(path):
    a = np.load(path)
    names = set(a.dtype.names)
    want = dict(REAL)
    if "alignments3D/pose" in names:
        want.update(REAL_3D)
    bad = [k for k in want if k not in names]
    for k, (t, sh) in want.items():
        if k in names and t is not None and (a.dtype[k].base.str != t or a.dtype[k].shape != sh):
            bad.append(f"{k}: {a.dtype[k]} vs {t} {sh}")
    print("fields missing or of another type:", bad or "none")
    print("rows", len(a), "uids unique", len(np.unique(a["uid"])) == len(a), "anisomag 0", bool((a["ctf/anisomag"] == 0).all()),
          "ctf/type", a["ctf/type"][0], "blob/sign", np.unique(a["blob/sign"]), "blob/idx from", int(a["blob/idx"].min()))
    print("blob/path example", a["blob/path"][0])
    try:
        from cryosparc.dataset import Dataset
        d = Dataset.load(path)
        print("cryosparc.dataset.Dataset.load: ok,", len(d), "rows,", len(d.fields()), "fields;", d.prefixes())
    except ImportError:
        print("cryosparc-tools is not installed here: Dataset.load not run")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("--project", default="P2")
    ap.add_argument("--workspace", default="W1")
    ap.add_argument("--host", required=True, help="the cryoSPARC lane / host name")
    ap.add_argument("--url", required=True, help="the cryoSPARC base URL")
    ap.add_argument("--gpu", type=int, default=3)
    ap.add_argument("--sym", default="C1")
    ap.add_argument("--stacks", default="", help="default: stacks_corrected/, else stacks_white/, else stacks/")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    cs = os.path.join(os.path.abspath(a.export), "particles.cs")
    if dry(cs) or a.dry:
        sys.exit(0 if a.dry else 1)
    if a.project != "P2":
        sys.exit("this check writes only to the benchmark project P2")
    from cryosparc.tools import CryoSPARC
    star = os.path.join(os.path.abspath(a.export), "particles_cryosparc.star")
    data = a.stacks or next(os.path.join(os.path.abspath(a.export), x) for x in ("stacks_corrected", "stacks_white", "stacks")
                            if os.path.isdir(os.path.join(os.path.abspath(a.export), x)))
    c = CryoSPARC(a.url)

    def once(typ, conn=None, params=None, gpus=None):
        j = c.create_job(a.project, a.workspace, typ, connections=conn or {}, params=params or {}, title=f"export check {typ}")
        j.queue(hostname=a.host, gpus=gpus) if gpus else j.queue(lane="default")
        s_ = j.wait_for_done()
        print(typ, j.uid, s_, flush=True)
        if s_ != "completed":
            sys.exit(1)
        return j
    imp = once("import_particles", params=dict(particle_meta_path=star, particle_blob_path=data))
    d = imp.load_output("imported_particles")
    print("imported rows:", len(d), "blob/sign", np.unique(d["blob/sign"]), "df1", d["ctf/df1_A"][:3])
    if "alignments3D/pose" in np.load(cs).dtype.names:
        once("homo_reconstruct", {"particles": (imp.uid, "imported_particles")}, dict(refine_symmetry=a.sym), gpus=[a.gpu])
    sys.exit(0)


if __name__ == "__main__":
    main()
