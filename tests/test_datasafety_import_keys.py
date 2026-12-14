# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Data safety: ImportParticles hashes each particle's uid from the input's float64 coordinates
(x micrograph pixel size), while its table holds float32 positions and a particle's key (Project.particle_keys:
stem:x:y to 0.1 A) is made from those. At pixel sizes where the product sits on a 0.05 A rounding edge the key's
position hashes to another uid, and Project.find(key) (MCP `find`) found nothing for up to 38 % of the particles
(1.35 A/px). The stored uids stay as they are (selections and poses of existing jobs hold them); find() now looks a
key up by position among its micrograph's particles when its hash names no particle. Failed on the code as reviewed.

    CELERIS_DEVICE=cpu pytest -q tests/test_datasafety_import_keys.py
"""
import os

import mrcfile
import numpy as np
import pandas as pd

from celeris.importparticles import _uids, import_particles
from celeris.project import Project
from celeris.star import write_star

APIX_MIC = 1.35


def _star(d, coords, box=32):
    os.makedirs(os.path.join(d, "Extract"))
    rng = np.random.default_rng(0)
    with mrcfile.new(os.path.join(d, "Extract/mic0.mrcs")) as f:
        f.set_data(rng.normal(size=(len(coords), box, box)).astype(np.float32))
        f.voxel_size = 2.0
    rows = [dict(rlnImageName=f"{i + 1:06d}@Extract/mic0.mrcs", rlnMicrographName="MotionCorr/mic0.mrc",
                 rlnCoordinateX=float(x), rlnCoordinateY=float(y), rlnDefocusU=15000.0, rlnDefocusV=14500.0,
                 rlnDefocusAngle=30.0, rlnOpticsGroup=1) for i, (x, y) in enumerate(coords)]
    optics = pd.DataFrame(dict(rlnOpticsGroupName=["opticsGroup1"], rlnOpticsGroup=[1], rlnVoltage=[300.0],
                               rlnSphericalAberration=[2.7], rlnAmplitudeContrast=[0.1], rlnImagePixelSize=[2.0],
                               rlnImageSize=[box], rlnImageDimensionality=[2], rlnMicrographPixelSize=[APIX_MIC]))
    write_star(os.path.join(d, "particles.star"), dict(optics=optics, particles=pd.DataFrame(rows)))
    return os.path.join(d, "particles.star")


def test_every_imported_particle_is_found_by_its_key(tmp_path):
    # coordinates (px) whose position in A rounds to another 0.1 A from float32 than from float64
    edge = [c for c in np.arange(100.0, 1500.0, 1.0)
            if f"{round(c * APIX_MIC, 1):.1f}" != f"{np.round(np.float64(np.float32(c * APIX_MIC)), 1):.1f}"]
    assert len(edge) >= 12
    coords = [(edge[i], 200.0 + 60 * i) for i in range(6)] + [(300.0 + 60 * i, 210.0) for i in range(6)]
    star = _star(str(tmp_path / "relion"), coords)
    prj = Project(str(tmp_path / "prj"))
    ex = prj.job(import_particles(prj, star, particle_a=40, invert="no", log=lambda *a: None))   # noise images
    p = prj.particles(ex)
    assert len(p) == len(coords)
    fp = prj.movies()["fingerprint"].iloc[0]
    xy64 = np.asarray(coords, np.float64) * APIX_MIC
    assert set(p["uid"]) == set(_uids(np.full(len(coords), fp), xy64))      # stored uids: as they always were
    keys = prj.particle_keys(p)
    lost = [k for k, u in zip(keys, p["uid"]) if prj.find(str(k)).get("uid") != int(u)]
    assert not lost, f"{len(lost)} of {len(keys)} imported particles not found by their key: {lost[:3]}"
    hit = prj.find(str(keys[0]))
    assert hit["extractions"][0]["job"] == ex.name and str(hit["key"]) == str(keys[0])
    assert prj.find(f"{p['stem'].iloc[0]}:1.0:1.0") == {}                     # a key at no particle: nothing
