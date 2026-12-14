# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""How well markers take a domain out of a mask, against a deposited model: the voxels taken out of the masked density
vs those whose nearest atom is in the domain's chains (no atom within 12 A: not counted). Clicks are placed from the model
on the density's surface: far = beyond the domain's far end, near = on its side towards the rest, each = on every other
chain. Reports IoU / share of the domain left / share of the rest lost, and the oracle's best with the older tools
(Voronoi segments, one exclude sphere; they know the answer, the markers do not). CPU.

    python scripts/maskmarker_eval.py --half1 emd_46600_half_map_1.mrc --half2 emd_46600_half_map_2.mrc \\
        --map emd_46600.mrc --model 9d72.cif --domain H,L --res 3.3
    # several copies: --domain C,E --domain G,H
"""
import argparse
import time

import mrcfile
import numpy as np
import torch
from scipy import ndimage, spatial

from celeris import masking as mk, modelval as mv


def read(path):
    with mrcfile.open(path, permissive=True) as f:
        return f.data.copy().astype(np.float32)


def surface_point(core, vox, p):
    """As a click: the density's surface voxel nearest a point (A, x y z)."""
    zz = np.argwhere(core & ~ndimage.binary_erosion(core))[:, ::-1] * vox
    return zz[np.argmin(((zz - p) ** 2).sum(1))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--half1", required=True)
    ap.add_argument("--half2", required=True)
    ap.add_argument("--map", required=True, help="the deposited map (its header's pixel size and origin)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--domain", action="append", required=True, help="chains of one copy of the domain, e.g. H,L")
    ap.add_argument("--res", type=float, default=3.3)
    ap.add_argument("--radius", type=float, default=5.0)
    a = ap.parse_args()

    h1, h2 = read(a.half1), read(a.half2)
    with mrcfile.open(a.map, permissive=True, header_only=True) as f:
        apix = float(f.voxel_size.x)
        origin = np.array([f.header.nxstart, f.header.nystart, f.header.nzstart]) * apix + \
            np.array([f.header.origin.x, f.header.origin.y, f.header.origin.z])
    m = mv.read_model(a.model)
    lp_a = min(15.0, max(8.0, 1.5 * a.res))
    nb, vox = mk._grid(h1.shape[0], apix, lp_a)
    lp = mk._lowpass(mk._resize(torch.as_tensor(0.5 * (h1 + h2)), nb), vox, lp_a)
    sd = mk.noise_sigma(torch.as_tensor(h1), torch.as_tensor(h2), nb, vox, lp_a)
    thr = max(5 * sd, 0.03 * float(lp.max()))
    core, _ = mk.mask_core(lp, vox, thr)

    xyz, chain = m.xyz - origin, np.asarray(m.chain)
    groups = [g.split(",") for g in a.domain]
    in_domain = np.isin(chain, [c for g in groups for c in g])
    zz = np.argwhere(core)
    d, i = spatial.cKDTree(xyz).query(zz[:, ::-1] * vox)
    truth = np.zeros(core.shape, np.int8)                # 1 the domain, 2 the rest, 0 no atom near
    truth[tuple(zz[d < 12].T)] = np.where(in_domain[i[d < 12]], 1, 2)
    dom, rest = truth == 1, truth == 2

    def score(left):
        gone = core & ~left
        return (float((gone & (dom | rest) & dom).sum() / max(((gone & (dom | rest)) | dom).sum(), 1)),
                float((left & dom).sum() / max(dom.sum(), 1)), float((gone & rest).sum() / max(rest.sum(), 1)))

    centre = xyz[~in_domain].mean(0)
    far, near = [], []
    for g in groups:
        f = xyz[np.isin(chain, g)]
        r = np.linalg.norm(f - centre, axis=1)
        far.append(surface_point(core, vox, f[np.argmax(r)]))
        near.append(surface_point(core, vox, f[np.argsort(r)[len(r) // 8]]))
    each = [surface_point(core, vox, xyz[chain == c].mean(0)) for c in sorted(set(chain[~in_domain].tolist()))]
    mark = lambda act, ps: [f"{act} domain {p[0]:.1f} {p[1]:.1f} {p[2]:.1f} {a.radius}" for p in ps]
    print(f"grid {nb}, {vox:.2f} A voxel, threshold {thr:.4g}; IoU / domain left / rest lost")
    for name, marks in (("remove far", mark("remove", far)), ("remove near", mark("remove", near)),
                        ("remove far + near", mark("remove", far + near)),
                        ("remove far + keep each", mark("remove", far) + mark("keep", each)),
                        ("remove far + near + keep each", mark("remove", far + near) + mark("keep", each)),
                        ("keep each", mark("keep", each))):
        t0 = time.perf_counter()
        info = {}
        left = mk.apply_edits(core, lp, vox, thr, marks, (), info)
        print(f"  {name:30s} %.3f / %.3f / %.3f  {time.perf_counter() - t0:.2f} s {info['edit_notes'] or ''}" % score(left))

    lab = mk.segment_map(None, vox, core, vox, lp, n_max=12)
    out = [i for i in range(1, lab.max() + 1) if ((lab == i) & dom).sum() > ((lab == i) & rest).sum()]
    print(f"  {'oracle: best 12 segments':30s} %.3f / %.3f / %.3f" % score(core & ~np.isin(lab, out)))
    best = (-1, None)
    fc = xyz[in_domain].mean(0)
    u = (fc - centre) / np.linalg.norm(fc - centre)
    for r in range(10, 70, 2):
        for sh in np.linspace(0, 40, 9):
            ball = mk._region(nb, vox, {"sphere": [*(fc + u * sh), r]}, "cpu").numpy()
            s = score(core & ~ball)
            if s[0] > best[0]:
                best = (s[0], s, r)
    print(f"  {'oracle: best exclude sphere':30s} %.3f / %.3f / %.3f  (r {best[2]} A)" % best[1])


if __name__ == "__main__":
    main()
