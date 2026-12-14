# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Image-level check of the measured model: render a marker tilt series with forward_model.project (non-zero axis
angles, offsets, level angles, movement and volume-warp grids), let WarpTools reconstruct / export it with the same
XML parameters and locate the markers in its outputs.

Steps (run in order; prepare.sh and the WarpTools runs go in between, see run_validation.sh):
  render   --config C --edits E --out DIR          images + mdoc + truth; the XML angle / dose lists are predicted
                                                   from the mdoc as ts_import writes them (spec 6.1)
  apply    --dir DIR --name N --edits E            writes the edits into DIR/warp_tiltseries/N.xml (copy kept as
                                                   N.imported.xml) after checking angles and doses
  points   --dir DIR --name N --apix A             STAR files with the marker positions for ts_export_particles
  recon    --dir DIR --name N --vol V --apix A     locate markers in a reconstruction -> residual vs (X + D/2) / a
  export2d --dir DIR --name N --star S             locate the marker in every tilt of each exported 2D series
  export3d --dir DIR --name N --star S             locate the marker in each exported subtomogram
Each check appends a record to DIR/validation.json (paths replaced, see public_record).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import forward_model as fm  # noqa: E402
from locate import fit2d, fit3d  # noqa: E402
from simulate import markers_of, mdoc_text, read_mrc, render, write_mrc  # noqa: E402


def xml_lists(cfg):
    """ts_import (default, without --dont_invert): XML angle = -mdoc angle, tilts sorted by XML angle descending,
    dose = acquisition index x dose per tilt (spec 6.1)."""
    t = np.asarray(cfg["tilts"], float)
    order = np.argsort(-(-t), kind="stable")                # descending XML angle = ascending mdoc angle
    return -t[order], np.arange(len(t))[order] * cfg["dose_per_tilt"], order


def dims_a(cfg):
    tx, ty, tz = [float(v) for v in cfg["tomo_dimensions"].split("x")]
    return (cfg["width"] * cfg["apix"], cfg["height"] * cfg["apix"]), (tx * cfg["apix"], ty * cfg["apix"],
                                                                       tz * cfg["apix"])


def cmd_render(a):
    cfg = json.loads(Path(a.config).read_text())
    edits = json.loads(Path(a.edits).read_text())
    out = Path(a.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "mdoc").mkdir(parents=True, exist_ok=True)
    ang, dose, order = xml_lists(cfg)
    img, vol = dims_a(cfg)
    m = markers_of(cfg)
    xml = dict(edits, angles=ang.tolist(), dose=dose.tolist())
    pos = fm.project(m, xml, img, vol)                       # (P, T, 2) Angstrom, XML order
    rng = np.random.default_rng(cfg.get("seed", 0))
    files = []
    name = cfg["name"]
    for k, t in enumerate(cfg["tilts"]):                    # acquisition order k; XML index of it:
        i = int(np.where(order == k)[0][0])
        px = np.stack([cfg["width"] / 2 + pos[:, i, 0] / cfg["apix"], cfg["height"] / 2 + pos[:, i, 1] / cfg["apix"]], 1)
        fn = f"{name}_{k + 1:03d}_{t:.1f}.mrc"
        write_mrc(out / "frames" / fn, render(px, cfg, rng), cfg["apix"])
        files.append(fn)
    (out / "mdoc" / f"{name}.mrc.mdoc").write_text(mdoc_text(name, cfg, files))
    (out / f"{name}_truth.json").write_text(json.dumps({"config": cfg, "markers_a": m.tolist(), "edits": edits,
                                                         "xml_angles": ang.tolist(), "xml_dose": dose.tolist()}))
    print(f"rendered {len(files)} tilts, {len(m)} markers")


def cmd_apply(a):
    from evalmodel import Series
    from run_experiments import apply
    d = Path(a.dir)
    truth = json.loads((d / f"{a.name}_truth.json").read_text())
    xml_path = d / "warp_tiltseries" / f"{a.name}.xml"
    keep = d / "warp_tiltseries" / f"{a.name}.imported.xml"
    if not keep.exists():
        keep.write_bytes(xml_path.read_bytes())
    xml_path.write_bytes(keep.read_bytes())               # always edit the imported state
    s = Series(d, a.name)
    ang, dose = np.array(s.base.tilts("Angles")), np.array(s.base.tilts("Dose"))
    assert np.allclose(ang, truth["xml_angles"]) and np.allclose(dose, truth["xml_dose"]), "ts_import lists differ"
    edits = {} if a.zero else json.loads(Path(a.edits).read_text())
    apply(s.edit(), edits).write(xml_path)
    print("XML angles / doses as predicted; edits written" if edits else "XML reset to the imported state")


def cmd_points(a):
    d = Path(a.dir)
    truth = json.loads((d / f"{a.name}_truth.json").read_text())
    img, vol = dims_a(truth["config"])
    m = np.asarray(truth["markers_a"])
    px = (m + np.asarray(vol) / 2) / a.apix          # tomogram pixel coordinates, 0 = centre of the first voxel
    lines = ["", "data_", "", "loop_", "_rlnCoordinateX #1", "_rlnCoordinateY #2", "_rlnCoordinateZ #3",
             "_rlnMicrographName #4"]
    lines += [f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {a.name}.tomostar" for p in px]
    Path(a.out).write_text("\n".join(lines) + "\n")


def record(d, rec):
    f = Path(d) / "validation.json"
    data = json.loads(f.read_text()) if f.exists() else []
    data.append(rec)
    f.write_text(json.dumps(data, indent=1))


def cmd_recon(a):
    d = Path(a.dir)
    truth = json.loads((d / f"{a.name}_truth.json").read_text())
    img, vol = dims_a(truth["config"])
    v, _ = read_mrc(a.vol)
    nz, ny, nx = v.shape
    m = np.asarray(truth["markers_a"])
    sig = truth["config"]["sigma_a"] / a.apix
    res, amp, wid = [], [], []
    for X, Y, Z in m:
        g = ((X + vol[0] / 2) / a.apix, (Y + vol[1] / 2) / a.apix, (Z + vol[2] / 2) / a.apix)
        f = fit3d(v, g, r=4, sigma=sig)
        res.append([(f[0] - g[0]) * a.apix, (f[1] - g[1]) * a.apix, (f[2] - g[2]) * a.apix])
        amp.append(f[3])
        wid.append(f[4] * a.apix)
    res = np.array(res)
    rec = {"check": "reconstruction", "label": a.label, "angpix": a.apix, "volume_shape_zyx": [nz, ny, nx],
           "expected_shape_rule": [int(2 * round(D / (2 * a.apix))) for D in vol[::-1]],
           "n_markers": len(m), "residual_mean_a": res.mean(0).round(4).tolist(),
           "residual_max_abs_a": np.abs(res).max(0).round(4).tolist(),
           "marker_amplitude_median": float(np.median(amp)), "marker_sigma_median_a": float(np.median(wid))}
    print(json.dumps(rec))
    record(d, rec)


def _star_rows(path):
    """Rows of the loop that holds _rlnImageName (STAR blocks parsed one loop at a time)."""
    labels, rows, best = [], [], ([], [])
    for line in Path(path).read_text().splitlines() + ["loop_"]:
        s = line.strip()
        if s.startswith(("loop_", "data_")):
            if "_rlnImageName" in labels and rows:
                best = (labels, rows)
            labels, rows = [], []
        elif s.startswith("_"):
            labels.append(s.split()[0])
        elif s and labels and not s.startswith("#"):
            f = s.split()
            if len(f) == len(labels):
                rows.append(dict(zip(labels, f)))
    return best


def cmd_export2d(a):
    d = Path(a.dir)
    star = Path(a.star)
    labels, rows = _star_rows(star)
    key = "_rlnImageName"
    offs = []
    for r in rows:
        path = r[key]
        stack = path.split("@")[-1] if "@" in path else path
        st = star.parent / stack if not Path(stack).is_absolute() else Path(stack)
        img, _ = read_mrc(st)
        idx = range(img.shape[0])
        for k in idx:
            b = img.shape[1]
            f = fit2d(img[k], (b / 2, b / 2), r=6, sigma=1.5)
            if f is not None and f[4] < 0.3:
                offs.append([f[0] - img.shape[2] / 2, f[1] - b / 2])
    offs = np.array(offs)
    rec = {"check": "export_2d", "label": a.label, "n_images": len(offs),
           "offset_from_box_centre_px_mean": offs.mean(0).round(4).tolist(),
           "offset_from_box_centre_px_max_abs": np.abs(offs).max(0).round(4).tolist()}
    print(json.dumps(rec))
    record(d, rec)


def cmd_export3d(a):
    d = Path(a.dir)
    star = Path(a.star)
    labels, rows = _star_rows(star)
    offs = []
    for r in rows:
        p = r["_rlnImageName"]
        v, _ = read_mrc(star.parent / p if not Path(p).is_absolute() else p)
        n = v.shape[0]
        f = fit3d(v, (n / 2, n / 2, n / 2), r=4, sigma=1.5)
        offs.append([f[0] - n / 2, f[1] - n / 2, f[2] - n / 2])
    offs = np.array(offs)
    rec = {"check": "export_3d", "label": a.label, "n_subtomograms": len(offs),
           "offset_from_box_centre_px_mean": offs.mean(0).round(4).tolist(),
           "offset_from_box_centre_px_max_abs": np.abs(offs).max(0).round(4).tolist()}
    print(json.dumps(rec))
    record(d, rec)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="step", required=True)
    p = sub.add_parser("render"); p.add_argument("--config", required=True); p.add_argument("--edits", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("apply"); p.add_argument("--dir", required=True); p.add_argument("--name", required=True)
    p.add_argument("--edits"); p.add_argument("--zero", action="store_true")
    p = sub.add_parser("points"); p.add_argument("--dir", required=True); p.add_argument("--name", required=True)
    p.add_argument("--apix", type=float, required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("recon"); p.add_argument("--dir", required=True); p.add_argument("--name", required=True)
    p.add_argument("--vol", required=True); p.add_argument("--apix", type=float, required=True)
    p.add_argument("--label", default="")
    for nm in ("export2d", "export3d"):
        p = sub.add_parser(nm); p.add_argument("--dir", required=True); p.add_argument("--name", required=True)
        p.add_argument("--star", required=True); p.add_argument("--label", default="")
    a = ap.parse_args(argv)
    {"render": cmd_render, "apply": cmd_apply, "points": cmd_points, "recon": cmd_recon, "export2d": cmd_export2d,
     "export3d": cmd_export3d}[a.step](a)


if __name__ == "__main__":
    main()
