# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""What ts_import and ts_import_alignments write into the tilt-series metadata (spec section 6).

Usage: python import_rules.py --work WORK/g1 --out import_rules.json
WORK/g1 is a series imported by prepare.sh (its mdoc, frame series and settings are reused; results go to
WORK/g1/imptest). Measures:
  ts_import: tomostar angle sign with and without --dont_invert, row order, the dose column against acquisition order
             and the mdoc PriorRecordDose (set non-uniform here), the axis angle from a SerialEM-style mdoc header and
             from --override_axis;
             and with a header that has no axis angle;
  ts_import_alignments: AxisAngle, AxisOffsetX/Y and Angles after importing an IMOD .xf / .tlt pair with known values;
             the input XML carries grids whose Node children are shuffled, so the XML WarpTools writes back shows how
             it reads nodes (by index or by position) and in which order it writes them;
  xml_layout: how the XML WarpTools wrote is laid out (attributes, per-tilt lists, grid elements).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from evalmodel import Series, Xml  # noqa: E402
from public_record import public_arguments  # noqa: E402


def tomostar_rows(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        f = line.split()
        if len(f) == 6 and "frameseries" in f[0]:
            rows.append((Path(f[0]).name, float(f[1]), float(f[2]), float(f[3])))
    return rows


def grid_readback(el, values):
    """Compare a grid element WarpTools wrote with the values given (by index) in a shuffled file order."""
    four = values.ndim == 4
    nodes = list(el)
    idx = [tuple(int(n.get(k)) for k in (("W", "Z", "Y", "X") if four else ("Z", "Y", "X"))) for n in nodes]
    got = np.array([float(n.get("Value")) for n in nodes])
    order = sorted(range(len(idx)), key=lambda i: idx[i])                # (W,) Z, Y, X lexicographic = X fastest
    return {"dims_attr": {k: el.get(k) for k in ("Width", "Height", "Depth", "Duration") if el.get(k) is not None},
            "n_nodes": len(nodes), "values_by_index_max_abs_diff": float(np.abs(got - np.array([values[i] for i in idx])).max()),
            "written_order_x_fastest": order == list(range(len(idx))),
            "first_nodes": [dict(n.attrib) for n in nodes[:3]]}


def xml_layout(path):
    """Layout of a tilt-series XML as WarpTools wrote it: encoding, root attributes, children (text lists or grids)."""
    raw = Path(path).read_bytes()
    root = ET.fromstring(raw.decode("utf-8-sig"))
    kids = []
    for el in root:
        k = {"tag": el.tag, "attributes": list(el.attrib)}
        text = (el.text or "").strip()
        if text:
            lines = text.split("\n")
            k["text_lines"] = len(lines)
            k["text_first"] = lines[0].strip() if el.tag != "MoviePath" else "relative file name (not recorded)"
            k["separator"] = "newline" if len(lines) > 1 else None
        if len(el):
            k["children"] = sorted(set(c.tag for c in el))
            k["n_children"] = len(el)
            k["child_attributes"] = list(el[0].attrib)
            if el.tag == "CTF":
                k["params"] = {c.get("Name"): c.get("Value") for c in el}
        kids.append(k)
    return {"bom": raw.startswith(b"\xef\xbb\xbf"), "declaration": raw.split(b"\n", 1)[0].decode("utf-8-sig")[:80],
            "line_ending": "CRLF" if b"\r\n" in raw else "LF", "root": root.tag,
            "root_attributes": {k: ("<path>" if k == "DataDirectory" else v) for k, v in root.attrib.items()},
            "children": kids}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", required=True)
    ap.add_argument("--exposure", type=float, default=2.5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    W = Path(a.work).resolve()
    name = W.name
    d = W / "imptest"
    shutil.rmtree(d, ignore_errors=True)
    (d / "mdoc").mkdir(parents=True)
    txt0 = (W / "mdoc" / f"{name}.mrc.mdoc").read_text()
    k = iter(range(10000))
    txt0 = re.sub(r"PriorRecordDose = [0-9.]+", lambda m: f"PriorRecordDose = {0.5 * next(k) ** 2:.2f}", txt0)
    txt = re.sub(r"\[T = [^\]]*\]", "[T = SerialEM: simulated    Tilt axis angle = -85.6, binning = 1  spot = 8]", txt0)
    assert "Tilt axis angle" not in txt0
    (d / "mdoc" / f"{name}.mrc.mdoc").write_text(txt)
    (d / "mdoc_noaxis").mkdir()
    (d / "mdoc_noaxis" / f"{name}.mrc.mdoc").write_text(txt0)
    mdoc_angles = [float(v) for v in re.findall(r"TiltAngle = (\S+)", txt)]
    prior = [float(v) for v in re.findall(r"PriorRecordDose = (\S+)", txt)]
    files = [Path(v.replace("\\", "/")).name for v in re.findall(r"SubFramePath = (\S+)", txt)]
    res = {}
    for tag, extra, mdir in (("default", [], "mdoc"), ("dont_invert", ["--dont_invert"], "mdoc"),
                             ("override_axis_12.5", ["--override_axis", "12.5"], "mdoc"),
                             ("no_axis_in_header", [], "mdoc_noaxis")):
        subprocess.run(["WarpTools", "ts_import", "--mdocs", str(d / mdir), "--frameseries", str(W / "warp_frameseries"),
                        "--tilt_exposure", str(a.exposure), "--output", str(d / tag)] + extra, check=True,
                       capture_output=True, cwd=W)
        rows = tomostar_rows(d / tag / f"{name}.tomostar")
        acq = [files.index(r[0]) for r in rows]
        res[tag] = {
            "angle_equals_minus_mdoc": all(abs(r[1] + mdoc_angles[i]) < 1e-3 for r, i in zip(rows, acq)),
            "angle_equals_mdoc": all(abs(r[1] - mdoc_angles[i]) < 1e-3 for r, i in zip(rows, acq)),
            "rows_sorted_by_mdoc_angle_ascending": [mdoc_angles[i] for i in acq] == sorted(mdoc_angles),
            "axis_angles": sorted(set(r[2] for r in rows)),
            "dose_equals_acquisition_index_x_exposure": all(abs(r[3] - i * a.exposure) < 1e-3 for r, i in zip(rows, acq)),
            "dose_equals_mdoc_prior_dose": all(abs(r[3] - prior[i]) < 1e-3 for r, i in zip(rows, acq))}
    # ts_import_alignments
    s = Series(W, name)
    T = s.ntilts
    ang = np.array(s.base.tilts("Angles"))
    e = d / "aln"
    (e / "stacks" / name).mkdir(parents=True)
    (e / "proc").mkdir()
    rng = np.random.default_rng(5)
    grids_in = {"GridMovementX": np.round(rng.normal(0, 30, (5, 3, 4)), 3),
                "GridVolumeWarpY": np.round(rng.normal(0, 30, (3, 2, 3, 4)), 3),
                "GridAngleZ": np.round(rng.normal(0, 5, (4, 3, 2)), 3)}
    xin = s.edit()
    for tag, v in grids_in.items():
        xin.set_grid(tag, v)
        el = xin.root.find(tag)
        nodes = list(el)
        for n in nodes:
            el.remove(n)
        for i in rng.permutation(len(nodes)):
            el.append(nodes[i])
    xin.write(e / "proc" / f"{name}.xml")
    kk = np.arange(T)
    phi, dx, dy = -85.0 + 0.3 * kk, 3.0 + 0.5 * kk, -2.0 + 0.25 * kk
    lines = []
    for i in range(T):
        c, sn = np.cos(np.radians(phi[i])), np.sin(np.radians(phi[i]))
        lines.append(f"{c:12.7f}{-sn:12.7f}{sn:12.7f}{c:12.7f}{dx[i]:12.3f}{dy[i]:12.3f}")
    (e / "stacks" / name / f"{name}.xf").write_text("\n".join(lines) + "\n")
    tlt = ang + 0.5
    (e / "stacks" / name / f"{name}.tlt").write_text("\n".join(f"{t:.2f}" for t in tlt) + "\n")
    apix = 4.0
    subprocess.run(["WarpTools", "ts_import_alignments", "--settings", str(W / "warp_tiltseries.settings"), "--alignments",
                    str(e / "stacks"), "--alignment_angpix", str(apix), "--input_processing", str(e / "proc"),
                    "--output_processing", str(e / "proc")], check=True, capture_output=True, cwd=W)
    x = Xml(ET.parse(e / "proc" / f"{name}.xml"))
    A, ax = np.array(x.tilts("Angles")), np.array(x.tilts("AxisAngle"))
    ox, oy = np.array(x.tilts("AxisOffsetX")), np.array(x.tilts("AxisOffsetY"))
    pred = []
    for i in range(T):
        c, sn = np.cos(np.radians(phi[i])), np.sin(np.radians(phi[i]))
        R = np.array([[c, -sn], [sn, c]])
        pred.append(-R.T @ np.array([dx[i], dy[i]]) * apix)
    pred = np.array(pred)
    res["import_alignments"] = {
        "xf": "row i (XML order): [cos phi, -sin phi, sin phi, cos phi, dx, dy], phi = -85 + 0.3 i deg, dx = 3 + 0.5 i px, "
              "dy = -2 + 0.25 i px; tlt = XML angles + 0.5; alignment_angpix 4",
        "max_abs(Angles - tlt)": float(np.abs(A - tlt).max()),
        "max_abs(AxisAngle - (-phi))": float(np.abs(ax + phi).max()),
        "max_abs(offset - (-R^T d * angpix))_A": float(np.abs(np.c_[ox, oy] - pred).max()),
        "first_rows": {"AxisAngle": ax[:3].tolist(), "AxisOffsetX": ox[:3].tolist(), "AxisOffsetY": oy[:3].tolist()}}
    xw = ET.parse(e / "proc" / f"{name}.xml").getroot()
    res["grids_rewritten_by_ts_import_alignments"] = {tag: grid_readback(xw.find(tag), v) for tag, v in grids_in.items()}
    res["xml_layout"] = xml_layout(e / "proc" / f"{name}.xml")
    out = {"arguments": public_arguments(vars(a)), "results": res}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
