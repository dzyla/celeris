# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Drive WarpTools ts_eval_model on edited copies of a tilt-series XML and read back the 2D positions.

ts_eval_model ("Map 3D positions to sets of 2D image coordinates considering a tilt series' deformation model") takes
3D points (tomoCenteredCoordinate{X,Y,Z}Angst) and writes, per point and tilt, centeredCoordinate{X,Y}Angst, Euler angles
and defocus. Each call here copies the base XML into its own processing folder, edits it, runs the tool and parses
the result, so experiments never touch the imported series.

    from evalmodel import Series
    s = Series(work_dir, "g0")                     # work_dir holds warp_tiltseries.settings and warp_tiltseries/g0.xml
    x = s.edit()                                   # an editable copy (xml.etree)
    x.set_tilts("AxisAngle", [30.0] * s.ntilts)
    out = s.run("axis30", x, points)               # (P, T, 6): x_A, y_A, rot, tilt, psi, defocusU (tilts in XML order)
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET

import numpy as np

WARPTOOLS = os.environ.get("WARPTOOLS", "WarpTools")


class Xml:
    def __init__(self, tree: ET.ElementTree):
        self.tree = tree
        self.root = tree.getroot()

    def tilts(self, tag):
        return [float(v) if v not in ("True", "False") else v == "True"
                for v in self.root.find(tag).text.split()]

    def set_tilts(self, tag, values):
        el = self.root.find(tag)
        el.text = "\n".join(_fmt(v) for v in values)

    def set_attr(self, name, value):
        self.root.set(name, value if isinstance(value, str) else _fmt(value))

    def set_grid(self, tag, values):
        """values: array (Depth, Height, Width) for 3D grids or (Duration, Depth, Height, Width) for volume warps.
        Node order X fastest, then Y, Z (then W), as WarpTools writes it."""
        values = np.asarray(values, float)
        el = self.root.find(tag)
        for n in list(el):
            el.remove(n)
        four = "Duration" in el.attrib
        if four:
            dw, dz, dy, dx = values.shape
            el.attrib.update(Width=str(dx), Height=str(dy), Depth=str(dz), Duration=str(dw))
            for w in range(dw):
                for z in range(dz):
                    for y in range(dy):
                        for x in range(dx):
                            ET.SubElement(el, "Node", X=str(x), Y=str(y), Z=str(z), W=str(w),
                                          Value=_fmt(values[w, z, y, x]))
        else:
            dz, dy, dx = values.shape
            el.attrib.update(Width=str(dx), Height=str(dy), Depth=str(dz))
            for z in range(dz):
                for y in range(dy):
                    for x in range(dx):
                        ET.SubElement(el, "Node", X=str(x), Y=str(y), Z=str(z), Value=_fmt(values[z, y, x]))

    def write(self, path):
        data = ET.tostring(self.root, encoding="unicode")
        Path(path).write_text('<?xml version="1.0" encoding="utf-8"?>\n' + data, encoding="utf-8-sig")


def _fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return "True" if v else "False"
    return repr(float(v)) if not float(v).is_integer() else str(int(v)) if abs(v) < 1e15 else repr(float(v))


def write_points(path, points):
    lines = ["", "data_", "", "loop_", "_tomoCenteredCoordinateXAngst #1", "_tomoCenteredCoordinateYAngst #2",
             "_tomoCenteredCoordinateZAngst #3"]
    lines += [f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" for p in points]
    Path(path).write_text("\n".join(lines) + "\n")


def read_mappings(path, npoints, movie_paths):
    """(P, T, 6) in XML tilt order; tilts the tool leaves out (UseTilt False) stay NaN. The output numbers its tilts
    1..n over the tilts it uses; data_tilts names each one's image, matched here to the XML's MoviePath."""
    rows, tilts, block = [], {}, None
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if s.startswith("data_"):
            block = s
            continue
        if not s or s.startswith(("_", "loop_")):
            continue
        if block == "data_tilts":
            f = s.split()
            tilts[int(f[0])] = movie_paths.index(f[1])
        elif block == "data_mappings":
            rows.append([float(v) for v in s.split()])
    out = np.full((npoints, len(movie_paths), 6), np.nan)
    for r in rows:
        out[int(r[0]) - 1, tilts[int(r[1])]] = r[2:8]
    return out


class Series:
    def __init__(self, work, name, settings="warp_tiltseries.settings", proc="warp_tiltseries"):
        self.work, self.name, self.settings = Path(work).resolve(), name, settings
        self.base = Xml(ET.parse(self.work / proc / f"{name}.xml"))
        self.ntilts = len(self.base.tilts("Angles"))

    def edit(self):
        return Xml(copy.deepcopy(self.base.tree))

    def run(self, tag, xml: Xml, points, keep=False):
        d = self.work / "exp" / tag
        if d.exists():
            shutil.rmtree(d)
        (d / "proc").mkdir(parents=True)
        xml.write(d / "proc" / f"{self.name}.xml")
        write_points(d / "points.star", points)
        cmd = [WARPTOOLS, "ts_eval_model", "--settings", str(self.work / self.settings), "--input_star",
               str(d / "points.star"), "--input_processing", str(d / "proc"), "--output", str(d / "out")]
        r = subprocess.run(cmd, cwd=self.work, capture_output=True, text=True)
        f = d / "out" / f"{self.name}.star"
        if r.returncode != 0 or not f.exists():
            raise RuntimeError(f"ts_eval_model failed ({tag}):\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
        out = read_mappings(f, len(points), self.base.root.find("MoviePath").text.split())
        if not keep:
            shutil.rmtree(d)
        return out
