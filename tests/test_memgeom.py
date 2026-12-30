# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The membrane overlay's arithmetic (web/memgeom.js, run with node) against membranes2d on a traced synthetic
micrograph: the curves kept at a threshold / least length (select, side lobes included), each point's signed distance,
normal and curve (MembraneMap.near), Pick along's candidates at an offset / step / undecided side (along_points), the
outside / inside rule (pick_columns) and the polylines drawn. The page itself: scripts/dashboard_layout.py and a
browser check."""
import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from celeris import gallery
from celeris import membranes2d as m2
from test_membranes2d import vesicle_image

JS = os.path.join(os.path.dirname(gallery.__file__), "web", "memgeom.js")
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")


def run(body, data=None):
    src = f"const G = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n" \
          f"const out = (() => {{ {body} }})(); process.stdout.write(JSON.stringify(out));"
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(data), capture_output=True, text=True, timeout=120, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _payload(full):
    """membranepick.payload's curves at full precision (the page's are rounded to 0.1 A / 4 digits)."""
    curves = []
    for i, c in enumerate(full.curves):
        k = np.flatnonzero(full.curve == i)
        curves.append(dict(i=i, length_a=float(c["length_a"]), peak=float(c["peak"]), saliency=float(c["saliency"]),
                           decided=c.get("sides") in m2.DECIDED, grouped=int(bool(c.get("grouped"))), xy=full.xy_a[k].astype(float).tolist(),
                           n=full.normal_deg[k].astype(float).tolist(),
                           s=(full.saliency[k] / full.threshold).astype(float).tolist()))
    return dict(curves=curves, lobes=full.lobes.tolist() if full.lobes is not None else [], floor=full.floor,
                floor_length_a=full.floor_length_a, wa=[full.wa, full.wa_x], bilayer_a=full.bilayer_a)


@pytest.fixture(scope="module")
def full():
    img = vesicle_image(noise=1.0, seed=5)
    return m2.trace(img, 2.0).full


def test_select_as_membranes2d(full):
    d = _payload(full)
    cases = [(f, L) for f in (0.5, 0.8, 1.0, 1.3, 2.0) for L in (100.0, 300.0, 700.0)]
    got = run("return D.cases.map(([f, L]) => G.select(D.d, f, L));", dict(d=d, cases=cases))
    for (f, L), g in zip(cases, got):
        assert g == m2.select(full, f, L).full_index.tolist(), (f, L)


def test_nearest_as_near(full):
    d = _payload(full)
    sel = m2.select(full, 1.0, 300.0)
    kept = sel.full_index.tolist()
    rng = np.random.default_rng(1)
    h, w = sel.shape
    pts = np.c_[rng.uniform(0, w * sel.wa_x, 400), rng.uniform(0, h * sel.wa, 400)]
    got = run("const ix = G.index(D.d, D.kept); return D.pts.map(p => { const n = G.nearest(ix, p, D.d.wa);"
              " return [Number.isFinite(n.dist) ? n.dist : null, n.curve]; });", dict(d=d, kept=kept, pts=pts.tolist()))
    dist, ang, cid = sel.near(pts)
    gd = np.array([np.nan if g[0] is None else g[0] for g in got])
    gc = np.array([g[1] for g in got])
    # the map's nearest point is quantised to its pixel; the page's is the true nearest: the same within a pixel's
    # worth of distance wherever both see a membrane
    both = np.isfinite(dist) & np.isfinite(gd)
    assert both.sum() > 300
    assert np.median(np.abs(gd[both] - dist[both])) < 0.5
    assert np.mean(np.abs(gd[both] - dist[both]) < 3 * max(sel.wa, sel.wa_x)) > 0.97
    full_cid = np.where(cid >= 0, sel.full_index[np.maximum(cid, 0)], -1)
    assert np.mean(gc[both] == full_cid[both]) > 0.97
    assert np.all(np.sign(gd[both][np.abs(dist[both]) > 20]) == np.sign(dist[both][np.abs(dist[both]) > 20]))


@pytest.mark.parametrize("offset,step,und", [(0.0, 40.0, "drop"), (58.5, 60.0, "drop"), (-45.0, 35.0, "both"),
                                             (30.0, 80.0, "keep")])
def test_along_as_along_points(full, offset, step, und):
    d = _payload(full)
    sel = m2.select(full, 1.0, 300.0)
    got = run("return G.along(D.d, D.kept, D.o, D.s, D.u).map(c => [c.xy[0], c.xy[1], c.normal, c.curve]);",
              dict(d=d, kept=sel.full_index.tolist(), o=offset, s=step, u=und))
    xy, nrm, cur, dec = m2.along_points(sel, offset, step, und)
    assert len(got) == len(xy)
    g = np.array(got)
    np.testing.assert_allclose(g[:, :2], xy, atol=1e-3)
    np.testing.assert_allclose(g[:, 2], nrm, atol=1e-3)
    assert g[:, 3].tolist() == sel.full_index[cur].tolist()


def test_rules_and_chains():
    out = run("""const r = [];
      for (const m of ['avoid', 'outside', 'inside', 'trace'])
        for (const dd of [-200, -60, -30, 0, 30, 60, 90, 200, NaN]) r.push(G.ok(m, dd, 40, 100, 0, 0));
      r.push(G.rangeOf('outside', 40, 100, 0, 0), G.rangeOf('outside', 40, 100, 30, 10));
      const circ = []; for (let k = 0; k < 60; k++) circ.push([100 + 50 * Math.cos(k / 60 * 6.2832), 100 + 50 * Math.sin(k / 60 * 6.2832)]);
      const arc = circ.slice(0, 30);
      r.push(G.chains(circ, 8).map(L => L.length), G.chains(arc, 8).map(L => L.length), G.side(-12), G.side(0.4), G.side(NaN));
      return r;""")
    for i, m in enumerate(("avoid", "outside", "inside", "trace")):
        dd = np.array([-200, -60, -30, 0, 30, 60, 90, 200, np.nan])
        lo, hi = m2.distance_range(m, 40, 100)
        want = {"avoid": ~(np.abs(dd) < 20 + 25), "outside": (dd >= lo) & (dd <= hi),
                "inside": (-dd >= lo) & (-dd <= hi), "trace": np.ones(9, bool)}[m]
        assert out[9 * i: 9 * i + 9] == want.tolist(), m
    assert out[36] == list(m2.distance_range("outside", 40, 100)) and out[37] == [30, 30]
    assert out[38] == [61] and out[39] == [30]                   # a closed vesicle comes back to its start
    assert out[40:] == ["inside", "on", ""]


def test_grouped_curves_rank_first(full):
    """A curve joined from pieces (grouped) ranks before every plain curve, in select as in the page."""
    img = vesicle_image(cx=600, cy=600, r_a=300, seed=7) + vesicle_image(cx=1400, cy=1400, r_a=300, noise=0, seed=8)
    f2 = m2.trace(img, 2.0, p=m2.TraceParams(vesicles=False)).full
    assert len(f2.curves) >= 2
    weak = min(range(len(f2.curves)), key=lambda i: f2.curves[i]["saliency"])
    f2.curves[weak]["grouped"] = 1
    # every curve the side lobe of every other: only the first in order stays
    f2.lobes = np.array([(i, j) for i in range(len(f2.curves)) for j in range(len(f2.curves)) if i != j], np.int32)
    assert m2._strength_order(f2.curves)[0] == weak
    want = m2.select(f2, 0.5, 100.0).full_index.tolist()
    got = run("return G.select(D.d, 0.5, 100);", dict(d=_payload(f2)))
    assert got == want == [weak]
    assert m2.from_compact(f2.compact(), distance=False).curves[weak]["grouped"] == 1     # kept in the file
