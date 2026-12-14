# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""One close-up for bgal_detail.png in two passes of bgal2_shot.py with one camera (NOTES_bgal2.md): A = the model's
sticks, path traced, the map hidden (level 1000); B = the map's mesh zoned around the residues, regular renderer, the
model hidden. The viewer's path tracer draws a map only as an opaque surface, so the mesh cannot be traced.
compose_bgal2_detail.py multiplies the two.

    python bgal2_detail.py PROJECT SPEC.json OUTSTEM RES N NBR TURNX TURNY [--span 16] [--sigma 4] [--retries 6]
RES: 'A:471'; N: residues each side of RES in sticks and in the zone; NBR: also the residues within NBR A of RES (an ion's
ligands); TURNX / TURNY: degrees about the screen's x then y axis after centring on RES. Writes OUTSTEM_sticks.png and
OUTSTEM_map.png."""
import argparse, json, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
ELEM = "C=#f2b33d,N=#4d8ff0,O=#ee6267,S=#e8d44d,MG=#3fb37f,NA=#9d7ff2"
ap = argparse.ArgumentParser()
ap.add_argument("project"); ap.add_argument("spec"); ap.add_argument("out")
ap.add_argument("res"); ap.add_argument("n", type=int); ap.add_argument("nbr", type=float)
ap.add_argument("tx", type=float); ap.add_argument("ty", type=float)
ap.add_argument("--span", type=float, default=16); ap.add_argument("--sigma", type=float, default=4)
ap.add_argument("--retries", type=int, default=6)
a = ap.parse_args()
JS = ("async cv => { const m = cv.model, v = cv.viewer; m.set({context: 'off', nbr_a: %g}); const r = m.state.hi; "
      "const L = []; for (let k = r - %d; k <= r + %d; k++) L.push(k); m.editResidues(L); "
      "m.focus(r, {span_a: %g, animate: false}); m.zone({on: true, scope: 'near', around: r, radius_a: 2.2, n: %d}); "
      "m.set({front_a: 60}); if (%g) v.turn(%g * Math.PI / 180, [1, 0, 0]); if (%g) v.turn(%g * Math.PI / 180, [0, 1, 0]); "
      "v.redraw(); await new Promise(res => setTimeout(res, 800)); return r; }"
      % (a.nbr, a.n, a.n, a.span, a.n, a.tx, a.tx, a.ty, a.ty))
spec = json.load(open(a.spec))
spec["camera"] = {"residue": a.res, "span_a": a.span}
spec["level"] = {"sigma": a.sigma}
tmp = tempfile.mkdtemp()
sa, sb = os.path.join(tmp, "a.json"), os.path.join(tmp, "b.json")
json.dump(dict(spec, level=1000.0), open(sa, "w")); json.dump(spec, open(sb, "w"))
shot = [sys.executable, os.path.join(HERE, "bgal2_shot.py"), a.project]
for k in range(a.retries):      # exit 3: the tracer fell back (its buffers not allocated on a busy GPU): again
    r = subprocess.run(shot + [sa, a.out + "_sticks.png", "--rt", "512", "--width", "1000", "--height", "1000",
                               "--scale", "2", "--elem", ELEM, "--js", JS], capture_output=True, text=True)
    if r.returncode != 3:
        break
subprocess.run(shot + [sb, a.out + "_map.png", "--rt", "0", "--width", "1000", "--height", "1000", "--scale", "1",
                       "--elem", ELEM, "--js", JS, "--js", "async cv => { cv.model.set({mode: 'off'}); }"],
               check=True, capture_output=True)
print(a.out, "sticks rc", r.returncode)
