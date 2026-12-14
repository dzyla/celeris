# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio's glycan symbols (web/snfg.js, run with node): PDB codes map to the SNFG monosaccharides, shapes and
colours of the 2019 table (Neelamegham et al.); a divided symbol (hexosamine, hexuronate, deoxyhexNAc) is half white;
a symbol sits at its ring's centre, flat with the ring (its axis along the ring's normal); links are the bonded residue
pairs touching a sugar; the key lists the types present in the table's order."""
import json
import os
import shutil
import subprocess

import pytest

JS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "celeris", "web", "snfg.js")
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")

# a pyranose ring of 1.45 A radius in the xy plane about (10, 20, 30), C1 on +x; one bonded atom of another residue
RING = """
const ring = [['C1', 0], ['C2', 60], ['C3', 120], ['C4', 180], ['C5', 240], ['O5', 300]].map(([n, a]) =>
  [n, 10 + 1.45 * Math.cos(a * Math.PI / 180), 20 + 1.45 * Math.sin(a * Math.PI / 180), 30]);
const T = {apix: 1, n_atoms: 7, xyz: ring.flatMap(r => r.slice(1)).concat([12.9, 20, 30]), res: [0, 0, 0, 0, 0, 0, 1],
  name: ring.map(r => r[0]).concat(['ND2']), element: ['C', 'C', 'C', 'C', 'C', 'O', 'N'],
  residues: {key: ['C:1:NAG', 'A:297:ASN']}, bonds: [0, 6]};
"""


def run(body):
    r = subprocess.run([NODE, "-e", "const M = require(process.argv[1]);" + RING +
                        f"process.stdout.write(JSON.stringify((() => {{ {body} }})()));", JS],
                       capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_codes_map_to_the_snfg_table():
    t = run("return ['NAG', 'NDG', 'MAN', 'BMA', 'GAL', 'FUC', 'SIA', 'NGC', 'GCS', 'IDR', 'XYS', 'KDO', 'FRU', 'HOH', 'ASN']"
            ".map(c => { const x = M.typeOf(c); return x && [x.name, x.shape, x.color, x.half]; });")
    assert t[0] == t[1] == ["GlcNAc", "cube", "#0072BC", False]                # blue square
    assert t[2] == t[3] == ["Man", "sphere", "#00A651", False]                 # green circle
    assert t[4] == ["Gal", "sphere", "#FFD400", False]                         # yellow circle
    assert t[5] == ["Fuc", "cone", "#ED1C24", False]                           # red triangle
    assert t[6] == ["Neu5Ac", "diamond", "#A54399", False]                     # purple diamond
    assert t[7] == ["Neu5Gc", "diamond", "#8FCCE9", False]                     # light blue diamond
    assert t[8] == ["GlcN", "cube", "#0072BC", True]                           # crossed square: half white
    assert t[9] == ["IdoA", "diamond", "#A17A4D", True]                        # divided diamond
    assert t[10][:2] == ["Xyl", "star"] and t[11][:2] == ["Kdo", "hexagon"] and t[12][:2] == ["Fru", "pentagon"]
    assert t[13] is None and t[14] is None


def test_symbol_at_the_ring_centre_flat_with_the_ring():
    b = run("const b = M.build(T, [0, 1]); const P = b.pos; let lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];"
            "for (let i = 0; i < P.length; i += 3) for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], P[i + a]); hi[a] = Math.max(hi[a], P[i + a]); }"
            "const cols = new Set(); for (let i = 0; i < b.col.length; i += 4) cols.add(Array.from(b.col.slice(i, i + 3)).join(','));"
            "return {n: b.n, symbols: b.symbols.map(s => [s.r, s.name, s.centre]), lo, hi, cols: [...cols], res: [...new Set(Array.from(b.res))]};")
    assert b["symbols"] == [[0, "GlcNAc", [10.0, 20.0, 30.0]]] or abs(b["symbols"][0][2][0] - 10) < 1e-6
    assert b["n"] == 36 and b["res"] == [0]                                    # a cube: 12 triangles; only the sugar
    assert b["cols"] == ["0,114,188"]
    ext = [h - l for h, l in zip(b["hi"], b["lo"])]
    assert abs(ext[0] - ext[1]) < 1e-6 and abs(ext[2] - ext[0]) < 1e-6        # a cube about the centre
    assert 2.2 < ext[0] < 3.4                                                  # sized to the ring (1.45 A radius)
    c = [(h + l) / 2 for h, l in zip(b["hi"], b["lo"])]
    assert max(abs(c[0] - 10), abs(c[1] - 20), abs(c[2] - 30)) < 1e-6


def test_divided_symbol_is_half_white_and_links():
    r = run("T.residues.key[0] = 'C:1:GCS'; const b = M.build(T, [0]); let w = 0, c = 0;"
            "for (let i = 0; i < b.col.length; i += 12) { if (b.col[i] === 255 && b.col[i + 1] === 255) w++; else c++; }"
            "return {w, c, links: M.links(T, [0]), legend: M.legend(['Fuc', 'Man', 'GlcNAc']).map(x => x.name)};")
    assert r["w"] == r["c"] == 6                                               # the crossed square: half its faces white
    assert r["links"] == [[0, 1, 0, 6]]                                        # sugar - Asn: an N-glycosylation site
    assert r["legend"] == ["Man", "GlcNAc", "Fuc"]                             # the table's order


# every code of the table, with the monosaccharide its wwPDB Chemical Component Dictionary name gives (checked against the
# CCD: e.g. SIA "N-acetyl-alpha-neuraminic acid", ZCD "alpha-D-idopyranose", Z3U "beta-D-Digitoxopyranose")
CCD = {
    "GLC": "Glc", "BGC": "Glc", "Z8T": "Glc", "MAN": "Man", "BMA": "Man", "GAL": "Gal", "GLA": "Gal", "GZL": "Gal",
    "GUP": "Gul", "GL0": "Gul", "SHD": "Alt", "AFD": "All", "WOO": "All", "SDY": "Tal", "ZEE": "Tal",
    "ZCD": "Ido", "Z0F": "Ido", "4N2": "Ido", "NAG": "GlcNAc", "NDG": "GlcNAc", "BM3": "ManNAc", "BM7": "ManNAc",
    "NGA": "GalNAc", "A2G": "GalNAc", "GCS": "GlcN", "PA1": "GlcN", "SGN": "GlcN", "95Z": "ManN", "X6X": "GalN",
    "1GN": "GalN", "GCU": "GlcA", "BDP": "GlcA", "GCV": "GlcA", "MAV": "ManA", "BEM": "ManA", "ADA": "GalA",
    "GTR": "GalA", "IDR": "IdoA", "IDS": "IdoA", "G6D": "Qui", "YYK": "Qui", "RAM": "Rha", "RM4": "Rha", "FUC": "Fuc",
    "FUL": "Fuc", "FCA": "Fuc", "FCB": "Fuc", "Z9W": "QuiNAc", "TYV": "Tyv", "ABE": "Abe", "PZU": "Par", "Z3U": "Dig",
    "ARA": "Ara", "ARB": "Ara", "AHR": "Ara", "FUB": "Ara", "BXY": "Ara", "LDY": "Lyx", "XYS": "Xyl", "XYP": "Xyl",
    "XYZ": "Xyl", "RIB": "Rib", "BDR": "Rib", "0MK": "Rib", "KDN": "Kdn", "KDM": "Kdn", "SIA": "Neu5Ac",
    "SLB": "Neu5Ac", "NGC": "Neu5Gc", "NGE": "Neu5Gc", "KDO": "Kdo", "GMH": "LDmanHep", "MUB": "MurNAc",
    "AMU": "MurNAc", "FRU": "Fru", "BDF": "Fru", "SOE": "Sor", "PSV": "Psi"}
# not sugars in the CCD (NAN is no code; NEU neopterin, PSE phosphoethanolamine, DGI dGDP, COL / QNO small molecules,
# TAL a nucleoside, 2FG 2-fluoro-galactose, ZDC an octonic acid, XYL xylitol - no ring; BGLN is no code)
NOT = ["NAN", "NEU", "PSE", "DGI", "COL", "QNO", "TAL", "2FG", "ZDC", "XYL", "BGLN", "HOH", "ASN"]
WEB = os.path.dirname(JS)


def test_every_code_is_its_ccd_sugar():
    """sugars.js is the one table: snfg.js's symbols and modelgeom.js's 'sugar' kind both read it, so they agree on
    every code (and on the codes that are not sugars)."""
    got = run(f"return Object.fromEntries({json.dumps(list(CCD) + NOT)}.map(c => [c, M.typeOf(c) ? M.typeOf(c).name : null]));")
    assert {c: got[c] for c in CCD} == CCD
    assert all(got[c] is None for c in NOT), {c: got[c] for c in NOT if got[c]}
    codes = list(CCD) + NOT
    r = subprocess.run([NODE, "-e", """
const W = process.argv[1], Q = require(W + '/sugars.js'), G = require(W + '/modelgeom.js'), codes = JSON.parse(process.argv[2]);
const T = {n_atoms: codes.length, xyz: new Array(3 * codes.length).fill(0), res: codes.map((c, i) => i), element: codes.map(() => 'C'),
  residues: {key: codes.map((c, i) => 'A:' + (i + 1) + ':' + c)}, ca: []};
const k = G.kinds(T);
process.stdout.write(JSON.stringify({table: Q.CODES, sugar: codes.filter((c, i) => k[i] === G.SUGAR)}));""", WEB, json.dumps(codes)],
                       capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["table"] == CCD
    assert sorted(out["sugar"]) == sorted(CCD), set(out["sugar"]) ^ set(CCD)


def test_pages_load_the_table_first():
    """Every page that loads modelgeom.js or snfg.js loads sugars.js before them."""
    for page in sorted(os.listdir(WEB)):
        if not page.endswith(".html"):
            continue
        h = open(os.path.join(WEB, page), encoding="utf-8").read()
        users = [h.find(f'src="/web/{f}"') for f in ("modelgeom.js", "snfg.js") if f'src="/web/{f}"' in h]
        if users:
            assert 'src="/web/sugars.js"' in h and h.find('src="/web/sugars.js"') < min(users), page
