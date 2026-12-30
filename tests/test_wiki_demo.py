# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The wiki's interactive figures (web/wikidemo.js): what they draw is what the program computes, every {{demo}} a page
names exists, and its scripts are on the page."""
import json
import os
import re
import shutil
import subprocess

import numpy as np
import pytest

from celeris import wiki

WEB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "celeris", "web")
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")


def node(expr: str):
    """The value of a JavaScript expression with D = wikidemo.js, MODEL = the example protein and SPIKE = the one that moves."""
    js = ("const fs = require('fs'); const load = (f, v) => new Function(fs.readFileSync(f, 'utf8') + '; return ' + v)();"
          "const MODEL = load(%s, 'CELERIS_WIKI_MODEL'), SPIKE = load(%s, 'CELERIS_WIKI_SPIKE');"
          "const D = require(%s); process.stdout.write(JSON.stringify(%s));" %
          (*(json.dumps(os.path.join(WEB, f)) for f in ("wikimodel.js", "wikispike.js", "wikidemo.js")), expr))
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=300, encoding="utf-8")
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout)


@needs_node
@pytest.mark.parametrize("kv, df", [(300, 2000.0), (300, 15000.0), (200, 30000.0)])
def test_ctf_is_the_programs(kv, df):
    import torch
    from celeris.engine import Optics, ctf_2d
    box_a = 1000.0
    o = Optics(voltage_kv=kv, cs_mm=2.7, q0=0.1)
    p = torch.tensor([[df, df, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float64)
    want = ctf_2d(p, o, torch.zeros(1, dtype=torch.float64), torch.arange(201, dtype=torch.float64), box_a)[0, 0].numpy()
    got = np.array(node(f"Array.from({{length: 201}}, (_, i) => D.ctf(i / {box_a}, {df}, {kv}))"))
    assert np.abs(got - want).max() < 1e-5
    zeros = np.array(node(f"D.zeros({df}, {kv}, 0.2)"))
    assert len(zeros) == int((np.diff(np.sign(want)) != 0).sum())


@needs_node
@pytest.mark.parametrize("kv, df, cs, q, phase, b", [
    (300, 10000, 2.7, .1, 0, 0), (300, 10000, 2.7, .1, 90, 40),
    (200, 40000, .01, .07, 120, 80), (120, 2000, 5, 0, 180, 0),
    (300, 2000, 0, 0, 0, 100), (200, 8500, 2, .15, 179, 10),
])
def test_phase_contrast_matches_engine(kv, df, cs, q, phase, b):
    import torch
    from celeris.engine import Optics, ctf_2d
    args = f"{df}, {kv}, {cs}, {q}, {phase}, {b}"
    zero, values = node(f"[D.firstZero({args}), [0, .012, .037, .08, .147, .2].map(s => D.ctf(s, {args}))]")
    assert 0 < zero < .2
    f = torch.tensor([0, .012, .037, .08, .147, .2, zero], dtype=torch.float64)
    row = torch.tensor([[df, df, 0., phase, b, 1.]], dtype=torch.float64)
    want = ctf_2d(row, Optics(kv, cs, q), f[:1], f, 1.)[0, 0].numpy()
    np.testing.assert_allclose(values, want[:-1], atol=1e-9)
    assert abs(want[-1]) < 1e-9
    # The marker is on the first positive zero, even when the origin itself is a zero.
    inside = torch.linspace(zero / 1000, zero * .999, 1000, dtype=torch.float64)
    band = ctf_2d(row, Optics(kv, cs, q), f[:1], inside, 1.)[0, 0]
    assert (band > 0).all() or (band < 0).all()


@needs_node
def test_phase_contrast_worked_example():
    values = node("[0, 60, 90, 180].map(p => {const a = [10000, 300, 2.7, .1, p];"
                  "const z = D.firstZero(...a); return [D.ctf(0, ...a, 30), z, 1/z];})")
    expected = [[.100, .0702, 14.2], [.912, .0568, 17.6], [.995, .0488, 20.5], [-.100, .0702, 14.2]]
    for i, digits in enumerate((3, 4, 1)):
        assert np.round(np.array(values)[:, i], digits).tolist() == [row[i] for row in expected]


@needs_node
def test_fft_and_projection():
    """The FFT is numpy's, and the projection holds the whole tetramer, centred."""
    got = node("(() => { const re = Float64Array.from({length: 256}, (_, i) => Math.sin(i * i) ), im = new Float64Array(256);"
               "D.fft2(re, im, 16); const f = [[...re], [...im]]; D.fft2(re, im, 16, true); return [...f, [...re]]; })()")
    x = np.sin(np.arange(256.0) ** 2).reshape(16, 16)
    f = np.fft.fft2(x)
    assert np.allclose(np.reshape(got[0], (16, 16)) + 1j * np.reshape(got[1], (16, 16)), f, atol=1e-9)
    assert np.allclose(np.reshape(got[2], (16, 16)), x, atol=1e-12)
    v = np.sin(np.arange(512.0) ** 2).reshape(8, 8, 8)
    g = node("(() => { const re = Float64Array.from({length: 512}, (_, i) => Math.sin(i * i)), im = new Float64Array(512); D.fft3(re, im, 8); return [[...re], [...im]]; })()")
    assert np.allclose(np.reshape(g[0], v.shape) + 1j * np.reshape(g[1], v.shape), np.fft.fftn(v), atol=1e-9)
    im = np.reshape(node("[...D.project(D.atoms(MODEL), D.euler(0, 90, 90), 128, 4, 6)]"), (128, 128))
    assert im.sum() == pytest.approx(4 * 1022 * 2 * np.pi * (6 / 4) ** 2, rel=0.01)      # 4 chains of 1,022 residues
    y, x = np.indices(im.shape)
    assert (im * x).sum() / im.sum() == pytest.approx(64, abs=0.01) and (im * y).sum() / im.sum() == pytest.approx(64, abs=0.01)


@needs_node
def test_ten_images_leave_no_gap():
    """What the page says: one image has details that are lost, ten at different defocus have none between 40 and 5 Å."""
    one, ten = (node("Array.from({length: 1000}, (_, i) => Math.abs(D.transfer(0.025 + i / 999 * 0.175, "
                     f"{{df: 15000, kv: 300, mode: '{m}', noise: false}})))") for m in ("raw", "many"))
    assert min(one) < 0.02 and min(ten) > 0.8


@needs_node
def test_orientations_are_the_programs():
    import torch
    from celeris.abinitio import euler_to_matrix
    ang = [(0, 90, 90), (35, 68, 90), (-120, 15, 200), (10, 170, -30)]
    got = np.reshape(node(f"{json.dumps(ang)}.map(a => D.euler(...a))"), (-1, 3, 3))
    r, t, p = torch.tensor(ang, dtype=torch.float64).T
    assert np.allclose(got, euler_to_matrix(r, t, p).numpy(), atol=1e-6)


@needs_node
def test_averaging():
    """The noise falls as 1 / sqrt(N); images that are not lined up never show the protein's detail."""
    d = node("(() => { const n = 128, im = D.project(D.atoms(MODEL), D.euler(0, 90, 90), n, 2, 2.4), f = D.detail(im, n, 2), v = D.variance(im);"
             "const r = m => D.averages(im, n, 2, 0.02, m), g = r('good');"
             "return {N: D.STEPS, sd: g.map(a => Math.sqrt(D.variance(a.map((x, i) => x - im[i])) / v)),"
             "cc: ['good', 'small', 'none'].map(m => D.correlation(D.detail(r(m).at(-1), n, 2), f))}; })()")
    assert np.allclose(np.array(d["sd"]) * np.sqrt(0.02 * np.array(d["N"])), 1, atol=0.03)
    good, small, none = d["cc"]
    assert good > 0.97 and 0.5 < small < 0.85 and none < 0.5


@needs_node
def test_classification_finds_the_views():
    """The demo's first guess (seed 4) separates the three views; with too much noise they stay mixed."""
    purity = """(snr, K, seed) => { const d = D.viewImages(MODEL, 48, 4.5, snr, 100), e = new D.EM({n: 48, images: d.images, sd: d.sd, K, seed});
      for (let i = 0; i < 25; i++) e.step(); const c = Array.from({length: K}, () => [0, 0, 0]);
      e.best.forEach((h, i) => { c[Math.floor(h / 72)][d.truth[i]]++; }); return c.reduce((a, b) => a + Math.max(...b), 0) / 300; }"""
    clear, stuck, noisy = node(f"(f => [f(0.1, 3, 4), f(0.1, 3, 7), f(0.01, 3, 4)])({purity})")
    assert clear > 0.95 and stuck < 0.8 and noisy < 0.8


@needs_node
def test_reconstruction_needs_directions():
    """A ring of views is as good as every direction; one side is not, however many pictures."""
    d = node("(() => { const x = D.atoms(MODEL), t = D.density(x); return ['all', 'ring', 'one'].map(k => { const s = D.slices(x, k, 400, 1.5);"
             "return [1, 50, 400].map(n => D.correlation(D.reconstruct(s, n), t)); }); })()")
    (a1, _, a), (_, _, ring), (_, o50, one) = d
    assert a1 < 0.75 and a > 0.95 and abs(a - ring) < 0.02 and one < 0.8 and one - o50 < 0.03


@needs_node
def test_fsc_lessons_and_the_programs_rule():
    """The resolution is read as the program reads it; a tight mask and shared noise claim more than the map has."""
    from celeris.maputil import resolution_from_fsc
    d = node("(() => { const w = D.fscWorld(MODEL), r = (mask, shared, particles) => { const h = D.halves(w, {mask, shared, particles}); return [h.k, D.firstBelow(h.truth), h.fsc]; };"
             "return {none: r('none', false, 1e5), good: r('good', false, 1e5), tight: r('tight', false, 1e5), shared: r('none', true, 1e5), few: r('none', false, 1e3)}; })()")
    box = 256 * 1.2
    for k, _, fsc in (d["none"], d["good"], d["few"]):
        assert resolution_from_fsc(np.array(fsc), box) == pytest.approx(box / k, rel=1e-6)
    assert d["few"][0] < d["none"][0] < d["good"][0] and d["good"][1] > d["none"][1]
    assert abs(d["good"][0] - d["good"][1]) < 0.1 * d["good"][1]
    assert d["tight"][0] > 1.15 * d["tight"][1]
    assert d["shared"][0] is None and d["shared"][1] < 80


PHASES = ("(() => { const w = D.fscWorld(MODEL), n = 256, H = D.halves(w, {particles: D.PPART, mask: 'none', shared: false}).maps, dist = D.outline(w);"
          " const run = (grow, edge, o = {}) => { const r = D.maskCorrection({halves: H, mask: D.edgeMask(dist, grow, edge), n, noise: D.phaseNoise(o.seed || 1, n * n), draws: o.draws || 4, kr: o.kr ?? null, second: o.second ?? true});"
          " return {un: r.un, masked: r.masked, rand: r.rand, first: r.first, corrected: r.corrected, second: r.second, kr: r.kr, kl: r.kl, below: r.below, flagged: r.flagged, skipped: r.skipped}; };")


@needs_node
def test_mask_correction_is_the_formula_and_the_pages_numbers():
    """fsc.md, "The correction step by step": the corrected curve is the formula with Celeris' rules (k_r where the
    unmasked FSC falls below 0.8, the masked FSC kept through k_r, the lower value of the second correction from k_l),
    and the numbers the page gives for the figure's states."""
    from celeris.abinitio import randomise_from
    from celeris.maputil import resolution_from_fsc
    import torch
    d = node(PHASES + " return {start: run(-3, 0), loose: run(8, 10), one: [1, 2, 3].map(seed => run(-3, 0, {seed, draws: 1}).corrected),"
             " many: [4, 16].flatMap(draws => [1, 2, 3].map(seed => run(-3, 0, {seed, draws}).corrected)), tight: run(-8, 0, {kr: 50}),"
             " moved: [30, 55].map(kr => run(-3, 0, {kr}).rand), alone: run(-3, 0, {second: false}), hard: run(-8, 0, {kr: 6}), next: run(-3, 0, {kr: 65})}; })()")
    box = 256 * 1.2
    res = lambda c: round(resolution_from_fsc(np.array(c), box), 1)
    s = d["start"]
    un, m, r, first, c, second = (np.array(s[k]) for k in ("un", "masked", "rand", "first", "corrected", "second"))
    k_r, k_l = s["kr"], s["kl"]
    assert k_r == randomise_from(torch.tensor(un)) == 42 and k_l == 66 and un[k_l] < 0.143 <= un[k_r + 1:k_l].min()
    assert (round(box / k_r, 1), round(box / k_l, 1)) == (7.3, 4.7)
    assert np.allclose(first[:k_r + 1], m[:k_r + 1]) and np.allclose(first[k_r + 1:], (m - r)[k_r + 1:] / (1 - r[k_r + 1:]))
    assert np.allclose(c[:k_l], first[:k_l]) and s["flagged"] is None
    low = np.minimum(first, second)
    low[s["skipped"]] = first[s["skipped"]]
    assert np.allclose(c[k_l:], low[k_l:]) and (second < first)[k_l:].sum() > 20
    assert np.allclose(d["alone"]["corrected"], first)
    # the numbers of the page
    assert np.round(r[k_r + 1:k_r + 3], 2).tolist() == [0.80, 0.77] and np.round(m[k_r + 1:k_r + 3], 2).tolist() == [0.94, 0.91]
    assert np.round(first[k_r + 1:k_r + 3], 2).tolist() == [0.72, 0.60]
    assert np.round(1 / (1 - r[k_r + 1:k_r + 3]), 1).tolist() == [4.9, 4.3] and (1 / (1 - r[k_r + 20:])).max() < 2
    assert (res(un), res(m), res(c)) == (4.7, 3.7, 4.2)
    loose = d["loose"]
    assert max(loose["rand"][loose["kr"] + 1:]) < 0.07 and res(loose["masked"]) == res(loose["corrected"]) == 4.1
    assert [res(x) for x in d["one"]] == [4.7, 4.2, 4.2] and {res(x) for x in d["many"]} == {4.2}
    t = d["tight"]
    assert t["flagged"] is not None and t["flagged"][0] == 51 and np.allclose(t["corrected"], t["un"])
    assert [round(t[k][51], 2) for k in ("masked", "rand", "first")] == [0.78, 0.80, -0.11]
    assert t["flagged"] == [51, 54] and (round(box / 51, 1), round(box / 54, 1)) == (6.0, 5.7)      # the run right after k_r
    assert min(t["rand"][51:55]) >= 0.66 > t["rand"][55]
    # the page's account of the step and the climb: the gap widens while the factor falls, and their product rises
    gap, factor = m - r, 1 / np.maximum(1 - r, 1e-6)
    assert round(m[k_r], 2) == 0.96 and np.round(gap[[43, 44, 51]], 2).tolist() == [0.15, 0.14, 0.33]
    assert np.round(factor[[44, 51]], 1).tolist() == [4.3, 2.3] and np.round(first[[44, 51]], 2).tolist() == [0.60, 0.76]
    assert np.round(r[[44, 51]], 2).tolist() == [0.77, 0.57] and np.round(m[[44, 51]], 2).tolist() == [0.91, 0.90]
    assert np.allclose(1 - first[k_r + 1:], (1 - m[k_r + 1:]) * factor[k_r + 1:]) and np.round(1 - m[[44, 51]], 2).tolist() == [0.09, 0.10]
    assert int(np.argmax(factor[k_r + 1:])) + k_r + 1 == 47 and round(factor[47], 1) == 5.3 and round(box / 47, 1) == 6.5
    assert (round(first[67], 2), round(second[67], 2), round(c[67], 2), round(box / 67, 1)) == (0.41, 0.27, 0.27, 4.6)
    # a hard mask far inside the outline, random phases from 51 Å: the factor's true size, and no flag
    h = d["hard"]
    hf = 1 / np.maximum(1 - np.array(h["rand"]), 1e-6)
    assert h["kr"] == 6 and round(box / 6) == 51 and int(np.argmax(hf[7:])) + 7 == 9 and round(hf[9]) == 109 and round(h["rand"][9], 3) == 0.991
    assert round(box / 9) == 34 and h["flagged"] is None and 0.94 < min(h["first"][7:12]) and max(h["first"][7:12]) < 0.97
    # k_l is searched after k_r, and the second correction needs k_l > k_r + 1
    assert s["below"] == k_l and d["next"]["kr"] == 65 and d["next"]["below"] == 66 and d["next"]["kl"] is None and d["next"]["second"] is None
    for kr, rand in zip((30, 55), d["moved"]):          # the randomised curve's peak follows k_r
        assert rand[kr + 1] > 0.5 and max(rand[kr + 40:]) < rand[kr + 1] - 0.2


@needs_node
@pytest.mark.parametrize("radius, edge, draws", [(9.0, 3.0, 4), (6.0, 2.0, 1), (4.5, 0.0, 2), (2.5, 0.0, 4)])
def test_mask_correction_is_the_programs(tmp_path, radius, edge, draws):
    """The figure's correction on the shells of a small map, with the program's random phases, gives the curves of
    celeris.abinitio.corrected_masked_fsc (the weights of the whole spectrum, the one-shell rule of the second
    correction), the unmasked curve of a mask too tight to correct included."""
    import torch
    from celeris import abinitio
    n = 32
    g = torch.Generator().manual_seed(5)
    x = torch.arange(n, dtype=torch.float64) - n // 2
    z, y, xx = torch.meshgrid(x, x, x, indexing="ij")
    truth = torch.zeros(n, n, n, dtype=torch.float64)
    for c in (torch.rand(40, 3, generator=g, dtype=torch.float64) - 0.5) * 12:
        truth += torch.exp(-((z - c[0]) ** 2 + (y - c[1]) ** 2 + (xx - c[2]) ** 2) / (2 * 0.9 ** 2))
    h1, h2 = (truth + 0.25 * torch.randn(n, n, n, generator=g, dtype=torch.float64) for _ in range(2))
    rr = torch.sqrt(z ** 2 + y ** 2 + xx ** 2)
    mask = torch.where(rr <= radius, 1.0, torch.where(rr >= radius + edge, 0.0, 0.5 * (1 + torch.cos(torch.pi * (rr - radius) / max(edge, 1e-9))))).double()
    info = {}
    want = abinitio.corrected_masked_fsc(h1, h2, mask, seed=3, parts=True, n_rand=draws, weight="full", leakage=1, note=False, info=info)
    f, f_m, f_r, f_un, k_r = (v.numpy() if torch.is_tensor(v) else v for v in want)
    noise = abinitio.phase_noise((n, n, n), 3, 2 * draws)
    data = tmp_path / "maps.json"
    data.write_text(json.dumps({"h": [h1.reshape(-1).tolist(), h2.reshape(-1).tolist()], "mask": mask.reshape(-1).tolist(),
                                "noise": [v.double().reshape(-1).tolist() for v in noise]}))
    got = node(f"(() => {{ const d = JSON.parse(fs.readFileSync({json.dumps(str(data))}, 'utf8'));"
               f" const r = D.maskCorrection({{halves: d.h, mask: d.mask, n: {n}, dim: 3, noise: i => d.noise[i], draws: {draws}}});"
               " return {un: r.un, masked: r.masked, rand: r.rand, corrected: r.corrected, kr: r.kr, kl: r.kl, flagged: r.flagged}; })()")
    assert got["kr"] == k_r and len(got["un"]) == len(f) == n // 2 + 1
    for name, ours in (("un", f_un), ("masked", f_m), ("rand", f_r), ("corrected", f)):
        assert np.abs(np.array(got[name]) - ours).max() < 2e-5, name
    flagged = got["flagged"] is not None                # (the smallest mask: too tight to correct)
    assert flagged == (info.get("source") == "unmasked") and flagged == (radius == 2.5)
    assert got["kl"] == info.get("leak_k")


def test_phase_randomisation_figure_draws_in_a_browser(tmp_path):
    """The figure of fsc.md starts in headless Chromium in both colour schemes: every picture is drawn, the sentence does
    the arithmetic of the curves and says which rule gives the corrected curve at the ring (k_r, the second correction),
    the step and the climb past k_r are marked beside the plot of the correction's factor with their texts on the page at
    every width, the factor's plot holds its true value, and a mask preset changes the curves and takes the marks away."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        pytest.skip("needs playwright")
    page = wiki.page("fsc").replace('src="/web/', f'src="file://{WEB}/')
    assert 'data-demo="phase-randomisation"' in page
    (tmp_path / "fsc.html").write_text(page, encoding="utf-8")
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception as e:                           # no Chromium installed
            pytest.skip(f"needs playwright's Chromium: {e}")
        try:
            move = ("([label, v]) => { const i = document.querySelector(`#demo-phase-randomisation input[type=range][aria-label=\"${label}\"]`);"
                    " i.value = v; i.dispatchEvent(new Event('input', {bubbles: true})); }")
            for scheme, width in (("dark", 1000), ("light", 1000), ("light", 560)):
                pg = browser.new_page(viewport=dict(width=width, height=900), color_scheme=scheme)
                errors = []
                pg.on("pageerror", lambda e: errors.append(str(e)))
                pg.goto(f"file://{tmp_path}/fsc.html")
                f = pg.locator("#demo-phase-randomisation")
                f.scroll_into_view_if_needed()
                pg.wait_for_function("document.querySelector('#demo-phase-randomisation .dsay')?.textContent.includes('First correction')", timeout=60000)
                # drawn: every canvas holds more than one colour
                drawn = f.evaluate("f => [...f.querySelectorAll('canvas')].map(c => { const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data,"
                                   " s = new Set(); for (let i = 0; i < d.length; i += 4 * 97) s.add(d[i] << 16 | d[i + 1] << 8 | d[i + 2] | d[i + 3] * 16777216); return s.size; })")
                assert len(drawn) == 10 and min(drawn) > 3, drawn
                said = f.locator(".dsay").text_content()
                assert "(0.92 − 0.74) / (1 − 0.74) = 0.69" in said, said
                assert "corrected: 4.2 Å" in f.locator(".dkey").text_content()
                plots = f.locator("canvas.dplot")
                assert plots.count() == 2 and plots.nth(0).get_attribute("data-notes") == "step climb"
                # the marks' texts are on the page whether the plot draws them (a wide page: for screen readers only) or not
                marks = f.locator(".dstep", has_text="Marked on the plot")
                assert marks.count() == 1 and "(1) the step" in marks.text_content() and "(2) the climb back" in marks.text_content()
                assert marks.get_attribute("hidden") is None and ("dsr" in marks.get_attribute("class").split()) == (width == 1000)
                assert marks.evaluate("e => getComputedStyle(e).display") != "none"
                assert 4 < float(plots.nth(1).get_attribute("data-top")) < 7          # (the factor's peak, right past k_r)
                assert "×3.8 at 6.7 Å" in f.text_content()
                plots.nth(1).scroll_into_view_if_needed()
                box = plots.nth(1).bounding_box()                 # a click on the factor's plot chooses the ring in both
                pg.mouse.click(box["x"] + 46 + (box["width"] - 60) * 43 / 128, box["y"] + 40)
                pg.wait_for_function("document.querySelector('#demo-phase-randomisation').textContent.includes('×4.9 at 7.1 Å')", timeout=60000)
                assert "= 0.72" in f.locator(".dsay").text_content()
                say = lambda: " ".join(f.locator(".dsay").text_content().split())
                pg.evaluate(move, ["Ring looked at", 42])        # k_r: random phases, the masked FSC kept
                pg.wait_for_function("document.querySelector('#demo-phase-randomisation .dsay').textContent.includes('the first ring with random phases')", timeout=60000)
                assert "keeps the FSC in the mask through this ring, 0.96" in say() and "applied from the next ring on" in say()
                assert "no correction at 7.3 Å" in f.text_content()
                pg.evaluate(move, ["Ring looked at", 67])        # past k_l: the second correction's lower value
                pg.wait_for_function("document.querySelector('#demo-phase-randomisation .dsay').textContent.includes('second correction')", timeout=60000)
                assert "= 0.41" in say() and "reads 0.27 here, and the lower value is kept: 0.27" in say()
                pg.evaluate(move, ["Phases random from", 65])    # k_l would be k_r + 1
                pg.wait_for_function("document.querySelector('#demo-phase-randomisation .dsay').textContent.includes('There is no second correction')", timeout=60000)
                pg.evaluate(move, ["Mask edge, from the protein", -8])
                pg.evaluate(move, ["Phases random from", 6])
                pg.evaluate(move, ["Ring looked at", 9])         # the factor is not capped
                pg.wait_for_function("document.querySelector('#demo-phase-randomisation').textContent.includes('×109 at 34.1 Å')", timeout=60000)
                assert 105 < float(plots.nth(1).get_attribute("data-top")) < 115 and "×109" in plots.nth(1).get_attribute("aria-label")
                assert "multiplies every small difference by 109" in say()
                f.locator("button", has_text="by the rule").click()
                f.get_by_role("button", name="Loose and soft").click()
                pg.wait_for_function("document.querySelector('#demo-phase-randomisation .dkey').textContent.includes('corrected: 4.1')", timeout=60000)
                assert plots.nth(0).get_attribute("data-notes") == "" and float(plots.nth(1).get_attribute("data-top")) < 1.1
                assert not errors, errors
                pg.close()
        finally:
            browser.close()


@needs_node
def test_waves():
    """The broad and the fine waves add up to the picture; the outline (40 Å) is in less than 1 % of the waves."""
    d = node("(() => { const n = 128, im = D.project(D.atoms(MODEL), D.euler(0, 90, 90), n, 2.4, 2.4), S = D.spectrum(im), k = n * 2.4 / 40, f = w => D.filtered(S, n, D.keepWave(w, k));"
             "const lo = f('low'), hi = f('high'); return {err: Math.max(...im.map((v, i) => Math.abs(lo[i] + hi[i] - v))), top: Math.max(...im), cc: D.correlation(lo, im)}; })()")
    assert d["err"] < 1e-4 * d["top"] and d["cc"] > 0.85 and np.pi * (128 * 2.4 / 40) ** 2 / 128 ** 2 < 0.012


@needs_node
def test_motion_is_found_from_the_frames():
    """The path is found to about 1 Å from the noisy frames, however far the sample moves."""
    err = node("(() => { const F = D.field(MODEL, 128, 4, 4, 170, 3), t = Math.max(...F.img), S = D.spectrum(F.img.map(v => v / t)); return [0, 25, 60].map(a => {"
               "const p = D.driftPath(a), m = D.movie(S, 128, 4, p, 0.9); return Math.sqrt(p.reduce((s, q, f) => s + (q[0] - m.found[f][0]) ** 2 + (q[1] - m.found[f][1]) ** 2, 0) / p.length); }); })()")
    assert max(err) < 1.5


@needs_node
def test_picking_lessons():
    """A low threshold finds every particle and picks noise too, a high one misses some; a wrong disc size is worse; the
    ice crystal has the best score."""
    d = node("(() => { const m = D.micrograph(MODEL, 256, 5, 1.2), S = D.spectrum(m.img), r = (size, t) => { const j = D.judge(D.discPicks(S, 256, 5, size).picks, m.at, 5, t); return [j.found, j.wrong]; };"
             "const b = D.discPicks(S, 256, 5, 150).picks[0], strong = D.micrograph(MODEL, 256, 5, 2.5);"
             "return {n: m.at.length, ice: m.ice.length, low: r(150, 1), mid: r(150, 3), high: r(150, 4.5), small: r(80, 2), large: r(280, 2), best: Math.hypot(b[0] - m.ice[0][0], b[1] - m.ice[0][1]),"
             "noisy: D.judge(D.discPicks(D.spectrum(strong.img), 256, 5, 150).picks, strong.at, 5, 2).found}; })()")
    assert (d["n"], d["ice"]) == (21, 1)                                   # what the caption says
    assert d["low"][0] == 21 and d["low"][1] > 20 and d["mid"][0] > 18 and d["mid"][1] < 5 and d["high"][0] < 15
    assert d["small"][1] > 50 and d["large"][0] < 5 and d["best"] < 4 and d["noisy"] > 16


@needs_node
def test_a_reference_appears_in_noise():
    """Images of pure noise aligned to a reference average to the reference."""
    a, b = node("['smiley', 'protein'].map(k => { const a = new D.Aligner(D.references(MODEL, 36)[k], 36); a.add(600); return a.likeness(); })")
    assert a > 0.7 and b > 0.55


@needs_node
def test_sharpening_lessons():
    """The right B-factor restores the strength of the detail; without weighting by the FSC much of the map is then noise."""
    d = node("(() => { const w = D.fscWorld(MODEL), h = D.halves(w, {particles: 2e5, mask: 'none', shared: false}), r = (B, q) => { const s = D.sharpness(w, h, B, q); return [s.strength, s.noise]; };"
             "return {raw: r(0, false), full: r(D.BLUR, false), weighted: r(D.BLUR, true), over: r(400, true)}; })()")
    assert d["raw"][0] < 0.5 and d["full"][0] == pytest.approx(1, abs=0.01) and d["full"][1] > 0.25
    assert d["weighted"][0] > 0.9 and d["weighted"][1] < 0.05 and d["over"][0] > 3 and d["over"][1] > 0.3


@needs_node
def test_only_the_right_helix_matches():
    """A helix with the pitch of the virus and another twist has its lines at the same heights, but does not match."""
    right, pitch, half, far = node("(() => { const t = D.helixPower(D.TMV.rise, D.TMV.twist); return [[1.41, 22.03], [1.5, 23.4], [1.41, 22.5], [2, 30]].map(q => D.patternLikeness(t.p, D.helixPower(...q).p)); })()")
    assert right > 0.999 and 0.6 < pitch < 0.95 and half < 0.75 and far < 0.6


@needs_node
def test_the_missing_wedge_hides_flat_membranes():
    """At 60 degrees the membrane across the beam is nearly gone and the one along it is not; at 90 both are back."""
    d = node("(() => { const n = 128, o = D.cellSlice(n), m = o.reduce((a, b) => a + b, 0) / o.length, S = D.spectrum(o.map(v => v - m)); return [60, 90].map(a => { const c = D.tiltCoverage(n, a, 3);"
             "return [...D.filtered(S, n, (r, x, y) => c.w[y * n + x])]; }); })()")
    part, full = (np.reshape(v, (128, 128)) for v in d)
    flat, upright = (slice(105, 108), slice(45, 85)), (slice(45, 80), slice(110, 113))
    assert part[flat].mean() < 0.25 * full[flat].mean() and part[upright].mean() > 0.7 * full[upright].mean()


@needs_node
def test_two_slices_agree_only_where_they_cross():
    """The common line lies in both slices, and the transforms of two projections are the same along it, not beside it."""
    on, off, gap = node("(() => { const n = 64, x = D.atoms(MODEL, 1), T = A => { const re = Float64Array.from(D.project(x, A, n, 4, 4)), im = new Float64Array(n * n); D.fft2(re, im, n);"
                        " for (let y = 0; y < n; y++) for (let q = 0; q < n; q++) if ((q + y) & 1) { re[y * n + q] *= -1; im[y * n + q] *= -1; } return {re, im}; }, A = D.euler(0, 90, 90), a = T(A), r = [[], [], []];"
                        " for (const v of [[60, 55], [100, 80], [30, 120], [140, 40]]) { const B = D.euler(...v, 90), b = T(B), L = D.commonLine(A, B), t = ([p, q]) => [-q, p];"
                        " r[0].push(D.lineAgreement(D.alongLine(a, L.a), D.alongLine(b, L.b))); r[1].push(D.lineAgreement(D.alongLine(a, t(L.a)), D.alongLine(b, t(L.b))));"
                        " for (const [M, l] of [[A, L.a], [B, L.b]]) r[2].push(Math.max(...[0, 1, 2].map(i => Math.abs(M[i] * l[0] + M[3 + i] * l[1] - L.d[i])))); } return r; })()")
    assert min(on) > 0.95 and np.mean(off) < 0.6 and max(gap) < 1e-9


@needs_node
def test_refinement_goes_from_a_blob_to_a_map():
    """From a map blurred to 100 A, little noise: the directions are found and the halves agree finer each time."""
    first, last = node("(() => { const x = D.atoms(MODEL), s = D.slices(x, 'all', 200, 1), R = new D.Refinement(s, D.coarse(D.density(x), 2.5)), o = []; for (let r = 0; r < 4; r++) {"
                       " R.prepare(); s.forEach((_, i) => R.match(i)); R.finish(); o.push([R.k, D.placed(s.map((_, i) => R.pose(i)), s, 15, false).share]); } return [o[0], o[3]]; })()")
    assert last[1] > 0.95 > first[1] and last[0] > first[0]


@needs_node
def test_ab_initio_small_groups_and_the_start_that_gets_stuck():
    """initialmodel.md: from the first start small groups find the shape, all pictures at once do not."""
    groups, all_ = node("(() => { const s = D.slices(D.atoms(MODEL), 'all', D.NAB, 3), b = D.ABSEEDS[0]; return [['groups', 60], ['all', 12]].map(([w, T]) => {"
                        " const S = new D.Solver3D(s, D.randomBlobs(b), {step: D.ABSTEP}), g = D.random(100 + b); for (let r = 0; r < T; r++) D.abinitioRound(S, w, r / (T - 1), g);"
                        " s.forEach((_, i) => S.match(i, 1)); return D.placed(S.poses, s, 15).share; }); })()")
    assert groups > 0.7 and all_ < 0.4


@needs_node
def test_real_classes_come_back_and_classes_of_noise_do_not():
    two, one, sure = node("(() => { const f = kind => { const m = D.mixture(MODEL, kind), L = [4, 6].map(seed => { const C = new D.Classes3D(m, 2, {seed}); for (let r = 0; r < 14; r++) C.step(D.cooling(r)); return C; });"
                          " return [D.sameSorting(L[0].label, L[1].label, 2), L[0].p.reduce((s, q) => s + Math.max(...q), 0) / L[0].p.length]; }, a = f('two'), b = f('one'); return [a[0], b[0], b[1]]; })()")
    assert two > 0.8 and one < 0.65 and sure > 0.95


@needs_node
def test_local_regularisation_bands_and_gain():
    """The bands are celeris.localreg's, and the belt loses its noise while the core keeps its detail."""
    import torch
    from celeris import localreg
    ks = node("D.BANDS")
    assert np.allclose(np.array(ks[1:]) / ks[:-1], localreg.BAND_RATIO)
    r = np.linspace(1, 1.2 * ks[-1], 300)
    got = np.array(node(f"D.BANDS.map((_, j) => {json.dumps(list(r))}.map(D.bandOf(j)))"))
    want = np.array([localreg.band_filter(torch.tensor(r), ks, j).numpy() for j in range(len(ks))])
    assert np.abs(got.sum(0) - 1).max() < 1e-9 and np.abs(got - want).max() < 1e-6
    belt, core = node("(() => { const w = D.beltWorld(MODEL), m = D.beltMaps(w, 0.3); return ['belt', 'core'].map(r => D.fineError(w, m.uniform, w[r]) / D.fineError(w, m.local, w[r])); })()")
    assert belt > 3 and core > 0.9


@needs_node
def test_model_in_a_map():
    """refinemodel.md: the blurred start finds the place, the sharp map alone can miss it, a high weight strains the bonds."""
    soft, sharp, strained = node("(() => { const m = [8, 5.6, 4].map(d => D.chainMap(0.1, d)), run = (seed, levels, w) => { const X = D.bentChain(3, seed); for (const l of levels) D.relax(X, m[l], w, 1600); return [D.offBy(X), D.bondsOff(X)]; }, S = [1, 2, 3, 4, 5, 6];"
                                 " return [S.map(s => run(s, [0, 1, 2], 10)), S.map(s => run(s, [2], 10)), S.map(s => run(s, [0, 1, 2], 1000))]; })()")
    assert np.median([o for o, _ in soft]) < 0.4 < 1 < np.max([o for o, _ in sharp])
    assert np.median([b for _, b in strained]) > 3 * np.median([b for _, b in soft])


@needs_node
def test_contrast_rises_with_the_defocus():
    """ctf.md: 10 % in focus (the amplitude contrast alone), about 24 % at 2.5 µm, and never falling on the way."""
    c = node("(() => { const n = 256, o = D.project(D.atoms(MODEL), D.euler(0, 90, 90), n, 2, 2.4), re = Float64Array.from(o), im = new Float64Array(n * n), P = []; D.fft2(re, im, n);"
             " for (let k = 1; k < n * n; k++) { const x = k % n, y = Math.floor(k / n); P.push([Math.hypot(x < n / 2 ? x : x - n, y < n / 2 ? y : y - n) / (2 * n), re[k] ** 2 + im[k] ** 2]); }"
             " return [0, 0.5, 1, 1.5, 2, 2.5].map(d => D.contrast(P, d * 1e4, 300)); })()")
    assert abs(c[0] - 0.10) < 0.005 and abs(c[-1] - 0.24) < 0.01 and c == sorted(c)


@needs_node
def test_a_better_map_leaves_fewer_directions():
    """refine3d.md: about 21 of 183 directions fit a typical picture at the start, 5 after a round."""
    n, first, then = node("(() => { const x = D.atoms(MODEL), s = D.slices(x, 'all', 600, 2), R = new D.Refinement(s, D.coarse(D.density(x), 2.5)), f = () => { R.prepare(); return Array.from({length: 40}, (_, i) =>"
                          " D.byDirection(R.half[i % 2], i >> 1).fit.filter(v => v > 0.5).length).sort((a, b) => a - b)[20]; }, a = f(); s.forEach((_, i) => R.match(i)); R.finish(); return [D.byDirection((R.prepare(), R.half[0]), 0).dirs.length, a, f()]; })()")
    assert n == 183 and 15 <= first <= 27 and then <= 7


@needs_node
def test_the_votes_of_the_pixels_are_the_classification():
    """class3d.md: the votes a picture's pixels give sum to the difference of the log-likelihoods that the sorting uses."""
    for votes, odds in node("(() => { const C = new D.Classes3D(D.mixture(MODEL, 'two'), 2, {seed: 4}); C.compare(16); return [0, 4, 200].map(i => [D.votes(C, i).vote.reduce((a, b) => a + b, 0), C.L[i][0] - C.L[i][1]]); })()"):
        assert abs(votes - odds) < 1e-3 * max(1, abs(odds))


@needs_node
def test_symmetry_searches_a_part_and_inserts_every_copy():
    """symmetry.md: the searched part holds one of every set of copies; a wrong group still gives halves that agree."""
    d = node("(() => { const w = D.symmetryWorld(MODEL, 'alike'), o = {}; for (const g of ['C1', 'C2', 'D2', 'C4']) { const R = new D.Symmetric(w, g), m = R.build(200), P = R.place(5), v = P.map(A => D.project(w.xyz, A, 64, 4, 6));"
             " o[g] = {tried: R.S.scan(0).length / R.all, copies: P.length, inside: w.images.filter((_, i) => D.inUnit(R.place(i)[0].slice(6), g)).length, alike: Math.min(...v.map(q => D.correlation(q, v[0]))), halves: m.resolution, real: m.real}; } return o; })()")
    for g, k in (("C1", 1), ("C2", 2), ("D2", 4), ("C4", 4)):
        assert abs(d[g]["tried"] - 1 / k) < 0.02 and d[g]["copies"] == k and d[g]["inside"] == 200
    assert d["D2"]["alike"] > 0.999 and d["C2"]["alike"] > 0.999 and d["C4"]["alike"] < 0.95
    assert d["D2"]["halves"] < d["C1"]["halves"] and d["C4"]["halves"] <= 1.05 * d["C1"]["halves"] and d["C4"]["real"] > 1.4 * d["C1"]["real"]


@needs_node
def test_a_moving_part_must_be_large_enough():
    """localrefine.md: the share of pictures whose swing is found, and without trying."""
    run = ("([part, noise, remove]) => { const W = new D.SwingingSpike(SPIKE, {part, noise, remove}), none = W.share(W.angles.map(() => 0)); for (let r = 0; r < 6; r++) W.step(); return [W.share(), none, W.common()]; }")
    large, small, noisy, held = node(f"[['both', 4, true], ['rbd', 4, true], ['rbd', 8, true], ['rbd', 4, false]].map({run})")
    assert large[0] > 0.97 and 0.6 < small[0] < 0.8 and noisy[0] < 0.5 and held[0] < held[1] + 0.05
    assert max(abs(x[2]) for x in (large, small, noisy)) < 2 and abs(held[2]) > 10      # nothing subtracted: all arms off by the same angle


@needs_node
def test_modes_are_the_covariance_start_and_coordinates():
    """modes3d.md: the figure's operator is the start operator of the covariance fit (second moments without their diagonal),
    its coordinates are the fit's ridge solve, and a mode reproduces between the halves only when something moves."""
    import torch
    from celeris import covmodes
    rho, x, y, z = node("(() => { const g = D.random(3), rho = Array.from({length: 5}, () => Array.from({length: 12}, () => D.random(1) && 2 * g() - 1)), x = (v => v.map(q => q / Math.hypot(...v)))(Array.from({length: 12}, () => 2 * g() - 1));"
                        " return [rho, x, Array.from(D.modeOperator(rho, x)), rho.map(r => D.modeCoordinate(r, x, 1.7))]; })()")
    R, X = torch.tensor(rho, dtype=torch.float64), torch.tensor(x, dtype=torch.float64)
    T = covmodes.target(R, torch.zeros_like(R), torch.ones_like(R))                 # no scale: T = rho rho^T
    grad = covmodes.plain_grad(X[None, None].expand(len(R), 1, -1), T, power=True)[2]
    assert np.allclose(-grad.sum((0, 1)).numpy(), y, atol=1e-9)
    Bt = 1.7 * X[None, None].expand(len(R), 1, -1)                                  # the rows of the mode sd x u (u a unit picture), B^T (m, K, 2P)
    Sig = torch.linalg.inv(torch.eye(1, dtype=torch.float64) + Bt @ Bt.transpose(1, 2))
    assert np.allclose((Sig @ (Bt @ R[:, :, None]))[:, 0, 0].numpy(), [q[0] for q in z], atol=1e-9)
    assert np.allclose(Sig[:, 0, 0].numpy(), [q[1] for q in z], atol=1e-12)
    run = "kind => { const W = new D.MovingSpike(SPIKE, {kind}); return [W.halfCc, W.follows(), W.near(-2).angle, W.near(2).angle, W.s]; }"
    moves, still = node(f"['moves', 'still'].map({run})")
    assert moves[0] > 0.85 and abs(moves[1]) > 0.9 and abs(moves[3] - moves[2]) > 25      # the pictures at the two ends: arms 25 deg apart
    assert still[0] < 0.5 and still[4] > 0                                               # noise gives a mode too; it does not come back


@needs_node
def test_weights_and_noise_are_those_of_the_pictures():
    """A picture's shares add up to 1 in both sums of the 2D averages and over its orientations; noise is the picture's own."""
    em, ab, nv, group = node("(() => { const d = D.viewImages(MODEL, 48, 4.5, 0.01, 10), e = new D.EM({n: 48, images: d.images, sd: d.sd, K: 4, seed: 4}); e.prepare(); e.flat.forEach((_, i) => e.add(i, e.judge(i)));"
                             " const s = D.slices(D.atoms(MODEL), 'all', 40, 3), S = new D.Solver3D(s, D.randomBlobs(6), {step: D.ABSTEP}); S.prepare(4); s.forEach((_, i) => S.share(i));"
                             " const g = D.sample(300, 80, D.random(1)); return [e.w.reduce((a, b) => a + b, 0), S.sets.map(h => h.reduce((a, q) => a + q.w, 0)), [Math.min(...s.map(q => q.nv)), s.nv, Math.max(...s.map(q => q.nv))], new Set(g).size]; })()")
    assert abs(em - 30) < 1e-9 and all(abs(x - 1) < 1e-9 for x in ab) and nv[0] < nv[1] < nv[2] and group == 80


@needs_node
def test_resolution_is_the_last_shell_above_the_threshold():
    assert node("[D.finest(17), D.finest(9)]") == [16, 32]


@needs_node
def test_simple_refinement_finds_the_side_and_improves():
    """refine3d.md, the simple figure: one of six views fits clearly best; 10 degrees off at the start, 4 in the end."""
    six, err = node("(() => { const {images, S} = D.sidesWorld(MODEL), P = D.SIDES, x = D.bandPicture(images[P.i], P.lims[0]), six = D.sixSides(S, P.i).map(o => [o.right, D.correlation(o.v, x)]), err = [];"
                    " P.lims.forEach((l, k) => { S.prepare(l); images.forEach((_, i) => S.match(i, P.fine)); err.push(D.placed(S.poses, images, 15, false).median); if (k < 3) S.finish(images.map((_, i) => i), P.lims[k + 1] + 2); }); return [six, err]; })()")
    best = [c for ok, c in six if ok]
    assert len(six) == 6 and len(best) == 1 and best[0] > 0.04 + max(c for ok, c in six if not ok)
    assert 8 < err[0] < 12 and err[1] < 6 and err[3] < 4.5


@needs_node
def test_simple_2d_classes_separate_in_the_second_round():
    """class2d.md, the simple figure: mixed after one round, separate from the second on."""
    pure = node("(() => { const w = D.pilesWorld(MODEL), o = []; for (let k = 0; k < 5; k++) { w.em.step(); const c = [[0, 0], [0, 0]]; w.em.best.forEach((h, i) => { c[Math.floor(h / 72)][w.truth[i]]++; });"
                " o.push((Math.max(...c[0]) + Math.max(...c[1])) / w.truth.length); } return o; })()")
    assert pure[0] < 0.8 and min(pure[1:]) > 0.98


@needs_node
def test_simple_3d_classes_come_back_only_when_they_are_real():
    """class3d.md, the simple figure: the two sortings of its last step, for two states and for one."""
    two, one = node("['two', 'one'].map(kind => { const P = D.SORT, m = D.mixture(MODEL, kind, P.noise, P.count), L = [P.seed, P.again].map(seed => { const C = new D.Classes3D(m, 2, {seed}); while (C.round < P.rounds) C.step(D.cooling(C.round)); return C.label; });"
                    " return D.sameSorting(L[0], L[1], 2); })")
    assert two > 0.9 and one < 0.75


@needs_node
def test_every_demo_exists_and_its_page_loads_it():
    assert set(node("Object.keys(D.demos)")) == set(wiki.DEMOS)
    used = set()
    for name in wiki.names():
        with open(wiki._path(name), encoding="utf-8") as fh:
            demos = wiki.demos_of(fh.read())
        out = wiki.page(name)
        assert ("/web/wikidemo.js" in out) == bool(demos), name
        if demos:                                   # the coordinates come before the script that draws them
            assert out.index("/web/wikimodel.js") < out.index("/web/wikispike.js") < out.index("/web/wikidemo.js"), name
        for d, caption in demos:
            assert d in wiki.DEMOS and caption.strip(), f"{name}: {d}"
            assert f'data-demo="{d}"' in out
            used.add(d)
    assert used == set(wiki.DEMOS)


def test_text_after_a_block_is_its_own_paragraph():
    out = wiki._render('# T\n\n## In plain words\n\nWords.\n\n{{demo ctf "A caption."}}\n\nAfter.\n\n## The problem\n\nText.')
    assert re.search(r'<section class="plain">.*Words\..*</section>\s*<figure class="wdemo"', out, re.S)
    assert "<p>After.</p>" in out and out.count("<section") == 1
