# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Exemplar, the model editor of a Refine model in map / Fit model into map job (web/exemplar.js on web/modelreport.js and
web/modeledit.js), in real browsers (Chromium and Firefox): Coot's mouse and keys with real mouse / key events, the fix
queue, and a building edit through the buttons with undo / redo across the change of atoms.

    python scripts/modeledit_check.py --url http://127.0.0.1:8765 --job 002 [--browsers chromium firefox]
        [--size 1440x900] [--shots DIR]

Checks (each printed ok / FAIL; exit 1 on any failure):
  wheel            the map's level moves (the threshold slider), the camera does not; the level is shown over the view
  shift/ctrl+wheel the camera zooms, the level stays
  right-drag       down zooms in (the distance shrinks, as Coot), no turn
  middle-drag      moves (the centre of rotation moves with the view, as Coot; or a screen pan), no turn; left-drag turns
  middle-click     on a residue: chosen and centred
  space            (Whole model mode) Space / Shift+Space: the next / previous residue, the view's centre on it, the zoom kept
  show all         Shift+A: no residue chosen, the camera back out on the whole structure; the Show all button is there
  level kept       the page opened again shows the level left (by the wheel, then by the map checks)
  queue -> fix     first, in Fix mode: a fix queue row clicked (a residue missing atoms when there is one) chooses and centres
                   the residue, its row names the fix to try first (suggested: ...) and the edit card highlights it; s
                   runs it, the card shows the edit's effect before Accept, Enter keeps it and the residue leaves To fix
                   (Fixed); Space goes to the next residue of the queue; Ctrl+Z takes the edit back
  R                refines the sphere at the residue under the pointer
  ctrl-drag        pulls an atom of the running zone
  tug              tug mode (U): a plain drag next to the model turns the view, one that starts on an atom pulls it (hand cursor)
  build            Mutate (to TRP) runs, Enter keeps it: atoms + 6; Ctrl+Z: as before; Ctrl+Y: again
  health           the health bar (job start -> now) is filled and shows the edit's change
  versions         Save version… lists one
  mesh             Mesh with a map radius: Coot's lines (mapmesh.js isosurface of a sub-box) drawn, times of fetch /
                   extraction; the wheel's level extracts again
  map sampling     the Maps panel's Mesh sampling ×2: the mesh's sub-box on a grid of half a voxel (step 0.5, the same
                   cube and start), about 4 x the segments, the level, the camera and the editor's map unchanged; the
                   ×1 mesh's vertices lie on the ×2 mesh (median distance < 0.15 voxel); frame times while the view turns
                   at ×1 and ×2 (--shots: sampling_x1 / _x2); a B on the view's map keeps the sampling; back to ×1
  maps             the Maps panel: three maps added (a sharpened map of the menu, + Sharpened, a file through Upload…
                   with --upload-map, else + Blurred), each drawn as its own mesh at its own level and colour, the
                   wheel on a chosen mesh row sets its level (not the view's), visibility off / on / off, the target
                   changed to the sharpened row (the editor refines against it, one edit, the header names it), Undo /
                   Redo walk through it, the page opened again shows the same maps, levels, colours and target; back to
                   the job's map alone (--shots: maps_three_*, maps_panel_*, maps_target_*, maps_reload_*)
  --only maps      opens the page and runs the mesh / map checks alone
  --only glycans   on a model whose glycan at --root was taken out (a model map of tests/data/frag_glycan_plant.pdb with
                   the sugars, the model without them): Next sugar (l) adds the NAG, Enter keeps it; Build tree (Shift+L)
                   adds the rest until the map supports none, Enter; i / Shift+I / b and the Parent / Child buttons walk
                   the tree; Ctrl+Z twice gives the atoms as before
  --only select    Exemplar's selection, loop key, slab options, panel grips, Numbers tab, Ramachandran marker, a Whole model
                   run that follows its target, NCS known early (selection_checks)
  --only flex      Flexible fit: the key card lists d; d on the chosen residue starts it (the run line names the blur level
                   while it is on one), it settles at the job's resolution, Enter keeps it (one edit), Ctrl+Z takes it
                   back; the Tools card's Zone / Chain buttons are inside the pane
  rebuild          (also --only rebuild) the key card lists Shift+Y; Shift+Y starts candidate 1 of the residue +- 2, ▶ the
                   next candidate (no edit made), Enter keeps it (one edit), Ctrl+Z takes it back
  --only swing     Swing (modelswing.py): the key card lists Shift+Z; the Tools card's Swing row; Shift+Z on the first
                   chain's fifth residue from its end starts placement 1 of the segment to the chain end (the run's
                   residues, the placement count), ▶ moves to the next one when there are several (no edit), Enter keeps
                   it (one edit, "swing" in the history), Ctrl+Z takes it back
  --only ss        on a model with a disulfide not formed (--ss A:14, its record taken out, the SG turned away): the key
                   card lists Shift+S / Shift+X; the fix queue's row names Form disulfide; the Build card's Disulfide list
                   holds the partner (can close); Shift+S forms it, Enter keeps it (one edit, the SG - SG bond drawn);
                   Ctrl+Z takes it back (no bond), Ctrl+Y again; Shift+X breaks it, Enter, Ctrl+Z
  --only waters    Find waters (Build) on a model with waters left out of its map's model: the sliders follow a drag
                   (the same inputs, the list narrowing), Defaults; a list item goes to its site and the residues in
                   sticks follow the view's centre there (the chosen residue kept), a middle-drag moves them with it; a
                   site's add keeps the panel and its sliders, the site leaves the list, the next one is chosen; Ctrl+Z
                   takes it back; not water (out of the list, also after Find again), Bring back; Add all N (one edit,
                   one Ctrl+Z); the w key on a listed site adds it as the item's add does (the site leaves the list, the
                   next one is chosen); the Find waters / Blobs panels collapse (summary, ◀ ▶ kept) and close; Check placed:
                   the list of waters that break a rule follows a slider without a request, an item goes there, its
                   delete and Remove all are one edit each
  --only fixall    Fix all (fixall.py) on a model with problems: the run ends with a review list in the queue's place; a row
                   chosen centres its residue and draws its proposal; Accept applies it as one edit (Ctrl+Z takes it back);
                   Accept all improved applies every improved item, one edit each; Keep as is on a queue row marks it
                   (the row says so, the Deposition check lists it as an intended outlier) and the mark comes off again.
  --only chainend  Add residue at both ends of the first chain with its sequence (plus one residue each side) in the
                   Sequence box: the sequence's types with side chains; a sequence it does not match: ALA and why
  --only jobs      Exemplar's Jobs tab (web/exjobs.js): Validate, Find unexplained density and Refine the whole model
                   started from the tab run as jobs of the queue while the editor stays usable (] moves on); each
                   result opens in the tab: Validate's numbers and residues (a residue's link chooses it), the blobs and
                   the difference layer in the Maps panel, the refined model as a ghost, Take all one edit (Ctrl+Z
                   takes it back)
  --only clicks    while a zone refines (op live_start on the chosen residue +- 1): clicks on residues outside it (plain,
                   Shift, double, middle, Ctrl, Ctrl-drag) change nothing - the chosen residue, the zone, no request, no
                   edit - and the message line says "outside the refining zone"; R with the pointer outside does not refine
                   there; a click on a zone atom chooses its residue; Ctrl-drag on a zone atom grabs it every time (6 in a
                   row as the model moves, while another request is held back 1.5 s, macOS's Ctrl+click as the right
                   button, two right after a Ctrl-drag's Refine started with its start held back); after Esc a click picks
                   any residue again
Use a copy of a project: the check's edits are kept in the job's data/NNN/model_edit (undone at the end).
"""
import argparse
import os
import sys
import time

ST = "document.querySelector('#stage')"
CAM = f"() => {{ const v = {ST}._viewer.state; return {{q: v.q.slice(), dist: v.dist, pan: v.pan.slice(), ctr: v.ctr.slice()}}; }}"
SLIDER = "() => +document.querySelector('#v3l').value"


def _near(a, b, tol=1e-6):
    return all(abs(x - y) <= tol for x, y in zip(a, b))


def run(pw, kind, a, res):
    w, h = (int(x) for x in a.size.split("x"))
    args = (["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"] if a.angle == "swiftshader" else
            ["--use-angle=vulkan", "--enable-features=Vulkan", "--ignore-gpu-blocklist", "--enable-gpu"] if a.angle == "vulkan" else
            ["--use-gl=angle", f"--use-angle={a.angle}", "--ignore-gpu-blocklist", "--enable-gpu"]) if kind == "chromium" else []
    prefs = {"webgl.force-enabled": True, "webgl.disabled": False} if kind == "firefox" else None
    exe = {"executable_path": a.chromium} if (kind == "chromium" and a.chromium) else {}
    browser = (pw.chromium.launch(args=args, **exe) if kind == "chromium" else pw.firefox.launch(firefox_user_prefs=prefs))
    ctx = browser.new_context(viewport={"width": w, "height": h})
    from celeris import webauth
    webauth.browser_login(ctx, a.url)
    page = ctx.new_page()
    errs = []
    page.on("pageerror", lambda e: errs.append(str(e)))
    page.on("dialog", lambda d: d.accept(d.default_value or "check"))
    ok = lambda name, cond, info="": res.append((name, bool(cond), info))   # noqa: E731

    def open_page(mode="fix"):
        page.goto(a.url.rstrip("/") + "/project", wait_until="domcontentloaded")
        page.wait_for_timeout(1500)
        page.evaluate("n => { location.hash = n + '/exemplar'; }", a.job)
        page.wait_for_selector("#mrlex", timeout=90000)      # an address with /exemplar: the light first screen, then the click
        page.wait_for_timeout(1000)
        if page.query_selector("#terms-ok"):           # the licence dialog over the page (a new browser profile)
            page.click("#terms-ok")
        page.click("#mrlex")
        page.wait_for_function(f"() => {ST} && {ST}._overlay && {ST}._viewer && {ST}._viewer.head && {ST}._ex", timeout=90000)
        page.wait_for_function(f"() => {ST}._edit && {ST}._edit.info && {ST}._ex.queue()", timeout=180000)
        if page.query_selector("#terms-ok"):           # the licence dialog (once per browser)
            page.click("#terms-ok")
        set_mode(page, mode)
        page.wait_for_timeout(2500)

    open_page("fix")
    box = page.locator("#mrv3 canvas").first.bounding_box()
    cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    if not a.only:
        queue_checks(page, kind, a, ok)
    if a.only == "select":
        selection_checks(page, kind, a, ok)
        ok("no js errors", not errs, "; ".join(e[:200] for e in errs[:3]))
        ctx.close()
        browser.close()
        return res
    if a.only in ("maps", "glycans", "flex", "rebuild", "swing", "ss", "waters", "chainend", "jobs", "fixall", "numbers", "clicks"):
        {"numbers": number_checks, "maps": map_checks, "glycans": glycan_checks, "flex": flex_checks, "rebuild": rebuild_checks, "swing": swing_checks,
         "ss": ss_checks, "waters": water_checks, "chainend": chain_end_checks, "jobs": job_checks,
         "fixall": fixall_checks, "clicks": click_checks}[a.only](page, kind, a, ok, cx, cy)
        ok("no js errors", not errs, "; ".join(e[:200] for e in errs[:3]))
        ctx.close()
        browser.close()
        return res
    # ---------------------------------------------------------------- wheel: the level
    page.mouse.move(cx, cy)
    s0, c0 = page.evaluate(SLIDER), page.evaluate(CAM)
    for _ in range(3):
        page.mouse.wheel(0, -100)
        page.wait_for_timeout(120)
    s1, c1 = page.evaluate(SLIDER), page.evaluate(CAM)
    note = page.evaluate("() => { const e = document.querySelector('.mr-lvl'); return e ? [e.classList.contains('on'), e.textContent] : [false, ''] }")
    ok("wheel", s1 > s0 and abs(c1["dist"] - c0["dist"]) < 1e-9 and (note[0] or note[1].startswith("Level")),      # (a slow frame: the note may have faded)
       f"slider {s0} -> {s1}, dist {c0['dist']:.4f} -> {c1['dist']:.4f}, '{note[1]}'")
    level_left = s1
    # ---------------------------------------------------------------- Shift / Ctrl + wheel: zoom
    for mod in ("Shift", "Control"):
        c0, s0 = page.evaluate(CAM), page.evaluate(SLIDER)
        page.keyboard.down(mod)
        page.mouse.wheel(0, 200)
        page.keyboard.up(mod)
        page.wait_for_timeout(200)
        c1, s1 = page.evaluate(CAM), page.evaluate(SLIDER)
        ok(f"{mod.lower()}+wheel", c1["dist"] > c0["dist"] * 1.05 and s1 == s0, f"dist {c0['dist']:.3f} -> {c1['dist']:.3f}, slider {s0} -> {s1}")
    # ---------------------------------------------------------------- right-drag: zoom
    def rdrag(dy):
        page.mouse.move(cx, cy)
        page.mouse.down(button="right")
        page.mouse.move(cx, cy + dy, steps=8)
        page.mouse.up(button="right")
        page.wait_for_timeout(200)
        return page.evaluate(CAM)
    c0 = page.evaluate(CAM)
    c1 = rdrag(60)                                   # down: zoom in (Coot)
    c2 = rdrag(-150)                                 # up: zoom out (net out, as the later checks expect)
    ok("right-drag", c1["dist"] < c0["dist"] / 1.2 and c2["dist"] > c1["dist"] * 1.5 and _near(c2["q"], c0["q"]) and _near(c2["pan"], c0["pan"]),
       f"down {c0['dist']:.3f} -> {c1['dist']:.3f}, up -> {c2['dist']:.3f}")
    # ---------------------------------------------------------------- middle-drag: pan; left-drag: turn
    c0 = page.evaluate(CAM)
    page.mouse.move(cx, cy)
    page.mouse.down(button="middle")
    page.mouse.move(cx + 70, cy + 30, steps=8)
    page.mouse.up(button="middle")
    page.wait_for_timeout(200)
    c1 = page.evaluate(CAM)
    moved = not _near(c1["pan"], c0["pan"], 1e-4) or not _near(c1["ctr"], c0["ctr"], 1e-4)
    ok("middle-drag", moved and _near(c1["q"], c0["q"]), f"centre {[round(x, 4) for x in c0['ctr']]} -> {[round(x, 4) for x in c1['ctr']]}, pan {c0['pan']} -> {c1['pan']}")
    c0 = page.evaluate(CAM)
    page.mouse.move(cx, cy)
    page.mouse.down()
    page.mouse.move(cx + 60, cy + 10, steps=6)
    page.mouse.up()
    page.wait_for_timeout(200)
    c1 = page.evaluate(CAM)
    ok("left-drag", not _near(c1["q"], c0["q"], 1e-4), "")
    # ---------------------------------------------------------------- Space / Shift+Space (along the sequence: Whole model mode)
    set_mode(page, "whole")
    page.evaluate(f"() => {ST}._choose(40)")                         # a residue chosen (as a list click does)
    page.wait_for_timeout(600)
    d0 = page.evaluate(CAM)["dist"]
    sel0 = page.evaluate(f"() => {ST}._sel")
    page.mouse.move(cx, cy)
    page.keyboard.press("Space")
    page.wait_for_timeout(900)
    sel1, c1 = page.evaluate(f"() => {ST}._sel"), page.evaluate(CAM)
    cen = page.evaluate(f"""() => {{ const ov = {ST}._overlay, p = ov.residueScreen({ST}._traceOf({ST}._sel)), r = document.querySelector('#mrv3 canvas').getBoundingClientRect();
        return p ? [p.x - r.width / 2, p.y - r.height / 2] : null; }}""")
    page.keyboard.press("Shift+Space")
    page.wait_for_timeout(900)
    sel2 = page.evaluate(f"() => {ST}._sel")
    ok("space", sel1 == sel0 + 1 and sel2 == sel0 and cen is not None and abs(cen[0]) < 25 and abs(cen[1]) < 25 and abs(c1["dist"] - d0) < 1e-6,
       f"sel {sel0} -> {sel1} -> {sel2}, residue at {cen} px from the centre, dist {d0:.3f} -> {c1['dist']:.3f}")
    # ---------------------------------------------------------------- Shift+A / Show all: the whole structure again
    page.keyboard.press("Shift+A")
    page.wait_for_timeout(900)
    sela, ca = page.evaluate(f"() => {ST}._sel"), page.evaluate(CAM)
    ok("show all", sela == -1 and ca["dist"] > d0 * 1.2 and page.is_visible("#mshowall"), f"sel {sel2} -> {sela}, dist {d0:.3f} -> {ca['dist']:.3f}")
    set_mode(page, "fix")
    page.evaluate(f"() => {ST}._choose(40)")
    page.wait_for_timeout(600)
    # ---------------------------------------------------------------- middle-click: centre on a residue
    # (whole pixels: Firefox delivers the click at integer coordinates - a residue's fractional point picked, the pixel the
    # event named was a gap between its sticks and the middle-click centred nothing)
    tgt = page.evaluate(f"""() => {{ const ov = {ST}._overlay, r = document.querySelector('#mrv3 canvas').getBoundingClientRect();
        for (const d of [3, -3, 4, -4, 2, -2, 5, -5, 6, -6]) {{       // a residue off the centre that a click there picks
          const ti = {ST}._traceOf({ST}._sel + d), p = ti >= 0 ? ov.residueScreen(ti) : null;
          if (!p || Math.hypot(p.x - r.width / 2, p.y - r.height / 2) <= 40) continue;
          for (const [dx, dy] of [[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [2, 2], [-2, -2], [2, -2], [-2, 2], [3, 0], [-3, 0], [0, 3], [0, -3]]) {{
            const x = Math.round(p.x + r.left) + dx, y = Math.round(p.y + r.top) + dy;
            if (ov.pickAt(x, y) === ti) return [x, y, ti]; }} }}
        return null; }}""")
    ok("middle-click target", tgt is not None, "a residue off the centre under the pointer")
    if tgt:
        hit = page.evaluate(f"([x, y]) => {ST}._overlay.pickAt(x, y)", tgt[:2])
        page.mouse.move(tgt[0], tgt[1])
        page.mouse.click(tgt[0], tgt[1], button="middle")
        page.wait_for_timeout(900)
        cen = page.evaluate(f"""(ti) => {{ const p = {ST}._overlay.residueScreen(ti), r = document.querySelector('#mrv3 canvas').getBoundingClientRect(); return p ? [p.x - r.width / 2, p.y - r.height / 2] : null; }}""", hit)
        ok("middle-click", hit >= 0 and cen and abs(cen[0]) < 25 and abs(cen[1]) < 25, f"residue {hit} at {cen} px from the centre")
    # ---------------------------------------------------------------- R at the pointer, Ctrl-drag pull
    # the residue's own pixel near its centre (its CA can sit between drawn atoms: a few pixels off are the residue too)
    tgt = page.evaluate(f"""() => {{ const ov = {ST}._overlay, ti = {ST}._traceOf({ST}._sel), p = ov.residueScreen(ti), r = document.querySelector('#mrv3 canvas').getBoundingClientRect();
        if (!p) return null;
        for (const [dx, dy] of [[0, 0], [3, 0], [-3, 0], [0, 3], [0, -3], [5, 5], [-5, -5], [5, -5], [-5, 5], [8, 0], [-8, 0], [0, 8], [0, -8]])
          if (ov.pickAt(p.x + r.left + dx, p.y + r.top + dy) === ti) return [p.x + r.left + dx, p.y + r.top + dy];
        return [p.x + r.left, p.y + r.top]; }}""")
    under = -1
    for _ in range(15):                               # (the id target is read after a frame is drawn: a moment after a move)
        under = page.evaluate(f"([x, y]) => {ST}._overlay.pickAt(x, y)", tgt)
        if under >= 0:
            break
        page.mouse.move(tgt[0] + 1, tgt[1])
        page.wait_for_timeout(400)
    page.mouse.move(tgt[0], tgt[1])
    page.keyboard.press("r")
    page.wait_for_function(f"() => {ST}._edit.live", timeout=60000)
    zone = page.evaluate(f"() => {ST}._edit.live.residues")
    ok("R", under >= 0 and under in zone, f"residue under the pointer {under}, zone of {len(zone)}")
    page.wait_for_function(f"() => {ST}._edit.live?.phase === 'settled' && {ST}._edit.live.numbers", timeout=60000)
    page.wait_for_function("() => /before you accept/.test(document.querySelector('#exeff').textContent)", timeout=60000)
    card = page.evaluate("""() => { const card = document.querySelector('#excard'), box = card.getBoundingClientRect(), acc = document.querySelector('#mzacc');
        return {effect: /Q .*→/.test(document.querySelector('#exeff').textContent), accept: !!acc && !acc.disabled && card.contains(acc),
                reject: card.contains(document.querySelector('#mzrej')), visible: box.top >= 0 && box.bottom <= innerHeight && box.width > 0}; }""")
    ok("settled edit card", all(card.values()), str(card))
    atom = page.evaluate(f"() => {{ const L = {ST}._edit.live; const ov = {ST}._overlay; for (const a of L.atoms) {{ const p = ov.screenOf(a); if (isFinite(p.x)) return [a, p.x, p.y]; }} return null; }}")
    if atom:
        r0 = page.locator("#mrv3 canvas").first.bounding_box()
        x, y = r0["x"] + atom[1], r0["y"] + atom[2]
        page.mouse.move(x, y)
        page.keyboard.down("Control")
        page.mouse.down()
        page.mouse.move(x + 40, y + 10, steps=10)
        page.wait_for_timeout(700)
        pulled = page.evaluate(f"() => !!({ST}._edit.live && {ST}._edit.live.pulled)")
        page.mouse.up()
        page.keyboard.up("Control")
        ok("ctrl-drag", pulled, f"atom {atom[0]}")
        # tug mode: a plain drag pulls only when it starts on an atom (hand cursor); next to the model it turns the view
        page.wait_for_timeout(600)
        page.mouse.move(r0["x"] + 5, r0["y"] + 5)
        page.keyboard.press("u")
        near = page.evaluate(f"""() => {{ const ov = {ST}._overlay, L = {ST}._edit.live, r = document.querySelector('#mrv3 canvas').getBoundingClientRect();
            let on = null, off = null;
            for (const a of L.atoms) {{ const p = ov.screenOf(a); if (!isFinite(p.x)) continue; const X = p.x + r.left, Y = p.y + r.top;
              if (!on && ov.atomNear(X, Y, 10)) on = [X, Y];
              for (const [dx, dy] of [[18, 0], [-18, 0], [0, 18], [0, -18], [14, 14], [-14, -14]])
                if (!off && !ov.atomNear(X + dx, Y + dy, 10) && ov.atomAt(X + dx, Y + dy, 30)) off = [X + dx, Y + dy];
              if (on && off) break; }}
            return {{on, off}}; }}""")
        if near["off"]:
            x, y = near["off"]
            page.mouse.move(x, y)
            page.wait_for_timeout(150)
            hand = page.evaluate("() => document.querySelector('.mr-view').classList.contains('mz-over')")
            page.evaluate(f"() => {{ {ST}._edit.live.pulled = false; }}")
            c0 = page.evaluate(CAM)
            page.mouse.down()
            page.mouse.move(x + 50, y + 10, steps=8)
            page.mouse.up()
            page.wait_for_timeout(300)
            c1 = page.evaluate(CAM)
            pulled = page.evaluate(f"() => !!({ST}._edit.live && {ST}._edit.live.pulled)")
            ok("tug: off an atom turns", not hand and not pulled and not _near(c1["q"], c0["q"], 1e-4), f"at {near['off']}")
        if near["on"]:
            on = page.evaluate(f"""() => {{ const ov = {ST}._overlay, L = {ST}._edit.live, r = document.querySelector('#mrv3 canvas').getBoundingClientRect();
                for (const a of L.atoms) {{ const p = ov.screenOf(a); if (isFinite(p.x) && ov.atomNear(p.x + r.left, p.y + r.top, 10)) return [p.x + r.left, p.y + r.top]; }} return null; }}""")
            x, y = on
            page.mouse.move(x, y)
            page.wait_for_timeout(150)
            hand = page.evaluate("() => document.querySelector('.mr-view').classList.contains('mz-over')")
            c0 = page.evaluate(CAM)
            page.mouse.down()
            page.mouse.move(x + 40, y + 10, steps=10)
            page.wait_for_timeout(700)
            pulled = page.evaluate(f"() => !!({ST}._edit.live && {ST}._edit.live.pulled)")
            page.mouse.up()
            c1 = page.evaluate(CAM)
            ok("tug: on an atom pulls", hand and pulled and _near(c1["q"], c0["q"], 1e-6), f"at {on}")
        page.keyboard.press("u")
    page.wait_for_timeout(400)
    page.keyboard.press("Escape")
    page.wait_for_function(f"() => !{ST}._edit.live", timeout=30000)
    # ---------------------------------------------------------------- build: mutate, accept, undo, redo
    n0 = page.evaluate(f"() => {ST}._overlay.trace.n_atoms")
    # (the drawing follows each edit: coordinates, shapes - the occlusion's key - and anything drawn - the ray tracer's
    # input, its triangles counted - move with the atoms added, kept, taken back and put back)
    REVS = f"() => {{ const ov = {ST}._overlay; const s = ov.traceInputStats ? ov.traceInputStats() : null; return Object.assign({{tris: s ? [s.capsules, s.triangles] : null}}, ov.revs || {{}}); }}"
    revs = [page.evaluate(REVS)]
    r_leu = page.evaluate(f"""() => {{ const t = {ST}._overlay.trace.residues.key; for (let i = 0; i < t.length; i++) {{ const ti = {ST}._traceOf(i); if (ti >= 0 && /:LEU$/.test(t[ti])) return i; }} return -1; }}""")
    if r_leu < 0:
        raise ValueError('the building check needs a LEU residue')
    set_mode(page, "build")
    page.evaluate(f"(i) => {ST}._choose(i)", r_leu)
    page.wait_for_timeout(500)
    page.select_option("#mzb-to", "TRP")
    page.click("#mzb-mut")
    page.wait_for_function(f"() => {ST}._edit.live", timeout=60000)
    n1 = page.evaluate(f"() => {ST}._overlay.trace.n_atoms")
    revs.append(page.evaluate(REVS))
    identity = page.evaluate("() => document.querySelector('#mrcur').textContent")
    ok("current residue identity", "TRP" in identity and "LEU" not in identity, identity)
    page.wait_for_timeout(2500)
    page.mouse.move(cx, cy)
    page.keyboard.press("Enter")
    page.wait_for_function(f"() => !{ST}._edit.live && {ST}._edit.info.edits >= 1", timeout=60000)
    page.wait_for_timeout(1200)
    n2 = page.evaluate(f"() => {ST}._overlay.trace.n_atoms")
    revs.append(page.evaluate(REVS))
    t_hb = time.time()
    try:                                              # (the health bar moves once the edit's re-check is in: a background thread)
        page.wait_for_function("() => /[▲▼]/.test(document.querySelector('#exhealth').innerText)", timeout=30000)
    except Exception:                                 # noqa: BLE001 - reported below
        pass
    t_hb = time.time() - t_hb
    hb = page.evaluate(r"() => [...document.querySelectorAll('#exhealth .ex-hc')].map(c => c.innerText.replace(/\s+/g, ' ').trim())")
    hb.append(f"({t_hb:.1f} s after the accept)")
    page.keyboard.press("Control+z")
    try:                                              # (a topology rebuilt: seconds on a large model)
        page.wait_for_function(f"(n) => {ST}._overlay.trace.n_atoms === n && !{ST}._edit.busy", arg=n0, timeout=60000)
    except Exception:                                 # noqa: BLE001 - reported below
        pass
    n3 = page.evaluate(f"() => {ST}._overlay.trace.n_atoms")
    revs.append(page.evaluate(REVS))
    page.keyboard.press("Control+y")
    try:
        page.wait_for_function(f"(n) => {ST}._overlay.trace.n_atoms === n && !{ST}._edit.busy", arg=n0 + 6, timeout=60000)
    except Exception:                                 # noqa: BLE001 - reported below
        pass
    n4 = page.evaluate(f"() => {ST}._overlay.trace.n_atoms")
    revs.append(page.evaluate(REVS))
    up = all(b[k] > a_[k] for a_, b in zip(revs, revs[1:]) for k in ("xyz", "shape", "geo"))
    ok("drawing follows the edits", up and revs[1]["tris"] != revs[0]["tris"] and revs[4]["tris"] != revs[3]["tris"],
       " -> ".join(f"xyz {r.get('xyz')} shape {r.get('shape')} geo {r.get('geo')} tris {r['tris']}" for r in revs))
    ok("build", n1 == n0 + 6 and n2 == n0 + 6 and n3 == n0 and n4 == n0 + 6, f"atoms {n0} -> {n1} (live) -> {n2} (kept) -> {n3} (undo) -> {n4} (redo)")
    ok("health", len(hb) >= 5 and any(("▲" in c or "▼" in c) for c in hb), " | ".join(hb))
    set_mode(page, "fix")
    # ---------------------------------------------------------------- versions (History)
    page.click('[data-exrt="history"]')
    page.wait_for_timeout(300)
    page.click("#mzvsave")
    page.wait_for_timeout(2500)
    nv = page.evaluate("() => document.querySelectorAll('#mzvers [data-v]').length")
    ok("versions", nv >= 1, f"{nv} versions")
    if a.shots:
        os.makedirs(a.shots, exist_ok=True)
        page.screenshot(path=os.path.join(a.shots, f"edit_{kind}_{a.size}.png"))
    page.keyboard.press("Control+z")                   # the check's edit taken back
    page.wait_for_timeout(2500)
    page.click('[data-exrt="residue"]')
    overlays(page, ok, a, kind)
    selection_checks(page, kind, a, ok)
    rebuild_checks(page, kind, a, ok, cx, cy)
    level_left = map_checks(page, kind, a, ok, cx, cy) or level_left     # (its level moved: the one to come back)
    # ---------------------------------------------------------------- the level kept for the job
    open_page("fix")
    ok("level kept", page.evaluate(SLIDER) == level_left, f"{page.evaluate(SLIDER)} vs {level_left}")
    ok("no js errors", not errs, "; ".join(e[:200] for e in errs[:3]))
    ctx.close()
    browser.close()
    return res


SELQ = """() => { const s = document.querySelector('#stage'); return {n: s._overlay.selected.length, seq: document.querySelectorAll('#exseq .tg').length,
  info: (document.querySelector('#exselinfo') || {}).textContent || '', scope: document.querySelector('#exscope').value}; }"""


def selection_checks(page, kind, a, ok):
    """Exemplar's selection: Shift-click / Alt-click a range in the view, Esc clears it, Shift+E / O / C the residue's
    helix / strand / loop, domain, chain (the tint in the view = the outline in the sequence = what the tools take),
    Shift+T the loop refinement of the residue +- 4 (previewed, then exactly those residues refined); the slab's options;
    the side panels' grips (widths kept, the canvas not stretched); the Numbers tab; the Ramachandran's current residue;
    a Whole model run on a selection that follows its target; NCS known without waiting for the editor."""
    for _ in range(2):                                # (a chip's popover left open by the checks before: Esc closes it first)
        page.evaluate("() => { for (const s of ['#excpop', '#expop', '#extpop', '#exspop']) { const p = document.querySelector(s); if (p) p.hidden = true; } }")
    K = page.evaluate(f"() => {ST}._overlay.trace.residues.key")
    ch0 = K[0].split(":")[0]
    a0 = next(i for i, k in enumerate(K) if k.split(":")[0] == ch0 and i > 30 and not k.endswith(("GLY", "PRO", "ALA")))
    page.evaluate(f"ti => {ST}._choose(ti)", a0)
    page.evaluate(f"ti => {ST}._overlay.focus(ti, {{animate: false}})", a0)    # (in view: the checks before left it elsewhere)
    page.wait_for_timeout(1500)
    for mod in ("Shift", "Alt"):
        tgt = None
        for d in (5, 6, 4, 7, 3, -5, -4, -3, 8, -6):     # (whole pixels, not under a popover: as a real click lands)
            p_ = page.evaluate(f"""ti => {{ const ov = {ST}._overlay, r = document.querySelector('#mrv3 canvas').getBoundingClientRect(), p = ov.residueScreen(ti);
                if (!p) return null;
                for (let rad = 0; rad <= 14; rad += 2) for (let dx = -rad; dx <= rad; dx += 2) for (let dy = -rad; dy <= rad; dy += 2) {{
                  if (Math.max(Math.abs(dx), Math.abs(dy)) !== rad) continue;   // (rings outwards: the CA's point may lie off
                  const x = Math.round(p.x + r.left) + dx, y = Math.round(p.y + r.top) + dy, e = document.elementFromPoint(x, y);   // the drawn trace / ribbon)
                  if (e && e.tagName === 'CANVAS' && ov.pickAt(x, y) === ti) return [x, y]; }}
                return null; }}""", a0 + d)
            if p_:
                tgt = (d, p_)
                break
        if not tgt:
            ok(f"{mod.lower()}-click range", False, "no residue to click near the chosen one")
            continue
        page.keyboard.down(mod)
        page.mouse.click(tgt[1][0], tgt[1][1])
        page.keyboard.up(mod)
        page.wait_for_timeout(800)
        r = page.evaluate(SELQ)
        ok(f"{mod.lower()}-click range", r["n"] == abs(tgt[0]) + 1 and r["seq"] == r["n"] and r["scope"] == "range", f"{tgt[0]:+d} residues: {r}")
        page.keyboard.press("Escape")
        page.wait_for_timeout(500)
        r = page.evaluate(SELQ)
        ok(f"esc clears ({mod.lower()})", r["n"] == 0 and r["scope"] == "residue", str(r))
    ok("still on the residue", page.evaluate(f"() => {ST}._sel") >= 0, "")
    for key, want in (("Shift+E", "element"), ("Shift+O", "domain"), ("Shift+C", "chain")):
        page.keyboard.press(key)
        try:
            page.wait_for_function(f"w => {{ const s = document.querySelector('#stage'); return s._overlay.selected.length > 0 && document.querySelector('#exscope').value === w; }}", arg=want, timeout=30000)
        except Exception:                             # noqa: BLE001 - reported below
            pass
        r = page.evaluate(SELQ)
        # (a chain's ions and ligands are in the selection, not in the sequence bar)
        ok(f"selection {want} ({key})", r["n"] > 0 and (r["n"] == r["seq"] or (want == "chain" and 0 < r["seq"] <= r["n"])) and r["scope"] == want and r["info"], str(r))
        if a.shots and want != "chain":
            page.screenshot(path=os.path.join(a.shots, f"select_{want}_{kind}.png"))
    nch = sum(1 for k in K if k.split(":")[0] == ch0)
    ok("chain = its residues", page.evaluate(SELQ)["n"] == nch, f"{page.evaluate(SELQ)['n']} of {nch}")
    page.keyboard.press("Escape")
    page.wait_for_timeout(400)
    # the loop key: previewed, then exactly those residues refined
    page.keyboard.press("Shift+T")
    page.wait_for_timeout(250)
    pre = page.evaluate(SELQ)
    try:
        page.wait_for_function(f"() => {ST}._edit.live", timeout=60000)
        lr = page.evaluate(f"() => {ST}._edit.live.residues.length")
    except Exception:                                 # noqa: BLE001 - reported
        lr = -1
    ok("loop key (shift+t)", pre["n"] == 9 and pre["seq"] == 9 and lr == 9, f"preview {pre}, refined {lr} residues")
    page.wait_for_timeout(1500)
    page.keyboard.press("Escape")
    try:
        page.wait_for_function(f"() => !{ST}._edit.live && !{ST}._edit.busy", timeout=60000)
    except Exception:                                 # noqa: BLE001
        pass
    page.wait_for_timeout(600)
    # the slab: its options under its button
    page.click("#mslab")
    page.wait_for_timeout(500)
    st1 = page.evaluate(f"() => ({{clip: {ST}._overlay.state.clip, pop: !document.querySelector('#exspop').hidden}})")
    page.evaluate("() => { const t = document.querySelector('#exslt'); t.value = '4'; t.dispatchEvent(new Event('input', {bubbles: true})); }")
    page.wait_for_timeout(300)
    th = page.evaluate(f"() => {ST}._overlay.state.clip_thick_a")
    page.evaluate("() => { const f = document.querySelector('#exslf'); if (f.checked) f.click(); }")
    d0 = page.evaluate(f"() => {ST}._overlay.slabDepth")
    page.evaluate(f"ti => {ST}._choose(ti)", min(len(K) - 1, a0 + 25))
    page.wait_for_timeout(2500)
    d1 = page.evaluate(f"() => {ST}._overlay.slabDepth")
    if a.shots:
        page.screenshot(path=os.path.join(a.shots, f"slab_{kind}.png"))
    ok("slab options", st1["clip"] == "slab" and st1["pop"] and abs(th - 4) < 1e-6 and abs(d1 - d0) > 0.5, f"{st1}, thickness {th}, fixed slab {d0:.2f} -> {d1:.2f} A from the centre")
    page.evaluate("() => { const f = document.querySelector('#exslf'); if (f && !f.checked) f.click(); }")
    page.click("#mslab")
    page.wait_for_timeout(300)
    ok("slab off", page.evaluate(f"() => {ST}._overlay.state.clip") == "off", "")
    page.evaluate(f"ti => {ST}._choose(ti)", a0)
    page.wait_for_timeout(1200)
    # the side panels' grips
    g = page.evaluate("() => { const r = document.querySelector('#exgl').getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2, document.querySelector('#exleft').offsetWidth]; }")
    page.mouse.move(g[0], g[1]); page.mouse.down(); page.mouse.move(g[0] + 40, g[1], steps=4); page.mouse.move(g[0] + 80, g[1], steps=4); page.mouse.up()
    g2 = page.evaluate("() => { const r = document.querySelector('#exgr').getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2, document.querySelector('#exright').offsetWidth]; }")
    page.mouse.move(g2[0], g2[1]); page.mouse.down(); page.mouse.move(g2[0] + 60, g2[1], steps=6); page.mouse.up()
    page.wait_for_timeout(1200)
    w = page.evaluate("() => { const c = document.querySelector('#mrv3 canvas'); return {l: document.querySelector('#exleft').offsetWidth, r: document.querySelector('#exright').offsetWidth, cw: c.width, ch: c.height, bw: c.clientWidth, bh: c.clientHeight, ls: [localStorage.getItem('celeris-ex-wl'), localStorage.getItem('celeris-ex-wr')]}; }")
    asp, basp = w["cw"] / max(1, w["ch"]), w["bw"] / max(1, w["bh"])
    ok("panel grips", abs(w["l"] - g[2] - 80) <= 4 and abs(g2[2] - w["r"] - 60) <= 4 and w["ls"][0] and w["ls"][1] and abs(asp - basp) < 0.02,
       f"left {g[2]} -> {w['l']}, right {g2[2]} -> {w['r']}, canvas {asp:.3f} vs its box {basp:.3f}")
    # the widths kept: Exemplar opened again with them (restoring them once threw before fitSoon existed: no page at all)
    page.reload(wait_until="domcontentloaded")
    try:
        page.wait_for_function(f"() => {ST} && {ST}._ex && {ST}._overlay && {ST}._edit && {ST}._edit.info", timeout=180000)
        w2 = page.evaluate("() => [document.querySelector('#exleft').offsetWidth, document.querySelector('#exright').offsetWidth]")
    except Exception as e:                            # noqa: BLE001 - reported
        w2 = str(e)[:120]
    ok("widths kept after a reload", w2 == [w["l"], w["r"]], f"{w2} vs {[w['l'], w['r']]}")
    page.wait_for_timeout(1500)
    page.dblclick("#exgl"); page.dblclick("#exgr")
    page.wait_for_timeout(600)
    # a queue item chosen with a structure scope: the tools take exactly the tinted residues (its problem cleared the
    # editor's range before)
    page.evaluate(f"ti => {ST}._choose(ti)", a0)
    page.wait_for_timeout(800)
    page.keyboard.press("Shift+E")
    page.wait_for_timeout(800)
    page.keyboard.press("Space")
    page.wait_for_timeout(2500)
    tint = page.evaluate(SELQ)
    page.keyboard.press("r")
    try:
        page.wait_for_function(f"() => {ST}._edit.live", timeout=60000)
        lr = page.evaluate(f"() => {ST}._edit.live.residues.length")
    except Exception:                                 # noqa: BLE001
        lr = -1
    ok("queue item + element: r refines the tint", tint["n"] > 0 and lr == tint["n"], f"tinted {tint}, refined {lr}")
    page.keyboard.press("Escape")
    try:
        page.wait_for_function(f"() => !{ST}._edit.live && !{ST}._edit.busy", timeout=60000)
    except Exception:                                 # noqa: BLE001
        pass
    page.keyboard.press("Escape")
    page.wait_for_timeout(600)
    # the Numbers tab, the Ramachandran's current residue, the rotamers
    page.click('[data-exrt="numbers"]')
    page.wait_for_timeout(800)
    nr = page.evaluate("() => { const n = document.querySelector('#exnums #mrnum'); return n ? n.querySelectorAll('tr').length : -1; }")
    ok("numbers tab", nr > 0, f"{nr} rows")
    page.click('[data-exrt="residue"]')
    page.wait_for_timeout(1500)
    rm = page.evaluate("() => { const h = document.querySelector('#exresr #mrrama'); return h && h.data ? h.data.filter(d => d.marker && d.marker.symbol === 'square').map(d => d.marker.color) : null; }")
    ok("ramachandran: the residue marked", rm and len(rm) == 1 and rm[0] in ("#2fbf71", "#f2b33d", "#e5484d"), str(rm))
    try:
        page.wait_for_function("() => { const e = document.querySelector('#exrot'); return e && !/reading|starting/.test(e.textContent); }", timeout=60000)
        rt = page.evaluate("() => document.querySelector('#exrot').textContent.trim().slice(0, 60)")
    except Exception:                                 # noqa: BLE001
        rt = "(still reading)"
    ok("rotamers shown", "reading" not in rt and "starting" not in rt, rt)
    # Whole model on a selection: the view on the target, its residues tinted, the progress and each step's effect
    page.evaluate(f"ti => {ST}._choose(ti)", a0)
    page.wait_for_timeout(800)
    sp = f'#exseq [data-exsr="{a0 + 5}"]'                  # (the range by a Shift-click in the sequence: always on screen)
    if page.locator(sp).count():
        page.locator(sp).first.click(modifiers=["Shift"])
        page.wait_for_timeout(600)
    nsel = page.evaluate(SELQ)["n"]
    ok("shift-click in the sequence", nsel == 6, f"{nsel} residues")
    set_mode(page, "whole")
    page.click('[data-exws="selection"]')
    page.evaluate("() => { for (const [k, v] of Object.entries({rigid: false, morph: false, refine: true, side: false})) { const c = document.querySelector(`[data-exwst=${k}]`); if (c && c.checked !== v) c.click(); } }")
    c0 = page.evaluate(CAM)
    page.click("#exwrun")
    try:
        page.wait_for_function("() => /Target 1 of 1/.test((document.querySelector('#exrun') || {}).textContent || '')", timeout=60000)
        during = page.evaluate(f"() => ({{n: {ST}._overlay.selected.length, follow: !!document.querySelector('#exrfollow'), txt: document.querySelector('#exrun').textContent.slice(0, 160)}})")
    except Exception:                                 # noqa: BLE001
        during = None
    c1 = page.evaluate(CAM)
    if a.shots:
        page.screenshot(path=os.path.join(a.shots, f"whole_follow_{kind}.png"))
    try:
        page.wait_for_function("() => /Whole model: done/.test((document.querySelector('#exrun') || {}).textContent || '')", timeout=300000)
        log = page.evaluate("() => (document.querySelector('.ex-rlog') || {}).textContent || ''")
    except Exception:                                 # noqa: BLE001
        log = ""
    ok("whole model follows its target", during and during["n"] == nsel and during["follow"] and c1 != c0 and ("CC_mask" in log),
       f"selection {nsel}, during {during}, camera moved {c0 != c1}, log {log[:120]!r}")
    page.evaluate("() => { const b = document.querySelector('[data-exend=discard]'); if (b) b.click(); }")
    page.wait_for_timeout(2500)
    set_mode(page, "fix")
    # NCS: known from the model file, not waiting for the editor (the page's own timestamps)
    t = page.evaluate(f"() => ({{view: document.querySelector('#exroot')._viewAt, ncs: {ST}._edit.ncsAt}})")
    ok("ncs known early", t["ncs"] and t["view"] and t["ncs"] - t["view"] < 15000, f"{(t['ncs'] - t['view']) / 1000:.1f} s after the view" if t["ncs"] and t["view"] else str(t))
    page.evaluate(f"ti => {ST}._choose(ti)", a0)             # (the view at rest on a residue for the checks after these)
    page.wait_for_timeout(3000)


def set_mode(page, mode):
    page.evaluate("m => document.querySelector('#stage')._ex.setMode(m)", mode)
    page.wait_for_timeout(400)


def chip(page, k):
    """A contextual chip's popover open (its overlay switched on first when it was off)."""
    for _ in range(3):
        if page.evaluate("k => { const p = document.querySelector('#excpop'); return !p.hidden && p.dataset.for === k; }", k):
            return
        page.click(f'[data-exch="{k}"]')
        page.wait_for_timeout(300)


def queue_checks(page, kind, a, ok):
    """Fix mode's queue: a row clicked chooses and centres the residue, names the fix to try first and the edit card marks
    it; s runs it, the card shows its effect before Accept, Enter keeps it and the residue leaves To fix; Space goes to the
    next residue of the queue; Ctrl+Z takes the edit back."""
    rows = page.evaluate("() => [...document.querySelectorAll('#exq .ex-qi')].map(b => [+b.dataset.r, b.textContent])")
    if not rows:
        ok("queue -> fix", False, "nothing to fix in the queue")
        return
    one = set(page.evaluate(f"""() => (({ST}._ex.queue() || {{}}).to_fix || [])
        .filter(e => (e.items || []).filter(x => x.status !== 'fixed').length === 1).map(e => e.r)"""))
    pick = (next((r for r in rows if "missing" in r[1]), None)        # missing atoms: Fill, the fix to try first, removes it;
            or next((r for r in rows if r[0] in one), rows[0]))          # else a residue with one problem (its fix can clear it)
    key = page.evaluate(f"(ti) => {ST}._overlay.trace.residues.key[ti]", pick[0])
    dust = page.evaluate("() => { const d = document.querySelector('#v3d'); return d ? d.checked : null; }")   # (a chosen residue shows the dust)
    page.click(f"#exq .ex-qi[data-r='{pick[0]}']")
    page.wait_for_function("() => document.querySelector('#exq .ex-qi.on .s')", timeout=60000)
    page.wait_for_timeout(1500)                       # (the flight to it)
    ti = page.evaluate(f"() => {ST}._traceOf({ST}._sel)")
    cen = page.evaluate(f"""() => {{ const p = {ST}._overlay.residueScreen({ST}._traceOf({ST}._sel)), r = document.querySelector('#mrv3 canvas').getBoundingClientRect();
        return p ? [p.x - r.width / 2, p.y - r.height / 2] : null; }}""")
    sug = page.evaluate("() => document.querySelector('#exq .ex-qi.on .s').textContent")
    marked = page.evaluate("() => { const b = document.querySelector('#extools .sug, #exsug:not([hidden])'); return b ? b.textContent : ''; }")
    loc = page.evaluate("() => document.querySelector('#exlocr').textContent")
    ok("queue -> fix", ti == pick[0] and cen is not None and abs(cen[0]) < 25 and abs(cen[1]) < 25 and loc.replace(" ", ":") in key.replace(" ", ":") + ":",
       f"{key}: chosen {ti} (clicked {pick[0]}), {cen} px from the centre, chip '{loc}'")
    ok("suggested tool", "suggested" in sug and bool(marked) and ("fill" in sug.lower() if "missing" in pick[1] else True), f"'{sug}' · card '{marked}'")
    e0 = page.evaluate(f"() => {ST}._edit.info.edits")
    box = page.locator("#mrv3 canvas").first.bounding_box()
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.keyboard.press("s")
    page.wait_for_function(f"() => {ST}._edit.live || {ST}._edit.pending", timeout=120000)
    what = page.evaluate(f"() => ({ST}._edit.live || {ST}._edit.pending).label")
    page.wait_for_function("() => /before you accept/.test(document.querySelector('#exeff').textContent)", timeout=120000)
    eff = page.evaluate("() => document.querySelector('#exeff .v').textContent")
    ok("effect before accept", "→" in eff and "zone of" in eff, f"{what}: {eff[:120]}")
    page.keyboard.press("Enter")
    page.wait_for_function(f"(e) => !{ST}._edit.live && !{ST}._edit.pending && {ST}._edit.info.edits > e", arg=e0, timeout=60000)
    page.wait_for_timeout(2500)
    where = page.evaluate(f"""(r) => {{ const q = {ST}._ex.queue(); const f = t => (q[t] || []).some(e => e.r === r); return {{to_fix: f('to_fix'), fixed: f('fixed'), worse: f('made_worse')}}; }}""", pick[0])
    ok("fix -> fixed", not where["to_fix"], f"{what}: {key} {where}")
    page.keyboard.press("Space")
    page.wait_for_timeout(1500)
    nxt = page.evaluate(f"() => [{ST}._traceOf({ST}._sel), document.querySelector('#exlocn').textContent]")
    ok("space: next in the queue", nxt[0] >= 0 and nxt[0] != pick[0] and " of " in nxt[1], f"{key} -> residue {nxt[0]} {nxt[1]}")
    page.keyboard.press("Control+z")                  # the check's edit taken back
    page.wait_for_function(f"(e) => {ST}._edit.info.edits === e", arg=e0, timeout=60000)
    page.keyboard.press("Shift+A")                    # the whole view again, nothing chosen, the dust as it was (the level checks' start)
    page.evaluate("(v) => { const d = document.querySelector('#v3d'); if (d && v !== null && d.checked !== v) { d.checked = v; d.dispatchEvent(new Event('change', {bubbles: true})); } }", dust)
    page.wait_for_timeout(1500)


def overlays(page, ok, a, kind):
    """Crosshair + status, environment (e), restraints picked on two atoms, NCS ghosts, o, Apply to NCS copies."""
    OV = f"{ST}._overlay.overlays"
    # a protein residue with a residue of the same type in another chain (a copy), centred
    r = page.evaluate(f"""() => {{ const t = {ST}._overlay.trace.residues; for (let i = 0; i < t.key.length; i++) if (/:(LEU|VAL|ILE|PHE|TYR|ARG|LYS|GLU|ASP|ASN|GLN|SER|THR)$/.test(t.key[i])) return i; return -1; }}""")
    page.evaluate(f"(ti) => {ST}._overlay.focus(ti, {{animate: false}})", r)
    page.wait_for_timeout(1500)
    st = page.evaluate(f"() => {OV}.status || ''")
    ok("crosshair", page.evaluate(f"() => !!{OV}.cross") and " · B " in st and " occ " in st, st[:90])
    if not page.evaluate("() => document.querySelector('#mzenv').checked"):
        page.mouse.move(*page.evaluate("() => { const r = document.querySelector('#mrv3 canvas').getBoundingClientRect(); return [r.left + 30, r.top + 40]; }"))
        page.keyboard.press("e")
    page.wait_for_timeout(1200)
    nd = page.evaluate(f"() => ({OV}.dashes || []).length")
    head = page.evaluate("() => document.querySelector('#mzenvh').textContent")
    ok("environment (e)", "H-bonds" in head and page.evaluate("() => document.querySelector('#mzenv').checked"), f"{nd} dashes · {head}")
    page.keyboard.press("e")                          # off again (kept per browser)
    # NCS: copies listed, ghosts drawn, o to the next copy
    page.wait_for_timeout(600)
    nc = page.evaluate("() => document.querySelectorAll('#mzncs [data-ncs]').length")
    if nc >= 2:                                       # (the copies may be on their way from a busy editor after the build)
        try:
            page.wait_for_function(f"() => ({OV}.ghosts || []).filter(g => g.pairs.length).length >= 1", timeout=15000)
        except Exception:                             # noqa: BLE001 - reported below
            pass
    ng = page.evaluate(f"() => ({OV}.ghosts || []).filter(g => g.pairs.length).length")
    ok("ncs ghosts", nc < 2 or ng >= 1, f"{nc} copies listed, {ng} ghosts drawn")
    if nc >= 2:
        page.evaluate(f"(ti) => {{ for (let i = 0; i < 20000; i++) if ({ST}._traceOf(i) === ti) return {ST}._choose(i); }}", r)
        page.wait_for_timeout(500)
        ch0 = page.evaluate(f"(ti) => {ST}._overlay.trace.residues.chain[ti]", r)
        page.keyboard.press("o")
        page.wait_for_timeout(1500)
        sel = page.evaluate(f"() => {ST}._traceOf({ST}._sel)")
        ok("o (next copy)", sel >= 0 and page.evaluate(f"(ti) => {ST}._overlay.trace.residues.chain[ti]", sel) != ch0, f"from chain {ch0} to residue {sel}")
    # a distance restraint on two atoms picked in the view, then deleted
    chip(page, "restr")
    page.click("#mzr-add")
    page.wait_for_timeout(500)
    sel = page.evaluate(f"() => {ST}._traceOf({ST}._sel)")
    page.evaluate(f"(ti) => {ST}._overlay.focus(ti, {{animate: false}})", sel)
    page.wait_for_timeout(1500)
    pts = page.evaluate(f"""(ti) => {{ const ov = {ST}._overlay, T = ov.trace, r = document.querySelector('#mrv3 canvas').getBoundingClientRect(), out = [];
        const bare = (x, y) => {{ const e = document.elementFromPoint(x, y); return !!e && e.tagName === 'CANVAS'; }};   // (not under the chip's popover)
        for (let i = 0; i < T.n_atoms && out.length < 2; i++) if (T.res[i] === ti) {{ const p = ov.screenOf(i); if (isFinite(p.x) && bare(p.x + r.left, p.y + r.top) && ov.atomNear(p.x + r.left, p.y + r.top, 6) && ov.atomNear(p.x + r.left, p.y + r.top, 6).atom === i
          && (!out.length || Math.hypot(p.x - out[0][1], p.y - out[0][2]) > 12)) out.push([i, p.x, p.y]); }}
        return out.map(([i, x, y]) => [i, x + r.left, y + r.top]); }}""", sel)
    if len(pts) == 2:
        for _i, x, y in pts:
            page.mouse.click(x, y)
            page.wait_for_timeout(700)
        page.wait_for_function("() => document.querySelectorAll('#mzrlist [data-rid]').length >= 1", timeout=30000)
        nr = page.evaluate("() => document.querySelectorAll('#mzrlist [data-rid]').length")
        page.wait_for_timeout(800)
        drawn = page.evaluate(f"() => ({OV}.dashes || []).length")
        page.click("#mzrlist [data-del]")
        page.wait_for_timeout(1200)
        left = page.evaluate("() => document.querySelectorAll('#mzrlist [data-rid]').length")
        ok("restraint", nr >= 1 and drawn >= 1 and left == nr - 1, f"{nr} listed, {drawn} dashes drawn, {left} after delete")
    else:
        page.keyboard.press("Escape")
        ok("restraint", False, f"two atoms of residue {sel} not found on screen")
    # Apply to NCS copies: a live refinement over the copies, rejected
    if nc >= 2:
        chip(page, "ncs")
        page.click("#mzncs-go")
        page.wait_for_function(f"() => {ST}._edit.live", timeout=60000)
        chains = page.evaluate(f"() => [...new Set({ST}._edit.live.residues.map(r => {ST}._overlay.trace.residues.chain[r]))]")
        ok("apply to ncs", len(chains) >= 1 and len(chains) == nc - 1, f"live over chains {chains}")
        if a.shots:
            page.wait_for_timeout(1500)
            page.screenshot(path=os.path.join(a.shots, f"ncs_{kind}_{a.size}.png"))
        page.keyboard.press("Escape")
        page.wait_for_function(f"() => !{ST}._edit.live", timeout=30000)


MAPCTL = f"{ST}._mapctl"


def _shot(page, sel, path):
    """A screenshot (of the element sel, or the page) that does not wait for the element to hold still: a software
    renderer's slow frames otherwise time it out. A failure is printed, never a failed check."""
    try:
        box = page.locator(sel).bounding_box() if sel else None
        page.screenshot(path=path, clip=box, timeout=120000, animations="allow") if box else page.screenshot(path=path, timeout=120000)
    except Exception as e:                           # noqa: BLE001
        print(f"  (screenshot {os.path.basename(path)}: {type(e).__name__})")


def _maps_tab(page):
    """The Maps panel in view (Exemplar: its tab in the right column)."""
    if page.query_selector('[data-exrt="maps"]'):
        page.click('[data-exrt="maps"]')
        page.wait_for_timeout(200)


def _rows(page):
    return page.evaluate(f"() => {MAPCTL}.panel")


def _reopen(page, a):
    page.goto(a.url.rstrip("/") + "/project", wait_until="domcontentloaded")
    page.wait_for_timeout(1500)
    page.evaluate("n => { location.hash = n + '/exemplar'; }", a.job)
    page.wait_for_selector("#mrlex", timeout=90000)          # (a reload on /exemplar: the light first screen, then the click)
    page.click("#mrlex")
    page.wait_for_function(f"() => {ST} && {ST}._overlay && {ST}._viewer && {ST}._viewer.head && {ST}._ex", timeout=90000)
    page.wait_for_function(f"() => {ST}._edit && {ST}._edit.info && {ST}._mapctl && {ST}._mapctl.loaded", timeout=180000)
    page.wait_for_timeout(2500)


def map_checks(page, kind, a, ok, cx, cy):
    """The Maps panel (modelmap.js on mappanel.js), Coot's mesh (mapmesh.js, modelview.js's line pass): the view's mesh
    and its level, the mesh sampling, three more maps as meshes of their own levels and colours, visibility, the map
    refined against (an undoable edit, the header), and the panel as it was after a reload."""
    if not page.evaluate(f"() => !!{MAPCTL}"):
        ok("mesh", False, "no map controls on the page")
        return
    page.wait_for_function(f"() => {MAPCTL}.loaded", timeout=60000)
    _maps_tab(page)
    p0 = _rows(page)
    view = p0["view"]
    if p0["target_id"] != view:                       # (a panel left by an earlier run: the job's map alone, the target)
        page.evaluate("id => document.querySelector('#stage')._mapctl.setTarget(id)", view)
        page.wait_for_function(f"(v) => {MAPCTL}.panel.target_id === v && {ST}._edit.info.target.map === 'job' && !{ST}._edit.info.target.b", arg=view, timeout=60000)
    for r in p0["maps"]:
        if r["id"] != view:
            page.evaluate("id => document.querySelector('#stage')._mapctl.remove(id)", r["id"])
    page.evaluate(f"() => {{ const ctl = {MAPCTL}; ctl.setSampling(1); return ctl.apply('job', 0); }}")      # a start from the job's map at x1
    page.wait_for_timeout(800)
    page.evaluate(f"() => {{ const ctl = {MAPCTL}; ctl.setLevel(ctl.panel.view, 1.5); }}")   # (a level of the map's own detail)
    page.click('[data-ms="mesh"]')
    if page.evaluate("() => document.querySelector('#expop').hidden"):
        page.click("#exdmore")                        # (Rendering: the mesh radius)
    page.fill("#mmrad", "15")
    page.dispatch_event("#mmrad", "input")
    page.evaluate("() => { const p = document.querySelector('#expop'); if (p) p.hidden = true; }")
    page.evaluate(f"() => {ST}._choose(40)")
    page.wait_for_timeout(600)
    page.wait_for_function(f"() => {MAPCTL}.stats.segments > 0 && {ST}._overlay.meshLines.on && {MAPCTL}.state.box && {MAPCTL}.state.box.r === 15", timeout=30000)
    page.wait_for_timeout(1500)                       # (the view settled: the box about the residue fetched)
    s0 = page.evaluate(f"() => Object.assign({{}}, {MAPCTL}.stats)")
    ml = page.evaluate(f"() => {ST}._overlay.meshLines")
    ok("mesh", ml["on"] and ml["n"] > 100, f"{ml['n']} segments, box {s0['box']}, fetch {s0['fetch_ms']} ms (server {s0['server_ms']} ms), extraction {s0['extract_ms']} ms")
    if a.shots:
        os.makedirs(a.shots, exist_ok=True)
        _shot(page, "#mrv3", os.path.join(a.shots, f"mesh_view_{kind}.png"))
    page.mouse.move(cx, cy)
    for _ in range(3):
        page.mouse.wheel(0, -100)
        page.wait_for_timeout(150)
    page.wait_for_timeout(500)
    s1 = page.evaluate(f"() => Object.assign({{}}, {MAPCTL}.stats)")
    ok("mesh level", s1["level"] > s0["level"] and s1["segments"] != s0["segments"] and s1["fetches"] == s0["fetches"],
       f"level {s0['level']:.4g} -> {s1['level']:.4g}, segments {s0['segments']} -> {s1['segments']}, extraction {s1['extract_ms']} ms, no new fetch")
    sampling_checks(page, kind, a, ok, cx, cy)
    maps_panel_checks(page, kind, a, ok, cx, cy)
    page.click('[data-ms="transparent"]')
    page.wait_for_timeout(1200)                       # (the level saved for the job)
    return page.evaluate(SLIDER)


def maps_panel_checks(page, kind, a, ok, cx, cy):
    """Three maps added (a map of the menu, the job's map sharpened, a file uploaded), each its own mesh with its own level
    and colour; one hidden; the target changed (the editor refines against it, the header names it, Undo / Redo walk
    through it); the page opened again shows the same maps; back to the job's map alone."""
    _maps_tab(page)
    view = _rows(page)["view"]
    # ---------------------------------------------------------------- add: from the menu, + Sharpened, a file uploaded
    key = page.evaluate("""() => { const o = [...document.querySelectorAll('#mmadd option')].map(x => x.value);
        return o.find(v => /sharpened[.]mrc$/.test(v)) || o.find(v => v !== 'job' && v !== '__diff') || null; }""")
    added = []
    if key:
        page.select_option("#mmadd", key)
        page.click("#mmaddgo")
        page.wait_for_function(f"(k) => {MAPCTL}.panel.maps.some(r => r.key === k)", arg=key, timeout=120000)
        added.append(_rows(page)["maps"][-1]["id"])
    page.click('.mm-row[data-id="%s"] [data-a="pick"]' % view)
    page.click("#mmsh")
    page.wait_for_function(f"() => {MAPCTL}.panel.maps.some(r => r.key === 'job' && r.b === -60)", timeout=120000)
    added.append(_rows(page)["maps"][-1]["id"])
    if a.upload_map:
        with page.expect_file_chooser() as fc:
            page.click("#mmup")
        fc.value.set_files(a.upload_map)
        page.wait_for_function(f"() => {MAPCTL}.panel.maps.some(r => r.key.startsWith('uploads/maps/'))", timeout=120000)
        added.append(_rows(page)["maps"][-1]["id"])
    else:
        page.click("#mmbl")
        page.wait_for_function(f"() => {MAPCTL}.panel.maps.some(r => r.key === 'job' && r.b === 80)", timeout=120000)
        added.append(_rows(page)["maps"][-1]["id"])
    want = dict(zip(added, ((2.2, "orange"), (3.0, "magenta"), (1.8, "green"))))
    for i, (sg, col) in want.items():
        page.click('.mm-row[data-id="%s"] [data-a="pick"]' % i)
        page.fill('.mm-row[data-id="%s"] [data-a="sg"]' % i, str(sg))
        page.dispatch_event('.mm-row[data-id="%s"] [data-a="sg"]' % i, "change")
        page.select_option('.mm-row[data-id="%s"] [data-a="col"]' % i, col)
    page.mouse.move(cx, cy)
    page.wait_for_function("ids => { const L = document.querySelector('#stage')._overlay.meshLayers; return ids.every(i => L['mm:' + i] && L['mm:' + i].n > 50); }",
                           arg=added, timeout=120000)
    page.wait_for_timeout(800)
    L = page.evaluate(f"() => {ST}._overlay.meshLayers")
    st = page.evaluate(f"() => {MAPCTL}.stats.layers")
    pal = page.evaluate("() => Object.fromEntries(CelerisMapPanel.PALETTE.map(p => [p[0], p[2]]))")
    good = all(L.get(f"mm:{i}", {}).get("n", 0) > 50 and _near(L[f"mm:{i}"]["col"], pal[c], 1e-3) for i, (_, c) in want.items())
    lv = {i: st[i]["level"] for i in added}
    ok("maps: 3 meshes", good and len(set(round(v, 6) for v in lv.values())) == len(added) and page.evaluate(f"() => {ST}._overlay.meshLines.n") > 0,
       "; ".join(f"{i} {_rows(page)['maps'][[r['id'] for r in _rows(page)['maps']].index(i)]['key'].split('/')[-1]} σ {want[i][0]} {want[i][1]}: {L[f'mm:{i}']['n']} segments" for i in added)
       + f"; the view's mesh {page.evaluate(f'() => {ST}._overlay.meshLines.n')} segments")
    if a.shots:
        _shot(page, None, os.path.join(a.shots, f"maps_three_{kind}_{a.size}.png"))
        _shot(page, "#mrv3", os.path.join(a.shots, f"maps_three_view_{kind}.png"))
        _shot(page, "#mmpanel", os.path.join(a.shots, f"maps_panel_{kind}.png"))
    # the wheel on a chosen mesh row: its level, not the view's
    i0 = added[0]
    page.click('.mm-row[data-id="%s"] [data-a="pick"]' % i0)
    sl0 = page.evaluate(SLIDER)
    page.mouse.move(cx, cy)
    for _ in range(2):
        page.mouse.wheel(0, -100)
        page.wait_for_timeout(150)
    sg1 = [r for r in _rows(page)["maps"] if r["id"] == i0][0]["sigma"]
    d = (sg1 - want[i0][0]) / 0.1                     # (0.1 σ a notch; a wheel event may be several notches)
    ok("maps: wheel", d >= 1.5 and abs(d - round(d)) < 1e-6 and page.evaluate(SLIDER) == sl0, f"{i0}: σ {want[i0][0]} -> {sg1}, the view's slider kept")
    # ---------------------------------------------------------------- visibility
    hid = added[-1]
    page.uncheck('.mm-row[data-id="%s"] [data-a="vis"]' % hid)
    page.wait_for_function("i => { const L = document.querySelector('#stage')._overlay.meshLayers; return !L['mm:' + i] || !L['mm:' + i].n; }", arg=hid, timeout=10000)
    page.check('.mm-row[data-id="%s"] [data-a="vis"]' % hid)
    page.wait_for_function("i => { const L = document.querySelector('#stage')._overlay.meshLayers; return L['mm:' + i] && L['mm:' + i].n > 0; }", arg=hid, timeout=60000)
    page.uncheck('.mm-row[data-id="%s"] [data-a="vis"]' % hid)
    ok("maps: visibility", True, f"{hid} hidden, shown, hidden again")
    # ---------------------------------------------------------------- the target: the sharpened row
    tid = added[1]
    tk = [r for r in _rows(page)["maps"] if r["id"] == tid][0]
    e0 = page.evaluate(f"() => {ST}._edit.info.edits || 0")
    page.check('.mm-row[data-id="%s"] [data-a="tg"]' % tid)
    page.wait_for_function("t => { const i = document.querySelector('#stage')._edit.info; return i.target && i.target.map === t.key && Math.round(i.target.b) === t.b; }",
                           arg=tk, timeout=120000)
    page.wait_for_timeout(500)
    head = page.evaluate("() => (document.querySelector('#extgt') || {}).textContent || ''")
    e1 = page.evaluate(f"() => {ST}._edit.info.edits || 0")
    ok("maps: target", _rows(page)["target_id"] == tid and "B −60" in head and e1 == e0 + 1, f"header '{head}', edits {e0} -> {e1}")
    if a.shots:
        _shot(page, None, os.path.join(a.shots, f"maps_target_{kind}_{a.size}.png"))
    page.mouse.move(cx, cy)
    page.click("#mzundo")
    page.wait_for_function(f"() => {ST}._edit.info.target.map === 'job' && !{ST}._edit.info.target.b && {MAPCTL}.panel.target_id === {MAPCTL}.panel.view", timeout=60000)
    h_undo = page.evaluate("() => document.querySelector('#extgt').textContent")
    page.click("#mzredo")
    page.wait_for_function(f"(t) => {MAPCTL}.panel.target_id === t", arg=tid, timeout=60000)
    ok("maps: target undo / redo", "job's map" in h_undo and "B −60" in page.evaluate("() => document.querySelector('#extgt').textContent"), f"undo: '{h_undo}'")
    page.evaluate(f"() => {MAPCTL}.save()")
    before = _rows(page)
    # ---------------------------------------------------------------- the page opened again
    _reopen(page, a)
    _maps_tab(page)
    page.wait_for_function(f"(n) => {MAPCTL}.panel.maps.length === n", arg=len(before["maps"]), timeout=60000)
    after = _rows(page)
    strip = lambda p: [(r["id"], r["key"], r["b"], r["colour"], r["visible"], r["style"], r["sigma"] if r["id"] != p["view"] else None) for r in p["maps"]]   # noqa: E731
    same = strip(after) == strip(before) and after["target_id"] == before["target_id"] and after["view"] == before["view"]
    page.wait_for_function("ids => { const L = document.querySelector('#stage')._overlay.meshLayers; return ids.every(i => L['mm:' + i] && L['mm:' + i].n > 0); }",
                           arg=[i for i in added if i != hid], timeout=120000)
    page.evaluate(f"() => {ST}._choose(40)")         # (the meshes about a residue, as before the reload)
    page.wait_for_timeout(1500)
    head = page.evaluate("() => document.querySelector('#extgt').textContent")
    ok("maps: reload", same and "B −60" in head and page.evaluate(f"() => {ST}._edit.info.target.b") == -60,
       f"{len(after['maps'])} maps, target {after['target_id']}, header '{head}'" + ("" if same else f"; before {strip(before)} after {strip(after)}"))
    if a.shots:
        _shot(page, None, os.path.join(a.shots, f"maps_reload_{kind}_{a.size}.png"))
    # ---------------------------------------------------------------- back: the job's map the target, the added maps removed
    page.check('.mm-row[data-id="%s"] [data-a="tg"]' % view)
    page.wait_for_function(f"() => {ST}._edit.info.target.map === 'job' && !{ST}._edit.info.target.b", timeout=60000)
    for i in added:
        page.evaluate("id => document.querySelector('#stage')._mapctl.remove(id)", i)
    page.evaluate(f"() => {MAPCTL}.save()")
    left = _rows(page)
    ok("maps: back", len(left["maps"]) == 1 and left["target_id"] == view and not page.evaluate(f"() => Object.values({ST}._overlay.meshLayers).some(L => L.n)"),
       f"{len(left['maps'])} map, target {left['target_id']}")


def _turn_frames(page, cx, cy, ms=2000):
    """Frame intervals (ms) while the view is turned by a left-drag for about ms: median and 95th percentile."""
    page.evaluate("() => { window.__ft = []; let last = performance.now(); const f = t => { window.__ft.push(t - last); last = t; if (window.__ftOn) requestAnimationFrame(f); }; window.__ftOn = true; requestAnimationFrame(f); }")
    page.mouse.move(cx - 100, cy)
    page.mouse.down()
    steps = max(10, ms // 40)
    for i in range(steps):
        page.mouse.move(cx - 100 + 200 * (i + 1) / steps, cy + 20 * ((i % 10) - 5) / 5)
        page.wait_for_timeout(40)
    page.mouse.up()
    t = page.evaluate("() => { window.__ftOn = false; const t = window.__ft.slice(2).sort((a, b) => a - b); return t; }")
    if not t:
        return 0.0, 0.0
    return t[len(t) // 2], t[min(len(t) - 1, int(0.95 * len(t)))]


def sampling_checks(page, kind, a, ok, cx, cy):
    """Mesh sampling (modelmaps.subbox sampling, modelmap.js): the job's map at x2 for the mesh."""
    _maps_tab(page)
    opts = page.evaluate("() => [...document.querySelectorAll('#mmsamp option')].map(o => o.value).filter(v => v !== '1')")
    if not opts:
        ok("map sampling", False, "no sampling entries in the panel")
        return
    cam0 = page.evaluate(CAM)
    lv0 = page.evaluate(f"() => {ST}._viewer.state.iso")
    slider0 = page.evaluate("() => document.querySelector('#v3l').value")
    s0 = page.evaluate(f"() => Object.assign({{}}, {MAPCTL}.stats)")
    st0 = page.evaluate(f"() => {MAPCTL}.state")
    f1 = _turn_frames(page, cx, cy)
    page.evaluate("c => { const v = document.querySelector('#stage')._viewer; Object.assign(v.state, {q: c.q, dist: c.dist, pan: c.pan, ctr: c.ctr}); v.redraw(); }", cam0)
    page.wait_for_function(f"() => {MAPCTL}.stats.segments > 0 && !{ST}._viewer.state.moving", timeout=30000)
    page.wait_for_timeout(1200)
    if a.shots:
        os.makedirs(a.shots, exist_ok=True)
        _shot(page, "#mrv3", os.path.join(a.shots, f"sampling_x1_{kind}.png"))
    page.select_option("#mmsamp", "2")
    page.wait_for_function(f"() => {MAPCTL}.state.s === 2 && {MAPCTL}.state.box && {MAPCTL}.state.box.step === 0.5 && {MAPCTL}.stats.step === 0.5", timeout=60000)
    page.wait_for_timeout(1500)
    s2 = page.evaluate(f"() => Object.assign({{}}, {MAPCTL}.stats)")
    st2 = page.evaluate(f"() => {MAPCTL}.state")
    cam2 = page.evaluate(CAM)
    lv2 = page.evaluate(f"() => {ST}._viewer.state.iso")
    tgt = page.evaluate(f"() => {ST}._edit && {ST}._edit.info && {ST}._edit.info.target")
    note = page.evaluate("() => document.querySelector('#mmnote').textContent")
    ok("map sampling", st2["box"]["start"] == st0["box"]["start"] and s2["segments"] > 2.5 * s0["segments"]
       and abs(lv2 - lv0) < 1e-9 and _near(cam2["q"], cam0["q"], 1e-6) and (not tgt or (tgt["map"] == "job" and not tgt.get("b"))),
       f"x2: box {s0['box']} -> {s2['box']} (step {s2['step']}), segments {s0['segments']} -> {s2['segments']}, fetch {s2['fetch_ms']} ms "
       f"(server {s2['server_ms']} ms, {s2.get('bytes', 0) / 1e6:.1f} MB), extraction {s0['extract_ms']} -> {s2['extract_ms']} ms; '{note}'; "
       f"editor refines in {tgt and tgt.get('label')}")
    # the ×1 and ×2 meshes of the same place: the same surface (vertex centroids, in the map file's voxels)
    al = page.evaluate("""async (j) => {
        const st = document.querySelector('#stage'), v = st._viewer, h = v.head, L = h.min + v.state.iso * (h.max - h.min), b = st._mapctl.state.box;
        const get = async s => { const u = `/api/project/modelzone/mapbox?job=${encodeURIComponent(j)}&key=job&b=0&x=${b.centre[0]}&y=${b.centre[1]}&z=${b.centre[2]}&r=${b.r}&smooth=0&s=${s}`;
          const ab = await (await fetch(typeof withProject === 'function' ? withProject(u) : u, {headers: typeof PROJECT !== 'undefined' && PROJECT ? {'X-Celeris-Project': encodeURIComponent(PROJECT)} : {}})).arrayBuffer();
          const hl = new DataView(ab).getUint32(0, true), hd = JSON.parse(new TextDecoder().decode(new Uint8Array(ab, 4, hl)));
          return CelerisMapMesh.extract(new Float32Array(ab, 4 + hl, (ab.byteLength - 4 - hl) / 4), hd.size, hd.start, L, {centre: b.centre, radius: 8 / (h.apix_file || h.apix), step: hd.step || 1}); };
        const m1 = await get(1), m2 = await get(2), H = new Map(), q = v => Math.floor(v / 0.5);
        for (let i = 0; i < 2 * m2.n; i++) { const k = `${q(m2.seg[3 * i])},${q(m2.seg[3 * i + 1])},${q(m2.seg[3 * i + 2])}`; (H.get(k) || H.set(k, []).get(k)).push(i); }
        const ds = [];                                    // each x1 vertex: the nearest x2 vertex (voxels of the map file)
        for (let i = 0; i < 2 * m1.n; i += 2) {
          const x = m1.seg[3 * i], y = m1.seg[3 * i + 1], z = m1.seg[3 * i + 2]; let best = 9;
          for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (let dz = -1; dz <= 1; dz++)
            for (const j of H.get(`${q(x) + dx},${q(y) + dy},${q(z) + dz}`) || []) best = Math.min(best, Math.hypot(m2.seg[3 * j] - x, m2.seg[3 * j + 1] - y, m2.seg[3 * j + 2] - z));
          ds.push(best);
        }
        ds.sort((a, b) => a - b);
        return {d: ds[ds.length >> 1], n1: m1.n, n2: m2.n};
    }""", a.job)
    ok("sampling frame", al["d"] < 0.15 and al["n2"] > 2 * al["n1"], f"x1 mesh vertices to the nearest x2 vertex (8 A about the centre): median {al['d']:.3f} voxels ({al['n1']} / {al['n2']} segments)")
    page.wait_for_timeout(600)
    if a.shots:
        _shot(page, "#mrv3", os.path.join(a.shots, f"sampling_x2_{kind}.png"))
    f2 = _turn_frames(page, cx, cy)
    page.evaluate("c => { const v = document.querySelector('#stage')._viewer; Object.assign(v.state, {q: c.q, dist: c.dist, pan: c.pan, ctr: c.ctr}); v.redraw(); }", cam0)
    ok("sampling turning", f2[0] > 0, f"frame interval while turning, median / 95th percentile: x1 {f1[0]:.1f} / {f1[1]:.1f} ms, x2 {f2[0]:.1f} / {f2[1]:.1f} ms ({a.angle})")
    # a B on the view's map: the sampling stays, then back to the job's map at x1
    view = page.evaluate(f"() => {MAPCTL}.panel.view")
    page.fill('.mm-row[data-id="%s"] [data-a="b"]' % view, "-40")
    page.dispatch_event('.mm-row[data-id="%s"] [data-a="b"]' % view, "change")
    page.wait_for_function(f"() => {MAPCTL}.state.b === -40 && {MAPCTL}.state.shown.b === -40 && {MAPCTL}.state.box && {MAPCTL}.state.box.step === 0.5", timeout=120000)
    sb = page.evaluate(f"() => {MAPCTL}.state")
    ok("sampling + B", sb["s"] == 2 and page.evaluate("() => document.querySelector('#mmsamp').value") == "2", f"B {sb['b']}, sampling x{sb['s']}")
    page.fill('.mm-row[data-id="%s"] [data-a="b"]' % view, "0")
    page.dispatch_event('.mm-row[data-id="%s"] [data-a="b"]' % view, "change")
    page.select_option("#mmsamp", "1")
    page.wait_for_function(f"() => {MAPCTL}.state.s === 1 && {MAPCTL}.state.b === 0 && {MAPCTL}.state.shown.b === 0 && {MAPCTL}.state.box && !({MAPCTL}.state.box.step < 1)", timeout=120000)
    page.evaluate("v => { const s = document.querySelector('#v3l'); s.value = v; s.dispatchEvent(new Event('input')); }", slider0)
    page.wait_for_timeout(600)                        # (the level as before: B's round trips move it by the 8-bit step)


def flex_checks(page, kind, a, ok, cx, cy):
    """Flexible fit (modelflex.py) by its key: started on the chosen residue, the blur level shown while it runs, settled,
    Enter keeps it, Ctrl+Z takes it back."""
    if page.evaluate("() => document.querySelector('#extpop').hidden"):
        page.click("#exmore")                         # (the edit card's ⋯: every other tool)
    out = page.evaluate("""() => { const p = document.querySelector('#mzt-flx').closest('.mz-tools').getBoundingClientRect();
        return ['#mzt-flx', '#mzt-flc'].filter(s => { const b = document.querySelector(s).getBoundingClientRect();
          return b.width > 0 && b.left >= p.left - 1 && b.right <= p.right + 1; }).length; }""")
    ok("flex buttons", out == 2, f"{out} of 2 inside the Tools card")
    page.click("#exmore")
    page.keyboard.press("?")
    page.wait_for_timeout(300)
    card = page.evaluate("() => (document.querySelector('.mz-kc') || {}).textContent || ''")
    page.keyboard.press("?")
    ok("flex key card", "flexible fit" in card, card[:80])
    mid = page.evaluate(f"() => {{ const t = {ST}._overlay.trace.residues.key; return Math.floor(t.length / 2); }}")
    page.evaluate(f"(i) => {ST}._choose(i)", mid)
    page.wait_for_timeout(500)
    e0 = page.evaluate(f"() => {ST}._edit.info.edits || 0")
    page.mouse.move(cx, cy)
    page.keyboard.press("d")
    page.wait_for_function(f"() => {ST}._edit.live", timeout=60000)
    seen = ""
    for _ in range(200):
        t = page.evaluate("() => document.querySelector('#mzlivet').textContent")
        if " Å (" in t:
            seen = t
            break
        if page.evaluate(f"() => {ST}._edit.live?.phase === 'settled'"):
            break
        page.wait_for_timeout(50)
    ok("flex stage shown", "at" in seen and "Å" in seen, seen or "no blur level seen")
    page.wait_for_function(f"() => {ST}._edit.live?.phase === 'settled' && {ST}._edit.live.numbers", timeout=120000)
    page.keyboard.press("Enter")
    page.wait_for_function(f"(e0) => !{ST}._edit.live && {ST}._edit.info.edits === e0 + 1", arg=e0, timeout=60000)
    hist = page.evaluate("() => document.querySelector('#mzhist').textContent")
    ok("flex accepted", "Flexible fit" in hist, hist[-80:])
    page.keyboard.press("Control+z")
    page.wait_for_function(f"(e0) => {ST}._edit.info.edits === e0", arg=e0, timeout=60000)
    ok("flex undo", True, "")


def swing_checks(page, kind, a, ok, cx, cy):
    """Swing (modelswing.py): the key card lists Shift+Z, the Tools card has the row; Shift+Z on a residue five from the
    first chain's end starts placement 1 (a live refinement of the segment and its hinge), ▶ the next placement when
    there are several (the open one rejected, no edit), Enter keeps it (one edit), Ctrl+Z takes it back."""
    page.keyboard.press("?")
    page.wait_for_timeout(300)
    card = page.evaluate("() => (document.querySelector('.mz-kc') || {}).textContent || ''")
    page.keyboard.press("?")
    ok("swing key card", "swing a chain end" in card, card[:80])
    row = page.evaluate("() => { const b = document.querySelector('#mzt-swg'); const s = b && b.closest('details.mz-sec');"
                        " return b ? [s ? s.dataset.sec : '', !!document.querySelector('#mzt-swn'), !!document.querySelector('#mzt-swh')] : null; }")
    ok("swing row", row and row[0] == "move" and row[1] and row[2], str(row))
    end = page.evaluate(f"""() => {{ const t = {ST}._overlay.trace.residues.key, AA = /:(ALA|ARG|ASN|ASP|CYS|GLN|GLU|GLY|HIS|ILE|LEU|LYS|MET|PHE|PRO|SER|THR|TRP|TYR|VAL)$/;
        const c0 = t[0].split(':')[0]; let last = 0;
        for (let i = 0; i < t.length; i++) if (t[i].split(':')[0] === c0 && AA.test(t[i])) last = i;
        return last - 5; }}""")
    page.evaluate(f"(i) => {ST}._choose(i)", end)
    page.wait_for_timeout(500)
    e0 = page.evaluate(f"() => {ST}._edit.info.edits || 0")
    page.mouse.move(cx, cy)
    page.keyboard.press("Shift+Z")
    page.wait_for_function(f"() => {ST}._edit.live", timeout=600000)
    n1 = page.evaluate("() => document.querySelector('#mzswn').textContent")
    res1 = page.evaluate(f"() => {ST}._edit.live.residues.length")
    ok("swing started", n1.startswith("1/") and res1 >= 6, f"placement {n1}, {res1} residues move")
    page.wait_for_function(f"() => {ST}._edit.live?.phase === 'settled' && {ST}._edit.live.numbers", timeout=600000)
    if not n1.endswith("/1"):
        if page.evaluate("() => { const p = document.querySelector('#extpop'); return !!p && p.hidden; }"):
            page.click("#exmore")
        page.click("#mzt-swn")
        page.wait_for_function("() => (document.querySelector('#mzswn').textContent || '').startsWith('2/')", timeout=600000)
        if page.evaluate("() => { const p = document.querySelector('#extpop'); return !!p && !p.hidden; }"):
            page.click("#exmore")
        e1 = page.evaluate(f"() => {ST}._edit.info.edits || 0")
        ok("swing next", e1 == e0 and page.evaluate(f"() => !!{ST}._edit.live"), f"edits {e0} -> {e1}")
        page.wait_for_function(f"() => {ST}._edit.live?.phase === 'settled' && {ST}._edit.live.numbers", timeout=600000)
    page.evaluate("() => document.activeElement && document.activeElement.blur()")
    page.mouse.move(cx, cy)
    page.keyboard.press("Enter")
    page.wait_for_function(f"(e0) => !{ST}._edit.live && {ST}._edit.info.edits === e0 + 1", arg=e0, timeout=60000)
    hist = page.evaluate("() => document.querySelector('#mzhist').textContent")
    ok("swing accepted", "swing" in hist.lower(), hist[-80:])
    page.keyboard.press("Control+z")
    page.wait_for_function(f"(e0) => {ST}._edit.info.edits === e0", arg=e0, timeout=60000)
    ok("swing undo", True, "")


def rebuild_checks(page, kind, a, ok, cx, cy):
    """Rebuild (modelrebuild.py): the key card lists Shift+Y; Shift+Y on the chosen residue starts a live refinement of the
    residue +- 2 and its anchors from candidate 1, the Tools card's ▶ moves to candidate 2 (the open one rejected, no
    edit), Enter keeps it (one edit), Ctrl+Z takes it back."""
    page.keyboard.press("?")
    page.wait_for_timeout(300)
    card = page.evaluate("() => (document.querySelector('.mz-kc') || {}).textContent || ''")
    page.keyboard.press("?")
    ok("rebuild key card", "rebuild the residue" in card, card[:80])
    # a residue amid its chain's amino acids (the middle of the residue list can be a water or a ligand: beta-gal's 8,298
    # residues are 4,092 amino acids, then waters and ions, and the rebuild refused index 4,152 as a chain end)
    mid = page.evaluate(f"""() => {{ const t = {ST}._overlay.trace.residues.key, AA = /:(ALA|ARG|ASN|ASP|CYS|GLN|GLU|GLY|HIS|ILE|LEU|LYS|MET|PHE|PRO|SER|THR|TRP|TYR|VAL)$/;
        const ok = i => {{ const c = t[i].split(':')[0]; for (let d = -4; d <= 4; d++) {{ const k = t[i + d]; if (!k || !AA.test(k) || k.split(':')[0] !== c ||
          Math.abs(+k.split(':')[1] - +t[i].split(':')[1] - d) > 0) return false; }} return true; }};
        for (let i = Math.floor(t.length / 4), n = 0; n < t.length; i = (i + 1) % t.length, n++) if (ok(i)) return i;
        return Math.floor(t.length / 2) + 3; }}""")
    page.evaluate(f"(i) => {ST}._choose(i)", mid)
    page.wait_for_timeout(500)
    e0 = page.evaluate(f"() => {ST}._edit.info.edits || 0")
    page.mouse.move(cx, cy)
    page.keyboard.press("Shift+Y")
    page.wait_for_function(f"() => {ST}._edit.live", timeout=120000)
    n1 = page.evaluate("() => document.querySelector('#mzrbn').textContent")
    res1 = page.evaluate(f"() => {ST}._edit.live.residues.length")
    ok("rebuild started", n1.startswith("1/") and res1 >= 5, f"candidate {n1}, {res1} residues move")
    page.wait_for_function(f"() => {ST}._edit.live?.phase === 'settled' && {ST}._edit.live.numbers", timeout=120000)
    if page.evaluate("() => document.querySelector('#extpop').hidden"):
        page.click("#exmore")                         # (the edit card's ⋯: the Tools card)
    page.click("#mzt-rbn")
    page.wait_for_function("() => (document.querySelector('#mzrbn').textContent || '').startsWith('2/')", timeout=120000)
    if not page.evaluate("() => document.querySelector('#extpop').hidden"):
        page.click("#exmore")
    e1 = page.evaluate(f"() => {ST}._edit.info.edits || 0")
    ok("rebuild next", e1 == e0 and page.evaluate(f"() => !!{ST}._edit.live"), f"edits {e0} -> {e1}")
    page.wait_for_function(f"() => {ST}._edit.live?.phase === 'settled' && {ST}._edit.live.numbers", timeout=120000)
    page.evaluate("() => document.activeElement && document.activeElement.blur()")     # (Enter on a focused button clicks it)
    page.mouse.move(cx, cy)
    page.keyboard.press("Enter")
    page.wait_for_function(f"(e0) => !{ST}._edit.live && {ST}._edit.info.edits === e0 + 1", arg=e0, timeout=60000)
    hist = page.evaluate("() => document.querySelector('#mzhist').textContent")
    ok("rebuild accepted", "Rebuild" in hist or "rebuild" in hist, hist[-80:])
    page.keyboard.press("Control+z")
    page.wait_for_function(f"(e0) => {ST}._edit.info.edits === e0", arg=e0, timeout=60000)
    ok("rebuild undo", True, "")


def ss_checks(page, kind, a, ok, cx, cy):
    """Form / Break disulfide (modelzone._disulfide) through the keys: the key card, the queue's suggested fix, the Build
    card's partner list, Shift+S + Enter (the SG - SG bond in the trace), Ctrl+Z / Ctrl+Y, Shift+X + Enter, Ctrl+Z."""
    page.keyboard.press("?")
    page.wait_for_timeout(300)
    card = page.evaluate("() => (document.querySelector('.mz-kc') || {}).textContent || ''")
    page.keyboard.press("?")
    ok("ss key card", "form a disulfide" in card and "break the chosen cysteine" in card, card[:80])
    rows = page.evaluate("() => [...document.querySelectorAll('#exq .ex-qi')].map(b => [+b.dataset.r, b.textContent])")
    row = next((r for r in rows if "disulfide not formed" in r[1]), None)
    sug = ""
    if row:
        page.click(f"#exq .ex-qi[data-r='{row[0]}']")
        page.wait_for_function("() => document.querySelector('#exq .ex-qi.on .s')", timeout=60000)
        sug = page.evaluate("() => document.querySelector('#exq .ex-qi.on').textContent + ' | ' + (document.querySelector('#exsug') || {}).textContent")
    ok("ss queue row", row is not None and "Form disulfide" in sug,
       " ".join(sug.split())[:120] if row else f"{len(rows)} rows, none 'disulfide not formed'")
    ri = page.evaluate(f"""(k) => {{ const t = {ST}._overlay.trace.residues.key;
        for (let i = 0; i < t.length; i++) {{ const ti = {ST}._traceOf(i); if (ti >= 0 && t[ti].startsWith(k + ':')) return i; }} return -1; }}""", a.ss)
    if ri < 0:
        raise ValueError(f"no residue {a.ss} in the report's table")
    set_mode(page, "build")
    page.evaluate(f"(i) => {ST}._choose(i)", ri)
    page.wait_for_function("() => /can close/.test(document.querySelector('#mzb-ssp').textContent)", timeout=60000)
    opts = page.evaluate("() => document.querySelector('#mzb-ssp').textContent")
    fits = page.evaluate("""() => { const p = document.querySelector('#mzb-ssp').closest('.mz-tools').getBoundingClientRect();
        return ['#mzb-ssp', '#mzb-ssf', '#mzb-ssb'].filter(s => { const r = document.querySelector(s).getBoundingClientRect();
          return r.width === 0 || r.right > p.right + 0.5 || r.left < p.left - 0.5; }); }""")
    ok("ss partners", "can close" in opts and not fits, f"{opts[:90]!r}" + (f"; outside the pane: {fits}" if fits else ""))
    bonds = f"""() => {{ const t = {ST}._overlay.trace, b = t.bonds || [], el = t.element || [];   // (S - S bonds: the disulfides)
        let n = 0; for (let q = 0; q + 1 < b.length; q += 2) if (el[b[q]] === 'S' && el[b[q + 1]] === 'S') n++; return n; }}"""
    b0, e0 = page.evaluate(bonds), page.evaluate(f"() => {ST}._edit.info.edits || 0")
    page.evaluate("() => document.activeElement && document.activeElement.blur()")
    page.mouse.move(cx, cy)
    page.keyboard.press("Shift+S")
    page.wait_for_function(f"() => {ST}._edit.live", timeout=60000)
    page.wait_for_function(f"() => {ST}._edit.live?.phase === 'settled'", timeout=120000)
    page.keyboard.press("Enter")
    page.wait_for_function(f"(e0) => !{ST}._edit.live && {ST}._edit.info.edits === e0 + 1", arg=e0, timeout=60000)
    page.wait_for_timeout(800)
    b1 = page.evaluate(bonds)
    hist = page.evaluate("() => document.querySelector('#mzhist').textContent")
    line = page.evaluate("() => document.querySelector('#mzssl').textContent")
    ok("ss form (Shift+S)", b1 == b0 + 1 and "disulfide" in hist and "bonded to" in line, f"SG-SG bonds {b0} -> {b1}; {line[:80]!r}")
    page.keyboard.press("Control+z")
    page.wait_for_function(f"(e0) => {ST}._edit.info.edits === e0", arg=e0, timeout=60000)
    page.wait_for_timeout(800)
    b2 = page.evaluate(bonds)
    page.keyboard.press("Control+y")
    page.wait_for_function(f"(e0) => {ST}._edit.info.edits === e0 + 1", arg=e0, timeout=60000)
    page.wait_for_timeout(800)
    b3 = page.evaluate(bonds)
    ok("ss undo / redo", b2 == b0 and b3 == b1, f"bonds after undo {b2}, redo {b3}")
    page.evaluate(f"(i) => {ST}._choose(i)", ri)
    page.wait_for_timeout(500)
    page.mouse.move(cx, cy)
    page.keyboard.press("Shift+X")
    page.wait_for_function(f"() => {ST}._edit.live", timeout=60000)
    page.wait_for_function(f"() => {ST}._edit.live?.phase === 'settled'", timeout=120000)
    page.keyboard.press("Enter")
    page.wait_for_function(f"(e0) => !{ST}._edit.live && {ST}._edit.info.edits === e0 + 2", arg=e0, timeout=60000)
    page.wait_for_timeout(800)
    b4 = page.evaluate(bonds)
    page.keyboard.press("Control+z")
    page.wait_for_function(f"(e0) => {ST}._edit.info.edits === e0 + 1", arg=e0, timeout=60000)
    page.keyboard.press("Control+z")
    page.wait_for_function(f"(e0) => {ST}._edit.info.edits === e0", arg=e0, timeout=60000)
    ok("ss break (Shift+X)", b4 == b0, f"bonds {b1} -> {b4}")
    if a.shots:
        page.screenshot(path=os.path.join(a.shots, f"ss_{kind}.png"))


def glycan_checks(page, kind, a, ok, cx, cy):
    """Next sugar (l) on the bare glycan root, Enter; Build tree (Shift+L), Enter; the tree walked by i / Shift+I / b and by
    the buttons; Ctrl+Z twice: the atoms as before."""
    cur = "() => document.querySelector('#mrcur').textContent"
    atoms = f"() => {ST}._overlay.trace.n_atoms"
    root = page.evaluate(f"""(k) => {{ const t = {ST}._overlay.trace.residues.key;
        for (let i = 0; i < t.length; i++) {{ const ti = {ST}._traceOf(i); if (ti >= 0 && t[ti].startsWith(k + ':')) return i; }} return -1; }}""", a.root)
    if root < 0:
        raise ValueError(f"no residue {a.root} in the report's table")
    set_mode(page, "build")
    page.evaluate(f"(i) => {ST}._choose(i)", root)
    page.wait_for_timeout(500)
    out = page.evaluate("""() => { const p = document.querySelector('#mzb-sugar').closest('.mz-tools').getBoundingClientRect();
        return ['#mzb-sug', '#mzb-sat', '#mzb-sugar', '#mzb-tree', '#mzb-next', '#mzb-gly', '#mzb-gp', '#mzb-gc', '#mzb-gb'].filter(s => {
          const r = document.querySelector(s).getBoundingClientRect(); return r.width === 0 || r.right > p.right + 0.5 || r.left < p.left - 0.5; }); }""")
    ok("glycan buttons fit", not out, f"outside the pane: {out}" if out else "")
    n0 = page.evaluate(atoms)
    page.mouse.move(cx, cy)
    page.keyboard.press("l")
    page.wait_for_function(f"() => {ST}._edit.live", timeout=60000)
    n1, c1 = page.evaluate(atoms), page.evaluate(cur)
    log1 = page.evaluate("() => document.querySelector('#mzlog').textContent")
    page.wait_for_timeout(1500)
    page.keyboard.press("Enter")
    page.wait_for_function(f"() => !{ST}._edit.live && {ST}._edit.info.edits >= 1", timeout=60000)
    page.wait_for_timeout(800)
    line1 = page.evaluate("() => document.querySelector('#mzglyc').textContent")
    ok("next sugar (l)", n1 == n0 + 14 and "NAG" in c1 and "NAG" in line1, f"atoms {n0} -> {n1}, on {c1.strip()[:30]!r}; {log1[:90]!r}; {line1[:90]!r}")
    page.keyboard.press("Shift+L")
    page.wait_for_function(f"() => {ST}._edit.live", timeout=120000)
    n2 = page.evaluate(atoms)
    log2 = page.evaluate("() => document.querySelector('#mzlog').textContent")
    page.wait_for_timeout(2000)
    page.keyboard.press("Enter")
    page.wait_for_function(f"() => !{ST}._edit.live && {ST}._edit.info.edits >= 2", timeout=60000)
    page.wait_for_timeout(1000)
    line2 = page.evaluate("() => document.querySelector('#mzglyc').textContent")
    ok("build tree (L)", n2 > n1 + 20 and "Stopped" in log2 and line2.count("·") >= 2, f"atoms {n1} -> {n2}; {log2[:140]!r}")
    # walking: the last sugar built is chosen; i goes to its parent, Shift+I to a child, b to the next branch
    seen = [page.evaluate(cur)]
    for key in ("i", "i", "Shift+I", "b"):
        page.keyboard.press(key)
        page.wait_for_timeout(1200)
        seen.append(page.evaluate(cur))
    labels = [s.split("·")[0].strip() for s in seen]
    ok("walk keys", len(set(labels)) >= 3 and all(any(n in s for n in ("NAG", "BMA", "MAN", "XYP", "FUC", "GAL", "ASN")) for s in labels),
       " -> ".join(labels))
    before = page.evaluate(cur)
    page.click("#mzb-gp")
    page.wait_for_timeout(1200)
    after = page.evaluate(cur)
    page.click("#mzb-gc")
    page.wait_for_timeout(1200)
    back = page.evaluate(cur)
    ok("walk buttons", after != before and back.split("·")[0] != after.split("·")[0], f"{before.split('·')[0]} -> {after.split('·')[0]} -> {back.split('·')[0]}")
    page.click("#mzkeys")
    page.wait_for_timeout(300)
    card = page.evaluate("() => { const k = document.querySelector('.mz-kc'); return k ? k.textContent : ''; }")
    page.click("#mzkeys")
    keycard = "Glycans" in card and "next sugar" in card
    ok("key card", keycard, card[card.find("Glycans"):][:120] if "Glycans" in card else card[:80])
    if a.shots:
        os.makedirs(a.shots, exist_ok=True)
        page.screenshot(path=os.path.join(a.shots, f"glycan_{kind}_{a.size}.png"))
    page.keyboard.press("Control+z")
    page.wait_for_timeout(2500)
    n3 = page.evaluate(atoms)
    page.keyboard.press("Control+z")
    page.wait_for_timeout(2500)
    n4 = page.evaluate(atoms)
    ok("glycan undo", n3 == n1 and n4 == n0, f"atoms {n2} -> {n3} -> {n4}")


def number_checks(page, kind, a, ok, cx, cy):
    """The Numbers tab: the table is whole (not cut to the job page's 38 % share beside its tabs) -
    the card's body does not scroll, the tab scrolls when the table is taller than the window."""
    page.click('[data-exrt="numbers"]')
    page.wait_for_timeout(800)
    m = page.evaluate("""() => { const n = document.querySelector('#exnums #mrnum'), b = n && n.querySelector('.mr-numb'),
        p = document.querySelector('#exnums');
      return n ? {rows: n.querySelectorAll('tr').length, body: b.clientHeight, need: b.scrollHeight, card: n.getBoundingClientRect().height,
                  pane: p.clientHeight, paneNeed: p.scrollHeight} : null; }""")
    ok("numbers tab: the table whole (its body does not scroll)", m and m["rows"] > 0 and m["need"] <= m["body"] + 1, str(m))
    ok("numbers tab: the card fills the tab or more", m and m["card"] >= min(m["pane"] - 30, m["need"]), str(m))

# an edit of a large model on a CPU-only editor takes a minute or more (6SAE, 17k residues: undo 62 s)
EDIT_WAIT = 240000


def water_checks(page, kind, a, ok, cx, cy):
    """Find waters (Build mode, a residue chosen): the panel's sliders follow a drag - the same input elements throughout
    (drawing the list never replaces them) - and narrow the list; Defaults; a list item centres its site and the active
    area (the residues in sticks) follows the view's centre there, the chosen residue kept; a middle-drag moves the area
    with the centre; a site's add keeps the panel and its sliders, the site leaves the list and the next one is chosen;
    Ctrl+Z takes the water back."""
    view = f"() => {{ const o = {ST}._overlay, s = o.state; return {{hi: s.hi, area: s.area, ctr: o.centreVox()}}; }}"
    count = "() => +((document.querySelector('#mzwsite .mz-wn b') || {}).textContent ?? -1)"
    mid = page.evaluate(f"() => Math.floor({ST}._overlay.trace.residues.key.length / 2)")
    page.evaluate(f"(i) => {ST}._choose(i)", mid)
    page.wait_for_timeout(1500)
    set_mode(page, "build")
    page.evaluate("() => document.querySelector('#mzb-find').scrollIntoView({block: 'center'})")
    page.click("#mzb-find")
    page.wait_for_function("() => document.querySelectorAll('#mzwsite [data-wf]').length === 6 && document.querySelector('#mzwsite .mz-wn b')", timeout=120000)
    page.click("#mzwreset")
    page.wait_for_timeout(300)
    n0 = page.evaluate(count)
    ok("find waters", n0 >= 3, f"{n0} sites shown")
    if n0 < 3:
        return
    page.evaluate("() => { window._wsl = [...document.querySelectorAll('#mzwsite [data-wf]')]; }")
    page.evaluate("() => document.querySelector('#mzwsite [data-wf=sigma]').scrollIntoView({block: 'center'})")
    bb = page.locator("#mzwsite [data-wf=sigma]").bounding_box()
    y, x0 = bb["y"] + bb["height"] / 2, bb["x"] + 6
    page.mouse.move(x0, y)
    page.mouse.down()
    vals = []
    for k in range(1, 11):
        page.mouse.move(x0 + k * (bb["width"] - 12) / 10, y)
        page.wait_for_timeout(80)
        vals.append(page.evaluate("() => +document.querySelector('#mzwsite [data-wf=sigma]').value"))
    page.mouse.up()
    page.wait_for_timeout(300)
    same = page.evaluate("() => window._wsl.every(e => e.isConnected) && document.querySelector('#mzwsite [data-wf=sigma]') === window._wsl[0]")
    n1 = page.evaluate(count)
    ok("slider drag", same and len(set(vals)) >= 6 and vals == sorted(vals) and n1 < n0, f"density {vals[0]} -> {vals[-1]} ({len(set(vals))} values), sites {n0} -> {n1}, inputs kept {same}")
    page.click("#mzwreset")
    page.wait_for_timeout(300)
    v = page.evaluate("() => +document.querySelector('#mzwsite [data-wf=sigma]').value")
    ok("slider defaults", page.evaluate(count) == n0 and v == 1.0 and page.evaluate("() => window._wsl[0].isConnected"), f"density {v}, sites {page.evaluate(count)}")
    v0 = page.evaluate(view)
    page.click('#mzwsite [data-ws="1"]')
    page.wait_for_timeout(1500)
    v1 = page.evaluate(view)
    d = lambda p, q: sum((x - y_) ** 2 for x, y_ in zip(p, q)) ** 0.5   # noqa: E731
    ok("site: area at the centre", v1["hi"] == v0["hi"] and v1["area"] is not None and d(v1["area"], v1["ctr"]) < 0.5,
       f"chosen {v0['hi']} -> {v1['hi']}, area {v1['area']}, centre {v1['ctr']}")
    page.mouse.move(cx, cy)
    page.mouse.down(button="middle")
    for k in range(1, 16):
        page.mouse.move(cx + 10 * k, cy + 4 * k)
        page.wait_for_timeout(30)
    page.mouse.up(button="middle")
    page.wait_for_timeout(600)
    v2 = page.evaluate(view)
    ok("middle-drag: area follows", v2["hi"] == v0["hi"] and v2["area"] is not None and d(v2["area"], v2["ctr"]) < 0.5 and d(v2["ctr"], v1["ctr"]) > 1,
       f"centre moved {d(v2['ctr'], v1['ctr']):.1f} vox, area {d(v2['area'], v2['ctr']):.2f} vox from it, chosen {v2['hi']}")
    e0 = page.evaluate(f"() => {ST}._edit.info.edits || 0")
    after = page.evaluate("() => document.querySelectorAll('#mzwsite .mz-wl li')[2].querySelector('.muted').textContent")
    page.click('#mzwsite [data-wa="1"]')
    page.wait_for_function(f"(e0) => ({ST}._edit.info.edits || 0) === e0 + 1", arg=e0, timeout=EDIT_WAIT)
    page.wait_for_timeout(1500)
    n2 = page.evaluate(count)
    on = page.evaluate("() => { const l = document.querySelector('#mzwsite .mz-wl li.on'); return l ? l.querySelector('.muted').textContent : ''; }")
    kept = page.evaluate("() => window._wsl.every(e => e.isConnected)")
    v3 = page.evaluate(view)
    ok("add one: panel kept", kept and n2 == n0 - 1 and on == after and v3["hi"] == v0["hi"],
       f"sites {n0} -> {n2}, sliders kept {kept}, chosen now '{on}' (was the next: '{after}'), residue {v3['hi']}")
    page.keyboard.press("Control+z")
    page.wait_for_function(f"(e0) => ({ST}._edit.info.edits || 0) === e0", arg=e0, timeout=EDIT_WAIT)
    ok("water undo", True, "")
    # the w key on a listed site (the view moved there by the list): the water goes on that site's point, the site
    # leaves the list and the next one is chosen, as the item's add; Ctrl+Z takes it back
    page.click('#mzwsite [data-ws="1"]')
    page.wait_for_timeout(1500)
    nb = page.evaluate(count)
    site = page.evaluate("() => document.querySelectorAll('#mzwsite .mz-wl li')[1].querySelector('.muted').textContent")
    after = page.evaluate("() => document.querySelectorAll('#mzwsite .mz-wl li')[2].querySelector('.muted').textContent")
    page.mouse.move(cx, cy)
    page.keyboard.press("w")
    page.wait_for_function(f"(e0) => ({ST}._edit.info.edits || 0) === e0 + 1", arg=e0, timeout=EDIT_WAIT)
    page.wait_for_timeout(1500)
    nw = page.evaluate(count)
    on = page.evaluate("() => { const l = document.querySelector('#mzwsite .mz-wl li.on'); return l ? l.querySelector('.muted').textContent : ''; }")
    gone = page.evaluate("(t) => ![...document.querySelectorAll('#mzwsite .mz-wsl-c li .muted')].some(e => e.textContent === t)", site)
    # (the new water is an H-bond partner of the sites around it: on a crowded model one may pass the sliders now)
    ok("w at a site: list follows", gone and on and on != site and nb - 1 <= nw <= nb + 2,
       f"sites {nb} -> {nw}, chosen now '{on}' (the next was '{after}'), site gone {gone}")
    page.keyboard.press("Control+z")
    page.wait_for_function(f"(e0) => ({ST}._edit.info.edits || 0) === e0", arg=e0, timeout=EDIT_WAIT)
    placed_water_checks(page, ok, count, e0)
    panel_checks(page, ok, count)


def placed_water_checks(page, ok, count, e0):
    """Add all N (one edit, the list then empty, the button off; a confirmation only above 50), Check placed (the list
    follows a slider without a request; an item goes to its water, its delete is one edit), Remove all N that break a
    rule (one edit); Ctrl+Z takes each back in one step."""
    edits = f"() => {ST}._edit.info.edits || 0"
    atoms = f"() => {ST}._overlay.trace.n_atoms"
    bad = "() => +((document.querySelector('#mzwsite .mz-wpn b') || {}).textContent ?? -1)"
    asks, reqs = [], []
    page.on("dialog", lambda d: asks.append(d.message))
    page.on("request", lambda r: reqs.append(r.post_data or "") if "modelzone/op" in r.url else None)

    def slide(k, v):                                  # a slider moved as a drag's input events move it (drawn next frame)
        page.evaluate("async ([k, v]) => { const i = document.querySelector(`#mzwsite [data-wf=${k}]`); i.value = v; i.dispatchEvent(new Event('input'));"
                      " await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))); }", [k, v])
        page.wait_for_timeout(300)
    page.evaluate(f"() => {{ const o = {ST}._overlay, f = o.marks; o.marks = l => {{ window._mk = l; return f.call(o, l); }}; }}")
    def find():
        page.click("#mzb-find")
        page.wait_for_timeout(1000)
        page.wait_for_function("() => !document.querySelector('#mzb-find').disabled", timeout=EDIT_WAIT)
        page.wait_for_timeout(500)
    find()                                            # (a fresh search: the undone water's site back in it)
    n, a0 = page.evaluate(count), page.evaluate(atoms)
    page.click('#mzwsite [data-wx="0"]')               # not a water: out of the list, also after Find again; Bring back
    page.wait_for_function(f"(n) => ({count})() === n - 1", arg=n, timeout=30000)
    find()
    n1, und = page.evaluate(count), page.evaluate("() => { const b = document.querySelector('#mzwund'); return b.hidden ? '' : b.textContent; }")
    page.click("#mzwund")
    page.wait_for_function(f"(n) => ({count})() === n", arg=n, timeout=30000)
    ok("not a water", n1 == n - 1 and und == "Bring back 1 dismissed", f"sites {n} -> {n1} after a dismiss and Find again, '{und}', {page.evaluate(count)} after it")
    label = page.evaluate("() => document.querySelector('#mzwall').textContent")
    page.click("#mzwall")
    page.wait_for_function(f"(e) => ({edits})() === e + 1", arg=e0, timeout=EDIT_WAIT)
    page.wait_for_timeout(1500)
    off = page.evaluate("() => document.querySelector('#mzwall').disabled")
    a1 = page.evaluate(atoms)
    ok("add all", label == f"Add all {n}" and page.evaluate(count) == 0 and off and a1 > a0 and bool(asks) == (n > 50)
       and page.evaluate("() => document.querySelectorAll('#mzwsite [data-wf]').length") == 6,
       f"'{label}': sites {n} -> {page.evaluate(count)}, atoms {a0} -> {a1}, button off {off}, asked {asks}")
    page.click("#mzb-chkw")
    page.wait_for_function("() => document.querySelector('#mzwsite .mz-wpn b')", timeout=EDIT_WAIT)
    page.click("#mzwreset")
    page.wait_for_timeout(300)
    b0, r0 = page.evaluate(bad), len(reqs)
    slide("sigma", 6)
    b1 = page.evaluate(bad)
    txt = page.evaluate("() => [...document.querySelectorAll('#mzwsite .mz-wpl li .muted')].map(e => e.textContent)")
    rm = page.evaluate("() => document.querySelector('#mzwrm').textContent")
    ok("check follows a slider", b1 > b0 and b1 >= n and len(reqs) == r0 and all("density" in t and "< 6.0 σ" in t for t in txt)
       and rm == f"Remove all {b1} that break a rule", f"breaking {b0} -> {b1} (density ≥ 6 σ), requests {len(reqs) - r0}, '{rm}', {txt[:1]}")
    page.click('#mzwsite [data-wp="1"]')
    page.wait_for_timeout(1500)
    w1 = page.evaluate("() => { const l = document.querySelector('#mzwsite .mz-wpl li.on'); return l ? l.querySelector('[data-wp]').dataset.wp : ''; }")
    ring = page.evaluate("() => (window._mk || []).filter(m => m.on && m.color === '#ffffff').length")
    page.click('#mzwsite [data-wd="0"]')
    page.wait_for_function(f"(e) => ({edits})() === e + 2", arg=e0, timeout=EDIT_WAIT)
    page.wait_for_function(f"(b) => ({bad})() === b - 1", arg=b1, timeout=EDIT_WAIT)
    ok("check: go to, delete one", w1 == "1" and ring == 1 and page.evaluate(atoms) < a1, f"chosen {w1!r}, rings on {ring}, breaking {b1} -> {page.evaluate(bad)}")
    page.keyboard.press("Control+z")
    page.wait_for_function(f"(e) => ({edits})() === e + 1", arg=e0, timeout=EDIT_WAIT)
    page.click("#mzb-chkw")
    page.wait_for_function(f"(b) => ({bad})() === b", arg=b1, timeout=EDIT_WAIT)
    page.click("#mzwrm")
    page.wait_for_function(f"(e) => ({edits})() === e + 2", arg=e0, timeout=EDIT_WAIT)
    page.wait_for_function("() => /no waters/.test((document.querySelector('#mzwsite .mz-wpn') || {}).textContent || '')", timeout=EDIT_WAIT)
    a2 = page.evaluate(atoms)
    page.keyboard.press("Control+z")
    page.wait_for_function(f"(e) => ({edits})() === e + 1", arg=e0, timeout=EDIT_WAIT)
    page.wait_for_timeout(1000)
    a3 = page.evaluate(atoms)
    ok("remove all: one edit", a2 == a0 and a3 == a1, f"atoms {a1} -> {a2} after removing {b1}, {a3} after one Ctrl+Z")
    page.keyboard.press("Control+z")
    page.wait_for_function(f"(e) => ({edits})() === e", arg=e0, timeout=EDIT_WAIT)
    page.wait_for_timeout(1000)
    ok("add all: one undo", page.evaluate(atoms) == a0, f"atoms {page.evaluate(atoms)} (before {a0})")
    slide("sigma", 1.0)


def panel_checks(page, ok, count):
    """The Find waters and Blobs panels' headers: ▾ hides the body (sliders, lists) keeping the one-line summary and ◀ ▶
    (they still step), the state kept in localStorage; ✕ closes the panel - the list and its rings gone - until Find."""
    rings = "() => (window._mk || []).filter(m => m.xyz).length"
    msg = "() => document.querySelector('#mzmsg').textContent"
    page.click("#mzb-find")
    page.wait_for_function("() => document.querySelector('#mzwsite .mz-wn b') && !document.querySelector('#mzb-find').disabled", timeout=120000)
    page.wait_for_timeout(500)
    n, r0 = page.evaluate(count), page.evaluate(rings)
    page.click('#mzwsite [data-pc="w"]')
    page.wait_for_timeout(300)
    hid = page.evaluate("() => document.querySelector('#mzwsite .mz-pb').hidden && !document.querySelector('#mzwsite [data-wf]').offsetParent")
    summ = page.evaluate("() => document.querySelector('#mzwsite .mz-ps').textContent")
    m0 = page.evaluate(msg)
    page.click("#mzwnext")
    page.wait_for_timeout(800)
    m1 = page.evaluate(msg)
    kept = page.evaluate("() => JSON.parse(localStorage.getItem('celeris.mzpanels') || '{}').w === true")
    ok("waters: collapse", hid and summ.startswith(f"{n} water site") and m1 != m0 and m1.startswith("Water site 1 of") and kept,
       f"body hidden {hid}, summary '{summ}', ▶ -> '{m1[:40]}', kept {kept}")
    page.click('#mzwsite [data-pc="w"]')
    page.wait_for_timeout(300)
    shown = page.evaluate("() => !document.querySelector('#mzwsite .mz-pb').hidden")
    page.click('#mzwsite [data-px="w"]')
    page.wait_for_timeout(500)
    gone = page.evaluate("() => document.querySelector('#mzwsite').innerHTML === ''")
    r1 = page.evaluate(rings)
    ok("waters: close", shown and gone and r0 >= n and r1 == 0, f"expanded {shown}, panel empty {gone}, rings {r0} -> {r1}")
    e0 = page.evaluate(f"() => {ST}._edit.info.edits || 0")
    keys = page.evaluate(f"() => {ST}._overlay.trace.residues.key")
    for i in [i for i, k in enumerate(keys) if k.endswith(("ARG", "TRP", "TYR", "PHE", "LYS"))][:3]:   # (blobs to list)
        page.evaluate(f"(i) => {ST}._choose(i)", i)
        page.wait_for_timeout(1000)
        page.click("#mzb-dels")
        page.wait_for_timeout(2500)
        if not page.evaluate("() => document.querySelector('#mzacc').disabled"):
            page.keyboard.press("Enter")
            page.wait_for_timeout(2000)
    page.click("#mzbl-find")
    page.wait_for_function("() => document.querySelector('#mzblob .mz-ps')", timeout=300000)
    page.wait_for_function("() => !document.querySelector('#mzbl-find').disabled", timeout=EDIT_WAIT)
    page.wait_for_timeout(500)
    bs = page.evaluate("() => document.querySelector('#mzblob .mz-ps').textContent")
    nb = page.evaluate("() => document.querySelectorAll('#mzblob [data-bk]').length")
    page.click('#mzblob [data-pc="b"]')
    page.wait_for_timeout(300)
    hid = page.evaluate("() => document.querySelector('#mzblob .mz-pb').hidden")
    page.click("#mzbl-next")
    page.wait_for_timeout(1000)
    bs2 = page.evaluate("() => document.querySelector('#mzblob .mz-ps').textContent")
    hid2 = page.evaluate("() => document.querySelector('#mzblob .mz-pb').hidden")
    ok("blobs: collapse", hid and hid2 and nb >= 2 and bs2 != bs, f"'{bs}' -> ▶ '{bs2}', {nb} listed, body hidden {hid} / {hid2}")
    page.click('#mzblob [data-pc="b"]')
    page.click('#mzblob [data-px="b"]')
    page.wait_for_timeout(300)
    gone = page.evaluate("() => document.querySelector('#mzblob').innerHTML === ''")
    page.click("#mzbl-find")
    page.wait_for_function("() => document.querySelector('#mzblob .mz-ps')", timeout=300000)
    ok("blobs: close, find again", gone and page.evaluate("() => !document.querySelector('#mzblob .mz-pb').hidden"), f"closed {gone}")
    while page.evaluate(f"() => {ST}._edit.info.edits || 0") > e0:
        k = page.evaluate(f"() => {ST}._edit.info.edits || 0")
        page.keyboard.press("Control+z")
        page.wait_for_function(f"(k) => ({ST}._edit.info.edits || 0) < k", arg=k, timeout=EDIT_WAIT)


ONE = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L", LYS="K", MET="M",
           PHE="F", PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V")


def chain_end_checks(page, kind, a, ok, cx, cy):
    """Add residue (y) at a chain's ends with the chain's sequence in the Sequence box plus a residue before and after it:
    the N end gets the one before (TRP), the C end the one after (TYR), each with its side chain; with a shuffled sequence
    an alanine and the status line says why. Each accepted, then Ctrl+Z."""
    keys = page.evaluate(f"() => {ST}._overlay.trace.residues.key")
    ch = keys[0].split(":")[0]
    idx = [i for i, k in enumerate(keys) if k.split(":")[0] == ch and k.split(":")[2] in ONE]
    seq = "".join(ONE[keys[i].split(":")[2]] for i in idx)
    set_mode(page, "build")
    e0 = page.evaluate(f"() => {ST}._edit.info.edits || 0")

    def add(i, text):
        page.fill("#mzst-seq", text)
        page.evaluate(f"(i) => {ST}._choose(i)", i)
        page.wait_for_timeout(1000)
        page.evaluate("() => document.querySelector('#mzb-add').scrollIntoView({block: 'center'})")
        page.click("#mzb-add")
        page.wait_for_function(f"() => {ST}._edit.live", timeout=120000)
        m = page.evaluate("() => document.querySelector('#mzmsg').textContent")
        page.wait_for_function(f"() => {ST}._edit.live?.phase === 'settled'", timeout=120000)
        k = page.evaluate(f"() => {ST}._edit.info.edits || 0")
        page.keyboard.press("Enter")
        page.wait_for_function(f"(k) => !{ST}._edit.live && {ST}._edit.info.edits === k + 1", arg=k, timeout=60000)
        page.wait_for_timeout(800)
        return m, page.evaluate(f"() => {ST}._overlay.trace.residues.key")
    first, last = keys[idx[0]], keys[idx[-1]]
    m1, k1 = add(idx[0], "W" + seq + "Y")
    n1 = f"{ch}:{int(first.split(':')[1]) - 1}:TRP"
    ok("add at N end: by sequence", n1 in k1 and "TRP from the sequence" in m1, f"{n1} in the model {n1 in k1}; {m1[:90]!r}")
    m2, k2 = add(k1.index(last), "W" + seq + "Y")
    n2 = f"{ch}:{int(last.split(':')[1]) + 1}:TYR"
    ok("add at C end: by sequence", n2 in k2 and "TYR from the sequence" in m2, f"{n2} in the model {n2 in k2}; {m2[:90]!r}")
    sc = page.evaluate(f"(r) => {{ const t = {ST}._overlay.trace; let n = 0; for (let i = 0; i < t.n_atoms; i++) if (t.res[i] === r) n++; return n; }}", k2.index(n2))
    ok("typed side chain", sc == 12, f"{n2}: {sc} atoms (TYR: 12)")
    shuf = "".join(sorted(seq))
    m3, k3 = add(k2.index(n2), shuf)
    n3 = f"{ch}:{int(last.split(':')[1]) + 2}:ALA"
    ok("no match: ALA, why", n3 in k3 and "ALA:" in m3 and "matches none" in m3, f"{n3} in the model {n3 in k3}; {m3[:110]!r}")
    while page.evaluate(f"() => {ST}._edit.info.edits || 0") > e0:
        k = page.evaluate(f"() => {ST}._edit.info.edits || 0")
        page.keyboard.press("Control+z")
        page.wait_for_function(f"(k) => ({ST}._edit.info.edits || 0) < k", arg=k, timeout=60000)
    page.fill("#mzst-seq", "")


def job_checks(page, kind, a, ok, cx, cy):
    """The Jobs tab: three jobs started, followed and their results brought into the editor (module docstring)."""
    page.evaluate(f"() => {ST}._ex.setRTab('jobs')")
    page.wait_for_selector('[data-exjs="validate"]:not([disabled])', timeout=60000)
    if a.shots:
        _shot(page, "#exright", os.path.join(a.shots, "jobs_tab.png"))

    def start(k, opts=()):
        n0 = page.evaluate(f"() => {ST}._ex.jobs().list.length")
        for o_ in opts:                                       # (settings unticked: a quicker job)
            page.uncheck(f'[data-exjo="{k}:{o_}"]')
        page.click(f'[data-exjs="{k}"]')
        page.wait_for_function(f"(n) => {ST}._ex.jobs().list.length > n", arg=n0, timeout=60000)
        return page.evaluate(f"() => {ST}._ex.jobs().list[0].job")

    def finished(name, wait_s=600):
        page.wait_for_function(f"(n) => document.querySelector(`[data-exje=\"${{n}}\"] .s.ok, [data-exje=\"${{n}}\"] .s.bad`)", arg=name,
                               timeout=int(wait_s * 1000))
        return page.evaluate(f"(n) => document.querySelector(`[data-exje=\"${{n}}\"] .t .s`).textContent", name)

    def result(name):
        page.click(f'[data-exjv="{name}"]')
        page.wait_for_function(f"(n) => {ST}._ex.jobs().result(n)", arg=name, timeout=60000)
        page.wait_for_timeout(400)
        return page.evaluate(f"(n) => {ST}._ex.jobs().result(n)", name)

    jv = start("validate")
    # the editor stays usable while the job runs: ] moves to the next residue
    page.evaluate(f"() => {ST}._choose(1)")
    page.wait_for_timeout(500)
    r0 = page.evaluate(f"() => {ST}._traceOf({ST}._sel)")
    page.evaluate("() => document.activeElement && document.activeElement.blur()")
    page.keyboard.press("]")
    page.wait_for_timeout(800)
    r1 = page.evaluate(f"() => {ST}._traceOf({ST}._sel)")
    ok("jobs: editor usable", r1 == r0 + 1, f"] while {jv} runs: residue {r0} -> {r1}")
    st = finished(jv)
    ok("jobs: validate ran", st.startswith("finished"), f"{jv}: {st}")
    rv = result(jv)
    ok("jobs: validate result", (rv or {}).get("numbers", {}).get("cc_mask") is not None and page.locator(f'[data-exje="{jv}"] .exj-r table td').count() > 2,
       f"numbers {sorted((rv or {}).get('numbers', {}))[:6]}")
    link = page.locator(f'[data-exje="{jv}"] [data-exjr]')
    if link.count():
        want = int(link.first.get_attribute("data-exjr"))
        link.first.click()
        page.wait_for_timeout(800)
        got = page.evaluate(f"() => {ST}._traceOf({ST}._sel)")
        ok("jobs: validate go to", got == want, f"clicked residue {want}, chosen {got}")
    if a.shots:
        _shot(page, "#exright", os.path.join(a.shots, "jobs_validate.png"))
    page.click(f'[data-exjv="{jv}"]')                       # (folded)
    ju = start("unexplained")
    st = finished(ju)
    ok("jobs: unexplained ran", st.startswith("finished"), f"{ju}: {st}")
    ru = result(ju)
    page.click(f'[data-exje="{ju}"] [data-exja="blobs"]')
    page.wait_for_timeout(1500)
    has_diff = page.evaluate(f"() => {ST}._mapctl.panel.maps.some(r => r.key === '__diff')")
    ok("jobs: blobs and layer", has_diff and (ru or {}).get("z_map"), f"{(ru or {}).get('n_blobs')} blobs, z map {(ru or {}).get('z_map')}, difference row {has_diff}")
    if a.shots:
        page.screenshot(path=os.path.join(a.shots, "jobs_blobs.png"))
    page.click(f'[data-exjv="{ju}"]')
    jr = start("refine", ("rotamers", "peptide_flips"))
    st = finished(jr, 900)
    ok("jobs: refine ran", st.startswith("finished"), f"{jr}: {st}")
    result(jr)
    page.click(f'[data-exje="{jr}"] [data-exja="ghost"]')
    page.wait_for_function(f"() => {ST}._edit.jobGhostOn", timeout=60000)
    ok("jobs: ghost", True, "the refined model drawn as a ghost")
    e0 = page.evaluate(f"() => {ST}._edit.info.edits || 0")
    page.click(f'[data-exje="{jr}"] [data-exja="all"]')
    page.wait_for_function(f"(k) => ({ST}._edit.info.edits || 0) === k + 1", arg=e0, timeout=60000)
    ok("jobs: take all", True, f"edits {e0} -> {e0 + 1}")
    if a.shots:
        page.screenshot(path=os.path.join(a.shots, "jobs_refine.png"))
    page.evaluate("() => document.activeElement && document.activeElement.blur()")
    page.keyboard.press("Control+z")
    page.wait_for_function(f"(k) => ({ST}._edit.info.edits || 0) === k", arg=e0, timeout=60000)
    ok("jobs: undo take", True, f"edits back to {e0}")


def fixall_checks(page, kind, a, ok, cx, cy):
    """Fix all: started from the queue's bar, the review list when it ends, a row centres its residue (and its proposal is
    drawn), Accept one (one edit; Ctrl+Z back), Accept all improved (one edit each; undone), Keep as is on a queue row."""
    set_mode(page, "fix")
    e0 = page.evaluate(f"() => {ST}._edit.info.edits || 0")
    n0 = page.evaluate(f"() => (({ST}._ex.queue() || {{}}).to_fix || []).length")
    page.click("#exfa")
    page.wait_for_function(f"() => {{ const f = {ST}._ex.fixall(); return f && f.state === 'done'; }}", timeout=600000)
    page.wait_for_timeout(800)
    F = page.evaluate(f"() => {ST}._ex.fixall()")
    shown = page.evaluate("() => [!document.querySelector('#exfaw').hidden, document.querySelector('#exq').hidden, document.querySelectorAll('#exfaw .ex-fai').length]")
    imp = [it for it in F["items"] if it["state"] == "improved"]
    ok("fix all: review", shown[0] and shown[1] and shown[2] == len(F["items"]) and F["n"] >= 1 and imp,
       f"{F['n']} residues of {n0} listed, {len(F['items'])} items, {F['counts']}, review shown {shown}, {F['seconds']} s on {F['device']}")
    if a.shots:
        os.makedirs(a.shots, exist_ok=True)
        page.screenshot(path=os.path.join(a.shots, f"fixall_review_{kind}.png"))
    if not imp:
        return
    it = imp[0]
    page.click(f"#exfaw .ex-fai[data-fai='{it['id']}'] .t")
    page.wait_for_timeout(1500)
    ti = page.evaluate(f"() => {ST}._traceOf({ST}._sel)")
    ok("fix all: row -> residue", ti == it["r"], f"{it['key']}: chosen {ti}, item residue {it['r']}")
    if a.shots:
        page.screenshot(path=os.path.join(a.shots, f"fixall_item_{kind}.png"))
    page.click(f"#exfaw [data-faa='{it['id']}']")
    page.wait_for_function(f"(e) => ({ST}._edit.info.edits || 0) === e + 1", arg=e0, timeout=60000)
    page.wait_for_timeout(1200)
    st = page.evaluate(f"(i) => {ST}._ex.fixall().items.find(x => x.id === i).state", it["id"])
    ok("fix all: accept one", st == "accepted", f"{it['key']} {it.get('fix')}: {st}")
    page.keyboard.press("Control+z")
    page.wait_for_function(f"(e) => ({ST}._edit.info.edits || 0) === e", arg=e0, timeout=60000)
    page.wait_for_timeout(800)
    # the undone item stays accepted in the list; a new run is the way to try it again: accept all the others
    left = [x for x in imp if x["id"] != it["id"]]
    if left:
        page.click("#exfaall")
        page.wait_for_function(f"(e) => ({ST}._edit.info.edits || 0) > e", arg=e0, timeout=120000)
        page.wait_for_timeout(1500)
        e1 = page.evaluate(f"() => {ST}._edit.info.edits || 0")
        F2 = page.evaluate(f"() => {ST}._ex.fixall()")
        acc = sum(1 for x in F2["items"] if x["state"] == "accepted") - 1          # (the first one, undone, stays marked)
        ok("fix all: accept all improved", e1 - e0 == acc and acc >= 1, f"{e1 - e0} edits for {acc} accepted of {len(left)} improved; {F2['counts']}")
        while page.evaluate(f"() => {ST}._edit.info.edits || 0") > e0:
            k = page.evaluate(f"() => {ST}._edit.info.edits || 0")
            page.keyboard.press("Control+z")
            page.wait_for_function(f"(k) => ({ST}._edit.info.edits || 0) < k", arg=k, timeout=60000)
    page.click("#exfaclose")
    page.wait_for_timeout(1500)
    rows = page.evaluate("() => [...document.querySelectorAll('#exq .ex-qi')].map(b => +b.dataset.r)")
    if not rows:
        ok("keep as is", False, "no queue row")
        return
    page.click(f"#exq .ex-qi[data-r='{rows[0]}'] .t")
    page.wait_for_selector(f"#exq .ex-qi[data-r='{rows[0]}'] [data-exkeep]", timeout=20000)
    page.click(f"#exq .ex-qi[data-r='{rows[0]}'] [data-exkeep]")
    page.wait_for_function(f"(r) => (({ST}._ex.queue() || {{}}).keep_as_is || []).length === 1", arg=rows[0], timeout=30000)
    page.wait_for_timeout(800)
    badge = page.evaluate(f"(r) => {{ const b = document.querySelector(`#exq .ex-qi[data-r='${{r}}'] .kept`); return b ? b.textContent : ''; }}", rows[0])
    set_mode(page, "deposit")
    page.wait_for_timeout(1200)
    dep = page.evaluate("() => document.querySelector('#exdck').textContent")
    ok("keep as is", "kept as is" in badge and "Intended outliers" in dep, f"row '{badge}', deposition lists it: {'Intended outliers' in dep}")
    set_mode(page, "fix")
    page.wait_for_timeout(600)
    page.click(f"#exq .ex-qi[data-r='{rows[0]}'] .t")
    page.wait_for_selector(f"#exq .ex-qi[data-r='{rows[0]}'] [data-exkeep][data-on='0']", timeout=20000)
    page.click(f"#exq .ex-qi[data-r='{rows[0]}'] [data-exkeep]")
    page.wait_for_function(f"() => !(({ST}._ex.queue() || {{}}).keep_as_is || []).length", timeout=30000)
    ok("keep as is: mark off", True, "")


# every editor request recorded (window.__ops: op names in order) and, per op, a delay before it is sent (ms): a request
# made to stay busy on purpose
OPS_HOOK = """(delay) => { if (!window.__f0) { window.__f0 = window.fetch; window.__ops = [];
    window.fetch = async (u, o) => { let op = null;
      try { const b = o && typeof o.body === 'string' && /modelzone\\/op/.test(String(u)) ? JSON.parse(o.body) : null; op = b && b.op; } catch (e) { /* not JSON */ }
      if (op) { window.__ops.push(op); const d = (window.__delay || {})[op]; if (d) await new Promise(r => setTimeout(r, d)); }
      return window.__f0(u, o); }; }
  window.__delay = Object.assign({}, delay || {}); }"""
# the zone's atoms on screen (client px: [atom, x, y, residue]) and points on residues outside it, > 28 px from every zone
# atom, that a plain click picks by the residue id target ([x, y, residue]; the nearest to the zone first - its neighbours
# drawn in sticks, where a mis-click lands): the clicks refused while the zone is live
ZONE_GEOM = f"""() => {{ const ov = {ST}._overlay, L = {ST}._edit.live, T = ov.trace, r = document.querySelector('#mrv3 canvas').getBoundingClientRect();
    const inView = p => isFinite(p.x) && p.x > 40 && p.y > 40 && p.x < r.width - 40 && p.y < r.height - 40;
    const zone = [], near = [], zres = new Set(L ? L.residues : []);      // (near: every moving atom, its riding H too)
    if (L) for (const a of L.atoms) {{ const p = ov.screenOf(a); if (!isFinite(p.x)) continue; near.push([p.x + r.left, p.y + r.top]);
      if (inView(p) && T.element[a] !== 'H') zone.push([a, p.x + r.left, p.y + r.top, T.res[a]]); }}
    const cand = [], out = [], seen = new Set();
    for (let a = 0; a < T.n_atoms; a++) {{
      if (zres.has(T.res[a]) || (L && L.atomSet.has(a))) continue;
      const p = ov.screenOf(a); if (!inView(p)) continue;
      for (const [dx, dy] of [[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [2, 2], [-2, -2]]) {{
        const X = Math.round(p.x + r.left) + dx, Y = Math.round(p.y + r.top) + dy, q = ov.pickAt(X, Y);
        if (q < 0 || zres.has(q)) continue;
        const dz = Math.min(...near.map(z => Math.hypot(z[0] - X, z[1] - Y)), 1e9); if (dz < 28) continue;
        cand.push([dz, X, Y, q]); break; }}
    }}
    cand.sort((u, v) => u[0] - v[0]);
    for (const [, X, Y, q] of cand) {{ if (seen.has(q)) continue; seen.add(q); out.push([X, Y, q]); if (out.length === 8) break; }}
    return {{zone, outside: out, centre: [r.left + r.width / 2, r.top + r.height / 2]}}; }}"""
SNAP = f"""() => {{ const L = {ST}._edit.live; return {{sel: {ST}._sel, live: L ? L._mark || 0 : -1, res: L ? L.residues.join(',') : '',
    range: ({ST}._edit.range_ || []).join(','), ops: window.__ops.slice(), edits: {ST}._edit.info.edits || 0,
    msg: document.querySelector('#mzmsg').textContent}}; }}"""
QUIET = ("live_frame", "stats", "contacts_near", "atom_info", "sequence", "numbers", "effect", "queue", "problems", "rotamers", "ncs", "restraints")


def click_checks(page, kind, a, ok, cx, cy):
    """While a zone refines: clicks on atoms outside it (plain, Shift, double, middle, Ctrl, Ctrl-drag) change nothing - the
    chosen residue, the zone, no request but the frames - and the line says why; R with the pointer outside does not refine
    there; a click on a zone atom chooses it; a Ctrl-drag on a zone atom pulls it every time (one after another as the
    model moves, while another request is busy, Ctrl+click as macOS sends it - the right button with Ctrl -, and right
    after Refine started from a Ctrl-drag); after Esc a click picks anywhere again."""
    page.evaluate(OPS_HOOK, {})
    set_mode(page, "fix")
    e0 = page.evaluate(f"() => {ST}._edit.info.edits || 0")
    ntr = page.evaluate(f"() => {ST}._overlay.trace.residues.key.length")
    page.evaluate(f"(i) => {ST}._choose(i)", ntr // 2)
    page.wait_for_timeout(800)
    ti = page.evaluate(f"() => {ST}._traceOf({ST}._sel)")

    def zone_live(mark):
        page.evaluate(f"(t) => {ST}._edit.refineResidues([t - 1, t, t + 1])", ti)
        page.wait_for_function(f"() => {ST}._edit.live && {ST}._edit.live.phase === 'settled'", timeout=60000)
        page.evaluate(f"(m) => {{ {ST}._edit.live._mark = m; }}", mark)
        page.wait_for_timeout(600)
        return page.evaluate(ZONE_GEOM)

    G = zone_live(1)
    ok("clicks: setup", len(G["zone"]) >= 6 and len(G["outside"]) >= 2, f"{len(G['zone'])} zone atoms on screen, {len(G['outside'])} outside points")
    if len(G["zone"]) < 6 or len(G["outside"]) < 2:
        return

    def same(s0, what):
        s1 = page.evaluate(SNAP)
        new = [o for o in s1["ops"][len(s0["ops"]):] if o not in QUIET]
        good = s1["sel"] == s0["sel"] and s1["live"] == s0["live"] and s1["res"] == s0["res"] and s1["range"] == s0["range"] and s1["edits"] == s0["edits"] and not new
        return good, (f"{what}: chosen {s0['sel']} -> {s1['sel']}, zone {'same' if s1['res'] == s0['res'] else s1['res']}, live mark {s0['live']} -> {s1['live']}, "
                      f"edits {s0['edits']} -> {s1['edits']}, requests {new}, '{s1['msg'][:100]}'")

    # ---------------------------------------------------------------- outside the zone: nothing happens, the line says why
    for x, y, q in G["outside"][:2]:
        for what in ("click", "shift+click", "double-click", "middle-click", "ctrl+click", "ctrl+drag"):
            s0 = page.evaluate(SNAP)
            page.mouse.move(x, y)
            page.wait_for_timeout(120)
            if what == "click":
                page.mouse.click(x, y)
            elif what == "shift+click":
                page.keyboard.down("Shift")
                page.mouse.click(x, y)
                page.keyboard.up("Shift")
            elif what == "double-click":
                page.mouse.dblclick(x, y)
            elif what == "middle-click":
                page.mouse.click(x, y, button="middle")
            else:
                page.keyboard.down("Control")
                page.mouse.down()
                if what == "ctrl+drag":
                    page.mouse.move(x + 30, y + 10, steps=6)
                page.mouse.up()
                page.keyboard.up("Control")
            page.wait_for_timeout(900)
            good, info = same(s0, what)
            said = "outside the refining zone" in page.evaluate("() => document.querySelector('#mzmsg').textContent")
            ok(f"outside {what}", good and said, f"residue {q}: {info}")
            page.evaluate("() => { document.querySelector('#mzmsg').textContent = ''; }")
    # ---------------------------------------------------------------- inside: a click chooses the zone's residue
    G = page.evaluate(ZONE_GEOM)
    s0 = page.evaluate(SNAP)
    cur = page.evaluate(f"() => {ST}._traceOf({ST}._sel)")
    tgt = next((z for z in G["zone"] if z[3] != cur), None)
    if tgt:
        page.mouse.click(tgt[1], tgt[2])
        page.wait_for_timeout(800)
        now = page.evaluate(f"() => {ST}._traceOf({ST}._sel)")
        s1 = page.evaluate(SNAP)
        ok("inside click", now == tgt[3] and s1["live"] == 1 and s1["res"] == s0["res"], f"atom {tgt[0]} of residue {tgt[3]}: chosen {cur} -> {now}, live mark {s1['live']}")
        page.evaluate(f"(i) => {ST}._choose(i)", s0["sel"])     # (back on the middle residue, the view on it)
        page.wait_for_timeout(600)

    # ---------------------------------------------------------------- pulls: every Ctrl-drag on a zone atom grabs it
    def grabs():
        return page.evaluate("() => window.__ops.filter(o => o === 'live_grab').length")

    def grabs_after(g0, n, s=15):                       # the grabs once n more came (or s seconds went by)
        try:
            page.wait_for_function("([g, n]) => window.__ops.filter(o => o === 'live_grab').length >= g + n", arg=[g0, n], timeout=s * 1000)
        except Exception:                               # noqa: BLE001 - counted below
            pass
        page.wait_for_timeout(300)                      # (one too many would show here)
        return grabs()

    def pull(button="left", hold=350, k=None):
        G = page.evaluate(ZONE_GEOM)
        z = G["zone"][len(G["zone"]) // 2 if k is None else k]
        x, y = z[1], z[2]
        page.mouse.move(x, y)
        page.keyboard.down("Control")
        page.mouse.down(button=button)
        page.mouse.move(x + 35, y + 12, steps=6)
        page.wait_for_timeout(hold)
        page.mouse.up(button=button)
        page.keyboard.up("Control")

    N = 6
    g0 = grabs()
    said = []                                           # (each pull's grab count and message: shown if one is missing)
    for k in range(N):                                  # one after another: the model still moving from the last release
        pull(k=k)
        said.append((k, grabs() - g0, page.evaluate("() => (document.querySelector('#mzmsg') || {}).textContent || ''")[:80]))
        page.wait_for_timeout(120)
    g1 = grabs_after(g0, N)                             # (a fixed 1.5 s saw 5 of 6 on a loaded machine)
    s1 = page.evaluate(SNAP)
    ok(f"pull x{N}, moving", g1 - g0 == N and s1["live"] == 1, f"{g1 - g0} grabs of {N} Ctrl-drags, live mark {s1['live']}; '{s1['msg'][:100]}'"
       + ("" if g1 - g0 == N else f"; each pull: {said}"))
    # another request busy (a pin held back 1.5 s): the pull waits for it, then grabs
    page.evaluate(OPS_HOOK, {"pin": 1500})
    G = page.evaluate(ZONE_GEOM)
    z = G["zone"][0]
    page.mouse.move(z[1], z[2])
    page.keyboard.down("Control")
    page.keyboard.down("Shift")
    page.mouse.click(z[1], z[2])                        # Ctrl+Shift-click: pin (its request held back)
    page.keyboard.up("Shift")
    page.keyboard.up("Control")
    page.wait_for_timeout(100)
    busy = page.evaluate(f"() => {ST}._edit.busy")
    g0 = grabs()
    pull(k=len(G["zone"]) - 1)
    g1 = grabs_after(g0, 1)
    ok("pull while busy", busy and g1 - g0 == 1, f"editor busy {busy}, {g1 - g0} grabs; '{page.evaluate(SNAP)['msg'][:100]}'")
    page.evaluate(OPS_HOOK, {})
    page.evaluate(f"() => {ST}._edit.call('unpin_all')")
    # macOS: Ctrl+click comes as the right button with ctrlKey (what opens the context menu there): a pull too
    page.evaluate(f"() => {{ {ST}._edit.macCtrlClick = true; }}")
    d0, g0 = page.evaluate(CAM)["dist"], grabs()
    pull(button="right")
    g1 = grabs_after(g0, 1)
    d1 = page.evaluate(CAM)["dist"]
    ok("pull: mac ctrl+click", g1 - g0 == 1 and abs(d1 - d0) < 1e-9, f"{g1 - g0} grabs, camera distance {d0:.4f} -> {d1:.4f}; '{page.evaluate(SNAP)['msg'][:100]}'")
    page.evaluate(f"() => {{ {ST}._edit.macCtrlClick = false; }}")
    # ---------------------------------------------------------------- R with the pointer outside: not refined there
    G = page.evaluate(ZONE_GEOM)
    far = [p for p in G["outside"] if abs(p[0] - G["centre"][0]) + abs(p[1] - G["centre"][1]) > 80]
    if far:
        x, y, q = far[0]
        page.mouse.move(x, y)
        page.wait_for_timeout(300)
        s0 = page.evaluate(SNAP)
        page.evaluate("""() => { const m = document.querySelector('#mzmsg'); window._said = ''; window._saidBy = new MutationObserver(() => {
          window._said += m.textContent + '\\n'; }); window._saidBy.observe(m, { childList: true, characterData: true, subtree: true }); }""")
        page.keyboard.press("r")
        page.wait_for_timeout(1500)
        good, info = same(s0, "r")              # (every message since: on a slow computer the refinement's own follows)
        said = "outside the refining zone" in page.evaluate("() => { window._saidBy.disconnect(); return window._said; }")
        ok("R, pointer outside", good and said, f"residue {q}: {info}")
        # a residue outside chosen as a list does (the farthest first): R with the pointer on it keeps the zone (Keep and go on)
        # and refines there - an explicit choice
        for x, y, q in reversed(G["outside"]):
            i = page.evaluate(f"(q) => {{ for (let i = 0; i < 20000; i++) if ({ST}._traceOf(i) === q) return i; return -1; }}", q)
            if i < 0:
                continue
            page.evaluate(f"(i) => {ST}._choose(i)", i)
            page.wait_for_timeout(1200)
            pt = page.evaluate(f"""(q) => {{ const ov = {ST}._overlay, r = document.querySelector('#mrv3 canvas').getBoundingClientRect(), p = ov.residueScreen(q); if (!p) return null;
                for (const [dx, dy] of [[0, 0], [2, 0], [-2, 0], [0, 2], [0, -2], [4, 4], [-4, -4], [6, 0], [-6, 0], [0, 6], [0, -6]])
                  if (ov.pickAt(p.x + r.left + dx, p.y + r.top + dy) === q && !ov.atomNear(p.x + r.left + dx, p.y + r.top + dy, 16, ov.pickLimited)) return [p.x + r.left + dx, p.y + r.top + dy];
                return null; }}""", q)
            if not pt:
                continue
            page.mouse.move(*pt)
            page.wait_for_timeout(300)
            page.keyboard.press("r")
            page.wait_for_function(f"() => {ST}._edit.live && !{ST}._edit.live._mark && !{ST}._edit.busy", timeout=60000)
            res = page.evaluate(f"() => {ST}._edit.live.residues")
            ok("R, chosen outside", q in res, f"residue {q} chosen as a list does: the new zone {res[:12]}")
            page.evaluate(f"() => {{ {ST}._edit.live._mark = 1; }}")
            break
        else:
            ok("R, chosen outside", False, "no residue outside the zone to choose and point at")
    # ---------------------------------------------------------------- Esc: the zone gone, then Refine from a Ctrl-drag (held back)
    page.keyboard.press("Escape")
    page.wait_for_function(f"() => !{ST}._edit.live && !{ST}._edit.busy", timeout=30000)
    while page.evaluate(f"() => {ST}._edit.info.edits || 0") > e0:      # (R kept the first zone: Keep and go on)
        k = page.evaluate(f"() => {ST}._edit.info.edits || 0")
        page.keyboard.press("Control+z")
        page.wait_for_function(f"(k) => ({ST}._edit.info.edits || 0) < k && !{ST}._edit.busy", arg=k, timeout=60000)
    page.evaluate(f"(t) => {ST}._choose(t)", ntr // 2)
    page.wait_for_timeout(1000)
    at = page.evaluate(f"""() => {{ const ov = {ST}._overlay, T = ov.trace, t = {ST}._traceOf({ST}._sel), r = document.querySelector('#mrv3 canvas').getBoundingClientRect();
        for (let a = 0; a < T.n_atoms; a++) {{ if (T.res[a] !== t || T.element[a] === 'H') continue; const p = ov.screenOf(a);
          if (isFinite(p.x) && ov.atomNear(p.x + r.left, p.y + r.top, 6)) return [p.x + r.left, p.y + r.top]; }} return null; }}""")
    if at:
        page.evaluate(OPS_HOOK, {"live_start": 1500})
        g0 = grabs()
        x, y = at
        for hold in (150, 2500):                        # the second Ctrl-drag (held) while the first one's Refine is starting
            page.mouse.move(x, y)
            page.keyboard.down("Control")
            page.mouse.down()
            page.mouse.move(x + 30, y + 8, steps=4)
            page.wait_for_timeout(hold)
            page.mouse.up()
            page.keyboard.up("Control")
            page.wait_for_timeout(60)
        g1 = grabs_after(g0, 2)
        starts = page.evaluate("() => window.__ops.filter(o => o === 'live_start').length")
        ok("pull right after start", g1 - g0 == 2, f"{g1 - g0} grabs of 2 Ctrl-drags ({starts} refinements started); '{page.evaluate(SNAP)['msg'][:100]}'")
        page.evaluate(OPS_HOOK, {})
        page.keyboard.press("Escape")
        page.wait_for_function(f"() => !{ST}._edit.live && !{ST}._edit.busy", timeout=30000)
    # ---------------------------------------------------------------- no zone: a click picks any residue again
    page.wait_for_timeout(800)
    G = page.evaluate(ZONE_GEOM)
    if G["outside"]:
        x, y, q = G["outside"][0]
        page.mouse.click(x, y)
        page.wait_for_timeout(800)
        now = page.evaluate(f"() => {ST}._traceOf({ST}._sel)")
        ok("no zone: click picks", now == q, f"residue {q} under the pointer, chosen {now}")
    while page.evaluate(f"() => {ST}._edit.info.edits || 0") > e0:
        k = page.evaluate(f"() => {ST}._edit.info.edits || 0")
        page.keyboard.press("Control+z")
        page.wait_for_function(f"(k) => ({ST}._edit.info.edits || 0) < k && !{ST}._edit.busy", arg=k, timeout=60000)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--job", required=True, help="a finished RefineModel job (its number)")
    ap.add_argument("--browsers", nargs="*", default=["chromium", "firefox"])
    ap.add_argument("--angle", default="swiftshader", help="Chromium's ANGLE back end: swiftshader (software, the default), "
                    "vulkan or gl-egl (the GPU: NVIDIA's mipmaps differ from software renderers', see volume.js occMips)")
    ap.add_argument("--size", default="1440x900")
    ap.add_argument("--shots", default="")
    ap.add_argument("--chromium", default="", help="a chromium binary (default: playwright's own)")
    ap.add_argument("--upload-map", default="", help="--only maps: a map file sent with the Maps panel's Upload… (else + Blurred is the third map)")
    ap.add_argument("--only", default="", choices=["", "maps", "glycans", "flex", "select", "rebuild", "swing", "ss", "waters", "chainend", "jobs", "fixall",
                                                     "numbers", "clicks"])
    ap.add_argument("--ss", default="A:14", help="--only ss: the cysteine (chain:number) whose disulfide is not formed")
    ap.add_argument("--root", default="A:234", help="--only glycans: the glycan's root residue (chain:number) without its sugars")
    a = ap.parse_args(argv)
    from celeris import webauth
    webauth.script_auth(a.url)
    from playwright.sync_api import sync_playwright
    bad = 0
    with sync_playwright() as pw:
        for kind in a.browsers:
            res = []
            try:
                run(pw, kind, a, res)
            except Exception as e:          # noqa: BLE001 - reported
                import traceback                # (where: the line of this script that waited)
                at = [f"{f.name}:{f.lineno}" for f in traceback.extract_tb(e.__traceback__) if f.filename == __file__][1:]
                res.append(("run", False, f"{type(e).__name__} at {' > '.join(at)}: {str(e)[:300]}"))
            for name, good, info in res:
                print(f"{'ok  ' if good else 'FAIL'} {kind:9s} {name:16s} {info}", flush=True)
                bad += not good
    print(f"{bad} check(s) failed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
