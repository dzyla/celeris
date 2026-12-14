# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Exemplar from the New job list in a real browser: New job -> Atomic models -> Exemplar · open a model and a map, the
model and the map typed (a project model file / PDB id, a map file / EMDB id / a map job), Open in Exemplar - then the
page follows the jobs it made (Import a map, Refine model in map with score only) and opens Exemplar (#NNN/exemplar-full)
on the model. Fails (exit 1) on a JavaScript error, the card missing, a step failing, or Exemplar not opening with the
model drawn and its fix queue loaded within --timeout. Prints the times from the click (s): the jobs made, the scoring
job finished, Exemplar's frame, the model drawn, the fix queue.

    python scripts/exemplar_open_check.py --url http://127.0.0.1:8765 --model models/6cvm.cif --map /data/emd_7770.map
        --resolution 1.9 [--map-job 3] [--gl gpu] [--shots DIR] [--chromium PATH] [--timeout 300] [--out result.json]

Needs python playwright and a dashboard serving the project (celeris-web --project ROOT)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="", help="a model file (project-relative or absolute) or a PDB id; empty: none")
    ap.add_argument("--map", default="", help="a map file or an EMDB id (an Import a map job)")
    ap.add_argument("--map-job", default="", help="a map job of the project instead (its number)")
    ap.add_argument("--calc", action="store_true", help="no map: a map calculated from the model")
    ap.add_argument("--resolution", type=float, default=0.0)
    ap.add_argument("--gl", default="swiftshader", choices=("swiftshader", "gpu"))
    ap.add_argument("--chromium", default=os.environ.get("CELERIS_CHROMIUM", ""))
    ap.add_argument("--size", default="1600x1000")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--shots", default="")
    ap.add_argument("--case", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    from playwright.sync_api import sync_playwright
    w, h = (int(v) for v in a.size.split("x"))
    args, env = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"], None
    if a.gl == "gpu":
        args = ["--use-angle=gl", "--ignore-gpu-blocklist", "--enable-gpu"]
        env = dict(os.environ, GALLIUM_DRIVER=os.environ.get("GALLIUM_DRIVER", "d3d12"))
        if os.path.isdir("/usr/lib/wsl/lib"):
            env["LD_LIBRARY_PATH"] = "/usr/lib/wsl/lib" + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    probs, marks, errs = [], {}, []
    with sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=a.chromium or None, args=args, env=env)
        ctx = b.new_context(viewport=dict(width=w, height=h))
        try:
            from celeris.terms import browser_seen
            ctx.add_init_script(browser_seen())
        except Exception:                            # noqa: BLE001
            pass
        page = ctx.new_page()
        page.on("pageerror", lambda e: errs.append(str(e)))
        page.goto(f"{a.url}/project", wait_until="domcontentloaded")
        page.wait_for_selector("#newjob", timeout=60000)
        page.wait_for_function("() => typeof types !== 'undefined' && Object.keys(types).length > 5", timeout=60000)
        page.click("#newjob")
        try:
            page.wait_for_selector(".jt.exo-card", timeout=20000)
        except Exception:                            # noqa: BLE001
            probs.append("the New job list has no Exemplar card")
        if not probs:
            if a.shots:
                os.makedirs(a.shots, exist_ok=True)
                page.locator('.jtg[data-group="Atomic models"]').screenshot(path=os.path.join(a.shots, "open_card.png"))
            page.click(".jt.exo-card")
            page.wait_for_selector("#exo-go", timeout=20000)
            page.wait_for_function("() => document.querySelector('#exo-mapsel option') && !/reading/.test(document.querySelector('#exo-mapsel').textContent)", timeout=30000)
            if a.model:
                page.fill("#exo-model", a.model)
                page.dispatch_event("#exo-model", "input")
            if a.map_job:
                page.select_option("#exo-mapsel", str(int(a.map_job)))
            elif a.calc:
                page.select_option("#exo-mapsel", "calc")
            elif a.map:
                page.select_option("#exo-mapsel", "file")
                page.fill("#exo-map", a.map)
            if a.resolution:
                page.fill("#exo-res", str(a.resolution))
            if a.shots:
                page.screenshot(path=os.path.join(a.shots, "open_form.png"))
            t0 = time.time()
            page.click("#exo-go")
            try:
                page.wait_for_selector("#exo-steps li", timeout=60000)
                marks["jobs_made"] = round(time.time() - t0, 2)
            except Exception:                        # noqa: BLE001
                err = page.evaluate("() => (document.querySelector('#exo-err') || {}).textContent || ''")
                probs.append(f"no jobs were made: {err}")
            if not probs:
                st = "document.querySelector('#stage')"
                deadline = t0 + a.timeout
                while time.time() < deadline:
                    err = page.evaluate("() => (document.querySelector('#exo-err') || {}).textContent || ''")
                    if err:
                        probs.append(f"a step failed: {err}")
                        break
                    if "frame" not in marks and page.evaluate("() => !!document.querySelector('.exm')"):
                        marks["frame"] = round(time.time() - t0, 2)
                    if "frame" in marks and "trace" not in marks and page.evaluate(f"() => {{ const s = {st}; return !!(s && s._overlay && s._overlay.trace); }}"):
                        marks["trace"] = round(time.time() - t0, 2)
                    if "trace" in marks and page.evaluate(f"() => {{ const s = {st}; try {{ return !!(s && s._ex && s._ex.queue()); }} catch (e) {{ return false; }} }}"):
                        marks["queue"] = round(time.time() - t0, 2)
                        break
                    page.wait_for_timeout(100)
                else:
                    probs.append(f"Exemplar did not open within {a.timeout:.0f} s: marks {marks}")
                if "queue" in marks:
                    marks["hash"] = page.evaluate("() => location.hash")
                    if a.shots:
                        page.wait_for_timeout(1500)
                        page.screenshot(path=os.path.join(a.shots, "open_exemplar.png"))
        b.close()
    probs += [f"JavaScript error: {e}" for e in errs[:5]]
    print(json.dumps(dict(marks=marks, problems=probs), indent=1))
    if a.out:
        from public_record import public_arguments
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(dict(arguments=public_arguments(a, case=a.case or None), marks=marks, problems=probs), f, indent=1)
    return 1 if probs else 0


if __name__ == "__main__":
    raise SystemExit(main())
