# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""API regression tests. CPU only, no data, seconds.

    CELERIS_DEVICE=cpu pytest -q tests/test_api_sweep_fixes_1.py
"""
import pytest
import sys
import os
import types

import numpy as np


def test_class_averages_cs_keeps_the_whole_absolute_path(tmp_path, monkeypatch):
    """cli._write_cs_classes sized blob/path from the (relative) output folder: the absolute path was cut short."""
    from celeris import cli
    monkeypatch.chdir(tmp_path)
    os.makedirs("r")
    cli._write_cs_classes("r", types.SimpleNamespace(est_res=8.0), np.zeros((2, 8, 8), np.float32), 2.0)
    ca = np.load(os.path.join("r", "class_averages.cs"))
    assert ca["blob/path"][0].decode() == str(tmp_path / "r" / "class_averages.mrc")


def test_directional_fsc_null_draws_on_device_tensors(monkeypatch):
    """write_directional_fsc took the box by np.asarray(half1): a GPU tensor raises there (meta stands in for one)."""
    import torch
    from celeris import diagnostics as dg
    monkeypatch.setattr(dg, "directional_fsc_3d", lambda *a, **k: {"status": "not measured"})
    monkeypatch.setattr(dg, "isotropic_null", lambda d, mask, nd, device=None: {"draws": nd})
    monkeypatch.setattr(dg, "write_directional", lambda out, d, *a: d)
    h = torch.zeros(8, 8, 8, device="meta")
    assert dg.write_directional_fsc("x", h, h, 1.0, null_draws=3)["noise_null"] == {"draws": 3}


def test_suggest_box_above_the_nice_sizes():
    """picking.NICE ends at 1024 px: a larger box raised StopIteration; now the even size (tm2d_search's rule)."""
    from celeris import picking as pk
    assert pk.suggest_box(320, 1.0) == 320 and pk.suggest_box(795, 0.65) == 1224 and pk.suggest_box(666, 0.65) == 1026


def test_render_page_size_gives_the_exact_image_size():
    """render() set the scale from the width alone: 1600 x 3001 came back 3000 high (and raised), 16 x 8192 1200 high.
    The page rounds css x scale (Math.round); square sizes keep the page size and scale they had."""
    import math
    import random
    from celeris.render import CSS_MAX, css_size
    rng = random.Random(0)
    sizes = [(1600, 3001), (3001, 2000), (16, 8192), (8192, 100), (8192, 16)]
    sizes += [(rng.randint(16, 8192), rng.randint(16, 8192)) for _ in range(2000)]
    for w, h in sizes:
        cw, ch, s = css_size(w, h, max(1.0, max(w, h) / CSS_MAX))
        assert cw >= 16 and ch >= 16 and (math.floor(cw * s + 0.5), math.floor(ch * s + 0.5)) == (w, h), (w, h)
    assert css_size(1600, 1600, 1600 / CSS_MAX) == (1200, 1200, 1600 / 1200)
    assert css_size(4000, 3000, 4000 / CSS_MAX) == (1200, 900, 4000 / 1200)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no Unix groups")
def test_share_with_group_never_opens_the_password_files(tmp_path, monkeypatch):
    """share_with_group made users.json / logins.json group-readable during its walk (0600 only after it) and left a
    handover's aside copy group-readable for good."""
    import grp
    import stat
    from celeris import users
    root = tmp_path / "p"
    files = [root / ".celeris" / "users.json", root / ".celeris" / "logins.json",
             root / ".celeris.before-handover-x" / "users.json"]
    for f in files:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("{}", encoding="utf-8")
        f.chmod(0o600)
    (root / "a.txt").write_text("x", encoding="utf-8")
    (root / "a.txt").chmod(0o600)
    given, chmod = [], os.chmod
    monkeypatch.setattr(os, "chmod", lambda p, m, *a, **k: (given.append((str(p), m)), chmod(p, m, *a, **k))[1])
    users.share_with_group(str(root), grp.getgrgid(os.getgid()).gr_name, log=lambda *a: None)
    assert not [(p, oct(m)) for p, m in given if os.path.basename(p) in ("users.json", "logins.json") and m & 0o077]
    assert all(stat.S_IMODE(f.stat().st_mode) == 0o600 for f in files)
    assert stat.S_IMODE((root / "a.txt").stat().st_mode) == 0o660


def test_generated_password_waits_for_the_dashboard_writing_it(tmp_path, monkeypatch):
    """Two dashboards starting at once: the second found the file made (O_EXCL) but not yet written and refused to
    start ("empty or short: remove the file"); it now reads again for a moment."""
    import threading
    import time
    from celeris import webauth
    p = tmp_path / "dashboard" / "password"
    monkeypatch.setattr(webauth, "password_path", lambda: str(p))
    p.parent.mkdir(mode=0o700)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)             # (made by the other one, still empty)

    def write():
        time.sleep(0.3)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("abcde-fghij-klmno-pqrst\n")
    th = threading.Thread(target=write)
    th.start()
    try:
        assert webauth.generated(create=False) == "abcde-fghij-klmno-pqrst"
    finally:
        th.join()


def test_place_scene_page_size_gives_the_exact_image_size():
    """placerender.Scene._size had render()'s width-only scale: 1201 x 1225 came out 1226 high."""
    import math
    from celeris.placerender import Scene
    for w, h in [(1201, 1225), (1600, 3001), (3001, 2000), (1600, None)]:
        cw, ch, s = Scene._size(w, h, None)
        assert (math.floor(cw * s + 0.5), math.floor(ch * s + 0.5)) == (w, h or round(w * 0.75)), (w, h)
