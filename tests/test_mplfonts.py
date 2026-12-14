# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""mplfonts.localize: matplotlib's fonts on a network file system are read from local copies (FreeType reads a font
file in many small pieces: 17.7 s vs 0.27 s for 200 strings on BeeGFS). Same files, so the same text metrics."""
import os
import tempfile

import matplotlib

matplotlib.use("Agg")


def test_localize_copies_fonts_and_keeps_metrics(tmp_path, monkeypatch):
    from matplotlib import font_manager as fm
    from matplotlib.textpath import TextToPath
    from celeris import mplfonts
    saved = list(fm.fontManager.ttflist)
    prop = fm.FontProperties(family="DejaVu Sans", size=9)
    before = fm.findfont(prop)
    w0 = TextToPath().get_text_width_height_descent("Motion correction & CTF 002", prop, ismath=False)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    try:
        assert mplfonts.localize(force=True) > 0
        after = fm.findfont(prop)
        assert after != before and after.startswith(str(tmp_path)) and os.path.getsize(after) == os.path.getsize(before)
        assert os.path.basename(after).endswith(os.path.basename(before))
        w1 = TextToPath().get_text_width_height_descent("Motion correction & CTF 002", prop, ismath=False)
        assert w1 == w0
        import matplotlib.pyplot as plt
        f = plt.figure(figsize=(2, 1))
        f.text(0.1, 0.5, "Å 0.143", weight="bold")
        f.savefig(tmp_path / "x.png")
        f.savefig(tmp_path / "x.pdf")
        plt.close(f)
        n = len(os.listdir(next(tmp_path.glob("celeris-fonts-*"))))
        assert mplfonts.localize(force=True) == 0 and len(os.listdir(next(tmp_path.glob("celeris-fonts-*")))) == n
    finally:                                            # (the copies go with tmp_path: the other tests read the originals)
        fm.fontManager.ttflist[:] = saved
        type(fm.fontManager)._findfont_cached.cache_clear()
        fm._get_font.cache_clear()
    assert fm.findfont(prop) == before


def test_localize_leaves_a_local_install_alone(monkeypatch):
    from matplotlib import font_manager as fm
    from celeris import fsinfo, mplfonts
    monkeypatch.setattr(fsinfo, "on_network", lambda p: False)
    monkeypatch.setattr(mplfonts, "_done", False)
    before = [e.fname for e in fm.fontManager.ttflist]
    assert mplfonts.localize() == 0
    assert [e.fname for e in fm.fontManager.ttflist] == before


def test_folder_refuses_a_shared_or_linked_one(tmp_path, monkeypatch):
    """The copies' folder has a predictable name in the shared temp directory: one another user could have made (a
    wider mode, or a link to elsewhere) is not used."""
    from celeris import mplfonts
    if not hasattr(os, "getuid"):
        return
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    d = tmp_path / f"celeris-fonts-{os.getuid()}"
    assert mplfonts._folder() == str(d) and (os.stat(d).st_mode & 0o077) == 0
    os.chmod(d, 0o777)
    assert mplfonts._folder() is None
    os.rmdir(d)
    (tmp_path / "elsewhere").mkdir(mode=0o700)
    os.symlink(tmp_path / "elsewhere", d)
    assert mplfonts._folder() is None
