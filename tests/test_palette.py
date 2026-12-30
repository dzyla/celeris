# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""One list of data colours: class k, chain k and series k have colour k of plotstyle.py's dark theme in the saved
figures, the pages' plots, the 3D viewer and the volume explorer. CPU, reads the sources only."""
import os
import re

import pytest

from celeris import plotstyle

WEB = os.path.join(os.path.dirname(plotstyle.__file__), "web")
SERIES = [c.lower() for c in plotstyle._TOKENS["dark"]["series"]]


def _src(name):
    with open(os.path.join(WEB, name), encoding="utf-8") as f:
        return f.read()


@pytest.mark.parametrize("name, const", [("volsettings.js", "MAPCOLORS"), ("latentgeom.js", "CAT"), ("modeloverlay.js", "CHAIN")])
def test_lists_in_the_viewers(name, const):
    m = re.search(rf"const {const} = \[([^\]]*)\]", _src(name))
    assert [c.lower() for c in re.findall(r"#[0-9a-fA-F]{6}", m.group(1))][:8] == SERIES      # (two more for class / chain 9 and 10)


def test_page_colours():
    s = _src("project.html")
    assert [re.search(rf"--s{k}: (#[0-9a-fA-F]{{6}});", s).group(1).lower() for k in range(1, 9)] == SERIES
    assert [c.lower() for c in re.findall(r"#[0-9a-fA-F]{6}", re.search(r"const COLORS = .*", _src("classstats.js")).group(0))] == SERIES


def test_figures_do_not_repeat_after_three():
    root = os.path.dirname(plotstyle.__file__)
    bad = [f for f in os.listdir(root) if f.endswith(".py") and re.search(
        r"T\.series\[[^\]]*% ?3\]", open(os.path.join(root, f), encoding="utf-8").read())]
    assert not bad
