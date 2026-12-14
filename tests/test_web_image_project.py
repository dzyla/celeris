# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Every picture a dashboard page loads from /api/project names the page's project.

An <img src> is not sent through api(), so it carries no X-Celeris-Project header: without ?project= (withProject /
the page's wp) the dashboard answers from its most recently opened project, and with several projects open the
picture is another project's or a 404 (the ManualPick page's templates showed only their alt text).
"""
import pathlib
import re

WEB = pathlib.Path(__file__).resolve().parents[1] / "celeris" / "web"

# src="${BASE}/..." or src="/api/project..." written straight into markup: not wrapped by withProject / wp / file
BARE = re.compile(r"""src=["'](\$\{BASE\}|/api/project)""")


def test_no_image_from_the_api_without_the_project():
    bare = []
    for f in sorted(WEB.glob("*.js")):
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if BARE.search(line):
                bare.append(f"{f.name}:{n}")
    assert not bare, "images loaded from /api/project without ?project= (wrap the URL in withProject / wp): " + ", ".join(bare)


def test_picker_templates_go_through_wp():
    js = (WEB / "picker.js").read_text(encoding="utf-8")
    assert re.search(r"src=\"\$\{wp\(`\$\{BASE\}/templates\.png", js)
