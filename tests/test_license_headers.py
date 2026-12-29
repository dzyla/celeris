# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The licence header on every source file (scripts/license_headers.py; jobs-framework.md "Licence headers").

The check runs when the header is present (celeris/__init__.py carries it). The tool ships (scripts/), so the public repository checks new files too. The tool's own test (a
few files in a temporary folder) always runs."""
from pathlib import Path
import importlib.util
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "scripts", "license_headers.py")


def _tool():
    spec = importlib.util.spec_from_file_location("license_headers", TOOL)
    lh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lh)
    return lh


@pytest.mark.skipif(not _tool().applied(), reason="licence headers not applied yet (applied at the release cut)")
def test_every_source_file_carries_the_licence_header():
    r = subprocess.run([sys.executable, TOOL, "--check"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr


def test_apply_keeps_what_must_stay_first_and_is_idempotent(tmp_path):
    lh = _tool()
    files = {
        "a.py": '#!/usr/bin/env python\n# -*- coding: utf-8 -*-\n"""Doc."""\nX = 1\n',
        "b.py": '"""Doc of b."""\nfrom __future__ import annotations\n',
        "c.html": "<!doctype html>\n<html></html>\n",
        "d.js": '"use strict";\nconst x = 1;\n',
        "e.bat": "@echo off\r\nrem run\r\n",
        "Dockerfile": "# syntax=docker/dockerfile:1\nFROM x\n",
        "f.yml": "---\nname: x\n",
        "g.sh.erb": "#!/usr/bin/env bash\necho <%= x %>\n",
        "h.css": "a { color: red }",
        "tool": "#!/bin/sh\nexec true\n",
        "own.py": "# SPDX-License-Identifier: Apache-2.0\nX = 1\n",
        "data.json": "{}\n",
        "notes.md": "# Notes\n",
    }
    for name, text in files.items():
        with open(tmp_path / name, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
    done = lh.apply(tmp_path)
    assert sorted(done) == sorted(set(files) - {"own.py", "data.json", "notes.md"})
    read = {n: (tmp_path / n).read_bytes().decode("utf-8") for n in files}
    assert read["a.py"].startswith("#!/usr/bin/env python\n# -*- coding: utf-8 -*-\n# Copyright (c)")
    ns = {}
    exec(compile(read["b.py"], "b.py", "exec"), ns)
    assert ns["__doc__"] == "Doc of b."
    assert read["c.html"].startswith("<!doctype html>\n<!--\n  Copyright (c)")
    assert read["d.js"].startswith("// Copyright (c)") and '\n\n"use strict";\n' in read["d.js"]
    assert read["e.bat"].startswith("@echo off\r\nrem Copyright (c)") and "\n" not in read["e.bat"].replace("\r\n", "")
    assert read["Dockerfile"].startswith("# syntax=docker/dockerfile:1\n# Copyright (c)")
    assert read["f.yml"].startswith("---\n# Copyright (c)")
    assert read["g.sh.erb"].startswith("#!/usr/bin/env bash\n# Copyright (c)")
    assert read["h.css"].startswith("/*\n * Copyright (c)") and read["h.css"].endswith(" */\n\na { color: red }")
    assert read["tool"].startswith("#!/bin/sh\n# Copyright (c)")
    assert read["own.py"] == files["own.py"] and read["data.json"] == files["data.json"]
    assert lh.apply(tmp_path) == []                       # (twice changes nothing)
    assert {n: (tmp_path / n).read_bytes().decode("utf-8") for n in files} == read
    assert not lh.scan(tmp_path)["cover"] and not lh.scan(tmp_path)["outdated"]


def test_joint_credit_preserves_the_full_licence_header(tmp_path: Path) -> None:
    lh = _tool()
    path = tmp_path / "joint.py"
    header = lh.with_header("x = 1", "hash", path.name).replace("Dawid Zyla.", "Dawid Zyla and Eric Alcaide.")
    path.write_text(header, encoding="utf-8")
    assert lh.classify(path.name, tmp_path)[0] == "ok"
    path.write_text(header.replace("See LICENSE in the repository root.", ""), encoding="utf-8")
    assert lh.classify(path.name, tmp_path)[0] == "outdated"
