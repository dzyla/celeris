# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""JSON state files are written whole or not at all (project.put_json: temp + replace), and the number of json.dump
calls into a file opened in place under celeris/ does not grow (a ratchet: lower IN_PLACE when one is converted).

A file written in place is empty or cut off while it is written: a page or another job reading it then, or the next
run after a crash in the write, finds no valid JSON, and a record rewritten so (a finished job's diagnostics, a saved
model's side file) loses its old content. CPU, instant.

    pytest -q tests/test_json_writes.py
"""
import json
import os
import re

import pytest

from celeris.project import put_json

IN_PLACE = 72          # json.dump into open(<final path>, "w") under celeris/ (mostly result files written once)


def test_a_failed_write_keeps_the_old_file(tmp_path):
    p = str(tmp_path / "state.json")
    put_json(p, dict(a=1))
    with pytest.raises(TypeError):
        put_json(p, dict(a=object()))                 # (not serialisable: the write fails)
    with open(p, encoding="utf-8") as f:
        assert json.load(f) == dict(a=1)
    assert os.listdir(tmp_path) == ["state.json"]      # (no temporary file left)
    put_json(p, dict(b=[1, 2]), indent=1)
    with open(p, encoding="utf-8") as f:
        assert f.read() == json.dumps(dict(b=[1, 2]), indent=1)


def _in_place_dumps(root: str) -> list[str]:
    out = []
    for dp, _, fs in os.walk(os.path.join(root, "celeris")):
        for fn in fs:
            if not fn.endswith(".py"):
                continue
            path = os.path.join(dp, fn)
            with open(path, encoding="utf-8") as f:
                lines = f.read().splitlines()
            for i, line in enumerate(lines):
                if "json.dump(" not in line:
                    continue
                ctx = "\n".join(lines[max(0, i - 4):i + 1])
                tg = re.findall(r'open\(([^,]+),\s*"w', ctx)
                if not tg or not re.search(r"tmp|\.part|temp|_t\b|\bt\b|fd", tg[-1], re.I):
                    out.append(f"{os.path.relpath(path, root)}:{i + 1}")
    return out


def test_in_place_json_writes_do_not_grow():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    got = _in_place_dumps(root)
    assert len(got) <= IN_PLACE, ("a new json.dump into a file opened in place: write it with project.put_json "
                                  f"(or lower IN_PLACE when one was converted): {got}")
