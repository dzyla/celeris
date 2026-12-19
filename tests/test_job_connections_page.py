# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The job connection page (celeris/jobconnections.py, /docs/job-connections, docs/job-connections.html) shows the
connection table as it is: its shipped data (celeris/web/jobconnections.json) were made from tests/data/job-connections.csv
as committed. A registry change regenerates the table (scripts/job_connections_audit.py); then
`python scripts/job_connections_diagram.py` regenerates the page's data and the site's copy, or these tests fail."""
import csv
import json
import os
import re

import pytest

from celeris import jobconnections as jcn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "tests", "data", "job-connections.csv")
SITE = os.path.join(ROOT, "docs", "job-connections.html")
REGEN = "run `python scripts/job_connections_diagram.py` and commit celeris/web/jobconnections.json and docs/job-connections.html"


@pytest.fixture(scope="module")
def data():
    return jcn.data()


def test_shipped_data_were_made_from_the_table(data):
    assert data["source_sha256"] == jcn.table_sha256(CSV), "the connection table changed: " + REGEN


def test_every_cell_as_in_the_table(data):
    """Each cell's accepted / refused state and its message, read back as the page reads them (messages with {p} for
    the producer's job name, {t} its type, {c} the consumer's type)."""
    with open(CSV, encoding="utf-8") as f:
        rows = {(r["consumer"], r["input"], r["producer"]): r for r in csv.DictReader(f)}
    cats = data["cats"]
    seen = 0
    for r in data["rows"]:
        for n, p in enumerate(data["prods"]):
            c = r["code"][n]
            t = rows.get((r["c"], r["i"], p["k"]))
            if c == ".":
                assert t is None, (r["c"], r["i"], p["k"])
                continue
            assert t is not None, (r["c"], r["i"], p["k"])
            seen += 1
            ok = cats[int(c)] in ("ok", "new")
            assert ok == (t["verdict"] == "ok"), ((r["c"], r["i"], p["k"]), cats[int(c)], t["verdict"], REGEN)
            msg = data["msgs"][r["m"][n]] if r["m"][n] >= 0 else ""
            msg = msg.replace("{p}", p["name"]).replace("{t}", p["type"]).replace("{c}", r["c"])
            assert msg == t["message"][:400], ((r["c"], r["i"], p["k"]), REGEN)
    assert seen == len(rows), "cells missing from the page: " + REGEN


def test_the_sites_copy_carries_the_same_data(data):
    text = open(SITE, encoding="utf-8").read()
    m = re.search(r"const D=(\{.*?\});\n", text, re.S)
    assert m, "docs/job-connections.html holds no data"
    site = json.loads(m.group(1).replace("<\\/", "</"))
    assert site == data, "docs/job-connections.html differs from celeris/web/jobconnections.json: " + REGEN
    nav = re.search(r'<nav class="nav".*?</nav>', text, re.S)
    assert nav and '<a href="wiki/index.html">Wiki</a>' in nav.group(0)
    assert "/docs/" not in text.replace("https://", "")      # (no dashboard route on the site)
    assert not re.search(r"(src|href)=\"https?://", text)    # nothing loaded from elsewhere


def test_dashboard_serves_it(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from celeris import webapp
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    c = TestClient(webapp.create(str(tmp_path / "work")))
    r = c.get("/docs/job-connections")
    assert r.status_code == 200 and "Job connections" in r.text and '"source_sha256"' in r.text
    assert "__DATA__" not in r.text and "__TOP__" not in r.text and 'href="/project"' in r.text
    assert c.get("/docs/wiki/overview").text.count("/docs/job-connections") >= 1


def test_the_package_ships_page_and_data():
    """Both files are package data (a wheel carries web/*.html and web/*.json)."""
    import tomllib
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as fh:
        pd = tomllib.load(fh)["tool"]["setuptools"]["package-data"]["celeris"]
    assert "web/*.json" in pd and "web/*.html" in pd
    assert os.path.isfile(jcn.DATA) and os.path.isfile(jcn.TEMPLATE)
