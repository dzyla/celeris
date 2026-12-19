# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The job connection page: which job types each input of each job type takes (/docs/job-connections in the dashboard,
docs/job-connections.html on the project site).

The data are made once, not on a request: scripts/job_connections_audit.py tries every producer in every input on a
synthetic project (about 100 s) and writes tests/data/job-connections.csv; scripts/job_connections_diagram.py turns
that table and what each producer holds into web/jobconnections.json (DATA, with the table's checksum `source_sha256`)
and the site's copy. tests/test_job_connections_page.py fails when the shipped data no longer match the table. The
page itself is web/jobconnections.html (TEMPLATE: placeholders __TITLE__, __HEAD__, __TOP__, __DATA__), the same for
both: dark by default, light with the system's light scheme or the site's theme switch (data-theme)."""
from __future__ import annotations

import hashlib
import html
import json
import os

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
DATA = os.path.join(WEB, "jobconnections.json")
TEMPLATE = os.path.join(WEB, "jobconnections.html")
TITLE = "Job connections"

DASHBOARD_TOP = ('<p class="jc-back" style="padding:10px 18px 0;margin:0;font:13px system-ui,sans-serif">'
                 '<a href="/project" style="color:inherit">&larr; back to the dashboard</a> &middot; '
                 '<a href="/docs/wiki/overview#how-jobs-connect" style="color:inherit">How to read it (wiki)</a> '
                 '&middot; <a href="/docs/wiki" style="color:inherit">Wiki</a></p>')


def table_sha256(path: str) -> str:
    """Checksum of a connection table, line endings normalised (a checkout with CRLF reads the same)."""
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read().replace(b"\r\n", b"\n")).hexdigest()


def render(data_text: str, top: str = "", head: str = "", title: str = TITLE) -> str:
    """The page with its data (the JSON text of DATA) inline: one file, nothing loaded from elsewhere."""
    with open(TEMPLATE, encoding="utf-8") as fh:
        t = fh.read()
    js = data_text.replace("</", "<\\/")             # (inside <script>: no closing tag from a message)
    return t.replace("__TITLE__", html.escape(title)).replace("__HEAD__", head).replace("__TOP__", top) \
        .replace("__DATA__", js)


def page() -> str:
    """The dashboard's /docs/job-connections."""
    with open(DATA, encoding="utf-8") as fh:
        return render(fh.read(), top=DASHBOARD_TOP, head='<link rel="icon" href="/favicon.svg">')


def data() -> dict:
    with open(DATA, encoding="utf-8") as fh:
        return json.load(fh)
