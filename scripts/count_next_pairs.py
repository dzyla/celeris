# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Count (input job type -> job type made from it) pairs in project catalogs, read only (sqlite immutable): the
evidence behind jobrules.COMMON_NEXT, the order of the job page's short "more" menu.

Usage: python scripts/count_next_pairs.py OUT.json CATALOG [CATALOG ...]   (or OUT.json @LIST: one path per line)

OUT.json holds counts only, no paths or names: {"web": {"Parent>Child": n}, "other": {...}, "n_db": k}. "web" = the
child job was made from the dashboard (audit job.made, actor frontend "dashboard" or "web"); "other" = API, MCP,
queue, or no audit record. Deleted jobs are left out; failed ones count (someone chose to run them).
"""
import json
import sqlite3
import sys
from collections import Counter


def ids(v):
    out = []
    for x in json.loads(v or "[]"):
        try:
            out.append(int(str(x).split(":")[0]))
        except ValueError:
            pass
    return out


def main(out_path, dbs):
    web, other = Counter(), Counter()
    n = 0
    for db in dbs:
        try:
            c = sqlite3.connect(f"file:{db}?immutable=1", uri=True)
            rows = list(c.execute("select id, type, inputs, status from jobs"))
        except sqlite3.Error:
            continue
        fe = {}
        try:
            for jid, actor in c.execute("select job_id, actor from audit where action = 'job.made'"):
                try:
                    fe.setdefault(jid, json.loads(actor).get("frontend", ""))
                except (ValueError, AttributeError):
                    pass
        except sqlite3.Error:
            pass
        n += 1
        ty = {r[0]: r[1] for r in rows}
        for jid, t, inp, st in rows:
            if st == "deleted":
                continue
            for p in set(ids(inp)):
                if p in ty and p != jid:
                    (web if fe.get(jid) in ("web", "dashboard") else other)[f"{ty[p]}>{t}"] += 1
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"web": dict(web), "other": dict(other), "n_db": n}, f, indent=0, sort_keys=True)


if __name__ == "__main__":
    a = sys.argv[2:]
    if len(a) == 1 and a[0].startswith("@"):
        with open(a[0][1:], encoding="utf-8") as f:
            a = f.read().split()
    main(sys.argv[1], a)
