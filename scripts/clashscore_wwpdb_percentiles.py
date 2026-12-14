# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The clashscore of deposited models by resolution: the distribution behind modelgeom.CLASHSCORE_LIMIT.

    python scripts/clashscore_wwpdb_percentiles.py [--json out.json]

Asks the RCSB PDB search service for a histogram (bins of 1) of the wwPDB validation reports' clashscore
(pdbx_vrpt_summary_geometry.clashscore: MolProbity's all-atom clashscore) of every entry of one method in one
resolution bin, and prints per bin the number of entries, the median, the 75th / 90th / 95th percentile (linear
within a bin) and the share of entries above 10 and above 20. Standard library only; one request per bin.

MEASURED below is the archive on the day of the run; the numbers move slowly as entries are added.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request

URL = "https://search.rcsb.org/rcsbsearch/v2/query"
BINS = ((0.0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 4.0), (4.0, 5.0), (5.0, 10.0))
POINTS = (10, 25, 50, 75, 90, 95, 99)                    # modelgeom.CLASHSCORE_PEERS holds the clashscore at these percentiles
METHODS = (("cryo-EM", "ELECTRON MICROSCOPY"), ("X-ray", "X-RAY DIFFRACTION"))

MEASURED = """
The whole archive, 2026-12-02 (entries with a clashscore in their validation report):
method    resolution  entries  median   75 %   90 %   95 %    > 10    > 20      (> 10: 10 or more; > 20: 20 or more)
cryo-EM   1.5 -  2.0      316     3.2    5.4    7.4    8.9    3.2%    0.6%
cryo-EM   2.0 -  2.5     2369     4.6    6.9    9.9   13.0    9.8%    1.0%
cryo-EM   2.5 -  3.0     8725     5.9    8.6   12.0   14.9   17.0%    2.0%
cryo-EM   3.0 -  3.5    12659     6.8    9.9   14.1   18.0   24.2%    3.7%
cryo-EM   3.5 -  4.0     7323     7.9   12.1   17.7   23.2   34.9%    7.1%
cryo-EM   4.0 -  5.0     3721     8.9   14.8   24.6   33.7   43.1%   14.4%
cryo-EM   5.0 - 10.0     2231     9.4   19.6   37.6   59.4   48.1%   24.4%
X-ray     0.0 -  1.5    24526     3.2    5.4    8.4   11.0    6.4%    0.8%
X-ray     1.5 -  2.0    72132     4.0    6.5   10.1   13.1   10.2%    1.3%
X-ray     2.0 -  2.5    62722     5.6    9.7   15.6   20.2   23.7%    5.1%
X-ray     2.5 -  3.0    34234     8.3   15.5   25.7   33.3   42.0%   16.7%
X-ray     3.0 -  3.5    11770    10.9   21.5   38.2   50.7   53.9%   27.3%
X-ray     3.5 -  4.0     2731    12.2   24.4   48.9   69.1   59.7%   30.6%
Deposited since 2022 (--since 2022), cryo-EM: 2.0 - 2.5 A median 4.5 / 75 % 6.9 / 9.3 % at 10 or more; 2.5 - 3.0 A
5.9 / 8.6 / 16.8 %; 3.0 - 3.5 A 6.9 / 9.8 / 23.9 %; 3.5 - 4.0 A 8.1 / 11.9 / 34.6 %; 4.0 - 5.0 A 8.9 / 14.3 / 43.5 %:
the same as the whole archive within 0.3, so the table is not dated by old models.
What it decided (modelgeom.CLASHSCORE_LIMIT 10 at every resolution): 10 is the 75th percentile at 3.0 - 3.5 A; a
percentile limit would rise to 12 - 15 at 3.5 - 5 A. The problems list states the percentile (CLASHSCORE_PEERS).
"""


def histogram(method: str, lo: float, hi: float, year: int | None = None) -> dict:
    """{bin start: entries} of the clashscore of the entries of `method` with lo <= resolution < hi (deposited in or
    after `year`)."""
    nodes = [dict(type="terminal", service="text", parameters=dict(attribute="exptl.method", operator="exact_match", value=method)),
             dict(type="terminal", service="text", parameters=dict(
                 attribute="rcsb_entry_info.resolution_combined", operator="range",
                 value={"from": lo, "to": hi, "include_lower": True, "include_upper": False}))]
    if year:
        nodes.append(dict(type="terminal", service="text", parameters=dict(
            attribute="rcsb_accession_info.deposit_date", operator="greater_or_equal", value=f"{year}-01-01")))
    q = dict(query=dict(type="group", logical_operator="and", nodes=nodes), return_type="entry",
             request_options=dict(paginate=dict(start=0, rows=0), facets=[dict(
                 name="cs", aggregation_type="histogram", attribute="pdbx_vrpt_summary_geometry.clashscore", interval=1)]))
    req = urllib.request.Request(URL, json.dumps(q).encode(), {"Content-Type": "application/json", "User-Agent": "generic-client/1.0"})
    for attempt in range(5):                             # (the service answers 502 now and then)
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.loads(r.read() or b"{}")
            break
        except OSError:
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))
    out = {}
    for b in (d.get("facets") or [{}])[0].get("buckets", []):
        if float(b["label"]) >= 0:                       # (-1: a report without a clashscore)
            out[float(b["label"])] = int(b["population"])
    return out


def percentile(h: dict, p: float) -> float:
    """The p-th percentile of a histogram {bin start: count} of unit bins, linear inside the bin."""
    n, acc = sum(h.values()), 0.0
    for k in sorted(h):
        if acc + h[k] >= p / 100.0 * n:
            return k + (p / 100.0 * n - acc) / h[k]
        acc += h[k]
    return max(h) + 1.0


def share_above(h: dict, limit: float) -> float:
    """Share (%) of a unit-bin histogram's entries in the bins at or above `limit` (a whole number)."""
    return 100.0 * sum(v for k, v in h.items() if k >= limit) / max(1, sum(h.values()))


def table(year: int | None = None) -> list:
    rows = []
    for name, method in METHODS:
        for lo, hi in BINS:
            h = histogram(method, lo, hi, year)
            if sum(h.values()) < 50:
                continue
            rows.append(dict(method=name, lo=lo, hi=hi, n=sum(h.values()), p50=round(percentile(h, 50), 1),
                             p75=round(percentile(h, 75), 1), p90=round(percentile(h, 90), 1), p95=round(percentile(h, 95), 1),
                             above10=round(share_above(h, 10), 1), above20=round(share_above(h, 20), 1),
                             points=[round(percentile(h, p), 1) for p in POINTS]))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json")
    ap.add_argument("--since", type=int, default=0, help="only entries deposited in or after this year")
    a = ap.parse_args()
    rows = table(a.since or None)
    print(f"{'method':8s} {'resolution':>11s} {'entries':>8s} {'median':>7s} {'75 %':>6s} {'90 %':>6s} {'95 %':>6s} {'> 10':>7s} {'> 20':>7s}")
    for r in rows:
        print(f"{r['method']:8s} {r['lo']:4.1f} - {r['hi']:4.1f} {r['n']:8d} {r['p50']:7.1f} {r['p75']:6.1f} {r['p90']:6.1f} {r['p95']:6.1f} "
              f"{r['above10']:6.1f}% {r['above20']:6.1f}%")
    print(f"\nmodelgeom.CLASHSCORE_PEERS (cryo-EM; upper resolution edge, clashscore at the {POINTS} percentiles):")
    for r in rows:
        if r["method"] == "cryo-EM":
            print(f"    ({r['hi']:g}, {tuple(r['points'])}),")
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
