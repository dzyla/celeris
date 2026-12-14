# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Paths written on one machine and read on another: a cluster lane's path_map (lanes.py, docs/clusters.md), pairs
[this machine's prefix, the nodes' prefix] for a project or data the nodes see under another path.

Stored paths are the dashboard machine's: the catalog (movies.path, the jobs' parameters) and the result files the
jobs write (tilt_series.json: the tilt movies, the .mdoc / star / stack a series came from). cluster._copy_catalog
maps the catalog in the node's copy; a result file is read as written, so a node maps its absolute paths when it
reads them (Project.abs -> here) and maps the ones it writes back (Project.stored -> stored). The node runner
(cluster.run_node) puts the lane's pairs in ENV from the submission's cluster/path_map.json; off a node ENV is unset
and every function here returns its path unchanged. pathmap.py is the other mapping (a path recorded on WSL or native
Windows as the other system opens it); Project.abs applies this module's lane mapping to the recorded string first."""
from __future__ import annotations
import json
import os

ENV = "CELERIS_PATH_MAP"        # JSON [[this machine's prefix, the nodes' prefix], ...]: set on a cluster node only
FILE = "path_map.json"          # in a submission's cluster/ folder (cluster.submit writes it, run_node reads it)
_parsed: dict = {}              # ENV value -> pairs


def map_paths(v, pairs):
    """Strings (a path, or the strings in lists / dicts inside v) under a pair's first prefix, moved onto its second,
    in one pass: of the pairs whose first prefix holds the string, the longest prefix wins (the pairs' order does not
    matter, and a string moved by one pair is never moved again by another: [/a -> /b], [/b -> /c] takes /a/x to
    /b/x); other strings unchanged. Whole path components only: /data/em_1 does not match /data/em_10/x."""
    if isinstance(v, str):
        best = None
        for a, b in pairs:
            a = a.rstrip("/")
            if a and (v == a or v.startswith(a + "/")) and (best is None or len(a) > len(best[0])):
                best = (a, b)
        return best[1].rstrip("/") + v[len(best[0]):] if best else v
    if isinstance(v, list):
        return [map_paths(x, pairs) for x in v]
    if isinstance(v, dict):
        return {k: map_paths(x, pairs) for k, x in v.items()}
    return v


def pairs() -> list[tuple[str, str]]:
    """This node's lane's pairs (this machine = the dashboard's, as the lane names them; the nodes'); [] when ENV is
    unset (not a cluster node, or a lane without path_map)."""
    raw = os.environ.get(ENV) or ""
    if not raw:
        return []
    got = _parsed.get(raw)
    if got is None:
        try:
            got = [(str(a), str(b)) for a, b in json.loads(raw) if a and b]
        except (ValueError, TypeError):
            got = []
        _parsed[raw] = got
    return got


def _under(path: str, prefix: str) -> bool:
    prefix = prefix.rstrip("/")
    return bool(prefix) and (path == prefix or path.startswith(prefix + "/"))


def _depth(path: str, prefixes) -> int:
    """Length of the longest of prefixes that holds path; -1 when none does."""
    return max((len(x.rstrip("/")) for x in prefixes if _under(path, x)), default=-1)


def here(path):
    """A path as stored (the dashboard machine's) as this machine sees it: on a node, moved onto the lane's prefix;
    anywhere else unchanged. A path whose most specific match is a nodes' prefix stays: the node's catalog copy and the
    jobs' parameters hold mapped paths already (cluster._copy_catalog), and a pair whose nodes' folder lies inside
    its own folder (/data -> /data/node) would move such a path twice. A path under a dashboard prefix that lies
    inside a nodes' one ([/home/u/cluster -> /home/u]: the cluster's home mounted in a sub-folder of the local one)
    is the dashboard's and is moved. A tie (the same folder named on both sides, chained pairs) stays, as mapped."""
    p = pairs()
    if not p or not isinstance(path, str):
        return path
    mine, nodes = _depth(path, [a for a, _ in p]), _depth(path, [b for _, b in p])
    if mine < 0 or nodes >= mine:
        return path
    return map_paths(path, p)


def stored(path):
    """A path on this machine as it is stored (as the dashboard machine sees it): on a node, moved back from the
    lane's prefix; anywhere else unchanged."""
    p = pairs()
    return map_paths(path, [(b, a) for a, b in p]) if p and isinstance(path, str) else path


def node_env(cluster_dir: str) -> list:
    """On a node: the submission's pairs (cluster_dir/path_map.json) put in ENV for the job's process and its children;
    [] when the file is missing (submitted by a version that did not write it: paths are read as written)."""
    try:
        with open(os.path.join(cluster_dir, FILE), encoding="utf-8") as f:
            got = [[str(a), str(b)] for a, b in json.load(f).get("pairs") or []]
    except (OSError, ValueError, TypeError, AttributeError):
        got = []
    if got:
        os.environ[ENV] = json.dumps(got)
    else:
        os.environ.pop(ENV, None)
    return got
