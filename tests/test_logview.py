# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The job page's Log panel on the server (logview.py, logview_api.py): marks, an index that grows with the file (a
partial last line indexed again once it ends), a replaced file indexed afresh, line ranges, search and the line at a
time. No GPU, no project: the API is mounted on a stand-in job."""
import os
import time

import pytest

from celeris import logview as lv


def stamp(t):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))


def test_classify():
    assert lv.classify(b"2026-11-01 01:30:05 FAILED after 12 s: ValueError: bad") == "error"
    assert lv.classify(b"ValueError: cannot convert float NaN to integer") == "error"
    assert lv.classify(b"torch.OutOfMemoryError: CUDA out of memory") == "error"
    assert lv.classify(b"2026-11-01 01:30:05 -0700 error: no particles") == "error"
    assert lv.classify(b"Traceback (most recent call last):") == "traceback"
    assert lv.classify(b"2026-11-01 01:30:05 warning: few particles") == "warning"
    assert lv.classify(b"  /x.py:3: UserWarning: something") == "warning"
    assert lv.classify(b"2026-11-01 01:30:05 started: Refine3D on 2 GPUs") == "run"
    assert lv.classify(b"started without a stamp") is None
    assert lv.classify(b"2026-11-01 01:30:05 iteration 3: error of 0.3 A, errors 0") is None
    assert lv.classify(b"2026-11-01 01:30:05 iteration 3, 4.2 A") is None


def test_stamp_time():
    t = int(time.time())
    assert lv.stamp_time(f"{stamp(t)} hello".encode()) == t
    assert lv.stamp_time(f"{stamp(t)} -0700 hello".encode()) == t
    assert lv.stamp_time(b"no stamp") is None


def test_index_grows_and_resets(tmp_path):
    p = tmp_path / "j001_run.log"
    p.write_bytes(b"2026-11-01 01:00:00 started: Test\nline 1\nwarning: a\n")
    ix = lv.LogIndex(str(p)).update()
    assert ix.n == 3 and ix.counts["run"] == 1 and ix.counts["warning"] == 1
    assert ix.lines(0, 10) == ["2026-11-01 01:00:00 started: Test", "line 1", "warning: a"]
    with open(p, "ab") as fh:                        # a line still being written: shown, not classified
        fh.write(b"ValueError: par")
    ix.update()
    assert ix.n == 4 and ix.lines(3, 1) == ["ValueError: par"] and ix.counts["error"] == 0
    with open(p, "ab") as fh:                        # it ends: indexed again, now marked
        fh.write(b"tial\nnext\n")
    ix.update()
    assert ix.n == 5 and ix.lines(3, 2) == ["ValueError: partial", "next"]
    assert ix.counts["error"] == 1 and (3, "error") in ix.marks
    assert ix.line_of(0) == 0 and ix.line_of(ix.starts[4] + 1) == 4
    # replaced (a restarted job's folder made again): indexed afresh, even at a larger size
    q = tmp_path / "new.log"
    q.write_bytes(b"a\nb\nc\nd\ne\nf\ng\nh\ni\nj\nk\nl\nm\nn\n")
    os.replace(q, p)
    ix.update()
    assert ix.n == 14 and ix.counts == {"error": 0, "traceback": 0, "warning": 0, "run": 0} and ix.lines(0, 2) == ["a", "b"]
    p.write_bytes(b"x\n")                            # shrank
    ix.update()
    assert ix.n == 1 and ix.lines(0, 5) == ["x"]
    assert ix.lines(5, 5) == [] and ix.lines(-3, 1) == ["x"]


def test_long_lines_cut(tmp_path):
    p = tmp_path / "a.log"
    p.write_bytes(b"x" * (lv.MAX_LINE + 50) + b"\nend\n")
    ix = lv.LogIndex(str(p)).update()
    s = ix.lines(0, 2)
    assert s[0].startswith("x" * lv.MAX_LINE) and "50 more characters" in s[0] and s[1] == "end"


def test_search_and_time(tmp_path):
    t0 = int(time.time()) - 1000
    rows = []
    for i in range(300):
        rows.append(f"{stamp(t0 + i)} step {i}" + (" NaN to Integer" if i % 50 == 7 else ""))
        if i == 120:
            rows += ["Traceback (most recent call last):", '  File "x.py", line 1', "ValueError: nan to integer twice nan to integer"]
    p = tmp_path / "b.log"
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    ix = lv.LogIndex(str(p)).update()
    hits, total = ix.search("nan TO integer")
    assert total == 7 and len(hits) == 7                    # 6 stamped + the exception line once though it matches twice
    assert all("nan to integer" in ix.lines(h, 1)[0].lower() for h in hits)
    assert ix.search("nan to integer", limit=3) == (hits[:3], 7)
    assert ix.search("  ") == ([], 0) and ix.search("not there")[1] == 0
    assert ix.search("(most")[1] == 1                       # plain text, not a pattern
    # the line at a time: the first stamped at or after it; lines without stamps take the next stamp's
    assert ix.line_at_time(t0 + 10) == 10
    assert ix.lines(ix.line_at_time(t0 + 121), 1)[0].endswith("step 121")
    assert ix.line_at_time(t0 - 50) == 0 and ix.line_at_time(t0 + 10_000) == ix.n - 1
    s = lv.summary(ix)
    assert s["lines"] == 303 and s["counts"]["traceback"] == 1 and s["counts"]["error"] == 1 and not s["marks_capped"]


def test_cache(tmp_path):
    p = tmp_path / "c.log"
    p.write_text("a\n", encoding="utf-8")
    assert lv.index(str(p)) is lv.index(str(p))
    with open(p, "a", encoding="utf-8") as fh:
        fh.write("b\n")
    assert lv.index(str(p)).n == 2


def test_api(tmp_path):
    fastapi = pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from celeris.logview_api import router

    p = tmp_path / "j002_run.log"
    p.write_text("".join(f"line {i}{' warning: w' if i == 5 else ''}\n" for i in range(3000)), encoding="utf-8")

    class Job:
        log_path, status = str(p), "finished"

    class Prj:
        def job(self, name):
            if name != "002":
                raise KeyError(name)
            return Job()

    app = fastapi.FastAPI()
    app.include_router(router(lambda: Prj()))
    c = TestClient(app)
    r = c.get("/api/project/logview/index", params={"job": "002"}).json()
    assert r["lines"] == 3000 and r["marks"] == [[5, "warning"]] and r["status"] == "finished"
    r = c.get("/api/project/logview/lines", params={"job": "002", "start": 2990, "count": 5000}).json()
    assert r["start"] == 2990 and len(r["lines"]) == 10 and r["lines"][-1] == "line 2999"
    r = c.get("/api/project/logview/lines", params={"job": "002", "start": 0, "count": 5000}).json()
    assert len(r["lines"]) == 2000                          # capped
    r = c.get("/api/project/logview/search", params={"job": "002", "q": "LINE 29"}).json()
    assert r["total"] == 111 and r["hits"][0] == 29
    assert c.get("/api/project/logview/index", params={"job": "999"}).status_code == 404
