# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""An Extract job's particles read while its table and the catalog are written, and an Extract whose particle table is
gone. Reported as "004_extract ... holds 0 particles: the picks kept none on its 405 micrographs" by InitialModel /
Refine3D runs in a project copy whose Extract folder had been copied without its particles/ folder (its summary said
11,402 particles): the message blamed the picks. Here: (1) a reader of Project.particles never sees fewer rows while
another thread or process replaces the table (write, rewrite, flush of a re-staged micrograph) and adds jobs to the
catalog; (2) a finished Extract whose summary counts particles but whose table is missing or empty says so (the table's
path, the summary's count), never "the picks kept none"; a truly empty Extract still names the picks.

    pytest -q tests/test_particles_concurrent_read.py
"""
import os
import shutil
import subprocess
import sys
import threading

import numpy as np
import pytest

from celeris import export
from celeris import miclimits as ml
from celeris import particlestore
from celeris import pipeline as pl
from celeris import preprocess as pp
from celeris.project import Project

BOX, APIX, MICS, PER = 16, 2.0, 3, 7
N = MICS * PER


def _project(tmp):
    prj = Project(str(tmp / "prj"))
    particlestore.set_project_format(prj, "mrcs")
    movies = []
    for i in range(MICS):
        f = tmp / "raw" / f"mov_{i}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x" * 4096)
        movies.append(str(f))
    imp = prj.import_movies(movies)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, bin=1, dose_total=40, figures="none"))
    mids = list(prj.movies()["id"])
    for i, mid in enumerate(mids):
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), APIX, (2048, 2048),
                           pp.CTFFit(15000.0 + i, 14000.0 + i, 30.0, 4.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=BOX, out_apix=APIX, box_a_used=BOX * APIX, particle_a=20.0,
                                     dark=False), [mc], "sim")
    g = np.random.default_rng(0)
    for mid in mids:
        xy = np.stack([300.0 + 50 * np.arange(PER), np.full(PER, 500.0)], 1)
        prj.add_particles(ex, mid, xy, g.normal(size=(PER, BOX, BOX)).astype(np.float32), APIX,
                          columns=dict(score=np.ones(PER)))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=N, micrographs=MICS, box=BOX))
    return prj, ex, mc


# the writer: every way the table of a finished job is replaced (write: a whole table; rewrite: every shard under a new
# name; a micrograph staged again and merged), and catalog commits (a new job, its status) - as another job's process
WRITER = r"""
import sys, time
import numpy as np
from celeris.project import Project


def run(root, ex_id, seconds, min_writes=0):
    prj = Project(root)
    ex = prj.job(int(ex_id))
    t = prj.table(ex, "particles")
    end = time.time() + float(seconds)
    k = 0
    while time.time() < end or k < int(min_writes):      # (a loaded host may write only once in the time)
        d = t.read()
        mv = d.pop("movie")
        op = k % 3
        if op == 0:
            t.write(d, mv)
        elif op == 1:
            t.rewrite(lambda cols, m: cols)
        else:
            m = int(mv[0])
            t.append(m, {c: v[mv == m] for c, v in d.items()}, flush=False)
            t.flush(final=True)
        j = prj.new_job("Select", dict(source=ex.id), [ex], f"w{k}")
        prj.set_status(j, "finished", dict(particles=0))
        k += 1
    return k
"""


def _writer():
    ns = {}
    exec(compile(WRITER, "writer", "exec"), ns)      # noqa: S102 - the test's own code
    return ns["run"]


def _read_while(prj, ex, done):
    sizes = []
    while not done():
        sizes.append(len(prj.particles(ex)))
    sizes.append(len(prj.particles(ex)))
    return sizes


def test_particles_read_while_a_thread_rewrites_the_table(tmp_path):
    prj, ex, _ = _project(tmp_path)
    reader = Project(prj.root)                       # (its own Project object, as another job's)
    stop = threading.Event()
    errors = []

    def write():
        try:
            _writer()(prj.root, ex.id, 2.0)
        except Exception as e:                       # noqa: BLE001
            errors.append(e)
        finally:
            stop.set()

    th = threading.Thread(target=write)
    th.start()
    sizes = _read_while(reader, ex, stop.is_set)
    th.join()
    assert not errors, errors
    assert len(sizes) > 5
    assert set(sizes) == {N}, sorted(set(sizes))


def test_particles_read_while_another_process_rewrites_the_table(tmp_path):
    prj, ex, _ = _project(tmp_path)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.getcwd(), os.environ.get("PYTHONPATH", "")]),
               CELERIS_DEVICE="cpu")
    w = subprocess.Popen([sys.executable, "-c", WRITER + "\nprint('writes', run(*sys.argv[1:5]), flush=True)\n", prj.root, str(ex.id), "6", "4"], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    sizes = _read_while(prj, ex, lambda: w.poll() is not None)
    out, err = w.communicate(timeout=120)
    assert w.returncode == 0, err[-2000:]
    assert int(out.split()[-1]) > 3, out         # (the writer did replace the table several times)
    assert len(sizes) > 5
    assert set(sizes) == {N}, sorted(set(sizes))


def test_missing_particle_table_is_named_not_the_picks(tmp_path):
    """A finished Extract copied without its particles/ folder (the copy's summary still counts its particles): the
    reader says the table is missing and where, with the summary's count - not "the picks kept none"."""
    prj, ex, _ = _project(tmp_path)
    shutil.rmtree(os.path.join(ex.path, "particles"))
    reader = Project(prj.root)
    assert len(reader.particles(ex)) == 0
    with pytest.raises(ValueError) as e:
        export.job_source(ex.path)
    msg = str(e.value)
    assert "picks kept none" not in msg, msg
    assert "particle table" in msg and f"{N:,}" in msg and os.path.join(ex.path, "particles") in msg, msg


def test_particle_table_without_catalog_rows_is_named(tmp_path):
    """Rows in the table but no stack rows (chunks) in the catalog for the job: said so, not "the picks kept none"."""
    prj, ex, _ = _project(tmp_path)
    with prj._db() as c:
        c.execute("DELETE FROM chunks WHERE job_id=?", (ex.id,))
    with pytest.raises(ValueError) as e:
        export.job_source(ex.path)
    msg = str(e.value)
    assert "picks kept none" not in msg, msg
    assert f"{N:,}" in msg and "catalog" in msg, msg


def test_really_empty_extract_still_names_the_picks(tmp_path):
    prj, ex, mc = _project(tmp_path)
    ex2 = prj.new_job("Extract", dict(micrographs=mc.id, box=BOX, out_apix=APIX, box_a_used=BOX * APIX,
                                      particle_a=20.0, dark=False), [mc], "none")
    prj.set_status(ex2, "finished", dict(particles=0, micrographs=MICS, box=BOX))
    with pytest.raises(ValueError) as e:
        export.job_source(ex2.path)
    assert "the picks kept none" in str(e.value), str(e.value)
    assert "the picks kept none" in ml.no_particles_message(prj, ex2)
