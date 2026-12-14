# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Movie reading speed: each decoding process reading its own file (old) vs one sequential reader per disk
handing the bytes to the decoding processes (celeris.movieio), on real movies, read-only.

    python scripts/movie_read_bench.py /path/to/movies --glob '*.tiff' --n 12 --rounds 2 --arms old,new,read
    python scripts/movie_read_bench.py /path/to/movies --check 3       # decoded frames identical both ways?

Every file's cached pages are dropped (posix_fadvise DONTNEED; no root needed) before an arm reads it, so each arm reads
from the disk. Each round takes the next --n movies; every arm of a round reads the same files (same place on the disk),
the arms' order alternating between rounds. Arms:
  old    pipeline._decode_shm in --workers spawn processes, --workers movies in flight (MotionCtf's pipeline._run)
  new    the same processes decoding from shared memory, the files read one at a time by movieio's disk reader,
         --workers + 1 movies in flight
  read   the files read one after another, whole, in movieio.CHUNK reads, no decoding (the disk's sequential rate)
  read2  two threads each reading other files whole at once (big reads, interleaved)
  readd  as read, O_DIRECT (no page cache)
  thr_old / thr_new  --threads threads in this process, preprocess.read_movie from the file / from movieio.fetch's
         bytes (gainest's reading, tomography's)
The consumer takes each decoded movie in order (opens it, holds it --gpu-s seconds - MotionCtf's GPU time - frees it).
Reported: s per movie, MB/s of movie files, and the device's own read rate / busy share (/proc/diskstats) over the arm,
which shows other readers of the disk.

Measured on a workstation's single HDD (mq-deadline, read_ahead_kb 8192), 227 MB TIFF movies (50 x 4092 x
5760 uint8): old 151-153 MB/s (1.46-1.49 s per movie), new 196-215 MB/s (1.03-1.15 s), read 201-215 MB/s; --gpu-s 0.8:
old 1.66, new 1.15 s per movie; chunk 4 / 16 / 64 MiB and readd 211-221 MB/s.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np  # noqa: E402

from celeris import movieio, pipeline, preprocess as pp  # noqa: E402


def dev_name(path):
    st = os.stat(path)
    d = os.path.realpath(f"/sys/dev/block/{os.major(st.st_dev)}:{os.minor(st.st_dev)}")
    return os.path.basename(d)


def diskstats(dev):
    """(sectors read, ms busy) of a block device."""
    with open("/proc/diskstats") as f:
        for line in f:
            p = line.split()
            if p[2] == dev:
                return int(p[5]), int(p[12])
    return 0, 0


def consume(futs_of, paths, ahead, gpu_s):
    """Take the movies in order as the GPU loop does; `ahead` submitted at a time."""
    futs, t_wait = {}, 0.0
    for n, p in enumerate(paths):
        for k in paths[n:n + ahead]:
            if k not in futs:
                futs[k] = futs_of(k)
        t = time.time()
        name, shape, dt = futs.pop(p).result()
        shm, a = pipeline._open_decoded(name, shape, dt)
        t_wait += time.time() - t
        if gpu_s > 0:
            time.sleep(gpu_s)
        del a
        pipeline._release(shm)
    return t_wait


def run_arm(arm, paths, pool, workers, gpu_s, threads=2):
    for p in paths:
        pp.drop_cache(p)
    dev = dev_name(paths[0])
    s0, b0 = diskstats(dev)
    t0 = time.time()
    wait = 0.0
    if arm == "old":
        wait = consume(lambda k: pool.submit(pipeline._decode_shm, k), paths, workers, gpu_s)
    elif arm == "new":
        f = movieio.Fetching(pool, pipeline._decode_shm, setting="sequential")
        try:
            wait = consume(f.submit, paths, workers + 1, gpu_s)
        finally:
            f.close()
    elif arm == "read":
        for p in paths:
            movieio.read_bytes(p)
    elif arm == "read2":
        it = iter(paths)
        lk = threading.Lock()

        def go():
            while True:
                with lk:
                    p = next(it, None)
                if p is None:
                    return
                movieio.read_bytes(p)
        th = [threading.Thread(target=go) for _ in range(2)]
        [t.start() for t in th]
        [t.join() for t in th]
    elif arm in ("thr_old", "thr_new"):              # in-process readers on threads (gainest's _iter_read)
        from concurrent.futures import ThreadPoolExecutor
        read = pp.read_movie if arm == "thr_old" else (lambda p: movieio.decode(p, movieio.fetch(p)))
        with ThreadPoolExecutor(threads) as ex:
            futs = {}
            for n, p in enumerate(paths):
                for k in paths[n:n + threads]:
                    if k not in futs:
                        futs[k] = ex.submit(read, k)
                t = time.time()
                futs.pop(p).result()
                wait += time.time() - t
                if gpu_s > 0:
                    time.sleep(gpu_s)
    elif arm == "readd":
        for p in paths:
            movieio.read_bytes(p, direct=True)
    else:
        raise ValueError(arm)
    el = time.time() - t0
    s1, b1 = diskstats(dev)
    mb = sum(os.path.getsize(p) for p in paths) / 1e6
    return dict(arm=arm, movies=len(paths), seconds=round(el, 2), s_per_movie=round(el / len(paths), 2),
                mb_s=round(mb / el, 1), waited_s_per_movie=round(wait / len(paths), 2),
                disk_mb_s=round((s1 - s0) * 512 / 1e6 / el, 1), disk_busy=round((b1 - b0) / 1e3 / el, 2))


def check(paths, pool):
    """Decoded frames per process and from memory: identical?"""
    out = []
    for p in paths:
        a = pp.read_movie(p)
        b = movieio.decode(p, movieio.read_bytes(p))
        f = movieio.Fetching(pool, pipeline._decode_shm, setting="sequential")
        name, shape, dt = f.submit(p).result()
        shm, c = pipeline._open_decoded(name, shape, dt)
        same = a.dtype == b.dtype == c.dtype and a.shape == b.shape == c.shape and np.array_equal(a, b) and np.array_equal(a, c)
        out.append(dict(movie=os.path.basename(p), shape=list(a.shape), dtype=str(a.dtype), identical=bool(same),
                        sha1=hashlib.sha1(np.ascontiguousarray(a)).hexdigest()[:12]))
        del c
        pipeline._release(shm)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--glob", default="*.tif*")
    ap.add_argument("--start", type=int, default=0, help="first movie (sorted by name)")
    ap.add_argument("--n", type=int, default=12, help="movies per arm and round")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--arms", default="old,new")
    ap.add_argument("--workers", type=int, default=2, help="decoding processes (MotionCtf: 2)")
    ap.add_argument("--gpu-s", type=float, default=0.0, help="seconds the consumer holds each movie")
    ap.add_argument("--threads", type=int, default=2, help="thr_old / thr_new: reading threads")
    ap.add_argument("--chunk-mb", type=int, default=0, help="movieio.CHUNK in MiB (0: its default)")
    ap.add_argument("--check", type=int, default=0, help="only compare the decoded frames of this many movies")
    ap.add_argument("--out", default=None, help="results as JSON lines here too")
    a = ap.parse_args()
    if a.chunk_mb:
        movieio.CHUNK = a.chunk_mb << 20
    paths = sorted(glob.glob(os.path.join(a.folder, a.glob)))[a.start:]
    print(f"{len(paths)} movies from {a.start}; disk {dev_name(paths[0])} ({movieio.disk_kind(paths[0])}, "
          f"auto mode {movieio.mode(paths[0])})", flush=True)
    pool = pipeline._decode_pool(a.workers)
    try:
        if a.check:
            for r in check(paths[:a.check], pool):
                print(json.dumps(r), flush=True)
            return
        arms = a.arms.split(",")
        for r in range(a.rounds):
            sel = paths[r * a.n:(r + 1) * a.n]
            for arm in (arms if r % 2 == 0 else arms[::-1]):
                res = dict(round=r, chunk_mb=movieio.CHUNK >> 20, **run_arm(arm, sel, pool, a.workers, a.gpu_s, a.threads))
                print(json.dumps(res), flush=True)
                if a.out:
                    with open(a.out, "a") as f:
                        f.write(json.dumps(res) + "\n")
    finally:
        pool.shutdown()


if __name__ == "__main__":
    main()
