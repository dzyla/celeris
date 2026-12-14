# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Replay a collection for testing a live session: copy movies into a folder at a microscope's pace, the way they
arrive during collection.

    python scripts/live_replay.py "<source glob>" <target folder> [--per-min 6 | --per-hour 400] [--first 2]
        [--gain <gain.mrc>] [--mode chunks|rename|link] [--with "<glob>"] [--arrivals arrivals.tsv] [--skip-existing]

--mode (how a movie arrives):
  chunks  (default) written under its own name in ~20 chunks over half the period: the session sees growing files
          first (moviejobs.being_written, livesession._new_movies' stable_s)
  rename  copied whole under a temporary name (".<name>.part": not a movie name, a hidden file) and renamed to its
          name when complete, the way acquisition software writes: the movie name appears once, complete
  link    as rename, but the temporary file is a hard link to the source (no copy; same file system only): the
          session sees the same rename. The file keeps the source's modification time (status' newest_file_s reads
          old); the live import's stable_s counts from when the session first saw the name, not from that time
--first: copied at once (the Import job needs some to start from); --gain: copied first, beside the movies ("estimate"
or empty: nothing to copy); --with: other files copied first (gain references, defect lists). --arrivals: a line per
movie (index, name, unix time the movie appeared under its name, copy seconds) for measuring the session's lag. The pace
is constant: movie i appears at t0 + i x period (a slow copy is caught up, never skipped).
Then point the Import job of a live session at the target folder (dashboard: Live).
"""
import argparse
import glob
import os
import shutil
import time


def copy_slowly(src: str, dst: str, seconds: float):
    """Write dst from src in ~20 chunks over `seconds` (a file that grows while it is written)."""
    size = os.path.getsize(src)
    step = max(1 << 20, size // 20)
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        while True:
            b = fi.read(step)
            if not b:
                break
            fo.write(b)
            fo.flush()
            time.sleep(seconds / 20)


def temp_name(dst: str) -> str:
    """Where a movie is written before its rename: a hidden name that is not a movie's (no movie extension at the end)."""
    d, b = os.path.split(dst)
    return os.path.join(d, "." + b + ".part")


def arrive(src: str, dst: str, mode: str, seconds: float = 0.0):
    """One movie into the folder: chunks (growing under its name), rename (copied, then renamed) or link (hard link,
    then renamed)."""
    if mode == "chunks":
        copy_slowly(src, dst, seconds)
        return
    tmp = temp_name(dst)
    if os.path.lexists(tmp):
        os.remove(tmp)
    if mode == "link":
        os.link(src, tmp)
    else:
        shutil.copyfile(src, tmp)                  # (modification time now, as a file just written)
    os.replace(tmp, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("target")
    ap.add_argument("--per-min", type=float, default=6.0)
    ap.add_argument("--per-hour", type=float, default=0.0, help="the pace in movies per hour (instead of --per-min)")
    ap.add_argument("--first", type=int, default=2)
    ap.add_argument("--gain", default="")
    ap.add_argument("--mode", choices=("chunks", "rename", "link"), default="chunks")
    ap.add_argument("--with", dest="also", default="", help="a glob of other files copied first (gain references)")
    ap.add_argument("--arrivals", default="", help="a TSV of when each movie appeared")
    ap.add_argument("--skip-existing", action="store_true", help="movies already in the target are skipped (a replay "
                    "going on after an interruption: the pace starts again with the first one missing)")
    a = ap.parse_args()
    movies = sorted(f for f in glob.glob(a.source, recursive=True) if os.path.isfile(f) and "gain" not in os.path.basename(f).lower())
    os.makedirs(a.target, exist_ok=True)
    if a.skip_existing:
        there = [m for m in movies if os.path.exists(os.path.join(a.target, os.path.basename(m)))]
        movies = [m for m in movies if m not in set(there)]
        print(f"{len(there)} movies there already: skipped; {len(movies)} to come", flush=True)
    extra = ([a.gain] if a.gain and a.gain != "estimate" else []) + (sorted(glob.glob(a.also)) if a.also else [])
    for f in extra:
        shutil.copy(f, os.path.join(a.target, os.path.basename(f)))
    period = 3600.0 / a.per_hour if a.per_hour > 0 else 60.0 / a.per_min
    log = open(a.arrivals, "a", buffering=1) if a.arrivals else None
    t0 = time.time()
    for i, m in enumerate(movies):
        dst = os.path.join(a.target, os.path.basename(m))
        if i >= a.first:                           # movie i appears at t0 + (i - first + 1) x period
            wait = t0 + (i - a.first + 1) * period - time.time() - (0.5 * period if a.mode == "chunks" else 0.0)
            if wait > 0:
                time.sleep(wait)
        ts = time.time()
        if i < a.first:
            arrive(m, dst, "link" if a.mode == "link" else "rename")
        else:
            arrive(m, dst, a.mode, 0.5 * period)
        if log:
            log.write(f"{i}\t{os.path.basename(m)}\t{time.time():.2f}\t{time.time() - ts:.2f}\n")
        print(f"{time.time() - t0:7.1f} s  {i + 1}/{len(movies)}  {os.path.basename(m)}", flush=True)
    print(f"done: {len(movies)} movies in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
