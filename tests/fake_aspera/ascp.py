# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A stand-in for IBM Aspera's ascp (tests/test_empiar.py): no network, no key read. It takes the arguments empiar.py
builds (-QT -l RATE -P33001 -k 2 -i KEY --mode=recv --host=H --user=U --file-list=LIST DEST), "fetches" each remote path
/empiar/world_availability/<id>/<rel> from $FAKE_ASCP_ROOT/<id>/<rel> into DEST/<name>, and prints progress lines as ascp
does (name, percent, amount, rate, ETA; carriage returns). -k 2 resumes a partial file.

    FAKE_ASCP_LOG        a file: each call's arguments appended as one JSON line
    FAKE_ASCP_FAIL_ONCE  a flag file: when it does not exist, the first file is written half way, the flag made, and
                         the call fails like a dropped session (exit 1) - the next call resumes it
    FAKE_ASCP_SLEEP      seconds per 64 KiB written (a slow transfer, to stop it)
"""
import json
import os
import sys
import time


def main(argv):
    log = os.environ.get("FAKE_ASCP_LOG")
    if log:
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps(argv) + "\n")
    opts, pos, i = {}, [], 0
    while i < len(argv):
        a = argv[i]
        if a in ("-l", "-k", "-i"):
            opts[a] = argv[i + 1]
            i += 2
            continue
        if a.startswith("--") and "=" in a:
            k, v = a[2:].split("=", 1)
            opts[k] = v
        elif a.startswith("-P"):
            opts["-P"] = a[2:]
        elif a.startswith("-"):
            opts[a] = True
        else:
            pos.append(a)
        i += 1
    if not os.path.isfile(opts.get("-i", "")):
        print("ascp: failed to authenticate, exiting.\nSession Stop (Error: failed to authenticate)")
        return 1
    dest = pos[-1]
    root = os.environ["FAKE_ASCP_ROOT"]
    with open(opts["file-list"], encoding="utf-8") as f:
        srcs = [x.strip() for x in f if x.strip()]
    fail = os.environ.get("FAKE_ASCP_FAIL_ONCE")
    sleep = float(os.environ.get("FAKE_ASCP_SLEEP") or 0)
    total = 0
    for n, src in enumerate(srcs):
        rel = src.split("/empiar/world_availability/", 1)[1]
        local = os.path.join(root, *rel.split("/"))
        data = open(local, "rb").read()
        out = os.path.join(dest, os.path.basename(src))
        have = os.path.getsize(out) if os.path.exists(out) and opts.get("-k") in ("1", "2", "3") else 0
        if have > len(data):
            have = 0
        stop_at = len(data) // 2 if fail and not os.path.exists(fail) and n == 0 else len(data)
        with open(out, "r+b" if have else "wb") as f:
            f.seek(have)
            pos_ = have
            while pos_ < stop_at:
                b = data[pos_:min(pos_ + 65536, stop_at)]
                f.write(b)
                f.flush()
                pos_ += len(b)
                total += len(b)
                pct = int(100 * pos_ / max(len(data), 1))
                sys.stdout.write(f"{os.path.basename(src)}{' ' * 20}{pct:3d}%  {pos_ / 1e6:.1f}MB  80.0Mb/s    00:01 ETA\r")
                sys.stdout.flush()
                if sleep:
                    time.sleep(sleep)
        sys.stdout.write("\n")
        if stop_at < len(data):
            open(fail, "w", encoding="utf-8").close()
            print("Session Stop  (Error: Network connection lost)")
            return 1
    print(f"Completed: {total // 1024}K bytes transferred in 1 seconds\n (80000K bits/sec), in {len(srcs)} files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
