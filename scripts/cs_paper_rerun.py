# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""cryoSPARC jobs of the paper's comparison tables run again under the idle protocol (record
records/benchmarks/program-compare.md): every recorded job made again with its own type, inputs and
parameters, random_seed 1, 2, 3, one job at a time on one GPU, SSD cache on and warm.

    python scripts/cs_paper_rerun.py plan CONFIG            # print the jobs (type, inputs, parameters); makes nothing
    python scripts/cs_paper_rerun.py run CONFIG [--only JNN JNN ...] [--until "YYYY-MM-DD HH:MM"]
    python scripts/cs_paper_rerun.py collect CONFIG --out FILE.json

Runs where cryosparc-tools is logged in to the master. CONFIG (machine-specific, not in the repository):
{"master": URL, "project": "P2", "project_title": ..., "workspace": title, "hostname": worker, "cs_gpu": 3,
 "master_pattern": "cryosparc_master",      # (optional) a command-line pattern of the master's processes
 "uuid": "GPU-...", "ssh": worker host, "gate": "python3 /path/idle_gate.py", "samples": "/path/samples.jsonl",
 "p2_dir": "/path/project", "state": "/path/state.json", "artifacts": "/path/dir",
 "inputs": {"JNN": "JMM", ...},            # recorded import -> import of the same .star and stacks (files kept)
 "sets": {"bgal": ["JNN", "JNN", ...], ...}, "seeds": [1, 2, 3]}

Per job: the gate (scripts/idle_gate.py `wait`: 5 min of 10-s samples, 1-min load < 8, no compute process on any
GPU, no failed query) before it is queued, the same rule over its run (`judge`, the job's own worker process on the
configured GPU allowed), and the cache state from its event log. A job counts when it completed, the run kept the
rule, its worker sat on the configured GPU and its cache was warm (no misses); otherwise it is kept in the record
with the reason and made again (at most 3 attempts). Before the first timed job of a particle set, one untimed
Cache Particles on SSD job warms the cache. Time = started_at to completed_at of the job record (the process time of
the paper's tables), with queued_at to completed_at and the driver's wall clock beside it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shlex
import subprocess
import sys
import time

MAX_ATTEMPTS = 3
NO_PARTICLES = ("patch_motion_correction_multi", "patch_ctf_estimation_multi")   # read no particles: no SSD cache


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


class State:
    def __init__(self, path):
        self.path = path
        self.d = json.load(open(path)) if os.path.exists(path) else {"jobs": {}, "notes": []}

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.d, f, indent=1, default=str)
        os.replace(tmp, self.path)

    def note(self, text):
        self.d["notes"].append(dict(t=time.strftime("%F %T"), text=text))
        self.save()
        log("NOTE", text)


def ssh(cfg, cmd, timeout=900):
    for k in range(5):
        try:
            r = subprocess.run(["ssh", "-n", "-o", "BatchMode=yes", "-o", "LogLevel=ERROR", "-o",
                                "ServerAliveInterval=30", cfg["ssh"], cmd], capture_output=True, text=True,
                               timeout=timeout)
            if r.returncode == 0:
                return r.stdout
            err = r.stderr[-300:]
        except subprocess.TimeoutExpired:
            err = "timeout"
        log(f"ssh failed ({err.strip()}), retry {k + 1}")
        time.sleep(30)
    raise RuntimeError(f"ssh failed: {cmd[:120]}")


def recorded(cfg, uid):
    """Type, inputs and user-set parameters of a recorded job, from its job.json in the project folder."""
    d = json.loads(ssh(cfg, f"cat {shlex.quote(cfg['p2_dir'])}/{uid}/job.json"))
    conns = {}
    for g in d.get("input_slot_groups") or []:
        conns[g["name"]] = [(c["job_uid"], c["group_name"]) for c in g.get("connections", [])]
    if not conns:                                    # v5 job.json: spec.inputs (records/jobs: inputs, its connections)
        for name, lst in (d.get("spec", {}).get("inputs") or d.get("inputs") or {}).items():
            lst = lst.get("connections") or [] if isinstance(lst, dict) else lst
            conns[name] = [(c["job_uid"], c["output"]) for c in lst]
    typ = d.get("job_type") or d.get("spec", {}).get("type") or d.get("type")
    params = _recorded_params(cfg, d, typ)
    return dict(uid=uid, type=typ, title=d.get("title"), connections=conns, params=params, version=d.get("version"))


FCROP = {"1": 1.0, "3/4": 0.75, "1/2": 0.5, "1/4": 0.25, "1/8": 0.125, "1/16": 0.0625}   # older job.json spelling


def _recorded_params(cfg, d, typ):
    """User-set parameters of a recorded job.json, in the values the current master accepts."""
    if "params_spec" in d:
        params = {k: v["value"] for k, v in (d.get("params_spec") or {}).items() if isinstance(v, dict) and "value" in v}
    else:                                            # newer job.json: every value; keep those that differ from default
        dflt = register_defaults(cfg, typ)
        params = {k: v for k, v in (d.get("spec", {}).get("params") or {}).items()
                  if v is not None and k not in ("random_seed", "random_seed_default") and k in dflt and v != dflt[k]}
    if isinstance(params.get("output_fcrop_factor"), str):
        params["output_fcrop_factor"] = FCROP[params["output_fcrop_factor"]]
    return params


_REG = {}


def register_defaults(cfg, typ):
    """Default parameter values of a job type, from the master's job register."""
    if typ not in _REG:
        from cryosparc.tools import CryoSPARC
        c = CryoSPARC(cfg["master"])
        for sp in c.api.job_register().specs:
            if getattr(sp, "type", None) == typ:
                _REG[typ] = {k: (v.get("default") if isinstance(v, dict) else getattr(v, "default", None))
                             for k, v in dict(sp.params).items()}
    return _REG[typ]


def utc(x):
    if x is None:
        return None
    if isinstance(x, str):
        x = dt.datetime.fromisoformat(x.replace("Z", "+00:00"))
    if x.tzinfo is None:
        x = x.replace(tzinfo=dt.timezone.utc)
    return x


CACHE_RX = {k: re.compile(k + r"\s*│\s*([\d.]+\s*\w+)") for k in ("Hits", "Misses", "Acquired", "Required")}


def _bytes(s):
    n, u = s.split()
    return float(n) * {"B": 1, "KiB": 2 ** 10, "MiB": 2 ** 20, "GiB": 2 ** 30, "TiB": 2 ** 40}[u]


def parse_events(ev):
    """Cache state and other facts from a job's event log (scripts/referee_cryosparc.py's reading)."""
    out = dict(cache=None)
    texts = [(e.created_at, str(getattr(e, "text", ""))) for e in ev]
    for t, x in texts:
        if "SSD cache ACTIVE" in x:
            c = {k: rx.search(x).group(1) for k, rx in CACHE_RX.items() if rx.search(x)}
            if "Hits" not in c or "Misses" not in c:          # a table this reading does not understand: not warm
                state = "unparsed"
            else:
                hits, miss = _bytes(c["Hits"]), _bytes(c["Misses"])
                state = "warm" if miss == 0 else ("cold" if hits == 0 else "partial")
            act = re.search(r"Active jobs:\s*(.*)", x)
            out["cache"] = dict(state=state, hits=c.get("Hits"), misses=c.get("Misses"),
                                active_jobs=act.group(1).strip() if act else None)
            break
    if out["cache"] is None:
        out["cache"] = dict(state="none", text="no SSD cache table in the event log")
    for t, x in texts:
        m = re.search(r"GPU\s+\[([\d, ]+)\]", x)
        if "Resources" in x and m:
            out["gpus_allocated"] = [int(v) for v in m.group(1).split(",")]
            break
    tot = [x for _, x in texts if "Job complete. Total time" in x]
    out["total_time_text"] = tot[-1] if tot else None
    out["seed_lines"] = [x[:200] for _, x in texts if "random seed" in x.lower()][:2]
    its = [x for _, x in texts if re.search(r"(Start of|Start) [Ii]teration \d+|Iteration \d+ of", x)]
    out["iteration_lines"] = len(its)
    return out


class CS:
    def __init__(self, cfg, st):
        from cryosparc.tools import CryoSPARC
        self.cfg, self.st = cfg, st
        self.c = CryoSPARC(cfg["master"])
        self.P = cfg["project"]
        assert self.c.find_project(self.P).model.title == cfg["project_title"], "wrong project"
        self.W = st.d.get("workspace")
        if not self.W:
            for w in self.c.find_workspaces(self.P):
                if w.model.title == cfg["workspace"]:
                    self.W = w.uid
            if not self.W:
                self.W = self.c.create_workspace(self.P, cfg["workspace"]).uid
            st.d["workspace"] = self.W
            st.save()
        os.makedirs(cfg["artifacts"], exist_ok=True)
        self.until = None

    def gate(self):
        out = ssh(self.cfg, f"{self.cfg['gate']} wait {self.cfg['samples']}", timeout=7 * 86400)
        return json.loads(out.strip().splitlines()[-1])

    def judge(self, uid, t0, t1):
        # the job's own processes (its uid and project in the command line of the process or a parent) and, for CPU
        # only, the master's processes (their command lines name the master install); any other cryoSPARC job is
        # foreign
        job = rf"(--job[ =]{uid}\b|\b{self.P}\b.*\b{uid}\b|\b{uid}\b.*\b{self.P}\b)"
        rx = f"{job}|{self.cfg.get('master_pattern', 'cryosparc_master')}"
        out = ssh(self.cfg, f"{self.cfg['gate']} judge {self.cfg['samples']} {t0:.1f} {t1:.1f} "
                            f"--own-pattern {shlex.quote(rx)} --uuid {self.cfg['uuid']}")
        return json.loads(out.strip().splitlines()[-1])

    def make(self, typ, conns, params, title, gpu=True):
        j = self.c.create_job(self.P, self.W, typ, connections=conns, params=params, title=title)
        with open(os.path.join(self.cfg["artifacts"], "calls.jsonl"), "a") as f:
            f.write(json.dumps(dict(uid=j.uid, call="create_job", type=typ, connections=conns, params=params,
                                    title=title, gpus=[self.cfg["cs_gpu"]] if gpu else None,
                                    made=time.strftime("%F %T")), default=str) + "\n")
        return j

    def queue_wait(self, j, gpu=True):
        t_q = time.time()
        if gpu:
            j.queue(hostname=self.cfg["hostname"], gpus=[int(self.cfg["cs_gpu"])])
        else:
            j.queue(hostname=self.cfg["hostname"])
        status = j.wait_for_done()
        return str(status), t_q, time.time()

    def warm(self, name, parts):
        key = f"warm_{name}"
        r = self.st.d["jobs"].get(key)
        if r and r.get("status") == "completed":
            return
        j = self.make("cache_particles", {"particles": [tuple(parts)]}, {}, f"warm-up {name} (untimed)", gpu=False)
        log(f"[warm] {name} {j.uid} queued")
        status, t_q, t_e = self.queue_wait(j, gpu=False)
        m = self.c.find_job(self.P, j.uid).model
        self.st.d["jobs"][key] = dict(uid=j.uid, status=status, started_at=str(m.started_at),
                                      completed_at=str(m.completed_at), wall_s=round(t_e - t_q, 1))
        self.st.save()
        log(f"[warm] {name} {j.uid} {status} {round(t_e - t_q)} s")
        if status != "completed":
            raise RuntimeError(f"warm-up of {name} ({j.uid}) {status}: no timed job on an unwarmed cache")

    def timed(self, key, rec, seed):
        jobs = self.st.d["jobs"]
        r = jobs.get(key) or dict(attempts=[])
        if r.get("valid"):
            return r
        conns = {}
        for slot, lst in rec["connections"].items():
            conns[slot] = [(self.cfg["inputs"].get(u, u), g) for u, g in lst]
        conns = {k: v for k, v in conns.items() if v}
        params = dict(rec["params"])
        if "random_seed" in register_defaults(self.cfg, rec["type"]):
            params["random_seed"] = int(seed)
        while len(r["attempts"]) < MAX_ATTEMPTS:
            g = self.gate()
            if self.until and time.time() > self.until:
                self.st.note(f"deadline reached while {key} waited at the gate")
                return r
            j = self.make(rec["type"], conns, params, f"{rec['uid']} rerun seed {seed}")
            log(f"[cs] {key} {j.uid} queued (gate waited {g.get('waited_s')} s)")
            status, t_q, t_e = self.queue_wait(j)
            m = self.c.find_job(self.P, j.uid).model
            t0, t1 = utc(m.started_at), utc(m.completed_at)
            sec = (t1 - t0).total_seconds() if t0 and t1 else None
            qa = utc(getattr(m, "queued_at", None))
            ev = list(self.c.api.jobs.get_event_logs(self.P, j.uid))
            pe = parse_events(ev)
            time.sleep(15)
            jd = self.judge(j.uid, t0.timestamp(), t1.timestamp()) if t0 and t1 else dict(breaks=["no times"])
            why = list(jd["breaks"])
            if status != "completed":
                why.append(f"status {status}")
            if not (pe["cache"]["state"] == "warm" or (pe["cache"]["state"] == "none" and rec["type"] in NO_PARTICLES)):
                why.append(f"cache {pe['cache']['state']} (misses {pe['cache'].get('misses')})")
            own = (jd.get("summary") or {}).get("own_process_gpus")
            if own != [self.cfg["uuid"]]:
                why.append(f"worker process seen on {own}")
            a = dict(uid=j.uid, status=status, seed=seed, started_at=str(t0), completed_at=str(t1), seconds=sec,
                     queued_to_completed_s=(t1 - qa).total_seconds() if qa and t1 else None,
                     wall_s=round(t_e - t_q, 1), gate=g, during=jd.get("summary"), breaks=why, valid=not why,
                     events=pe, version=getattr(m, "version", None),
                     params_used={k: v for k, v in m.spec.params.model_dump().items() if v is not None})
            r["attempts"].append(a)
            r.update(orig=rec["uid"], type=rec["type"], seed=seed, connections=conns, params=params)
            if not why:
                r.update(valid=True, uid=j.uid, seconds=sec)
            jobs[key] = r
            self.st.save()
            subprocess.run(["scp", "-q", f"{self.cfg['ssh']}:{self.cfg['p2_dir']}/{j.uid}/job.json",
                            os.path.join(self.cfg["artifacts"], f"{j.uid}_{key}.job.json")])
            log(f"[cs] {key} {j.uid} {status} {sec} s cache={pe['cache']['state']} "
                f"load_max={(jd.get('summary') or {}).get('load1_max')} {'VALID' if not why else 'INVALID ' + str(why)}")
            if status != "completed" and len(r["attempts"]) >= 2:
                break
            if not why:
                try:
                    self.c.api.jobs.clear_intermediate_results(self.P, j.uid)
                except Exception as e:  # noqa: BLE001
                    self.st.note(f"clear_intermediate_results {j.uid}: {type(e).__name__}: {e}")
                return r
        self.st.note(f"{key}: no valid run in {len(r['attempts'])} attempts")
        return r


def load_cfg(path):
    return json.load(open(path))


def rec_of(cfg, item):
    """A recorded job's uid, or a job given in full: {"key", "type", "connections": {slot: [[uid, output]]},
    "params", "title"} (a new arm, e.g. ab initio in C1)."""
    if isinstance(item, str):
        return recorded(cfg, item)
    return dict(uid=item["key"], type=item["type"], title=item.get("title", item["key"]), version=None,
                connections={k: [tuple(x) for x in v] for k, v in item["connections"].items()},
                params=dict(item.get("params") or {}))


def key_of(item):
    return item if isinstance(item, str) else item["key"]


def cmd_plan(a, cfg):
    for name, uids in cfg["sets"].items():
        for uid in uids:
            rec = rec_of(cfg, uid)
            conns = {k: [(cfg["inputs"].get(u, u), g) for u, g in v] for k, v in rec["connections"].items() if v}
            print(name, uid, rec["type"], rec["title"], conns, rec["params"], rec["version"])


def cmd_run(a, cfg):
    st = State(cfg["state"])
    cs = CS(cfg, st)
    until = dt.datetime.strptime(a.until, "%Y-%m-%d %H:%M").timestamp() if a.until else None
    cs.until = until
    for name, uids in cfg["sets"].items():
        todo = [key_of(u) for u in uids if not a.only or key_of(u) in a.only]
        if not todo:
            continue
        recs = {key_of(u): rec_of(cfg, u) for u in uids if key_of(u) in todo}
        st.d.setdefault("recorded", {}).update(recs)
        st.save()
        parts = next((v[0] for v in recs[todo[0]]["connections"].values() if v and "particles" in v[0][1]), None)
        if parts:
            cs.warm(name, (cfg["inputs"].get(parts[0], parts[0]), parts[1]))
        for u in todo:
            for s in cfg["seeds"]:
                key = f"{u}_s{s}"
                if until and time.time() > until:
                    st.note(f"deadline reached before {key}")
                    return
                cs.timed(key, recs[u], s)
    log("all done")


def public_breaks(why):
    """Break reasons without GPU UUIDs, pids or command lines (for a record)."""
    out = []
    for x in why:
        if x.startswith("other compute process"):
            out.append("another program's compute process on a GPU of the machine during the run")
        elif x.startswith("worker process seen on"):
            out.append("the job's worker process not seen on the configured GPU")
        else:
            out.append(re.sub(r"GPU-[0-9a-f-]+", "<gpu>", x))
    return out


def cmd_collect(a, cfg):
    if not a.out:
        raise SystemExit("collect needs --out FILE.json")
    import statistics
    st = State(cfg["state"])
    rows = []
    for name, uids in cfg["sets"].items():
        for u in map(key_of, uids):
            runs = [st.d["jobs"].get(f"{u}_s{s}") for s in cfg["seeds"]]
            ok = [r for r in runs if r and r.get("valid")]
            secs = [r["seconds"] for r in ok]
            rows.append(dict(set=name, recorded_job=u, type=(runs[0] or {}).get("type"), n=len(ok),
                             median_s=statistics.median(secs) if secs else None,
                             range_s=[min(secs), max(secs)] if secs else None,
                             runs=[dict(seed=r["seed"], job=r.get("uid"), seconds=r.get("seconds"),
                                        attempts=[dict(job=x["uid"], seconds=x["seconds"], valid=x["valid"],
                                                       breaks=public_breaks(x["breaks"]),
                                                       cache=x["events"]["cache"]["state"],
                                                       load1_max=(x.get("during") or {}).get("load1_max"),
                                                       gate_waited_s=(x.get("gate") or {}).get("waited_s"))
                                                  for x in r["attempts"]]) for r in runs if r]))
    out = dict(rows=rows, notes=st.d["notes"], warm={k: v for k, v in st.d["jobs"].items() if k.startswith("warm_")})
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    for r in rows:
        print(r["set"], r["recorded_job"], r["type"], r["n"], r["median_s"], r["range_s"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "run", "collect"])
    ap.add_argument("config")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--until")
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    {"plan": cmd_plan, "run": cmd_run, "collect": cmd_collect}[a.cmd](a, cfg)


if __name__ == "__main__":
    main()
