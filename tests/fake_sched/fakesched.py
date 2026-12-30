# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Stand-ins for the commands of batch schedulers (Slurm sbatch / squeue / sacct / scancel, LSF bsub / bjobs / bkill,
PBS and SGE qsub / qstat / qdel / qacct) for the cluster tests: a submitted script runs in the background on this
machine, and the status commands report it in each scheduler's own format. The shims next to this file (sbatch, ...)
call it; tests put this folder first on PATH.

    FAKE_SCHED_DIR      where the jobs' records are kept (required)
    FAKE_SCHED_FLAVOR   pbs (default) or sge: which scheduler qsub / qstat / qdel stand for
    FAKE_SCHED_PENDING  seconds a job stays pending before it starts (default 0.5); @FILE: pending until FILE exists
                        (a test says when, whatever the machine's load)
    FAKE_SCHED_KILL     REASON:SECONDS - every job submitted while it is set is killed after that long running, as
                        the scheduler does it (TIMEOUT / OUT_OF_MEMORY / NODE_FAIL; LSF: TERM_RUNLIMIT ...);
                        REASON:@FILE - killed once FILE exists (a test says when, whatever the machine's load)
    FAKE_SCHED_STUCK    1: a job submitted while it is set is dispatched to fakenode1 ("running") and never
                        started there (a broken node) - unless its script leaves fakenode1 out (LSF
                        select[hname!='fakenode1'], Slurm --exclude=fakenode1): then it runs on fakenode2
A script that names its nodes (LSF -m "a b", Slurm --nodelist=a / -w a, PBS host=a in the select line, SGE -l h=a|b)
runs on the first of them, one that leaves nodes out (LSF select[hname!=...], Slurm --exclude=, SGE h=!(...)) on the
first of fakenode1..3 it does not leave out (nodes_asked; with FAKE_SCHED_STUCK "stuck" only when that is fakenode1).
Refused as the schedulers do: a Slurm --exclude naming a node neither fakenode1..3 nor in sinfo's list, a job-wide
PBS -l host=.
    FAKE_SCHED_PEND_REASON  LSF pend_reason of pending jobs (bjobs -o "... pend_reason")
    FAKE_SCHED_NO_GPUS  1: LSF's lshosts -gpu / lsload -gpuload list no GPUs (a site whose LSF does not count them)
A record a test writes itself ({id, name, state, user, elements: {index: {state, name}}} in FAKE_SCHED_DIR/<id>.json)
with state SUSPENDED is listed as suspended (bjobs SSUSP, squeue SUSPENDED). The run-state questions (runstate.py):
bjobs -o "jobid stat user job_name ..." [id or id[index]], squeue -o "%A|%T|%u|%j", sacct -o JobIDRaw,State,User,JobName
[-M cluster] (a Slurm array task: a record with array and index, its own id in id; %i / JobID print <array>_<index>), lsid and scontrol show config (cluster FAKE_SCHED_CLUSTER, default fakecluster); PBS qstat -f -x
id[index] (a subjob: its element), SGE qacct -j with taskid / owner / start_time (records with elements or start).
FAKE_SCHED_LOST=1: sbatch / bsub / qsub take the job and then fail as a submit command whose answer was lost does
("Socket timed out on send/recv operation", exit 1); FAKE_SCHED_LOST=refused: the same message, the job not taken.
Unfinished jobs by name: squeue --name=NAME, bjobs -J NAME, qselect -N NAME (-u USER: that user's; a record's own
"user" else the caller; -o with %j / job_name: "id|name" lines).
FAKE_SCHED_FAIL=cmd,...: those commands fail as an unreachable qmaster does. FAKE_SCHED_PURGED: squeue answers "Invalid
job id specified" for an ended job (no longer held); sacct -S leaves out records whose end is before it.
A job's own time limit (--time, -W, walltime, h_rt) is enforced too (TIMEOUT). The node lists of a GPU survey (sinfo,
lshosts, lsload, bhosts, bqueues, bmgroup, pbsnodes, qhost) answer with fixed nodes (survey())."""
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time

D = os.environ.get("FAKE_SCHED_DIR") or sys.exit("FAKE_SCHED_DIR is not set")
os.makedirs(D, exist_ok=True)
NODE = "fakenode1"
CLUSTER = os.environ.get("FAKE_SCHED_CLUSTER", "fakecluster")


def _path(i):
    return os.path.join(D, f"{i}.json")


def load(i):
    try:
        with open(_path(i), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def save(r):
    tmp = _path(r["id"]) + f".tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(r, f)
    os.replace(tmp, _path(r["id"]))


def update(i, **kw):
    with open(os.path.join(D, "lock"), "a", encoding="utf-8") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        r = load(i)
        r.update(kw)
        save(r)
        return r


def new_id():
    with open(os.path.join(D, "lock"), "a", encoding="utf-8") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        p = os.path.join(D, "counter")
        n = int(open(p, encoding="utf-8").read()) + 1 if os.path.exists(p) else 1001
        open(p, "w", encoding="utf-8").write(str(n))
        return n


def seconds(t):
    """--time / -W / walltime / h_rt values in seconds (None: none)."""
    if not t:
        return None
    t = t.strip()
    days = 0
    if "-" in t:
        a, t = t.split("-", 1)
        days = int(a)
    p = [int(x) for x in t.split(":")]
    if len(p) == 1:
        return 60 * p[0] + 86400 * days
    if len(p) == 2:
        return 3600 * p[0] + 60 * p[1] + 86400 * days
    return 3600 * p[0] + 60 * p[1] + p[2] + 86400 * days


def _words(s, escapes):
    """A directive line's arguments as the schedulers read them: double quotes group (and are dropped), sbatch also
    takes backslash escapes."""
    out, cur, quoted, esc, any_ = [], [], False, False, False
    for c in s:
        if esc:
            cur.append(c)
            esc = False
        elif escapes and c == "\\":
            esc, any_ = True, True
        elif c == '"':
            quoted, any_ = not quoted, True
        elif c.isspace() and not quoted:
            if cur or any_:
                out.append("".join(cur))
            cur, any_ = [], False
        else:
            cur.append(c)
            any_ = True
    if cur or any_:
        out.append("".join(cur))
    return out


def directives(text, kind):
    """(log, workdir, name, time limit s) from the script's scheduler lines."""
    pre = dict(slurm="#SBATCH", lsf="#BSUB", pbs="#PBS", sge="#$")[kind]
    opts = []
    for line in text.splitlines():
        if line.startswith(pre + " "):
            opts += _words(line[len(pre):], kind == "slurm")
    get = {}
    k = 0
    while k < len(opts):
        o = opts[k]
        if "=" in o and o.startswith("--"):
            a, b = o.split("=", 1)
            get[a] = b
        elif o.startswith("-") and k + 1 < len(opts) and not opts[k + 1].startswith("-"):
            get.setdefault(o, opts[k + 1])
            if o == "-l":
                for kv in opts[k + 1].split(","):
                    if "=" in kv:
                        a, b = kv.split("=", 1)
                        get["l:" + a] = b
            k += 1
        k += 1
    if kind == "slurm":
        return get.get("--output"), get.get("--chdir"), get.get("--job-name", "job"), seconds(get.get("--time"))
    if kind == "lsf":
        w = get.get("-W")
        return get.get("-o"), get.get("-cwd"), get.get("-J", "job"), seconds(w) if w else None
    if kind == "pbs":
        return get.get("-o"), None, get.get("-N", "job"), seconds(get.get("l:walltime"))
    return get.get("-o"), get.get("-wd"), get.get("-N", "job"), seconds(get.get("l:h_rt"))


NODES = ["fakenode1", "fakenode2", "fakenode3"]          # the nodes this scheduler runs jobs on, in its order of choice


def known_nodes():
    """Every node name this scheduler takes: its own, and the ones its node list (sinfo) shows."""
    return NODES + [x.split("|")[0] for x in SINFO.splitlines() if x.split("|")[0] not in NODES]


def nodes_asked(text, kind):
    """(the nodes a script lets the job run on, in the order this scheduler tries them; an error the scheduler gives
    for the whole submission, or ""): LSF -m "a b" and select[hname!='a'], Slurm --nodelist=a / -w a and --exclude=a,b
    (a name it does not know refused, as sbatch does: "Invalid node name specified"), PBS host= inside the select line
    (a job-wide -l host= refused: not a PBS Pro resource), SGE -l h=a|b and h=!(a|b)."""
    pre = dict(slurm="#SBATCH", lsf="#BSUB", pbs="#PBS", sge=r"#\$")[kind]
    lines = [x for x in text.splitlines() if re.match(pre + r"\s", x)]
    named, out = None, set()
    for x in lines:
        m = (re.search(r"""\s-m\s+"?([\w. -]+?)"?\s*$""", x) if kind == "lsf" else
             re.search(r"\s(?:--nodelist=|-w\s+)([\w.-]+)", x) if kind == "slurm" else
             re.search(r"\s-l\s+select=\S*?host=([\w.-]+)", x) if kind == "pbs" else
             re.search(r"\s-l\s+h=([\w.|-]+)\s*$", x))
        if m:
            named = re.split(r"[\s|]+", m.group(1).strip())
        if kind == "pbs" and re.search(r"\s-l\s+host=", x):
            return [], "qsub: Unknown resource Resource_List.host"
        m = re.search(r"\s--exclude=(\S+)", x) if kind == "slurm" else None
        if m:
            bad = [h for h in m.group(1).split(",") if h not in known_nodes()]
            if bad:
                return [], "sbatch: error: Batch job submission failed: Invalid node name specified"
            out |= set(m.group(1).split(","))
        out |= set(re.findall(r"hname!='?([\w.-]+)", x)) if kind == "lsf" else set()
        m = re.search(r"\sh=!\(([\w.|-]+)\)", x) if kind == "sge" else None
        if m:
            out |= set(m.group(1).split("|"))
    allowed = [h for h in (named or NODES) if h not in out]
    return (allowed, "") if allowed else ([], "no node left to run the job on")


def submit(kind, script_path=None):
    text = open(script_path, encoding="utf-8").read() if script_path else sys.stdin.read()
    if not text.startswith("#!"):
        print("error: not a script", file=sys.stderr)
        return 1
    if os.environ.get("FAKE_SCHED_LOST") == "refused":   # not taken, and the same message
        print("error: Batch job submission failed: Socket timed out on send/recv operation", file=sys.stderr)
        return 1
    i = new_id()
    log, wd, name, limit = directives(text, kind)
    sp = os.path.join(D, f"{i}.sh")
    with open(sp, "w", encoding="utf-8") as f:
        f.write(text)
    kill = os.environ.get("FAKE_SCHED_KILL", "")
    allowed, why = nodes_asked(text, kind)
    if why:                                              # (as the scheduler refuses the whole submission)
        print(why, file=sys.stderr)
        return 1
    r = dict(id=i, kind=kind, name=name, script=sp, log=log or os.path.join(wd or os.getcwd(), f"job.{i}.out"),
             workdir=wd or (os.path.dirname(script_path) if script_path else os.getcwd()), limit=limit,
             state="PENDING", submitted=time.time(), kill=kill, pending=_pending(os.environ.get("FAKE_SCHED_PENDING", "0.5")),
             allowed=allowed, node_ok=allowed[0])
    r["stuck"] = bool(os.environ.get("FAKE_SCHED_STUCK")) and r["node_ok"] == NODE
    save(r)
    subprocess.Popen([sys.executable, os.path.abspath(__file__), "_watch", str(i)], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    flavor = os.environ.get("FAKE_SCHED_FLAVOR", "pbs")
    if os.environ.get("FAKE_SCHED_LOST"):                # taken, the answer lost on its way
        print("error: Batch job submission failed: Socket timed out on send/recv operation", file=sys.stderr)
        return 1
    if kind == "slurm":
        print(f"Submitted batch job {i}")
    elif kind == "lsf":
        print(f"Job <{i}> is submitted to queue <normal>.")
    elif flavor == "sge":
        print(f'Your job {i} ("{name}") has been submitted')
    else:
        print(f"{i}.fakeserver")
    return 0


def _pending(v):
    return v if v.startswith("@") else float(v)


def watch(i):
    r = load(i)
    if isinstance(r["pending"], str):                    # @FILE: until the test makes it (or an hour)
        t0 = time.time()
        while not os.path.exists(r["pending"][1:]) and time.time() - t0 < 3600:
            time.sleep(0.1)
    else:
        time.sleep(r["pending"])
    if load(i)["state"] != "PENDING":
        return
    if r.get("stuck"):                                   # dispatched, never started: "running" until cancelled
        update(i, state="RUNNING", node=NODE, start=time.time(), pid=None)
        while load(i)["state"] == "RUNNING":
            time.sleep(0.2)
        update(i, end=time.time())
        return
    env = dict(os.environ, SLURM_JOB_ID=str(i), LSB_JOBID=str(i), PBS_JOBID=f"{i}.fakeserver", JOB_ID=str(i))
    os.makedirs(os.path.dirname(os.path.abspath(r["log"])), exist_ok=True)
    out = open(r["log"], "ab")
    p = subprocess.Popen(["bash", r["script"]], cwd=r["workdir"] if os.path.isdir(r["workdir"]) else None, env=env,
                         stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    update(i, state="RUNNING", pid=p.pid, node=r.get("node_ok") or NODE, start=time.time())
    kill_reason, kill_after = (r["kill"].split(":", 1) + ["0"])[:2] if r["kill"] else (None, None)
    fuse = kill_after[1:] if kill_after and kill_after.startswith("@") else None
    t0 = time.time()
    why = None
    while p.poll() is None:
        el = time.time() - t0
        if r["limit"] is not None and el > r["limit"]:
            why = "TIMEOUT"
        elif kill_reason and (os.path.exists(fuse) if fuse else el > float(kill_after)):
            why = kill_reason
        if why:
            try:
                os.killpg(p.pid, signal.SIGTERM)
                time.sleep(1.0)
                os.killpg(p.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):   # macOS: EPERM once the group's leader has exited
                pass
            p.wait()
            break
        time.sleep(0.1)
    code = p.wait()
    cur = load(i)
    if cur["state"] == "CANCELLED":
        update(i, end=time.time(), exit=code)
        return
    if why:
        update(i, state=why, end=time.time(), exit=code)
    else:
        update(i, state="COMPLETED" if code == 0 else "FAILED", end=time.time(), exit=code)


def cancel(i):
    r = load(i)
    if r is None:
        print(f"error: job {i} does not exist", file=sys.stderr)
        return 1
    if r["state"] == "RUNNING":
        update(i, state="CANCELLED")
        try:
            os.killpg(r["pid"], signal.SIGTERM)
        except (ProcessLookupError, PermissionError, KeyError, TypeError):
            pass
    elif r["state"] == "PENDING":
        update(i, state="CANCELLED", end=time.time())
    return 0


def slurm_id(r, raw):
    """A job's id as squeue %A / sacct JobIDRaw (raw: an array task's own id) or %i / JobID (<array>_<index>) print it."""
    return r["id"] if raw or not r.get("array") else f"{r['array']}_{r['index']}"


def ids_of(args):
    out = []
    for a in args:
        for x in re.split(r"[,\s]+", a):
            m = re.match(r"^(\d+)", x)
            if m:
                out.append(int(m.group(1)))
    return out


ACTIVE = ("PENDING", "RUNNING")
LSF = dict(PENDING="PEND", RUNNING="RUN", COMPLETED="DONE", SUSPENDED="SSUSP")     # (SUSPENDED: a record a test
#                                                                   writes itself - a job bstop / scontrol suspend held)
LSF_TERM = dict(TIMEOUT="TERM_RUNLIMIT: job killed after reaching LSF run time limit.",
                OUT_OF_MEMORY="TERM_MEMLIMIT: job killed after reaching LSF memory usage limit.",
                CANCELLED="TERM_OWNER: job killed by owner.", NODE_FAIL="TERM_UNKNOWN: host failure.")
PBS_EXIT = dict(TIMEOUT=-29, OUT_OF_MEMORY=-27, CANCELLED=271, NODE_FAIL=-3)


# the nodes' GPUs as each scheduler lists them (lanes.survey_command: sinfo, lshosts / lsload / bhosts / bqueues /
# bmgroup, pbsnodes, qhost); FAKE_SCHED_NO_GPUS=1: LSF that counts no GPUs (lshosts / lsload print their headers only)
SINFO = """node01|gpu*|gpu:rtx4500ada:4(S:0-1)|idle|64|515000
node01|all|gpu:rtx4500ada:4(S:0-1)|idle|64|515000
node02|gpu*|gpu:a5000:4|mix|64|257000
node03|gpu*|gpu:2080ti:4,gpu:titan:1|down*|40|192000
cpu01|cpu|(null)|idle|128|512000"""
LSHOSTS = """HOST_NAME                       gpu_id                     gpu_model   gpu_driver   gpu_factor      numa_id
gpunode1                             0  NVIDIARTX4500AdaGeneration       550.54          8.9            0
                                     1  NVIDIARTX4500AdaGeneration       550.54          8.9            0
                                     2  NVIDIARTX4500AdaGeneration       550.54          8.9            0
                                     3  NVIDIARTX4500AdaGeneration       550.54          8.9            0
gpunode9                             0       NVIDIARTXA5000       550.54          8.6            0
                                     1       NVIDIARTXA5000       550.54          8.6            1"""
LSLOAD = """HOST_NAME       gpuid   gpu_model   gpu_mode  gpu_temp   gpu_ecc  gpu_ut  gpu_mut gpu_mtotal gpu_mused   gpu_pstate   gpu_status   gpu_error
gpunode1            0 NVIDIARTX4500AdaGeneration 0.0 35C 0.0 0% 0% 23.9G 0M 8 ok -
                    1 NVIDIARTX4500AdaGeneration 0.0 35C 0.0 0% 0% 23.9G 0M 8 ok -
                    2 NVIDIARTX4500AdaGeneration 0.0 35C 0.0 0% 0% 23.9G 0M 8 ok -
                    3 NVIDIARTX4500AdaGeneration 0.0 35C 0.0 0% 0% 23.9G 0M 8 ok -
gpunode9            0 NVIDIARTXA5000 0.0 33C 0.0 0% 0% 24G 0M 8 ok -
                    1 NVIDIARTXA5000 0.0 33C 0.0 0% 0% 24G 0M 8 ok -"""
BHOSTS = """HOST_NAME          STATUS          JL/U    MAX  NJOBS    RUN  SSUSP  USUSP    RSV
gpunode1           ok              -       64      0      0      0      0      0
gpunode6           closed_Full     -       40     40     40      0      0      0
gpunode9           ok              -       64      0      0      0      0      0
login1             closed_Adm      -        8      0      0      0      0      0"""
BQUEUES = """QUEUE: cryosparc
  -- GPU jobs, exclusive process

PARAMETERS/STATISTICS
PRIO NICE STATUS          MAX JL/U JL/P JL/H NJOBS  PEND   RUN SSUSP USUSP  RSV PJOBS
 30    0  Open:Active       -    -    -    -     0     0     0     0     0    0     0

USERS: all
HOSTS:  gpu_hosts/ gpunode6+2
RES_REQ:  span[hosts=1]"""
BMGROUP = """GROUP_NAME    HOSTS
gpu_hosts    gpunode1 gpunode9
cpu_hosts    login1"""
PBSNODES = """pnode01
     Mom = pnode01
     state = free
     pcpus = 32
     resources_available.ngpus = 4
     resources_available.gpu_model = a100_80gb
     resources_available.Qlist = gpu

pnode02
     state = job-busy
     np = 16
     gpus = 2
     gpu_status = gpu[1]=gpu_id=0000:84:00.0;gpu_product_name=Tesla K80;gpu_fb_memory_total=11519 MiB,gpu[0]=gpu_id=0000:83:00.0;gpu_product_name=Tesla K80;gpu_fb_memory_total=11519 MiB,driver_ver=470.57.02

pnode03
     state = free
     resources_available.ngpus = 0
     resources_available.Qlist = cpu
"""
QHOST = """HOSTNAME                ARCH         NCPU NSOC NCOR NTHR  LOAD  MEMTOT  MEMUSE  SWAPTO  SWAPUS
----------------------------------------------------------------------------------------------
global                  -               -    -    -    -     -       -       -       -       -
snode01                 lx-amd64       32    2   16   32  0.50  251.8G   10.2G    4.0G     0.0
   gpu.q                BIP   0/0/32
    hc:gpu=4.000000
    hl:arch=lx-amd64
snode02                 lx-amd64       16    1    8   16     -  125.8G       -    4.0G       -
   gpu.q                BIP   0/0/16
    hc:gpu=2.000000
snode03                 lx-amd64       16    1    8   16  0.10  125.8G    1.0G    4.0G     0.0
   all.q                BIP   0/0/16
    hl:arch=lx-amd64"""


def survey(cmd, args):
    if cmd == "sinfo":
        part = args[args.index("-p") + 1] if "-p" in args else None
        print("\n".join(x for x in SINFO.splitlines() if part is None or x.split("|")[1].rstrip("*") == part))
    elif cmd in ("lshosts", "lsload"):
        t = LSHOSTS if cmd == "lshosts" else LSLOAD
        print(t.splitlines()[0] if os.environ.get("FAKE_SCHED_NO_GPUS") else t)
    elif cmd == "bhosts":
        print(BHOSTS)
    elif cmd == "bqueues":
        print(BQUEUES)
    elif cmd == "bmgroup":
        print(BMGROUP)
    elif cmd == "pbsnodes":
        print(PBSNODES)
    elif cmd == "qhost":
        print(QHOST)
    return 0


def main(argv):
    cmd, args = argv[0], argv[1:]
    flavor = os.environ.get("FAKE_SCHED_FLAVOR", "pbs")
    if cmd in ("sinfo", "lshosts", "lsload", "bhosts", "bqueues", "bmgroup", "pbsnodes", "qhost"):
        return survey(cmd, args)
    if cmd in os.environ.get("FAKE_SCHED_FAIL", "").split(","):     # (a busy or unreachable qmaster / slurmctld)
        print(f"error: commlib error: got select error (Connection refused)", file=sys.stderr)
        return 1
    if cmd == "lsid":
        print(f"IBM Spectrum LSF 10.1\n\nMy cluster name is {CLUSTER}\nMy master name is fakemaster")
        return 0
    if cmd == "scontrol":
        print(f"Configuration data as of 2026-11-28T10:00:00\nClusterName             = {CLUSTER}")
        return 0
    if cmd == "_watch":
        return watch(int(args[0])) or 0
    if cmd == "sbatch":
        return submit("slurm", [a for a in args if not a.startswith("-")][-1])
    if cmd == "bsub":
        return submit("lsf")
    if cmd == "qsub":
        return submit("sge" if flavor == "sge" else "pbs", [a for a in args if not a.startswith("-")][-1])
    if cmd in ("scancel", "bkill", "qdel"):
        return max([cancel(i) for i in ids_of(args)] or [1])
    if cmd in ("squeue", "bjobs", "qselect") and (name := next(
            (a.split("=", 1)[1] for a in args if a.startswith("--name=")), None) if cmd == "squeue" else
            args[args.index("-J") + 1] if cmd == "bjobs" and "-J" in args else
            args[args.index("-N") + 1] if cmd == "qselect" and "-N" in args else None) is not None:
        ids = sorted(int(f[:-5]) for f in os.listdir(D) if f.endswith(".json") and f[:-5].isdigit())
        js = [r for r in (load(i) for i in ids) if r and r.get("name") == name and r["state"] in ACTIVE + ("SUSPENDED",)]
        user = args[args.index("-u") + 1] if "-u" in args else None      # (-u USER: that user's jobs only; a record
        if user is not None:                                              # without a user is the caller's)
            import getpass
            js = [r for r in js if (r.get("user") or getpass.getuser()) == user]
        if cmd == "bjobs" and not js:
            print(f"Job <{name}> is not found", file=sys.stderr)
        fmt = args[args.index("-o") + 1] if "-o" in args else ""
        for r in js:
            print(f"{r['id']}.fakeserver" if cmd == "qselect" else
                  f"{r['id']}|{r['name']}" if "%j" in fmt or "job_name" in fmt else r["id"])
        return 0
    if cmd == "squeue":
        js = [r for r in (load(i) for i in ids_of(args[args.index("-j") + 1:] if "-j" in args else [])) if r]
        if not js or (os.environ.get("FAKE_SCHED_PURGED") and all(r["state"] not in ACTIVE + ("SUSPENDED",) for r in js)):
            print("slurm_load_jobs error: Invalid job id specified", file=sys.stderr)    # (purged: no longer held)
            return 1
        for r in js:
            if r["state"] in ACTIVE + ("SUSPENDED",):
                fmt = args[args.index("-o") + 1] if "-o" in args else "%i|%T|%R"
                if "%u" in fmt:                                   # (runstate: id, state, user, name)
                    print(f"{slurm_id(r, '%A' in fmt)}|{r['state']}|{r.get('user', 'user')}|{r['name']}")
                else:
                    print(f"{r['id']}|{r['state']}|{'(Priority)' if r['state'] == 'PENDING' else r.get('node') or NODE}")
        return 0
    if cmd == "sacct":
        fmt = args[args.index("-o") + 1] if "-o" in args else ""
        if "User" in fmt:                                         # (runstate: JobIDRaw,State,User,JobName [-M ...])
            if "-M" in args and args[args.index("-M") + 1] != CLUSTER:
                print(f"sacct: error: cluster {args[args.index('-M') + 1]} unknown", file=sys.stderr)
                return 1
            since = time.mktime(time.strptime(args[args.index("-S") + 1], "%Y-%m-%dT%H:%M:%S")) if "-S" in args else 0
            for r in (load(i) for i in ids_of([args[args.index("-j") + 1]])):
                if r and (r.get("end") or time.time()) >= since:      # (-S: jobs that ended before it are left out)
                    print(f"{slurm_id(r, 'JobIDRaw' in fmt)}|{r['state']}|{r.get('user', 'user')}|{r['name']}")
            return 0
        for r in (load(i) for i in ids_of(args[args.index("-j") + 1:])):
            if r:
                st = r["state"] + (" by 1000" if r["state"] == "CANCELLED" else "")
                print(f"{r['id']}|{st}|{r.get('exit', 0) if r['state'] != 'CANCELLED' else 0}:0|{r.get('node', 'None')}")
        return 0
    if cmd == "bjobs":
        if "-l" in args:
            for r in (load(i) for i in ids_of(args)):
                if not r:
                    continue
                st = LSF.get(r["state"], "EXIT")
                print(f"Job <{r['id']}>, Job Name <{r['name']}>, User <user>, Status <{st}>, Queue <normal>")
                if r.get("node"):
                    print(f"Started 1 Task(s) on Host(s) <{r['node']}>")
                if st == "EXIT":
                    print(LSF_TERM.get(r["state"], f"Exited with exit code {r.get('exit', 1)}."))
                print()
            return 0
        fmt = args[args.index("-o") + 1] if "-o" in args else ""
        if "user" in fmt:                                         # (runstate: jobid stat user job_name, "id[index]")
            out = []
            for a in [a for a in args if not a.startswith("-") and a != fmt]:
                m = re.match(r"^(\d+)(?:\[(\d+)\])?$", a)
                r = load(int(m.group(1))) if m else None
                if r is None:
                    print(f"Job <{a}> is not found", file=sys.stderr)
                    continue
                els = r.get("elements")
                for e in ([els[m.group(2)]] if els and m.group(2) else list(els.values()) if els else [r]):
                    out.append(f"{r['id']}|{LSF.get(e['state'], 'EXIT')}|{e.get('user', r.get('user', 'user'))}|{e.get('name', r['name'])}")
            print("\n".join(out))
            return 0 if out else 255
        found = False
        for i in ids_of([a for a in args if not a.startswith("-") and "delimiter" not in a and "jobid" not in a]):
            r = load(i)
            if r is None:
                print(f"Job <{i}> is not found", file=sys.stderr)
                continue
            found = True
            st = LSF.get(r["state"], "EXIT")
            reason = os.environ.get("FAKE_SCHED_PEND_REASON", "") if st == "PEND" else ""
            print(f"{r['id']}|{st}|{r.get('node') or '-'}" + (f"|{reason or '-'}" if "pend_reason" in " ".join(args) else ""))
        return 0 if found else 255
    if cmd == "qstat" and flavor == "sge":
        rows = [load(int(f[:-5])) for f in os.listdir(D) if f.endswith(".json") and f[:-5].isdigit()]
        rows = [r for r in rows if r and r["state"] in ACTIVE]
        if rows:
            print("job-ID  prior   name       user         state submit/start at     queue                          slots ja-task-ID")
            print("-" * 100)
        for r in rows:
            if r["state"] == "PENDING":
                print(f"  {r['id']} 0.55500 {r['name'][:10]} user         qw    10/31/2026 10:00:00                                    1")
            else:
                print(f"  {r['id']} 0.55500 {r['name'][:10]} user         r     10/31/2026 10:00:01 all.q@{NODE}                     1")
        return 0
    if cmd == "qstat":                                    # PBS: qstat -f [-x] ids
        hist = "-x" in args
        any_ = False
        for a in [a for a in args if not a.startswith("-")]:
            m = re.match(r"^(\d+)(?:\[(\d+)\])?", a)
            if not m:
                continue
            i, r = int(m.group(1)), load(int(m.group(1)))
            if r is not None and m.group(2):                 # (a subjob id[index]: its own record)
                e = (r.get("elements") or {}).get(m.group(2))
                r = None if e is None else dict(r, **e)
            if r is None or (r["state"] not in ACTIVE and not hist):
                print(f"qstat: Unknown Job Id {i}.fakeserver", file=sys.stderr)
                continue
            any_ = True
            st = {"PENDING": "Q", "RUNNING": "R"}.get(r["state"], "F")
            print(f"Job Id: {i}.fakeserver\n    Job_Name = {r['name']}\n    Job_Owner = {r.get('user', 'user')}@fakehost"
                  f"\n    job_state = {st}")
            if r.get("node"):
                print(f"    exec_host = {r['node']}/0")
            if st == "F":
                code = PBS_EXIT.get(r["state"], r.get("exit", 0))
                print(f"    Exit_status = {code}")
            print()
        return 0 if any_ else 153
    if cmd == "qacct":
        r = load(ids_of(args)[0])
        if r is not None and (r.get("elements") or r.get("start")):    # (runstate: owner, taskid, start_time)
            tasks = sorted((r.get("elements") or {"undefined": {}}).items())
            out = []
            for t, e in tasks:
                e = dict(r, **e)
                if e["state"] in ACTIVE + ("SUSPENDED",):
                    continue
                st = time.strftime("%a %b %d %H:%M:%S %Y", time.localtime(e.get("start", time.time())))
                out.append("=" * 62 + f"\nqname        all.q\njobname      {e['name']}\njobnumber    {r['id']}\n"
                           f"taskid       {t}\nowner        {e.get('user', 'user')}\nstart_time   {st}\n"
                           f"failed       0\nexit_status  {e.get('exit', 0)}")
            if not out:
                print(f"error: job id {r['id']} not found", file=sys.stderr)
                return 1
            print("\n".join(out))
            return 0
        if r is None or r["state"] in ACTIVE:
            print(f"error: job id {ids_of(args)[0]} not found", file=sys.stderr)
            return 1
        failed = {"TIMEOUT": "37  : qmaster enforced h_rt, h_cpu, or h_vmem limit",
                  "OUT_OF_MEMORY": "37  : qmaster enforced h_rt, h_cpu, or h_vmem limit"}.get(r["state"], "0")
        code = 137 if r["state"] in ("CANCELLED", "TIMEOUT", "OUT_OF_MEMORY") else r.get("exit", 0)
        print("=" * 62)
        print(f"qname        all.q\nhostname     {r.get('node', NODE)}\njobname      {r['name']}\njobnumber    {r['id']}")
        print(f"failed       {failed}\nexit_status  {code}")
        return 0
    print(f"fakesched: unknown command {cmd}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
