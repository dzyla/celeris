# Getting started

The first steps after the installation ([install.md](install.md)): the dashboard, the Python API, the command line,
the model editor, clusters and the MCP server.

## Dashboard

```bash
celeris-web --open                        # dashboard at http://127.0.0.1:8765, opened in the browser
ssh -L 8765:localhost:8765 gpu-machine    # from another computer: a tunnel to the GPU machine
```

The first start shows the start page, where *New project…* makes a project in a new or empty folder; a script makes
one with `cel.open(path, create=True)`. Later starts open an existing project with `--project my_project`; a folder
that holds no project is reported ("There is no Celeris project") and the start page is shown.

The first start shows the licence terms and asks for `yes` (once per account and version of the terms); where no
terminal can answer (a script, a service), `--accept-license` acknowledges them. Every dashboard needs a login.
Without a password of one's own (`--password-file`), a dashboard uses the account's
generated password, kept in `~/.config/celeris/dashboard/password` (readable by this account only) and the same for
every dashboard of the account and across restarts. A start at a terminal prints it with a login link that works once (`--open`
logs the browser in with such a link); `celeris web --show-password` prints both again. A start whose output is not a
terminal (`nohup`, a service, `ssh host celeris web` without `-t`, a batch script) writes neither into its log: the
output names the password file instead, and `celeris web --show-password` on that computer prints a login link. Logins last until *Project →
Log out*, two weeks without use, or a change of password. On the network, use the ssh tunnel above or https
([details](guide-shared.md#the-dashboard-password-and-the-network)). When your own dashboard already serves port 8765
(or the `--port` given), a new start can reuse it for a project it already serves; if the start reports a project
conflict, open the project from the running dashboard's Project menu. A dashboard that does not answer is named with
its process number. On Linux and Windows, `--replace` can stop it and start a new one.
On macOS, stop the dashboard by hand before starting a replacement. When another program has the port, the next free port is used and the start
says so; several dashboards on one workstation share its GPUs through
one machine-wide ledger ([gpu-locks.md](gpu-locks.md)). One dashboard works on a project at a time: opening a
project that another dashboard serves shows that dashboard's address in the page. When the other dashboard is your
own, the start (at a terminal) and the page name it. On Linux and Windows they can stop it while its jobs continue.
On Windows, the dashboard commands work in PowerShell or Command Prompt (`python -m celeris.webapp --open` is
equivalent). The address 127.0.0.1 avoids a delay in resolving
`localhost` to IPv6 first.

A job is created with *New job*; its form groups the settings by purpose, offers presets with the measurement behind
each, and links to the job's section of the user guide. *Project → Tutorials…* downloads a public data set
(β-galactosidase, 3.2 GB, or the T20S proteasome, 43.5 GB) and queues the standard jobs from movies to a map
([tutorial guide](guide-tutorial.md)); the job type *Download from EMPIAR* fetches an EMPIAR entry or a subset of
its movies ([guide](guide-shared.md#download-from-empiar)). The map and structure viewers have a *Rendering*
panel: rendering modes (Fast: one light, Soft occlusion - the default -, Crisp, Manuscript: soft, outlines on white, Path
traced: studio lights, Model building (dark), and Coot with the colours of Coot, Emsley et al. 2010) and an *Interactive*
quality of Auto (the default: fast while the view moves, detailed shading and smoothed edges at rest), Fast, High or
Ultra. With software rendering (no GPU) a first visit starts at Fast, and the finer settings can be slow there. The *Studio* (header button, or `celeris studio PROJECT | FILE | PDB id`) makes
figures of atomic models and maps: models and maps of the project, files, or PDB / AlphaFold DB / EMDB entries, each
shown or hidden (a model alone, without a map), drawn as cartoon, sticks, ball and stick, spheres or molecular surface,
with interfaces (hydrogen bonds and salt bridges), labels and distances, scenes saved as view specs that `cel.render`
renders again, and path-traced PNG exports ([guide](guide-shared.md#studio-figures-of-models-and-maps)).

## Python

Every job type is a method of a project, generated from the same registry as the dashboard's forms, with the same
inputs, settings, presets and checks ([Python API](python-api.md)). A job started from Python is queued, runs in
its own process and appears in the dashboard; results are read as numpy arrays and pandas DataFrames.

```python
import celeris as cel

prj = cel.open("my_project", create=True)
mov = prj.import_movies(movies="Movies/")
mc  = prj.motion_ctf(mov, apix=0.885, dose_total=30.6, kv=200, cs_mm=1.4, gain="Movies/gain.mrc")
ex  = prj.extract(prj.pick(mc, diameter_a=150), particle_a=180)
c2  = prj.class2d(ex, n_classes=50)
ref = prj.refine3d(prj.initial_model(c2.select([1, 4, 7, 9]), sym="D2"), sym="D2")

vol, apix = ref.map("sharpened")          # numpy array and pixel size in Å
curves, res = ref.fsc()                   # FSC curves as a DataFrame, resolution in Å
parts = ref.particles()                   # uid, image, angles, shifts, half set, CTF, ...
ref.export("relion")                      # or "cryosparc"
```

A failed job raises `cel.JobFailed` with the end of its log, and a job that waits for a choice (class selection,
micrograph review) raises `cel.JobWaiting`; `prj.check("Refine3D", particles=12, sym="D2")` says whether a job would be
made, with which inputs and settings, before anything runs. The map functions work on arrays from any file, without a
project:

```python
h1, apix = cel.read_mrc("half1.mrc")
h2, _    = cel.read_mrc("half2.mrc")
s = cel.sharpen_maps(h1, h2, apix)               # automatic mask, Guinier B-factor, corrected masked FSC
print(s["resolution_a"], s["b_factor"], s["warnings"])
lres, stats = cel.local_resolution(h1, h2, apix, s["mask"])
```

## Command line, model editor, clusters and MCP

```bash
celeris -i particles.star -o runs/k50 --K 50 --diameter 250 --max-res 12   # 2D classes of a RELION / cryoSPARC / .mrcs set
celeris tutorial betagal -o ~/bgal_tutorial    # download a public data set and queue the standard jobs
celeris cite Refine3D Polish --bibtex          # references of the methods behind job types
exemplar map.mrc model.cif --half1 half1.mrc --half2 half2.mrc --sequence sequence.fasta
exemplar export exemplar/model                 # the edited model with its validation report
```

`exemplar` opens the model editor of the *Refine model in map* page for a map and a model outside a project. The
default session folder is `./exemplar/<model>` under the launch directory, with the model file's stem as the session
name. Use `--dir` to set the parent folder for sessions. Exemplar scores the model in the map, docks it first if
needed, and opens the page ([guide](guide-shared.md#exemplar-checking-refining-and-building-models)). Its view, mouse, keys and
map colours follow Coot, and its zone refinement follows the real-space refinement of Emsley et al. (2010); pulling
atoms during a running refinement follows ISOLDE (Croll 2018). Jobs can be sent to
Slurm, LSF, PBS or SGE queues ([clusters](clusters.md), [scratch disk](scratch.md)), and a second computer
without a scheduler can run a project's jobs ([one project on several computers](cross-device.md)). `celeris-mcp`
is a Model Context Protocol (MCP) server through which an AI assistant can open projects, queue jobs, read results and
propose class selections; the user confirms selections.
