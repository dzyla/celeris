# Python API

Every job the dashboard runs can also be run from Python. A script can open a project, run any job type, and read its
results as numpy arrays and pandas DataFrames. Maps, masks and half maps can also be processed directly, without a
project.

```python
import celeris as cel
```

The implementation is in `celeris/api.py`; `help(prj.refine3d)`, `help(cel.mask)` and so on show each function's
settings.

## Reading ahead during startup

On Linux with a local TIFF collection, the first project open can
overlap file reads. The optional helper requests up to 256 MiB of
reclaimable file pages from the first four TIFFs in filename order.
It stops issuing hints on context exit. Use it before the first call
that imports PyTorch. Direct I/O bypasses the helper.

```python
from celeris.movieio import prefetch_movies

movies = "/data/movies/*.tiff"
with prefetch_movies(movies):
    prj = cel.open("/data/bgal", create=True)
prj.run("Import", inputs={}, settings={"movies": movies}, inline=True)
```

## Projects and jobs

```python
prj = cel.open("/data/bgal")              # cel.open(path, create=True) makes a new project
prj.jobs()                                # DataFrame: id, name, type, label, status, inputs, key numbers, times
prj.jobs(type="Refine3D", status="finished")
r = prj.job(42)                           # by number, "042", folder name or label
r = prj.latest("Refine3D")                # newest finished job of a type ...
q = prj.latest("poses")                   # ... or of a kind: movies, micrographs, picks, particles, poses,
                                          #     classes2d, map, refinement, mask, tilt_series, tomograms
                                          #     (mask: MaskCreate, or a job that wrote the mask it used)
best = prj.best_map()                     # finished refinement / classification with the best resolution
prj.types()                               # every job type with its method name
```

A `JobResult` reads its data from the project at the time of each call, so the `JobResult` of a running job reflects
the job's current state:

A Live stage that temporarily releases its GPU has status `suspended`. Its `.done` stays false and
`.wait()` continues waiting while the Live session manages its restart. Use `.stop()` to end the suspension
and cancel the job.

| | |
|---|---|
| `.id .name .type .label .status .summary .settings .params .inputs .key` | the job's record (`inputs`: name -> JobResult) |
| `.files("*.mrc")`, `.file("fsc.json")`, `.figures()`, `.log(tail=20)` | its files (plain names, no `jNNN_` prefix) |
| `.outputs()`, `.read(name)` | every result with its kind and the call that reads it; any result as data (see [Results as data](#results-as-data)) |
| `.figure_names()`, `.figure_data(name)`, `.figure_table(name)` | the data behind a figure: panels, axes with units, series as arrays |
| `.tables()`, `.table(name)` | the job's sharded tables (rejected, sieve, scores, tilts, ...) as DataFrames |
| `.checks()`, `.warnings()`, `.notes()`, `.validation()` | the page's Checks card (half-set record, warnings, notes, Nyquist note), the warnings, the notes, the half-set record |
| `.map(which="map", cls=None)` | `(array, apix)`; `which`: map, nomask, sharpened, half1, half2, localres_filtered, composite or any map's plain name; `cls`: a class of a multi-class job |
| `.half_maps()`, `.mask()`, `.local_resolution()` | `(h1, h2, apix)`, `(mask, apix)`, `(A per voxel, apix)` |
| `.fsc()` | `FSC(curves, resolution_a)`: a DataFrame per shell (frequency, resolution, one column per curve) |
| `.particles()` | one row per particle: uid, image (`slice@stack`), stack, stack_format (`mrcs`, or `int8` / `int8-zstd` for a compact `.npy` / `.i8z` stack: the job's particle format), CTF, micrograph, and the job's poses (rot / tilt / psi, shifts, half, cls, ...); a TemplateMatch job has no images: its kept picks with poses, z score (`fit`) and each pick's own defocus. `.particles(mrc_dir="...")` writes compact stacks as MRC stacks into that folder (`precision="float16"` or `"float32"`) and names them in `image`, for programs that read only MRC (cryoDRGN, RELION) |
| `.micrographs()`, `.picks(kept=True)` | micrograph table (CTF, motion), pick candidates (TemplateMatch: z score, pose, depth and defocus of each pick) |
| `.micrograph_values()`, `.micrograph(stem)` | the micrograph panel's values per micrograph (CTF fit, drift, ice, picks, particles); one micrograph as a binned array with the job's picks |
| `.classes()` | 2D (Class2D, Select, ClassAverages): `(images, apix, table)`; 3D classes: class table with the maps |
| `.select([1, 4, 7])` | keep these classes: completes the Select job a queued chain waits on for this classification's choice, else creates a Select job |
| `.export("relion")` / `.export("cryosparc")` | `.star` / `.cs` files in the job folder (paths relative to the project); compact particle stacks are named as MRC stacks written for it: `precision="float16"` / `"float32"`, `mrc_dir=` (default `stacks_mrc/` beside the file), `keep_mrc=True` keeps them in the extraction's `data/NNN/stacks_mrc` (a cache) for later exports |
| `.wait()`, `.stop()`, `.rerun()` | |

The same record is available in a terminal without Python: `celeris jobs PROJECT` prints the job list oldest first
(number, job type, label, status, key numbers, input jobs, finish time, then one line describing each job type present;
`--type`, `--status`, `--all` for jobs deleted from the project, `--long`, `--json`), and `celeris job PROJECT N` prints one
job with its inputs, the settings that differ from the type's defaults, its key numbers, result files and the last
`--log N` lines of its log (20 by default). Both only read the project: nothing is written and no lock is taken, so they
can be used while the dashboard runs it.

Requesting a result that the job type does not produce raises `cel.NotAvailable`, whose message lists the available
results.

### Results as data

Every number, curve, table and image a job page shows can be read as data. `outputs()` lists every result of a job: its
plain name, kind, path, size, whether it holds data, and the call that reads it. Files outside `maps/`, `figures/`,
`data/` and `models/` are named with their folder (`relion/tilt_series.star`), sharded tables as `table:<name>`.
`read()` and `figure_data()` take only these names: a path, a name with `..`, a backslash or a drive letter is refused,
and a file that is a link to a place outside the project (an imported map linked in place) is listed but not read
(`map()` reads such a map). A whole-file read above 1 GB (`jobdata.MAX_READ_BYTES`) raises `NotAvailable` unless
`read(name, max_bytes=...)` allows it; maps and particles have `map()` and `particles()`.

```python
r = prj.job(25)
r.outputs()                               # name, kind, path, bytes, data, read
r.read("views.json")                      # .json -> dict (.jsonl: list of dicts)
r.read("residues.csv")                    # .csv -> DataFrame
r.read("defocus_landscapes.npz")          # .npz -> dict of arrays
r.read("fsc.star")                        # .star -> {block: DataFrame}
vol, apix = r.read("map.mrc")             # .mrc / .mrcs -> (array, apix)
model = r.read("fitted.cif")              # .cif / .pdb -> modelval.Model; celeris.jobdata.atoms(model): a table of atoms
r.read("table:rejected")                  # a sharded table (r.tables() lists them; r.table("rejected", columns=[...]))
```

Every themed figure is written with its data (`x.plot.json` beside `x.png`, `figjson.py`). `figure_data(name)` reads
it: the figure's title and texts, and per panel its title, its x and y axes (label, unit, scale, limits), its series
(kind `line`, `scatter`, `bar`, `barh`, `fill`, `segments`; label; `x` and `y` as numpy arrays, NaN for gaps; a
scatter's colour values as `value`), the values of small images (heatmaps), the notes written on it and its legend.
`figure_table(name)` gives the series as one long DataFrame (panel, panel_title, series, label, kind, x, y, value,
x_label, x_unit, y_label, y_unit). On a resolution axis the values are spatial frequencies in 1/Å and the tick labels
give the resolution in Å; the axis's `note` says so. Curves are thinned to 4,000 points and scatters to 20,000 when the
figure is written, images to 640 pixels with their values kept below 160 pixels, and panels drawn as pictures (map
projections, colour bars, meshes) carry no data: the arrays behind them are read with `map()`, `read()` or
`particles()`.

```python
fd = r.figure_data("fsc_directional")     # also "fsc_directional.png"
p = fd["panels"][1]
p["x"]["label"], p["x"]["unit"], [s["label"] for s in p["series"]]
t = r.figure_table("progress")            # one row per point
t[t.label == "FSC 0.143"][["x", "y"]]
```

`checks()` returns what the job page's Checks card says, most serious first: the half-set record (`kind` good, info or
bad), each warning, the Nyquist note (a resolution within 1.1 × Nyquist is a bound set by the pixel size) and the note of
a purged job, each as `dict(kind, source, text)`. `warnings()` and `validation()` return the warnings and the half-set
record alone. A note is a check that could not decide (the class check when even a right map could not pass it, the
anisotropy of a tilted collection): it is stored among the summary's warnings with the prefix `note: `, shown on the
page below the warnings at lower severity, and returned by `notes()` (without the prefix), not by `warnings()`
(`warnings(notes=True)` gives every entry as stored). `micrograph_values()` returns the values the micrograph panel plots, one row per micrograph done so far
(defocus, astigmatism, CTF fit and score, drift, local motion, ice, CTF tilt and, from the chain's Pick and Extract
jobs, candidates, picks and particles); `micrograph(stem)` returns one micrograph binned to at most 1,024 pixels with the
job's picks (a picking job's candidates with `keep`, an Extract job's particle centres).

The MCP tools `job_data(job, name, key, offset, limit)`, `job_figure(job, figure)` and `micrograph_image(job, stem)`
return the same data to an MCP client: `job_data` pages any result (a file, `table:<name>`, `figure:<name>`, or one of
summary, checks, warnings, notes, validation, params, settings, log, outputs, particles, micrographs, micrograph_values,
picks, picks_all, fsc, classes, map) in replies of at most `max_chars` characters, `job_figure` returns a figure as a
PNG with its data, and `micrograph_image` a micrograph with the job's picks drawn and the panel's values for it.
They read the same result names only; `job_data` reads files of at most 256 MB whole and returns at most 5,000 rows
and 200,000 characters per page.

### The sample

The sample describes the particles. It is entered once per project (in the dashboard under Project > Sample and in the
header chip; `sample.py`, stored in project.json "sample"). Job forms take sizes and identifiers from it. The symmetry
is only what the user states; it is never inferred.

```python
s = prj.sample                            # read now: sample.Sample
s.name, s.symmetry, s.diameter_a, s.longest_a, s.mass_da, s.volume_a3
s.components                              # [Component]: name, chains (list), copies, kind, sequence, uniprot, mass_da, volume_a3
fab = s.component("Fab")                  # by name (or a unique start of it), chain id, UniProt id or number; "all": the sample
fab.diameter_a, fab.sequence              # its own longest dimension, else a sphere of its mass
s.ids("pdb"), s.ids("emdb")               # pdb, emdb, uniprot, alphafold, doi
s.choices("size")                         # what the forms' "from sample" picker offers (size, volume, chains, symmetry, ...)
s.solvent_fraction(300)                   # share of a 300 Å box that is solvent (or of one component: component="Fab")
prj.set_sample(name="CB1-Gi", symmetry="C1", diameter_a=120,
               components=[dict(name="CB1", chains="R", sequence="MKSILDGLADTTFRTITTDLLYVGSNDIQYEDIKGDMASKLGYFPQK...")])
s, filled, errors = prj.fetch_sample(pdb="6CVM", uniprot="P00722")   # RCSB / UniProt / EMDB / AlphaFold DB: a network call
prj.measure_sample(map=25, apply=True)    # longest_a / diameter_a from a map job (or model="6CVM")
```

`fetch_sample` fills empty fields, adds components and appends identifiers. The symmetry of the deposited assembly is
stored in `s.ref_info`, never in `s.symmetry`. The corresponding MCP (Model Context Protocol) tools are `sample`,
`set_sample` and `fetch_sample`.

## Planning jobs

Four calls answer, before anything runs, what a script or an AI assistant would otherwise find out by failing. They apply
the rules of the dashboard's New job form and of the job page's **Next** button, through the same code.

```python
prj.describe("Refine3D")                     # inputs (what each needs), settings with defaults and help
prj.candidates("Refine3D", "particles")      # the jobs of this project that the input accepts, newest first
prj.prefill("Refine3D", from_job=r)          # the inputs the form would start with: particles with their poses
c = prj.check("Refine3D", particles=12, sym="D2")
if not c["ok"]:
    print(c["error"])                        # the refusal, in the words run() would raise
r.next()                                     # the usual next jobs: type, inputs, settings and one line why
r.run_next()                                 # runs the first of them (the Next button); r.run_next("Sharpen")
```

`check` takes the arguments of `run` and makes nothing: it returns `ok`, `error`, the inputs as they resolve (for
example the poses that a particles input brings, or `"latest"` as a job number), every setting value that the job
would run with, and, where several jobs are given for one particles input, what their join would be. A job that
passes `check` is made by `run`, and a job that `check` refuses is refused by `run` with the same message.

A suggestion of type `"workflow"` (after a finished **Sieve**, for example) is applied by `run_next` through
`prj.apply_workflow`: its jobs are queued, and the last one is returned after it has finished (`wait=False` returns it
at once). Further keywords are settings of every job of the workflow that has them; a keyword that no job of the
workflow has is refused, as is `inline=True`.

A result states what it is: `r.resolution` (Å, or `None`), `r.holds` (what it offers to other jobs' inputs, such as
`"particles"`, `"poses"`, `"map"`, `"halves"`), `r.numbers` (the plain numbers and words of its summary) and `r.key`
(its key numbers as one line).

## Running jobs

Every job type is a method of the project, generated from the job registry, so a newly registered job type is
available without further changes. The method's signature lists the job's inputs, then its settings with their defaults,
then the run options. Its docstring contains the help text of the settings:

```python
help(prj.polish)
prj.sharpen(refine=r, mask="auto", b_factor=-50)
prj.run("Sharpen", refine=r, b_factor=-50)        # the same, by type name
```

An input accepts a JobResult, a job number or name, or `"latest"` (the newest finished job of a type the input
accepts). Settings are checked as in the dashboard's form (`jobspec.coerce`), and an unknown setting name is an error. A
setting that refers to a job (a mask, templates) also accepts a JobResult.

By default a job is **queued** exactly as from the dashboard. It appears in the dashboard, runs in its own process with
its log in the job folder, and waits for its turn on the GPUs. The call waits for the job, prints its log (`log=False`
suppresses the output; `log=callable` passes every line to the callable), and returns its JobResult. A failed job
raises `cel.JobFailed` with the end of its log. A job that waits for user input (a Select in mode wait, a Curate review,
a Pick without a particle size) raises `cel.JobWaiting`. While a script waits, it also starts the job and its queued
inputs when they are ready, as the dashboard does, so no dashboard needs to be open. If a dashboard is open, either of
the two may start a job. A job is claimed before it starts, so it is never started twice.

```python
h = prj.refine3d(particles=p, poses=r, sym="D2", wait=False)   # returns at once
h.status; print(h.log(tail=5)); h.stop()
h.wait()                                                        # later
```

A finished refinement, initial model or class job that one of the result checks flags (a narrow range of views, a
resolution that differs strongly between directions, a directional FSC far more uneven than noise where the anisotropy
cannot be sized, a tight-mask FSC much finer than the corrected one, projections that do not match the 2D classes, a
helical symmetry that may be wrong, two ab initio routes that disagree, many duplicate particles, an automatic
selection that keeps few particles, or compromised half sets) is flagged: `JobResult.review["needs_review"]` is true
and `JobResult.review["reasons"]` lists one sentence per reason, saying what was measured and what to try. A flag is a
warning, because no check separates a wrong map from a right one reliably: jobs queued on a flagged result run as
usual, and a Live session goes on. `use_anyway()` on the flagged result marks it as checked (the dashboard's *Mark as
checked*): `needs_review` becomes false, and a reason that appears later flags it again. It is recorded in the audit
trail.

`prj.review_gate = True` makes the project hold instead (off by default): a job queued on a flagged result then stays
queued until that result is marked as checked, its `wait()` raises `cel.JobWaiting` with the reason, `use_anyway()` on
the flagged result lets every job held on it start, `use_anyway()` on a held job runs that job alone, and a Live
session pauses its ab initio and refine stages on a flagged selection or map.

```python
r = prj.refine3d(particles=p, poses=r0, sym="C1")
if r.review["needs_review"]:
    for x in r.review["reasons"]:
        print(x["text"])
    r.use_anyway(note="checked against the deposited model")
```

`inline=True` runs the job in the calling Python process instead. This avoids the process start-up, and exceptions and
breakpoints occur in the calling process. The disadvantages are that the GPU memory and CUDA context remain allocated in
the calling process afterwards, that the job does not wait in the GPU queue, and that the dashboard's Stop button for
the job would terminate the calling Python process. Use inline execution for short jobs (MaskCreate, Sharpen) and for
debugging, and queue long jobs.

`gpus="0,1"` (or `[0, 1]`, nvidia-smi numbers) sets the job's GPUs. By default the queue chooses them. On a machine
without a batch scheduler, a job takes slots in the machine's GPU ledger and waits for them; this also applies to
`inline=True`. `jobs_per_gpu=2` lets jobs share a GPU, `gpu_busy_ok=True` allows a GPU in use by another program, and
`CELERIS_GPU_LOCKS=off` disables the ledger ([gpu-locks.md](gpu-locks.md)). `lane="name"` runs the job on a cluster
(docs/clusters.md); `lane={"name": "gpu-cluster", "gpus": 2, "hosts": ["node07", "node08"]}` gives the job its own
resources there, here two GPUs on either of two nodes.

`prj.run_each(job_type, ...)` makes one job per class (or per particle job) instead of one job on their join: the
particles input takes a list, and every entry gets a job of its own, made exactly as the job made from that entry
alone (its class's particles, its poses and, for a class, its class map as the start). All jobs are checked before
any is made, all are made before any is queued, and a failure leaves none: a job that a queue started before a later
one failed, and that therefore cannot be taken back, is named in the error. Labels name the source (`c033_k1`: class
1 of job 033; after `label=` when given). `gpus`, `lane`, `preset`, `jobs_per_gpu`, `gpu_busy_ok` and `follow` apply to
every job as in `run`; the jobs are always queued (no `inline`). It returns their JobResults; `wait=True` waits for
each in turn. At most 32 jobs are made by one call.

```python
rs = prj.run_each("Refine3D", particles=["33:1", "33:2", "33:3"], sym="C1")   # three Refine3D jobs
```

A Refine3D made by `prj.refine3d(...)`, `prj.run("Refine3D", ...)`, the dashboard's form or the MCP
tools (`new_job` and the `refine3d` shortcut) starts from the same settings defaults, so equal settings give the same
refinement on every route. The engine function underneath, `celeris.abinitio.refine_particles`, is not one of these
routes: its own keyword defaults are those of the shared refinement settings (`refinecore.RefineCore`), which differ
from Refine3D's where Refine3D overrides them. Local regularisation of the references (`local_reg`), for example, is on
in Refine3D and LocalRefine (LocalRefine: with its exponent chosen by held-out particles, `local_reg_heldout` in
`refine_particles`) and off in `refine_particles` and in the RefineCore defaults that HeteroRefine keeps. A
script that calls `refine_particles` directly therefore passes the settings it wants, `local_reg=True` included, to
reproduce a Refine3D job.

`preset="High resolution"` starts from a settings preset (docs/presets.md). The job's defaults are applied first, then
the preset's settings, then the settings given in the call. `cel.presets("Refine3D")` lists the built-in presets, the
user's and the project's. User presets are managed with `cel.save_preset("Class2D", "K150 lab", n_classes=150)`,
`prj.save_preset(...)` (this project only), `r.save_preset("name")` (a job's non-default settings) and
`cel.delete_preset(...)`.

Workflows (docs/workflows.md) queue a saved set of jobs on new inputs: `cel.workflows()` lists them (built-in, yours,
the project's), `prj.save_workflow("name", job)` keeps a job and every job made from it (`[a, b, c]`: those jobs;
`before=True`: what it was made from too; `scope="user"`: every project), `r.save_workflow("name")` the same from a
JobResult, `prj.apply_workflow("name", class2d=r, settings={"*": {"sym": "D2"}}, label="try2")` makes and queues every
job (settings by job key, job type or `"*"`; `preview=True` returns the plan only) and returns `{key: JobResult}`;
`cel.delete_workflow("name", scope="user")`. `prj.downstream(job)` lists the jobs made from a job;
`prj.delete(job, downstream=True)` (or `r.delete(downstream=True)`) moves it and all of them to Trash/, refused before
anything moves while one of them runs.

`cel.citations()` lists the published methods, programs and data on which Celeris builds (as dicts with key, short,
text, doi, link, used_for). `cel.citations("Refine3D")` lists those a job type relies on (`when` names the setting that
makes a reference apply), and `r.citations()` those a particular job used with its settings. `cel.citations` is also the
registry module (`celeris/citations.py`), for example `cel.citations.bibtex(cel.citations.refs_for("Polish"))`. From the
shell: `celeris cite Refine3D --bibtex`.

## Updating the dashboard

`cel.update_dashboard(port=None, wait=True, reason="")` updates this account's running dashboard on this machine to the
newest commit on its git origin, as `celeris web update` does (docs/guide-shared.md, "Updating Celeris"). The dashboard's
owner must allow it (*Let scripts and agents update the dashboards of your account* under *Project → Compute & storage*). It returns a
dictionary with `status` (updated, current, asked, checked, timeout, refused, failed, put_back, offline, not_asked,
unclear, no_dashboard or unreachable), `before` and `after` (the commits the dashboard ran), `message` (the reason when
nothing was updated) and `code` (the command's exit code: 0 the dashboard runs origin's newest commit, 1 refused, failed
or put back, 2 origin not asked or several dashboards, 3 nothing verified). `check_only=True` only asks origin;
`log=None` prints nothing. `password_file` is used for this call only.

```python
r = cel.update_dashboard(reason="agent: before the next round")
if r["status"] not in ("updated", "current"):
    print(r["message"])
```

## Examples

The newest refinement, followed by per-particle defocus refinement, polishing and a second refinement:

```python
import celeris as cel

prj = cel.open("/data/bgal")
ref = prj.latest("Refine3D")
ctf = prj.ctf_refine(refine=ref)
r2 = prj.refine3d(particles=ctf, poses=ref, sym="D2")
pol = prj.polish(refine=r2)
r3 = prj.refine3d(particles=pol, poses=r2, sym="D2", label="polished")
vol, apix = r3.map("sharpened")
curves, res = r3.fsc()
print(r3, res)
```

A mask for any map, from a job or from a file:

```python
m = prj.mask_create(map=r3, extend_a=4, soft_a=8)        # a MaskCreate job (figure, report, usable by other jobs)
mask, apix = m.mask()

vol, apix = cel.read_mrc("emd_1234.map")
mask = cel.mask(vol, apix, res_a=3.5)                     # automatic threshold
mask = cel.mask(vol, apix, threshold=0.02, exclude=["sphere 120 130 140 25"])
cel.write_mrc("mask.mrc", mask, apix)
```

Sharpening two half maps read from disk:

```python
h1, apix = cel.read_mrc("half1.mrc")
h2, _ = cel.read_mrc("half2.mrc")
s = cel.sharpen_maps(h1, h2, apix)                             # automatic mask, Guinier B-factor
print(s["resolution_a"], s["b_factor"], s["warnings"])
cel.write_mrc("sharpened.mrc", s["map"], apix)
f = cel.fsc(h1, h2, apix, mask=s["mask"])                 # corrected masked FSC (curves + resolution)
lres, stats = cel.local_resolution(h1, h2, apix, s["mask"])
```

Particles and export:

```python
p = r3.particles()                     # uid, image, rot, tilt, psi, shift_x_a, shift_y_a, half, defocus_u, ...
p.groupby("half").size()
r3.export("relion")                    # jobs/NNN_.../data/jNNN_particles.star (paths relative to the project)
r3.export("cryosparc")
```

## Deposition

`prj.deposition()` writes the EMDB / EMPIAR deposition files of the final jobs into report/deposition
(guide-shared.md, "Deposition files"). `prj.onedep_plan(job, contour=, image=)` lists what a OneDep deposition of one
final map would upload and what is missing, with no network call; `prj.onedep_start(job, email=, users=, country=,
contour=, image=)` prepares and starts that deposition through the wwPDB OneDep Deposition API with the depositor's
own credentials (`ONEDEP_REFRESH_TOKEN` or the user's ~/.config/onedep/config.toml; never stored in the project) and
returns the record of report/deposition/onedep_NNN/onedep.json (a failed run carries on with the same deposition
when run again). The depositor finishes and submits the deposition on the OneDep
website; Celeris never submits one.

## Editing a model

The model of a finished Refine model in map or Fit model into map job can be edited from Python with the operations of
the Exemplar editor. `JobResult.edit()` opens an editor on the job; its edits are autosaved in the job's model_edit
folder as the editor page autosaves them, and `save()` writes the edited model as a new job.

```python
import celeris as cel
ed = cel.open("/data/project").job(51).edit()
for p in ed.problems("rotamer"):          # open problems of a kind (rama, rotamer, clash, water, ...)
    ed.rotamer(p["residue"])              # the library rotamer that fits the map best, refined and accepted
scan = ed.register_scan(chain="A")        # is the sequence threaded where the map says?
print(scan["verdict"])
for b in ed.blobs()[:5]:                  # density the model does not explain, largest first
    print(b["class"], b["residues"])
ed.check_waters(delete=True)              # waters too close to the model or without density, removed
ed.relabel(["B:12", "B:13"], occ=0.5)     # chain ID, numbering, occupancy or B
name = ed.save("rotamers fixed")          # a new job of the edited model
```

Stretches are built with the same tools as the editor's Build tab:

```python
ed.copy_from("B", 120, 140, ref_chain="A")             # B 120-140 copied from chain A (superposed by sequence), refined
ed.copy_from("B", 120, 140, ref_chain="A", ref="models/af.cif")   # ... from a reference model file
ed.extend("B:119", types="KLMEW")                      # the chain grown from B 119 by these residues, stopping where
                                                       # the new backbone leaves the density
ed.extend("B:119", sequence=seq, n=20)                 # ... by the next 20 of the chain's sequence (aligned to it)
ed.fill_gap("B:119", sequence=seq)                     # the break after B 119 filled from both ends and closed
ed.build_here("B:119", sequence=seq)                   # Build here: Structor on the unbuilt density ahead of B 119,
                                                       # the chain continued 5 residues per step until a stop
ed.build_here(point=[101.5, 88.0, 132.2])              # ... at a point: the nearest chain end, else a new piece
ed.missing_parts(seq)["parts"]                         # gaps and missing ends of the chains against the sequence
ed.build_missing(seq)                                  # each built (gaps: Structor's path or Fill gap, the better)
ed.place_ligand([101.5, 88.0, 132.2], code="HEM")      # any chemical by its CCD code (or path="lig.sdf") into density
ed.place_ligand(code="PMS", link=("A:195", "OG", "S"))  # covalently bonded to a residue atom (leaving atoms dropped)
ed.place_ligand(point, smiles="CC(=O)Oc1ccccc1C(=O)O", name="AIN")   # from a SMILES (needs RDKit installed)
ed.replace_residues(["A:65", "A:67"], code="CRO")      # a CCD residue for one or several (GFP's chromophore for three)
ed.add_nucleotide("R:12", "G", side=+1)                # a nucleotide at an RNA / DNA chain's 3' (or 5') end
ed.place_na([80.0, 92.5, 110.0], "GCGATCGC", kind="dna", duplex=True)   # an ideal B-DNA duplex into density
ed.symmetry_copies("A", "C3")                          # chain A copied by C3 about the map box's centre (new chains)
ed.symmetry_copies("A", rise=4.75, twist=-1.2, copies=4)   # helical copies, 4 each way
ed.torsions("A:57")                                    # the residue's chi angles (a ligand: its rotatable bonds)
ed.set_torsion("A:57", "chi1", -65.0)                  # set by hand, not refined
ed.move(["A:120", "A:135"], shift=(0.0, 1.5, 0.0))     # the range moved 1.5 Å as one body, not refined
ed.split("A:57", occupancy=0.4)                        # the side chain as A (0.6) and B (0.4); B written with the model
ed.swap("A:57")                                        # B is the one edited now (rotamer, set_torsion, refine ...)
ed.op("link_add", a=1234, b=5678)                      # a bond between two atoms (indices of ed.model()): written as a link
ed.clashscore()["clashscore"]                          # MolProbity's all-atom clashscore (hydrogens placed, Probe's rules)
ed.contacts([101.5, 88.0, 132.2], radius_a=8)          # hydrogens, clashes and H-bonds within 8 Å of a point
ed.write_hydrogens()                                   # the edited model with hydrogens: data/NNN/model_edit/current_h.cif
n0 = ed.eng.nres
ed.place_helix([101.5, 88.0, 132.2], n=14)             # an ideal helix into the density at a point (A): a new chain
frag = list(range(n0, ed.eng.nres))                    # its residues
th = ed.thread(frag, seq)                              # where it sits in the sequence: best offset, z, verdict
if th["level"] != "none":
    ed.apply_thread(frag, seq, th["best"])             # its types and numbers from the sequence, refined with rotamers
```

Residues are given as `"A:123"`, `"A123"` or the editor's residue index. Tools that refine (`rotamer`, `pepflip`,
`backrub`, `mutate`, `refine`) run to the end and are accepted unless `accept=False` (then `accept()` or `reject()`);
`undo()` and `redo()` work as in the editor; `op(name, **arguments)` reaches every editor operation. Only one editor
should work on a job at a time: when the job's edit state changes under it (the same job edited in the page), the next
call raises `EditConflict`. The MCP tool `model_edit(job, steps, save_label)` runs a list of these steps.

## Rendering figures

`cel.render` draws maps and atomic models with the dashboard's own 3D viewer (the raymarched map of `web/volume.js`, the
model of `web/modelview.js` in the same scene) and writes a PNG. Everything shown is set by a view spec, a JSON object
whose keys are listed by `print(celeris.viewspec.help_text())` (also `celeris render --help-spec` and the MCP tool
`view_spec_help`; the code is `celeris/viewspec.py`).

```python
import celeris as cel

prj = cel.open("/data/bgal")
cel.render(prj, {"maps": ["25"], "style": "paper", "level": {"sigma": 4}, "camera": {"axis": "z"},
                 "background": "white"}, out="map_top.png", width=4000)
prj.job(31).render(out="fit.png", width=3000, surface="solid", color_by="chain", background="white")
prj.job(25).render(out="localres.png", localres=True, lighting="full", camera={"axis": "y", "turn_deg": [0, 30, 0]})
prj.render(maps=["40:1", "40:2", "40:3"], compare="tiles", out="classes.png", width=2400, height=800)
```

Maps are named by job (`"25"`, a class `"40:2"`, `{"job": "25", "which": "sharpened"}`) or by a path inside the project.
A model job (FitModel, RefineModel, ModelValidate) is shown with the map it was placed in, at the contour of its report
unless `level` says otherwise; a model file of the project is placed with `{"model": {"path": "models/x.cif", "map": ...}}`.
Main keys: `level` (`"default"`, a value in map units, `{"sigma": k}`: the map file's mean plus k times its standard deviation, the whole box, or `{"rms": k}`: k times its root-mean-square value about zero; ChimeraX's `sdLevel` and `rmsLevel`),
`style` / `palette` / `colors`, `lighting` (simple, soft, full), `surface` (solid, transparent, mesh), `localres`,
`model_mode` (ribbon, sticks, trace, off), `color_by` (chain, element, q, cc, b), `material`, `map_by_model` (the map
coloured by the nearest atom), `camera` and `background` (shown, white, transparent).

The camera is `{"quat": [x, y, z, w], "dist": d, "pan": [x, y], "center": [x, y, z]}` as the viewer holds it, or a
description: `axis` (z, y, x, side), `turn_deg` (rotations about the view's x, y and z axes, applied after),
`zoom` (a factor over the default framing) and `residue` (`"A:161"`: centred on that residue, its neighbourhood in
sticks). A view can be posed by hand: `prj.view_url(spec)` (or `celeris render PROJECT --maps 25 --open`) returns the
address of the same view in a browser, whose **Copy view spec** button copies the spec with the present camera; given back
to `render`, it reproduces the picture (mean pixel difference below 0.01 grey levels in a round trip).
The camera's lens is `fov_deg` (5 to 100; 58 by default) or `"projection": "orthographic"`; the centre of the view keeps its
size when either changes.

Path tracing: `raytrace` in the spec, or `samples=` / `rt_quality=` to `render` (`--samples`, `--rt-quality` on the command
line), draws the picture with the viewer's progressive path tracer instead of its interactive renderer. A quality sets the
samples, bounces and denoiser: `"preview"` (32 samples), `"figure"` (128 samples, denoised) or `"poster"` (1024 samples).
A dict sets the tracer's options: `samples` (1 to 16384), `lights` (studio: key, fill and rim lights; soft: overcast;
sun: one hard light; key_dome: one key light and a sky dome, also read as classic), `material` (soft_satin, matte, satin, glossy), `tone` (filmic keeps the colours as chosen; exponential), `denoise` (0 to
1), `bounces`, `ao_radius_a` and `ao_strength` (ambient occlusion's reach in Å and its strength), and `look: "classic"`
(the tracer's first estimator: key_dome lights, exponential tone, no denoiser). `graphics` sets any other viewer setting (`exposure`, `fog`, `dof`, `azimuth`,
`elevation`, `outlineWidth` ...). A view the tracer cannot draw (a cut, a slab, a comparison) is drawn by the
interactive renderer, and `info["warnings"]` says so.

```python
cel.render(prj, {"model": "54", "model_mode": "sticks", "surface": "transparent", "camera": {"residue": "A:161"},
                 "raytrace": {"quality": "figure", "lights": "studio"}, "background": "white"}, out="site.png", width=2000)
```

`width` and `height` are the image's pixels (up to 8192; `height` defaults to `width`). Images wider than 1200 pixels are
drawn on a page of 1200 CSS pixels at a higher device scale (`scale`), so outlines and line widths keep the proportions
they have on screen. The page runs in headless Chromium through playwright, an optional dependency:
`pip install playwright && python -m playwright install chromium`. Chromium uses the GPU when its ANGLE / EGL flags work
on the machine and otherwise its software renderer (SwiftShader). Software rendering gives the same picture, more slowly,
and without the model's ambient occlusion (materials soft and full fall back to their plain shading). On a WSL
workstation (software renderer), a 3000 × 3000 px figure of a 240-voxel map with a 20,840-atom model took 9 s and a
4000 × 4000 px map alone 7 s, including the browser start; `info={}` passed to `render` receives the renderer, the level
used, warnings and times.

The project is served by a temporary view-only dashboard on a free port of 127.0.0.1 in the calling process
(`webapp.create(view_only=True)`: no job queue, no previews, and nothing written into the project; the 3D payloads are
cached in memory). `url="http://localhost:8765"` uses a running dashboard instead, which serves the project the view names (it opens it
as a page would, unless another dashboard serves it).
`cel.render.close()` stops the temporary server. From the shell:
`celeris render /data/bgal --maps 25 --set 'style="paper"' 'level={"sigma": 4}' -o map.png --width 3000`; from MCP:
`render_view(job, spec, width, height)`, which returns the path and a reduced copy of the picture.

### Studio scenes

A scene of the Studio (the dashboard's /studio page, docs/guide-shared.md "Studio: figures of models and maps") is a
view spec with `objects` instead of `maps` / `model`: several models and maps, each with `visible`, and for a model
`style` (cartoon, sticks, ball, spheres, surface) and `color_by` (chain, entity, ss, element, b, q, cc, hydrophobicity,
single), for a map `level`, `surface`, `color` and `zone`. Further keys: `reps` (styles of selections), `labels`,
`distances`, `interface` (`{"object": 0, "a": "A", "b": "B"}`: its residues as sticks and its hydrogen bonds and salt
bridges dashed), `render_mode` (a Studio preset: `"crisp"` - a new scene's in the Studio -, `"soft_outline"`, `"flat_outline"`, `"illustrative"`, `"matte"`,
`"publication"`, `"satin_grey"`, `"dark"`, `"glossy"`, `"volumetric"`, `"cellular"`, `"manuscript_traced"`, or a preset of the viewer; the
earlier names `"studio"`, `"cartoon"`, `"soft_studio"` and `"figure"` are read as `"soft_outline"`, `"flat_outline"`, `"satin_grey"` and `"manuscript_traced"`) and the scene's own settings over it: `graphics` (every renderer
setting, e.g. `{"raytrace": "progressive", "rtSamples": 512, "exposure": 0.3, "fov": 25}`), `lighting`, `outlines`,
`material` (flat, matte, soft, standard, full), `look`, `fog` (the depth cue of models), `chain_colors` (studio, okabe_ito,
tol_bright, muted, pastel, goodsell, vivid, named and the others of the Colours tab) and `colors`. An object can have its own `roughness` and `reflectivity` (its finish
when path traced). `export` (`{"width": 2102, "height": 1401, "dpi": 600, "samples": 512, "fit": true, "background": "shown"}`) is the
picture the Studio exports: `cel.render` and `celeris render` use its size, samples and background when none are given
and write its dpi into the PNG; samples or a quality given to them go over the scene's own. `version` (2) is written by
the Studio: a scene without it (or with 1) was saved before the Render tab and keeps the soft / bright model shading
it was drawn with; a script that wants a preset's own model shading gives `"version": 2`. `samples` / `rt_quality`
given to `cel.render` go into the spec's `raytrace` layer, which lies over `graphics`. A model is a job, `{"path": ...}` in the project, or
`{"pdb": "7A4M"}` once fetched into models/ (`celeris.studio.fetch(prj.store, pdb="7A4M", with_map=True)`).

```python
cel.render(prj, {"objects": [{"model": {"pdb": "1BRS"}, "color_by": "chain"}],
                 "interface": {"object": 0, "a": "A", "b": "D"}, "render_mode": "publication"},
           out="interface.png", width=3000, height=2000)
cel.render(prj, "studio/scenes/figure1.json", out="figure1.png", width=4000)    # a scene saved in the Studio
```

A file of several models (an NMR ensemble, conformations) is one object with a state per model; `"state": 3` draws
its third model and `"state": "all"` all of them overlaid (docs/studio.md "States"). Coordinate sets on one topology -
several candidate models of one sequence, a trajectory's frames - are saved as such a file with
`celeris.studio.states_file(prj.store, name, model, coords)` (coords: (S, n, 3) in the model's atom order, Å), which returns
the project path to open:

```python
from celeris import modelval, studio
m = modelval.read_model(prj.store.abs("models/candidate1.cif"))
rel = studio.states_file(prj.store, "candidates", m, [m.xyz, xyz2, xyz3])      # studio/states/candidates.cif, 3 states
cel.render(prj, {"objects": [{"model": {"path": rel}, "state": 2}]}, out="candidate2.png")
```

### Molecules in their tomograms

A Place molecules job is drawn by its own page (the molecules as instanced surfaces in the tomogram), which
`placerender.Scene` drives the same way. A Scene holds a camera, a look, surface levels and hidden types, and applies them
to a fresh page for every picture or movie:

```python
r = prj.place_molecules(particles=["144"], tomograms=142).wait()
s = r.scene("TS_01")                                    # a tomogram of the job (default: the saved or first one)
s.camera(axis="tilted", zoom=2, at_a=[0, 0, 0])         # axis z / y / x / side / tilted, turn_deg, tilt_deg, zoom,
s.look(tomo="slab", slab_a=600, color_by="class")       #   at_a: the view's centre in Å of the tomogram's frame
s.render("ts01.png", width=2400)
s.movie("ts01.mp4", seconds=8)                          # a turn about the view's vertical axis
s.movie("fly.mp4", keys=[dict(axis="z", zoom=1), dict(axis="tilted", zoom=3, at_a=[500, 0, 0])], seconds=6)
# single particles: the starred micrographs only, on a GPU; series="5" = the 5 with the most copies, "all" = every one
r = prj.place_molecules(particles=["24"], micrographs=46, gpus="auto").wait()
s = r.scene()
s.look(image="residual")                                # micrographs: the micrograph or its residual
```

Look keys: `tomo` (slice, slab, off), `axis`, `pos` (0 to 1 along the axis), `thick_a`, `slab_a`, `contrast`, `invert`,
`clip`, `box`, `ao`, `shadows`, `outlines`, `detail` (above 1: finer surfaces than the screen needs), `budget` (triangles
per frame) and `color_by` (type, class, score, depth, orientation, half, localres, membrane). Movies are PNG frames joined
by ffmpeg (.mp4, .webm or .gif; without ffmpeg the frames stay in a folder). The launcher tries playwright's full
Chromium on the GPU (ANGLE over EGL, then Vulkan) and falls back to SwiftShader; `s.info` names the renderer. On the RTX
5090 workstation a 1600 × 1200 picture of TS_01 of the RELION 5 HIV tutorial (25,834 copies of two types in five
tomograms, 5,051 in TS_01, 8.0 million triangles) took 3.1 - 3.6 s including the browser start, a 960 × 720 movie 0.29 s
per frame; on SwiftShader a 1200 × 900 picture took 13.6 s. MCP: `place_molecules`, `molecules_scene`,
`render_molecules`, `molecules_movie`.

## Array functions

These functions take and return numpy arrays and run on the GPU when one is present (`CELERIS_DEVICE=cpu` selects the
CPU). Arrays are indexed `(z, y, x)` with the centre at voxel `n // 2`.

| | |
|---|---|
| `cel.read_mrc(path)`, `cel.write_mrc(path, data, apix)` | `(array, apix)` |
| `cel.mask(volume, apix, res_a=, threshold=, halves=(h1, h2), include=, exclude=, segments=, invert=)` | soft solvent mask (`masking.auto_mask` / `make_mask`) |
| `cel.sharpen_maps(h1, h2, apix, mask=None, b_factor=, mtf=, local_res=)` | the Sharpen job's post-processing: dict of map, mask, resolution, B-factor, FSC, warnings |
| `cel.fsc(a, b, apix, mask=None)` | FSC; with a mask also masked, phase-randomised and corrected curves |
| `cel.local_resolution(h1, h2, apix, mask)` | `(A per voxel, stats)` |
| `cel.resample(volume, apix_in, apix_out, box=0)` | exact Fourier resampling: `(map, apix reached)` |
| `cel.flip_hand(volume)` | mirror about the centre voxel |
| `cel.align_maps(mov, ref, apix)` | rotation, shift and hand: dict with aligned, R, t_a, flipped, score, FSC |
| `cel.projections(volume, angles, apix, shifts_a=, ctf_params=)` | projections at RELION Euler angles (k, 3) or matrices (k, 3, 3) |
| `cel.ctf(box, apix, defocus_u, defocus_v, angle, voltage, cs, amp_contrast)` | the CTF, zero frequency at the centre (`half=True`: rfft2 layout) |
| `cel.read_model(model, assembly="")` | an atomic model from a file or a PDB id (`modelval.Model`: xyz in Å, element, B, names, chains) |
| `cel.fit_model(model, volume, apix, resolution_a, origin_a=(0, 0, 0), sym=, check_hand=, search=, per_chain=, copies=)` | rigid-body fit (`modelfit`): dict with the placed model (every copy; copies = 1, n or "auto"), R, d (x_map = R x + d), cc, hand, copies, solutions, confidence |
| `cel.model_map(model, resolution_a, apix=0, box=0, origin_a=None)` | the model's map: `(map, apix, origin)` |
| `cel.validate_model(model, volume, apix, origin_a=, half1=, half2=, resolution_a=)` | the model-vs-map report: summary, chains, residues, worst residues, FSC curves |

Atomic model coordinates are in Å in the map's frame: voxel = (x − origin) / apix, with the origin taken from the map
file's header (0 for maps written by Celeris).

`cel.Session` is the 2D classification session (`session.py`). `prj.session(particles_job)` opens a session on a
job's particles.
