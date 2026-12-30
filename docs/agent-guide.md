# Processing a dataset with Celeris: instructions for AI agents

This page is for an AI agent (or a person scripting Celeris) that takes a dataset from movies to a refined map, a
model or a subtomogram average. It says how to drive Celeris, what to run in which order for each kind of data, what
to read after each job and how to decide on the next one, when to stop and when to ask the user, how to judge and
compare maps honestly, how to report, and how to behave on a shared machine. The last section is the per-job guidance:
for every job type, when to run it, when not to, what it needs, what to read after it and its pitfalls. Every "good value" below comes
from a measured run recorded in this repository; the source is named next to it. Where nothing was measured, the
page says so.

Read with it: [the single-particle guide](guide-spa.md) (the same chain for a dashboard user, with more settings),
[shared jobs](guide-shared.md), [Python API](python-api.md), and [presets](presets.md).

## Ground rules

1. The user decides: which 2D classes are good, the symmetry, which map is final, and anything that deletes data or
   uses GPUs someone else is using. Propose, label the proposal as yours, and wait. Details in
   [Decisions that belong to the user](#decisions-that-belong-to-the-user).
2. Never write a number you did not read from a job's summary, result files, figure data or log. Name what it
   measures (which FSC, which mask, which reference) and the job it came from. Read numbers as data
   ([Reading results as data](#reading-results-as-data)), not off a picture.
3. Every run is a new job. Never edit, move or delete files inside `jobs/` or `data/` by hand: the catalog
   (`project.db`) would no longer match them.
4. One change at a time when you test a setting, and compare like for like
   ([Comparing two runs fairly](#comparing-two-runs-fairly)).
5. Say what you did not check. A map that "looks fine" was not validated.
6. Keep a step only if it helps, measured on the same particles in the same mask
   ([Keep a step only if it helps](#keep-a-step-only-if-it-helps)).
7. Before choosing a job type, read its guidance ([Per-job guidance](#per-job-guidance-when-to-run-each-job-and-when-not-to);
   `help(prj.<method>)`, MCP `job_help`, the *When to use / when not to* block of the dashboard's form).

## Three ways to drive Celeris

*Python API* (best for agents: every job type, every result, the same queue as the dashboard; docs/python-api.md):

```python
import celeris as cel
prj = cel.open("/data/projects/mydata", create=True)
prj.jobs()                          # DataFrame of every job: id, type, status, inputs, key numbers
r = prj.job(69)                     # a JobResult by number, "069" or folder name
r.summary                           # the job's summary.json as a dict: every number on its page
r.log(tail=30); r.figures()         # run log, figure files
h = prj.refine3d(particles=64, poses=57, sym="C3", wait=False)   # queued like a dashboard job
h.status; h.wait()                  # wait() also starts queued jobs when their inputs are ready
help(prj.refine3d)                  # every setting with its help text
```

A job method takes inputs (a JobResult, a job number or `"latest"`), then settings by their code names, then
`preset=`, `gpus=`, `label=`, `wait=`. Unknown settings are an error. A job that waits for the user (a Select in mode
wait, a Curate review, a Pick without a diameter) raises `cel.JobWaiting`; a failed one raises `cel.JobFailed` with
the end of its log.

*MCP server* (`celeris-mcp`, stdio; celeris/mcp_server.py): `agent_guide` returns this page (also the resource
celeris://docs/agent-guide), `job_help(job_type)` one job type's guidance (when to run it, when not to, before, after,
pitfalls; `job_types` lists every type in short, `job_types(job_type)` one type with every setting). Project tools `project_open`, `import_movies`,
`process_movies` (MotionCtf, Pick and Extract together), `job_types`, `job_presets`, `new_job(job_type, inputs,
settings, preset=..., each=...)` (`each=True` with several classes for the particles input, e.g. `{"particles":
["33:1", "33:2"]}`: one job per class instead of their join, each as if made alone, all checked first and made all or
none; Python `prj.run_each`), `check_job` (new_job's checks, nothing made: call it when unsure),
`input_candidates(job_type, input)`, `next_jobs(job)` (the Next button's proposals), `job_status`, `job_report` (key numbers and figures),
`job_data(job, name, key, offset, limit)` (any result as data in bounded pages: files, tables, figures' series, the
summary, checks, particles, micrographs, picks, FSC, classes, the map; `name` empty lists them), `job_figure(job,
figure)` (a figure as a PNG and its data; `figure` empty lists them), `micrograph_image(job, stem)` (a micrograph with
the job's picks and the panel's values for it), `select_classes`, `initial_model`,
`refine3d`, `hetero_refine`, `polish`, `sharpen`, `resume_job`, `project_disk`, `purge_job`, `rebuild_job`,
`delete_job`, `model_edit(job, steps, save_label)` (Exemplar's edits of a Refine model / Fit model job without the page;
Python: `JobResult.edit()`, docs/python-api.md "Editing a model"). The 2D session tools (`load_particles`, `classify`, `show_classes`, `suggest_good`, `select_good`,
`save_selection`, `release_gpus`) keep one particle set on the GPU for fast repeated 2D work. `suggest_good` only
proposes; `select_good` is the decision.

*Command line*: `celeris -i particles.star -o runs/k50 --K 50 --diameter 250 --max-res 12` is a one-shot 2D
classification of a particle file (no project). `celeris tutorial`, `celeris cite`, `celeris update` are examples of the other
subcommands; `celeris --help` lists them all. Single project jobs are not run from the command line (only whole workflows, `celeris workflow apply`): use Python or MCP. `celeris jobs PROJECT` lists a project's
jobs (number, type, label, status, key numbers, input jobs, finish time; `--type`, `--status`, `--all`, `--long`, `--json`)
and `celeris job PROJECT N` shows one (inputs, settings that differ from the defaults, key numbers, result files, `--log N`
last log lines); both only read the project and are safe while a dashboard runs it.

The dashboard (`celeris-web`) shows the same project and queue. The user may be watching it while you work; anything
you queue appears there.

### Reading results as data

Everything a job page shows is available as data; pictures are for people and for checking by eye.

```python
r.outputs()                         # every result: name, kind, path, bytes, the call that reads it
r.read("views.json")                # a result by its outputs() name, never a path: json -> dict, csv -> DataFrame,
                                    #   npz -> arrays, star -> blocks, mrc -> (array, apix), cif / pdb -> model,
                                    #   "table:<name>" -> DataFrame
r.figure_names(); r.figure_data("fsc_directional")   # a figure's panels: axes with units, series as numpy arrays
r.figure_table("progress")          # the same as one long DataFrame (panel, series, label, x, y, units)
r.checks()                          # the page's Checks card: half-set record, warnings, Nyquist note, purged note
r.warnings(); r.validation()        # the warnings; the half-set record
r.tables(); r.table("rejected")     # sharded tables besides particles() / picks()
r.micrograph_values()               # the micrograph panel's values, one row per micrograph
m = r.micrograph("stem")            # a micrograph (binned array) with this job's picks
```

A figure's data hold what was drawn: long curves are thinned to 4,000 points and scatters to 20,000 when the figure is
written, and panels drawn as pictures (map projections, colour bars) carry none; the arrays behind them are read with
`r.map()`, `r.read()` or `r.particles()`. On a resolution axis the values are spatial frequencies (1/Å) and the tick
labels are resolutions; the axis's `note` says so. Through MCP the same data come from `job_data` and `job_figure`,
and `micrograph_image` draws a micrograph with its picks.

## Before the first job

- Say who you are, for the project's audit trail (audit-trail.md): through MCP call `identify` first
  (agent, model, session); from a shell set `CELERIS_AGENT_MODEL` (and `CELERIS_AGENT` when the client is not Claude
  Code, Codex or Gemini CLI) before the first command. Every entry and every job you make then records the agent, its
  client and the model (job parameter `requested_by`). The model is recorded as stated, not verified: give the true one.

- Read `prj.jobs()` and the project's `JOBS.md`. Do not start what is already there, and never touch a job that is
  running (status running or queued) unless the user asked.
- Read the sample record (`prj.sample`). Fill it only with values the user gave (`prj.set_sample(...)`); never put a
  symmetry there that the user did not state.
- Ask for what the movies cannot tell you: pixel size, total dose, gain reference, super-resolution or not, the
  particle's approximate size, the symmetry if known. Write down what the user said and what you assumed.
- Check the machine: free GPUs (`nvidia-smi`), free disk where the project and the scratch folder are (`df -h`), free
  host memory (`free -g`). See [GPU and memory etiquette](#gpu-and-memory-etiquette).

## After every job: read, decide, record

The same five checks after every job, before the next one is queued. `prj.job(N)` (MCP `job_status`, `job_report`,
`job_data`) gives each of them; `r.checks()` (MCP `job_data(job, "checks")`) lists 2 and 4 as the job page does.

1. *Status.* `failed`: read the end of the log (`r.log(tail=40)`); the error names the input or setting at fault. Fix
   that and make a new job; do not queue jobs on a failed one. `waiting`: the job waits for the user (a review, a
   Select in mode wait, a Pick without a diameter); say so and stop.
2. *Warnings.* Every entry of `warnings` in the summary is read and either acted on or quoted in the report. A warning
   is never silently ignored.
3. *Key numbers.* The summary keys of the job type (the per-job guidance below, *After*, and the
   [quick reference](#quick-reference-where-to-look)) against the expectation written down before the job ran.
4. *Half-set record* (3D jobs): `validation` verified, unknown or compromised. Compromised (one particle or filament in
   both half sets, near-duplicate picks split across the halves, halves that were joined) means the FSC is not a
   gold-standard measure: find the cause before going on.
5. *One figure.* Look at the job's main figure (`r.figures()`, MCP `job_figure`; the job page's hero): the class
   gallery, the map views, the FSC curves, the picks on a micrograph. A number that disagrees with the picture is
   investigated first.

Then one of four decisions, written down with its reason:

- *Continue*: the result meets the expectation; queue the usual next step.
- *Change and repeat*: one setting changes, with the reason; the new job is compared with the old one in the same
  mask on the same particles ([Keep a step only if it helps](#keep-a-step-only-if-it-helps)).
- *Ask the user*: the next step needs a decision that belongs to the user (classes, symmetry, the final map, deleting
  data, a GPU in use by others), or the result contradicts what the user said about the sample.
- *Stop*: the result will not improve with more processing of these particles (a map at the Nyquist limit of the
  pixel, a resolution that no longer changes between rounds, a [particles vs resolution](#branches) curve that is
  flat), or the data cannot answer the question (no recognisable 2D classes after picking was fixed). Report
  what was reached and what limits it.

## Keep a step only if it helps

Every optional step (CTF refinement, polishing, density-modified references, a 3D classification, a sieve, a larger
box, a preset other than **Default**) is an experiment, not a default:

1. Before the step, note the reference: the job, its resolution (`resolution_interp_a`), the mean FSC over a fixed
   band, and the map-model FSC when an independent model exists.
2. Run the step, then the refinement that uses it, with everything else fixed: the same particles (or the same
   particles corrected), the same starting poses, the same mask (a Create mask job given to both as `mask`), the same
   `max_res_a`, `pad` and symmetry.
3. Compare in that mask: the interpolated crossing, the mean FSC over the band, and the map-model FSC with a model. A
   difference within the spread of repeated runs is no difference: one phase-randomisation draw moved the crossing
   by 0.05-0.09 Å with the seed; the corrected FSC averages 4 draws, and a difference of a few hundredths of an Å
   stays unconfirmed until the map-model FSC or a second seed agrees.
4. Keep the step only when it helps by more than that; otherwise go on from the job before it. Record the decision
   and its numbers ("CtfRefine 041 + Refine3D 042: 3.12 -> 3.10 Å interpolated, same mask: within the noise, not
   kept").

Measured cases where a step did not help: CTF refinement on INX-6 with a good patch CTF (3.61 -> 3.65 Å), dropping
the worst-fitting particles (`drop_frac` 0.1, INX-6 and beta-gal), a larger box on crowded INX-6
micrographs (guide-spa.md). **Gains by step** measures each step of a finished chain at fixed poses.

## Single particle: the procedure

The order the built-in presets follow (docs/presets.md, docs/guide-spa.md "The route at a glance"). For each job:
the call, what to read in its summary (`r.summary[...]`), what is good or bad by the recorded measurements, and what to
change. The checkpoints where the user decides are marked *Ask*.

### 1. Import movies and Motion correction & CTF

```python
mv = prj.import_movies(movies="/data/session/*.tiff")
mc = prj.motion_ctf(movies=mv, apix=0.66, dose_total=50, gain="/data/gain.mrc", gpus="any:2")
```

- `apix` is the movie's pixel; for super-resolution movies give the super-resolution pixel and preset
  **Super-resolution movies (bin 2)**. `kv` 300 and `cs_mm` 2.7 are the defaults.
- Read: `micrographs`, `ctf_fit_res_a` (median and outliers), `defocus_a`, `astigmatism_a`, `drift_a`, `ice_a`,
  `ctf_failed_micrographs` and `warnings`. A failed CTF fit means no Thon rings agreed with it or its defocus sits at a
  bound of the search range: widen `defocus_min_a` / `defocus_max_a` or move `ctf_res_lo_a` / `ctf_res_hi_a`.
- Speed for planning: MotionCtf took 2.1 s per movie on 820 K2 movies of CB1 (EMPIAR-10288) on one RTX 4500 Ada
  (records/benchmarks/benchmark-e2e.md); the beta-gal chain MotionCtf + Pick + Extract on 192 movies took 6.1 min
  on one GPU, 3.7 min on two and 2.5 min on four RTX PRO 4500 Blackwell (guide-spa.md). Several GPUs (`gpus` "any:n" or "all") help thousands of movies.
- Only motion-corrected micrographs, no movies: **Import micrographs** (`prj.import_micrographs`) makes the Import and
  Motion & CTF jobs itself; every later job takes that Motion & CTF job. Its `ctf` is fit (here) or taken from a
  cryoSPARC exposures file or RELION micrographs_ctf.star given as `ctf_file`. Polishing needs movies and refuses these. **Export picks** sends a picking job's
  picks back to cryoSPARC (Import Particle Stack) or RELION.

### 2. Curate micrographs

```python
cu = prj.curate(micrographs=mc, preset="CTF better than 6 Å")
```

- The recipe keeps micrographs whose CTF fit reaches 6 Å (`max_ctf_fit_a` 6). Motion limits stay off by default:
  motion that costs resolution shows in the CTF fit (guide-spa.md, Curate).
- Read `accepted`, `rejected`, `rejected_by`. If most micrographs fail, look at the CTF-fit histogram before loosening
  the limit. Preset **CTF better than 6 Å, review** waits for the user to go through them; do not confirm a review
  for the user.
- Pass the Curate job to the picker (`curate=cu`), so only kept micrographs are picked.

### 3. Pick particles

```python
pk = prj.pick(micrographs=mc, curate=cu, diameter_a=120)
```

- `diameter_a` is the particle's short dimension. Without it the job waits for the user to measure one.
- Read `picks`, `picks_per_micrograph`, `candidates`. The automatic threshold aims at about one pick per particle
  (guide-spa.md). Look at a few micrographs with picks drawn (`pk.micrograph(stem)`, MCP `micrograph_image`, or the
  Pick page) before going on: picks on carbon or ice edges mean `region_filter` / `region_min` or a review.
  `pk.micrograph_values()` gives picks, CTF fit, drift and ice per micrograph to find the ones to look at.
- A changed threshold does not need a new picking: `pipeline.rethreshold` (the Pick page's Apply to all; MCP
  `rethreshold_picks`) makes a new Pick job from the stored candidates.
- Better picks come from the data itself: after a first 2D round, pick again with the good classes as `templates`, or
  run **Learned picking** with the Select as `positives` (in a comparison with Topaz trained on the same particles,
  written before the runs, Learned picking was the better picker on one of three sets after 2D classification and
  level with Topaz on the other two; docs/picking-benchmark.md, records/benchmarks/picking-vs-topaz-3d.md).
- Poor 2D classes almost always mean poor picks. Fix picking first; do not push poor classes through 3D (four
  refinements of poor classes all stopped at 6.6 Å).

### 4. Extract binned for 2D

```python
ex = prj.extract(picks=pk, preset="64 px for 2D cleanup")
```

- The raw box is automatic (the particle plus its CTF-spread signal); the saved box is Fourier-cropped. Read
  `particles`, `apix`, `box`, `box_a`. Extract warns when the box is under 1.5 x the particle.
- `particle_a` (the longest dimension) defaults to 1.3 x the Pick job's diameter.

### 5. 2D classification and Select classes

```python
c2 = prj.class2d(particles=ex)                                       # the defaults: K 50
classes, apix, table = c2.classes()                                   # images + per-class table
```

- Read the class `table` (particles, conf, res_a per class), `inverted`, `mask_a`, and look at the gallery image. A
  good class has a recognisable particle with internal detail and a resolution near the box's limit; junk is ice
  edges, carbon, blobs, lattice-like texture, or single bright dots.
- Timing (the default 25 iterations; preset **More iterations (40)** takes 1.4-1.6x as long): beta-gal 8,731 particles in 57 s; 1.23M particles in
  6.4 min with **Large dataset (≥1M)** (presets.md);
  an unpublished set of 2.63M particles at 72 px, K 50, in 210 s on two GPUs.
- Repeat on the kept particles until no junk class is left. **Clean classes (more classes, 3 repeats)** gives each
  particle a probability of being good.
- *Ask*: the choice of classes is the user's ([below](#decisions-that-belong-to-the-user)). Show the gallery and your
  proposed list; then `c2.select([...])` with the user's list. Each Select of a 2D classification also writes the rejected
  set (`NNN_select_rejected_Kcls_ofMMM`), which can be classified again to rescue particles.

### 6. Ab initio 3D

```python
ab = prj.initial_model(class2d=sel, sym="C3", n_models=2)     # sym only as the user stated it
```

- *Ask*: the symmetry is the user's: never applied unless the user states it. Without one, run C1.
- Read `class_table` (particles, share, resolution, `cfar` per model) and look at the map views. **Several models**
  (`n_models` 3, independent seeds) sorted a simulated mixture of two structures right 70 % of the time against 54 %
  for one model (comment in celeris/jobs_initial.py).
- The hand of an ab initio map is arbitrary. FitModel tells you later (`cc_other_hand`); **Map tools** flips it.
- A model at the binned pixel size reports a resolution at Nyquist (2 x the pixel). That number says only that the
  box limits it; see [Nyquist](#judging-maps-honestly).

### 7. 3D classification (optional, to clean)

- **3D classification** preset **See the diversity (K 5, 8 Å)** at the consensus poses. Read the summary key
  `reproducibility` (the `check_halves` test). Equal class sizes and confident posteriors do not show that a split
  is real.
- **Multi-model refinement** preset **Clean with decoys (junk removal)**: particles that fit no structure gather in the
  decoys; on HCN1 (EMPIAR-10081) the map's class kept 21.8k of 39.4k particles (presets.md).
- Judge a selection by a model, not by its size: on INX-6, classes kept by resolution (62-86 % of the particles in
  three seeds) gave density-modified maps with a map-model FSC 0.5 of 3.46-3.47 Å against 3.49 Å for all particles
  and 3.51-3.57 Å for random subsets of the same sizes, and the particles kept depended on the seed
  (records/benchmarks/class3d-cleaning-044.md).

### 8. Re-extract

```python
ex2 = prj.extract(picks=pk, recenter=r_binned, preset="Nyquist ~2 Å (full)")
```

- Re-centre on the best 3D alignment (`recenter`), keep only selected particles (`select`). Read
  `recenter_shift_median_a` and `recenter_shift_p95_a`.
- Go to a fine pixel only when the binned map is limited by its box: its FSC is still high at Nyquist (the
  `fsc_solvent` curve ends near 1) or the map reaches ~5 Å. Fine stacks of a map that stays at 6-7 Å waste disk.
- Box size matters at ~3 Å: beta-gal (EMPIAR-10204, 5,131 particles at 0.885 Å/px) 212 -> 283 Å box went
  3.03 -> 2.95 Å (records/benchmarks/untraced-044.md); on crowded micrographs a larger box was
  neutral to worse (INX-6 296 -> 394 Å).

### 9. 3D refinement

```python
r1 = prj.refine3d(particles=ex2, poses=ab, sym="C3")                        # Standard
r1 = prj.refine3d(particles=ex2, poses=ab, sym="C3", preset="Fast look")    # a first check, ~1 min
```

Read after every refinement:

| key | what it is | reading |
| --- | --- | --- |
| `resolution_a`, `resolution_interp_a` | corrected masked FSC 0.143 (RELION's rule), and the interpolated crossing | the headline; a few hundredths of an Å: confirm by a model or a second seed |
| `resolution_unmasked_a`, `fsc_set` | the other curves of the FSC set (tight, loose, spherical, unmasked) | a corrected curve far finer than the unmasked one: look at the mask |
| `orientation_change_deg_median`, `orientation_change_over_10deg` | how far poses moved from the start | > 30 % moved more than 10° warns: the start did not fit this map |
| `view_coverage`, `scf` | sphere of views occupied, Fourier sampling | low SCF smears the map along missing views |
| `directional_fsc` (`cfar`) | cones of 20° | cFAR < 0.5 warns of preferred orientation when the cones differ beyond an isotropic noise null (`noise_null.ratio` >= 1.75; `null_cfar` = what isotropic maps read at these shells); most cones at Nyquist means "not measured" |
| `validation` | half-set record | verified = gold-standard FSC, not a right map |
| `warnings`, `sharpened` | page warnings; the job's own sharpening (B factor, resolution) | read every warning |

- Presets: the defaults (**Default**) through the chain; **High resolution** (`marginalize` 4, `ref_denmod`, `mtf` auto) as the last
  refinements; **Membrane or flexible** adds the micelle floor to local regularisation (`local_reg_mask_floor` 0.6;
  docs/local-regularisation.md) and a wider alignment band (`align_res_factor` 2) to High resolution's settings; **Small / low-SNR particle** (experimental, one set) for particles that stop at ~4-6 Å. Same particles and start, all with
  `local_reg` off, map-model FSC averaged over the highest-resolution band: beta-gal 0.521 (Standard) -> 0.558 (High
  resolution), HCN1 0.525 -> 0.637; Membrane or flexible HCN1 0.710, CB1 0.635 (guide-spa.md,
  records/benchmarks/guide-spa-runs.md).
- Starting poses: give the refinement or ab initio job as `poses`; each half then starts from its own half map when
  those poses made them (`start` "half maps" in the summary). Without poses every particle searches from 30 Å, or,
  from a reference job reconstructed from particles whose resolution is at least 1.5 x finer, from the particle
  diameter / `search_res_elements` (8 - 30 Å).
- "pad 1" in the log means the 3D spectra did not fit the GPU at pad 2. It cost HCN1 0.004-0.013 on the model
  (guide-spa.md), and the half-set record is then at most unknown (simulated pure noise from a 15 Å start: 8 of 20
  seeds finer than 14 Å at pad 1, none at pad 2; tests/test_refine_honesty.py). Set `max_res_a` a little coarser than Nyquist, use a larger GPU or a smaller box so pad 2 fits, or note it.

### 10. CTF refinement, Particle polishing, and refine again

```python
ct = prj.ctf_refine(refine=r1)
r2 = prj.refine3d(particles=ct, poses=r1, sym="C3")
pol = prj.polish(refine=r2)                  # needs movies; gains not established coarser than 4.5 Å
r3 = prj.refine3d(particles=pol, poses=r2, sym="C3", preset="High resolution", max_res_a=2.4)
```

- CtfRefine: read `delta_abs_median_a` (median |defocus change|), `optics_fit_gain_pct`, `optics_corrected`,
  `beam_tilt_mrad`. Optics are applied when a held-out test passes (`optics_apply` heldout: fitted on one
  half set, the other half set's fit rises by >= `optics_min_z` 3 standard errors; `optics_heldout_z`,
  `optics_heldout_gain_pct`); `optics_apply` threshold = a fixed 0.1 % gain rule (`optics_min_gain_pct`). A second round
  that moves defocus by a few Å has converged.
- Measured: beta-gal (EMPIAR-10204, 5,131 particles in a 340 Å box) 2.952 -> CtfRefine 2.848 -> Polish 2.829 Å
  (interpolated crossings; records/benchmarks/untraced-044.md); INX-6 with a good patch CTF did not gain
  from the first round (3.61 -> 3.65 Å) (guide-spa.md). Polish sets no resolution limit by default
  (`min_resolution_a` 0; a coarser-than-4.5 Å refinement logs a note): it gained on maps at 3.97 - 4.47 Å and on none at
  6.8 - 8.9 Å (records/benchmarks/polish-coarse-maps.md; one 8.6 Å map got worse in a fixed mask), scored in the band the tracks were fitted on: on pure-noise frames the
  track fit reproduces the reference within that band, so part of the 4 - 4.5 Å gain may be reference bias (EMPIAR-10204
  at 3.0 Å, scored on shells the fit did not use: +0.027 map-model FSC). After Polish on a coarse map, compare the next
  refinement with the current one in the same mask.
- **Refinement rounds (CTF, polishing, refinement)** (RefineChain) runs the loop. The half-map FSC can rise while the
  map moves away from an atomic model: judge rounds on a model (guide-spa.md).

### 11. Sharpen, Density modification, validation

- Refinements sharpen their own map (`sharpen`, `local_res`): a separate **Sharpen and local resolution** is only for
  another mask, B factor or local-resolution window. Sharpen is global (Guinier B + FSC weight); its B agrees with relion_postprocess within ~10 Å².
- **Density modification**: read `resolution_a` (cross-validated), `resolution_input_a`,
  `resolution_modified_halves_a` (optimistic: beta-gal 2.53 vs the cross-validated 2.83 Å). One cycle; more
  cycles were worse.
- With an atomic model: **Fit model into map** (FitModel: `cc`, `cc_other_hand`, `hand_flipped`, `confidence`), then
  **Map vs model validation** or **Refine model in map** (`q_mean`, `cc_mask`, `cc_box`, `cc_peaks`, map-model FSC).
  Only an independent model (one not built into this map) is a fair judge of the map.

### Branches

- **Local refinement** for a flexible region (mask + `fulcrum`), **Particle subtraction**, **Symmetry expansion**.
- **Particle sieve** (Sieve) on a finished refinement: beta-gal (EMPIAR-10204) 30,000 particles, 18,421 kept, mean
  map-model FSC over 3.5-2.8 Å 0.692 against 0.675 for all particles and 0.605 for a random 18,420 (one run per
  condition; Supplementary Note 17 of the manuscript). Then refine the kept set and check it on a model.
- **Modes3D**: a mode with half-set |cc| below 0.5 is noise. **Particles vs resolution** before asking for more data.
- **Score particles against a map** (MapScore) finds junk; it removed weak particles on INX-6 (the 15k removed: 4.25
  vs 3.97 Å for a random 15k).

## Negative stain

Stain differs from cryo-EM in contrast (protein bright), input (often single images), CTF (weak or no Thon rings) and
the result (2D classes and a ~20-30 Å map). [The negative-stain guide](guide-negative-stain.md) has every setting.

1. Mark the data as stain on **Motion correction & CTF** (`stain`, preset **Negative stain (single images or few
   frames)**). Ask the user for the voltage (`kv`: often 120 or 200 kV) and the pixel size. Choose `ctf` with the
   user: fit (Thon rings visible), flip, or none (no usable rings).
2. **Curate micrographs** with preset **Negative stain (no CTF-fit limit)**, or skip it.
3. **Pick particles (automatic)** with preset **Negative stain** (`dark` off), **Extract particles** with preset
   **64 px for 2D cleanup** (white particles stay white: contrast from the Pick job).
4. **2D classification**, then **Select classes**: on stain the automatic Select does not work, and the Select waits
   for the user's choice.
5. **Ab initio 3D** and **3D refinement** (C1 unless the user states a symmetry). On NF155 (EMPIAR-11400) the refined
   map reached 18.4 Å (guide-negative-stain.md).
6. Stop there. CTF refinement refuses particles without a CTF, particle polishing refuses
   single-frame micrographs, and density modification is meant for high resolution.

Check after each step: picks on the particles and not between them (between them: `dark` is wrong); classes with
bright protein; a 3D map with bright protein (dark: the particles were extracted inverted and no 2D classification ran
on them). Stain flattens particles and favours views: report the map as a stain map at its resolution.

## Helical filaments

[The helical guide](guide-helical.md) has the route and its settings. The helical symmetry, like a point group, is the
user's: the symmetry jobs propose candidates, the user chooses one.

1. **Import movies** -> **Motion correction & CTF** -> **Pick particles (automatic)** with a filament width (preset
   **Filaments (traced)**), or **Pick filaments by hand** / **Learned filament picking** when tracing fails.
2. **Extract particles** (preset **Filament segments (Nyquist ~3.7 Å)**), **2D classification** with preset
   **Filament segments (turned one way)**, **Select classes** with the user's choice.
3. Symmetry known (the user states rise, twist and the point group about the axis): helical **3D refinement**
   (preset **Helical refinement from a lattice start** without a map, or from C1 poses). Symmetry unknown: **Ab
   initio 3D** in C1, a C1 **3D refinement**, then **Helical symmetry** on the C1 map (and on the 2D classes before
   it). Show the candidate families to the user and wait for the choice; the workflow **Filament
   segments to helical symmetry** queues the refinement itself (`then_refine` auto) and is used only when the user
   asked for it.
4. Amyloids (rise ~4.75 Å, twist ~-1°): **Amyloid initial model from 2D classes**, then helical refinement.
5. Re-extract at full size, then **CTF refinement** and helical **3D refinement** in cycles.
6. Validate against a deposited map (**Map tools**, align) or an independent model (**Map vs model validation**).

Check after each step: `sym` stays C1 and the point group about the axis goes into `helical_sym`; the refined rise and
twist agree between the halves; the map shows separated subunits (a groove screw or a multiple of the generator
refines poorly); a map of the wrong hand needs the twist's sign reversed. A refinement from a featureless cylinder can
converge to a wrong map at the same reported resolution: check it against the symmetry search or a deposited map
(guide-helical.md "From a featureless cylinder"). All helical job types are experimental.

## Tomography and subtomogram averaging

[The tomography guide](guide-sta.md) has the route; every tomography job type is experimental (measured on the RELION
5 tutorial and in-situ ribosomes).

1. **Import tilt series**: ask the user for the dose per tilt, the defocus handedness (`hand`) and, when the summary
   says the pixel size was inferred, the movie pixel size.
2. **Tilt motion correction & CTF** (`bin` 2 for super-resolution movies), **Align tilt series** (read the residual
   and the alignment figure per series; fewer than 8 landmarks warns), **Reconstruct tomograms** (for template
   matching, `ctf` none).
3. Look at the tomograms before picking. **Pick in tomograms** (spheres, template, blobs, filaments, learned, RELION
   picks) or **Pick by hand in tomograms** (the user's clicks).
4. **Extract tilt stacks** at bin 6 or 2, **Reconstruct subtomograms** for a first map, **Subtomogram refinement**
   (the user's symmetry), **Tilt CTF refinement** and **Tilt alignment polishing**, re-extraction at bin 1 with the
   corrected tilt series, refinement again. The workflows **Tilt series to a refined map** and **Picks to a refined
   map** queue this route; each job is still checked as it finishes.
5. **Subtomogram 3D classification** with `check_halves`: classes that do not come back in both halves split one
   population by noise.

Check after each step: the hand (a template and its mirrored copy: the right hand gives clearly more picks above the
threshold); the import's pixel size; tilts left out by the alignment (`reject_tilts`; a series with more than half
left out is not aligned); poses compared per half set on small sets (a half set can drift as a whole). Compare maps in
one mask, box and frame (RELION's mask_fsc.mrc for the tutorial). Dynamo users: **Import from Dynamo**, **Crop
subtomograms**, **Subtomogram averaging (3D)**, **Export to Dynamo**.

## Model building and validation

Model jobs are experimental except **Refine model in map**, **Map vs model validation**, **Map from model** and
**Model along a motion** (uimeta.MATURITY).

1. Placement: **Fit model into map** (a PDB id or file). Read `cc`, `cc_other_hand`, `hand_flipped` and `confidence`,
   and look at the fit: in the benchmark whole models were placed right in 35 of 38 runs, and 2 jobs placing single
   chains put a wrong copy without a warning. A map that fits the mirrored model better is the mirror image of the
   model's hand; flip it with **Map tools** before depositing or comparing.
2. No model: **Model from sequence** at 3-6 Å from the sample's sequences; inspect the unplaced fragments.
3. **Density modification** for building (judge it by the map-model FSC, not the modified halves' own FSC).
4. **Refine model in map** (`use_half` for a work / free test); `morph` when domains sit several Å from their density.
5. **Map vs model validation**: map-model FSC, CC_mask / CC_volume / CC_peaks, Q-scores, geometry. The numbers
   Phenix also computes agree within ~0.03 (CC) but are not identical; a claim against Phenix needs phenix.molprobity
   and map_model_cc runs.
6. **Ligand report**, **Find unexplained density**, **Model interfaces** for the questions they answer.

Only an independent model (not built into this map) judges the map. A model refined into the map judges the model.

## Common failures and how to recover

| symptom | likely cause | what to do |
| --- | --- | --- |
| a job failed at once | an input or setting refused (the error names it) | `check_job` / `prj.check(...)` before new_job; fix that input |
| CTF fits fail on many micrographs | defocus at a bound of the search, a fit band without rings | **Refit CTF (keep motion correction)** with another `defocus_min_a` / `defocus_max_a` or `ctf_res_hi_a` |
| few or no picks | wrong `diameter_a`, wrong contrast (`dark`), strict threshold on crowded micrographs | measure the diameter on a micrograph; lower the threshold on the Pick page (Apply to all) |
| 2D classes are junk | poor picks | template picks from the best classes, or **Learned picking** on the user's selection; do not take junk classes to 3D |
| ab initio map is a blob or wrong | junk in the selection, too few views, very low signal-to-noise | clean 2D again; `start` classes; preset **Several models** |
| refinement stalls at the binned Nyquist | the pixel, not the particles | re-extract at a finer pixel (preset **Nyquist ~4–5 Å** or **Nyquist ~2 Å (full)**) |
| refinement stalls well above Nyquist | junk, flexibility, states, the CTF | **3D classification** (check `reproducibility`), **Local refinement** of the flexible part, **CTF refinement** |
| > 30 % of poses moved more than 10° | the start did not fit this map | start from a better map, or without poses from 30 Å |
| cFAR below 0.5 | preferred orientation | more particles of the same views do not fix it; check the rejected 2D classes for the missing views; report it |
| corrected FSC rises again past its crossing | the mask correlates the halves | a softer or larger mask; compare in one mask |
| `validation` compromised | duplicates in both half sets, joined overlapping sets | remove duplicates (`remove_duplicates` in **Join, split or filter particles**) and refine again from a clean split |
| a job waits | it waits for the user (review, Select, a diameter) | tell the user what it needs; do not confirm it for the user |
| out of GPU memory | box too large for pad 2 / the card | `max_res_a` a little coarser than Nyquist; a GPU with more free memory; never another user's GPU |

## Decisions that belong to the user

- *2D class selection.* Show the gallery with counts and resolutions and say which classes you would keep and why.
  `suggest_good`, Select mode auto and `autoselect` only propose. If the user delegates the choice, say in every
  report that the selection was the agent's.
- *Symmetry.* Never apply a group the user has not stated, and never switch it on your own. The user states it
  (an automatic detector gave C12 on a smeared C1 map); **Suggest symmetry** (`SymmetryHint`) gives a suggestion the user
  may confirm. Without a statement, use C1. **Balance
  viewing directions (experimental)** and symmetry expansion take the group the user gave.
- *The final map.* Which job is final (the dashboard's *☆ Mark final*, `Project.mark_final`) and what goes into a
  deposition is the user's call. Give the candidates with their numbers.
- *Deleting, purging, cleaning* another person's jobs or data. Ask first.
- *Using a GPU* that another program or person uses, and running anything on a cluster.

## Judging maps honestly

- *Headline*: the corrected masked FSC at 0.143 with the RELION rule (`resolution_rule` "relion"; the
  first-below rule reads one shell finer: beta-gal 2.897 vs 2.924 Å). Quote
  `resolution_interp_a` when comparing.
- *FSC noise*: one phase-randomisation draw moved the 0.143 crossing by 0.05-0.09 Å with the seed; the correction
  averages 4 draws, so differences of ~0.05 Å measured with one draw may be noise, and a difference of a few
  hundredths of an Å is confirmed only by a map-model FSC or a second seed.
- *Nyquist*: a resolution equal to 2 x the pixel size is the box's limit, not the map's. 7.51 Å at 3.75 Å/px
  says nothing about the particles. Directional FSC then warns that anisotropy is not measured.
- **Masks**: every masked FSC depends on the mask. A custom tighter mask raises the number without a better map, so
  compare runs in one mask. Warnings such as "the tight-mask FSC is much finer than the corrected one" or "the
  corrected FSC rises again past its crossing" mean the mask correlates the halves by itself.
- *Map-model FSC* against an independent model is the fair judge when one exists. Density-modified references
  raise the half-map FSC more than the map: HCN1 half maps 0.072 -> 0.216 in the top band while the model rose 0.476
  -> 0.595 (guide-spa.md); INX-6 half maps 0.557 -> 0.612, model 0.624 -> 0.635.
- **Density modification** reports a cross-validated FSC; its modified halves' own FSC is optimistic.
- *cFAR / directional FSC*: cFAR < 0.5 is preferred orientation; more particles of the same views do not fix it.
- *Hand*: FitModel's `cc_other_hand` far above `cc` means the map is mirrored; flip it before depositing or comparing.
- *Another program's map*: check for exact zeros first (a deposited map may be masked; one was 98.6 % zeros, which
  made its CC_box look high). Compare masked with masked and unmasked with unmasked.
- *Solvent noise* shows in CC_box and CC_peaks, not in the FSC.
- *The half-set line* (`validation`): verified means the halves were kept apart beyond a shared low-resolution
  start; it does not say the map is right. Class3D / ModeMaps class FSCs are selection-dependent ("unknown").

## Comparing two runs fairly

- Same particles (same job), same starting poses and half maps, same symmetry, same mask (a MaskCreate job given to
  both as `mask`), same `max_res_a`, same `pad` (fix it: `pad` 0 falls back to 1 on a busy GPU; guide-spa.md "Which
  preset"). Change one setting.
- Compare the interpolated crossing or the mean FSC over a fixed band (e.g. 4.5-3.5 Å), not shell-quantised numbers;
  with a model, the map-model mean over the top band (scripts/refine_presets_eval.py does this).
- A difference smaller than the spread of repeated runs is no difference; one of a few hundredths of an Å needs a
  map-model FSC or a second seed. Repeat once when it
  matters.
- Times measured while other jobs use the same GPU are rough ratios, not absolute numbers.
- The Compare view (Compare in the dashboard's job list, then 2-4 jobs) lines up numbers, differing settings and FSC curves.
- Reports carry the numbers that support a claim.

## GPU and memory etiquette

- Code: only `celeris/gpu.py` names a device; size work from `engine.gpu_free` (free memory less 10 % of the card,
  at least 1.5 GB), never from free memory read directly. `CELERIS_VRAM_GB` caps what a process plans for. `CELERIS_DEVICE=cpu` runs on the CPU.
- Jobs go through the queue and the machine's GPU ledger (docs/gpu-locks.md): a job takes slots on its GPUs and waits
  for them; a program not in the ledger holding 1 GB or more blocks that GPU unless the job has `gpu_busy_ok`. One job
  per GPU is the default; `jobs_per_gpu` 2 shares a card only when you know both fit.
- A 3D job whose working box would fit the GPU but not the memory other processes leave free (as nvidia-smi lists
  them) waits for that memory (`CELERIS_GPU_MEMORY_WAIT_S`, default 900 s), then stops with "Not enough free GPU
  memory", naming those processes; it never makes its maps at a smaller box for that reason. A box the card cannot
  hold at all is lowered and the summary says so (`box_reduced` / `box_capped` and a warning).
- Choose GPUs with `gpus` ("auto", "any:2", "0,2,3"). Keep off GPUs the user reserved for other work, even when they
  look idle.
- Never kill another user's process, a dashboard, or a job you did not start. Stop your own job with
  `JobResult.stop()` (or the dashboard's Stop), not `kill -9`: the queue then releases its GPUs and marks it stopped.
- Host memory: a set that fits neither the GPU nor RAM is kept in a disk-backed file (299k particles at box 360: 78
  GB). It goes to the scratch folder, then the job's data folder. On a shared workstation cap your own Python runs, e.g. `systemd-run --user
  --scope -p MemoryMax=12G -p MemorySwapMax=0 python ...`, and keep data out of /tmp when it is a RAM disk.
- Clusters (docs/clusters.md): batch small runs into one long job. Thousands of seconds-long jobs can overload a shared
  scheduler; keep to a few submissions a day.

## Disk etiquette

- `jobs/NNN_.../` holds small results; `data/NNN/` holds micrographs and stacks and can be purged and rebuilt from the
  recorded parameters (docs/project-design.md). `prj.store.disk()` (MCP `project_disk`) lists space per job.
- Free space with `prj.store.purge(job)` (MCP `purge_job`; `rebuild_job` makes it again) or delete a job with
  `prj.store.delete_job(job)` (MCP `delete_job`): it moves to `Trash/` and is refused while other jobs use it. Never
  `rm` inside a project.
- Fine re-extractions are the largest files (2.6M particles at 72 px are small; 299k at 360 px are not). Re-extract
  finely only when the map earns it.
- Scratch: particle stacks are read through the scratch disk when one is set (`CELERIS_SCRATCH`, project.json or the
  user's lanes.yaml; docs/scratch.md). Delete your own copies and benchmark folders when done; check `df -h` first.
- Particle stacks are .mrcs or Celeris's compact .npy (int8) / .i8z (int8 + zstd) (project setting `particle_format`,
  `prj.particle_format`, or a job's own `particle_format`; each stack-writing job records the one it used; MRC
  precision is the job's `dtype`, float16 default, unused by compact formats; the form shows both as one choice,
  Particle stacks on disk). Read stacks
  through `celeris.particlestore` (`read_images`, `read_rows`), never with mrcfile directly; ExportParticles /
  `JobResult.export` give other programs MRC stacks.
- One writer host per project. Never run two processes on different hosts that write the same project (its catalog
  `project.db`), not even through the Python API or two cluster jobs: SQLite's locks do not hold across hosts on a
  shared or network file system, and two writers can damage the catalog (every later job is then refused until
  `celeris repair-catalog`). Split work by project, or queue it in one process.

## Reporting

- Each number with what it is: "2.79 Å (corrected masked FSC 0.143, job 074's auto mask)", "map-model FSC 0.5 2.77 Å
  against an independent model in the model mask".
- Give the job numbers, the particle count and the pixel size behind every map.
- Say which steps were the user's decisions and which were yours.
- Say what was not checked: no model comparison, one seed only, pad 1, the hand not checked, a class left unexplored.
- Compare with other programs only from a like-for-like run (same particles, one FSC rule, one mask, GPU named).
  Name an unpublished data set only as the user allows.
- Celeris is alpha software: a surprising number is a reason to check the code and the inputs, not to celebrate.
- Steps tried and not kept are reported with their numbers ([Keep a step only if it helps](#keep-a-step-only-if-it-helps)).

A report of a map, in this order: the result (map job, resolution with its definition and mask, particles, pixel size,
symmetry as stated by the user); the route (job numbers and types, with the decisions the user made and those the
agent made); the evidence (half-set record, warnings, cFAR, map-model FSC against an independent model when one exists);
what was tried and not kept; what was not checked; the next step proposed, with the decision it needs.

## Lessons from the benchmarks

Each with its numbers and where it is recorded.

- *The main 3D gap to cryoSPARC is pose search.* Same particles and start map: 10-34 % of particles ended > 20°
  from cryoSPARC's pose (three unpublished data sets 11.6 %, 9.6 % and 33.6 %, HCN1 29 %); started from cryoSPARC's poses
  the Celeris refinement held them. The default rescue search (`rescue_frac` 1) brought HCN1 29 -> 13 % misassigned, 4.62 ->
  4.38 Å (Refine3D settings comments in celeris/jobs_refine3d.py).
- *Rescue twice is enough.* A third rescue pass moved ~1 % more particles and gave no better map (`rescue_iters`
  comment, celeris/jobs_refine3d.py).
- *Reconstruct from unmasked images.* Particle-masked images cut CTF-delocalised signal: HCN1 at cryoSPARC's poses
  4.16 Å with a 150 Å image mask vs 3.74 Å box-wide; the 3D jobs load with a box-edge window.
- *Box size at ~3 Å.* beta-gal 212 -> 283 Å box: 3.03 -> 2.95 Å (records/benchmarks/untraced-044.md); INX-6 on crowded micrographs 296 -> 394 Å: neutral
  to worse.
- *Fine angular steps drift on a flat likelihood.* From cryoSPARC's poses the default steps drifted a median 0.5° and
  ended 5.04 Å; `min_step_deg` 1.3 kept them (4.83 Å) (an unpublished D2 set); in the
  **Small / low-SNR particle** preset.
- *Local regularisation is for maps with disordered parts.* HCN1 and CB1 gained most from it; on rigid beta-gal it
  equals High resolution (docs/local-regularisation.md).
- *Class3D halves check.* A hard Class3D freezes any first partition: a one-state set can give equal classes with
  confident posteriors. Only `check_halves` tests it, and a low value is not proof of noise (a simulated 10 % state
  read r 0.24).
- *A smaller class is not a better class*: compare it with all particles (guide-spa.md).
- *Cleaning in 3D can pay, and depends on the seed.* INX-6 (EMPIAR-10291, 100,631 particles): Class3D K 4 at 6 Å
  at the consensus poses, classes within 0.10 Å of the best kept (62-86 % over three seeds); density-modified maps 6KFH
  FSC 0.5 3.46-3.47 Å vs 3.49 Å for all particles and 3.51-3.57 Å for random subsets of the same size
  (records/benchmarks/class3d-cleaning-044.md). Always compare with a random subset
  of the same size.
- *Do not re-extract finely below ~5 Å maps, and do not repeat refinements on poor classes*; fix picking (four refinements of
  poor classes all stopped at 6.6 Å).
- *Sharpening stays global.* Sharpening from locally filtered halves gives a locally filtered map, not a sharpened one; region-by-region filtering belongs only in the local-resolution-filtered map. Noise inside
  the mask came from poses and a loose mask, not from the reconstruction.
- *Density modification helps building, not the half-map FSC claim.* beta-gal vs 6CVM: FSC 0.5 3.03 -> 2.83 Å; its
  modified halves' own FSC (2.53 Å) is optimistic; one cycle.
- *Dropping particles by fit does not pay.* `drop_frac` 0.1 bought nothing on INX-6 or beta-gal (guide-spa.md).
- *pad 2 when it fits.* pad 1 cost HCN1 0.004-0.013 on the model (guide-spa.md).
- *A deposited map may be masked.* EMDB maps can be zero outside a mask; compare masked vs masked.
- *Hand.* The ab initio hand is arbitrary. A beta-gal Refine3D map and an unpublished map came out mirrored; only a
  model fit showed it.

CryoSPARC (Structura Biotechnology) was run under its academic licence for the comparisons reported here.

## Quick reference: where to look

| job | summary keys to read first |
| --- | --- |
| MotionCtf | `micrographs`, `ctf_fit_res_a`, `defocus_a`, `drift_a`, `ice_a`, `ctf_failed_micrographs`, `warnings` |
| Curate | `accepted`, `rejected`, `rejected_by` |
| Pick | `picks`, `picks_per_micrograph`, `candidates` |
| Extract | `particles`, `apix`, `box`, `box_a`, `recenter_shift_median_a` |
| Class2D | `table` (particles, conf, res_a), `inverted`, `mask_a` |
| InitialModel | `class_table` (share, resolution_a, cfar), `best_resolution_a`, `warnings` |
| Refine3D | `resolution_a`, `resolution_interp_a`, `resolution_unmasked_a`, `orientation_change_over_10deg`, `scf`, `directional_fsc`, `validation`, `warnings` |
| CtfRefine | `delta_abs_median_a`, `optics_fit_gain_pct`, `optics_corrected` |
| Polish | `track_rms_a_median`, `snr_gain_by_res_a` |
| Sieve | `particles`, `kept_share`, `all_resolution_a`, `kept_resolution_interp_a`, `rounds` |
| DensityModify | `resolution_a`, `resolution_input_a`, `fsc_gap_modified_vs_cv` |
| FitModel / RefineModel | `cc`, `cc_other_hand`, `q_mean`, `cc_mask`, `cc_box`, `cc_peaks` |

## Per-job guidance: when to run each job and when not to

For every job type, in the dashboard's groups and order: *Use when* (the situation it is for), *Skip when* (when not
to run it, or which job does it better), *Before* (inputs and prerequisites), *After* (what to read in its result
and the usual next step) and *Pitfalls*. The same text is on the dashboard's job form (*When to use / when not to*),
in `help(prj.<method>)` and in MCP `job_help`. It is generated from celeris/jobguide.py; edit it there and run
`python -m celeris.jobguide --write`.

<!-- GENERATED: per-job guidance from celeris/jobguide.py (python -m celeris.jobguide --write) -->

### Movies & micrographs

- **Download from EMPIAR** (`DownloadEMPIAR`)
  - *Use when:* The data are a public EMPIAR entry: a test on a few movies, or a reprocessing of a deposited set.
  - *Skip when:* The movies are already on this machine (Import them in place), or the disk at the destination cannot
    hold the selection.
  - *Before:* An entry number and free disk space; nothing else. Look the entry up first and choose folders.
  - *After:* Read `download` in the summary (files, bytes, failures) and the entry's metadata (pixel size, dose, kV,
    Cs); then **Import movies** on the downloaded folder.
  - *Pitfalls:* `first_n` 3 fetches a test subset with the gain reference before the whole entry (guide-shared "Download
    from EMPIAR"). The deposited symmetry and particle size are not settings of the next jobs: the user states them.
- **Import movies** (`Import`)
  - *Use when:* The first job of a project on raw movies (or single-image micrographs) on this machine.
  - *Skip when:* Only motion-corrected micrographs exist (**Import micrographs**), or the particles were made elsewhere
    (**Import particles (RELION / cryoSPARC)**).
  - *Before:* A folder or pattern of .tif / .tiff / .mrc / .mrcs / .eer files. Ask the user for the pixel size, total
    dose, gain reference and whether the movies are super-resolution: the movies do not say.
  - *After:* The number of movies and the beam-tilt groups (`beam_tilt_groups`; the Import page's card); then **Motion
    correction & CTF**.
  - *Pitfalls:* Files are not copied: the project depends on them staying where they are.
- **Motion correction & CTF** (`MotionCtf`)
  - *Use when:* Movies were imported: align their frames, dose-weight and fit the CTF of every micrograph.
  - *Skip when:* The movies were already motion-corrected elsewhere (**Import micrographs**), or only the CTF needs
    another fit (**Refit CTF (keep motion correction)**: no movie is read again).
  - *Before:* An Import movies job, and the user's pixel size (`apix`, the super-resolution pixel for super-resolution
    movies with preset **Super-resolution movies (bin 2)**), total dose (`dose_total`) and gain (`gain`).
  - *After:* Read `micrographs`, `ctf_fit_res_a`, `defocus_a`, `drift_a`, `ice_a`, `ctf_failed_micrographs` and every
    warning (gain defects, fits at a search bound); then **Curate micrographs** or **Pick particles (automatic)**.
  - *Pitfalls:* A failed CTF fit (no Thon rings agree, or defocus at a bound of `defocus_min_a` / `defocus_max_a`) needs
    another band or range, not more processing. Negative stain: preset **Negative stain (single images or few frames)**.
- **Refit CTF (keep motion correction)** (`RefitCtf`)
  - *Use when:* The CTF fits of a Motion correction & CTF job look wrong (fits at a search bound, a band too wide for
    the data, a wrong Cs) and the motion correction is fine; or the sample tilt of lamellae (and a bound on their
    thickness) should be measured afterwards (`sample_tilt`).
  - *Skip when:* The motion correction itself is wrong (gain, frames, dose): run **Motion correction & CTF** again. A
    source with phase shifts read from cryoSPARC or RELION can be refitted only with `phase_plate` fit.
  - *Before:* A finished (or running) Motion correction & CTF job; a purged one must be rebuilt first.
  - *After:* Compare its CTF numbers with the source's (`ctf_fit_res_a`, `defocus_a`); later jobs take it as they take
    the source.
  - *Pitfalls:* With the source's settings it reproduced the source's defocus within 18 Å (median) on 20 EMPIAR-10288
    micrographs: a large change means the settings, not noise. Compare ice values within one job only.
- **Import micrographs** (`ImportMicrographs`)
  - *Use when:* The movies are gone or were processed elsewhere and only motion-corrected micrographs remain.
  - *Skip when:* The movies are available: **Import movies** + **Motion correction & CTF** keep polishing possible.
  - *Before:* A folder or pattern of micrographs; for a CTF from elsewhere, a cryoSPARC exposures .cs / .csg or a RELION
    micrographs_ctf.star as `ctf_file`.
  - *After:* The matched and left-out files on its page, the CTF numbers of the Motion correction & CTF job it makes;
    then picking.
  - *Pitfalls:* **Particle polishing** and RefineChain's polishing refuse these micrographs. `ctf` none only for
    negative stain.
- **Curate micrographs** (`Curate`)
  - *Use when:* Micrographs with a bad CTF fit, wrong defocus, thick ice or contamination should not be picked.
  - *Skip when:* Every micrograph is usable (look at the CTF-fit histogram first), or the decisions should come from the
    user's eye alone (use the review mode and let the user decide).
  - *Before:* A Motion correction & CTF job.
  - *After:* `accepted`, `rejected`, `rejected_by`; give the job to the picker as its `curate` input.
  - *Pitfalls:* The motion limits are off by default: motion that costs resolution already shows in the CTF fit. A
    review (preset **CTF better than 6 Å, review**) waits for the user: never confirm it for the user. If most
    micrographs fail a limit, look at the histogram before loosening it.
- **Starred micrographs** (`Starred`)
  - *Use when:* The user starred micrographs (for a figure, for training a picker by hand) and wants them as a set.
  - *Skip when:* Nobody starred micrographs, or a limit on CTF / ice should choose them (**Curate micrographs**).
  - *Before:* Stars on the micrograph pages (☆ or S).
  - *After:* Its gallery; as `micrographs` of a picking job it restricts picking to the starred micrographs.
  - *Pitfalls:* A snapshot: stars added later need *Update* on its page.
- **Micrograph subset** (`MicrographSubset`)
  - *Use when:* Micrographs should be chosen by combining sets (curated and starred, all but the starred), by a
    statistic the user names, by the picks of a job on them, or at random (a quick test of settings on a few
    micrographs).
  - *Skip when:* One Curate job's limits and review already choose them (give that job to the picker), or the
    micrographs should follow a live gate that judges new micrographs as they come (a subset is a snapshot).
  - *Before:* One or more micrograph sets of one Motion correction & CTF job (`sets`; the Motion correction & CTF job
    itself stands for all of its micrographs); a picking, Extract or Select job as `picks` for the picks limits.
  - *After:* `set_micrographs` and `steps` (the count after each step); give the job to a picker as its `micrographs`,
    and an Extract of those picks extracts only these micrographs.
  - *Pitfalls:* The steps run in a fixed order: sets, statistics limits, picks, random draw. A micrograph without a
    statistic's value or without a row in the picks job fails that limit. Micrographs made after the run are not in the
    set.
- **Denoise micrographs / tomograms** (`Denoise`)
  - *Use when:* Micrographs or tomograms are hard to see by eye: for looking, picking by eye and segmentation; positions
    only for pickers (`tomogram` denoised in **Pick in tomograms**, `pick_on` denoised in **Pick particles
    (automatic)**; the learned picker's `pick_on` denoised is API / MCP only), the particles then cut from the raw
    images.
  - *Skip when:* As an input to particles or reconstructions: no particle, reconstruction or refinement reads denoised
    images, and none should.
  - *Before:* A Motion correction & CTF job (or a Curate / Starred job of it), or a Reconstruct tomograms job with half
    tomograms.
  - *After:* The held-out figure and the error against the truth in the summary (as a share of a raw half's noise); the
    pages then get a Raw / Denoised switch.
  - *Pitfalls:* It trains from scratch on 50 micrographs for up to 300 s; beside a running Motion correction the queue
    starts it once they exist - set train_items lower or start general (60 s fine-tuning, fainter particles on some data
    sets) for a quicker first look. The micrograph panel's Denoised switch makes both: a quick pass labelled quick
    (denoises the micrographs as they come until 50 exist) and the full job, which the queue starts at 50 micrographs
    (or the end of the input).

### Particles

- **Pick particles (automatic)** (`Pick`)
  - *Use when:* The first picking of a data set: a blob of the particle's short dimension, or templates from good 2D
    classes or a map's projections.
  - *Skip when:* Good particles exist already: **Learned picking** trained on them usually picks better. Do not pick
    again only to change the threshold: Apply to all on the Pick page re-thresholds the same job.
  - *Before:* A Motion correction & CTF job (a Curate or Starred job as `curate` / `micrographs`), and the particle's
    short dimension as `diameter_a` (empty: the job waits for the user to measure one).
  - *After:* `picks`, `picks_per_micrograph`, `candidates`, the warning on micrographs whose picks are not above noise;
    look at a few micrographs with picks drawn; then **Extract particles**.
  - *Pitfalls:* Poor 2D classes almost always mean poor picks: fix picking before 3D. Picks on carbon or ice edges:
    `region_filter` / `region_min`, or **Review picks**. The automatic threshold is strict on crowded micrographs:
    `learned_confirm` (preset **Crowded micrographs (learned confirmation)**) also keeps the candidates below it that
    the general learned picker picks too; it is an opt-in, worse on sparse, low-contrast micrographs. `pick_on` denoised
    (after a finished **Denoise micrographs / tomograms** job) is an opt-in: fewer false picks where it gains, but lower
    recall on two of five test sets; it is not the default.
- **Pick by hand, then train** (`ManualPick`)
  - *Use when:* A blob pick fails (odd shapes, crowded or dirty ice), template picking should start without a 2D
    classification, or the user wants to pick every particle by hand. One job is both pickers: `picks_from` manual
    returns exactly the hand picks, `picks_from` both adds the picks of the picker trained on them.
  - *Skip when:* A blob pick gives recognisable 2D classes: train **Learned picking** on them instead of clicking.
  - *Before:* A Motion correction & CTF job; the user clicks particles on its page (30-50 of different views to train).
  - *After:* Either the hand picks alone, or the suggested picks the user checks and then the picks on every micrograph;
    then **Extract particles**.
  - *Pitfalls:* The picks are the user's: an agent does not click them for the user. With `repick_mine` on (the default)
    the trained picker also adds particles on the micrographs the user picked; the user's picks there are never moved or
    dropped, removed suggestions stay out, and what is added must score like the user's own picks on that micrograph (at
    most twice their number otherwise).
- **Learned picking** (`DeepPick`)
  - *Use when:* Good particles exist on some micrographs (a Select of good 2D classes, a refinement, hand picks): a
    network trained on them in a few minutes picks the rest.
  - *Skip when:* No trusted particles yet and the particle is small (< 120 Å): the general model is weaker there; start
    with **Pick particles (automatic)**.
  - *Before:* Micrographs and, best, `positives` (a job holding good particles on some of them); a Select's rejected
    classes become negatives.
  - *After:* The threshold and picks on its page; then **Extract particles** and 2D classification to compare with the
    first round.
  - *Pitfalls:* The selection it trains on is the user's choice of classes. A network trained once picks other
    micrographs untrained (`network`). Keep `pick_on` raw: the general model (no `positives`) picked far worse on
    denoised micrographs on four of five test sets, and the job warns when it runs it on them; pick raw, or give
    `positives` so that a network is trained on the images it picks.
- **Review picks** (`ReviewPicks`)
  - *Use when:* The picker kept carbon edges, ice or aggregates, and the user wants to go through the micrographs.
  - *Skip when:* The problem is the whole threshold (move it on the Pick page) or whole micrographs by a CTF / ice limit
    (**Curate micrographs**).
  - *Before:* A picking job (blob / template, learned or manual).
  - *After:* Its picks table; then **Extract particles** from this job.
  - *Pitfalls:* It waits for the user to confirm: an agent does not confirm a review for the user.
- **Merge picks** (`MergePicks`)
  - *Use when:* Two pickers each find particles the other misses (a blob pick and a learned network, two template sets),
    and the particles of both are wanted as one set before extraction.
  - *Skip when:* One picker finds the particles (one job is simpler to judge); filament picks or template-matching picks
    (not accepted).
  - *Before:* Two or more picking jobs on the micrographs of one **Motion correction & CTF** job, each with its
    threshold set.
  - *After:* Its picks table (columns `source`, `n_sources`); then **Extract particles** from this job.
  - *Pitfalls:* Scores of different pickers are on different scales: the default `rule` rank compares each pick's
    percentile within its own job on that micrograph. `min_sources` 2 keeps only particles every picker found (fewer
    false picks, fewer particles). A micrograph not yet picked by every input is left out.
- **Pick filaments by hand** (`FilamentPick`) (experimental)
  - *Use when:* Filaments to pick by hand: a few to train **Learned filament picking**, or a data set with few
    filaments.
  - *Skip when:* Automatic tracing already follows the filaments (a Pick job with `filament_width_a`).
  - *Before:* Motion-corrected micrographs; optionally `traces` to keep, delete or redraw.
  - *After:* The filaments on its page after the user confirms; then **Extract particles**.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it. The clicks are the
    user's.
- **Learned filament picking** (`FilamentNet`) (experimental)
  - *Use when:* Automatic filament tracing misses filaments or follows edges, and some trusted filaments exist.
  - *Skip when:* Tracing (a Pick job with `filament_width_a`) already finds the filaments; there are no trusted
    filaments to train on.
  - *Before:* Micrographs and `positives` (a FilamentPick job, a reviewed Pick job, or segments kept by a Select).
  - *After:* The probability map and traces on its page (threshold `threshold`, default 0.3); then **Extract
    particles**.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it.
- **High-resolution template matching** (`TemplateMatch`)
  - *Use when:* A 3D map of the particle exists and picks with poses (and a statistical score) are wanted, e.g. in situ
    on lamellae, or poses that start a refinement directly.
  - *Skip when:* No reliable map of this particle exists (a wrong template finds what it is given), or a blob / learned
    pick with 2D cleaning already works.
  - *Before:* CTF-fitted micrographs and a 3D map (`template`: a refinement or an imported map) at the micrographs'
    hand.
  - *After:* Picks with z-scores, depth and poses on its page; **Reconstruct from poses** checks the poses; **Extract
    particles** next.
  - *Pitfalls:* Template bias: leave a region out of the template (`omit_sphere`) and see whether its density comes
    back. The template's hand must match the micrographs'. Small or featureless particles missed by the default:
    `near_misses` finds more (apoferritin 0.73 -> 0.80 of the exhaustive search's detections), but where the stage
    scores are lowered for a symmetric particle searched at fine resolution it can multiply the search time 25-fold for
    almost nothing.
- **Import particle locations** (`ImportPicks`)
  - *Use when:* Particles were picked or selected in another program and should be re-extracted from this project's
    micrographs.
  - *Skip when:* The other program's particle images and CTF should be used as they are (**Import particles (RELION /
    cryoSPARC)**).
  - *Before:* The project's micrographs of the same session and the coordinate files.
  - *After:* The matched names, scale and orientation check in the summary; then **Extract particles**.
  - *Pitfalls:* Run it with `preview` first when the micrographs may differ in orientation or pixel size; a mirrored
    mapping stops the job and names the setting to change.
- **Extract particles** (`Extract`)
  - *Use when:* After picking (binned, for 2D cleanup), and again later re-centred on a 2D / 3D alignment or at a finer
    pixel for high resolution.
  - *Skip when:* Do not re-extract at a fine pixel for a map that stays at 6-7 Å: fine stacks only pay when the binned
    map is limited by its box (FSC still high at Nyquist, or a map near 5 Å).
  - *Before:* A picking job; for re-extraction `recenter` (an alignment of these picks) and `select`.
  - *After:* `particles`, `apix`, `box`, `box_a`, `recenter_shift_median_a`; the box warning; then 2D classification
    (binned) or refinement (fine).
  - *Pitfalls:* A box under 1.5 x the particle warns: at ~3 Å a larger box helped beta-gal (EMPIAR-10204: 3.03 Å in a
    212 Å box, 2.95 Å in a 283 Å box) but on the crowded micrographs of INX-6 (EMPIAR-10291) it was neutral to worse.
- **Import particles (RELION / cryoSPARC)** (`ImportParticles`)
  - *Use when:* Particles made in RELION or cryoSPARC (or a plain stack) should continue here.
  - *Skip when:* The movies are here and the particles can be re-extracted from them: **Import particle locations** then
    **Extract particles** keeps polishing and re-extraction possible.
  - *Before:* A RELION particles .star, a cryoSPARC .cs / .csg, or an .mrcs stack (without CTF values: imported as no
    CTF).
  - *After:* Particles, box, pixel size and whether poses came with them; with poses, it is a `poses` input of 3D jobs
    (a refinement from it needs a reference map).
  - *Pitfalls:* RELION's fitted optics are applied as RELION does (`relion_optics` apply, the default), and a cryoSPARC
    .cs's (beam tilt, trefoil, tetrafoil, anisotropic magnification per exposure group) in the same way. `invert` auto
    decides the contrast from the CTF-restored average (white protein steps down at the particle's outer edge; 44 of 44
    decisions right on 11 public sets, stored and negated); when the edge is not clear the import stops and asks for
    `invert` yes / no (simulated: an empty thin-walled capsid whose lowest frequencies are missing).
- **Simulate particles** (`SimulateParticles`)
  - *Use when:* A data set whose answer is known is wanted: to check that a refinement, classification or another
    program recovers the true orientations, or to see how a setting behaves at a given SNR.
  - *Skip when:* Real particles are at hand and the question is about them: a simulated set has no conformational
    spread, beam-induced motion or real ice.
  - *Before:* A map (a refinement, an imported map, or a **Map from model** job for an atomic model); its symmetry is
    not used.
  - *After:* The ImportParticles job it makes (`import_job`; its Extract job is `particles_job`) holds the particles
    with their true poses; truth.csv lists every particle's pose, shift, defocus and scale.
  - *Pitfalls:* The set's SNR is measured inside the particle circle (`particle_a`; from the map's extent at 0), so the
    same `snr` is a weaker signal per pixel in a larger box. With `bfactor` 0 the signal does not fall off with
    resolution.
- **Join, split or filter particles** (`ParticleSets`)
  - *Use when:* Particle sets should be joined, filtered by their values, sub-sampled (a test on a random 20k) or split
    (halves of a collection, by micrograph, by time).
  - *Skip when:* A filter by a junk value is expected to improve the map: removing particles near junk did not
    (guide-spa "Extract binned for 2D"); test it, do not assume it.
  - *Before:* One or more particle jobs with the same box and pixel size.
  - *After:* Counts per rule and per subset on its page; the subsets are particle inputs (job:k).
  - *Pitfalls:* `remove_duplicates` (on by default) removes particles picked twice, also across the joined inputs
    (`duplicates_removed`); with it off, overlapping picks are warned about (`near_duplicates`): duplicates in different
    half sets inflate the FSC.

### 2D

- **2D classification** (`Class2D`)
  - *Use when:* After extraction, to see the views and separate good particles from junk; repeated on the kept particles
    until no junk class is left.
  - *Skip when:* Only sharper averages of an existing classification are needed (**Class averages from 2D alignments**).
    Another round with other settings does not rescue poor picks: pick again.
  - *Before:* An extraction (binned, preset **64 px for 2D cleanup**), a selection, or subtomogram particles.
  - *After:* The class table (particles, res_a per class, each class's predicted quality 0-1 with its reason),
    `inverted`, `mask_a` and the gallery, which can be sorted by that quality or by the measured class facts (signal,
    neighbouring picks, straight edge); then a **Select classes** with the user's choice.
  - *Pitfalls:* The choice of classes is the user's: show the gallery and a proposed list labelled as yours. The
    predicted quality ranks classes, it does not choose them: a real view the user does not want scores high. On
    negative stain the automatic Select does not work. Particles picked along a membrane already share their angle and
    their centre: `align` rotation (no shifts) or shift_membrane (angle fixed to the membrane normal) keeps the classes
    on that geometry; the choice is the user's.
- **Select classes** (`Select`)
  - *Use when:* Keep the particles of the classes the user chose in a 2D or 3D classification.
  - *Skip when:* No one has chosen the classes: mode auto only proposes (it is not trusted to pick good classes), and it
    does not work on negative stain. `auto_rule` evidence lists the terms behind each class's proposal.
  - *Before:* A 2D or 3D classification (it may still be queued; the Select waits).
  - *After:* Kept and rejected counts, `particle_size_a` (a warning when the particles are larger than the 2D mask); the
    rejected set is written too, for a rescue classification.
  - *Pitfalls:* If the user delegates the choice, every report says the selection was the agent's.
- **Score particles against a map** (`MapScore`)
  - *Use when:* A first map exists and junk remains inside good-looking 2D classes, or two particle sets should be
    compared by how many particles the map supports.
  - *Skip when:* To separate conformations (use **3D classification**), or expecting a better map from the removal: on
    2D-cleaned particles the removed ones are mostly weak particles.
  - *Before:* Particles (an extraction, a selection or a 2D classification) and a 3D map of the same particle.
  - *After:* The histogram of particles against controls and the threshold (default: 5 % of controls pass); keep makes a
    Select.
  - *Pitfalls:* On INX-6 (EMPIAR-10291) the removed 15k refined to 4.25 Å against 3.97 Å for a random 15k, but a kept
    subset did not beat all particles: look at the removed ones before deciding. The threshold is the user's.
- **Class averages from 2D alignments** (`ClassAverages`)
  - *Use when:* Sharper class averages from other images of the same picks (unbinned, CTF-refined, polished) for a
    figure or for template picking; or 2D classes from 3D poses.
  - *Skip when:* A new classification is wanted (other classes, other particles): run **2D classification**.
  - *Before:* A 2D classification (or a Select of it) or particles with 3D poses; optionally other images of the same
    picks.
  - *After:* The class gallery; it is a `templates` input of Pick.
  - *Pitfalls:* From 3D poses the classes are view bins; `sym` is the user's.

### 3D

- **Ab initio 3D** (`InitialModel`)
  - *Use when:* The first 3D map from scratch: after a 2D selection, or straight from extracted particles.
  - *Skip when:* A reliable map of this particle exists (start the refinement from it, low-passed), or the 2D classes
    still show junk (clean or pick again first).
  - *Before:* A Select (or a Class2D with its classes) or any particles. The symmetry (`sym`) is the user's statement;
    without one, C1. Jobs use only a symmetry the user states; SymmetryHint and the helical searches only suggest one.
  - *After:* `resolution_a` (with several models: `class_table` - share, resolution, `cfar` per model - and
    `best_resolution_a`), the map views and warnings; then **3D refinement** with this job as poses.
  - *Pitfalls:* The hand is arbitrary (checked later by **Fit model into map**). A resolution at Nyquist of the binned
    pixel says only that the box limits it. `start` classes is safer at very low signal-to-noise.
- **Amyloid initial model from 2D classes** (`AmyloidInitialModel`) (experimental)
  - *Use when:* Amyloid filaments (rise ~4.75 Å, twist ~-1°): neither C1 ab initio nor a lattice start can work.
  - *Skip when:* Other filaments with a clear helical lattice (the C1 route, then **Helical symmetry**), or a mixture of
    polymorphs in one selection.
  - *Before:* A 2D classification of long-box segments (the workflows Amyloid movies to 2D classes and Amyloid 2D
    classes to a helical map run the chain); `hand` and `protofilaments` (stated); `rise_a`, `crossover_a` (or the
    search range) and the `particles` of the refinement with `then_refine`.
  - *After:* Each class beside the model's crossover image and the score; then helical **3D refinement** from it (queued
    by `then_refine`).
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it. Polymorphs side by
    side blur the cross-section. A box shorter than about 1.5 crossovers or a filament width stated too large (too few
    segments) leave the score flat: the job then says that the classes do not show the filament turning, with both
    scores, and still queues the refinement.
- **3D refinement** (`Refine3D`)
  - *Use when:* Particles with a start (ab initio, an earlier refinement, a reference map) should be refined to the
    gold-standard map.
  - *Skip when:* Poses are known and should not change (**Reconstruct from poses**), or only one region matters (**Local
    refinement**). Do not repeat refinements on poor classes: fix the particles first.
  - *Before:* Particles and `poses` (and / or a `reference`); each half starts from its own half map when the poses made
    them. The symmetry (`sym`) is the user's statement; without one, C1. Jobs use only a symmetry the user states;
    SymmetryHint and the helical searches only suggest one.
  - *After:* `resolution_a`, `resolution_interp_a`, `fsc_set`, `orientation_change_over_10deg`, `scf`, `directional_fsc`
    (cFAR), `validation` and every warning; then **CTF refinement (per-particle defocus)**.
  - *Pitfalls:* A difference of a few hundredths of an Å is unconfirmed until the map-model FSC or a second seed agrees
    (the corrected FSC averages 4 phase-randomisation draws; with one, the crossing moved 0.05-0.09 Å with the seed).
    Fix `pad` when comparing runs (pad 0 falls to 1 on a busy GPU). Low cFAR is preferred orientation: more particles of
    the same views do not fix it. `ref_denmod` modifies each half from its own data; the other half enters only through
    per-shell FSC curves. A small protein in a micelle or nanodisc can lose map quality to the micelle weighting that
    `membrane` auto turns on: refine once, make a mask of that map with **Create mask** (15 Å low-pass, threshold about
    0.34 times the low-passed map's maximum, 3 Å extension, 8 Å soft edge), refine again from the same start with
    `membrane` off and that `mask`, and compare the two maps against an independent reference; on other membrane
    proteins the weighting helps.
- **Multi-model refinement** (`HeteroRefine`)
  - *Use when:* Particles hold different structures - different folds or complexes, or contaminants - and K different
    starting maps exist (an **InitialModel** with K classes, or maps of the user's own); junk with one map: preset
    **Clean with decoys (junk removal)**.
  - *Skip when:* The structures share one fold and differ in a domain or a state (**3D classification** sorts those at
    the consensus poses), or the particles are one state (more classes split noise).
  - *Before:* Particles (an extraction, a selection of 2D classes or a 3D job's particles) and K different maps, one per
    class (decoys added by the preset); one map given K times is refused - make an **InitialModel** with K classes
    first. Input poses are not used (helical classes excepted): every particle searches all orientations and shifts
    against every map (`global_search`), then each class's poses are refined. The symmetry (`sym`) is the user's
    statement; without one, C1. Jobs use only a symmetry the user states; SymmetryHint and the helical searches only
    suggest one.
  - *After:* The class table (particles, share, resolution, the *Half sets* column per class); then a Select of the
    user's classes and **3D refinement**.
  - *Pitfalls:* An InitialModel can return two maps of one structure: the classes may then split that structure and lose
    the other - both jobs warn when two starting maps look alike; then run InitialModel with one more class and give the
    K most different maps. Each class has its own half-set label; the job's label is its weakest class's. Which class is
    good is the user's choice. A region within one fold is classified by **3D classification** with a focus mask, not
    here.
- **3D classification** (`Class3D`)
  - *Use when:* A consensus map is blurred by states: sort particles at fixed poses (preset **See the diversity (K 5, 8
    Å)**), or focus on one region with a mask.
  - *Skip when:* The halves do not reproduce the classes (`reproducibility` like the null): the split may be noise; a
    weak real state reads weak (above the job's random splits) rather than reproduced. A smaller class is not a better
    class by itself. Particles of different folds or complexes: their consensus poses misplace the smaller structures -
    **Multi-model refinement** from K maps sorts those.
  - *Before:* Particles with consensus poses from a refinement; a Create mask job for focused work.
  - *After:* `reproducibility` (from `check_halves`), the class table and maps; then a Select and a refinement of the
    chosen class from another reference or without poses before reporting its resolution.
  - *Pitfalls:* Equal sizes and confident posteriors do not show a real split: the halves' `reproducibility` is the
    evidence, and a low value is not proof of noise. With `relax_sym` the half-set check is not run (classes can sit in
    different symmetry frames): the job says reproducibility is not assessed. A difference confined to one region may
    not separate over the whole particle: classify that region with a focus mask. Class FSCs are selection-biased
    (`validation` unknown).
- **Local refinement** (`LocalRefine`)
  - *Use when:* After a consensus refinement, one region (a flexible domain) should be refined on its own with a focus
    mask.
  - *Skip when:* The whole particle is rigid and well resolved: a global refinement does it. It needs a mask of the
    region.
  - *Before:* Particles with poses from a refinement and a focus `mask` (Create mask), `fulcrum` at the region's centre.
  - *After:* The region's resolution in its mask and the map; combine regions with **Map tools** (composite).
  - *Pitfalls:* Preset **High resolution** adds pose marginalisation, a contrast scale per particle and density-modified
    references in the focus mask. Compare regions in the same mask.
- **Reconstruct from poses** (`Reconstruct`)
  - *Use when:* Poses exist and must not change: checking template-matching or imported poses, a class at the consensus
    poses, another symmetry / box / resolution limit.
  - *Skip when:* The poses should improve (**3D refinement**).
  - *Before:* Particles with 3D poses (a refinement, a class, ab initio, TemplateMatch extractions, imported poses), or
    a selection of 2D classes of such particles: the poses upstream are matched to the selected particles.
  - *After:* `resolution_a`, the FSC set and `validation`; `compare` gives an FSC against another map on this grid.
  - *Pitfalls:* Changing `sym` here imposes the user's group on existing poses; it does not test whether that group is
    right.
- **Sub-particles (localized reconstruction)** (`SubParticles`)
  - *Use when:* A part of a symmetric particle (a vertex, a capsomer, a bound protein) breaks the symmetry or differs in
    height: cut each copy out as a particle of its own.
  - *Skip when:* The particle is not symmetric or the part follows the symmetry: a focused **Local refinement** or
    **Particle subtraction** suffices.
  - *Before:* A symmetric refinement of the whole particle and the part's centre (`vectors`, picked on the map).
  - *After:* Sub-particle counts and the small-box reconstruction; then **3D classification** in C1 or refinement of the
    sub-particles.
  - *Pitfalls:* The point group (`group`) is the refinement's, stated by the user.
- **Particles vs resolution** (`ParticleCurve`)
  - *Use when:* Before deciding to collect more data: B-factor of the data and whether more particles still help.
  - *Skip when:* The refinement has not converged, or the map is at Nyquist of its pixel (the curve then measures the
    box).
  - *Before:* A refinement (or any job with 3D poses), best with its half sets.
  - *After:* The 1/d² against ln N line, its straightness and the predicted N for a target; a flattening curve points to
    flexibility, junk or states, not to too few particles.
  - *Pitfalls:* Fixed poses are optimistic at small counts: an extrapolation is an estimate.
- **Best micrographs** (`BestMicrographs`)
  - *Use when:* A large data set after the first good refinement: which micrographs gave the good particles, which
    collection conditions go with them, which micrographs give nothing.
  - *Skip when:* A small data set, or particles that did not come from movies processed here.
  - *Before:* A refinement (or one class, or a Select of one) whose particles came from this project's micrographs.
  - *After:* The concentration curve and key numbers (micrographs holding 50 / 80 / 90 % of good particles); *Make
    micrograph set* for the best n.
  - *Pitfalls:* The purge is a dry run; deleting micrographs is the user's decision.
- **Balance viewing directions (experimental)** (`RebalanceViews`)
  - *Use when:* Experimental: a strongly preferred view whose other views are present but sparse, as a test against the
    full set.
  - *Skip when:* Expecting a better map: on a simulated preferred-view set the full set's map stayed closer to the truth
    than the rebalanced one. A missing view cannot be filled by thinning.
  - *Before:* Particles with 3D poses; `sym` as the user stated it.
  - *After:* A Select of the kept particles; compare with **Reconstruct from poses** of the full set and of a random
    subset of the same size.
  - *Pitfalls:* A higher cFAR after rebalancing is no evidence of a better map (simulated set of 6,000 particles at
    fixed poses, guide-spa: correlation to the truth 0.958 for all against 0.938 rebalanced).
- **Particle sieve** (`Sieve`)
  - *Use when:* A refinement has converged: fewer particles may give the same or a better map.
  - *Skip when:* The refinement has not converged, or no independent check (an atomic model) is available to judge the
    result and the decision rests on the half-map FSC alone.
  - *Before:* A finished refinement with half sets (or CTF-refined / polished particles of one).
  - *After:* The rounds' FSC in one fixed mask, `kept_share`, cFAR per round; then **3D refinement** of the kept
    particles, judged against a model.
  - *Pitfalls:* If cFAR falls, run again with `keep_views`. Each half set is sieved with its own images only, but the
    kept round is chosen by the same half-map FSC that reports it: judge the final map by map-model FSC.

### Particle corrections

- **CTF refinement (per-particle defocus)** (`CtfRefine`)
  - *Use when:* After a refinement at any resolution: per-particle defocus, the optics (beam tilt, magnification) and a
    B-factor and scale per micrograph. The optics and the per-micrograph terms are applied only when a held-out test
    supports them; each particle's defocus is pulled toward its micrograph's fitted plane as far as it is poorly
    measured, and the plane is applied as fitted. The high-resolution route: the **Fit every measured term** preset,
    then **3D refinement** with **High resolution**.
  - *Skip when:* Negative stain, micrographs without a CTF (`ctf` none: it refuses), or a second round moved defocus by
    a few Å only (converged).
  - *Before:* A finished refinement with half sets (or one class).
  - *After:* `delta_abs_median_a`, `optics_fit_gain_pct`, `optics_corrected`, the *Defocus landscapes* split-band r (the
    verdict calls r < 0.05 noise; simulated sets without per-particle defocus read |r| below 0.1, so below ~0.1 only the
    micrograph planes count); then **3D refinement** on its particles.
  - *Pitfalls:* It does not always help: a data set whose patch CTF is already good may gain little from the first
    round. Keep it only when the next refinement improves in the same mask.
- **Particle polishing** (`Polish`)
  - *Use when:* Late, after refinement and CTF refinement, with the movies on disk (EMPIAR-10204 at 3.0 Å: +0.027
    map-model FSC on shells the track fit did not use).
  - *Skip when:* A refinement coarser than about 4.5 Å: polishing gave no map-model FSC gain on 6.8 - 8.9 Å maps, and
    the gains at 4 - 4.5 Å are not established (scored in the band the tracks were fitted on:
    records/benchmarks/polish-coarse-maps.md). Polish does not refuse such maps by default (`min_resolution_a` 0);
    compare the next refinement in the same mask. Also micrographs imported without movies.
  - *Before:* A finished refinement of whole particles whose movies were processed here (best at 4.5 Å or finer; a
    coarser one gets a warning).
  - *After:* `track_rms_a_median`, `snr_gain_by_res_a`; then **3D refinement** on the polished particles.
  - *Pitfalls:* Compare by the interpolated FSC or a mean FSC band, not the shell-quantised number.
- **Refinement rounds (CTF, polishing, refinement)** (`RefineChain`)
  - *Use when:* Last, in place of queueing CTF refinement, polishing and refinement by hand, with movies behind the
    particles.
  - *Skip when:* No movies (polishing is refused), or no atomic model to judge rounds by and more than one round
    planned.
  - *Before:* A finished high-resolution refinement.
  - *After:* The rounds and their mean FSC in the starting mask; each stage is an ordinary job.
  - *Pitfalls:* The half-map FSC can rise from round to round while the map moves away from an atomic model: judge the
    rounds by the map-model FSC.
- **Gains by step (CTF, polishing, realignment)** (`AttributeGains`)
  - *Use when:* After CTF refinement, polishing and refinement: which step improved the map, and whether one only added
    noise.
  - *Skip when:* No correction chain exists behind the refinement.
  - *Before:* The last refinement of the chain, with half sets; optionally a model.
  - *After:* One row per step with its gain and noise, and one sentence; drop a step whose gain is within its noise.
  - *Pitfalls:* Gains are at fixed poses in one mask; they add to the refinements' own gain only within the noise.

### Variability

- **Modes3D (modes of variation)** (`Modes3D`)
  - *Use when:* After a consensus refinement, to see continuous flexibility at fixed poses.
  - *Skip when:* The poses are poor or the particles still hold junk (the modes then describe that), discrete states are
    expected and **3D classification** answers the question.
  - *Before:* Particles and a consensus refinement (optionally a mask).
  - *After:* Each mode's half-set |cc| (below 0.5: noise) and the volume explorer; then **Variability maps & clusters**.
  - *Pitfalls:* Only reproducible modes mean anything; a mode can follow defocus or views (the artefact check on the
    page).
- **Variability maps & clusters** (`ModeMaps`)
  - *Use when:* Maps along a reproducible mode (series, bins) or clusters as 3D classes.
  - *Skip when:* The mode does not reproduce between the half sets.
  - *Before:* A Modes3D job.
  - *After:* The movie / bin maps; clusters can be selected (the user's choice) and refined.
  - *Pitfalls:* Class FSCs of clusters are selection-dependent (`validation` unknown).
- **Landscape and pathway** (`StatePathway`) (experimental)
  - *Use when:* A Modes3D job whose first mode reproduces: populations, barriers and the order of states along it.
  - *Skip when:* No mode reproduces (|cc| below 0.5), or the free energies would be reported without the
    equilibrium-quench assumption stated.
  - *Before:* A Modes3D job; optionally an atomic model and a 3D classification.
  - *After:* State populations with errors, barriers, the route (states joined by their distances in the latent space,
    or `route_order`) with G read along it; the direction only from `anchor_state` / `anchor_chain`.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it. Populations, free
    energies and barriers are not yet calibrated (on two or three coordinates the noise is deconvolved axis by axis; no
    false-state rate or error-bar coverage is measured): read them as leads and check states with Class3D at fixed
    poses. Free energies assume the particles were in equilibrium before plunging; the job does not test it.
- **Model along a motion** (`ModelMorph`)
  - *Use when:* An atomic model should be read along a reproducible motion (a path, series or bins).
  - *Skip when:* The motion does not reproduce, or no model fits the consensus map.
  - *Before:* A Variability maps & clusters job (or Modes3D) and a model placed in the consensus map (**Fit model into
    map** / **Refine model in map**).
  - *After:* Per-frame CC_mask, displacement per residue, rigid bodies and hinges; morph.cxc for ChimeraX.
  - *Pitfalls:* A series along a mode can underestimate the span of a motion (its frames cross-fade between the states;
    6.2 of 12.3 degrees on a simulated hinge; a path through bins read 7.1 of 12 degrees).
- **Multi-body refinement** (`MultiBody`) (experimental)
  - *Use when:* Experimental: a consensus map with one sharp and one blurred domain that moves as a rigid body.
  - *Skip when:* The motion is not rigid-body, or one focused **Local refinement** of the blurred part answers the
    question.
  - *Before:* Particles, a consensus refinement and a Create mask job per body (two or more).
  - *After:* Per-body resolution and the motion maps; compare each body with the consensus in the same mask.
  - *Pitfalls:* On EMPIAR-10180 the most mobile body stayed below the consensus map between 8 and 20 Å.

### Maps

- **Import a map** (`ImportMap`)
  - *Use when:* A map from a file or the EMDB should be used as a reference, template, mask source or comparison.
  - *Skip when:* The map was made in this project (every map job is already an input).
  - *Before:* A file or an EMDB / PDB entry; half maps and mask when they exist.
  - *After:* Box, pixel size and resolution in the summary; it is a map input everywhere.
  - *Pitfalls:* Set `flip_hand` / `invert` only when known; a deposited map may be masked (compare masked with masked).
- **Create mask** (`MaskCreate`)
  - *Use when:* A custom mask for focused classification, local refinement, subtraction or sharpening.
  - *Skip when:* To raise a reported resolution: a tighter mask raises the masked FSC without a better map. Refinements
    already make their own automatic mask.
  - *Before:* A job with a map (refinement, class, sharpened, density-modified or imported).
  - *After:* The mask over the map on its page; give the same mask to every run that is compared.
  - *Pitfalls:* Warnings that the tight-mask FSC is far finer than the corrected one mean the mask correlates the
    halves.
- **Sharpen and local resolution** (`Sharpen`)
  - *Use when:* Another mask, a fixed B-factor, a local-resolution window or a detector MTF than the refinement used; or
    a locally sharpened map to look at (`local` model_free, or model with `local_model`) when the Guinier plot is curved
    (a flexible domain beside an ordered core).
  - *Skip when:* The refinement already sharpened its map (`sharpen`, `local_res` on by default): a second sharpening
    adds nothing.
  - *Before:* Two half maps (a refinement, a class, or an imported map with halves).
  - *After:* `resolution_a`, the B-factor, the local-resolution map and its warnings.
  - *Pitfalls:* The global B agrees with relion_postprocess within ~10 Å². `local` writes sharpened_local.mrc beside the
    global map, for interpretation only; `local` model leans the map towards that model, so it never validates it.
- **Density modification** (`DensityModify`)
  - *Use when:* After refinement, for model building: a map often a few tenths of an Å better by map-model FSC.
  - *Skip when:* To report a better half-map resolution: the modified halves' own FSC is optimistic. More than one cycle
    (worse).
  - *Before:* Two half maps (a refinement, a class, a Sharpen job or an imported map with halves).
  - *After:* `resolution_a` (cross-validated), `resolution_input_a`, `fsc_gap_modified_vs_cv`; judge by map-model FSC
    with **Map vs model validation**.
  - *Pitfalls:* On beta-gal (EMPIAR-10204) the modified halves read 2.53 Å against the cross-validated 2.83 Å.
- **Helical symmetry** (`HelicalSymmetry`) (experimental)
  - *Use when:* Only when the user asks for candidate helical symmetries: of filament segments (layer lines of their
    power spectra, a scan of the 2D class averages), of a C1 filament map (layer lines, cylindrical autocorrelation), or
    of both.
  - *Skip when:* The user already stated the helical symmetry, or the particles are not filaments. A map search when the
    map's resolution is coarser than the rise (a rise finer than the map cannot be found).
  - *Before:* Filament segments (a 2D classification, a Select or the extraction) and / or a map of the filament (or an
    .mrc file); optionally an earlier Helical symmetry job whose candidates join the map search.
  - *After:* The merged candidate list on its page (layer lines, scan, map families): the user chooses one before *Use
    in refinement*; a helical refinement takes it through its helix input.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it. Candidates are
    proposals; projections do not show the hand, and the sign of a map's twist follows the map's hand. The point group
    about the axis is the user's (`point_group`, C1 unless stated): it is not searched. Covers HelicalIndex, HelicalScan
    and HelicalSearch (hidden; their jobs still load).
- **Helical symmetry from layer lines** (`HelicalIndex`) (hidden)
  - *Use when:* Only when the user asks for candidate helical symmetries from layer lines of filament segments or a map.
  - *Skip when:* The user already stated the helical symmetry, or the particles are not filaments.
  - *Before:* Filament segments (a 2D classification, a Select or the extraction) and / or a map of the filament.
  - *After:* The candidate list on its page: the user chooses one; a helical refinement takes it.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it. Candidates are
    proposals; a power spectrum does not show the hand. The point group about the axis is the user's (`point_group`, C1
    unless stated): it is not searched. Hidden from the New job list: merged into **Helical symmetry** (its existing
    jobs load and feed the helix input).
- **Helical symmetry scan** (`HelicalScan`) (hidden)
  - *Use when:* Only when the user asks to scan helical symmetries against the filament's 2D class averages over a range
    they give.
  - *Skip when:* The user already stated the symmetry, or there are few side-view classes.
  - *Before:* A 2D classification of filament segments (or a Select) with several side-view classes.
  - *After:* The ranked candidates with errors and ambiguities; the user chooses.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it. Lattices of one pitch,
    the hand and multiples of a screw are listed, not decided. The point group about the axis is the user's
    (`point_group`, C1 unless stated): it is not searched. Hidden from the New job list: merged into **Helical
    symmetry** (its existing jobs load and feed the helix input).
- **Helical symmetry search** (`HelicalSearch`) (hidden)
  - *Use when:* Only when the user asks for the helical symmetry of a C1 filament map (or to check a deposited map's).
  - *Skip when:* The user stated the symmetry, or the map's resolution is coarser than the rise (a rise finer than the
    map cannot be found).
  - *Before:* A map of the filament (C1 refinement, ab initio, a class, an EMDB map).
  - *After:* The candidate families, score landscape and symmetrised maps; the user chooses before *Use in refinement*.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it. The sign of the twist
    follows the C1 map's hand. The point group about the axis is the user's (`point_group`, C1 unless stated): it is not
    searched. Hidden from the New job list: merged into **Helical symmetry** (its existing jobs load and feed the helix
    input).
- **Map tools** (`VolumeTools`)
  - *Use when:* One map operation: re-centre, crop / pad, flip the hand, resample, filter, symmetrise with the user's
    group, arithmetic, align, composite of focused refinements, fetch from EMDB; the local scale of a map, or a copy
    with weak regions amplified or attenuated, for viewing.
  - *Skip when:* To symmetrise with a group the user did not state, or to compare maps on different grids without
    resampling them first.
  - *Before:* A map job (or file); a reference for align / arithmetic; Local refinement jobs for composite.
  - *After:* The new map (and the moved poses with `move_poses`).
  - *Pitfalls:* A hand flip of an ab initio map is decided by a model fit, not by eye. A local_scale, amplify or
    attenuate map is for viewing only: it adds no information and has no half maps; refine, sharpen, measure the FSC and
    validate on the input map, never on it.
- **Generate projections** (`Projections`)
  - *Use when:* Templates for picking, views of a map or of one region (mask inside / outside), or projections with
    their angles for other programs.
  - *Skip when:* Class averages of real particles are wanted (**Class averages from 2D alignments**).
  - *Before:* A map; a mask for inside / outside.
  - *After:* The gallery and projections.mrcs / .star.
  - *Pitfalls:* Templates for picking must be made without `ctf`.
- **Suggest symmetry** (`SymmetryHint`)
  - *Use when:* A C1 map is at hand and the user wants evidence for the point group before refining with one.
  - *Skip when:* The symmetry is known from the sample (state it in the refinement), or the map was made with a symmetry
    imposed: that symmetry holds in it whether or not the particles have it.
  - *Before:* A map refined without symmetry (C1); a resolution of roughly 10 Å or better.
  - *After:* The ranked table (symmetry_candidates.csv, symmetry.png) and the suggested group. The user decides and
    types it into `sym`; no job reads the suggestion.
  - *Pitfalls:* Subgroups of a symmetry hold too (C4 and C2 of a C8 map): the suggestion is the largest group that
    holds. A helix matches itself at every turn with a shift along its axis and is reported as helical, with no point
    group. The symmetry (`sym`) is the user's statement; without one, C1. Jobs use only a symmetry the user states;
    SymmetryHint and the helical searches only suggest one.

### Atomic models

- **Fit model into map** (`FitModel`) (experimental)
  - *Use when:* A published or predicted model should be placed in a new map, or the map's hand checked.
  - *Skip when:* The model is already in the map's frame (go to **Refine model in map** or **Map vs model validation**).
  - *Before:* A map and a model (PDB id or file).
  - *After:* `cc`, `cc_other_hand`, `hand_flipped`, `confidence`, the placements table; then **Refine model in map**.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it. On 19 EMDB entries at
    2.0 - 4.5 Å (both hands each), whole models were placed right in 35 of 38 runs, and 2 jobs placing single chains put
    a wrong copy without a warning: look at the fit, not only the confidence.
- **Model from sequence** (`ModelFromSequence`) (experimental)
  - *Use when:* A starting model of a complex at 3-6 Å from its sequences, where predicted domains are good but their
    arrangement is unknown.
  - *Skip when:* A model of the complex exists (**Fit model into map**), or the map is coarser than ~6 Å.
  - *Before:* A map and the sequences (the sample's components or a FASTA text).
  - *After:* Placed domains, unplaced fragments to inspect, then the model report.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it. Structure searches are
    network calls made only on request.
- **Structor: build model from map** (`Structor`) (experimental)
  - *Use when:* A first atomic model of a map at about 4 Å or better where no predicted or deposited structure fits, a
    traced model to compare with a docked one, or a docked or built model to complete (the `start` input: Model from
    sequence, Fit model into map or a model saved from the editor; Structor keeps it where the map supports it and adds
    what it lacks).
  - *Skip when:* A model of the complex exists (**Fit model into map**), predicted domains place well (**Model from
    sequence**), or the map is coarser than ~4.5 Å (chains break up).
  - *Before:* A map (with half maps for the side chains) and, to name residues, the sample's protein sequences.
  - *After:* The C-alpha trace, the built and the refined model as separate files, the per-residue evidence (detector
    score, residue-type probability, threaded or guessed) and the model report.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it. Sequence-free residue
    names are the network's guesses; threaded registers can be wrong where the density is weak. Check the model residue
    by residue (Q, the density, the sequence) before using it. `finalize` (off by default) completes every residue and
    names it by its atoms; with no sequence the types it calls from the map are not reliable (see RefineModel).
- **Refine model in map** (`RefineModel`)
  - *Use when:* A model approximately in the map (fitted, predicted, rough) should be refined against it, as a first
    pass before Phenix or in its place where the guide's comparison allows.
  - *Skip when:* The model is far from the density (fit it first, or use `morph`), or the claim needs Phenix-level
    validation without running phenix.molprobity / map_model_cc.
  - *Before:* A map and a model in its frame (a Fit model into map job, a PDB id or a file).
  - *After:* The report: `q_mean`, `cc_mask`, `cc_box`, `cc_peaks`, map-model FSC, geometry; `improvement` against its
    input.
  - *Pitfalls:* Atoms move ~1-2 Å; judge by phenix.molprobity / map_model_cc (its own clash and Rama counts are
    uncalibrated). Use `use_half` for a work / free test. `prior` (a prediction's PAE / pLDDT as restraints, off by
    default): 14 EMDB maps not used in development, at 4.0 - 7.9 Å from AlphaFold DB starts, C-alpha RMSD to the
    deposited model median -0.03 Å (95 % interval -0.22 to +0.06), map-model FSC worse by more than a shell on 4 maps at
    4.0 - 4.8 Å; a second draw of 14 maps at 5.5 - 8.0 Å, fixed before the runs: RMSD median -0.51 Å (95 % interval
    -2.28 to -0.002) but FSC worse by more than a shell on 6 of 14, so off at every resolution - compare FSC / CC_mask
    with a run without it (guide-shared "Atomic models: refine in a map"). `ncs` / `symmetry` (off by default; copies of
    a chain, fibril layers, symmetric subunits): on amyloid and symmetric enzyme maps `ncs` brought the copies a little
    closer and the free-half FSC a little higher; `symmetry` (state rise, twist and group from the map's own refinement)
    makes the copies identical but can lower CC_mask where the stated screw does not reproduce the far copies - read the
    summary's `ncs` notes (docs/model-refine-ncs.md). `symmetry_fit` (off; fits rise, twist and axis from the model's
    own copies before refining, the stated values are the start) helps where the stated values do not fit the copies; it
    is refused when the copies follow no one symmetry. `finalize` (off by default; use it when a sequence is given or a
    complete, consistently named model is needed: every residue is named by the atoms it has and every side chain is
    built; without a sequence the residue types called from the map are not reliable on real maps, so only the
    consistency is gained; hydrogens are dropped). `global_fit` (off by default; a model of another state: domains moved
    by optimal transport onto the map, then the better of two refinements, about 3x the time): 10 public EMDB maps at
    3.3 - 6.5 Å from the other state's deposited model, C-alpha RMSD median -0.05 Å (95 % interval -0.86 to +0.01),
    three maps 0.7 - 2.9 Å better, none worse by more than 0.03 Å, map-model FSC worse by more than a shell on 1 map.
- **Map vs model validation** (`ModelValidate`)
  - *Use when:* Compare a model with a map before deposition, or see what a round of refinement changed (`compare`).
  - *Skip when:* No model in the map's frame.
  - *Before:* A map job (half maps for work / free) and a model in its frame.
  - *After:* Map-model FSC, CC_mask / CC_volume / CC_peaks, Q-scores, geometry; FSC_work / free only when refined
    against one half (`work_half`).
  - *Pitfalls:* Only an independent model (not built into this map) is a fair judge of the map.
- **Ligand report** (`LigandReport`) (experimental)
  - *Use when:* Before using or depositing a ligand pose: does the map support the ligand, in this pose?
  - *Skip when:* The model has no ligand, or no half maps exist for the omit test.
  - *Before:* A model with ligands in the map's frame and the map job with half maps.
  - *After:* Per-ligand verdict (supported, ambiguous, not supported) with reasons.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it.
- **Ligand restraints** (`LigandRestraints`) (experimental)
  - *Use when:* A complex holds a compound the restraint library lacks and you have its SMILES (or a file): make the
    dictionary, read what the structure leaves open, check the model's ligand, then refine with it.
  - *Skip when:* The ligand is a standard residue or a library cofactor; or it is covalently bound and you need the link
    to the polymer restrained as a chemical bond type (the link is held by distance only).
  - *Before:* A SMILES (one per line, alone or after the code the model names the ligand by); a model with the ligand (a
    fit or a refinement) is optional, for atom names and the check.
  - *After:* **Refine model in map** with this job as its Ligand restraints input; Exemplar offers the dictionaries.
  - *Pitfalls:* A SMILES alone is named LG1, LG2, ... (the job says so); give the code to name it as the model does. The
    charge is the one written in the SMILES: the job lists protonation states and tautomers, it never chooses one. The
    restraints come from a force-field conformer (MMFF94, UFF with a metal): a bound ligand's torsions can differ, so
    read the torsion differences of the check or switch torsion restraints off. Double bonds whose cis or trans the
    SMILES states, and secondary amides, are held by a dihedral (`cis_trans`); one the SMILES does not state is only
    kept planar. A list of more than 200 embeddings (compounds x conformers) runs as an ordinary CPU job. Experimental:
    check its result against an independent route before relying on it.
- **Find unexplained density** (`UnexplainedDensity`) (experimental)
  - *Use when:* After refining a model: density the model leaves out (a ligand, a subunit, an unbuilt loop) and whether
    both half maps hold it.
  - *Skip when:* No refined model in the map's frame.
  - *Before:* A model job (or a PDB id / file with a map job); half maps and a local-resolution map help.
  - *After:* The blob list with volume, z, class and the half-map test.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it. Blobs at the mask's
    edge or in the solvent are flagged, not explained.
- **Model interfaces** (`Interfaces`) (experimental)
  - *Use when:* Which chains hold a complex together, and through which residues (no map needed).
  - *Skip when:* The model is a single chain without ligands.
  - *Before:* An atomic model (PDB / AlphaFold id, file, or a model job).
  - *After:* Interface areas, ΔG, P-value, CSS and bonds per pair.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it.
- **Map from model** (`ModelMap`)
  - *Use when:* A map from a model: a starting reference (low-passed to 20-30 Å), a template, a mask basis.
  - *Skip when:* Validation of a model against a map (**Map vs model validation** makes its own model map).
  - *Before:* An atomic model; optionally another map's or the particles' grid.
  - *After:* The map with its origin in the header.
  - *Pitfalls:* A start from a known structure biases the result toward it: say so in the report.

### Tomography

- **Import tilt series** (`TomoImport`) (experimental)
  - *Use when:* The first job of a tomography project: SerialEM .mdoc files with tilt movies, tilt stacks, or a RELION 5
    tilt_series.star; or tilt series aligned by AreTomo, IMOD or Warp (`alignments`, also onto an earlier import as
    `tilts`).
  - *Skip when:* Single-particle movies (**Import movies**).
  - *Before:* The .mdoc files (and movies), stacks with .rawtlt / .tlt, or a RELION star; pixel size, dose per tilt and
    defocus handedness from the user; alignment files named like the series.
  - *After:* Series, tilts and the pixel size it found; then **Tilt motion correction & CTF** (an imported alignment:
    **Reconstruct tomograms**).
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it. An imported alignment
    must describe these tilt images in the same orientation (an IMOD or AreTomo run on transposed or flipped images does
    not fit them); a Warp tomogram is the z mirror of the one made here. `hand` (−1) depends on the data set, and a tilt
    stack stored mirrored needs +1: the defocus gradient cannot tell, so the tomograms come out mirrored. Template
    picking checks the hand (`hand_check`); when it warns, import again with the other `hand`.
- **Tilt motion correction & CTF** (`TomoMotionCtf`) (experimental)
  - *Use when:* Tilt movies were imported: motion correction, dose weighting and CTF per tilt.
  - *Skip when:* The import holds tilt images with their CTF (a RELION star): `use_movies` off, or go to alignment.
  - *Before:* An Import tilt series job.
  - *After:* Per-tilt CTF and the tilt-axis check; then **Align tilt series**.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it. Mirrored images still
    align: the job warns when the axis is a mirror of the .mdoc's; check the hand with a template and its mirror.
- **Align tilt series** (`TomoAlign`) (experimental)
  - *Use when:* Find the tilt axis and per-tilt shifts (fiducials, else patches and progressive projection matching).
  - *Skip when:* The import already holds an alignment (a RELION AlignTiltSeries star).
  - *Before:* Tilt images (Tilt motion correction & CTF, or a RELION star).
  - *After:* The residual (Å), the chosen engine and the alignment figure per series; a warning under 8 landmarks.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it. Do not judge
    alignments by held-out correlation at 20 Å (projection matching drifts self-consistently). On a thick lamella the
    first alignment can stay short of IMOD's (EMPIAR-10988 TS_027 at bin 2: 23.11 Å for both, band FSC 60-20 Å 0.493
    against 0.551): pick, then align again with `picks`.
- **Reconstruct tomograms** (`TomoReconstruct`) (experimental)
  - *Use when:* Tomograms for looking and picking from aligned tilt series.
  - *Skip when:* Particles for tilt-image refinement: they are cut from the tilt images (**Extract tilt stacks**).
  - *Before:* Align tilt series (or an imported alignment).
  - *After:* The tomograms, `half_cc_20_60` from the half tomograms.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it. For template matching
    reconstruct with `ctf` none (the measured combination). `weighting` sirt_like (30 iterations) is the default: on 12
    public series ribosome picking was as good or better than on ramp tomograms; compare `half_cc_20_60` only between
    tomograms of one weighting.
- **Pick in tomograms** (`TomoPick`) (experimental)
  - *Use when:* Particles in 3D: template matching, blobs, spheres (VLPs), filaments, a network learned from the user's
    picks, a pretrained network (`mode` pretrained: large abundant particles such as ribosomes, no picks needed), or
    RELION picks.
  - *Skip when:* No tomograms yet, or the particles are few and better picked by hand (**Pick by hand in tomograms**).
  - *Before:* Reconstruct tomograms; a reference map for template matching (its hand checked).
  - *After:* Picks and scores per tomogram; then **Extract tilt stacks**.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it. A sphere range must
    bracket the spheres (spheres at a range limit are dropped). Template mode calls each tomogram's hand from the
    reference and its mirror (`hand_check`); the call needs a chiral reference and a hundred or more particles. `mode`
    pretrained is an option, not a default: it found ribosomes in cellular tomograms outside its training data (F1 at
    the best threshold, boxes overlapping with IoU above 0.6: 0.55-0.60 on two of three sets, 0.26 on the third), but
    few or none of smaller proteins or proteins it was not trained on, and its centres can be a quarter of the diameter
    off; use template matching or learned picking for those. Its automatic threshold over-picks on purpose (sort the
    picks by classification), and fine-tuning on a few dozen picks did not help in tests.
- **Pick by hand in tomograms** (`TomoHandPick`) (experimental)
  - *Use when:* Pick a few tomograms by hand, place particles on membranes / filaments, or clean automatic 3D picks.
  - *Skip when:* An automatic pick already finds the particles.
  - *Before:* A Reconstruct tomograms job; optionally candidates of a pick.
  - *After:* The picks after the user confirms; then **Extract tilt stacks**.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it. The clicks are the
    user's.
- **Extract tilt stacks** (`TomoExtract`) (experimental)
  - *Use when:* Cut every particle from every tilt image as 2D stacks (Burt et al. 2024), at bin 6 / 2 / 1 as the
    refinement proceeds.
  - *Skip when:* Subtomograms cut from the tomograms as 3D volumes are wanted (**Crop subtomograms**).
  - *Before:* Picks (a pick job or a refinement) and their tilt series; `tilts` = a corrected series after tilt fits.
  - *After:* Particle and image counts; then **Reconstruct subtomograms** or **Subtomogram refinement**.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it. The box must hold the
    CTF delocalisation at the tilts' defocus.
- **Reconstruct subtomograms** (`TomoReconstructParticle`) (experimental)
  - *Use when:* A first reference from tilt-stack particles at their poses, or a refinement's poses at another binning.
  - *Skip when:* The poses should improve (**Subtomogram refinement**).
  - *Before:* Extract tilt stacks (or a Subtomogram refinement). The symmetry (`sym`) is the user's statement; without
    one, C1. Jobs use only a symmetry the user states; SymmetryHint and the helical searches only suggest one.
  - *After:* Half maps and their FSC.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it.
- **Subtomogram refinement** (`TomoRefine3D`) (experimental)
  - *Use when:* Refine every particle's 3D pose against a map from all its tilt images, with gold-standard halves.
  - *Skip when:* The particles have neither a first map nor poses and no global search is wanted (otherwise
    `global_iters` starts de novo from the picks).
  - *Before:* Extract tilt stacks and a reference (Reconstruct subtomograms, a refinement or `reference_map`). The
    symmetry (`sym`) is the user's statement; without one, C1. Jobs use only a symmetry the user states; SymmetryHint
    and the helical searches only suggest one.
  - *After:* Resolution and FSC (compare with the same mask, box and frame); then re-extract finer and refine again.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it. A half set can drift
    as a whole on small sets: compare poses per half. Duplicates default to 0.15 × `diameter_a`, or half the picks'
    spacing on a sphere or surface when that is less; for lattice particles without such objects set
    `duplicate_distance_a` below the lattice spacing.
- **Tilt CTF refinement** (`TomoCtfRefine`) (experimental)
  - *Use when:* After a subtomogram refinement: per-tilt defocus offset and scale from all particles in each tilt.
  - *Skip when:* The refinement is coarse (little high-resolution signal per tilt).
  - *Before:* A Subtomogram refinement.
  - *After:* The corrected tilt series; then Extract tilt stacks with it and refine again.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it. `astigmatism` is off
    by default; turn it on only when a test on your data shows a gain. Dose B-factors per tilt (`dose_bfactor`) are
    refused: their fit would use the other half map.
- **Tilt alignment polishing** (`TomoPolish`) (experimental)
  - *Use when:* After a subtomogram refinement (and tilt CTF refinement): per-tilt shift corrections, per-particle
    motion (on by default) and an optional warp.
  - *Skip when:* The refinement is coarse.
  - *Before:* A Subtomogram refinement and optionally the CTF-refined `tilts`.
  - *After:* The corrected tilt series; then Extract tilt stacks and refine again.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it. A warp is kept only
    where held-out particles improve.
- **Subtomogram 3D classification** (`TomoClass3D`) (experimental)
  - *Use when:* Sort refined subtomograms into states or junk at their refined poses.
  - *Skip when:* The classes do not come back in both halves (`check_halves`): the split is noise.
  - *Before:* A Subtomogram refinement (or Reconstruct subtomograms) with poses. The symmetry (`sym`) is the user's
    statement; without one, C1. Jobs use only a symmetry the user states; SymmetryHint and the helical searches only
    suggest one.
  - *After:* Class maps and the half-set check; then Subtomogram refinement of the user's chosen classes.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it. A classification
    always produces different-looking classes, even of one population.
- **Segment membranes** (`MembraneSegment`) (experimental)
  - *Use when:* Membranes in tomograms, to look at them or to find where membrane proteins sit.
  - *Skip when:* Tomograms with no membranes.
  - *Before:* Reconstruct tomograms, or a Denoise or Fill the missing wedge job of them.
  - *After:* Label maps, meshes and areas per tomogram.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it. `thickness_a` must
    match the membrane (a bilayer with a protein layer is thicker).
- **Fill the missing wedge (tomograms)** (`TomoDewedge`) (experimental)
  - *Use when:* Fill the missing wedge and denoise tomograms for looking, picking and segmentation.
  - *Skip when:* As data for averaging: the filled wedge is a prediction, never data.
  - *Before:* Reconstruct tomograms with half tomograms.
  - *After:* Held-out scores and the Dewedged view.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it.
- **Place molecules** (`PlaceMolecules`) (experimental)
  - *Use when:* Show particle sets at their poses in their tomograms (or micrographs): context figures, a placement
    check.
  - *Skip when:* The particles have no poses yet (pick, extract and refine first).
  - *Before:* Particle sets with poses and the tomograms of their series.
  - *After:* The scene and the placement check against random rotations; exports for ChimeraX / ArtiaX / Blender.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it.
- **Import from Dynamo** (`TomoImportDynamo`) (experimental)
  - *Use when:* Continue a Dynamo project: a .tbl table and its tomogram list as 3D picks.
  - *Skip when:* No Dynamo table exists.
  - *Before:* The table and the tomogram list; the tomograms on this computer.
  - *After:* Picks with poses and the pixel-size notes; then Crop subtomograms or Extract tilt stacks.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it. A table made at
    another binning is rescaled: read the warnings.
- **Download from the CryoET Data Portal** (`DownloadCZPortal`) (experimental)
  - *Use when:* Public tomograms with annotations for known-answer tests or training labels: the CryoET Data Portal's
    datasets (tomograms, tilt series, points, oriented points, segmentation masks).
  - *Skip when:* The data are on EMPIAR only (**Download from EMPIAR**).
  - *Before:* The dataset id; run names or a number of runs; the annotated objects (`annotations`).
  - *After:* Tomograms, picks per object and label volumes, with each item's licence and citation; then **Crop
    subtomograms** on the picks.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it. Keep the selection
    small (`max_runs`, `max_gb`): one run's tomogram is often 1-2 GB. Name one object for picks to average: points of
    several objects share one picks table.
- **Crop subtomograms** (`TomoCropSubvolumes`) (experimental)
  - *Use when:* 3D subtomograms (volumes cut from the tomograms) for 3D alignment and averaging.
  - *Skip when:* Refinement in the tilt images is the goal (**Extract tilt stacks**).
  - *Before:* Picks with a tomogram (Import from Dynamo, Pick in tomograms, Pick by hand in tomograms, a CryoET Data
    Portal download, a refinement).
  - *After:* Counts and skipped edge particles; then **Subtomogram averaging (3D)**.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it. Box about 1.5-2x the
    particle.
- **Subtomogram averaging (3D)** (`SubtomoRefine`) (experimental)
  - *Use when:* Align 3D subtomograms to a reference and average them, in rounds of alignment and averaging.
  - *Skip when:* Tilt-image refinement is possible (it uses the data better): **Subtomogram refinement**.
  - *Before:* Crop subtomograms and a reference. The symmetry (`sym`) is the user's statement; without one, C1. Jobs use
    only a symmetry the user states; SymmetryHint and the helical searches only suggest one.
  - *After:* The half-map FSC per round; then Extract tilt stacks at the refined poses.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it.
- **Export to Dynamo** (`TomoExportDynamo`) (experimental)
  - *Use when:* Continue in Dynamo from a Celeris pick or refinement.
  - *Skip when:* Nothing will be done in Dynamo.
  - *Before:* A Pick in tomograms, Pick by hand in tomograms, Subtomogram refinement, Import from Dynamo, CryoET Data
    Portal download or Subtomogram averaging job.
  - *After:* particles.tbl, tomograms.doc and the .em files.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it.
- **Export to Warp / M** (`TomoExportWarp`) (experimental)
  - *Use when:* Continue in Warp / M: picks or refined particles of aligned tilt series with their tilt-series metadata.
  - *Skip when:* The particles are refined here (**Subtomogram refinement**) and nothing in M is planned.
  - *Before:* Picks or a refinement of aligned tilt series; the tilt images on this computer.
  - *After:* warp/ in the job folder: tomostar/, warp_tiltseries/ (.xml), warp_frameseries/average/ (links),
    warp_tiltseries.settings and particles.star for MTools create_source / create_species.
  - *Pitfalls:* Experimental: check its result against an independent route before relying on it. Warp's tomogram is the
    z mirror of the one made here: the particles are written in Warp's frame; per-tilt image warps and particle motion
    are not exported.

### Utilities

- **Particle subtraction** (`Subtract`)
  - *Use when:* Before focused classification or local refinement of one region: remove the rest of the particle
    (`mask_marks` keep). To remove one part and keep the rest - a detergent micelle, a nanodisc, a Fab - before 2D or 3D
    work on the protein (`mask_marks` remove). After focused work on subtracted particles: `revert` gives back their
    original images with the poses carried back.
  - *Skip when:* **Local refinement** can subtract on the fly (`subtract`) and no separate particle set is needed.
  - *Before:* Particles, the refinement whose poses and map are used, and a mask made on that map; for `revert`,
    subtracted particles (or a refinement, classification or selection of them).
  - *After:* The subtracted, re-boxed particles; then **2D classification**, **3D classification** or **Local
    refinement**. A revert: the original particles at the carried poses; then **3D refinement** or **Reconstruct from
    poses** of the whole particle.
  - *Pitfalls:* The mask's meaning is set by `mask_marks` (keep: the region kept; remove: the density removed) - a
    micelle mask with keep subtracts the protein. With `sym_expand` the copies of one particle share its images: halves
    follow the particle. `pad` 1 makes the models in the particle box, where the CTF's spread wraps round the edge: on a
    simulated particle cut from a field 4x its box, 1.6 % of the removed domain's energy was left with `pad` 1 and 0.13
    % with 2 (tests/test_subtract.py). A micelle removed from a membrane complex (91k particles) made the half-map FSC
    better (3.54 vs 3.64 Å) but not the map against a deposited model (0.659 vs 0.658; receptor 0.370 vs 0.395): judge
    by the model, or by the region's map, not by the FSC alone.
- **Symmetry expansion** (`SymExpand`)
  - *Use when:* After a symmetric refinement, for focused work on one subunit in C1.
  - *Skip when:* The particle has no symmetry, or the subunits are expected to be identical.
  - *Before:* Poses from a refinement or classification with the user's symmetry.
  - *After:* Rows per copy; then **Local refinement** in C1 (`sym` C1) or **3D classification**.
  - *Pitfalls:* The group expanded is the one the user stated.
- **Export particles** (`ExportParticles`)
  - *Use when:* Continue in RELION or cryoSPARC, or check a result there; tomography particles (TomoExtract,
    TomoRefine3D, TomoReconstructParticle) continue in RELION 5.
  - *Skip when:* The work stays in Celeris: every job here reads the particles directly.
  - *Before:* Any job with particles.
  - *After:* The files and the import steps on its page; for tomography the RELION 5 optimisation set in the particles
    job's relion/ folder.
  - *Pitfalls:* In cryoSPARC 5.0 use Import Particle Stack with particles_cryosparc.star: it refuses a .cs there. A
    series extraction's RELION export writes its per-particle stacks too, about as much disk as its series stacks.
- **Export picks** (`ExportPicks`)
  - *Use when:* Extract the picks of a picking job in RELION or cryoSPARC from their own micrographs.
  - *Skip when:* The particles are extracted here (**Export particles** writes them with images).
  - *Before:* A picking job.
  - *After:* Coordinate files and the import steps on its page.
  - *Pitfalls:* relion_preprocess cuts at floor(x): its boxes may be up to 1 pixel off Celeris's.

<!-- END GENERATED -->
