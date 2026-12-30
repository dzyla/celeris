# Settings presets

A preset is a named set of job settings. Choosing a preset at the top of a job form fills in the corresponding fields.
Celeris includes presets for the main job types, and users can save their own.

## In the dashboard

Every job form shows its presets in one way: a row of cards at the top of the form. **Default** (the job's defaults)
comes first, then the built-in presets for the job type, then the user's own presets, then those saved in the current
project, each card with one line describing when to use it (*experimental* marks a preset measured on few data sets).
A job type that has no built-in preset and no saved one shows no cards, only **Save as preset…**: its defaults are the
measured choice. The same cards appear on a job's edit form.

- **Choosing a preset** changes only the settings that the preset names. All other values are left as they are: the
  inputs (particles, poses, reference map, mask), the symmetry, helical values, GPUs, where the job runs, the label, and
  every setting the preset does not mention, including values typed before the preset was chosen. Settings changed by
  the preset are highlighted (*· preset*). Settings the preset expects the user to fill in are marked *· set this*, for
  example the symmetry or the job to re-centre on.
- **The active card** is highlighted. It shows *· changed* when a setting the preset wrote has been changed since, and
  the line under the cards names those settings. A form opened with settings (a job's edit form, a rerun, a pasted
  job) highlights, with *· matches*, the preset whose values the settings hold (the one with the most values when
  several do); with every setting at its default, **Default** is highlighted.
- **Choosing another preset** restores the settings that the first preset changed and the second does not name. They
  return to their values before the first preset, or to their defaults if they had not been set. A setting the user
  changed after choosing a preset keeps that value. **Undo preset** (or the **Default** card) restores what the
  preset changed in the same way, and removes values that the preset added to an input (HeteroRefine's decoys).
- **Save as preset…** stores every setting that differs from its default under a name, either for all of the user's
  projects or for the current project only. Inputs are never saved, nor are settings that refer to a job of a particular
  project (re-centre on, a mask job, class numbers). The form lists the settings that were left out. Saving under the
  name of an existing user preset replaces it. User presets have **Rename** and **Delete** on their cards. Built-in
  presets cannot be changed, and "Default" is not a name a preset can be saved under. A preset saved under that name
  earlier is listed as *Default (mine)*, and `preset="Default"` in a script still finds it until it is renamed or
  deleted.
- The last preset used for a job type is remembered, and a new form of that type starts from it (a remembered
  preset that was taken out starts from its replacement, and the form says so). Choose **Default** to
  clear it.
- The form submits the values it displays. The job is created with the settings as shown, and the server does not apply
  the preset a second time over values changed after it was chosen.
- **Paste settings** (beside *Save as preset…*, after *Copy settings* on a job) is a one-off preset made from another
  job: it writes the settings that job had (all but inputs and GPUs for the same type, the shared names with valid
  values for another type), marks them the same way, and *Undo paste* puts back what the form held
  ([workflows.md](workflows.md#copy-settings-paste-settings)).
- A whole chain of jobs with their settings is a workflow ([workflows.md](workflows.md)): each of its jobs holds
  values exactly like a preset, may name a preset, and is read through the same checks.

## In Python and MCP

```python
import celeris as cel

cel.presets("Refine3D")                                   # a table: name, scope, when, description, values, ask, problems, level
ref = prj.refine3d(particles=ex, poses=r1, sym="D2", preset="High resolution")   # the settings you give win
cel.save_preset("Class2D", "K150 lab", n_classes=150, description="usual first 2D")
r.save_preset("as job 42")                                # a finished job's non-default settings
cel.delete_preset("Class2D", "K150 lab")
```

MCP (Model Context Protocol) tools: `job_presets(job_type)`, `new_job(..., preset="name")`, `save_preset(...)`.

`preset="Default"` (or no preset) is the job's defaults. A built-in preset that was taken out still works by its old
name: the replacement named in `jobpresets.RETIRED` is used, and the job's preset notes say so.

The same rule applies here. The preset fills in only the settings it names, and a setting given explicitly takes
precedence, also when it is given at its default value (or as `None` for the default). `gpus=` counts as given. Inputs
are always taken from the call; a preset only adds its special values to them (HeteroRefine's decoys). For Extract,
giving `raw_box` or `box_px` excludes the preset's box entirely, so that a saved box computed for the preset's own raw
box is never combined with the user's.

## Where presets are kept

| scope | file |
| --- | --- |
| built-in | `celeris/jobpresets.py` (`BUILTIN`): each value carries a comment on the measurement behind it |
| user | `~/.config/celeris/presets.yaml`, or the file named by `CELERIS_PRESETS`. It also holds `last_used` |
| this project | `project.json`, key `"presets"` |

A preset consists of a job type, a name, a description, the settings it sets (`values`), and the settings version for
which it was written; a built-in one also has `when` (the card's one line) and may have `level` "experimental". It may also contain `ask` (settings for the user to fill in) and `special` (non-job values of an
input, such as HeteroRefine's `decoy` references). When a saved preset is read, any
setting that the job does not take is left out and reported, and never raises an error. This covers an unknown
setting, a value that cannot be converted, and a setting that refers to a job. In the form, the preset's list entry states how many of its settings were left out.

## The built-in presets

The built-in presets follow this processing order: movies → motion correction and CTF (contrast transfer function)
estimation → keep micrographs with a CTF fit better than 6 Å → pick → extract binned to 64 px → 2D classification until
no junk remains → ab initio reconstruction → 3D classification to assess heterogeneity → re-extract at a Nyquist limit of
~4–5 Å for fast cleaning → re-extract at ~2 Å → Refine3D, CtfRefine, Polish, local refinement and local
regularisation of the references.

In the tables below, "map-model mean" is the mean map-model FSC (Fourier shell correlation).

Every form also has **Default**, the job's defaults, and job types not listed here have no presets. A preset exists
only where a measurement (or the processing order above) supports values other than the defaults, and it names only
those values. *Experimental* presets rest on one data set or one run.

| job | preset | what it sets | why |
| --- | --- | --- | --- |
| MotionCtf | Super-resolution movies (bin 2) | bin 2; asks for the pixel size | standard practice; 20 K2 super-resolution movies at 0.6575 Å/px saved at 1.315 Å/px in 55.5 s |
| | Match RELION (TIFF, flip y) | flip_y | beta-gal: pick recall vs RELION 12 → 64 %, astigmatism angle difference 30 → 2° |
| | No usable gain reference (estimate from the movies) | gain estimate | 12 data sets (K2, K3, Falcon 4 EER; 200 movies each): the estimate was as good as the reference gain on 11; on beta-gal (200 kV K2) no gain correction cost 0.22 Å (2.97 vs 2.75 Å); on 4 sets the session's gain file did not match its movies |
| Curate | CTF better than 6 Å (/ review) | max_ctf_fit_a 6, mode auto / review | the processing order above (the default limit is 10 Å), not a measured limit; motion limits stay off, because motion that costs resolution also shows in the CTF fit |
| Pick | More picks (closer spacing) | min_dist_frac 0.4 | T20S recall 97.2 % (0.5: 90.8 %) at 1.6× the picks (one data set) |
| | Crowded micrographs (learned confirmation) | learned_confirm on | 6 picking test sets, after 2D classification (3 seeds; 6 on one set), recall at precision 0.7 higher on the crowded, high-contrast sets (0.739 → 0.763, 0.294 → 0.308, 0.412 → 0.465), lower on a sparse, low-contrast set (0.147 → 0.108), and the recall of the best classes lower on another set (0.528 → 0.490, 6 seeds); three of the six sets were in the general network's training data, so their gains are optimistic ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/picking-crowded-threshold.md)) |
| | Cleaner picks (on denoised micrographs) | pick_on denoised (needs a Denoise job) | 5 held-out sets: precision at the automatic threshold higher on all five (e.g. 0.647 → 0.948, 0.312 → 0.535), the share of good 2D classes higher on four; kept recall lower on two (0.994 → 0.955, 0.934 → 0.817); average precision worse on none |
| TemplateMatch | Fast search | stage_cuts size, near_misses off | apoferritin (O, 144 Å, 16 micrographs): 0.38 of the exhaustive search's detections at 0.66 s per micrograph, against 0.80 at 9.9 s with `near_misses` on (RTX 4500 Ada; the default, with it off, 0.73 at 4.2 s on four of the micrographs, RTX PRO 4500 Blackwell); the same picks as the default for the 60S, 50S and 80S ribosomes and a D7 proteasome (0.79; `stage_cuts` scaled with `near_misses` on: 0.91) |
| | Full search (exhaustive) | mode exhaustive | the reference search: 56 s (apoferritin, O) to 78 min (60S ribosome on a lamella) per micrograph; 0.91 and 0.94 of the deposited apoferritin and proteasome particles, against 0.71 (the cascade with `near_misses` on) and 0.82 by default |
| Extract | 64 px for 2D cleanup | box 64 px around the automatic box edge | the box edge at the 64 px box's own Nyquist, at least 1.5× the particle; also for negative stain (white particles stay white: the contrast comes from the Pick job) |
| | Nyquist ~4–5 Å | 2.25 Å pixels | fast 3D cleaning |
| | Nyquist ~2 Å (full) | 1.0 Å pixels, automatic box | beta-gal: gains levelled off above a ~283 Å box; the automatic box is larger |
| Class2D | Clean classes (more classes, 3 repeats) | K 100, 3 seeds | RELION's tutorial uses K 100 (at least 250 particles a class: K 100 from 25,000 particles); the seeds give each particle a P(good) |
| | Large dataset (≥1M) | all GPUs | 1.23M particles in 6.4 min, 3.17M in 3.8 min at the default K 50 (25 iterations) |
| | More iterations (40) | n_iter 40 | on the 2D separation benchmark's held-out cases (seeds 0–1) the share of particles with in-plane angles within 10° rose from 0.616 to 0.672, 0.859 to 0.867 and 0.814 to 0.828, at 1.4–1.6× the time; on the 9,285 filament segments of EMPIAR-10031 no class reached 20 Å with 40 iterations against 26–32 of 37 with 25 (three seeds) |
| | Rare view vs look-alikes (wide shifts) | K 10, `trans_far_a` −1 (a shift ring of 0.12 × the mask diameter) | on one of our own data sets (4,090 particles, not public; 6 seeds) the target view's classes reached recall / purity 0.75 / 0.63 with the ring and 0.53 / 0.48 without it at K 10; no gain at K 50; iterations 1.5–2 × as long |
| | Final 2D for figures | aligned to 4 Å | the default stops at 6 Å |
| InitialModel | Several models | 3 models | independent models sorted 70 % of particles correctly vs 54 % with consensus seeds (simulated) |
| Refine3D | High resolution | marginalize 4 with a soft final iteration, ref_denmod, noise per micrograph, tightening mask edges, `ewald` auto, sharpen with the detector MTF | same particles and start, map-model mean in a high-resolution band, defaults with `local_reg` off → this preset: HCN1 0.525 → 0.637, beta-gal 0.521 → 0.558, T20S 0.614 → 0.656, CB1 0.482 → 0.592, INX-6 0.469 → 0.498, at 1.6–1.9× the time. Asks for max_res_a, to keep pad 2 within GPU memory |
| | Membrane or flexible | High resolution without the MTF and the Ewald correction, with the local regularisation's mask floor 0.6 and an alignment band 2× wider | the same comparison: HCN1 0.710, CB1 0.635 (High resolution 0.637 / 0.592); within 0.003 of High resolution on the rigid particles (beta-gal, T20S, INX-6); 1.3–2× the time of High resolution |
| | Fast look | loaded to 6 Å, no rescue, no local resolution | 41 s beta-gal, 48 s HCN1 (defaults ~2 min); stops near 6 Å by design |
| | Small / low-SNR particle (experimental) | finest step 1.3° | one of our own sets (set C: 38,000 particles, D2, ~5 Å) from cryoSPARC's poses: 5.04 → 4.83 Å; High resolution reached 4.83 Å on the same set in another comparison (defaults 5.63 Å); measured before `min_step_deg` auto |
| | Thick particle, Ewald correction (experimental) | High resolution with `ewald` both (flat, +1 and −1 tried at the end, the best kept by the corrected masked FSC), no soft final iteration; asks for max_res_a | for thick particles finer than about √(2 × wavelength × diameter), 2.7 Å for 180 Å at 300 kV; TMV (EMPIAR-13339) flat / +1 / −1 2.333 / 2.318 / 2.428 Å; beta-gal 2.874 → 2.855 Å |
| HeteroRefine | Clean with decoys (junk removal) | + 2 decoy references (the map's size and power with the structure scrambled), global search | particles that fit no structure gather in the decoys; HCN1 (EMPIAR-10081): the map's class kept 21.8k of 39.4k particles (6.3 Å from the classification alone); CB1 (EMPIAR-10288) 51.5k of 91.0k (4.4 Å); no input poses, one run each |
| | Clean with decoys, then refine (rigid particle) | the same, then the map's class refined alone for 8 iterations with sub-pixel shifts, a contrast scale per particle, density-modified references, a soft final iteration, noise per micrograph, tightening mask edges | HCN1 4.32 Å, CB1 (EMPIAR-10288) 3.87 Å; map-model mean (4.5 - 3.6 Å) 0.359 / 0.569 |
| | Clean with decoys, then refine (membrane or flexible) | the decoys as above, then the map's class refined alone for 8 iterations with sub-pixel shifts, a contrast scale per particle, density-modified references, a soft final iteration, noise per micrograph, local_reg (mask floor 0.6) and an alignment band 2× wider; no marginalisation over 4 poses and no tightening mask edges | HCN1 0.687 (26.8k of 39k particles, 3.66 Å), CB1 0.621 (67.4k of 91k, 3.75 Å) |
| Class3D | See the diversity (K 5, 8 Å) | K 5, 8 Å, variability start, hard | random start 0.83 correctly assigned (noise 4) |
| | Fine classification (K 3, 6 Å) | K 3, 6 Å | |
| | Focused (with a mask) | K 4, 8 Å, subtraction; asks for the mask | |
| LocalRefine | High resolution | marginalize 4, particle_scale, ref_denmod (density-modified references in the focus mask) | pose marginalisation and density-modified references as in the Refine3D High resolution row above, with a contrast scale per particle, in the focus mask; local_reg off. Judge it against a model |
| | Membrane or flexible region (experimental) | High resolution without marginalisation, with local_reg (mask floor 0.6), alignment band 2×, noise per micrograph, soft final iteration | HCN1 with the whole particle as the region: map-model mean 0.599 (High resolution 0.592) at 1.6× the time; not measured on a domain's mask |
| | Keep every particle | drop_frac 0, local_reg off (its held-out choice of `local_reg_power` leaves a tenth of the particles out while it chooses) | dropping 10 % gave no gain in Refine3D (INX-6, beta-gal) |
| CtfRefine | Defocus only (fast) / Report even aberrations / Fit every measured term | no optics fits and no per-micrograph B-factor / fit_spherical, fit_astig4, fit_tetrafoil / the even aberrations + astigmatism micrograph + ewald auto (each behind its held-out test) | beta-gal defocus only: 4 s; even aberrations 2.917 → 2.905 Å; per-micrograph astigmatism beta-gal z 3.5 (+0.0015); the per-micrograph B-factor is in the default (held-out case H5 at fixed poses 0.5200 → 0.5296); the per-particle astigmatism (refused on beta-gal and HCN1) is left out |
| Polish | Wider box / Less memory | asks for the box / GPU batches of 12 | beta-gal (EMPIAR-10204): 212 → 283 Å was the whole gain (map-model 0.714 → 0.762), larger boxes the same map at up to 2.4× the refinement time |
| Sharpen | With detector MTF | mtf auto | beta-gal B −27 vs RELION's −31 Å² with its MTF |
| MaskCreate | Everything else (for subtraction) | invert | |
| | Most solid part (local resolution) | the best-resolved half of the usual mask | CB1 (EMPIAR-10288, 3.51 Å refinement): 3.35 Å inside against 7.22 Å outside, 94.8 % of 6N4B's atoms inside |
| | Most variable part (local resolution) | the worst-resolved 30 % of the usual mask, grown 6 Å | a focus mask for a flexible or partly occupied region; on CB1 it holds the micelle (8.4 Å against 4.1 Å, none of 6N4B's atoms); local resolution does not tell flexibility from partial occupancy |
| | Whole particle for Modes3D (local resolution) | each region low-passed to its own local resolution before the threshold | on CB1, 4 % more volume (mean local resolution 8.4 Å) and everything the plain mask holds |

### Per pipeline

The [user guides](guide-spa.md) use these presets at each step. Negative stain ([guide](guide-negative-stain.md)):

| job | preset | what it sets | why |
| --- | --- | --- | --- |
| MotionCtf | Negative stain (single images or few frames) | stain, ctf flip, patches 0; asks for the pixel size and voltage | stain: the jobs after it start from their negative-stain defaults; a single frame receives gain correction only (no dose needed); flip: NF155 (EMPIAR-11400) refined to 18.4 Å, closest to the deposited map (FSC 0.5 35.5 Å; none 41.4 Å, fit 55.2 Å with blurred classes) |
| Curate | Negative stain (no CTF-fit limit) | max_ctf_fit_a 0, failed fits kept, review | a fit without Thon rings reads 30 Å, so the 10 Å default rejects most stain micrographs (also the default on stain micrographs) |
| Pick | Negative stain | dark off, plain disk, no region filter, templates not CTF-filtered, both floors of the automatic threshold off | the stain defaults, for a chain not marked as stain; a stain micrograph's CTF fit is often unreliable, and the floors and the region map are made for cryo-EM micrographs |
| Extract | 64 px for 2D cleanup | 64 px | the contrast is taken from the Pick job (dark "pick"); a stain set at 64 px: ab initio 27–31 Å |
| ImportParticles | Negative-stain stack (no CTF) | ctf none, stain | a plain stack has no CTF in any case (ctf auto gives none) |

Helical ([guide](guide-helical.md)), measured on TMV (EMPIAR-13339); the refinement starts as in Supplementary Note 21 of
the manuscript ([record](../records/benchmarks/tierc-r74-helical-starts.md); the MAVS and high-resolution TMV workflows:
[record](../records/benchmarks/helical-rerun.md)):

| job | preset | what it sets | why |
| --- | --- | --- | --- |
| Pick | Filaments (traced) | asks for the filament width and the segment distance | TMV: 180 Å, 28.16 Å (20 rises) |
| Extract | Filament segments (Nyquist ~3.7 Å) | 1.83 Å pixels, not re-centred | C1 and helical refinements to Nyquist (3.65 Å) in ~1 min |
| Class2D | Filament segments (turned one way) | K 30, one_way | 14,078 segments in 59 s |
| Refine3D | Helical refinement from C1 poses | map start, rise / twist refined; asks for rise, twist, symmetry about the axis | from 19,105 segments at 1.8272 Å/px, two of three starts refined to 1.3995 Å / 22.036° (FSC 0.986–0.988 at 4 Å against EMD-55006) and the third stopped at the bound of its rise search; at 0.91 Å/px, six refinements and four CTF refinements from the first helical refinement's poses reached 2.02 Å on 13,124 segments |
| | Helical refinement from a lattice start | lattice start, 22 iterations of which the first 10 search within the priors to 12 Å, rise and twist refined; asks for rise, twist, symmetry | FSC 0.984 and 0.979 at 4 Å against EMD-55006 (the two hands), as from the C1 start |
| | Helical refinement from a cylinder (no reference) | featureless cylinder start, half sets aligned to their joint map for the first 8 iterations (12 Å), three random starts; asks for rise, twist, symmetry | TMV: FSC 0.989 and 0.985 at 4 Å against EMD-55006 (the two hands); MAVS (EMPIAR-10031, 100 movies): this start, a CTF refinement and a helical refinement reached 3.25 Å on 91,724 segments; a wrong map can report the same resolution, so check the map against a known structure |
| CtfRefine | Wide defocus search (micrograph CTF far off) | ±6000 Å, step 50 Å, from 25 Å | TMV: median per-particle change 1022 Å; 7.3 → 2.95 Å after it |

Tomography ([guide](guide-sta.md)), measured on the RELION 5 tutorial data (EMPIAR-10164); the resolutions of the bin-2 and
bin-1 chain are each job's own, in its automatic mask ([record](../records/benchmarks/sta-hiv-tutorial-chain.md)). The
workflow from the movies with its own sphere picks and the shipped preset reached 3.37 Å in two runs, measured by
`relion_postprocess` with the tutorial's FSC mask (Supplementary Note 14 of the manuscript):

| job | preset | what it sets | why |
| --- | --- | --- | --- |
| TomoReconstruct | For looking and picking (10 Å, deconvolved) | 10 Å voxels, deconvolution | contrast for visual inspection; CTF correction changed TS_01's half-tomogram agreement by < 0.002 |
| TomoPick | Spheres: virus-like particles | spheres 300–650 Å, shell 120 Å, spacing 60 Å | 32 / 47 annotated VLPs, 0.5 s per tomogram |
| | Template matching (15°) | 15° steps; asks for the map, symmetry, diameter | HIV tutorial (10 Å tomograms): best F1 0.502 / 0.402 / 0.476 / 0.391 / 0.263 in 87–94 s against the default's 0.531 / 0.444 / 0.507 / 0.419 / 0.296 in 228 s; EMPIAR-10988 TS_027 (20 Å voxels): 15.1 s, 0.726 against 17.4 s, 0.731 at 10°, so little time is saved on sparse particles |
| | (Default: template matching at the angular step the low-pass supports, coarse to fine) | – | EMPIAR-10988 TS_027 ribosomes: 87 s, best F1 0.75 (exhaustive search 1,196 s, 0.76); HIV tutorial at 7.2°: best F1 0.30–0.53 per tomogram against 0.26–0.50 at 15° |
| | Membrane surface (60 Å spacing) | particles about every 60 Å on the outer face of segmented or drawn membranes, the membrane normal as the tilt prior; asks for the surfaces, side and offset | 60 Å is the spheres preset's spacing |
| MembraneSegment | Membrane with a protein layer (90 Å) | thickness_a 90 | HIV-1 VLPs (47 annotated): 20 of 47 shells found at 90 Å, none at the default 45 Å (one data set; [record](../records/benchmarks/untraced-rel-044.md)) |
| TomoExtract | Bin 6 for a first map | bin 6, box 192, crop 96, one stack per series | the input of De novo from picks |
| | Bin 2 for refinement | bin 2, box 256, crop 128, one stack per series | refinement to Nyquist (5.4 Å) in 11.6 min (one RTX 4500 Ada GPU) |
| | Bin 1 for high resolution | bin 1, box 384, crop 192 | 5.40 → 4.47 Å with the tilt fits |
| TomoRefine3D | De novo from picks (bin 6) | 14 iterations from 60 Å; the first 5 search every in-plane angle and directions within 30° of the picks' normal in 7.5° steps, origins within 40 Å, half maps joined below 40 Å; asks for symmetry and diameter | the settings of the RELION 5 tutorial's first refinement; HIV CA at bin 6, C6: 16.20 Å (Nyquist) in 8 min, correlation 0.982 with RELION's map of the same step |
| | Bin 2 from picks | tilt prior 10°, duplicates 30 Å; asks for the symmetry | 21,346 particles kept vs RELION's 21,659 |
| | Bin 1 from a bin-2 refinement | from 8 Å, steps 1° → 0.25° | 4.47 → 4.25 Å |
| | Bin 1 with local motion | + local motion within 500 Å, worst 20 % left out | 4.11 → 3.99 Å with local motion, 3.93 Å with the worst 20 % left out (HIV CA, RELION tutorial, 21,346 particles, each job's automatic mask; 500 Å is the evaluation script's radius) |

The test suite checks every built-in preset against the settings of its job type: names, values, choices and
settings version. A renamed setting therefore fails a test rather than a user's job.

### Taken out

Built-in presets taken out because they set nothing, set only defaults, or rest on no measurement (or one
that a later one contradicts). A workflow, script or remembered last preset that names one still works: the preset in
the third column is used instead, and the job's preset notes say so (`jobpresets.RETIRED`). Jobs made with them keep
their settings.

| job | preset | used instead | why |
| --- | --- | --- | --- |
| MotionCtf | Laptop / low-power (fast super-res) | Super-resolution movies (bin 2) | no measurement; real-space binning measured below Fourier binning |
| MotionCtf | Screening / ultra-fast (whole-frame motion) | Default | the default takes 1-3 s per movie; whole-frame motion measured worse (3.47 vs 3.27 Å) |
| MotionCtf | Tilted collection (local defocus) | Default | the default applies every significant local-defocus plane from 5°; the other planes measured worse |
| Extract | Negative stain (64 px, white particles) | 64 px for 2D cleanup | the same values |
| Class2D | Fast cleanup (64 px) | Default | every value it set is the default |
| InitialModel | Standard | Default | it set nothing |
| InitialModel | With symmetry | Default | it set nothing; the symmetry is always yours to set |
| InitialModel | Small or membrane particle | Default | the default start does the same for one map |
| Refine3D | Standard | Default | it set nothing |
| Refine3D | Membrane, finer local search (experimental) | Membrane or flexible | mixed in one run: CB1 +0.011, HCN1 -0.010, at 1.5-2.7x the time |
| LocalRefine | Standard | Default | it set nothing |
| LocalRefine | Symmetry-expanded copies | Default | C1, the value it set, is the default |
| CtfRefine | Defocus and optics | Default | it set nothing |
| CtfRefine | Fit everything | Fit every measured term | per-particle astigmatism (refused on both measured sets) and the per-micrograph B-factor (one set gained, one lost) taken out |
| Polish | Standard | Default | it set nothing |
| Sharpen | Automatic | Default | it set nothing |
| MaskCreate | Automatic | Default | it set nothing |
| TomoPick | Template matching (fine, cascade) | Default | every value it set is the default |
