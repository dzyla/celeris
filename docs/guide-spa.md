# Single-particle cryo-EM: a step-by-step guide

This guide describes single-particle processing in the Celeris dashboard, from movies to a refined and sharpened map.
For each job it gives its place in the processing order, what to inspect on its page before continuing, the principal
settings, and remedies for common failures. Settings are named as in the job forms, followed by the
parameter name in `code style`, which is also the name used by the Python API and the MCP server. Measured values
come mainly from beta-galactosidase (beta-gal, EMPIAR-10204, the RELION tutorial data), INX-6 (EMPIAR-10291, a C8
membrane protein) and HCN1 (EMPIAR-10081), with T20S (EMPIAR-10025) and CB1-Gi (EMPIAR-10288) in some comparisons. The
particle counts of one data set differ between sections (for beta-gal 4,452, 4,604 or 5,143), because each
measurement used its own selection, CTF refinement and polishing; each count is stated with its result.

This guide says what to do and what to check. How each computation works, with its equations, is in the wiki: each
section links its page, and the [wiki index](/docs/wiki/index) lists them all. A new user should first work through the
[tutorial](guide-tutorial.md) and read [where the default route fails](#where-the-default-route-fails).

Abbreviations used throughout: CTF, contrast transfer function ([wiki](/docs/wiki/ctf)); FSC, Fourier shell correlation
([wiki](/docs/wiki/fsc)); cFAR, conical FSC area ratio; SNR, signal-to-noise ratio; SCF, sampling compensation factor.

See also: [negative stain](guide-negative-stain.md), [helical filaments](guide-helical.md),
[tomography / sub-tomogram averaging](guide-sta.md), [jobs shared by every pipeline](guide-shared.md) (masks,
sharpening, presets, export, compute).

## The route at a glance

The built-in presets follow this order of jobs:

1. **Import movies** → **Motion correction & CTF** → **Curate micrographs**. Keep the micrographs whose CTF fit
   resolution is better than 6 Å.
2. **Pick particles** with a blob, templates, a learned picker or template matching.
3. **Extract particles** binned to a 64 px box → **2D classification** → **Select classes**. Repeat until no junk
   class remains.
4. **Ab initio 3D**, followed by **3D classification** to assess heterogeneity (and a **Multi-model refinement** for
   cleaning).
5. **Extract** again at a Nyquist limit of ~4–5 Å, re-centred on the alignments, for fast cleaning in 3D.
6. **Extract** again at a Nyquist limit of ~2 Å → **3D refinement** → **CTF refinement** → **Particle polishing** →
   3D refinement with the high-resolution settings, local refinement, and local regularisation of the references.
7. **Sharpen** / **Density modification** / local resolution, then validation.

Each step is a job in the queue, and a job starts when its inputs have finished. The whole chain can therefore be
queued in advance (*Then: …* on a running job, or ⋯ → *Schedule a job after this…*). On a finished job, *Next*
proposes the usual following step with its inputs already filled in.

### Movies to a map without a class choice: two workflows

*New job* → *Workflows* → *Movies to a sieve, unattended* queues the route from movies to sieved particles with no 2D
class chosen by anyone: **Import movies**, **Motion correction & CTF**, **Pick particles (automatic)** (blob),
**Extract particles**, **2D classification** (50 classes, for inspection only), **Ab initio 3D** from every particle
the 2D classification classified, **3D refinement** and **Particle sieve**. Every setting is its job's default except
what the workflow asks for: the movies (`movies`), the pixel size (`apix`), voltage (`kv`), spherical aberration
(`cs_mm`), total dose (`dose_total`), the gain reference (`gain`), the binning of super-resolution movies (`bin`), the
particle diameter (`diameter_a`) and the symmetry (`sym`), which is never applied unless the user states it. Typed on one of the jobs that ask
for it, the symmetry fills the others while they are empty; a symmetry left empty is C1, as in each job's form.

Which particles the sieve keeps is known only when it has run, so a job that takes them cannot be queued with the
others. When the sieve has finished, its page offers *Workflow: Sieved particles to a sharpened map* as the *Next* step:
one click opens that workflow with the sieve and its symmetry filled in, and *Queue 2 jobs* queues a second **3D
refinement** of the kept particles from their poses and **Sharpen and local resolution**. The same workflow is listed
under *New job* → *Workflows* for any finished sieve.

The first refinement takes every particle the 2D classification classified (the extracted particles), never only the
at most `max_particles`
that the ab initio job drew, and starts from the ab initio map with no poses: every particle first searches all
orientations from the map at the start resolution, as any refinement from a map alone does. The start resolution is
the particle diameter divided by `search_res_elements` (10 by default; kept within 8-30 Å) when the ab initio job
reports a resolution at least 1.5 times finer than that, and 30 Å otherwise; `res_start_a`, when set, replaces both.
This is a deliberate choice and differs from
the measured route below, in which the first refinement went on from the ab initio job's particles and poses; it has
not been measured on these data sets. On a crowded set, a restart of every particle from a 30 Å map once diverged in
a live session ([Live mode](#live-mode)), so check the first refinement's map on such data.

The route was measured on five public data sets, one run each on one GPU (RTX A5000), with only the inputs above
given. Map-model FSC 0.5 against the deposited model, read from the 20 Å shell inward, with the job's own resolution
(corrected masked FSC 0.143) in brackets:

| data set | movies | symmetry | particles in the final map | map-model FSC 0.5 | the same route without the sieve |
| --- | --- | --- | --- | --- | --- |
| beta-gal, EMPIAR-10204 (RELION tutorial subset) | 24 | D2 | 4,770 | 2.98 Å (2.99 Å) | 2.98 Å |
| T20S proteasome, EMPIAR-10025 (tutorial subset) | 20 | D7 | 7,872 | 2.96 Å (2.94 Å) | 2.97 Å |
| 80S ribosome, EMPIAR-10028 | 100 | C1 | 11,696 | 4.10 Å (3.92 Å) | 4.10 Å |
| integrin with two Fabs, EMPIAR-10345 | 100 | C1 | 15,042 | 6.23 Å (6.15 Å) | 7.86 Å |
| CALHM1 in detergent, EMPIAR-10444 | 100 | C8 | 79,802 | 7.60 Å (3.32 Å) | 7.66 Å |

The fold agreed with the deposited map on all five. On EMPIAR-10444 every route tried, and the deposited particles at
their deposited poses, agree with the model only to about twice the reported resolution; **3D refinement** warns that
the directional resolutions differ widely there. From movies to the sharpened map took about 18, 19, 45, 26 and 68
minutes. These are single runs: the run-to-run spread was not measured, and the gain of the sieve on EMPIAR-10345 rests
on one run. Read [where the default route fails](#where-the-default-route-fails) and look at the picks, the 2D classes
and the map before trusting the result.

## Where the default route fails

A gold-standard resolution measures how well two half maps agree, not whether the map is right. The default route was
run from movies on seven public single-particle data sets: 100 movies each, the particle diameter and the symmetry
given as a user would give them, the 2D classes chosen by the automatic rule of a Live session (10 Å; relaxed to 15 Å
for the ribosome, EMPIAR-10028, where too few classes passed), and every other setting at its default. Each refined map was compared with the deposited atomic model. A map counted as correct when its
map-model FSC 0.5 was finer than 12 Å and within twice its reported resolution. Four of the seven were correct at the
first try: the T20S proteasome (EMPIAR-10025), apoferritin (EMPIAR-10216), the Plasmodium falciparum 80S ribosome
(EMPIAR-10028) and influenza haemagglutinin on tilted grids (EMPIAR-10097). Three were not, for three different
reasons.

- *Over-picking on difficult micrographs.* The automatic blob picker is generous by design and leaves the cleaning
  to 2D classification. Scored against the authors' deposited particles, its kept picks were 10 % deposited
  particles on CALHM1 in detergent (EMPIAR-10444), 12 % on the CGRP receptor in detergent (EMPIAR-10671) and 29 % on
  an integrin with two Fabs (EMPIAR-10345), at a recall of 89-99 %. The deposited sets are the authors' final
  selections, so these shares are lower bounds; the other picks lie mostly on empty ice between particles or beside a
  particle. After one round of 2D classification, 29-43 % of the particles of these three data sets were in classes
  of the protein. Check the picks on a few micrographs before extracting ([Pick particles](#pick-particles)), and
  read the 2D classes: when most classes show empty ice or noise, the picks, not the classification, need attention.
  An automatic selection of 2D classes that keeps less than 10 % of the classified particles warns that the picks
  are probably mostly not the particle and names another picker to try.
- *A selection of one family of views.* On the integrin (EMPIAR-10345) the automatic selection kept three classes,
  6.4 % of the particles, all of one family of views. Ab initio 3D from them gave a wrong map in five of five runs
  (map-model FSC 0.5 at 31-34 Å for a reported 9-11 Å). Six centred classes chosen by eye gave the right map in one
  of two runs (map-model FSC 0.5 7.1 Å) and a wrong one in the other (22.9 Å). Keep
  classes of several different views ([2D classification](#2d-classification-until-clean)). The refinement warns
  "narrow range of views: the map may be wrong" when fewer than 15 % of the viewing directions are occupied and the
  busiest 10 % hold more than 90 % of the particles.
- *Wrong first maps of small membrane proteins.* On CALHM1, a C8 channel in detergent seen mostly from the top
  (EMPIAR-10444), the ab initio map without the symmetry fallback described in
  [Ab initio 3D](#ab-initio-3d) was wrong in five of five runs: the refinements reported 3.4-3.6 Å but agreed with the model only to 21-22 Å. With
  the fallback (on by default) the fold was right in three of three runs, yet the map-model FSC 0.5 was 6.7-7.6 Å
  for a reported 3.3 Å. On the CGRP receptor (EMPIAR-10671, C1) every refinement scored from the ab initio variants
  tried agreed with the model only to 13.6-18.3 Å, while the reported resolution was 7.5-12 Å; a refinement started
  from a map of the deposited poses reached 8.1 Å. The refinement of CALHM1 warns that its directional resolutions
  differ by more than 2.5 times; the CGRP receptor's map gives no wrong-map warning (only warnings about a tight mask
  and the mask correction).

In all three the half-set record reads "Half sets kept apart, not a test of the map" and the check of the map against the 2D classes passed:
neither shows a wrong map. What to check, in order:

1. The picks on several micrographs, and the share of particles in 2D classes that show the protein.
2. The views in the classes you keep, and the angular distribution and directional FSC of the refinement.
3. The map itself: for a membrane protein, transmembrane helices inside the micelle, not only the micelle; for a
   symmetric particle, the symmetry visible in the map, not only imposed on it.
4. An independent reference. A map (deposited, or from another program) is compared with **Import a map** and
   **Map tools** (operation *Align onto a reference*, which also tries the other hand), as the
   [tutorial](guide-tutorial.md#sharpen-and-check) shows. An atomic model (deposited, of a homologue, or predicted) is
   placed with **Fit model into map** (a global search over orientations and both hands when it is not yet in the
   map's frame) and then compared with **Map vs model validation**; **Map from model** makes a map of it for the map
   route. A map-model FSC 0.5 much coarser than the reported resolution puts the map in question when the reference
   is suitable: the same protein or a close homologue, in the same conformation, docked in both hands.
5. A second ab initio run with another `seed`, or with `start` classes. Align the two maps onto each other, trying
   both hands (**Map tools**, *Align onto a reference*): a first map's hand is arbitrary, so only maps that still
   differ after this alignment mean that at least one of them is wrong.

## Start a project

```
celeris-web --project /data/myproject --port 8765
```

The dashboard opens at /project. **New job** lists the job types by stage; a greyed-out type requires an earlier job. Each job form with presets begins with a row of preset cards ([presets](guide-shared.md#presets)). Choosing a
preset fills in the form and highlights the settings it changed, and *· set this* marks the settings that the user
must supply. The *Guide* link beside a form's title opens the corresponding section of these guides.

## Import movies

**Import movies** (`Import`). *Movies* is either a folder, in which case every .tif / .tiff / .mrc / .mrcs / .eer file
in it and its subfolders is imported, or a pattern such as `/data/session1/**/*.tif`. No files are copied. Gain
references, defect files and similar files are recognised by name and skipped.

*Beam-tilt groups* (`beam_tilt_groups`) record which movies share a beam tilt. In multi-shot collection (EPU's
aberration-free image shift, SerialEM multi-hole) each shot position has its own small beam tilt. **CTF refinement**
fits one beam tilt per group, and exports write the groups as optics groups. The automatic setting uses the first
available of the following sources:

1. the groups of a RELION file, if one is given;
2. EPU file names: the third number of `FoilHole_<hole>_Data_<a>_<b>`, the rule of the EPU_beamtiltclasses script
   (on one session of 8,800 movies it gave 8 classes of 1,100 movies);
3. clusters of the beam shifts recorded in the EPU .xml or SerialEM .mdoc files beside the movies
   (`n_beam_tilt_groups` fixes the number of clusters);
4. otherwise, a single group.

To use RELION's own beam-tilt classes, give its movies.star, micrographs.star or particles.star as `optics_star`. Its
optics groups (or the older beam-tilt classes) are matched to the movies by file name, and a beam tilt that RELION
fitted there is used as the starting value of the CTF refinement's fit. The Import page shows the beam-shift positions
coloured by group and the number of movies per group.

The groups can also be assigned later on the beam-tilt card of the Import page, for example to apply another rule.
CTF refinements and exports made afterwards use them. Without
any groups, CTF refinement reads EPU file names itself before it tries the beam shifts.

### Import micrographs instead of movies

**Import micrographs** (`ImportMicrographs`) imports motion-corrected micrographs (.mrc / .mrcs, or single-image .tif)
without their movies, for instance when the movies are no longer available or were processed in cryoSPARC or RELION.
*Micrographs* is a folder or a pattern, as for movies. *CTF* (`ctf`) has four options:

- fit (default): the CTF is fitted here per micrograph, with local defocus, as in **Motion correction & CTF** (GPU);
- cryosparc: the CTF is read from a cryoSPARC exposures file (`ctf_file`: the .cs or .csg of a Patch CTF, CTFFIND or
  Curate Exposures job);
- relion: the CTF is read from a RELION micrographs_ctf.star;
- none: for negative stain.

Micrographs in a CTF file are matched to the image files by name: first the identical name, then the name without
cryoSPARC's leading number and without a motion-correction suffix such as _patch_aligned_doseweighted. If *Micrographs*
is left empty, the job imports the files named in the CTF file (set `project_dir` when its relative paths start above
it). Voltage, Cs, amplitude contrast and pixel size are taken from the CTF file when it contains them, and a phase-plate
phase shift is kept for every particle. The files are read in place (`copy_micrographs` copies them; TIFF images are
always written as MRC). RELION and the CTFFIND it runs read a TIFF image with its rows in reverse order (the image is
mirrored top to bottom relative to the order of rows in the file), so with a RELION CTF file a TIFF image is written
mirrored in the same way: its defocus angle then applies, and **Export picks** gives RELION coordinates of the image it
reads. The same micrograph saved as .mrc and as .tif gave CTFFIND angles of -51.8° and +51.0° (defocus within 2 Å),
and RELION's particles extracted from the .tif matched the mirrored image. With the other CTF options the rows are kept
in file order. Movies, truncated or unreadable files, and files already in the project are excluded and
listed on the page. On the 24 beta-gal micrographs of the RELION 5 tutorial, the CTF fitted here agreed with CTFFIND's
mean defocus to 8 Å (median; at most 44 Å) and with cryoSPARC's Patch CTF to 7 Å (at most 19 Å). Importing with
cryoSPARC's CTF took 7 s.
CryoSPARC (Structura Biotechnology) was run under its academic licence for the comparisons reported here.

The job creates an Import job and a Motion correction & CTF job for these micrographs, and its page is the micrograph
panel of that job (power spectra, CTF fits, limits). Picking, curation, extraction, CTF refinement and exports accept
these micrographs in the same way as micrographs from movies. Polishing requires movies, so **Particle polishing** and
the polishing step of **Refinement rounds** refuse such particles when the job is created. To extract the picks in
cryoSPARC or RELION instead, use **Export picks** (`ExportPicks`; see
[export to RELION and cryoSPARC](guide-shared.md#export-to-relion-and-cryosparc)).

## Motion correction and CTF

**Motion correction & CTF** (`MotionCtf`) aligns the frames of each movie, sums them with dose weighting, fits the CTF of
the summed micrograph, and measures how the defocus changes across it (`patch_ctf`; the particles take their local
defocus when the ice is clearly tilted). The wiki pages
[Motion correction and CTF](/docs/wiki/motionctf) and [the CTF](/docs/wiki/ctf) explain the models. The basic settings:

| setting | | notes |
| --- | --- | --- |
| Pixel size | `apix` | the pixel size of the movie. For super-resolution movies, the super-resolution pixel size, with preset **Super-resolution movies (bin 2)** |
| Total dose | `dose_total` | e⁻/Å² summed over all frames |
| Gain reference | `gain` | its orientation is chosen on part of the first movie's frames, including inverted gains and gains at half or twice the size, and the gain is applied only if it clearly lowers the fixed detector pattern of the other frames; otherwise it is left out (orientation *unmatched*), and the run log, summary and gain card say so (wrong file, or movies already gain-corrected) |
| Voltage, Cs | `kv`, `cs_mm` | default 300 kV / 2.7 mm |

Presets: **Super-resolution movies (bin 2)**; **Match RELION (TIFF, flip y)** when picks or the hand must match a
RELION project of the same TIFF movies; **No usable gain reference (estimate from the movies)** when there is no gain
file or the gain card reports one that matches no orientation (on 12 data sets of K2, K3 and Falcon 4 movies the
estimate matched the reference gain's map on 11; records/benchmarks/gain-estimate.md). A tilted stage needs no preset:
the default `patch_ctf` auto applies each micrograph's local-defocus plane from a 5° tilt. For lamellae, `sample_tilt` also measures
each micrograph's sample tilt (angle and axis) from its defocus plane, following CTFFIND5 (Elferich et al. 2024), and
an upper bound on the sample's thickness from where its Thon rings fade: the sample is at most that thick (see the wiki
page [Motion correction and CTF](/docs/wiki/motionctf)). For EER movies, `eer_grouping` sets
the number of hardware frames per fraction (default 40).

New MotionCtf jobs use `phase_shift` *auto*. A fit requires explicit phase-plate use in the movie's
EPU XML or SerialEM MDOC, or a positive `rlnPhaseShift` in RELION STAR or `ctf/phase_shift_rad` in
cryoSPARC CS. For a table beside the movie, use the movie stem or full filename followed by `.star`
or `.cs`. A named row must match the movie filename. An unnamed table must contain a single row.
If both tables supply a shift, the values must agree after conversion to degrees; a table without a phase column or
without a row for the movie states nothing.
Comments, names, parked positions and an enable flag alone do not count. Missing, malformed or
conflicting evidence leaves the phase at zero: Celeris does not infer a phase plate from the micrographs, the user
states it. The Stats JSON field `"phase_shift_source"` identifies
the source or conflict. An import with a supplied CTF keeps its measured values.
Choose *fit* for known phase-plate data with incomplete
metadata. A phase-plate suggestion after a failed fit leaves the shift at zero. Older jobs retain their stored choice,
with zero shift when no choice was stored.

A Volta plate's phase shift can drift from 30° to 120° during a session. MotionCtf fits the shift together
with defocus and astigmatism. The search runs from `phase_min_deg` to `phase_max_deg` (default 0–180°).
Both bounds must lie within 0–180° because adding 180° gives the same Thon rings with opposite contrast.
A phase fit whose rings hold in fewer than six windows against decoys (close to focus) is fitted again with the band
extended to 3 Å or 2.2 pixels, whichever is coarser (whatever the band's set end; no second fit when that is not finer
than the band's end), and replaced when that fit holds more windows and passes every check; the micrograph's CTF plot
names the band end.
A fit within 10° of 0° or 180° triggers a warning and a fresh zero-shift fit. This includes the
endpoints of the margin, even for a narrower search.
The micrograph panel plots the shift and accepts limits in degrees. Extract gives every particle its
micrograph's `phase_shift` for 2D and 3D jobs and CTF refinement. Export writes `rlnPhaseShift` in degrees
or `ctf/phase_shift_rad` in radians.

Ignoring the shift displaces the predicted rings by a fraction of a period. On 40
simulated micrographs (0.3-1.5 µm defocus, shifts of 0-120°, Cs 0.01 and 2.7 mm) none failed, the defocus came out
within 22 Å and the phase within 2.3°. With the shift fixed at zero, 23 of the 32 with a shift failed and the other 9 were
280-1,130 Å off. A job with phase fitting off whose CTF fits fail where a phase shift would fit
them says so in its summary and suggests a CTF refit with `phase_plate` *fit*. The fit takes longer: on an RTX PRO
4000, 1.2 s per simulated micrograph and 3.2 s per EMPIAR-10269 micrograph (median), against 0.1-0.5 s without it. On
the 235 Volta phase-plate micrographs of EMPIAR-10269, 17 fits failed and the fits that held reached 3.60 Å (median;
the wiki page [Phase contrast](/docs/wiki/phase-contrast) compares them with CTFFIND and the deposited values). A fit
that runs into the end of a range narrower than 180° is marked failed, and the full 0-180° range folds a step past 180°
back to 0°: a fit held at 180° would pass with the CTF's sign flipped (inverted contrast after correction); without the
fold, 10 of the fits that held sat at 180°. Without a phase shift (RTX 5090), 126 fits failed at amplitude contrast
0.7 and 80 at 0.95, and the fits that held reached 5.27 Å.

When the movies are on a spinning hard disk, the job reads them one at a time, each file whole, and the decoding
processes work on the data in memory (`movie_read`, default automatic). On a single hard disk with 227 MB TIFF movies
this raised the reading rate from about 150 to about 210 MB/s; the micrographs are identical. On SSD, NVMe and network
storage every decoding process reads its own movie.

For thousands of movies, assign several GPUs to the job (`gpus`: *All free GPUs*, or GPU numbers). Each GPU processes
the next available movie, and Pick and Extract jobs queued with it distribute the movies in the same way. On 192
beta-gal movies, motion correction, CTF estimation, picking and extraction took 6.1 min on one GPU, 3.7 min on two and
2.5 min on four, and produced the same micrographs, picks and particles as on one GPU.

### Reading the micrograph panel

What a good session looks like: CTF fits that reach 3-5 Å on most micrographs (the median of the 24 beta-gal tutorial
micrographs was 3.35 Å), a defocus within the range that was set at the microscope, and a steady ice thickness. A
large drift is not bad in itself when it was corrected; the CTF fit resolution shows whether it cost resolution. A
fit that stays at the coarse end of the fit band (30 Å by default) found no Thon rings: an empty hole, thick ice,
carbon or a failed exposure.

The micrograph panel of the job page shows each micrograph, its power spectrum with the CTF fit, the motion track and
the local defocus. One bar above the micrograph holds ‹ ›, its number and name, the star and **Tools**; **Tools** opens
one panel with every control of the micrograph, in groups: *Display* (low-pass filter, contrast, grey levels, the
denoised picture, the spectrum view, the scale bar), *Picks* (the picks drawn, their colour, the threshold and the regions on picking
pages), *Measure*, *Star & tags* and *Save*. Whether the panel is open and its last group are remembered.
The grey levels are set from the main population of the micrograph (the ice), so carbon, contamination and the
hole's edge do not take up the range: *Levels* *Auto* (default) spans the median plus or minus 2.6 robust standard
deviations of the picture, *Range* the 0.5 - 99.5 % percentiles of all of it; *Flatten* (default on) removes the slow
background (ice thickness gradients, the edge of a hole) over about 400 Å or 2.5 particle diameters; *Invert* swaps
black and white; the small histogram beside them shows the picture's grey values, and its two handles set the black
and white points (double-click resets them). Contamination therefore shows as black and the particles in the ice have
more contrast than with *Range*. The same choice applies on every page that shows
micrographs (Curate, Pick by hand, Review picks, Pick filaments by hand, Template matching, Starred micrographs, the
tilt series of tomography jobs) and to *Save image* at full size. Inspect the
CTF fit resolution, defocus, astigmatism, ice thickness and drift across the micrographs. An unreadable movie is
skipped. The spectrum is shown zoomed to 1.25 times the fit resolution, with sharp peaks replaced by their ring's
median so that the Thon rings set the contrast; *Spectrum: whole, to Nyquist* (Display) shows the whole spectrum with
nothing masked, so reflections of a graphene or graphene-oxide support (2.13 and 1.23 Å), crystalline ice and detector
artefacts become visible, with dashed circles at 3.7 Å (ice) and at the graphene spacings that lie inside Nyquist.

The job also maps each micrograph's regions (ice, support film, thick ice or carbon, edges, contamination) once and
keeps the map (`junk_mask` auto; off on negative stain): the panel plots the ice area per micrograph, picking's region
filter and Extract's junk columns use the same map instead of making it again. *Keep the map and mask the CTF fit*
(`junk_mask` on) also leaves carbon, edges and contamination out of the CTF fit and the ice measures. It is not the
default: on 1,731 micrographs with carbon in view the fitted defocus came no closer to CTF refinement's (median error
154 vs 163 Å on micrographs with 20-50 % outside the ice) and the fit resolution was coarser (6.1 vs 6.3 Å), because
the carbon's Thon rings sit at nearly the particles' defocus and fewer tiles make a noisier spectrum.

Under "Every micrograph", each statistic is plotted against the micrograph number, with its histogram beside it. The
charts are arranged in as many columns as the page width allows; when they need more height than the card has
(at most 540 px, less in a short window), the card scrolls on its own, so the micrograph stays on the screen. A click
on the heading folds the section, and the page keeps that choice.

- *Limits.* Every plotted statistic can be given a limit. CTF fit, defocus, astigmatism and ice are in the row; CTF fit
  score, drift, local motion, ice tilt and water ring are added through "+ limit". Limits are drawn as dashed lines,
  and micrographs outside them are shown in orange. "N of M outside" shows on hover how many micrographs each limit
  excludes. Three values are flagged by default instead of limited: an astigmatism over 2,000 Å, a defocus under
  3,000 Å, and a CTF fit between 8 Å and the 10 Å limit. Such micrographs are kept and counted ("N flagged, kept"),
  because leaving them out was not shown to help the map, and on EMPIAR-10031 leaving out the astigmatic ones made it
  worse (wiki page of **Curate micrographs**, *Flags*). A limit typed for the statistic leaves them out (for the CTF
  fit, a limit of 8 Å or less). A micrograph whose CTF fit failed (no Thon rings agree, or the defocus is at a bound of
  the search) is left out as "CTF fit failed", not flagged, also with CTF flip (where it is not phase-flipped either);
  the review page, the Curate summary and the Live gate's card give the reason each fit failed.
- *Selection.* Drag a box or a lasso on a plot, or drag across a histogram, to select micrographs. They are highlighted
  on every plot and the first one opens. A selection can be turned into that plot's limits ("Use as … limits"), or its
  micrographs can be excluded or kept by hand regardless of the limits (shown as a cross or a diamond on the plots).
  Click a point to open that micrograph. Double-click a plot to clear the selection.
- *Storage.* Limits and manual choices are saved with the job, and the Live session's Motion stage shows the same
  values. A dot beside each limit indicates the source of its value: typed or selected here, the newest Curate job of
  these micrographs, another Motion correction job, or a Curate job's default. When the Live session's micrograph gate
  follows this panel, the row says so, and a saved change applies at once to every micrograph that has not been picked
  yet.
- *Tilted micrographs.* On a tilted specimen the defocus changes across the micrograph, and the Thon rings of the whole
  image fade where that change shifts them by half a ring: a global CTF fit cannot reach finer than sqrt(λ Δz), with λ
  the electron wavelength and Δz the defocus range across the micrograph from its local-defocus plane. The CTF fit limit
  of such a micrograph is therefore at least 1.3 times that value, and a fit within it is not flagged. On EMPIAR-10097
  (influenza hemagglutinin on 40° tilted grids, 100 micrographs at 300 kV) the fits were 8.7 - 10.9 Å; without this
  rule the 10 Å limit would leave out 45 of them; with it, 2 are left out and 1 is flagged.
- *Most micrographs outside.* When the limits leave out more than half of the micrographs, the Motion correction job's
  first warning says so and names the limits; an Extract job then warns first, and an Extract job left with no
  particles fails with a message that names the limit to change.
- "Review with these limits…" creates a Curate micrographs job with these limits and with the manual choices already
  included.

*Checks on each CTF fit.* A fit is marked as failed, and left out of the job's defocus statistics, when no Thon ring
agrees with it, when its defocus lies at a bound of the search range, or when two halves of the micrograph (a
checkerboard of tile blocks, each fitted alone) do not reproduce it: on a spectrum without rings the best of the
candidate CTFs still matches the noise. On 200 simulated noise-only micrographs 152 fits were marked as failed and
45 of the other 48 carried the warning below, against 1 of 57 correct fits marked on simulated micrographs with rings. A
fit with fewer than 2 Thon rings between
`ctf_res_lo_a` and `ctf_res_hi_a` (close to focus: below about 1,900 Å at 300 kV with the default band) is kept but
marked with a warning, because its defocus is not constrained: on TMV (EMPIAR-13339) all 14 such fits that CTF refinement
also measured were wrong, by 1,300 - 5,600 Å. The panel counts these micrographs; Curate's `min_ctf_rings` set to 2
leaves them out (the default, 0, keeps them).

### The gain reference

The gain reference is checked for defects when the job first reads it. Defects are pixels at 0 or not a number,
pixels more than 100 times above or below the gain's median, and
pixels whose gain differs from the mean of their 9 × 9 neighbourhood by more than 20 robust standard deviations of all
pixels and by more than a factor of 1.5. The pixels of the first two kinds are left out of the neighbourhood means, so a
run of extreme values along a row cannot hide its own pixels. Motion correction (and particle polishing) replaces these pixels in every frame, together
with the movie's own hot and dead pixels, as one defect mask. A clean gain has no such pixels, and its micrographs are
unchanged. The job writes the figure *Gain reference defects* (the gain with its defects marked, and the histogram of
the ratios with the threshold), and the counts are in its Numbers. It warns when more than 0.1 % of the pixels, or
whole rows or columns, are defects: such a gain usually belongs to another detector or session, or the file is damaged.
On real gains: the EMPIAR-10025 K2 gain had no defects, the RELION 3 beta-gal tutorial gain 7 and the EMPIAR-10288
gain 235 (0.002 %).

*Fixed-pattern check.* Every run also measures the detector's fixed pattern (the pixel-to-pixel differences in
sensitivity that repeat in every frame) in the movies it reads, at no extra reading cost. The raw frames are summed in
two interleaved halves; counting noise is independent between the halves, so the covariance of their relative
deviations from the local mean is the fixed pattern alone. It is measured at the micrographs' pixel size, with the gain
the job applies, in windows of 200 movies, so a long or Live session is checked throughout; the gain card of the job
page shows the numbers per window. The job warns when

- no gain was given and the movies carry a pattern of 4 % or more: they are probably not gain-corrected;
- the gain leaves 3 % or more of the movies' own pattern: a stale gain (another session) or the wrong one;
- the gain makes the pattern at least 1.25 times stronger than without it (and 3 % or more) and describes less than
  30 % of the movies' own pattern: wrong orientation, another detector's gain, or movies already gain-corrected;
- the gain describes the movies' pattern but carries a pattern of its own (the counting noise of a gain recorded
  with few counts) that adds 25 % or more to the noise variance of each micrograph.

As an example, the RELION 3 beta-gal tutorial movies (K2, counting) carry a 6.7 % pattern as read and 1.95 % with their
gain. The gain files that EPU writes beside K3 movies (`*_gain.tiff`, 8-bit images of twice the frame size) described
none of the patterns of the sessions tested, while a gain estimated from the movies did.

*No gain (quick run).* With `gain` set to *none* (the form's suggestion list, or the link under the field), the job
applies no gain, also when a gain file lies beside the movies, and runs neither the orientation search, nor the
fixed-pattern check, nor the gain defect report. Motion correction (with the movies' own hot and dead pixels replaced),
dose weighting and the CTF fit are unchanged, and a Polish job on these micrographs reads the movies without a gain as
well. The job's summary and gain card state that the gain was turned off, so that the missing fixed-pattern verdict is
not read as a corrected gain. The orientation search is the step this saves: it runs once per job and frame size, on
the first movie, at the frames' full size and in double precision. On one synthetic 40-frame 4096 × 4096 movie on four
CPU threads it took 165 s, against 43 s for the motion correction of that movie; the fixed-pattern check added 0.04 s
per movie and about 10 s per evaluation with a gain (8 evaluations per 200 movies). Intel Arc GPUs emulate double
precision (docs/intel-gpu-guide.md), and the search runs there. Micrographs made without a gain carry the detector's
fixed pattern: they serve a first look at the data, and a final map is made from a run with the gain.

*Gain estimated from the movies.* With `gain` set to *estimate* (the form's suggestion list, or the link under the
field), the job estimates the gain from the movies themselves before it processes them:

- Movies are sampled evenly over the session in acquisition order (time stamps in EPU file names, else file times,
  else import order): `gain_movies` (200) of them at any dose, all of them if there are fewer.
- Movies of different frame sizes (super-resolution, binning, EER upsampling) get a gain each.
- The sampled movies are summed in up to eight chunks in time order. The chunks' patterns are compared: when the
  correlation across a boundary falls below 0.9 of the correlation within its sides (and clearly so, by a jackknife
  over strips of the frame), the detector changed there (a re-gain or a detector change) and each segment gets its own
  gain; the boundary is placed movie by movie, and a movie between two sampled ones goes to the side its own frames
  match. The job warns and names the movies on either side.
- Per segment, the per-pixel sum is divided by its local mean (129 × 129 frame pixels: the beam's profile is not kept)
  and split into column means, row means and the pixel rest. Each part is weighted by how well it reproduces between
  two halves of the sample (a part that is mostly counting noise is weighted down), so an estimate from few movies is
  never worse than no gain in expectation. The gain is the inverse, scaled to a mean of 1; pixels without counts, the
  movies' hot and dead pixels and outliers of the estimate are defects (set to 0, replaced in every frame).
- The gains are written as MRC files in the job's maps folder (in the movies' own row order, so another job's `gain`
  can take the file), and the gain card lists the movies used, the pattern, the per-pixel noise of an unweighted
  estimate and the residual expected after weighting.
- `gain_base` names a gain reference to correct instead: the movies are multiplied by it first, and the gain used is
  it times the estimated correction. The gain card offers this (Estimate a correction…) when the check finds that a
  given gain leaves a pattern; it makes a new job and changes nothing in the current one.

The check then measures the estimated gain on the movies the estimate did not read (on the sampled movies it would be
biased: their own counting noise is part of the gain).

In a Live session the estimate is made once 20 movies have arrived (or, when the session ends with fewer, from those
there are), and made again from a fresh even sample whenever
the number of movies has doubled. A micrograph made with an earlier estimate is made again (with its picks and
particles in the same chain) only when its gain and the new one differ by 1 % rms or more at the micrographs' pixel
size; the others are kept. A run continued with new movies outside a Live session keeps the estimate it has.

### Refit the CTF only

**Refit CTF (keep motion correction)** (`RefitCtf`, under Movies & micrographs, or the Next suggestion on a finished
Motion correction & CTF page) fits the CTF of a finished Motion correction & CTF job's micrographs again with other
settings, without motion correction: no movie is read, and the micrographs are read where they are. The form starts
from the CTF settings the source job ran with (marked "as in" that job); change the ones to fit differently: the fit
band (`ctf_res_lo_a`, `ctf_res_hi_a`), the defocus search range (`defocus_min_a`, `defocus_max_a`), `kv`, `cs_mm`,
`amp_contrast`, the phase plate (`phase_plate`, `phase_min_deg`, `phase_max_deg`), the local defocus (`patch_ctf`,
`patch_ctf_grid`), `junk_mask`, `ctf` and the sample tilt (`sample_tilt`). The result is a Motion
correction & CTF job of its own, with the source's motion values (drift, local motion, frames) and the new CTF values,
ice measures and region maps; Curate micrographs, picking, Extract, CTF refinement and particle polishing take it as they take
the source. When the source job is still running, the refit can start beside it and fit each micrograph as soon as the
source has written it. Jobs that read the movies again (particle polishing, denoising) read a refit's movies with the motion and gain
settings the source holds when they read them (gain file, gain orientation, frame window, pixel size, binning, y
flip), so a refit made before the source ran, or before its settings were changed, reads the movies as the source
corrected them.

The source fitted the aligned sum without dose weighting, which is not kept; the refit fits the stored micrograph, the
dose-weighted sum. On 20 EMPIAR-10288 micrographs (0.86 Å/px, 40 frames, defocus 1.7-2.8 µm, RTX 5090) a refit with
the source's settings gave a mean defocus within 18 Å of the source's (median; 40 Å at most), a fit resolution of
3.49 Å against 3.50 Å, the same exposure, and a water-ring index 5 % lower (correlation 0.98 with the source's). It
took 0.45 s per micrograph, against 1.44 s per movie for the source's motion correction and fit. Compare ice values
within one job.

A source with phase shifts read from cryoSPARC or RELION (phase-plate data) can be refitted only with `phase_plate`
*fit* (the refit then fits each micrograph's shift itself), and a purged source must be rebuilt first. Micrographs of the source whose files were freed to save disk space are left out until they are
rebuilt.

## Curate micrographs

**Curate micrographs** (`Curate`; [wiki](/docs/wiki/curate)). Preset **CTF better than 6 Å** automatically keeps the micrographs whose CTF fit
reaches 6 Å (`max_ctf_fit_a` 6). Preset **CTF better than 6 Å, review** waits until the user has inspected the
micrographs, and the user's verdicts override the limits. The form also contains limits on defocus (`min_defocus_a`,
`max_defocus_a`; `min_defocus_a` 0 by default, which flags micrographs under 3,000 Å and keeps them), astigmatism
(`max_astigmatism_a`; 0 by default, which flags micrographs over 2,000 Å and keeps them), ice thickness (`min_ice_a`, `max_ice_a`), water ring (`max_ice_ring`), CTF fit score
(`min_ctf_score`), Thon rings in the fit band (`min_ctf_rings`; 2 leaves out the fits close to focus that Motion
correction & CTF warns about), ice tilt (`max_ctf_tilt_deg`), drift (`max_drift_a`) and local motion (`max_local_rms_a`). The motion
limits are off by default (`motion_outliers`), because motion that limits resolution is already reflected in the CTF
fit. The limits on the Motion correction page also create a Curate job, which contains every limit set there and
records the micrographs kept or excluded there as verdicts.

## Denoise micrographs for the eye

**Denoise micrographs / tomograms** (`Denoise`) on a Motion correction & CTF job (or a Curate / Starred job of it)
denoises every micrograph at 3 Å per pixel (`apix_a`) with a network trained by Noise2Noise on even and odd frame sums
(Bepler et al. 2020; [wiki](/docs/wiki/denoise)). By default (**Start from** scratch, `start`) it trains a new network
on the first 50 micrographs (`train_items` 0), 2 of them held out to measure the gain (`held_out`), for up to 300 s
(`time_s` 0; on an RTX PRO 4500 Blackwell it reaches its 20,000 steps after about 190 s). **Start from** general
instead fine-tunes the general network that comes with Celeris (trained on micrographs of seven public data sets:
EMPIAR-10204, 10025, 10288, 10673, 10031, 10146 and 10389) for 60 s on the same micrographs, keeping the fine-tuned
network only when it scores better on the held-out ones: much faster, but on some data sets (EMPIAR-10216, 10671) it
shows particles fainter than a network trained from scratch. Micrographs imported without movies have no even / odd
sums: the general network then denoises them as it is, after their noise is made white where another program's dose
weighting left it rising with frequency. The network also reads each micrograph's own Wiener-filtered image, which
follows its defocus and ice (`wiener_input`). Motion correction keeps the even / odd sums of its first 64 micrographs
for this (`keep_halves`, about 10-16 MB each at 2 Å); without them the job reads its training movies again. Started
beside a running Motion correction job, the queue starts it once 50 micrographs exist (or the job ends) and it then
denoises each new one; for a quicker first look during collection set `train_items` lower or **Start from** general.

- *Result.* The Denoise page is a micrograph viewer: the raw micrograph and the denoised one split by a divider that
  can be dragged, with the held-out gain in one line below. The micrograph panel of the Motion correction, Pick,
  Extract and Denoise pages offers *Raw*, *Denoised*, *Split* and *Side by side* (Tools, Display; the key D switches
  between raw and denoised); *Review picks* and *Pick by hand* offer a *Denoised* box (also D). Where no Denoise job
  of these micrographs exists yet, choosing *Denoised* makes two Denoise jobs: a quick pass labelled *quick*
  (**Start from** general, fine-tuned for 20 s on the first 4 micrographs), which shows denoised micrographs within
  about a minute and denoises them as they come until 50 exist, and the full job with the default settings (48
  micrographs from scratch, up to 5 minutes), which the queue starts once 50 micrographs exist or the motion
  correction ends with fewer; the full model's pictures replace the quick ones as it makes them. Beside a running
  motion correction each job holds a GPU from its start until the motion correction ends (the quick pass until 50
  micrographs exist), as any job that follows a running input does. The line beside the switch
  says which network a picture comes from and where the full model is; the micrograph on the screen is denoised first
  and appears by itself. Toggling again or reloading the page does not start a second pair of jobs (two
  dashboards switching the same micrographs at the same moment can make one extra job, which the line reports); when
  the full job failed, was stopped or was cleared, *Run again* on the line runs that job again.
  While no Denoise job has a picture of the micrograph on the screen and none is denoising these micrographs (the jobs
  are queued, waiting for a free GPU or for training micrographs, starting or training, or they ended before this
  micrograph existed), the dashboard denoises the micrograph on the screen and the next one on its own CPU with the
  general network as it is, in the background. On a 32-core workstation a micrograph of 4092 x 5760 pixels at 0.83 Å
  took about 3 s with 8 threads and 4-5 s with 4 threads, including reading and binning. The line says when a picture
  comes from the CPU, and a Denoise job's picture replaces it as soon as that job has made one. Only these two
  micrographs are denoised on the CPU, never the whole set; stepping on drops the requests for the micrographs left
  behind. *on the CPU* on the line asks for it also while a Denoise job is denoising. The CPU process uses at most 8
  threads (half the CPUs on smaller machines), runs at a lower priority and never uses a GPU. Micrographs coarser
  than 3 Å per pixel, without a pixel size, or whose file is gone (freed, cleared or purged) are not denoised on the
  CPU, and the line gives the reason; micrographs imported without movies are not whitened as a Denoise job whitens
  them. Without a Denoise job of these micrographs the *Denoised* box stays unticked and nothing is denoised. The CPU pictures are kept in the motion correction job's data
  folder as a dashboard cache, counted and cleared with the other caches.
  Denoise jobs made by hand take the settings given. The denoised picture
  lies on the same pixels as the raw one, so picks fall in the same places. The low-pass filter does not apply to the
  denoised picture.
- *Check.* The held-out figure shows a micrograph that was not trained on: its even half raw, low-passed and denoised,
  and the odd half. The summary gives the error against the truth as a fraction of a raw half's noise, estimated from
  the other half, and the same for the general network as it is. On micrographs it never saw of five data sets
  (EMPIAR-10204, 10025, 10288, 10673 and 10031) the general network as it is took a raw half's noise down by
  9.6 - 10.3 dB; the best Gaussian low-pass reached 8.9 - 9.8 dB on the same micrographs.
- *Use again.* **Trained network from** takes a finished Denoise job's network: nothing is trained, and **Denoise**
  (`apply`) new denoises only the micrographs that job has not.
- *Limits.* Denoised micrographs are for looking at and picking by eye. Particles are always cut from the micrographs
  themselves: Extract, reconstruction and refinement never read denoised images, and no particle job accepts a
  Denoise job as its input. **Pick particles (automatic)** can pick on the denoised copies (`pick_on` denoised, blob
  and template picking): only the positions come from the copies, placed on the raw micrographs, and Extract cuts the
  particles from the raw micrographs. The learned picker does not offer it: on beta-gal and T20S the blob picker and
  the general learned picker found the curated particles less reliably on denoised micrographs.

## Pick particles

The picking jobs (**Pick particles (automatic)**, **Pick by hand, then train**, **Learned picking**, **Learned filament
picking** and **High-resolution template matching**) accept a Curate job as their micrographs input, in which case only
the micrographs it kept are picked (`curate` in scripts). A **Starred micrographs** job works the same way.
Mark good micrographs with a star (☆ or S) on any micrograph page while the jobs run, then pick only those, for
example by hand to train a picker ([starred micrographs](guide-shared.md#starred-micrographs)).

What good picks look like: circles on particles, few on carbon, ice blobs or the edge of the hole, and a count per
micrograph that is steady across the session and somewhat larger than the number of particles you see. The automatic
pickers are generous on purpose, because 2D classification removes junk better than a threshold does; on difficult
data they can be far too generous ([where the default route fails](#where-the-default-route-fails)). Look at the
picks on five or ten micrographs, including the worst by CTF fit, before extracting. The
[picking wiki page](/docs/wiki/pick) explains the scores and the automatic threshold.

- **Pick particles (automatic)** (`Pick`) correlates the micrographs with a blob whose size is the particle's short
  dimension (`diameter_a`).
  - If the diameter is left at 0, the job waits until a diameter is measured on a micrograph on its page.
  - Templates (`templates`) can be the class averages of a Class2D or Select job, or the projections of a map job. The
    form shows them, and clicking a class average includes or excludes it (`template_classes`).
  - Preset **More picks (closer spacing)** sets the minimum distance between picks to 0.4 × the diameter. On T20S,
    recall was 97.2 % against 90.8 % with the default, at 1.6 times the number of picks. 2D classification removes the
    additional junk.
  - The blob shape (`blob_shape` auto: disk or ring) is chosen from the first 8 micrographs: the shape whose peaks
    stand most clearly above those of noise copies of the same micrographs. The job's settings name the chosen shape
    afterwards. Any of the six shapes can be set instead (a disk of 1.0, 0.8, 0.6 or 0.4 of the particle diameter, a
    ring of 0.75 or 0.5), which is worth trying when the picks sit beside the particles' centres or on parts of
    the particle: a disk much smaller than the particle finds its lobes. The threshold is set per
    micrograph by comparing its peaks with those of 8 phase-randomised copies of the same micrograph, drawn from a seed
    taken from the micrograph's name. With one copy drawn the same way for every micrograph, the number of picks moved
    by up to ±15 % with the draw (beta-galactosidase, EMPIAR-10204, 24 micrographs: 14.8 % half range over 20 draws);
    with 8 copies per micrograph it moved by at most 2.4 % on six benchmark sets. The 8 copies add 9 to 27 ms per
    micrograph (RTX PRO 6000 Blackwell Max-Q, micrographs binned to at most 4 Å per pixel), plus 0.6 to 1.8 s for the 8
    micrographs that vote on the shape. It is generous: expect more picks than particles. Two floors keep peaks of empty
    ice out: a candidate must reach a quantile of the copies' peaks (`noise_floor`, 0.3) and the threshold is at least a
    score of 1.75 (`min_score`). A threshold set by hand on the page replaces the automatic one. Blob picking is weakest
    on crowded micrographs, where picks fall between particles; templates or a learned picker do better there.
  - Blob picking cannot pick particles of about 50 kDa. On EMPIAR-10641 (streptavidin, 52 kDa, D2; 300 movies at
    0.4 Å/px), 0.017–0.034 of the blob picks lay on a deposited particle at every score threshold, and the share did
    not rise at the highest scores: the blob score does not separate such particles from ice and noise, and lowering
    or raising the threshold does not help. For particles this small, pick with templates (`templates`: class averages
    or projections of a map; `template_file`: class averages or a map from outside the project), with
    **High-resolution template matching**, or with **Learned picking** trained on good particles.
  - Each micrograph picked with the automatic blob is also compared with the first 4 of its phase-randomised copies. A
    micrograph with no candidate above the highest peak of every copy is counted in the key number *micrographs: picks
    not above noise* and in the job's warnings (plot *Picks above noise copies* to find them): its picks cannot be told
    from noise, as on an empty hole, carbon or a contaminated edge. The picks are kept. On pure noise the check flags
    about 80 % of micrographs; it flagged no micrograph of beta-gal (EMPIAR-10204), T20S (EMPIAR-10025) or EMPIAR-10005,
    -10017, -10081 and -10345. Look at the flagged micrographs and leave out the empty ones with **Curate
    micrographs** or **Review picks**.
  - Apply to all on the Pick page changes the threshold of the same job from its stored candidates without picking
    again. A running or Live Pick job applies the new threshold before its next micrograph and to the micrographs
    already processed; Undo restores the previous threshold. If an Extract job has already cut particles from the
    picks, the page asks whether to apply the threshold to this job (that Extract job keeps its particles, and
    micrographs extracted later use the new picks) or to create a new Pick job.
  - The region filter (`region_filter`, on; `region_min`) excludes picks on non-pickable areas: support film, thick
    ice, ice crystals and other contamination, edges, and the carbon beyond the edge of a hole. Tick *Show regions* on
    the page to display the region map and adjust the limit; a limit of 0 switches the filter off without picking
    again. Crystals, contamination and edges are recognised by a network trained on hand-drawn masks
    ([how it was trained and tested](https://github.com/dzyla/celeris/blob/main/docs/training.md#junk-network-junknetpt)). For a sample that adsorbs to the carbon
    film, tick `pick_on_carbon` (**Keep picks on carbon**).
  - Membranes (`membrane`, off): for proteins on membrane vesicles. The job traces the
    lipid bilayers in each micrograph (a two-line matched filter for the two head-group layers, `membrane_bilayer_a`
    apart, 37 Å by default; curves followed by orientation voting; threshold from phase-randomised copies of the
    micrograph; support film and edges of the region map are left out) and gives every pick its signed distance from
    the nearest membrane (negative inside a closed vesicle), the membrane's normal and the curve. trace only adds these
    columns; avoid drops picks on a membrane; outside / inside keep picks within `membrane_min_a` to `membrane_max_a`
    of a membrane (default half the bilayer plus a half to one particle diameter); along places candidates every
    `membrane_step_a` along each membrane at that distance instead of picking blobs. The traced membranes are saved
    per micrograph in the job's data folder. On simulated vesicles a closed membrane is traced as one curve and its
    radius within 8 Å. Every traced membrane is stored with its score, so which membranes count is a choice made after tracing:
    `membrane_threshold` (a membrane is kept when its highest bilayer score reaches this times the micrograph's automatic
    threshold; 1 by default, down to 0.5) and `membrane_min_length_a` (300 Å, down to 100 Å). On the finished job's page
    the Tools panel's *Membranes* group draws the kept membranes over the micrograph (teal where the curvature decides
    which side is outside, amber where it does not), their outward normals, the offset line (along) or the distance band
    (outside / inside), a line from every pick to its foot on the membrane, and, for the pick under the pointer, its
    signed distance in Å and its side. Its sliders (threshold, shortest membrane, offset, step, nearest / farthest
    distance, the side of undecided membranes, and the mode among trace / avoid / outside / inside) redraw the membranes
    and picks at once in the browser. *Apply to all micrographs* or *This micrograph only* then changes the same Pick
    job, as the score threshold does: its picks are made again from the stored membranes (no tracing again; seconds per
    micrograph on the CPU), *Undo* restores the previous values, a running job applies the change before its next
    micrograph, and when an Extract already used the picks the page asks first. Bilayer thickness and switching to or
    from along need a new Pick job. A ManualPick page shows the same membranes (from the newest Pick job with membranes
    on these micrographs) and every hand pick's signed distance, read only.
  - `blob_shape` log picks as RELION's LoG autopick does: a Laplacian of Gaussian over diameters from `diameter_a` to
    `diameter_max_a`, with scores in robust standard deviations (default threshold 2); `upper_threshold` removes very
    strong blobs. Compared with auto, it performed better on beta-gal and HCN1 and worse on the dense T20S and on small
    particles, so auto remains the default.
- **Learned picking** (`DeepPick`; [wiki](/docs/wiki/deeppick)), trained on your own 2D selection, matched or exceeded Topaz
  trained on the same picks on the held-out sets ([picking benchmark](https://github.com/dzyla/celeris/blob/main/docs/picking-benchmark.md)). The usual sequence is Pick, Extract, 2D
  classification and selection of the good classes, followed by Learned picking with that Select job as *Good
  particles* (`positives`). A new network is trained on these particles in 1–3 minutes, with the rejected classes as
  negative examples. On held-out data its recall was equal to or higher than that of Topaz trained on the same particles
  (beta-gal: 89 % of the true particles in good classes, against 73 %). Without good particles, the job runs the general model distributed
  with Celeris. It is sufficient for a first inspection but weaker on small particles (under ~120 Å). `start` general
  fine-tunes the general model instead of training a new network.
  - A trained network picks other micrographs without being trained again. In a new Learned picking job, set
    *Trained network from* (`network`) to the job that trained it and leave *Good particles* empty. The job picks with
    that network, its threshold (as last set on that job's page) and its particle diameter. A different diameter or
    particle contrast is refused, because the network was trained at one scale and contrast. The trained job's page
    suggests this job among its next steps.
  - *Retrain the picker from your 2D selection.* After a Learned picking job, extract its picks, classify them in 2D
    and select the good classes. The Select job's page (and the picker's page) then offers *Retrain picker from this
    selection*: a new Learned picking job with that Select job as *Good particles*. The kept classes are the positive
    examples and the rejected classes the negative ones; with *Keep earlier rejected classes* (`carry_negatives`, on)
    the classes rejected in the picker's earlier rounds remain negative examples as well, if they were picked on the
    same micrographs (a round on micrographs made again with another pixel size or y flip is left out, and the job's
    summary says so). Each round follows a selection
    you make; the classes are never selected automatically for it. On EMPIAR-10345, EMPIAR-10017, beta-gal and HCN1
    (200 particles to start from, the classes judged against the curated particles) one round raised the average
    precision by 0.012 to 0.143, mostly through the precision of the kept picks, at a recall lower by a few per cent.
    A second round did not add. `start` picker fine-tunes the previous network instead of training a new one: about
    twice as fast, but with a lower average precision.
  - *Training loss* (`loss`). auto uses the positive-unlabelled loss nnPU when 100 to 1000 good particles cover less
    than half of the particles on their micrographs, typically a few hand picks per micrograph; otherwise, for example
    with a 2D selection of every pick, the plain loss (`bce`). nnPU needs the number of particles per micrograph: give
    *Expected particles per micrograph* (`expected_per_micrograph`) if you know it, otherwise the job estimates it
    from a first network and trains a second. The estimate rests on the 10 % of good particles held back; its 95 % interval is in the job's summary, and a wide one is noted
    beside the loss.
  - A Learned picking job started beside a running Motion correction job (Start: beside its input) picks the
    micrographs as they are made and ends after that job; a stopped or failed one resumes as the same job, keeping the
    micrographs it has picked and its trained network.
- **Pick by hand, then train** (`ManualPick`): pick a few micrographs by hand. Templates are derived from these picks,
  the user checks the resulting suggestions, and every micrograph is then picked. Removing wrong suggestions is worth
  the time: they set the score threshold and teach the picker what is not a particle. Check a micrograph completely
  (remove the wrong suggestions and add the missed particles), since the threshold follows the proportion of both.
  The red zones on the micrograph are left out: dense regions, the carbon beyond a hole edge and the junk found by the
  pickers' junk network (*Junk found by the network*; switch it off for a sample that adsorbs to the carbon film).
- **High-resolution template matching** (`TemplateMatch`; [wiki](/docs/wiki/templatematch)) matches projections of a 3D map over all orientations and
  several defocus planes, and keeps picks at a z threshold set for ~1 false positive per micrograph or, as an option,
  at a false-discovery rate measured against decoys (below). Each pick has a 3D pose and a
  defocus. The job holds no particle images: its picks are extracted first (**Extract particles**), and
  **Reconstruct from poses** on that Extract job then uses the template-matching poses and each pick's defocus. Use
  `omit_sphere` for a baited reconstruction.
  Each pick also stores the search's statistics at its position - SNR (the best correlation over the noise level),
  the mean and spread of the correlation over the orientations there, a combined score -log10 p of z and SNR - and its
  micrograph's CTF fit and ice. The page's Filters (`rules`) keep only picks inside ranges of these values besides the
  threshold, on the same job and with Undo, e.g. `snr >= 6`, `log_p >= 8`, `search_mean >= 0`, `ice_a 0..800`; the
  picks can be coloured by any of them. Peaks beside a particle can reach the particles' z with a third of their SNR.
  Of two picks at the same position (closer than `ghost_xy_a`, 5 Å, in the image) and with the same pose (within
  `ghost_deg`, 30°, up to the template's symmetry) the weaker is dropped whatever their depths, and the job reports how
  many: in a simulation such pairs were one particle found a second time at another depth. Of two picks closer than
  `ghost_any_xy_a` (1 Å) the weaker is dropped whatever their poses and counted apart ("same position, any pose"): the
  aliases of a nearly symmetric particle searched without its symmetry, about 180° from the true pose. Two particles
  above each other at different poses and more than 1 Å apart in the image both stay.
  - Picks kept by a false-discovery rate (optional: `threshold_by` fdr with `decoy_share` above 0; the default keeps
    by z): the job also searches a phase-randomised copy of a share of its micrographs (`decoy_share` 0.25: a quarter;
    the same power spectrum, no particle) and keeps the candidates whose SNR lies above the cut at which the estimated
    false-discovery rate against those decoys reaches `fdr` (5 %). This adds about a quarter to the search time. The job page shows the decoys, the cut and the estimate,
    and its slider moves the rate on the same job, with Undo; Keep by z instead returns to the z threshold. On 30
    lamella images (EMPIAR-11544) FDR 5 % kept 13,549 picks against 10,751 for the z threshold and found 0.954 of the
    deposited peaks against 0.924, while about 300 of its 2,798 additional picks are deposited peaks; on the same images
    phase-randomised it kept none. The rate is measured against noise only: structured false picks - ice
    contamination, carbon edges, other molecules the template matches - are not counted, so it is not the share of
    real particles among the picks. On a small protein (2,439 micrographs) the picks at 5 % behaved as 40-47 %
    particles in tests with planted particles, about ten times more false picks than estimated; this is why z stays
    the default. While the job runs its micrographs are kept by z; the cut is applied when it ends. An Extract set to
    follow the running job, or a Live session, takes the picks as they are made, so such a job
    keeps them by z at its end, says so, and Keep by FDR then applies the cut on the finished job. A job with few
    picks may not reach the rate at all: even with no decoy at or above the cut it needs (micrographs / decoy
    micrographs) / `fdr` picks, 80 at the defaults or 20 for a single micrograph. It then keeps nothing and says so in
    its warnings; Keep by z instead, or a larger `fdr`, then applies on the same job. A job made with a z threshold
    (`threshold`) keeps by z. With `decoy_share` above 0 a job keeping by z also reports the rate of its z picks
    against the decoys.
  - Proteins on membrane vesicles (`membrane`, off): the job traces each micrograph's membranes (as the Pick job's
    `membrane` setting, `membrane_bilayer_a`) and searches only where and how such a protein can sit. With edge, the
    positions are a band `membrane_offset_a` ± `membrane_band_a` outward from membranes whose outside is known, and
    the template's +z axis stays within `membrane_cone_deg` of the membrane's outward normal; with face, the positions
    are over a vesicle (within `membrane_face_r` of its radius from its centre) and the axis within the same cone of
    the viewing direction, up or down; both does both. The template's map must therefore have +z pointing from the
    membrane to the protein. Each trial is scored against the mean and standard deviation of the whole orientation
    grid at that pixel, and the threshold is set for the searched pixels and trials only, so it is lower than the
    unconstrained one (by about 1.3 at 6 Å on a 1,024² synthetic micrograph), so weaker side views pass it. `mode`
    is not used. To scan stalk lengths, run one job per offset; doubling `membrane_band_a` raised
    the threshold by about 0.1.
- **Review picks** (`ReviewPicks`) is for manual inspection of the output of a picking job. Template-matching picks
  are not reviewed there, because a review by hand does not keep their poses and depths; their threshold and Filters
  are changed on the template-matching job's own page instead.
  - Layout: the micrograph is shown as large as the window allows, with the controls below it and the side panel
    beside it (below it on a narrow window).
  - Editing: click a pick to remove it, click its cross to restore it, and click empty space to add a pick. Shift-drag
    a box or use the eraser (E) to clear a region.
  - Navigation: Enter moves to the next micrograph not yet seen, X rejects a micrograph, and ← → step through the
    micrographs. The threshold has one slider for the current micrograph and one for all micrographs.
  - Viewing: hold Space to see the particle under its circle; H hides the picks until it is pressed again. The mouse
    wheel zooms and dragging pans (0: the whole micrograph; L: a magnifier beside the pointer).
  - **Display** sets the circles' line width, opacity and size (smaller circles separate crowded picks; clicks behave
    the same), a dark halo, centre dots and a legend of the marks. P or **Panel** hides the side panel to enlarge the
    micrograph, and **Finish review** then moves into the controls. ? lists the keyboard shortcuts.
  - **Details** shows the job's figures, log, settings and files. **Reopen to change the picks** reopens a finished
    review, provided no job has used it yet.

### Import particle locations from another program

**Import particle locations** (`ImportPicks`; [wiki](/docs/wiki/importpicks)) takes particle coordinates from another program and places them on the
project's own micrographs (`micrographs`: a Motion & CTF or Import micrographs job of the same session). No particle
image is read, so the files the other program extracted need not exist. The result is a set of picks like any picking
job's: **Extract particles**, **Review picks** and **Export picks** take it, and its page shows the picks on the
micrographs.

- Files (`files`): a cryoSPARC particles .cs or .csg (the .cs files it names beside it), a RELION particles .star,
  autopick.star or one coordinate .star per micrograph, crYOLO .cbox, EMAN .box, a Topaz .txt, or a table of x y with
  a micrograph-name column (or one file per micrograph, named after it). Several files, a folder or a pattern are
  accepted. Coordinates are pixels of the other program's micrographs, the box centre; EMAN and crYOLO boxes give their
  lower-left corner, and half the box is added.
- Names: the micrograph names on both sides are compared without folders and extensions, then without cryoSPARC's
  numeric prefix and the suffixes added by motion correction, extraction and pickers (_patch_aligned_doseweighted,
  _particles, _fractions, _DW, _autopick and others), then by the EPU name (FoilHole_..._Data_..._date_time), then by
  the longest name contained in the other. A name that fits two of the project's micrographs stops the job; a regular
  expression (`name_regex`) then selects the part of the name to compare. The summary lists how many names matched at
  each step and the first names left unmatched on each side; the full table is a file of the job.
- Scale: from the ratio of the micrograph shapes when the file gives them (cryoSPARC), else from the pixel sizes
  (`source_apix`); without either, the same pixel size as the project's is assumed, with a warning, and the job
  stops when the coordinates then reach beyond the micrographs. `scale` sets it directly (0.5 for coordinates on 2x
  super-resolution micrographs).
- Orientation: the coordinates are used as read unless `flip_y`, `flip_x` or `transpose` are set. The micrographs of
  TIFF movies written by RELION are the top-to-bottom mirror of the project's when Motion & CTF ran with `flip_y` off.
  The job checks the orientation on the micrographs (`check`): on the micrographs with the most picks it compares the
  low-pass contrast at the picks with that at every position of the micrograph, as a z-score, for the mapping as set
  and for its mirror images. When a mirror image fits clearly better, the job stops and names the setting to change
  (`check` warn writes the picks with a warning instead). The mean contrast around the picks also shows a systematic
  offset, which `offset_x_a` and `offset_y_a` correct.
- Picks whose centre lies outside the micrograph are dropped (`outside`), and of picks closer than `min_distance_a`
  (default half the particle diameter) the one with the higher score is kept. Scores in the file (cryoSPARC's NCC,
  RELION's figure of merit, crYOLO's confidence, Topaz's score) are kept as the picks' scores. `recenter` moves each
  pick by its alignment shift to the aligned centre.
- With *Preview first* (`preview`) the job stops after the matching and the check and waits: the match table and the
  check are on its page, settings can still be changed, and *Write the picks* writes them.

## Extract binned for 2D

**Extract particles** (`Extract`; [wiki](/docs/wiki/extract)), preset **64 px for 2D cleanup**. The raw box is chosen automatically to hold the
particle and its CTF-delocalised signal at the micrographs' defocus (the 90th percentile of the fitted micrographs, at
most 2 µm; 2 µm until 30 micrographs are fitted). It is Fourier-cropped to a saved box of 64 px, which keeps the
particles small and 2D classification fast. Box sizes are given in pixels: *Raw box* (`raw_box`, in micrograph pixels)
and *Saved box* (`box_px`). The particle size (`particle_a`, the longest dimension) defaults to 1.3 × the Pick job's
diameter. The form draws the box on an average of picked particles.

Each particle also gets two junk columns from the micrograph's region map (`junk_mask` auto; off on stain and
filaments): `junk_box`, the share of its box on carbon, edges or contamination, and `junk_dist_a`, the distance to the
nearest junk (at most 2000 Å). Filter on them in **Join, split or filter particles** (rules such as
"junk_box <= 0.2") or in the Live session's gate. Nothing is removed for you: particles next to junk are weaker on
average, but leaving them out has not been shown to improve a map.

*Subtract membranes* (`membrane_subtract`, off) subtracts the membranes' own image from the micrograph before the
particles are cut, so that the bilayer, much denser than a membrane protein, does not dominate their alignment. For
every ~400 Å of membrane the mean profile across it is measured (out to 50 Å from its middle, with its CTF fringes;
pixels more than 2.5 standard deviations from their bin's mean, such as proteins on the membrane, are left out) and
subtracted. It uses the Pick job's traced membranes (Pick `membrane`), otherwise it traces them. On a simulated vesicle
with noise the membrane's signal left in the subtracted band was under 10 % and the proteins on it kept their density
within 20 %.

To judge such a cut by eye, open the Extract job's page and choose a value under *Show* in the Particles card: the 12
particles with the lowest and the 12 with the highest value are shown side by side, each with its value. Clicking one
sets a cut at its value, and *Select by values* opens the values page with that range, where the number of particles
kept is shown before anything is saved.

### A movie job that was stopped

A Motion correction, Pick or Extract job (also Learned picking and Template matching) that was stopped or failed keeps
every micrograph, pick set and particle stack it completed. Two ways continue from there. *Resume* runs the same job
on the rest of its input. *Finalize with what is done…* in the job page's ⋯ menu marks it finished with what it has,
for example when the collection ended early or the remaining movies are not wanted: its incomplete last outputs are
dropped, its tables, summary and figures are written as at the end of a complete run, and the warning "finalized
partial: 37 of 60 movies" stays on its page. A Pick on a finalized Motion correction job picks those micrographs, an
Extract on a finalized Pick extracts them, and 2D classification on a finalized Extract runs on its particles.
Finalizing an Extract whose Pick and Motion correction jobs were stopped with it finalizes them first.

## 2D classification until clean

**2D classification** (`Class2D`; [wiki](/docs/wiki/class2d)) of the extracted particles, with the defaults
(K 50 at the particles' Nyquist; 57 s for 8,731 beta-gal particles). The gallery shows each class with its particle count and resolution. Create
a **Select classes** job from the gallery by clicking the good classes, then classify the kept particles again. Repeat
until no junk class remains.

Reading the gallery. A good class shows a sharp outline and internal detail (domains; secondary structure in the best
classes at a fine enough pixel), with a resolution that improves when the class holds more particles. Junk classes
are of a few recognisable kinds: a featureless blob or ring (empty ice, noise, or particles that do not align), a
bright or dark edge or a straight line (carbon, the edge of the hole, a detector artefact), a dense dark speck
(contamination, ice crystals), and a class that shows two or more particles side by side (crowded picks). Keep
classes of every view you see, including small classes of rare views: a view that is dropped here is missing from the
3D map, which is then stretched along that direction. A few doubtful classes do less harm than a lost view.

- **Clean classes (more classes, 3 repeats)**: K 100 with 3 random seeds, which gives each particle a probability of
  being good.
- **Large dataset (≥1M)**: K 50 on every free GPU. 1.23 million particles took 6.4 min.
- *Run while extraction is going* (`stream`) classifies the particles during extraction.
- **Select classes** waits for your choice by default (`mode` wait). `mode` auto chooses classes by resolution and
  contrast; its choice is a starting point, not a decision: check the kept and the rejected classes by eye before
  going on. When it keeps less than 10 % of the classified particles it warns that the picks are probably the
  problem. It does not work for negative stain.
- A **Select** of 2D classes also measures the particle size: within a minute of the selection, its classes are
  averaged again from the classified particles without the 2D mask (up to 2,000 particles per class, in a separate
  process on the CPU), and the summary reports how far their density reaches (*particle_size_a*). When that is larger
  than the Class2D's mask, the Select warns with the particle size to extract and classify with; when the particles
  fill the box, it says the size is a lower bound. On beta-gal it measured 166 Å.
- **Select particles by their values** (New job → 2D group) keeps particles by any numerical value, such as pick
  score, CTF fit, defocus, ice thickness or class probability, by ranges on histograms or by boxes and lassos drawn on
  2D plots of any two values (modes of variation, poses, defocus against pick score). See
  [the shared guide](guide-shared.md#select-by-values).

### Alignment search

The *Alignment search* section of the **2D classification** form (advanced settings) sets how far and how finely each
particle is aligned. The defaults suit particles picked near their centres.

- Shifts are searched locally: each iteration looks within `max_shift_a` (16 Å) of where the last iteration put the
  particle, in steps of the current alignment resolution divided by `trans_div` (4), with at most `max_trans_half` (4)
  steps either way: at the 30 Å start ±15 Å in steps of 7.5 Å (a 5 × 5 grid), at 10 Å ±10 Å in steps of 2.5 Å (a
  9 × 9 grid). The best shift is refined by up to one step more. `max_offset_a` (−1: a quarter of the mask diameter) caps the total distance from the pick. On a
  synthetic set with every particle 35 Å from the box centre (mask 180 Å), the defaults had moved the particles by a
  median of 26 Å after one iteration and 34 Å after two.
- `precenter_a` centres particles first: on its first visit each particle is centred within this distance on the
  round average of all classes before the local search (0: off; −1: 0.15 × the mask diameter). Use it, or a wider
  search (`max_shift_a` with more `max_trans_half` steps), when the picks sit well off the particles' centres. The
  time of an iteration grows with the grid's area, (2 × `max_trans_half` + 1)².
- `trans_far_a` (0: off; −1: 0.12 × the mask diameter, 30 Å for a 250 Å particle) adds a sparse ring of shifts,
  every second step beyond the local grid out to this distance.
  A particle has one offset, set by its best class, and every class is searched around it; a class that would fit the
  particle best somewhere else (two look-alike views centred on their own density, e.g. a three-armed and a two-armed
  one) is scored off its best shift, and the particle stays in the class it is in. The ring costs 1.5-2 times the
  iterations' time. The preset **Rare view vs look-alikes (wide shifts)** sets 10 classes and `trans_far_a` −1, for a sorting round on
  particles already narrowed to one view.
- Every in-plane angle is searched in each iteration. The step is `psi_factor` (1) × the alignment resolution / the
  mask diameter (in radians), kept between `psi_step_min` (2°) and `psi_step_max` (15°).
- Alignment goes no finer than each iteration's estimate of the classes' resolution plus `march_margin` Fourier shells
  (0: the estimate itself). With few particles per class the estimate stays coarse, and so does the alignment. More
  shells align finer at 2-5 times the GPU time, and can fit noise on weak data.
- `hard_pose` on counts each particle at its single best pose for each class, off weights it over all poses, auto (the
  default) turns it on from 20,000 particles; it is about twice as fast.
- The job log prints the search of its first and last iteration (shift range, grid, step, in-plane step, pose mode and
  the alignment resolution with what set it), e.g.
  `[search] it 1: shifts +-15.0 A around each particle's offset in 5 x 5 steps of 7.50 A`.

The standalone `celeris` command line sets the same values with `--max-shift`, `--max-offset`, `--psi-step` and
`--param KEY=VALUE`. Its `--speed` choice sets `psi_factor` and `trans_div` (balanced, its default: 1 and 4, as the **2D classification**
job; fast: 1.5 and 2.5; accurate, another name for balanced, is accepted and says so); a `--param`
value given with it replaces the preset's. The
job has no speed choice; it uses 1 and 4 unless these settings are changed.

### Starting classes

By default every class of a **2D classification** starts as the unaligned average of a random subset of the particles.
The *Starting classes* section of the form (advanced settings) starts the first classes from given images instead.

- `init_refs` names the images: a 2D job's number with class numbers (`119:10`, `119:10,9`, `119:3-5`; the number
  alone takes all its classes) or an .mrc / .mrcs file with image numbers counted from 1 (`refs.mrcs:2,5`), several
  separated by spaces. A **Select** of 2D classes offers its own classes under the classification's numbers. A
  cryoSPARC class-average file holds class c as image c + 1.
- Each image is resampled to the particles' pixel size and box (background set to zero, Fourier rescaling, cut or
  padded about the centre), then low-passed, power-matched and masked as the random starts are, so that a smooth image
  from a binned job does not outweigh the others. The remaining classes start as usual. The job log names every
  starting class and where it came from (`[init] starting classes on 128 px at 3.197 A/px: class 1 <- 119_class2d
  class 10 (122 px at 3.462 A/px); ...`), and the summary and `init_refs.json` record them.
- `init_hold_iter` holds the starting classes for that many iterations: each stays its own image, scaled shell by shell
  to the part of its particles' average that the image explains, is not re-centred and is never replaced. 0 (the
  default): they change from the first iteration. A held image that its particles do not resemble fades: held white
  noise and a held phase-randomised copy of a class average had no particles left within 5 iterations at 10 classes,
  and none from the first iteration at 50.

Starting classes do not force the particles into them: a starting class of noise, or one that does not resemble
its particles, becomes an ordinary class within a few iterations unless it is held. They have not been shown to
separate a rare view from a look-alike better than random starts.

The standalone `celeris` command line takes the same images with `--init-refs` (files only) and `--init-hold`.

### Class averages from 2D alignments

**Class averages from 2D alignments** (`ClassAverages`; [wiki](/docs/wiki/classaverages)) recomputes the class averages of a 2D classification
(`class2d`) from other images of the same picks (`particles`), without a new classification. Examples are an unbinned
re-extraction of the binned particles that were classified, CTF-refined or polished particles, or the subset in a
Select job. Each particle keeps its class, in-plane angle and shift. `shifts` auto subtracts the displacement of the box
centre between the two extractions, so that a re-extraction re-centred on these alignments needs no new search.
`max_res_a` sets the resolution of the averages. The template input of Pick accepts this job in the same way as a
Class2D job.

The same job also computes 2D classes from 3D poses. Give it a refinement, one class of a 3D classification, or a
selection from either (including a selection made on the volume explorer page) instead of a Class2D job. The particles
are grouped by viewing direction (groups `view_deg` apart). The symmetry `sym` is set by the user, and
symmetry-related views form one class. Each group is averaged at its particles' in-plane angles and shifts. The
`max_classes` most populated views are kept and numbered by population, and the class table lists the angles of each
view. Opposite views are mirror images of each other and remain separate classes.

## Ab initio 3D

**Ab initio 3D** (`InitialModel`; [wiki](/docs/wiki/initialmodel)) makes a first map without a reference. It starts from
the last Select job (or a Class2D job) and uses its particles. Any other particle job can be chosen as well: an
extraction, a selection, a refinement, a 3D classification or one of its classes, and so on. The job then takes that
job's particles and does not use their poses. Symmetry copies of poses (a symmetry expansion and the jobs made on it)
give each particle once. Images that are several copies of one particle (an expanded particle subtraction holding
more than one copy of a particle, a reverted subtraction keeping every copy, sub-particles) are refused: an ab initio
map needs each particle once, so choose the particles they came from. A subtraction holding one copy of each particle
(one class of an expanded classification) is taken. By default (`start` auto) the map grows from the
particles themselves, from three random starts (`sgd_starts` 3, `sgd_rounds` 80, `sgd_res_end_a` 10): each round
aligns a batch of particles to the current map and updates the map from them, at a resolution that rises from about
25 Å to 10 Å. In C1 the starts are compared with each other after alignment, a start that agrees with the others less
than they agree among themselves is left out, and the rest are averaged; with a symmetry above C1 the start that
held-out particles fit best is kept.

On seven EMPIAR entries (EMPIAR-10025, 10028, 10097, 10216, 10345, 10444 and 10671; 100 movies each, automatically
chosen classes, each map refined and compared with the deposited model) the particle start gave a correct map in 9 of
14 runs and the start from the 2D classes in 2 of 7. On five public particle sets (beta-gal D2, T20S D7, HCN1 C4,
CB1-Gi C1 and INX-6 C8) the particle start was correct in 14 of 14 runs. With `start` classes the first map is built
from the class averages instead. This is faster on large stacks, and at very low signal-to-noise ratio the averages
can show the fold when single particles do not.

The symmetry (`sym`) is set by the user and is never applied unless the user states it (beta-gal with D2 took 32 s,
INX-6 with C8 266 s). For cyclic and dihedral groups the particle start first runs in C1. If the axes score poorly
against their controls, the job warns you in the log and summary. The scores describe the C1 intermediate.
The job continues that trial with your symmetry imposed in the selected frame.
For cyclic groups above C1, when the C1 map shows little evidence of the stated symmetry
(*Symmetry fallback*, `sgd_sym_fallback`, on), the job also grows a map with the symmetry imposed
from the first round on a finer schedule. Held-out particles choose between the maps, and the warning names
the winning start. On CALHM1 (EMPIAR-10444,
C8, mostly top views) the C1 stage gave a featureless shell in every run; with the fallback the fold was right in three
of three runs, at about 2.5 times the ab initio time. Where the C1 map already shows the symmetry (haemagglutinin,
EMPIAR-10097, C3) nothing changes; on INX-6 (C8) the fallback ran and the refined maps were as good as without it.

Small particles (about 30-100 kDa) have little low-resolution contrast that fixes their orientation. For them, *Resolution
band* `band` high grows the map at 5 to 3.5 Å instead of stopping at 10 Å. The fold is first found as in the standard
band, from about 25 Å to 10 Å, and the high-resolution rounds start from that map. The particles are loaded to 3.5 Å
(a pixel size of about 1.45 Å or finer is needed for the whole band), the map of each round is solved from
the summed data of about the last ten batches, in the last fifth of the rounds and in the placement the orientations
are searched coarse to fine (the grid, then finer rotations and sub-pixel shifts about its best poses), and every
particle is then placed and refined from 3.5 Å. The last resolution is held for 40 further rounds. The particles are
aligned within the box-edge window only, without the circle of 1.5 times the particle radius used elsewhere, which would
cut the signal that the CTF spreads beyond the particle. On simulated images of a 41 kDa kinase (20,000 particles,
signal-to-noise ratio 0.01, three random starts per run) the refined map agreed with the true map to 3.1-3.2 Å (FSC
0.143, five seeds) with `band` high and to 5.5 Å with the standard band (three seeds), in about 185 s against 13 s.
At a signal-to-noise ratio of 0.005 it reached 4.3-4.5 Å (three of three seeds) against 6.2-6.8 Å with the standard
band; without the low-resolution stage the high band gave wrong maps there. At 0.003 neither band found the fold.
When a low-resolution background was added to the same images, random starts gave a wrong map in both bands, and the
job still reported 4.9-6.5 Å for it: its two half maps grew from one map, so the page marks that number "not a test".
With `band` high the job's refinement starts at 3.5 Å from that one map, so the half maps share the band to about
2.9 Å at a 143 Å box, and the number of a right map is marked the same way. A 3D refinement continued from the job's
orientations starts each half from its own half map and inherits that band, so its number is not a test either. A 3D
refinement of the same particle set without poses, with this job's map as its reference, searches every orientation
again and measures the map. On EMPIAR-10250 (hemoglobin, 64 kDa: 20,000 particles from the blob picker on 165 movies,
1.117 Å/px, C1, one RTX PRO 4000 Blackwell) the map agreed with the deposited model (PDB 6NBC) to 5.9 and 4.2 Å with
`band` high (FSC 0.143, two seeds; 11.8 and 12.1 Å at FSC 0.5), against 10.6 Å (15.7 and 15.9 Å) with the standard
band, in 1,266-1,273 s against 115-121 s. The refinement continued from the first of these maps reported 4.1 Å, not a
test (its map against the model: 3.8 Å); the refinement that searched the orientations again reported 9.3 Å, a measured
number, with a map that agreed with the model to 7.4 Å. On EMPIAR-10252 (protein kinase A, 41 kDa: 60,000 particles
from the same picker) neither band found the fold: each map agreed with the model no better than an ellipsoid of the
protein's size.
`band` high is for one model (`n_models` 1), and a `max_res_a` coarser than the band's last resolution is refused.

Preset **Several models** (`n_models` 3, `seeds` independent) builds three maps from separate subsets of the classes.
On a simulated mixture of two structures, 70 % of the particles were assigned correctly, against 54 % when every map
started from one common map (`seeds` consensus). The hand of an ab initio map is arbitrary, because projection images
do not determine it; if necessary, invert it later with **Map tools**. Its resolution is measured between half maps
that grew from one start; when the FSC crossing lies in the band they share, the page marks the number "not a test:
the halves share the start" (6,000 simulated images of pure noise read 10.7-14.8 Å). A refinement that reaches past
the shared band, or one that searches the orientations again from the map, measures it.

What to look at: open the map in the 3D view. A plausible first map is a compact object of the expected size, with the
symmetry visible and with features that match the 2D classes. A hollow ball, a spiky or striped shape, or a map that
looks the same from every direction is wrong; so is a membrane protein that is only a micelle. Compare the map's
projections with the 2D classes (the class check below does this numerically), and see
[where the default route fails](#where-the-default-route-fails).

For a small particle, or one in a micelle or nanodisc, keep the default `start` (auto), which grows a single map from
the particles; set `start` particles yourself for several models. On PfCRT with a Fab in a
nanodisc (EMPIAR-10330, 16,905 particles) the start from 2D classes gave a wrong map, in which the nanodisc
dominated; the particle start gave a map that refined to 3.79-3.83 Å (map-model FSC 0.5 against 6UKJ 3.74 Å) in three
of three seeds. A project whose sample record says membrane protein starts its ab initio jobs from the particles.

With `start_check` on, a start from 2D classes also grows a second map from the particles alone and keeps the one that
the particles fit better (a cross-validated fit after a short refinement of each); when the two fits are within 2 %, the
map whose projections match the 2D classes better is kept. Of the seven EMPIAR entries above, two gave wrong maps
from their automatically chosen classes on both seeds: EMPIAR-10028 (80S ribosome, classes of mostly one view;
map-model FSC 0.5 26-43 Å), and EMPIAR-10216 (apoferritin, O, with off-centre classes kept; 25.7 Å). With `start_check`
EMPIAR-10028 refined to 4.58 Å (map-model) on both seeds and EMPIAR-10216 to 2.12 Å on one of two seeds (the other
chose the wrong map on a near tie of the fits, the case the 2 % rule above decides; that rule has not been measured on
this set). The check costs the time of a particle start
(100-500 s on these entries). When the two maps differ, the job warns that one of them is wrong.

Every ab initio and 3D refinement job compares its map with the 2D classes it was made from: each class against the
map's projections in all directions, after the part of the class that a ball of the particle's size would also match is
taken out (summary *class_check*). When the classes, weighted by their particles, match below 0.6, the job warns that the
map may be wrong. On refined maps of the EMPIAR entries above it flagged 14 of 36 wrong maps and none of 44
right ones; a map can be wrong without
this warning, and a gold-standard FSC does not show it either. Compare the map with what is known about the particle.

The check abstains when it cannot decide: no warning is given, and a note (shown below the warnings, at lower
severity) says that the class check could not judge the map, with the expected and measured values. Each
class's angular part is the particle's angular structure plus what is not the particle's: neighbours in the box, noise,
an offset centre. If the map is right, the particle's part carries the same share of the class's power as the angular
part of the matched projection carries of its own, so a right map is expected to reach about the square root of the
ratio of the two shares (the expected cc). When this expectation, weighted by particles, is itself below 0.6, a low
reading says nothing about the map. This is the case of near-spherical particles in crowded
classes: the right O-symmetric maps of EMPIAR-10216 and EMPIAR-13508 (shells of about 130 Å) have projections whose
angular part is 2 % of their power, while their Live 2D classes, which hold neighbouring particles, carry 31-41 %;
they read 0.43 and 0.56, against 0.38 and 0.49 expected. On 84 such maps with a 2D classification behind them, this removed both false alarms and kept the warning on all three wrong maps it had flagged (expected
0.66-0.74, measured 0.55-0.59). The abstention is not specific to right maps: a wrong map with little angular
structure lowers its own expectation too, which is why it is reported as a note. Classes with no angular structure
of their own are left out of the expectation. A map whose angular structure is no larger than the floor that the grid
and the projector leave in images of a radial map (the angular share in the projections of the map's own spherical
average; 0.05-0.43 % of the power on these maps, with the apoferritin maps at 1.9 % and 1.7 % against floors of
0.1 %), such as a featureless ball, is still judged: then the classes' shapes are what the map lacks.

## 3D classification

- **3D classification** (`Class3D`; [wiki](/docs/wiki/class3d)) classifies particles at their consensus poses, without
  alignment. Preset **See the
  diversity (K 5, 8 Å)** is the usual first analysis. **Fine classification (K 3, 6 Å)** looks for smaller
  differences. **Focused (with a mask)** classifies one region and requires a Create mask job. The classes start from
  the main directions of variability of the particles, found from the frequencies to `var_res_a` only (20 Å), so a
  state held by few particles is not lost among the noise's directions.
  Without a focus mask, each particle is compared with class references made without it (`loo_folds`), and each
  reference is the classes' mean plus the class's own difference filtered by its half-set FSC (`diff_filter`). A
  particle no longer holds the class it started in, so the classification can leave its first partition.
  When a start merges a small class into a large one, `split_merge` 2 tries merge / split moves after the
  classification; it is off by default.
- **Multi-model refinement** (`HeteroRefine`) also refines each class's poses. Preset **Clean with decoys (junk
  removal)** adds two decoy classes to the user's map: copies of it with the phases randomised beyond 30 Å, which
  keep its size and power but no structure. The decoys collect particles that fit no structure, so the particles that
  fit the map gather in one class instead of spreading over several. Preset **Separate conformations**
  refines 2–4 maps locally from the input poses.
  It also runs on particles without 3D poses, such as a selection of 2D classes, as a heterogeneous refinement:
  leave *Starting poses from* empty (or choose none) and give one reference map per class, for example the classes of
  an **Ab initio 3D** job, or a map with decoys. Every particle then searches all orientations, and shifts up to a
  tenth of the particle diameter, against every reference at `global_res_a` (*Global search first* must stay on), and
  starts in the class it fits best; the classes start from the references (`start` references). On EMPIAR-10076 (80,511 particles of bacterial large-ribosomal-subunit
  assembly intermediates, box 128 at 3.27 Å/px, five references from an **Ab initio 3D** job, one RTX 4500 Ada GPU)
  the search took 25 of the job's 29 minutes, and the classes agreed with the published five-class assignment with an
  adjusted Rand index of 0.36; the same references started at the ab initio job's own poses gave 0.11, with two
  classes emptied. On simulated mixtures of 40,000 particles (two states 50/50, three states 60/30/10) the classes
  found without poses reached 0.56 and 0.19, against 0.59 and 0.22 with the true poses and the same references.
- Keep the good classes with **Select classes**, or start a refinement from one class map (*Reference class*).
- The class FSC of a 3D classification is biased by the selection, because both half sets were assigned to the classes
  against one pooled reference. Use it to compare classes. Before reporting a resolution, refine the selected class
  from another reference or without poses; a refinement that reuses the class's half maps keeps this label. In a
  multi-model refinement each class receives its own label from its own FSC crossing (the *Half sets* column of the
  class table), so that a well-resolved class cannot stand in for a poorly resolved one. The label of the job is that
  of its least favourable class.

## Re-extract

1. **Extract particles**, preset **Nyquist ~4–5 Å** (2.25 Å pixels). Choose a 3D refinement (or another 2D or 3D
   alignment) as the input, listed under *Aligned particles*. No picks job is needed, and only that job's particles are
   extracted. This is equivalent to choosing the picks job with *Re-centre on aligned particles* (`recenter`). Each
   particle is extracted again at its aligned centre, and duplicates are removed at the distance the 3D jobs use
   (`dedup_a`). *Only selected particles* (`select`) accepts a Select job. Use these particles for fast cleaning in 3D,
   with refinements and classifications to ~5 Å.
2. **Extract particles**, preset **Nyquist ~2 Å (full)** (1.0 Å pixels, never finer than the micrograph pixel),
   re-centred on the best 3D refinement. The automatic box holds the CTF-delocalised signal up to 5 Å (`box_res_a`).
   Box size matters near 3 Å: for beta-gal, enlarging the box from 212 to 283 Å improved the resolution from 3.03 to
   2.99 Å. The Extract form warns when the box is smaller than 1.5 × the particle. On crowded micrographs a larger box
   can be worse because it includes neighbouring particles (INX-6).

Poses are transferred by particle uid. A refinement of the new extraction therefore takes the earlier refinement as
*Starting poses from*.

## 3D refinement

**3D refinement** (`Refine3D`) refines the orientation and shift of every particle against a map and produces the
high-resolution map with its FSC. The two half sets are processed independently throughout, so that the FSC between
them is a gold-standard measure. The [refinement wiki page](/docs/wiki/refine3d) describes the likelihood and the search,
and [the FSC page](/docs/wiki/fsc) how the resolution is measured; masks and sharpening are in
[masks and sharpening](/docs/wiki/masks-sharpening).

Inputs:

- *Particles*: the extraction, or a refinement (its images and poses are then both used);
- *Starting poses from*: the refinement or ab initio job;
- *Reference map*: leave empty to use the map of that job.

Each half set starts from its own half map when the poses come from the refinement that produced those half maps.

Most runs require three choices: a preset card at the top of the form, the *Symmetry* (`sym`), and the inputs. All other
settings have measured defaults. They are grouped by topic under *More settings*; each section shows how many of its
values were changed, and changed rows are marked.

### Which preset

The cards at the top of the form are the presets. Choosing one fills in the form and marks the values it changed.

| preset | when | what it sets |
| --- | --- | --- |
| **Fast look** | First check of the map and the symmetry | `max_res_a` 6, `rescue_frac` 0, `local_res` off, `insertion` best, `late_rescue_auto` off |
| **Default** | Most refinements, every step of the chain | the defaults (`local_reg` on; `membrane` auto: see below; `insertion` final; `late_rescue_auto` on, which acts only from a map alone) |
| **High resolution** | The final refinements of a well-ordered particle | every option measured to help: `marginalize` 4, `insertion` final (one soft final iteration), `ref_denmod`, `noise_groups` micrograph, `mask_tighten` edges, `ewald` auto, `mtf` auto; asks for `max_res_a` |
| **Membrane or flexible** | Nanodisc, micelle, a flexible domain | as High resolution, plus `local_reg_mask_floor` 0.6 and `align_res_factor` 2, without the Ewald correction and the MTF |
| **Small / low-SNR particle** (experimental) | Particles that reach only ~4–6 Å | `min_step_deg` 1.3 (one data set) |
| **Helical refinement from C1 poses** | Filament segments | see [the helical guide](guide-helical.md#helical-refinement-with-pose-refinement) |

The three steps that High resolution and Membrane or flexible add to the alignment options (one soft final
iteration, noise spectra per micrograph, and mask edges that tighten with the resolution) were measured on five data
sets in one experiment: 3D refinement from the same start, map-model FSC averaged over the highest-resolution band against
one fitted model per data set, in one mask (one RTX PRO 4000). Every arm of this experiment ran with `local_reg` off,
so its Standard column is not the default:

| particles (band) | Standard, `local_reg` off | High resolution without / with the three steps | Membrane or flexible without / with | time, with (Standard, `local_reg` off = 1) |
| --- | --- | --- | --- | --- |
| HCN1, 39,352, C4 (4.5–3.6 Å) | 0.525 | 0.610 / 0.637 | 0.700 / 0.710 | 1.7 / 2.8 |
| CB1-Gi in a micelle, 90,992, C1 (4.5–3.6 Å) | 0.482 | 0.581 / 0.592 | 0.627 / 0.635 | 1.9 / 3.7 |
| beta-gal, 4,452, D2 (3.5–2.8 Å) | 0.521 | 0.550 / 0.558 | 0.548 / 0.555 | 1.7 / 2.2 |
| T20S, 10,074, D7 (3.5–3.0 Å) | 0.614 | 0.644 / 0.656 | 0.646 / 0.657 | 1.6 / 2.1 |
| INX-6, 100,631, C8 (4.0–3.3 Å) | 0.469 | 0.497 / 0.498 | 0.495 / 0.498 | 1.8 / 2.3 |

In separate runs with the defaults (`local_reg` on, `membrane` auto; see *Local regularisation* below), Standard
read HCN1 0.669, CB1 0.590, beta-gal 0.529, T20S 0.624 and INX-6 0.475, and High resolution HCN1 0.699 and CB1 0.618.
The tables in this section come from different starts, masks and model fits: compare numbers within one table only.

Each added step gained or tied on every data set. A local search grid twice as fine (`pose_fine` 2) helped only CB1
(0.592 → 0.615 with High resolution, 0.635 → 0.646 with Membrane or flexible), lowered HCN1 and took 1.5–2.8 times as
long: it is not a preset (`pose_fine` 2 on Membrane or flexible, if you test it). **Thick particle, Ewald correction
(experimental)** is High resolution with `ewald` both and without the soft final iteration (the two are not
combined). A
comparison of the presets with cryoSPARC's non-uniform refinement on the same particles is in
[the benchmark against cryoSPARC](https://github.com/dzyla/celeris/blob/main/docs/benchmark-vs-cryosparc.md).

No preset compensates for poor particles. On beta-gal, CTF refinement alone raised the map-model mean by 0.055 (see
*Gains by step* below), more than High resolution gained over Standard.

### Order of steps for a high-resolution map

1. Clean the particles first: **3D classification** with preset **See the diversity (K 5, 8 Å)**, then keep the good
   classes with **Select classes**.
   A smaller class is not necessarily better: INX-6's best class alone was worse than all classes together (3.84 Å at
   pad 1, against 3.61 Å).
   On INX-6 (EMPIAR-10291, C8), classes kept by resolution from a 3D classification at fixed poses (K 4 at 6 Å; 63-92 %
   of the particles over three seeds) gave density-modified maps with a map-model FSC 0.5 of 3.46-3.50 Å against PDB
   6KFH, against 3.51 Å for all particles and 3.51-3.54 Å for random subsets of the same sizes (version 0.4.1;
   [INX-6 benchmark](https://github.com/dzyla/celeris/blob/main/docs/benchmark-inx6.md)). The particles kept depend on the seed: compare two seeds before settling on
   a selection.
2. Box: re-extract with **Nyquist ~2 Å (full)**. Box size matters near 3 Å: for beta-gal, a box of 283 Å instead of
   212 Å improved the resolution from 3.03 to 2.99 Å. On crowded micrographs a larger box can be worse (INX-6: neutral
   to worse).
3. A refinement of the new extraction with the defaults (**Default**).
4. **CTF refinement**, then the defaults again. Beta-gal improved from 3.00 to 2.93 Å, and TMV from 7.3 to 2.95 Å after
   a wide defocus search. INX-6, which had a good patch CTF, did not gain from the first round (3.61 → 3.65 Å).
5. **Particle polishing**, if movies are available and the map is at 4.5 Å or better, followed by another refinement.
   Beta-gal improved from 2.93 to 2.88 Å.
6. **High resolution** (or **Membrane or flexible**) as the final refinement.
7. **Sharpen and local resolution** is needed only for a different mask, B-factor or local-resolution window, because
   the refinement job has already sharpened its own map and measured its local resolution. **Density modification** gives a map that is easier to interpret for model building.

### What to look at

- *Resolution on the job page*: the corrected masked FSC at 0.143 ([FSC wiki page](/docs/wiki/fsc)). Beside it,
  *Phase randomisation only* is the same FSC with the phase-randomisation correction alone (Chen et al. 2013), the
  number relion_postprocess gives on these half maps and mask; when comparing with RELION, read this number. In tight masks it can be finer than
  the reported resolution, which also removes the correlation the mask carries past the shells the halves share. The crossing is
  read between whole Fourier shells, and the mask correction uses random phases, so two runs that differ only in
  their random seed can differ by a few hundredths of an ångström. The corrected FSC averages four phase-randomisation
  draws; a difference of a few hundredths of an ångström between two maps is confirmed only by a map-model FSC or a
  second seed.
- *FSC card*: the corrected, tight, loose, spherical and unmasked curves, and the phase-randomisation-only curve (hidden until
  chosen; all toggled in the legend). A line under the plot notes a tight mask when that curve reads more
  than 0.3 Å finer than the reported resolution. A masked FSC finer
  than the unmasked one is expected: a solvent mask removes noise and raises the FSC legitimately, so the gap between
  the two is not itself a fault. The corrected curve already removes the correlation the mask adds (phase
  randomisation beyond the crossing). Check that it does not rise again after its crossing and how it compares with
  the loose and spherical curves, and look at the map and the mask.
- *Mask core / edge*: the corrected FSC 0.143 in the core of the solvent mask and in its edge shell (the mask minus
  the core), with two dashed curves in the FSC card. On ordered particles the core reads finer than the edge shell. A
  warning that the resolution comes from the mask's edge means the edge shell crosses 0.143 well past the core: both
  half maps can carry the same imprint of a tight mask's edge, which the mask correction does not remove. Read the
  core's number and refine again with a looser mask; the [FSC wiki page](/docs/wiki/fsc#the-mask-edge-check-core-and-edge-shell)
  gives the rule and its calibration. "Not measured" means the mask is too thin to have a core, or its core is too
  small to measure against the half maps' noise. The check warns only when the core is also well coarser than the
  reported resolution, so an imprint that leaves the reported number unchanged is not flagged.
- *Regularised halves*: a dashed curve in the FSC card and a key number marked "secondary". It is
  the FSC of the two half maps after each was locally regularised from its own statistics, in the same mask and with
  the same correction as the resolution. It is not the resolution: it exists because some programs report the FSC of
  regularised half maps (cryoSPARC's non-uniform refinement), and a raw FSC compared with such a number is not a like-for-like
  comparison. Regularised halves read finer than raw ones; the tighter the mask, the closer the two numbers. The
  [FSC wiki page](/docs/wiki/fsc) describes how it is computed and checked.
- *Comparison with a model*: when an atomic model is available, the map-model FSC is the most reliable criterion.
  Density-modified references raise the half-map FSC more than they improve the map (HCN1: half-map FSC 0.072 → 0.216
  in the top band, map-model FSC 0.476 → 0.595). Compare such runs by the map-model FSC, not by the reported resolution
  alone.
- *Directional FSC*: a cFAR below 0.5 (or a sphericity below 0.9) indicates preferred orientation, and the page shows a
  warning when the cones also differ more than noise alone makes them differ: isotropic half maps with the same FSC per
  shell are measured the same way, and the warning names what they read. Near a coarse crossing (15-20 Å) noise alone
  gives cFAR 0.3-0.5, so no warning is shown there unless the cones' spread exceeds 1.75 times that of the isotropic
  maps. Additional particles from the same views do not correct preferred orientation. When the best and worst
  directions differ by more than 2.5 times in resolution, the warning adds that the map may be wrong: the half maps of
  a wrong start agree along the directions its views constrain and not across them. On a tilted collection (the
  micrographs' local-defocus planes agree on one steep tilt) the anisotropy cannot tell the views the tilt did not
  fill from a wrong map: grids are tilted for samples with preferred views, and a right map of EMPIAR-10097 (influenza
  haemagglutinin on 40° tilted grids) had best and worst directional resolutions 2.96 times apart. There the job gives
  a note instead (shown below the warnings, at
  lower severity), naming the tilt and asking for the map to be checked against a model of a known structure or a
  refinement from an independent start. No tilted wrong map has been measured, so no other threshold is used.
- *Warnings* at the top of the page, and the Numbers card: view coverage, SCF, pose change and duplicates.
- *The map itself* (*Open 3D view*): side chains where the resolution implies them, and no density in the solvent.
- *Map views* (projections along z, y and x and central sections, in the strip under the map and as the figure
  map_views.png): the switch *Not masked* / *In mask* shows the map before the solvent mask or the map multiplied by
  it (map_views_masked.png). The map before the solvent mask is still cut to the particle sphere (a helical
  refinement: to its cylinder); the figure draws that edge dashed and names it in its title. It outlines the mask as
  well: on a section the 0.5 contour of the mask's section, on a projection the edge of the mask's projected extent.
  Density of the particle that crosses the mask's outline in the first view indicates a mask that cuts the particle.
  Without a solvent mask the outline is the particle sphere, and the title says so; a job that kept no map before
  masking shows the map as written, also named in the title, in one figure without the switch. A refinement whose
  stored map before masking is already multiplied by the solvent mask is drawn the same way. The choice of view applies to every job page.
- *Compare*: shift-click two or more refinements in the job list ([Compare view](guide-shared.md#compare-jobs)).

### Common mistakes

- Imposing too much symmetry. Symmetry is set by the user and never applied unless the user states it. If a Cn or Dn map appears smeared near
  the symmetry axis, try C1.
- Comparing runs by the reported resolution. Use the same particles and the map-model FSC against an atomic model,
  or compare the FSC curves themselves (the mean FSC over a fixed band), not their 0.143 crossings.
- Comparing a Celeris resolution with a cryoSPARC non-uniform refinement's. cryoSPARC reports the FSC of its regularised half maps;
  the like-for-like Celeris number is *Regularised halves*, not the resolution.
- Using High resolution too early. It takes 2–3 times as long, and CTF refinement and polishing subsequently change the
  particles. Run the defaults (**Default**) through the chain and High resolution at the end. On one of our data sets that
  remains at ~5 Å (38,000 particles, D2) High resolution reached 4.83 Å against 5.63 Å with the defaults, and the
  experimental **Small / low-SNR particle** (`min_step_deg` 1.3) the same 4.83 Å from cryoSPARC's poses (5.04 Å
  without it); the two were not run together.
- Ignoring a "pad 1" line in the log. Padding 1 also lowers the map-model FSC (HCN1, the same runs at pad 1 and pad 2:
  0.004–0.013 lower), and its half-set record is at most "unknown": references without padding can share content
  between the half sets past the start (3,000 simulated pure-noise images from a 15 Å start, box 64, defaults, 20 random seeds:
  at pad 1 eight reported 11.1-14.0 Å, at pad 2 none finer than 14.7 Å). The job page names the cause and the GPU memory. A busy GPU can force it. Set `max_res_a` slightly coarser, or wait until GPU memory is free, so
  that pad 2 fits. A refinement that runs out of GPU memory during an iteration repeats that iteration at pad 1 (then,
  if needed, with the particle images in host memory) instead of stopping; the log line "out of GPU memory at pad 2"
  and a warning on the job page say so. Runs that are compared should use the same padding.
- Excluding particles to gain resolution: `drop_frac` 0.1 gave no improvement on INX-6 or beta-gal.
- Refining particles whose contrast is inverted. Every map Celeris makes has white (positive) protein, and the solvent
  masks, the map's envelope and the pose searches rely on it. A refinement or ab initio warns that the protein is
  dark in the particle images when its start map fits the particles only with its sign reversed, or when the
  strongest density of its map is negative; the map alone does not always show it, because a refinement fits its
  start to the images with either sign. Import particles stops and asks for `invert` when it cannot decide the
  contrast from the data. Check the 2D classes; import the particles again with `invert` set the other way, or
  extract them again with the right dark setting. Imported AAV2 particles (EMPIAR-10202) with the wrong contrast gave
  a reconstruction at the deposited poses of 2.83 Å instead of 2.09 Å, and refinements of 19 Å.
- Helical settings without a rise. The form refuses them; enter the rise and twist, or turn **Helical refinement
  (filaments)** off.

### The sections of the form

Under *Settings*: *Symmetry* (`sym`), *Solvent mask* (`mask`), *Local regularisation* (`local_reg`), and the class choices
(`reference_class`, `classes`) when the inputs contain classes. The remaining settings are grouped by topic.

#### Symmetry and starting map

Alternative starts: `reference_map` takes a map file; add `global_iters` if the map is in a different frame from the
poses. Without poses and without a reference (particles straight from **Extract** or a selection), the refinement first
makes a map ab initio from `start_particles` particles chosen at random, as **Ab initio 3D** does from particles, and
then every particle searches all orientations against it. The hand of that map is arbitrary. A noisy stack can give a
wrong start map: 2D classes and an **Ab initio 3D** job remain the safer route. If the symmetry differs from that of the poses' job, the map and poses are first rotated onto the axes of the
new point group (`align_symmetry`). With `symmetry_check` on, the job centres the start map and checks the axes.
If an axis scores poorly against its control, the job runs two iterations in C1 and searches again. It imposes
your group in the best frame found. If the check still fails, the log and summary identify the weak axis and
give its score, control and required score. Compare with another ab initio map or refine in C1. Live keeps this
warning with the round that measured it when later rounds continue from its half maps and shows it on the stage's
card. A refinement or reconstruction that continues the job in the same group repeats it, also when its reference is
that job's **Sharpen**, **DensityModify** or **VolumeTools** map or its poses come through a **Polish** job. A
**3D refinement** that continues an **Ab initio 3D** job in the same group repeats that job's warning when its
particle start imposed the group in a weak frame. A fixed mask continued with such a job keeps that job's frame.

With `search_new`, particles added since the poses' job first search all
orientations, while the other particles keep their poses. An **Ab initio 3D** job that started from the particles uses at
most `max_particles` of them, chosen at random. A **3D refinement** or **Multi-model refinement** given that job as its
particles turns `search_new` on and takes every particle of the ab initio job's input (exactly that set: a selection of
it is made when the input was a 2D classification), not only those it used; the others search all orientations first.
Duplicates between the two groups (picked or aligned centres closer than the duplicate distance) are left out before
the half sets are formed. **3D classification**, **Local refinement** and **Reconstruct from poses** keep the particles the ab initio
job used: refine its map with a **3D refinement** first.

#### Resolution and speed

These are the main controls of time and memory. `max_res_a` keeps the working box, with pad 2, within GPU memory. If
the log reports pad 1, load the data slightly coarser than Nyquist (beta-gal: 2.36 Å at 320 px), but keep the limit
finer than the expected resolution. `n_iter` is the maximum number of iterations; the run stops earlier once the poses
have converged. `res_start_a` is the resolution at which alignment starts (coarser if the starting map may be wrong).
`pad`: leave it automatic (2 when it fits in GPU memory). When the volumes of a 3D job at the particles' own box do not
fit in GPU memory even at pad 1, the job lowers the working box itself; its log and its warnings give both boxes and
both Nyquist limits. `max_res_a` can only make the box smaller: a finer limit needs a GPU with more free memory. A
reconstruction at fixed poses needs less memory than a refinement and keeps a larger box on the same GPU.

#### Pose search

- `rescue_frac`: the worst-fitting particles are searched again over all orientations. On HCN1 it improved the
  resolution from 4.62 to 4.38 Å at higher cost (196 → 319 s), so it is enabled in every preset except Fast look. Its
  parameters (`rescue_iters`, `rescue_shift_a`, `rescue_res_a`, `rescue_topk`) rarely need changing.
- `global_iters`: the first iterations search all orientations, for a start with pose errors.
- `global_method`: grid (default) or beam. The beam search is a multiresolution beam search: it screens every
  orientation at 12 Å, keeps the best 32 distinct poses and refines them through finer angular steps at 6 Å, 4.5 Å and
  the alignment resolution, keeping fewer at each level. Every particle takes the pose it finds. On CB1, refined from a map with a global
  search in every iteration, the map-model FSC (4.5-3.6 Å) was 0.610 against 0.579 with the grid search and 0.596
  without a global search; on HCN1 it was lower (0.629 against 0.642 and 0.654), on beta-gal the same as without one, so
  compare against a refinement without it before keeping it. `global_low_weight` weights the band coarser than 10 Å in its final choice (1: the likelihood).
- `anneal_iters`: annealed multi-basin marginalisation, off (0) by default. In the first iterations finer than 6 Å
  every particle is inserted at its `anneal_k` best distinct poses over all orientations and over shifts within
  `anneal_shift_a`, weighted by their likelihood at a temperature that falls from `anneal_t_start` to the usual one,
  instead of at one pose. With `anneal_hold` (on) the particle stays at those
  poses with their weights to the final map, at the temperature `anneal_t_end`. `anneal_iters` 1 is the measured
  setting: the map-model FSC rose on HCN1 (4.5-3.6 Å, 0.672 to 0.694 from a map) and CB1 (0.591
  to 0.604) and did not change on beta-galactosidase, at 1.1 to 2 times the time of those short runs. The option
  turns itself off when the poses are too undecided to share particles among candidates, and the job's half-set
  record notes that its maps were made with it. Against a known truth the half-map FSC of such runs was no more optimistic than
  without the option; it is for sets that refine, not for a failing refinement. One exception is made by the job: a
  refinement from a map alone (no poses) with `anneal_iters` 0 shares each particle among its distinct candidate
  poses from the second iteration to the one before the last, the temperature falling from 4 to 2, when at the second
  iteration the median particle's best candidate holds too little of its weight (its poses from the first global
  search are not decided), and at the default `n_iter` it then runs 14 iterations instead of 10; on the other sets that
  test turns it off after a search of 4,000 particles. On
  EMPIAR-10309, a set used to develop this recovery (adenosine A2A receptor, mini-Gs and Nb35 in a detergent micelle, 137 kDa, 128,002 particles, box
  160 Å, start EMD-4390 low-passed to 30 Å) the refinement otherwise kept poses unrelated to the deposited ones and
  stopped at 10.0 Å; with it the refinement reached 4.5 Å (RELION 5 from the same start: 5.0 to 5.7 Å) and the
  map-model FSC against PDB 6GDG (mean over 5.14-4.11 Å) rose from -0.03 to 0.37 (RELION 0.30 to 0.33), in 11 minutes
  against 2 (RELION 50 to 84 minutes on two GPUs). With 10 iterations the three seeds read 4.7 Å and 0.27.
- `active_set`: off (0) by default. With a share such as 0.25, each further pass at the finest angular step first
  searches that share of the particles (a probe) and updates the half maps with them alone; the other particles are
  searched only when the probe raised the half maps' FSC, and otherwise the poses count as converged. A refinement
  whose poses have settled then ends after a fraction of a pass instead of several passes over every particle, and
  one that still improves runs the passes it would have run. Sets of fewer than 30,000 particles are refined as
  without it. On a 40,000-particle subset of CB1 refined from a map, where every
  pass still gains, all passes ran and the map-model FSC (4.5-3.6 Å) was the same (0.536); refined from poses it
  ended after the probe at 0.561 against 0.563.
- `min_step_deg`: the finest angular step. auto (the default) uses 0.5° and goes one halving finer, to 0.25°, when
  the orientations at 0.5° are more precise than the search grid: the median particle's pose posterior over the
  local grid is narrower than 0.4 grid steps. On apoferritin (EMPIAR-10216: 15,514 particles, O symmetry, 0.7755 Å
  per pixel), refined from the poses and half maps of a reconstruction with the **High resolution** preset, 0.25°
  instead of 0.5° moved the resolution from 1.945 to 1.940 Å and the map-model FSC (7A4M, mean over 2.4-1.9 Å) from
  0.696 to 0.701, at 1.6 times the time; 0.125° gained nothing more. On a beta-galactosidase set (4,452 particles,
  D2, 2.95 Å) the finer steps lowered the map-model FSC (6CVM, 3.5-2.8 Å) from 0.554 to 0.552 (0.25°) and 0.549
  (0.125°); its pose posterior at 0.5° was 0.51 steps wide, and auto keeps 0.5° there. The resolution divided by
  the particle diameter did not tell the two sets apart (0.71° for both). A number fixes the finest step: a coarser
  one (1.3°) suits particles that reach only ~5 Å. The posterior is measured after the search's limits and priors,
  so auto keeps 0.5° when helical priors, a view limit (`limit_tilt_deg`) or an orientation prior is on; in a
  multi-model refinement it keeps 0.5° in the classification and can go finer only in the per-class refinement after
  it; in a local refinement auto is 0.3° and does not go finer. The job's summary gives the step used and why.
- `subpixel`: leave on. It adds no measurable cost (beta-gal 3.030 → 3.014 Å at box 240).
- `n_local`, `noise_model`: leave at their defaults.

##### Limiting the views searched

`limit_tilt_deg` restricts every orientation search to a band of view directions, with the meaning of RELION's
`--limit_tilt` (tilt is the second Euler angle: 0° and 180° are the top and bottom views, 90° a side view). 0 (the
default) searches the whole sphere. A positive value X searches only side views (tilt between X and 180 − X); a
negative value searches only top and bottom views (tilt below |X| or above 180 − |X|). The same setting exists in
**Multi-model refinement** and **Local refinement**. Under *Pose search*, `limit_tilt_min_deg` and `limit_tilt_max_deg`
(0: from `limit_tilt_deg`) replace the top and the bottom edge separately: in C1 a top and a bottom view are different
views, so the two caps may differ; the sign of `limit_tilt_deg` still says whether the side views (between the edges)
or the top and bottom views (beyond them) are searched.

Tilt is measured in the frame of the map being refined (when the symmetry differs from the starting job's, the map is
first turned to put the n-fold axis on z), so the limit is meaningful when the map's z axis is the particle's axis. A
view counts as searched when any of its symmetry copies lies inside the limit: under C1, Cn and Dn with a band
symmetric about 90° that is the band itself; a D2 view at tilt 150° stays searched under edges 20° and 80° because its
two-fold copy lies at 30°; under T, O and I a wide band may leave nothing out, and the job's log says so.

The limit is hard in every search: the global search (whose grid of directions is made finer when the limit leaves
fewer than half of them, to about as many directions as the whole sphere has without a limit, so a narrow cap is still
sampled), the rescue searches and their polishing, the local search
around each pose, pose marginalisation and, in helical refinements, the search within the priors and the polarity
flips. A starting pose outside the limit is first moved to its nearest edge (its other two angles kept); in a
refinement with one model, no helical settings and no global search in the first iteration, the moved poses are
then searched again over the views inside the limit and take the pose found when it fits better. A limit that leaves
less than 0.2 % of the viewing directions is refused. The job's summary records the limit and the counts
(`search_limits`), the Numbers card shows them under *Views searched*, and the angular distribution figure draws the
edges as dashed lines. The form draws the band on a sphere; *Show the views on a map and drag the cap edges*, under it,
shows the poses job's angular distribution on an equal-area map with the two edges as lines to drag, and the share of
its poses inside. Helical refinements accept the limit together with their own tilt range (`helical_tilt_range_deg`,
tilt 90 ± the range) and Gaussian tilt prior; a limit that leaves no tilt within that range is refused. The half-set
split is not changed by the limit.

The limit removes what it excludes: use it when the excluded views are junk or uninformative. On the RELION 5
tutorial beta-galactosidase particles (4,452, D2, 3D refinement from the ab initio poses on an RTX PRO 4000), whose top
views are real, 13.4 % of the starting poses had a tilt below 30° or above 150°. With 30 the run moved them into the
band and reached 3.144 Å (corrected FSC, its crossing interpolated between shells) against 3.125 Å without the limit; with −40 (top and bottom views
only, 23 % of the sphere, 77 % of the poses moved) it reached 3.523 Å. Every final pose lay inside its band. In a second
set of runs (defaults, the poses moved in searched again in the first iteration), 30 gave 3.015 Å against 2.963 Å and a
map-model FSC (6CVM, 4–3 Å) of 0.704 against 0.726; with edges 50° and 130°, 3.164 Å and 0.629. On a synthetic set whose
top views were noise images, 157 of 900 poses ended in top views without the limit and none with it, and the map's
correlation with the truth rose from 0.9846 to 0.9852. With the limit at 0 the setting has no effect.

#### Masks

The solvent mask (`mask`) is under Settings: automatic, static, none, or a **Create mask** job when the automatic mask
excludes a weak domain. `diameter_a` is the circular mask applied to the images during alignment; the reconstruction
uses the whole box.

`mask_tighten` (off by default) changes how the automatic mask follows the resolution once the map is finer than 8 Å.
With it off, the mask is made the same way at every resolution below 5.3 Å: the map low-passed to 8 Å, 3 Å of full
mask and a 6 Å soft edge. *Edges shrink* narrows the edges to 1.5 and 4.5 Å by 3 Å. *Peak threshold* is modelled on
cryoSPARC's dynamic mask: the map low-passed to its own resolution and thresholded at 20 % of its peak, with 6 and 8 Å edges, so
that weak density such as a micelle drops out as the map sharpens. *Peak threshold, edges shrink* also narrows those
edges to 3 and 5 Å. The job's history records each iteration's mask volume. Against deposited models (map-model FSC
mean over the top band, HCN1, CB1-Gi and beta-gal, with the default settings and with **Membrane or flexible**) the
four modes differed by at most 0.013, against a spread of 0.003 between repeated runs. *Edges shrink* and *Peak
threshold* lost against off by no more than that spread in any of the six comparisons; *Peak threshold, edges shrink*
gained most on HCN1 and lost 0.005 on CB1 with Membrane or flexible. With **Membrane or flexible** on CB1, the peak threshold with shrinking edges reduced the mask from 0.85 to 0.29 million Å³ over the
iterations and left 4 % of the model's atoms outside it; the reported resolution improved from 3.64 to 3.49 Å while
the map became worse. Every tighter mode reports a finer resolution than the map gains, because the FSC is measured in
a smaller mask: compare such runs against a model rather than by their reported resolution.

#### Local regularisation

Each half map's reference is split into frequency bands, and each band is weighted voxel by voxel by its local
signal-to-noise ratio, measured from that half map alone: the band's power in a window around the voxel, against the
band's noise level inside the mask (from the FSC). Solvent and micelle come out strongly attenuated at high resolution,
the ordered core keeps its signal. No filtered map is compared with an independent reconstruction. `local_reg` is on
by default in 3D refinement: on the five data sets of the table above (default settings, the same
start, map-model mean in the top band) it raised HCN1 from 0.525 to 0.641, CB1 from 0.481 to 0.579, beta-gal from
0.521 to 0.529, T20S from 0.614 to 0.624 and INX-6 from 0.470 to 0.474, at 1-14 % more time. The **Membrane or
flexible** preset also sets `local_reg_mask_floor`, which
weights the references' mask by each region's signal fraction so that the micelle's low-resolution density counts
less in the alignment. The floor trades one membrane protein against another: with the alignment band 2x and noise per micrograph, HCN1 (small, micelle-heavy) scored 0.643 / 0.658 / 0.669 at floor 1 / 0.6 / 0.3 and CB1 0.588 / 0.588 / 0.568; 0.6 has the best mean, and 0.3 suits a particle whose micelle dominates the box. `local_reg_window`, `local_reg_kappa`, `local_reg_power`, `local_reg_noise` and
`local_reg_rho_max` are the measured defaults. The method and its measurements are in the wiki page
[local regularisation of refinement references](/docs/wiki/localreg) and in
[local-regularisation.md](https://github.com/dzyla/celeris/blob/main/docs/local-regularisation.md).

#### Micelles, nanodiscs and flexible domains: `membrane`

A detergent micelle or a nanodisc can contribute density without high-resolution signal. With `membrane` auto
(the default), Refine3D measures the signal fraction separately in each half map at the first iteration finer than
6 Å with a solvent mask. It averages the two fractions at each voxel. If that mean is below 0.25 in at least 20 %
of the mask, the rest of the run uses `local_reg_mask_floor` 0.6 and `align_res_factor` 2, the alignment settings of
**Membrane or flexible**. Each alignment reference uses its own half's signal fraction. Refine3D never scores
particles against the opposite half's reference to choose the mask. The job page's
key numbers show the measured share and the decision. `membrane` on uses these settings from the first iteration; off
never uses them. Settings you change yourself are kept. A user-made solvent mask that leaves the micelle out also
leaves it out of the measurement. The micelle weighting acts at every frequency. `membrane_mask_band` above 0
(experimental, off by default) adds part of the weighted-out micelle back at low frequencies through a Gaussian low-pass
whose amplitude is 1/2 at 1 / (this value x the current resolution); the change is gradual on both sides of that
frequency, not a cutoff. It was developed on two data sets. On EMPIAR-10309 (a small receptor complex in a micelle,
one 30 Å start) 2 left 29 % of the particles more than 30° from the deposited poses instead of 41 % and raised the
band-1 map-model FSC by about 0.04; on TMEM16F in digitonin (EMPIAR-10279) it lowered it by 0.013. Two of the three
rules set before the tests on other sets failed: it lowered the band-1 map-model FSC by 0.016 on the 26S proteasome (a
set not used to develop it) and by 0.010 on HCN1 (the regression set); CNGA1, RNA polymerase and CB1 were unchanged. Compare a
refinement with and without it on your own data before using it.

On the five data sets, at the decision: HCN1 27.5 % at 5.5 Å, CB1 (micelle) 29.9 % at 5.6 Å and INX-6 (nanodisc)
30.3 % at 5.4 Å were detected; beta-gal 2.6 % at 4.6 Å and T20S 0.0 % at 5.1 Å were not (the soluble maps stayed at or
below 16.4 % at every iteration down to 3 Å). Map-model mean with `local_reg` alone, with `membrane` auto, and with both
settings from the start: HCN1 0.641 / 0.669 / 0.682 (74 / 103 / 134 s), CB1 0.579 / 0.590 / 0.597 (102 / 190 / 229 s),
INX-6 0.474 / 0.475 / 0.473 (143 / 194 / 194 s); beta-gal (0.529) and T20S (0.624) were unchanged. With the
**High resolution** preset, `membrane` auto raised HCN1 from 0.682 to 0.699 and CB1 from 0.613 to 0.618, while
**Membrane or flexible** reached 0.711 and 0.634: deciding after a few iterations keeps part of the gain of the
membrane settings from the start, so choose **Membrane or flexible** (or `membrane` on) for a known membrane protein.
A project whose sample record states a membrane protein starts from that preset. Only five data sets have been
measured.

#### Reference improvements

`ref_denmod`: each half set is aligned against its own density-modified half map, while the map and its FSC
are still computed from the images alone. Each half is modified from its own data: its noise is measured from two
groups of its own particles, at the noise level the two halves' FSC gives for each resolution shell, and how much of the
modification to use in each shell is estimated from that half alone, so no map is fitted against the other half.
Against deposited models (mean map-model FSC in the model's mask; the same particles, start and settings with
`ref_denmod` off and on; three half splits of the same particles, means; pad 2, RTX PRO 4000) it raised the agreement on
beta-galactosidase (EMPIAR-10204, 4,452 particles, D2) from 0.545 to 0.553 (3.5-2.8 Å, PDB 6CVM) and on HCN1 (39k
particles, C4) from 0.691 to 0.709 (4.5-3.6 Å, PDB 5U6O); on CB1 (91k particles, C1, 4.5-3.6 Å, PDB 6N4B) the map read
0.641 with it and 0.608 without it (the runs without it on an RTX PRO 6000 Blackwell, with it on an RTX PRO 4000; the two cards agreed to 0.001 on every arm run on both). Each iteration it adds one back-projection of the particles and the modification (on these sets 30 to 60 %
more time). With local regularisation the gains are measured on the unmodified half map and credited with the
modification's own signal-to-noise gain. The earlier `ref_denmod` estimator, which combined each half's modified map with the other half's map, is retired and replaced by the within-half estimator; the other half enters only through the global per-shell FSC. A job made before this estimator says so in its summary when it is run again. `ref_denmod_from_a` and `ref_denmod_strength` rarely need changing.

#### Reconstruction

- `insertion` (**How particles go into the map**, under Settings): one choice instead of the detailed values below.
  Best pose puts each particle into the map at its single best orientation. The soft final iteration (the default
  in 3D refinement) is the same refinement followed by one iteration in which each particle goes in at all its likely
  orientations, weighted by their probability (`soft_final` 1, numbers below). From a map alone, with the late
  rescues at iterations 5 and 7 (`late_rescue_auto`, also the default; refinements from poses have none), it raised
  the map-model FSC on 12 of 14 public data sets with docked models (+0.012 to +0.059; a 137 kDa receptor complex
  unchanged, an RNA cage −0.003) at 1.5 to 2 times the time (2.7 times on one); Best pose is the faster choice. The
  built-in presets keep what they were measured with: Best pose (High resolution and Membrane or flexible: the soft
  final iteration) and no late rescues. The 4 best poses are
  `marginalize` 4; soft in every iteration is `soft_mass` 0.99 (experimental). A detailed value changed under
  **Pose weighting (expert)** takes precedence over the choice.
- `marginalize` 4: each particle is inserted into the map at its 4 best local poses. Map-model mean: beta-gal 0.639 →
  0.645, HCN1 0.476 → 0.491. On INX-6 it made no difference and took 1.4 times as long.
- `soft_mass` (experimental, off by default): each particle is inserted into the map at the fewest local poses that
  hold this share of its pose probability (0.99 in the tests), each weighted by its probability, instead of only at
  its best pose; `soft_max` caps the poses per particle. Map-model mean in refinement (one mask and one docked model
  per data set): beta-gal, 3,953 particles, 0.461 → 0.479 at 3.5–2.8 Å; 153,345 beta-gal particles of the full EMPIAR-10204 set 0.838 → 0.845;
  HCN1 0.346 → 0.388 at 4.5–3.6 Å; each iteration takes 1.6 to 6 times as long. On simulated particles the same
  setting moved the refined map away from the true one while its half maps agreed better with each other, so judge
  such a map against an atomic model, not by its FSC. A finer and a wider local grid (`pose_fine` 2, `pose_window` 2)
  added more on HCN1 (0.388 → 0.415 → 0.455) at 4 and 20 times the time per iteration, and little on beta-gal.
  `pose_temperature` 3 helped beta-gal (+0.004) and lowered HCN1 (−0.014): leave it at 0.
- `soft_final` (0; `insertion` final, the default in 3D refinement, sets 1): the number of iterations with soft insertion (0.99 of each particle's pose
  probability) run after the ordinary refinement has converged, at its last angular step; the final map, its FSC and
  the poses come from the last of them. Against the same refinement without it (map-model FSC in the model's mask,
  mean over the highest-resolution band), one such iteration raised beta-gal (4,452 particles) 0.521 → 0.537, all
  153,345 beta-gal particles 0.602 → 0.628, T20S 0.614 → 0.633, HCN1 0.525 → 0.537, CB1 0.482 → 0.488 and INX-6
  0.469 → 0.473 (a repeated run without it agreed within 0.0006), gained 0.001 to 0.011 on five more data sets (the
  80S ribosome EMPIAR-10028, TRPV1 EMPIAR-10059, GLP-1R EMPIAR-10673, PfCRT EMPIAR-10330 and the tri-snRNP
  EMPIAR-10073; least where the poses are sharpest), was neutral or better against the
  true map on simulated particles, and made the job 1.2 to 1.8 times as long; a second iteration added little. The
  half-map FSC can overstate the gain (T20S 3.10 → 2.96 Å for +0.019 against the model): compare such runs against a
  model.
- `particle_scale` (on by default): a contrast scale per particle, used in every pose search and in the
  reconstruction. Map-model mean: beta-gal 0.639 → 0.645, HCN1 0.476 →
  0.497, INX-6 0.607 → 0.622, with no additional time. Turn it off only for comparison with runs made without it.
- `particle_weights` (off by default): a relative B-factor per particle, which weights its high-resolution signal in the
  reconstruction and in the pose search. Each particle is fitted at its pose against a map of the other quarter of its
  own half set, so the half maps stay independent, and the values are shrunk toward the population; the job log
  reports their distribution and the weight at the band's edge. The fit starts at the first iteration finer than
  `particle_weights_from_a` (4 Å; measured on beta-gal only: from 8 Å the spread of the B-factors grew over the
  iterations, through the poses, for the same map) and adds one quarter-map back-projection and one projection pass per iteration.
  Active sets (`large_set`) are turned off with it; helical refinements and runs with several models turn it off and say so in the summary.
  The noise spectrum, the population's distribution and its centre are estimated for each half set alone. A particle
  counts at most four times as much as the typical one at any frequency up to the working box's Nyquist; the log
  reports the smallest and largest weights. This is not a junk filter: a particle of pure noise carries no information about its B-factor and keeps a
  weight near 1. From the same start, measured in one shared mask
  against a docked model (map-model FSC mean): beta-gal (4,452 particles, D2, 3.5–2.8 Å) 0.554 → 0.558, with
  FSC 0.143 at 2.949 → 2.952 Å and 1.2 times the time; apoferritin (EMPIAR-10216, 15,514 particles, O, 2.4–1.9 Å)
  0.701 → 0.706, 1.940 → 1.931 Å, 1.5 times the time. The same weights given to random particles lowered the
  maps of both (beta-gal 0.552, apoferritin 0.691), so the gain comes from the per-particle values. Weights at the
  band's edge ranged from 0.6 to 1.2 (beta-gal) and from 0.3 to 2.1 (apoferritin) between the 5th and 95th
  percentiles.
- `ewald`: Ewald sphere correction for thick particles at high resolution (finer than about sqrt(2 λ D), the 90° depth of field, for a
  particle of diameter D: 2.7 Å for 180 Å at 300 kV). Each image goes into the map as its two single side bands on the
  sphere. The right sign depends on the map's hand, and the wrong sign is worse than no correction. both reconstructs
  the last map (to Nyquist) without correction and with each sign and keeps the best; auto takes the sign that a CTF
  refinement's `ewald_check` measured. Beta-gal (5,143 particles, D2): 2.874 Å without, 2.855 Å with both (it chose
  -1, 9 s more), map-model mean 3.5–2.8 Å 0.645 → 0.653; -1 in every iteration 0.654. Off by default: the sign is not
  known before it is measured. With `marginalize` above 1, every scored pose of a particle is inserted as its two
  side bands (both is not available with `marginalize`: its three final reconstructions use one pose per particle).
  `soft_mass`, `active_set` and `anneal_iters` are switched off when `ewald` is set; the summary's `ewald` record gives
  the correction that was applied.
- `drop_frac`: leave at 0. `wiener`: half maps regularised by their FSC as in RELION's refinement (the tau² term of Scheres 2012), for comparisons. `grid_correct`: neutral or worse in
  the measurements.

#### Sharpening

The job sharpens its own map with its own mask (`sharpen`), which takes seconds, and computes local resolution
(`local_res`). `mtf` auto finds the detector's MTF curve from the movies and a RELION installation, and uses none if it
finds no curve. RELION's curves are not distributed with Celeris. `mtf_apix` is the pixel size the curve refers to.
With its MTF, beta-gal's B-factor agrees with RELION's (−27 vs −31 Å²); on INX-6 the resolution did not change.

#### Compute and records

`gpus`, `scratch` (a copy of the particle stacks on the local fast disk), and `save_iterations` (the FSC and
per-particle changes of every iteration, for checking convergence and finding particles whose poses keep changing).

#### Helical

Filament segments have their own switch, **Helical refinement (filaments)**, and
[their own guide](guide-helical.md#helical-refinement-with-pose-refinement). The section opens automatically with a
helical preset, with **Use in refinement** of a Helical symmetry job, or when the particles are filament segments.
With a rise of 0 the job is an ordinary refinement, which is the C1 first step for a filament. Helical jobs are
experimental in the dashboard.

#### Half-set labels

The **FSC** card also states what the history of the half sets allows the resolution to claim. The same label appears
in the publication report and in an export's summary.

- *Verified* (shown as "Half sets kept apart, not a test of the map"): the halves were kept apart beyond a shared
  low-resolution
  start, whose resolution limit is stated. The halves can still share the mask, the filter and the noise model, which
  this check does not test. It also does not mean that the map is
  correct: a map from a wrong start, of the wrong hand or of the wrong particles can be verified and still report a
  fine resolution; images of pure noise refined from their ab initio poses and a 9.4 Å start reported 8.1 Å with this
  label. Compare the map
  with an atomic model or an independent map to judge it.
- *Unknown*: independence was not established. Examples are poses imported from other software, a set that was entirely in one half and split again, or a class chosen against pooled
  references.
- *Compromised*: this run shows a leak between the halves, for example one image or filament in both halves.

A refinement that reuses its parent's half maps inherits the parent's label. To obtain a new label, refine again
without *Starting poses from*, so that every particle searches its pose anew; the earlier job keeps its label. The
label does not change any resolution value. Map jobs not covered by this record (sharpening, density modification,
imported maps, map tools, subtomogram averaging) show *Half-set separation not assessed* and quote the label of the
job their half maps came from.

## CTF refinement and polishing

- **CTF refinement** (`CtfRefine`; [wiki](/docs/wiki/ctfrefine)) of a refinement fits per-particle defocus against each particle's own half map. The
  offsets are shrunk toward each micrograph's defocus plane according to how precisely they are determined.
  - It can follow a refinement at any resolution: the optics and the per-micrograph CTF terms are applied only when
    they pass a held-out test (below); the micrograph defocus planes are applied as fitted, without such a test. On MAVS filaments (EMPIAR-10031) a CTF refinement of a 4.38 Å refinement, followed by
    another refinement, gave 4.14 Å. The suggestions after a refinement also offer the high-resolution route: CTF
    refinement with the preset **Fit every measured term**, then a 3D refinement with the preset **High resolution**.
  - The figure *Defocus landscapes* shows whether the per-particle defocus was measured or fitted to noise. Each
    particle's score is also maximised on two random halves of the frequency band's pixels; when the two offsets about
    the micrograph plane agree (correlation r), the offsets are real. The figure also shows how sharp the score peaks
    are against the real spread of the offsets, one micrograph's offsets along its plane, and example score curves (a
    sharp one, a flat one, and one pulled most to the plane). The verdict line under the title states r and how far
    the micrographs moved against their error. On beta-gal (4,277 particles), the first CTF refinement had r 0.84 and moved
    the micrographs 30 Å rms (error 3 Å); after it and polishing, a second one had r 0.48, 8 Å rms (error 1 Å) and a
    tenth of the first one's gain in fit. The verdict calls r below 0.05 noise and 0.05-0.2 weakly measured; simulated
    particles without per-particle defocus differences read |r| up to 0.08, and a real spread of 120 Å read r above
    0.3, so an r below about 0.1 means the per-particle offsets are noise and only the micrograph planes count. The scores of every particle are kept with the job (a compressed file of about 1 MB for
    4,000 particles); `python -m celeris.ctflandscape PROJECT JOB out.csv`, the address /api/project/ctflandscape.csv
    of the dashboard, or `JobResult.defocus_landscapes(csv=...)` in Python writes them as a table.
  - Beam tilt, trefoil and anisotropic magnification are fitted (`fit_tilt`, `fit_trefoil`, `fit_mag`, on by
    default) and the even aberrations - spherical aberration error, 4th-order astigmatism and tetrafoil
    (`fit_spherical`, `fit_astig4`, `fit_tetrafoil`) - on request; each is a switch of its own. Higher
    orders as RELION fits them are set by `odd_zernike` (5: the 5th-order odd terms) and `even_zernike` (6). The fitted optics are applied only when they are significant (`optics_apply` heldout, the default). The optics are fitted on the particles of one half set
    alone and must improve the fit of the other half set to its own half map, and vice versa, by at least
    `optics_min_z` (3) standard errors computed over micrographs. A fit to noise fails this test; a small real
    aberration passes it, however small its gain in percent. The page's Numbers card shows the held-out gain and its
    z-score.
  - `optics_apply` threshold: the optics are applied when the fit on all particles improves by `optics_min_gain_pct`
    (0.1 %). This rule does not test whether the gain is above noise, and it rejected the small real aberrations
    measured below; it is kept for comparison.
  - By default the optics are applied on the fly, without new stacks: every job that reads the particles corrects the
    images as it loads them (`optics_images`).
  - The fits score each particle against the flat (projection) CTF by default. With `ewald` set to +1, -1 or
    automatic they use the curved Ewald sphere instead: each frequency's two side bands are taken from the half maps
    above and below the central plane, with the same sign convention as the Ewald sphere correction of a 3D
    refinement. Automatic takes the sign of the refinement behind the poses, else the sign a CTF refinement behind
    the particles found (`ewald_check`), else this job's own check made before the fits.
  - After the per-particle defocus, three further terms of the CTF can be refined: `astigmatism` (per micrograph, or
    per particle about its micrograph's value), `phase_shift` (the phase shift of a phase plate, per micrograph or per
    particle) and `bfactor` (a B-factor and a scale per micrograph, relative to the median micrograph). Each is
    applied only when it passes a held-out test like the optics: it is fitted on the particles of one half set of
    every micrograph and must improve the fit of the other half set's particles by at least `optics_min_z` standard
    errors over micrographs. A per-particle value must also pass a second test, fitted on one half of the Fourier
    pixels and scored on the other half, and is pulled toward its micrograph's value by how well it is measured. The
    values are written into the particles' defocus (U, V, angle), phase shift, CTF B-factor and scale, which every
    later job uses and which RELION and cryoSPARC exports carry. The figure *Local CTF terms* shows the values per
    micrograph and the z-score of every test.
  - Corrections made by earlier CTF refinements are composed: a second CTF refinement fits what is left. To discard
    an earlier correction and fit it again from nothing (for example a beam tilt taken over from another data set),
    set the matching reset switch (`reset_tilt`, `reset_trefoil`, `reset_spherical`, `reset_astig4`,
    `reset_tetrafoil`, `reset_mag`). The reset applies to this job and to every job downstream of it; particles
    whose stacks already carry the correction (corrected stacks, a polishing) are corrected back first.
  - Measured: on TMV the optics improved the fit by 0.07 % (z 5.9), and applying them raised the map-model FSC over
    2.3–2.0 Å from 0.289 to 0.306. A second CTF refinement on beta-gal, CB1 and HCN1 gained 0.05–0.10 % (z 6.5–9.8)
    and improved the map-model FSC on all three. The threshold rule (0.1 %) rejects the optics in all four cases.
  - Beam tilt and trefoil are fitted per exposure group (`groups_from`): the particles' own optics groups when an
    imported set has several, otherwise the *Beam-tilt groups* of the Import movies job, otherwise clusters of the
    movies' beam shifts (`exposure_groups`). A beam tilt supplied with the groups (from a RELION file) is used as the
    starting value of the fit, or applied as given without a new fit (`given_tilt`). The page lists the beam tilt of
    each group by name, and an export writes one optics group per group with its fitted beam tilt.
  - `ewald_check` (on by default) reconstructs the particles three times at the refinement's poses with the fitted
    defocus: without Ewald sphere correction and with each of its two signs. The sign belongs to the map's hand, and
    the wrong one is worse than none. A sign is stored only when it improves on the uncorrected map and the other sign
    is worse by at least 3 standard errors of the FSC; a 3D refinement or Reconstruct with `ewald` set to auto (*From the
    CTF refinement* in the form) then uses it. The page also states the resolution below which a gain is expected, about
    sqrt(2 λ D) for a particle of diameter D. Measured: beta-gal (5,143 particles, 2.87 Å, D2): -1, 0.010 above
    uncorrected in the mean FSC near the resolution and 0.031 above +1 (3.1 errors), 4 s of a 24 s job; TMV (11,557
    segments, 3.3 Å without helical symmetry): +1, 0.009 above uncorrected and 0.024 above -1 (8.6 errors), 5 s of 41 s.
  - Presets: **Default** (defocus and optics), **Defocus only (fast)**, **Report even aberrations**, **Fit every measured term**
    (every fit a measurement supports - per-particle defocus, per-micrograph astigmatism, beam tilt, trefoil,
    magnification, even aberrations and the Ewald sign - each applied only when it passes its held-out test; not the
    per-particle astigmatism or the B-factor fit) and
    **Wide defocus search (micrograph CTF far off)**. The form opens on the preset used last for this job type. Afterwards, refine again with the CTF refinement job as *Particles*.
  - On one class of a 3D classification or multi-model refinement (`cls`), the job fits that class's particles
    against the class's half maps and passes on only those particles: a refinement that takes the job as
    *Particles* refines that class, also with poses from another job (a symmetry expansion gives the rows of
    these particles only). On a classification of symmetry copies, a particle belongs to the class of its
    best-fitting copy, as in the fit, and is passed on once. Particles that the classification left out as
    duplicates have no class and are not passed on; the summary states how many particles went on, how many
    are in other classes and how many had no pose. A CTF refinement of a whole refinement passes on every
    particle of its input. A CTF refinement job that holds every particle of a class's source, those outside the class
    with their old defocus, is read that way.
- **Particle polishing** (`Polish`; [wiki](/docs/wiki/polish)) estimates per-particle motion
  tracks and per-frame dose weights from the movies. It reuses the patch shifts of Motion correction and models the
  particles with the optics of the CTF refinement.
  - Polishing was measured by comparing a refinement continued on polished particles with the same refinement
    continued without polishing. The mean map-model FSC near the resolution rose from 0.645 to 0.677 for EMPIAR-12929
    (3.97 Å) and from 0.549 to 0.595 for EMPIAR-12034 (4.02 Å), and by 0.05 - 0.07 for random subsets of the
    EMPIAR-12034 particles refined to 4.25 - 4.47 Å. Refinements at 6.8 - 8.9 Å did not improve, and one at 8.6 Å became
    worse in a fixed mask. Polishing has no held-out test of its own.
    These gains were measured in the frequency band the tracks were fitted on. On frames of pure noise the track fit
    pulls each particle toward its half-set reference and reproduces that reference within the fitted band
    (EMPIAR-10204: map-model FSC 0.33 at 4 - 2.95 Å with no signal in the frames), so part of these gains may be
    reference bias. On EMPIAR-10204 at 3.0 Å, scored on shells the fit did not use, polishing gained 0.027 in map-
    model FSC.
  - Polish accepts a refinement at any resolution by default (`min_resolution_a` 0; a value refuses refinements coarser
    than it). For a refinement coarser than 4.5 Å the job warns (log and job page) that polishing gains have not been
    established on maps this coarse: compare the next refinement with the current one in the same mask, and keep the polished particles only
    when it improves.
  - Preset **Wider box** re-extracts the particles in a larger box (`box_a`). **Less memory** uses smaller GPU batches.
  - `box_px` writes the polished particles Fourier-cropped to this many pixels: the box in Å is unchanged and the pixel
    size becomes the box divided by `box_px` (a 480 Å box at 320 px: 1.5 Å/px). The default, 0, keeps the extraction's
    pixel size. A coarser pixel gives smaller stacks and faster refinements, but the Nyquist frequency (twice the pixel
    size) limits the resolution of every later refinement; the job warns when it is within 1.2 times the input
    refinement's resolution. The tracks and frame weights are still fitted up to the refinement's resolution
    (`max_res_a`), which sets the size of the half maps: `box_px` lowers the GPU memory only where the box is wider
    than that band needs.
  - `refocus_box_a` (experimental) multiplies each polished particle by its CTF in the box polishing works in and
    stores a smaller box of this size. Particles that were extracted or polished with CTF refocusing are polished the
    same way by default; `refocus_box_a` -1 turns refocusing off for them: the whole window (`box_a`, else the
    window of the refocused input) is written with the plain CTF, so CTF refinement, signal subtraction and the other
    jobs that refuse refocused particles take the polished particles.
  - Particle polishing chooses the padding of its half maps and its batch size from the free GPU memory: padding 2 and the set
    `batch` when they fit, else a padding of 1.75, 1.5, 1.25 or 1 with gridding correction (the job page then shows a
    warning with the projection error of each padding), and a smaller batch. Memory for the correlation surfaces of
    `warp` and `joint_rounds` is set aside. With several GPUs every GPU uses the padding the smallest one needs, so the
    polished particles do not depend on which GPU a movie went to, and a job that is run again keeps the padding of
    its first run when it fits. The run log lists the plan and the peak memory used. A job that does not fit even at
    padding 1 with one particle per batch is refused before it reads any movie; a coarser `max_res_a`, a smaller box
    or `box_px`, or a GPU with more memory then make it fit.
  - `gpus` distributes the movies among several GPUs, with the same particles as on one GPU. Beta-gal (EMPIAR-10204,
    24 movies, 4,604 particles) takes 1.6 - 2.0 min on one RTX A5000; GLP-1R (EMPIAR-10673, 223 movies, 29,614
    particles) about 6 min on one RTX PRO 4500 Blackwell. The time per movie is set as much by reading the movies
    (several reading processes run ahead of the GPU) as by the GPU work.
  - Setting `CELERIS_PROFILE_POLISH=1` in the environment writes the time of each stage (reading, frame correction,
    particle cuts, track fit, sums, writing) to the run log.
  - `warp` adds a smooth displacement field per micrograph and per half set, fitted to the particles against their own
    half map; particles held out of the fit select its grid size, up to `warp_max_grid`. It is off by default: on
    beta-gal and T20S it detected real motion but did not improve the map.
  - `joint_rounds` fits pose, track, defocus and displacement field together per micrograph. It is experimental and
    requires `warp`. On T20S the map-model mean FSC rose from 0.855 to 0.858; beta-gal was unchanged.
  - `defocus_frames` fits how each particle's defocus changes over the movie: under the beam the ice moves along the
    beam and tilts, so later frames are at another defocus than earlier ones. `plane` fits one surface per micrograph
    and per half set whose height, tilt and curvature (up to `defocus_frames_degree`) change smoothly over the movie
    (up to `defocus_frames_knots` time knots); `particle` adds a drift and a curvature over the movie for each
    particle (prior `defocus_frames_sigma_particle_a`). Only the change over the movie is fitted: the particle's mean
    defocus (from CTF refinement or `joint_rounds`) stays. A surface is kept only when particles left out of its fit
    gain, and a particle term only when frames left out of its fit gain; each frame's CTF is then corrected to the
    particle's defocus before the frames are summed. The surfaces are always fitted per half set, also with
    `warp_per_half` off. It requires `warp` or `motion` bayesian and is off by default. Warp (Tegunov and Cramer 2019)
    models the CTF of a movie on a grid in space and time during CTF estimation; here the change over the movie is fitted
    in particle polishing, per half set, against the refined map. On synthetic movies with a change of 300 Å from the first to
    the last frame the change came back within 22 Å rms. On apoferritin (EMPIAR-10216, 15,514 particles) and beta-gal
    (EMPIAR-10204, 79,066 particles) the two half sets reproduced the fitted changes (correlation 0.90 and 0.93 across
    micrographs), but the maps did not improve: the map-model FSC was the same or lower by less than 0.001, and the job
    took 22 % longer.
  - `motion` bayesian replaces the tracks with RELION's Bayesian polishing model: a position in every frame, with
    neighbouring particles of the same half set moving alike. Its three priors are fitted on a subset of movies and
    kept only when they also predict left-out frames better than the starting values. On the beta-gal tutorial data
    (24 movies) the map-model mean FSC after a 3D refinement rose from 0.721 to 0.723 (4 - 2.95 Å), and the polishing took
    47 s instead of 22 s. It is off by default and is not combined with `joint_rounds`, which fits the tracks.
- **Refinement rounds** (`RefineChain`) of a refinement repeats CTF refinement, polishing (with `warp` if requested) and refinement for up to
  `rounds` rounds, until the mean FSC over a fixed band in the starting mask improves by less than `stop_gain`. Each
  stage is an ordinary job. On beta-gal and T20S the first round accounted for all of the improvement, and later rounds
  lowered the map-model FSC against the deposited model even where the half-map FSC rose. When a model is available,
  judge the rounds by it.
  - It starts only from a **3D refinement**; other starting jobs are refused before any stage job is created.
  - Every round's refinement keeps the model settings of the starting refinement: symmetry, mask, local regularisation and the other
    refinement settings. For a filament it keeps every helical setting with the refined rise and twist, and continues
    from the previous map and poses (never from a new cylinder or lattice start). `refine_options` changes these
    settings for the rounds. If a round's symmetry check stays weak and the group is imposed in a new frame, the
    starting mask follows that round's shifts and rotation, so the FSC compares the same region in every round.
  - A helical start must run with `ctf` or `polish` off, because the reconstruction between the two steps cannot impose
    helical symmetry; enabling both is refused.
  - `scratch` is passed to every stage that reads particle stacks; a `scratch` value in `ctf_options` or
    `refine_options` takes precedence for that stage.
  - `ewald` sets the Ewald sphere correction of every round's refinement and of the reconstruction that polishing fits
    against: as the start (default), off, +1, -1, both, or auto. With auto, each round uses the sign that the round's
    CTF refinement measured with its Ewald check (`ewald_check`), and no correction when that check found no
    consistent sign. An `ewald` value in `refine_options` takes precedence for the refinements.
  - The best round is the one with the highest mean FSC among rounds whose half sets are not compromised. The job page
    and the publication report show that round's half-set label and how it was chosen.

Beta-gal: 3.00 → CTF refinement 2.93 → polishing 2.88 Å at a 340 Å box. Judge by the map-model FSC when a model is available.

## Gains by step

**Gains by step** (`AttributeGains`; [wiki](/docs/wiki/attributegains)) measures which step of a chain of CTF refinement, polishing and 3D refinement
improved the map. Its input is the last refinement of the chain (`refine`); it follows the chain back through the
refinements' poses and the CTF refinement and polishing jobs between their images, to the last refinement before the
first correction, or to the refinement given as `start`. Every step is reconstructed at fixed poses with the same
particles, half sets, mask (`mask`, by default the starting refinement's), symmetry and padding, and measured with the
corrected masked FSC over fixed bands. The page shows one row per step and one sentence. On 4,604 beta-galactosidase
particles from 24 micrographs of EMPIAR-10204 (D2; 3D refinement 3.07 Å, then CTF refinement, 3D refinement, polishing and
3D refinement 2.87 Å) the sentence read (job numbers left out): "CTF refinement gained +0.053 ± 0.008 in the mean FSC over 3.58-2.86 Å;
polishing +0.029 ± 0.003; realignment +0.007 ± 0.003. Together +0.089 ± 0.009 at fixed poses; the
refinements' own half maps gained +0.100 (residual +0.011, within the noise of the sum)." Against the deposited model
6CVM, the map-model FSC over the same band changed by +0.055 ± 0.009, +0.027 ± 0.002 and +0.006 ± 0.001. On 10,059
T20S proteasome particles of EMPIAR-10025 (D7) the same chain gave +0.171 ± 0.013 for CTF refinement, +0.068 ± 0.006
for polishing and +0.013 ± 0.005 for realignment over 3.43-2.75 Å.

- *Order*: with `order` corrections first (default), every correction is measured at the starting poses, and the
  realignment to the final poses comes last. With as run, each correction is measured at the poses it was fitted
  against, and each refinement's realignment where it happened. The steps interact, so the two orders split the same
  total differently; the page states the order used.
- *Noise*: the micrographs are divided into `groups` groups, and every state is reconstructed again without each group
  (a jackknife). Each gain is given with its standard error; a gain within `z_noise` standard errors of zero is marked
  as within noise. A step within noise did not change the map measurably on this data set.
- *Model*: with an atomic model (`model`, a PDB id or a file, or the Atomic model input), the map-model FSC over the same
  band is reported per step. As elsewhere in this guide, judge by the model when one is available.
- *Sum and residual*: the steps add up to the change from the first to the last state. The page also measures the
  refinements' own half maps in the same mask; the difference (residual) is what the refinements' reconstructions add
  beyond fixed poses, for example marginalisation.
- **Refinement rounds** runs this job at the end of its chain (`attribute`, on by default) from its start to its best
  round, as run, in its starting mask and band, and shows the same card on its page.

## Local and focused refinement

- **Local refinement** (`LocalRefine`; [wiki](/docs/wiki/localrefine)) refines a masked region within limits around the input poses (the defaults:
  20°, 10 Å), rotating about the mask centre (*Fulcrum* `fulcrum`; a point can also be picked on the
  map). The rest of the map is subtracted on the fly (`subtract`). By default the region's references are locally
  regularised (`local_reg`), with the strength of the local regularisation (`local_reg_choose` auto: held-out) chosen
  in each half set by a tenth of its own particles, left out of its maps while it chooses and put back once each half's
  choice holds for two iterations. Against deposited models in four regions (HCN1 cytoplasmic domain, CB1 receptor, one half
  of beta-galactosidase, a ribosome's small subunit) this default raised the mean map-model FSC in the top band by
  0.034, 0.011, 0.007 and 0.008 over no local regularisation (means of three random half splits), at up to 1.3 times
  the time. Preset **High resolution**
  adds pose marginalisation (`marginalize` 4), a per-particle contrast scale (`particle_scale`) and density-modified
  references of the region (`ref_denmod`, modified within the focus mask), with local regularisation off. Against deposited models in the refined region (mean
  map-model FSC in the top band) it raised the HCN1 cytoplasmic domain from 0.413 to 0.476, the CB1 receptor from 0.434
  to 0.482 and one half of beta-galactosidase from 0.495 to 0.543, at about 1.4 times the time. `insertion` (**How
  particles go into the map**) adds one soft final iteration as in 3D refinement; it is off and not in the presets:
  on the same three regions it changed the Standard result by +0.001 / -0.000 / +0.007 and the High resolution one
  by -0.005 / +0.001 / +0.005.
- **Particle subtraction** (`Subtract`; [wiki](/docs/wiki/subtract)) removes part of the map from each particle at its pose and
  CTF. The mask marks the region to keep (`mask_marks` keep: the map outside it is subtracted) or the density to
  remove (`mask_marks` remove: the map inside it is subtracted, such as a detergent micelle, a nanodisc or a Fab, and
  the rest of the particle is kept). Optional symmetry expansion (`sym_expand`), and re-centring on the region kept
  in a smaller box (`box`). Each image's model is made in a box twice the particle box and cut to it (`pad`), as the
  image was cut from its micrograph, so the CTF's spread of density near the edge does not wrap round the box. With
  `revert` the job gives back the original images of a subtracted particle set (or of a refinement, classification or
  selection of one), in their original box, with the poses carried back to it; no image is written. On a membrane
  complex in a micelle (90,992 particles), removing the micelle improved the half-map FSC of a refinement (3.54 Å
  against 3.64 Å) but not its agreement with the deposited model (0.661 against 0.662; receptor 0.353 against 0.388):
  judge a subtraction by the map against a model or by the region's map.
- **Symmetry expansion** (`SymExpand`; [wiki](/docs/wiki/symexpand)) creates one copy of each particle per symmetry operator. Then refine one subunit
  with Local refinement in C1 (`sym` C1, the default), or classify it with 3D classification.
- **Multi-body refinement** (`MultiBody`, experimental; [wiki](/docs/wiki/multibody)) takes one Create mask job per body. The bodies are refined against each
  other, and the principal motions are written as maps. For a body that moves so far that the consensus map hardly
  shows it, the experimental `seed` latent starts every body from fits into the maps of conformational groups, made
  from the coordinates of a **Modes3D** job given as the `latent` input.
- **Map tools** `operation` composite combines local refinements into one map.

### Sub-particles (localized reconstruction)

**Sub-particles (localized reconstruction)** (`SubParticles`; [wiki](/docs/wiki/subparticles)) treats one part of a large symmetric particle (a vertex
or a capsomer of a virus, a subunit of a Dn complex, a protein bound to some of the copies) as a particle of its own.
Each symmetry copy of the part is cut out of every particle image with its own pose, its own position in the image and
its own defocus, and the copies are reconstructed in a small box. The idea is that of localized reconstruction (Ilca et
al. 2015, RELION's localrec). Use it when the symmetric map blurs a part that breaks the symmetry, or when a large
particle limits the resolution of its parts through their different heights in the ice.

- Inputs: the refinement of the whole particles (`poses`: a 3D refinement, a class of a 3D classification, imported
  poses), optionally the particle images (`particles`), the map in the refinement's frame (`map`, default the
  refinement's) and a mask whose centre is a part (`mask`).
- *Sub-particle centres* (`vectors`): click *Pick on the map…* in the form and click the part on the map, or type
  x, y, z in Å (from the map's corner as ChimeraX shows a map at the origin; `origin` centre measures from the box
  centre), several parts separated by ";". "mask" takes the centre of the mask input; a Chimera marker file (.cmm:
  from the first marker to the last) also works. A centre within `snap_deg` of a symmetry axis is moved onto it.
- The point group (`group`) is the refinement's by default. A part on an n-fold axis (an icosahedral vertex) is one
  sub-particle per position (`unique`: 12 vertices, not 60), and each takes a random one of its n equivalent copies
  (`random_copy`), so that the sub-particles cover every view even when the refinement kept its poses in one
  asymmetric unit.
- *Sub-particle diameter* (`diameter_a`) sets the region kept by the subtraction, the mask and the automatic box
  (`box`: 1.5 x the diameter). `source` cuts from the micrographs (the box may reach past the particle box) or from
  the particle images (imported particle stacks).
- `subtract` removes the rest of the particle (the map's projection outside a sphere about the part, or outside the
  mask) from each sub-particle, scaled to the data as **Particle subtraction** does.
- `height_defocus` corrects each sub-particle's defocus by its height along the beam, with the sign `height_sign`
  (+1). A map of the wrong hand reverses the heights: comparing +1 and -1 tests the hand.
- Filters: the angle between the part and the beam (`min_angle_deg`, `max_angle_deg`), the distance between
  sub-particles of one particle in projection (`overlap_a`), boxes that leave the image (`inside`), a random subset
  of the particles (`max_particles`).
- `reconstruct` makes the localized reconstruction at the sub-particles' poses (map, half maps, mask, FSC set and
  half-set record, in `local_sym`, C1 by default). Every sub-particle stays in its particle's half set. Then refine
  the sub-particles (**3D refinement**: each half set starts from its own half map; C1 or the part's own symmetry),
  classify them in C1 (**3D classification**: a unique vertex, a partly occupied site) or refine them locally.

EMPIAR-10455 (human adenovirus type 26, box 1200 at 1.31 Å, imported RELION poses in I1; reference: EMD-8471, an
independent map of the same virus (not deposited with this EMPIAR entry), binned to 2.62 Å): hexon 1 from 3,000 particles, 180,000 sub-particles in a 192-pixel box, subtracted, localized reconstruction
in C1 (corrected masked FSC 0.143): 3.87 Å with the height correction (+1), 4.12 Å without it, 4.49 Å with -1; not
subtracted (+1) also 3.87 Å. A **3D refinement** in C1 of the +1 sub-particles from their poses (8 iterations, each
half set from its own half map) reached 3.65 Å. Each SubParticles job took about 2 min on one RTX 5090.

## Flexibility

- **Modes3D** (`Modes3D`; [wiki](/docs/wiki/modes3d)) computes the principal modes of variation of the density at fixed poses, with the
  reproducibility of each mode between half sets. The covariance of the density is estimated from the particles'
  second moments, its leading eigenvectors are the modes, and each particle's coordinates follow from one
  least-squares solve. Modes that do not reproduce are noise. Subtomogram particles (a subtomogram refinement as the
  particles) are fitted from their tilt images, every image of a particle sharing its one coordinate (see the
  subtomogram guide).
- **Variability maps & clusters** (`ModeMaps`) produces a volume series along a mode, maps in bins along it, clusters
  of the particles' coordinates as classes (for Select classes / 3D refinement), or a series along a path drawn in the explorer
  (`kind` path, `path`, `n_frames`).

### The volume explorer

A finished Modes3D or Variability maps & clusters job opens in the volume explorer. It shows the particles as a scatter
plot of their coordinates on two modes (in standard deviations), the map at the point under the pointer beside it,
and the controls on the right.

- *Explore*: as the pointer moves over the scatter plot, the map is updated immediately. The page computes mean +
  z × modes itself; on a graphics card each new map takes one frame. Click to fix the point, and click again to resume
  following the pointer. Each mode has a slider; *Reset to mean* sets every coordinate back to 0.
- Each slider shows the mode's half-set |cc| and labels the mode *reproducible* or *noise*. A mode below 0.5 does not
  reproduce between the half sets, so the change it describes is fitted noise rather than structure. The page states
  this when no mode reproduces.
- *Colour* the scatter plot by another mode, by cluster or half set, or by any particle value (defocus, pick score,
  and others).
- The map's display level is either one fixed density (*Fixed*, under which an emptying domain shrinks) or the level
  that preserves the volume of the mean map (*Same volume*). *By change* colours the surface by the difference from the
  mean: warm colours for more density, blue for less. *MRC of this map* downloads the map at the current point at full
  size, for ChimeraX.
- *Path*: click points on the scatter plot (or drag) to define a path, play or scrub along it, then *Save as a series*.
  This creates a Variability maps & clusters job that writes the maps along the path and a ChimeraX .cxc file that
  plays them.
- *Lasso* / *Box*: select particles (Shift adds to the selection), then *Make a Select*. With *+ Reconstruct*, a
  Reconstruct job of these particles at their poses, with gold-standard halves, is also created. In this way a region
  of the scatter plot becomes its own map.
- On a clusters job, the cluster table is shown below the explorer. Click a row to display the map at the cluster
  centre, or *Cluster maps in 3D* (in the bar above the plot; *Bin maps in 3D* for bins) to show the clusters'
  reconstructions together. *Map files* opens the job's map files in the standard map viewer.

### Artefact check of the modes

A mode that reproduces between the half sets can still arise from the data collection rather than from the particle,
for example from a CTF envelope that varies with defocus, from ice, from a view-dependent anisotropy, or from drift over
the session. Every Modes3D job (and every clusters or bins job, cluster by cluster) tests the coordinates of each mode
against the particles' own values, as far as the project contains them: defocus, astigmatism, water ring and ice
thickness, CTF fit resolution, micrograph, collection order, beam-tilt and optics groups, viewing direction and tilt
angle, pose confidence, contrast scale, pick score, 2D class and half set.

- Each mode receives one of three labels: *no association found*; *partly tracks* a value (3–10 % of its variance;
  check it); or *tracks* it (10 % or more: part of the mode, or above 50 % the whole mode, is probably an artefact).
  Spearman's r is given when the value is numerical. The share is measured above the level expected by chance, and the
  p values are corrected for the number of tests.
- Values defined once per micrograph (defocus without a tilted CTF, ice, astigmatism, collection order) are tested
  micrograph by micrograph, so that a mode that differs between micrographs for another reason is not attributed to
  defocus.
- The 2D class, the contrast scale and the pose confidence are shown but never flagged, because a real motion also
  changes them.
- A flag indicates that the map along that mode should be inspected before the mode is interpreted. An artefact and a
  motion of similar magnitude can be distributed over two modes; the side card then names the combination of modes
  that tracks the value.
- In the explorer, a flag is shown on the mode's slider (*artefact?* / *check*), the side panel has a short summary
  card, and the full table (every value per mode, its share, r with its interval, p) is at the bottom of the page. The
  job list shows the first flagged mode.

On simulated particles (20,000 particles per set, 60 micrographs, three seeds), a domain motion was never flagged. A
defocus-dependent envelope alone was flagged as tracking defocus in every run (|r| 0.78-0.83 for an envelope up to
B = 2,000 Å², 0.96 up to 5,000 Å²). Shared with a motion, the envelope up to 5,000 Å² formed a mode of its own, which
was flagged in every run (|r| 0.95), whereas the envelope up to 2,000 Å² formed no mode and nothing was flagged.
Density present only in near-top views was flagged as tracking the viewing direction, alone (71-72 % of the mode's
variance) and with a motion (71-73 %); alone, it also had the two weak modes that carried no signal (standard
deviation 2.4 % of the mean) flagged as tracking the viewing direction (25-28 % of their variance) in every run. With
the metadata shuffled, 1 of 27,000 modes was flagged (version 0.4.1; one RTX 4500 Ada GPU, the shuffled sets on one
RTX A5000).

### Model along a motion

**Model along a motion** (`ModelMorph`; [wiki](/docs/wiki/modelmorph)) fits an atomic model into each frame of a motion: a path drawn in the
explorer, a series along a mode, or bins along a mode (the `frames` input; a Modes3D job generates its own series along
`mode`). The model is best given as a **Fit model into map** or **Refine model in map** job that placed it in the
consensus map (`model_job`); a PDB id or file (`model`) may also be given.

- Before any frame is fitted, the job measures the model's fit to the frame nearest the mean (CC_mask at the frames'
  resolution). With *Dock the model* (`dock`) set to auto, a model that is not in that frame (CC_mask under 0.3), such
  as a PDB entry in its deposited frame, is docked there by the global search of **Fit model into map** (every
  orientation, both hands; about 2 minutes for a mitochondrial ribosome model at 8 Å). If the model fits the mirrored
  hand, every frame is mirrored so that model and maps agree, and the job page says so. A model that still does not
  fit (CC_mask under 0.2) is refused before anything is fitted, and a first frame that ends under 0.2 stops the job.

- The fit starts in the frame nearest the mean (the consensus map, in which the model was fitted) and proceeds outwards,
  each frame starting from the model of its neighbour. In every frame, compact domains of the model are first moved as
  rigid bodies against the frame low-pass filtered to twice its resolution (*Rigid bodies first*, `rigid_bodies`: 2,
  then 4 bodies in the first frame, 2 in the following frames). The whole model is then refined with its geometry
  restraints and an elastic network. A rigid-body move that worsens the fit at the frame's own resolution is reverted,
  and the job's history records this per frame.
- *Elastic network weight* (`elastic_weight`) controls stiffness. A weight of 0 lets the model follow every feature of
  a noisy frame; a larger weight keeps the bodies rigid. By default the network distances are those after the frame's
  rigid-body stage (`elastic_to`), so that domains keep their shape while their contacts can change.
- The frame resolution (`resolution_a`; 0 means the resolution at which the modes' half sets agree) sets the low-pass
  filter of the map target. A motion of a few Å requires frames that resolve it.

Outputs:

- `morph.cif` (one model per frame) and per-frame PDB files with each residue's displacement from frame 1 in the
  B-factor column;
- `morph.cxc`, a ChimeraX script that plays the models with the frame maps (open it from the job folder);
- `displacement.csv`;
- the rigid bodies of the motion (derived from it, or set with `domains` as chains or residue ranges), each with its
  rotation, screw axis and shift relative to the largest body;
- hinge residues, where the chain passes from one body to another and bends. Other bent segments are listed
  separately; at 6 Å many of them are noise of the fit;
- CC_mask and Q-scores per frame;
- what changes between frames (`contacts.json`, `contacts_f01_fNN.csv`): the interfaces between rigid bodies and
  between chains in every frame (buried area, ΔG, hydrogen bonds, salt bridges), the residues that move most, and the
  hydrogen bonds, salt bridges and contacts gained or lost from the first frame to the last and between each end and
  the anchor frame.

The page plays the models through the frames; *Model* switches the model between *Secondary* (the cartoon with helices
and strands), *Ribbon* (one tube through the backbone) and *Side chains* (the cartoon with every side chain in sticks,
moving with the frames; not offered for a very large model, whose page trace holds the backbone only).

The page's *What changes* card compares any two frames, and *Frame by frame…* lists every step. Bonds and interfaces
follow the rules of the Interfaces job (PISA's: a hydrogen bond at most 3.89 Å with its angle and capacity tests, a salt
bridge within 4 Å); contacts follow the 3D studio's (van der Waals overlap of at least −0.4 Å). A bond counts as gained
or lost only when it is absent from the other frame by at least 1 Å more than its cutoff. A row centres the 3D view on
its residue or pair and draws the pair as a dashed line that follows the motion.

Whether a change is real depends on how the frames were made. With `frame_kind` bins on a Modes3D input the job queues
a ModeMaps job of `n_bins` bins along the mode, fits each bin's half map, and fits the anchor bin's other half map as
well: the two fits of one bin give the noise floor, every change is given as a multiple of it, and a change below it is
marked *within noise*. A series (the default, a fast preview) has no such halves: its result says "not cross-validated,
no noise floor", and only changes carried by the backbone count. *Remake with reconstructed frames* on a series job's
page makes the bins job with the same settings. A **Landscape and pathway** job as the `frames` input gives its
states as the frames (their own reconstructions with half maps, in the order of its route): the fit is cross-validated,
each comparison is labelled "state i (p %) → state j (p %), ΔG ± error", and the page shows the landscape with the
frames on it. Frames at worse than 4 Å do not place side chains: side-chain hydrogen
bonds and salt bridges are hidden by default there and marked *model only*. The card repeats the job's warnings, such as
a motion that does not reproduce between half sets.

The job page plays the frames with the model coloured by the displacement of each residue (or by the step from the
previous frame, by body, or by the fit per residue).

Two warnings may appear. The first names frames that fit clearly worse than the others, and modes along which the
frames move but which do not reproduce between the half sets; a model fitted to a noise mode also moves, and its motion
has no meaning. The second reports a jump. A mode is linear, so a motion larger than the resolution appears in its
frames as density fading out in one place and in at another, and the model then moves abruptly between two frames
instead of continuously.

Performance on a simulated hinge (one beta-gal domain, PDB 6CVM, turned from 0 to 15° in 11 frames): from frames given
as maps without noise and started from the middle frame's true model, the job recovered the turn with a mean error of
0.05° at 4 Å and 0.27° at 8 Å and identified the hinge residues (from the unturned model: 0.08° and 1.58°); on noisy
8 Å frames it can fail on individual frames. Through simulated particles and Modes3D (40,000 particles, 8 Å) it
identified the moving domain but underestimated the amplitude: a series along the mode gave 5.9° of 12.3° (version
0.4.2, one RTX 4500 Ada GPU). A linear mode represents a rotation only to first order, so frames along a mode can
underestimate the amplitude of a motion. Treat the angles as approximate and larger turns as underestimated; the
domains are the reliable result.

### Landscape and pathway

**Landscape and pathway** (`StatePathway`; [wiki](/docs/wiki/statepathway)) reads the particles' coordinates along the reproducible modes of a Modes3D
job (the `latent` input) as a population. It finds the states (regions of the coordinates
where particles accumulate), measures how many particles each state holds with an error, finds the dips in particle
density between neighbouring states and the free energy along the route that joins them, and reconstructs the
states. Given an atomic model, it measures which chains' density each state holds and queues a **Model along a
motion** job that fits the model into the states' maps and reports what changes between them.

- The result is stated as populations: each state's share of the particles with its error, and their ratio. The same
  numbers expressed as free energies, G = -kT ln p (in kT and kcal/mol), are in the details. They assume that the
  particles were in equilibrium before plunging and that the cooling froze that ensemble (the equilibrium-quench
  assumption); the job does not test it. The page lists this and its other assumptions in a folded box.
- Only modes that reproduce between the half sets are used (`modes` names them; `allow_unreproducible` overrides
  this). The other modes are listed with the reason they were left out.
- Each particle's coordinate is a noisy measurement. Its noise comes from the variability job's posterior and is removed from the density by deconvolution (`deconvolve`). Without it, dips come out
  shallower and close states merge; the landscape figure shows both curves.
- A dip between two states is a dip in the density of particles along the coordinates, not a kinetic barrier: it
  gives no rate, and a coordinate that misses part of the motion makes it shallower.
- Errors come from a bootstrap over micrographs (`bootstrap`) and from the two half sets fitted separately; the larger
  of the two is reported. Each bootstrap replica and each half set draws its own boundaries between the states, so
  where a boundary falls is part of the error. The page says how many replicas, and whether each half set, find the
  same states.
- Measured: on 20,000 simulated particle images of three states with known populations 0.599 / 0.301 / 0.100 (box 64
  at 4 Å/pixel, CTF and noise at a signal-to-noise ratio of about 0.4, Modes3D solved on them), the job along mode 1
  gave 0.601 ± 0.004 / 0.298 ± 0.004 / 0.102 ± 0.002, ΔG 0.70 ± 0.02 and 1.77 ± 0.03 kT (true 0.69 and 1.79 kT) and
  the order B - A - C without a direction until state B was anchored. Over the two reproducible modes (2D) the
  populations were 0.603 / 0.297 / 0.098 and ΔG 0.71 ± 0.02 / 1.82 ± 0.03 kT; there the deviations from the true
  values reach 1.3 times the reported errors (version 0.4.1).
- A basin is a state when its dip is at least `min_barrier_kt` and twice its error and it holds at least
  `min_population` of the particles. The job also counts the states at other dip floors and smoothing widths and gives
  the populations if a boundary lay anywhere where the density is within 0.25 or 0.5 kT of the saddle. The first line of
  the page names the choices that would change the number of states.
- Each state's core particles (probability at least `core_probability`) are reconstructed at their poses with half
  maps (`reconstruct`; FSC files per state), and they are the classes of the job's table, so a **Select** or
  **3D refinement** takes a state like a class. The table separates the core particles (the reconstruction) from the
  state's population (the landscape). The core FSC is selection-dependent: the cores were chosen with coordinates of a
  model solved on both half sets.
- With an atomic model (`model`, or a **Fit model into map** job as `model_job`), the model is docked once into the
  mean map (or placed by its fit job) and that one placement is put into every state's map, low-passed to the latent
  maps' resolution. Per chain and state the page gives the mean density in the chain's zone relative to a typical
  chain (absent: below `occupancy_threshold` of the chain's highest level, or below a quarter of a typical chain) and
  the share of its atoms inside the state map's contour. No model is fitted per state here: that is the job of
  **Model along a motion**.
- The models of the states: a job given a model queues a **Model along a motion** job on its states (their
  reconstructions in the route's order, `elastic_weight`, `iters` and `rigid_bodies` passed on), which starts when
  the pathway has finished: cross-validated fits against each state's half maps, a noise floor, rigid bodies and
  hinges, and the hydrogen bonds, salt bridges and contacts that change from state to state, each step labelled with
  the two states' populations and the free-energy difference. *Models of the states* on the page makes such a job for
  a pathway run without a model (or with another one). A pathway made with its own models keeps them and
  shows them.
- For a Modes3D job each chain's density along the path is exact (the map is linear in the coordinates) and is drawn
  in the route figure; below zero, or outside the range of the measured coordinates, the map is extrapolated.
- Symmetry copies: a Modes3D job solved at the poses of a **Symmetry expansion** job (for example C3 copies of a
  trimer, with the Modes3D in C1) gives a landscape over the copies, one point per copy. Solve that Modes3D job with
  a mask on one subunit (a **MaskCreate** job on one subunit's density, away from the symmetry axis): copy k then
  measures subunit k, and the populations are shares of the subunits. The copies of one particle share its half set
  and its micrograph, so the bootstrap resamples them together and the errors are not those of independent subunits.
  The job measures how much the Modes3D mask overlaps its own symmetry-rotated copies and warns when it covers the
  whole particle (the copies would then repeat each particle in rotated frames). The table holds one row per copy:
  a **Select** of a state keeps the copies in it, and Class3D or LocalRefine continue from those copies.
- Order and direction: the states are connected by their distances in the latent space (the minimum spanning tree
  of the distances between the states' centres), or in the order given in `route_order`. Between two connected states
  the route is a straight line; the free energy is read along it and reported, and does not choose the connections.
  The order has no direction, because an equilibrium ensemble has no arrow of time. A direction is given only by the user: *First state*
  (`anchor_state`) or a chain whose density marks one end (`anchor_chain`). The page's anchor control recomputes the
  direction without running the job again.
- A 3D classification of the same particles (`class3d`) is compared with the states (shared particles per class and
  state, normalised mutual information: 0 independent, 1 the same partition); the job does not force them to agree.

## Final map

Refinements sharpen their own half maps (`sharpen`, `local_res`, `mtf`), so a separate job is usually unnecessary. For
further processing, see [the shared guide](guide-shared.md):

- **Sharpen and local resolution** with a different mask or B-factor ([wiki](/docs/wiki/sharpen));
- **Density modification** ([wiki](/docs/wiki/densitymodify)): a more interpretable map for model building, with a cross-validated FSC. Beta-gal against
  6CVM: map-model FSC 0.5 improved from 3.03 to 2.83 Å;
- **Map vs model validation** with an atomic model.

## Score particles against a map

**Score particles against a map** (`MapScore`; [wiki](/docs/wiki/mapscore)) scores each particle against the map and against phase-randomised
controls. Its page sets a threshold (default: 5 % of the controls pass) and can exclude 2D classes; *keep* creates a
Select job. The removed particles are weak: on INX-6, a refinement of the 15k removed particles reached 4.25 Å,
against 3.97 Å for 15k random particles.

## Particle sieve

**Particle sieve** (`Sieve`, based on CryoSieve; [wiki](/docs/wiki/sieve)) takes a finished refinement and estimates, for
each particle at its pose, how much of the map's high-resolution signal it contributes. Each round proceeds as
follows:

1. The lowest-scoring share of each half set is removed (`remove_share`, 15 % per round).
2. Both halves are reconstructed at the fixed poses.
3. The corrected masked FSC is measured in one mask (`mask`: by default the refinement's own, the same in every round).
4. The high-pass limit of the score is raised (`highpass_start_a`, `highpass_end_a`).

The rounds continue until `patience` rounds give no better map. With `choose` best, the rounds are compared in order with the
best round so far: a round replaces it when its mean FSC in the top band is higher by more than 0.001 and its resolution
is at most 0.5 % coarser than the best round's and than the full set's (measured by the same FSC as the full set). With `choose` smallest, it keeps the smallest
set that is as good as the full set.

- *Half-set independence*: each half set is split in two, and a particle is scored against the map of the other quarter
  of its own half set. It is never scored against a map that contains it or against the other half set's map. Scoring
  against the other half set's map made the half maps share noise: on a simulated set, the FSC rose round after round
  while the FSC of the map to the ground truth fell. The FSC of every round is therefore a gold-standard FSC, and the
  rounds are compared by it.
- *Angular coverage*: removing particles can deplete rare views. Every round reports the cFAR. If it falls, run the job
  again with `keep_views`, which removes the same share from every viewing direction.
- *Next step*: refine the kept particles (**3D refinement** with this job as its particles; they start from these
  poses, and each half set from its own half map). When an atomic model is available, judge the kept set by the
  refinement against it. A sieve that only matches the full set with fewer particles is still useful (faster
  downstream jobs, a cleaner set); a sieve that lowers the agreement with the model is not.
- *Measurements* (each set refined in the same way from the same poses and judged against the deposited model):
  - beta-gal, 30,000 particles: all particles 2.78 Å; the kept 18,424 2.75 Å, with closer agreement with the model; a
    random 18,424 2.84 Å. `choose` smallest kept 11,314 particles at 2.81 Å, with slightly lower agreement with the
    model than all particles.
  - CB1 (preferred orientation), 91,000 particles: all particles 4.17 Å; the kept 40,370 4.18 Å, with equal agreement
    with the model; with `keep_views`, 29,362 particles at 4.17 Å with slightly closer agreement. Random sets of these
    sizes gave 4.34 and 4.47 Å.
- *Comparison with **Score particles against a map***: that job keeps particles that match the map better than
  phase-randomised controls, and thus identifies junk. The sieve ranks good particles by their contribution at high
  resolution.

## Reconstruct from poses

**Reconstruct from poses** (`Reconstruct`; [wiki](/docs/wiki/reconstruct)) computes a map with gold-standard halves and the full FSC set from given
poses, without refinement. Applications: template-matching picks (`min_fit` keeps those above a z-score), poses
imported from RELION or cryoSPARC (**Import particles**), and checks of a subset or a class (`classes`).

- `local_reg` (off by default) applies the local regularisation of the 3D refinement to each half map, each half from
  its own map. The job writes half1_lr.mrc, half2_lr.mrc and local_reg_res.mrc; the FSC, the resolution and map.mrc
  remain those of the unfiltered halves. A **Local refinement** or **3D refinement** continued from the job starts each
  half set from its own regularised half map, and the half-set record names this start.
- `soft_final` 1 (off by default) adds one pass after the reconstruction: each half set is searched locally against
  its own half map (step `soft_step_deg`), and each particle is inserted at all its likely orientations, weighted by
  their probability. The maps, the FSC and the mask come from this pass; the poses written stay the input's. At the
  poses of a standard 3D refinement, map-model FSC in the top band rose on beta-gal (0.521 → 0.533), T20S (0.614 →
  0.623) and HCN1 (0.525 → 0.533), and did not change on CB1 (0.482 → 0.482) and INX-6 (0.469 → 0.468); the pass
  took 6–71 s. A 3D refinement with **How particles go into the map** set to one soft final iteration gained more on
  each of these sets. The pass is not combined with `ewald`, per-particle defocus, `reweight` or `wiener`.
- `ewald` corrects the curvature of the Ewald sphere (see 3D refinement, Reconstruction). both reconstructs without
  correction and with each sign at the same poses, measures the three in one mask and keeps the best; the job writes
  ewald_fsc.png and reports whether the gain exceeds the noise of the FSC. Beta-gal at 3D refinement poses (5,143
  particles, D2): 2.882 Å without, 2.904 Å with +1, 2.867 Å with -1; map-model mean 3.5–2.8 Å 0.639 / 0.619 / 0.647.
- `particle_weights` (off by default) weights each particle by a relative B-factor fitted at its pose against the map of
  the other quarter of its own half set (see 3D refinement, Reconstruction); the quarter maps are masked with the
  job's mask or, without one, the mask of the refinement that made the poses. The particle table gets the column
  weight_b. Not combined with `soft_final`. At the poses of a 3D refinement, map-model FSC mean: beta-gal
  0.538 → 0.542 (weights given to random particles: 0.535), apoferritin 0.693 → 0.698 (0.681).

### Omit composite map

At template-matching poses the half maps share the template's bias within the search band, so their FSC there says
nothing about the particles. `omit_composite` (off by default) asks region by region whether the particles hold a
region without the template: the atomic model in the template map's frame (`omit_model`; empty: the model a map from a
model was made of) is cut into segments of `omit_segment` residues (`omit_chains`, `omit_residues`), the picks' poses
are refined on the micrographs against the template without each segment (starts moved by `omit_jitter_deg`), each
segment's region (`omit_radius_a` around its atoms) is cut from its own reconstruction, and the regions are stitched
into composite_omit.mrc with its half maps. Per segment the job reports the density left in the omitted region against
a control arm refined the same way with the full template (1 - Omega: near 1 when the particles hold the region, near 0
when only the template did), and the composite's FSC beside a control with randomised phases past
`omit_control_a`. Each segment costs one refinement of every pick and one reconstruction; `omit_max_segments` limits
their number. Before the main reconstruction the job refuses a model it cannot read, a selection without residues,
a model that does not sit in the template (fit it into the template map with **Fit model into map** first) and a
symmetry other than the template search's; the map at the template-match poses is written before the omit arms run.

What the omit composite does not show:

- Bias in detection. The picks are those the full template found; only their poses are refined against each omit
  template. A pick that only the omitted region made detectable stays in every arm.
- A template-free region. The omit template still holds part of the region's density (template_leak in the table;
  0.18 - 0.28 of the full template's on beta-galactosidase), carried in from neighbouring atoms by its low-pass.
- The structure's resolution. The composite's FSC is regional: small masked regions, both halves aligned against the
  same templates. Its control corrects the masks' own correlation, not the shared templates, so the mask-corrected
  number can be finer than the whole map's (beta-galactosidase: 2.75 Å against 2.95 Å).
- Sensitivity for large particles. Leaving out a few per cent of the template does not move real particles' poses
  (0.01 - 0.04° on beta-galactosidase), so 1 - Omega near 1 is expected there; the test is sensitive where picks are
  mostly fits of the template to noise.

## Balance viewing directions

**Balance viewing directions** (`RebalanceViews`; [wiki](/docs/wiki/rebalanceviews)) reduces the number of particles in over-represented viewing directions.

The job is experimental, and every run warns that it is. Against the truth of the simulated set below, the map from
all 6,000 particles stayed closer than the rebalanced one (correlation 0.958 against 0.938; a random subset of the
rebalanced size gave 0.872). A higher cFAR after rebalancing is therefore no evidence of a better map.

- The views of a refinement (or of one class, or of a selection) are binned on the sphere (`bin_deg`). Opposite and
  `sym`-related directions count as one view; the symmetry is set by the user.
- Each bin keeps at most `cap_percentile` of the counts of the occupied bins, or `cap_count` particles with cap count.
  A bin above the cap keeps its best-fitting particles (`keep` best) or a random subset.
- Every particle keeps its pose and half set, and both halves are capped in the same way.
- The job creates a Select job of the kept particles. Give it to **Reconstruct from poses**, then compare the directional
  FSC (cFAR, sphericity) and the resolution with those of the full set and of a random subset of the same size.

Rebalancing helps only when the other views are present but sparse. A direction with no particles remains empty; only
additional data (for example a tilted collection) fill it. On a simulated particle with 80 % of 6,000 particles within
12° of one view, all at fixed poses (box 64 at 3 Å):

- all 6,000 particles: 10.7 Å, cFAR 0.60, correlation with the ground truth 0.958;
- rebalanced with an 85th-percentile cap, 1,179 kept: 11.3 Å, cFAR not measured (the FSC of more than half of the
  cones is too noisy at this size), correlation 0.938;
- 1,179 random particles: 11.3 Å, cFAR not measured, correlation 0.872.

Against the ground truth the rebalanced map has the most even directional FSC: its cones about the crowded view are as
good as the others, while those of the full set's map are 3 % worse. Its cFAR is not higher than the full set's here:
in a map this small and at this resolution the FSC of each cone is noisy, and isotropic half maps read about 0.45.

The percentile cap reduces the preferred view to the size of the other bins. To keep more of it, use cap count.

### Experimental settings for preferred orientation

These settings are off by default and left out of the New job forms; the Python API and MCP still set them, and a
copied job keeps its value. None of them brought the map closer to the
ground truth on synthetic sets with a known answer (the numbers are in [preferred-orientation.md](https://github.com/dzyla/celeris/blob/main/docs/preferred-orientation.md)). A job run with
one of them reports it in its warnings.

- **Reconstruct from poses** `reweight` / `reweight_gamma`, and the 3D refinement's `rebalance`, down-weight particles
  in crowded views. At the true poses, the correlation of the map with the ground truth decreased (cc 0.958 → 0.951 /
  0.947). In a refinement the cFAR rose while the map became worse. Use Balance viewing directions (above) to measure the
  cost of the view distribution.
- 3D refinement `anti_trap` penalises poses in crowded views. It moved poses away from a real preferred view: the share
  of particles more than 10° from their true pose rose from 0.22 % to 6–10 %.
- Sharpening `anisotropic` and the refinement's `anisotropic_sharpen` filter the map cone by cone from the directional
  FSC. The result was neutral to worse against the ground truth.
- Sharpening `pocs` (`pocs_iters`, `pocs_cone_angle`) fills a missing cone of the half maps using the mask, positivity
  and the user-given symmetry. It refuses to run when the directional FSC shows no single missing cone. Its resolution
  is not a validated value: the two halves share these constraints, so their FSC rises by construction. On a synthetic
  30° missing cone, the half maps' FSC crossed at 8.1 Å instead of 10.3 Å after 50 iterations (6.5 Å after 200), while
  the map's agreement with the ground truth decreased (FSC 0.5 at 10.9 Å instead of 10.6 Å). The FSC card states
  "Half-set separation not assessed". Judge such a map against a model.

## Particles vs resolution

**Particles vs resolution** (`ParticleCurve`; [wiki](/docs/wiki/particlecurve)) computes the Rosenthal–Henderson plot of the user's own data. Its input is
a refinement (any job with 3D poses, or one class of it, as for **Reconstruct from poses**). It reconstructs random
subsets at their fixed poses over a logarithmically spaced series of particle counts (`n_counts`, `min_particles`;
`draws` random subsets per count). Every subset is evaluated in the same mask (`mask`), with the same corrected masked
FSC and symmetry, and each particle stays in the half set in which it was aligned. The job plots 1/d² against ln N;
the slope m gives B = 2 / m. Use it, rather than an estimate, before deciding whether to collect more data.

- *Linearity*: check first whether the curve is straight. A curve that flattens at high N indicates that additional
  particles do not improve the map. On a difficult data set this is often the most useful result: look for
  flexibility, junk or mixed states (**3D classification**) before collecting more data. The page compares the two
  halves of the curve and reports the effect of the last doubling of the particle number.
- *Predicted particle numbers*: the table gives N for standard target resolutions and for `target_a`, each marked as
  interpolation or extrapolation. Extrapolations assume that the line continues; the column fitted to the high-N part
  alone is the more conservative estimate. A target beyond Nyquist is marked, because it requires a finer pixel size,
  not only more particles.
- *Fixed poses are optimistic at small counts*: the poses were determined with all particles, so a small subset's map
  is better than a refinement of that subset alone would give. Measured: 0.3 Å at 250 particles on beta-gal, and about
  1 Å at 400 to 10,000 particles on HCN1; B decreased from 115 to 98 Å² on beta-gal and stayed within its error on
  HCN1. `refine_subsets` refines the subsets of the first draw to measure this effect on the user's data (much
  slower). Each refinement starts from randomly perturbed poses (`refine_perturb_deg`) and maps low-pass filtered to
  8 Å, and the same refinement of the full set serves as the control.
- *Points used in the fit*: counts whose resolution is close to Nyquist (`nyquist_margin`) or coarser than `low_res_a`
  are excluded from the fit and marked on the plot. If the full set is close to Nyquist, set a finer `max_res_a` (the
  default limit is 0.75 × the resolution of the poses job, to keep the box small).
- *The two B-factors*: B from this curve describes how resolution scales with the number of particles, whereas
  **Sharpen**'s B is a fit to the map's amplitudes. They measure different quantities and usually differ, so the page
  shows them separately.
- *Counting*: N is the number of particles as given, after removal of duplicates. Symmetry-expanded inputs count each
  particle once. The page reports the number of asymmetric units, which shifts the intercept of the line but not B. The
  theory's ln d term (of order d² in B) is retained, as is usual for this plot.

## Best micrographs

**Best micrographs** (`BestMicrographs`; [wiki](/docs/wiki/bestmicrographs)) identifies the micrographs that contributed the good particles of a
refinement. Its input is the refinement (or one class of a 3D classification, or a Select job of one). For each
micrograph it reports the number of good particles, the number of picks, the share of picks retained and their quality
(`rank` quality: the sum of each particle's fit to the map as a percentile, or P(real) from a **Score particles against
a map** job given as `scores`), together with the micrograph's CTF fit, defocus, ice, motion and pick scores.
Micrographs are ranked by the number of good particles, and a slider on the page selects the best n.

- *Concentration of good particles*: a curve of the cumulative good particles over the ranked micrographs, and the key
  numbers: how many micrographs hold 50, 80 and 90 % of the good particles, and how many contributed none.
- *Resolution of the best n*: a line fitted to 1/d² against ln N (as in **Particles vs resolution**) predicts the
  resolution for any n. With `measure` on (one GPU), the job also reconstructs the particles of the best micrographs at
  the refinement's poses for a series of n (`n_counts`), together with the same number of particles from random
  micrographs (`random_draws`). This compares the best micrographs with arbitrary micrographs at the same particle
  count. The line is fitted to the random points. Without them, it uses the B of a **Particles vs resolution** job on
  the same poses, or otherwise the map's Guinier B. Fixed poses are optimistic for small sets, equally for both
  comparisons; only a new refinement of the subset gives its actual resolution.
- *Using the best n*: *Make micrograph set* defines this job's set as the best n (`n_best`; with 0, every micrograph
  with at least `min_good` good particles). **Pick**, **Pick by hand, then train**, **Learned picking** and
  **High-resolution template matching** accept the job as their micrographs input, as they accept a **Curate
  micrographs** job. *Make particle subset* creates a Select job of the good particles on these micrographs, with the
  refinement's poses; *Refine these* also queues a **3D refinement** of it. Once a started job uses the set, any change
  creates a new Best micrographs job.
- *Sources of good particles*: for each feature (ice, water ring, CTF fit, defocus, astigmatism, CTF tilt, total and
  early drift, local motion, pick score, P(ice), acquisition order, and EPU grid square, hole and shot from the movie
  names) the job reports the median number of good particles per micrograph in bins, the range holding 80 % of the good
  particles, a rank correlation, and the fraction of the yield it explains on held-out micrographs (5-fold
  cross-validation), as well as a shallow decision tree on the best features. When no feature explains at least 5 %,
  the page says so; micrographs should then be ranked by their yield, not filtered by limits. When a feature does
  explain the yield, the page suggests limits that lose at most 5 % of the good particles. *Curate with these limits*
  queues a **Curate micrographs** job (for review) with these limits, and *Use as Live particle filter rules* applies
  them to the Live session's particle filter. Correlation does not imply cause: thick ice and a poor CTF fit often occur together.
- *Purge*: micrographs with fewer than `purge_below` good particles (and, with `purge_outside`, every micrograph outside
  the set) can be purged to save disk space.
  - The job itself performs only a dry run: files, size in GB, and what would be refused and why.
  - On the page, the histogram threshold adjusts the selection. Typing the number of micrographs moves their files
    (micrograph, particle stacks, previews; raw movies only when ticked) into `Purged/` with a manifest. No file is
    deleted at this stage: *Restore* moves them back, and *Empty (delete)*, confirmed by typing the number of files, is
    the only permanent deletion.
  - Files outside the project, links, files owned by another user, read-only disks and running jobs are refused, and a
    cluster node never purges.
  - The catalog marks the micrographs as purged. Existing maps, poses and tables are kept, new movie jobs exclude these
    micrographs, and re-extraction or polishing of their particles is refused with an explanation of what to do.

## Particles on their micrographs

**Place molecules** (experimental) puts the map of a refinement back on the micrographs at every particle's pose and draws it as a 3D
scene with the micrograph as a plane; it checks the poses against the micrograph and writes residual micrographs with
the placed particles subtracted, where particles that were not placed stand out. The settings and measured numbers are
in the subtomogram guide's **Place molecules** section, which describes both kinds of data.

## Live mode

Open **Live** from the ⋯ menu of the top bar to process movies during data collection. The Live button turns green while
the session runs. Each stage has ▶ / ❚❚ / ■ controls and an *auto* switch. Click a card to see the job's page or
⚙ to open its settings. For tilt series, see [Live: processing during collection](guide-sta.md#live-processing-during-collection).

### Choose a route

Both [Live routes](/docs/wiki/live) start with Import movies, Motion & CTF, Micrograph gate, Pick and Extract.

- *Classical* is the default. After extraction, the Particle filter, 2D classes, Select classes and Ab initio stages
  produce the selection and starting map for Refine. You can use **TemplateMatch** as the picker on this route too.
- Choose *Template poses* to go directly from Extract to Reconstruct and Refine. On the Pick card, select an
  existing **TemplateMatch** job or choose *3D map (TemplateMatch)* under *New picker* and click *Set up…*.
  Supply a map job (`template`) or an MRC file (`template_file`), set the template symmetry (`sym`) and particle
  diameter in Å (`diameter_a`), and leave `mode` at *fast* for the cascade search. The picker saves positions,
  poses and defocus for each micrograph as it arrives. **Extract** follows the picks and uses this job as its
  default source of poses.

On the *Reconstruct* card, set *Next round after* to the number of additional particles and *Or every (s)* to the
time interval. Either starts another reconstruction when new particles are available. The map uses the picker's
symmetry by default. Keep `pose_defocus` on to use each pick's defocus. Set `min_fit` to a minimum matching z-score
to restrict the reconstruction without changing the picks. Continuous **Refine3D** starts from the map and poses
of the best reconstruction. Each later round uses the newest reconstruction's particle set and starts
from the best refinement so far. Choosing *Apply to all and re-extract* starts fresh reconstructions and
refinement on the replacement extraction. Stop active stages after Extract before switching routes.

The template-bias warning lets the session continue. Density present in the search template is expected in a map
made at its poses. To test a feature, repeat the search with that region omitted (`omit_sphere`) and check whether
the density returns in the [baited reconstruction](/docs/wiki/templatematch).

### Monitor the incoming micrographs

The Motion & CTF card shows the latest corrected micrograph and its CTF fit. For Pick, DeepPick and TemplateMatch,
the Pick card overlays picks on the latest micrograph searched and reports the micrographs picked, total picks,
picks per micrograph and threshold. The two previews can show different micrographs while picking catches up.

- **Micrograph gate**: the Pick stage takes only the micrographs that pass it. By default the session makes a
  **Curate micrographs** job in the mode *The micrograph panel* on the Motion & CTF job: the gate then follows the
  limits and the micrographs kept or left out by hand on that job's micrograph panel (Motion & CTF page, *Every
  micrograph*; *Set limits…* on the card opens it). The card shows how many micrographs pass, the limits, how
  many each limit leaves out, and how many pass although flagged (astigmatism over 2,000 Å by default).
  - A limit changed on the panel applies at once to every micrograph that has not been picked yet, also in a picking
    job that is already running. A micrograph that was held back and now passes is picked at the next pass.
  - Micrographs picked before a change left them out are not extracted any more, and their particles are left out of
    the following 2D rounds; the card gives their number.
  - A Curate micrographs (reviewed or automatic), Starred micrographs or Best micrographs job on the same micrographs
    can be chosen instead. A picking job that already has such a job as its curation keeps it as the gate.
  - Stopping the stage turns the gate off: the Pick stage takes every micrograph again.
  - A **Curate micrographs** job chosen as the gate (reviewed or automatic) is live: it judges every micrograph as
    Motion & CTF makes it, not only those that existed when it was confirmed. Its limits are shown as fields on the
    card and on its own page ("● live: changes apply at once"); a change, or a micrograph kept or left out by hand on
    its page, applies at once to every micrograph not yet picked, and its numbers (passed of judged) follow.
- Counts: the Motion & CTF, Pick and Extract cards and the job pages say what each number counts, for example
  "180 picked of 186 passed by 003_curate (300 micrographs made; 114 left out: 102 fail CTF fit ≤ 10 Å, 15 fail
  defocus 3,000–40,000 Å)". A micrograph may fail several limits, so the reasons can add up to more than the number
  left out. Micrographs picked (or extracted) before a changed limit left them out are counted as left out and named
  apart ("2 picked before the gate left them out"). The gate's name opens its card. The job list and a running job's
  page give the same line, and a Curate micrographs job used as the gate shows "N of M mics pass · live" with the
  numbers of every micrograph made so far.
- Picking threshold (the *Threshold* line of the Pick card): the threshold of the running picking job and, for
  blob picking, the lowest P(ice) and the contamination limits (`max_std`, `max_mean`). While a value is typed the card
  shows how many picks the micrographs picked so far have now and would have with it (from the candidates the job has
  stored; above 400 micrographs from a sample of 400, scaled to all). Both buttons change the threshold on the
  same job, update all picks from stored candidates and apply the threshold to incoming micrographs.
  - *Apply to new micrographs* preserves the particles already extracted. Subsequent extractions use the updated picks.
  - *Apply to all and re-extract* starts a new Extract job on all the updated picks. The previous job stops and
    keeps its particles. The Extract card reports its micrograph and particle counts. On the classical route,
    2D classification starts again on the new extraction using the previous round's classes.
  - Changing the pick spacing or particle diameter changes the candidates themselves and needs a new picking job (⚙).

### Classification and selection on the classical route

- **Particle filter**: rules on particle and micrograph values, set on histograms (and regions drawn on its 2D plots),
  applied before each 2D round. The card lists the rules (✕ removes one, from the next round on) and how many
  particles the last round passed. A filter set on the histogram page is started at once.
- **2D classes**: the first 2D round starts at 20,000 particles (*Start at*), or earlier, on the particles extracted
  so far, when no particle has been extracted for 3 minutes (*Or after a pause of*) and at least 2,000 have been
  (*... with at least*): a pause or the end of the collection. A small collection therefore gets its classes a few
  minutes after its last movie instead of after the end-of-collection wait. Continuous 2D then runs a new round each
  time 10,000 new particles have come, or every 5 minutes while any new particle has come.
- **Select classes**: by resolution (10 Å), auto, or by hand. The rules never choose classes for you beyond their
  limits. When a rule keeps fewer classes than ab initio needs (3, or none) in the last 2D round there will be (the
  collection is over and every particle has been classified), the session makes a **Select** job that waits for your
  choice, and the card reports a stall with the reason, for example "no class of 006 round 1 passes (10 A or better,
  at least 0.5 %; best 11.4 Å) - choose the classes to keep in 007". The classes of a small first round are often
  coarser than 10 Å. While more rounds may come, the card only says that the next round will be looked at.
  By hand (and always for negative stain), each 2D round
  gets a **Select** job that waits for your choice; *Choose the classes…* on the card shows the classes of the newest
  round. While one Select job waits, no other is made, and the card says when a newer round has finished. Each round
  numbers its classes anew. A choice made on the gallery of one of the last six rounds while a newer round finished
  is moved to the newest round by its particles, as a carried choice is (below): a class of the newest round is kept
  when most of its particles were in the classes you chose. The page then says which classes of which round your
  choice became, and the card names the round you chose on; check those classes on the gallery, since they can hold
  particles you have not seen. With the *carry* switch off, or on an older round, such a choice is refused and the
  gallery shows the newest round. After a choice, the next Select job comes from the next round. Ab initio and Refine use the newest finished choice, also while a newer
  Select job waits.
  - By hand, your choice is carried to each later round (on by default; the card's *carry* switch turns it off): a
    class of the new round is kept when most of its particles were in the classes you chose yourself (on the round
    you chose on, not the carried selection of the round before, so a carried choice does not grow round by round).
    The card says "carried from round N", shows the classes of every round with who chose them (you, carried, the
    rule), and *Change the classes…* opens the newest round's gallery with the carried choice ticked; a choice saved
    there is used from that round on. A round in which the carried choice keeps no class gets a waiting Select job,
    as without carrying. Nothing is carried before you have chosen once.
- **Ab initio** and **Refine** start at 50,000 particles; once the collection is over, they start on the last 2D
  round's selection when it holds at least 2,000 particles (*At the end, from*). Below that the card reports a stall
  and says what to change. An ab initio map from 2D classes needs at least 3 classes with particles: a selection with
  fewer is refused when the **Ab initio** job is made (also outside Live, with what to choose instead), and in Live a
  **Select** job then waits for your choice of the classes, as above. The first refinement starts from the ab initio poses. Later
  refinements start from the poses and map of the best refinement so far, with `search_new` for particles selected
  since then.
- **Refine** with a re-extraction box queues a full-size Extract job first.
- A class selection, ab initio map or refinement that a result check flags (see the job list's *may be wrong* tag) is
  shown above the stages and on its stage's card with the reasons, and once in the events. The session goes on: the
  flag is a warning. With the project's review gate on (*Hold jobs made from flagged results* on a flagged job's
  page), the Ab initio and Refine stages pause instead, and the box offers the selection again with the automatic
  rule, other limits, or *Continue anyway*. The *Unattended* switch lets a session nobody watches choose the classes
  of the last 2D round with the automatic rule, once, when the resolution rule keeps too few of them; with the gate on
  it also takes that one retry for the first flagged result.
- Learned picking in Live: train a network once on the first data of the session (Pick, Extract, 2D classes,
  Select, then Learned picking with that Select job as *Good particles*). Then choose the trained Learned picking job in the
  Pick card's list (group *Learned picker (DeepPick)*), or choose *+ new learned picker (DeepPick) from a trained
  network…*, which opens the Learned picking form with the Motion & CTF stage's micrographs and the newest trained
  network filled in. A Learned picking job on the Motion & CTF stage's micrographs becomes the stage's job and runs for
  the rest of the session. A Learned picking job made on other micrographs gives a new one with its network on the
  stage's micrographs; nothing is trained again. The former Pick job is stopped. At its next check the Extract stage
  gets a new Extract job with the same settings on the new picks, and the 2D stage starts its rounds again on that
  extraction. A threshold changed on the Learned picking page is applied by the running job to the micrographs already
  picked and to the following ones.
- The Pick card's *new picker* row opens the form of the chosen kind of picker (blob, templates, high-resolution
  template matching, traced filaments or a learned picker with a trained network). The job it makes becomes the stage's
  job. Filaments in Live (traced, or learned filament picking): see
  [the helical guide](guide-helical.md#live-processing-of-filaments).

### Running and resuming stages

Live calculates how many jobs can share a GPU from the available GPUs and their memory. An explicit *jobs per GPU*
choice on the Live page overrides that calculation for this session. Choose *Auto* to restore automatic sharing.
A value set on an individual job takes precedence over both. The limit takes effect when a worker starts. Running
workers keep their existing GPU allocations.

With *Auto*, Live budgets at least 6 GB per job when the GPU memory size is known. On a 16 GB card this
allows two workers at once. Movie stages normally keep their slots between passes. If both slots are occupied, the next stage
waits until one is free. Its card shows the reason. Stop a stage to free a slot, or raise *Live → Jobs per GPU*
if memory permits. Running workers keep the limit they started with, so you may need to stop and restart them.
Sharing among more workers leaves less memory for each.

Between rounds, continuous Class2D and Refine3D can release their GPU for each other or for a movie stage
in the same session. They can also free host memory for a movie stage recovering from a memory shortage.
Live resumes the same job when work is due.

*GPU yielding* is experimental and off by default. It extends these releases to other jobs and allows idle
movie stages to release their GPU between passes.

Jobs queued outside Live wait for their Live input to finish, even with Follow or streaming enabled.
Use the Live stages to pick, extract or classify during collection. A follower already running keeps its
slot through a temporary GPU release and checks for the last micrographs when its input finishes.
If the input stops or fails, the running follower ends and frees its slot. A queued job waits while Live
decides whether to retry or waits for disk space. Once the stage stops or gives up, a new Pick, Extract
or Denoise job can use the retained output as a fixed input, even with Follow selected.

- The job of a stage can be any job of its type, including a running job started by the user. Choose it in the card's
  list, and the session uses it as it is, without restarting it. The Pick and Extract stages do not wait for that job
  to finish. Their own job starts beside it on the micrographs processed (or picked) so far, takes new ones as they
  arrive, and ends after it. The card then reads, for example, "running beside 011: 246 of 5,601 micrographs so far".
  It runs on its own GPU, or shares one when jobs per GPU allows.
- A Motion & CTF, Pick, Learned picking, TemplateMatch or Extract job that failed or was stopped shows *Resume* on
  its card. Resume runs the same job again. It keeps completed work, checks the last outputs and recomputes any
  that were truncated. Jobs that ended with it are queued again. Live retries transient failures up to three times
  in a row. A job counts as running again, and its failures no longer as in a row, once it
  has run for 2 min after a start (5 min on a cluster lane). A stage's job can be finalized with what it has done (⋯ menu of its page) only
  while the session is stopped; it then leaves its stage, and the card asks for another job.

- On a cluster: a stage whose job runs on a cluster lane (the job's *Run on*, or the *runs on* choice of the 2D
  and refine stages) runs as one cluster job for the whole session, as on this machine: the Motion & CTF, Pick and
  Extract jobs together in one cluster job, continuous 2D in one, continuous refinement in one. The dashboard hands
  each running cluster job its new work while it runs: new movies, the micrographs and particles of its inputs, and
  the session's pause, end, rules and selections. The card says where the job runs (queued, waiting in the cluster's
  queue, or running on which node and since when) and when the node last took new work. Near the lane's time limit
  the job ends between rounds and goes on in one new submission; a node lost or killed by the cluster is resumed in
  one new submission (up to three times in a row). The lane's nodes must run the same Celeris as the dashboard: a
  stage is refused on a lane whose last job ran other code. A cluster that cannot hold a job for a whole session
  sets *Live: one long job* off in its lane; the movie stages are then submitted again in batches. See
  [the cluster guide](clusters.md).

When no new movie has arrived for the *end after* time, the collection is treated as finished. The remaining rounds
use the particles available at the end of collection. Each card states why it is waiting and gives an estimated time to
completion. Stalls and failures are shown with the end of the log. A stall is a wait that cannot end by itself: a
Select job waiting for your choice after the last round, a final selection below *At the end, from*, an ab initio job
that failed on the last selection, or no particle extracted by the end of the collection. The card of a later stage
waiting on it names the stage and the reason.

With automatic sharing on a single GPU, Live jobs share it while movies arrive. Once collection is over and the
movie jobs have finished, 2D and 3D jobs can use the whole GPU. Live restarts a continuous refinement that ran
out of memory.

## When it goes wrong

Motion & CTF, Pick and Extract share one worker process in Live. If you stop just one of these stages and
press *Play*, it may wait for the worker to exit and show “process is still ending: resume in a moment”.
For temporary interruptions, use *Pause* and *Play*. If a stopped stage will not resume, stop all three
movie stages and wait for the worker to exit. Then start Motion & CTF, Pick and Extract in that order.
Completed work is kept. This issue also affects 0.4.1.

| symptom | look at / fix |
| --- | --- |
| few micrographs pass Curate | the CTF-fit histogram on the Motion correction page; loosen `max_ctf_fit_a` or use review mode |
| picks on carbon or ice edges | *Show regions* on the Pick page and a higher `region_min`, the contamination filters (`max_std`, `max_mean`), or Review picks |
| most 2D classes are empty ice or noise | the picks: look at them on the micrographs, raise the threshold, or train **Learned picking** on the good classes ([where the default route fails](#where-the-default-route-fails)) |
| all 2D classes blurred | particle size and box (the drawing in the Extract form), `diameter_a` of Class2D (mask), too few particles per class |
| ab initio map incorrect | check that the kept 2D classes show particles in several views; run again with another `seed` or `start` classes; **Several models**; set the symmetry only when it is certain |
| fine resolution, but the map disagrees with a deposited model or the 2D classes | the map is probably wrong: see [where the default route fails](#where-the-default-route-fails) |
| refinement stalls at ~2 × Nyquist | extract with a finer pixel (Nyquist ~2 Å preset), a larger box, CTF refinement |
| "pad 1" in the log, or out of memory | set `max_res_a` slightly coarser than Nyquist, or use fewer GPUs per job |
| cFAR < 0.5 (preferred orientation) | more views (tilted collection); check that the 2D selection did not reject the missing views; the map is anisotropic regardless of its FSC |
| many particles moved > 10° | turn global search off when the poses already fit; check the symmetry |
| Particle polishing refuses | the movies are single frames, or the refinement is coarser than `min_resolution_a` when it is set |

## Python and MCP

```python
import celeris as cel
prj = cel.open("/data/myproject", create=True)
mv = prj.import_movies(movies="/data/session1/*.tif")
mc = prj.motion_ctf(movies=mv, apix=0.885, dose_total=50, gain="/data/gain.mrc")
cu = prj.curate(micrographs=mc, preset="CTF better than 6 Å")
pk = prj.pick(micrographs=mc, diameter_a=180, curate=cu)
ex = prj.extract(picks=pk, preset="64 px for 2D cleanup")
c2 = prj.class2d(particles=ex)                           # K 50
sel = c2.select([1, 4, 7])                               # the classes you keep
ab = prj.initial_model(class2d=sel, sym="D2")
ex2 = prj.extract(picks=pk, recenter=ab, preset="Nyquist ~2 Å (full)")
r1 = prj.refine3d(particles=ex2, poses=ab, sym="D2", max_res_a=2.4)                       # the defaults
ct = prj.ctf_refine(refine=r1)
r2 = prj.refine3d(particles=ct, poses=r1, sym="D2", preset="High resolution", max_res_a=2.4)   # the final refinement
```

Each call queues the job as the dashboard does and waits for it (`wait=False` returns at once). `help(prj.refine3d)` lists the settings. MCP: `job_types()`, `job_presets(job_type)`,
`new_job(job_type, inputs, settings, preset=...)`.
