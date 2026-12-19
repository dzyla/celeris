# Subtomogram averaging in 3D

## In plain words

A three-dimensional picture of a cell shows many copies of the same protein, each one noisy and incomplete. This step
lines up small cubes cut out around the copies and averages them, which gives one clearer map.

The difficulty is that each cube lacks the same part of the information, because the sample cannot be tilted all the
way round in the microscope. If one ignores that, the cubes are lined up by what is missing instead of by the protein.
The program therefore compares only what was really measured. Since the copies lie in the cell in different ways, they
fill each other's gaps.

## The problem

*Subtomogram averaging (3D)* (SubtomoRefine) aligns the 3D subtomograms of a [[tomocropsubvolumes]] job to a reference
and averages them, in rounds of iterations, following the method of Dynamo (Castaño-Díez et al. 2012; Castaño-Díez
2017). Each orientation and shift is scored by a locally normalised correlation (Roseman 2003) restricted to the
Fourier components that both the particle and the turned reference have measured; each half set is aligned only to its
own half's average, and the low-pass of the next iteration follows the half-map FSC. It works on cubes cut from
tomograms, not on the tilt images: the refined poses can go on to [[tomoextract]] and [[tomorefine]] for refinement on
the tilt images. The job is marked experimental in the dashboard.

A subtomogram holds the particle and a missing wedge: the Fourier components beyond the tilt range were never recorded
([[tomoreconstruct]]). A correlation over the whole box compares the particle's empty wedge with the reference's full
spectrum, so particles whose wedges point the same way agree with one another more than with the truth, and the average
grows a wedge of its own. The search has to cover orientations at a step fine enough for the resolution, the shifts
have to stay inside the box, and the measured resolution must not come from the half maps having been aligned to each
other's noise. The quantities estimated are each particle's rotation and shift, and the two half-set averages.

## The idea in simple terms

Comparing a particle with the reference is like comparing two photographs of which one has a strip cut out: only the
parts both photographs show can be compared, or the missing strip counts as a disagreement. So the reference is first
given the same gap as the particle, turned the way the particle lies, and only then compared. When the particles are
averaged, each Fourier component is divided by the number of particles that actually measured it, so that the gaps of
differently oriented particles fill each other in (Figure 1). The picture leaves out the CTF, which the optional 3D CTF
model below adds.

## The model

**Pose.** A particle's pose is a rotation $M$ and a shift $t$ (voxels, $x, y, z$) about the cube's centre voxel
$c = \lfloor b/2 \rfloor$ of a box of $b$ voxels: the particle is $p(x) = r(M^T(x - c - t))$ for the reference $r$. Its
centre in the tomogram is the crop's centre plus $t$.

**Score.** For a candidate rotation $R$, with $\hat r_R$ the spectrum of the turned reference, $\hat p$ the particle's
spectrum, $W_p$ the particle's measured components (its wedge, in its own frame), $B$ the band-pass and $m$ the
alignment mask, both are restricted to what the particle measured,

$$\tilde p = \mathcal{F}^{-1}[B\, W_p\, \hat p] \qquad \tilde r = \mathcal{F}^{-1}[B\, W_p\, \hat r_R]$$

and the score of shift $t$ is the correlation of $\tilde p$ with $\tilde r$ moved by $t$, normalised by the local
standard deviation of $\tilde p$ under the moved mask and by that of $\tilde r$ in the mask (the fast local correlation
of Roseman 2003, all shifts at once by Fourier transforms).

**Search.** A round searches a cone of half-angle `cone_range` / 2 about the particle's current axis at `cone_sampling`,
and in-plane turns over `inplane_range` at `inplane_sampling`; a range of 360 is a global search. Each of the round's
`refine` levels searches about the best rotation over `refine_factor` times the previous sampling, at half that
sampling. Shifts are limited by `shift_modus`: 0 none, 1 a sphere of `shift_limit_px` about the box centre, 2 about the
previous position; in every mode they stay where the moved mask still fits in the box. A `shift_limit_px` of auto is
the particle's volume-equivalent radius,

$$r_p = \left(\frac{3 V}{4 \pi}\right)^{1/3} \qquad \ell = \min\left(\max(r_p, 4),\ \max\left(4, \frac{b}{4}\right)\right)$$

with $V$ the number of voxels above 0.5 of the job's mask, or else of the starting map's solvent mask. A pick is
uncertain by about $r_p$, and the global round decides the orientation in its first iterations.

**Average.** Each half set's average is the wedge-weighted mean of the particles $q_i$ turned back into the reference
frame, $q_i(y) = p_i(M_i y + c + t_i)$:

$$\hat a(k) = \frac{\sum_i W_i(M_i k)\, \hat q_i(k)}{\sum_i W_i(M_i k) + \epsilon}$$

with $\epsilon$ 0.02 times the mean of the denominator inside Nyquist: where fewer particles measured a frequency than
on average, their sum is shrunk a little instead of being divided by a small count. With a symmetry, each particle
enters once per operator.

**CTF** (`ctf_model`, off by default). With off, the wedge is the only filter. Tomograms reconstructed from tilt images
that were not CTF-corrected carry each tilt's CTF on its central slice; with raw the job models this as the 3D CTF of
subtomogram averaging (Bharat et al. 2015). For particle $i$ at centre $X_i$ and tilt $t$ with orientation $A_t$:

$$C_i(q) = \frac{\sum_t L_t(q)\, c_{t,i}(A_t q)}{\max(1, \sum_t L_t(q))} \qquad L_t(q) = \max(0, 1 - |(A_t q)_z|)$$

with $q$ in Fourier voxels and $L_t$ a linear kernel one voxel thick about tilt $t$'s central slice. $c_{t,i}$ is tilt
$t$'s 2D CTF ([[ctf]]) at the particle's depth, $\Delta f_{t,i} = \Delta f_t + h\,(A_t X_i)_z$ with the hand $h$, times
the tilt's dose weight and amplitude scale. With flipped (tomograms of phase-flipped tilts) $c$ is $|c|$. The tilt
series' per-tilt B-factors and a phase shift (phase plate) are not part of the model. The reference in the score is then
filtered by $C_p$ instead of $W_p$, and the average takes the Wiener form

$$\hat a(k) = \frac{\sum_i C_i(M_i k)\, \hat q_i(k)}{\sum_i C_i(M_i k)^2 + \epsilon}$$

The defocus comes, per tomogram, from the picks' tilt series when it has CTF fits, else from `ctf_file` (per tilt), else
from `defocus_um` (one value per tomogram, with tilts every `tilt_step_deg` over the wedge and `dose_per_tilt_e`
accumulated from 0° outwards, an approximation of a dose-symmetric scheme; `ctf_file`'s optional fourth column states
each tilt's pre-exposure exactly). Both half sets use the same $C_i$, so an error in the defocus or the tilt sign is common
to both halves and the half-map FSC past the first zero does not test it; the job warns whenever `ctf_model` is not off.

**Low-pass.** A round's low-pass of 0 is automatic: iteration $j$ aligns at $\max(d_{j-1} - \delta, 2a)$, with
$d_{j-1}$ the resolution where the previous iteration's corrected masked half-map FSC fell below `fsc_threshold`,
$\delta$ = `pushback_a` and $a$ the voxel size.

**Gold standard.** Half sets are fixed per particle for the whole run: the picks' own, else the two $x$ halves of each
tomogram (neighbouring cubes overlap; a random split would put the same voxels into both). Half $h$ is aligned only to
its own average, so the FSC between the halves tests the alignment done in this job ([[fsc]]). When both halves start
from poses that were aligned against one reference before the split (an import, a template match), their starting
averages share that reference's band, and a crossing in or near that band is not a test. The job records this as the
**half-set record** (below).

**Multireference alignment** (`nref` above 1). Each half set keeps $K$ references; with `swap` every particle moves each
iteration to the reference it scores best against. Class maps of one half set are registered onto their
particle-weighted mean by a small rigid-body fit (rotation within 6°, shift within 2 voxels), with the particles' poses
moved alike, so that classes do not split along the particle's least-constrained rotation. The classes of half 2 are
numbered to match half 1 by the assignment (Hungarian algorithm) that maximises the summed correlation of the class
differences from the mean; that correlation after matching is each class's reproducibility $r_k$. A difference present
in the particles gives $r_k$ well above 0.3; a split of one population by noise gives $r_k$ near 0.

## A worked example

Figure 1 simulates the average with 300 subtomograms of a small protein, each measured over -60° to +60° about its own
tomogram's $y$ axis, at random orientations. In its own frame each particle lacks a third of Fourier space; in the
reference frame the 300 wedges point in 300 directions, and every frequency beyond the lowest was measured by 173 to 231
of them. Divided by that count, the average shows the model without the elongation each particle alone shows.

The default rounds for a 64-voxel box at 8.68 Å per voxel (ribosomes of EMPIAR-10045 at bin 4): the global round tries
24 in-plane turns (every 15°) about each of 188 cone axes (rings every 15° of tilt, axes at most 15° apart along each
ring), 4,512 rotations, then two finer levels about the best: ranges of 30° at 7.5° steps and 15° at 3.75° steps. The
ribosome mask gave $r_p$ = 14.6 voxels, so the automatic shift limit is min(max(14.6, 4), 16) = 14.6 voxels, 127 Å,
about the uncertainty of a pick.

{{figure tomo-sta-wedge "Top: the measured Fourier components (white) in the $k_y$ = 0 section of two of 300 simulated subtomograms, each tilted from −60° to +60° about its own tomogram's y axis and turned into the reference frame, and the number of the 300 that measured each component. Bottom: x-z slabs (7.5 Å thick) of the model (bovine pancreatic trypsin inhibitor at 1.5 Å voxels), of particle A with noise and its missing wedge, and of the wedge-weighted average of all 300 with $\epsilon$ = 2 % of the mean count, the rule of the job's average. Computed with `celeris.subvolumes.wedge_mask`."}}

## The algorithm

1. Load the subtomograms, their wedges and starting poses; fix the half sets.
2. Start: each half set's own average at the input poses (its FSC gives the first low-pass), or the given reference
   low-passed to its resolution (40 Å when unknown) for both.
3. For each round, for each iteration:
   1. align every particle of half $h$ against its average, in chunks sized from the device's free memory;
   2. cut again from the tomogram every particle whose shift passed half the wrap bound, so that with `shift_modus` 2
      the limit applies per iteration about the previous position;
   3. with a separation (`separation_px`, or automatic at 0.3 × $2 r_p$ in an auto-limit round with no
      `separation_px` written, when the mask does not reach the box faces): of particles of one half set closer than that, only the best-scoring is averaged;
   4. average each half set (each class), measure the FSC, its resolution and the mean FSC from half of Nyquist to
      0.8 of Nyquist; write the iteration's Dynamo table and the live map;
   5. with `nref` above 1: assign, average, register and match the classes as above.
4. Final map, half maps, solvent mask, the FSC set and figures; the poses table, the picks and the half-set record.

**Final mask and resolution.** The solvent mask's cosine edge is max(6 Å, $3a$, $d$) wide, made from the average
low-passed no finer than $d$, the last iteration's resolution: a mask edge of one voxel has a spectrum reaching every
shell and, made from the sum of both halves, correlates them by itself. If the corrected FSC in that mask exceeds the
loose-mask FSC by more than 0.3 over at least 3 consecutive shells before its crossing, the resolution is read from the
loose mask. The map is $(a_1 + a_2) / 2$ weighted per shell by $\sqrt{2F/(1+F)}$ and set to 0 past the crossing.

## In the code

The alignment of one chunk of particles against the turned, wedge-filtered references:

{{code celeris.sta3d.align}}

The wedge-weighted average:

{{code celeris.sta3d.average}}

The 3D CTF of a set of particles:

{{code celeris.sta3d.ctf3d}}

Multireference alignment, the registration of class maps and the matching of the half sets' classes:

{{code celeris.sta3d.align_multi}}

{{code celeris.sta3d.register_classes}}

{{code celeris.sta3d.match_halves}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `rounds` | two rounds (below) | The rounds in order, each a set of Dynamo's round parameters. |
| `reference_class` | 0 | With a reference job of several classes or models: the 1-based class to start from (0: its main map). The reference job itself is the job's input `reference` (empty: each half set's own average at the input poses). |
| `reference_map` | (none) | A starting map file (.mrc) instead of a job. |
| `mask` | auto | The alignment mask: auto is a sphere of radius 3/8 of the box with a raised-cosine edge of 1/16 of the box (at least 2 voxels); or a mask job or file, resampled to the subtomograms' grid. |
| `sym` | C1 | The point group imposed on the averages (the user's choice; nothing is detected). |
| `gold_standard` | on | Each half set aligned to its own average; off: both to the joint average. |
| `join_halves_a` | 0 | With `gold_standard`, both half sets' references share their average at resolutions coarser than this (Å), so the two halves stay in one frame; one reference (`nref` 1) only; 0: never. |
| `fsc_threshold` | 0.143 | The FSC threshold of the automatic low-pass and of the resolution per iteration. |
| `pushback_a` | 0 | The automatic low-pass at the FSC resolution minus this (Å). |
| `separation_px` | 0 | Of particles closer than this (voxels) in a tomogram only the best-scoring is averaged; 0 leaves the default global round its automatic separation and every other round without one. |
| `oversample` | 1 | The turned-back read on a grid this many times finer (Fourier padding). |
| `nref` | 1 | References per half set; above 1: multireference alignment. |
| `swap` | on | With `nref` above 1: each particle moves to the reference it scores best against. |
| `check_halves` | on | With `nref` above 1: the reproducibility of each class from the two half sets. |
| `seed` | 0 | The random split of each half set into the starting classes. |
| `ctf_model` | off | off: the wedge alone; raw: the signed 3D CTF (tomograms not CTF-corrected); flipped: its absolute value. |
| `defocus_um` | (empty) | The defocus (µm) without a tilt series: one value, or one per tomogram. |
| `ctf_file` | (empty) | Per-tilt values: lines of tomogram, tilt angle, defocus (µm) and an optional pre-exposure (e/Å²). |
| `tilt_step_deg` | 3.0 | With `defocus_um`: the tilt step over the wedge's range. |
| `dose_per_tilt_e` | 0 | With `defocus_um`: the dose per tilt (e/Å²; 0: no dose weighting). |
| `kv`, `cs_mm`, `amp_contrast` | 300, 2.7, 0.1 | The optics for `defocus_um` and `ctf_file`. |
| `gpus` | auto | The device. |

The keys of one round, with the two default rounds:

| Key | Round 1 | Round 2 | What it sets |
|---|---|---|---|
| `cone_range` | 360 | 30 | Aperture (°) of the cone of the reference's $z$ axis about its current direction. |
| `cone_sampling` | 15 | 5 | Angular step (°) in the cone. |
| `inplane_range` | 360 | 30 | Range (°) of the turn about the axis. |
| `inplane_sampling` | 15 | 5 | Step (°) of the in-plane turn. |
| `refine` | 2 | 2 | Finer levels after the first. |
| `refine_factor` | 2 | 2 | Each level's range in units of the previous step. |
| `iterations` | 3 | 3 | Iterations of the round. |
| `shift_limit_px` | auto | 4 | Shifts searched within this radius (voxels); auto: $\ell$ above. |
| `shift_modus` | 2 | 2 | 0 no limit, 1 from the box centre, 2 from the previous position. |
| `lowpass_a` | 0 | 0 | Low-pass (Å); 0: automatic from the FSC. |
| `highpass_a` | 0 | 0 | High-pass (Å); 0: none. |
| `cone_flip`, `inplane_flip` | off | off | Also every axis turned over, every in-plane angle + 180° (first level only). |
| `separation_px` | (not written) | (not written) | The round's own separation (voxels). |

The default rounds write only the keys `cone_range`, `cone_sampling`, `inplane_range`, `inplane_sampling`, `refine`,
`iterations`, `shift_limit_px` and `shift_modus`; the others take the values shown. A round whose `shift_limit_px` is
auto and which has no `separation_px` written gets the automatic separation at $0.3 \cdot 2 r_p$, provided the job's
`separation_px` is 0 and another round follows it. A `separation_px` of 0 written in the round turns the automatic
separation off.

## Reading the results

- **Per iteration** (the summary's history and rounds.png): the FSC resolution, the low-pass aligned to, the mean
  half-map FSC in the fixed band (half to 0.8 of Nyquist), the share of particles whose orientation moved by more than the round's finest step,
  the particles at the shift limit and those cut again. A share moved near zero means the round has converged; many
  particles at the shift limit mean the limit is too tight or the reference is off centre.
- **Neighbours.** After each iteration the job counts pairs of one half set closer than $0.3 \cdot 2 r_p$ and the
  particles' displacement from their picks; a pair left at the end is a warning, since its density counts twice in that
  half's average.
- **The half-set record** states what the FSC between the two half maps tests; it is a statement about the split, not
  about the map's agreement with the structure:
  - *verified*: each half set was aligned to its own average, the crossing lies at least 6 shells past the band the
    halves shared at the start, the FSC without the mask's spread between shells crosses no more than 2 shells
    coarser ([[fsc]]), and no particle lies in both halves;
  - *unknown*: the evidence does not show independence, for example poses imported from Dynamo or a template match, or
    `gold_standard` off; a crossing inside or near the shared band is marked "not a test";
  - *compromised*: more than 2 % of the particles have a particle of the other half set closer than 0.15 mask diameters.
- **The CTF warning.** With `ctf_model` off, the FSC of tomograms that are not CTF-corrected falls at the first CTF zero
  and rises past it; the job names this. With raw or flipped, a rising FSC past its crossing points to a wrong defocus,
  tilt geometry or hand.
- **Classes** (`nref` above 1): the class table (particles, half sets, resolution, reproducibility $r$, half-set record
  per class) and one map and FSC per class. Fewer than two reproduced classes means the classes may be one population
  split by noise.
- dynamo/refined_table_ref_001_ite_NNNN.tbl holds the poses after each iteration in Dynamo's format ([[tomoexportdynamo]]).
  For picks that are not a Dynamo import the tables number the tomograms from 1 (the series' index + 1) and
  dynamo/tomograms.doc lists each number's tomogram file, as the export of the same job does.

**Measured comparison with Dynamo.** Dynamo 1.1.582 was run on the same subtomograms with matched rounds, each half set
a separate project; Dynamo's tables were read back ([[tomoimportdynamo]]) and averaged by this job without a search, so
that every map comes from one averaging code. On 1,000 subtomograms simulated with Dynamo's own tutorial generator (C8
test particle, box 64, ±60° wedge), started 4.7° and 2.9 voxels (median) from the truth, two local rounds:

| Noise | Median orientation error, this job / Dynamo | Median centre error (voxels), this job / Dynamo |
|---|---|---|
| 0.5 | 0.61° / 0.73° | 0.19 / 0.29 |
| 1 | 1.17° / 1.34° | 0.27 / 0.36 |
| 2 | 2.38° / 2.49° | 0.46 / 0.56 |

On EMPIAR-10045 (seven tomograms, 2,974 ribosomes inside them, not CTF-corrected), a global search at bin 4 (8.68 Å
voxels) from the PDB 4V88 model map at 40 Å, then a local round at bin 2, scored in one mask against the 4V88 map and
against the orientations of the deposited RELION refinement:

| Run | Map-model FSC, 40-26 / 25-20 / 20-15 Å | Within 10° of RELION |
|---|---|---|
| Average at RELION's poses | 0.602 / 0.722 / 0.312 | 100 % |
| This job, global (bin 4), averaged at bin 2 | 0.595 / 0.707 / 0.304 | 90.1 % |
| Dynamo, global | 0.588 / 0.681 / 0.280 | 93.2 % |
| This job, local round | 0.598 / 0.710 / 0.305 | 90.0 % |
| Dynamo, local round | 0.599 / 0.716 / 0.298 | 93.2 % |
| This job, local round, `ctf_model` raw | 0.865 / 0.863 / 0.709 | 90.0 % |

The maps are equally close to the model; with the shift limit of 4 voxels used here, Dynamo's global search left 3 percentage
points fewer particles more than 10° from RELION's orientations (6.8 % against 9.9 %). With the 3D CTF the half-map
FSC passed the first CTF zero (12.6 Å against 16.3 Å in the common mask). The maps made without the CTF carry its sign,
so their model FSC in the table is multiplied by the sign of the CTF averaged over the tomograms' defoci (3.3 to 4.5 µm,
weighted by particles); the map made with the 3D CTF is compared without that sign. Part of the model-FSC gain is that an
uncorrected average of tomograms at different defoci loses signal where their CTFs disagree (on one tomogram of one
defocus the bands did not improve). The automatic shift limit raised the share within 10° after the global round from
90.3 % (a fixed 4 voxels) to 98.2 % (14.6 voxels), against Dynamo's 93.8 % (phase-flipped tomograms of the same data,
one run; the limit was set on these data). Run times are not compared here: neither program was timed under the
idle-machine protocol of the other comparisons (records/benchmarks/dynamo-referee.md).

## Pitfalls

- **A shift limit too tight** for the picks: many particles at the limit. Use auto in the global round, or a limit
  about the pick uncertainty.
- **Reading an unknown half-set record as a resolution.** A crossing near the band the halves shared at the start is
  not a test of the map.
- **Aligning past the first CTF zero with one defocus per tomogram.** Most particles then share the zero, the half-map
  FSC dips there, and the automatic low-pass stays below it: give the round a fixed low-pass.
- **Mirrored tilt ranges.** A `ctf_file` whose tilt range mirrors an asymmetric wedge is warned about; check the sign of
  the tilt angles (Dynamo's ytilt convention).
- **Duplicates.** Pairs of one half set within $0.3 \cdot 2 r_p$ double-count density; the separation of the global
  round removes them, a mask that reaches the box faces (a lattice, a membrane) turns that off.

## References

{{refs castanodiez2012 castanodiez2017 roseman2003 bharat2015}}
