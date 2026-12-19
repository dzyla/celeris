# Extract tilt stacks: particles as stacks of 2D images

## In plain words

After the proteins have been found in a three-dimensional picture of a cell, one could cut them out of that picture.
But it is already a blurred mixture of all the photographs taken while tilting the sample.

This step goes back to the photographs. For each protein it works out where it appears in every one of them, cuts out
a small square there, and keeps the squares together as a set. Each square can then be corrected for its own focus,
and the later photographs, in which the protein is already damaged by the electrons, can count less. Keeping the
photographs apart is what makes fine detail possible later.

## The problem

*Extract tilt stacks* (TomoExtract) cuts every picked particle out of every tilt image it is seen in, at its
projected position, multiplies each cut-out by the CTF at the particle's own depth and by the tilt's dose weight, and
keeps the images of one particle as a 2D stack. These are RELION's **pseudo-subtomograms** (Zivanov et al. 2022) in
RELION 5's `--stack2d` form: the 3D jobs ([[tomorefine]], [[tomoctfrefine]]) work on them, not on the tomogram. The
job's stacks match RELION 5's extraction output (relion_tomo_subtomo `--stack2d`, Burt et al. 2024), grey scale
included, so that RELION 5 can refine from the job's `relion/` folder as it is (with `layout` relion, one stack file per
particle). With `layout` series (one stack per tilt series) the job writes no `relion/` folder: RELION 5 reads a 2D-stack
particle's whole file, and a stack name with an index (`n@stack`) selects a single image, so the particles of a series
stack cannot be named in a particles STAR file. An **Export particles** job (or the Python and MCP export) then cuts
each particle's frames into its own stack, in the series stack's precision and after a disk check, and writes the
RELION 5 files from one snapshot of the job's tables. The job is marked experimental in the dashboard.

Averaging subtomograms cut from a tomogram throws information away: the tomogram was binned, its tilts were
summed with one CTF per image although the defocus changes with depth, and every tilt counts the same although late
tilts carry little high-resolution signal. Keeping each particle's tilt images separate keeps all of it: each image
can get its own CTF (at the particle's depth), its own dose weight and later its own shift, and the 3D reconstruction
weights them properly. What the extraction has to get right is the bookkeeping: where in each tilt the particle is,
at what defocus, how damaged, and in which tilts it is visible at all.

## The idea in simple terms

Instead of cutting a small cube out of the blurred, stretched tomogram, go back to the original photographs. For each
particle, work out where it appears in every tilt image, cut a small square there, and keep the squares together as
that particle's stack. Each square can then be treated by what is known about its own tilt: its defocus at the
particle's height, how much dose the specimen had already received, and later a correction of its position. The
picture leaves out the CTF's delocalisation, which is why each square is cut larger than the particle and cropped after
the CTF is applied.

## The model

For particle $p$ at $X$ (Å, alignment frame) and an enabled tilt $t$ with matrix $A_t$ and shift $s_t$:

$$x_{pt} = \left[ A_t X \right]_{xy} + s_t + d_t(x_{pt}) \qquad z_{pt} = \left[ A_t X \right]_z$$

the position in the tilt image (Å from the image centre) and the depth along the beam; $d_t$ is the tilt's image
warp, if a [[tomoctfrefine]] (TomoPolish) fitted one, plus the refinement's own per-image shifts when re-extracting
from a refinement with local motion (`local_shifts`). The defocus at the particle follows RELION 5's tilt-series
convention and its defocus handedness (Burt et al. 2024):

$$U_{pt} = U_t + h\, z_{pt} \qquad V_{pt} = V_t + h\, z_{pt}$$

with $h$ the hand. $U_t$ is here the defocus of the tomogram origin $X = 0$, which projects to the tilt's shift
$s_t$. A strip fit of TomoMotionCtf measures the specimen at the image centre instead; for a series that records
this (`ctf_at`) the origin's defocus is the fitted one plus the camera-height
difference between the two points, $h \tan\theta_t$ times the shift across the tilt axis (300 Å at 60° for 173 Å;
`tomo_io.ctf_origin_offset`). A RELION star's values are read as the origin's, as RELION reads them. The image is cut, Fourier-cropped to the binned box, shifted to the box centre, and multiplied in
Fourier space by

$$W_{pt}(k) = \pm\, c_{pt}(k)\, a_t\, \exp\left(-\frac{N_t}{2 N_e(k)}\right)$$

($c$ the CTF in RELION's convention, with the tilt's B-factor envelope when one was fitted; $a_t$ the tilt's
amplitude scale, 1 when none was fitted; $N_t$ the tilt's pre-exposure and $N_e(k) = 0.245\, k^{-1.665} + 2.81$ e/Å² the
critical exposure of Grant and Grigorieff (2015) at spatial frequency $k$ in Å⁻¹, scaled for 200 kV and 120 kV data by
the ratio of $\beta^2$ to its 300 kV value (0.802 and 0.571); the sign -1 makes particles white, RELION's default). A premultiplied image is therefore $x = W^2 P + W n$ for projection $P$ and noise $n$: the 3D jobs
use exactly that ([[tomorefine]]).

A particle is **visible** in a tilt when its whole crop window (bin x crop / 2 tilt-image pixels around it) lies
inside the image and the tilt's pre-exposure is at most `max_dose`; it is kept when it is visible in at least
`min_frames` tilts.

**Half sets** come with the picks and are kept by every later job: the picks' own (RELION's rlnRandomSubset, a
refinement's halves, or those [[tomopick]] gave each pick when it first made it). For picks without them they are decided
here: for sphere picks by object, so that particles of one membrane stay in one half; otherwise the two halves of the
series in $x$. Neighbouring particles share background pixels in every tilt, so a random split would put the same noise
into both half maps. An object holding more than two thirds of a series' picks (touching vesicles joined into one) is
cut by a plane through the median of its picks along its longest extent, so that only the particles near the cut have
neighbours in the other half. Picks that carry RELION's random subsets keep them.

## A worked example

On the RELION 5 tutorial data (EMPIAR-10164, tilt images of 1.35 Å per pixel), the defaults `bin` 6, `box` 192 and
`crop` 96 give 8.1 Å pixels, a 1,555 Å square cut and CTF-multiplied, and a 778 Å stack image. The CTF moves the signal
of resolution $d$ sideways by $\lambda \Delta f / d$; at 4 µm defocus and the binned Nyquist resolution of 16.2 Å that is
$0.0197 \cdot 40000 / 16.2$ = 49 Å, well inside the margin between box and crop. A particle is visible in a tilt only
when the whole crop window, 6 × 96 / 2 = 288 tilt-image pixels (389 Å) either side of it, lies inside the image.

The dose weight of a tilt recorded after 50 e/Å² (`max_dose`) is $\exp(-50 / 2N_e)$: with $N_e$ = 14.1 e/Å² at 10 Å it
is 0.17, with $N_e$ = 38.7 e/Å² at 20 Å it is 0.52. Late tilts keep their low-resolution signal and lose their fine
detail, and the 3D jobs weight them accordingly.

## The algorithm

Per tilt series (the picks' own, or the `tilts` input: a newer alignment, a corrected series):

1. Project every pick into every enabled tilt; add the warp and per-image shifts; depths; visibility; per-particle
   CTF (defocus at depth, angle, scale, and a per-tilt B-factor if one was fitted).
2. Per tilt image (on the GPU), for the particles that see it:
   1. a square of bin x box tilt-image pixels around the rounded position (halves rounded away from zero, as RELION;
      pixels past the border repeated);
   2. its FFT, Fourier-cropped to box (exact binning; for `bin` below 1 the spectrum is zero-padded instead);
   3. the sub-pixel rest of the position moved to the box centre by a phase ramp;
   4. multiplied by $\pm w$, $w$ = CTF x dose weight (or just the sign, with `premultiply_ctf` off); `ctf` sets the
      CTF in $w$: fitted (the tilt's fitted CTF), flip ($\mathrm{sign}(\mathrm{CTF})$ x scale), none (the dose weight
      alone); flip and none leave out the per-tilt B-factor. The defocus is $U_t + h\,z$ at the particle's depth $z$, with the hand $h$ of the tilt series unless
      `hand` sets +1 or -1;
   5. back to real space, divided by the binning (RELION's grey scale);
   6. the mean of the pixels outside the crop circle subtracted, a soft circle of the crop diameter applied (a
      5-pixel cosine edge just inside the radius), and the central crop x crop pixels kept.
3. Write each particle's stack (one file per particle, `layout` relion, or one per series), the particle table
   (positions, poses, priors, half set, tilts seen) and the per-image table (tilt, position, depth, defocus, dose,
   scale), and RELION's particles.star / optimisation_set.star / tomograms.star.

## In the code

Projection of the 3D picks into the tilts, in tilt-image pixels, with their depths:

{{code celeris.tomo_extract.project_px}}

The per-series plan: warp and per-image shifts added (`d`), visibility, the defocus at depth
`defocus_u + d0 + hand * depth` (`d0`: the origin offset of a strip-fitted series, zero otherwise). Tilts that a kept
particle is cut from but that have no CTF values stop the job when the stacks are premultiplied by the fitted or
flipped CTF.

{{code celeris.tomo_extract.plan_series}}

One tilt's particles: look for the nearest pixel `near`, the translation `move` that brings the exact position to the
box centre and its phase ramp, the CTF on the binned box `ctf_2d(..., fy, fx, box_a)` (frequencies in cycles per box,
`box_a` the binned box in Å) times the sign and the dose weight, the division by the binning and the circle crop.

{{code celeris.tomo_extract.extract_tilt}}

The dose weight (shared by the reconstruction, the 3D jobs and the per-tilt fits):

{{code celeris.tomo_extract.dose_weight}}

The half sets:

{{code celeris.tomo_extract._subsets}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `bin` | 6 | Output pixel = bin × the tilt images' pixel. RELION 5's tutorial goes from 6 (first map) to 2, then 1. |
| `box` | 192 | Area cut and CTF-multiplied (binned pixels). It must hold the CTF's delocalisation at the tilts' defocus, not only the particle. |
| `crop` | 96 | Output size after the CTF (0: the box). The CTF multiplication refocuses part of the delocalised signal ($c^2 = (1 - \cos 2\chi)/2$ has a focused constant part), so it runs on the larger box; the crop keeps what landed near the centre. |
| `max_dose` | 50 | Tilts with more pre-exposure (e/Å²) are left out (0: all); late tilts add mostly noise. |
| `min_frames` | 1 | Particles seen in fewer tilts are dropped. |
| `premultiply_ctf` | on | Multiply by the CTF and dose weight (RELION 5's stacks are; the 3D jobs require it). |
| `ctf` | fitted | The CTF in the weight: fitted, flip (its sign only) or none (the dose weight alone). The 3D jobs rebuild the same weight, so a map from flip or none stacks is not CTF-corrected; [[tomoctfrefine]] refuses such stacks. |
| `hand` | auto | The defocus gradient with depth: auto (each series' own; RELION's -1 unless the series says otherwise), +1 or -1. The wrong hand puts the far side of a thick sample at the wrong defocus; comparing both tests the hand. |
| `invert` | on | White particles (off: dark, as recorded). |
| `circle_crop` | on | A soft circle of the crop diameter, with the background mean outside it subtracted. |
| `local_shifts` | on | Picks from a refinement with local motion, or tilts from a polishing with per-particle motion: each tilt image cut at its own position. A tilt series' image warp from TomoPolish is applied either way. |
| `image_shifts` | empty | Per-image shifts from elsewhere (an .npz with `uid`, `tilt_uid`, `dx_a`, `dy_a` in Å per particle and tilt, for example another program's local deformation model evaluated at these picks), added to every cut position; images without an entry get none. Refinements of this job carry them, so they are not given again when cutting from such a refinement. |
| `include_dropped` | on | Picks from a refinement that left its worst-fitting particles out of the map (`drop_frac`): those particles are cut again too, at their last poses, so that the next refinement chooses afresh from all of them. Off, the drops compound: each refinement with `drop_frac` removes a further share of what the previous one kept. Duplicates stay out either way. |
| `layout` | relion | One stack per particle (RELION reads the job as it is) or one per series (far fewer files). |
| `dtype` | float16 | Stacks on disk: float16 or float32. |
| `gpus` | auto | auto: one free GPU; "all", "any:n" or a list share the series among GPUs. |
| `erase_gold` | off | auto: the gold disks marked by [[tomoreconstruct]] filled with the same noise. Off because erasing also takes the particle signal under each disk, while the beads, at a different place relative to each particle, average out. |

## Reading the results

- **`frames_mean`** (tilts per particle): close to the number of tilts under `max_dose` in the middle of the field,
  fewer near the edges, where high tilts move the particle out of the image.
- **`ctf` flip / none** (summary `ctf`, a warning): a test of the CTF, not a better map. A map from fitted stacks that
  is not better than from flip / none ones at a resolution says the fitted CTF adds no information there (defocus,
  hand or astigmatism off, or no signal); fitted should win wherever the CTF's oscillations are resolved.
- **The stacks figure** shows a few particles' tilt images. Premultiplied images look like CTF-filtered noise with
  rings of the CTF in their spectra; that is how they should look. Particles should sit in the box centre in every
  tilt; a drift with tilt angle means the alignment or the hand is off.
- **Scale**: the amplitude scale is 1 when the tilt series has none, as in RELION; no cos(tilt) factor is applied.
- **Re-extraction**: with a [[tomorefine]] job as picks, the job cuts again at the refined positions $X - M_s o$ and
  poses, for example at a finer binning; with a [[tomoctfrefine]] job as tilts, it cuts with the corrected defocus,
  shifts and warp. On EMPIAR-10164, cutting again at a refinement's local shifts gave 3.81 Å, against 3.84 Å without
  them.
- **Half sets**: the summary gives both halves' particle counts (`halves`) and warns when the smaller is less than half
  the larger, naming the most unequal series.
- **Dropped particles**: when the picks come from a refinement with `drop_frac`, the summary counts its left-out
  particles as `low_fit_included` (cut again, `include_dropped` on) or `low_fit_left_out`.

## Pitfalls

- **A box too small for the defocus.** The CTF's delocalised signal must fit in `box`; at high defocus and fine pixels
  raise it.
- **The wrong hand.** Thick samples then have their far side at the wrong defocus; extract with both hands and compare
  the refined maps.
- **flip or none stacks** are a test of the CTF, not a better map; a fitted map that is no better than them means the
  fitted CTF adds nothing at that resolution.
- **Random half sets on crowded picks** would share background between halves; let the job split by object.

## References

{{refs zivanov2022 burt2024 grant_grigorieff2015}}
