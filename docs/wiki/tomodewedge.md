# Fill the missing wedge: learned wedge filling of tomograms

## In plain words

A sample in the microscope can be tilted far, but not all the way round. It is like a sculpture photographed from the
front and the sides, but never from above. In the resulting three-dimensional picture, round things look stretched,
and their tops and bottoms are missing. This gap is called the **missing wedge**.

This step trains a neural network on your own data to fill the gap and to remove noise. It learns from objects that
lie in other directions in the same sample. The result is easier to look at and to search for proteins. But what the
network fills in is a guess and not a measurement, so it is never used to compute a map, and you should not measure
anything in it.

## The problem

*Fill the missing wedge (tomograms)* (TomoDewedge) trains a 3D convolutional network on the two half tomograms of a data set and
returns tomograms in which the missing wedge is filled with the network's prediction and the noise is reduced. The
method is that of DeepDeWedge (Wiedemann & Heckel 2024), which combines the wedge filling of rotated sub-tomograms
introduced by IsoNet (Liu et al. 2022) with Noise2Noise training on half tomograms (Lehtinen et al. 2018; cryoCARE,
Buchholz et al. 2019). The code is Celeris's own, written from the papers' descriptions. The job is marked
experimental in the dashboard.

The filled tomograms are for looking at, picking and segmentation. What the network puts in the missing wedge is
a prediction learned from other parts of the same tomograms, not a measurement. No extraction, refinement or
reconstruction job accepts a TomoDewedge job as its input (the job holds nothing that [[tomoextract]] or a 3D job
takes), and nothing should be measured on its output; [[tomopick]] can search the filled tomograms for
positions (`tomogram` wedge_filled), and [[tomohandpick]] and [[membranesegment]] take it as their tomograms input.

A tilt series covers a limited range of tilt angles, typically $\pm 50$ to $\pm 60$ degrees. By the central slice
theorem ([[projection]]), each tilt image gives one central plane of the specimen's Fourier transform, perpendicular to
the beam direction of that tilt. With the tilt axis along $y$, the planes of all tilts sweep a double wedge around the
$k_x$ axis; the double wedge around the $k_z$ axis between the planes of the two extreme tilts is never measured. For a
tilt range of $\pm 60$ degrees it is a third of the directions in the $k_x$-$k_z$ plane; for $\pm 50$ degrees, 44 %.
Weighted back-projection ([[tomoreconstruct]]) leaves these components at zero. Objects are elongated along $z$, and
surfaces whose normals lie in the missing wedge, such as the top and bottom of a vesicle, are missing from the
tomogram. Each half tomogram has, in addition, half the dose of the full one and its own noise.

## The idea in simple terms

A tomogram is like a sculpture photographed from the front and the sides but never from above or below: what faces up
or down is missing. A network can learn what such parts usually look like from the rest of the same tomogram, because
the specimen contains the same kinds of objects at many orientations. The trick is to create a training problem with a
known answer: take a piece of one half tomogram, turn it, cut away a second wedge in the tomogram's frame, and ask the
network to restore the piece as the other half tomogram shows it. The other half has independent noise, so the network
learns the signal, not the noise. What it fills in is a learned guess, useful for seeing and picking, not a measurement.

## The model

**Measured region.** For tilt $t$ with beam direction $n_t$ (a unit vector in the tomogram's frame: the third row of the
tilt matrix $A_t$, so that per-tilt axis angles and $x$ tilts are included), the measured plane holds the frequencies
$k$ with $k \cdot n_t = 0$. The beam directions of a tilt series lie on an arc shorter than 180 degrees, so $k \cdot n_t$
changes sign along the tilts exactly when one of the planes between two neighbouring tilts passes through $k$'s
direction. The measured region (the mask $M$) is therefore

$$M(k) = 1 \;\mathrm{if}\; \min_t\, k \cdot n_t \leq 0 \leq \max_t\, k \cdot n_t \;\mathrm{or}\; \min_t\, |k \cdot n_t| \leq \tau$$

with $\tau$ half a Fourier voxel, and $M^C = 1 - M$ the missing wedge.

**Data.** Two half tomograms $v^0$ and $v^1$ of the same specimen, reconstructed from the even and the odd movie frames
of every tilt (TomoReconstruct `halves`), or from the even and the odd tilts in angle order (`half_split` tilts, for
tilt series without movies). Their noise is independent. Each is put in units of one half's noise, as in [[denoise]].
Halves of the even and odd frames share the missing wedge and the signal at every frequency. Halves of the even and odd
tilts do not: each has its own mask (the second half lacks the extreme tilts), and their planes interleave, so beyond
the frequency $k_c$ where the planes of one half's neighbouring tilts, $2\Delta\theta$ apart, stop overlapping
(by the Crowther criterion about $1 / (2 D \Delta\theta)$ for a specimen of thickness $D$ and tilt step
$\Delta\theta$ in radians; the full series reaches $1 / (D \Delta\theta)$) the two halves hold different components rather than the same
signal with independent noise. The job measures $k_c$ from the two halves' shell correlation on a central crop, in the
region both halves measured: $k_c$ is the last shell before two shells in a row correlate below 0.1. It trains only
below $k_c$, and the filled tomogram takes the raw tomogram's components above it.

**Training pairs.** Sub-tomograms $v^0_i$, $v^1_i$ are cut at the same places of both halves. For each pair and each
time it is used, a rotation $R$ is drawn uniformly from SO(3) and applied to both cubes. The rotated input then gets the
missing wedge once more, in the fixed frame of the tomogram:

$$x = F^{-1}\, M\, F(R\, v^0_i), \qquad y = R\, v^1_i$$

The input $x$ lacks both $M^C$ and the rotated wedge $R M^C$; the target $y$ is measured on $M_R = R M$ (a frequency $k$
is measured in $R v$ where $R^T k$ is measured in $v$, so $M_R$ follows from the rotated beam directions $R n_t$).

**Loss.** The loss of DeepDeWedge (their eq. 2) compares the network's output $f(x)$ with the target only on the
Fourier components the target has:

$$\ell = \| (M M_R + 2\, M^C M_R)\; F(f(x) - y) \|^2$$

On $M M_R$, where both the input and the target are measured, this is Noise2Noise denoising: the target's noise is
independent of the input, so the expected loss is the error against the clean signal plus a constant. On $M^C M_R$, the
components the extra wedge removed from the input but the target still has, the network learns to predict a missing
wedge from data that have one. The target's own wedge, $M_R^C$, never enters. The factor 2 inside the norm (`wedge_factor`)
weighs the wedge components four times in the squared error. Which half is the input is drawn at random each time
(the halves are exchangeable).

**Missing-wedge update.** The training inputs have two missing wedges, the final inputs one. DeepDeWedge (their eq. 3),
following IsoNet, therefore fills the inputs' own missing wedge with the network's current prediction a few times
during the training, keeping the measured components:

$$v^0 \leftarrow F^{-1}\left( M\, F(v^0) + M^C\, F(f(v^0_{raw})) \right)$$

The network is given the raw half $v^0_{raw}$, which is what the training gives it at $R = I$ ($M F(v^0)$ never
changes); this differs from the paper, which passes the updated input, because Celeris's network adds a correction to
its input and would otherwise compound earlier fills. The targets are never updated (their wedge is outside the loss).
The job applies the update to the whole input tomograms with one FFT each, `n_updates` times spread over the training
time, at most 30 % of it. Updates are off by default: they did not improve the held-out scores.

**Inference.** Each half tomogram, unchanged, passes through the network, tiled with overlap, and the two outputs are
averaged (`inference` halves, as the paper; full: the full tomogram as $f/2$ in half-noise units, in one pass).

## The algorithm

1. The training tomograms (`train_items`) are read, Fourier-binned to `apix_a` when it is coarser than their voxel, and
   put in half-noise units; their measured masks are made from the beam directions of their enabled tilts.
2. Cube centres on a grid of half a cube (`patch_px`) are scored by the covariance of the two halves inside the cube,
   which is the signal power (the noise is independent), and the `content_fraction` with the largest score is kept, so
   that vacuum and empty ice do not dominate the training. A strip of each tomogram, the last eighth in $y$ and at least
   one turned cube wide, is kept out (`hold_out`).
3. Training: each step draws `batch` cubes, cuts them with the margin a turned cube needs ($\sqrt{3}$ times the side),
   rotates them by trilinear interpolation, applies the extra wedge, and takes an Adam step on the masked Fourier loss
   (learning rate $3 \cdot 10^{-4}$ with a warm-up and cosine decay, the gradient norm clipped at 1, mixed precision on
   a GPU).
4. The run ends after `steps` steps or at `time_s`, the wedge updates included. The updates fall at even fractions of
   the training time and take at most 30 % of it.
5. Every 50 steps the loss on 32 held-out cubes at fixed rotations is recorded and the best weights are kept; the
   scores are then taken on the other half of the held-out cubes.
6. The held-out scores and the training figure; the network is saved with the job.
7. Every tomogram (`apply`) is filled from its halves and written (float16, the input's names, at the working voxel);
   per tomogram a section figure and the isotropy numbers. The tomogram page can show the raw, denoised and
   wedge-filled versions side by side.

## A worked example

For a tilt range of ±60° the missing wedge has a half-angle of 30° about $k_z$: a third of the directions in the
$k_x$-$k_z$ plane (Figure 1, left); at ±50° it is 44 %. A sphere imaged so is elongated along $z$ by the factor 1.55
(Radermacher 1988), and a membrane parallel to the specimen plane vanishes (Figure 1, right). The training input lacks
both the tomogram's wedge and a second, rotated one, so for a random rotation it lacks up to two thirds of the
directions; the network learns to fill the second from the target, which still has it. On a held-out strip of the RELION
5 tutorial data (EMPIAR-10164, HIV-1 virus-like particles, TS_01 and TS_03), after 15,000 training steps, what
the network put into that second wedge correlated at 0.80 with the independent half between 320 and 128 Å; on *S. pombe*
lamellae (EMPIAR-10988 TS_026, TS_027) at 0.03 to 0.15 ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/tomodewedge-measured.md)).

{{figure tomo-missing-wedge "Left: the beam directions of a single-axis tilt series at five tilts, and the central sections in Fourier space that 41 tilts from −60° to +60° sample, with the missing wedge. Right: an object constant along the tilt axis and its weighted back-projection from those tilts, without noise: (1) the vesicle's top and bottom and (2) a sheet parallel to the specimen plane are lost, (3) particles are elongated along z. Computed with `celeris.tomo_reconstruct.project_volume` and `reconstruct`."}}

## In the code

The measured region of a tilt series, from the beam directions:

{{code celeris.dewedge.measured_mask}}

The loss on one batch of cubes: the masks of the turned cubes and the weighted Fourier error.

{{code celeris.dewedge.Task.loss}}

The missing-wedge update (DeepDeWedge's eq. 3):

{{code celeris.dewedge.fill_wedge}}

The network is a 3D residual U-Net without normalisation layers, shared with [[denoise]], and is applied to whole
tomograms in overlapping tiles.

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `apix_a` | 0 | Working voxel size (Å); 0: the tomogram's own. |
| `train_items` | 4 | The first this many tomograms train one network. |
| `time_s` | 1200 | Training time (s), wedge updates included. |
| `steps` | 0 | Training steps; 0: as many as `time_s` allows. |
| `patch_px` | 64 | Sub-tomogram side (voxels; DeepDeWedge used 80 to 96). |
| `batch` | 4 | Sub-tomograms per step. |
| `content_fraction` | 0.5 | Share of the cube grid with the most signal that is trained on. |
| `n_updates` | 0 | Missing-wedge updates of the inputs during training; off because they did not improve the held-out scores. |
| `wedge_factor` | 2.0 | Weight of the components missing from the input but present in the target. |
| `width` | 32 | Network channels at the top level (DeepDeWedge: 64). |
| `levels` | 3 | Number of poolings. |
| `hold_out` | on | A strip of each training tomogram is not trained on. |
| `network` | 0 | An earlier TomoDewedge job whose network is used without training. |
| `apply` | all | all: every tomogram; training: only the training ones (a quick look). |
| `inference` | halves | halves (each half through the network, the two averaged) or full (the full tomogram in one pass). |
| `seed` | 0 | Random seed of the training. |
| `gpus` | auto | The GPU the queue runs it on. |

## Reading the results

**Held-out scores** (training figure, summary `heldout`). In the held-out strip, at fixed rotations, the network does
the training task on cubes it never saw: the prediction from one half with the extra wedge is compared with the other
half. `wedge_cc` is the shell correlation in $M^C M_R$, the wedge removed from the input. The raw input is zero there,
so any positive correlation means that what the network filled agrees with independent data it never saw.
`measured_cc` is the correlation in $M M_R$ beside that of the raw input (`measured_cc_raw`): the denoising. The
low and middle bands are 2 - 5 Fourier voxels of the cube and 5 Fourier voxels to 1/(3 voxels); each band's value is one
correlation from its summed cross and auto powers. The cubes scored are not those the checkpoint was chosen on. The test removes a second
wedge in a rotated frame, not the tomogram's own wedge, so it measures the network's skill at the task, not the error
of the final tomogram's wedge.

**Isotropy** (summary `isotropy`, the section figure's subtitle). Per tomogram, on a central crop, the mean Fourier
power inside the missing wedge divided by that in the measured region, between 100 Å and four voxels: about 0 for the
raw tomogram, larger once filled. With `inference` halves, `halves_cc_wedge` is the correlation of the two halves'
filled outputs in the wedge. Both outputs come from one network trained on both halves, so this is a sanity check and
neither a resolution nor evidence that the filled content is right. The section figure shows XY and XZ sections and the
Fourier power in the $k_y = 0$ plane, where the missing wedge appears as the dark double cone around $k_z$.

**Template matching** on a filled tomogram: the search-size cut-off assumes independent noise in every voxel, which a
filled tomogram does not have, so [[tomopick]] with `tomogram` wedge_filled takes its cut-off from the same search on a
phase-randomised copy (`cutoff` auto). The template still gets the tilts' missing wedge unless `wedge` is off; which of
the two suits a filled tomogram was not measured with the job. Extraction always cuts from the tilt images.

## Pitfalls

- **Measuring on filled tomograms.** The filled wedge is a prediction; no extraction or refinement job takes
  this job as input, and nothing should be measured on its output.
- **Expecting better picks.** On EMPIAR-10988 TS_026 neither template matching nor the learned picker found ribosomes
  better in filled tomograms than in Noise2Noise-denoised ones (template matching best F1 0.49 against 0.62;
  [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/tomodewedge-measured.md)).
- **Halves from the even and odd tilts** share signal only at low resolution, which limits the result to it; use frame
  halves where the movies exist.
- **Reading `halves_cc_wedge` as evidence.** Both filled halves come from one network trained on both; the held-out
  `wedge_cc` is the test.

On a simulated tomogram with a known truth (balls and shells, tilts ±60° in 3° steps), the filled wedge correlates with
the truth where the raw tomogram has nothing (above 0.4 between 0.02 and 0.1 cycles per voxel, above 0.3 between 0.1
and 0.2), and the filled tomogram's error is below 0.9 times that of the raw average of the two halves (measured by
tests/test_dewedge.py::test_dewedge_fills_the_wedge_of_a_phantom).

## References

{{refs wiedemann2024 liu2022 lehtinen2018 buchholz2019 radermacher1988}}
