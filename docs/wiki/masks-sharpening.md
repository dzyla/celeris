# Masks, B-factors and sharpening

## In plain words

A fresh map has two flaws: it is surrounded by noise, and it looks blurred. Two simple operations deal with them. A
**mask** marks where the protein is, so that the empty space around it can be ignored. **Sharpening** strengthens the
fine detail that was weakened on the way from the protein to the map.

Both help you see what is there, and both can mislead when overdone. A mask that cuts too close makes the map look
better than it is, and too much sharpening turns noise into something that looks like detail. This page explains how
Celeris chooses each, and how to notice when it went too far.

## The problem

A reconstruction straight from the half maps looks blurred and sits in a box full of noise. Two operations turn it
into a map to interpret. A **solvent mask** separates the particle from the noise around it: for measuring the
resolution, for cleaner references during refinement, and for the final map. **Sharpening** restores the
high-frequency amplitudes that the imaging damped, by fitting and undoing an overall **B-factor**. This page explains
both as Celeris does them, how the resolution varies across a map (local resolution), and, in two sentences, density
modification.

## The idea in simple terms

A mask is a stencil laid over the map: inside, the particle is kept; outside, the solvent noise is cut away. Like any
stencil it must not cut into the object, and its edge must be soft: a hard edge is itself a fine detail, and both half
maps share it, so they agree on it whether or not they agree on the particle.

Sharpening is like turning up the treble on a muffled recording. Everything that blurs the particles damps fine detail
more than coarse detail, in a smooth and predictable way; measuring how fast the amplitudes fall with frequency and
undoing that fall brings the detail back. Turned up too far, the treble brings up the hiss as well. The picture
ignores that the blur differs across the map; local resolution and local filtering, below, deal with that.

## Solvent masks

Outside the particle a half map holds only noise. That noise lowers the FSC (the resolution measured is that of
particle plus solvent, [[fsc]]), it enters the references the particles are aligned against, and it is what sharpening
amplifies in the final map. A mask $m(r)$, 1 on the particle and 0 in the solvent, removes it. Two properties matter:

- **It must hold all the particle's density**, including weak, flexible parts; a mask that cuts density removes
  signal and makes the halves agree on the cut edge.
- **It must be soft.** A sharp edge has a spectrum that rings far out in frequency; multiplying both half maps by it
  convolves their spectra with that ringing, which makes them correlate at high frequency by itself. A cosine edge
  limits that, and phase randomisation measures and removes what is left ([[fsc]]).

The edge used everywhere is a raised cosine over the distance $d$ from the mask's core, after an extension $e$, over a
width $w$:

$$m(d) = \frac{1}{2}\left(1 + \cos\left(\pi\, \mathrm{clip}\left(\frac{d - e}{w}, 0, 1\right)\right)\right)$$

### What the edge does to the FSC

Figure 1 masks the simulated half maps of the [[fsc]] page (a small protein in a 64 Å box, 1 Å per voxel, an FSC of
the unmasked halves that crosses 0.143 at 3.50 Å) with one tight core, once with a sharp edge and once with a 6 Å
cosine edge. The sharp-edged mask alone makes randomised halves correlate 0.18 at 3.5 Å, and the masked FSC crosses
0.143 at 2.71 Å; the correction brings it to 2.88 Å. With the soft edge the mask's own correlation is 0.01 at 3.5 Å,
and the masked and corrected FSCs agree (2.89 Å). Both corrected numbers agree, as they should; but the correction is
only reliable while the mask's own correlation stays well below 1, so the soft mask is the safe one.

{{figure mask-softness-fsc "A sharp and a soft edge on the same tight mask core (4 % of the box). Dashed: the FSC of the masked half maps; dotted: the FSC that the mask makes from halves whose phases were randomised past the shell where the unmasked FSC falls below 0.8; solid: the corrected FSC; grey: unmasked. Computed with `celeris.abinitio.corrected_masked_fsc` on the simulated half maps of [[fsc]]."}}

### The automatic mask

The default mask of Refine3D, HeteroRefine and InitialModel (`mask` auto) is made from the current half maps, every
iteration once the map is better than 15 Å (a dynamic mask). `static` makes it once from the starting map; `none`
refines in the particle sphere and measures the final resolution in a mask made from the final map. LocalRefine's
default (`mask` static) is its focus mask as given; its `dynamic` makes the mask from the region's map every iteration
below 15 Å, within the focus mask. The automatic mask is made in five steps:

1. Low-pass the map, on a coarse working grid of voxels about a quarter of the low-pass (a mask has no finer detail;
   this keeps it cheap enough to make every iteration). There are two rules. The alignment masks a refinement makes
   during its iterations use 1.5 × the resolution, at least 8 Å and at most 15 Å. The final and report masks, and
   the masks of coarse maps (tomography, subtomogram averaging), use 1.5 × the resolution, at least 8 Å and at most a
   quarter of the box, but that upper limit never below 15 Å. Both give 8 Å for a 4 Å map. For a 12 Å map in a box of
   at least 72 Å, the first gives 15 Å and the second 18 Å: a fixed 15 Å low-pass of a coarse map would let the noise
   between 15 Å and the map's resolution set the threshold, and only the brightest density would stay in the mask.
2. Threshold at $\mu + k \sigma$, where $\mu$ and $\sigma$ are the solvent level and noise. With half maps,
   $\mu = 0$ and $\sigma$ is the noise of $(h_1 - h_2)/2$ low-passed the same way (pure noise with the statistics of
   the average, measured over the whole box); otherwise the robust spread of the low-passed map outside the particle.
   The refinements and MaskCreate (`sigma_level`) use $k = 5$, and the threshold is at least 3 % of the way from
   $\mu$ to the peak.
3. Keep the connected pieces at least 5 % the size of the largest (specks of noise and detached blobs go).
4. Grow the core by $e$ = 3 Å and add a cosine edge of $w$ = 6 Å along the exact Euclidean distance from it, then
   interpolate to the map's grid in the working grid's own frame (a Fourier crop keeps voxel 0 in place: working
   voxel $j$ lies at $j$ times its voxel size from the box corner, as map voxel $i$ lies at $i$ times the pixel size).
5. Check that the mask does not cut the particle: the share of the strong density (the map low-passed to 15 Å, or to
   the low-pass of step 1 for a map coarser than 10 Å, above 15 % of its peak) where the mask is below 0.05 may be at
   most 2 %, and at most 1 % for a mask holding less than 8 % of the box or falling into five or more pieces. A mask
   that fails is made again with a wider low-pass, lower thresholds and a larger extension; if none passes, the
   resolution is measured in the soft sphere. The job's summary and warnings record the outcome. A mask the user gave
   is not replaced (sharpening warns when density lies outside it).

During a refinement each half's alignment reference is masked by a mask made in the same way from that half's own map
(the threshold from the noise of the average, its cosine edge at least 1.5 times the current resolution wide), while
the FSC, the weights and the final map use the mask of the average. A small particle in a large box needs one more
rule. When the mask holds only a few per cent of the box, the phase-randomised halves correlate strongly inside it,
and the 0.143 crossing of the corrected FSC can be set by the correction rather than by the data (the crossing falls
where the randomised-phase FSC is still 0.2 or more, or the curve falls back to the unmasked FSC, [[fsc]]). When that
happens and the mask's bias shows, the automatic mask is made again with its extension $e$ raised in steps of 3 Å, up
to 18 Å more, and the first extension whose crossing the correction does not decide is used for that iteration (and
for the final and report masks). Masks of `mask_tighten` modes other than off, focused and helical masks are not
grown. On haemoglobin (EMPIAR-10250, 64 kDa, 20,000 particles, box 192 at 1.117 Å per pixel, C1; Refine3D at its
defaults from the deposited model PDB 6NBC low-passed to 20 Å), whose automatic mask holds about 2 % of the box, the
mask grew; the reported resolution was 7.94 Å instead of 11.29 Å, and the map's FSC against the model map
crossed 0.143 at 6.68 Å instead of 8.52 Å (0.5 at 10.07 Å instead of 10.23 Å; [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/masks-sharpening-small-mask.md)).

In a refinement these choices are the same at every resolution below 5.3 Å (the low-pass stays at 8 Å, the edges at 3
and 6 Å). The setting `mask_tighten` (off by default) of Refine3D, HeteroRefine and LocalRefine changes them with the
resolution $r$ of the previous iteration, linearly in $f = \mathrm{clip}((8 - r)/(8 - 3), 0, 1)$: *edges* takes $e$
from 3 to 1.5 Å and $w$ from 6 to 4.5 Å; *peak* sets the threshold by the peak (a low-pass to $r$ itself, a threshold
of at least 20 % of the peak, $e$ = 6 Å, $w$ = 8 Å at every resolution), so that the threshold rises against weak and
disordered density as the map sharpens; *peak_edges* is *peak* with $e$ from 6 to 3 Å and $w$ from 8 to 5 Å. Each
iteration's mask volume and settings are kept in the job's history; the measurements are on [[refine3d]].

MaskCreate ([[maskcreate]]) makes the same kind of mask with your choices on top: a threshold, regions to keep or
exclude, segments, cuts at a domain's neck, holes filled. Its mask editor previews exactly the mask the job writes. The
loose and spherical masks of the FSC set ([[fsc]]) are made from the tight one.

## The B-factor

Everything that blurs the particles (motion within a frame, radiation damage, specimen flexibility, small errors in
the poses and the CTF, the detector) damps high frequencies roughly like a Gaussian. For the amplitudes $|F|$ of the map
at spatial frequency $s = 1/d$ (Å⁻¹):

$$|F_{obs}(s)| = |F_{true}(s)|\; e^{-B s^2 / 4}$$

$B$ (Å²) is the overall temperature factor. For a protein beyond about 10 Å the true amplitudes fall slowly and
smoothly, so a **Guinier plot**, $\ln |F(s)|$ against $s^2$, is close to a straight line of slope $-B/4$. Fitting that
line estimates $B$; multiplying the map by $e^{+B s^2/4}$ undoes the damping. Celeris writes the B as applied, so a
negative value sharpens; typical values for a 3 Å map are -50 to -150 Å².

### A worked example

Figure 2 sharpens the simulated half maps of Figure 1 with Sharpen's own code, in the soft mask. The signal was blurred
by a known amount: atoms of B 20 Å² drawn as Gaussians, then a further B of 60 Å². Between 10 Å and the resolution,
3.0 Å, the masked map's ln amplitude falls on a straight line of slope -26.4 Å², so the applied B is
$4 \times (-26.4) = -106$ Å². After sharpening the amplitudes are flat out to the resolution. The map at $B = 0$ is
blurred, at the fitted B its features are sharp, and at twice the fitted B the noise near the resolution limit is
lifted as much as the signal.

{{figure sharpen-guinier "Sharpening simulated half maps (box 64 at 1 Å per voxel, resolution 3.0 Å in a soft mask). Left: the Guinier plot of the masked average of the halves, its straight-line fit from 10 Å to the resolution, and the amplitudes after sharpening. Right: a 7 Å slab of the map filtered with the FSC weight at B = 0, at the fitted B, and at twice it. Computed with `celeris.sharpen.postprocess`."}}

## How Sharpen does it

[[sharpen]], and the `sharpen` option of the refinement jobs (which runs the same code on their own half maps and
mask), follows the post-processing of RELION (Scheres 2012):

1. **The FSC** of the half maps in the mask, corrected by phase randomisation and for the leakage of the shells the
   halves share ([[fsc]]); its 0.143 crossing sets the resolution and the low-pass. Shells past the last one the half
   maps hold data in (a band-limited reconstruction) get no FSC, and the low-pass is never finer than that shell.
2. **The amplitudes**: `fit_method` empirical (the default) takes the masked map's RMS amplitude per shell; relion takes
   the mean amplitude of the unmasked map, weighted by the FSC. A detector MTF (`mtf`) is divided out first.
3. **The Guinier fit**: a straight line through ln amplitude against $s^2$ from `fit_from_a` (10 Å) to `fit_to_a` (by
   default the resolution; Nyquist for relion). The applied B is 4 times the slope. The fit is also made on each half
   of the range: if the two B-factors differ by more than 50 Å² or 30 % of the fitted B, whichever is larger, the plot
   is curved and one B over- or under-sharpens part of the range, and a warning (for an automatic B) says which.
4. **The filter**:

$$f(s) = \frac{1}{\mathrm{MTF}(s)}\; e^{-B s^2 / 4}\; \sqrt{\frac{2\,\mathrm{FSC}(s)}{1 + \mathrm{FSC}(s)}}\; \mathrm{edge}(s)$$

   The FSC weight (Rosenthal and Henderson 2003) turns down shells with little signal, so that sharpening does not lift
   noise as much as signal; it is zero past the FSC's first zero. The edge is a cosine over `edge_shells` (2) shells at
   the resolution.
5. **Checks**: the share of the 15 Å low-passed density outside the mask (over 2 %: the mask cuts the particle); the
   phase-randomised FSC at the resolution (over 0.2: the mask alone correlates the halves); a Guinier fit on few shells
   or with $r^2$ below 0.8; single-shell dips in the unmasked FSC.

## Local resolution

Resolution varies across a map: a rigid core is better resolved than flexible loops or a detergent belt. The local
resolution (Sharpen's `local_res`, after blocres, Cardone et al. 2013) is a windowed FSC. At the points of a grid inside
the mask, both half maps are cut out in a cube of `local_window_a` (by default about 7 times the global resolution, at
least 20 pixels and 20 Å, at most half the box) times a smooth sphere, and the FSC of the two windows crosses 0.143 at the local resolution (linear
between shells). The crossing is counted from shell 2 and needs two shells in a row below 0.143: each window's mean is
removed, so its first shell (13 Fourier voxels of a 20-pixel window) is mostly noise and can fall below 0.143 in
well-resolved density. Each measured point then takes the median of its 3 × 3 × 3 neighbours on the grid, and the
grid is interpolated to every voxel (localres.mrc).

On synthetic half maps with two regions of known resolution (three maps, true resolutions 2.66-8.56 Å), the median
local resolution of each region at the default window was finer than its true value by 2-16 %, most in the coarsest
region (7.18 Å for a true 8.56 Å), where the window, set from the global resolution, is small for the region; with a
window of five to seven times each region's own resolution, the regions lay within 7 % of their true values. Three
caveats: these are windowed FSCs without the phase-randomisation correction (relion_postprocess `--locres` corrects
each window, so its values differ from these); neighbouring windows overlap, so the map is smooth by construction; and
a window centred on the edge of the density also holds solvent noise, so the surface reads coarser than the interior:
on a synthetic map whose core has a true resolution of 3.23 Å throughout, the local resolution was 4.20 Å (median)
within 2-4 voxels of the mask edge and 3.50 Å deeper than 9 voxels. A small, weak protrusion that reads a
few Å worse than the density around it is therefore not, by itself, evidence of a flexible part. Other estimators use
local statistical tests instead of windowed FSCs (ResMap; Kucukelbir et al. 2014).

The **locally filtered map** (localres_filtered.mrc) low-passes every voxel to its own local resolution, blending maps
filtered at a ladder of resolutions; sharpened with the global B, each level is also weighted by the FSC shape shifted
to its resolution, so that sharpening does not lift the noise inside each voxel's limit. The windows are measured
outside the mask too, wherever the average of the halves (low-passed to 15 Å, or to 3 times the global resolution if
that is coarser) stands 4 robust standard deviations above the solvent outside the mask, and within 8 Å of such
density; the solvent itself reads the window's size, so it is low-passed the most. A refinement's automatic mask often leaves out
the weakest, most flexible density, and this keeps that density from being sharpened at the resolution of the core.
Before the levels are chosen, the logarithm of the local resolution is smoothed with a Gaussian whose standard deviation
equals the global resolution, then clamped at it. Other programs sharpen locally from an atomic model (LocScale;
Jakobi et al. 2017) or with a trained network (DeepEMhancer; Sanchez-Garcia et al. 2021). A locally filtered or locally
sharpened map is for interpretation only: its FSC is not a resolution, and the half maps remain the evidence. The
locally filtered map is made once, from the final half maps; during a refinement the references can be regularised
region by region instead, each half from its own local power ([[localreg]], the `local_reg` setting).

## Density modification

Sharpening uses one fact about proteins: their amplitudes fall smoothly. [[densitymodify]] uses another, the
distribution of density values inside and outside the particle, to improve each half map alone, in the manner of the
maximum-likelihood density modification of Terwilliger et al. (2020); its page has the model and the measurements.

## In the code

How `mask_tighten` moves the edges and the low-pass with the resolution:

{{code celeris.masking.tighten_settings}}

The automatic mask: low-pass, threshold from the half-map noise, the connected pieces, the soft edge.

{{code celeris.masking.auto_mask}}

The cosine edge along the Euclidean distance:

{{code celeris.masking._soften}}

The sharpening: in `postprocess`, `b_auto = 4 * slope` is the B as applied, the `fsc_weight` branch the FSC weight cut
at the FSC's first zero, and `edge` the cosine low-pass. `sharpening_gain` combines the B term and the weights in log
space, so that a large B never overflows where the weight is zero.

{{code celeris.sharpen.postprocess}}

{{code celeris.mapfilter.sharpening_gain}}

The locally filtered map:

{{code celeris.localres.local_filter}}

## Settings

This page has no job of its own. The mask settings are on [[maskcreate]] and the refinement pages ([[refine3d]]:
`mask`, `mask_tighten`); the sharpening and local-resolution settings (`b_factor`, `fit_method`, `fit_from_a`,
`fit_to_a`, `mtf`, `edge_shells`, `local_res`, `local_window_a`) are on [[sharpen]].

## Reading the results

- **The Guinier plot** of a Sharpen job should be close to straight between 10 Å and the resolution; a curved plot gets
  a warning with the B of each half of the range.
- **The warnings on the mask**: density outside the mask (the mask cuts the particle), a high randomised-phase FSC at
  the resolution (the edge is too sharp or too tight).
- **The local-resolution map** shows which parts of the map can be read at which detail; the surface reads coarser
  than the interior by construction.

## Pitfalls

- **Over-sharpening**: a B that is too negative makes noise look like side chains (Figure 2, right). Compare with the
  locally filtered map, and do not trust density beyond the local resolution.
- **A mask cut to the map** at a high threshold removes weak density from the sharpened map and inflates the tight
  FSC; the corrected FSC protects the number, not the map.
- **The B-factor is not a quality score on its own**: it also depends on the mask, the fit range and the MTF
  correction. Without an MTF the fitted B also makes up for the detector, which over-weights the middle resolutions.
- **Compare maps at one B**: two maps sharpened with their own automatic B look different even when their signal is
  the same.

## References

{{refs rosenthal_henderson2003 chen2013 scheres2012b cardone2013 kucukelbir2014 jakobi2017 sanchezgarcia2021 terwilliger2020}}
