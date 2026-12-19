# Resolution: the Fourier shell correlation

## In plain words

How sharp is a map? There is no original to compare it with. So the particles are divided into two halves at random, and
each half makes its own map. Detail that is really there appears in both maps. Noise is different in each. The two maps
are compared for coarse detail, then for finer and finer detail, and the point where they stop agreeing is called the
**resolution**. A resolution of 3 Å means that the halves still agree about details of that size, which is enough to see
the side chains of a protein.

The test is only as honest as the two halves are independent. If they have something in common besides the protein, they
agree about that too, and the number looks better than the map is. The two usual ways to be fooled are halves that
"compared notes" during processing, and a mask cut so closely that both maps share its outline.

{{demo fsc "Two simulated half maps of beta-galactosidase (PDB 5A1A). To keep it fast, one 18 Å thick layer stands for the map, so the curve compares rings instead of shells. Blue: how well the halves agree, detail size by detail size; the resolution is read where the curve falls below 0.143. Dashed: the agreement that the map's likeness to the real protein corresponds to, which is known here because the protein is known. The FSC of the masked halves is shown as it is, without the correction for the mask that Celeris applies."}}

Four things to try:

1. **Add particles.** The curve moves to the right and finer detail appears, but each step costs more: from 10,000 to
   100,000 particles gains less than from 1,000 to 10,000.
2. **Choose the soft mask.** The noise around the protein no longer counts, and the resolution improves. This gain is
   real: the dashed curve moves too.
3. **Choose the mask that is too tight.** The blue curve rises above the dashed one, and the halves agree about the
   edge of the mask. This is why Celeris reports a corrected curve.
4. **Let the halves share some noise.** The curve stays high to the very end, while the map is no better. A curve that
   does not come down to zero is a warning.

## The problem

A new cryo-EM map has no ground truth to be compared with, yet every map needs a resolution: the size of the finest
detail it can be trusted for. Cryo-EM therefore measures resolution by self-consistency. The particles are split into
two halves, a map is made from each, and the two maps are compared frequency by frequency. Where they agree the maps
hold signal; where they stop agreeing they hold noise. The agreement per frequency shell is the **Fourier shell
correlation** (FSC), and the resolution is read where it falls below a threshold. This page defines the FSC, explains
why the two halves must never share information, where the thresholds 0.143 and 0.5 come from, how the effect of a
mask is removed by phase randomisation, and what the directional FSC adds.

## The idea in simple terms

Imagine two people who each transcribe half of a set of recordings of the same faint speech. Where both transcripts
agree, the speech was audible; where they differ, each person was guessing. The FSC does this for detail of every
size: for coarse features the two half maps agree almost perfectly, for finer features the agreement fades, and past
some size it is no better than chance. The comparison only works if the two people never compared notes: if they
did, they would agree on their guesses too. In cryo-EM, "comparing notes" means aligning both halves to a common
reference, and the safeguard is the **gold-standard** split described below.

The picture leaves out the mask. The maps are boxes that are mostly solvent noise around the particle; how much of
the box is compared changes the number, and that effect has its own correction.

## The model

For two half maps with Fourier transforms $F_1, F_2$ ([[fourier]]), the correlation over the shell of radius $k$ (all
Fourier voxels $q$, in cycles per box, with $\mathrm{round}(|q|) = k$) is

$$\mathrm{FSC}(k) = \frac{\sum_{|q| = k} \mathrm{Re}\left(F_1(q)\, \overline{F_2(q)}\right)}{\sqrt{\sum_{|q| = k} |F_1(q)|^2} \; \sqrt{\sum_{|q| = k} |F_2(q)|^2}}$$

A shell $k$ of an $L$ Å box corresponds to the resolution $d = L / k$ Å. The FSC is 1 where the halves are identical
and scatters around 0, within about $1/\sqrt{n_k}$ for $n_k$ voxels in the shell, where they are independent noise.

**What the FSC measures.** If each half is the same signal plus independent noise of equal power, with
signal-to-noise ratio $\mathrm{SNR}$ per shell in one half map, the expected FSC is

$$\mathrm{FSC} = \frac{\mathrm{SNR}}{1 + \mathrm{SNR}}, \qquad \mathrm{SNR}_{half} = \frac{\mathrm{FSC}}{1 - \mathrm{FSC}}$$

and the full map, made from twice the particles, has twice that SNR. Rosenthal and Henderson (2003) derived from this
how well the full map (the average of the two halves) correlates with the true structure:

$$C_{ref} = \sqrt{\frac{2\,\mathrm{FSC}}{1 + \mathrm{FSC}}}$$

**Thresholds.** A resolution is one number read from a curve, where the curve crosses a threshold:

- **0.143**: half-map $\mathrm{FSC} = 0.143$ gives $C_{ref} = 0.5$. The full map then correlates 0.5 with the truth,
  the criterion X-ray crystallographers use for a figure of merit (Rosenthal and Henderson 2003). It is the
  headline number of every Celeris refinement.
- **0.5**: the older, stricter half-map criterion, at which $C_{ref}$ = 0.82. It is reported alongside, and it is the
  usual reading of a map-against-model FSC (one map against an independent model, where no square root applies).

A threshold reading summarises the curve; it depends on the mask and on the correction below. Fixed thresholds have
been criticised in favour of criteria that depend on the number of voxels per shell (van Heel and Schatz 2005).
The EM Validation Task Force recommends reporting the full curve and comparing the FSC with and without the mask
(Henderson et al. 2012); Celeris reports both (below).

**The simplification.** The relation between FSC, SNR and $C_{ref}$ assumes that both halves hold the same signal and
independent noise of equal power, spread evenly over the shell. Real half maps are close to this when the halves are
refined apart and the mask is soft; the sections below deal with the cases where they are not.

$C_{ref}$ is also the weight given to each shell when a map is shown or used as a refinement reference (when local
regularisation is off, [[localreg]]): noisy shells are turned down, not cut. This is the figure-of-merit weighting of
Rosenthal and Henderson (2003). It is not the minimum-mean-square-error (Wiener) gain, $C_{ref}^2 = 2F/(1+F)$, which
turns noisy shells down more steeply.

## A worked example

Figure 1 simulates two half maps of a known structure: a density map of bovine pancreatic trypsin inhibitor (a public
PDB model of 58 residues) in a 64 Å box at 1 Å per voxel, with a B-factor fall-off of 60 Å², and white noise added
independently to each half. The FSC of the halves crosses 0.143 at 3.50 Å and 0.5 at 4.42 Å (interpolated; 3.56 and 4.57 Å by
the shell rule). Because
the truth is known here, the prediction can be checked: the correlation of the averaged halves with the truth (green)
follows $C_{ref}$ computed from the half-map FSC (dashed) and crosses 0.5 at 3.55 Å, where the half-map FSC crosses
0.143.

{{figure fsc-halfmaps "Half maps of a simulated structure and their FSC. Left: a 7 Å slab of the true map and of the two half maps. Right: the FSC of the two half maps (blue), the correlation with the truth it predicts, $C_{ref} = \sqrt{2F/(1+F)}$ (dashed), and the correlation of the averaged halves with the truth (green). Box 64 at 1 Å per voxel; computed with `celeris.abinitio.fsc_maps` and `celeris.maputil.resolution_from_fsc`."}}

**Reading the crossing.** The resolution reported is $L / (i - 1)$ for the first shell $i$ below the threshold, that
is, the last shell at or above it (the rule of RELION's post-processing): 3.56 Å in Figure 1. Jobs also report the
crossing interpolated between the two shells (3.50 Å), which moves smoothly as the data improve. Compare runs by the
interpolated number or by the mean FSC over a band, not by the shell-quantised one: near 3 Å in a 256 Å box,
neighbouring shells are 0.035 Å apart. Shells past the last one the half maps hold data in are not a number (NaN)
and end the curve.

## Gold-standard half sets

The FSC measures what two independent reconstructions agree on. If the halves are not independent it measures
something else, and always comes out too high. The classic failure: all particles are refined against one reference
and split afterwards. The noise the particles were aligned to is then common to both halves, the FSC reads it as
signal, and with enough iterations a refinement can "resolve" detail that was never in the data. The remedy, the
**gold standard** (Scheres and Chen 2012), is to refine the two halves entirely apart: each half's particles are
aligned only against that half's map, from a start at low resolution, where the two halves would agree anyway.

Figure 2 shows the effect with the simulated maps of Figure 1. When 40 % of the noise power is the same in both halves,
their FSC never falls below 0.143, while the map itself agrees with the truth only as well as an FSC that crosses
0.143 at 3.7 Å. For independent halves the two curves coincide.

{{figure fsc-gold-standard "What shared noise does to the FSC. Solid: the FSC of the two half maps. Dashed: the half-map FSC that the averaged map's correlation with the truth corresponds to, $F = C^2/(2 - C^2)$. Blue: independent halves (the maps of Figure 1). Orange: the same noise power, 40 % of it shared by both halves. A simple model of halves that were not refined apart."}}

How Celeris keeps the halves apart:

- Every particle carries its half (`half` in the poses). Refine3D, LocalRefine, CtfRefine and Polish compare each
  particle with **its own half's** map; a Reconstruct with `halves` auto keeps the split.
- A refinement that continues from another refinement starts each half from that refinement's half map. Otherwise
  both halves start from the same map low-passed to 8 Å or to the reference's resolution, whichever is coarser (a
  Refine3D from a map without poses: 30 Å, or a start set by the particle size, [[refine3d]]).
- **Filament segments** overlap their neighbours, so the split is made by filament (`jobs_sources.filament_halves`): segments
  of one filament are never in different halves.
- **Symmetry-expanded copies** of a particle are the same image, so all copies stay in that particle's half.
- **Duplicates** (overlapping picks of one particle) would put one image in both halves; the 3D jobs remove particles
  whose centres are closer than a duplicate distance before the split.
- What the halves share must carry no signal from one map into the other: the noise spectrum (one number per shell),
  the dynamic mask (made from the low-passed average), the local regularisation of the references (each half from its
  own map; only the global FSC curve is shared, [[localreg]]), density-modified references (each half modified alone).

## Masks and their correction by phase randomisation

Outside the particle the half maps hold only solvent noise, which pulls the FSC down. Multiplying both halves by a
mask that follows the particle ([[masks-sharpening]]) removes that noise, and the FSC rises legitimately. But a mask
also creates correlation of its own: both halves are multiplied by the same function, which convolves both spectra
with the same kernel, so neighbouring shells mix and the masked halves correlate where the maps themselves do not.
The tighter and sharper the mask, the larger the effect.

The correction (Chen et al. 2013, the "corrected" FSC) measures that effect directly:

1. Find the shell $k_r$ where the unmasked FSC falls below 0.8.
2. From $k_r$ on, replace the phases of both half maps with random ones, keeping the amplitudes, so the halves no
   longer agree there; apply the mask; the FSC of these maps, $\mathrm{FSC}_{rand}$, is the correlation the mask
   makes from uncorrelated data.
3. From shell $k_r + 1$ on, correct:

$$\mathrm{FSC}_{true} = \frac{\mathrm{FSC}_{masked} - \mathrm{FSC}_{rand}}{1 - \mathrm{FSC}_{rand}}$$

The random phases are those of a white-noise volume's transform, so the randomised maps stay real and keep their
power. $\mathrm{FSC}_{rand}$ is the mean of 4 draws at a fixed seed: with a single draw, the 0.143 crossing of a
beta-galactosidase map (EMPIAR-10204) moved between 2.99 and 3.08 Å with the seed. Shell $k_r$ itself keeps the masked
FSC: the mask spreads correlation into it from the intact shells below, the formula would dip there, and its FSC
(about 0.8) is far from 0.143.

**Dips that the curve leaves again.** Where the halves share signal past $k_r$ and the mask cuts into density, the
formula can still dip over several shells past $k_r$ and then climb back: the leakage of the intact shells and the
shared signal past $k_r$ add coherently in the real halves but not in the randomised ones. A phantom shows it; every
number given below for this phantom comes from `scripts/fsc_wiki_phantoms.py`. A rigid body of Gaussian atoms under a
B-factor of 60 Å² is joined by connected density to a domain low-passed to 12 Å (a flexible domain averaged out), in a
box of 256 at 1.32 Å per voxel, with independent white noise in each half map; the focus mask covers the body alone
and cuts through the connected density (the mask holds 1.9 % of the box, and 26 % of the density, low-passed to 8 Å,
lies outside it). From $k_r$ = 12 (28 Å), the corrected FSC read 0.78, 0.83, 0.86, 0.87, 0.87 and 0.89 at shells
$k_r + 1$ to $k_r + 6$ (26 to 19 Å) and 0.90 from $k_r + 7$ on, under a masked FSC of 0.99, while the FSC implied by
the masked map's correlation with the truth stayed at 0.99 over these shells. The phase-randomisation-only curve
(below) and relion_postprocess show the same dip one shell later. The dip's depth, from its lowest shell to the value
the curve recovers to, was 0.08 to 0.16 over four noise seeds. With the mask on body and domain together it was 0.01;
with noise three times stronger at the particle than in the solvent, 0.16 (0.69 at $k_r + 1$). Such a dip is not a
measurement, and the curve weights the references and the final map, where it acts as a notch filter.
Shells from $k_r + 1$ up to the first local maximum of the curve (searched while $\mathrm{FSC}_{rand} \geq 0.3$) that
lie at or above 0.143 and below that maximum are raised to it, never above the masked FSC; the same is done at the
second correction's first shells $k_l$ and $k_l + 1$ (maximum searched to $k_l + 3$), never above the first
correction's curve. The value the curve recovers to is measured one or more shells further out, where an FSC that falls
with resolution is no higher, so the raised value is a lower bound of the shells it replaces. Shells below 0.143 are
never raised, so every 0.143 crossing, and with it every reported resolution, is unchanged; a real fall at $k_r$, which
does not climb back, is left as it is. The raised shells are listed in the curve's record (`dip_filled`,
`leak_dip_filled`). On the phantom above the raised curve reads 0.90 over those six shells and 0.83 instead of 0.73
and 0.82 at $k_l$ and $k_l + 1$ (6.5 Å); the resolution stays 3.93 Å (3.84 to 3.93 Å over the four noise seeds, none
changed by the raising). On other phantoms (`scripts/fsc_dip_eval.py`: box 96,
four seeds, masks from loose to cutting density, a rigid core with a mask on the core alone) no crossing moved, and in a
tight mask the raised shells came closer to the truth (mean absolute error 0.068 to 0.032). A real gap of three shells
right past $k_r$ is hidden in the curve; its crossing was already read far past the gap before. Two refinements of
4,452 β-galactosidase particles from the same start, in the automatic mask and in a mask that cuts 20 % of the density,
gave the same resolution and the same map-model FSC against 6CVM (mean 4–3 Å 0.6561 and 0.6559, 0.6567 and 0.6566).
This raising is not applied by default (`abinitio.FILL_DIPS`; a caller asks for it with `fill=True`). In a
refinement the curve also sets the alignment band and the growth of the automatic mask, and there the raised curve
changed the run: a refinement of EMPIAR-10309 (A2A receptor–mini-Gs–Nb35, C1, 30 Å start, defaults) read
10.7 Å instead of 12.35 Å at its second iteration, grew its mask twice afterwards and ended with a lower map-model FSC
against the deposited model (0.231 against 0.267 in the 5.14–4.11 Å band; the spread over three seeds was 0.008). The
curves therefore keep the formula's dips; the paragraph above describes what the option does.

The mask's soft edge sets the depth of these dips. With the phantom's mask binarised at half height and given an
outward cosine edge of 2, 4, 8, 12 or 16 voxels (2.6 to 21 Å), the first dip was 0.13, 0.13, 0.10, 0.06 and 0.03 deep
and spanned 12, 12, 12, 6 and 5 shells, and the reported resolution was 3.93, 3.93, 3.98, 4.02 and 4.07 Å: a wider
edge lets in more solvent noise. A focus mask through density therefore keeps the curve smoother with an edge of 15 to
20 Å, at a cost of 0.1 to 0.15 Å in reported resolution on this phantom.

Figure 3 applies a deliberately tight mask (5 % of the box, with a raised-cosine edge two voxels
wide) to the half maps of Figure 1. The
unmasked FSC crosses 0.143 at 3.50 Å, the masked FSC at 2.78 Å, and the phase-randomised curve shows how much of that
the mask made by itself; the corrected FSC crosses at 2.83 Å. The gain from 3.50 to 2.83 Å is real: the mask removed
solvent noise.

{{figure fsc-mask-correction "The mask correction on the half maps of Figure 1. Left: half map 1 with the tight mask's half-height contour. Right: the unmasked FSC, the FSC of the masked halves, the masked FSC of halves whose phases were randomised from $k_r$ on, and the corrected FSC. Computed with `celeris.abinitio.corrected_masked_fsc`."}}

**Leakage of shells the halves share below 0.8.** The correction above subtracts only the correlation the mask
carries from the intact shells below $k_r$. Shells between $k_r$ and the unmasked FSC's 0.143 crossing are left
intact in the randomised maps too, so the correlation the mask spreads from them past that crossing is never
subtracted. For maps whose unmasked FSC never reaches 0.8, $k_r$ is one of the first shells and nothing of that kind
is corrected. Half maps of pure-noise particles refined from a shared 15 Å start (box 64, a mask of 3 % of the box)
reported 10.5 Å this way, with an unmasked FSC of 14.8 Å. A second correction therefore randomises from $k_l$, the
first shell where the unmasked FSC falls below 0.143, and from $k_l$ on each shell keeps the lower of the two
corrected values. As at $k_r$, the mask spreads the correlation of the intact shells into the first randomised shells
$k_l$ and $k_l + 1$, where the second curve can dip below 0.143 although the halves share signal there. A dip of one
of these shells that the next two shells leave again (both at or above 0.143) is therefore not taken; a dip further
out, or one the curve does not leave, is.

A dip spanning both shells is not taken only when the curve recovers clearly after it: the two shells that follow it
must lie above 0.143 by more than 1.6 times the spread that an FSC without common signal has in that mask and shell.
The spread is the larger of two estimates: that of the FSC of the halves' difference against their sum in the mask
(the data's own noise), and that of the FSC of two white-noise maps in the same mask, computed from the mask's own
spectrum (no random draws; it agrees with the spread of Monte-Carlo pairs to within a few per cent). The test is needed because in
masks with few independent Fourier samples per shell (a small mask at a coarse resolution), noise alone produces the
same pattern. The spread is never below that of white noise but can be above it: compared with Monte-Carlo spreads
of white-noise halves in the same masks, it is 0.94 to 1.0 times that spread at box 64 and up to 2.2 times at box 256
in the first shells, where the halves' own null reads high. The threshold of 1.6 is therefore about 1.6 standard
deviations at box 64, where it was chosen, and stricter at large boxes, where a genuine dip that it rejects is judged
by the one-shell rule.

The decision is made on the second correction's curve from 16 phase-randomisation draws instead of the usual 4. With 4
draws, the two recovery shells of a half-map pair moved by about 0.02 from one random seed to the next, which was the
whole margin, so whether the dip was left out depended on the seed. The extra draws are computed only when the curve
of the usual draws shows the two-shell pattern. If the dip passes the test, the 16-draw curve is the one reported; if
it does not, the curve of the usual draws is kept with the one-shell rule. On half maps where no dip passes, the
result is therefore identical to that of the one-shell rule.

The extra draws continue the job's own noise sequence; they are drawn once and kept, so a map whose curve shows the
pattern pays most of the cost only on its first call, although the pattern recurs on every call for that map and mask
(each refinement iteration, each mask of the FSC set, sharpening). On 16 CPU threads of a shared machine, a corrected
FSC with both corrections took about 0.55, 1.6 to 1.9 and 6.4 to 6.7 s at boxes 192, 256 and 360; a curve with the
pattern added about 1.2, 3.7 and 10 to 11 s on the first call and 0.5 to 0.65, 1.5 to 1.6 and 4.6 to 4.7 s on later
calls, so that a later call cost 1.7 to 2.2 times a call without the pattern. On an RTX 5090 at box 360 a call
without the pattern took 1.3 to 1.5 s, and one with it 6.3 s the first time (the draws are made on the CPU) and 1.48 s
after.

The threshold was chosen on synthetic half maps of box 64 that share nothing past a 15 or 12 Å low-pass, in soft
spherical masks of 0.3 to 3 % of the box (8 conditions, 2 × 100 seeds each; in one condition only 69 and 73 of the
seeds reached the second correction). The count of maps read more than one shell finer than the curve without the dip
rule was up to 15 of 100 when every two-shell dip was taken, against at most 13 for the one-shell rule; with the test
it equalled the one-shell rule's count in all 16 sets. On held-out synthetic data (other seeds; soft spheres, an
elongated ellipsoid, a mask shaped from the particle and a hard-edged sphere; 16 null conditions at boxes 64 and 96)
the counts again equalled those of the one-shell rule in every condition. Two-shell dips of these null halves
recovered to at most 0.77 (tuning) and 1.30 (held out) spreads above 0.143. On halves that share signal to Nyquist in
a mask of 0.7 % of the box (60 seeds), the one-shell rule read 46 maps as RELION's correction alone does (within one
shell), and the two-shell rule 57. On the held-out signal sets (317 maps at boxes 64 to 128), the maps read more than
one shell coarser than with RELION's correction alone fell from 24 with the one-shell rule to 7 with the two-shell
rule. The smallest recoveries of signal dips were 1.39 (tuning) and 1.56 (held out) spreads, both rejected. The
margin on both sides of the threshold is therefore narrow.

A half-map pair in a tight mask (box 192 at 2.149 Å per pixel, a mask of 2.2 % of the box), whose second curve reads
0.037, 0.139, 0.186 and 0.217 at shells $k_l$ to $k_l + 3$, read 7.80 Å without the second correction (interpolated
crossings). With the one-shell rule it read 9.65 Å on 8 of 10 random seeds that share no draws. With the two-shell
rule it read 7.93 to 8.05 Å on all 10, and on 17 of 17 seeds in all; its dips recovered by 1.71 to 2.63 spreads and
were all left out. Before the 16-draw decision, the two-shell rule read 9.65 Å on 3 of these 10 seeds. The remaining
difference of about 0.2 Å from 7.80 Å is the second correction itself at shells $k_l + 2$ onwards (0.186 and 0.217
against 0.334 and 0.322 from RELION's correction alone), not the dip. `scripts/fsc_leak_dip_eval.py` repeats the
synthetic measurements.

On half maps with signal in their own masks, the second correction left the reported resolution unchanged on 6 of 8
sets and coarsened two maps in masks of 1.1 % of the box, from 2.965 to 2.987 Å and from 2.882 to 2.902 Å. The sets
included beta-galactosidase (EMPIAR-10204) at 5,000 to 153,000 particles and T20S (EMPIAR-10025), in masks of 1.1 to
3.4 % of the box. The two-shell rule gave the same numbers as the one-shell rule on all 8.

The job parameter `fsc_leakage` records which rule a job uses: 0 none, 1 the one-shell rule, 2 the two-shell rule
above (the default). A job keeps its value when it is run again, restarted, or made again with other inputs.
Resolutions of jobs with different values can differ for that reason alone, which matters where a best round is
chosen by resolution (a Live session, a RefineChain); compare such jobs knowing their `fsc_leakage`.

**The phase-randomisation-only number.** relion_postprocess makes the first correction only. So that a map can be
compared with RELION's numbers, jobs also report the first correction alone on the same half maps and mask
(job parameter `fsc_relion`): the curve `corrected_relion` in fsc.json, drawn dotted in the FSC card as *Phase
randomisation only (Chen et al. 2013)* and hidden until chosen in the legend, and `resolution_relion_a` / `resolution_relion_interp_a`
in the summary. It is never the resolution, and the loops inside a refinement do not use it. When it reads more than
0.3 Å finer than the reported resolution, the card notes that the mask is tight.
On five half-map pairs with their masks, the phase-randomisation-only curve against relion_postprocess 5.0.1 (resolutions in Å,
shell rule / interpolated crossing; band = mean FSC from 1.3 times RELION's crossing to the crossing):

| Half maps and mask | relion_postprocess | Phase randomisation only | Reported (leakage-corrected) | Band, RELION / phase randomisation only |
|---|---|---|---|---|
| HIV-1 capsid, RELION's tutorial refinement, tutorial FSC mask (4.4 % of the box) | 3.32 / 3.30 | 3.32 / 3.28 | 3.32 / 3.31 | 0.428 / 0.431 |
| HIV-1 capsid, Celeris refinement of 8,997 particles, same mask | 3.32 / 3.30 | 3.32 / 3.30 | 3.32 / 3.31 | 0.474 / 0.471 |
| β-galactosidase (EMPIAR-10204), 4,802 particles, automatic mask (2.0 %) | 2.91 / 2.89 | 2.91 / 2.89 | 2.91 / 2.89 | 0.428 / 0.426 |
| β-galactosidase, a second refinement of the same data, automatic mask | 2.99 / 2.99 | 3.02 / 2.99 | 3.02 / 3.00 | 0.390 / 0.390 |
| EMPIAR-13735 ribosomes (tomography), the job's FSC mask (17 %) | 9.38 / 9.26 | 9.38 / 9.19 | 9.38 / 9.19 | 0.354 / 0.358 |

The shell-rule numbers agree on four pairs; on the fourth the curve lies on 0.143 at that shell. The largest
difference of a single shell, 0.12, lay just past $k_r$. The phase-randomisation-only curve randomises the phases of every
coefficient whose exact radius is $k_r$ or more, keeps the masked FSC through shell $k_r + 1$ and corrects it from
shell $k_r + 2$.
Against relion_postprocess with four random seeds on three pairs (the phantom's focus mask above, with
relion_postprocess 5.1.0; β-galactosidase in its automatic mask and in a mask cutting 20 % of the density) the largest
difference of a shell is 0.023 to 0.060, 0.014 to 0.023 and 0.015 to 0.024 (RELION uses one phase-randomisation draw,
Celeris the mean of four), and the resolution lies within the range of RELION's seeds (on the phantom 3.88 Å against
3.75 to 3.93 Å). The phase-randomisation-only curve keeps RELION's dip from $k_r + 2$ on; the reported curve corrects
from $k_r + 1$, and its dip begins one shell earlier.

**Why the reported number keeps the second correction.** The two curves were compared with the truth on phantoms
(`scripts/fsc_leakage_truth_eval.py`: box 96 at 2 Å per voxel, a particle of Gaussian blobs, 8 noise seeds per
condition, masks from a soft sphere of 19-24 % of the box to one of 1 % that cuts density). The truth is the half-map
FSC implied by the correlation of the masked average with the true map, $F = C^2 / (2 - C^2)$. Crossings in Å:

| Phantom | Mask (share of the box) | Truth | RELION's correction alone | With the second correction |
|---|---|---|---|---|
| B-factor 300 Å², smooth fall through 0.143 | loose (19 %) | 8.67 | 8.64 | 8.64 |
| | tight (3.2 %) | 7.47 | 7.59 | 7.59 |
| | cutting density (1.1 %) | 7.15 | 6.78 | 6.90 |
| hard low-pass at 7.8 Å | loose (24 %) | 7.76 | 7.73 | 7.75 |
| | tight (3.4 %) | 7.78 | 7.04 | 7.73 |
| | cutting density (0.9 %) | 7.88 | 6.61 | 7.75 |
| 15 Å low-pass under strong noise | loose (24 %) | 14.10 | 13.84 | 13.92 |
| | tight (3.4 %) | 14.38 | 11.40 | 13.85 |
| | cutting density (0.9 %) | 14.81 | 13.28 | 13.83 |

Where the signal falls smoothly, the two curves agree. Where the halves share nothing past a frequency, RELION's
correction alone reads finer than the truth in tight masks, because the mask spreads the shared shells' correlation
past the cut; the second correction removes most of it and did not subtract more than the leakage in any condition
(its mean difference from the truth over the band that sets the resolution was -0.018 to +0.15, against -0.017 to
+0.41 for RELION's correction alone). A refinement of pure noise under the dynamic mask (the test
`test_noise_with_the_dynamic_mask_reports_nothing_past_the_start_small`) read 13.93 Å with RELION's correction
alone as the headline, finer than the 14.96 Å its start allows. The reported resolution therefore keeps the second
correction; when comparing with RELION, read the phase-randomisation-only number.

**A mask too tight to correct.** In the shells just past $k_r$ a very tight mask can still correlate the randomised
halves strongly. Where $\mathrm{FSC}_{rand} \geq 0.66$, the formula divides a small difference by
$1 - \mathrm{FSC}_{rand} \leq 1/3$, and the corrected value is not a measurement: a few hundredths of disagreement
become 0.1 to 0.2 of corrected FSC, and a dip below 0.143 there would be read as a resolution of 20 Å or worse. When
the corrected curve dips below 0.143 in those shells, the mask is flagged "mask too tight for the mask correction",
and the unmasked FSC is used instead: for the reported resolution and for a refinement's alignment band, FSC weights
and Wiener weights alike (RELION's post-processing falls back to the unmasked FSC in the same situation). The masked
curve is shown beside it as secondary, with the advice to use a looser mask. The fallback is always recorded: in the
summary (`fsc_dip`, and `resolution_from` names the unmasked FSC), on the FSC card and in the methods text; outside a
job (a script, the Python API) it raises a `FscFallbackWarning`.

## The FSC set every refinement reports

Every 3D refinement writes the same five curves, all from the same two unfiltered half maps, and one secondary curve
(the last row; next section):

| Curve | Mask | What it says |
|---|---|---|
| corrected | the job's mask, phase-randomisation corrected | the resolution |
| tight | the job's mask, uncorrected | close to the corrected curve for a mask of suitable softness; clearly finer than it: the mask is too sharp |
| loose | the tight mask's half-height region grown by 19 Å, then a 15 Å cosine edge | less of the mask's own correlation |
| spherical | a soft sphere, 1 out to 1.2 times the particle radius, corrected too | independent of any shape mask |
| unmasked | none | the most pessimistic: all the solvent noise |
| regularised (secondary) | the job's mask, corrected, after each half was locally regularised | comparable with programs that report regularised half maps; not the resolution |
| mask core, mask edge shell (check) | the job's mask split into its core and the rest, corrected | the mask-edge check (next section); not the resolution |

The expected order of the 0.143 resolutions is corrected ≈ tight, then loose, spherical and unmasked coarser. A
corrected (or loose) curve that rises again well past its crossing gets a warning: something correlates the halves at
high resolution (a mask edge that cuts density, shared noise, duplicated particles). A subtomogram refinement
(TomoRefine3D) with an automatic mask measures the set in a mask made from the whole final map, saved as fsc_mask.mrc.

## The mask-edge check: core and edge shell

The phase-randomisation correction removes the correlation that a mask creates by convolving both spectra with the
same kernel. It cannot remove correlation that the two half maps really share. One source of shared correlation is the
mask itself during refinement. Each half set is aligned against its own reference, but both references are multiplied
by the same tight mask and so have the same sharp boundary. The noise in each particle image is aligned, slightly, to
the strongest features of its reference, and the mask's edge is one of them. Both half maps then carry an imprint of
the same edge: correlation at high resolution, located at the mask's surface, which the masked FSC counts as signal and
the correction leaves in place.

The check splits the job's tight mask $m$ into two parts and measures the corrected FSC in each.

- The depth $x$ of a voxel: the Euclidean distance transform of the region where $m > 0.5$, on a grid of about 2 Å
  voxels, interpolated back to the map's grid. The transform measures from the voxel's centre to the centre of the
  nearest voxel outside the region, so $x$ is about half a grid voxel (about 1 Å) larger than the distance to the
  half-height surface itself.
- The width of the mask's own soft edge, $e = 2\,\mathrm{median}(x)$ over the voxels where $0.5 < m < 0.99$ (a cosine
  edge holds those voxels evenly between $x = 0$ and $x = e$), and the core's depth $D = e + \max(8\ \mathrm{Å},\ d)$,
  with $d$ the reported resolution.
- The core $c$: a raised-cosine step in $x$ centred on $D$, 0 below $x = D - 2.5$ Å and 1 above $x = D + 2.5$ Å,
  never above the mask ($c \leq m$).
- The edge shell $s = m - c$, so that $c + s = m$ in every voxel.

Both curves are corrected by phase randomisation with the draws of the reported curve. They are never replaced by the
unmasked FSC, and they are computed without the second (leakage) correction, whose "lower of the two values" rule held
both curves at the unmasked crossing in thin masks (4 of 10 real refinements). The job warns that its resolution comes
from the mask's edge when four conditions hold together:

1. the edge shell crosses 0.143 at a resolution at least 1.25 times finer (in Å) than the core;
2. the two crossings are at least 3 Fourier shells apart;
3. over the shells between the two crossings, the edge shell's FSC exceeds the core's by at least 3 standard errors;
4. the core's crossing is also at least 1.25 times coarser than the reported resolution.

The standard error comes from the half maps themselves. Their difference $h_1 - h_2$ holds only their noise, which is
independent of their sum $h_1 + h_2$ when both carry the same noise power, and both are symmetrised as the half maps
are. The FSC of $(h_1 - h_2)\,c$ against $(h_1 + h_2)\,c$ is therefore an FSC without common signal in the same mask
and with the same symmetry: a point group or a helical screw holds each Fourier coefficient several times, and on C4
and D2 phantoms its spread is about twice that of white noise in the same mask. When the two halves carry unequal
noise power $P_1 \neq P_2$, the difference and the sum correlate, and this FSC has a mean of about
$(P_1 - P_2)/(P_1 + P_2)$ where the signal is weak; the spread is therefore taken about its own mean over $\pm 3$
shells (the sample standard deviation, divided by $1 - \bar\rho^2$ with $\bar\rho$ that mean, because a correlation
about $\rho$ spreads by $(1 - \rho^2)/\sqrt{n}$). Rescaling one half to equal noise power instead would rescale its
signal as well, which the difference would then no longer cancel. A mask correlates neighbouring shells over about
the box size divided by the mask's diameter, so part of the noise moves with that local mean; point-group and helical
operators keep $|k|$, so this coupling is the mask's alone. Pairs of white-noise maps in the same mask measure it:
the ratio of their rms about zero to their spread about the local mean (averaged over $\pm 6$ shells, at least 1)
multiplies the data's spread. On a small core in a C4 phantom the spread without it read 0.49 times the observed one
at one shell, with it 0.84 to 1.67 times. On small cores whose shells the mask couples strongly (a C4 phantom with the core at 7 % of the mask's weight) the null reads 1.3 to 2 times the observed spread, so the check loses sensitivity there; it does not give false warnings. The value is never below the white-noise rms in the same mask. The spread is divided by
$1 - f_r$ beyond the randomisation shell, where $f_r$ is the FSC of the phase-randomised maps in that mask, because the
correction $(f - f_r)/(1 - f_r)$ scales the noise in the same way. The difference between the two curves is averaged over the shells with weights inversely
proportional to the sum of the two variances, and neighbouring shells count as half an independent sample each. A
core with less than 2 % of the mask's weight, or one whose noise reaches 0.15 at the finer crossing, is reported as
"not measured" with the reason, and no warning is made; the reason also names the correction's factor $1/(1 - f_r)$
when that crossing lies just past the randomisation shell and the factor is 2 or more, first when it is the cause.
The key number's tooltip gives the band difference in standard errors (band z), noting when the white-noise floor
set the noise of most of that band.

Condition 4 keeps a focus mask whose edge crosses better-ordered density next to the region of interest from warning
when the reported resolution is the core's. The consequence is that an imprint which does not change the reported
number (a core at or near the reported resolution) is not flagged, even when the edge shell reads finer.

Calibration on simulated half maps and on the half maps and masks of finished jobs (corrected FSC 0.143, RELION's
shell rule; z is the band difference in standard errors). The reported number of a simulated pair is the corrected
FSC in the whole mask, that of a job the job's own corrected curve. The simulated pairs come from
`scripts/fsc_wiki_phantoms.py`: at box 80 a lumpy particle of Gaussian atoms 68 Å across in a soft spherical mask; the
imprint is white noise low-passed to 6 Å, the same in both halves, in a band 6 Å wide about the mask's half-height
surface; at box 360 an ordered particle 180 Å across whose layers carry B-factors of 30, 80 and 200 Å² from the
centre out, and a ring of density low-passed to 20 Å (a disordered detergent belt) around its equator.

| Data | Job, mask | Reported | Core | Edge shell | z | Warns |
|---|---|---|---|---|---|---|
| simulated, box 80 at 2 Å/px: halves share the particle to 15 Å and the imprint | soft sphere of 6 % of the box | 5.93 Å | 10.67 Å | 5.16 Å | 7.8 | yes |
| the same imprint without the particle (decoy): halves share the imprint and the particle's 20 Å low-pass at half amplitude | the same mask | 5.93 Å | 8.89 Å | 5.00 Å | 13.8 | yes |
| the particle to 15 Å, no imprint | the same mask | 14.55 Å | 14.55 Å | 14.55 Å | – | no (not measured) |
| the particle at full detail (to Nyquist, 4 Å), no imprint | the same mask | 4.00 Å | 4.00 Å | 4.00 Å | – | no |
| simulated, box 360 at 1 Å/px: the ordered particle | automatic masks (two noise seeds) | 3.64 Å | 3.46-3.50 Å | 4.80-4.87 Å | – | no |
| the same particle with the belt | a focus mask on the belt, its inner edge through the particle's outer layer | 6.32 Å | 7.50 Å | 5.63 Å | 34.9 | no (condition 4) |
| beta-galactosidase (EMPIAR-10204), box 256 and 450, three refinements | Refine3D, automatic masks | 2.90-2.99 Å | 2.72-2.82 Å | 3.09-3.16 Å | – | no |
| HCN1 (EMPIAR-10081), box 256 | Refine3D, automatic masks (two runs) | 3.74-3.78 Å | 3.62-3.66 Å | 4.16-4.32 Å | – | no |
| the same | LocalRefine, a focus mask on part of the channel (four runs) | 3.66-3.96 Å | 3.36-3.47 Å | 3.66-4.27 Å | – | no |
| beta-galactosidase, box 96 | InitialModel, D2 | 7.08 Å | 7.08 Å | 7.08 Å | – | no |
| HIV-1 capsid (RELION tomography tutorial), box 128 at bin 2 | TomoRefine3D, C6 | 5.40 Å | 5.40 Å | 5.40 Å | – | no |
| EMPIAR-10988, box 96 at 6.74 Å/px (two refinements) | TomoRefine3D | 22.31, 26.96 Å | 21.57, 107.8 Å | 29.41, 35.95 Å | – | no (not measured) |
| hand-picked tomography particles, box 32 at 13.48 Å/px (two refinements) | TomoRefine3D | 26.96, 43.14 Å | 35.95, 33.18 Å | 35.95, 35.95 Å | – | no (one not measured) |

On refinements of ordered particles the core reads finer than the edge shell: the surface of a particle is more
flexible than its interior. On coarse maps the two read alike, or the core is too small to measure against its
noise. A hollow particle (a capsid, a ring) has its core in the protein wall, because the core is cut from the mask's
half-height region. TomoClass3D runs the check per class through its class FSC files. The check takes
0.6 s at box 256 and 1.7 s at box 450 on one GPU (2 and 9 s on 16 CPU cores).

## The regularised-halves FSC

Some programs report the FSC of half maps that were filtered before the comparison; cryoSPARC's non-uniform
refinement, for example, reports the FSC of adaptively regularised half maps. Such a number is not comparable with
the FSC of raw half maps. Every refinement therefore reports one more curve, labelled *regularised halves*: the FSC
of the two half maps after each was locally regularised **from its own statistics** ([[localreg]], the regulariser of
Refine3D's `local_reg` at its defaults), in the same mask and with the same correction as the corrected curve. It is
never the resolution.

Each half's regularisation depends on that half and on one global per-shell curve, the corrected FSC of the raw
halves, which is the same for both and has no spatial content. One half's noise therefore cannot shape the other's.
For halves with independent errors and a known structure $s$, per shell

$$\mathrm{FSC}(r_1, r_2) \approx \mathrm{FSC}(r_1, s)\; \mathrm{FSC}(r_2, s)$$

and shared noise would show as an excess of the left side. On a phantom with an ordered core, a disordered belt and
noise (box 64, four noise draws) the mean excess between 8 and 2.2 Å was $-0.004$ to $0.003$ for the raw halves and
$0.000$ to $0.019$ for halves regularised alone, against $0.019$ to $0.038$ for halves regularised with gains taken from
their average. In two Refine3D runs of public data (box 256), beta-galactosidase (EMPIAR-10204) read 3.06 Å raw and
2.92 Å regularised, HCN1 (EMPIAR-10081) 3.78 Å and 3.54 Å. The calculation takes about 1.3 s at box 300 on one GPU and
works on copies of the maps; `CELERIS_REGULARISED_FSC=0` turns it off.

## Directional FSC, cFAR and SCF

One global FSC averages over all directions of Fourier space. If the particles prefer a few views, some directions are
sampled densely and others hardly at all, and the map is sharp in one direction and smeared in another. Three numbers
detect this:

- **Directional (conical) FSC** (3DFSC, Tan et al. 2017): the FSC per shell counting only the Fourier voxels within
  20° of each of 300 directions, corrected for the mask cone by cone like the global curve. From it come the
  resolution per direction; the **sphericity** of the surface at radius $1/d(u)$ (1 for an isotropic map, below about
  0.9 for a clear missing cone); and the **cFAR**, the conical FSC area ratio: per cone the area $\sum_r r^2 C_r$ from
  the origin to the shell where that cone's FSC first falls below 0.143, and the smallest area over the largest
  (below 0.5 warns of preferred orientation). A synthetic map with a 30° missing cone, resolved to 12 Å, reads a cFAR
  of 0.081. INX-6 (EMPIAR-10291, C8) reads a sphericity of 0.993, beta-galactosidase (EMPIAR-10204, D2) 0.973. The
  300 cones overlap (their axes are about 12° apart), so neighbouring cones are not independent.
- **SCF**, the sampling compensation factor (Baldwin and Lyumkis 2020), from the poses alone: each view fills the
  central plane perpendicular to it ([[projection]]). With $S(k)$ the number of planes through Fourier direction $k$,
  normalised to 1 for uniform views,

$$\mathrm{SCF} = \frac{1}{\langle S \rangle\, \langle 1/S \rangle}$$

  over the sphere: 1 for uniform sampling, towards 0 when some directions are barely sampled. Symmetry copies of every
  view count.
- The **anisotropy**, the worst cone's resolution over the best's. Above 2.5 the warning adds that the map may be
  wrong: the half maps of a wrong start agree along the directions its views constrain and not across them, so a clean
  half-set split can still report a fine global resolution. On a tilted collection (grids tilted on purpose against
  preferred views) the anisotropy cannot tell unfilled views from a wrong map; the summary then carries a note asking
  for a check against a model or a refinement from an independent start. The tilt is read from the micrographs'
  local-defocus planes ([[motionctf]]); EMPIAR-10097, collected on 40° tilted grids, reads 42°.

A cone's FSC is noisy when few independent Fourier samples fall in it, and past $k_r$ the mask correction multiplies
that noise where the cone's own $\mathrm{FSC}_{rand}$ is near 1. Celeris predicts the noise of each cone and shell,

$$\sigma = 0.75\,\frac{1 - \rho^2}{\sqrt{N f^{2/3}}}\,(1 - f_r)^{-3/2}$$

($N$ the cone's voxels in the shell, $f$ the share of the box the mask keeps, $\rho$ the global FSC, $f_r$ the cone's
randomised FSC), fitted to isotropic surrogate half maps of nine real maps. A shell whose correction multiplies the
noise at least fivefold and leaves $\sigma > 0.15$ sets no crossing; a cone whose median $\sigma$ near its crossing
exceeds 0.055 is not measured. With fewer than half of the cones measured the summary reports the directional numbers
as not measured. Half maps of a symmetric refinement are symmetrised, so their directional FSC shows the anisotropy
of the map, which symmetry may already have filled in, not that of the raw views.

## In the code

The FSC of two spectra: cross term and powers summed per shell, divided by the product of the square roots.

{{code celeris.abinitio._fsc_spectra}}

The two readings of a curve: the shell rule and the interpolated crossing.

{{code celeris.maputil.resolution_from_fsc}}

{{code celeris.maputil.fsc_crossing}}

The phase-randomisation correction, with the tight-mask check:

{{code celeris.abinitio.corrected_masked_fsc}}

The set of curves, the regularised halves, and the directional numbers:

{{code celeris.fscset.fsc_set}}

{{code celeris.fscset.regularised_halves}}

The mask-edge check: the core and the edge shell of a tight mask, the corrected FSC of several masks from one set of
randomised maps (with the null of each from the halves' difference against their sum), and that null's spread per
shell.

{{code celeris.fscset.core_shell_masks}}

{{code celeris.abinitio.corrected_masked_fscs}}

{{code celeris.fscset.null_rms}}

{{code celeris.diagnostics.directional_numbers}}

{{code celeris.diagnostics.scf}}

## Settings

The FSC has no job of its own; it is computed by every 3D job. What changes it:

| Setting | Default | What it changes |
|---|---|---|
| `mask` (Refine3D, HeteroRefine, Class3D) | auto | The solvent mask of the corrected and tight curves: a dynamic mask made from the map, a static one, none (a mask made from the final map then gives the reported resolution), or a MaskCreate job. |
| `diameter_a` | 0 (from the extraction) | The particle diameter, which sets the spherical mask. |
| `CELERIS_FSC_RULE` (environment) | relion | relion: the last shell at or above the threshold; first_below: the first shell below it, one shell finer. |
| `CELERIS_FSC_WEIGHT` (environment) | half | half: every stored coefficient of the real-to-complex transform counts once, as RELION counts it; full: each coefficient and its Friedel mate, the same for any axis order. On five real maps the 0.143 resolutions agree to 0.006 Å. |
| `CELERIS_REGULARISED_FSC` (environment) | on | 0 turns the regularised-halves curve off. |
| `CELERIS_MASK_EDGE_CHECK` (environment) | on | 0 turns the mask-edge check (core and edge-shell curves) off. |

## Reading the results

The job page's FSC card shows the set of curves with the 0.143 and 0.5 lines, and the cFAR card the directional FSC.

- A corrected curve that falls smoothly through 0.143 and stays near 0 is the normal case.
- Tight far ahead of corrected: the mask is too sharp. Make it softer ([[maskcreate]]).
- A "mask too tight for the mask correction" flag: the reported number is the unmasked FSC; use a looser mask.
- A curve that rises again past its crossing: shared noise or duplicates between the halves, or a mask edge in
  density.
- The key number *Mask core / edge* and the mask-edge warning: the corrected FSC in the mask's core and in its edge
  shell. An edge shell far finer than the core means the reported resolution rests on the mask's edge, where both half
  maps can carry the same imprint of the mask. Read the core's number, refine again with a looser mask, or refine the
  same way at sites without particles: an imprint gives such a decoy a similar resolution.
- Sphericity well below 1, a cFAR below 0.5 or an anisotropy above 2.5: preferred orientation, or a wrong map.

## Pitfalls

- **Shared particles** (duplicates from overlapping picks, a particle in both halves after two jobs were merged)
  inflate the FSC. The 3D jobs remove particles whose centres are closer than a duplicate distance, and the log says
  how many.
- **A good FSC is not a good map.** A correct, well-resolved map of a contaminant, or of the wrong hand, has the same
  FSC. Check the map itself, the directional FSC and, when one exists, the FSC against an independent model.
- **Small subsets are noisy.** The FSC of a few thousand particles moves by a shell between random splits;
  differences of about 0.05 Å near 3 Å are within that noise.
- **A tight mask during refinement.** The correction removes what the mask does to the final FSC, not what it did to
  the alignment: both half sets aligned their noise to the same masked edge. The mask-edge check measures that; a
  looser alignment mask avoids it.
- **Comparing programs.** Compare FSCs in the same mask, with the same correction, and raw against raw: the
  regularised-halves number is the like-for-like comparison for programs that report regularised half maps.

## References

{{refs rosenthal_henderson2003 henderson2012 vanheel_schatz2005 scheres_chen2012 chen2013 tan2017 baldwin_lyumkis2020}}
