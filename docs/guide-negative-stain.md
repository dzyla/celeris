# Negative stain: a step-by-step guide

Negative-stain data are processed with the same jobs as cryo-EM data ([the single-particle guide](guide-spa.md)),
with a few settings changed. This page lists the differences, how Celeris handles stain data, and what it does not
support. The usual aims are 2D classes for assessing a sample and a low-resolution 3D map (20–30 Å).

In negative stain the sample is embedded in a heavy-metal salt (often uranyl acetate) that dries around the particles.
The image shows the stain, not the protein: the particles are bright holes in a dark layer, the contrast is high, and
the detail stops at the grain of the stain, about 15-20 Å. The stain also flattens particles and makes them lie on
the support in a few preferred orientations. The [CTF wiki page](/docs/wiki/ctf) explains the contrast transfer
function that the steps below fit or leave out.

## What is different with stain

The table summarises the differences from cryo-EM (CTF: contrast transfer function).

| | cryo-EM | negative stain | in Celeris |
| --- | --- | --- | --- |
| contrast | protein dark | protein bright (stain dark) | Pick `dark` off; Extract takes the Pick job's contrast; 2D and 3D check it |
| input | movies | often single images (.mrc), or a few frames | Import accepts single-image micrographs; Motion correction then only applies the gain |
| CTF | fitted, corrected | weak Thon rings, often only the first zeros | `ctf`: fit and correct, phase flip only, or none |
| pixel size | ~0.5–1.3 Å | 1.5–4 Å | large pixels are supported; 2D works at Nyquist |
| voltage | 300 kV | often 120 or 200 kV | set *Voltage* (`kv`) in Motion correction |
| result | high-resolution 3D | 2D classes, a ~20–30 Å map | no polishing or CTF refinement at this resolution |

## Mark the data as stain

The **Negative stain** switch (`stain`) of Motion correction marks every downstream job as stain. These jobs then
start from stain defaults. The form fills them in and marks them, with a note above the settings. The Python API and
the MCP server apply them to every setting not given explicitly.

| job | stain default | why |
| --- | --- | --- |
| Pick particles, Learned picking, Pick by hand, filament pickers, template matching | *Particles darker than background* off (`dark`) | the protein is white |
| Pick particles (automatic) | the plain disk (`blob_shape` disk), no region filter (`region_filter` off), templates not filtered by the CTF (`template_ctf` off), no noise floors (`noise_floor` 0, `min_score` 0) | the automatic blob shapes, the region map, the CTF filter of templates and the floors were measured on cryo-EM data only; a stain micrograph's CTF fit is often unreliable, and a wrong fit puts the templates' CTF zeros at the wrong frequencies |
| Learned picking | a new network (`start` scratch), no region filter | the general model has seen cryo-EM micrographs only |
| Curate micrographs | no CTF-fit limit (`max_ctf_fit_a` 0), failed fits kept (`drop_failed_ctf` off) | few Thon rings: the 10 Å default rejects many stain micrographs (on NF155, EMPIAR-11400, the fits lie at 9-11 Å) |
| Motion correction's micrograph panel, and Extract particles through it (`micrograph_limits` panel) | no CTF-fit limit | the same |
| Extract particles | no junk columns (`junk_mask` off) | the region map was trained on cryo-EM micrographs only |
| Select classes | a Select in automatic mode waits for your choice | the automatic choice does not work on stain (below) |
| 3D refinement | no contrast scale per particle (`particle_scale` off) | measured on cryo-EM data only; the stain maps below were made without it |

In addition, on stain data:

- A Select job in automatic mode waits for your choice instead, and the Live session's Select stage creates, for
  each 2D round, a Select job that waits for your choice; ab initio waits for it. The automatic rules judge classes by
  their resolution and contrast, and on stain the junk resolves as well as the particle: on NF155 the classes of
  stain specks reach 17–21 Å and the particle classes 20–25 Å, so a resolution rule keeps the wrong classes, and the
  default 10 Å limit keeps none.
- A Pick job with the region filter (`region_filter`) on issues a warning, because that filter was trained on cryo-EM
  data only.

A Motion correction job that is not marked as stain but whose data resemble stain (single images or a few frames,
pixels of 1.8 Å or larger, CTF fits no better than 8 Å) reports this in its warnings.

## Steps

### Import and motion correction

See the [Motion correction and CTF wiki page](/docs/wiki/motionctf) for the computation.

1. **Import movies**: a folder of micrographs (.mrc, .tif). Single images are recognised, and the page reports
   *1 frame per file (micrographs)*.
2. **Motion correction & CTF**, preset **Negative stain (single images or few frames)**. The preset marks the job as
   stain (`stain`), uses whole-frame alignment only (`patches` 0) and phase flipping only (`ctf` flip). It asks for:
   - the pixel size (`apix`);
   - the voltage (`kv`). Set it for 120 or 200 kV microscopes, because the default is 300 kV.

   A single image receives gain and defect correction only, without dose weighting, so leave the total dose
   (`dose_total`) empty. Several frames are aligned and dose-weighted as a movie and require the total dose.
3. **CTF correction** (`ctf`):
   - *Fit and correct* (fit): as for cryo-EM. The CTF is fitted, and every particle job corrects for it, including
     the amplitudes.
   - *Phase flip only* (flip): the CTF is fitted, but particle jobs use only its sign. This is the usual choice for
     stain, because the fit is reliable up to the first zeros (NF155 below: median fit resolution 10 Å) but the
     amplitudes are not.
   - *None* (none): no CTF is fitted, and every particle job uses the images as they are (CTF = 1). Picking does not
     phase-flip, the Extract box is 1.5 × the particle diameter (no CTF delocalisation), Curate has no CTF values to
     judge, exports carry no CTF columns, and CTF refinement refuses the particles. Use it for stain data without
     usable Thon rings.

   The fit band (`ctf_res_lo_a`, `ctf_res_hi_a`: 30–4.2 Å) and the defocus search range (`defocus_min_a`,
   `defocus_max_a`: 0.1–5 µm) are settings in the CTF section. At pixel sizes coarser than 2.1 Å the band ends at
   Nyquist. Without visible rings the fit resolution reads 30 Å. Set the amplitude contrast (`amp_contrast`) if you use
   a stain-specific value. The default of 0.1 is intended for cryo samples.
4. On the job page, check the power spectra and the CTF fit. With `ctf` none the page shows the plain power spectrum.

### Curate (optional)

**Curate micrographs** starts without a CTF-fit limit on stain data. The preset **Negative stain (no CTF-fit limit)**
does the same and also opens the review, in which you go through the micrographs. The maximum defocus limit
remains; a defocus under 3,000 Å and an astigmatism over 2,000 Å are flagged, not limited. Without a CTF-fit limit no
fit is flagged.
With `ctf` none, no CTF value rejects a micrograph.

### Pick

In **Pick particles (automatic)** ([wiki](/docs/wiki/pick)), *Particles darker than background* is off on stain data;
the preset **Negative stain** sets the same, with the other stain defaults of the table above. Set the particle diameter, or measure it on a micrograph, and check the picks on a few
micrographs. The automatic threshold is permissive. On NF155 it kept 59 % of the candidates, about 1,200 per 2048²
micrograph, most of them stain texture. 2D classification removes these; raise the threshold on the page to keep fewer.
The region filter is off on stain (`region_filter`), because its network was trained on cryo-EM data only. For the
same reason, Learned picking trains a new network (`start`) instead of using its general model.

### Extract

**Extract particles**, preset **64 px for 2D cleanup**: a saved box of 64 px, Fourier-cropped from
the automatic raw box. *Particles darker than background* (`dark`) defaults to *As the Pick job*, so white particles
remain white. Change it only to override the Pick job. At large pixel sizes the raw box may already be 64 px, in which
case it is not binned.

Extract takes the micrographs inside the limits of the Motion correction page's micrograph panel (`micrograph_limits`
panel). On stain data the panel starts without a CTF-fit limit, as Curate does; the maximum defocus limit remains,
and a defocus under 3,000 Å and an astigmatism over 2,000 Å are flagged, not limited. A defocus that a CTF fit judged untrusted set to 0 (the micrograph
is not phase-flipped), and every CTF value with `ctf` none, count as not measured and leave no micrograph out.

### 2D classification

**2D classification** with the defaults (K 50), or K 100 for an overview of the sample.

- *Invert contrast* (`invert`) defaults to *Auto*: a stack extracted in the project is used as written (Extract stores
  the protein white, inverting dark particles as it cuts them out), and nothing is guessed. Particles imported from
  outside a project are judged from their unaligned average. *Yes* inverts a stack extracted with the wrong `dark`
  setting, and later 3D jobs on the same stack follow it; *No* uses the stack as stored.
- *Fit each particle's contrast* (`particle_scale`) fits a contrast factor per particle for every class and angle,
  since the stain thickness varies between particles. It is off by default in 2D classification.

Then choose the classes in the gallery with **Select classes** (*Wait for me*). The automatic Select (mode auto) is
not used on stain data, for the reason given above.

### 3D

- **Ab initio 3D** from the Select job ([wiki](/docs/wiki/initialmodel)). Stain flattens particles and favours a few
  views, so interpret the first map with care: compare its projections with the 2D classes.
- **3D refinement** from the ab initio job. It starts at the resolution of the ab initio map (`res_start_a` 0). The
  automatic solvent mask and local regularisation act only below 15 Å; above that, the particle sphere is the mask.
  The 3D jobs take the contrast from the 2D classification of the same particles, or determine it from the data as 2D
  classification does. A wrong Extract `dark` setting therefore does not produce a map with dark protein. The log
  reports the decision.
- **Sharpen and local resolution**: the B-factor is fitted from 10 Å (`fit_from_a`), so a 20 Å map is only low-pass
  filtered. Set `b_factor` explicitly to sharpen it.
- CTF refinement, particle polishing and density modification are intended for high resolution. Particle polishing
  refuses single-frame micrographs and gave no map-model FSC gain on cryo-EM maps of 6.8 - 8.9 Å
  (records/benchmarks/polish-coarse-maps.md). CTF refinement refuses particles without a CTF.

## A worked example: NF155 (EMPIAR-11400)

[EMPIAR-11400](https://www.ebi.ac.uk/empiar/EMPIAR-11400/) contains the NF155 extracellular domain in uranyl acetate:
95 single 2048² images at 3.31 Å/px, 120 kV, 1.5 µm nominal defocus. The published map, EMD-16540, is at 19 Å (Fourier shell correlation, FSC, 0.143)
from 20,528 particles. The 93 complete micrographs were processed through the dashboard queue in three chains that
differ only in `ctf`:

1. **Import movies** (93 single images) → **Motion correction & CTF**, preset **Negative stain (single images or few
   frames)** with `apix` 3.31 and `kv` 120: 25 s for 93 micrographs; median CTF fit resolution 10 Å, defocus 0.8 µm.
2. **Pick particles (automatic)**, `diameter_a` 150 (dark off by the stain default): 113,490 picks, or 1,218 per
   micrograph, because the automatic threshold keeps most of the stain texture.
3. **Extract particles**, preset **64 px for 2D cleanup**, `particle_a` 280: 128 px raw box, saved at
   6.62 Å/px. The particles remained white (contrast taken from the Pick job).
4. **2D classification**, K 50 (90 s): the contrast check found the protein white. About half of the classes show the
   S-shaped molecule; the others are stain specks (bright dots) and texture.
5. **Select classes** by hand (the automatic Select waited, as it does on stain), then **Ab initio 3D** and **3D
   refinement** (2 min each; the refinement took the contrast from the 2D classification).

| `ctf` | S-shaped classes | particles kept | Refine3D (corrected / unmasked) | FSC 0.5 / 0.143 vs EMD-16540 (masked) |
| --- | --- | --- | --- | --- |
| flip | 21 of 50 | 43,992 | 18.4 / 22.3 Å | 35.5 / 23.6 Å |
| none | 21 of 50 | 43,055 | 18.4 / 22.3 Å | 41.4 / 27.6 Å |
| fit | 16 of 50 (blurred) | 37,106 | 24.9 / 23.5 Å | 55.2 / 38.2 Å |

(Refine3D: the corrected masked FSC 0.143 and the unmasked FSC 0.143. With `ctf` fit the corrected value is coarser
than the unmasked one, which is unusual, since a solvent mask normally raises the FSC; together with the blurred
classes it marks this map as the poorest of the three.)

Phase flipping is the stain default, because correcting the amplitudes from a fit reliable only to ~10 Å blurred the
classes and the map. All three maps show the published S shape, flattened as is typical for stain. Because one view
dominates, the maps show streaks along the viewing direction. The half-map resolution (18.4 Å) is a self-consistency
value: the best map agrees with the deposited map only to 35.5 Å at FSC 0.5 (23.6 Å at 0.143), so it is not
comparable with the 19 Å of EMD-16540.

## Particles from elsewhere

**Import particles** also accepts a plain particle stack (.mrcs), and a .star or .cs file without CTF values. Such
particles are imported without a CTF (`ctf` auto). Each stack file then stands in for a micrograph, and particles cannot
be re-centred on micrographs. The preset **Negative-stain stack (no CTF)** also marks the import as stain. Give the
pixel size (`apix`) if the file header has none. A stack with an odd box is refused (3D reconstructions need an even
box); crop or pad it to an even box first.

## When it goes wrong

| symptom | fix |
| --- | --- |
| no picks, or picks between particles | Pick `dark` off (preset Negative stain); automatic when the micrographs are marked as stain |
| 3D map with dark protein | the particles were extracted inverted and no 2D classification ran on them: run 2D classification first, or extract again with `dark` *As the Pick job* |
| Curate rejects all micrographs | mark the micrographs as stain (or use the preset Negative stain (no CTF-fit limit), or `max_ctf_fit_a` 0) |
| Live session keeps no 2D classes | mark the micrographs as stain; each round's Select then waits for your choice |
| classes look flattened, or views are preferred | expected for stain; several models in Ab initio may separate views from conformations |
| CTF fit at 30 Å on every micrograph | no usable rings: `ctf` none, or narrow the fit band (`ctf_res_hi_a` 12–15 Å) |

## Limitations for negative stain

- The CTF fit has no model of a carbon background.
- **High-resolution template matching** assumes a CTF. With `ctf` none it matches at defocus 0.
- cryoSPARC export of particles without a CTF writes defocus 0. RELION export omits the CTF columns.
- The automatic class selection has no stain-specific version. Guidance for stain at large pixel sizes is based on the
  single data set above.

## Python

```python
mc = prj.motion_ctf(movies=mv, preset="Negative stain (single images or few frames)", apix=3.31, kv=120)
pk = prj.pick(micrographs=mc, diameter_a=150)               # dark off: a stain default
ex = prj.extract(picks=pk, preset="64 px for 2D cleanup", particle_a=280)
c2 = prj.class2d(particles=ex, n_classes=50)
```
