# From movies to a map

## In plain words

A cryo-EM picture of a protein is like a photograph taken in near darkness: almost all of it is grain, and the protein
is barely there. It has to be this way, because enough electrons for a clear picture would destroy the protein. The way
out is to photograph a great many copies of it. If the pictures are laid exactly on top of each other, the protein is in
the same place in each and adds up, while the grain is different in each and cancels.

That is easy to say and hard to do. Every copy lies somewhere else in the ice, is turned another way, and moved a little
while it was photographed. The steps on this page find all that out, one thing after another: where the copies are, how
each one is turned, and how the microscope changed its picture. At the end, hundreds of thousands of poor pictures become
one sharp 3D map.

{{demo averaging "Simulated images of one view of beta-galactosidase (PDB 5A1A, 2 Å per pixel), with white noise 50 times as strong as the protein (a signal-to-noise ratio of 0.02, in power). The middle picture is the average, and the curve shows how much its details resemble those of the protein. With small errors the images are misplaced by about 8° and 5 Å. The blurring by the microscope's defocus is left out; [[ctf]] shows it."}}

Three things to try:

1. **Add images, perfectly lined up.** The protein appears after ten or twenty and is clear after a few hundred. A hundred
   images make the noise ten times weaker, and it takes ten thousand to make it a hundred times weaker.
2. **Choose "Small errors".** The shape still appears, but the detail does not get sharp, even with 10,000 images. Finding
   the exact position and angle of every particle is what most of the processing is about.
3. **Choose "Not at all".** The noise fades just as fast, but what remains is a smooth disc.

## The route

A single-particle cryo-EM data set is a few thousand movies of a thin layer of ice in which copies of one molecule lie
in unknown orientations. Each copy is so faint that it can hardly be seen; the map comes from averaging tens of
thousands to millions of them, once their positions, orientations and the microscope's distortions are known. Every
job in Celeris estimates one of those unknowns from the data, or uses them to make a better average. This page walks
the route in the order the jobs usually run, says what each step estimates, and links to the page that explains it.
The concept pages ([[fourier]], [[ctf]], [[projection]], [[likelihood]], [[fsc]], [[symmetry]], [[masks-sharpening]])
hold the ideas every step shares.

## Why averaging works, and what limits it

An image $x_i$ of one particle is its projection plus noise. If $N$ images are aligned perfectly and averaged, the
signal adds coherently and the noise does not: the signal stays, the noise's standard deviation falls as
$1/\sqrt{N}$, and the signal-to-noise ratio (the ratio of the signal's power to the noise's) of the average grows as

$$\mathrm{SNR}_N = N\, \mathrm{SNR}_1$$

Figure 1 shows it for a projection of a small protein: invisible in one image at an SNR of 0.05, recognisable in the
average of 100, and close to the noise-free projection in the average of 1,000.

{{figure averaging "Averages of 1, 10, 100 and 1,000 copies of one projection (adenylate kinase, the Cα atoms of PDB 1AKE as a density map, 1 Å per pixel), each copy with independent white noise at a signal-to-noise ratio of 0.05, and the noise-free projection."}}

At low resolution $\mathrm{SNR}_1$ is a few percent; at 3 Å it is far below one in a thousand, because the high
frequencies are damped by everything that blurs the images: beam-induced motion, radiation damage, the detector,
errors in the orientations, flexibility. Rosenthal and Henderson (2003) wrote this damping as one overall B-factor
($\exp(-B s^2 / 4)$ on the amplitudes, $s$ = spatial frequency) and found that the resolution $d$ reached with $N$
particles then follows

$$\ln N = \frac{B}{2 d^2} + c$$

So halving $d^2$ multiplies the number of particles needed by $e^{B/(2d^2)}$, with $d$ the starting (coarser)
resolution, and the B-factor decides how fast that cost explodes (Figure 2): from 3.5 Å to 2.5 Å it is a factor of 4.8 at
$B$ = 40 Å² and of 530 at $B$ = 160 Å². Most of the route below is about making $B$ smaller (better motion
correction, better CTF and pose estimates, cleaner particle sets), not about collecting more particles.
[[particlecurve]] measures the line for your own refinement: random subsets reconstructed at their fixed poses,
$1/d^2$ against $\ln N$, slope $2/B$; [[bestmicrographs]] measures it micrograph by micrograph.

{{figure rosenthal-henderson "Left: the Rosenthal-Henderson line $1/d^2 = (2/B) \ln N + c$ for B-factors of 40, 80 and 160 Å², through 3.5 Å at 20,000 particles. Right: the same lines as the number of particles needed for each resolution."}}

## 1. Movies to micrographs

The detector records each exposure as a movie of dozens of frames. The sample moves under the beam (fastest in the
first frames) and is damaged by it (the high frequencies first).

- [[motionctf]] aligns the frames (one shift per frame, then a smooth local model on patches, as in MotionCor2, Zheng
  et al. 2017), sums them with **dose
  weighting** (each frame's frequencies weighted by how much of their signal the dose so far has left, Grant and
  Grigorieff 2015), and fits each micrograph's CTF: defocus, astigmatism and how far the Thon rings reach
  ([[ctf]]; the search follows CTFFIND4, Rohou and Grigorieff 2015). It also reads the ice: the 3.7 Å water ring and the relative thickness from the exposure.
- [[curate]] and [[bestmicrographs]] keep the micrographs worth using: limits on CTF fit resolution, defocus, drift,
  ice; a micrograph with a bad fit poisons every particle cut from it.

## 2. Finding particles

- [[pick]]: a blob picker (the micrographs choose among disks and rings of the particle's size, and each
  micrograph's threshold comes from a copy of it with random phases) or a template picker (2D class averages or map
  projections at many in-plane angles) on a binned, phase-flipped micrograph; candidates keep their scores, so
  thresholds change without picking again. Hand picking (ManualPick) is on the same page.
- [[deeppick]]: a network, either the general model that ships with Celeris or one trained on the particles of good
  2D classes (positive-unlabelled learning, as in Topaz, Bepler et al. 2019).
- [[templatematch]]: high-resolution 2D template matching with projections of a known map (Rickgauer et al. 2017;
  as implemented in cisTEM, Lucas et al. 2021), which also gives every pick an orientation and a depth in the ice.
- [[filaments]]: filaments traced as polylines and cut into overlapping segments (helical data).
- [[extract]] cuts each pick out in a box large enough for the particle and its CTF-spread signal, normalises it on
  the background and Fourier-crops it to the pixel size you choose ([[fourier]]).

## 3. 2D: sorting particles by what they look like

- [[class2d]] is maximum-likelihood 2D classification (Scheres et al. 2005; RELION, Scheres 2012): every particle compared with every class at every in-plane
  angle and shift, classes rebuilt as CTF-corrected weighted averages, repeated ([[likelihood]]). Good classes show
  secondary structure; junk (ice, carbon edges, aggregates, empty boxes) falls into its own classes.
- Select keeps the particles of the classes you choose; its automatic mode proposes the classes that stand out by
  resolution and contrast, a choice to check, not to trust blindly. [[classaverages]] makes averages of any
  grouping, [[mapscore]] scores particles against a map with phase-randomised controls, [[sieve]] ranks them by their
  high-frequency agreement with a map.

## 4. 3D: from views to a map

- [[initialmodel]] builds a first map without any reference: the 2D class averages are placed on the sphere of
  orientations, then particles refine it by stochastic projection matching (after cryoSPARC's ab initio, Punjani et
  al. 2017); several models at once separate different structures.
- [[refine3d]] refines every particle's orientation and shift against projections of the map ([[projection]]), with
  the two half sets kept apart (the gold standard, Scheres and Chen 2012; [[fsc]]) and a solvent mask made from the map every iteration
  ([[masks-sharpening]]). The symmetry is yours to choose ([[symmetry]]).
- [[class3d]] (3D classification and heterogeneous refinement) splits particles among several maps.
- [[reconstruct]] makes the map of any particles at known poses, without searching; [[rebalanceviews]] deals with
  preferred orientation.

## 5. Particle corrections

Once a map is good, the particles can be corrected against it, and a new refinement then goes further.

- [[ctfrefine]]: per-particle defocus, and global optics (beam tilt, higher-order aberrations, anisotropic
  magnification).
- [[polish]]: per-particle motion through the frames and per-frame weights, from the movies.

A usual high-resolution loop is Refine3D, CtfRefine, Polish, Refine3D, and again while the resolution improves.
[[attributegains]] measures afterwards which of these steps improved the map, each at fixed poses with its noise.

## 6. Parts of the particle, and motion

- [[localrefine]] refines a masked region about a pivot point; [[subtract]] removes the rest of the particle from the
  images; [[symexpand]] makes one copy of every particle per symmetry operator, for asymmetric features.
- [[multibody]] refines rigid bodies; [[modes3d]], [[manifold3d]] and [[modelmorph]] describe continuous motion.

## 7. Maps and models

- [[maskcreate]] makes solvent masks by hand; [[sharpen]] fits the B-factor and sharpens ([[masks-sharpening]]);
  [[densitymodify]] improves a map from what protein density looks like, cross-validated between the halves.
- [[volumetools]] resamples, flips the hand, aligns and combines maps; [[helicalsearch]] finds a helical symmetry.
- [[fitmodel]] places an atomic model in the map, [[refinemodel]] refines it, [[modelvalidate]] scores the pair
  (map-model FSC, Q-scores, geometry), [[modelmap]] makes a map from a model.

## Tomography

For cells and other crowded samples, a tilt series replaces the movie: [[tomo-preprocess]] (motion and CTF per
tilt), [[tomoalign]] (the tilt geometry), [[tomoreconstruct]] (the tomogram), [[tomopick]], [[tomoextract]]
(subtomograms as stacks of 2D tilt images), [[tomorefine]] and [[tomoctfrefine]] (subtomogram averaging and per-tilt
corrections). The same concepts apply: each tilt image is a projection with its own CTF and dose.

## Judging a result

Three numbers recur on every page, and each has a trap:

- **Resolution** is the corrected masked FSC at 0.143 between half maps that never saw each other ([[fsc]]). A mask
  that is too tight, or half sets that share particles, make it optimistic. The directional FSC says whether it holds
  in every direction.
- **The B-factor** says how steeply the map's amplitudes fall; sharpening undoes it ([[masks-sharpening]]). Too much
  sharpening shows noise as detail.
- **The map against a model** (map-model FSC, Q-scores) is the independent check when a model exists; the half-map FSC
  can improve without the map getting better (e.g. after density-modified references).

## References

{{refs rosenthal_henderson2003 zheng2017 grant_grigorieff2015 rohou_grigorieff2015 bepler2019 rickgauer2017 lucas2021 scheres2005 scheres2012a punjani2017 scheres_chen2012}}
