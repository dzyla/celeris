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
The concept pages ([[fourier]], [[ctf]], [[phase-contrast]], [[projection]], [[likelihood]], [[fsc]], [[symmetry]],
[[masks-sharpening]], [[localreg]], [[map-to-model]]) hold the ideas every step shares; [[symmetry-relaxation]]
compares the ways of handling a particle that is only nearly symmetric. For processing while the microscope is still
collecting, [[live]] runs the first steps of this route on each movie as it arrives.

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
  ([[ctf]]; the search follows CTFFIND4, Rohou and Grigorieff 2015), with the phase shift of a phase plate where the
  movies were recorded with one ([[phase-contrast]]). It also reads the ice: the 3.7 Å water ring and the relative
  thickness from the exposure.
- [[curate]] and [[bestmicrographs]] keep the micrographs worth using: limits on CTF fit resolution, defocus, drift,
  ice; a micrograph with a bad fit poisons every particle cut from it.
- [[denoise]] trains a small network on the data set itself and writes denoised micrographs (or tomograms) for the
  eye and for segmentation. Pickers can search the denoised images, but particles are always cut from the raw
  micrographs.

## 2. Finding particles

- [[pick]]: a blob picker (the micrographs choose among disks and rings of the particle's size, and each
  micrograph's threshold comes from a copy of it with random phases) or a template picker (2D class averages or map
  projections at many in-plane angles) on a binned, phase-flipped micrograph; candidates keep their scores, so
  thresholds change without picking again. A small network, the junk network, marks ice crystals, contamination,
  aggregates, hole edges and carbon film, and picks that lie on them are left out. Hand picking (ManualPick) is on the same page.
- [[deeppick]]: a network, either the general model that ships with Celeris or one trained on the particles of good
  2D classes (positive-unlabelled learning, as in Topaz, Bepler et al. 2019).
- [[templatematch]]: high-resolution 2D template matching with projections of a known map (Rickgauer et al. 2017;
  as implemented in cisTEM, Lucas et al. 2021), which also gives every pick an orientation and a depth in the ice.
- [[filaments]]: filaments traced as polylines and cut into overlapping segments (helical data).
- [[importpicks]] reads particle coordinates written by another program and places them on this project's
  micrographs.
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

- [[initialmodel]] builds a first map without any reference. By default it grows the map from random blobs by
  stochastic projection matching on small random batches of particles (Punjani et al. 2017); it can also first fit a
  map to the 2D class averages and let the particles correct it. Several models at once separate different
  structures, and the map's hand is arbitrary.
- [[refine3d]] refines every particle's orientation and shift against projections of the map ([[projection]]), with
  the two half sets kept apart (the gold standard, Scheres and Chen 2012; [[fsc]]) and a solvent mask made from the
  map every iteration ([[masks-sharpening]]); the references can be regularised region by region ([[localreg]]).
  The symmetry is yours to choose ([[symmetry]]); [[symmetryhint]] ranks the point groups a C1 map supports, as a
  suggestion only.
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
  images; [[symexpand]] makes one copy of every particle per symmetry operator, for asymmetric features;
  [[subparticles]] cuts each symmetry copy of a part out of the images as a particle of its own (localized
  reconstruction). [[symmetry-relaxation]] says which of these to use for a nearly symmetric particle.
- [[multibody]] refines rigid bodies. [[modes3d]] finds the main modes of variation at fixed poses, from the
  covariance of the density estimated from the second moments of the images; [[statepathway]] reads the particles'
  coordinates along those modes as populations of states, and [[modelmorph]] refines an atomic model into each frame
  of a motion.

## 7. Maps and models

- [[maskcreate]] makes solvent and focus masks with your choices; [[sharpen]] fits the B-factor, sharpens and
  measures the local resolution ([[masks-sharpening]]); [[densitymodify]] improves each half map on its own from what
  protein density looks like, and measures the gain against the other, untouched half.
- [[volumetools]] resamples, flips the hand, aligns, filters, symmetrises and combines maps; [[projections]] computes
  2D projections of a map (templates for picking, views to compare with class averages); [[simulateparticles]] makes
  a particle set with known poses from a map, to check a job against the answer.
- Models: [[structor]] builds an atomic model from the map ([[map-to-model]] explains how), [[modelfromsequence]]
  places the trustworthy parts of a predicted model in the map, [[fitmodel]] places an atomic model in the map,
  [[refinemodel]] refines it, [[modelvalidate]] scores the pair (map-model FSC, Q-scores, geometry), and
  [[modelmap]] makes a map from a model.
- What the model says: [[interfaces]] measures the contacts between its chains, [[ligandreport]] weighs the evidence
  in both half maps for each bound ligand, and [[unexplained]] finds density that no atom of the model explains.

## Filaments

A helical refinement imposes the filament's helical symmetry (rise, twist and point group about the axis), which must
be known before it starts. Helical work is experimental in Celeris.

- [[helicalsymmetry]] proposes candidate symmetries from three kinds of evidence, each described on its own page: the
  layer lines of the segments' power spectra ([[helicalindex]]), the phases of the 2D class averages
  ([[helicalscan]]), and a map refined without symmetry ([[helicalsearch]]). The user chooses one candidate, and the
  job then gives it to the helical refinement.
- [[amyloidinitialmodel]] makes the first map of an amyloid filament from its 2D classes, where neither ab initio nor
  a search in a map works.

## Tomography

For cells and other crowded samples, a tilt series replaces the movie. The same concepts apply: each tilt image is a
projection with its own CTF and dose.

- [[tomo-preprocess]] (motion and CTF per tilt), [[tomoalign]] (the tilt geometry), [[tomoreconstruct]] (the
  tomogram); [[denoise]] and [[tomodewedge]] make tomograms easier to look at, pick in and segment (the missing wedge
  filled by a network trained on the data: a learned guess, not a measurement).
- Finding particles: [[tomopick]] (template matching with the missing wedge and the CTF, and other modes),
  [[tomohandpick]] (particles placed on spheres, membranes and filaments marked by hand), [[membranesegment]]
  (membranes as surfaces); [[tomoimportdynamo]] and [[tomoexportdynamo]] exchange particle tables with Dynamo.
- Averaging on tilt stacks: [[tomoextract]] cuts each particle as a stack of 2D tilt images; [[tomorefine]]
  reconstructs and refines them, [[tomoctfrefine]] corrects each tilt's defocus and alignment from the particles
  seen in it, and [[tomoclass3d]] sorts the particles into classes at fixed poses.
- Averaging on 3D cubes: [[tomocropsubvolumes]] cuts subtomograms with their missing wedges, and [[subtomorefine]]
  aligns and averages them, comparing only what was measured.
- [[placemolecules]] puts the averaged maps back at their poses in the tomograms, and checks that the poses fit the
  data better than random ones.

## Judging a result

Three numbers recur on every page, and each has a trap:

- **Resolution** is the corrected masked FSC at 0.143 between half maps that never saw each other ([[fsc]]). A mask
  that is too tight, or half sets that share particles, make it optimistic. The directional FSC says whether it holds
  in every direction.
- **The B-factor** says how steeply the map's amplitudes fall; sharpening undoes it ([[masks-sharpening]]). Too much
  sharpening shows noise as detail.
- **The map against a model** (map-model FSC, Q-scores) is the independent check when a model exists; the half-map FSC
  can improve without the map getting better (e.g. after density-modified references).

## How jobs connect

Each job takes the results of earlier jobs as its inputs: particles, poses, a map, a mask, micrographs, picks. An
input of particles takes any job that holds particle images or poses: an extraction, a selection, a refinement, a 3D
classification or one of its classes. A job that works on the poses as well takes them from the job chosen; a job that
needs only the images, such as an ab initio map, reads the particles and leaves the poses aside.

The [job connection page](/docs/job-connections) shows every input of every job type against every kind of job, as
the dashboard's input chooser lists them and as a new job is made from them. Its matrix has one row per input and one
column per producing job; each cell is one of:

- **accepted**: the chooser lists the job and the new job reads what was chosen;
- **accepted once a setting is given**: the connection holds when the user also gives a value the job cannot take
  from its input (a coordinates file to import, a particle diameter, a reference map);
- **refused with a reason**: the job is left out on purpose, and the refusal says why and what to choose instead
  (template-matching picks have no particle images: extract them first);
- **refused, intended**: the job holds what the input reads, but the input needs more than that (two independent half
  maps, the half maps made from the same particles, the 2D class averages of filament segments), and the page gives
  the reason;
- **refused, open question**: the job holds what the input reads and the refusal may be a gap; the page says what a
  connection would need;
- **not applicable**: the job holds nothing the input reads.

Its flow graph draws the accepted connections, those waiting for a setting included, between job types, from movies on the left to maps and models on the
right; a click on a job type shows its inputs and the jobs that take it.

## References

{{refs rosenthal_henderson2003 zheng2017 grant_grigorieff2015 rohou_grigorieff2015 bepler2019 rickgauer2017 lucas2021 scheres2005 scheres2012a punjani2017 scheres_chen2012}}
