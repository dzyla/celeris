# Tutorials and Learn

The tutorials take a beginner from raw data to a refined map on public data, on one of three routes: single particles
(SPA: movies to a refined, sharpened map), helical filaments (micrographs to a refined helical map) or tomography and
subtomogram averaging (STA: tilt movies to a refined subtomogram average). A tutorial downloads a data set on request, creates a new project and queues the standard jobs. A panel beside the job pages then describes, for the
page on screen, what the job does, what to inspect, what a good and a poor result look like, and one setting to try.
The rest is the ordinary dashboard: the jobs are the same jobs that **New job** creates, and you may leave the prepared
route at any point.

This page walks through the route step by step. Each step says what the job does and why, what to look at, and what
the recorded runs gave, so that you can tell whether your run behaves the same way. The wiki pages linked from each
step explain the computation; the other guides cover every setting: [single particle](guide-spa.md),
[helical filaments](guide-helical.md), [tomography and subtomogram averaging](guide-sta.md), [shared jobs and
tools](guide-shared.md). The single-particle route comes first below; the helical route follows from [Helical
filaments: tobacco mosaic virus](#helical-filaments-tobacco-mosaic-virus), and the tomography route from [Tomography
and subtomogram averaging](#tomography-and-subtomogram-averaging).

## What you need

- Celeris and its dashboard (`celeris-web`), with a supported GPU backend. Celeris supports NVIDIA CUDA, AMD ROCm
  on Linux, Intel XPU and Apple MPS. The recorded CUDA job times were 10–14 minutes for beta-galactosidase and
  6 minutes for T20S. Times depend on the GPU and storage.
- Free disk space for the download and the project's results: about 16 GB for beta-galactosidase (6.4 GB of movies
  and about 9 GB of results) and about 52 GB for T20S (43.5 GB of movies and about 8 GB of
  results). The page shows both numbers and the free space before anything is fetched.
- Time for the download: minutes for beta-galactosidase on a fast connection (58 minutes in one run, when the EMPIAR
  server sent about 1 MB/s), several hours for T20S and for the
  tomography data set (37.4 GB, fetched one file at a time from the PDBj mirror of EMPIAR).
- For the tomography route, about 70 GB of free disk (37.4 GB of tilt movies and about 30 GB of results),
  and 50 minutes of computing in the recorded CUDA run on one RTX PRO 4000 Blackwell (24 GB).

## Start a tutorial

In the dashboard, open *Project → Tutorials…*, or *Learn on a tutorial dataset…* on the start page. Choose the route
first, *Single particle (SPA)*, *Helical filaments* or *Tomography / subtomogram averaging (STA)*: the page then
shows that route's data sets. Choose a new or empty folder for the project. No data are fetched until you press the button.

From Python or the command line:

```
import celeris as cel
cel.tutorial()                                   # the datasets and their sizes
prj = cel.tutorial("betagal", "/data/learn")     # downloads, checks, queues the jobs

celeris tutorial list
celeris tutorial betagal -o /data/learn          # asks first; --data DIR keeps the files elsewhere
celeris tutorial tmv -o /data/learn-tmv          # the helical route
celeris tutorial hiv -o /data/learn-sta          # the tomography route
celeris-web --project /data/learn
```

Python and the command line download in their own process and leave the jobs queued. Open the folder in the dashboard
to run them and to choose the classes. From Python, `prj.job(5).select([1, 3, 4])` on the 2D classification job, or
`prj.job(6).select([1, 3, 4])` on the waiting **Select classes** job, completes the waiting job (class numbers from
1), and the tutorial's later jobs start.

*Stop* on the panel pauses the download and keeps the files received so far. Closing the dashboard leaves the download
running. For a terminal download, Ctrl+C interrupts it. Use *Continue* on the panel or rerun the same terminal command
to resume using the files already received. Each file is verified by its size and SHA-256 checksum. If a host cannot
be reached, the panel names it. The beta-galactosidase
movies come from the PDBj and EMBL-EBI copies of EMPIAR over HTTPS. RELION's FTP archive of the same movies, which some
institutional firewalls block, is tried only when neither copy can be reached. When no host answers, the message
names the folders the files come from: download them on another computer, put them in the data folder and run the
same command again; files found there are checked and not downloaded again. A first download that fetched nothing
from the command line or Python removes the new project folder again.

## The single-particle datasets

| | Beta-galactosidase | T20S proteasome |
|---|---|---|
| Name in Python | betagal | t20s |
| Data | RELION's tutorial movies, 24 of EMPIAR-10204 | the 20 movies of cryoSPARC's tutorial, from EMPIAR-10025 |
| Source | EMPIAR at PDBj and EMBL-EBI (HTTPS); RELION's archive at the MRC LMB (FTP) as the fallback | EMPIAR at EMBL-EBI |
| Download | 6.4 GB (the fallback archive 3.2 GB) | 43.5 GB |
| Movies | 24 TIFF, K2 counting, 49 frames of which the first 24 are used (RELION's tutorial) | 20 MRC, K2 super-resolution |
| Pixel size | 0.885 Å | 0.6575 Å, binned 2 |
| Voltage, Cs | 200 kV, 1.4 mm | 300 kV, 2.7 mm |
| Total dose | 30.6 e/Å² over the 24 frames used | 53 e/Å² |
| Symmetry | D2 | D7 |
| Deposited map for the check | EMD-7770 (other data, 1.9 Å) | EMD-6287 (this data set, 2.8 Å) |

Both data sets are public and require no login. cryoSPARC's own copy of the T20S movies requires a licence ID, so this
tutorial takes the same movies from the archive's MRC files. Start with beta-galactosidase: its download is small and
its route is the one described below.

The symmetry is a setting taken from the literature and shown on the jobs' forms. Jobs use only a symmetry the user states; **Suggest symmetry** and the helical searches only suggest one.
For your own protein, choose it in the same way.

## Find your way around

The job list on the left has List, Stages and Flow views. **End to end** (the ⋯ menu of the top bar) shows the chain from
movies to the final map: for each stage, what it kept, how long it took, its key number and its warnings. A stage that
lost all its input is highlighted. Every job page has the same parts: a head with the job's state, key numbers, the
main view, and folded Results, Log, Settings and Files panels at the bottom.

The panel on the right follows the page: open any job and the panel shows that job's lesson. Each lesson says what the
job does, what to look at on its page, what a good and a poor result look like, and, for the tomography route, the
common pitfalls, good practice and when to go back to an earlier step. For a job that the route
does not use, it shows the job's description, a guide link and a button back to the current step. The panel can be
folded or closed with its ✕. It remembers the current step per project, and *Project → Learn this app* reopens it. In
a window narrower than 900 px the panel is a sheet at the foot of the window that starts folded to a handle with the
lesson's title; a tap on the handle opens it, ▾ folds it again. The same lessons are available in other projects,
without the numbers measured on the tutorial data. In a project that is not a tutorial, the panel first asks which
route the project follows (single particles or tomography) and keeps the answer; the SPA / STA switch in its head
changes it later.

The route is: **Import movies** → **Motion correction & CTF** → **Pick particles (automatic)** → **Extract particles**
→ **2D classification** → **Select classes** (your choice) → **Ab initio 3D** → **3D refinement** → **Sharpen and local
resolution**, and then a comparison with a deposited map that you make yourself.

## Import and motion

**Import movies** lists the movies in the project; nothing is copied. Check that the number of movies is the number
the data set has (24 or 20). A smaller number means that a file was cut short or unreadable, and the job's warnings
name it.

**Motion correction & CTF** does two things to each movie. The specimen moves while it is exposed, so the frames are
aligned to each other and summed; later frames carry more radiation damage, so each frame is weighted by its dose
before the sum. Then the contrast transfer function (CTF) of the summed micrograph is fitted: the microscope's defocus
and aberrations turn the image into a filtered version of the specimen, with alternating bands of positive and negative
contrast, visible as rings (Thon rings) in the power spectrum. Every later job corrects the particles with this fit.
The microscope's values (pixel size, voltage, spherical aberration, total dose) are facts about the data, filled in
from the data set's publication. The beta-galactosidase route uses the preset **Match RELION (TIFF, flip y)**, the
T20S route **Super-resolution movies (bin 2)**.

What to look at: the plot of every micrograph on the job page, and the power spectrum with its fitted rings for a few
micrographs. A good micrograph has a CTF fit resolution of 3-5 Å, rings that line up with the fit out to that
resolution, and a defocus within the range of the session. A fit stuck at 30 Å found no rings: an empty hole, thick ice
or a failed exposure. The recorded runs: beta-galactosidase median CTF fit 3.35 Å (worst of 24: 4.9 Å), drift 12 Å,
defocus about 1.05 µm; T20S 3.55 Å, drift 12 Å, defocus about 1.7 µm. The wiki pages
[Motion correction and CTF](wiki/motionctf.md) and [the CTF](wiki/ctf.md) explain both steps.
See also [Motion correction and CTF](guide-spa.md#motion-correction-and-ctf) in the single-particle guide.

## Pick and extract

**Pick particles (automatic)** finds dark blobs of the particle's size (`diameter_a`, 150 Å in both routes) by
correlating each micrograph with a disk or ring. Every candidate keeps its score, so the threshold can be changed later
without picking again. The automatic threshold is generous on purpose: 2D classification removes junk better than a
score threshold does.

What to look at: the picks drawn on a few micrographs. Good picks sit on particles, few on carbon, ice blobs or the
edge of the hole, and the count is steady from micrograph to micrograph. Rows of picks along an edge, or empty areas
full of picks, are what 2D classification will have to remove. The recorded runs: beta-galactosidase 5,774 picks
(241 per micrograph, with the disk of 0.6 of the diameter, the blob shape its first 8 micrographs chose), T20S 10,735
(537 per micrograph).

Try it: move the score threshold on the page and press *Apply to all*. Because the route's Extract job has already used
these picks, the page asks for confirmation first. *Make a new Pick job* leaves the route's jobs unchanged; the new job
is a branch, and **End to end** shows it under its stage. See the [picking wiki page](wiki/pick.md) and
[Pick particles](guide-spa.md#pick-particles).

**Extract particles** cuts each pick out as a square box (`particle_a`, the particle's longest dimension, 180 Å in both
routes). The box is larger than the particle: the CTF spreads each point's high-resolution signal over a distance that
grows with defocus, and the box keeps it. What to look at: the average of the picks with the box drawn on it shows a
centred blob well inside the box. The recorded runs: beta-galactosidase 450 px at 0.885 Å/px (398 Å), T20S 288 px at
1.315 Å/px (379 Å). See the [extraction wiki page](wiki/extract.md).

## 2D classes and your choice

**2D classification** sorts the particles into groups of the same view and averages each group. A single particle
image is mostly noise; an average of hundreds shows the particle, so classes show what the picks contain. The route
asks for 50 classes; a set of few particles gets fewer, one class per 250 particles at most (`min_per_class`).

What good looks like: sharp classes with visible features (domains, and in the best classes secondary structure), in
several different views. Junk classes are blurred blobs or rings (empty ice, noise), bright edges or lines (carbon, the
edge of a hole), dark specks (contamination) and pairs of particles. The recorded beta-galactosidase run made 23
classes from 5,774 particles in 60 s: the 15 largest classes (228 to 445 particles each) were sharp at 8.5 to 12 Å, in
top, side and tilted views, and the 8 smallest (79 to 183 particles) were smooth blobs at 17 to 25 Å. The T20S run had 50 classes (the run was made with 50 classes; the class rule makes 42 from
10,735 particles): stacked rings seen from the side, seven-fold rings from the top, and a tail of small blurred
classes.

**Select classes** then waits for your choice, independently of other running jobs, and every later job waits for it.
Keep the classes that show the protein, including small classes of rare views: a view that is removed here is missing
from the map, which is then stretched along that direction. A few doubtful classes do less harm than a lost view. Its
page has an *Automatic* button, but the tutorial never uses it: the decision is left to you. In the recorded runs, 15 of
23 beta-galactosidase classes were kept (4,783 particles, 83 %), and 33 of 50 T20S classes (8,728 particles, 81 %;
every side and top view). The beta-galactosidase choice was made by eye from the class images: every class that shows
the particle with features inside it was kept, whatever its view; the eight left out were the smallest classes, blobs
without internal features (one of them, 183 particles at 17 Å, had the particle's outline and nothing inside it, and
its view was already present in sharper classes). See the
[2D classification wiki page](wiki/class2d.md) and
[2D classification until clean](guide-spa.md#2d-classification-until-clean).

## First map and refinement

**Ab initio 3D** computes a first map from the particles of the selected classes, from random starts and without a
reference, with the symmetry you state (D2 or D7). Each round aligns a batch of particles to the current map and
updates the map from them. The hand of the first map is arbitrary: a set of projection images is explained equally well
by a structure and by its mirror image, so the map may be mirrored. What to look at: open the map in the 3D view. A
good first map is a compact object of the expected size with the symmetry visible; a hollow or spiky shape means going
back to the classes. The recorded runs: beta-galactosidase 5.8 Å in 146 s, T20S 5.7 Å in 64 s (at a working pixel of
2.9 Å; the two runs were made on different GPUs). See the [ab initio wiki page](wiki/initialmodel.md).

**3D refinement** refines the orientation and position of every particle against the map, with the particles split
into two halves that are refined independently. The Fourier shell correlation (FSC) between the two half maps, shell by
shell in frequency, measures how far the two agree; the resolution is where the corrected, masked FSC falls to 0.143.
What to look at:

- The FSC card. Its curves fall smoothly, and the corrected curve crosses 0.143 close to the masked one. A corrected
  curve far from the masked one, or an FSC that rises again after its crossing, means that the mask, not the data,
  holds the agreement.
- The directional FSC and the angular distribution, below the FSC card. The directional FSC measures the resolution
  in cones of directions; the cFAR (conical FSC area ratio) and the sphericity summarise how much the cones differ,
  so they indicate anisotropy (a cFAR below 0.5 warns of preferred views). They are computed from the cones that
  could be measured, and when most cones reach Nyquist the card says that anisotropy is not measured at this pixel
  size: a round directional FSC then shows the pixel size, not that every direction is resolved. The angular
  distribution is a map of the viewing directions in bins of equal solid angle, coloured by the particles per bin
  relative to a uniform distribution (1 means uniform; hatched bins hold no particle), with rot across and tilt
  down. Its colour map, scale and bin size can be chosen above the map, and *Save figure for a paper* under it writes
  a PNG at up to 1200 dpi, an SVG or a PDF with the colour bar and the axis labels.
- The map in the 3D view, coloured by local resolution.

The recorded runs: beta-galactosidase 2.95 Å from 4,774 particles in 197 s (directional FSC 2.86-3.24 Å, cFAR 0.73),
T20S 3.10 Å from 8,619 particles in 67 s (2.90-3.24 Å, cFAR 0.74; Nyquist 2.63 Å). The beta-galactosidase map's
unmasked resolution, 4.02 Å, is much coarser than its masked one, because its 398 Å box is mostly solvent. See the
[FSC wiki page](wiki/fsc.md), the [refinement wiki page](wiki/refine3d.md) and
[3D refinement](guide-spa.md#3d-refinement).

To compare two jobs, shift-click them in the list and press *Compare*. See [compare jobs](guide-shared.md#compare-jobs).

## Sharpen and check

**Sharpen and local resolution** restores the high frequencies that the microscope and the alignment errors damp. It
fits the fall-off of the map's amplitudes with frequency (the Guinier plot), applies the opposite B-factor and
low-pass filters the map at its resolution. What to look at: a straight Guinier fit at high resolution and a map whose
secondary structure is clearer than before; speckled noise inside the mask means it was sharpened too far. The
recorded runs: B-factor −59 Å² (beta-galactosidase) and −83 Å² (T20S). See
[sharpening](guide-shared.md#sharpening-and-local-resolution) and the [sharpening wiki page](wiki/sharpen.md).

The half-map resolution measures the self-consistency of a map, not its correctness. Two half maps refined from the
same wrong start can agree well. The check is a comparison with an independent map of the same protein:

1. **Import a map** with `emdb_id` 7770 for beta-galactosidase or 6287 for the T20S proteasome.
2. **Map tools** with the operation *Align onto a reference*, your map as the map and the deposited one as the reference. It finds the
   rotation and shift, tries the mirrored map as well (`check_hand`, on) and reports which hand fits, with the FSC
   between the two maps. If the mirrored map fits better, make a **Map tools** job with the operation *Flip hand* on your
   map, and use that map from then on.

The FSC 0.5 between your map and the deposited one gives the resolution to which they agree. It is coarser than the
half-map resolution, because the two maps come from different particles, processing and, for beta-galactosidase,
different data.

Results of one recorded run per data set of the tutorial's chain (no CTF refinement or polishing; resolution:
corrected masked FSC 0.143):

| | Beta-galactosidase | T20S proteasome |
|---|---|---|
| Picks, then kept in classes | 5,774, then 4,783 | 10,735, then 8,728 |
| 2D classes made | 23 | 50 |
| Resolution | 2.95 Å | 3.10 Å (Nyquist 2.63 Å) |
| Against the deposited map, FSC 0.5 | 3.53 Å, EMD-7770 | 3.51 Å, EMD-6287 |
| Hand | right in this run (mirrored in an earlier one) | right |

A second beta-galactosidase run used CUDA 13.0 on one NVIDIA L40 (48 GB). Starting from the release files,
`sh install.sh --yes` took 10 minutes and `celeris doctor` took 30 s. The tutorial download took 58 minutes
(`celeris tutorial betagal -o ~/bgal_tutorial`, with the project folder after `-o`). The dashboard then ran the
chain. With 16 of the 23 classes kept
by eye, the refinement reached 2.97 Å from 4,876 particles, and the sharpening B-factor was −59 Å².

On Apple MPS, the M4 Pro run reached 3.16 Å with the same beta-galactosidase tutorial chain. See the
[Apple Silicon guide](https://github.com/dzyla/celeris/blob/main/docs/apple-silicon-guide.md).

The particles kept depend on the classes chosen by hand. The hand differs between runs by chance. The two resolutions
are not a comparison of the data sets: the T20S data are processed here at 1.315 Å/px, close to Nyquist. The longer
chains in [the measured results](https://github.com/dzyla/celeris/blob/main/docs/results.md), with CTF refinement and
polishing, reach finer maps (beta-galactosidase 2.82 Å, sharpened, from the same 24 movies; T20S 2.69 Å from 100
movies).

A map can be self-consistent and wrong. A T20S run of this chain with a 120 Å picking diameter and a closer pick
spacing reported 3.87 Å but agreed with the deposited map only to 42 Å at FSC 0.5, with its chambers in the wrong
places; the particles were probably over-picked, and many picks were duplicates. The refinement warned only about the
directional resolution; the comparison with the deposited map showed the problem. For your own data, check how many
duplicates a job removes, and compare the map with an independent reference. The single-particle guide lists
[where the default route fails](guide-spa.md#where-the-default-route-fails) on harder data sets.

## Helical filaments: tobacco mosaic virus

The helical route takes micrographs of a filament to a refined, symmetrised map. It queues ordinary jobs: **Import
movies** → **Motion correction & CTF** → **Pick particles (automatic)** with a filament width → **Extract particles**
(binned) → **2D classification** → **Select classes** (waits for you) → **Ab initio 3D** in C1 → **3D refinement** in C1
to 8 Å → **Helical symmetry** on that map (a check to read; nothing waits for it) → helical **3D refinement** →
extraction at the micrographs' pixel size → helical refinement → **CTF refinement** → helical refinement → a second CTF
refinement → helical refinement → **Sharpen and local resolution**. Every setting is described in the [helical
guide](guide-helical.md); this part explains what each step is for and what to check.

| | Tobacco mosaic virus (TMV) |
|---|---|
| Name in Python | tmv |
| Data | 75 motion-corrected, dose-weighted micrographs of EMPIAR-13339: the 75 with the most filament in a test run of the entry's first 242 |
| Source | EMPIAR at EMBL-EBI, three files at a time |
| Download | 2.5 GB: 75 single-image MRC files of 33.6 MB |
| Micrographs | Falcon 4i, 0.4568 Å per pixel, binned 2 by the route to 0.91 Å |
| Voltage, Cs | 300 kV, 2.7 mm |
| Symmetry | rise 1.40 Å, twist +22.035°, C1 about the axis (EMD-55006's deposited helical symmetry) |
| Deposited map for the check | EMD-55006 (this entry's 5,824 micrographs, 1.83 Å) |

The micrographs are already summed from their movies, so **Import movies** marks them as single images and **Motion
correction & CTF** only bins them and fits their CTF. The helical symmetry is stated, not found: the tutorial fills in
the deposited rise, twist and point group, and the helical refinements refine rise and twist from those values.

**Import movies** lists the 75 files as single images, one frame each. **Motion correction & CTF** bins each
micrograph by 2, from 0.4568 to 0.91 Å per pixel, and fits its CTF. What to look at: the plot of every micrograph and
the fit resolution in the key numbers. At this data's small defocus the Thon rings are few and wide. The recorded run:
CTF fit 4.47 Å (median; 3.60 to 5.78 Å), defocus 0.74 µm (median; 0.36 to 1.0 µm), one micrograph's fit marked as
failed, 85 s.

**Pick particles (automatic)** with `filament_width_a` 180 Å traces the filaments and places a segment every
`filament_step_a` 28.16 Å along each one (20 times the entry's nominal rise). What to look at: the traces on a few
micrographs, one per straight stretch of filament, crossings passed through, none along the hole's edge. The recorded
run: 211 filaments and 9,563 segments in 86 s.

**Extract particles** cuts the segments twice: in a 411 Å box at 1.71 Å per pixel (450 micrograph pixels
Fourier-cropped to 240) for the 2D classes, the C1 map and the first helical refinement, and later at 0.91 Å per pixel
for the high-resolution refinements. Segments keep their filament and direction, so the poses carry over. The recorded
run: 9,544 segments in each extraction (19 duplicates removed), 86 s and 60 s.

**2D classification** with the preset **Filament segments (turned one way)** classifies the segments with their
in-plane angle held near the filament's direction and writes the classes with the filament along x. What to look at:
straight, sharp tubes with regular stripes, and the *Layer lines* card, where TMV's 23 Å pitch gives lines at 23 Å and
11.5 Å. The recorded run: 30 classes in 186 s, 47 segments per filament on average.

**Select classes** waits for you. Keep the classes that show the tube with its stripes. In the recorded run 27 of the
30 classes were kept: 8,977 segments, 567 left out.

**Ab initio 3D** builds a first map in C1, and the C1 **3D refinement** aligns the segments against it to 8 Å. Both
treat the segments as ordinary particles. What to look at: a straight rod about 180 Å wide with regular grooves. The
recorded run: 5.87 Å at 2.9 Å per pixel in 66 s, then 7.76 Å at 3.8 Å per pixel in 54 s. This map shows the grooves of
the virus, not its subunits.

**Helical symmetry** on the C1 map is a check to read; nothing waits for it. The C1 map's working pixel is 3.8 Å, so
rises below 1.9 Å are not searched, and the job cannot list the stated 1.40 Å screw on this map. The recorded run (71 s)
ranked first a screw of 23.36 Å and −0.49°, the groove, and warned that it scores no better than the same rise without
twist: the map does not resolve the subunits around the axis. The symmetry used is the stated one.

The helical **3D refinement** uses the preset **Helical refinement from C1 poses** with the stated rise and twist. Its
start keeps each segment's tilt and in-plane angle from the C1 refinement but searches the angle about the axis and the
shift along it within the priors in the first two iterations, the first at 30 Å, because the C1 map fixes neither.
What to look at: the refined rise and twist in the key numbers, close to the stated ones, and a map with separate
subunits. The recorded run: rise 1.3993 Å and twist 22.036°, 3.45 Å from 8,952 segments (the Nyquist limit at 1.71 Å per pixel is 3.43 Å), 209 s. At 0.91 Å per pixel: 2.32 Å in 323 s.

**CTF refinement** fits each segment's defocus against its own half map, with the beam tilt and the magnification
(`fit_mag`). The route runs it twice, each time followed by a helical refinement: in the recorded run the median defocus change was 56 Å in the first round and 9 Å in the second, the magnification stayed within 0.05 % of 1, and the refinements after them reached 2.12 Å twice (340 s and 348 s; rise 1.3991 Å, twist 22.036°).

**Sharpen and local resolution** sharpens the last map in its helical mask: B-factor −32 Å², 2.12 Å, local resolution 2.18 Å (median), 29 s in the recorded run.

The check against the deposited map is as for the single-particle data: **Import a map** with `emdb_id` 55006, then
**Map tools** with the operation *Align onto a reference*. For a helical refinement's map the job reports the FSC
inside the map's helical mask (the cylinder times the taper along z), because the map is tapered along its axis and the
deposited map runs through the whole box: their unmasked FSC falls to 0.5 near 36 Å for a map on the right lattice and
on a wrong one alike. The recorded run: the map as it came fitted (score 0.80), with FSC 0.5 at 2.15 Å and 0.143 at 1.93 Å in the helical mask.

A helical map can be self-consistent and on the wrong lattice. Started from the C1 poses with local searches only, the
same helical refinements settle on the neighbouring lattice of the same groove, 50 subunits in three turns instead of
49 (rise 1.374 Å, twist 21.604°), inside the range in which rise and twist are refined. That run reported 2.43 Å from
its half maps, and only the comparison with the deposited map showed the error: FSC 0.5 at 27 Å in the helical mask,
against 2.15 Å for the map on the right lattice.

Results of the CUDA run on one RTX 4500 Ada (resolution from corrected masked FSC 0.143 in the helical mask):

| | Tobacco mosaic virus |
|---|---|
| Micrographs to map, job time | 40 minutes |
| Filaments, segments, then kept in classes | 211, 9,563 picked, then 8,977 |
| Helical refinement at 1.71 Å per pixel | 3.45 Å (Nyquist 3.43 Å) |
| Last helical refinement at 0.91 Å per pixel | 2.12 Å, B-factor −32 Å² |
| Refined rise and twist | 1.3991 Å, 22.036° (stated 1.40 Å, +22.035°) |
| Against EMD-55006, FSC 0.5 / 0.143 in the helical mask | 2.15 / 1.93 Å |

## Tomography and subtomogram averaging

The tomography route takes tilt movies to a refined subtomogram average. It queues the built-in workflow **Tilt series
to a refined map** as ordinary jobs: **Import tilt series** → **Tilt motion correction & CTF** → **Align tilt series**
→ **Reconstruct tomograms** → **Pick in tomograms** (spheres) → **Extract tilt stacks** (bin 6) → **Subtomogram
refinement** (a first map from the picks) → extraction and refinement at bin 2 → **Tilt CTF refinement** and **Tilt
alignment polishing** → extraction and refinement at bin 1 → a second round of tilt fits → a last refinement with
local motion. The tutorial runs the workflow's repeated last block (tilt fits, extraction, refinement with local motion)
once, as the workflow on the dashboard does by default (up to four rounds; see the tomography guide). Every setting of every step is described in the [tomography guide](guide-sta.md); this part explains
what each step is for and what to check on its page. All tomography jobs are marked *experimental* in the dashboard.

The route has no step that waits for you: sphere picks need no class selection. Look at each page as its job finishes;
when a step looks wrong, stop the later jobs (they are queued on it), correct the step and make the rest again from it
(*New job* → *Workflows* → **Picks to a refined map** continues from any pick job).

## The tomography dataset

| | HIV-1 Gag virus-like particles |
|---|---|
| Name in Python | hiv |
| Data | tilt series TS_01 and TS_03 of RELION 5's subtomogram tutorial, a subset of EMPIAR-10164 |
| Source | the PDBj mirror of EMPIAR, one file at a time |
| Download | 37.4 GB: 82 tilt movies of 456 MB and two .mdoc files |
| Tilt series | 41 tilts each, −60° to +60° in 3° steps, dose-symmetric, 3 e⁻/Å² per tilt |
| Movies | MRC, K2 super-resolution, 0.675 Å per pixel, 8 frames |
| Voltage, Cs | 300 kV, 2.7 mm |
| Symmetry | C6 (the hexagonal Gag lattice) |
| Deposited map for the check | EMD-4015 (the immature CA-SP1 lattice from the full data set, 3.9 Å) |

The files come from the PDBj mirror of EMPIAR. The tutorial fetches one file at a time and stops at the first refusal
of a host, keeping what has arrived; *Continue* resumes. EMPIAR's own advice for large downloads is Aspera or Globus:
the tutorial card (*Other ways to get the files*) gives an Aspera command for these files. Files placed in the
tutorial's data folder by any route are checked by size and SHA-256 and not downloaded again. The tutorial uses two of
the five tilt series of RELION 5's tutorial to keep the download and the run short; the [tomography
guide](guide-sta.md#results-on-the-tutorial) reports the five-series results.

The symmetry, C6, is stated from the literature (Schur et al. 2016) and filled into the refinements. It is never
detected from the data.

## Tilt series: import, motion and CTF

**Import tilt series** reads the SerialEM .mdoc files and lists every tilt with its angle, its place in the dose
order and its pre-exposure (`dose_per_tilt` 3 e⁻/Å²: these .mdoc files hold no dose). The movie pixel size (`apix`
0.675 Å) is stated, as is the defocus handedness (`hand` −1, the value for this data set). Check the key numbers: two
series with 41 tilts each and the pixel size of the movies. In the recorded run: 2 series, 82 tilts, 0.675 Å.

**Tilt motion correction & CTF** aligns the frames of each tilt movie, bins the super-resolution frames by 2 (`bin`)
to 1.35 Å per pixel, and fits each tilt's CTF on a strip along the tilt axis. It also checks the tilt axis and the
defocus hand from the defocus gradient across tilted images. What to look at: the defocus and fit resolution against
the tilt angle (finest near 0°, coarser at high tilt, defocus near the series' median), and the *hand from the CTF* in
the key numbers, which must agree with the import's. The recorded run: CTF fit 8.3 Å (median over the tilts: a tilt image holds 3 e⁻/Å²), defocus about 2.6 µm, drift 2.3 Å, hand from the CTF −1 (slope 0.92 ± 0.06), 115 s. See [Motion correction and CTF of the
tilts](guide-sta.md#motion-correction-and-ctf-of-the-tilts).

## Align and reconstruct

**Align tilt series** finds each tilt's shift, the tilt axis and the tilt angles. These series carry gold beads, which
the job finds and tracks. What to look at: the *Alignment engines* card, the residual, the landmark halves (above 6 Å
the job warns that the alignment is poorly determined) and the *Jumps* in the tilt table. Step through the aligned
tilts on the *Tilt series* view: a tilt out of line with its neighbours shows at once. On these two series the
alignment left out only the blank −60° tilt in an earlier run of the same data. In the recorded run the gold engine was chosen on both series (59 and 60 beads), the mean residual was 2.4 Å, and again only the −60° tilt of each series was left out (588 s). See [Align the tilt
series](guide-sta.md#align-the-tilt-series).

**Reconstruct tomograms** back-projects the aligned tilts into tomograms at 10 Å voxels with the preset **For looking and
picking (10 Å, deconvolved)**. The tomograms are for looking and picking; the particles are later cut from the tilt
images at full resolution. What to look at: XY slices through the middle of the ice show round virus-like particles
about 100 nm across, with the membrane and the Gag layer under it; XZ shows the ice layer and the missing wedge, the
dark wedge about z. Doubled edges in XY point to an alignment error. The recorded run: two tomograms of 300 × 518 × 500 voxels, `half_cc_20_60` 0.445, 50 s.

## Pick spheres and extract

**Pick in tomograms** with the preset **Spheres: virus-like particles** finds spherical shells with radii between
`radius_min_a` 300 and `radius_max_a` 650 Å and places a particle every 60 Å on each surface, with the surface normal
as its tilt prior. A sphere whose best radius lies at a limit of the range is dropped, so the range must bracket the
spheres. What to look at: the picks on the tomogram slices, one sphere of picks on each VLP and few on gold beads.
The recorded run: 15 spheres and 9,229 picks in 7 s.

**Extract tilt stacks** cuts each particle from every tilt image at its projected position, multiplied by its CTF at
the particle's depth and by its dose weight. The route extracts four times: **Bin 6 for a first map**, **Bin 2 for
refinement**, and twice **Bin 1 for high resolution** from the refined positions and the corrected tilt series.
The recorded run: 7,981 particles at bin 6 (1,248 were seen on too few tilts), 5,769 at bin 2, 5,540 and then 5,411 at bin 1. See [Extract tilt stacks](guide-sta.md#extract-tilt-stacks).

## A first subtomogram map

Sphere picks know the membrane normal but not the angle about it. The first **Subtomogram refinement**, preset **De novo
from picks (bin 6)**, therefore searches every angle about the normal and axis directions within 30° of it in its
first five iterations, with origins within 40 Å of the pick, and then refines locally. No reference map is needed.
What to look at: the map in the 3D view shows a lattice of six-fold rings. The recorded run: 16.54 Å (the bin-6 Nyquist limit is 16.2 Å) from 7,981 particles in 432 s; 2,212 particles converged onto the same lattice point as another and were left out of the next extraction. The route sets `duplicate_distance_a` 30 Å for this map. Without it the refinement removes particles closer than 0.15 × the diameter, 75 Å for 500 Å, about one lattice spacing: in an earlier run of the same chain that removed 5,704 of the 7,981 particles, and the bin-2 refinement stopped at 8.04 Å.

The particles are then cut at bin 2 at these poses and refined with the preset **Bin 2 from picks**, in two
independent half sets with a tilt prior of 10° about the picks' normal, duplicates closer than 30 Å removed. A bin-2
map at its Nyquist limit (5.4 Å) is the signal to go on: the remaining errors are in the tilt series. In the recorded run the bin-2 refinement reached 6.40 Å from 5,769 particles in 232 s, short of the Nyquist limit, and the job flagged its map for review: the resolution differed 3.3 times between directions (cFAR 0.05). At bin 1 the same particles read a cFAR of 0.38–0.40, and the comparison with the deposited map below is the check.

## Refinement and tilt fits

**Tilt CTF refinement** fits each tilt's defocus offset and amplitude scale from all its particles; **Tilt alignment
polishing** fits each tilt's shift (in the second round also an image warp), keeping a correction only where held-out
particles improve. The particles are cut again at bin 1 with the corrected tilt series and refined with **Bin 1 from a
bin-2 refinement**; a second round of tilt fits at a larger crop follows, and a last refinement with **Bin 1 with local
motion**. What to look at: on the tilt-fit pages the change per tilt against the tilt angle and how many tilts passed
the half-set test; on each refinement the FSC card and the map. The recorded run: the first tilt CTF refinement fitted 33 of the 82 tilts (the others carry no signal past their first CTF zero) with a median change of 76 Å; the polishing shifted 34 tilts by a median of 0.27 Å, and the half sets confirmed 8 of them while a random split of each tilt's particles confirmed 26, which the job reads as a displacement that varies over the image (the second round fits a warp). The first bin-1 refinement reached 4.55 Å from 5,441 particles in 316 s; the last one 4.58 Å from 5,411 (1,083 left out of the reconstructions) in 660 s. On these two series the last round therefore did not improve on the first bin-1 round; keep the better map.

The refinements report the corrected masked FSC at 0.143 in each job's own automatic mask. On the five tutorial series
of the [tomography guide](guide-sta.md#results-on-the-tutorial) (21,346 particles), the same chain read 5.40 Å at bin 2,
4.25 Å after the first bin-1 refinement and 3.93 Å after the last, and about 0.4 Å finer in RELION's FSC mask.

## Check against the deposited map

As for single particles, half-map resolution measures self-consistency, not correctness. Make an **Import a map** job
with `emdb_id` 4015 and a **Map tools** job with the operation *Align onto a reference* (your last refinement's map,
the deposited one as the reference, `check_hand` on), and read the FSC between them. In the recorded run the map came out with the right hand (score 0.69, mirrored 0.43) and agreed with EMD-4015 to 6.17 Å at FSC 0.5 (4.32 Å at 0.143).

Results of the recorded run of this route (two tilt series, one GPU; resolution: corrected masked FSC 0.143 in each
job's automatic mask):

| | HIV-1 Gag VLPs, TS_01 and TS_03 |
|---|---|
| Download | 37.4 GB from the PDBj mirror, one file at a time: about 3 hours, 0.2–9 MB/s |
| Tilt movies to map, job time | 50 minutes (CUDA, one RTX PRO 4000 Blackwell, 24 GB, 16 jobs run in sequence) |
| Picks, then particles at bin 6, bin 2 and bin 1 | 9,229, then 7,981, 5,769 and 5,411 |
| First map (bin 6) | 16.54 Å (Nyquist 16.2 Å) |
| Bin 2 | 6.40 Å (Nyquist 5.4 Å; flagged for anisotropic resolution) |
| Bin 1, first round / last round | 4.55 Å / 4.58 Å |
| Against EMD-4015, FSC 0.5 | 6.17 Å, the hand right |
| Project on disk | 29 GB |

The two series hold a quarter of the particles of the five-series route in the [tomography
guide](guide-sta.md#results-on-the-tutorial), so the maps are coarser; the times depend on the GPU and the disk.

## Where to go next

CTF refinement and particle polishing are the usual next steps to improve the resolution: they refine each particle's
defocus and the optics, and each particle's motion during the exposure. See
[CTF refinement and polishing](guide-spa.md#ctf-refinement-and-polishing). For a mixture of states, 3D classification
follows the refinement. To document a result, mark a job as final and open *Publication report* in the Project menu
for its flowchart, methods and settings. The tutorial project is an ordinary project and can be modified like any
other.

After the tomography route, **Subtomogram 3D classification** sorts states and junk at the refined poses, and
**Place molecules** shows the particles back in their tomograms. The [tomography guide](guide-sta.md) covers template
matching for other samples, the Live session that runs this route during collection, and every setting of the route.
