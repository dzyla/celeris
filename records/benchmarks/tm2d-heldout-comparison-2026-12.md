# 2D template matching on held-out images: the cascade against exhaustive searches and Leopard-EM

Status: protocol, written and committed before any timed run and before any search of these images. Results are
added below the protocol in later commits; the protocol section is not edited after this commit except to append
deviations at its end. This copy holds the protocol and deviations 1-10; no results are recorded in it yet. The protocol was
registered on branch `records/tm2d-heldout` at commit a7c4fceb1; this copy is that branch's file at 5320aa68b with
private paths and calendar dates removed.

Question: on images that played no part in developing TemplateMatch, how does the Celeris cascade (mode fast, the
default) compare with exhaustive searches - Celeris's own exhaustive mode, Leopard-EM and, if it can be run, cisTEM's
match_template - in recall, precision, agreement, false picks on noise and time per image on one GPU model?

## Protocol (fixed before running)

### Development data, and why these sets are held out

TemplateMatch was developed and tuned on EMPIAR-11544 (yeast lamellae; steps and thresholds tuned on three images),
EMPIAR-10204 (beta-galactosidase), and evaluated on EMPIAR-10644 / 10646 (beta-galactosidase), EMPIAR-10252 (protein
kinase A) and, for picker labels only, on the entries of the picking panel (records/benchmarks/tm2d-audit.md,
tm2d-vs-classical.md, tm2d-small-protein.md, tm2d-spa-showcase.md). None of the three entries below appears anywhere in the
repository at the protocol's commit (checked by a search of every file for the entry numbers), and no TemplateMatch
setting or code is changed for this comparison. A problem found in TemplateMatch during the runs is recorded as a
failure of the frozen version, not fixed and rerun.

### Data sets (chosen before any search; each with a public template not derived from its images)

- **L, lamellae (another organism and another laboratory's sample than the development lamellae)**: EMPIAR-11063
  (Elferich et al. 2022, eLife 11:e80980, DeCo-LACE): FIB-milled lamellae of mouse neutrophil-like (ER-HoxB8) cells,
  aligned micrographs at 1.5 A/px (about 3,280 x 3,290 px, a circular illuminated area with a mask per image), 300 kV.
  Template: the authors' deposited template `6swa_simulate_bfsca1_5.mrc` (cisTEM simulation of PDB 6SWA, mouse 60S
  subunit without Ebp1; atomic B-factors x 1.5), made from a model of brain-tissue ribosomes, not from these images.
  Truth: the deposited 2DTM results of the same images (per-pixel scaled MIP, "SNR"): local maxima >= 7.75 (the
  authors' detection threshold, one expected false positive per image) separated by at least 0.4 x the template's
  diameter (Celeris's peak spacing, `min_dist_frac`), the template's diameter being the one TemplateMatch measures.
  The authors' search: 1.5 deg out of plane / 1.0 deg in plane, 11 defocus planes 200 A apart, at 1.5 A/px - finer
  than the arms' common search below.
- **C, whole cells (thin cells, no milling)**: EMPIAR-10727 (Lucas et al. 2021, eLife 10:e68946): Mycoplasma
  pneumoniae cells on grids, 220 exposure-weighted images, 4,032 x 2,864 px at 1.5 A/px, 300 kV. Template: PDB 7OOD
  (M. pneumoniae 50S subunit, from cryo-electron tomography of chloramphenicol-treated cells: other images) as a
  Celeris ModelMap (`resolution_a` 3.0, `apix` 1.0, C1). Truth: the deposited 50S detections of the authors' cisTEM
  2DTM (M. pneumoniae template, threshold for one false positive per image): 5,080 particles in the images with more
  than nine detections and at least one above SNR 9 (the authors' selection for reconstruction; only those images are
  used, so the truth is complete for each image used). The deposit gives particle images, angles and defocus but no
  coordinates: each particle's position is recovered by locating its deposited 256 x 256 px image in its micrograph
  (normalised cross-correlation; a particle is located when the peak is >= 0.99 and the second-best position
  < 0.5). An image with any particle not located is not used.
- **S, single particles**: EMPIAR-10421 (human apoferritin light chain, 24-mer, O; Falcon IV, aligned dose-weighted
  micrographs 4,096 x 4,096 px at 0.816 A/px, 300 kV). Template: PDB 2FFX (human L-ferritin, X-ray, 1.9 A),
  biological assembly 1 (24-mer), centred and with its four-fold axes on x, y, z (the O frame of both Celeris and
  Leopard-EM; checked by the correlation of the template map with its O-symmetrised copy, >= 0.99), as a ModelMap
  (`resolution_a` 3.0, `apix` 1.0, O). Truth: the deposited final refined particles of the same micrographs
  (`BIU_HuApo_Final.star`, centre = rlnCoordinate - rlnOrigin). These were curated by the authors, so precision
  against them is a lower bound (a real particle they discarded counts as a false pick).

### Image selection (by rules on the deposits, before any search)

Random draws use numpy `default_rng(20261208)` on the sorted candidate list of each set.

- L: the aligned micrographs (`*_0.mrc`) of the eight lamellae, in a random order per lamella; per lamella the first
  image for which a 2,048 x 2,048 px square (1.5 A/px, 3,072 A) centred on the mask's centroid lies inside the mask
  (mask >= 0.5, the mask's bytes read as unsigned) and whose truth has >= 15 detections inside the evaluation area
  (below); lamellae in name order, one image per lamella, up to N_L images. The square is cut from the micrograph
  and every arm searches that crop.
- C: the images present in the deposited star, in random order; per image, the 2,048 x 2,048 px window (on a 64 px
  grid, ties to the smallest y, then x) holding the most truth particles in its evaluation area; used if >= 10; up to
  N_C images.
- S: the micrographs present in the deposited star, in random order, whole micrographs, up to N_S images.

An image whose CTF fit (below) is marked failed by Celeris (`ctf_failed`) is replaced by the next in its order before
any search is run.

### Images given to every arm

- One MRC per image (the crop for L and C, the deposited micrograph for S) and its phase-randomised copy (Fourier
  amplitudes kept, phases replaced by those of white noise, seed = 1000 x set index + image index).
- CTF: one Celeris CTF fit per real image (ImportMicrographs `ctf` fit, defaults: band 30-4.2 A), written once to a
  RELION micrographs_ctf.star and given to every arm and to the phase-randomised copy (ImportMicrographs `ctf` relion;
  Leopard-EM and cisTEM: defocus U / V / angle). Optics 300 kV, Cs 2.7 mm, amplitude contrast 0.1 (Leopard-EM and
  cisTEM: the same), CTF B-factor 0.
- Grid: TemplateMatch Fourier-crops each micrograph to its working pixel (res_a / 2 = 1.75 A); Leopard-EM and cisTEM
  get that same cropped micrograph (`scripts/tm2d_showcase.py leopard-prep`, exactly as tm2d.whiten crops) and the
  TemplateMatch job's prepared template (`template.mrc`: masked, low-passed to 3.5 A, on the 1.75 A grid), as in the
  earlier two-micrograph comparison (records/benchmarks/tm2d-spa-showcase.md).
- Search for every arm: 2.5 deg out of plane, 1.5 deg in plane, over the template's asymmetric unit (L, C: C1; S: O),
  13 defocus planes from -1200 to +1200 A in 200 A steps about the CTF fit, whitening on, no band-pass.

### Arms

- **A1 Celeris cascade**: TemplateMatch at Celeris origin/main c354d7f178dfa116ed2d290d1662157192f721f3, defaults
  (mode fast, res_a 3.5 A, threshold for one expected false positive per image, sieve_energy 0.98), `template_file` and
  `sym` as above. Every selected image and every phase-randomised copy.
- **A2 Celeris exhaustive**: the same with `mode` exhaustive.
- **A3 Leopard-EM 1.3.1**: installed from its public repository (github.com/Lucaslab-Berkeley/Leopard-EM, tag v1.3.1,
  commit 06ab57d8; the latest release on the protocol's date) into its own Python environment; `match_template` with
  its documented example configuration except the values above (angular steps and defocus planes are its documented
  defaults; whitening on, band-pass off, fast FFT padding on, one GPU, num_cpus 1); orientation batch size = the
  fastest of 8 / 20 / 32 / 64 in a probe at 5 deg steps on the first phase-randomised image of each set (throughput
  only).
- **A4 cisTEM match_template**: the GPU build of the Grigorieff laboratory's cisTEM binary release
  `cisTEM_EMBL_260831` ("for single-particle processing and 2D template matching") if it contains a GPU
  match_template that runs on the cluster's nodes; same inputs. If it cannot be run within a working day of
  installation effort, A4 is not run and this is stated.

Differences between arms that remain: each program's own orientation grid over the same steps and asymmetric unit
(counts recorded), its own whitening and normalisation, its own z statistic (Celeris: per-pixel mean / sd over the
trials, the cascade's final score sampled from 40,000 random orientations; Leopard-EM and cisTEM: the scaled MIP),
and the image area each correlates (Leopard-EM only where the whole template fits; hence the common evaluation area).

### Detections and metrics

- One threshold per image for every arm: t = sqrt(2) erfcinv(2 / (P x T)), P = pixels of the 1.75 A image, T = Celeris's
  trials (orientations x 13 planes) - Celeris's automatic threshold, one expected false positive per image. The
  programs' own thresholds are reported beside it.
- Leopard-EM / cisTEM detections: local maxima of their scaled MIP >= t, separated by >= 0.4 x the template diameter
  (Celeris's spacing), positions converted to the image centre convention (Leopard-EM's valid-correlation offset of
  half a template box). Celeris: the job's picks >= t.
- Evaluation area: farther than half the template box (A) from every edge of the searched image; picks and truth
  outside are left out of every count.
- Matching: maximum one-to-one matching within 20 A (least total distance among maximal matchings;
  `scripts/tm2d_exhfull.py match_opt`).
- Per arm and image: truth count, picks, recall (matched truth / truth), precision (matched picks / picks), z of
  missed truth; detections in common between each pair of arms (matched within 20 A) and the share of each arm's
  picks found by the others; picks >= t on the phase-randomised copy (false positives); wall time.
- Secondary reference: the exhaustive consensus = detections of A2 and A3 matched to each other; recall of A1 against
  it.
- Time per image on one GPU model, RTX 4500 Ada Generation (24 GB; three nodes of the cluster, one LSF queue,
  exclusive-process mode, one GPU per LSF job): search time per image as each program reports it, and the process's
  wall time divided by its images (start-up, template preparation and writing included). Node load is recorded at
  the start and end of each job; other users' CPU jobs may share a node.
- Pooled numbers per set are sums over images (recall = all matched truth / all truth); per-image values are listed.

### Budget and order

Budget: 400 RTX 4500 Ada GPU hours, at most 4 GPUs at a time, within 5 calendar days; planned shares L 150, C 150,
S 40, A4 60 GPU hours. Estimate before the pilot: about 4 h per lamella or cell crop for each exhaustive arm (20.6 M
trials on ~3.1 Mpx; Celeris exhaustive measured 1,250 trials/s on 4.4 Mpx on this GPU model), about 10 min per S
micrograph (O: 0.86 M trials) - about 200 GPU hours in all, about 2.5 days on 4 GPUs.

Order (a budget cut removes the last items):
1. Preparation: downloads, crops, phase-randomised copies, CTF fits, templates, the truth files; CPU and one GPU for
   the CTF fits and ModelMaps.
2. A1 on every selected image and every phase-randomised copy (minutes in all).
3. Pilot: A2 and A3 on the first phase-randomised copy of each set; their times t2, t3 fix the image counts:
   N_set = min(N_max, floor((B_set - 2 (t2 + t3)) / (t2 + t3))), N_max L 8, C 8, S 16; at least 3 per set if the
   whole budget allows, otherwise as many as fit, stated.
4. A2 and A3 on the selected real images, sets interleaved, in selection order; then on the second phase-randomised
   copy of each set.
5. A4 on the first two real images and the first phase-randomised copy of each set, as its budget allows.

A program crash on an image is recorded as a failure of that arm on that image (one rerun only for an infrastructure
fault: node failure, another process on the GPU, file-system error). Pooled metrics are given on the images where all
compared arms finished, and the failures are listed.

### Software, scripts, records

Celeris c354d7f178dfa116ed2d290d1662157192f721f3 (package unchanged on this record's branch; the branch adds
`scripts/tm2d_heldout.py` and this record), one Python environment on the cluster (PyTorch and CUDA versions
recorded with the results). Results: this file and records/data/tm2d-heldout-comparison-2026-12.json.

### Deviations (appended while running; none changes a TemplateMatch setting)

1. Downloads: a micrograph of S arrived cut short without an error (1.9 of 67 MB). Every download is now checked against
   its Content-Length and, for MRC files, against the size its header gives, and fetched again; the selection was
   rerun from the start (same draws, same images).
2. L truth: the deposited scaled MIPs carry no pixel size (0 in the header); the micrograph's (1.5 A/px, same grid)
   is used for the 0.4 x diameter spacing and the positions.
3. L selection: the first run looked at no more than 60 images per lamella, against the rule above ("the first image
   for which ..."); lamella FFF_Lamella1 (466 images) gave none within 60. The selection was rerun without the cap
   before any L image was searched.
4. Leopard-EM batch-size probe: 5 deg steps for S, 10 deg for the C1 sets (L, C; a C1 probe at 5 deg takes ~8 x as
   long). Batch 64 ran out of the GPU's 24 GB on both probed sets; the fastest of 8 / 20 / 32 was 32 for both
   (S: 127 / 77 / 75 s; C: 126 / 126 / 121 s).
5. Leopard-EM on the cluster: Leopard-EM searches in a child process per GPU; the first harness timed the search with
   `torch.cuda.synchronize()` in the parent process, which holds the GPU in the queue's exclusive-process mode, and
   the child failed ("CUDA-capable device(s) is/are busy or unavailable"; one such run hung until killed). The
   harness no longer touches CUDA in the parent; the runs were repeated (infrastructure fault of the harness, not of
   Leopard-EM).
6. A4: the archive `cisTEM_EMBL_260831.tar.gz` is 11.5 GB; its first 4.6 GB held only course data
   (`part07-2d-template-matching/`: movies, templates, projects). The laboratory's build
   `cisTEM-2.0.0-alpha-183-e549844-20231205` ("for single-particle processing and 2D template matching"; 1.8 GB,
   `cisTEM/bin/match_template_gpu`) is used instead: scripted answers (the same 1.75 A image, template, CTF, 2.5 / 1.5
   deg, defocus range 1200 A in 200 A steps, pixel-size search off, padding 1, mask radius 0, symmetry O / C1, GPU
   yes, 4 threads), high-resolution limit 3.5 A.
7. C truth centres: the located particle boxes are centred on the authors' template (not deposited; the deposit has
   the particle stack and star only), whose centre is not 7OOD's. After the cascade's C run, its picks lay 27-50 A
   from the nearest truth position (10th-90th percentile, 263 truth positions; median 42 A; 11 within 20 A, 240
   within 73 A), with no common offset (per-image median offsets -15 to +11 A): a fixed 3D displacement of about 50 A
   between the two templates' centres, projected at each particle's orientation. C is therefore scored against its
   truth within 0.25 x the template diameter (72.7 A) and, as fixed above, within 20 A (reported beside it). Both
   radii apply to every arm alike; detections in common between arms and the exhaustive consensus stay at 20 A (all
   arms use the same template). L (the authors' own template) and S (centre = the O symmetry centre in both) are not
   affected.
8. L template geometry (`template W L`) was written after the selection (the selection computes the same diameter
   352.4 A and box 420 A itself).
9. Budget cut (decided before any exhaustive or Leopard-EM result on a real image of L or C was seen; on S, A2 had finished 4 real images and A3 2, neither evaluated): 20 GPU hours and
   about 6 hours of wall time instead of 400 GPU hours and 5 days. Images: the first ones of each set's seeded order
   (no new choice) - S 4 micrographs (S00-S03), C and L the first crop each (C00, L00; 2 per set did not
   fit 20 GPU hours at the pilot's 2.5-2.9 h per crop and arm), and the first phase-randomised copy of each set
   (S00_null, C00_null, L00_null) for every arm. The cascade (A1) ran on every selected image and null copy anyway
   (minutes); its numbers are reported on the subset and, separately, on all images. Jobs outside the subset were
   stopped; finished runs are kept. For a while five of the protocol's GPUs ran at once (a cisTEM job started when a
   job it waited for was stopped).
10. A4 cisTEM: `match_template_gpu` (2.0.0-alpha-183) ended with a segmentation fault at the start of the search on
    every S image with 4 threads ("Your device id 0 is not set to Default compute mode": the queue's
    exclusive-process GPUs), after reading the inputs and listing 370 x 241 orientations (89,170; x 13 planes).
