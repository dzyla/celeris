# 2D template matching on single-particle data: published comparisons and Leopard-EM on one GPU

> Voltage note: EMPIAR-10252 was recorded at 200 kV (EMDB EMD-0409, Talos Arctica). The PKA searches of this record used 300 kV for the CTF of the fit and of the templates, so their PKA numbers are superseded; a study at 200 kV is kept with the project's internal records (its deviation D4).

Status: Part 3 done; PKA pilots done (no detection at the standard threshold). The full beta-gal and PKA chains are
queued on the RTX PRO 6000: for at least four hours that GPU stayed reserved in the Celeris ledger for another job's
Refine3D asking for all four GPUs at once, so nothing of Part 1 / 2 has run yet. Numbers are filled in
only from finished jobs.

## Protocol (written before running)

Rules: Celeris defaults throughout; every non-default value is named here. No setting was tuned on these data sets.
Records: records/data/tm2d-spa-showcase-2026-11-17.json (scripts/tm2d_showcase.py `record`, paths through
scripts/public_record). Case IDs: bgal_petg = EMPIAR-10644, bgal_ribose = EMPIAR-10646, pka = EMPIAR-10252 (public
entries; named because the comparison is with their published processing).

Hardware: workstation W1, one RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB), held through the Celeris GPU
ledger for every Celeris job and for every Leopard-EM run (scripts: a ledger hold around the Leopard-EM process).
Other users' CPU jobs ran at the same time (load average 60-100 on 32 threads); GPU 1 had no other process during the
timed runs (nvidia-smi before / after each Leopard-EM run recorded).

Software: Celeris commit 5918496d (PyTorch 2.11.0+cu128, Python 3.12). Leopard-EM 1.3.1 (PyPI; git tag v1.3.1,
commit 06ab57d8) in its own environment (Python 3.12, PyTorch 2.11.0+cu128), torch-fourier-slice 0.6.0, ttsim3d 0.4.2.

Data (downloaded on W1 from EMPIAR, EBI and the PDBj mirror; sizes checked against the EBI listing; TIFF / bzip2 /
gzip streams decoded in full, which checks their CRCs):
- EMPIAR-10644 (beta-gal + PETG; Saur et al. 2020): 562 Falcon III counting movies, 75 fractions, 4096 x 4096, 0.68
  A/px, 300 kV, 65.53 e/A^2 (EMDB EMD-10574), gain-corrected by EPU (int16 TIFF). Deposited: EMD-10574 (2.2 A,
  49,895 particles, RELION 3.04, D2), PDB 6TTE.
- EMPIAR-10646 (beta-gal + L-ribose): 517 movies, same camera, 66.83 e/A^2. Deposited: EMD-10564 (2.3 A, 40,086
  particles), PDB 6TSK.
- EMPIAR-10252 (PKA catalytic subunit + ATP / Mn / IP20; Herzik et al. 2019): K2 movies, 44 frames, 3838 x 3710 at
  0.5585 A (super-resolution sampling; 69 e/A^2). The pixel was checked on two movies: read as 0.5585 A and binned 2x
  the CTF fit gives defocus 9,192 A (Zhang et al. 2025: mean 9,900 A) and fits to 3.98 A; read as 1.117 A it gives
  36,309 A (4x) and 9.5 A. Untilted sessions only (as the 2025 paper's main map). Deposited: EMD-0409 (EMDB: 6.0 A by
  author; the 2025 paper quotes ~4.3 A gold-standard from 74,413 particles).

Templates (no ligand in any template):
- beta-gal: each set's deposited model with every non-polymer atom removed (PETG or L-ribose, Mg2+, waters): 6TTE
  for 10644, 6TSK for 10646; ModelMap (5-Gaussian scattering, each atom's B), `resolution_a` 3.0, `apix` 1.0 (choice:
  ModelMap's default 8 A is for references; TemplateMatch low-passes to its own 3.5 A), D2 (the deposited symmetry).
- PKA: PDB 1ATP chains E + I less ATP, both Mn2+, waters and residues E 222-227, as Zhang et al. 2025 did (40.7 kDa
  with hydrogens; heavy atoms here 38.0 kDa); same ModelMap settings, C1.

## Part 3: Celeris TemplateMatch vs Leopard-EM on the same GPU

Setup (bench project, case bgal_petg): the first two movies of EMPIAR-10644 in the entry's listing order (not chosen
by content), MotionCtf with defaults (apix 0.68, dose 65.53): defocus 7,355 / 10,016 A, CTF fit 2.3 / 2.7 A. Template:
ModelMap of 6TTE without PETG / Mg / waters (3.0 A, 1.0 A/px), the map TemplateMatch prepared from it (solvent mask,
low-pass 3.5 A, box 128 at 1.7495 A/px: the job's template.mrc) is Leopard-EM's template too. Both programs searched
the same micrograph grid: each micrograph Fourier-cropped to 1592 x 1592 at 1.7495 A/px (exactly as tm2d.whiten crops
it; Leopard-EM read the cropped file, Celeris crops it itself), 3.5 A (Nyquist of that grid; Leopard-EM band-pass off),
2.5 deg out of plane / 1.5 deg in plane over the D2 asymmetric unit, 13 defocus planes -1200..+1200 A step 200, the
micrograph's CTF fit (Leopard-EM: Q0 0.1 as Celeris, CTF B 0, whitening on). Orientations: Celeris 395,760, Leopard-EM
405,600 (its own D2 grid; 2.5 % more). Leopard-EM batch size: the fastest of 8 / 20 / 32 / 64 / 128 in a probe at 5 deg
steps (throughput 2,951 / 3,270 / 3,293 / 3,296 / 3,105 cross-correlations / s): 64. Threshold for both: Celeris's
per-micrograph z 7.384 (1 expected false positive; Leopard-EM's own rule gives 7.365 for its pixels x trials).
Leopard-EM detections: its z-map (scaled MIP) at that threshold with its own peak rule (10 px exclusion disc); Celeris's
spacing (0.4 x 204 A) gave the same set. Match: one-to-one within 20 A.

| | Celeris fast (default) | Celeris exhaustive | Leopard-EM 1.3.1 (exhaustive) |
|---|---|---|---|
| search time, micrograph 1 / 2 | 8.5 s / 0.9 s (the first includes the job's one-time setup) | 506 s per micrograph (both) | 1,265 s / 1,432 s |
| job wall time, both micrographs | 34.5 s (process start, template, both searches) | 1,024 s | 2,699 s (two runs) |
| trials | 5,144,880 per micrograph (sampled: cascade) | 5,144,880 | 5,272,800 |
| detections >= 7.384 (all / inside Leopard-EM's search area) | 124 + 117 (106 + 92 inside) | 128 + 122 (108 + 96) | 106 + 95 |
| recall of Leopard-EM's detections | 198 / 201 = 0.985 | 200 / 201 = 0.995 | - |
| missed Leopard-EM detections (their z) | 7.41, 7.53, 7.85 | 7.41 | - |
| z vs Leopard-EM on matched pairs: r; median (5-95 %) difference | 0.91 / 0.93; +0.05 / -0.05 (-0.87..+0.87) | 0.91 / 0.94; +0.01 / -0.03 (-0.89..+0.88) | - |

- Inside the area Leopard-EM searches, every Celeris fast pick is a Leopard-EM detection (no extra pick). The 18 + 25
  Celeris picks outside it lie within half a template box (112 A) of the micrograph edge: Leopard-EM correlates only
  where the whole template fits in the image (its z-map is 1465 x 1465 for the 1592 x 1592 image).
- Celeris fast vs its own exhaustive search on these micrographs: 241 of 250 (0.964) exhaustive picks found, no fast
  pick outside the exhaustive set; the 9 missed have z 7.40-8.25.
- Speed on one RTX PRO 6000 Blackwell Max-Q, same search: Celeris exhaustive 2.7x faster than Leopard-EM per micrograph
  (506 vs 1,349 s mean); Celeris fast ~290x per micrograph against the two-micrograph job's mean (4.67 s; 78x against
  the job's wall time including start-up), ~1,500x against its second micrograph (0.9 s), which is the per-micrograph
  rate of a long job (the full 562-micrograph job's mean is given in Part 2).
- Leopard-EM at its paper's setting (the micrograph's own pixel, 0.68 A, 4096 x 4096; the template Fourier-padded to
  box 330 at 0.679 A; 5 deg probe, 402,480 cross-correlations): 1,223 cross-correlations / s at batch 20 (batch 64:
  out of memory on 96 GB), close to the paper's 1,394.7 / s for a 4096 x 4096 image (512 px template) on the same GPU
  model: this installation performs as published. The full D2 search of this micrograph at 0.68 A would take ~72 min
  (5.27 M / 1,223 / s, extrapolated, not run); searching the 3.5 A-cropped grid instead is what makes Leopard-EM's 21-24
  min above.
- Leopard-EM's CUDA streams (computational_config num_cpus): 2 and 4 streams were slower than 1 (2,216 and 2,685 vs
  3,296 / s in the 5 deg probe at batch 64); 1 was used.

## Part 1 / 2: beta-gal pair

(pending)

## Part 1 / 2: PKA

Published (Zhang, Grant & Grigorieff 2025, bioRxiv 10.1101/2025.09.11.675606): 2,314 untilted images searched with
cisTEM at 1.117 A/px to Nyquist (2.23 A), 2.5 / 1.5 deg, no defocus search; template 1ATP less ATP / Mn / E 222-227
(cisTEM simulation, B 30); 17,274 particles extracted at a three-quadrant p-value threshold of 8.0 (their new detection
metric), then SNR > 6, ice 100-800 A, CTF score 0.05-0.2: 7,353 particles; cisTEM reconstruct3d "2.6 A", stated by the
authors not to be a gold-standard FSC; ATP Q-score 0.605 (RELION maps, sharpened); no compute times. Original
processing (Herzik et al. 2019): 74,413 particles, ~4.3 A gold-standard per the 2025 paper (EMDB EMD-0409 lists 6.0 A).

Gain: the deposited normalisation images were not applied. Celeris's fixed-pattern check on 20 movies of session
18feb27c: without a gain the movies read "corrected" (fixed pattern 0.72 %); with the deposited gain (flip y, found
automatically) the gain carries a pattern of its own (2.4 %) that matches the movies' only 0.54; CTF fit median 4.30
(no gain) vs 4.38 A. Each untilted session is processed as its own Import / MotionCtf / TemplateMatch chain in one
project (TemplateMatch takes one micrograph job); the particles are joined for reconstruction.

Pilot searches (before the full run; not tuning - no setting carried over unless stated):
- Defaults (3.5 A, template ModelMap 3.0 A), 20 micrographs: 0 picks >= 7.49 (30 candidates, highest z 6.66); 3.87 s per
  micrograph (data file, pka_pilots.tm_default_20).
- The paper's resolution (res_a 2.234 = Nyquist at 1.117 A/px, template ModelMap 2.0 A at 0.8 A/px), fast: 0 picks on
  the same 20 micrographs (threshold 7.61).
- Exhaustive at 2.234 A, one micrograph (1919 x 1855 px at 1.117 A, 20.6 M trials, 6,926 s at 2,975 trials / s): 0
  picks >= 7.61; the highest z 7.55, 7.34, 7.22, 7.21 - the noise maximum expected for that many trials (~7.6). The
  second micrograph was stopped. So at the standard threshold (one expected false positive per micrograph) PKA is
  not detected on these micrographs even by the exhaustive search at the paper's resolution: the paper's particles
  were selected with a different statistic (p-value 8.0, then SNR > 6), i.e. mostly below this threshold.

(full run: pending)

## Other fast 2DTM approaches

High-resolution 2DTM was introduced as an exhaustive search: every orientation of a fine grid (2.5 deg out of plane,
1.5 deg in plane), at several defocus planes, against the whole micrograph (Rickgauer et al. 2017, eLife 6:e25648;
per Lucas et al. 2021, 1,000 CPU-hours for one 1850 x 1850 image in that MATLAB proof of principle). cisTEM's
match_template made this ~23x faster on CPUs and added a GPU path: dynamic load balancing over GPUs, FP16 storage of the per-pixel statistics, ~10x
over the cisTEM CPU code; a K3 image (13 defocus planes) was estimated at ~7,100 CPU-hours (Lucas et al. 2021, eLife
10:e68946). Leopard-EM (Giammar et al. 2026, Acta Cryst. D82:30-42) reimplements the exhaustive search in PyTorch and
reports 799.7 cross-correlations / s on an RTX 6000 Blackwell Max-Q for a K3 image (1.58 M orientations x 13 planes:
7.15 h; 4096 x 4096: 4.10 h), equal to cisTEM on one RTX 6000 Ada. Its speed-ups are of the search space, not the
search: a refine step searches locally about found peaks, and a constrained search looks for a second subunit (the
40S) only in a window of orientations and positions set by the first (60S) detections, which gave SSU detections next
to 72 % of the LSUs, ~8x the unconstrained search. A low-rank route was proposed by the same group: a fast
diagonalisation of the matrix of template inner products that uses the in-plane rotation symmetry, so a singular value
decomposition of the full projection set (2 A) takes 14 min and correlations can be made in a reduced basis (Giammar,
Lucas & Strang 2026, arXiv:2608.10029; no detection or timing results on micrographs in the abstract). Celeris's
TemplateMatch fast mode combines a coarse-to-fine cascade (8 A sieve over the whole micrograph, 6 A middle stage, 3.5
A local search, the exhaustive statistic sampled at the final pixels) with a low-rank sieve (an eigenbasis of the
sieve's templates). No other published coarse-to-fine 2DTM for single-particle micrographs was found.

## Commands

Paths are shown as placeholders (`$DATA` = the EMPIAR download, `$W` = the working folder on the NVMe scratch).
Environment for Celeris: `PYTHONPATH=<celeris checkout at 5918496d>`.

Downloads (aria2c 1.37, each file from both mirrors; PKA movies as the PDBj mirror's .bz2, decompressed with bzip2
1.0.8 and checked against the EBI listing's sizes):

    aria2c -i urls_<entry>.txt -d $DATA/<entry> -j 7 -x 4 -s 8 -k 4M --continue=true --max-tries=0 --uri-selector=adaptive
    # urls: https://ftp.ebi.ac.uk/empiar/world_availability/<entry>/<path> <TAB> https://ftp.empiar.pdbj.org/archive/<entry>/<path>

Templates (Python; the PDB files from files.rcsb.org): 6TTE / 6TSK with ATOM records only; 1ATP chains E and I, ATOM
records and the phosphorylated residues TPO / SEP, residues E 222-227 removed.

Part 3 (bench project, case bgal_petg, first two movies of the entry):

    python - <<EOF
    import celeris as cel
    prj = cel.open("$W/projects/bench", create=True)
    mv = prj.import_movies(movies="$W/bench_movies")                                  # job 1
    mc = prj.motion_ctf(movies=mv, apix=0.68, dose_total=65.53, gpus="1")             # job 2
    mm = prj.model_map(model="6tte_protein.pdb", resolution_a=3.0, apix=1.0, sym="D2", gpus="1")   # job 3
    prj.template_match(micrographs=2, template=3, sym="D2", mode="fast", gpus="1")         # job 4 (defaults)
    prj.template_match(micrographs=2, template=3, sym="D2", mode="exhaustive", gpus="1")   # job 5
    EOF
    python scripts/tm2d_showcase.py leopard-prep --project $W/projects/bench --mc-job 2 --tm-job 4 --out $W/leopard/bench
    # Leopard-EM 1.3.1 (pip install leopard-em==1.3.1, own env), GPU held in the Celeris ledger, CUDA_VISIBLE_DEVICES=1:
    python scripts/tm2d_showcase.py gpu-hold 1 leopard -- <leopard env>/python scripts/tm2d_showcase.py leopard-run \
        $W/leopard/bench/m00001.yaml --out $W/leopard/bench/m00001 --batch 64
    #   (= MatchTemplateManager.from_yaml(...).run_match_template(orientation_batch_size=64) + results_to_dataframe())
    #   batch-size probe: the same with --batch 8|20|32|64|128 --probe 5 5
    python scripts/tm2d_showcase.py compare --project $W/projects/bench --tm-job 4 --leopard $W/leopard/bench
    python scripts/tm2d_showcase.py compare --project $W/projects/bench --tm-job 5 --leopard $W/leopard/bench

The Leopard-EM YAML (written by leopard-prep): template = TemplateMatch job 4's template.mrc; micrograph = the
Fourier-cropped micrograph (1592 x 1592, 1.749548 A); optics 300 kV, Cs 2.7, Q0 0.1, CTF B 0, the micrograph's
defocus_u / defocus_v / angle from MotionCtf; defocus -1200..1200 step 200; uniform grid, psi 1.5, theta 2.5, D2;
whitening on (power spectrum, max_freq 0.5), band-pass off; fast FFT padding (factors 2, 3); one GPU, num_cpus 1.
