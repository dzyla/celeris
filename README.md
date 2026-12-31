<p align="center">
  <img src="docs/assets/banner.svg" alt="Celeris: GPU cryo-EM processing in PyTorch, from movies to maps" width="100%">
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: noncommercial use, commercial licence for for-profit use" src="https://img.shields.io/badge/license-noncommercial%20%7C%20commercial%20by%20licence-0a8a9e"></a>
  <a href="https://doi.org/10.5281/zenodo.25214788"><img alt="DOI 10.5281/zenodo.25214788 (all versions)" src="https://zenodo.org/badge/DOI/10.5281/zenodo.25214788.svg"></a>
  <img alt="Status: alpha" src="https://img.shields.io/badge/status-alpha-b26b00">
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch 2.6 or newer" src="https://img.shields.io/badge/PyTorch-%E2%89%A5%202.6-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="NVIDIA CUDA" src="https://img.shields.io/badge/GPU-NVIDIA%20CUDA-76B900?logo=nvidia&logoColor=white">
  <a href="docs/amd-gpu-guide.md"><img alt="AMD GPUs (ROCm), best effort, tested on an Instinct MI100" src="https://img.shields.io/badge/GPU-AMD%20ROCm-ED1C24?logo=amd&logoColor=white"></a>
  <a href="docs/intel-gpu-guide.md"><img alt="Intel Arc GPUs (XPU), run under Windows and Linux" src="https://img.shields.io/badge/GPU-Intel%20Arc%20(XPU)-0071C5?logo=intel&logoColor=white"></a>
  <a href="docs/apple-silicon-guide.md"><img alt="Apple Silicon GPUs (Metal), tested on an M4 Pro and an M5 Pro" src="https://img.shields.io/badge/GPU-Apple%20Silicon%20(Metal)-555555?logo=apple&logoColor=white"></a>
  <img alt="Runs on Linux, WSL2, Windows and macOS" src="https://img.shields.io/badge/runs%20on-Linux%20%7C%20WSL2%20%7C%20Windows%20%7C%20macOS-57606a">
</p>


Celeris is a package for cryo-electron microscopy (cryo-EM) image processing, written in Python on PyTorch, in which
the computation runs on the graphics processing unit (GPU). It takes single-particle, helical, negative-stain and
tomography data from movies to refined maps and subtomogram averages, and from maps to atomic models that it builds,
refines and validates. Each step can be run from a web dashboard, from Python, from the command line or by an AI
assistant through the Model Context Protocol (MCP). Jobs read and write RELION and cryoSPARC files, so that a single
step can be run within a project processed elsewhere.

Celeris is alpha software (version 0.4.4.1). It has been tested on the data sets named on this page and in
[docs/results.md](docs/results.md); settings and file layouts may change between versions.

**Website:** https://dzyla.github.io/celeris · **Documentation:** [user guides](#documentation),
[installation](docs/install.md), [getting started](docs/getting-started.md), [methods](docs/methods.md),
[measured results](docs/results.md), [status](docs/status.md)

<p align="center">
  <img src="docs/assets/fig/maps_gallery.webp" alt="Five pictures drawn by the Celeris viewer: beta-galactosidase coloured by chain, a segment of the tobacco mosaic virus helix with its RNA, the TRPV1 channel seen down its four-fold axis, the HIV-1 Gag lattice over half of a virus-like particle, and ribosomes placed above a yeast lamella image by template matching" width="100%">
  <br><sub>Maps made by Celeris from public data and drawn by the dashboard viewer: β-galactosidase (EMPIAR-10204),
  tobacco mosaic virus (EMPIAR-13339), TRPV1 in a nanodisc (EMPIAR-10059), the HIV-1 Gag lattice (EMPIAR-10164) and
  ribosomes found by 2D template matching in a yeast lamella image (EMPIAR-11544). Particle counts, resolutions and
  fitted models are given in the <a href="docs/screenshots.md#maps-gallery">full caption</a>.</sub>
</p>

**Contents:** [What it does](#what-it-does) · [Installation](#installation) · [Getting started](#getting-started) ·
[Measured results](#measured-results) · [Status and limitations](#status-and-limitations) ·
[Documentation](#documentation) · [License](#license) · [Citations](#citations-and-acknowledgements)

## What it does

Each processing step is a job type. A job waits in a queue until its inputs have finished and runs in its own process
on a GPU of the workstation or of a cluster.

- **Single particle:** movies (TIFF, MRC, EER) to refined maps: motion correction and CTF, picking (blob, templates, a
  learned picker, 2D template matching), 2D classification, ab initio, gold-standard refinement, CTF refinement and
  polishing, sharpening, local resolution and density modification ([guide](docs/guide-spa.md)).
- **Live processing:** motion correction, CTF, picking, 2D classes and refinement while the microscope collects; any
  other job, such as Structor or a validation, can join the session and run on its new results (experimental;
  [Live mode](docs/guide-spa.md#live-mode)).
- **Heterogeneity:** 3D classification, refinement of several structures at once (HeteroRefine), modes of variation,
  signal subtraction, symmetry expansion, local and multi-body refinement
  ([guide](docs/guide-spa.md#3d-classification)).
- **Helical and negative stain:** filament picking and tracing, candidate helical symmetries (rise and twist) for the
  user to choose, helical refinement and classes, amyloid initial models; a negative-stain mode
  ([helical](docs/guide-helical.md), [negative stain](docs/guide-negative-stain.md)).
- **Tomography and subtomogram averaging** (experimental): tilt-series alignment, tomograms, membrane segmentation,
  picking by template matching or by hand, pseudo-subtomograms and refinement with per-tilt CTF and polishing, with
  exchange of files with RELION 5, Dynamo and Warp ([guide](docs/guide-sta.md)).
- **Atomic models:** Structor builds a model from the map alone, with or without the sample's sequences
  (experimental); real-space refinement with restraints for proteins, nucleic acids, glycans and ligands (restraint
  dictionaries for new compounds from a SMILES), a B-factor per atom, restraints between copies and a stated symmetry;
  validation (map-model FSC, Q-scores, MolProbity scores); fitting and building from a sequence (experimental); and the
  model editor Exemplar ([guide](docs/guide-shared.md#atomic-models-refine-in-a-map)).
- **Studio:** a page of the dashboard for figures of atomic models, maps and molecules placed in their tomograms
  ([Studio](docs/studio.md)).
- **Python, command line, MCP and compute:** every job type as a Python method ([Python API](docs/python-api.md));
  NVIDIA, AMD, Intel and Apple GPUs or the CPU; several GPUs per job; Slurm, LSF, PBS and SGE queues
  ([clusters](docs/clusters.md)).

<details>
<summary><b>The 93 job types</b>, by area (experimental ones in italics)</summary>

| Area | Job types |
| :-- | :-- |
| Movies and micrographs | `Import`, `ImportMicrographs`, `MotionCtf`, `RefitCtf`, `Curate`, `BestMicrographs`, `MicrographSubset`, `Starred`, `Denoise`, `DownloadEMPIAR` |
| Picking and particles | `Pick`, `ManualPick`, `DeepPick`, `TemplateMatch`, `ReviewPicks`, `MergePicks`, `ImportPicks`, `ExportPicks`, `Extract`, `ImportParticles`, `ExportParticles`, `ParticleSets`, `SimulateParticles` |
| 2D | `Class2D`, `Select`, `ClassAverages`, `MapScore` |
| 3D refinement | `InitialModel`, `Refine3D`, `HeteroRefine`, `Class3D`, `LocalRefine`, *`MultiBody`*, `SymExpand`, `Subtract`, `SubParticles`, `Reconstruct`, `CtfRefine`, `Polish`, `RefineChain`, `Sieve`, `RebalanceViews`, `ParticleCurve`, `AttributeGains` |
| Maps | `Sharpen`, `DensityModify`, `MaskCreate`, `VolumeTools`, `ImportMap`, `Projections`, `SymmetryHint` |
| Variability | `Modes3D`, `ModeMaps`, `StatePathway`, `ModelMorph` |
| Helical filaments | *`FilamentPick`*, *`FilamentNet`*, *`HelicalSymmetry`*, *`HelicalSearch`*, *`HelicalIndex`*, *`HelicalScan`*, *`AmyloidInitialModel`* |
| Atomic models | *`Structor`*, `RefineModel`, `ModelValidate`, *`FitModel`*, *`ModelFromSequence`*, `ModelMap`, *`LigandRestraints`*, *`LigandReport`*, *`Interfaces`*, *`UnexplainedDensity`* |
| Tomography | *`TomoImport`*, *`TomoMotionCtf`*, *`TomoAlign`*, *`TomoReconstruct`*, *`TomoDewedge`*, *`MembraneSegment`*, *`TomoPick`*, *`TomoHandPick`*, *`TomoExtract`*, *`TomoReconstructParticle`*, *`TomoRefine3D`*, *`TomoCtfRefine`*, *`TomoPolish`*, *`TomoClass3D`*, *`TomoCropSubvolumes`*, *`SubtomoRefine`*, *`TomoImportDynamo`*, *`TomoExportDynamo`*, *`TomoExportWarp`*, *`DownloadCZPortal`*, *`PlaceMolecules`* |

Each job type is described, with its inputs and settings, in the user guides, and each is a method of a project in
Python, for example `prj.refine3d(...)` ([Python API](docs/python-api.md)).
</details>

<p align="center">
  <img src="docs/assets/fig/dash_refine3d.webp" alt="The Celeris dashboard, page of a 3D refinement of beta-galactosidase: the job's key numbers and inputs, the sharpened map drawn by the path tracer, the half-set check and the FSC curves" width="75%">
  <br><sub>Dashboard page of a β-galactosidase refinement (EMPIAR-10204, D2), with the job's key numbers and inputs, the sharpened map drawn by the viewer's path tracer, the record of
  how the half sets were kept apart and the FSC curves. Other pages are shown in
  <a href="docs/screenshots.md">docs/screenshots.md</a>.</sub>
</p>

## Installation

Download the latest release from https://github.com/dzyla/celeris/releases (Source code (zip)), unpack it, and start
the install file:

| System | Install file |
| :-- | :-- |
| Windows | `install.bat` |
| macOS | `install.command` |
| Linux, WSL, clusters | `sh install.sh` in a terminal |

The installer looks at the GPU, driver, memory and free disk space, chooses the matching PyTorch build (CUDA, ROCm,
XPU, Apple silicon, or the CPU build after asking), downloads Python 3.12, PyTorch and Celeris (about 4 GB) into a
folder of the user's own (no administrator rights needed), tests the GPU (`celeris doctor`), makes a shortcut and opens
the dashboard. To update, close the dashboard, unpack the newer release and run the install file again. INSTALL.txt in
the unpacked folder describes the same steps.

Other ways to install are described in the [installation guide](docs/install.md):

- **Updates from git:** `sh install.sh --git` (Windows: `.\install.bat --git`) installs a Git clone from which the
  dashboard updates itself.
- **Python wheel:** `pip install celeris-<version>-py3-none-any.whl` into a Python 3.12 environment, after the PyTorch
  build that matches the GPU driver.
- **Containers:** `ghcr.io/dzyla/celeris:<version>` needs an NVIDIA driver 580 or newer and a GPU of compute capability
  7.5 or higher (Turing to Blackwell); `ghcr.io/dzyla/celeris:<version>-cu126` needs a Linux driver 525.60.13 or newer
  and supports compute capability 5.0 to 9.0 (Maxwell to Hopper). Both need the NVIDIA Container Toolkit.
- **Development:** `git clone`, then `pip install -e .` in a conda or uv environment with Python 3.12 and a GPU build of
  PyTorch 2.6 or newer ([commands](docs/install.md#manual-installation-for-development)).
- **Clusters:** `sh install.sh --cluster` ([clusters](docs/clusters.md#install-on-the-cluster)).

| Platform | Status |
| :-- | :-- |
| Linux x86-64 with NVIDIA Volta, Ampere, Ada, Hopper and Blackwell GPUs | tested |
| macOS on Apple silicon (Metal) | tested on two machines (M4 Pro, M5 Pro; [Apple guide](docs/apple-silicon-guide.md)) |
| Windows with an NVIDIA GPU; WSL2 | best effort |
| AMD GPUs (ROCm, Linux) | best effort: tested on an AMD Instinct MI100 ([AMD guide](docs/amd-gpu-guide.md)) |
| Intel Arc GPUs (XPU) | best effort: run on an Arc GPU under Windows and an Arc Pro B70 under Linux ([Intel guide](docs/intel-gpu-guide.md)) |

The full table, with Turing, 64-bit ARM, CPU-only use, the PyTorch versions the installer chooses and the record
behind each row, is in [docs/install.md](docs/install.md#supported-platforms). Pascal (GTX 10xx, P100) and Volta
(V100) cards need the cu126 build or the `-cu126` container image. A running dashboard checks for a new version at
most every 6 hours; an administrator can switch the check off for every account with `updates: off`
([docs/admin-config.md](docs/admin-config.md)).

## Getting started

```bash
celeris tutorial betagal -o ~/bgal_tutorial    # download a public data set and queue the standard jobs
celeris-web --project ~/bgal_tutorial --open   # the dashboard at http://127.0.0.1:8765 runs them, in the browser
ssh -L 8765:localhost:8765 gpu-machine         # from another computer: a tunnel to the GPU machine
```

The first start shows the licence terms and a start page, where *New project…* makes a project. *Project →
Tutorials…* downloads a public data set and queues the standard jobs: β-galactosidase (EMPIAR-10204, 6.4 GB) or the
T20S proteasome (EMPIAR-10025, 43.5 GB) from movies to a map, tobacco mosaic virus (EMPIAR-13339, 2.5 GB) to a helical
map, or HIV-1 Gag virus-like particles (EMPIAR-10164, 37.4 GB) from tilt movies to a subtomogram average
([tutorial guide](docs/guide-tutorial.md)). Every job type is also a method of a
project in Python, with the same inputs, settings and checks as the dashboard's forms:

```python
import celeris as cel

prj = cel.open("my_project", create=True)
mov = prj.import_movies(movies="Movies/")
mc  = prj.motion_ctf(mov, apix=0.885, dose_total=30.6, kv=200, cs_mm=1.4, gain="Movies/gain.mrc")
ex  = prj.extract(prj.pick(mc, diameter_a=150), particle_a=180)
c2  = prj.class2d(ex, n_classes=50)
ref = prj.refine3d(prj.initial_model(c2.select([1, 4, 7, 9]), sym="D2"), sym="D2")
vol, apix = ref.map("sharpened")          # numpy array and pixel size in Å
```

[docs/getting-started.md](docs/getting-started.md) continues with the dashboard's login and network use, the Python
API, the command line (`celeris -i particles.star ...` classifies any RELION / cryoSPARC / .mrcs set in 2D), the model
editor `exemplar`, clusters and the MCP server `celeris-mcp`, through which an AI assistant can open projects, queue
jobs and read results; the user confirms class selections.

## Measured results

See the [H200 benchmark guide](docs/h200-tutorial.md) for the paired tutorial runner.

A reported resolution is the corrected masked FSC 0.143 read with RELION's shell rule. The half-map FSC can rise
without the map improving, so maps are also scored by their FSC against a deposited atomic model ("map-model FSC").
Each row names its data set and conditions; most results come from one run on one data set and describe that data set,
not general performance. The conventions and every comparison and timing are in [docs/results.md](docs/results.md).

cryoSPARC, RELION and Phenix are the comparators because they are the standard tools of the field. Each comparison
ran the version named, on the same data and hardware, with the settings given in its
record (mostly each program's defaults); it describes those conditions only, and an experienced user can often get
more from any of these programs by tuning. A comparison whose settings the developers of these programs consider
unfair will be corrected.

CryoSPARC v5.0.6 (Structura Biotechnology) was run under its academic licence for the comparisons reported here.

| Measurement | Celeris | Other program | Conditions |
| :-- | :-- | :-- | :-- |
| 3D refinement at default settings, nine EMPIAR sets selected by a pre-specified protocol | On the six sets not used to select the defaults (sets that Celeris had processed before, so they are not held out in the strict sense): a higher score than cryoSPARC NU refinement on all six (FAS, ROOL, CNGA1, 26S, ISWI and TRPV5, by 0.003–0.109 in median score at the fixed placement of the model and 0.004–0.113 at its own placement); and than RELION with a solvent mask (Blush where it scored higher) on four of six, within the threshold on two  | cryoSPARC v5.0.6 NU refinement; RELION 5.0.1 at its GUI defaults (Celeris higher on all six) and with a solvent mask; on EMPIAR-10309, a development set, RELION with a solvent mask scored higher (median 0.325 against 0.254) | Same deposited particles, 30-Å start map and symmetry, three seeds each; score = mean map-model FSC from 1.25 times the deposited resolution to that resolution; for NU refinement of CNGA1 the aberration terms of the deposited optics group, which cryoSPARC's import does not read, were converted into cryoSPARC's particle fields (an amendment made after the results were known); 5–25 min per refinement on one RTX 4500 Ada GPU ([record](records/benchmarks/heldout-refine-rc-044.md); CNGA1 with cryoSPARC: [record](records/benchmarks/heldout-refine-current.md)) |
| β-galactosidase, the 24 movies of the RELION 5 tutorial to a sharpened map on one workstation (one RTX 5090, 32 CPU threads) | 2.82 Å in 252 s, the sum of the wall times of its jobs, no manual step | RELION 5.0.1, the tutorial's command lines: 2.87 Å in 2,690 s of summed job time (without the training of Bayesian polishing), one manual step carried out by a script | EMPIAR-10204, one run of each; scored by one script in one common mask: 2.85 and 2.95 Å, mean map-model FSC 4.0–3.0 Å 0.740 and 0.685 against PDB 6CVM; the workflows differ in picking, class selection and particle number (5,427 and 4,470), so the comparison does not isolate the refinement ([record](records/benchmarks/speed-controlled-044.md))  |
| The same movies along cryoSPARC's tutorial route (one RTX PRO 4000 Blackwell) | 8.9 min of summed job time to a sharpened map, 6.2 min to the first refined map | cryoSPARC v5.0.6: 31.0 and 13.1 min of summed job time | Written rules in place of cryoSPARC's interactive selections; steps and box sizes not matched (cryoSPARC's last refinement 360 pixels at 0.885 Å per pixel, Celeris's 256 at 1.2445 Å), so the times compare the workflows as run; in one common mask the final maps reached 2.85 Å (Celeris) and 2.98 Å (cryoSPARC) ([record](records/benchmarks/speed-controlled-cryosparc-2026-12.md))  |
| Real-space model refinement against one half map, scored against the other | At both programs' defaults, a higher FSC to the half map not used in refinement on all 16 entries (median paired difference +0.066, 95 % bootstrap interval +0.049 to +0.114), at median MolProbity angle and bond deviations of 0.78° and 0.0039 Å, clashscore 1.9 and MolProbity score 0.96; the difference between work and free FSC was also larger on all 16 (median 0.022), so RefineModel fitted more of the noise of the half map used in refinement; with the geometry matched to Phenix's within pre-specified tolerances (15 entries), higher on 15 of 15, +0.052 (+0.033 to +0.099); a median of 100 s per run on one RTX A5000 GPU with no other job on its node | `phenix.real_space_refine` of Phenix 2.1-6048: 0.83° and 0.0037 Å, clashscore 9.9, MolProbity score 1.90; 248 s per run on 8 CPU cores of a shared workstation | 16 EMDB entries with usable half maps from a pre-specified list of 19, on which the defaults of RefineModel were set; both programs' models measured against the restraints they were refined with ([record](records/benchmarks/refinemodel-gate66.md))  |
| Model building from map and sequence (Structor) | Cα within 3 Å of 0.810 of the deposited residues; sequence coverage 0.664, no difference detected from ModelAngelo (paired difference +0.003, 95 % interval −0.017 to +0.021); 0.597 of its residues within 3 Å of a deposited Cα | ModelAngelo 1.0.13 in its sequence mode: 0.677 and 0.661; 0.930 of its residues within 3 Å | 40 EMDB maps at 2.1–4.5 Å released after every training and validation map, sharing no 30 % sequence-identity cluster with a training entry, run with the settings fixed ([record](records/benchmarks/structor-sealed-test.md))  |
| Model validation (ModelValidate) | The six primary metrics agree with Phenix 2.1 and the wwPDB validation reports within tolerance on every entry | Phenix; wwPDB validation reports | 19 EMDB entries, pre-registered ([details](docs/validation-agreement.md)) |
| 2D template matching in cells (cascade search) | 92.4 % of the 10,082 peaks of the deposited cisTEM search found, 16.1 s per image (median); 0.47 false picks per phase-randomised image (nominal threshold: one) | | 30 yeast lamella images of EMPIAR-11544 (thresholds adjusted on three of them), one RTX 5090 ([record](records/benchmarks/tm2d-audit-044.md))  |
| Template matching in a tomogram, ribosomes | Best F1 against the annotations 0.761 in the exhaustive search and 0.751 in the default cascade (228 s on one RTX A5000) | pytom-match-pick 0.14.0: 0.753 in 2,012 s of search on one RTX PRO 6000 Max-Q | EMPIAR-10988 TS_027, deposited tomogram, DeePiCt annotations, 7° search, different GPUs ([record](records/benchmarks/tomo-template-matching.md))  |
| Subtomogram average, HIV-1 capsid | From the movies with Celeris's own picks at the defaults: 3.37 Å in two runs by `relion_postprocess` with RELION's FSC mask (3.327 and 3.338 Å interpolated, within 0.04 Å of RELION's interpolated value); the map-model FSC 0.5 against the deposited model lay at 3.98 Å in both runs against 4.01 Å for the deposited RELION 5 map | The tutorial's RELION 5 result measured the same way: 3.32 Å (3.300 Å interpolated) | RELION 5 tutorial data (EMPIAR-10164), per-particle motion on ([record](records/benchmarks/sta-public-2026-12.md))  |

The measurements in which another program is ahead, among them refinement time on large sets (on 153,345
β-galactosidase particles, Refine3D without its large-set mode took 1.4 times as long as cryoSPARC's homogeneous
refinement on the same card), the precision of model building (0.597 against 0.930 for ModelAngelo) and the free FSC of
Servalcat's models from two of the three starts of one model-refinement test, are listed in [docs/status.md](docs/status.md#measured-gaps-to-cryosparc-and-phenix).

## Status and limitations

- Celeris is alpha software. Each job type carries a maturity level (experimental, alpha or beta, defined in
  [docs/status.md](docs/status.md)), and the dashboard marks the experimental ones. The route from movies to refined,
  sharpened single-particle maps, the dashboard, the Python API, the command line and RELION / cryoSPARC file exchange
  are the parts used and measured most.
- Experimental: Tomography, helical processing, Atomic-model fitting and building from a sequence, Structor model
  building (a built model is to be checked residue by residue), ligand restraints, the ligand, unexplained-density and
  interface reports, Live processing during collection, Multi-body refinement, focused heterogeneous refinement, the
  free-energy landscape (StatePathway), optics fitted by CTF refinement and EER movies.
- Automated processing does not yet give a correct map on every data set. Given only the acquisition values, the
  particle diameter and the symmetry, a series of jobs without class selection gave a correct map on 3 of 5 public
  data sets and passed the full rule, which adds a quality condition, on the same 3
  ([record](records/benchmarks/auto-chain-rc.md)); the rates of Live sessions run without intervention are given in
  [docs/status.md](docs/status.md#maturity-levels-and-experimental-parts). A half-map FSC does not show that a map is
  right; compare a map with an independent model or map before trusting its number.
- Symmetry is never detected: jobs use only a symmetry the user states, and Suggest symmetry and the helical searches
  only suggest one.
- GPUs: NVIDIA GPUs on Linux and Apple silicon are tested; Windows and WSL2 are best effort. AMD GPUs are best effort:
  on an AMD Instinct MI100 a refinement of HCN1 (EMPIAR-10081, 39,352 particles) took a median of 24.6 min,
  and one of 153,345 β-galactosidase particles (EMPIAR-10204) 171 min to 2.65 Å ([AMD guide](docs/amd-gpu-guide.md),
  [record](records/benchmarks/gpu-scaling-mi100-rc.md)). Intel Arc GPUs are best effort. Blackwell cards need the
  cu128, cu130 or cu132 build (the GB10 a CUDA 13 build).
- Bugs, and data sets on which Celeris performs poorly, can be reported as
  [GitHub issues](https://github.com/dzyla/celeris/issues).
- [ROADMAP.md](ROADMAP.md) lists what is still missing or behind in each part of Celeris and the work planned on it.

## Documentation

- User guides, job by job: [single particle](docs/guide-spa.md), [negative stain](docs/guide-negative-stain.md),
  [helical filaments](docs/guide-helical.md), [tomography and subtomogram averaging](docs/guide-sta.md),
  [shared jobs and tools](docs/guide-shared.md) (masks, sharpening, atomic models and Structor, selections, export,
  the queue, the 3D viewer), [Studio](docs/studio.md), [presets](docs/presets.md), [tutorial](docs/guide-tutorial.md).
  The dashboard links each job form to its guide.
- [Methods](docs/methods.md): the areas and job types, and the published method each step follows;
  [wiki](docs/wiki/index.md): the methods behind each job, with equations and the code;
  [references](docs/references.md): the methods, programs and data Celeris builds on.
- [Status and known limitations](docs/status.md): maturity levels, experimental parts and measured gaps to cryoSPARC and Phenix.
- [Measured results](docs/results.md): every comparison and timing with its data set and conditions;
  [comparison with cryoSPARC](docs/benchmark-vs-cryosparc.md), [model refinement against Phenix](docs/model-refine-benchmark.md),
  [validation against the reference programs](docs/validation-agreement.md).
- [Training the shipped networks](docs/training.md): data, splits, commands and the validation numbers of every network
  file in the package (code in [training/](training/)).
- [Agent guide](docs/agent-guide.md): how an AI assistant processes a data set through the MCP server or the Python API.
- [Installation](docs/install.md), [getting started](docs/getting-started.md), [Python API](docs/python-api.md),
  [clusters](docs/clusters.md), [scratch disk](docs/scratch.md), [GPU ledger](docs/gpu-locks.md),
  [administrator's configuration](docs/admin-config.md), [screenshots](docs/screenshots.md).
- The project website (the HTML pages in [docs/](docs/index.html)) presents the same material by topic, with figures.
  Its charts are drawn by [scripts/site_figures.py](scripts/site_figures.py) from the recorded measurements.

## License

Celeris is source-available and licensed for **noncommercial use** under the
[PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0). Its main terms are:

- **Academic and non-profit use is free.** Celeris may be used, studied, modified and shared free of charge for
  noncommercial purposes: research, teaching and personal use, and use by educational institutions, public research
  organisations, charitable organisations and government institutions.
- **For-profit organisations need a commercial licence.** Any other use requires a separate written commercial licence
  obtained before the use begins, including use by or for a for-profit organisation, in its own research and
  development as well as in products and services, and offering Celeris to others for a fee. Commercial licences are
  granted through [CU Anschutz Innovations](https://www.cuanschutz.edu/cu-innovations), University of Colorado
  Anschutz Medical Campus.

Celeris comes with no warranty. The licence distinguishes between kinds of use; the binding terms are in the
[LICENSE](LICENSE) file. Versions published before this licence remain under the licence they were published with.
Files that carry their own licence, such as the reference data under `celeris/restraint_data`, remain under that
licence. The hydrogen placement and all-atom contact module
(`celeris/modelh.py`, which follows the rules of Reduce and Probe) and its list of ligand codes are licensed under the
Apache License 2.0, free for any use. [celeris/licenses/NOTICE](celeris/licenses/NOTICE) lists these files and the
third-party work Celeris contains or reimplements, with the notices their licences ask for.

**Why not open source yet.** We are a new academic laboratory at the University of Colorado Anschutz Medical Campus. Commercial licences are handled by CU Anschutz Innovations, and buying one supports our lab: the fees fund the continued development and maintenance of Celeris, the computing and data we use to test it, and our research. Academic and non-profit use stays free. We welcome community involvement: bug reports, data sets on which Celeris performs poorly, suggestions in GitHub issues, and code. Contributions of code, documentation or data follow section 5 of the LICENSE file ([CONTRIBUTING.md](CONTRIBUTING.md)): contributors keep their copyright, allow their work to be included in commercial and future open-source licences, and are credited for every merged contribution; contributions are not paid. We plan to release Celeris under the GNU General Public License (GPL) once our lab is established.

**Trademarks and affiliation.** Product names and trademarks belong to their owners. Celeris is an independent project of the University of Colorado Anschutz Medical Campus and is not affiliated with, sponsored by or endorsed by the developer of any other software. Names of other programs are used only to identify file formats, published methods and the programs used in comparisons.

## Citations and acknowledgements

### Citing Celeris

No paper on Celeris has been published yet; a preprint will be listed here when it is out. Work that uses Celeris
should cite the archived version it used. Every version is archived at Zenodo, doi:[10.5281/zenodo.25214788](https://doi.org/10.5281/zenodo.25214788),
where each version's own DOI is listed; also in [CITATION.cff](CITATION.cff), GitHub's "Cite this repository":

```bibtex
@software{celeris,
  author  = {Zyla, Dawid S.},
  title   = {Celeris: GPU cryo-EM processing in PyTorch},
  year    = {2026},
  version = {0.4.4.1},
  doi     = {10.5281/zenodo.25214788},
  url     = {https://github.com/dzyla/celeris}
}
```

### Citing the methods

A publication of a result should cite, along with Celeris, the methods behind the jobs that produced it. Each job page
in the dashboard has a **References** card, the project report numbers them in its methods text, and
`celeris cite Refine3D Polish --bibtex` prints them. The full list of the methods, programs and data Celeris builds on,
each checked against Crossref, is in [docs/references.md](docs/references.md).

### Acknowledgements

The benchmarks use public data from EMPIAR and CryoPPP, including EMPIAR-10204 (β-galactosidase, the RELION
tutorial data set, deposited by Kato, Terahara and Namba). Thanks go to everyone who makes their data publicly available.
The third-party work Celeris contains or reimplements is listed, with the notices its licences ask for, in
[celeris/licenses/NOTICE](celeris/licenses/NOTICE).
