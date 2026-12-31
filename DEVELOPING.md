# Developing Celeris

This note describes how the source tree is organised, how to run the tests and which conventions every change keeps.
User documentation is in README.md, INSTALL.txt and docs/; the dashboard serves the guides at /docs/<name>.

## Setup

Celeris needs Python 3.12 and PyTorch 2.6 or newer. A development environment:

```bash
conda create -n celeris python=3.12 -y && conda activate celeris
pip install torch --index-url https://download.pytorch.org/whl/cu132   # the build matching the GPU driver (docs/install.md); CPU wheels for tests
pip install -e .                   # entry points celeris, celeris-web, celeris-mcp, exemplar
pip install pytest httpx build     # tests and package builds
```

- Command line: `celeris --help`; `celeris -i particles.star -o runs/k25 --K 25 --diameter 250 --max-res 12` runs one
  2D classification (`--subset N` classifies a random subset for quick checks).
- Dashboard: `celeris-web --port 8765 --open` (restart it after code changes). MCP server: `celeris-mcp` (stdio).
- Packages: `python scripts/build_dist.py --rev HEAD --out dist` builds the sdist and the wheel from a committed
  revision, with the served documents copied into the package (`celeris/_docs`).

## Tests

```bash
pytest -q tests                                            # every suite; the GPU suites need a GPU
CELERIS_DEVICE=cpu pytest -q tests/test_x.py::test_name    # one test on the CPU
pytest -q tests/test_guides.py tests/test_citations.py tests/test_job_inputs.py tests/test_wiki.py   # documentation and registry checks
```

Prefix `PYTHONPATH=.` when the environment holds an editable install of another checkout. Continuous integration
(`.github/workflows/tests.yml`, jobs `cpu`, `cpu-orchestration`, `cpu-windows-macos`, `browser`, `installer-linux`,
`installer`) runs only the test files of its lists, `tests/ci_cpu.txt`, `tests/ci_cpu_orchestration.txt` and
`tests/ci_browser.txt`: a new CPU test file goes into one of those lists, or into `tests/ci_excluded.txt` with a reason
(`tests/test_ci_coverage.py` fails otherwise). Browser tests that GitHub's hosted runners cannot run reliably or quickly (software
rendering on 4 vCPU: a test that fails there, or takes 2.5 minutes or more, such as a path-traced export) are listed in
`tests/ci_browser_local.txt` instead and run on our own machines; a test listed there by node id is `--deselect`ed in
`tests/ci_browser.txt`, so each browser test runs in one of the two. The long lists run in shards of about the same
length (`tests/ci_shard.py`, from the seconds per file in `tests/ci_times.json`; the browser list's in `tests/ci_browser_times.json`), and each shard runs its files side by
side (`pytest -n ${CI_WORKERS:-4} --dist loadfile`, pytest-xdist; the self-hosted runner, which takes one job at a time, sets `CI_WORKERS` to 8 and runs each list as one shard): tests must not share folders, ports or environment settings. The
Linux jobs run on pushes to main and pull requests, not again on a version tag. GPU suites are run on GPU machines outside CI.

Algorithm changes are validated on real data with the scripts in `scripts/` (usage in each docstring), for example
`validate.py` (in-plane angle consistency against refined 3D angles), `evaluate_frc.py` (half-set FRC per class from the
written alignments), `separation_eval.py` / `evaluate_selection.py` (precision and recall against a curated particle
set) and `regression_guard.py` (fixed refinements against docked models). A 3D change is judged by the map-model FSC
against an independent model, not by the half-map FSC alone. Result files kept in `records/` hold no paths:
scripts write their arguments through `scripts/public_record.public_arguments`.

The network files shipped in the package (`celeris/denoise.pt`, `picknet.pt`, `regions.pt`, `junknet.pt`, `tomopicknet.pt`) are
reproducible from `training/<network>/` (code, data manifest, split and a `run.sh` with the full recipe);
`docs/training.md` describes each, and `tests/test_training_*.py` run every training script for a few steps on
synthetic data. A retrained network updates its folder, `docs/training.md` and section 4a of
`celeris/licenses/NOTICE` together.

## Comparing compute paths

Use identical input particles, half assignments, seeds and hardware for paired
measurements. Leave the following experimental switches unset for the reference run.
Set environment variables before starting Python.

| Set to opt in | Effect |
| --- | --- |
| `CELERIS_CTF_PLANE=1` | Fuse CTF evaluation. Device trigonometry can round differently from PyTorch. |
| `CELERIS_RESCUE_TF32=1` | Allow TF32 during rescue search. The default changed to FP32 to preserve scores near ties. |
| `CELERIS_GLUON_SHELLS=1` | Use FP64 atomic shell sums where supported. Their order differs from PyTorch. Ordered jobs skip this path. |
| `CELERIS_HALF_TURN=rescore` | Recheck shortlisted orientations in FP32. Discarded candidates can change the result. |
| `CELERIS_REUSE_TAIL=1` | Reuse final panel products when the matrix layout permits it. |
| `CELERIS_SHIFT_CHUNKS=1` | Process eligible shift panels in chunks. |
| `CELERIS_PARALLEL_STARTS=1` | Distribute eligible independent initial models across GPUs. |
| `CELERIS_MOTION_PAGES=1` | Retain bounded TIFF pages for a later polishing pass. |
| `CELERIS_VERIFIED_TIFF=path` | Use the named verification manifest to enable optional nvCOMP decoding in polishing. |

Initial modelling, 3D refinement, CTF fitting and polishing request ordered
reductions by default. `CELERIS_REPEATABLE=0` opts out. Setting it to 1 also
requests repeatable model refinement. Held-out scoring uses the same
`RandomStart.max_shifts` grid spacing limit as placement.

For troubleshooting, set an individual switch to 0 to disable the corresponding
fast path. `CELERIS_LOAD_FFT_TILES` controls tiled loading, `CELERIS_CLASS_SHIFT`
and `CELERIS_CLASS_COMPACT` control Class2D scoring, `CELERIS_DIRECT_PANEL`
controls orientation panels and `CELERIS_SOLVE_ROWS` controls row-based volume
solves. `CELERIS_PHASE_REPLAY` controls optional device noise replay, which
requires the native checkpoint helper and the `phase-replay` extra. Every
supported device must reproduce the CPU draws before use.

For polishing, `CELERIS_POLISH_FUSED`, `CELERIS_POLISH_GRAPH` and
`CELERIS_POLISH_PAGES` control fused kernels, graph capture and page retention.
`CELERIS_POLISH_READERS` sets the reader cap with a minimum of two.

## Architecture

1. **Input readers** (`sources.py`, `star.py`): RELION `.star`, cryoSPARC `.cs` / `.csg` and `.mrc` / `.mrcs` stacks
   behind one interface (`open_source`).
2. **2D engine** (`engine.py`): `Params` (every setting; its comments record why each default is what it is) and
   `Classifier2D`, which streams, normalises, Fourier-transforms and crops all particles once, then classifies any
   subset without further reading. Spectra are `rfft2` with `norm="forward"`, so cropping is exact downsampling.
3. **Algorithms and jobs**: 2D stability and selection (`stability.py`, `deep2d.py`, `isac.py`), 3D reconstruction and
   refinement (`abinitio.py`: `Volume`, a 2x-padded Fourier volume in RELION's Euler convention; `refine_particles` is
   the 3D refinement engine of every 3D job; `refinecore.py` its shared settings), movies to particles
   (`preprocess.py`, `picking.py`, `tm2d.py`), tomography (`tomo_*.py`), atomic models (`model*.py`, `restraints.py`).
   The project store is `project.py` (layout in docs/project-design.md: `jobs/NNN_<type>_<label>/` small results,
   `data/NNN/` large and purgeable files, the catalog `project.db`); job types are registered in `jobs.registry()`.
4. **Front ends**: `cli.py`, `session.py`, `webapp.py` (FastAPI; the dashboard's pages are in `web/`), `mcp_server.py`
   and `api.py` (`import celeris as cel`, docs/python-api.md). `scheduler.py` is the job queue: each job runs in a
   process of its own.

## Conventions

- A new job type is an entry in `jobs.registry()` (`jobspec.JobSpec`: a settings dataclass with a help comment per
  field, inputs, make, run, key numbers, figures). It also needs a `mdpage.GUIDE_FOR` entry, a wiki page (or a
  `wiki.BOOKKEEPING` entry), a `citations.JOB_REFS` entry and a `jobguide.WHEN` entry; tests check each.
- Only `gpu.py` names a GPU backend (CUDA, ROCm, XPU); nothing calls it at import time. Batch sizes come from
  `engine.gpu_free`, host memory from `engine._host_available`.
- Particle stacks are read through `scratch` and written and read only through `particlestore.py`; every reader
  applies the per-row `sign` column.
- Pose signs (top of `cli.py`): particle = shift_t(rot_psi(class)); RELION `psi = -psi`, `origin = -t`. They were
  verified by rebuilding real class averages; `evaluate_frc.py` / `evaluate_cs.py` re-check them.
- Class labels are 0-based in arrays and particle tables, class numbers 1-based from the Session, API, MCP, dashboard
  and `rlnClassNumber` upward. Class choices are the user's; jobs use only a symmetry the user states; SymmetryHint and the helical searches only suggest one, and nothing guesses contrast.
- FSC denominators are sqrt(p1) sqrt(p2). The reported resolution is the corrected masked FSC at 0.143
  (`maputil.resolution_from_fsc`); differences of about 0.05 Å are within FSC noise.
- Every figure function is `@plotstyle.themed` and takes its colours from `plotstyle.T`.
- Run-time text (log lines, warnings, setting help) is one plain sentence of what was done or found and what the user
  can do; evidence belongs in code comments, the wiki or `records/`.
- README, docs/, guides and wiki are written in a neutral scientific style: complete sentences, every number with its
  data set and conditions, other programs named only for formats, cited methods and measured comparisons.
- New methods add their reference to `citations.REFS`.

## How a change is made

This is the workflow by which changes entered the releases, and the one we ask of contributions.

1. **One branch per change.** A branch holds one small, single-purpose change. It is merged with `git merge --no-ff`
   into an integration branch, which is tested as a whole before it reaches `main`. Published branches are never
   force-pushed.
2. **A bug fix starts with a test** that fails without the fix and passes with it; the pull request says so.
   A change of behaviour states its numbers (before and after, with the data set).
3. **Change-impact tests.** Before a merge, run every test file that names a changed module or a changed function,
   strings included, not only the module's own tests:
   `pytest -q $(python scripts/affected_tests.py --rev BASE..HEAD --pytest)`. Tests of callers are the ones most often
   missed. When the pick covers most of the test files, run the full suite. Changes to JavaScript or HTML pick no Python
   tests; for page changes run the browser lists (`tests/ci_browser.txt` and `tests/ci_browser_local.txt`). GPU suites
   are run on a GPU machine.
4. **Review before merging.** A second reviewer, human or AI-assisted, reads the diff and looks for concrete,
   reproducible failure scenarios. Each finding is either fixed, with a test, or accepted with a stated reason
   and listed as a known limitation in the release notes. A substantial fix is reviewed again. When review rounds keep
   finding problems in added machinery, the design is simplified rather than patched.
5. **Flaky or real.** A test that fails under load is re-run alone. A suspected regression is measured on the commits
   before and after the change, repeated often enough to tell them apart (for example 0 of 16 against 3 of 16 runs). A
   failure is never dismissed without such a measurement.
6. **Algorithm changes** are measured on real data with the evaluators in `scripts/` (see Tests); 3D changes by the
   map-model FSC against an independent model. Records in `records/` hold no paths. A default changes only when the
   evidence holds on every required case, not on the average.
7. **Before a push:** `python scripts/license_headers.py --check` passes (every new code file carries the licence
   header); the documentation and registry tests pass; a new test file is in a CI list or in `tests/ci_excluded.txt`;
   run-time text is plain sentences; no private paths or data-set names appear in code, records or commit messages.
8. **Documentation moves with the code:** guides, wiki pages, release notes and known limitations change in the same
   branch as the behaviour they describe.

See CONTRIBUTING.md for how to propose a change.
