# Release candidate 0.4.0 on macOS (Apple silicon, Metal)

What a Mac user gets from the 0.4.0 release candidate: packages built from commit 04868e86a (origin/main on
2026-12-12, version 0.4.0) as the release procedure builds them, installed as a new user would install them, then
tested on the Apple GPU. Machine: Apple M4 Pro (14-core CPU, 24 GB unified memory), macOS 26.5.2, Command Line Tools
installed (git 2.50.1). Every step ran with an empty home folder, cache and config folders inside one test folder, and
no uv, conda or PYTHONPATH (`env -i`); the folder was removed afterwards.

| Step | Result |
|---|---|
| Packages (`scripts/build_dist.py --rev 04868e86a`) | wheel and sdist built in 15 s; `twine check` passed for both; wheel 868 files, 227 of them `_docs/`, `restraint_data/` or `picknet.pt` |
| Release zip (`git archive`), `sh install.sh --yes --text --no-open` | installed in 42 s (uv 0.13.15 and Python 3.12.16 downloaded); PyTorch 2.15.0, default PyPI build (Metal); installer GPU test 0.4 s; `uv pip check` clean |
| `install.sh` again (repair) | 5 s, exit 0 |
| `install.sh --uninstall --yes` | 3 s, exit 0; install folder and the two shortcuts in the home folder's Applications folder removed; licence acknowledgement and projects list kept |
| Wheel in a new venv (uv, Python 3.12.16, `torch==2.15.0`, then the wheel) | `pip check` clean, `celeris --help`, `import celeris` (0.4.0), `celeris doctor --json` ok |
| `celeris doctor` / `--json` | exit 0; Apple M4 Pro (MPS), 24.0 GB, PyTorch 2.15.0; GPU test 0.12 s; JSON on stdout, licence notice on stderr |
| GPU suites on MPS: test_engine.py, test_abinitio.py, test_api.py | **15 failed, 21 passed**, 49 s (installer install); the same on the wheel install, 35 s. One cause (below) |
| The same, with `engine._wls3` run on the CPU (diagnosis only, product code unchanged) | 36 passed, 332 s |
| CPU suites (`CELERIS_DEVICE=cpu`), 14 files | 426 passed, 7 skipped, 0 failed (below) |
| Dashboard (`celeris-web --port 8799 --workdir ...`) | started; 401 before login; after the password login `/project`, `/docs/guide-spa` and `/docs/wiki/fsc` 200; stopped by SIGTERM |
| Project by the API (`cel.open(path, create=True)`), ImportParticles of a synthetic stack | finished, 2.1 s (3,000 particles, 64 px, 2 A/px, 3 shapes, no CTF) |
| Class2D on that import, K 3, 10 iterations, on MPS | **failed** after 2.1 s: the same cause; the CLI (`celeris -i ... --K 3`) fails at the same line |
| The same Class2D with `engine._wls3` on the CPU (diagnosis) | finished, 2.4 s, classes of 998 to 1,001 particles (the run log's smallest and largest), noise-null check skipped (second finding) |
| The CLI run with `CELERIS_DEVICE=cpu` | 4.5 s; classes of 998, 1000 and 1002 particles: the three shapes separated |
| `celeris update --check` | no network access (same output and under 1.3 s with an unreachable proxy); exit 1 on both installs (not a git checkout); text below |

## Findings

1. **Every 2D classification fails on the Apple GPU.** `celeris/engine.py:408` (`_wls3`, the background-plane fit of
   class re-centring, `Params.recenter_detrend`, default on) sums in float64 on the tensors' device:

   ```
   g = [[float(torch.sum(bw[:, i] * basis[:, j], dtype=torch.float64)) ...
   TypeError: Cannot convert a MPS Tensor to float64 dtype as the MPS framework doesn't support float64. Please use float32 instead.
   ```

   Line 409 does the same for the right-hand side. Called from `Classifier2D._postprocess` (`engine.py:3250`) at the
   end of the first iteration, so Class2D, the CLI's 2D classification and every job that classifies first (the 8
   failing ab initio tests) stop there. Introduced by commit 0d2b78abf (2026-11-30); the Apple silicon guide's test
   status predates it. The other GPU code paths pick `gpu.wide` (float32 on MPS) or `gpu.exact` (float64 on the CPU)
   for such sums; `_wls3` uses neither. Reproduction on any Mac: `celeris -i particles.star -o out --K 3` on a small
   stack, or `pytest tests/test_engine.py::test_soft_pose`. With `_wls3` run on the CPU, all 36 GPU tests pass.
   Failing tests: test_engine.py test_soft_pose, test_hard_pose_local_refine, test_more_classes_than_views_none_empty,
   test_stop_and_continue, test_results_restored_only_onto_the_same_subset, test_nonfinite_particles_blanked[False /
   True]; test_abinitio.py test_ab_initio_recovers_orientations, test_two_stage_box_keeps_the_halves_apart,
   test_relax_from_user_symmetry, test_model_fsc_not_cut_at_classification_resolution,
   test_consensus_map_nomask_is_unmasked, test_independent_seeds_make_every_map, test_start_check_judges_a_particle_start,
   test_class_route_clamp_and_candidates.

2. **The Class2D noise-null check never runs on MPS.** `engine.py:3710-3711` (`Classifier2D.noise_null`, the phase
   randomisation) converts the frequency grids and indices with `.double()` on the device. The exception is caught in
   `jobs_class2d.class_noise_null` (`jobs_class2d.py:556`), which logs `[2d] noise null not measured: TypeError: Cannot
   convert a MPS Tensor to float64 ...` and returns None: the job finishes, but the "no class holds signal" warning cannot
   appear on a Mac. Present since commit 98672c9a0 (2026-11-08); no GPU test covers it.

Neither is a macOS or PyTorch defect: Metal has no float64, which the code's own rule (`gpu.wide`, `gpu.exact`) handles
elsewhere. The installer, doctor, dashboard and API paths showed no macOS-specific failure.

## CPU suites

Run from the unpacked release (the full tree): 7 of the 14 files read files beside `tests/` (Dockerfile,
`container/`, `celeris/web/*.js`, `docs/`, `scripts/build_dist.py`) and fail with FileNotFoundError when only the
archive's `tests/` folder is present (16 failures and 1 collection error that way; all pass from the full tree).

| File | Passed | Skipped | Time (s) |
|---|---|---|---|
| test_installer_steps.py | 42 | 0 | 2 |
| test_installer_record.py | 5 | 0 | 0 |
| test_installer_screens.py | 75 | 0 | 1 |
| test_installer_upgrade.py | 21 | 0 | 0 |
| test_install_build.py | 77 | 0 | 1 |
| test_selfupdate.py | 76 | 3 (exec + /proc: Linux) | 95 |
| test_selfupdate_release.py | 17 | 0 | 0 |
| test_selfupdate_request.py | 39 | 1 (exec + /proc: Linux) | 13 |
| test_selfupdate_restart.py | 15 | 3 (1 exec + /proc: Linux; 2 node not installed) | 10 |
| test_portability.py | 20 | 0 | 21 |
| test_tutorial.py | 20 | 0 | 11 |
| test_tutorial_tmv.py | 5 | 0 | 3 |
| test_doctor.py | 13 | 0 | 2 |
| test_build_dist.py | 1 | 0 | 0 |

## Installer messages

With `--yes`, in order: the system summary (macOS 26.5.2 (Apple Silicon); Apple M4 Pro, 14 cores; 24 GB "shared with
the GPU", enough (16 GB minimum); GPU "will be used (Metal)"; 573 GB free, needs about 6 GB), the licence with "Press
Enter to accept", the install folder Library/Application Support/Celeris in the home folder, "About 0.6 GB will be downloaded", the
five steps (Python 3.12, PyTorch for Apple Silicon (0.3 GB), Celeris, GPU test, Shortcuts), and the start, update and
uninstall commands. The repair run says "Celeris 0.4.0 is installed here: it will be repaired" and again "About 0.6 GB
will be downloaded", although nothing was downloaded (5 s). Recorded build: kind `mps`, index none, "Apple Silicon: the
default PyTorch build (Metal)" (`install_build.MACOS_TORCH`: macOS 15 and newer take `TORCH[None]` = 2.15.0).

`install.sh` installs the unpacked release's own source (an editable install of `app/`); it takes no wheel. The wheel
was tested separately (above).

## Update check

- Installer install: `Celeris version 0.4.0: copy in <install>/app`, then "To update: download the newest release from
  <repository>/releases, unpack it and run install ...".
- Wheel install: `Celeris version 0.4.0: wheel in <venv>/site-packages`, then "This install is a pip package, not a git
  checkout. To update: pip install --upgrade "git+<repository>" in this environment"
  (`selfupdate.by_hand`, `UPSTREAM`): for a release wheel this points to the repository's main branch rather than to
  the next release's wheel.

Neither contacts a server; both exit 1 ("refused", `selfupdate.cli`).

## Other observations

- `scripts/build_dist.py --rev REV` refuses to run in a git worktree ("this folder is not a git checkout"):
  `build_dist.py:76` tests `os.path.isdir(ROOT/.git)`, and a worktree's `.git` is a file. The packages here were built
  from a plain clone at the same commit.
- `celeris-web` started in the background of a non-interactive shell ignores SIGINT (the shell's rule for background
  jobs); SIGTERM stops it ("The dashboard was stopped").

## After the fix

Both failures had one cause: float64 sums on the MPS device, which has no float64. `engine._wls3` and the phases of
`Classifier2D.noise_null` now run those sums on the CPU and return the result to the device. On the same Mac, with the
fixed code (commit 886c0bc73): tests/test_engine.py, test_abinitio.py and test_api.py 36 passed (355 s); test_class2d_null.py,
test_aniso_null.py and test_class2d_repro.py 36 passed (19 s); `_wls3` on MPS returned the CPU result bit for bit
(largest difference 0.0 on 4 x 500 random rows).
