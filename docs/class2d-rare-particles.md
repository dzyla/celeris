# Rare-particle classification

Enable **Preserve rare particles** in the Class2D job's Classification settings, or pass
`Class2DSettings(preserve_rare=True)` / `Session.classify(..., preserve_rare=True)`.
The MCP `classify_job` tool accepts the same option. The standalone CLI accepts
`--param preserve_rare=true`.

This is a targeted minority-discovery profile. It is optional because improvements in rare-class recovery
do not establish an improvement for every sample. Evaluate the resulting selection in 3D.

## What the option changes

Every item below acts only with **Preserve rare particles** on. With it off, the option has no effect: on a synthetic
stack (1,500 images, 8 classes, 8 iterations, hard and soft pose, with and without fitted particle amplitudes) the
class and angle of every particle were identical to those of the engine without the option, and the class images
differed by 3 x 10^-8 (hard pose) and 3 x 10^-6 (soft pose), the same as two repeated runs.

- A small class gets three consecutive small visits before it can be replaced. Its own opposite-half
  references must beat matched phase-randomized images by a robust lower estimate of at least 10 nats,
  and retain a median class probability of at least 0.5 against competing references. At least 16 sampled
  members and four in each half are required. Checks are refreshed every five iterations. A check that fails
  (for example for lack of memory) keeps the small classes and is tried again after that interval, not at every
  iteration; while particles are still loading, small classes are kept and no check runs.
- Hard-pose local refinement covers at least two candidates, expanding toward 99% coarse posterior mass
  up to four. Remaining classes retain their posterior contributions at their coarse poses. The same
  posterior drives reconstruction, noise, populations, and stored particle scores. Negligible tails below
  1e-7 are removed and the posterior is normalized once. A run with fitted particle amplitudes uses the global
  search only.
- Supported rare classes that remain unstable can request at most two extra automatic full passes;
  global convergence alone can conceal instability in a small population.
- Automatic selection uses an absolute minimum support of 20 particles instead of 0.2 % of the stack, so
  increasing unrelated populations does not make a supported class ineligible. Smaller classes receive explicit
  review reasons.
- The final noise diagnostic samples by class and parity, then fills the remainder uniformly. Per-class
  sample counts and robust signal summaries are retained, and aggregate diagnostics restore population
  shares with sampling weights.
- Class2D jobs save survival decisions in `rare_class_survival.json`.

The matched-null check remains conditional on classes and poses discovered with shared references. Its robust
lower estimate is not a gold-standard confidence interval, p-value, or a substitute for downstream validation.

## Benchmark

`scripts/class2d_rare_benchmark.py` compares complete engines using identical images, preprocessing settings,
and seeds, alternating run order. It reports rare recall at a specified purity, worst-class recall,
contamination, runtime, live GPU allocation, full parameters, and survival decisions.

Primary simulation: 12,000 randomly rotated and shifted images of three asymmetric shapes, populations
5,970/5,970/60, box 64 at 4 Å/px, Gaussian noise SD 1.2 on common shapes and 0.6 on the rare shape, no CTF,
20 classes, 20 iterations and three final full passes. Seeds 0/1/2 ran on an RTX 5080. Timing includes
initialization and survival checks, excludes loading and final noise diagnostics.

| Metric | Option off | Preserve rare particles |
| --- | ---: | ---: |
| Hard-pose starts recovering all 60 rare particles at >=90% purity | 0/3 | 3/3 |
| Soft-pose starts recovering all 60 rare particles at >=90% purity | 1/3 | 3/3 |
| Hard-pose median seconds | 4.82 | 11.11 |
| Soft-pose median seconds | 6.84 | 7.87 |

All recovered rare classes with the option on had 100% purity. These simple shapes demonstrate discovery
and survival in this controlled case; they do not establish sensitivity on arbitrary real rare views.
GPU accumulation can affect later assignments, so do not expect bitwise-identical repeats.

The runs were a primary simulation, a real-particle check (anonymous case `case_01`), a colored-noise-only control
and a CTF stress case; each run records its parameters, seeds, per-run histories, per-class results and survival
decisions.

The colored-noise-only control (6,000 images, 12 classes, both pose modes) protected no classes. Maximum
per-class median null gains were 7.47 and 6.88 nats, below the 10-nat signal threshold. In the additional
12,000-image stress case with variable astigmatic CTFs, colored noise, and the same pre-CTF signal/noise
amplitudes, neither engine separated even the common shapes: overall purity was about 51%, with zero rare
recall in both pose modes. CTF attenuation lowered the usable SNR substantially. This is a documented failure
case, not evidence of recovery under realistic CTF/noise conditions.

To reproduce, give the benchmark a saved copy of `celeris/engine.py` without the option as the comparison engine:

```bash
git show BASELINE_COMMIT:celeris/engine.py > /tmp/engine-before.py
CELERIS_DEVICE=cuda PYTHONPATH=. python scripts/class2d_rare_benchmark.py \
  --baseline-engine /tmp/engine-before.py --fractions .005 --seeds 0 1 2 --out /tmp/rare.json
```

The harness also supports `--ctf`, `--coloured`, `--similar`, `--noise-only`, and `--null`. Vary fractions
and absolute counts independently; absence of a reproducible class is not evidence that its particles are junk.

## Limitations

Rare states that differ only subtly in structure, classes found in only one of several independent starts, and
rare views under low SNR with realistic CTFs (the failure case above) are not reliably recovered. Per-class
alignment limits and comparisons on blinded real mixtures have not been made.
