# Density modification vs Phenix resolve_cryo_em: why the gap, what changed, held-out test (2026-11-30)

Records:
- `denmod-ml-gap.json`: development arms, scored by `scripts/denmod_gap.py`.
- `e6-denmod-revised.json`: the E6 protocol with the revised defaults.
- `e8-denmod-heldout-protocol.json`: the pre-registration, written before any held-out download.
- `e8-denmod-heldout.json`: the held-out results.
- `denmod-ml-review.json`: selection optimism on phantoms, post-review sensitivity, GPU memory.
- `denmod-ml-extrapolate-dev.json` and `e6-denmod-extrapolate.json`: the research setting
  extrapolate, development entries only.

Reference: Terwilliger et al. 2020, Nat Methods 17:923, doi 10.1038/s41592-020-0914-9 (Crossref-checked). Only the
paper and the run logs of our own resolve_cryo_em runs were read, no Phenix source.

## 1. Gap decomposition (E6 entries, M1 = map-model FSC against the X-ray model, band res .. res - 0.6 A)

| | aldolase | AcrB | haemoglobin | GroEL | catalase (suppl.) |
|---|---|---|---|---|---|
| input | 0.339 | 0.389 | 0.135 | 0.138 | 0.324 |
| Celeris before | 0.342 | 0.437 | 0.179 | 0.189 | 0.350 |
| Phenix, reported resolution | 0.474 | 0.474 | 0.203 | 0.270 | 0.427 |
| total gap | +0.132 | +0.037 | +0.023 | +0.080 | +0.076 |
| (a) Phenix given our measured resolution | 0.454 | 0.469 | 0.200 | 0.267 | 0.439 |
| (a) share of the gap from the resolution entered | +0.020 | +0.005 | +0.003 | +0.002 | -0.012 |
| (a) Phenix with dm_resolution = our resolution | 0.072 | 0.043 | 0.036 | 0.052 | 0.079 |
| (a) Celeris with reach 0.8 only (self prior) | +0.001 | +0.008 | +0.014 | +0.016 | 0.000 |
| (b) Phenix on one amplitude profile | 0.473 | 0.476 | 0.202 | 0.268 | 0.424 |
| (c) library prior only (0.8 x res, 2.5 A envelope) | 0.475 | 0.443 | 0.186 | 0.208 | 0.339 |
| (c) adaptive statistics only | 0.342 | 0.439 | 0.182 | 0.221 | 0.350 |
| Celeris now (defaults) | 0.499 | 0.444 | 0.201 | 0.258 | 0.427 |

How to read the rows:
- **(a) Resolution entered.** Phenix sets its working resolution by Eq. 10 of the paper, about 0.8 x the resolution
  given. Given the reported resolution it modifies the band's shells. Given our measured, coarser resolution it loses
  only 0.002-0.020. Truncated at our resolution it scores about 0.05 in the band, because it keeps no Fourier terms
  past that point.
- **(b) Amplitude and sharpening.** One amplitude profile moves Phenix's M1 by -0.003 to +0.002: M1 is per-shell
  amplitude-invariant. For Q, the aldolase Q difference is sharpening (amplitude-matched Q 0.502 vs 0.502). The
  haemoglobin and GroEL Q differences are content.
- **(c) The algorithm.** Our self-fitted protein mixture collapses to near-delta components: aldolase component sd
  3.6e-6 at a spacing of about 0.004. The cause is that the heteroscedastic noise (sp / local scale) is overstated
  where the local scale is floored. The posterior mean then posterizes the map:
  - the modified half correlates less with the model than its input from 3.5 A on (3.24 A: 0.44 vs 0.49);
  - it correlates negatively past 2.7 A (-0.1 to -0.2);
  - the combination keeps the input, and FSC_cv was worse than the input (3.30 vs 3.24 A).
- **(c) Combination windows.** A fixed window of +-2 shells discards the modified map where one shell's signal is
  a small part of its noise. On GroEL, from 2.6 to 2.3 A, the modified half correlates 0.13-0.15 with the model, the
  input 0.05, and its weight was about 0.

## 2. What was built (celeris/denmod.py; job defaults; ref_denmod unchanged)

- **prior auto.**
  - Candidates: library_prior at 0.8 and 0.65 x res, and the self fit, chosen per map by `selection_score`. The
    score is the mean over res .. res - 0.6 A of the FSC between each modified half and the other untouched half; no
    model is used.
  - The library is the model-map histograms of 12 public X-ray proteins (`scripts/denmod_histograms.py`,
    `restraint_data/denmod_histograms.npz`), standardised and placed on the self fit's mean / sd.
  - On aldolase, library 0.499 against self 0.342. On the 2.2 A map EMD-66565 the self fit wins, 0.149 against
    0.075, and the score picks it.
- **adaptive_stats.** Windows widen until the signal power is 3 SE above 0.
- **reach_ratio 0.8.** The prior's input continues past the FSC end, weighted by the FSC's fitted exponential tail.
- **final_filter match_input + extend.** Each shell gets the input map's own amplitude, and the cv filter is used past
  the input's resolution. For the Q-score this changes content, not sharpening.
- **Research settings, neutral or worse (off):**
  - cycles 2 / 3: aldolase 0.498 -> 0.482 -> 0.462;
  - target_gain 1.2 / 1.5;
  - a model per region at its local resolution (target_local): within +-0.004 of one model;
  - a model per band (band_levels): within +-0.005;
  - local_scale_a 4 / 6: one entry down each;
  - protein_extend_a 3: the phantom's atom FSC 0.869 -> 0.754.
- **Time on an RTX 5090.**

  | box | ref_denmod hook | library, one candidate | job default (3 candidates) |
  |---|---|---|---|
  | 128 | 0.14 s | 0.17 s | 0.58 s |
  | 200 | 0.46 s | 0.51 s | 1.74 s |
  | 300 | 1.64 s | 1.78 s | 6.34 s |

  Phenix took 9 s to 11 min on one core.

## 3. Development entries (15), M1 and Q against the input map

| entry | res | input | before | now | Phenix | dQ before | dQ now | dQ Phenix |
|---|---|---|---|---|---|---|---|---|
| e6_01 aldolase | 3.24 | 0.339 | 0.342 | 0.499 | 0.474 | -0.001 | +0.006 | +0.015 |
| e6_03 AcrB | 4.04 | 0.389 | 0.437 | 0.444 | 0.474 | +0.010 | +0.003 | +0.007 |
| e6_04 haemoglobin | 4.01 | 0.135 | 0.179 | 0.201 | 0.203 | -0.015 | -0.011 | -0.013 |
| r1 GroEL | 3.15 | 0.138 | 0.189 | 0.258 | 0.270 | +0.001 | -0.001 | -0.002 |
| e6_02 catalase | 3.58 | 0.324 | 0.350 | 0.427 | 0.427 | +0.001 | +0.011 | +0.011 |
| EMD-42593 | 2.17 | 0.071 | 0.251 | 0.310 | 0.224 | +0.009 | +0.010 | +0.002 |
| EMD-66565 | 2.24 | 0.029 | 0.141 | 0.149 | 0.121 | -0.009 | +0.002 | +0.000 |
| EMD-45780 | 3.25 | 0.262 | 0.418 | 0.455 | 0.416 | +0.002 | +0.002 | -0.000 |
| EMD-43827 | 3.68 | 0.192 | 0.181 | 0.298 | 0.335 | +0.006 | +0.001 | -0.005 |
| EMD-47879 | 3.21 | 0.207 | 0.223 | 0.351 | 0.199 | +0.001 | -0.002 | -0.022 |
| EMD-64756 | 3.86 | 0.277 | 0.308 | 0.376 | 0.337 | -0.010 | -0.004 | -0.010 |
| EMD-53561 | 3.93 | 0.250 | 0.280 | 0.296 | 0.359 | -0.009 | +0.001 | -0.010 |
| EMD-73503 | 4.82 | 0.290 | 0.292 | 0.309 | 0.381 | +0.008 | -0.001 | -0.002 |
| EMD-55132 | 4.12 | 0.249 | 0.309 | 0.315 | 0.298 | -0.001 | -0.001 | -0.020 |
| CB1-Gi | 3.81 | 0.319 | 0.379 | 0.428 | 0.460 | +0.004 | -0.000 | -0.027 |

E6 M2 flags, current -> revised (mean dQ against the input map; share of residues losing more than 0.05):
- aldolase: -0.0005 / 2.5 % -> +0.0062 / 4.1 %.
- AcrB: +0.0100 / 5.6 % ("improved") -> +0.0027 / 10.5 % ("no change", **local-loss flag new**).
  - Cause: the extended final filter, Sharpen's FSC_cv filter from 4.04 to 3.58 A.
  - Without the extension (final_filter match_input only) it is 6 %, but the mean dQ is -0.0097.
  - Under the pre-registered E6 rules the flag is reported, not a regression: the entry is "improved without
    regression" on M1 / M2 / M3. The old code carried the same flag on GroEL and haemoglobin.
  - It is a local Q loss on about 10 % of AcrB's residues that the current DensityModify did not have. Whether
    that blocks the default is our decision.
- haemoglobin: -0.0150 / 27.0 % (regression, flag) -> -0.0113 / 15.4 % (still a **regression** at -0.0113, flag).
- GroEL: +0.0012 / 12.3 % (flag) -> -0.0006 / 14.0 % (flag; the local loss rose).
- catalase: +0.0006 / 0 % -> +0.0111 / 1.5 % (improved).
- Held-out entries: no flag; the share losing more than 0.05 is at most 6 %.

The automatic choice picked the self-fitted prior wrongly on two development maps, where the library was better
against the model: EMD-53561 (0.296 against 0.316) and EMD-55132 (0.315 against 0.339). Its mean loss against the
best candidate over the 15 is 0.004.

Comparison with the earlier DensityModify ("before") on these 15 entries:
- M1 is at or above it on all 15, improved by >= 0.01 on 13 of them.
- Q is within +-0.011 of it on all 15.
- Haemoglobin Q is -0.011 against the input map. It was -0.015 before; Phenix gives -0.013.
- E6 M3 (data omit) with the revised defaults: no hallucination flag on any entry. The excess over the input omit
  composite is +0.012 / -0.118 / -0.025 / +0.024 / -0.004, against a limit of 0.05.

Against Phenix on the same 15:
- ahead (>= +0.01) on 7;
- level on 2;
- behind on 6: AcrB, GroEL, EMD-43827 (box 160), EMD-53561 (receptor in a micelle), EMD-73503 (4.8 A) and CB1-Gi.
  All but GroEL are coarser than 3.6 A.

The EMDB entries' models are not independent of their half maps, and the E6 entries were used for development.

## 4. Held-out (E8, pre-registered before any download; method frozen at 5fdf1a1b)

Each X-ray model was docked into the input map only. M1 is scored over res .. res - 0.6 A. "Current" is main's
DensityModify; "revised" is this branch. Q is the mean per-residue Q of the delivered map minus the input map's.

| case | entry, X-ray | res | input | current | revised | Phenix | rev - cur | rev - Phenix | dQ rev / cur / Phenix | M3 excess | entry (pre-registered) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e8_01 | SHMT2 EMD-18436, 8AQL | 3.04 | 0.183 | 0.249 | 0.252 | 0.320 | +0.003 no change | -0.068 behind | -0.001 / +0.001 / -0.000 | +0.010 | improved without regression |
| e8_03 | alpha-hemolysin EMD-67646, 7AHL | 3.90 | 0.299 | 0.279 | 0.365 | 0.421 | +0.086 improved | -0.057 behind | +0.005 / -0.001 / +0.011 | -0.042 | improved without regression |
| e8_r3 | CTP synthase EMD-42611, 4ZDJ | 4.05 | 0.270 | 0.330 | 0.329 | 0.379 | -0.001 no change | -0.050 behind | -0.006 / -0.010 / +0.004 | -0.161 | improved without regression |
| e8_r4 | GAPDH EMD-27579, 6YND | 3.30 | 0.225 | 0.336 | 0.360 | 0.350 | +0.024 improved | +0.0098 level | -0.003 / -0.003 / +0.004 | +0.034 | improved without regression |

Supplementary entries, excluded by the pre-registered rule (masked halves, solvent sd 0.07-0.19 x the sd inside the
mask), M1 input / current / revised / Phenix:
- G6PD EMD-26425: 0.083 / 0.106 / 0.109 / 0.121;
- GlpF EMD-39061: 0.236 / 0.275 / 0.274 / 0.299;
- TGR EMD-15084: 0.175 / 0.207 / 0.214 / 0.278;
- GSNOR EMD-34282: 0.120 / 0.160 / 0.171 / 0.247.
On these four the revised Q is within -0.004..+0.002 of the input.

Deviations:
- G6PD and GlpF (the picks) and the first two reserves were excluded as masked by the pre-registered rule. The third
  and fourth reserves replaced them, so all four pre-registered reserves were used.
- SHMT2's docking scale was 1.030, the edge of the search range.
- "Current" was not run from main's code. It was emulated: the frozen branch with main's defaults passed as
  settings (prior self, adaptive_stats off, reach 0, final_filter cv, protein_extend_a 1). With those settings the
  branch takes main's code path, but it was not run from main itself. On the E6 entries the same emulation reproduced
  the original E6 numbers exactly.
- The protocol's preparation text was reworded after it was committed (5fdf1a1b), so that the repository's path check
  passes ("scripts/denmod_independent.py prepare" became "the denmod_independent prepare stage"). Wording only.

Sensitivity run after later corrections (MPS-safe dtypes, the kx = 0 half weights in the adaptive windows' z-test,
library histograms fitted on the CPU), M1 / M2 only:
- held-out M1: 0.2521 / 0.3646 / 0.3291 / 0.3604, against 0.2520 / 0.3646 / 0.3291 / 0.3603 frozen;
- development: M1 within 0.0004 and Q within 0.0008 of the frozen code on the 15 entries (haemoglobin M1 0.2004,
  catalase 0.4277).

Verdict (our decision rule):
- Against the current DensityModify, the revised one is at or above it on every held-out entry: +0.003, +0.086,
  -0.001 and +0.024. The -0.001 and +0.003 are inside the pre-registered 0.01 margin.
- No entry loses Q against the input map by 0.01 or more; the largest loss is -0.006.
- No M3 flag; the largest excess is +0.034 against the 0.05 limit.
- All four primary entries are "improved without regression".
- **Phenix resolve_cryo_em is ahead on three of the four (by 0.050 to 0.068). On GAPDH the two are level: +0.0098,
  inside the 0.01 margin.** No claim against Phenix is made.

Where the remaining gap sits:
- The per-shell curves (SHMT2, AcrB and GroEL) show the revised map at or above Phenix down to about res - 0.4 A.
- Past that, our combination keeps the input. The other half's signal there is too weak to verify the modified map,
  although on GroEL that map correlates 0.15-0.19 with the X-ray model from 2.6 to 2.2 A.
- Phenix keeps those terms on an error model carried over from lower shells.
- An estimator for those shells (the `extrapolate` setting, research, off) is in development on the development
  entries. Any claim needs a fresh pre-registered set.

## 5. Past the verifiable shells: extrapolate (research, off; development entries only)

`extrapolated_weights` handles the shells where the input FSC is no longer 3 standard errors above 0.
- It models R = rho_D / rho_A = FSC(D_i, A_j) / FSC(A_i, A_j) over the falling, still verifiable shells as
  log R = a + b (s^2 - s_v^2), by weighted least squares.
- It takes R one standard error below that fit.
- The modified map's share is phi = R^2 / (1 + R^2), scaled to the measured share at the last verifiable shell and
  capped at 0.95. The signal scale is carried over from the last verifiable shells.
- It applies in the protein region, up to 0.7 x the resolution.

M1 on the 15 development entries, with the revised defaults and then with extrapolate on (record
`denmod-ml-extrapolate-dev.json`):

| entry | revised | + extrapolate |
|---|---|---|
| aldolase | 0.499 | 0.503 |
| AcrB | 0.444 | 0.446 |
| haemoglobin | 0.201 | 0.201 |
| GroEL | 0.258 | 0.269 |
| catalase | 0.427 | 0.444 |
| EMD-42593 | 0.310 | 0.376 |
| EMD-66565 | 0.149 | 0.171 |
| EMD-45780 | 0.455 | 0.467 |
| EMD-43827 | 0.298 | 0.297 |
| EMD-47879 | 0.351 | 0.359 |
| EMD-64756 | 0.376 | 0.376 |
| EMD-53561 | 0.296 | 0.296 |
| EMD-73503 | 0.309 | 0.309 |
| EMD-55132 | 0.315 | 0.315 |
| CB1-Gi | 0.428 | 0.444 |

z = 2 instead of 1 changes these by at most 0.002.

Phase-randomised controls (both halves random past their resolution, so the band holds only prediction from the
lower shells), band M1 for the input / revised / + extrapolate:

| entry | input | revised | + extrapolate |
|---|---|---|---|
| aldolase | 0.105 | 0.350 | 0.389 |
| AcrB | 0.146 | 0.191 | 0.316 |
| haemoglobin | 0.098 | 0.157 | 0.164 |
| GroEL | 0.043 | 0.052 | 0.189 |

What the controls show:
- The predicted terms correlate positively with the independent X-ray model.
- The cross-validated FSC never moves past the randomisation edge: 3.298 / 4.038 / 4.011 / 3.146 A.
- The delivered map's final filter still cuts at the FSC_cv crossing, so the extrapolated shells appear only in
  `map_unsharpened.mrc`.

E6 protocol with extrapolate on (record `e6-denmod-extrapolate.json`):

| entry | M1 | Phenix | dQ | M3 excess |
|---|---|---|---|---|
| aldolase | 0.503 | 0.474 | +0.006 | +0.013 |
| catalase | 0.444 | 0.427 | +0.010 | -0.118 |
| AcrB | 0.446 | 0.474 | +0.003 | -0.020 |
| haemoglobin | 0.201 | 0.203 | -0.011 | +0.024 |
| GroEL | 0.269 | 0.270 | -0.001 | -0.004 |

No hallucination flag on any entry (limit 0.05). These are development data only. Before extrapolate can become a
default it needs a fresh pre-registered set, and the final map's filter past the cross-validated crossing needs a
modelled estimate as well.

## 6. Pre-registered follow-ups (protocol `denmod-ml-filter-and-inloop-protocol.json`; record `denmod-ml-filter-inloop.json`)

**Final filter default** (19 entries: 15 development + 4 held-out).
- M1 is the same for both variants.
- Q regression: one entry with either variant (haemoglobin −0.011).
- Local-loss share above 10 %: 4 entries with the extension (AcrB, haemoglobin, GroEL, CB1), 1 without (haemoglobin).
- Mean dQ: +0.0006 with the extension, −0.0023 without.
- By the rule the default is **not extended** (`final_filter_extend` off). Both stay available as a setting.

**Library prior inside Refine3D** (ref_denmod; guard cases from identical starts; map-model FSC of the refined map):

| case | metric | A: hook as now | B: library, one candidate | B − A |
|---|---|---|---|---|
| beta-gal | mm 3.5–2.8 | 0.5363 | 0.5361 | −0.0002 |
| HCN1 | mm 4.5–3.6 | 0.6936 | 0.6892 | −0.0044 |
| CB1 | mm 4.5–3.6 | 0.6243 | 0.6322 | +0.0079 |

- Half-map resolutions are the same in both arms: 3.01 / 3.74 / 3.75 Å.
- The hook took 1.4–2.3 s per iteration in both arms.
- The first CB1 arm-A run was replaced by a clean rerun: another program took the GPU's memory mid-run.
- By the rule (no loss beyond 0.004), ref_denmod keeps REFERENCE_SETTINGS.
- Correction: REFERENCE_SETTINGS did not pin `extrapolate`, so from the moment the job default became
  on (ac341dbb) the hook extrapolated too. Arm A ran on a copy synced before that (beta-gal, HCN1 at 14:01); for the
  CB1 rerun (14:14) the copy's revision is not recorded. REFERENCE_SETTINGS now pins every option added since main
  off (tests/test_denmod_ml.py compares it field by field with main's settings). The hook is not bit-identical to
  main's: the code around it changed, about 2e-7 relative on the phantom.
- Arm A rerun twice with main's own code (origin/main 4c098663, same projects and GPU):

| case | A, main's code, run 1 | run 2 | B − mean(A main) |
|---|---|---|---|
| beta-gal | 0.5363 | 0.5363 | −0.0002 |
| HCN1 | 0.6920 | 0.6941 | −0.0039 |
| CB1 | 0.6250 | 0.6277 | +0.0059 |

  The two runs of the same code differ by up to 0.0027 (GPU nondeterminism); the CB1 rerun above (0.6243) is within
  that. The verdict is unchanged: the library prior is not adopted in the hook, the hook is main's.

**Standalone DensityModify on the refinement's half maps against the refinement's own final map**, map-model FSC over
the guard band (the refinement's map / its sharpened map → DensityModify), and Q (sharpened → DensityModify):

| case | refinement map | refinement sharpened | DensityModify | Q sharpened | Q DensityModify |
|---|---|---|---|---|---|
| beta-gal (A) | 0.536 | 0.443 | 0.635 | 0.420 | 0.427 |
| HCN1 (A) | 0.686 | 0.660 | 0.711 | 0.401 | 0.395 |
| CB1 (A) | 0.624 | 0.599 | 0.667 | 0.424 | 0.421 |
| beta-gal (B) | 0.535 | 0.443 | 0.634 | 0.420 | 0.427 |
| HCN1 (B) | 0.681 | 0.654 | 0.692 | 0.397 | 0.389 |
| CB1 (B) | 0.632 | 0.608 | 0.664 | 0.424 | 0.419 |

The DensityModify column above ran with the final filter extended (the duplicated field); M1 is the
same with the corrected defaults, Q of the delivered map is beta-gal 0.424, HCN1 0.392, CB1 0.421 (A arms; record
`part3_standalone_vs_refine.review2_new_defaults`). Those runs did not extrapolate (M1 identical to the rerun).

**Gap ideas on the development entries** (M1 against the library defaults):
- **Extrapolate:** 0 to +0.065, never below −0.002.
  - With its modelled filter, the delivered map's Q fell on 4 entries (EMD-73503 −0.087), so the filter is off.
  - Without the filter, Q is unchanged: extrapolate was turned **on**, its filter **off**.
  - Correction: turning extrapolate on was a development decision. It was not pre-registered, although the
    title of commit ac341dbb says so. It is off again since section 8.
- **Anisotropy removed before the prior:** −0.10 to +0.01. Off.
- **Protein mass from the model:** −0.079 to +0.039. An optional setting, off.
- **Boxing to the mask plus 5 or 10 Å:** −0.015 to +0.025. Off.
- On the coarse maps that Phenix leads (EMD-43827, EMD-73503), its gain begins at 6–5 Å, where these maps still
  hold signal. None of the tested options moves those shells.

## 7. E9 held-out (pre-registered, `e9-denmod-heldout-protocol.json`; record `e9-denmod-heldout.json`)

The branch defaults (extrapolate on, final filter not extended) were frozen at 1e5c82c3.

Three of the five entries were excluded by the pre-registered docked-fit rule (fit below 0.3):
- WzmWzt: 0.230;
- the NhaA dimer: 0.001 (the monomeric X-ray model did not dock);
- the reserve NhaA–Fv: 0.157.

Two primary entries remain.

| entry | res | input | main | previous | branch | Phenix | branch, amplitude-matched | Phenix, amplitude-matched | dQ branch | M3 excess |
|---|---|---|---|---|---|---|---|---|---|---|
| TRAP 12-mer, EMD-44468 (3ZZL) | 3.85 | 0.275 | 0.310 | 0.356 | 0.363 | 0.411 | 0.388 | 0.415 | +0.005 | −0.064 |
| Dps2, EMD-35069 (2Z90) | 3.94 | 0.164 | 0.168 | 0.173 | 0.173 | 0.223 | 0.187 | 0.219 | +0.003 | −0.002 |

**Correction.** The "branch" arm above ran with the final filter extended: `final_filter_extend` was
declared twice in DensityModifySettings and the second declaration (on) won. M1 is unaffected (the filter acts after
it); Q and amplitude-matched rows are not. Rerun on the fixed code (record keys `records_rerun`, `gap_rerun_old`,
`gap_rerun_new`):

| entry | arm | M1 raw | M1 amplitude-matched | Q (input) | dQ | residues losing > 0.05 | M3 excess |
|---|---|---|---|---|---|---|---|
| TRAP | previous (extrapolate off, filter extended) | 0.356 | 0.397 | 0.3913 (0.3861) | +0.005 | 5.9 % | – |
| TRAP | 1e5c82c3 as frozen (extrapolate on, not extended) | 0.363 | 0.388 | 0.3829 | −0.003 | 2.0 % | −0.064 |
| TRAP | new defaults (extrapolate off, not extended) | 0.356 | 0.397 | 0.3828 | −0.003 | 2.0 % | −0.064 |
| TRAP | Phenix | 0.411 | 0.415 | 0.3865 | +0.000 | 21.9 % | – |
| Dps2 | previous | 0.173 | 0.187 | 0.3823 (0.3796) | +0.003 | 0.6 % | – |
| Dps2 | 1e5c82c3 as frozen | 0.173 | 0.187 | 0.3824 | +0.003 | 0.6 % | −0.002 |
| Dps2 | new defaults | 0.173 | 0.187 | 0.3823 | +0.003 | 0.6 % | −0.003 |
| Dps2 | Phenix | 0.223 | 0.219 | 0.3839 | +0.004 | 9.7 % | – |

- The frozen defaults' TRAP Q is −0.003 against the input, not +0.005: the unextended filter costs Q here as on the
  development entries (aldolase −0.010, AcrB −0.012, catalase −0.011 against extended). It is not a regression by the
  rule (−0.01), and the local-loss share falls (5.9 → 2.0 %).
- Against Phenix: −0.055 and −0.050 raw for the new defaults (Dps2 −0.049 for the frozen ones, not −0.050);
  amplitude-matched −0.018 and −0.032.
- The pre-registered merge rule holds for the frozen and for the new defaults on both entries: M1 at or above the
  previous revision and main, no Q regression beyond −0.01 (main's TRAP Q is −0.016), no M3 flag.
- With extrapolate the TRAP raw M1 rose by 0.008 and the amplitude-matched fell by 0.009 (previous 0.397 against
  0.388): see section 8.

The three excluded entries (supplementary) have fits too low for their map-model FSC to mean anything.

## 8. Extrapolate off by default; its start corrected (record `denmod-ml-extrapolate-amp.json`)

- Amplitude-matched M1 on the 15 development entries, extrapolate on (old start) against off: −0.007 catalase,
  −0.003 EMD-43827, +0.063 / +0.022 / +0.011 on EMD-42593 / EMD-66565 / EMD-45780, within ±0.003 elsewhere. With
  E9 TRAP (raw +0.008, amplitude-matched −0.009) the gain is partly amplitude, not content: **off by default**.
- FSC_cv coarsening (CB1 3.347 → 3.393 Å): the model replaced accepted measured weights at the crossing shell
  (k_v = 74 = the crossing). Now the model starts at the first shell from the input FSC's end that combine rejected:
  CB1 back to 3.347 Å (k_v 87). EMD-43827 stays 3.507 → 3.563 Å with either start: k_v is 3.25 Å, finer than the
  crossing; FSC_cv there is 0.144 against 0.141, the mask spreading the modelled shells one shell inward.
- New start against off (development): raw M1 +0.056 EMD-42593, +0.018 EMD-66565, +0.008 EMD-47879, +0.006 CB1,
  +0.003 catalase, ≤ +0.0002 elsewhere; amplitude-matched never below −0.0002; Q unchanged. Post hoc on E9 (not a
  held-out claim): TRAP raw 0.364, amplitude-matched 0.402 against 0.356 / 0.397 off; Dps2 unchanged.
- A candidate for a fresh pre-registered held-out set; off until then.

## 9. Coarse-map hypothesis: noise temperature, histogram matching (development only; code not committed; record `denmod-ml-temperature.json`)

- Noise temperature T (posterior noise variance x T), on the review-2 defaults, M1 raw / amplitude-matched against
  T = 1: T = 2 gains on 13 of 15 entries (e.g. aldolase +0.013, haemoglobin +0.017, GroEL +0.030, catalase +0.021,
  EMD-43827 +0.022 / +0.025), but EMD-66565 −0.059 and EMD-73503 −0.013 / −0.014; Q falls by up to 0.006
  (EMD-55132), the share of residues losing > 0.05 rises on 11 entries (EMD-53561 3.0 → 6.9 %). T = 1.5 and 3 are mixed the same way. EMD-66565 moved the other way
  on the extrapolating defaults (+0.18): the effect is not stable.
- Histogram matching to the library target: worse globally (AcrB 0.446 → 0.392), neutral restricted to coarse bands.
- Not uniform: nothing adopted. Before any held-out test: why EMD-66565 / EMD-73503 lose, M3 and phase-randomised
  controls for T = 2.
- Temperature as an auto candidate (library 0.8 / 0.65 / self at T = 1 and 2, chosen by selection_score; self at
  T = 2 never chosen): M1 +0.013 to +0.048 on 12 entries; EMD-73503 and EMD-64756 keep T = 1 (unchanged); EMD-66565
  0.150 → 0.090 (library at T = 2 scores 0.0351 against self at T = 1 0.0348: the statistic cannot separate them).
  Q down on 7 entries by up to 0.006, residues losing > 0.05 up on 10. Not uniform: not adopted.

## 10. E10 held-out (pre-registered, `e10-denmod-heldout-protocol.json`; record `e10-denmod-heldout.json`)

Main's defaults (`current`) against pre-merge main's settings (`pre`) and Phenix resolve_cryo_em, six entries selected
by the pre-registered checks (three candidates excluded: two with masked halves, one binned past the Nyquist rule).
M1 = map-model FSC over res .. res − 0.6 Å against the docked X-ray model; amp = the same with every map on one
amplitude profile; Q of the delivered maps; loss = share of residues losing more than 0.05 in Q.

| case | res | M1 input / current / pre / Phenix | amp input / current / pre / Phenix | Q input / current / pre / Phenix | loss current / pre / Phenix | M3 excess |
|---|---|---|---|---|---|---|
| e10_02 | 3.94 | 0.086 / 0.142 / 0.126 / 0.162 | 0.087 / 0.149 / 0.132 / 0.161 | 0.264 / 0.254 / 0.261 / 0.269 | 7.7 / 3.9 / 17.6 % | −0.043 |
| e10_03 | 4.39 | 0.278 / 0.321 / 0.312 / 0.397 | 0.301 / 0.369 / 0.364 / 0.388 | 0.206 / 0.199 / 0.216 / 0.233 | 12.4 / 16.3 / 21.9 % | −0.187 |
| e10_04 | 4.16 | 0.292 / 0.379 / 0.349 / 0.335 | 0.309 / 0.396 / 0.372 / 0.334 | 0.348 / 0.340 / 0.350 / 0.328 | 11.5 / 13.8 / 27.9 % | 0.000 |
| e10_05 | 4.31 | 0.317 / 0.392 / 0.389 / 0.417 | 0.323 / 0.406 / 0.407 / 0.413 | 0.315 / 0.308 / 0.306 / 0.327 | 12.4 / 13.3 / 19.2 % | −0.043 |
| e10_07 | 3.85 | 0.153 / 0.227 / 0.222 / 0.290 | 0.167 / 0.251 / 0.246 / 0.286 | 0.341 / 0.340 / 0.328 / 0.338 | 5.5 / 20.1 / 22.6 % | +0.043 |
| e10_09 | 3.83 | 0.274 / 0.347 / 0.266 / 0.354 | 0.285 / 0.362 / 0.278 / 0.350 | 0.362 / 0.352 / 0.361 / 0.376 | 6.8 / 1.1 / 19.5 % | −0.047 |

- Against pre-merge main, M1: +0.017, +0.009, +0.030, +0.003, +0.005, +0.082: no regression. By the pre-registered
  rule main's defaults are confirmed: no M1 regression, no M3 flag, dQ against the input −0.0099 (e10_02, 0.0001
  short of the −0.01 regression line) to −0.0011, none at −0.01. The local-loss flag (above 10 %) is raised on
  e10_03 / 04 / 05; the confirmation rule does not include it; pre-merge main and Phenix are higher on all three.
- The uniform-improvement rule is not met on Q: against pre-merge main −0.007 / −0.017 / −0.011 / +0.002 / +0.012 /
  −0.008, lower on four of six. Main's defaults lower Q against the input on all six (−0.001 to −0.010); Phenix raises
  it on four. The development entries showed the same loss from the unextended final filter (aldolase −0.010, AcrB
  −0.012, catalase −0.011); E10 did not test the cause.
- Against Phenix, M1: −0.019, −0.076, +0.044, −0.025, −0.064, −0.006 (behind on four, ahead on one, level on one);
  amplitude-matched −0.012, −0.019, +0.061, −0.007, −0.035, +0.012 (behind on three, ahead on two, level on one).
- tie_fine (secondary, map_unsharpened): M1 +0.006, +0.007, −0.008, 0.000, +0.041, +0.004; Q of map_unsharpened
  +0.001, 0.000, −0.006, 0.000, 0.000, 0.000. Not uniform (e10_04); no adoption.

## 11. Delivered-map Q against the input (development only; record `denmod-qfilter-dev.json`; code not committed)

Target: Q of map.mrc at or above the input map's on all 15 development entries, delivered-map M1 not worse. Entries
with dQ ≥ 0 / worst dQ: current 3 / Hb −0.011; filter extended to the cv crossing 8 / Hb −0.011 (local-loss share
above 10 % on 4); filter cv 7 / EMD-73503 −0.021; local fallback (window 4 Å) 6 / Hb −0.009, delivered M1 6 Å..res
(amplitude-matched) lower on 12 (up to −0.021); local fallback with the extended filter 11 / Hb −0.009, delivered M1
lower on 12 (up to −0.023); input-SNR gate 3 / Hb −0.011 (dQ moves by ≤ 0.002; with the extended filter 9 / Hb
−0.010); rest flattening 3 / AcrB −0.010, not uniform on M1 (map_unsharpened −0.012 .. +0.035; with a mass-sized
protein mask −0.095 .. +0.044). None meets the target: not uniform, nothing adopted.

Where Q is lost (per atom, current defaults, 6 entries): low input-Q atoms on 4 of 6 (lowest tercile AcrB −0.018,
EMD-64756 −0.010, against ~0 in the highest; reversed on EMD-73503), high-B atoms on 3 of 6 (AcrB −0.013 vs −0.005),
side chains on 4 of 6 (EMD-64756 −0.013 while the backbone gains +0.005); burial and distance to the mask edge mixed.
Reading, with the ablation in section 12 (library prior → self raises Q on 9 of 15): the library prior's posterior
shrinks weak density while it improves ordered density; the delivered-map variants above act after that, so they
cannot restore it without losing content.

Phenix where it leads on E10 (post hoc on the held-out entries: their E10 maps and Phenix runs re-read per band, no new
arm, no E10 verdict changes; rows in `denmod-posterior-dev.json`, section 12): e10_03 (micelle) at 10–5 Å;
e10_07 past the resolution (its extension), within 0.010 up to it (amplitude-matched); where it trails (e10_04, every
band) its solvent fraction came from the docked dimer's sequence for a tetramer map (E10 protocol), consistent with
the lower 20–6 Å bands (not tested).

## 12. Inside the modification (development only; record `denmod-posterior-dev.json`; code not committed)

- SNR-adaptive posterior noise (T per voxel from the half's local SNR): weak density shrinking less (tmin 0.25) does not
  raise Q (AcrB −0.011 vs −0.010) and lowers M1 on 12 of 15 (to −0.026; window 8 Å: 11); strong density following the
  prior more (thi 2) raises M1 on 13 of 15 (tmin 1 / 0.25: +0.002 .. +0.032 / +0.006 .. +0.036) with EMD-66565
  −0.022 / −0.037 and Q −0.001 / −0.002 on average (down to −0.003 / −0.004). Uniform lower noise (T 0.75 / 0.5)
  lowers M1 on 14 / 13 of 15 (to −0.088) and moves Q by ≤ 0.005. The 10–5 Å bands (map_unsharpened) move by ≤ 0.009
  (SNR-adaptive) and ≤ 0.012 (uniform). Not uniform: not adopted.
- Ablation: the library prior carries most of the Q cost. Prior self raises delivered-map Q on 9 of 15 (aldolase
  −0.004 → +0.003, AcrB −0.010 → −0.002; at or above the input on 8 against 3; haemoglobin still −0.010, EMD-73503
  −0.004 against −0.001) and lowers M1 on 11 of 15 (aldolase −0.156, EMD-47879 −0.129); reach / adaptive statistics
  off: Q ±0.001.
- Prior blend by local SNR (library where the local SNR is high, self where low): Q within ±0.002 except EMD-73503
  −0.004 .. −0.007; M1 −0.009 .. +0.027. Not uniform: not adopted.
- Phenix per band (E10; post hoc on held-out entries, no new arm, no E10 verdict changes): a 6 Å model mask changes no
  band by more than 0.005 (map and Phenix ≤ 0.001). On e10_03, Phenix on our amplitude profile is still ahead at
  10–5 Å (8–6 Å 0.556 vs 0.488, 6–5 Å 0.589 vs 0.532; our delivered map 0.515 / 0.587), shells where our combination
  keeps the input; e10_07 is within 0.010 up to res and ahead only past it (0.266 vs 0.227 amplitude-matched); e10_04
  Phenix trails at every band. Closing e10_03 needs a combination that takes the modified map where the other half
  cannot confirm it is better - against the cross-validation rule - or a modified map measurably better there.

## 13. Decision

DensityModify stays cross-validated only: no combination that takes the modified map in shells the other half cannot confirm, and no extension past the resolution, accepting that it trails Phenix on maps like e10_03 and e10_07.
