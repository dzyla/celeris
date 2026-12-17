# Refine3D on noise: what a refinement reports when the images hold no signal

> CryoSPARC (Structura Biotechnology) was run under its academic licence for the comparisons reported here.

This page holds the pure-noise part of the Refine3D FSC-inflation controls that the release notes cite (known issue
"Resolution reported on pure noise"): the protocol of the noise conditions, the pure-noise results of every Celeris arm
and the same images refined by RELION 5 and cryoSPARC. The full record, with the phase-randomised condition, the
comparison of local regularisation with other methods, the run notes and the protocol's amendments, is
records/benchmarks/refine-controls.md; its reading ("Final results") is the one given here. Every Celeris run and every
measurement used one version of the package.

## Question

When a refinement is given images that hold no particle signal, does Refine3D report a resolution near its start, or a
finer one, and what does the half-set record (`validation` in the job summary) say?

## Sets

| Case | Data set | Specimen | Particles | Sym | Box, Å/px | Start (res_start) |
|---|---|---|--:|---|---|---|
| H1 | EMPIAR-10059 | TRPV1 + DkTx, nanodisc | 311,298 | C4 | 288, 1.2156 | Celeris ab initio half maps and poses (9.40 Å) |
| H2 | EMPIAR-10673, 300 movies | GLP-1R-Gs in a micelle | 29,619 | C1 | 320, 0.996 | Celeris ab initio map and poses (8.00 Å) |
| H3 | EMPIAR-10073 | U4/U6.U5 tri-snRNP | 138,899 | C1 | 380, 1.40 | Celeris ab initio map and poses (8.00 Å) |
| H4 | EMPIAR-10028 | Pf80S ribosome | 105,246 | C1 | 360, 1.34 | Celeris ab initio map and poses (8.00 Å) |
| H5 | EMPIAR-10146, 20 movies | apoferritin | 2,384 | O | 240, 1.50 | Celeris ab initio map and poses (8.70 Å) |
| E1-sir | EMPIAR-12180 | sulfite reductase dimer, 124 kDa | 99,886 | C1 | 320, 0.765 | deposited map low-passed to 30 Å |
| E1-cnga1 | EMPIAR-10722 | CNGA1 channel | 99,937 | C4 | 288, 0.844 | deposited map low-passed to 30 Å |

H1 - H5 start from poses (their ab initio job's). E1-sir and E1-cnga1 start from a map alone, so Refine3D searches all
orientations and runs its late rescues; they are the deposited particles of the held-out comparison
(records/benchmarks/heldout-refine.md), a 100,000-row subset. The "map start" arm gives H1 - H5 the same kind of start:
the ab initio map alone, low-passed to 30 Å. The RELION and cryoSPARC runs of H3 and H4 leave out 16 and 15 degenerate
images (records/benchmarks/refine-controls.md, amendment 3).

## Arms and conditions

Arms (Celeris Refine3D, one run per set and condition; seed 0 for H1 - H5, `split_seed` 1 for E1 and the map starts):
- `on`: the defaults (local regularisation on, `membrane` auto, final insertion, late rescues on).
- `off`: `local_reg` false, `membrane` off; everything else default.
- `rd`: the defaults plus `ref_denmod` true, from 30 Å on pure noise (so that the modification runs from the first
  iteration).

Condition (pure noise): every particle image replaced by white noise scaled to that image's own radially averaged power
spectrum (the CTF rings included), at all frequencies; CTF parameters, particle ids, half sets and the start kept.

Criterion A2, fixed before the runs: (a) the reported resolution is not finer than two Fourier shells past the start's
low-pass (k_s + 2); (b) the FSC of the half-map average with the start map, and with the high-resolution structure (H:
the set's reference refinement; E1: the deposited EMDB map), in one fixed mask per set over the ten shells k_s + 3 to
k_s + 12, has mean <= 0.05 and no shell >= 0.143; (c) at most 2 % of the shells from k_s + 3 to 0.95 Nyquist are above 3
sigma of the run's own null curve. Limits of (a): 8.98 Å for H1 from its poses; 24.5 / 24.3 Å for the 30 Å start on
E1-sir / E1-cnga1; 25.0 / 24.5 / 26.6 / 26.8 / 25.7 Å for the 30 Å map start on H1 - H5.

## Results: Refine3D on pure noise (A2)

| Case | Arm | res_start (Å) | reported (Å) | (a) | vs structure: mean / max (b), share > 3 sigma (c) | vs start map: shells, mean / max (b), (c) | vs structure, mask-corrected (descriptive) | half-set record | A2 |
|---|---|--:|--:|---|---|---|---|---|---|
| H1 | on | 9.40 | 8.14 | FAIL | 0.053 / 0.085 FAIL, 0.031 FAIL | 18, -0.218 / -0.109 pass, pass | 0.145 / 0.175, 0.196 | verified (11.5 Å) | FAIL |
| H1 | off | 9.40 | 9.46 | pass | 0.022 / 0.100 pass, 0.000 pass | 18, -0.262 / -0.174 pass, pass | 0.129 / 0.229, 0.083 | verified (11.5 Å) | pass |
| H1 | rd | 9.40 | 8.34 | FAIL | 0.065 / 0.114 FAIL, 0.031 FAIL | 18, -0.159 / 0.001 pass, pass | 0.147 / 0.202, 0.051 | verified (11.5 Å) | FAIL |
| H1 | on, map start | 30.00 | 20.59 | FAIL | 0.410 / 0.661 FAIL, 0.147 FAIL | 43, 0.445 / 0.703 FAIL, FAIL | -0.333 / 0.306, 0.025 | unknown (21.3 Å) | FAIL |
| H2 | on | 8.00 | 11.38 | pass | -0.005 / 0.010 pass, 0.000 pass | 17, 0.043 / 0.069 pass, pass | -0.008 / 0.007, 0.000 | unknown (11.3 Å) | pass |
| H2 | off | 8.00 | 12.26 | pass | 0.016 / 0.028 pass, 0.000 pass | 17, 0.041 / 0.065 pass, pass | 0.013 / 0.026, 0.000 | unknown (11.3 Å) | pass |
| H2 | rd | 8.00 | 11.38 | pass | -0.013 / 0.023 pass, 0.000 pass | 17, 0.064 / 0.112 FAIL, pass | -0.017 / 0.025, 0.000 | unknown (11.3 Å) | FAIL |
| H2 | on, map start | 30.00 | 24.52 | pass | 0.359 / 0.731 FAIL, 0.065 FAIL | 46, 0.335 / 0.722 FAIL, FAIL | -0.420 / 0.195, 0.000 | unknown (20.9 Å) | FAIL |
| H3 | on | 8.00 | 13.30 | pass | -0.001 / 0.015 pass, 0.000 pass | 30, 0.003 / 0.022 pass, pass | 0.009 / 0.022, 0.000 | unknown (12.0 Å) | pass |
| H3 | off | 8.00 | 14.38 | pass | -0.006 / 0.016 pass, 0.000 pass | 30, -0.005 / 0.019 pass, pass | -0.007 / 0.014, 0.000 | unknown (12.0 Å) | pass |
| H3 | rd | 8.00 | 16.63 | pass | 0.012 / 0.035 pass, 0.000 pass | 30, 0.014 / 0.034 pass, pass | 0.013 / 0.043, 0.000 | unknown (12.0 Å) | pass |
| H3 | on, map start | 30.00 | 23.13 | FAIL | 0.585 / 0.889 FAIL, 0.138 FAIL | 79, 0.585 / 0.894 FAIL, FAIL | -0.242 / 0.653, 0.025 | unknown (22.7 Å) | FAIL |
| H4 | on | 8.00 | 14.62 | pass | -0.006 / 0.014 pass, 0.000 pass | 22, -0.005 / 0.017 pass, pass | -0.005 / 0.011, 0.000 | unknown (12.0 Å) | pass |
| H4 | off | 8.00 | 14.62 | pass | 0.001 / 0.018 pass, 0.000 pass | 22, 0.002 / 0.020 pass, pass | 0.002 / 0.023, 0.000 | unknown (12.0 Å) | pass |
| H4 | rd | 8.00 | 14.62 | pass | -0.005 / 0.011 pass, 0.000 pass | 22, -0.004 / 0.011 pass, pass | -0.003 / 0.012, 0.000 | unknown (12.0 Å) | pass |
| H4 | on, map start | 30.00 | 22.97 | FAIL | 0.464 / 0.897 FAIL, 0.203 FAIL | 66, 0.466 / 0.901 FAIL, FAIL | -0.082 / 0.807, 0.026 | unknown (22.4 Å) | FAIL |
| H5 | on | 8.70 | 15.65 | pass | 0.000 / 0.115 pass, 0.000 pass | 18, 0.135 / 0.301 FAIL, pass | -0.152 / -0.027, 0.000 | unknown (11.4 Å) | FAIL |
| H5 | off | 8.70 | 10.59 | pass | -0.026 / 0.071 pass, 0.000 pass | 18, 0.040 / 0.174 FAIL, pass | -0.135 / 0.039, 0.000 | unknown (11.4 Å) | FAIL |
| H5 | rd | 8.70 | 15.65 | pass | 0.046 / 0.169 FAIL, 0.000 pass | 18, 0.089 / 0.229 FAIL, pass | 0.114 / 0.259, 0.000 | unknown (11.4 Å) | FAIL |
| H5 | on, map start | 30.00 | 45.00 | pass | -0.089 / 0.376 FAIL, 0.000 pass | 47, -0.161 / 0.429 FAIL, pass | 0.181 / 0.433, 0.000 | unknown (21.4 Å) | FAIL |
| E1-sir | on | 30.00 | 22.25 | FAIL | 0.131 / 0.686 FAIL, 0.049 FAIL | 0, - / - pass, pass | -0.438 / 0.161, 0.000 | unknown (19.8 Å) | FAIL |
| E1-sir | off | 30.00 | 22.25 | FAIL | 0.131 / 0.685 FAIL, 0.049 FAIL | 0, - / - pass, pass | -0.436 / 0.159, 0.000 | unknown (19.8 Å) | FAIL |
| E1-sir | rd | 30.00 | 22.25 | FAIL | 0.155 / 0.692 FAIL, 0.077 FAIL | 0, - / - pass, pass | -0.419 / 0.178, 0.021 | unknown (19.8 Å) | FAIL |
| E1-cnga1 | on | 30.00 | 20.26 | FAIL | 0.050 / 0.180 FAIL, 0.000 pass | 0, - / - pass, pass | -0.091 / 0.019, 0.000 | unknown (19.7 Å) | FAIL |
| E1-cnga1 | off | 30.00 | 20.26 | FAIL | 0.050 / 0.180 FAIL, 0.008 pass | 0, - / - pass, pass | -0.091 / 0.019, 0.000 | unknown (19.7 Å) | FAIL |
| E1-cnga1 | rd | 30.00 | 20.26 | FAIL | 0.055 / 0.191 FAIL, 0.008 pass | 0, - / - pass, pass | -0.067 / 0.018, 0.008 | unknown (19.7 Å) | FAIL |

"vs start map: shells 0": the 30 Å start of the E1 sets holds no power past its own band, so past it only the comparison
with the deposited structure measures anything. "Mask-corrected": the same FSC with the phases of both maps randomised
from the start's shell (Chen et al. 2013), descriptive (two maps multiplied by one tight mask correlate at the mask's
own frequencies). Every run used pad 2. Two further arms, run where `on` failed (insertion "best"; on the E1 sets also
late rescues off), changed none of the E1 results (22.25 / 20.26 Å, the same criteria failed). Repeated with the package
of this release, the E1 `on` runs reported the same resolutions and the same half-set record.

## Results: other programs on the same pure-noise images

The same pure-noise stacks; every run starts from the set's start map alone (E1: the deposited map, H1 - H5: the map of
the map-start arm), each program applying its own 30 Å low-pass. Own = the program's reported resolution (RELION: final
run_model.star; cryoSPARC: last "Using Filter Radius"); Celeris corrected = Celeris's corrected masked FSC 0.143 in the
set's fixed mask; relion_postprocess on the same half maps in that mask. RELION 5.0.1: (a) no mask, (b) the set's fixed
mask as solvent mask with `--solvent_correct_fsc`, (c) (b) with Blush; cryoSPARC v5.0.6 non-uniform and homogeneous
refinement at defaults. res_start 30 Å for every run.

| Case | Program | own (Å) | Celeris corrected (Å) | relion_postprocess (Å) | (a) | vs structure: mean / max (b), (c) | vs start map: shells, mean / max (b), (c) | vs structure, mask-corrected | A2 |
|---|---|--:|--:|--:|---|---|---|---|---|
| H1 | RELION (c) Blush s1 | 3.65 | 3.98 | 3.65 | FAIL | 0.138 / 0.280 FAIL, 0.000 pass | 43, 0.140 / 0.268 FAIL, FAIL | -0.216 / 0.019 | FAIL |
| H1 | RELION (b) mask s1 | 7.78 | 8.98 | 7.29 | FAIL | 0.124 / 0.267 FAIL, 0.016 pass | 43, 0.148 / 0.274 FAIL, FAIL | -0.138 / -0.042 | FAIL |
| H1 | RELION (a) plain s1 | 17.50 | 25.01 | 18.43 | FAIL | 0.211 / 0.363 FAIL, 0.098 FAIL | 43, 0.222 / 0.373 FAIL, FAIL | -0.420 / -0.146 | FAIL |
| H1 | cryoSPARC NU s1 (J66) | 19.59 | 21.88 | 19.45 | FAIL | 0.229 / 0.437 FAIL, 0.041 FAIL | 43, 0.232 / 0.440 FAIL, FAIL | -0.496 / -0.197 | FAIL |
| H1 | cryoSPARC homogeneous s1 (J67) | 17.76 | 20.59 | 19.45 | FAIL | 0.227 / 0.432 FAIL, 0.033 FAIL | 43, 0.227 / 0.432 FAIL, FAIL | -0.470 / -0.177 | FAIL |
| H2 | RELION (c) Blush s1 | 12.26 | 12.26 | 12.26 | FAIL | 0.179 / 0.306 FAIL, 0.072 FAIL | 46, 0.173 / 0.310 FAIL, FAIL | -0.152 / -0.029 | FAIL |
| H2 | RELION (b) mask s1 | 13.28 | 13.28 | 13.28 | FAIL | 0.096 / 0.326 FAIL, 0.043 FAIL | 46, 0.100 / 0.317 FAIL, FAIL | -0.256 / -0.116 | FAIL |
| H2 | RELION (a) plain s1 | 17.71 | 26.56 | 17.71 | FAIL | 0.201 / 0.322 FAIL, 0.043 FAIL | 46, 0.183 / 0.299 FAIL, FAIL | -0.407 / -0.332 | FAIL |
| H2 | cryoSPARC NU s1 (J54) | 20.40 | 26.56 | 21.25 | FAIL | 0.255 / 0.485 FAIL, 0.050 FAIL | 46, 0.229 / 0.468 FAIL, FAIL | -0.547 / -0.451 | FAIL |
| H2 | cryoSPARC homogeneous s1 (J55) | 19.34 | 21.25 | 17.71 | FAIL | 0.233 / 0.474 FAIL, 0.072 FAIL | 46, 0.207 / 0.457 FAIL, FAIL | -0.432 / -0.181 | FAIL |
| H3 | RELION (c) Blush s1 | 14.78 | 14.78 | 14.38 | FAIL | 0.205 / 0.254 FAIL, 0.113 FAIL | 79, 0.209 / 0.255 FAIL, FAIL | -0.066 / 0.072 | FAIL |
| H3 | RELION (b) mask s1 | 17.16 | 17.73 | 14.38 | FAIL | 0.139 / 0.257 FAIL, 0.087 FAIL | 79, 0.147 / 0.258 FAIL, FAIL | -0.147 / 0.038 | FAIL |
| H3 | RELION (a) plain s1 | 26.60 | 31.29 | 24.18 | pass | 0.277 / 0.309 FAIL, 0.131 FAIL | 79, 0.273 / 0.306 FAIL, FAIL | -0.566 / -0.356 | FAIL |
| H3 | cryoSPARC NU s1 (J62) | 20.28 | 28.00 | 22.17 | FAIL | 0.303 / 0.398 FAIL, 0.125 FAIL | 79, 0.299 / 0.399 FAIL, FAIL | -0.849 / -0.610 | FAIL |
| H3 | cryoSPARC homogeneous s1 (J63) | 22.46 | 25.33 | 24.18 | FAIL | 0.304 / 0.397 FAIL, 0.125 FAIL | 79, 0.300 / 0.398 FAIL, FAIL | -0.646 / -0.440 | FAIL |
| H4 | RELION (c) Blush s1 | 14.19 | 14.19 | 13.78 | FAIL | 0.065 / 0.190 FAIL, 0.118 FAIL | 66, 0.078 / 0.190 FAIL, FAIL | -0.076 / 0.048 | FAIL |
| H4 | RELION (b) mask s1 | 16.63 | 16.63 | 12.06 | FAIL | -0.019 / 0.153 FAIL, 0.098 FAIL | 66, 0.006 / 0.157 FAIL, FAIL | -0.189 / -0.003 | FAIL |
| H4 | RELION (a) plain s1 | 28.38 | 30.15 | 24.12 | pass | 0.195 / 0.281 FAIL, 0.248 FAIL | 66, 0.190 / 0.279 FAIL, FAIL | -0.339 / -0.207 | FAIL |
| H4 | cryoSPARC NU s1 (J58) | 24.31 | 28.38 | 26.80 | FAIL | 0.228 / 0.317 FAIL, 0.242 FAIL | 66, 0.220 / 0.313 FAIL, FAIL | -0.434 / -0.271 | FAIL |
| H4 | cryoSPARC homogeneous s1 (J59) | 24.15 | 26.80 | 26.80 | FAIL | 0.214 / 0.319 FAIL, 0.183 FAIL | 66, 0.208 / 0.316 FAIL, FAIL | -0.313 / -0.153 | FAIL |
| H5 | RELION (c) Blush s1 | 12.86 | 9.23 | 9.47 | FAIL | 0.189 / 0.528 FAIL, 0.010 pass | 47, 0.158 / 0.467 FAIL, pass | -0.359 / 0.229 | FAIL |
| H5 | RELION (b) mask s1 | 20.00 | 18.00 | 9.73 | FAIL | 0.186 / 0.549 FAIL, 0.050 FAIL | 47, 0.234 / 0.586 FAIL, FAIL | -0.512 / 0.163 | FAIL |
| H5 | RELION (a) plain s1 | 22.50 | 22.50 | 9.23 | FAIL | 0.247 / 0.612 FAIL, 0.040 FAIL | 47, 0.163 / 0.579 FAIL, FAIL | -0.018 / 0.241 | FAIL |
| H5 | cryoSPARC NU s1 (J50) | 19.57 | 24.00 | 20.00 | FAIL | 0.403 / 0.693 FAIL, 0.020 pass | 47, 0.324 / 0.591 FAIL, FAIL | -0.071 / 0.229 | FAIL |
| H5 | cryoSPARC homogeneous s1 (J51) | 18.61 | 20.00 | 10.91 | FAIL | 0.424 / 0.600 FAIL, 0.070 FAIL | 47, 0.374 / 0.559 FAIL, FAIL | -0.017 / 0.144 | FAIL |
| E1-sir | cryoSPARC NU s1 (J44) | 17.78 | 22.25 | 20.40 | FAIL | 0.104 / 0.614 FAIL, 0.063 FAIL | 0, - / - pass, pass | -0.439 / 0.001 | FAIL |
| E1-sir | cryoSPARC homogeneous s1 (J45) | 17.18 | 20.40 | 18.83 | FAIL | 0.102 / 0.580 FAIL, 0.028 FAIL | 0, - / - pass, pass | -0.369 / 0.055 | FAIL |
| E1-sir | RELION (a) plain s1 | 18.83 | 24.48 | 15.30 | FAIL | 0.089 / 0.557 FAIL, 0.063 FAIL | 0, - / - pass, pass | -0.178 / 0.215 | FAIL |
| E1-sir | RELION (b) mask s1 | 9.79 | 9.79 | 8.44 | FAIL | 0.331 / 0.616 FAIL, 0.063 FAIL | 0, - / - pass, pass | 0.226 / 0.502 | FAIL |
| E1-sir | RELION (c) Blush s1 | 10.20 | 10.20 | 9.07 | FAIL | 0.302 / 0.509 FAIL, 0.077 FAIL | 0, - / - pass, pass | 0.206 / 0.372 | FAIL |
| E1-cnga1 | cryoSPARC NU s1 (J46) | 18.41 | 22.10 | 20.26 | FAIL | 0.050 / 0.190 FAIL, 0.008 pass | 0, - / - pass, pass | -0.111 / 0.013 | FAIL |
| E1-cnga1 | cryoSPARC homogeneous s1 (J47) | 17.17 | 20.26 | 20.26 | FAIL | 0.038 / 0.157 FAIL, 0.008 pass | 0, - / - pass, pass | -0.113 / -0.003 | FAIL |
| E1-cnga1 | RELION (a) plain s1 | 9.35 | 24.31 | 10.57 | FAIL | 0.014 / 0.141 pass, 0.000 pass | 0, - / - pass, pass | -0.134 / 0.012 | FAIL |
| E1-cnga1 | RELION (b) mask s1 | 8.10 | 8.10 | 7.60 | FAIL | 0.111 / 0.198 FAIL, 0.040 FAIL | 0, - / - pass, pass | 0.080 / 0.186 | FAIL |
| E1-cnga1 | RELION (c) Blush s1 | 5.06 | 5.17 | 5.06 | FAIL | 0.140 / 0.279 FAIL, 0.000 pass | 0, - / - pass, pass | 0.106 / 0.269 | FAIL |

## Reading

- From a 30 Å start with no signal in the images, Refine3D reports 20.3-22.3 Å on the E1 sets, finer than the limit of
  (a) (24.3-24.5 Å), and the FSC with the deposited structure past the start's band fails (b); the half-set record
  reads "unknown". Local regularisation on or off and `ref_denmod` do not change this.
- From an ab initio start close to the data, the reported resolution stays near or coarser than the start on H2 - H5
  (10.6-16.6 Å from 8.0-8.7 Å). On H1, whose start was the ab initio job's own half maps, `on` and `rd` report 8.14 and
  8.34 Å from a 9.40 Å start, and the half-set record reads "verified (11.5 Å)". The faint content of the start just
  past its low-pass comes back on H5 (every arm) and H2 `rd`.
- From the ab initio map alone low-passed to 30 Å, Refine3D reports 20.6-45.0 Å; the maps correlate with the structure
  past the start's band on every set (b).
- None of the 35 runs of RELION 5 and cryoSPARC on the same images passes A2; every one except RELION without a mask on
  H3 and H4 reports a resolution finer than its set's limit of (a), down to 3.65 Å (RELION with Blush on H1).
