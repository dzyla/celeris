# DensityModify vs Phenix resolve_cryo_em: CB1-Gi diagnosis and nine public EMDB entries

Post-fix status (2026-11-27): the CB1-Gi rows (DensityModify on Celeris Refine3D half maps) predate the 2026-11-25
refinement mask fix (1767a42a); not rerun (record postfix-rerun-2026-11-27, section J).

Question 1: why did Phenix resolve_cryo_em score well above DensityModify on CB1-Gi (EMPIAR-10288, band mean
map-model FSC 0.431 vs 0.376 in the 2026-11-06 bench, `denmod.py` docstring)? Question 2: on public entries not used
to develop either setting, how do the two compare, paired per entry? Script `scripts/denmod_vs_phenix.py` (scoring in
its docstring); record `records/data/denmod-vs-phenix-2026-11-17.json` (public EMDB / EMPIAR ids, no
paths). Nothing in `celeris/` was changed or tuned on these data.

## Rerun at commit ecf3711c9 (the values the paper cites)

Record `records/data/denmod-vs-phenix-044.json`: `scripts/denmod_vs_phenix.py --config cases_all.json --arm prior=self` (the
command of the runs below) and the DensityModify job on every entry, at commit ecf3711c9 on one NVIDIA RTX 4500 Ada (cluster job
job 96523). Phenix resolve_cryo_em 2.1-6048 was not rerun: its outputs of the runs below (same half maps) were rescored at
the commit; Phenix times are those runs'. `scores` holds the job's maps; `script_scores` the script's per-arm scores (from
its log; `celeris` = DensityModify at its defaults, its map before the final filter). The input resolution is measured
again by the script, so some entries' bands differ from the table above.

| entry | res (A) | input | Celeris | Phenix | Celeris - Phenix |
|---|---|---|---|---|---|
| EMD-42593 | 2.17 | 0.071 | 0.310 | 0.224 | +0.086 |
| EMD-66565 | 2.24 | 0.029 | 0.149 | 0.121 | +0.028 |
| EMD-45780 | 3.25 | 0.262 | 0.455 | 0.416 | +0.039 |
| EMD-43827 | 3.68 | 0.192 | 0.298 | 0.335 | -0.037 |
| EMD-47879 | 3.21 | 0.207 | 0.351 | 0.199 | +0.152 |
| EMD-64756 | 3.86 | 0.277 | 0.376 | 0.337 | +0.039 |
| EMD-53561 | 3.93 | 0.250 | 0.296 | 0.359 | -0.063 |
| EMD-73503 | 4.82 | 0.290 | 0.309 | 0.381 | -0.071 |
| EMD-55132 | 4.12 | 0.249 | 0.315 | 0.298 | +0.017 |

Celeris - Phenix over the nine entries: mean +0.0211 (95 % t interval -0.0339 to +0.0761), median
+0.0281, Celeris higher on 6, Phenix on 3. Celeris higher on the four entries finer than 3.3 A; Phenix higher on three
of the five coarser ones (EMD-43827, EMD-53561, EMD-73503; largest difference EMD-73503).

CB1-Gi (EMPIAR-10288, band 3.81-3.21 A): input 0.3193, Celeris 0.4279, Phenix 0.4601; Phenix without the
resolution 0.3800, with dm_resolution 3.39 A 0.3808. Phases randomised past 3.81 A: Celeris 0.3092,
Phenix 0.2161; real minus control Celeris +0.1187, Phenix +0.2440.

## Protocol (written before the EMDB runs)

Entries, chosen before any run from EMDB searches: two deposited half maps and a deposited model; reported
resolution 2-4.5 A; Nyquist finer than the scoring band's end; box <= 400 px; soluble and membrane; none of the
held-out / development sets of `localreg-heldout.md` (EMPIAR-10059, 10673, 10073, 10028, 10146, 10330; 10081, 10288,
10204, 10025, 10291) or their proteins. Three entries of one viral fusion (F) protein. Picked by
the criteria, not by any score; an entry that fails preparation (model not in the map frame, unreadable map) is
reported and left out, not replaced by a better-scoring one.

| entry | model | specimen | kind | reported (A) | box, A/px |
|---|---|---|---|---|---|
| EMD-42593 | 8UUP | viral F protein, prefusion ectodomain, trimer | soluble | 2.11 | 300, 0.924 |
| EMD-66565 | 9X4S | human short-chain acyl-CoA dehydrogenase | soluble | 2.17 | 384, 0.729 |
| EMD-45780 | 9COH | viral F protein, full length, prefusion, in amphipol | membrane | 3.1 | 300, 1.32 |
| EMD-43827 | 9AT8 | viral F protein, ectodomain fragment + Fab | soluble | 3.6 | 160, 1.403 |
| EMD-47879 | 9EBH | adenosine A3 receptor-Gi1 (micelle) | membrane | 3.6 | 240, 1.03 |
| EMD-64756 | 9V3T | SLC36A1 transporter | membrane | 3.73 | 256, 0.83 |
| EMD-53561 | 9R41 | 5-HT1A receptor-Gi (micelle) | membrane | 3.8 | 200, 1.06 |
| EMD-73503 | 9YUC | 14-3-3 heterodimer + Pyrin linkers | soluble | 4.07 | 190, 1.217 |
| EMD-55132 | 9SR6 | cystathionine beta-synthase, SAM bound | soluble | 4.13 | 300, 1.66 |

Preparation: half maps read with `maputil.read_mrc` (axis order applied), written as MRC with origin 0; the deposited
model moved by minus the map origin (header origin, or n[xyz]start x pixel size when the origin is 0); waters
removed. No docking or fitting; an entry whose model-map FSC over 8-4.5 A is below 0.3 after this is reported as a
preparation failure. A non-cubic map is padded to a cube with its mean.

Arms, both on the same two half maps:
- Celeris: `denmod.density_modify(h1, h2, mask, apix, DensityModifySettings())` with mask = `masks.auto_mask(h1, h2,
  apix)` (the DensityModify job with its defaults, mask "auto"); scored map = the average of the two modified halves
  before the final filter (a per-shell filter does not change the scores).
- Phenix: `phenix.resolve_cryo_em` 2.1-6048, defaults, with the half maps, `seq_file` = every chain's sequence (the
  PDB entry's sequences, one record per chain copy) and `resolution` = the entry's reported resolution (what a user
  enters); scored map = `denmod_map.ccp4` (put back into the full box by its header start). Secondary arm, same
  otherwise, without `resolution` (Phenix's own estimate from the unmasked half-map FSC).

Scores (all in the model mask, 3 A + 3 A edge, `modelval` conventions; res = the input half maps' corrected masked
FSC 0.143 in the auto mask):
- primary: mean map-model FSC over res .. res - 0.6 A;
- secondary: the same over res .. max(res - 0.6, Phenix's working resolution) ("common band": resolve_cryo_em keeps no
  Fourier terms past its dm_resolution); the cone-mean map-model FSC (24 direction cones, equal weight: unchanged by a
  direction-dependent filter such as anisotropy removal); mean over 6 A .. res; map-model FSC 0.5;
- half maps: input FSC 0.143, Celeris FSC_cv / own, Phenix's denmod half maps' own FSC and FSC_cv (each modified half
  against the other untouched input half, same mask).

Analysis fixed in advance: per entry D = Celeris - Phenix (primary score), mean, sd, 95 % t interval over the nine,
wins. Reading: Phenix ahead if the interval lies below 0, Celeris ahead if above, otherwise "no difference shown"
at this n. CB1-Gi and the earlier bench cases are development data and are reported apart.

## CB1-Gi diagnosis (development data; results)

Half maps: a Celeris Refine3D of CB1-Gi (EMPIAR-10288, 90,992 particles, box 240, 1.032 A/px; input FSC
0.143 3.81 A in the auto mask), model 6N4B in the map frame (chains R receptor, A G alpha, B G beta, C G gamma, S
scFv16). Band 3.81-3.21 A. Regions: chain sets; the receptor's transmembrane slab (+-15 A about its centre along the
G-protein-to-receptor axis) split at its median radius into the outer, micelle-adjacent surface and the core. "level"
= the region's 12 A-res signal sd relative to the input, over that of the whole model (< 1: suppressed).

| map | band | Ga | Gb | Gg | scFv | receptor | TM outer | TM core | receptor level |
|---|---|---|---|---|---|---|---|---|---|
| input | 0.319 | 0.275 | 0.370 | 0.115 | 0.367 | 0.128 | 0.115 | 0.117 | 1.00 |
| Celeris defaults | 0.379 | 0.325 | 0.410 | 0.170 | 0.415 | 0.190 | 0.153 | 0.191 | 0.89 |
| Phenix, resolution=3.81 (dm_resolution 3.07) | 0.460 | 0.397 | 0.493 | 0.128 | 0.487 | 0.208 | 0.155 | 0.216 | 0.83 |
| Phenix, no resolution (its estimate 4.38 -> dm 3.39) | 0.380 | 0.338 | 0.398 | 0.120 | 0.416 | 0.190 | 0.155 | 0.182 | 0.84 |
| Phenix, resolution=3.81, dm_resolution=3.386 | 0.381 | 0.337 | 0.397 | 0.125 | 0.416 | 0.191 | 0.157 | 0.184 | 0.84 |

Phenix ablations (resolution=3.81 unless stated; repeat run identical to 4 decimals): remove_aniso=False 0.410;
no sequence (solvent_content=0.861, its own automatic value; with the sequence 0.804) 0.340; Celeris' auto mask as
mask_file_name 0.451; without resolution: remove_aniso=False 0.336, no sequence 0.258. Without a sequence and without
solvent_content resolve_cryo_em stops ("Need solvent_content, molecular mass, a sequence file ..."; with
fraction_of_max_mask_threshold=0.05 it raised a TypeError). It used no model ("No models will be used in analysis",
build_thoroughness None): the sequence only sets the solvent content.

Celeris ablations (diagnosis only; defaults unchanged): split_weights false 0.380; protein_lowpass_a -1 (the solvent
mask as protein boundary) 0.388; local_scale_a 0 0.382; filter_power 1 0.363; extend_to 0.8 with extend_weight 0.1 /
0.3 0.373 / 0.366; Phenix's mask (its output_mask_file_name, 4.7 % of the box vs auto 5.5 %) 0.381; both halves with the
anisotropic falloff removed (B tensor eigenvalues 72 / 109 / 120 A^2, as remove_aniso) 0.361 (the input alone 0.319
-> 0.304); masks made from the model (oracle, diagnosis only): all chains + 6 A 0.396, soluble chains + 6 A 0.423
(soluble chains 0.439 vs Phenix 0.476).

Per shell (map-model FSC, input / Celeris / Phenix 3.81): 3.81 A 0.520 / 0.585 / 0.607; 3.59 A 0.396 / 0.497 / 0.525;
3.44 A 0.268 / 0.347 / 0.430; 3.35 A 0.208 / 0.233 / 0.378; 3.22 A 0.143 / 0.149 / 0.304; 3.06 A 0.084 / 0.115 /
0.147; past 3.0 A Phenix ~0 (its working resolution). Half-map FSC at 3.44 / 3.35 A: 0.026 / 0.019 in the auto
mask (corrected), 0.160 / 0.086 in the soluble chains' model mask, -0.020 / -0.039 in the receptor's; the soluble
chains' half-map FSC crosses 0.143 near 3.42 A, the whole mask's at 3.81 A.

Phase-randomised control (phases of both halves past 3.81 A random, independently; band of the control 3.87-3.27 A):
input 0.126, Celeris 0.232, Phenix 3.81 0.216, Phenix without resolution 0.260; past 3.3 A every arm ~0 (Phenix
3.35 / 3.22 A: 0.045 / -0.037). Real minus control: Celeris +0.148, Phenix +0.244: Phenix's extra band score comes
from the data in those shells, not from extrapolation out of the lower shells.

Cause. The CB1 gap is resolve_cryo_em's working resolution, not its prior, mask, membrane handling or sharpening.
Given resolution=3.81 it sets dm_resolution = 3.07 A (0.8 x) and density-modifies the 3.8-3.1 A shells that make up
the scoring band; there the G protein and scFv still hold signal (their half-map FSC 0.16 at 3.44 A) while the whole
masked complex reads noise (0.03: the receptor and micelle hold none). DensityModify's per-shell combination weights
come from the whole protein / solvent mask, so near and past 3.44 A they read no signal and keep the input (Celeris
3.35 A 0.233 vs input 0.208; Phenix 0.378). With the same working resolution as Celeris effectively uses (dm 3.39 A,
also what Phenix picks without a resolution) Phenix equals Celeris (0.381 / 0.380 vs 0.379), region by region within
0.02 except G gamma (Celeris 0.170 vs 0.12-0.13). The gain is in the soluble chains (G alpha +0.07, G beta +0.08,
scFv +0.07); receptor +0.02, its micelle-adjacent surface 0.000, G gamma -0.04 (Phenix suppresses weak regions more:
receptor level 0.83 vs 0.89). Restricting Celeris's statistics to the soluble chains (oracle mask) recovers about
half of the soluble-chain gap (0.399 -> 0.439 vs 0.476). Within Phenix the sequence-derived solvent content (+0.12)
and anisotropy removal (+0.05) matter; neither transfers (Celeris with anisotropy removed -0.018; Celeris's sequence
volume masks were neutral or worse in the 2026-11-06 tests). Per-shell isotropic filters (B-factor, FSC weighting)
do not change the score; the final maps' sharpening is not a cause. The 2026-11-06 Phenix 0.431 matches the
resolution-entered behaviour (no log of that run survives; its inputs and docking differed: input 0.296 then, 0.319
here). Caveat: 6N4B was built from the same images.

## EMDB entries (results)

Input FSC 0.143 measured here (EMD-73503 4.82 A against the reported 4.07; EMD-47879 3.21 against 3.6); frame check
(model-map FSC 8-4.5 A in the model mask) 0.42-0.87, every model fully inside the box. Phenix: dm_resolution with /
without the resolution entered.

| entry | kind | res (A) | input | Celeris | Phenix | D | common band C / P | cone-mean C / P | 6 A-res C / P | Phenix no res | Celeris FSC_cv (A) | Phenix dm (A) | time C (s, GPU) / P (s, 1 core) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| EMD-42593 | soluble | 2.17 | 0.071 | 0.268 | 0.224 | +0.044 | 0.268 / 0.224 | 0.272 / 0.224 | 0.749 / 0.731 | -0.025 | 2.13 | 1.44 / 2.40 | 3.6 / 95 |
| EMD-66565 | soluble | 2.24 | 0.029 | 0.145 | 0.121 | +0.024 | 0.145 / 0.121 | 0.151 / 0.122 | 0.863 / 0.854 | 0.120 | 2.14 | 1.50 / 1.95 | 6.8 / 191 |
| EMD-45780 | membrane | 3.25 | 0.262 | 0.418 | 0.416 | +0.002 | 0.418 / 0.416 | 0.416 / 0.412 | 0.834 / 0.830 | 0.044 | 2.96 | 2.50 / 3.30 | 3.6 / 49 |
| EMD-47879 | membrane | 3.21 | 0.207 | 0.221 | 0.199 | +0.022 | 0.311 / 0.388 | 0.239 / 0.201 | 0.723 / 0.729 | 0.206 | 3.09 | 2.92 / 2.91 | 1.8 / 37 |
| EMD-43827 | soluble | 3.68 | 0.192 | 0.180 | 0.335 | -0.155 | 0.180 / 0.335 | 0.175 / 0.313 | 0.647 / 0.701 | 0.203 | 3.62 | 2.92 / 3.43 | 0.7 / 21 |
| EMD-64756 | membrane | 3.79 | 0.245 | 0.277 | 0.296 | -0.020 | 0.277 / 0.296 | 0.271 / 0.292 | 0.665 / 0.702 | 0.259 | 3.73 | 3.02 / 3.27 | 2.0 / 29 |
| EMD-53561 | membrane | 3.93 | 0.250 | 0.284 | 0.359 | -0.075 | 0.284 / 0.359 | 0.280 / 0.351 | 0.622 / 0.630 | 0.337 | 3.59 | 3.06 / 3.37 | 1.0 / 27 |
| EMD-55132 | soluble | 4.12 | 0.249 | 0.309 | 0.298 | +0.012 | 0.309 / 0.298 | 0.297 / 0.284 | 0.722 / 0.726 | -0.062 | 3.95 | 3.26 / 5.36 | 3.4 / 60 |
| EMD-73503 | soluble | 4.82 | 0.290 | 0.290 | 0.381 | -0.090 | 0.290 / 0.381 | 0.280 / 0.366 | 0.365 / 0.446 | 0.332 | 4.36 | 3.23 / 4.26 | 0.8 / 16 |

Deviation from the protocol: the common band first ended at the coarsest working resolution of all Phenix arms
(including the one without the resolution), which left no shell on three entries; after the first scoring of six
entries it was changed to the primary Phenix arm's working resolution. The primary score was not changed.

Paired, Celeris - Phenix over the nine (pre-specified): primary band mean -0.026, sd 0.066, 95 % t interval -0.077
.. +0.025, median +0.002, Celeris higher on 5 / 9: no difference shown at n = 9. Secondary: common band -0.037 (-0.087
.. +0.013, 4 / 9); cone-mean -0.021 (-0.070 .. +0.029, 5 / 9); 6 A .. res -0.018 (-0.043 .. +0.008, 3 / 9).

Observed after the fact (not pre-specified, not a test): Celeris was higher on the four entries with input
resolution finer than 3.3 A (+0.002 to +0.044) and Phenix on four of the five coarser ones (-0.020 to -0.155; EMD-55132
+0.012), as on CB1-Gi (3.81 A). On EMD-43827 (box 160, 3.15 % of the box in the auto mask) DensityModify left the map
nearly unchanged at all shells (6 A .. res +0.008, band -0.012 vs the input) while Phenix gained there too (+0.06 /
+0.14). On EMD-47879 the band (3.21-2.61 A) runs past Phenix's 2.92 A working resolution: Phenix is lower on the
primary band, higher on the common band (0.388 vs 0.311). Without the resolution entered Phenix estimates it from the
unmasked half-map FSC (2.4-5.4 A here), and where that working resolution is coarser than the band it scores near 0
(EMD-42593, 45780, 55132): enter the resolution. Phenix's denmod half maps are truncated at its working resolution
and their FSC_cv is not a usable number (EMD-64756: 106 A); only Celeris's is reported.

Honest summary: on nine public EMDB entries (2.2-4.8 A, four membrane) the two methods did not differ on average
(map-model FSC, top 0.6 A band, Celeris - Phenix -0.026, 95 % interval -0.077 to +0.025); Celeris was ahead on the
higher-resolution maps and Phenix on most maps coarser than 3.7 A, by up to 0.15; DensityModify took 0.7-7 s on one GPU,
resolve_cryo_em 16-191 s on one CPU core.

Limits: n = 9, one half-map pair each, deposited models refined against maps of the same particles (not independent
of the half maps' noise), one Phenix version, a band defined from each map's own FSC. Deposited half maps come from
different programs and masks; two entries' measured input resolutions differ from the reported ones by > 0.4 A.

## Commands

Versions: Celeris main `20f7ac67` (celeris/ unchanged to `7ed07402`) with `scripts/denmod_vs_phenix.py`
(uncommitted at the run); Python 3.12.16, PyTorch 2.11.0+cu128 (CUDA 12.8), NumPy 2.5.4, SciPy 1.18.1; one NVIDIA RTX
PRO 6000 Blackwell Max-Q (GPU ledger); 62 s for the scoring run of all cases. Phenix 2.1-6048 on an AMD Ryzen
Threadripper PRO 9955WX (resolve_cryo_em used one processor: nproc without force_nproc). Downloads: EMDB
`structures/EMD-N/other/emd_N_half_map_[12].map.gz`, RCSB `download/PDB.cif` and `fasta/entry/PDB`.

```
# per EMDB entry: half maps (origin 0, cubic), model moved into the frame, one sequence record per chain copy
PYTHONPATH=. python scripts/denmod_vs_phenix.py --prepare <ENTRY_DIR>
# Phenix (primary; RES = the entry's reported resolution); secondary: the same without resolution=
phenix.resolve_cryo_em half_map_file_name_1=half1.mrc half_map_file_name_2=half2.mrc seq_file=seq_all.fa \
    nproc=8 resolution=<RES>
# CB1-Gi ablations (same command with resolution=3.81 and seq_file=<6N4B sequences>, plus one of):
#   remove_aniso=False | dm_resolution=3.386 | mask_file_name=<Celeris auto mask> | output_mask_file_name=phx_mask.ccp4
#   no seq_file, solvent_content=0.861 | no resolution (with / without remove_aniso=False, solvent_content=0.861)
# phase-randomised CB1 control (then Phenix as above on its halves)
PYTHONPATH=. python scripts/denmod_vs_phenix.py --randomise <H1>,<H2>,3.81,<OUT_DIR>
# scoring (Celeris DensityModifySettings() in masks.auto_mask; CB1 diagnosis arms from the config); the record
PYTHONPATH=. python scripts/denmod_vs_phenix.py --config <CASES_JSON> --record denmod-vs-phenix-2026-11-17.json
```

The equivalent Celeris job on one pair of half maps: DensityModify with default settings (mask "auto").
