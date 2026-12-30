# Held-out refinement: Celeris vs cryoSPARC NU refinement vs RELION 5 Refine3D (E1, 2026-11)

> CryoSPARC (Structura Biotechnology) was run under its academic licence for the comparisons reported here.

Question: how does refinement compare on public data sets that neither Celeris nor cryoSPARC was developed on?
Celeris at the frozen tag `bench-2026-11-27` (348ada74) for every run.
Frozen list: records/data/heldout-refine-sets.json. Driver: scripts/heldout_refine.py. Results:
records/data/heldout-refine.json (written by `heldout_refine.py record`, paths removed).

## 1. Frozen protocol (written and committed before any refinement ran)

### Selection

Candidates: an EMPIAR metadata scan of EMPIAR-10001..13099 (EMPIAR REST API, 2026-11-27): entries whose image sets
include picked particles, with an EMDB entry that has a fitted PDB model (EMDB API) and single-particle
reconstruction; then a file listing of each (EBI HTTPS mirror) for a particle .star / .cs file and the stacks it names
(231 candidates, 37 with a particle metadata file, a model and stacks of 0.3-200 GB). From those, sets were chosen to
cover five classes of sample, preferring a deposited curated final particle set (a .star with CTF, or a
cryoSPARC .cs), a recent release, and stacks that fit the compute; before seeing any result. Particle metadata files
were read only for the counts, box, pixel size, CTF columns and deposited pose spread in the table below.

Exclusions (an excluded entry never enters the list):
1. Every EMPIAR ID named anywhere in this repository (records/, development notes, docs/, scripts/, tests/, celeris/,
   README, the preprint) or in our development notes: 75 IDs (regression guard, panel, held-out sets, csbench,
   relion-compare, picking, tomography, denmod, helical, ab initio benches and others; `grep -rhoiE
   'empiar[^0-9]{0,3}[0-9]{5}'`). Every chosen ID was also searched as a bare number in the repository: the only hits
   are unrelated numbers (counts, scores) in record files.
2. cryoSPARC's tutorial, case-study, benchmark and paper data sets (74 IDs), from:
   - the cryoSPARC guide (guide.cryosparc.com: introductory tutorial 10025; tutorials and case studies 10059, 10073,
     10096, 10097, 10256, 10291, 10425, 10668, 10716, 10739, 10853, 10927, 11043, 11631, 11632; helical 10031, 10022,
     10213, 10267; CTF refinement 10395; Ewald 10202; 3D classification 10077, 10697, 10261, 10425; 3DVA 10025, 10028,
     10076, 10073, 10261; 3D Flex 10792, 10516, 10345, 10059, 10073; job pages 10061, 10424, 10335, 10492, 10674,
     10330, 11350, 10833, 10673; membrane tips 11030; Live and AWS benchmarks 10288; Extensive Validation 10305;
     performance benchmarking 10721, 10249, 10612; cryosparc-tools example 10409);
   - the automated-workflow pages and preprint (bioRxiv 10.1101/2025.10.17.682689): 21 GPCR sets 10288, 10346,
     10359, 10361, 10673, 10853, 10854, 10855, 10856, 10936, 11119, 11134, 11135, 11136, 11350, 11352, 11432, 11433,
     11435, 11448, 11474 and CAK sets 11793, 11799, 11800, 11807, 11823;
   - Punjani et al. 2017 Nat Methods (cryoSPARC): 10025, 10028, 10005; Punjani, Zhang & Fleet 2020 Nat Methods
     (non-uniform refinement; the data sets named in its text: 10024 TRPA1, 10330 PfCRT, 10261 Nav1.7; its STRA6-CaM
     and 90 kDa C3 data sets have no EMPIAR entry); Punjani & Fleet 2021 J Struct Biol (3DVA): 10288, 10028, 10261,
     10025, 10180, 10076; Punjani & Fleet 2023 Nat Methods (3D Flex): 10073, 10059, 10516, 10345, 10792, 10025;
     the cFAR / orientation preprint (2026): 10252, 10096, 10097, 10668;
   - also excluded as possible: 10289, 10290 (in a figure only), and the RELION tutorial set 10204 (ours anyway).
   The β-gal 10061, T20S 10025, 80S 10028 and CB1 10288 sets are in this list.
   cryoSPARC's internal development data are not public; "not seen by cryoSPARC" means not in any of the above.

### The sets

| Key | EMPIAR | Class | Sample | EMDB / PDB | Sym | d (A) | Deposited particles (used) | Band 1 / 2 (A) |
|---|---|---|---|---|---|---|---|---|
| fas | 10470 | soluble, symmetric | yeast fatty acid synthase, 2.6 MDa | EMD-4578 / 6QL6 | D3 | 2.9 | 144,526 (100,000) | 3.62-2.9 / 5.8-3.62 |
| rool | 12708 | soluble, symmetric (RNA) | ROOL RNA nanocage, 1.7 MDa | EMD-48179 / 9MDS | D4 | 3.1 | 31,656 (all) | 3.88-3.1 / 6.2-3.88 |
| trpm4 | 10126 | membrane, lipid nanodisc | human TRPM4, Ca-free, in nanodiscs | EMD-7132 / 6BQR | C4 | 3.2 | 47,247 (all) | 4.0-3.2 / 6.4-4.0 |
| cnga1 | 10722 | membrane | human CNGA1 channel, apo | EMD-23306 / 7LFT | C4 | 2.6 | 266,587 (100,000) | 3.25-2.6 / 5.2-3.25 |
| a2a | 10309 | small (< 150 kDa) and membrane, detergent micelle | adenosine A2A receptor - mini-Gs - Nb35, 137 kDa | EMD-4390 / 6GDG | C1 | 4.11 | 38,209 (all) | 5.14-4.11 / 8.22-5.14 |
| sir | 12180 | small (< 150 kDa), soluble | sulfite reductase minimal dimer, 124 kDa | EMD-45359 / 9C91 | C1 | 2.78 | 184,564 (100,000) | 3.47-2.78 / 5.56-3.47 |
| p26s | 10166 | flexible assembly | human 26S proteasome with oprozomib | EMD-4146 / 5M32 | C1 | 3.8 | 238,631 (100,000) | 4.75-3.8 / 7.6-4.75 |
| iswi | 10482 | flexible assembly | ISWI - nucleosome, ADP-BeF (crosslinked) | EMD-9718 / 6JYL | C1 | 3.37 | 166,165 (100,000) | 4.21-3.37 / 6.74-4.21 |
| rnap0 | 11797 | preferred orientation | E. coli RNA polymerase elongation complex, untilted collection | EMD-41695 / 8TXO | C1 | 3.1 | 72,000 (all) | 3.88-3.1 / 6.2-3.88 |

Notes on the list (fixed with it):
- 10722: the EMDB entry does not state detergent or nanodisc; it counts as a membrane protein (diameter + 40 A).
- 10309: the deposited non-subtracted star holds 128,002 particles (the EMDB entry's count). Correction after the
  freeze: the list says 38,209 (read from a partly downloaded star at selection) and so has no subset for this
  set; the runs follow the list as frozen (all 128,002, box 150 px), against the 100,000-particle subset rule.
- 12180 and 10482: the EMDB entries state no point group; C1.
- 11797: the untilted (0 deg) particles of a tilt study; its deposited poses put 70.5 % of the particles in the top
  10 % of 600 view bins (the only C1 candidate with such a spread). Its EMDB map and model (EMD-41695 / 8TXO) are of
  the entry's 60 deg tilted collection, so the model is independent of the particles refined here. d = 3.1 A is the
  tilted map's resolution.
- 10470 and 11797 deposit one consolidated stack whose .star names the original per-micrograph files: row i of the
  .star is image i + 1 of the stack. Prep checks this by a fixed-pose reconstruction from the deposited poses
  (Celeris Reconstruct; its resolution recorded) before any refinement; a set that fails the check is replaced by
  the next candidate of its class, recorded.
- 12708: a cryoSPARC .cs (blob/sign -1: white protein), converted to a RELION .star once by the driver (CTF from
  ctf/df1_A, df2_A, df_angle_rad, accel_kv, cs_mm, amp_contrast, phase_shift_rad).
- Subsets and conversions write the used particles into new float32 stacks once (the same pixels for all programs).
- Classes: soluble symmetric 2 (fas, rool), membrane 3 (trpm4, cnga1, a2a), flexible 2 (p26s, iswi), preferred
  orientation 1 (rnap0), small < 150 kDa 2 (sir, a2a). Excluded IDs: 75 ours + 74 cryoSPARC (22 in both): 127.


### Inputs (identical for the three programs)

- Particles: the deposited particle set (.star, or the deposited .cs converted once), poses, classes, groups and half
  assignments removed, CTF and optics kept; sets of more than 100,000 particles: a random subset of 100,000 rows
  (numpy default_rng(0)), the same rows for all programs. Duplicate picks are counted (centres closer than half the
  diameter on one micrograph); Celeris drops such pairs before its split by its one rule, so if any are found the
  other programs get the rows Celeris kept.
- Start map: the deposited EMDB primary map, resampled to the particles' box and pixel size (exact Fourier crop /
  pad, voltools.resample) and low-passed to 30 A (raised-cosine edge one shell wide). RELION also low-passes it
  (`--ini_high 30 --firstiter_cc`), cryoSPARC by its default initial low-pass (30 A), Celeris by its own rule (30 A
  for a start map without poses). Using the deposited map at 30 A gives every program the right hand and a start in
  the symmetry frame; this tests refinement, not ab initio.
- Symmetry: the EMDB entry's point group.
- Particle diameter (RELION `--particle_diameter`, Celeris `particle_a`; cryoSPARC NU refinement takes none):
  1.15 x the deposited model's longest dimension (twice the largest atom distance from the centroid), + 40 A for a
  membrane protein in a micelle / nanodisc, rounded up to 10 A, at most 0.9 x box x pixel size.
- Mask policy: each program's own default during refinement (Celeris dynamic auto mask; RELION GUI default: no
  solvent mask, the particle-diameter sphere; cryoSPARC NU refinement's dynamic mask), and one common mask for all
  maps of a set in the scoring (below).

### Programs and settings

- Celeris 348ada74 (tag bench-2026-11-27), Refine3D at defaults (`prj.run("Refine3D", particles, reference=start,
  sym)`), one GPU.
- RELION 5.0.1 (the cluster's build), Refine3D GUI defaults as in relion-compare.md (`mpirun -np 3`, 6
  threads, one GPU, `--pool 30 --pad 2 --preread_images`, healpix 2, local from 4, offset 5 / 2, no solvent mask,
  Blush off), plus `--random_seed S`.
- cryoSPARC v5.0.6 (the workstation's instance), Non-Uniform Refinement (new) at defaults with the symmetry and
  `random_seed` S, from Import Particles (the same .star and stacks) and Import Volume (the same start map), one GPU.

Seeds S = 1, 2, 3 per program per set. Celeris has no seed setting: its half split is a hash of each particle's
micrograph path and position, so seeds 2 and 3 prefix the micrograph names in Celeris's copy of the .star with
"seed2/" / "seed3/" (a different random half split; nothing else read from the name). [Wrong for a refinement without poses: the
split follows row order; corrected by amendment 10.] RELION and cryoSPARC draw their
own splits from their seeds.

### Quality (primary result)

Per set, all 9 maps together (scripts/csbench_score.py --no-refine --dock-once, as program-compare.md):
- every map put in the reference frame (the first RELION map; shifts along a Cn axis applied exactly, a rotation of
  more than 2 deg or a hand flip recorded);
- ONE common mask (masks.auto_mask of the summed, normalised half maps of all 9 maps);
- the deposited model docked ONCE into the mean of all maps; map-model FSC (the half-map average against the model
  map) in the model mask and in the common mask, mean over band 1 = [1.25 d, d] and band 2 = [2 d, 1.25 d], d = the
  EMDB entry's reported resolution; map-model FSC 0.5;
- half-map resolution: `relion_postprocess` (RELION 5.0.1) of each map's unfiltered halves in the common mask
  (`--auto_bfac --autob_lowres 10`), rlnFinalResolution = corrected masked FSC 0.143 by RELION's shell rule, and its
  interpolated crossing; csbench_score's corrected masked FSC 0.143 (Celeris's rule, maputil.resolution_from_fsc:
  the same shell rule) beside it.

Reading, fixed now: per set and program the median of the 3 seeds and their range. A program is "ahead" on a set
when its worst seed beats the other program's best seed in band-1 map-model FSC (common mask); "within the spread"
otherwise. Differences in half-map resolution of one shell or less are reported as such. Across sets, the count of
sets ahead / within / behind for each pair. The held-out result is reported whatever it shows; no set, seed or
endpoint is dropped after a result is seen. A run that fails is reported as failed with its error and run again once
(same seed); a second failure stays in the table as a failure.

### Time (secondary)

Wall time of each refinement (Celeris job seconds; RELION process start to exit; cryoSPARC started_at -> completed_at)
with the card named. No run is under the idle protocol: the workstation's idle windows (nights) are not available to
this study, and the cluster is shared. Every time is labelled "not idle-protocol". The cards differ between programs
(Celeris: one cluster card, RTX 4500 Ada or RTX PRO 4500 Blackwell; RELION: two cluster cards, amendment 4;
cryoSPARC: one workstation card), other jobs ran on the same nodes and the same workstation, and the cryoSPARC
master was restarted three times on 2026-11-30 (killed by the out-of-memory killer; the affected jobs ran again from
the start, at most two cryoSPARC jobs at a time afterwards). Times describe these runs only; they are not a speed
comparison.

### Amendments (numbered in the order made; each dated)

Before any refinement (2026-11-27, after the freeze):
1. (2026-11-27) RELION's `--preread_images` holds the whole set in each follower's memory (2 followers): kept where
   the set's stack is <= 16 GB (float32); larger sets use RELION's `--scratch_dir` on the node's local disk instead
   (RELION's own option for sets that do not fit; the GUI default is neither). The shared cluster nodes hold
   377-503 GB for all jobs on them.
2. (2026-11-27) A RELION run that stops with a GPU out-of-memory error runs again once with one GPU per follower
   (2 GPUs), recorded.
3. (2026-11-27) The cluster's RELION build is 5.0.1-commit-f6d3ad (relion-compare used 5.0.1-commit-d476e6
   on the workstation); the version string of every run is recorded.

During the runs:
4. (2026-11-27 21:48, after the first RELION attempts failed at start, before any RELION refinement ran) The
   cluster's GPUs are in exclusive-process mode: RELION's two followers cannot share one GPU (`CUDA-capable
   device(s) is/are busy or unavailable`, error 46, in each of the first three attempts on 12708: seed 1 once,
   seed 3 twice; kept in the record as failed). RELION therefore runs with one GPU per follower (`--gpu "0:1"`,
   2 GPUs) on the cluster; Celeris uses one GPU.
5. (2026-11-27 23:20) RELION failed on 10166 and 10722 in its second iteration ("No orientation was found as better
   than any other": the iteration-1 reconstruction of 10166 held values of 5e25). Both deposited stacks hold
   degenerate images: 2 of 100,000 (10166) and 1 of 100,000 (10722) with non-finite values, no variance or values
   beyond 1e4 x the median image SD; 12708 has none. Celeris refined both sets with them. Rule from now on, for every
   set and all three programs: such rows are left out at prep (`heldout_refine.py prep` / `clean`). Sets prepped
   before the rule were cleaned; where rows were removed, their earlier runs (all programs) are kept in the record
   marked superseded, and the set runs again from validation (Celeris seeds 1-3, RELION seeds 1-3).
6. (2026-11-28 06:30) 10126: the deposited final-particles .star names 1,809 stack files; 7 of them are not in the
   EMPIAR entry (196 particles). Their rows are left out for all programs: 47,051 particles (prep records
   missing_stack_files / missing_rows).
7. (2026-11-28 06:45) 10126 failed the input check and is replaced by the frozen rule (the next candidate of its
   class, membrane in lipid nanodiscs): its final .star indexes the stacks of a re-extraction (Extract job190) that
   are not in the entry; the deposited stacks are another extraction (job191, all 427,223 cleaned picks, centres a
   median 10 px from the final ones), so its rows point at other particles' images (fixed-pose reconstruction from
   the deposited poses: 23.9 A; deposited map 3.2 A). Its Celeris runs are kept, marked superseded. Replacement:
   EMPIAR-10253, TRPV5 W583A in nanodiscs (EMD-0605 / 6O1U, 2.8 A; EMDB states no point group: C1 by the list's
   rule): the deposited cryoSPARC export of the final 100,540 particles (the EMDB count; 100,000 used), images in
   the one deposited stack All.mrcs, micrograph names and coordinates joined from All.star by image index. A
   different entry from cryoSPARC's case study 10256 (TRPV5-calmodulin, another construct and data set).

After the runs, during the scoring and its review (2026-11-30; made after results were seen, so each is stated with
what it changes):
8. (2026-11-30) 10722 (CNGA1): the deposited optics group carries anisotropic magnification (MagMat00 1.018), beam
   tilt and odd / even Zernike terms. Celeris (ImportParticles) and RELION read them from the .star; cryoSPARC's
   Import Particles left the matching fields at zero (anisomag, tilt_A, trefoil_A, tetra_A of the imported
   particles), so cryoSPARC did not get the same inputs. Its maps are tabled but not read against the others. A fair
   cryoSPARC arm would need the terms converted into its fields or its own global CTF refinement; not run. 10722 is
   the only set whose optics hold such terms.
9. (2026-11-30) Scoring: (a) relion_postprocess of a map that had to be rotated into the reference frame (rotation
   > 2 deg) uses the common mask moved into that map's own frame (halves not interpolated); before, such maps had no
   relion_postprocess value. (b) A map whose local alignment to the reference reads NCC < 0.6 is aligned globally and
   the better placement kept: cryoSPARC's maps of 10470 (D3) sit 90 deg about z from RELION's and Celeris's (another
   Dn axis convention); the local search stopped at 14 deg (NCC 0.34), the global one finds 90 deg (NCC 0.997).
   (c) Every set was scored again (`score --again`) with the final scorer; each set's scorer commit and time are in
   the data file. (d) The final scorer includes the main branch's move of a rotated map into the reference frame (a
   rotation that is a grid rotation applied exactly, other rotations by cubic spline; before: trilinear on a 2x
   Fourier-upsampled copy). It matters only for maps rotated by more than 2 deg: 10309 (Celeris, Celeris main,
   cryoSPARC: 4-6 deg; band 1 docked once about -0.01 for every map, verdicts unchanged) and 10470 (cryoSPARC: 90 deg,
   now an exact grid rotation; its band 1 docked once 0.680 -> 0.652-0.655, which turns the Celeris-vs-cryoSPARC
   reading from "cryoSPARC ahead" to "within the spread"). relion_postprocess values do not depend on it (the halves
   are not moved for them).
10. (2026-11-30) Celeris's seeds were not independent: the protocol varied them by a prefix of the
    micrograph names, but Refine3D at the tag splits a refinement without poses by row order (the same split for all
    three seeds; their band-1 spread was 0.000-0.002). The Celeris arm was run again with a Refine3D setting that
    draws the split from a seed (`split_seed` = the seed, all other settings at the tag's defaults; code: the tag
    plus that setting, at a36a548f; the setting itself at b8cf839f
    on main). The first Celeris runs are kept in the data file, marked superseded; the tables use the new runs. The
    same .star serves all three seeds. Five of the 27 new runs (12708 seeds 1-3, 10470 seeds 2-3) failed on one
    cluster node at start (GPU busy or unavailable, 4) or by a host out-of-memory kill (1); each ran again once on
    another node, and the node was left out of the remaining jobs.
11. (2026-11-30) Docking once into the mean of all maps places the model by the mean; a map that
    sits a fraction of a degree from the mean scores lower for that reason alone. Per-map docking (each map its own
    placement, the scorer's per-map scores in the same common mask) is reported beside it, and a program is read as
    "ahead" only when it is ahead under both placements; otherwise "within the spread".
12. (2026-11-30) The committed set list names files relative to their EMPIAR entry (`<EMPIAR-N>/data/...`); the
    frozen file named the same files without the prefix. The driver reads both forms.
13. (2026-12-29, after all results) 10722: a cryoSPARC NU arm with the deposited optics terms converted into
    cryoSPARC's particle fields (amendment 8's missing inputs, including the even terms' Cs, defocus and phase parts
    that amendment 8's list left out): records/benchmarks/heldout-refine-current.md section 3,
    records/data/heldout-cnga1-cs-optics-044.json.

## 2. Results

Scored 2026-11-30 with the final scorer (every set `score --again`; scorer commit per set in the data file).
All 81 refinements of the protocol finished; the Celeris arm is the split_seed rerun (amendment 10; the first Celeris
runs are in the data file, marked superseded), plus the extra arm "Celeris main" on 10309 (below, not held-out).
Data: records/data/heldout-refine.json (`heldout_refine.py record`: rows and scores, no paths, hosts or GPU
IDs); tables: scripts/heldout_table.py. Primary score: band-1 map-model FSC in the common mask; a program is "ahead"
when its worst seed is above the other's best seed under both placements of the model (docked once into the mean of
all maps, and docked into each map; amendment 11), otherwise "within the spread". Half-map resolution:
relion_postprocess (RELION 5.0.1) in the common mask.

Summary (band-1 map-model FSC, common mask, docked once, median of 3 seeds):

| EMPIAR | Class | Celeris | RELION | cryoSPARC | Celeris vs RELION | Celeris vs cryoSPARC | RELION vs cryoSPARC |
|---|---|---|---|---|---|---|---|
| 10470 yeast fatty acid synthase (D3) | soluble, symmetric | 0.660 | 0.624 | 0.653 | Celeris ahead | within the spread | cryoSPARC ahead |
| 12708 ROOL RNA nanocage (D4) | soluble, symmetric (RNA) | 0.225 | 0.171 | 0.233 | Celeris ahead | cryoSPARC ahead | cryoSPARC ahead |
| 10253 TRPV5 W583A in nanodiscs (C1) | membrane, nanodisc | 0.237 | 0.036 | 0.190 | Celeris ahead | Celeris ahead | cryoSPARC ahead |
| 10722 human CNGA1 channel (C4) | membrane | 0.461 | 0.391 | -0.074 (not read) | Celeris ahead | not read | not read |
| 10309 adenosine A2A receptor - mini-Gs - Nb35 (C1) | small, membrane | 0.007 | 0.238 | 0.007 | RELION ahead | within the spread | RELION ahead |
| 12180 sulfite reductase minimal dimer (C1) | small, soluble | 0.209 | 0.047 | 0.259 | Celeris ahead | cryoSPARC ahead | cryoSPARC ahead |
| 10166 human 26S proteasome with oprozomib (C1) | flexible | 0.515 | 0.291 | 0.481 | Celeris ahead | Celeris ahead | cryoSPARC ahead |
| 10482 ISWI - nucleosome (C1) | flexible | 0.398 | 0.319 | 0.363 | Celeris ahead | Celeris ahead | cryoSPARC ahead |
| 11797 E. coli RNA polymerase elongation complex (C1) | preferred orientation | 0.146 | 0.121 | 0.185 | Celeris ahead | cryoSPARC ahead | cryoSPARC ahead |

Across the 9 sets: Celeris vs RELION (Celeris ahead 8, RELION ahead 1); Celeris vs cryoSPARC
(Celeris ahead 3, cryoSPARC ahead 3, not read 1, within the spread 2); RELION vs cryoSPARC (RELION ahead 1, cryoSPARC ahead 7, not read 1).

Seed spread (band 1, docked once, max - min over 3 seeds), Celeris with independent splits / RELION: 10470 0.000 / 0.004; 12708 0.001 / 0.002; 10253 0.002 / 0.017; 10722 0.001 / 0.002; 10309 0.008 / 0.016; 12180 0.009 / 0.004; 10166 0.000 / 0.012; 10482 0.002 / 0.002; 11797 0.003 / 0.014.

Verdicts that changed with the independent Celeris splits and the two-placement rule (against the first Celeris runs read by the same two-placement rule; the rescoring also changes the common mask and the docked placement, which follow all nine maps, so a change mixes both): none.

10309 and Celeris main (not held-out). The map-start recovery on main was developed with 10309 as its test case after
this study's Celeris failure was reported, and main (1dd9c9fb) is about 140 commits past the tag; this arm is not a
held-out result. At the tag Celeris fails on all three seeds (band 1 0.002-0.010). Celeris main: band 1 0.240-0.256 docked
once, 0.372-0.400 per map; band 2 0.311-0.328; map-model FSC 0.5 8.92-9.44 A; half-map
4.22-4.34 A. RELION: band 1 0.236-0.252 docked once, 0.336-0.362 per map; band 2
0.442-0.467; map-model FSC 0.5 7.30-7.64 A; half-map 4.72 A. By the
reading rule: band 1 docked once within the spread, per map Celeris main ahead; band 2 RELION ahead; map-model FSC 0.5
RELION ahead.

Time per refinement (not idle-protocol; different cards per program, shared nodes; section 1 "Time"): Celeris
97-1,066 s on one card, RELION 1,592-29,342 s on two cards, cryoSPARC 140-2,531 s on one card; per set below.

Per set (seeds 1 / 2 / 3):


### 10309 adenosine A2A receptor - mini-Gs - Nb35, 137 kDa (C1; band 1 5.14-4.11 A, band 2 8.22-5.14 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | Band 1, common mask, docked per map | Band 1, model mask | Band 2, common mask | Map-model FSC 0.5 (A) | relion_postprocess (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|
| Celeris | 0.010 / 0.007 / 0.002 | 0.004 / 0.007 / 0.002 | -0.021 / -0.023 / -0.032 | 0.042 / 0.036 / 0.028 | 12.35 / 12.35 / 12.35 | 10.03 / 10.03 / 8.92 | 97 / 140 / 139 |
| RELION | 0.238 / 0.236 / 0.252 | 0.337 / 0.336 / 0.362 | 0.213 / 0.198 / 0.216 | 0.442 / 0.467 / 0.457 | 7.64 / 7.64 / 7.30 | 4.72 / 4.72 / 4.72 | 3762 / 5038 / 2968 |
| cryoSPARC | 0.036 / -0.005 / 0.007 | 0.044 / -0.003 / 0.010 | -0.014 / -0.044 / -0.041 | 0.129 / 0.046 / 0.059 | 11.46 / 13.38 / 13.38 | 7.29 / 9.44 / 9.44 | 301 / 160 / 140 |
| Celeris main | 0.245 / 0.240 / 0.256 | 0.378 / 0.372 / 0.400 | 0.243 / 0.237 / 0.255 | 0.313 / 0.311 / 0.328 | 9.44 / 9.44 / 8.92 | 4.22 / 4.34 / 4.34 | 626 / 627 / 596 |

Reading (band 1, common mask, ahead under both placements): Celeris vs RELION: RELION ahead (median difference -0.230 docked once, -0.333 per map; RELION ahead / RELION ahead); Celeris vs cryoSPARC: within the spread (median difference +0.001 docked once, -0.006 per map; within the spread / within the spread); RELION vs cryoSPARC: RELION ahead (median difference +0.231 docked once, +0.327 per map; RELION ahead / RELION ahead)

### 10722 human CNGA1 channel, apo (C4; band 1 3.25-2.6 A, band 2 5.2-3.25 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | Band 1, common mask, docked per map | Band 1, model mask | Band 2, common mask | Map-model FSC 0.5 (A) | relion_postprocess (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|
| Celeris | 0.460 / 0.461 / 0.461 | 0.468 / 0.470 / 0.470 | 0.610 / 0.611 / 0.613 | 0.847 / 0.846 / 0.847 | 2.76 / 2.76 / 2.73 | 2.86 / 2.86 / 2.89 | 305 / 564 / 560 |
| RELION | 0.391 / 0.390 / 0.392 | 0.396 / 0.392 / 0.392 | 0.554 / 0.556 / 0.558 | 0.827 / 0.830 / 0.833 | 2.83 / 2.79 / 2.83 | 2.96 / 2.96 / 2.96 | 7668 / 7046 / 8525 |
| cryoSPARC | -0.074 / -0.074 / -0.074 | -0.074 / -0.074 / -0.073 | -0.105 / -0.105 / -0.105 | 0.112 / 0.111 / 0.111 | 4.26 / 4.26 / 4.26 | 3.24 / 3.24 / 3.24 | 916 / 805 / 827 |

Reading (band 1, common mask, ahead under both placements): Celeris vs RELION: Celeris ahead (median difference +0.070 docked once, +0.077 per map; Celeris ahead / Celeris ahead); Celeris vs cryoSPARC: not read; RELION vs cryoSPARC: not read

cryoSPARC on this set: inputs not equal: cryoSPARC's Import Particles left the optics group's anisotropic magnification, beam tilt and odd / even Zernike terms at zero (fields anisomag, tilt_A, trefoil_A, tetra_A).

### 10470 yeast fatty acid synthase, 2.6 MDa (D3; band 1 3.62-2.9 A, band 2 5.8-3.62 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | Band 1, common mask, docked per map | Band 1, model mask | Band 2, common mask | Map-model FSC 0.5 (A) | relion_postprocess (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|
| Celeris | 0.660 / 0.660 / 0.660 | 0.656 / 0.657 / 0.657 | 0.683 / 0.683 / 0.683 | 0.883 / 0.883 / 0.883 | 3.00 / 3.00 / 3.00 | 2.95 / 2.95 / 2.95 | 532 / 319 / 316 |
| RELION | 0.624 / 0.626 / 0.622 | 0.627 / 0.639 / 0.627 | 0.648 / 0.649 / 0.646 | 0.874 / 0.875 / 0.872 | 3.03 / 3.03 / 3.03 | 2.98 / 3.00 / 3.00 | 3354 / 3372 / 3252 |
| cryoSPARC | 0.653 / 0.655 / 0.652 | 0.651 / 0.651 / 0.659 | 0.669 / 0.671 / 0.668 | 0.874 / 0.876 / 0.874 | 3.00 / 3.00 / 3.00 | 2.95 / 2.95 / 2.95 | 1032 / 1092 / 1088 |

Reading (band 1, common mask, ahead under both placements): Celeris vs RELION: Celeris ahead (median difference +0.036 docked once, +0.030 per map; Celeris ahead / Celeris ahead); Celeris vs cryoSPARC: within the spread (median difference +0.007 docked once, +0.006 per map; Celeris ahead / within the spread); RELION vs cryoSPARC: cryoSPARC ahead (median difference -0.028 docked once, -0.024 per map; cryoSPARC ahead / cryoSPARC ahead)

### 10482 ISWI - nucleosome, ADP-BeF (crosslinked) (C1; band 1 4.21-3.37 A, band 2 6.74-4.21 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | Band 1, common mask, docked per map | Band 1, model mask | Band 2, common mask | Map-model FSC 0.5 (A) | relion_postprocess (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|
| Celeris | 0.398 / 0.399 / 0.398 | 0.396 / 0.398 / 0.396 | 0.485 / 0.485 / 0.484 | 0.784 / 0.784 / 0.784 | 3.83 / 3.83 / 3.83 | 3.89 / 3.83 / 3.89 | 177 / 256 / 252 |
| RELION | 0.319 / 0.318 / 0.320 | 0.318 / 0.319 / 0.318 | 0.399 / 0.398 / 0.401 | 0.741 / 0.739 / 0.744 | 3.95 / 3.95 / 3.95 | 4.01 / 4.01 / 4.01 | 2611 / 2361 / 1884 |
| cryoSPARC | 0.362 / 0.363 / 0.374 | 0.363 / 0.363 / 0.374 | 0.435 / 0.435 / 0.447 | 0.784 / 0.784 / 0.792 | 3.89 / 3.89 / 3.89 | 3.89 / 3.89 / 3.89 | 332 / 316 / 373 |

Reading (band 1, common mask, ahead under both placements): Celeris vs RELION: Celeris ahead (median difference +0.080 docked once, +0.078 per map; Celeris ahead / Celeris ahead); Celeris vs cryoSPARC: Celeris ahead (median difference +0.036 docked once, +0.033 per map; Celeris ahead / Celeris ahead); RELION vs cryoSPARC: cryoSPARC ahead (median difference -0.044 docked once, -0.045 per map; cryoSPARC ahead / cryoSPARC ahead)

### 10166 human 26S proteasome with oprozomib (C1; band 1 4.75-3.8 A, band 2 7.6-4.75 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | Band 1, common mask, docked per map | Band 1, model mask | Band 2, common mask | Map-model FSC 0.5 (A) | relion_postprocess (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|
| Celeris | 0.515 / 0.516 / 0.515 | 0.511 / 0.514 / 0.511 | 0.556 / 0.557 / 0.557 | 0.681 / 0.681 / 0.681 | 4.10 / 4.10 / 4.10 | 4.03 / 4.06 / 4.03 | 1066 / 590 / 583 |
| RELION | 0.284 / 0.291 / 0.296 | 0.352 / 0.354 / 0.351 | 0.298 / 0.305 / 0.313 | 0.524 / 0.534 / 0.541 | 6.47 / 6.37 / 6.37 | 4.45 / 4.35 / 4.45 | 27218 / 26944 / 29342 |
| cryoSPARC | 0.493 / 0.480 / 0.481 | 0.493 / 0.481 / 0.481 | 0.509 / 0.496 / 0.496 | 0.677 / 0.672 / 0.671 | 4.18 / 4.22 / 4.22 | 4.06 / 4.10 / 4.10 | 868 / 672 / 672 |

Reading (band 1, common mask, ahead under both placements): Celeris vs RELION: Celeris ahead (median difference +0.224 docked once, +0.160 per map; Celeris ahead / Celeris ahead); Celeris vs cryoSPARC: Celeris ahead (median difference +0.035 docked once, +0.030 per map; Celeris ahead / Celeris ahead); RELION vs cryoSPARC: cryoSPARC ahead (median difference -0.190 docked once, -0.130 per map; cryoSPARC ahead / cryoSPARC ahead)

### 11797 E. coli RNA polymerase elongation complex, untilted collection (C1; band 1 3.88-3.1 A, band 2 6.2-3.88 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | Band 1, common mask, docked per map | Band 1, model mask | Band 2, common mask | Map-model FSC 0.5 (A) | relion_postprocess (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|
| Celeris | 0.146 / 0.147 / 0.144 | 0.148 / 0.162 / 0.154 | 0.183 / 0.188 / 0.184 | 0.343 / 0.364 / 0.359 | 10.36 / 9.25 / 10.36 | 3.75 / 3.75 / 3.87 | 317 / 276 / 276 |
| RELION | 0.133 / 0.121 / 0.118 | 0.135 / 0.121 / 0.120 | 0.181 / 0.166 / 0.162 | 0.302 / 0.290 / 0.289 | 10.79 / 10.79 / 10.79 | 3.70 / 3.70 / 3.75 | 5329 / 3904 / 3888 |
| cryoSPARC | 0.182 / 0.196 / 0.185 | 0.184 / 0.195 / 0.188 | 0.226 / 0.239 / 0.229 | 0.397 / 0.399 / 0.401 | 8.09 / 9.25 / 8.09 | 3.55 / 3.45 / 3.55 | 461 / 363 / 444 |

Reading (band 1, common mask, ahead under both placements): Celeris vs RELION: Celeris ahead (median difference +0.025 docked once, +0.033 per map; Celeris ahead / Celeris ahead); Celeris vs cryoSPARC: cryoSPARC ahead (median difference -0.039 docked once, -0.034 per map; cryoSPARC ahead / cryoSPARC ahead); RELION vs cryoSPARC: cryoSPARC ahead (median difference -0.065 docked once, -0.067 per map; cryoSPARC ahead / cryoSPARC ahead)

### 12708 ROOL RNA nanocage, 1.7 MDa (D4; band 1 3.88-3.1 A, band 2 6.2-3.88 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | Band 1, common mask, docked per map | Band 1, model mask | Band 2, common mask | Map-model FSC 0.5 (A) | relion_postprocess (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|
| Celeris | 0.225 / 0.226 / 0.225 | 0.225 / 0.226 / 0.225 | 0.312 / 0.314 / 0.312 | 0.583 / 0.583 / 0.582 | 3.88 / 3.88 / 3.88 | 3.69 / 3.71 / 3.74 | 257 / 248 / 251 |
| RELION | 0.172 / 0.171 / 0.171 | 0.177 / 0.175 / 0.175 | 0.253 / 0.252 / 0.251 | 0.553 / 0.550 / 0.552 | 4.13 / 4.13 / 4.13 | 3.88 / 3.91 / 3.91 | 1592 / 1764 / 1729 |
| cryoSPARC | 0.233 / 0.233 / 0.233 | 0.231 / 0.232 / 0.233 | 0.324 / 0.324 / 0.325 | 0.589 / 0.589 / 0.589 | 3.85 / 3.85 / 3.85 | 3.69 / 3.69 / 3.69 | 2227 / 1242 / 2531 |

Reading (band 1, common mask, ahead under both placements): Celeris vs RELION: Celeris ahead (median difference +0.054 docked once, +0.050 per map; Celeris ahead / Celeris ahead); Celeris vs cryoSPARC: cryoSPARC ahead (median difference -0.007 docked once, -0.007 per map; cryoSPARC ahead / cryoSPARC ahead); RELION vs cryoSPARC: cryoSPARC ahead (median difference -0.062 docked once, -0.057 per map; cryoSPARC ahead / cryoSPARC ahead)

### 12180 sulfite reductase minimal dimer, 124 kDa (C1; band 1 3.47-2.78 A, band 2 5.56-3.47 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | Band 1, common mask, docked per map | Band 1, model mask | Band 2, common mask | Map-model FSC 0.5 (A) | relion_postprocess (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|
| Celeris | 0.210 / 0.209 / 0.201 | 0.209 / 0.211 / 0.199 | 0.270 / 0.269 / 0.260 | 0.782 / 0.779 / 0.783 | 3.45 / 3.45 / 3.45 | 3.35 / 3.35 / 3.40 | 366 / 367 / 431 |
| RELION | 0.043 / 0.047 / 0.047 | 0.052 / 0.053 / 0.050 | 0.067 / 0.072 / 0.072 | 0.476 / 0.477 / 0.476 | 4.08 / 4.08 / 4.08 | 3.83 / 3.89 / 3.83 | 5531 / 4319 / 5813 |
| cryoSPARC | 0.267 / 0.259 / 0.258 | 0.269 / 0.267 / 0.265 | 0.332 / 0.321 / 0.321 | 0.834 / 0.819 / 0.820 | 3.31 / 3.35 / 3.35 | 3.18 / 3.18 / 3.18 | 822 / 812 / 807 |

Reading (band 1, common mask, ahead under both placements): Celeris vs RELION: Celeris ahead (median difference +0.162 docked once, +0.157 per map; Celeris ahead / Celeris ahead); Celeris vs cryoSPARC: cryoSPARC ahead (median difference -0.050 docked once, -0.058 per map; cryoSPARC ahead / cryoSPARC ahead); RELION vs cryoSPARC: cryoSPARC ahead (median difference -0.212 docked once, -0.215 per map; cryoSPARC ahead / cryoSPARC ahead)

### 10253 TRPV5 W583A in nanodiscs (C1; band 1 3.5-2.8 A, band 2 5.6-3.5 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | Band 1, common mask, docked per map | Band 1, model mask | Band 2, common mask | Map-model FSC 0.5 (A) | relion_postprocess (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|
| Celeris | 0.237 / 0.239 / 0.237 | 0.252 / 0.253 / 0.253 | 0.334 / 0.338 / 0.335 | 0.712 / 0.713 / 0.711 | 3.39 / 3.39 / 3.39 | 3.35 / 3.35 / 3.39 | 352 / 352 / 270 |
| RELION | 0.053 / 0.036 / 0.036 | 0.061 / 0.067 / 0.065 | 0.093 / 0.067 / 0.071 | 0.307 / 0.266 / 0.252 | 7.97 / 8.22 / 8.22 | 3.99 / 3.99 / 3.99 | 9877 / 9609 / 11308 |
| cryoSPARC | 0.193 / 0.190 / 0.185 | 0.195 / 0.192 / 0.194 | 0.280 / 0.276 / 0.270 | 0.666 / 0.661 / 0.654 | 3.52 / 3.52 / 3.52 | 3.39 / 3.39 / 3.39 | 472 / 452 / 420 |

Reading (band 1, common mask, ahead under both placements): Celeris vs RELION: Celeris ahead (median difference +0.201 docked once, +0.188 per map; Celeris ahead / Celeris ahead); Celeris vs cryoSPARC: Celeris ahead (median difference +0.047 docked once, +0.058 per map; Celeris ahead / Celeris ahead); RELION vs cryoSPARC: cryoSPARC ahead (median difference -0.154 docked once, -0.129 per map; cryoSPARC ahead / cryoSPARC ahead)

### Across sets

- Celeris vs RELION: Celeris ahead 8, RELION ahead 1
- Celeris vs cryoSPARC: Celeris ahead 3, cryoSPARC ahead 3, not read 1, within the spread 2
- RELION vs cryoSPARC: RELION ahead 1, cryoSPARC ahead 7, not read 1


Found during the runs (before scoring):
- 10309 (A2A - mini-Gs - Nb35, 137 kDa, detergent micelle, C1; 128,002 particles, box 150 px at 1.07 A): Celeris
  Refine3D at the tag reports 10.03 A on all three seeds, where a fixed-pose reconstruction from the deposited poses
  of the same rows reaches 4.59 A and RELION 5's own final (unmasked) resolution is 5.35 / 5.73 / 5.02 A (seeds
  1-3). A Celeris refinement failure on a small membrane protein; passed on for diagnosis (not debugged in this
  study, the runs stay as they are).
