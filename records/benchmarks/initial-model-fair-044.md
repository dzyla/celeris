# Initial-model comparison for the 0.4.4 manuscripts (S90): both programs' starts through the same two refinements

Protocol, sets, scores, the "right" / "usable" rule and deviations 1-6: records/benchmarks/initial-model-fair-2026-11.md
(unchanged). Data: records/data/initial-model-fair-044.json (rows and per-set counts; `totals`).

## What ran

- Celeris InitialModel starts (seeds 0-2 per set; csbench sets also the defaults arm) and Celeris Refine3D of every
  start at 1cfcef747 (row-90 bundle, cluster job 96774-96783). These are the starts the release 44a067e5b makes: between
  the two commits InitialModel changed only in the projection matching's shift range of the particle start, and that
  range, recomputed from each start's Class2D table under both rules, is the same for all 30 particle starts (the 9
  csbench class starts read none): records/data/initial-model-fair-044-startcheck.json. Celeris Refine3D is unchanged
  between the two commits for these runs (the only refinement-core change records the working box when a GPU runs out
  of memory at the smallest footprint, which none of these runs did).
- cryoSPARC v5.0.6 Homogeneous Refinement (defaults with the set's symmetry, random_seed 1) of the 39 Celeris starts,
  on the record's particle export (md5-identical .star), one job at a time on one RTX PRO 4000 Blackwell, by the
  record's dispatcher (cryosparc-tools; a separate project, new jobs only). The cryoSPARC refinements of cryoSPARC's own
  starts are the record's (their inputs are unchanged).
- Scoring at 44a067e5b (cluster job 97393): scripts/im_fair.py score (the deposited model docked into every map, both
  hands) and scripts/im_fair_table.py (one half-map resolution rule for both programs' maps). Harness:
  <development scripts>/spa044/s90/.

## Result

| Arm | usable (right under both) | right after Celeris Refine3D | right after cryoSPARC homogeneous |
|---|---|---|---|
| Celeris InitialModel, pre-registered arm (10 sets x 3 seeds) | 19 / 30 | 20 / 30 | 19 / 30 |
| Celeris InitialModel, default settings (csbench defaults arm + panel) | 22 / 30 | 23 / 30 | 22 / 30 |
| cryoSPARC ab initio (EMPIAR-10216 listed apart) | 10 / 15 | 10 / 15 | 10 / 15 (+ 10216 right) |

Per set (usable): bgal 3 / 3 (defaults 3 / 3), t20s 0 / 3 (defaults 3 / 3), hcn1 3 / 3 (3 / 3), EMPIAR-10025 3 / 3,
10028 3 / 3, 10097 3 / 3, 10216 3 / 3, 10345 1 / 3, 10444 0 / 3, 10671 0 / 3; cryoSPARC as in the 2026-11 record.

Reading:
- EMPIAR-10345 seed 1 is right under both refinements, at the rule's edge: map-model FSC 0.5 11.89 A (Celeris
  Refine3D, half-map 16.14 A) and 9.79 A (cryoSPARC, half-map 10.19 A), 12-8 A band mean 0.27 / 0.45. The 13.18 A
  (half-map 22.79 A, not right) of the table90 CPU scoring is of a different map, the Refine3D map of the run at
  bd66951354 (other half-map md5s; Refine3D reported 22.79 A there against 19.37 A for this map). The release scorer
  reproduces 11.89 A on the 1cfcef747 map (cluster job 97393 at 44a067e5b; docking flipped, rotation 133.389 deg, scale
  1.006). The other two 10345 seeds and the cryoSPARC start are not right under either refinement.
- EMPIAR-10444 seed 0 is right after Celeris Refine3D (6.75 A, within 2 x 3.39 A), not after cryoSPARC homogeneous
  (10.50 A, half-map 4.43 A); as in the 1cfcef747 scoring.
- EMPIAR-10671: no start of either program is right under either refinement.
- The t20s pre-registered starts (stored non-default settings: 40 rounds, 1 start, from classes) are wrong in all
  three seeds under both refinements; the default settings are right in all three.

## Full table (map-model FSC 0.5 in A / mean map-model FSC 12-8 A; half-map resolution by the one rule)


### bgal

| Start | Initial map: map-model FSC 0.5 (A) / 12-8 A mean | Celeris Refine3D | cryoSPARC homogeneous |
|---|---|---|---|
| cs_ab1 | 10.38 / 0.40 (mirror) | 3.01 / 0.90; half-map 3.03 A; right (mirror) | 3.02 / 0.90; half-map 3.06 A; right (mirror) |
| cs_ab2 | 11.61 / 0.14 (mirror) | 3.74 / 0.64; half-map 3.25 A; right (mirror) | 3.95 / 0.63; half-map 3.32 A; right (mirror) |
| cs_ab3 | 11.59 / 0.14 | 3.69 / 0.64; half-map 3.32 A; right | 3.97 / 0.63; half-map 3.35 A; right |
| im_s0 | 5.69 / 0.89 (mirror) | 3.00 / 0.90; half-map 3.03 A; right (mirror) | 3.02 / 0.90; half-map 3.03 A; right (mirror) |
| im_s1 | 5.69 / 0.89 | 3.01 / 0.90; half-map 3.01 A; right | 3.02 / 0.90; half-map 3.03 A; right |
| im_s2 | 5.69 / 0.89 (mirror) | 3.00 / 0.90; half-map 3.03 A; right (mirror) | 3.02 / 0.90; half-map 3.03 A; right (mirror) |
| imd_s0 | 5.69 / 0.89 | 3.00 / 0.90; half-map 3.03 A; right | 3.02 / 0.90; half-map 3.03 A; right |
| imd_s1 | 5.69 / 0.89 (mirror) | 3.00 / 0.90; half-map 3.03 A; right (mirror) | 3.02 / 0.90; half-map 3.06 A; right (mirror) |
| imd_s2 | 5.69 / 0.89 | 3.00 / 0.90; half-map 3.03 A; right | 3.02 / 0.90; half-map 3.03 A; right |

### t20s

| Start | Initial map: map-model FSC 0.5 (A) / 12-8 A mean | Celeris Refine3D | cryoSPARC homogeneous |
|---|---|---|---|
| cs_ab1 | 12.52 / 0.15 (mirror) | 7.12 / 0.60; half-map 3.38 A; not right (mirror) | 7.09 / 0.60; half-map 3.51 A; not right (mirror) |
| cs_ab2 | 11.52 / 0.27 (mirror) | 3.37 / 0.85; half-map 3.10 A; right (mirror) | 3.35 / 0.86; half-map 3.18 A; right (mirror) |
| cs_ab3 | 115.85 / -0.00 (mirror) | 129.05 / 0.02; half-map 7.15 A; not right (mirror) | 126.76 / 0.10; half-map 6.64 A; not right (mirror) |
| im_s0 | 51.37 / 0.08 | 114.82 / 0.02; half-map 3.68 A; not right (mirror) | 109.51 / 0.01; half-map 3.75 A; not right (mirror) |
| im_s1 | 51.96 / 0.06 | 112.50 / 0.02; half-map 3.68 A; not right (mirror) | 110.80 / 0.00; half-map 3.68 A; not right (mirror) |
| im_s2 | 96.14 / 0.04 (mirror) | 44.90 / 0.13; half-map 4.30 A; not right (mirror) | 45.46 / 0.10; half-map 7.15 A; not right (mirror) |
| imd_s0 | 5.97 / 0.80 | 3.37 / 0.85; half-map 3.10 A; right | 3.35 / 0.86; half-map 3.18 A; right |
| imd_s1 | 5.97 / 0.80 | 3.32 / 0.85; half-map 3.10 A; right | 3.35 / 0.86; half-map 3.18 A; right |
| imd_s2 | 5.97 / 0.80 (mirror) | 3.37 / 0.85; half-map 3.10 A; right (mirror) | 3.35 / 0.86; half-map 3.18 A; right (mirror) |

### hcn1

| Start | Initial map: map-model FSC 0.5 (A) / 12-8 A mean | Celeris Refine3D | cryoSPARC homogeneous |
|---|---|---|---|
| cs_ab1 | 11.28 / 0.25 (mirror) | 3.62 / 0.88; half-map 3.74 A; right (mirror) | 3.98 / 0.88; half-map 4.27 A; right (mirror) |
| cs_ab2 | 10.98 / 0.26 (mirror) | 3.63 / 0.88; half-map 3.70 A; right (mirror) | 3.96 / 0.88; half-map 4.27 A; right (mirror) |
| cs_ab3 | 10.96 / 0.29 | 3.62 / 0.88; half-map 3.70 A; right | 3.99 / 0.88; half-map 4.32 A; right |
| im_s0 | 5.96 / 0.85 | 3.69 / 0.87; half-map 3.74 A; right | 4.00 / 0.86; half-map 4.32 A; right |
| im_s1 | 5.95 / 0.86 | 3.65 / 0.88; half-map 3.74 A; right | 3.98 / 0.88; half-map 4.27 A; right |
| im_s2 | 5.95 / 0.86 | 3.65 / 0.88; half-map 3.74 A; right | 4.00 / 0.88; half-map 4.27 A; right |
| imd_s0 | 5.97 / 0.86 (mirror) | 3.64 / 0.88; half-map 3.74 A; right (mirror) | 3.98 / 0.88; half-map 4.27 A; right (mirror) |
| imd_s1 | 5.96 / 0.84 (mirror) | 3.67 / 0.86; half-map 3.78 A; right (mirror) | 3.97 / 0.87; half-map 4.27 A; right (mirror) |
| imd_s2 | 6.03 / 0.86 (mirror) | 3.64 / 0.88; half-map 3.74 A; right (mirror) | 4.00 / 0.87; half-map 4.27 A; right (mirror) |

### 10025

| Start | Initial map: map-model FSC 0.5 (A) / 12-8 A mean | Celeris Refine3D | cryoSPARC homogeneous |
|---|---|---|---|
| cs_c1 | 12.88 / 0.10 (mirror) | 2.79 / 0.89; half-map 2.67 A; right (mirror) | 2.82 / 0.89; half-map 2.76 A; right (mirror) |
| im_s0 | 5.74 / 0.86 (mirror) | 2.78 / 0.89; half-map 2.69 A; right (mirror) | 2.81 / 0.89; half-map 2.71 A; right (mirror) |
| im_s1 | 5.74 / 0.86 | 2.79 / 0.89; half-map 2.69 A; right | 2.81 / 0.89; half-map 2.76 A; right |
| im_s2 | 5.74 / 0.85 | 2.78 / 0.89; half-map 2.69 A; right | 2.82 / 0.89; half-map 2.71 A; right |

### 10028

| Start | Initial map: map-model FSC 0.5 (A) / 12-8 A mean | Celeris Refine3D | cryoSPARC homogeneous |
|---|---|---|---|
| cs_c1 | 12.23 / 0.13 (mirror) | 4.42 / 0.83; half-map 4.16 A; right (mirror) | 4.62 / 0.83; half-map 4.43 A; right (mirror) |
| im_s0 | 5.97 / 0.82 (mirror) | 4.41 / 0.83; half-map 4.19 A; right (mirror) | 4.62 / 0.83; half-map 4.43 A; right (mirror) |
| im_s1 | 5.97 / 0.82 | 4.42 / 0.83; half-map 4.16 A; right | 4.62 / 0.83; half-map 4.43 A; right |
| im_s2 | 5.97 / 0.82 | 4.42 / 0.83; half-map 4.19 A; right | 4.62 / 0.83; half-map 4.43 A; right |

### 10097

| Start | Initial map: map-model FSC 0.5 (A) / 12-8 A mean | Celeris Refine3D | cryoSPARC homogeneous |
|---|---|---|---|
| cs_c1 | 11.08 / 0.15 | 3.40 / 0.80; half-map 3.19 A; right | 3.71 / 0.78; half-map 3.49 A; right |
| im_s0 | 6.04 / 0.77 (mirror) | 3.43 / 0.81; half-map 3.29 A; right (mirror) | 3.47 / 0.82; half-map 3.42 A; right (mirror) |
| im_s1 | 5.86 / 0.80 (mirror) | 3.37 / 0.82; half-map 3.26 A; right (mirror) | 3.48 / 0.81; half-map 3.42 A; right (mirror) |
| im_s2 | 5.85 / 0.80 (mirror) | 3.37 / 0.82; half-map 3.22 A; right (mirror) | 3.48 / 0.81; half-map 3.46 A; right (mirror) |

### 10216

| Start | Initial map: map-model FSC 0.5 (A) / 12-8 A mean | Celeris Refine3D | cryoSPARC homogeneous |
|---|---|---|---|
| cs_c1 | 22.58 / 0.14 | - | 2.17 / 0.82; half-map 2.22 A; right |
| im_s0 | 5.72 / 0.81 | 2.12 / 0.82; half-map 2.21 A; right | 2.16 / 0.82; half-map 2.21 A; right |
| im_s1 | 5.72 / 0.81 | 2.12 / 0.82; half-map 2.21 A; right | 2.17 / 0.82; half-map 2.18 A; right |
| im_s2 | 5.72 / 0.81 (mirror) | 2.13 / 0.82; half-map 2.21 A; right (mirror) | 2.17 / 0.82; half-map 2.16 A; right (mirror) |

### 10345

| Start | Initial map: map-model FSC 0.5 (A) / 12-8 A mean | Celeris Refine3D | cryoSPARC homogeneous |
|---|---|---|---|
| cs_c1 | 31.22 / 0.01 | 35.50 / 0.02; half-map 22.79 A; not right | 36.42 / 0.03; half-map 21.52 A; not right |
| im_s0 | 24.16 / -0.01 | 23.50 / 0.02; half-map 22.79 A; not right | 21.86 / -0.00; half-map 20.39 A; not right |
| im_s1 | 12.55 / 0.18 (mirror) | 11.89 / 0.27; half-map 16.14 A; right (mirror) | 9.79 / 0.45; half-map 10.19 A; right (mirror) |
| im_s2 | 25.14 / -0.01 | 37.36 / 0.03; half-map 22.79 A; not right | 41.76 / 0.02; half-map 21.52 A; not right |

### 10444

| Start | Initial map: map-model FSC 0.5 (A) / 12-8 A mean | Celeris Refine3D | cryoSPARC homogeneous |
|---|---|---|---|
| cs_c1 | 20.13 / 0.04 (mirror) | 7.59 / 0.69; half-map 3.43 A; not right (mirror) | 20.26 / 0.48; half-map 5.22 A; not right (mirror) |
| im_s0 | 7.12 / 0.66 | 6.75 / 0.71; half-map 3.39 A; right | 10.50 / 0.51; half-map 4.43 A; not right |
| im_s1 | 7.70 / 0.61 (mirror) | 6.92 / 0.67; half-map 3.43 A; not right (mirror) | 20.06 / 0.43; half-map 6.93 A; not right (mirror) |
| im_s2 | 7.82 / 0.61 | 7.05 / 0.66; half-map 3.43 A; not right | 18.96 / 0.41; half-map 6.25 A; not right |

### 10671

| Start | Initial map: map-model FSC 0.5 (A) / 12-8 A mean | Celeris Refine3D | cryoSPARC homogeneous |
|---|---|---|---|
| cs_c1 | 18.50 / -0.07 | 7.91 / 0.61; half-map 3.88 A; not right (mirror) | 23.19 / 0.04; half-map 7.86 A; not right (mirror) |
| im_s0 | 35.64 / 0.05 | 37.17 / 0.01; half-map 7.29 A; not right (mirror) | 25.50 / 0.04; half-map 8.08 A; not right |
| im_s1 | 34.29 / 0.06 (mirror) | 38.20 / 0.03; half-map 7.29 A; not right (mirror) | 29.39 / 0.01; half-map 7.86 A; not right |
| im_s2 | 26.60 / 0.11 (mirror) | 28.72 / 0.05; half-map 6.36 A; not right | 12.39 / 0.33; half-map 7.86 A; not right (mirror) |
