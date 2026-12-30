# TDI-8304 site renders (Supplementary Fig. S7a, SN 6, record tm2d-ligand)

Three renders of one beta5 active site (chain L of 8UD9) of the human 20S proteasome, EMPIAR-11842, drawn by the
dashboard viewer (web/view.html) with its progressive path tracer through `records/figures/renders/bgal2_site.py`, in
headless Chromium on an RTX 5090 (ANGLE over Vulkan: `--angle vulkan`; on this workstation ANGLE over EGL gave Mesa
llvmpipe, a software renderer). Traced: yes, 512 of 512 samples, denoised, in each render.

| file | map | particles / resolution | contour (0.45 x mean at protein atoms) | surface colour |
|---|---|---|---|---|
| template.png | ModelMap job 010 (apo 4R3O, 3.0 A, 1.0 A/px, C2) = arm T1's template | - | 0.117106 | #E3707C (reference) |
| tm_poses.png | Reconstruct 025 at arm T1's TemplateMatch poses, map.mrc | 37,325 / 3.01 A | 0.006903 | #1F9BC0 (Celeris) |
| final.png | Refine3D 031, arm T1's final map, map.mrc | 37,322 / 2.84 A | 0.007356 | #1F9BC0 (Celeris) |

- Model: 8UD9 on the template frame (the experiment's template/holo_8UD9_on_template.pdb) for template.png; for the
  two arm T1 maps the same model moved by the box centre (149.04 A) and refined as a rigid body by ChimeraX `fitmap`
  (correlation 0.863 / 0.859 at 3 A; rotation 0.004 deg, shift 0.08 A), so that chain L sits at the same site in all
  three maps and one camera shows the same view.
- Level: 0.45 x each map's mean value at the protein atoms of the placed 8UD9 (template 0.2602, 025 0.01534, 031
  0.01635): one rule for a model map and two reconstructions whose sigma levels are not comparable.
- Shown: zone 2.2 A around TDI-8304 (L:301 YRE), Thr1 and Met45 of chain L (8UD9: Met45 in the inhibitor-bound
  conformation), dust rule as the beta-gal details (`--dust 0.2 --dust-a3 50`); ligand carbons #f2b33d, protein
  carbons #b8bec6 (`--carbons '2704:#b8bec6,100000:#f2b33d'`, residue index 2704 = L:301).
- Camera: `--focus L:301 --replay 40,40,2.4328 --span 32` (found by `--orient spread` on L:1, L:45, L:49, L:301);
  1000 x 900 CSS px at scale 2; transparency 0.75, matte, white background, no outlines. The figure script crops
  all three to the union of their content (fractions 0.338, 0.209, 0.8945, 0.735).
- Specs: spec_j010.json, spec_j025.json, spec_j031.json (paths relative to a scratch view-only project whose figs/
  held the three maps and the placed models; the cluster project was only read).

Command (one render):
`python records/figures/renders/bgal2_site.py PROJECT spec_j031.json final.png --angle vulkan --res L:1,L:45,L:301
 --focus L:301 --replay 40,40,2.4328 --span 32 --zone 2.2 --dust 0.2 --dust-a3 50 --rt 512 --width 1000 --height 900
 --scale 2 --carbons '2704:#b8bec6,100000:#f2b33d'`
