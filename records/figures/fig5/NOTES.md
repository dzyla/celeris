# Fig. 5 inputs (<manuscript sources>/short/figscripts/fig5_tm.py --style S4 --layout 4)

- micrograph_113.png, picks_113.json, sources.json: prep_fig5.py from the run at 44a067e5b of record tm2d-audit-044
  (run_real; image 113 of EMPIAR-11544, 1.06 A/px, 40-A Gaussian low-pass, binned 4; picks = the 245 rows with z >= the
  threshold, with their defocus offset dz in A). Panel d without --d3d draws the densest half-size window of it.
- Panels c and e (fig5_tm.py): records/data/tm2d-audit-044-gate58.json (R17 at b3a7e33d5, office RTX 5090, run
  r17g58: stage times, sites, recall by deposited z, seconds per image) and records/data/tm2d-exhaustive-whole-image-044.json
  (image 113: exhaustive search at 44a067e5b, 44,168 s, against image 113's cascade picks of the 44a067e5b run, 15.5 s;
  the b3a7e33d5 run's picks of image 113 are bit-identical, 15.4 s). Re-rendered 2026-12-28 on the office CPU.
- Panel f (fig5_tm.py): records/data/tm2d-vs-classical-044.json (M32 at b3a7e33d5, office RTX 5090, all 281 movies
  read: template route 1,186.2 s, map-model FSC 0.5 2.227 A; classical route 1,008.2 s, 2.288 A). Re-rendered 2026-12-28 on
  the office CPU.
- contours.json: each ligand map of record tm2d-ligand-044 (run at b3a7e33d5, cluster job 97336): j027 the template
  map (ModelMap of apo 4R3O, 1.0 A/px), j030 the Reconstruct at the TemplateMatch poses (34,090 particles, 3.01 A), j033
  the refined map (Refine3D, 34,087 particles, 2.87 A). level = 0.45 x the map's mean value (trilinear) at the polymer
  atoms (no H, no water) of the placed 8UD9; level_panel_a = 0.55 x that mean (the close-ups: 3.23 sd of the template
  map's box, 4.55 sd of the j030 box); sd of the full box and of its non-zero voxels. Computed by
  fig5_place_contours.py (template map: the same levels as the template of the 1cfcef747 run, 0.117106 / 0.143129).
- Placement of 8UD9 (fig5_place_contours.py): the holo model on the template frame (prep_template.py of the run's
  bundle) moved to the map's box centre ((n // 2) x apix) and refined as one rigid body (rotation about its centroid,
  shift; no scale) by maximising the map's mean value at its protein atoms: j030 0.0039 deg / 0.081 A, j033 0.0072 deg /
  0.091 A from the box-centred model. The record's own docking (score_sites.py, an affine with scale 1.002 and the
  other C2 mate) differs from it by 0.25 deg plus the scale (0.31 A r.m.s. over the atoms) after the model's C2
  operator; at it the mean at the atoms is lower (0.01510 against 0.01529 for j030). contours.json keeps both.
- renders/S4/: Celeris Studio scenes, one command script each (*.cxc, Studio's command language), drawn headless in the
  dashboard's Studio page (code at 44a067e5b, Chromium 149 through ANGLE / EGL on one RTX PRO 4000 Blackwell) and path
  traced (512 samples, full lighting) at 2400 x 1800 px (renders_1227/f5g58, 2026-12-27 22:03-22:05, GPU 2 beside
  another job). Maps and models of record tm2d-ligand-044 (run at b3a7e33d5):
  - apo5.cxc: the template map (job 027) with 4R3O's residues (chain Z = 8UD9's chain L) and TDI-8304 of 8UD9
    superposed on the template frame (C-alpha atoms of all subunits);
  - tm6.cxc: the Reconstruct at the TemplateMatch poses (job 030) with 8UD9 placed as above (holo_in_j030.pdb);
  - ov6.cxc: the refined map (job 033), opaque at its 0.45 level, cut at the barrel's centre (front clip at the centre
    of rotation), its surface within 7 A of TDI-8304 coloured orange (colour zone from the drug's atoms of RefineModel's
    model refined into job 033 from the p1.0 start, refine/refined_p1.0.pdb of the run; site1 / site2 of ov_labels.json
    lie within 1 px of those of the 1cfcef747 render).
  Close-ups: residues Thr1, Ala20-Thr21, Met45-Ala49 of beta5 and TDI-8304; each map within 2.0 A of them; one camera
  (orthographic, looking from the drug's centroid side of the pocket residues, the drug's long axis vertical, Met45 up).
- Label anchors: apo_labels.json / tm_labels.json by fig5_label_anchors.py: the anchor atoms (Thr1 OG1, Ala20 CB, Met45
  SD, Ala49 CB, TDI-8304 C27) projected with the camera of the locator render (*_loc.cxc, the same camera and frame as
  the render: LASTEXPORT of the Studio, 70.06 px per A). The locator renders' pure-colour centroids (prep_fig5_locate.py)
  were off for partly hidden atoms (Thr1 OG1 is hidden entirely; the earlier TDI-8304 anchor was the centroid of the
  whole ligand); they are kept as a check. ov_labels.json: prep_fig5_locate.py on ov_loc.png (the two drug copies as
  spheres, unoccluded).
- renders/d3d/ (panel d, fig5_tm.py --d3d): the 245 picks of image 113 placed in 3D. prep_fig5_d3d.py made a project
  with the image and the audit's CTF, TemplateMatch with the audit's settings at 44a067e5b (job 004: 244 of the 245 picks
  identical to the run's own output - positions within 0.0002 A, orientations and defocus offsets equal; one pick 0.22 A,
  0.62 deg and 6.6 A of defocus offset away; z within 1e-4) and PlaceMolecules (job 005; its placement check: r 0.102 at
  the poses for 215 particles, controls mirrored 0.001, transposed 0.003, other hand 0.003, random rotations -0.000,
  z 8.9; in d3d.json); fig5_d3d_render.py drew the scene with the placement renderer (path traced, 512 samples; the
  template's surface low-passed to 30 A at the level enclosing 70 % of the volume of its default surface, 0.000613 =
  2.60 sd of the template map), each copy coloured by depth below the image plane at the picks' median depth, the
  micrograph low-passed to 40 A and 45 % opaque; d3d.json holds the camera and the scale (0.49632 px per A along the
  picture's horizontal, which is the image's x axis).
- picks_113.json: the audit's xy are in A (its xy_a); prep_fig5.py divides them by the pixel size.
