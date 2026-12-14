# Fig. 5 inputs (the manuscript's figure script fig5_tm.py, --style S4 --layout 4)

- micrograph_113.png, picks_113.json, sources.json: prep_fig5.py from the release-candidate run of record tm2d-audit-rc
  (image 113 of EMPIAR-11544, 1.06 A/px, 40-A Gaussian low-pass, binned 4; picks = rows with z >= the threshold, with
  their defocus offset dz in A). Panel d draws the densest half-size window of it.
- contours.json: each ligand map's contour of record tm2d-ligand (0.45 x its mean value at the protein atoms of the docked
  8UD9) and the map box's standard deviation. Panel a uses 0.55 x that mean (the level x 0.55 / 0.45; 4.6 sd of the
  Celeris map's box, 3.2 sd of the template map).
- renders/S4/: Celeris Studio scenes, one command script each (*.cxc, Studio's command language), drawn headless in the
  dashboard's Studio page and path traced (512 samples, full lighting) at 2400 x 1800 px; *_loc.cxc draws the label
  anchors (Thr1 OG1, Ala20 CB, Met45 SD, Ala49 CB, TDI-8304 C27) as flat spheres of one colour each with the same camera,
  and prep_fig5_locate.py turns them into *_labels.json (pixel centroids). Maps and models of record tm2d-ligand:
  - apo5.cxc: the template map (ModelMap of apo 4R3O, job 010, 1.0 A/px) with 4R3O's residues (chain Z = 8UD9's chain L)
    and TDI-8304 of 8UD9 superposed on the template frame (C-alpha atoms of all subunits);
  - tm6.cxc: the Reconstruct at the TemplateMatch poses (job 025, 3.01 A) with 8UD9 placed as a rigid body (the record's
    placement, rotation 0.004 deg / shift 0.08 A from the box-centred model);
  - ov6.cxc: the refined map (job 031, 2.84 A), opaque, cut at the barrel's centre (front clip at the centre of rotation),
    its surface within 7 A of TDI-8304 coloured orange (colour zone from the drug's atoms of the model refined into it).
  Close-ups: residues Thr1, Ala20-Thr21, Met45-Ala49 of beta5 and TDI-8304; each map within 2.0 A of them; one camera
  (orthographic, looking from the drug's centroid side of the pocket residues, the drug's long axis vertical, Met45 up).
- renders/d3d/ (panel d, fig5_tm.py --d3d): the 251 picks of image 113 placed in 3D. prep_fig5_d3d.py makes a project with
  the image and the audit's CTF, TemplateMatch with the audit's settings at the release-candidate code (the same 251 picks
  as tm2d-audit-rc: positions within 0.002 A, angles within 0.003 deg, defocus offsets within 0.7 A) and PlaceMolecules (its
  placement check: r 0.100 at the poses, controls <= 0.003, z 8.5; in d3d.json); fig5_d3d_render.py draws the scene with the
  placement renderer (path traced, 512 samples; the template's surface low-passed to 30 A at the level enclosing 70 % of
  the volume of its default surface, 0.000613 = 2.60 sd of the template map), each copy coloured by depth below the image plane at the picks' median
  depth, the micrograph low-passed to 40 A and 45 % opaque; d3d.json holds the camera and the scale (0.49632 px per A along
  the picture's horizontal, which is the image's x axis).
- picks_113.json: the audit's xy are in A (its xy_a); prep_fig5.py divides them by the pixel size.
