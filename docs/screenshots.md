# Dashboard pages

Screenshots of the Celeris dashboard. They show public data: EMPIAR-10204, EMD-7770 and PDB 6CVM (β-galactosidase), EMPIAR-10076 (assembly intermediates of the bacterial 50S ribosomal subunit), EMPIAR-13339 (tobacco mosaic virus, TMV) and the RELION 5 HIV tomography tutorial. The pages themselves are described in the [user guides](../README.md#documentation).

<p><img src="assets/dashboard_refine3d.jpg" alt="The Celeris dashboard: a 3D refinement of beta-galactosidase at 2.90 Å, the sharpened map drawn by the path tracer, its numbers and the FSC curves" width="100%"><br><sub>3D refinement of β-galactosidase (EMPIAR-10204, D2, 5,105 particles, 2.90 Å corrected masked FSC 0.143), with the job's key numbers and inputs, the sharpened map drawn by the viewer's path tracer, the record of how the half sets were kept apart and the FSC curves.</sub></p>

<table>
<tr>
<td width="50%"><img src="assets/dashboard_project.jpg" alt="Project page with the job list in Flow view and the state of each stage: micrographs, particles, 2D, 3D"><br><sub><b>The project.</b> The state of each stage, the newest results, and the jobs drawn as a flow.</sub></td>
<td width="50%"><img src="assets/dashboard_micrographs.jpg" alt="Motion correction and CTF page: a micrograph next to its power spectrum and fitted CTF"><br><sub><b>Micrographs.</b> Each micrograph with its power spectrum, CTF fit, drift and the selection limits.</sub></td>
</tr>
<tr>
<td><img src="assets/dashboard_class2d.jpg" alt="2D classification page: a gallery of beta-galactosidase class averages with size and resolution per class"><br><sub><b>2D classes.</b> Classes are selected in the gallery, or Celeris proposes a selection.</sub></td>
<td><img src="assets/dashboard_templatematch.jpg" alt="Template matching page in 3D: the micrograph as a plane, each pick at its depth in the ice with its orientation axis as a short vector"><br><sub><b>Template matching.</b> β-galactosidase picks found with the EMDB map EMD-7770, shown at their depths in the ice, each with its orientation axis.</sub></td>
</tr>
<tr>
<td><img src="assets/dashboard_model_edit.jpg" alt="Model page, Edit tab: the map as a mesh in a slab around a residue chosen from the problem list, a 5 Å ruler, refinement tools"><br><sub><b>Model editing.</b> The map as a mesh in a slab, as in Coot. A residue is chosen from the problem list and refined in place, atoms are pulled, and rotamers are stepped through.</sub></td>
<td><img src="assets/dashboard_explorer.jpg" alt="Volume explorer: the density of particle coordinates on two modes beside the map at the pointer, coloured by change from the mean"><br><sub><b>Volume explorer.</b> Three modes of variation of 80,509 particles of the bacterial 50S ribosomal subunit in assembly (EMPIAR-10076); the particles fall into groups along modes 1 and 2. The map shown is the one at the pointer position, coloured by change from the mean. Each mode reports whether it reproduces in both half sets.</sub></td>
</tr>
<tr>
<td><img src="assets/dashboard_helical.jpg" alt="Layer lines card of a TMV 2D classification: class average, sum of power spectra and power spectrum of the sum"><br><sub><b>Helical.</b> Layer lines of tobacco mosaic virus (TMV) segments (EMPIAR-13339), per class or for all segments together.</sub></td>
<td><img src="assets/dashboard_tomo.jpg" alt="Tomogram page: three orthogonal slices of an HIV VLP tomogram with template-matching picks drawn on them"><br><sub><b>Tomography.</b> Template-matching picks on a tomogram of HIV virus-like particles (VLPs) from the RELION 5 tutorial, in three orthogonal slices.</sub></td>
</tr>
<tr>
<td><img src="assets/dashboard_tomo3d.jpg" alt="An HIV tomogram in 3D: the VLP shells as a surface, the picks on them as markers with their orientation"><br><sub><b>Tomogram in 3D.</b> Another tomogram of the same set (TS_43), with the VLP shells as a surface and each pick shown with its orientation.</sub></td>
<td><img src="assets/dashboard_tiltseries.jpg" alt="Tilt-series view: one tilt image with the alignment's gold landmarks, its numbers and its CTF fit"><br><sub><b>Tilt series.</b> The tilt images with the alignment's landmarks, the CTF fit and the values for each tilt.</sub></td>
</tr>
<tr>
<td><img src="assets/dashboard_tomomap.jpg" alt="Subtomogram refinement page: the HIV CA lattice in 3D, coloured by depth, beside its FSC curve"><br><sub><b>Subtomogram refinement.</b> The HIV capsid (CA) lattice from the RELION 5 tutorial at 3.99 Å (C6 symmetry, measured in Celeris's automatic mask), with its FSC curve.</sub></td>
<td></td>
</tr>
</table>

## Maps gallery

The picture at the top of the README, with its full caption.

<p align="center">
  <img src="assets/fig/maps_gallery.webp" alt="Five pictures drawn by the Celeris viewer: beta-galactosidase coloured by chain, a segment of the tobacco mosaic virus helix with its RNA, the TRPV1 channel seen down its four-fold axis, the HIV-1 Gag lattice over half of a virus-like particle, and ribosomes placed above a yeast lamella image by template matching" width="100%">
  <br><sub>Maps made by Celeris from public data and drawn by the dashboard viewer (TRPV1 by its raster renderer, the
  others by its path tracer). Top, left to right: β-galactosidase (EMPIAR-10204, D2, 5,105 particles; density-modified
  map, 2.63 Å by the cross-validated FSC, 2.90 Å before; coloured by the chains of the fitted model PDB 6CVM); tobacco
  mosaic virus (EMPIAR-13339, helical refinement of 8,944 segments, 2.12 Å; a 120 Å segment seen from one end, the
  genomic RNA pink, coloured by the fitted model PDB 6SAE); TRPV1 in a nanodisc (EMPIAR-10059, 311,070 particles, C4,
  2.76 Å; the local-resolution-filtered map, each subunit in its own colour, fitted model PDB 3J5P). Bottom: HIV-1 Gag
  lattice (RELION 5 tutorial, EMPIAR-10164; the CA hexamer of the subtomogram average, 21,346 particles, C6, 3.41 Å by
  RELION's shell rule in RELION's FSC mask; 3.32 Å by RELION's shell rule (3.302 / 3.300 Å interpolated, Celeris /
  RELION), 8,997 particles selected by fit), placed at the refined poses of the 378 particles on one half of one virus-like particle); ribosomes found by 2D template matching in a yeast lamella image (EMPIAR-11544; the 249 picks of
  one image, each drawn at its found pose and height as the reconstruction from 2,228 picks at the template-matching
  poses - 4.93 Å inside the template's 3.5 Å search band, so the template shapes it; 11.1 Å by FSC 0.5 against
  EMD-4474 - 60S cyan, 40S
  amber; the nucleus is the empty area in front). Unless stated otherwise, a resolution is the corrected masked FSC
  0.143 of the refinement drawn. Each count is that of the run drawn; the measurements below use other runs and
  selections of some of these data sets, with their own counts.</sub>
</p>
