# Jobs and tools shared by every pipeline

The single-particle, negative-stain, helical and sub-tomogram averaging pipelines all produce maps and particle
selections, and these are handled by the same jobs and dashboard tools. This page describes them: masks, sharpening,
density modification, local resolution, maps from other sources, validation, selections, comparison of jobs, presets,
export, reports, the audit trail and signed records, the queue and compute resources, the 3D viewer and the run log.

The pipeline guides: [single particle](guide-spa.md), [negative stain](guide-negative-stain.md),
[helical](guide-helical.md), [tomography / STA](guide-sta.md). For a first session on public data, see the
[tutorials](guide-tutorial.md).

The top bar holds the project's name, the resource indicator, the queue, the Project menu, **New job** and a ⋯ menu
with Results, **End to end** and **Live** (Enter or ↓ opens a menu, ↑ ↓ move, Esc closes it; the ⋯ turns green while a
live session runs). In a window narrower than 900 px the job list is folded away so the page starts at the top:
*☰ Jobs* at the left of the top bar (or a swipe from the window's left edge) opens it over the page, and choosing a job,
Esc or a tap beside the list closes it. The page remembers whether it was open.

One dashboard serves several projects at the same time. Each browser tab shows its own project, and opening another
project in one tab (Project → Open a project…) changes nothing in the other tabs. When the dashboard serves more than
the project of the tab, the top bar shows a list of the projects it serves (*N projects open*), each with its running,
queued and waiting jobs and whether a Live session runs. Choosing a project there shows it in this tab, ↗ shows it in
a new tab, and ✕ closes it in this dashboard; closing is refused while the project has jobs that are queued, waiting
or running, or a running Live session, unless it is confirmed. The queue, the Live sessions and the catalog backups run
for every served project at once, and the projects share this machine's GPUs through the GPU ledger
([GPU locks](gpu-locks.md)) as jobs of different dashboards do. A project stays served while a tab shows it or while
it has queued, waiting or running jobs or a running Live session; one that no page has asked about for ten minutes
(`CELERIS_PROJECT_KEEP_S`, in seconds) and that has nothing to run is closed, except the project opened last. A
dashboard serves at most eight projects (`CELERIS_MAX_PROJECTS`); a further one is refused with a message until one is
closed. A request that names no project (a script calling the dashboard's address, or an MCP client) acts on the
project opened last. After a restart (an update, `--replace`, or a start after the dashboard
ended unexpectedly), the dashboard serves again every project that had queued, waiting or running jobs or a running
Live session. A project that another dashboard on this computer serves is not opened; the refusal links to that
dashboard.

**End to end** (⋯ menu of the top bar) shows a project's processing chain from movies to the final map on one page.
For each stage it lists the number of items kept, the run time, the key number and any warnings. Other jobs appear as
branches under their stage.

## Download from EMPIAR

New job → **Download from EMPIAR** (Movies & micrographs group) downloads files of a public EMPIAR (Electron Microscopy
Public Image Archive) entry to this machine. The job runs on the CPU beside other jobs and does not use a GPU.

- `entry`: the entry number (10204 or EMPIAR-10204). *Look up* shows the title, the data description given by EMPIAR
  and by the linked EMDB (Electron Microscopy Data Bank) entry (pixel size, voltage, spherical aberration Cs, total dose,
  detector) and the entry's folders. Opening a folder lists its files; ticking folders fills `files`.
- `files`: folders (data) or patterns (data/*.tif, **/*gain*), comma-separated. Empty means the whole entry. `exclude`
  leaves files out. `first_n` keeps only the first N movies of the selection, sorted by name, together with the gain
  reference and the other small files. Three movies of a data set are sufficient for a test before downloading the
  whole entry.
- `best_n` instead keeps the N best movies or micrographs, ranked by the entry's own metadata named in `rank_by`: the
  deposited RELION star files, e.g. data/classX_particles.star or data/micrographs_ctf.star. A particle star file ranks
  micrographs by their number of particles, i.e. by what remained after the authors' processing. A micrograph star
  file contributes each micrograph's CTF (contrast transfer function) fit resolution, which orders micrographs with equal
  particle counts (finest first). These files are downloaded first and kept, and the job's ranking.csv lists the rank
  of every micrograph. On EMPIAR-10489, the best 1000 of 4,887 micrographs contain 14,884 of the 39,687 particles of
  its two final classes ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/guide-shared-measurements.md)).
- `dest`: empty means downloads/EMPIAR-<id> in the project (not data/, which a purge empties). Any other folder, e.g. on
  another disk, may be given. The entry's folder structure is kept below it. The form compares the size of the
  selection with the free space at the destination. The job checks the space again before downloading and, if it is
  insufficient, fails with the amount required. A margin of 2 % is added because the EBI listing rounds file sizes.
- `method`:
  - https (default) downloads over `connections` parallel connections and splits large files into parts, so that the
    transfer is not limited by the speed of a single connection. A part that fails over https several times is
    downloaded over FTP instead (`ftp_fallback`).
  - ftp downloads every file over FTP, for networks on which https downloads fail.
  - aspera uses an ascp program (`ascp`) and the key file referred to in EMPIAR's FAQ (`aspera_key`), both supplied by
    the user; Celeris does not download either. It runs ascp with resume enabled, with the login (`aspera_user`) and
    rate (`aspera_rate`) given in the FAQ, one ascp process per folder, and shows the command on the job page.
- Every file is checked by its size. Where the entry publishes checksum files (md5 / sha), these are downloaded as well
  and each file is checked against them. A file with a mismatching checksum is removed and named in the log. Where
  there is no checksum, image files are read through: every page of a TIFF movie is decoded, the TIFF structure and
  page list of an EER movie are read (its compressed frames are not decoded), and an MRC file
  must be at least as long as its header describes (bytes after the data, a header without the `MAP ` label and
  IMOD's 4-bit mode 101 are accepted), with its last section readable. A size match alone does not detect damaged
  compressed data. A partial file resumes only when the host's copy is the one its bytes came from (If-Range with the
  ETag or Last-Modified of the answer that brought them); otherwise it is fetched from the start. A folder holds one
  entry's download: another entry is refused there. A file that fails is fetched again, also when a later
  download finds it damaged in the folder. Partial files are kept as .part, with a record of the parts already
  downloaded; a .part file without that record (left by another program) is fetched again from
  the start, because nothing shows that it holds no gaps. The modification times of downloaded files are not changed.
- *Stop* keeps the files received so far. *Resume* continues the same job from the partial files. Verified files are
  not downloaded again, and partial files are compared with the server (size, ETag) before the download continues.
- During the download the page shows bytes, files, transfer rate, the estimated time remaining and the files in
  progress. When the job has finished, it lists the metadata, the manifest (EMPIAR-<id>_manifest.json in the
  destination and in the job: path, size and the check applied to each file) and the next steps:
  - **Import movies**, filled with the movies' folder and pattern. The gain reference is found beside the movies.
  - **Motion correction & CTF** on that Import job, filled with the pixel size, voltage, Cs and total dose stated by
    EMPIAR / EMDB (and with the gain reference when the download contains exactly one). These values are marked
    *from EMPIAR* in the form. Check them against the publication: deposited values are sometimes given per frame or
    for another binning.
  - **Import a map**, filled with the linked EMDB map.

  The particle size and the symmetry are never filled in. *Add to sample* copies the EMDB / PDB entries to the
  project's sample record, and only when clicked.

From Python: `prj.download_empiar(entry="10204", files="data", first_n=3)` (the call waits for the job; `wait=False`
returns at once). From the command line: `celeris empiar 10204 -o folder --files data --first 3` (no project needed;
`--list` shows the folders, `--info` the metadata). MCP: `empiar_entry` (metadata, folders and the size of a
selection), then `download_empiar`.

## Sample information

The sample record describes the specimen once per project. Job forms, checks and the publication report use it. It
opens from the chip next to the project name in the top bar (not shown in windows under 600 px wide), as a drawer over the current page (a job form being
filled in is left unchanged), or from *Project → Sample…* as a page of its own. Sections can be folded, and each field
has a short description of its purpose.

- *Identity*: name, a one-line description, organism, expression system, particle type (soluble, membrane protein,
  filament, virus, in situ), membrane mimetic (detergent, nanodisc ...) and notes.
- *Composition*: one row per component (entity) with name, chains, copies, kind (protein, DNA, RNA), UniProt id and
  sequence (one-letter codes or FASTA; *seq* opens it). The mass is computed from the sequence using average residue
  masses and agrees with UniProt's within 0.1 %. A component without a sequence takes a typed mass. Ligands, cofactors,
  glycans and ions have rows of their own. The total mass and the expected volume (1.21 Å³ per Da for protein) are
  updated as values are entered.
- *Shape*: the symmetry and the helical rise / twist as stated by the user, the particle diameter (the size seen in
  most views, used by the pickers) and the longest dimension (used for the box and masks). *Measure* reads both from a
  map job or a model (a PDB or AlphaFold id from the references). The solvent fraction of a box of any size is computed
  from the expected volume.
- *References*: PDB, EMDB, UniProt and AlphaFold DB ids and publications (DOI). *Fetch* next to an id reads the public
  record (RCSB, EMDB, UniProt, AlphaFold DB), only when clicked, and fills empty fields: sequences, component names,
  chains and copies, organism, ligands and the ids in the other databases. The symmetry of the deposited assembly and
  the resolution and recommended contour level of the EMDB map are listed under the ids. The symmetry has a *Use*
  button and is never copied automatically. Nothing is saved until *Save* is pressed. Fetched records are stored in the
  project's `models/metadata/` folder.
- *Data collection*: voltage, Cs, pixel size, dose, frames, movies and detector, read from the project's Import and
  Motion correction & CTF jobs, plus fields that only the user can fill in (microscope, grid, vitrification).

Where the record is used:

- A new *Pick particles* or *Pick by hand* form starts with the sample's diameter as `diameter_a`, an *Extract* form
  with its longest dimension as `particle_a`, and a *2D classification* form with a mask of 1.25 × the longest
  dimension. This applies only while the field still holds its default. The value is marked in the same way as a
  negative-stain default and can be changed.
- Size, model, map, chain and component fields have a small *from sample ▾* menu with the sample's values: the whole
  complex or one component (for example the Fab of a Fab complex, or one subunit, for a focused refinement, a mask or
  the fitting of one chain), the PDB and AlphaFold ids as the model (downloaded once into `models/`), the EMDB ids for
  *Import a map*, and a component's chains for *Fit model into map*, *Refine model in map* and *Map from model*.
  *See or change the sample…* at the foot of the menu opens the drawer.
- Structor's default *sample* follows the sample's point group and shows the group it will use. Click *Use sample
  symmetry (C3)* to put the stated group in the field and pin it for the job. Other symmetry fields and the helical
  rise and twist use the chip when clicked.
- *Create mask*: *from sample ▾* on the threshold sets the level at which the low-pass filtered map encloses the
  expected volume of the sample (or of one component). The mask then grows by its edge settings. The finished mask,
  and the mask of a *Sharpen* job, report the fraction of the expected volume they enclose. Both are indications only
  and change no default.
- Model reports (*Map vs model validation*, *Fit model into map*, *Refine model in map*) compare each chain with the
  sample's sequences: sequence identity, substituted residues (E334V: the sample's residue, its number in the model,
  the model's residue), residues missing from the model and additional residues. `sequence_components` restricts the
  comparison to selected components.
- The header of the Results page and the publication report (methods.md, a Sample section before Methods) show the
  name, composition, mass, stated symmetry and references.

The same record can be read, changed and fetched from Python and from the MCP server: see "The sample" in
[the Python API](python-api.md).

## Masks

A mask marks the part of the box that holds the particle, or the part of it a job should look at. Refinements use a
soft solvent mask to measure the FSC and to suppress noise outside the particle; a focused refinement, a particle
subtraction or a variability analysis uses a mask around one part. Refinements make their own solvent mask (see the end
of this section), so a **Create mask** job is needed for a fixed mask, a focused mask, or a mask that removes a part such
as a detergent micelle. The [masks and sharpening wiki page](wiki/masks-sharpening.md) explains why the edge must be
soft and how a mask changes the FSC.

**Create mask** (`MaskCreate`) runs on any job with a map. The map is low-pass filtered (`lowpass_a`; 0 = 1.5 × its
resolution, at least 8 Å, and at most a quarter of the box width unless that is below 15 Å), thresholded (`threshold`;
0 = automatic, at `sigma_level` × the noise level measured from the difference of the half maps), extended by 3 Å
(`extend_a`) and given a 6 Å cosine edge (`soft_a`). Pieces smaller than 5 % of the largest piece are removed
(`keep_frac`). For focused work:

- the page shows the density divided into segments (`n_segments`), and `segments` keeps selected ones;
- `include` / `exclude` add or remove regions ("sphere x y z r" or "box x0 y0 z0 x1 y1 z1", in Å from the box corner);
- the preset **Everything else (for subtraction)** (`invert`) masks everything outside the density;
- `max_pieces` keeps only the largest pieces, `fill_holes` closes internal cavities, and `within` restricts the mask to
  regions (also "cylinder x y r z0 z1", along z).

### Masks from the local resolution

*From local resolution* (`local_res_mask`) builds the mask from a local-resolution map instead of the threshold alone.
The map is the source job's own (a refinement with `local_res` on, a class of a 3D classification, or a Sharpen job of
the map); without one it is measured from the half maps when the job runs (about 1 s for a 240-pixel box on the CPU).
A map with neither a local-resolution map nor half maps is refused. `local_res_map` names another job or an .mrc file.
Three purposes, each with a built-in preset:

- **Most solid part (local resolution)** (`core`): inside the usual mask, the best-resolved share of its volume
  (`local_res_percent`, default 50 %, or every voxel at or better than `local_res_cut` Å), for a focused refinement of
  the rigid core.
- **Most variable part (local resolution)** (`variable`): the worst-resolved share (default 30 %), grown by 6 Å in the
  preset so that it can serve as a focus mask. Poor local resolution indicates flexibility or partial occupancy, and a
  detergent micelle is also poorly resolved; the local resolution does not distinguish these causes. A Modes3D job
  given as *Variability from* (`variability`) replaces the local resolution by the variance that its reproducible modes
  (half-set |cc| of at least 0.5) give each voxel; a Modes3D job without a reproducible mode is refused.
- **Whole particle for Modes3D (local resolution)** (`whole`): each region of the map is low-pass filtered to its own
  local resolution before the threshold, each filter measured against its own noise level, so that weak, poorly
  resolved density which a single threshold drops is kept. Everything the usual mask contains stays in. This is the
  mask to give Modes3D.

Pieces of the solid or variable part smaller than `local_res_min_a3` (10,000 Å³) are removed, and `max_pieces` applies
to that part. The job page reports the volume of the part as a percentage of the usual mask, the mean local resolution
inside and outside it, and draws the histogram of local resolution in the usual mask with the cut. On a CB1–G-protein
complex (EMPIAR-10288, 3.51 Å, 6N4B fitted) the solid half held 94.8 % of the model's atoms (the usual mask 97.0 %) at a
mean local resolution of 3.35 Å against 7.2 Å outside it; the variable part (the default 30 % of the mask) was the
detergent micelle (none of the model's atoms, 8.4 Å); the whole mask added 4 % to the volume, at a mean local resolution
of 8.4 Å ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/guide-shared-measurements.md)).

The *mask editor* sets these parameters with the mask displayed on the map. It opens from *Open the mask editor…* on
the Create mask form, *Make a mask…* on the page of any map job, and *Make one…* beside the mask field of a refinement,
local refinement, Sharpen, Subtract or variability form. It starts from the suggested mask (the automatic mask, as the
refinements compute it) and states the values it chose.

- Each change of threshold (noise σ, map value, or a line dragged on the histogram), low-pass filter, extension, soft
  edge, pieces, regions (centre clicked on the map) or segments is redrawn in under a second (0.08–0.70 s per change on eight CPU
  threads; [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/untraced-rel-044.md)). The preview is computed on the CPU, never on the queue's GPUs.
- The map can be coloured by the mask (blue inside, red outside) or by segment, or cut to a section showing the mask
  edge.
- Beside the map the editor reports the mask volume, the fraction of the displayed density inside the mask, the
  margin between the density and the mask's outer edge, and warnings (density cut off, mask touching the box edge, an
  edge too sharp for the FSC (Fourier shell correlation)).
- To remove part of the map, for example a Fab, use the bar under the map. Remove or Keep places a marker, either as a
  whole domain (cut at its narrowest connection) or as a sphere. The brush (*Trim mask*, *Paint back*) takes density
  out of the mask or puts it back by hand, at the surface under the pointer; the map itself is unchanged. Markers
  can be dragged, and deleted with a right-click. Place a Remove marker near the point where the unwanted part joins
  the rest, and add a Keep marker on the part that remains if the cut is wrong. A Remove marker placed only at the
  distal tip often stops short, and Keep markers alone are unreliable. Markers and brush strokes are saved as `markers`
  and `strokes`.
- *Erase density* (key E) erases the map itself. A see-through sphere
  appears at the centre of the box. A click on the map places it in the density there: its centre is the surface point
  under the pointer moved one radius further along the line of sight (kept inside the box), so that a click followed by
  *Erase inside* removes a blob of about the sphere's size. A drag on the sphere moves it across the view at its depth,
  the wheel on the sphere or the *Radius* slider sets its radius (at least 1 Å per notch), and Shift with the wheel (or
  *Deeper* and *Nearer*) moves it along the line of sight through its centre, so that it stays at the same place on
  the screen and density inside the map can be reached. A sphere wider than 40 % of the view takes a drag or the wheel
  only at its centre or on its rim; elsewhere the view turns and zooms as usual. While the tool is active
  the map is drawn white, and the density that the next erasure would remove red: inside the sphere, or outside it
  while the pointer rests on *Erase outside*. The red region shows where the sphere cuts the surface at its depth.
  *Erase inside* (key I) sets the map to 0 inside the sphere and *Erase outside* (key O) sets it to 0 everywhere
  outside it; E or Esc leaves the tool. The erased density disappears from the view at once, and the mask is then computed on the erased map: the threshold,
  the pieces, the markers, the brush strokes and the soft edge all act on what remains. Each press is one step of
  Undo, and the list beside the map deletes single spheres. This is the tool for a map whose parts need different
  thresholds: a weak domain is kept by a low threshold, and the noise or detached density that the same threshold
  brings in elsewhere is erased first. Erased density stays out of the mask even with *Fill holes*: a sphere erased
  inside the density is a closed cavity, which filling would otherwise close again. The automatic threshold is measured on the map before erasing, so erasing does
  not change it. The spheres are saved as `erase` ("inside x y z r" or "outside x y z r", Å from the map's corner;
  in the job form the numbers are separated by spaces and the spheres by ";", since a comma there also starts a new
  entry).
  The map is erased after its low-pass filter, on the mask's working grid (voxels of about a quarter of the low-pass),
  so the removal follows the sphere to within one working voxel.
- *Save mask* queues the Create mask job with these settings. Its mask.mrc is the preview at full size, and a form
  that requested a mask receives it.

Refinements compute their own solvent mask (*Solvent mask* auto: recomputed from the map every iteration once the
resolution is better than 15 Å). Give a Create mask job to a refinement only for a fixed or focused mask. A job that
wrote the mask it used (refinements, 3D classifications, Reconstruct, Sharpen, Density modification, subtomogram
refinements) can itself be selected as a mask input.

## Sharpening and local resolution

A reconstruction is blurred: high-resolution terms are weakened by the detector, by beam-induced motion and by errors
in the particle poses, roughly as a Gaussian in spatial frequency described by a B-factor. Sharpening fits that
B-factor from the map's spectrum (the Guinier plot) and reverses it, weighting each shell by its FSC so that noise beyond
the resolution is not amplified. The local resolution shows which parts of the map are better or worse resolved than
the global number. The [masks and sharpening wiki page](wiki/masks-sharpening.md) gives the equations.

Every single-particle 3D refinement sharpens its own half maps at the end (`sharpen`), using its own mask, and
computes the local resolution (`local_res`); a subtomogram refinement computes the local resolution only when its
`local_res` is switched on (off by default). The output files are sharpened.mrc, postprocess.png and localres*. A separate
**Sharpen and local resolution** (`Sharpen`) job is needed for another mask (`mask`: auto, halves, refine, a Create
mask job, or an .mrc file), a fixed B-factor (`b_factor`, with RELION's sign convention: negative values sharpen),
another local-resolution window (`local_window_a`), or a correction for the detector MTF (modulation transfer function;
`mtf`, preset **With detector MTF**). The MTF curves are RELION's .star files. With "auto", the detector is identified
from the movies and its curve is taken from a RELION installation.

With the default `mask` auto, a Sharpen job uses the mask of the job its half maps come from: for a refinement, the
mask its resolution is reported in, so the Sharpen job gives the same resolution and B-factor as the refinement's own
sharpening; for an imported map, the mask imported with it; for a local refinement, its focus mask. A subtomogram
refinement (`TomoRefine3D` with `mask` auto) can be the exception: when it wrote a separate fsc_mask.mrc, its mask.mrc
can be its last iteration's mask while its headline resolution is in fsc_mask.mrc, so the Sharpen job's resolution can
differ from it (the job notes this; choose that fsc_mask.mrc as `mask` to measure in the headline's mask). When both
masks were the same, the refinement writes mask.mrc alone, and it is the headline's mask. When that job has
no mask, or its mask lies on another grid, the mask is made from the half maps and the job says so (a warning for a
refinement, a note for an imported map without a mask; a helical refinement whose mask lies on another grid is refused
instead). `mask` halves always makes the mask from the half maps. The choice of mask alone changed the B-factor by
0.3 to 2.2 Å² on β-galactosidase (EMPIAR-10204), CB1 (EMPIAR-10288) and T20S (EMPIAR-10025) ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/guide-shared-measurements.md)).

The local resolution is the FSC of the two half maps in a window of about 7 × the global resolution, centred on grid
points inside the mask (localres.mrc, Å per voxel), and localres_filtered.mrc is the map filtered at every voxel to it.
A map within 1.1 × its Nyquist resolution (for example a refinement in a box binned by `max_res_a`) is measured too,
but local values finer than 1.1 × Nyquist are bounds: those voxels are at or near Nyquist, and the job reports their
share of the mask and a warning. Re-extracting at a smaller pixel size measures them. Only a map whose corrected FSC
never falls below 0.143 before Nyquist gets no local resolution, because every voxel would read Nyquist. When the
window does not fit the working memory (`local_memory_mb`; a coarse map in a large box, for example 22 Å at 0.6 Å/px in
a 512 px box), the half maps are measured Fourier-cropped to four pixels per global resolution and the result is
brought back to the full box; the job says so in a warning. A window set with `local_window_a` that does not fit is
skipped with a note, and the rest of the job runs.

With `local` set to model_free, the job also writes sharpened_local.mrc: each region of the map is sharpened by its own
amplitude falloff, measured in windows against a generic atomic profile, and cut at its own local resolution. With
`local` set to model, the falloff of a model's map (`local_model`, a model in the half maps' frame) is the reference
instead; that map leans towards the model and is not used to validate it. The wiki page on sharpening has the method
and its measurements on eleven public data sets.

The Guinier fit starts at 10 Å (`fit_from_a`). On β-galactosidase (EMPIAR-10204) with the detector MTF applied, the
fitted B-factor is compared with relion_postprocess's, which also applies the MTF. Without the MTF correction the
fitted B-factor also holds the detector's loss of contrast at high frequency. The reported resolution is the corrected masked FSC at 0.143, with the
phase-randomisation correction applied from the resolution at which the mask begins to affect the FSC (see the
[FSC wiki page](wiki/fsc.md)); the *Phase randomisation only* number beside it is the one relion_postprocess gives on the same half maps. The local-resolution map can colour the 3D viewer (*Colour by local resolution*).

## Density modification

Density modification improves a map with what is known about protein maps in general: the solvent is flat, and protein
density has a typical distribution of values. **Density modification** (`DensityModify`) runs on the half maps of a
refinement or a Sharpen job. Each half map is solvent-flattened and given a density-histogram prior independently, and
is then combined with the unmodified input half map by maximum likelihood. The weights of that combination are
measured per Fourier shell from products of each half's input and modified maps with the other half's input map: a few
numbers per shell, and no voxel of one half enters the other half's modified map. This estimator belongs to this job;
inside a refinement (`ref_denmod`) each half is modified from its own data alone, and the other half enters only through
the global per-shell FSC. Because the modified half maps share what
the prior derives from the common signal, the FSC between them overestimates the resolution. The job therefore reports
a cross-validated FSC, in which each modified half map is compared with the other, unmodified half map.

- One cycle is applied; additional cycles gave worse maps.

*Solvent mask* (`mask`): auto, input (the input job's mask), or a Create mask job.

Assess the result by the map-model FSC against an independent model (**Map vs model validation**), not by the FSC
between the modified half maps. The [density modification wiki page](wiki/densitymodify.md) describes the model and
the measurements.

## Maps from elsewhere, and map tools

- **Import a map** (`ImportMap`): an .mrc / .map file (`path`) or an EMDB entry (`emdb_id`, with its half maps when
  they were deposited), optional half maps (`half1`, `half2`) and mask, the pixel size, the hand (`flip_hand`) and the
  contrast (`invert`). The result is a job that can be used wherever a map is accepted: references, templates, masks
  and comparisons.
- A PDB entry (`pdb_id`, e.g. 7A4M) downloads the entry's model together with the EMDB map that the entry names as
  its associated volume, with the half maps when they were deposited. The model keeps the deposited coordinates and
  therefore lies in the map's frame. When the entry has no half maps, the resolution is the one reported for the
  entry. The job holds both the map and the model, so **Refine model in map** and **Map vs model validation** can
  take both from this one job; the job's Next list proposes both. With `path` or `emdb_id` also set, the map comes
  from that source and only the model is taken from the PDB entry.
- The chooser of every map input lists the project's map files (*All map files*) and *Own map file…*. Both create an
  Import a map job.
- A map that is not on the dashboard's machine (for example on a laptop) can be uploaded with *Upload…* beside a map
  file field, or by dropping the file on the field. It is copied into the project's `uploads/maps/` (the button shows
  the progress), and the field then names it. The Import a map job hard-links the file, so a large map is not stored
  twice. Atomic models are uploaded in the same way into `models/`.
- **Map tools** (`VolumeTools`) performs one `operation` per job:
  - shift: moves the density inside its box by `shift_x`, `shift_y`, `shift_z` in Å or pixels (`shift_units`), e.g.
    z −20 Å to lower a part that sits at the centre. Box, pixel size and header origin are unchanged. The default
    `shift_mode` is an exact sub-pixel Fourier shift, which is periodic (density leaving one face enters at the
    opposite face); whole pixels rolls the map instead. `centre_on` first moves the centre of mass, the mask centre or
    a `centre_point` (Å from the map's corner; can be picked on the map) to the box centre. The job warns when density
    comes within `edge_margin_a` of the box edge or wraps around. The form previews the shift in the browser: the
    current map (grey) and the shifted map (orange) in 3D with the box, its centre and an arrow, and the three central
    sections (or maximum projections) before and after. Values can be typed in Å or px, or set by dragging in an
    "after" section;
  - crop_pad: a new `box` centred on the `centre_on` point (minus the shift), padded with the map's edge value;
  - flip_hand: mirrors the map (z about the centre voxel);
  - resample: exact Fourier cropping / padding to a new pixel size (`apix`) or box (`box`);
  - filter: a soft low-pass filter to `filter_res_a` and / or a B-factor (`bfactor`: positive blurs, negative sharpens);
  - invert: reverses the contrast;
  - symmetrize: averages over a user-given point group (`sym`; the symmetry is never applied unless the user states it) and reports the
    correlation of each operator's copy with the map. A low correlation indicates that the map does not have that
    symmetry;
  - arithmetic: the map minus (`arith` subtract) or plus the reference, after scaling the reference to the map inside
    the mask (`arith_scale`). match writes the reference scaled to the map;
  - stats: mean, standard deviation, the levels at 1–6 sd with the volume and mass they enclose, the level for a given
    `mass_kda`, and the volume at `contour`;
  - align: aligns the map onto a reference map (rotation, shift, and the hand with `check_hand`) and reports their
    FSC. `maps` aligns further maps onto the same reference, one job each;
  - composite: combines local refinements with the consensus map using partition-of-unity mask weights;
  - fetch_emdb: downloads an EMDB map;
  - local_scale, amplify, attenuate (for viewing): local_scale writes each region's level against the strongest
    region's, from 0 to 1, measured on a copy low-passed to `scale_lowpass_a` (Forsberg et al. 2023). amplify brings
    weak regions, such as a partly occupied subunit or a flexible domain, towards the level of the rest, so that one
    contour shows both; attenuate does the opposite. `scale_gamma` sets the strength (1: no change), `scale_cap` the
    largest factor, `scale_kernel_a` the size of the region a level is taken over, and `solvent_guard` leaves the
    solvent unchanged. These maps hold no information the input lacks and are written without half maps: refine,
    sharpen, measure the FSC and validate on the input map. In tests on public data sets they gave no gain as
    alignment references, for model refinement or for docking.

  Binarising a map is done with **Create mask** (threshold, extension, soft edge).

  The shift, crop_pad and align operations on a refinement's map also write the particle poses transformed with the
  map (`move_poses`, on by default; nothing is written for a map with no particles behind it, such as an imported
  map). The job is then a poses input: a **Reconstruct from poses** job on it reproduces the transformed map, a
  refinement continues in the new frame, and **Extract particles** with this job as its picks cuts new boxes centred
  on the moved centre (for example a domain brought to the box centre before a focused refinement). If the density moves by d (Å), each particle's shift becomes t − (A d)<sub>xy</sub> with its
  rotation A unchanged. A rotation R about the box centre changes A into A R.

## Projections of a map

- **Generate projections** (`Projections`) computes 2D projections of a map: any job that holds a map, one class of a
  multi-class job, or a file given with *Own map file…*. The orientations are set by `mode`:
  - even: viewing directions `step_deg` apart over the asymmetric unit of `sym` (empty: the map's own symmetry). C2
    therefore gives half the projections of C1 and D2 a quarter. `psi_step_deg` adds in-plane rotations, and
    `hemisphere` leaves out the views from below, which are mirror images of views from above;
  - views: the top and bottom views and the four side views along x and y;
  - list: the rot, tilt and psi angles typed in `angles` (RELION convention, one triple per line) or read from a
    .star / .csv file.
- With `mask_mode` inside, only the density inside the mask is projected (map x mask); with outside, everything else
  (map x (1 − mask)). The two projections add up to the projection of the whole map.
- `lowpass_a`, `box_px` and `apix` (the map is resampled exactly), `normalize`, `invert` (dark protein) and `ctf`
  (`defocus_um`, `kv`, `cs`, `amp_contrast`) set how the images are made.
- The job page shows the projections as a gallery: hovering over a projection shows its angles, clicking it opens it
  at full size, and the gallery can be limited to a range of tilt angles. Beside it, the viewing directions are
  plotted as rot against tilt. projections.mrcs and projections.star (images and angles, RELION format) are listed
  under Files.
- The projections can be used as picking templates: choose the job as **Templates from job** of a **Pick particles
  (automatic)** job; `template_classes` then selects projections by number. Templates must be made without `ctf`.
  Projections of an inverted job are turned back to white protein for picking.

## Suggest a point group

- **Suggest symmetry** (`SymmetryHint`) ranks the point groups a map may have: Cn for n up to `n_max` (20 by
  default), Dn for the n whose Cn holds and for the two Cn with the largest margins, held or not (other Dn are not scored and do not
  appear in the table), and T, O and I. It gives a suggestion the user may confirm; symmetry is never applied unless the user states it. The symmetry of a refinement is the user's statement, typed into its
  `sym` setting; no job takes the suggestion by itself.
- Give it a map refined without symmetry (C1). A map made with a symmetry imposed has that symmetry whatever the
  particles have, so the result would only repeat it.
- The map is low-passed to `res_a` (8 Å by default), centred on its density, and compared with its own copy turned
  by each rotation of a candidate group. The axes come from a scan of all directions. Each axis also has a control:
  the same axis turned by an angle that belongs to no group. A margin of 1 means the copies match exactly, 0 that
  they match no better than the control. A group holds when every one of its axes has a margin of at least 0.5 and every single rotation one of at least
  0.25.
- The suggestion is the largest group that holds: its subgroups are listed as holding too (C8 implies C4 and C2).
  The table symmetry_candidates.csv lists every group with its margin, the correlations and the axes found; symmetry.png shows
  the margins and the correlation as a function of the turn about the main axis.
- A helical map matches itself after any turn combined with a shift along the helix axis. Such a map is reported as
  helical, with the best turn and shift, and no point group is suggested; refine it with the helical settings.

## Simulated particles

- **Simulate particles** (`SimulateParticles`) makes a particle stack from a map whose orientations, shifts and
  defocus values are known. The map is any job that holds one; for an atomic model, a **Map from model** job first.
- Orientations (`poses`): random, with every viewing direction and in-plane angle equally likely, or a list typed in
  `angles` or read from a .star / .csv file (as in **Generate projections**). `n_particles` sets the number of
  particles.
- Each image is the map's projection, shifted by a random offset (standard deviation `shift_a` in x and y),
  multiplied by the CTF of its micrograph (`per_micrograph` particles share one; the defocus is drawn evenly between
  `defocus_min_um` and `defocus_max_um`, with `astigmatism_a` at a random angle and `defocus_spread_a` per particle;
  optics `kv`, `cs`, `amp_contrast`), damped by `bfactor` and scaled per particle (`scale_sd`). Gaussian noise is then
  added at the signal-to-noise ratio `snr`: the noise-free images' variance inside the particle circle (`particle_a`;
  when 0, the map's extent above 10 % of its maximum) divided by the noise variance, set from the first 512 particles
  (with listed poses, the first 512 of the list in its order). With `ice_share` above 0, that share of the noise passes
  through the particle's CTF, as the ice around a particle does. The images are normalised to unit noise.
- The run writes one .mrcs stack per simulated micrograph, particles.star (RELION 3.1, with the true angles and
  origins) and truth.csv (pose, shift, defocus and scale of every particle), then imports the star file as an
  **Import particles (RELION / cryoSPARC)** job. That job holds the particles with their true poses: a **3D refinement**
  on its particles tests whether the orientations are found, and its export to RELION or cryoSPARC gives the same
  set to another program. `seed` makes the set reproducible.
- No micrograph image is made: the micrograph names in the star file stand for groups of particles with one defocus,
  so jobs that read micrographs (picking, re-extraction, polishing) do not apply.

## Atomic models: refine in a map

The atomic-model jobs place, refine, check and analyse models in a map. A typical route: **Fit model into map** places
a model from the PDB or a prediction in the map; **Refine model in map** refines it against the map with
stereochemical restraints; the model is then checked and corrected by hand in Exemplar (next section); **Map vs model
validation** reports the final numbers. The numbers these jobs report (map-model FSC, CC_mask, Q-score, FSC_work and
FSC_free, clashscore) are defined under [Validation](#validation).

Fit model into map, Model from sequence, Model interfaces, Ligand report and Find unexplained density are marked
experimental in the dashboard. On 19 EMDB entries, under rules fixed before the runs, Fit model into map did not meet
its accuracy target: it placed the whole model correctly in 35 of 38 runs and called the hand correctly in all 38, and
two jobs placed a wrong copy without a warning. Model from sequence met its precision target (103 of the 113 placed
fragments within 3 Å of a deposited chain; 103 of the 141 requested fragment copies placed correctly)
([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/model-benchmark.md)). The reports of the other
three have not been compared with another program on independent data. Check their results against the map before
relying on them.

- **Refine model in map** (`RefineModel`): flexible refinement of a model that is already approximately placed (a **Fit
  model into map** job, a PDB id or a .pdb / .cif file) against any map (`map` input, a class, or `map_path`). It runs
  on one GPU. The stereochemistry is maintained by restraints distributed with Celeris: protein, RNA and DNA, sugars
  and their peptide, phosphodiester, glycosidic and disulfide links, Ramachandran and rotamer terms, and non-bonded
  contacts with riding hydrogens. A ligand without a restraint entry takes the ideal geometry of its PDB Chemical
  Component Dictionary entry (fetched into the project); one without a usable entry (offline, unknown code, or atom names
  that do not match the entry's) keeps its input geometry, and the page shows a warning.
- Disulfides (`disulfides`): with auto (the default) the pairs recorded in the model file (the mmCIF struct conn
  category, PDB SSBOND) are restrained whatever their present distance, together with unrecorded pairs whose SG atoms are closer than
  3 Å; keep uses the records alone and off none. The refined model is written with the bonded pairs as records. In
  6KFH (EMD-9973, 16 disulfides) and 6VXX (EMD-21452, 36), with one SG of every pair turned 60° away, all 16 and 36
  pairs were back at 2.04 ± 0.1 Å after refinement; a rule by distance alone kept 8 and 15 ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/guide-shared-measurements.md)). Pairs that could close but
  are not bonded are listed in the summary and the model report and are never bonded automatically.
- The refinement itself is local: atoms move by about 1-2 Å. A model of another functional state, or one docked as a
  single rigid body, often has whole domains or subunits several to tens of Å from their density. **Pull displaced
  parts into density** (`morph`) runs before the refinement: rigid bodies first (the model's structural domains found
  across chains, so that a subunit moves as one, then each chain and the domains of large chains; `morph_domains`),
  each kept only where its local correlation with the map improves, then a smooth shift field that moves each residue
  with its neighbours towards the density (after Terwilliger et al. 2012), both on the map blurred to
  `morph_resolution_a` (default the larger of 8 Å and twice the map's resolution). With auto (the default) it runs only when a first pass of the shift field finds at least 1 % of the
  residues displaced by more than 2 Å; deposited models in their own maps (6CVM, 6KFH) show none. The page's
  Refinement section lists the residues moved and, per chain, the correlation at the morph resolution before the
  morph, after it and after the refinement. On 6CVM in EMD-7770 with one domain of chain A turned 20°, the refinement alone left that domain 12.0 Å (C-alpha rmsd) from the deposited model; with the morph
  it came to 0.14 Å (40 s against 53 s on an RTX 5090); 6KFH in EMD-9973 with chain A moved 10 Å and turned 15° went
  from 12.3 to 0.33 Å, with CC_mask from 0.779 to 0.823 ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/refinemodel-development.md)). A chain moved far (tens of Å) can land in density that
  is not its own: check the chains with the largest moves, and a low Q-score where the CC rose.
- A predicted model (AlphaFold DB, AlphaFold, ColabFold, Boltz) can be refined with the prediction as a prior
  (`prior`): its domains, found from the predicted aligned error (PAE) or else from its structure, are first moved as
  rigid bodies against the map at low resolution, and the refinement then keeps C-alpha distances within 12 Å near the
  predicted ones, each pair weighted by its PAE and the pLDDT of both residues (residues under pLDDT 50 are left free),
  strongly at the coarse blur levels and weakly at the map's resolution. With auto the prior is used when the model is
  recognised as a prediction; prediction states that the B column holds pLDDT; rigid runs the domain stage alone. The
  PAE file is found beside the model (an AlphaFold DB id fetches it) or named with `prior_pae`; `prior_weight` scales
  the restraints. The job writes, per residue, how far it moved from the prediction after its domain is superposed and
  whether its Q-score rose there (a per-residue table beside the model). The prior is off by default: on 14 EMDB maps
  at 4.0 - 7.9 Å, started from the AlphaFold DB models, it changed the median C-alpha RMSD to the deposited models by
  only -0.03 Å and made the map-model FSC worse by more than one Fourier shell on 4 maps
  ([data](https://github.com/dzyla/celeris/blob/main/records/data/modelprior-heldout.json)); on 14 further maps at
  5.5 - 8.0 Å it lowered the median C-alpha RMSD by 0.51 Å but made the map-model FSC worse on 6 of them
  ([data](https://github.com/dzyla/celeris/blob/main/records/data/modelprior-coarse.json)). Turn it on for
  a predicted model whose domains are known to sit differently in the map, and compare the refined model's FSC and
  CC_mask with a refinement without it. The [RefineModel wiki page](wiki/refinemodel.md) gives the method and the
  measurements.
- A model of another functional state, with domains turned and moved by several Å, can be given a global first stage
  (`global_fit`): the map's densest region and the model's residues are compared as two clouds of mass by unbalanced
  entropic optimal transport, at 12, 8 and 6 Å, and the model's domains are moved as rigid bodies, joined softly at
  their boundaries, towards where the transport sends them, from the model as given and `global_starts` - 1 random
  perturbations of it; the result fitting the map best is kept when it beats the model as given. The job then also
  refines the model as given and keeps the refined model that fits the map better, so the option takes about three
  times as long (median 3.04 times on the ten maps below). It is off by default: on ten EMDB maps (3.3 - 6.5 Å) of four proteins in two to four states, each
  started from the deposited model of another state, it brought three models 0.7 - 2.9 Å (C-alpha RMSD) closer to the
  map's deposited model, changed each of the others by at most 0.15 Å (the RMSD of none rose by more than 0.03 Å),
  and made the map-model FSC worse by more than
  one Fourier shell on one map ([data](https://github.com/dzyla/celeris/blob/main/records/data/globalfit-test.json)). It is worth trying when the morph leaves domains outside their density.
- The map weight is determined by trial refinements of the whole model at each of three blur levels. The best map fit
  meeting the geometry limits from `target_bonds_a` and `target_angles_deg` is chosen. The longer refinement is checked
  again and can return to a feasible checkpoint. `map_weight` sets a fixed weight instead. `rotamers` shortlists library
  conformations, relaxes them in a fixed shell and compares them with the unchanged conformation using the same refinement
  energy. A supported non-outlier also needs a density gain; an outlier is not forced away from its density to improve its
  prior. `adp` then refines the B factors, one per residue with each atom's B allowed to differ from it (`adp_atom`,
  30 by default; 0: one B per residue), between 5 Å² and `b_max` (999 Å², the largest value
  the PDB format holds), smoothed over covalent links. `use_half` refines against one half map, so that the other
  half map measures overfitting in the report (FSC work minus FSC free).
- **Build missing side chains** (`build_side_chains`, on by default). Models from low-resolution depositions and morphs
  often contain truncated residues: no atoms past CB (or past CA), or UNK and poly-Ala stretches. After the refinement,
  each truncated residue of known identity receives its complete side chain from the library's ideal geometry,
  superposed on its N, CA and C. Its rotamer is chosen as in `rotamers`, and the new side chains are refined locally
  (each in its zone; residues within 7 Å fixed but restrained). Each side chain is then tested on the half map it was
  not built against (built against half map 1, tested on half map 2; with `use_half` everything stays on that half,
  in-sample, so that the other half remains free): the side-chain Q-score against the Q-score expected at the residue's
  local resolution and against the residue's backbone Q-score, and the map along the side chain against the backbone (N,
  CA, C) and against the map's standard deviation in the solvent. No side chain is built where the local resolution is
  coarser than `side_chain_max_res_a` (5 Å by default), where blurred density passes such tests. A residue that fails
  any of the tests stays exactly as it was (truncated at CB, or at CA when it had no CB). Without half maps the test
  uses the same map; the page then states that the test was in-sample. UNK residues (and alanines in runs of five or
  more ALA / UNK) take their identity from `side_chain_sequence` (FASTA, by residue number; a header such as `>A` names
  the chain), else from the sample's sequences (Project > Sample); otherwise they are left as they are. The Refinement
  section of the page shows the counts (truncated, built, kept truncated with the failed tests, not buildable), the
  residue Q-score of these residues before and after, and a table of every truncated residue; side_chains.csv holds the
  same table. The thresholds were calibrated on deposited models with half maps (the [RefineModel wiki
  page](wiki/refinemodel.md), *Building missing side chains*). On 28 held-out structures (rule fixed before the
  runs), built side chains had chi1 within 40° of the deposited side chain in 93 % of cases at 2.0 - 2.75 Å, 89 % at
  2.75 - 3.5 Å and 73 % at 3.5 - 4.5 Å (84.7 % overall; means over structures); 59 % of the stripped side chains were
  rebuilt with the right chi1, and 6 % of those in weak deposited density were built
  ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/sidechain-heldout.md)). At 4 Å and coarser a
  built side chain is a plausible rotamer in its density rather than a determined one; inspect those before interpreting
  them.
- **Finalize the model** (`finalize`, off by default). A model that must be complete and consistent: every residue named
  by the atoms it has and every side chain present. A residue whose atoms do not match its name (a proline with backbone
  and CB only, a lysine cut at CB, an alanine with a lysine's atoms) takes its type from the sequence when the chain's
  numbering agrees with `side_chain_sequence` or the sample's sequences, and otherwise from the map: each of the 20 types
  is placed on the residue's own backbone by the rotamer search and the correlation of its calculated density with the
  map around the residue decides, with the neighbours' side chains in place. The residue keeps its own name unless
  another type fits better by a stated margin. Every side chain of the chosen type is then built and fitted to the
  map, with no acceptance test, wherever the local resolution is finer than `side_chain_max_res_a`; a proline's ring is
  always built. What cannot be built is named by the atoms present (ALA with a CB, UNK without), or keeps the
  sequence's name with the reason listed. OXT and the atom order are set, and the report counts rebuilt, renamed and
  UNK residues and checks the result (`finalize.csv`). Types called from the map are as reliable as the density is
  resolved: the table gives the call, the runner-up and their score difference per residue.
  Hydrogens are not kept: the side-chain builder drops them, as the side-chain stage does, so a model with hydrogens
  comes back without them. Without a sequence, the residue types called from the map are rarely right on real maps
  at 3 - 4 Å, so there the stage gives a complete and
  consistent model, not the identity of the residues; with a sequence the names are the sequence's.
- **Truncate side chains** (`truncate`: off, cb or ca; also on **Fit model into map** and **Model along a motion**).
  After refining and building, cb removes every side chain past CB, and ca keeps the CA atoms alone (a CA trace,
  suitable for maps of about 8 Å and coarser, such as subtomogram averages). `truncate_res_a` limits the truncation to
  residues whose local resolution (the map job's local-resolution map) is coarser than this value. The whole model is
  kept as fitted_untruncated.cif. Truncated models are valid mmCIF and PDB files that the report, the viewer and the
  exports read. The report counts truncated residues apart from missing atoms, rates no rotamers on them, and
  computes Q-scores and correlations on the atoms present.
- Low-density stretches: the report lists stretches of at least five residues whose backbone density is below a
  fifth of the model's median backbone density (each measured above the solvent level), with their mean density,
  Q-score and, for a predicted model, pLDDT; the Chains table gives each chain's share of such residues, and To check >
  Low density lists the residues. Nothing is removed: disordered loops and termini, regions not resolved in the map and
  misplaced parts all read low. A chain of at least 50 residues with a quarter or more of them in stretches is flagged
  as possibly misplaced, with a warning; a part placed into the wrong density is not flagged.
- Output: fitted.cif / fitted.pdb (a model input for any job that takes one), refinement.json (geometry and the weight
  trials per level) and the full report described below. Hydrogens are used only during the run as riding atoms. None
  are written, and hydrogens in the input are removed. Each chain is refined against its own map density; copies are
  restrained to each other only with `ncs` (restraints) or `symmetry` (strict symmetry the user states), both off by
  default.
- PDB/mmCIF import and export preserve alternate-conformer identifiers and occupancy. Coordinate and B fitting use
  occupancy. The restraints hold one position per named atom, so a model with alternate conformers is refined one
  conformer at a time: by default (`conformer` empty or `auto`) each residue's highest-occupancy conformer is refined
  and the others are written back with their residues, moved with the backbone; **Alternate conformer** (`conformer`,
  for example `A`) refines that conformer and the shared atoms and writes only those. Each written-back conformer moves
  with its residue's main conformer (a residue without a backbone, such as a water, an ion or a ligand, with its own
  main atoms) and keeps its input B and occupancy. No atoms are lost unless a label is chosen, with two exceptions that
  the run log and the job's summary count: the other conformers of a residue that was removed or given another
  residue type during the job (side-chain building by sequence) are dropped, with a warning, and with `truncate` on
  they are truncated as their residue is. The fit's morph or refinement (**Fit model into map**) and refinement called
  from Python (`modelrefine.refine_model`) treat alternates in the default way; a motion (**Model along a motion**)
  follows each residue's highest-occupancy conformer only. The model editor opens a model with alternates in the
  default way: it edits the main conformer and every saved, exported or autosaved model carries the others (a residue
  mutated or deleted drops its other conformers).
- Before a deposition, compare the result with phenix.real_space_refine for the case at hand. The measured comparison
  on public EMDB entries is on the [RefineModel wiki page](wiki/refinemodel.md) (*Reading the results*).
- The finished job opens in Exemplar, the model editor (next section), to check the model residue by residue and
  correct it by hand.

## Exemplar: checking, refining and building models

Exemplar is the model editor of Celeris. It shows an atomic model in its map, lists every residue that breaks a
geometry rule or fits the map poorly, proposes the fix to try first, and runs that fix as a live refinement of a small
zone that the user watches and accepts or rejects. It also builds what the model lacks (residues, side chains, sugars,
waters, ligands) and saves the edited model as a new job. It opens from a finished Refine model in map, Fit model into
map, Model from sequence or Structor job, and runs as a command of its own for a map and a model outside a Celeris project.

### A first session

1. Open a finished **Refine model in map** job. Its page shows the key numbers, the residues to check and the files.
2. Press *Open in Exemplar*. The health bar in the header gives the model's numbers; the fix queue on the left lists
   the problems, worst first.
3. Press Space: the view centres on the first entry, and the edit card names the fix to try first and why.
4. Press s to run that fix. The zone refines live; the card shows the zone's Q-score, CC and outliers before and now.
5. Press Enter to accept the edit or Esc to reject it, then Space for the next entry. *Fix all* tries the suggested fix
   of every listed residue in the background and returns a list to review.
6. *Build* lists what is missing from the model; *Deposition check* lists the targets a deposited model should meet.
7. *Save…* writes the edited model as a new **Refine model in map** job, with its validation report and the comparison
   with the model it was edited from.

### Opening Exemplar

A model job's page opens on a light first screen that loads neither the map nor the editor: the key numbers
(map-model FSC, CC_mask, Q-score, Ramachandran and rotamer outliers, clashscore), the residues to check, the files to
download and, below them, the job's figures, files, log and settings. Two buttons load the rest:

- *Show model in map* opens the model in its map (a 3D view to turn and zoom), the Numbers (for a refinement the input
  model, the refined model and the change for each number, better or worse by its direction, and an edited column
  while edits are kept), the per-residue scores, the plots and the list of residues to check. A residue clicked in the
  first screen's list opens this view on that residue.
- *Open in Exemplar* opens the editor in the same place, with the job list folded to icons; *Full window* (key f)
  gives it the whole browser window. *Inspect and edit model* in the 3D view opens it too.

An address that ends in /exemplar (a reload, the browser's Back button, a shared link) also shows the first screen,
with *Open in Exemplar* marked and a line saying the editor was open; one click resumes it, with the edits kept. The
editor opens directly when it was asked for: *Open in Exemplar* on the page, *Exemplar · open a model and a map*
(below) once its jobs have finished, and the exemplar command. The job report has the same input → refined → change
table.

Exemplar can also be opened directly on a model and a map, without a docking or fitting job: New job › Atomic models ›
Exemplar · open a model and a map. The model is a PDB or AlphaFold DB identifier, a file of this computer (Upload…) or
of the machine (Browse…), or a model that a job of the project holds; the map is a map job of the project, an EMDB
identifier or a map file (an Import a map job, with the file linked), the EMDB map that the PDB entry names, or none, in
which case a map is calculated from the model (a Model map job; geometry can then be fixed, but Q-scores and
correlations only compare the model with itself). The resolution is needed when the map has none. The page makes the
jobs (each an ordinary job of the queue, so the provenance and the audit trail are those of any job) and opens Exemplar
when the model has been scored. The model is scored in the map as it is, not refined (a Refine model in map job with
`score_only`; the model must already lie in the map's frame), with the quick report (`all_atom` off: heavy-atom
contacts, named so, instead of the clashscore, which takes most of the report's time; the editor then computes the
clashscore itself); a job saved from the editor, and
`exemplar export`, have the full report. A model that is already a finished Refine model in map, Fit model into map,
Model from sequence or Structor job opens at once. With a map and no model, a model is first built into the map from the sequence
(Model from sequence) and Exemplar opens on it.

### The layout

The editor has four modes and one health bar. The health bar in the header holds the model's numbers (CC_mask, Q-score,
Ramachandran and rotamer outliers, clashscore, bond and angle rmsd): the value now and the change since the job's model,
green when better and orange when worse. The numbers are not repeated elsewhere on the page.

- Fix. On the left, the fix queue: To fix and Fixed. To fix holds the job's model's open problems and, marked made
  worse and listed first, the problems the edits made, so none of them is forgotten on a separate tab. Each list is
  worst first (the summed severity of a residue's
  problems - a cis peptide or missing atoms before a Ramachandran outlier, before a clash, before a bond or angle
  outlier - then the lowest Q-score), with a filter per kind of problem and a chain menu (one chain's problems only; the
  tab and kind counts are then that chain's, and Space goes through them); each entry names what is wrong, the fix to try
  first and why. When a whole-model number is outside its accepted range it is listed above the residues: Rama-Z
  (whole model, helix, sheet, loop) beyond ±2, bond or angle rmsZ above 1, clashscore above 10. The clashscore limit
  is the same at every resolution (10 is the 75th percentile of the cryo-EM models deposited at 3.0 to 3.5 Å); the
  entry also states where the score stands among the cryo-EM models deposited at a similar resolution. A negative Rama-Z means
  more residues in sparse regions of the Ramachandran plot than in reference structures; its entry names the residues
  with the least likely φ / ψ. A positive Rama-Z above 2 means a suspiciously ideal distribution, as from strong
  Ramachandran restraints; it is fixed by refining with a lower restraint weight, not residue by residue. Space goes to the next entry and centres it,
  Shift+Space to the previous one, s runs the suggested fix, Enter accepts and Esc rejects. In the middle, the map and model;
  the display bar (model and density style, threshold, slab, More for everything else) stays at the top right; the
  location chip (Go to, Back, Show all) at the top left; the overlays (environment, restraints, NCS copies, starting
  model, measurements, crosshair) are switched on and off in the Show menu at the bottom left, which names those that are
  on, and each one's options open under it (›); they are drawn only while switched on. The Slab button cuts the view to a slab across it; its options
  (the arrow beside it) are its thickness, its position in front of or behind the centre, and Follow the centre (off: the
  slab stays where it is in the model while the view moves on); Shift + wheel moves it, Ctrl + wheel changes its
  thickness. The edit card floats under the view: the tools coarse to fine (Rigid fit, Morph, Refine, Loop, Rotamer, Tug,
  and every other tool under ⋯) on a scope (the residue, the zone of the given radius, a range, the residue's helix,
  strand or loop, its structural domain, its chain or the whole model), the forces (zone radius, map weight, pull
  strength), and the open edit's effect before it is accepted: the zone's Q-score and CC before and after, rotamers,
  Ramachandran, clashes, the model's CC_mask, the problems it fixes and makes, and where it runs (large zones run on a
  free GPU: "GPU", else "CPU" with the reason). On the right, Residue (its numbers, its rotamers ranked by their fit to
  the map, the Ramachandran plot with the residue marked in its region's colour: green favoured, yellow allowed, red
  outlier), Plots, Numbers (the job page's table), History (every accepted edit with what it changed, undo to any
  point, versions) and Maps (the maps shown and the one refined against; the header names it). The side panels are as wide as their edge is dragged (double-click: back to the default); the view
  takes the rest.
- Selection. A click chooses the current residue; Shift-click (or Alt-click) another residue of the same chain, in the
  view or in the sequence, selects the residues between them. Shift+E (in the Fix and Build modes) selects the residue's helix, strand or loop,
  Shift+O its structural domain (the chain's contact graph cut where its modularity is highest), Shift+C its chain. The
  selected residues are tinted in the view and outlined in the sequence before anything runs; Rigid fit, Morph and Refine
  (keys Shift+J, d, r) then act on exactly them, and Esc clears the selection. Shift+T refines the current residue with its
  neighbours along the chain (9 residues by default, the number beside Loop; pressed again within a second, two more),
  stopping at chain ends and breaks, for fitting loops.
- Fix all. The Fix all button under the queue's filters tries the suggested fix of every residue the queue lists (its
  chain and kind filters choose the residues; residues kept as is are left out) on a copy of the model, in the
  background, while editing goes on. For each residue the fixes are tried in the queue's order, at most three, each run
  as the editor runs it (the tool's start, then a refinement of its zone until it settles); the first one that removes
  every problem of the residue without adding one is kept, otherwise the best one. A kept fix stays applied to the copy,
  so the residues after it are tried on the model as it will be after Accept all improved. The result is a review list
  in the queue's place: per residue its problems, the fix, and before → after for the residue's Q-score and CC and for
  the zone's clashes and bond and angle rmsd. Each item is marked improved (it removes at least one of the residue's
  problems, adds none, lowers the residue's Q-score by less than 0.02 and adds no clash), likely genuine – kept (the
  residue fits its density at the outlier conformation, with a Q-score at or above the one expected at this resolution
  and a CC of at least 0.6, and every fix that removed the outlier fitted the map worse), not improved, or by hand
  (tug, disulfides). A selected item is drawn over the model in green. Nothing changes until Accept: Accept applies one
  item as one edit (Undo takes it back), Accept all improved applies every improved item in the order found, Reject
  marks an item. An item whose atoms moved after the run, or that starts from an item that was not accepted, is not
  applied (stale); a new run tries it again. Keep as is, on the chosen queue row or on a review item, marks a residue as
  an intended outlier: it is left out of later Fix all runs, kept with the edit session and listed in the Deposition
  check. A run works on the CPU (four threads): one residue's zone is small, and on chain A of 6CVM in its 1.9 Å map
  (EMD-7770) the same 25 residues took 9.95 s each on the CPU and 27.3 s each on an RTX 5080. Cancel stops a run after
  the current residue. On that chain, with 15 residues displaced by hand (a flipped peptide, a side chain turned or
  shifted, a Cβ moved, a twisted peptide), the run went through the 76 residues listed (15 displaced, 61 as deposited):
  26 improved, 4 likely genuine (a cis peptide, two CaBLAM outliers and a Cα-geometry outlier, Q-scores 0.76 - 0.77), 29 not improved,
  and 17 fixed on the way by an earlier item; accepting the 26 improved items (1.2 s, none refused) removed the problems
  of 13 of the 15 displaced residues and brought the chain's problems from 130 to 52 (11 minutes on four CPU threads;
  [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/guide-shared-measurements.md)).
- Whole model. The same tools, coarse to fine, on the whole model chain by chain, chosen chains, a selection or the eight
  worst regions of the queue. Each step is kept only when its weighted change is a gain (100 ΔCC_mask + 100 ΔQ-score
  − 0.5 ΔRamachandran outliers − 0.25 Δrotamer outliers − 0.2 Δclashscore above 0) and the geometry stays within a
  bond rmsd of 0.025 Å and an angle rmsd of 2.5°. At the end: keep, keep but restore the residues fixed by hand that the run
  changed, or discard (the model before the run, kept as a version). While it runs, the view follows the target being
  worked on (centred, framed and tinted; Follow switches this off), and the panel shows the step, the target (k of n), the
  time per target, the time left and each finished step's change in CC_mask and Q-score, kept or undone. A whole-model
  refinement can also be queued as a Refine model in map job of the edited model.
- Build. What is missing: stretches of the sample's sequence that are not modelled (gaps and ends), residues that differ
  from it, incomplete side chains, waters at a resolution where they are seen, density without a model and ligands (their
  own jobs), predicted fragments (Model from sequence); and the building tools, each with its effect before Accept.
  Chains in the map lists every chain of the edited model against the map: its correlation in its own region, the share
  of its atoms inside the contour, the density at its atoms relative to the best chain's and its verdict (ok, poor fit,
  no density). Chains without density are suggested for deletion and deleted only by a click (Delete on the chain's
  row, or Delete suggested), each as one edit.
- Deposition check. The targets (bond and angle rmsd, clashscore, Ramachandran outliers 0.2 % or fewer, rotamer outliers
  1 % or fewer, map-model fit, sequence, residues outside density, FSC work and free when the model was refined against
  one half map), each open item linking to Fix with its filter; the residues kept as is (intended outliers); the
  validation plots; the validation report and the export.
- Superpose (in the Show menu over the view, key z). The model's selection (the range, helix, strand or loop, domain or
  chain selected; else the chosen residue's chain; or chains and ranges typed as A, A:10-150) is compared with another
  model: another chain of the same model (an NCS copy), a model file of the project, a PDB entry (fetched once into the
  project's models/pdb folder) or the model of a job. The pairing is automatic, by sequence, by structure (no sequence
  needed: a homologue or a different construct) or flexible (rigid domains found and fitted each). Compare draws the
  other model over this one in blue (near the centre, or all of it with whole ghost) and colours this model's residues
  by their C-alpha distance to it after the fit (blue at or under 0.5 Å, yellow at 1.5 Å, red at 3 Å or more, grey for
  residues without a partner); the panel gives RMSD, TM-score, GDT_TS, lDDT-Cα and coverage, the chains paired, the
  domains of a flexible fit, and the median and count of residues more than 2 Å apart. Nothing in the model changes.
  Move onto it moves the selection onto the other model as one edit (Ctrl+Z takes it back): by one rigid transform, or
  in a flexible fit each domain by its own (the joins between domains are then refined by hand). Superposing copy B on
  copy A shows where the two NCS copies differ; moving a domain onto a reference placed in the same map puts it where
  the reference has it. The alignments are those of the Studio: the pdb_align package, installed with Celeris; if it is missing,
  residues are paired by sequence and fitted by an iterative least-squares fit on the matched core (RMSD only, and no
  structure or flexible pairing). On two copies of a fragment, one turned 30° and moved 25 Å, the
  moved copy lay on the other within 0.01 Å (measured by
  tests/test_modelsuperpose.py::test_compare_a_copy_and_move_it_onto_the_other).
- Jobs (a tab on the right). Four longer tools run as jobs of the project's queue on the model as it is when started
  (every accepted edit), while Exemplar stays open and editable: Find unexplained density, Refine model in map on the
  whole model, Map vs model validation (the full report) and Build model (Structor) on the map the model is edited in.
  Each start writes the edited model beside the edits,
  queues the job with the edit job's map and resolution, and records it in the audit trail; the job also has its own
  page. The tab lists the jobs started from this editor with their status and time; a queued or running job can be
  cancelled there. A finished job's result opens in the tab and is marked when edits were made after it started:
  Find unexplained density shows its blobs (Go to; the same list as Build > Blobs) and adds its difference map as a
  layer of the Maps tab; the refinement shows its numbers before and after, draws the refined model as a thin green
  ghost near the centre, lists the residues that differ by more than 0.5 Å, and takes them into the edited model per
  residue, per chain or all at once, each as one edit that Ctrl+Z takes back (residues edited after the job started are
  left as they are by Take all and Take chain, and are taken only one by one); the validation shows the report's
  numbers (with the all-atom clashscore, CaBLAM and EMRinger, which the health bar does not hold) and its residues with
  problems, worst first, each a link to the residue. A model placed by Fit model into map in the mirrored map runs only
  the refinement from this tab, since the other three read the map file as it is.

The sequence viewer under the view shows each chain coloured by Q-score, CC, problems or B-factor; a click goes to the
residue, Shift-click chooses a range for the tools. Expanded, it aligns the chain with the sample's sequence (or a pasted
FASTA) and shows mismatches, residues absent from the sequence, unmodelled stretches, secondary structure and problems,
and finds motifs (NPxxY, x for any residue).

### Refining a zone

A model is edited in the map of its job. A fitted model is edited in the map it was placed in, at the fit's resolution,
with a starting map weight of 20 (the **Map weight** slider scales it), so that a placed model can be built and
corrected before any whole-model refinement.

- Choose a residue by clicking it in the view, in the sequence strip below the view (Shift-click there for a range)
  or in the **Problems** list, then press **Refine**. Every residue with an atom within the displayed **Radius** (Å) of the
  chosen residue's centre moves (key r refines the residue alone, Shift+R the residues within 4.5 Å of its centre). The surrounding residues stay fixed but keep their bond, angle, Ramachandran and contact restraints to the
  moving zone, so the zone boundary cannot break.
- The refinement runs continuously, and the atoms move in the view as it proceeds, until **Accept** (Enter or a) or
  **Reject** (Esc, which restores the previous state).
- While it runs, Ctrl-drag (⌘-drag on a Mac) any atom of the zone. A spring pulls the atom toward the pointer and the
  rest of the zone follows. After release the zone settles again. The indicator by the buttons is amber while
  refining, pink while pulling and green when settled. It shows the zone's values before and now: Q-score,
  correlation coefficient (CC), Ramachandran and rotamer outliers, clashes, bond and angle rmsd (root-mean-square
  deviation), and the worst bond across the zone boundary. An atom can be pulled any number of times before
  accepting. Ctrl-dragging an atom while no refinement runs starts one around it. A pull made while another request
  is still being processed (a pin, a rotamer, the start of the refinement) waits for that request and then pulls. On
  macOS, Ctrl-click can arrive as a right-button click; it pulls as well.
- While a zone is open (refining, settled, or a proposal waiting for **Accept**), clicks in the view act only on the
  zone's atoms: a click, double-click or middle-click chooses or centres a residue of the zone, and a pull, a **Tug**
  drag or a move drag starts only on one of its atoms (the zone atom nearest the pointer; of atoms drawn on top of one
  another, the front one). A click, pull or pointer key (r, x, t, h) on any other residue does nothing; the message
  line says that it is outside the refining zone, and Enter or Esc closes the zone first. Lists, the sequence strip,
  the fix queue and n / p / Space still choose any residue, and R with the pointer on that chosen residue keeps the
  open edit and refines there when *Keep and go on* is on.
- The map term is the job's, at its resolution and final map weight. **Map weight** scales it, also during a run.
  Rotamers tests each side chain's library rotamers once the zone first settles. B-factors refines one B-factor per
  moving residue on acceptance.
- The open edit's before / after numbers and **Accept** / **Reject** stay together at the top of the tools panel.
  *Settled* means that the optimisation has converged, not that the zone is correct. With *Keep and go on* (on by
  default) starting another tool keeps the open refinement or proposal as an edit (Ctrl+Z takes it back) and goes on;
  with it off, the edit must be accepted or rejected first. A running edit keeps the map it started with, named in its
  card. The sequence strip and the geometry follow edits that add or remove atoms. The strip shows the job's saved
  Q-score and CC per residue, while the edit card shows the zone's current values. Clashes are counted by MolProbity's
  all-atom rule (hydrogens placed on the zone's residues and their neighbours); the restraints' own contact count with
  riding hydrogens is shown apart and is not a clashscore.

### Mouse and keys

In Exemplar the mouse, keys, map colours and the **Coot** look follow the conventions of Coot (Emsley et al. 2010); the
live zone refinement follows its real-space refinement, and pulling atoms during a running refinement (the tug) follows
Croll (2018). The model view of a job page keeps the viewer's own controls,
where the wheel zooms. The editor lists the controls under **Mouse and keys**:

| Control | Does |
|---|---|
| left-drag | turn the view |
| right-drag (down / up) | zoom in / out |
| middle-drag, or Shift-drag | move the view |
| wheel | the map's contour level, 0.1 rmsd a step (about two steps per notch of a mouse wheel), shown over the view; the level is kept for this job in this browser |
| Shift+wheel or Ctrl+wheel | zoom; with a slab or section shown, Shift+wheel moves it through the map and Ctrl+wheel changes its thickness |
| click | choose a residue (the view stays) |
| double-click or middle-click | centre on the residue (the zoom kept); double-click on empty space: the whole model |
| Space / Shift+Space | the next / previous residue, centred |
| ← → | the next / previous residue |
| r or x / t / h | refine the residue / it and its neighbours in sequence (triple) / with the residues that have an atom within 2 Å of its centre - the residue under the pointer, else the one nearest the view's centre, else the chosen one (Coot 0.9.8's keys) |
| R / B | refine / regularize the residues with an atom within 4.5 Å of the residue's centre (a 9 Å sphere) |
| j / J | auto-fit the rotamer / rigid-body fit the zone (rotation and shift into the map) |
| q | flip the peptide after the residue |
| Q, or `,` `.` | the residue's rotamers |
| k / K | fill a partial residue (its missing atoms) / delete its side chain |
| y | add a residue at a terminus (alanine) |
| Ctrl+D or Delete | delete the chosen residue |
| Shift+Delete | delete the chosen range (in Exemplar: the selection, a range, helix / strand / loop, domain or chain) as one edit |
| Ctrl+Delete | delete the whole chain of the chosen residue (in Exemplar: of the selection), waters and ligands of that chain included |
| w / W | a water at the view's centre / and refine around it |
| Ctrl+G | go to a residue (chain and number) |
| Ctrl-drag (⌘-drag) | pull an atom (starts a refinement around it when none runs) |
| Ctrl+Shift-click | pin an atom (pinned atoms never move) |
| u | **Tug**: a plain drag on an atom pulls it (touchpad, touch screen) |
| Enter or a / Esc | accept / reject the running refinement (R on a residue chosen in a list or by n / p keeps it and goes on; clicks and pulls outside the open zone do nothing) |
| m | mutate the chosen residue to the type chosen under **Build** |
| Shift+S / Shift+X | **Form** a disulfide between the chosen cysteine and its partner / **Break** its disulfide |
| n / p | the next / previous problem |
| e | environment distances (H-bonds, clashes) of the residue at the centre, on / off |
| Shift+H | all atoms: hydrogens drawn near the centre, H-bonds and clashes by MolProbity's all-atom rules |
| c | the crosshair at the rotation centre, on / off |
| o | the same residue in the next NCS copy |
| Ctrl+Z / Ctrl+Y | undo / redo |
| + / − | the map's contour level up / down, 0.1 rmsd a step (on every tab) |
| f | focus: only the view and the side panel (on every tab; f again restores the page); in Exemplar, *Full window* |

- **Touchpad** (a button at the top right of the view, remembered in this browser) adapts the view to a laptop touchpad,
  which has no middle button and makes right-dragging awkward. One-finger drag turns the view, two-finger scroll moves
  it, pinching zooms, and Alt (Option on macOS) with a two-finger scroll changes the map level, as do + and −. A tap
  chooses a residue and a double tap centres it. Atoms are pulled with Ctrl and a one-finger drag, or with **Tug** (u).
  With a slab or section shown, Shift with a two-finger scroll moves it through the map and Shift with a pinch changes
  its thickness. With the button off, the mouse controls in the table apply.
- **Focus** (f, or the button beside **Touchpad**) hides the top bar, the job list, the job header, the density bar and
  the per-residue strip, so that the view and the side panel with the editing tools fill the window. The editing bar at
  the foot of the view appears only while a refinement runs or an edit waits for Accept or Reject (Enter / Esc work
  throughout). Moving the view, by middle-drag or a two-finger scroll, moves the centre of rotation with it, so the view
  always turns about the middle of the screen. **Exit focus**, or f
  again, restores them; leaving the page also restores them. The map level is still shown over the view when it changes.
  With a residue chosen, the residues drawn as sticks follow the centre as the view moves, or goes to a water site or a
  position; the chosen residue stays chosen.

### Problems and suggested fixes

- **Problems**: the whole model checked with the same rules as the Numbers card and the To check list: Ramachandran
  outliers, rotamer outliers (below the 0.3rd percentile of the Top8000 rotamers), CaBLAM outliers (Cα-trace and
  carbonyl conformation below 1 %) and Cα-geometry outliers (below 0.5 %), Cβ deviations of 0.25 Å or more, cis
  peptides not before a proline, twisted peptides, bond and angle outliers above 4 σ, cysteine pairs that can close a
  disulfide but are not bonded, disulfides off their geometry (SG-SG more than 0.1 Å from 2.05 Å, a Cβ-SG-SG angle more
  than 16° from 103.5°, or |χ3| below 40°), RNA sugar puckers that disagree with their phosphate (below), clashes,
  waters within 2.2 Å of an N or O (2.8 Å of a C or S) of another residue, missing atoms and a Q-score more than 0.3 below the value expected at the
  resolution. Ramachandran-allowed residues and cis-Pro
  peptides are listed under their own filters but are not counted as problems. The list can be filtered by kind, by
  **New** (introduced by edits) and by **Fixed** (removed by edits). The pucker check is MolProbity's (Chen et al.
  2010): the distance of the 3′ phosphate from the line of the glycosidic bond (C1′–N9 / N1) is 2.9 Å or more for a
  C3′-endo sugar and less for a C2′-endo one, and δ (C5′-C4′-C3′-O3′) says which the model has (60–105° C3′-endo,
  125–165° C2′-endo; Richardson et al. 2008); a nucleotide is listed when the two disagree or δ is in neither range.
  As in MolProbity, only RNA is checked (B-DNA sugars have δ of 120–145°). Clicking a problem centres it and shows the tools
  for it, the one to try first highlighted (key s) with the reason it is suggested: a missing side chain is filled, a
  cis peptide is turned trans, a twisted peptide, a Cβ deviation and bond / angle outliers are refined in place, a
  rotamer outlier gets the best-fitting rotamer, Ramachandran outliers, Cα-geometry outliers and Ramachandran-allowed
  residues are rebuilt (**Rebuild**, then the peptide flips and a backrub), CaBLAM outliers get a flip of the peptide
  before the residue (then the one after it, a rebuild and a backrub), clashes are refined in place (then auto-fit), and
  low Q is refined in place (then auto-fit, tug or a backrub). This order was measured on β-galactosidase (PDB 6CVM chain A in EMDB map EMD-7770, 1.9 Å) with
  problems put in: the first suggestion removed the problem for 81 % of Ramachandran outliers, 89 % of CaBLAM
  outliers, all Cβ deviations, cis peptides, missing atoms, bond outliers and clashes, 80 % of rotamer outliers, 75 % of
  twisted peptides and low-Q residues, 70 % of angle outliers and 2 of 4 Cα-geometry outliers ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/guide-shared-measurements.md)). Rebuild
  comes first for Ramachandran outliers, Cα-geometry outliers and Ramachandran-allowed residues; it takes longer than a
  flip and leaves a new problem nearby somewhat more often. A Cβ more than 1 Å off is
  marked as a possible inverted Cα (D-amino acid); refinement restores the hand under the chirality restraint, and the
  density should be checked there. Each runs as a refinement or a proposal kept by Accept and dropped by Reject. n / p step through the list;
  the problem being worked on stays in it, marked fixed, until n / p move on. After every accepted edit, undo or
  redo, the residues near the moved atoms are checked again (0.04 - 0.14 s on chain A of 6CVM;
  [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/guide-shared-measurements.md)), so each problem is shown as open, fixed or new.

### Tools

- **Tools** act on the chosen residue. Each runs as a refinement or produces a proposal to accept or reject, and each
  is recorded as an edit that can be undone.
  - **Chain** refines the whole chain of the residue (a few updates per second for 8,000 atoms on the CPU).
  - **Regularize** optimises the zone's geometry without the map.
  - **Anneal** first perturbs the zone (a short simulated-annealing run with the same restraints and map, no force
    field) and keeps the result only when it ends at a lower target value than a plain refinement.
  - **Rigid body** fits the zone (or a range chosen in the strip) or the whole chain into the map as one rigid body.
  - **Swing** (Move into density, Shift+Z) is for a chain end that runs out of its density, such as a terminal helix
    or strand on another hinge angle than the map shows. Rigid body and flexible fitting start from the present
    placement and stay near it; Swing searches all orientations. The segment runs from the chosen residue to the nearer
    end of its chain (or is a range chosen in the strip that reaches an end), and it is turned as one body about the
    Cα atom of the residue that joins it to the rest, so the bond into the rest keeps its length. Every orientation on
    a 12° grid, with shifts of up to 2 Å, is scored by the map at the segment's backbone and Cβ atoms, blurred to 1.75
    times the resolution, less a penalty for clashes with the rest of the model; residues of NCS copies that match the
    segment are left out of that penalty, because they are usually misplaced in the same way, and the segment instead
    must not clash with itself placed on each copy. The best placements are refined locally, ranked in the map at the
    resolution, and the best of up to five distinct ones is mended by a flexible fit of the segment and its hinge
    (the anchor and two residues further in). ▶ (or Shift+Z again) rejects it and starts the next placement, and Accept
    keeps it as one edit. The hinge setting (+1 to +3) also tries anchors that many residues further in. On a
    β-galactosidase model in a 2.6 Å map (D2, four chains), residues 1 - 6 of each chain lay outside their density
    (chain A's segment: Q 0.151). Swing turned them about residue 7. In chain A it raised the segment's map-model
    correlation (in a 2.5 Å mask around its atoms) from 0.292 to 0.639 and its mean Q from 0.151 to 0.451, against
    0.332 and 0.272 after a rigid-body fit and 0.290 and 0.104 after a flexible fit of the same residues. Each chain
    searched on its own gave
    the same placement after superposition by the NCS operators ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/guide-shared-measurements.md)).
  - By hand › Torsions (Shift+E; in Exemplar's Fix and Build modes, where Shift+E selects the helix, strand or loop, its
    button) lists the chosen residue's torsions as sliders: χ1–χ4 of an amino acid, or every
    rotatable bond of a ligand or other residue (a bond outside rings with heavy atoms beyond both ends; the smaller
    side turns). Dragging a slider turns that side about its bond, shown as a proposal before Accept; nothing is refined.
  - By hand › Move (Shift+U) is a mode: a drag that starts on an atom moves its zone (the range chosen in the
    strip, else the sphere of the bar's diameter around that atom's residue) as one body, a plain drag shifting it and
    Shift-drag turning it about its centre. The result is a proposal; Refine afterwards mends the bonds at its edges.
  - **Auto-fit** sets the side chain to the library rotamer that best fits the map. ◀ ▶ (`,` `.`) step through the
    rotamers in order of fit, each refined with the residue alone.
  - Split A/B divides the chosen residue's side chain (from Cβ; the backbone is shared) into two conformers: A, the
    one the tools edit, and a copy B kept beside it and drawn in violet, each with half of the residue's occupancy.
    Swap makes the other conformer the edited one, so B is fitted with the same tools (rotamers, Torsions,
    refinement), and the line beside the buttons gives the conformers and their occupancies (* the edited one). Both
    are written with the model (alternate locations A and B), follow the residue's backbone when it moves, and are kept
    in the edit history and in a job made by Save…; the conformer kept aside does not enter refinement, and the
    edited one is refined at full weight. Merge returns the residue to one conformer (the edited one, with the whole
    occupancy). A new chain ID or numbering takes both conformers along; a mutation to another residue type drops the
    one kept aside; rebuilding a split residue as itself (Fill, Rebuild) is refused until it is merged.
  - **Pepflip** rotates the peptide after the residue by 180° and refines the four surrounding residues.
  - **Backrub** rotates the residue together with both its peptides about the C-alpha atoms of its neighbours (±30°)
    to the best angle and rotamer in the map.
  - **Rebuild** (Shift+Y) rebuilds the backbone of the chosen residue ± 2 (or of a range chosen in the strip, 2 to 8
    residues) while the residues before and after it stay in place. Backbone conformations are drawn from the Top8000
    Ramachandran distributions of each residue, closed onto the residue after the stretch by cyclic coordinate descent
    (Canutescu & Dunbrack 2003), adjusted in torsion space toward the map, and scored by the map, the Ramachandran
    distributions, clashes and the CaBLAM Cα-trace levels. The best of up to five distinct candidates is refined in the
    map with its side chains auto-fitted; ▶ (or Shift+Y again) rejects it and starts the next candidate, and Accept keeps
    it as one edit. It is meant for a stretch in the wrong conformation, which refinement cannot leave: on 6CVM chain A
    in EMD-7770 (1.9 Å), stretches of 4, 6 and 8 residues set straight (Cα 4.9, 8.7 and 14.9 Å rms from the deposited
    model) came back to a median Cα rmsd of 0.28, 0.21 and 0.53 Å with the first candidate and 0.23, 0.21 and 0.52 Å with
    the best of the first three, where refinement ended at 1.4, 2.1 and 6.1 Å. Smoothly displaced stretches (4 Å
    rms) are refined back as well by a zone refinement (0.28 - 0.43 Å) as by a rebuild (0.31 - 0.65 Å). Finding the
    candidates took a median of 0.7, 1.6 and 5.6 s on the CPU for 4, 6 and 8 residues, the refinement after it 4 - 17 s
    ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/guide-shared-measurements.md)).
  - **All** refines every chain together (one update every 1.7 s for the 33,000 atoms of the four β-galactosidase
    chains on the CPU, 4 updates per second for one chain of 8,000 atoms). Stop or Reject ends it.

### Building

- **Build** adds, removes or renames atoms. The restraints are rebuilt for the new model each time (~0.2 s for 9,000
  atoms; [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/guide-shared-measurements.md)), and Undo / Redo and the saved edits move exactly across these changes.
  - **Mutate** changes the chosen residue to another amino acid. The side chain is placed at the library rotamer that
    best fits the map, followed by a running refinement of the residue and its neighbours. Accept keeps the mutation
    and its refinement as one edit; Reject reverts both.
  - **Add residue** adds a residue at the end of a chain. Every phi / psi combination of the new and the last residue
    is scored against the map, the Ramachandran distributions and clashes, and the result is refined. Its type is the
    one the sequence has at that place (the Sequence box, else the sample's sequences) when the chain matches the
    sequence as the sequence viewer aligns it and the end residue and the three before it sit on consecutive positions
    with the same types; the side chain starts from its best rotamer. Otherwise (no sequence, no such match, the
    sequence ends there, or that position is modelled elsewhere) it is an alanine and the status line says why.
    **Mutate** changes the added residue to another type.
  - **Cis ↔ trans** isomerises the peptide after the residue and refines it.
  - **Residue** and **Side chain** (atoms beyond CB) delete the corresponding atoms. **Range** (Shift+Delete) deletes
    the residues of the chosen range, and **Chain** (Ctrl+Delete) every residue of the chain. Each deletion is one edit
    (Ctrl+Z restores it), no peptide bond is made across a deleted range, the live numbers, the problems list, NCS
    copies and the user's restraints follow (a restraint to a deleted atom waits, and returns with Undo), and a saved
    job holds exactly the model as edited.
  - **Add sugar** attaches a sugar to an Asn ND2, a Ser OG / Thr OG1 or a free oxygen of a sugar. The sugar list has
    the common pyranoses with their anomers (GlcNAc NAG / NDG, Man BMA / MAN, Gal GAL / GLA, L-fucose FUC / FUL, sialic
    acid SIA / SLB, xylose XYP / XYS, GalNAc NGA / A2G, glucose BGC / GLC); the second list chooses the atom it links to.
    With auto, the sugars the glycan trees expect at that residue (else the standard linkages: core fucose α1-6 / α1-3
    on the first GlcNAc, galactose β1-4, sialic acid α2-3 / α2-6, GlcNAc β1-2 on mannose, xylose β1-2 on the β-mannose,
    GalNAc α on Ser / Thr, among others) are all fitted and the best one in the map is added. The search places the
    sugar's anomeric carbon at the link's bond length and angle and scans the two link torsions, and, for a link on a
    CH2 oxygen (O6, Ser OG), the turn of that oxygen. Every glycosidic link is restrained during refinement: the bond, the
    angles at both atoms, the anomeric carbon's chirality (α / β and D / L as in the monomer library) and the
    exo-anomeric torsion.
  - **Next sugar** (l) follows the glycan trees. From the chosen Asn, Ser, Thr or sugar, every sugar a tree expects next
    on the whole glycan is fitted, and the first one in the tree's order (core first) that the map supports is added. A
    fit is supported when its density reaches 0.35 times the median map value at the model's atoms and the map's
    standard deviation in the solvent next to the model. When none is supported, the message names the best candidate
    and its density against the level it needed. **Glycan tree** chooses the tree: auto (every tree the built glycan is
    consistent with), complex (core fucose, bisecting GlcNAc, up to four sialylated antennae), high-mannose (up to
    Glc3Man9GlcNAc2), hybrid, plant (core α1-3 fucose, β1-2 xylose, Lewis a antennae), paucimannose, or O-linked mucin
    type (cores 1-3 on GalNAc). **Build tree** (Shift+L) repeats Next sugar until the map supports no further sugar; the
    sugars are refined together and kept or undone as one edit. The line under the buttons shows the glycan as a tree,
    the tree types it fits and the sugars expected next. In model maps at 3 Å of 25 deposited glycans, 91 of 108 sugars
    were rebuilt within 1 Å of their deposited place, mostly failing at α1-6 arms (scripts/modelbuild_eval.py). In the
    2.8 Å map of the SARS-CoV-2 spike (EMD-21452), 14 of 21 deposited sugars came back and 16 more were built beyond the
    deposited model, so in experimental maps Next sugar, one sugar at a time, is the safer choice than Build tree
    ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/guide-shared-measurements.md)).
  - **Walk tree** moves along the glycan: **Parent** (i) toward the protein, **Child** (Shift+I) to the first sugar
    on this one, **Branch** (b) to the next sugar on the same parent (or on the parent's parent).
  - **Disulfide**: when a cysteine is chosen, the list holds every cysteine whose Cβ lies within 7 Å of it (its bonded
    partner first, then those that can close a disulfide, each group nearest first), with the present SG-SG distance, whether both χ1 angles can close a disulfide with the Cα and Cβ atoms held,
    and the map at the SG positions that would close it (in rmsd). **Form** (Shift+S) bonds the chosen cysteine to the
    partner selected in the list (by default the nearest free one that can reach it): the SG atoms are placed where both
    side chains close the bond (SG-SG 2.05 Å, Cβ-SG-SG 103.5°), and the two residues and their neighbours are refined
    until Accept. **Break** (Shift+X) removes the chosen cysteine's disulfide and refines in the same way. Accept keeps
    the bond change and its refinement as one edit; Reject and Undo revert both. Form refuses a pair the geometry
    cannot close. In BPTI (5PTI) with one SG turned 160° (SG-SG 3.7 Å), Form brought the pair to 2.02 Å in 4 s on the
    CPU ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/guide-shared-measurements.md)). The saved model carries the disulfides as records.
  - Waters: **Find** marks map peaks above the level (in rmsd) that lie 2.4–3.4 Å from an N or O atom and are clear of
    other atoms and of each other. The default level is 1. On β-galactosidase at 1.9 Å, 98 % of the sites found were
    deposited waters, and 57 % of the deposited waters next to protein N / O atoms were found ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/guide-shared-measurements.md)). **Add**
    inserts them.
    **At centre** places a water or an ion (Mg, Na, Ca, Zn, Cl, K, Mn, Fe³⁺, Fe²⁺, Cu²⁺, Cu⁺, Ni, Co, Cd, Hg, Br, I; by their
    PDB codes) at the map peak nearest the view centre. Waters and
    ions are restrained to their placed positions by a tether, not by metal-ligand distance restraints.
  - Build › Blobs › Find (g) runs the analysis of the Unexplained density job on the present model: the map minus
    the model's map scaled per resolution band, in the noise of the half maps, each blob tested on both half maps. The
    blobs are listed largest first with their kind (side chain or misfit, ligand, along the model, large, elongated),
    whether both half maps show them, peak z, volume and the nearest residues; g (or ▶ / ◀) centres the view on the
    next. The result is kept until the model changes; the z map is written to the job's model_edit/maps folder.
  - The Find waters and Blobs results each open under a one-line header: ▾ hides the sliders and lists, leaving the
    summary (sites, placed waters that break a rule, blobs) and ◀ / ▶ in use, and is remembered per panel in the
    browser; ✕ closes the result, its list and its rings, until Find is used again. The lists scroll inside the panel.
  - Build › Register › Scan asks whether the sequence is threaded where the map says. The range (or the chosen
    residue's chain) keeps its backbone; the chain's own sequence is slid along it by up to 4 residues either way, and
    each threading is scored by the map at each residue's best library rotamer of the type the threading puts there
    (in EMDB maps at 2.2 and 3.0 Å with their deposited models, 16-residue stretches retyped by +1, +2 or -3 residues
    were found with the correct inverse shift in most cases, and no stretch as deposited was flagged). The result
    reads shifted, possibly shifted (look at the side chains first), in register, or not
    decided; Apply shift retypes the stretch by the best threading (side chains from the library, one edit), to be
    refined next. A stretch shorter than 16 residues is decided only when the difference is large.
  - Build › Fragment › At centre places an ideal poly-Ala helix (or strand) into density at the view's centre that the
    model does not hold (Blobs goes there): the density's long axis, both chain directions, the turn about the axis and
    shifts along it are scored by the map at the backbone and C-beta atoms and by clashes, the best is polished and
    refined until Accept. The number of residues is taken from the density's length when the box is left empty. It is
    a new chain numbered from 1.
  - Build › Sequence › Thread finds where the chosen range (or the chosen residue's chain, such as a placed helix) sits
    in the sequence given in the box (one-letter or FASTA). At each residue every amino-acid type is built in each of
    its library rotamers and scored in the map, and the sums along every offset of the sequence are compared; z is
    against shuffled sequences. Apply gives the fragment the sequence's types from the best offset and numbers it as the
    sequence (one edit); refine it with rotamers next.
  - Build › Extend › From the end grows the chosen chain end by the next residues of the sequence in the Sequence box
    (the chain is aligned to it to find the end's place), one residue at a time: added, given its type, refined and
    accepted, so the view follows each one; Stop ends it after the residue being built. When the end is a helix the new
    residue is searched only near helical torsions. It stops, taking that residue back, where the map at the new
    backbone falls under 60 % of the end's own level. Each residue is its own edits (Ctrl+Z steps back). Measured on
    deposited models in EMDB maps: strands, loops and helices at 2.2 Å and strands and
    loops at 3.0 Å come back close to the deposited model; helices at 3.0-3.5 Å and stretches at 4 Å drift after a few
    residues, where Fragment and Copy do better.
  - Build › Extend › Fill gap fills the chain break next to the chosen residue: the missing residues (by the
    numbering; their types from the Sequence box) are grown from both ends towards each other as Extend grows them,
    each end stopping where the density fails; when the ends meet, the junction is rebuilt with its ends held and
    closed. A gap the ends do not close is reported, never forced.
  - Build › Build here runs Structor's detector and builder on a sphere (18 Å by default) at the view's centre or
    ahead of the chosen chain end, on the density the model does not hold: everything within 2.75 Å of the model's
    atoms (1.8 Å of side chains and free ends) is left out, so chains already built, other chains and symmetry copies
    are never built over, and new residues join a chain only at its free ends. At centre continues the nearest free
    end in the sphere, or makes the best unbuilt fragment a new chain; Continue chain continues the chosen end. The
    chain grows by a few residues per step (5 by default), each step refined with rotamers and accepted as one edit
    while the view follows; it stops at the density floor of Extend, a clash, another chain end (joined to it),
    nothing unbuilt, or Stop. Types come from the Sequence box (the end's place in it), the network's guesses (marked
    as guesses) or poly-Ala. A step that stops four residues or fewer short of the next piece of its chain closes them
    as Fill gap does, in the same edit. A longer gap of the chain (the Sequence box agreeing with the numbering) is
    built by Structor on the gap's density corridor: the unbuilt density between the two ends within the gap's
    length times 3.8 Å, outside the model's zone. From an end facing a gap of more than six residues this runs
    first and is kept only when it closes the gap at its length; when a step stops at a gap, the corridor's runs from
    the two ends that fit the sequence's register are added. Missing parts lists the gaps and ends the chains lack
    against the Sequence box; each can be previewed as a ghost and built (a gap by Structor's path of the gap's
    length, else the corridor and Fill gap for what it leaves, or by Fill gap, the better kept). Measured on four
    EMDB maps at 2.2-3.1 Å with deposited stretches deleted: 20- and 40-residue gaps came back 371 of 480 residues at
    0.68 Å C-alpha rmsd (Fill gap 187 at 2.11 Å; a Structor job told the deleted region 465 at 0.72 Å), 5- and
    10-residue gaps 115 of 120 at 0.79 Å (Fill gap 94 at 1.81 Å), chain ends 71 of 90 at 1.16 Å (Extend 43 at
    1.45 Å), at about 3 s per residue. At 80 points inside complete models it added 6 residues; those traced
    continued deposited chain ends, none lay on a modelled chain ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/exemplar-build-here.md)).
  - Build › Nucleotide adds a nucleotide (A, C, G, U or DA, DC, DG, DT) after the chosen nucleotide's 3' end or
    before its 5' end: placed by one step of an A-RNA or B-DNA helix (the chain's kind) on the chosen nucleotide's
    sugar, fitted with its O3'-P link held, and refined until Accept. Build › Nucleic acid places an ideal A-RNA or
    B-DNA strand of a sequence (5' to 3'), or with duplex a double helix with its complement as a second chain, into
    the density at the view's centre: its helix axis on the density's, both directions, the turn about it and shifts
    scored by the map. The helix geometry is the average of the middle steps and base pairs of two deposited
    structures, B-DNA from PDB 1BNA and A-RNA from PDB 1RNA.
  - Build › Modify replaces the chosen residue, or the chosen range, by any polymer-linking residue of the PDB Chemical
    Component Dictionary (or a .cif file): a modified amino acid (SEP, MLY, TYI) for one residue, or a chromophore
    for several (GFP's CRO replaces three, numbered as the middle one). It is lined up on the backbone's ends, fitted
    to the map with its links to the neighbours held, and refined until Accept; its links are kept as peptide bonds
    and, when the restraint library does not have it, its geometry as placed (including the flat conjugated bridges).
  - Build › Ligand places any chemical into density at the view's centre that the model does not hold (Blobs goes
    there): give its PDB Chemical Component Dictionary code (ATP, HEM, STI; the entry is fetched from RCSB once and kept
    in the project's models/ccd folder), a file of the project (.cif chem_comp, .sdf / .mol, or a .pdb of one
    residue), or smiles: followed by a SMILES string (its 3D coordinates made by RDKit, installed with Celeris). Conformers from the torsions of its rotatable bonds, rotations (random and along the density's own axes)
    and shifts are scored by the map at its atoms and by clashes, the best few polished; ◀ / ▶ step through the
    distinct poses before Accept. It is refined with the restraint library's geometry when the library has the
    molecule, else restrained to its own ideal geometry (bonds, angles, its chiral centres and flat rings kept). The
    Ligand report job then gives its evidence. A covalent ligand or group: choose the residue and give the bond as
    residue atom - molecule atom (OG-S for a sulfonyl on a serine, SG-C21 on a cysteine); the molecule's leaving atoms
    on that atom (the CCD marks them) are dropped, the bond is held while it is placed (the view's centre is not needed)
    and restrained in refinement at the sum of the two covalent radii.
  - Build › Restraints gives a ligand that the restraint library does not have (or a changed one) its own restraints.
    File… reads a restraint dictionary made elsewhere: the monomer-library mmCIF that AceDRG, eLBOW (Phenix) and Grade
    write, with the compound's atoms, bonds, angles, torsions, planes and chiral centres. Before it is used it is
    checked: every atom that a term names must be defined, bond lengths must be in Å and angles in degrees (a file in
    nm, pm or radians is refused with the reason), every heavy atom must be bonded to another heavy atom, and when the
    model already holds a residue of that code, every atom of the residue must be in the dictionary. A dictionary that
    passes is kept in the project's models/restraints folder, used from then on by every refinement of the editor, and
    handed to every job saved or started from the session (the Refine model in map setting `ligand_restraints`). An
    .sdf, .mol or .mol2 file, or a SMILES string with RDKit, makes the restraints instead: RDKit (installed with Celeris;
    if it has been removed, the button says so) builds a 3D conformer (ETKDG) and optimises it with the MMFF94
    force field (UFF for the organic atoms of a molecule with a metal, the metal kept on its ligating atoms); the
    bond lengths and angles of that conformer become the targets, with one torsion for each rotatable bond, a plane
    for each aromatic ring and conjugated group, and the chiral centres it defines. The result is written in the same
    dictionary format, so other programs read it too. Place then puts the ligand of that code into density as Ligand
    does, restrained by its dictionary; ✕ beside a dictionary stops using it. Made from the CCD entries' own atoms and
    bonds, RDKit's targets differ from the CCD's ideal coordinates by 0.017 / 0.012 / 0.041 Å (bonds) and 5.7 / 2.6 /
    2.9° (angles) rms for ATP, NAG and HEM, and from the restraint library's (geostd) targets by 0.028 / 0.023 Å and
    4.3 / 1.8° for ATP and NAG; the largest differences are at ATP's phosphates (P-O-P angles 119-124° against 137-140°
    in geostd) and HEM's carboxyl groups. From the entries' SMILES NAG came out the same (0.012 Å,
    2.6°), ATP's bonds differed by 0.053 Å from the CCD's (the SMILES does not name the phosphate oxygens), and HEM's
    SMILES gave no 3D conformer, which the refusal says (made from the CCD entry it works). Each dictionary took under
    0.1 s ([data](https://github.com/dzyla/celeris/blob/main/records/data/ligand-restraints-2026-11-22.json)). Where geometry matters more than speed, a
    dictionary from AceDRG or eLBOW (or the one in the restraint library) is preferable.
  - Build › Symmetry copies the chosen residue's chain by the map's symmetry, which the user states (it is never
    detected): a point group (Cn about z, Dn with its 2-fold about x, T, O or I in RELION's axis conventions) about the
    centre of the map box, and/or a helical screw (rise in Å and twist in degrees per subunit along z, with the number
    of copies on each side). Each operator's copy becomes a new chain in one edit; a copy whose C-alpha atoms mostly
    sit on atoms already in the model is left out, so applying the symmetry again adds only the missing copies. The
    copies are identical to their source, so the NCS tools pair them and Apply to NCS copies keeps them alike.
  - Build › Copy copies residues of a reference chain into a chain: give the chain and range to fill ("B 120-140", or
    choose a range), the reference chain, and a model file of the project (empty: this model, a copy of another chain
    of the same sequence). The reference is superposed on the chain's residues around the range by their sequences
    (iterative least squares on the paired C-alpha atoms, outliers dropped; the method of pdb_align), its numbering is
    put on the chain's, and the residues the chain lacks (missing) or all of the range (replace) are copied in and
    refined until Accept.
  - Build › Waters › Find lists every candidate water site above the level: map peaks with an N or O of the model
    within 4 Å and no atom within 2 Å. Sliders choose which are shown: the density at the site (σ), the nearest N or O
    distance (from, to), the number of H-bond partners within those distances, the clearance from carbon and the
    spacing between sites. The shown sites are blue rings, faded with depth like the atoms; each list entry (height,
    partners, distance to the nearest partner) centres the view there, ◀ / ▶ step through them, "add" puts one water
    in, and Add puts in all shown (one edit). The list and its sliders stay after either: the added sites leave it, a
    site that would clash with an added water or lies within the spacing of one is no longer shown, an added water
    counts as an H-bond partner of the sites near it, and "add" on the current site moves on to the next one. Add all
    N puts in the N sites the sliders pass in one edit (one Undo takes them back; above 50 it asks first). "not water"
    dismisses a site whose peak is a residue, a glycan or a ligand: it leaves the list and Add all, and stays dismissed
    (within 1 Å) when Find runs again in this editing session, a page reload included; Bring back lists the dismissed
    sites again.
  - Build › Waters › Check placed tests the model's waters by the same sliders, each water's numbers taken as a
    candidate site's (the map at its oxygen, the distances to the nearest N or O, to carbon and to any heavy atom, the
    H-bond partners, its own atoms left out): a water is listed when it breaks any rule, with each rule it breaks and
    its numbers (for two waters nearer than the spacing, the one on less density). The list follows the sliders as they
    move; each name goes to the water (a white ring; the listed waters are orange rings), "delete" removes one, and
    Remove all N that break a rule removes the listed ones in one edit (one Undo takes them back).
  - Build › Labels: Chain ID moves the chosen range (or the chosen residue's chain, with its waters and ligands) to
    another chain ID; Shift numbers adds a number to the residue numbers, Start at numbers them from a given number
    (insertion codes kept). A change that would use a chain and residue number twice is refused. Build › Occupancy · B
    sets either for every atom of the range or the chosen residue. Each is one edit (Ctrl+Z undoes it).

### Around the centre

- **Crosshair** (c, as in Coot) marks the rotation centre and shows, at the top left, the atom nearest to it (chain,
  residue, atom, B-factor, occupancy, position in Å).
- **Environment** (e) draws the hydrogen bonds (N / O donor and acceptor 2.5–3.5 Å apart, angles above 90°) and the
  heavy-atom pairs that are too close (overlapping by 0.4 Å or more with Probe's radii, no hydrogens: a quick rule that
  follows moving atoms, not the clash list of the clashscore) of the residue at the centre as dashed lines with their
  lengths. They are updated during a running refinement.
- all atoms (H) (Shift+H) places hydrogens as MolProbity does within the environment's radius (6 Å for the residue)
  and draws them, with the hydrogen bonds (blue dashes) and the clashes (pink, overlap of 0.4 Å or more) by Probe's
  all-atom rules instead of the heavy-atom ones. Clashscore gives the whole model's all-atom clashscore and its worst
  clashes; clicking one goes there. Write with H writes the edited model with its hydrogens (mmCIF) for a program that
  needs them; the model being edited stays without hydrogens. Unlike the clashscore's placement, it turns no OH, SH or
  NH3+ hydrogen closer than 1.5 Å to a heavy atom other than its own (Reduce's score can aim such a hydrogen at an
  acceptor that is too close), it gives every ligand with a Chemical Component Dictionary entry its hydrogens, and a
  His may carry hydrogens on both ring nitrogens where its surroundings score higher that way (on 262 neutron
  structures the His states then match the deposited ones for 60.6 % of 687 His, against 57.9 % for the clashscore's
  placement and 58.1 % for Phenix's Reduce; [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/guide-shared-measurements.md)).
- **Restraints** draws the user's restraints near the centre: green within 1 σ of the target, yellow at 2 σ, red
  from 3 σ (reference restraints only where they deviate by 2 σ or more).
- The difference map of the present model is a row of **Maps** (above): the map minus the model's map scaled per
  resolution band, in the half maps' noise, drawn at +level green and −level red.
- Around the centre › Reference overlays another model of the project (an earlier model, a predicted structure, a
  homologue): give its file and Overlay. It is superposed on the model by sequence - each of its chains on the model
  chain it matches best, all paired C-alpha atoms in one least-squares fit with outliers dropped - and drawn thin in
  blue near the centre; the line under it gives the fit's rmsd and each chain's identity. Superpose (key z, described under
  The layout) does more.
- Starting model (Shift+G; in Exemplar's Show menu) draws the job's model as the edits started from, thin and orange
  near the centre, and lists the residues whose atoms moved more than 1 Å since, the largest move first.
- **Measure** (Shift+M, or Pick atoms): Distance, Angle or Torsion; clicking 2, 3 or 4 atoms adds the measurement,
  drawn as dashed lines with its value and listed with the atom names. Measurements follow the atoms while they move
  and stay until Clear (or ✕ on one); an edit that changes the number of atoms removes them.

### NCS copies and restraints

- **NCS**: copies of a chain are found and superposed on their C-alpha atoms. Two chains are copies when their
  residues pair (by number, or else by a global alignment of the sequences) over at least 70 % of the shorter chain,
  at least 95 % of the paired residues are the same, no 10 consecutive positions hold 3 or more differences (a
  different residue, or one the other chain lacks while it is continuous there; residues left unmodelled in one copy
  do not count), and at least 60 % of the paired residues lie in runs of 7 C-alpha atoms that superpose within 1.5 Å.
  The last two rules separate different antibodies, whose framework and constant domains are nearly the same but whose
  CDRs differ: in the light chains of an IgG b12 (PDB 1HZH) and the Herceptin Fab (1N8Z), 78 % identical with 8
  differences in residues 24-32, or in a Herceptin heavy chain with five residues of CDR-H3 changed (97.7 % identical).
  Heavy and light chains form separate groups. The panel lists each group with each copy's identity (the details on
  hovering), and below it the similar chains that are not copies with the reason. ✕ takes a chain out of its group,
  Join adds a similar chain to one, and Automatic groups returns to the groups found from the model; the groups set by
  hand are kept with the job's edits. The other copies are drawn as thin lines over the copy at the centre (the
  displayed copies can be ticked). **Apply
  to NCS copies** transfers the range chosen in the strip (otherwise the residues of the last edit, otherwise the chosen
  residue) onto the same residues of every ticked copy, each superposed locally on three residues on either side, and
  refines them there until Accept. The operation is one edit and is undone as one. o moves to the same residue in the
  next copy.
- **Restraints** (used by every subsequent refinement, tool and build operation of the tab; stored with the edits and in
  the job created by **Save…**):
  - **Pick two atoms** adds a distance restraint at the current distance (σ 0.1 Å; target and σ can be changed in the
    list).
  - Bond › Pick two atoms makes a bond between two atoms within 4 Å (an isopeptide, a group on a side chain, or, when
    one is an ion, a metal site): it becomes part of the model's topology (bond restraint at the sum of the covalent
    radii, σ 0.02 Å; a metal site at the distance when it was made, σ 0.05 Å; the pair is no longer a contact), it is
    written as an mmCIF _struct_conn row (covale or metalc) and a PDB LINK record, and it is listed with Remove.
    Refine then pulls the atoms to the bond.
  - **Reference** restrains every pair of atoms of one chain that are 2.7–5 Å apart to their distance in the job's
    model (as in ProSMART: σ 0.2 Å with a robust function, so that a strongly deviating pair stops pulling and a real
    conformational change remains possible).
  - **Helix / strand** restrains the backbone hydrogen bonds of helices and strands to their geometry at the time the
    option is switched on. The same option holds the hydrogen bonds of the nucleic-acid base pairs
    present at that time (Watson-Crick G-C, A-U and A-T, and G-U wobble pairs: every hydrogen bond of the pair within
    3.4 Å and the C1′ atoms 9.5–11.5 Å apart) at the standard pair distances (2.8–2.95 Å), with the same σ and robust
    function. Extend does not apply these restraints to the residues it adds.

### Maps

- **Maps** (a tab of the right column in Exemplar, the top of the Display panel on the job page) lists the maps loaded
  for the job, at most eight. A new session lists this job's map alone, shown in the 3D view and used as the refinement
  target. Each row has a visibility tick, its colour, its name, its contour level in σ (the map's rmsd: a number, or the
  slider when the row is chosen), its B, its style, buttons that move it up or down the list, and a ✕ that removes it.
  The row's information line gives where the map comes from, its resolution, its correlation with the job's map, and
  whether it was resampled or mirrored. Clicking a row's name chooses it: the mouse wheel and the + and − keys then
  change that map's level, 0.1 σ a step.
- Maps are added with **Add** from the list of choices (this job's map, the sharpened, unmasked and half maps of its
  refinement, Sharpen and DensityModify jobs on it, any other map of the project, and the difference map of the present
  model), with **+ Sharpened** (B −60 Å²) and **+ Blurred** (B +80 Å²) for the chosen map, or from a file: a path inside
  the project followed by Enter, **Browse…** for a file of the project, or **Upload…**, which copies a .mrc or .map file
  from the browser's computer into the project (uploads/maps/) and adds it. Each map is placed on this job's map grid:
  resampled exactly when pixel size or box differ, and mirrored when the job was refined in the mirrored map (the hand
  that correlates with the job's map is kept). A compressed (.gz) map or a file outside the project is refused; Import
  a map (ImportMap) brings such a file in. The same map at two B values is two rows.
- B sharpens (negative values, low-pass filtered at the map's resolution) or blurs (positive values) one map, between
  −400 and +400 Å², applied when the field is left. For a 360³ map the first computation takes well under a second;
  later ones come from a cache.
- Style: one map at a time is held by the 3D view, marked ◉, and drawn as its solid or transparent surface (style
  surface; the Density bar's Solid and Transparent) or as its mesh (style mesh, or the bar's Mesh). Every other visible
  map is drawn as a mesh of its own colour and level within the map radius around the view centre, so several meshes
  (at most eight) can be compared at once; "to view" moves the 3D view to a row's map. Where lines of two meshes
  coincide, the map higher in the list is drawn on top; elsewhere the depth decides. The difference map is drawn at
  +level in green and −level in red (its level in z, the half maps' noise): green where the map holds density the
  model does not explain, red where the model has atoms the map does not support. It follows the Go to blob analysis
  after edits.
- Shared by all maps: the map radius (one sphere around the view centre), **Mesh sampling** and the mesh's style, width,
  depth cue and Fine setting (under Display). Mesh sampling at ×1.5, ×2, ×2.5 or ×3 draws the mesh on a finer grid than the map's: each
  mesh's sub-box around the view centre is interpolated in Fourier space (its spectrum zero-padded), so values, rmsd
  and the level in σ stay the same and the grid stays in register with the atoms. On a 2.0 Å map at 0.91 Å/px the
  contour lines at ×2 follow aromatic rings and side chains that the map's own grid draws as angular facets. The finer
  grid is for display only: interpolation adds no information, so the editor refines on the map's own grid, and the
  solid and transparent surfaces stay on that grid. Each sub-box is computed when it is fetched; no finer copy of the whole map is written.
- Refining against: the "refine" choice of one row is the map (at that row's B) that Live, Refine zone, rotamer fits
  and water placement use. Changing it is an edit of its own in the editor's history: **Undo** returns to the map
  before, the session's saved state keeps it (a reopened session refines against the same map), and Save as job
  records it with the maps each accepted edit was refined against. The change is refused while an edit is open, since
  a running refinement keeps the map it started with. The Exemplar header names the map ("refining against: …").
  Q-score, CC mask and the checks are always measured in the job's own map, so the numbers of different sessions
  remain comparable. A job refined against one half map (`use_half`) lists and refines against that half alone, at any
  B: every other map holds the other half, its FSC_free test.
- The panel (maps, levels, colours, visibility, styles, the order and the refinement target) is kept per job in the
  project, so a reload or another browser opens the same maps. A map file deleted since is left out, with a note.
- Mesh with a Radius above 0 draws the contour surface as thin lines (blue, or the chosen map colour; distant lines
  fade toward the background), within that distance of the view centre. Display > Density > Mesh style chooses the
  lines: Triangles draws every edge of the surface's triangles, a wire mesh of the surface; Grid contours draws the
  surface's contours on the map's grid planes, without the triangles' diagonals, which is faster to compute on large
  regions; Automatic, the default, draws triangles unless the drawn region is large and then the grid contours, which
  the menu shows as "Automatic (grid contours: large region)". A region is large when more than 70,000 points of the
  grid the lines are made on lie inside the radius, or in the whole map for a map view (on a 1.0 Å/px map, a radius
  above about 24 Å, or about 11 Å with Fine), so changing the level never changes the style, and a radius or Fine
  change switches it exactly where the region crosses that size. Fine resamples the map at half its voxel size
  before the lines are made: a finer triangle mesh, or smoother contours on the same grid planes. The style is
  remembered in this browser and also applies to the map views' meshes, except that a map view with a cut,
  local-resolution colours or a mask shell, and a map whose lines exceed the line budget of the graphics card, draw
  the mesh on the grid planes whatever the setting. The mesh is recomputed when the
  view stops after moving away, or when the level, radius or style changes. On a synthetic test map (eight test
  fragments simulated at about 3 Å on a 1.0 Å/px grid, with noise), grid contours drew fewer lines than triangles and
  took less time. Radius 0 draws one mesh over the whole map.

### Structures

- *Structures* (a tab of the right column in Exemplar and on the job page of a model job) lists the atomic models that
  can be shown with the job's model, in groups: the job's own files (for a Structor job the refined model, the C-alpha
  trace, the model built before refinement and the pruned candidates), the job's input model, the models of the
  project's other model jobs, and the files in the project's models/ folder. Each row gives the file's chains, atoms and
  residues. A model is added with a path inside the project followed by Enter, a PDB or AlphaFold DB identifier
  (downloaded once into models/), *Browse…*, or *Upload…*, which copies a .pdb or .cif file from the browser's computer
  into models/.
- The job's model is marked active: the numbers, the residue list and the checks refer to it, and its row sets the
  page's model style and colour. On the job page, *Make active* on another model's row (for example Structor's C-alpha
  trace or the model built before refinement) scores that model in the job's map as the job's model was scored (the
  same map file, resolution and contour, and the job's half maps when they belong to that map; computed once in the
  background and kept with the job), and the page then shows that model's numbers, checks and residue list, read only.
  *Back to the job's model* returns to the job's own report. Exemplar always edits the job's model. Every other model is
  drawn with its own style (ribbon, C-alpha trace or
  sticks) and colour (one colour, by chain, by B, by Q-score where the file has a report, or by distance after a
  comparison). These models are read only when they are first shown, and they cannot be picked or edited.
- *Superpose* moves one shown model onto another (the active one included), either as whole models or chain to chain
  (the chains picked on each side, in order, are paired). C-alpha atoms are paired by a sequence alignment per chain
  pair (chains without a sequence, such as a Structor trace, by distance), and the fit is a least-squares superposition
  in which pairs farther apart than 2 Å are dropped, at most 10 % per round, until all remaining pairs lie within 2 Å,
  as in ChimeraX's matchmaker. The panel reports the RMSD over the kept pairs, the RMSD over all pairs, the sequence
  identity, and the same per chain pair. The move changes the view only: the file is not changed. *Undo move* and
  *Reset position* return the model to where it was, and *Save aligned copy* writes the model as it is drawn into
  models/ under a new name.
- *Compare as placed* pairs the C-alpha atoms in the same way without moving either model, for models in the same frame
  such as Structor's C-alpha trace, the model built before refinement and the refined model. It reports the RMSD, the
  median distance and the number of residues within 1, 2 and 3 Å. *Colour by distance* then colours the moved or
  compared model by each residue's C-alpha distance to its partner (blue at 0 Å, red at 3 Å or more, grey without a
  partner).
- Which models are shown, their styles, colours and positions are kept per job in the browser.

### Display

- Image (Shift+P, on the bar above the view) saves the view as it is drawn (model, map and labels) as a PNG
  image at the screen's resolution.
- **Look** (Display > Model): **Bright** (a soft key light, a headlight, and fog only behind the centre), **Coot** (Coot's
  colours, Emsley et al. 2010: flat shading, thin bonds, yellow carbons when coloured by chain) or **Classic** (a darker shading).
- **Context** (Display > Model): how the rest of the model is drawn while a residue is chosen. The chosen residue and
  the residues within **Sticks within** are the focus, drawn as sticks in full colour; the rest is drawn in the selected
  representation (sticks, ribbon or C-alpha trace). **Faint** (the default) draws it greyed, thinner and
  fading with depth; **Grey sticks** draws every other residue's atoms as thin grey sticks (no ribbon), to see whether
  the space around the focus is occupied or empty; **Normal** draws it as the focus; **Off** leaves it out. A bond from the focus to the rest is
  drawn half in each style, and the ribbon and the trace continue into the focus's sticks without a gap. Atoms of the
  rest can still be clicked, centred and tugged.

### Numbers, versions and saving

- **Numbers** (the health bar and the Numbers tab): CC mask, Q-score, Ramachandran favoured % and outliers, rotamer outliers,
  clashscore (MolProbity's all-atom definition, hydrogens placed; the same number as the report's), bond and angle
  rmsd. They are given for the whole
  current model, as the change since the job's model, and for the running zone (otherwise the sphere around the chosen
  residue). They are updated after every edit from the atoms that moved (the residues near an edit are checked again, with
  their hydrogens for the clashes, in a fraction of a second on 4 CPU threads; the first computation for a whole model
  takes longer).
- **Versions**: every accepted edit is saved immediately. A version is a named copy of the model with its numbers,
  made with **Save version…** and automatically after every accepted edit (the last 50 automatic versions are kept).
  **Restore** brings a version back as one edit (Undo returns to the previous model).
- Autosave: after every accepted edit, undo, redo or restore, the model as it is now is written to
  `data/NNN/model_edit/current.cif` and `current.pdb` of the job, linked under Versions, for opening in ChimeraX or Coot.
  The links download them under a name with the job's number and type, the newest version and the number of edits
  (`j051_RefineModel_v012_37edits.cif`); Exemplar's Export writes the model under the same name.
- The first edit starts a process for the job, which takes a few seconds because the map and restraints are loaded
  once. It runs on the CPU, which is faster than a GPU for zones of this size. The job's own files are never changed.
  Accepted edits are kept in its data folder until **Save…** creates a new **Refine model in map** job containing the
  edited model, its report and the comparison with the model it was edited from (an input for every job that takes a
  model).

The editor's numbers come from one calculation. For the whole model they are the job's model (the start), the model
now, and the change. For an edit that has not been accepted yet (a running or settled refinement, a proposal, a
building step) the editor evaluates the edit's zone at the new coordinates and reports the zone before and after, the
whole model after acceptance, and the problems the edit removes or introduces. The model after acceptance is the
model now with the affected residues (those within 5 Å of a moved atom, and their sequence neighbours) replaced, so the
predicted and the measured values agree after Accept.

The fix queue (under The layout) is updated after every accepted edit, undo, redo and restored version, and every
move of a problem between its lists is recorded with the edit that caused it.

The sequence of each chain is aligned with the sample's sequences (or a FASTA file) by a BLOSUM62 alignment with free
end gaps. Per chain the editor reports the matched sequence, identity and coverage, substitutions, residues absent from
the reference, unmodelled stretches of the reference (N-terminal, internal or C-terminal), chain breaks, and per
residue the secondary structure (helix, strand or coil from C-alpha distances), Q-score, CC, B-factor and problems.
After an edit only the residues near the moved atoms are measured again.

### The exemplar command

```bash
exemplar map.mrc model.cif --resolution 3.2                              # a map without half maps: its resolution
exemplar map.mrc model.cif --half1 h1.mrc --half2 h2.mrc --sequence seq.fasta
exemplar --job /data/my_project 055                                      # a job of an existing project
exemplar export exemplar/model --format pdf                              # the edited model and its validation
```

- The session. The first command makes a folder `./exemplar/<name>/` (the name is the model file's name without its
  extension; `--name` and `--dir` choose others). It is a small Celeris project: the map is imported with its files
  linked rather than copied, and the model is scored in the map as it is (the quick report, without refinement; a
  saved job and the export have the full one). A FASTA file given with `--sequence` becomes the project's sample sequence, so the report compares each
  chain with it. The page opens in the browser at the job of the model being edited (the scored model, or the docked one). Started again with the same files, the command
  opens the same session, with the accepted edits of the earlier sessions; other files or another resolution under the
  same name are refused.
- Placement. When the model does not lie in the map (CC_mask below 0.3), the command first docks it with the global
  search of Fit model into map and edits the docked model. `--place dock` always docks, `--place morph` docks and then
  moves domains into their density, `--place none` never docks.
- Export. `exemplar export SESSION` writes the model as edited (every accepted edit) to `SESSION/export/`: the model as
  .cif and .pdb (named by job number, job type, version and number of edits, such as
  j003_RefineModel_v012_37edits.cif), the validation report scored on the same map, resolution and contour (report.json, residues.csv, and a
  readable report, validation_report.html, or validation_report.pdf with `--format pdf` where a Chromium browser is
  installed), and export.json with the
  key numbers. A second export without new edits reuses the scored report.
- Saving on the page. Save on the page creates a new Refine model in map job in the session's project, as in any
  project.

## Atomic models: fit into a map

- **Fit model into map** (`FitModel`) places a model from the PDB (`model` = an id such as 6CVM, downloaded once into
  the project's models folder; `assembly` for a biological assembly) or a .pdb / .cif file (Browse… / Upload…) into any
  map (`map` input, a class, or `map_path`).
  - The global search tests every orientation (`angular_step_deg`, derived from the model size) and, by FFT (fast
    Fourier transform), every position, scored by local correlation at `search_res_a` (8 Å, or the map's resolution
    when that is coarser).
  - The best peaks are refined at the map's resolution (`resolution_a`).
  - The mirrored map is fitted as well (`check_hand`), and the page states which hand fits.
- **Copies** (`copies`, default auto): one chain of an oligomer is placed as many times as it fits.
  - auto accepts every distinct placement that overlaps none already accepted and scores clearly above the best of the
    remaining ones (in standard deviations of the search's noise). A number places that many copies.
  - Copies missed by the first search are found by searching again with the copies found removed from the map. With
    the map's point group (`sym`), the symmetry mates of the best placement are tested as well.
  - All copies are then refined together with a clash penalty and written as one model, with chains A, B, …
  - The page lists every distinct placement (score, z, classification: copy, symmetry mate, overlapping, below the
    threshold). Placements can be ticked: **Preview ticked** draws them over the map in their colours, and **Fit
    ticked…** creates a new job that places exactly those placements (`from_fit`, `solutions`), refines them together
    and reports on them. The copies table gives each copy's correlation, Q-score and overlap with the others.
- The confidence (unique / probable / ambiguous) is the score difference between the best placement and the best
  placement that is not one of its copies, in units of the search's noise.
- **Leave out chains** (`drop_chains`): chains of the model that the map does not hold, such as a binding partner absent
  from the sample, are left out of the search. Every fit measures each placed chain against the map (its correlation in
  its own region, the share of its atoms inside the contour and the density at its atoms, against the best-supported
  chain; summary `chain_support`) and warns about chains without density; auto docks the whole model, then docks again
  without the chains that have no density in any copy. Docking with such chains costs accuracy: β-galactosidase (PDB
  6CVM in EMD-7770 binned to 1.27 Å) with chains C and D erased from the map was placed 1.31 / 1.17 / 1.03 Å (C-alpha
  rmsd of chains A and B) from its true position at 2.5 / 4 / 6 Å with all four chains and 1.15 / 0.79 / 0.75 Å with A
  and B alone; the measure suggested leaving out C and D at each resolution ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/guide-shared-measurements.md)). When the absent chains are small beside
  the rest, the placement is the same but the search is less certain. The same setting exists on **Refine model in
  map** and **Model along a motion**.
- `region` (a mask) restricts the search to one part of a large map, `chains` fits only selected chains, `per_chain`
  refines each chain as a rigid body afterwards, and `refine_scale` detects an incorrect pixel size. `search` local
  refines a model that is already approximately in place.
- `morph` (off by default) changes the docked model's shape to fit the density, for a model in another conformation
  than the map. refine (morph and refine) runs the morph of **Refine model in map** (rigid bodies: the model's
  domains and chains, then a smooth shift field at `morph_resolution_a`, bodies `morph_domains`) and then its full
  refinement; morph (morph only) stops after the morph. The result is fitted.cif and the docked model
  fitted_rigid.cif; the job's numbers give CC_mask and mean Q before and after, and warn when they fell. Hydrogens
  are dropped.
- *Open in Exemplar* on the page edits and builds the fitted model directly, with the same tools as for a refined
  model ([Exemplar](#exemplar-checking-refining-and-building-models)); **Save…** creates a **Refine model in map** job
  holding the edited model, whose model input is this fit.
- Output: fitted.cif / fitted.pdb; map_fitted_into.mrc (the map in which the model sits, in its box and frame: the
  mirrored map when the model fits the mirrored map, otherwise the input map itself, so that both overlay when opened
  in ChimeraX); transform.json (also as a ChimeraX `view matrix`, with the transform of every copy); solutions.json;
  map_from_model.mrc (the map calculated from the model, for the map-model FSC and correlations, not a map of the
  particles); and the full report described below. Download in the page header provides
  these files. The job's Results, Files, Log and Settings are below the model view (scroll down, or use Files, log,
  settings ↓).
- Timing: the search runs on one GPU, both hands included; the [Fit model into map wiki page](wiki/fitmodel.md) gives
  measured times.
- A model that fits the mirrored map means that the map is the mirror image of the model's hand; the page states
  this. Both hands are scored and the better fit is reported; flip the map (**Map tools**) so that map and model
  have the same hand.
- **Model in the map** (the 3D view of the page): map and model are rendered as one scene with a common depth order. An
  atom behind the contour surface shows through it, and an atom in front of it lies on it.
  - **Model**: Ribbon by chain (helices and strands assigned from the C-alpha geometry, nucleic acids as a tube) with
    sticks around the chosen residue; Sticks for every atom; Trace; Off. Colouring by chain, element, Q-score, CC or
    B-factor applies to the carbons of sticks, with N blue, O red, S yellow and P orange. Ligands and Waters are off by
    default; ligands near the chosen residue are always shown.
  - **Density**: Solid, Transparent (0–90 %) or Mesh (a map opens as the mesh unless another style was chosen in this
    browser; after the graphics card stopped drawing a solid or transparent surface, maps open as the mesh until that
    style is chosen again), and the threshold with its σ value (the standard deviation of
    the map file: the whole box, whatever part of it is displayed), with buttons for 1–8 σ. Show restricts the map to the region near the model, a
    chain or the chosen residue, within a given distance and with a soft edge; the threshold is not changed. Depth fog
    fades distant parts.
  - **Cross view**: Slab keeps a slab across the view, of both map and model. Section shows the map on a plane in grey
    levels (a blue line at the threshold), with the atoms cut flat on it and those within Thickness in front of it.
    Beside shows the view cut open at the plane next to the section. Depth moves the plane.
  - **Go to**: chain and residue number (A 123, A:123, A:123:GLU, or a number in the chosen residue's chain), a residue
    name with its number (HOH 901), an atom of a residue (A123 OE1, in the model editor) or a position in Å (x y z),
    with ◀ ▶ along the chain. A residue clicked in the plots, the tables or the 3D
    view is centred, with its neighbours as sticks and the density around it. A label names the residue under the
    pointer. **To check** lists the report's residues with a filter for each kind of outlier the Numbers card counts
    (Ramachandran outlier and allowed, rotamer, CaBLAM, Cα geometry, Cβ deviation, cis, cis-Pro and twisted peptides,
    bond and angle outliers, RNA sugar pucker, clash, low Q-score, missing atoms), each count equal to the card's, and above them the
    whole-model numbers outside their range (Rama-Z, bond / angle rmsZ, clashscore) with the fix for each. A row's
    tooltip names the fix to try first. Ligands and glycans are not scored residue by residue. After edits in
    Exemplar the list marks the residues the edits have fixed or where they made a new problem. Keys: ← → residue, [ ] through the list, Esc for the whole view.
  - Map file and look contains the viewer's own settings, and *Save image* saves the current view. In a browser
    without GPU acceleration the viewer uses fewer ray steps and indicates this; Solid or a residue zone then rotate
    faster. If the renderer cannot start, a flat drawing over the map is used instead.

## Validation

A model is judged by how well it explains the map and by whether its geometry looks like that of well-determined
structures. The numbers used on these pages:

- Map-model FSC: the Fourier shell correlation between the map and a map computed from the model, inside a mask around
  the model. Its 0.5 crossing is the usual summary. It is measured separately from the half-map FSC and is expected to be
  near or coarser than the map's own resolution; a finer value usually means that the model was fitted into noise,
  or that the mask or the model map's B-factors favour the high-resolution shells.
- CC_mask: the real-space correlation of the map with the model's map inside a mask around the model's atoms.
- Q-score: per atom, the correlation of the map around the atom with a Gaussian profile (Pintilie et al. 2020); about
  0.7 at 2 Å and lower at coarser resolution, so each residue is compared with the value expected at the map's
  resolution. The [Map vs model validation wiki page](wiki/modelvalidate.md) gives the definition.
- FSC_work and FSC_free: for a model refined against one half map, its FSC against that half (work) and against the
  other half, which the refinement did not see (free). A free curve well below the work curve means that the model
  was fitted to noise.
- Clashscore: atom pairs that overlap by 0.4 Å or more, per 1000 atoms with hydrogens (MolProbity's definition).
  Ramachandran and rotamer outliers: backbone and side-chain conformations rarely seen in high-resolution structures.

- **Map vs model validation** (`ModelValidate`) compares an atomic model (`model`: a PDB id or a .pdb / .cif file, or
  the `model_job` input, e.g. a fit) with a map. It reports:
  - the map-model FSC in a model mask;
  - FSC_work / FSC_free against the half maps (`work_half`: the half map the model was refined against alone; 0 takes
    the half of a RefineModel input when the map is the one that refinement used, or a job holding its half maps).
    A model that was not refined against one half map is shown as *not tested*,
    because a model fitted to the full map fits the noise of both halves equally;
  - CC_mask / CC_volume / CC_peaks, computed with Phenix's definitions on Celeris's own model map, with
    the model map at the map's resolution (`resolution_a`). On 19 EMDB entries (rules fixed before the runs) CC_mask
    agreed with phenix.map_model_cc within 0.002 on the 17 entries that phenix.map_model_cc scored;
  - CC and Q-scores (`q_scores`) per chain and per residue, compared with the Q-score expected at that resolution;
  - the fraction of atoms inside the contour (`contour`; by default the EMDB's recommended level for an imported EMDB
    map, otherwise the level that encloses the model's volume);
  - B-factors against the local resolution, when the map job has a local-resolution map;
  - the EMRinger score (Barad et al. 2015): how often the map's density along each side chain's chi1 peaks at a
    rotamer, computed as phenix.emringer computes it; about 1 is a goal for a model in a 3.2-3.5 Å map, above 2 is very good;
  - CaBLAM (Williams et al. 2018; Prisant et al. 2020): each carbonyl's direction judged against the C-alpha trace, by
    reference densities built by Celeris from high-resolution crystal structures; outliers below 1 % of the residues
    are a goal;
  - the model's geometry (`geometry`: Ramachandran regions, backbone bonds and angles against Engh & Huber, clashes,
    cis peptides, missing atoms and residues);
  - the all-atom clashscore as MolProbity defines it (Chen et al. 2010): hydrogens are placed as Reduce places them
    (Word et al. 1999b; a ligand's from its Chemical Component Dictionary entry), and atom pairs overlapping by 0.4 Å or
    more are counted by Probe's rules (Word et al. 1999a; hydrogen bonds excepted), per 1000 atoms with hydrogens. On
    1,050 released cryo-EM models (≤ 6 Å), with the hydrogens placed here the clashscore differs from
    phenix.molprobity 2.1's by +0.004 ± 0.125 (within 0.5 for 99 % of the models; [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/guide-shared-measurements.md)), and from the wwPDB
    validation reports by about as much as Phenix's own does. As in MolProbity, a ligand that Reduce's dictionary lacks gets no hydrogens here.
    Refined models usually score below 10. On 26 deposited entries (0.48 - 4.2 Å, X-ray and cryo-EM, every conformer
    counted as the reports do) it reads the wwPDB validation reports' clashscore with a correlation of 0.992 (rank
    correlation 0.997), a median difference of 0.00 and a median absolute difference of 0.06; 23 of the 26 lie within
    1.0. The three others are a 1984 model whose stretched bonds exceed Probe's bond length limit (4HHB, 174.3 against
    142.3), a model with two residue types at one position (3NIR, 16.6 against 26.4) and a complex whose chlorophyll
    hydrogens Reduce's dictionary lacks (5XNL, 7.5 against 9.9; scripts/clashscore_vs_wwpdb.py,
    [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/guide-shared-measurements.md)). This is the only number
    Celeris calls a clashscore: the report's summary, the residue table's clashes, the problems list and the editor's
    live numbers all hold it. A quick report (a Refine model in map job with `all_atom` off, as the model editor's score-only start makes) has no
    clashscore; it shows heavy-atom contacts under
    that name, which count only a part of the clashes and are never compared with a clashscore.

  `use_sharpened` compares with the sharpened map. The page shows the numbers, per-residue plots (clicking a residue
  centres it in the 3D view), the worst residues, and the model as a C-alpha trace or as sticks over the map, coloured
  by Q-score or CC. For a model refined in another program (Phenix, Coot, ISOLDE), give it as `model` and the earlier
  validation as `compare`; the page then shows both reports side by side with the per-residue changes. Q-scores are
  sampled as in the wwPDB's MapQ (σ 0.4 Å). On the deposited models of 19 EMDB entries the mean Q-score agreed with the
  wwPDB validation reports' MapQ value on every entry (by +0.009 on average, at most 0.012).
- **Map from model** (`ModelMap`) computes a map from a model (PDB id, file, or the `model_job` of a fit) at
  `resolution_a`, `apix` and `box`, or on the grid of another map (`grid` input; the model stays in that map's frame)
  or of particles (`particles` input). It is a map job and can serve as a refinement reference (low-pass filtered to
  20–30 Å), a template for picking or template matching, or the starting point of a mask.
- The **directional FSC** of every refinement measures the resolution along different directions. Its summaries, the
  sphericity (1 for an isotropic map) and the cFAR (conical FSC area ratio; below 0.5 warns), indicate preferred
  orientation; the [FSC wiki page](wiki/fsc.md) defines them.
- **Score particles against a map** (`MapScore`) scores each particle against the map and against phase-randomised
  controls. On its page, set the threshold, remove 2D classes, and create a Select job of the kept or of the removed
  particles.

## Atomic models: from sequence

- **Model from sequence** (`ModelFromSequence`) builds a starting model of a complex from its sequences and a map
  (`map` input, a class, or `map_path`).
  - The sequences are the sample's components (Project → Sample, Composition: **Add FASTA…** reads a FASTA file or
    pasted text, one component per entry; copies and chains come from headers such as `>Fab heavy chain copies=2`, RCSB
    and UniProt headers are understood), or a FASTA text in the form (`fasta`). `components` limits the job to some of
    them.
  - Each component's sequence row has **Find structures**: the AlphaFold DB is asked for a model of the identical
    sequence, the component's UniProt accession and, through the RCSB sequence search, similar sequences; with an
    e-mail address the whole AlphaFold DB is also searched by BLAST at the EMBL-EBI. Each hit shows its identity and
    coverage of the sequence; the chosen one is used. These are network calls, made only on the click (or, with `find`
    on, when the job starts for components without a choice). `structures` overrides the choice per component.
  - A hit that is not identical is renumbered and mutated to the sequence by the alignment (changed residues are
    listed); residues under `plddt_min` (pLDDT 70) are removed, and the rest is cut into rigid domains by the
    predicted aligned error (`pae_cutoff`; domains under `min_residues` are listed as left out).
- Placement (`order`, default joint): every domain is searched like a Fit model into map search; the most significant
  placement of any domain is accepted first (`z_min` standard deviations above the search's noise and `gap_min` above
  its best other placement), its density taken out of the map, and the others scored again, until no placement passes.
  Joint then pairs the placed domains into chains along the sequence, searches small or missing domains next to their
  placed neighbours (`z_link`), and refines all placements together with the links and without clashes. The mirrored
  map is searched as well (`check_hand`).
- `morph` (default on) pulls the assembled model into the density; `refine` (default on) queues a **Refine model in
  map** job on it.
- The page is the model page of a fit with a **Fragments** tab: every fragment placed, partly placed or not placed (with
  the reason), its copies' chains, z and gap, and the structure each component was built from (identity, coverage,
  mutated residues, residues left out). The model's B factors carry each fragment's confidence (from the pLDDT);
  **Colour by confidence** shows them. Unplaced fragments are never forced into the model.
- Output: fitted.cif / fitted.pdb (chains = component copies, residues numbered as the sequence), fitted_rigid.cif
  (before the morph), fragments.json / fragments.csv, fragments.png, map_fitted_into.mrc and the full report. Models
  built from AlphaFold DB predictions carry the database's CC-BY 4.0 licence note in their headers.
- It was measured on six public maps against their deposited models (β-galactosidase, TRPV1, γ-secretase, the Arp2/3
  complex, TFIIH and E. coli RNA polymerase, 3.2-4.4 Å); the [Model from sequence wiki page](wiki/modelfromsequence.md)
  gives the method and the results.

## Atomic models: Structor, build from the map

- **Structor: build model from map** (`Structor`) builds an atomic model from the map alone (`map` input, a class, or
  `map_path`), for maps at about 4 Å or better. It is experimental: a built model must be checked residue by residue.
  - Networks find the C-alpha positions and the chain direction in the map, the C-alphas are linked into chains, and
    with `sequences` sample the sample's protein sequences (Project → Sample; `components` limits them) are threaded
    onto the chains. With `sequences` none nothing is threaded: residue names are the network's guesses
    (`seqfree_types` predicted, marked as guesses) or ALA. `mpnn` (off, not on the form) adds the residue-type
    profile of each traced chain from Celeris' own C-alpha network to the map's evidence in both cases; its weights are
    not part of this version.
  - Threaded chains are grouped into copies of each component. Without a point group, a chain piece joins a copy when
    its ends lie within reach of the copy's neighbouring pieces in the sequence (3.8 Å per missing residue + 3 Å).
    `symmetry` (default sample: the point group stated in Project → Sample, none when it states none) builds each
    copy instead as an operator image of one subunit, in RELION's frames about the box centre (Cn about z, the D
    2-fold about x). Pieces of different copies that cover the same residues at symmetry-related places are put into
    one subunit, so the reach test acts within the subunit, where the gaps between pieces are short. A group chosen in
    the setting takes precedence over the sample's; symmetry is never applied unless the user states it. The group is used for a component
    whose number of copies in the sample is a multiple of the group's order. It is also used only when the traced
    chains hold the group about the box centre (under each operator, at least half of the traced C-alphas lie
    within 2 Å of the symmetry image of another traced C-alpha, after the centre is refined from the trace by at most
    3 Å) and the map holds it too. Otherwise the copies are made as without a point group, and the job says why in its warnings and
    summary. A map built in its mirror image (`hand`) uses the mirrored group. Copies made by the group are kept as
    they are when the finished model's copies are assembled again by continuity.
    On the 8 validation maps (development data) whose deposited models hold a point group about the box centre at
    better than 4 Å (the group stated in the EMDB entry for 4 of them; each group given as the setting), the share of
    the deposited residues placed in the right copy rose from 0.791 to 0.888 over the 8 maps (0.846 to 0.967 below
    3 Å, five maps; 0.704 to 0.778 at 3-3.5 Å, one map; 0.732 to 0.800 at 3.5-4 Å, two maps), it fell on no map, and
    CC_mask and the Q-score fell by at most 0.004 on any map.
  - The backbone is built through the C-alphas, the model refined in the map, side chains built where the half maps
    support them and the model refined again (`refine`, `side_chains`). Short unthreaded pieces are left out and kept
    as the pruned candidates.
  - The map's hand is decided first (`hand` auto): alpha helices of L-amino acids are right-handed, so a map whose traced
    helices are left-handed has the other hand. Such a map is not wrong; the model is then built in its mirror image,
    which is written beside the model as map_fitted_into.mrc, and the job says so in its warnings and on its page.
    With too few helices the mirror image is searched as well, and the hand in which more of the chains link up is
    taken; when neither hand is clearly better the job says the hand was not determined and builds in the map as
    given. On 25 public maps, each as deposited and mirrored, the hand was right in all 50 cases. `hand` given or
    mirrored skips the check.
  - `mask` (optional) limits the build to a region: a Create mask job, a job with a mask or an .mrc file, resampled to
    the map's grid. The network still reads the whole map, normalised as without a mask; C-alpha (and phosphorus)
    positions it finds outside the mask, grown by `mask_margin_a` (3 Å), are dropped before the chains are traced,
    and parts of the map outside the mask are not searched. The refinement and the report use the whole map. A map
    built in its mirror image uses the mirrored mask. The run log and the summary give the number of positions
    removed from the parts of the map searched and the number of map tiles not searched.
  - The `start` input (or `start_file`) completes a model that is already in the map: Model from sequence's docked
    domains, a Fit model into map placement, a model built or extended in Exemplar and saved there, or a model file.
    The map is traced as without it; the start model is kept where the map supports it (`start_trim`), traced residues
    are taken only at sequence positions it lacks and continue its chains, short gaps with unbuilt density between
    their anchors are closed through the density (`start_fill`), and the first refinement holds the start residues to
    their shape (`start_hold`). A start model that reads no density in the map is refused. Without a start model
    Structor builds from the map alone. On ten EMDB entries at 2.58-3.5 Å (development data
    for this mode) with docked AlphaFold DB domains as the start model, the completed model's coverage was at least
    that of the better of the docked and refined start and Structor alone on 6 of the 10 entries (0.1-0.7 percentage
    points lower on the other 4); its CC_mask was close to that of Structor alone on all 10 and lower than that of the
    refined docked start on 9, and it took 0.9-1.4 times as long as the docked and refined start (the
    [Structor wiki page](wiki/structor.md) gives the numbers).
  - `glycans` (auto: on when sequences were threaded) and `waters` (off by default) add N-glycans on N-X-S/T
    asparagines and waters at map peaks next to nitrogen and oxygen atoms after the refinement. With half maps every
    sugar is fitted in one half map and kept only when the other half map supports it; a water needs a peak in both
    half maps that falls off on every side. Each step's sites, densities and reasons are listed in
    structor_extras.csv. The settings' help and the [Structor wiki page](wiki/structor.md) give the measured
    precision and recall against deposited models.
  - `nucleic` (off by default, experimental) also builds RNA and DNA: the same network marks phosphorus atoms, these
    are joined into strands, a nucleotide is fitted between each pair, and protein and nucleic acid are refined
    together. The
    bases are mostly guesses, because C and U have the same atoms and A and G differ by one. A strand is placed on the
    sample's RNA / DNA sequence only when the density decides its place clearly, which is rare; the others are named
    "base fit guess" in structor_residues.csv. A sample holding only DNA (or only RNA) sets every strand's kind. The
    joint refinement can move phosphorus atoms out of their density, so check the phosphate backbone against the map.
- Output: three models, each its own mmCIF: structor_trace.cif (C-alphas only; B = the network's score x 100),
  structor_built.cif (as built, before refinement) and fitted.cif / fitted.pdb (refined); structor_pruned.cif (the
  pruned candidates), structor_residues.csv (per residue: the network's score, the probability of the named type, named
  by the sequence or guessed), map_fitted_into.mrc and the full report. The key numbers are the residues built, chains,
  the share of the sequence placed, CC_mask and Q.
- In Exemplar, **Build model (Structor)…** under Whole model queues the job on the map the model is edited in, shows its
  progress and the trace as it appears, and loads the three models into the model history (Versions): each can be shown
  beside the working model, coloured, and restored as the working model (one undoable edit).
- Model from sequence has the same tracing as a `source`: **Structor (map tracing)** traces the chains instead of
  docking predicted structures, with that job's sequences (the sample's or a FASTA text).
- The networks were trained on public EMDB maps and their PDB models. Their weight file (about 17 MB) is installed with
  Celeris; `weights` names another one. The [Structor wiki page](wiki/structor.md) gives the method and the
  measured numbers.

## Atomic models: interfaces

**Model interfaces** (`Interfaces`) analyses the interfaces of an atomic model without a map: a PDB id or AlphaFold DB
id (`model`, with `assembly` for a biological assembly), a .pdb / .cif file, or the `model_job` input (a Fit model into
map or Refine model in map job; the **Interfaces** button on those pages opens or makes one). The job runs on the CPU.

- Every polymer chain is a molecule, and by default every ligand, ion or sugar residue is a molecule of its own
  (`ligands`: separate, as PISA does; or part of its chain; or left out). Waters and hydrogens are left out.
- For each pair of molecules that buries surface, the job reports the interface area (half the solvent-accessible
  surface the two molecules bury in each other, probe `probe_a` 1.4 Å), the solvation free energy gain ΔG (negative:
  favourable) with its hydrophobic part (carbon and sulfur atoms), the P-value of that ΔG (below 0.5: more
  hydrophobic than a random patch of the same surface), the complexation significance score (CSS, 0-1), the
  stabilisation energy (ΔG plus the bonds), and the numbers of hydrogen bonds, salt bridges and disulfides. The
  definitions and constants are those of fastPISA, which reproduces PISA's numbers (Krissinel & Henrick 2007): on six
  PDB entries and an eight-chain model of 6KFH, Celeris's numbers agreed with those of fastPISA 0.5.0 (the buried
  areas of all 43 interfaces within 0.13 %, ΔG within 0.005 kcal/mol, the same hydrogen bonds and salt bridges).
- Each residue pair in contact (atoms within 5 Å) gets an interaction class: hydrogen bond, salt bridge, disulfide,
  π-π, cation-π, CH-π, halogen bond, metal-mediated, polar or apolar (hydrophobic) van der Waals contact, as COCOMAPS 2.0
  classifies them.
- `min_area_a2` leaves small interfaces out of the tables; `chains` analyses only some chains.

The page shows the model with its molecular surface (a Gaussian surface of the atoms) and the table of interfaces.
Clicking an interface turns the view to it, colours its two sides, draws its residues as sticks and its bonds as
dashed lines (hydrogen bonds blue, salt bridges magenta, disulfides yellow, π contacts orange; the apolar contacts on
request), and lists its residues with the area each buries and its bonds; clicking one of those centres it. Under
**Display**: the model as ribbon, sticks or trace, the colouring (chains, the selected interface, or the buried area
of every residue), and the **Surface** off, transparent or solid, coloured like the model. The tables are written as
interfaces.csv, interface_residues.csv, interface_bonds.csv and contact_map.csv, everything as interfaces.json.

Ligand and ion interfaces are less certain than chain pairs (fastPISA's benchmark: ligand areas 6 % from PISA's at
the median, short-bond metals buried 12-35 % more), and areas of models with many atoms below full occupancy are
unreliable; the job warns about both.

## Studio: figures of models and maps

The Studio is a page for pictures of atomic models and maps (the *Studio* button in the dashboard's header, *Open in
Studio* in the menu of a finished map or model job, or `celeris studio` from the shell). It opens in its own browser tab
and draws with the dashboard's 3D viewer and path tracer.

- Loading: model and map jobs of the project, model files in models/ or uploads/, a project path, or an entry id: a PDB
  id or an AlphaFold DB id (the model, downloaded once into the project's models/ folder, where the jobs that take a PDB
  id also find it), an EMDB id (the map, into studio/fetched/, with the entry's recommended contour level), or a PDB id
  with "with the entry's map" (the EMDB map the entry names as its associated volume, as Import map does). Several
  models and maps can be loaded; each has a visibility switch. A model can be drawn without any map.
- The first visible map is drawn as set, and every other visible map as a mesh over it with its own level and colour
  (sampled in Å on the first map's grid, so maps of different boxes line up); without a visible map, the molecular
  surface of the models drawn in surface style or under a surface layer (a Gaussian surface of their heavy atoms, the
  one the Interfaces job draws, coloured like the model). Hiding a map keeps the camera where it is, so the same view
  can be exported with and without the map.
- Model styles: cartoon, sticks, ball and stick, spheres (van der Waals radii) and molecular surface; colours by chain,
  entity (chains with the same sequence share a colour), secondary structure, element, B-factor, Q-score and CC (the
  per-residue values of a Model validation or Refine model job's report), hydrophobicity (Kyte-Doolittle scale), the
  electrostatic potential on the molecular surface, conservation from a sequence alignment, or one colour. The default
  colours are the dashboard's: ice cyan, amber and the job-kind colours.
- Maps: every setting of the dashboard's map viewer, per map - the threshold as a slider over the map's histogram (the
  recommended level and 1, 3 and 5 σ marked) and in map units or σ, followed live while dragged and recorded once when
  let go; solid, transparent or mesh surface; one colour or colouring by local resolution, by the model (the nearest
  atom's colour) or by another map's values, with its range; a zone about a selection; cut open or a section; hide
  dust, smoothing and the detail of the shown map; the job's solvent mask; the box's outline; and a sharpening B and a
  low-pass filter for display only (the map file is not changed; an exported picture says so in its note and in the
  PNG's Comment).
- Selections (the command line, the Selection tab and every field that takes one) use one language: models (#2),
  chains (/A), residues (:30-40, :ATP), atoms (@CA, as in #1/A:161@NZ), ligands, ions, waters, glycans, glycosylation
  sites (protein residues bonded to a sugar), peptides (chains under 30 residues), protein, nucleic, helix, strand,
  coil, backbone, sidechain, element N, a value compared (b > 60), a saved selection ($site) and all, joined with and,
  or, not and parentheses, with "within 5 of :ATP" for what lies near; a panel field also reads the earlier A:30-40.
  The selection is a set of atoms, kept in the scene and undone like any change. A selection can be drawn in another style (including a surface over it alone and the glycans'
  3D-SNFG symbols) or colour, focused, or used as the map's zone. Each such change is a layer: layers are listed in
  order (a later one wins where they overlap), can be named and reordered, and a surface layer has its own
  transparency. A model's chains are listed in its settings, each with a colour, a visibility switch and a style.
  Colours (chain palette, colour layers, each object's colouring) can be copied from one scene and pasted into another.
- Glycans: each sugar residue can be drawn as its 3D symbol of the Symbol Nomenclature for Glycans at the centre of its
  ring, turned with the ring (a blue cube for GlcNAc, a green sphere for mannose, a red cone for fucose, a purple
  diamond for Neu5Ac, half-white symbols for the amine and uronic acid variants), linked by sticks, inside the sugars'
  sticks or inside a transparent glycan surface; the colour key lists the sugar types present.
- Interfaces (Interfaces tab): the interfaces of a model as the Interfaces job computes them (fastPISA's rules: buried
  surface, solvation energy, hydrogen bonds and salt bridges; computed on the dashboard's CPU). Choosing an interface draws its residues as sticks and its hydrogen bonds (cyan) and salt bridges
  (amber) as dashed lines with their lengths, and lists the bonds and residues with their buried areas; clicking a row
  centres the view on it.
- Labels and distances (Annotate tab): typed as selections and atoms (A:161:NZ), or clicked in the view. Lengths are
  written beside their lines; a length that would cover another is left out and shown when the pointer is on its line,
  and "lengths on distances and bonds" off keeps the dashed lines alone.
- Scenes (Scenes tab): the camera and every style are saved as a view spec in the project's studio/scenes/ folder or
  downloaded as JSON; reopened, a scene shows the same picture. The same file renders from Python or the shell
  (`cel.render(prj, "studio/scenes/NAME.json", width=3000)`, `celeris render PROJECT studio/scenes/NAME.json`; see
  [Rendering figures](python-api.md#rendering-figures)).
- Looks (Graphics panel): a preset is a complete look, and every setting of both renderers can be changed over it, grouped
  as Lighting (the interactive renderer's model, the key light's direction and strength, ambient light, highlights; the
  path tracer's light rig, light size and environment), Material (the model's shading, from flat colour to shiny; the
  path tracer's finish, roughness and reflectivity), Ambient occlusion and shadows, Outlines (width, sensitivity,
  colour), Camera (field of view, orthographic projection, depth of field), Atmosphere (the depth cue of models, fog),
  Colour (background, map colour, the chain colour scheme, exposure, contrast, saturation, tone mapping), Mesh (all
  layers of a map's mesh, front and back, or the front layer only: the lines on the surface seen) and Path tracing
  (quality, samples, denoiser, bounces). Settings of the screen and the lights apply at once; while the path
  tracer refines the view, changes that only its screen pass reads (exposure, contrast, saturation, tone, outlines,
  denoiser, samples) keep the samples already traced. A setting changed by hand is marked and can be given back to the
  preset one at a time or all together (Reset to preset). Lighting presets (Soft key light, Three-point, Top light,
  Dramatic rim, Flat for figures) and the key light's dome set the light in one step. A new scene starts in Crisp:
  pastel chain colours, occlusion of each part by the rest of the molecule from 64 directions, a key light that casts
  light shadows and thin outlines in each surface's own darker colour, drawn by the interactive renderer (path tracing can be turned on).
  The other presets drawn at once are Soft with outlines (occlusion, a soft key light and dark outlines), Flat colours,
  black outlines (no shading) and Illustrative (matte rounded forms with thin outlines in their own tone, pastel chains
  with nucleic acids in rose and lilac and their bases as a ladder, glycans as SNFG symbols, a light depth fog into a
  near-white gradient); the path traced presets are Matte, Publication: even light, thin outlines, Satin on grey, Dark
  background, Glossy, Backlit haze and cloud (decorative), Cellular and Manuscript, path traced. The chain colour
  schemes are the same list in the Graphics panel and the Colours tab: Studio bright (the dashboard's), Okabe-Ito,
  Tol bright, Tol muted, Tol light, Tol vibrant and IBM (all colour-blind safe), Pastel, Goodsell pastel (after D. S.
  Goodsell's molecular illustrations), Illustrative (pastel, nucleic-acid chains in their own rose and lilac),
  Cellular, Named colours, Primary, Vivid, Greys, and Viridis, Cividis, Magma and Plasma (sequential, along the
  chains). An object can have its own finish when path traced (matte, satin, glossy,
  metal or a roughness of its own): a glossy ligand in a matte protein, for example.
- Lights and effects (Graphics panel): besides the key, fill and rim lights of the presets, up to eight lights of the
  scene's own for the path tracer - sun, point, spot and area lights with a colour or colour temperature, an intensity
  (1 = the default key light) and a size that softens their shadows - added in front of the view or by clicking a
  surface (just off it, facing it), and moved by dragging their handles; the environment light's gradient and
  strength; a floor or shadow catcher; the soft-highlight or neutral tone curve; bloom; a background gradient; the lens's
  focus at a click. The interactive renderer shows the lights' handles and keeps its key light. The path tracer can also
  show the map's density as a scattering cloud (about the surface or alone) and a thin haze in which the scene's shadows
  appear as light shafts; both are decorative and off unless chosen.
- Fog: by depth (start, end, density, falloff, colour) and about a focus (a selection or a clicked point kept sharp, its
  surroundings fading to the background, to grey or to transparency), drawn alike by both renderers. "Focus on
  interface" (Interfaces tab) centres the chosen interface, keeps a slab about it and puts focus fog on it.
- Export (Export panel): a PNG at a journal width (single column 89 mm, 1.5 columns 120 mm or double column 183 mm, at
  300 or 600 dpi) or in pixels, in the view's shape or a ratio; the dpi is written into the PNG. The path tracer runs
  the look's samples or the number asked for, on the look's background, white or transparent. After the export the
  page states whether the tracer itself reports that it ran the picture to all its samples ("Path traced, verified"),
  or why the interactive renderer drew it instead. "Fit to visible" (on by default) frames the drawn models for the
  picture's shape with 5 % margins, keeping the view's direction; off, the picture is the view exactly as shown.
  Labels and dashed lines are drawn over the traced picture. The look and the export settings are part of the scene,
  so `celeris render` draws a saved scene at its export size with the same look. Without GPU acceleration in the
  browser, path tracing is slow.

The Graphics panel, the colour schemes with their definitions, the molecular surface options and the command line
are described on the [Studio](studio.md) page.

`celeris studio PROJECT` opens the Studio on a project; `celeris studio FILE` on the project that holds the file, or, for
a file outside any project, on the Studio's own project (studio-project in the user's Celeris folder), into which the
file is copied; `celeris studio 7A4M` (or an EMDB id) downloads the entry into the project of the current folder or the
Studio's own. Limits: one volume is drawn as a surface at a time (other maps as meshes over it); the molecular surface
is computed for whole models, and residues hidden by a selection are cut out of it by a 3 Å zone around the residues
still shown (a hidden chain's surface within 3 Å of them stays; a surface layer is cut the same way); the scene's own
lights are drawn by the path tracer only; per-residue styles cover cartoon, sticks, ball and stick, spheres, surface,
glycan symbols and hidden, while the C-alpha trace style of
the model pages is not offered; labels and dashed lines are a 2D layer over the picture, so they are not hidden by the
atoms in front of them.

### Sharing a view

Exemplar (at the foot of the Rendering menu) and the Studio (Scenes tab) write the view as one line of text that can be
sent to someone who has the same structure open. Copy view puts the line in the box and on the clipboard; Set view
shows the line pasted in the box, and the Enter key in the box does the same. The line holds the camera's orientation
and position, the centre of rotation, the field of view (or the height of the picture in Å for an orthographic view),
the slab or section of the cross view and the near cut of a residue in focus, all in the coordinates of the model file
and the map in Å, so the picture does not depend on the screen or the window:

```
celeris view 1 camera 0.86603,0,0.5,183.2,0,1,0,120,-0.5,0,0.86603,350 fov 30 center 120,120,120 atoms 14828 map 212,1.2
```

The camera is a 3 × 4 matrix written row by row: the three columns of the rotation are the camera's right, up and
backward directions, the fourth column is the eye's position (the convention of ChimeraX's `view matrix camera`). The
field of view is the vertical one: a window of another shape shows the same height of the structure and more or less at
the sides. The line also records the number of atoms and the map's box and pixel size; a view made on a different
structure is applied with a warning. Copy link makes an address that opens the page with the view (`view=` in the
address); in the Studio the address also lists the files of the scene as shown, while styles and hidden objects are kept
only by a saved scene. In the Studio, a view that is set becomes part of the scene (its projection and field of view are
saved with it), and "fit to visible" is turned off, so the export is the view as set, path traced or not.

ChimeraX views are read and written as well. Copy for ChimeraX gives `view matrix camera …; camera mono fieldOfView F`,
with F the horizontal field of view for the window's current shape, so a ChimeraX window of the same shape with the same
PDB entry or map shows the same picture. A pasted ChimeraX `view matrix camera …` line sets the camera's orientation and
position; since it carries no field of view, the page keeps its own (or reads the `camera … fieldOfView` that follows it;
a field of view that would need more than 100° vertically in this window is shown at 100° with a note), and the page's
centre of rotation is kept. The log's separate `view matrix camera` and `view matrix models` lines can be pasted together. Models that ChimeraX moved away from their file positions are reported and
not moved here.

## Atomic models: ligand reports

**Ligand report** (`LigandReport`) states, for each bound ligand of an atomic model, how well the map and its half
maps support it, with every number's definition and source. The model is a PDB id or a .pdb / .cif file (`model`,
with the `map` input: the map job whose map and half maps the model sits in), or one or more model jobs (`models`: Fit
model into map, Refine model in map or Map vs model validation jobs, each with the map it was made in; the
**Ligands** button on those pages opens or makes one). With several model jobs the job makes one table over all of
them, for example a series of complexes of one target. It is a CPU job of seconds per ligand.

- The ligands are the hetero residues that are not water, ions, buffer or cryo additives, lipids, detergents or
  glycans; `include_common` adds additives, lipids, detergents and glycans (residues of fewer than 4 heavy atoms,
  such as single ions, only when named), and `ligands` names residues as chain:name:number (A:LIG:401), a
  name (LIG), chain:name or chain:*:number. The pocket is the set of polymer residues with an atom within `pocket_a`
  (5 Å) of the ligand.
- Measured in a box about the ligand: the local resolution at the ligand and in the pocket (the map job's
  local-resolution map, else computed from the half maps), the half maps' FSC in the pocket mask (corrected for the
  mask), the ligand's Q-score against the Q expected at its local resolution, its CC_mask, B-factor and atom inclusion
  at the contour against its pocket's, the map's density at the ligand relative to the pocket residues, and the omit
  test: the half maps with the model of every other atom subtracted, read at the ligand's atoms in units of the half
  maps' noise (omit z), relative to the protein's own density (omit ratio), and correlated between the two halves
  (half r). The deposited pose is also compared with `pose_rotations` random turns of the ligand about its centre: if
  many of them fit as well, the density does not define the pose.
- Geometry is reported only against a dictionary: Celeris's restraint library for common monomers and cofactors, a
  chem_comp file given in `dictionary`, or the PDB Chemical Component Dictionary's ideal coordinates and chirality,
  downloaded once per ligand when `fetch_ccd` is on. Without any of them the report says "no dictionary". Clashes with
  the rest of the model and covalent links are listed.
- The verdict is *supported*, *ambiguous* or *not supported*, from thresholds stated on the page and in the report;
  every rule that fails is listed, and for a ligand that is not supported these reasons come first. The thresholds
  were calibrated on deposited EMDB entries and on decoys (each ligand moved off its site); the wiki page gives the
  numbers.

The page lists the ligands in a sortable table with their verdicts and pictures. Choosing a ligand shows the evidence
against it first, then its picture (the map within 2.5 Å of its atoms at the contour used for inclusion, and below it
the density no other atom explains, not cut to the ligand, in three views along the ligand's axes), every number with
its definition, its atoms, contacts and geometry, and, on request, its pocket in 3D with the model. **Compare** makes
one table over every finished Ligand report of the project; it and each job's ligands.csv are the batch tables for
spreadsheets. A job report (the job page's menu) adds the ligand table, the thresholds and each ligand's reasons.

Half maps that were masked before deposition (many exact zeros) make the local resolution and the pocket FSC read too
fine near the mask; the job then takes the expected Q at the map's resolution and says so. In a cryo-EM map the half
maps do not depend on the model, so the omit test needs no refinement; it cannot tell a ligand from other density the
model leaves out (an unmodelled neighbour, detergent, a further copy of the protein), which is why the Q-score, the
inclusion and the pose test are read beside it.

## Atomic models: ligand restraints

**Ligand restraints** (`LigandRestraints`) makes restraint dictionaries for compounds the restraint library does not hold, so
that **Refine model in map** and Exemplar restrain a new ligand by its chemistry instead of its own input geometry. The
`compounds` setting has one line per compound: a SMILES alone (the job names it LG1, LG2, ... and says so), or the residue name
used in the model (1-5 letters or digits) then a SMILES, `ccd` (or `ccd:XYZ`) for the PDB Chemical Component Dictionary entry of that code, or a project file (.sdf,
.mol, .mol2, or a chem_comp .cif from AceDRG or Grade, which is read, checked and kept as it is). A SMILES needs
RDKit (installed with Celeris); a CCD entry or a dictionary file does not. It is a CPU job of
seconds per compound.

- The dictionary holds bond lengths and angles from an ETKDG conformer minimised with MMFF94 (UFF where MMFF has no
  parameters, such as a metal), one torsion per rotatable bond (`torsions`; off: none), a plane for every aromatic ring
  and conjugated sp2 group, the cis or trans of each double bond the SMILES states and of each secondary amide
  (`cis_trans`; off: planarity only), and the chirality of each centre. `conformers` embeddings are tried and the lowest-energy one is
  used.
- Nothing about the chemistry is guessed. The charge and the protonation state are those written in the SMILES
  (`charges` states the net charge you expect, and the job refuses a compound with another one); the table lists the
  ionisable groups and the tautomers the structure could have, and chooses none. A chiral centre the
  SMILES leaves open is reported and restrained to either hand (`both`) unless the model supplies it; a double bond whose
  cis or trans it does not state is reported and kept planar, not restrained to either.
- With a model (the `model_job` input, or `model`), a residue named like the compound gives the dictionary the model's atom
  names (matched to the structure by substructure) and the hand of the centres left open, and the job reports how far
  the model's ligand is from the restraints: bond and angle rmsd, the worst terms, the torsions that differ by more than
  60 degrees, centres of the other hand, planes. A centre the SMILES fixes stays as written, and a model of the other
  hand is listed as a warning.
- The table (compounds.csv) lists per compound the formula, the net charge as written, the rotatable bonds, rings, chiral
  centres with and without a hand, double bonds without one, cis amides in the conformer, whether it is a macrocycle or holds
  a metal, and the restraints made; a compound that could not be made is listed with the reason and the others are kept.
- The dictionaries are written to the job's ligand_restraints folder. Give the job to **Refine model in map** as its
  Ligand restraints input (`ligand_job`): the dictionaries restrain every residue of that code in place of the library's
  entry of the same code, and a file named in `ligand_restraints` of that job wins over them. Exemplar offers the
  dictionaries of the project's finished Ligand restraints jobs for a ligand of that code. A ligand bonded to the polymer
  is linked to it by distance, as for a ligand without a dictionary; the type of the bond is not restrained.

Limits: the targets are those of a force-field conformer, not of crystal-structure statistics, and a bound ligand's torsions
can differ from the lowest-energy conformer's; compare them in the table of the check and switch `torsions` off where they
do. A macrocycle's ring torsions are not restrained, and metal coordination is not restrained. The wiki page lists measured
geometry on a panel of deposited ligands.

## Atomic models: unexplained density

**Find unexplained density** (`UnexplainedDensity`) looks for density in a map that an atomic model does not explain:
an unmodelled ligand, glycan or lipid, a missing helix, domain or subunit, nucleic acid, or side chains the model
leaves out. Its input is a model job (`model_job`: Fit model into map, Refine model in map or Map vs model validation,
each with the map it sits in; the **Unexplained** button on those pages opens or makes one) or a PDB id or file
(`model`) with the `map` input. It uses the map job's half maps, mask and local-resolution map when it has them; on a
GPU it takes about a minute for a 360-pixel box.

- The model's map (five-Gaussian electron scattering factors, the atoms' B-factors) is cut into `bands` resolution
  bands and each band scaled so that its power inside the model mask equals the map's, less the noise's (`scale`
  amplitude; `lsq` is least squares, which shrinks the model where it fits imperfectly and leaves a share of all
  explained density behind). The difference, the half maps' mean minus the scaled model map, is low-passed to the
  local resolution (`local_filter`).
- Every model leaves a halo of density around itself: hydrogens the file does not hold, truncated side chains and the
  solvent's contrast. With `halo` on, the difference's median at each distance from the model inside the particle is
  subtracted, so that what remains stands out from that halo.
- The noise is the local standard deviation of the half maps' difference in a window of `noise_window_a`. Blobs are
  connected voxels at least `z_threshold` noise standard deviations and `level` times the reference level (half the
  scaled model map's median density at the model's atoms) above zero, with a voxel reaching `z_peak` and
  `peak_level`, and at least `min_volume_a3` in volume.
- The half-map test: each half map is differenced alone, its own blobs are found, and each of them is tested on the
  other half (the other half's mean over the blob, compared with the same voxel shape placed at random in the halves'
  noise: `cv_z`). A blob is reproducible when both halves find it and each is confirmed by the other. Noise, and
  model bias that only one half carries, do not pass.
- Each blob has a class: *side chain / misfit* (small and touching the model), *ligand* (between `ligand_min_a3` and
  `ligand_max_a3`, buried and away from the atoms), *elongated* (long and as thick as a helix, or of duplex width), *large* (at least
  `large_kda`, its median voxel at least `away_a` from the nearest atom: a missing domain or subunit), *along the
  model* (as large, but on and beside the model: unbuilt loops, termini or side chains, or misfit), *other*; blobs
  mostly outside the mask (*solvent*) or at its edge (*edge*) are listed but flagged and not counted.

The page shows the difference map in noise units with the model, and a sortable table of the blobs with their class,
volume, mass estimate, z, the two halves' confirmation and the nearest residues; choosing a blob centres the view on
it. The files are difference.mrc, difference_z.mrc, blob_labels.mrc (each blob's number), blob_mask.mrc (the
reproducible ones), blobs.csv and unexplained.cxc, a ChimeraX script that opens the map, the model and the blobs
coloured by class. A job report adds the table of reproducible blobs. The mass estimate is the blob's integrated
difference over the model map's density per dalton (pieces deleted from deposited models read 0.9 - 1.8 times their
mass); reproducible means that both half maps hold the density, which is true of misfit too; a class is a description
of size and shape, not an identification.

## Select by values

New job → **Select particles by their values** (2D group). Choose a job with particles (*Particles of*): an
extraction, a Select, a 2D classification, a refinement, a 3D classification, MapScore and others. Each numeric value
is shown as a histogram: pick score, local contrast, defocus, astigmatism, CTF fit resolution, ice thickness and water
ring, drift, class and class probability, pose fit, MapScore's z / P(real), the defocus change of a CTF refinement,
and others. Drag across a histogram (or type a minimum / maximum) to keep a range. The number of kept particles is
updated during the selection. **Save selection** creates a Select job of the particles inside every range; the other
particles are stored as its rejected particles. The particle filter of a Live session uses the same page.

Above the histograms, two linked 2D plots show any two of these values against each other (*X* and *Y*; ⇄ swaps
them), with the histogram of each value on the plot's margin. Up to 50,000 particles are drawn as points; larger sets
are drawn as a density (particles per bin, logarithmic colour scale). *Auto* chooses between the two, *Density* and
*Points* force one (points of a larger set are a random sample of 50,000). Each plot also offers a logarithmic axis
(for values above 0 only), the axis range (0.5-99.5 % of the values, or all values) and a colour from a third value:
its mean per bin, or, for a group value (class, half set, model, optics group, micrograph), one colour per group. With
a selection, the colour describes the selected particles only and the other particles are grey. Besides the values
of the histograms, the plots offer the micrograph number, the number of particles on the micrograph and, for
particles with a defocus of their own (after a CTF refinement, or template-matching picks), the defocus relative to
the micrograph.

- *Box* and *Lasso* draw a region; *Zoom* zooms in, and a double-click shows the whole range again. With *Draw adds*
  a region adds its particles to the selection; with *Draw removes* (or with Alt held) it removes them, so that a
  hole can be cut out of a larger region. *Invert regions* keeps the particles outside the regions instead.
- Each region is listed above the plots; *make −* and *make +* change what it does, and × removes it. Regions and
  ranges apply together: a particle is kept when it lies inside every range and inside the regions.
- The particles selected on one plot are highlighted on the other plot, and each histogram shows the selected share
  of its bins.
- *Show selected particles* shows 24 images of selected particles chosen at random (*Others*: another 24).
- A region is stored in the units of its two axes together with the names of the two values, so the Select job is
  reproducible. The page of such a Select job shows the plot of its first region; *Select by values again…* opens
  this page with the job's ranges and regions, to be changed into a new Select job.
- The particle filter of a Live session accepts regions as well.

## Join, split or filter particles

New job → **Join, split or filter particles** (`ParticleSets`, Particles group) takes one or more particle jobs and
produces one particle job, which every particle input accepts (2D and 3D jobs, Select, CTF refinement, export). The
steps are applied in the following order, and each is optional:

- *Join*: add the jobs to `particles` (extractions, selections, refinements, or one class of a classification as
  job:class). A particle present in several inputs is taken once, from the first, and the page reports the overlap.
  `remove_duplicates` (on by default) keeps, per micrograph, only the best of particles closer than `duplicate_a` (0:
  half the picking diameter), also across the joined inputs; see *Duplicates* below. Joined particles must have the same box and pixel size. Particles from different motion-correction jobs
  must also have the same voltage, Cs, amplitude contrast and CTF mode. Particles whose CTF refinement applies its
  optics on the fly cannot be joined with others; join them before the CTF refinement.
- *Filter*: `rules` keeps the particles inside every range, written as `score >= 0.2`, `defocus 5000..25000` or
  `ctf_fit_res <= 6`. The available values are those of Select particles by their values. *Choose on histograms…*
  under the field opens that page on the particles of the first input and transfers the ranges back to the form. The
  page lists the number of particles removed by each rule.
- *Subset*: `per_optics_group` and `per_micrograph` limit the number of particles per optics group or per micrograph;
  `fraction` then keeps a fraction and `max_particles` a number, all chosen at random. The same `seed` gives the same
  particles, so that a test on 20k particles can be repeated.
- *Split*: `split` into `n_sets` subsets of approximately equal size, or into subsets of `set_size` particles.
  - Random assigns particles at random.
  - By micrograph keeps whole micrographs together.
  - By time takes the movies in the order of import (e.g. the first and second half of a collection).
  - By optics group gives one subset per group.
  - By filament keeps whole filaments together. Filament segments always stay with their filament.

  Each subset is a job of its own and is listed on the page. job:k (for example 42:2) refers to subset 2 of job 42 in
  any form, in the Python API and in MCP.
- *Image files*: `stacks` no copy (default) reads every particle from its current location, so no disk space is used.
  Write new files copies the images into `n_stacks` files, or into files of `per_stack` particles (0: one file per
  micrograph), with white protein, in the project's particle format; MRC files are written in `dtype` float16 or
  float32 (auto, the default: float16 when every image read is float16).

Poses are passed on only when all inputs carry the poses of the same job, e.g. two selections from one refinement, or
a subset of it. Their half-set assignments and the refinement's half-set record are passed on as well. A join of
particles with poses from different jobs keeps the images only. Its Half sets card then reads "unknown", and a
subsequent refinement determines poses and half sets anew. When the inputs come from different extractions, or new
files are written, the job creates an extraction of its own: an Extract job, made by this job, that reads or holds the
images.

Several particle jobs can also be joined in the form of the job that uses them, without making this job first. In a
particles input, and in the 2D classes or particles input of Ab initio 3D, *Change…* opens the job cards: tick *join*
on two or more cards (or Ctrl-click them) and press *Use 2 jobs joined*. The job chosen before is ticked with the
first card. Only finished jobs with the box and pixel size of the first job ticked can be ticked; every other card
states why not (another box or pixel size, not finished, a 2D classification instead of a selection of its classes).
The input then lists the jobs, and the line under it gives the number of particles together (each particle once, with
the overlap), the box, the pixel size and the origin of the poses: the job that all of them take their poses from,
or none ("no common poses: the job starts without poses"). Class settings of a single input (`classes`, `cls`,
`reference_class`) do not apply to a join and are hidden. When the job is made, a Join, split or filter particles job
joins the particles (it runs at once, before the job is queued) and the job is made on it; the same join made again
reuses that job. Jobs with another box or pixel size are refused when the job is made, with the reason. Ab initio 3D
given selections of one 2D classification starts from that classification with the classes of all of them, as it does
with a single selection; with `start` particles it starts from their joined particles.

Python and MCP take a list for such an input:

```python
prj.refine3d(particles=[12, 15], sym="C1")          # two selections of one refinement: their union, its poses
```

`new_job("Refine3D", {"particles": ["12", "15"]})` in MCP does the same.

#### One job per class

When the listed inputs are meant to be processed separately, for example one refinement for each class of a 3D
classification, the switch on the joined input selects **One job per class** (or one job per input for whole jobs)
instead of **Join into one job**. Each entry then becomes a job of its own with the settings of the form, made exactly
as the job made from that entry alone: its class's particles, its poses and, for a class, its class map as the
starting reference. No join is made, so the jobs need not share a box or pixel size, and the line under the input
checks every job separately and names the entries that would be refused. All jobs are checked before any is made, and
if one is refused, none is made. The labels name the source: class 1 of job 033 is labelled c033_k1, after the label
given in the form. At most 32 jobs are made at once.

In the gallery of a 3D classification whose classes Refine3D accepts, **Refine each class…** opens the Refine3D form
with the ticked classes and the switch set to one job per class; the jobs are made when the form is submitted. In
Python, `prj.run_each("Refine3D", particles=["33:1", "33:2"])` makes the same jobs, and MCP `new_job` takes `each=True`.

Python and MCP (`new_job("ParticleSets", ...)`):

```python
prj.particle_sets(particles=["31", "47"], rules=["ctf_fit_res <= 5"], remove_duplicates=True).wait()
halves = prj.particle_sets(particles=["52"], split="time", n_sets=2).wait()
prj.class2d(particles=f"{halves.id}:1", n_classes=100)
```

## Duplicates

A particle picked twice (two pickers joined, picks added by hand, a re-threshold, neighbouring picks that align onto
the same particle) puts the same image noise into both half maps when its two copies land in different half sets,
and the FSC then reads finer than the map is. Every job that classifies, reconstructs or refines particles, or that
makes the gold-standard half sets, therefore works on a set without duplicates, made before any half split:

- *Rule*: on one micrograph, two particles whose picked centres or whose aligned centres (once poses are known) are
  closer than the duplicate distance are one particle; the one with the better fit (pick score without poses) is kept,
  ties by particle uid. The duplicate distance is half the picking diameter (TemplateMatch: half its pick spacing;
  Import particle locations: its `min_distance_a` when given).
- *Where*: Extract (picks of one micrograph; re-centred particles by their picked or aligned centres at the same
  distance unless `dedup_a` is given), Join, split or filter particles (`remove_duplicates`, across the joined
  inputs), 2D classification, ab initio, and every 3D job at poses or from a map (3D refinement, heterogeneous
  refinement, 3D classification, local refinement, reconstruction from poses and the jobs built on them). The count is
  in the run log and among the job's key numbers (duplicates removed, and the distance used).
- *Subtomograms*: within one tilt series, centres closer than 0.15 × the particle diameter in 3D, or closer than half
  the particles' spacing on their object (sphere, surface or filament: the median distance to the nearest particle of
  the same object) when that is less and every particle lies on such an object (or the subtomogram refinement's
  `duplicate_distance_a`). Half the diameter would remove the neighbouring units of a lattice (HIV-1 capsid hexamers
  lie about 95 Å apart in a 230 Å box); RELION's tutorial removes duplicates at 30 Å. With the 500 Å diameter of a
  first map from sphere picks (EMPIAR-10164 tilt series TS_01 and TS_03, picks 60 Å apart), 0.15 × the diameter
  (75 Å) removed 5,704 of 7,981 particles, and the refinement at bin 2 from that map reached 8.04 Å instead of 6.40 Å
  with 30 Å; half the picks' spacing is about 28 Å ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/guide-shared-measurements.md)).
- *Not duplicates*: the symmetry-expanded copies of one particle (they share one half set), and the overlapping
  segments of one filament (one filament stays in one half set). Segments of two filaments closer than half a step
  (a filament traced twice, a crossing) are duplicates.
- *Override*: `keep_duplicates` (an expert setting) keeps them; the job counts them, and the
  half-set record notes the setting and marks the result compromised when more than 2 % of the particles have a
  duplicate in the other half set.

HIV-1 capsid subtomograms (EMPIAR-10164 tutorial, 21,346 particles, reconstructed at the fixed poses of a
subtomogram refinement, C6, box 192 at 1.35 Å): 514 particles (2.4 %) had a duplicate within 34.5 Å, and 560 lay
within that distance of a particle in the other half set. Removing the duplicates did not lower the measured
resolution: corrected masked FSC 0.143 at 4.054 Å without them and 4.060 Å with them (interpolated, in one common
mask), mean FSC between 4.5 and 3.5 Å 0.152 and 0.151. At this share the inflation was below the measurement noise,
and the removal cost no resolution. CB1 (EMPIAR-10288; a 3D refinement of 90,957 particles from one picker) had one
duplicate. When CB1 micrographs picked by a blob picker (80,192 particles) and by the learned picker
(167,370 particles) were joined, 78,693 of the 247,560 particles (32 %) were duplicates at 55 Å; without the removal,
156,982 particles had a particle of the other picker within that distance ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/guide-shared-measurements.md)).

## Compare jobs

Shift-click (or Ctrl / Cmd-click) 2–4 jobs in the job list, then press **Compare**. On a job page, ⋯ → *Compare with
other jobs…* opens the same view. It shows:

- the key numbers side by side (resolution, unmasked, sharpened, B-factor, particles, classes, symmetry, iterations,
  run time);
- the settings that differ;
- the FSC curves, overlaid;
- the resolution per iteration.

## Starred micrographs

A star marks a micrograph for later retrieval (for a figure, for picking by hand, as an example) without recording its
name. Stars belong to the project and the movie, not to a job. A micrograph starred on a Motion correction & CTF page
is shown as starred on the picking pages, in *Review picks*, *Pick by hand*, *Curate micrographs* and on the Live page,
and remains starred when the micrographs are processed again.

- *Star*: the ☆ in the top right corner of the micrograph (on the Motion correction, picking, Extract and Denoise
  pages: in the bar above it), or the key S (or *; on the *Pick by hand* page only *, because S requests suggestions
  there). The same key removes the star. Stars can be set while the job is still running.
- *Tags and a note*: *tags ▾* next to the star (on those pages: Tools, *Star & tags*) offers *publication*, *picking*,
  *example* or a user-defined word, and a one-line note. A tag also stars the micrograph.
- *Finding starred micrographs*: "★ N starred" next to the micrograph counter (Tools, *Star & tags*) steps ‹ › through
  the starred micrographs only. The lists offer a *starred* sort order or filter and mark starred names with ★. A tilt series can be starred in
  the same way on its Tilt series page.

New job → **Starred micrographs** (Movies & micrographs group), or "★ N starred" on the Live page, collects them as a
snapshot of the stars, optionally restricted to some `tags`. Its page is a gallery with a low-pass filter, a contrast
slider, the grey-level choice of the micrograph pages (*Levels*, *Flatten*, *Invert*), a tag filter, a scale bar, the picks of any picking job on these micrographs, *Save image* (one micrograph
rendered from its own full-size file, at full size or at 4096 / 2048 / 1024 px) and *Save all (zip)*. Clicking a
micrograph shows it enlarged and allows its tags to be changed. When further micrographs are starred later, the page
reports how many are new, and *Update* adds them (as a new Starred micrographs job when another job already uses this
one).

The snapshot is also a set of micrographs, like the accepted micrographs of a Curate job. Given as the `micrographs` of
**Pick particles (automatic)**, **Pick by hand, then train**, **Learned picking**, **High-resolution template
matching** or **Learned filament picking**, it restricts picking (and the extraction from those picks) to the starred
micrographs. The set refers to the starred micrographs of one Motion correction & CTF job (the newest one that contains
all of them, or the one given as its input). Export to RELION writes them as a micrographs .star file.

## Finding a setting

A job form with more than a few settings has a search box under its presets; the key / moves the cursor to it
and Esc clears it. The form then shows only the settings whose name, description or section contains every word
typed, each word matched at the start of a word ("mask" finds masked and masks, not unmasked), with the folded
sections that hold them opened and the words marked. A section switched off, such as the helical settings of a 3D
refinement, stays off; the count next to the box says how many of its settings match. Clearing the search shows the
whole form again with its sections folded as before.

## Presets

Every job form shows its presets the same way: a row of cards at the top, **Default** first (the job's defaults), then
the built-in presets of that job type, then the user's presets and the project's, each card with one line on when to
use it. A job type whose defaults need no alternative has no cards, only **Save as preset…**. Choosing a card writes
only the settings that preset names; everything else, including the inputs, stays as it was. Changed settings are
marked *· preset*, and settings that must be filled in by the user are marked *· set this*. The chosen card is
highlighted; it shows *· changed* when one of its settings is changed afterwards, and on a job's edit form (or a form
opened with settings) the card whose settings the job holds shows *· matches*. **Default** or **Undo preset** puts back
what a preset changed. **Save as preset…** stores every setting that differs from its default, either for all of the
user's projects or for this project only; the new preset appears as a card with *Rename* and *Delete*. Inputs and job
numbers are never stored. The last preset used for each job type is remembered.

Built-in presets by pipeline and job type (the measurement behind each value is given on [the presets
page](presets.md)):

| Pipeline | Job type | Built-in presets |
|---|---|---|
| Single particle | Motion correction & CTF | Super-resolution movies (bin 2); Match RELION (TIFF, flip y); No usable gain reference (estimate from the movies) |
|  | Curate micrographs | CTF better than 6 Å; CTF better than 6 Å, review |
|  | Pick particles (automatic) | More picks (closer spacing); Cleaner picks (on denoised micrographs); Crowded micrographs (learned confirmation) |
|  | High-resolution template matching | Fast search; Full search (exhaustive) |
|  | Extract particles | 64 px for 2D cleanup; Nyquist ~4–5 Å; Nyquist ~2 Å (full) |
|  | 2D classification | Clean classes (more classes, 3 repeats); Large dataset (≥1M); Rare view vs look-alikes (wide shifts); More iterations (40); Final 2D for figures |
|  | Ab initio 3D | Several models |
|  | 3D refinement | Fast look; High resolution; Membrane or flexible; Small / low-SNR particle (experimental); Thick particle, Ewald correction (experimental) |
|  | Multi-model refinement | Clean with decoys (junk removal); Clean with decoys, then refine (rigid particle); Clean with decoys, then refine (membrane or flexible) |
|  | 3D classification | See the diversity (K 5, 8 Å); Fine classification (K 3, 6 Å); Focused (with a mask) |
|  | Local refinement | High resolution; Membrane or flexible region (experimental); Keep every particle |
|  | CTF refinement (per-particle defocus) | Defocus only (fast); Report even aberrations; Fit every measured term |
|  | Particle polishing | Wider box; Less memory |
|  | Sharpen and local resolution | With detector MTF |
|  | Create mask | Everything else (for subtraction); Most solid part (local resolution); Most variable part (local resolution); Whole particle for Modes3D (local resolution) |
| Negative stain | Pick particles (automatic) | Negative stain |
|  | Motion correction & CTF | Negative stain (single images or few frames) |
|  | Curate micrographs | Negative stain (no CTF-fit limit) |
|  | Import particles (RELION / cryoSPARC) | Negative-stain stack (no CTF) |
| Helical | Pick particles (automatic) | Filaments (traced) |
|  | Extract particles | Filament segments (Nyquist ~3.7 Å); Amyloid segments in long boxes; Amyloid segments to refine (Nyquist ~3.6 Å) |
|  | 2D classification | Filament segments (turned one way); Amyloid segments (long boxes, tube from the filament width) |
|  | 3D refinement | Helical refinement from C1 poses; Helical refinement from a lattice start; Helical refinement from a cylinder (no reference) |
|  | CTF refinement (per-particle defocus) | Wide defocus search (micrograph CTF far off) |
| Tomography | Extract tilt stacks | Bin 6 for a first map; Bin 2 for refinement; Bin 1 for high resolution |
|  | Subtomogram refinement | De novo from picks (bin 6); Bin 2 from picks; Bin 1 from a bin-2 refinement; Bin 1 with local motion |
|  | Pick in tomograms | Spheres: virus-like particles; Template matching (15°); Membrane surface (60 Å spacing) |
|  | Reconstruct tomograms | For looking and picking (10 Å, deconvolved) |
|  | Segment membranes | Membrane with a protein layer (90 Å) |

Every one of these forms also has **Default** first. A job type not listed has no presets: its defaults are the
measured choice, and its form shows only **Save as preset…**.

Python: `prj.refine3d(..., preset="High resolution")`, `cel.presets("Refine3D")`, `cel.save_preset(...)`. MCP:
`job_presets(job_type)`, `new_job(..., preset=...)`.

*Copy settings* (a job page's ⋯ menu, or right-click a job in the rail) and *Paste settings* (next to **Save as
preset…** in every job form) carry one job's settings to another form: a form of the same type takes all of them but
the inputs, the GPUs and settings naming a job or file; another type takes the settings with the same name whose value
fits there (the symmetry and resolution limits of a Refine3D into a Class3D). The changed rows are marked as a preset's,
and *Undo paste* puts back what the form held.

## Workflows

A workflow is a set of jobs saved under a name (types, the settings each one sets, which job feeds which) and queued
again on other inputs. Save one with *Save as workflow…*: in a job page's ⋯ menu (the job and every job made from
it), right-click a job in the rail, or above the rail's list when it shows one job's flow or shift-selected jobs. Inputs
from outside the set become the workflow's inputs; settings that name jobs or files of the project, the GPUs, and
values the project gave (negative stain, the sample's sizes) are left out, as for presets.

**New job** lists the workflows under *Workflows*. A workflow's page chooses a job of this project for each input,
shows each job's settings and where they come from, asks for the ones to fill in (the symmetry), takes a label prefix,
previews the graph and queues every job on the one before it with *Queue N jobs*; none is queued when one cannot be
made. Each job is made as from its form, so negative-stain and sample defaults of this project still apply. *Edit…*
renames a workflow and changes its values; a built-in one is copied first (*Copy and edit…*). Built in: *Movies to 2D classes*, *2D classes to a sharpened map* (the tutorial's chain after 2D),
*Movies to a sieve, unattended* and *Sieved particles to a sharpened map* (movies to a map with no 2D class choice, in
two steps: the second is the sieve's *Next* step once it has finished; [single particle
guide](guide-spa.md#movies-to-a-map-without-a-class-choice-two-workflows)),
*Small particle: re-centred re-extraction to ab initio*, *Filament segments to helical symmetry*, *Amyloid movies to 2D
classes*, *Amyloid 2D classes to a helical map*, *Symmetry expansion and focused classification*, *Tilt series to a
refined map* and *Picks to a refined map*. Details:
[workflows.md](workflows.md).

Python: `prj.save_workflow(name, job)`, `cel.workflows()`, `prj.apply_workflow(name, class2d=12, settings={"*":
{"sym": "D2"}})`. MCP: `workflows()`, `save_workflow`, `apply_workflow`. Shell: `celeris workflow list`.

## Export to RELION and cryoSPARC

- **Export particles** (`ExportParticles`, on any job with particles; *Next* on its page) writes particles.star and / or
  particles_cryosparc.star + particles.cs + .csg into export/ in its folder, with poses, half sets, classes, CTF and
  optics where they exist. Its page lists the files and the exact import steps for each program.
  - `format` selects the programs. `stacks` is link (absolute paths, no disk space used) or copy (relative paths, so
    that the folder can be moved; with the default output folder the copies are kept in the job's data folder and
    linked, so the export is moved by copying it with links followed, `cp -rL` or `rsync -rL`). `rejected` exports
    a Select's rejected particles, and `classes` selected classes.
    A class of a classification can also be the input.
  - For a CTF refinement that applies its optics on the fly, RELION receives the beam tilt, Zernike terms and
    magnification in the optics table (`relion_optics`; the signs were checked with relion_reconstruct on simulated
    images). cryoSPARC receives corrected stacks; the spherical aberration, 4th-order astigmatism and tetrafoil are
    written in the .cs file (ctf/cs_mm, ctf/tetra_A), and particles_cryosparc.star carries only the spherical
    aberration. A plain .cs export of particles whose images are not corrected writes the beam tilt, trefoil and
    magnification in its optics fields instead (ctf/tilt_A, ctf/trefoil_A, ctf/anisomag).
  - In cryoSPARC, use Import Particle Stack with particles_cryosparc.star. cryoSPARC 5.0 refuses a .cs file there, and
    its Import Result Group requires the .csg inside the cryoSPARC project with image paths relative to it.
  - β-galactosidase (6,148 particles of one D2 refinement, a different selection from the 5,143-particle set used
    elsewhere in these guides) imported in this way and reconstructed at the exported poses gave the same 2.87 Å as
    the Celeris map, for each half map ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/guide-shared-measurements.md)). 2D poses and classes are not preserved by this import; the
    particles have to be classified again.
  - Tomography particles (an extraction of tilt stacks, a subtomogram refinement or a particle reconstruction; *Next*
    after a subtomogram refinement) are exported to RELION 5 only, as the job is: `format` relion, no other poses,
    image-file or particle-choice settings (the form hides them). The job writes the particles' RELION 5 files
    (`relion/particles.star`, `tomograms.star`, `optimisation_set.star` and, where there is any, `motion.star`) into
    the particles job's folder; for an extraction with `layout` series it first writes the per-particle stacks RELION
    reads, after checking that the disk has room for them. Its page gives the RELION 5 commands
    ([the subtomogram guide](guide-sta.md)).
- **Export picks** (`ExportPicks`, on any picking job) exports the kept picks as particle coordinates, for extraction in
  the other program from its own micrographs.
  - RELION: one coordinate .star file per micrograph, autopick.star and micrographs_ctf.star (for an Extract job, or the
    relion_preprocess command shown on the page).
  - cryoSPARC: picks_cryosparc.star for Import Particle Stack (meta path = that file, no data path, the exposures
    connected), followed by Extract From Micrographs. picks.cs contains the same information as a dataset for
    cryosparc-tools.
  - Coordinates are in pixels of the micrograph files and keep their fractional part. relion_preprocess cuts each box
    at floor(x), Celeris's Extract at the fractional position, so a RELION box may be shifted by up to 1 pixel from the
    box Celeris cut for the same pick.
  - `micrograph_names` auto names micrographs that came from
    cryoSPARC / RELION (**Import micrographs** with their CTF) as that program named them, so that it finds its own
    exposures. Other micrographs are named by absolute path.
- **Extract particles** *Also write for* (`export`) writes RELION and / or cryoSPARC files at the end of the job.
- Python: `prj.job(42).export("relion")` or `.export("cryosparc")`, for any job with particles or alignments. Import
  jobs write movies.star, Motion correction writes micrograph .star files, Pick writes coordinates, and particle and
  alignment jobs write particles.star with 3D or 2D poses, half sets, classes and optics groups, or particles.cs. Paths
  are relative to the project.
- MCP: `export_job(job, fmt="relion")`.
- Import in the other direction: **Import particles** (`ImportParticles`) reads a RELION .star file or a cryoSPARC
  .cs / .csg file.
  - Its poses can start a refinement (a reference map must be given).
  - Give the particle's longest dimension as `particle_a` (micelle or nanodisc included): the 2D mask is 1.25 times
    it. A star or .cs file does not hold the particle size. Without it, the particle is taken as 60 % of the box, and
    the import and every 2D classification on its particles warn: a mask much larger than the particle lets
    neighbours and noise into the alignment. A 2D classification can also be given its mask
    directly (`diameter_a`).
  - It reads the images from their current location (25k particles on 7.5k micrographs are imported in seconds), so
    the files must remain there. `copy_images` (or binning, `particle_apix`) writes them into the project instead.
  - It checks every image file first; a missing or truncated file is reported by name before any job is created. If
    the files were moved away from their RELION / cryoSPARC project, set `project_dir` to the folder from which the
    image paths start.
  - Particles with an odd box (for example 33 x 33 pixels) are refused: the particle jobs are built and tested on
    even boxes (Extract always writes even boxes). The refusal comes when the job is created if the box can be read
    from the stack's MRC header or the star file's optics table, otherwise when the job starts. Binning on import
    (`particle_apix`) does not make the box even without moving the particle centre by a fraction of a pixel. Re-extract the particles with an even
    box, or crop or pad the stacks to an even box (for example with `relion_image_handler --new_box`, or with
    cryoSPARC's Downsample Particles at an even box) and import the result. Particles extracted by Celeris always have
    an even box.
  - The positions of a RELION star file are in pixels of its micrographs. A star written by RELION's extraction gives
    only the movies' pixel size (rlnMicrographOriginalPixelSize); the micrographs' pixel size is then read from a
    micrograph's header. When no micrograph can be read, the movies' pixel size is assumed and the job warns: for
    super-resolution movies binned 2 in motion correction every position is then half its size. Set
    `micrograph_apix` to the micrographs' pixel size, or make the micrographs available, and import again.
  - Its page shows each step while it runs, and then the Import / MotionCtf / Extract jobs it created. The Extract job
    is the input for Class2D, Select and the 3D jobs.
  - Its optics groups (or RELION 3.0's beam-tilt classes) are kept as the particles' beam-tilt groups. With a single
    group and EPU micrograph names, `beam_tilt_groups` automatic derives the groups from the names, as the
    EPU_beamtiltclasses script does.
  - The fitted optics in a RELION star file (beam tilt, odd and even Zernike aberrations, magnification matrix, from
    RELION's CtfRefine) are applied by every job in the same way as RELION applies them (`relion_optics` Apply, the
    default; Keep only writes them back on export). The images are corrected as they are read, and
    the CTF includes the even terms. A CTF refinement of such particles starts from these values. On simulated images
    reconstructed with relion_reconstruct and with Celeris, each term (beam tilt, trefoil, spherical aberration,
    4th-order astigmatism, tetrafoil, magnification, and all together) improved the map when applied with the correct
    convention, and every wrong sign or matrix made it worse, in both programs.
  - The fitted optics in a cryoSPARC .cs file (beam tilt, trefoil, tetrafoil, 4th-order astigmatism, spherical
    aberration and anisotropic magnification per exposure group, from its Global CTF Refinement) are applied in the same
    way (`relion_optics` Apply). The field convention was derived from published descriptions and from measurements
    on cryoSPARC's output; it was not checked against a cryoSPARC refinement.
- Tomography jobs write RELION 5 files during processing (`relion/tilt_series.star`, `relion/particles.star`).

## Reports

Mark the jobs that produce the final maps and models: job page ⋯ → **☆ Mark final (for the report)**, with an optional
note (for example "Figure 2"). Top bar **Project → Publication report** then shows the following, assembled from what
the jobs have already written (nothing is computed when the report opens):

- Final results: for each final job its key numbers (resolution, particles, symmetry, B-factor, local resolution; for
  a model the map-model FSC, CC_mask, Q-score, Ramachandran statistics and clashscore), its FSC curve, an image of the
  map, the half-set record and the note, followed by a short summary paragraph.
- Classes (when the route has a 2D classification or a job with 3D classes): the *Classes* switch is Off by default.
  *Preview* shows the class averages of each 2D classification, largest first, with the classes that the selection on
  the route left out faded (or, when it kept fewer than half, the kept classes outlined), and each 3D class as its map
  surface from the front and tilted by 60°, with its particles, share and resolution. *High resolution* draws the 2D
  classes at their own box size and the 3D pictures larger, which takes longer. With Preview or High resolution the
  PDF has a page per job with classes, and the .zip holds the pictures in its classes folder.
- Processing route: every job these results derive from, in the order in which they ran, with the lanes of the graph
  in the colours of the job types, particle counts in → out, run time (the total is in the section's heading; for an
  imported particle stack, the whole import job's time on its first record), the main number and the settings changed
  from their defaults. Hovering over a step highlights its inputs and results, and clicking it opens the job. *Settings*
  shows all of its settings.
- Table 1: data collection, processing and model refinement / validation in the layout requested by journals and the
  EMDB, each value with the job it comes from (clicking the number opens the job). Values the project does not hold
  (the magnification, the MolProbity score) are left empty for the user to fill in. *Copy table* pastes as a table into
  a word processor or spreadsheet.
- Methods: one paragraph per step with numbered references, followed by the reference list (*Copy text*, *Copy
  Markdown*).
- Downloads: *PDF* (report.pdf: the final results, the route, Table 1, the methods and the references on A4 pages, light
  theme), methods.md, table1.csv / table1.md, settings.csv (every setting of every job), references.bib, and the route
  as a figure, flowchart.svg / .png, light or dark (the *Figure* switch). *Download all (.zip)* bundles them, with the
  figure in both themes. Each file is written when it is asked for, and the
  button reads "Preparing…" until it arrives. The files are also written to the project's report folder.
- Deposition (EMDB / EMPIAR): what the project already holds about each final map, written in the formats of the
  archives, and the list of what is left to type (below).

### Deposition files (EMDB / EMPIAR)

The *Deposition* item of the report's Download menu (and *Download all (.zip)*) writes the folder report/deposition
in the project:

- emdb_metadata.cif (emdb_metadata_NNN.cif with several final maps, one per OneDep deposition): the em_* categories
  of the PDBx/mmCIF dictionary (version 5.419), marked as an electron microscopy entry, filled from the jobs: reconstruction method and symmetry (helical rise
  and twist), accelerating voltage, spherical aberration, total exposure, frames, number of movies, the fitted defocus
  range (as the calibrated range, in nm), the motion and CTF correction, particles picked and used, resolution (FSC
  0.143 of the corrected masked FSC), pixel size, the start model, the angle assignment, the software rows of the
  route, and the half-set record (HALF-MAPS REFINED INDEPENDENTLY only when it reads "verified"). The sample record
  adds the sample's name, organism, expression host and mass; its microscope and detector are mapped onto OneDep's
  lists (Titan Krios to TFS KRIOS, Falcon 4i to TFS FALCON 4i (4k x 4k)). A detector found from the frame size alone
  is used for K2, K3 and DE-20; 4096 x 4096 frames (Falcon III / IV / 4i) are left for the user. Values the project
  does not hold are '?' (authors, title, buffer, vitrification, grid, illumination, nominal magnification and defocus,
  the acquisition program). pdb_extract's map-only metadata file is uploaded to OneDep for map-only entries in the
  same way; check in OneDep that every category was read.
- model_NNN_metadata.cif: a final model's mmCIF with the same categories added, for an entry with a model. Celeris's
  model files define the entities, polymer sequences and chemical components their atoms refer to, so the file passes
  the dictionary's checks of the links between categories; the author's chain names and residue numbers are kept.
- fsc_NNN.xml: the corrected masked FSC in EMDB's FSC XML format (x = spatial frequency in 1/Å).
- entry_image_NNN.png: a 500 x 500 px picture of the map from an existing snapshot, when there is one.
- empiar_deposition.json: the EMPIAR deposition file read by EMBL-EBI's empiar-depositor, with one image set each for
  the movies, the motion-corrected micrographs and the particle stacks of the final refinement (count, frames, pixel
  size, image size, file format and voxel type read from the first file). Title, people and citation are placeholders
  "TODO ..."; the file passes the EMPIAR schema once they and the two country codes are filled. A project of imported
  maps has no movies, micrographs or particles, so no EMPIAR file is written for it (the schema needs an image set).
- files.csv: every file with its upload slot (vo-map, half-map, mask-map, add-map, fsc-xml, img-emdb, co-cif, an EMPIAR
  image set), absolute path, size and md5 checksum; README.md: the same as a checklist, each filled value with the job
  it came from and each value left with a hint.

Values typed into emdb_metadata.cif (a '?' replaced in a single-row category) and into empiar_deposition.json (title,
people, citation) are kept when the folder is written again. The page's Deposition section lists, per final map, what
was filled and what is left. Command line: `celeris deposit PROJECT [--jobs 12,15]`; Python: `prj.deposition()`.
The files were checked against the archives' PDBx/mmCIF dictionary and EMPIAR schema and with the wwPDB validation
service; check every category again in OneDep before submitting.

### Starting a OneDep deposition

Celeris can also start the EMDB deposition of one final map through the wwPDB OneDep Deposition API (Young et al.
2017 describe OneDep). Celeris only prepares and starts the deposition; the depositor finishes it on the OneDep website:
the metadata OneDep asks for, the validation report and the submission itself. Nothing in Celeris submits a deposition.

- First the plan, with no network call: `python -m celeris.onedep PROJECT JOB --contour LEVEL --image PNG` (Python:
  `prj.onedep_plan(job, contour=..., image=...)`) writes that map's deposition files into its own folder,
  report/deposition/onedep_NNN (with the metadata values typed into report/deposition kept; nothing else is
  written), and lists the files that would be uploaded with their OneDep types (vo-map, half-map, mask-map, add-map,
  fsc-xml, img-emdb, co-cif with the em_* metadata, or md-cif for a map-only entry), sizes, checksums, voxel sizes
  and contour levels, and what keeps the deposition from starting: no entry image (img-emdb, a 500 × 500 PNG of the
  map), a map without a contour level, or fewer than two half maps for a single-particle, helical or subtomogram
  entry. `contour` is one level for every map, or one per map by file name or OneDep type (`{"vo-map": 0.02,
  "half-map": 0.015}`; a map without its own takes the primary map's).
- Then, with `--start` (Python: `prj.onedep_start(job, email=..., users=[ORCID iDs], country=..., contour=...,
  image=...)`), the deposition is created at OneDep, the files are uploaded in chunks with their checksums, each map's
  voxel size and contour level are set, and OneDep's processing of the files is started. The deposition's number,
  its link and the step reached are written to onedep.json in the map's folder after every step; open the link to
  continue on the OneDep website. If a run stops (a network error, an expired token), running it again carries on
  with the same deposition and uploads only the files not there yet. The start is recorded in the project's audit
  trail (site, deposition number, files sent).
- Credentials are the depositor's own: sign in to the OneDep website with ORCID and make a token pair in its
  *Deposition API* panel. Celeris reads them from the environment (`ONEDEP_REFRESH_TOKEN`, `ONEDEP_ACCESS_TOKEN`) or
  from the user's OneDep configuration file (~/.config/onedep/config.toml, the file of the wwPDB's own client
  library), never from the project. OneDep replaces the refresh token at every use; the new one is written back to
  that user file (readable by its owner only). Tokens are not written to the project, its records or any log.
- The starting site must be a wwPDB site (https, under wwpdb.org). A deposition that OneDep assigns to another wwPDB
  site (PDBe, PDBj) is followed there; any other host, and any HTTP redirect, is refused, so the token is never sent
  elsewhere (`--allow-host` admits a local test server explicitly).

Every job page ends with a **References** card that lists the published methods on which the job type is based, what
Celeris takes from each, and a DOI link. References that depend on settings, such as local regularisation, are
marked as used or not used. MCP: `citations(job_type, job)`. Python: `prj.store.mark_final(42, note="...")`, then
`from celeris.report import project_report; project_report(prj.store)`.

## Job reports

A job report describes one finished job, of any type, for a collaborator, a manager or a laboratory notebook: what
was run, on which inputs, with which settings and what came out, with the job's figures. Open it from the job page's ⋯
menu or a right-click on the job in the list (*Export report…*). To combine several jobs into one report, shift-click
them in the list and press *Report…* in the selection bar; each job then gets its own chapter.

The dialog offers three formats:

- HTML page: one file with the styles and pictures inside it, which any browser opens without a network connection.
  The browser's Print → Save as PDF prints it on A4 pages, with the project and job in the running header and page
  numbers in the footer.
- PDF: the same pages, printed by a headless Chromium on the machine that runs the dashboard (the Python package
  playwright with its Chromium, or a Chrome or Chromium installation). Without one, this choice is unavailable and the
  dialog says so.
- Share bundle (.zip): the HTML report, settings.json (every setting with its value and help text, the changed ones
  listed separately), preset.json (the changed settings as a preset that the recipient can add to their presets),
  summary.json and job.json, the figures as PNG files in the light theme, the job's small result files (FSC curves,
  tables, model reports) and an excerpt of the run log. Maps, half maps, image stacks and particle tables are listed
  with their sizes and added only when they are ticked.

Further options choose whether the job's figures, the map views and class pictures, the appendix with every setting
and a run-log excerpt are included. Author, organisation and footer note (for example "Confidential") are remembered by
the browser. A project can set defaults for them, and a logo, in project.json:

```json
"report": {"org": "Structural Biology Unit", "logo": "logo.png", "author": "A. Author", "footer": "Internal"}
```

The report contains, in this order:

1. A cover with the project, job number, plain type name and label, status, the times it was made, started and
   finished, the run time, the machine and GPUs (or the cluster lane), the Celeris version that ran it and the one that
   wrote the report, the author and the organisation, with the key result and, for a map, a picture of its surface.
2. Summary: the job's key result, its numbers in plain words, its warnings and its half-set record.
3. Inputs and lineage: every job the result was made from, with what each received and produced, its key result and
   run time.
4. Settings: those that differ from the defaults, each with the form's name and help text.
5. Results, by what the job holds: micrograph statistics with histograms (defocus, astigmatism, CTF fit resolution,
   drift, local motion), picks per micrograph, particle counts and optics groups, 2D class averages with populations
   and resolutions, 3D classes with their projections and class table, map projections and central sections, masks,
   the FSC set (corrected, tight, loose, spherical, unmasked, and the secondary regularised-halves FSC), directional FSC and cFAR, angular distribution, local
   resolution, sharpening, model validation against the map and the geometry before and after refinement, tilt series.
6. Figures: every figure the job wrote, its main ones first, in the light theme. A figure is shown as the light version
   the job wrote, or else drawn again from the plot data saved next to it (x.plot.json) with the light palette; a
   figure with neither is shown as written, and its caption says so.
7. Methods and references: the job's methods paragraph and the publications it is based on.
8. Appendix: every setting, every recorded number when the summary holds more than the main ones, the job's files with
   their sizes, the run-log excerpt and the sources.

The report reads only what the job has already written (its catalog row, summary.json, job.json, small result files);
nothing is computed again apart from the pictures. Every table names the file it came from, and a value the job did
not record is shown as "not available". Reports are written to the project's report/jobs folder.

From Python, the command line and MCP:

```
cel.open("project").job(25).report(format="pdf")           # JobResult.report(path, format, figures=, log=, large=, ...)
celeris report 25 --project /data/prj --format zip --large all
celeris report 25 27 -f html -o both.html                  # one report of two jobs
job_share_report(job="25", format="html")                  # MCP tool
```

## Audit trail and signed records

Every project keeps an audit trail: an append-only list of the changes of record, kept in the project's catalog
(project.db). It records the creation of the project; every job made (its type, settings, inputs and the preset or
workflow it came from), queued, started (the machine, the GPUs, the Celeris version and commit, whether the code had
local changes, the Python and PyTorch versions), finished, failed, stopped or cancelled; changed settings and inputs;
a stopped job run again in place (and where its earlier files went in Trash/); deletions, purges, quarantines and
cleared caches; picking thresholds; selections, curation and pick reviews confirmed; masks saved from the mask editor
and model edits saved; imported movies and the files a job reads from outside the project; uploads; exports and job
reports; updates of the dashboard; and the records and signatures described below. Each entry holds the time (UTC),
the operating-system account, the front end (dashboard, Python API, MCP server, command line, the queue's job process
or a cluster node), the dashboard login name when the dashboard has a password and the user gave a name at the login,
the job concerned and the details of the change.

Each entry carries the SHA-256 hash of the entry before it and of its own content, so that an edited, deleted or
reordered entry breaks the chain. Project → **Audit trail…** shows the trail with filters (job, action, person, front
end, dates, text), the result of a check of the chain, and exports it as CSV or JSON. Each job page has an **Audit
trail** card at its end with the job's own entries, the state of its checksums and its records. When a project holds
jobs from before its trail began, the trail starts with an entry that says so.

Checksums. The sizes and modification times of imported movies and of the files a job reads from outside the
project (gain references, maps, models, particle stacks read in place) are recorded at once, and those of a finished
job's results (maps, half maps, masks, models, particle tables, figures, summary) when it finishes. Their SHA-256
checksums are computed afterwards by a background process of the dashboard at the lowest priority, file by file, so
that a stopped computation continues where it was. "Check the files again" on the Audit page reads every file once
more and compares; a changed or missing file is reported and entered in the trail. For large projects the movies take
hours to read; the environment variable CELERIS_AUDIT_HASH=off stops the background computation.

Finalised records. *Finalise report…* on a finished job's page writes the job report together with a manifest
(the job's settings and summary, every result file with its SHA-256, the checksums of its inputs, and the head of the
audit trail at that moment) into the project's records folder, makes these files read-only and enters the record in
the trail. A record is never changed afterwards: when its job changes later (new settings, a new run, a new threshold,
a deletion, a changed result file), the record is marked superseded and a new record has to be made.

Signatures. *Sign…* adds an electronic signature to a record: the signer's name, its meaning (authored, reviewed,
approved or rejected) and the time, bound to the record's manifest by its SHA-256 and entered in the trail. When the
dashboard has a password, it has to be typed again for each signature. Without one, every signature is marked
unauthenticated (from the Python API, the command line or the MCP server a signer named as the operating-system account
is recorded as such, still unauthenticated: no credential is checked). A second person
reviews: *Ask for review…* names the reviewer, a reviewer or approver must be another person than the author, and an
approval needs a review first. The sign-off sheet (signoff.html in the record) lists every signature.

These functions support the data-integrity practice of regulated laboratories (attributable, time-stamped,
unalterable records with checksums and signatures), but they do not by themselves make a laboratory compliant with any
regulation: that also needs the organisation's own validation, procedures and access control. A user who can write
to the project's files can still rewrite the catalog; the hash chain makes such a change detectable, not impossible.
The design note [audit-trail](audit-trail.md) lists what is recorded, what is not, and these limits, and recommends
copying the chain heads and records to write-once or backed-up storage.

From Python, the command line and MCP:

```
prj = cel.open("project"); prj.audit(job=25); prj.verify_audit()
rec = prj.job(25).finalise(signer="A. Author"); prj.sign(rec["id"], "reviewed", signer="B. Reviewer")
celeris audit /data/prj --verify                           # walk the chain; --export trail.csv --format csv
celeris audit /data/prj --check                            # read the files of record again
celeris finalise /data/prj 25 --sign "A. Author"; celeris sign /data/prj 1 --meaning reviewed --signer "B. Reviewer"
audit_log(job="25", verify=True)                           # MCP tools: audit_log, file_integrity, finalise_report, sign_record
```

## The dashboard password and the network

Every dashboard asks for a login. A dashboard started without a password of its own (`--password-file FILE`, or the
environment variable CELERIS_WEB_PASSWORD) uses the account's generated password: 20 letters and digits in four
groups, made at the first start and kept in `~/.config/celeris/dashboard/password` (in the folder that
CELERIS_CONFIG_DIR names, if set), readable by the account alone. All dashboards of the account use it, and it stays the
same across restarts and updates.

- At its start the dashboard prints the password and a login link (`http://127.0.0.1:8765/login?token=...`). The link
  works once, for 24 hours; opening it logs the browser in and removes the token from the address bar. `--open` logs
  the browser in the same way. Both are printed only to a terminal: when the dashboard's output goes to a file, a pipe
  or a service manager's journal, the output names the file that holds the password and the command that prints it
  with a link, so no log keeps a working login.
- `celeris web --show-password` prints the password and a new login link (for 10 minutes; `--port N` for a dashboard
  on another port). A forgotten password is therefore never lost: removing the file makes a new one at the next
  start, which ends every login.
- A login lasts until *Project → Log out*, until it has not been used for two weeks, or for at most 90 days. Log out
  ends the login on the dashboard itself, so a copied cookie no longer opens it. A different password ends every
  login. Logins survive a restart of the dashboard.
- Scripts that call the dashboard's API send the password in the X-Celeris-Password header
  (`celeris.webauth.client_headers()` gives it, with X-Celeris-Client). A change (POST) is taken only from a page of
  the dashboard itself (the browser's Origin, else its Referer) or with such an X-Celeris-* header, so a script that
  posts without the password (a dashboard without one) sends X-Celeris-Client.
- Signing a record asks for the dashboard's password, the generated one
  included.
- The environment variable CELERIS_WEB_NO_PASSWORD=1 starts a dashboard without a password for tests or embedded use.
  On macOS and Windows the dashboard cannot verify which local account a request comes from, so this setting lets
  other accounts on the same machine access the dashboard. Use a password on shared machines.

On the network. Over plain http the password and the login cookie cross the network unencrypted. The dashboard warns
when it listens on another address than localhost without https. Two ways to reach it safely from another computer:

- An ssh tunnel: `ssh -L 8765:localhost:8765 gpu-machine`, then `http://localhost:8765` on the computer in front of
  you. The dashboard keeps listening on localhost only.
- https: `--ssl-certfile cert.pem --ssl-keyfile key.pem` serves https directly, or a reverse proxy with TLS (nginx,
  Caddy) forwards to a dashboard on localhost and sets the header X-Forwarded-Proto: https. Over https the login
  cookie is marked Secure, so the browser never sends it over plain http. A proxy that does not pass the browser's
  Host header on (it sets X-Forwarded-Host instead) needs CELERIS_TRUSTED_PROXY=1 in the dashboard's environment, so
  that the dashboard compares a page's Origin with X-Forwarded-Host; `--base-url` (Open OnDemand) implies it.

## People: several users in one project

A project may have its own users, each with a name, a password and a role, so that several people work in it at the
same time through its one dashboard and the audit trail names each of them. A project without users is unchanged: no
login of its own, nothing to set up. The design note [multi-user](multi-user.md) describes the model and its limits
in full.

Switching logins on. **Project → People** on the machine that runs the dashboard (or through its ssh tunnel, or with
the dashboard's password) asks for your own name and password: you become the project's owner, and from then on every
page asks for a login. Then **Add user** adds the others: a name, a password typed twice (8 characters or more), a role.
The roles are owner and co-owner (everything, including the people), editor (the default: make, run, stop and change
jobs, and edit masks, models, picks, curations and thresholds) and viewer (reads everything, changes nothing). An editor
removes nothing (deleting jobs, the Trash, clearing files, running a stopped job again in place) unless an owner ticks
"can remove" for them; signing records needs "can sign". Each person's own menu at the top of the page has *Change my
password…* and *Log out*. An owner resets a forgotten password on the People page; a person who leaves is disabled, not
deleted, so the trail still names them. An optional session timeout ends sessions not used for a given time.

Who did what. Jobs run as the operating-system account that runs the dashboard; each job shows who asked for it
("requested by" on the job page and in the job list), and each audit entry names the logged-in person. A signature on a
record asks for the signer's own password again.

Working at the same time. While one person edits a job in an editor (the mask editor, the model editor, a pick review,
a curation review, filaments or particles picked by hand, micrograph limits, a picking threshold), the others see
"Being edited by … since …" and their changes are refused until that person closes the page (or two minutes after it
stops answering); an owner may take the editing over. A change to a queued job that another person changed after your
page showed it is refused with who changed it and when: reload the page and try again.

The model editor also claims the job on disk. On POSIX it checks that a second open handle cannot take the same
lock, and refuses to open for writing when the file system ignores the lock (move the project to a local disk then).
On NFS and BeeGFS such a lock may exclude editors on one machine only; editing from two machines at once is prevented
by the project's single dashboard, which serves each project to every user.

What it protects. The passwords guard the dashboard, not the files: whoever controls the account that owns the project
folder can change anything on disk. Celeris records every change of the user list with its checksum in the audit trail
and warns when the list was changed outside Celeris (then only owners log in until one confirms it).

Handing a project over. When the person whose account runs the project leaves, another account with group write access
to the project folder takes it over with `celeris handover /data/prj` (it asks which Celeris user becomes the owner);
the handover is recorded in the audit trail. For that, and so that the laboratory can always read and copy the results,
make the project folder belong to the laboratory's group: the group field of the New project dialog, or
`celeris group /data/prj lab` on an existing project.

```
celeris users /data/prj add "A. Author" --role editor   # --role owner, co_owner, editor or viewer; the password is asked; --can-sign, --can-remove
celeris users /data/prj list                             # roles, last logins, the account that runs it
celeris users /data/prj confirm                          # accept a list changed outside Celeris
celeris handover /data/prj --user "B. Owner"             # run by the account taking the project over
cel.open("/data/new", create=True, group="lab")          # a new project for the lab group
```

## The queue

- A job runs when its inputs have finished, in a process of its own, so it continues through a dashboard restart. The
  Queue in the rail lists running and queued jobs, with Stop / Cancel.
- Starting beside a running input: a picking job (Pick, Template matching, Learned picking, Learned filament picking),
  a Curate job or a Denoise job on a Motion correction job that is still running, an Extract job on a running picking
  or Merge picks job, a Merge picks job on a running Pick or Learned picking job, or a 2D classification on a running
  Extract job (its `stream` setting) can start immediately instead of waiting. The form asks when to start (*now
  beside it* or *when it has finished*), and a queued job's page has *Start beside NNN now* / *Wait for NNN to finish*.
  A job running beside its input processes the micrographs available so far, then new ones as they arrive, and ends
  after its input. If the input is stopped or fails, the job stops as well and keeps its results. It uses a GPU of its
  own (or shares one when jobs per GPU allows it; a Curate or Merge picks job runs on the CPU). A Curate job starts once 20 micrographs are available; later
  micrographs are judged by the limits it set.
- *Resume*, on a failed or stopped Motion correction, picking (Pick, Template matching, Learned picking, Learned
  filament picking), Merge picks, Extract or Denoise job (on its page, and in the
  Queue for a few hours after it ended), runs the same job again and keeps every micrograph and particle stack it
  produced. The last files written are checked first. Any that are incomplete (after a crash or a full disk) are
  produced again, and leftover temporary files are removed. Jobs that ended with it are queued again with it: the rest
  of its movie chain, a job running beside it, and jobs queued on it. Resume waits until the process of the stopped job
  has ended.
- *Finalize with what is done…* (job page ⋯ menu), on a stopped or failed Motion correction, Pick, Learned picking,
  Learned filament picking, Template matching or Extract job that has produced at least one micrograph, pick set or
  particle stack: the job is marked finished with what it has done instead of being run on the rest. The menu item
  gives the count (for example "37 of 60 movies"); the dialog lists the last outputs that will be dropped because they
  are incomplete (the same check Resume makes, but nothing is produced again) and the stopped inputs that are
  finalized first, since a finished job must stand on finished inputs (finalizing an Extract also finalizes its
  stopped Pick and Motion correction jobs). The job then ends as a complete run does: tables, summary, figures and the
  export files it asked for. Its page and the job list say "finalized partial: 37 of 60 movies" (a *partial* tag in
  the list), and the jobs after it take only what it kept. It is refused while the job's process is still ending,
  while an input is running or queued, and for the job of a Live stage while the session runs (stop the session
  first; afterwards the job is no longer the stage's job). *Resume* on a finalized job runs it on the rest of its
  input only while no job has used it; once another job has, it is final and a new job does the rest.
- Queueing ahead: *Then: X* on a running or queued job, or ⋯ → *Schedule a job after this…* (the picker then lists only
  the job types that accept it as input).
- *Edit settings…* on a queued or waiting job edits it in place. New inputs recreate it under a new number.
  *Duplicate with changes…* on a finished job opens a new form with its settings; *Duplicate and run* queues a new job
  with the same inputs and settings. *Scan for new movies* on an Import scans its folder in place.
- *Restart this job* or *Edit and restart…* on a stopped or failed job (other than a movie job, which resumes) runs the same job
  again from the start, with the same number, inputs and place in the flow; jobs queued on it stay queued on it. What
  its last run wrote is moved to the project's Trash folder (`<job>_run1`, `_run2`, ...). *Edit and restart…* also
  changes its inputs: the job then runs with the inputs chosen in the form, still under its number (a default label
  names the new input). When another job has already used its results, or a job queued after it took values from its
  inputs when it was made (a CtfRefine names the refinement's particles), a new job is made instead and the other
  jobs keep the old one; Pick, Extract, MotionCtf and other jobs that resume also get a new job for new inputs.
- *Delete…* on a job other jobs were made from lists it and every job made from it first: *Delete all N* moves them
  all to the Trash (queued ones are cancelled; a running one must be stopped first), *Only NNN* only that job. Also
  ⋯ → *Delete with the N jobs after it…*, or right-click the job in the rail.
- A job's flow: ⌖ on a job in the rail (or *its flow* in a job page's header) shows only the jobs it was made from and
  every job made from it; *After it* keeps only the jobs made from it, and ✕ shows every job again. A job page's
  header names the jobs made directly from it (*next*).
- A finished refinement, initial model or class job that a result check flags (for example a narrow range of views,
  a tight-mask FSC much finer than the corrected one, projections that do not match the 2D classes, references
  computed without padding because the box did not fit in GPU memory, or an automatic selection that keeps few
  particles) shows *May be wrong* on its page with one sentence per reason, and a *may be
  wrong* tag in the job list. This is a warning: jobs queued on it run as usual, because no check separates a wrong
  map from a right one reliably. *Mark as checked* removes the tag and is recorded in the audit trail. The box's
  *Hold jobs made from flagged results* switch (off by default) makes the project hold instead: a job queued on a
  flagged result then waits until that result is marked as checked, and *Run anyway* on the waiting job runs it alone.
- Jobs waiting for user action (a Select in mode *Wait for me*, a Curate in review, a Pick without a particle size,
  Pick filaments by hand and Review picks) are listed under *Waiting for you* at the top of the rail.
- Light jobs (Sharpen, Create mask, Select, Curate, Review picks, Pick filaments by hand, Import a map) run on the CPU
  beside a running GPU job.
- Each job has *Run on* and GPU settings. *auto* takes a free GPU. On a shared machine, `CELERIS_QUEUE_GPUS="2,3"`
  restricts the dashboard's queue to those GPUs.
- Several GPUs for one job (`gpus`: *Two free GPUs*, *All free GPUs* or device numbers such as 0,2) divide the work of
  particle jobs (2D and 3D classification, refinements, Reconstruct, Template matching) and of Motion correction & CTF,
  Pick particles, Extract particles, Deep picking and Particle polishing. The latter give each GPU its own movies or
  micrographs, and the results are identical to those on one GPU. A movie chain queued together runs on the GPUs of its
  first job.
  - Picking and extraction are short, so most of the gain from several GPUs is in motion correction.
  - The default remains one free GPU. Several jobs can instead run side by side, one per GPU, and a job that
    requests more GPUs waits until that many are free.

## Compute: clusters and scratch disk

All jobs of all projects and users on a workstation share its GPUs through one machine-wide ledger of locks. A job holds
a slot of its GPU while it runs. A job without a slot waits, and its card states what it is waiting for. *Jobs per GPU*
(`jobs_per_gpu`) allows a GPU to be shared, with a fair share of the memory for each job. See the guide
[GPU locks](gpu-locks.md).

- **Project → Compute & storage**: *This machine* (GPUs, the scratch disk) and *Clusters* (Slurm, LSF, PBS, SGE or
  custom commands, configured in six steps with a test). A job's *Run on* selects a cluster lane, with the job's own
  resources there. Its *Nodes* keeps the job to chosen nodes of the cluster, listed with their GPUs, for example the
  nodes whose cards have the most memory. See [the cluster guide](clusters.md).
- Scratch disk: particle stacks that reside on another filesystem are copied to a local disk as they are read. The
  per-job setting is `scratch` auto / on / off. See [the scratch guide](scratch.md).

### Particle image format

Particle stacks are written in one of three formats, chosen per project on the *Particle images* card of
**Project → Compute & storage** (in Python `prj.particle_format = "int8-zstd"`, in the MCP server the tool
`particle_format`). Extract, Polish, Subtract, Sub-particles, Refinement rounds and an import that copies its images can
also choose their own with *Particle stacks on disk* in their Output settings (CTF refinement and **Join, split or
filter particles** write in the project's format). This one choice sets two stored settings: `particle_format` (`project`, the default, takes the project's
format; `int8-zstd`, `int8` or `mrcs`) and, for MRC, `dtype` (*MRC precision*: `float16`, the default, or `float32`).
Its options are:

| option | `particle_format` | `dtype` |
|---|---|---|
| As the project (the form names the project's current format) | `project` | not used unless the project's format is MRC |
| Compact, int8 + zstd | `int8-zstd` | not used |
| Compact, int8 | `int8` | not used |
| MRC, 16-bit (float16) | `mrcs` | `float16` |
| MRC, 32-bit (float32), twice the size of 16-bit | `mrcs` | `float32` |

The Python API and the MCP server take the two settings separately. A job given a `dtype` together with a compact
format shows the compact option and ignores the `dtype`. The 16-bit option is IEEE half precision (float16, MRC
mode 12), not bfloat16.

| format | file | size vs float16 MRC | read directly by |
|---|---|--:|---|
| MRC (`mrcs`) | .mrcs, float16 or float32 | 1x | RELION, cryoSPARC and any other program |
| Compact int8 (`int8`) | .npy | 2x smaller | Celeris and numpy |
| Compact int8 + zstd (`int8-zstd`) | .i8z | about 2.6x smaller (2.25x on negative stain) | Celeris, and numpy with a zstd library |

- *Compact int8 + zstd* is the default for new projects (a new project uses *Compact int8* when no zstd library can
  be imported, and says so in the log). A project whose `project.json` has no `particle_format` uses *MRC*;
  nothing changes the format of an existing project by itself.
- *Compact int8 + zstd* is the smallest format, and loading it takes about as long as from float16 MRC on a local SSD
  and less time from a network or hard-disk file system (below).
- *Compact int8*: each image is stored as 8-bit integer codes with one scale and one offset per image. The step
  between codes is 1/16 of the image's noise level, measured as the square root of its weakest Fourier shell's power;
  it is widened, never clipped, for an image whose range would not fit in ±127 codes (a gold bead, for example). The
  rounding adds noise with a variance of 1/(12 × 256) ≈ 0.03 % of the image's noise variance.
- *Compact int8 + zstd*: the same codes, each image compressed losslessly with zstd (level 3) and indexed, so any image
  is read without the others. The images, and therefore the maps, are identical to those of the int8 format.

Measured sizes against float16 MRC: CB1 (EMPIAR-10288, 90,992 particles, 240 px) 10.48 GB, 5.24 GB as int8 and
4.03 GB as int8 + zstd (2.60x); beta-galactosidase (EMPIAR-10204, 153,345 particles, 320 px) 2.59x; HCN1
(EMPIAR-10081, 39,352 particles, 256 px) 2.60x; NF155 negative stain (EMPIAR-11400, 107,634 particles, 64 px) 2.25x
([data](https://github.com/dzyla/celeris/blob/main/records/data/particle-format.json)).

The compact formats do not change the maps. On these four sets, reconstructions at fixed poses agreed with those
from float16 MRC stacks to the fourth decimal of the mean half-map and map-model FSC in the high-resolution band (map
correlation 0.99993-0.999999). Repeated 3D refinements differed from float16 runs by at most 0.0006 in the mean
map-model FSC, less than repeated float16 runs differ from each other (0.0005-0.0012). On the negative-stain set, where
98.7 % of the images have a widened step, the half-map FSC was the same ([data](https://github.com/dzyla/celeris/blob/main/records/data/particle-format.json)).

Loading takes the same time from a local SSD and less time from a network or hard-disk file system, where the reading
of the files is the limit. The engine sends the 8-bit codes to the GPU and decodes them there, with the same values as
a decode on the CPU. The engine's load stage for CB1 (90,992 particles, NVMe SSD, RTX 5090, three runs each) took
1.7-3.0 s from float16 MRC, 1.1-1.3 s from int8 and 1.8-2.0 s from int8 + zstd (3.4-3.7 s when int8 was decoded on the
CPU). Without a page cache, loading 18,350 CB1 particles over NFS on 1 Gb Ethernet took 18 s (float16), 10 s (int8)
and 7 s (int8 + zstd), and loading the 39,352 HCN1 particles from a local hard-disk array 23, 14-15 and 11-12 s
([data](https://github.com/dzyla/celeris/blob/main/records/data/particle-format.json); load stage: [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/guide-shared-measurements.md)).

The format applies to jobs made after it is chosen; existing stacks are not converted. The jobs that write stacks are Extract, Polish, CTF refinement with corrected stacks, Subtract,
sub-particles, an import that copies or bins its images, and a **Join, split or filter particles** job that writes
new stacks. Each such job records the format it uses in its settings, and earlier jobs keep their MRC stacks, so one
project can hold several formats; every job reads all of them. Maps, masks and micrographs remain MRC files.

Other programs read MRC stacks only. Every route out of the project writes MRC stacks from compact stacks:

- RELION and cryoSPARC: an **Export particles** job. Its .star and .cs files name MRC stacks written into the export's
  stacks/ folder, in `precision` float16 (RELION 4 and cryoSPARC 4 and later; values beyond the float16 range are
  written as float32) or float32 (older programs, twice the size). These files exist only in the export folder; an
  *Output folder* outside the project keeps them off the project's disk. With *Keep MRC copies for later exports*
  (`keep_mrc`) they are kept instead in the extraction's data folder (stacks_mrc/), reused by later exports and
  linked from the export; the *Project storage* card counts them as a cache and *Clear dashboard caches* removes them,
  as does a purge of the extraction. The job's page states how many files and gigabytes of MRC were written, and
  where. MRC stacks of an extraction in MRC format are linked or copied as they are.
- The Python API and the MCP server: `JobResult.export` and the MCP tool `export_job` take the same precision, a
  folder for the MRC stacks (default: stacks_mrc/ beside the .star / .cs file) and the keep option.
- cryoDRGN and other programs that read image names in RELION's `n@stack.mrcs` form: `JobResult.particles(mrc_dir=...)` writes the MRC
  stacks into that folder and names them in its image column; without it, the image column of a compact stack names
  the .npy or .i8z file, and the column stack_format says which format each row's stack has.
- EMPIAR: the deposition files (`celeris deposit`, **Project → Publication report**) list the MRC stacks of the newest
  **Export particles** job of the final refinement, and otherwise write the compact stacks as MRC into the deposition
  folder's particles_mrc/ (the report's own bundle only names them there).

The motion-corrected micrographs stay MRC files in full precision whatever the particle format, so the particles can
always be extracted again in any format (a new Extract job with its *Particle stacks on disk*). A compact stack is read
with numpy alone (int8 + zstd also needs a zstd library: `zstandard`, Python 3.14's `compression.zstd` or
`imagecodecs`):

```python
import numpy as np
a = np.load("stack.npy", mmap_mode="r")          # int8: records scale, offset, image (int8, box x box)
images = a["image"] * a["scale"][:, None, None] + a["offset"][:, None, None]

import zstandard                                   # int8 + zstd: three arrays, then one zstd frame per image
with open("stack.i8z", "rb") as f:
    head, table, ends = np.load(f), np.load(f), np.load(f)   # head = [1, n, box, 1]
    base, i = f.tell(), 0                                     # image i
    start = ends[i - 1] if i else 0
    f.seek(base + start)
    codes = np.frombuffer(zstandard.ZstdDecompressor().decompress(f.read(ends[i] - start)), np.int8)
    image = codes.reshape(head[2], head[2]) * table["scale"][i] + table["offset"][i]
```

A particles_format.json file beside the stacks records the format's name, version and pixel size. A stack that is
shorter than its header states (an interrupted write) is detected, and a resumed job makes that micrograph's
particles again.

### Micrograph copy

A **Motion correction & CTF** job can write, beside each motion-corrected `.mrc`, a compact copy for Celeris's own
use (`micrograph_format` `int8`; `mrc` writes no copy; the default, `project`, takes the project's setting, which is
`mrc` unless the project sets `int8`). The
copy is `<name>.mrc.m8z`: the micrograph as 8-bit integer codes, compressed with zstd. The step between codes is 1/16 of
the micrograph's noise level, so the rounding noise is about 0.03 % of the noise variance. Celeris reads the copy
instead of the MRC while it is valid, that is, while the MRC has the size, modification time and header it had when the
copy was made; a rewritten or copied MRC makes the copy stale and the MRC is read again. The MRC stays the file that
exports and other programs use. Deleting the copies loses nothing.

The copy is meant for screening and for saving space on a network disk, not as a replacement of the MRC: with it Celeris
reads about 2.6 times fewer bytes, which is what limits a micrograph job on a hard-disk file server. In a Refine3D test (T20S proteasome, a public tutorial set, D7 reconstruction, 20 micrographs, 22,534 particles from the same picks, 6 half-set splits per arm), the
tight-mask resolution was 3.68 A (standard deviation 0.08) from the MRC micrographs and 3.66 A (0.14) from the copy, so
the difference is smaller than the spread between half-set splits. Use the MRC micrographs (the default) for the final
particle extraction.

On 60 micrographs of five data sets (K3 and Falcon, 0.66 to 1.3 A per pixel) the copy was 2.6 times smaller than the
16-bit MRC (2.55 to 2.96) and 5.2 times smaller than a 32-bit MRC. Reading 40 micrographs from a local SSD and
decoding them on the GPU took 25 ms each, against 70 ms from the 16-bit MRC; over NFS on a hard-disk file server it
took 277 ms against 854 ms ([data](https://github.com/dzyla/celeris/blob/main/records/data/mic-int8-2026-12-19.json)).

### Project storage

The *Project storage* card of **Project → Compute & storage** shows the space used by the project folder and the free
space on its disk. The usage is broken down by kind (micrographs, particle stacks, maps, the dashboard's caches, logs,
deleted jobs in Trash/, other) and by job, in a table sortable by its column headers (size, purgeable fraction, caches,
number of later jobs that use it). The sizes are measured in the background when the page opens. For a large project
the card shows "measuring…" with the jobs measured so far, and *Measure again* re-reads only the folders that have
changed. Movies registered by an Import job are not counted, and no action on this card affects them. A job folder or
data folder that is a link to another disk is counted and marked. A folder that lies in another project is never purged
or cleared from here.

Links to other disks follow one rule: files reached through a link are deleted (by *Purge*, the micrograph quarantine,
a clear or *Empty Trash*) only when the folder the link reaches carries this project's ownership mark, a file
`.celeris_owner.json` naming the project's folder and, for a job's folder, the job's number. The rule covers a link in
place of the whole data/ or jobs/ folder, a link in place of one job's folder or data folder, and links in the Trash/
of deleted jobs. A link whose target carries no mark of this project is not followed: *Empty Trash* removes the link
itself, keeps the folder and says which folder was kept, and the other actions refuse.

The mark is written in two ways. A project records its own location when it is created, and as long as it is still
there, Celeris marks each linked folder when a job of the project runs with its folder there; a folder already marked by
another project is never marked again. Copies and moved projects mark nothing by themselves: a link copied with `cp -a` or `rsync -a` points at the
original project's folder, and an automatic mark would make that folder the copy's. For such projects, and for any folder
linked by hand after its job had finished, the mark is written by an explicit claim: *Claim linked folders…* on the
*Project storage* card, `celeris claim-storage PROJECT` on the command line, or `Project.claim_storage()` in the Python
API. The claim lists every linked folder of the project and what it would do with it:

- an unmarked folder that lies in no other project receives this project's mark when the project was never recorded at
  another location;
- a folder that the project at this project's recorded location still reaches (through its own folder or its links) is
  refused: the project is a copy of that project, and the list says so. Such a folder is never marked by the copy,
  neither by the claim nor later by its jobs;
- a folder whose mark names a location recorded for this project, where no project exists any more, and an unmarked
  folder of a project that was recorded at another location before (its original may have been renamed or be offline),
  are marked only after a confirmation of their own (`--re-mark` on the command line, `re_mark=True` in the Python API, a second
  question on the card). A moved project and a copy whose original was moved away look the same here, so this is
  confirmed only for a project that was moved. When that location, or the folder above it, is missing or empty (a disk
  that is not mounted), the folder is refused. A project that was moved out of a folder it was alone in, or whose old
  disk was removed, is refused in the same way; for such a project, *Forget an earlier place…* on the card (or
  `celeris claim-storage PROJECT --forget-earlier PATH`, or the forget argument of `Project.claim_storage`) removes
  the old location from the project's record. The old location is typed exactly as the claim lists it, which confirms
  that no project uses it any more. A location where a project exists, or that can still be reached (a renamed
  project is seen there; its folders go through the separate confirmation above), is never forgotten; on the command
  line the forget is written only together with `--yes`. A forget marks nothing: its folders are then offered by the
  claim, an unmarked folder as an ordinary mark and a folder marked from the old location after its own
  confirmation, and the project's jobs no longer mark any linked folder by themselves. When a project appears again at
  a forgotten location (its disk mounted again), the location counts as before and its folders are refused;
- a folder marked by another existing project is refused and keeps that project's mark.

Links in Trash/ (the folders of deleted jobs) are never claimed. A deleted job's linked folder that carries no mark is
kept by *Empty Trash* and is deleted by hand; a folder is claimed before its job is deleted.

After the claim the project's present location is recorded. A project that was never recorded elsewhere then marks
its linked folders itself when its jobs run. A copy or a moved project keeps its earlier locations and marks no unmarked
folder by itself (the run log says so): each new linked folder goes through a claim.

Jobs run on a cluster node mark nothing; their linked folders are marked when a job of the project next runs
on the dashboard's machine through them, or by a claim.

Every clean-up action asks for confirmation first, naming the jobs and the space it frees:

- *Purge*: tick MotionCtf or Extract jobs (not imported ones, and not while they run) to delete their micrographs or
  particle stacks. Their tables, statistics, figures and settings remain, and the table marks them as purged. Jobs
  that read these files cannot run on them until they are produced again. Rebuild reproduces them from the recorded
  settings, inputs first (the MCP tool `rebuild_job`, or `pipeline.rebuild` in Python).
- *Free micrographs already picked and extracted*: a MotionCtf job that is running (the Live session's runs for the whole
  session) or that running jobs read cannot be purged as a whole. Its micrographs are listed under *Micrographs of
  running chains* instead, and each can be freed once every running, queued or waiting job that reads it has done it:
  the picking job has its picks and the Extract job its particles. While a job that may read any micrograph is open (a
  hand-picking, review or filament-drawing job, Denoise), or a queued job has not done a micrograph yet (a second
  extraction), those micrographs stay; so do micrographs whose movie is no longer there. Only the motion-corrected
  micrograph (.mrc) is deleted. The statistics and CTF fits, the micrograph panel's pictures (made before the file is
  deleted if the dashboard had not made them yet), the region maps, the picks, the particles and the movies are kept,
  and the running jobs, the Live session and a resumed job count a freed micrograph as done; 2D and 3D jobs, CtfRefine
  and Polish (which reads the movies) do not need it. Picking or extracting a freed micrograph again (a new picking
  job, a re-extraction with another box or re-centred, Live refine set to re-extract), hand picking or reviewing
  it, and the 2048 or 4096 px zoom of the panel need it again: such a job leaves freed micrographs out and says so in
  its log and on its Live card. *Rebuild freed micrographs* (here, or *Rebuild* on the micrograph panel for one) makes
  them again from their movies with the job's settings: a running Live MotionCtf makes them on its next pass, and a
  MotionCtf that is not running is queued again as itself and makes only those. Their picks and particles are not
  changed. The same action is on the *Disk space* page, and the Live session's Motion & CTF card has the option *Free
  micrographs once picked and extracted* (off by default), which frees them at each look of the session (not while
  the refine stage re-extracts the selection from the micrographs).
- *Clear dashboard caches*: micrograph and tilt-series previews, map snapshots, 3D view data, tomogram views, the zip
  files of Starred micrographs jobs, and MRC copies of compact particle stacks kept for later exports (stacks_mrc/;
  exports that named them need to be run again). Pages regenerate them when they are displayed (the newest 400 micrograph previews
  of each MotionCtf job are regenerated in the background), so pages load more slowly the first time. Running or queued
  jobs keep their caches.
- *Failed and stopped jobs*: tick them to move them to Trash/ in the project. A job used as input by another job is
  kept. The space is freed only when Trash/ is deleted by the user.

*Purge*, *Clear dashboard caches* and *Move ticked jobs to Trash* run in the background once confirmed, one at a time
per project. The card first lists the files concerned, then shows a progress bar with the job being processed, the
number of jobs and files done of the total, the space freed so far (for a move to Trash, the space moved), the file
or folder at hand, and the jobs refused so far with the reason. The card's buttons are disabled until the work ends.
The page may be closed or reloaded meanwhile: opened again, it shows the work still going on. When the work ends, a
result line states the space freed, the jobs refused or kept and why, and any file that could not be removed, and
the sizes are measured again. The rules above apply unchanged: files of running, queued or waiting jobs and of jobs
they read are not touched, links are not followed, and nothing in another project is deleted.

Individual micrographs that gave few or no good particles are purged from the page of a **Best micrographs** job
instead (see the single-particle guide). Their files are moved to a quarantine folder, Purged/, which is counted here
together with Trash/, until they are restored or the folder is emptied.

### Disk space

*Project → Disk space…* (also the link at the foot of the *Project storage* card) opens a page that shows where the
project's disk goes and frees it by clearing jobs. The page shows the project's total size, the free space on its disk,
what clearing every clearable job would free, the size of Trash/ and the number of cleared jobs; a bar of the space by
kind; and every job as a bar split by kind, largest first, scaled to the largest job. The sizes come from the same
background measurement as the *Project storage* card.

Clearing a job removes its heavy files: micrographs, particle stacks, and maps, masks and tomograms (the .mrc files of
its folder, and the .mrc files and the .mrcs, .i8z and compact .npy particle stacks of its data folder), and deletes its dashboard caches. Everything else is kept:
the job's settings, key numbers, figures, logs, statistics and tables (particles, poses, classes, picks), and its rows
in the catalog. The job therefore stays in the job list, marked *cleared* with the space freed, and the jobs made from
it keep their inputs. Class images (classes.mrcs in the job's folder) are small and are kept, so a Select on a cleared
classification still works.

- *Clear* on a job's row clears that job. *Clear project…* lists the clearable jobs with filters (at least a size in
  GB, job types, used by no other job, older than a number of days); the ticked jobs are cleared together.
- Before anything moves, a dialog lists each job with its size, what kinds of files go and which jobs use it. The
  files are moved to Trash/ in the project, where *Restore* puts them back exactly. The space is freed by *Empty
  Trash*, which deletes deleted jobs, earlier runs and cleared files for good after its own confirmation. *delete now
  (no Trash)* in *Clear project…* deletes the files at once.
- Refused, with the reason on the row: imported jobs (their files came from outside the project), Live session jobs,
  jobs that are not finished, jobs that a running, queued or waiting job reads, and job or data folders that are links
  into another project. Movies registered by an Import job are outside the project and are never touched.

A job that needs a cleared job's files says so instead of failing on a missing file. Its page shows *Inputs cleared*
with the job concerned; the input chooser marks the cleared job; a new job on it (for example a Class2D or Refine3D on
cleared particle stacks, or a Pick on cleared micrographs) is refused with what to run again; and a queued job waits
while its input is being made again and otherwise fails with the reason. Jobs that read only tables, such as Select
or Join, split or filter particles, are not affected.

*Rebuild outputs* on a cleared job's page (or *Run again* in Disk space) makes its files again from its stored settings and inputs, in
place: the same job number, so the jobs after it keep their inputs.

- MotionCtf and Extract jobs are made again exactly as they were: the same micrographs from the same movies, and the
  same particles from the same picks. Particle identifiers are derived from the movie and the pick position, so the
  rerun has the same particle identifiers; the page reports the check after the run (the same number of particle
  identifiers, or for MotionCtf the largest change in defocus per micrograph). When the code has changed since the
  job first ran, the result can differ; the page states how many particles were not made again.
- A MotionCtf job whose movies have been moved or deleted since cannot be made again: the confirmation dialog warns
  before the clear, Run again is refused, and only Restore (while the files are in the Trash) brings its micrographs
  back.
- Any other job runs once more with the same settings and inputs. Its earlier run (the cleared record) goes to
  Trash/<job>_runK. Such a run is not bit for bit the same as the first one (random seeds, GPU arithmetic), and when
  finished jobs used it the page asks for confirmation first. A classification whose classes another job chose from
  (a Select, for example) runs again as a new job, since its class numbers could change.
- *Run the chain again* runs the cleared jobs it needs first, in order: for example the MotionCtf, then the Extract,
  then the refinement.
- *Restore from Trash* is the faster route while the files are still in the Trash.

The same is available in Python, and as MCP tools of the same names (clear and trash are clear jobs and project
trash there):

```python
prj = cel.open("my_project")
plan = prj.clear_plan(["013", "014"])       # files, bytes, refusals, how each runs again
prj.clear(["013", "014"])                   # to Trash/; prj.restore_cleared("013") puts them back
prj.run_again("014", chain=True)            # the cleared Extract first, then the refinement
prj.empty_trash(confirm=len(prj.trash()))
```

## Catalog backups and repair

Each project keeps its catalog, the file `project.db` that lists the jobs, movies, micrographs, particle files and the
audit trail, in the project folder. Celeris backs it up, checks it and can repair it.

*Journal mode.* On a local disk the catalog uses SQLite's write-ahead log (WAL). On a network file system (NFS,
BeeGFS, Lustre, GPFS, SMB, a Windows drive, FUSE mounts) it uses the rollback journal, because SQLite's write-ahead log
does not work reliably there. An existing catalog is switched automatically the first time no other process has it
open; nothing needs to be done. Until then a project on a network file system can be read but not changed: a change
waits up to a minute for the switch and is otherwise refused with a message naming the process that holds the catalog
(often a dashboard or job of an older Celeris version: let it finish, or stop it).

*Copying a project.* Do not copy a project's `project.db` with `cp` or with sqlite3's `.backup` while it is in use: a
plain copy can be inconsistent, and a `.backup` of a catalog in WAL mode is itself in WAL mode, which damages it on a
network file system. `celeris copy-project PROJECT NEW_FOLDER` copies a project with a consistent catalog in the
rollback journal; `--data link` links the micrographs and particle stacks of the original instead of copying them
(both projects then share those files: purge, resume or run again none of the copied jobs in the copy), `--data none`
leaves them out. It refuses while jobs of the project run or are queued; `--force` copies anyway and marks them
cancelled in the copy. The copy keeps the project's users and passwords and its audit trail; the copy's trail then
records that it is a copy (and of which head of the original's chain), and the original's trail records the copy.
`celeris backup-catalog PROJECT
--to FILE` writes only a consistent copy of the catalog.

*Backups.* While the dashboard runs, the catalog is copied every 15 minutes when it has changed, and after a job ends
(at most every 5 minutes) into `backups/project-YYYYmmdd-HHMMSS.db` in the project. Each copy is checked before it is kept,
and once an hour a full integrity check is run on the copy. The newest 24 copies are kept, plus the newest of each of
the last 7 days. *Project storage* counts them as *Catalog backups*. `celeris backup-catalog PROJECT` makes one at once.

*Damage.* The catalog is checked when a dashboard or a Python script (`cel.open`) opens the project. A damaged catalog
is recorded (`catalog-damaged.json`), every process then only reads it, no job is started, and the dashboard shows a
banner with a *Repair…* button. The same repair runs from the command line, `celeris repair-catalog PROJECT`, or from
Python, `cel.open(PROJECT).repair_catalog()`. It:

1. stops further writes and waits up to 30 s from the dashboard (60 s from the command line and Python) until no other process of this machine has
   the catalog open (stop running jobs first; `--force` goes on regardless);
2. copies the damaged files to `backups/damaged-<time>/` (they are never deleted);
3. recovers every readable row (with the `sqlite3` program's `.recover` when it is installed, else row by row);
4. fills rows that were lost from the newest intact backup, by their keys, and makes rows for job folders that have
   none from their `job.json`;
5. checks the result, puts it in place and records what it did (`repair.json` in that folder, and an entry
   `catalog.repaired` in the audit trail).

Rows written after the newest backup and lost with a damaged part of the file cannot be recovered; the repair record
lists what was filled. The audit trail is never rewritten: if entries were lost, its verification shows the gap, and the
repair entry records the verification result.

*Rebuild.* When no repair is possible (the file is missing or unreadable), `celeris rebuild-catalog PROJECT` makes a new
catalog from the job folders: jobs from their `job.json`, movies from the Import jobs, micrographs from the MotionCtf
statistics files, picks and particles from the jobs' tables. `--dry-run` reports without replacing anything. The audit
history, file checksums, finalised records, signatures and starred micrographs exist only in the catalog and cannot be
rebuilt; the previous catalog is kept in `backups/rebuilt-<time>/`, and a new audit chain begins with the rebuild.

*One machine writes.* On a network file system only the machine whose dashboard serves a project writes its catalog.
A script or dashboard on another machine can read the project, and its changes are refused with a message naming that
dashboard: use that dashboard, run the script on its machine, or stop the dashboard first. Scripts on the dashboard's
own machine read and write the catalog directly. A repair or rebuild is likewise run on the dashboard's machine; only one runs at a time.

## Installing Celeris

Celeris is installed with the install file of a release: download the latest release from
https://github.com/dzyla/celeris/releases (Source code (zip)), unpack it, and start install.bat (Windows),
install.command (macOS) or install.sh (Linux, WSL, clusters; in a terminal, `sh install.sh`). INSTALL.txt in the
unpacked folder describes the same steps. The installer chooses the PyTorch build that matches the GPU and its driver,
downloads Python 3.12, PyTorch and Celeris into a folder of the user's own, tests the GPU (`celeris doctor`), makes a
shortcut and opens the dashboard. `sh install.sh --help` lists its options; docs/install.md in the repository describes the
installer in detail.

### Installing from the Git repository (for development)

For development, Celeris is installed from its Git repository into a Python environment (Python 3.12) that has a GPU
build of PyTorch 2.6 or newer; the PyTorch build has to match the GPU and its driver. docs/install.md in the repository gives the commands
for conda. Where conda is not available, [uv](https://docs.astral.sh/uv/) makes the environment in the checkout's `.venv`
folder and downloads Python itself when the system has no suitable one:

```bash
git clone https://github.com/dzyla/celeris.git
cd celeris
uv venv --python 3.12 --seed
. .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu132
uv pip install -e .
```

On Windows, substitute the activation command for your shell. The last column sets CPU mode for tests or small jobs.

| Shell | Activate the environment | Force CPU mode |
|---|---|---|
| PowerShell | `.\.venv\Scripts\Activate.ps1` | `$env:CELERIS_DEVICE = "cpu"` |
| Command Prompt | `.venv\Scripts\activate.bat` | `set CELERIS_DEVICE=cpu` |

Choose the PyTorch build for the GPU and its driver. For AMD on Linux use `rocm7.1`. For a CPU-only installation
use `cpu`. Minimum NVIDIA driver versions (Linux / Windows and WSL) are cu132 580 on both,
cu128 570.26 / 570.65, cu126 525.60.13 / 527.41, and cu118 450.80.02 / 452.39. The GB10 GPU needs cu132 (or cu130).
The cu132, xpu and cpu builds install PyTorch 2.15.0, which fixes the checkpoint-loading advisory GHSA-v32g-mr63-3j83.
PyTorch publishes no 2.15 for CUDA 12.6, so the cu126 build stays on PyTorch 2.14.1; Celeris checks a checkpoint
before loading it on every build.

- `--seed` puts pip into the environment. *Update and restart* and `celeris update` install changed dependencies with
  the environment's own pip, so an environment made without it cannot be updated from the dashboard.
- PyTorch is installed before Celeris, so that the GPU build is not replaced by the default one.
- `-e` (an editable install) keeps the installation a Git checkout, which the update below needs.
- The install file of a release with `--git` makes the same kind of installation, a Git checkout installed editable
  into its own Python 3.12 environment, without these commands (see "Updating Celeris").
- `uv run --no-sync celeris-web --open` runs the dashboard without activating the environment or changing its packages.

The first start of the dashboard has no project to open: `celeris-web --open` shows the start page, where *New
project…* makes a project in a new or empty folder. A script makes one with `cel.open(path, create=True)`
(`import celeris as cel`). `--project` opens an existing project; given a folder without a project, the dashboard says
"There is no Celeris project" and shows the start page.

### Running the dashboard as a service

On Linux the dashboard can run as a systemd service, which starts it with the machine and keeps it running without
a logged-in terminal. When memory runs out (the whole machine, or a memory limit given to the service), the kernel
ends one process to free memory. Each job runs in a process of its own that marks itself as the kernel's first
choice, so the kernel ends a job, not the dashboard: the job's card then says "out of memory", and a Live session
starts the job again. systemd, however, stops the whole service by default when the kernel ends any one of its
processes this way, the dashboard included. A unit for the dashboard therefore needs `OOMPolicy=continue`:

```ini
# ~/.config/systemd/user/celeris-web.service      (systemctl --user enable --now celeris-web)
[Unit]
Description=Celeris dashboard

[Service]
# localhost only: reach it through an ssh tunnel or https (see The dashboard password and the network)
ExecStart=/path/to/env/bin/celeris-web --host 127.0.0.1 --port 8765 --accept-license
OOMPolicy=continue
# MemoryMax=96G                              # optional: a limit for the dashboard and its jobs together
Restart=on-failure

[Install]
WantedBy=default.target
```

A service has no terminal to answer the question about the licence terms, so the dashboard ends at its first start
unless `--accept-license` (or `CELERIS_ACCEPT_LICENSE=1` in the environment) acknowledges them. A unit of the user's
own (`systemctl --user`) runs only while the user is logged in, unless lingering is turned on once with
`loginctl enable-linger $USER`; the dashboard then starts with the machine and keeps running after logout.

## Updating Celeris

How an installation is updated depends on how it was made:

- For a release install, close the dashboard before updating, then run the install file of the newer release. For a
  custom installation, pass `--prefix` with the original folder when updating or uninstalling with the install file.
  The header links to the newer release when one is available. `celeris update --check` prints its version and page.
- An install of the release's wheel with pip, and the container image, learn of a newer release the same way. The
  wheel is updated with `pip install --upgrade` of the newer wheel from the release page; a container by pulling the
  newer image tag (`ghcr.io/dzyla/celeris:<version>`, or `<version>-cu126`) and starting it with the same folders
  mounted. A pip install inside a container is lost when the container is made again.
- An install from git (the install file with `--git`, see below) and a manual installation from a Git checkout are
  updated by the dashboard itself, as described in the rest of this section.

On a computer whose administrator manages updates ([the administrator's configuration](admin-config.md)), Project >
Compute & storage says "Updates are managed by your administrator", and the updates and checks described below are
refused with the administrator's reason; the administrator updates Celeris by hand and restarts the dashboards.

The install file installs from git when it is given `--git`:

```bash
sh install.sh --git                                  # Linux, WSL, macOS: the default repository and branch main
sh install.sh --git https://github.com/dzyla/celeris.git --branch main
```

On Windows, open a terminal in the unpacked folder. In PowerShell run `.\install.bat --git`. In Command Prompt
run `install.bat --git`.

- `<install folder>/app` is then a clone of the repository (with its `.git` folder) instead of a copy of the release's
  files. Python 3.12, the PyTorch build, the editable installation, the GPU test and the shortcuts are the same as for a
  release install, and `install.json` records `source` "git" with the repository address (`url`), `branch` and
  `commit`.
- Without an address, the installer uses the origin of the Git checkout it runs from, or
  `https://github.com/dzyla/celeris.git`. git must be on the PATH. A private repository is read with the computer's ssh
  key (git@... addresses; the key has to be added to an account that may read the repository) or a git credential
  helper (https addresses); the installer never asks for a password, stores no credentials and refuses an address that
  contains a user name with a password or token. Before it clones, it checks with `git ls-remote` (ssh in batch mode,
  short time-out) that the branch can be read. If ssh does not know the server's host key yet, it says so: connect once
  with `ssh -T git@github.com` and confirm the key, or use the https address.
- In an interactive install with git available, the installer asks whether updates come from releases or from git
  (Enter: releases). With `--yes` and without `--git`, a new install is a release install.
- For an install from git, the installer asks whether to turn on automatic updates (default yes; `--no-auto-update`
  answers no) and stores the answer as `update_auto` in the `local` section of the user's lanes.yaml (in the folder
  that `CELERIS_CONFIG_DIR` names, else `~/.config/celeris`), the same setting as *Update by itself when no job is
  running* under *Project → Compute & storage*. A repeated install with `--yes` leaves the setting as it is.
- Running the install file again on an install from git fetches the branch and fast-forwards the clone, and then
  repairs the environment as for a release. Local changes, local commits not on origin, and a diverged branch stop it
  with the reason; it never resets, stashes or discards anything. Another address or branch replaces the clone with a
  new one, but only when nothing in the old clone would be lost.
- `--release` switches an install from git back to the files of the release the install file belongs to, and `--git`
  switches a release install to git. In both directions only `app` is replaced; the Python environment (`env`),
  projects and settings are kept. A clone with local changes, untracked files or unpushed commits is not replaced.
- A Python environment with another Python than 3.12 is made again with Python 3.12 by any
  repeated install; the installer says so before it starts.

The header shows the version the dashboard runs (short commit hash and date; quote it when reporting a problem; in
windows under 900 px wide only when there is news; the foot of the job list always shows it). When
the git origin of the checkout has newer commits on the current branch, the same place shows *Update available: 3 new
commits*. Clicking it opens a dialog that lists the new commits, the steps of an update, and any condition that
prevents it.

A checkout can run only one update at a time, whether started from the dashboard or with `celeris update`.

- *Update and restart* performs these steps:
  1. `git pull --ff-only`;
  2. `pip install` in this environment, only if the dependencies in pyproject.toml changed. An update never changes
     PyTorch: when the new commit is tested with another PyTorch version than the installed one (an installation made
     by the install file), the update notice, `celeris update` and `celeris doctor` say so, and running the install
     file again moves PyTorch to that version. On Windows, pip cannot replace `celeris-web.exe` or `celeris.exe`
     while one of them runs (the Start menu shortcut starts the dashboard with `celeris-web.exe`): an update whose
     dependencies changed is then refused before anything is pulled, by the dialog, `celeris update` and `python -m
     celeris update` alike, and the message names the command that updates Celeris once those programs are closed.
     When the running programs cannot be listed, only the program that started the update is known; a refusal found
     after the pull takes the pull back;
  3. a check in a separate process: the new code is imported, the dashboard is built with an empty project and a
     password of its own, served on a free local port, and its pages are requested; every script the page loads is
     syntax-checked with `node --check` when Node.js is installed;
  4. a restart of the dashboard with the same command, password file, project and port. On Linux the process
     replaces itself. On Windows and macOS the dashboard runs as the child of a small process that waits in the window
     where it was started and starts it again, so the command keeps running in that window and Ctrl+C or closing the
     window still stops it.
  5. On Linux, a guard process watches the restart. If the restarted dashboard ends, or does not answer within 120 s
     (`CELERIS_UPDATE_GUARD_S`, in seconds), the guard stops it, resets the checkout to the commit that ran before,
     reverts the pip install of step 2 if there was one, and starts the previous command again in the background, with
     its output going to the same place. The header of that dashboard then reports that the update did not start.

  The page follows the restart, reloads and reports the version it now runs. If a step fails, its own error message is
  shown and the dashboard stays up. If the pip install fails or the new code does not load, the checkout is reset to
  the commit the dashboard runs, and new jobs start from that code once it loads. If the checkout cannot be reset, or
  the reset code does not load either, the header shows *New jobs paused*, and no job starts until the code on disk
  loads (correct it, then press the button again). The update runs the code the repository contains, as any update
  does. Error messages that contain an address with a user name and token are shown without them.
- Every update attempt is recorded in the checkout's git folder (`.git/celeris-update-history.json`, together with the
  commits on which a dashboard was seen answering), and the dialog lists the last ones. When the program no longer
  starts at all, `python <checkout>/celeris/_rescue.py` (standard library only; it does not import Celeris) shows the
  checkout, this history and what can be done; `python <checkout>/celeris/_rescue.py back` resets the checkout to the
  last commit on which a dashboard started (or to a commit given after `back`), and
  `python <checkout>/celeris/_rescue.py latest` fast-forwards to origin's newest commit, for example a fix. Both refuse
  local changes, as the update does, and print the command with which the dashboard was last started.
- The update is refused, with the reason, in these cases: local changes to tracked files, local commits not on origin,
  a detached HEAD, a folder that the user's account cannot write or does not own, or a branch whose history origin has
  replaced (for example a release published as a new single commit and force-pushed, which no fast-forward reaches;
  a release committed on top of the previous one updates normally). It never stashes or checks out
  code, and resets only to revert its own failed update. Resolve such conditions by hand and press the button again.
  An update is also refused when origin's address uses `http://`, `git://` or `ftp://` (a server other than this
  machine): these transports neither encrypt nor prove which server answers; give the checkout an `https://` or
  ssh address.
- An update runs the code of origin's branch. Where the commits of that branch are signed, `update_signed: true` in
  the `local` section of lanes.yaml (or `CELERIS_UPDATE_SIGNED=on`; an administrator can lock it) makes every update
  fetch the new commit, check it with `git verify-commit` against the keys or allowed signers of the account's git
  configuration, and fast-forward to exactly that commit; a commit without a trusted signature changes nothing. The
  setting is off by default, and `_rescue.py latest`, which is run by hand, does not apply it.
  On the command line, `celeris update` (or `celeris update --check`) performs the same checks, the pull, the
  install of changed dependencies and the load test, but updates the checkout only: a running dashboard keeps its
  code until it is restarted (its header offers the restart, or `celeris web restart`). Without a terminal, for
  example in a script, `celeris update` asks no question and needs `--yes`. `celeris web update` updates a running
  dashboard of the same machine and account and restarts it, as *Update and restart* does, when the dashboard's owner
  allows updates from scripts and agents. Exit codes of `celeris update`, for every kind of install: 0 = up to date,
  updated, or (with `--check`) what is new was printed; 1 = refused, failed, or a newer release that is installed by
  hand (without `--check`); 2 = the update source (origin, or GitHub's releases) could not be asked.
- Running jobs continue through the restart in their own processes and keep their GPUs. They keep the code already
  loaded, but parts of the program a job first needs later are loaded from the new version. For a job that has run for
  hours and cannot be repeated, wait with the update. No separate copy of the old version is kept for running jobs, so
  the commit a job records at its start does not guarantee that all of its code came from that commit. Jobs that start
  afterwards, including queued ones, use the new code. A Live session pauses during the restart and then continues. A
  2D run inside the dashboard's own process (the `/api` endpoints for scripts) blocks the restart.
- Other dashboards and MCP servers running from the same folder keep their loaded code until they are restarted, but
  their new jobs use the new code. Such a dashboard then offers *Restart to use the new version*. Cluster nodes use the
  environment of their own lane, so an update reaches them only if that environment runs from this same folder. A
  cluster's own copy of the code has to be updated there.
- *Restart dashboard* (in the version dialog and under *Project → Compute & storage*), or `celeris web restart` on
  the command line of the same machine and account, restarts the dashboard on the code on disk at any time, whether
  or not anything changed, and never pulls. It takes the steps of *Update and restart* without the pull: the queue
  finishes its pass, a separate process loads the code on disk and serves its pages, requests that change something
  finish, and the dashboard restarts with the same command, settings, port and project (on Linux in the same process,
  watched by the guard; on Windows and macOS through the waiting process described above). If the code on disk does
  not load, nothing restarts and the error is shown; the checkout and any edits are left as they are. Running jobs
  continue. It is refused on a dashboard reachable on the network without a password and, in a project with users,
  for anyone but its owners; the project's audit trail records each restart and who asked for it. `celeris web
  restart` finds this account's running dashboard on this machine (`--port` when several run; `--password-file` when
  the dashboard was started with one), waits until the restarted dashboard answers and prints the time and the commit
  it runs.
- `celeris web update` updates this account's running dashboard on this machine to the newest commit on origin without
  the version dialog, for scripts and AI agents (in Python: `cel.update_dashboard()`). It is off by default. The owner
  turns it on with *Let scripts and agents update the dashboards of your account (celeris web update)* under *Project →
  Compute & storage*; the setting is stored as `update_requests` in the `local` section of the account's lanes.yaml and
  therefore applies to every dashboard the account runs on this machine. `CELERIS_UPDATE_REQUESTS=on` in the environment
  of one dashboard takes precedence for that dashboard. Each change of the switch from the page is recorded in the audit
  trail of every project the dashboard serves. While it is off, the request is refused with a message that names the
  owner's switch; the *Update and restart* button is not affected. As for automatic updates, the switch cannot be turned
  on from the page of a dashboard reachable on the network without a password. The command asks origin first (a second
  request within 10 s of a check gets that check's answer, and the command says so). It updates only when origin has new
  commits, or when the checkout is already at origin's commit while the dashboard runs an older one; a checkout with local
  commits, a diverged history or a detached HEAD is refused (`celeris web restart` restarts onto the code on disk). It
  then takes the steps of *Update and restart* with all its refusals: running work that blocks the restart, local changes
  in the checkout, a pip installation that fails, new code that does not load in a separate process (the checkout is then
  put back), and the guard after the restart. An update already in progress (from the page or an automatic one) is
  followed instead of refused; a restart in progress (*Restart dashboard*, `celeris web restart`) is waited for, and the
  update is then requested again once, as it is when a followed automatic update goes back to waiting or ends on a
  commit older than origin's newest. The command prints one line per step and waits for the guard's check of the restarted
  dashboard, not only its first answer; it reports an update only when the dashboard runs origin's newest commit. Exit codes: 0 when the dashboard runs origin's newest commit (updated, or *Already
  at* the commit); 1 with the reason when the update was refused, failed or put back by the guard; 2 when origin could
  not be asked or several dashboards run (`--port` chooses one); 3 when nothing was verified: `--no-wait` (the update was
  started), `--check-only` (it would update), `--timeout` passed while the update was still in progress, or something
  else was in progress on both tries.
  `--check-only` only asks origin and reports whether an update would be refused (exit 1) and why. `--reason TEXT` is
  kept with who asked (the dashboard login or the OS account, and the agent that its environment names); after the
  restart the header shows *Updated to* the commit, the time and *on request:* with these words, once for each browser,
  and the dashboard log and the project's audit trail record them.
- A running dashboard compares the code it started on with the files on disk, at most every 5 s while a page is open:
  the commit of the checkout and the content of every `.py` file of the package (an edit that is not committed, a
  `git pull` or `git checkout` without a restart, or files replaced by `pip install --upgrade`). When they differ,
  the header shows *Code changed on disk: restart* (or *Restart to use the new version* when the commit moved), and
  the dialog names the changed files and *Restart*. Until it restarts, the dashboard runs the code it started with, while pages and
  new jobs read the new files. Touching a file without changing it, or putting an edit back, is not counted.
  Automatic updates restart only for new commits, never for edits.
- An open page notices a new dashboard process within 15 s and reloads itself, so that the page's scripts match the
  code of the dashboard that serves them; it waits while a dialog is open or a field is being edited (a job form not
  yet queued is kept as a draft). After the reload it reports when the dashboard restarted and the commit it runs; the
  version dialog also shows when the running dashboard started.
- The check runs in the background at most every 6 hours, or on *Check now* (a second click within 10 s gets the
  first click's answer), and never prompts for input. When the
  machine is offline, or the repository is private and no credentials are available, it reports "cannot check". It can
  be disabled under *Project → Compute & storage*, or with `CELERIS_UPDATE_CHECK=off`. *Not this version* hides the
  notice in the current browser until a newer version appears.
- Automatic updates are off by default. *Update by itself when no job is running* under *Project → Compute &
  storage* (stored as `update_auto` in the `local` section of lanes.yaml), or `CELERIS_UPDATE_AUTO=on` in the environment
  of one dashboard (this takes precedence over the setting, so dashboards on one machine can differ), turns them on.
  The dashboard then asks origin every hour (`CELERIS_UPDATE_EVERY_S`, in seconds) and applies a new commit by the same
  steps as *Update and restart*, with the same refusals, but only while it is idle: no job of its project is running on
  this machine or on a cluster node that imports this same checkout, no Live session is running, and no request that
  changes something is in progress. Otherwise it waits and looks again at the next check; after 24 hours of waiting
  (`CELERIS_UPDATE_AUTO_WAIT_H`, in hours) the header says so. It never interrupts a job. A refused update is shown in the
  header and the dashboard log, and is not applied. If the pip install or the check that the new code loads fails, the
  checkout is reset as above and that commit is not tried again automatically; the next newer commit on origin is.
  After an automatic update, the header shows *Updated automatically to* the new commit and the time, once for each
  browser, and the project's audit trail records the update.
- Without a git checkout (a pip package, a release install, or a copy of the code), the dialog describes how to update
  by hand and has no update button. The same applies to an installation owned by another account (only its owner can update it) and to a
  dashboard reachable on the network without a password. *Restart dashboard* is still available in these cases (except
  on the network without a password), without the guard, which needs a checkout of the user's own account.

## The 3D viewer

Every map is first shown as a still image; *Open 3D view* opens the interactive viewer. The panel beside the view holds
what the view shows, from top to bottom: the way several maps are shown (*Show the N maps*), the map choice, the
threshold with its histogram, *Hide dust* and *Smooth*, *Cut*, *Show the mask*, *Colour by local resolution*, *View
along*, *Load size* and *Frame*, the tools (*Measure*, *Turn*, *Save video*) and *Save image*. How the view is rendered
is set in the rendering drawer, opened by the *Rendering* button at the top right of the view (below).

- Drag rotates, Shift-drag translates, the wheel zooms, and a double-click resets the view.
- *Threshold* slider and level buttons: the default level shows the map in one piece. *Hide dust* and *Smooth*
  (one voxel, for rough maps).
- The histogram under the threshold: the map's values (log counts) with the level as a line you drag (or click, or move
  with the arrow keys); it snaps to its marks: *default*, *sample* (the level that encloses the mass of the project's
  sample, when the Sample page has one) and 1σ / 3σ / 5σ of the noise in the box's corners (percent levels for a
  masked map). Below it: the volume the level encloses and its mass as protein (1.21 Å³ per Da).
- *Measure*: *Distance* (click two points on the surface) or *Angle* (three points: the angle at the middle one). Each
  measurement stays as a line with its value, in Å from the map's own voxels, so it is the same at every *Load size*
  and in *Together* / *Side by side*; × removes one, Esc drops the points not finished. Points hidden behind density
  are drawn faint. Saved images include them.
- *Turn*: *Spin* about the screen's vertical axis or *Rock* back and forth (±10-60°), with a speed slider; dragging
  pauses it. *Save video*: a WebM of one full spin (or one rock) at the chosen long edge (480-2160 px), in the style
  and background of *Save image*, with the measurements; the page stays usable while it is made (much faster where the browser has GPU acceleration).
- *Cut*: cuts the map open, or shows a section, with a depth slider.
- *Show the mask*: the solvent mask over the map. While it is ticked, *Style* draws it as a see-through *Shell*
  (stronger where the mask surface turns away from the viewer), as an *Outline* (its silhouette only, the map fully
  visible) or as a *Surface* of one opacity; *Colour* sets its colour (also of its line in a section); *Level* is the
  mask value at the drawn surface (0.5 by default, half way through a soft edge; lower values draw it further out),
  with the volume the mask encloses at that level; *Opacity* sets how strongly it is drawn. These settings are kept in
  the browser and apply to every map view.
- *Colour by local resolution*, with range sliders.
- *View along* z / y / x.
- *Save image*: a PNG at twice the screen resolution, on the displayed background, white or transparent, with the
  measurements drawn on it; it is the view's one export. Its row stays at the bottom edge of the panel while the panel
  scrolls. A ray-traced look is saved once its samples are gathered: the progress and *Cancel export* show under the
  button. When the map is coloured by a numeric value (local resolution; on a model page also the model's Q-score, CC or
  B-factor), the picture includes the colour scale: the bar in the colours of the render (the same range and clipping),
  its values and its unit, in a corner without density or, when every corner is covered, in a band added below the
  picture (on a transparent background on a light plate). *Include colour scale*, beside *Save image*, turns it off
  (kept in the browser). A model page's *Export PNG*, the Studio's export and `cel.render` do the same.
- *Load size*: the number of voxels across the particle's cube (a large map that is not cached yet is first shown as a
  coarse preview); *Frame*: the particle's cube, a tight cube around this map's density, or the whole box.
- Several maps (e.g. *Show the class maps in 3D* of a 3D classification): *One*, *Together*, *Side by side*, *Morph*
  and *Difference*, each map with its own threshold and colour. This choice is the first control of the panel.

The viewer keeps its display settings between maps.

Rendering and figures. The *Rendering* button at the top right of a map view opens the rendering drawer between the
view and the side panel: the view narrows, and a view narrower than it is tall shows the whole particle across its
width (unless zoomed), so the look is judged on the whole map. The button stays highlighted while the drawer is open;
the button again, × in the drawer's header, or Esc closes it, and the view takes its width back. When the viewer is
too narrow for the view, the drawer and the side panel side by side, the drawer takes the side panel's place while it
is open; in windows under 650 px wide it is a row under the view.
The drawer is closed whenever a view opens. On the model pages the same controls are in the side panel's *Display* tab,
which the *Rendering* button opens.
- Modes at its top: *Fast: one light* (no ambient occlusion or ray tracing), *Soft occlusion* (soft illumination with
  ambient occlusion; a map's first mode), *Crisp* (a model page's first mode: occlusion of each part of the model by the
  rest from 64 directions, a key light that casts shadows, thin outlines in each surface's own darker colour), *Manuscript: soft, outlines on white*, *Path traced: studio lights* (progressive ray tracing), *Model building (dark)*
  (bright soft shading for model building) and *Coot* (Coot's model colours and blue density on black; Emsley et al. 2010). A mode keeps
  the camera, contour, colour mapping and model display; a change marks the mode modified, and *Undo* and *Reset mode*
  return to it.
- Always shown in the drawer: the modes, the surface (solid, transparent with its transparency, or mesh; a map opens
  as a solid surface, on the model pages as the mesh, unless another style was chosen in this browser) and the map and background colours. The
  other settings are in the sections *Appearance* (material, lighting, outlines, exposure, contrast, saturation, the
  scene presets, saved looks), *Depth* (depth of field, focus, soft focus, fog) and *Quality* (interactive
  sampling and ray tracing), chosen in the row of section tabs at the top of the drawer; the row stays in view while
  the drawer scrolls, a tab scrolls its section into view, and the arrow at the end of the row folds the open section
  away and brings it back. Settings that act only together with another appear only when it is on. On the model pages
  the side panel's tab row also has *Scene* (the map's own controls) and *Tools*, and the threshold is in the bar above
  the view.
- Depth of field focuses on the centred residue (the centre of rotation: after go to, a click or Focus) and follows
  when the view is centred elsewhere; Ctrl + click (Cmd + click on a Mac) on an atom, or *Focus here* and a click,
  focuses on that point instead, and *Centre* returns to the centred residue. *Focus offset* moves the plane from that
  point and *Sharp depth* sets how deep the sharp zone is, both in Å. Ray tracing and exports use the same focus.
- *Labels* (or Shift + V) shows or hides every label of the view: residue and atom labels, measurement labels and the
  notes over the view (box size, smoothing); saved images follow it.
- *Maximize* fills the window with the viewer and its controls; *Restore* or Esc returns.
- The bar on the bottom edge of the view sets its height: drag it, or click it and use the arrow keys (Shift: larger
  steps). The height is remembered in the browser, one for the views of classifications and one for every other map;
  a double-click on the bar returns to the page's own height.
- Pictures are saved with *Save image* in the side panel (above); on the model pages, *Export PNG* at the foot of the
  *Display* tab writes twice the view's size, with a transparent, as-shown or white background.
- Ray tracing (*Quality*, *Ray tracing*: *Progressive*; *Path traced: studio lights* turns it on) traces a map alone, a map with its atomic
  model (Fit model into map, Refine model in map, Map vs model validation, the model editor) and placed molecules. The
  view stays interactive while it moves and accumulates samples when still; *Quality* sets their number: *Preview* 32,
  *Figure* 128 (denoised), *Poster* 1024, or *Custom*. A traced model casts shadows on the density and light is reflected between them; on a model page the map is
  drawn opaque at its level while tracing. Export waits for the chosen number of samples and can be cancelled; videos
  use the interactive renderer. Slabs, sections, comparisons and mesh surfaces keep the interactive renderer, and the
  panel says why.
- Depth of field, soft focus and fog are viewing effects on the visible surfaces; they do not change density values,
  and ray tracing changes appearance, not resolution. An edge-aware denoiser smooths the samples gathered so far (less at
  *Poster*; none on graphics hardware without float blending), so it too changes appearance, not the density.

## The run log

A job page's *Log* tab holds the whole run log, however long (only the lines in
view are drawn, the rest come as you scroll).

- *Search the log*: case-insensitive, with the number of matching lines; Enter / Shift+Enter (or ↓ ↑) go to the next /
  previous one, each match highlighted. Ctrl+F in the log focuses the search.
- *Errors*, *Tracebacks*, *Warnings* and *Runs* (each start of the job: a resumed or restarted job has several) with
  their counts, the kinds the log has: each click goes to the next one, Shift+click to the previous one. They are also ticks on the strip at
  the right (red errors, amber warnings, cyan runs): click the strip to go there.
- *Follow* (on while the job runs) keeps the end in view as lines arrive; scrolling up stops it, scrolling back to the
  end starts it again.
- Click a line number, Shift+click another, then *Copy* (or Ctrl+C) copies those lines; *Download* saves the file.
- On a running job's page, a stage name in the run strip (underlined dotted) opens the log where that stage began.

## Reporting a problem

A failed job's page has a **Report issue** button beside its error; the job page's ⋯ menu has the same item for a job
in any state. It assembles one report in Markdown from files the job has already written, without
any computation on the GPU:

- a title of the form "Refine3D failed: RuntimeError: …", the error, the full traceback and the innermost frame in
  Celeris code (file, line and function);
- the last 150 lines of the run log before the error (for a job that failed before its run log began, or was killed,
  the traceback and the last lines of its process log);
- the job: its type and settings version, the settings changed from their defaults, the types of its inputs, its run
  time, the GPUs it ran on and whether it ran locally or on a cluster lane;
- Celeris: version, commit, local changes to the code and the kind of installation (release, checkout or package);
- the environment: Python, PyTorch and its CUDA, ROCm or XPU build, the GPU driver, the GPUs with their memory, the
  operating system (including WSL), the number of CPUs, the memory and the browser;
- the project's size (jobs, movies, micrographs and the largest particle set).

Before the text is shown, identifying details are replaced: the project folder by `<project>`, the home folder by `~`,
other absolute folders by `<path>`, the user name by `<user>`, host names by `<host>`, job labels by `<label>`, the
project's name by `<project>`, movie and micrograph names by `<movie>`, names, sequences and database identifiers of the
sample record by `<sample>`, e-mail and IP addresses by `<email>` and `<ip>`, cluster lane names by `<lane>`, and
passwords, tokens, secrets and keys by `<hidden>`. The replacement covers the patterns listed here only; the report
should be read before it is sent, and anything else that should stay private removed in the dialog's text box.

- **Copy report** copies the title and the text. On a dashboard opened over plain http from another computer the
  browser offers no clipboard interface; the text box is then selected and copied instead.
- **Open issue on GitHub** opens a new issue of the Celeris repository with the title and the text filled in. A link
  holds about 6,000 encoded characters, so a longer report is cut after whole lines and ends with "Full report copied to
  the clipboard: paste it here"; the full text is copied first and is pasted over the shortened one. Opening the
  issue requires read access to the Celeris repository; without it GitHub answers "page not found", and the copied
  report can be sent to us by other means.

The same report is printed by `celeris report-issue ROOT JOB` (`--url` prints the link instead) and returned by
`JobResult.issue_report()` in Python and by the MCP tool `issue_report`. The rail's *Report an issue* link opens an
empty issue with the version filled in.

A problem that is not one job's (an installation that stopped, `celeris doctor` failing, the dashboard not starting),
or a report that needs the whole logs, is collected by `celeris bug-report` into one zip file:

```bash
celeris bug-report                      # the machine and this installation only
celeris bug-report ROOT                 # also the project's newest failed or stopped jobs (--jobs N, default 5)
celeris bug-report ROOT 12 15 -o report.zip
```

The zip holds `report.md` (what to fill in, the version and kind of installation, the machine as above, the GPU test of
`celeris doctor` - `--no-gpu-test` leaves it out -, the environment variables whose names start with CELERIS, CUDA,
HIP, ROCR, HSA, ZE, SYCL or PYTORCH, and OMP_NUM_THREADS, and the project's size), `packages.txt` (every installed Python package and its version), the
end of the installer's `install.log` for an installation made by the installer, and for each job its report, the last
4 MB of its run log and process log, its settings and its summary. Every file is scrubbed by the rules above, and
setting or summary values that name a file keep only the file's extension. Nothing is sent: the files should be read,
and the zip attached to the issue. `--print` prints `report.md` instead of writing the zip.
