# Job inputs

> For developers: this page describes the implementation. Users find the job's description in the guides and the wiki.

How a job says what it takes from other jobs, and how a reference to a job becomes the particles, poses and maps a
job runs on. Code: `jobspec.Input` (the declaration), `jobinputs.py` (what jobs hold, the resolver, the dashboard's
cards, prefill and next-step suggestions), `jobs.new_job` (applies it), `web/inputs.js` (the chooser).

## Why

The particles a user means are usually "these particles, aligned as in my latest refinement": the alignments belong to
the particles. A particles input therefore takes any job holding images or poses and keeps the two together, so a
refinement cannot lose its alignments by a forgotten second input.

## What a job holds

Every job type declares what its result holds for other jobs (`JobSpec.holds`; defaults in `jobinputs.HOLDS`):

| holds | job types |
|---|---|
| images (particle images) | Extract, Polish, CtfRefine, Subtract, SubParticles, Select |
| poses (3D orientations, shifts, half sets per particle) | Refine3D, LocalRefine, HeteroRefine, Class3D, InitialModel, ModeMaps, SymExpand, Subtract, SubParticles (one pose per sub-particle), Reconstruct (the poses it used, with its half sets), TemplateMatch (its picks' poses), ImportParticles (if it imported poses); a Select of a classification with poses; a Polish with `warp` (the poses in its own table, refined by `joint_rounds`: Reconstruct's poses input takes it) |
| map | Refine3D, LocalRefine, HeteroRefine, Class3D, InitialModel, ModeMaps, Reconstruct, SubParticles (its localized reconstruction, when it made one), Sharpen, DensityModify, VolumeTools, MultiBody, TemplateMatch (its template), ImportMap, HelicalSearch, HelicalSymmetry (when it searched a map), ModelMap, TomoRefine3D, TomoReconstructParticle |
| halves (two unfiltered half maps) | the refinements and classifications, InitialModel, Reconstruct, Sharpen (its refinement's), DensityModify, MultiBody, TomoRefine3D, TomoReconstructParticle; VolumeTools / ImportMap / SubParticles when they have them |
| classes (several maps / a class per particle) | HeteroRefine, Class3D, ModeMaps; InitialModel with several models |
| mask | MaskCreate; ImportMap when given one; every job that wrote the mask it used (`jobinputs.MASK_WRITERS`: Refine3D, LocalRefine, HeteroRefine, Class3D, InitialModel, Reconstruct, MultiBody, Sharpen, DensityModify, TomoRefine3D, TomoReconstructParticle, SubParticles) |

`jobinputs.OPTIONAL_HOLDS` lists what only some jobs of a type hold (VolumeTools half maps, ImportMap half maps and
mask, the MASK_WRITERS' masks, a SubParticles job's map, half maps and mask: with `reconstruct`): `holds(project, job)` decides by the files of a finished job, the settings of an unfinished one. The map
inputs' job types are not listed anywhere: a new type that holds a map is a reference, template, mask source, ...
everywhere (`tests/test_map_inputs.py` checks every map input of the registry against every map holder).

A new job type (TemplateMatch, DensityModify, ...) declares `holds=` in its JobSpec and is then accepted by every
input of a matching kind - no list of types to edit elsewhere. `JobSpec.particles_from` names the parameter its
particles come from (default `particles`; InitialModel `class2d`, ModeMaps `modes3d`).

## Input kinds

`Input(name, types=(), kind=..., many=False, setting=False, exclude=(), require=(), exact=False, classes=None,
special=(), min_count=None, max_count=None, allow_repeats=False)`:

- **particles**: particles *with their alignments*. Accepts every job holding images or poses (plus `types`, less
  `exclude`). `require=("poses", "map")` narrows it to refinements (CtfRefine, Polish); `also` adds types whose refinement
  behind them is used (CtfRefine: another CtfRefine, Polish or a Select, `jobinputs.refinement_behind`; `input_job` keeps
  what was chosen).
- **poses**: an override - other poses than the particles job's own. Empty means "the particles job's poses";
  `"none"` means no poses (Refine3D then searches from the reference map).
- **map**: any job holding a map; `"job:class"` names one class map of a job with classes (into the consumer's
  `reference_class` / `<input>_class` / `cls`). `require=("halves",)`: only jobs with two half maps (Sharpen,
  DensityModify; both also `exclude` DensityModify: its modified halves are not independent). The one exception is
  VolumeTools `locals` (`exact`: the focused maps of a composite need their masks).
- **mask**: any job that holds a mask itself (`KIND_ONLY`: an ImportMap given no mask is not offered), MaskCreate jobs and
  the `MASK_WRITERS` that wrote the mask they used (a refinement's solvent mask as Modes3D's or LocalRefine's mask).
- **tilts**: any job holding a tilt series (TomoImport, TomoMotionCtf, TomoAlign and the corrected series of
  TomoCtfRefine / TomoPolish): TomoReconstruct's `tilts`.
- **job**: exactly the types listed (picks, micrographs, a classification for Select, ...). With `any_particles=True`
  a job input also takes every job holding particle images or poses, as a particles input does (`fill` adds every such
  type except those holding picks: a TemplateMatch's picks are extracted first), and `input_refusal` checks it as a
  particles input; the job chosen is stored as itself, not resolved to its images and poses jobs. InitialModel's
  `class2d` is one: an ab initio map reads the input job's own particles (a refinement of one class holds only that
  class; "job:class" of a job with 3D classes is that class, in the setting `classes`), uses its 2D classes when it has
  them and never its poses. A queued ParticleSets may be the input (its rows are read when the job runs).

### What InitialModel refuses

An ab initio map needs each particle once, as one image in one half set. InitialModel therefore refuses an input whose
IMAGES are copies of one particle: anything whose images come from a symmetry-expanded Subtract (its own `sym_expand`,
or subtracted per copy at expanded poses: a particle with more than one subtracted image) or from SubParticles
(`jobinputs._check_one_image`, with what to choose instead: the particles these copies came from). A Subtract that
holds one copy of each particle (at the poses of one class of an expanded classification) is taken. A Subtract still
to run is judged by what it is made of (copies of its poses' job: its rows, or a Select's `copies.npz`, with a
particle more than once), and again when the InitialModel starts. Rows that are symmetry copies of poses of one image are taken: a SymExpand, a refinement
or classification of its copies (or one class of it), a Select of them - the ab initio reads each particle's one image
once (`particle_source`, by uid). A class of a 3D classification that has not finished is refused too, at make and when
a queued InitialModel's classes are edited: which particles the class holds is known only then (`jobinputs.check_made`,
`pending_class`). A whole job still to run may be the input: its rows are read when the InitialModel runs, which records
every uid it was given (`input_uids.npy`); a Refine3D / HeteroRefine queued on the InitialModel before that is bound to
the images job behind it with `search_new` on (with or without a cap: one may be set by editing the queued model;
not for a whole Class2D made on the images job, which holds every particle of it: as on the images job itself, the
refinement takes what the model used), and when it runs only the particles the model was given join
(`jobinputs.model_input_scope`), never the rest of that images job. The form ticks Particles without poses search for
such a model (`resolve_text`), as apply does for a job made without the setting. That limit applies only to a model
that ran from particles on this version (summary `input_record`) and was given a subset of its images job (a capped
draw, or an input other than the images job - a whole Class2D of the images job with no classes chosen counts as the
images job itself); a model from 2D classes and an uncapped model on the images job itself (or on such a Class2D) set
none: every particle of the images job without a pose joins, the later particles of a growing extraction included.
The limit is the model's whole input, not its table: particles the model left out (its own duplicate removal, a
micrograph made again) join a refinement with `search_new` as particles without a pose, searching all orientations
first, unless the refinement's duplicate removal drops them; a refinement made after the model ran, with `search_new`
off, refines the model's table only. The run log says how many particles the limit left out.

Class references are checked where they are parsed (`parse_ref`: "job:0", a class that is no whole number from 1, a
label with other characters), class numbers must be whole numbers (stored as numbers), every member of a join is
checked as it would be alone, and `check_job` shares InitialModel's start checks with make (`jobs_initial.check_start`:
start classes or start_check without 2D classes, fewer than three populated 2D classes). Changing a queued
InitialModel's input or classes moves the particles of a refinement queued on it (its drawn Select, or the set its
input gave) to the new input's (`scheduler._implicit_particles`). A particle job chosen by hand that is the one the
InitialModel would give (its input's Select, or the images job behind it) cannot be told from the one it gave: it
follows the change too, and with the images job behind a model and `search_new` only the model's particles join
(`model_input_scope`).

## Resolving particles

`jobinputs.resolve_particles(project, ref)` -> `images`, `poses`, `classes`:

| chosen | images | poses |
|---|---|---|
| Extract / Select of 2D classes / ParticleSets without poses | itself | the nearest job with 3D poses its particles came from (below), else none |
| Select of 3D classes | itself | the classification it selects from |
| Polish / CtfRefine | itself | the refinement it was made from (`refine`; a Polish with `warp` given as Reconstruct's poses: its own) |
| Subtract, SubParticles | itself | itself (its poses are relative to its own boxes) |
| Refine3D, LocalRefine, HeteroRefine, Class3D, SymExpand | its particles input, followed to an image job | itself |
| InitialModel / ModeMaps | the particles of its input (a Class2D, any particle or alignment job) / of its Modes3D | itself |
| ImportParticles | its Extract job | itself, if it imported 3D poses |
| "25:2" | as job 25 | job 25, only class 2 (settings `classes` / `cls`) |

`jobinputs.apply` (inside `jobs.new_job`) writes this into what `make()` takes: `particles` = the images job,
`poses` = the alignment job unless the user gave one, a class into `classes` (and `reference_class` when the reference
defaults to that job), `cls` for CtfRefine / Polish / MaskCreate / Sharpen. The stored parameters are
particles = an image job and poses = an alignment job. Starting shifts stay right for any pair of extractions (`_posed_particles` compares aligned
centres), so poses from a refinement of a binned extraction start a refinement of a re-extraction at full box.

### 3D poses found upstream

3D poses belong to a particle by its uid, and every job that reads them joins them to its particles by uid and takes
each starting shift from the two box centres. A job that only chooses particles, classifies them in 2D or cuts the
same particles again therefore leaves them valid, and `jobinputs.poses_lineage` (behind `poses_of`) walks upstream
through such jobs to the nearest job with 3D poses. The 2D poses of a Class2D job never stand in for 3D poses.

| job on the way | 3D poses |
|---|---|
| alignment job (Refine3D, LocalRefine, Class3D, HeteroRefine, InitialModel, Reconstruct, TemplateMatch, SymExpand, Subtract, SubParticles) | its own; the walk ends |
| ImportParticles | its own when imported with 3D poses, else none |
| Polish / CtfRefine | the refinement they were made from |
| Select | its source's when the source has them, else passed through to the source |
| ParticleSets | the poses it kept; else passed through when every input leads to the same poses job, none when they differ |
| Class2D | passed through: the alignment job chosen as its particles (`poses_from`), then its particles job |
| Extract | passed through (uids kept, the shift from the two centres): the alignment it was re-centred on (`recenter`), then its selection (`select`), then its picks when they are a TemplateMatch job's |
| Extract written by a join or an import, tomography particles, other jobs | none; the walk stops |

So TemplateMatch -> Extract -> Class2D -> Select -> Reconstruct runs at the template-matching poses of the selected
particles, and Refine3D -> Class2D -> Select -> Reconstruct at the refinement's. `holds` is unchanged: such a Select
holds images, not poses, and is refused as a poses input. Poses found this way are a default start only: the form's
newest alignment of the same particles comes first, the poses input given wins, and `apply` leaves them out when a
start map was given - a `reference` job, HeteroRefine's `references`, a `reference_map` file
(`jobinputs.start_maps`) - that is not in the frame of those poses. Frames are compared by identity
(`celeris/mapframe.py`): every job that writes a map or poses records a frame id per class and per map file in
`frames.json` when it has run, and a job that keeps its input's coordinates (a reconstruction, a sharpened, filtered
or resampled map, a 3D classification at given poses, the template of a template-matching job) carries the id of its
input, while a job that sets or changes the coordinates (ab initio models, an imported map, a mirrored or shifted
map, a refinement that turned or moved its start into the frame of its symmetry or relaxed its symmetry onto one
axis, a helical refinement that put its start on the helical axis, a reconstruction of a re-centred subtraction's images, a HeteroRefine that searched every
orientation against each reference) has an id of its own. A job whose classes are in different frames (independently
built ab initio models, HeteroRefine classes searched against references in different frames) is never pooled into
one map. A map file outside the project's job folders, a file its job's record does not name, or a file of a job
that has not finished has no known frame, so poses found upstream are not taken with it; naming them in the poses
input takes them with such a map. Poses found upstream are never taken with a start map whose frame is known to be
another, named or not. A job made on frames and tables of jobs still to run checks them again when it runs: when its
start map turned out to be in another frame, or fewer than 90 % of its particles have poses, it stops and says so
(make it again; for a coverage under 90 %, name the poses input). When the default poses are in
another frame than the start map, the next poses job upstream that is in its frame is taken. Where several poses
jobs are found upstream, the nearest one that has a pose for every particle is taken; one that has poses for fewer
than 90 % of the particles is not a default (the job is made without poses, and the refusal names the count), and
with partial coverage the card and the run log state how many particles have poses and that the others are left
out. A join of particle sets records poses found upstream of all its inputs as `poses_inherited_from`, not as its
own `poses`. A job that runs at such poses says so in its log and in its summary (`poses_upstream`). The form's card and note name the way ("3D poses from TemplateMatch 088 via
Class2D 092"). With no 3D poses anywhere upstream the job is refused, naming the poses input.

A consumer without a classes setting (Class2D, MapScore, Subtract, LocalRefine, HeteroRefine particles) refuses
"job:class": make a Select job of that class (the classification's gallery). CtfRefine and Polish take Refine3D,
LocalRefine, Reconstruct, a class of HeteroRefine / Class3D / multi-model InitialModel (`cls`), InitialModel; they read
`jobs.refinement_poses` and the half maps through `subtract._refinement_halves` (LocalRefine: FSC over its local box).
Polish refuses a refinement of subtracted particles (it cuts whole particles from the movies again); on a refinement
of symmetry-expanded rows both use each particle's best-fitting copy.

## Several jobs as one input

A particles input of one job (`jobinputs.joinable`: kind particles, not `many`, not `require=("poses", ...)` -
CtfRefine / Polish need one refinement's half maps; and InitialModel's `class2d`, `JOIN_JOB_INPUTS`) also takes a list
of particle jobs: `["12", "15"]` from the form, `particles=[12, 15]` in the Python API, a list in MCP `new_job`.
`jobs.new_job` joins them first (`jobinputs.make_join`, before `apply`), so every front end goes through it:

- `plan_join` checks the list and refuses with what to do instead: a job that has not finished, a 2D classification
  itself (join selections of its classes), different box or pixel size (`_geometry` of each job, the card's numbers).
  A join's poses follow the ParticleSets rule: the job all of them take their poses from, else none.
- The join is a ParticleSets job (`particles` = the list, every other setting at its default; label `join_012_015`,
  params `joined_for` = the type it was made for) made and **run at once** (a light CPU job, seconds): what a
  ParticleSets job holds - its poses above all - is known only when it has run (`AFTER_RUN`), and a job queued on one
  before that would have been made without its poses. Running it first lets the requested job be made on it as on
  any finished particle job (`apply`: images = the ParticleSets job, poses = the job it kept). Several extractions give
  its own Extract (`write` not needed: images read in place). A finished ParticleSets job with the same list and
  default settings is reused.
- InitialModel given finished selections of one 2D classification (start auto / classes) takes that Class2D job with
  the union of their classes (`classes`), as a single selection does; a typed `classes` that differs is refused.
- If the requested job cannot be made afterwards (`check_made`, its make()), `undo_join` moves the ParticleSets job
  and the extraction it made to Trash.

The form (`web/inputs.js`): each input of such a type carries `join` (`jobspec.describe_input`). In the chooser a
plain click still chooses one job; *join* ticks (or Ctrl- / Shift-click, and any click once one is ticked) collect
several, the job chosen before first. Cards that cannot be joined with the first one ticked are greyed with the
reason (`joinWhy`: not finished, a 2D classification, another box or pixel size); the footer shows the server's line
for the ticked set (`/api/project/resolve` with a list: `resolve_text` -> `plan_join`: the union counted by uid, the
overlap, box, pixel size, poses; `__join` per input). The hidden field holds "12, 15" and the input shows one line
per job plus that line, red when the join cannot be made; `__pose_classes` is false (class settings of one input
hidden and cleared), and the class field of a single reference (`cls`, `reference_class`) is sent as 0. Presets and
paste never carry inputs, so a join is never pasted. `prefill` leaves a join as given. Tests: `tests/test_join_inputs.py`.

### One job per reference instead of a join (`each`)

The same list can instead make one job per reference (`jobeach.py`): `/api/project/new {each: true}` (answer `jobs`:
the names, `job`: the first), `api.Project.run_each`, MCP `new_job(each=True)`, the form's switch on the joined input
(*Join into one job* / *One job per class*, `data-each` on the hidden field, `eachValue`) and a 3D classification
gallery's *Refine each class…* (the Refine3D form with the ticked classes and the switch on; shown when
`gallery._refine_takes`: `input_refusal` of Refine3D's particles input accepts the classification).

- `each_input`: exactly one non-`many` input given two or more references, and it must be `joinable`; at most
  `MAX_EACH` (32) references.
- `plan`: every job checked by `jobs.check_job` on its own reference (`{**inputs, name: ref}`), so each is the job
  made alone from it (`apply`: a class's particles, poses, class map). Labels name the source: `c033_k1` (class), `s057_2`
  (subset of a split ParticleSets), `of040` (whole job), after the label given. One refused -> none made.
- `queue_each`, under `scheduler.HOLD`: every job made by `queue_job(queue=False, made=...)` (params and lane written,
  not queued: the new row stays running by this process, which no queue in any process starts), then all queued
  (`queue_made`), as `clearing.run_again`. A failure takes the made jobs back (`_take_back`: a not-queued row cancelled
  only while it is still that row, `_run`; a queued one by `delete_job`'s one-statement dequeue). HOLD only stops this
  process's queue pass: a dashboard in another process may start a job once it is queued, and a job that cannot be
  taken back is named in the error ("could not be taken back"), never reported as "no job was made".
- `/api/project/resolve {each: true}` -> `jobeach.resolve`: the form's line for each job checked (`__each`), no join
  planned or described; `joinWhy(c, base, each)` does not grey cards for box / pixel size then. A request_id retried
  after a dashboard restart answers every job carrying it (not deleted) as `jobs`. Tests: `tests/test_job_each.py`.

## Reading a map

`jobinputs.map_paths(job, cls, project)` knows every map holder's files (best first: the map before masking where
there is one, `classNN_` per class, a Sharpen job's sharpened map with its refinement's half maps, DensityModify /
ImportMap / VolumeTools / TemplateMatch `map.mrc`, MultiBody's composite): map, masked (what the viewer shows), half1,
half2, mask. `voltools.job_maps(project, "job[:class]")` reads them (half maps on another grid resampled to the map's;
resolution and symmetry from the summary); `jobs._reference_map` is the refinements' / Class3D / HeteroRefine /
LocalRefine / TemplateMatch / MapScore reader, `masking._source_maps` MaskCreate's, `sharpen.sharpen_maps` Sharpen's.
Every consumer resamples to its own grid (`jobs.map_to_box`: voltools.resample's exact Fourier crop / pad, padding with
the edge value first where no box size reaches the pixel size; the jobs that work on the map's own grid - MaskCreate,
Sharpen, DensityModify, ModelValidate, VolumeTools - keep its pixel size).

Masks go onto a grid through `jobs.load_mask` (`jobs.mask_to_box`): the file is read as a map is (axis order, voxels
that are not cubes resampled to cubes), resampled by the same Fourier crop / pad, and set to 0 beyond its own box (a
mask in a box that is not a cube is padded with 0, not with its edge value as a map is: a slab mask stays a slab). A
job's mask (MaskCreate, a refinement's, a file in jobs/) goes centre on centre, as maps do. A file from outside the
project's jobs is placed against the map the grid follows (`like`: the reference_map file, the reference, poses or
half-map job, or the map file; a class of a job with classes, "job:class", is that class's map; a HeteroRefine reference
given as a job with classes and no class starts from class 1, and its mask is placed against class 1) by
`jobs.mask_shift`. A mask origin of 0 is unset (many programs write none): centre on centre whatever the map's origin,
read in its own frame (for a file from outside, the consensus frame). One exception decides the frame from the box: a
mask without an origin in a region-frame map's own box and pixel size, when the consensus map of that frame has another
box or pixel size, was cut on the region map and is in the region's frame (`jobs_refine3d.region_box_mask`; the centred origin of
the mask's own box, below, counts as no origin here too); with the consensus map on the same grid it cannot be told from
a consensus mask and is read in the consensus frame. A mask with an origin is placed by its coordinates in A against the
map's, also against a map without an origin and on the map's own grid (a same-size mask whose header says +8 A lands 8 A
along), so a mask cut out of a larger box or moved in another program lands where it was made, and the placed mask is
then in that map's frame (a mask exported on a region-frame map's grid is not moved again). The one origin not read as a
move against a map without an origin is the centred origin of the mask's own box (-n / 2 x the pixel size on every axis,
`jobs.centred_origin`), which some programs write for a box about its centre: centre on centre. A job's mask (MaskCreate
keeps its map's origin) goes by coordinates only against a map that carries an origin too: refinements write their maps
at origin 0, so a job's mask stays centre on centre on them, and a MaskCreate mask made on an imported crop goes to the
crop's place in the full imported map. Re-centred jobs (a re-centring Subtract's images) place a given mask once,
against the map their start came from, about the region's centre; a start map made in a region's frame (its job records
the frame) already holds its region at the box centre and is cut about this region's centre less its own
(`RecentredFrame.map` frame), so map and mask stay together. A Class3D given a reference apart from its poses places its
focus mask against that reference (its class: `reference_class`, else class 1), as Refine3D does. A mask is refused
there when the region's box keeps less than 1 % of every mask piece it reaches (connected parts of the mask;
`subtract.MASK_MIN_SHARE`, `subtract.crop_share`) or reaches none: a small piece kept whole beside a large one elsewhere
passes. Symmetry copies made by Class3D `sym_expand` in a region's frame each get their own shift t + (A S_k c)_xy.
Without poses, a Refine3D's given mask is read into the frame of its start map (a region-frame reference's: the poses
are found against it as stored), and the job records that frame; a HeteroRefine's solvent mask goes into the
frame of its poses' maps, or without poses of the map its first class starts from (`jobs_hetero.hetero_mask_frame`).

Refused (region frames do not chain, and a turned map does not go with unturned poses):

- A re-centring Subtract whose map (the whole particle's, `jobs.whole_map_job` of its poses) is itself in a re-centred
  region's frame - a region of a region (`subtract.nested_region_refusal`): when it is made, when it runs (a map job
  queued at make time) and in every job working in the frame of such a Subtract made before. Instead: Subtract with
  revert on (particles and poses = that refinement) carries its poses back to the original particles; subtract at the
  revert's poses with the smaller region's mask (a mask made on the region map is moved to the consensus frame).
- A Refine3D or Class3D at a re-centring Subtract's poses (`subtract.recentred_frame`) whose reference is in a region's
  frame and was turned into a symmetry frame by its refinement (summary `symmetry_frame` or the `sym_relax` frame,
  more than 0.5 deg; `subtract.turned_reference_refusal`), at the run's start: the Subtract's poses describe the map
  before the turn. Instead: refine at that refinement's own poses, or start from a map that was not turned.

The trade-off of origin 0 = unset: a mask written without an origin for a larger volume that the map was cropped out
of off its centre (a 32^3 crop at voxel (8, 16, 16) of a 64^3 volume whose mask has origin 0) goes centre on centre,
8 A off along x, because it cannot be told from a mask whose program writes no origin. The job's log and ImportMap's
warnings say when an outside mask without an origin is placed in another box than the map's. Give such a mask its
origin (the volume's, written by the program that cut the map), or make it with MaskCreate on the cropped map
(ImportMap the crop, then MaskCreate on that job). A mask made on the map's own grid comes out bit for bit as before
(tests/test_mask_on_grid.py). ImportMap places its `mask` the same way onto the imported map's grid.

Region frames (`frames.py`): a Refine3D / Class3D at a re-centring Subtract's poses, and Modes3D / ModeMaps there,
work with the region at their box centre. Such a job records summary `frame` (centre_a from the
consensus box centre, world_centre_a in the consensus map file's coordinates, its header origin included) and writes
every map with the header origin that puts it on the consensus map (`frames.stamp`; Sharpen / MaskCreate /
DensityModify on such a map follow it: `frames.after_run` in scheduler.run_job). A refinement continued at such poses,
and a LocalRefine of it, are in the same frame (`frame_of` follows the poses / map input). Masks are read into the frame
of the maps they go with (`jobs.load_mask(frame=)`: consensus-frame jobs - LocalRefine, Subtract, Refine3D, Class3D,
Modes3D, MultiBody, Sharpen, DensityModify - and RecentredFrame.mask), so a mask made on a region-frame map lands on
the region: in a simulation of beta-galactosidase, a sphere on the region map read on the consensus grid overlaps the region's own
mask with dice 0.909 (0.136 read as stored, before); region maps opened at their origins correlate 0.976 - 0.998 with
the consensus map over the region (tests/test_subtract.py).

## The map catalog

`mapcatalog.py`: table `maps` in project.db, one row per volume file of every finished job (job_id, cls, kind - map /
masked / half1 / half2 / sharpened / mask / local_resolution / composite / imported / other -, file, path, box, apix,
resolution_a, sym, bytes, created, main = the file a reference to the job loads); `maps_indexed` keeps each job's
catalog `updated` at its last read. `Project.set_status` indexes a job when it finishes (other statuses: its rows go),
`Project()` and `Project.maps()` run `sync` (jobs finished / changed since - a project from before the catalog, a job
ingested from a cluster -, jobs no longer finished or deleted), `delete_job` drops them. Headers only, one open per
file: beta-gal bench copy (98 finished jobs, 367 map files, 33 GB) backfilled in 3.3 s on its linked disk, 2 ms when
up to date.

## Defaults: the newest alignments

When a New job form opens, `jobinputs.prefill` fills each particles input: the job the form was opened from when it
holds poses; else the newest finished refinement (Refine3D, LocalRefine, HeteroRefine, Class3D, ModeMaps; then
InitialModel) of the same particle family (the same picks: every extraction of them shares the uids). If that
refinement worked on these particles or a subset of them, it is the particles input; otherwise (e.g. a re-extraction)
the particles stay and the refinement becomes the poses input. A classification gives its best class (best resolution
among classes with >= 10 % of the particles) where one class can be taken. Refinements of subtracted particles or of
expanded poses are taken only when nothing else exists. Each particles input shows one line:
"4,317 particles · images of CtfRefine 041 · poses from Refine3D 094 (2.95 Å)" (`jobinputs.resolve_text`, particles
with poses counted from the tables).

## The chooser (dashboard)

Particles and map inputs are chosen from cards (`/api/project/candidates`): the job, its resolution, particles,
poses and from which job, symmetry, box, pixel size, age; for jobs with a map a snapshot (`/api/project/snapshot`,
`gallery.map_snapshot`: the surface at the 3D viewer's default level from the front and tilted, on the dark panel
colour), loaded lazily and cached in the map job's own data folder (`data/NNN/snapshots/`; in memory if that folder
cannot be written); `/api/project/mapinfo` adds the file and whether a mask is there. A job with classes opens into
class cards. Inputs with `many` keep a tray: maps added stay while other jobs' cards (and classes) are opened, then
Done. Poses and plain job inputs stay selects, pruned to the same candidates (`inputs.js pruneSelects`). Mask inputs are chosen from cards too (`/api/project/masksnapshot`: the mask's picture), with
**Make one…**. Mask settings (a keyword, a job number or a path) keep their field with **Make one…** and **Browse…** and add
**Choose…**: every mask of the project as cards (`/api/project/masks`, `mapcatalog.masks`: the job number when its
mask.mrc is the file, else the file's path - a class's mask), the chosen one shown under the field. A map input's chooser also has **All map files** (`/api/project/maps`: the map
catalog, filters by kind, resolution and the search box over job and file; a file that is its job's map chooses the
job, any other - a half map, a refinement's sharpened map - is imported first) and **Own map file…** (a path, or
Browse on the server; optional half maps, mask, link instead of copy). Both make an ImportMap job through
`/api/project/importmap` (queued, a light job: it runs at once; the same file and settings again give the same job), so
every map a job starts from is a job of the project and in its catalog.

Atomic-model settings (`model` of FitModel, RefineModel, ModelValidate, ModelMap, ModelMorph: a PDB / AlphaFold id or a
.pdb / .cif path) keep their field with **Browse…**, **Upload…** and *from sample*, and add **Choose…**
(`inputs.js modelChoosers`): every model of the project in a table (`/api/project/models`, `modelcatalog.records`: the
models finished jobs hold - `type_holds` "model", `modelval.model_file` - with atoms, chains, CC_mask and Q; the files in
models/ - downloads by `model_source`, uploads; files and ids earlier jobs' `model` / `edits` settings named that still
exist), one row per real file, newest first by the job that made or last used it, with who used it; a PDB id, Browse…
and Upload… in its footer. The setting gets the entry's `value` (a download's id, a project-relative path, or the
absolute path outside the project); on a form with a `model_job` input a job's model is chosen as that input (the fit's
mirrored map comes with it) and any other model empties that input. The chosen model is a card under the field; an
empty field lists the newest five, one click each - nothing is filled in by itself. The list is read from the catalog,
the model jobs' summaries and a stat per file, kept until a job or models/ changes (at most 30 s).

## Connection audit

One rule decides whether an input takes a job, in the chooser and at make: `jobinputs.input_refusal(project, spec,
input, job)` returns why not, in words, or None. `candidates()` lists only jobs it accepts (the cards, and the selects
through `pruneSelects`), `apply()` and `_many_ref` raise its reason, and `suggest_next` leaves out a proposal its own
inputs would refuse. In order:

1. tomography vs single particles (`tomo_class2d.refusal`);
2. connections left out on purpose with their reason: `REFUSED[(consumer, producer type)]` (TemplateMatch, SubParticles,
   StatePathway, VolumeTools, ModeMaps for CtfRefine / Polish / Sieve: no half maps of these particles
   behind them; SymExpand where copies sharing an image would break the job; ...) and `REFUSED_POSES[consumer]` for poses
   inputs that need the map and half maps the poses go with (Subtract, SymExpand, MultiBody: `jobs.REFINEMENT_JOBS` -
   Refine3D, LocalRefine, HeteroRefine, Class3D, InitialModel, Reconstruct, Sieve);
3. state the type does not say (`STATE_CHECKS[(consumer, input)]`): traced filaments, filament segments, a ModeMaps
   that is not clusters, a 2D source, classes, re-centring alignments;
4. a type outside the input's types: a selection given as poses ("choose it as the particles"), subtomogram particles
   given to a single-particle 3D job (`TOMO_PORT`: valid, not supported - Modes3D and the jobs after it
   work on one image and one pose per particle; tilt stacks have several tilt images per particle with their own
   rotations and premultiplied CTF x dose weights, `tomo_refine.TomoSet`: a port, not an adapter), else what the input
   takes against what the job holds (`HOLD_WORDS`, `KIND_WORDS`), and an exact input's `why`;
5. what this job holds against the input's kind and `require` (`holds()`, so per-job holdings count: an ImportMap
   without a mask, a VolumeTools job that moved no poses, a SubParticles job made without its reconstruction); `_lacks`
   says why and what to choose instead;
6. a particles input: images it can reach (`images_of`), poses its job's poses input takes, TemplateMatch picks (extract
   them first).

Models built independently are never pooled: an InitialModel with n_models > 1 and seeds "independent" (no relaxed
symmetry) gives every model its own frame and hand (`abinitio` never aligns them to each other). `apply` refuses poses
of more than one of its models (or of a SymExpand of it) for every job that puts its particles into one model
(`separate_frames`, `pooled_models`; not `KEEPS_CLASSES`: HeteroRefine, Subtract, SymExpand, ExportParticles,
ParticleSets, Select; HeteroRefine only with its first-iteration global search, which every non-helical HeteroRefine
runs - helical classes with `global_search` off keep each particle's pose for every reference), `jobs._posed_particles` refuses the same at run time (for jobs made without that check), the chooser's card
carries `need_class` (inputs.js opens its class cards, or says to make a Select of the class) and `suggest_next`
proposes the best model's class. Measured on beta-gal (3,968 particles, two models of 3,187 / 781): the whole job's
Reconstruct read 5.17 Å, as model 1 alone, while its map was model 1 x 0.83 (masked cc 0.92) with model 2's particles
smeared in - nothing in the FSC showed it (tests/test_independent_models.py).

The result is drawn as a page, [job connections](job-connections.html) (`/docs/job-connections` in the dashboard,
`celeris/jobconnections.py`): a matrix of every input against every producer with each refusal and its verdict, and a
flow graph of the accepted connections. `scripts/job_connections_diagram.py` makes its data
(`celeris/web/jobconnections.json`, the site's `docs/job-connections.html`) from the audit's table; run it after every
regeneration of the table (`tests/test_job_connections_page.py` fails until then). Refused cells whose producer holds
what the input reads carry a verdict and its reason in the script's `RULINGS`; `--out DIR` also writes the gap list.

`scripts/job_connections_audit.py` checks it on `tests/fidelity_project.build_all` (one finished job of every
registered type, with variants: a Select of 3D classes, a two-model InitialModel, an imported Extract, a SubParticles
without reconstruction, a VolumeTools that moved poses, an ImportMap without halves or mask): every producer in every
input of every type, as listed (`candidates`), made (`jobs.new_job`, with the class cards' first class or the other
inputs where the chooser would need them), read (the made job's images / poses / map / mask are the producer's), and
proposed by `suggest_next`. Verdicts: ok, refused (not expected from what the job holds), refused-reason (on purpose,
reason given), needs-setting (refused for a setting the user gives), listed-refused, made-unlisted, wrong, crash.
Holes: (i) expected but refused, (ii) accepted without holding the kind, (iii) a terse or type-list refusal, (iv) the
chooser and make disagree, wrong, crash. Output tests/data/job-connections.csv (one row per cell; `--md FILE` also
writes a readable report: counts, holes, accepted producers per input, proposals that cannot be made);
`tests/test_job_connections.py` (CI cpu list) fails when a verdict changes, a type is missing from the table or a hole
appears - after a deliberate change, run the script and commit the table.

## Next steps

`jobinputs.suggest_next(project, job)` (`/api/project/suggest`) proposes the next jobs from the state of the data, each
with its inputs and one plain line: after Extract Class2D (a warning when the extraction warned; Refine3D when a
refinement of the same picks exists), after Class2D Select, after a Select of 2D classes (`selection_origin`: its
source through Selects of Selects) Class2D, Extract (its picks with `recenter` = the Class2D, `select` = the Select:
only the selected particles, re-centred, at another box or pixel size), InitialModel, then Refine3D (from the newest
poses of the family, or a map) and DeepPick; after a Select of 3D classes Refine3D / Class3D; after Refine3D
CtfRefine below 4 Å, Polish (not after a polishing), LocalRefine / Subtract when a mask of it exists (else
MaskCreate), Sharpen when missing, SubParticles when it was refined with symmetry, Class3D / HeteroRefine; after a classification Select and Refine3D of its best
class; after Pick Extract and ReviewPicks. Steps that only depend on the job's type (this job as one input of the
next type: Curate, ReviewPicks, SymExpand, Subtract, SubParticles, DensityModify, Modes3D, the tomography route) are the table
`jobrules.FOLLOW`; ExportParticles is the last suggestion of the particle jobs in `EXPORT_AFTER`, never the only
one. The rejected half of a 2D selection (`rejected_of`) has none, and the home page's "Suggested next" skips it. The
job page's Next button is the first, the others in its menu; the home page shows them as cards.
