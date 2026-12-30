# ModelMorph: an atomic model along a motion

## In plain words

Proteins move, and some analyses produce a short film of such a movement as a series of maps. But the film shows only
soft shapes. It does not say which part turns, around which hinge, or by how much.

This step puts an atomic model into the first frame and lets it follow the film, frame by frame, like a jointed wooden
figure following a flip-book. Larger parts move as a whole, so that noise in one frame cannot bend them. In the end
you can read off which parts moved, how far they turned and where the hinges are.

## The problem

A mode of variation ([[modes3d]]) is a difference map, usually at 6 to 12 Å. It says *that* density moves and roughly
where, but reading "domain 5 turns 8° about an axis through residue 736" from a sequence of blobs is guesswork. An
atomic model fitted into the consensus map knows the chain, the domains and the hinges; fitted into each frame of the
motion, it turns the blob motion into numbers. **ModelMorph** (*Model along a motion*) takes the frames of a motion (a
series along a mode, the reconstructions in bins along it, or a path drawn through the particles' coordinates in the
volume explorer) and refines your atomic model into each frame, one after the other, each starting from its
neighbour's fit. What comes out is the motion in atomic terms: a multi-model file that plays in ChimeraX with the
maps, how far every residue moves, the rigid bodies of the motion with their rotation angles and screw axes, the hinge
residues, and how well each frame supports the model.

Two things make this hard: the frames are low resolution and noisy, so an unrestrained model follows every bump; and
a domain that turns as a body is a large coordinated move that a local, atom-by-atom refinement makes only slowly.
Flexible fitting of a model into one map is an established technique; here it is done frame by frame along a motion,
with restraints that keep domains whole.

## The idea in simple terms

Think of the frames as the pages of a flip-book drawn in soft pencil, and the model as a jointed wooden figure. On the
first page the figure is posed to match the drawing; on each next page it is moved only as far as the drawing asks,
first by turning its limbs as wholes, then by small adjustments, with springs between neighbouring parts so that a
smudge on the page cannot bend a limb. Reading the figure's poses page by page gives the angles of its joints.

## The model

For each frame the model's coordinates $x$ minimise an energy of three terms:

$$E(x) = E_{\mathrm{geom}}(x) + w_e \sum_{(i,j)} \left(|x_i - x_j| - d_{ij}\right)^2 - w_{\mathrm{map}} \sum_a z_a\, \rho(x_a)$$

- $E_{\mathrm{geom}}$ are the geometry restraints of [[refinemodel]] (bonds, angles, planes, chirality,
  Ramachandran, clashes).
- The elastic network (Tirion 1996; the Cα network of Atilgan et al. 2001, used here as a restraint as in
  real-space refinement with reference-model restraints) ties every pair of residue atoms (C-alpha; P of nucleic
  acids) closer than `elastic_cutoff_a` to a reference distance $d_{ij}$. Where the frame's density is weak a domain
  then moves as a body with its neighbours; a hinge costs only the few pairs across it.
- The map term is the frame's density, z-scored at the atoms and blurred to the working resolution, weighted by
  each atom's atomic number $z_a$ (relative to the mean), as RefineModel's target (after Phenix real-space
  refinement, Afonine et al. 2018).

The frames' resolution $r$ (`resolution_a`; by default the coarsest resolution at which the modes the frames move
along reproduce between half sets, for bins the coarsest bin's FSC resolution, for the states of a pathway the
coarsest state's FSC resolution) sets the blur: the fit runs at $2r$, $1.4r$ and $r$. A series or path moves along a
mode when its coordinate spans more than 0.25 standard deviations over the frames and the mode's change of density
(the span times the mode's standard deviation) is at least 0.2 of the largest mode's; a path through the mean
coordinates of bins also wanders a little along every other mode, and those small excursions do not set $r$. Bins are reconstructions of their own particles, so their FSC resolution is used even when it
is finer than the Modes3D filter; every frame is fitted at the coarsest bin's resolution, so that the fits and the
displacements between frames are compared at one blur (each bin's own resolution is listed in the frames table, and
the summary's `frames_res_source` states which rule set $r$). Bins that ModelMorph queues itself (`frame_kind` bins)
are loaded to the Modes3D filter, as ModeMaps' `max_res_a` 0 does, so their maps stop near it. The map weight is chosen once, on the first frame fitted, by RefineModel's trials (the largest
whole-model weight that keeps bond and angle deviations and the Ramachandran, clash and rotamer statistics at their
targets), then kept for every frame so the frames are comparable. No rotamer search and no B-factor refinement:
side chains are not defined at these resolutions.

**The rigid stage.** Before the flexible fit of each frame, the model's own compact domains are moved as rigid
bodies. They come from spectral clustering of the C-alpha contact graph (Gaussian weights $e^{-(d/6)^2}$ within
10 Å, sequence neighbours tied strongly; Ng-Jordan-Weiss on the first k eigenvectors of the normalised adjacency) at
the granularities in `rigid_bodies` (2, then 4). Each piece $p$ turns about its centre $c_p$ and shifts:

$$y_a = \exp([\omega_p]_{\times})\,(x_a - c_p) + c_p + t_p$$

with the covalent bonds between pieces as soft springs (sd 0.25 Å) instead of stiff restraints, a weak network
(0.1) and the map blurred to $2r$, by L-BFGS. The flexible fit then mends the links. The stage is undone when the fit
at the frame's own resolution got worse (at 8 Å, bodies fitted to the 16 Å map drifted apart). A level that breaks the
model is undone whatever the fit says: one that stretches a bond between bodies by more than 8 Å, or that pushes more
than 2 % of the residues (and at least 5) to within 3 Å of another body's Cα atoms, since the density at the atoms can
rise when bodies pile into the densest part of a coarse map. Why the stage is needed: on simulated frames of
beta-galactosidase (PDB 6CVM) with domain 5 turned at 6 Å, the flexible fit alone recovered less of the turn than the
fit after the rigid stage (`scripts/modelmorph_eval.py maps`).

**The motion analysis** then reads the fitted trajectory, one point per residue per frame. Between the two most
different frames:

- *Rigid bodies* (after DynDom, Hayward and Berendsen 1998): each residue's local rotation (its 10 Å neighbourhood
  superposed by the Kabsch least-squares fit), clustered by k-means for k = 2 .. `max_domains`; the largest k whose
  bodies all hold >= 5 % of the residues (and >= 12) and turn by at least 2° relative to each other. Each residue is
  then reassigned to the body whose rigid motion moves it best, and labels smoothed over space.
- *Screw motion* of each body relative to the largest (that body superposed first): a rotation $R$ with angle
  $\theta$ about unit axis $u$, a translation $\tau = t \cdot u$ along it, and the axis point $p$ solving

$$(I - R)\, p = t - \tau u$$

- *Strain* per residue: the rms deviation of its neighbourhood after that neighbourhood's own best superposition (0
  in a rigid body). Strained residues are those above median + 4 x 1.4826 x MAD (at least 0.5 Å). A *hinge* is a
  strained residue within 6 residues along its chain of a change of body (between runs of >= 8 residues each);
  strain elsewhere is listed as *flexible*; at 6 Å much of it is the fit's own noise (on the simulated
  beta-galactosidase hinge, about 120 such residues against 3 to 7 at the true hinge).

## The algorithm

1. The frames from the `frames` input: a Modes3D job (a series along `mode`, `n_frames` frames over
   ±`series_range` sd), a ModeMaps series or path (mean + $\sum_k z_k s_k u_k$ at each point, modes low-passed to
   where their halves agree), ModeMaps bins (the bins' reconstructions) or a [[statepathway]] job (its states'
   reconstructions in the order of its route; below). Clusters are refused: they have no order.
2. The model: the `model_job`'s (FitModel / RefineModel) or `model` (a PDB id or file), optional `chains`, waters
   removed; shifted from the map it was fitted to into the frames' frame (box centres put on each other), the frames
   mirrored if the fit placed the model in the mirrored map. A `model` file given with a `model_job` keeps its own
   hand; its frame is the consensus map's or the fit's map's, whichever it fits better in the frame nearest the mean.
3. **Placement check and docking** (`dock`). Before anything is fitted, the model's fit to the frame nearest the mean
   is measured: CC_mask at the frames' resolution (about a second, even for a ribosome). With `dock` auto, a model
   under 0.3 there is docked into that frame by [[fitmodel]]'s global search (every orientation on a
   super-Fibonacci grid, FFT over translations, both hands); when the mirrored hand wins, every frame is mirrored (z
   about the centre voxel) so that model and maps agree, and the job says so. `always` docks any model; `off` takes it
   as given. A model still under 0.2 is refused with what to do. After the first frame's fit the check is repeated:
   CC_mask under 0.2, or the model moved as one body by more than twice the resolution (rms), stops the job there.
   This matters because a PDB entry is in its deposition's frame, not the frames': a model that is not placed in
   the map is otherwise dragged through empty density in every frame.
4. The order: the frame nearest the mean (latent point 0, the consensus the model was fitted to) first, then
   outwards in both directions, each frame from its neighbour's fitted model.
5. Per frame, at the blurs $2r$, $1.4r$ and $r$: on the first frame a geometry-only start and the weight trials;
   at the first blur the rigid stage (every level in the first frame, the coarsest alone after it), kept only if it
   helped; then L-BFGS on the full energy (`iters` per blur). The frames after the first start from their neighbour's
   fit, already close, so their flexible fit at $2r$ is left out (the rigid stage at $2r$ stays). The network's
   reference distances are those of this frame's rigid-body fit (`elastic_to` fit), of the input model (start) or of
   the previous frame (previous). The input model's helix and strand backbone hydrogen bonds (N to O at 2.9 Å) are
   kept by a robust restraint of fixed weight (a large change costs a bounded amount); restraints on all of a chain's
   atom pairs within 5 Å exist but are off, because at 8 Å they raised the Cα rmsd and the Ramachandran outliers on a
   simulated hinge. The history records the share of the input's hydrogen
   bonds still under 3.5 Å in each frame.
6. Geometry statistics per frame; with `validate`, CC_mask at the frame's resolution, mean Q-score (Pintilie et al. 2020) and per-residue CC
   ([[modelvalidate]]).
7. The motion analysis (domains found, `chains`, or your residue ranges in `domains`), the files and warnings.

## In the code

One frame after another, each from its neighbour: look for `frame_order`, the blur `levels`, the rigid stage under
`if k == 0 and doms:` with its keep-or-undo test (`gain`), and the flexible `mr.lbfgs`:

{{code celeris.modelmorph.morph}}

The rigid-body stage: rotation vectors scaled by each piece's radius, `matrix_exp` of the skew matrix, soft springs
across piece boundaries:

{{code celeris.modelmorph.rigid_pieces}}

The model's own domains from its contact graph:

{{code celeris.modelmorph.structural_domains}}

Domains of the motion from clustered local rotations, with DynDom's size and angle criteria:

{{code celeris.modelmorph.find_domains}}

A rigid motion as a screw (angle, axis, translation along it, a point on the axis):

{{code celeris.modelmorph.screw}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `model` | (none) | The model: a PDB ID or file; empty: the model input's (a Fit model or Refine model job). |
| `chains` | (all) | The chains used; a large model fits faster with only the chains around the motion. |
| `drop_chains` | (none) | Chains left out (partners the frames do not hold); auto: the chains found absent from the frame nearest the mean after placement. A morph pulls a chain without density into its neighbours'. |
| `dock` | auto | auto: dock the model into the frame nearest the mean when it is not placed there (CC_mask under 0.3), both hands; always; off (use as given; refused when it does not fit). |
| `frame_kind`, `n_bins` | series, 4 | Frames from the input as given (series: a fast preview, not cross-validated) or, on a Modes3D input, bins: a ModeMaps job of `n_bins` bins along `mode` is queued and its reconstructed bin maps are fitted (half maps: the noise floor of *What changes*). |
| `mode`, `n_frames`, `series_range` | 0, 10, 2 | A Modes3D (or series) input: which mode (0: the mode of a one-mode series, else mode 1; a series of several modes without mode 1 is refused until one of its modes is given), and the series made along it (frames over $\pm$ range standard deviations). |
| `resolution_a` | 0 | The frames' resolution, the blur of the map target (Å; 0: from the modes' half-set agreement, or the bins' FSC). |
| `elastic_weight` | 1.0 | The brake: 0 lets the model follow every bump of a noisy frame; larger keeps bodies stiff. On the simulated hinge (15° at 6 Å, frames without noise, started from the unturned model), 0 to 10 recovered 14.8° to 12.8° of the 15° turn: a stiffer network lags (`scripts/modelmorph_eval.py maps`). |
| `elastic_to` | fit | The network's distances: fit (this frame's rigid-body result: bodies keep their shape, interfaces may change), start, or previous. Without a rigid stage, fit is the frame's start, and the history says so (`elastic_reference`). |
| `elastic_cutoff_a` | 10 | Residue pairs closer than this are tied (Å). |
| `map_weight` | 0 | 0: chosen by trials on the first frame, then fixed. |
| `iters` | 200 | L-BFGS iterations per blur and frame. |
| `rigid_bodies` | 2,4 | The rigid stage's granularities, coarse to fine; empty: off. On the simulated 7.5° turn at 6 Å: 2 then 4 bodies gave 5.55°, 2 alone 5.55°, 4 alone 2.53°, no rigid stage 2.52° (`scripts/modelmorph_eval.py maps`). |
| `domains` | auto | The analysis' bodies: auto (from the motion), chains, or residue ranges "A:1-200, A:300-350; A:201-299; B". |
| `max_domains` | 4 | The most bodies the automatic analysis finds. |
| `validate` | on | CC_mask and Q-scores per frame ([[modelvalidate]]). |
| `fit_half` | auto | auto: when every frame has half maps (ModeMaps bins), the model is fitted to half map 1 of every frame and half map 2 is free (`cc_mask_free`, `q_mean_free` per frame; summary `cross_validation`); 1 or 2: that half; full: the full frames. Series and paths are made from the full set: not cross-validated. When the docking search or `drop_chains` auto used the anchor frame's full map, the other half is not free: its scores are `cc_mask_other`, `q_mean_other`, `cross_validation.tested` is false and the frames are labelled "not cross-validated" (as with `validate` off). |
| `truncate` | off | The frames' models written with side chains removed: cb (kept to Cβ) or ca (a Cα trace; frames of 8 to 20 Å carry no side chains). |
| `gpus` | auto | The GPU used. |

## Reading the results

- **The angles are approximate.** On a simulated hinge (beta-galactosidase, PDB 6CVM, domain 5 turned from 0 to 15° in
  11 frames made as maps without noise), the job recovers the turn closely at 4 Å and less closely at 8 Å, and
  finds the hinge residues (`scripts/modelmorph_eval.py maps`); the error grows when the fit starts from the unturned
  model and when noise is added. Through simulated particles and Modes3D (40,000 particles, the hinge turned from 0
  to 15°, 8 Å) a series along the mode found the right moving domain (290 residues, domain 5) but read 6.2° of the
  series' 12.3°: a linear mode represents a rotation only to first order ([[statepathway]]), and a series' frames are
  blends of two states (8.7 to 2.5°). A path through the mean mode coordinates (all three
  modes) of five bins of the true turn (0 - 3, ..., 12 - 15°) read 2.4 to 9.5° of the true 1.5 to 13.5° (7.1° of 12°;
  not monotonic past about 5°: 3.1° at the 8.9° frame), C-alpha rmsd 0.9 - 1.8 Å to the true models
  (scripts/modelmorph_eval.py chain, one RTX A5000 GPU;
  [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/modelmorph-path.md), data file
  records/data/modelmorph-path-044.json). Read the domains as the result and the angles as approximate, larger turns as underestimated.
- **A jump warning** (one step between frames more than 4x the median step) means the frames fade density from one
  place to another rather than move it - what a linear mode does with a motion larger than the resolution. More
  frames show it better; for bins and paths see *Reading a series as a movie* below.
- **A noise warning** names modes the frames move along that do not reproduce between half sets: a model fitted to
  a noise mode moves too, and means nothing. Check [[modes3d]]'s half-set |cc| first.
- **Fit per frame.** A frame whose CC_mask is more than 0.1 under the median is named: the density there does not
  support the model. The per-residue CC (on the page and in displacement.csv) shows which region.
- **A failed fit** is named in a warning of its own: a frame whose chain is broken (neighbouring residues 1.5 Å or more
  further apart than in the input), whose bond angles deviate by more than 4° rms, whose CC_mask is under 0.2, or, for
  the first frame fitted, whose CC_mask ends more than 0.05 under the unfitted model's in the same map. The model there
  is not a fit to the frame; check `resolution_a` and the model's placement, or fit without the rigid stage
  (`rigid_bodies` empty).
- **Files**: morph.cif / morph.pdb (one model per frame, displacement from frame 1 in the B-factor column),
  frames/frame_NN.pdb and .mrc, morph.cxc (plays models and maps together; open it from the job folder),
  displacement.csv (per residue from frame 1 and from the previous frame), morph.json (bodies per frame).

## What changes between frames

The job compares its frames when it finishes, with the package's own interface and bond rules: the PISA rules of
[[interfaces]] (Krissinel & Henrick 2007, through the fastPISA port) and the Studio's contact rule (ChimeraX's,
Pettersen et al. 2021). The results are data/jNNN_contacts.json (overview: interfaces per frame and the ends compared)
and data/jNNN_contacts_fAA_fBB.json / .csv for the first frame against the last, the first against the anchor frame (the
frame nearest the mean, fitted first) and the anchor against the last. The page's *What changes* card compares any two
frames on request (computed on the CPU from frames/frame_NN.pdb and kept in data/NNN/contacts/), and *Frame by frame…*
lists every neighbouring pair. A comparison that no file holds yet is computed by a separate process (`python -m celeris.morphcontacts ROOT JOB`,
one per job at a time); the card shows the
estimated time left and fills when the result is there, while the 3D view and the player work as usual.

- **Interfaces per frame**: [[interfaces]]' analysis of every frame twice, between the rigid bodies of the motion
  (each atom labelled by its body; antecedent atoms of the angle test still follow the chains) and between the chains:
  buried area, $\Delta G$, hydrogen bonds and salt bridges per body pair and per chain pair, drawn against the frame.
  Bodies come first on the card.
- **Hydrogen bonds and salt bridges**: PISA's rules over the whole model: donor and acceptor at most 3.89 Å apart, every
  antecedent at 90° or more, donor and acceptor capacities; salt bridges between opposite charges within 4.0 Å.
- **Contacts**: ChimeraX's: two atoms of different residues whose van der Waals overlap is at least $-0.4$ Å (0.4 Å
  more for a donor-acceptor pair), atoms four or fewer bonds apart left out.
- **Top movers**: residues ranked by the displacement of their C$\alpha$ atom (P or C4' of nucleotides) between the two
  frames, in the frames' common map frame as in displacement.csv; the largest per chain and per rigid body.

With $d_1$ and $d_2$ the measure in the two frames, $c$ the cutoff and $m$ = 1 Å the margin, a pair is gained when it is
a bond (or contact) in the second frame and $d_1 \geq c + m$ in the first, lost the other way round, and kept when it is
one in both. A pair that crosses $c$ by less than the margin is counted as near the cutoff and not listed. The margin is
not calibrated; where a noise floor exists it decides instead.

**The noise floor.** When the frames are reconstructed with half maps (ModeMaps bins, `fit_half` auto: each frame fitted
to one half map), the job fits the model once more to the other half map of the anchor frame, from the same start with
the same weight, and compares the two fits of one frame as it compares two frames. Their spread is the floor: the 95th
percentile of the distance change of backbone and of side-chain pairs, of the C$\alpha$ pair distances, of each residue's
C$\alpha$ position and of each interface's buried area. Every change carries its size against the floor (`vs_floor`); a
change below it is "within noise" and not a finding. Frames of a series or of a path have no independent halves: the
result says "not cross-validated, no noise floor", and only changes carried by the backbone (both atoms backbone, or a
C$\alpha$ pair moving by more than the C$\alpha$ pair floor, else 1 Å) are findings.

**Side chains.** The fit makes no rotamer search, and a map coarser than 4 Å does not place side chains: at such
resolutions side-chain hydrogen bonds and salt bridges are marked "model only" and hidden on the page unless asked for.
The comparison repeats the job's own warnings: when the motion does not reproduce between half sets, every change in
the list may be noise.

**Frames from.** `frame_kind` series (the default) fits the frames the input gives; on a Modes3D input `frame_kind` bins
queues a ModeMaps job of `n_bins` bins along the chosen mode (reconstructed from the particles in each bin, half maps
kept) and fits its bin maps with `fit_half` auto. A series job's page offers *Remake with reconstructed frames*, which
makes such a job with the same settings. Results are labelled "series (not cross-validated)" or "bins (reconstructed,
cross-validated)".

**States of a pathway.** A [[statepathway]] job as the input gives its states as the frames: each state's core particles
reconstructed from their own half sets (its classNN maps), in the order of its route (the states joined by their
distances in the latent space, turned by the user's anchor when one is set), each labelled with its population. The anchor frame is the pathway's
reference state. As with bins, the fit is cross-validated and the changes get a noise floor; each comparison between
two frames is given as "state i (p %) → state j (p %), ΔG ± error", with the barrier when j is the next state on the
route, and the page draws the landscape with the frames on it. A pathway made without reconstructions gives the latent
model's maps at the states' centres: no half maps, no floor. A pathway given a model queues this job itself when it
runs (the one place where the states get models); the pathway page's *Models of the states* makes it for a pathway run
without one. A pathway that found one state has no states to order, but the motion within its basin is still there:
its frames are then those of its latent model along the pathway's mode - the ModeMaps job it was run on, or bins along
that mode of its Modes3D job (an existing bins job along the mode is reused) - and the page says so. The frames are
then bins, not states with populations and free energies. A one-state landscape over several modes does not say which
mode to follow; there the Modes3D job is chosen as the frames with the mode.

{{code celeris.morphcontacts.floor_of}}

## Pitfalls

- **Fitting noise**: a mode that does not reproduce between half sets moves the model as well as a real one does;
  check [[modes3d]]'s half-set $|cc|$ first, and heed the noise warning.
- **A model not placed in the frames**: keep `dock` auto; a deposited model is in its own frame.
- **Reading a series as a movie**: a series' frames are blends of two states, and the span of the motion read from
  them can fall short of the true one (6.2° of 12.3° on the simulated hinge above). On the same hinge, the path through the
  bins' mean mode coordinates recovered 7.1° of 12°, with a chain C-alpha rmsd of 0.9 to 1.8 Å
  (scripts/modelmorph_eval.py chain; [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/modelmorph-path.md)).
  The fitted angles did not increase monotonically. Check the fit and the bonds in each frame.
- **Side chains**: frames at 6 to 12 Å do not define them; read backbone and domain motions only. Side-chain
  hydrogen bonds and salt bridges under *What changes* are marked "model only": where the model's side chains end up,
  not what the map shows.
- **Many changes from a noise mode**: contact changes are counted from whatever motion the frames hold; a motion that
  does not reproduce between half sets gives changes too. Without a noise floor (series, path) nothing says which
  changes exceed the fit's own scatter: remake with reconstructed frames.

## References

{{refs tirion1996 atilgan2001 hayward_berendsen1998 afonine2018rsr pintilie2020 krissinel_henrick2007 fastpisa pettersen2021 shrake_rupley1973}}
