# Structor: an atomic model built from the map

## In plain words

A map of a protein shows where its atoms are, but not which atom is which. Building an **atomic model** by hand means
following the chain through the density, one residue after the next, and deciding which amino acid sits at each place.

Structor does the first pass of that work. A network trained on public maps and their models marks the places where
the chain's central carbon atoms sit and which way the chain runs. These marks are joined into chains, the protein's
sequence is laid along them where it fits, and the model is built and polished against the map. The result is a
starting model with every residue's evidence listed: it must be checked by eye, piece by piece, before it is used.

## The problem

A new map at about 4 Å or better holds enough detail to trace the protein chain, but no model comes with it. Docking
predicted or deposited structures ([[fitmodel]], [[modelfromsequence]]) needs a structure that matches; a new fold, a
new conformation or a complex whose parts are not predicted well leaves no such structure. Structor builds the model
from the density itself: it finds the C-alpha positions, links them into chains with a direction, assigns each residue
a position in the given sequences (or, without sequences, a guess of its type) and refines the result in the map. It
returns three models - the C-alpha trace, the model as built, the refined model - and the evidence for every residue.
The concept page [[map-to-model]] describes the networks' architecture and training, each step's equations and
measured losses, and a comparison with other model builders.

## The idea in simple terms

Think of a long necklace lying tangled in fog. A trained eye picks out the beads it can see clearly and notes, for
each one, where its two neighbours probably lie. Joining every bead to the neighbour both beads agree on gives
stretches of necklace; where the fog hides a bead, a stretch ends. Then the pattern of large and small beads along each
stretch is compared with the known order of beads on the necklace, which tells where each stretch belongs.

The picture leaves out that the network's marks are probabilities, not certainties, and that the comparison with the
sequence allows for beads that were missed or added. The next section adds both.

## The model

**Detection.** The map is resampled to a 1 Å grid and scaled so that its median is 0 and its 99.99th percentile 1. A
three-dimensional U-Net (Ronneberger et al. 2015) reads it in tiles of 96 voxels with a 24-voxel halo and gives, per
voxel, the probability $p_{CA}$ that a C-alpha lies within reach, offsets to the C-alpha, to the residue's N and C atoms
and to the next and previous C-alpha along the chain, and the probabilities of the 20 residue types. Local maxima of
$p_{CA}$ above the threshold $t$ (0.05) are moved by their offsets and merged within 1.5 Å; each is a candidate with
score $s$, its maximum probability.

**Keeping, moving and linking (stage 2).** Every candidate with $s \geq$ 0.05 is a node of a graph whose edges join
each node to its 16 nearest neighbours within 12 Å (in both directions). Each node carries a backbone frame from its
predicted N, C-alpha and C atoms. A graph network reads, per node, the detector's score, type probabilities and pooled
features and a $9^3$ patch of the map at 1 Å in the node's frame, and, per edge, the neighbour's atoms in the node's
frame, distances between predicted end points, the relative rotation and eight map samples along the C-alpha to
C-alpha segment. Its three blocks attend over each node's edges with invariant point attention terms (Jumper et al.
2021). Per node it gives a keep probability $k_i$ (the candidate is a residue), the 21 type probabilities, a C-alpha
shift of at most 2 Å and a small rotation of the frame; per edge the log probabilities $\log p^{succ}_{ij}$ that $j$
follows $i$ and $\log p^{pred}_{ji}$ that $i$ precedes $j$; and per node the probabilities of "no neighbour" and "a
neighbour that is not among its edges" on each side. The network runs twice with shared weights, the nodes moved in
between. Candidates of the final pass within 1.5 Å of a stronger one are merged, those with $k_i \geq$ `cut` (0.04)
are kept, and the cost of the link $i \to j$ is

$$c_{ij} = -\log p^{succ}_{ij} - \log p^{pred}_{ji}$$

The cost of leaving $i$ without a successor (or a predecessor) is $-\log p^{succ}_{i,\emptyset} + u$, where
$p^{succ}_{i,\emptyset}$ also takes the probability on edges to dropped candidates, and the end bias $u$ is 0.75. Each
candidate gets at most one successor and one predecessor by a minimum-cost bipartite matching (Kuhn 1955) between the
candidates as sources and as targets; every candidate may also be matched to its own end. Following the successors
gives the fragments. A weight file may name the stage-1 builder instead: the candidates with $s \geq$ `det_cut`
linked by a smaller graph network over the detector's vectors alone (the learnt linker).

**Register.** With sequences, every fragment of at least three residues is aligned to every sequence in both
directions. The emission of residue $k$ of the fragment at sequence position $m$ is the log odds
$\log (q_{k,a_m} + f) - \log (b_{a_m} + f)$ of the type probability $q$ (floor $f$ = 0.001) against the background
frequency $b$; a fragment residue left out of the sequence costs 3, a skipped sequence position 1 after an opening cost
of 2, as in an affine-gap alignment (Gotoh 1982), and a backwards reading 2. The best path of each orientation and end
is found by dynamic programming (Viterbi). Fragments are then placed greedily by score into copies of the sequences: a
placement needs a score of at least 5 and a margin of 2 over the fragment's best other placement. A fragment joins an
existing copy when its sequence positions overlap no placed fragment of that copy, apart from at most 2 positions at one
of its ends (those residues stay unplaced), and when its end C-alphas lie within $3.8 g + 3$ Å of the copy's
neighbouring fragments in the sequence ($g$: the sequence gap); among such copies it takes the one with the nearest
neighbour, else it opens a new copy. On the 25 validation maps, this test placed more residues in the right copy than
the stricter $3.8 g + 1$ Å with no shared positions: 0.889 against 0.869 below 3 Å (difference +0.020, 95 % interval
+0.001 to +0.043 over maps) and 0.195 against 0.191 at 3.5 - 4 Å (+0.001 to +0.014), with residues placed in any copy
unchanged ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/structor-copies.md)). Copies of identical sequences are one placement problem told apart by placement only.

**Copies by continuity.** The greedy placement groups fragments into copies by score alone, so one copy can take a
fragment of one physical copy and the next fragment of another (on a validation map of a tetramer, one copy
held the first half of one subunit and the second half of another). The copies of each sequence are therefore
assembled again once the model is finished. Its fragments are the runs of residues joined by peptide bonds (C to N
under 2.5 Å); each keeps its sequence and residue numbers. A fragment $a$ may be followed by a fragment $b$ that starts
after $a$ ends in the sequence, at a C-alpha distance $d \leq 3.8 g + 3$ Å for a sequence gap $g$. One assignment over
all fragments of the sequence (Kuhn 1955) minimises the summed distances; an open end costs 40 Å. The register's own
groupings cost $d - 10$ Å at any distance, so a grouping changes only where another fragment is closer by more than
10 Å; only fragments of at least 30 residues are joined anew, and a sequence of which no residue is placed twice keeps
its chains. No atom moves, none is added or removed: only chain names change.

**Copies under a stated point group.** Structor uses an explicitly chosen point group or takes it from the sample
as described under Settings. For a helical sample, only an explicitly chosen point group is used.
With a point group the copies of a sequence are operator images of one subunit. The group's rotations $S_k$ (RELION's frames:
$C_n$ about $z$, the $D$ 2-fold about $x$) act about a centre $c$, which starts at the box centre voxel and is refined
from the trace: over the pairs of a traced C-alpha's image $S_k (p - c) + c$ and the nearest other traced C-alpha
$q$ within 3 Å, the least-squares step $\delta$ solves $(I - S_k) \delta = q - S_k (p - c) - c$ (minimum norm, so a
$C_n$ centre does not move along its axis). Three searches start from the box centre - pairs within 3 Å; pairs first
within 8 Å, the radius falling to 3 Å (a 2-fold 3 Å off the centre moves the images by 6 Å); and one step from the
pairs of the same sequence position of one sequence (the register's labels), then pairs within 3 Å - and the centre
kept is the one under which most placed C-alphas lie on their own position in another copy, then most have a mate:
along a regular chain a centre that slips the copies by one residue makes every C-alpha a mate, but no label agree.
The group is refused, and the copies are then made as above, when the centre would move more than 3 Å, when under
any one operator fewer than half of the traced C-alphas of the sequences it would place have a mate (another traced
C-alpha within 2 Å of their image; for one sequence's own test, one of its own or an unplaced one), or when the map,
moved so that $c$ is its centre, does not hold the group (each operator's copy of the map correlating at least 0.5 with it at 6 Å). A map built in its
mirror image holds $D S_k D$ with $D = \mathrm{diag}(1, 1, -1)$. A sequence is placed by the group only when its stated
copies are a multiple $m |G|$ of the group's order.

A fragment $a$ of copy $o_a$ has the canonical image $\hat{p} = S_{o_a}^T (p - c) + c$: every copy's fragments mapped
onto one subunit, where the gaps between them are short. Pairs of fragments are related by an operator $h$ with
$p_a \approx S_h p_b$: as mates (at least two common sequence positions whose C-alphas lie within 3 Å, median, under
$h \neq I$), or as neighbours, by the junction test's rules (no common positions apart from at most 2 at their ends,
with at least two positions left on either side; $a$'s last C-alpha within $3.8 g + 3$ Å of $b$'s first under $h$, $g$
the sequence gap; or, when one fills the other's skipped positions, every pair of sequence neighbours within reach). Relations join subunits in a spanning forest, mates
first, then neighbours by gap, each by the lower register margin of the two fragments: a join keeps the copies of the
joined subunit fixed relative to each other, and is made only when the joined subunit stays consistent - no copy holds
a position twice beyond 2 shared end positions, the positions both hold lie within 3 Å (median), and every new pair of
sequence neighbours lies within $3.8 (g + 2) + 3$ Å. When a join fails on fragments that cannot share a subunit, the
side whose conflicting fragments all have lower register margins than the other side's gives them up (they stay
together as a subunit of their own; never the fragment the relation comes from), and the join is tried again. The subunits, largest first, take the $m$ slots;
the copy of a fragment is its slot times $|G|$ plus its operator, and further subunits are copies beyond the stated
ones, as the junction test opens a copy. Last, traced C-alphas the register left unplaced take the sequence position
and copy their placed mates agree on (runs of at least 3 along a fragment, positions stepping by 1 - 3 one way; never
in a fragment another sequence's junction test placed). The assembly by continuity (above) leaves these copies as they
are.

Measured on the saved traces of the 25 validation maps (before refinement; each map's group given as the setting and
its deposited chain counts as the sample's copies; 95 % intervals by bootstrap over maps). Eight maps have a deposited
model symmetric about the box centre, 4 of them with the point group stated in their EMDB entries (three C2, one D2)
and 4 without (C2, C3, two C4). On these 8 the
sequence coverage in the right copy, all bands, rose from 0.788 with the junction test to 0.893 (+0.105, +0.035 to
+0.212; no map lower), against 0.886 with the deposited copies placed by an oracle; in any copy 0.886 to 0.903. The
share of placed residues with the right position fell from 0.968 to 0.964: labels taken from mates are less certain
than the register's own. Over all 25 maps the right copy rose from 0.552 to 0.569 with the 4 stated groups and to
0.585 with all 8. On 6 other maps, groups that only their copy numbers suggest (their deposited models do not hold
them about the box centre in RELION's frame: an axis off z, or copies off a common axis) were refused: 9 - 17 % of the
traced C-alphas had a mate ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/structor-copies.md)).

End to end, measured again with a protocol fixed before the run (the 25 validation maps; a map holds a group when at
least 0.9 of the deposited model's C-alphas have a mate within 2 Å under every operator about the box centre; the
Structor job at its defaults with `symmetry` C1 or the group, scored against the deposited model): on the 8 maps
below 4 Å that hold a group (C2 - C4), sequence coverage in the right copy rose from 0.788 to 0.887 pooled over the
11,644 deposited residues, and in any copy from 0.886 to 0.903; no map was lower in either, and CC_mask and Q fell
by at most 0.005 on any map. By the maps' stated resolution: below 3 Å (5 maps) 0.846 -> 0.967, 3 - 3.5 Å (1 map)
0.692 -> 0.774, 3.5 - 4 Å (2 maps) 0.725 -> 0.796
([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/structor-point-group.md)). Without a group the job builds
what the junction test builds: every coverage difference over the 25 maps was 0.000
([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/structor-copies.md)).

**Sequence profile (optional).** With `mpnn` (off by default, and not on the form: its weights are not part of this
version) a message-passing network on ProteinMPNN's C-alpha-only architecture (Dauparas et al. 2022), written for
Celeris, to run with Celeris's own weight file in that architecture (no such file ships with this version), reads every fragment of at least three residues (all fragments of the
map as one structure, chains apart; no sequence given) and gives each residue the probabilities $p^{prof}_{k,a}$ of the
20 types from the backbone's shape. The register's emission becomes

$$e_k(a) = \log (q_{k,a} + f) - \log (b_a + f) + w_m (\log p^{prof}_{k,a} - \log b_a)$$

with $w_m$ = 0.5, and sequence-free names are the type with the largest $q_{k,a} (p^{prof}_{k,a})^{w_m}$. The
network's weights are not installed with Celeris yet; without them the job runs without the profile and says so in
its log. The forward pass works in blocks of 4096 C-alphas, so a trace of 30,000 residues needs about 3.3 GiB of GPU
memory and well under a second.

**Pruning, building, refining.** Fragments shorter than three residues that hold no residue placed in a sequence are
dropped (kept as the pruned candidates). With sequences, every traced chain is built by default (`unplaced` keep),
including chains that get no place in a sequence (poly-Ala). The box of a map often holds more than the sample's
components (a region cut from a larger assembly, neighbouring subunits of a lattice, a protein left out of the sample),
and the trace runs through that density too. `unplaced` composition (opt-in) lets the stated composition bound the
model: the residues placed in a sequence always stay; the unplaced pieces nearest them are kept while the model holds
no more residues than the components (sequence length times copies, or the copies the placed residues fill when more);
the rest join the pruned candidates and the job says how many. `unplaced` drop builds only the residues placed in a
sequence. On the 40 maps of the sealed test, replayed on the stored models, composition raised the precision within
3 Å from 0.597 to 0.941 at recall 0.810 and 0.808, and on a run of the current trace from 0.599 to 0.933 at recall
0.810 and 0.808 (ModelAngelo with sequence: 0.930 and 0.677). The rule was found after that test's results, so these
are post-hoc numbers. On the 25 validation maps it changed no model; with a component left out of the sequences
(6 maps) it raised the precision from 0.516 to 0.857 at recall 0.777 and 0.767. On 53 deposited maps with models that
played no part in finding the rule (2.2 - 4.5 Å), checked by a protocol fixed before the runs, it changed 6 models and
raised the pooled precision from 0.775 to 0.811 at recall 0.864 and 0.863, but two maps lost recall (0.899 to 0.863,
and 0.833 to 0.639 on a map on which twice as many residues were placed as the deposited model holds, with the
stated copies those of the deposit). Composition therefore stays opt-in: it suits a sample whose stated copies cover the map
([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/structor-unplaced-composition.md)). The
backbone is built from ideal peptide geometry through each pair of consecutive C-alphas, using the predicted C and N
directions; each residue gets a C-beta. The model is refined with [[refinemodel]]'s real-space refinement (no rotamer
search, no B factors), side chains are built from a rotamer library where the half maps support them, and the model is
refined again with rotamers and one B factor per residue.

**Glycans and waters (optional).** After the refinement two steps can add what is not protein. `glycans` grows N-glycans
on every Asn of an N-X-S/T sequon (X not Pro) whose ND2 is built: the sugars of the usual N-glycan trees are fitted one
after another on two link torsions ([[refinemodel]]'s model editor builds them the same way), each only where its
density reaches the support level of the map at the model's atoms. With half maps the sugars are fitted in half map 1
and every ring is tested in half map 2: its mean density $\bar\rho_2$ (the map low-passed at the resolution and
z-scored at the model's atoms, weighted by atomic number) must reach

$$\bar\rho_2 \geq \max(0.5 \tilde\rho_2, \sigma_2)$$

with $\tilde\rho_2$ the median of that map at the model's atoms and $\sigma_2$ its spread in the solvent near the model;
a sugar whose parent fails is dropped too. The kept sugars are refined in their zone against the full map. `waters`
places waters at map peaks above 1 rmsd that lie 2.4 - 3.4 Å from a nitrogen or oxygen of the model, no nearer than
2.4 Å to any atom and 3.0 Å to a carbon, 2.5 Å apart; with half maps a site must read at least 1 rmsd in each half map,
and its density 1.4 Å away (32 directions) may average at most 0.4 of its peak, so a chain of density (a lipid tail, an
unbuilt side chain) is not taken for a water. The waters are refined in one zone, one B factor each. Single-atom ions
are not placed.

Both steps were measured on 11 public EMDB maps at 2.0 - 3.3 Å with half maps (none used to train or select the
networks). The deposited sugars, waters and ions were removed and each step was run on the deposited protein. Of 230
sugars built, 198 lie within 1 Å (ring atoms) of a deposited sugar of the same name (precision 0.86); 41 % of the
deposited N-linked sugars were rebuilt. The held-out test sets the precision: without it 0.67 on the five maps the
threshold was chosen on, 0.88 with it. Of 2,661 waters placed, 1,094 lie within 1 Å of a deposited water (precision
0.41, between 0.12 and 0.98 per map), and 27 % of the deposited waters next to the protein were found. The precision
measured against a deposited model is a lower bound where the model has fewer waters than its map supports, but
true and false peaks cannot be told apart this way, so `waters` is off by default; `glycans` is on (auto) whenever
sequences were threaded. When a pair of half maps does not show the model (their median at the model's atoms below the
solvent's spread), both steps use the map itself and the summary says so (`glycan_half_maps`, `water_half_maps`). One
entry of the measurement set, EMD-41152, has deposited half maps mirrored about the first axis relative to its map
(correlation 0.11 as deposited, 0.68 flipped): fitted and tested in those halves, 36 of 38 sugars were false; with the
check, 37 of 37 were right ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/structor-glycans-waters.md)).

## A worked example

Two public maps built with their sequences given, EMD-36723 at 2.45 Å (a 312-residue protein) and EMD-42797 at
3.72 Å (a 904-residue protein), are followed step by step, with figures, on [[map-to-model]]. Both are validation
maps, not used in training. On EMD-42797, 0.868 of the deposited residues were placed at the right sequence position
in the right copy ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/structor-sealed-test.md), section on the released builder); at this resolution
the type probabilities are weaker and short fragments cannot be placed with confidence. On 40 test maps
released after every training and validation map, given the same maps and sequences, no difference was detected
between Structor and ModelAngelo 1.0.13 in its sequence mode in sequence coverage (0.664 and 0.661, pooled over the 40
maps; paired difference +0.003, 95 % interval -0.017 to +0.021). Structor placed a C-alpha within 3 Å of 0.810 of the
deposited residues against 0.677, and its models as written fitted the maps better (mean CC_mask 0.794 against 0.628)
with better geometry (mean MolProbity score 1.66 against 3.54), whereas 0.930 of ModelAngelo's residues and 0.597 of
Structor's lay within 3 Å of a deposited C-alpha; the same record gives the details.

## The algorithm

1. Read the map (and its half maps), resample it to 1 Å and normalise it.
2. Run the detector tile by tile; read out, move and merge the candidates. Decide the map's hand (`hand` auto, below):
   when the map has the other hand, run the detector again on its mirror image and build there. With a `mask`, drop
   the candidates outside it (below) and skip the tiles outside it.
3. Run stage 2 on the candidates; keep, move and merge them; link the kept ones by its costs and the matching; follow
   the links into fragments.
4. With `mpnn` and its weights: the residue-type profile of the fragments. With sequences: align every fragment to every sequence,
   place the fragments into copies (with a `symmetry` group the trace and the map hold: as operator images of one
   subunit); without: name the residues by the most likely type (`seqfree_types` predicted) or ALA.
5. Drop short unplaced fragments, and with `unplaced` composition the unplaced pieces past the stated composition;
   write the C-alpha trace and the pruned candidates.
6. Build the backbone and C-beta atoms; write the built model.
7. Refine, build side chains, refine again (`refine`, `side_chains`).
8. With sequences: assemble each sequence's copies again by continuity (chain names only).
9. Grow glycans on sequon Asn (`glycans`, on when sequences were threaded) and optionally place waters
   (`waters`); write the refined model, its report and the table of what was added.

### Nucleic acid (`nucleic`, experimental)

This part is experimental: the base types it assigns are mostly guesses, and the final refinement with the protein can
move phosphorus atoms out of their density. The detector's second output marks phosphorus atoms. With `nucleic` on:

1. Phosphorus candidates are the local maxima of that output above 0.3, moved to the centroid of their neighbourhood.
2. Every pair 4.5 - 8 Å apart is scored in both directions by fitting nucleotide conformers to the density: 32 RNA and
   16 DNA conformers (clusters of residue-plus-next-phosphorus steps from the X-ray structures 4YBB, 1KX5 and 3LZ0, one
   per base), each turned about the phosphorus - phosphorus axis. An atom adds the map value at its place relative to
   the value at the phosphorus peaks, capped, less a level, so atoms in empty space cost.
3. The best-scoring steps are joined greedily into strands (one successor and one predecessor per phosphorus, no
   rings); the 3' nucleotide of each strand and phosphorus peaks in no strand get a nucleotide of their own.
4. Each strand is RNA or DNA by its summed scores, or by the sample when it holds one kind only. Each nucleotide's four
   bases are turned about the glycosidic bond to their best place; their scores give base probabilities.
5. With RNA / DNA sequences in the sample, each strand is slid along each sequence. A place is used when its
   log-likelihood ratio against uniform bases exceeds ln(number of places) + 3 and its log odds against all other places
   together exceed 3.
6. Protein residues with the C-alpha within 2 Å of the nucleic acid are removed; protein and nucleic acid are refined
   together.

The base types are mostly not determined (C and U have the same atoms; A and G differ by one). The joint
refinement of step 6 can pull phosphorus atoms away from their density.

The register test:

{{code celeris.structor_nucleic.registered}}

## In the code

The link costs from stage 2's heads:

{{code celeris.structor_stage2.links}}

The matching that links the candidates (one successor, one predecessor, or an end):

{{code celeris.structor_trace.link}}

The copies assembled by continuity:

{{code celeris.structor_trace.regroup_chains}}

The copies under a stated point group (the spanning forest over pairwise relations):

{{code celeris.structor_sym.place_entity}}

The profile added to the register (blocks of 4096 C-alphas for the neighbour search and every layer, so large maps
fit in memory with the same result):

{{code celeris.structor_mpnn.node_logodds}}

The pruning rule:

{{code celeris.structor_trace.prune}}

The composition rule:

{{code celeris.structor_trace.beyond_composition}}

The hand vote over the traced fragments:

{{code celeris.structor.hand_votes}}

One peptide built between two C-alphas from the predicted directions:

{{code celeris.structor_trace.peptide}}

## Settings

The map comes from the map input (any job with a map), or from `map_path`.

| Setting | Default | What it changes |
|---|---|---|
| `sequences` | sample | sample: thread the sample's protein sequences; none: sequence-free. |
| `components` | (empty: all) | The sample's components to thread (names). |
| `symmetry` | sample | The point group relating the copies (Cn, Dn, T, O, I, in RELION's frames about the box centre). The default skips the point group for a helical sample and uses C1 when no group is stated. Choose a point group explicitly to use it for a helical sample or override the sample's group. Structor never detects the group. |
| `seqfree_types` | predicted | Sequence-free residue names: the detector's most likely type (marked as a guess) or ALA. |
| `mpnn` | off | Add a residue-type profile of the traced chains to the map's evidence (needs the profile's weights, not installed yet). |
| `nucleic` | off | Also build RNA and DNA (experimental; above). |
| `cls` | 0 | For a map input with classes: the class (1-based); 0: the class with most particles. |
| `map_path` | (empty) | An .mrc file instead of the map input. |
| `resolution_a` | 0 | The map's resolution. 0: the map job's. |
| `refine` | on | Refine the built model in the map. |
| `side_chains` | on | Build side chains between two refinements where the half maps support them. |
| `finalize` | off | Instead of that test: every residue named by the atoms it has (the sequence's type, else the map's) and every side chain of that type built where the local resolution allows; finalize.csv lists the changes. |
| `glycans` | auto | N-glycans on N-X-S/T Asn after the refinement, tested on the other half map; auto: when sequences were threaded. |
| `waters` | off | Waters at map peaks next to N / O atoms; auto: at 3.0 Å or finer. |
| `iters` | 100 | L-BFGS iterations per blur level of each refinement. |
| `validate` / `q_scores` | on / on | The model-vs-map report ([[modelvalidate]]), with Q-scores. |
| `weights` | (empty) | Another weight file; empty: the installed one (an installation without it downloads it once and checks its SHA-256 checksum, unless the site's settings forbid downloads). |
| `hand` | auto | auto: the map's hand from its traced helices (below); given: the map as it is; mirrored: its mirror image. |
| `mask` | (empty) | A region mask: C-alpha and P candidates outside it are dropped before tracing (below). |
| `mask_margin_a` | 3 Å | The mask's voxels $\geq 0.5$ grown by this distance before candidates are tested against it. |
| `start` (input) / `start_file` | (empty) | A docked or built model to complete: Model from sequence, Fit model into map, a model saved from the editor, any job holding a model, or a model file (below). Empty: Structor alone. |
| `start_trim` | 0.4 | Start residues whose backbone reads the map under this fraction of the start model's median are built again; 0 keeps every residue and replaces none by a traced one (step 3 below). |
| `start_fill` | on | Close the gaps of up to 4 residues that the combined model leaves, by a path of C-alphas through the unbuilt density between anchors that read density; longer gaps and chain ends are left as the trace built them. |
| `start_hold` | 1 | Weight of the restraints that hold the start residues to their shape in the first refinement; the second refinement, after the side chains, holds them at a tenth of it; 0 refines them like the new residues. |

The detector threshold, the keep cut (`cut`), the end bias, the register and pruning parameters and `regroup` are stored in the weight file
with the networks, so a model is always built with the settings it was evaluated with.

## A region mask

With `mask`, the mask is put on the map's grid (exact Fourier resampling about the box centre, as every map input),
its voxels $\geq 0.5$ are grown by `mask_margin_a` (a Euclidean distance transform), and a candidate whose position
falls outside the grown region is dropped before stage 2 and the linking; with `nucleic`, the P candidates are filtered
the same way. The detector reads the map unchanged, normalised over the whole box as without a mask. Its tiles whose
central part lies further than 6 Å beyond the grown region are not run: a candidate inside the region depends only on
its peak voxel, that voxel's $3^3$ neighbourhood and candidates within the 1.5 Å merge distance, all of which lie in
tiles that are run, so the candidates inside the region are the same as without the skip, except where two peaks
within the merge distance have the same score (the detector computes in bfloat16, so equal scores occur): the merge
then keeps one of the pair, and which one depends on the other candidates in the list. On three public maps (EMD-66861,
EMD-8118, EMD-7770, each with a mask made by Create mask at its defaults) 0.8 - 2.7 % of the candidates inside the mask
were the other member of such a pair, every one within 1.5 Å of the candidate it replaced and with the same score; the
detector itself gave identical candidates in repeated runs. Skipping the tiles cut the detector's time from 11 s to
5.5 - 7 s on EMD-8118 and EMD-7770, and from 36 s to 7 - 8 s on EMD-66861, a local refinement with a small mask
([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/structor-mask.md)). A map built in
its mirror image uses the mask mirrored in the same way (`voltools.flip_hand`). The refinement and the report use the
whole map.

## On top of a start model (experimental)

With the `start` input (or `start_file`) Structor completes a model that is already in the map: the domains Model from
sequence docked, a Fit model into map placement, or a model built or extended in the editor and saved there. Without
one, Structor runs exactly as described above; the start model changes nothing in the trace.

1. Trimming. Each start residue's backbone is scored as the map's mean z value at N, CA, C and O, averaged over the
   residue and its linked neighbours; residues under `start_trim` times the start model's median are dropped, and so are
   linked pieces left shorter than 4 residues. The trace may then put its own residues in their place; trimmed
   residues it puts nothing in place of are put back after step 3, so trimming never leaves a hole that the start
   model had filled.
2. Tracing. The map is traced and threaded as without a start model, so the register sees whole fragments, also where
   they run through the start model's density.
3. Combining. Each start chain is aligned to its component's sequence (identity of at least 0.5). Each linked run of
   traced residues belongs to the start chain whose residues it repeats (at least 3 residues, or all of a shorter run,
   at the same sequence position with C-alphas within 3 Å); runs are matched rather than whole traced chains because
   with several copies a traced chain can join pieces of different subunits. The start model is kept, and a traced
   residue is taken only at a sequence position its start chain lacks (for a run that repeats no start chain, the
   copies of its component that lack the positions are tried nearest first, so two runs beside two copies go one to
   each), within reach of that chain's nearest residues on either side
   (3.8 Å per residue between them plus 1 Å), and outside the start model's density by the editor's Build here rule
   (2.75 Å of a start atom, 1.8 Å of a side-chain atom beyond CB or of a free chain end). It takes the start chain's
   identifier and numbering; residues that no start chain takes stay in a chain of their own, for example a copy the
   start model lacks. A start residue more than 3 Å from the traced residue at its position in a run that repeats its
   chain is replaced by the traced one where the traced backbone reads the map better and the traced residue lies
   outside the density of the rest of the start model and within reach of what stays of its chain (checked before the
   start residue is removed, so a replacement never leaves a hole).
4. Missing parts. With sequences, only the parts with unbuilt density are built: a gap of up to 4 residues whose
   anchors both read density (backbone at least 1 z), are close enough for the missing residues to span them
   (3.3-4.3 Å per C-alpha step) and have map density (above half the anchors' level, outside 2.75 Å of the built
   atoms) between them. Such a gap is closed by a path of C-alphas through that density (a beam search over the
   density with the C-alpha spacing, the C-alpha (i - 1) to (i + 1) distance of 4.6-7.4 Å and 4 Å clearance from the
   chain), the backbone placed through the path (an anchor without its carbonyl O gets one) and the side chains of
   the sequence's types added up to CB. The gaps are closed one after the other, and each one's new atoms are built
   atoms for the next, so two copies' gaps never share one stretch of density. Longer gaps and chain ends are left to
   the trace. The peptides joining start and traced residues are set to ideal trans geometry.
5. Refinement. The combined model is refined twice, before and after the side chains, as Refine model in map refines
   (CDL, peptide flips, its map blurring and B-factor range). In the first refinement the start residues are held to
   their shape by reference restraints among their own atoms (the local reference pairs of Nicholls et al. 2014) at
   weight `start_hold`; in the second at a tenth of it, so that the final model fits the map.

The hand: the setting `hand` when it is mirrored or given; under auto, the start job's hand when that job placed its
model in this map (a model placed in the mirrored map by Fit model into map with its hand flipped is completed in the
mirrored map; the fit's mirrored map as the target is used as it is), else the hand in which the start model's
backbone reads the map better: the median over the whole start model, or, when that reads under 1 z in both hands
(copies placed off the map can pull the whole model's median down), the median of its best chain. A start model whose
median backbone, and that of its best chain, read less than 1 z of the map (a model of another map, another origin or
a recentred box) is refused: fit it into the map first. A start chain whose protein residues
read less than 1 z (median over residues of the map at whichever of N, CA, C and O they have, so a C-alpha-only chain
is read at its C-alphas; for example a copy placed outside the map) loses its protein before trimming, whatever
`start_trim`, and the run log and the job's warnings name it; its waters and ligands stay where they read 1 z
themselves. The job submission checks a start file for protein by a line scan; the job reads it whole. Atoms with an alternate conformer keep
one conformer at occupancy 1; other atoms keep their occupancy. Nucleic acid is not built on top of a start model, and a
start model without protein residues is refused. A stated `symmetry` acts on the trace's copies as it does without a
start model; the start model's chains are kept as they are, and the traced residues join them as in step 3. This
combination was tested on a synthetic map only; the measured maps below ran without a stated symmetry.

On ten public maps at 2.58-3.5 Å (four with point-group symmetry), with the deposited proteins' sequences as the
sample and Model from sequence's docking as the start model, the completed model was compared map by map with the
better of two other approaches, Model from sequence with Refine model in map and Structor alone, on the 9 maps where
Model from sequence placed domains. Its sequence coverage (deposited C-alphas with a model C-alpha of the same
sequence position within 3 Å) was at least as high on 7 maps (0.2 and 0.3 percentage points lower on the other two,
12.3 points higher on a C6 map where the docking placed 2.6 of 6 copies), its CC_mask at least as high on 4 and
0.0004-0.0023 lower on 4 (0.028 on the C6 map), and its clashscore within 0.5 of the higher of the two on all 9; it
met all three on 2 maps. Building only the parts with unbuilt density took 79-242 s on one GPU, and refining the start residues free in the second refinement raised
its CC_mask by 0.018-0.052 on every map. With the full-length AlphaFold DB models fitted rigidly as the start, it
covered more than the refined fit on 6 of 9 maps and less on 3 where the fitted model needed domain motion. With the
deposited models damaged (20 runs of 8 residues each moved 4 Å), trimming at 0.4 and the replacement by traced
residues gave way for 96 % of the moved residues and 3 % of the others. Structor without a start model gives the same
trace, built and refined models as a build from the map alone without the start-model code, bit for bit on the same CPU
([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/structor-start.md)).

## The map's hand

A map reconstructed without a reference may have either hand, and a map of the other hand is not wrong: it is the mirror
image of the right one. A model built into it, however, would have D-amino acids and left-handed helices. Structor
therefore decides the hand from the map itself before it builds. The detector's candidates in the map as given are
linked, and every four consecutive C-alphas $i, \dots, i+3$ along a fragment give a pseudo-torsion $\tau_i$. In an
alpha helix of L-amino acids $\tau_i \approx +50^\circ$; in the mirror image $\tau_i \approx -50^\circ$. A helical run is four
or more consecutive torsions of one sign with $20^\circ \leq |\tau_i| \leq 80^\circ$, C-alpha links of 3.3 - 4.3 Å and
C-alphas $i$ and $i+3$ within 6.2 Å; each run counts its residues for its hand.

- With at least 21 residues in helical runs and 80 % of them of one hand, that hand is taken. A left-handed result
  means the map is mirrored: the detector runs again on the mirror image (`voltools.flip_hand`, z mirrored about the
  centre voxel) and the model is built there.
- With fewer, the mirror image is searched too. The helical residues of both searches are added (right-handed in the
  map as given and left-handed in its mirror vote for the map as given, and the reverse); when they are still fewer
  than 21, the hand in which more residues lie in linked fragments (by at least 10 %) is taken. Otherwise the hand is
  not determined and the model is built in the map as given.

A model built in the mirror image is written with that map (map_fitted_into.mrc); the job says so in its warnings and
on its page, and later jobs on its model (refinement, validation, the editor) use that map, as for a fit placed in the
mirrored map ([[fitmodel]]).

Measured on the 25 validation maps (EMDB, 2.0 - 4.4 Å), each as deposited and mirrored (50 cases): the hand was right
in all 50, none wrong, none undetermined. 21 deposited maps were decided by their helices alone: every helical run in
them was right-handed, with 64 to 2,645 residues in helical runs (none near the limit of 21). 4 maps (3.4 - 4.4 Å) had
too few helices in the trace and were decided by the linked residues, 1.16 - 1.77 times more in the right hand. In
these maps the detector placed only 25 - 44 % of the deposited C-alphas, so few linked fragments reached the seven
residues of a run. (The mean detector score was also tried as that test; it was higher in the wrong hand on 2 of
the 25 maps.) Built in the mirrored map without this check, the trace placed a median 49 % of the sequence against
61 % in the map as deposited. The check adds a median 0.12 s (at most 4.2 s) when the helices are clearly
right-handed, and one more detector pass (a median 17 s, at most 91 s on an RTX A5000) when the map is mirrored or
has few helices ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/structor-hand.md)).

## Reading the results

- **Three models.** structor_trace.cif (C-alphas only, B = stage 2's keep probability times 100), structor_built.cif (the
  backbone as built, not refined), fitted.cif (refined). Exemplar loads them into the model history, where each can be
  shown, overlaid and restored.
- **Stage by stage, while it runs.** The page of a running job shows what each stage has found as it finishes (the
  Build stages tab of the finished page keeps it): the stages with their times, three orthogonal sections of the map with
  the detector's C-alpha probability in colour over them (below the detector's peak threshold nothing is coloured) and a
  slider for each, the called peaks as a point cloud coloured by their score, the linker's candidate links coloured by
  their probability, the chains traced and the fragments pruned, a histogram of the peaks' scores, the numbers of the
  stage chosen (peaks above each threshold, links, fragments, chains, residues, the longest fragment, how much of the
  map's dense voxels lie within 4 A of a traced C-alpha, how many residues the sequences placed, the geometry after each
  refinement) and the last log lines. The sections show a preview of at most 128 voxels along the map's longest side
  (the map pooled by its mean, the probability by its maximum); at most 60,000 peaks and 120,000 links are drawn (the
  highest scores, the most probable links; the page says how many there were). The files are in the job's
  structor_view/ folder (view.json and deflate-compressed volumes and point lists).
- **The per-residue table** (structor_residues.csv): the keep score (column detector_score: stage 2's keep
  probability with the shipped weights), the probability of the residue's named
  type, and how it was named - by the sequence, as a network guess, or as poly-Ala; a sequence letter that names no amino
  acid (X, U, B, Z) is built as ALA and said so.
- **Coverage** is the share of the sequences' residues placed in the model. Unplaced chains are poly-Ala.
- **Glycans and waters** (structor_extras.csv): one row per sequon, sugar and water site - its density, the held-out
  density in the other half map, kept or dropped and why. The key numbers count the sugars and waters placed.
- **The report** (CC_mask, Q-scores, geometry) is that of [[modelvalidate]]: low Q or a type probability near zero
  marks a residue to look at.

## Pitfalls

- **Sequence-free names are guesses.** They mark what the density looks like, not what the protein is.
- **Wrong registers.** A fragment can be placed one or more residues off where the side-chain density is weak; the
  margin test does not catch every such case. Compare the side chains with the density.
- **Coarse maps.** Below about 4 Å chains break into short pieces and fewer residues can be placed.
- **Nucleic acid** (`nucleic`) is built only where the local resolution is better than about 3.3 Å. Its bases are
  mostly guesses (C and U have the same atoms, A and G differ by one), so a strand is placed on its sequence only when
  it is long and clean; most nucleotides are named "base fit guess" in the per-residue table.
- **The hand.** A map whose model sits in its mirror image (`hand` mirrored in the summary) has the other hand: flip
  the map's hand (Map tools) before building on it elsewhere, or keep working with map_fitted_into.mrc.
- **Ligands and ions** are not built; glycans and waters only as described above, nucleic acid only with `nucleic`.

## References

{{refs ronneberger2015 kuhn1955 gotoh1982 dauparas2022 afonine2018rsr engh_huber2006 lovell2003 pintilie2020 nicholls2014}}
