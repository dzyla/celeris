# From a map to a protein model: how Structor is built

## In plain words

A cryo-EM map shows a protein as a cloud of density. An atomic model says which atom sits where, and which amino acid
each part of the chain is. Going from the first to the second by hand takes days to weeks for a large complex.

Structor splits that work into steps that can each be checked. A neural network looks at the map and marks every place
where the chain's central carbon atom probably sits, with the directions to its neighbours along the chain and a guess
of the amino acid. A second network looks at the marks together with the density around them: it decides which marks
are residues, moves them into place and decides which marks follow each other. The joined marks are compared with the
protein's sequence to find where each piece belongs. Pieces that are too short to place and that carry no sequence
are set aside, the rest is built into a full backbone with side chains and polished against the map.

Each step leaves its own result, so a doubtful residue can be traced back to the step that made it. The networks were
trained on public maps and their deposited models, and every number on this page was measured on public maps the
networks never saw in training. The result is a first model that must be checked residue by residue, not a finished
structure.

## The problem

Map-to-model building turns a density map and, if known, the sequences of the proteins in it into an atomic model.
Three things make it hard. The density of one residue is a blob a few Å across, so the chain's path is clear only where
the local resolution is better than about 4 Å; below that, neighbouring residues merge and the chain breaks into
pieces. The amino-acid type shows only in the side chain, the part of a residue that is least well resolved. And a map
of a complex holds several copies of each protein, so a piece of chain must be placed in the right sequence, the right
position and the right copy.

[[structor]] is the job that runs the method described here; [[modelfromsequence]] and [[fitmodel]] solve a different
problem (a structure that is already known or predicted, docked into the map); [[modelvalidate]] scores any model
against the map.

## The idea in simple terms

Structor is a chain of five steps, each with an output that can be looked at and scored on its own:

1. **Detect.** A three-dimensional convolutional network reads the map and gives, for every C-alpha it finds, a
   position, a score, the directions to the residue's N and C atoms and to the previous and next C-alpha, and the
   probabilities of the 20 amino acids.
2. **Keep, move and link.** A graph network over the candidates reads the detector's outputs and the density around
   each candidate and along the line to each of its 16 nearest neighbours. It gives each candidate the probability that
   it is a residue, moves it by up to 2 Å, and gives the probability that a neighbour is the next residue. The
   candidates above a cut are joined by a matching that allows each one successor and one predecessor, or none: the
   chains (fragments).
3. **Register.** Each fragment is aligned to each sequence in both directions by a profile hidden Markov model, the
   way a short sequence read is aligned to a genome; the alignment allows residues the detector missed or added.
4. **Prune.** Fragments that hold no residue placed in a sequence and are shorter than three residues are set aside.
5. **Build and refine.** A backbone is built from ideal peptide geometry through the C-alphas, the model is refined in
   the map, side chains are built, and the model is refined again. The copies of each sequence are then assembled again
   by spatial continuity ([[structor]], "Copies by continuity"); glycans, waters and (experimental) nucleic acid are
   optional steps that [[structor]] describes.

The split has three reasons. First, each step fails in its own way and can be measured on its own on the 25 public
validation maps, which shows where an improvement has to come from. Second, the discrete steps - matching and alignment - are exact optimisations with
interpretable costs and margins, so a placement that is barely better than the next one is reported as such. Third,
the last step reuses [[refinemodel]]'s real-space refinement and the side-chain builder, which are validated on their
own. The cost of the split is that losses add up: a residue the detector misses cannot be linked, and a fragment that
is never linked cannot be placed. The map's hand is decided before any of this ([[structor]], "The map's hand"): a map
of the mirrored hand is built in its mirror image.

## The detector

**Architecture.** A residual three-dimensional U-Net (Ronneberger et al. 2015) with four levels of 24, 48, 96 and 192
channels and 1, 1, 2 and 2 residual blocks per level. A block is two $3^3$ convolutions, each followed by group
normalisation and the SiLU activation, plus a $1^3$ convolution on the skip path when the channel count changes. Each
level down halves the grid with a $2^3$ convolution of stride 2; each level up doubles it with a transposed $2^3$
convolution and joins the encoder's tensor of the same level. Two heads read the last 24-channel decoder tensor: a
geometry head (one block, then a $1^3$ convolution to 17 channels) and a type head (one block of 48 channels, then a
$1^3$ convolution to 21 channels). The detector has 5,944,670 parameters, 4,505,760 of them in the encoder.

| Output channel | Meaning |
|---|---|
| 0 | logit of the C-alpha heat map $p_{CA}$ |
| 1 | logit of the nucleic-acid phosphorus heat map (used only by the experimental nucleic-acid step, [[structor]] `nucleic`) |
| 2 - 4 | offset from the voxel to the C-alpha (Å) |
| 5 - 16 | offsets to the residue's N and C atoms and to the previous and next C-alpha |
| 17 - 37 | logits of the 20 amino acids and one unknown class |

**Input.** The map is resampled to a 1 Å grid by an exact Fourier crop or pad and normalised to

$$x = \frac{\rho - \mathrm{median}(\rho)}{P_{99.99}(\rho) - \mathrm{median}(\rho)}$$

where $P_{99.99}$ is the 99.99th percentile of the whole map. Among the percentiles tried during development this one
gave the smallest spread of the density at C-alphas across 200 training maps. The network reads the map in tiles of
$96^3$ voxels that overlap by 24 voxels on each side; only each tile's central $48^3$ voxels are kept, so every output
voxel saw at least 24 Å of context. Tiles whose maximum is below 0.05 are skipped.

**Candidates.** Every voxel $v$ that is a local maximum of $p_{CA}$ over its $3^3$ neighbourhood and has
$p_{CA}(v) > 0.05$ gives a candidate at $\hat{x} = v + \Delta_{CA}(v)$ with score $s = p_{CA}(v)$; candidates closer
than 1.5 Å are merged, the stronger one kept.

**Training.** The targets of a C-alpha at distance $d$ from voxel $v$ are a heat map $h(v) = \exp(-d^2 / 2\sigma^2)$
with $\sigma$ = 1 voxel (1 at the nearest voxel), the five vectors at the voxels within 1.5 voxels of the C-alpha, and
the residue type. The loss is

$$L = L_{CA} + 0.5\,L_{P} + L_{vec} + 0.5\,L_{type}$$

with the CenterNet focal loss on each heat map,

$$L_{CA} = -\frac{1}{N_{+}} \left[ \sum_{h(v)=1} (1-p_v)^2 \log p_v + \sum_{h(v)<1} (1-h(v))^4\, p_v^2 \log (1-p_v) \right]$$

where density that the deposited model does not explain is left out of the negatives (the second sum), a smooth
L1 loss on the vectors and cross entropy on the type. Crops of $64^3$ voxels are turned by one of the 24 proper
rotations of the cube (never mirrored: the hand stays the model's), blurred or sharpened by a random B factor, scaled
and given Gaussian noise.

**Data.** EMDB maps between 2.0 and 4.5 Å with one fitted PDB model each, split by release date: 650 training maps
released before 2024, chosen across five resolution bins with at most one entry per 30 % sequence-identity cluster; 25
validation maps released in 2024 and 40 test maps released from June 2025 on, neither sharing a 30 % sequence-identity
cluster (RCSB entity clusters) with any training entry. The validation maps chose checkpoints, thresholds and every
setting of the later steps; every number below is measured on them unless it says otherwise.

**Weak density.** A base model trained for 60,000 updates (batch 12) was fine-tuned in four arms of 10,000 updates
each: a control (no change); *local* (smooth random fields of extra B factor and noise level across 70 % of the crops,
so that one crop holds both strong and weak density); *weak* (half of the C-alpha-centred crops drawn toward weak
density and high deposited B, and 10 % of crops taken from the map outside the model's box as negatives); and *both*
(local and weak together). At matched whole-map precision, recall within 3 Å changed as follows (25 validation maps,
residues grouped by the local resolution measured from the half maps):

| Arm, precision 0.7 | < 3 Å | 3 - 3.5 Å | 3.5 - 4 Å | 4 - 5 Å | > 5 Å |
|---|---|---|---|---|---|
| control | 0.984 | 0.907 | 0.762 | 0.497 | 0.286 |
| both | 0.989 | 0.928 | 0.830 | 0.693 | 0.539 |

At precision 0.8, *both* gained 0.075 in recall within 3 Å over the control, on all 25 maps; *local* alone gained
0.047, and *weak* alone lost at every precision. The gain is in the weak bands, and it has a price: among candidates
within 5 Å of the deposited protein, the precision of *both* is lower (0.865 vs 0.914 at precision 0.7), so its extra
candidates near the protein are more often wrong. The shipped detector is the *both* model. With the local resolution
measured again after the half maps were put on the full map's grid first, the same detector reads 0.989 / 0.927 /
0.827 / 0.683 / 0.477 in these bands (13 of the 25 maps' half maps moved).

{{code celeris.structor_nets.UNet3D}}

{{code celeris.structor_nets.candidates}}

## The second stage: keep, move and link

**Graph.** Every detector candidate with $s \geq$ 0.05 is a node. Its backbone frame $R_i$ is built from its predicted
N, C-alpha and C: $e_1$ along C-alpha to C, $e_2$ the part of C-alpha to N perpendicular to $e_1$,
$e_3 = e_1 \times e_2$. Every geometric quantity is expressed in a node's own frame, so the network is invariant to
rotations and translations of the map. The edges are the union of each node's 16 nearest candidates within 12 Å, so
every edge exists in both directions.

- **Node inputs:** the score $s$, the 21 type probabilities, the lengths of the predicted vectors to the next and
  previous C-alpha, N and C (divided by 4 Å, clipped at 12 Å), a flag for a degenerate frame; the detector's last
  decoder tensor at the candidate (24 channels, mean over $3^3$ voxels); and a $9^3$ patch of the normalised map at 1 Å
  in the node's frame, encoded by two 3D convolutions into 32 channels.
- **Edge inputs (54):** the neighbour's C-alpha, predicted next and previous C-alpha, N and C in frame $R_i$ (15
  values, divided by 4 Å); six distances between the two candidates' predicted end points and C-alphas, both ways; the
  relative rotation $R_i^T R_j$ (9 values); 16 radial basis functions of the C-alpha distance (centres 2 - 12 Å, width
  0.75 Å); and the map at 8 evenly spaced points on the segment between the two C-alphas.

**Blocks.** Node and edge inputs are embedded to 96 and 32 channels. Each of 3 blocks does sparse attention over the
node's edges with 4 heads. The attention logit of head $h$ for the edge $i \to j$ adds an edge bias and the invariant
point attention term of AlphaFold's structure module (Jumper et al. 2021): two query points $q^p_{ih}$ and key points
$k^p_{jh}$ per head, learned in each node's frame and placed in the map by the node's frame $T_i$,

$$a_{ijh} = \mathrm{softmax}_j \frac{1}{\sqrt{2}} \left( \frac{q_{ih} \cdot k_{jh}}{\sqrt{d_h}} + b_h(e_{ij}) - \frac{w_h}{2} \sum_p \Vert T_i q^p_{ih} - T_j k^p_{jh} \Vert^2 \right)$$

The values are the neighbour's state plus a term of the edge state, and value points read back in the receiving
node's frame (the point terms are left out where either frame is degenerate). A feed-forward block of 384 channels and
an edge update $e_{ij} \leftarrow e_{ij} + \mathrm{MLP}([\mathrm{LN}(e_{ij}), h_i, h_j])$ follow.

**Heads and passes.** A node head gives keep (the candidate is a residue), the 21-way type, a C-alpha shift of at most
2 Å and a frame rotation of at most 0.5 rad, both in the node's frame, and the open-end classes "end" and "unavailable"
(a neighbour that is not among the node's edges) for each side; an edge head gives the successor and predecessor logits
over the node's edges. The network runs in 2 passes with shared weights: after the first, the candidates move, and the
graph, the edge inputs and the patches are made again; the second pass also reads the first pass's node state. The
second stage has 459,506 parameters.

**Training.** The detector's candidates on 2,315 further EMDB entries released before 2024 (none sharing a 30 %
sequence-identity cluster with the validation or test entries; on the deposited model's box plus 10 Å) and on 331 of
them as whole maps, so that the network also sees false candidates far from the protein. Each deposited C-alpha is
matched one to one to a candidate within 3 Å. The loss of each pass is

$$L = L_{xyz} + 0.5\,L_{frame} + L_{succ} + L_{pred} + 0.5\,L_{keep} + 0.3\,L_{type}$$

with Huber losses on the moved C-alpha and on the N and C atoms through the moved frame, cross entropy of successor
and predecessor over the node's edges plus "end" and "unavailable", binary cross entropy of keep (unmatched
candidates in density the deposited model does not explain as protein left out) and cross entropy of the type; the
first pass counts half. 40,000 steps of AdamW; the checkpoint with the lowest loss on the 25 validation maps was kept
(step 35,000). The training code and the hyperparameters are in `training/structor/` (README.md there).

**Which inputs.** Four networks were trained, each adding one input: *geo* (geometry only, 408,046 parameters), *dens*
(+ density patch and decoder features, 428,782), *edens* (+ edge density, 429,038) and *ipa* (+ invariant point
attention, 459,506). The rule set before training: a network is kept if, against the first-stage linker (below), the
recall within 1.5 Å pooled over the weak local-resolution bands (3.5 - 4, 4 - 5, > 5 Å) gains at least 3 points, or
the link recall at the linker's link precision gains at least 5 points, with at most 1 point lost in the < 3 Å band.
On the 25 validation maps:

| At node precision 0.8 | weak-band recall 1.5 Å | < 3 Å recall 1.5 Å | link recall | weak-band chained |
|---|---|---|---|---|
| detector + linker | 0.356 | 0.964 | 0.726 | 0.176 |
| geo | 0.383 | 0.968 | 0.746 | 0.223 |
| dens | 0.384 | 0.969 | 0.753 | 0.232 |
| edens | 0.386 | 0.970 | 0.757 | 0.238 |
| ipa | 0.389 | 0.969 | 0.760 | 0.244 |

Only *ipa* passes the rule (+3.3 points in the weak bands); it is the second stage in the weight file. Most of the
gain comes from the geometry-only network; density and invariant point attention add about a point each.

**Decoding.** The final pass's moved candidates are merged when closer than 1.5 Å (the one with the higher keep
kept), and the candidates with keep at least `cut` = 0.04 are linked. The cut gives a node precision of 0.8 on the
validation maps. The cost of the link $i \to j$ is

$$c_{ij} = -\log p^{succ}_{i}(j) - \log p^{pred}_{j}(i)$$

and an open end costs $u^{out}_i = -\log \left( p^{succ}_{i}(\mathrm{end}) + p^{succ}_{i}(\mathrm{unavailable}) \right) + u$
(successor side) or the same with the predecessor's probabilities (predecessor side), with the end bias $u$ = 0.75,
chosen on the validation maps to give the link precision that the first-stage linker (below) has at $u$ = 2. The probability on edges to candidates left out (below the cut,
merged) goes to the open side. The links minimise

$$\sum_{i \to j} c_{ij} + \sum_{i\ \mathrm{open\ out}} u^{out}_i + \sum_{j\ \mathrm{open\ in}} u^{in}_j$$

with at most one successor and one predecessor per node. This is a minimum-weight perfect matching (Kuhn 1955) on a
bipartite graph of $2n$ by $2n$ nodes: candidates as sources and as targets, each with a dummy partner that stands for
its open end. A link is never taken when it costs more than leaving both ends open. Cycles, which the matching allows,
are cut at the link whose removal costs least. Following the successors gives the fragments; the register reads the
second stage's type probabilities.

{{code celeris.structor_stage2.infer}}

{{code celeris.structor_stage2.links}}

{{code celeris.structor_trace.link}}

## The first-stage linker and the map's hand

The weight file also holds the first-stage linker, a smaller graph network that reads only the detector's outputs.
It is not used to build: the hand check ([[structor]], "The map's hand") traces the helices of both hands of the map
with it, on the candidates with $s \geq$ 0.125 and with the end bias $u$ = 2, the values the check was measured with.

**Graph and layers.** Each node's neighbours are its 16 nearest candidates within 12 Å. Node features (24): the score,
the 21 type probabilities and the lengths of the predicted vectors to the next and previous C-alpha; edge features
(44): the neighbour's C-alpha, predicted next and previous C-alpha, N and C in frame $R_i$ (15 values), four
distances (from $i$'s predicted next C-alpha to $j$, from $j$'s predicted previous C-alpha to $i$, and between C and N
both ways), the relative rotation (9 values) and the 16 radial basis functions. Node and edge features are embedded to 128 and 64 channels. Each of 4 layers does
sparse attention over the node's neighbours with 4 heads, where the edge state adds a bias to the attention and a term
to the values,

$$a_{ijh} = \mathrm{softmax}_j \left( \frac{q_{ih} \cdot k_{jh}}{\sqrt{d_h}} + b_h(e_{ij}) \right), \qquad h_i \leftarrow h_i + W_o \sum_j a_{ijh} \left( v_{jh} + W_e e_{ij} \right)$$

then a feed-forward block of 512 channels and an edge update. Four heads read the result: successor of $i$ among its
neighbours or none (a softmax over $K + 1$ classes), predecessor likewise, whether the node is a real residue, and its
type. The linker has 961,770 parameters; it was trained on detector candidates of the 650 training maps with the loss
$\mathrm{CE}_{succ} + \mathrm{CE}_{pred} + 0.5\,\mathrm{BCE}_{real} + 0.3\,\mathrm{CE}_{type}$. Its links are chosen
by the matching above, with $-\log p^{pred}_{j}(i) = 20$ when $i$ is not among $j$'s neighbours and an open end
costing $-\log p(\emptyset) + u$.

**Why weak residues lose their links here.** For the 2,516 deposited links that touch a residue only the fine-tuned
detector found (25 validation maps, precision 0.7), the detector's predicted next and previous C-alpha missed the true
neighbour by a median 3.6 and 3.5 Å, and the linker made 22 % of these links; for the 27,622 links among residues that
both the fine-tuned and the base detector found, the misses were 1.0 Å and 80 % of the links were made. A weak residue
is found, but its direction vectors are too poor to tell which neighbour comes next from them alone. This is why the
second stage reads the density around each candidate and along each edge, and moves the candidates.

{{code celeris.structor_nets.graph}}

{{code celeris.structor_nets.Layer}}

{{code celeris.structor_nets.edge_costs}}

## The sequence register

**Emissions.** For fragment residue $k$ with type probabilities $q_k(a)$ (the unknown class spread over the 20 types by
the UniProtKB/Swiss-Prot composition $b$), the emission of amino acid $a$ is the log odds

$$e_k(a) = \log \left( \tilde{q}_k(a) + f \right) - \log \left( b_a + f \right), \qquad \tilde{q}_k(a) \propto q_k(a)^{1/T}$$

with temperature $T$ = 1 and floor $f$ = 0.001. A residue the detector cannot type has $\tilde{q} \approx b$ and an
emission near 0 for every amino acid: it neither helps nor hurts any position.

**States and gaps.** The fragment (length $L$, C-alphas $x_k$) is aligned to a sequence $s_1 \ldots s_M$ by a Viterbi
pass over match, insertion and deletion states, an affine-gap alignment (Gotoh 1982):

$$V_k(m) = e_k(s_m) + \max_{\delta, \kappa} \left[ V_{k-\delta}(m - 1 - \kappa) - c_{ins} (\delta - 1) - [\kappa > 0] \left( c_{open} + c_{del}\,\kappa \right) \right]$$

where $\delta - 1 \leq 2$ fragment residues are inserted (detected but not in the sequence, cost $c_{ins}$ = 3 each) and
$\kappa \leq 6$ sequence positions are skipped (missed by the detector, cost $c_{open}$ = 2 once and $c_{del}$ = 1
each). Geometry limits the skips: two matched residues $n = 1 + \kappa$ positions apart must have C-alphas within
$3.8\,n + 1$ Å, so a fragment cannot skip fewer residues than its C-alpha gap needs. Leading and trailing fragment
residues may be left out at $c_{ins}$ each.

**Both directions.** The detector's direction can be wrong, so every fragment is also aligned read backwards, at the
cost $c_{rev}$ = 2. The fragment's score $S$ is the best over sequences, directions and end positions.

**Margins and gates.** The margin $\Delta$ is $S$ minus the best other placement: another sequence, the other
direction, or the same sequence and direction ending more than $\max(L/2, 2)$ positions away. A fragment is placed
when $S \geq t_{min}$ = 5 and $\Delta \geq m_{min}$ = 2; fragments shorter than 3 residues are not aligned. Placement
is greedy by score into copies of the sequence: a fragment joins an existing copy when its sequence range overlaps no
fragment placed there, apart from at most 2 positions at one of its ends (those residues stay unplaced), and its end
C-alphas lie within reach of the copy's neighbouring fragments in the sequence ($3.8 g + 3$ Å for a sequence gap $g$;
true junctions at gaps of 1 - 5 residues lie a median 5.5 Å apart in the traces, as their end C-alphas are the least
certain), else it starts a new copy. Copies of identical sequences are therefore told apart only by where their fragments lie, or, with a stated point
group, as operator images of one subunit ([[structor]], "Copies under a stated point group"). Figure 1 shows
one alignment.

{{figure map-to-model-register "The register of one simulated fragment: 12 residues whose detector gives the right amino acid a probability of 0.3 (the rest spread at random), aligned by structor_trace.viterbi to a random 150-residue sequence. The best end position, the score and the margin are those align() reports; the dotted line is the placement gate t_min."}}

**Without a sequence.** The fragments are not aligned. Each residue is named by the second stage's most likely type and
marked as a network guess, or named ALA; the chains are numbered in trace order. A guessed name says what the density
looks like, not what the protein is.

{{code celeris.structor_trace.viterbi}}

{{code celeris.structor_trace.align}}

## Pruning, backbone and refinement

**Pruning.** A fragment is kept when any of its residues is placed in a sequence, or when it has at least `min_len`
residues with a mean score (the second stage's keep probability) of at least `min_score`. The rule in the weight file
(`min_len` 3, `min_score` 0) was chosen on the 25 validation maps among lengths 0 to 30 and mean scores 0 to 0.6. It
removes only pieces of one or two residues that are placed in no sequence, so the residues placed in the sequence do
not change; it trades recall of such pieces for precision. Most of what is removed is density the deposited model does
not explain - detergent, lipids, ligands, unmodelled tails - but not all of it: on a map at 3.72 Å more than a
quarter of the pruned residues lie within 3 Å of a deposited C-alpha (Figure 3, left).

**Backbone.** For each link between consecutive residues of a chain whose C-alphas are 2.8 - 4.5 Å apart, the
peptide's C, N and O atoms are placed from ideal trans geometry (Engh & Huber bond lengths and angles) in a plane
through both C-alphas, turned about the C-alpha to C-alpha axis in 5° steps to the angle $\theta$ that minimises
$\Vert C(\theta) - \hat{C} \Vert^2 + \Vert N(\theta) - \hat{N} \Vert^2$, the distance to the second stage's moved C and N.
Chain ends keep the predicted atoms; each residue gets a C-beta by the standard tetrahedral construction. The C-alphas
stay where the trace put them.

**Refinement.** The built model is refined with [[refinemodel]]'s real-space refinement (no rotamer search, no B
factors), side chains are built from a rotamer library where a held-out half-map test supports them (others stay
truncated), and the model is refined again with rotamers and one B factor per residue.

{{code celeris.structor_trace.prune}}

{{code celeris.structor_trace.peptide}}

{{code celeris.structor.finish}}

## A worked example on two public maps

Both maps were built by Structor with the shipped weights and their sequences given (one protein entity each), with
their half maps, on one RTX 4500 Ada GPU: EMD-36723 at 2.45 Å (box 256 at 1.064 Å, PDB 8JY8, 312 residues
per copy) and EMD-42797 at 3.72 Å (box 384 at 0.85 Å, PDB 8UYA, 904 residues per copy). Neither map was used in
training; both are validation maps. Scores against the deposited model: recall = deposited C-alphas with a built
C-alpha within 3 Å (one to one), precision = built C-alphas within 3 Å of a deposited one, chained = deposited residues
in runs of at least three built residues joined by right links, sequence coverage = deposited residues placed at the
right sequence position (any copy; strict: also the right copy). CC_mask, mean Q-score, Ramachandran statistics and
clashscore are those of Celeris's own validation ([[modelvalidate]]). The rows from the candidates to the chained share,
and the sequence coverage in any copy, follow from the networks and the register as described here. The strict
coverage was measured with a stricter junction test of the copies ($3.8 g + 1$ Å, no shared positions), and the rows
from the side chains on with restraint standard deviations of 1.5 times the measured spread ([[refinemodel]]); with the
junction test above, the right copy rose by 0.020 below 3 Å on the validation maps ([[structor]]), so these rows
can differ slightly in a build with this version.

| | EMD-36723 (2.45 Å) | EMD-42797 (3.72 Å) |
|---|---|---|
| C-alpha candidates / used by the second stage | 1538 / 1137 | 3051 / 1933 |
| fragments kept / pruned (residues pruned) | 22 / 82 (84) | 28 / 198 (198) |
| residues in the model, chains | 1053, 17 | 1735, 21 |
| residues placed in the sequence, copies found | 972, 6 | 1688, 3 |
| recall within 3 Å / precision within 3 Å | 0.992 / 0.912 | 0.958 / 0.992 |
| chained | 0.992 | 0.937 |
| sequence coverage, any copy / strict | 0.992 / 0.744 | 0.913 / 0.868 |
| side chains built (others kept truncated) | 647 (91) | 862 (572) |
| CC_mask / mean Q-score of the refined model | 0.799 / 0.621 | 0.866 / 0.493 |
| Ramachandran favoured / outliers, clashscore | 98.2 % / 0.2 %, 1.8 | 97.2 % / 0.2 %, 4.2 |
| time: detector / second stage and register / refinement and side chains | 5.5 s / 0.9 s / 67 s (75 s in all) | 10.0 s / 1.5 s / 79 s (93 s in all) |

The job writes one model per step: structor_trace.cif (C-alphas, B = 100 x the keep score), structor_pruned.cif (the
pruned fragments, chain Z), structor_built.cif (backbone and C-beta, not refined) and fitted.cif (refined). Figure 2
shows the model of both maps in a slab. On EMD-36723 the residues that are traced but placed in no sequence (poly-Ala)
and most pruned fragments lie in a ring of density around the protein that the deposited model does not cover: of its
84 pruned residues, 2 lie within 3 Å of a deposited C-alpha. On EMD-42797, 56 of 198 pruned residues do (the runs of
Figures 2 and 3). At 3.72 Å, 1688 of the 1735 built residues are placed in the sequence; of the 1681 placed residues within 3 Å of a deposited C-alpha, 1640 (97.6 %) are at the right sequence position in some copy and 1559 (92.7 %) also in the right copy. Figure 3 shows what the keep
score means and how the refined model's Q-score runs along a chain. Almost all of the time is the refinement; the
networks and the discrete steps take seconds.

{{figure map-to-model-trace "A 24 Å slab of each map (maximum along z) with the deposited C-alphas (grey), the refined Structor model's C-alphas placed in the sequence (blue) or left as poly-Ala (green), and the pruned fragments (crosses). EMD-36723 at 2.45 Å and EMD-42797 at 3.72 Å, sequences given, shipped weights."}}

{{figure map-to-model-residues "Left: the share of C-alphas within 3 Å of a deposited C-alpha by keep score (the second stage's keep probability), for the kept trace (filled) and the pruned fragments (open), score bins with at least 5 residues. Right: the Q-score of each refined residue along chain A. Same maps and runs as Figure 2."}}

## Half maps and validation

**FSC_work and FSC_free.** A model built and refined against half map 1 alone and scored against half map 2 shows
overfitting as a work FSC above the free one ([[modelvalidate]]'s `work_half`). The comparison of Structor's and
ModelAngelo's models on the held-out test maps is in the record
records/benchmarks/structor-sealed-test.md.

**Half-map agreement as a node score (not used).** The detector was run on each half map (given the full map's radial
amplitude spectrum), and each full-map candidate was scored by the weaker of its two half-map agreements (the score of
the nearest half-map candidate within 1.5 Å). As a node score this was worse than the full map's own score: at
whole-map precision 0.7, recall within 3 Å fell from 0.909 to 0.779 (25 validation maps). Half maps are used only for
side chains and for the report.

## Buildability of a map

The mean detector score of a map's trace is a cheap measure that needs no model. Whether it orders different versions
of the same data as a deposited model does was measured on 24 validation and training-side entries with half maps, each
in five versions: the deposited map, half map 1, the FSC-weighted average of the halves, its density-modified map
([[densitymodify]]), and the deposited map low-passed to 1.5 times its resolution. For every pair of versions of one
entry, the trace's mean score and the deposited model's map-model FSC 0.5 put the pair in the same order in 85.5 % of
200 pairs; against the deposited model's mean Q-score 75.4 % of 240 pairs, against its CC_mask 62.5 % of 240 pairs
(median Spearman correlation over entries 0.82 with the map-model FSC). The detector was trained on deposited, mostly
sharpened maps, so a half map or an unsharpened average lies outside its training distribution, and a lower score there
mixes missing information with that shift. This is a measurement of agreement, not a judgement of any one map.

## Comparison with ModelAngelo

Structor and ModelAngelo 1.0.13 (Jamali et al. 2024) are compared on the 40 held-out test maps (EMDB entries released
from June 2025 on, sharing no 30 % sequence-identity cluster with the training entries), with the map, its half maps
and the sequences given to both, and ModelAngelo's models scored as written and after the same refinement as
Structor's. The protocol, fixed before the run, and the results are in the record
records/benchmarks/structor-sealed-test.md.

## Register prior from a sequence-design network (inactive in this version)

Nothing in this section affects a build in this version. The weight file's settings name the builder (`stage2`); a later model would come as a
new weight file with its own builder, so a model is always built with the networks and settings it was evaluated with.

**ProteinMPNN as a register prior.** ProteinMPNN (Dauparas et al. 2022, MIT licence, frozen, no sequence given) reads a
decoded fragment's backbone and gives per-position amino-acid probabilities; the register's emission becomes
$e_k(a) + w_m (\log p_{MPNN,k}(a) - \log b_a)$. On fragments matched to the deposited chains (25 validation maps), with
a gate per resolution band chosen for register accuracy of at least 0.90 in that band, the C-alpha-only model at
$w_m$ = 0.75 raised the share of residues placed right in the 3.5 - 4.5 Å band from 0.267 to 0.382 (> 4.5 Å: 0.129
to 0.181; < 3 Å: 0.977 to 0.980), and the sequence-free type accuracy from 0.432 to 0.496. The full-backbone model
did better on these fragments (0.446 in the 3.5 - 4.5 Å band) but needs N, C and O positions that decoded fragments
below 3.5 Å do not have reliably.

The same network was then measured on whole decoded traces, with the published C-alpha weights as a reference that
does not ship with Celeris: its log-odds entered the register's emission with $w_m$ = 0.5 and the sequence-free names
(the most likely type under the map evidence times the profile). On the 25 validation maps, at the register's own
gates, the share of matched residues placed with the right type rose from 0.670 to 0.677 (paired bootstrap over maps,
95 % interval +0.003 to +0.013) with the accuracy of the placed residues unchanged at 0.976; in the 3.5 - 4.5 Å band it
rose from 0.171 to 0.188 while that band's accuracy fell from 0.878 to 0.860, and the sequence-free type accuracy rose
from 0.434 to 0.466. The gains on decoded traces are smaller than on the matched fragments above, whose chains are
longer and unbroken. Structor's setting `mpnn` runs this architecture (`structor_mpnn`, in blocks: 0.01 - 0.7 s and 0.2 -
3.3 GiB on a GPU for 870 - 30,302 traced residues) with weights trained for Celeris; no such weight file ships with this version, and without one the setting has no
effect.

## Prior art

- **Terwilliger et al. 2018** (phenix.map_to_model): automatic map interpretation of 476 maps at 4.5 Å or better; the
  median fraction of deposited residues reproduced was 71 % at 3 Å or better and 47 % at worse resolution.
- **DeepTracer** (Pfab et al. 2021): a deep network predicts atom positions and amino-acid types on the map's voxels,
  and chains are traced from them; on the same 476 maps, residue coverage rose by over 30 % over the method above.
- **EMBuild** (He et al. 2022): builds complexes from 4 - 8 Å maps by fitting predicted chain structures (AlphaFold) on a
  main-chain probability map from a convolutional network, with semi-flexible refinement and graph-based assembly.
- **EMReady** (He et al. 2023): a map post-processing network; automatic model building is used to compare processed
  versions of the same map, the idea behind the buildability measurement above.
- **ModelAngelo** (Jamali et al. 2024): a graph network over residues that combines the map, the sequence and structure,
  with an HMM sequence search; for proteins its models are of similar quality to those built by experts. Its protein
  completeness is reported by local resolution; the share of correctly built sequence that falls from about 80 % to
  about 20 % between the best and the worst map regions refers to nucleotides, not to protein.
- **Cryo2Struct** (Giri and Cheng 2024): a 3D transformer on the voxels for atoms and amino-acid types, then a hidden
  Markov model that connects the predicted atoms and aligns the sequence.
- **EMSequenceFinder** (Mondal et al. 2025): assigns the sequence to traced backbone fragments with a density network
  and a secondary-structure prior; the correct sequence ranks first for 77.8 % of 58,044 helix and strand fragments.
- **CryoAtom** (Su et al. 2026): a trunk adapted from AlphaFold2's architecture, with local attention and a 3D rotary position embedding,
  reported to build more complete models than ModelAngelo at lower resolution requirements.

Structor shares the overall plan with these methods - a voxel network for C-alphas and types, a graph over residues,
an HMM against the sequence - and differs in keeping each step separate, measured and visible, and in the size of its
networks (7.4 million parameters: detector 5.9 million, second stage 0.46 million, the linker of the hand check 0.96
million).

## Settings stored with the weights

| Setting | Value | What it changes |
|---|---|---|
| `builder` | `stage2` | The tracing step: the second-stage graph network of the weight file. |
| `thr` | 0.05 | Lowest heat-map value of a candidate (also the second stage's training floor). |
| `cut` | 0.04 | Lowest keep probability of a candidate that is linked (node precision 0.8 on the validation maps). |
| `u` | 0.75 | End bias: a larger value makes open ends dearer and fragments longer. |
| `halo` | 24 | Context voxels on each side of a detector tile. |
| `prune` | `min_len` 3, `min_score` 0 | Unplaced fragments shorter than this are set aside. |
| register | `ins` 3, `dele` 1, `dele_open` 2, `max_skip` 6, `rev` 2, `t_min` 5, `m_min` 2, `copy_slack` 3 Å, `copy_overlap` 2 | Gap costs, direction cost, placement gates and the junction test of the copies. |
| `regroup` | on | The copies of each sequence assembled again by spatial continuity on the finished model (names only). |

The hand check uses the first-stage linker held in the same file with its own values, fixed in the code
(`structor.HAND_LINKER`): candidates with a detector score of at least 0.125 and the end bias $u$ = 2. Every value was
chosen on the 25 validation maps.

## Reading the results

- **The stage models.** The trace shows what the detector and the second stage kept and linked; the pruned fragments
  show what was set aside. A residue present in the trace but missing from the refined model was not removed by
  refinement: compare the files.
- **Per residue** (structor_residues.csv): the score (column `detector_score`: the second stage's keep probability),
  the probability of the residue's named type, and how it was named (sequence, network guess, poly-Ala). Figure 3 (left) shows how the score relates to being near a deposited
  residue on two maps; the relation depends on the map.
- **Q-score and CC_mask** come from [[modelvalidate]]; a placed residue whose named type has a probability near zero is
  a register to check.

## Pitfalls

- **Wrong registers where the local resolution is worse than 3.5 Å.** On EMD-42797, 41 of the 1681 placed residues
  within 3 Å of a deposited C-alpha (2.4 %) sit at a wrong sequence position, and where the local resolution is
  4 - 5 Å, 13 of 26 do; the margin gate does not catch every such case.
- **Pruning removes real residues on weaker maps** and keeps junk on maps with strong unmodelled density (Figure 3).
- **Below 4 Å** chains break into pieces of a few residues, and few can be placed.
- **Ligands and ions** are not built. Nucleic acid is built only with `nucleic` (experimental), glycans and waters only
  as [[structor]] describes.

## References

{{refs ronneberger2015 kuhn1955 gotoh1982 engh_huber2006 afonine2018rsr pintilie2020 jumper2021 dauparas2022 terwilliger2018map pfab2021 he2022embuild he2023emready jamali2024 giri_cheng2024 mondal2025 su2026cryoatom}}
