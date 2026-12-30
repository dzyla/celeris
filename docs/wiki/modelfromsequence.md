# ModelFromSequence: an atomic model from sequences and a map

## In plain words

A protein is a long chain of building blocks, and their order is its **sequence**. Programs such as AlphaFold can
predict from the sequence how the chain folds. The single parts are often right, while the way the parts are arranged
is often wrong.

This step cuts a prediction into the parts that can be trusted, finds the place of each part in your map, and joins
them again. It is like a jigsaw puzzle: the piece that fits in only one place is laid first, and then the others
become easier. The result is a first atomic model to improve further, with a list of the parts that found no clear
place.

## The problem

A new map of a complex comes with the sequences of its components but no model. Structure prediction (AlphaFold;
Jumper et al. 2021) gives a model for each sequence that is usually right within a domain and often wrong between
domains: the arrangement of domains, and of subunits in a complex, depends on contacts the prediction of one chain does
not see. Fitting each whole prediction as one rigid body ([[fitmodel]]) places some domains well and leaves others out
of their density. *Model from sequence* cuts every prediction into the parts that the prediction itself considers rigid,
places each part in the map where the density says it belongs, and joins the placed parts into chains along the
sequence. It returns a starting model, every placement with a measure of how far it stands above the alternatives, and
the parts it could not place, and it can hand the model to [[refinemodel]]. Where no prediction matches the density,
[[structor]] builds the model from the map itself; [[map-to-model]] describes how. With `source` structor this job
does that instead of docking predictions: the chains are traced in the map, and the components' sequences are threaded
on them.

## The idea in simple terms

Imagine assembling a jigsaw puzzle whose pieces came from a slightly different picture. Each piece is right in itself,
but you cannot trust how the pieces were joined. So you separate them at their seams, try every piece everywhere, and
lay down first the piece that fits one place far better than any other place. That piece covers part of the picture,
which makes the remaining choices easier. Small pieces, which fit almost anywhere, are placed only next to the neighbour
they were joined to.

The picture leaves out two things: how the seams are found (from the prediction's own error estimate) and how "far
better" is measured (against the noise of the search). The next section adds both.

## The model

**Sequence to structure.** Each component's sequence is looked up in this order, and every hit found is kept as a
candidate:

1. a model of the identical sequence in the AlphaFold Protein Structure Database (AlphaFold DB; Varadi et al. 2022,
   2024), found by the MD5 checksum of the sequence;
2. the AlphaFold DB model of the UniProt accession the component names (The UniProt Consortium 2025);
3. similar sequences among the computed models the RCSB PDB holds (its MMseqs2 sequence search; Steinegger and Söding
   2017, Rose et al. 2021, Burley et al. 2023);
4. with an e-mail address (`email`), BLAST against the whole AlphaFold DB at the EMBL-EBI (Madeira et al. 2024).

Each hit is aligned to the sequence with BLOSUM62 (Henikoff and Henikoff 1992), gap open 11 and extension 1, by Gotoh's
affine-gap recursion (Gotoh 1982) with free end gaps. Its identity is identical residues over aligned residues, its
coverage aligned residues over the sequence's length, and hits are ranked by identity times coverage. An identical
sequence is often predicted for several species and UniProt entries, so ties are broken in favour of the accession the
component names, then the component's organism (from its FASTA header), then a reviewed-style accession. The chosen
model is put on the sequence: unaligned residues are removed, residues are numbered by their position in the sequence,
and a residue of another type is mutated to the sequence's (backbone kept, the ideal side chain superposed on N, CA, C,
CB).

**Confident residues.** AlphaFold reports per residue a predicted lDDT (pLDDT, 0 - 100). Residues below `plddt_min`
(70, AlphaFold's "confident" level) are removed, and confident runs shorter than 6 residues with them. The pLDDT also
gives each atom a B-factor, as phenix.process_predicted_model converts it (Oeffner et al. 2022): with $p$ = pLDDT / 100,

$$\mathrm{rmsd} = 1.5\,e^{4(0.7 - p)}\ \mathrm{Å} \qquad B = \frac{8\pi^2\,\mathrm{rmsd}^2}{3}$$

at most 300 Å². pLDDT 90 gives 12 Å², pLDDT 70 gives 59 Å².

**Rigid domains from the predicted aligned error** (Oeffner et al. 2022). The predicted aligned error (PAE) $e_{ij}$ is
the expected position error (Å) of residue $j$ when the prediction and the true structure are superposed on residue
$i$. A pair with a low error in both directions moves together. The confident residues form a graph with an edge for
every pair with $\max(e_{ij}, e_{ji}) < c$ (`pae_cutoff`, 5 Å), of weight $w_{ij} = 1/\max(e_{ij}, e_{ji})$. Domains
are the groups (communities) of residues that maximise the modularity (Newman and Girvan 2004)

$$Q = \sum_c \left[ \frac{L_c}{m} - \gamma \left( \frac{d_c}{2m} \right)^2 \right]$$

with $L_c$ the edge weight inside community $c$, $d_c$ the sum of its residues' weighted degrees, $m$ the total edge
weight and $\gamma$ = 0.5 the resolution (below 1: fewer, larger domains). $Q$ compares the weight inside each domain
with what a random graph with the same degrees would put there. The maximum is found by greedy agglomeration (Clauset,
Newman and Moore 2004) of blocks of 4 consecutive residues; boundary residues are then moved one at a time when that
raises $Q$ (the move gain of Blondel et al. 2008), and pieces shorter than 8 residues inside another domain's stretch
join the domain they are linked to most. Without a PAE (a deposited structure, a file without one) the model's own
structural domains are used (spectral clustering of its C-alpha contact graph, as [[modelmorph]] finds bodies). Domains
of fewer than `min_residues` (25) residues are left out.

Figure 1 shows the rule on a simulated prediction of 240 residues: three domains of confident residues joined by a
flexible linker, with a disordered tail. Within each domain the PAE is 2 - 3 Å; between the first domain and the
others it is about 20 Å, so the first domain may lie anywhere relative to them. The second and third domains pack
loosely, with errors near 10 Å between them, above the 5 Å cutoff: they are two domains, placed in the map
separately. The linker and the tail fall below pLDDT 70 and are removed; the five confident hinge residues between the
second and third domains join the third.

{{figure modelfromsequence-pae "Rigid domains of a simulated prediction. Left: the predicted aligned error of every residue pair, with the three domains found by the modularity rule (`pae_cutoff` 5 Å) outlined. Right: the pLDDT per residue, the `plddt_min` cut, and the confident residues coloured by domain. The prediction is made up (fixed seed); the domains are computed with `celeris.fragments.pae_domains`."}}

**A placement's significance.** Each domain (a *fragment*) is searched as [[fitmodel]] searches a model: every rotation
of a super-Fibonacci grid, every translation by FFT (local correlation in the fragment's envelope; Roseman 2000, Alexa
2022), the best peaks refined by correlation about the mean. The noise is the spread of the per-rotation search scores
(median $m$, $\sigma = 1.4826\,\mathrm{MAD}$), and a candidate with refined correlation $s$ has

$$z = \frac{s - m}{\sigma}$$

and a gap $g = z - z_r$ above its best rival $r$, the best candidate of the same fragment that overlaps it nowhere
(C-alphas within 3.5 Å, a share over 10 %). A fragment with $k$ copies still to place compares with its $k$-th rival,
since the first $k - 1$ may be the other copies. In a map with a point group (the map job's symmetry, used when the map
holds it about the box centre), candidates on a symmetry copy of the best one are further copies, not rivals. A
placement is accepted at $z \geq$ `z_min` (5) and $g \geq$ `gap_min` (1), and only in density: at least 40 % of its
envelope points must lie above the map's mean plus one standard deviation at the search resolution. That test is
needed because the noise comes from unrefined per-rotation scores, so a fragment refined onto noise can still reach a
high $z$.

The searches run at 1.5 times the map's resolution, between 5 and 8 Å (the map's own resolution when that is coarser).
A coarser search loses small or helical domains that have no distinct shape at that resolution: in the 3.4 Å map of
γ-secretase (EMD-3061), the seven-helix subunit APH-1A had no search peak at its place at 8 Å and scored $z$ = 34.7
(the next placement 5.3) at 5 Å ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/modelfromsequence-orders.md)).

**Placement as matching pursuit** (Mallat and Zhang 1993). Each round, the single best acceptable candidate of any
fragment is placed, and the density its atoms explain is set to the solvent level. Every other fragment's candidates are
then checked again: removed when they overlap the new placement, re-scored in the masked map when they lie within 6 Å
of it, searched for again in the masked map when none is left. The rounds end when no candidate passes. Placing the most
significant candidate first matters because each placement takes density away from the others.

**Links along the sequence.** Two domains of one chain are linked where one ends and the next begins. With $g$ the
difference of the two end residues' numbers ($g = n + 1$ for $n$ residues missing between them), the two ends can be
at most

$$r(g) = 3.8\,\mathrm{Å} \cdot \max(1, g) + 4\,\mathrm{Å}$$

apart (3.8 Å per residue step of a fully extended chain, plus the ends' own placement error). Placed copies of linked
domains are paired into chains by the Hungarian assignment (Kuhn 1955) on these distances. Fragments under 50 residues
fit too many places to be searched freely: they are placed only where a link lets them lie, by a search inside a sphere
of radius $r(g)$ about the placed neighbour's end, accepted at $z \geq$ `z_link` (3) and the gap. Finally all placements
are refined together at the map's resolution, maximising the correlation weighted by each fragment's residues, with the
links as springs beyond their reach and clashes of C-alphas between placements penalised.

**The hand.** The three largest fragments are searched in the map and in its mirror image, and the hand with the larger
sum of best $z$ is used for every fragment ([[fitmodel]] explains why a map can have the wrong hand).

**Order assign (experimental).** A shape search cannot tell apart two subunits of the same fold; their sequences differ.
Order assign adds to each candidate's $z$ a registration score: whether the side-chain density at each residue follows
the residue's size (both first corrected for the residue's burial), measured against the same candidate with the
residue sizes shuffled within burial quartiles (maps at 4.6 Å or finer, fragments of at least 20 residues). It then
chooses one set of placements for all fragments by an integer programme: no overlaps, at most the component's copies
per fragment, consecutive placed fragments of one chain within reach of each other. On the public benchmarks it placed
no more fragments correctly than order joint, which is the default.

## A worked example

The TFIIH core complex (EMD-0452, 3.7 Å; deposited model PDB 6NMI) has 8 protein components. Their AlphaFold DB models,
cut at pLDDT 70 and by their PAE, give 23 fragments; counting the copies, the deposited model contains 21 fragment
copies to place. The searches run at
$1.5 \times 3.7 = 5.55$ Å. Placed largest-first in a fixed order (`order` sequential), 14 of these 21 land
within 3 Å C-alpha RMSD of the deposited chains; placed most-significant-first (pursuit), 17; with the link searches and
the joint refinement (joint, the default), 18, with 2 wrong (both next to their places, at 3.01 and 3.86 Å RMSD). On
*E. coli* RNA polymerase (EMD-8586, 4.4 Å; PDB 6ALH) the three orders place 10, 11 and 12 of 12, none wrong. Where every
chain is a single rigid domain (β-galactosidase, EMD-5995, PDB 3J7H), the three orders place the same fragments and the
whole prediction fitted rigidly is as good. The counts are those of the [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/modelfromsequence-orders.md); the
[benchmark page](https://github.com/dzyla/celeris/blob/main/docs/model-from-sequence.md) has the full tables.

ModelFromSequence is experimental. On 19 public EMDB entries of seven kinds (single-particle maps at 2.58 - 3.64 Å
released May - August 2026, scored against their deposited models, from the deposited sequences), 103 of the 113
fragments it placed lay within 3 Å of a deposited chain of their entity (precision 0.91), and 103 of the 141 requested
fragment copies were placed correctly (recall 0.73); on 4 of the 19 entries it placed nothing ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/model-benchmark.md), the repeat
the data file records/data/model-benchmark-044.json holds). Check
every placed fragment against the map.

Two numbers of the link rule: two domains with 10 unmodelled residues between them ($g$ = 11) may have their ends up
to $3.8 \times 11 + 4 = 45.8$ Å apart; two domains that follow each other directly ($g$ = 1), up to 7.8 Å.

## The algorithm

1. The components: the sample's (Project > Sample, *Add FASTA…*; `components` chooses among them), or the job's
   `fasta`; protein components with a sequence.
2. A structure per component: `structures`, else the one chosen in the sample (*Find structures*), else (`find`) the
   best hit of a lookup when the job starts. AlphaFold DB models come with their PAE matrix; both are cached with the project's models.
3. Fragments: each model on its sequence, its confident residues, its PAE domains.
4. The hand, from the three largest fragments.
5. Every fragment of at least 50 residues searched once; then placements by `order`: joint (pursuit, links,
   link-restricted searches, joint refinement; the default), assign (experimental), pursuit, or sequential (largest
   fragment first, never revisited).
6. The placed domains assembled into chains numbered as the sequence, morphed into the map (`morph`), and written with
   the fragment table, the model-vs-map report ([[modelvalidate]]) and, with `refine`, a [[refinemodel]] job queued on
   the model.

## In the code

The sequence alignment that ranks the hits:

{{code celeris.seqfind.align}}

The confident residues and the domains from the PAE (the graph, the greedy modularity and the boundary moves):

{{code celeris.fragments.confident}}

{{code celeris.fragments.pae_domains}}

{{code celeris.fragments.greedy_modularity}}

One fragment's search, its resolution, and the link reach:

{{code celeris.fragfit.search}}

{{code celeris.fragfit.search_resolution}}

{{code celeris.fragfit.reach}}

The hand from the largest fragments:

{{code celeris.fragfit.choose_hand}}

## Settings

The map comes from the map input (any job with a map), or from `map_path`.

| Setting | Default | What it changes |
|---|---|---|
| `source` | predicted | predicted: predicted or deposited structures docked into the map (this page); structor: the chains traced in the map by [[structor]], with these sequences threaded on and the model refined in the job; the structure, fragment, placement and morph settings are then not used, and the map's resolution must be known. |
| `components` | (empty: all) | The sample's components to build (names); empty: every protein component with a sequence. |
| `fasta` | (empty) | A FASTA text or file instead of the sample's components: one component per entry, copies from `copies=N` in a header (else 1). |
| `structures` | (empty) | A structure per component over the sample's choice: `name=AF-P00722-F1` (an AlphaFold DB id), `name=PDB 1ABC.H` (a deposited chain) or a model file (a PAE JSON beside it with the same name and the ending `_pae.json` is read too). |
| `find` | on | Components without a chosen structure: look one up when the job starts (AlphaFold DB, RCSB; a network call). |
| `email` | (empty) | An e-mail address: also BLAST the whole AlphaFold DB at the EBI (its terms of use ask for one); with an address the search runs for every component looked up, whatever the other lookups found. |
| `cls` | 0 | For a map input with classes: the class (1-based); 0: the class with most particles. |
| `map_path` | (empty) | An .mrc file instead of the map input. |
| `resolution_a` | 0 | The map's resolution. 0: the map job's, else 4 Å (with `source` structor a map without a resolution is refused). |
| `plddt_min` | 70 | Residues below this pLDDT are left out (loops, termini, disorder). |
| `pae_cutoff` | 5 Å | Residue pairs with a PAE below this are linked in the domain graph. Larger: fewer, larger domains. |
| `min_residues` | 25 | Domains smaller than this are left out: too small to place alone. |
| `order` | joint | joint (default), assign (experimental), pursuit, sequential (above). |
| `z_min` | 5 | A placement is accepted at this z above the search's noise ... |
| `gap_min` | 1 | ... and this many σ above the fragment's best rival site. |
| `z_link` | 3 | The z a fragment needs where its placed sequence neighbour lets it lie (joint, assign). |
| `search_res_a` | 0 | The searches' resolution. 0: 1.5 times the map's, within 5 - 8 Å, never finer than the map. |
| `check_hand` | on | Search the mirrored map too (the largest fragments decide the hand). |
| `region` | (empty) | Place fragments inside this mask only (a Create mask job or an .mrc file). |
| `morph` | morph | morph: the assembled model's rigid bodies and a smooth shift field pulled into the map, the geometry relaxed ([[refinemodel]]'s morph); off: the placed domains as they are. |
| `morph_resolution_a` | 0 | The morph's resolution. 0: the larger of 8 Å and twice the map's resolution. |
| `refine` | on | Queue a Refine model in map job on the assembled model. |
| `validate` / `q_scores` | on / on | The model-vs-map report ([[modelvalidate]]), with Q-scores. |

## Reading the results

- **The fragment table** (the page's *Fragments* tab, fragments.csv): every fragment placed, partly placed (some
  copies) or not placed, with the reason: its best remaining z under `z_min`, a gap under `gap_min`, or small and
  without a placed neighbour. Unplaced fragments are never forced in.
- **z and gap** say how far a placement stands out. A large z with a small gap means two places fit about equally
  well: check it. Placements found by a link search are marked as such.
- **B-factors** of the model are its fragments' confidence (from the pLDDT): *Colour by confidence* colours the model
  by them.
- **The hand.** When the mirrored map fits better, the model is placed in the mirrored map (map_fitted_into.mrc) and
  the job warns; flip the map's hand ([[volumetools]]).
- **Pieces in one chain that the links do not join** are named in the warnings: one of them is in the wrong place.
- AlphaFold DB models are released under CC-BY 4.0; the model files the job writes say so in their headers.

## Pitfalls

- **Small domains without a placed neighbour** (under 50 residues) are never searched on their own. A component that is
  mostly disordered in the sample yields fragments with no density; they are listed as not placed.
- **Predictions whose rigid parts are not rigid in the complex.** A domain-swapped oligomer or a subunit that changes
  shape on binding is placed only as well as its predicted shape fits: in TRPV1 (EMD-5778, PDB 3J5P) a 203-residue
  fragment fits each of the four copies at z 18 but 5.4 Å C-alpha RMSD from the deposited chains. Check such
  placements and refine.
- **Similar subunits.** Helix bundles of similar shape in a large complex can take each other's places with a high z
  and a gap above 1: the z and gap tests compare shapes, not sequences. A placement whose sequence neighbours lie far
  away is suspect.
- **Regions of low local resolution** have no fragment that stands out; they stay unplaced.
- **Components without a model** in the AlphaFold DB, the RCSB computed models or (with `email`) BLAST are listed as
  not built.

## References

{{refs jumper2021 varadi2022 varadi2024 uniprot2025 steinegger_soding2017 rose2021 burley2023 madeira2024 henikoff1992 gotoh1982 oeffner2022 newman_girvan2004 clauset2004 blondel2008 roseman2000 alexa2022 mallat_zhang1993 kuhn1955}}
