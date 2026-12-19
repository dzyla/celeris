# HelicalSymmetry: candidate helical symmetries from segments, a map, or both

## In plain words

Some proteins assemble into long threads in which every copy sits a little higher and a little further round than the
one before, like the steps of a spiral staircase. Two numbers describe the whole thread: how far up the next copy
sits, the **rise**, and how far round, the **twist**.

With the right two numbers, thousands of copies can be averaged and the map becomes sharp. With wrong ones, different
parts of the protein are averaged on top of each other, and the map can look good and still be wrong. This step
proposes candidates from the pictures, from a first map, or from both. You choose, and the refined map has to confirm
the choice: at high resolution, the protein chain and its side chains must look like a protein.

{{demo helix "Find the symmetry of tobacco mosaic virus. Left: a helix with your rise and twist, one subunit in yellow and the next in orange. Middle: its picture from the side. Right: the strength of the waves in such a picture, on the left half for the virus, mirrored, and on the right half for your helix. The lines are called layer lines. The virus is simplified to a few blobs per subunit, without noise, with the published rise of 1.41 Å and twist of 22.03°."}}

Three things to try:

1. **Change the rise, then the twist.** The height of the lines follows from how far one turn climbs, and both numbers
   change that.
2. **Bring the lines on both sides to the same heights.** Many pairs of rise and twist do this. Only one pair also
   gives the lines the same shape. This is why wrong symmetries can look so convincing.
3. **Show the answer.** Then change the twist by half a degree and see how quickly the match is lost.

The pattern cannot tell a right-handed helix from a left-handed one, because both give the same lines. That has to be
decided from a map.

## The problem

A helical refinement needs the helical symmetry before it starts: the **rise** $p$ (Å per subunit along the axis), the
**twist** $\Delta\phi$ (degrees per subunit about it) and the point group about the axis ($C_n$, or $D_n$ with 2-fold
axes across the filament). When the symmetry is not known, three kinds of evidence can propose it, each from different
data and each with its own blind spots:

- the **layer lines** of the filament's power spectra ([[helicalindex]]): available from the first 2D classification,
  but blind to the hand, and lattices of one pitch whose Bessel orders differ by one put lines at the same heights;
- the **class averages** themselves ([[helicalscan]]): their phases tell such lattices apart, still without the hand;
- a **3D map** of the filament refined without symmetry ([[helicalsearch]]): it shows the hand and the point group,
  but only rises coarser than its resolution.

**HelicalSymmetry** (*Helical symmetry*) runs whichever of these the inputs allow and lists their candidates side by
side. From filament segments (a 2D classification, a selection of its classes, or their extraction) it indexes the
layer lines of the sum of their power spectra and, for a classification, scans the class averages over the rise and
twist window. From a map it indexes the layer lines of the map's side views and searches the map's cylindrical
autocorrelation; candidates from layer lines (of these segments, of the map, or of an earlier HelicalSymmetry job given
as the `index` input) join that search. The job proposes; the user chooses one candidate on its page, and from then on
the job is the `helix` input of a helical refinement. With a map searched and nothing chosen, the job holds the map
search's best family. Helical work is experimental in Celeris.

Each method also exists as a job type of its own, HelicalIndex, HelicalScan and HelicalSearch; these are not offered
in the New job list (their jobs open, rerun and copy, and the Python API and MCP still make them). Each method here
runs the same code with the same settings as its own job type, so the numbers on their pages hold for this job. One
default differs: the shared rise window reaches 30 Å, where HelicalScan alone stops at 20 Å.

## The idea in simple terms

Each method is a different witness. The power spectrum says which spacings repeat along the filament; the class
averages say where the density sits within one repeat; the map says how the subunits are arranged in 3D. A candidate
that several witnesses list independently is more credible than the best of one witness alone. The page's table
therefore puts every method's candidates in one list and marks, for each candidate, the other methods that found the
same lattice (with the hand set aside, since only a map shows it).

## The model

All three methods test the same statement: the filament is unchanged by the screw operation that turns it by
$\Delta\phi$ about its axis and moves it by $p$ along it, combined with the point group about the axis. Under that
screw, the Fourier transform of the filament is confined to layer lines at heights

$$Z = \frac{n\,\Delta\phi}{360\,p} + \frac{m}{p},$$

each carrying a Bessel function $J_n$ whose first maximum lies at a radius set by the filament's radius (Klug, Crick
and Wyckoff 1958). The layer-line index reads the heights and the radii of the observed lines and ranks the lattices
$(p, \Delta\phi, C_n)$ that explain them. The scan scores how well each lattice predicts one view of a class average
from the others (DeRosier and Moore 1970; Desfosses et al. 2014). The map search scores the correlation of the map with
its copy moved by $k$ screw steps, $k = 1 \ldots K$ (He and Scheres 2017; Diaz et al. 2010). Their models and scores
are those of [[helicalindex]], [[helicalscan]] and [[helicalsearch]].

The methods share one window: $p$ from `rise_min_a` to `rise_max_a`, $\Delta\phi$ from `twist_min_deg` to
`twist_max_deg`, and `point_group`. Layer lines and the scan see $|\Delta\phi|$ only: the scan takes the twist's size
over the window (a window $[a, b]$ that contains 0 becomes $[0, \max(-a, b)]$), and both read $D_n$ as $C_n$, because
a $D_n$ filament's projections show the $C_n$ lattice.

## The algorithm

1. **Segments, layer lines**: the sum of the segments' power spectra (the classification's stored spectra, or computed
   from the images on a grid with Nyquist `res_a`), its layer lines indexed and the lattices ranked, by consensus of all
   segments and the largest classes (`consensus`).
2. **Segments, scan** (`scan` automatic: when the segments are a 2D classification or a selection of its classes): the
   class averages, Fourier-cropped to `scan_res_a`, scored over the window; when `res_a` is 0 the scan reads the same
   spectra as step 1.
3. **Map, layer lines** (`map_layer_lines`): the map's axis put on z (`axis`), side views at `azimuths` angles, their
   mean power spectrum indexed as in step 1.
4. **Map search** (`map_search`): the map's axis found and put on z, the cylindrical autocorrelation searched over the
   window, candidates grouped into families (a screw and its multiples) and scored a second time by real-space models
   against random screws (`model_score`); the best `index_candidates` layer-line candidates of step 1 and of the
   `index` input (its chosen symmetry first) join the search, each in both hands. The map's own layer lines (step 3)
   are shown and do not enter the search, so a search of a map alone computes what [[helicalsearch]] computes on it. With `then_refine`, the helical
   refinement is queued when the search ends.

Each step writes the files of its earlier job type; a method that fails in automatic mode (a scan without class
averages) is reported as a warning and the others stand.

## In the code

{{code celeris.helsymjob.run_helical_symmetry}}

{{code celeris.helsymjob.scan_twist}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `segments` (input) | | Filament segments: a 2D classification, a selection of its classes, or their extraction. |
| `map` (input), `map_path` | | A map of the filament, or an .mrc file. |
| `index` (input) | | An earlier HelicalSymmetry job whose chosen symmetry and layer-line candidates join the map search. |
| `rise_min_a`, `rise_max_a` | 1, 30 | The rise window (Å), for every method. |
| `twist_min_deg`, `twist_max_deg` | −180, 180 | The twist window (°); layer lines and the scan take its size. |
| `point_group` | search | One known group, or search: $C_n$ up to `cn_max` (and $D_n$ in a map). |
| `cn_max` | 0 | The largest $C_n$; 0: each method's own (6 for layer lines and the scan, 12 for the map search). |
| `radius_a` | 0 | The filament's outer radius (Å); 0: from the picking, the class averages or the map. |
| `scan` | auto | Scan the class averages: auto, on, off. |
| `map_layer_lines`, `map_search` | on, on | Index the map's layer lines; search the map. |
| `index_candidates` | 6 | Layer-line candidates of the segments and of the `index` input that join the map search (each in both hands). |
| `then_refine` | off | Queue the helical refinement after a map search: fine, coarse_first, lattice or auto ([[helicalsearch]] says what each does). |

The other settings are those of the three methods, with the same meaning: `res_a`, `consensus`, `coarse_res_a`,
`azimuths`, `azimuth_groups` ([[helicalindex]]); `scan_res_a` (the scan's `res_a`), `max_classes`, `n_keep`,
`max_scored`, `whiten` ([[helicalscan]]); `cls`, `axis`, `lowpass_a`, `inner_radius_a`, `z_fraction`,
`z_percentage`, `n_candidates`, `maps`, `halves`, `model_score`, `model_null`, `layer_line_candidates`,
`coarse_rise_a`, `coarse_twist_deg`, `coarse_k` ([[helicalsearch]]).

## Reading the results

- **The held symmetry**: the one chosen on the page, else (with a map searched) the map search's best family; *Use in
  refinement* opens a helical refinement with this job as its *Helical symmetry from* input.
- **All candidates** (the first tab): every method's candidates, each with the method, its rank there, rise, twist (±|twist| for
  layer lines and the scan), pitch, that method's own measure (share of the lines explained; scan score and its error;
  map score, peak coverage and the symmetrised map's correlation) and the other methods that list the same lattice.
  *Choose…* stores a candidate as the job's symmetry; *Lattice start…* opens a helical refinement of the segments from
  a cylinder carrying it.
- **The other tabs**: *Layer lines* (the spectra, their index, the map with its axis on z), *Scan* (the scan's candidates
  with their ambiguities, its landscape), *Map search* (the score landscape, families, model scores, symmetrised maps).

## Pitfalls

- **Agreement is not proof**: the layer lines and the scan read the same segments, so their agreement is weaker
  evidence than agreement with a map. A lattice of the same pitch with Bessel orders shifted by one can top both.
- **The hand**: only the map search gives the sign of the twist, and an ab initio map has an arbitrary hand.
- **Rises below the map's resolution** cannot be found in the map; the layer lines or the scan may still list them.
- **Multiples**: every method can rank a multiple of the true screw high; prefer the generator of a family.

## References

{{refs klug1958 derosier_moore1970 desfosses2014 he_scheres2017 diaz2010}}
