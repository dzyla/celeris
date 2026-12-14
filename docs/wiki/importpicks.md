# ImportPicks: another program's particle locations on this project's micrographs

## In plain words

Perhaps you have already found your particles with another program. This step brings their positions into your
project, so that you do not have to search again.

That sounds simple, but programs do not always agree on how a picture is stored. One may save it upside down, or at a
different size. The positions then land on empty ice, although their number looks right. This step checks whether
there really is something at the positions, also tries them flipped, and refuses them when a flipped version fits
clearly better.

## The problem

*Import particle locations* (ImportPicks) reads particle coordinates written by another program (cryoSPARC, RELION,
crYOLO, EMAN, Topaz or a plain table), finds the project's micrograph each coordinate belongs to, converts the
coordinate to that micrograph's pixels and writes the result as picks, which [[extract]] cuts like those of [[pick]].
No particle image is read. It is the inverse of the ExportPicks job: picks exported and imported again come back at
the same coordinates.

The same movies processed by two programs give micrographs that differ in name, sometimes in pixel size (binning,
super-resolution) and sometimes in orientation: RELION reads TIFF movies with the rows in the opposite order to most
other readers, so its micrographs are the top-to-bottom mirror of those written in file row order. A coordinate is
meaningful only together with its micrograph's name, shape and row order. A wrong match, scale or mirror produces
picks on empty ice that look correct in a count but give no particles in 2D classes.

## The idea in simple terms

Laying another program's picks on your micrographs is like laying a transparency of dots over a photograph: the dots
must be scaled to the photograph's size and the transparency must not be upside down. Whether it is upside down can be
seen without knowing anything about the other program: if the dots sit on particles, the places under them are darker
than their surroundings far more often than chance; flipped over, they land on random places. ImportPicks measures
that for every way the transparency could be flipped and refuses a mapping when another fits clearly better.

## The model

A source coordinate $(x_s, y_s)$ is in pixels of the source micrograph, $x$ the column and $y$ the row in file order,
the box centre at integer pixel centres. cryoSPARC stores fractions $f_x, f_y$ of the micrograph shape $(n_y, n_x)$:
$x_s = f_x n_x$, $y_s = f_y n_y$. The project's coordinate is

$$x = s\,(x_s - \delta_x / a_s), \qquad y = s\,(y_s - \delta_y / a_s)$$

with $s$ the scale from source pixels to the project's, $a_s$ the source pixel size and $\delta$ the alignment shift in
Å when re-centring (RELION's origin and cryoSPARC's shift have the same sign: the particle's centre is the coordinate
minus the shift). The scale is the shapes' ratio $s = n_x / n_{x,s}$ when the file gives the source shape (it then holds
the same field of view whatever the stated pixel sizes), else $a_s / a$, else 1 - the same pixel size assumed,
with a warning, and refused when the coordinates' 99.5th percentile then lies beyond the micrograph (the extent never sets a
scale: picks clustered in one part of the micrographs would). A mirror then maps $y \to n_y - 1 - y$ (and $x \to n_x -
1 - x$); a transpose swaps $x$ and $y$ before scaling.

The orientation is tested on the micrographs, not assumed. Each micrograph $m$ is block-binned to about 12 pixels per
particle diameter $d$, its slow background removed, and a contrast map is computed: the mean over a disk of radius
$0.33 d$ less the mean over an annulus from $0.6 d$ to $0.9 d$, in robust standard deviations of the map over the
whole micrograph. For a candidate mapping $T$ and the picks $p$ of the checked micrographs, with $\sigma = -1$ for
particles darker than the background,

$$z_T = \frac{1}{\sqrt{N}} \sum_p \sigma\, \frac{D_m(T(p)) - \mu_m}{s_m}$$

where $D_m$ is the contrast map, $N$ the number of picks scored, and $\mu_m$ and $s_m$ the median and robust spread
of $D_m$ over all positions. Picks on particles give $z$ of several units; the same picks mirrored land at unrelated
positions and give $z$ near 0. The mapping as set is **confirmed** when its $z$ is at least 4. Another mirror image
**wins** when its $z$ is at least 4 and exceeds that of the mapping as set by at least 3, or by a quarter of its own
$z$ if that is more.

## A worked example

Figure 1 checks the true particle positions of the simulated micrograph of the [[pick]] page (150 particles of 160 Å,
2 Å per pixel), written as another program would. On the contrast map the picks as written score $z$ = 40.8; mirrored
top to bottom they score 1.7, and the other mirror images 1.1 to 4.3. The transposed images reach about 4 because the
micrograph is crowded: a random position lands on a particle often enough to lift the mean. The margin of the rule
(3, or a quarter of the winner's $z$) is there for such cases; here the mapping as written is confirmed and no other
image comes close.

{{figure importpicks-check "Left: the contrast map of a simulated micrograph (one quarter shown; particles dark in the micrograph, bright here) with the true particle positions as written (solid) and mirrored top to bottom (dashed). Right: $z$ of the picks on the contrast map for every mirror image of the mapping; the dotted line is the confirmation level. Computed with `celeris.importpicks.contrast_map`."}}

## The algorithm

1. Read every coordinate file (format from the extension and the columns) into one table: micrograph name, $x_s$,
   $y_s$, score, source shape and pixel size where given, alignment shift.
2. Match the names to the project's micrographs: identical file names; names without cryoSPARC's numeric prefix and
   the suffixes motion correction, extraction and pickers add; the EPU name; the longest name contained in the other.
   A name fitting two micrographs at a level stops the job; `name_regex` replaces these levels.
3. Map the coordinates (scale, re-centring, transpose, mirrors, offsets) per micrograph.
4. Check: on the micrographs with the most picks (until 2,000 picks, at most 500 micrographs; the dashboard's 1024-pixel
   previews, and at most 30 micrograph files for those without one; the rest are skipped), compute $z_T$ for the mapping
   as set and its mirror images. A mirror image that wins by the rule above stops the job (`check` refuse) and names
   the settings that give it. The mean contrast patch around the picks locates the particles' average centre: an offset of more than a
   fifth of the diameter is reported.
5. Drop picks outside their micrograph, keep the higher-scored of picks closer than `min_distance_a`, and write the
   picks table (positions in Å, score, kept) and one catalog row per micrograph.

## In the code

Name matching, level by level:

{{code celeris.importpicks.match_names}}

The contrast map and the check:

{{code celeris.importpicks.contrast_map}}

{{code celeris.importpicks.check_orientation}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `files` | empty | The coordinate files: one file (cryoSPARC .cs / .csg, RELION particles or coordinate .star, crYOLO .cbox / .star, EMAN .box, Topaz .txt, x y text), several separated by commas, a folder or a pattern. |
| `format` | auto | auto (from each file's extension and columns), or cryosparc, relion, cryolo, eman, topaz, text. |
| `project_dir` | empty | The RELION project folder the paths of an autopick.star start from (empty: found above the file). |
| `diameter_a` | 0 | The particle diameter (Å) for Extract's box, the duplicate distance and the check; 0: the project sample's, else 2/3 of the source's particle box (cryoSPARC / RELION particles with images), else the box width of an EMAN / crYOLO box file. |
| `source_apix`, `scale` | 0, 0 | The source pixel size, or the scale itself, when the file gives no micrograph shape; 0: from the file, else 1. |
| `flip_y`, `flip_x`, `transpose` | off, off, off | Mirror or swap the coordinates (`flip_y` for TIFF movies read in the other row order). |
| `offset_x_a`, `offset_y_a` | 0, 0 | Shift every pick after the mapping (Å). |
| `recenter` | off | Move each pick by its alignment shift to the aligned centre. |
| `outside` | drop | Picks whose centre lies outside the micrograph: drop or keep. |
| `min_distance_a` | 0 | Picks closer than this (Å) are one particle, the higher score kept; 0: half the diameter. |
| `name_regex` | empty | A regular expression finding the micrograph's name in both programs' file names; empty: automatic matching. |
| `check` | refuse | The orientation check: refuse (fail, naming the setting, when another orientation fits clearly better), warn, off. |
| `check_micrographs` | 0 | Micrographs the check reads at most (those with the most picks first); 0: 500. |
| `dark` | on | Particles darker than the background (cryo-EM): the sign of the check. |
| `preview` | off | Stop after matching and checking, and wait for *Write the picks*. |

## Reading the results

- `matched_micrographs` of `source_micrographs` names, `matched_by` per level, `unmatched_examples` and
  `ours_without_examples`: names to compare when fewer matched than expected.
- `check.png`: $z$ for each mapping (the one set marked), and the mean contrast around the picks as set and around the
  best mirror image. A compact central blob means the picks are on particles; a flat patch means they are not.
- `overlay.png`: the picks on the two micrographs with the most picks.
- `scale` and `scale_from`: a scale of 1 from the shapes means the same micrographs at the same pixel size.

## Pitfalls

- **RELION and TIFF movies.** RELION's micrographs of TIFF movies are the top-to-bottom mirror of micrographs made in
  file row order (MotionCtf with `flip_y` off). Picks from RELION on such micrographs need `flip_y`; the check says so.
- **Super-resolution sources.** Coordinates on 2x super-resolution micrographs need `scale` 0.5 when the file gives
  neither the micrograph shape nor the pixel size.
- **A weak check** (no mapping reaches $z$ 4) means the picks do not stand out on the micrographs at all: a wrong
  `diameter_a`, the wrong `dark`, or coordinates from another data set.
