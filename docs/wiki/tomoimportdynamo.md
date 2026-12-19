# Import from Dynamo: a Dynamo particle table as picks in 3D

## In plain words

Dynamo is another program for averaging proteins found in cells. If you have worked with it, this step brings the
positions and directions of your particles into your project.

A position means something only together with the picture it was measured in. If that picture had another size, or if
two of its directions were exchanged, the numbers still look reasonable but point to the wrong places. This step
checks what can be checked, refuses a list that fits only when two directions are exchanged, and leaves out particles
that lie outside the picture. It tells you how many those were.

## The problem

*Import from Dynamo* (TomoImportDynamo) reads a particle table of Dynamo (Castaño-Díez et al. 2012) and the list of
tomograms its rows refer to, and writes the particles as tomography picks: a position in Å in a tomogram's frame and an
orientation in Celeris's convention for each row, with Dynamo's own columns (tag, class, score, missing-wedge type and
tilt ranges) kept beside them. The tomograms' headers give each one's size and pixel size; voxels are read only for
the content check of a tomogram from outside the project linked to a tilt series (`link_check` content, the default),
which reads both volumes once, binned. Like [[tomopick]], the job holds picks; it is the entry point for a project that was processed in Dynamo. The job
is marked experimental in the dashboard.

A Dynamo table describes a particle by numbers whose meaning depends on files outside the table. Its position is in
pixels of whichever tomogram the table was made on, which may have been binned differently from the tomogram at
hand; its tomogram index refers to a separate list (.doc or .vll) whose paths may be relative or may point at files
that were not downloaded; and a tomogram written by IMOD with or without -flipyz / -rotx has its y and z axes exchanged.
Each of these errors gives positions that are numbers inside a plausible range. A crop at such positions averages
empty or wrong regions, and nothing in the averages says why. The import therefore checks every assumption it can test
from the headers, refuses a table that fits its tomogram only with y and z exchanged, and leaves out, with a count,
every row it cannot place.

## The idea in simple terms

A Dynamo table is a list of addresses written in the units of one particular map: pixel counts from the corner of one
particular tomogram. To use them, the import has to know which map they refer to and at what scale, and translate each
address into Celeris's coordinates in Å from the tomogram's centre. When the table's tomogram is not the one in the
project but a copy (binned, reconstructed elsewhere), the import compares the two volumes' contents before it trusts
that they show the same place. Every address that falls outside its tomogram is left out and counted, never moved.

## The model

**Positions.** A row's particle centre is $c = x + d$ (columns 24-26 plus the refined shift in columns 4-6) in pixels of
the table's pixel size $a_t$, measured from the outer corner of the first voxel: Dynamo's voxel $[1, 1, 1]$ is centred
at 0.5, as Dynamo's own cropping places it. In a tomogram of $n_x \times n_y \times n_z$ voxels of size $a$,
with $f = a_t / a$, the 0-based voxel coordinate of the centre and the position in Å are

$$v = f\,(x + d) - 0.5 \qquad X_i = \left(v_i - \lfloor n_i / 2 \rfloor\right) a + \delta_{iz} z_0$$

so the tomogram's central voxel $\lfloor n / 2 \rfloor$ is the origin, as for every tomogram in Celeris, with $z_0 = 0$.
Scaling $x + d$ from the corner is how Dynamo rescales a table between binnings (positions and shifts multiplied by the
same factor). The table's pixel size $a_t$ is the setting `apix`, else column 36 of the row, else the .vll file's apix
of its tomogram, else the tomogram's. The tomogram's $a$ is the setting `tomogram_apix` when it
is set (a header that differs is named in a warning), else its header's voxel size (0 and 1.0 count as not set, and an
.em file has none), else it is assumed equal to $a_t$, which the job states.

**A linked tilt series.** When the tomogram is one that a Reconstruct tomograms job of this project wrote (the same
file, with the shape that job recorded) and that job reconstructed the same alignment as the series' set, its own frame
is the series' alignment frame: $X$ is computed from $v$ as above with that job's z offset $z_0$, whatever its voxel
size. A centre-aligned tomogram at another voxel size does not share the outer corner of its first voxel with the
series' tomogram (they differ by $(a - a_s)/2$ per axis), nor does one at another z offset share its z extent, so
neither may be mapped corner to corner.

Any other file (IMOD, AreTomo, a copy) is taken as the series' tomogram (voxel size $a_s$, shape $n_s$, $z$ offset
$z_0$) or a copy of it binned from the corner: the particle keeps its distance from the outer corner of the first voxel.
In the series tomogram's voxels and frame,

$$u = \frac{(v + 0.5)\,a}{a_s} - 0.5 \qquad X_i = \left(u_i - \lfloor n_{s,i} / 2 \rfloor\right) a_s + \delta_{iz} z_0$$

Mapping centre to centre instead would move a particle by half a series voxel whenever $n_s$ is odd. The sizes must
agree within one series voxel on every axis.

**The content check.** Equal sizes do not show that a file holds the same volume in the same orientation, so its
content is compared with the series' tomogram. Both are binned to a common coarse grid, high-passed and normalised, and
their correlation over circular shifts is computed for the file read as linked, mirrored in $z$, and with $y$ and $z$
exchanged. The link is refused when a mirrored or exchanged reading scores more than 0.05 above the linked one, when
the linked correlation is below 0.35, or when the offset $d$ of the best shift exceeds $\max(3 a_f, c / 2)$ ($a_f$ the
finer voxel, $c$ the coarse one); above $\max(2 a_f, c / 4)$ the job warns. The offset is reported, never applied. With
`link_check` header only the sizes are checked and a failed comparison is a warning, for a tomogram known to be the
series' that compares badly (denoised, wedge-filled, very low contrast).

**Orientations.** Dynamo's angles $(\phi, \theta, \psi)$ = (tdrot, tilt, narot) rotate the template onto the particle.
The rotation that takes a reference point $r$ to the particle, $X + M r$, is the RELION matrix of

$$\mathrm{rot} = \psi - 90^\circ \qquad \mathrm{tilt} = \theta \qquad \mathrm{psi} = \phi + 90^\circ$$

(checked against Dynamo's own rotation of a volume for 20 random triples). It is stored as the particle
rotation with the subtomogram rotation set to the identity.

**Checks.** With $I(v; n)$ true when every coordinate of $v$ lies in $[-0.5, n_i - 0.5)$, a tomogram is refused when
$I$ fails for more than half of its rows with $(n_x, n_y, n_z)$ and holds for all of them with $(n_x, n_z, n_y)$ (y and
z exchanged, for $n_y \neq n_z$), and when it fails for all of them (with the table pixel size $a_t / 2^k$, $|k| \leq 3$, that would place
them all, when the tomogram's pixel size is known and there is one). Otherwise the rows for which $I$ fails are left
out and counted. A class or wedge type that is not a number is stored as -1 (no class) or 1 (single-axis wedge).

## A worked example

A row with $x$ = (200, 150, 60) and refined shift $d$ = (1.5, -0.5, 2.0) pixels in a table of 13.48 Å pixels, placed on
a tomogram of 6.74 Å voxels, 928 × 960 × 500, without $z$ offset: $f$ = 2, and
$v = 2 \cdot (201.5, 149.5, 62.0) - 0.5$ = (402.5, 298.5, 123.5) voxels. The position is
$X = (v - (464, 480, 250)) \cdot 6.74$ Å = (-414.5, -1223.3, -852.6) Å from the tomogram's centre.

The content check's thresholds come from a simulated series (a tomogram of 112 × 112 × 40 voxels at 12 Å, $c$ = 24 Å):
a copy, a copy binned 2× from the corner, and reconstructions with other weightings scored 0.91 to 1.00 at offsets of
0.1 Å or less; the $z$-mirrored copy 0.63 against 1.00 mirrored; another series 0.09. Its bounds were 24 and 36 Å, so a
copy shifted 30 Å was warned about and a reconstruction 60 Å higher in $z$ was refused.

## The algorithm

1. Read the table (every column kept by name) and the tomogram list. A folder is searched for a .doc or .vll file;
   .vll entries are numbered by their line order unless they carry an index option.
2. With `only_aligned`, leave out rows whose column 2 is 0. Rows whose tomogram index is not in the list are left out
   and counted.
3. For each listed tomogram: find its file (the path as written, else relative to the list's folder, then the
   table's, then its file name in those folders; rows of tomograms not found are counted), read its header, determine
   $a_t$ and $a$, compute $v$, apply the checks, and compute $X$. With `series`, a tomogram named after a series of that
   Reconstruct tomograms job is either a Reconstruct tomograms job's own tomogram of the same alignment ($X$ in its own
   frame) or another file, which must have the series' tomogram's field of view (each axis within one voxel) and its
   content (the coarse correlation above); its $X$ is then computed in the series tomogram's frame from the corner.
4. Write the picks table (one shard per Dynamo tomogram index), the list of tomograms with their path, shape, voxel
   size, series and z offset, and copies of the table and list as given.

## In the code

The checks and the conversion, per tomogram:

{{code celeris.dynamo_import.run_import}}

The centre in voxels and the angles:

{{code celeris.dynamo_io.centre_voxel}}

{{code celeris.dynamo_io.to_relion}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `table` | (none) | The Dynamo table (.tbl). |
| `tomograms` | (none) | The tomogram list: a .doc file, a .vll file or a catalogue folder holding one. |
| `apix` | 0 | The table's pixel size (Å); 0: column 36, else the .vll's apix, else the tomogram's. |
| `tomogram_apix` | 0 | The tomograms' pixel size (Å); set, it wins over the headers (0: the header's). |
| `series` | 0 | A Reconstruct tomograms job: tomograms named after its tilt series get that series' frame (0: none). |
| `only_aligned` | off | Leave out rows whose aligned flag (column 2) is 0. |
| `link_check` | content | content: a linked file from outside the project must match the series' tomogram; header: only its sizes, a failed comparison is a warning. |

## Reading the results

- The key numbers: picks, tomograms, the tomograms' voxel size and the table's when it was rescaled, and the rows left
  out because their tomogram is not listed, its file was not found, their centre lies outside it, or they were not
  aligned. Rows left out are never moved into the tomogram.
- The warnings name each rescaling with both pixel sizes, and each tomogram with rows outside it.
- The job's list of tomograms gives each Dynamo tomogram index with its file, shape, voxel size, the linked series (or
  none), the $z$ offset of its frame and how it was linked; the summary's per-tomogram table carries the content
  check's correlation and offset (`link_cc`, `link_offset_a`).

## Pitfalls

- **A tomogram with $y$ and $z$ exchanged** (IMOD output with or without -flipyz or -rotx) fits the table's positions
  only with the axes swapped; the job refuses it rather than guessing. Use the orientation the table was made on.
- **A table made at another binning.** Without the pixel size in the table or the list, set `apix`; the job names every
  rescaling it does.
- **Missing tomogram files.** Rows of tomograms not found are left out and counted; download or point the list at them.
- **A copy that is not the series' tomogram** (another reconstruction, a different crop) fails the content check; a
  denoised or wedge-filled copy of the right one needs `link_check` header.

## References

{{refs castanodiez2012 castanodiez2017}}
