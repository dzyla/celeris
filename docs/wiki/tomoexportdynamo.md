# Export to Dynamo: picks and poses as a Dynamo table

## In plain words

Dynamo is another program for averaging proteins found in cells. This step writes the positions and directions of your
particles in the form that Dynamo reads, so that you can continue there or compare the two programs.

The programs count positions differently: one from the corner of the picture, the other from its centre, and not in
the same units. Wrong positions would cause no error message, only a bad average. This step therefore writes
everything that belongs together at once, and a list that came from Dynamo and was not changed goes back as it was.

## The problem

*Export to Dynamo* (TomoExportDynamo) writes the picks and poses of a tomography job (*Pick in tomograms*, *Pick by hand
in tomograms*, *Subtomogram refinement*, *Import from Dynamo*, a download from the CryoET Data Portal or *Subtomogram
averaging (3D)*) as the files Dynamo
(Castaño-Díez et al. 2012) reads: a particle table, a tomogram list, and optionally a data folder of subtomograms and the
average. It is the counterpart of [[tomoimportdynamo]]; the two together carry a project between the programs. The job
is marked experimental in the dashboard.

A Dynamo table is read together with files that it does not contain: its positions are in pixels of one tomogram
binning, its index points into a tomogram list, and the cubes of a data folder are cut about the voxel nearest to each
position, with the rest of the position kept as a shift. Writing the numbers alone gives a table that Dynamo reads
without complaint and averages at the wrong place. The export therefore writes the table, the list and the cubes by one
rule, and carries an imported table's other columns, so that a table that went through Celeris unchanged comes back
unchanged.

## The idea in simple terms

The export translates addresses back: from Å about the tomogram's centre to Dynamo's pixel counts from the corner of the
tomogram at the table's binning. A position is split into a whole-voxel part, where Dynamo cuts the cube, and a
remainder, which goes into the shift columns, so that the import reads the same position back. Columns that Celeris did
not change are copied from the imported table as they were.

## The model

A particle's centre is $v$ in 0-based voxels of its tomogram file (the frame of [[tomoimportdynamo]]). For a table at
pixel size $a_o = r\,a$, with $r$ a whole number, the cube is cut about the voxel $c$ nearest to $v$ (a half rounds
up, as in Dynamo's cropping) and the row holds

$$x = \frac{c + 0.5}{r} \qquad d = \frac{v - c}{r}$$

so that $x + d = (v + 0.5)/r$ and the import reads back $v = r\,(x + d) - 0.5$. For any other $r$ the centre is
$p = (v + 0.5)/r$ with $x = \lfloor p \rfloor + 0.5$ and $d = p - x$, and no data folder is written. The angles are
Dynamo's $(t_{drot}, \mathrm{tilt}, n_{arot})$ of the pose $M = M_s M_p$, the inverse of the import's conversion
(rot $= n_{arot} - 90°$, psi $= t_{drot} + 90°$). The tomogram index is Dynamo's own for an imported table and the
tilt series' index plus one otherwise.

**Carrying an import's columns.** The picks' own table (the import's copy, or the last refined table of a subtomogram
averaging job) is joined on tomogram and tag. Where a row's position agrees with the table's to $10^{-3}$ voxel (and
the table is written at the imported pixel size, without a data folder, whose cubes need $d = (v - c)/r$), the
original position is written as it was; where its rotation matrix agrees with the table's to $10^{-5}$, the original
angles. Otherwise the recomputed values are written. Every other column, user columns and complex entries included,
is the original. After a multireference subtomogram averaging run, Dynamo's reference column (34) holds each
particle's class.

## A worked example

A particle at $v$ = (402.5, 298.5, 123.5) voxels of a 6.74 Å tomogram, exported at $a_o$ = 13.48 Å ($r$ = 2): the
nearest voxel is $c$ = (403, 299, 124) (halves round up), so $x$ = (201.75, 149.75, 62.25) and
$d$ = (-0.25, -0.25, -0.25) pixels, and $x + d$ = (201.5, 149.5, 62.0) = $(v + 0.5)/2$, the import's starting point.

An import followed by an export at the table's own pixel size gives every imported row back digit for digit in its
own columns; columns 36 to 41 are added as zeros (tests/test_dynamo_export.py checks the round trip on tables with user
columns and complex entries).

## The algorithm

1. Read the picks per tomogram (those of a subtomogram averaging job with their averaged flag), the tomogram files'
   headers and, when there is one, the picks' own table.
2. Compute $x$, $d$ and the angles for every pick and compare them with the table's row.
3. With `particles`, cut the cubes tomogram by tomogram about $c$ (mean removed, no normalisation or inversion,
   Fourier-binned by $r$) and drop the picks whose cube leaves the tomogram from the tables.
4. Write particles.tbl (and crop.tbl), tomograms.doc, and average.em and mask.em when the input holds a map.

## In the code

{{code celeris.dynamo_export.run_export}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `particles` | off | Also write the data folder (one .em file per particle, and crop.tbl). |
| `apix` | 0 | The table's pixel size (Å); 0: each tomogram's. Positions are rescaled. |
| `box_px` | 0 | The data folder's box (voxels at that pixel size); 0: the input's map size in Å at that pixel size, rounded to an even number of voxels (needs a map). |

## Reading the results

- The key numbers: particles, tomograms, the table's pixel size, the rows that carried an import's columns and the
  particles left out at an edge.
- The summary counts the rows that carried an imported table's columns (`carried`) and the positions and poses that
  were written as imported (`position_unchanged`, `pose_unchanged`); `skipped_edge` counts the particles left out of a
  data folder, and `renumbered` marks tags that were renumbered.

## Pitfalls

- **A pixel size that is not a whole multiple** of the tomogram's: the table is written, but no data folder, since
  Dynamo's cubes are cut on whole voxels.
- **Columns Dynamo fills when it picks** are written as defaults for picks that did not come from an import (aligned,
  averaged, class 1, and the wedge columns as ftype 1 with the tilt range of the series), and rows the import left
  out are not carried.
- **Missing or repeated tags.** The table's tags are then renumbered 1, 2, ..., and the other columns of the picks'
  own table are not carried.
- **Tomograms of different pixel sizes with a data folder.** One data folder holds cubes of one box at one pixel
  size: set `apix` to a whole multiple of every tomogram's pixel size.

## References

{{refs castanodiez2012}}
