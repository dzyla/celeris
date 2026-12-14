# WarpTools tilt-series geometry: black-box specification (2026-12-11)

Purpose: a specification from which an implementer can write, without any other source, (1) the forward model
"3D point -> 2D position in tilt i" of a Warp tilt-series XML and (2) the evaluation of its deformation grids
(GridMovementX/Y, GridVolumeWarpX/Y/Z, GridAngleX/Y/Z), plus the pixel conventions that connect them to images and
tomograms.

Provenance (clean room): every rule below was obtained by running WarpTools and measuring its outputs, or taken from
its user documentation and `--help` texts. No Warp / M / WarpTools source, decompiled code or Celeris Warp code was
read. Data: simulated marker tilt series only (no experimental data).

Measured program: WarpTools 2.0.0 (conda package `warp 2.0.0dev41`, channel warpem). Other versions: not measured.

Files:
- `scripts/warp_blackbox/`: `simulate.py` (marker series), `prepare.sh` (import into WarpTools), `evalmodel.py`
  (edit XML copies, run `ts_eval_model`, parse), `run_experiments.py` (eval cases, round 1), `run_extra.py` (round 2: disabled minimum-dose tilt, large GridAngle,
  shuffled node order), `run_ties.sh` (tomogram size at ties), `fixture_facts.py` (checks read from the fixture file
  alone), `analyze.py` (residuals,
  fixture file), `alternatives.py` (competing rules scored), `validate_images.py` + `run_validation.sh` (image-level
  checks through `ts_reconstruct` / `ts_export_particles`), `import_rules.py` (`ts_import`, `ts_import_alignments`),
  `forward_model.py` (reference model written from this spec), `check_fixtures.py` (tests any model against the
  fixtures), `locate.py` (Gaussian marker fits), `configs/` (series and parameter sets), `probes/` (the exploration
  probes whose numbers are quoted below as single measurements; `WARPBB_WORK=WORK python probes/pNN_*.py`).
- `records/data/warp-blackbox-fixtures.json`: 134 measured cases (3D points + XML parameters -> 2D
  positions and particle orientations per tilt, with tolerances), the image-level validation records, the
  alternative-rule scores and the import rules. `python scripts/warp_blackbox/check_fixtures.py FIXTURES
  --model module:function` tests an implementation; the reference model passes 134 / 134.

Main instrument: `WarpTools ts_eval_model` ("Map 3D positions to sets of 2D image coordinates considering a tilt
series' deformation model"). Input: STAR with `_tomoCenteredCoordinate{X,Y,Z}Angst`. Output per point and used tilt:
`_centeredCoordinate{X,Y}Angst`, `_angleRot/_angleTilt/_anglePsi`, `_defocusU/V/Angle`. Printed with 4 decimals, so
position agreement is limited to ~1e-4 A. Section 7 shows that `ts_reconstruct` and `ts_export_particles` use the same
geometry on real pixels.

Series used (simulated, 2.0 A/px raw images, Gaussian markers sigma 6 A, dose-symmetric acquisition):

| ID | image px | tomo_dimensions px | tilts | use |
|---|---|---|---|---|
| g0 | 1024 x 1024 | 1024 x 1024 x 400 | 41, -60..60 step 3 | eval cases, even-size centre |
| g1 | 1024 x 768 | 1500 x 1200 x 300 | 38, -60..51 step 3 | eval cases (image != tomogram size), import rules |
| g0odd | 1023 x 1001 | 1023 x 1001 x 401 | 41 | odd-size centre, binning |
| g2-g5 | 1152 x 1024 | 1300 x 1100 x 300 | 41 | images rendered with the model of this spec; reconstruction + export |

## 1. Frames, units, pixel conventions

All lengths in the XML are Angstrom; all angles degrees. Image size in Angstrom: `W = width_px * apix`,
`H = height_px * apix` of the raw tilt images (unbinned pixel size of the settings). Tomogram size in Angstrom:
`D = (DX, DY, DZ) = tomo_dimensions * apix` (settings `--tomo_dimensions`, unbinned pixels). These settings-derived
values are what the grid normalisations use (sections 3, 4). The XML attributes `ImageDimensionsAngstrom` /
`VolumeDimensionsAngstrom` are not used for them: `ts_import` and `ts_eval_model` left them `0, 0` / `0, 0, 0`,
`ts_import_alignments` wrote `2048, 1536` / `3000, 2400, 1` for g1 (image size; tomogram X, Y and 1), and
ts_eval_model gave the same positions and orientations (residual 0.0003 A, rotations 8e-7, movement, volume-warp and
GridAngle ramps) with `0, 0` / `0, 0, 0`, with those written values, and with `1000, 800` / `1000, 1000, 100` (probe p13;
fixture `observations.xml_dimension_attributes`).

1.1 3D centred coordinates `P = (X, Y, Z)`: Angstrom relative to the tomogram centre (ts_eval_model input).

1.2 Tomogram voxels. A reconstruction at pixel size `a` has `N_c = 2 * round(D_c / (2 a))` voxels per axis c (MRC
x fastest; z = slowest). Voxel index (value at integer index = voxel centre):

    v_c = (P_c + D_c / 2) / a          equivalently  P_c = v_c * a - D_c / 2

The centre is at `D_c / 2`, not `N_c a / 2`; they differ when `D_c / a` is not an even integer.
Evidence (marker fits, residual = fitted voxel - rule, in A, 25 markers each; validation records "centre convention"):

| series, a | N (x, y, z) | rule residual mean / max abs (A) | `D/2 - N a/2` (x, y, z), A: offset an `N/2` centre would show | measured offset vs `N/2` (A) = column 4 + residual mean |
|---|---|---|---|---|
| g0, 4 A | 512, 512, 200 | <= 0.001 / 0.04 | 0, 0, 0 | 0.00, 0.00, 0.00 |
| g0odd, 2.5 A | 818, 800, 320 | <= 0.05 / 0.07 | +0.5, +1, +1 | +0.55, +1.00, +0.98 |
| g0odd, 3 A | 682, 668, 268 | <= 0.02 / 0.10 | 0, -1, -1 | +0.01, -1.02, -1.00 |
| g0odd, 4 A | 512, 500, 200 | <= 0.04 / 0.11 | -1, +1, +1 | -1.01, +1.00, +0.96 |
| g0odd, 6 A | 340, 334, 134 | <= 0.10 / 0.45 | +3, -1, -1 | +3.04, -1.04, -0.90 |

Rounding: `round` is round-half-to-even. Ties (`D / 2a` exactly half-integer) in 10 axes: 170.5 -> 170 (above),
and (`run_ties.sh`, settings tomo_dimensions at 2 A raw pixels; fixture `observations.tomogram_size_ties`) at 6 A
171.5 -> 172, 172.5 -> 172, 67.5 -> 68; at 4 A 256.5 -> 256, 257.5 -> 258, 100.5 -> 100; at 8 A 128.5 -> 128,
129.5 -> 130, 50.5 -> 50 (voxels = twice these). Rounding half down fails on the odd floors (171.5, 67.5, 257.5,
129.5), half up on the even floors.

1.3 Image coordinates. With the raw image's pixel size `apix`, column index `col` (fastest MRC axis) and row index
`row` (MRC storage order, first row = 0), the centred image coordinate (ts_eval_model output) is

    x = (col - width_px / 2) * apix,   y = (row - height_px / 2) * apix        (width_px / 2 may be half-integer)

`col`, `row` are zero-based and an integer index is the centre of that pixel (same for voxels in 1.2).

No y flip between the MRC row order and y. Evidence: markers rendered with this rule reconstruct at the 1.2 positions
for even (1024 x 1024) and odd (1023 x 1001) images (table above), and the 2D exports of section 7 (1152 x 1024)
centre on them to 0.0146 px (largest recorded offset).

1.4 Particle STAR coordinates for `ts_export_particles` (`rlnCoordinateX/Y/Z`, pixels at `--coords_angpix a_c`, "zero
at the center of the first voxel" per the documentation): `P = c * a_c - D / 2`. Exported 2D series and subtomograms
put that point at pixel `box / 2` (even box 48 measured). Evidence: section 7, offsets <= 0.0146 px (2D, 1230 images
per series), <= 0.0041 px (3D, 30 subtomograms per series), with `--coords_angpix 4` and `--output_angpix 4` (other
combinations not measured).

1.5 Rescaling (binning) changes no parameter: offsets and grid values are Angstrom; a position at pixel size `a'` is
the Angstrom position / `a'` with the 1.2 / 1.3 conventions. Evidence: reconstructions at 4 and 6 A with non-zero
offsets (g3: max residual 0.12 A at 4 A, 0.30 A at 6 A); `ts_import_alignments` converts shifts with
`--alignment_angpix` (section 6.2).

## 2. Rigid geometry

2.1 Per-tilt arrays (`Angles`, `Dose`, `UseTilt`, `AxisAngle`, `AxisOffsetX`, `AxisOffsetY`, `MoviePath`) are
newline-separated lists in one common order, the "XML order"; tilt index `k = 0..T-1` is the position in these lists
(T counts every tilt, used or not). Tilts with `UseTilt = False` are left out of every output (the output numbers
the remaining tilts 1..n and names each one's image); they keep their index k in the grid normalisations below.

2.2 Rotations used (right-handed coordinates, matrices act on column vectors):

    Rx(a) = [[1, 0, 0], [0, cos a, -sin a], [0, sin a, cos a]]
    Ry(a) = [[cos a, 0, -sin a], [0, 1, 0], [sin a, 0, cos a]]      (NOTE: this is a right-handed rotation by -a)
    Rz(a) = [[cos a, -sin a, 0], [sin a, cos a, 0], [0, 0, 1]]

    M_k = Rz(AxisAngle_k) . Ry(Angle_k) . Ry(LevelAngleY) . Rx(LevelAngleX)       (rightmost applied first)

`LevelAngleX`, `LevelAngleY` are attributes of `<TiltSeries>`. The pivot of every rotation is the tomogram centre
(without deformation grids P = 0 maps to x = y = 0 plus offsets; the grids can move it). Ry(Angle) and Ry(LevelAngleY) commute, so LevelAngleY acts as an
offset of every tilt angle; LevelAngleX is applied to the specimen before both.

2.3 Projection of a point (full model; the grids w and m are defined in section 3, zero when absent):

    q = M_k . (P + w_k(P))           w = volume warp, section 3.3 (zero without grids)
    x_pre = q_x + AxisOffsetX_k,  y_pre = q_y + AxisOffsetY_k
    (x, y) = (x_pre, y_pre) - (m_x, m_y)      m = movement grids at (x_pre, y_pre, k), section 3.2

Offsets are added in the final image frame (after the axis rotation), in Angstrom. With no parameters:
`x = X cos(Angle) - Z sin(Angle)`, `y = Y`.

Evidence (`ts_eval_model`, 16 points per case, all tilts; residual = measured - model; "geometry" group of the fixture,
36 cases on g0 and g1): baseline, AxisAngle 30 / -85.6 / 175 / random per tilt, offsets (100, 0), (0, 100),
(-37.5, 250), random per tilt with random axis angles, LevelAngleX -10 / 5 / 20, LevelAngleY -10 / 5 / 20, both
level angles with axis angles and offsets, random non-monotonic Angles: max |residual| 0.0006 A over 45,504 x / y values. Positions are printed with 4 decimals (output
precision, separate from the model agreement).
All 24 orders of {Rz(axis), Ry(tilt), Ry(levelY), Rx(levelX)} were fitted to the level-angle cases (exploration);
only the orders equivalent to 2.2 fit (1.5e-4 A; next best 14.6 A for levels (-7, 12), axis -40). Scored
alternatives (`alternatives.py`, worst residual for points inside the tomogram): Rx after Ry 51.7 A; level angles
after the tilt 325.5 A; offsets in the frame before the axis rotation 333.5 A.

2.4 Depth and defocus (side result): `defocusU = GridCTF (um) * 1e4 + q_z` (Angstrom), `q_z` the third component of
`M_k (P + w)` in 2.3 (larger q_z = larger defocus value). Only defocusU was compared; defocusV and defocusAngle were not
recorded. Evidence (computed in `analyze.py`, not by `forward_model.project`): all 134 cases with GridCTF 0, max
|defocusU - q_z| 0.0008 A; GridCTF 1.5 um added 15000.000 +- 0.003 A. Spatial / temporal GridCTF grids and defocus astigmatism were not
measured.

## 3. Deformation grids

3.1 XML layout, as WarpTools 2.0.0 writes the tilt-series XML (`import_rules.py`, fixture `import_rules.xml_layout`;
the file written by `ts_import_alignments`; the XMLs from `ts_import` / `ts_eval_model` had the same structure):
- UTF-8 with a byte-order mark, declaration `<?xml version="1.0" encoding="utf-8"?>`, LF line ends, tab indents.
- Root `<TiltSeries>`; scalar parameters are attributes of the root: `DataDirectory`, `AreAnglesInverted`
  (`False`), `PlaneNormal` (`0, 0, 0`), `LevelAngleX`, `LevelAngleY`, `Bfactor`, `Weight`, `MagnificationCorrection`
  (`1, 0, 0, 1`), `ImageDimensionsAngstrom`, `VolumeDimensionsAngstrom`, `UnselectFilter`, `UnselectManual`,
  `CTFResolutionEstimate`. Vectors are written as comma + space separated numbers in one attribute.
- Per-tilt lists are child elements whose text holds one value per line (newline separated, T lines, XML order),
  without attributes: `Angles`, `Dose`, `UseTilt` (`True` / `False`), `AxisAngle`, `AxisOffsetX`, `AxisOffsetY`,
  `MoviePath` (relative path of the tilt's frame-series average), `FOVFraction`; then `SimulatedScale` (one line).
- `<CTF>` holds `<Param Name= Value=>` children (21 here: Defocus, Voltage, Cs, Amplitude, PixelSize, ...; not used in this spec).
- Grids, each one element with attributes `Width Height Depth MarginX MarginY MarginZ` (3D) or
  `Width Height Depth Duration` (the three GridVolumeWarp elements, no margins) and `<Node>` children with attributes
  `X Y Z Value` (3D) or `X Y Z W Value`: GridCTF, GridCTFDefocusDelta, GridCTFDefocusAngle, GridCTFPhase,
  GridMovementX/Y, GridVolumeWarpX/Y/Z, GridAngleX/Y/Z, GridDoseBfacs, GridDoseBfacsDelta, GridDoseBfacsAngle,
  GridDoseWeights, GridLocationBfacs, GridLocationWeights (in that file order). An unset grid is written 1 x 1 x 1
  (x 1) with one node of value 0 (GridCTF included: its value is the defocus in um, 2.4).
- Node order as written: X fastest, then Y, then Z, then W (seen on 5x3x4, 4x3x2 and 4x3x2x3 grids that the input
  file had in shuffled order; `import_rules.grids_rewritten_by_ts_import_alignments`). Nodes are read by their
  X / Y / Z / W attributes, not by position: the rewritten values match by index (difference 0), and ts_eval_model
  cases with shuffled node order (movement 5x3x4, volume 3x2x3x4, angle 4x3x3; fixture `node_order_in_file`)
  match the model to <= 0.0004 A / 1.9e-6.

Grid semantics: X indexes Width, Y Height, Z Depth, W Duration. Node indices are zero-based; node j of an axis with n
nodes sits at the normalised coordinate `j / (n - 1)` (n = 1: one constant value). For GridMovement and GridAngle
the Depth axis is the tilt axis (section 3.2, 4.2); for GridVolumeWarp Depth is Z and Duration is time. The grids
here were dense (every node present once, nodes = Width x Height x Depth [x Duration]); sparse or duplicate nodes
were not tested. The fixture stores the values as arrays `[Depth][Height][Width]` / `[Duration][Depth][Height][Width]`.

3.2 GridMovementX / GridMovementY (image warp, 2D + tilt). Value in Angstrom, subtracted from the image position
(2.3). Coordinates:

    u = x_pre / W + 1/2,  v = y_pre / H + 1/2,  t = k / (T - 1)

with `(x_pre, y_pre)` the position after axis rotation and offsets (before the movement itself), `W`, `H` the image size
in Angstrom (1), k the XML index (not dose; disabled tilts keep their index). Interpolation: tensor product of 1D
natural cubic interpolating splines (3.5) over (u, v, t); outside [0, 1] the end polynomial pieces continue (no
clamping). n = 2 nodes gives linear interpolation / extrapolation, n = 1 a constant.

Evidence:
- Normalisation: on g1 (image 2048 x 1536 A, tomogram 3000 x 2400 x 600 A) a 2-node ramp 0 -> 100 along x gives slope
  100 / 2048 per A, along y 100 / 1536 per A, value 50 at the image centre. At tilt 51 deg three points with equal X
  and different Z take the values of their projected x (67.53, 56.15, 44.76 measured and predicted). With AxisAngle 90
  and offsets (400, 300) the value follows the final position (64.648 measured, 64.648 predicted from x_pre = 300).
- Third axis: Depth = T with value k gives exactly k; with a non-uniform `Dose` list (same order) or tilts disabled the
  values stay `k / (T - 1)`-based (in the disabled-tilt cases every grid node was still present).
- Interpolation: 3 nodes (0, 100, 0) along x, at x = -200 A on a 2048 A image: 94.6505 measured; natural spline 94.65;
  not-a-knot (one quadratic) would give 96.19. At x = +-1600 A (u = 0.5 -+ 1600/2048 = -0.28125, 1.28125): -75.4761
  measured, continued end cubic -75.48. One-axis random grids (probe p11): Width 6, 7 and 12 along x and Depth 7 along
  the tilt axis agree to <= 2.1e-4 A; Height 5 alone was not tested.
- Fixture "movement" group (34 cases: single nodes in 5x3x4 / 1x4x6 grids, ramps, Depth = T, random grids 1x1x1 to
  7x5x6 and 41x2x3, custom dose, unused tilts, shuffled nodes; 16 points per case, 4 of them placed outside the tomogram, whose projections may or may
not fall outside the image): max |residual|
  0.0039 A (one 7x5x6 case, at a 49 A displacement), all others <= 0.0010 A. Scored alternatives (points inside):
  third axis = dose time 200.8 A, linear interpolation 69.1 A, clamped at [0, 1] 68.0 A, normalised by tomogram size
  164.6 A, added instead of subtracted 290.0 A.

3.3 GridVolumeWarpX / Y / Z (specimen warp, 3D + time). Values in Angstrom added to the 3D point before any rotation:
`w = (warpX, warpY, warpZ)`, used as `P + w` in 2.3. Coordinates:

    u = X / DX + 1/2,  v = Y / DY + 1/2,  s = Z / DZ + 1/2,
    tau_k = (Dose_k - min(Dose)) / (max(Dose) - min(Dose))      over all T tilts of the XML, used or not

(`D` the tomogram size of section 1, not the image size). Interpolation: multilinear (product of 1D linear weights)
over (u, v, s, tau). Per axis with n nodes and coordinate c:

    f = c (n - 1);  i0 = clamp(floor(f), 0, n - 1);  i1 = min(i0 + 1, n - 1);  w = f - i0
    if i0 == n - 1: value = node[n-1]                     (c >= 1: the last node's value holds)
    else:           value = (1 - w) node[i0] + w node[i1]  (c < 0: i0 = 0, w < 0, the first segment extrapolates)

Evidence:
- Normalisation: 2-node ramps on g1 give 100/3000, 100/2400 and 100/600 per A along X, Y, Z (tomogram size), 50 at
  the centre.
- Boundary: X ramp at -2200 A (u = -0.233): -23.33 (linear extrapolation); at 1600..2200 A (u >= 1.03): 100.00
  (held); same pattern for Y and Z; 3 nodes (0, 100, 0) at u = -0.28125 (g0, X = -1600 A): -56.25 (first segment
  continued), at u >= 1.09: 0 (last node).
- Linear, not cubic: 3 nodes (0, 100, 0) along X at u = 0.402 (g0, X = -200 A): 80.47 = linear (natural cubic: 94.65).
- Time: Duration = T with value k gives the acquisition (dose) rank, not k; with a non-linear dose list
  (10 + r^1.5) a 2-node ramp follows `(Dose - min) / (max - min)` to 1e-4 (rank / (T - 1) and Dose / max(Dose) do not
  fit: they differ from the measured values by up to 14.8 and 4.3 on that 0-100 ramp); with tilts disabled the min / max still include them, at both ends: disabling the maximum-dose
  tilt (round 1, p05, p06), the minimum-dose tilt, both, or the second-lowest (round 2) all fit the all-tilts rule
  (<= 0.0003 A); min / max over used tilts only misses by 2.5-7.6 A whenever an end tilt is disabled
  (`fixture_facts.py`).
- Fixture "volume" group (38 cases: single nodes in 3x3x3x3 / 2x2x3x4, ramps in x, y, z, time, random 1x1x1x1 to
  6x4x3x3, custom dose, unused tilts incl. the minimum-dose tilt, shuffled nodes): max |residual| 0.0005 A. Scored alternatives (points inside): natural cubic
  44.0 A, time = tilt index 85.8 A, time = Dose / max 10.1 A; clamping on both sides fits inside (0.0003 A) but not the
  points below the lower bound (193.0 A).

3.4 Order. Volume warp first (3D, before all rotations), then M_k, then offsets, then movement (in the final image
frame, evaluated at the pre-movement position). Evidence: GridVolumeWarpX = 50 (constant) with AxisAngle 30,
LevelAngleX 10, LevelAngleY 15 moves the point by `M_k (50, 0, 0)` (41.8258, 24.1482 at tilt 0, measured and
predicted); GridMovementX = 50 under the same geometry moves it by exactly (-50, 0) in every tilt. Fixture
"combined" group (6 cases, all parameters and grids at once): max |residual| 0.0009 A.

3.5 Natural cubic interpolating spline on n equally spaced nodes (n >= 3), node values y_j at t_j = j h,
h = 1 / (n - 1). Second derivatives m_j: m_0 = m_{n-1} = 0 and

    m_{j-1} + 4 m_j + m_{j+1} = 6 (y_{j-1} - 2 y_j + y_{j+1}) / h^2,   j = 1..n-2

On segment j (j = floor(t / h) clamped to 0..n-2, so t < 0 uses segment 0 and t > 1 segment n-2):

    s(t) = m_j (t_{j+1} - t)^3 / (6h) + m_{j+1} (t - t_j)^3 / (6h)
         + (y_j - m_j h^2 / 6) (t_{j+1} - t) / h + (y_{j+1} - m_{j+1} h^2 / 6) (t - t_j) / h

The multi-dimensional value is the same 1D interpolation applied along each axis in turn (the result does not depend
on the order). Check values: n = 3, y = (0, 100, 0): s(0.5 +- 200/2048) = 94.6505, s(0.5 +- 400/2048) = 80.0920,
s(-0.28125) = s(1.28125) = -75.4761 (measured by ts_eval_model).

## 4. GridAngleX / Y / Z and the particle orientation

4.1 GridAngle grids do not move positions (all angle cases: positions equal to the case without them, max |residual|
0.0006 A). They change only the particle orientation that ts_eval_model prints.

4.2 Orientation printed for a particle with zero Euler angles: the RELION-convention (ZYZ) Euler matrix of
(`angleRot`, `angleTilt`, `anglePsi`) equals

    R_k = G . M_k,   G = Rz(gz) . Ry(-gy) . Rx(gx)       (Ry as in 2.2, so Ry(-gy) is a right-handed rotation by gy)

with (gx, gy, gz) the GridAngleX / Y / Z values (degrees) evaluated by natural cubic splines (3.5) at

    u = (X + DX / 2) / DX,   v = (Y + DY / 2) / DX   (both divided by the tomogram X size DX),   t = k / (T - 1)

where (X, Y) is the input point P, not the volume-warped P + w: in the six "combined" cases (both grids present) P
fits to 2.0e-6, P + w misses by 0.0025-0.0139 (`fixture_facts.py`).

The Euler matrix, in the matrices of 2.2, is `E(rot, tilt, psi) = Rz(-psi) . Ry(tilt) . Rz(-rot)` (checked against
the RELION formulas in `forward_model.euler_matrix`). Printed triple (branch): `tilt` in [0, 180]; `rot`, `psi` in
(-180, 180], with 180 printed as +180, never -180; at tilt 0 or 180 (rot and psi not separable) rot = 0 and psi holds
the in-plane angle. Evidence (`fixture_facts.py`): 5135 printed triples of the angle / combined cases, 1035 of them
with tilt > 90 (round 2, GridAngle up to 170 deg), tilt range [0, 180], none negative; 10 rows at tilt 0 and 10 at
tilt 180, all with rot = 0; +-180 appears only as +180 for rot and psi. By this rule M_k = Rz(10) . Ry(-3) prints (180, 3, 170),
not (0, -3, -10).
Evidence: without GridAngle, Euler matrix = M_k to 1.4e-6 (geometry cases). Constant GridAngleX / Y / Z alone: only
G . M with Rx(+gx), right-handed Ry(+gy), Rz(+gz) fits (1.4e-6). M . G misfits by 0.15 (largest matrix element) in the fixture's
constant GridAngleX and GridAngleZ cases and 0.31 with all three; in the constant GridAngleY case axis and level angles
are 0, so Ry(gy) commutes with M and the order is not decided there (the exploration probe p07, with non-zero axis
and level angles, decides it); all three together: only the order
Rz . Ry . Rx fits (1.5e-6; other orders >= 0.016, rotation vector 0.020). A 2-node GridAngleZ ramp along Y on g1
(DX = 3000, DY = 2400 A) (nodes 0 -> 100) changes the printed psi by -13.33 deg per 400 A, with -40.0 at Y = 0 (`(Y + 1200) / 3000`), not
-16.67 / -50 (Y / DY + 1/2); with zero tilt, axis and level angles a positive gz lowers psi by gz (E = Rz(gz)); along X it follows the 3D X (not the projected x) with `X / DX + 1/2`; 3 nodes (0, 100, 0) along X
gives 90.2815 at u = 11/30 (X = -400 A) and -48.15 at u = 7/6 (X = 2000 A) as magnitudes of the psi change (natural
cubic, continued). Fixture "angle" and "combined" groups (26 cases):
max rotation-matrix element residual 2.0e-6. Input particle Euler angles other than zero were not measured.

## 5. Forward model (summary)

Inputs: per-tilt Angle, AxisAngle, AxisOffsetX/Y, Dose, UseTilt (XML order, T tilts); LevelAngleX/Y; grids; image
size W, H (A); tomogram size DX, DY, DZ (A). For a point P (A from the tomogram centre) and tilt k with UseTilt:

    tau  = (Dose_k - min Dose) / (max Dose - min Dose)                         (all T tilts)
    w    = multilinear GridVolumeWarp{X,Y,Z}(X/DX + 1/2, Y/DY + 1/2, Z/DZ + 1/2, tau)        (3.3)
    M    = Rz(AxisAngle_k) Ry(Angle_k) Ry(LevelAngleY) Rx(LevelAngleX)                        (2.2)
    q    = M (P + w)
    pre  = (q_x + AxisOffsetX_k, q_y + AxisOffsetY_k)
    m    = natural-cubic GridMovement{X,Y}(pre_x/W + 1/2, pre_y/H + 1/2, k/(T-1))             (3.2, 3.5)
    xy   = pre - m                                         (A from the image centre)
    pixel at raw pixel size apix: col = width_px/2 + xy_x/apix, row = height_px/2 + xy_y/apix (1.3)
    depth q_z: defocusU = GridCTF*1e4 + q_z (A)                                              (2.4)
    orientation (zero particle angles): G M with G from GridAngle at ((X + DX/2)/DX, (Y + DY/2)/DX, k/(T-1))  (4.2)

Inputs outside the measured domain, as the reference model treats them (WarpTools behaviour not measured): T = 1 ->
k / (T - 1) = 0; all doses equal -> tau = 0; no Dose list -> the XML index is used as dose; an absent offset, level
angle or grid -> zero (in the fixture an omitted key means zero; WarpTools always wrote every element).

Interfaces: `ts_eval_model` prints only used tilts. `forward_model.project` returns dense arrays over all T tilts in XML
order (positions and, with `orientations=True`, rotation matrices) and ignores UseTilt; `check_fixtures.py` skips the
null (unused) entries. Depth / defocus is not returned by `project` (2.4). With that, `forward_model.py` implements the
positions and orientations above and reproduces all 134 fixture cases.

## 6. Import rules (what ends up in the XML)

6.1 `ts_import` (MDOC -> .tomostar; the tilt-series XML lists follow the .tomostar rows, seen in every series here).
Evidence `import_rules.py` on g1 (mdoc with a SerialEM-style header "Tilt axis angle = -85.6" and a non-uniform
PriorRecordDose):
- default: tilt angle = -(mdoc TiltAngle); `--dont_invert`: = mdoc TiltAngle;
- rows sorted by mdoc TiltAngle ascending in both cases (default: XML angles descending);
- dose column = acquisition index x `--tilt_exposure` (index = position in the mdoc, which here also equals the
  ZValue and DateTime order; these three were not separated); PriorRecordDose is not used;
- axis angle = the header's "Tilt axis angle" (-85.6); `--override_axis 12.5` replaces it (12.5); an mdoc whose `[T = ...]` header has no
  "Tilt axis angle" gives axis angle 0 (records `import_rules.default`, `override_axis_12.5`,
  `no_axis_in_header`).

6.2 `ts_import_alignments` (IMOD .xf + .tlt in `<alignments>/<series>/<series>.xf|.tlt`, rows in XML order; single observation without a
record: `ts_stack` wrote its stack and .rawtlt in that order): with xf rows `[cos phi, -sin phi, sin phi, cos phi, dx, dy]`
(rotation matrix R, shift d in pixels at `--alignment_angpix a`) WarpTools writes

    Angle_k = tlt_k (as given, no sign change),  AxisAngle_k = -phi_k,  (AxisOffsetX, AxisOffsetY)_k = -R_k^T d_k * a

Evidence: 38 tilts, phi = -85 + 0.3 k, d = (3 + 0.5 k, -2 + 0.25 k) px, a = 4: max deviations 0 (angles), 1e-5 deg
(axis), 8e-6 A (offsets). Equivalently, for the in-plane part (axis rotation and offsets, shifts converted from alignment pixels to A),
the Warp model of 2.3 is the inverse of the .xf (raw position = R^T (aligned - d)). xf matrices with scaling or shear were not measured.

## 7. Image-level validation (ts_reconstruct, ts_export_particles)

Markers (30 per series) were rendered into raw images with the model of section 5 (images g2: all positional parameters - axis
angle -85 +- 0.7 per tilt, offsets sd 40 A, LevelAngleX 6, LevelAngleY -4, movement grids 41x3x3 sd 12 A,
volume warps 3x2x2x2 sd 12 A; g3: rigid parameters only; g4: rigid + movement; g5: rigid + volume warp), imported,
given the same XML parameters, then reconstructed and exported. Residual = located marker - section 1 rule.

| series | reconstruction 4 A, max abs residual x, y, z (A) | reconstruction 6 A (A) | 2D export 4 A, box 48: max abs offset from box/2 (px), 1230 images | 3D export 4 A, box 48 (px), 30 subtomograms | control (XML without parameters), marker amplitude |
|---|---|---|---|---|---|
| g3 rigid | 0.04, 0.11, 0.12 | 0.30, 0.04, 0.26 | 0.013, 0.013 | 0.002, 0.003, 0.004 | 0.058 vs 2.28 |
| g4 + movement | 0.59, 0.37, 0.25 | 0.79, 0.45, 0.76 | 0.014, 0.013 | 0.004, 0.004, 0.003 | 0.059 vs 2.21 |
| g5 + volume warp | 1.29, 1.40, 1.93 | 1.48, 2.31, 2.44 | 0.013, 0.015 | 0.002, 0.004, 0.003 | 0.066 vs 2.25 |
| g2 all | 1.63, 1.40, 1.84 | 1.45, 2.54, 3.08 | 0.013, 0.014 | 0.002, 0.003, 0.003 | 0.058 vs 2.19 |

Mean residuals <= 0.28 A (largest 0.2723 A) in every reconstruction. Exports (per-particle evaluation) agree with the
model to <= 0.06 A (0.0146 px at 4 A) in all four series. GridAngle orientations were not part of these image checks. Reconstruction residuals grow with the grids (rigid 0.12 A at 4 A, + movement
0.59 A, + volume warp 1.93 A); the reconstruction documentation states that positions are computed every 16 voxels
and interpolated, which would produce errors of this kind, but this cause was not isolated (section 8). 2D series were
exported with `--dont_premultiply` (premultiplied series hold CTF-modulated markers that the Gaussian fit does not
locate).

## 8. Not resolved / not measured

- Reconstruction residuals up to 1.9 A (4 A voxels) / 3.1 A (6 A) with volume warp or movement grids, against
  <= 0.06 A in exports of the same series: cause not isolated (documented 16-voxel position sampling is one candidate).
- `MagnificationCorrection` (attribute, 2x2): no effect on ts_eval_model positions (values 1.02, 0, 0, 1 and
  1, 0.03, 0, 1; probe p12) or 2D export positions (1.02, 0, 0, 1 only; fixture record); in ts_reconstruct (g3, value 1.02, 0, 0, 1) markers stayed sharp and moved by mean +0.98 A in y,
  max 2.15 A. Rule not resolved.
- `AreAnglesInverted = True` and `PlaneNormal = 0.1, 0.2, 0.97`: no effect on ts_eval_model positions (probe p12);
  reconstruction not tested.
- Odd raw image sizes reconstructed at the raw pixel size (1023 x 1001 at 2 A): ts_reconstruct workers stalled and
  were retried twice ("terminate called without an active exception"); at 2.5, 3, 4, 6 A the same series worked.
- Settings `--bin` (pre-binning): not varied. (`ImageDimensionsAngstrom` / `VolumeDimensionsAngstrom` do not enter
  ts_eval_model; section 1.)
- `MarginX/Y/Z` of 3D grids: always 0, not varied.
- Acquisition order source in ts_import (mdoc order vs ZValue vs DateTime): not separated.
- Single-tilt series, equal doses, sparse or duplicate grid nodes (5, 3.1).
- Particle orientations for non-zero input Euler angles; GridCTF spatial / temporal grids; xf matrices with
  magnification or shear: not measured.
- Largest eval residual 0.0039 A (one random 7x5x6 movement case, at a 49 A displacement); the one-axis tests of
  probe p11 (Width 6, 7, 12; Depth 7) agreed to 2.1e-4 A. Not investigated further; the fixture tolerance is 0.005 A.

## 9. Fixture file

`records/data/warp-blackbox-fixtures.json`, keys:
- `cases[]`: `id` (series:group:case), `group` (geometry, movement, volume, angle, combined), `image_dims_a` (W, H), `volume_dims_a` (DX,
  DY, DZ), `xml` (per-tilt `angles`, `dose`, `use`, `axis`, `offset_x`, `offset_y`; `level_x`, `level_y`; grids
  `movement_x/_y`, `angle_x/_y/_z` as [Depth][Height][Width], `volume_x/_y/_z` as [Duration][Depth][Height][Width];
  absent = zero), `node_order_in_file` (round-2 cases whose XML grids had shuffled Node order), `points_a` (5 points: 3 inside the tomogram, 2 outside), `expected_xy_a` [point][tilt] (A from the
  image centre, null = tilt not used), `tolerance_a` (0.005), and for angle / combined cases `expected_euler_deg`
  [point][tilt] (rot, tilt, psi) with `rotation_tolerance` (1e-4, on rotation-matrix elements).
- `summary_by_group`: worst residuals of the reference model over all 16 points of every case.
- `image_validation[]`: the reconstruction / export records of sections 1.2 and 7.
- `alternative_rules[]`: the scored alternatives quoted above.
- `import_rules`: section 6 results and the XML layout of 3.1.
- `observations`: `tomogram_size_ties` (1.2), `xml_dimension_attributes` (1).
