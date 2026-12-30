# Half sets made again at existing poses: both halves from an 18 Å start (case t1, class 2)

Question: when a refinement at existing poses has to make its half sets again (the poses' halves cut filaments:
rule `filament_redone`; also a SymExpand whose halves were made again, or every particle in one half), what should
the two new halves start from? The poses were aligned against references that held both new halves, so each half
cannot start from its own half map, and a start from one map at the reference's resolution lets the halves agree
past it for reasons that have nothing to do with independent data.

Change (2026-12-23): Refine3D starts both halves from one map low-passed to `refinecore.RESPLIT_START_A`
(18 Å; the map itself filtered there by `voltools.filter_map`, and the first alignment band set from it), or from its
usual start when that is coarser; `res_start_a` does not override it. The half-set record keeps
the reason `filament_redone` (status unknown) and adds that both halves started from one map low-passed to 18 Å, so
the resolution after this re-split at existing poses is measured from that coarse common start
(`validation.start.common_start_a`).

Data: case t1, the larger class (class 2, 38,086 segments) of the helical HeteroRefine whose half sets predate the
collinear-pieces rule (23 of 1,327 filament groups in both halves). Refine3D as the job graph suggests it (rise
5.264 Å, twist -1.04°, C1, outer diameter 180 Å), on a read-only clone of the project (catalog copied, data linked).
Map check: the refined map aligned onto the deposited map of that polymorph (VolumeTools align) and compared in one
mask (the reference's helical cylinder, outer 180 Å, z 0.3). Cards: TITAN RTX (both runs, the same node, shared).

| arm | split | start | corrected FSC 0.143 (RELION's correction) | half-set record | map vs deposited: FSC 0.5 / 0.143, mean FSC 15 - 8 Å | time |
|---|---|---|---|---|---|---|
| before (2026-12-22) | redone by filament | one map at 8 Å | 5.54 Å (5.545) | unknown: filament_redone | 15.52 Å / 8.62 Å, 0.4244 | 287 s |
| 18 Å band only (first version) | redone by filament | the map unfiltered, first band at 18 Å | 6.90 Å (6.75) | unknown: filament_redone (coarse common start), crossing inside the band of the poses' alignment (6.5 Å) | 15.52 Å / 8.62 Å, 0.4289 | 160 s |
| 18 Å start (as shipped) | redone by filament | one map low-passed to 18 Å | 5.65 Å (5.645) | unknown: filament_redone (coarse common start) | 15.52 Å / 8.62 Å, 0.4262 | 161 s |

VolumeTools align itself gave 16.34 Å / 8.87 Å for all three arms.

Readings:
- The map against the deposited map does not change in any arm (same crossings; mean FSC 15 - 8 Å within 0.005).
- The half-map FSC depends on how the start is made coarse: 6.90 Å when only the first alignment band was set to
  18 Å (the start map unfiltered; the record then also flagged the FSC rising after its crossing and the crossing
  inside the poses' 6.5 Å alignment band), 5.65 Å with the start map itself low-passed to 18 Å, against 5.54 Å from
  the 8 Å start. One run per arm: the spread between repeats was not measured, so the 0.11 Å between the shipped arm
  and the 8 Å start is not read as a difference.
- Either way the poses come from a refinement that aligned both new halves against one reference: the record calls
  the result not gold-standard (status unknown). A gold-standard number for this class still needs poses found again
  from a low-passed start with a fresh split.
- Test: tests/test_validation.py::test_halves_made_again_at_existing_poses_start_from_a_coarse_common_map (synthetic
  collinear filament pieces; the start, the log line and the record's sentence).
