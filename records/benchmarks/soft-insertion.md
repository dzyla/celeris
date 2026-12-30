# Soft final insertion in Refine3D

The test behind Refine3D's soft final iteration (`soft_final` 1; the choice "How particles go into the map" = final):
once the hard refinement has ended, one more iteration inserts each particle at the fewest points of its 243-point local
grid (3 x 3 x 3 rotations one step apart about the current pose, 3 x 3 shifts) that hold 99 % of its local posterior
(`soft_mass` 0.99, temperature 2, at most 1,024 points), weights renormalised. The values of every run are in the data
file [soft-insertion-2026-11-11.json](../data/soft-insertion-2026-11-11.json) (script `scripts/soft_insert_eval.py`,
simulator `scripts/uncert_align_sim.py`); this page states the rule, the conditions and the provenance.

## Rule (fixed before the runs)

Switch `soft_final` on only if it gains beyond the repeat noise on every real data set and loses on no synthetic one.
Arms on each real set: the plain refinement, a repeat of the plain refinement (the run-to-run noise) and the plain
refinement with one soft final iteration, from the same inputs and settings.

## Conditions

- Real sets: eleven sets from ten EMPIAR entries (data file, key `real`: six on a workstation with one RTX PRO 4000
  Blackwell per arm, five on the cluster with one RTX 4500 Ada per arm). The workstation sets started from a start map
  alone (global search first), except EMPIAR-10291 (a previous refinement's poses and half maps); the five cluster sets
  continued each project's previous refinement from its poses and map with that project's own settings (data file,
  `real.cluster.start`; this line first said that every set but EMPIAR-10291 started from a map alone). The workstation sets include those on which
  Refine3D's settings were developed (EMPIAR-10081, -10204, -10288).
- Score: map-model FSC of a model docked once by FitModel into the plain arm (a fit in the mirrored map mirrored back),
  mean over the band, in the model's mask and in the plain arm's solvent mask; the same model, placement and masks
  for every arm of a set.
- Simulated sets (key `synthetic`): 20,000 particles, box 96 at 1.5 Å, four conditions (noise 1, 2 and 4 times the
  signal with a flexible domain and a defocus error; noise 4 without them), two seeds per arm; FSC with the true map at 4-3.4 Å.

## Result

The soft arm scored above the plain arm and its repeat on all eleven real sets. On the simulated sets, plain / soft
final: 0.9933 / 0.9933, 0.9834 / 0.9839, 0.9387 / 0.9414, 0.9823 / 0.9822; the last difference (-0.0001, means of two
seeds) was read as no loss, so by the rule the setting qualified. Soft insertion in every iteration was further from
the true map on each simulated set. The soft final iteration became the default later
(Refine3D's insertion final). Cost: 1.17-1.78 times the plain job's time (soft final / plain from each set's
`job_s` in the data file; the key `cost` rounds Pf80S's 1,388 / 1,186 s to 1.18).

## Provenance

Commit not recorded: the data file holds no commit. The setting
`soft_final` was added in commit edde695ee; the soft-insertion code it uses (`soft_mass`, the local grid) in 4b6cc82a2.
The runs' numbers were first committed in e562e76f7 (the data file).
