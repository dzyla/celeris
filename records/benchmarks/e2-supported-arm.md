# E2, supported arm: the same 17 entries processed by an expert operator

Question: the unattended panel (records/benchmarks/e2-unattended-panel.md) gave a correct final map on 4 of 17
entries ("resolution" rule) and 3 of 17 ("auto"). How many become correct, and how close to the deposited resolution,
when an operator drives the same software with the information a user has about their own sample, judging only from
what Celeris shows? The unattended results stay as they are and are reported beside this arm.

Everything above "Results" is fixed before the first job of this arm; a later change is a numbered amendment.

## 1. Protocol (fixed before any run)

### Entries and data

- The 17 scored entries of the unattended panel, all of them (the 4 with a correct map too). The 7 entries closed for
  data access stay closed.
- The same movies as the unattended sessions (cluster folder `e2/data/<id>/movies`, the frozen lists), the same gain.

### Operator

- An AI agent (Claude Opus 5.5) acting as the user, through `celeris.api` and the job pages' outputs (summaries,
  figures, class images, FSC curves, warnings, logs). No human input during the runs. The agent is not given the
  unattended arms' scores.

### What the operator may know

- What the unattended arms were given: acquisition values, gain, the Pick diameter (model's longest dimension), the
  symmetry (EMDB point group).
- What a user knows about their own sample, from the EMPIAR and EMDB entries' text fields: sample name and
  description, molecular weight, oligomeric state, membrane / nanodisc / detergent, ligands, the deposited resolution.
- Celeris documentation (guides, wiki, our development notes, job help).

### What the operator may not use

- The deposited map, half maps, mask, model, particle coordinates or particle / micrograph star files of the entry;
  any other structure of the sample or a homologue (PDB, AlphaFold, EMDB), for picking templates, references or
  masks; the publication's text (a user who collected the data has no paper about it; changed by amendment 1: its
  methods text is allowed).
- Scores against the deposited model or map at any point before the final job is declared. The `models/` folder of
  each entry is not opened by the operator.

### What the operator may do

- Any Celeris job type and setting, in any order: e.g. picking by template from its own 2D classes, DeepPick trained
  on its own picks, class selection by looking at the classes, a different box, HeteroRefine with decoys, Class3D,
  Sieve, CtfRefine, Polish, masks, re-extraction. Starting from scratch (Import, MotionCtf) in a new project per entry.
- Every action that changes a setting or chooses a set is logged in the entry's `INTERVENTIONS.md`: time, job, what
  Celeris showed, the decision, the reason.

### Software and compute

- Celeris main at the arm's start (commit recorded; each job's `job.json` records the commit it ran). Jobs go through
  a cluster lane (LSF; queue rules: label prefix `sup:`, one running job per
  project), one new project per entry, listed in the dashboard's project list so the runs can be inspected.
- Budget per entry: 12 GPU-hours and 24 h wall time from the first job. An entry over budget is declared with the
  best map it has.

### Final map and scoring

- The operator declares one final job per entry (a Refine3D, HeteroRefine class, LocalRefine or Reconstruct) with a
  one-paragraph reason, written to the entry's `DECLARED.json` before any score is computed. A declaration is not
  changed after scoring.
- Scoring exactly as the unattended panel (`panel_run.PanelBench.score_jobs`, the deposited model docked into the
  half maps' average, both hands, global fit where the docked map-model FSC 0.5 is coarser than 10 A). Verdicts as the
  unattended panel: correct = map-model FSC 0.5 <= 2 x the reported resolution and <= 12 A; success = correct and
  map-model FSC 0.5 <= d_dep + 2.0 A (within d_dep + 1.0 A also reported).
- Also reported per entry: interventions (count and list), GPU-hours, wall time, the jobs of the route, and which
  interventions mattered (the step that turned a wrong map into a right one, where one did).

### Report

- Per entry: unattended "resolution", unattended "auto", supported - reported resolution, map-model FSC 0.5, verdict.
- Totals: correct / success / within d_dep + 1 A for the three arms.
- Product notes: interventions that recur across entries are candidates for defaults or warnings; listed, not acted on
  here.

## 2. Amendments

1. (Before most decisions.) The publication's methods text is allowed: the operator may read
   the paper's methods (sample preparation, collection, the processing steps and settings the authors describe) as a
   user who knows the published protocol would. Still not allowed: any deposited file (map, half maps, mask, model,
   particle / micrograph star files, coordinates), any structure of the sample or a homologue, and the paper's
   figures of the final map or model as references. Each entry's INTERVENTIONS.md notes which decisions used the
   methods text. Decisions made before this amendment stand.
2. (The same day.) An expert (one of us) may advise or act on any entry through the
   dashboard. The operator follows such advice and does not undo the human's jobs; every human decision is logged in
   the entry's INTERVENTIONS.md marked "[human]" (job, what was changed, the reason given). The report gives, per
   entry, the agent's and the human's interventions apart, so the arm reads "supported (agent operator with expert
   advice)". The blinding rules above apply to both: no score before the declaration.

## 3. Results

No results are recorded in this file.
