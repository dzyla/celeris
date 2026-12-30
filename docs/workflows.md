# Workflows, copying settings, deleting a job with the jobs after it

A workflow is a set of jobs saved under a name: their job types, the settings each job sets, which job feeds which,
and the inputs that came from outside the set. Applied again (in this project or another), it queues every job on the
inputs you choose, each made as if you had filled in its form, and each queued on the one before it. Two smaller
tools sit beside it: copying one job's settings into another job's form, and deleting a job together with every job
made from it.

## Saving a workflow

From the dashboard, any of these:

- a job page's ⋯ menu, *Save as workflow…*: the job and every job made from it;
- right-click a job in the rail, *Save … as workflow…*: the same;
- the rail's flow (⌖ on a job), *Save as workflow…* in the bar above the list: the jobs shown (with *Before and after*,
  what the job was made from too);
- shift-click 2-4 jobs in the rail, *Save as workflow…* in the bar above the list: the selected jobs.

The dialog draws the jobs and their inputs, lists what it left out or left to you, and asks for a name, one line on
when to use it, and where to keep it: for all your projects or for this project only.

What a saved job keeps, and what it does not:

| kept | left out |
| --- | --- |
| the job type, its label, and every setting that differs from the type's default | the inputs: jobs of the set become links, jobs outside become the workflow's inputs |
| class choices (Refine3D on class 2) when that class's job is in the set | settings naming a job, a class or a file of this project (re-centre on, a mask job): as for presets |
| a file setting (an Import's movie folder) as a setting you fill in when applying | `gpus` and where the job runs: the queue and the apply decide |
| | values the project gave the form: negative stain's defaults, the sample's particle size; the target project gives its own |
| | values a job works out itself (Extract's particle size from the pick diameter, ab initio's start, contrast) |

Each job outside the set becomes one input of the workflow, named after the input that took it (`particles`,
`micrographs`, `class2d`, ...). A particles input with its poses is one input, as you chose it in the form, and so is a
Curate job's micrographs.

## Applying a workflow

*New job* lists the workflows under *Workflows*, after the *Next* cards. A workflow's page has:

- **Inputs**: one chooser per input of the workflow, listing the project's jobs of the types that fit (the newest
  finished one is chosen);
- **Jobs**: each job with its inputs and the settings it will get, coloured by where they come from (the workflow, a
  preset, the project's context, or you); settings to fill in yourself (*set it*); *Change another setting…* adds any
  other setting of that job;
- a label prefix for every job's label;
- a preview of the graph and what is missing, updated as you change things; *Queue N jobs* makes them.

Each job is made as from its form: the project's context (negative stain, the sample's sizes) goes under the
workflow's values, a preset the workflow names under those, your changes over all of them, and the result is checked
against the job type's settings of this version. When one job cannot be made, none is queued (the ones already made go
to the Trash). The jobs are queued on each other, so they start one after another as their inputs finish; a Select of
2D classes waits for your choice as usual.

A job that takes the particles or poses of a job whose particles are decided only when it runs (a **Particle
sieve**, **Balance viewing directions (experimental)**, **Join, split or filter particles**) cannot be made before that
job has finished, so a workflow does not continue past such a job: a second workflow takes the finished job as its
input. Such an input is refused while its job has not finished. A job that takes only such a job's map (a **Sharpen**
of a sieve) is made with the others, as any job.

On the workflow page, a symmetry (`sym`) typed on one job fills the other jobs that ask for it and are still empty; a
symmetry left empty is C1, as in each job's form. Opened from a job's *Next* step, the page has that job chosen as the
input and the symmetry it was refined with filled in.

*Edit…* changes a workflow's name, description, inputs' help, each job's label and values and the settings it asks
for. A built-in workflow is not changed: *Copy and edit…* saves a copy of your own. *Delete* removes yours.

Built in: *2D classes to a sharpened map* (Select, ab initio, refinement, sharpening: the tutorial's chain after 2D,
which the tutorial itself is built from; you state the symmetry), *Movies to 2D classes* (Import to 50 2D classes:
you give the movies, pixel size, dose, gain and particle diameter), *Movies to a sieve, unattended* (movies to sieved
particles with no 2D class chosen: ab initio from the whole 2D classification, refinement of every classified particle
from the ab initio map, particle sieve; you give the movies, the acquisition values, the gain, the binning, the
particle diameter and the symmetry), *Sieved particles to a sharpened map* (a finished sieve's particles refined from
their poses and sharpened: the sieve's *Next* step; measured results of the two in docs/guide-spa.md "Movies to a map
without a class choice"), *Tilt series to a refined map* (tomography: .mdoc
files and tilt movies to a subtomogram average through sphere picks, a first map without a reference, refinement at bin 2
and bin 1 with tilt CTF / alignment fits, then rounds (one by default, up to four) of tilt fits against the last map and refinement
with local motion: you give the movies, the dose per tilt, the motion binning, the
sphere radii, the particle diameter and the symmetry) and *Picks to a refined map* (the same from any 3D picks;
docs/guide-sta.md), and *Filament segments to helical symmetry* (a filament 2D classification to a helical map when the
symmetry is not known: ab initio and a refinement in C1 to 8 Å, a helical symmetry search with the index of the 2D
power spectra, which queues the helical refinement itself - coarse operator first when the C1 map does not resolve the
rise; docs/guide-helical.md).

## Where workflows are kept

| scope | file |
| --- | --- |
| built-in | `celeris/jobworkflows.py` (`BUILTIN`) |
| yours | `~/.config/celeris/workflows.yaml` (beside presets.yaml), or the file `CELERIS_WORKFLOWS` names |
| this project | `project.json`, key `"workflows"` |

A stored workflow has a format version, its inputs (`slots`: name, help, the job it was saved from) and its jobs, each
with a key, type, settings version, label, `values`, `ask`, an optional preset by name, `choose` (class choices) and
`inputs` (`{"job": key}` for a job of the workflow, `{"slot": name}` for an input from outside). Every job is read as a
preset is (docs/presets.md): an older settings version is upgraded, and a setting that no longer exists or no longer
converts is left out and reported, never an error. A workflow whose structure no longer fits (an input a job type does
not have any more, a job type that is gone) is marked and cannot be queued until edited.

## Copy settings, Paste settings

*Copy settings* (a job page's ⋯ menu, or right-click a job in the rail) keeps that job's settings in this browser.
Every job form then has *Paste settings* next to *Save as preset…*:

- into a form of the same job type: every setting except the inputs, settings that name a job or file of the copied
  job's project, and the GPUs;
- into another job type: the settings with the same name whose value is valid there (a number for a number, one of
  its choices), for example the symmetry, the resolution limits and the mask choice from a Refine3D into a Class3D.

The pasted values go into the form as a preset's do: the rows that changed are marked, and *Undo paste* puts back what
the form held. The form's note says which settings were not pasted and why.

## Delete a job with the jobs after it

On a job other jobs were made from, *Delete…* (or *Delete with the N jobs after it…* in the ⋯ menu, or right-click in
the rail) lists the job and every job made from it, with their status, before anything happens:

- *Delete all N* moves them all to the project's Trash folder, the last made first; queued and waiting ones are
  cancelled first. A running job among them refuses it until you stop it, before anything moves.
- *Only NNN* moves only that job; the jobs made from it keep their results.

*Restart* and *Change settings…* of a stopped or failed job that other jobs already used make a new job, and say which
jobs used it; to run that part again from the start, delete the job with the jobs after it and queue it again.

## Python, MCP and the command line

```python
import celeris as cel

prj = cel.open("/data/proj")
prj.save_workflow("Lab 2D to map", 31, description="Select to Sharpen")          # job 31 and everything made from it
prj.save_workflow("Lab 2D to map", [31, 32, 33], scope="user")                    # these jobs, for every project
r.save_workflow("From here")                                                      # a JobResult and the jobs after it
cel.workflows()                                                                   # a table: name, scope, jobs, problems
prj.apply_workflow("2D classes to a sharpened map", class2d=12, settings={"*": {"sym": "D2"}}, preview=True)
jobs = prj.apply_workflow("2D classes to a sharpened map", class2d=12, settings={"*": {"sym": "D2"}}, label="try2")
jobs["sharpen"].wait()
prj.downstream(12)                                                                # the jobs made from job 12
prj.delete(12, downstream=True)                                                   # it and all of them, to Trash/
cel.delete_workflow("Lab 2D to map", scope="user")
```

Settings for `apply_workflow` are by job key (`"refine"`), job type (`"Refine3D"`, when one job has it) or `"*"`
(every job that has the setting).

A workflow with a repeated block (*Tilt series to a refined map* and *Picks to a refined map*: the tilt fits,
extraction and last refinement, one round by default; *Symmetry expansion and focused classification*: one round)
takes the number of rounds as `settings={"rounds": 3}` (command line `--set rounds.n=3`; on the dashboard the
workflow's page has a Rounds field). The jobs of round 2 and later are keyed `<key>_2`, `<key>_3`, ..., so the last
job of a two-round subtomogram workflow is `jobs["final_2"]`. A setting given by a key of the block (`"final"`) or by
a type only the block has applies to that job in every round; a round's own key (`"final_2"`) to that round only.

MCP: `workflows()`, `save_workflow(name, job=... | jobs=[...])`, `apply_workflow(name, inputs, settings, label,
preview)`, `downstream_jobs(job)`, `delete_job(job, downstream=True, confirm=N)` (N = the number of jobs
`downstream_jobs` listed, so nothing new is deleted unseen).

Command line: `celeris workflow list`, `celeris workflow show NAME`, `celeris workflow save JOB NAME -p PROJECT`,
`celeris workflow apply NAME -p PROJECT --input class2d=12 --set "*.sym=D2" --label try2 [--dry-run]`.
