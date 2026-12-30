# Pick in tomograms: the template-matching voxel size (`pick_apix`) on ribosomes in lamellae

**Provenance.** Transcribed, not recomputed, from the message of commit b5dc5edfb. Every number here is stated
in a commit message; no archived run output. No shipped script reproduces them; they were Pick in tomograms jobs
on EMPIAR-13735.

Question: at which voxel size should template matching search tomograms of cellular lamellae by default?

Source: copied from the commit message that set the default to 12.8 Å (b5dc5edfb). Nothing was re-run for this page.

Data: ribosomes on FIB-milled lamella tomograms of EMPIAR-13735 (tomograms at 9.6 Å, annotated sets, matches within
150 Å). F1 at the automatic cut-off on two tomograms, and the time per tomogram:

| voxel size | F1 (tomogram 1 / tomogram 2) | time per tomogram |
|---|---|---|
| 19.2 Å | 0.38 / 0.32 | 85 s |
| 12.8 Å | 0.73 / 0.54 | 450 s |
| 9.6 Å | 0.74 / 0.60 | 2,580 s |

Three further tilt series held out from this choice, at 12.8 Å: F1 0.62 / 0.71 / 0.81.
