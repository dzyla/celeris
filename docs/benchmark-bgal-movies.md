# beta-galactosidase from raw movies: reading and preprocessing compared with the RELION 5 tutorial

This page records how Celeris reads and preprocesses the RELION 5 tutorial movies compared with the tutorial's own
RELION jobs. The timed comparison from movies to map is in [results.md](results.md).

Data: RELION 5 tutorial movies of beta-galactosidase (EMPIAR-10204; 24 K2 TIFF movies, 24 frames, 0.885 Å/px, 200 kV, 1.277 e/Å²/frame, gain.mrc).
RELION: the tutorial project's own jobs.

## Preprocessing vs RELION

- Per-micrograph defocus on the 24 micrographs, against a reference made from the particles after CtfRefine (which
  started from Celeris's values, so the reference may favour Celeris): median absolute difference 18 Å for Celeris and
  20 Å for CTFFIND 4.1.14 run as RELION's CtfFind runs it (record
  [preprocess-motion-ctf.md](../records/benchmarks/preprocess-motion-ctf.md), section 5).
- Drift per movie and the particle picks were compared with the tutorial's jobs during development; those comparisons
  were not kept as a record and are not quoted here.

## Conventions that affect a comparison

1. **TIFF y-orientation (an option).** Celeris reads TIFF frames in file row order; RELION's micrographs
   of the same movies are their y-mirror (gain applied "as is" by RELION, "flip y" by Celeris).
   Without `flip_y` on: coordinates are mirrored relative to RELION's, astigmatism angles are mirrored, and a
   reference of known hand would not fit. De novo maps take an arbitrary hand either way. The default is False
   (file row order): agreement with cryoSPARC on EMPIAR-10025 suggests that cryoSPARC reads TIFF frames as stored.
   CryoSPARC (Structura Biotechnology) was run under its academic licence for the comparisons reported here.
2. **Frame of reference of motion correction.** Celeris's shifts are relative to the frame average, RELION's to
   frame 1; particle coordinates differ by the mean drift. Not an error; matters for exporting
   to RELION polishing and for comparing coordinates.
