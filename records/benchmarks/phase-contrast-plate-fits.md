# CTF fits with a phase shift on public phase-plate micrographs

**Provenance.** Transcribed, not recomputed, from the messages of commits 77b3ed860, 8efe95809 and cce50e806 and,
for the "warned" and "agree with CTFFIND" counts, from the development notes committed with 8efe95809 (an internal
note, not part of the release). Every other number here is stated in a commit message; no archived run output. No
shipped script reproduces them; they were MotionCtf jobs on the public micrographs named.

Values copied from the commits that measured them (hashes below); no value was recomputed for this page.

## EMPIAR-10269 (streptavidin, Volta phase plate), all 235 micrographs

Micrographs at 1.053 Å per pixel, fitted by MotionCtf's CTF step with the job's defaults ($Q_0$ 0.10). References:
CTFFIND 4.1.14 with a phase search (0 - 180 deg, $Q_0$ 0.07, 30 - 3 Å), and the per-micrograph median of the
deposited values. Agree = mean defocus within max(300 Å, 5 %) and total phase (amplitude contrast plus shift) within
15 deg. CTFFIND is compared on the 170 micrographs where its fit is finer than 8 Å; the deposited values on 205
micrographs, 41 of them with a deposited defocus below 0.5 µm.

| fit | failed | warned | median fit resolution | agree with CTFFIND (of 170) | agree with deposited (of 205) | of these, below 0.5 µm (of 41) | source |
|---|---:|---:|---:|---:|---:|---:|---|
| zero shift (`phase_shift` off; auto on these movies, which have no acquisition file) | 80 | 143 | 5.84 Å | 0 | 0 | 0 | commit 77b3ed860 |
| `phase_shift` fit, default band only | 29 | 12 | 3.65 Å | 117 | 149 | 15 | commit 77b3ed860 |
| `phase_shift` fit, with the finer band for weak phase fits (shipped) | 17 | 7 | 3.60 Å | 118 | 160 | 25 | commit 8efe95809 (failed, deposited, below 0.5 µm, median) and the development notes of that commit (warned, CTFFIND) |

Without a shift, 155 of the 235 micrographs gave a defocus near 1,700 Å, a no-phase alias (commit cce50e806).
CTFFIND agreed with the deposited values on 121 of 154 micrographs by the same rule (commit cce50e806).

## EMPIAR-10084 (haemoglobin, Volta phase plate, close to focus; commit 77b3ed860)

32 movies motion-corrected (1.05 Å per pixel, $Q_0$ 0.07), 22 of them below 0.5 µm by the deposited table.

| fit | failed | agree with CTFFIND 4.1.14 (of 32) |
|---|---:|---:|
| zero shift | 7 | 1 |
| `phase_shift` fit | - | 29 |

The deposited CTF table places 21 near-focus micrographs near 2,900 Å / 130 deg, where the rings hold 0 - 1 windows
against decoys; CTFFIND and Celeris agree near 5,800 Å / 55 deg there, so the deposited values are not the reference.
