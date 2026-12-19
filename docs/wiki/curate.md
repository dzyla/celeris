# Curate: which micrographs go on to picking

## In plain words

Not every micrograph is worth using. Some show broken or empty ice, some are smeared, and in some the ice is so thick
that the protein disappears. Particles from such pictures cost time and can make the final map worse.

This step helps you choose. It puts the measurements made for every micrograph side by side, suggests which ones to
leave out, and lets you look at them and decide. No picture is changed or deleted, so you can change your mind later.
It pays to be strict about pictures that are clearly bad and patient with those that only look unusual.

## The problem

A collection holds good micrographs and bad ones: empty or broken holes, thick ice, carbon, drift that smeared the
high frequencies, a CTF fit that found no rings. Particles picked on a bad micrograph cost classification time and,
if they survive 2D cleaning, resolution. *Curate micrographs* (Curate) decides, micrograph by micrograph, which of a
[[motionctf]] job's micrographs are worth picking. Each micrograph is judged by the numbers motion correction and CTF
fitting measured on it: how far out its Thon rings were fitted, its defocus and astigmatism, the tilt of its
local-defocus plane, its drift and local motion, and its ice. Limits are proposed, you go through the micrographs with
the verdicts shown and keep or reject any by hand, and picking jobs given the Curate job pick only the accepted ones.
Nothing here touches the images. The question is which measurement says "bad" reliably.

## The idea in simple terms

Curation is a checklist with a few hard rules and a few warnings. A hard rule (a **limit**) leaves a micrograph out:
its Thon rings fade before 10 Å, or it was taken so far from focus that its high-resolution signal spreads out of any
reasonable box. A warning (a **flag**) only marks a micrograph for you to look at: unusual astigmatism, a defocus close
to focus, a CTF fit between 8 and 10 Å. Celeris makes a number a hard rule only where leaving such micrographs out was
shown to improve a map; everything else is a flag, because a limit that looks sensible can throw away good particles.

The picture leaves out that the numbers interact: motion that cost resolution already shows as a poor CTF fit, and a
micrograph on tilted ice cannot be fitted as far out as a flat one. The rules below account for both.

## The model

Each micrograph $m$ is a vector of statistics $v_m = (v_{m,1}, \ldots)$, read from the MotionCtf job's catalog:

| Statistic | From |
|---|---|
| CTF fit resolution (Å) | how far out the fitted Thon rings agree with the spectrum ([[motionctf]]) |
| defocus (Å) | $(\Delta f_U + \Delta f_V) / 2$ |
| astigmatism (Å) | the absolute difference between the two defoci, $\Delta f_U$ and $\Delta f_V$ |
| CTF fit score | the fraction of the spectrum's variance the CTF model explains |
| phase shift (°) | the phase plate shift fitted for the micrograph or read from its imported CTF |
| Thon rings | the number of rings in the CTF fit band |
| CTF fit failed | no ring agrees with the fit, or its defocus is at a bound of the search ([[motionctf]]) |
| local-defocus tilt (°) | the tilt of the plane fitted to the $3 \times 3$ regions' defocus |
| total drift (Å) | the path length of the whole-frame shifts |
| local motion residual (Å) | rms of the patch shifts about the smooth motion model |
| ice thickness (Å above the thinnest) | $\Lambda \ln (I_{ref} / I)$ from the counts each micrograph recorded |
| water ring (%) | the 3.7 Å ice ring's excess over the spectrum's background |

A limit is a pair $[\ell_c, u_c]$ per statistic $c$ (either side may be absent), and a micrograph is accepted when

$$\ell_c \leq v_{m,c} \leq u_c \quad \mathrm{for\ every}\ c \ \mathrm{where}\ v_{m,c}\ \mathrm{is\ measured}$$

A missing value (no counts for the ice thickness, a job with `ctf` none, a micrograph without patches) never rejects.
Your own verdict on a micrograph, when you gave one, overrides the limits.

**Phase shift.** On the *Every micrograph* panel, choose *Phase shift* under *+ limit* or select a range on the
phase shift plot. The limits use the recorded degrees, including negative values and zero. Leave either end blank
to keep that side open. A micrograph without a recorded phase shift passes this check.

**Flags.** Three values are flags by default: an astigmatism over 2,000 Å, a defocus under 3,000 Å, and a CTF fit
worse than 8 Å but within the CTF-fit limit (10 Å). A flagged micrograph is kept, and counted and named in the
summary, the review list, the micrograph panel, the Live session's micrograph gate and the MotionCtf and Extract
summaries. A limit you set at the flag or inside it (`max_astigmatism_a`, `min_defocus_a`, `max_ctf_fit_a`, or a value
on the panel) replaces the flag, and the micrographs beyond it are then left out; a looser limit leaves the band
between the two flagged. The CTF-fit flag applies only below a limit: on negative stain, with no CTF-fit limit, no fit
is flagged.

**The tilt floor.** On tilted ice the defocus changes across the micrograph by $\Delta z$, and the CTF phase
$\pi \lambda \Delta z / d^2$ then varies by $\pi$ at $d = \sqrt{\lambda \Delta z}$: the Thon rings average out there,
whatever the quality of the micrograph. For a micrograph whose local-defocus plane is believable (slope above 5
standard errors, tilt of at least 15°), the CTF-fit limit is therefore at least $1.3 \sqrt{\lambda \Delta z}$. On a
micrograph 4,000 Å across, tilted by 40° at 300 kV, $\Delta z \approx$ 3,360 Å and the floor is 10.6 Å.

**Motion.** Drift and local motion have no physical limit, so they are limited only on request: with
`motion_outliers` the upper limit is the median plus `outlier_mad` robust standard deviations of the job's
micrographs,

$$u = \mathrm{med}(v) + k \cdot 1.4826\, \mathrm{med}\, |v - \mathrm{med}(v)|$$

This is off by default, because motion that cost resolution already lowers the CTF fit resolution, which is limited
anyway; a motion limit alone also rejects micrographs whose fits are good and whose particles are plainly visible.

**Ice.** The ice thickness is relative to the job's brightest micrographs (the 98th percentile of the recorded
exposure), so it shifts a little as micrographs are added, and its scale depends on `ice_mfp_a` ([[motionctf]]).
The thinnest micrographs are often empty or broken holes, the thickest give poor CTF fits: `min_ice_a` and
`max_ice_a` are worth setting once you have seen the histogram, not before.

## A worked example

Figure 1 applies the default limits and flags to the statistics of 400 simulated micrographs: most with CTF fits
around 4.6 Å and defocus between 0.6 and 3.2 µm, a tail of poor fits from 7 to 16 Å, five micrographs beyond 4 µm,
five closer to focus than 0.3 µm and twelve with an astigmatism over 2,000 Å. The fits worse than 10 Å and the
micrographs beyond 4 µm are left out; the fits between 8 and 10 Å, the micrographs close to focus and the astigmatic
ones are flagged and kept. A good limit cuts off a tail; a limit that cuts into the middle of a histogram rejects
ordinary micrographs.

{{figure curate-limits "Curate's defaults on 400 simulated micrographs: histograms of the CTF fit resolution, the defocus and the astigmatism, split into micrographs kept, flagged and kept, and left out (by any limit). Dashed lines: limits; dotted lines: flags. Computed with `celeris.curate.limits`, `judge` and `flagged`."}}

## Why the defaults are what they are

The evidence comes from public data sets, scored where possible by the map-model FSC against a deposited model.

**Astigmatism is a flag, not a limit.** On EMPIAR-10031 (MAVS filaments, 100 micrographs, CTF fits 3.5 to 6.5 Å) a
2,000 Å limit left out 51 micrographs holding 52 % of the deposited filament segments. A refinement's particles were
reconstructed at fixed poses with and without them and scored against the deposited model (PDB 3J6J):

| Particles | Map-model FSC, 8 to 5 Å | 5 to 4 Å |
|---|---|---|
| Defocus limit applied (8,192) | 0.440 | 0.308 |
| Also without the astigmatic micrographs (3,945) | 0.407 | 0.263 |
| A random 3,945 of the 8,192 (three draws) | 0.393 to 0.432 | 0.253 to 0.290 |
| Only the astigmatic micrographs (4,247) | 0.424 | 0.283 |
| A random 4,247 of the 8,192 | 0.418 | 0.261 |

The astigmatic micrographs' particles were as good as random ones, and leaving them out lost signal. On nine other
public data sets checked (EMPIAR-10025, -10028, -10097, -10216, -10345, -10444, -10671, -13508 and the negative-stain
-11400) no micrograph exceeded 2,000 Å.

**The far-defocus limit stays.** On the same data set the 9 micrographs beyond 40,000 Å (43,300 to 50,050 Å) made a
worse map than a random set of the same size (2,368 particles: map-model FSC 8 to 5 Å 0.149 against 0.375), and the
map without them beat the map with them (5 to 4 Å 0.308 against 0.249). Refitted with the CTF search's bound at 80,000
Å instead of 50,000 Å, each kept its defocus within 30 Å, and their map was unchanged: the bound did not cut the fits
short; the micrographs are simply far from focus.

**Close to focus is a flag.** A 3,000 Å limit left out 3 of 100 micrographs of EMPIAR-10216 (2,855 to 2,896 Å, CTF
fits of 5.9 Å) and no refinement showed that leaving them out helps, while a collection made close to focus on purpose
would lose every micrograph. CTF fits stuck at the lower bound of the defocus search are a different case: they are
failed fits, left out by `drop_failed_ctf` under their own name.

**The CTF-fit limit is 10 Å, with 8 to 10 Å a flag.** EMPIAR-10097 (influenza haemagglutinin on grids tilted by 40°)
has fits of 8.8 to 10.5 Å on the 97 micrographs a refinement used (53,611 particles, C3). Its particles were
reconstructed at fixed poses, split by their micrograph's fit, and scored against PDB 6WXB:

| Particles | CC_mask | Map-model FSC 0.5 |
|---|---|---|
| All 53,611 | 0.630 | 7.75 Å |
| Fits under 10 Å (30,527) | 0.630 | 7.70 Å |
| A random 30,527 | 0.621 | 7.77 Å |
| Fits of 10 Å or worse (23,084) | 0.596 | 7.99 Å |
| A random 23,084 (two draws) | 0.612 to 0.613 | 7.78 to 7.79 Å |

The fit ranks the particles: fits of 10 Å or worse gave worse particles than random ones, and the map without them
was as good as the map with them. But fits between 8.8 and 10 Å are the better half of this collection: an 8 Å limit
would have left out every micrograph. With the 10 Å limit and the tilt floor, 2 of the 100 micrographs are left out
and 1 is flagged.

**Failed CTF fits are left out** (`drop_failed_ctf`): an untrusted CTF is not a judgment call. Fits that failed only
because two halves of the micrograph disagree, at a good fit resolution and an in-range defocus, are kept: no map
showed that leaving them out helps. On negative stain the rule is off, because stain fits often have no rings.

## The algorithm

1. Read every micrograph's statistics of the MotionCtf job into one table (ice thickness from the exposures).
2. Resolve the limits from the settings (0 = no limit); with `motion_outliers`, the automatic drift and local-motion
   limits from that table (at least 10 micrographs).
3. Judge every micrograph; each rejected one carries the list of limits it failed, each flagged one its flags.
4. Mode `review` (the default): the job waits; its page shows every micrograph with its statistics, the limits'
   verdict and yours. You keep or reject micrographs and confirm. Mode `auto`: finish at once. Mode `panel`: the
   limits and the hand decisions of the MotionCtf job's micrograph panel decide, and a change there applies at once to
   every micrograph not yet picked.
5. Finishing writes the table (statistics, verdicts, the reason), the histograms with the limits, and the limits used
   into the summary.
6. Micrographs that arrive later (more movies, a live session) are judged by a picking job against the *stored*
   limits when it reaches them, with your verdicts still winning.

A confirmed review can be reopened while no job that uses it has started.

## In the code

The table of statistics; note the astigmatism as $|\Delta f_U - \Delta f_V|$ and the ice thickness computed here from
the exposures:

{{code celeris.curate.micrograph_table}}

The limits, with the automatic median and MAD rule for drift and local motion:

{{code celeris.curate.limits}}

The verdict: a missing value never rejects, each failed limit is named, and a tilted micrograph's CTF-fit limit is at
least its tilt floor.

{{code celeris.curate.judge}}

{{code celeris.curate.tilt_fit_floor}}

Which flags apply under a set of limits:

{{code celeris.curate.flag_limits}}

What a picking job asks for every micrograph, including ones that arrived after the job ran:

{{code celeris.curate.accepted}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `mode` | review | review: you go through the micrographs and confirm; auto: the limits decide alone; panel: the MotionCtf job's micrograph panel decides (the limit settings below are not used). |
| `max_ctf_fit_a` | 10 | Reject a CTF fitted only to worse than this (Å); fits between 8 Å and the limit are flagged and kept. The most useful limit: it catches thick ice, drift and carbon at once. 0: no limit (the negative-stain default). |
| `min_defocus_a` | 0 | Reject nearer to focus than this (Å); 0: no limit, and micrographs under 3,000 Å are flagged. |
| `max_defocus_a` | 40,000 | Reject further from focus than this (Å). |
| `max_astigmatism_a` | 0 | Reject a larger difference between the CTF's axes (Å); 0: no limit, and micrographs over 2,000 Å are flagged. |
| `drop_failed_ctf` | on | Reject a micrograph whose CTF fit failed with no Thon ring agreeing or its defocus at a bound of the search. With `ctf` flip such a micrograph is also left out (it is not phase-flipped either), except on negative stain, where it is kept. Each one is listed with the reason its fit failed. Off on negative stain. |
| `min_ctf_rings` | 0 | Fewest Thon rings in the CTF fit band; 2 leaves out the fits MotionCtf warns about (close to focus, the defocus is not constrained). |
| `min_ctf_score` | 0 | Lowest CTF fit score (0: no limit). |
| `min_phase_shift_deg`, `max_phase_shift_deg` | blank, blank | Keep fitted or imported phase shifts within this inclusive range in degrees. |
| `max_ctf_tilt_deg` | 0 | Steepest local-defocus plane (°; 0: no limit). |
| `max_drift_a`, `max_local_rms_a` | 0, 0 | Fixed motion limits (Å; 0: none, or automatic with `motion_outliers`). |
| `motion_outliers`, `outlier_mad` | off, 5 | Automatic motion limits at the median plus `outlier_mad` robust standard deviations. |
| `min_ice_a`, `max_ice_a` | 0, 0 | Ice thickness limits in Å above the job's thinnest micrographs (0: none). |
| `max_ice_ring` | 0 | Water-ring limit (%), for micrographs without counts (imported, normalised); 0: none. |

## Reading the results

- The figure shows one histogram per statistic, with the limits as dashed lines and the number each limit rejected,
  as in Figure 1.
- "Only N % of micrographs accepted" (below half) is a warning: usually a limit that does not suit this data set
  (negative stain, a different detector, a collection close to focus), rarely a bad session.
- The summary lists how many micrographs each limit rejected, how many you kept or rejected by hand, and how many were
  flagged and kept.
- Curation by these numbers does not see the particles. When a refinement exists, [[bestmicrographs]] ranks the
  micrographs by the good particles they actually gave and suggests limits from that, which is the stronger test.

## Pitfalls

- **A strict CTF-fit limit on tilted or thick data** can leave out every micrograph; the tilt floor handles tilted
  ice, not thick ice. Look at the histogram before tightening a limit.
- **Ice limits set before the histogram is seen.** The scale is relative to the job and to `ice_mfp_a`; a value from
  another session means nothing here.
- **Motion limits** reject micrographs whose CTF fit shows the motion did not matter; leave `motion_outliers` off
  unless the CTF fit misses something you can see.
- **A job keeps the limits it was made with.** A Curate or Extract job given hard limits where the defaults only flag
  (an astigmatism, a defocus close to focus, a CTF fit of 8 Å) leaves those micrographs out, and an Extract job keeps
  its micrograph gate's limits through *Change settings*. The summary lists the limits a job used; make a new Curate
  or Extract job to use other limits.
- **Negative stain** has rings only to about 15 Å: use the stain defaults (no CTF-fit limit, `drop_failed_ctf` off).

## References

{{refs rice2018 mindell_grigorieff2003}}
