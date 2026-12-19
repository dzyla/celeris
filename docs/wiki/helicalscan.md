# HelicalScan: helical symmetries scanned against the class averages

## In plain words

In many filaments the same protein repeats like the steps of a spiral staircase. To compute a map you need to know how
high each step is and how far it turns, and there are often several possible answers.

This job tests them one after another. If you walk up a spiral staircase by one step and turn with it, everything
looks the same again. So if a guess is right, one part of the filament predicts how another part must look. The job
hides a part of the data, predicts it from the rest, and ranks the guesses by how well that works. You choose a
candidate from the list and test it in a refinement.

## The problem

The layer lines of a filament's power spectra constrain the helical lattice but often do not determine it: lattices of
one pitch whose Bessel orders differ by one put lines at the same heights, a power spectrum does not show the hand,
and at the resolution of early class averages few lines are seen ([[helicalindex]]). The class averages hold more than
their power spectra: the phases, that is, where along the axis and across it the density lies. A candidate symmetry
makes a testable prediction about them, and that prediction can be checked on data the candidate was not fitted to.
**HelicalScan** (*Helical symmetry scan*) lists candidate helical symmetries (the **rise** $p$ in Å per subunit along
the axis, the **twist** $\Delta\phi$ in degrees per subunit about it, and the point group $C_n$ about the axis) over a
range the user gives, ranked by how well each predicts the filament's 2D class averages. Its input is a 2D
classification of filament segments, or a selection of its classes. The job proposes; the user chooses one candidate
on its page, and from then on the job is the `helix` input of a helical refinement, as for [[helicalindex]]. Helical
work is experimental in Celeris. In the dashboard this scan runs as the scan method of [[helicalsymmetry]], with the
same settings (its rise window reaching 30 Å by default); the HelicalScan job type itself is not offered in the New job
list and is made from the Python API or MCP.

## The idea in simple terms

A class average of a straight helix is one side view of it. Because the helix repeats itself after one screw step, the
same image shifted along the axis by one rise is the side view seen after turning the filament by one twist. A single
class average is therefore a whole set of side views from different directions, at known angles if the symmetry is
right. The scan guesses a symmetry, uses all but one of those views to predict the one left out, and scores how well
the predictions match: a wrong symmetry puts the views at the wrong angles, and they predict each other badly.

## The model

A helix is unchanged by a turn of $\Delta\phi$ about its axis combined with a move of $p$ along it (DeRosier and Moore
1970; the class-average reconstruction of Desfosses et al. 2014). Its projection at azimuth $\alpha + k\Delta\phi$ is
therefore the projection at $\alpha$ moved by $kp$ along the axis. Under a candidate, one class average $I$ (its
segments at one azimuth) is a set of views $V_k(z, x) = I(z + kp, x)$ at azimuths $\psi_k = k\Delta\phi$ (and
$\psi_k + 360° j/n$ under Cn).

Row by row (height $z$) and at radial frequency $k_x$ across the axis, the 1D transform of a view is, by the
projection theorem, the value of the slice's 2D transform on a circle of radius $|k_x|$ at the view's azimuth; the
mirror view at $\psi + 180°$ gives its complex conjugate. On that circle the transform is a sum of Bessel orders,

$$F(k_x, \psi) = \sum_n a_n(k_x)\, e^{i n \psi}$$

with orders bounded by the filament's outer radius $r$ ($J_n(2\pi k_x r)$ is negligible for $n > 2\pi k_x r$) and,
under Cn, multiples of $n$ only. With independent order amplitudes of prior power $w_n(k_x)$ (the area-weighted mean of
$J_n^2$ over the filament's cross-section) the values over azimuth are a Gaussian process with covariance

$$\kappa(\Delta\psi) = \sum_n w_n(k_x)\, e^{i n \Delta\psi}$$

Each view is predicted from the class's other views by the kriging (Gaussian-process regression) mean; leaving out a view and its mirror has a
closed form, $r_B = ([K^{-1}]_{BB})^{-1} [K^{-1} y]_B$. A view never predicts itself: the other views are the same
image at other heights, i.e. other rows. A class's score is, at each radial frequency, the correlation of its views
with their predictions, averaged over the frequencies weighted by the views' power (the same weights for every
candidate); a candidate's score is the mean over the classes, its error the standard error over them.

Before scoring, the equator (the mean along $z$ of every column, the projection of the cylindrical average, the same
for every symmetry) is removed from each class average, and the rows that a circular mask cuts are left out. The
covariance is even in $\Delta\psi$, so twist and $-$twist score alike: the hand is not determined.

## A worked example

On the 2D class averages of the type IVb pilus of EMPIAR-13411 (87,388 segments in 30 classes, 3.09 Å per pixel;
deposited EMD-60902: 8.014 Å / 94.553°, C1), scanned at 8 Å over a rise of 1 to 20 Å, a twist of 40 to 140° and C1 to
C6, the first candidate was 7.97 Å / 94.0° in C1 (score 0.691 ± 0.010); the second was 7.97 Å / 86.0°
(0.675 ± 0.009). The second is the twist reflected about 90° (180° − 94°): a different lattice, whose views lie at the
azimuths of the first's mirror image modulo half turns, so that the class averages separate the two only weakly. Only
C1 lattices and a few $C_2$ to $C_6$ ones explained the observed layer lines. Without the layer-line filter, lattices
with a rise far below the resolution (1.9 and 3.8 Å) scored about as high (0.62 to 0.63): a class average cannot test
a rise it does not resolve, and those lattices explain none of the observed lines. On simulated helices (12 noisy
class averages of 48 pixels at 4 Å) the truth ranked first for a C1 helix of 12 Å / 77.7° and for a C3 helix of
12 Å / 30° (first, or tied with the first), within one grid step.

## The algorithm

1. The class averages (the classification's stored ones, turned so the axis is vertical) are Fourier-cropped to the
   scan's resolution $d$, centred on one common axis, cropped across the axis to the filament, and their equator
   removed.
2. Grid per point group: steps of what a class average of length $L$ can tell apart - a rise error $\delta p$ moves
   the subunit $L/(2p)$ steps from the centre by $L\,\delta p/(2p)$, a twist error turns it by an arc $r L\,
   \delta\phi/(2p)$; both are kept below half the resolution: $\delta p / p = d / L$ (a geometric grid in rise) and
   $\delta\phi = p\, d / (r L)$.
3. Filter: every grid point's lattice is checked against the layer lines observed in the segments' sum of power
   spectra (the rule of [[helicalindex]]: a line is explained when the lattice's lowest Bessel order on it lies in the range its
   radial position allows). Only lattices explaining at least 60 % of the best share are scored.
4. The best local maxima of each point group are refined on grids three times finer, and duplicates merged.
5. Ranking and ambiguities: ties with the best (the per-class differences, paired); multiples of a better screw;
   Bessel order shifts of a lattice (the same pitch, $1/p$ differing by an integer over the pitch); lattices of the same
   1-start pitch.

## In the code

{{code celeris.helscan.Scorer}}

{{code celeris.helscan.order_shift}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `segments` (input) | | The filament 2D classification, or a selection of its classes. |
| `rise_min_a`, `rise_max_a` | 1, 20 | The rise range scanned (Å). |
| `twist_min_deg`, `twist_max_deg` | 0, 180 | The twist range scanned (°); a twist and its negative are one candidate. |
| `point_group` | search | One fixed point group, or search: every $C_n$ up to `cn_max`. |
| `cn_max` | 6 | The largest $C_n$ searched. |
| `res_a` | 0 | The scan's resolution (Å): the class averages are Fourier-cropped to it (0: their Nyquist). |
| `radius_a` | 0 | The filament's outer radius (Å), which bounds the Bessel orders (0: from the picking or the class averages). |
| `max_classes` | 16 | The largest classes scored, each holding at least 1 % of the segments (1 to 64). |
| `n_keep` | 20 | Candidates listed. |
| `max_scored` | 20000 | Grid points scored per point group at most. |
| `whiten` | on | Divide the class averages by the square root of their mean amplitude spectrum. |

## Reading the results

- **The candidate table**: per candidate its rise, |twist|, point group, pitch, score and error, whether it ties with
  the best, the share of the observed layer lines it explains, and its relations to better candidates. A tie is a
  statement that the class averages do not tell the two apart; refinements of both, compared on the same particles,
  do.
- **The landscape**: per point group every scored lattice (rise against |twist|), the listed candidates marked.
- Lattices whose twist is near a rational fraction of a turn (for example 90° or 120°) score lower than their
  neighbours: their views fall on few azimuths, and the predictions have less to go on. Peaks on either side of such a
  twist are common; the twist between them is still possible.

## Pitfalls

- **An unpublished method**: the scoring by prediction of the class averages is Celeris's own, validated only on the
  data above. The established test of a candidate is a helical refinement with it (iterative helical real-space
  reconstruction, Egelman 2000), compared with refinements of the other candidates on the same particles.
- **Ties are answers**: a tie says the class averages cannot tell two lattices apart; refine both.
- **The hand**: twist and $-$twist score alike; the hand must come from a map.
- **Rises below the resolution**: the scan cannot test them; the layer-line filter removes the lattices that explain
  no observed line, not the ones that merely cannot be tested.

## References

{{refs derosier_moore1970 desfosses2014 klug1958 egelman2000}}
