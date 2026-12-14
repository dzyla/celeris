# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The tilt axis of a set of tilt series, decided once for the set (TomoMotionCtf).

The nominal tilt axis (the mdoc's) belongs to the camera frame SerialEM displayed. Movies saved as frames can be stored
turned or mirrored against that frame, and then they are so for every series of a session: EMPIAR-11983's TIFFs are
y-mirrored (the axis at -84.4 deg in the tilt images, the mdoc's +84.4), EMPIAR-10988's and -10499's anti-transposed
(-90 - the mdoc's). A mirror (s = -1 below) fits the images and the defocus gradient as well as the true frame does,
but the tomograms are then the mirror image of the specimen: TomoMotionCtf reads TIFF movies y-flipped by default
(flip_y auto, RELION's convention) and warns when the set's axis is still a mirror. One series alone often cannot tell: the axis search scores lines 11 deg apart within a third of its
peak's height, and the defocus gradient across the axis, which decides between psi and psi + 180 (the hand), is clear
only on some series. Decided series by series, EMPIAR-11983's 48 series ended with mixed hands (TomoMotionCtf:
psi -84 on the series with a clear gradient, +96 on the others).

Model: psi = s x nominal + c, s = +-1, c = 0 / 90 / 180 / 270 deg (the eight turns and mirrors of an image frame; `T`).
Evidence of a series (`measure`, from its tilt images at 24 A and its tilts' defocus planes):
  line   the axis search's best line (tomo_align.find_tilt_axis) and the scores of the candidate lines of its nominal
         (axis_scores at s x nominal + c mod 180): a vote for the candidate nearest the best line (within LINE_TOL_DEG),
         weight = its lead over the other candidates / the peak's height above the median of all directions, counted
         when >= tomo_align.AXIS_CLEAR (the per-series rule's 0.1)
  hand   the defocus gradient across the axis against tan(tilt) (tomo_align.orient_axis' regression): z = slope / se
         along psi, positive when the hand agrees; clear at |z| >= HAND_Z
  gradient line  the same gradient tells the axis line from the line turned by 90 deg (the axis is perpendicular to
         it): GRAD_LINE_W added to the line score (not to the series counts that adopt a turn) when |z| along one is
         clear and GRAD_LINE_RATIO times that along the other; a series' own rule keeps the nominal line against an
         image line 90 deg from it that its gradient contradicts
Decision (`decide`): a turn (a line >= TURN_DEG from the nominal's) is a candidate only with the gradient's line vote for
it or a summed image lead >= TURN_LEAD (one series' own rule the same); T = the largest summed line vote, then the larger summed clipped z of the clear series, then the
orientation nearer the nominal. Adopted for every later series (fitted along it from the start, its own evidence still
measured) once MIN_AGREE more series agree than disagree on the line and on the hand; at the end decided again from all
series. A series whose evidence contradicts the set strongly (line: the set's line no better than the median direction
in its images; hand: its gradient at |z| >= STRONG_Z for the other hand) keeps its own axis and is named in a warning. Without line votes for any T (nothing explained by a turn or mirror: a nominal
off by another angle), every series keeps its own decision, as before.
"""
from __future__ import annotations

import math

import numpy as np

LINE_TOL_DEG = 5.0       # the best line within this of a candidate line: a vote for that candidate
LINE_SEP_DEG = 5.0       # candidate lines closer than this are one line (a nominal near 0 / 45 / 90 deg)
HAND_Z = 3.0             # a defocus gradient is clear at |slope / se| >= this (orient_axis' rule)
Z_CAP = 10.0             # one series' hand vote counts at most this much
MIN_AGREE = 2            # adopted for later series when this many more series agree than disagree
STRONG_LINE = 1.0        # a series keeps its own line against the set only when the set's line scores no better than the
                         # median of all directions in its images (its best line leads it by >= 1 x the peak's height
                         # above the median) and its peak is clear (z >= STRONG_LINE_Z): a session has one camera frame,
                         # and a lamella's curtaining stripes can pull one series' best line 10 - 20 deg off
STRONG_LINE_Z = 4.0
STRONG_Z = 6.0           # ... its own orientation when its defocus gradient says the other hand at |z| >= this
GRAD_LINE_W = 1.0        # a series' defocus gradient votes for the axis line perpendicular to it with this weight (a
                         # clear image vote's at most) when its slope along one of two perpendicular lines is clear
GRAD_LINE_RATIO = 2.0    # (|z| >= HAND_Z) and at least this many times the other's: it tells a line from the line
                         # turned by 90 deg, which the image vote alone can confuse at low contrast (a truth series at
                         # 1.5 um defocus: the turned line won the image vote 0.220 vs 0.185, median 0.178, and the
                         # whole alignment failed; its gradient was z -0.3 across that line)
EXTRAP_LEAD = 0.5        # a series of another mdoc axis than the ones the set's turn was measured on keeps its own line
                         # when that line leads the set's by this share of the peak's height (and z >= STRONG_LINE_Z):
                         # EMPIAR-13735's sllt series lead by 0.90 / 0.75 and register onto the deposited tomograms with
                         # their own lines (cc 0.39 / 0.51; 0.02 / 0.03 with the set's), though sllt0064's defocus
                         # gradient points at the set's line; a lead of a few % is no evidence against the set
TURN_DEG = 45.0          # an axis line this far from the nominal's is a turn (the nominal's +- 90 deg, or a mirror of a
                         # nominal near 45 deg): it is taken only with the defocus gradient's line vote for it or a
TURN_LEAD = 0.75         # summed image lead of at least this (a truth series at 1.5 um, gradient z 2.0 for the nominal and
                         # -0.1 for the turn: lead 0.52 for the turned line, alignment 322 A rms; EMPIAR-10499's 65
                         # series that need the turn: 1 of 54 image votes >= 0.75, the gradient for it on all 65, z 3.6-140)
TURNS = ((1, 0), (-1, 0), (-1, 180), (1, 180), (1, 90), (1, 270), (-1, 90), (-1, 270))


def wrap(a: float) -> float:
    """Angle in (-180, 180]."""
    a = (float(a) + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def line_diff(a: float, b: float) -> float:
    """Distance (deg) between two axis lines (mod 180)."""
    d = abs((float(a) - float(b)) % 180.0)
    return min(d, 180.0 - d)


def psi_of(t, nominal: float) -> float:
    s, c = t
    return wrap(s * float(nominal) + c)


def describe_turn(t) -> str:
    s, c = t
    if s == 1:
        return "as the mdoc" if c == 0 else f"the mdoc's + {c} deg"
    return "mirrored: psi = -mdoc" if c == 0 else f"mirrored: psi = {c} - mdoc" if c != 270 else "mirrored: psi = -90 - mdoc"


def candidate_lines(nominal: float) -> list[float]:
    """The distinct axis lines (deg, 0 - 180) of the eight turns and mirrors of a nominal axis."""
    out = []
    for t in TURNS:
        ln = psi_of(t, nominal) % 180.0
        if all(line_diff(ln, x) >= LINE_SEP_DEG for x in out):
            out.append(ln)
    return out


def gradient_stats(tilt_deg, slopes) -> dict | None:
    """The defocus gradient's regression on tan(tilt), per image axis (slopes (T, 2): defocus change per A of image x /
    y): enough to give orient_axis' slope and its error along any direction (`hand_z`)."""
    sl = np.asarray(slopes, np.float64).reshape(-1, 2)
    t = np.asarray(tilt_deg, np.float64)
    ok = np.isfinite(sl).all(1) & (np.abs(t) >= 10)
    if ok.sum() < 4:
        return None
    x, y = np.tan(np.radians(t[ok])), sl[ok]
    sxx = float((x * x).sum())
    g = (x[:, None] * y).sum(0) / sxx
    r = y - x[:, None] * g[None]
    R = r.T @ r
    return dict(gx=float(g[0]), gy=float(g[1]), rxx=float(R[0, 0]), rxy=float(R[0, 1]), ryy=float(R[1, 1]), sxx=sxx,
                n=int(ok.sum()))


def hand_z(ev: dict, psi: float) -> float | None:
    """slope / se of the defocus gradient along psi (orient_axis' regression), positive when it agrees with the
    series' hand (RELION: defocus = central + hand x depth, so it rises with tan(tilt) along Rz(psi) x for hand -1);
    None without a gradient."""
    g = ev.get("gradient")
    if not g:
        return None
    a = math.radians(psi)
    u = (math.cos(a), math.sin(a))
    k = g["gx"] * u[0] + g["gy"] * u[1]
    res = g["rxx"] * u[0] ** 2 + 2 * g["rxy"] * u[0] * u[1] + g["ryy"] * u[1] ** 2
    se = math.sqrt(max(res, 1e-30) / max(1, g["n"] - 1) / g["sxx"])
    return (k / se) * (1.0 if float(ev.get("hand", -1)) < 0 else -1.0)


def measure(images: list, tilt_deg, nominal: float, slopes, hand: float, device=None, log=None) -> dict:
    """One series' evidence: images = its tilts as tomo_align.axis_image gives them (or None where a tilt has none),
    tilt_deg their angles, slopes (T, 2) their defocus planes (NaN where none)."""
    from .tomo_align import AXIS_APIX, axis_scores, find_tilt_axis
    tilt_deg = np.asarray(tilt_deg, np.float64)
    ev = dict(nominal=round(float(nominal), 3), hand=float(hand), gradient=gradient_stats(tilt_deg, slopes))
    keep = [k for k, im in enumerate(images) if im is not None]
    if len(keep) < 5:
        return ev
    ims, t = [images[k] for k in keep], tilt_deg[keep]
    ax = find_tilt_axis(ims, AXIS_APIX, t, nominal, device, None, hand, log, prepared=True)
    if not ax.get("found"):
        return ev
    cand = candidate_lines(nominal)
    sc = axis_scores(ims, t, AXIS_APIX, cand)
    ev.update(line=round(float(ax["psi"]) % 180.0, 2), peak=float(ax["score"]), median=float(ax["score_median"]),
              z=float(ax["z"]), cand=[[round(c, 3), round(float(v), 5)] for c, v in zip(cand, sc)])
    height = max(ev["peak"] - ev["median"], 1e-9)
    b = int(np.argmin([line_diff(ev["line"], c) for c in cand]))
    if line_diff(ev["line"], cand[b]) <= LINE_TOL_DEG:
        others = [v for k, v in enumerate(sc) if k != b]
        lead = (float(sc[b]) - max(others)) / height if others else 1.0
        if lead >= _clear():
            ev.update(vote=round(cand[b], 3), weight=round(min(lead, 1.0), 3))
    return ev


def _clear() -> float:
    from .tomo_align import AXIS_CLEAR
    return AXIS_CLEAR


def _score_at(ev: dict, line: float) -> float | None:
    for c, v in ev.get("cand") or ():
        if line_diff(c, line) < LINE_SEP_DEG:
            return v
    return None


def decide(evs: list[dict], hand_possible: bool = True, final: bool = False) -> dict:
    """The set's tilt axis from the series' evidence (measure's dicts). While the series come in (final False) the
    line / hand are set when MIN_AGREE more series agree than disagree; at the end (final) when more agree."""
    best = None
    for t in TURNS:
        lf = la = 0
        L = H = Li = 0.0
        turned = False
        hf = ha = gf = ga = 0
        near = 0.0
        for ev in evs:
            n = ev["nominal"]
            psi = psi_of(t, n)
            near += math.cos(math.radians(psi - n))
            turned = turned or line_diff(psi, n) >= TURN_DEG
            if ev.get("vote") is not None:
                if line_diff(ev["vote"], psi) < LINE_SEP_DEG:
                    L, lf, Li = L + ev["weight"], lf + 1, Li + ev["weight"]
                else:
                    L, la, Li = L - ev["weight"], la + 1, Li - ev["weight"]
            z = hand_z(ev, psi)
            if z is not None and abs(z) >= HAND_Z:
                H += max(-Z_CAP, min(Z_CAP, z))
                hf, ha = (hf + 1, ha) if z > 0 else (hf, ha + 1)
            zp = hand_z(ev, psi + 90.0)
            if z is not None and zp is not None and max(abs(z), abs(zp)) >= HAND_Z \
                    and max(abs(z), abs(zp)) >= GRAD_LINE_RATIO * min(abs(z), abs(zp)):
                if abs(z) > abs(zp):                    # (in the score, not in the series counts that adopt)
                    L, gf = L + GRAD_LINE_W, gf + 1
                else:
                    L, ga = L - GRAD_LINE_W, ga + 1
        if turned and gf <= ga and Li < TURN_LEAD:
            continue                                    # a turn neither the gradient nor a clear image lead supports
        key = (round(L, 6), round(H, 6), round(near, 6))
        if best is None or key > best[0]:
            nf = sorted({round(float(ev["nominal"]), 2) for ev in evs if ev.get("vote") is not None
                         and line_diff(ev["vote"], psi_of(t, ev["nominal"])) < LINE_SEP_DEG})
            best = (key, dict(turn=list(t), line_score=round(L, 3), lines_for=lf, lines_against=la, hand_score=round(H, 2),
                              hands_for=hf, hands_against=ha, gradient_lines_for=gf, gradient_lines_against=ga,
                              nominals_for=nf))
    d = best[1]
    d["line_known"] = d["line_score"] > 0 and d["lines_for"] > 0
    need = 1 if final else MIN_AGREE
    d["line_set"] = d["line_known"] and d["lines_for"] - d["lines_against"] >= need
    d["hand_set"] = (d["hands_for"] - d["hands_against"] >= need) or (not hand_possible and d["line_set"])
    d["adopted"] = bool(d["line_set"] and d["hand_set"])
    return d


def own_axis(ev: dict, lean=None) -> tuple[float, str]:
    """A series' own axis, from its evidence alone (the per-series rule: the nominal line unless the images show
    another clearly - a candidate line then, else the best line itself; orientation by its defocus gradient when
    clear, else the one nearer `lean` (the set's), else nearer the nominal)."""
    from .tomo_align import AXIS_CLEAR
    n = ev["nominal"]
    line, why = n % 180.0, "nominal"
    if ev.get("line") is not None:
        height = max(ev["peak"] - ev["median"], 1e-9)
        s_nom = _score_at(ev, n)
        if ev.get("vote") is not None and line_diff(ev["vote"], n) >= LINE_SEP_DEG and s_nom is not None:
            if (_score_at(ev, ev["vote"]) - s_nom) / height >= AXIS_CLEAR:
                line, why = ev["vote"], "its images"
        elif ev.get("vote") is None and min(line_diff(ev["line"], c) for c, _ in ev["cand"]) > LINE_TOL_DEG \
                and line_diff(ev["line"], n) > LINE_TOL_DEG and s_nom is not None \
                and (ev["peak"] - s_nom) / height >= AXIS_CLEAR:
            line, why = ev["line"], "its images (no turn or mirror of the nominal)"
    if why != "nominal" and line_diff(line, n) >= 45.0 and _gradient_says_turned(ev, line):
        line, why = n % 180.0, "nominal (its defocus gradient is along the line its images show)"
    if why != "nominal" and line_diff(line, n) >= TURN_DEG and not _turn_supported(ev, line):
        line, why = n % 180.0, (f"nominal (its images favour {line:.1f} deg, a turn neither its defocus gradient nor a "
                                f"clear image lead supports)")
    gl = gradient_line(ev)
    if why != "nominal" and gl is not None:            # the gradient's own line (across it) against the image line
        tol = max(LINE_TOL_DEG, 3.0 * gl[1])
        if line_diff(line, gl[0]) > tol and line_diff(n, gl[0]) <= tol:
            line, why = n % 180.0, f"nominal (its defocus gradient puts the axis at {gl[0]:.1f} deg)"
    opts = [wrap(line), wrap(line + 180.0)]
    z = hand_z(ev, opts[0])
    if z is not None and abs(z) >= HAND_Z:
        return (opts[0] if z > 0 else opts[1]), f"line {why}, hand from its defocus gradient (z {abs(z):.1f})"
    ref = n if lean is None else lean
    return min(opts, key=lambda p: abs(wrap(p - ref))), f"line {why}, " + ("orientation nearer the nominal" if lean is None
                                                                             else "orientation of the set")


def gradient_line(ev: dict) -> tuple[float, float] | None:
    """The axis line the defocus gradient implies (perpendicular to it; deg mod 180) and its sd (deg, ~ 1 / z), when
    the gradient is clear (|z| >= HAND_Z along its own direction); else None."""
    g = ev.get("gradient")
    if not g:
        return None
    psi = math.degrees(math.atan2(g["gy"], g["gx"]))
    z = hand_z(ev, psi)
    if z is None or abs(z) < HAND_Z:
        return None
    return psi % 180.0, math.degrees(1.0 / abs(z))


def _turn_supported(ev: dict, line: float) -> bool:
    """A line turned from the nominal's (>= TURN_DEG) is supported for one series by its defocus gradient's line vote
    (clear across `line`, GRAD_LINE_RATIO times that along it) or by an image lead >= TURN_LEAD over every other
    candidate line."""
    if ev.get("vote") is not None and line_diff(ev["vote"], line) < LINE_SEP_DEG and ev.get("weight", 0) >= TURN_LEAD:
        return True
    z, zp = hand_z(ev, line), hand_z(ev, line + 90.0)
    return (z is not None and zp is not None and abs(z) >= HAND_Z and abs(z) >= GRAD_LINE_RATIO * abs(zp))


def _gradient_says_turned(ev: dict, line: float) -> bool:
    """The series' defocus gradient is clearly along `line` rather than across it: the line is the axis turned by 90
    deg (the gradient-line vote of `decide`, for one series)."""
    z, zp = hand_z(ev, line), hand_z(ev, line + 90.0)
    return (z is not None and zp is not None and abs(zp) >= HAND_Z and abs(zp) >= GRAD_LINE_RATIO * abs(z))


def series_axis(ev: dict, dec: dict | None) -> tuple[float, str, str]:
    """The axis a series gets under a (possibly partial) set decision: (psi, how, own) - own = "" when it follows
    the set, else why it keeps its own (named in the job's warnings)."""
    if not dec or not dec.get("line_known"):
        psi, how = own_axis(ev)
        return psi, how, ""
    t = tuple(dec["turn"])
    p_set = psi_of(t, ev["nominal"])
    if extrapolated(ev, dec):
        # the set's turn was measured only on series of other mdoc axes (another session: EMPIAR-13735's sllt series,
        # mdoc -154.08, under a turn learned at -174.08 got -115.92 while their images show the line at -94 - as the
        # J- series' -96 - and their tomograms did not register onto the deposited ones, cc 0.02 against 0.39 from
        # their own line): a line its own images show clearly by the per-series rule goes first
        # - and only when it also leads the set's line clearly (EXTRAP_LEAD): a weak peak does not override the set
        # (the lead of the line it returns: a candidate line its vote snapped to has that candidate's score, not the
        # free search's peak; and "line its images ..." only - a nominal fallback's reason names its images too)
        psi_o, how_o = own_axis(ev, lean=p_set)
        s_set = _score_at(ev, p_set)
        s_own = _score_at(ev, psi_o)
        if s_own is None and ev.get("line") is not None and line_diff(psi_o, ev["line"]) < LINE_SEP_DEG:
            s_own = ev["peak"]
        lead = None if s_set is None or s_own is None else (s_own - s_set) / max(ev["peak"] - ev["median"], 1e-9)
        if how_o.startswith("line its images") and line_diff(psi_o, p_set) > LINE_TOL_DEG and lead is not None \
                and lead >= EXTRAP_LEAD and ev.get("z", 0) >= STRONG_LINE_Z:
            return psi_o, how_o, (f"the set's turn was measured on series with other mdoc axes "
                                  f"({', '.join(f'{x:g}' for x in dec.get('nominals_for') or [])}), not on its "
                                  f"{float(ev['nominal']):g}; its images show the line at {psi_o % 180:.1f} deg")
    own = ""
    line = p_set
    if ev.get("line") is not None and line_diff(ev["line"], p_set) > LINE_TOL_DEG:
        s_set = _score_at(ev, p_set)
        height = max(ev["peak"] - ev["median"], 1e-9)
        cand = ev["vote"] if ev.get("vote") is not None else ev["line"]
        turn_ok = line_diff(cand, ev["nominal"]) < TURN_DEG or (_turn_supported(ev, cand)      # (one series' turn:
                                                                 and not _gradient_says_turned(ev, cand))  # the rule
        if s_set is not None and (ev["peak"] - s_set) / height >= STRONG_LINE and ev.get("z", 0) >= STRONG_LINE_Z \
                and turn_ok:                                                                 # of own_axis)
            line = cand
            own = f"its images show the axis line at {line % 180:.1f} deg, not the set's {p_set % 180:.1f}"
    if not own and dec.get("line_set"):
        z = hand_z(ev, p_set)
        if z is not None and z <= -STRONG_Z and dec.get("hand_set"):
            return wrap(p_set + 180), f"own hand: defocus gradient z {-z:.1f} against the set", \
                f"its defocus gradient says the other hand (z {-z:.1f})"
        if dec.get("hand_set") or z is None or abs(z) < HAND_Z:
            return p_set, "the set's axis (" + describe_turn(t) + ")", ""
        return (p_set if z > 0 else wrap(p_set + 180)), f"the set's line, hand from its defocus gradient (z {abs(z):.1f})", ""
    if own:
        opts = [wrap(line), wrap(line + 180.0)]
        z = hand_z(ev, opts[0])
        if z is not None and abs(z) >= HAND_Z:
            return (opts[0] if z > 0 else opts[1]), "own line, hand from its defocus gradient", own
        return min(opts, key=lambda p: abs(wrap(p - p_set))), "own line, orientation of the set", own
    psi, how = own_axis(ev, lean=p_set)          # the set's line is only leaning: the series' own evidence first
    return psi, how, ""


def extrapolated(ev: dict, dec: dict) -> bool:
    """The set's turn reaches this series only through other nominal axes: it does not vote for the set's line
    itself and no series with its nominal (within 0.5 deg) does. Decisions made before `nominals_for` existed: no."""
    nf = dec.get("nominals_for")
    if nf is None or not dec.get("line_known"):
        return False
    p_set = psi_of(tuple(dec["turn"]), ev["nominal"])
    if ev.get("vote") is not None and line_diff(ev["vote"], p_set) < LINE_SEP_DEG:
        return False
    return not any(abs(wrap(float(x) - float(ev["nominal"]))) <= 0.5 for x in nf)


def note(dec: dict, n_series: int, nominals: list, refit: list, flipped: list, own: list, decided_after) -> str:
    """The decision in one line (the job page's, the log's)."""
    t = tuple(dec["turn"])
    nom = sorted({round(float(x), 2) for x in nominals})
    nom_s = ", ".join(f"{x:g}" for x in nom[:3]) + (" ..." if len(nom) > 3 else "")
    psi_s = ", ".join(f"{psi_of(t, x):g}" for x in nom[:3]) + (" ..." if len(nom) > 3 else "")
    if not dec.get("line_known"):
        head = f"tilt axis decided per series (mdoc {nom_s} deg; no turn or mirror of it explains the images)"
    else:
        head = (f"tilt axis {psi_s} deg for {n_series - len(own)} of {n_series} series (mdoc {nom_s}, {describe_turn(t)}; "
                f"line: {dec['lines_for']} series for, {dec['lines_against']} against; hand: {dec['hands_for']} for, "
                f"{dec['hands_against']} against" + (f"; adopted after {decided_after}" if decided_after else "") + ")")
    tail = []
    if refit:
        tail.append(f"CTF refitted along it: {len(refit)} series")
    if flipped:
        tail.append(f"turned 180 deg (hand only): {len(flipped)}")
    if own:
        tail.append("own axis: " + ", ".join(own[:6]) + (" ..." if len(own) > 6 else ""))
    return head + ("; " + "; ".join(tail) if tail else "")
