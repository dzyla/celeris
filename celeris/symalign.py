# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Put a map into the frame of a symmetry the user chose (Refine3D with sym != the start's symmetry).

A C1 map lies in an arbitrary orientation; the symmetry operators (symmetry_ops, RELION convention) have the n-fold
axis on z and, for Dn, a 2-fold on x. sym_frame finds where those axes are in the map: the axis about which a
rotation by 360/n reproduces the map best (all directions, then a local refinement), then for Dn the 2-fold
perpendicular to it. It does not choose the symmetry - that stays the user's - it reports how well the chosen
operators hold (correlation of the map with its rotated copy vs the same axis turned by CONTROL_FRAC of the angle,
a control that a cylindrical or blob-like map passes too), so a symmetry the map does not have shows as a low score.

    R, info = sym_frame(vol, apix, "D2")       # columns: the map's x (2-fold), y, z (n-fold) axes
    vol2, A2 = apply_frame(vol, A, R)          # the same images: vol2 sampled at R r, poses A @ R

A map already in a frame of the group (its operators hold about the box axes as well as about the axes found) keeps
it: R = I (info kept_frame), so a start from a refinement made with this group keeps its poses comparable. Otherwise,
of the frames that hold the group - the n-fold axis either way, a turn about it (Cn: any; Dn: k x 180 / n deg), for
D2 any of the three 2-folds as z - R is the one closest to the box's; info rotation / rotation_deg record it.
Choosing the best-scoring 2-fold as z instead turned a D2 map in its frame by 120 deg (the three 2-folds score alike,
the best by noise became z: a beta-gal Refine3D map, axes permuted x -> z).

sym_frame turns the map only: the symmetry axes must pass through the box centre. symmetry_centre finds where they
pass instead (the centroid of the low-passed positive density, then the shift that maximises the n-fold correlation),
for a start map that is not centred (a class map of a C1 classification: 3 - 4 px off on a T20S set, where the
rotation search found no 7-fold axis and the D7 refinement fell into a pseudo-symmetric minimum, 3.9 A against 2.7 A).
holds(info) says whether the n-fold found beats its control (the same axis turned by CONTROL_FRAC of the group's
angle) by GATE_MARGIN of the control's shortfall: a map without the n-fold (or not centred) does not.
"""
from __future__ import annotations

import math
import re

import numpy as np
import torch

from . import gpu


def _rotmat(axes: torch.Tensor, ang: float) -> torch.Tensor:
    """Rotations by ang about unit axes (n, 3) (x, y, z) -> (n, 3, 3)."""
    a = axes / axes.norm(dim=1, keepdim=True)
    K = torch.zeros(len(a), 3, 3, device=a.device)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -a[:, 2], a[:, 1], -a[:, 0]
    K = K - K.transpose(1, 2)
    eye = torch.eye(3, device=a.device).expand(len(a), 3, 3)
    return eye + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def _fib(n: int, dev) -> torch.Tensor:
    i = np.arange(n) + 0.5
    z = 1 - i / n                                   # upper hemisphere: an axis and its opposite are one axis
    r = np.sqrt(1 - z * z)
    ph = math.pi * (1 + 5 ** 0.5) * i
    return torch.tensor(np.stack([r * np.cos(ph), r * np.sin(ph), z], 1), dtype=torch.float32, device=dev)


def _prep(vol: torch.Tensor, apix: float, res_a: float, nb: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Fourier-binned to nb^3, Gaussian low-pass at res_a, and a soft sphere for the correlations."""
    b = vol.shape[0]
    Fv = torch.fft.fftshift(torch.fft.fftn(vol.float()))
    if nb < b:
        c, h = b // 2, nb // 2
        Fv = Fv[c - h:c + h, c - h:c + h, c - h:c + h]
    else:
        nb = b
    ap = apix * b / nb
    k = torch.fft.fftshift(torch.fft.fftfreq(nb, d=ap)).to(vol.device)
    kk = torch.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2)
    v = torch.fft.ifftn(torch.fft.ifftshift(Fv * torch.exp(-0.5 * (kk * res_a) ** 2))).real
    c = torch.arange(nb, device=vol.device, dtype=torch.float32) - nb // 2
    rr = torch.sqrt(c[:, None, None] ** 2 + c[None, :, None] ** 2 + c[None, None, :] ** 2)
    mask = (0.5 + 0.5 * torch.cos(math.pi * ((rr - 0.38 * nb) / (0.08 * nb)).clamp(0, 1)))
    return v, mask


def _scores(v: torch.Tensor, mask: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    from .abinitio import _rotate_volumes
    x = (v - (v * mask).sum() / mask.sum()) * mask
    xn = x.norm()
    out = []
    for i in range(0, len(R), 32):
        y = _rotate_volumes(v, R[i:i + 32])
        y = (y - (y * mask).sum((1, 2, 3), keepdim=True) / mask.sum()) * mask
        out.append((y * x).sum((1, 2, 3)) / (y.flatten(1).norm(dim=1) * xn).clamp_min(1e-12))
    return torch.cat(out)


def _best_axis(v, mask, ang, axes, seed=0) -> tuple[torch.Tensor, float]:
    s = _scores(v, mask, _rotmat(axes, ang))
    ax, best = axes[int(s.argmax())], float(s.max())
    g = torch.Generator(device="cpu").manual_seed(seed)
    for step in (0.04, 0.015, 0.005):                  # local refinement (radians, roughly)
        for _ in range(3):
            cand = ax + step * torch.randn(48, 3, generator=g).to(v.device)
            cand = torch.cat([ax[None], cand / cand.norm(dim=1, keepdim=True)])
            cs = _scores(v, mask, _rotmat(cand, ang))
            if float(cs.max()) > best:
                ax, best = cand[int(cs.argmax())], float(cs.max())
    return ax / ax.norm(), best


def applied_sym(project, job, default: str = "C1") -> str:
    """The point group of the maps and poses, including any requested relaxation, else the setting or default."""
    try:
        sm = project.summary_of(job) or {}
    except Exception:       # noqa: BLE001 - a job without a summary: its setting
        sm = {}
    v = sm.get("sym") or (getattr(job, "params", None) or {}).get("sym")
    return str(v).strip().upper() if isinstance(v, str) and v.strip() else default


def parse(sym: str) -> tuple[str, int]:
    m = re.fullmatch(r"([CD])(\d+)", sym.strip().upper())
    if not m:
        raise ValueError(f"symmetry frame: {sym!r} not found automatically (Cn, Dn only): start a {sym} refinement from a "
                         f"map made with {sym} (Ab initio 3D with {sym}), or turn off align_symmetry if the map is already "
                         f"in the {sym} frame")
    return m.group(1), int(m.group(2))


def sym_frame(vol, apix: float, sym: str, res_a: float = 12.0, nb: int = 72, n_axes: int = 2500,
              log=print, weak_d1_spin: bool = False) -> tuple[torch.Tensor, dict]:
    """R (3, 3), columns = the map's directions of the symmetry frame's x, y, z axes; info with the scores.
    weak_d1_spin: a D1 2-fold that fails its control is put on x by the shortest turn (only the Refine3D retry that
    imposes the group in a weak frame asks for it; every other caller turns as before)."""
    kind, n = parse(sym)
    dev = gpu.default()
    vt = torch.as_tensor(np.asarray(vol) if not torch.is_tensor(vol) else vol, dtype=torch.float32).to(dev)
    b = vt.shape[0]
    w = vt.clamp_min(0)
    c = torch.arange(b, device=dev, dtype=torch.float32) - b // 2
    com = [float((c.view(*s) * w).sum() / w.sum().clamp_min(1e-12)) for s in ((1, 1, -1), (1, -1, 1), (-1, 1, 1))]
    info = dict(sym=sym.upper(), centre_of_mass_px=[round(x, 2) for x in com], warnings=[])   # (x, y, z)
    if max(abs(x) for x in com) > 2:
        info["warnings"].append(f"map centre of mass {np.round(com, 1).tolist()} px from the box centre: symmetry "
                                f"axes through the centre may not pass through the particle")
    if n == 1 and kind == "C":
        return torch.eye(3), dict(info, scores={})
    v, mask = _prep(vt, apix, res_a, nb)
    axes = _fib(n_axes, dev)
    info["scores"] = {}
    raw = {}                                        # full precision for holds, rounded scores for display
    if n > 1:
        z, sc = _best_axis(v, mask, 2 * math.pi / n, axes)
        ca = CONTROL_FRAC * 2 * math.pi / n
        ctrl = float(_scores(v, mask, _rotmat(z[None], ca))[0])
        info["scores"] = {f"C{n} about its axis": round(sc, 3),
                          f"control: {math.degrees(ca):.0f} deg about it": round(ctrl, 3)}
        raw.update(n_fold=sc, control=ctrl)
    else:                                            # D1 has only the x twofold
        z = torch.tensor([0.0, 0.0, 1.0], device=dev)
    # x: a 2-fold perpendicular to z (Dn), else any perpendicular direction
    u = torch.linalg.svd(z[None].cpu())[2][1:].to(dev)
    th = torch.linspace(0, math.pi, 361, device=dev)[:-1]
    perp = torch.cos(th)[:, None] * u[0] + torch.sin(th)[:, None] * u[1]
    if kind == "D":
        if n == 1:
            x, s2 = _best_axis(v, mask, math.pi, axes)
            z = torch.linalg.svd(x[None].cpu())[2][1].to(dev)
        else:
            s = _scores(v, mask, _rotmat(perp, math.pi))
            x, s2 = perp[int(s.argmax())], float(s.max())
            # refine within the plane
            for step in (0.5, 0.1):
                t0 = th[int(s.argmax())] if step == 0.5 else t0
                tt = t0 + torch.deg2rad(torch.linspace(-3 * step, 3 * step, 13, device=dev))
                pp = torch.cos(tt)[:, None] * u[0] + torch.sin(tt)[:, None] * u[1]
                ss = _scores(v, mask, _rotmat(pp, math.pi))
                if float(ss.max()) >= s2:
                    x, s2, t0 = pp[int(ss.argmax())], float(ss.max()), tt[int(ss.argmax())]
        if n == 1:                                   # D1 uses the C2 control about x
            control = float(_scores(v, mask, _rotmat(x[None], CONTROL_FRAC * math.pi))[0])
            info["scores"].update({"2-fold": round(s2, 3), "control: 75 deg about it": round(control, 3)})
            raw.update(two_fold=s2, two_fold_control=control)
        else:
            med = float(_scores(v, mask, _rotmat(perp[::8], math.pi)).median())
            info["scores"]["2-fold perpendicular"] = round(s2, 3)
            info["scores"]["2-fold perpendicular, median over directions"] = round(med, 3)
            raw.update(two_fold=s2, two_fold_median=med)
    else:
        # Cn fixes only the axis: x = the box's x turned by the smallest rotation taking the box z onto the axis, so a
        # map whose axis is already on z keeps its frame (R = I). An arbitrary perpendicular (SVD) turned such maps by
        # 90 deg about z - not an operator of C2 / C3 / C5 ... - away from the input's frame (and a user's mask).
        x = _min_rotation_x(z)
    x = x - (x @ z) * z
    x = x / x.norm()
    y = torch.linalg.cross(z, x)
    R = torch.stack([x, y, z], 1).cpu()
    if weak_d1_spin and kind == "D" and n == 1 and not _beats(s2, control):
        # Only a weak D1 candidate gets the free spin of a cyclic axis (exchange x and z).
        R = _closest_frame(R.flip((0, 1)), "C", 2).flip((0, 1))
    else:
        R = _closest_frame(R, kind, n)
    ops = _ops(sym).to(dev)
    s_new = float(_scores(_rotated(v, R.to(dev)), mask, ops[1:]).mean()) if len(ops) > 1 else 1.0
    s_box = float(_scores(v, mask, ops[1:]).mean()) if len(ops) > 1 else 1.0
    info["scores"]["all operators, mean (in the new frame)"] = round(s_new, 4) if len(ops) > 1 else None
    info["scores"]["all operators, mean (in the box frame)"] = round(s_box, 4) if len(ops) > 1 else None
    info["kept_frame"] = s_box >= s_new - KEEP_TOL
    info["scores_raw"] = raw
    if info["kept_frame"]:
        R = torch.eye(3)
    z = R[:, 2].to(dev)
    info["rotation"] = [[round(float(a), 6) for a in row] for row in R.tolist()]
    info["rotation_deg"] = round(_angle(R), 2)
    if info["kept_frame"] and not holds(info):
        log(f"[sym] {sym.upper()} operator means in the box {s_box:.3f}, in the candidate {s_new:.3f}. "
            f"The improvement did not exceed {KEEP_TOL:g}. Kept the box frame.")
    elif info["kept_frame"]:
        log(f"[sym] the map is in a {sym.upper()} frame already (operators about the box axes {s_box:.3f}, about the "
            f"axes found {s_new:.3f}): kept, no rotation")
    tilt = math.degrees(math.acos(min(1.0, abs(float(z[2])))))
    info["axis_from_box_z_deg"] = round(tilt, 2)
    axis = "2-fold on x" if n == 1 else f"n-fold axis {tilt:.1f} deg from the box z axis"
    log(f"[sym] {sym.upper()} frame: {axis}; " +
        ", ".join(f"{k} {v_}" for k, v_ in info["scores"].items()))
    return R, info


# kept when the group's operators about the box axes score within this of those about the axes found (mean correlation
# at 12 A). Refined maps in their frame (INX-6 C8, HCN1 C4, beta-gal D2, T20S D7): 0.0000 below; tilted 0.5 deg:
# 0.0013-0.0032 below (kept; a refinement takes up such a tilt); 1 deg: 0.0053-0.0108 (re-framed by 0.8-1.0 deg), 2 / 5
# deg: re-framed by 1.8-2.0 / 4.9-5.0 deg.
KEEP_TOL = 0.005


# the n-fold about the axis found must recover this share of what the control (the same axis turned by CONTROL_FRAC
# of the angle) misses, (n-fold - control) >= GATE_MARGIN x (1 - control), for the frame to count as found (holds).
# Relative, because a map that is nearly cylindrical at the search's 12 A scores its control near 1 (a synthetic C7 ring of blobs: n-fold 1.000,
# control 0.976 - an absolute margin of 0.05 called it asymmetric). A T20S set's six C1 class maps: the frames that
# refined to 2.7 - 2.8 A recovered 0.59 - 0.77 of it (n-fold 0.86 - 0.93 against controls of 0.67 - 0.73); the three
# that fell into a pseudo-symmetric minimum (3.9 - 4.5 A) scored below their controls (0.58 - 0.62 against 0.64 - 0.69).
# 24 good maps (D2, D7, C4, C8, C3), each as is and turned / shifted 3 times (scripts/symframe_eval.py), with
# CONTROL_FRAC 5/12: after the centring no false alarm in 96 (smallest margins 0.64 n-fold, 0.38 2-fold), and none in
# 36 trials of subgroups of 9 of them (C2 of C4, C4 / C2 of C8, C7 of D7, C2 of D2; margins >= 0.83).
GATE_MARGIN = 0.25


# the control: the axis found turned by this fraction of the group's angle 2 pi / n. Not 1/2: a
# turn by pi / n is a symmetry of any map with a true or pseudo 2n-fold, so a correct subgroup failed the gate (C4 of
# a C8 map 0.979 against 0.980, C2 of C4, C3 of C6, D2 of D4). 5/12 is at least 1/12 from every k / m with m <= 4 and
# k / 6 (2n-, 3n-, 4n-, 6n-fold), 1/60 from 2/5 (a 5n-fold).
CONTROL_FRAC = 5 / 12


# a control within this of 1: the map is the same at the control angle (nearly cylindrical about the axis found, at the
# search's low-pass) - compatible with the group, nothing to tell apart (a centred Gaussian cylinder: C7 0.99998695,
# control 0.99998772)
CYLINDER_TOL = 1e-3


def _beats(a, c) -> bool:
    if a is None or c is None or a != a or c != c:
        return True
    if 1.0 - float(c) <= CYLINDER_TOL and float(a) >= 1.0 - CYLINDER_TOL:
        return True
    return float(a) - float(c) >= GATE_MARGIN * (1.0 - float(c))


def cylindrical(info: dict) -> bool:
    """Whether a sym_frame record's control is within CYLINDER_TOL of 1 (the n-fold then tells nothing)."""
    c = _raw(info).get("control")
    return c is not None and c == c and 1.0 - float(c) <= CYLINDER_TOL


def _raw(info: dict) -> dict:
    r = info.get("scores_raw")
    if r:
        return r
    sc = info.get("scores") or {}                    # (a record without the full-precision scores: the rounded ones)
    if "2-fold" in sc:
        return dict(two_fold=sc["2-fold"], two_fold_control=sc.get("control: 75 deg about it"))
    return dict(n_fold=next((v for k, v in sc.items() if k.endswith("about its axis")), None),
                control=next((v for k, v in sc.items() if k.startswith("control:")), None),
                two_fold=sc.get("2-fold perpendicular"),
                two_fold_median=sc.get("2-fold perpendicular, median over directions"))


def axis_scores(info: dict) -> str:
    """Report the same comparisons for the frame check and the job warning. D1 has only the 2-fold."""
    r = _raw(info)
    parts = []
    for label, key, control, desc in (("primary axis", "n_fold", "control", "control"),
                                      ("perpendicular 2-fold", "two_fold", "two_fold_median", "median"),
                                      ("2-fold", "two_fold", "two_fold_control", "75 deg control")):
        a, c = r.get(key), r.get(control)
        if a is None or c is None or not math.isfinite(a) or not math.isfinite(c):
            continue
        cutoff = c + GATE_MARGIN * (1 - c)
        failed = not _beats(a, c)
        close = failed and round(a, 3) == round(cutoff, 3)
        part = f"The {label} scored {a if close else round(a, 3)} against a {desc} of {round(c, 3)}"
        if failed:
            part += f", below the required {cutoff if close else round(cutoff, 3)}"
        parts.append(part)
    return ". ".join(parts)


def frame_warning(info: dict, sym: str, after_c1: bool = False) -> str:
    """A weak frame calls for checking the start, never for changing the group."""
    group = sym.upper()
    when = "after two C1 iterations" if after_c1 else "on the C1 intermediate"
    target = "" if after_c1 else " for this trial"
    return (f"{group} frame check {when}. {axis_scores(info)}. "
            f"{group} was imposed in the selected frame{target}. "
            "Compare with another ab initio start or refine in C1.")


def failed_axes(info: dict) -> list[str]:
    """The axes of a sym_frame record that do not hold: "n-fold" (against its control, the same axis at CONTROL_FRAC
    of the angle) and, for Dn, "2-fold" (against the median perpendicular direction)."""
    r = _raw(info)
    out = []
    if not _beats(r.get("n_fold"), r.get("control")):
        out.append("n-fold")
    if not _beats(r.get("two_fold"), r.get("two_fold_control", r.get("two_fold_median"))):
        out.append("2-fold")
    return out


def holds(info: dict) -> bool:
    """Whether a sym_frame record's axes hold, at full precision: the n-fold above its control by GATE_MARGIN of the
    control's shortfall from 1, and for Dn the 2-fold found above the median 2-fold of the perpendicular directions
    by the same rule (always for C1). A Dn map centred off its 2-folds' crossing (along the n-fold) keeps the n-fold
    and loses the 2-fold: T20S class maps 0.45 - 0.72 against medians 0.44 - 0.64, where good frames scored
    0.82 - 0.90 against 0.69 - 0.74."""
    return not failed_axes(info)


def weak_frame(summary):
    """The symmetry_frame record of a refinement whose retry after two C1 iterations still failed its check and that
    imposed the requested group in that frame anyway (or such a record it inherited: inherited_symmetry_frame), else
    None. Jobs before this imposed C1 there (applied "C1"): None. A fresh search of its own supersedes an inherited
    one. Every start whose check passed (first pass or retry) gives None, so callers keep the code path they had."""
    f = (summary or {}).get("symmetry_frame") or (summary or {}).get("inherited_symmetry_frame") or {}
    if f.get("applied") != "C1" and ((f.get("after_c1") or {}).get("holds") is False or f.get("warning")):
        return f
    return None


def initial_frame_warning(summary) -> str | None:
    """An InitialModel's weak-frame warning (sgd3d._symmetric_start: starts.frame_warning, or that of the particle
    start its start_check chose), else None."""
    sm = summary or {}
    check = sm.get("start_check") or {}
    starts = sm.get("starts") or (check.get("starts") if check.get("chosen") == "particles" else None) or {}
    return starts.get("frame_warning") or None


def frame_warning_of(summary) -> str | None:
    """The weak-frame warning a job's summary carries, for display (the Live session's card): its own or inherited
    weak record's (weak_frame), an InitialModel start's carried into a refinement (initial_model_frame), or an
    InitialModel's own (initial_frame_warning); None for every other job."""
    sm = summary or {}
    if f := weak_frame(sm):
        w = f.get("warning")
        if w and not sm.get("symmetry_frame") and f.get("source_job"):
            w = f"From {f['source_job']}. {w}"
        return w or None
    if (im := sm.get("initial_model_frame")) and im.get("warning"):
        return f"From {im['source_job']}. {im['warning']}" if im.get("source_job") else im["warning"]
    return initial_frame_warning(sm)


def weak_moves(summary) -> list:
    """[(centre shift (x, y, z) A, rotation or None), ...]: what a refinement with a weak frame (weak_frame, its own
    symmetry_frame only - never an inherited one) did to its start map, mask and poses: both centre shifts (first pass
    and retry: both precede the turn), the retry's turn, then a requested relaxation's turn. [] for any other job."""
    return frame_moves(summary) if (summary or {}).get("symmetry_frame") and weak_frame(summary) else []


def frame_moves(summary) -> list:
    """weak_moves' list for any refinement that searched its own symmetry frame, weak or not: the centre shifts and
    the turn its start map and a given mask took into the frame (its own symmetry_frame record; first pass, or retry
    after the C1 iterations), then a requested relaxation's turn (sym_relax turns the map and mask with or without a
    frame search of its own). [] when nothing moved them. A continuation with the same given mask replays them
    (jobs_refine3d._fixed_mask: summary mask_transforms)."""
    f = (summary or {}).get("symmetry_frame")
    moves = []
    if f:
        shift = sum((np.asarray((p.get("centre") or {}).get("applied_a", [0, 0, 0]), np.float64)
                     for p in (f, f.get("after_c1") or {})))
        turn = None if f.get("kept_frame") else f.get("rotation")
        moves = [(shift.tolist(), turn)] if np.any(shift) or turn is not None else []
    if relaxed := ((summary or {}).get("sym_relax") or {}).get("frame"):
        moves.append(([0.0, 0.0, 0.0], np.asarray(relaxed["rotation"]).T.tolist()))
    return moves


def move_volume(v, apix: float, moves) -> torch.Tensor:
    """v (z, y, x) moved as weak_moves describes, on its own grid at apix: each centre shift (A; a whole number of
    voxels by a roll as move_to_centre did, a fraction - another grid - by the Fourier shift), then the turn as
    apply_frame turned the map."""
    v = torch.as_tensor(v)
    for centre, turn in moves:
        c = np.asarray(centre, np.float64) / apix
        if np.any(np.abs(c) > 1e-6):
            v = move_to_centre(v, centre, apix)[0] if np.allclose(c, np.round(c), atol=1e-2) else _fshift(v, -c)
        if turn is not None:
            v = apply_frame(v, torch.eye(3)[None], torch.as_tensor(turn, dtype=torch.float32))[0]
    return v


def _fshift(v: torch.Tensor, d_xyz) -> torch.Tensor:
    """v (z, y, x) moved by d (x, y, z voxels; fractions by the Fourier shift theorem)."""
    n = v.shape[0]
    k = torch.fft.fftfreq(n, device=v.device)
    ph = (k[None, None, :] * float(d_xyz[0]) + k[None, :, None] * float(d_xyz[1]) + k[:, None, None] * float(d_xyz[2]))
    return torch.fft.ifftn(torch.fft.fftn(v) * torch.exp(-2j * math.pi * ph)).real


def symmetry_centre(vol, apix: float, sym: str, res_a: float = 12.0, nb: int = 72, max_frac: float = 0.15,
                    n_axes: int = 1500, log=print) -> tuple[torch.Tensor, dict]:
    """Where the group's axes pass: c (x, y, z, A from the box centre), the point that moved to the box centre makes
    the n-fold hold best. The centroid of the low-passed positive density (three passes), then a pattern search of the
    shift (1, 0.5, 0.25 binned voxels) on the n-fold correlation about the axis found there. At most max_frac of the
    box away (a farther centroid is the box's edge density, not the particle). Cn: the point of the axis nearest the
    box centre (a shift along the axis changes nothing). Dn: then the point along the axis where a perpendicular
    2-fold correlates best (the 2-folds' crossing; the centroid along the axis is off it when one end of the particle
    is stronger in the map). C1: c = 0."""
    kind, n = parse(sym)
    if kind == "D" and n == 1:                       # D1: one 2-fold - centred as C2 (its axis through the centre)
        kind, n = "C", 2
    dev = gpu.default()
    vt = torch.as_tensor(np.asarray(vol) if not torch.is_tensor(vol) else vol, dtype=torch.float32).to(dev)
    b = vt.shape[0]
    info = dict(centre_a=[0.0, 0.0, 0.0], moved=False)
    if n == 1:
        return torch.zeros(3), info
    v, mask = _prep(vt, apix, res_a, nb)
    nb = v.shape[0]
    ap = apix * b / nb
    c = torch.arange(nb, device=dev, dtype=torch.float32) - nb // 2
    rr = torch.sqrt(c[:, None, None] ** 2 + c[None, :, None] ** 2 + c[None, None, :] ** 2)
    big = (rr <= 0.45 * nb).float()
    d = torch.zeros(3)
    lim = max_frac * nb
    for _ in range(3):
        w = _fshift(v, -d).clamp_min(0) * big
        m = float(w.sum())
        if m <= 0:
            break
        step = torch.tensor([float((c.view(1, 1, -1) * w).sum()) / m, float((c.view(1, -1, 1) * w).sum()) / m,
                             float((c.view(-1, 1, 1) * w).sum()) / m])
        d = (d + step).clamp(-lim, lim)
        if float(step.norm()) < 0.1:
            break
    ang = 2 * math.pi / n
    axes = _fib(n_axes, dev)
    z, _ = _best_axis(_fshift(v, -d), mask, ang, axes)
    zc = z.float().cpu()
    if kind == "C":                                  # (only the axis is fixed: its point nearest the box centre)
        d = d - (d @ zc) * zc

    def score(dd):
        return float(_scores(_fshift(v, -dd), mask, _rotmat(z[None], ang))[0])
    best = score(d)
    s_centroid = best
    for st in (1.0, 0.5, 0.25):
        for _ in range(4):
            moved = False
            for ax in range(3):
                for sg in (1.0, -1.0):
                    dd = d.clone()
                    dd[ax] += sg * st
                    if kind == "C":
                        dd = dd - (dd @ zc) * zc
                    if float(dd.abs().max()) > lim:
                        continue
                    sc = score(dd)
                    if sc > best + 1e-4:
                        best, d, moved = sc, dd, True
            if not moved:
                break
    s_two = None
    if kind == "D" and n > 1:                        # the crossing of the 2-folds along the axis
        u = torch.linalg.svd(zc[None])[2][1:].to(dev)
        th = torch.linspace(0, math.pi, 37, device=dev)[:-1]
        perp = torch.cos(th)[:, None] * u[0] + torch.sin(th)[:, None] * u[1]
        R2 = _rotmat(perp, math.pi)

        def two(dd):
            return float(_scores(_fshift(v, -dd), mask, R2).max())
        d_perp = d - (d @ zc) * zc                 # a scan along the axis over the whole range (whole binned
        best2 = two(d)                             # voxels from the point nearest the box centre), then refined
        L = int(math.ceil(lim * math.sqrt(3)))       # (in axis units: a diagonal axis reaches the corner bound)
        for k in range(-L, L + 1):
            dd = d_perp + float(k) * zc
            if float(dd.abs().max()) > lim:
                continue
            sc2 = two(dd)
            if sc2 > best2 + 1e-4:
                best2, d = sc2, dd
        for st in (0.5, 0.25):
            for sg in (1.0, -1.0):
                dd = d + sg * st * zc
                if float(dd.abs().max()) > lim:
                    continue
                sc2 = two(dd)
                if sc2 > best2 + 1e-4:
                    best2, d = sc2, dd
        s_two = round(best2, 3)
    ca = (d * ap).tolist()
    info.update(centre_a=[round(x, 2) for x in ca], moved=any(int(round(x / apix)) != 0 for x in ca),
                scores={"n-fold at the centroid": round(s_centroid, 3), "n-fold at the centre found": round(best, 3),
                        **({"2-fold at the centre found": s_two} if s_two is not None else {})})
    return torch.tensor(ca, dtype=torch.float32), info


def move_to_centre(vol: torch.Tensor, c_a, apix: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The map moved by -c (whole voxels of apix, so the map is not resampled), and that shift (x, y, z, A): the poses
    giving the same images get t + (A c)_xy (subtract.RecentredFrame's rule)."""
    c_vox = [int(round(float(x) / apix)) for x in c_a]
    out = torch.roll(torch.as_tensor(vol), shifts=(-c_vox[2], -c_vox[1], -c_vox[0]), dims=(0, 1, 2))
    return out, torch.tensor(c_vox, dtype=torch.float32) * apix


def _angle(R: torch.Tensor) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, (float(torch.trace(R.double())) - 1) / 2))))


def _closest_frame(R: torch.Tensor, kind: str, n: int) -> torch.Tensor:
    """Of the frames equivalent to R for the group (Cn: the axis either way, any turn about it - the smallest rotation
    from the box; Dn: turns by k x 180 / n deg about z, the axis either way; D2: any 2-fold as z), the one closest to
    the identity."""
    R = R.double()
    def rz(a):
        c, s_ = math.cos(a), math.sin(a)
        return torch.tensor([[c, -s_, 0], [s_, c, 0], [0, 0, 1]], dtype=torch.float64)
    flip = torch.diag(torch.tensor([1.0, -1.0, -1.0], dtype=torch.float64))
    if kind == "C":
        best = None
        for F in (torch.eye(3, dtype=torch.float64), flip):
            z = (R @ F)[:, 2].float()
            x = _min_rotation_x(z).double()
            Rc = torch.stack([x, torch.linalg.cross(z.double(), x), z.double()], 1)
            if best is None or torch.trace(Rc) > torch.trace(best):
                best = Rc
        return best.float()
    cands = [rz(k * math.pi / n) @ F for k in range(2 * n) for F in (torch.eye(3, dtype=torch.float64), flip)]
    if n == 2:                                       # any 2-fold as z: the cyclic permutations of the axes
        P = torch.tensor([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=torch.float64)
        cands = [Pk @ c for Pk in (torch.eye(3, dtype=torch.float64), P, P @ P) for c in cands]
    best = max((R @ c for c in cands), key=lambda M: float(torch.trace(M)))
    return best.float()


def _min_rotation_x(z: torch.Tensor) -> torch.Tensor:
    """The box x axis turned by the smallest rotation that takes the box z axis onto the unit vector z."""
    ez = torch.tensor([0.0, 0.0, 1.0], device=z.device)
    ex = torch.tensor([1.0, 0.0, 0.0], device=z.device)
    v = torch.linalg.cross(ez, z)
    s, c = float(v.norm()), float(ez @ z)
    if s < 1e-8:
        return ex if c > 0 else -ex
    return _rotmat((v / s)[None], math.atan2(s, c))[0] @ ex


def _ops(sym):
    from .abinitio import symmetry_ops
    return symmetry_ops(sym).float()


def _rotated(v: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    from .abinitio import _rotate_volumes
    return _rotate_volumes(v, R[None])[0]


def apply_frame(vol, A: torch.Tensor, R: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The map in the symmetry frame (sampled at R r) and the poses that give the same images (A @ R)."""
    vt = torch.as_tensor(vol, dtype=torch.float32)
    dev = vt.device
    out = _rotated(vt.to(gpu.default() if gpu.available() else dev), R.float().to(
        gpu.default() if gpu.available() else dev)).to(dev)
    return out, A.float() @ R.float().to(A.device)
