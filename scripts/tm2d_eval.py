# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Score a picks job (TemplateMatch, Pick, DeepPick, ...) against a refined particle set of the same project.

    python scripts/tm2d_eval.py <project> <picks job> <refinement job> [--defocus-job J] [--radius 20] [--sym D2]

Truth: the refinement's particles (aligned centre = centre in its extraction + its shift). Reported:
    recall / precision of the kept picks (a pick within --radius A of a refined particle, one-to-one per micrograph);
    ranked: all candidates by score across the micrographs - recall at 1.0x / 1.5x the refined count, average
    precision; position error of the matched picks;
    poses (picks with rot / tilt / psi, e.g. TemplateMatch): angle to the refined pose, the closest symmetry copy
    (A ~ A S for S in --sym), median and share < 3 / 5 / 10 deg - meaningful only when the template is in the
    refinement's frame (e.g. its own map, or a map aligned onto it); and again after the one rotation that best maps
    the template's frame on the refinement's (frame_rotation_deg: what an imperfect alignment of the template left);
    defocus (picks with defocus_u): the pick's defocus minus the per-particle defocus of --defocus-job (e.g. a
    CtfRefine job; default: the refinement's particle job), and the correlation of the per-particle offsets from
    each micrograph's median;
    the score of matched vs unmatched kept picks.
The refined set is usually a cleaned subset of the particles on the micrographs, so precision is a lower bound.
Prints one JSON line (and writes it to --out if given).
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import torch


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("picks")
    ap.add_argument("reference")
    ap.add_argument("--defocus-job", default=None)
    ap.add_argument("--radius", type=float, default=20.0)
    ap.add_argument("--sym", default="C1")
    ap.add_argument("--out", default="")
    ap.add_argument("--movies", default="", help="only these movie ids (comma-separated)")
    a = ap.parse_args(argv)
    from celeris.abinitio import euler_to_matrix, symmetry_ops
    from celeris.jobs import _centres, pose_particles
    from celeris.picking import match
    from celeris.project import Project
    pr = Project(a.project)
    pj, rj = pr.job(int(a.picks) if a.picks.isdigit() else a.picks), pr.job(int(a.reference) if a.reference.isdigit()
                                                                              else a.reference)
    poses = pr.table(rj, "particles").read()
    part_job = pose_particles(pr, rj)
    cen = _centres(pr, part_job, poses["uid"]) + np.stack([poses["shift_x_a"], poses["shift_y_a"]], 1)
    t = pr.table(part_job, "particles").read(["uid"])
    mov_of = dict(zip(t["uid"].tolist(), t["movie"].tolist()))
    mov = np.array([mov_of[u] for u in poses["uid"].tolist()])
    dj = pr.job(int(a.defocus_job)) if a.defocus_job else part_job
    dtab = pr.table(dj, "particles").read()
    ref_df = dict(zip(dtab["uid"].tolist(), dtab["defocus_u"].tolist())) if "defocus_u" in dtab else {}
    Aref = euler_to_matrix(torch.as_tensor(poses["rot"]), torch.as_tensor(poses["tilt"]),
                           torch.as_tensor(poses["psi"])).double()
    ops = symmetry_ops(a.sym).double()
    movies = pr.pick_table(pj)["movie_id"].astype(int).tolist()
    if a.movies:
        movies = [m for m in movies if m in {int(x) for x in a.movies.split(",")}]
    n_ref = int(np.isin(mov, movies).sum())
    tp = fp = 0
    allscore, alltrue = [], []
    pos_err, ang, ddf, dz_tm, dz_ref, z_tp, z_fp = [], [], [], [], [], [], []
    pairs = []                                    # (picks' poses, refined poses) of the matched picks
    for m in movies:
        z = pr.picks(pj, m)
        k = np.asarray(z["keep"], bool)
        r = np.flatnonzero(mov == m)
        ref = cen[r]
        mp, mr = match(z["xy_a"][k], ref, a.radius)
        tp += int(mp.sum())
        fp += int((~mp).sum())
        sc = z["score"]
        z_tp += sc[k][mp].tolist()
        z_fp += sc[k][~mp].tolist()
        mpa, _ = match(z["xy_a"][np.argsort(-sc)], ref, a.radius)        # every candidate, best first
        allscore.append(np.sort(sc)[::-1])
        alltrue.append(mpa)
        if not mp.any():
            continue
        from scipy.spatial import cKDTree
        xy = z["xy_a"][k][mp]
        d, j = cKDTree(ref).query(xy)
        pos_err += d.tolist()
        ri = r[j]
        if "rot" in z:
            A = euler_to_matrix(torch.as_tensor(z["rot"][k][mp]), torch.as_tensor(z["tilt"][k][mp]),
                                torch.as_tensor(z["psi"][k][mp])).double()
            B = Aref[ri][:, None] @ ops[None]                               # (n, S, 3, 3)
            tr = torch.einsum("nij,nsij->ns", A, B)
            ang += torch.rad2deg(torch.arccos(((tr - 1) / 2).clamp(-1, 1))).min(1).values.tolist()
            pairs.append((A, Aref[ri]))
        if "defocus_u" in z and ref_df:
            dfp = np.asarray(z["defocus_u"][k][mp], float)
            dfr = np.array([ref_df.get(int(u), np.nan) for u in poses["uid"][ri]])
            ddf += (dfp - dfr).tolist()
            dz_tm += (dfp - np.nanmedian(dfp)).tolist()
            dz_ref += (dfr - np.nanmedian(dfr)).tolist()
    s = np.concatenate(allscore)
    tr_ = np.concatenate(alltrue)
    o = np.argsort(-s, kind="stable")
    hit = tr_[o].astype(float)
    cum = np.cumsum(hit)
    prec = cum / np.arange(1, len(hit) + 1)
    ap_ = float((prec * hit).sum() / max(n_ref, 1))

    def rec_at(f):
        n = int(round(f * n_ref))
        return round(float(cum[min(n, len(cum)) - 1]) / max(n_ref, 1), 4) if len(cum) else 0.0
    out = dict(picks_job=pj.name, reference=rj.name, micrographs=len(movies), refined=n_ref, kept=tp + fp,
               recall=round(tp / max(n_ref, 1), 4), precision=round(tp / max(tp + fp, 1), 4),
               candidates=int(len(s)), recall_at_1x=rec_at(1.0), recall_at_1p5x=rec_at(1.5), ap=round(ap_, 4),
               recall_all=round(float(cum[-1]) / max(n_ref, 1), 4) if len(cum) else 0.0,
               pos_err_median_a=round(float(np.median(pos_err)), 2) if pos_err else None,
               score_matched_median=round(float(np.median(z_tp)), 2) if z_tp else None,
               score_unmatched_median=round(float(np.median(z_fp)), 2) if z_fp else None)
    if ang:
        g = np.asarray(ang)
        out.update(angle_err_median_deg=round(float(np.median(g)), 2), angle_lt3=round(float((g < 3).mean()), 3),
                   angle_lt5=round(float((g < 5).mean()), 3), angle_lt10=round(float((g < 10).mean()), 3))
    if pairs:                                     # after the one rotation that best maps one frame on the other
        A = torch.cat([p_[0] for p_ in pairs])
        Bref = torch.cat([p_[1] for p_ in pairs])
        out.update(global_frame(A, Bref, ops))
    if ddf:
        d = np.asarray(ddf)
        d = d[np.isfinite(d)]
        x, y = np.asarray(dz_tm), np.asarray(dz_ref)
        f = np.isfinite(x) & np.isfinite(y)
        out.update(defocus_diff_median_a=round(float(np.median(d)), 1),
                   defocus_diff_mad_a=round(float(np.median(np.abs(d - np.median(d)))), 1),
                   defocus_offset_corr=round(float(np.corrcoef(x[f], y[f])[0, 1]), 3) if f.sum() > 2 else None)
    line = json.dumps(out)
    print(line)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(line + "\n")
    return out


def global_frame(A: torch.Tensor, B: torch.Tensor, ops: torch.Tensor, n_iter: int = 3) -> dict:
    """Poses A (n, 3, 3) of picks against refined poses B of the same particles, when the template's frame may differ
    from the refinement's by one rotation R (A ~ B S_k R): R from the mean of B S_k^T... A over the pairs (each its
    closest symmetry copy), orthogonalised (polar decomposition), iterated; the angle errors after it. Large errors
    that this leaves are pose errors, not a frame difference."""
    R = torch.eye(3, dtype=A.dtype)
    for _ in range(n_iter):
        Bs = B[:, None] @ ops[None] @ R                                     # (n, S, 3, 3)
        k = torch.einsum("nij,nsij->ns", A, Bs).argmax(1)
        Bk = (B[:, None] @ ops[None])[torch.arange(len(B)), k]              # the copy closest to A R^T
        M = (Bk.transpose(1, 2) @ A).mean(0)
        U, _, Vt = torch.linalg.svd(M)
        R = U @ torch.diag(torch.tensor([1.0, 1.0, float(torch.det(U @ Vt))], dtype=A.dtype)) @ Vt
    tr = torch.einsum("nij,nsij->ns", A, B[:, None] @ ops[None] @ R)
    g = torch.rad2deg(torch.arccos(((tr - 1) / 2).clamp(-1, 1))).min(1).values.numpy()
    rot = float(np.degrees(np.arccos(np.clip((float(torch.trace(R)) - 1) / 2, -1, 1))))
    return dict(frame_rotation_deg=round(rot, 3), angle_err_median_deg_frame=round(float(np.median(g)), 2),
                angle_lt3_frame=round(float((g < 3).mean()), 3), angle_lt10_frame=round(float((g < 10).mean()), 3))


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
