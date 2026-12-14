# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Class separation research driver: runs the heterogeneity
benchmark's harnesses (scripts/hetero_bench.py, scripts/hetero_testbed.py) with research switches the jobs do not
expose yet, injected into the engine calls, and with diagnostics.

    hetero_sep.py [--c3kw JSON] [--rpkw JSON] [--truth-start c3|hr] [--trace FILE] -- hetero_bench.py|hetero_testbed.py ARGS

--c3kw: keyword arguments added to every class3d.classify call (the job's own and its half-set runs').
--rpkw: keyword arguments added to every several-model abinitio.refine_particles call (HeteroRefine's classification).
--truth-start maps: the true state maps (CASE/<state>.mrc) as Class3D's references, one E-step.
--truth-start c3: Class3D starts from the true states (z0; on EMPIAR-10076 the published classes) - the EM's fixed
    point near the truth; with the harness's n_iter 1 (--c3kw '{"n_iter": 1}') the E-step against the true partition's
    reconstructions (the classifier's ceiling at these poses). hr: HeteroRefine's classification starts with the true
    labels (z) instead of its global search / reference start (give global_search false).
--trace FILE: per classify call (rows, K) and per iteration: ARI of the labels against the truth, class sizes (JSON).
The case directory is the harness's first argument after its command (CASE).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)


def main():
    argv = sys.argv[1:]
    if "--" not in argv:
        raise SystemExit(__doc__)
    i = argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--c3kw", default="{}"); ap.add_argument("--rpkw", default="{}")
    ap.add_argument("--final-choice", default=None, help="HeteroRefine final_classes: input | refined (research)")
    ap.add_argument("--truth-start", default=""); ap.add_argument("--trace", default="")
    ap.add_argument("--maps-b", type=float, default=0.0, help="truth-start maps: B factor (A^2) put on the maps")
    a = ap.parse_args(argv[:i])
    target, rest = argv[i + 1], argv[i + 2:]
    case = rest[1]
    sp_ = os.path.join(case, "state.npy")           # (a real case without labels: no truth, no traces)
    truth = np.load(sp_).astype(np.int64) if os.path.exists(sp_) else None
    import torch
    from celeris import abinitio, class3d, jobs
    from hetero_bench import ari
    seen = {}
    orig_session = jobs.session_3d

    def session_wrap(project, job, src, *x, **k):
        if truth is None:
            seen["truth"] = np.zeros(src.N, np.int64)
            return orig_session(project, job, src, *x, **k)
        p = src.parts
        col = next(c for c in ("rlnImageName", "image") if c in p)
        seen["truth"] = truth[np.array([int(str(s).split("@")[0]) - 1 for s in p[col]])]   # truth per host index
        return orig_session(project, job, src, *x, **k)
    from celeris import jobs_initial, jobs_hetero  # (split: patched where used)
    jobs.session_3d = jobs_initial.session_3d = jobs_hetero.session_3d = session_wrap
    if os.environ.get("HSEP_SCALE_FIT"):          # (research) class3d.SCALE_FIT: each particle's scale per class
        class3d.SCALE_FIT = "shared" if os.environ.get("HSEP_SCALE_FIT") == "shared" else True
    if os.environ.get("HSEP_ALIGN_RES_RULE"):     # (research) abinitio.ALIGN_RES_RULE in several-model refinements
        from celeris import abinitio
        abinitio.ALIGN_RES_RULE = os.environ["HSEP_ALIGN_RES_RULE"]
    if a.final_choice:
        from celeris import jobs_hetero  # (split: patched where used)
        jobs.HETERO_FINAL_CHOICE = jobs_hetero.HETERO_FINAL_CHOICE = a.final_choice
    c3kw, rpkw = json.loads(a.c3kw), json.loads(a.rpkw)
    traces = []
    orig_classify = class3d.classify

    def classify_wrap(clf, idx, A, t, n_classes, res_a, **kw):
        for k_, v_ in c3kw.items():         # (split_merge's own inner runs pass split_merge=0: kept)
            if not (k_ == "split_merge" and getattr(class3d.classify, "in_split_merge", False)):
                kw[k_] = v_
        rows = kw.get("rows")
        tr_ = seen["truth"][np.asarray(idx)]
        if rows is not None:
            tr_ = tr_[np.asarray(rows)]
        if a.truth_start == "c3":
            kw["z0"] = torch.as_tensor(tr_).long()
        if a.truth_start == "maps":        # the true state maps as the references, one E-step (scaled to the data on
            from celeris.jobs import _scale_to_data, map_to_box      # each state's own particles)
            from hetero_bench import read_mrc
            tj = json.load(open(os.path.join(case, "truth.json")))
            b = kw.get("final_box") or clf.bmax
            maps = []
            for k, st in enumerate(tj["states"]):
                v, ap = read_mrc(os.path.join(case, f"{st}.mrc"))
                m = map_to_box(torch.as_tensor(v), ap, b, clf.box_a / b)
                if a.maps_b:                  # the simulation's envelope (B on the signal; the stars carry no B)
                    kk = torch.fft.fftfreq(b) * b / clf.box_a
                    k2 = kk[:, None, None] ** 2 + kk[None, :, None] ** 2 + kk[None, None, :] ** 2
                    m = torch.fft.ifftn(torch.fft.fftn(m) * torch.exp(-a.maps_b * k2 / 4)).real.float()
                sel = torch.as_tensor(np.nonzero(tr_ == k)[0])
                ii = torch.as_tensor(idx)[torch.as_tensor(rows)[sel] if rows is not None else sel]
                m = m * _scale_to_data(clf, ii, A[sel], t[sel], m, b, 10.0)
                maps.append(m)
            kw.update(init_maps=maps, init_noise=0.0, n_iter=1, z0=None)
        rec = dict(rows=int(len(tr_)), K=int(n_classes), iters=[])
        traces.append(rec)

        def hook(it, z, ll):
            if truth is None:
                return
            zc = z.cpu().numpy()
            rec["iters"].append(dict(it=int(it), ari=round(ari(tr_, zc), 4), sizes=np.bincount(zc, minlength=n_classes).tolist()))
        class3d.classify.on_iteration = hook
        try:
            r_ = orig_classify(clf, idx, A, t, n_classes, res_a, **kw)
            rec["cv_loglik"] = [h.get("cv_loglik") for h in r_.history]
            return r_
        finally:
            class3d.classify.on_iteration = None
            if a.trace:
                json.dump(traces, open(a.trace, "w"), indent=1)
    for k_, v_ in orig_classify.__dict__.items():
        setattr(classify_wrap, k_, v_)
    class3d.classify = classify_wrap
    orig_rp = abinitio.refine_particles

    def rp_wrap(clf, idx, A, t, inits, *x, **kw):
        several = isinstance(inits, (list, tuple)) and len(inits) > 1
        if several:
            kw.update(rpkw)
            if a.truth_start == "hr":
                kw["z"] = torch.as_tensor(seen["truth"][np.asarray(idx)]).long()
        return orig_rp(clf, idx, A, t, inits, *x, **kw)     # (its body sets refine_particles.last_* on the wrapper)
    for k_, v_ in orig_rp.__dict__.items():
        setattr(rp_wrap, k_, v_)
    abinitio.refine_particles = rp_wrap
    sys.argv = [target] + rest
    mod = __import__(os.path.splitext(os.path.basename(target))[0])
    mod.main()


if __name__ == "__main__":
    main()
