# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""FilamentNet's training: the arithmetic it runs in, the check of a trained network on its own training micrographs,
and hand-marked filaments only (trace_positives off).

CPU-capable (CELERIS_DEVICE=cpu: ~1 min).
"""
import numpy as np
import pytest
import torch

from celeris import filament as fl
from celeris import gpu
from celeris import pipeline as pl
from celeris import preprocess as pp
from celeris.project import Project
from test_filament_pick import APIX, DF, STEP, WIDTH, _draw, _unit


def _line_mic(dev="cpu", n=96):
    """A micrograph of noise with one bright line, as a training micrograph (filamentnet._Mic)."""
    from celeris import filamentnet as fn
    g = torch.Generator().manual_seed(3)
    img = torch.randn(n, n, generator=g)
    yy, xx = torch.meshgrid(torch.arange(n).float(), torch.arange(n).float(), indexing="ij")
    img = img + 2.0 * torch.exp(-0.5 * ((yy - 0.75 * xx - 5.0) / 1.25 / 2.0) ** 2)
    return fn._Mic(img.to(dev), [[(8.0, 11.0), (88.0, 71.0)]], [], 8.0)


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_training_is_float32_on_every_device(monkeypatch):
    """train() runs no autocast: under float16 autocast without loss scaling (the earlier code on a GPU) the gradients
    of the positive-unlabelled loss lost up to 12 % of their norm, and a CPU run did other arithmetic than a GPU run."""
    from celeris import filamentnet as fn

    def no_autocast(*a, **k):
        raise AssertionError("FilamentNet's training entered torch.autocast")
    monkeypatch.setattr(torch, "autocast", no_autocast)
    m = _line_mic(gpu.default())
    net = fn.train([m], 8.0, 0.02, steps=3, batch=2, crop=64, log=lambda *a: None)
    assert all(q.dtype == torch.float32 and bool(torch.isfinite(q).all()) for q in net.parameters())


class _Flat(torch.nn.Module):
    """A 'network' giving every pixel the same logit."""
    n_out = 1

    def __init__(self, logit):
        super().__init__()
        self.logit = logit

    def forward(self, x):
        return torch.full_like(x, self.logit)


def test_training_check_says_when_the_network_misses_its_filaments_or_marks_background():
    """The loss fixes neither the probability on the trusted axes nor the background's (TMV: 0.02 - 0.18 on the axes
    of one hand set, 20 - 60 % of the background above the threshold with another loss weighting): the job measures
    both on its training micrographs and warns."""
    from celeris import filamentnet as fn
    m = _line_mic()
    low = fn.training_check(_Flat(-2.0), [m], 8.0, 0.3)             # P = 0.12 everywhere
    assert abs(low["train_axis_p"] - 0.119) < 0.002 and low["train_background"] == 0.0
    w = fn.training_warnings(low, 0.3)
    assert len(w) == 1 and "below the threshold 0.3" in w[0] and "0.12" in w[0]
    high = fn.training_check(_Flat(2.0), [m], 8.0, 0.3)             # P = 0.88 everywhere
    assert high["train_background"] == 1.0
    w = fn.training_warnings(high, 0.3)
    assert len(w) == 1 and "marks background" in w[0]
    assert fn.training_warnings(dict(train_axis_p=0.8, train_background=0.01), 0.3) == []
    assert fn.training_warnings({}, 0.3) == []                       # a job from before the check: no word


def test_marginal_networks_are_low_and_warned():
    """A network that gives its trusted axes a median probability little above the threshold loses filaments (TMV, 23
    filaments on 6 micrographs: 0.3 - 0.45 on the axes went with 0.32 - 0.69 of the checked filaments found, 0.5 and
    more with 0.87 - 0.96): the prior ladder goes on from such a network (verdict low) and a job that keeps one says
    so."""
    from celeris import filamentnet as fn
    assert fn.axis_level(0.3) == pytest.approx(0.5)
    assert fn.check_verdict(dict(train_axis_p=0.4, train_background=0.01), 0.3) == "low"       # (was ok)
    assert fn.check_verdict(dict(train_axis_p=0.55, train_background=0.01), 0.3) == "ok"
    assert fn.check_verdict(dict(train_axis_p=0.55, train_background=0.3), 0.3) == "background"
    w = fn.training_warnings(dict(train_axis_p=0.4, train_background=0.01), 0.3)
    assert len(w) == 1 and "little above the threshold" in w[0]
    assert fn.training_warnings(dict(train_axis_p=0.55, train_background=0.01), 0.3) == []


def test_micrographs_without_trusted_filaments_give_background_crops():
    """Micrographs without trusted filaments (trace_positives off: background the marked micrographs do not show)
    share BACKGROUND_CROPS of the training crops, do not enter the class prior, and their unmarked area counts in the
    training check; filaments left out on them stay out of the loss."""
    from celeris import filamentnet as fn
    m = _line_mic()
    g = torch.Generator().manual_seed(4)
    bg = [fn._Mic(torch.randn(96, 96, generator=g), [], [[(10.0, 80.0), (80.0, 20.0)]], 8.0) for _ in range(3)]
    assert bg[0].seg_w is None and len(bg[0].segs) == 1
    w = fn.sample_weights([m] + bg)
    assert float(w[0]) == pytest.approx(1 - fn.BACKGROUND_CROPS) and float(w[1:].sum()) == pytest.approx(fn.BACKGROUND_CROPS)
    assert torch.allclose(fn.sample_weights([m, m]), torch.tensor([0.5, 0.5]))
    assert fn.class_prior([m] + bg, 8.0, 1, 0.05) == fn.class_prior([m], 8.0, 1, 0.05)
    one = fn.training_check(_Flat(2.0), [m], 8.0, 0.3)
    both = fn.training_check(_Flat(2.0), [m] + bg, 8.0, 0.3)
    assert both["train_axis_p"] == one["train_axis_p"] and both["train_background"] == 1.0
    pos, ign, neg = fn.label_maps(bg[0].segs, (96, 96), 8.0, 1)
    assert not bool(pos.any()) and bool(ign[0, 50, 45]) and not bool(neg.any())
    net = fn.train([m] + bg, 8.0, 0.02, steps=2, batch=2, crop=64, log=lambda *a: None)     # (crops of both kinds)
    assert all(bool(torch.isfinite(q).all()) for q in net.parameters())
    # ... and micrographs not trained on are checked with the trained network (train_checked's held)
    net, kept, tries = fn.train_checked([m], 8.0, 0.05, 2, 0, 0.3, log=lambda *a: None, ladder=(1.0,), held=bg,
                                        batch=2, crop=64)
    assert "heldout_background" in kept and 0.0 <= kept["heldout_background"] <= 1.0


def test_a_short_piece_at_the_edge_is_left_out_of_the_loss():
    """A filament's piece of three widths entering at a micrograph's edge: the bar tracer does not trace it (its
    traces start at three widths, half a width inside the edge), a refined set never holds it (boxes at the edge are
    dropped), so nobody marks it and it was taught as background. The leave-out tracing finds it."""
    from celeris import filamentnet as fn
    from test_filament_pick import OPTICS
    L = 300.0
    layout = [dict(centre_a=(768, 400), angle_deg=8, length_a=2400), dict(centre_a=(768, 1000), angle_deg=-10, length_a=2400),
              dict(centre_a=(1536 - L / 2 + 60, 700), angle_deg=3, length_a=L)]
    mic, _ = fl.simulate_filaments((768, 768), APIX, 22.0, 60.0, _unit(), sigma_a=4.0, noise=1.0, seed=33, layout=layout)
    ctf = pp.CTFFit(DF, DF, 0.0, 6.0, 1.0, {})

    def on_piece(xy):
        return int(((np.abs(xy[:, 1] - 700) < 80) & (xy[:, 0] > 1536 - L)).sum())
    c = fl.filament_candidates(mic, APIX, WIDTH, STEP, ctf, OPTICS, True, threshold=8.0)
    assert on_piece(c.xy_a) == 0                                    # the tracer's own candidates: none there
    lines = fn.leave_out_candidates(mic, APIX, WIDTH, STEP, ctf, OPTICS, True)
    assert sum(on_piece(np.asarray(q)) for q in lines) >= 5
    assert sum(1 for q in lines if on_piece(np.asarray(q)) == 0) >= 2      # (and the two long filaments)


SHAPE = (768, 768)
EXT = (SHAPE[1] * APIX, SHAPE[0] * APIX)
# four filaments across each 1536 A micrograph
LAYOUTS = [[dict(centre_a=(768, 300), angle_deg=8, length_a=2400), dict(centre_a=(768, 700), angle_deg=-12, length_a=2400),
            dict(centre_a=(768, 1150), angle_deg=20, length_a=2400), dict(centre_a=(500, 768), angle_deg=80, length_a=2400)],
           [dict(centre_a=(400, 768), angle_deg=100, length_a=2400), dict(centre_a=(900, 768), angle_deg=70, length_a=2400),
            dict(centre_a=(768, 500), angle_deg=-5, length_a=2400), dict(centre_a=(768, 1250), angle_deg=10, length_a=2400)],
           [dict(centre_a=(768, 400), angle_deg=-20, length_a=2400), dict(centre_a=(768, 1000), angle_deg=15, length_a=2400),
            dict(centre_a=(1100, 768), angle_deg=95, length_a=2400), dict(centre_a=(300, 768), angle_deg=75, length_a=2400)]]


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_hand_marked_dense_filaments_do_not_mark_the_background(tmp_path):
    from celeris import filamentnet as fn
    from celeris import filamentpick as fp
    movies = []
    for i in range(3):
        f = tmp_path / "raw" / f"fil_{i:03d}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(bytes(4096))
        movies.append(str(f))
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies(movies)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=40, amp_contrast=0.07, patch_ctf="off",
                                                   figures="none"))
    ctf = pp.CTFFit(DF, DF, 0.0, 6.0, 1.0, {})
    truths = {}
    for k, mid in enumerate(prj.movies()["id"]):
        mic, truth = fl.simulate_filaments(SHAPE, APIX, 22.0, 60.0, _unit(), sigma_a=4.0, noise=1.0, seed=21 + k,
                                           layout=LAYOUTS[k])
        path = mc.per_movie("Micrographs", prj.movie(mid), ".mrc")
        prj.write_mrc(path, mic.cpu().numpy(), APIX, "float32")
        prj.add_micrograph(mc, mid, path, APIX, SHAPE, ctf)
        truths[int(mid)] = truth
    pl.finish(prj, mc)
    mc = prj.job(mc.id)
    j = fp.filamentpick_job(prj, mc, None, fp.FilamentPickSettings(filament_width_a=WIDTH, filament_step_a=STEP))
    stems = {r["movie_id"]: r["stem"] for r in fp.state(prj, j)["mics"]}
    mids = sorted(truths)
    for m in mids[:2]:                                   # every filament of two micrographs marked, the third not seen
        fp.set_mic(prj, j, stems[m], dict(fil=[_draw(t, 2) for t in truths[m]], seen=True))
    fp.confirm(prj, j)
    nj = fn.filamentnet_job(prj, mc, prj.job(j.id), fn.FilamentNetSettings(steps=400, trace_positives=False))
    summ = fn.run_filamentnet(prj, nj)
    zz = prj.table(nj, "picks").read()
    for mid in mids:
        kk = (zz["movie"] == mid) & zz["keep"]
        c = fl.FilamentCandidates(np.stack([zz["x_a"][kk], zz["y_a"][kk]], 1), zz["score"][kk], zz["local_std"][kk],
                                  zz["local_mean"][kk], psi_prior_deg=zz["psi_prior_deg"][kk],
                                  filament_id=zz["filament_id"][kk].astype(int), track_len_a=zz["track_len_a"][kk])
        r = fl.recall(c, truths[mid], tol_a=15.0, psi_tol_deg=5.0, extent_a=EXT, edge_a=WIDTH)
        print("dense", mid, {a: round(b, 3) if isinstance(b, float) else b for a, b in r.items()})
        assert r["precision"] >= 0.8 and r["recall"] >= 0.8, r
    assert summ["train_axis_p"] >= 0.3 and summ["train_background"] <= fn.BACKGROUND_SHARE, summ
    assert len(summ["prior_tries"]) == 1 and summ["prior_tries"][0]["verdict"] == "ok"      # no second training
    assert not summ.get("warnings"), summ.get("warnings")
    assert summ["background_micrographs"] == 1          # the micrograph without marks: background crops, its filaments
    #                                                     left out of the loss


def test_prior_ladder_trains_again_while_the_trusted_axes_are_low(monkeypatch):
    """Unmarked filaments on the training micrographs cap the probability on the trusted axes, the more the smaller
    the prior: the training is repeated at the next prior of the ladder, stops at the first network that passes or
    where the background comes up, and keeps the best of them."""
    from celeris import filamentnet as fn
    m = _line_mic()
    made = []

    def fake_train(mics, width_px, pi, steps, seed=0, log=print, **kw):
        made.append(pi)
        return _Flat(0.0)

    def run(checks, th=0.3, factor=0.05):
        made.clear()
        it = iter(checks)
        monkeypatch.setattr(fn, "train", fake_train)
        monkeypatch.setattr(fn, "training_check", lambda *a, **k: dict(next(it)))
        net, kept, tries = fn.train_checked([m], 8.0, factor, 10, 0, th, log=lambda *a: None)
        return kept, tries
    low, ok, bg = (dict(train_axis_p=0.05, train_background=0.0), dict(train_axis_p=0.6, train_background=0.02),
                   dict(train_axis_p=0.7, train_background=0.4))
    kept, tries = run([ok])
    assert len(tries) == 1 and kept["verdict"] == "ok" and kept["prior_factor"] == 0.05
    kept, tries = run([low, ok])
    assert [t["verdict"] for t in tries] == ["low", "ok"] and kept["prior_factor"] == 0.2
    assert made[1] > made[0]
    kept, tries = run([low, dict(low, train_axis_p=0.2), bg, ok])           # low, then background: the prior between
    assert [t["verdict"] for t in tries] == ["low", "low", "background", "ok"] and kept["prior_factor"] == 0.4
    assert made[1] < made[3] < made[2]
    kept, tries = run([low, dict(low, train_axis_p=0.2), bg, bg, dict(bg, train_background=0.2)])   # none passes:
    assert [t["verdict"] for t in tries][-3:] == ["background"] * 3          # the cleaner, higher one
    assert kept["train_axis_p"] == 0.2 and len(tries) == 3 + fn.BETWEEN_TRIES
    assert made[1] < made[4] < made[3] < made[2]                             # (each between the last two brackets)
    kept, tries = run([low, dict(low, train_axis_p=0.2), bg, dict(low, train_axis_p=0.25), ok])    # low, then up
    assert kept["verdict"] == "ok" and made[3] < made[4] < made[2]
    kept, tries = run([bg, ok], factor=0.8)                                  # background at once: a smaller prior
    assert len(tries) == 2 and kept["verdict"] == "ok" and kept["prior_factor"] == 0.8 * fn.PRIOR_DOWN
    kept, tries = run([bg, low, ok], factor=0.8)                             # ... too low: between the two
    assert kept["verdict"] == "ok" and made[1] < made[2] < made[0]
    kept, tries = run([bg, dict(bg, train_background=0.3)], factor=0.8)      # ... background again: the lesser one
    assert len(tries) == 2 and kept["train_background"] == 0.3
    # micrographs not trained on count: a network clean on its training micrographs that marks them is 'background'
    assert fn.check_verdict(dict(train_axis_p=0.9, train_background=0.05, heldout_background=0.2), 0.3) == "background"
    assert fn.check_verdict(dict(train_axis_p=0.9, train_background=0.05, heldout_background=0.06), 0.3) == "ok"
    w = fn.training_warnings(dict(train_axis_p=0.9, train_background=0.05, heldout_background=0.2), 0.3)
    assert len(w) == 1 and "20 %" in w[0] and "marks background" in w[0]
    kept, tries = run([low] * len(fn.PRIOR_LADDER))                         # the ladder's end
    assert len(tries) == len(fn.PRIOR_LADDER)
