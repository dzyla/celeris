# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Checks of ModeMaps kind "kernel": default paths unchanged, the targets' own images kept out of every fit and
every score in a real job, deterministic choices, refusals at make (UIDs that are not integers or not in the Modes3D
table, rank_cap below the Modes3D rank), the dashboard's round trip of 63-bit UIDs and the screening rows at large
output boxes."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from celeris import covariance_ranked as ranked
from celeris import covariance_reconstruction as cr
from celeris import covmodes, gpu, modes as md


# ---------------------------------------------------------------------------------------------- the default paths
def test_diagnostics_last_prefix_is_the_default_loglik():
    """marginal_loglik(diagnostics=True)'s last prefix column is the default path's value (one model, two codes)."""
    from test_covmodes import _simulate
    clf, A, t = _simulate(torch.linspace(-1, 1, 120))
    idx = torch.arange(120)
    r = md.solve(clf, idx[:90], A[:90], t[:90], n_comp=2, n_iter=1, box=20, filter_res_a=20., seed=1,
                 log=lambda *_: None)
    plain = covmodes.marginal_loglik(clf, idx[90:], A[90:], t[90:], r, 20.)
    diag = covmodes.marginal_loglik(clf, idx[90:], A[90:], t[90:], r, 20., diagnostics=True)
    assert isinstance(plain, np.ndarray) and diag["ll"].shape == (30, 3)
    np.testing.assert_allclose(diag["ll"][:, -1], plain, rtol=1e-6, atol=1e-6 * np.abs(plain).max())


def test_old_clusters_job_reads_and_remakes_as_before():
    """A ModeMaps job stored by main (no kernel fields, no settings_version): its settings, and the parameters a
    remake stores, carry nothing that changes a non-kernel run."""
    from celeris.jobspec import params_of, settings_as_stored
    old = dict(kind="clusters", modes=[1, 2], n_clusters=4, n_bins=5, n_frames=20, series_range=2.0, max_res_a=0.0,
               sym="C1", seed=3, path="", gpus="auto")
    s = settings_as_stored(SimpleNamespace(params=old), md.ModeMapsSettings)
    assert (s.kind, s.modes, s.n_clusters, s.seed, s.kernel_uids, s.rank_cap) == ("clusters", (1, 2), 4, 3, (), 32)
    again = params_of(s)
    assert {k: again[k] for k in old} == {**old, "modes": (1, 2)}
    assert again["kernel_method"] == "ranked" and again["settings_version"] == 1   # (read by kind kernel only)


# ------------------------------------------------------------------------------------- a real kernel job (CPU)
@pytest.fixture(scope="module")
def modes_job(tmp_path_factory):
    import test_helical_classes as hc
    mp = pytest.MonkeyPatch()
    mp.setattr(hc, "N_FIL", 20)
    mp.setattr(hc, "PER_FIL", 20)      # (400 particles: >= MIN_ROWS held-out rows per fold half; at 120 every target is "insufficient support")
    tmp = tmp_path_factory.mktemp("kernel_review")
    star, _ = hc._filaments(str(tmp / 'sim'), [hc._helix(22., 60., hc.UNIT)], np.zeros(20, int), 2., 17)
    prj, imp, ex = hc._imported(tmp, 'work', star)
    s = md.Modes3DSettings(n_modes=2, n_iter=1, n_frames=3, filter_res_a=22., scratch="off")
    job = md.modes3d_job(prj, ex, imp, None, s)
    md.run_modes3d(prj, job, **hc.QUIET)
    yield prj, prj.job(job.id), hc.QUIET
    mp.undo()


def _instrumented_run(monkeypatch, prj, job, quiet, method, rank):
    """Run a kernel job recording every host image index that enters a covariance fit, a local back-projection or a
    held-out score, and the targets' own indices."""
    seen = dict(solve=set(), raw=set(), score=set(), predict=set())
    target = {}
    solve, raw, score, predict = md.solve, cr.raw_map, cr.prediction_error, cr.Panel.predict

    def rec_solve(clf, idx, *a, **k):
        seen["solve"].update(map(int, idx.tolist()))
        return solve(clf, idx, *a, **k)

    def rec_raw(p, rows, w):
        seen["raw"].update(map(int, p.idx[np.asarray(rows)].tolist()))
        return raw(p, rows, w)

    def rec_score(p, volume, rows, **k):
        seen["score"].update(map(int, p.idx[np.asarray(rows)].tolist()))
        return score(p, volume, rows, **k)

    def rec_predict(self, model, rows, res=None):
        seen["predict"].update(map(int, self.idx[np.asarray(rows)].tolist()))
        return predict(self, model, rows, res)

    estimates, recon = cr.local_estimates, ranked.reconstructions

    def rec_estimates(p, fit, validation, queries, counts, n_val=64):
        target["q"] = set(map(int, p.idx[np.asarray(queries)].tolist()))
        return estimates(p, fit, validation, queries, counts, n_val)

    def rec_recon(p, families, parts, queries, count, full, **k):
        target["q"] = set(map(int, p.idx[np.asarray(queries)].tolist()))
        return recon(p, families, parts, queries, count, full, **k)

    select = cr.choose_rank
    monkeypatch.setattr(md, "solve", rec_solve)
    monkeypatch.setattr(cr, "raw_map", rec_raw)
    monkeypatch.setattr(cr, "prediction_error", rec_score)
    monkeypatch.setattr(cr.Panel, "predict", rec_predict)
    monkeypatch.setattr(cr, "local_estimates", rec_estimates)
    monkeypatch.setattr(ranked, "reconstructions", rec_recon)
    monkeypatch.setattr(cr, "choose_rank", lambda scores: dict(select(scores), rank=rank))
    table = prj.table(job, "particles").read()
    uids = tuple(map(int, table["uid"][:2]))
    kj = md.mode_maps_job(prj, job, md.ModeMapsSettings(kind="kernel", kernel_uids=uids, kernel_method=method))
    result = md.run_mode_maps(prj, kj, **quiet)
    return seen, target["q"], result, kj


@pytest.mark.parametrize("method", ["ranked", "legacy"])
def test_targets_never_enter_a_fit_a_local_map_or_a_score(monkeypatch, modes_job, method):
    prj, job, quiet = modes_job
    seen, q, result, _ = _instrumented_run(monkeypatch, prj, job, quiet, method, rank=2)
    assert len(q) == 2 and seen["solve"] and seen["raw"] and seen["score"]
    for what in ("solve", "raw", "score"):
        assert not q & seen[what], what
    assert q <= seen["predict"]            # (their own image gives only their coordinates, in the low band)
    for r in result["kernel_maps"]:
        if method == "ranked":
            rows = {x for part in r["decision"]["screen_rows"] + r["decision"]["audit_rows"] for x in part}
            assert rows and not rows & q   # (rows of this job = host indices: no subset here)


def test_ranked_choice_is_deterministic(monkeypatch, modes_job):
    prj, job, quiet = modes_job
    out = []
    for _ in range(2):
        _, _, result, kj = _instrumented_run(monkeypatch, prj, job, quiet, "ranked", rank=2)
        from celeris.maputil import read_mrc
        maps = [read_mrc(kj.find(r["output"]))[0].tobytes() for r in result["kernel_maps"]]   # (headers name the job)
        dec = [json.dumps({k: v for k, v in r["decision"].items()}, sort_keys=True) for r in result["kernel_maps"]]
        out.append((maps, dec))
    if not gpu.is_gpu(gpu.default()):
        assert out[0][1] == out[1][1]
        assert out[0][0] == out[1][0]
        return
    # A GPU's accumulation (index_add_, bincount atomics) rounds differently run to run: the same choices and held-out
    # rows, maps and numbers within rounding.
    for a, b in zip(*(x[1] for x in out), strict=True):
        a, b = json.loads(a), json.loads(b)
        assert {k: a.get(k) for k in KEYS} == {k: b.get(k) for k in KEYS}
    for a, b in zip(*(x[0] for x in out), strict=True):
        a, b = np.frombuffer(a, np.float32), np.frombuffer(b, np.float32)
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-3 * float(np.abs(a).max()))


KEYS = ("choice", "proposal", "audit_passed", "beats_zero", "reason", "screen_rows", "audit_rows", "policy")


def test_uid_not_in_modes3d_refused_at_make(modes_job):
    """A UID the Modes3D job does not have (a typo, another project's) is refused at make, not when the queued job
    runs (covariance_reconstruction.kernel_job)."""
    prj, job, _ = modes_job
    with pytest.raises(ValueError, match="UID"):
        md.mode_maps_job(prj, job, md.ModeMapsSettings(kind="kernel", kernel_uids=(12345,)))


def test_non_integer_uid_refused_at_make(modes_job):
    """coerce keeps a word that is not an integer in kernel_uids; make refuses it, naming the setting."""
    from celeris.jobspec import coerce
    prj, job, _ = modes_job
    fields = coerce(md.ModeMapsSettings, dict(kind="kernel", kernel_uids="57, abc"))
    with pytest.raises(ValueError, match="kernel_uids: 'abc'"):
        md.mode_maps_job(prj, job, md.ModeMapsSettings(**fields))


def test_rank_cap_below_parent_rank_refused_at_make(modes_job):
    """rank_cap 1 on a 2-mode Modes3D job is refused at make (0 or at least the Modes3D rank)."""
    prj, job, _ = modes_job
    uid = int(prj.table(job, "particles").read()["uid"][0])
    with pytest.raises(ValueError, match="rank_cap"):
        md.mode_maps_job(prj, job, md.ModeMapsSettings(kind="kernel", kernel_uids=(uid,), rank_cap=1))


def test_kernel_uids_survive_the_dashboards_edit_form(modes_job):
    """Particle UIDs are 63-bit (project.particle_uids); the dashboard reads a job's settings with JSON.parse (IEEE
    doubles) and dash.js jobForm writes a list field back as v.join(', '). The settings keep UIDs as decimal strings,
    so Change settings / Copy of a kernel job sends the same UIDs (emulated: the served settings parsed as JS does)."""
    from celeris.jobspec import coerce
    from celeris.scheduler import effective_settings
    prj, job, _ = modes_job
    uids = tuple(int(u) for u in prj.table(job, "particles").read()["uid"][:3])
    assert max(uids) > 2**53                                       # (else this test proves nothing)
    kj = md.mode_maps_job(prj, job, md.ModeMapsSettings(kind="kernel", kernel_uids=np.asarray(uids)))
    assert md.kernel_uid_ints(prj.job(kj.id).params["kernel_uids"]) == list(uids)
    served = json.loads(json.dumps(effective_settings(prj, kj)), parse_int=float)    # what JSON.parse gives JS
    shown = ", ".join(x if isinstance(x, str) else repr(x) for x in served["kernel_uids"])   # Array.join
    again = md.ModeMapsSettings(**coerce(md.ModeMapsSettings, dict(kind="kernel", kernel_uids=shown)))
    assert md.kernel_uid_ints(again.kernel_uids) == list(uids)
    copy = md.mode_maps_job(prj, job, again)
    assert md.kernel_uid_ints(prj.job(copy.id).params["kernel_uids"]) == list(uids)


# ------------------------------------------------------------------------------- screening rows vs output box
def _panel():
    from test_covmodes import _simulate
    clf, A, t = _simulate(torch.linspace(-1, 1, 200))
    p = cr.Panel(clf, torch.arange(200), A, t, 20, 20., None, 32)
    parts = cr.split(np.arange(200) % 2, np.arange(140), np.arange(140, 196), np.arange(196, 200))
    halves = [cr.fit_family(p, tr, vr, [2], 1, h + 1) for h, (tr, vr, _) in enumerate(parts)]
    full = cr.fit_family(p, np.arange(140), np.r_[parts[0][1], parts[1][1]], [2], 1, 0)
    for f in [full, *halves]:
        f.selected = f.largest
    return p, parts, halves, full


@pytest.mark.parametrize("output", [720, 1500])
def test_large_output_box_keeps_screening_rows(monkeypatch, output):
    """The held-out rows per fold half do not depend on the output box (the first version capped them at
    2,000,000 // output**2: from 708 px every target silently got S, from 1415 px the job raised). Here 7 held-out
    rows per fold half are available."""
    p, parts, halves, full = _panel()
    p.output = output                       # (only the row cap reads it once alternatives are stubbed)
    small = torch.zeros(32, 32, 32)

    def stub(p_, families, parts_, queries, count, full_):
        for _ in queries:
            yield dict(wide=(small, small, {}, None), linear=(small, None, {}, None),
                       innovation=(small, None, {}, None))
    sizes = []

    def spy(p_, choices, screen, audit):
        sizes.append(min(map(len, [*screen, *audit])))
        return dict(choice='linear', policy='M')
    monkeypatch.setattr(ranked, "alternatives", stub)
    monkeypatch.setattr(ranked, "choose", spy)
    list(ranked.reconstructions(p, halves, parts, np.array([196, 197]), 16, full))
    assert sizes and min(sizes) >= ranked.MIN_ROWS


def test_prediction_error_in_batches_equals_one_pass(monkeypatch):
    """prediction_error projects held-out rows in batches (row_batch) at any output box: the same errors, components
    and band errors as one pass over all rows."""
    p, parts, halves, full = _panel()
    v = ranked.linear(p, full.selected, cr.embed(p, full.selected, np.array([196]))["z"][0])
    rows = np.arange(140, 196)
    one = cr.prediction_error(p, v, rows)
    comp = cr.prediction_error(p, v, rows, components=True, common=p.lo - 2)
    bands = cr.prediction_error(p, v, rows, test_bands=[(p.lo, p.lo + 1), (p.lo + 2, p.hi)])
    monkeypatch.setattr(cr, "row_batch", lambda p_, n: 5)
    np.testing.assert_allclose(cr.prediction_error(p, v, rows), one, rtol=1e-5, atol=1e-6 * np.abs(one).max())
    again = cr.prediction_error(p, v, rows, components=True, common=p.lo - 2)
    assert again.keys() == comp.keys()
    for k in comp:
        np.testing.assert_allclose(again[k], comp[k], rtol=1e-5, atol=1e-6 * np.abs(comp[k]).max())
    e, b = cr.prediction_error(p, v, rows, test_bands=[(p.lo, p.lo + 1), (p.lo + 2, p.hi)])
    np.testing.assert_allclose(e, bands[0], rtol=1e-5, atol=1e-6 * np.abs(bands[0]).max())
    np.testing.assert_allclose(b, bands[1], rtol=1e-5, atol=1e-6 * np.abs(bands[1]).max())
