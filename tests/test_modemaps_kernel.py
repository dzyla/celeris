# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""ModeMaps kind "kernel" in a project: legacy and ranked (policy M) maps for held-out particle UIDs, the shared null
map at rank zero, settings round trips and jobs made before the kernel settings existed."""
from types import SimpleNamespace

import numpy as np
import pytest

from celeris import covariance_reconstruction as cr, modes as md


def test_kernel_settings_round_trip_and_refusals():
    from celeris.jobspec import coerce
    from celeris.project import has_classes
    fields = coerce(md.ModeMapsSettings, dict(kind="kernel", kernel_uids="9223372036854775731, 57", rank_cap="25",
                                              kernel_method="ranked"))
    assert fields["kernel_uids"] == (9223372036854775731, 57) and fields["kernel_method"] == "ranked"
    assert not has_classes(SimpleNamespace(type="ModeMaps", params=fields))
    s = md.ModeMapsSettings()
    assert (s.kind, s.kernel_uids, s.rank_cap, s.kernel_method) == ("clusters", (), 32, "ranked")
    assert md.KERNEL_METHODS == ("ranked", "legacy")
    # A new kernel job from the form / api / MCP: settings without kernel_method resolve to ranked (policy M).
    fields = coerce(md.ModeMapsSettings, dict(kind="kernel", kernel_uids="57"))
    assert md.ModeMapsSettings(**fields).kernel_method == "ranked"
    from celeris import uimeta
    meta = uimeta.TYPES["ModeMaps"]["fields"]["kernel_method"]
    assert [c[0] for c in meta["choices"]] == list(md.KERNEL_METHODS)
    labels = dict(meta["choices"])
    assert "experimental" not in labels["ranked"].lower() and "experimental" in labels["legacy"].lower()
    assert "experimental" not in dict(uimeta.TYPES["ModeMaps"]["fields"]["kind"]["choices"])["kernel"].lower()


def test_modemaps_params_read_with_todays_defaults():
    """No settings version or migration for jobs made before the kernel settings (there are no old jobs at
    release): a job stored without kernel_method / rank_cap reads today's defaults, a stored value is kept."""
    from celeris.jobspec import params_of, settings_as_stored, settings_of
    assert not hasattr(md.ModeMapsSettings, "VERSION") and not hasattr(md.ModeMapsSettings, "migrate")
    old = dict(kind="bins", modes=[1], n_clusters=3, n_bins=4, n_frames=20, series_range=2.0, max_res_a=0.0,
               sym="", seed=0, path="", gpus="auto")
    for read in (settings_of, settings_as_stored):
        s = read(SimpleNamespace(params=old), md.ModeMapsSettings)
        assert s.kind == "bins" and s.kernel_method == "ranked" and s.kernel_uids == () and s.rank_cap == 32
        v1 = dict(old, kind="kernel", modes=[], kernel_uids=[57], rank_cap=0, settings_version=1)
        assert read(SimpleNamespace(params=v1), md.ModeMapsSettings).kernel_method == "ranked"
        assert read(SimpleNamespace(params=dict(v1, kernel_method="legacy")), md.ModeMapsSettings).kernel_method == "legacy"
    new = params_of(md.ModeMapsSettings(kind="kernel", kernel_uids=(57,)))
    assert new["settings_version"] == 1 and new["kernel_method"] == "ranked"
    assert settings_of(SimpleNamespace(params=new), md.ModeMapsSettings).kernel_method == "ranked"
    legacy = params_of(md.ModeMapsSettings(kind="kernel", kernel_uids=(57,), kernel_method="legacy"))
    assert settings_of(SimpleNamespace(params=legacy), md.ModeMapsSettings).kernel_method == "legacy"


def test_kernel_maps_on_project(tmp_path, monkeypatch):
    import test_helical_classes as hc
    monkeypatch.setattr(hc, "N_FIL", 20)
    monkeypatch.setattr(hc, "PER_FIL", 20)      # (400 particles: >= MIN_ROWS held-out rows in each fold half, so
                                                # every ranked target is scored, not "insufficient support")
    star, _ = hc._filaments(str(tmp_path / 'sim'), [hc._helix(22., 60., hc.UNIT)], np.zeros(20, int), 2., 17)
    prj, imp, ex = hc._imported(tmp_path, 'work', star)
    s = md.Modes3DSettings(n_modes=2, n_iter=1, n_frames=3, filter_res_a=22., scratch="off")
    job = md.modes3d_job(prj, ex, imp, None, s)
    md.run_modes3d(prj, job, **hc.QUIET)
    job = prj.job(job.id)
    table = prj.table(job, "particles").read()
    uid = int(table["uid"][0])
    with pytest.raises(ValueError, match="kernel_uids"):
        md.mode_maps_job(prj, job, md.ModeMapsSettings(kind="kernel"))
    with pytest.raises(ValueError, match="kernel_method"):
        md.mode_maps_job(prj, job, md.ModeMapsSettings(kind="kernel", kernel_uids=(uid,), kernel_method="wide"))
    with pytest.raises(ValueError, match="kind kernel"):
        md.mode_maps_job(prj, job, md.ModeMapsSettings(kind="bins", kernel_uids=(uid,)))

    kj = md.mode_maps_job(prj, job, md.ModeMapsSettings(kind="kernel", kernel_uids=(uid,), rank_cap=3,
                                                        kernel_method="legacy"))
    result = md.run_mode_maps(prj, kj, **hc.QUIET)
    assert result["kernel_method"] == "legacy" and len(result["fits"]) == 2
    record = result["kernel_maps"][0]
    assert record["uid"] == uid and record["method"] == "legacy" and record["resolution_a"] > 0
    assert all(kj.find(f"kernel01_half{i}_unfil.mrc") for i in (1, 2))

    from celeris.jobinputs import suggest_next
    assert not any(x.get("type") == "Select" for x in suggest_next(prj, kj.id))

    uids = tuple(map(int, table["uid"][:2]))
    ks = md.ModeMapsSettings(kind="kernel", kernel_uids=uids)          # ranked: the default
    select = cr.choose_rank
    with monkeypatch.context() as patch:
        for rank in (0, 2):
            patch.setattr(cr, "choose_rank", lambda scores: dict(select(scores), rank=rank))
            ranked = md.mode_maps_job(prj, job, ks)
            result = md.run_mode_maps(prj, ranked, **hc.QUIET)
            records = result["kernel_maps"]
            assert result["kernel_method"] == "ranked"
            assert len(records) == 2 and all(ranked.find(r["output"]) for r in records)
            assert all(r["policy"] == "M" and r["decision"]["policy"] == "M" for r in records)
            if not rank:
                # One shared null map, written once, the same file for every target.
                assert records[0]["output"] == records[1]["output"] == "shared_mean.mrc"
                assert len({r["decision"]["shared_sha256"] for r in records}) == 1
                assert all(not r["decision"]["motion"] and r["decision"]["states"] == [] for r in records)
                assert "shared" in md.maps_key(result) and not ranked.find("kernel01_map.mrc")
            else:
                assert records[0]["output"] != records[1]["output"]
                assert ranked.find("kernel01_candidate_half1_unfil.mrc")
                assert all(r["decision"]["choice"] in ("linear", "innovation", "local") for r in records)
                assert all("reason" not in r["decision"] and set(r["decision"]["screen"]) == {"linear", "innovation",
                                                                                            "local"} for r in records)
                assert result["held_out_rows"] == 96
                assert "kernel maps" in md.maps_key(result)
