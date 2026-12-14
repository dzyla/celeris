# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Every job result as data (jobdata.py): JobResult.outputs / read / figure_data / figure_table / tables / table /
warnings / validation / checks / micrograph_values, ClassAverages classes, and the MCP tools job_data / job_figure
that page the same data (and return a figure as a picture). A synthetic project, CPU only, a few seconds.

    CELERIS_DEVICE=cpu pytest -q tests/test_api_data.py
"""
import asyncio
import json
import os

import numpy as np
import pandas as pd
import pytest

import celeris as cel
from celeris import jobdata as jd

N, APIX = 32, 2.0

PDB = """\
ATOM      1  N   ALA A   1      11.104  13.207  10.000  1.00 20.00           N
ATOM      2  CA  ALA A   1      12.560  13.207  10.000  1.00 21.00           C
ATOM      3  C   ALA A   1      13.000  14.600  10.000  1.00 22.00           C
END
"""


def _refinement(store):
    """A finished Refine3D with maps, fsc.json and its FSC figure (a themed figure: x.png + x.plot.json), a json, a
    csv, an npz, a star file, a sharded table, a model and a file in relion/; summary with warnings, a half-set record
    and a resolution at Nyquist."""
    from celeris import diagnostics as dg
    from celeris import plots3d
    from celeris.star import write_star
    rng = np.random.default_rng(0)
    h1, h2 = (rng.standard_normal((N, N, N)).astype(np.float32) for _ in range(2))
    j = store.new_job("Refine3D", dict(sym="C1"), [], "synthetic")
    for name, v in (("half1_unfil.mrc", h1), ("half2_unfil.mrc", h2), ("map.mrc", 0.5 * (h1 + h2))):
        store.write_mrc(j.out(name), v, APIX)
    curve = np.linspace(1, 0, N // 2)
    dg.write_fsc(j.out("fsc.json")[:-5], dict(unmasked=curve), N * APIX, resolution_a=4.0)
    plots3d.fsc_figure(j.out("fsc.png"), [("soft sphere", curve), ("no mask", curve ** 2)], N * APIX, APIX, "test")
    with open(j.out("views.json"), "w", encoding="utf-8") as f:
        json.dump(dict(bins=[1, 2, 3], counts=[10, 0, 5]), f)
    pd.DataFrame(dict(residue=["A:1", "A:2"], q=[0.5, 0.7])).to_csv(j.out("residues.csv"), index=False)
    np.savez(j.out("weights.npz"), w=np.arange(6.0).reshape(2, 3))
    write_star(j.out("model.star"), {"model_classes": pd.DataFrame(dict(rlnClassDistribution=[0.4, 0.6]))})
    with open(j.out("model.pdb"), "w", encoding="utf-8") as f:
        f.write(PDB)
    os.makedirs(os.path.join(j.path, "relion"), exist_ok=True)
    with open(os.path.join(j.path, "relion", "notes.txt"), "w", encoding="utf-8") as f:
        f.write("hello")
    store.table(j, "rejected").write(dict(uid=np.arange(250, dtype=np.int64), score=np.linspace(0, 1, 250),
                                          xy=np.zeros((250, 2), np.float32)), np.repeat([1, 2], 125))
    store.set_status(j, "finished", dict(
        resolution_a=4.0, apix=APIX, sym="C1", warnings=["anisotropic resolution (cFAR 0.2)"],
        validation=dict(version=1, status="verified", summary="Half sets kept apart.", reasons=[])))
    return j


@pytest.fixture()
def prj(tmp_path):
    p = cel.open(str(tmp_path / "prj"), create=True)
    return p, p.job(_refinement(p.store).id)


def test_outputs_list_every_result_with_its_reader(prj):
    _, r = prj
    o = r.outputs()
    names = set(o["name"])
    assert {"fsc.json", "views.json", "residues.csv", "weights.npz", "model.star", "map.mrc", "model.pdb", "fsc.png",
            "relion/notes.txt", "table:rejected", "summary.json"} <= names, names
    assert not any(n.endswith(".plot.json") for n in names)          # a figure says whether it has data
    fig = o[o["name"] == "fsc.png"].iloc[0]
    assert fig["kind"] == "figure" and fig["data"] and fig["read"].startswith("figure_data")
    assert o[o["name"] == "table:rejected"].iloc[0]["kind"] == "rows"
    assert set(r.outputs("*.json")["name"]) == {"fsc.json", "views.json", "summary.json"}
    assert "model.pdb" in r.files()                                  # models/ is listed too


def test_read_by_kind(prj):
    _, r = prj
    assert r.read("views.json")["counts"] == [10, 0, 5]
    df = r.read("residues.csv")
    assert isinstance(df, pd.DataFrame) and list(df["q"]) == [0.5, 0.7]
    assert r.read("weights.npz")["w"].shape == (2, 3)
    assert list(r.read("model.star")["model_classes"]["rlnClassDistribution"]) == [0.4, 0.6]
    m, apix = r.read("map.mrc")
    assert m.shape == (N, N, N) and apix == pytest.approx(APIX)
    assert len(jd.atoms(r.read("model.pdb"))) == 3
    assert r.read("relion/notes.txt") == "hello"
    assert r.read("summary")["resolution_a"] == 4.0
    assert len(r.read("table:rejected")) == 250
    assert r.read("fsc.png")["panels"]                                # a figure: its data
    with pytest.raises(cel.NotAvailable):
        r.read("nothing.json")


def test_figure_data_has_series_axes_and_units(prj):
    _, r = prj
    assert "fsc" in r.figure_names()
    fd = r.figure_data("fsc")
    assert fd["png"].endswith("fsc.png") and fd["title"]
    p = next(q for q in fd["panels"] if not q.get("picture") and q["series"])
    labelled = [s for s in p["series"] if s["label"]]
    assert {s["label"].split()[0] for s in labelled} == {"soft", "no"}
    s = labelled[0]
    assert isinstance(s["x"], np.ndarray) and len(s["x"]) == len(s["y"]) >= N // 2 - 1
    assert p["x"]["unit"] == "1/Å" and "1 / value" in p["x"]["note"]   # a resolution axis: values in 1/Å
    for other in ("fsc.png", "fsc.plot.json"):                         # the same figure by any of its names
        assert jd.figure_frame(r.figure_data(other)).equals(jd.figure_frame(fd))
    t = r.figure_table("fsc")
    assert {"panel", "series", "label", "kind", "x", "y", "x_unit", "y_label"} <= set(t.columns)
    assert len(t) >= 2 * (N // 2 - 1)
    with pytest.raises(cel.NotAvailable, match="fsc"):                # names the figures there are
        r.figure_data("nope")


def test_tables_warnings_validation_checks(prj):
    _, r = prj
    assert r.tables() == ["rejected"]
    t = r.table("rejected")
    assert len(t) == 250 and {"movie_id", "uid", "score", "xy_0", "xy_1"} <= set(t.columns)
    assert sorted(set(t["movie_id"])) == [1, 2]
    with pytest.raises(cel.NotAvailable):
        r.table("nope")
    assert r.warnings() == ["anisotropic resolution (cFAR 0.2)"]
    assert r.validation()["status"] == "verified"
    c = r.checks()
    assert [x["source"] for x in c] == ["warning", "nyquist", "validation"]    # most serious first, good last
    assert c[-1]["kind"] == "good" and "Nyquist" in c[1]["text"]


def test_unit_parsing():
    assert jd.unit_of("resolution (Å)") == "Å"
    assert jd.unit_of("1/d² (1/Å²)") == "1/Å²"
    assert jd.unit_of("defocus [µm]") == "µm"
    assert jd.unit_of("ln amplitude (relative)") == ""
    assert jd.unit_of("degrees (clipped at 30)") == "deg"
    assert jd.unit_of("Å") == "Å"


def test_page_bounds_tables_arrays_and_dicts():
    df = pd.DataFrame(dict(a=np.arange(1000), b=np.linspace(0, 1, 1000)))
    p = jd.page(df, offset=10, limit=50, max_chars=100000)
    assert p["rows"] == 1000 and len(p["records"]) == 50 and p["records"][0]["a"] == 10 and p["next_offset"] == 60
    p = jd.page(df, limit=1000, max_chars=3000)                       # cut to fit
    assert len(json.dumps(p)) <= 3000 and p["next_offset"] == len(p["records"])
    a = np.arange(64 * 64 * 4, dtype=np.float32).reshape(4, 64, 64)
    p = jd.page(a, limit=10, max_chars=200000)
    assert p["shape"] == [4, 64, 64] and p["row_shape"] == [256, 64] and len(p["values"]) == 10 and p["max"] == a.max()
    big = {f"k{i}": list(range(500)) for i in range(20)}
    p = jd.page(big, max_chars=4000)
    assert p["large"] and len(json.dumps(p)) <= 4000
    assert jd.page(big, key="k3", limit=5)["values"] == [0, 1, 2, 3, 4]
    assert jd.page(df, key="b")["columns"] == ["b"]
    with pytest.raises(KeyError):
        jd.page(big, key="nope")
    huge = dict(w=np.zeros(20_000_000, np.float32), n=3)                 # described, never converted whole
    p = jd.page(huge, max_chars=4000)
    assert p["value"] == {"n": 3} and p["large"]["w"]["shape"] == [20_000_000]


def test_class_averages_classes(tmp_path):
    p = cel.open(str(tmp_path / "prj"), create=True)
    s = p.store
    j = s.new_job("ClassAverages", {}, [], "avg")
    s.write_mrc(j.out("classes.mrcs"), np.ones((3, 8, 8), np.float32), 3.0)
    s.set_status(j, "finished", dict(table=[dict(cls=2, particles=7), dict(cls=1, particles=4)]))
    k = p.job(j.id).classes()
    assert k.images.shape == (3, 8, 8) and list(k.table["cls"]) == [1, 2, 3] and list(k.table["particles"]) == [4, 7, 0]


def _stats(i):
    return dict(frames=40, motion_path_a=1.5 + i, local_rms_a=0.3, ctf_score=0.5, ctf_patch=None, ctf_tilt_deg=None,
                ice_ring=0.1 * i, exposure_e_a2=40.0 - i, defocus_u=10000.0 + 100 * i, defocus_v=10100.0 + 100 * i,
                angle=5.0, fit_res_a=3.0 + i / 10, ctf="fit", shifts=[[0.0, 0.0]] * 40)


@pytest.fixture()
def chain(tmp_path):
    """Import -> MotionCtf (3 micrographs: stats files, catalog rows, MRC files) -> Pick (candidates, kept or not)."""
    p = cel.open(str(tmp_path / "chain"), create=True)
    s = p.store
    imp = s.new_job("Import", {}, [], "i")
    with s._db() as c:
        c.executemany("INSERT INTO movies VALUES (?,?,?,?,?,?,?)",
                      [(i + 1, f"/m/m{i}.tif", f"m{i}", "", f"fp{i}", imp.id, 1.0) for i in range(3)])
    s.set_status(imp, "finished", {})
    mc = s.new_job("MotionCtf", dict(apix=1.0), [imp], "mc")
    d = os.path.join(mc.data_path, "Stats")
    os.makedirs(d)
    rng = np.random.default_rng(2)
    for i in range(3):
        with open(os.path.join(d, f"m{i}.json"), "w", encoding="utf-8") as fh:
            json.dump(_stats(i), fh)
        s.write_mrc(os.path.join(mc.data_path, f"m{i}.mrc"), rng.standard_normal((300, 400)).astype(np.float32), 1.0)
    with s._db() as c:
        c.executemany("INSERT INTO micrographs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                      [(mc.id, i + 1, f"data/{mc.id:03d}/m{i}.mrc", 1.0, 300, 400, 1e4, 1.01e4, 5.0, 3.0,
                        json.dumps(dict(motion_path_a=1.5)), 1.0) for i in range(3)])
    s.set_status(mc, "finished", {})
    pick = s.new_job("Pick", dict(micrographs=mc.id, diameter_a=40.0), [mc], "pk")
    tp = s.table(pick, "picks")
    for i in range(3):
        k = 20 + i
        tp.append(i + 1, dict(x_a=rng.uniform(20, 380, k).astype(np.float32), y_a=rng.uniform(20, 280, k).astype(np.float32),
                              keep=np.arange(k) < 10 + i, score=rng.random(k).astype(np.float32)))
    with s._db() as c:
        c.executemany("INSERT INTO picks VALUES (?,?,?,?,?,?,?)",
                      [(pick.id, i + 1, "picks", 20 + i, 10 + i, 0.5, 1.0) for i in range(3)])
    s.set_status(pick, "finished", {})
    return p, p.job(imp.id), p.job(mc.id), p.job(pick.id)


def test_micrograph_values_and_picture(chain):
    p, imp, mc, pick = chain
    v = pick.micrograph_values()
    assert sorted(v["stem"]) == ["m0", "m1", "m2"]
    assert {"defocus_a", "ctf_fit_a", "drift_a", "ice_a", "picks", "candidates"} <= set(v.columns)
    assert dict(zip(v["stem"], v["picks"])) == {"m0": 10, "m1": 11, "m2": 12}
    with pytest.raises(cel.NotAvailable):
        imp.micrograph_values()
    m = pick.micrograph("m1", bin_to=200)
    assert m["image"].shape == (150, 200) and m["apix"] == 2.0 and m["apix_full"] == 1.0
    assert len(m["picks"]) == 21 and int(m["picks"]["keep"].sum()) == 11 and m["diameter_a"] == 40.0
    assert mc.micrograph()["stem"] == "m0" and mc.micrograph()["picks"] is None
    with pytest.raises(cel.NotAvailable):
        pick.micrograph("nope")
    png = jd.micrograph_png(m["image"], m["apix"], m["picks"], m["diameter_a"], px=100)
    from PIL import Image
    import io
    assert Image.open(io.BytesIO(png)).size == (100, 75)


def test_mcp_micrograph_image(chain, monkeypatch):
    m = pytest.importorskip("celeris.mcp_server")
    p, _, _, pick = chain
    monkeypatch.setattr(m, "_project", p.store)
    out = m.micrograph_image(pick.name, "m2", preview_px=256)
    rep = json.loads(out[0])
    assert isinstance(out[1], m.Image) and rep["stem"] == "m2"
    assert rep["picks"]["candidates"] == 22 and rep["picks"]["kept"] == 12 and rep["values"]["picks"] == 12
    assert "error" in json.loads(m.micrograph_image(pick.name, "nope")[0])


# ------------------------------------------------------------------------------------------- MCP
@pytest.fixture()
def mcp(prj, monkeypatch):
    m = pytest.importorskip("celeris.mcp_server")
    p, r = prj
    monkeypatch.setattr(m, "_project", p.store)
    return m, r


def test_mcp_job_data(mcp):
    m, r = mcp
    d = json.loads(m.job_data(str(r.id)))
    names = {o["name"] for o in d["outputs"]}
    assert "fsc.json" in names and "figure:fsc" in d["figures"] and "table:rejected" in d["tables"]
    assert "particles" in d["calls"] and "checks" in d["calls"]
    d = json.loads(m.job_data(str(r.id), "views.json"))
    assert d["kind"] == "dict" and d["value"]["counts"] == [10, 0, 5]
    d = json.loads(m.job_data(r.name, "table:rejected", limit=100))
    assert d["rows"] == 250 and len(d["records"]) == 100 and d["next_offset"] == 100
    d = json.loads(m.job_data(r.name, "table:rejected", key="score", offset=240, limit=100))
    assert d["columns"] == ["score"] and len(d["records"]) == 10 and "next_offset" not in d
    d = json.loads(m.job_data(r.name, "map", key="data", limit=5000, max_chars=5000))
    assert d["shape"] == [N, N, N] and len(json.dumps(d)) < 6000 and d["next_offset"] > 0
    d = json.loads(m.job_data(r.name, "fsc"))
    assert d["kind"] == "dict" and d["value"]["resolution_a"] == 4.0
    d = json.loads(m.job_data(r.name, "checks"))
    assert [c["source"] for c in d["values"]] == ["warning", "nyquist", "validation"]
    d = json.loads(m.job_data(r.name, "figure:fsc", key="panels/0/series/3/y", limit=3))
    assert d["kind"] == "array" and len(d["values"]) == 3
    d = json.loads(m.job_data(r.name, "nothing.json"))
    assert "error" in d


def test_mcp_job_figure_picture_and_data(mcp):
    m, r = mcp
    out = m.job_figure(r.name)
    figs = json.loads(out[0])["figures"]
    assert any(f["name"] == "fsc" and f["data"] and f["picture"] for f in figs)
    out = m.job_figure(r.name, "fsc", max_points=5, preview_px=100)
    rep = json.loads(out[0])
    assert len(out) == 2 and isinstance(out[1], m.Image)
    from PIL import Image
    import io
    assert max(Image.open(io.BytesIO(out[1].data)).size) <= 100
    series = [s for p in rep["data"]["panels"] if not p.get("picture") for s in p["series"]]
    assert all(len(s["x"]) <= 5 for s in series) and any(s.get("thinned_from") for s in series)
    assert rep["data"]["panels"][0]["x"]["unit"] == "1/Å"
    out = m.job_figure(r.name, "fsc.png", image=False, panel=0)
    assert len(out) == 1 and len(json.loads(out[0])["data"]["panels"]) == 1
    assert "error" in json.loads(m.job_figure(r.name, "nope")[0])


def test_mcp_tools_are_registered():
    m = pytest.importorskip("celeris.mcp_server")
    names = {t.name for t in asyncio.run(m.server.list_tools())}
    assert {"job_data", "job_figure", "micrograph_image"} <= names


# ------------------------------------------------------------------------------------------- names, links, sizes
def _outside(tmp_path, r):
    """A folder beside the project with a json and a figure's data file: what no read of a job may return."""
    d = tmp_path / "outside"
    d.mkdir()
    (d / "secret.json").write_text(json.dumps(dict(secret=1)), encoding="utf-8")
    pj = jd.find_figure(r._job, "fsc")
    (d / "secret.plot.json").write_text(open(pj, encoding="utf-8").read(), encoding="utf-8")
    return d


HOSTILE = ("{d}/secret.json", "../../../outside/secret.json", "data/../../../../outside/secret.json",
           "./../../../outside/secret.json", "..\\..\\..\\outside\\secret.json", "C:/outside/secret.json",
           "C:\\outside\\secret.json", "~/secret.json", "", "maps//map.mrc")


def test_read_takes_result_names_only(prj, tmp_path):
    p, r = prj
    d = _outside(tmp_path, r)
    for name in HOSTILE:
        with pytest.raises(cel.NotAvailable):
            r.read(name.format(d=d))
    for name in (f"{d}/secret", "../../../outside/secret", f"{d}/secret.plot.json", "figures/../../../../outside/secret"):
        with pytest.raises(cel.NotAvailable):
            r.figure_data(name)
    assert r.read("maps/map.mrc")[0].shape == (N, N, N)          # a result's folder in front of its name is fine
    assert r.figure_data("figures/fsc")["panels"]


def test_links_out_of_the_project_are_not_read(prj, tmp_path):
    p, r = prj
    d = _outside(tmp_path, r)
    job = r._job
    os.symlink(d / "secret.json", job.out("linked.json"))
    os.symlink(d / "secret.plot.json", os.path.join(job.path, "figures", job.prefix + "linked.plot.json"))
    other = p.store.new_job("Sharpen", {}, [], "other")                   # a link to another job: inside the project
    with open(other.out("shared.json"), "w", encoding="utf-8") as f:
        json.dump(dict(shared=2), f)
    os.symlink(other.out("shared.json"), job.out("shared.json"))
    rows = r.outputs().set_index("name")
    assert not rows.loc["linked.json", "data"] and "outside" in rows.loc["linked.json", "read"]
    with pytest.raises(cel.NotAvailable):
        r.read("linked.json")
    assert "linked" not in r.figure_names()
    with pytest.raises(cel.NotAvailable):
        r.figure_data("linked")
    assert r.read("shared.json") == dict(shared=2)


def test_whole_file_reads_are_bounded(prj, tmp_path):
    p, r = prj
    with pytest.raises(cel.NotAvailable, match="max_bytes"):
        r.read("weights.npz", max_bytes=10)
    assert r.read("weights.npz", max_bytes=None)["w"].shape == (2, 3)
    np.savez(r._job.out("objects.npz"), o=np.array([{"a": 1}], dtype=object))      # pickled: never loaded
    with pytest.raises(cel.NotAvailable):
        r.read("objects.npz")
    big = np.arange(3_000_000, dtype=np.int8)                       # statistics from a sample, no float copy
    d = jd.describe(big)
    assert d["stats_from"] <= jd.DESCRIBE_MAX and d["dtype"] == "int8" and d["min"] == -128


def test_mcp_reads_result_names_only(mcp, tmp_path, monkeypatch):
    m, r = mcp
    d = _outside(tmp_path, r)
    os.symlink(d / "secret.json", r._job.out("linked.json"))
    for name in [n.format(d=d) for n in HOSTILE if n] + ["linked.json", f"figure:{d}/secret",
                                                         "figure:../../../outside/secret"]:
        rep = json.loads(m.job_data(r.name, name))
        assert "error" in rep and "secret" not in json.dumps(rep.get("value", "")), name
    for fig in (f"{d}/secret", "../../../outside/secret.png", "../../../outside/secret"):
        assert "error" in json.loads(m.job_figure(r.name, fig)[0]), fig
    os.symlink(d / "secret.plot.json", os.path.join(r._job.path, "figures", r._job.prefix + "out.plot.json"))
    names = [f["name"] for f in json.loads(m.job_figure(r.name)[0])["figures"]]
    assert "out" not in names and "fsc" in names
    with pytest.raises(KeyError):                                   # a job is a catalog row, never a path
        m.job_data("../../outside", "views.json")
    assert json.loads(m.job_data(f"{d}/../prj/jobs/{r.name}", "views.json"))["job"] == r.name
    monkeypatch.setattr(m, "MCP_LIMIT", 7)                          # limit / max_chars are capped from above
    rep = json.loads(m.job_data(r.name, "table:rejected", limit=10 ** 9, max_chars=10 ** 9))
    assert len(rep["records"]) == 7
    monkeypatch.setattr(m, "MCP_READ_BYTES", 10)
    assert "MB" in json.loads(m.job_data(r.name, "weights.npz"))["error"]
