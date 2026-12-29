# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Celeris's compact particle-stack format (particlestore.py) and the project setting that chooses it, on the CPU
(CELERIS_DEVICE=cpu; the torch decode is also checked on a GPU when there is one):

    - the int8 codec: decode within half a step of the input, the added noise at its rule's level, a bright outlier
      widens its own particle's step only, numpy alone reads the file as the docstring says, rows in any order;
    - numpy and torch decodes bit-identical (CPU, and the GPU when present);
    - a cut-short file is refused (Stack, check_stack, moviejobs.truncated) and a resume makes that micrograph again;
    - the int8-zstd codec (.i8z): the same codes as int8 (lossless over it), numpy + any zstd binding read it as the
      docstring says, frames written by one binding read by another, rows in any order, a cut-short file refused;
    - Stack.read(native16=True) gives the codes (Coded), the engine loader decodes them on its device: the same
      float32 values as the CPU decode, sign applied exactly; an unknown format name is refused;
    - a job's own particle_format ("project" = the project's) is stored resolved;
    - the project setting: jobs made after it record it, older jobs (no param) stay MRC, stacks are .npy, the
      particles_format.json is written, every reader (job_source / engine loader, Project.particles + read_rows, the
      job page's crops) reads them; a project mixing both formats; the sign column of an import read in place;
    - ParticleSets writes stacks in its own format from mixed inputs; storage counts .npy stacks as particles and a
      purge removes only them;
    - exports to RELION / cryoSPARC (ExportParticles, export.export) name MRC files holding the decoded values;
    - scratch staging copies and reads .npy stacks;
    - an Extract -> Class2D -> Reconstruct chain on a simulated particle in all three formats: the same maps within
      the quantisation noise; the dashboard endpoint.

    pytest -q tests/test_particlestore.py
"""
from pathlib import Path
import json
import os
import shutil

import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import particlestore as ps

BOX, APIX = 32, 2.0


def _imgs(n, box=BOX, seed=0, scale=1.0):
    return (np.random.default_rng(seed).normal(size=(n, box, box)) * scale + 3.0).astype(np.float32)


# ------------------------------------------------------------------------------------------------------------ codec
def test_round_trip_numpy_reader_and_rows(tmp_path):
    x = _imgs(41)
    p = str(tmp_path / "Particles" / "m.npy")
    assert ps.write_stack(p, x, APIX, "int8") == "int8"
    a = np.load(p, mmap_mode="r")                                    # the docstring's reader, numpy alone
    y0 = a["image"] * a["scale"][:, None, None] + a["offset"][:, None, None]
    y = ps.read_images(p)
    assert y.dtype == np.float32 and np.array_equal(y, y0)
    assert (np.abs(y - x) <= a["scale"][:, None, None] / 2 * (1 + 1e-5)).all()
    del a                                                            # (an open map holds the file on Windows)
    err = ((y - x) ** 2).mean() / x.var()                            # white noise: step = sd / 16
    assert 2.0e-4 < err < 4.5e-4, err
    rows = np.array([7, 3, 40, 3, 0])
    assert np.array_equal(ps.read_images(p, rows), y[rows])
    with ps.open_stack(p) as s:
        assert (s.n, s.box, s.kind) == (41, BOX, "int8") and np.array_equal(s[5], y[5])
        assert np.array_equal(s.read(slice(10, 20)), y[10:20])
    m = json.load(open(tmp_path / "Particles" / ps.META, encoding="utf-8"))
    assert m["format"] == ps.FORMAT and m["version"] == 1 and m["codec"] == "int8" and m["apix"] == APIX
    e = str(tmp_path / "Particles" / "empty.npy")
    ps.write_stack(e, np.zeros((0, BOX, BOX), np.float32), APIX, "int8")
    assert ps.stack_shape(e) == (0, BOX)


def test_outlier_widens_only_its_own_step():
    x = _imgs(8, seed=1)
    x[2, 10:13, 10:13] += 400.0                                      # a gold bead: 400 sd
    q, st, off = ps.encode_int8(x)
    assert st[2] > 5 * np.median(st) and np.allclose(st[[0, 1, 3]], np.median(st), rtol=0.2)
    y = ps.decode_int8(q, st, off)
    assert np.abs(y[2] - x[2]).max() <= st[2] / 2 * 1.001             # never clipped
    assert q.min() >= -127


def test_numpy_and_torch_decode_bit_identical():
    q, st, off = ps.encode_int8(_imgs(64, seed=2, scale=7.3))
    y = ps.decode_int8(q, st, off)
    devs = ["cpu"] + ([gpu.default()] if str(gpu.default()) != "cpu" else [])
    for d in devs:
        t = ps.decode_torch(torch.as_tensor(q, device=d), torch.as_tensor(st, device=d), torch.as_tensor(off, device=d))
        assert np.array_equal(t.cpu().numpy(), y), d
        batch = torch.zeros((len(q) + 2, *q.shape[1:]), dtype=torch.float32, device=d)
        dst = batch[1:-1]
        assert ps.Coded(q, st, off).to(d, out=dst) is dst
        assert np.array_equal(dst.cpu().numpy(), y), d
        assert not batch[0].any() and not batch[-1].any()


def test_cut_short_and_planned_formats(tmp_path):
    from celeris.moviejobs import truncated
    p = str(tmp_path / "Particles" / "c.npy")
    ps.write_stack(p, _imgs(10), APIX, "int8")
    assert ps.check_stack(p) and not truncated(p)
    with open(p, "r+b") as f:
        f.truncate(os.path.getsize(p) - 100)
    assert not ps.check_stack(p) and truncated(p)
    with pytest.raises(ValueError, match="cut short"):
        ps.read_images(p)
    with pytest.raises((ValueError, OSError)):                        # numpy refuses it as well (Windows: the mapping)
        np.load(p, mmap_mode="r")
    assert "int8-zstd" in ps.FORMATS and not ps.PLANNED
    for bad in ("jpeg", "int4"):
        with pytest.raises(ValueError):
            ps.check_format(bad)
        with pytest.raises(ValueError):
            ps.write_stack(str(tmp_path / "x.npy"), _imgs(2), APIX, bad)
        with pytest.raises(ValueError):
            ps.set_project_format(str(tmp_path), bad)

    class J:
        params = dict(particle_format="int4")
    with pytest.raises(ValueError):
        ps.job_format(J())                                            # never silently another format
    z = str(tmp_path / "Particles" / "c.i8z")
    ps.write_stack(z, _imgs(10), APIX, "int8-zstd")
    assert ps.check_stack(z) and not truncated(z)
    with open(z, "r+b") as f:
        f.truncate(os.path.getsize(z) - 10)
    assert not ps.check_stack(z) and truncated(z)
    with pytest.raises(ValueError, match="cut short"):
        ps.read_images(z)


# ------------------------------------------------------------------------------------------------ int8-zstd codec
def _bindings():
    """(name, (compress, decompress)) of every zstd binding installed here."""
    out = []
    try:
        import zstandard as zs
        out.append(("zstandard", (lambda b: zs.ZstdCompressor(level=3).compress(b),
                                  lambda b, size=-1: zs.ZstdDecompressor().decompress(b, max_output_size=max(size, 0)))))
    except ImportError:
        pass
    try:
        from compression import zstd as z
        out.append(("compression.zstd", (lambda b: z.compress(b, 3), lambda b, size=-1: z.decompress(b))))
    except ImportError:
        pass
    try:
        import imagecodecs as ic
        if hasattr(ic, "zstd_decode"):
            out.append(("imagecodecs", (lambda b: ic.zstd_encode(b, level=3), lambda b, size=-1: ic.zstd_decode(b))))
    except ImportError:
        pass
    return out


@pytest.mark.skipif(not _bindings(), reason="no zstd library")
def test_zstd_codec_lossless_over_int8_and_numpy_reader(tmp_path):
    x = _imgs(41, seed=4)
    x[5, 3:6, 3:6] += 300.0                                          # a widened step survives too
    a, z = str(tmp_path / "A" / "Particles" / "m.npy"), str(tmp_path / "Particles" / "m.i8z")
    ps.write_stack(a, x, APIX, "int8")
    assert ps.write_stack(z, x, APIX, "int8-zstd") == "int8-zstd"
    assert ps.codec_of(z).name == "int8-zstd" and ps.is_compact(z) and ps.ext_for("int8-zstd") == ".i8z"
    ya, yz = ps.read_images(a), ps.read_images(z)
    assert np.array_equal(ya, yz)                                    # lossless over int8: the same codes
    assert os.path.getsize(z) < 0.9 * os.path.getsize(a)
    dec = _bindings()[0][1][1]                                       # the docstring's reader: numpy + zstd alone
    with open(z, "rb") as f:
        head, table, ends = np.load(f), np.load(f), np.load(f)
        base = f.tell()
        i = 17
        f.seek(base + int(ends[i - 1]))
        q = np.frombuffer(dec(f.read(int(ends[i] - ends[i - 1]))), np.int8).reshape(BOX, BOX)
    assert list(head) == [1, 41, BOX, 1]
    assert np.array_equal(q * table["scale"][i] + table["offset"][i], yz[i])
    rows = np.array([40, 3, 7, 3, 0, 1, 2])
    assert np.array_equal(ps.read_images(z, rows), ya[rows])
    with ps.open_stack(z) as s:
        assert (s.n, s.box, s.kind) == (41, BOX, "int8-zstd") and s.nbytes_per_image > 0
        assert np.array_equal(s.read(slice(10, 20)), ya[10:20])
    m = json.load(open(tmp_path / "Particles" / ps.META, encoding="utf-8"))
    assert m["codec"] == "int8-zstd" and "zstd" in m["read"]
    ps.write_stack(str(tmp_path / "Particles" / "e.i8z"), np.zeros((0, BOX, BOX), np.float32), APIX, "int8-zstd")
    assert ps.stack_shape(str(tmp_path / "Particles" / "e.i8z")) == (0, BOX)
    w = ps.StackWriter(str(tmp_path / "Particles" / "w.i8z"), 41, BOX, APIX, "int8-zstd")
    w.put(np.arange(20, 41), x[20:])
    w.put(np.arange(20), x[:20])
    w.close()
    assert np.array_equal(ps.read_images(str(tmp_path / "Particles" / "w.i8z")), ya)
    with pytest.raises(ValueError):
        ps.StackWriter(str(tmp_path / "Particles" / "w.npy"), 2, BOX, APIX, "int8-zstd")


@pytest.mark.skipif(not _bindings(), reason="no zstd library")
def test_zstd_frames_of_any_binding_read_by_any(tmp_path, monkeypatch):
    x = _imgs(9, seed=6)
    want = None
    for wname, wpair in _bindings():
        p = str(tmp_path / f"{wname}.i8z")
        monkeypatch.setattr(ps, "_ZSTD", wpair)
        ps.write_stack(p, x, APIX, "int8-zstd")
        for rname, rpair in _bindings():
            monkeypatch.setattr(ps, "_ZSTD", rpair)
            y = ps.read_images(p, [8, 0, 4])
            want = y if want is None else want
            assert np.array_equal(y, want), (wname, rname)


def test_no_zstd_library_is_a_clear_error(monkeypatch):
    import builtins
    real = builtins.__import__

    def no_zstd(name, *a, **k):
        if name in ("zstandard", "compression", "imagecodecs"):
            raise ImportError(name)
        return real(name, *a, **k)
    monkeypatch.setattr(ps, "_ZSTD", None)
    monkeypatch.setattr(builtins, "__import__", no_zstd)
    with pytest.raises(RuntimeError, match="pip install zstandard"):
        ps.zstd_codec()


@pytest.mark.parametrize("fmt", ["int8", "int8-zstd"])
def test_codes_decoded_on_the_device_as_on_the_cpu(tmp_path, fmt):
    """Stack.read(native16=True) of a compact stack = the codes; engine._on_device decodes them where the loader
    runs, mixed with float16 MRC pieces, the same float32 values as read(); a sign is applied exactly."""
    from celeris.engine import _on_device
    if fmt == "int8-zstd" and not _bindings():
        pytest.skip("no zstd library")
    x = _imgs(23, seed=7, scale=5.0)
    p = str(tmp_path / "Particles" / f"s{ps.ext_for(fmt)}")
    m = str(tmp_path / "Particles" / "s.mrcs")
    ps.write_stack(p, x, APIX, fmt)
    ps.write_stack(m, x[:5], APIX, "mrcs")
    rows = np.array([3, 1, 22, 9, 9, 0])
    with ps.open_stack(p) as s:
        c = s.read(rows, native16=True)
        f = s.read(rows)
    assert isinstance(c, ps.Coded) and c.q.dtype == np.int8 and len(c) == len(rows)
    assert np.array_equal(c.decode(), f)
    with ps.open_stack(m) as s:
        h = s.read(None, native16=True)
    assert h.dtype == np.float16
    sg = np.array([1, -1, 1, -1, 1, 1], np.float32)
    assert np.array_equal(c.negate(sg).decode(), f * sg[:, None, None])
    devs = ["cpu"] + ([gpu.default()] if str(gpu.default()) != "cpu" else [])
    want = np.concatenate([f, h.astype(np.float32), f])
    for d in devs:
        for step in (4, 7, 100):
            got = torch.cat(list(_on_device([c, h, c], d, step))).cpu().numpy()
            assert got.dtype == np.float32 and np.array_equal(got, want), (d, step)


@pytest.mark.parametrize("fmt", ["mrcs", "int8"])
def test_stack_writer_in_parts(tmp_path, fmt):
    x = _imgs(30, seed=3)
    p = str(tmp_path / "Particles" / f"w{ps.ext_for(fmt)}")
    w = ps.StackWriter(p, 30, BOX, APIX, fmt)
    w.put(np.arange(15, 30), x[15:])
    w.put(np.arange(15), x[:15])
    w.close()
    y = ps.read_images(p)
    assert np.abs(y - x).max() < 0.05 * x.std()
    assert not [f for f in os.listdir(os.path.dirname(p)) if ".tmp" in f]
    w = ps.StackWriter(str(tmp_path / f"a{ps.ext_for(fmt)}"), 3, BOX, APIX, fmt)
    w.abort()
    assert not [f for f in os.listdir(tmp_path) if f.startswith("a")]


def test_to_mrcs_and_names(tmp_path):
    import mrcfile
    x = _imgs(5)
    p = str(tmp_path / "Particles" / "s.npy")
    ps.write_stack(p, x, APIX, "int8")
    d = ps.to_mrcs(p, str(tmp_path / "s.mrcs"))
    with mrcfile.open(d, permissive=True) as m:
        assert m.data.shape == (5, BOX, BOX) and float(m.voxel_size.x) == pytest.approx(APIX)
        assert np.allclose(m.data.astype(np.float32), ps.read_images(p), atol=5e-3)
    assert ps.mrcs_name("a/b.npy") == "b.mrcs" and ps.mrcs_name("b.mrc") == "b.mrcs" and ps.mrcs_name("b.mrcs") == "b.mrcs"
    n = ps.image_names_as_mrc(["000002@Particles/s.npy", "000001@x.mrcs"], str(tmp_path / "out"), str(tmp_path))
    assert n[0].startswith("000002@") and n[0].endswith("s.mrcs") and os.path.exists(n[0].split("@", 1)[1])
    assert n[1] == "000001@x.mrcs"


# ---------------------------------------------------------------------------------------------- project and jobs
MICS, PER = 3, 12


def _movies(prj, tmp):
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    files = []
    for i in range(MICS):
        f = tmp / "raw" / f"m_{i}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"m" * 512 + bytes([i]) * 64)
        files.append(str(f))
    imp = prj.import_movies(files)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, bin=1, dose_total=40, figures="none"))
    mids = [int(m) for m in prj.movies().set_index("path").loc[files]["id"]]
    for i, mid in enumerate(mids):
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), APIX, (2048, 2048),
                           pp.CTFFit(15000.0 + 100 * i, 14000.0 + 100 * i, 30.0, 4.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    return mc, mids


def _extract(prj, mc, mids, label, rng, xs=None, fmt="project"):
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=BOX, out_apix=APIX, box_a_used=BOX * APIX, particle_a=30.0,
                                     dark=False, picks=0, dtype="float16", particle_format=fmt), [mc], label)
    xs = 200.0 + 60 * np.arange(PER) if xs is None else xs
    uids, imgs = [], []
    for k, mid in enumerate(mids):
        xy = np.stack([xs, np.full(len(xs), 400.0 + 10 * k)], 1)
        im = (rng.normal(size=(len(xs), BOX, BOX)) + 0.5).astype(np.float32)
        uids.append(prj.add_particles(ex, mid, xy, im, APIX, columns=dict(score=np.arange(len(xs)) + 10.0 * k),
                                      dtype="float16"))
        imgs.append(im)
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=sum(map(len, uids)), box=BOX))
    return prj.job(ex.id), np.concatenate(uids), np.concatenate(imgs)


@pytest.fixture(scope="module")
def P(tmp_path_factory):
    from celeris.project import Project
    tmp = tmp_path_factory.mktemp("pstore")
    prj = Project(str(tmp / "prj"))
    rng = np.random.default_rng(0)
    mc, mids = _movies(prj, tmp)
    ps.set_project_format(prj, "mrcs")                       # (a project made before int8-zstd became the default)
    assert ps.project_format(prj) == "mrcs"
    old, uo, io = _extract(prj, mc, mids, "mrc", rng)
    ps.set_project_format(prj, "int8")
    assert ps.project_format(prj) == "int8"
    new, un, inw = _extract(prj, mc, mids, "int8", rng, xs=900.0 + 60 * np.arange(PER))
    zst, uz, iz = _extract(prj, mc, mids, "zst", rng, xs=1200.0 + 60 * np.arange(PER), fmt="int8-zstd")   # its own
    return dict(prj=prj, tmp=tmp, mc=mc, mids=mids, old=old, new=new, uo=uo, un=un, io=io, inw=inw, zst=zst, uz=uz,
                iz=iz)


def test_jobs_record_the_format_and_write_it(P):
    prj, old, new = P["prj"], P["old"], P["new"]
    assert old.params["particle_format"] == "mrcs" and new.params["particle_format"] == "int8"
    assert P["zst"].params["particle_format"] == "int8-zstd"           # a job's own setting over the project's
    p_old, p_new = prj.particles(old), prj.particles(new)
    assert p_old["stack"].str.endswith(".mrcs").all() and p_new["stack"].str.endswith(".npy").all()
    assert prj.particles(P["zst"])["stack"].str.endswith(".i8z").all()
    for given, stored in (("project", "int8"), ("mrcs", "mrcs"), (None, "int8")):
        j = prj.new_job("Extract", dict(micrographs=P["mc"].id, **({} if given is None else
                                                                    dict(particle_format=given))), [P["mc"]], "f")
        assert j.params["particle_format"] == stored, given
        prj.set_status(j, "cancelled", {})
    with pytest.raises(ValueError):
        prj.new_job("Extract", dict(micrographs=P["mc"].id, particle_format="int4"), [P["mc"]], "bad")
    from celeris import jobspec, pipeline as pl
    assert jobspec.params_of(pl.ExtractSettings())["particle_format"] == "project"
    assert os.path.exists(os.path.join(new.data_path, "Particles", ps.META))
    legacy = prj.new_job("Extract", dict(micrographs=P["mc"].id), [P["mc"]], "legacy")
    prj.update_params(legacy, particle_format=None)
    assert ps.job_format(prj.job(legacy.id)) == "mrcs"                # (a job made before the setting)
    prj.set_status(legacy, "cancelled", {})
    sz = lambda j: sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(os.path.join(j.data_path, "Particles"))  # noqa: E731
                       for f in fs if f.endswith((".npy", ".mrcs", ".i8z")))
    assert sz(new) < 0.6 * sz(old)                                   # half of float16 (+ headers)
    assert sz(P["zst"]) < sz(new)                                    # (noise compresses least: ~1.1x over int8)


def test_every_reader_reads_both(P):
    from celeris.export import job_source
    from celeris.jobview import particle_gallery
    from celeris.extractview import particle_png
    prj = P["prj"]
    for j, imgs, uid in ((P["old"], P["io"], P["uo"]), (P["new"], P["inw"], P["un"]), (P["zst"], P["iz"], P["uz"])):
        src = job_source(j.path)
        got = src.read_all()
        o = np.argsort(uid)
        k = o[np.searchsorted(uid[o], src.parts["celUid"].to_numpy())]
        assert np.abs(got - imgs[k]).max() < 0.06, j.name           # float16 / int8 rounding of sd-1 noise
        assert src.bytes_read > 0
        native = [d for _, d in src.chunks(native16=True)]
        assert all(isinstance(d, ps.Coded) if ps.is_compact(prj.particles(j)["stack"].iloc[0]) else
                   d.dtype in (np.float16, np.float32) for d in native)
        p = prj.particles(j, ["uid", "slice"])
        r = ps.read_rows(p["stack"].map(prj.abs), p["slice"], p.get("sign"))
        k = o[np.searchsorted(uid[o], p["uid"].to_numpy())]
        assert np.abs(r - imgs[k]).max() < 0.06
        assert particle_gallery(prj, j, n=5)["tiles"]
        assert particle_png(prj, j, prj.movie(int(p["movie_id"].iloc[0]))["stem"], str(int(p["uid"].iloc[0])))[:4] \
            == b"\x89PNG"


def test_sign_column_on_compact_files(P):
    """An import read in place (stacks.json, protein dark: sign -1) whose file is a compact stack."""
    prj, new = P["prj"], P["new"]
    p = prj.particles(new, ["uid", "slice", "x_a", "y_a"])
    f0 = prj.abs(p["stack"].iloc[0])
    rows = p[p["stack"] == p["stack"].iloc[0]]
    ex = prj.new_job("Extract", dict(micrographs=P["mc"].id, box=BOX, out_apix=APIX, box_a_used=BOX * APIX,
                                     particle_a=30.0, imported=True, picks=0), [P["mc"]], "inplace")
    cols = dict(uid=rows["uid"].to_numpy(), x_a=rows["x_a"].to_numpy(np.float32), y_a=rows["y_a"].to_numpy(np.float32),
                slice=rows["slice"].to_numpy(np.uint32), stack_id=np.zeros(len(rows), np.uint32),
                score=np.ones(len(rows), np.float32))
    prj.write_particles(ex, rows["movie_id"].to_numpy(), cols, BOX, APIX, stacks=[f0], sign=-1.0)
    prj.set_status(ex, "finished", dict(particles=len(rows)))
    from celeris.export import job_source
    src = job_source(prj.job(ex.id).path)
    got = src.read_all()
    want = -ps.read_images(f0, rows["slice"].to_numpy())
    o = np.argsort(rows["uid"].to_numpy())
    k = o[np.searchsorted(rows["uid"].to_numpy()[o], src.parts["celUid"].to_numpy())]
    assert np.array_equal(got, want[k])
    q = prj.particles(prj.job(ex.id), ["uid", "slice"])
    assert (q["sign"] == -1).all() and np.array_equal(ps.read_rows(q["stack"], q["slice"], q["sign"]), -ps.read_images(f0, q["slice"].to_numpy()))


@pytest.mark.skipif(os.name == "nt", reason="a lane's mapped folders are POSIX paths (a Linux node)")
def test_imported_stacks_on_a_mapped_cluster_node(P, monkeypatch):
    """An import read in place lists its image files by the dashboard machine's absolute paths (stacks.json); a node of
    a lane whose path_map moves that folder reads them under its own folder (Project.particles -> Project.abs)."""
    from celeris import lanepaths
    from celeris.export import job_source
    prj, old = P["prj"], P["old"]
    p = prj.particles(old, ["uid", "slice", "x_a", "y_a"])
    rows = p[p["stack"] == p["stack"].iloc[0]]
    dash, node = str(P["tmp"] / "dash_stacks"), str(P["tmp"] / "node_stacks")
    os.makedirs(dash, exist_ok=True)
    f0 = os.path.join(dash, "imported.mrcs")
    shutil.copyfile(prj.abs(rows["stack"].iloc[0]), f0)
    ex = prj.new_job("Extract", dict(micrographs=P["mc"].id, box=BOX, out_apix=APIX, box_a_used=BOX * APIX,
                                     particle_a=30.0, imported=True, picks=0), [P["mc"]], "mapped")
    cols = dict(uid=rows["uid"].to_numpy(), x_a=rows["x_a"].to_numpy(np.float32), y_a=rows["y_a"].to_numpy(np.float32),
                slice=rows["slice"].to_numpy(np.uint32), stack_id=np.zeros(len(rows), np.uint32),
                score=np.ones(len(rows), np.float32))
    prj.write_particles(ex, rows["movie_id"].to_numpy(), cols, BOX, APIX, stacks=[f0])
    prj.set_status(ex, "finished", dict(particles=len(rows)))
    want = ps.read_images(f0, rows["slice"].to_numpy())
    assert (prj.particles(prj.job(ex.id), ["uid"])["stack"] == f0).all()             # no path_map: as written
    os.rename(dash, node)                                                            # only the nodes' folder exists
    monkeypatch.setenv(lanepaths.ENV, json.dumps([[dash, node]]))
    q = prj.particles(prj.job(ex.id), ["uid", "slice"])
    assert (q["stack"] == os.path.join(node, "imported.mrcs")).all()
    got = job_source(prj.job(ex.id).path).read_all()
    assert got.shape == want.shape and np.allclose(np.sort(got.ravel()), np.sort(want.ravel()))


def test_mixed_join_written_in_the_jobs_format(P):
    from celeris import jobs
    from celeris.particlesets import run_particlesets
    prj = P["prj"]
    j = jobs.new_job(prj, "ParticleSets", {"particles": [P["old"].id, P["new"].id]}, dict(stacks="write", n_stacks=2))
    assert j.params["particle_format"] == "int8"
    run_particlesets(prj, j, log=lambda *a: None)
    s = prj.summary_of(j)
    ex = prj.job([x for x in prj.jobs().itertuples() if x.type == "Extract" and "stacks" in x.name][-1].id)
    assert ex.params["particle_format"] == "int8"
    p = prj.particles(ex, ["uid", "slice"])
    assert len(p) == 2 * MICS * PER and p["stack"].str.endswith(".npy").all(), s
    allu = np.concatenate([P["uo"], P["un"]])
    alli = np.concatenate([P["io"], P["inw"]])
    o = np.argsort(allu)
    k = o[np.searchsorted(allu[o], p["uid"].to_numpy())]
    assert np.abs(ps.read_rows(p["stack"], p["slice"], p.get("sign")) - alli[k]).max() < 0.1   # (twice rounded)


def test_storage_and_purge(P):
    from celeris import storage
    prj, new = P["prj"], P["new"]
    stray = os.path.join(new.data_path, "other.npy")
    np.save(stray, np.zeros(3))
    assert storage._kind(("Particles",), "x.npy", "Extract", True) == "particles"
    assert storage._kind((), "other.npy", "Extract", True) == "other"
    row = prj.disk().set_index("job").loc[new.name]
    assert row["purgeable_gb"] * 1e9 >= 0.9 * sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in
                                                  os.walk(os.path.join(new.data_path, "Particles"))
                                                  for f in fs if f.endswith(".npy")) - 1e6
    gone = prj.purge(new)
    assert gone > 0 and os.path.exists(stray)
    assert not [f for _, _, fs in os.walk(os.path.join(new.data_path, "Particles")) for f in fs if f.endswith(".npy")]
    assert storage._kind(("Particles",), "x.i8z", "Extract", True) == "particles"
    z, _, _ = _extract(prj, P["mc"], P["mids"], "zpurge", np.random.default_rng(9), xs=2100.0 + 60 * np.arange(PER),
                       fmt="int8-zstd")
    files = lambda: [f for _, _, fs in os.walk(os.path.join(z.data_path, "Particles")) for f in fs  # noqa: E731
                     if f.endswith(".i8z")]
    assert len(files()) == MICS
    assert prj.purge(z) > 0 and not files()


def test_catalog_rebuild_finds_compact_stacks(tmp_path):
    """catalogdb.rebuild (project.db lost) finds each job's .npy / .i8z stacks as it finds .mrcs ones."""
    from celeris import catalogdb
    from celeris.project import Project
    prj = Project(str(tmp_path / "prj"))
    mc, mids = _movies(prj, tmp_path)
    rng = np.random.default_rng(3)
    jobs_ = [_extract(prj, mc, mids, f, rng, fmt=f)[0] for f in ("mrcs", "int8", "int8-zstd")]
    os.remove(prj.db_path)
    for x in ("-wal", "-shm"):
        if os.path.exists(prj.db_path + x):
            os.remove(prj.db_path + x)
    rep = catalogdb.rebuild(prj.root, log=lambda *a: None, wait_s=0.5)
    assert rep["status"] == "rebuilt" and rep["rows"]["chunks"] == 3 * MICS, rep
    q = Project(prj.root)
    for j, ext in zip(jobs_, (".mrcs", ".npy", ".i8z")):
        p = q.particles(q.job(j.id), ["uid", "slice"])
        assert len(p) == MICS * PER and p["stack"].str.endswith(ext).all(), ext
        assert ps.read_rows(p["stack"].map(q.abs), p["slice"]).shape == (MICS * PER, BOX, BOX)


@pytest.mark.parametrize("fmt", ["int8", "int8-zstd"])
def test_exports_name_mrc_files(tmp_path_factory, fmt):
    """ExportParticles and export.export of a compact extraction: .star / .cs name MRC stacks holding the values."""
    import mrcfile
    from celeris import export, jobs
    from celeris.exportjob import run_exportparticles
    from celeris.project import Project
    from celeris.star import read_star
    tmp = tmp_path_factory.mktemp("pstore_export")
    prj = Project(str(tmp / "prj"))
    ps.set_project_format(prj, fmt)
    mc, mids = _movies(prj, tmp)
    ex, uid, imgs = _extract(prj, mc, mids, "x", np.random.default_rng(1))
    assert prj.particles(ex)["stack"].str.endswith(ps.ext_for(fmt)).all()
    j = jobs.new_job(prj, "ExportParticles", {"particles": ex.id}, dict(format="both"))
    run_exportparticles(prj, j, log=lambda *a: None)
    s = prj.summary_of(j)
    b = read_star(prj.abs(s["files"]["relion"]))
    names = b["particles"]["rlnImageName"].astype(str)
    assert names.str.endswith(".mrcs").all()
    out = os.path.dirname(prj.abs(s["files"]["relion"]))
    i0, f0 = names.iloc[0].split("@", 1)
    with mrcfile.open(f0 if os.path.isabs(f0) else os.path.join(out, f0), permissive=True) as m:
        assert m.data.dtype in (np.float16, np.float32)
        p = prj.particles(ex, ["uid", "slice"])
        want = ps.read_images(prj.abs(p["stack"].iloc[0]))
        assert np.abs(m.data.astype(np.float32)[: len(want)] - want).max() < 5e-3 * float(np.abs(want).max()) + 1e-3
    assert s["stacks"].startswith("written as MRC")
    cs = np.load(prj.abs(s["files"]["cryosparc_cs"]))
    assert all(x.decode().endswith(".mrcs") for x in cs["blob/path"])
    star = export.export(prj, ex, "relion")
    n2 = read_star(star)["particles"]["rlnImageName"].astype(str)
    assert n2.str.endswith(".mrcs").all()
    f = n2.iloc[0].split("@", 1)[1]
    assert os.path.exists(f if os.path.isabs(f) else prj.abs(f))
    c = np.load(export.export(prj, ex, "cryosparc"))
    assert all(x.decode().endswith(".mrcs") and os.path.exists(x.decode()) for x in c["blob/path"])


def _export_project(tmp_path_factory, name):
    from celeris.project import Project
    tmp = tmp_path_factory.mktemp(name)
    prj = Project(str(tmp / "prj"))
    ps.set_project_format(prj, "int8")
    mc, mids = _movies(prj, tmp)
    ex, uid, imgs = _extract(prj, mc, mids, "x", np.random.default_rng(2))
    return prj, ex, tmp


def _modes(folder):
    import mrcfile
    out = []
    for d, _, fs in os.walk(folder):
        for f in fs:
            if f.endswith(".mrcs"):
                with mrcfile.open(os.path.join(d, f), header_only=True, permissive=True) as m:
                    out.append(int(m.header.mode))
    return out


def test_export_particles_writes_mrc_into_the_export_unless_kept(tmp_path_factory):
    """ExportParticles: MRC copies go to the export folder only (no copy in the project's data), the summary says
    how many GB and where; keep_mrc keeps them in the extraction's data/NNN/stacks_mrc (reused, linked from the
    export); precision float32."""
    from celeris import jobs
    from celeris.exportjob import run_exportparticles
    prj, ex, tmp = _export_project(tmp_path_factory, "pstore_exp2")
    cache = os.path.join(ex.data_path, ps.CACHE)
    dest = tmp / "outside"
    j = jobs.new_job(prj, "ExportParticles", {"particles": ex.id}, dict(format="relion", out_dir=str(dest)))
    run_exportparticles(prj, j, log=lambda *a: None)
    s = prj.summary_of(j)
    assert s["mrc_files"] == MICS and s["mrc_bytes"] > 0 and not s["mrc_kept"] and s["mrc_precision"] == "float16"
    assert os.path.realpath(prj.abs(s["mrc_folder"])) == os.path.realpath(dest / "stacks")
    assert any("GB in" in n for n in s["notes"]) and not os.path.exists(cache)
    assert sorted(_modes(dest / "stacks")) == [12] * MICS                          # float16
    j2 = jobs.new_job(prj, "ExportParticles", {"particles": ex.id}, dict(format="relion", out_dir=str(tmp / "o32"),
                                                                           precision="float32"))
    run_exportparticles(prj, j2, log=lambda *a: None)
    assert sorted(_modes(tmp / "o32" / "stacks")) == [2] * MICS
    with pytest.raises(ValueError):
        jobs.new_job(prj, "ExportParticles", {"particles": ex.id}, dict(precision="float8"))
    for k in (1, 2):                                 # kept: written once, reused the second time, linked from the export
        jk = jobs.new_job(prj, "ExportParticles", {"particles": ex.id}, dict(format="both", keep_mrc=True,
                                                                               out_dir=str(tmp / f"k{k}")))
        run_exportparticles(prj, jk, log=lambda *a: None)
        sk = prj.summary_of(jk)
        assert sk["mrc_kept"] and (sk["mrc_written"], sk["mrc_reused"]) == ((MICS, 0) if k == 1 else (0, MICS)), sk
        assert len([f for f in os.listdir(cache) if f.endswith(".mrcs")]) == MICS
        linked = [os.path.realpath(tmp / f"k{k}" / "stacks" / f) for f in os.listdir(tmp / f"k{k}" / "stacks")]
        assert all(x.startswith(os.path.realpath(cache)) for x in linked)
    jc = jobs.new_job(prj, "ExportParticles", {"particles": ex.id}, dict(format="relion", keep_mrc=True, stacks="copy",
                                                                           out_dir=str(tmp / "kc")))
    run_exportparticles(prj, jc, log=lambda *a: None)
    assert "mrc_copied_gb" in prj.summary_of(jc) and not any(os.path.islink(tmp / "kc" / "stacks" / f)
                                                                for f in os.listdir(tmp / "kc" / "stacks"))


def test_export_function_destination_cache_and_precision(tmp_path_factory):
    import mrcfile
    from celeris import export
    from celeris.star import read_star
    prj, ex, tmp = _export_project(tmp_path_factory, "pstore_exp3")
    rep = {}
    star = export.export(prj, ex, "relion", report=rep)
    folder = os.path.join(os.path.dirname(star), "stacks_mrc")
    assert rep["mrc_files"] == MICS and rep["mrc_folder"] == folder and _modes(folder) == [12] * MICS
    assert not os.path.exists(os.path.join(ex.data_path, ps.CACHE))
    rep = {}
    star = export.export(prj, ex, "relion", precision="float32", mrc_dir=str(tmp / "m32"), report=rep)
    names = read_star(star)["particles"]["rlnImageName"].astype(str)
    assert all(x.split("@", 1)[1].startswith(str(tmp / "m32")) for x in names) and _modes(tmp / "m32") == [2] * MICS
    rep = {}
    cs = export.export(prj, ex, "cryosparc", keep_mrc=True, report=rep)
    assert rep["mrc_kept"] and len(_modes(os.path.join(ex.data_path, ps.CACHE))) == MICS
    c = np.load(cs)
    i, f = int(c["blob/idx"][0]), c["blob/path"][0].decode()
    f = f if os.path.isabs(f) else prj.abs(f)
    with mrcfile.open(f, permissive=True) as m:
        p = prj.particles(ex, ["uid", "slice"])
        src = prj.abs(p["stack"][p["stack"].map(lambda x: ps.mrcs_name(x) == os.path.basename(f))].iloc[0])
        assert np.abs(m.data[i].astype(np.float32) - ps.read_images(src, [i])[0]).max() < 0.01
    with pytest.raises(ValueError):
        export.export(prj, ex, "relion", precision="int8")


def test_kept_mrc_is_a_cache_the_storage_card_clears_and_purge_removes(tmp_path_factory):
    from celeris import export, storage
    prj, ex, tmp = _export_project(tmp_path_factory, "pstore_exp4")
    export.export(prj, ex, "relion", keep_mrc=True)
    cache = os.path.join(ex.data_path, ps.CACHE)
    assert storage._kind((ps.CACHE,), "x.mrcs", "Extract", True) == "caches"
    assert cache in storage.cache_dirs(prj, ex)
    r = storage.clear_caches(prj, [ex.id])
    assert r["files"] == MICS and not _modes(cache)
    export.export(prj, ex, "relion", keep_mrc=True)
    assert len(_modes(cache)) == MICS
    prj.purge(ex)
    assert not _modes(cache)


def test_api_particles_mrc_and_format_column(tmp_path_factory):
    import celeris as cel
    prj, ex, tmp = _export_project(tmp_path_factory, "pstore_api")
    r = cel.open(prj.root).job(ex.id)
    d = r.particles()
    assert (d["stack_format"] == "int8").all() and d["image"].str.endswith(".npy").all()
    m = r.particles(mrc_dir=str(tmp / "for_cryodrgn"))
    assert (m["stack_format"] == "mrcs").all() and m["image"].str.endswith(".mrcs").all()
    i, f = m["image"].iloc[5].split("@", 1)
    assert f.startswith(str(tmp / "for_cryodrgn"))
    import mrcfile
    with mrcfile.open(f, permissive=True) as h:
        want = ps.read_images(d["stack_path"].iloc[5], [int(i) - 1])[0]
        assert np.abs(h.data[int(i) - 1].astype(np.float32) - want).max() < 0.01
    assert r.export("relion", precision="float32", mrc_dir=str(tmp / "api32")).endswith(".star")
    assert _modes(tmp / "api32") == [2] * MICS


def test_deposition_names_mrc_stacks(tmp_path_factory):
    """EMPIAR gets compact stacks as MRC: an ExportParticles job's stacks when there are, else written into the
    deposition folder (or named there, not written, when asked not to)."""
    from celeris import deposition as dep
    from celeris import jobs
    from celeris.exportjob import run_exportparticles
    prj, ex, tmp = _export_project(tmp_path_factory, "pstore_dep")
    p = prj.particles(ex, ["uid"])
    n = len(p)
    rj = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "final")
    prj.table(rj, "particles").write(dict(uid=p["uid"].to_numpy(), rot=np.zeros(n), tilt=np.full(n, 90.0), psi=np.zeros(n),
                                          shift_x_a=np.zeros(n), shift_y_a=np.zeros(n), half=(np.arange(n) % 2).astype(np.uint8),
                                          fit=np.ones(n, np.float32), used=np.ones(n, bool)), p["movie_id"].to_numpy())
    prj.set_status(rj, "finished", dict(particles=n, resolution_a=8.0))
    entries = [dict(jobs=[], src=prj.job(rj.id))]
    sets, rows, notes = dep.empiar_imagesets(prj, entries, sizes=True, mrc_dir=None)
    row = [r for r in rows if r["slot"].startswith("image set: particles")][0]
    assert row["path"].endswith("*.mrcs") and "not written yet" in row["note"]
    pset = [x for x in sets if x["directory"] == "/data/particles"][0]
    assert pset["header_format"] == pset["data_format"] == "('T2', '')" and "OTHER" not in pset["voxel_type"]
    out = str(tmp / "dep" / dep.OUT_PARTICLES)
    sets, rows, notes = dep.empiar_imagesets(prj, entries, sizes=True, mrc_dir=out, precision="float32")
    row = [r for r in rows if r["slot"].startswith("image set: particles")][0]
    assert row["path"].startswith(out) and row["path"].endswith("*.mrcs") and row["bytes"] > 0 and _modes(out) == [2] * MICS
    pset = [x for x in sets if x["directory"] == "/data/particles"][0]
    assert pset["voxel_type"] == "('T7', '')"
    j = jobs.new_job(prj, "ExportParticles", {"particles": rj.id}, dict(format="relion"))
    run_exportparticles(prj, j, log=lambda *a: None)
    sets, rows, notes = dep.empiar_imagesets(prj, entries, sizes=True, mrc_dir=str(tmp / "dep2"))
    row = [r for r in rows if r["slot"].startswith("image set: particles")][0]
    assert os.path.normpath(row["path"]).startswith(os.path.normpath(os.path.join(prj.job(j.id).path, "export", "stacks"))) and not os.path.exists(tmp / "dep2")
    assert any("export" in n for n in notes)


@pytest.mark.parametrize("fmt", ["project", "int8-zstd"])
def test_resume_redoes_a_cut_short_stack(P, fmt):
    from celeris.pipeline import verify_tail
    prj = P["prj"]
    ex, _, _ = _extract(prj, P["mc"], P["mids"], "resume", np.random.default_rng(5),
                        xs=(1500.0 if fmt == "project" else 1800.0) + 60 * np.arange(PER), fmt=fmt)
    with prj._db() as c:
        last = c.execute("SELECT movie_id, stack_path FROM chunks WHERE job_id=? ORDER BY created DESC, movie_id DESC "
                         "LIMIT 1", (ex.id,)).fetchone()
    f = prj.abs(last[1])
    with open(f, "r+b") as h:
        h.truncate(os.path.getsize(f) - 1000)
    r = verify_tail(prj, ex, log=lambda *a: None)
    assert r["redone_ids"] == [int(last[0])], r
    assert "cut short" in list(r["why"].values())[0]


@pytest.mark.skipif(os.name == "nt", reason="the scratch cache needs POSIX file locks (docs/portability.md)")
def test_scratch_staging_reads_compact_stacks(P, tmp_path, monkeypatch):
    from celeris import scratch
    from celeris.export import job_source
    for n in scratch.ENV_DIR + scratch.ENV_GB:
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setenv("CELERIS_LANES", str(tmp_path / "user_lanes.yaml"))
    monkeypatch.setattr(scratch, "_default", None)
    sd = tmp_path / "scratch"
    monkeypatch.setenv("CELERIS_SCRATCH", str(sd))
    ex, uid, imgs = _extract(P["prj"], P["mc"], P["mids"], "scr", np.random.default_rng(7), xs=2100.0 + 60 * np.arange(PER))
    with scratch.job_scope(None, "on", lambda *a: None) as s:
        src = job_source(ex.path)
        got = src.read_all()
    o = np.argsort(uid)
    k = o[np.searchsorted(uid[o], src.parts["celUid"].to_numpy())]
    assert np.abs(got - imgs[k]).max() < 0.06
    assert s.stats.copy_files == MICS
    copies = [f for _, _, fs in os.walk(sd) for f in fs if f.endswith(".npy")]
    assert len(copies) == MICS, copies
    with scratch.job_scope(None, "on", lambda *a: None) as s:        # read again: from the copies
        assert np.array_equal(job_source(ex.path).read_all(), got)
    assert s.stats.hit_files == MICS


def test_dashboard_endpoint(P):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from celeris.particlestore_api import router
    prj = P["prj"]
    app = FastAPI()
    app.include_router(router(lambda: prj))
    c = TestClient(app)
    d = c.get("/api/project/particleformat").json()
    assert d["particle_format"] == "int8" and d["formats"] == ["mrcs", "int8", "int8-zstd"] and not d["planned"]
    assert [o["name"] for o in d["options"]] == d["formats"] and all(o["title"] and o["reads"] for o in d["options"])
    assert c.post("/api/project/particleformat", json=dict(particle_format="int4")).status_code == 400
    assert c.post("/api/project/particleformat", json=dict(particle_format="int8-zstd")).json()["particle_format"] \
        == "int8-zstd"
    assert c.post("/api/project/particleformat", json=dict(particle_format="mrcs")).json()["particle_format"] == "mrcs"
    assert ps.project_format(prj) == "mrcs"
    ps.set_project_format(prj, "int8")


# ------------------------------------------------------------------------- Extract -> Class2D -> Reconstruct, both
SB, SN, SAPIX, NOISE = 40, 900, 4.0, 1.5
DEFOCUS = (12000.0, 18000.0, 24000.0)


def _object(b, n=24, seed=3):
    rng = np.random.default_rng(seed)
    c = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    v = torch.zeros(b, b, b)
    k = 0
    while k < n:
        p = rng.uniform(-10, 10, 3)
        if np.linalg.norm(p) > 10:
            continue
        v += rng.uniform(0.6, 1.2) * torch.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) / (2 * 1.6 ** 2))
        k += 1
    return v


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_chain_gives_the_same_maps_in_every_format(tmp_path_factory):
    from celeris import abinitio as ab
    from celeris import jobs
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.engine import TWO_PI, Optics, ctf_2d, freqs
    from celeris.maputil import read_mrc
    from celeris.project import Project
    from celeris.reconstruct import run_reconstruct
    dev = gpu.default()
    tmp = tmp_path_factory.mktemp("pstore_chain")
    g = torch.Generator().manual_seed(5)
    V = ab.Volume(SB, dev)
    V.set_real(_object(SB).to(dev))
    A = ab.euler_to_matrix(torch.rand(SN, generator=g) * 360 - 180,
                           torch.rad2deg(torch.arccos(torch.rand(SN, generator=g) * 2 - 1)),
                           torch.rand(SN, generator=g) * 360 - 180)
    t = (torch.rand(SN, 2, generator=g) - 0.5) * 6.0
    mic = torch.arange(SN) % len(DEFOCUS)
    ctf_p = torch.zeros(SN, 6)
    ctf_p[:, 0] = ctf_p[:, 1] = torch.tensor(DEFOCUS)[mic]
    ctf_p[:, 4], ctf_p[:, 5] = 100.0, 1
    fy, fx = freqs(SB, dev)
    c = ctf_2d(ctf_p.to(dev), Optics(300.0, 2.7, 0.1), fy, fx, SB * SAPIX)
    ph = TWO_PI / (SB * SAPIX)
    e = torch.exp(-1j * ph * (fx[None, None, :] * t[:, 0, None, None].to(dev) + fy[None, :, None] * t[:, 1, None, None].to(dev)))
    x = torch.fft.irfft2(V.project(A.to(dev)) * c * e, s=(SB, SB), norm="forward").cpu()
    x = (x / float(x.std()) + NOISE * torch.randn(x.shape, generator=g)).numpy()
    half = (torch.randperm(SN, generator=g) % 2).numpy()
    prj = Project(str(tmp / "prj"))
    movies = []
    for i in range(len(DEFOCUS)):
        f = tmp / "raw" / f"mov_{i:03d}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(np.random.default_rng(i).bytes(4096))
        movies.append(str(f))
    imp = prj.import_movies(movies)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=SAPIX, bin=1, dose_total=40, figures="none"))
    mids = list(prj.movies()["id"])
    for i, mid in enumerate(mids):
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), SAPIX, (4096, 4096),
                           pp.CTFFit(DEFOCUS[i], DEFOCUS[i], 0.0, 8.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    out = {}
    for fmt in ("mrcs", "int8", "int8-zstd"):
        ps.set_project_format(prj, fmt)
        ex = prj.new_job("Extract", dict(micrographs=mc.id, box=SB, out_apix=SAPIX, box_a_used=SB * SAPIX,
                                         particle_a=100.0, dark=True, dtype="float16"), [mc], fmt)
        uid = np.zeros(SN, np.int64)
        for i, mid in enumerate(mids):
            sel = np.flatnonzero(mic.numpy() == i)
            k = np.arange(len(sel))
            xy = np.stack([300.0 + 200.0 * (k % 40), 300.0 + 200.0 * (k // 40)], 1)
            uid[sel] = prj.add_particles(ex, mid, xy, x[sel], SAPIX, columns=dict(score=np.ones(len(sel))),
                                         dtype="float16")
        prj.consolidate(ex)
        prj.set_status(ex, "finished", dict(particles=SN, box=SB))
        assert prj.particles(ex)["stack"].str.endswith(ps.ext_for(fmt)).all()
        c2 = jobs.new_job(prj, "Class2D", {"particles": ex.id}, dict(n_classes=3, n_iter=4, min_per_class=0))
        jobs.run_class2d(prj, c2, log=lambda *a: None)
        assert prj.summary_of(c2)["particles"] == SN
        tj = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], f"truth_{fmt}")
        rr, tt, pp_ = (v.numpy() for v in ab.matrix_to_euler(A))
        prj.table(tj, "particles").write(dict(uid=uid, rot=rr, tilt=tt, psi=pp_, shift_x_a=t[:, 0].numpy(),
                                              shift_y_a=t[:, 1].numpy(), half=half.astype(np.uint8),
                                              fit=np.ones(SN, np.float32), used=np.ones(SN, bool)), mic.numpy() + mids[0])
        prj.set_status(tj, "finished", dict(resolution_a=10.0, sym="C1"))
        r = jobs.new_job(prj, "Reconstruct", {"particles": ex.id, "poses": tj.id}, dict(sharpen=False))
        run_reconstruct(prj, r, log=lambda *a: None)
        out[fmt] = (read_mrc(prj.job(r.id).find("map_nomask.mrc"))[0], prj.summary_of(r))
    a, b = out["mrcs"][0].ravel(), out["int8"][0].ravel()
    cc = float(np.corrcoef(a, b)[0, 1])
    assert cc > 0.9995, cc
    ra, rb = out["mrcs"][1]["resolution_a"], out["int8"][1]["resolution_a"]
    print(f"[particlestore] maps cc {cc:.6f}, resolution {ra} / {rb} A")
    assert abs(ra - rb) <= 0.02 * ra + 1e-6, (ra, rb)
    z = out["int8-zstd"][0].ravel()                                  # the same codes: the same map (up to the
    assert float(np.corrcoef(b, z)[0, 1]) > 0.999999                 # order of GPU sums)
    assert abs(out["int8-zstd"][1]["resolution_a"] - rb) <= 0.01 * rb


def test_new_project_defaults_to_int8_zstd_old_stays_mrcs(tmp_path):
    from celeris.project import Project
    new = Project(str(tmp_path / "new"))
    assert json.load(open(os.path.join(new.root, "project.json"), encoding="utf-8"))["particle_format"] == "int8-zstd"
    assert ps.project_format(new) == "int8-zstd"
    old = tmp_path / "old"
    old.mkdir()
    (old / "project.json").write_text(json.dumps(dict(name="old")), encoding="utf-8")      # made before the default: no key
    p_old = Project(str(old))
    assert "particle_format" not in json.load(open(old / "project.json", encoding="utf-8"))
    assert ps.project_format(p_old) == "mrcs" and ps.DEFAULT == "mrcs"


def test_new_project_format_falls_back_to_int8_without_zstd(monkeypatch):
    def none():
        raise RuntimeError("no zstd binding")
    monkeypatch.setattr(ps, "zstd_codec", none)
    logged = []
    assert ps.new_project_format(log=logged.append) == "int8"
    assert logged and "zstd" in logged[0]


def test_mrc_stack_writer_header_statistics_in_bounded_parts(tmp_path, monkeypatch):
    """StackWriter.close() called mrcfile's update_header_stats, whose standard deviation makes a temporary as large as
    the stack even memory-mapped (100,000 images of 512 px: ~98 GiB): a streamed export allocated the whole stack at
    its end. The statistics are summed over parts of at most stat_bytes; the header holds the stack's min / max /
    mean / rms."""
    import mrcfile
    g = np.random.default_rng(7)
    x = (3.0 + 2.0 * g.normal(size=(23, BOX, BOX))).astype(np.float32)
    monkeypatch.setattr(mrcfile.mrcobject.MrcObject, "update_header_stats",
                        lambda self: (_ for _ in ()).throw(AssertionError("whole-stack statistics")))
    for dt in ("float32", "float16"):
        p = str(tmp_path / f"s_{dt}.mrcs")
        w = ps.StackWriter(p, len(x), BOX, APIX, "mrcs", dtype=dt)
        w.stat_bytes = 5 * BOX * BOX * 4                   # 5 images a part
        w.put(np.arange(len(x)), x)
        w.close()
        with mrcfile.open(p, permissive=True) as f:
            d = np.asarray(f.data, np.float64)
            h = f.header
            assert np.isclose(float(h.dmin), d.min()) and np.isclose(float(h.dmax), d.max())
            assert np.isclose(float(h.dmean), d.mean(), rtol=1e-6) and np.isclose(float(h.rms), d.std(), rtol=1e-5)
    # a stack of ones with one pixel one float32 step higher: s2 / n - mean^2 cancelled to an rms of 0
    y = np.ones((7, BOX, BOX), np.float32)
    y[3, 2, 2] = np.nextafter(np.float32(1), np.float32(2))
    p = str(tmp_path / "ones.mrcs")
    w = ps.StackWriter(p, len(y), BOX, APIX, "mrcs", dtype="float32")
    w.stat_bytes = 2 * BOX * BOX * 4
    w.put(np.arange(len(y)), y)
    w.close()
    with mrcfile.open(p, permissive=True) as f:
        assert float(f.header.rms) > 0 and np.isclose(float(f.header.rms), np.asarray(f.data, np.float64).std(), rtol=1e-3)
    # a NaN in one part: the header's statistics are NaN (as update_header_stats gave), with a warning
    y[5, 1, 1] = np.nan
    p = str(tmp_path / "nan.mrcs")
    w = ps.StackWriter(p, len(y), BOX, APIX, "mrcs", dtype="float32")
    w.stat_bytes = 2 * BOX * BOX * 4
    w.put(np.arange(len(y)), y)
    with pytest.warns(RuntimeWarning, match="not finite"):
        w.close()
    with mrcfile.open(p, permissive=True) as f:
        assert np.isnan(float(f.header.dmin)) and np.isnan(float(f.header.dmax)) and np.isnan(float(f.header.rms))


def test_rows_past_the_end_of_an_mrc_stack_are_refused(tmp_path):
    """A run of rows past the end of an MRC stack was cut short without an error and read_rows broadcast the one
    image that came back: the missing particle got a copy of the last real one."""
    x = np.random.default_rng(0).normal(size=(4, 8, 8)).astype(np.float32)
    f = str(tmp_path / "s.mrcs")
    ps.write_stack(f, x, 1.0, "mrcs")
    names = np.array([f] * 2, object)
    assert np.allclose(ps.read_rows(names, np.array([2, 3])), x[2:4], atol=1e-2)
    with pytest.raises(IndexError, match="particle 5 of a stack of 4"):
        ps.read_rows(names, np.array([3, 4]))
    with ps.Stack(f) as s:
        for bad in ([4], [-1], [0, 2, 7]):
            with pytest.raises(IndexError):
                s.read(bad)


def test_a_movie_named_like_a_stack_write_keeps_its_own_stack(tmp_path):
    """Micrographs grid and grid.w2 of one folder were taken for writes of one particle stack (<stem>.w<k> names a
    stack written again): the first write of grid's particles removed grid.w2's stack. The stem stays as the file is
    named (picks and exports match on it); the two micrographs' files are kept apart."""
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.project import Project
    d = tmp_path / "s"
    d.mkdir()
    x = np.zeros((2, 8, 8), np.float32)
    ps.write_stack(str(d / "grid.w2.i8z"), x, 1.0, "int8-zstd")              # micrograph "grid.w2", first write
    other = {"grid.w2"}.__contains__
    assert ps.next_stack_path(str(d / "grid.i8z"), other) == (str(d / "grid.i8z"), [])
    assert ps.next_stack_path(str(d / "grid.w2.i8z"), other) == (str(d / "grid.w2.w3.i8z"), [str(d / "grid.w2.i8z")])
    ps.write_stack(str(d / "grid.i8z"), x, 1.0, "int8-zstd")
    assert ps.next_stack_path(str(d / "grid.i8z"), other) == (str(d / "grid.w3.i8z"), [str(d / "grid.i8z")])
    assert ps.next_stack_path(str(d / "grid.w2.i8z"), other) == (str(d / "grid.w2.w3.i8z"), [str(d / "grid.w2.i8z")])

    prj = Project(str(tmp_path / "prj"))
    files = []
    for i, n in enumerate(("grid.tif", "grid.w2.tif", "grid_w2.tif", "grid.w.tif")):
        f = tmp_path / "raw" / n
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"m" * 512 + bytes([i]) * 64)
        files.append(str(f))
    imp = prj.import_movies(files)
    mv = prj.movies().set_index("path").loc[files]
    assert sorted(mv["stem"]) == ["grid", "grid.w", "grid.w2", "grid_w2"]          # (as the files are named)
    mids = [int(m) for m in mv["id"]]
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, bin=1, dose_total=40, figures="none"))
    for mid in mids[:2]:
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), APIX, (2048, 2048),
                           pp.CTFFit(15000.0, 14000.0, 30.0, 4.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=BOX, out_apix=APIX, box_a_used=BOX * APIX, particle_a=30.0,
                                     dark=False, picks=0, dtype="float16", particle_format="int8-zstd"), [mc], "w")
    xy = np.stack([200.0 + 60 * np.arange(PER), np.full(PER, 400.0)], 1)

    def add(mid, value):
        prj.add_particles(ex, mid, xy, np.full((PER, BOX, BOX), value, np.float32) + np.eye(BOX, dtype=np.float32),
                          APIX, dtype="float16")

    def stacks():
        return {int(m): os.path.basename(s) for m, s in prj.particles(ex)[["movie_id", "stack"]].drop_duplicates()
                .itertuples(index=False)}

    def files_ok():
        return all(os.path.exists(prj.abs(s)) for s in prj.particles(ex)["stack"].unique())
    grid, gw2 = mids[0], mids[1]
    add(gw2, 1.0)
    add(grid, 2.0)                                           # (its first write: removed grid.w2's stack)
    assert stacks() == {grid: "grid.i8z", gw2: "grid.w2.i8z"} and files_ok()
    add(grid, 3.0)                                           # written again: not onto the other micrograph's name
    assert stacks() == {grid: "grid.w3.i8z", gw2: "grid.w2.i8z"} and files_ok()
    add(gw2, 4.0)                                            # (and its rewrite removed grid's)
    assert stacks() == {grid: "grid.w3.i8z", gw2: "grid.w2.w3.i8z"} and files_ok()
    add(grid, 5.0)
    assert stacks() == {grid: "grid.w4.i8z", gw2: "grid.w2.w3.i8z"} and files_ok()


def test_stack_versions_with_the_other_movies_stems_as_the_catalog_rebuild_asks(tmp_path):
    """The catalog rebuild took grid.w2's stack for the newest write of grid's (no first-write name, no other stems);
    a stem's case is ignored where another micrograph's name is tested."""
    x = np.zeros((2, 8, 8), np.float32)
    for n in ("grid.i8z", "grid.w2.i8z"):
        ps.write_stack(str(tmp_path / n), x, 1.0, "int8-zstd")
    others = {"grid.w2"}
    assert [os.path.basename(p) for _, p in ps.stack_versions(str(tmp_path / "grid.mrcs"), first=True,
                                                             taken=lambda s: s.lower() in others)] == ["grid.i8z"]
    assert ps.next_stack_path(str(tmp_path / "grid.i8z"), lambda s: s.lower() in {"grid.w3"})[0].endswith("grid.w4.i8z")
    assert ps._VERSION.search("grid.W2")


def test_zstd_reader_groups_rows_by_frame_once(tmp_path):
    """Rows in any order, repeated and from any part of the stack come back as the int8 reader gives them (the rows
    of each frame are found by one grouping, not by a mask per frame)."""
    rng = np.random.default_rng(5)
    x = rng.normal(size=(300, 16, 16)).astype(np.float32)
    ps.write_stack(str(tmp_path / "a.i8z"), x, 1.0, "int8-zstd")
    ps.write_stack(str(tmp_path / "a.npy"), x, 1.0, "int8")
    for rows in (np.arange(300), rng.permutation(300)[:120], np.array([7, 7, 3, 299, 0, 7]), np.array([], np.int64),
                 np.arange(299, -1, -1)):
        with ps.open_stack(str(tmp_path / "a.i8z")) as z, ps.open_stack(str(tmp_path / "a.npy")) as n:
            a, b = z.read(rows, native16=True), n.read(rows, native16=True)
            assert np.array_equal(a.q, b.q) and np.array_equal(a.scale, b.scale) and np.array_equal(a.offset, b.offset)
            assert np.array_equal(z.read(rows), n.read(rows))


def test_mrc_copies_prepared_in_threads_are_the_ones_path_gives(tmp_path, monkeypatch):
    """MrcCopies.prepare (an export's compact stacks written as MRC by several threads) names and writes what path()
    called stack by stack does: the same files (two stacks of one name: 2_<name>), the same images and pixel size,
    the same counts; a copy already there is reused, a stack beyond BIG_BYTES is written after the others, and path()
    afterwards writes nothing more."""
    import threading
    import mrcfile
    rng = np.random.default_rng(3)
    srcs = []
    for k, sub in enumerate(("a", "b", "a/deep", "c")):
        for name in ("m1.i8z", "m2.npy"):
            p = tmp_path / "in" / sub / name
            ps.write_stack(str(p), rng.normal(size=(5 + k, 16, 16)).astype(np.float32), 1.25,
                           "int8-zstd" if name.endswith(".i8z") else "int8")
            ps.write_meta(str(p.parent), "int8", apix=1.25, box=16)
            srcs.append(str(p))
    mrc = str(tmp_path / "plain.mrcs")
    ps.write_stack(mrc, rng.normal(size=(2, 16, 16)).astype(np.float32), 1.25)
    one, many = ps.MrcCopies(str(tmp_path / "one")), ps.MrcCopies(str(tmp_path / "many"))
    seq = [one.path(s) for s in srcs + [mrc]]
    used = set()
    real = ps.to_mrcs
    monkeypatch.setattr(ps, "to_mrcs", lambda *a, **k: (used.add(threading.get_ident()), real(*a, **k))[1])
    monkeypatch.setattr(ps.MrcCopies, "BIG_BYTES", os.path.getsize(srcs[-1]) - 1)      # (the largest stacks: alone)
    many.prepare(srcs + [mrc, srcs[0]])
    assert (len(used) > 1 or (os.cpu_count() or 1) < 2) and threading.get_ident() in used    # threads; the big here
    n_written = many.written
    par = [many.path(s) for s in srcs + [mrc]]
    assert many.written == n_written == one.written == len(srcs) and many.reused == one.reused == 0
    assert [os.path.relpath(p, tmp_path / "many") for p in par[:-1]] == \
        [os.path.relpath(p, tmp_path / "one") for p in seq[:-1]]
    assert par[-1] == seq[-1] == mrc and many.files == one.files and many.bytes == one.bytes
    assert sorted(os.listdir(tmp_path / "many")) == sorted(os.listdir(tmp_path / "one"))
    assert "2_m1.mrcs" in os.listdir(tmp_path / "many")
    for a, b in zip(seq[:-1], par[:-1]):
        with mrcfile.open(a) as fa, mrcfile.open(b) as fb:
            assert np.array_equal(fa.data, fb.data) and fa.data.dtype == fb.data.dtype
            assert float(fa.voxel_size.x) == float(fb.voxel_size.x) == pytest.approx(1.25)
    again = ps.MrcCopies(str(tmp_path / "many"))                              # copies already there: reused
    again.prepare(srcs)
    assert again.written == 0 and again.reused == len(srcs)


def test_values_in_float16s_subnormal_range_are_written_float32(tmp_path):
    """Images or maps whose values are tiny (standard deviation below 1e-5: a simulator's or another program's units)
    lie in float16's subnormal range, where its step is 6e-8 whatever the value: written as 16-bit MRC, images of sd
    1e-6 came back 1.7 % off and of sd 1e-7 17 % off (below 3e-8: all zero). fits_float16 says no, so write_stack and
    Project.write_mrc store float32; ordinary values and zeros keep float16."""
    import mrcfile
    from celeris.project import Project, fits_float16
    rng = np.random.default_rng(2)
    x = rng.normal(size=(6, 32, 32)).astype(np.float32)
    assert fits_float16(x) and fits_float16(x * 1e-3) and fits_float16(np.zeros_like(x))
    assert not fits_float16(x * 1e-6) and not fits_float16(x * 1e-8)
    tiny = x * np.float32(1e-6)
    assert ps.write_stack(str(tmp_path / "t.mrcs"), tiny, 1.0, "mrcs", "float16") == "float32"
    assert np.array_equal(ps.read_images(str(tmp_path / "t.mrcs")), tiny)
    assert ps.write_stack(str(tmp_path / "o.mrcs"), x, 1.0, "mrcs", "float16") == "float16"
    prj = Project(str(tmp_path / "p"))
    assert prj.write_mrc(str(tmp_path / "m.mrc"), tiny, 1.0, "float16") == "float32"
    with mrcfile.open(str(tmp_path / "m.mrc")) as m:
        assert m.data.dtype == np.float32 and np.array_equal(m.data, tiny)


@pytest.mark.skipif(not _bindings(), reason="no zstd library")
def test_bounded_stack_encoding_is_byte_identical(tmp_path: Path) -> None:
    # Force a final partial block and compare the file with serial compression.
    x = _imgs(129, box=256, seed=9)
    q, step, offset = ps._encode_batch(x, 256)
    table = np.empty(len(q), dtype=[("scale", "<f4"), ("offset", "<f4")])
    table["scale"], table["offset"] = step, offset
    compress = ps.zstd_codec()[0]
    frames = [compress(image.tobytes()) for image in q]
    ref = tmp_path / "serial.i8z"
    with ref.open("wb") as f:
        np.save(f, np.array([1, len(q), 256, 1], dtype=np.int64))
        np.save(f, table)
        np.save(f, np.cumsum([len(c) for c in frames], dtype=np.int64))
        f.writelines(frames)
    actual = tmp_path / "bounded.i8z"
    ps.Int8Zstd().write(str(actual), x)
    assert actual.read_bytes() == ref.read_bytes()


@pytest.mark.skipif(not _bindings() or not hasattr(os, "pread"), reason="requires zstd and pread")
def test_parallel_stack_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = str(tmp_path / "Particles" / "batch.i8z")
    ps.write_stack(path, _imgs(83, seed=11), APIX, "int8-zstd")
    expected = ps.read_images(path)
    rows = np.repeat(np.arange(82, -1, -2), 2)
    monkeypatch.setattr(ps, "_PARALLEL_READ_BYTES", 1)
    original = os.pread
    calls = []

    def read(fd: int, size: int, offset: int) -> bytes:
        calls.append(offset)
        return original(fd, size, offset)

    monkeypatch.setattr(os, "pread", read)
    np.testing.assert_array_equal(ps.read_images(path, rows), expected[rows])
    assert len(calls) == len(np.unique(rows))
    monkeypatch.setattr(os, "pread", lambda *args: b"")
    with pytest.raises(ValueError, match="cut short"):
        ps.read_images(path)


def test_shell_batches_align_with_reference_tiles(monkeypatch: pytest.MonkeyPatch) -> None:
    # A 450 px box fits 41 rows in the scratch budget. Repeated 41-row
    # GEMMs changed a scale and three pixel codes on the tutorial data.
    batches = []
    encode = ps._encode_batch

    def record(x: np.ndarray, b: int, codes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        batches.append(len(x))
        result = encode(x, b, codes)
        assert result[0] is codes
        return result

    monkeypatch.setattr(ps, "_encode_batch", record)
    x = np.random.default_rng(111).standard_normal((65, 450, 450), dtype=np.float32)
    actual = ps.encode_int8(x)
    assert batches == [32, 32, 1]
    for result, reference in zip(actual, encode(x, 450)):
        np.testing.assert_array_equal(result, reference)


@pytest.mark.parametrize("n,b", [(13, 450), (37, 257), (64, 192)])
def test_particle_codes_match_full_offset_matrix(n: int, b: int, monkeypatch: pytest.MonkeyPatch) -> None:
    x = np.random.default_rng(219).standard_normal((n, b, b), dtype=np.float32)
    x[0] = 0.
    x[1] = 1.5
    x[2, 0, 0] = 12345.
    ring, _, _ = ps._shell_matrix(b)
    rv = torch.from_numpy(ring.ravel().astype(np.float64))
    expected = (torch.from_numpy(x).flatten(1).double() @ rv / float(rv.sum())).float()
    actual = ps.encode_int8(x)
    np.testing.assert_array_equal(actual[2], expected.numpy())
    monkeypatch.setattr(ps, "_cpu", None)
    for packed, plain in zip(actual, ps.encode_int8(x)):
        assert packed.tobytes() == plain.tobytes()


def test_particle_codes_round_even_and_tail() -> None:
    native = pytest.importorskip("celeris._cpu")
    x = np.array([[-126.5, -3.5, -2.5, -.5, .5, 1.5, 2.5, 3.5, 126.5, -2.5, -.5]], np.float32)
    step = np.ones(1, np.float32)
    off = np.zeros(1, np.float32)
    out = np.empty_like(x, dtype=np.int8)
    if not native.pack(x, off, step, out, 1):
        pytest.skip("no supported SIMD implementation")
    np.testing.assert_array_equal(out, np.rint(x).astype(np.int8))
    x[0, 3] = np.nan
    assert not native.pack(x, off, step, out, 1)
    with pytest.raises(ValueError):
        native.pack(x, off, step, out[:, :-1], 1)


def test_particle_power_matches_separate_fp32_operations(monkeypatch: pytest.MonkeyPatch) -> None:
    native = pytest.importorskip("celeris._cpu")
    ft = torch.randn(133337, dtype=torch.complex64)
    expected = ft.real.square() + ft.imag.square()
    actual = torch.empty_like(expected)
    if not native.power(ft.numpy(), actual.numpy(), 2):
        pytest.skip("no supported SIMD implementation")
    monkeypatch.setattr(ps, "_cpu", None)
    reference = ps._squared_magnitude(ft)
    assert torch.equal(reference, expected)
    assert torch.equal(actual.view(torch.int32), reference.view(torch.int32))
    with pytest.raises(ValueError):
        native.power(ft.numpy(), ft.view(torch.float32)[:len(ft)].numpy(), 2)


@pytest.mark.parametrize("side", [10, 255, 256, 257])
def test_map_headers_match_with_and_without_native(side: int, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    from celeris import maputil

    native = pytest.importorskip("celeris._mapstats")
    data = np.random.default_rng(74).standard_normal((side, side, side), dtype=np.float32)
    data.flat[::131] *= 1000  # exercise cancellation on both sides of the parallel threshold

    if side == 257:  # The full mean follows storage order, unlike a C-order flatten.
        data = np.asfortranarray(data)
    if side == 10:
        data.flat[:] = [0., -0.]

    def header() -> bytes:
        fields = SimpleNamespace()
        maputil._header_stats(SimpleNamespace(header=fields), data)
        return np.array([fields.dmin, fields.dmax, fields.dmean, fields.rms], dtype=np.float32).tobytes()

    monkeypatch.setattr(maputil, "_vector_stats", native.stats)
    compiled = header()
    monkeypatch.setattr(maputil, "_vector_stats", None)
    assert compiled == header()
