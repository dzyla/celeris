# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""EMDB (OneDep) and EMPIAR deposition files from a project (celeris/deposition.py), on test_report.py's chain
Import -> MotionCtf -> Extract -> Refine3D -> Sharpen (final) -> ModelValidate (final), with small real files: movies,
micrographs, particle stacks, maps.

The mmCIF parses (our reader; gemmi too when installed), every item it writes is in the PDBx/mmCIF dictionary
(tests/data/pdbx_em_items.json, the subset scripts/pdbx_em_subset.py extracts; the whole dictionary as well when it is
cached in ~/.cache/celeris/mmcif_pdbx_v50.dic or CELERIS_PDBX_DIC), none is deprecated, enumerated items hold
enumeration values, and every category's key and OneDep-mandatory items are there (a value or '?'). The FSC XML has
EMDB's fixed axes and the curve. The EMPIAR JSON validates against empiar-depositor's schema
(tests/data/empiar_deposition.schema.json, Apache-2.0: tests/data/empiar_deposition.schema.LICENSE) once its TODO
placeholders are filled, and before that fails only on the two countries.

    pytest -q tests/test_deposition.py
"""
import csv
import json
import os
import re
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from test_report import _full_project

DATA = os.path.join(os.path.dirname(__file__), "data")


def _mrc(path, shape, mode_dtype=np.float32, apix=0.885):
    import mrcfile
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(np.random.default_rng(0).standard_normal(shape).astype(mode_dtype))
        m.voxel_size = apix
    return path


def _with_files(tmp_path):
    """_full_project plus 2 TIFF movies, their micrographs, particles in stacks and the maps of Refine3D / Sharpen."""
    import tifffile
    p, j = _full_project(tmp_path)
    mdir = tmp_path / "movies"
    mdir.mkdir()
    ids = []
    with p._db() as c:
        for i in range(2):
            f = str(mdir / f"mov{i}.tif")
            tifffile.imwrite(f, np.zeros((4, 64, 48), np.uint8), photometric="minisblack")
            c.execute("INSERT INTO movies (path, stem, subdir, fingerprint, import_job, added) VALUES (?,?,?,?,?,?)",
                      (f, f"mov{i}", "", f"fp{i}", j["imp"].id, 0.0))
            ids.append(c.execute("SELECT id FROM movies WHERE path=?", (f,)).fetchone()[0])
    for i, mid in enumerate(ids):
        mic = _mrc(os.path.join(j["mc"].path, "mics", f"mov{i}.mrc"), (64, 48))
        p.add_micrograph(j["mc"], mid, mic, 0.885, (64, 48))
        p.add_particles(j["ex"], mid, np.array([[10.0, 10.0], [20.0, 30.0]]), np.zeros((2, 16, 16), np.float32), 0.885)
    r, sh = j["r"], j["sh"]
    for n in ("map_nomask.mrc", "half1_unfil.mrc", "half2_unfil.mrc", "mask.mrc"):
        _mrc(r.out(n), (16, 16, 16))
    _mrc(sh.out("sharpened.mrc"), (16, 16, 16))
    return p, j


def _items(text):
    from celeris.deposition import read_cif
    return read_cif(text)["items"]


def _full_dictionary():
    for p in (os.environ.get("CELERIS_PDBX_DIC", ""), os.path.expanduser("~/.cache/celeris/mmcif_pdbx_v50.dic")):
        if p and os.path.exists(p):
            return open(p, encoding="utf-8").read()
    return None


def test_cif_values_quoting_and_reader():
    from celeris.deposition import Block, cif_value, read_cif
    assert cif_value(None) == "?" and cif_value(300) == "300" and cif_value("D2") == "D2"
    assert cif_value("SINGLE PARTICLE") == "'SINGLE PARTICLE'" and cif_value("the sample's") == '"the sample\'s"'
    assert cif_value("_x") == "'_x'" and cif_value("data_x") == "'data_x'" and cif_value(True) == "YES"
    b = Block("t")
    b.row("em_software", id=1, name="Celeris", details="it's \"both\" quotes", category="OTHER")
    b.row("em_software", id=2, name=None, details="line one\nline two", category="IMAGE ACQUISITION")
    b.row("em_imaging", id=1, mode=None, accelerating_voltage=300)
    it = read_cif(b.text("a comment"))["items"]
    assert it["_em_software.name"] == ["Celeris", "?"] and it["_em_software.details"][1] == "line one\nline two"
    assert it["_em_software.details"][0] == "it's \"both\" quotes" and it["_em_imaging.accelerating_voltage"] == ["300"]


def test_deposition_files(tmp_path):
    from celeris import deposition as dp
    p, j = _with_files(tmp_path)
    r = dp.write(p)
    out = r["dir"]
    assert out == os.path.join(p.root, "report", "deposition")
    names = {os.path.basename(f) for f in r["files"]}
    assert {"emdb_metadata.cif", f"fsc_{j['sh'].id:03d}.xml", "empiar_deposition.json", "files.csv", "README.md"} <= names

    # --- the mmCIF: parses, item names in the dictionary, values in their enumerations, mandatory items present
    text = open(os.path.join(out, "emdb_metadata.cif"), encoding="utf-8").read()
    it = _items(text)
    sub = json.load(open(os.path.join(DATA, "pdbx_em_items.json"), encoding="utf-8"))
    known = sub["items"]
    unknown = [k for k in it if k not in known]
    assert not unknown, unknown
    assert not [k for k in it if known[k]["deprecated"]]
    for k, vals in it.items():
        enum = known[k]["enum"]
        if enum and k != "_em_software.name":                  # (a suggestion list: Celeris is not on it)
            assert all(v in ("?", ".") or v in enum for v in vals), (k, vals)
    cats = {k.split(".")[0][1:] for k in it}
    for k, d in known.items():
        if k.split(".")[0][1:] in cats and (d["key"] or d["deposition"]) and k != "_entry.id":
            assert k in it, f"mandatory {k} missing"
    for k in dp.MANDATORY.get("em_imaging", ()):
        assert f"_em_imaging.{k}" in it
    full = _full_dictionary()
    if full is not None:                                    # the whole dictionary, when it is here
        assert not [k for k in it if f"save_{k}\n" not in full]
    try:
        import gemmi
    except ImportError:
        gemmi = None
    if gemmi is not None:
        doc = gemmi.cif.read_string(text)
        blk = doc.sole_block()
        assert blk.find_value("_em_imaging.accelerating_voltage") == "300"
        assert gemmi.cif.as_number(blk.find_value("_em_3d_reconstruction.resolution")) == pytest.approx(2.88)
        if full is not None:                                # gemmi's DDL2 check: types, enumerations, keys, mandatory
            msgs = []
            ddl = gemmi.cif.Ddl(logger=msgs.append)
            ddl.read_ddl(gemmi.cif.read_string(full))
            assert ddl.validate_cif(doc), msgs
            assert not [m for m in msgs if "celeris" in m and "category indicated as" not in m], msgs
    # values from the project, with their jobs; what it does not hold is '?'
    assert it["_em_imaging.accelerating_voltage"] == ["300"] and it["_em_image_recording.avg_electron_dose_per_image"] == ["50"]
    assert it["_exptl.method"] == ["ELECTRON MICROSCOPY"]
    assert it["_em_imaging.calibrated_defocus_min"] == ["800"] and it["_em_imaging.calibrated_defocus_max"] == ["2100"]
    assert it["_em_3d_reconstruction.resolution"] == ["2.88"] and it["_em_3d_reconstruction.num_particles"] == ["5000"]
    assert it["_em_3d_reconstruction.resolution_method"] == ["FSC 0.143 CUT-OFF"]
    assert it["_em_single_particle_entity.point_symmetry"] == ["D2"] and it["_em_particle_selection.num_particles_selected"] == ["7000"]
    assert it["_em_imaging.microscope_model"] == ["?"] and it["_audit_author.name"] == ["?"]
    assert "Celeris" in it["_em_software.name"] and "IMAGE ACQUISITION" in it["_em_software.category"]
    e = r["entries"][0]
    assert e["map"] == j["sh"].name and e["model"] == j["mv"].name
    src = {x["item"]: x["src"] for x in e["filled"]}
    assert src["_em_imaging.accelerating_voltage"].startswith(f"{j['mc'].id:03d}")
    left = {t["item"] for t in r["todo"]}
    assert {"_em_imaging.microscope_model", "_audit_author.name", "_em_vitrification.cryogen_name"} <= left

    # --- the FSC XML: EMDB's fixed axes, the corrected curve, x in 1/A
    root = ET.parse(os.path.join(out, f"fsc_{j['sh'].id:03d}.xml")).getroot()
    assert root.tag == "fsc" and root.get("xaxis") == "Resolution (A-1)" and root.get("yaxis") == "Correlation Coefficient"
    assert root.get("title")
    pts = [(float(c.find("x").text), float(c.find("y").text)) for c in root.findall("coordinate")]
    assert len(pts) == 100 and pts[0] == (0.0, 1.0) and pts[10][0] == pytest.approx(0.05)
    assert [c.tag for c in root.find("coordinate")] == ["x", "y"]

    # --- the EMPIAR JSON: the schema, once the placeholders are filled; before, only the countries fail
    import jsonschema
    schema = json.load(open(os.path.join(DATA, "empiar_deposition.schema.json"), encoding="utf-8"))
    d = json.load(open(os.path.join(out, "empiar_deposition.json"), encoding="utf-8"))
    errs = list(jsonschema.Draft7Validator(schema).iter_errors(d))
    assert errs and all(list(x.path)[-1] == "country" for x in errs), [x.message for x in errs]
    sets = {s["directory"]: s for s in d["imagesets"]}
    assert set(sets) == {"/data/movies", "/data/micrographs", "/data/particles"}
    mv = sets["/data/movies"]
    assert mv["num_images_or_tilt_series"] == 2 and mv["frames_per_image"] == 40 and mv["header_format"] == "('T3', '')"
    assert mv["voxel_type"] == "('T1', '')" and (mv["image_width"], mv["image_height"]) == (48, 64)
    assert mv["pixel_width"] == pytest.approx(0.885)
    assert sets["/data/micrographs"]["voxel_type"] == "('T7', '')" and sets["/data/micrographs"]["num_images_or_tilt_series"] == 2
    assert sets["/data/particles"]["num_images_or_tilt_series"] == 4 and sets["/data/particles"]["image_width"] == 16
    assert d["experiment_type"] == 3 and d["release_date"] in ("RE", "EP", "HP", "HO")

    def fill(x):
        if isinstance(x, dict):
            return {k: ("US" if k == "country" else fill(v)) for k, v in x.items()}
        if isinstance(x, list):
            return [fill(v) for v in x]
        if isinstance(x, str) and "TODO" in x:
            return "('Doe', 'J')" if x.startswith("('") else x.replace("TODO", "Filled")
        return x
    done = fill(d)
    assert not list(jsonschema.Draft7Validator(schema).iter_errors(done))
    assert all(p_.endswith("/email") for p_ in dp.placeholders(done))         # (todo@example.org: a valid address)

    # --- files.csv: maps with sizes and md5, half maps of the refinement, the movies' folder
    rows = list(csv.DictReader(open(os.path.join(out, "files.csv"), encoding="utf-8")))
    slots = {r_["slot"]: r_ for r_ in rows}
    assert slots["vo-map (primary map)"]["path"].endswith("sharpened.mrc")
    halves = [r_ for r_ in rows if r_["slot"] == "half-map"]
    assert len(halves) == 2 and all(re.fullmatch(r"[0-9a-f]{32}", h["md5"]) for h in halves)
    assert all(os.path.isabs(h["path"]) for h in halves) and "half1_unfil" in halves[0]["path"]
    assert slots["mask-map"]["path"].endswith("mask.mrc") and slots["add-map (additional map)"]["path"].endswith("map_nomask.mrc")
    assert any(r_["slot"].startswith("image set: movies") and r_["files"] == "2" for r_ in rows)
    readme = open(os.path.join(out, "README.md"), encoding="utf-8").read()
    assert "Left for you" in readme and "_em_imaging.microscope_model" in readme and "half-map" in readme


def test_user_values_kept_and_sample_record(tmp_path):
    """Values typed into the files survive writing them again; the sample record fills the sample and the
    microscope / detector names (OneDep's enumeration)."""
    from celeris import deposition as dp
    from celeris import sample as smp
    p, j = _with_files(tmp_path)
    smp.update(p, name="beta-galactosidase", organism="Escherichia coli", particle_type="soluble",
               collection=dict(microscope="Titan Krios G4", detector="Falcon 4i", grid="Quantifoil R1.2/1.3",
                               vitrification="Vitrobot, 4 s blot", notes=""))
    r = dp.write(p, md5=False)
    cif = os.path.join(r["dir"], "emdb_metadata.cif")
    it = _items(open(cif, encoding="utf-8").read())
    assert it["_em_imaging.microscope_model"] == ["TFS KRIOS"]
    assert it["_em_image_recording.film_or_detector_model"] == ["TFS FALCON 4i (4k x 4k)"]
    assert it["_em_entity_assembly.name"] == ["beta-galactosidase"] and it["_em_entity_assembly.type"] == ["COMPLEX"]
    assert it["_em_entity_assembly_naturalsource.organism"] == ["Escherichia coli"]
    # the user types into both files, then they are written again
    text = open(cif, encoding="utf-8").read().replace("_em_buffer.pH           ?", "_em_buffer.pH           7.5")
    open(cif, "w", encoding="utf-8").write(text)
    ej = os.path.join(r["dir"], "empiar_deposition.json")
    d = json.load(open(ej, encoding="utf-8"))
    d["title"] = "Raw data of beta-galactosidase at 2.9 A"
    d["corresponding_author"].update(first_name="Jane", last_name="Doe", organization="Lab", town_or_city="Town",
                                     post_or_zip="1", email="jane@example.org", country="US")
    json.dump(d, open(ej, "w", encoding="utf-8"))
    r2 = dp.write(p, md5=False)
    it2 = _items(open(cif, encoding="utf-8").read())
    assert it2["_em_buffer.pH"] == ["7.5"] and r2["entries"][0]["kept"] == 1
    d2 = json.load(open(ej, encoding="utf-8"))
    assert d2["title"] == d["title"] and d2["corresponding_author"]["last_name"] == "Doe"
    assert d2["principal_investigator"][0]["last_name"].startswith("TODO")


def test_summary_endpoint_zip_and_bundle(tmp_path):
    import zipfile
    from fastapi.testclient import TestClient
    from celeris import deposition as dp, webapp
    from celeris.report import bundle
    p, j = _with_files(tmp_path)
    s = dp.summary(p)
    assert s["entries"][0]["map"] == j["sh"].name and s["entries"][0]["files"]["half1"]
    assert any(x["item"] == "_em_imaging.accelerating_voltage" for x in s["entries"][0]["filled"])
    assert {x["directory"] for x in s["empiar"]} == {"/data/movies", "/data/micrographs", "/data/particles"}
    assert not os.path.exists(os.path.join(p.root, "report", "deposition"))           # the summary writes nothing
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=p.root))
    H = {"x-celeris-project": p.root}
    r = c.get("/api/project/report/download", params=dict(what="deposition"), headers=H)
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    import io
    z = zipfile.ZipFile(io.BytesIO(r.content))
    assert {"deposition/emdb_metadata.cif", "deposition/empiar_deposition.json", "deposition/files.csv",
            "deposition/README.md"} <= set(z.namelist())
    d = c.get("/api/project/report/deposition", headers=H).json()
    assert d["entries"][0]["map"] == j["sh"].name
    names = zipfile.ZipFile(p.abs(bundle(p))).namelist()
    assert "deposition/emdb_metadata.cif" in names and "deposition/files.csv" in names


def test_cli(tmp_path, capsys):
    from celeris import deposition as dp
    p, j = _with_files(tmp_path)
    assert dp.cli([p.root, "--no-md5", "--jobs", str(j["sh"].id)]) == 0
    assert "EMPIAR" in capsys.readouterr().out
    assert os.path.exists(os.path.join(p.root, "report", "deposition", "emdb_metadata.cif"))


def test_density_modified_entry_takes_the_refinements_half_maps(tmp_path):
    """A DensityModify's own half maps are density-modified: the entry gets its map as the primary map and the
    refinement's unmodified half maps, FSC, resolution and mask."""
    from celeris import deposition as dp
    p, j = _with_files(tmp_path)
    r = j["r"]
    dm = p.new_job("DensityModify", dict(maps=r.id), [r], "dm")
    for n in ("map.mrc", "half1_unfil.mrc", "half2_unfil.mrc", "mask.mrc"):
        _mrc(dm.out(n), (16, 16, 16))
    p.set_status(dm, "finished", dict(resolution_a=2.5, apix=0.885))
    p.set_status(r, "finished", dict(p.summary_of(r), resolution_a=2.9))
    out = dp.write(p, [dm.id], md5=False)
    rows = list(csv.DictReader(open(os.path.join(out["dir"], "files.csv"), encoding="utf-8")))
    prim = next(x for x in rows if x["slot"] == "vo-map (primary map)")
    assert f"{dm.id:03d}_densitymodify" in prim["path"]
    halves = [x["path"] for x in rows if x["slot"] == "half-map"]
    assert len(halves) == 2 and all(f"{r.id:03d}_refine3d" in h for h in halves), halves
    it = _items(open(os.path.join(out["dir"], "emdb_metadata.cif"), encoding="utf-8").read())
    assert it["_em_3d_reconstruction.resolution"] == ["2.9"]
    assert any("density-modified" in t["hint"] for t in out["todo"])


# ------------------------------------------------------------------------------------------------- model mmCIF
def _ddl_messages(path):
    """gemmi's DDL2 messages for a file against the whole dictionary (None when gemmi or the dictionary is not here),
    without the dictionary's own notes, the category-context notes, and the item-linked-group misses that the
    archive's own entries give too: a non-polymer's label_seq_id '.' read as a missing parent (6CVM from the PDB:
    the same two messages)."""
    full = _full_dictionary()
    try:
        import gemmi
    except ImportError:
        return None
    if full is None:
        return None
    msgs = []
    ddl = gemmi.cif.Ddl(logger=msgs.append)
    ddl.read_ddl(gemmi.cif.read_string(full))
    ok = ddl.validate_cif(gemmi.cif.read(path))
    out = []
    for m in msgs:
        if m.startswith("Bad DDL2") or "category indicated as" in m:
            continue
        miss = m.split("1st miss: ")[-1] if "1st miss: " in m else ""
        if "item-linked-group atom_site" in m and ("+.+" in miss or miss.endswith("+.")):
            continue
        out.append(m)
    return ok, out


def _parents(path):
    """The dictionary's parent / child keys of _atom_site and _struct_conn, checked with this module's reader: every
    atom's entity, asym, chemical component and atom type is defined, a polymer atom's (entity, seq, comp) is in
    _entity_poly_seq, every struct_conn partner is an atom of the file."""
    from celeris.deposition import read_cif
    it = read_cif(open(path, encoding="utf-8").read())["items"]
    col = lambda k: it.get(k, [])                                          # noqa: E731
    atoms = list(zip(*(col(f"_atom_site.{k}") for k in ("label_asym_id", "label_entity_id", "label_seq_id",
                                                         "label_comp_id", "type_symbol", "label_atom_id"))))
    assert atoms and set(col("_entry.id"))
    ents, asyms = set(col("_entity.id")), dict(zip(col("_struct_asym.id"), col("_struct_asym.entity_id")))
    seq = set(zip(col("_entity_poly_seq.entity_id"), col("_entity_poly_seq.num"), col("_entity_poly_seq.mon_id")))
    comps, types = set(col("_chem_comp.id")), set(col("_atom_type.symbol"))
    for a, e, s, c, t, _ in atoms:
        assert e in ents and asyms.get(a) == e and c in comps and t in types, (a, e, s, c, t)
        assert s == "." or (e, s, c) in seq, (a, e, s, c)
    assert set(col("_entity_poly.entity_id")) == {e for e, _, _ in seq}
    names = {(a, s, c, n) for a, _, s, c, _, n in atoms}
    for q in ("1", "2"):
        for row in zip(*(col(f"_struct_conn.ptnr{q}_label_{k}") for k in ("asym_id", "seq_id", "comp_id", "atom_id"))):
            assert row in names, row
    assert set(col("_struct_conn.conn_type_id")) <= set(col("_struct_conn_type.id"))
    return it


@pytest.mark.parametrize("fixture", ["frag_bpti.pdb", "frag_glycan_complex.pdb", "frag_dna_duplex.pdb"])
def test_model_cif_label_scheme_and_dictionary(tmp_path, fixture):
    """write_cif's file defines what its labels refer to (entities, polymer sequences, asyms, components, atom types,
    struct_conn partners: the PDBx/mmCIF dictionary's parent / child keys), keeps the author's chains and numbers, and
    reads back to the same model; gemmi's DDL2 check against the whole dictionary when it is cached."""
    from celeris import modelval as mv
    m = mv.read_model(os.path.join(DATA, fixture))
    names = {c: f"chain {c}'s protein" for c in dict.fromkeys(m.chain.astype(str))}
    p = str(tmp_path / "m.cif")
    mv.write_cif(p, m, name="test model", names=names)
    it = _parents(p)
    r = mv.read_model(p)
    assert len(r) == len(m) and list(r.chain) == list(m.chain) and list(r.resseq) == list(m.resseq)
    assert list(r.resname) == list(m.resname) and np.abs(r.xyz - m.xyz).max() < 2e-3
    assert (r.ss or []) == (m.ss or [])
    het = np.asarray(m.het, bool)
    poly = sorted(set(m.chain[~het].astype(str)))
    assert it["_entity.id"][:len(poly)] == [str(i + 1) for i in range(len(poly))]        # polymer entities: chain order
    lab = dict(zip(it["_atom_site.id"], it["_atom_site.label_seq_id"]))
    first = [lab[str(i + 1)] for i in range(len(m)) if not het[i]][:1]
    assert first == ["1"]                                                    # label_seq_id counts from 1 per entity
    assert mv.entity_names(p) == {c: names[c] for c in poly} | {c: names[c] for c in names if c not in poly}
    if het.any():                                                            # non-polymers: their own entity and asym
        hs = {a for a, h in zip(it["_atom_site.label_asym_id"], it["_atom_site.group_PDB"]) if h == "HETATM"}
        assert not hs & set(poly)
    if fixture == "frag_dna_duplex.pdb":
        assert set(it["_entity_poly.type"]) == {"polydeoxyribonucleotide"}
    elif fixture == "frag_bpti.pdb":
        assert it["_entity_poly.type"] == ["polypeptide(L)"] and len(it["_struct_conn.id"]) == 3
    res = _ddl_messages(p)
    if res is not None:
        assert res[0] and not res[1], res[1]


def test_model_cif_odd_numbers_and_morph_frames(tmp_path):
    """Negative numbers and insertion codes get label_seq_id 1, 2, ... (the author's numbers kept in auth_seq_id); a
    HETATM residue bonded into the chain (MSE) stays in the polymer; the morph's multi-model file has the same records."""
    from celeris import modelval as mv
    from celeris.modelmorph import write_models_cif
    m = mv.read_model(os.path.join(DATA, "frag_bpti.pdb"))
    rs = m.resseq.astype(object)
    first = np.flatnonzero(rs == rs[0])
    rs[first] = "-3"
    second = np.flatnonzero(m.resseq == m.resseq[first[-1] + 1])
    rs[second] = "-3A"
    m.resseq = rs.astype(str)
    p = str(tmp_path / "odd.cif")
    mv.write_cif(p, m)
    it = _parents(p)
    auth = list(dict.fromkeys(zip(it["_atom_site.auth_seq_id"], it["_atom_site.pdbx_PDB_ins_code"])))[:2]
    assert auth == [("-3", "?"), ("-3", "A")]
    assert it["_pdbx_poly_seq_scheme.pdb_seq_num"][:2] == ["-3", "-3"] and it["_pdbx_poly_seq_scheme.pdb_ins_code"][:2] == [".", "A"]
    assert mv.read_model(p).resseq[second[0]] == "-3A"
    mse = m.resseq == list(dict.fromkeys(m.resseq))[2]                  # a residue inside the chain (Asp 3)
    m2 = mv.subset(m, np.ones(len(m), bool))
    m2.het = np.asarray(m2.het).copy()
    m2.het[mse] = True
    m2.resname = np.where(mse, "MSE", m2.resname)
    p2 = str(tmp_path / "mse.cif")
    mv.write_cif(p2, m2)                                      # a HETATM residue bonded into the chain stays polymer
    it3 = _parents(p2)
    assert "MSE" in it3["_entity_poly_seq.mon_id"] and "(MSE)" in it3["_entity_poly.pdbx_seq_one_letter_code"][0]
    assert not it3.get("_pdbx_nonpoly_scheme.mon_id")
    q = str(tmp_path / "frames.cif")
    write_models_cif(q, [m, mv.moved(m, np.eye(3), [1.0, 0, 0])], name="morph")
    it2 = _parents(q)
    assert set(it2["_atom_site.pdbx_PDB_model_num"]) == {"1", "2"} and len(it2["_atom_site.id"]) == 2 * len(m)
    assert len(set(it2["_atom_site.id"])) == 2 * len(m)
    res = _ddl_messages(q)
    if res is not None:
        assert res[0] and not res[1], res[1]


def test_co_cif_entry_ids_and_dictionary(tmp_path):
    """model_NNN_metadata.cif: the model's own records with the em_* categories added, every entry_id the model's
    _entry.id; the dictionary's parent / child keys hold for the whole file."""
    from celeris import deposition as dp
    from celeris import modelval as mv
    p, j = _with_files(tmp_path)
    m = mv.read_model(os.path.join(DATA, "frag_bpti.pdb"))
    mv.write_cif(j["mv"].out("model.cif"), m, name=j["mv"].name)
    r = dp.write(p, md5=False)
    co = [f for f in r["files"] if os.path.basename(f).startswith("model_")]
    assert len(co) == 1
    it = _parents(co[0])
    eid = it["_entry.id"][0]
    ids = {k: v for k, v in it.items() if k.endswith(".entry_id") and k.startswith("_em_")}
    assert ids and all(set(v) == {eid} for v in ids.values()), ids
    assert it["_struct.entry_id"] == [eid]
    res = _ddl_messages(co[0])
    if res is not None:
        assert res[0] and not res[1], res[1]


def test_fsc_xml_values_within_the_schema():
    """EMDB's FSC schema (FSC-schema/current/emdb_fsc.xsd, version 1.2): x >= 0, y a float in [-1, 1]; shells without
    data (None / NaN) are left out rather than written as 'nan'."""
    from celeris.deposition import fsc_xml
    x = fsc_xml(dict(spatial_frequency_inv_a=[0.0, 0.1, 0.2, 0.3, -0.1],
                     curves=dict(corrected=[1.0000003, float("nan"), -1.5, None, 0.4])), "t")
    root = ET.fromstring(x.encode())
    pts = [(float(c.find("x").text), float(c.find("y").text)) for c in root.findall("coordinate")]
    assert pts == [(0.0, 1.0), (0.2, -1.0)] and "nan" not in x.lower()


def test_imported_map_and_model_entry(tmp_path):
    """A project of an imported map with half maps and a model refined into it (a public entry re-refined): the
    metadata and co-cif are written, the FSC from the halves, and no EMPIAR file (no movies, micrographs or particles:
    the schema needs an image set) - a checklist line says so instead."""
    from celeris import deposition as dp
    from celeris import modelval as mv
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    im = p.new_job("ImportMap", dict(path="emd.map", sym="D2"), [], "emd")
    for n in ("map.mrc", "half1_unfil.mrc", "half2_unfil.mrc"):
        _mrc(im.out(n), (16, 16, 16))
    os.makedirs(os.path.join(im.path, "data"), exist_ok=True)
    x = [i / 32 for i in range(9)]
    json.dump(dict(spatial_frequency_inv_a=x, curves=dict(corrected=[1.0, 0.99, 0.9, 0.7, 0.4, 0.2, 0.1, float("nan"), -0.02]),
                   main_curve="corrected"), open(os.path.join(im.path, "data", f"j{im.id:03d}_fsc.json"), "w", encoding="utf-8"))
    p.set_status(im, "finished", dict(resolution_a=2.1, apix=0.885))
    rm = p.new_job("RefineModel", dict(map=im.id), [im], "model")
    mv.write_cif(rm.out("fitted.cif"), mv.read_model(os.path.join(DATA, "frag_bpti.pdb")), name=rm.name)
    p.set_status(rm, "finished", dict(q_mean=0.6))
    p.mark_final(im)
    p.mark_final(rm)
    r = dp.write(p, md5=False)
    names = {os.path.basename(f) for f in r["files"]}
    assert {"emdb_metadata.cif", f"fsc_{im.id:03d}.xml", f"model_{rm.id:03d}_metadata.cif"} <= names
    assert "empiar_deposition.json" not in names and not os.path.exists(os.path.join(r["dir"], "empiar_deposition.json"))
    assert any(t["entry"] == "EMPIAR" and t["item"] == "/imagesets" for t in r["todo"])
    it = _parents(os.path.join(r["dir"], f"model_{rm.id:03d}_metadata.cif"))
    assert it["_em_3d_reconstruction.resolution"] == ["2.1"] and it["_em_3d_fitting.ref_protocol"] == ["FLEXIBLE FIT"]
    assert it["_exptl.method"] == ["ELECTRON MICROSCOPY"]        # (without it the wwPDB validation runs as X-ray)
    root = ET.parse(os.path.join(r["dir"], f"fsc_{im.id:03d}.xml")).getroot()
    assert len(root.findall("coordinate")) == 8 and "nan" not in open(os.path.join(r["dir"], f"fsc_{im.id:03d}.xml"), encoding="utf-8").read()
