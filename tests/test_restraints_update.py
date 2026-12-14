# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""restraints_update.update (an edited model's topology made from the one before the edit) equals restraints.build of
the edited model term for term, in build's order: residues deleted, moved, put back, an atom dropped, in protein, RNA,
DNA, glycan, ligand and metal-site fragments; and in the editor (modelzone.ZoneEngine.set_model) after a mutate, an
added residue and a deleted one, and after their undo / redo - each made without the whole build.

    CELERIS_DEVICE=cpu pytest -q tests/test_restraints_update.py
"""
import os
from dataclasses import replace

import numpy as np
import pytest
import torch

from celeris import modelgeom as mg
from celeris import modelval as mv
from celeris import restraints as rs
from celeris import restraints_update as ru

DATA = os.path.join(os.path.dirname(__file__), "data")
torch.set_num_threads(2)


def differences(a, b, path="T"):
    """Where two topologies differ (every field; dict and list order included where build's order means something)."""
    if path == "T":
        out = []
        for k in sorted(set(vars(a)) | set(vars(b))):
            if k in ("model", "ss_info") or k.startswith("_"):     # (caches users add later)
                continue
            out += differences(getattr(a, k, None), getattr(b, k, None), f"T.{k}")
        out += differences(vars(a["model"]) if isinstance(a, dict) else vars(a.model), vars(b.model), "T.model")
        return out
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        x, y = np.asarray(a), np.asarray(b)
        return [] if x.shape == y.shape and np.array_equal(x, y) else [path]
    if isinstance(a, dict):
        if set(a) != set(b):
            return [f"{path}: keys {sorted(map(str, set(a) ^ set(b)))}"]
        out = [] if list(a) == list(b) or path in ("T.links", "T.res_info", "T.build_args") else [f"{path}: order"]
        for k in a:
            out += differences(a[k], b[k], f"{path}.{k}")
        return out
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return [f"{path}: {len(a)} vs {len(b)}"]
        out = []
        for i, (p, q) in enumerate(zip(a, b)):
            out += differences(p, q, f"{path}[{i}]")
        return out
    if isinstance(a, set):
        return [] if a == b else [path]
    try:
        same = a == b or (a != a and b != b)
    except Exception:            # noqa: BLE001
        same = False
    return [] if same else [f"{path}: {a!r} vs {b!r}"]


def heavy(name):
    m = mv.read_model(os.path.join(DATA, name))
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    if m.ss is None:
        m.ss = []
    return m


def updated(T0, m, keep=()):
    msgs = []
    T = ru.update(T0, m, keep_links=keep, disulfides="list", log=msgs.append)
    assert not msgs, msgs                         # (made by the update, not the whole build)
    d = differences(T, rs.build(m, keep_links=keep, disulfides="list"))
    assert not d, d[:8]
    return T


@pytest.mark.parametrize("name", ["frag_protein.pdb", "frag_rna.pdb", "frag_dna_duplex.pdb", "frag_glycan_complex.pdb",
                                  "frag_atp_site.pdb", "frag_zn_site.pdb", "frag_n_links.pdb", "frag_chain_link.pdb",
                                  "frag_bpti.pdb"])
def test_the_update_equals_the_whole_build(name, monkeypatch):
    monkeypatch.setattr(ru, "MAX_SHARE", 1.0)     # (small fragments: most of their residues are near any edit)
    m = heavy(name)
    T0 = rs.build(m, disulfides="list")
    r = mg.residues(m)
    R = len(r["start"])
    for i in sorted({0, R // 3, R // 2, (2 * R) // 3, R - 1}):
        s, e = int(r["start"][i]), int(r["end"][i])
        md = mv.subset(m, np.r_[0:s, e:len(m)])                  # a residue deleted, and put back (its undo)
        Td = updated(T0, md)
        updated(Td, m)
        mm = replace(m, xyz=m.xyz.copy())                         # moved (a refined zone)
        mm.xyz[s:e] += 0.4
        updated(T0, mm)
        if e - s > 2:                                             # an atom fewer (a side chain cut back)
            updated(T0, mv.subset(m, np.r_[0:e - 1, e:len(m)]))
    T = rs.build(m, disulfides="list")                            # nothing changed
    assert not differences(ru.update(T, m, disulfides="list"), T)


def test_a_disulfide_list_change_and_kept_links_are_followed(monkeypatch):
    monkeypatch.setattr(ru, "MAX_SHARE", 1.0)
    m = heavy("frag_bpti.pdb")
    T0 = rs.build(m, disulfides="auto")                           # (the editor's first topology: the distance rule)
    m.ss = [list(p) for p in T0.ss]
    assert len(m.ss) >= 2
    updated(T0, m)                                                # its pairs as the list
    m2 = replace(m, ss=m.ss[1:])                                  # one broken
    T2 = updated(T0, m2)
    updated(T2, m)                                                # and formed again
    r = mg.residues(m)
    key = f"{r['chain'][5]}:{r['num'][5]}"
    mm = replace(m, xyz=m.xyz.copy())
    mm.xyz[r["start"][6]:r["end"][6]] += 3.0                      # a peptide stretched past 4 A ...
    updated(T0, mm)
    updated(T0, mm, keep={key})                                   # ... and kept


def test_every_peptide_link_kept_changes_only_the_stretched_ones(monkeypatch):
    """The editor passes every peptide link of its model as kept (ZoneEngine.set_model) to a topology built without them
    (the job's model, opened): only links at 4 - 8 A can differ, so an edit far from any builds its own residues alone."""
    m = heavy("frag_bpti.pdb")
    T0 = rs.build(m, disulfides="list")                           # (as opened: no kept links)
    rk = mg.residues(m)
    keep = {f"{rk['chain'][T0.atom_res[q[1]]]}:{rk['num'][T0.atom_res[q[1]]]}" for q in T0.omega}
    assert len(keep) > 40
    sizes = []
    real = ru._sub_build
    monkeypatch.setattr(ru, "_sub_build", lambda mm, r, S, *a: sizes.append(int(np.count_nonzero(S))) or real(mm, r, S, *a))
    i = len(rk["start"]) // 2
    md = mv.subset(m, np.r_[0:rk["start"][i], rk["end"][i]:len(m)])  # one residue deleted
    md.ss = m.ss
    updated(T0, md)
    alone = list(sizes)
    sizes.clear()
    updated(T0, md, keep=keep)
    assert sizes == alone and max(sizes) < len(rk["start"]), (sizes, alone)   # (the deletion's own residues)


def test_a_forced_peptide_or_another_option_builds_the_whole_model():
    m = heavy("frag_protein.pdb")
    T0 = rs.build(m, disulfides="list")
    T0.forced = True
    msgs = []
    T = ru.update(T0, m, disulfides="list", log=msgs.append)
    assert msgs and not differences(T, rs.build(m, disulfides="list"))


def test_a_model_without_chiral_centres_loses_a_residue():
    """A C-alpha-only model (no chiral centre on either side: (0, 4) arrays) with a residue deleted and put back: made
    by the update, equal to build's (the merge once reshaped them to width 0 - a ValueError past the fallback)."""
    m = heavy("frag_bpti.pdb")
    m = mv.subset(m, np.asarray(m.name).astype(str) == "CA")
    m.ss = []
    T0 = rs.build(m, disulfides="list")
    assert T0.chir.shape == (0, 4)
    r = mg.residues(m)
    i = len(r["start"]) // 2
    md = mv.subset(m, np.r_[0:r["start"][i], r["end"][i]:len(m)])
    md.ss = []
    updated(updated(T0, md), m)


def test_an_error_in_the_update_builds_the_whole_model(monkeypatch):
    """A case the update did not foresee (any exception, not only its own fallbacks): the whole build, said in the log -
    an edit never fails there."""
    m = heavy("frag_protein.pdb")
    T0 = rs.build(m, disulfides="list")
    r = mg.residues(m)
    md = mv.subset(m, np.r_[0:r["start"][5], r["end"][5]:len(m)])

    def broken(*a, **k):
        raise ValueError("cannot reshape array of size 0 into shape (0)")
    monkeypatch.setattr(ru, "_merge", broken)
    msgs = []
    T = ru.update(T0, md, disulfides="list", log=msgs.append)
    assert msgs and "ValueError" in msgs[0] and not differences(T, rs.build(md, disulfides="list"))


@pytest.fixture(scope="module")
def case():
    from test_modelrefine import synth
    m = heavy("frag_protein.pdb")
    v, o = synth(m)
    return m, v, o


@pytest.mark.parametrize("accept_at", ["round", "once"])
def test_the_editor_builds_only_the_edited_residues(case, monkeypatch, tmp_path, accept_at):
    """Mutate and add a residue (each with its live refinement, accepted after its first published round, or at once -
    before any), delete one, and undo / redo each: the editor's topology equals build's of its model every time, and the
    whole model is never built. (A residue's ideal coordinates, minimised from its own restraints when the disk cache of
    ideal residues is empty - modelbuild._ideal -, build that one residue: not the model.)"""
    import time
    from types import SimpleNamespace
    from celeris import modelbuild as mb
    from celeris import modelzone as mz
    monkeypatch.setenv("CELERIS_CACHE_DIR", str(tmp_path / "cache"))   # (cold: the ideal residues made here, every run)
    monkeypatch.setattr(mb, "_DISK", None)
    from test_modelrefine import APIX, RES, SILENT
    m, v, o = case
    eng = mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    j = SimpleNamespace(data_path=str(tmp_path))
    eng.edit_path = str(tmp_path)                # (the versions each edit saves go here, not into the working folder)
    eng.rebase_topology()                        # (the warm-up's first step: the restraints at the engine's float32
    assert eng._T_rebased[0] is eng.T            # coordinates - every atom is 1e-5 A off the file's)
    n_whole, inside = [], []
    real, real_sub = rs.build, ru._sub_build

    def counted(model, *a, **k):                 # (a build not of a sub-model: the whole model's)
        if not inside:
            n_whole.append(len(model))
        return real(model, *a, **k)

    def sub(*a, **k):
        inside.append(1)
        try:
            return real_sub(*a, **k)
        finally:
            inside.pop()
    real_ideal = mb._ideal

    def ideal(*a, **k):                          # (one residue's restraints: its ideal coordinates)
        inside.append(1)
        try:
            return real_ideal(*a, **k)
        finally:
            inside.pop()
    monkeypatch.setattr(rs, "build", counted)
    monkeypatch.setattr(ru, "_sub_build", sub)
    monkeypatch.setattr(mb, "_ideal", ideal)

    def same_as_build():
        T = eng.T
        a = T.build_args
        d = differences(T, real(T.model, keep_links=a["keep_links"], disulfides=a["disulfides"]))
        assert not d, d[:8]

    def h(op, **q):
        out = mz._handle(None, j, eng, op, q)
        assert not out.get("error"), out
        return out

    r = eng.nres // 2
    for op, q in (("mutate", dict(residue=r, to="TYR")), ("delete_residue", dict(residue=r + 5)),
                  ("add_residue", dict(residue=r + 4, side=1))):          # (in the gap the deletion left)
        h(op, **q)
        same_as_build()
        if eng.build_open is not None:
            L = eng.live
            if accept_at == "round" and L is not None:   # (its refinement has moved the atoms once: what accept keeps)
                t0 = time.time()
                while L.rounds < 1 and L.error is None and time.time() - t0 < 120:
                    time.sleep(0.02)
                assert L.rounds >= 1, (L.phase, L.error)
            h("accept")
            same_as_build()
        h("undo")
        same_as_build()
        h("redo")
        same_as_build()
    assert not n_whole, n_whole


@pytest.mark.parametrize("name", ["frag_protein.pdb", "frag_bpti.pdb", "frag_nterm.pdb", "frag_chain_link.pdb",
                                  "frag_glycan_complex.pdb", "frag_rna.pdb"])
def test_the_cdl_rows_by_sorted_keys_equal_the_loop(name):
    """restraints._cdl_rows (sorted keys) gives cdl_setup the rows and classes of the loop it replaces."""
    T = rs.build(heavy(name), disulfides="list")
    a, b = rs._cdl_rows(T), rs._cdl_rows_loop(T)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
