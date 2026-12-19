# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Leu / Val methyl names (CPU, no external files): a partly built residue's methyls keep the site of
the atoms the input had - and are exchanged only then -, and the editor's rotamer options and a refinement's geometry
summary rate rotamers the same whatever the methyl labels."""
import math

import numpy as np
import pytest
import torch

from celeris import modeltools as mt, modelval as mv, modelzone as mz, sidechains as sc
from test_modelrefine import APIX, RES, SILENT, frag, synth


def _vol(m, num, names=("CB", "CG", "CD1", "CD2")):
    at = {a: m.xyz[i] for i, a in enumerate(m.name.astype(str)) if m.resseq[i] == num}
    p, c, a, b = (at[q] for q in names)
    return float(np.dot(np.cross(p - c, a - c), b - c))


def _turn(p, o, u, th):
    u = u / np.linalg.norm(u)
    v = p - o
    return o + v * math.cos(th) + np.cross(u, v) * math.sin(th) + u[None] * (v @ u)[:, None] * (1 - math.cos(th))


def _sites(m, num):
    return {a: m.xyz[i].copy() for i, a in enumerate(m.name.astype(str)) if m.resseq[i] == num}


@pytest.fixture(scope="module")
def density():
    return synth(frag("protein"))


@pytest.mark.parametrize("deg", [120, 180])
def test_partial_rebuild_keeps_pdb_names_when_no_site_is_kept(density, deg):
    """Leu B81 is named as the PDB names it (signed volume -2.55 A^3). Without CD2 and with CG / CD1 turned about
    CA-CB (a wrong chi1 in the input), the rotamer search puts the side chain back in its density 2.8-4.8 A from the
    surviving CD1's site: no site is kept, so the methyls are not exchanged and the residue keeps the PDB's names
    (exchanging by the nearer of two far atoms wrote the reversed names, +2.59 A^3)."""
    v, o = density
    m = frag("protein")
    m = mv.subset(m, np.flatnonzero(~((m.resseq == "81") & (m.name == "CD2"))))
    assert _vol(frag("protein"), "81") < 0
    at = {a: i for i, a in enumerate(m.name.astype(str)) if m.resseq[i] == "81"}
    mvi = [at["CG"], at["CD1"]]
    m.xyz[mvi] = _turn(m.xyz[mvi], m.xyz[at["CA"]], m.xyz[at["CB"]] - m.xyz[at["CA"]], math.radians(deg))
    site = m.xyz[at["CD1"]].copy()
    r = sc.build_side_chains(m, v, APIX, o, RES, work_device="cpu", batched=False, log=SILENT)
    f = r["built_model"]
    got = _sites(f, "81")
    if min(np.linalg.norm(got[q] - site) for q in ("CD1", "CD2")) > 1.5:      # no methyl on the old site: nothing kept
        assert _vol(f, "81") < 0


def test_legacy_leu_without_cg_keeps_both_methyl_sites(density):
    """A legacy Leu (CD1 / CD2 exchanged, as 0.4.1 / 0.4.2 wrote them) with both methyls but no CG: complete() replaces
    both methyls from the template, and each must come back on its own input site (pins, distances, holds and NCS
    follow the name); skipping residues with both atoms of the pair put them 2.65 / 2.34 A away, on each other's."""
    v, o = density
    m = frag("protein")
    pair = np.flatnonzero((m.resseq == "81") & np.isin(m.name, ["CD1", "CD2"]))
    m.name[pair] = m.name[pair[::-1]]
    m = mv.subset(m, np.flatnonzero(~((m.resseq == "81") & (m.name == "CG"))))
    have = _sites(m, "81")
    r = sc.build_side_chains(m, v, APIX, o, RES, work_device="cpu", batched=False, log=SILENT)
    assert r["table"][0]["status"] == "built"
    got = _sites(r["model"], "81")
    for q in ("CD1", "CD2"):
        assert np.linalg.norm(got[q] - have[q]) < 1.0, q


def test_rotamer_option_scores_do_not_depend_on_methyl_labels(density):
    """On a map coarser than ROTAMER_DENSITY_RES_A the editor ranks rotamer options (Auto-fit, Fix all, backrub) by
    score_rotamer_candidates' energy, whose rotamer term ends at the named CD1. The same coordinates with the methyl
    labels exchanged get the same scores (scored at the literal endpoint they were current -50.05 vs -54.23, tp -45.64
    vs -54.39 at 3.6 A)."""
    v, o = synth(frag("protein"), res=3.6)
    out = {}
    for legacy in (False, True):
        m = frag("protein")
        if legacy:
            pair = np.flatnonzero((m.resseq == "81") & np.isin(m.name, ["CD1", "CD2"]))
            m.name[pair] = m.name[pair[::-1]]
        eng = mz.ZoneEngine(m, v, APIX, o, 3.6, 10.0, device=torch.device("cpu"), log=SILENT)
        assert mt.rotamer_rank(eng) == "energy"
        r = int(eng.T.atom_res[np.flatnonzero((m.resseq == "81") & (m.name == "CA"))[0]])
        opts = mt.rotamer_options(eng, r)
        out[legacy] = {x["name"]: x["score"] for x in opts["options"]}
        out[legacy]["current"] = opts["current"]["score"]
    for k, s in out[False].items():
        assert s == pytest.approx(out[True][k], abs=0.05), k


def test_refinement_summary_rates_rotamers_whatever_the_methyl_labels(density):
    """The start / final geometry a RefineModel summary shows (and the job report's before / after table) rate Leu / Val
    rotamers as ModelValidate does: the same input coordinates with every Leu / Val methyl pair named the other way
    round give the same start rotamer outliers."""
    from celeris import modelrefine as mr
    v, o = density
    out = {}
    for legacy in (False, True):
        m = frag("protein")
        if legacy:
            for num in sorted(set(m.resseq[np.isin(m.resname, ["LEU", "VAL"])])):
                pair = np.flatnonzero((m.resseq == num) & np.isin(m.name, ["CD1", "CD2", "CG1", "CG2"]))
                m.name[pair] = m.name[pair[::-1]]
        r = mr.refine_model(m, v, APIX, RES, o, log=SILENT, iters=3, trial_iters=3, weight_grid=(10.0,), rotamers=False,
                            adp=False)
        out[legacy] = r["summary"]["start"]["rotamer_outliers_pct"]
    assert out[True] == pytest.approx(out[False], abs=1e-9)
