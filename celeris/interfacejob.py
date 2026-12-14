# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Interfaces ("Model interfaces"): the interfaces between the chains (and ligands) of an atomic model - buried surface,
solvation energy, P-value, CSS, hydrogen bonds, salt bridges, disulfides, interaction classes per residue pair - with
no map (interfaces.py: fastPISA's analysis). The model: a fit or refinement job's (FitModel, RefineModel), a PDB / AlphaFold
DB id or a file.

Writes interfaces.json (everything the page shows), interfaces.csv (one row per interface), interface_residues.csv
(every interface residue with its accessible / buried area and solvation energy), interface_bonds.csv (H-bonds, salt
bridges, disulfides, pi and hydrophobic contacts: atom pairs), contact_map.csv (residue pairs with their classes),
the model (model.cif, as analysed: one conformer per residue), and for the page a molecular surface map (surface.mrc:
a Gaussian surface of the heavy atoms, level 1 = the van der Waals surface smoothed over crevices) with the model's
trace on its grid (model_trace.json).
"""
from __future__ import annotations

import csv
import json
import math
import os
import time
from dataclasses import dataclass

import numpy as np

from . import pathmap
from .jobspec import params_of, settings_of, warn_mark
from .plotstyle import T, grid_y, themed, title
from .project import Job, Project, logged

SURFACE_LEVEL = 1.0            # the surface map's level of the molecular surface
SURFACE_K = 2.0                # sharpness: rho_i(d) = exp(-k ((d / R_i)^2 - 1)), R_i the atom's surface radius
MAX_SURFACE_VOX = 320          # the surface map's box at most (voxels): coarser spacing for large models


@dataclass
class InterfacesSettings:
    model: str = ""                 # the atomic model: a PDB id or AlphaFold DB id (downloaded) or a .pdb / .cif file;
                                    # empty: the model of the model input
    assembly: str = ""              # PDB id: a biological assembly (1, 2, ...) instead of the deposited model
    chains: str = ""                # only these chains (e.g. "A, B"); empty: all
    ligands: str = "separate"       # hetero groups (ligands, ions, sugars): separate = each its own molecule (PISA's
                                    # convention), merge = part of its chain, none = left out
    min_area_a2: float = 0.0        # interfaces burying less than this (A^2) are left out of the tables; 0: every one
    probe_a: float = 1.4            # solvent probe radius (A)
    points: int = 480               # surface points per atom (Shrake-Rupley; fastPISA's reference)
    surface_spacing_a: float = 0.0  # the page's molecular surface map: grid spacing (A); 0: 1 A, coarser for large
                                    # models (at most 320 voxels across)


def interfaces_job(project: Project, model_job=None, s: InterfacesSettings | None = None, label: str = "") -> Job:
    from .modelval import is_alphafold_id, is_pdb_id
    s = s or InterfacesSettings()
    if not s.model and model_job in (None, "", 0):
        raise ValueError("Model interfaces: give the model (a PDB id, an AlphaFold DB id or a .pdb / .cif file) or a "
                         "job holding one (Fit model, Refine model)")
    if s.ligands not in ("separate", "merge", "none"):
        raise ValueError(f"ligands {s.ligands!r}: separate, merge or none")
    if not (0.5 <= s.probe_a <= 3.0):
        raise ValueError("probe_a: 0.5 - 3 A")
    if not (50 <= int(s.points) <= 5000):
        raise ValueError("points: 50 - 5000")
    params, ins = params_of(s), []
    if model_job not in (None, "", 0):
        j = project.job(model_job)
        params["model_job"] = j.id
        ins.append(j)
    m = s.model.strip()
    tag = (m.upper() if is_pdb_id(m) or is_alphafold_id(m) else os.path.splitext(os.path.basename(m))[0]) if m \
        else f"model{params['model_job']:03d}"
    return project.new_job("Interfaces", params, ins, label or tag)


# ---------------------------------------------------------------------------------------------- the surface map
def surface_map(xyz: np.ndarray, radius: np.ndarray, spacing: float = 0.0, k: float = SURFACE_K, dev=None,
                bounds=None):
    """A Gaussian molecular surface on a cubic grid: rho(x) = sum_i exp(-k ((|x - x_i| / R_i)^2 - 1)); rho = 1 at an
    isolated atom's radius, crevices narrower than ~a probe fill in. Returns (map (n^3, z y x), spacing, origin (x, y, z
    A)). bounds: (lo, hi) (x, y, z A) the box the grid covers, margins included, instead of the atoms' own (the Studio:
    one grid for every model of a scene, the surface of some of them)."""
    import torch
    from .interfaces import _device
    xyz = np.asarray(xyz, np.float64)
    if bounds is not None:
        lo, hi = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
        span = float((hi - lo).max())
    else:
        lo, hi = xyz.min(0), xyz.max(0)
        span = float((hi - lo).max()) + 2 * (2.2 * float(radius.max()) + 2)
    sp = float(spacing) if spacing and spacing > 0 else max(1.0, span / MAX_SURFACE_VOX)
    n = int(math.ceil(span / sp)) + 1
    n += n % 2
    centre = (lo + hi) / 2
    origin = centre - (n // 2) * sp
    dev = _device(dev)
    reach = 2.2                                     # in radii: rho < 1e-4 beyond
    w = int(math.ceil(reach * float(radius.max()) / sp))
    o = torch.arange(-w, w + 1, device=dev)
    off = torch.stack(torch.meshgrid(o, o, o, indexing="ij"), -1).reshape(-1, 3)        # (K, 3) as (x, y, z) steps
    vol = torch.zeros(n ** 3, dtype=torch.float32, device=dev)
    X = torch.as_tensor((xyz - origin) / sp, dtype=torch.float32, device=dev)
    Rr = torch.as_tensor(radius / sp, dtype=torch.float32, device=dev)
    chunk = max(1, int(2e7 // len(off)))
    for a in range(0, len(X), chunk):
        x, r = X[a:a + chunk], Rr[a:a + chunk]
        base = torch.round(x).long()
        g = base[:, None, :] + off[None]                                               # (B, K, 3)
        d2 = ((g.float() - x[:, None, :]) ** 2).sum(-1)
        val = torch.exp(-k * (d2 / (r[:, None] ** 2) - 1))
        ok = (d2 <= (reach * r[:, None]) ** 2) & (g >= 0).all(-1) & (g < n).all(-1)
        flat = (g[..., 2] * n + g[..., 1]) * n + g[..., 0]
        vol.index_add_(0, flat[ok], val[ok])
    return vol.reshape(n, n, n).cpu().numpy(), sp, origin


# ---------------------------------------------------------------------------------------------- files
def _rows_csv(path: str, rows: list, cols: list):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r.get(c, "") for c in cols])


def _r(x, d=2):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), d)


def public(r: dict, tmap: np.ndarray, min_area: float = 0.0) -> dict:
    """interfaces.analyze's result as interfaces.json: numbers rounded, atoms of bonds as trace indices (t1 / t2: the
    page's model_trace.json, heavy atoms in file order), interfaces under min_area left out."""
    A = r["_atoms"]
    out = []
    for f in r["interfaces"]:
        if f["area"] < min_area:
            continue
        g = {k: v for k, v in f.items() if not k.startswith("_")}
        for k in ("area", "dg", "dg_apolar", "dg_polar", "stab"):
            g[k] = _r(g[k])
        g["p_value"], g["css"] = _r(g["p_value"], 3), _r(g["css"], 3)
        g["residues"] = [dict(x, asa=_r(x["asa"]), bsa=_r(x["bsa"]), dg=_r(x["dg"], 3)) for x in f["residues"]]
        g["bonds"] = [dict(b, t1=int(tmap[b["a1"]]), t2=int(tmap[b["a2"]]), c1=str(A.chain[b["a1"]]),
                           c2=str(A.chain[b["a2"]])) for b in f["bonds"]]
        for b in g["bonds"]:
            b.pop("a1")
            b.pop("a2")
        out.append(g)
    keep = {f["id"] for f in out}
    res = [dict(e, asa=_r(e["asa"]), bsa=_r(e["bsa"]), interfaces=[i for i in e["interfaces"] if i in keep])
           for e in r["residues"]]
    res = [e for e in res if e["interfaces"]]
    mols = [dict(mm, asa=_r(mm["asa"])) for mm in r["molecules"]]
    return dict(atoms=r["atoms"], heavy_atoms=r["heavy_atoms"], molecules=mols, interfaces=out, residues=res,
                interfaces_measured=len(r["interfaces"]), min_area_a2=float(min_area),   # (before the min_area filter)
                asa_complex=_r(r["asa_complex"]), asa_isolated=_r(r["asa_isolated"]), bsa_total=_r(r["bsa_total"]),
                timing={k: _r(v, 3) for k, v in r["timing"].items()})


def write_tables(job: Job, d: dict):
    _rows_csv(job.out("interfaces.csv"), [dict(f, molecule_1=f["labels"][0], molecule_2=f["labels"][1], kind_1=f["kinds"][0],
                                              kind_2=f["kinds"][1]) for f in d["interfaces"]],
              ["id", "molecule_1", "molecule_2", "kind_1", "kind_2", "area", "dg", "dg_apolar", "dg_polar", "stab",
               "p_value", "css", "n_res1", "n_res2", "n_atoms1", "n_atoms2", "n_hbonds", "n_salt_bridges",
               "n_disulfides", "n_hydrophobic", "n_pi", "n_contacts"])
    rows = []
    for f in d["interfaces"]:
        for x in f["residues"]:
            rows.append(dict(interface=f["id"], molecule=f["labels"][x["side"] - 1], chain=x["chain"], residue=x["seq"],
                             name=x["name"], asa=x["asa"], bsa=x["bsa"],
                             bsa_share=_r(x["bsa"] / x["asa"], 3) if x["asa"] else "", dg=x["dg"]))
    _rows_csv(job.out("interface_residues.csv"), rows,
              ["interface", "molecule", "chain", "residue", "name", "asa", "bsa", "bsa_share", "dg"])
    rows = []
    for f in d["interfaces"]:
        for b in f["bonds"]:
            c1, n1, r1 = b["r1"].split(":")
            c2, n2, r2 = b["r2"].split(":")
            rows.append(dict(interface=f["id"], kind=b["kind"], chain_1=c1, residue_1=n1, name_1=r1, atom_1=b["n1"],
                             chain_2=c2, residue_2=n2, name_2=r2, atom_2=b["n2"], distance=b["d"]))
    _rows_csv(job.out("interface_bonds.csv"), rows,
              ["interface", "kind", "chain_1", "residue_1", "name_1", "atom_1", "chain_2", "residue_2", "name_2",
               "atom_2", "distance"])
    rows = []
    for f in d["interfaces"]:
        for c in f["contact_map"]:
            rows.append(dict(interface=f["id"], residue_1=c["r1"], residue_2=c["r2"], min_distance=c["min_d"],
                             atom_pairs=c["n"], dominant=c["dominant"],
                             classes=" ".join(f"{k}:{v}" for k, v in sorted(c["counts"].items()))))
    _rows_csv(job.out("contact_map.csv"), rows,
              ["interface", "residue_1", "residue_2", "min_distance", "atom_pairs", "dominant", "classes"])


@themed
def figure(path: str, d: dict, name: str = ""):
    """Buried area and solvation energy of the largest interfaces."""
    import matplotlib.pyplot as plt
    f = d["interfaces"][:30]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, max(3.2, 0.9 + 0.24 * len(f))), sharey=True)
    fig.subplots_adjust(top=1 - 0.75 / fig.get_figheight(), bottom=0.12, left=0.2, right=0.98, wspace=0.08)
    y = np.arange(len(f))
    lab = [x["label"] for x in f]
    a1.barh(y, [x["area"] for x in f], color=T.series[0])
    a1.set(yticks=y, yticklabels=lab, xlabel="interface area (Å²)")
    a1.invert_yaxis()
    a2.barh(y, [x["dg"] for x in f], color=[T.series[0] if x["dg"] < 0 else T.series[1] for x in f])
    a2.axvline(0, color=T.axis, lw=0.8)
    a2.set(xlabel="solvation ΔG (kcal/mol, negative: favourable)")
    for a in (a1, a2):
        grid_y(a)
    title(fig, "Interfaces", f"{name} · {len(d['interfaces'])} interfaces (largest {len(f)} shown)")
    fig.savefig(path)
    plt.close(fig)


@logged
def run_interfaces(project: Project, job, log=print) -> dict:
    from . import interfaces as ifc
    from . import modelval as mv
    from .importmap import _write
    job = project.job(job)
    s = settings_of(job, InterfacesSettings)
    t0 = time.time()
    path, m = mv.resolve_model(project, s, job.params.get("model_job"), log=log)
    m = mv.select_chains(m, s.chains)
    log(f"[interfaces] {os.path.basename(path)}: {len(m):,} atoms, ligands {s.ligands}")
    r = ifc.analyze(m, ligands=s.ligands, probe=s.probe_a, n_points=int(s.points), log=log)
    A = r["_atoms"]
    tmap = np.cumsum(A.heavy) - 1                                     # analysis atom -> trace atom (heavy atoms)
    d = public(r, tmap, float(s.min_area_a2 or 0))
    model = mv.subset(m, A.src)
    mv.write_cif(job.out("model.cif"), model, name=job.name)
    # the page: a molecular surface map and the model's trace on its grid
    t1 = time.perf_counter()
    hv = A.heavy & ~A.water
    if not hv.any():                                 # (surface_map's min / max of nothing: a numpy error)
        raise ValueError(f"Interfaces: the model{' chains ' + s.chains if str(s.chains or '').strip() else ''} hold no "
                         "atoms but waters and hydrogens: nothing to analyse")
    vol, sp, origin = surface_map(A.xyz[hv], A.radius[hv], s.surface_spacing_a)
    _write(job.out("surface.mrc"), vol, sp, origin)
    rel = pathmap.rel(job.find("surface.mrc"), project.root)
    mv.write_trace(job.out("model_trace.json"), model, sp, origin, rel)
    t_surf = time.perf_counter() - t1
    d.update(model=pathmap.rel(path, project.root) if str(path).startswith(str(project.root)) else str(path),
             surface=dict(map=rel, spacing_a=round(sp, 4), box=int(vol.shape[0]), level=SURFACE_LEVEL, k=SURFACE_K,
                          seconds=round(t_surf, 2)),
             settings=params_of(s), definitions="fastPISA 0.5.0 (PISA-calibrated), COCOMAPS 2.0 interaction classes")
    with open(job.out("interfaces.json"), "w", encoding="utf-8") as f:
        json.dump(d, f)
    write_tables(job, d)
    if d["interfaces"]:
        figure(job.out("interfaces.png"), d, f"{job.name} · {os.path.basename(path)}")
    warnings = []
    occ = np.asarray(m.occ, float)[A.src][A.heavy]
    if len(occ) and (occ < 0.999).mean() > 0.10:
        # (fastPISA's benchmark: 33 % median error in buried area above 10 % partial occupancy)
        warnings.append(f"{100 * (occ < 0.999).mean():.0f} % of the heavy atoms have occupancy below 1: the buried "
                        f"areas of such models are unreliable")
    n_poly = sum(1 for x in A.molecules if x["kind"] != "Ligand")
    n_lig = len(A.molecules) - n_poly
    if n_poly < 2 and not n_lig:                     # (from the molecules, not the rows the min_area filter kept)
        warnings.append("one polymer chain and no ligands: there is no interface to analyse")
    hidden = len(r["interfaces"]) - len(d["interfaces"])
    if hidden:
        warnings.append(f"{hidden} of {len(r['interfaces'])} interfaces bury less than min_area_a2 "
                        f"({float(s.min_area_a2):g} Å²) and are left out of the tables")
    if any("Ligand" in f["kinds"] for f in d["interfaces"]):
        warnings.append("ligand and ion interfaces are less accurate than chain pairs (fastPISA: area 6 % median "
                        "error; short-bond metals Mg / Mn / Fe buried 12-35 % more than PISA)")
    top = d["interfaces"][0] if d["interfaces"] else None
    poly = [f for f in d["interfaces"] if "Ligand" not in f["kinds"]]
    summ = dict(model=d["model"], atoms=int(r["atoms"]), molecules=len(A.molecules), polymer_chains=n_poly,
                interfaces=len(d["interfaces"]), polymer_interfaces=len(poly),
                largest_area_a2=top["area"] if top else 0.0, largest=top["label"] if top else "",
                largest_dg=top["dg"] if top else None,
                bsa_total_a2=d["bsa_total"], asa_complex_a2=d["asa_complex"],
                hbonds=sum(f["n_hbonds"] for f in d["interfaces"]),
                salt_bridges=sum(f["n_salt_bridges"] for f in d["interfaces"]),
                disulfides=sum(f["n_disulfides"] for f in d["interfaces"]),
                table=[dict(id=f["id"], label=f["label"], area=f["area"], dg=f["dg"], p_value=f["p_value"],
                            css=f["css"], n_hbonds=f["n_hbonds"], n_salt_bridges=f["n_salt_bridges"])
                       for f in d["interfaces"][:20]],
                ligands=s.ligands, timing=d["timing"], surface_seconds=round(t_surf, 2), warnings=warnings,
                seconds=round(time.time() - t0, 1))
    log(f"[interfaces] {len(d['interfaces'])} interfaces"
        + (f", largest {top['label']} {top['area']:.0f} A^2, dG {top['dg']:+.1f} kcal/mol" if top else "")
        + f"; surface map {vol.shape[0]}^3 at {sp:.2f} A in {t_surf:.1f} s")
    project.set_status(job, "finished", summ)
    return summ


def key(s: dict) -> str:
    if "interfaces" not in s:
        return ""
    if not s["interfaces"]:
        return "no interfaces"
    return (f"{s['interfaces']} interface{'s' if s['interfaces'] != 1 else ''} · largest {s.get('largest', '')} "
            f"{s.get('largest_area_a2', 0):.0f} Å²" + warn_mark(s))


def spec():
    """The Interfaces entry of jobs.registry()."""
    from .jobspec import Input, JobSpec
    from .modelval import MODEL_JOBS
    return JobSpec("Interfaces", "the interfaces of an atomic model (no map): buried surface area, solvation energy, "
                   "P-value and CSS (PISA's, as fastPISA computes them), hydrogen bonds, salt bridges, disulfides and "
                   "the interaction classes of each residue pair; the model's molecular surface for the page",
                   InterfacesSettings,
                   (Input("model_job", MODEL_JOBS, optional=True, require=("model",),
                          doc="a job holding the model (a fit or refinement); or the model setting"),),
                   interfaces_job, run_interfaces, key=key, figures=("interfaces.png",), holds=())
