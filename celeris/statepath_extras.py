# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""StatePathway (statepath.py), the heavy part after the landscape: state maps and models, docking, class
comparison, presence per state, the page's scenes."""
from __future__ import annotations

from . import modparts
modparts.part(__name__, "statepath")          # (this file's code runs in statepath's namespace: modparts.include)

import json
import os

import numpy as np

from .statepath_structure import (
    ANM_CUTOFF_A, CONTACT_A, buried_area, chain_contacts, chain_motions_in_bodies, chain_zones, clashes,
    compare_structures, core_occupancy, density_coefficients, frame_centre, named_bodies)
from .statepath_coords import _match, latent_volume


# ================================================================================================ older jobs
EXTRAS_VERSION = 1


def extras_dir(project, job) -> str:
    return os.path.join(project.root, "data", f"{project.job(job).id:03d}", "statepath")


def _path_coordinates(path_pdb: str) -> np.ndarray:
    """Every model's atom coordinates of a multi-model PDB file written by modelmorph.write_models_pdb, (F, N, 3)."""
    out, cur = [], []
    with open(path_pdb, encoding="utf-8") as f:
        for ln in f:
            if ln.startswith("ENDMDL"):
                out.append(np.asarray(cur, np.float64))
                cur = []
            elif ln.startswith(("ATOM", "HETATM")):
                try:
                    cur.append((float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
                except ValueError:
                    continue
    if cur:
        out.append(np.asarray(cur, np.float64))
    n = min(len(x) for x in out) if out else 0
    return np.stack([x[:n] for x in out]) if out else np.zeros((0, 0, 3))


def _model_extras(project, job, s, summ, C, L, log=print) -> dict:
    """The models' part of extras() from the job's model files (states' models, path.pdb, model_trace.json)."""
    from . import modelmorph as mm
    from . import modelval as mv
    from .modelgeom import WATER
    from .modelrefine import input_model
    mo = summ.get("models") or {}
    nb = len(L["basins"])
    contact_a = float(job.params.get("contact_a") or CONTACT_A)
    anm_a = float(job.params.get("anm_cutoff_a") or ANM_CUTOFF_A)
    md = os.path.join(job.path, "models")
    states = [mv.read_model(os.path.join(md, f"state{k + 1:02d}.cif")) if os.path.exists(os.path.join(md, f"state{k + 1:02d}.cif"))
              else None for k in range(nb)]
    path, model = mv.resolve_model(project, s, job.params.get("model_job"), log=log)
    model = input_model(mv.select_chains(model, s.chains))
    model = mv.subset(model, np.flatnonzero(~np.isin(model.resname.astype(str), WATER)))
    names = mv.source_entity_names(project, path, model.chain)
    log(f"[pathway] chain names from {os.path.basename(path)}'s source: {sum(1 for v in names.values() if v)} of "
        f"{len(names)} named")
    pl = mo.get("placement") or {}
    placed = None
    if pl.get("shift_a") is not None:
        placed = mv.moved(model, np.eye(3), np.asarray(pl["shift_a"], np.float64))
    flipped = bool(mo.get("frames_mirrored"))
    out = dict(chain_names={c: names.get(c, "") for c in sorted(set(model.chain.tolist()))},
               frames_res_a=mo.get("frames_res_a"), fit_steps=mo.get("fit_steps", 1), states=mo.get("states"))
    mean_map, mapix = latent_volume(project, C, np.zeros(len(C["axes"])))
    same_atoms = lambda a, b: a is not None and b is not None and len(a) == len(b)        # noqa: E731
    cache = {}

    def measures(key, m):
        if key not in cache:
            cache[key] = (chain_contacts(m, contact_a), buried_area(m))
        return cache[key]
    route_states = list(L["main_route"])
    steps = []
    for a, b in zip(route_states[:-1], route_states[1:]):
        if same_atoms(states[a], states[b]):
            ca_, ba_ = measures(a, states[a])
            cb_, bb_ = measures(b, states[b])
            steps.append(dict(a=a + 1, b=b + 1, **compare_structures(states[a], states[b], contact_a, anm_a,
                                                                     ba_, bb_, ca_, cb_)))
            log(f"[pathway] state {a + 1} -> {b + 1}: rms {steps[-1]['rms_a']:.2f} A")
    sf = (mo.get("start_frame") or {}).get("frame")
    frames = summ.get("frames") or []
    start = None
    if sf and sf - 1 < len(frames) and frames[sf - 1].get("kind") == "state":
        lab = frames[sf - 1].get("label") or ""
        start = int(lab.split()[-1]) - 1 if lab.split()[-1].isdigit() else None
    if start is None and route_states:
        start = route_states[0]
    floor = None
    if placed is not None and start is not None and same_atoms(placed, states[start]):
        c0, b0 = measures("input", placed)
        ck, bk = measures(start, states[start])
        floor = dict(state=start + 1, **compare_structures(placed, states[start], contact_a, anm_a, b0, bk,
                                                           c0, ck))
    out["changes"] = dict(steps=steps, floor=floor,
                          clashes=dict(input=None if placed is None else clashes(placed),
                                       states=[None if m is None else clashes(m) for m in states]),
                          note="state to state along the route; floor = the docked input model against the state the "
                               "fit started in (how much fitting alone changes these measures)")
    # presence on the states' own reconstructions, in zones of each state's own model
    cores = []
    for k in range(nb):
        p_ = job.find(f"class{k + 1:02d}_map_nomask.mrc") or job.find(f"class{k + 1:02d}_map.mrc")
        cores.append(p_ if (summ.get("class_table") or [{}] * nb)[k].get("resolution_a") and p_ else None)

    def loader(p_, k):
        def f():
            if p_ is None:
                v, ap = latent_volume(project, C, L["basins"][k]["centre"])
            else:
                v, ap = read_map(p_)
            if flipped:
                from .voltools import flip_hand
                v = np.asarray(flip_hand(v))
            return v, ap
        return f
    out["occupancy"] = core_occupancy(states, [loader(cores[k], k) for k in range(nb)], mean_map.shape, mapix, names,
                                      s.occupancy_threshold)
    out["occupancy_source"] = ("the states' reconstructions" if any(cores) else
                               "the latent model's maps at the states' centres")
    out["occupancy_varying"] = varying_chains(out["occupancy"])
    if C["kind"] == "linear":
        try:
            out["density_route"] = linear_density(project, C, states + ([placed] if placed is not None else []),
                                                  mean_map.shape, mapix, np.zeros(3), flipped)
        except Exception as e:                              # noqa: BLE001
            log(f"[pathway] density along the route not measured: {e}")
    # the bodies along the route from the path's models (the job's own domains, from model_trace.json)
    pp = os.path.join(md, "path.pdb")
    if os.path.exists(pp):
        m0 = mv.read_pdb(pp)
        xyz = _path_coordinates(pp)
        if xyz.shape[0] >= 2 and xyz.shape[1] == len(m0):
            res = mm.residue_atoms(m0)
            traj = xyz[:, res["idx"]]
            domains = None
            tp = job.find("model_trace.json")
            if tp:
                with open(tp, encoding="utf-8") as f:
                    tr = json.load(f)
                tk = [str(k) for k in tr["residues"]["key"]]
                rk = res["key"].tolist()
                if len(tk) == len(rk) and all(a.split(":", 1)[-1] == b.split(":", 1)[-1] for a, b in zip(tk, rk)):
                    # path.pdb is PDB format: two-character chain ids come back cut to one (a mitoribosome's "bb"
                    # read as "b", merged with chain b); the trace has the same residues in the same order, with
                    # the model's own chain ids
                    res = dict(res, key=np.asarray(tk), chain=np.asarray([k.split(":", 1)[0] for k in tk]))
                dmap = {k: (d - 1 if d else -1) for k, d in zip(tr["residues"]["key"], tr.get("domain") or [])}
                if dmap:
                    domains = np.asarray([dmap.get(k, -1) for k in res["key"].tolist()], int)
                    if (domains < 0).all():
                        domains = None
                    elif (domains < 0).any():
                        # the trace holds a reduced residue set on a large model: every other residue takes its
                        # nearest traced neighbour's body (the job found the bodies on all residues)
                        from scipy.spatial import cKDTree
                        known = np.flatnonzero(domains >= 0)
                        _, near = cKDTree(traj[0][known]).query(traj[0][domains < 0])
                        domains[domains < 0] = domains[known[near]]
            ana = mm.motion_analysis(traj, res, domains, 4)
            fa, fb = ana["compared"]
            bodies = [dict(domain=b["domain"], relative_to=b["relative_to"], angle_deg=round(float(b["angle_deg"]), 2))
                      for b in ana["bodies"]]
            nbod = named_bodies(ana["labels"], res, names, bodies)
            out["bodies_named"], out["split_chains"] = nbod["bodies"], nbod["split_chains"]
            out["chain_motions"] = chain_motions_in_bodies(traj, res, ana["labels"], names, fa, fb)[:40]
            out["chain_motion_reference"] = ("each chain relative to its own rigid body (the body holding most of its "
                                             "residues)")
            out["max_displacement_a"] = round(float(ana["disp0"].max()), 2)
            out["motion"] = dict(ana=ana, labels_frames=[f.get("label") for f in frames],
                                 kinds=[f.get("kind") for f in frames], points=[f.get("point") for f in frames])
            del traj, xyz
    return out


NO_ARROW_NOTE = ("The states' order along the route comes from their distances in the latent space (or the order the "
                 "user gives); an equilibrium ensemble has no arrow of time, so the order has no direction unless the "
                 "user anchors one end.")


def compare_classes(project, cj, uid, prob, core, log=print, copy=None) -> dict:
    """The states against a Class3D (or any class job) of the same particles: per class, the share of its particles in
    each state's core (and unassigned), and each state's share of each class. Reported, not forced to agree. copy:
    each row's symmetry copy (a landscape over copies): matched by (uid, copy) when the class job has copies too, else
    each copy takes its particle's class."""
    try:
        tab = project.table(cj, "particles")
        t = tab.read(["uid", "cls"] + (["copy"] if copy is not None and "copy" in tab.columns else []))
    except (KeyError, OSError, ValueError) as e:
        return dict(job=cj.name, error=str(e))
    if copy is None:
        row, ok = _match(np.asarray(uid, np.int64), np.asarray(t["uid"], np.int64))
    else:
        from .jobs import match_rows
        tc = np.asarray(t["copy"], np.int64) if "copy" in t else None
        row = match_rows(t["uid"], tc, np.asarray(uid, np.int64), None if tc is None else copy)
        ok = row >= 0
    cls = np.full(len(uid), -1)
    cls[ok] = np.asarray(t["cls"], np.int64)[row[ok]]
    ks = sorted(set(cls[ok].tolist()))
    nb = prob.shape[1]
    M = np.zeros((len(ks), nb + 1), int)
    for i, c in enumerate(ks):
        m = cls == c
        for k in range(nb):
            M[i, k] = int((core[m] == k).sum())
        M[i, nb] = int((core[m] < 0).sum())
    from math import log as ln
    # normalised mutual information of class and state over the cores: I / ((H_class + H_state) / 2), the arithmetic
    # mean of the two entropies (scikit-learn's default; 0 = independent, 1 = the same partition). Not divided
    # by the smaller entropy, which reads 1 whenever one partition refines the other.
    J = M[:, :nb].astype(float)
    tot = J.sum()
    nmi = None
    if tot > 0 and nb > 1 and len(ks) > 1:
        p = J / tot
        pc, ps = p.sum(1), p.sum(0)
        mi = sum(p[i, j] * ln(p[i, j] / (pc[i] * ps[j])) for i in range(len(ks)) for j in range(nb) if p[i, j] > 0)
        hc = -sum(x * ln(x) for x in pc if x > 0)
        hs = -sum(x * ln(x) for x in ps if x > 0)
        nmi = round(mi / max(0.5 * (hc + hs), 1e-12), 4)
    # each state's core: the class holding most of it, and that share
    best = []
    for k in range(nb):
        col = J[:, k]
        if col.sum() > 0:
            i = int(col.argmax())
            best.append(dict(state=k + 1, cls=int(ks[i]) + 1, share=round(float(col[i] / col.sum()), 4)))
    log(f"[pathway] vs {cj.name}: {int(ok.sum()):,} shared particles, normalised mutual information {nmi}")
    return dict(job=cj.name, shared=int(ok.sum()), classes=[int(c) + 1 for c in ks], counts=M.tolist(),
                columns=[f"state {k + 1}" for k in range(nb)] + ["unassigned"], nmi=nmi, best_class=best,
                nmi_definition="I(class; state) / ((H(class) + H(state)) / 2) over the states' cores: 0 independent, "
                               "1 the same partition")


def dock_model(project, job, s, C, mapix, morigin, mean_map, log=print) -> dict:
    """The input model (setting `model`, else the model input's) docked once into the latent model's mean map, or
    placed by its fit job: {path, model (as read, chains chosen, no waters), placed, names, flipped (it fits the
    mirrored map), out (the summary's record: model, atoms, chains, chain_names, frames_res_a, placement, consensus,
    frames_mirrored, compared), warnings}."""
    from . import modelmorph as mm
    from . import modelval as mv
    from .modelgeom import WATER
    from .modelrefine import input_model
    warnings = []
    mj = project.job(job.params["model_job"]) if job.params.get("model_job") not in (None, "", 0) else None
    path, model = mv.resolve_model(project, s, job.params.get("model_job"), log=log)
    model = input_model(mv.select_chains(model, s.chains))
    model = mv.subset(model, np.flatnonzero(~np.isin(model.resname.astype(str), WATER)))
    names = mv.source_entity_names(project, path, model.chain)
    res_frames = float(C["filter_res_a"])
    if C["kind"] == "linear":
        res_frames = max([res_frames] + [float(a.get("display_res_a") or res_frames) for a in C["axes"]])
    out = dict(model=os.path.basename(path), atoms=int(len(model)), chains=len(set(model.chain.tolist())),
               chain_names={c: names.get(c, "") for c in sorted(set(model.chain.tolist()))}, frames_res_a=res_frames)
    flipped = False
    if mj is not None and not s.model.strip():
        shift, src = mm.model_frame_shift(project, dict(source=C["latent"]), mj, (mean_map, mapix, morigin))
        placed = mv.moved(model, np.eye(3), shift) if np.abs(shift).max() > 1e-3 else model
        flipped = bool((project.summary_of(mj) or {}).get("hand_flipped") or mv.mirrored_fit(project, mj) is not None)
        out["placement"] = dict(how=f"{mj.name}'s fit, moved into the latent maps' frame ({src})",
                                shift_a=[round(float(x), 3) for x in shift])
    else:
        from .modelfit import fit_model
        log(f"[pathway] docking {os.path.basename(path)} ({len(model):,} atoms) into the mean map ({res_frames:.1f} A)")
        r = fit_model(model, mean_map, mapix, res_frames, morigin, search="global", log=log)
        placed, flipped = r["model"], bool(r["hand_flipped"])
        out["placement"] = dict(how="global search in the mean map (Fit model)", cc=round(float(r["cc"]), 4),
                                cc_other_hand=None if r["cc_other_hand"] is None else round(float(r["cc_other_hand"]), 4),
                                confidence=r.get("confidence"), hand_flipped=flipped)
    mean_t = mean_map
    if flipped:
        from .voltools import flip_hand
        mean_t = np.asarray(flip_hand(mean_map))
        warnings.append("the model fits the mirrored map better: its density is measured in the mirrored states' maps "
                        "(the reconstructions keep their own hand)")
    out["frames_mirrored"] = flipped
    q0 = mm.fit_quality(placed, mean_t, mapix, morigin, res_frames)
    out["consensus"] = dict(cc_mask=_r(q0["cc_mask"]), q_mean=_r(q0["q_mean"]))
    log(f"[pathway] consensus fit: CC_mask {q0['cc_mask']:.3f}, Q {q0['q_mean'] if q0['q_mean'] is not None else float('nan'):.3f}")
    # other models scored the same way
    cmp_ = []
    for spec in [x.strip() for x in s.compare_models.replace(";", ",").split(",") if x.strip()]:
        try:
            from .modelfit import fit_model
            from .voltools import flip_hand
            p2 = mv.model_source(project, spec, log=log)
            m2 = input_model(mv.read_model(p2))
            m2 = mv.subset(m2, np.flatnonzero(~np.isin(m2.resname.astype(str), WATER)))
            r2 = fit_model(m2, mean_map, mapix, res_frames, morigin, search="global", log=log)
            q2 = mm.fit_quality(r2["model"], np.asarray(flip_hand(mean_map)) if r2["hand_flipped"] else mean_map,
                                mapix, morigin, res_frames)
            cmp_.append(dict(model=spec, atoms=int(len(m2)), cc=round(float(r2["cc"]), 4), cc_mask=_r(q2["cc_mask"]),
                             q_mean=_r(q2["q_mean"]), hand_flipped=bool(r2["hand_flipped"])))
            log(f"[pathway] {spec}: fit cc {r2['cc']:.3f}, CC_mask {q2['cc_mask']:.3f}")
        except Exception as e:                                  # noqa: BLE001 - a comparison, not the job
            cmp_.append(dict(model=spec, error=str(e)[:300]))
    if cmp_:
        out["compared"] = [dict(model=os.path.basename(path), cc=out["placement"].get("cc"),
                                cc_mask=out["consensus"]["cc_mask"], q_mean=out["consensus"]["q_mean"], main=True)] + cmp_
    return dict(path=path, model=model, placed=placed, names=names, flipped=flipped, mean_t=mean_t, out=out,
                warnings=warnings)


DOCKED_FRAME = ("the latent model's maps (frames/), mirrored when frames_mirrored; coordinates in A from the map's first "
                "voxel (origin 0)")


def write_latent_state(project, job, k: int, vmap, mapix: float, grid, warnings: list, log=print,
                       why: str | None = None) -> str:
    """classNN_map.mrc of a state without a reconstruction of its own: the latent model's map at its centre. grid = the
    other states' reconstructions (box, pixel size, header origin): the map is resampled onto it (Fourier, about the
    centre voxel) and gets their origin, so every state's map is in one frame (a region job's reconstructions carry the
    region's origin) - ModelMorph's frames and the presence measurement read them alike; None: as the latent maps.
    why: why the core was not reconstructed (modes.group_skip: too few particles, or all in one half set)."""
    p = job.out(f"class{k + 1:02d}_map.mrc")
    if grid is None:
        project.write_mrc(p, vmap, mapix)
        return p
    from .voltools import resample
    b_, apix_r, origin = grid
    v, _ = resample(np.asarray(vmap, np.float32), mapix, apix_r, int(b_), dev="cpu")
    project.write_mrc(p, v.numpy(), apix_r, origin_a=origin)
    msg = (f"state {k + 1} has no reconstruction of its own ({why or 'too few core particles'}): its map is the latent "
           "model's at its centre (no half maps, so a Model along a motion on the states is not cross-validated)")
    warnings.append(msg)
    log(f"[pathway] {msg}")
    return p


STATE_MODEL_KEYS = ("elastic_weight", "iters", "rigid_bodies")    # the pathway's fit settings its models job takes


def queue_state_models(project, job, s, log=print) -> tuple:
    """The models of the states: a Model along a motion job on this pathway's states (their reconstructions along the
    route), queued now to run when this job has finished, with this job's model, chains and fit settings. (job name,
    None); (None, why) where no job could be made (a cluster node makes none) - the why goes into the summary
    (models_note), so the page says it, and into the log."""
    from . import modelmorph as mm
    try:
        if getattr(project, "remote", False):
            raise RuntimeError("this job ran on a cluster node, which makes no jobs")
        extra = {k: getattr(s, k) for k in STATE_MODEL_KEYS}
        new = mm.queue_states_job(project, job, job.params.get("model_job"), s.model, s.chains, extra)
        log(f"[pathway] the models of the states: {new.name} queued (Model along a motion on this job's states)")
        return new.name, None
    except Exception as e:                          # noqa: BLE001 - the pathway stands without its models
        why = (f"The models of the states were not queued ({e}): use Models of the states on this job's page to "
               "make the Model along a motion job.")
        log(f"[pathway] {why}")
        return None, why


def varying_chains(occ: dict, threshold: float = 0.75, n: int = 30) -> list:
    """Chains whose density is not the same in every state: present in some states and not others, or a relative level
    below threshold in some state; most absent first."""
    rows = []
    for c, v in occ.items():
        rel = [x for x in (v.get("relative") or []) if x is not None]
        pres = [x for x in (v.get("present") or []) if x is not None]
        if not rel:
            continue
        if min(rel) < threshold or (pres and len(set(pres)) > 1):
            rows.append(dict(chain=c, name=v.get("name", ""), relative=v.get("relative"), level=v.get("level"),
                             present=v.get("present"), min=round(float(min(rel)), 3)))
    rows.sort(key=lambda x: x["min"])
    return rows[:n]


def linear_density(project, C: dict, models: list, shape, apix: float, origin, flipped: bool) -> dict:
    """The chains' mean density along the route of a linear latent model, exactly: zones of the union of the given
    models (each chain where it sits in any state, so a chain that moves keeps its zone), zone means of the mean map and
    of each chosen mode (x its sd) -> density_coefficients. In the hand the models sit in."""
    from dataclasses import replace
    from .latent import PROVIDERS
    from .modelval import atom_fields
    from .voltools import flip_hand
    ms = [m for m in models if m is not None]
    if not ms:
        return {}
    u = replace(ms[0], **{f: np.concatenate([getattr(m, f) for m in ms]) for f in atom_fields(ms[0])})
    mean, basis, sd, _mask, _ap = PROVIDERS["Modes3D"]._arrays(project, C["latent"])
    bs = [float(sd[k - 1]) * np.asarray(basis[k - 1], np.float32) for k in C["modes"]]
    if flipped:
        mean = np.asarray(flip_hand(mean))
        bs = [np.asarray(flip_hand(b)) for b in bs]
    zones = chain_zones(u, np.asarray(mean).shape, apix, origin)
    coef = density_coefficients(mean, bs, zones)
    return dict(coefficients={c: [float(f"{x:.6g}") for x in v] for c, v in coef.items()}, modes=list(C["modes"]),
                zones="each chain's atoms in every state's model and the input (3 A)",
                note="m_c(z) = m_c0 + sum_k z_k m_ck exactly for a linear model; a value below zero means the model's "
                     "map is below zero in that chain's zone: extrapolation past where it is physical")


def model_frame_files(project, job, route_frames, mirrored_maps=None) -> list:
    """The route's frame files the models are drawn with (project-relative): frames/frame_NN.mrc, or with
    mirrored_maps (the frames mirrored, as the fit used them) frames/frame_NN_mirrored.mrc written from them."""
    if mirrored_maps is None:
        return [f["file"] for f in route_frames]
    out = []
    for f, (v, apix, _o) in zip(route_frames, mirrored_maps):
        p = os.path.join(project.root, f["file"]).replace(".mrc", "_mirrored.mrc")
        project.write_mrc(p, np.asarray(v), apix, "float16")
        out.append(project.rel(p))
    return out


def is_mirrored(project, job) -> bool:
    """Whether a StatePathway job's models sit in the mirrored frames: its summary says so (frames_mirrored), or -
    jobs made before it said - the warning it wrote, or its model job's fit was hand-flipped."""
    s = project.summary_of(job) or {}
    M = s.get("models") or s.get("presence") or {}
    if "frames_mirrored" in M:
        return bool(M["frames_mirrored"])
    if any("fits the mirrored map better" in str(w) for w in s.get("warnings") or []):
        return True
    pl = M.get("placement") or {}
    if "hand_flipped" in pl:
        return bool(pl["hand_flipped"])
    mj = (job.params or {}).get("model_job")
    if mj not in (None, "", 0):
        try:
            mjj = project.job(mj)
            from .modelval import mirrored_fit
            return bool((project.summary_of(mjj) or {}).get("hand_flipped") or mirrored_fit(project, mjj) is not None)
        except KeyError:
            return False
    return False


def model_view_frames(project, job) -> dict:
    """The frame maps the page shows the models in. A job that wrote its mirrored frames lists them in
    model_trace.json; an older job whose models sit in the mirrored frames gets them made now in its data folder
    (data/NNN/model_frames/, a cache: deleting it costs one rebuild). {maps: [project-relative paths], mirrored}."""
    import json as _json
    from .voltools import flip_hand
    tr_path = job.find("model_trace.json")
    if not tr_path or not os.path.exists(tr_path):
        raise ValueError(f"{job.name} has no models along the route")
    with open(tr_path, encoding="utf-8") as f:
        maps = list(_json.load(f).get("frame_maps") or [])
    if not is_mirrored(project, job) or all(m.endswith("_mirrored.mrc") for m in maps):
        return dict(maps=maps, mirrored=bool(maps) and all(m.endswith("_mirrored.mrc") for m in maps))
    d = os.path.join(job.data_path, "model_frames")
    os.makedirs(d, exist_ok=True)
    out = []
    for m in maps:
        src = os.path.join(project.root, m)
        dst = os.path.join(d, os.path.basename(m).replace(".mrc", "_mirrored.mrc"))
        if not os.path.exists(dst) or os.path.getmtime(dst) < os.path.getmtime(src):
            v, apix = read_map(src)
            project.write_mrc(dst, np.asarray(flip_hand(v)), apix, "float16")
        out.append(project.rel(dst))
    return dict(maps=out, mirrored=True)


def _mrc_shape_apix(path: str) -> tuple:
    import mrcfile
    with mrcfile.open(path, permissive=True, header_only=True) as f:
        h = f.header
        return (int(h.nz), int(h.ny), int(h.nx)), float(f.voxel_size.x)


def state_scene(project, job, k: int) -> dict:
    """What the page's 3D view shows for state k (1-based): the state's map - its reconstruction, else the latent
    model's map at its centre - and the model that sits in it, on one grid, so the viewer draws them together.

    The model is the state's own (models/stateNN.cif of a job that fitted one per state), else the input model docked
    once into the latent model's mean map (models/docked.cif, DOCKED_FRAME). When the model fits the mirrored map
    (is_mirrored) the map is shown mirrored (flip_hand, as the fit used it); a model in the latent maps' frame is moved
    onto the reconstruction's grid by the difference of the box centres (core_occupancy's rule). What is made here (a
    mirrored map, a moved model) is cached in data/NNN/statepath_view/ and made again when its source is newer.
    {state, map, map_file, kind (reconstruction | latent), mirrored, resolution_a, model, model_file, model_how, note}:
    project-relative paths; model None when the job kept no model."""
    from . import modelval as mv
    from .voltools import flip_hand
    summ = project.summary_of(job) or {}
    table = summ.get("class_table") or []
    row = next((r for r in table if r.get("cls") == k), None)
    if row is None:
        raise ValueError(f"{job.name} has states 1 to {len(table)}: no state {k}")
    rec = job.find(f"class{k:02d}_map.mrc")
    lat = os.path.join(job.path, "frames", f"state{k:02d}_latent.mrc")
    src = rec or (lat if os.path.exists(lat) else None)
    if src is None:
        raise ValueError(f"{job.name}: no map of state {k} (classNN_map.mrc or frames/stateNN_latent.mrc)")
    kind = "reconstruction" if rec and row.get("resolution_a") else "latent"
    mirrored = is_mirrored(project, job)
    vd = os.path.join(job.data_path, "statepath_view")

    def fresh(dst, *srcs):
        return os.path.exists(dst) and all(os.path.getmtime(dst) >= os.path.getmtime(x) for x in srcs if x)
    shown = src
    if mirrored:
        os.makedirs(vd, exist_ok=True)
        shown = os.path.join(vd, os.path.basename(src).replace(".mrc", "_mirrored.mrc"))
        if not fresh(shown, src):
            v, ap = read_map(src)
            project.write_mrc(shown, np.asarray(flip_hand(v)), ap, "float16")
    out = dict(state=k, map=project.rel(shown), map_file=project.rel(src), kind=kind, mirrored=mirrored,
               resolution_a=row.get("resolution_a"), model=None, model_file=None, model_how=None, note=None)
    # the model and the frame its coordinates are in: "shown" (the shown map's array, origin 0) or "latent"
    M = summ.get("models") or {}
    PR = summ.get("presence") or {}
    mfile, frame, how, lat_ref = None, None, None, None
    st = next((x for x in M.get("states") or [] if x.get("state") == k), None)
    if st and st.get("file") and os.path.exists(os.path.join(project.root, st["file"])):
        mfile = os.path.join(project.root, st["file"])
        if st.get("refined") and kind == "reconstruction":
            frame, how = "shown", f"state {k}'s model, refined against its reconstruction"
        else:
            fi = (st.get("frame") or 0) - 1
            fr = (summ.get("frames") or [])
            lat_ref = os.path.join(project.root, fr[fi]["file"]) if 0 <= fi < len(fr) else (lat if os.path.exists(lat) else None)
            frame, how = "latent", f"state {k}'s model, fitted into the latent model's map at the state's centre"
    elif PR.get("file") and os.path.exists(os.path.join(project.root, PR["file"])):
        mfile = os.path.join(project.root, PR["file"])
        fr0 = summ.get("frames") or []         # (every latent map is on the mean map's grid)
        lat_ref = os.path.join(project.root, fr0[0]["file"]) if fr0 else (lat if os.path.exists(lat) else None)
        frame, how = "latent", "the input model docked once into the latent model's mean map (the same placement in every state)"
    if mfile is None:
        out["note"] = ("This job kept no model for its states." + (f" The models of the states are in {summ['models_job']}."
                                                                   if summ.get("models_job") else ""))
        return out
    shift = np.zeros(3)
    if frame == "latent" and lat_ref and os.path.exists(lat_ref) and shown != lat_ref:
        sh_s, ap_s = _mrc_shape_apix(shown)
        sh_l, ap_l = _mrc_shape_apix(lat_ref)
        shift = frame_centre(sh_s, ap_s) - frame_centre(sh_l, ap_l)
    org = np.asarray(mv._origin(shown, _mrc_shape_apix(shown)[1]), float)
    shift = shift + org
    view_model = mfile
    if np.abs(shift).max() > 1e-3:
        os.makedirs(vd, exist_ok=True)
        view_model = os.path.join(vd, f"state{k:02d}_model.cif")
        if not fresh(view_model, mfile, shown):
            m = mv.read_model(mfile)
            mv.write_cif(view_model, mv.moved(m, np.eye(3), shift), f"state{k:02d}")
    out.update(model=project.rel(view_model), model_file=project.rel(mfile), model_how=how)
    return out


def read_map(path):
    from .maputil import read_mrc
    return read_mrc(path)


def _r(x, nd: int = 4):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)
