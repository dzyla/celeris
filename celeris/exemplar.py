# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Exemplar: checking, refining and building an atomic model in a map without a Celeris project of one's own.

    exemplar MAP MODEL [--half1 H1 --half2 H2] [--resolution R] [--sequence SEQ.fasta] [--name NAME] [--dir DIR]
             [--place auto|dock|morph|none] [--port PORT] [--no-browser] [--setup-only]
    exemplar --job ROOT JOB [--port PORT] [--no-browser]
    exemplar export SESSION [--out DIR] [--format html|pdf|none]

A session is a folder beside the files, ./exemplar/<name>/ (name: the model file's stem; --dir another parent): a small
Celeris project holding the map (an ImportMap job; the files linked, not copied), the model scored in it (a RefineModel
job of the model as given - settings score_only, all_atom off: written and scored as the job's model with the quick
report, not refined), and,
when the model does not sit in the map yet, the placement (a FitModel job: the global search; --place morph also pulls
its parts into their density, FitModel morph). session.json records the inputs (path, size, modification time) and the
jobs; started again with the same files the session goes on where it stopped (the editor's accepted edits live in the
edited job's data/NNN/model_edit/, as on a dashboard page). Placement: auto docks when the model's CC_mask in the map is
under modelmorph.PLACED_CC (0.3); dock always docks; morph docks and morphs; none never docks.

The page is the dashboard's model page of that job (web/modelreport.js + modeledit.js), served from a local dashboard on
the session's project (webapp.create; the queue runs there, so Save on the page makes a new RefineModel job as in any
project) and opened in the browser at /project#<job>. --job opens a job of an existing project the same way.

export writes the edited model as it is now (the accepted edits of the edited job replayed: modelzone.open_engine)
and its validation into SESSION/export/ (or --out): <stem>.cif, <stem>.pdb (modelzone.export_stem), the report scored on the same map, resolution
and contour (a RefineModel job of the edits, as Save makes, or of the model as it is with the full report - all-atom
contacts included - when it has none; report.json, residues.csv) and the job report
(validation_report.html, or .pdf with --format pdf: jobreport.export), plus export.json with the key numbers.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from . import pathmap

SESSION_FILE = "session.json"
VERSION = 1
KEY_NUMBERS = ("cc_mask", "q_mean", "q_expected", "rama_favoured_pct", "rama_outliers_pct", "rotamer_outliers_pct",
               "clash_score", "clash_kind", "bond_rmsd", "angle_rmsd", "map_model_masked_0.5_a", "work_minus_free_mean",
               "work_minus_free_limit", "atoms", "residues")


def _say(*a):
    print("[exemplar]", *a, flush=True)


def _stamp(path: str) -> dict | None:
    if not path:
        return None
    p = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(p):
        raise SystemExit(f"exemplar: {path} not found")
    st = os.stat(p)
    return dict(path=p, size=int(st.st_size), mtime=round(st.st_mtime, 3))


def session_dir(model: str, name: str = "", base: str = "") -> str:
    """./exemplar/<name>/ (or <base>/<name>): name = the model file's stem when not given."""
    b = os.path.basename(model)
    for ext in (".gz", ".cif", ".mmcif", ".pdb", ".ent"):          # (model.v1.0.cif -> model.v1.0, not model)
        if b.lower().endswith(ext):
            b = b[:-len(ext)]
    stem = "".join(c if c.isalnum() or c in "-_." else "_" for c in (name or b)).strip(".") or "model"
    return os.path.abspath(os.path.join(base or os.path.join(os.getcwd(), "exemplar"), stem))   # (no "/", no "..": inside base)


def read_session(root: str) -> dict:
    p = os.path.join(root, SESSION_FILE)
    if not os.path.isfile(p):
        raise SystemExit(f"exemplar: {root} is not an Exemplar session (no {SESSION_FILE})")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _write_session(root: str, d: dict):
    tmp = os.path.join(root, f"{SESSION_FILE}.tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
    pathmap.replace(tmp, os.path.join(root, SESSION_FILE))


def _same_inputs(a: dict, b: dict) -> bool:
    keys = ("map", "model", "half1", "half2", "sequence", "chains", "drop_chains")   # (older sessions: no chains = "")
    return all((a.get(k) or None) == (b.get(k) or None) for k in keys) and float(a.get("resolution") or 0) == float(b.get("resolution") or 0)


def _finished(prj, name) -> bool:
    if not name:
        return False
    try:
        return prj.store.job(name).status == "finished"
    except (KeyError, ValueError):
        return False


def start(map_path: str, model: str, half1: str = "", half2: str = "", resolution: float = 0.0, sequence: str = "",
          name: str = "", base: str = "", place: str = "auto", chains: str = "", drop_chains: str = "", log=_say) -> dict:
    """The session of these files: made (or the existing one with the same files reused), its jobs run here in this
    process; returns session.json's contents with root. chains / drop_chains choose the model's chains (FitModel's
    settings): the chosen chains are written as the session's model_chains.cif and that is scored and edited;
    drop_chains "auto" leaves out the chains chainsupport finds without density (after the scoring, or in the fit when
    the model is docked) - without it the suggestion is only said."""
    from . import api
    if bool(half1) != bool(half2):
        raise SystemExit("exemplar: give both half maps or neither")
    if place not in ("auto", "dock", "morph", "none"):
        raise SystemExit(f"exemplar: --place {place}: auto, dock, morph or none")
    inputs = dict(map=_stamp(map_path), model=_stamp(model), half1=_stamp(half1), half2=_stamp(half2),
                  sequence=_stamp(sequence), resolution=float(resolution or 0), chains=str(chains or "").strip(),
                  drop_chains=str(drop_chains or "").strip())
    if not inputs["half1"] and not inputs["resolution"]:
        raise SystemExit("exemplar: the map's resolution is needed (--resolution), or half maps to measure it from")
    root = session_dir(model, name, base)
    d = None
    if os.path.isfile(os.path.join(root, SESSION_FILE)):
        d = read_session(root)
        if not _same_inputs(d.get("inputs") or {}, inputs):
            raise SystemExit(f"exemplar: {root} is a session of other files (or another resolution or choice of chains): "
                             "choose another --name, or remove that folder")
    os.makedirs(root, exist_ok=True)
    prj = api.open(root, create=True)
    d = d or dict(version=VERSION, created=time.time(), inputs=inputs, place=place, jobs={})
    d["root"] = root
    J = d.setdefault("jobs", {})
    was = d.get("place", place)
    if was != place and J.get("edit"):
        from . import modelzone_api as mza
        if mza.edit_status(prj.store, J["edit"])["edits"]:
            raise SystemExit(f"exemplar: the session's model has edits made with --place {d.get('place')}: --place {place} "
                             "would start from another model (export it first, or choose another --name)")
    d["place"] = place
    if inputs["sequence"] and not d.get("sequence_added"):
        from . import sample
        with open(inputs["sequence"]["path"], encoding="utf-8") as f:
            sample.add_fasta(prj.store, f.read(), replace=True)
        d["sequence_added"] = True
    if not _finished(prj, J.get("map")):
        log(f"map {os.path.basename(inputs['map']['path'])}" + (" with its half maps" if inputs["half1"] else ""))
        r = prj.import_map(path=inputs["map"]["path"], half1=(inputs["half1"] or {}).get("path", ""),
                           half2=(inputs["half2"] or {}).get("path", ""), resolution_a=inputs["resolution"], link=True,
                           inline=True, log=False, label="map")
        J["map"] = r.name
        _write_session(root, d)
    from . import chainsupport as cs
    from . import modelval as mv
    mpath = inputs["model"]["path"]
    auto = inputs["drop_chains"].lower() == "auto"
    given_drop = "" if auto else inputs["drop_chains"]
    if inputs["chains"] or given_drop:                     # the chosen chains: the session's own copy of the model
        mpath = _chains_file(root, mpath, inputs["chains"], given_drop, log)
    if not _finished(prj, J.get("scored")):
        log(f"scoring {os.path.basename(mpath)} in the map (the quick validation report; not refined)")
        r = prj.refine_model(map=J["map"], model=mpath, score_only=True, all_atom=False, resolution_a=inputs["resolution"], rotamers=False,
                             adp=False, build_side_chains=False, morph="off", inline=True, log=False, label="model")
        J["scored"] = r.name
        J.setdefault("edit", r.name)
        _write_session(root, d)
    S = prj.store.summary_of(prj.store.job(J["scored"])) or {}
    from .modelmorph import PLACED_CC
    from .modelval import cc_calibrated
    cc = cc_calibrated(S)                                  # (the atom-radius CC PLACED_CC was set on)
    want = place in ("dock", "morph") or (place == "auto" and cc is not None and cc < PLACED_CC)
    sup = S.get("chain_support") or {}
    if sup.get("suggest") and not want:                    # placed: the chains without density, said or (auto) dropped
        if auto and not J.get("scored_kept"):
            drop = cs.resolve_drop("auto", sup)
            log(f"--drop-chains auto: chain{'s' if len(drop) > 1 else ''} {', '.join(drop)} have no density in the map: left out")
            mpath = _chains_file(root, mpath, "", ",".join(drop), log)
            r = prj.refine_model(map=J["map"], model=mpath, score_only=True, all_atom=False, resolution_a=inputs["resolution"], rotamers=False,
                                 adp=False, build_side_chains=False, morph="off", inline=True, log=False, label="model_kept")
            J["scored"] = J["scored_kept"] = r.name
            d["dropped_chains"] = drop
            _write_session(root, d)
            S = prj.store.summary_of(prj.store.job(J["scored"])) or {}
        elif not auto:
            log(f"chain{'s' if len(sup['suggest']) > 1 else ''} {', '.join(sup['suggest'])} have no density in the map "
                f"(per-chain CC / atom inclusion: Build > Chains in the map): --drop-chains {','.join(sup['suggest'])} or "
                "--drop-chains auto leaves them out, or delete them in Build")
    elif J.get("scored_kept"):
        mpath = _chains_file(root, mpath, "", ",".join(d.get("dropped_chains") or []), log)
    kind = "morph" if place == "morph" else "dock"         # the fit this --place wants; an earlier run's may be the other
    if want and (not _finished(prj, J.get("fit")) or J.get("fit_kind", "morph" if was == "morph" else "dock") != kind):
        why = f"atom-radius CC_mask {cc:.2f} < {PLACED_CC}: not placed in the map" if place == "auto" else f"--place {place}"
        log(f"docking the model ({why}): global search" + (", then the morph" if place == "morph" else ""))
        r = prj.fit_model(map=J["map"], model=mpath, resolution_a=inputs["resolution"], morph="morph" if place == "morph" else "off",
                          drop_chains="auto" if auto else "", inline=True, log=False, label="placed")
        F = prj.store.summary_of(prj.store.job(r.name)) or {}
        if (F.get("drop_chains_auto") or {}).get("dropped"):
            d["dropped_chains"] = F["drop_chains_auto"]["dropped"]
            log(f"--drop-chains auto: {', '.join(d['dropped_chains'])} had no density where the model docked: docked without them")
        elif (F.get("chain_support") or {}).get("suggest_input") and not auto:
            log(f"after docking, chains {', '.join(F['chain_support']['suggest_input'])} have no density: --drop-chains auto "
                "docks without them, or delete them in Build")
        J["fit"] = r.name
        J["fit_kind"] = kind
        _write_session(root, d)
    J["edit"] = J["fit"] if want else J["scored"]          # (--place changed before any edit: the model it asks for)
    d["edit_type"] = prj.store.job(J["edit"]).type
    _write_session(root, d)
    E = prj.store.summary_of(prj.store.job(J["edit"])) or {}
    log(f"session {root}: job {J['edit']} - CC_mask {_n(E.get('cc_mask'), 3)}, Q {_n(E.get('q_mean'), 3)}, "
        f"Ramachandran outliers {_n(E.get('rama_outliers_pct'), 2)} %, "
        + ("clashscore" if E.get("clash_kind") == "all-atom" else "heavy-atom contacts per 1000 atoms (the quick report: no clashscore)")
        + f" {_n(E.get('clash_score'), 1)}")
    return d


def _chains_file(root: str, path: str, chains: str, drop: str, log=_say) -> str:
    """The model with the chosen chains as the session's own file (model_chains.cif; the same choice: the same file)."""
    from . import chainsupport as cs
    from . import modelval as mv
    out = os.path.join(root, "model_chains.cif" if os.path.basename(path) != "model_chains.cif" else "model_kept.cif")
    m0 = mv.read_model(path)
    m = cs.split(m0, chains, drop)
    if m is not m0 or not os.path.exists(out):
        mv.write_cif(out, m, name=os.path.basename(path).rsplit(".", 1)[0])
        kept = list(dict.fromkeys(m.chain.astype(str).tolist()))
        log(f"model: chains {', '.join(kept)} of {os.path.basename(path)} ({len(m):,} atoms) -> {os.path.basename(out)}")
    return out


def _n(v, d):
    return "-" if not isinstance(v, (int, float)) else f"{v:.{d}f}"


def _edit_job(prj, d: dict):
    ref = (d.get("jobs") or {}).get("edit")
    if not ref:
        raise SystemExit(f"exemplar: the session at {d.get('root', '?')} has no model scored yet (it was stopped before): "
                         "run exemplar MAP MODEL again with the same files")
    return prj.store.job(ref)


def _export_snapshot(project, j, out: str, session: dict, eng) -> dict:
    """Take the committed model and queue its validation while the caller holds the editor's lock."""
    from . import modelval as mv
    from . import modelzone as mz
    os.makedirs(out, exist_ok=True)
    edits = eng.edit_count()                    # (with the edits folded into the base model)
    model = eng.written_model()               # (its disulfides the bonded ones: struct_conn / SSBOND)
    stem = mz.export_stem(j, eng)             # job number, type, version, edits: j003_RefineModel_v012_37edits
    try:                                      # an earlier export's model files here (its own list) under another name
        with open(os.path.join(out, "export.json"), encoding="utf-8") as f:
            was = json.load(f).get("files") or []
    except (OSError, ValueError):
        was = []
    for old in was:
        if re.fullmatch(r"[\w.-]+\.(cif|pdb)", str(old)) and old not in (f"{stem}.cif", f"{stem}.pdb"):
            try:
                os.remove(os.path.join(out, old))
            except OSError:
                pass
    mv.write_cif(os.path.join(out, f"{stem}.cif"), model, name=f"{os.path.basename(project.root)}" + (f" edited ({edits} edits)" if edits else ""))
    mv.write_pdb(os.path.join(out, f"{stem}.pdb"), model)
    info = dict(edits=edits, atoms=int(len(model)), files=[f"{stem}.cif", f"{stem}.pdb"], report=j.id)
    quick = "all_atom" in (project.summary_of(j) or {})
    if edits or quick:
        key = "0:full"
        if edits:
            # Undo and re-edit can preserve the edit count and the filesystem timestamp.
            if revision := getattr(eng, "files_revision", None):
                key = f"{edits}:revision:{revision}"
            else:
                import hashlib
                with open(os.path.join(mz.edit_dir(j), "state.json"), "rb") as f:
                    key = f"{edits}:state:{hashlib.file_digest(f, 'sha256').hexdigest()}"
        from . import restraints as rs          # a changed ligand dictionary keeps the files' revision: scored again
        if dictionaries := rs.user_key():
            key += f":dictionaries:{dictionaries}"
        done = (session.get("exports") or {}).get(key)
        if done:
            try:
                rep = project.job(done)
            except (KeyError, ValueError):
                pass
            else:
                if rep.status == "finished":
                    return dict(info, report=rep.id)
        nj = mz.save_as_job(project, j, eng, "exported") if edits else _full_report_job(project, j)
        info.update(report=nj.id, export_key=key)
    return info


def export(root: str, out: str = "", fmt: str = "html", log=_say) -> dict:
    """Write the session's model, residue table and validation report into out (default SESSION/export/)."""
    import torch
    from . import api
    from . import modelzone as mz
    d = read_session(root)
    prj = api.open(root)
    j = _edit_job(prj, d)
    out = os.path.abspath(out or os.path.join(root, "export"))
    with mz.edit_snapshot(mz.edit_dir(j)):
        eng = mz.open_engine(prj.store, j, device=torch.device("cpu"), log=lambda *a: None)
        taken = _export_snapshot(prj.store, j, out, d, eng)
    edits, files = taken["edits"], taken["files"]
    rep_job = prj.store.job(taken["report"])
    if key := taken.get("export_key"):
        from .scheduler import _claim, run_job
        log(f"scoring the edited model ({edits} edits)" if edits else "scoring the model with the full report")
        if _claim(prj.store, rep_job, inline=True):             # the dashboard may have already taken the queued job
            run_job(prj.store, rep_job.id, log=lambda *a: None)
        else:
            t0 = time.time()
            while prj.store.job(rep_job.id).status in ("queued", "waiting", "running") and time.time() - t0 < 3600:
                time.sleep(1.0)
        rep_job = prj.store.job(rep_job.id)
        if rep_job.status != "finished":
            raise SystemExit(f"exemplar: scoring the edited model failed (job {rep_job.name}): see its run log")
        d.setdefault("exports", {})[key] = rep_job.name
        _write_session(root, d)
    for name in ("report.json", "residues.csv"):
        p = rep_job.find(name)
        if p:
            shutil.copyfile(p, os.path.join(out, name))
            files.append(name)
    if fmt in ("html", "pdf"):
        from . import jobreport
        try:
            p = jobreport.export(prj.store, rep_job.id, fmt, os.path.join(out, f"validation_report.{fmt}"))
            files.append(os.path.basename(p))
        except jobreport.PdfUnavailable as e:
            log(f"no PDF ({e}): the HTML report instead (print it to PDF from the browser)")
            p = jobreport.export(prj.store, rep_job.id, "html", os.path.join(out, "validation_report.html"))
            files.append(os.path.basename(p))
    S = prj.store.summary_of(prj.store.job(rep_job.id)) or {}
    info = dict(session=root, job=j.name, report_job=rep_job.name, edits=edits, atoms=taken["atoms"],
                numbers={k: S.get(k) for k in KEY_NUMBERS if S.get(k) is not None}, files=files, time=time.time())
    with open(os.path.join(out, "export.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    log(f"exported to {out}: {', '.join(files)}")
    return info


def _full_report_job(prj, j):
    """A RefineModel job of the session's model as it is (no edits), scored with the full report (the session's own
    job has the quick one: no all-atom contacts) - queued, for export to run."""
    from .scheduler import queue_job
    sett = dict(score_only=True, resolution_a=float((j.params or {}).get("resolution_a") or 0), rotamers=False, adp=False,
                build_side_chains=False, morph="off", peptide_flips=False)
    inputs = {"model_job": j.id}
    if (j.params or {}).get("map") not in (None, "", 0):
        inputs["map"] = j.params["map"]
    return queue_job(prj, "RefineModel", inputs, sett, "exported")


def serve(root: str, job: str, port: int = 8765, host: str = "127.0.0.1", browser: bool = True):
    """The dashboard on this project, its page of `job` opened in the browser (until Ctrl+C)."""
    import socket
    import threading
    import webbrowser
    from . import siteconfig, webapp, webauth
    if not webapp._loopback(host) and not siteconfig.allowed("dashboard_network"):
        raise SystemExit(f"exemplar --host {host}: {siteconfig.policy('dashboard_network')['text']}")
    password, pw_kind = ("", "explicit")
    if not siteconfig.allowed("dashboard_password"):   # (the administrator's policy: every dashboard asks for its password)
        password, pw_kind = webauth.resolve()
    p = webapp.free_port(host, port)
    if p is None:
        raise SystemExit(f"exemplar: ports {port} - {port + webapp.PORT_TRIES} are in use: --port another one")
    # ?open=exemplar: the editor itself (the user asked for it); an address with /exemplar alone shows the job's light
    # first screen (dash.js CelerisRoute, web/modelreport.js lightScreen)
    url = f"http://{host}:{p}/project?open=exemplar#{job}/exemplar-full"
    _say(f"the model page: {url}  (Ctrl+C ends it; accepted edits are kept)")
    if password:                              # (the browser opened here logs in once through a short-lived link)
        url = webauth.login_url(f"http://{host}:{p}", password, 120.0, nxt=url.split(f":{p}", 1)[1])
    def _open():
        for _ in range(75):
            time.sleep(0.4)
            try:
                with socket.create_connection((host, p), timeout=1):
                    break
            except OSError:
                continue
        else:
            return
        _warm(host, p, job, password)
        webbrowser.open(url)
    if browser:
        threading.Thread(target=_open, daemon=True).start()
    import uvicorn
    from . import gpu
    if not gpu.started():                     # (as webapp.main: a dashboard starts no GPU backend - gpu.host_only; one a
        gpu.host_only(why="exemplar")         # placement just ran in this process keeps its own)
    workdir = os.path.join(root, ".exemplar_web")
    os.makedirs(workdir, exist_ok=True)
    app = webapp.create(workdir, root, password, host=host, port=p, password_kind=pw_kind)   # (not served: no self-update
    # restarts of this process; a password only where the administrator's policy asks for one)
    webapp.redact_server_logs()               # (uvicorn's loggers: no login token in a line; filters outlive its set-up)
    uvicorn.run(app, host=host, port=p, log_level="warning")


def _warm(host: str, port: int, job: str, password: str = ""):
    """Start the worker while the browser loads the page, so its attachment can reuse the map and restraints."""
    import urllib.request
    try:
        req = urllib.request.Request(f"http://{host}:{port}/api/project/modelzone/open", data=json.dumps({"job": job}).encode(),
                                     headers={"Content-Type": "application/json", "X-Celeris-Client": "exemplar",
                                              **({"X-Celeris-Password": password} if password else {})},
                                     method="POST")
        urllib.request.urlopen(req, timeout=2).read()
    except Exception:                         # noqa: BLE001 - only a head start: the page starts it itself
        pass


def _check_job(root: str, job: str):
    from .modelzone import EDIT_JOBS
    from .project import Project
    if not os.path.isfile(os.path.join(root, "project.db")):
        raise SystemExit(f"exemplar: no Celeris project at {root}")
    j = Project(root).job(int(job) if str(job).isdigit() else job)
    if j.type not in EDIT_JOBS or j.status != "finished":
        raise SystemExit(f"exemplar: {j.name} is a {j.type} job ({j.status}): a finished Refine model in map, Fit model "
                         "into map, Model from sequence or Structor job opens here")
    return j


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["export"]:
        ap = argparse.ArgumentParser(prog="exemplar export", description="the session's model as edited now, and its validation")
        ap.add_argument("session", help="the session folder (./exemplar/<name>)")
        ap.add_argument("--out", "-o", default="", help="the folder to write to (default: SESSION/export)")
        ap.add_argument("--format", "-f", default="html", choices=("html", "pdf", "none"), help="the validation report")
        a = ap.parse_args(argv[1:])
        export(os.path.abspath(a.session), a.out, a.format)
        return 0
    ap = argparse.ArgumentParser(prog="exemplar", description="Check, refine and build an atomic model in a map "
                                 "(the Celeris model page, no project needed). 'exemplar export SESSION' writes the result.")
    ap.add_argument("map", nargs="?", help="the map (.mrc / .map)")
    ap.add_argument("model", nargs="?", help="the atomic model (.cif / .pdb), in the map's frame")
    ap.add_argument("--half1", default="", help="unfiltered half map 1 (with --half2: FSC work / free, the resolution)")
    ap.add_argument("--half2", default="", help="unfiltered half map 2")
    ap.add_argument("--resolution", "-r", type=float, default=0.0, help="the map's resolution (A); needed without half maps")
    ap.add_argument("--sequence", "-s", default="", help="FASTA of the sample (the report's sequence check)")
    ap.add_argument("--name", default="", help="the session's name (default: the model file's stem)")
    ap.add_argument("--dir", default="", help="the folder that holds the sessions (default: ./exemplar)")
    ap.add_argument("--place", default="auto", choices=("auto", "dock", "morph", "none"),
                    help="auto: dock when the model is not in the map (CC_mask < 0.3); dock; morph: dock, then morph; none")
    ap.add_argument("--chains", default="", help="only these chains of the model (e.g. A,D)")
    ap.add_argument("--drop-chains", default="", help="leave these chains out (e.g. B,C); auto: the chains without density in "
                    "the map (measured per chain: CC, atom inclusion; said either way)")
    ap.add_argument("--job", nargs=2, metavar=("ROOT", "JOB"), help="open a job of an existing Celeris project instead")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser")
    ap.add_argument("--setup-only", action="store_true", help="make the session and stop (no page)")
    a = ap.parse_args(argv)
    if a.job:
        root = os.path.abspath(a.job[0])
        j = _check_job(root, a.job[1])
        if not a.setup_only:
            serve(root, j.name, a.port, browser=not a.no_browser)
        return 0
    if not a.map or not a.model:
        ap.error("give MAP and MODEL (or --job ROOT JOB)")
    d = start(a.map, a.model, a.half1, a.half2, a.resolution, a.sequence, a.name, a.dir, a.place, a.chains, a.drop_chains)
    if not a.setup_only:
        serve(d["root"], d["jobs"]["edit"], a.port, browser=not a.no_browser)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
