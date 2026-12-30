# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""What an import did, in plain words, for its job pages: the dashboard's job payload carries it as `imported`
(webapp /api/project/job), web/pages.js draws it (importCardHtml / importNote at the top of the page, stageStandIn,
stageImportedParticles, the ImportParticles page's table).

An import makes jobs that stand for work done elsewhere: ImportParticles makes an Import (the micrographs its file
names, registered by path - no movies), a MotionCtf (their pixel size, shape and the file's CTF - nothing corrected or
fitted here) and an Extract (the particles, read where they are); ImportMicrographs an Import (single images) and a
MotionCtf (single images, CTF fitted here or taken from a file); ParticleSets a joined Extract / MotionCtf. Their pages
were made for movies, picks and micrographs this machine made, so without such files they drew empty panels. `of`
says, for each such job, who made it from what, what its rows hold and whether the micrographs named are on this
machine (SAMPLE paths looked for, spread over the list), so the page can show the usual panel or say why not.

    of(project, job) -> None (not an import's job) or {kind, lead, rows [[label, text]], made_by {name, type}, made
       [{name, type, what}], source, on_disk {checked, found, total, of}, show_panel, optics_groups [...], ...}

kind: import_particles, import_micrographs, import_map, standin_import, standin_motionctf, imported_extract (and the
same three stand-in kinds for the jobs ImportMicrographs / ParticleSets make). Cached per job and catalog stamp.
"""
from __future__ import annotations

import os

import numpy as np

SAMPLE = 24                     # micrograph paths looked for on disk, spread over the list
_cache: dict = {}               # (root, job id, updated, status) -> info
_KEEP = 64

CTF_TEXT = {"fit": "the file's values (defocus U / V / angle per particle), corrected in every job - not fitted here",
            "flip": "the file's values, phase flip only", "none": "none (CTF = 1 in every job)"}


def wants(job) -> bool:
    """A job an import made, or an import itself."""
    p = job.params or {}
    return job.type in ("ImportParticles", "ImportMicrographs", "ImportMap") or bool(
        p.get("made_by") or p.get("imported") or p.get("from_micrographs") or p.get("micrographs_of")
        or p.get("particles_from") or p.get("joined"))


def of(project, job, stamp=None) -> dict | None:
    """The job's import record for its page (module docstring); None for other jobs. stamp: the catalog row's
    (status, updated) - the cache key (None: not cached)."""
    j = project.job(job)
    if not wants(j) or j.status != "finished":
        return None
    key = (project.root, j.id, stamp)
    if stamp is not None and key in _cache:
        return _cache[key]
    try:
        out = _make(project, j)
    except Exception as e:                           # noqa: BLE001 - the page draws without it
        out = dict(kind="error", lead=f"What this import did could not be read: {e}", rows=[])
    if out is not None:
        from .figjson import _clean
        out = _clean(out)
    if stamp is not None:
        _cache[key] = out
        while len(_cache) > _KEEP:
            _cache.pop(next(iter(_cache)))
    return out


# ------------------------------------------------------------------------------------------------- helpers
def _name(job_type: str) -> str:
    from .uimeta import display_name
    return display_name(job_type)


def _ref(j) -> dict:
    return dict(name=j.name, type=j.type, title=f"{_name(j.type)} {j.name[:3]}")


def _n(v) -> str:
    try:
        return f"{int(v):,}"
    except (TypeError, ValueError):
        return "–"


def _file(p) -> str:
    return os.path.basename(str(p or "")) or str(p or "")


def _secs(s) -> str:
    if s is None:
        return "–"
    s = float(s)
    return f"{s:.1f} s" if s < 10 else f"{s:.0f} s" if s < 120 else f"{s / 60:.0f} min"


def _maker(project, j):
    m = j.params.get("made_by") or j.params.get("micrographs_of") or j.params.get("from_micrographs") \
        or j.params.get("joined")
    try:
        return project.job(int(m)) if m else None
    except (KeyError, ValueError, TypeError):
        return None


def _bytes(b: float) -> str:
    return f"{b / 1e12:.2f} TB" if b >= 1e12 else f"{b / 1e9:.1f} GB" if b >= 1e9 else f"{b / 1e6:.0f} MB"


def _du(path: str) -> int:
    n = 0
    for r, _, fs in os.walk(path):
        for f in fs:
            try:
                n += os.path.getsize(os.path.join(r, f))
            except OSError:
                pass
    return n


def on_disk(project, import_job, extract=None) -> dict:
    """The micrographs an Import job registered: how many of SAMPLE (spread over them) are files on this machine, and
    whether they are image stacks standing in for micrographs (a file without micrograph names: each stack one)."""
    mv = project.movies(import_job)
    paths = mv["path"].tolist()
    total = len(paths)
    idx = np.unique(np.linspace(0, total - 1, min(SAMPLE, total)).round().astype(int)) if total else []
    look = [paths[i] for i in idx]
    found = sum(os.path.exists(project.abs(p)) for p in look)
    out = dict(total=total, checked=len(look), found=int(found), of="micrographs",
               first=_file(paths[0]) if paths else None, folder=os.path.dirname(paths[0]) if paths else None)
    if extract is not None and paths and extract.params.get("in_place"):
        from .project import STACK_LIST, stack_list
        p = os.path.join(extract.path, STACK_LIST)
        try:
            st = set(stack_list(p).get("stacks") or [])
        except (OSError, ValueError):
            st = set()
        if os.path.normpath(paths[0]) in st:
            out["of"] = "stacks"
    return out


def _disk_text(d: dict, maker_title: str) -> str:
    if d["of"] == "stacks":
        return (f"each of the {_n(d['total'])} image stacks stands in for a micrograph (the file names no micrographs "
                f"or coordinates): there are no micrographs to show")
    if not d["checked"]:
        return "no micrographs"
    if d["found"] == 0:
        return (f"not on this machine ({d['checked']} of the {_n(d['total'])} paths looked for, none found) - not "
                f"needed: the particles' images are read from their own files")
    if d["found"] < d["checked"]:
        return f"{d['found']} of {d['checked']} paths looked for are files here (some micrographs are missing)"
    return f"on this machine ({d['found']} of {d['checked']} paths looked for found): the micrograph panel shows them"


def _contrast(s: dict, p: dict) -> str:
    inv = s.get("inverted")
    ci = s.get("contrast_check") or {}
    if inv is None:
        return "–"
    copied = s.get("images") == "copied"
    what = ("dark in the file: inverted as copied, so every job sees white protein" if copied else
            "dark in the file: negated as read (stack sign -1), so every job sees white protein") if inv else \
        "white in the file: used as it is"
    given = str(p.get("invert") or "auto")
    if given in ("yes", "no"):
        return f"{what} (set by hand: invert {given})"
    if not ci:
        return what
    from .importparticles import contrast_numbers
    why = (f"decided from the data - the average of {_n(ci.get('images'))} sampled particles"
           + (f" (rule: {ci['rule']})" if ci.get("rule") else "") + ": " + contrast_numbers(ci)
           + (f", centre {float(ci['centre']):+.1f}" if ci.get("centre") is not None and ci.get("rule") != "centre"
              else "")
           + (f", background from the {ci['background']}" if ci.get("background") else "")
           + ("; the file says its images are phase-flipped" if ci.get("phase_flipped_input") else ""))
    return f"{what} ({why})"


def _duplicates(s: dict) -> str:
    d = s.get("duplicates_dropped")
    if not d:
        return "none (every row a different particle)"
    return (f"{_n(d)} rows left out: each repeats a particle already imported (the same micrograph and position, e.g. "
            f"a symmetry expansion); the first row of each was kept")


def _optics_groups(ex) -> list:
    rows = ex.params.get("optics_groups") or []
    out = []
    for r in rows:
        out.append(dict(group=r.get("rlnOpticsGroup"), name=r.get("rlnOpticsGroupName"), kv=r.get("rlnVoltage"),
                        cs_mm=r.get("rlnSphericalAberration"), q0=r.get("rlnAmplitudeContrast"),
                        apix=r.get("rlnImagePixelSize"), box=r.get("rlnImageSize"),
                        beam_tilt_mrad=[r["rlnBeamTiltX"], r.get("rlnBeamTiltY")] if "rlnBeamTiltX" in r else None))
    return out


def _group_counts(project, ex) -> dict:
    """Particles per optics group (the particle table's optics_group column; {} without one)."""
    try:
        t = project.table(ex, "particles")
        if "optics_group" not in t.columns:
            return {}
        g = np.asarray(t.read(["optics_group"])["optics_group"]).astype(np.int64)
    except Exception:                                # noqa: BLE001
        return {}
    u, c = np.unique(g, return_counts=True)
    return {int(a): int(b) for a, b in zip(u, c)}


# ------------------------------------------------------------------------------------------------- per kind
def _make(project, j) -> dict | None:
    if j.type == "ImportParticles":
        return _import_particles(project, j)
    if j.type == "ImportMicrographs":
        return _import_micrographs(project, j)
    if j.type == "ImportMap":
        return _import_map(project, j)
    mk = _maker(project, j)
    if j.type == "Import":
        return _standin_import(project, j, mk)
    if j.type == "MotionCtf":
        return _standin_motionctf(project, j, mk)
    if j.type == "Extract":
        return _imported_extract(project, j, mk)
    return None


def _particles_rows(project, s: dict, p: dict, ex) -> list:
    """The rows ImportParticles' page and its Extract's card share."""
    rows = []
    if s.get("box"):
        rows.append(["Box", f"{s['box']} px at {float(s['apix']):.4g} Å/px ({float(s.get('box_a') or s['box'] * s['apix']):.0f} Å)"])
    if s.get("images"):
        if s["images"] == "read in place":
            rows.append(["Images", f"read where they are, from {_n(s.get('files') or _nstacks(ex))} image files (not "
                                   f"copied into the project)"])
        else:
            size = _du(ex.data_path) if ex is not None else 0
            rows.append(["Images", "copied into the project" + (f" ({_bytes(size)})" if size else "")])
    rows.append(["Protein contrast", _contrast(s, p)])
    if s.get("ctf"):
        rows.append(["CTF", CTF_TEXT.get(s["ctf"], s["ctf"])])
    if s.get("optics_groups"):
        rows.append(["Optics groups", f"{_n(s['optics_groups'])} from the file (one voltage / Cs / amplitude contrast "
                                      f"for all)" if int(s["optics_groups"]) > 1 else "one"])
    if s.get("relion_optics") == "applied":
        rows.append(["RELION optics", "beam tilt / aberrations / magnification of the optics table applied as read"])
    if s.get("phase_shift"):
        rows.append(["Phase shift", "kept per particle (phase plate)"])
    if s.get("helical"):
        rows.append(["Helical", "filament ids, track lengths and psi priors kept"])
    rows.append(["Repeated rows", _duplicates(s)])
    return rows


def _nstacks(ex) -> int | None:
    if ex is None:
        return None
    from .project import STACK_LIST, stack_list
    try:
        return len(stack_list(os.path.join(ex.path, STACK_LIST)).get("stacks") or [])
    except (OSError, ValueError):
        return None


def _poses_text(s: dict, owner_title: str) -> str:
    if s.get("poses"):
        return (f"kept in {owner_title}" + (", with their half sets" if s.get("half_sets") else
                                             " (no half sets: a refinement splits them anew)")
                + (f", {s['classes']} classes" if s.get("classes") else ""))
    return "none in the file"


def _import_particles(project, j) -> dict:
    s, p = project.summary_of(j), j.params
    if p.get("live_pose_round"):                    # a refinement round kept for Live nodes (livebranch._pose_round)
        return _pose_round(project, j, s)
    made = []
    for k, what in (("import_job", "the micrographs the file names, registered by path (no movies)"),
                    ("micrographs_job", "their pixel size, shape and the file's CTF (nothing fitted here)"),
                    ("particles_job", "the particles: the input of 2D, 3D and the other particle jobs")):
        if s.get(k):
            try:
                made.append(dict(_ref(project.job(s[k])), what=what))
            except KeyError:
                pass
    ex = None
    if s.get("particles_job"):
        try:
            ex = project.job(s["particles_job"])
        except KeyError:
            ex = None
    rows = [["File", str(p.get("path") or s.get("source") or "")],
            ["Particles", f"{_n(s.get('particles'))} from {_n(s.get('micrographs'))} micrographs in "
                          f"{_n(s.get('files'))} image files"]]
    rows += _particles_rows(project, s, p, ex)
    rows.append(["3D poses", _poses_text(s, "this job")])
    ph = s.get("phase_seconds") or {}
    rows.append(["Time", _secs(s.get("seconds")) + (" (" + ", ".join(f"{k} {_secs(v)}" for k, v in ph.items()) + ")"
                                                    if ph else "")])
    lead = (f"Imported {_n(s.get('particles'))} particles of {_n(s.get('micrographs'))} micrographs from "
            f"{_file(p.get('path') or s.get('source'))}"
            + (f" in {_secs(s.get('seconds'))}" if s.get("seconds") is not None else "")
            + ("; images read where they are" if s.get("images") == "read in place" else
               "; images copied into the project" if s.get("images") else "")
            + ("; 3D poses kept" + (" with their half sets" if s.get("half_sets") else "") if s.get("poses") else "")
            + ".")
    return dict(kind="import_particles", lead=lead, rows=rows, made=made, source=p.get("path"))


def _pose_round(project, j, s: dict) -> dict:
    """A continuous refinement's round kept as a job of its own: nothing came from a file."""
    made = []
    try:
        made.append(dict(_ref(project.job(s["particles_job"])), what="the particle images these poses belong to"))
    except (KeyError, ValueError, LookupError):
        pass
    of = f"round {s.get('round')} of {s.get('round_of')}" if s.get("round_of") else "a refinement round"
    rows = [["Kept from", of], ["Particles", _n(s.get("particles"))],
            ["Images", "not copied: read from the particle job"],
            ["3D poses", _poses_text(s, "this job")]]
    if s.get("resolution_a"):
        rows.append(["Resolution of the round", f"{float(s['resolution_a']):.2f} Å"])
    lead = (f"The particles and poses of {of}, kept as they were when a Live node that runs during the collection "
            f"took them. The refinement goes on and rewrites its own poses; these stay.")
    return dict(kind="pose_round", lead=lead, rows=rows, made=made, source=None)


def _import_micrographs(project, j) -> dict:
    s, p = project.summary_of(j), j.params
    made = []
    for k, what in (("import_job", "the micrograph files, registered by path (single images, no movies)"),
                    ("micrographs_job", "their pixel size, shape and CTF: the micrograph panel")):
        if s.get(k):
            try:
                made.append(dict(_ref(project.job(s[k])), what=what))
            except KeyError:
                pass
    src = s.get("ctf") or p.get("ctf")
    ctf = {"fit": "fitted here, per micrograph", "cryosparc": f"taken from {_file(s.get('ctf_file') or p.get('ctf_file'))} "
           f"(cryoSPARC)", "relion": f"taken from {_file(s.get('ctf_file') or p.get('ctf_file'))} (RELION)",
           "none": "none (CTF = 1)"}.get(src, src or "–")
    rows = [["Files", str(p.get("micrographs") or p.get("root") or "")],
            ["Micrographs", f"{_n(s.get('micrographs'))} of {_n(s.get('files'))} files"],
            ["Pixel size", f"{s['apix']} Å/px" if s.get("apix") else "–"],
            ["Optics", f"{s.get('kv', '–')} kV, Cs {s.get('cs_mm', '–')} mm, amplitude contrast {s.get('amp_contrast', '–')}"],
            ["CTF", ctf], ["Images", s.get("read") or "–"]]
    if s.get("ctf_file_rows"):
        rows.append(["CTF file", f"{_n(s['ctf_file_rows'])} rows, {_n(s.get('matched'))} matched to a file"])
    rows.append(["Time", _secs(s.get("seconds"))])
    lead = (f"Imported {_n(s.get('micrographs'))} micrographs (single images, no movies) at {s.get('apix', '–')} Å/px; "
            f"CTF {ctf}.")
    return dict(kind="import_micrographs", lead=lead, rows=rows, made=made, source=p.get("micrographs"))


def _import_map(project, j) -> dict:
    s = project.summary_of(j)
    files = s.get("files") or {}
    rows = [["Source", str(s.get("source") or "")],
            ["Box", f"{s.get('box')} px at {s.get('apix')} Å/px"
             + (f" (header {s['apix_header']} Å/px)" if s.get("apix_header") and s.get("apix_header") != s.get("apix") else "")],
            ["Half maps", "yes" if s.get("half_maps") else "no"], ["Mask", "yes" if s.get("mask") else "no"],
            ["Files", ", ".join(f"{k} {v}" for k, v in files.items()) or "–"]]
    if s.get("resolution_a") is not None:
        rows.append(["Resolution", f"{s['resolution_a']} Å ({s.get('resolution_source', '')})"])
    if s.get("hand_flipped"):
        rows.append(["Hand", "flipped as imported"])
    if s.get("inverted"):
        rows.append(["Contrast", "inverted as imported"])
    lead = (f"Imported a map from {s.get('source')}: {s.get('box')} px at {s.get('apix')} Å/px, "
            + ("with half maps" if s.get("half_maps") else "no half maps")
            + (", with a mask" if s.get("mask") else "") + ".")
    return dict(kind="import_map", lead=lead, rows=rows, made=[], source=s.get("source"))


def _maker_info(project, mk) -> tuple[str, str, dict | None]:
    """(maker title, its source file, maker's summary)."""
    if mk is None:
        return "an import", "", None
    ms = project.summary_of(mk)
    src = mk.params.get("path") or mk.params.get("micrographs") or ms.get("source") or ""
    return f"{_name(mk.type)} {mk.name[:3]}", src, ms


def _extract_of(project, mk, ms):
    if mk is None or not ms or not ms.get("particles_job"):
        return None
    try:
        return project.job(ms["particles_job"])
    except KeyError:
        return None


def _standin_import(project, j, mk) -> dict:
    title, src, ms = _maker_info(project, mk)
    s, p = project.summary_of(j), j.params
    d = on_disk(project, j, _extract_of(project, mk, ms))
    if mk is not None and mk.type == "ImportMicrographs":
        lead = (f"Made by {title}: the {_n(d['total'])} micrographs themselves (single images, one frame each), "
                f"registered by path - no movies were imported.")
    elif mk is not None and mk.type == "ImportParticles":
        lead = (f"Made by {title} from {_file(src)}: no movies were imported; these {_n(d['total'])} rows stand for "
                f"the micrographs named in the file.")
    else:
        lead = f"Made by {title}: {_n(d['total'])} micrographs registered by path, no movies."
    rows = [["Made by", title + (f", from {src}" if src else "")],
            ["Rows", f"{_n(d['total'])} micrographs" + (f" in {p.get('root') or d['folder']}" if (p.get('root') or d['folder']) else "")],
            ["First", d["first"] or "–"],
            ["Files", _disk_text(d, title)],
            ["Used for", "naming the particles' micrographs (particle keys, duplicates, exports); no job reads the "
                         "files" if mk is not None and mk.type == "ImportParticles" else "the MotionCtf job's micrographs"]]
    return dict(kind="standin_import", lead=lead, rows=rows, made_by=_ref(mk) if mk else None, source=src,
                on_disk=d, show_panel=d["found"] > 0 and d["of"] != "stacks")


def _ctf_stats(project, mc) -> dict:
    m = project.micrographs(mc)
    if not len(m):
        return {}
    u, v = m["defocus_u"].to_numpy(float), m["defocus_v"].to_numpy(float)
    df, ast = 0.5 * (u + v), np.abs(u - v)
    ok = np.isfinite(df) & (df != 0)
    out = dict(n=len(m), apix=float(m["apix"].iloc[0]),
               shape=[int(m["nx"].iloc[0] or 0), int(m["ny"].iloc[0] or 0)])
    if ok.any():
        out.update(defocus=[float(np.median(df[ok])), float(np.min(df[ok])), float(np.max(df[ok]))],
                   astig=[float(np.median(ast[ok])), float(np.min(ast[ok])), float(np.max(ast[ok]))])
    return out


def _um(a) -> str:
    return f"{a / 1e4:.2f} µm"


def _standin_motionctf(project, j, mk) -> dict:
    title, src, ms = _maker_info(project, mk)
    p = j.params
    imp = None
    try:
        imp = project.job(j.inputs[0]) if j.inputs else None
    except KeyError:
        imp = None
    d = on_disk(project, imp, _extract_of(project, mk, ms)) if imp is not None and imp.type == "Import" else None
    c = _ctf_stats(project, j)
    ctf_mode = p.get("ctf", "fit")
    if mk is not None and mk.type == "ImportMicrographs":
        cs = p.get("ctf_source") or "fit"
        lead = (f"Made by {title}: single images, so no motion was corrected; "
                + ("the CTF was fitted here per micrograph." if cs == "fit" else
                   "no CTF (CTF = 1)." if cs == "none" else f"the CTF was taken from {_file(p.get('source'))}."))
        kind_rows = [["CTF", {"fit": "fitted here", "none": "none"}.get(cs, f"from {p.get('source') or cs}")]]
    elif mk is not None and mk.type == "ImportParticles":
        lead = (f"Made by {title} from {_file(src)}: nothing was motion-corrected or CTF-fitted here. Each row holds a "
                f"micrograph's pixel size, shape and the CTF the file gives (the median of its particles' defocus).")
        kind_rows = [["CTF", ("from the file: each micrograph's row is the median of its particles' defocus; the "
                              "particles keep their own" if ctf_mode == "fit" else CTF_TEXT.get(ctf_mode, ctf_mode))]]
    else:
        lead = (f"Made by {title}" + (f" ({p['source']})" if p.get("source") else "")
                + ": the micrograph rows of its inputs, joined; nothing was processed here.")
        kind_rows = []
    rows = [["Made by", title + (f", from {src}" if src else "")],
            ["Micrographs", f"{_n(c.get('n'))}" + (f", {c['shape'][0]} × {c['shape'][1]} px" if c.get("shape") and c["shape"][0] else "")],
            ["Pixel size", f"{c['apix']:.4g} Å/px" if c.get("apix") else "–"],
            ["Optics", f"{float(p.get('kv') or 0):g} kV, Cs {float(p.get('cs_mm') or 0):.3g} mm, amplitude contrast "
                       f"{float(p.get('amp_contrast') or 0):.3g}"]] + kind_rows
    if c.get("defocus"):
        rows.append(["Defocus", f"median {_um(c['defocus'][0])}, {_um(c['defocus'][1])} – {_um(c['defocus'][2])}"])
        rows.append(["Astigmatism", f"median {c['astig'][0]:.0f} Å, {c['astig'][1]:.0f} – {c['astig'][2]:.0f} Å"])
    if d is not None:
        rows.append(["Files", _disk_text(d, title)])
    show = True if d is None else d["found"] > 0 and d["of"] != "stacks"
    if mk is not None and mk.type == "ImportMicrographs":
        show = True                                    # (its own MotionCtf run made the panel's statistics)
    return dict(kind="standin_motionctf", lead=lead, rows=rows, made_by=_ref(mk) if mk else None, source=src,
                on_disk=d, show_panel=show, ctf=c)


def _imported_extract(project, j, mk) -> dict:
    title, src, ms = _maker_info(project, mk)
    s, p = project.summary_of(j), j.params
    try:
        mc = project.job(p["micrographs"]) if p.get("micrographs") else None
        imp = project.job(mc.inputs[0]) if mc is not None and mc.inputs else None
    except KeyError:
        mc = imp = None
    d = on_disk(project, imp, j) if imp is not None and imp.type == "Import" else None
    joined = mk is not None and mk.type == "ParticleSets"
    if joined:
        lead = (f"Made by {title}: {_n(s.get('particles'))} particles of {_n(s.get('micrographs'))} micrographs "
                f"joined from {p.get('source', '').replace('joined ', '') or 'its inputs'}"
                + (", read where they are" if p.get("in_place") or s.get("images") == "read in place" else "") + ".")
    else:
        lead = (f"Made by {title} from {_file(src or p.get('source'))}: {_n(s.get('particles'))} particles of "
                f"{_n(s.get('micrographs'))} micrographs, "
                + ("read where they are from the file's image stacks" if s.get("images") == "read in place" else
                   "copied into the project") + " - nothing was cut from micrographs here.")
    rows = [["Made by", title + (f", from {src}" if src else "")],
            ["Particles", f"{_n(s.get('particles'))} from {_n(s.get('micrographs'))} micrographs"]]
    rows += _particles_rows(project, dict(s, files=_nstacks(j) if p.get("in_place") else None), mk.params if mk else {}, j)
    if ms is not None and mk.type == "ImportParticles":
        rows.append(["3D poses", _poses_text(ms, title)])
    if d is not None:
        rows.append(["Micrographs", _disk_text(d, title)])
    og = _optics_groups(j)
    if og:
        cnt = _group_counts(project, j)
        for g in og:
            if g["group"] is not None and int(g["group"]) in cnt:
                g["particles"] = cnt[int(g["group"])]
    show = d is not None and d["found"] > 0 and d["of"] != "stacks"
    return dict(kind="imported_extract", lead=lead, rows=rows, made_by=_ref(mk) if mk else None, source=src,
                on_disk=d, show_panel=show, optics_groups=og,
                poses_job=_ref(mk) if ms is not None and mk.type == "ImportParticles" and ms.get("poses") else None)
