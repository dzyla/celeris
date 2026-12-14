# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Build the tomography panel: for every entry rank its tilt series by the
number of DEPOSITED particles (counted from the entry's own coordinate files: RELION stars, coordinate text / csv
files, instance-label volumes), keep the top series (`take`), link the chosen series' mdocs, movies or stacks and side
files read-only into DEST/inputs/<key>/, fetch the EMDB maps (template, answer) into DEST/references/, and write
DEST/panel.json + DEST/ranking/<key>.csv. Data are never copied or changed; a series without deposited particles is
never chosen.

    python scripts/tomo_panel_build.py DEST [--keys hiv,10988] [--no-fetch]

ENTRIES holds only what a user states for a data set (pixel size, voltage, Cs, dose, tilt axis from the mdoc,
super-resolution binning, gain, the particle's diameter and symmetry as deposited, a template from an INDEPENDENT EMDB
entry); every other setting is a Celeris default (scripts/tomo_panel_run.py). `data` = where the entry's files are: an
earlier download named by an environment variable (TOMO_PANEL_HIV, TOMO_PANEL_10988, TOMO_PANEL_13735; no default, the
build refuses an entry whose variable is unset) or DEST/data/<empiar> (fetched for the panel with celeris/empiar.py).
"""
from __future__ import annotations

import argparse
import csv
import glob
import gzip
import json
import os
import re
import shutil
import sys
import urllib.request

import numpy as np

# Entries whose files were downloaded before the panel name their folder by an environment variable (no default):
#   TOMO_PANEL_HIV     EMPIAR-10164's data folder (the RELION 5 tutorial's tilt series)
#   TOMO_PANEL_10988   EMPIAR-10988's DEF folder
#   TOMO_PANEL_13735   EMPIAR-13735's data folder
#   TOMO_PANEL_CELERIS_RUN  (RELION arm, hiv only) the Celeris arm's run folder whose tomograms carry the frame of the
#                      deposited coordinates (relion.frame_via)
ENV_HELP = dict(TOMO_PANEL_HIV="EMPIAR-10164's data folder", TOMO_PANEL_10988="EMPIAR-10988's DEF folder",
                TOMO_PANEL_13735="EMPIAR-13735's data folder",
                TOMO_PANEL_CELERIS_RUN="the Celeris arm's run folder (scripts/tomo_panel_run.py --out)")


class _Env(dict):
    """str.format_map values: the given keys, else an environment variable - refused when it is not set."""
    def __missing__(self, k):
        v = os.environ.get(k, "")
        if not v:
            raise SystemExit(f"set {k} to {ENV_HELP.get(k, 'its folder')} (no default: it is where your copy is)")
        return os.path.expanduser(v)


def expand(s: str, **known) -> str:
    """s with {dest}, {series} ... from known and {TOMO_PANEL_*} from the environment (refused when unset)."""
    return s.format_map(_Env(known))

# Every entry: why it is in, what a user states, where its answer is. {series} is a tilt series' name, {data} the
# entry's data folder ({dest}/data/<empiar> for entries fetched for the panel).
ENTRIES = {
    "hiv": dict(
        empiar="10164", data="{TOMO_PANEL_HIV}",
        why="K2 super-resolution MRC movies (7420 x 7676, a rectangular detector), gold fiducials, VLPs, dose-symmetric; "
            "the RELION 5 tutorial subset, with RELION's refined particles as the deposited answer",
        detector="Gatan K2 (super-resolution, rectangular)", movies="MRC", sample="purified VLPs with gold",
        scheme="dose-symmetric",
        count=dict(kind="relion_star", files="{data}/relion_ref/job015/run_data.star"),
        series_files=dict(mdoc="{data}/mdoc/{series}.mrc.mdoc", frames=["{data}/frames/{series}_*.mrc"]),
        take=5,
        import_=dict(apix=0.675, dose_per_tilt=3.0, kv=300.0, cs_mm=2.7, hand=-1),
        motion=dict(bin=2.0),
        particle=dict(template_emdb="2706", diameter_a=230.0, sym="C6"),
        truth=dict(format="relion_star", picks="{data}/relion_ref/job015/run_data.star", radius_a=50.0),
        # (RELION arm: the coordinates are in the gauge of the tutorial's alignment, of which no tomogram is kept;
        # RELION's own AreTomo2 tomograms sit 170-230 A away from them in z, the Celeris arm's tomograms - where they
        # refine to 9.3 A - hold them: registered through those, a deviation)
        relion=dict(frame_via="{TOMO_PANEL_CELERIS_RUN}/projects/hiv/data/015/Tomograms/{series}.mrc",
                    frame_via_why="no tomogram of the tutorial's alignment is deposited; RELION's AreTomo2 tomograms "
                                  "register onto the Celeris arm's at a z shift of +230 / +180 / -170 A (TS_43 / 45 / "
                                  "54), and the coordinates used as they were refined to 24.7 A in RELION"),
        answer=dict(emdb="3782", resolution_a=3.4,
                    note="EMD-3782 (3.4 A) and EMD-4015 (3.9 A) are from these tomograms; RELION 5's tutorial reaches "
                         "3.3 A (relion_ref/final)",
                    relion_map="{data}/relion_ref/final/postprocess.mrc", relion_mask="{data}/relion_ref/mask_fsc.mrc"),
    ),
    "10988": dict(
        empiar="10988", data="{TOMO_PANEL_10988}",
        why="K2 counting TIFF movies (3838 x 3710 rectangular, frames anti-transposed against the mdoc), FIB lamellae "
            "of S. pombe cells, no gold; deposited tomograms and cytosolic ribosome lists",
        detector="Gatan K2 (counting, rectangular)", movies="TIFF + dm4 gain", sample="FIB lamellae (cells)",
        scheme="dose-symmetric",
        count=dict(kind="lines", files="{data}/particle_lists/{series}_cyto_ribosomes.csv",
                   series_of=r"(TS_\d+)_cyto_ribosomes"),
        series_files=dict(mdoc="{data}/frames/mdocs_ori/{series}.mrc.mdoc", frames=["{data}/frames/{series}_*.tif"],
                          side=["{data}/frames/CountRef.dm4"]),
        take=6,
        import_=dict(apix=3.3702, kv=300.0, cs_mm=2.7),
        motion=dict(gain="CountRef.dm4"),
        # (RELION arm: the images' tilt axis - its frames are the mdoc's turned 90 deg, as TomoMotionCtf finds;
        # aligned with IMOD as 13735, for the same AreTomo2 build on an Ada node)
        relion=dict(tilt_axis_for_mdoc={"84.7": 174.7}, align="imod_patch",
                    align_why="the site's AreTomo2 1.1.3 build (sm_52 - sm_75, no PTX) ran on an RTX 4500 Ada node "
                              "and read every tilt as mean 0 / std 0, removing all as dark (the same stacks aligned "
                              "on an older node); IMOD patch tracking was run before that cause was found"),
        particle=dict(template_emdb="2858", diameter_a=300.0, sym="C1"),
        truth=dict(format="csv_xyz_vox", picks="{data}/particle_lists/{series}_cyto_ribosomes.csv",
                   tomograms="{data}/tomograms/{series}.rec", tomogram_apix=13.4808, radius_a=100.0),
        answer=dict(emdb="51648", resolution_a=11.0, note="EMD-51648: S. pombe 80S reproduced from DEF tomograms"),
    ),
    "13735": dict(
        empiar="13735", data="{TOMO_PANEL_13735}",
        why="Falcon 4 EER movies (4096 x 4096, square), FIB lamellae of human cells, low dose per tilt (2.36 e/A2 in "
            "the mdoc), thick specimens, mdoc tilt axis -154 deg while the images show about -95; deposited tomograms "
            "and ribosome labels",
        detector="Falcon 4i (EER, square)", movies="EER", sample="FIB lamellae (human cells), thick / low dose",
        scheme="dose-symmetric",
        count=dict(kind="labels", files="{data}/*/*/groundtruth/Ribo/*.*", series_of=r"Ribo/([^/.]+)\.(txt|mrc)$"),
        series_files=dict(mdoc="{data}/*/*/{series}/mdoc/{series}.mdoc", frames=["{data}/*/*/{series}/*.eer"]),
        take=6,
        import_=dict(apix=2.404, kv=300.0, cs_mm=2.7),
        motion=dict(),
        # (RELION arm: the images' axes, the mdoc's mirrored - psi = 90 - mdoc - as TomoMotionCtf finds)
        relion=dict(tilt_axis_for_mdoc={"-174.08": -95.92, "-154.08": -115.92},
                    # (aligned with IMOD after the site's AreTomo2 build, which has no code for the Ada GPU it ran
                    # on, read every tilt as mean 0 / std 0 and RELION wrote empty tilt-series stars; the harness now
                    # uses a build for sm_75 - sm_89 and fails such a job: checks/aretomo13735)
                    align="imod_patch",
                    align_why="the site's AreTomo2 1.1.3 build (sm_52 - sm_75, no PTX) ran on an RTX 4500 Ada node "
                              "and read every tilt as mean 0 / std 0, removing all as dark; RELION then wrote empty "
                              "tilt-series stars. IMOD patch tracking was run before that cause was found"),
        particle=dict(template_emdb="5592", diameter_a=300.0, sym="C1"),
        truth=dict(format="auto", picks="{data}/*/*/groundtruth/Ribo/{series}.*", tomograms="{data}/*/*/{series}/tomo/*.mrc",
                   tomogram_apix=9.616, radius_a=100.0),
        answer=dict(emdb="3883", resolution_a=2.9,
                    note="no STA map deposited for these series: EMD-3883 (human 80S, single particle) as the reference "
                         "map, independent of the template EMD-5592"),
    ),
    "10045": dict(
        empiar="10045", data="{dest}/data/10045",
        why="tilt stacks only (no movies), K2, purified S. cerevisiae 80S ribosomes with gold, the RELION 2 STA "
            "tutorial; deposited particle coordinates and its map EMD-3228",
        detector="Gatan K2", movies="tilt stacks (.mrcs)", sample="purified 80S ribosomes with gold",
        scheme="see the .order files",
        count=dict(kind="lines", files="{data}/data/ribosomes/Tomograms/*/{series}.coords",
                   series_of=r"([^/]+)\.coords$"),
        series_files=dict(stacks="{data}/data/ribosomes/Tomograms/*/{series}.mrcs",
                          side=["{data}/data/ribosomes/Tomograms/*/{series}.tlt",
                                "{data}/data/ribosomes/Tomograms/*/{series}.order"]),
        take=7,
        # dose from the .order files (1.7 e/A2 a tilt); the deposited stacks are aligned with the axis along y (RELION
        # 2's per-particle CTF model, which this tutorial's scripts use, takes the distance from the axis along x)
        import_=dict(apix=2.17, kv=300.0, cs_mm=2.7, tilt_axis_deg=90.0),
        motion=dict(),
        particle=dict(template_emdb="2858", diameter_a=300.0, sym="C1"),
        truth=dict(format="coords_xyz_vox", picks="{data}/data/ribosomes/Tomograms/*/{series}.coords", picks_apix=[2.17, 4.34, 8.68],
                   radius_a=100.0),
        answer=dict(emdb="3228", resolution_a=13.0),
    ),
    "13069": dict(
        empiar="13069", data="{dest}/data/13069",
        why="K3 counting TIFF movies (5760 x 4092, rectangular) at 200 kV, purified bacteriophage Sf6 (icosahedral), "
            "bidirectional tilt scheme from -30 deg; deposited capsid picks and deposited tomograms",
        detector="Gatan K3 (counting, rectangular), 200 kV", movies="TIFF", sample="purified phage (icosahedral)",
        scheme="bidirectional",
        count=dict(kind="relion_star", files="{data}/data/Picks-job308-capsid-all-particles.star"),
        series_files=dict(mdoc="{data}/data/mdoc/{series}.tif.mdoc", frames_from_mdoc="{data}/data/frames",
                          frames_rename=[r"^TS\d+_", "TS1_"]),
        take=5,
        # super-resolution frames (11520 x 8184) of the mdoc's 5760 x 4092 image at 2.182 A: 1.091 A, binned 2 (as
        # stated for hiv); stated as 2.182 A on the frames the first run's tomograms had twice the field
        import_=dict(apix=1.091, kv=200.0, cs_mm=2.7, dose_per_tilt=3.0),        # dose: EMD-73070 (mdoc: 0)
        motion=dict(bin=2.0),
        # (a 660 A capsid: the boxes a user states - crops of 838 A at bin 3 and 2 of the 2.18 A tilt images; the
        # presets' 128 / 192 px crops at bin 2 / 1 hold 559 / 419 A)
        extract2=dict(bin=3.0, box=256, crop=128), extract1=dict(bin=2.0, box=384, crop=192),
        # (I4: the setting the template EMD-8314 is in - at 20 A it holds RELION's I4 at cc 0.99, I = I2 at 0.00;
        # stated as I the refinement averaged unlike parts of it)
        particle=dict(template_emdb="8314", diameter_a=660.0, sym="I4"),
        truth=dict(format="relion_star", picks="{data}/data/Picks-job308-capsid-all-particles.star",
                   tomograms="{data}/data/tomograms/rec_{series}.mrc", radius_a=150.0),
        answer=dict(emdb="73070", resolution_a=7.26, note="EMD-73070: 159 capsids, I symmetry, RELION 5",
                    mask="body"),       # (the capsid shell only, its interior flat: the FSC in its own mask)
        interventions=["the deposited frames of every series are named TS1_<index>_<angle>.tif while the mdocs name "
                       "TS<n>_<index>_<angle>.tif: linked under the mdocs' names (a hand step a user would also need)"],
    ),
    "11969": dict(
        empiar="11969", data="{dest}/data/11969",
        why="K3 TIFF movies (5760 x 4092), isolated mitotic chromosomes: dense nucleosomes, a small particle "
            "(~110 A) in a crowded specimen; one series with 18,070 deposited template-matching picks and the "
            "deposited tomogram",
        detector="Gatan K3 (rectangular)", movies="TIFF", sample="isolated chromosomes (crowded, small particle)",
        scheme="dose-symmetric",
        count=dict(kind="lines", files="{data}/data/picks/TemplateMatching.coords", series="ts_160"),
        series_files=dict(mdoc="{data}/data/mdoc/{series}.mrc.mdoc", frames=["{data}/data/Frames/{series}_*.tif"],
                          side=["{data}/data/Frames/*.mrc", "{data}/data/Frames/*.dm4"]),
        take=1,
        import_=dict(apix=2.075, kv=300.0, cs_mm=2.7),
        motion=dict(),
        particle=dict(template_emdb="78689", diameter_a=110.0, sym="C1"),
        truth=dict(format="coords_xyz_vox", picks="{data}/data/picks/TemplateMatching.coords",
                   tomograms="{data}/data/Tomogram/*.mrc", radius_a=60.0,
                   # the deposited ts_160.mrc's header says 4.0 A, but its 1440 x 1023 voxels span the 5760 x 4092
                   # field of 2.075 A pixels: 8.3 A (registered onto ours: cc 0.20, no flip, shift ~0 at 8.3 A;
                   # 0.06 at 4.0 A)
                   tomogram_apix=8.3),
        answer=dict(emdb="19825", resolution_a=12.89, note="EMD-19825: 10,250 nucleosomes from template matching"),
    ),
}


def fill(s: str, e: dict, dest: str, series: str = "*") -> str:
    data = expand(e["data"], dest=dest)
    return expand(s, data=data, series=series, dest=dest)


def count_series(e: dict, dest: str) -> dict:
    """Deposited particles per series: {series: (count, source file)}."""
    c = e["count"]
    out = {}
    if c["kind"] == "relion_star":
        from celeris.star import read_star
        for f in sorted(glob.glob(fill(c["files"], e, dest))):
            blocks = read_star(f)
            df = next(b for b in blocks.values() if "rlnTomoName" in getattr(b, "columns", ()))
            for name, n in df["rlnTomoName"].astype(str).value_counts().items():
                out[name] = (int(n), f)
        return out
    pat = re.compile(c.get("series_of") or "(?!)")
    for f in sorted(glob.glob(fill(c["files"], e, dest))):
        m = pat.search(f)
        if not m and not c.get("series"):
            continue
        name = m.group(1) if m else c["series"]
        if c["kind"] == "lines" or f.endswith(".txt"):
            with open(f) as fh:
                n = sum(1 for ln in fh if ln.strip() and not ln.lstrip().startswith("#"))
        else:
            n = count_labels(f)
        out[name] = (int(n), f)
    return out


def count_labels(path: str) -> int:
    """Particles in a label volume: distinct instance labels (> 20 of them), else connected components of the mask
    (the 13735 scorer's rule: components >= 20 % of the median size)."""
    import mrcfile
    from scipy import ndimage as ndi
    with mrcfile.mmap(path, permissive=True) as f:
        lab = np.asarray(f.data)
    ids = np.unique(lab)
    ids = ids[ids > 0]
    if len(ids) > 20:
        return int(len(ids))
    cc, n = ndi.label(lab > 0)
    if not n:
        return 0
    sizes = ndi.sum(np.ones(lab.shape, np.uint8), cc, np.arange(1, n + 1))
    return int((sizes >= max(3, 0.2 * np.median(sizes))).sum())


def link(src: str, dst_dir: str) -> str:
    os.makedirs(dst_dir, exist_ok=True)
    d = os.path.join(dst_dir, os.path.basename(src))
    if not os.path.lexists(d):
        os.symlink(os.path.abspath(src), d)
    return d


def available(e: dict, dest: str, s: str) -> bool:
    """Whether a series' images are on disk (data reused in place may have dangling links: EMPIAR-10164's TS_01 / TS_03
    frames on the cluster point at a folder that was removed); a series without them is ranked but not chosen."""
    sf = e["series_files"]
    pats = list(sf.get("frames", [])) + ([sf["stacks"]] if "stacks" in sf else [])
    if sf.get("frames_from_mdoc"):
        return bool(glob.glob(fill(sf["mdoc"], e, dest, s)))     # (fetched for the chosen series only)
    return any(os.path.exists(f) for p in pats for f in glob.glob(fill(p, e, dest, s)))


def link_inputs(e: dict, key: str, dest: str, chosen: list) -> dict:
    """DEST/inputs/<key>/{mdoc,frames,stacks}: links to the chosen series' files (and side files) only."""
    base = os.path.join(dest, "inputs", key)
    sf = e["series_files"]
    missing = []
    for s in chosen:
        for kind in ("mdoc", "stacks"):
            if kind in sf:
                fs = glob.glob(fill(sf[kind], e, dest, s))
                if not fs:
                    missing.append(f"{s}: {kind}")
                for f in fs:
                    link(f, os.path.join(base, kind))
        for p in sf.get("frames", []):
            fs = glob.glob(fill(p, e, dest, s))
            if not fs:
                missing.append(f"{s}: frames")
            for f in fs:
                link(f, os.path.join(base, "frames"))
        if sf.get("frames_from_mdoc"):                      # frames under the names the mdoc gives them
            md = glob.glob(fill(sf["mdoc"], e, dest, s))
            src_dir = fill(sf["frames_from_mdoc"], e, dest, s)
            a, b = sf.get("frames_rename") or ("(?!)", "")
            for ln in (open(md[0], errors="replace") if md else []):
                if ln.strip().startswith("SubFramePath"):
                    want = re.split(r"[\\/]", ln.split("=", 1)[1].strip())[-1]
                    src = os.path.join(src_dir, re.sub(a, b, want))
                    if not os.path.exists(src):
                        missing.append(f"{s}: {want}")
                        continue
                    d = os.path.join(base, "frames", want)
                    os.makedirs(os.path.dirname(d), exist_ok=True)
                    if not os.path.lexists(d):
                        os.symlink(os.path.abspath(src), d)
        for p in sf.get("side", []):
            for f in glob.glob(fill(p, e, dest, s)):
                link(f, os.path.join(base, "stacks" if "stacks" in sf else "frames"))
    imp = dict(e["import_"])
    if "stacks" in sf:
        imp["stacks"] = os.path.join(base, "stacks")
    else:
        imp["mdoc"] = os.path.join(base, "mdoc")
        imp["frames"] = os.path.join(base, "frames")
    if e.get("dose_total") and "stacks" in sf and chosen:            # a total stated per series: per tilt
        tl = glob.glob(fill(sf["side"][0], e, dest, chosen[0]))
        if tl:
            n = sum(1 for ln in open(tl[0]) if ln.strip())
            imp["dose_per_tilt"] = round(float(e["dose_total"]) / max(n, 1), 4)
    mot = dict(e.get("motion") or {})
    if mot.get("gain"):
        mot["gain"] = os.path.join(base, "frames", mot["gain"])
    return dict(import_=imp, motion=mot, missing=missing)


def emdb_map(eid: str, dest: str, fetch: bool = True) -> str:
    out = os.path.join(dest, "references", f"emd_{eid}.map")
    if os.path.exists(out) or not fetch:
        return out
    os.makedirs(os.path.dirname(out), exist_ok=True)
    url = f"https://ftp.ebi.ac.uk/pub/databases/emdb/structures/EMD-{eid}/map/emd_{eid}.map.gz"
    tmp = out + ".part"
    print("fetch", url, flush=True)
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp + ".gz", "wb") as f:
        shutil.copyfileobj(r, f, 1 << 22)
    with gzip.open(tmp + ".gz", "rb") as g, open(tmp, "wb") as f:
        shutil.copyfileobj(g, f, 1 << 22)
    os.remove(tmp + ".gz")
    os.replace(tmp, out)
    return out


def fetch_series(e: dict) -> bool:
    """Entries downloaded for the panel (the chosen series are fetched after the ranking) rather than reused in place."""
    return "{dest}" in e["data"]


def build(dest: str, keys, fetch: bool = True) -> dict:
    path = os.path.join(dest, "panel.json")
    panel = json.load(open(path)) if os.path.exists(path) else dict(entries=[])
    have = {x["key"]: x for x in panel["entries"]}
    os.makedirs(os.path.join(dest, "ranking"), exist_ok=True)
    for key in keys:
        e = ENTRIES[key]
        counts = count_series(e, dest)
        if not counts:
            print(key, "no deposited coordinates found: not built", flush=True)
            continue
        rank = sorted(counts.items(), key=lambda kv: (-kv[1][0], kv[0]))
        here = {s: available(e, dest, s) for s, _ in rank} if not fetch_series(e) else {s: True for s, _ in rank}
        chosen = [s for s, (n, _) in rank if n > 0 and here[s]][: e["take"]]
        with open(os.path.join(dest, "ranking", f"{key}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["rank", "series", "deposited_particles", "chosen", "source", "images_on_disk"])
            for i, (s, (n, src)) in enumerate(rank, 1):
                w.writerow([i, s, n, int(s in chosen), src, int(here[s])])
        li = link_inputs(e, key, dest, chosen)
        p = dict(e["particle"])
        p["template"] = emdb_map(p["template_emdb"], dest, fetch)
        ans = dict(e.get("answer") or {})
        if ans.get("emdb"):
            ans["map"] = emdb_map(ans["emdb"], dest, fetch)
        for k in ("relion_map", "relion_mask"):
            if ans.get(k):
                ans[k] = fill(ans[k], e, dest)
        tr = {k: (fill(v, e, dest, "{series}") if isinstance(v, str) and "{" in v else v)
              for k, v in e["truth"].items()}
        rec = dict(key=key, empiar=e["empiar"], why=e["why"], detector=e["detector"], movies=e["movies"],
                   sample=e["sample"], scheme=e["scheme"], series=chosen,
                   deposited_particles_chosen=int(sum(counts[s][0] for s in chosen)),
                   deposited_particles_all=int(sum(n for n, _ in counts.values())), series_all=len(counts),
                   ranking=f"ranking/{key}.csv", inputs=os.path.join(dest, "inputs", key),
                   import_=li["import_"], motion=li["motion"], particle=p, truth=tr, answer=ans,
                   missing=li["missing"], interventions=e.get("interventions", []))
        rec["import"] = rec.pop("import_")
        rec.update({k: dict(e[k]) for k in ("extract2", "extract1", "relion") if e.get(k)})   # (stated boxes, axes)
        have[key] = rec
        print(key, "chosen", chosen, "of", len(counts), "missing", li["missing"][:5], flush=True)
    order = [k for k in ENTRIES if k in have] + [k for k in have if k not in ENTRIES]
    panel["entries"] = [have[k] for k in order]
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(panel, f, indent=1)
    os.replace(tmp, path)
    return panel


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dest")
    ap.add_argument("--keys", default=",".join(ENTRIES))
    ap.add_argument("--no-fetch", action="store_true")
    a = ap.parse_args(argv)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    build(os.path.abspath(a.dest), [k for k in a.keys.split(",") if k], fetch=not a.no_fetch)


if __name__ == "__main__":
    main()
