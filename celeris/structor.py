# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structor: an atomic model built from a map alone - C-alphas found by a network, traced into chains, the sequence
threaded onto them (or not), the backbone and side chains built and the model refined in the map.

    r = build(vol, apix, res_a, seqs={"name": "MKV..."}, half1=h1, half2=h2, on_stage=f)   # one map (z, y, x)
    r["refined"], r["built"], r["trace"], r["pruned"]       # modelval.Model each, voxel 0 of the map at 0 A

Steps (docs/wiki/structor.md):
  1. detection: the map resampled to ~1 A, normalised, a 3D U-Net per tile (structor_nets): per voxel a C-alpha heat
     map, vectors to N, C and the next / previous C-alpha, residue-type probabilities; peaks above the weight file's
     `thr` read out, moved by their offsets, merged within 1.5 A;
  2. tracing (the weight file's builder): "stage2" (the shipped file) - a graph network over the candidates
     (structor_stage2) keeps them (keep probability >= `cut`), moves them and links them one successor / one
     predecessor each by its own heads' costs (a minimum-cost matching; u: the end bias); "linker" (stage 1) - the
     candidates scoring at least `det_cut` linked by the learnt linker's costs;
  3. register (sequences given): each fragment aligned to every sequence (both directions, gaps; structor_trace.assign)
     and placed greedily into copies, the finished model's copies then assembled again by spatial continuity (`regroup`:
     structor_trace.regroup_chains; names only); sequence-free: no register - residue names are the most likely type
     (seqfree_types predicted, marked as guesses) or ALA;
  4. pruning: fragments shorter than `min_len` (3) residues with no residue placed in a sequence are dropped (kept as
     the optional "pruned candidates" layer);
  5. backbone from ideal peptide geometry through the C-alphas (structor_trace.backbone), CB, chains / numbers;
  6. refinement: modelrefine.refine_model (geometry first, blur levels, whole-model weight trials), the side chains
     from the Top8000 library where the density supports them (sidechains.build_side_chains, held-out test on the half
     maps), refine_model again (rotamers, B).
The networks were trained on public EMDB maps and their PDB models (the training code is in training/structor/);
the builder is a registry entry (BUILDERS): a later model drops in with a weight file that names it.

The job (Structor, a map input; jobs.registry()) writes three models, each its own mmCIF in the map's frame:
structor_trace.cif (C-alphas only, B = the keep score x 100: stage 2's keep probability, or the detector's score), structor_built.cif (backbone + CB as built, names
as threaded; not refined), fitted.cif (refined: the job's model, as a Fit model job's, so Exemplar and the model jobs
take it) and structor_pruned.cif (the pruned candidates' C-alphas); structor_stages.json lists them as they are
written (Exemplar shows them while the job runs: the trace first, then the built model, then each refinement level's
C-alphas as structor_live.json), structor_residues.csv the per-residue evidence (detector score, the probability of the
named type, placed in a sequence or guessed). A built model must be checked: the job reports evidence (scores, Q,
CC_mask, coverage), never a verdict.

Weights: one versioned file (WEIGHTS below: the detector's convolutions stored in bfloat16 - exactly what the
detector's bfloat16 autocast computes with - the rest float32), found at CELERIS_STRUCTOR_WEIGHTS (a file or folder),
in the package folder celeris/structor_data/ (shipped there: package-data in pyproject.toml), in the user cache
(~/.cache/celeris/structor/), or downloaded from WEIGHTS["url"] (CELERIS_STRUCTOR_URL overrides it; for an install
without the package file) and checked against its SHA-256.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field

import numpy as np

from . import pathmap
from .jobspec import params_of, settings_of, warn_mark
from .project import Job, Project, logged
from .structor_start import HOLD as START_HOLD
from .structor_start import TRIM as START_TRIM

WEIGHTS_FORMAT = 2          # the weight file's layout (1: detector, linker, stage2 None; 2: stage2 = the graph network)
UNPLACED = ("keep", "composition", "drop")   # trace_map's unplaced: the pieces the register placed in no sequence
SETTINGS_FORMAT = 2         # run settings (1: builder linker, det_cut, u, register, prune, thr, halo; 2: + builder
                            # stage2 with its keep cut `cut`, regroup = copies by spatial continuity)
WEIGHTS = dict(name="structor-w2", file="structor-w2.pt", bytes=17_690_220,
               sha256="ab9c84310be394ca1f6051d17f00a8c3ece16a8ed57037505cb771f1de2490df",
               url="https://github.com/dzyla/celeris/releases/download/structor-w2/structor-w2.pt",
               trained_on="public EMDB maps and their deposited PDB models")
MODES = ("sample", "none")  # sequences: the sample's components, or none (sequence-free)
SEQFREE_TYPES = ("predicted", "ala")
STAGE_FILES = dict(trace="structor_trace.cif", built="structor_built.cif", refined="fitted.cif",
                   pruned="structor_pruned.cif", start="structor_start.cif")
STAGE_LABELS = dict(trace="C-alpha trace", built="Built, before refinement", refined="Refined",
                    pruned="Pruned candidates", start="Start model, residues kept")
STAGES_FILE = "structor_stages.json"
LIVE_FILE = "structor_live.json"
RESIDUES_FILE = "structor_residues.csv"
NAME = "Structor"           # the user-facing name (uimeta, guides, wiki take it from here or match it)


# ------------------------------------------------------------------------------------------------- weights
def cache_dir() -> str:
    base = os.environ.get("CELERIS_CACHE_DIR") or os.path.join(os.path.expanduser("~"), ".cache", "celeris")
    return os.path.join(base, "structor")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def weights_path(path: str = "", download: bool = True, log=print) -> str:
    """The weight file: `path` (a file, or a folder holding WEIGHTS["file"]), CELERIS_STRUCTOR_WEIGHTS, the package's
    structor_data/, the user cache; else downloaded into the cache (checked against WEIGHTS["sha256"])."""
    name = WEIGHTS["file"]
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (path, os.environ.get("CELERIS_STRUCTOR_WEIGHTS", ""), os.path.join(here, "structor_data"), cache_dir()):
        if not p:
            continue
        p = os.path.expanduser(p)
        f = os.path.join(p, name) if os.path.isdir(p) else p
        if os.path.isfile(f):
            return f
    if path:
        raise ValueError(f"{NAME}: no weight file at {path}")
    if not download:
        raise ValueError(f"{NAME}: the weights ({name}) are not installed")
    return _download(log)


def _download(log=print) -> str:
    """Fetch the weight file into the cache through netssl (the administrator's `downloads` policy refuses it there:
    siteconfig.Refused, with where to put the file instead) and check its size and SHA-256 before it takes the file's
    name; a failed download leaves no partial file."""
    import tempfile
    import urllib.request
    from . import netssl, siteconfig
    url = os.environ.get("CELERIS_STRUCTOR_URL") or WEIGHTS["url"]
    d = cache_dir()
    put = f"Put {WEIGHTS['file']} in {d} or point CELERIS_STRUCTOR_WEIGHTS at it"
    try:
        netssl.allowed("download")                          # (refused before anything is created or contacted)
    except siteconfig.Refused as e:
        raise siteconfig.Refused(e.key, f"{NAME} weights: {e}. {put}") from None
    os.makedirs(d, exist_ok=True)
    dst = os.path.join(d, WEIGHTS["file"])
    fd, tmp = tempfile.mkstemp(prefix=f"{WEIGHTS['file']}.", suffix=".part", dir=d)
    log(f"[structor] downloading the weights ({WEIGHTS['name']}) from {url}")
    try:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "celeris/1.0"})
            with netssl.urlopen(req, timeout=60, purpose="download") as r, os.fdopen(fd, "wb") as f:
                fd = None
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
        except siteconfig.Refused:
            raise
        except Exception as e:                              # noqa: BLE001 - said with what to do instead
            raise ValueError(f"{NAME}: the weights could not be downloaded from {url} ({type(e).__name__}: {e}). "
                             f"{put}") from None
        size = os.path.getsize(tmp)
        if WEIGHTS["bytes"] and size != WEIGHTS["bytes"]:
            raise ValueError(f"{NAME}: the downloaded weights hold {size} bytes, not {WEIGHTS['bytes']}")
        got = _sha256(tmp)
        if WEIGHTS["sha256"] and got != WEIGHTS["sha256"]:
            raise ValueError(f"{NAME}: the downloaded weights' SHA-256 {got[:12]}... is not "
                             f"{WEIGHTS['sha256'][:12]}...")
        os.chmod(tmp, 0o644)                                # (mkstemp makes it 0600: readable as a plain file is)
        pathmap.replace(tmp, dst)
    finally:
        if fd is not None:
            os.close(fd)
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
    return dst


@dataclass
class Weights:
    detector: object
    linker: object
    stage2: object
    settings: dict
    info: dict
    path: str
    sha256: str


_LOADED: dict = {}


def load_weights(path: str = "", dev=None, log=print) -> Weights:
    """The networks of the weight file, on dev (the detector, stage 2) and the CPU (the linker, as measured)."""
    import torch
    from . import gpu
    from . import structor_nets as sn
    dev = dev or gpu.default()
    f = weights_path(path, log=log)
    key = (os.path.abspath(f), os.path.getmtime(f), str(dev))
    if key in _LOADED:
        return _LOADED[key]
    from .safeload import torch_load    # (safeload.check_checkpoint first: an allowlist of its own)
    ck = torch_load(f, map_location="cpu")      # (tensors, dicts, numbers, text: no pickled code)
    if int(ck.get("format", 1)) > WEIGHTS_FORMAT:
        raise ValueError(f"{f}: weight file format {ck['format']} is newer than this code's {WEIGHTS_FORMAT}: update Celeris")
    st = dict(ck["settings"])
    if int(st.get("format", 1)) > SETTINGS_FORMAT:
        raise ValueError(f"{f}: settings format {st['format']} is newer than this code's {SETTINGS_FORMAT}: update Celeris")
    det = sn.UNet3D(**ck["detector"]["config"])
    det.load_state_dict({k: v.float() for k, v in ck["detector"]["state"].items()})
    det = det.to(dev).eval()
    lk = None
    if ck.get("linker"):
        lk = sn.Linker(**ck["linker"]["cfg"])
        lk.load_state_dict({k: v.float() for k, v in ck["linker"]["state"].items()})
        lk.eval()
    s2 = None
    if ck.get("stage2"):
        from . import structor_stage2 as ss2
        s2 = ss2.load(ck["stage2"], dev)
    w = Weights(det, lk, s2, st, dict(name=ck.get("name", ""), provenance=ck.get("provenance") or {}), f,
                ck.get("sha256") or "")
    _LOADED.clear()
    _LOADED[key] = w
    return w


# ------------------------------------------------------------------------------------------------- builders
# What turns the detector's candidates into directed links. A weight file names its builder in settings "builder":
# "linker" (stage 1: the detector's candidates and the learnt linker) or "stage2" (the graph network in the file's
# "stage2" entry keeps, moves and links them). A builder returns (ix, succ, score) over the candidates, or (ix, succ,
# score, nodes) when it moved them (nodes: ca, n, c, aa_prob that ix indexes); register_builder adds one.
def link_stage1(c: dict, W: Weights, st: dict, log=print, **_) -> tuple:
    """The detector's candidates >= det_cut linked by the learnt linker (end bias u): (ix, succ, score) - the
    candidates used (indices into c), each one's successor among them (-1 none), and its keep score (the detector's)."""
    from . import structor_nets as sn
    from . import structor_trace as tr
    ix = np.flatnonzero(c["score"] >= st["det_cut"])
    if len(ix) < 2:
        return ix, -np.ones(len(ix), int), c["score"][ix]
    nbr, ls, lp = sn.linker_out(W.linker, c, ix)
    e, cost, uo, ui = sn.edge_costs(nbr, ls, lp)
    from . import structor_view as sv
    if sv.active() is not None:
        sv.active().edges(c["ca"][ix], e, np.exp(-cost), len(ix))
    succ = tr.link(len(ix), e, cost, uo + st["u"], ui + st["u"])
    return ix, succ, c["score"][ix]


def link_stage2(c: dict, W: Weights, st: dict, log=print, vol=None, sp=None, dev=None) -> tuple:
    """Stage 2 (structor_stage2: the weight file's graph network) on the detector's candidates: its moved candidates
    with keep probability >= `cut`, duplicates merged, linked by its own successor / predecessor heads (end bias u).
    Returns (ix, succ, score, nodes): nodes = the moved candidates (ca, n, c, aa_prob) that ix indexes, score = the
    keep probability. vol / sp: the detector's input map and its spacing (the network reads the map)."""
    from . import structor_stage2 as s2
    if W.stage2 is None:
        raise ValueError(f"{NAME}: the weight file asks for builder 'stage2' but holds no stage-2 network")
    r = s2.infer(W.stage2, c, dev, vol=vol, sp=sp)
    ix = r["order"][r["keep"][r["order"]] >= st["cut"]]
    succ = s2.links(r, ix, st["u"])
    nodes = dict(ca=r["pos"], n=r["n"], c=r["c"], aa_prob=r["aa"])
    from . import structor_view as sv
    if sv.active() is not None:
        sv.active().edges2(r, ix)
    log(f"[structor] stage 2: {len(r['pos']):,} candidates, {len(ix):,} kept (keep >= {st['cut']})")
    return ix, succ, r["keep"][ix], nodes


BUILDERS = {"linker": link_stage1, "stage2": link_stage2}


def _stage2_needs_map(W: Weights) -> bool:
    from . import structor_stage2 as s2
    return s2.needs_map(W.stage2)


BUILDER_NEEDS_MAP = {"stage2": _stage2_needs_map}     # builders given the detector's input map (vol=, sp=)

# A residue-type profile of the traced C-alphas in the register: PROFILES[name](pos, frags, min_len, dev, weights=path)
# -> (n, 20) log-odds per node (structor_mpnn.node_logodds: a network after ProteinMPNN's C-alpha architecture);
# PROFILE_READY[name](weights) says whether it can run (its weights exist). No profile weights are installed yet, so
# the setting `mpnn` is off by default and a run asking for it without weights goes on without the profile (logged).
# A weight file may set "profile" (a registered name), "profile_weights" (a file), "mpnn_w" (0: off) and its own
# register gates; the constants below are the defaults for weight files without them.
def _mpnn_profile(pos, frags, min_len, dev, weights=""):
    from . import structor_mpnn as smp
    return smp.node_logodds(pos, frags, min_len, dev, weights=weights)


def _mpnn_ready(weights=""):
    from . import structor_mpnn as smp
    return smp.available(weights)


PROFILES = {"proteinmpnn_ca": _mpnn_profile}
PROFILE_READY = {"proteinmpnn_ca": _mpnn_ready}


def register_profile(name: str, fn, ready=None):
    PROFILES[name] = fn
    if ready is not None:
        PROFILE_READY[name] = ready


MPNN_W = 0.5                # the profile's weight in the register when it runs (development measurements: MPNN_NOTE)
MPNN_GATES: dict = {}       # register gates (t_min, m_min) used with the profile when the weight file names none
MPNN_NOTE = ("Development measurement, not shipped weights: with the published ProteinMPNN C-alpha weights as a "
             "reference profile, 25 validation maps, stage-1 traces, gates t_min 5 / m_min 2: residues placed right of "
             "those matched 0.670 -> 0.677, accuracy 0.976 both; 3.5 - 4.5 A band 0.171 -> 0.188 at accuracy 0.878 -> "
             "0.860; sequence-free type accuracy 0.434 -> 0.466. Cost: 0.01 - 0.7 s, 0.2 - 3.3 GiB on a GPU for 870 - "
             "30,302 residues.")


def mpnn_weight(st: dict) -> float:
    return float(st.get("mpnn_w", MPNN_W))


def register_params(st: dict, w_m: float) -> dict:
    """The register's parameters: the weight file's, with MPNN_GATES filled in when the profile is used."""
    reg = dict(st.get("register") or {})
    if w_m > 0:
        for k, v in MPNN_GATES.items():
            reg.setdefault(k, v)
    return reg


def register_builder(name: str, fn, needs_map=None):
    BUILDERS[name] = fn
    if needs_map is not None:
        BUILDER_NEEDS_MAP[name] = needs_map


# ------------------------------------------------------------------------------------------------- the pipeline
def _shift(m, d):
    from dataclasses import replace
    return replace(m, xyz=np.asarray(m.xyz, np.float64) + np.asarray(d, np.float64)[None])


def detect(vol, apix: float, W: Weights, dev, log=print, times: dict | None = None, region=None,
           info: dict | None = None, tag: str = "", prepared: dict | None = None) -> dict:
    """The detector's C-alpha candidates in a map (structor_nets.candidates at the weight file's threshold and halo);
    times gets prepare / detector seconds. region (Region, on vol's grid): the detector still reads the whole map,
    normalised as without it, but tiles outside the region are not run and candidates outside it are dropped; info
    gets tiles / tiles_skipped / masked_out. tag: which search this is (choose_hand: "as given" / "mirrored"; the
    job's live view, structor_view.py). prepared (a dict) gets the detector's input map and its spacing (v, sp:
    structor_nets.prepare's), for a builder that reads the same map."""
    from . import gpu, progress
    from . import structor_nets as sn
    from . import structor_view as sv
    st = W.settings
    times = {} if times is None else times
    vw = sv.active()
    t0 = time.perf_counter()
    v, sp = sn.prepare(np.asarray(vol, np.float32), (apix, apix, apix), dev)
    times["prepare"] = time.perf_counter() - t0
    t1 = time.perf_counter()
    steps = progress.Steps(1, "tiles", log=log, tag="[structor]")
    hold = {}
    if vw is not None:
        vw.detect_begin(tag, vol, sp)

    def on_tile(i, n):
        steps.n = max(1, int(n))
        steps(i)
        if vw is not None and "tiles" in hold:
            vw.detect_tick(hold["tiles"], i, n, force=i >= n)
    ti = {}
    if region is None:
        c = sn.candidates(v, sp, W.detector, st["thr"], dev, st["halo"], on_tile=on_tile, hold=hold, stats=ti)
    else:
        c = sn.candidates(v, sp, W.detector, st["thr"], dev, st["halo"], on_tile=on_tile,
                          keep=region.tiles(v.shape, sp), stats=ti, hold=hold)
        c, out = mask_candidates(c, region)
        if info is not None:
            info.update(ti, masked_out=out)
    if gpu.is_gpu(dev):
        gpu.synchronize(dev)
    times["detector"] = time.perf_counter() - t1
    if vw is not None:
        vw.detected(tag, c, hold.get("tiles"), st["thr"], st.get("det_cut"), times["detector"] + times["prepare"], ti)
    if prepared is not None:
        prepared.update(v=v, sp=sp)
    del v
    return c


# ------------------------------------------------------------------------------------------------- a region mask
MASK_MARGIN_A = 3.0         # candidates within this of the mask's >= 0.5 voxels are kept (a C-alpha at the protein's
                            # surface lies ~2 A inside its side chains' density, which a solvent mask's edge may cut)
MASK_SKIP_PAD_A = 6.0       # tiles run within this beyond the grown mask: a candidate inside it comes from the same peak
                            # voxel (offset < 2 A), 3^3 maximum (1.7 A) and merges (1.5 A) as without the skip. Not
                            # exact where two peaks within MERGE_A have the same (bfloat16) score: nms_merge's argsort
                            # then keeps either, depending on the whole list - EMD-66861 / 8118 / 7770 with
                            # MaskCreate masks: 15 of 772, 77 of 2,818, 36 of 4,586 candidates inside the mask were the
                            # pair's other member (same score, < 1.5 A away); repeated runs without the skip identical


class Region:
    """Where Structor keeps candidates: a mask on the map's grid (z, y, x, voxel 0 at 0 A), its voxels >= 0.5 grown by
    margin_a (`core`); `wide` = grown by MASK_SKIP_PAD_A more (the detector's tiles to run). The distances come from a
    Euclidean distance transform of the box around the mask only (beyond it every voxel is further than both)."""

    def __init__(self, mask, apix: float, margin_a: float = MASK_MARGIN_A, pad_a: float = MASK_SKIP_PAD_A, _arrays=None):
        self.apix, self.margin_a, self.pad_a = float(apix), float(margin_a), float(pad_a)
        if _arrays is not None:
            self.core, self.wide, self.share = _arrays
            return
        from scipy.ndimage import distance_transform_edt
        m = np.asarray(mask) >= 0.5
        if m.ndim != 3 or not m.any():
            raise ValueError(f"{NAME}: the mask has no voxel at 0.5 or above")
        self.share = float(m.mean())
        r = int(np.ceil((self.margin_a + self.pad_a) / self.apix)) + 2
        nz = np.argwhere(m)
        lo, hi = np.maximum(nz.min(0) - r, 0), np.minimum(nz.max(0) + r + 1, m.shape)
        box = tuple(slice(a, b) for a, b in zip(lo, hi))
        d = distance_transform_edt(~m[box], sampling=self.apix)
        self.core = np.zeros(m.shape, bool)
        self.wide = np.zeros(m.shape, bool)
        self.core[box] = d <= self.margin_a
        self.wide[box] = d <= self.margin_a + self.pad_a

    @property
    def grown_share(self) -> float:
        return float(self.core.mean())

    def mirrored(self) -> "Region":
        """The region of the map's mirror image (voltools.flip_hand: z about voxel n // 2), as the map is mirrored."""
        from .voltools import flip_hand
        return Region(None, self.apix, self.margin_a, self.pad_a,
                      _arrays=(np.asarray(flip_hand(self.core)), np.asarray(flip_hand(self.wide)), self.share))

    def inside(self, pos) -> np.ndarray:
        """Positions (N, 3; A, x y z, voxel 0 at 0) in the grown mask (nearest voxel; outside the box: False)."""
        p = np.asarray(pos, np.float64).reshape(-1, 3)
        ix = np.rint(p[:, ::-1] / self.apix).astype(np.int64)
        ok = np.all((ix >= 0) & (ix < np.asarray(self.core.shape)), 1)
        out = np.zeros(len(p), bool)
        out[ok] = self.core[tuple(ix[ok].T)]
        return out

    def tiles(self, shape, sp) -> np.ndarray:
        """`wide` on the detector's grid (shape z y x, spacing sp z y x A; nearest voxel): structor_nets.dense's keep."""
        idx = [np.clip(np.rint(np.arange(s) * float(d) / self.apix).astype(np.int64), 0, n - 1)
               for s, d, n in zip(shape, sp, self.wide.shape)]
        return self.wide[np.ix_(*idx)]


def mask_candidates(c: dict, region) -> tuple[dict, int]:
    """The candidates inside the region (every per-candidate array of c), and the number dropped."""
    if region is None or not len(c["ca"]):
        return c, 0
    k = region.inside(c["ca"])
    if k.all():
        return c, 0
    return {q: (x[k] if isinstance(x, np.ndarray) and len(x) == len(k) else x) for q, x in c.items()}, int((~k).sum())


def mask_on_grid(project, ref, n: int, apix: float) -> np.ndarray:
    """A mask (a job holding one: its mask.mrc / sharpen_mask.mrc; or an .mrc path, absolute or relative to the
    project) on the map's grid: n^3 at apix, as the map is put on its cube (jobs.map_to_box: exact Fourier resampling
    to apix, centre voxel on centre voxel, cropped / padded), clipped to 0..1. Refused (ValueError) when it is not a
    3D map, cannot be resampled, has no voxel >= 0.5 there, or lost most of its >= 0.5 volume outside the map's box."""
    from .jobinputs_core import MASK_FILES
    from .jobs import map_to_box
    from .maputil import read_mrc
    r = str(ref).strip()
    if r.lower().endswith(".mrc"):
        path = project.abs(r) if project is not None else os.path.expanduser(r)
        what = os.path.basename(path)
    else:
        j = project.job(int(r) if r.isdigit() else r)
        path = next((p for p in (j.find(f) for f in MASK_FILES) if p), None)
        if path is None:
            raise ValueError(f"{NAME}: mask {r}: {j.name} has no mask file ({', '.join(MASK_FILES)})")
        what = j.name
    if not os.path.isfile(path):
        raise ValueError(f"{NAME}: mask {r}: no file {path}")
    m, ap = read_mrc(path)
    m = np.asarray(m, np.float32)
    if m.ndim != 3 or min(m.shape) < 2:
        raise ValueError(f"{NAME}: mask {what} is not a 3D map (shape {tuple(m.shape)}): it cannot be put on the "
                         f"map's grid")
    vol_in = float((m >= 0.5).sum()) * float(ap) ** 3
    try:
        out = np.clip(map_to_box(m, float(ap), int(n), float(apix)).cpu().numpy(), 0.0, 1.0)
    except Exception as e:                                      # noqa: BLE001 - said with what it was
        raise ValueError(f"{NAME}: mask {what} ({ap:.4f} A/px, {tuple(m.shape)}) cannot be put on the map's grid "
                         f"({n}^3 at {apix:.4f} A/px): {e}") from e
    vol_on = float((out >= 0.5).sum()) * float(apix) ** 3
    if vol_on <= 0:
        raise ValueError(f"{NAME}: mask {what} has no voxel at 0.5 or above on the map's grid ({n}^3 at {apix:.4f} "
                         "A/px)")
    if vol_in > 0 and vol_on < 0.5 * vol_in:
        raise ValueError(f"{NAME}: mask {what} lies mostly outside the map's box ({100 * vol_on / vol_in:.0f} % of its "
                         f"volume on the map's {n}^3 grid at {apix:.4f} A/px): make the mask on this map")
    return out


# ------------------------------------------------------------------------------------------------- the map's hand
HELIX_TORSION = (20.0, 80.0)    # |C-alpha pseudo-torsion| (i .. i+3) of an alpha helix: ~50 deg, + in a right-handed map
HELIX_I3_A = 6.2                # C-alpha i .. i+3 at most (a helix ~5.0 - 5.4 A, a strand ~10 A)
LINK_A = (3.3, 4.3)             # consecutive C-alphas of a fragment (3.8 A)
HELIX_RUN = 4                   # helical torsions of one sign in a row for a helical run (7 residues)


def pseudo_torsions(p):
    """Dihedral angles (deg) of C-alphas i, i+1, i+2, i+3 along a chain (L - 3,)."""
    p = np.asarray(p, np.float64)
    b0, b1, b2 = p[1:-2] - p[:-3], p[2:-1] - p[1:-2], p[3:] - p[2:-1]
    n2 = np.cross(b1, b2)
    return np.degrees(np.arctan2(np.linalg.norm(b1, axis=1) * (b0 * n2).sum(1), (np.cross(b0, b1) * n2).sum(1)))


def hand_votes(pos, frags) -> tuple[int, int]:
    """Residues in helical runs of each hand among traced fragments (index lists into pos, in chain order): (right,
    left). A run = HELIX_RUN or more pseudo-torsions in a row within HELIX_TORSION of one sign, with C-alpha links of
    LINK_A and i .. i+3 within HELIX_I3_A; it counts its residues (run + 3). A mirrored map has left-handed helices."""
    pos = np.asarray(pos, np.float64)
    out = [0, 0]
    for f in frags:
        f = np.asarray(f, int)
        if len(f) < HELIX_RUN + 3:
            continue
        p = pos[f]
        d = np.linalg.norm(np.diff(p, axis=0), axis=1)
        link = (d >= LINK_A[0]) & (d <= LINK_A[1])
        ok = link[:-2] & link[1:-1] & link[2:] & (np.linalg.norm(p[3:] - p[:-3], axis=1) <= HELIX_I3_A)
        t = pseudo_torsions(p)
        a = np.abs(t)
        sgn = np.where(ok & (a >= HELIX_TORSION[0]) & (a <= HELIX_TORSION[1]), np.sign(t), 0).astype(int)
        k = 0
        while k < len(sgn):
            j = k
            while j < len(sgn) and sgn[j] == sgn[k]:
                j += 1
            if sgn[k] and j - k >= HELIX_RUN:
                out[0 if sgn[k] > 0 else 1] += j - k + 3
            k = j
    return out[0], out[1]


HAND_BUILDER = "linker"                    # the hand evidence links with the learnt linker (link_stage1) at its own
HAND_LINKER = dict(det_cut=0.125, u=2.0)   # cut and end bias, the values it was measured with, whatever builder the
                                           # weight file's trace uses (a weight file's settings may name another
                                           # builder as hand_builder: the tests' weights)


def hand_evidence(c: dict, W: Weights, log=print) -> dict:
    """What the detector's candidates in one hand of a map say: helical residues of each hand (hand_votes over the
    fragments of HAND_BUILDER at HAND_LINKER), candidates at the cut, their mean score, residues in
    fragments of min_len or more."""
    from . import structor_trace as tr
    st = dict(W.settings, **HAND_LINKER)
    out = dict(right=0, left=0, at_cut=int((c["score"] >= st["det_cut"]).sum()) if len(c["ca"]) else 0,
               mean_score=0.0, linked=0)
    if not len(c["ca"]):
        return out
    ix, succ, keep_score = BUILDERS[st.get("hand_builder", HAND_BUILDER)](c, W, st, log=lambda *a, **k: None)[:3]
    frags = tr.fragments(succ)
    pos = c["ca"][ix]
    out["right"], out["left"] = hand_votes(pos, frags)
    sc = c["score"][c["score"] >= st["det_cut"]]
    out["mean_score"] = round(float(sc.mean()), 4) if len(sc) else 0.0
    ml = int((st.get("prune") or {}).get("min_len", 3))
    out["linked"] = int(sum(len(f) for f in frags if len(f) >= ml))
    return out


HAND_MIN = 21                   # residues in helical runs (three runs of 7) to call the hand from them
HAND_SHARE = 0.8                # ... when one hand has this share of them
HAND_LINK_MARGIN = 0.10         # few helices, both hands searched: residues in linked fragments more by this share
                                # (25 validation maps as deposited and mirrored: 50 of 50 right; the 4 maps decided this
                                # way 1.16 - 1.77 x; the mean detector score instead was higher in the wrong hand on 2 of 25)
HANDS = ("as given", "mirrored", "not determined")
HAND_SETTINGS = ("auto", "given", "mirrored")


def choose_hand(vol, apix: float, W: Weights, dev, log=print, region=None) -> dict:
    """The hand to build in, from the map itself (a mirrored map is not wrong: it is built in its mirror image and
    said so). The detector runs on the map as given; its traced helices vote by the sign of their C-alpha
    pseudo-torsions (hand_votes: + right-handed, the hand of L-amino-acid alpha helices). With HAND_MIN helical residues
    and HAND_SHARE of them on one side the hand is called (the mirrored map is then searched for the build). With fewer
    (a mostly-beta map, a coarse one) the mirrored map is searched too: the votes of both searches (right in the map as
    given + left in the mirror vs the reverse), and when they are still too few, the residues in linked fragments, more
    by HAND_LINK_MARGIN in one hand; else "not determined" (built as given). dict(hand (HANDS), candidates (of the map to build in),
    evidence {as given, mirrored}, seconds, mask (the detector's tiles / tiles_skipped / masked_out for those
    candidates; None without a region), prepared (the detector's input map of the hand chosen and its spacing, {v,
    sp}, when the weight file's builder reads the map - trace_map's `prepared`, so that it is not resampled a second
    time - else None)). region (Region): candidates outside it are not used (the mirror image's search with the region
    mirrored)."""
    from .voltools import flip_hand
    t0 = time.perf_counter()
    i0, i1 = {}, {}
    keeps = BUILDER_NEEDS_MAP.get(W.settings.get("builder", "linker"), lambda w: False)(W)
    p0, p1 = ({}, {}) if keeps else (None, None)
    c0 = detect(vol, apix, W, dev, log=log, tag="as given", prepared=p0,
                **({} if region is None else dict(region=region, info=i0)))
    e0 = hand_evidence(c0, W)
    ev = {"as given": e0}
    R, L = e0["right"], e0["left"]
    hand, why, c1 = None, "", None
    if R + L >= HAND_MIN and max(R, L) >= HAND_SHARE * (R + L):
        hand = "as given" if R > L else "mirrored"
        why = f"{max(R, L):,} of {R + L:,} residues in helical runs are {'right' if R > L else 'left'}-handed"
    if hand != "as given":
        log("[structor] " + (f"the map's helices are left-handed ({why}): searching its mirror image" if hand else
                              f"too few helices to call the hand ({R} right-, {L} left-handed residues in helical runs): "
                              "searching the mirror image too"))
        c1 = detect(np.asarray(flip_hand(vol)), apix, W, dev, log=log, tag="mirrored", prepared=p1,
                    **({} if region is None else dict(region=region.mirrored(), info=i1)))
        e1 = hand_evidence(c1, W)
        ev["mirrored"] = e1
        if hand is None:
            g, m = R + e1["left"], L + e1["right"]
            a, b = e0["linked"], e1["linked"]
            if g + m >= HAND_MIN and max(g, m) >= HAND_SHARE * (g + m):
                hand = "as given" if g > m else "mirrored"
                why = f"helical runs in both searches: {g:,} residues for the map as given, {m:,} for its mirror image"
            elif max(a, b) > (1 + HAND_LINK_MARGIN) * min(a, b):
                hand = "mirrored" if b > a else "as given"
                why = (f"few helices ({g + m} residues in helical runs); residues in linked fragments {a:,} as given, "
                       f"{b:,} mirrored")
            else:
                hand = "not determined"
                why = (f"few helices ({g + m} residues in helical runs) and residues in linked fragments {a:,} as "
                       f"given, {b:,} mirrored: built in the map as given")
    log(f"[structor] hand: {hand} ({why}; {time.perf_counter() - t0:.1f} s)")
    return dict(hand=hand, why=why, candidates=c1 if hand == "mirrored" else c0, evidence=ev,
                seconds=round(time.perf_counter() - t0, 2),
                mask=None if region is None else (i1 if hand == "mirrored" else i0),
                prepared=((p1 if hand == "mirrored" else p0) or None) if keeps else None)


def clean_sequences(seqs: dict | None) -> dict | None:
    """Sequences as the register reads them: one-letter codes in upper case without white space (the register knows
    the 20 upper-case letters; any other letter is a position of unknown type). The job's sequences come so from the
    sample (sample_sequences); a caller of build / trace_map may give them as typed."""
    if not seqs:
        return seqs
    return {k: "".join(str(v).split()).upper() for k, v in seqs.items()}


def trace_map(vol, apix: float, seqs: dict | None, W: Weights, dev, seqfree_types: str = "predicted",
              chain_ids_of=None, candidates=None, on_stage=None, log=print, mpnn: bool = False, region=None,
              mask_info: dict | None = None, symmetry: dict | None = None, prepared: dict | None = None,
              unplaced: str = "keep", copies: dict | None = None) -> dict:
    """Steps 1 - 5 (no refinement): dict(trace, built, pruned (modelval.Model, voxel 0 at 0), stats, per-residue rows).
    candidates: the detector's output given (tests), else the detector runs. mpnn: the residue-type profile (PROFILES; skipped
    without its weights) of the traced fragments in the register's emissions (and in sequence-free residue names), weight mpnn_weight(st).
    region (Region): candidates outside it dropped before tracing (detect's tiles skipped too); mask_info: what the
    detector's pass that made the given candidates reported (choose_hand's "mask"); stats["mask"] = tiles,
    tiles_skipped, masked_out (None without a region). symmetry: a stated point group for the copies
    (structor_sym.assign: {group, source, copies {entity: stated copies}, mirrored, res_a[, centre, note]}; the
    centre defaults to the box centre voxel); None or C1: structor_trace.assign. stats["symmetry"]: its record.
    prepared: with candidates given, the detector's input map they were found in ({v, sp}: detect's / choose_hand's
    "prepared", of this same vol) for a builder that reads the map; None: prepared here.
    unplaced (with sequences; UNPLACED): what happens to the pieces the register placed in no sequence - keep them all,
    composition (those past the stated components' size, structor_trace.beyond_composition, nearest the placed model
    kept first; copies: {entity: stated copies}) or drop (every one); the pieces left out join the pruned candidates
    and stats["residues_beyond_composition"] counts them."""
    from . import progress
    from . import structor_nets as sn
    from . import structor_trace as tr
    st = W.settings
    seqs = clean_sequences(seqs)
    times = {}
    needs_map = BUILDER_NEEDS_MAP.get(st.get("builder", "linker"), lambda w: False)(W)
    mi = None if region is None else dict(mask_info or {})
    if candidates is None:
        if progress.current() != "detect":     # (the job enters it before its hand choice: its start is kept)
            progress.stage("detect")
        pk = {} if needs_map else None  # (a builder reading the map takes the detector's input: not prepared twice)
        c = detect(vol, apix, W, dev, log=log, times=times, prepared=pk,
                   **({} if region is None else dict(region=region, info=mi)))
    else:
        c = candidates
        pk = prepared if needs_map else None
    v, sp = (pk.get("v"), pk.get("sp")) if pk else (None, None)
    pk = None
    if region is not None:              # (given candidates: dropped here; the detector's pass dropped its own)
        c, out = mask_candidates(c, region)
        mi["masked_out"] = int(mi.get("masked_out", 0)) + out
        log(f"[structor] mask: {mi['masked_out']:,} C-alpha candidates outside the mask (grown by {region.margin_a:g} A) "
            f"removed from the parts searched" + (f"; {mi['tiles_skipped']:,} of {mi['tiles']:,} detector tiles outside "
                                                  "it not searched (their candidates are not counted)"
                                                  if mi.get("tiles") else ""))
    log(f"[structor] {len(c['ca']):,} C-alpha candidates (>= {st['thr']})" +
        (f", {int((c['score'] >= st['det_cut']).sum()):,} at the cut {st['det_cut']}" if "det_cut" in st else ""))
    progress.stage("trace")
    t1 = time.perf_counter()
    builder = BUILDERS.get(st.get("builder", "linker"))
    if builder is None:
        raise ValueError(f"{NAME}: the weight file asks for builder {st.get('builder')!r}, which this version does not "
                         f"have ({', '.join(BUILDERS)}): update Celeris")
    kw = {}
    if needs_map:
        if v is None:
            v, sp = sn.prepare(np.asarray(vol, np.float32), (apix, apix, apix), dev)
        kw = dict(vol=v, sp=sp, dev=dev)
    out = builder(c, W, st, log=log, **kw)
    v = None
    ix, succ, keep_score = out[:3]
    nodes = out[3] if len(out) > 3 else c
    times["link"] = time.perf_counter() - t1
    t1 = time.perf_counter()
    pos = nodes["ca"][ix]
    prob = nodes["aa_prob"][ix]
    frags = tr.fragments(succ)
    w_m = mpnn_weight(st) if mpnn else 0.0
    P = tr.RegisterParams(**register_params(st, w_m))
    n = len(ix)
    extra = None
    pname, pw = st.get("profile", "proteinmpnn_ca"), st.get("profile_weights", "")
    if w_m > 0 and (seqs or seqfree_types == "predicted"):
        prof = PROFILES.get(pname)
        if prof is None:
            raise ValueError(f"{NAME}: the weight file asks for the residue profile {st.get('profile')!r}, which this "
                             f"version does not have ({', '.join(PROFILES)}): update Celeris")
        if not PROFILE_READY.get(pname, lambda w: True)(pw):
            log(f"[structor] no weights for the residue profile ({pname}): the register uses the map's evidence alone")
            w_m = 0.0
            P = tr.RegisterParams(**register_params(st, w_m))
    if w_m > 0 and (seqs or seqfree_types == "predicted"):
        t2 = time.perf_counter()
        extra = w_m * prof(pos, frags, P.min_len, dev, weights=pw)
        times["mpnn"] = time.perf_counter() - t2
        log(f"[structor] residue profile ({st.get('profile', 'proteinmpnn_ca')}) of {int(sum(len(f) for f in frags if len(f) >= P.min_len)):,} traced "
            f"residues (weight {w_m:g}) in {times['mpnn']:.1f} s")
    named_prob = prob
    if extra is not None and not seqs:     # sequence-free names: argmax of p_detector x p_MPNN^w (renormalised)
        lp = np.log(np.clip(prob[:, :20], 1e-6, None)) + extra
        named_prob = np.exp(lp - lp.max(1, keepdims=True))
        named_prob /= named_prob.sum(1, keepdims=True)
    sym_info = None
    if seqs and symmetry and str(symmetry.get("group") or "C1").upper() != "C1":
        from . import structor_sym as ss
        sy = dict(symmetry)
        if sy.get("centre") is None:            # the box centre voxel n // 2 (x, y, z; voxel 0 at 0 A)
            sh = np.asarray(vol).shape
            sy["centre"] = [(sh[2] // 2) * apix, (sh[1] // 2) * apix, (sh[0] // 2) * apix]
        (ent, cop, lab), _regs, sym_info = ss.assign(frags, pos, prob, seqs, P, extra=extra, sym=sy, vol=vol,
                                                     apix=apix, dev=dev, log=log)
    elif seqs:
        (ent, cop, lab), _regs = tr.assign(frags, pos, prob, seqs, P, extra=extra)
        if symmetry:
            sym_info = dict(group="C1", source=symmetry.get("source", "none"), used=False)
    else:
        ent, cop, lab = np.full(n, "", dtype=object), -np.ones(n, int), np.zeros(n, int)
    pr = st.get("prune") or {}
    if pr:
        kept, dropped = tr.prune(frags, lab, keep_score, int(pr.get("min_len", 0)), float(pr.get("min_score", 0.0)))
    else:
        kept, dropped = list(frags), []
    times["register"] = time.perf_counter() - t1
    t1 = time.perf_counter()
    pieces, resn, chains, nums, flipped, guessed = tr.layout(
        kept, pos, ent, cop, lab, seqs or {}, aa_prob=named_prob if (not seqs and seqfree_types == "predicted") else None,
        chain_ids_of=chain_ids_of)
    if unplaced not in UNPLACED:
        raise ValueError(f"{NAME}: unplaced is one of {', '.join(UNPLACED)}, not {unplaced!r}")
    out_n, budget = 0, None
    if seqs and unplaced != "keep":
        if unplaced == "drop":
            out = [k for k, p in enumerate(pieces) if not (lab[np.asarray(p, int)] > 0).any()]
        else:
            budget = tr.composition_budget(seqs, copies, ent, lab)
            out = tr.beyond_composition(pieces, pos, lab, keep_score, budget)
        if out:                             # laid out again without them: chain ids stay consecutive; each piece keeps
            gone = set(out)                 # its turn (the pieces are already in sequence order)
            turned = {tuple(p): f for p, f in zip(pieces, flipped)}
            dropped = dropped + [pieces[k] for k in out]
            out_n = int(sum(len(pieces[k]) for k in out))
            out_res = {int(i) for k in out for i in pieces[k]}
            kept = [f for f in kept if any(int(i) not in out_res for i in f)]  # (fragments with a residue in the model)
            pieces, resn, chains, nums, _f, guessed = tr.layout(
                [p for k, p in enumerate(pieces) if k not in gone], pos, ent, cop, lab, seqs, chain_ids_of=chain_ids_of)
            flipped = [turned.get(tuple(p), False) for p in pieces]
            log(f"[structor] {out_n:,} unplaced residues in {len(out):,} pieces left out of the model" +
                (f" (past the {budget:,} residues of the stated components)" if budget is not None else "") +
                "; they are written with the pruned candidates")
    trace = tr.ca_model(pieces, pos, resn, chains, nums, b=100.0 * keep_score)
    pruned = None
    if dropped:                             # one chain Z, each dropped fragment its own run of numbers (gaps of 2)
        num, k = np.zeros(len(pos), int), 1
        for f in dropped:
            num[list(f)] = np.arange(k, k + len(f))
            k += len(f) + 2
        pruned = tr.ca_model(dropped, pos, np.full(len(pos), "UNK", dtype=object), np.full(len(pos), "Z", dtype=object),
                             num, b=100.0 * keep_score)
    if on_stage is not None:
        on_stage("trace", trace, pruned)
    progress.stage("backbone")
    built = tr.backbone(pieces, pos, nodes["n"][ix], nodes["c"][ix], resn, chains, nums, flipped)
    times["backbone"] = time.perf_counter() - t1
    if on_stage is not None:
        on_stage("built", built, None)
    rows = []
    aa_index = {v: k for k, v in tr.THREE.items()}
    def named_by(i):                    # (a sequence letter with no amino acid - X, U, B, Z - is built as ALA)
        if lab[i] > 0:
            q = str((seqs or {}).get(ent[i], ""))[lab[i] - 1:lab[i]]
            return "sequence" if q in tr.THREE else f"sequence letter {q or '?'}, built as ALA"
        return "network guess" if guessed[i] else "poly-Ala"
    for p in pieces:
        for i in p:
            a1 = aa_index.get(resn[i])
            rows.append(dict(chain=str(chains[i]), number=int(nums[i]), residue=str(resn[i]),
                             named_by=named_by(i),
                             entity=str(ent[i]) if lab[i] > 0 else "", detector_score=round(float(keep_score[i]), 4),
                             type_probability=round(float(prob[i][tr.AA1_INDEX[a1]]), 4) if a1 else None))
    placed = int((lab[np.concatenate([np.asarray(p, int) for p in pieces])] > 0).sum()) if pieces else 0
    copies = {}
    for i in range(n):
        if lab[i] > 0:
            copies.setdefault(str(ent[i]), set()).add(int(cop[i]))
    stats = dict(candidates=int(len(c["ca"])), candidates_used=int(n), fragments=int(len(frags)),
                 fragments_kept=int(len(kept)), fragments_pruned=int(len(dropped)),
                 residues_pruned=int(sum(len(f) for f in dropped)), residues=int(len(trace)),
                 residues_beyond_composition=out_n, composition_residues=budget,
                 chains=int(len(set(map(str, chains[np.concatenate([np.asarray(p, int) for p in pieces])])))) if pieces else 0,
                 residues_placed=placed, residues_guessed=int(sum(1 for r in rows if r["named_by"] == "network guess")),
                 copies_found={k: len(v) for k, v in copies.items()},
                 mpnn_weight=round(float(w_m), 3) if extra is not None else 0.0, residues_regrouped=0,
                 seconds={k: round(v, 2) for k, v in times.items()}, mask=mi)
    if sym_info is not None:
        stats["symmetry"] = sym_info
    from . import structor_view as sv
    if sv.active() is not None:
        sv.active().traced(pieces, pos, chains, dropped, stats, seqs)
    return dict(trace=trace, built=built, pruned=pruned, stats=stats, rows=rows)


def _view_facts(stage: str, sv_rows: str, summary: dict):
    """A stage's numbers for the job's live view (structor_view.py), when there is one."""
    from . import structor_view as sv
    if sv.active() is not None:
        sv.active().facts_of(stage, sv_rows, summary)


def finish(m, vol, apix: float, res: float, half1=None, half2=None, origin=(0.0, 0.0, 0.0), side_chains: bool = True,
           iters: int = 100, on_level=None, log=print, extra=None, extra2="same", refine_kw=None, dev=None,
           finalize: bool = False, sequence: str = "") -> dict:
    """refine_model (no rotamers, no B) -> side chains (sidechains.build_side_chains) -> refine_model (rotamers, B);
    on_level(label, model, xyz) after every blur level. extra: refine_model's
    extra restraints in the first refinement and, with extra2 "same", in the second too (else extra2 there; None:
    none); refine_kw: further refine_model arguments for both (a start model: structor_start.finish_options); dev: the
    device of all three (None: each one's default, the GPU when there is one)."""
    from . import modelrefine as mr
    from . import progress
    from . import sidechains as sc
    out = dict(stages={})
    hook = (lambda tag: (lambda info, mm, x: on_level(f"{tag} · level {info['level'] + 1} of {info['of']} "
                                                      f"({info['res']:.1f} Å)", mm, x))) if on_level else (lambda tag: None)
    progress.stage("refine")
    ex = {} if extra is None else dict(extra=extra)
    kw = dict(refine_kw or {})
    if dev is not None:
        kw["device"] = dev
    e2 = extra if isinstance(extra2, str) and extra2 == "same" else extra2
    ex2 = {} if e2 is None else dict(extra=e2)
    r1 = mr.refine_model(m, vol, apix, res, origin_a=origin, rotamers=False, adp=False, iters=iters, log=log,
                         on_level=hook("refinement 1"), **ex, **kw)
    m1 = r1["model"]
    out["stages"]["refine1"] = r1["summary"]
    _view_facts("refine", sv_rows="refine", summary=r1["summary"])
    if side_chains:
        progress.stage("side_chains")
        on = {} if dev is None else dict(device=dev, work_device=os.environ.get("CELERIS_SC_DEVICE") or dev)
        if finalize:                # every residue named by its atoms, every side chain of its type built (modelfinalize.py)
            from . import modelfinalize as mfin
            fo = mfin.finalize(m1, vol, apix, origin, res, half1, half2, sequence=sequence, log=log,
                               **({} if dev is None else dict(device=dev, work_device=on.get("work_device"))))
            s = dict(model=fo["model"], summary=dict(fo["side_chains"] or {}, finalize=fo["summary"]))
            out["finalize_table"] = fo["table"]
        else:
            s = sc.build_side_chains(m1, vol, apix, origin, res, half1, half2, log=log, **on)   # (CELERIS_SC_DEVICE still wins)
        m1 = s["model"]
        out["stages"]["side_chains"] = s["summary"]
        _view_facts("side_chains", sv_rows="side_chain", summary=s["summary"])
        out["side_chains_model"] = m1
        if on_level is not None:
            on_level("side chains placed", m1, None)
        progress.stage("refine2")
        r2 = mr.refine_model(m1, vol, apix, res, origin_a=origin, rotamers=True, adp=True, iters=iters, log=log,
                             on_level=hook("refinement 2"), **ex2, **kw)
        m1 = r2["model"]
        out["stages"]["refine2"] = r2["summary"]
        _view_facts("refine2", sv_rows="refine", summary=r2["summary"])
    out["model"] = m1
    return out


def build(vol, apix: float, res: float, seqs: dict | None = None, half1=None, half2=None, weights: str = "", dev=None,
          seqfree_types: str = "predicted", chain_ids_of=None, refine: bool = True, side_chains: bool = True,
          iters: int = 100, on_stage=None, on_level=None, candidates=None, log=print, mpnn: bool = False,
          nucleic: dict | None = None, region=None, mask_info: dict | None = None, symmetry: dict | None = None,
          start=None, fill: bool = True, hold: float | None = None, workdir: str = "", finalize: bool = False,
          prepared: dict | None = None, unplaced: str = "keep", copies: dict | None = None) -> dict:
    """The whole pipeline on one map (z, y, x, cubic, voxel 0 at 0 A): trace, built, refined (None without refine),
    pruned, stats, rows, refine stages. nucleic: build nucleic acid too ({"seqs": {name: (kind, sequence)}} or {}:
    structor_nucleic.add_to, before the refinement). region (Region on the map's grid): C-alpha and P candidates
    outside it dropped during tracing and start-model gap filling. The refinement uses the whole map. symmetry: a
    stated point group for the copies (trace_map; with or without a start model). start (structor_start.Start): the
    map traced and threaded as without one, the start model kept and the traced residues taken only where it has none,
    missing parts built (fill, with sequences; workdir: the editor engine's folder), refined with its residues held
    (hold: weight, None the default); None (the default) runs as without (structor_start). dev: every stage's device,
    the refinements and side chains too (None: the GPU when there is one). prepared: trace_map's (the detector's
    input map of the given candidates). unplaced / copies: trace_map's (with a start model every piece is kept: its
    unplaced runs may fill the start model's gaps)."""
    from . import gpu
    from .engine import cap_memory
    dev = dev or gpu.default()
    if gpu.is_gpu(dev):
        cap_memory(dev)
    if start is not None and nucleic is not None:
        raise ValueError(f"{NAME}: nucleic acid is not built on top of a start model")
    W = load_weights(weights, dev, log=log)
    seqs = clean_sequences(seqs)
    r = trace_map(vol, apix, seqs, W, dev, seqfree_types, chain_ids_of, candidates, on_stage, log, mpnn=mpnn,
                  prepared=prepared, unplaced="keep" if start is not None else unplaced, copies=copies,
                  **({} if region is None else dict(region=region, mask_info=mask_info)),
                  **({} if symmetry is None else dict(symmetry=dict(symmetry, res_a=symmetry.get("res_a") or res))))
    r["weights"] = W
    extra = None
    if start is not None:
        from . import structor_start as sst
        sst.complete(r, start, vol, apix, res, W, dev, seqs, candidates=candidates, fill_parts=fill, workdir=workdir,
                    on_stage=on_stage, log=log, region=region)
        extra = sst.hold_terms(start.model, sst.HOLD if hold is None else float(hold))
        fin_kw = sst.finish_options(start, vol, apix, sst.HOLD if hold is None else float(hold))
    if nucleic is not None:
        from . import structor_nucleic
        structor_nucleic.add_to(r, vol, apix, W, dev, seqs=nucleic.get("seqs"), log=log, on_stage=on_stage,
                                **({} if region is None else dict(region=region)))
    r["refined"] = None
    if refine and len(r["built"]):
        t1 = time.perf_counter()
        fin = finish(r["built"], vol, apix, res, half1, half2, (0.0, 0.0, 0.0), side_chains, iters, on_level, log,
                     **({} if extra is None else dict(extra=extra)), **({} if start is None else fin_kw), dev=dev,
                     finalize=finalize, sequence="\n".join(f">entity_{i}\n{v}" for i, v in enumerate((seqs or {}).values())))
        r["refined"] = fin["model"]
        r["refine_stages"] = fin["stages"]
        r["finalize_table"] = fin.get("finalize_table")
        r["stats"]["seconds"]["refine_sidechains"] = round(time.perf_counter() - t1, 2)
    if seqs and W.settings.get("regroup") and start is None:   # copies by spatial continuity on the finished model
                                                                # (names only; a start model's chains are the copies)
        regroup(r)
    return r


def regroup(r):
    """The finished model's copies assembled again by spatial continuity (structor_trace.regroup_chains on the refined
    model, else the built one); the same chain moves applied to the built model, the trace, the residue rows and
    finalize's table (the job then writes the trace and the built model again: run_into).
    Components whose copies a stated point group placed (structor_sym) keep them: their copies are operator images,
    and continuity alone could join pieces of two copies again."""
    from . import structor_trace as tr
    sy = (r.get("stats") or {}).get("symmetry") or {}
    by_group = {e for e, w in (sy.get("entities") or {}).items()
                if sy.get("used") and not str(w).startswith("junction test")}
    ce = {row["chain"]: row["entity"] for row in r["rows"] if row["entity"] and row["entity"] not in by_group}
    fin = r["refined"] if r.get("refined") is not None else r["built"]
    moves = tr.regroup_chains(fin, ce)
    if not moves:
        return
    for k in ("refined", "built", "trace"):
        if r.get(k) is not None:
            r[k] = tr.rename_chains(r[k], moves)
    for row in r["rows"]:
        row["chain"] = moves.get((row["chain"], int(row["number"])), row["chain"])
    r["rows"].sort(key=lambda x: (len(x["chain"]), x["chain"], x["number"]))
    r["stats"]["residues_regrouped"] = len(moves)
    if r.get("trace") is not None and len(r["trace"]) and "chains" in r["stats"]:
        r["stats"]["chains"] = int(len(set(map(str, np.asarray(r["trace"].chain)))))    # (as trace_map counts them)
    for row in r.get("finalize_table") or []:       # (finalize ran on the model before its chains moved)
        num = "".join(ch for ch in str(row.get("num", "")) if ch.isdigit() or ch == "-")
        if num not in ("", "-"):
            row["chain"] = moves.get((str(row.get("chain")), int(num)), row.get("chain"))


# ------------------------------------------------------------------------------------------------- sequences
def sample_sequences(project, components: str = "", comps: list | None = None) -> tuple[dict, dict, list]:
    """{entity name: sequence}, {entity: [chain ids]} and the components (name, chains, copies, length) of the
    sample's protein components with a sequence (the names given, else all); comps: such components given instead
    (Model from sequence's: the sample's or a FASTA's)."""
    from . import sample as sm
    if comps is None:
        smp = sm.read(project)
        comps = list(smp.get("components") or [])
        if str(components).strip():
            comps = sm.components_of(smp, str(components))
    comps = [c for c in comps if c and c.get("sequence") and c.get("kind", "protein") == "protein"]
    seqs, chains, info = {}, {}, []
    for k, c in enumerate(comps):
        name = c.get("name") or c.get("chains") or f"component {k + 1}"
        q = "".join(str(c["sequence"]).split()).upper()
        same = next((x for x in info if seqs[x["name"]] == q), None)
        if same is not None:                    # two components with one sequence: one entity, its copies added (the
            same["copies"] += int(c.get("copies") or 1)        # register cannot tell them apart)
            same["chains"] += [x for x in sm.chain_list(c.get("chains")) if x not in same["chains"]]
            same["merged"] = same.get("merged", [same["name"]]) + [str(name)]
            continue
        while name in seqs:
            name += "'"
        seqs[name] = q
        chains[name] = sm.chain_list(c.get("chains"))
        info.append(dict(name=name, chains=chains[name], copies=int(c.get("copies") or 1), length=len(q)))
    return seqs, chains, info


def _na_seqs(project, components: str = "", comps: list | None = None) -> dict:
    from .structor_nucleic import sample_na_sequences
    return sample_na_sequences(project, components, comps)


# ------------------------------------------------------------------------------------------------- the job
@dataclass
class StructorSettings:
    sequences: str = "sample"       # sample: thread the sample's protein sequences (Project > Sample) onto the traced
                                    # chains; none: sequence-free (no register: residue names are guesses)
    components: str = ""            # the sample's components to use (names, comma-separated); empty: every protein
                                    # component with a sequence

    # (kw_only: mpnn stays the third positional setting)
    symmetry: str = field(default="sample", kw_only=True)  # point group relating copies about the box centre
                                    # (structor_sym): operator images
                                    # of one subunit instead of chains joined by the junction test. sample: the sample's stated
                                    # symmetry (Project > Sample), C1 when it states none; or a group typed here (C1,
                                    # Cn, Dn, T, O, I), which wins over the sample's. Never detected. Used for an
                                    # entity whose stated copies are a multiple of the group's order, when the trace
                                    # and the map hold the group (else the junction test, with a note)
    mpnn: bool = False              # add a residue-type profile of the traced chains (a network after ProteinMPNN's
                                    # C-alpha architecture) to the map's evidence when threading sequences and naming
                                    # residues sequence-free; needs profile weights (none installed yet: off)
    seqfree_types: str = "predicted"  # sequence-free residue names: predicted (the network's most likely type, marked
                                    # as a guess) or ala (poly-Ala)
    cls: int = 0                    # the map input has classes: the class (1-based); 0: the class with most particles
    map_path: str = ""              # an .mrc file instead of the map input (absolute, or relative to the project)
    resolution_a: float = 0.0       # the map's resolution (A); 0: the map job's
    refine: bool = True             # refine the built model in the map (most of the job's time)
    side_chains: bool = True        # build side chains where the density supports them (between two refinements)
    finalize: bool = False          # instead of that test: every residue named by the atoms it has (the sequence's type, else
                                    # the map's: each type placed and fitted) and every side chain of that type built where
                                    # the local resolution allows (modelfinalize.py); finalize.csv lists the changes
    glycans: str = "auto"           # N-glycans on N-X-S/T Asn after the refinement (structor_extras): sugars fitted in
                                    # half map 1, each kept only where half map 2 supports it; auto (when the sample's
                                    # sequences were threaded), on, off. 11 public EMDB maps at 2.0 - 3.3 A with
                                    # their deposited sugars removed: 230 built, 198 within 1 A (precision 0.86),
                                    # 41 % of the N-linked sugars back; 6 - 140 s per map
    waters: str = "off"             # waters at map peaks >= 1 rmsd 2.4 - 3.4 A from an N / O, >= 1 rmsd in both half
                                    # maps, falling off on every side, refined with one B each (structor_extras): auto
                                    # (at 3.0 A or finer), on, off (the default: on the same 11 maps 2,661 placed, 1,094 within
                                    # 1 A of a deposited water (precision 0.41 - 0.12 to 0.98 per map, as fully as
                                    # each deposited model has its waters), recall 0.27 of the first shell)
    iters: int = 100                # L-BFGS iterations per blur level of each refinement
    validate: bool = True           # the model-vs-map report of the refined model (CC_mask, Q, geometry)
    q_scores: bool = True           # report: Q-scores per atom and residue
    weights: str = ""               # another weight file (a later release's, a test's); empty: the installed one
    hand: str = "auto"              # auto: the map's hand from its traced helices (choose_hand; left-handed helices:
                                    # the model is built in the map's mirror image, map_fitted_into.mrc, and said so);
                                    # given: build in the map as it is; mirrored: build in its mirror image
    nucleic: bool = False           # experimental: build nucleic acid too (P atoms found by the same network, strands
                                    # traced, nucleotides placed; the sample's RNA / DNA sequences threaded when
                                    # sequences is sample); refined with the protein. The base types are mostly guesses
                                    # and the refinement can move phosphates out of their density: 11 maps, 8,155
                                    # deposited P - P recall 0.69, precision 0.85 (ModelAngelo recall 0.77-0.79), exact
                                    # base 0.31-0.33; P recall after the refinement 0.49-0.60 (EMD-42495 0.87 -> 0.59)
    mask: str = ""                  # a region mask: C-alpha (and P) candidates outside it - its voxels >= 0.5 grown by
                                    # mask_margin_a - are dropped before tracing, and detector tiles outside it are not
                                    # run; the detector reads the map as it is (not multiplied by the mask), and the
                                    # refinement and the report use the whole map. A MaskCreate job, any job holding a
                                    # mask, or an .mrc file (resampled to the map's grid); empty: none
    mask_margin_a: float = MASK_MARGIN_A    # the mask grown by this (A) before candidates are tested against it
    start_file: str = ""            # a model file to build on instead of the start input (.cif / .pdb, gzipped too;
                                    # absolute or relative to the project, in the map's frame: refused when its
                                    # backbone reads no density there, a chain reading none left out); empty: the
                                    # start input, or none
    start_trim: float = START_TRIM  # with a start model: its residues whose backbone reads the map under this x the
                                    # model's median (3-residue mean) give way to the trace (put back where it has
                                    # none); 0: keep every residue
    start_fill: bool = True         # with a start model and sequences: close the short gaps (up to 4 residues) the
                                    # merged model leaves where its anchors read density (>= 1 z), lie within reach
                                    # and unbuilt density lies between them (a path of C-alphas through that density);
                                    # longer gaps and chain ends are left as the trace built them
    unplaced: str = "keep"          # with sequences, the traced pieces placed in no sequence (poly-Ala): keep: every piece;
                                    # composition (opt-in): keep those nearest the placed chains while the model holds no
                                    # more residues than the sample's components (length x copies) - density of other
                                    # molecules in the box is left out; drop: none (only residues placed in a sequence).
                                    # Left-out pieces are written with the pruned candidates. composition is not the
                                    # default: it was chosen after the sealed test's results (post hoc,
                                    # records/benchmarks/structor-unplaced-composition.md) and waits for a held-out check
    start_hold: float = START_HOLD  # with a start model: weight of the restraints holding its residues to their shape
                                    # in the first refinement (local reference pairs); the
                                    # second, after the side chains, fits the map at HOLD_SECOND x this; 0: refined like
                                    # the new residues


def _start_protein(src: dict, read: bool = True) -> None:
    """Refuses a start model without amino-acid residues (Structor builds protein on top of it; nucleic acid is not
    built on top of a start model): read whole (the job), or read=False - a bounded scan for a protein C-alpha
    (structor_start.has_protein; the job submission, in the dashboard's process, never parses the model)."""
    from . import modelval as mv
    from . import structor_start as sst
    if not (sst.protein_residues(mv.read_model(src["path"])) if read else sst.has_protein(src["path"])):
        raise ValueError(f"{NAME}: the start model {src['what']} holds no protein residues: Structor builds protein on "
                         "top of a start model (nucleic acid is not built on top of one)")


def structor_job(project: Project, map_in, start_in=None, s: StructorSettings = None, label: str = "") -> Job:
    if isinstance(start_in, StructorSettings):             # (called as structor_job(project, map_in, s, label))
        s, start_in, label = start_in, None, s if isinstance(s, str) else label
    s = s or StructorSettings()
    if s.sequences not in MODES:
        raise ValueError(f"{NAME}: sequences {s.sequences!r} - sample or none")
    if s.seqfree_types not in SEQFREE_TYPES:
        raise ValueError(f"{NAME}: seqfree_types {s.seqfree_types!r} - predicted or ala")
    if not 1 <= int(s.iters) <= 1000:
        raise ValueError(f"{NAME}: iters {s.iters}: 1 - 1000")
    if s.hand not in HAND_SETTINGS:
        raise ValueError(f"{NAME}: hand {s.hand!r} - {', '.join(HAND_SETTINGS)}")
    for k in ("glycans", "waters"):
        if str(getattr(s, k)) not in ("auto", "on", "off"):
            raise ValueError(f"{NAME}: {k} {getattr(s, k)!r} - auto, on or off")
    if not 0.0 <= float(s.mask_margin_a) <= 20.0:
        raise ValueError(f"{NAME}: mask_margin_a {s.mask_margin_a}: 0 - 20 A")
    if not 0.0 <= float(s.start_trim) <= 1.0:
        raise ValueError(f"{NAME}: start_trim {s.start_trim}: 0 - 1 (a share of the start model's median)")
    if not 0.0 <= float(s.start_hold) <= 100.0:
        raise ValueError(f"{NAME}: start_hold {s.start_hold}: 0 - 100")
    from . import structor_sym as ss
    s.symmetry = ss.check_setting(s.symmetry)
    ins, params = [], dict(params_of(s))
    sf = str(s.start_file or "").strip()
    if start_in not in (None, "", 0) and sf:
        raise ValueError(f"{NAME}: give the start input or start_file, not both")
    if start_in not in (None, "", 0) or sf:
        if s.nucleic:
            raise ValueError(f"{NAME}: nucleic acid is not built on top of a start model: turn nucleic off or leave "
                             "the start model empty")
        from . import structor_start as sst
        if sf and not sst.is_model_file(sf):
            raise ValueError(f"{NAME}: start_file {sf}: a .cif or .pdb model file")
        if sf:
            _start_protein(sst.source(project, sf), read=False)     # (no such file, or no protein in it: refused now)
    if start_in not in (None, "", 0):
        from .jobinputs import need
        sj = need(project, start_in, kinds=("model",), who=f"{NAME} start model")
        ins.append(sj)
        params["start"] = sj.id
        from . import structor_start as sst
        try:
            src = sst.source(project, sj.id)
        except ValueError:                              # (no model yet - a job still to run: checked when this runs)
            src = None
        if src is not None:
            _start_protein(src, read=False)
    mk = str(s.mask or "").strip()
    mask_job = None
    if mk.lower() in ("none", "off"):
        mk = ""
    if mk.lower().endswith(".mrc"):
        if not os.path.isfile(project.abs(mk)):
            raise ValueError(f"{NAME}: mask {mk}: no such file")
    elif mk:
        from .jobinputs import need
        try:
            mask_job = need(project, int(mk) if mk.isdigit() else mk, kinds=("mask",), who=f"{NAME} mask")
        except KeyError:
            raise ValueError(f"{NAME}: mask {mk}: no job {mk} in this project - give a Create mask job, a job holding "
                             "a mask, an .mrc file, or none") from None
        mk = str(mask_job.id)
    params["mask"] = mk
    if map_in in (None, "", 0):
        if not s.map_path:
            raise ValueError(f"{NAME}: give a map input or map_path")
    else:
        from .jobinputs import need
        mj = need(project, map_in, who="Structor")
        ins.insert(0, mj)
        params["map"] = mj.id
    if mask_job is not None and mask_job.id not in {j.id for j in ins}:     # (a queued mask job: waited for)
        ins.append(mask_job)
    from .jobinputs import need_resolution
    need_resolution(project, map_in, s.resolution_a, s.cls, s.map_path)     # (refused now, not after it queued)
    if s.sequences == "sample":
        seqs, _, _ = sample_sequences(project, s.components)
        if not seqs and not (s.nucleic and _na_seqs(project, s.components)):
            raise ValueError(f"{NAME}: the sample has no protein component with a sequence (Project > Sample: add a "
                             "FASTA file), or choose sequences none (sequence-free)")
    return project.new_job("Structor", params, ins,
                           label or ("structor" + (f"_in{params['map']:03d}" if "map" in params else "")))


def _write_json(path: str, d: dict):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
    pathmap.replace(tmp, path)


class _Stages:
    """structor_stages.json and structor_live.json as the job goes (what Exemplar reads while it runs)."""

    def __init__(self, project, job, origin, apix, mode, weights_info, log):
        self.project, self.job, self.origin, self.apix, self.log = project, job, np.asarray(origin, float), apix, log
        self.d = dict(mode=mode, weights=weights_info, stages=[], started=time.time(), done=False)
        self.live_n = 0
        self.path = job.out(STAGES_FILE)
        _write_json(self.path, self.d)

    def model(self, key: str, m, extra: dict | None = None):
        from . import modelval as mv
        f = self.job.out(STAGE_FILES[key])
        mm = _shift(m, self.origin)
        mv.write_cif(f, mm, name=f"{self.job.name} {STAGE_LABELS[key]}")
        res = len(set(zip(np.asarray(m.chain).astype(str).tolist(), np.asarray(m.resseq).astype(str).tolist())))
        row = dict(key=key, label=STAGE_LABELS[key], file=self.project.rel(f), time=round(time.time(), 1), atoms=int(len(m)),
                   residues=int(res), chains=int(len(np.unique(np.asarray(m.chain).astype(str)))) if len(m) else 0,
                   **(extra or {}))
        self.d["stages"] = [s for s in self.d["stages"] if s["key"] != key] + [row]
        _write_json(self.path, self.d)
        from . import structor_view as sv
        if sv.active() is not None:
            sv.active().model(key, m)
        return f

    def live(self, label: str, m, x):
        """A refinement level's C-alphas (map frame) as the live frame."""
        xyz = np.asarray(m.xyz if x is None else x, np.float64)
        nm = np.asarray(m.name).astype(str)[:len(xyz)]
        ca = np.flatnonzero(nm == "CA")
        self.live_n += 1
        P = xyz[ca] + self.origin[None]
        d = dict(n=self.live_n, label=label, time=round(time.time(), 1),
                 chain=np.asarray(m.chain).astype(str)[ca].tolist(), resseq=np.asarray(m.resseq).astype(str)[ca].tolist(),
                 xyz=np.round(P, 2).ravel().tolist())
        _write_json(self.job.out(LIVE_FILE), d)
        self.d["live"] = dict(n=self.live_n, label=label, time=d["time"])
        _write_json(self.path, self.d)
        from . import structor_view as sv
        if sv.active() is not None:
            sv.active().note(label)

    def end(self, **kw):
        self.d.update(done=True, **kw)
        _write_json(self.path, self.d)


def _write_rows(path: str, rows: list):
    import csv
    keys = ("chain", "number", "residue", "named_by", "entity", "detector_score", "type_probability")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in rows:
            w.writerow([r.get(k) for k in keys])


@logged
def run_structor(project: Project, job, log=print) -> dict:
    job = project.job(job)
    return run_into(project, job, settings_of(job, StructorSettings), log=log)


def from_sequence_settings(ms) -> StructorSettings:
    """A Model from sequence job's settings (source structor) as Structor's: the same map, class, resolution, report;
    its `refine` (else: queue a Refine model in map job) is the refinement in the job."""
    return StructorSettings(sequences="sample", cls=ms.cls, map_path=ms.map_path, resolution_a=ms.resolution_a,
                            refine=ms.refine, validate=ms.validate, q_scores=ms.q_scores)


def run_into(project: Project, job, s: StructorSettings, comps: list | None = None, log=print) -> dict:
    """The build into `job` (a Structor job, or a Model from sequence job with source structor: comps = its
    components, from the sample or its FASTA). Its stages' results are written as they come (structor_view.py: the
    job page's slices, peaks, links and chains)."""
    from . import structor_view as sv
    sv.start(job, log)
    failed = True
    try:
        out = _run_into(project, job, s, comps, log)
        failed = False
        return out
    finally:
        sv.finish(failed)


RUN_STAGES = [("load", "Map and weights"), ("detect", "Find C-alphas"), ("trace", "Trace and thread"),
              ("backbone", "Backbone"), ("refine", "Refine", ("detect", 15.0)),
              ("side_chains", "Side chains", ("detect", 5.0)), ("refine2", "Refine again", ("detect", 15.0)),
              ("extras", "Glycans and waters", ("detect", 3.0)),
              ("report", "Report", ("detect", 2.0))]


def _run_into(project: Project, job, s: StructorSettings, comps: list | None = None, log=print) -> dict:
    from . import gpu, progress
    from . import modelval as mv
    from .modelfit import FITTED_INTO, _link_or_copy, _target, _write_with_origin
    t0 = time.time()
    progress.stages(RUN_STAGES)
    from . import structor_view as sv
    sv.active().declare(RUN_STAGES)
    progress.stage("load")
    tg = _target(project, job, s)          # voxels that are not cubes: resampled to cubes (maputil.to_cubic_voxels)
    apix, n = float(tg["apix"]), tg["map"].shape[0]
    res = float(s.resolution_a or tg["res"] or 0.0)
    if not res:
        raise ValueError(f"{NAME}: the map's resolution is not known: give resolution_a")
    vol = np.asarray(tg["map"], np.float32)
    seqs, chains_of, given = ({}, {}, comps)
    comps = []
    if s.sequences == "sample":
        seqs, chains_of, comps = sample_sequences(project, s.components, given)
        if not seqs and not (s.nucleic and _na_seqs(project, s.components, given)):
            raise ValueError(f"{NAME}: no protein component with a sequence in the sample")
    mode = "sample sequences" if seqs else "sequence-free"
    log(f"[structor] map {tg['name']} ({n} px at {apix:.4f} A/px, {res:g} A); {mode}"
        + ("".join(f"; {c['name']} {c['length']} residues x {c['copies']}" + (f" (chains {', '.join(c['chains'])})" if c['chains'] else "")
                   for c in comps)))
    dev = gpu.default()
    sv.active().frame(vol, apix, tg["origin"], res, mode, dev)
    W = load_weights(s.weights, dev, log=log)
    winfo = dict(name=W.info.get("name"), file=os.path.basename(W.path), sha256=W.sha256 or _sha256(W.path),
                 trained_on=(WEIGHTS["trained_on"] if W.info.get("name") == WEIGHTS["name"]
                             else (W.info.get("provenance") or {}).get("trained_on") or "not stated in the file"),
                 builder=W.settings.get("builder", "linker"), settings={k: W.settings.get(k) for k in ("det_cut", "cut", "u", "thr", "halo", "prune", "regroup")
                                                               if k in W.settings})
    S = _Stages(project, job, tg["origin"], apix, mode, winfo, log)

    def chain_ids_of(ent, copy):
        ch = chains_of.get(ent) or []
        return ch[copy] if 0 <= copy < len(ch) else None

    def on_stage(key, m, pruned):
        f = S.model(key, m)
        log(f"[structor] {STAGE_LABELS[key]}: {len(m):,} atoms -> {os.path.basename(f)}")
        if pruned is not None and len(pruned):
            S.model("pruned", pruned)

    def on_level(label, m, x):
        S.live(label, m, x)
    from .voltools import flip_hand
    region, mask_note = None, None
    mk = str(getattr(s, "mask", "") or "").strip()
    if mk and mk.lower() not in ("none", "off"):
        mv_ = mask_on_grid(project, mk, n, apix)
        region = Region(mv_, apix, margin_a=float(s.mask_margin_a))
        mask_note = dict(mask=mk, margin_a=float(s.mask_margin_a), share=round(region.share, 4),
                         grown_share=round(region.grown_share, 4))
        log(f"[structor] mask {mk}: {100 * region.share:.1f} % of the box at >= 0.5, {100 * region.grown_share:.1f} % "
            f"grown by {s.mask_margin_a:g} A; the detector reads the whole map, candidates outside are dropped")
        del mv_
    start_src = None
    sref = (job.params or {}).get("start") if getattr(job, "type", "Structor") == "Structor" else None
    sref = str(sref or "").strip() or str(getattr(s, "start_file", "") or "").strip()
    start_m0, start_fit = None, None
    hand_s = getattr(s, "hand", "auto") or "auto"
    if sref:
        from . import structor_start as sst
        start_src = sst.source(project, sref)
        _start_protein(start_src)
        start_m0 = sst.prepare(mv.read_model(start_src["path"]), tg["origin"])
        log(f"[structor] start model {start_src['what']}: only what it leaves out is built")
    progress.stage("detect")
    if start_src is not None:               # the start model sits in one hand of the map: the hand setting, else the
        from . import structor_start as sst  # start job's when it was placed in this map, else the hand its backbone
        t0h = time.time()                   # reads better; refused where it reads no density (another map or origin)
        fixed = sst.start_hand(start_src, sst.map_key((job.params or {}).get("map"), getattr(s, "map_path", ""),
                                                    getattr(s, "cls", 0)), str(tg.get("source") or ""))
        fits = {}
        if hand_s != "auto":
            hand, why = ("mirrored" if hand_s == "mirrored" else "as given"), "chosen (setting hand)"
        elif fixed is not None:
            hand, why = fixed, "the start model's hand (placed in this map" + (
                "'s mirror image)" if fixed == "mirrored" else ")")
        else:
            fits = {h: sst.read_fit(start_m0, flip_hand(vol) if h == "mirrored" else vol, apix)
                    for h in ("as given", "mirrored")}
            if not any(np.isfinite(v) and v >= sst.FIT_MIN_Z for v in fits.values()):   # (copies off the map: by
                fits = {h: sst.read_fit(start_m0, flip_hand(vol) if h == "mirrored" else vol, apix, chains=True)
                        for h in ("as given", "mirrored")}                           # the best chain's)
            hand = max(fits, key=lambda h: (np.nan_to_num(fits[h], nan=-1e9), h == "as given"))
            why = "the hand the start model's backbone reads better (median z " + ", ".join(
                f"{h} {v:.2f}" for h, v in fits.items()) + ")"
        start_fit = fits.get(hand)
        if start_fit is None:
            start_fit = sst.read_fit(start_m0, flip_hand(vol) if hand == "mirrored" else vol, apix)
        if not np.isfinite(start_fit) or start_fit < sst.FIT_MIN_Z:
            start_fit = sst.read_fit(start_m0, flip_hand(vol) if hand == "mirrored" else vol, apix, chains=True)
        if not np.isfinite(start_fit) or start_fit < sst.FIT_MIN_Z:
            raise ValueError(f"{NAME}: the start model {start_src['what']} does not sit in this map's density "
                             f"(median backbone {start_fit:.2f} z over the box in hand {hand}, under {sst.FIT_MIN_Z:g}): "
                             "it belongs to another map, origin or box - fit it into this map first (Fit model)")
        log(f"[structor] start model in hand {hand} ({why}); its backbone reads {start_fit:.2f} z")
        hc = dict(hand=hand, why=why, candidates=None, evidence=dict(start_fit={k: round(float(v), 3)
                                                                                 for k, v in fits.items()}),
                  seconds=round(time.time() - t0h, 2), mask=None)
    elif hand_s == "auto":
        sv.active().mute = True             # (the hand test's linker pass is not the job's graph)
        try:
            hc = choose_hand(vol, apix, W, dev, log=log, **({} if region is None else dict(region=region)))
        finally:
            sv.active().mute = False
    else:
        hc = dict(hand="mirrored" if hand_s == "mirrored" else "as given", why="chosen (setting hand)", candidates=None,
                  evidence={}, seconds=0.0, mask=None)
    sv.active().hand(hc)
    h1, h2, lr = tg["half1"], tg["half2"], tg["localres"]
    if hc["hand"] == "mirrored":            # built in the mirror image: map, half maps, local resolution and mask mirrored
        vol = np.asarray(flip_hand(vol), np.float32)
        h1, h2, lr = (None if x is None else np.asarray(flip_hand(x)) for x in (h1, h2, lr))
        if region is not None:
            region = region.mirrored()
    start, fill_dir = None, None
    if start_src is not None:
        from . import structor_start as sst
        m0, off_map = sst.chains_in_density(start_m0, vol, apix, log=log)      # (whole chains off the density: with
        if not sst.protein_residues(m0):                                       # any start_trim)
            raise ValueError(f"{NAME}: no chain of the start model {start_src['what']} sits in this map's density "
                             f"(each reads under {sst.FIT_MIN_Z:g} z): fit it into this map first (Fit model)")
        kept, tinfo = sst.trim(m0, vol, apix, float(s.start_trim), log=log)
        start = sst.Start(kept, seqs, {c["name"]: c["copies"] for c in comps},
                         info=dict(tinfo, source=start_src["what"], source_job=start_src["job"], hand=hc["hand"],
                                   fit_z=round(float(start_fit), 3), chains_off_map=off_map), log=log,
                         trimmed=mv.subset(m0, ~sst.start_mask(m0, kept)), full=m0,
                         swap=sst.SWAP and float(s.start_trim) > 0)
        if len(start.model):
            S.model("start", start.model)
        import tempfile                     # a folder of the job's own: never one that may hold the start file
        os.makedirs(job.data_path, exist_ok=True)
        fill_dir = tempfile.mkdtemp(prefix="structor_fill_", dir=job.data_path)
    symi = None
    if seqs:                                # the copies' point group: the setting, else the sample's statement
        from . import structor_sym as ss
        symi = ss.resolve(project, getattr(s, "symmetry", "sample") or "sample")
        symi.update(copies={c["name"]: int(c["copies"]) for c in comps}, mirrored=hc["hand"] == "mirrored")
        if symi["group"] != "C1":
            log(f"[structor] symmetry {symi['group']} ({'the sample' if symi['source'] == 'sample' else 'the setting'}): "
                f"copies as operator images of one subunit where the trace and the map hold it")
    if s.finalize and not s.side_chains:
        log("[structor] finalize needs side_chains: it is not run")
    try:
        r = build(vol, apix, res, seqs or None, h1, h2, s.weights, dev, s.seqfree_types,
                  chain_ids_of if seqs else None, s.refine, s.side_chains, int(s.iters), on_stage, on_level,
                  candidates=hc["candidates"], prepared=hc.pop("prepared", None), log=log, mpnn=bool(s.mpnn),
                  finalize=bool(s.finalize and s.side_chains),
                  unplaced=str(getattr(s, "unplaced", "keep") or "keep"),
                  copies={c["name"]: int(c["copies"]) for c in comps},
                  nucleic=dict(seqs=_na_seqs(project, s.components, given) if s.sequences == "sample" else {}) if s.nucleic else None,
                  **({} if region is None else dict(region=region, mask_info=hc.get("mask"))),
                  **({} if symi is None else dict(symmetry=symi)),
                  **({} if start is None else dict(start=start, fill=bool(s.start_fill), hold=float(s.start_hold),
                                                   workdir=fill_dir)))
    finally:
        if fill_dir is not None and os.path.isdir(fill_dir):
            import shutil
            shutil.rmtree(fill_dir, ignore_errors=True)     # (the editor engine's working files)
    st = r["stats"]
    warnings = []
    sy = st.get("symmetry")
    if sy and sy.get("group", "C1") != "C1":
        if not sy.get("used"):
            warnings.append(f"symmetry {sy['group']} not used for the copies: {sy.get('why') or 'refused'}; copies by "
                            "the junction test")
        else:
            off = [f"{e} ({w.partition(': ')[2] or w})" for e, w in (sy.get("entities") or {}).items()
                   if w.startswith("junction test")]
            if off:
                warnings.append(f"symmetry {sy['group']} not used for {', '.join(off)}: copies by the junction test")
    if hc["hand"] == "mirrored":
        warnings.append("the map has the other hand: the model was built in its mirror image, map_fitted_into.mrc ("
                        + hc["why"] + ") - flip the map's hand (Map tools) to use it as it is")
    elif hc["hand"] == "not determined":
        warnings.append(f"hand not determined ({hc['why']})")
    if start is not None:
        si = st.get("start") or {}
        warnings.append(f"built on top of {start_src['what']}: {si.get('residues_kept', 0):,} of its residues kept, "
                        f"{si.get('trimmed', 0) + si.get('trimmed_short', 0):,} dropped where the map does not "
                        "support them")
        if si.get("chains_off_map"):
            warnings.append(f"start chains {', '.join(si['chains_off_map'])} left out: they read no density in this "
                            "map (placed off it)")
    if not st["residues"] and not (r.get("nucleic") or {}).get("nucleotides"):
        raise ValueError(f"{NAME}: no chain was traced in the map (no C-alpha candidates linked into fragments of "
                         f"{(W.settings.get('prune') or {}).get('min_len', 3)} or more residues)")
    if st.get("residues_regrouped"):        # the chains moved after the trace and the built model were written: the
        for k in ("trace", "built"):        # stage files take the chains of fitted.cif and structor_residues.csv
            if r.get(k) is not None and len(r[k]):
                S.model(k, r[k])
    final = r["refined"] if r["refined"] is not None else r["built"]
    from . import structor_extras as sx            # glycans, then waters, on the refined model (StructorSettings)
    xs = sx.in_job(job, r, final, vol, apix, res, h1, h2, s, bool(seqs), log=log)   # h1 / h2 in the built hand
    final = xs["model"]
    sv.active().facts_of("extras", "extras", xs["summary"], merge=False)
    if r["refined"] is None:
        warnings.append("refine off: the model is the backbone as built through the C-alphas, not refined")
    S.model("refined", final)
    _write_rows(job.out(RESIDUES_FILE), r["rows"])
    fitted = _shift(final, tg["origin"])
    src = tg["source"]
    if tg["padded"] or hc["hand"] == "mirrored":
        src = job.out(FITTED_INTO)
        _write_with_origin(src, vol, apix, tg["origin"])
    else:
        try:
            _link_or_copy(src, job.out(FITTED_INTO))
        except OSError as e:
            log(f"[structor] could not put the map beside the model ({e}): it is {src}")
    found = st.get("copies_found") or {}
    seq_res = sum(c["length"] * max(int(c["copies"]), int(found.get(c["name"], 0))) for c in comps)
    rel = (lambda p: os.path.relpath(p, project.root) if str(p).startswith(str(project.root)) else p)   # noqa: E731
    summ = dict(map=rel(src), mode=mode, sequences=s.sequences, components=comps, weights=winfo,
                residues_built=st["residues"], chains=st["chains"], fragments=st["fragments_kept"],
                residues_pruned=st["residues_pruned"], fragments_pruned=st["fragments_pruned"],
                residues_beyond_composition=st.get("residues_beyond_composition", 0),
                candidates=st["candidates"], residues_in_sequence=st["residues_placed"],
                residues_guessed=st["residues_guessed"], copies_found=st["copies_found"], mpnn_weight=st.get("mpnn_weight", 0.0),
                sequence_residues=int(seq_res) or None,
                sequence_coverage=round(st["residues_placed"] / seq_res, 4) if seq_res else None,
                atoms=int(len(fitted)), resolution_a=res, origin_a=[float(x) for x in tg["origin"]], box=n,
                apix=round(apix, 5), stage_seconds=dict(st["seconds"], hand=hc["seconds"]),
                hand=hc["hand"], hand_why=hc["why"], hand_flipped=hc["hand"] == "mirrored",
                **({"symmetry": sy} if sy else {}),
                hand_evidence={k: {q: v.get(q) for q in ("right", "left", "at_cut", "mean_score", "linked")}
                               for k, v in hc["evidence"].items()},
                stages={k: STAGE_FILES[k] for k in STAGE_FILES if (k != "pruned" or st["fragments_pruned"])
                        and (k != "start" or start is not None)})
    if start is not None:
        summ["start"] = dict(st.get("start") or {}, source=start_src["what"], job=start_src["job"],
                             mirrored=start_src["mirrored"])
    summ.update(xs["summary"])
    if region is not None:
        mi = dict(mask_note, **(st.get("mask") or {}))
        if (r.get("nucleic") or {}).get("p_masked_out") is not None:
            mi["p_masked_out"] = r["nucleic"]["p_masked_out"]
        summ["mask"] = mi
        summ["candidates_masked_out"] = int(mi.get("masked_out", 0))
    if r.get("nucleic") is not None:
        summ["nucleic"] = r["nucleic"]
    if r.get("finalize_table") is not None:
        from . import modelfinalize as mfin
        mfin.write_csv(job.out("finalize.csv"), r["finalize_table"])
    if r.get("refine_stages"):
        summ["refinement"] = {k: {q: v.get(q) for q in ("map_weight", "seconds")} if isinstance(v, dict) else v
                              for k, v in r["refine_stages"].items()}
    if mode == "sequence-free":
        warnings.append("sequence-free: residue names are the network's guesses" if s.seqfree_types == "predicted"
                        else "sequence-free: every residue is named ALA (poly-Ala)")
    elif seq_res and st["residues_placed"] < 0.5 * seq_res:
        warnings.append(f"{st['residues_placed']:,} of {seq_res:,} sequence residues were placed (threaded); the rest "
                        "of the model is unassigned (poly-Ala chains)")
    if st.get("residues_beyond_composition") and st.get("composition_residues") is not None:
        warnings.append(f"{st['residues_beyond_composition']:,} traced residues placed in no sequence were left out of the "
                        "model: the stated components hold no more residues (they are in the pruned candidates; set "
                        "unplaced to keep to build them, or add the missing components to the sample)")
    warnings.append("a built model must be checked residue by residue (Q, the density, the sequence) before use")
    if s.validate:
        progress.stage("report")
        rep = mv.report(vol, fitted, apix, tg["origin"], h1, h2, res, 0, 3.0, s.q_scores,
                        lr, tg["contour"], True, log=log, ccd=mv.project_ccd(project, log))
        rs = rep["summary"]
        summ.update({k: v for k, v in rs.items() if k not in summ and k != "seconds"})
        summ["report_seconds"] = rs.get("seconds")
        sv.active().facts_of("report", "report", summ, extra=[("Time", f"{float(rs.get('seconds') or 0.0):.1f} s")])
        warnings += [w for w in mv.warnings_for(rs) if "Fit model" not in w]
        mv.write_report(project, job, rep, job.out("fitted.cif"), src, apix, tg["origin"], f"{job.name} · {NAME}")
        mv.write_trace(job.out("model_trace.json"), fitted, apix, tg["origin"], rel(src), rep)
    else:
        from .maputil import write_mrc
        from .modelfit import lowpass
        write_mrc(job.out(mv.MODEL_MAP_FILE), lowpass(mv.model_map(fitted, n, apix, tg["origin"]), apix, res), apix,
                  origin_a=tg["origin"])
        mv.write_trace(job.out("model_trace.json"), fitted, apix, tg["origin"], rel(src), None)
    mv.write_pdb(job.out("fitted.pdb"), fitted, log=log)
    summ["cc"] = summ.get("cc_mask")
    summ["warnings"] = warnings
    summ["seconds"] = round(time.time() - t0, 1)
    S.end(seconds=summ["seconds"])
    for w in warnings:
        log(f"[structor] warning: {w}")
    project.set_status(job, "finished", mv._jsonable(summ))
    return summ


def key(s: dict) -> str:
    if not s.get("residues_built"):
        return ""
    out = f"{s['residues_built']:,} residues in {s.get('chains', 0)} chains"
    if s.get("sequence_coverage") is not None:
        out += f" · {100 * s['sequence_coverage']:.0f} % of the sequence"
    elif s.get("mode") == "sequence-free":
        out += " · sequence-free"
    if s.get("start"):
        out += f" · {s['start'].get('residues_kept', 0):,} from the start model"
    if s.get("glycans_built"):
        out += f" · {s['glycans_built']} sugars"
    if s.get("waters_placed"):
        out += f" · {s['waters_placed']:,} waters"
    if s.get("cc_mask") is not None:
        out += f" · CC_mask {s['cc_mask']:.2f}"
    return out + warn_mark(s)


def spec():
    """The Structor entry of jobs.registry()."""
    from .jobspec import Input, JobSpec
    from .modelval import MODEL_JOBS
    return JobSpec("Structor", "an atomic model built from the map alone: C-alphas found by a network, traced into "
                   "chains, the sample's sequences threaded onto them (or none), backbone and side chains built and "
                   "the model refined; the C-alpha trace, the built and the refined model kept apart", StructorSettings,
                   (Input("map", (), optional=True, kind="map", doc="the map the model is built in (or map_path)"),
                    Input("start", MODEL_JOBS, optional=True, require=("model",), no_default=True,
                          doc="a docked or built model to complete (Model from sequence, Fit model into map, a model "
                              "saved from the editor, any job holding a model; or start_file): only what it leaves "
                              "out is built")),
                   structor_job, run_structor, key=key,
                   figures=("model_fsc.png", "residue_scores.png", "ramachandran.png"), holds=("model",))
