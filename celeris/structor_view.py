# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""What a Structor job has found so far, written stage by stage for its page (web/structorview.js): the map and the
detector's C-alpha probability as downsampled volumes (slices on the page), the called C-alpha peaks as a point cloud,
the linker's candidate edges and the chains traced as lines, a histogram of the peaks' scores and facts per stage.

Everything is in the job folder, structor_view/: view.json (a few kB, written at each change and read by the page's
poll) and, next to it, deflate-compressed binary files the page fetches only when their revision in view.json changed:
map.u8z / prob.u8z (uint8 volumes, z y x, at most MAX_SIDE voxels a side: the map in grey levels between its 0.5 and
99.8 percentile, the probability x 255 of the detector's tiles pooled by their maximum), cloud.f32z (N x 3 float32 A,
x y z of the map's frame, then N uint8 scores x 255), graph.f32z (E x 6 float32 end points, then E uint8 probabilities),
chains.f32z (uint32 P, uint32 starts P + 1, float32 M x 3). The writers never raise into the job: the first failure is
logged, the view stops, the job goes on."""
from __future__ import annotations

import os
import threading
import time
import zlib

import numpy as np

from . import pathmap

VIEW_DIR = "structor_view"
VIEW_FILE = "view.json"
MAX_SIDE = 128              # voxels of a preview volume along its longest side (2 MB a volume before compression)
MAX_POINTS = 60_000         # called peaks kept in the cloud (the highest scores; n_total says how many there were)
MAX_EDGES = 120_000         # candidate edges kept (the highest probabilities)
TICK_S = 4.0                # the detector's preview volume is written at most this often while it runs
COVER_A = 4.0               # a map voxel counts as covered within this distance of a traced C-alpha
COVER_SIGMA = 1.0           # map voxels above this many standard deviations of the preview volume
STAGE_ORDER = ("load", "detect", "trace", "backbone", "refine", "side_chains", "refine2", "extras", "report")

_active: "StageView | None" = None


def active() -> "StageView | None":
    return _active


def start(job, log=print) -> "StageView":
    """The view of `job` (run_into): made, set active and listening to progress.stage."""
    global _active
    from . import progress
    v = StageView(job, log)
    _active = v
    v._unlisten = progress.on_stage(v.stage)
    return v


def finish(failed: bool = False):
    global _active
    v, _active = _active, None
    if v is not None:
        v.end(failed)


def _safe(fn):
    def wrapper(self, *a, **k):
        if self.broken:
            return None
        try:
            with self.lock:
                return fn(self, *a, **k)
        except Exception as e:                      # noqa: BLE001 - the job goes on without its view
            self.broken = True
            self.log(f"[structor] the live view stopped: {type(e).__name__}: {e}")
            return None
    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = fn.__doc__
    return wrapper


def _u8z(a: np.ndarray) -> bytes:
    return zlib.compress(np.ascontiguousarray(a, np.uint8).tobytes(), 3)


def pool(a, shape, mode: str = "avg") -> np.ndarray:
    """A 3D array pooled to `shape` (mean or max over the voxels each output voxel covers)."""
    import torch
    import torch.nn.functional as F
    t = torch.from_numpy(np.ascontiguousarray(a, np.float32))[None, None]
    shape = tuple(int(x) for x in shape)
    if tuple(t.shape[2:]) == shape:
        return t[0, 0].numpy()
    f = F.adaptive_max_pool3d if mode == "max" else F.adaptive_avg_pool3d
    return f(t, shape)[0, 0].numpy()


def view_shape(shape) -> tuple:
    """The preview volume's shape for a map of `shape` (z, y, x): scaled down so the longest side is MAX_SIDE."""
    f = min(1.0, MAX_SIDE / max(shape))
    return tuple(max(1, int(round(n * f))) for n in shape)


def grey(v: np.ndarray) -> np.ndarray:
    """uint8 grey levels of a volume: its 0.5 and 99.8 percentiles to 0 and 255."""
    lo, hi = np.percentile(v, [0.5, 99.8])
    if not hi > lo:
        hi = lo + 1.0
    return np.clip((v - lo) / (hi - lo) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def histogram(score, lo: float, bins: int = 20) -> dict:
    """The peaks' detector scores in `bins` equal bins from lo to 1."""
    s = np.asarray(score, float)
    lo = float(min(max(lo, 0.0), 0.99))
    edges = np.linspace(lo, 1.0, bins + 1)
    counts, _ = np.histogram(np.clip(s, lo, 1.0), edges)
    return dict(edges=[round(float(x), 4) for x in edges], counts=[int(x) for x in counts])


def cloud_arrays(ca, score, limit: int = MAX_POINTS):
    """(xyz float32 (n, 3) A, score uint8 (n,), n_total) of the `limit` highest-scoring peaks."""
    ca = np.asarray(ca, np.float32).reshape(-1, 3)
    s = np.asarray(score, np.float32)
    keep = np.argsort(-s, kind="stable")[:limit] if len(s) > limit else np.arange(len(s))
    return ca[keep], np.clip(np.rint(s[keep] * 255.0), 0, 255).astype(np.uint8), int(len(s))


def edge_arrays(pos, e, p, limit: int = MAX_EDGES):
    """Undirected candidate edges (end points float32 (n, 6), probability uint8 (n,), n_total): a pair linked in
    both directions once, at the larger probability; the `limit` most probable."""
    e = np.asarray(e, np.int64).reshape(-1, 2)
    p = np.asarray(p, np.float64)
    if not len(e):
        return np.zeros((0, 6), np.float32), np.zeros(0, np.uint8), 0
    a, b = e.min(1), e.max(1)
    key = a * (int(e.max()) + 1) + b
    order = np.lexsort((-p, key))
    first = np.concatenate([[True], key[order][1:] != key[order][:-1]])
    u = order[first]
    a, b, p = a[u], b[u], np.clip(p[u], 0.0, 1.0)
    n = len(u)
    if n > limit:
        k = np.argsort(-p, kind="stable")[:limit]
        a, b, p = a[k], b[k], p[k]
    pos = np.asarray(pos, np.float32)
    return np.concatenate([pos[a], pos[b]], 1), np.clip(np.rint(p * 255.0), 0, 255).astype(np.uint8), int(n)


def stage2_edges(r: dict, ix):
    """Stage 2's edges between the kept nodes `ix` (indices into r's nodes): (positions of ix, edge pairs into ix, the
    probability exp(ls + lp of the reverse edge) - structor_stage2.links' cost)."""
    ix = np.asarray(ix, np.int64)
    N = len(r["pos"])
    loc = -np.ones(N, np.int64)
    loc[ix] = np.arange(len(ix))
    key = r["src"].astype(np.int64) * N + r["dst"]
    rev = np.searchsorted(key, r["dst"].astype(np.int64) * N + r["src"])
    ok = (loc[r["src"]] >= 0) & (loc[r["dst"]] >= 0)
    p = np.exp(np.asarray(r["ls"], np.float64) + np.asarray(r["lp"], np.float64)[np.minimum(rev, len(key) - 1)])
    return r["pos"][ix], np.stack([loc[r["src"][ok]], loc[r["dst"][ok]]], 1), p[ok]


def covered_share(dense: np.ndarray, ca, vox_a, a: float = COVER_A) -> float | None:
    """The share of the preview volume's voxels above COVER_SIGMA standard deviations (of the whole volume) that lie
    within `a` A of one of the C-alphas `ca` (A, x y z, voxel 0 of the map at 0); None without dense voxels or C-alphas."""
    from scipy.ndimage import distance_transform_edt
    ca = np.asarray(ca, float).reshape(-1, 3)
    m = dense > float(dense.mean()) + COVER_SIGMA * float(dense.std())
    if not len(ca) or not m.any():
        return None
    sz = np.asarray(vox_a, float)                       # A per voxel, z y x
    ix = np.floor(ca[:, ::-1] / sz).astype(np.int64)
    ix = np.clip(ix, 0, np.asarray(dense.shape) - 1)
    mark = np.ones(dense.shape, bool)
    mark[tuple(ix.T)] = False
    d = distance_transform_edt(mark, sampling=sz)
    return float(((d <= a) & m).sum() / m.sum())


def _num(d: dict, key: str, fmt_: str):
    v = d.get(key)
    return None if v is None else format(v, fmt_)


def refine_rows(summ: dict) -> list:
    """The numbers of a refinement's summary (modelrefine.refine_model: its `final` geometry at the last blur level)."""
    f = summ.get("final") or {}
    rows = [("Residues", fmt(summ["residues"])) if summ.get("residues") is not None else None,
            ("Bond RMSD", _num(f, "bond_rmsd", ".4f")), ("Angle RMSD", _num(f, "angle_rmsd", ".2f")),
            ("Ramachandran outliers", None if f.get("rama_outliers_pct") is None else f"{f['rama_outliers_pct']:.2f} %"),
            ("Rotamer outliers", None if f.get("rotamer_outliers_pct") is None else f"{f['rotamer_outliers_pct']:.2f} %"),
            ("Map weight", _num(summ, "map_weight", "g")), ("Time", None if summ.get("seconds") is None else span(summ["seconds"]))]
    return [(a, b) for a, b in [r for r in rows if r] if b is not None]


def side_chain_rows(summ: dict) -> list:
    """The numbers of sidechains.build_side_chains' summary."""
    keys = [("candidates", "Truncated residues"), ("buildable", "Buildable"), ("built", "Side chains built"),
            ("kept_truncated", "Left truncated"), ("not_buildable", "Not buildable")]
    rows = [(lab, fmt(summ[k])) for k, lab in keys if summ.get(k) is not None]
    if summ.get("seconds") is not None:
        rows.append(("Time", span(summ["seconds"])))
    return rows


def extras_rows(summ: dict) -> list:
    """Glycans and waters (structor_extras' summary keys)."""
    keys = [("sequons", "N-X-S/T sites"), ("glycans_built", "Sugars built"), ("waters_placed", "Waters placed")]
    return [(lab, fmt(summ[k])) for k, lab in keys if summ.get(k) is not None]


def report_rows(summ: dict) -> list:
    """The model-vs-map report's numbers (modelval.report's summary keys of the job)."""
    def g(k, f):
        return None if summ.get(k) is None else format(summ[k], f)
    rows = [("CC_mask", g("cc_mask", ".3f")), ("Map-model FSC 0.5 (masked)", None if summ.get("map_model_masked_0.5_a") is None else f"{summ['map_model_masked_0.5_a']:.2f} A"),
            ("Mean Q-score", g("q_mean", ".3f")), ("Ramachandran outliers", None if summ.get("rama_outliers_pct") is None else f"{summ['rama_outliers_pct']:.2f} %"),
            ("Rotamer outliers", None if summ.get("rotamer_outliers_pct") is None else f"{summ['rotamer_outliers_pct']:.2f} %"),
            ("Clashscore", g("clashscore", ".1f"))]
    return [(a, b) for a, b in rows if b is not None]


def fmt(n) -> str:
    return f"{int(n):,}"


def span(s: float) -> str:
    s = float(s)
    return f"{s:.1f} s" if s < 90 else f"{s / 60:.1f} min"


class StageView:
    """The writer: one per running job (start / active / finish). Public methods are called from structor.py's
    stages; each is safe (a failure stops the view, never the job)."""

    def __init__(self, job, log=print):
        self.job, self.log = job, log
        self.dir = os.path.dirname(job.file(VIEW_DIR, VIEW_FILE))
        self.lock = threading.RLock()
        self.broken = False
        self._unlisten = None
        self.t0 = time.time()
        self.revs = {}
        self.mute = False                           # the hand test's linker pass is not the job's graph
        self._base = int(self.t0) % 10_000_000 * 1000   # (revisions of a run are not those of an earlier run in the folder)
        self.passes: dict = {}                      # tag -> what a detector pass made (kept to show the hand chosen)
        self.shown = None                           # the tag whose map / probability / cloud are written now
        self._last_tick = 0.0
        self.d = dict(version=1, job=job.name, started=self.t0, updated=self.t0, running=True, failed=False,
                      stages=[], current=None, activity="", map=None, device="", slices=None, cloud=None, hist=None,
                      graph=None, chains=None, facts={}, counts=[])
        self._labels: dict = {}
        try:
            self._flush()
        except Exception as e:                      # noqa: BLE001 - no view, the job goes on
            self.broken = True
            self.log(f"[structor] the live view could not start: {type(e).__name__}: {e}")

    # --------------------------------------------------------------------------------------------- files
    def _put(self, name: str, data: bytes):
        p = os.path.join(self.dir, name)
        tmp = f"{p}.tmp{os.getpid()}"
        with open(tmp, "wb") as f:
            f.write(data)
        pathmap.replace(tmp, p)

    def _rev(self, key: str) -> int:
        self.revs[key] = self.revs.get(key, 0) + 1
        return self._base + self.revs[key]

    def _flush(self):
        import json
        self.d["updated"] = round(time.time(), 2)
        p = os.path.join(self.dir, VIEW_FILE)
        tmp = f"{p}.tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.d, f, separators=(",", ":"))
        pathmap.replace(tmp, p)

    def _facts(self, key: str, rows: list):
        self.d["facts"][key] = [[str(a), str(b)] for a, b in rows]

    # --------------------------------------------------------------------------------------------- stages
    @_safe
    def declare(self, items):
        """The job's stages [(key, label, ...)] as waiting."""
        self._labels = {x[0]: x[1] for x in items}
        self.d["stages"] = [dict(key=x[0], label=x[1], state="waiting", seconds=None, started=None) for x in items]
        self._flush()

    def stage(self, key: str):
        """progress.stage's listener: the stage before is done, `key` is running."""
        if self.broken:
            return
        try:
            with self.lock:
                now = time.time()
                for s in self.d["stages"]:
                    if s["state"] == "running":
                        s["state"], s["seconds"] = "done", round(now - s["started"], 2)
                for s in self.d["stages"]:
                    if s["key"] == key:
                        s["state"], s["started"] = "running", now
                self.d["current"] = key
                self.d["activity"] = ""
                self._flush()
        except Exception as e:                      # noqa: BLE001
            self.broken = True
            self.log(f"[structor] the live view stopped: {type(e).__name__}: {e}")

    def note(self, text: str):
        """What the stage is doing now (a line under its name)."""
        if self.broken:
            return
        try:
            with self.lock:
                self.d["activity"] = str(text)
                self._flush()
        except Exception:                           # noqa: BLE001
            self.broken = True

    def end(self, failed: bool = False):
        """The job ended (also after a failure of the view: the listener goes, the last state is written if it can be)."""
        if self._unlisten:
            self._unlisten()
            self._unlisten = None
        try:
            with self.lock:
                self._end(failed)
        except Exception:                           # noqa: BLE001
            pass

    def _end(self, failed: bool):
        now = time.time()
        for s in self.d["stages"]:
            if s["state"] == "running":
                s["state"], s["seconds"] = ("failed" if failed else "done"), round(now - s["started"], 2)
            elif s["state"] == "waiting":
                s["state"] = "not run"
        self.d.update(running=False, failed=bool(failed), current=None, activity="", seconds=round(now - self.t0, 1))
        self._flush()

    # --------------------------------------------------------------------------------------------- the map
    @_safe
    def frame(self, vol, apix: float, origin, res: float, mode: str, device="", seqs: dict | None = None):
        """The map the job reads (load stage). device: a name, or the torch device (named here)."""
        if not isinstance(device, str):
            from . import gpu
            device = gpu.name(0) if gpu.is_gpu(device) else "CPU"
        sh = tuple(int(x) for x in np.asarray(vol).shape)
        vs = view_shape(sh)
        self.vs = vs
        self.apix = float(apix)
        self.vox_a = [round(apix * n / m, 4) for n, m in zip(sh, vs)]
        self.d["map"] = dict(shape=list(sh), view=list(vs), apix=round(float(apix), 5), vox_a=self.vox_a, res=float(res),
                             origin=[round(float(x), 2) for x in origin], hand="as given", mode=mode)
        self.d["device"] = device
        self._facts("load", [("Map", f"{sh[2]} x {sh[1]} x {sh[0]} voxels at {apix:.3f} A ({sh[2] * apix:.0f} A box)"),
                             ("Resolution", f"{res:g} A"), ("Mode", mode),
                             ("Preview", f"{vs[2]} x {vs[1]} x {vs[0]} voxels, {self.vox_a[2]:.1f} A each"),
                             ("Device", device or "CPU")])
        self._flush()

    def _searched(self, tag: str) -> str:
        """Which map a detector pass read: its tag (the hand test's passes), else the hand already settled (the
        setting or a start model's: one pass, on the mirror image when the build is in it)."""
        return tag or ("mirrored" if (self.d.get("map") or {}).get("hand") == "mirrored" else "as given")

    def _map_u8(self, vol):
        v = pool(vol, self.vs, "avg")
        self.dense = v
        return grey(v)

    @_safe
    def detect_begin(self, tag: str, vol, sp):
        """A detector pass starts on `vol` (the map in the hand of this pass)."""
        if not hasattr(self, "vs"):                 # (no frame(): a test)
            self.frame(vol, float(sp[0]), (0, 0, 0), 0.0, "")
        self.shown = tag
        g = self._map_u8(vol)
        self._put("map.u8z", _u8z(g))
        self._put("prob.u8z", _u8z(np.zeros(self.vs, np.uint8)))        # (the pass before's probability is not this map's)
        self.d["slices"] = dict(map_rev=self._rev("map"), prob_rev=self._rev("prob"), searched=self._searched(tag),
                                tiles=[0, 0], partial=True)
        self.d["activity"] = "detector: starting"
        self._flush()

    @_safe
    def detect_tick(self, tiles, i: int, n: int, force: bool = False):
        """The detector finished tile i of n; the probability volume is written at most every TICK_S seconds."""
        s = self.d["slices"] or {}
        s["tiles"] = [int(i), int(n)]
        self.d["activity"] = f"detector: tile {int(i):,} of {int(n):,}"
        now = time.time()
        if not force and now - self._last_tick < TICK_S:
            return                                  # (written at most every TICK_S: one write and one page update)
        self._last_tick = now
        sh = tiles.shp
        p = tiles.prob[:sh[0], :sh[1], :sh[2]]
        self._put("prob.u8z", _u8z(np.clip(np.ceil(pool(p, self.vs, "max") * 255.0), 0, 255)))
        s["prob_rev"] = self._rev("prob")
        self.d["slices"] = s
        self._flush()

    @_safe
    def detected(self, tag: str, c: dict, tiles, thr: float, det_cut: float | None, seconds: float, info: dict | None):
        """A detector pass is done: the candidates `c` (structor_nets.candidates), its probability volume."""
        sh = tiles.shp if tiles is not None else None
        if tiles is not None:
            p = tiles.prob[:sh[0], :sh[1], :sh[2]]
            prob = np.clip(np.ceil(pool(p, self.vs, "max") * 255.0), 0, 255).astype(np.uint8)
        else:
            prob = None
        xyz, sc, total = cloud_arrays(c["ca"], c["score"])
        h = histogram(c["score"], thr)
        self.passes[tag] = dict(prob=prob, xyz=xyz, sc=sc, total=total, hist=h, thr=thr, det_cut=det_cut, seconds=seconds,
                                info=dict(info or {}), score=np.asarray(c["score"], np.float32), map=self.dense)
        self._publish(tag)

    def _publish(self, tag: str):
        P = self.passes[tag]
        self.shown = tag
        if P["prob"] is not None:
            self._put("prob.u8z", _u8z(P["prob"]))
        self._put("map.u8z", _u8z(grey(P["map"])))
        self.dense = P["map"]
        self.d["slices"] = dict(map_rev=self._rev("map"), prob_rev=self._rev("prob"), searched=self._searched(tag),
                                tiles=(self.d["slices"] or {}).get("tiles", [0, 0]), partial=False)
        self._put("cloud.f32z", zlib.compress(P["xyz"].tobytes() + P["sc"].tobytes(), 3))
        self.d["cloud"] = dict(rev=self._rev("cloud"), n=int(len(P["sc"])), n_total=P["total"], thr=P["thr"],
                               det_cut=P["det_cut"])
        self.d["hist"] = P["hist"]
        s = P["score"]
        cuts = sorted({round(float(x), 3) for x in (P["thr"], P["det_cut"], 0.5, 0.9) if x is not None and x >= P["thr"]})
        self.d["counts"] = [[f"score >= {x:g}", int((s >= x).sum())] for x in cuts]
        rows = [("C-alpha candidates", fmt(P["total"])), *[(a, fmt(b)) for a, b in self.d["counts"]]]
        inf = P["info"]
        if inf.get("tiles"):
            rows.append(("Detector tiles run", f"{fmt(inf['tiles'] - inf.get('tiles_skipped', 0))} of {fmt(inf['tiles'])}"))
        if P["total"] > len(P["sc"]):
            rows.append(("Peaks drawn", f"the {fmt(len(P['sc']))} highest of {fmt(P['total'])}"))
        rows.append(("Time", span(P["seconds"])))
        if tag or self._searched(tag) == "mirrored":
            rows.insert(0, ("Map searched", self._searched(tag)))
        self._facts("detect", rows)
        self._flush()

    @_safe
    def hand(self, hc: dict):
        """The hand chosen: the view shows that pass (when a pass of that hand was made)."""
        h = hc.get("hand", "as given")
        self.d["map"]["hand"] = h
        self.d["map"]["hand_why"] = hc.get("why", "")
        tag = "mirrored" if h == "mirrored" else "as given"
        if tag in self.passes and tag != self.shown:
            self._publish(tag)
        rows = self.d["facts"].get("detect", [])
        rows = [r for r in rows if r[0] != "Hand"] + [["Hand", f"{h} ({hc.get('why', '')})"]]
        self.d["facts"]["detect"] = rows
        self._flush()

    # --------------------------------------------------------------------------------------------- the graph
    @_safe
    def edges(self, pos, e, p, n_nodes: int):
        """The linker's candidate edges between its `n_nodes` nodes (pos: A; e: pairs; p: probability of each)."""
        if self.mute:
            return
        pts, pr, total = edge_arrays(pos, e, p)
        self._put("graph.f32z", zlib.compress(pts.tobytes() + pr.tobytes(), 3))
        pr_all = np.asarray(p, float)
        self.d["graph"] = dict(rev=self._rev("graph"), n=int(len(pr)), n_total=int(total), nodes=int(n_nodes))
        rows = [("Linker nodes", fmt(n_nodes)), ("Candidate links", fmt(total)),
                ("Links at probability >= 0.5", fmt(int((pr_all >= 0.5).sum()))),
                ("Links at probability >= 0.9", fmt(int((pr_all >= 0.9).sum())))]
        if total > len(pr):
            rows.append(("Links drawn", f"the {fmt(len(pr))} most probable"))
        self._facts("trace", rows)
        self._flush()

    @_safe
    def edges2(self, r: dict, ix):
        """Stage 2's candidate edges between the kept nodes ix of its result r."""
        if "src" in r:
            pts, e, p = stage2_edges(r, ix)
            self.edges(pts, e, p, len(ix))

    @_safe
    def traced(self, pieces, pos, chains, dropped, stats: dict, seqs: dict | None):
        """The chains traced (pieces: index lists into pos; chains: a chain id per index), the fragments pruned, the
        numbers of trace_map."""
        polys = [np.asarray(p, int) for p in list(pieces) + list(dropped)]
        starts = np.concatenate([[0], np.cumsum([len(p) for p in polys])]).astype(np.uint32)
        xyz = (np.concatenate([np.asarray(pos)[p] for p in polys]).astype(np.float32) if polys
               else np.zeros((0, 3), np.float32))
        self._put("chains.f32z", zlib.compress(np.uint32(len(polys)).tobytes() + starts.tobytes() + xyz.tobytes(), 3))
        ids = [str(chains[p[0]]) for p in polys[:len(pieces)]] + ["" for _ in dropped]
        lens = [len(p) for p in polys[:len(pieces)]]
        self.d["chains"] = dict(rev=self._rev("chains"), pieces=len(pieces), pruned=len(dropped), ids=ids,
                                residues=int(sum(lens)), longest=int(max(lens)) if lens else 0)
        cov = covered_share(self.dense, xyz[:int(starts[len(pieces)])], self.vox_a) if hasattr(self, "dense") else None
        rows = [r for r in self.d["facts"].get("trace", []) if r[0].startswith(("Linker", "Candidate", "Links"))]
        rows += [["Fragments", f"{fmt(stats['fragments'])} linked, {fmt(stats['fragments_kept'])} kept, "
                               f"{fmt(stats['fragments_pruned'])} pruned ({fmt(stats['residues_pruned'])} residues)"],
                 ["Chains", fmt(stats["chains"])], ["Residues traced", fmt(stats["residues"])],
                 ["Longest fragment", f"{fmt(self.d['chains']['longest'])} residues"]]
        if cov is not None:
            rows.append(["Dense map covered", f"{100 * cov:.1f} % of the preview voxels above {COVER_SIGMA:g} SD lie "
                                              f"within {COVER_A:g} A of a traced C-alpha"])
        if seqs:
            tot = sum(len(q) for q in seqs.values())
            rows.append(["Sequence register", f"{fmt(stats['residues_placed'])} residues placed in the sample's "
                                              f"sequences ({fmt(tot)} residues in one copy of each); copies found "
                                              + (", ".join(f"{k} {v}" for k, v in stats["copies_found"].items()) or "none")])
        else:
            rows.append(["Sequence register", "none: sequence-free, residue names are guesses"
                         if stats.get("residues_guessed") else "none: sequence-free, poly-Ala"])
        rows.append(["Linking and register time", span(sum(stats["seconds"].get(k, 0.0) for k in ("link", "register")))])
        self._facts("trace", rows)
        self._flush()

    @_safe
    def model(self, key: str, m, extra: str = ""):
        """A stage's model (modelval.Model in the map's frame) is written: its numbers; the refined one's coverage."""
        nm = np.char.strip(np.asarray(m.name).astype(str))
        ca = np.asarray(m.xyz)[nm == "CA"]
        res = len(set(zip(np.asarray(m.chain).astype(str).tolist(), np.asarray(m.resseq).astype(str).tolist())))
        rows = [("Atoms", fmt(len(m))), ("Residues", fmt(res)),
                ("Chains", fmt(len(np.unique(np.asarray(m.chain).astype(str)))) if len(m) else "0")]
        if key in ("built", "refined") and hasattr(self, "dense"):
            cov = covered_share(self.dense, ca, self.vox_a)
            if cov is not None:
                rows.append(("Dense map covered", f"{100 * cov:.1f} % within {COVER_A:g} A of a C-alpha"))
        stage = {"built": "backbone", "refined": "report"}.get(key)
        if stage:
            self._facts(stage, rows)
        self._flush()

    @_safe
    def facts_of(self, key: str, kind: str, summary: dict, merge: bool = True, extra=()):
        """A stage's facts from a summary (kind: refine, side_chain, extras, report), built here so a surprise in the
        summary stops the view and not the job."""
        rows = list(globals()[f"{kind}_rows"](summary)) + list(extra)
        if kind == "extras" and not rows:
            rows = [("Built", "no glycans or waters")]
        have = {a for a, _ in rows}
        if merge:
            rows = [r for r in self.d["facts"].get(key, []) if r[0] not in have] + [list(r) for r in rows]
        self._facts(key, rows)
        self._flush()

    @_safe
    def stage_facts(self, key: str, rows: list, merge: bool = False):
        """Facts of a stage given by the caller (a refinement's numbers, side chains); merge: added to what the stage
        has (a label already there is replaced)."""
        if merge:
            have = {a for a, _ in rows}
            rows = [r for r in self.d["facts"].get(key, []) if r[0] not in have] + [list(r) for r in rows]
        self._facts(key, rows)
        self._flush()
