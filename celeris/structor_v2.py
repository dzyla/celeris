# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.


"""Experimental C-alpha tracing without sequence. Run python -m celeris.structor_v2 MAP OUT.cif.

The original Structor job does not import this module. Positions are xyz in Angstroms,
relative to the first voxel until the mmCIF is written. Residue names are placeholders.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn

from . import maputil, modelval, structor, structor_nets
from . import structor_stage2 as stage
from . import structor_trace as trace

PATH_FORMAT = 1
PATH_THRESHOLD = 0.25
POINT_KEEP = 0.85


def triples(r, ix):
    """Enumerate short physical paths once, capped at six neighbouring candidates per centre."""
    if len(ix) < 3:
        return np.empty((0, 3), int)
    pos = r["pos"][ix]
    d, j = cKDTree(pos).query(pos, k=7, distance_upper_bound=trace.LINK_MAX)
    # Skip self and candidates too close to be bonded.
    a, b = np.triu_indices(6, k=1)
    row, pair = np.where((d[:, a + 1] >= trace.LINK_MIN) & np.isfinite(d[:, b + 1]))
    left, right = j[row, a[pair] + 1], j[row, b[pair] + 1]
    valid = np.linalg.norm(pos[left] - pos[right], axis=1) >= 4.5
    return ix[np.column_stack((left, row, right))[valid]]


def features(r, tri):
    """One descriptor per orientation. Pair probabilities include both W2 directions."""
    pos, n, c = (r[k] for k in ("pos", "n", "c"))
    count = len(pos)
    key = r["src"] * np.int64(count) + r["dst"]

    def logs(i, j):
        k = i * np.int64(count) + j
        loc = np.searchsorted(key, k)
        hit = np.flatnonzero(loc < len(key))
        hit = hit[key[loc[hit]] == k[hit]]
        result = np.full((len(i), 2), -12.0, np.float32)
        for col, name in enumerate(("ls", "lp")):
            result[hit, col] = r[name][loc[hit]]
        return np.clip(result, -12.0, 0.0) / 4.0

    def distance(x, y):
        return np.linalg.norm(x - y, axis=1)

    def bond(i, j):
        return np.column_stack(
            [
                distance(pos[i], pos[j]) - 3.8,
                distance(c[i], n[j]) - 1.33,
                distance(n[i], c[j]) - 1.33,
                logs(i, j),
                logs(j, i),
            ]
        )

    def oriented(i, j, k):
        ids = np.column_stack([i, j, k])
        p = np.clip(r["aa"][ids], 1e-7, 1.0)
        entropy = -(p * np.log(p)).sum(2)
        return np.column_stack(
            [r["keep"][ids], entropy, distance(pos[i], pos[k]) - 6.0, bond(i, j), bond(j, k)]
        )

    return torch.from_numpy(np.stack((oriented(*tri.T), oriented(*tri.T[::-1])), 1).astype(np.float32))


class PathNet(nn.Module):
    """Score a path jointly and choose its orientation. Reversing the input swaps the directional logits."""

    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(21, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1)
        )

    def forward(self, x):
        scores = self.score(x).squeeze(-1)
        return torch.cat([torch.zeros_like(scores[:, :1]), scores], 1)


def recover(pos, original, tri, probs, threshold, extend=False):
    """Greedily add disjoint paths. Optional extensions must agree on a directed terminal bond."""
    if not 0 < threshold <= 1:
        raise ValueError("path threshold must be in (0, 1]")
    out = [list(f) for f in original]
    if not len(tri):
        return out
    # Occupied sites also exclude distinct alternative peaks closer than a physical C-alpha pair.
    owner = np.full(len(pos), -1, int)
    tree = cKDTree(pos)
    for i, f in enumerate(out):
        owner[f] = i
    proposed = np.flatnonzero(1 - probs[:, 0] >= threshold)
    for m in proposed[np.argsort(probs[proposed, 0], kind="stable")]:
        path = tri[m, ::-1] if probs[m, 2] > probs[m, 1] else tri[m]
        new = path[owner[path] < 0]
        if len(new) != 3 and not (extend and len(new) == 1):
            continue
        if any((owner[js] >= 0).any() for js in tree.query_ball_point(pos[new], trace.LINK_MIN - 1e-5)):
            continue
        if len(new) == 3:
            owner[path] = len(out)
            out.append(path.tolist())
        else:
            i = owner[path[1]]
            if i < 0:
                continue
            limit = len(original[i]) + 4 if i < len(original) else 7
            if len(out[i]) >= limit:
                continue
            if out[i][-2:] == path[:2].tolist():
                out[i].append(int(path[2]))
            elif out[i][:2] == path[1:].tolist():
                out[i].insert(0, int(path[0]))
            else:
                continue
            owner[new] = i
    return out


def w2_paths(r, cut=0.04, u=0.75):
    """Sequence-free W2 after minimum-length pruning, before geometry checks."""
    ix = r["order"][r["keep"][r["order"]] >= cut]
    if len(ix) < 3:
        return []
    return [ix[f].tolist() for f in trace.fragments(stage.links(r, ix, u)) if len(f) >= 3]


def strict_paths(r, paths):
    for path in paths:
        dist = np.linalg.norm(np.diff(r["pos"][path], axis=0), axis=1)
        breaks = np.flatnonzero((dist < trace.LINK_MIN) | (dist > trace.LINK_MAX)) + 1
        yield from (p.tolist() for p in np.split(path, breaks) if len(p) >= 3)


def decode(
    r, cut=0.04, u=0.75, model=None, threshold=PATH_THRESHOLD, strict=False, resolution=None, extend=False
):
    paths = w2_paths(r, cut, u)
    if strict:
        paths = list(strict_paths(r, paths))
    if model is None or resolution is None or not 5.0 <= resolution <= 8.0:
        return paths
    ix = r["order"][r["keep"][r["order"]] >= cut]
    unused = np.ones(len(r["pos"]), bool)
    for path in paths:
        unused[path] = False
    tri = triples(r, ix if extend else ix[unused[ix]])
    if extend:
        tri = tri[unused[tri].any(axis=1)]
    return score_paths(r, paths, tri, model, threshold, extend)


def score_paths(r, paths, tri, model, threshold, extend):
    if not len(tri):
        return paths
    with torch.no_grad():
        dev = next(model.parameters()).device
        probs = torch.cat([model(x.to(dev)).softmax(1).cpu() for x in features(r, tri).split(32768)])
    return recover(r["pos"], paths, tri, probs.numpy(), threshold, extend)


def combine(
    primary, secondary, resolution=None, model=None, threshold=PATH_THRESHOLD, extend=False, strict=False
):
    """Preserve W2, take non-overlapping companion segments, then recover paths on unused W2 sites.

    Both graphs must describe the same map in the same frame and use W2 link settings. The
    returned arrays are for C-alpha export only. Graph edges never cross between networks.
    """
    original = decode(primary, strict=strict)
    if resolution is None or not 5 <= resolution <= 8:
        return primary, original
    result = {k: np.concatenate([primary[k], secondary[k]]) for k in ("pos", "keep")}
    n = len(primary["pos"])
    xyz = result["pos"]

    def available(points):
        used = [i for f in original for i in f]
        if not used:
            return np.ones(len(points), bool)
        return cKDTree(xyz[used]).query(points)[0] >= trace.LINK_MIN

    free = available(secondary["pos"])
    for fragment in decode(secondary, strict=strict):
        # Preserve breaks. Deleting an overlapping position cannot create a new bond.
        start = 0
        for end in [*np.flatnonzero(~free[fragment]), len(fragment)]:
            if end - start >= 3:
                original.append([i + n for i in fragment[start:end]])
            start = end + 1
    if model is not None:
        ix = primary["order"]
        ix = ix[(primary["keep"][ix] >= 0.04) & available(primary["pos"][ix])]
        original += score_paths(primary, [], triples(primary, ix), model, threshold, extend)
    return result, original


def _retained(graph):
    order = graph["order"]
    return order[graph["keep"][order] >= 0.04]


def _ranked_points(xyz, confidence, occupied):
    if len(occupied):
        free = cKDTree(occupied).query(xyz)[0] >= trace.LINK_MIN
        xyz, confidence = xyz[free], confidence[free]
    ix = structor_nets.nms_merge(xyz, confidence, trace.LINK_MIN) if len(xyz) else np.zeros(0, int)
    return {"pos": xyz[ix], "keep": confidence[ix]}


def agreed_sites(primary, secondary, occupied):
    """Unbonded hypotheses at mutual nearest peaks agreeing within 1.5 Å, away from accepted traces."""
    i, j = _retained(primary), _retained(secondary)
    if not len(i) or not len(j):
        return {"pos": np.empty((0, 3)), "keep": np.empty(0)}
    a, b = primary["pos"][i], secondary["pos"][j]
    dist, nearest = cKDTree(b).query(a)
    reverse = cKDTree(a).query(b)[1]
    same = (dist <= 1.5) & (reverse[nearest] == np.arange(len(a)))
    xyz = 0.5 * (a[same] + b[nearest[same]])
    confidence = np.sqrt(primary["keep"][i[same]] * secondary["keep"][j[nearest[same]]])
    return _ranked_points(xyz, confidence, occupied)


def point_sites(primary, secondary, occupied, source):
    """Use the agreement count as the budget for the single-network control."""
    shared = agreed_sites(primary, secondary, occupied)
    if source == "agreement":
        return shared
    if source != "companion":
        raise ValueError("invalid point source")

    def ranked(graph):
        idx = _retained(graph)
        return _ranked_points(graph["pos"][idx], graph["keep"][idx], occupied)

    b = ranked(secondary)
    k = min(len(shared["pos"]), len(ranked(primary)["pos"]), len(b["pos"]))
    return {key: values[:k] for key, values in b.items()}


def ca_trace(r, paths, residue="ALA", origin=(0.0, 0.0, 0.0), chain_offset=0):
    if residue not in ("ALA", "GLY"):
        raise ValueError("choose ALA or GLY as a C-alpha placeholder")
    n = len(r["pos"])
    chains, numbers = np.full(n, "", object), np.zeros(n, int)
    for i, f in enumerate(paths):
        chains[f] = trace.chain_label(i + chain_offset)
        numbers[f] = np.arange(1, len(f) + 1)
    return trace.ca_model(
        paths,
        r["pos"] + np.asarray(origin),
        np.full(n, residue, object),
        chains,
        numbers,
        b=100 * r["keep"],
    )


def load_paths(path, dev):
    from .safeload import torch_load

    ck = torch_load(str(path), map_location="cpu")
    if ck.get("path_format") != PATH_FORMAT:
        raise ValueError("unsupported Structor path checkpoint")
    model = PathNet()
    model.load_state_dict(ck["state"])
    return model.to(dev).eval()


def predict_graph(weights, vol, sp, dev, cpu_graph=False, *, return_cloud=False):
    """Keep tiled detection on the chosen device. Never move a shared cached model in place."""
    cfg = weights.settings
    cand = structor_nets.candidates(vol, sp, weights.detector, cfg["thr"], dev, cfg["halo"])
    if cpu_graph and str(dev) != "cpu":
        weights = structor.load_weights(weights.path, dev="cpu")
        dev = "cpu"
    graph = stage.infer(weights.stage2, cand, dev, vol=vol, sp=sp)
    return (graph, cand) if return_cloud else graph


def main(argv=None):
    from . import gpu

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("map")
    ap.add_argument("out", type=Path)
    ap.add_argument("--device", default=None)
    ap.add_argument(
        "--cpu-graph",
        action="store_true",
        help="use host RAM for resampling and graph inference on large maps, retaining GPU detection",
    )
    ap.add_argument("--weights", default="", help="packed Structor stage-two weights (default W2)")
    models = ap.add_mutually_exclusive_group()
    models.add_argument(
        "--v2", action="store_const", dest="lowres_model",
        const=str(Path(__file__).parent / "structor_data" / "structor-v2-ca.pt"),
        help="use the included experimental C-alpha model at 5–8 Å. Requires --resolution",
    )
    models.add_argument(
        "--lowres-model",
        help="experimental C-alpha model with built-in scorer for 5–8 Å. Requires --resolution",
    )
    ap.add_argument(
        "--sharp-consensus",
        action="store_true",
        help="also run --v2 or --lowres-model at 2–4.5 Å to average agreeing coordinates on the default trace",
    )
    ap.add_argument("--residue", choices=("ALA", "GLY"), default="ALA")
    ap.add_argument(
        "--ranker", help="experimental fragment scorer for B2 graphs at 5–8 Å. Other resolutions use W2"
    )
    ap.add_argument(
        "--min-support", type=float, help="minimum mean fragment support with --ranker (default 0.75)"
    )
    ap.add_argument("--paths", help="optional experimental fragment checkpoint")
    ap.add_argument(
        "--extras",
        type=Path,
        help="write only the primary trace to OUT and extra companion-mode fragments to this second CIF",
    )
    ap.add_argument(
        "--points", type=Path,
        help="separate 5–8 Å CIF of unconnected C-alpha sites with --lowres-model or --companion",
    )
    ap.add_argument(
        "--point-source",
        choices=("agreement", "companion"),
        help="choose mutual midpoints (default) or the highest-ranked companion sites",
    )
    ap.add_argument("--companion", help="second packed graph model for disjoint fragments at 5–8 A")
    ap.add_argument(
        "--strict",
        action="store_true",
        help="split W2 traces at C-alpha distances outside 2.8–4.5 A",
    )
    ap.add_argument(
        "--resolution",
        type=float,
        help="reported map resolution in A (path scoring only at 5–8 A)",
    )
    ap.add_argument(
        "--extend",
        action="store_true",
        help="allow path scoring to extend fragment ends",
    )
    ap.add_argument(
        "--threshold",
        type=float,
        default=PATH_THRESHOLD,
        help="minimum predicted path support",
    )
    args = ap.parse_args(argv)
    if args.sharp_consensus and not args.lowres_model:
        ap.error("--sharp-consensus requires --v2 or --lowres-model")
    if args.lowres_model:
        if (
            args.ranker
            or args.weights
            or args.paths
            or args.companion
            or args.strict
            or args.min_support is not None
        ):
            ap.error("--lowres-model supplies its own weights and decoding settings")
        args.weights = args.lowres_model
    ranked_mode = bool(args.ranker or args.lowres_model)
    if args.ranker and (args.paths or args.companion or not args.weights):
        ap.error("--ranker requires --weights and is incompatible with --paths and --companion")
    if args.min_support is not None and (not args.ranker or not 0 <= args.min_support <= 1):
        ap.error("--min-support needs --ranker and a value between 0 and 1")
    if args.point_source and not args.points:
        ap.error("--point-source requires --points")
    if (args.extras or args.point_source) and not args.companion:
        ap.error("--extras and --point-source require --companion")
    if args.points and not (args.companion or args.lowres_model):
        ap.error("--points requires --companion or --lowres-model")
    outputs = [p for p in (args.out, args.extras, args.points) if p]
    if len({p.resolve() for p in outputs}) != len(outputs):
        ap.error("supply distinct output paths")
    for path in outputs:
        if (
            path.exists()
            or path.is_symlink()
            or path.suffix.lower() not in (".cif", ".mmcif")
            or not path.parent.is_dir()
        ):
            ap.error(f"supply a new .cif or .mmcif in an existing directory: {path}")
    if (args.paths or args.companion or ranked_mode) and (
        args.resolution is None or not np.isfinite(args.resolution) or args.resolution <= 0
    ):
        ap.error("--paths, --companion, --ranker and --lowres-model require a positive --resolution in A")
    if args.extend and not args.paths:
        ap.error("--extend requires --paths")
    if not 0 < args.threshold <= 1:
        ap.error("--threshold must be in (0, 1]")
    dev = args.device or gpu.default()
    coarse = args.resolution is not None and 5 <= args.resolution <= 8
    sharp = args.sharp_consensus and 2 <= args.resolution <= 4.5
    w = structor.load_weights("" if ranked_mode and not coarse else args.weights, dev=dev)
    if w.stage2 is None:
        ap.error("weights must contain a stage-two network")
    if ranked_mode and coarse:
        from . import structor_backbone as backbone

        if args.lowres_model:
            ranker, support = backbone.load_bundle(args.lowres_model, w)
        else:
            ranker = backbone.load(args.ranker, w)
            support = 0.75 if args.min_support is None else args.min_support
    model = load_paths(args.paths, "cpu" if args.cpu_graph else dev) if args.paths and coarse else None
    vol, apix = maputil.read_mrc(args.map, cubic=True)
    if vol.ndim != 3 or not np.isfinite(apix) or apix <= 0 or not np.isfinite(vol).all():
        ap.error("expected a finite 3-D map with positive voxel size")
    origin = maputil.mrc_origin(args.map, apix)
    v, sp = structor_nets.prepare(vol, (apix,) * 3, "cpu" if args.cpu_graph else dev)
    del vol
    s = w.settings
    if ranked_mode and coarse:
        r, cloud = predict_graph(w, v, sp, dev, args.cpu_graph, return_cloud=True)
    else:
        r = predict_graph(w, v, sp, dev, args.cpu_graph)
    base_count = None
    sites = None
    if ranked_mode and coarse:
        paths = backbone.ranked(r, cloud, v, sp, args.resolution, ranker, support)
        if args.points:
            occupied = r["pos"][np.concatenate(paths)] if paths else np.empty((0, 3))
            ix = r["order"]
            ix = ix[r["keep"][ix] >= POINT_KEEP]
            sites = _ranked_points(r["pos"][ix], r["keep"][ix], occupied)
    elif args.companion and coarse:
        other = structor.load_weights(args.companion, dev=dev)
        if other.stage2 is None or any(
            (m.settings["cut"], m.settings["u"]) != (0.04, 0.75) for m in (w, other)
        ):
            ap.error("companion mode requires two graph networks with W2 link settings")
        second = predict_graph(other, v, sp, dev, args.cpu_graph)
        if args.extras:
            base_count = len(decode(r, strict=args.strict))
        primary = r
        r, paths = combine(primary, second, args.resolution, model, args.threshold, args.extend, args.strict)
        if args.points:
            occupied = np.array([i for f in paths for i in f], int)
            sites = point_sites(primary, second, r["pos"][occupied], args.point_source or "agreement")
    else:
        paths = decode(
            r,
            s["cut"],
            s["u"],
            model,
            args.threshold,
            strict=args.strict,
            resolution=args.resolution,
            extend=args.extend,
        )
    if not paths and (sites is None or not len(sites["pos"])):
        raise SystemExit("No C-alpha output found. No model written.")
    if sharp:
        from . import structor_backbone as backbone

        other = structor.load_weights(args.lowres_model, dev=dev)
        backbone.load_bundle(args.lowres_model, other)
        second = predict_graph(other, v, sp, dev, args.cpu_graph)
        ix = second["order"]
        ix = ix[second["keep"][ix] >= 0.04]
        ids = np.concatenate(paths)
        chain = np.repeat(np.arange(len(paths)), list(map(len, paths)))
        xyz = r["pos"][ids]
        agreed = backbone.blend_sharp(xyz, second["pos"][ix].astype(float), second["keep"][ix], chain)
        moved = int(np.any(agreed != xyz, axis=1).sum())
        r = {**r, "pos": r["pos"].copy()}
        r["pos"][ids] = agreed

    def write_layer(dst, graph, fragments, offset=0):
        if not fragments:
            return {"residues": 0, "fragments": 0, "longest": 0, "output": None}
        m = ca_trace(graph, fragments, args.residue, origin, chain_offset=offset)
        modelval.write_cif(str(dst), m, name="structor_ca")
        return {
            "residues": len(m),
            "fragments": len(fragments),
            "longest": max(map(len, fragments)),
            "output": str(dst),
        }

    report = write_layer(args.out, r, paths[:base_count])
    report["placeholder"] = args.residue
    if args.lowres_model:
        report["mode"] = "lowres" if coarse else "default"
        if coarse:
            report["min_support"] = support
        elif sharp:
            report.update(mode="sharp-consensus", moved=moved)
    if args.extras:
        offset = len(paths) if base_count is None else base_count
        report["extras"] = write_layer(args.extras, r, paths[offset:], offset)
    if args.points:
        singletons = [[i] for i in range(len(sites["pos"]))] if sites is not None else []
        layer = write_layer(args.points, sites, singletons, len(paths))
        report["points"] = {
            "source": args.point_source or "agreement",
            "residues": layer["residues"],
            "output": layer["output"],
        }
        if args.lowres_model:
            report["points"].update(source="keep", min_keep=POINT_KEEP)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
