# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Experimental W2 overlays and sequence assignments. The base C-alpha trace stays fixed."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from celeris import gpu, maputil, modelval, sample, structor
from celeris import structor_context as ctx
from celeris import structor_nets as nets
from celeris import structor_v2 as v
from training.structor.context_data import W2


def write_assignment(path, fs, assignments):
    ent, cop, lab = assignments
    with path.open("x") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["chain", "residue", "fasta_entry", "copy", "position"])
        for i, frag in enumerate(fs):
            for j, k in enumerate(frag, 1):
                fields = [ent[k], cop[k] + 1, lab[k]] if lab[k] > 0 else ["", "", ""]
                w.writerow([ctx.tr.chain_label(i), j, *fields])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("map")
    p.add_argument("base", type=Path)
    p.add_argument("--resolution", type=float, required=True)
    p.add_argument("--residue", choices=["ALA", "GLY"], default="GLY")
    p.add_argument("--device")
    p.add_argument("--cpu-graph", action="store_true")
    for name in ("fragment-model", "extras", "points", "companion", "sequence-model", "fasta", "assignments"):
        p.add_argument("--" + name, type=Path)
    a = p.parse_args(argv)
    if not np.isfinite(a.resolution) or a.resolution <= 0:
        p.error("supply a positive map resolution in Angstroms")
    if bool(a.extras) != bool(a.fragment_model) or (a.points or a.companion) and not a.extras:
        p.error("--fragment-model and --extras go together and are required for --points or --companion")
    seq_args = (a.fasta, a.sequence_model, a.assignments)
    if any(seq_args) and not all(seq_args):
        p.error("provide --fasta, --sequence-model and --assignments together")
    paths = [x for x in (a.base, a.extras, a.points, a.assignments) if x]
    if len({x.resolve() for x in paths}) != len(paths):
        p.error("use distinct output files")
    for x in paths:
        suffix = (".tsv",) if x == a.assignments else (".cif", ".mmcif")
        if x.exists() or x.is_symlink() or not x.parent.is_dir() or x.suffix.lower() not in suffix:
            p.error(f"expected new {suffix[0]} in an existing directory: {x}")
    if a.fasta:
        seqs = {str(i): e["sequence"] for i, e in enumerate(sample.parse_fasta(a.fasta.read_text()), 1)}
        if not seqs:
            p.error("empty FASTA")
    dev = a.device or gpu.default()
    stage_dev = "cpu" if a.cpu_graph else dev
    frag = ctx.load(a.fragment_model, "fragment", stage_dev) if a.extras else None
    seq = ctx.load(a.sequence_model, "sequence", stage_dev) if a.fasta else None
    w = structor.load_weights("", dev=dev)
    if structor._sha256(w.path) != W2:
        p.error("expected the W2 pack used for training")
    if a.companion and structor._sha256(str(a.companion)) not in {
        "3494d63dcdcb58ae27bd5a38706d8535d81e763e8e7ae3d1b8425ef2ad2aab9c",
        "e3737b50af3726eb2922fd1b5085abceeae6bb79e899694e90b0aa002fc329d0",
    }:
        p.error("expected the historical or balanced B2 pack")
    raw, apix = maputil.read_mrc(a.map, cubic=True)
    if raw.ndim != 3 or not np.isfinite(apix) or apix <= 0 or not np.isfinite(raw).all():
        p.error("expected a finite 3-D map with positive voxel size")
    origin = maputil.mrc_origin(a.map, apix)
    vol, sp = nets.prepare(raw, (apix,) * 3, stage_dev)
    del raw
    cloud = nets.candidates(vol, sp, w.detector, w.settings["thr"], dev, w.settings["halo"])
    if a.cpu_graph and str(dev) != "cpu":
        w = structor.load_weights(w.path, dev="cpu")
    graph = ctx.stage.infer(w.stage2, cloud, stage_dev, vol=vol, sp=sp)
    base = ctx.trace_view(graph, sp, a.resolution, False)
    fs = ctx.groups(base["chain"])
    report = {}
    if seq is not None:
        chain = ctx.sequence_chain(base["ca"], base["chain"])
        geo, grid, _ = ctx.observe(base, cloud, vol)
        pred = ctx.infer(seq, ctx.features(geo, grid), chain)
        reg, _ = ctx.register(ctx.groups(chain), base["ca"], base["aa_prob"], seqs, pred)
        report["assigned"] = int((reg[2] > 0).sum())
    layers = [(a.base, base["ca"], base["keep"], fs)]
    if frag is not None:
        relaxed = ctx.trace_view(graph, sp, a.resolution, True)
        geo, grid, basis = ctx.observe(relaxed, cloud, vol)
        pred = ctx.infer(frag, ctx.features(geo, grid), relaxed["chain"])
        ca = relaxed["ca"]
        _, q = ctx.refine_ca(ca, basis, pred)
        partner = None
        if a.companion:
            b = structor.load_weights(str(a.companion), dev=dev)
            secondary = v.predict_graph(b, vol, sp, dev, a.cpu_graph)
            partner = ctx.trace_view(secondary, sp, a.resolution, False)
        paired, runs, singles = ctx.layers(base["ca"], ca, relaxed["chain"], q, partner)
        n = len(ca)
        if partner is not None:
            ca = np.vstack([ca, partner["ca"]])
            runs = [[i + n for i in f] for f in paired] + runs
        keep = q[:, 2] if partner is None else np.r_[q[:, 2], partner["keep"]]
        report["companion_sites"] = sum(map(len, paired))
        layers.append((a.extras, ca, keep, runs))
        if a.points:
            layers.append((a.points, ca, keep, singles))
    offset = 0
    for path, xyz, keep, paths in layers:
        report[str(path)] = sum(map(len, paths))
        if paths:
            model = v.ca_trace({"pos": xyz, "keep": keep}, paths, a.residue, origin, offset)
            modelval.write_cif(str(path), model, name="structor_context")
            offset += len(paths)
    if seq is not None:
        write_assignment(a.assignments, fs, reg)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
