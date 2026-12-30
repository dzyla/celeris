# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structor training: the detector's candidates on a split's maps, cached as the linker's training data (linker.py).

    python cache.py DATA CKPT OUTDIR [--split val] [--thr 0.05] [--from_prep]

--from_prep (training maps: fetch.py get deletes their raw maps after preprocessing): the detector runs on DATA/prep's crop
(already on the network's grid; rescaled by data.load_entry to the full map's median / 99.99th percentile, as
training and predict.prepare normalise) and everything is
in that crop's frame (A from its voxel 0); the deposited model is read again from the mmCIF (the current reader, as
for val / test) and put in the crop's frame by prep's origin and offset. The crop covers the model plus a margin, so
candidates far from the model are not there.

Per map OUTDIR/<EMDB>.npz: the candidates in the map's grid frame (predict.py `local`, A, x y z) with their score,
amino-acid probabilities and the predicted N, C, next and previous C-alpha; the deposited model in the same frame
(evaluate.truth_frame, protein residues inside the box: ca, aa, chain, seqnum, label_seq, entity, nxt) and the map's
grid (sp, extent); the entity sequences (protein, from the mmCIF) as seq_<entity>; prov (JSON: the checkpoint's
sha256 and iteration, the floor, from_prep, the dense settings) - an existing file made otherwise stops the run. The
low threshold keeps a pool of weak candidates; the linker chooses its own cut (linker.py --thr).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as E      # noqa: E402
import fetch              # noqa: E402


def entity_sequences(cif):
    import gemmi
    blk = gemmi.cif.read(cif).sole_block()
    out = {}
    for r in blk.find("_entity_poly.", ["entity_id", "type", "pdbx_seq_one_letter_code_can"]):
        if "polypeptide" in gemmi.cif.as_string(r[1]):
            out[gemmi.cif.as_string(r[0])] = gemmi.cif.as_string(r[2]).replace("\n", "").replace(" ", "").upper()
    return out


def truth_labels(cif):
    """label_seq (1-based position in the entity sequence) and entity id of each residue read_model keeps."""
    import gemmi
    st = gemmi.read_structure(cif)
    st.setup_entities()
    st.remove_hydrogens()
    lab, ent = [], []
    if len(st):
        for ch in st[0]:
            for res in ch:
                atoms = fetch._conformer(res)
                names = {a.name: a for a in atoms}
                if res.name.strip() in fetch.NUC or "P" in names and "C4'" in names:
                    continue
                if not fetch._is_amino_acid(res, names):
                    continue
                lab.append(res.label_seq if res.label_seq is not None else -1)
                ent.append(res.entity_id or "")
    return np.array(lab, np.int32), np.array(ent)


def from_prep(path, model, thr, P):
    """Candidates on a prep crop, in A from the crop's voxel 0 (x y z): (predict_map-like result, extent, shift),
    shift = the model-frame position of the crop's voxel 0 (subtract from model coordinates)."""
    import time
    import data as D
    z = np.load(path)
    sp = z["spacing"].astype(np.float64)
    vol = D.load_entry(path, cache=False)["vol"].astype(np.float32)     # the network's (raw - med) / (p99.99 - med),
    # as training and predict.normalise (load_entry rescales files fetch.py stored in p99.5 units)
    t0 = time.perf_counter()
    c = P.dense(vol, model, thr, P.device())
    to_a = lambda q: (q * sp)[..., ::-1]           # noqa: E731
    r = dict(sp=sp, local={k: np.zeros((0, 3)) for k in ("ca", "n", "c", "nxt", "prv", "p")}, score=np.zeros(0),
             aa_prob=np.zeros((0, 21)), p_score=np.zeros(0))
    if c["p"] is not None:
        kp = P._nms_merge(to_a(c["p"]), c["p_score"], 3.0)
        r["local"]["p"], r["p_score"] = to_a(c["p"][kp]), c["p_score"][kp]
    if c["ca"] is not None:
        keep = P._nms_merge(to_a(c["ca"]), c["score"], P.MERGE_A)
        vec = to_a(c["vec"][keep])
        r["local"].update(ca=to_a(c["ca"][keep]), n=vec[:, 1], c=vec[:, 2], nxt=vec[:, 3], prv=vec[:, 4])
        r["score"], r["aa_prob"] = c["score"][keep], c["aa"][keep]
    r["seconds"] = dict(total=time.perf_counter() - t0)
    shape = np.array(vol.shape)
    extent = (shape * sp)[::-1]
    shift = (np.asarray(z["org"], np.float64) + z["lo"] * sp)[::-1]         # (org is z y x A)
    return r, extent, shift


PROV_KEYS = ("ckpt_sha256", "thr", "from_prep", "tile", "halo", "merge_a", "skip")


def provenance(a, P, torch):
    """What made a cache file: the detector (sha256 of the checkpoint file), the candidate floor and the dense settings."""
    h = hashlib.sha256()
    with open(a.ckpt, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    it = torch.load(a.ckpt, map_location="cpu", weights_only=False).get("it")
    return dict(ckpt=os.path.abspath(a.ckpt), ckpt_sha256=h.hexdigest(), ckpt_it=it, thr=float(a.thr),
                from_prep=bool(a.from_prep), tile=P.TILE, halo=P.HALO, merge_a=P.MERGE_A, skip=P.SKIP)


def check_existing(dst, prov, reuse_unrecorded):
    """An existing file is kept only when the same detector and settings made it (skipping by name alone mixed runs
    cached into one folder, e.g. M over S, or another floor)."""
    z = np.load(dst)
    if "prov" not in z.files:
        if reuse_unrecorded:
            return
        raise SystemExit(f"{dst}: cached without provenance (cannot tell which detector / floor made it); use another "
                         f"OUTDIR, delete it, or --reuse_unrecorded")
    old = json.loads(str(z["prov"]))
    diff = {k: (old.get(k), prov[k]) for k in PROV_KEYS if old.get(k) != prov[k]}
    if diff:
        raise SystemExit(f"{dst}: made with other settings (cached, now): {diff}; use another OUTDIR or delete it")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--split", default="val")
    ap.add_argument("--thr", type=float, default=0.05)
    ap.add_argument("--from_prep", action="store_true")
    ap.add_argument("--reuse_unrecorded", action="store_true", help="skip existing files cached before provenance was "
                    "recorded (they cannot be checked)")
    a = ap.parse_args(argv)
    import torch
    import predict as P
    os.makedirs(a.out, exist_ok=True)
    model = P.load_model(a.ckpt)
    prov = provenance(a, P, torch)
    for e in json.load(open(os.path.join(a.data, "split.json")))[a.split]:
        num = e["emdb"].split("-")[1]
        mp = os.path.join(a.data, "raw", f"emd_{num}.map")
        cp = os.path.join(a.data, "raw", f"{e['pdb']}.cif")
        if a.from_prep:
            mp = os.path.join(a.data, "prep", f"{e['emdb']}.npz")
        dst = os.path.join(a.out, e["emdb"] + ".npz")
        P.set_res(model, e["res"])
        if os.path.exists(dst):
            check_existing(dst, prov, a.reuse_unrecorded)
            continue
        if not (os.path.exists(mp) and os.path.exists(cp)):
            print(e["emdb"], "missing input", flush=True)
            continue
        t = fetch.read_model(cp, need_backbone=False)
        lab, ent = truth_labels(cp)
        assert len(lab) == len(t["ca"]), (len(lab), len(t["ca"]))
        t["label_seq"], t["entity"] = lab, ent
        if a.from_prep:
            r, extent, shift = from_prep(mp, model, a.thr, P)
            t["ca"] = t["ca"] - shift
        else:
            d, vs, cands = fetch.read_map(mp)
            org, fit, _ = E.truth_frame(d, vs, cands, t["ca"])
            extent = np.array([d.shape[2] * vs[0], d.shape[1] * vs[1], d.shape[0] * vs[2]])
            t["ca"] = t["ca"] - org
            r = P.predict_map(mp, model, thr=a.thr)
        keep = np.all((t["ca"] >= 0) & (t["ca"] < extent), 1)
        idx = -np.ones(len(keep), int)
        idx[keep] = np.arange(keep.sum())
        L = r["local"]
        out = dict(ca=L["ca"], score=r["score"], aa_prob=r["aa_prob"].astype(np.float32), n=L["n"], c=L["c"],
                   nxt=L["nxt"], prv=L["prv"], p=L["p"], p_score=r["p_score"],
                   t_ca=t["ca"][keep], t_aa=t["aa"][keep], t_chain=t["chain"][keep], t_seqnum=t["seqnum"][keep],
                   t_label_seq=t["label_seq"][keep], t_entity=t["entity"][keep],
                   t_nxt=np.array([idx[j] if j >= 0 else -1 for j in t["nxt"][keep]], np.int32),
                   extent=extent, sp=r["sp"], res=np.float32(e["res"]), seconds=np.float32(r["seconds"]["total"]),
                   prov=np.array(json.dumps(prov)))
        for k, s in entity_sequences(cp).items():
            out[f"seq_{k}"] = np.array(s)
        tmp = dst[:-4] + f".tmp{os.getpid()}.npz"
        np.savez_compressed(tmp, **out)
        os.replace(tmp, dst)
        print(e["emdb"], e["res"], len(out["ca"]), "candidates", int(keep.sum()), "truth", flush=True)


if __name__ == "__main__":
    main()
