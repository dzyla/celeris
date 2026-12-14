# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A residue-type profile of a C-alpha trace, as an extra emission of Structor's register: a message-passing network
after ProteinMPNN's C-alpha-only architecture (Dauparas et al., Science 378:49-56, 2022), run in its unconditional mode
- log p(type | the C-alphas around the residue), no sequence given.

    lp = profiles([ca_frag1, ca_frag2, ...], dev, weights=path)   # (L, 20) log-probabilities, structor_trace.AA1 order
    lo = node_logodds(pos, frags, min_len, dev, weights=path)     # (n, 20) log p / background per trace node

node_logodds is the interface Structor's register calls (structor.PROFILES["proteinmpnn_ca"]): C-alpha fragments in
trace order in, per-residue 20-type log-odds out; another profile network with the same interface registers itself
there (structor.register_profile) and is chosen by a weight file's setting "profile".

No weights are installed with Celeris: the profile is used only with a weight file given (`weights`, the environment
variable CELERIS_STRUCTOR_MPNN, or WEIGHTS["file"] in celeris/structor_data/ once Celeris' own weights ship); without
one, `available()` is False and Structor runs without the profile. A weight file is a torch file with
"model_state_dict" (the tensor names below; `random_state` makes one of the right shapes) and "num_edges".

The forward pass: 16 relative-position embeddings, 9 x 16 radial basis functions of the C-alpha / previous / next
C-alpha distances, local frames from consecutive C-alphas 3.6 - 4.0 A apart, quaternions; 3 encoder and 3 decoder
layers. Neighbours are found by blocks (cdist + topk per block of nodes), and every layer runs over blocks of nodes,
so memory grows with the number of residues x the neighbours instead of its square (a 30,000-residue trace: 3.3 GiB);
the result is the whole structure's (no tiling).

The fragments are one structure, each its own chain (residue numbers 100 apart, chain labels 1, 2, ...), so every
residue sees its whole spatial neighbourhood; the previous / next C-alpha of a residue is the previous / next row of
the concatenated fragments.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np

MPNN_ALPHA = "ACDEFGHIKLMNPQRSTVWYX"
WEIGHTS = dict(file="")      # the installed weight file in structor_data/ ("" = none installed)
HIDDEN = 128
BLOCK = 4096                 # nodes per block (neighbour search and every layer)
_MODEL = {}


def weights_file(path: str = "") -> str:
    """path, else CELERIS_STRUCTOR_MPNN, else the installed structor_data/ file; "" when there is none. A path given
    that is not a file raises."""
    if path:
        if not os.path.isfile(path):
            raise ValueError(f"residue profile weights {path!r}: no such file")
        return path
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (os.environ.get("CELERIS_STRUCTOR_MPNN", ""),
              os.path.join(here, "structor_data", WEIGHTS["file"]) if WEIGHTS["file"] else ""):
        if p and os.path.isfile(p):
            return p
    return ""


def available(weights: str = "") -> bool:
    """A weight file for the profile exists (given, by the environment, or installed)."""
    try:
        return bool(weights_file(weights))
    except ValueError:
        return False


def random_state(seed: int = 0, num_edges: int = 48, n_enc: int = 3, n_dec: int = 3) -> dict:
    """A weight file's contents with random tensors of the right shapes (tests; a start for training)."""
    import torch
    g = torch.Generator().manual_seed(seed)
    sd = {}

    def lin(name, i, o, bias=True):
        sd[name + ".weight"] = torch.randn((o, i), generator=g) / i ** 0.5
        if bias:
            sd[name + ".bias"] = torch.zeros(o)

    def ln(name, n=HIDDEN):
        sd[name + ".weight"], sd[name + ".bias"] = torch.ones(n), torch.zeros(n)
    H = HIDDEN
    lin("features.embeddings.linear", 66, 16)
    lin("features.edge_embedding", 16 + 9 * 16 + 7, H, bias=False)
    ln("features.norm_edges")
    lin("W_e", H, H)
    for i in range(n_enc):
        n = f"encoder_layers.{i}"
        lin(n + ".W1", 3 * H, H), lin(n + ".W2", H, H), lin(n + ".W3", H, H)
        lin(n + ".W11", 3 * H, H), lin(n + ".W12", H, H), lin(n + ".W13", H, H)
        ln(n + ".norm1"), ln(n + ".norm2"), ln(n + ".norm3")
        lin(n + ".dense.W_in", H, 4 * H), lin(n + ".dense.W_out", 4 * H, H)
    for i in range(n_dec):
        n = f"decoder_layers.{i}"
        lin(n + ".W1", 4 * H, H), lin(n + ".W2", H, H), lin(n + ".W3", H, H)
        ln(n + ".norm1"), ln(n + ".norm2")
        lin(n + ".dense.W_in", H, 4 * H), lin(n + ".dense.W_out", 4 * H, H)
    lin("W_out", H, len(MPNN_ALPHA))
    return dict(model_state_dict=sd, num_edges=num_edges)


def _aa1_order():
    from .structor_trace import AA1
    return np.array([MPNN_ALPHA.index(a) for a in AA1])


class _Net:
    """A weight file's tensors, used by the functional forward pass below (no nn.Module)."""

    def __init__(self, sd, k, dev):
        import torch
        self.p = {key: v.to(dev, torch.float32) for key, v in sd.items()}
        self.k = int(k)
        self.dev = dev
        self.n_enc = len({key.split(".")[1] for key in sd if key.startswith("encoder_layers.")})
        self.n_dec = len({key.split(".")[1] for key in sd if key.startswith("decoder_layers.")})


def load(dev, weights: str = ""):
    import torch
    f = weights_file(weights)
    if not f:
        raise ValueError("no residue profile weights: give a weight file (CELERIS_STRUCTOR_MPNN)")
    key = (os.path.abspath(f), str(dev))
    if key not in _MODEL:
        from .safeload import torch_load    # (safeload.check_checkpoint first: an allowlist of its own)
        ck = torch_load(f, map_location="cpu")
        _MODEL[key] = _Net(ck["model_state_dict"], ck["num_edges"], dev)
    return _MODEL[key]


def sha256(weights: str = "") -> str:
    h = hashlib.sha256()
    f0 = weights_file(weights)
    if not f0:
        return ""
    with open(f0, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------- the network
def _lin(p, name, x):
    import torch
    return torch.nn.functional.linear(x, p[name + ".weight"], p.get(name + ".bias"))


def _ln(p, name, x):
    import torch
    return torch.nn.functional.layer_norm(x, (x.shape[-1],), p[name + ".weight"], p[name + ".bias"], 1e-5)


def _gelu(x):
    import torch
    return torch.nn.functional.gelu(x)


def _ff(p, name, x):
    return _lin(p, name + ".W_out", _gelu(_lin(p, name + ".W_in", x)))


def _neighbours(X, k):
    """(L, k) indices of the k nearest C-alphas (self included) and their distances sqrt(d^2 + 1e-6), ascending -
    ProteinMPNN's _dist (all residues present) by blocks of rows."""
    import torch
    L = X.shape[0]
    k = min(k, L)
    idx = torch.empty((L, k), dtype=torch.long, device=X.device)
    dist = torch.empty((L, k), dtype=X.dtype, device=X.device)
    for s in range(0, L, BLOCK):
        d = torch.sqrt(((X[s:s + BLOCK, None, :] - X[None, :, :]) ** 2).sum(-1) + 1e-6)
        v, i = torch.topk(d, k, dim=-1, largest=False)
        idx[s:s + BLOCK], dist[s:s + BLOCK] = i, v
    return dist, idx


def _rbf(D):
    import torch
    mu = torch.linspace(2.0, 22.0, 16, device=D.device).view(*([1] * D.dim()), -1)
    return torch.exp(-((D[..., None] - mu) / ((22.0 - 2.0) / 16)) ** 2)


def _quaternions(R):
    import torch
    F = torch.nn.functional
    diag = torch.diagonal(R, dim1=-2, dim2=-1)
    Rxx, Ryy, Rzz = diag.unbind(-1)
    mag = 0.5 * torch.sqrt(torch.abs(1 + torch.stack([Rxx - Ryy - Rzz, -Rxx + Ryy - Rzz, -Rxx - Ryy + Rzz], -1)))
    signs = torch.sign(torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0],
                                    R[..., 1, 0] - R[..., 0, 1]], -1))
    w = torch.sqrt(F.relu(1 + diag.sum(-1, keepdim=True))) / 2.0
    return F.normalize(torch.cat((signs * mag, w), -1), dim=-1)


def _frames(X):
    """Per residue the 3 x 3 local frame O (zeros at the ends and where a C-alpha step is not 3.6 - 4.0 A), as
    ProteinMPNN's _orientations_coarse."""
    import torch
    F = torch.nn.functional
    L = X.shape[0]
    dX = X[1:] - X[:-1]
    nrm = torch.norm(dX, dim=-1)
    dX = dX * ((3.6 < nrm) & (nrm < 4.0))[:, None]
    U = F.normalize(dX, dim=-1)
    u2, u1 = U[:-2], U[1:-1]
    n2 = F.normalize(torch.linalg.cross(u2, u1, dim=-1), dim=-1)
    o1 = F.normalize(u2 - u1, dim=-1)
    O = torch.stack((o1, n2, torch.linalg.cross(o1, n2, dim=-1)), 1)          # (L - 3, 3, 3)
    out = torch.zeros((L, 3, 3), dtype=X.dtype, device=X.device)
    if L > 3:
        out[1:L - 2] = O
    return out


def _edges(p, X, ridx, chain, k):
    """Edge embeddings (L, k, 128) and neighbour indices (L, k): CA_ProteinFeatures + W_e."""
    import torch
    L = X.shape[0]
    Dn, E_idx = _neighbours(X, k)
    prev = torch.zeros_like(X)
    nxt = torch.zeros_like(X)
    prev[1:] = X[:-1]
    nxt[:-1] = X[1:]
    O = _frames(X)
    out = []
    for s in range(0, L, BLOCK):
        sl = slice(s, s + BLOCK)
        I = E_idx[sl]
        pts = {"0": prev, "1": X, "2": nxt}
        rb = [_rbf(Dn[sl])]
        for a, b in (("0", "0"), ("2", "2"), ("0", "1"), ("0", "2"), ("1", "0"), ("1", "2"), ("2", "0"), ("2", "1")):
            d = torch.sqrt(((pts[a][sl][:, None, :] - pts[b][I]) ** 2).sum(-1) + 1e-6)
            rb.append(_rbf(d))
        rb = torch.cat(rb, -1)
        Oi = O[sl]
        dX = X[I] - X[sl][:, None, :]
        dU = torch.nn.functional.normalize(torch.matmul(Oi[:, None], dX[..., None])[..., 0], dim=-1)
        R = torch.matmul(Oi[:, None].transpose(-1, -2), O[I])
        of = torch.cat((dU, _quaternions(R)), -1)
        off = ridx[sl][:, None] - ridx[I]
        same = (chain[sl][:, None] == chain[I]).long()
        dd = torch.clip(off + 32, 0, 64) * same + (1 - same) * 65
        pe = _lin(p, "features.embeddings.linear", torch.nn.functional.one_hot(dd, 66).to(X.dtype))
        E = torch.cat((pe, rb, of), -1)
        E = _ln(p, "features.norm_edges", _lin(p, "features.edge_embedding", E))
        out.append(_lin(p, "W_e", E))
    return torch.cat(out, 0), E_idx


def _enc(p, i, hV, hE, I):
    import torch
    n = f"encoder_layers.{i}"
    L = hV.shape[0]
    new = torch.empty_like(hV)
    for s in range(0, L, BLOCK):
        sl = slice(s, s + BLOCK)
        hEV = torch.cat([hV[sl][:, None, :].expand(-1, I.shape[1], -1), hE[sl], hV[I[sl]]], -1)
        msg = _lin(p, n + ".W3", _gelu(_lin(p, n + ".W2", _gelu(_lin(p, n + ".W1", hEV)))))
        h = _ln(p, n + ".norm1", hV[sl] + msg.sum(-2) / 30.0)
        new[sl] = _ln(p, n + ".norm2", h + _ff(p, n + ".dense", h))
    hE2 = torch.empty_like(hE)
    for s in range(0, L, BLOCK):
        sl = slice(s, s + BLOCK)
        hEV = torch.cat([new[sl][:, None, :].expand(-1, I.shape[1], -1), hE[sl], new[I[sl]]], -1)
        msg = _lin(p, n + ".W13", _gelu(_lin(p, n + ".W12", _gelu(_lin(p, n + ".W11", hEV)))))
        hE2[sl] = _ln(p, n + ".norm3", hE[sl] + msg)
    return new, hE2


def _dec(p, i, hV, hE, hVenc, I):
    """Decoder layer of the unconditional pass: every neighbour 'forward' (no sequence), the neighbour features
    [h_E, 0, h_V(encoder)]."""
    import torch
    n = f"decoder_layers.{i}"
    L = hV.shape[0]
    new = torch.empty_like(hV)
    for s in range(0, L, BLOCK):
        sl = slice(s, s + BLOCK)
        Ii = I[sl]
        hEXV = torch.cat([hE[sl], torch.zeros_like(hE[sl]), hVenc[Ii]], -1)
        hEV = torch.cat([hV[sl][:, None, :].expand(-1, Ii.shape[1], -1), hEXV], -1)
        msg = _lin(p, n + ".W3", _gelu(_lin(p, n + ".W2", _gelu(_lin(p, n + ".W1", hEV)))))
        h = _ln(p, n + ".norm1", hV[sl] + msg.sum(-2) / 30.0)
        new[sl] = _ln(p, n + ".norm2", h + _ff(p, n + ".dense", h))
    return new


def unconditional(net, X, ridx, chain):
    """(L, 21) log-probabilities in ProteinMPNN's alphabet (MPNN_ALPHA) for C-alphas X (L, 3) as tensors."""
    import torch
    p = net.p
    with torch.no_grad():
        hE, I = _edges(p, X, ridx, chain, net.k)
        hV = torch.zeros((X.shape[0], HIDDEN), dtype=X.dtype, device=X.device)
        for i in range(net.n_enc):
            hV, hE = _enc(p, i, hV, hE, I)
        hVenc = hV
        for i in range(net.n_dec):
            hV = _dec(p, i, hV, hE, hVenc, I)
        return torch.log_softmax(_lin(p, "W_out", hV), -1)


def profiles(frags_xyz, dev=None, weights: str = "") -> list:
    """Per fragment (L, 3) C-alphas -> (L, 20) log-probabilities in structor_trace.AA1 order (X left out,
    renormalised); empty fragments give (0, 20)."""
    import torch
    from . import gpu
    dev = dev or gpu.default()
    keep = [k for k, f in enumerate(frags_xyz) if len(f)]
    out = [np.zeros((0, 20), np.float32) for _ in frags_xyz]
    if not keep:
        return out
    net = load(dev, weights)
    lens = [len(frags_xyz[k]) for k in keep]
    X = np.concatenate([np.asarray(frags_xyz[k], np.float32).reshape(-1, 3) for k in keep])
    chain = np.concatenate([np.full(n, i + 1) for i, n in enumerate(lens)])
    start = np.concatenate([[0], np.cumsum(lens)[:-1]])
    ridx = np.concatenate([100 * i + s + np.arange(n) for i, (s, n) in enumerate(zip(start, lens))])
    T = lambda a, t: torch.as_tensor(a, dtype=t, device=dev)       # noqa: E731
    lp = unconditional(net, T(X, torch.float32), T(ridx, torch.long), T(chain, torch.long)).float().cpu().numpy()
    lp = lp[:, _aa1_order()]
    lp = lp - np.logaddexp.reduce(lp, axis=1, keepdims=True)
    s = 0
    for k, n in zip(keep, lens):
        out[k] = lp[s:s + n].astype(np.float32)
        s += n
    return out


def node_logodds(pos, frags, min_len: int = 3, dev=None, weights: str = "") -> np.ndarray:
    """(n, 20) profile log-odds log p / background (structor_trace.BG) per trace node, from the fragments of at
    least min_len residues (one structure); other nodes 0."""
    from .structor_trace import BG
    fr = [list(f) for f in frags if len(f) >= min_len]
    out = np.zeros((len(pos), 20), np.float32)
    if not fr:
        return out
    prof = profiles([np.asarray(pos)[f] for f in fr], dev, weights)
    lbg = np.log(BG / BG.sum())[None, :]
    for f, pr in zip(fr, prof):
        out[f] = pr - lbg
    return out
