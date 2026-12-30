# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""EER movies (Falcon 4 / 4i) on synthetic files: a small encoder writes the format (BigTIFF, run-length coded frames:
7-bit runs to the next electron, a 4-bit sub-pixel symbol per electron, Guo et al. 2020, IUCrJ 7:860; one strip per
hardware frame is this encoder's choice), read_eer must return the electrons counted into fractions, on the physical and on the 2x sub-pixel grid;
a gain at half the frame size or one that should divide the frames is found by orient_gain; a whole EER movie goes
through motion correction. No real EER file was available: the encoder's bit layout (sub-pixel symbol XOR 0x0A,
LSB-first bits) is checked black-box against imagecodecs' EER decoder (which tifffile uses), electron positions and
sub-pixel positions both.

    pytest -q tests/test_wpc_eer.py
"""
import struct

import numpy as np
import pytest

from celeris import gpu
from celeris import preprocess as pp

XML = b"<metadata><item name='totalDose' unit='e/A^2'>40</item></metadata>"


def _pack(vals, nbits) -> bytes:
    """Fields packed LSB first, padded to whole 16-bit words."""
    vals, nbits = np.asarray(vals, np.uint64), np.asarray(nbits, np.int64)
    tot = int(nbits.sum())
    start = np.concatenate([[0], np.cumsum(nbits)[:-1]])
    bits = np.zeros(tot + (-tot) % 16, np.uint8)
    for b in range(int(nbits.max())):
        m = nbits > b
        bits[start[m] + b] = (vals[m] >> np.uint64(b)) & np.uint64(1)
    return np.packbits(bits, bitorder="little").tobytes()


def encode_frame(pos, sym, npix: int) -> bytes:
    """One hardware frame, compression 65001: electrons at sorted, distinct flat positions with 4-bit symbols
    (bits 0-1: x sub-pixel, 2-3: y, stored XOR 0x0A); a run of 127 means 127 empty pixels and no electron."""
    vals, nb, cur = [], [], 0
    for p, s in zip(np.asarray(pos).tolist(), np.asarray(sym).tolist()):
        run = p - cur
        while run >= 127:
            vals.append(127)
            nb.append(7)
            run -= 127
        vals += [run, s ^ 0x0A]
        nb += [7, 4]
        cur = p + 1
    run = npix - cur
    while run >= 127:
        vals.append(127)
        nb.append(7)
        run -= 127
    vals.append(run)
    nb.append(7)
    return _pack(vals, nb)


def write_eer(path, frames, shape):
    """A BigTIFF EER movie: frames = [(positions, symbols), ...], shape (ny, nx)."""
    ny, nx = shape
    out = bytearray(b"II" + struct.pack("<HHHQ", 43, 8, 0, 0))
    link = 8                                                  # where the next IFD's offset goes
    for pos, sym in frames:
        data = encode_frame(pos, sym, ny * nx)
        so = len(out)
        out += data + bytes(-len(data) % 8)
        xo = len(out)
        out += XML + bytes(-len(XML) % 8)
        tags = [(256, 4, 1, nx), (257, 4, 1, ny), (258, 3, 1, 8), (259, 3, 1, 65001), (262, 3, 1, 1),
                (273, 16, 1, so), (277, 3, 1, 1), (278, 4, 1, ny), (279, 16, 1, len(data)), (65001, 7, len(XML), xo)]
        struct.pack_into("<Q", out, link, len(out))
        out += struct.pack("<Q", len(tags))
        for t in tags:
            out += struct.pack("<HHQQ", *t)
        link = len(out)
        out += struct.pack("<Q", 0)
    with open(path, "wb") as f:
        f.write(bytes(out))


def _events(rng, n, shape, rate):
    """n frames of random electrons [(pos, sym)]."""
    out = []
    for _ in range(n):
        pos = np.sort(rng.choice(shape[0] * shape[1], rng.poisson(rate * shape[0] * shape[1]), replace=False))
        out.append((pos, rng.integers(0, 16, len(pos))))
    return out


def _counts(frames, shape):
    """Per frame: the counts on the physical pixels and on the 2x sub-pixel grid (the 4x sub-pixel position the symbol
    gives, binned by 2: what test_eer_reader_matches_the_encoder_bit_for_bit checks against imagecodecs)."""
    ny, nx = shape
    c1, c2 = np.zeros((len(frames), ny, nx), int), np.zeros((len(frames), 2 * ny, 2 * nx), int)
    for i, (pos, sym) in enumerate(frames):
        y, x = pos // nx, pos % nx
        np.add.at(c1[i], (y, x), 1)
        np.add.at(c2[i], ((y << 1) | ((sym >> 3) & 1), (x << 1) | ((sym >> 1) & 1)), 1)
    return c1, c2


def test_eer_fractions_and_upsampling(tmp_path):
    rng = np.random.default_rng(0)
    shape = (128, 96)
    frames = _events(rng, 50, shape, 0.03)
    frames[0][0][-1] = shape[0] * shape[1] - 1                 # an electron on the last pixel (the stream ends there)
    c1, c2 = _counts(frames, shape)
    p = str(tmp_path / "m.eer")
    write_eer(p, frames, shape)
    edges = pp.eer_fractions(50, 12)                          # 50 / 12 -> 4 fractions of 12-13 frames, none dropped
    assert len(edges) == 5 and edges[-1] == 50 and set(np.diff(edges)) <= {12, 13}
    mov = pp.read_movie(p, eer_grouping=12)
    assert mov.shape == (4, *shape) and mov.dtype == np.uint8
    for f in range(4):
        assert np.array_equal(mov[f], c1[edges[f]:edges[f + 1]].sum(0)), f
    up = pp.read_eer(p, grouping=25, upsampling=2)
    assert up.shape == (2, 2 * shape[0], 2 * shape[1])
    assert np.array_equal(up[0], c2[:25].sum(0)) and np.array_equal(up[1], c2[25:].sum(0))
    assert pp.read_eer(p, grouping=100).shape == (1, *shape)  # fewer frames than a group: one fraction


def test_eer_counted_directly_is_the_sum_of_frame_images(tmp_path, monkeypatch):
    """read_eer counts each fraction's electrons straight into its integer image (preprocess._eer_counted:
    imagecodecs adds to an integer out=): the same arrays, dtype and shape as decoding every frame image and summing,
    from the file and from its bytes in memory (movieio.decode), for many / few / one fraction(s), upsampling 2 and
    groups of more than 255 frames (uint16)."""
    from celeris import movieio
    rng = np.random.default_rng(5)
    cases = [((128, 96), 50, [(12, 1), (25, 2), (100, 1), (7, 1)]), ((32, 48), 260, [(260, 1), (130, 1)])]
    used = []
    real = pp._eer_counted
    for shape, n, args in cases:
        p = str(tmp_path / f"m{n}.eer")
        write_eer(p, _events(rng, n, shape, 0.03), shape)
        data = movieio.read_bytes(p)
        for g, up in args:
            monkeypatch.setattr(pp, "_eer_counted", lambda *a, **k: used.append(real(*a, **k)) or used[-1])
            a, b = pp.read_eer(p, g, up), movieio.decode(p, data, g, up)
            monkeypatch.setattr(pp, "_eer_counted", lambda *a, **k: False)
            want = pp.read_eer(p, g, up)
            for x in (a, b):
                assert x.dtype == want.dtype and x.shape == want.shape and np.array_equal(x, want), (n, g, up)
            assert want.dtype == (np.uint16 if g > 255 else np.uint8)
    assert used and all(used)                    # (the direct count ran every time)


def test_eer_reader_matches_the_encoder_bit_for_bit():
    """imagecodecs' decoder against the encoder on long empty runs (several 127 escapes) and dense frames."""
    import imagecodecs
    rng = np.random.default_rng(3)
    for rate in (0.0005, 0.02, 0.5):
        pos = np.sort(rng.choice(64 * 64, max(1, int(rate * 64 * 64)), replace=False))
        sym = rng.integers(0, 16, len(pos))
        a = imagecodecs.eer_decode(encode_frame(pos, sym, 64 * 64), (64, 64), 7, 2, 2)
        ref = np.zeros(64 * 64, int)
        ref[pos] = 1
        assert np.array_equal(a.reshape(-1), ref), rate
        # the symbol's sub-pixel position: x = bits 0-1, y = bits 2-3 on the 4x grid; binned by 2 it is _counts' 2x grid
        a4 = imagecodecs.eer_decode(encode_frame(pos, sym, 64 * 64), (256, 256), 7, 2, 2, superres=2)
        ref4 = np.zeros((256, 256), int)
        ref4[4 * (pos // 64) + (sym >> 2), 4 * (pos % 64) + (sym & 3)] = 1
        assert np.array_equal(np.asarray(a4).astype(int), ref4), rate
        _, c2 = _counts([(pos, sym)], (64, 64))
        assert np.array_equal(c2[0], ref4.reshape(128, 2, 128, 2).sum((1, 3))), rate


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_eer_gain_size_and_inversion():
    """A physical-pixel gain for 2x upsampled frames is repeated 2 x 2; a gain that should divide the frames (the
    reciprocal of the detector's response) is found by its covariance with the frames' pattern, and so is one that
    multiplies; frames corrected already match no orientation (no gain applied)."""
    rng = np.random.default_rng(1)
    ny, nx = 256, 256
    resp = rng.uniform(0.7, 1.3, (ny, nx)).astype(np.float32)                 # detector response per pixel
    frames = rng.poisson(30.0 * np.repeat(np.repeat(resp, 2, 0), 2, 1) / 4, (8, 2 * ny, 2 * nx)).astype(np.uint8)
    g, name = pp.orient_gain(1 / resp, frames, log=lambda *a: None, return_name=True)   # multiplicative, half size
    assert g.shape == (2 * ny, 2 * nx) and name == "as is", name
    g2, name2 = pp.orient_gain(resp, frames, log=lambda *a: None, return_name=True)     # to be divided
    assert name2 == "as is, inverted", name2
    flat = lambda gg: float(np.std(frames.sum(0) * gg) / np.mean(frames.sum(0) * gg))
    shot = 1 / np.sqrt(frames.sum(0).mean())                                    # Poisson alone
    assert flat(g2) < 1.05 * shot < 0.7 * flat(np.ones_like(g2))       # the fixed pattern is gone, only shot noise
    said = []
    pp.orient_gain(resp, frames, log=said.append)
    assert not any("warning" in x for x in said)
    flat_frames = rng.poisson(30.0 / 4, (8, 2 * ny, 2 * nx)).astype(np.uint8)        # gain-corrected already
    assert pp.orient_gain(resp, flat_frames, log=said.append) is None             # no orientation matches: not applied
    assert any("gain is not applied" in x for x in said), said


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_eer_movie_motion_correction(tmp_path):
    """A drifting specimen recorded as EER hardware frames: read_eer -> motion_correct recovers the fractions' drift."""
    import torch
    rng = np.random.default_rng(2)
    ny = nx = 512
    n_hw, group = 120, 10
    k = np.fft.rfftfreq(nx)[None, :] ** 2 + np.fft.fftfreq(ny)[:, None] ** 2
    img = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((ny, nx))) * np.exp(-k * 400), s=(ny, nx))
    img = 1 + 0.6 * img / img.std()
    drift = np.linspace(0, 12, n_hw)                               # px over the exposure, along x
    frames = []
    for i in range(n_hw):
        sh = np.fft.irfft2(np.fft.rfft2(img) * np.exp(-2j * np.pi * np.fft.rfftfreq(nx)[None, :] * drift[i]), s=(ny, nx))
        lam = np.clip(sh, 0, None) * 0.08                          # ~0.08 e / px / hardware frame
        hit = rng.random((ny, nx)) < 1 - np.exp(-lam)              # at most one electron per pixel and frame
        pos = np.flatnonzero(hit)
        frames.append((pos, rng.integers(0, 16, len(pos))))
    p = str(tmp_path / "drift.eer")
    write_eer(p, frames, (ny, nx))
    mov = pp.read_movie(p, eer_grouping=group)
    assert mov.shape == (n_hw // group, ny, nx)
    mic = pp.motion_correct(mov, None, 1.0, dose_per_frame=1.0, align_apix=2.0, patches=0)
    true = np.array([drift[a:a + group].mean() for a in range(0, n_hw, group)])
    est = -mic.shifts[:, 0]                                        # the correction undoes the drift
    err = np.abs((est - est.mean()) - (true - true.mean())).max()
    assert err < 0.5, (est, true)
    assert torch.isfinite(mic.sum).all()


def test_a_motion_chain_sizes_eer_movies_by_their_fractions(tmp_path):
    """pipeline._movie_bytes (the movie chain's memory plan: decode workers, movies read ahead) knows an EER movie's
    decoded size - the job's fractions x upsampled frame - instead of assuming 1.2 GB (a 414-frame Falcon 4i movie in
    10 fractions is 0.17 GB; under a 24 GB limit the chain fell to one worker)."""
    import pandas as pd
    from celeris import pipeline as pl
    shape = (128, 96)
    p = str(tmp_path / "m.eer")
    write_eer(p, _events(np.random.default_rng(2), 50, shape, 0.03), shape)

    class Prj:
        def ancestor(self, job, kind):
            return None

        def movies(self, imp):
            return pd.DataFrame({"path": [p]})

    class Mc:
        id, type = -4242, "MotionCtf"
        params = dict(eer_grouping=12, eer_upsampling=2)
    pl._movie_size.pop(Mc.id, None)
    try:
        assert pl._movie_bytes(Prj(), Mc()) == 4 * (2 * shape[0]) * (2 * shape[1])     # 4 fractions, uint8
    finally:
        pl._movie_size.pop(Mc.id, None)
