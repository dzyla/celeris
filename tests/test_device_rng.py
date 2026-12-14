# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Seeded random draws are the same numbers on every device. A CUDA generator's stream depends on the GPU model (the
number of SMs), so the blob picker's phase-randomised copy drawn by one gave another automatic threshold and other
picks on another GPU model (5,918 against 4,907 on the same movies and commit). Seeded draws go through gpu.randn /
gpu.randint / gpu.sample (a CPU generator, the result moved to the device):

    - the helpers give torch's CPU draws for a seed, and a generator passed in goes on with its stream;
    - a static check: nothing in celeris/ but gpu.py makes a generator on a GPU, draws on a device (device=,
      randn_like / rand_like, torch.normal / bernoulli / multinomial / poisson or an in-place draw without a generator);
    - blob_auto_candidates gives the same candidates and threshold on the CPU and on a GPU (skipped without one).

    pytest -q tests/test_device_rng.py
"""
import ast
import pathlib

import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import picking as pk
from test_blob_auto import _mic

ROOT = pathlib.Path(__file__).resolve().parents[1] / "celeris"


def test_helpers_are_the_cpu_draws():
    g = torch.Generator().manual_seed(7)
    assert torch.equal(gpu.randn((5, 6), 7), torch.randn((5, 6), generator=g))
    assert torch.equal(gpu.randn((3, 4), 7, "cpu", torch.complex64),
                       torch.randn((3, 4), generator=torch.Generator().manual_seed(7), dtype=torch.complex64))
    assert torch.equal(gpu.randint(0, 1000, (50,), 3), torch.randint(0, 1000, (50,), generator=torch.Generator().manual_seed(3)))
    # a generator passed in: its stream goes on, as the plain torch calls with generator=g
    g1, g2 = torch.Generator().manual_seed(11), torch.Generator().manual_seed(11)
    a = [gpu.randn((4,), g1), gpu.randint(0, 9, (6,), g1), gpu.randn((2, 2), g1)]
    b = [torch.randn((4,), generator=g2), torch.randint(0, 9, (6,), generator=g2), torch.randn((2, 2), generator=g2)]
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert gpu.generator(g1) is g1
    # sample: all values in order when there are few, else k seeded indices
    assert torch.equal(gpu.sample(5, 10, 0), torch.arange(5))
    s = gpu.sample(10_000, 100, 4)
    assert len(s) == 100 and int(s.min()) >= 0 and int(s.max()) < 10_000 and torch.equal(s, gpu.sample(10_000, 100, 4))


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU")
def test_helpers_on_a_gpu():
    dev = gpu.default()
    if not gpu.is_gpu(dev):
        pytest.skip("CELERIS_DEVICE=cpu")
    x = gpu.randn((64, 64), 5, dev)
    assert x.device.type == torch.device(dev).type and torch.equal(x.cpu(), gpu.randn((64, 64), 5))
    with pytest.raises(ValueError):
        gpu.generator(torch.Generator(device=dev))


DRAWS = {"randn", "rand", "randint", "randperm", "normal", "bernoulli", "multinomial", "poisson"}
LIKE = {"randn_like", "rand_like", "randint_like"}
OF_INPUT = {"normal", "bernoulli", "multinomial", "poisson"}       # drawn on the input's device
IN_PLACE = {"normal_", "uniform_", "bernoulli_", "random_", "exponential_", "cauchy_", "log_normal_", "geometric_"}


def _device_draws():
    out = []
    for p in sorted(ROOT.rglob("*.py")):
        if p.name == "gpu.py":
            continue
        for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if not isinstance(n, ast.Call) or not isinstance(n.func, ast.Attribute):
                continue
            name, kw = n.func.attr, {k.arg: k.value for k in n.keywords}
            on_torch = isinstance(n.func.value, ast.Name) and n.func.value.id == "torch"
            cpu = lambda v: isinstance(v, ast.Constant) and v.value == "cpu"          # noqa: E731
            why = None
            if on_torch and name == "Generator":
                d = kw.get("device", n.args[0] if n.args else None)
                why = None if d is None or cpu(d) else "a generator on a device"
            elif on_torch and name in DRAWS and "device" in kw and not cpu(kw["device"]):
                why = "a draw on a device"
            elif on_torch and name in LIKE:
                why = "a draw on another tensor's device"
            elif on_torch and name in OF_INPUT and "generator" not in kw:
                why = "a draw on the input's device without a generator"
            elif name in IN_PLACE and "generator" not in kw:
                why = "an in-place draw without a generator"
            if why:
                out.append(f"{p.relative_to(ROOT.parent)}:{n.lineno}: {why}: {ast.unparse(n)[:100]}")
    return out


def test_no_draws_on_a_device():
    bad = _device_draws()
    assert not bad, "seeded draws go through gpu.randn / gpu.randint / gpu.sample (a CUDA generator's numbers " \
                    "depend on the GPU model):\n" + "\n".join(bad)


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU")
def test_blob_picker_the_same_on_cpu_and_gpu():
    dev = gpu.default()
    if not gpu.is_gpu(dev):
        pytest.skip("CELERIS_DEVICE=cpu")
    rng = np.random.default_rng(0)
    mic, apix, pts, d = _mic(rng)
    c_cpu = pk.blob_auto_candidates(mic, apix, d)
    c_gpu = pk.blob_auto_candidates(mic.to(dev), apix, d)
    assert c_cpu.shape == c_gpu.shape
    np.testing.assert_allclose(c_gpu.null_score, c_cpu.null_score, rtol=1e-3, atol=1e-3)   # the same noise copy
    assert len(c_gpu.score) == len(c_cpu.score)
    # on MPS in position order: two candidates whose scores agree to float32 rounding changed places in the score
    # order there (ranks 900 and 901 of 1,062 candidates); elsewhere the score order itself
    if torch.device(dev).type == "mps":
        oc, og = (np.lexsort(np.round(c.xy_a, 1).T[::-1]) for c in (c_cpu, c_gpu))
    else:
        oc = og = np.arange(len(c_cpu.xy_a))
    np.testing.assert_allclose(c_gpu.xy_a[og], c_cpu.xy_a[oc], atol=1e-3)
    np.testing.assert_allclose(c_gpu.score[og], c_cpu.score[oc], rtol=1e-3, atol=1e-3)
    assert c_gpu.default_threshold == pytest.approx(c_cpu.default_threshold, rel=1e-3)
    assert int((c_gpu.score >= c_gpu.default_threshold).sum()) == int((c_cpu.score >= c_cpu.default_threshold).sum())
    assert c_gpu.null["above"] == c_cpu.null["above"]
