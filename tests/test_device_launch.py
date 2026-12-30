# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Work on a GPU that is not the current device (a job run inline with gpus = another card while every card is
visible): Triton kernels and PyTorch's in-place conj_physical_ launch on the CURRENT device, so they leave the
tensor unchanged or read another card's memory ("an illegal memory access": SubtomoRefine in sta3d._prepare).
Static checks, no GPU: every Triton launch goes through gpu.launch(kernel, grid, device), every in-place conjugation
through gpu.conj_. tests/test_tomo_tm.py::test_kernels_on_a_gpu_that_is_not_current and
scripts/sta3d_multigpu_check.py check the results on two GPUs."""
import ast
import pathlib

import pytest

from celeris import gpu

ROOT = pathlib.Path(__file__).resolve().parents[1] / "celeris"


def _modules():
    return [(p, ast.parse(p.read_text(encoding="utf-8"))) for p in sorted(ROOT.rglob("*.py"))
            if "__pycache__" not in p.parts]                    # package parts too (celeris/livesession/...)


KERNEL_MODULES = ("splat", "tm2d", "tm2d_search", "tomo_tm")    # the modules that hold Triton kernels


def _subscript_root(node):
    """The expression a chain of subscripts starts from: _K for _K["a"][grid], self._kern for self._kern[grid]."""
    while isinstance(node, ast.Subscript):
        node = node.value
    return node


def launch_sites(src: str, name: str = "module.py") -> list[int]:
    """Lines that call a subscripted expression the way a Triton kernel is launched, kernel[grid](...), outside
    gpu.launch. In a module that mentions triton: every X[...](...) call, whatever X is (a module-level @triton.jit
    function, a built kernel, self._kern, a dict of kernels, an alias): nothing in those modules calls a subscript for
    any other reason. In a module that imports one of KERNEL_MODULES: such calls on a name imported from it or on an
    attribute of it (splat._K["x"][grid]), since its other subscript calls (abinitio's start["views"](...)) are not
    launches. gpu.py itself (gpu.launch) is exempt."""
    if name == "gpu.py":
        return []
    tree = ast.parse(src)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Subscript)]
    if "triton" in src:
        return sorted(n.lineno for n in calls)
    mods, imported = set(), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.level >= 1:
            for a in n.names:
                if n.module in KERNEL_MODULES:                                  # from .splat import _K
                    imported.add(a.asname or a.name)
                elif n.module is None and a.name in KERNEL_MODULES:             # from . import splat
                    mods.add(a.asname or a.name)
        elif isinstance(n, ast.ImportFrom) and n.module == "celeris":
            mods |= {a.asname or a.name for a in n.names if a.name in KERNEL_MODULES}
    out = []
    for n in calls:
        r = _subscript_root(n.func)
        while isinstance(r, ast.Attribute) and not (isinstance(r.value, ast.Name) and r.value.id in mods):
            r = r.value
        if (isinstance(r, ast.Name) and r.id in imported) or \
                (isinstance(r, ast.Attribute) and isinstance(r.value, ast.Name) and r.value.id in mods):
            out.append(n.lineno)
    return sorted(out)


def test_triton_launches_go_through_gpu_launch():
    bad = []
    for p, _tree in _modules():
        rel = p.relative_to(ROOT).as_posix()
        bad += [f"{rel}:{ln}" for ln in launch_sites(p.read_text(encoding="utf-8"), rel)]
    assert not bad, "Triton kernels launched without gpu.launch (they would run on the current device):\n" + \
        "\n".join(bad)


LAUNCHES = {   # probes (each a way to write a new launch) and controls
    "module-level @triton.jit by its own name": (
        "import triton\n" "@triton.jit\ndef _scale_kernel(x, n):\n    pass\n"
        "def f(x):\n    _scale_kernel[(4,)](x, 3)\n", [6]),
    "builder not named *kernel*": (
        "import triton\ndef f(x):\n    k = _build_rot()\n    k[(4,)](x)\n", [4]),
    "kernel held on an object": (
        "import triton\nclass S:\n    def f(self, x):\n        self._kern[(4,)](x)\n", [4]),
    "dict of kernels": (
        "import triton\nKERNELS = {}\ndef f(x):\n    KERNELS['a'][(4,)](x)\n", [4]),
    "alias": (
        "import triton\ndef f(x):\n    kern = _rotate_kernel()\n    k2 = kern\n    k2[(4,)](x)\n", [5]),
    "splat's table, imported": (
        "from .splat import _K\ndef f(x):\n    _K['insert'][(4,)](x)\n", [3]),
    "splat's table through the module": (
        "from . import gpu, splat\ndef f(x):\n    splat._K['insert'][(4,)](x)\n", [3]),
    "through gpu.launch (allowed)": (
        "import triton\ndef f(x):\n    gpu.launch(_K['insert'], (4,), x.device)(x)\n", []),
    "another module's dict of functions (allowed)": (
        "from . import gpu, splat\ndef f(start, A):\n    start['views'](A)\n", []),
}


@pytest.mark.parametrize("case", list(LAUNCHES))
def test_launch_sites_finds_every_way_of_launching(case):
    src, want = LAUNCHES[case]
    assert launch_sites(src) == want


def test_in_place_conj_only_in_gpu_conj():
    bad = []
    for p, tree in _modules():
        for n in ast.walk(tree):
            if isinstance(n, ast.Attribute) and n.attr == "conj_physical_":
                fn = next((f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name == "conj_"
                           and f.lineno <= n.lineno <= f.end_lineno), None)
                if not (p.relative_to(ROOT).as_posix() == "gpu.py" and fn is not None):
                    bad.append(f"{p.relative_to(ROOT).as_posix()}:{n.lineno}")
    assert not bad, "in-place conj_physical_ outside gpu.conj_ (launches on the current device):\n" + "\n".join(bad)


def test_launch_enters_the_tensors_device(monkeypatch):
    seen = []

    class Use:
        def __init__(self, dev):
            self.dev = dev

        def __enter__(self):
            seen.append(("in", self.dev))

        def __exit__(self, *e):
            seen.append(("out", self.dev))

    class Kernel:
        def __getitem__(self, grid):
            def run(*a, **k):
                seen.append(("run", grid, a, k))
                return "done"
            return run

    monkeypatch.setattr(gpu, "use", Use)
    assert gpu.launch(Kernel(), (3, 1), "cuda:1")(5, BLOCK=8) == "done"
    assert seen == [("in", "cuda:1"), ("run", (3, 1), (5,), {"BLOCK": 8}), ("out", "cuda:1")]


def test_conj_on_the_cpu():
    import torch
    z = torch.tensor([1 + 2j, -3 - 1j], dtype=torch.complex64)
    assert gpu.conj_(z) is z and torch.equal(z, torch.tensor([1 - 2j, -3 + 1j], dtype=torch.complex64))
