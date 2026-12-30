# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The native install's pins (installer.PINS / write_pins): every dependency pinned to the container image's tested set,
read from the container's own constraints file so the two cannot drift."""
import os
import re
import tomllib

import pytest

from celeris import installer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _names(requirements) -> list[str]:
    """Package names of requirement strings; direct references ("name @ URL", pinned by their URL) left out."""
    out = []
    for r in requirements:
        if "@" in r.split(";", 1)[0]:
            continue
        out.append(installer.canonical(re.match(r"\s*([A-Za-z0-9._-]+)", r).group(1)))
    return out


def test_every_dependency_of_pyproject_is_pinned_in_the_tested_set():
    """A dependency added to pyproject.toml without the container's constraints file made again would be installed at
    its newest version by every native install: this fails first."""
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        project = tomllib.load(f)["project"]
    deps = _names(project["dependencies"])
    for extra in project.get("optional-dependencies", {}).values():
        deps += _names(extra)
    pins = installer.read_pins(os.path.join(ROOT, installer.PINS))
    missing = sorted(d for d in deps if d not in pins)
    assert not missing, f"pyproject.toml dependencies missing from {installer.PINS}: {missing}"
    for path in installer.TESTED:
        assert installer.read_pins(os.path.join(ROOT, path)).get("torch"), path


def test_every_pin_satisfies_pyproject():
    """A pyproject.toml requirement raised (numpy>=X) without the constraints file made again would make the native
    install unresolvable: each pinned version must satisfy every requirement on it."""
    req = pytest.importorskip("packaging.requirements")
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        project = tomllib.load(f)["project"]
    pins = installer.read_pins(os.path.join(ROOT, installer.PINS))
    bad = []
    for r in list(project["dependencies"]) + [x for e in project.get("optional-dependencies", {}).values() for x in e]:
        r = req.Requirement(r)
        if r.url:
            continue
        pin = pins.get(installer.canonical(r.name))
        if pin and r.specifier and not r.specifier.contains(pin.split("==", 1)[1].split("+")[0], prereleases=True):
            bad.append(f"{r} vs {pin}")
    assert not bad, f"{installer.PINS} pins versions pyproject.toml does not allow: {bad}"


def test_pins_are_the_container_file_without_the_pytorch_build():
    """The install's pins are the container file's lines, PyTorch / Triton / CUDA libraries left out (the build's own),
    nothing added: the same versions as the image."""
    pins = installer.read_pins(os.path.join(ROOT, installer.PINS))
    torch = pins["torch"].split("==", 1)[1]
    lines = installer.pin_lines(ROOT, torch)
    build_side = {n for n in pins if re.match(r"^(torch|triton|nvidia-.*|cuda-.*)$", n)}
    assert {"torch", "triton"} <= build_side
    assert sorted(lines) == sorted(v for n, v in pins.items() if n not in build_side)
    for name in ("numpy", "fastapi", "uvicorn", "starlette", "mcp", "tifffile", "sympy", "networkx"):
        assert pins[name] in lines


def test_pytorch_requirements_pinned_only_under_a_tested_pytorch():
    """cu128's PyTorch 2.11 (no image tested it) gets the pins without PyTorch's own requirements, which its index chose;
    2.15.0 (main image) and 2.14.1 (-cu126 image) get them all."""
    for version in ("2.15.0+cu132", "2.15.0+cpu", "2.15.0", "2.14.1+cu126"):
        assert any(ln.startswith("sympy==") for ln in installer.pin_lines(ROOT, version)), version
    for version in ("2.11.0+cu128", "2.7.1+cu118", ""):
        lines = installer.pin_lines(ROOT, version)
        assert not any(installer.canonical(ln.split("==")[0]) in installer.TORCH_REQUIRES for ln in lines), version
        assert any(ln.startswith("numpy==") for ln in lines), version


def test_write_pins_reads_pytorch_from_its_constraint(tmp_path):
    """write_pins without a version takes PyTorch's from torch-constraint.txt; an app without the container file gets
    PyTorch's pin only (an older checkout)."""
    prefix = tmp_path / "p"
    (prefix / "app" / "container").mkdir(parents=True)
    (prefix / "env").mkdir()
    for path in installer.TESTED:
        (prefix / "app" / path).write_text(open(os.path.join(ROOT, path), encoding="utf-8").read(), encoding="utf-8")
    (prefix / "env" / "torch-constraint.txt").write_text("torch==2.15.0+cu132\n", encoding="utf-8")
    text = open(installer.write_pins(str(prefix)), encoding="utf-8").read().splitlines()
    assert text[0] == "torch==2.15.0+cu132" and "numpy==2.5.5" in text and not any(ln.startswith("triton") for ln in text)
    empty = tmp_path / "q"
    (empty / "env").mkdir(parents=True)
    assert open(installer.write_pins(str(empty), "2.15.0+cpu"), encoding="utf-8").read() == "torch==2.15.0+cpu\n"


def test_an_images_build_gets_its_cuda_libraries_pinned(tmp_path):
    """The native install of an image's own PyTorch build (cu132 + 2.15.0, cu126 + 2.14.1) pins triton / nvidia-* /
    cuda-* to that image's versions in the PyTorch step (a CUDA install on a cluster had 4 of them newer); any other
    build or version: none (its wheel chooses)."""
    from types import SimpleNamespace
    for index, path in installer.BUILD_PINS.items():
        pins = installer.read_pins(os.path.join(ROOT, path))
        version = pins["torch"].split("==", 1)[1].split("+", 1)[0]
        lines = installer.build_pin_lines(ROOT, index, f"torch=={version}")
        assert pins["triton"] in lines and not any(ln.startswith("torch==") for ln in lines)
        assert sorted(lines) == sorted(v for n, v in pins.items()
                                       if n != "torch" and re.match(r"^(triton|nvidia-.*|cuda-.*)$", n)), index
        assert all(not ln.startswith(("numpy", "fastapi")) for ln in lines)
    assert installer.build_pin_lines(ROOT, "cu132", "torch==2.14.1") == []
    assert installer.build_pin_lines(ROOT, "cu128", "torch==2.11.0") == []
    assert installer.build_pin_lines(ROOT, "cpu", "torch==2.15.0") == []
    assert installer.build_pin_lines(ROOT, "cu132", "torch") == []
    prefix = tmp_path / "my install"
    f = installer.write_build_pins(str(prefix), installer.build_pin_lines(ROOT, "cu132", "torch==2.15.0"))
    cmd = installer.torch_command(str(prefix), "uv", SimpleNamespace(index="cu132"), "torch==2.15.0", (), f)
    i = cmd.index("--constraint")
    assert cmd[i + 1] == os.path.join("env", installer.BUILD_OUT) and "--index-url" in cmd
    assert installer.write_build_pins(str(prefix), []) is None and not os.path.exists(f)
    assert "--constraint" not in installer.torch_command(str(prefix), "uv", SimpleNamespace(index="cu128"), "torch")
    text = open(installer.write_pins(str(prefix), "2.15.0+cu132", ROOT, ["triton==3.9.0"]), encoding="utf-8").read()
    assert "triton==3.9.0\n" in text and text.startswith("torch==2.15.0+cu132\n")
