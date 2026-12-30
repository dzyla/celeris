# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""RDKit is a default dependency (restraints for a SMILES / SDF / MOL2): declared in pyproject.toml and the container
constraints, credited in NOTICE, never imported by `import celeris` (the dashboard starts in well under a second more
without it), and it makes restraints on every platform the CPU tests run on (Linux, Windows, macOS): no test below skips."""
from __future__ import annotations

import os
import subprocess
import sys
import tomllib

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def _read(*p):
    with open(os.path.join(ROOT, *p), encoding="utf-8") as f:
        return f.read()


def test_rdkit_is_a_default_dependency_and_its_extra_stays_for_old_install_lines():
    cfg = tomllib.loads(_read("pyproject.toml"))["project"]
    assert "rdkit" in cfg["dependencies"]
    assert cfg["optional-dependencies"]["ligands"] == []              # pip install celeris[ligands] still works
    for name in ("constraints-cu126.txt", "constraints-cu132.txt"):
        pins = [ln.split("==")[0] for ln in _read("container", name).splitlines() if "==" in ln]
        assert "rdkit" in pins, name
    assert "RDKit" in _read("celeris", "licenses", "NOTICE") and "BSD 3-Clause" in _read("celeris", "licenses", "NOTICE")


def test_importing_celeris_does_not_import_rdkit():
    code = (f"import sys; sys.path.insert(0, {os.path.abspath(ROOT)!r}); import celeris, celeris.api, celeris.jobs, celeris.ligandcif, celeris.ligandrestraints, celeris.modelligand;"
            "print('rdkit' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8",
                         cwd=ROOT, env={**os.environ, "PYTHONPATH": ROOT, "CELERIS_DEVICE": "cpu"}, timeout=300)
    assert out.returncode == 0, out.stderr[-500:]
    assert out.stdout.strip().endswith("False")


def test_a_smiles_gives_restraints_on_this_platform(tmp_path):
    """Imports without a skip, embeds, optimises, writes a dictionary as UTF-8 under a folder with a non-ASCII name and
    reads it back: the portable path of the whole feature."""
    import rdkit                                                       # noqa: F401  (a missing install fails here)
    from celeris import ligandcif as lc
    E = lc.from_rdkit(lc.rdkit_mol(smiles="CC(=O)Nc1ccc(O)cc1"), "PAR", conformers=2)
    assert lc.validate(E)["ok"] and len(E["atoms"]) == 20
    d = tmp_path / "ligänd ŕestraints"
    d.mkdir()
    path = d / "PAR.cif"
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(lc.write(E))
    with open(path, encoding="utf-8") as f:
        back = lc.parse(f.read())["PAR"]
    assert back["atoms"] == E["atoms"] and lc.validate(back)["ok"]
