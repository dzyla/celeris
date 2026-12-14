# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""No dataclass in the package declares a field twice (no GPU). A repeated annotation silently replaces the first
default: DensityModifySettings once carried final_filter_extend twice, and the second (True) won over the measured
default (False)."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "celeris"


def _is_dataclass(node: ast.ClassDef) -> bool:
    for d in node.decorator_list:
        f = d.func if isinstance(d, ast.Call) else d
        name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
        if name == "dataclass":
            return True
    return False


def test_no_dataclass_field_is_declared_twice():
    bad = []
    for p in sorted(ROOT.rglob("*.py")):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and _is_dataclass(node):
                seen = set()
                for st in node.body:
                    if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
                        if st.target.id in seen:
                            bad.append(f"{p.relative_to(ROOT.parent)}:{st.lineno} {node.name}.{st.target.id}")
                        seen.add(st.target.id)
    assert not bad, bad
