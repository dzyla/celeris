# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Point groups: Cn / Dn / T / O / I operators are rotation groups of the right order (CPU, instant)."""
import pytest
import torch

from celeris.abinitio import symmetry_ops


@pytest.mark.parametrize("sym,order", [("C1", 1), ("C8", 8), ("D2", 4), ("D7", 14), ("T", 12), ("O", 24), ("I", 60),
                                       ("I1", 60), ("I3", 60), ("I4", 60)])
def test_group_order_and_closure(sym, order):
    ops = symmetry_ops(sym).double()
    assert len(ops) == order
    assert torch.allclose(ops @ ops.transpose(1, 2), torch.eye(3, dtype=ops.dtype).expand_as(ops), atol=1e-5)
    assert torch.allclose(torch.linalg.det(ops), torch.ones(order, dtype=ops.dtype), atol=1e-5)
    prod = (ops[:, None] @ ops[None]).reshape(-1, 3, 3)
    d = (prod[:, None] - ops[None]).abs().amax((2, 3))           # every product is one of the operators
    assert bool((d.min(1).values < 1e-4).all())


def test_relion_axes():
    """RELION's frames: T a 3-fold on z, O a 4-fold on z, I (I2) a 2-fold on z and a 5-fold in the x-z plane."""
    def has(sym, axis, deg):
        k = torch.tensor(axis, dtype=torch.float64)
        k = k / k.norm()
        a = torch.deg2rad(torch.tensor(deg, dtype=torch.float64))
        K = torch.tensor([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], dtype=torch.float64)
        R = torch.eye(3, dtype=torch.float64) + torch.sin(a) * K + (1 - torch.cos(a)) * (K @ K)
        return bool(((symmetry_ops(sym).double() - R).abs().amax((1, 2)) < 1e-4).any())
    assert has("T", (0, 0, 1), 120) and has("O", (0, 0, 1), 90) and has("I", (0, 0, 1), 180)
    assert has("I", (0.525731112, 0, 0.850650808), 72) and has("I1", (1, 0, 0), 180)


# Two operators of each group as relion_refine --sym G --print_symmetry_ops prints them (RELION 5.0; R(i) numbers in the
# comments): together they generate the group, so with the order checked above our operators are RELION's, set for set
RELION_GENERATORS = {
    "C4": ([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], [[-1, 0, 0], [0, -1, 0], [0, 0, 1]]),                       # R(2), R(3)
    "D2": ([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], [[1, 0, 0], [0, -1, 0], [0, 0, -1]]),                      # R(2), R(3)
    "D7": ([[0.62349, 0.781832, 0], [-0.781832, 0.62349, 0], [0, 0, 1]], [[1, 0, 0], [0, -1, 0], [0, 0, -1]]),  # R(2), R(8)
    "T": ([[-0.5, 0.866025, 0], [-0.866025, -0.5, 0], [0, 0, 1]],
          [[-1, 0, 0], [0, 0.33333, 0.94281], [0, 0.94281, -0.33333]]),                                    # R(2), R(4)
    "O": ([[0, 1, 0], [0, 0, 1], [1, 0, 0]], [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]),                          # R(2), R(4)
    "I1": ([[1, 0, 0], [0, -1, 0], [0, 0, -1]],
           [[0.80902, -0.5, -0.30902], [0.5, 0.30902, 0.80902], [-0.30902, -0.80902, 0.5]]),               # R(2), R(3)
    "I2": ([[-1, 0, 0], [0, -1, 0], [0, 0, 1]],
           [[0.5, 0.80902, 0.30902], [-0.80902, 0.30902, 0.5], [0.30902, -0.5, 0.80902]]),                 # R(2), R(3)
    "I3": ([[-0.44721, 0, -0.89443], [0, -1, 0], [-0.89443, 0, 0.44721]],
           [[0.309017, 0.951057, 0], [-0.951057, 0.309017, 0], [0, 0, 1]]),                                 # R(2), R(3)
    "I4": ([[-0.44721, 0, 0.89443], [0, -1, 0], [0.89443, 0, 0.44721]],
           [[0.8618, 0.42533, 0.27639], [-0.42533, 0.30902, 0.85065], [0.27639, -0.85065, 0.44721]]),      # R(2), R(3)
}


@pytest.mark.parametrize("sym", sorted(RELION_GENERATORS) + ["I"])
def test_operators_are_relions(sym):
    """Our operators of each group are RELION's (its printed matrices, 5 - 6 digits): the two generators are among
    ours and generate a group of our order (I = I2)."""
    ops = symmetry_ops(sym).double()
    gens = [torch.tensor(g, dtype=torch.float64) for g in RELION_GENERATORS["I2" if sym == "I" else sym]]
    for g in gens:
        assert float((ops - g).abs().amax((1, 2)).min()) < 2e-4, f"{sym}: RELION's operator {g.tolist()} is not ours"
    group = [torch.eye(3, dtype=torch.float64)]
    i = 0
    while i < len(group) and len(group) <= len(ops):
        for g in gens:
            m = g @ group[i]
            if not any(float((m - o).abs().max()) < 2e-3 for o in group):
                group.append(m)
        i += 1
    assert len(group) == len(ops)


def test_unknown_symmetry():
    with pytest.raises(ValueError):
        symmetry_ops("X3")
