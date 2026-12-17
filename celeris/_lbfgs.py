# Copyright (c) 2026 Dawid Zyla and Eric Alcaide. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""One-shot strong-Wolfe L-BFGS with device-resident curvature coefficients."""

from collections.abc import Callable, Sequence
from collections import deque
import os

import torch

from . import gpu


def _direction(
    grad: torch.Tensor, history: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    scale: torch.Tensor | float,
) -> torch.Tensor:
    # Passing a CUDA scalar as add_(alpha=...) synchronizes at each pair.
    # addcmul_ keeps the same multiply-add order without reading it back.
    q = -grad
    alphas = []
    for step, delta, rho in reversed(history):
        alpha = step.dot(q) * rho
        q.addcmul_(delta, -alpha)
        alphas.append(alpha)
    q.mul_(scale)
    for (step, delta, rho), alpha in zip(history, reversed(alphas)):
        q.addcmul_(step, alpha - delta.dot(q) * rho)
    return q


def _capture_update(grad: torch.Tensor, history: Sequence[tuple], scale: torch.Tensor) -> Callable | None:
    """Slide a full history in place so graph replays see stable addresses."""
    slots = list(history)
    inputs = [torch.empty_like(x) for x in (grad, scale, *slots[-1])]

    def update() -> torch.Tensor:
        for dst, src in zip(slots, slots[1:] + [inputs[2:]]):
            for a, b in zip(dst, src):
                a.copy_(b)
        return _direction(inputs[0], slots, inputs[1])

    replay = gpu.capture_tensor(grad.device, update)

    def apply(g: torch.Tensor, h: torch.Tensor, pair: tuple) -> torch.Tensor:
        for dst, src in zip(inputs, (g, h, *pair)):
            dst.copy_(src)
        return replay()

    return apply


@torch.no_grad()
def minimize(opt: torch.optim.LBFGS, closure: Callable) -> None:
    """Run a fresh motion fit once. The optimizer and its history are then discarded."""
    p = opt.param_groups[0]
    device = p["params"][0].device
    # The trial evaluation and line search use private PyTorch methods.
    # Other releases keep their own evaluation budget and stopping rules.
    if (not gpu.sm80_or_newer(device) or torch.__version__.split(".")[:2] != ["2", "11"]
            or os.environ.get("CELERIS_CUDA_LBFGS", "1") != "1" or gpu.stream_capturing()
            or p["max_iter"] < 12 or p["line_search_fn"] != "strong_wolfe" or opt.state
            or any(t.dtype != torch.float32 for t in p["params"])):
        opt.step(closure)
        return
    from torch.optim.lbfgs import _strong_wolfe

    closure = torch.enable_grad()(closure)

    def trial(origin: list[torch.Tensor], length: float | torch.Tensor, direction: torch.Tensor) -> tuple:
        return opt._directional_evaluate(closure, origin, length, direction)

    loss = float(closure())
    grad = opt._gather_flat_grad()
    history = deque(maxlen=p["history_size"])
    scale = 1.
    remaining = p["max_eval"] - 1
    tol = p["tolerance_change"]
    if grad.abs().max() <= p["tolerance_grad"]:
        return
    length = min(1., 1. / grad.abs().sum()) * p["lr"]
    replay = None
    can_capture = p["max_iter"] > p["history_size"] + 8
    direction = -grad
    for i in range(p["max_iter"]):
        slope = grad.dot(direction)
        if slope > -tol:
            break
        previous, old_grad = loss, grad
        origin = opt._clone_param()
        loss, grad, length, calls = _strong_wolfe(
            trial, origin, length, direction, loss, grad, slope, max_ls=remaining)
        del origin
        opt._add_grad(length, direction)
        remaining -= calls
        if (i + 1 == p["max_iter"] or remaining <= 0 or abs(loss - previous) < tol
                or grad.abs().max() <= p["tolerance_grad"]):
            break
        step = direction.mul_(length)
        if step.abs().max() <= tol:
            break
        delta = grad - old_grad
        del old_grad
        curvature = delta.dot(step)
        length = p["lr"]
        if curvature > 1e-10:
            pair = step, delta, 1. / curvature
            scale = curvature / delta.dot(delta)
            if can_capture and len(history) == history.maxlen:
                can_capture = False
                with gpu.optional_kernel("L-BFGS history graph", fallback_on_oom=True):
                    replay = _capture_update(grad, history, scale)
            if replay is not None:
                direction = replay(grad, scale, pair)
                del pair, step, delta
                continue
            history.append(pair)
        direction = _direction(grad, history, scale)
