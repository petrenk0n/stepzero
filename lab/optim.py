"""Muon optimizer (Newton-Schulz orthogonalized momentum) + hybrid AdamW builder."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Orthogonalize 2D gradient matrix G via 5th-order Newton-Schulz iteration."""
    assert g.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    use_bf16 = g.device.type == "cuda" and torch.cuda.is_bf16_supported()
    x = g.bfloat16() if use_bf16 else g.float()
    if g.size(0) > g.size(1):
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if g.size(0) > g.size(1):
        x = x.T
    return x


class Muon(torch.optim.Optimizer):
    """Muon for 2D hidden Transformer weight matrices (Keller Jordan et al.)."""

    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
    ) -> None:
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(g)
                buf = state["buf"]
                buf.mul_(beta).add_(g)
                # Nesterov lookahead before orthogonalization
                g_nesterov = g.add(buf, alpha=beta)
                update = zeropower_via_newtonschulz5(g_nesterov, steps=ns_steps)
                # Aspect-ratio RMS scaling keeps update scale consistent across matrix shapes
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                if wd > 0:
                    p.mul_(1.0 - lr * wd)
                p.add_(update.to(p.dtype), alpha=-lr * scale)
        return loss


def warmup_cosine(step: int, steps: int, warmup_div: int = 10) -> float:
    """Learning-rate multiplier for step 1..steps: linear warmup over the first
    steps / warmup_div steps, then cosine decay from 1.0 to 0.1."""
    warmup = max(1, steps // warmup_div)
    if step <= warmup:
        return step / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return 0.1 + 0.45 * (1.0 + math.cos(math.pi * progress))


GATE_LR_MULT = 30.0  # stream-mixing weights and loop gates train this much faster than weights


def build_optimizers(
    model: nn.Module,
    name: str = "adamw",
    lr: float = 6e-4,
    muon_lr: float = 0.02,
    weight_decay: float = 0.1,
) -> list[torch.optim.Optimizer]:
    """Build AdamW or hybrid Muon (2D block matrices) + AdamW (embeddings/norms/head)."""
    seen: set[int] = set()
    decay, no_decay, muon_params, gates = [], [], [], []

    for pname, p in model.named_parameters():
        if not p.requires_grad or p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        if "mix_" in pname or pname == "loop_gate":
            # A handful of scalars that steer whole streams or loop passes. At the weight
            # learning rate they would barely move in a short run.
            gates.append(p)
            continue
        is_block_matrix = (
            p.ndim == 2
            and pname.startswith("blocks.")
            and "norm" not in pname
            and "router" not in pname
        )
        if name == "muon" and is_block_matrix:
            muon_params.append(p)
        elif p.ndim >= 2 and "emb" not in pname and "lm_head" not in pname:
            decay.append(p)
        else:
            no_decay.append(p)

    fused = torch.cuda.is_available()
    adamw = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
            *([{"params": gates, "weight_decay": 0.0, "lr": lr * GATE_LR_MULT}] if gates else []),
        ],
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=fused,
    )
    if name == "muon" and muon_params:
        muon = Muon(muon_params, lr=muon_lr, momentum=0.95, weight_decay=0.01)
        return [muon, adamw]
    return [adamw]
