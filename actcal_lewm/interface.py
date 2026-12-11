"""Bounded episode-local affine action-interface residual and frozen-model guards.

Policy-side module only: receives RGB-derived frozen features and logged nominal
commands; never accesses simulator state, perturbation labels, or onset times.
"""

from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
from typing import Dict, Iterable, Sequence

import torch
from torch import nn


def tensor_hashes(model: nn.Module) -> Dict[str, dict]:
    """Compute SHA-256 digests for every state tensor (parameters and buffers)."""
    return {
        name: {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "sha256": sha256(
                value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
            ).hexdigest(),
        }
        for name, value in sorted(model.state_dict().items())
    }


def require_frozen(models: nn.Module | Iterable[nn.Module]) -> None:
    """Assert that every provided module is in eval mode with no gradients."""
    seq = [models] if isinstance(models, nn.Module) else list(models)
    for model in seq:
        if any(m.training for m in model.modules()):
            raise ValueError("All frozen world-model / observer components must be in eval() mode.")
        if any(p.requires_grad or p.grad is not None for p in model.parameters()):
            raise ValueError("Frozen model parameters must remain gradient-free (requires_grad=False).")


class ActionInterfaceResidual(nn.Module):
    """Episode-local bounded affine residual T_phi(u) = clip((I + dW) u + db, -1, 1).

    Supports both 2D action spaces (Push-T, Reacher, Two-Room; 6 scalar parameters,
    norm caps r_w=0.8, r_b=0.5) and 5D action spaces (OGBench Cube; 30 scalar parameters,
    norm caps r_w=1.2, r_b=0.6).

    Before the first episode-local fit (`active=False`), scoring calls bypass the
    transform bit-for-bit so uncalibrated behavior matches the frozen baseline exactly.
    """

    def __init__(
        self,
        dim: int,
        mean: Sequence[float] | torch.Tensor | None = None,
        scale: Sequence[float] | torch.Tensor | None = None,
        *,
        max_dw_norm: float | None = None,
        max_db_norm: float | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"Action dimension must be positive, got {dim}.")
        self.dim = int(dim)
        self.dw = nn.Parameter(torch.zeros((self.dim, self.dim), dtype=torch.float32, device=device))
        self.db = nn.Parameter(torch.zeros(self.dim, dtype=torch.float32, device=device))

        mean_t = (
            torch.zeros(self.dim, dtype=torch.float32, device=device)
            if mean is None
            else torch.as_tensor(mean, dtype=torch.float32, device=device).clone()
        )
        scale_t = (
            torch.ones(self.dim, dtype=torch.float32, device=device)
            if scale is None
            else torch.as_tensor(scale, dtype=torch.float32, device=device).clone()
        )
        if mean_t.shape != (self.dim,) or scale_t.shape != (self.dim,) or not bool(torch.all(scale_t > 0)):
            raise ValueError("mean and scale must match (dim,) with strictly positive scale.")
        self.register_buffer("mean", mean_t)
        self.register_buffer("scale", scale_t)

        # Paper defaults: (0.8, 0.5) for 2D domains, (1.2, 0.6) for 5D Cube
        self.max_dw_norm = float(max_dw_norm if max_dw_norm is not None else (0.8 if self.dim <= 2 else 1.2))
        self.max_db_norm = float(max_db_norm if max_db_norm is not None else (0.5 if self.dim <= 2 else 0.6))
        self.active = False

    @property
    def num_interface_params(self) -> int:
        return self.dim * self.dim + self.dim

    def forward(self, raw_actions: torch.Tensor, *, for_fit: bool = False) -> torch.Tensor:
        """Apply bounded residual map in raw environment coordinates [-1, 1]^d."""
        if raw_actions.ndim < 1 or raw_actions.shape[-1] != self.dim or not raw_actions.is_floating_point():
            raise ValueError(f"Expected floating raw actions with last dim {self.dim}.")
        if not self.active and not for_fit:
            return raw_actions
        x = raw_actions.float()
        y = (x + x @ self.dw.T + self.db).clamp(-1.0, 1.0)
        return y.to(raw_actions.dtype)

    def apply_normalized(self, normalized_actions: torch.Tensor, *, for_fit: bool = False) -> torch.Tensor:
        """Apply T_phi to normalized (possibly chunked) model-input action tensors."""
        if not self.active and not for_fit:
            return normalized_actions
        if normalized_actions.ndim < 1 or normalized_actions.shape[-1] % self.dim != 0:
            raise ValueError(f"Last dimension must be a multiple of action dim {self.dim}.")
        raw = normalized_actions.float().reshape(*normalized_actions.shape[:-1], -1, self.dim) * self.scale + self.mean
        mapped = (self.forward(raw, for_fit=True) - self.mean) / self.scale
        return mapped.reshape(normalized_actions.shape).to(normalized_actions.dtype)

    @torch.no_grad()
    def project_norms_(self) -> None:
        """Project ||dW||_F <= max_dw_norm and ||db||_2 <= max_db_norm in place."""
        for param, bound in ((self.dw, self.max_dw_norm), (self.db, self.max_db_norm)):
            param.mul_((bound / param.norm().clamp_min(1e-12)).clamp(max=1.0))

    def snapshot(self) -> dict:
        return {
            "dw": self.dw.detach().cpu().tolist(),
            "db": self.db.detach().cpu().tolist(),
            "active": bool(self.active),
        }

    def reset(self) -> dict:
        """Hard episode-end reset verified byte-for-byte against positive zero."""
        with torch.no_grad():
            self.dw.zero_()
            self.db.zero_()
        self.dw.grad = None
        self.db.grad = None
        self.active = False
        for param in (self.dw, self.db):
            raw_bytes = param.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
            if raw_bytes != b"\x00" * (4 * param.numel()):
                raise RuntimeError("ActionInterfaceResidual failed byte-for-byte zero reset.")
        return self.snapshot()


@contextmanager
def scoring_only(model: nn.Module, interface: ActionInterfaceResidual):
    """Wrap `model.get_cost` so candidate scoring sees T_phi(U) while CEM keeps nominal U."""
    if not interface.active:
        yield
        return
    original = model.get_cost
    had_attr = "get_cost" in vars(model)

    def calibrated(info, action_candidates):
        rescored = interface.apply_normalized(action_candidates, for_fit=False)
        return original(info, rescored)

    model.get_cost = calibrated
    try:
        yield
    finally:
        if had_attr:
            model.get_cost = original
        else:
            del model.get_cost
