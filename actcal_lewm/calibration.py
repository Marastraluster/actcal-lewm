"""Episode-local test-time calibration session with surprise guard and optional gating."""

from __future__ import annotations

from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
import math
from typing import Callable, Optional

import torch
from torch import nn
from torch.nn import functional as F

from .interface import ActionInterfaceResidual, require_frozen


@dataclass(frozen=True)
class CalibrationConfig:
    """Hyperparameters matching the locked paper protocol."""

    adam_steps: int = 25
    lr: float = 0.05
    reg_weight: float = 0.01
    min_windows: int = 2
    max_windows: int = 6
    # Single-window impulse exclusion threshold q_99 (None disables single-window exclusion)
    impulse_q99: Optional[float] = None
    # Two-window adjacent-pair gate threshold q_95 (None runs Always mode)
    pair_gate_q95: Optional[float] = None


def cosine_surprise(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Mean cosine discrepancy 1 - cos(pred, target) over tokens (patch or CLS)."""
    p = F.normalize(pred.float(), dim=-1, eps=1e-6)
    y = F.normalize(target.float(), dim=-1, eps=1e-6)
    score = float((1.0 - (p * y).sum(dim=-1).clamp(-1.0, 1.0)).mean().item())
    if not (math.isfinite(score) and score >= 0.0):
        raise ValueError(f"Non-finite or negative surprise score: {score}")
    return score


class OnlineInterfaceCalibrator:
    """Fits only ActionInterfaceResidual (phi) from recent frozen RGB transition windows.

    Args:
        frozen_models: Frozen world-model / observer modules verified immutable before and after fit.
        interface: ActionInterfaceResidual instance holding only (dW, db).
        predict_next: Callable `(z_prev, mapped_actions) -> z_pred_next` preserving gradient wrt `mapped_actions`.
        predict_unadapted: Optional callable `(z_prev, nominal_actions) -> z_pred_next` for surprise screening.
            Defaults to `predict_next` with nominal (unadapted) actions.
        config: CalibrationConfig specifying Adam steps, buffer bounds, q_99 impulse guard, and optional q_95 gate.
        actions_are_normalized: Set True when `actions` passed to `observe()` are already normalized model inputs
            (as in Push-T and Cube patch observers); False when `actions` are raw primitive commands (Reacher / Two-Room).
    """

    def __init__(
        self,
        frozen_models: nn.Module | list[nn.Module],
        interface: ActionInterfaceResidual,
        predict_next: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        *,
        predict_unadapted: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
        config: CalibrationConfig = CalibrationConfig(),
        actions_are_normalized: bool = True,
    ) -> None:
        require_frozen(frozen_models)
        self._frozen_models = frozen_models
        self.interface = interface
        self._predict_next = predict_next
        self._predict_unadapted = predict_unadapted or predict_next
        self.config = config
        self.actions_are_normalized = bool(actions_are_normalized)

        self._prev_feat: Optional[torch.Tensor] = None
        self._windows: deque[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = deque(maxlen=config.max_windows)
        self._recent_scores: deque[float] = deque(maxlen=2)
        self._clean_since_last_event: int = 0

    def observe(self, feat: torch.Tensor, issued_actions: Optional[torch.Tensor]) -> dict:
        """Process one completed five-step replanning boundary and optionally refit phi."""
        if torch.is_inference_mode_enabled():
            raise RuntimeError("Call observe() outside torch.inference_mode().")

        curr = feat.detach().float().clone()
        if not bool(curr.isfinite().all()):
            raise ValueError("Non-finite visual feature passed to calibrator.")

        if self._prev_feat is None:
            if issued_actions is not None:
                raise ValueError("No issued commands may precede the reset observation.")
            self._prev_feat = curr
            return {
                "score": None,
                "impulse_excluded": False,
                "pair_mean": None,
                "updated": False,
                "fit_windows": 0,
                "optimizer_steps": 0,
            }

        if issued_actions is None or not bool(issued_actions.isfinite().all()):
            raise ValueError("Expected finite issued nominal action block after reset.")
        act = issued_actions.detach().float().clone()

        score: Optional[float] = None
        impulse_excluded = False
        pair_mean: Optional[float] = None

        need_score = (self.config.impulse_q99 is not None) or (self.config.pair_gate_q95 is not None)
        if need_score:
            with torch.no_grad():
                pred_unadapted = self._predict_unadapted(self._prev_feat, act)
                score = cosine_surprise(pred_unadapted, curr)

        if self.config.impulse_q99 is not None and score is not None and score > self.config.impulse_q99:
            impulse_excluded = True
            self._windows.clear()
            self._recent_scores.clear()
            self._clean_since_last_event = 0
            self._prev_feat = curr
            return {
                "score": score,
                "impulse_excluded": True,
                "pair_mean": None,
                "updated": False,
                "fit_windows": 0,
                "optimizer_steps": 0,
            }

        self._windows.append((self._prev_feat, act, curr))
        self._prev_feat = curr
        self._clean_since_last_event += 1
        if score is not None:
            self._recent_scores.append(score)

        eligible = len(self._windows) >= self.config.min_windows
        if self.config.impulse_q99 is not None:
            # Push-T rule: require at least min_windows clean transitions since last fit/exclusion
            eligible = eligible and (self._clean_since_last_event >= self.config.min_windows)

        should_fit = False
        if eligible:
            if self.config.pair_gate_q95 is not None:
                if len(self._recent_scores) == 2:
                    pair_mean = 0.5 * (self._recent_scores[0] + self._recent_scores[1])
                    should_fit = pair_mean > self.config.pair_gate_q95
            else:
                should_fit = True

        if not should_fit:
            return {
                "score": score,
                "impulse_excluded": False,
                "pair_mean": pair_mean,
                "updated": False,
                "fit_windows": len(self._windows),
                "optimizer_steps": 0,
            }

        fit_report = self.fit()
        if self.config.impulse_q99 is not None:
            self._clean_since_last_event = 0
        return {
            "score": score,
            "impulse_excluded": False,
            "pair_mean": pair_mean,
            "updated": True,
            "fit_windows": len(self._windows),
            "optimizer_steps": self.config.adam_steps,
            "fit": fit_report,
        }

    def fit(self) -> dict:
        """Run 25 warm-started projected Adam steps on phi = (dW, db) only."""
        require_frozen(self._frozen_models)
        if not (self.config.min_windows <= len(self._windows) <= self.config.max_windows):
            raise ValueError(f"Expected {self.config.min_windows}..{self.config.max_windows} windows.")

        starts, acts, targets = (torch.cat(v, dim=0) for v in zip(*self._windows, strict=True))
        iface = self.interface
        opt = torch.optim.Adam((iface.dw, iface.db), lr=self.config.lr)

        if starts.is_cuda:
            from torch.nn.attention import SDPBackend, sdpa_kernel
            backend = sdpa_kernel(SDPBackend.MATH)
        else:
            backend = nullcontext()

        def data_loss() -> torch.Tensor:
            mapped = (
                iface.apply_normalized(acts, for_fit=True)
                if self.actions_are_normalized
                else iface.forward(acts, for_fit=True)
            )
            pred = self._predict_next(starts, mapped).float()
            return (pred - targets).square().mean() + (1.0 - F.cosine_similarity(pred, targets, dim=-1)).mean()

        loss_before = 0.0
        with backend, torch.enable_grad():
            for step in range(self.config.adam_steps):
                opt.zero_grad(set_to_none=True)
                ev_loss = data_loss()
                if step == 0:
                    loss_before = float(ev_loss.detach().item())
                reg = self.config.reg_weight * (iface.dw.square().sum() + iface.db.square().sum())
                loss = ev_loss + reg
                if not bool(loss.isfinite()):
                    raise ValueError("Non-finite online calibration loss.")
                loss.backward()
                for param in (iface.dw, iface.db):
                    if param.grad is None or not bool(param.grad.isfinite().all()):
                        raise ValueError("Missing or non-finite gradient on action-interface residual.")
                opt.step()
                iface.project_norms_()
            with torch.no_grad():
                loss_after = float(data_loss().item())

        require_frozen(self._frozen_models)
        iface.active = True
        return {
            "windows": len(self._windows),
            "loss_before": loss_before,
            "loss_after": loss_after,
            **iface.snapshot(),
        }

    def reset(self) -> dict:
        """Hard episode-end reset: clear visual history, surprise scores, and zero phi."""
        self._prev_feat = None
        self._windows.clear()
        self._recent_scores.clear()
        self._clean_since_last_event = 0
        return self.interface.reset()
