"""CPU unit and deterministic synthetic calibration tests for ActCal.

Production optimizer modules (`interface.py`, `calibration.py`) are tested unmodified.
Synthetic recovery is verified on held-out transitions and parameter error vs. phi=0
rather than assuming monotonic raw data-loss decrease across warm-started regularized fits.
"""

import unittest
import numpy as np

try:
    import torch
    from torch import nn
    HAS_TORCH = True
except ModuleNotFoundError:
    HAS_TORCH = False
    torch = None
    nn = None

if HAS_TORCH:
    from actcal_lewm import (
        ActionInterfaceResidual,
        CalibrationConfig,
        OnlineInterfaceCalibrator,
        PerturbationSpec,
        apply_action_shift,
        make_domain_shift_matrix,
        require_frozen,
        scoring_only,
        tensor_hashes,
    )


class ToyFrozenObserver(nn.Module if HAS_TORCH else object):
    """Minimal frozen linear dynamics observer z_{t+1} = z_t + W_a * mean(U) for CPU tests."""

    def __init__(self, feat_dim: int = 8, act_dim: int = 2) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.proj = nn.Linear(act_dim, feat_dim, bias=False)
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def predict(self, z_prev: torch.Tensor, raw_window: torch.Tensor) -> torch.Tensor:
        return z_prev + self.proj(raw_window.mean(dim=1))

    def get_cost(self, info, action_candidates: torch.Tensor) -> torch.Tensor:
        return action_candidates.square().sum(dim=-1)


@unittest.skipUnless(HAS_TORCH, "requires PyTorch")
class TestActCalLeWM(unittest.TestCase):
    def test_bypass_norm_caps_and_zero_reset_2d_and_5d(self) -> None:
        for dim, cap_w, cap_b in ((2, 0.8, 0.5), (5, 1.2, 0.6)):
            iface = ActionInterfaceResidual(dim=dim)
            self.assertEqual(iface.num_interface_params, dim * dim + dim)
            x = torch.randn(4, 5, dim)
            # Bit-for-bit bypass while inactive
            self.assertIs(iface(x), x)
            with torch.no_grad():
                iface.dw.fill_(10.0)
                iface.db.fill_(10.0)
            iface.project_norms_()
            self.assertLessEqual(float(iface.dw.norm()), cap_w + 1e-6)
            self.assertLessEqual(float(iface.db.norm()), cap_b + 1e-6)
            iface.active = True
            y = iface(x)
            self.assertLessEqual(float(y.max()), 1.0)
            self.assertGreaterEqual(float(y.min()), -1.0)
            snap = iface.reset()
            self.assertFalse(snap["active"])
            for p in (iface.dw, iface.db):
                raw = p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
                self.assertEqual(raw, b"\x00" * (4 * p.numel()))

    def test_scoring_only_preserves_nominal_commands_and_restores_method(self) -> None:
        model = ToyFrozenObserver(feat_dim=8, act_dim=2)
        iface = ActionInterfaceResidual(dim=2, mean=[0.1, -0.2], scale=[0.5, 0.5])
        with torch.no_grad():
            iface.dw.copy_(torch.tensor([[-0.35, 0.0], [0.0, -0.35]]))
            iface.db.copy_(torch.tensor([0.05, -0.05]))
        iface.active = True

        cands = torch.randn(10, 10)
        cands_copy = cands.clone()
        base_cost = model.get_cost(None, cands)
        with scoring_only(model, iface):
            cal_cost = model.get_cost(None, cands)
        self.assertTrue(torch.equal(cands, cands_copy))
        self.assertFalse(torch.allclose(base_cost, cal_cost))
        self.assertTrue(torch.allclose(model.get_cost(None, cands), base_cost))

    def test_synthetic_gain_drift_heldout_recovery_frozen_hash_and_reset(self) -> None:
        # Well-conditioned deterministic frozen observer: orthonormal action columns
        obs = ToyFrozenObserver(feat_dim=8, act_dim=2)
        with torch.no_grad():
            obs.proj.weight.zero_()
            obs.proj.weight[:4, 0] = 0.5   # ||col 0||_2 = 1.0
            obs.proj.weight[4:, 1] = 0.5   # ||col 1||_2 = 1.0
        before_hashes = tensor_hashes(obs)

        iface = ActionInterfaceResidual(dim=2)
        cfg = CalibrationConfig(adam_steps=25, lr=0.05, reg_weight=0.01, min_windows=2, max_windows=6)
        cal = OnlineInterfaceCalibrator(
            obs, iface, obs.predict, config=cfg, actions_are_normalized=False
        )

        # Ground-truth persistent gain+bias shift (0.65*I + bias norm 0.08)
        m_true, b_true = make_domain_shift_matrix("pusht", "gain", angle_rad=0.4)
        dw_true = m_true - np.eye(2)
        spec = PerturbationSpec("gain", onset_step=0, matrix=m_true, bias=b_true)

        # Deterministic, well-excited 5-step command blocks spanning both axes + opposite signs
        train_blocks = [
            [ 0.70,  0.10],
            [-0.10,  0.70],
            [-0.70,  0.15],
            [ 0.15, -0.70],
            [ 0.55, -0.55],
            [-0.55, -0.55],
        ]

        z = torch.zeros(1, 8, dtype=torch.float32)
        ev0 = cal.observe(z, None)
        self.assertFalse(ev0["updated"])

        last_ev = None
        for blk in train_blocks:
            u_nom = torch.tensor(blk, dtype=torch.float32).view(1, 1, 2).repeat(1, 5, 1)
            u_eff = torch.as_tensor(
                np.stack([apply_action_shift(u_nom[0, k].numpy(), k, spec) for k in range(5)]),
                dtype=torch.float32,
            ).unsqueeze(0)
            with torch.no_grad():
                z = obs.predict(z, u_eff)
            last_ev = cal.observe(z, u_nom)

        assert last_ev is not None and last_ev["updated"]
        self.assertTrue(iface.active)

        # Independent held-out transitions (not seen during online fitting)
        heldout_blocks = [
            [ 0.60,  0.40],
            [-0.60,  0.40],
            [ 0.40, -0.60],
            [-0.40, -0.60],
            [ 0.80,  0.00],
            [ 0.00,  0.80],
        ]
        z_eval = torch.zeros(len(heldout_blocks), 8, dtype=torch.float32)
        u_eval = torch.tensor(heldout_blocks, dtype=torch.float32).view(-1, 1, 2).repeat(1, 5, 1)
        u_eval_eff = torch.stack([
            torch.as_tensor(
                np.stack([apply_action_shift(u_eval[i, k].numpy(), k, spec) for k in range(5)]),
                dtype=torch.float32,
            )
            for i in range(len(heldout_blocks))
        ])
        with torch.no_grad():
            z_true_next = obs.predict(z_eval, u_eval_eff)
            z_pred_uncal = obs.predict(z_eval, u_eval)
            z_pred_cal = obs.predict(z_eval, iface(u_eval))
            mse_uncal = float((z_pred_uncal - z_true_next).square().mean())
            mse_cal = float((z_pred_cal - z_true_next).square().mean())

        self.assertLess(mse_cal, 0.25 * mse_uncal)

        # Parameter error strictly improves over uncalibrated phi = 0
        dw_est = iface.dw.detach().numpy()
        db_est = iface.db.detach().numpy()
        self.assertLess(np.linalg.norm(dw_est - dw_true), 0.5 * np.linalg.norm(dw_true))
        self.assertLess(np.linalg.norm(db_est - b_true), 0.5 * np.linalg.norm(b_true))

        # Frozen observer SHA-256 hashes must match byte-for-byte
        self.assertEqual(before_hashes, tensor_hashes(obs))
        require_frozen(obs)

        # Hard episode-end reset must zero all bytes exactly
        cal.reset()
        self.assertFalse(iface.active)
        for p in (iface.dw, iface.db):
            raw = p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
            self.assertEqual(raw, b"\x00" * (4 * p.numel()))

    def test_surprise_guard_flushes_impulse_and_pair_gate_blocks_clean(self) -> None:
        obs = ToyFrozenObserver(feat_dim=8, act_dim=2)
        iface = ActionInterfaceResidual(dim=2)
        cal = OnlineInterfaceCalibrator(
            obs,
            iface,
            obs.predict,
            config=CalibrationConfig(impulse_q99=0.02),
            actions_are_normalized=False,
        )
        z0 = torch.ones(1, 8)
        cal.observe(z0, None)
        z_imp = -torch.ones(1, 8)
        ev = cal.observe(z_imp, torch.zeros(1, 5, 2))
        self.assertTrue(ev["impulse_excluded"])
        self.assertFalse(ev["updated"])
        self.assertEqual(ev["fit_windows"], 0)


if __name__ == "__main__":
    unittest.main()
