"""CPU unit and end-to-end synthetic calibration tests for ActCal-LeWM."""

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
        # raw_window: [B, 5, d]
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
            self.assertEqual(float(iface.dw.abs().sum()), 0.0)
            self.assertEqual(float(iface.db.abs().sum()), 0.0)

    def test_scoring_only_preserves_nominal_commands_and_restores_method(self) -> None:
        model = ToyFrozenObserver(feat_dim=8, act_dim=2)
        iface = ActionInterfaceResidual(dim=2, mean=[0.1, -0.2], scale=[0.5, 0.5])
        with torch.no_grad():
            iface.dw.copy_(torch.tensor([[-0.35, 0.0], [0.0, -0.35]]))
            iface.db.copy_(torch.tensor([0.05, -0.05]))
        iface.active = True

        cands = torch.randn(10, 10)  # 5 primitive 2D actions flattened
        cands_copy = cands.clone()
        base_cost = model.get_cost(None, cands)
        with scoring_only(model, iface):
            cal_cost = model.get_cost(None, cands)
        self.assertTrue(torch.equal(cands, cands_copy))
        self.assertFalse(torch.allclose(base_cost, cal_cost))
        self.assertTrue(torch.allclose(model.get_cost(None, cands), base_cost))

    def test_synthetic_gain_drift_recovery_and_frozen_hash_immutability(self) -> None:
        torch.manual_seed(42)
        obs = ToyFrozenObserver(feat_dim=16, act_dim=2)
        before_hashes = tensor_hashes(obs)
        iface = ActionInterfaceResidual(dim=2)
        cfg = CalibrationConfig(adam_steps=25, lr=0.05, reg_weight=0.01, min_windows=2, max_windows=6)
        cal = OnlineInterfaceCalibrator(
            obs, iface, obs.predict, config=cfg, actions_are_normalized=False
        )

        # Ground-truth persistent gain+bias shift in environment (0.65*I + bias norm 0.08)
        m_true, b_true = make_domain_shift_matrix("pusht", "gain", angle_rad=0.4)
        spec = PerturbationSpec("gain", onset_step=0, matrix=m_true, bias=b_true)

        z = torch.randn(1, 16)
        ev0 = cal.observe(z, None)
        self.assertFalse(ev0["updated"])

        last_ev = None
        for _ in range(5):
            u_nom = torch.empty(1, 5, 2).uniform_(-0.7, 0.7)
            u_eff = torch.as_tensor(
                np.stack([apply_action_shift(u_nom[0, k].numpy(), k, spec) for k in range(5)]),
                dtype=torch.float32,
            ).unsqueeze(0)
            with torch.no_grad():
                z = obs.predict(z, u_eff)
            last_ev = cal.observe(z, u_nom)

        assert last_ev is not None and last_ev["updated"]
        self.assertLess(last_ev["fit"]["loss_after"], last_ev["fit"]["loss_before"])
        # Frozen observer SHA-256 hashes must match byte-for-byte
        self.assertEqual(before_hashes, tensor_hashes(obs))
        require_frozen(obs)

        # Residual recovers negative gain contraction on diagonal
        dw_est = iface.dw.detach().numpy()
        self.assertLess(dw_est[0, 0], -0.15)
        self.assertLess(dw_est[1, 1], -0.15)

        cal.reset()
        self.assertFalse(iface.active)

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
        # Huge orthogonal jump triggers impulse flush
        z_imp = -torch.ones(1, 8)
        ev = cal.observe(z_imp, torch.zeros(1, 5, 2))
        self.assertTrue(ev["impulse_excluded"])
        self.assertFalse(ev["updated"])
        self.assertEqual(ev["fit_windows"], 0)


if __name__ == "__main__":
    unittest.main()
