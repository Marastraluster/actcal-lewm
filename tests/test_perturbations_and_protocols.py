"""Pure-CPU tests for perturbation operators, protocol JSON integrity, and sealed data."""

import json
import math
from pathlib import Path
import unittest
import numpy as np

from actcal_lewm.perturbations import (
    PerturbationSpec,
    apply_action_shift,
    apply_visual_shift,
    make_domain_shift_matrix,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestPerturbationsAndProtocols(unittest.TestCase):
    def test_domain_shift_matrices_match_paper_table_vi(self) -> None:
        m_pt, b_pt = make_domain_shift_matrix("pusht", "gain", angle_rad=0.0)
        np.testing.assert_allclose(m_pt, 0.65 * np.eye(2))
        np.testing.assert_allclose(np.linalg.norm(b_pt), 0.08, atol=1e-12)

        m_tr, b_tr = make_domain_shift_matrix("reacher", "gain", angle_rad=math.pi / 2)
        np.testing.assert_allclose(m_tr, 0.55 * np.eye(2))
        np.testing.assert_allclose(b_tr, [0.0, 0.08], atol=1e-12)

        m_cb, b_cb = make_domain_shift_matrix("cube", "gain", angle_rad=0.0)
        np.testing.assert_allclose(m_cb, np.diag([0.55, 0.55, 0.55, 0.55, 1.0]))
        np.testing.assert_allclose(b_cb, [0.18, 0.0, -0.10, 0.0, 0.0], atol=1e-12)

        m_rot, b_rot = make_domain_shift_matrix("cube", "rotation", rot_sign=-1)
        np.testing.assert_allclose(m_rot[2:, 2:], np.eye(3))
        np.testing.assert_allclose(np.linalg.norm(m_rot[:2, 0]), 0.75, atol=1e-12)
        np.testing.assert_allclose(b_rot, np.zeros(5))

    def test_onset_gating_and_saturation(self) -> None:
        m, b = make_domain_shift_matrix("pusht", "gain", angle_rad=0.0)
        spec = PerturbationSpec("gain", onset_step=5, matrix=m, bias=b, brightness_scale=1.15)
        u = np.array([1.0, -1.0])
        np.testing.assert_allclose(apply_action_shift(u, 4, spec), u)
        shifted = apply_action_shift(u, 5, spec)
        np.testing.assert_allclose(shifted, np.clip(m @ u + b, -1.0, 1.0))

        img = np.full((8, 8, 3), 240, dtype=np.uint8)
        np.testing.assert_array_equal(apply_visual_shift(img, 4, spec), img)
        np.testing.assert_array_equal(apply_visual_shift(img, 5, spec), np.full((8, 8, 3), 255, dtype=np.uint8))

    def test_locked_protocol_jsons_and_readout_present_and_valid(self) -> None:
        for fname in ("pusht_expert25.json", "tworoom_reacher.json", "cube_step3b.json"):
            obj = json.loads((REPO_ROOT / "protocols" / fname).read_text())
            self.assertIsInstance(obj, dict)
            self.assertGreater(len(obj), 3)
        readout = json.loads((REPO_ROOT / "paper_reproduce" / "data" / "paired_readout.json").read_text())
        self.assertIn("expert25", readout["runs"])
        self.assertIn("tworoom_reacher", readout["runs"])
        self.assertIn("cube_step3b", readout["runs"])


if __name__ == "__main__":
    unittest.main()

class TestInBallResidualBounds(unittest.TestCase):
    def test_2d_45deg_exceeds_0p8_cap_while_25deg_in_ball(self) -> None:
        m45, _ = make_domain_shift_matrix("pusht", "rotation", rot_sign=1)
        self.assertGreater(float(np.linalg.norm(m45 - np.eye(2))), 1.0)
        th = math.radians(25.0)
        r25 = 0.85 * np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        self.assertLess(float(np.linalg.norm(r25 - np.eye(2))), 0.65)
