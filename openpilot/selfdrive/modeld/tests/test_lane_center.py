import unittest

import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld.constants import ModelConstants, Plan
from openpilot.selfdrive.modeld.lane_center import BUILD_JERK, LaneCenterCorrection

N = ModelConstants.IDX_N
X = np.array(ModelConstants.X_IDXS)


def model_output(path_y, left_y=-1.8, right_y=1.8, prob=0.95, std=0.05, yaw_rate=0.0):
  lines = np.zeros((1, 4, N, 2), dtype=np.float32)
  lines[0, 1, :, 0] = left_y
  lines[0, 2, :, 0] = right_y
  stds = np.full((1, 4, N, 2), std, dtype=np.float32)
  # Parsed lane probs are pairs. Lines 1 and 2 sit at the odd indexes 3 and 5.
  probs = np.zeros((1, 8), dtype=np.float32)
  probs[0, 3] = prob
  probs[0, 5] = prob
  plan = np.zeros((1, N, ModelConstants.PLAN_WIDTH), dtype=np.float32)
  plan[0, :, Plan.POSITION.start] = X
  plan[0, :, Plan.POSITION.start + 1] = path_y
  plan[0, 0, Plan.ORIENTATION_RATE.start + 2] = yaw_rate
  return {
    'lane_lines': lines,
    'lane_lines_stds': stds,
    'lane_lines_prob': probs,
    'plan': plan,
  }


class TestLaneCenterCorrection(unittest.TestCase):
  def test_disabled_adds_nothing(self):
    correction = LaneCenterCorrection()
    out = model_output(path_y=0.8)
    for _ in range(30):
      self.assertEqual(correction.update(out, 15.0, True, 0.0, enabled=False), 0.0)

  def test_centered_path_stays_at_zero(self):
    correction = LaneCenterCorrection()
    out = model_output(path_y=0.0)
    values = [correction.update(out, 15.0, True, 0.0) for _ in range(40)]
    self.assertTrue(all(abs(v) < 1e-6 for v in values))

  def test_offset_path_is_nudged_toward_center(self):
    # Positive plan y is to the right of a centered lane, so the nudge is negative.
    correction = LaneCenterCorrection()
    out = model_output(path_y=0.4)
    values = [correction.update(out, 15.0, True, 0.0) for _ in range(50)]
    self.assertLess(values[-1], -1e-5)
    self.assertTrue(all(v <= 1e-9 for v in values))

  def test_jerk_limit_binds_on_a_large_offset(self):
    v_ego = 5.1
    build = BUILD_JERK / v_ego ** 2 * DT_MDL
    correction = LaneCenterCorrection()
    out = model_output(path_y=1.0)
    prev = 0.0
    for _ in range(200):
      nxt = correction.update(out, v_ego, True, 0.0)
      self.assertLessEqual(abs(nxt - prev), build + 1e-12)
      prev = nxt
    self.assertLess(prev, -build)

    # A further offset, still small enough to not count as going around something.
    stepped = model_output(path_y=1.19)
    nxt = correction.update(stepped, v_ego, True, 0.0)
    self.assertAlmostEqual(nxt - prev, -build, places=9)

  def test_low_speed_and_inactive_let_go(self):
    correction = LaneCenterCorrection()
    out = model_output(path_y=0.4)
    for _ in range(60):
      correction.update(out, 15.0, True, 0.0)
    self.assertLess(correction.curvature, 0.0)

    for _ in range(80):
      correction.update(out, 15.0, False, 0.0)
    self.assertAlmostEqual(correction.curvature, 0.0, places=6)

    for _ in range(40):
      correction.update(out, 15.0, True, 0.0)
    self.assertLess(correction.curvature, 0.0)
    for _ in range(80):
      correction.update(out, 3.0, True, 0.0)
    self.assertAlmostEqual(correction.curvature, 0.0, places=6)

  def test_line_jump_lets_go(self):
    correction = LaneCenterCorrection()
    settled = model_output(path_y=0.4)
    for _ in range(60):
      correction.update(settled, 15.0, True, 0.0)
    before = correction.curvature
    self.assertLess(before, 0.0)

    # The new center is on the other side of the path. While the jump is held,
    # the nudge releases toward zero instead of steering at that center.
    jumped = model_output(path_y=0.4, left_y=-0.6)
    after = before
    for _ in range(6):
      after = correction.update(jumped, 15.0, True, 0.0)
      self.assertLessEqual(after, 1e-9)
    self.assertGreater(after, before)

  def test_going_around_lets_go(self):
    correction = LaneCenterCorrection()
    settled = model_output(path_y=0.4)
    for _ in range(60):
      correction.update(settled, 15.0, True, 0.0)
    before = correction.curvature
    self.assertLess(before, 0.0)

    # The plan steps well off the spot it has been holding. That is treated as going around something.
    avoiding = model_output(path_y=1.5)
    for _ in range(80):
      correction.update(avoiding, 15.0, True, 0.0)
    self.assertGreater(correction.curvature, before)
    self.assertAlmostEqual(correction.curvature, 0.0, places=4)

  def test_disabling_resets(self):
    v_ego = 10.0
    build = BUILD_JERK / v_ego ** 2 * DT_MDL
    correction = LaneCenterCorrection()
    out = model_output(path_y=4.0)
    for _ in range(30):
      correction.update(out, v_ego, True, 0.0)
    self.assertLess(correction.curvature, -build)
    self.assertEqual(correction.update(out, v_ego, True, 0.0, enabled=False), 0.0)
    again = correction.update(out, v_ego, True, 0.0, enabled=True)
    self.assertLess(again, 0.0)
    self.assertGreaterEqual(again, -build - 1e-12)


if __name__ == "__main__":
  unittest.main()
