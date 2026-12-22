from types import SimpleNamespace

from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.controls.lib.curve_speed import LOOKAHEAD_TIME, CurveSpeed
from openpilot.selfdrive.modeld.constants import ModelConstants


def make_model(n, yaw_rate=0.0, speed=20.0):
  times = [LOOKAHEAD_TIME * i / max(n - 1, 1) for i in range(n)]
  return SimpleNamespace(
    position=SimpleNamespace(t=times),
    velocity=SimpleNamespace(x=[speed] * n),
    orientationRate=SimpleNamespace(z=[yaw_rate] * n),
  )


class TestCurveSpeed(OpenpilotTestCase):
  def test_mismatched_model_lengths_do_not_use_truncated_samples(self):
    model = make_model(ModelConstants.IDX_N, yaw_rate=0.2)
    model.velocity.x = model.velocity.x[:2]
    curve_speed = CurveSpeed(0.05)
    self.assertEqual(curve_speed.update(model, 0.0), 0.0)

  def test_valid_model_runs(self):
    curve_speed = CurveSpeed(0.05)
    self.assertEqual(curve_speed.update(make_model(ModelConstants.IDX_N), 0.0), 0.0)
