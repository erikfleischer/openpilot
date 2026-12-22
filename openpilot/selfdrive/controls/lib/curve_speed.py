import numpy as np

from openpilot.common.constants import ACCELERATION_DUE_TO_GRAVITY
from openpilot.selfdrive.modeld.constants import ModelConstants

MAX_LAT_ACCEL = 2.8
MAX_ACCEL_OFFSET = 0.0
MAX_OFFSET_JERK = 0.5
LOOKAHEAD_TIME = 6.0


class CurveSpeed:
  def __init__(self, dt):
    self.dt = dt
    self.accel_offset = 0.0

  def reset(self):
    self.accel_offset = 0.0

  def update(self, model, roll):
    target = 0.0
    times = model.position.t
    speeds = model.velocity.x
    yaw_rates = model.orientationRate.z
    if (len(times) == ModelConstants.IDX_N and
        len(speeds) == ModelConstants.IDX_N and
        len(yaw_rates) == ModelConstants.IDX_N):
      for t, v, yaw_rate in zip(times, speeds, yaw_rates, strict=True):
        # lat_accel = v * yaw_rate - ACCELERATION_DUE_TO_GRAVITY * (roll + predicted_roll)
        lat_accel = v * yaw_rate - ACCELERATION_DUE_TO_GRAVITY * roll
        if t < LOOKAHEAD_TIME and abs(lat_accel) >= MAX_LAT_ACCEL:
          target = -MAX_ACCEL_OFFSET
          break
    max_step = MAX_OFFSET_JERK * self.dt
    self.accel_offset = float(np.clip(target, self.accel_offset - max_step, self.accel_offset + max_step))
    return self.accel_offset
