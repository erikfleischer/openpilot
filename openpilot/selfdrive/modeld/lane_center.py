"""Curvature nudge toward the lane center.

The fit, trust, and lane-jump hold follow sunnypilot's Blendful
(openpilot/sunnypilot/modeld_v2/blendful.py, MIT License, copyright
2021- Haibin Wen, sunnypilot, and other contributors), including the
jump hold from https://github.com/sunnypilot/sunnypilot/pull/2115.
The straight-road smoother in the merged version is left out: it only
delayed the nudge.

Runs once per model frame. The published lane-line message keeps only
one standard deviation per line, and the jerk limit below is sized for
DT_MDL. Calling this from the 100 Hz control loop would ramp the nudge
five times too fast.
"""

import numpy as np

from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld.constants import ModelConstants, Plan

LANE_WIDTH_DEFAULT = 3.6  # m
LANE_WIDTH_CLIP = (2.4, 4.5)  # m
LOOKAHEAD_TIME = 1.5  # s
MIN_LOOKAHEAD = 10.0  # m
MIN_SPEED = 5.0  # m/s
LINE_STD = (0.2, 0.6)  # m, full trust to none
POINT_STD = 0.1  # m
YIELD = (0.2, 0.45)  # m, start letting go to fully gone
X_IDXS = np.array(ModelConstants.X_IDXS)
JUMP = 0.5  # m
JUMP_TAU = 0.5  # s
JUMP_ACCEPT = 3.0  # s
WIDEN = 0.4  # m
# Plan orientation-rate z. Matches the car's yaw rate closely enough to
# slide the previous lane lines forward one frame.
YAW_RATE = Plan.ORIENTATION_RATE.start + 2

BUILD_JERK = 0.5  # m/s^3
RELEASE_JERK = 2.0  # m/s^3
FADE_JERK = 0.5  # m/s^3


class LaneCenterCorrection:
  def __init__(self):
    self.lane_width = FirstOrderFilter(LANE_WIDTH_DEFAULT, 10.0, DT_MDL, initialized=False)
    self.line_gone = FirstOrderFilter(np.zeros(2), 2.0, DT_MDL)
    self.line_probs_slow = FirstOrderFilter(np.zeros(2), 3.0, DT_MDL)
    self.line_probs = FirstOrderFilter(np.zeros(2), 0.5, DT_MDL)
    self.usual_offset = FirstOrderFilter(0.0, 10.0, DT_MDL, initialized=False)
    self.going_around = False
    self.since_turning = 0.0
    self.trust = 0.0
    self.line_trust = 0.0
    self.dk = 0.0
    self.l_prob = 0.0
    self.r_prob = 0.0
    self.model_curvature = 0.0
    self.ref: np.ndarray | None = None
    self.jumped = np.zeros(2)
    self.curvature = 0.0

  def update(self, model_output: dict[str, np.ndarray], v_ego: float, active: bool,
             model_curvature: float, enabled: bool = True) -> float:
    """Return the curvature to add to the model's command, in 1/m."""
    self.l_prob = self.r_prob = 0.0
    self.model_curvature = model_curvature
    if not enabled:
      if self.curvature or self.trust:
        self.__init__()
      return 0.0

    fading = not active or v_ego < MIN_SPEED
    if fading:
      self.trust = self.line_trust = 0.0
      self.usual_offset.initialized = False
      self.lane_width.initialized = False
      self.going_around = False
      self.ref = None
    target = 0.0 if fading else self._target(model_output, v_ego, model_curvature)

    v = max(v_ego, 1.0)
    build = BUILD_JERK / v ** 2 * DT_MDL
    release = (FADE_JERK if fading else RELEASE_JERK) / v ** 2 * DT_MDL
    k = self.curvature
    lower = max(k - release, -build) if k > 0 else k - build
    upper = min(k + release, build) if k < 0 else k + build
    self.curvature = float(np.clip(target, lower, upper))
    return self.curvature

  def _target(self, model_output: dict[str, np.ndarray], v_ego: float, model_curvature: float) -> float:
    lookahead = max(v_ego * LOOKAHEAD_TIME, MIN_LOOKAHEAD)
    lines = model_output['lane_lines'][0, :, :, 0]
    plan = model_output['plan'][0]
    yaw_rate = plan[0, YAW_RATE] if plan.shape[-1] > YAW_RATE else model_curvature * v_ego
    lat_accel = abs(model_curvature) * v_ego ** 2
    self._jumps(lines[1:3], v_ego, yaw_rate, np.interp(lat_accel, [0.18, 0.53], [JUMP_TAU, DT_MDL]), lookahead)
    held = bool(np.any((self.jumped > 0) & (self.jumped < JUMP_ACCEPT)))
    lines = lines.copy()
    lines[1:3] = self.ref
    stds = model_output['lane_lines_stds'][0, :, :, 0]

    lone_weight = float(np.interp(lat_accel, [0.18, 0.53], [0.5, 1.0]))
    raw_probs = model_output['lane_lines_prob'][0, 1::2][1:3]
    probs = self.line_probs.update(raw_probs)
    absent = (probs < 0.3) & (lone_weight > 0.5)
    gone = self.line_gone.update((raw_probs < 0.3).astype(float))
    missing = np.where(absent, 1.0, gone)
    slow = self.line_probs_slow.update(raw_probs)
    dropping = bool(np.any((probs < 0.6 * slow) & ~absent))
    l_prob = float(probs[0] * np.interp(np.interp(0.5 * lookahead, X_IDXS, stds[1]), LINE_STD, [1.0, 0.0]))
    r_prob = float(probs[1] * np.interp(np.interp(0.5 * lookahead, X_IDXS, stds[2]), LINE_STD, [1.0, 0.0]))
    self.l_prob, self.r_prob = l_prob, r_prob

    # One steady line still centers, at half weight on a straight. A line that is fading hands control back.
    if missing[1] > 0.8 and l_prob > 0.5:
      lane_trust = l_prob * lone_weight
    elif missing[0] > 0.8 and r_prob > 0.5:
      lane_trust = r_prob * lone_weight
    elif dropping:
      lane_trust = min(l_prob, r_prob)
    else:
      lane_trust = l_prob + r_prob - l_prob * r_prob

    width_ahead = float(np.interp(lookahead, X_IDXS, lines[2] - lines[1]))
    widening = lat_accel < 0.53 and width_ahead > self.lane_width.x + WIDEN
    if held or (l_prob * r_prob > 0.5 and widening):
      lane_trust = 0.0
    if lone_weight > 0.5 and lane_trust < self.line_trust:
      lane_trust = self.line_trust + (lane_trust - self.line_trust) * DT_MDL / (lone_weight - 0.5 + DT_MDL)
    self.line_trust = lane_trust
    if lane_trust <= 0.0:
      self.trust = 0.0
      return 0.0
    if l_prob + r_prob <= 0.0:
      self.trust = min(self.trust, lane_trust)
      return float(self.trust * self.dk)

    win = (X_IDXS >= 0.5 * lookahead) & (X_IDXS <= 1.5 * lookahead)
    x = X_IDXS[win]
    half_width = self.lane_width.x / 2
    if l_prob * r_prob > 0.5 and not held:
      width = float(np.interp(lookahead, X_IDXS, lines[2]) - np.interp(lookahead, X_IDXS, lines[1]))
      self.lane_width.update(float(np.clip(width, *LANE_WIDTH_CLIP)))
      half_width = np.clip(lines[2, win] - lines[1, win], *LANE_WIDTH_CLIP) / 2
    l_var = stds[1, win] ** 2 / max(l_prob, 1e-4)
    r_var = stds[2, win] ** 2 / max(r_prob, 1e-4)
    center = (r_var * (lines[1, win] + half_width) + l_var * (lines[2, win] - half_width)) / (l_var + r_var)
    weight = 1.0 / (l_var * r_var / (l_var + r_var) + POINT_STD ** 2)

    # A curvature change dk moves the path sideways by about dk * x^2 / 2.
    plan_x = plan[:, Plan.POSITION.start]
    plan_y = plan[:, Plan.POSITION.start + 1]
    plan_at_x = np.interp(x, plan_x, plan_y)
    plan_share = float(np.interp(abs(model_curvature) * lookahead ** 2 / 2, [0.5, 2.0], [0.3, 0.5]))
    predicted = (1 - plan_share) * model_curvature * x ** 2 / 2 + plan_share * plan_at_x
    error = np.clip(center - predicted, -1.0, 1.0)
    dk = float(2.0 * np.sum(weight * error * x ** 2) / np.sum(weight * x ** 4))

    # A plan that leaves the model's usual spot in the lane is probably going around something.
    both_lines = l_prob * r_prob > 0.5
    hw_now = np.clip(lines[2, 0] - lines[1, 0], *LANE_WIDTH_CLIP) / 2 if both_lines else self.lane_width.x / 2
    center_now = (l_prob * (lines[1, 0] + hw_now) + r_prob * (lines[2, 0] - hw_now)) / (l_prob + r_prob)
    plan_y_ahead = float(np.interp(lookahead, plan_x, plan_y))
    offset = plan_y_ahead - float(np.interp(lookahead, x, center))
    if min(gone) > 0.5:
      self.usual_offset.initialized = False
    usual = self.usual_offset.x if self.usual_offset.initialized else offset
    curve_room = 0.25 * abs(model_curvature) * lookahead ** 2 / 2
    swerve = abs(offset - usual) - curve_room
    away = swerve - abs(-center_now - usual)
    lane_curvature = 2.0 * np.polyfit(x, center, 2)[0]
    inside_curve = abs(lane_curvature) * lookahead ** 2 / 2 > 0.1 and (offset - usual) * lane_curvature > 0
    self.since_turning = 0.0 if abs(model_curvature) * lookahead ** 2 / 2 > 0.5 else self.since_turning + DT_MDL
    if inside_curve:
      self.going_around = False
    elif away > YIELD[0] and self.since_turning > 2.0:
      self.going_around = True
    elif swerve < YIELD[0] / 2:
      self.going_around = False
    self.usual_offset.update_alpha(20.0 if self.going_around else 10.0)
    self.usual_offset.update(offset)

    if inside_curve:
      lane_trust *= float(np.interp(abs(offset) - abs(center_now) - curve_room, (0.5, 1.0), [1.0, 0.0]))
    elif self.going_around:
      lane_trust *= float(np.interp(swerve, (YIELD[0] / 2, YIELD[0]), [1.0, 0.0]))
    else:
      lane_trust *= float(np.interp(away, YIELD, [1.0, 0.0]))

    if lane_trust < self.trust:
      dk = float(np.clip(dk, min(self.dk, 0.0), max(self.dk, 0.0)))
    self.trust = lane_trust if lane_trust < self.trust else self.trust + (lane_trust - self.trust) * DT_MDL / (1.5 + DT_MDL)
    self.dk = dk
    return float(self.trust * self.dk)

  def _jumps(self, raw: np.ndarray, v_ego: float, yaw_rate: float, tau: float, lookahead: float) -> None:
    if self.ref is None:
      self.ref = raw.copy()
      self.jumped = np.zeros(2)
      return
    ref = np.array([np.interp(X_IDXS + v_ego * DT_MDL, X_IDXS, line) for line in self.ref]) - yaw_rate * DT_MDL * X_IDXS
    off = np.array([abs(float(np.interp(lookahead, X_IDXS, d))) > JUMP for d in raw - ref])
    self.jumped = np.where(off & ~off[::-1], self.jumped + DT_MDL, 0.0)
    self.ref = ref + (raw - ref) * DT_MDL / (DT_MDL + tau)
    accept = (self.jumped >= JUMP_ACCEPT) | off.all()
    self.ref[accept] = raw[accept]
