#!/usr/bin/env python3
import math
import numpy as np

import openpilot.cereal.messaging as messaging
from opendbc.car.interfaces import ACCEL_MIN, ACCEL_MAX
from openpilot.common.constants import CV
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.controls.lib.accel_boost import AccelBoost
from openpilot.selfdrive.controls.lib.autospeed import MAX_GPS_ACCURACY_M, AutospeedLookup, bool_param_or_default
from openpilot.selfdrive.controls.lib.curve_speed import CurveSpeed
from openpilot.selfdrive.controls.lib.longcontrol import LongCtrlState
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import LongitudinalMpc, LongitudinalPlanSource
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import T_IDXS as T_IDXS_MPC
from openpilot.selfdrive.controls.lib.drive_helpers import CONTROL_N, get_accel_from_plan, should_stop
from openpilot.selfdrive.car.cruise import V_CRUISE_MAX, V_CRUISE_UNSET
from openpilot.common.swaglog import cloudlog

A_CRUISE_MAX_VALS = [1.2, 1.2, 0.8, 0.6]
A_CRUISE_MAX_BP = [0., 10.0, 25., 40.]
CONTROL_N_T_IDX = ModelConstants.T_IDXS[:CONTROL_N]
ALLOW_THROTTLE_THRESHOLD = 0.4
MIN_ALLOW_THROTTLE_SPEED = 2.5
# Devices publish one of these GPS services. Keep both readable for lookup,
# but do not let a missing GPS stream invalidate the longitudinal plan.
GPS_SERVICES = ("gpsLocationExternal", "gpsLocation")
V_CRUISE_LIMITED_HORIZON_S = 5.0

# Lookup table for turns
_A_TOTAL_MAX_V = [1.7, 3.2]
_A_TOTAL_MAX_BP = [20., 40.]

def get_max_accel(v_ego):
  return np.interp(v_ego, A_CRUISE_MAX_BP, A_CRUISE_MAX_VALS)

def v_cruise_limited_at_horizon(cruise_v, horizon_s=V_CRUISE_LIMITED_HORIZON_S):
  return float(np.interp(horizon_s, T_IDXS_MPC, cruise_v))

def latest_gps_fix(sm):
  best = None
  best_t = -1
  for key in GPS_SERVICES:
    try:
      if hasattr(sm, "alive"):
        if not sm.alive[key]:
          continue
        if hasattr(sm, "valid") and not sm.valid[key]:
          continue
        msg = sm[key]
        stamp = sm.logMonoTime[key]
      elif key in sm:
        msg = sm[key]
        stamp = 0
      else:
        continue
    except Exception:
      continue
    if not getattr(msg, "hasFix", False):
      continue
    accuracy = float(getattr(msg, "horizontalAccuracy", 0.0) or 0.0)
    if accuracy > MAX_GPS_ACCURACY_M:
      continue
    if stamp >= best_t:
      best_t = stamp
      best = msg
  return best

def get_coast_accel(pitch):
  return np.sin(pitch) * -5.65 - 0.3  # fitted from data using xx/projects/allow_throttle/compute_coast_accel.py

def limit_accel_in_turns(v_ego, angle_steers, a_target, CP):
  """
  This function returns a limited long acceleration allowed, depending on the existing lateral acceleration
  this should avoid accelerating when losing the target in turns
  """
  # FIXME: This function to calculate lateral accel is incorrect and should use the VehicleModel
  # The lookup table for turns should also be updated if we do this
  a_total_max = np.interp(v_ego, _A_TOTAL_MAX_BP, _A_TOTAL_MAX_V)
  a_y = v_ego ** 2 * angle_steers * CV.DEG_TO_RAD / (CP.steerRatio * CP.wheelbase)
  a_x_allowed = math.sqrt(max(a_total_max ** 2 - a_y ** 2, 0.))

  return [a_target[0], min(a_target[1], a_x_allowed)]


class LongitudinalPlanner:
  def __init__(self, CP, init_v=0.0, init_a=0.0, dt=DT_MDL):
    self.CP = CP
    self.mpc = LongitudinalMpc(dt=dt)
    self.fcw = False
    self.dt = dt
    self.allow_throttle = True
    self.accel_boost = AccelBoost()
    self.curve_speed = CurveSpeed(dt)
    self.params = Params()
    self.autospeed = AutospeedLookup(load=False)
    if self._autospeed_enabled():
      self.autospeed.load()

    self.a_desired = init_a
    self.v_desired_filter = FirstOrderFilter(init_v, 2.0, self.dt)
    self.prev_accel_clip = [ACCEL_MIN, ACCEL_MAX]
    self.output_a_target = 0.0
    self.output_should_stop = False

    self.v_desired_trajectory = np.zeros(CONTROL_N)
    self.a_desired_trajectory = np.zeros(CONTROL_N)
    self.j_desired_trajectory = np.zeros(CONTROL_N)

  @staticmethod
  def parse_model(model_msg):
    if (len(model_msg.position.x) == ModelConstants.IDX_N and
      len(model_msg.velocity.x) == ModelConstants.IDX_N and
      len(model_msg.acceleration.x) == ModelConstants.IDX_N):
      x = np.interp(T_IDXS_MPC, ModelConstants.T_IDXS, model_msg.position.x)
      v = np.interp(T_IDXS_MPC, ModelConstants.T_IDXS, model_msg.velocity.x)
      a = np.interp(T_IDXS_MPC, ModelConstants.T_IDXS, model_msg.acceleration.x)
      j = np.zeros(len(T_IDXS_MPC))
    else:
      x = np.zeros(len(T_IDXS_MPC))
      v = np.zeros(len(T_IDXS_MPC))
      a = np.zeros(len(T_IDXS_MPC))
      j = np.zeros(len(T_IDXS_MPC))
    if len(model_msg.meta.disengagePredictions.gasPressProbs) > 1:
      throttle_prob = model_msg.meta.disengagePredictions.gasPressProbs[1]
    else:
      throttle_prob = 1.0
    return x, v, a, j, throttle_prob

  def update(self, sm):
    if len(sm['carControl'].orientationNED) == 3:
      accel_coast = get_coast_accel(sm['carControl'].orientationNED[1])
    else:
      accel_coast = ACCEL_MAX

    v_ego = sm['carState'].vEgo
    personality = sm['selfdriveState'].personality
    v_cruise_kph = min(sm['carState'].vCruise, V_CRUISE_MAX)
    v_cruise = v_cruise_kph * CV.KPH_TO_MS
    v_cruise_initialized = sm['carState'].vCruise != V_CRUISE_UNSET

    long_control_off = sm['controlsState'].longControlState == LongCtrlState.off

    # Reset current state when not engaged, or user is controlling the speed
    reset_state = long_control_off if self.CP.openpilotLongitudinalControl else not sm['selfdriveState'].enabled
    # PCM cruise speed may be updated a few cycles later, check if initialized
    reset_state = reset_state or not v_cruise_initialized

    # No change cost when user is controlling the speed, or when standstill
    prev_accel_constraint = not (reset_state or sm['carState'].standstill)

    accel_clip = [ACCEL_MIN, get_max_accel(v_ego)]
    steer_angle_without_offset = sm['carState'].steeringAngleDeg - sm['vehicleParameters'].angleOffsetDeg
    accel_clip = limit_accel_in_turns(v_ego, steer_angle_without_offset, accel_clip, self.CP)

    if reset_state:
      self.v_desired_filter.x = v_ego
      # Clip aEgo to cruise limits to prevent large accelerations when becoming active
      self.a_desired = np.clip(sm['carState'].aEgo, accel_clip[0], accel_clip[1])
      self.accel_boost.reset()
      self.curve_speed.reset()

    # Prevent divergence, smooth in current v_ego
    self.v_desired_filter.x = max(0.0, self.v_desired_filter.update(v_ego))
    _, _, _, _, throttle_prob = self.parse_model(sm['modelV2'])
    # Don't clip at low speeds since throttle_prob doesn't account for creep
    self.allow_throttle = throttle_prob > ALLOW_THROTTLE_THRESHOLD or v_ego <= MIN_ALLOW_THROTTLE_SPEED

    if not self.allow_throttle:
      clipped_accel_coast = max(accel_coast, accel_clip[0])
      clipped_accel_coast_interp = np.interp(v_ego, [MIN_ALLOW_THROTTLE_SPEED, MIN_ALLOW_THROTTLE_SPEED*2], [accel_clip[1], clipped_accel_coast])
      accel_clip[1] = min(accel_clip[1], clipped_accel_coast_interp)

    if sm['controlsState'].forceDecel:
      v_cruise = 0.0

    v_cruise_mpc = self._autospeed_cruise(sm, v_ego, v_cruise, personality)

    self.mpc.set_weights(prev_accel_constraint, personality=personality)
    if self.CP.openpilotLongitudinalControl:
      self.mpc.set_cur_state(self.v_desired_filter.x, self.a_desired)
      self.mpc.update(v_cruise_mpc, sm['modelV2'], sm['radarState'], personality=personality)
    else:
      self.mpc.set_cur_state(v_ego, sm['carState'].aEgo)
      self.mpc.update(v_cruise_mpc, None, sm['radarState'], personality=personality)

    self.v_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC, self.mpc.v_solution)
    self.a_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC, self.mpc.a_solution)
    self.j_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC[:-1], self.mpc.j_solution)

    # TODO counter is only needed because radar is glitchy, remove once radar is gone
    self.fcw = self.mpc.crash_cnt > 2 and not sm['carState'].standstill
    if self.fcw:
      cloudlog.info("FCW triggered")

    # Interpolate 0.05 seconds and save as starting point for next iteration
    a_prev = self.a_desired
    self.a_desired = float(np.interp(self.dt, CONTROL_N_T_IDX, self.a_desired_trajectory))
    self.v_desired_filter.x = self.v_desired_filter.x + self.dt * (self.a_desired + a_prev) / 2.0

    action_t =  self.CP.longitudinalActuatorDelay + DT_MDL
    output_a_target_mpc = get_accel_from_plan(self.v_desired_trajectory, self.a_desired_trajectory, CONTROL_N_T_IDX,
                                              action_t=action_t)
    output_should_stop_mpc = should_stop(v_ego, output_a_target_mpc)
    curve_offset = self.curve_speed.update(sm['modelV2'], sm['vehicleParameters'].roll)
    output_a_target_e2e = sm['modelV2'].action.desiredAcceleration + curve_offset
    output_should_stop_e2e = sm['modelV2'].action.shouldStop

    output_a_target_e2e = self.accel_boost.update(sm, output_a_target_e2e, curve_offset)

    output_a_target = min(output_a_target_e2e, output_a_target_mpc)
    self.output_should_stop = output_should_stop_e2e or output_should_stop_mpc
    if output_a_target < output_a_target_mpc:
      self.mpc.source = LongitudinalPlanSource.e2e

    for idx in range(2):
      accel_clip[idx] = np.clip(accel_clip[idx], self.prev_accel_clip[idx] - 0.05, self.prev_accel_clip[idx] + 0.05)
    self.output_a_target = np.clip(output_a_target, accel_clip[0], accel_clip[1])
    self.prev_accel_clip = accel_clip

  def _autospeed_enabled(self):
    return (bool_param_or_default(self.params, "AutospeedSpeedLimit") or
            bool_param_or_default(self.params, "AutospeedCurvatureLimit") or
            bool_param_or_default(self.params, "AutospeedOsmSpeedLimit") or
            bool_param_or_default(self.params, "AutospeedSpeedRec"))

  def _autospeed_cruise(self, sm, v_ego, v_cruise, personality):
    use_database_speed = bool_param_or_default(self.params, "AutospeedSpeedLimit")
    use_database_curvature = bool_param_or_default(self.params, "AutospeedCurvatureLimit")
    use_osm_speed = bool_param_or_default(self.params, "AutospeedOsmSpeedLimit")
    use_speed_rec = bool_param_or_default(self.params, "AutospeedSpeedRec")
    if v_cruise <= 0.0 or (
      not use_database_speed and not use_database_curvature and not use_osm_speed and not use_speed_rec
    ):
      return v_cruise
    self.autospeed.load()
    if not self.autospeed.loaded:
      return v_cruise
    gps = latest_gps_fix(sm)
    if gps is None:
      return v_cruise
    model = sm['modelV2'] if self.CP.openpilotLongitudinalControl else None
    vector = self.autospeed.cruise_vector(
      float(gps.latitude), float(gps.longitude), float(gps.altitude), float(gps.bearingDeg),
      v_ego, v_cruise, model, personality,
      use_database_speed=use_database_speed,
      use_database_curvature=use_database_curvature,
      use_osm_speed=use_osm_speed,
      use_speed_rec=use_speed_rec,
      vertical_accuracy_m=float(getattr(gps, "verticalAccuracy", 0.0) or 0.0),
    )
    if vector is None:
      return v_cruise
    return vector.speeds

  def publish(self, sm, pm):
    plan_send = messaging.new_message('longitudinalPlan')

    plan_send.valid = sm.all_checks()

    longitudinalPlan = plan_send.longitudinalPlan
    longitudinalPlan.modelMonoTime = sm.logMonoTime['modelV2']
    longitudinalPlan.processingDelay = (plan_send.logMonoTime - sm.logMonoTime['modelV2']) / 1e9
    longitudinalPlan.solverExecutionTime = self.mpc.solve_time

    longitudinalPlan.speeds = self.v_desired_trajectory.tolist()
    longitudinalPlan.accels = self.a_desired_trajectory.tolist()
    longitudinalPlan.jerks = self.j_desired_trajectory.tolist()

    longitudinalPlan.hasLead = sm['radarState'].leadOne.present or sm['radarState'].leadTwo.present
    longitudinalPlan.longitudinalPlanSource = self.mpc.source
    longitudinalPlan.fcw = self.fcw

    longitudinalPlan.aTarget = float(self.output_a_target)
    longitudinalPlan.shouldStop = bool(self.output_should_stop)
    longitudinalPlan.allowBrake = True
    longitudinalPlan.allowThrottle = bool(self.allow_throttle)

    pm.send('longitudinalPlan', plan_send)

    obstacles_send = messaging.new_message('longitudinalMpcObstacles')
    obstacles_send.valid = plan_send.valid
    obstacles_send.logMonoTime = plan_send.logMonoTime
    obstacles = obstacles_send.longitudinalMpcObstacles
    obstacles.leadTrajectoryX0 = self.mpc.lead_xv_0[:, 0].tolist()
    obstacles.leadTrajectoryV0 = self.mpc.lead_xv_0[:, 1].tolist()
    obstacles.leadTrajectoryX1 = self.mpc.lead_xv_1[:, 0].tolist()
    obstacles.leadTrajectoryV1 = self.mpc.lead_xv_1[:, 1].tolist()
    obstacles.cruiseTrajectoryX = self.mpc.cruise_xv[:, 0].tolist()
    obstacles.cruiseTrajectoryV = self.mpc.cruise_xv[:, 1].tolist()
    obstacles.vCruiseLimited = v_cruise_limited_at_horizon(self.mpc.cruise_xv[:, 1])
    pm.send('longitudinalMpcObstacles', obstacles_send)
