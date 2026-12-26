import sqlite3
import tempfile
from pathlib import Path

import numpy as np

from openpilot.common.test import OpenpilotTestCase
from openpilot.cereal import log
from openpilot.selfdrive.controls.lib.autospeed import AutospeedLookup
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import (
  get_A_TOTAL_max_from_personality, speed_limit_from_curvature,
)
from openpilot.selfdrive.controls.lib.longitudinal_planner import get_max_accel
from openpilot.tools.autospeed.models import RearLossModel, WheelTorqueModel
from openpilot.tools.autospeed.optimize_route_speed import (
  EnergyModel,
  ensure_scipy,
  optimize_profile,
  score_speed_trace,
  speed_caps,
  write_recommendations,
)


def write_bins(path: Path) -> None:
  conn = sqlite3.connect(path)
  conn.executescript(
    """
    CREATE TABLE nodes (
      node_id INTEGER PRIMARY KEY, lat REAL, lon REAL, alt REAL, bearing_deg REAL,
      avg_speed REAL, max_link_distance_m REAL, n_samples INTEGER
    );
    CREATE TABLE node_stats (
      node_id INTEGER, signal TEXT, n INTEGER, q10 REAL, q50 REAL, q90 REAL,
      mean REAL, min REAL, max REAL
    );
    CREATE TABLE node_links (
      from_node INTEGER, to_node INTEGER, distance_m REAL, heading_error_deg REAL,
      dest_heading_error_deg REAL, bearing_delta_deg REAL, n_observed INTEGER
    );
    """
  )
  conn.execute("INSERT INTO nodes VALUES (1, 52.00000, 13.00000, 40.0, 0.0, 12.0, 26.0, 8)")
  conn.execute("INSERT INTO node_stats VALUES (1, 'v_ego_free', 6, 10.0, 12.0, 14.0, 12.0, 9.0, 16.0)")
  conn.execute("INSERT INTO node_stats VALUES (1, 'curvature', 8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)")
  conn.commit()
  conn.close()


class TestRouteSpeedOpt(OpenpilotTestCase):
  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    ensure_scipy()

  def test_constant_speed_energy_matches_models(self):
    model = EnergyModel()
    torque = WheelTorqueModel()
    loss = RearLossModel()
    speed = 20.0
    ds = 100.0
    energy, time_s = model.segment(speed, speed, ds, 0.0)
    tq = float(torque.predict(np.array([speed * 3.6]), np.array([0.0]), np.array([0.0]))[0])
    p_mech = tq * speed / torque.r_wheel_m
    p_loss = float(loss.predict_vehicle(np.array([tq / model.gear_ratio]))[0])
    expected_t = ds / speed
    self.assertAlmostEqual(time_s, expected_t)
    self.assertAlmostEqual(energy, (p_mech + p_loss) * expected_t)

  def test_optimizer_respects_cap_accel_and_time_budget(self):
    distance = np.arange(0.0, 401.0, 20.0)
    grade = np.zeros_like(distance)
    caps = np.full_like(distance, 20.0)
    model = EnergyModel()
    result = optimize_profile(distance, grade, caps, 12.0, 12.0, model, time_budget_s=40.0)
    speeds = result["speeds"]
    self.assertTrue(np.all(speeds <= 20.0 + 1e-6))
    self.assertTrue(result["budget_met"])
    self.assertLessEqual(result["time_s"], 40.0 + 1e-6)
    for i in range(len(distance) - 1):
      ds = float(distance[i + 1] - distance[i])
      accel = (speeds[i + 1] ** 2 - speeds[i] ** 2) / (2.0 * ds)
      self.assertLessEqual(accel, float(get_max_accel(speeds[i])) + 1e-6)
      self.assertGreaterEqual(accel, -3.5 - 1e-6)

  def test_recommendations_are_stored_and_cruise_uses_same_time(self):
    with tempfile.TemporaryDirectory() as tmp:
      bins = Path(tmp) / "bins.sqlite"
      write_bins(bins)
      written = write_recommendations(
        bins, "route", "same_time", [1], np.array([11.0]), np.array([0.0]),
      )
      self.assertEqual(written, 1)
      write_recommendations(
        bins, "route", "plus_5", [1], np.array([9.0]), np.array([0.0]),
      )
      conn = sqlite3.connect(bins)
      row = conn.execute("SELECT v_rec_mps FROM node_speed_rec WHERE node_id = 1 AND pareto = 'same_time'").fetchone()
      conn.close()
      self.assertAlmostEqual(row[0], 11.0)

      lookup = AutospeedLookup(bins)
      vector = lookup.cruise_vector(
        52.00000, 13.00000, 40.0, 0.0, 10.0, 30.0,
        use_database_speed=True, use_database_curvature=False, use_osm_speed=False,
        use_speed_rec=True,
      )
      self.assertIsNotNone(vector)
      self.assertTrue(any(src == "speed_rec" for src in vector.sources))
      self.assertAlmostEqual(float(vector.speeds[0]), 11.0)

      ignored = lookup.cruise_vector(
        52.00000, 13.00000, 40.0, 0.0, 10.0, 30.0,
        use_database_speed=True, use_database_curvature=False, use_osm_speed=False,
        use_speed_rec=False,
      )
      self.assertIsNotNone(ignored)
      self.assertTrue(any(src.startswith("free_flow") for src in ignored.sources))
      self.assertFalse(any(src == "speed_rec" for src in ignored.sources))

  def test_speed_caps_include_curvature_limit(self):
    kappa = 0.02
    path = {
      "distance_m": np.array([0.0, 20.0, 40.0]),
      "v_ego": np.array([12.0, 12.0, 12.0]),
      "v_cruise_kph": np.array([80.0, 80.0, 80.0]),
      "lat": np.array([52.0, 52.0, 52.0]),
      "lon": np.array([13.0, 13.0, 13.0]),
      "alt": np.array([40.0, 40.0, 40.0]),
      "bearing_deg": np.array([0.0, 0.0, 0.0]),
      "curvature": np.array([0.0, kappa, 0.0]),
    }
    caps = speed_caps(path, None)
    expected = float(speed_limit_from_curvature(
      kappa, get_A_TOTAL_max_from_personality(log.LongitudinalPersonality.standard),
    ))
    self.assertAlmostEqual(float(caps[1]), expected)
    self.assertGreater(float(caps[0]), expected)

  def test_score_trace_positive_energy_on_flat_road(self):
    distance = np.array([0.0, 50.0, 100.0])
    speed = np.array([15.0, 15.0, 15.0])
    grade = np.zeros(3)
    energy, time_s = score_speed_trace(distance, speed, grade, EnergyModel())
    self.assertGreater(energy, 0.0)
    self.assertAlmostEqual(time_s, 100.0 / 15.0)
