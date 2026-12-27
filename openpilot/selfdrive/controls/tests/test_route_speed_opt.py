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
  config_optimize_routes,
  ensure_numba,
  ensure_scipy,
  fill_node_recommendations,
  match_nodes,
  normalize_route_id,
  optimize_profile,
  MIN_LAST_STEP_M,
  SPEED_MIN_MPS,
  path_distance_m,
  resample_path,
  score_speed_trace,
  speed_caps,
  time_optimal_speeds,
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
    ensure_numba()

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

  def test_resample_merges_a_short_final_step(self):
    meters_per_deg = 111_320.0
    distance = 40.26
    n = 9
    samples = {
      "lat": 52.0 + np.linspace(0.0, distance, n) / meters_per_deg,
      "lon": np.full(n, 13.0),
      "alt": np.full(n, 40.0),
      "bearing_deg": np.zeros(n),
      "v_ego": np.linspace(8.0, 0.13, n),
      "v_cruise_kph": np.full(n, 50.0),
      "t_unix": np.linspace(0.0, 8.0, n),
      "curvature": np.zeros(n),
    }
    path = resample_path(samples, 20.0)
    last_step = float(path["distance_m"][-1] - path["distance_m"][-2])
    self.assertGreaterEqual(last_step, MIN_LAST_STEP_M)
    self.assertAlmostEqual(float(path["distance_m"][-1]), path_distance_m(samples["lat"], samples["lon"])[-1], places=3)
    self.assertAlmostEqual(float(path["v_ego"][-1]), 0.13, places=3)

  def test_optimizer_follows_a_cap_below_the_speed_floor(self):
    distance = np.arange(0.0, 241.0, 20.0)
    grade = np.zeros_like(distance)
    caps = np.full_like(distance, 12.0)
    caps[-2] = 0.30
    caps[-1] = 0.30
    model = EnergyModel()
    result = optimize_profile(distance, grade, caps, 8.0, 0.09, model)
    speeds = result["speeds"]
    self.assertTrue(result["budget_met"])
    self.assertAlmostEqual(float(speeds[-1]), 0.09, places=3)
    self.assertLessEqual(float(speeds[-2]), 0.30 + 1e-6)
    self.assertLess(float(speeds[-2]), SPEED_MIN_MPS)

  def test_optimizer_respects_cap_accel_and_time_budget(self):
    distance = np.arange(0.0, 401.0, 20.0)
    grade = np.zeros_like(distance)
    caps = np.full_like(distance, 20.0)
    model = EnergyModel()
    fastest = time_optimal_speeds(distance, caps, 12.0, 12.0)
    _energy, base_time_s = score_speed_trace(distance, fastest, grade, model)
    result = optimize_profile(distance, grade, caps, 12.0, 12.0, model)
    speeds = result["speeds"]
    self.assertTrue(np.all(speeds <= 20.0 + 1e-6))
    self.assertTrue(result["budget_met"])
    self.assertLessEqual(result["time_s"], base_time_s + 1e-6)
    self.assertAlmostEqual(result["time_budget_s"], base_time_s)
    for i in range(len(distance) - 1):
      ds = float(distance[i + 1] - distance[i])
      accel = (speeds[i + 1] ** 2 - speeds[i] ** 2) / (2.0 * ds)
      self.assertLessEqual(accel, float(get_max_accel(speeds[i])) + 1e-6)
      self.assertGreaterEqual(accel, -3.5 - 1e-6)

  def test_recommendations_are_stored_and_cruise_uses_plus_5(self):
    with tempfile.TemporaryDirectory() as tmp:
      bins = Path(tmp) / "bins.sqlite"
      write_bins(bins)
      written = write_recommendations(
        bins, "route", "same_time", {1: (11.0, 0.0)},
      )
      self.assertEqual(written, 1)
      write_recommendations(
        bins, "route", "plus_5", {1: (9.0, 0.0)},
      )
      conn = sqlite3.connect(bins)
      row = conn.execute("SELECT v_rec_mps FROM node_speed_rec WHERE node_id = 1 AND pareto = 'plus_5'").fetchone()
      conn.close()
      self.assertAlmostEqual(row[0], 9.0)

      lookup = AutospeedLookup(bins)
      vector = lookup.cruise_vector(
        52.00000, 13.00000, 40.0, 0.0, 10.0, 30.0,
        use_database_speed=True, use_database_curvature=False, use_osm_speed=False,
        use_speed_rec=True,
      )
      self.assertIsNotNone(vector)
      self.assertTrue(any(src == "speed_rec" for src in vector.sources))
      self.assertAlmostEqual(float(vector.speeds[0]), 9.0)

      ignored = lookup.cruise_vector(
        52.00000, 13.00000, 40.0, 0.0, 10.0, 30.0,
        use_database_speed=True, use_database_curvature=False, use_osm_speed=False,
        use_speed_rec=False,
      )
      self.assertIsNotNone(ignored)
      self.assertTrue(any(src.startswith("free_flow") for src in ignored.sources))
      self.assertFalse(any(src == "speed_rec" for src in ignored.sources))

  def test_later_route_overwrites_existing_node_recommendation(self):
    with tempfile.TemporaryDirectory() as tmp:
      bins = Path(tmp) / "bins.sqlite"
      write_bins(bins)
      write_recommendations(bins, "route-a", "plus_5", {1: (11.0, 0.0)})
      write_recommendations(bins, "route-b", "plus_5", {1: (8.0, 4.0)})
      conn = sqlite3.connect(bins)
      rows = conn.execute(
        "SELECT route, v_rec_mps FROM node_speed_rec WHERE node_id = 1 AND pareto = 'plus_5'"
      ).fetchall()
      conn.close()
      self.assertEqual(len(rows), 1)
      self.assertEqual(rows[0][0], "route-b")
      self.assertAlmostEqual(rows[0][1], 8.0)

      lookup = AutospeedLookup(bins)
      vector = lookup.cruise_vector(
        52.00000, 13.00000, 40.0, 0.0, 10.0, 30.0,
        use_database_speed=True, use_database_curvature=False, use_osm_speed=False,
        use_speed_rec=True,
      )
      self.assertIsNotNone(vector)
      self.assertAlmostEqual(float(vector.speeds[0]), 8.0)

  def test_config_optimize_routes_keeps_order_and_strips_dongle(self):
    with tempfile.TemporaryDirectory() as tmp:
      config_path = Path(tmp) / "config.json"
      config_path.write_text(
        '{"optimize_routes": ['
        '"cb6b0c36a938fefe/00000050--50697db725", '
        '"0000004f--efa42cd206"]}',
        encoding="utf-8",
      )
      self.assertEqual(
        config_optimize_routes(config_path),
        ["00000050--50697db725", "0000004f--efa42cd206"],
      )
      self.assertEqual(normalize_route_id("cb6b0c36a938fefe/00000023--5989867f00"), "00000023--5989867f00")

  def test_fill_writes_recommendation_for_node_skipped_by_optimizer_grid(self):
    meters_per_deg = 111_320.0
    lats = [52.0 + (offset / meters_per_deg) for offset in (0.0, 10.0, 20.0)]
    with tempfile.TemporaryDirectory() as tmp:
      bins = Path(tmp) / "bins.sqlite"
      conn = sqlite3.connect(bins)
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
      for node_id, lat in enumerate(lats, start=1):
        conn.execute(
          "INSERT INTO nodes VALUES (?, ?, 13.0, 40.0, 0.0, 12.0, 26.0, 8)",
          (node_id, lat),
        )
      conn.commit()
      conn.close()

      sample_offsets = np.arange(0.0, 20.1, 5.0)
      samples = {
        "lat": 52.0 + sample_offsets / meters_per_deg,
        "lon": np.full(sample_offsets.shape, 13.0),
        "alt": np.full(sample_offsets.shape, 40.0),
        "bearing_deg": np.zeros(sample_offsets.shape),
        "v_ego": np.full(sample_offsets.shape, 12.0),
        "v_cruise_kph": np.full(sample_offsets.shape, 80.0),
        "t_unix": sample_offsets,
        "curvature": np.zeros(sample_offsets.shape),
      }
      path = resample_path(samples, 20.0)
      lookup = AutospeedLookup(bins)
      grid_nodes = match_nodes(path, lookup)
      self.assertEqual(grid_nodes[0], 1)
      self.assertEqual(grid_nodes[-1], 3)
      self.assertNotIn(2, grid_nodes)

      speeds = np.interp(path["distance_m"], [0.0, 20.0], [10.0, 14.0])
      filled = fill_node_recommendations(samples, path, speeds, lookup)
      self.assertIn(2, filled)
      expected = float(np.interp(10.0, path["distance_m"], speeds))
      self.assertAlmostEqual(filled[2][0], expected, places=3)
      written = write_recommendations(bins, "route", "same_time", filled)
      self.assertEqual(written, 3)
      conn = sqlite3.connect(bins)
      row = conn.execute(
        "SELECT v_rec_mps FROM node_speed_rec WHERE node_id = 2 AND pareto = 'same_time'"
      ).fetchone()
      conn.close()
      self.assertAlmostEqual(row[0], expected, places=3)
      self.assertGreater(path_distance_m(samples["lat"], samples["lon"])[-1], 19.0)

  def test_speed_caps_recorded_max_when_node_has_five_samples(self):
    with tempfile.TemporaryDirectory() as tmp:
      bins = Path(tmp) / "bins.sqlite"
      conn = sqlite3.connect(bins)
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
      node2_lat = 52.0 + 20.0 / 111_320.0
      conn.execute("INSERT INTO nodes VALUES (1, 52.0, 13.0, 40.0, 0.0, 12.0, 26.0, 5)")
      conn.execute("INSERT INTO node_stats VALUES (1, 'v_ego', 5, 10.0, 12.0, 13.0, 12.0, 9.0, 14.0)")
      conn.execute("INSERT INTO nodes VALUES (2, ?, 13.0, 40.0, 0.0, 12.0, 26.0, 4)", (node2_lat,))
      conn.execute("INSERT INTO node_stats VALUES (2, 'v_ego', 4, 10.0, 12.0, 13.0, 12.0, 9.0, 14.0)")
      conn.commit()
      conn.close()

      lookup = AutospeedLookup(bins)
      path = {
        "distance_m": np.array([0.0, 10.0, 20.0, 30.0]),
        "v_ego": np.array([16.0, 16.0, 16.0, 16.0]),
        "v_cruise_kph": np.array([80.0, 80.0, 80.0, 80.0]),
        "lat": np.array([52.0, 52.0, node2_lat, node2_lat]),
        "lon": np.array([13.0, 13.0, 13.0, 13.0]),
        "alt": np.array([40.0, 40.0, 40.0, 40.0]),
        "bearing_deg": np.array([0.0, 0.0, 0.0, 0.0]),
        "curvature": np.array([0.0, 0.0, 0.0, 0.0]),
      }
      capped = speed_caps(path, lookup, cap_recorded_speed=True)
      self.assertAlmostEqual(float(capped[1]), 14.0)
      self.assertGreater(float(capped[2]), 14.0)
      uncapped = speed_caps(path, lookup, cap_recorded_speed=False)
      self.assertGreater(float(uncapped[1]), 14.0)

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
