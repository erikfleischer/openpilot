import math
import sqlite3
import tempfile
from pathlib import Path

import numpy as np

import openpilot.cereal.messaging as messaging
from openpilot.common.test import OpenpilotTestCase
from openpilot.common.params import Params
from openpilot.common.hardware import PC
from openpilot.selfdrive.controls.lib.autospeed import (
  DEFAULT_BINS, T_IDXS, AutospeedLookup, bool_param_or_default, recorded_speed,
)
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import shape_cruise_speed_limit
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import T_IDXS as T_IDXS_MPC
from openpilot.selfdrive.controls.lib.longitudinal_planner import (
  GPS_SERVICES, LongitudinalPlanner, latest_gps_fix, v_cruise_limited_at_horizon,
)
from openpilot.tools.autospeed.bin_autospeed_db import free_flow_mask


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
  # Two northbound nodes about 20 m apart.
  nodes = [
    (1, 52.00000, 13.00000, 40.0, 0.0, 12.0, 26.0, 8),
    (2, 52.00018, 13.00000, 40.0, 0.0, 10.0, 23.0, 8),
  ]
  conn.executemany("INSERT INTO nodes VALUES (?,?,?,?,?,?,?,?)", nodes)
  stats = [
    (1, "v_ego_free", 6, 10.0, 12.0, 14.0, 12.0, 9.0, 16.0),
    (2, "v_ego_free", 4, 8.0, 9.0, 10.0, 9.0, 7.0, 11.0),
    (1, "curvature", 8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (2, "curvature", 8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
  ]
  conn.executemany("INSERT INTO node_stats VALUES (?,?,?,?,?,?,?,?,?)", stats)
  conn.execute("INSERT INTO node_links VALUES (1, 2, 20.0, 0.0, 0.0, 0.0, 3)")
  conn.commit()
  conn.close()


class TestAutospeed(OpenpilotTestCase):
  def test_recorded_speed_thresholds(self):
    self.assertEqual(recorded_speed(3, 20.0, 18.0), (None, None))
    self.assertEqual(recorded_speed(4, 20.0, 18.0), (20.0, "free_flow_max"))
    self.assertEqual(recorded_speed(6, 20.0, 18.0), (18.0, "free_flow_q90"))

  def test_default_bins_path(self):
    if PC:
      self.assertEqual(DEFAULT_BINS, Path.home() / ".comma" / "autospeed" / "autospeed_bins.sqlite")
    else:
      self.assertEqual(DEFAULT_BINS, Path("/data/autospeed/autospeed_bins.sqlite"))

  def test_missing_database_is_inactive(self):
    lookup = AutospeedLookup(Path("/tmp/does-not-exist-autospeed-bins.sqlite"))
    self.assertFalse(lookup.loaded)
    self.assertIsNone(lookup.cruise_vector(52.0, 13.0, 40.0, 0.0, 12.0, 30.0))

  def test_deferred_load_skips_database_until_requested(self):
    with tempfile.TemporaryDirectory() as tmp:
      path = Path(tmp) / "bins.sqlite"
      write_bins(path)
      lookup = AutospeedLookup(path, load=False)
      self.assertFalse(lookup.loaded)
      self.assertEqual(lookup.nodes, [])
      lookup.load()
      self.assertTrue(lookup.loaded)
      self.assertEqual(len(lookup.nodes), 2)

  def test_match_and_vector_uses_free_flow_limits(self):
    with tempfile.TemporaryDirectory() as tmp:
      path = Path(tmp) / "bins.sqlite"
      write_bins(path)
      lookup = AutospeedLookup(path)
      self.assertTrue(lookup.loaded)
      matched = lookup.match_node(52.00000, 13.00000, 40.0, 5.0)
      self.assertIsNotNone(matched)
      self.assertEqual(matched.node_id, 1)
      self.assertIsNone(lookup.match_node(52.00000, 13.00000, 40.0, 90.0))
      # 30 m above the node. A tight vertical fix still rejects it; a coarse one does not.
      self.assertIsNone(lookup.match_node(52.00000, 13.00000, 70.0, 0.0))
      self.assertIsNone(lookup.match_node(52.00000, 13.00000, 70.0, 0.0, vertical_accuracy_m=4.0))
      relaxed = lookup.match_node(52.00000, 13.00000, 70.0, 0.0, vertical_accuracy_m=8.0)
      self.assertIsNotNone(relaxed)
      self.assertEqual(relaxed.node_id, 1)
      self.assertIsNone(lookup.match_node(52.00000, 13.00000, 70.0, 90.0, vertical_accuracy_m=8.0))
      self.assertIsNone(lookup.match_node(52.1, 13.1, 70.0, 0.0, vertical_accuracy_m=8.0))

      vector = lookup.cruise_vector(
        52.00000, 13.00000, 40.0, 0.0, 10.0, 30.0,
        use_database_speed=True, use_database_curvature=False, use_osm_speed=False,
      )
      self.assertIsNotNone(vector)
      self.assertEqual(vector.matched_node_id, 1)
      self.assertEqual(vector.path_ids[0], 1)
      self.assertIn(2, vector.path_ids)
      self.assertEqual(len(vector.speeds), len(T_IDXS))
      self.assertTrue(np.all(vector.speeds <= 30.0 + 1e-6))
      self.assertLess(float(np.min(vector.speeds)), 30.0)
      self.assertTrue(any(src.startswith("free_flow") for src in vector.sources))

      unshaped = np.full(T_IDXS.shape, 30.0)
      for i, t in enumerate(T_IDXS):
        node = lookup.node_at_distance(
          [lookup.nodes[lookup.by_id[nid]] for nid in vector.path_ids],
          vector.path_dist_m,
          10.0 * float(t),
        )
        recorded, _ = recorded_speed(node.n_free, node.v_free_max, node.v_free_q90)
        if recorded is not None and recorded < unshaped[i]:
          unshaped[i] = recorded
      expected = np.minimum(shape_cruise_speed_limit(unshaped, np.zeros(T_IDXS.shape)), 30.0)
      np.testing.assert_allclose(vector.speeds, expected, atol=1e-6)
      self.assertTrue(np.any(vector.speeds < unshaped - 1e-6))

  def test_unmatched_pose_returns_none(self):
    with tempfile.TemporaryDirectory() as tmp:
      path = Path(tmp) / "bins.sqlite"
      write_bins(path)
      lookup = AutospeedLookup(path)
      self.assertIsNone(lookup.cruise_vector(52.1, 13.1, 40.0, 0.0, 10.0, 30.0))

  def test_free_flow_mask_ignores_lead_following(self):
    data = {
      "lead_one_present": np.array([1, 0, 1]),
      "lead_one_prob": np.array([0.9, 0.1, 0.2]),
      "lead_two_present": np.array([0, 0, 1]),
      "lead_two_prob": np.array([0.0, 0.0, 0.8]),
    }
    mask = free_flow_mask(data)
    np.testing.assert_array_equal(mask, np.array([False, True, False]))

  def test_latest_gps_prefers_newest_fix(self):
    class Msg:
      def __init__(self, lat, fix=True, acc=3.0):
        self.latitude = lat
        self.longitude = 13.0
        self.altitude = 40.0
        self.bearingDeg = 0.0
        self.hasFix = fix
        self.horizontalAccuracy = acc

    sm = {
      "gpsLocationExternal": Msg(52.1),
      "gpsLocation": Msg(52.2),
    }
    gps = latest_gps_fix(sm)
    self.assertIsNotNone(gps)
    self.assertTrue(math.isclose(gps.latitude, 52.1) or math.isclose(gps.latitude, 52.2))

    sm_nofix = {"gpsLocationExternal": Msg(52.1, fix=False), "gpsLocation": Msg(52.2, fix=False)}
    self.assertIsNone(latest_gps_fix(sm_nofix))
    self.assertIsNone(latest_gps_fix({}))
    self.assertIsNone(latest_gps_fix({"gpsLocation": Msg(52.2, acc=12.0)}))

  def test_missing_gps_does_not_invalidate_planner_checks(self):
    sm = messaging.SubMaster(
      ['carControl', 'carState', 'controlsState', 'radarState', 'modelV2', 'selfdriveState',
       'vehicleParameters', *GPS_SERVICES],
      poll='modelV2',
      ignore_alive=list(GPS_SERVICES),
      ignore_avg_freq=list(GPS_SERVICES),
      ignore_valid=list(GPS_SERVICES),
    )
    self.assertFalse(sm.alive['gpsLocation'])
    self.assertFalse(sm.alive['gpsLocationExternal'])
    self.assertTrue(sm.all_checks(list(GPS_SERVICES)))

    unchecked = messaging.SubMaster(list(GPS_SERVICES))
    self.assertFalse(unchecked.all_checks())

  def test_autospeed_settings_default_enabled(self):
    params = Params()
    params.remove("AutospeedSpeedLimit")
    params.remove("AutospeedCurvatureLimit")
    params.remove("AutospeedOsmSpeedLimit")
    params.remove("AutospeedSpeedRec")
    self.assertTrue(bool_param_or_default(params, "AutospeedSpeedLimit"))
    self.assertFalse(bool_param_or_default(params, "AutospeedCurvatureLimit"))
    self.assertTrue(bool_param_or_default(params, "AutospeedOsmSpeedLimit"))
    self.assertTrue(bool_param_or_default(params, "AutospeedSpeedRec"))
    params.put_bool("AutospeedSpeedLimit", False, block=True)
    params.put_bool("AutospeedCurvatureLimit", False, block=True)
    params.put_bool("AutospeedOsmSpeedLimit", False, block=True)
    params.put_bool("AutospeedSpeedRec", False, block=True)
    self.assertFalse(bool_param_or_default(params, "AutospeedSpeedLimit"))
    self.assertFalse(bool_param_or_default(params, "AutospeedCurvatureLimit"))
    self.assertFalse(bool_param_or_default(params, "AutospeedOsmSpeedLimit"))
    self.assertFalse(bool_param_or_default(params, "AutospeedSpeedRec"))
    params.remove("AutospeedSpeedLimit")
    params.remove("AutospeedCurvatureLimit")
    params.remove("AutospeedOsmSpeedLimit")
    params.remove("AutospeedSpeedRec")

  def test_database_speed_toggle_skips_free_flow_limits(self):
    with tempfile.TemporaryDirectory() as tmp:
      path = Path(tmp) / "bins.sqlite"
      write_bins(path)
      lookup = AutospeedLookup(path)
      vector = lookup.cruise_vector(
        52.00000, 13.00000, 40.0, 0.0, 10.0, 30.0,
        use_database_speed=False, use_database_curvature=False, use_osm_speed=False,
        use_speed_rec=False,
      )
      self.assertIsNone(vector)

      limited = lookup.cruise_vector(
        52.00000, 13.00000, 40.0, 0.0, 10.0, 30.0,
        use_database_speed=True, use_database_curvature=False, use_osm_speed=False,
      )
      self.assertIsNotNone(limited)
      self.assertTrue(any(src.startswith("free_flow") for src in limited.sources))

      unlimited = lookup.cruise_vector(
        52.00000, 13.00000, 40.0, 0.0, 10.0, 30.0,
        use_database_speed=False, use_database_curvature=True, use_osm_speed=False,
      )
      self.assertIsNotNone(unlimited)
      self.assertFalse(any(src.startswith("free_flow") for src in unlimited.sources))
      np.testing.assert_allclose(unlimited.speeds, 30.0, atol=1e-6)

  def test_database_curvature_toggle_limits_speed(self):
    with tempfile.TemporaryDirectory() as tmp:
      path = Path(tmp) / "bins.sqlite"
      write_bins(path)
      conn = sqlite3.connect(path)
      conn.execute("UPDATE node_stats SET q50=0.02, q90=0.02 WHERE signal='curvature'")
      conn.commit()
      conn.close()
      lookup = AutospeedLookup(path)
      without_curve = lookup.cruise_vector(
        52.00000, 13.00000, 40.0, 0.0, 10.0, 30.0,
        use_database_speed=False, use_database_curvature=False, use_osm_speed=False,
        use_speed_rec=False,
      )
      self.assertIsNone(without_curve)
      with_curve = lookup.cruise_vector(
        52.00000, 13.00000, 40.0, 0.0, 10.0, 30.0,
        use_database_speed=False, use_database_curvature=True, use_osm_speed=False,
      )
      self.assertIsNotNone(with_curve)
      self.assertTrue(any(src == "database_curvature" for src in with_curve.sources))
      self.assertLess(float(np.min(with_curve.speeds)), 30.0)

  def test_v_cruise_limited_uses_five_second_horizon(self):
    cruise_v = np.linspace(30.0, 10.0, len(T_IDXS_MPC))
    limited = v_cruise_limited_at_horizon(cruise_v)
    expected = float(np.interp(5.0, T_IDXS_MPC, cruise_v))
    self.assertAlmostEqual(limited, expected)
    self.assertGreater(limited, float(np.min(cruise_v)))
    self.assertLess(limited, float(cruise_v[0]))

  def test_planner_skips_database_load_when_both_settings_disabled(self):
    from opendbc.car.honda.interface import CarInterface
    from opendbc.car.honda.values import CAR

    params = Params()
    params.put_bool("AutospeedSpeedLimit", False, block=True)
    params.put_bool("AutospeedCurvatureLimit", False, block=True)
    params.put_bool("AutospeedOsmSpeedLimit", False, block=True)
    params.put_bool("AutospeedSpeedRec", False, block=True)
    try:
      planner = LongitudinalPlanner(CarInterface.get_non_essential_params(CAR.HONDA_CIVIC))
      self.assertFalse(planner.autospeed._load_attempted)
      self.assertFalse(planner.autospeed.loaded)
      self.assertEqual(planner._autospeed_cruise({}, 10.0, 30.0, 1), 30.0)
      self.assertFalse(planner.autospeed._load_attempted)

      params.put_bool("AutospeedOsmSpeedLimit", True, block=True)
      planner._autospeed_cruise({}, 10.0, 30.0, 1)
      self.assertTrue(planner.autospeed._load_attempted)
    finally:
      params.remove("AutospeedSpeedLimit")
      params.remove("AutospeedCurvatureLimit")
      params.remove("AutospeedOsmSpeedLimit")
      params.remove("AutospeedSpeedRec")
