import json
import sqlite3
import tempfile
from pathlib import Path

from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.controls.lib.autospeed import OSM_SPEED_OFFSET_MS, AutospeedLookup
from openpilot.tools.autospeed.enrich_autospeed_osm import (
  SegmentIndex,
  bbox_key,
  enrich_bins,
  match_node,
  parse_speed_tag,
  resolve_maxspeed,
  ways_to_segments,
)
from openpilot.tools.autospeed.map_autospeed_bins import load_map_data


def write_node_db(path: Path, nodes: list[tuple]) -> None:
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
  conn.executemany("INSERT INTO nodes VALUES (?,?,?,?,?,?,?,?)", nodes)
  for node_id, *_ in nodes:
    conn.execute(
      "INSERT INTO node_stats VALUES (?, 'v_ego_free', 6, 10, 12, 14, 12, 9, 16)",
      (node_id,),
    )
    conn.execute(
      "INSERT INTO node_stats VALUES (?, 'curvature', 8, 0, 0, 0, 0, 0, 0)",
      (node_id,),
    )
  conn.commit()
  conn.close()


class TestAutospeedOsm(OpenpilotTestCase):
  def test_parse_explicit_and_unlimited_tags(self):
    speed, unlimited = parse_speed_tag("50")
    self.assertFalse(unlimited)
    self.assertAlmostEqual(speed, 50.0 / 3.6)
    speed, unlimited = parse_speed_tag("30 mph")
    self.assertAlmostEqual(speed, 30.0 * 0.44704)
    speed, unlimited = parse_speed_tag("none")
    self.assertTrue(unlimited)
    self.assertIsNone(speed)
    speed, unlimited = parse_speed_tag("DE:urban")
    self.assertAlmostEqual(speed, 50.0 / 3.6)

  def test_resolve_directional_and_highway_default(self):
    speed, source = resolve_maxspeed(
      {"maxspeed": "100", "maxspeed:forward": "80", "highway": "primary"},
      "forward",
    )
    self.assertEqual(source, "directional")
    self.assertAlmostEqual(speed, 80.0 / 3.6)

    speed, source = resolve_maxspeed({"highway": "residential"}, "forward")
    self.assertEqual(source, "highway_default")
    self.assertAlmostEqual(speed, 50.0 / 3.6)

    speed, source = resolve_maxspeed({"maxspeed:type": "DE:rural", "highway": "residential"}, "forward")
    self.assertEqual(source, "maxspeed_type")
    self.assertAlmostEqual(speed, 100.0 / 3.6)

    speed, source = resolve_maxspeed({"highway": "motorway"}, "forward")
    self.assertEqual(source, "unlimited")
    self.assertIsNone(speed)

  def test_match_aligned_segment_and_reject_crossing(self):
    ways = [
      {
        "id": 10,
        "tags": {"highway": "residential", "maxspeed": "30"},
        "geometry": [
          {"lat": 52.00000, "lon": 13.00000},
          {"lat": 52.00040, "lon": 13.00000},
        ],
      },
      {
        "id": 11,
        "tags": {"highway": "residential", "maxspeed": "50"},
        "geometry": [
          {"lat": 52.00010, "lon": 12.99970},
          {"lat": 52.00010, "lon": 13.00030},
        ],
      },
    ]
    index = SegmentIndex(20.0)
    for segment in ways_to_segments(ways):
      index.add(segment)

    matched = match_node(52.00010, 13.00000, 0.0, index)
    self.assertIsNotNone(matched)
    self.assertEqual(matched["way_id"], 10)
    self.assertAlmostEqual(matched["maxspeed_mps"], 30.0 / 3.6)

    rejected = match_node(52.00010, 13.00000, 90.0, index)
    self.assertIsNotNone(rejected)
    self.assertEqual(rejected["way_id"], 11)

  def test_match_long_segment_away_from_endpoints(self):
    ways = [{
      "id": 20,
      "tags": {"highway": "primary", "maxspeed": "100"},
      "geometry": [
        {"lat": 52.00000, "lon": 13.00000},
        {"lat": 52.00200, "lon": 13.00000},
      ],
    }]
    index = SegmentIndex(20.0)
    for segment in ways_to_segments(ways):
      index.add(segment)
    matched = match_node(52.00100, 13.00005, 0.0, index)
    self.assertIsNotNone(matched)
    self.assertEqual(matched["way_id"], 20)
    self.assertLess(matched["match_distance_m"], 5.0)

  def test_enrichment_writes_node_osm_and_cruise_ignores_it(self):
    with tempfile.TemporaryDirectory() as tmp:
      bins = Path(tmp) / "bins.sqlite"
      cache = Path(tmp) / "osm_ways.json"
      write_node_db(bins, [
        (1, 52.00010, 13.00000, 40.0, 0.0, 12.0, 26.0, 8),
        (2, 52.00028, 13.00000, 40.0, 0.0, 10.0, 23.0, 8),
      ])
      conn = sqlite3.connect(bins)
      conn.execute("INSERT INTO node_links VALUES (1, 2, 20.0, 0.0, 0.0, 0.0, 3)")
      conn.close()

      from openpilot.tools.autospeed.enrich_autospeed_osm import node_bbox
      conn = sqlite3.connect(bins)
      bbox = node_bbox(conn)
      conn.close()
      cache.write_text(json.dumps({
        "bbox": bbox_key(bbox),
        "complete": True,
        "ways": [{
          "id": 10,
          "tags": {"highway": "residential", "maxspeed": "30"},
          "geometry": [
            {"lat": 52.00000, "lon": 13.00000},
            {"lat": 52.00040, "lon": 13.00000},
          ],
        }],
      }), encoding="utf-8")

      matched, unmatched = enrich_bins(bins, cache)
      self.assertEqual(matched, 2)
      self.assertEqual(unmatched, 0)

      conn = sqlite3.connect(bins)
      rows = list(conn.execute("SELECT node_id, maxspeed_mps, source FROM node_osm ORDER BY node_id"))
      conn.close()
      self.assertEqual([row[0] for row in rows], [1, 2])
      self.assertTrue(all(row[2] == "explicit" for row in rows))
      self.assertAlmostEqual(rows[0][1], 30.0 / 3.6)

      lookup = AutospeedLookup(bins)
      vector = lookup.cruise_vector(
        52.00010, 13.00000, 40.0, 0.0, 10.0, 30.0,
        use_database_speed=True, use_database_curvature=False, use_osm_speed=True,
      )
      self.assertIsNotNone(vector)
      self.assertTrue(any(src == "osm" for src in vector.sources))
      self.assertAlmostEqual(OSM_SPEED_OFFSET_MS, 3.0 / 3.6)
      self.assertLess(float(min(vector.speeds)), 30.0 / 3.6 + OSM_SPEED_OFFSET_MS + 1e-6)
      self.assertGreater(float(min(vector.speeds)), 30.0 / 3.6)

      without_osm = lookup.cruise_vector(
        52.00010, 13.00000, 40.0, 0.0, 10.0, 30.0,
        use_database_speed=True, use_database_curvature=False, use_osm_speed=False,
      )
      self.assertIsNotNone(without_osm)
      self.assertTrue(any(src.startswith("free_flow") for src in without_osm.sources))
      self.assertFalse(any(src == "osm" for src in without_osm.sources))

      data = load_map_data(bins)
      self.assertAlmostEqual(data["bins"][0][10], 30.0 / 3.6, places=3)
      self.assertEqual(data["bins"][0][11], "explicit")

  def test_higher_osm_limit_keeps_free_flow(self):
    with tempfile.TemporaryDirectory() as tmp:
      bins = Path(tmp) / "bins.sqlite"
      write_node_db(bins, [
        (1, 52.00010, 13.00000, 40.0, 0.0, 12.0, 26.0, 8),
      ])
      conn = sqlite3.connect(bins)
      conn.execute(
        """
        CREATE TABLE node_osm (
          node_id INTEGER PRIMARY KEY, way_id INTEGER, highway TEXT, maxspeed_mps REAL,
          source TEXT, match_distance_m REAL, heading_error_deg REAL
        )
        """
      )
      conn.execute("INSERT INTO node_osm VALUES (1, 10, 'primary', 27.8, 'explicit', 1.0, 0.0)")
      conn.commit()
      conn.close()

      lookup = AutospeedLookup(bins)
      vector = lookup.cruise_vector(
        52.00010, 13.00000, 40.0, 0.0, 10.0, 30.0,
        use_database_speed=True, use_database_curvature=False, use_osm_speed=True,
      )
      self.assertIsNotNone(vector)
      self.assertTrue(any(src.startswith("free_flow") for src in vector.sources))
      self.assertFalse(any(src == "osm" for src in vector.sources))

  def test_unlimited_and_unmatched_osm_do_not_limit_cruise(self):
    with tempfile.TemporaryDirectory() as tmp:
      bins = Path(tmp) / "bins.sqlite"
      write_node_db(bins, [
        (1, 52.00010, 13.00000, 40.0, 0.0, 12.0, 26.0, 8),
        (2, 52.00028, 13.00000, 40.0, 0.0, 10.0, 23.0, 8),
      ])
      conn = sqlite3.connect(bins)
      conn.execute("INSERT INTO node_links VALUES (1, 2, 20.0, 0.0, 0.0, 0.0, 3)")
      conn.execute(
        """
        CREATE TABLE node_osm (
          node_id INTEGER PRIMARY KEY, way_id INTEGER, highway TEXT, maxspeed_mps REAL,
          source TEXT, match_distance_m REAL, heading_error_deg REAL
        )
        """
      )
      conn.execute("INSERT INTO node_osm VALUES (1, 10, 'motorway', NULL, 'unlimited', 1.0, 0.0)")
      conn.commit()
      conn.close()

      lookup = AutospeedLookup(bins)
      unlimited = lookup.match_node(52.00010, 13.00000, 40.0, 0.0)
      unmatched = lookup.match_node(52.00028, 13.00000, 40.0, 0.0)
      self.assertIsNotNone(unlimited)
      self.assertTrue(unlimited.osm_unlimited)
      self.assertIsNone(unlimited.osm_speed)
      self.assertIsNotNone(unmatched)
      self.assertFalse(unmatched.osm_unlimited)
      self.assertIsNone(unmatched.osm_speed)

      vector = lookup.cruise_vector(
        52.00010, 13.00000, 40.0, 0.0, 10.0, 30.0,
        use_database_speed=False, use_database_curvature=False, use_osm_speed=True,
      )
      self.assertIsNotNone(vector)
      self.assertFalse(any(src == "osm" for src in vector.sources))
      self.assertTrue(all(abs(speed - 30.0) < 1e-6 for speed in vector.speeds))
