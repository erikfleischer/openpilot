#!/usr/bin/env python3
"""Create or update road nodes from an autospeed sample database.

Samples are aggregated to nodes on the driven roads:
  - nearby samples with similar heading and altitude share a node
  - each node sits at the centroid of its samples
  - altitude is used to separate road levels, with enough tolerance for
    GPS altitude differences between visits to the same road

A sample is kept only when CAN is valid, the gear is drive, GPS has a fix,
GPS accuracy is at most --max-gps-accuracy, and altitude is present.

Each node stores the sample count and, for every aggregated signal,
the 10/50/90 percent quantiles, average, minimum, and maximum.

Connections between nodes are estimated from node location and heading:
a destination node is a candidate when it lies ahead of the source heading
and its own heading stays compatible. The maximum connection distance is
--link-time seconds times the source node's average speed, plus the node
radius so centroid spacing does not cut a road hop.
Each source node keeps at most one connection per 30 deg direction section,
and that connection is the closest candidate in the section.
Observed 1 Hz transitions from the sample database are stored on the
same links.

The sample database is read from the default autospeed directory unless --db is
given: /data/autospeed on a comma device, otherwise ~/.comma/autospeed. Nodes
are written to autospeed_bins.sqlite in that directory unless --bins is given.
Re-running the script updates the nodes from the current sample database.
"""

from __future__ import annotations

import argparse
import math
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

from openpilot.selfdrive.controls.lib.autospeed import AUTOSPEED_DIR, DEFAULT_BINS  # noqa: E402

DEFAULT_DB = AUTOSPEED_DIR / "autospeed.sqlite"

NODE_RADIUS_M = 8.0
ALT_TOL_M = 12.0
HEADING_TOL_DEG = 30.0
BEARING_SECTION_DEG = 30.0
METERS_PER_DEG = 111_320.0
DEFAULT_MAX_GPS_ACCURACY_M = 10.0
DEFAULT_LINK_TIME_S = 1.5
DEFAULT_MAX_HEADING_ERROR_DEG = 50.0
DEFAULT_MAX_BEARING_DELTA_DEG = 60.0
MIN_LINK_DISTANCE_M = 2.5
LINK_POLICY = "closest_per_30deg_section_time_limit"

STAT_SIGNALS = (
  "v_ego",
  "curvature",
  "v_cruise",
  "altitude",
  "lead_one_prob",
  "lead_one_v",
  "lead_two_prob",
  "lead_two_v",
)
FREE_FLOW_LEAD_PROB = 0.5
FREE_FLOW_STATS_VERSION = "v_ego_free_v1"

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS nodes (
  node_id INTEGER PRIMARY KEY,
  lat REAL NOT NULL,
  lon REAL NOT NULL,
  alt REAL NOT NULL,
  bearing_deg REAL NOT NULL,
  avg_speed REAL,
  max_link_distance_m REAL NOT NULL,
  n_samples INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS node_stats (
  node_id INTEGER NOT NULL,
  signal TEXT NOT NULL,
  n INTEGER NOT NULL,
  q10 REAL,
  q50 REAL,
  q90 REAL,
  mean REAL,
  min REAL,
  max REAL,
  PRIMARY KEY (node_id, signal)
);

CREATE TABLE IF NOT EXISTS node_links (
  from_node INTEGER NOT NULL,
  to_node INTEGER NOT NULL,
  distance_m REAL NOT NULL,
  heading_error_deg REAL NOT NULL,
  dest_heading_error_deg REAL NOT NULL,
  bearing_delta_deg REAL NOT NULL,
  n_observed INTEGER NOT NULL,
  PRIMARY KEY (from_node, to_node)
);

CREATE INDEX IF NOT EXISTS idx_nodes_center ON nodes(lat, lon);
CREATE INDEX IF NOT EXISTS idx_node_stats_signal ON node_stats(signal);
CREATE INDEX IF NOT EXISTS idx_node_links_to ON node_links(to_node);
"""


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--db", type=Path, default=DEFAULT_DB,
                      help="input sample SQLite database")
  parser.add_argument("--bins", type=Path, default=DEFAULT_BINS,
                      help="output node SQLite database")
  parser.add_argument("--node-radius-m", type=float, default=NODE_RADIUS_M,
                      help="maximum sample distance from a road node in meters")
  parser.add_argument("--alt-tol-m", type=float, default=ALT_TOL_M,
                      help="maximum altitude difference for sharing a node")
  parser.add_argument("--heading-tol-deg", type=float, default=HEADING_TOL_DEG,
                      help="maximum heading difference for sharing a node")
  parser.add_argument("--max-gps-accuracy", type=float, default=DEFAULT_MAX_GPS_ACCURACY_M,
                      help="drop samples with GPS accuracy worse than this many meters")
  parser.add_argument("--link-time", type=float, default=DEFAULT_LINK_TIME_S,
                      help="connection distance limit as this many seconds times average speed")
  parser.add_argument("--max-heading-error", type=float, default=DEFAULT_MAX_HEADING_ERROR_DEG,
                      help="maximum angle between source heading and the link direction")
  parser.add_argument("--max-bearing-delta", type=float, default=DEFAULT_MAX_BEARING_DELTA_DEG,
                      help="maximum heading difference between connected nodes")
  parser.add_argument("--overwrite", action="store_true",
                      help="replace an existing node database")
  return parser.parse_args()


def connect_ro(path: Path) -> sqlite3.Connection:
  return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def source_fingerprint(conn: sqlite3.Connection) -> dict[str, str]:
  n, t_min, t_max, driving = conn.execute(
    "SELECT COUNT(*), MIN(t_unix), MAX(t_unix), SUM(driving_valid) FROM samples"
  ).fetchone()
  return {
    "source_rows": str(n),
    "source_t_min": str(t_min),
    "source_t_max": str(t_max),
    "source_driving_rows": str(driving),
  }


def read_meta(conn: sqlite3.Connection) -> dict[str, str]:
  try:
    return {key: value for key, value in conn.execute("SELECT key, value FROM meta")}
  except sqlite3.Error:
    return {}


def write_meta(conn: sqlite3.Connection, values: dict[str, str]) -> None:
  conn.execute("DELETE FROM meta")
  conn.executemany("INSERT INTO meta(key, value) VALUES (?, ?)", list(values.items()))


def angle_diff_deg(a: float, b: float) -> float:
  delta = abs(a - b) % 360.0
  return min(delta, 360.0 - delta)


def circular_mean_deg(sin_sum: float, cos_sum: float) -> float:
  if sin_sum == 0.0 and cos_sum == 0.0:
    return 0.0
  return math.degrees(math.atan2(sin_sum, cos_sum)) % 360.0


def displacement_m(lat1: float, lon1: float, lat2: float, lon2: float) -> tuple[float, float, float]:
  north = (lat2 - lat1) * METERS_PER_DEG
  east = (lon2 - lon1) * METERS_PER_DEG * math.cos(math.radians((lat1 + lat2) * 0.5))
  return east, north, math.hypot(east, north)


def travel_bearing_deg(east_m: float, north_m: float) -> float:
  return math.degrees(math.atan2(east_m, north_m)) % 360.0


def load_samples(conn: sqlite3.Connection) -> dict[str, np.ndarray]:
  n = conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0]
  if not n:
    raise RuntimeError("sample database contains no rows")

  data = {
    "v_ego": np.full(n, np.nan),
    "curvature": np.full(n, np.nan),
    "v_cruise": np.full(n, np.nan),
    "altitude": np.full(n, np.nan),
    "lead_one_prob": np.full(n, np.nan),
    "lead_one_v": np.full(n, np.nan),
    "lead_one_present": np.full(n, -1, dtype=np.int32),
    "lead_two_prob": np.full(n, np.nan),
    "lead_two_v": np.full(n, np.nan),
    "lead_two_present": np.full(n, -1, dtype=np.int32),
    "latitude": np.full(n, np.nan),
    "longitude": np.full(n, np.nan),
    "bearing_deg": np.full(n, np.nan),
    "gps_accuracy": np.full(n, np.nan),
    "gps_has_fix": np.full(n, -1, dtype=np.int32),
    "can_valid": np.full(n, -1, dtype=np.int32),
    "gear_shifter": np.empty(n, dtype=object),
    "driving_valid": np.full(n, -1, dtype=np.int32),
  }
  float_keys = (
    "v_ego", "curvature", "v_cruise", "altitude",
    "lead_one_prob", "lead_one_v", "lead_two_prob", "lead_two_v",
    "latitude", "longitude", "bearing_deg", "gps_accuracy",
  )

  cursor = conn.execute(
    """
    SELECT v_ego, curvature, v_cruise, altitude,
           lead_one_prob, lead_one_v, lead_one_present,
           lead_two_prob, lead_two_v, lead_two_present,
           latitude, longitude, bearing_deg, gps_accuracy, gps_has_fix,
           can_valid, gear_shifter, driving_valid
    FROM samples
    ORDER BY rowid
    """
  )
  i = 0
  for row in cursor:
    for key, value in zip(float_keys, row[:6] + row[7:9] + row[10:14], strict=True):
      if value is not None:
        data[key][i] = float(value)
    data["lead_one_present"][i] = -1 if row[6] is None else int(row[6])
    data["lead_two_present"][i] = -1 if row[9] is None else int(row[9])
    data["gps_has_fix"][i] = -1 if row[14] is None else int(row[14])
    data["can_valid"][i] = -1 if row[15] is None else int(row[15])
    data["gear_shifter"][i] = "" if row[16] is None else str(row[16])
    data["driving_valid"][i] = -1 if row[17] is None else int(row[17])
    i += 1
  if i != n:
    raise RuntimeError(f"expected {n} samples, read {i}")
  return data


def filter_samples(data: dict[str, np.ndarray], max_gps_accuracy: float) -> np.ndarray:
  return (
    (data["can_valid"] == 1)
    & (data["gear_shifter"] == "drive")
    & (data["driving_valid"] == 1)
    & (data["gps_has_fix"] == 1)
    & np.isfinite(data["latitude"])
    & np.isfinite(data["longitude"])
    & np.isfinite(data["bearing_deg"])
    & np.isfinite(data["altitude"])
    & np.isfinite(data["gps_accuracy"])
    & (data["gps_accuracy"] <= max_gps_accuracy)
  )


def lead_is_clear(present: np.ndarray, prob: np.ndarray) -> np.ndarray:
  absent = present != 1
  low_prob = ~np.isfinite(prob) | (prob <= FREE_FLOW_LEAD_PROB)
  return absent | low_prob


def free_flow_mask(data: dict[str, np.ndarray]) -> np.ndarray:
  return (
    lead_is_clear(data["lead_one_present"], data["lead_one_prob"])
    & lead_is_clear(data["lead_two_present"], data["lead_two_prob"])
  )


def signal_values(data: dict[str, np.ndarray], signal: str, mask: np.ndarray) -> np.ndarray:
  values = data[signal][mask]
  if signal == "lead_one_v":
    values = np.where(data["lead_one_present"][mask] == 1, values, np.nan)
  elif signal == "lead_two_v":
    values = np.where(data["lead_two_present"][mask] == 1, values, np.nan)
  return values


def summarize(values: np.ndarray) -> tuple[int, float | None, float | None, float | None,
                                           float | None, float | None, float | None]:
  finite = values[np.isfinite(values)]
  n = int(finite.size)
  if n == 0:
    return 0, None, None, None, None, None, None
  q10, q50, q90 = np.percentile(finite, [10.0, 50.0, 90.0])
  return (
    n,
    float(q10),
    float(q50),
    float(q90),
    float(np.mean(finite)),
    float(np.min(finite)),
    float(np.max(finite)),
  )


class SpatialIndex:
  def __init__(self, cell_m: float):
    self.cell_m = cell_m
    self.cells: dict[tuple[int, int], list[int]] = defaultdict(list)

  def cell_of(self, lat: float, lon: float) -> tuple[int, int]:
    north = lat * METERS_PER_DEG
    east = lon * METERS_PER_DEG * math.cos(math.radians(lat))
    return int(math.floor(north / self.cell_m)), int(math.floor(east / self.cell_m))

  def add(self, idx: int, lat: float, lon: float) -> tuple[int, int]:
    cell = self.cell_of(lat, lon)
    self.cells[cell].append(idx)
    return cell

  def remove(self, idx: int, cell: tuple[int, int]) -> None:
    bucket = self.cells.get(cell)
    if not bucket:
      return
    try:
      bucket.remove(idx)
    except ValueError:
      return
    if not bucket:
      del self.cells[cell]

  def nearby(self, lat: float, lon: float, radius_m: float) -> list[int]:
    lat_cell, lon_cell = self.cell_of(lat, lon)
    reach = int(math.ceil(radius_m / self.cell_m)) + 1
    found = []
    for dlat in range(-reach, reach + 1):
      for dlon in range(-reach, reach + 1):
        found.extend(self.cells.get((lat_cell + dlat, lon_cell + dlon), ()))
    return found


class RoadNode:
  def __init__(self, lat: float, lon: float, alt: float, bearing_deg: float):
    self.lat = lat
    self.lon = lon
    self.alt = alt
    self.bearing_deg = bearing_deg % 360.0
    self.lat_sum = lat
    self.lon_sum = lon
    self.alt_sum = alt
    rad = math.radians(self.bearing_deg)
    self.sin_sum = math.sin(rad)
    self.cos_sum = math.cos(rad)
    self.n = 1
    self.cell = (0, 0)

  def compatible(self, lat: float, lon: float, alt: float, bearing_deg: float,
                 radius_m: float, alt_tol_m: float, heading_tol_deg: float) -> float | None:
    if abs(alt - self.alt) > alt_tol_m:
      return None
    if angle_diff_deg(bearing_deg, self.bearing_deg) > heading_tol_deg:
      return None
    _, _, dist = displacement_m(self.lat, self.lon, lat, lon)
    if dist > radius_m:
      return None
    return dist

  def add(self, lat: float, lon: float, alt: float, bearing_deg: float) -> None:
    self.n += 1
    self.lat_sum += lat
    self.lon_sum += lon
    self.alt_sum += alt
    rad = math.radians(bearing_deg % 360.0)
    self.sin_sum += math.sin(rad)
    self.cos_sum += math.cos(rad)
    self.lat = self.lat_sum / self.n
    self.lon = self.lon_sum / self.n
    self.alt = self.alt_sum / self.n
    self.bearing_deg = circular_mean_deg(self.sin_sum, self.cos_sum)

  def reset_from_members(self, lats: np.ndarray, lons: np.ndarray, alts: np.ndarray,
                         bearings: np.ndarray) -> None:
    self.n = int(lats.size)
    self.lat_sum = float(np.sum(lats))
    self.lon_sum = float(np.sum(lons))
    self.alt_sum = float(np.sum(alts))
    rad = np.deg2rad(np.mod(bearings, 360.0))
    self.sin_sum = float(np.sum(np.sin(rad)))
    self.cos_sum = float(np.sum(np.cos(rad)))
    self.lat = self.lat_sum / self.n
    self.lon = self.lon_sum / self.n
    self.alt = self.alt_sum / self.n
    self.bearing_deg = circular_mean_deg(self.sin_sum, self.cos_sum)


def nearest_node(nodes: list[RoadNode], index: SpatialIndex, lat: float, lon: float,
                 alt: float, bearing_deg: float, radius_m: float, alt_tol_m: float,
                 heading_tol_deg: float) -> int | None:
  best_i = None
  best_d = radius_m
  for node_i in index.nearby(lat, lon, radius_m):
    dist = nodes[node_i].compatible(lat, lon, alt, bearing_deg, radius_m, alt_tol_m, heading_tol_deg)
    if dist is None:
      continue
    if best_i is None or dist < best_d:
      best_i = node_i
      best_d = dist
  return best_i


def cluster_road_nodes(data: dict[str, np.ndarray], keep: np.ndarray, segments: np.ndarray,
                       times: np.ndarray, radius_m: float, alt_tol_m: float,
                       heading_tol_deg: float) -> tuple[list[RoadNode], np.ndarray]:
  kept_idx = np.flatnonzero(keep)
  order = kept_idx[np.lexsort((times[kept_idx], segments[kept_idx]))]
  nodes: list[RoadNode] = []
  index = SpatialIndex(radius_m)
  assignment = np.full(keep.shape, -1, dtype=np.int64)

  for sample_i in order:
    lat = float(data["latitude"][sample_i])
    lon = float(data["longitude"][sample_i])
    alt = float(data["altitude"][sample_i])
    bearing = float(data["bearing_deg"][sample_i])
    node_i = nearest_node(nodes, index, lat, lon, alt, bearing, radius_m, alt_tol_m, heading_tol_deg)
    if node_i is None:
      node = RoadNode(lat, lon, alt, bearing)
      node.cell = index.add(len(nodes), lat, lon)
      assignment[sample_i] = len(nodes)
      nodes.append(node)
      continue
    node = nodes[node_i]
    index.remove(node_i, node.cell)
    node.add(lat, lon, alt, bearing)
    node.cell = index.add(node_i, node.lat, node.lon)
    assignment[sample_i] = node_i

  assignment = reassign_samples(data, keep, nodes, assignment, radius_m, alt_tol_m, heading_tol_deg)
  assignment = merge_compatible_nodes(data, keep, nodes, assignment, radius_m, alt_tol_m, heading_tol_deg)
  assignment = reassign_samples(data, keep, nodes, assignment, radius_m, alt_tol_m, heading_tol_deg)
  return nodes, assignment


def merge_compatible_nodes(data: dict[str, np.ndarray], keep: np.ndarray, nodes: list[RoadNode],
                           assignment: np.ndarray, radius_m: float, alt_tol_m: float,
                           heading_tol_deg: float) -> np.ndarray:
  for _ in range(8):
    parent = list(range(len(nodes)))

    def find(idx: int) -> int:
      while parent[idx] != idx:
        parent[idx] = parent[parent[idx]]
        idx = parent[idx]
      return idx

    index = SpatialIndex(radius_m)
    for node_i, node in enumerate(nodes):
      node.cell = index.add(node_i, node.lat, node.lon)

    merged = False
    for node_i, node in enumerate(nodes):
      for other_i in index.nearby(node.lat, node.lon, radius_m):
        if other_i <= node_i:
          continue
        other = nodes[other_i]
        if node.compatible(other.lat, other.lon, other.alt, other.bearing_deg,
                           radius_m, alt_tol_m, heading_tol_deg) is None:
          continue
        root_a, root_b = find(node_i), find(other_i)
        if root_a != root_b:
          parent[root_b] = root_a
          merged = True
    if not merged:
      break

    groups: dict[int, list[int]] = defaultdict(list)
    for node_i in range(len(nodes)):
      groups[find(node_i)].append(node_i)
    remap = {}
    live_nodes = []
    members: dict[int, list[int]] = defaultdict(list)
    for sample_i, node_i in enumerate(assignment):
      if node_i >= 0:
        members[find(int(node_i))].append(sample_i)
    for root, _ in groups.items():
      sample_ids = members.get(root)
      if not sample_ids:
        continue
      ids = np.array(sample_ids, dtype=np.int64)
      node = RoadNode(
        float(data["latitude"][ids[0]]),
        float(data["longitude"][ids[0]]),
        float(data["altitude"][ids[0]]),
        float(data["bearing_deg"][ids[0]]),
      )
      node.reset_from_members(
        data["latitude"][ids], data["longitude"][ids], data["altitude"][ids], data["bearing_deg"][ids]
      )
      remap[root] = len(live_nodes)
      live_nodes.append(node)
    nodes[:] = live_nodes
    for sample_i, node_i in enumerate(assignment):
      if node_i >= 0:
        assignment[sample_i] = remap[find(int(node_i))]
  return assignment


def reassign_samples(data: dict[str, np.ndarray], keep: np.ndarray, nodes: list[RoadNode],
                     assignment: np.ndarray, radius_m: float, alt_tol_m: float,
                     heading_tol_deg: float) -> np.ndarray:
  members: dict[int, list[int]] = defaultdict(list)
  for sample_i, node_i in enumerate(assignment):
    if node_i >= 0:
      members[int(node_i)].append(sample_i)
  live_nodes: list[RoadNode] = []
  remap = {}
  for old_i, node in enumerate(nodes):
    sample_ids = members.get(old_i)
    if not sample_ids:
      continue
    ids = np.array(sample_ids, dtype=np.int64)
    node.reset_from_members(
      data["latitude"][ids], data["longitude"][ids], data["altitude"][ids], data["bearing_deg"][ids]
    )
    remap[old_i] = len(live_nodes)
    live_nodes.append(node)
  nodes[:] = live_nodes

  index = SpatialIndex(radius_m)
  for node_i, node in enumerate(nodes):
    node.cell = index.add(node_i, node.lat, node.lon)

  new_assignment = np.full(keep.shape, -1, dtype=np.int64)
  for sample_i in np.flatnonzero(keep):
    lat = float(data["latitude"][sample_i])
    lon = float(data["longitude"][sample_i])
    alt = float(data["altitude"][sample_i])
    bearing = float(data["bearing_deg"][sample_i])
    node_i = nearest_node(nodes, index, lat, lon, alt, bearing, radius_m, alt_tol_m, heading_tol_deg)
    if node_i is None:
      node_i = remap[int(assignment[sample_i])]
    new_assignment[sample_i] = node_i

  members = defaultdict(list)
  for sample_i, node_i in enumerate(new_assignment):
    if node_i >= 0:
      members[int(node_i)].append(sample_i)
  live_nodes = []
  remap = {}
  for old_i, node in enumerate(nodes):
    sample_ids = members.get(old_i)
    if not sample_ids:
      continue
    ids = np.array(sample_ids, dtype=np.int64)
    node.reset_from_members(
      data["latitude"][ids], data["longitude"][ids], data["altitude"][ids], data["bearing_deg"][ids]
    )
    remap[old_i] = len(live_nodes)
    live_nodes.append(node)
  nodes[:] = live_nodes
  for sample_i, node_i in enumerate(new_assignment):
    if node_i >= 0:
      new_assignment[sample_i] = remap[int(node_i)]
  return new_assignment


def node_avg_speed(data: dict[str, np.ndarray], sample_ids: np.ndarray) -> float | None:
  speeds = data["v_ego"][sample_ids]
  finite = speeds[np.isfinite(speeds)]
  if finite.size == 0:
    return None
  return float(np.mean(finite))


def build_nodes(data: dict[str, np.ndarray], keep: np.ndarray, assignment: np.ndarray,
                nodes: list[RoadNode], link_time_s: float, node_radius_m: float
                ) -> tuple[list[tuple], list[tuple]]:
  members: dict[int, list[int]] = defaultdict(list)
  for sample_i, node_i in enumerate(assignment):
    if node_i >= 0:
      members[int(node_i)].append(sample_i)

  node_rows = []
  stat_rows = []
  for node_i, node in enumerate(nodes):
    ids = np.array(members[node_i], dtype=np.int64)
    avg_speed = node_avg_speed(data, ids)
    speed_for_limit = 0.0 if avg_speed is None else max(avg_speed, 0.0)
    max_link_distance = link_time_s * speed_for_limit + node_radius_m
    node_id = node_i + 1
    node_rows.append((
      node_id, node.lat, node.lon, node.alt, node.bearing_deg,
      avg_speed, max_link_distance, int(ids.size),
    ))
    mask = np.zeros(keep.shape, dtype=bool)
    mask[ids] = True
    for signal in STAT_SIGNALS:
      stats = summarize(signal_values(data, signal, mask))
      stat_rows.append((node_id, signal, *stats))
    free_mask = mask & free_flow_mask(data)
    free_stats = summarize(data["v_ego"][free_mask])
    stat_rows.append((node_id, "v_ego_free", *free_stats))
  return node_rows, stat_rows


def nodes_schema_current(conn: sqlite3.Connection) -> bool:
  tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
  if "nodes" not in tables:
    return False
  cols = {row[1] for row in conn.execute("PRAGMA table_info(nodes)")}
  return {"node_id", "avg_speed", "max_link_distance_m"} <= cols


def init_bins_db(path: Path, overwrite: bool) -> sqlite3.Connection:
  path.parent.mkdir(parents=True, exist_ok=True)
  if path.exists() and not overwrite:
    probe = sqlite3.connect(path)
    try:
      current = nodes_schema_current(probe)
    finally:
      probe.close()
    if not current:
      overwrite = True
  if overwrite and path.exists():
    path.unlink()
  conn = sqlite3.connect(path)
  conn.execute("PRAGMA journal_mode=WAL")
  conn.execute("PRAGMA synchronous=NORMAL")
  conn.executescript(SCHEMA)
  return conn


def load_node_rows(conn: sqlite3.Connection) -> list[tuple]:
  return list(conn.execute(
    """
    SELECT node_id, lat, lon, alt, bearing_deg, avg_speed, max_link_distance_m, n_samples
    FROM nodes
    """
  ))


def load_sample_keys(conn: sqlite3.Connection) -> tuple[np.ndarray, np.ndarray]:
  rows = conn.execute("SELECT segment_name, t_unix FROM samples ORDER BY rowid").fetchall()
  segments = np.array([row[0] for row in rows], dtype=object)
  times = np.array([int(row[1]) for row in rows], dtype=np.int64)
  return segments, times


def observed_transitions(segments: np.ndarray, times: np.ndarray, keep: np.ndarray,
                         assignment: np.ndarray) -> dict[tuple[int, int], int]:
  counts: dict[tuple[int, int], int] = defaultdict(int)
  order = np.lexsort((times, segments))
  for prev_i, i in zip(order[:-1], order[1:], strict=True):
    if not (keep[prev_i] and keep[i]):
      continue
    if segments[prev_i] != segments[i] or times[i] != times[prev_i] + 1:
      continue
    src = int(assignment[prev_i]) + 1
    dst = int(assignment[i]) + 1
    if src == dst:
      continue
    counts[(src, dst)] += 1
  return counts


def estimate_links(node_rows: list[tuple], observed: dict[tuple[int, int], int],
                   max_heading_error_deg: float, max_bearing_delta_deg: float,
                   section_deg: float) -> list[tuple]:
  nodes = {}
  index = SpatialIndex(20.0)
  for row in node_rows:
    node_id, lat, lon, _alt, bearing, _avg_speed, max_link_distance, _n = row
    nodes[int(node_id)] = (
      float(lat), float(lon), float(bearing), float(max_link_distance),
    )
    index.add(int(node_id), float(lat), float(lon))

  links: dict[tuple[int, int], list] = {}
  for src_id, (src_lat, src_lon, src_bearing, max_distance_m) in nodes.items():
    search_m = max(max_distance_m, MIN_LINK_DISTANCE_M)
    for dst_id in index.nearby(src_lat, src_lon, search_m):
      if dst_id == src_id:
        continue
      dst_lat, dst_lon, dst_bearing, _ = nodes[dst_id]
      east, north, dist = displacement_m(src_lat, src_lon, dst_lat, dst_lon)
      if dist < MIN_LINK_DISTANCE_M or dist > max_distance_m:
        continue
      heading = travel_bearing_deg(east, north)
      heading_error = angle_diff_deg(src_bearing, heading)
      if heading_error > max_heading_error_deg:
        continue
      dest_heading_error = angle_diff_deg(dst_bearing, heading)
      bearing_delta = angle_diff_deg(src_bearing, dst_bearing)
      if dest_heading_error > max_heading_error_deg or bearing_delta > max_bearing_delta_deg:
        continue
      links[(src_id, dst_id)] = [
        dist, heading_error, dest_heading_error, bearing_delta, 0, heading,
      ]

  for (src_id, dst_id), n_obs in observed.items():
    if src_id not in nodes or dst_id not in nodes:
      continue
    if (src_id, dst_id) in links:
      links[(src_id, dst_id)][4] = n_obs
      continue
    src_lat, src_lon, src_bearing, max_distance_m = nodes[src_id]
    dst_lat, dst_lon, dst_bearing, _ = nodes[dst_id]
    east, north, dist = displacement_m(src_lat, src_lon, dst_lat, dst_lon)
    if dist > max_distance_m:
      continue
    heading = travel_bearing_deg(east, north) if dist > 0 else src_bearing
    links[(src_id, dst_id)] = [
      dist,
      angle_diff_deg(src_bearing, heading),
      angle_diff_deg(dst_bearing, heading),
      angle_diff_deg(src_bearing, dst_bearing),
      n_obs,
      heading,
    ]

  closest: dict[tuple[int, int], tuple] = {}
  n_sections = int(round(360.0 / section_deg))
  for (src_id, dst_id), values in links.items():
    dist, heading_error, dest_heading_error, bearing_delta, n_obs, heading = values
    section = int(math.floor((heading % 360.0) / section_deg)) % n_sections
    slot = (src_id, section)
    candidate = (dist, heading_error, dst_id, dest_heading_error, bearing_delta, n_obs)
    previous = closest.get(slot)
    if previous is None or candidate < previous:
      closest[slot] = candidate

  rows = []
  for (src_id, _section), (dist, heading_error, dst_id, dest_heading_error, bearing_delta, n_obs) in closest.items():
    rows.append((
      src_id, dst_id, dist, heading_error, dest_heading_error, bearing_delta, n_obs,
    ))
  return rows


def replace_nodes(conn: sqlite3.Connection, node_rows: list[tuple], stat_rows: list[tuple]) -> None:
  tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
  if "node_osm" in tables:
    conn.execute("DELETE FROM node_osm")
  if "node_speed_rec" in tables:
    conn.execute("DELETE FROM node_speed_rec")
  conn.execute("DELETE FROM node_links")
  conn.execute("DELETE FROM node_stats")
  conn.execute("DELETE FROM nodes")
  conn.executemany(
    """
    INSERT INTO nodes (
      node_id, lat, lon, alt, bearing_deg, avg_speed, max_link_distance_m, n_samples
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """,
    node_rows,
  )
  conn.executemany(
    """
    INSERT INTO node_stats (
      node_id, signal, n, q10, q50, q90, mean, min, max
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """,
    stat_rows,
  )


def replace_links(conn: sqlite3.Connection, link_rows: list[tuple]) -> None:
  conn.execute("DELETE FROM node_links")
  conn.executemany(
    """
    INSERT INTO node_links (
      from_node, to_node, distance_m, heading_error_deg, dest_heading_error_deg,
      bearing_delta_deg, n_observed
    ) VALUES (?, ?, ?, ?, ?, ?, ?)
    """,
    link_rows,
  )


def current_params(args: argparse.Namespace, fingerprint: dict[str, str]) -> dict[str, str]:
  return {
    **fingerprint,
    "source_db": str(args.db.expanduser().resolve()),
    "node_radius_m": str(args.node_radius_m),
    "alt_tol_m": str(args.alt_tol_m),
    "heading_tol_deg": str(args.heading_tol_deg),
    "max_gps_accuracy": str(args.max_gps_accuracy),
    "link_time": str(args.link_time),
    "max_heading_error": str(args.max_heading_error),
    "max_bearing_delta": str(args.max_bearing_delta),
    "link_policy": LINK_POLICY,
    "free_flow_stats": FREE_FLOW_STATS_VERSION,
  }


def already_current(bins_path: Path, params: dict[str, str]) -> bool:
  if not bins_path.is_file():
    return False
  conn = sqlite3.connect(f"file:{bins_path}?mode=ro", uri=True)
  try:
    meta = read_meta(conn)
  finally:
    conn.close()
  return all(meta.get(key) == value for key, value in params.items())


def main() -> int:
  args = parse_args()
  db_path = args.db.expanduser()
  bins_path = args.bins.expanduser()
  if not db_path.is_file():
    print(f"sample database not found: {db_path}", file=sys.stderr)
    return 1
  if args.node_radius_m <= 0 or args.alt_tol_m <= 0 or args.heading_tol_deg <= 0:
    print("node radius, altitude tolerance, and heading tolerance must be positive", file=sys.stderr)
    return 1
  if args.link_time <= 0:
    print("link time must be positive", file=sys.stderr)
    return 1

  src = connect_ro(db_path)
  try:
    fingerprint = source_fingerprint(src)
    params = current_params(args, fingerprint)
    links_current = (not args.overwrite) and already_current(bins_path, params)
    if links_current:
      print(f"nodes already current: {bins_path}")
      return 0
    data = load_samples(src)
    segments, times = load_sample_keys(src)
  finally:
    src.close()

  keep = filter_samples(data, args.max_gps_accuracy)
  n_keep = int(np.count_nonzero(keep))
  if n_keep == 0:
    print("no samples remained after filtering", file=sys.stderr)
    return 1

  action = "updating" if bins_path.exists() and not args.overwrite else "creating"
  print(f"{action} {bins_path}", flush=True)
  print(f"kept {n_keep} of {data['latitude'].size} samples", flush=True)

  conn = init_bins_db(bins_path, overwrite=args.overwrite)
  try:
    print("clustering samples onto road nodes", flush=True)
    nodes, assignment = cluster_road_nodes(
      data, keep, segments, times, args.node_radius_m, args.alt_tol_m, args.heading_tol_deg
    )
    node_rows, stat_rows = build_nodes(
      data, keep, assignment, nodes, args.link_time, args.node_radius_m
    )
    replace_nodes(conn, node_rows, stat_rows)
    stat_count = len(stat_rows)

    observed = observed_transitions(segments, times, keep, assignment)
    print("estimating node connections from location, heading, and speed", flush=True)
    link_rows = estimate_links(
      node_rows, observed, args.max_heading_error, args.max_bearing_delta, BEARING_SECTION_DEG,
    )
    replace_links(conn, link_rows)
    n_observed_links = sum(1 for row in link_rows if row[-1] > 0)
    write_meta(conn, {
      **params,
      "kept_samples": str(n_keep),
      "n_nodes": str(len(node_rows)),
      "n_links": str(len(link_rows)),
      "n_observed_links": str(n_observed_links),
      "updated_unix": str(int(time.time())),
    })
    conn.commit()
  finally:
    conn.close()

  print(
    f"done: nodes={len(node_rows)} stats={stat_count} links={len(link_rows)} "
    f"observed_links={n_observed_links} kept={n_keep}"
  )
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
