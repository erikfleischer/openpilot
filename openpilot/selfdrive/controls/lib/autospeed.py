"""Look up recorded free-flow speeds and build an MPC cruise speed vector."""

from __future__ import annotations

import math
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from openpilot.cereal import log
from openpilot.common.constants import CV
from openpilot.common.hardware import PC
from openpilot.selfdrive.modeld.constants import index_function

# Device storage is under /data. PC keeps the existing ~/.comma location.
AUTOSPEED_DIR = (Path.home() / ".comma" / "autospeed") if PC else Path("/data/autospeed")
DEFAULT_BINS = AUTOSPEED_DIR / "autospeed_bins.sqlite"

NODE_RADIUS_M = 8.0
ALT_TOL_M = 12.0
# A vertical accuracy coarser than this cannot separate road levels, so a fix
# that already matches distance and bearing skips the altitude gate.
VERTICAL_ACCURACY_SKIP_ALT_M = 6.0
HEADING_TOL_DEG = 30.0
METERS_PER_DEG = 111_320.0
MAX_GPS_ACCURACY_M = 10.0
OSM_SPEED_OFFSET_MS = 3.0 * CV.KPH_TO_MS
N_MPC = 12
T_IDXS = np.array([index_function(idx, max_val=10.0, max_idx=N_MPC) for idx in range(N_MPC + 1)])
HORIZON_S = float(T_IDXS[-1])
SOURCE_CURVATURE = "curvature"
SOURCE_DB_CURVATURE = "database_curvature"
SOURCE_FREE_MAX = "free_flow_max"
SOURCE_FREE_Q90 = "free_flow_q90"
SOURCE_OSM = "osm"
SOURCE_SPEED_REC = "speed_rec"
SOURCE_SET = "set_cruise"
SPEED_REC_PARETO = "plus_5"


def bool_param_or_default(params, key: str) -> bool:
  value = params.get(key)
  if value is None:
    default = params.get_default_value(key)
    return bool(default) if default is not None else False
  return bool(value)


def angle_diff_deg(a: float, b: float) -> float:
  delta = abs(a - b) % 360.0
  return min(delta, 360.0 - delta)


def displacement_m(lat1: float, lon1: float, lat2: float, lon2: float) -> tuple[float, float, float]:
  north = (lat2 - lat1) * METERS_PER_DEG
  east = (lon2 - lon1) * METERS_PER_DEG * math.cos(math.radians((lat1 + lat2) * 0.5))
  return east, north, math.hypot(east, north)


def recorded_speed(n_free: int, v_max: float | None, v_q90: float | None) -> tuple[float | None, str | None]:
  if n_free > 5 and v_q90 is not None and math.isfinite(v_q90):
    return float(v_q90), SOURCE_FREE_Q90
  if n_free > 3 and v_max is not None and math.isfinite(v_max):
    return float(v_max), SOURCE_FREE_MAX
  return None, None


@dataclass
class RoadNode:
  node_id: int
  lat: float
  lon: float
  alt: float
  bearing_deg: float
  n_free: int
  v_free_max: float | None
  v_free_q90: float | None
  curvature: float | None
  osm_speed: float | None
  osm_unlimited: bool = False
  v_rec: float | None = None
  n_samples: int = 0
  v_ego_max: float | None = None


@dataclass
class CruiseVector:
  speeds: np.ndarray
  sources: list[str]
  path_ids: list[int]
  path_dist_m: list[float]
  matched_node_id: int | None


class SpatialIndex:
  def __init__(self, cell_m: float):
    self.cell_m = cell_m
    self.cells: dict[tuple[int, int], list[int]] = defaultdict(list)

  def cell_of(self, lat: float, lon: float) -> tuple[int, int]:
    north = lat * METERS_PER_DEG
    east = lon * METERS_PER_DEG * max(0.2, math.cos(math.radians(lat)))
    return int(math.floor(east / self.cell_m)), int(math.floor(north / self.cell_m))

  def add(self, node_i: int, lat: float, lon: float) -> None:
    self.cells[self.cell_of(lat, lon)].append(node_i)

  def nearby(self, lat: float, lon: float) -> list[int]:
    cx, cy = self.cell_of(lat, lon)
    found: list[int] = []
    for dx in (-1, 0, 1):
      for dy in (-1, 0, 1):
        found.extend(self.cells.get((cx + dx, cy + dy), ()))
    return found


class AutospeedLookup:
  def __init__(self, bins_path: Path | str | None = None, load: bool = True):
    self.bins_path = Path(bins_path) if bins_path is not None else DEFAULT_BINS
    self.nodes: list[RoadNode] = []
    self.by_id: dict[int, int] = {}
    self.links: dict[int, list[tuple[int, float]]] = defaultdict(list)
    self.index = SpatialIndex(NODE_RADIUS_M)
    self.loaded = False
    self._load_attempted = False
    if load:
      self.load()

  def load(self) -> None:
    if self._load_attempted:
      return
    self._load_attempted = True
    self._load()

  def _load(self) -> None:
    if not self.bins_path.is_file():
      return
    conn = sqlite3.connect(f"file:{self.bins_path}?mode=ro", uri=True)
    try:
      tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
      if "nodes" not in tables or "node_stats" not in tables or "node_links" not in tables:
        return
      stats = {}
      for node_id, signal, n, q50, q90, vmax in conn.execute(
        "SELECT node_id, signal, n, q50, q90, max FROM node_stats WHERE signal IN ('v_ego', 'v_ego_free', 'curvature')"
      ):
        stats.setdefault(int(node_id), {})[signal] = (int(n), q50, q90, vmax)
      osm_speeds = {}
      osm_unlimited = set()
      if "node_osm" in tables:
        for node_id, maxspeed, source in conn.execute("SELECT node_id, maxspeed_mps, source FROM node_osm"):
          if maxspeed is not None and math.isfinite(float(maxspeed)):
            osm_speeds[int(node_id)] = float(maxspeed)
          elif source == "unlimited":
            osm_unlimited.add(int(node_id))
      rec_speeds = {}
      if "node_speed_rec" in tables:
        for node_id, v_rec in conn.execute(
          "SELECT node_id, v_rec_mps FROM node_speed_rec WHERE pareto = ?",
          (SPEED_REC_PARETO,),
        ):
          if v_rec is None or not math.isfinite(float(v_rec)):
            continue
          node_id = int(node_id)
          speed = float(v_rec)
          previous = rec_speeds.get(node_id)
          if previous is None or speed < previous:
            rec_speeds[node_id] = speed
      for node_id, lat, lon, alt, bearing, n_samples in conn.execute(
        "SELECT node_id, lat, lon, alt, bearing_deg, n_samples FROM nodes"
      ):
        node_stats = stats.get(int(node_id), {})
        free = node_stats.get("v_ego_free", (0, None, None, None))
        curve = node_stats.get("curvature", (0, None, None, None))
        driven = node_stats.get("v_ego", (0, None, None, None))
        node = RoadNode(
          node_id=int(node_id),
          lat=float(lat),
          lon=float(lon),
          alt=float(alt),
          bearing_deg=float(bearing) % 360.0,
          n_free=int(free[0]),
          v_free_q90=None if free[2] is None else float(free[2]),
          v_free_max=None if free[3] is None else float(free[3]),
          curvature=None if curve[1] is None else abs(float(curve[1])),
          osm_speed=osm_speeds.get(int(node_id)),
          osm_unlimited=int(node_id) in osm_unlimited,
          v_rec=rec_speeds.get(int(node_id)),
          n_samples=int(n_samples),
          v_ego_max=None if driven[3] is None else float(driven[3]),
        )
        self.by_id[node.node_id] = len(self.nodes)
        self.index.add(len(self.nodes), node.lat, node.lon)
        self.nodes.append(node)
      for src, dst, dist in conn.execute("SELECT from_node, to_node, distance_m FROM node_links"):
        if int(src) in self.by_id and int(dst) in self.by_id:
          self.links[int(src)].append((int(dst), float(dist)))
    finally:
      conn.close()
    self.loaded = bool(self.nodes)

  def match_node(self, lat: float, lon: float, alt: float, bearing_deg: float,
                  vertical_accuracy_m: float | None = None) -> RoadNode | None:
    skip_altitude = (
      vertical_accuracy_m is not None
      and math.isfinite(vertical_accuracy_m)
      and vertical_accuracy_m > VERTICAL_ACCURACY_SKIP_ALT_M
    )
    best = None
    best_dist = NODE_RADIUS_M
    for node_i in self.index.nearby(lat, lon):
      node = self.nodes[node_i]
      if angle_diff_deg(bearing_deg, node.bearing_deg) > HEADING_TOL_DEG:
        continue
      if not skip_altitude and abs(alt - node.alt) > ALT_TOL_M:
        continue
      _, _, dist = displacement_m(lat, lon, node.lat, node.lon)
      if dist <= best_dist:
        best_dist = dist
        best = node
    return best

  def walk_ahead(self, start: RoadNode, bearing_deg: float, distance_m: float) -> tuple[list[RoadNode], list[float]]:
    path = [start]
    dists = [0.0]
    seen = {start.node_id}
    current = start
    heading = bearing_deg
    traveled = 0.0
    while traveled < distance_m:
      candidates = []
      for dst_id, dist in self.links.get(current.node_id, ()):
        if dst_id in seen:
          continue
        dst = self.nodes[self.by_id[dst_id]]
        _, _, _ = displacement_m(current.lat, current.lon, dst.lat, dst.lon)
        east, north, _ = displacement_m(current.lat, current.lon, dst.lat, dst.lon)
        link_heading = math.degrees(math.atan2(east, north)) % 360.0 if dist > 0 else heading
        candidates.append((angle_diff_deg(heading, link_heading), dist, dst, link_heading))
      if not candidates:
        break
      candidates.sort(key=lambda item: (item[0], item[1]))
      _, dist, nxt, link_heading = candidates[0]
      traveled += max(dist, 0.0)
      path.append(nxt)
      dists.append(traveled)
      seen.add(nxt.node_id)
      current = nxt
      heading = nxt.bearing_deg if math.isfinite(nxt.bearing_deg) else link_heading
    return path, dists

  def node_at_distance(self, path: list[RoadNode], dists: list[float], distance_m: float) -> RoadNode:
    for node, dist in zip(path, dists, strict=True):
      if dist + NODE_RADIUS_M >= distance_m:
        return node
    return path[-1]

  def cruise_vector(self, lat: float, lon: float, alt: float, bearing_deg: float,
                    v_ego: float, v_cruise: float, modelV2=None,
                    personality=log.LongitudinalPersonality.standard,
                    kappa: np.ndarray | None = None,
                    use_database_speed: bool = True,
                    use_database_curvature: bool = False,
                    use_osm_speed: bool = True,
                    use_speed_rec: bool = True,
                    vertical_accuracy_m: float | None = None) -> CruiseVector | None:
    if not self.loaded or (
      not use_database_speed and not use_database_curvature and not use_osm_speed and not use_speed_rec
    ):
      return None
    node = self.match_node(lat, lon, alt, bearing_deg, vertical_accuracy_m)
    if node is None:
      return None

    v_ego = max(float(v_ego), 0.0)
    horizon_m = max(v_ego, 1.0) * HORIZON_S + NODE_RADIUS_M
    path, dists = self.walk_ahead(node, bearing_deg, horizon_m)

    from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import (
      curvature_speed_limit_profile, get_A_TOTAL_max_from_personality,
      shape_cruise_speed_limit, speed_limit_from_curvature,
    )

    v_curve, model_kappa = curvature_speed_limit_profile(modelV2, personality)
    if kappa is None:
      kappa = model_kappa
    if v_curve is None:
      v_curve = np.full(T_IDXS.shape, np.inf)
    if kappa is None:
      kappa = np.zeros(T_IDXS.shape, dtype=np.float64)

    path_kappa = self._path_kappa(path, dists, v_ego)
    if use_database_curvature:
      v_db_curve = speed_limit_from_curvature(path_kappa, get_A_TOTAL_max_from_personality(personality))
      kappa = np.maximum(kappa, path_kappa)
    else:
      v_db_curve = np.full(T_IDXS.shape, np.inf)

    speeds = np.full(T_IDXS.shape, float(v_cruise))
    sources = [SOURCE_SET] * len(T_IDXS)
    for i, t in enumerate(T_IDXS):
      if np.isfinite(v_curve[i]) and v_curve[i] < speeds[i]:
        speeds[i] = float(v_curve[i])
        sources[i] = SOURCE_CURVATURE
      if use_database_curvature and np.isfinite(v_db_curve[i]) and v_db_curve[i] < speeds[i]:
        speeds[i] = float(v_db_curve[i])
        sources[i] = SOURCE_DB_CURVATURE
      path_node = None
      if use_database_speed or use_osm_speed or use_speed_rec:
        path_node = self.node_at_distance(path, dists, v_ego * float(t))
      if use_database_speed:
        recorded, source = recorded_speed(path_node.n_free, path_node.v_free_max, path_node.v_free_q90)
        if recorded is not None and recorded < speeds[i] and recorded < v_cruise:
          speeds[i] = recorded
          sources[i] = source
      if use_osm_speed:
        osm_speed = path_node.osm_speed
        if osm_speed is not None:
          osm_speed += OSM_SPEED_OFFSET_MS
        if osm_speed is not None and osm_speed < speeds[i] and osm_speed < v_cruise:
          speeds[i] = osm_speed
          sources[i] = SOURCE_OSM
      if use_speed_rec:
        rec_speed = path_node.v_rec
        if rec_speed is not None and rec_speed < speeds[i] and rec_speed < v_cruise:
          speeds[i] = rec_speed
          sources[i] = SOURCE_SPEED_REC

    speeds = shape_cruise_speed_limit(speeds, kappa, personality)
    speeds = np.minimum(speeds, float(v_cruise))
    return CruiseVector(
      speeds=speeds,
      sources=sources,
      path_ids=[n.node_id for n in path],
      path_dist_m=dists,
      matched_node_id=node.node_id,
    )

  def _path_kappa(self, path: list[RoadNode], dists: list[float], v_ego: float) -> np.ndarray:
    kappa = np.zeros(T_IDXS.shape, dtype=np.float64)
    for i, t in enumerate(T_IDXS):
      node = self.node_at_distance(path, dists, v_ego * float(t))
      if node.curvature is not None and math.isfinite(node.curvature):
        kappa[i] = abs(node.curvature)
    return kappa
