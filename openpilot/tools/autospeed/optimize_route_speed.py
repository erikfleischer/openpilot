#!/usr/bin/env python3
"""Optimize route speed profiles for a compromise between time and energy.

The optimizer reads one or more routes from the autospeed sample database,
scores speed with the fitted wheel-torque and rear-loss models, and writes
recommended speeds onto matching autospeed nodes. Route ids come from --route,
or from optimize_routes in ~/.comma/autospeed/config.json. A later route
overwrites any recommendation already stored on the same node. Time budgets
are measured against a simulated run that is optimized for time with the same
speed and acceleration limits. By default, a node with 5 or more samples also
caps the optimized speed at the maximum recorded vehicle speed on that node.
Set optimize_cap_recorded_speed to false, or pass --no-cap-recorded-speed, to
leave that cap off.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

from openpilot.selfdrive.car.cruise import V_CRUISE_UNSET  # noqa: E402
from openpilot.selfdrive.controls.lib.autospeed import (  # noqa: E402
  AUTOSPEED_DIR, DEFAULT_BINS, OSM_SPEED_OFFSET_MS, AutospeedLookup, displacement_m,
)
from openpilot.tools.autospeed.models import (  # noqa: E402
  WHEEL_TORQUE_MODEL_PATH, RearLossModel, WheelTorqueModel,
)
from opendbc.car.interfaces import ACCEL_MIN  # noqa: E402

DEFAULT_CONFIG = AUTOSPEED_DIR / "config.json"
DEFAULT_DB = AUTOSPEED_DIR / "autospeed.sqlite"
DEFAULT_SUMMARY = AUTOSPEED_DIR / "route_speed_opt.json"
DEFAULT_COMMA_USER = "comma"
DEFAULT_COMMA_ROUTES = "/data/media/0/realdata"
SPEED_MIN_MPS = 5.0 / 3.6
SPEED_STEP_MPS = 0.5
PATH_STEP_M = 20.0
FILL_STEP_M = 4.0
# A leftover shorter than this cannot brake from the 5 km/h floor to a stop.
MIN_LAST_STEP_M = 1.0
GRADE_HALF_WINDOW_M = 100.0
RECORDED_SPEED_MIN_SAMPLES = 5
# Aggressive-personality curvature limit from long_mpc, without importing the solver.
# Using the highest on-device limit keeps stored recommendations from blocking
# the aggressive setting on curves.
A_CURVE_MAX = 2.5
KAPPA_EPS = 1e-6
# Same cruise accel table as longitudinal_planner.get_max_accel.
A_CRUISE_MAX_BP = [0., 10.0, 25., 40.]
A_CRUISE_MAX_VALS = [1.2, 1.2, 0.8, 0.6]
RLOG_NAMES = ("rlog.zst", "rlog.bz2", "rlog")
PARETO_CASES = (
  ("same_time", 1.00),
  ("plus_5", 1.05),
  ("plus_10", 1.10),
)
LAMBDA_GRID = np.concatenate(([0.0], np.geomspace(1.0, 2.0e5, 24), [1.0e12]))
A_CRUISE_MAX_BP_ARR = np.asarray(A_CRUISE_MAX_BP, dtype=float)
A_CRUISE_MAX_VALS_ARR = np.asarray(A_CRUISE_MAX_VALS, dtype=float)


def get_max_accel(v_ego: float) -> float:
  return float(np.interp(v_ego, A_CRUISE_MAX_BP, A_CRUISE_MAX_VALS))


def speed_limit_from_curvature(kappa: float, a_lat_max: float = A_CURVE_MAX) -> float:
  return math.sqrt(a_lat_max / max(abs(float(kappa)), KAPPA_EPS))


_DP_KERNEL = None

NODE_SPEED_REC_SCHEMA = """
CREATE TABLE IF NOT EXISTS node_speed_rec (
  route TEXT NOT NULL,
  pareto TEXT NOT NULL,
  node_id INTEGER NOT NULL,
  v_rec_mps REAL NOT NULL,
  distance_m REAL NOT NULL,
  PRIMARY KEY (route, pareto, node_id)
);
"""


def ensure_package(module: str, package: str | None = None) -> None:
  package = module if package is None else package
  try:
    __import__(module)
    return
  except ImportError:
    pass
  uv = shutil.which("uv")
  if uv is None:
    raise RuntimeError(f"{package} is missing and uv is not available to install it")
  print(f"installing {package} with uv", flush=True)
  subprocess.check_call([uv, "pip", "install", "--python", sys.executable, package])
  __import__(module)


def ensure_scipy() -> None:
  ensure_package("scipy")


def ensure_numba() -> None:
  ensure_package("numba")


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
  if not path.is_file():
    return {}
  with path.open() as f:
    data = json.load(f)
  if not isinstance(data, dict):
    raise ValueError(f"config file must contain a JSON object: {path}")
  return data


def normalize_route_id(route: str) -> str:
  text = str(route or "").strip()
  if "/" in text:
    text = text.rsplit("/", 1)[-1].strip()
  return text


def config_optimize_routes(config_path: Path = DEFAULT_CONFIG) -> list[str]:
  config = load_config(config_path)
  raw = config.get("optimize_routes")
  routes: list[str] = []
  if isinstance(raw, str):
    raw = [raw]
  if isinstance(raw, list):
    routes = [normalize_route_id(item) for item in raw]
  elif config.get("optimize_route"):
    routes = [normalize_route_id(config.get("optimize_route"))]
  routes = [route for route in routes if route]
  if not routes:
    raise RuntimeError(f"config is missing 'optimize_routes': {config_path}")
  return routes


def config_cap_recorded_speed(config_path: Path = DEFAULT_CONFIG) -> bool:
  value = load_config(config_path).get("optimize_cap_recorded_speed")
  if value is None:
    return True
  if isinstance(value, str):
    return value.strip().lower() not in ("0", "false", "no", "off")
  return bool(value)


def route_rlog_dirs(routes_dir: Path, route: str) -> list[Path]:
  found = []
  for segment in sorted(routes_dir.glob(f"{route}--*")):
    if segment.is_dir() and any((segment / name).is_file() for name in RLOG_NAMES):
      found.append(segment)
  return found


def route_in_sample_db(db_path: Path, route: str) -> bool:
  if not db_path.is_file():
    return False
  conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
  try:
    row = conn.execute("SELECT 1 FROM samples WHERE route = ? LIMIT 1", (route,)).fetchone()
  except sqlite3.Error:
    return False
  finally:
    conn.close()
  return row is not None


def pull_route_rlogs(route: str, routes_dir: Path, config: dict) -> None:
  ip = str(config.get("comma_ip") or "").strip()
  if not ip:
    raise RuntimeError(f"route {route} rlogs are missing and config has no comma_ip")
  if shutil.which("rsync") is None:
    raise RuntimeError("rsync is required to pull rlogs from the comma")
  user = str(config.get("comma_user") or DEFAULT_COMMA_USER).strip()
  remote = str(config.get("comma_routes") or DEFAULT_COMMA_ROUTES).strip()
  routes_dir.mkdir(parents=True, exist_ok=True)
  print(f"pulling {route} rlogs from {user}@{ip}:{remote}", flush=True)
  subprocess.check_call([
    "rsync", "-a", "--ignore-existing",
    "--include", f"{route}--*/",
    "--include", f"{route}--*/rlog.zst",
    "--include", f"{route}--*/rlog.bz2",
    "--include", f"{route}--*/rlog",
    "--exclude", "*",
    f"{user}@{ip}:{remote.rstrip('/')}/",
    f"{routes_dir}/",
  ])


def update_sample_db(routes_dir: Path, db_path: Path) -> None:
  script = Path(__file__).with_name("build_autospeed_db.py")
  print(f"updating sample database from {routes_dir}", flush=True)
  subprocess.check_call([
    sys.executable, str(script),
    "--routes", str(routes_dir),
    "--db", str(db_path),
  ])


def ensure_route_data(route: str, sample_db: Path, config_path: Path = DEFAULT_CONFIG) -> None:
  config = load_config(config_path)
  routes_value = config.get("routes")
  routes_dir = Path(str(routes_value)).expanduser() if routes_value else None
  have_rlogs = bool(routes_dir and route_rlog_dirs(routes_dir, route))
  if not have_rlogs:
    if routes_dir is None:
      raise RuntimeError(f"route {route} rlogs are missing and config has no routes directory")
    pull_route_rlogs(route, routes_dir, config)
    if not route_rlog_dirs(routes_dir, route):
      raise RuntimeError(f"failed to pull rlogs for route {route}")
  if not route_in_sample_db(sample_db, route):
    if routes_dir is None:
      raise RuntimeError(f"route {route} is missing from {sample_db}")
    update_sample_db(routes_dir, sample_db)
    if not route_in_sample_db(sample_db, route):
      raise RuntimeError(f"route {route} is still missing from {sample_db}")


def load_route_samples(db_path: Path, route: str) -> dict[str, np.ndarray]:
  conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
  try:
    rows = list(conn.execute(
      """
      SELECT t_unix, v_ego, v_cruise, latitude, longitude, altitude, bearing_deg, curvature
      FROM samples
      WHERE route = ? AND driving_valid = 1
        AND latitude IS NOT NULL AND longitude IS NOT NULL AND altitude IS NOT NULL
        AND v_ego IS NOT NULL AND bearing_deg IS NOT NULL
      ORDER BY t_unix
      """,
      (route,),
    ))
  finally:
    conn.close()
  if len(rows) < 2:
    raise RuntimeError(f"route {route} has too few driving samples")
  data = np.array(rows, dtype=float)
  return {
    "t_unix": data[:, 0],
    "v_ego": np.maximum(data[:, 1], 0.0),
    "v_cruise_kph": data[:, 2],
    "lat": data[:, 3],
    "lon": data[:, 4],
    "alt": data[:, 5],
    "bearing_deg": data[:, 6],
    "curvature": data[:, 7],
  }


def path_distance_m(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
  north = np.diff(lat) * 111_320.0
  east = np.diff(lon) * 111_320.0 * np.cos(np.radians((lat[:-1] + lat[1:]) * 0.5))
  step = np.hypot(east, north)
  return np.concatenate(([0.0], np.cumsum(step)))


def resample_path(samples: dict[str, np.ndarray], step_m: float) -> dict[str, np.ndarray]:
  from scipy.interpolate import interp1d

  distance = path_distance_m(samples["lat"], samples["lon"])
  keep = np.concatenate(([True], np.diff(distance) > 0.5))
  distance = distance[keep]
  if distance[-1] < step_m:
    raise RuntimeError("route is shorter than one path step")
  grid = np.arange(0.0, distance[-1], step_m)
  if grid[-1] < distance[-1]:
    leftover = float(distance[-1] - grid[-1])
    if leftover < MIN_LAST_STEP_M and grid.size >= 2:
      grid[-1] = distance[-1]
    else:
      grid = np.append(grid, distance[-1])

  def interp(values: np.ndarray) -> np.ndarray:
    kept = values[keep]
    return interp1d(distance, kept, kind="linear", bounds_error=False,
                    fill_value=(kept[0], kept[-1]))(grid)

  bearing = np.unwrap(np.radians(samples["bearing_deg"][keep]))
  bearing_grid = interp1d(distance, bearing, kind="linear", bounds_error=False,
                          fill_value=(bearing[0], bearing[-1]))(grid)
  path = {
    "distance_m": grid,
    "t_unix": interp(samples["t_unix"]),
    "v_ego": interp(samples["v_ego"]),
    "v_cruise_kph": interp(samples["v_cruise_kph"]),
    "lat": interp(samples["lat"]),
    "lon": interp(samples["lon"]),
    "alt": interp(samples["alt"]),
    "bearing_deg": np.degrees(bearing_grid) % 360.0,
    "curvature": interp(samples["curvature"]),
  }
  path["v_ego"][0] = float(samples["v_ego"][0])
  path["v_ego"][-1] = float(samples["v_ego"][-1])
  return path


def grade_from_altitude(distance_m: np.ndarray, alt_m: np.ndarray, half_window_m: float) -> np.ndarray:
  from scipy.ndimage import uniform_filter1d

  step = float(np.median(np.diff(distance_m))) if len(distance_m) > 1 else 1.0
  window = max(3, int(round((2.0 * half_window_m) / max(step, 1.0))) | 1)
  smooth = uniform_filter1d(alt_m, size=window, mode="nearest")
  grade = np.gradient(smooth, distance_m)
  return np.clip(grade, -0.25, 0.25)


def curvature_speed_cap(kappa: float) -> float | None:
  if not math.isfinite(kappa):
    return None
  return speed_limit_from_curvature(kappa, A_CURVE_MAX)


def recorded_speed_cap(node) -> float | None:
  if node is None or node.n_samples < RECORDED_SPEED_MIN_SAMPLES:
    return None
  if node.v_ego_max is None or not math.isfinite(node.v_ego_max):
    return None
  return float(node.v_ego_max)


def speed_caps(path: dict[str, np.ndarray], lookup: AutospeedLookup | None,
               cap_recorded_speed: bool = True) -> np.ndarray:
  caps = np.full(path["distance_m"].shape, np.inf)
  last = len(caps) - 1
  for i in range(len(caps)):
    limits = []
    cruise_kph = float(path["v_cruise_kph"][i])
    if math.isfinite(cruise_kph) and 1.0 < cruise_kph < float(V_CRUISE_UNSET):
      limits.append(cruise_kph / 3.6)
    kappa = float(path["curvature"][i]) if "curvature" in path else float("nan")
    node = None
    if lookup is not None and lookup.loaded:
      node = lookup.match_node(
        float(path["lat"][i]), float(path["lon"][i]), float(path["alt"][i]), float(path["bearing_deg"][i]),
      )
      if node is not None and node.osm_speed is not None:
        limits.append(float(node.osm_speed) + OSM_SPEED_OFFSET_MS)
      if node is not None and node.curvature is not None and math.isfinite(node.curvature):
        kappa = node.curvature if not math.isfinite(kappa) else max(abs(kappa), abs(node.curvature))
      if cap_recorded_speed:
        recorded_cap = recorded_speed_cap(node)
        if recorded_cap is not None:
          limits.append(recorded_cap)
    curve_cap = curvature_speed_cap(kappa)
    if curve_cap is not None:
      limits.append(curve_cap)
    if limits:
      caps[i] = min(limits)
    else:
      caps[i] = max(float(path["v_ego"][i]), SPEED_MIN_MPS)
    if i in (0, last):
      caps[i] = max(caps[i], float(path["v_ego"][i]))
    else:
      caps[i] = max(caps[i], SPEED_MIN_MPS)
      if cap_recorded_speed:
        recorded_cap = recorded_speed_cap(node)
        if recorded_cap is not None:
          caps[i] = min(caps[i], recorded_cap)
  return caps


class EnergyModel:
  def __init__(self):
    self.torque = WheelTorqueModel()
    self.loss = RearLossModel()
    payload = json.loads(WHEEL_TORQUE_MODEL_PATH.read_text())
    self.gear_ratio = float(payload["gear_ratio"])
    self.r_wheel_m = float(self.torque.r_wheel_m)

  def segment(self, v0: float, v1: float, ds: float, grade: float) -> tuple[float, float]:
    energy, dt = self.segment_arrays(
      np.array([v0], dtype=float), np.array([v1], dtype=float), ds, np.array([grade], dtype=float),
    )
    return float(energy[0]), float(dt[0])

  def segment_arrays(self, v0: np.ndarray, v1: np.ndarray, ds: float | np.ndarray,
                     grade: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v0 = np.maximum(np.asarray(v0, dtype=float), 0.1)
    v1 = np.maximum(np.asarray(v1, dtype=float), 0.1)
    ds = np.maximum(np.asarray(ds, dtype=float), 1e-3)
    grade = np.asarray(grade, dtype=float)
    accel = (v1 * v1 - v0 * v0) / (2.0 * ds)
    v_mid = np.sqrt(0.5 * (v0 * v0 + v1 * v1))
    dt = ds / v_mid
    torque = self.torque.predict(v_mid * 3.6, np.broadcast_to(grade, v_mid.shape), accel)
    p_mech = torque * v_mid / self.r_wheel_m
    p_loss = self.loss.predict_vehicle(torque / self.gear_ratio)
    return (p_mech + p_loss) * dt, dt


def score_speed_trace(distance_m: np.ndarray, speed: np.ndarray, grade: np.ndarray,
                      model: EnergyModel) -> tuple[float, float]:
  ds = np.diff(distance_m)
  energy, dt = model.segment_arrays(speed[:-1], speed[1:], ds, grade[:-1])
  return float(np.sum(energy)), float(np.sum(dt))


def speed_grid(v_max: float, start_speed: float, end_speed: float,
               extra_speeds: np.ndarray | None = None) -> np.ndarray:
  top = max(v_max, SPEED_MIN_MPS, start_speed, end_speed)
  grid = np.arange(SPEED_MIN_MPS, top + 0.5 * SPEED_STEP_MPS, SPEED_STEP_MPS)
  extras = [start_speed, end_speed]
  if grid.size == 0 or grid[-1] < top:
    extras.append(top)
  if extra_speeds is not None:
    extras.extend(float(speed) for speed in extra_speeds)
  grid = np.unique(np.concatenate((grid, np.asarray(extras, dtype=float))))
  return grid


def nearest_speed_index(grid: np.ndarray, speed: float) -> int:
  return int(np.argmin(np.abs(grid - speed)))


def reconstruct_speeds(grid: np.ndarray, prev: np.ndarray, end_choice: int) -> np.ndarray:
  n = prev.shape[0]
  speeds = np.zeros(n)
  idx = end_choice
  for i in range(n - 1, -1, -1):
    speeds[i] = grid[idx]
    if i == 0:
      break
    idx = int(prev[i, idx])
    if idx < 0:
      raise RuntimeError("optimizer lost the speed path during reconstruction")
  return speeds


def _max_accel_kernel(v_ego: float, bp: np.ndarray, vals: np.ndarray) -> float:
  if v_ego <= bp[0]:
    return float(vals[0])
  if v_ego >= bp[-1]:
    return float(vals[-1])
  for i in range(bp.shape[0] - 1):
    if v_ego <= bp[i + 1]:
      t = (v_ego - bp[i]) / (bp[i + 1] - bp[i])
      return float(vals[i] + t * (vals[i + 1] - vals[i]))
  return float(vals[-1])


def _segment_energy_dt(v0: float, v1: float, ds: float, grade: float,
                       mass_kg: float, g_mps2: float, r_wheel_m: float, c_rr: float, c_aero: float,
                       p_base_w: float, k_inv: float, p_aux_w: float, gear_ratio: float) -> tuple[float, float]:
  if v0 < 0.1:
    v0 = 0.1
  if v1 < 0.1:
    v1 = 0.1
  if ds < 1e-3:
    ds = 1e-3
  accel = (v1 * v1 - v0 * v0) / (2.0 * ds)
  v_mid = math.sqrt(0.5 * (v0 * v0 + v1 * v1))
  dt = ds / v_mid
  torque = mass_kg * g_mps2 * r_wheel_m * (c_rr + grade) + c_aero * v_mid * v_mid + mass_kg * r_wheel_m * accel
  p_mech = torque * v_mid / r_wheel_m
  p_loss = p_base_w + k_inv * (torque / gear_ratio) ** 2 + p_aux_w
  return (p_mech + p_loss) * dt, dt


def _run_dp_kernel(distance_m: np.ndarray, grade: np.ndarray, caps: np.ndarray, grid: np.ndarray,
                   start_i: int, end_speed: float, lam: float,
                   mass_kg: float, g_mps2: float, r_wheel_m: float, c_rr: float, c_aero: float,
                   p_base_w: float, k_inv: float, p_aux_w: float, gear_ratio: float,
                   accel_bp: np.ndarray, accel_vals: np.ndarray,
                   accel_min: float, speed_min: float) -> tuple[np.ndarray, np.ndarray]:
  n = distance_m.shape[0]
  n_v = grid.shape[0]
  cost = np.full((n, n_v), np.inf)
  prev = np.full((n, n_v), -1, dtype=np.int64)
  cost[0, start_i] = 0.0
  for i in range(n - 1):
    ds = distance_m[i + 1] - distance_m[i]
    last = i + 1 == n - 1
    cap = caps[i + 1]
    grade_i = grade[i]
    for j in range(n_v):
      if not np.isfinite(cost[i, j]):
        continue
      v0 = grid[j]
      a_max = _max_accel_kernel(v0 if v0 > 0.0 else 0.0, accel_bp, accel_vals)
      reachable = math.sqrt(max(v0 * v0 + 2.0 * a_max * ds, 0.0))
      v_hi = cap if cap < reachable else reachable
      v_lo = math.sqrt(max(v0 * v0 + 2.0 * accel_min * ds, 0.0))
      if last:
        reachable_end = v_hi if v_hi > 0.0 else 0.0
        cap_or_end = cap if cap > end_speed else end_speed
        if reachable_end > cap_or_end:
          reachable_end = cap_or_end
      else:
        # A recorded-speed or curve cap can sit below the 5 km/h floor near a stop.
        floor = speed_min if cap + 1e-9 >= speed_min else 0.0
        if v_lo < floor:
          v_lo = floor
      for k in range(n_v):
        v1 = grid[k]
        if last:
          if abs(v1 - end_speed) > 1e-9 or v1 < v_lo - 1e-9 or v1 > reachable_end + 1e-9:
            continue
        elif v1 < v_lo - 1e-9 or v1 > v_hi + 1e-9:
          continue
        energy, dt = _segment_energy_dt(
          v0, v1, ds, grade_i,
          mass_kg, g_mps2, r_wheel_m, c_rr, c_aero,
          p_base_w, k_inv, p_aux_w, gear_ratio,
        )
        cand = cost[i, j] + energy + lam * dt
        if cand < cost[i + 1, k]:
          cost[i + 1, k] = cand
          prev[i + 1, k] = j
  return cost, prev


def dp_kernel():
  global _DP_KERNEL, _max_accel_kernel, _segment_energy_dt, _run_dp_kernel
  if _DP_KERNEL is None:
    ensure_numba()
    from numba import njit
    _max_accel_kernel = njit(cache=True)(_max_accel_kernel)
    _segment_energy_dt = njit(cache=True)(_segment_energy_dt)
    _run_dp_kernel = njit(cache=True)(_run_dp_kernel)
    _DP_KERNEL = _run_dp_kernel
  return _DP_KERNEL


def run_dp(distance_m: np.ndarray, grade: np.ndarray, caps: np.ndarray, grid: np.ndarray,
           start_i: int, end_i: int, end_speed: float, model: EnergyModel,
           lam: float) -> dict | None:
  cost, prev = dp_kernel()(
    np.asarray(distance_m, dtype=float),
    np.asarray(grade, dtype=float),
    np.asarray(caps, dtype=float),
    np.asarray(grid, dtype=float),
    int(start_i),
    float(end_speed),
    float(lam),
    float(model.torque.mass_kg),
    float(model.torque.g_mps2),
    float(model.r_wheel_m),
    float(model.torque.c_rr),
    float(model.torque.c_aero),
    float(model.loss.p_base_w),
    float(model.loss.k_inv),
    float(model.loss.p_aux_w),
    float(model.gear_ratio),
    A_CRUISE_MAX_BP_ARR,
    A_CRUISE_MAX_VALS_ARR,
    float(ACCEL_MIN),
    float(SPEED_MIN_MPS),
  )
  if np.isfinite(cost[-1, end_i]):
    end_choice = end_i
  else:
    reachable = np.flatnonzero(np.isfinite(cost[-1]))
    if reachable.size == 0:
      return None
    end_choice = int(reachable[np.argmin(np.abs(grid[reachable] - grid[end_i]))])
  speeds = reconstruct_speeds(grid, prev, end_choice)
  energy, time_s = score_speed_trace(distance_m, speeds, grade, model)
  return {"speeds": speeds, "energy_j": energy, "time_s": time_s, "lambda": float(lam)}


def time_optimal_speeds(distance_m: np.ndarray, caps: np.ndarray,
                        start_speed: float, end_speed: float) -> np.ndarray:
  """Fastest speed trace that respects the caps and the acceleration limits."""
  n = len(distance_m)
  speeds = np.minimum(np.asarray(caps, dtype=float), np.inf)
  speeds[0] = float(start_speed)
  speeds[-1] = float(end_speed)
  for i in range(n - 1):
    ds = max(float(distance_m[i + 1] - distance_m[i]), 1e-3)
    a_max = float(get_max_accel(max(float(speeds[i]), 0.0)))
    reachable = math.sqrt(max(speeds[i] * speeds[i] + 2.0 * a_max * ds, 0.0))
    speeds[i + 1] = min(float(speeds[i + 1]), reachable)
  speeds[-1] = float(end_speed)
  for i in range(n - 2, -1, -1):
    ds = max(float(distance_m[i + 1] - distance_m[i]), 1e-3)
    reachable = math.sqrt(max(speeds[i + 1] * speeds[i + 1] - 2.0 * ACCEL_MIN * ds, 0.0))
    speeds[i] = min(float(speeds[i]), reachable)
  speeds[0] = float(start_speed)
  speeds[-1] = float(end_speed)
  return speeds


def pareto_profiles(distance_m: np.ndarray, grade: np.ndarray, caps: np.ndarray,
                    start_speed: float, end_speed: float, model: EnergyModel,
                    base_time_s: float) -> dict[str, dict]:
  fastest_speeds = time_optimal_speeds(distance_m, caps, start_speed, end_speed)
  grid = speed_grid(float(np.max(caps)), start_speed, end_speed, fastest_speeds)
  start_i = nearest_speed_index(grid, start_speed)
  end_i = nearest_speed_index(grid, end_speed)
  profiles = []
  for lam in LAMBDA_GRID:
    result = run_dp(distance_m, grade, caps, grid, start_i, end_i, end_speed, model, float(lam))
    if result is not None:
      profiles.append(result)
  if not profiles:
    raise RuntimeError("optimizer found no feasible speed profile")
  fastest = min(profiles, key=lambda item: item["time_s"])
  chosen = {}
  for name, factor in PARETO_CASES:
    budget = base_time_s * factor
    feasible = [item for item in profiles if item["time_s"] <= budget + 1e-6]
    if feasible:
      best = min(feasible, key=lambda item: item["energy_j"])
      best = dict(best)
      best["budget_met"] = True
    else:
      best = dict(fastest)
      best["budget_met"] = False
    best["time_budget_s"] = budget
    chosen[name] = best
  return chosen


def optimize_profile(distance_m: np.ndarray, grade: np.ndarray, caps: np.ndarray,
                     start_speed: float, end_speed: float, model: EnergyModel) -> dict:
  fastest = time_optimal_speeds(distance_m, caps, start_speed, end_speed)
  _energy, base_time_s = score_speed_trace(distance_m, fastest, grade, model)
  profiles = pareto_profiles(distance_m, grade, caps, start_speed, end_speed, model, base_time_s)
  result = profiles["same_time"]
  result["budget_met"] = result["time_s"] <= base_time_s + 1e-6
  result["time_budget_s"] = base_time_s
  return result


def match_nodes(path: dict[str, np.ndarray], lookup: AutospeedLookup) -> list[int | None]:
  matched: list[int | None] = []
  for i in range(len(path["distance_m"])):
    node = lookup.match_node(
      float(path["lat"][i]), float(path["lon"][i]), float(path["alt"][i]), float(path["bearing_deg"][i]),
    )
    matched.append(None if node is None else int(node.node_id))
  return matched


def _keep_closest_recommendation(rows: dict[int, tuple[float, float, float]], lookup: AutospeedLookup,
                                 lat: float, lon: float, alt: float, bearing_deg: float,
                                 speed: float, distance_m: float) -> None:
  node = lookup.match_node(lat, lon, alt, bearing_deg)
  if node is None:
    return
  _, _, dist = displacement_m(lat, lon, node.lat, node.lon)
  previous = rows.get(int(node.node_id))
  if previous is None or dist < previous[0]:
    rows[int(node.node_id)] = (dist, float(speed), float(distance_m))


def fill_node_recommendations(samples: dict[str, np.ndarray], path: dict[str, np.ndarray],
                              speeds: np.ndarray, lookup: AutospeedLookup) -> dict[int, tuple[float, float]]:
  """Assign an optimized speed to every node the route passes.

  The optimizer grid is coarser than the node spacing, so this matches a denser
  path and the original 1 Hz samples, then keeps the speed from the closest point.
  """
  rows: dict[int, tuple[float, float, float]] = {}
  dense = resample_path(samples, FILL_STEP_M)
  dense_speeds = np.interp(dense["distance_m"], path["distance_m"], speeds)
  for i in range(len(dense["distance_m"])):
    _keep_closest_recommendation(
      rows, lookup,
      float(dense["lat"][i]), float(dense["lon"][i]), float(dense["alt"][i]), float(dense["bearing_deg"][i]),
      float(dense_speeds[i]), float(dense["distance_m"][i]),
    )

  sample_distance = path_distance_m(samples["lat"], samples["lon"])
  sample_speeds = np.interp(sample_distance, path["distance_m"], speeds)
  for i in range(len(samples["lat"])):
    _keep_closest_recommendation(
      rows, lookup,
      float(samples["lat"][i]), float(samples["lon"][i]), float(samples["alt"][i]), float(samples["bearing_deg"][i]),
      float(sample_speeds[i]), float(sample_distance[i]),
    )
  return {node_id: (speed, distance_m) for node_id, (_dist, speed, distance_m) in rows.items()}


def write_recommendations(bins_path: Path, route: str, pareto: str,
                          recommendations: dict[int, tuple[float, float]]) -> int:
  route = normalize_route_id(route)
  rows = [
    (route, pareto, int(node_id), float(speed), float(distance_m))
    for node_id, (speed, distance_m) in recommendations.items()
  ]
  conn = sqlite3.connect(bins_path)
  try:
    conn.executescript(NODE_SPEED_REC_SCHEMA)
    conn.execute("DELETE FROM node_speed_rec WHERE route = ? AND pareto = ?", (route, pareto))
    conn.executemany(
      "DELETE FROM node_speed_rec WHERE pareto = ? AND node_id = ?",
      [(pareto, int(node_id)) for node_id in recommendations],
    )
    conn.executemany(
      "INSERT INTO node_speed_rec (route, pareto, node_id, v_rec_mps, distance_m) VALUES (?, ?, ?, ?, ?)",
      rows,
    )
    conn.commit()
  finally:
    conn.close()
  return len(rows)


def summarize_case(name: str, energy_j: float, time_s: float, distance_m: float,
                   budget_met: bool | None = None) -> dict:
  return {
    "name": name,
    "time_s": time_s,
    "distance_m": distance_m,
    "energy_j": energy_j,
    "energy_kwh": energy_j / 3.6e6,
    "energy_kwh_per_100km": (energy_j / 3.6e6) / max(distance_m / 100_000.0, 1e-9),
    "avg_speed_mps": distance_m / max(time_s, 1e-9),
    "budget_met": budget_met,
    "avg_power_w": energy_j / max(time_s, 1e-9),
  }


def run_route(sample_db: Path, bins_path: Path, route: str, summary_path: Path,
              config_path: Path = DEFAULT_CONFIG, cap_recorded_speed: bool | None = None,
              write_summary: bool = True) -> dict:
  ensure_scipy()
  ensure_numba()
  route = normalize_route_id(route)
  ensure_route_data(route, sample_db, config_path)
  samples = load_route_samples(sample_db, route)
  path = resample_path(samples, PATH_STEP_M)
  grade = grade_from_altitude(path["distance_m"], path["alt"], GRADE_HALF_WINDOW_M)
  lookup = AutospeedLookup(bins_path) if bins_path.is_file() else None
  if cap_recorded_speed is None:
    cap_recorded_speed = config_cap_recorded_speed(config_path)
  caps = speed_caps(path, lookup, cap_recorded_speed=cap_recorded_speed)
  model = EnergyModel()

  recorded_energy, recorded_time = score_speed_trace(path["distance_m"], path["v_ego"], grade, model)
  distance = float(path["distance_m"][-1])
  start_speed = float(path["v_ego"][0])
  end_speed = float(path["v_ego"][-1])
  fastest = time_optimal_speeds(path["distance_m"], caps, start_speed, end_speed)
  base_energy, base_time = score_speed_trace(path["distance_m"], fastest, grade, model)
  summary = {
    "route": route,
    "distance_m": distance,
    "recorded": summarize_case("recorded", recorded_energy, recorded_time, distance),
    "time_optimal": summarize_case("time_optimal", base_energy, base_time, distance),
    "pareto": [],
  }

  print(
    f"path points={len(path['distance_m'])} distance={distance:.1f}m "
    f"recorded_model_time={recorded_time:.1f}s time_optimal={base_time:.1f}s",
    flush=True,
  )
  profiles = pareto_profiles(
    path["distance_m"], grade, caps, start_speed, end_speed, model, base_time,
  )
  for name, _factor in PARETO_CASES:
    result = profiles[name]
    case = summarize_case(name, result["energy_j"], result["time_s"], distance, result["budget_met"])
    case["time_budget_s"] = result["time_budget_s"]
    if bins_path.is_file() and lookup is not None and lookup.loaded:
      case["nodes_written"] = write_recommendations(
        bins_path, route, name, fill_node_recommendations(samples, path, result["speeds"], lookup),
      )
    summary["pareto"].append(case)
    print(
      f"{name}: time={case['time_s']:.1f}s energy={case['energy_kwh']:.3f}kWh "
      f"budget_met={case['budget_met']} nodes={case.get('nodes_written', 0)}",
      flush=True,
    )

  print(
    f"time_optimal: time={summary['time_optimal']['time_s']:.1f}s "
    f"energy={summary['time_optimal']['energy_kwh']:.3f}kWh",
    flush=True,
  )
  print(
    f"recorded: time={summary['recorded']['time_s']:.1f}s "
    f"energy={summary['recorded']['energy_kwh']:.3f}kWh distance={distance:.1f}m",
    flush=True,
  )
  if write_summary:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {summary_path}", flush=True)
  return summary


def run_routes(sample_db: Path, bins_path: Path, routes: list[str], summary_path: Path,
               config_path: Path = DEFAULT_CONFIG, cap_recorded_speed: bool | None = None) -> dict:
  summaries = []
  for index, route in enumerate(routes, start=1):
    route = normalize_route_id(route)
    print(f"optimizing route {index}/{len(routes)}: {route}", flush=True)
    summaries.append(run_route(
      sample_db, bins_path, route, summary_path, config_path,
      cap_recorded_speed=cap_recorded_speed, write_summary=False,
    ))
  summary = summaries[0] if len(summaries) == 1 else {"routes": summaries}
  summary_path.parent.mkdir(parents=True, exist_ok=True)
  summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
  print(f"wrote {summary_path}", flush=True)
  return summary


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                      help="JSON config with optimize_routes")
  parser.add_argument("--route", action="append", default=None,
                      help="route id to optimize; repeat to optimize several routes in order")
  parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="sample SQLite database")
  parser.add_argument("--bins", type=Path, default=DEFAULT_BINS, help="node SQLite database")
  parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY, help="JSON summary path")
  parser.add_argument("--cap-recorded-speed", dest="cap_recorded_speed", action="store_true", default=None,
                      help="cap optimized speed at the node maximum recorded speed when 5 or more samples exist")
  parser.add_argument("--no-cap-recorded-speed", dest="cap_recorded_speed", action="store_false",
                      help="do not cap optimized speed at the recorded vehicle speed")
  return parser.parse_args()


def main() -> int:
  args = parse_args()
  config_path = args.config.expanduser()
  try:
    routes = [normalize_route_id(route) for route in args.route] if args.route else config_optimize_routes(config_path)
    routes = [route for route in routes if route]
    if not routes:
      raise RuntimeError("no routes to optimize")
    run_routes(
      args.db.expanduser(), args.bins.expanduser(), routes, args.summary.expanduser(), config_path,
      cap_recorded_speed=args.cap_recorded_speed,
    )
  except (RuntimeError, OSError, sqlite3.Error, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
    print(exc, file=sys.stderr)
    return 1
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
