#!/usr/bin/env python3
"""Build a 1 Hz autospeed SQLite database from local openpilot rlogs.

Every row uses one common unix timestamp. Native signals are resampled onto
that 1-second grid:
  - continuous values: linear interpolation
  - bearings: interpolation on the unit circle
  - discrete flags/enums: nearest sample

The routes directory is read from config.json in the default autospeed directory
unless --routes is given: /data/autospeed on a comma device, otherwise
~/.comma/autospeed. The database is written to autospeed.sqlite in that
directory unless --db is given.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

from openpilot.selfdrive.controls.lib.autospeed import AUTOSPEED_DIR  # noqa: E402
from openpilot.tools.lib.logreader import LogReader  # noqa: E402

DEFAULT_CONFIG = AUTOSPEED_DIR / "config.json"
DEFAULT_DB = AUTOSPEED_DIR / "autospeed.sqlite"

CARSTATE_MAX_DT = 0.05
CONTROL_MAX_DT = 0.05
LEAD_MAX_DT = 0.1
GPS_MAX_DT = 1.5
BEARING_MAX_DT = 1.5
MIN_PLAUSIBLE_UNIX_S = 1704067200  # 2024-01-01
MAX_BOOT_GPS_OFFSET_SPREAD_S = 2.0

SCHEMA = """
CREATE TABLE IF NOT EXISTS samples (
  t_unix INTEGER NOT NULL,
  route TEXT NOT NULL,
  segment INTEGER NOT NULL,
  segment_name TEXT NOT NULL,
  dongle_id TEXT,
  device_type TEXT,
  v_ego REAL,
  curvature REAL,
  bearing_deg REAL,
  latitude REAL,
  longitude REAL,
  altitude REAL,
  gps_accuracy REAL,
  gps_horizontal_accuracy REAL,
  gps_vertical_accuracy REAL,
  gps_has_fix INTEGER,
  gps_speed REAL,
  gps_source TEXT,
  v_cruise REAL,
  can_valid INTEGER,
  gear_shifter TEXT,
  driving_valid INTEGER,
  lead_one_prob REAL,
  lead_one_v REAL,
  lead_one_present INTEGER,
  lead_two_prob REAL,
  lead_two_v REAL,
  lead_two_present INTEGER,
  PRIMARY KEY (segment_name, t_unix)
);

CREATE TABLE IF NOT EXISTS segments (
  segment_name TEXT PRIMARY KEY,
  route TEXT NOT NULL,
  segment INTEGER NOT NULL,
  path TEXT NOT NULL,
  dongle_id TEXT,
  device_type TEXT,
  gps_message TEXT,
  n_samples INTEGER NOT NULL,
  t_unix_start INTEGER,
  t_unix_end INTEGER,
  status TEXT NOT NULL,
  error TEXT
);

CREATE INDEX IF NOT EXISTS idx_samples_route_time ON samples(route, t_unix);
CREATE INDEX IF NOT EXISTS idx_samples_driving ON samples(driving_valid, t_unix);
"""


def parse_segment_name(name: str) -> tuple[str, int]:
  route, segment = name.rsplit("--", 1)
  return route, int(segment)


def find_rlogs(routes_dir: Path) -> list[Path]:
  paths = []
  for child in sorted(routes_dir.iterdir()):
    if not child.is_dir():
      continue
    for fname in ("rlog.zst", "rlog.bz2", "rlog"):
      candidate = child / fname
      if candidate.exists():
        paths.append(candidate)
        break
  return paths


def _as_float_array(values: list[float]) -> np.ndarray:
  return np.asarray(values, dtype=np.float64)


def nearest_indices(t_src: np.ndarray, t_grid: np.ndarray) -> np.ndarray:
  idx = np.searchsorted(t_src, t_grid, side="left")
  idx = np.clip(idx, 0, len(t_src) - 1)
  prev = np.clip(idx - 1, 0, len(t_src) - 1)
  choose_prev = np.abs(t_grid - t_src[prev]) <= np.abs(t_grid - t_src[idx])
  return np.where(choose_prev, prev, idx)


def interp_linear(t_src: np.ndarray, y_src: np.ndarray, t_grid: np.ndarray,
                  max_dt: float) -> np.ndarray:
  out = np.full(t_grid.shape, np.nan, dtype=np.float64)
  if t_src.size == 0:
    return out
  if t_src.size == 1:
    ok = np.abs(t_grid - t_src[0]) <= max_dt
    out[ok] = y_src[0]
    return out

  nearest = nearest_indices(t_src, t_grid)
  close = np.abs(t_grid - t_src[nearest]) <= max_dt
  out[close] = np.interp(t_grid[close], t_src, y_src)
  # Drop interpolations that span a large hole in the source series.
  right = np.searchsorted(t_src, t_grid, side="left")
  right = np.clip(right, 1, len(t_src) - 1)
  left = right - 1
  span = t_src[right] - t_src[left]
  gap_ok = (span <= max_dt * 2.0) | (np.abs(t_grid - t_src[nearest]) <= max_dt * 0.5)
  out[~gap_ok] = np.nan
  return out


def interp_bearing_deg(t_src: np.ndarray, bearing_deg: np.ndarray, t_grid: np.ndarray,
                       max_dt: float) -> np.ndarray:
  rad = np.deg2rad(bearing_deg)
  sin_i = interp_linear(t_src, np.sin(rad), t_grid, max_dt)
  cos_i = interp_linear(t_src, np.cos(rad), t_grid, max_dt)
  out = np.rad2deg(np.arctan2(sin_i, cos_i))
  out = np.mod(out, 360.0)
  out[np.isnan(sin_i) | np.isnan(cos_i)] = np.nan
  return out


def sample_nearest(t_src: np.ndarray, y_src: np.ndarray, t_grid: np.ndarray,
                   max_dt: float) -> np.ndarray:
  out = np.full(t_grid.shape, np.nan, dtype=np.float64)
  if t_src.size == 0:
    return out
  idx = nearest_indices(t_src, t_grid)
  ok = np.abs(t_grid - t_src[idx]) <= max_dt
  out[ok] = y_src[idx[ok]]
  return out


def sample_nearest_obj(t_src: np.ndarray, values: list, t_grid: np.ndarray,
                       max_dt: float) -> list:
  out: list = [None] * len(t_grid)
  if t_src.size == 0:
    return out
  idx = nearest_indices(t_src, t_grid)
  for i, src_i in enumerate(idx):
    if abs(t_grid[i] - t_src[src_i]) <= max_dt:
      out[i] = values[src_i]
  return out


def _plausible_unix_s(unix_s: float) -> bool:
  return unix_s >= MIN_PLAUSIBLE_UNIX_S


def _stable_clock_offset(clocks: list[tuple[int, int]]) -> float | None:
  samples = []
  for mono, wall_ns in clocks:
    unix_s = wall_ns / 1e9
    if _plausible_unix_s(unix_s):
      samples.append((mono, unix_s - mono / 1e9))
  if not samples:
    return None

  clusters: list[list[tuple[int, float]]] = [[samples[0]]]
  for sample in samples[1:]:
    if abs(sample[1] - clusters[-1][-1][1]) > 2.0:
      clusters.append([sample])
    else:
      clusters[-1].append(sample)

  chosen = clusters[-1] if len(clusters[-1]) >= 2 else max(clusters, key=len)
  return float(np.median([offset for _, offset in chosen]))


def _param_str(init, key: str) -> str | None:
  try:
    entries = init.params.entries
  except Exception:
    return None
  for entry in entries:
    if str(entry.key) != key:
      continue
    value = entry.value
    if isinstance(value, (bytes, bytearray)):
      return value.decode("utf-8", "replace")
    return str(value)
  return None


def unix_offset_from_log(clocks: list[tuple[int, int]],
                         gps_times: list[tuple[int, int, bool]],
                         init_wall_ns: int | None,
                         first_mono: int | None) -> tuple[float | None, str | None]:
  gps_fix_offsets = []
  gps_offsets = []
  for mono, unix_ms, has_fix in gps_times:
    unix_s = unix_ms / 1e3
    if not _plausible_unix_s(unix_s):
      continue
    offset = unix_s - mono / 1e9
    gps_offsets.append(offset)
    if has_fix:
      gps_fix_offsets.append(offset)

  # GPS time stays valid across boot, while clocks can sit on a stale RTC
  # until the first time sync.
  if gps_fix_offsets:
    return float(np.median(gps_fix_offsets)), "gps"
  if gps_offsets:
    return float(np.median(gps_offsets)), "gps"

  clock_offset = _stable_clock_offset(clocks)
  if clock_offset is not None:
    return clock_offset, "clocks"

  if init_wall_ns and first_mono is not None:
    init_unix_s = init_wall_ns / 1e9
    if _plausible_unix_s(init_unix_s):
      return init_unix_s - first_mono / 1e9, "init"
  return None, None


def none_if_nan(value: float) -> float | None:
  if value is None or (isinstance(value, float) and math.isnan(value)):
    return None
  return float(value)


def process_rlog(path_str: str, forced_offset: float | None = None) -> dict:
  path = Path(path_str)
  segment_name = path.parent.name
  route, segment = parse_segment_name(segment_name)
  result = {
    "segment_name": segment_name,
    "route": route,
    "segment": segment,
    "path": str(path),
    "dongle_id": None,
    "device_type": None,
    "gps_message": None,
    "boot_id": None,
    "boot_count": None,
    "offset": None,
    "offset_source": None,
    "rows": [],
    "status": "ok",
    "error": None,
  }

  clocks: list[tuple[int, int]] = []
  gps_times: list[tuple[int, int, bool]] = []
  init_wall_ns = None
  first_mono = None

  t_cs: list[int] = []
  v_ego: list[float] = []
  v_cruise: list[float] = []
  can_valid: list[float] = []
  gear: list[str] = []

  t_ctrl: list[int] = []
  curvature: list[float] = []

  t_lead: list[int] = []
  lead_one_prob: list[float] = []
  lead_one_v: list[float] = []
  lead_one_present: list[float] = []
  lead_two_prob: list[float] = []
  lead_two_v: list[float] = []
  lead_two_present: list[float] = []

  t_gps: list[int] = []
  lat: list[float] = []
  lon: list[float] = []
  alt: list[float] = []
  hacc: list[float] = []
  vacc: list[float] = []
  bearing: list[float] = []
  gps_speed: list[float] = []
  gps_fix: list[float] = []
  gps_source: list[str] = []

  try:
    with warnings.catch_warnings():
      warnings.filterwarnings("ignore", category=RuntimeWarning)
      for msg in LogReader(str(path)):
        which = msg.which()
        mono = int(msg.logMonoTime)
        if first_mono is None:
          first_mono = mono

        if which == "initData":
          init = msg.initData
          result["dongle_id"] = str(init.dongleId)
          result["device_type"] = str(init.deviceType)
          result["boot_id"] = _param_str(init, "CurrentBootlog")
          result["boot_count"] = _param_str(init, "BootCount")
          init_wall_ns = int(init.wallTimeNanos)
        elif which == "clocks":
          clocks.append((mono, int(msg.clocks.wallTimeNanos)))
        elif which == "carState":
          cs = msg.carState
          t_cs.append(mono)
          v_ego.append(float(cs.vEgo))
          v_cruise.append(float(cs.vCruise))
          can_valid.append(1.0 if cs.canValid else 0.0)
          gear.append(str(cs.gearShifter))
        elif which == "controlsState":
          t_ctrl.append(mono)
          curvature.append(float(msg.controlsState.curvature))
        elif which == "radarState":
          rs = msg.radarState
          t_lead.append(mono)
          lead_one_prob.append(float(rs.leadOne.modelProb))
          lead_one_v.append(float(rs.leadOne.vLeadK))
          lead_one_present.append(1.0 if rs.leadOne.present else 0.0)
          lead_two_prob.append(float(rs.leadTwo.modelProb))
          lead_two_v.append(float(rs.leadTwo.vLeadK))
          lead_two_present.append(1.0 if rs.leadTwo.present else 0.0)
        elif which in ("gpsLocation", "gpsLocationExternal"):
          gps = getattr(msg, which)
          result["gps_message"] = which
          t_gps.append(mono)
          lat.append(float(gps.latitude))
          lon.append(float(gps.longitude))
          alt.append(float(gps.altitude))
          hacc.append(float(gps.horizontalAccuracy))
          vacc.append(float(gps.verticalAccuracy))
          bearing.append(float(gps.bearingDeg))
          gps_speed.append(float(gps.speed))
          gps_fix.append(1.0 if gps.hasFix else 0.0)
          gps_source.append(str(gps.source))
          gps_times.append((mono, int(gps.unixTimestampMillis), bool(gps.hasFix)))
  except Exception as exc:
    result["status"] = "error"
    result["error"] = f"{type(exc).__name__}: {exc}"
    return result

  if forced_offset is not None:
    offset, offset_source = float(forced_offset), "boot"
  else:
    offset, offset_source = unix_offset_from_log(clocks, gps_times, init_wall_ns, first_mono)
  result["offset"] = offset
  result["offset_source"] = offset_source
  if offset is None:
    result["status"] = "skipped"
    result["error"] = "no unix time source"
    return result
  if not t_cs:
    result["status"] = "skipped"
    result["error"] = "no carState"
    return result

  def to_unix(mono_times: list[int]) -> np.ndarray:
    return np.asarray(mono_times, dtype=np.float64) / 1e9 + offset

  t_cs_u = to_unix(t_cs)
  t_grid = np.arange(math.ceil(t_cs_u[0]), math.floor(t_cs_u[-1]) + 1, 1.0)
  if t_grid.size == 0:
    result["status"] = "skipped"
    result["error"] = "segment shorter than 1 s"
    return result

  v_ego_i = interp_linear(t_cs_u, _as_float_array(v_ego), t_grid, CARSTATE_MAX_DT)
  v_cruise_i = interp_linear(t_cs_u, _as_float_array(v_cruise), t_grid, CARSTATE_MAX_DT)
  can_valid_i = sample_nearest(t_cs_u, _as_float_array(can_valid), t_grid, CARSTATE_MAX_DT)
  gear_i = sample_nearest_obj(t_cs_u, gear, t_grid, CARSTATE_MAX_DT)

  if t_ctrl:
    curvature_i = interp_linear(to_unix(t_ctrl), _as_float_array(curvature), t_grid, CONTROL_MAX_DT)
  else:
    curvature_i = np.full(t_grid.shape, np.nan)

  if t_lead:
    t_lead_u = to_unix(t_lead)
    lead_one_prob_i = interp_linear(t_lead_u, _as_float_array(lead_one_prob), t_grid, LEAD_MAX_DT)
    lead_one_v_i = interp_linear(t_lead_u, _as_float_array(lead_one_v), t_grid, LEAD_MAX_DT)
    lead_one_present_i = sample_nearest(t_lead_u, _as_float_array(lead_one_present), t_grid, LEAD_MAX_DT)
    lead_two_prob_i = interp_linear(t_lead_u, _as_float_array(lead_two_prob), t_grid, LEAD_MAX_DT)
    lead_two_v_i = interp_linear(t_lead_u, _as_float_array(lead_two_v), t_grid, LEAD_MAX_DT)
    lead_two_present_i = sample_nearest(t_lead_u, _as_float_array(lead_two_present), t_grid, LEAD_MAX_DT)
  else:
    lead_one_prob_i = lead_one_v_i = lead_one_present_i = np.full(t_grid.shape, np.nan)
    lead_two_prob_i = lead_two_v_i = lead_two_present_i = np.full(t_grid.shape, np.nan)

  if t_gps:
    t_gps_u = to_unix(t_gps)
    fix_mask = _as_float_array(gps_fix) > 0.5
    gps_has_fix_i = sample_nearest(t_gps_u, _as_float_array(gps_fix), t_grid, GPS_MAX_DT)
    gps_source_i = sample_nearest_obj(t_gps_u, gps_source, t_grid, GPS_MAX_DT)
    if np.any(fix_mask):
      t_fix = t_gps_u[fix_mask]
      lat_i = interp_linear(t_fix, _as_float_array(lat)[fix_mask], t_grid, GPS_MAX_DT)
      lon_i = interp_linear(t_fix, _as_float_array(lon)[fix_mask], t_grid, GPS_MAX_DT)
      alt_i = interp_linear(t_fix, _as_float_array(alt)[fix_mask], t_grid, GPS_MAX_DT)
      hacc_i = interp_linear(t_fix, _as_float_array(hacc)[fix_mask], t_grid, GPS_MAX_DT)
      vacc_i = interp_linear(t_fix, _as_float_array(vacc)[fix_mask], t_grid, GPS_MAX_DT)
      bearing_i = interp_bearing_deg(t_fix, _as_float_array(bearing)[fix_mask], t_grid, BEARING_MAX_DT)
      gps_speed_i = interp_linear(t_fix, _as_float_array(gps_speed)[fix_mask], t_grid, GPS_MAX_DT)
    else:
      lat_i = lon_i = alt_i = hacc_i = vacc_i = bearing_i = gps_speed_i = np.full(t_grid.shape, np.nan)
  else:
    gps_has_fix_i = np.full(t_grid.shape, np.nan)
    gps_source_i = [None] * len(t_grid)
    lat_i = lon_i = alt_i = hacc_i = vacc_i = bearing_i = gps_speed_i = np.full(t_grid.shape, np.nan)

  rows = []
  for i, t_unix in enumerate(t_grid):
    hacc_v = none_if_nan(hacc_i[i])
    vacc_v = none_if_nan(vacc_i[i])
    if hacc_v is not None and hacc_v > 0:
      accuracy = hacc_v
    else:
      accuracy = vacc_v

    can_v = none_if_nan(can_valid_i[i])
    gear_v = gear_i[i]
    driving = int(can_v == 1.0 and gear_v == "drive")
    rows.append((
      int(t_unix),
      route,
      segment,
      segment_name,
      result["dongle_id"],
      result["device_type"],
      none_if_nan(v_ego_i[i]),
      none_if_nan(curvature_i[i]),
      none_if_nan(bearing_i[i]),
      none_if_nan(lat_i[i]),
      none_if_nan(lon_i[i]),
      none_if_nan(alt_i[i]),
      accuracy,
      hacc_v,
      vacc_v,
      None if none_if_nan(gps_has_fix_i[i]) is None else int(gps_has_fix_i[i] > 0.5),
      none_if_nan(gps_speed_i[i]),
      gps_source_i[i],
      none_if_nan(v_cruise_i[i]),
      None if can_v is None else int(can_v > 0.5),
      gear_v,
      driving,
      none_if_nan(lead_one_prob_i[i]),
      none_if_nan(lead_one_v_i[i]),
      None if none_if_nan(lead_one_present_i[i]) is None else int(lead_one_present_i[i] > 0.5),
      none_if_nan(lead_two_prob_i[i]),
      none_if_nan(lead_two_v_i[i]),
      None if none_if_nan(lead_two_present_i[i]) is None else int(lead_two_present_i[i] > 0.5),
    ))

  result["rows"] = rows
  return result


def process_rlog_forced(item: tuple[str, float]) -> dict:
  path_str, offset = item
  return process_rlog(path_str, forced_offset=offset)


def boot_key(result: dict) -> tuple[str, str, str] | None:
  if result.get("dongle_id") and (result.get("boot_id") or result.get("boot_count")):
    return (
      result["dongle_id"],
      result.get("boot_id") or "",
      result.get("boot_count") or "",
    )
  return None


def consistent_offset(offsets: list[float]) -> float | None:
  if not offsets:
    return None
  if max(offsets) - min(offsets) > MAX_BOOT_GPS_OFFSET_SPREAD_S:
    return None
  return float(np.median(offsets))


SAMPLE_COLUMNS = (
  ("lead_one_prob", "REAL"),
  ("lead_one_v", "REAL"),
  ("lead_one_present", "INTEGER"),
  ("lead_two_prob", "REAL"),
  ("lead_two_v", "REAL"),
  ("lead_two_present", "INTEGER"),
)


def init_db(db_path: Path, overwrite: bool) -> sqlite3.Connection:
  db_path.parent.mkdir(parents=True, exist_ok=True)
  if overwrite and db_path.exists():
    db_path.unlink()
  conn = sqlite3.connect(db_path)
  conn.execute("PRAGMA journal_mode=WAL")
  conn.execute("PRAGMA synchronous=NORMAL")
  conn.executescript(SCHEMA)
  existing = {row[1] for row in conn.execute("PRAGMA table_info(samples)")}
  for name, col_type in SAMPLE_COLUMNS:
    if name not in existing:
      conn.execute(f"ALTER TABLE samples ADD COLUMN {name} {col_type}")
  return conn


def insert_result(conn: sqlite3.Connection, result: dict) -> None:
  rows = result["rows"]
  t_start = rows[0][0] if rows else None
  t_end = rows[-1][0] if rows else None
  conn.execute(
    """
    INSERT OR REPLACE INTO segments (
      segment_name, route, segment, path, dongle_id, device_type, gps_message,
      n_samples, t_unix_start, t_unix_end, status, error
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """,
    (
      result["segment_name"], result["route"], result["segment"], result["path"],
      result["dongle_id"], result["device_type"], result["gps_message"],
      len(rows), t_start, t_end, result["status"], result["error"],
    ),
  )
  if rows:
    conn.executemany(
      """
      INSERT OR REPLACE INTO samples (
        t_unix, route, segment, segment_name, dongle_id, device_type,
        v_ego, curvature, bearing_deg, latitude, longitude, altitude,
        gps_accuracy, gps_horizontal_accuracy, gps_vertical_accuracy,
        gps_has_fix, gps_speed, gps_source, v_cruise, can_valid, gear_shifter,
        driving_valid, lead_one_prob, lead_one_v, lead_one_present,
        lead_two_prob, lead_two_v, lead_two_present
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
      """,
      rows,
    )


def load_config(path: Path) -> dict:
  if not path.is_file():
    raise FileNotFoundError(f"config file not found: {path}")
  with path.open() as f:
    data = json.load(f)
  if not isinstance(data, dict):
    raise ValueError(f"config file must contain a JSON object: {path}")
  return data


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                      help="JSON config with the routes directory")
  parser.add_argument("--routes", type=Path, default=None,
                      help="directory of route segments containing rlog.zst")
  parser.add_argument("--db", type=Path, default=DEFAULT_DB,
                      help="output SQLite database path")
  parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                      help="parallel rlog readers")
  parser.add_argument("--limit", type=int, default=0,
                      help="process only the first N rlogs (0 = all)")
  parser.add_argument("--overwrite", action="store_true",
                      help="replace an existing database")
  return parser.parse_args()


def resolve_routes(args: argparse.Namespace) -> Path:
  if args.routes is not None:
    return args.routes.expanduser()
  config = load_config(args.config.expanduser())
  routes = config.get("routes")
  if not routes:
    raise KeyError(f"config is missing 'routes': {args.config}")
  return Path(str(routes)).expanduser()


def main() -> int:
  args = parse_args()
  try:
    routes = resolve_routes(args)
  except (FileNotFoundError, KeyError, ValueError, json.JSONDecodeError) as exc:
    print(exc, file=sys.stderr)
    return 1

  if not routes.is_dir():
    print(f"routes directory not found: {routes}", file=sys.stderr)
    return 1

  rlogs = find_rlogs(routes)
  if args.limit:
    rlogs = rlogs[:args.limit]
  if not rlogs:
    print(f"no rlogs found under {routes}", file=sys.stderr)
    return 1

  db_path = args.db.expanduser()
  conn = init_db(db_path, overwrite=args.overwrite)
  done = {
    row[0]
    for row in conn.execute("SELECT segment_name FROM segments WHERE status = 'ok'")
  }
  pending = [p for p in rlogs if p.parent.name not in done]
  print(f"rlogs: {len(rlogs)}  already stored: {len(rlogs) - len(pending)}  pending: {len(pending)}")
  print(f"writing {db_path}")

  n_ok = n_skip = n_err = n_rows = 0
  try:
    from tqdm import tqdm
  except ImportError:
    tqdm = None

  processed: list[dict] = []

  def handle(result: dict) -> None:
    nonlocal n_ok, n_skip, n_err, n_rows
    insert_result(conn, result)
    processed.append({
      "segment_name": result["segment_name"],
      "path": result["path"],
      "dongle_id": result["dongle_id"],
      "boot_id": result["boot_id"],
      "boot_count": result["boot_count"],
      "route": result["route"],
      "offset": result["offset"],
      "offset_source": result["offset_source"],
      "status": result["status"],
      "t_unix_start": result["rows"][0][0] if result["rows"] else None,
    })
    if result["status"] == "ok":
      n_ok += 1
      n_rows += len(result["rows"])
    elif result["status"] == "skipped":
      n_skip += 1
    else:
      n_err += 1
      print(f"error {result['segment_name']}: {result['error']}", file=sys.stderr)

  if args.jobs <= 1:
    iterator = pending
    if tqdm is not None:
      iterator = tqdm(pending, unit="rlog")
    for i, path in enumerate(iterator, 1):
      handle(process_rlog(str(path)))
      if i % 50 == 0:
        conn.commit()
  else:
    with Pool(args.jobs) as pool:
      iterator = pool.imap_unordered(process_rlog, [str(p) for p in pending], chunksize=2)
      if tqdm is not None:
        iterator = tqdm(iterator, total=len(pending), unit="rlog")
      for i, result in enumerate(iterator, 1):
        handle(result)
        if i % 50 == 0:
          conn.commit()

  conn.commit()

  route_offsets: dict[str, list[float]] = {}
  boot_offsets: dict[tuple[str, str, str], list[float]] = {}
  for meta in processed:
    if meta["offset_source"] != "gps" or meta["offset"] is None:
      continue
    route_offsets.setdefault(meta["route"], []).append(meta["offset"])
    key = boot_key(meta)
    if key is not None:
      boot_offsets.setdefault(key, []).append(meta["offset"])
  route_offset = {
    route: offset
    for route, vals in route_offsets.items()
    if (offset := consistent_offset(vals)) is not None
  }
  boot_offset = {
    key: offset
    for key, vals in boot_offsets.items()
    if (offset := consistent_offset(vals)) is not None
  }

  repair = []
  unrepaired = []
  for meta in processed:
    if meta["status"] != "ok" or meta["offset_source"] == "gps" or meta["offset"] is None:
      continue
    borrowed = route_offset.get(meta["route"])
    if borrowed is None:
      key = boot_key(meta)
      if key is not None:
        borrowed = boot_offset.get(key)
    if borrowed is None:
      unrepaired.append(meta)
      continue
    if abs(borrowed - meta["offset"]) <= 1.0:
      continue
    repair.append((meta["path"], borrowed, meta["segment_name"]))

  first_gps_unix: dict[str, int] = {}
  for meta in processed:
    if meta["offset_source"] != "gps" or meta["t_unix_start"] is None or not meta["dongle_id"]:
      continue
    prev = first_gps_unix.get(meta["dongle_id"])
    if prev is None or meta["t_unix_start"] < prev:
      first_gps_unix[meta["dongle_id"]] = meta["t_unix_start"]

  skip_stale = []
  for meta in unrepaired:
    first = first_gps_unix.get(meta["dongle_id"])
    if first is not None and meta["t_unix_start"] is not None and meta["t_unix_start"] < first:
      skip_stale.append(meta)

  if repair or skip_stale:
    print(f"repairing clock-only segments from GPS boot time: borrow={len(repair)} skip={len(skip_stale)}")

  for meta in skip_stale:
    conn.execute("DELETE FROM samples WHERE segment_name = ?", (meta["segment_name"],))
    conn.execute(
      """
      UPDATE segments
      SET n_samples = 0, t_unix_start = NULL, t_unix_end = NULL,
          status = 'skipped', error = 'unsynced clock and no GPS time on this boot'
      WHERE segment_name = ?
      """,
      (meta["segment_name"],),
    )
    n_ok -= 1
    n_skip += 1

  if repair:
    jobs = [(path, offset) for path, offset, _ in repair]
    if args.jobs <= 1:
      repaired = [process_rlog_forced(item) for item in jobs]
    else:
      with Pool(args.jobs) as pool:
        repaired = pool.map(process_rlog_forced, jobs, chunksize=1)
    for result in repaired:
      conn.execute("DELETE FROM samples WHERE segment_name = ?", (result["segment_name"],))
      insert_result(conn, result)
      if result["status"] != "ok":
        n_ok -= 1
        if result["status"] == "skipped":
          n_skip += 1
        else:
          n_err += 1
          print(f"error {result['segment_name']}: {result['error']}", file=sys.stderr)

  conn.commit()
  totals = conn.execute(
    "SELECT COUNT(*), SUM(driving_valid), MIN(t_unix), MAX(t_unix) FROM samples"
  ).fetchone()
  conn.close()
  print(
    f"done: ok={n_ok} skipped={n_skip} error={n_err} new_rows={n_rows} "
    f"db_rows={totals[0]} driving_rows={totals[1]} t_unix={totals[2]}..{totals[3]}"
  )
  return 0 if n_err == 0 else 2


if __name__ == "__main__":
  raise SystemExit(main())
