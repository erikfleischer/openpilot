#!/usr/bin/env python3
"""Attach OpenStreetMap speed limits to autospeed road nodes.

The bins database is read from the default autospeed directory unless --bins is
given: /data/autospeed on a comma device, otherwise ~/.comma/autospeed. OSM ways
covering the node bounding box are downloaded from Overpass and cached next to
that database. Each node is matched to a nearby way with a compatible heading,
and the resolved limit is stored in node_osm. Cruise control does not read this
table.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

from openpilot.selfdrive.controls.lib.autospeed import AUTOSPEED_DIR, DEFAULT_BINS  # noqa: E402

DEFAULT_CACHE = AUTOSPEED_DIR / "osm_ways.json"
OVERPASS_URLS = (
  "https://overpass.private.coffee/api/interpreter",
  "https://overpass.kumi.systems/api/interpreter",
  "https://overpass-api.de/api/interpreter",
)
BBOX_PAD_M = 50.0
MATCH_RADIUS_M = 20.0
HEADING_TOL_DEG = 30.0
METERS_PER_DEG = 111_320.0
TILE_DEG = 0.20
KPH_TO_MS = 1.0 / 3.6
MPH_TO_MS = 0.44704

DRIVABLE_HIGHWAYS = (
  "motorway", "motorway_link", "trunk", "trunk_link",
  "primary", "primary_link", "secondary", "secondary_link",
  "tertiary", "tertiary_link", "unclassified", "residential", "living_street",
)
HIGHWAY_DEFAULT_KPH = {
  "living_street": 7.0,
  "residential": 50.0,
  "unclassified": 100.0,
  "tertiary": 100.0,
  "tertiary_link": 100.0,
  "secondary": 100.0,
  "secondary_link": 100.0,
  "primary": 100.0,
  "primary_link": 100.0,
  "trunk": 100.0,
  "trunk_link": 100.0,
  "motorway_link": 100.0,
}
MAXSPEED_TYPE_KPH = {
  "DE:URBAN": 50.0,
  "DE:RURAL": 100.0,
  "DE:ZONE30": 30.0,
  "DE:ZONE20": 20.0,
  "DE:LIVING_STREET": 7.0,
}
UNLIMITED_TYPES = {"DE:MOTORWAY", "NONE"}

NODE_OSM_SCHEMA = """
CREATE TABLE IF NOT EXISTS node_osm (
  node_id INTEGER PRIMARY KEY,
  way_id INTEGER NOT NULL,
  highway TEXT,
  maxspeed_mps REAL,
  source TEXT NOT NULL,
  match_distance_m REAL NOT NULL,
  heading_error_deg REAL NOT NULL
);
"""


def angle_diff_deg(a: float, b: float) -> float:
  delta = abs(a - b) % 360.0
  return min(delta, 360.0 - delta)


def displacement_m(lat1: float, lon1: float, lat2: float, lon2: float) -> tuple[float, float, float]:
  north = (lat2 - lat1) * METERS_PER_DEG
  east = (lon2 - lon1) * METERS_PER_DEG * math.cos(math.radians((lat1 + lat2) * 0.5))
  return east, north, math.hypot(east, north)


def heading_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
  east, north, dist = displacement_m(lat1, lon1, lat2, lon2)
  if dist <= 0.0:
    return 0.0
  return math.degrees(math.atan2(east, north)) % 360.0


def parse_speed_tag(value: str | None) -> tuple[float | None, bool]:
  """Return (m/s, unlimited). (None, False) means the tag is missing or unusable."""
  if value is None:
    return None, False
  text = str(value).strip()
  if not text:
    return None, False
  upper = text.upper().replace(" ", "")
  if upper in {"NONE", "UNLIMITED", "NO"}:
    return None, True
  if upper in {"WALK", "DE:LIVING_STREET"}:
    return 7.0 * KPH_TO_MS, False
  if upper in MAXSPEED_TYPE_KPH:
    return MAXSPEED_TYPE_KPH[upper] * KPH_TO_MS, False
  if upper in UNLIMITED_TYPES:
    return None, True

  number = ""
  unit = ""
  for char in text.lower():
    if char.isdigit() or char == ".":
      number += char
    elif char.isalpha() or char == "/":
      unit += char
  if not number:
    return None, False
  try:
    amount = float(number)
  except ValueError:
    return None, False
  if "mph" in unit:
    return amount * MPH_TO_MS, False
  return amount * KPH_TO_MS, False


def way_direction(tags: dict, node_bearing: float, segment_heading: float) -> str | None:
  oneway = str(tags.get("oneway", "")).strip().lower()
  forward_err = angle_diff_deg(node_bearing, segment_heading)
  reverse_err = angle_diff_deg(node_bearing, (segment_heading + 180.0) % 360.0)
  if oneway in {"yes", "true", "1"}:
    return "forward" if forward_err <= HEADING_TOL_DEG else None
  if oneway in {"-1", "reverse"}:
    return "backward" if reverse_err <= HEADING_TOL_DEG else None
  if forward_err <= HEADING_TOL_DEG and forward_err <= reverse_err:
    return "forward"
  if reverse_err <= HEADING_TOL_DEG:
    return "backward"
  return None


def resolve_maxspeed(tags: dict, direction: str) -> tuple[float | None, str]:
  directional_key = "maxspeed:forward" if direction == "forward" else "maxspeed:backward"
  speed, unlimited = parse_speed_tag(tags.get(directional_key))
  if unlimited:
    return None, "unlimited"
  if speed is not None:
    return speed, "directional"

  speed, unlimited = parse_speed_tag(tags.get("maxspeed"))
  if unlimited:
    return None, "unlimited"
  if speed is not None:
    return speed, "explicit"

  speed, unlimited = parse_speed_tag(tags.get("zone:maxspeed"))
  if unlimited:
    return None, "unlimited"
  if speed is not None:
    return speed, "explicit"

  speed, unlimited = parse_speed_tag(tags.get("maxspeed:type"))
  if unlimited:
    return None, "unlimited"
  if speed is not None:
    return speed, "maxspeed_type"

  highway = str(tags.get("highway", "")).strip()
  if highway == "motorway":
    return None, "unlimited"
  default_kph = HIGHWAY_DEFAULT_KPH.get(highway)
  if default_kph is not None:
    return default_kph * KPH_TO_MS, "highway_default"
  return None, "unmatched"


def point_segment_distance_m(lat: float, lon: float,
                             lat1: float, lon1: float, lat2: float, lon2: float) -> float:
  east, north, _ = displacement_m(lat1, lon1, lat, lon)
  seg_east, seg_north, seg_len = displacement_m(lat1, lon1, lat2, lon2)
  if seg_len <= 1e-6:
    return math.hypot(east, north)
  t = max(0.0, min(1.0, (east * seg_east + north * seg_north) / (seg_len * seg_len)))
  return math.hypot(east - t * seg_east, north - t * seg_north)


class SegmentIndex:
  def __init__(self, cell_m: float):
    self.cell_m = cell_m
    self.cells: dict[tuple[int, int], list[int]] = defaultdict(list)
    self.segments: list[dict] = []

  def cell_of(self, lat: float, lon: float) -> tuple[int, int]:
    north = lat * METERS_PER_DEG
    east = lon * METERS_PER_DEG * max(0.2, math.cos(math.radians(lat)))
    return int(math.floor(east / self.cell_m)), int(math.floor(north / self.cell_m))

  def add(self, segment: dict) -> None:
    idx = len(self.segments)
    self.segments.append(segment)
    _, _, dist = displacement_m(segment["lat1"], segment["lon1"], segment["lat2"], segment["lon2"])
    steps = max(1, int(math.ceil(dist / self.cell_m)))
    cells = set()
    for step in range(steps + 1):
      t = step / steps
      lat = segment["lat1"] + t * (segment["lat2"] - segment["lat1"])
      lon = segment["lon1"] + t * (segment["lon2"] - segment["lon1"])
      cells.add(self.cell_of(lat, lon))
    for cell in cells:
      self.cells[cell].append(idx)

  def nearby(self, lat: float, lon: float) -> list[int]:
    cx, cy = self.cell_of(lat, lon)
    found: list[int] = []
    seen: set[int] = set()
    for dx in (-2, -1, 0, 1, 2):
      for dy in (-2, -1, 0, 1, 2):
        for idx in self.cells.get((cx + dx, cy + dy), ()):
          if idx not in seen:
            seen.add(idx)
            found.append(idx)
    return found


def ways_to_segments(ways: list[dict]) -> list[dict]:
  segments = []
  for way in ways:
    geom = way.get("geometry") or []
    tags = way.get("tags") or {}
    if len(geom) < 2:
      continue
    for start, end in zip(geom, geom[1:], strict=False):
      lat1, lon1 = float(start["lat"]), float(start["lon"])
      lat2, lon2 = float(end["lat"]), float(end["lon"])
      if lat1 == lat2 and lon1 == lon2:
        continue
      segments.append({
        "way_id": int(way["id"]),
        "tags": tags,
        "lat1": lat1,
        "lon1": lon1,
        "lat2": lat2,
        "lon2": lon2,
        "heading": heading_deg(lat1, lon1, lat2, lon2),
      })
  return segments


def match_node(lat: float, lon: float, bearing_deg: float, index: SegmentIndex) -> dict | None:
  best = None
  for idx in index.nearby(lat, lon):
    segment = index.segments[idx]
    dist = point_segment_distance_m(lat, lon, segment["lat1"], segment["lon1"], segment["lat2"], segment["lon2"])
    if dist > MATCH_RADIUS_M:
      continue
    direction = way_direction(segment["tags"], bearing_deg, segment["heading"])
    if direction is None:
      continue
    heading = segment["heading"] if direction == "forward" else (segment["heading"] + 180.0) % 360.0
    heading_error = angle_diff_deg(bearing_deg, heading)
    candidate = (dist, heading_error, segment, direction)
    if best is None or candidate[:2] < best[:2]:
      best = candidate
  if best is None:
    return None
  dist, heading_error, segment, direction = best
  maxspeed_mps, source = resolve_maxspeed(segment["tags"], direction)
  return {
    "way_id": segment["way_id"],
    "highway": segment["tags"].get("highway"),
    "maxspeed_mps": maxspeed_mps,
    "source": source,
    "match_distance_m": dist,
    "heading_error_deg": heading_error,
  }


def node_bbox(conn: sqlite3.Connection) -> tuple[float, float, float, float]:
  south, north, west, east = conn.execute(
    "SELECT MIN(lat), MAX(lat), MIN(lon), MAX(lon) FROM nodes"
  ).fetchone()
  if south is None:
    raise RuntimeError("node database contains no nodes")
  pad_lat = BBOX_PAD_M / METERS_PER_DEG
  mid_lat = (float(south) + float(north)) * 0.5
  pad_lon = BBOX_PAD_M / (METERS_PER_DEG * max(0.2, math.cos(math.radians(mid_lat))))
  return float(south) - pad_lat, float(west) - pad_lon, float(north) + pad_lat, float(east) + pad_lon


def bbox_key(bbox: tuple[float, float, float, float]) -> list[float]:
  return [round(value, 5) for value in bbox]


def tile_key(south: float, west: float, north: float, east: float) -> str:
  return f"{south:.6f},{west:.6f},{north:.6f},{east:.6f}"


def iter_tiles(bbox: tuple[float, float, float, float]):
  south, west, north, east = bbox
  lat = south
  while lat < north:
    next_lat = min(north, lat + TILE_DEG)
    lon = west
    while lon < east:
      next_lon = min(east, lon + TILE_DEG)
      yield lat, lon, next_lat, next_lon
      lon = next_lon
    lat = next_lat


def load_cache(cache_path: Path, bbox: tuple[float, float, float, float]) -> dict | None:
  if not cache_path.is_file():
    return None
  with cache_path.open() as f:
    data = json.load(f)
  if data.get("bbox") != bbox_key(bbox):
    return None
  return data


def load_cached_ways(cache_path: Path, bbox: tuple[float, float, float, float]) -> list[dict] | None:
  data = load_cache(cache_path, bbox)
  if data is None or not data.get("complete"):
    return None
  ways = data.get("ways")
  return ways if isinstance(ways, list) else None


def write_cache(cache_path: Path, bbox: tuple[float, float, float, float],
                ways: list[dict], done_tiles: list[str], complete: bool) -> None:
  cache_path.parent.mkdir(parents=True, exist_ok=True)
  cache_path.write_text(json.dumps({
    "bbox": bbox_key(bbox),
    "complete": complete,
    "done_tiles": done_tiles,
    "ways": ways,
  }), encoding="utf-8")


def overpass_query(south: float, west: float, north: float, east: float) -> str:
  highway_re = "^(" + "|".join(DRIVABLE_HIGHWAYS) + ")$"
  return (
    f"[out:json][timeout:180];"
    f'way["highway"~"{highway_re}"]({south:.6f},{west:.6f},{north:.6f},{east:.6f});'
    f"out tags geom;"
  )


def fetch_tile_split(south: float, west: float, north: float, east: float, depth: int = 0) -> list[dict]:
  try:
    return fetch_tile(south, west, north, east)
  except RuntimeError:
    if depth >= 5 or (north - south) < 0.015 or (east - west) < 0.015:
      raise
    mid_lat = (south + north) * 0.5
    mid_lon = (west + east) * 0.5
    print(f"splitting OSM tile {south:.3f},{west:.3f} .. {north:.3f},{east:.3f}", flush=True)
    ways = []
    for sub in (
      (south, west, mid_lat, mid_lon),
      (south, mid_lon, mid_lat, east),
      (mid_lat, west, north, mid_lon),
      (mid_lat, mid_lon, north, east),
    ):
      ways.extend(fetch_tile_split(*sub, depth=depth + 1))
    return ways


def decode_overpass_body(raw: bytes) -> dict:
  if raw.startswith(b"\x1f\x8b"):
    raw = gzip.decompress(raw)
  return json.loads(raw.decode("utf-8"))


def fetch_tile(south: float, west: float, north: float, east: float) -> list[dict]:
  body = urllib.parse.urlencode({"data": overpass_query(south, west, north, east)}).encode()
  last_error = None
  for attempt in range(8):
    url = OVERPASS_URLS[attempt % len(OVERPASS_URLS)]
    request = urllib.request.Request(
      url,
      data=body,
      headers={
        "User-Agent": "autospeed-osm-enrich/1.0",
        "Accept-Encoding": "identity",
      },
      method="POST",
    )
    try:
      with urllib.request.urlopen(request, timeout=200) as response:
        payload = decode_overpass_body(response.read())
      ways = []
      for element in payload.get("elements", []):
        if element.get("type") != "way":
          continue
        ways.append({
          "id": int(element["id"]),
          "tags": element.get("tags") or {},
          "geometry": element.get("geometry") or [],
        })
      return ways
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
      last_error = exc
      time.sleep(min(30.0, 2.0 * (attempt + 1)))
  raise RuntimeError(f"Overpass request failed: {last_error}")


def fetch_ways(cache_path: Path, bbox: tuple[float, float, float, float], refresh: bool) -> list[dict]:
  ways_by_id: dict[int, dict] = {}
  done_tiles: list[str] = []
  if not refresh:
    partial = load_cache(cache_path, bbox)
    if partial is not None and not partial.get("complete"):
      for way in partial.get("ways") or []:
        ways_by_id[int(way["id"])] = way
      done_tiles = list(partial.get("done_tiles") or [])
      print(f"resuming OSM download with {len(done_tiles)} tiles and {len(ways_by_id)} ways", flush=True)

  done = set(done_tiles)
  for south, west, north, east in iter_tiles(bbox):
    key = tile_key(south, west, north, east)
    if key in done:
      continue
    print(f"fetching OSM ways {south:.3f},{west:.3f} .. {north:.3f},{east:.3f}", flush=True)
    for way in fetch_tile_split(south, west, north, east):
      ways_by_id[way["id"]] = way
    done_tiles.append(key)
    done.add(key)
    write_cache(cache_path, bbox, list(ways_by_id.values()), done_tiles, complete=False)
    time.sleep(0.4)
  ways = list(ways_by_id.values())
  write_cache(cache_path, bbox, ways, done_tiles, complete=True)
  print(f"cached {len(ways)} OSM ways to {cache_path}", flush=True)
  return ways


def load_or_fetch_ways(cache_path: Path, bbox: tuple[float, float, float, float], refresh: bool) -> list[dict]:
  if not refresh:
    cached = load_cached_ways(cache_path, bbox)
    if cached is not None:
      print(f"using cached OSM ways: {cache_path} ({len(cached)} ways)", flush=True)
      return cached
  return fetch_ways(cache_path, bbox, refresh)


def write_node_osm(conn: sqlite3.Connection, rows: list[tuple]) -> None:
  conn.executescript(NODE_OSM_SCHEMA)
  conn.execute("DELETE FROM node_osm")
  conn.executemany(
    """
    INSERT INTO node_osm (
      node_id, way_id, highway, maxspeed_mps, source, match_distance_m, heading_error_deg
    ) VALUES (?, ?, ?, ?, ?, ?, ?)
    """,
    rows,
  )


def enrich_bins(bins_path: Path, cache_path: Path, refresh: bool = False) -> tuple[int, int]:
  conn = sqlite3.connect(bins_path)
  try:
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "nodes" not in tables:
      raise RuntimeError(f"{bins_path} has no nodes table")
    bbox = node_bbox(conn)
    ways = load_or_fetch_ways(cache_path, bbox, refresh)
    index = SegmentIndex(MATCH_RADIUS_M)
    for segment in ways_to_segments(ways):
      index.add(segment)

    rows = []
    unmatched = 0
    for node_id, lat, lon, bearing in conn.execute("SELECT node_id, lat, lon, bearing_deg FROM nodes"):
      matched = match_node(float(lat), float(lon), float(bearing) % 360.0, index)
      if matched is None:
        unmatched += 1
        continue
      rows.append((
        int(node_id),
        int(matched["way_id"]),
        matched["highway"],
        matched["maxspeed_mps"],
        matched["source"],
        float(matched["match_distance_m"]),
        float(matched["heading_error_deg"]),
      ))
    write_node_osm(conn, rows)
    conn.commit()
  finally:
    conn.close()
  return len(rows), unmatched


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--bins", type=Path, default=DEFAULT_BINS,
                      help="node SQLite database to enrich")
  parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE,
                      help="cached Overpass extract")
  parser.add_argument("--refresh", action="store_true",
                      help="download OSM ways even if a matching cache exists")
  return parser.parse_args()


def main() -> int:
  args = parse_args()
  bins_path = args.bins.expanduser()
  cache_path = args.cache.expanduser()
  if not bins_path.is_file():
    print(f"bins database not found: {bins_path}", file=sys.stderr)
    return 1
  try:
    matched, unmatched = enrich_bins(bins_path, cache_path, refresh=args.refresh)
  except (RuntimeError, sqlite3.Error, OSError, json.JSONDecodeError) as exc:
    print(exc, file=sys.stderr)
    return 1
  print(f"enriched {bins_path}: matched={matched} unmatched={unmatched}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
