#!/usr/bin/env python3
"""Overview of driving bookmarks from the last few days.

Reads qlogs for userBookmark, saves a road-camera frame and a map sample,
and writes an HTML page.

  python openpilot/tools/bookmarks/overview.py
  python openpilot/tools/bookmarks/overview.py --days 7 --out ~/.comma/bookmarks/index.html
"""
from __future__ import annotations

import argparse
import html
import json
import math
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import requests
from PIL import Image, ImageDraw

from openpilot.common.hardware.hw import Paths
from openpilot.tools.lib.api import CommaApi
from openpilot.tools.lib.auth_config import get_token
from openpilot.tools.lib.logreader import LogReader, ReadMode
from openpilot.tools.lib.route import Route

CAMERA_WIDTH = 720
CLIP_SECONDS = 10
CONNECT_BEFORE = 50
CONNECT_AFTER = 10
MAP_SIZE = (280, 180)
MAP_ZOOM = 15
TILE_PX = 256
OSM_TILE = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
USER_AGENT = "openpilot-bookmarks/1.0 (personal driving bookmark overview)"
CACHE_VERSION = 1


@dataclass
class Bookmark:
  route_name: str
  dongle_id: str
  log_id: str
  segment: int
  utc_ms: int
  frame: int | None
  lat: float | None
  lon: float | None
  route_start_ms: int
  camera: str | None = None
  source: str = "qcamera"
  repo: str = ""
  repo_url: str | None = None
  branch: str = ""
  commit_day: str = ""
  mono: int = 0

  @property
  def when(self) -> datetime:
    return datetime.fromtimestamp(self.utc_ms / 1000).astimezone()

  def clip_window(self) -> tuple[int, int]:
    """Seconds from the route start: the 10s ending at the bookmark."""
    end = max(1, int(round((self.utc_ms - self.route_start_ms) / 1000)))
    start = max(0, end - CLIP_SECONDS)
    if end <= start:
      end = start + 1
    return start, end

  def connect_window(self) -> tuple[int, int]:
    """Seconds from the route start: 50s before the bookmark and 10s after."""
    bookmark_s = max(0, int(round((self.utc_ms - self.route_start_ms) / 1000)))
    start = max(0, bookmark_s - CONNECT_BEFORE)
    end = bookmark_s + CONNECT_AFTER
    if end <= start:
      end = start + 1
    return start, end

  @property
  def connect_url(self) -> str:
    start, end = self.connect_window()
    return f"https://connect.comma.ai/{self.dongle_id}/{self.log_id}/{start}/{end}"

  def jotpluggler_url(self) -> str | None:
    """Same 50s-before / 10s-after window, opened in jotpluggler.

    Neighboring segments are included because a segment is 60s and the window
    crosses one boundary. The cursor is the bookmark's logMonoTime.
    """
    if self.mono <= 0:
      return None
    begin = max(0, self.segment - 1)
    end = self.segment + 1
    return (
      f"jotpluggler://{self.dongle_id}/{self.log_id}/{begin}:{end}"
      f"/{self.mono}/{CONNECT_BEFORE}/{CONNECT_AFTER}"
    )

  def key(self) -> str:
    return f"{self.route_name}/{self.segment}/{self.utc_ms}"


def comma_api() -> CommaApi:
  token = get_token()
  if not token:
    raise SystemExit("No comma account token. Authenticate with tools/lib/auth.py first.")
  return CommaApi(token)


def list_recent_routes(api: CommaApi, days: int) -> list[dict]:
  end = int(time.time())
  start = end - days * 24 * 3600
  devices = api.get("v1/me/devices/")
  routes: list[dict] = []
  for device in devices:
    found = api.get(
      f"v1/devices/{device['dongle_id']}/routes_segments",
      params={"start": start * 1000, "end": end * 1000},
    )
    routes.extend(found)
  routes.sort(key=lambda route: route.get("start_time_utc_millis") or 0, reverse=True)
  return routes


def segment_starts_ms(route: dict) -> dict[int, int]:
  numbers = route.get("segment_numbers") or []
  starts = route.get("segment_start_times") or []
  if not numbers or not starts:
    return {}
  scale = 1000 if starts[0] < 10_000_000_000 else 1
  return {int(number): int(start) * scale for number, start in zip(numbers, starts, strict=False)}


def _valid_fix(lat: float, lon: float, accuracy: float, unix_ms: int) -> bool:
  if not math.isfinite(lat) or not math.isfinite(lon):
    return False
  if abs(lat) > 90 or abs(lon) > 180 or (abs(lat) < 1e-5 and abs(lon) < 1e-5):
    return False
  if unix_ms < 1_000_000_000_000:
    return False
  return accuracy <= 0 or accuracy < 100


def scan_qlog(url: str) -> list[dict]:
  """Return bookmark records from one qlog. Times are log-monotonic nanoseconds."""
  road_frames: list[tuple[int, int]] = []
  q_frames: list[tuple[int, int]] = []
  fixes: list[tuple[int, float, float, int]] = []
  marks: list[int] = []
  build: dict[str, str] = {}
  first_mono: int | None = None
  for msg in LogReader(url, ReadMode.QLOG):
    mono = int(msg.logMonoTime)
    if first_mono is None:
      first_mono = mono
    kind = msg.which()
    if kind == "userBookmark":
      marks.append(mono)
    elif kind == "initData" and not build:
      data = msg.initData
      build = {
        "git_remote": str(data.gitRemote or ""),
        "git_branch": str(data.gitBranch or ""),
        "git_commit_date": str(data.gitCommitDate or ""),
        "git_src_commit_date": str(data.gitSrcCommitDate or ""),
      }
    elif kind == "narrowRoadEncodeIdx":
      # segmentId is the frame's index in the camera file. segmentIdEncode is left unset.
      road_frames.append((mono, int(msg.narrowRoadEncodeIdx.segmentId)))
    elif kind == "qNarrowRoadEncodeIdx":
      q_frames.append((mono, int(msg.qNarrowRoadEncodeIdx.segmentId)))
    elif kind == "gpsLocationExternal":
      fix = msg.gpsLocationExternal
      lat, lon = float(fix.latitude), float(fix.longitude)
      unix_ms = int(fix.unixTimestampMillis)
      accuracy = float(fix.horizontalAccuracy)
      if _valid_fix(lat, lon, accuracy, unix_ms):
        fixes.append((mono, lat, lon, unix_ms))
  if not marks or first_mono is None:
    return []

  # The UI publishes one userBookmark per press. Ignore a second message from the same press.
  pressed: list[int] = []
  for mono in marks:
    if pressed and mono - pressed[-1] < 2_000_000_000:
      continue
    pressed.append(mono)

  found = []
  for mono in pressed:
    lat = lon = None
    utc_ms = None
    if fixes:
      fix_mono, lat, lon, fix_unix = min(fixes, key=lambda item: abs(item[0] - mono))
      utc_ms = int(fix_unix + (mono - fix_mono) / 1e6)
    found.append({
      "mono": mono,
      "first_mono": first_mono,
      "road_frame": _nearest_frame(road_frames, mono),
      "q_frame": _nearest_frame(q_frames, mono),
      "frame_field": "segmentId",
      "lat": lat,
      "lon": lon,
      "utc_ms": utc_ms,
      "git_remote": "",
      "git_branch": "",
      "git_commit_date": "",
      "git_src_commit_date": "",
      **build,
    })
  return found


def _nearest_frame(frames: list[tuple[int, int]], mono: int) -> int | None:
  if not frames:
    return None
  return min(frames, key=lambda item: abs(item[0] - mono))[1]


def cache_path() -> Path:
  path = Path(Paths.comma_home()) / "bookmarks" / "cache.json"
  path.parent.mkdir(parents=True, exist_ok=True)
  return path


def load_cache() -> dict:
  path = cache_path()
  if not path.exists():
    return {"version": CACHE_VERSION, "segments": {}}
  try:
    data = json.loads(path.read_text())
  except json.JSONDecodeError:
    return {"version": CACHE_VERSION, "segments": {}}
  if data.get("version") != CACHE_VERSION:
    return {"version": CACHE_VERSION, "segments": {}}
  data.setdefault("segments", {})
  return data


def save_cache(cache: dict) -> None:
  cache_path().write_text(json.dumps(cache))


def collect_bookmarks(routes: list[dict], jobs: int, refresh: bool) -> list[Bookmark]:
  cache = load_cache()
  if refresh:
    cache = {"version": CACHE_VERSION, "segments": {}}
  bookmarks: list[Bookmark] = []
  pending: list[tuple[dict, int, str, str, str | None, str | None]] = []

  for route in routes:
    fullname = route["fullname"]
    route_name = fullname.replace("|", "/")
    dongle_id, log_id = route_name.split("/", 1)
    procqlog = route.get("procqlog")
    starts = segment_starts_ms(route)
    try:
      files = Route(route_name)
    except Exception as err:
      print(f"skip {route_name}: {err}", file=sys.stderr)
      continue
    qlogs = files.qlog_paths()
    roads = files.camera_paths()
    qcams = files.qcamera_paths()
    for seg in route.get("segment_numbers") or []:
      if seg >= len(qlogs) or not qlogs[seg]:
        continue
      cache_key = f"{fullname}/{seg}/{procqlog}"
      cached = cache["segments"].get(cache_key)
      road = roads[seg] if seg < len(roads) else None
      qcamera = qcams[seg] if seg < len(qcams) else None
      # Older entries stored segmentIdEncode, which the encoder never sets, so every frame was 0.
      stale = cached is not None and any(
        "road_frame" not in record or record.get("frame_field") != "segmentId" or "git_remote" not in record
        for record in cached
      )
      if cached is None or stale:
        pending.append((route, seg, qlogs[seg], cache_key, road, qcamera))
        continue
      bookmarks.extend(_bookmarks_from_records(dongle_id, log_id, route_name, seg, starts, cached, road, qcamera, route))

  print(f"scanning {len(pending)} segments, {len(bookmarks)} bookmarks already cached", flush=True)
  if not pending:
    return sorted(bookmarks, key=lambda item: item.utc_ms, reverse=True)

  lock = threading.Lock()
  done = 0

  def finish(route: dict, seg: int, cache_key: str, road: str | None, qcamera: str | None, records: list[dict]) -> None:
    nonlocal done
    dongle_id, log_id = route["fullname"].replace("|", "/").split("/", 1)
    route_name = f"{dongle_id}/{log_id}"
    starts = segment_starts_ms(route)
    with lock:
      cache["segments"][cache_key] = records
      bookmarks.extend(_bookmarks_from_records(dongle_id, log_id, route_name, seg, starts, records, road, qcamera, route))
      done += 1
      if done % 10 == 0 or done == len(pending):
        print(f"  {done}/{len(pending)} segments", flush=True)
        save_cache(cache)

  with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
    futures = {
      pool.submit(scan_qlog, url): (route, seg, cache_key, road, qcamera)
      for route, seg, url, cache_key, road, qcamera in pending
    }
    for future in as_completed(futures):
      route, seg, cache_key, road, qcamera = futures[future]
      try:
        records = future.result()
      except Exception as err:
        print(f"segment {route['fullname']} {seg} failed: {err}", file=sys.stderr)
        continue
      finish(route, seg, cache_key, road, qcamera, records)
  save_cache(cache)
  return sorted(bookmarks, key=lambda item: item.utc_ms, reverse=True)


def _repo_name(remote: str) -> tuple[str, str | None]:
  text = remote.strip().strip("'\"")
  if not text:
    return "", None
  cleaned = text.removesuffix(".git")
  if cleaned.startswith("git@"):
    host, _, path = cleaned[4:].partition(":")
    cleaned = f"{host}/{path}"
  elif "://" in cleaned:
    cleaned = cleaned.split("://", 1)[1]
  parts = [part for part in cleaned.split("/") if part]
  if len(parts) >= 3 and "." in parts[0]:
    return f"{parts[-2]}/{parts[-1]}", "https://" + "/".join(parts[:3])
  if text.startswith("http"):
    return text, text
  return text, None


def _commit_day(raw: str) -> str:
  """GitCommitDate is '%ct %ci', sometimes wrapped in quotes."""
  for part in raw.strip().strip("'\"").split():
    if len(part) == 10 and part[4] == "-" and part[7] == "-":
      try:
        return datetime.strptime(part, "%Y-%m-%d").strftime("%-d %b %Y")
      except ValueError:
        continue
  return ""


def _build_info(record: dict) -> tuple[str, str | None, str, str]:
  repo, repo_url = _repo_name(str(record.get("git_remote") or ""))
  branch = str(record.get("git_branch") or "").strip().strip("'\"")
  # Prebuilt releases record the source commit separately from the branch tip.
  day = _commit_day(str(record.get("git_src_commit_date") or "")) or _commit_day(str(record.get("git_commit_date") or ""))
  return repo, repo_url, branch, day


def _choose_camera(record: dict, road: str | None, qcamera: str | None) -> tuple[str | None, int | None, str]:
  road_frame = record.get("road_frame")
  q_frame = record.get("q_frame", record.get("frame"))
  if road and road_frame is not None:
    return road, int(road_frame), "road"
  if q_frame is None:
    return qcamera, None, "qcamera"
  return qcamera, int(q_frame), "qcamera"


def _bookmarks_from_records(dongle_id: str, log_id: str, route_name: str, seg: int,
                            starts: dict[int, int], records: list[dict], road: str | None,
                            qcamera: str | None, route: dict) -> list[Bookmark]:
  route_start_ms = int(route.get("start_time_utc_millis") or starts.get(0) or 0)
  found = []
  for record in records:
    utc_ms = record.get("utc_ms")
    if utc_ms is None and seg in starts and record.get("first_mono"):
      utc_ms = int(starts[seg] + (record["mono"] - record["first_mono"]) / 1e6)
    if utc_ms is None:
      continue
    camera, frame, source = _choose_camera(record, road, qcamera)
    repo, repo_url, branch, commit_day = _build_info(record)
    found.append(Bookmark(
      route_name=route_name,
      dongle_id=dongle_id,
      log_id=log_id,
      segment=seg,
      utc_ms=int(utc_ms),
      frame=frame,
      lat=record.get("lat"),
      lon=record.get("lon"),
      route_start_ms=route_start_ms,
      camera=camera,
      source=source,
      repo=repo,
      repo_url=repo_url,
      branch=branch,
      commit_day=commit_day,
      mono=int(record.get("mono") or 0),
    ))
  return found


def _tile_xy(lat: float, lon: float, zoom: int) -> tuple[float, float]:
  n = 2 ** zoom
  x = (lon + 180.0) / 360.0 * n
  lat_rad = math.radians(lat)
  y = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
  return x, y


def _fetch_tile(session: requests.Session, zoom: int, x: int, y: int, cache_dir: Path) -> Image.Image:
  n = 2 ** zoom
  x %= n
  dest = cache_dir / str(zoom) / str(x) / f"{y}.png"
  if dest.exists():
    return Image.open(dest).convert("RGB")
  blank = Image.new("RGB", (TILE_PX, TILE_PX), (232, 228, 220))
  if y < 0 or y >= n:
    return blank
  url = OSM_TILE.format(z=zoom, x=x, y=y)
  try:
    response = session.get(url, timeout=20)
    response.raise_for_status()
  except requests.RequestException:
    return blank
  dest.parent.mkdir(parents=True, exist_ok=True)
  dest.write_bytes(response.content)
  return Image.open(dest).convert("RGB")


def save_map(lat: float, lon: float, dest: Path, session: requests.Session, cache_dir: Path) -> None:
  x, y = _tile_xy(lat, lon, MAP_ZOOM)
  center_tile_x, center_tile_y = int(math.floor(x)), int(math.floor(y))
  canvas = Image.new("RGB", (TILE_PX * 3, TILE_PX * 3))
  for dy in (-1, 0, 1):
    for dx in (-1, 0, 1):
      tile = _fetch_tile(session, MAP_ZOOM, center_tile_x + dx, center_tile_y + dy, cache_dir)
      canvas.paste(tile, ((dx + 1) * TILE_PX, (dy + 1) * TILE_PX))
  px = (x - center_tile_x) * TILE_PX + TILE_PX
  py = (y - center_tile_y) * TILE_PX + TILE_PX
  width, height = MAP_SIZE
  left = int(round(px - width / 2))
  top = int(round(py - height / 2))
  crop = canvas.crop((left, top, left + width, top + height))
  draw = ImageDraw.Draw(crop)
  cx, cy = width // 2, height // 2
  draw.ellipse((cx - 7, cy - 7, cx + 7, cy + 7), fill=(216, 74, 58), outline=(255, 255, 255), width=2)
  dest.parent.mkdir(parents=True, exist_ok=True)
  crop.save(dest, "JPEG", quality=85)


def _fit_width(image: Image.Image) -> Image.Image:
  image.thumbnail((CAMERA_WIDTH, CAMERA_WIDTH), Image.Resampling.LANCZOS)
  return image


def _video_size(video: Path) -> tuple[int, int]:
  probe = subprocess.run(
    ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
     "-of", "csv=p=0:s=x", str(video)],
    check=True, capture_output=True, text=True, timeout=30,
  )
  width, height = (int(part) for part in probe.stdout.strip().splitlines()[0].split("x"))
  return width, height


def _hevc_frame(video: Path, frame_index: int) -> Image.Image:
  from openpilot.tools.lib.framereader import FrameReader

  # Road camera is raw HEVC. Index the file and decode the GOP that holds this frame.
  frame = FrameReader(str(video), pix_fmt="rgb24", hwaccel="none", loglevel="error").get(frame_index)
  return Image.fromarray(frame)


def _compressed_frame(video: Path, frame_index: int) -> Image.Image:
  """Decode one frame from qcamera. The bundled ffmpeg has no select or trim filter."""
  import numpy as np

  width, height = _video_size(video)
  frame_bytes = width * height * 3
  proc = subprocess.Popen(
    ["ffmpeg", "-v", "error", "-nostdin", "-i", str(video), "-an", "-f", "rawvideo", "-pix_fmt", "rgb24",
     "-frames:v", str(frame_index + 1), "pipe:1"],
    stdout=subprocess.PIPE,
  )
  assert proc.stdout is not None
  frame = b""
  try:
    for index in range(frame_index + 1):
      chunk = proc.stdout.read(frame_bytes)
      if len(chunk) != frame_bytes:
        raise RuntimeError(f"camera ended before frame {frame_index}")
      if index == frame_index:
        frame = chunk
  finally:
    proc.stdout.close()
    code = proc.wait(timeout=60)
  if code != 0:
    raise RuntimeError(f"ffmpeg exited {code}")
  array = np.frombuffer(frame, dtype=np.uint8).reshape((height, width, 3))
  return Image.fromarray(array)


def save_camera_frame(url: str, frame_index: int, dest: Path) -> None:
  dest.parent.mkdir(parents=True, exist_ok=True)
  video = _local_video(url)
  frame_index = max(0, int(frame_index))
  image = _hevc_frame(video, frame_index) if video.suffix == ".hevc" else _compressed_frame(video, frame_index)
  _fit_width(image).save(dest, "JPEG", quality=85)


def _local_video(url: str) -> Path:
  from hashlib import md5

  from openpilot.tools.lib.filereader import FileReader

  suffix = ".hevc" if "fcamera.hevc" in url or url.split("?", 1)[0].endswith(".hevc") else ".ts"
  folder = Path(Paths.comma_home()) / "bookmarks" / "video"
  folder.mkdir(parents=True, exist_ok=True)
  dest = folder / f"{md5(url.split('?', 1)[0].encode()).hexdigest()}{suffix}"
  if dest.exists() and dest.stat().st_size > 0:
    return dest
  with FileReader(url) as src:
    data = src.read()
  if not data:
    raise RuntimeError("camera file is empty")
  dest.write_bytes(data)
  return dest


def media_name(bookmark: Bookmark, kind: str) -> str:
  stamp = bookmark.when.strftime("%Y%m%d-%H%M%S")
  # The frame is part of the name so a corrected index replaces the old still.
  frame = f"-f{bookmark.frame}" if kind in ("road", "qcamera") and bookmark.frame is not None else ""
  return f"{stamp}-{bookmark.log_id}-{bookmark.segment}-{kind}{frame}.jpg"


def ensure_images(bookmarks: list[Bookmark], media_dir: Path) -> dict[str, dict[str, str]]:
  media_dir.mkdir(parents=True, exist_ok=True)
  tile_dir = Path(Paths.comma_home()) / "bookmarks" / "tiles"
  session = requests.Session()
  session.headers["User-Agent"] = USER_AGENT
  images: dict[str, dict[str, str]] = {}
  for bookmark in bookmarks:
    images[bookmark.key()] = {}
    camera_name = media_name(bookmark, bookmark.source)
    map_name = media_name(bookmark, "map")
    camera_path = media_dir / camera_name
    map_path = media_dir / map_name
    if bookmark.frame is not None and bookmark.camera and not camera_path.exists():
      try:
        print(f"frame {bookmark.source} {bookmark.route_name}/{bookmark.segment}", flush=True)
        save_camera_frame(bookmark.camera, bookmark.frame, camera_path)
      except Exception as err:
        print(f"camera frame failed for {bookmark.route_name}/{bookmark.segment}: {err}", file=sys.stderr)
    if camera_path.exists():
      images[bookmark.key()]["camera"] = f"media/{camera_name}"
    if bookmark.lat is not None and bookmark.lon is not None and not map_path.exists():
      try:
        save_map(bookmark.lat, bookmark.lon, map_path, session, tile_dir)
      except Exception as err:
        print(f"map failed for {bookmark.route_name}/{bookmark.segment}: {err}", file=sys.stderr)
    if map_path.exists():
      images[bookmark.key()]["map"] = f"media/{map_name}"
  return images


def save_camera_clip(bookmark: Bookmark, dest: Path) -> None:
  """Ten seconds of the camera file ending at the bookmark. Used when the UI clip has no log."""
  if bookmark.camera is None or bookmark.frame is None:
    raise RuntimeError("no camera for clip")
  video = _local_video(bookmark.camera)
  end = (max(0, bookmark.frame) + 1) / 20
  start = max(0.0, end - CLIP_SECONDS)
  cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y"]
  if video.suffix == ".hevc":
    cmd += ["-f", "hevc"]
  cmd += [
    "-ss", f"{start:.3f}", "-i", str(video),
    "-t", f"{max(0.5, end - start):.3f}", "-an",
    "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
    str(dest),
  ]
  subprocess.run(cmd, check=True, timeout=180)


def clip_name(bookmark: Bookmark) -> str:
  stamp = bookmark.when.strftime("%Y%m%d-%H%M%S")
  return f"{stamp}-{bookmark.log_id}-{bookmark.segment}-clip.mp4"


def _clip_is_big(path: Path) -> bool:
  """The big UI renders at 2160x1080. A smaller file is an older clip."""
  if not path.exists() or path.stat().st_size <= 10_000:
    return False
  probe = subprocess.run(
    ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width",
     "-of", "csv=p=0", str(path)],
    capture_output=True, text=True, timeout=30,
  )
  try:
    return int(probe.stdout.strip().splitlines()[0]) >= 1920
  except (ValueError, IndexError):
    return False


def ensure_clips(bookmarks: list[Bookmark], media_dir: Path) -> dict[str, str]:
  media_dir.mkdir(parents=True, exist_ok=True)
  root = Path(__file__).resolve().parents[3]
  env = os.environ.copy()
  # The desktop raylib backend crashes in X11 init on this Wayland session.
  env["RAYLIB_BACKEND"] = "headless"
  env["PYTHONPATH"] = os.pathsep.join([
    str(root),
    str(root / "opendbc_repo"),
    str(root / "msgq_repo"),
    env.get("PYTHONPATH", ""),
  ])
  clips: dict[str, str] = {}
  for bookmark in bookmarks:
    name = clip_name(bookmark)
    dest = media_dir / name
    if not _clip_is_big(dest):
      start, end = bookmark.clip_window()
      print(f"clip {bookmark.route_name} {start}-{end}s", flush=True)
      try:
        subprocess.run(
          [sys.executable, str(root / "openpilot/tools/clip/run.py"),
           bookmark.route_name, "-s", str(start), "-e", str(end), "--big", "-o", str(dest)],
          check=True,
          env=env,
          cwd=root,
        )
      except subprocess.CalledProcessError as err:
        dest.unlink(missing_ok=True)
        print(f"clip failed for {bookmark.route_name}/{bookmark.segment}: {err}", file=sys.stderr)
        try:
          print(f"camera clip {bookmark.route_name}/{bookmark.segment}", flush=True)
          save_camera_clip(bookmark, dest)
        except Exception as clip_err:
          dest.unlink(missing_ok=True)
          print(f"camera clip failed for {bookmark.route_name}/{bookmark.segment}: {clip_err}", file=sys.stderr)
          continue
    if dest.exists() and dest.stat().st_size > 10_000:
      clips[bookmark.key()] = f"media/{name}"
  return clips


def _build_html(bookmark: Bookmark) -> str:
  parts: list[str] = []
  if bookmark.repo:
    label = html.escape(bookmark.repo)
    if bookmark.repo_url:
      url = html.escape(bookmark.repo_url, quote=True)
      parts.append(f'<a href="{url}" target="_blank" rel="noopener">{label}</a>')
    else:
      parts.append(label)
  if bookmark.branch:
    parts.append(html.escape(bookmark.branch))
  if bookmark.commit_day:
    parts.append(html.escape(bookmark.commit_day))
  if not parts:
    return ""
  return f'<p class="build">{ "<br>".join(parts) }</p>'


def render_html(bookmarks: list[Bookmark], images: dict[str, dict[str, str]], clips: dict[str, str], days: int) -> str:
  groups: dict[str, list[Bookmark]] = {}
  for bookmark in bookmarks:
    groups.setdefault(bookmark.when.strftime("%A %-d %B"), []).append(bookmark)

  sections = []
  for day, items in groups.items():
    cards = []
    for bookmark in items:
      shot = images.get(bookmark.key(), {})
      clock = bookmark.when.strftime("%H:%M:%S")
      camera = shot.get("camera")
      mini = shot.get("map")
      clip = clips.get(bookmark.key())
      if clip and camera:
        camera_html = (
          f'<video class="camera" controls preload="none" poster="{html.escape(camera)}"'
          f' src="{html.escape(clip)}"></video>'
        )
      elif camera:
        camera_html = f'<img class="camera" src="{html.escape(camera)}" alt="Road camera at {html.escape(clock)}">'
      else:
        camera_html = '<div class="missing camera">No camera frame</div>'
      clip_link = f'<a href="{html.escape(clip)}">Play clip</a>' if clip else ""
      map_html = (
        f'<img class="map" src="{html.escape(mini)}" alt="Map at {html.escape(clock)}">'
        if mini else '<div class="missing map">No position</div>'
      )
      href = html.escape(bookmark.connect_url, quote=True)
      jot_url = bookmark.jotpluggler_url()
      jot_link = (
        f'<a href="{html.escape(jot_url, quote=True)}">Open in jotpluggler</a>'
        if jot_url else ""
      )
      cards.append(
        f'''<article class="card">
          <div class="meta">
            <time datetime="{bookmark.when.isoformat()}">{html.escape(clock)}</time>
            {_build_html(bookmark)}
            {map_html}
            {clip_link}
            <a href="{href}" target="_blank" rel="noopener">Open in connect</a>
            {jot_link}
          </div>
          {camera_html}
        </article>'''
      )
    sections.append(f'<section><h2>{html.escape(day)}</h2>{"".join(cards)}</section>')

  count = len(bookmarks)
  label = "1 bookmark" if count == 1 else f"{count} bookmarks"
  body = "\n".join(sections) if sections else '<p class="empty">No bookmarks in this period.</p>'
  return f'''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Bookmarks</title>
  <style>
    :root {{ color-scheme: light; }}
    body {{ margin: 0; background: #f3f0e8; color: #1c1c1c; font: 16px/1.4 system-ui, sans-serif; }}
    main {{ max-width: 980px; margin: 0 auto; padding: 2rem 1.25rem 4rem; }}
    h1 {{ font-size: 1.8rem; font-weight: 650; margin: 0; }}
    .summary {{ margin: 0.25rem 0 0; color: #5c584f; }}
    h2 {{ font-size: 1.05rem; font-weight: 650; margin: 2rem 0 0.75rem; }}
    .card {{ display: grid; grid-template-columns: 200px minmax(0, 1fr); gap: 0.8rem 1rem; background: #fff; border: 1px solid #e2ddd2; border-radius: 10px; padding: 0.8rem; margin: 0 0 0.8rem; }}
    .meta {{ display: flex; flex-direction: column; gap: 0.55rem; }}
    time {{ font-variant-numeric: tabular-nums; font-size: 1.35rem; font-weight: 650; }}
    .build {{ margin: 0; color: #5c584f; font-size: 0.82rem; }}
    .build a {{ color: inherit; }}
    a {{ color: #1d4e89; text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    .map, .camera, video.camera, .missing {{ border-radius: 6px; }}
    .map {{ width: 200px; height: 140px; object-fit: cover; background: #e8e4dc; }}
    .camera, video.camera {{ width: 100%; height: auto; background: #e8e4dc; }}
    .missing {{ display: grid; place-items: center; color: #6d6860; background: #e8e4dc; }}
    .missing.map {{ width: 200px; height: 140px; }}
    .missing.camera {{ min-height: 180px; }}
    .empty {{ color: #5c584f; }}
    @media (max-width: 720px) {{
      .card {{ grid-template-columns: 1fr; }}
      .map, .missing.map {{ width: 100%; }}
    }}
  </style>
</head>
<body>
  <main>
    <header>
      <h1>Bookmarks</h1>
      <p class="summary">{html.escape(label)} from the last {days} days</p>
    </header>
    {body}
  </main>
</body>
</html>
'''


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description="Write an HTML overview of recent driving bookmarks.")
  parser.add_argument("--days", type=int, default=7, help="How many days back to search")
  parser.add_argument("--out", type=Path, default=None, help="HTML output path")
  parser.add_argument("--jobs", type=int, default=4, help="Segments to read at once")
  parser.add_argument("--refresh", action="store_true", help="Ignore the segment cache")
  args = parser.parse_args()
  if args.days < 1:
    parser.error("--days must be at least 1")
  if args.out is None:
    args.out = Path(Paths.comma_home()) / "bookmarks" / "index.html"
  return args


def main() -> None:
  args = parse_args()
  routes = list_recent_routes(comma_api(), args.days)
  print(f"{len(routes)} routes in the last {args.days} days", flush=True)
  bookmarks = collect_bookmarks(routes, args.jobs, args.refresh)
  print(f"{len(bookmarks)} bookmarks", flush=True)
  media_dir = args.out.parent / "media"
  images = ensure_images(bookmarks, media_dir)
  clips = ensure_clips(bookmarks, media_dir)
  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(render_html(bookmarks, images, clips, args.days))
  opener = Path(__file__).with_name("open_jotpluggler.py")
  subprocess.run([sys.executable, str(opener), "--install"], check=False)
  print(args.out, flush=True)


if __name__ == "__main__":
  main()
