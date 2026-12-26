#!/usr/bin/env python3
"""Create an interactive map of autospeed road nodes and their connections.

The node database is read from the default autospeed directory unless --bins is
given: /data/autospeed on a comma device, otherwise ~/.comma/autospeed. The map
is written next to that database unless --out is given.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

from openpilot.selfdrive.controls.lib.autospeed import AUTOSPEED_DIR, DEFAULT_BINS, T_IDXS  # noqa: E402

DEFAULT_OUT = AUTOSPEED_DIR / "autospeed_bins_map.html"

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Autospeed node map</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #121417;
      --panel: #1b1f24;
      --text: #e8eaed;
      --muted: #9aa3ad;
      --line: #3a424c;
      --accent: #7eb6ff;
    }
    * { box-sizing: border-box; }
    html, body { margin: 0; height: 100%; background: var(--bg); color: var(--text);
      font: 14px/1.4 ui-sans-serif, system-ui, sans-serif; }
    #app { display: grid; grid-template-rows: auto 1fr; height: 100%; }
    header { display: flex; flex-wrap: wrap; gap: 12px 20px; align-items: center;
      padding: 10px 14px; background: var(--panel); border-bottom: 1px solid var(--line); }
    h1 { margin: 0; font-size: 16px; font-weight: 600; }
    .meta { color: var(--muted); }
    label { display: inline-flex; gap: 6px; align-items: center; color: var(--text); }
    #map { width: 100%; height: 100%; display: block; cursor: grab; background: #0d1116; }
    #map.dragging { cursor: grabbing; }
    #status { position: absolute; left: 12px; bottom: 12px; padding: 6px 8px;
      background: rgba(18, 20, 23, 0.88); border: 1px solid var(--line); color: var(--muted); }
    #info { position: absolute; right: 12px; top: 64px; width: min(340px, calc(100% - 24px));
      padding: 10px 12px; background: rgba(27, 31, 36, 0.94); border: 1px solid var(--line);
      max-height: calc(100% - 88px); overflow: auto; }
    #info[hidden] { display: none; }
    #legend { display: flex; flex-wrap: wrap; gap: 6px 10px; }
    .swatch { display: inline-flex; gap: 5px; align-items: center; color: var(--muted); font-size: 12px; }
    .swatch i { width: 10px; height: 10px; display: inline-block; }
    main { position: relative; min-height: 0; }
  </style>
</head>
<body>
  <div id="app">
    <header>
      <h1>Autospeed nodes and connections</h1>
      <div class="meta" id="counts"></div>
      <label><input type="checkbox" id="showBins" checked> Nodes</label>
      <label><input type="checkbox" id="showLinks" checked> Connections</label>
      <label>vEgo <input type="number" id="vEgo" value="15" min="0" step="0.5" style="width:64px"></label>
      <label>set cruise <input type="number" id="vCruise" value="33" min="0" step="0.5" style="width:64px"></label>
      <label><input type="checkbox" id="dbSpeed" checked> Database speed</label>
      <label><input type="checkbox" id="dbCurvature"> Database curvature</label>
      <label><input type="checkbox" id="osmSpeed" checked> OSM speed</label>
      <label><input type="checkbox" id="speedRec" checked> Optimized speed</label>
      <div id="legend"></div>
    </header>
    <main>
      <canvas id="map"></canvas>
      <div id="status"></div>
      <div id="info" hidden></div>
    </main>
  </div>
  <script>
    const DATA = __DATA__;
    const BEARING_COLORS = [
      "#4e79a7", "#f28e2b", "#e15759", "#76b7b2",
      "#59a14f", "#edc948", "#b07aa1", "#ff9da7",
      "#9c755f", "#bab0ac", "#86bcb6", "#d37295"
    ];
    const canvas = document.getElementById("map");
    const ctx = canvas.getContext("2d");
    const statusEl = document.getElementById("status");
    const infoEl = document.getElementById("info");
    const countsEl = document.getElementById("counts");
    const showBins = document.getElementById("showBins");
    const showLinks = document.getElementById("showLinks");
    const vEgoEl = document.getElementById("vEgo");
    const vCruiseEl = document.getElementById("vCruise");
    const dbSpeedEl = document.getElementById("dbSpeed");
    const dbCurvatureEl = document.getElementById("dbCurvature");
    const osmSpeedEl = document.getElementById("osmSpeed");
    const speedRecEl = document.getElementById("speedRec");
    const legend = document.getElementById("legend");
    const T_IDXS = DATA.tIdxs;
    const NODE_RADIUS_M = 8;
    const ALT_TOL_M = 12;
    const HEADING_TOL_DEG = 30;
    const METERS_PER_DEG = 111320;
    const SOURCE_COLOR = {
      set_cruise: "#e8eaed",
      curvature: "#7eb6ff",
      database_curvature: "#b07aa1",
      free_flow_max: "#f28e2b",
      free_flow_q90: "#59a14f",
      osm: "#76b7b2",
      speed_rec: "#edc948",
    };

    countsEl.textContent = DATA.bins.length.toLocaleString() + " nodes, " +
      DATA.links.length.toLocaleString() + " connections";
    for (let i = 0; i < 12; i++) {
      const item = document.createElement("span");
      item.className = "swatch";
      item.innerHTML = "<i style='background:" + BEARING_COLORS[i] + "'></i>" +
        (i * 30) + "–" + ((i + 1) * 30) + "°";
      legend.appendChild(item);
    }

    const bins = DATA.bins;
    const links = DATA.links;
    let selected = -1;
    let cruise = null;
    let dragging = false;
    let lastX = 0;
    let lastY = 0;
    let scale = 1;
    let originX = 0;
    let originY = 0;

    function lonToX(lon) {
      return (lon + 180) / 360;
    }
    function latToY(lat) {
      const s = Math.sin(lat * Math.PI / 180);
      return 0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI);
    }
    function xToLon(x) {
      return x * 360 - 180;
    }
    function yToLat(y) {
      const n = Math.PI - 2 * Math.PI * y;
      return 180 / Math.PI * Math.atan(Math.sinh(n));
    }

    const world = bins.map((b) => [lonToX(b[1]), latToY(b[0])]);

    function resize() {
      const rect = canvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.max(1, Math.floor(rect.width * dpr));
      canvas.height = Math.max(1, Math.floor(rect.height * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      draw();
    }

    function fitAll() {
      let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
      for (const [x, y] of world) {
        if (x < minX) minX = x;
        if (y < minY) minY = y;
        if (x > maxX) maxX = x;
        if (y > maxY) maxY = y;
      }
      const rect = canvas.getBoundingClientRect();
      const pad = 0.08;
      const sx = rect.width / Math.max(1e-9, (maxX - minX) * (1 + pad * 2));
      const sy = rect.height / Math.max(1e-9, (maxY - minY) * (1 + pad * 2));
      scale = Math.min(sx, sy);
      originX = rect.width / 2 - ((minX + maxX) / 2) * scale;
      originY = rect.height / 2 - ((minY + maxY) / 2) * scale;
    }

    function fitStart() {
      const rect = canvas.getBoundingClientRect();
      const x = lonToX(DATA.start.lon);
      const y = latToY(DATA.start.lat);
      scale = DATA.start.scale;
      originX = rect.width / 2 - x * scale;
      originY = rect.height / 2 - y * scale;
    }

    function screenOf(i) {
      return [world[i][0] * scale + originX, world[i][1] * scale + originY];
    }

    function visibleBounds() {
      const rect = canvas.getBoundingClientRect();
      return {
        minLon: xToLon((0 - originX) / scale),
        maxLon: xToLon((rect.width - originX) / scale),
        maxLat: yToLat((0 - originY) / scale),
        minLat: yToLat((rect.height - originY) / scale),
      };
    }

    function inView(lat, lon, bounds, pad) {
      return lon >= bounds.minLon - pad && lon <= bounds.maxLon + pad &&
        lat >= bounds.minLat - pad && lat <= bounds.maxLat + pad;
    }

    function draw() {
      const rect = canvas.getBoundingClientRect();
      ctx.clearRect(0, 0, rect.width, rect.height);
      const bounds = visibleBounds();
      const pad = Math.max(0.002, 40 / scale * 0.01);
      let visibleBins = 0;
      let visibleLinks = 0;
      const point = Math.max(1.4, Math.min(4.5, scale / 180000));

      if (showLinks.checked) {
        ctx.lineWidth = Math.max(0.6, point * 0.35);
        for (const [a, b] of links) {
          const ba = bins[a];
          const bb = bins[b];
          if (!inView(ba[0], ba[1], bounds, pad) && !inView(bb[0], bb[1], bounds, pad)) {
            continue;
          }
          const [x1, y1] = screenOf(a);
          const [x2, y2] = screenOf(b);
          ctx.strokeStyle = selected === a || selected === b ? "#f2f4f7" : "rgba(180, 196, 214, 0.45)";
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
          visibleLinks += 1;
        }
      }

      if (showBins.checked) {
        for (let i = 0; i < bins.length; i++) {
          const bin = bins[i];
          if (!inView(bin[0], bin[1], bounds, pad)) continue;
          const [x, y] = screenOf(i);
          ctx.fillStyle = BEARING_COLORS[Math.floor((((bin[2] % 360) + 360) % 360) / 30) % 12];
          ctx.fillRect(x - point / 2, y - point / 2, point, point);
          visibleBins += 1;
        }
      }

      if (cruise && cruise.path.length) {
        ctx.strokeStyle = "#f2c14e";
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        cruise.path.forEach((nodeI, idx) => {
          const [x, y] = screenOf(nodeI);
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
      }

      if (selected >= 0) {
        const [x, y] = screenOf(selected);
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(x - 5, y - 5, 10, 10);
      }

      statusEl.textContent = visibleBins.toLocaleString() + " nodes, " +
        visibleLinks.toLocaleString() + " connections in view. Drag to pan, scroll to zoom.";
    }

    function nearestBin(mx, my) {
      let best = -1;
      let bestD = 64;
      const bounds = visibleBounds();
      for (let i = 0; i < bins.length; i++) {
        const bin = bins[i];
        if (!inView(bin[0], bin[1], bounds, 0.01)) continue;
        const [x, y] = screenOf(i);
        const d = (x - mx) * (x - mx) + (y - my) * (y - my);
        if (d < bestD) {
          bestD = d;
          best = i;
        }
      }
      return best;
    }

    function angleDiff(a, b) {
      const delta = Math.abs(a - b) % 360;
      return Math.min(delta, 360 - delta);
    }

    function distM(a, b) {
      const north = (b[0] - a[0]) * METERS_PER_DEG;
      const east = (b[1] - a[1]) * METERS_PER_DEG * Math.cos(((a[0] + b[0]) * 0.5) * Math.PI / 180);
      return Math.hypot(east, north);
    }

    function recordedSpeed(bin) {
      if (bin[6] > 5 && Number.isFinite(bin[8])) return [bin[8], "free_flow_q90"];
      if (bin[6] > 3 && Number.isFinite(bin[7])) return [bin[7], "free_flow_max"];
      return [null, null];
    }

    function walkAhead(startI, bearing, distanceM) {
      const path = [startI];
      const dists = [0];
      const seen = new Set([startI]);
      let current = startI;
      let heading = bearing;
      let traveled = 0;
      while (traveled < distanceM) {
        let best = null;
        for (const [src, dst, dist] of DATA.links) {
          if (src !== current || seen.has(dst)) continue;
          const a = bins[src];
          const b = bins[dst];
          const east = (b[1] - a[1]) * METERS_PER_DEG * Math.cos(((a[0] + b[0]) * 0.5) * Math.PI / 180);
          const north = (b[0] - a[0]) * METERS_PER_DEG;
          const linkHeading = dist > 0 ? (Math.atan2(east, north) * 180 / Math.PI + 360) % 360 : heading;
          const err = angleDiff(heading, linkHeading);
          if (best === null || err < best.err || (err === best.err && dist < best.dist)) {
            best = {dst, dist, err, linkHeading};
          }
        }
        if (best === null) break;
        traveled += Math.max(best.dist, 0);
        path.push(best.dst);
        dists.push(traveled);
        seen.add(best.dst);
        current = best.dst;
        heading = bins[current][2];
      }
      return {path, dists};
    }

    function nodeAtDistance(path, dists, distanceM) {
      for (let i = 0; i < path.length; i++) {
        if (dists[i] + NODE_RADIUS_M >= distanceM) return path[i];
      }
      return path[path.length - 1];
    }

    function computeCruise(i) {
      const bin = bins[i];
      const vEgo = Math.max(0, Number(vEgoEl.value) || 0);
      const vCruise = Math.max(0, Number(vCruiseEl.value) || 0);
      const horizon = Math.max(vEgo, 1) * T_IDXS[T_IDXS.length - 1] + NODE_RADIUS_M;
      const walked = walkAhead(i, bin[2], horizon);
      const speeds = [];
      const sources = [];
      for (let k = 0; k < T_IDXS.length; k++) {
        const nodeI = nodeAtDistance(walked.path, walked.dists, vEgo * T_IDXS[k]);
        const node = bins[nodeI];
        let speed = vCruise;
        let source = "set_cruise";
        const kappa = Number.isFinite(node[9]) ? Math.abs(node[9]) : 0;
        if (dbCurvatureEl.checked && kappa > 1e-6) {
          const vCurve = Math.sqrt(2.25 / kappa);
          if (vCurve < speed) {
            speed = vCurve;
            source = "database_curvature";
          }
        }
        if (dbSpeedEl.checked) {
          const [recorded, recSource] = recordedSpeed(node);
          if (recorded !== null && recorded < speed && recorded < vCruise) {
            speed = recorded;
            source = recSource;
          }
        }
        if (osmSpeedEl.checked && node[10] != null) {
          const osmSpeed = node[10] + 3 / 3.6;
          if (osmSpeed < speed && osmSpeed < vCruise) {
            speed = osmSpeed;
            source = "osm";
          }
        }
        if (speedRecEl.checked && node[13] != null && node[13] < speed && node[13] < vCruise) {
          speed = node[13];
          source = "speed_rec";
        }
        speeds.push(speed);
        sources.push(source);
      }
      for (let k = speeds.length - 2; k >= 0; k--) {
        const dt = Math.max(1e-3, T_IDXS[k + 1] - T_IDXS[k]);
        speeds[k] = Math.min(speeds[k], speeds[k + 1] + 1.0 * dt);
      }
      for (let k = 0; k < speeds.length; k++) {
        const tLead = T_IDXS[k] + 1.0;
        let later = speeds[speeds.length - 1];
        for (let j = 0; j < T_IDXS.length; j++) {
          if (T_IDXS[j] >= tLead) {
            later = speeds[j];
            break;
          }
        }
        speeds[k] = Math.min(speeds[k], later, vCruise);
      }
      return {path: walked.path, speeds, sources, matched: bin[5]};
    }

    function showInfo(i) {
      if (i < 0) {
        infoEl.hidden = true;
        cruise = null;
        return;
      }
      const bin = bins[i];
      const outgoing = links.filter((link) => link[0] === i).length;
      const incoming = links.filter((link) => link[1] === i).length;
      cruise = computeCruise(i);
      const rows = cruise.speeds.map((speed, idx) =>
        "<tr><td>" + T_IDXS[idx].toFixed(2) + " s</td><td>" + speed.toFixed(1) +
        " m/s</td><td style='color:" + SOURCE_COLOR[cruise.sources[idx]] + "'>" +
        cruise.sources[idx] + "</td></tr>"
      ).join("");
      infoEl.hidden = false;
      infoEl.innerHTML =
        "<strong>Node " + bin[5] + "</strong><br>" +
        "lat " + bin[0].toFixed(6) + "<br>" +
        "lon " + bin[1].toFixed(6) + "<br>" +
        "altitude " + bin[4].toFixed(1) + " m<br>" +
        "bearing " + bin[2].toFixed(1) + "°<br>" +
        "samples " + bin[3] + "<br>" +
        "free-flow " + bin[6] + "<br>" +
        "osm limit " + (bin[11] == null ? "none" : (bin[10] == null ? "unlimited" : (bin[10] * 3.6).toFixed(0) + " km/h")) +
        (bin[11] ? " (" + bin[11] + (bin[12] ? ", " + bin[12] : "") + ")" : "") + "<br>" +
        "optimized " + (bin[13] == null ? "none" : (bin[13] * 3.6).toFixed(0) + " km/h") + "<br>" +
        "outgoing " + outgoing + "<br>" +
        "incoming " + incoming + "<br>" +
        "matched " + cruise.matched + ", path " + cruise.path.length + " nodes<br>" +
        "<table style='width:100%;margin-top:8px;border-collapse:collapse'>" + rows + "</table>";
    }

    canvas.addEventListener("mousedown", (ev) => {
      dragging = true;
      lastX = ev.clientX;
      lastY = ev.clientY;
      canvas.classList.add("dragging");
    });
    window.addEventListener("mouseup", () => {
      dragging = false;
      canvas.classList.remove("dragging");
    });
    window.addEventListener("mousemove", (ev) => {
      if (!dragging) return;
      originX += ev.clientX - lastX;
      originY += ev.clientY - lastY;
      lastX = ev.clientX;
      lastY = ev.clientY;
      draw();
    });
    canvas.addEventListener("wheel", (ev) => {
      ev.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      const my = ev.clientY - rect.top;
      const factor = ev.deltaY < 0 ? 1.15 : 1 / 1.15;
      const wx = (mx - originX) / scale;
      const wy = (my - originY) / scale;
      scale *= factor;
      originX = mx - wx * scale;
      originY = my - wy * scale;
      draw();
    }, { passive: false });
    canvas.addEventListener("click", (ev) => {
      const rect = canvas.getBoundingClientRect();
      selected = nearestBin(ev.clientX - rect.left, ev.clientY - rect.top);
      showInfo(selected);
      draw();
    });
    canvas.addEventListener("dblclick", () => {
      fitAll();
      draw();
    });
    showBins.addEventListener("change", draw);
    showLinks.addEventListener("change", draw);
    vEgoEl.addEventListener("change", () => { if (selected >= 0) showInfo(selected); draw(); });
    vCruiseEl.addEventListener("change", () => { if (selected >= 0) showInfo(selected); draw(); });
    dbSpeedEl.addEventListener("change", () => { if (selected >= 0) showInfo(selected); draw(); });
    dbCurvatureEl.addEventListener("change", () => { if (selected >= 0) showInfo(selected); draw(); });
    osmSpeedEl.addEventListener("change", () => { if (selected >= 0) showInfo(selected); draw(); });
    speedRecEl.addEventListener("change", () => { if (selected >= 0) showInfo(selected); draw(); });
    window.addEventListener("resize", resize);

    resize();
    fitStart();
    draw();
  </script>
</body>
</html>
"""


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--bins", type=Path, default=DEFAULT_BINS,
                      help="input bins SQLite database")
  parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                      help="output HTML map path")
  return parser.parse_args()


def load_map_data(path: Path) -> dict:
  conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
  try:
    bin_rows = list(conn.execute(
      """
      SELECT node_id, lat, lon, alt, bearing_deg, n_samples
      FROM nodes
      """
    ))
    free_rows = {
      int(node_id): (int(n), vmax, q90)
      for node_id, n, q90, vmax in conn.execute(
        "SELECT node_id, n, q90, max FROM node_stats WHERE signal='v_ego_free'"
      )
    }
    curve_rows = {
      int(node_id): q50
      for node_id, q50 in conn.execute(
        "SELECT node_id, q50 FROM node_stats WHERE signal='curvature'"
      )
    }
    link_rows = list(conn.execute(
      """
      SELECT from_node, to_node, distance_m
      FROM node_links
      """
    ))
    osm_rows = {}
    rec_rows = {}
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "node_osm" in tables:
      osm_rows = {
        int(node_id): (maxspeed_mps, source, highway)
        for node_id, maxspeed_mps, source, highway in conn.execute(
          "SELECT node_id, maxspeed_mps, source, highway FROM node_osm"
        )
      }
    if "node_speed_rec" in tables:
      for node_id, v_rec in conn.execute(
        "SELECT node_id, v_rec_mps FROM node_speed_rec WHERE pareto = 'same_time'"
      ):
        if v_rec is None:
          continue
        node_id = int(node_id)
        speed = float(v_rec)
        previous = rec_rows.get(node_id)
        if previous is None or speed < previous:
          rec_rows[node_id] = speed
  finally:
    conn.close()

  if not bin_rows:
    raise RuntimeError("node database contains no nodes")

  index = {}
  bins = []
  for node_id, lat, lon, alt, bearing, n_samples in bin_rows:
    index[int(node_id)] = len(bins)
    n_free, v_max, v_q90 = free_rows.get(int(node_id), (0, None, None))
    curvature = curve_rows.get(int(node_id))
    osm_speed, osm_source, osm_highway = osm_rows.get(int(node_id), (None, None, None))
    v_rec = rec_rows.get(int(node_id))
    bins.append([
      round(float(lat), 7),
      round(float(lon), 7),
      round(float(bearing), 2),
      int(n_samples),
      round(float(alt), 2),
      int(node_id),
      int(n_free),
      None if v_max is None else round(float(v_max), 3),
      None if v_q90 is None else round(float(v_q90), 3),
      None if curvature is None else round(abs(float(curvature)), 6),
      None if osm_speed is None else round(float(osm_speed), 3),
      osm_source,
      osm_highway,
      None if v_rec is None else round(float(v_rec), 3),
    ])

  links = []
  missing = 0
  for row in link_rows:
    src = index.get(int(row[0]))
    dst = index.get(int(row[1]))
    if src is None or dst is None:
      missing += 1
      continue
    links.append([src, dst, round(float(row[2]), 2)])
  if missing:
    raise RuntimeError(f"{missing} connections refer to missing nodes")

  # Start on the densest 0.01 deg cell so the first view shows local structure.
  densest = {}
  for lat, lon, *_ in bins:
    key = (round(lat, 2), round(lon, 2))
    densest[key] = densest.get(key, 0) + 1
  start_lat, start_lon = max(densest, key=densest.get)
  return {
    "bins": bins,
    "links": links,
    "tIdxs": [round(float(t), 4) for t in T_IDXS],
    "start": {"lat": start_lat, "lon": start_lon, "scale": 2_400_000},
  }


def main() -> int:
  args = parse_args()
  bins_path = args.bins.expanduser()
  out_path = args.out.expanduser()
  if not bins_path.is_file():
    print(f"bins database not found: {bins_path}", file=sys.stderr)
    return 1

  data = load_map_data(bins_path)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  html = HTML_TEMPLATE.replace("__DATA__", json.dumps(data, separators=(",", ":")))
  out_path.write_text(html, encoding="utf-8")
  print(f"wrote {out_path}")
  rec_count = sum(1 for row in data["bins"] if row[13] is not None)
  print(f"nodes={len(data['bins'])} links={len(data['links'])} optimized={rec_count}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
