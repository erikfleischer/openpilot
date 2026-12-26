#!/usr/bin/env python3
"""Update the autospeed databases and deploy the node database to the comma.

The script reads ~/.comma/autospeed/config.json unless --config is given.
Required config keys:
  - routes: local directory of route segments
  - comma_ip: LAN address of the comma

Optional config keys:
  - comma_user: SSH user, default comma
  - comma_routes: remote rlog directory, default /data/media/0/realdata
  - comma_db: remote node database path, default /data/autospeed/autospeed_bins.sqlite
  - optimize_routes: route ids for the offline speed optimization
  - optimize_route: single route id, used when optimize_routes is absent

By default the script pulls new rlogs from the comma, updates the local
sample database, rebuilds the node database, attaches OSM speed limits,
writes speed recommendations for the configured routes, and copies that
node database to the comma. Later routes overwrite recommendations already
stored on the same node. The running planner keeps the previously loaded
nodes until the next start.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

from openpilot.selfdrive.controls.lib.autospeed import AUTOSPEED_DIR, DEFAULT_BINS  # noqa: E402
from openpilot.tools.autospeed.optimize_route_speed import (  # noqa: E402
  config_optimize_routes, normalize_route_id,
)

DEFAULT_CONFIG = AUTOSPEED_DIR / "config.json"
DEFAULT_DB = AUTOSPEED_DIR / "autospeed.sqlite"
DEFAULT_COMMA_USER = "comma"
DEFAULT_COMMA_ROUTES = "/data/media/0/realdata"
DEFAULT_COMMA_DB = "/data/autospeed/autospeed_bins.sqlite"
TOOLS_DIR = Path(__file__).resolve().parent
RLOG_NAMES = ("rlog.zst", "rlog.bz2", "rlog")
NODE_TABLES = {"nodes", "node_stats", "node_links"}


def load_config(path: Path) -> dict:
  if not path.is_file():
    raise FileNotFoundError(f"config file not found: {path}")
  with path.open() as f:
    data = json.load(f)
  if not isinstance(data, dict):
    raise ValueError(f"config file must contain a JSON object: {path}")
  return data


def require_config(config: dict, key: str, path: Path) -> str:
  value = config.get(key)
  if value is None or str(value).strip() == "":
    raise KeyError(f"config is missing '{key}': {path}")
  return str(value).strip()


def run(cmd: list[str], *, label: str | None = None, **kwargs) -> None:
  print("+", label if label is not None else " ".join(cmd), flush=True)
  subprocess.run(cmd, check=True, **kwargs)


def ssh_base(user: str, ip: str) -> list[str]:
  return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", f"{user}@{ip}"]


def comma_target(user: str, ip: str, remote_path: str) -> str:
  return f"{user}@{ip}:{remote_path}"


def pull_rlogs(user: str, ip: str, remote_routes: str, local_routes: Path) -> None:
  if shutil.which("rsync") is None:
    raise FileNotFoundError("rsync is required to pull rlogs from the comma")
  local_routes.mkdir(parents=True, exist_ok=True)
  print(f"pulling rlogs from {user}@{ip}:{remote_routes} to {local_routes}", flush=True)
  run([
    "rsync", "-a", "--ignore-existing",
    "--include", "*/",
    "--include", "rlog.zst",
    "--include", "rlog.bz2",
    "--include", "rlog",
    "--exclude", "*",
    f"{user}@{ip}:{remote_routes.rstrip('/')}/",
    f"{local_routes}/",
  ])


def update_sample_db(routes: Path, db_path: Path) -> None:
  run([
    sys.executable, str(TOOLS_DIR / "build_autospeed_db.py"),
    "--routes", str(routes),
    "--db", str(db_path),
  ])


def update_bins_db(db_path: Path, bins_path: Path) -> None:
  run([
    sys.executable, str(TOOLS_DIR / "bin_autospeed_db.py"),
    "--db", str(db_path),
    "--bins", str(bins_path),
  ])


def enrich_osm(bins_path: Path) -> None:
  run([
    sys.executable, str(TOOLS_DIR / "enrich_autospeed_osm.py"),
    "--bins", str(bins_path),
  ])


def optimize_routes(sample_db: Path, bins_path: Path, routes: list[str], config_path: Path) -> None:
  cmd = [
    sys.executable, str(TOOLS_DIR / "optimize_route_speed.py"),
    "--config", str(config_path),
    "--db", str(sample_db),
    "--bins", str(bins_path),
  ]
  for route in routes:
    cmd.extend(["--route", route])
  run(cmd)


def local_node_count(bins_path: Path) -> int:
  conn = sqlite3.connect(f"file:{bins_path}?mode=ro", uri=True)
  try:
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    missing = NODE_TABLES - tables
    if missing:
      raise RuntimeError(f"{bins_path} is missing tables: {', '.join(sorted(missing))}")
    return int(conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0])
  finally:
    conn.close()


def deploy_bins(user: str, ip: str, bins_path: Path, remote_db: str) -> None:
  if not bins_path.is_file():
    raise FileNotFoundError(f"node database not found: {bins_path}")
  nodes = local_node_count(bins_path)
  size = bins_path.stat().st_size
  remote_dir = str(Path(remote_db).parent)
  remote_tmp = remote_db + ".tmp"
  print(f"deploying {bins_path} ({size} bytes, {nodes} nodes) to {user}@{ip}:{remote_db}", flush=True)

  run(ssh_base(user, ip) + [f"mkdir -p {remote_dir}"])
  run([
    "rsync", "-a", "--inplace",
    str(bins_path),
    comma_target(user, ip, remote_tmp),
  ])
  remote_script = f"""
import os, sqlite3
path = {remote_tmp!r}
final = {remote_db!r}
size = os.path.getsize(path)
conn = sqlite3.connect(f"file:{{path}}?mode=ro", uri=True)
tables = {{row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}}
needed = {{"nodes", "node_stats", "node_links"}}
missing = needed - tables
if missing:
    raise SystemExit(f"remote temp database missing tables: {{sorted(missing)}}")
nodes = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
conn.close()
os.replace(path, final)
for suffix in ("-wal", "-shm"):
    extra = final + suffix
    if os.path.exists(extra):
        os.remove(extra)
print(f"deployed {{final}} size={{size}} nodes={{nodes}}")
"""
  run(
    ssh_base(user, ip) + ["python3", "-"],
    label=f"ssh {user}@{ip}  verify and install {remote_db}",
    input=remote_script,
    text=True,
  )
  if nodes <= 0:
    raise RuntimeError("deployed node database has no nodes")


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                      help="JSON config with routes and comma_ip")
  parser.add_argument("--routes", type=Path, default=None,
                      help="local directory of route segments")
  parser.add_argument("--db", type=Path, default=DEFAULT_DB,
                      help="local sample SQLite database")
  parser.add_argument("--bins", type=Path, default=DEFAULT_BINS,
                      help="local node SQLite database")
  parser.add_argument("--skip-pull", action="store_true",
                      help="do not copy new rlogs from the comma")
  parser.add_argument("--skip-build", action="store_true",
                      help="do not update the local sample database")
  parser.add_argument("--skip-bin", action="store_true",
                      help="do not rebuild the local node database")
  parser.add_argument("--skip-osm", action="store_true",
                      help="do not attach OSM speed limits to the node database")
  parser.add_argument("--optimize-route", action="append", default=None,
                      help="route id to optimize; repeat to optimize several routes. Default is optimize_routes from the config")
  parser.add_argument("--skip-optimize", action="store_true",
                      help="do not write optimizer speed recommendations")
  parser.add_argument("--skip-deploy", action="store_true",
                      help="do not copy the node database to the comma")
  return parser.parse_args()


def main() -> int:
  args = parse_args()
  config_path = args.config.expanduser()
  try:
    config = load_config(config_path)
    routes = args.routes.expanduser() if args.routes is not None else Path(require_config(config, "routes", config_path)).expanduser()
    comma_ip = require_config(config, "comma_ip", config_path)
  except (FileNotFoundError, KeyError, ValueError, json.JSONDecodeError) as exc:
    print(exc, file=sys.stderr)
    return 1

  comma_user = str(config.get("comma_user") or DEFAULT_COMMA_USER)
  comma_routes = str(config.get("comma_routes") or DEFAULT_COMMA_ROUTES)
  comma_db = str(config.get("comma_db") or DEFAULT_COMMA_DB)
  db_path = args.db.expanduser()
  bins_path = args.bins.expanduser()

  try:
    if not args.skip_pull:
      pull_rlogs(comma_user, comma_ip, comma_routes, routes)
    if not routes.is_dir():
      raise FileNotFoundError(f"routes directory not found: {routes}")
    if not args.skip_build:
      update_sample_db(routes, db_path)
    if not args.skip_bin:
      update_bins_db(db_path, bins_path)
    if not args.skip_osm:
      enrich_osm(bins_path)
    if not args.skip_optimize:
      if args.optimize_route:
        routes_to_optimize = [normalize_route_id(route) for route in args.optimize_route]
        routes_to_optimize = [route for route in routes_to_optimize if route]
      else:
        routes_to_optimize = config_optimize_routes(config_path)
      if not routes_to_optimize:
        raise KeyError(f"config is missing 'optimize_routes': {config_path}")
      optimize_routes(db_path, bins_path, routes_to_optimize, config_path)
    if not args.skip_deploy:
      deploy_bins(comma_user, comma_ip, bins_path, comma_db)
  except (FileNotFoundError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
    print(exc, file=sys.stderr)
    return 1
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
