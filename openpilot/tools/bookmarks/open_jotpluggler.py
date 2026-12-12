#!/usr/bin/env python3
"""Open a bookmark window in jotpluggler.

Links look like:
  jotpluggler://<dongle>/<log id>/<begin>:<end>/<logMonoTime ns>/<before s>/<after s>

  python openpilot/tools/bookmarks/open_jotpluggler.py --install
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlparse

REPO = Path(__file__).resolve().parents[3]
JOTPLUGGLER = REPO / "openpilot" / "tools" / "jotpluggler" / "jotpluggler"
LAYOUT = REPO / "openpilot" / "tools" / "jotpluggler" / "layouts" / "tuning.json"
DESKTOP_NAME = "jotpluggler-bookmark.desktop"
ROUTE = re.compile(r"^[a-z0-9]{16}/.{20}/\d+:\d+$")


def install() -> None:
  desktop_dir = Path.home() / ".local" / "share" / "applications"
  desktop_dir.mkdir(parents=True, exist_ok=True)
  script = Path(__file__).resolve()
  desktop = desktop_dir / DESKTOP_NAME
  desktop.write_text(
    "\n".join([
      "[Desktop Entry]",
      "Type=Application",
      "Name=Jotpluggler bookmark",
      f"Exec={script} %u",
      "MimeType=x-scheme-handler/jotpluggler;",
      "NoDisplay=true",
      "Terminal=false",
      "",
    ])
  )
  desktop.chmod(0o755)
  script.chmod(0o755)
  subprocess.run(["update-desktop-database", str(desktop_dir)], check=False)
  subprocess.run(
    ["xdg-mime", "default", DESKTOP_NAME, "x-scheme-handler/jotpluggler"],
    check=False,
  )


def _command(url: str) -> list[str]:
  parsed = urlparse(url)
  if parsed.scheme != "jotpluggler":
    raise SystemExit(f"Not a jotpluggler link: {url}")
  parts = unquote(parsed.netloc + parsed.path).strip("/").split("/")
  if len(parts) != 6:
    raise SystemExit(f"Expected dongle/log/begin:end/mono/before/after, got {url}")
  dongle, log_id, window, mono, before, after = parts
  route = f"{dongle}/{log_id}/{window}"
  if not ROUTE.fullmatch(route) or not mono.isdigit() or not before.isdigit() or not after.isdigit():
    raise SystemExit(f"Bad jotpluggler link: {url}")
  command = [str(JOTPLUGGLER), route, "--focus", mono, "--focus-before", before, "--focus-after", after]
  if LAYOUT.is_file():
    command += ["--layout", "tuning"]
  return command


def open_url(url: str) -> None:
  if not JOTPLUGGLER.is_file():
    raise SystemExit(f"jotpluggler is not built: {JOTPLUGGLER}")
  env = os.environ.copy()
  venv_bin = REPO / ".venv" / "bin"
  if venv_bin.is_dir():
    env["PATH"] = str(venv_bin) + os.pathsep + env.get("PATH", "")
  os.chdir(REPO)
  os.execve(JOTPLUGGLER, _command(url), env)


def main() -> None:
  if len(sys.argv) == 2 and sys.argv[1] == "--install":
    install()
    return
  if len(sys.argv) != 2:
    raise SystemExit("usage: open_jotpluggler.py [--install | jotpluggler://...]")
  open_url(sys.argv[1])


if __name__ == "__main__":
  main()
