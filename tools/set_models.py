"""Switch the decision server to other weight files between matches.

Usage: python tools/set_models.py [--host-config host.json] [--weights PATH] [--belief PATH] [--max-wait SECONDS]

Paths are written into the server config as given; relative paths are resolved from the config's folder.
The new config is first load-checked on a spare port. Then ready is held, the tool waits for a gap
between matches, swaps the config and restarts the server. If the new server does not come up, the old
config is restored. Everything is logged to logs/model-updates.log.
"""
import argparse
import json
import shutil
import sys
import time

from hostctl import host_from_argv

LOG = "model-updates.log"


def switch(h, changes, max_wait, label=None):
  """Apply {inference key: value} to the server config between matches. Returns a process exit code."""
  config = json.loads(h.config.read_text(encoding="utf-8"))
  new = json.loads(json.dumps(config))
  new.setdefault("inference", {}).update(changes)
  label = label or " ".join(f"{key}={value}" for key, value in changes.items())
  if new == config:
    h.log(LOG, f"already deployed ({label})")
    return 0
  if not h.verify_loads(new):
    h.log(LOG, f"load check failed ({label}); nothing changed")
    return 1
  h.log(LOG, f"load check passed ({label}); waiting for a gap between matches")
  if h.members() is None:
    h.log(LOG, "decision server unreachable; nothing changed")
    return 1
  h.control("--member", "all", "hold-ready")
  try:
    if not h.wait_for_gap(LOG, max_wait):
      h.log(LOG, "no gap between matches within the wait limit; nothing changed")
      return 1
    h.lock("set_models")
    backup = h.config.with_name(f"{h.config.name}.before-{time.strftime('%Y%m%d-%H%M%S')}")
    shutil.copy2(h.config, backup)
    h.config.write_text(json.dumps(new, ensure_ascii=False, indent=2), encoding="utf-8")
    if h.restart_server():
      h.log(LOG, f"SWITCHED to {label} (server pid {h.listener_pid()})")
      return 0
    shutil.copy2(backup, h.config)
    ok = h.restart_server()
    h.log(LOG, f"ROLLBACK: new server did not come up; old config restored, server up={ok}")
    return 1
  finally:
    h.unlock()
    h.release_ready()


def main():
  h = host_from_argv()
  parser = argparse.ArgumentParser()
  parser.add_argument("--weights")
  parser.add_argument("--belief")
  parser.add_argument("--max-wait", type=float, default=10800)
  args = parser.parse_args()
  changes = {}
  for key, value in (("weights", args.weights), ("belief_weights", args.belief)):
    if value:
      path = h.config.parent / value
      if not path.is_file():
        h.log(LOG, f"{value} not found; nothing changed")
        return 1
      changes[key] = value
  if not changes:
    parser.error("give --weights and/or --belief")
  try:
    return switch(h, changes, args.max_wait)
  except Exception as exc:
    h.log(LOG, f"update failed: {exc!r}")
    return 1


if __name__ == "__main__":
  sys.exit(main())
