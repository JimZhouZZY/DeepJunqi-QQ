"""Restart the decision server between matches, for example after updating the package.

Usage: python tools/restart_server_between_matches.py [--host-config host.json] [--max-wait SECONDS]
Holds ready, waits until no bot is in a match and no command is pending, restarts, then allows ready.
"""
import argparse
import sys

from hostctl import host_from_argv

LOG = "host-restarts.log"


def main():
  h = host_from_argv()
  parser = argparse.ArgumentParser()
  parser.add_argument("--max-wait", type=float, default=10800)
  args = parser.parse_args()
  if h.members() is None:
    h.log(LOG, "decision server unreachable; nothing done")
    return 1
  h.control("--member", "all", "hold-ready")
  try:
    if not h.wait_for_gap(LOG, args.max_wait):
      h.log(LOG, "no gap between matches within the wait limit; nothing done")
      return 1
    h.lock("restart_server")
    ok = h.restart_server()
    h.log(LOG, f"SERVER RESTARTED up={ok} pid={h.listener_pid()}")
    return 0 if ok else 1
  finally:
    h.unlock()
    h.release_ready()


if __name__ == "__main__":
  sys.exit(main())
