"""Update deepjunqi_qq modules on the client machines between matches.

Usage: python tools/deploy_client_between_matches.py [--host-config host.json] remote_client formation ...

Each name is a module of the local deepjunqi_qq package. The files are first copied to every client as
<name>.py.next next to the installed module (clients.<member>.package_dir). Then ready is held, the tool
waits for a gap between matches, stops the client (its scheduled task, clients.<member>.task), keeps the old
file as <name>.py.<timestamp>, moves the new one in, starts the client again and allows ready.
Windows clients only: the commands use cmd.exe and schtasks.
"""
import argparse
import sys
import time
from pathlib import Path

from hostctl import host_from_argv

LOG = "client-deploys.log"
PACKAGE = Path(__file__).resolve().parents[1] / "deepjunqi_qq"


def main():
  h = host_from_argv()
  parser = argparse.ArgumentParser()
  parser.add_argument("modules", nargs="+")
  parser.add_argument("--max-wait", type=float, default=10800)
  args = parser.parse_args()
  files = [PACKAGE / f"{name}.py" for name in args.modules]
  missing = [str(path) for path in files if not path.is_file()]
  if missing:
    parser.error(f"not in the package: {missing}")
  stamp = time.strftime("%Y%m%d-%H%M%S")
  for member, client in h.clients.items():
    for path in files:
      h.scp(member, path, f"{client['package_dir']}/{path.name}.next".replace("\\", "/"))
    h.log(LOG, f"{member}: staged {' '.join(args.modules)}")
  h.control("--member", "all", "hold-ready")
  try:
    if not h.wait_for_gap(LOG, args.max_wait):
      h.log(LOG, "no gap between matches within the wait limit; staged files left in place, nothing swapped")
      return 1
    for member, client in h.clients.items():
      task = client.get("task", "DeepJunqiRemoteClient")
      swap = " & ".join(
        f"copy /y {name}.py {name}.py.{stamp} >nul & move /y {name}.py.next {name}.py >nul" for name in args.modules)
      out = h.ssh(member, (
        f"schtasks /end /tn {task} >nul 2>&1 & "
        "wmic process where \"name='python.exe' and commandline like '%deepjunqi_qq.remote client%'\" "
        "call terminate >nul 2>&1 & "
        f"cd /d \"{client['package_dir']}\" && ({swap}) & schtasks /run /tn {task}"), timeout=120)
      h.log(LOG, f"{member}: swapped and restarted ({out.strip()[:120]})")
    for _ in range(24):
      time.sleep(5)
      state = h.members() or {}
      if state and all(m["connected"] for m in state.values()):
        break
    h.log(LOG, "CLIENT DEPLOY DONE: " + " ".join(f"{k}:{int(v['connected'])}" for k, v in (h.members() or {}).items()))
    return 0
  finally:
    h.release_ready()


if __name__ == "__main__":
  sys.exit(main())
