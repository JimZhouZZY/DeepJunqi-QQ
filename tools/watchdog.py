"""Keep the decision server and the console (dashboard) alive.

Run it every few minutes from a scheduler (Windows Task Scheduler, cron). It acts only when something is
down: a server that is not listening, or that holds the port but stops answering, is restarted (it serves
nobody in that state, so this interrupts no match); a console whose local page or LAN viewer page stops
answering is restarted. Actions go to logs/watchdog.log.

Usage: python tools/watchdog.py [--host-config host.json]
"""
import subprocess
import sys
import time
import urllib.request

from hostctl import _DETACHED, _WINDOWS, host_from_argv

LOG = "watchdog.log"


def answers(url):
  try:
    with urllib.request.urlopen(url, timeout=6) as reply:
      return reply.status == 200
  except OSError:
    return False


def check_server(h):
  if h.locked():
    return
  if h.listening() or (time.sleep(10) or h.listening()):
    return
  if h.locked():
    return
  pid = h.listener_pid()
  if pid is not None:
    for _ in range(3):
      time.sleep(10)
      if h.listening(timeout=6.0) or h.locked():
        return
    h.log(LOG, f"decision server pid {pid} holds port {h.port} but has not answered for 40s; restarting it")
    h.stop_pid(pid)
    time.sleep(3)
  else:
    h.log(LOG, f"decision server is not listening on {h.port}; starting it")
  h.start_server()
  for _ in range(36):
    time.sleep(5)
    if h.listening():
      h.log(LOG, f"decision server is back (pid {h.listener_pid()})")
      return
  h.log(LOG, "decision server did NOT come back within 3 minutes")


def check_dashboard(h):
  if h.data.get("dashboard") is None:
    return
  viewer = h.viewer_address
  local_url = f"http://127.0.0.1:{h.dashboard_port}/"
  viewer_url = f"http://{viewer}:{h.viewer_port}/" if viewer else None
  if answers(local_url) and (not viewer_url or answers(viewer_url)):
    return
  time.sleep(8)
  if answers(local_url) and (not viewer_url or answers(viewer_url)):
    return
  h.log(LOG, "console down; restarting the dashboard")
  for port in (h.dashboard_port, h.viewer_port):
    pid = h.listener_pid(port)
    if pid:
      h.stop_pid(pid)
  args = [h.python, "-m", "deepjunqi_qq.dashboard", "--url", h.url, "--key-file", str(h.admin_key),
          "--port", str(h.dashboard_port), "--viewer-port", str(h.viewer_port)]
  if viewer:
    args += ["--viewer-address", viewer]
  out = (h.logs / "dashboard-out.txt").open("ab")
  kwargs = dict(cwd=h.dir, stdin=subprocess.DEVNULL, stdout=out, stderr=out)
  if _WINDOWS:
    subprocess.Popen(args, creationflags=_DETACHED, **kwargs)
  else:
    subprocess.Popen(args, start_new_session=True, **kwargs)
  time.sleep(6)
  h.log(LOG, f"console restarted: local={answers(local_url)} viewer={answers(viewer_url) if viewer_url else 'n/a'}")


def main():
  h = host_from_argv()
  try:
    check_server(h)
    check_dashboard(h)
  except Exception as exc:  # a scheduled task must never die silently
    h.log(LOG, f"watchdog error: {exc!r}")
    return 1
  return 0


if __name__ == "__main__":
  sys.exit(main())
