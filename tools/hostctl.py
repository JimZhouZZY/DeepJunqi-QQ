"""Shared helpers for the host tools: read host.json, start/stop the decision server, admin control.

Every tool in this folder reads one host configuration (see examples/host.example.json). Pass it with
--host-config or set DEEPJUNQI_QQ_HOST; by default ./host.json in the current directory is used.
Paths inside host.json are relative to the folder that holds it.
"""
import datetime as dt
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

_WINDOWS = os.name == "nt"
_NO_WINDOW = 0x08000000 if _WINDOWS else 0
# DETACHED_PROCESS | NEW_PROCESS_GROUP | NO_WINDOW, and leave the caller's job object so a server started
# from a short-lived scheduled task keeps running after the task ends.
_DETACHED = 0x00000008 | 0x00000200 | 0x08000000 if _WINDOWS else 0
_BREAKAWAY = 0x01000000 if _WINDOWS else 0


class Host:
  def __init__(self, path=None):
    path = Path(path or os.environ.get("DEEPJUNQI_QQ_HOST") or "host.json").resolve()
    self.path = path
    self.dir = path.parent
    self.data = json.loads(path.read_text(encoding="utf-8"))
    server = self.data.get("server", {})
    self.listen = server.get("listen", "127.0.0.1")
    self.port = int(server.get("port", 18768))
    self.device = server.get("device", "auto")
    self.search = bool(server.get("search", True))
    self.python = server.get("python") or sys.executable
    self.config = self.file(server.get("config", "remote-server.json"))
    self.keys = self.file(server.get("keys", "keys"))
    self.admin_key = self.keys / "admin.key"
    self.logs = self.file(self.data.get("logs", "logs"))
    self.logs.mkdir(parents=True, exist_ok=True)
    self.lock_file = self.logs / "deploy.lock"
    self.verify_port = int(self.data.get("verify_port", self.port + 3))
    dashboard = self.data.get("dashboard", {})
    self.dashboard_port = int(dashboard.get("port", self.port + 1))
    self.viewer_port = int(dashboard.get("viewer_port", self.port + 2))
    self.viewer_address = dashboard.get("viewer_address")
    self.clients = self.data.get("clients", {})
    self.models = self.data.get("models", {})

  def file(self, value):
    path = Path(os.path.expandvars(os.path.expanduser(str(value))))
    return path if path.is_absolute() else (self.dir / path).resolve()

  @property
  def url(self):
    return f"http://{self.listen}:{self.port}"

  # -- logging and locking -------------------------------------------------------------------------

  def log(self, name, message):
    line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {message}"
    with (self.logs / name).open("a", encoding="utf-8") as handle:
      handle.write(line + "\n")
    print(line, flush=True)

  def lock(self, owner):
    self.lock_file.write_text(f"{owner} {time.time():.0f}", encoding="utf-8")

  def unlock(self):
    self.lock_file.unlink(missing_ok=True)

  def locked(self, max_age=1800):
    """A deploy or model switch is replacing the server right now; the watchdog must not interfere."""
    try:
      return time.time() - self.lock_file.stat().st_mtime < max_age
    except OSError:
      return False

  # -- the decision server -------------------------------------------------------------------------

  def listening(self, address=None, port=None, timeout=3.0):
    try:
      with socket.create_connection((address or self.listen, port or self.port), timeout=timeout):
        return True
    except OSError:
      return False

  def listener_pid(self, port=None):
    port = port or self.port
    if _WINDOWS:
      command = ["powershell", "-NoProfile", "-Command",
                 f"(Get-NetTCPConnection -LocalPort {port} -State Listen -ErrorAction SilentlyContinue "
                 "| Select-Object -First 1).OwningProcess"]
    else:
      command = ["sh", "-c", f"lsof -t -iTCP:{port} -sTCP:LISTEN | head -n 1"]
    out = subprocess.run(command, capture_output=True, text=True, timeout=60, creationflags=_NO_WINDOW).stdout.strip()
    return int(out) if out.isdigit() else None

  def stop_pid(self, pid):
    if _WINDOWS:
      subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True, timeout=60, creationflags=_NO_WINDOW)
    else:
      subprocess.run(["kill", str(pid)], capture_output=True, timeout=60)

  def start_server(self, config=None, listen=None, port=None, tag="server"):
    """Start the decision server detached, with its output in logs/<tag>-<port>-{out,err}.txt."""
    port = port or self.port
    out = (self.logs / f"{tag}-{port}-out.txt").open("ab")
    err = (self.logs / f"{tag}-{port}-err.txt").open("ab")
    args = [self.python, "-u", "-X", "utf8", "-m", "deepjunqi_qq.remote", "serve",
            "--listen", listen or self.listen, "--port", str(port), "--config", str(config or self.config),
            "--keys", str(self.keys), "--device", self.device]
    if self.search:
      args.append("--search")
    kwargs = dict(cwd=self.dir, stdin=subprocess.DEVNULL, stdout=out, stderr=err)
    if not _WINDOWS:
      return subprocess.Popen(args, start_new_session=True, **kwargs)
    try:
      return subprocess.Popen(args, creationflags=_DETACHED | _BREAKAWAY, **kwargs)
    except OSError:
      return subprocess.Popen(args, creationflags=_DETACHED, **kwargs)

  def restart_server(self):
    old = self.listener_pid()
    if old:
      self.stop_pid(old)
      time.sleep(2)
    self.start_server()
    for _ in range(36):
      time.sleep(5)
      if self.listening() and self.members() is not None:
        return True
    return False

  def verify_loads(self, config):
    """Boot a throw-away server on a spare local port with the candidate config; it must start listening."""
    trial = self.config.with_name(self.config.stem + ".verify.json")
    trial.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    if self.listening("127.0.0.1", self.verify_port, 1.0):
      raise RuntimeError(f"port {self.verify_port} is already in use")
    process = self.start_server(trial, "127.0.0.1", self.verify_port, tag="verify")
    try:
      for _ in range(60):
        time.sleep(3)
        if process.poll() is not None:
          return False
        if self.listening("127.0.0.1", self.verify_port, 1.0):
          return True
      return False
    finally:
      if process.poll() is None:
        self.stop_pid(process.pid)
      trial.unlink(missing_ok=True)

  # -- admin control -------------------------------------------------------------------------------

  def control(self, *args, timeout=30):
    """Run one admin control op; returns the decoded reply or None when the server cannot be reached."""
    done = subprocess.run(
      [self.python, "-X", "utf8", "-m", "deepjunqi_qq.remote", "control", "--url", self.url,
       "--key-file", str(self.admin_key), *args],
      cwd=self.dir, capture_output=True, timeout=timeout, creationflags=_NO_WINDOW)
    try:
      return json.loads(done.stdout.decode("utf-8", "replace"))
    except ValueError:
      return None

  def members(self):
    reply = self.control("status")
    return reply.get("members") if reply and reply.get("ok") else None

  def wait_for_gap(self, logname, max_wait, polls=3, interval=5.0):
    """Wait until no bot is in a match and no command is pending. Ready must already be held."""
    quiet, deadline = 0, time.time() + max_wait
    while time.time() < deadline:
      state = self.members()
      ok = bool(state) and all(
        m["connected"] and m["phase"] not in ("match", "result") and m["pending"] is None and m["ready_held"]
        for m in state.values())
      quiet = quiet + 1 if ok else 0
      if quiet >= polls:
        self.log(logname, "gap confirmed: " + " ".join(f"{k}:{v['phase']}" for k, v in state.items()))
        return True
      time.sleep(interval)
    return False

  def release_ready(self):
    for _ in range(12):
      if self.members() is not None:
        break
      time.sleep(5)
    self.control("--member", "all", "allow-ready")

  # -- client machines -----------------------------------------------------------------------------

  def ssh(self, member, command, timeout=90):
    """Run a command on a client machine over SSH (clients.<member>.ssh / .key in host.json)."""
    client = self.clients[member]
    args = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
    if client.get("key"):
      args += ["-i", str(self.file(client["key"])), "-o", "IdentitiesOnly=yes"]
    if client.get("known_hosts"):
      args += ["-o", f"UserKnownHostsFile={self.file(client['known_hosts'])}"]
    done = subprocess.run(args + [client["ssh"], command], capture_output=True, timeout=timeout,
                          creationflags=_NO_WINDOW)
    return (done.stdout + done.stderr).decode("utf-8", "replace").replace("\r", "")

  def scp(self, member, local, remote, timeout=300):
    client = self.clients[member]
    args = ["scp", "-q", "-o", "BatchMode=yes"]
    if client.get("key"):
      args += ["-i", str(self.file(client["key"])), "-o", "IdentitiesOnly=yes"]
    if client.get("known_hosts"):
      args += ["-o", f"UserKnownHostsFile={self.file(client['known_hosts'])}"]
    subprocess.run(args + [str(local), f"{client['ssh']}:{remote}"], check=True, timeout=timeout,
                   creationflags=_NO_WINDOW)


def host_from_argv(argv=None):
  """Pop --host-config PATH from argv (if present) and return the Host."""
  argv = sys.argv if argv is None else argv
  path = None
  if "--host-config" in argv:
    at = argv.index("--host-config")
    path = argv[at + 1]
    del argv[at:at + 2]
  return Host(path)
