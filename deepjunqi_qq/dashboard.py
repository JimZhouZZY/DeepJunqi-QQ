"""Loopback web console for the authenticated DeepJunqi host controller."""

import argparse
import json
import threading
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .remote_transport import RemoteClient


class Dashboard(BaseHTTPRequestHandler):
  def reply(self, status, data, content_type="application/json"):
    body = data if isinstance(data, bytes) else json.dumps(data).encode()
    self.send_response(status)
    self.send_header("Content-Type", content_type + "; charset=utf-8")
    self.send_header("Content-Length", str(len(body)))
    self.send_header("Cache-Control", "no-store")
    self.send_header("X-Frame-Options", "DENY")
    self.send_header("X-Content-Type-Options", "nosniff")
    self.end_headers()
    self.wfile.write(body)

  def local_host(self):
    return self.headers.get("Host") in {
      f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"
    }

  def control(self, request):
    try:
      answer = self.server.client.control(request)
      if request.get("op") == "live" and answer.get("detail") == "Unknown admin operation":
        answer = self.server.client.control({"op": "status"})
    except (OSError, ValueError, RuntimeError) as exc:
      self.reply(503, {"ok": False, "detail": str(exc)})
      return
    self.reply(200 if answer.get("ok") else 400, answer)

  def do_GET(self):
    viewer = self.server.viewer
    host = f"{self.server.server_address[0]}:{self.server.server_port}"
    if not (self.headers.get("Host") == host if viewer else self.local_host()):
      self.reply(403, {"ok": False})
    elif self.path == "/":
      self.reply(200, self.server.page, "text/html")
    elif self.path == "/board.js":
      self.reply(200, self.server.script, "application/javascript")
    elif self.path in ("/api/status", "/api/geometry"):
      self.control({"op": "live" if self.path == "/api/status" else "geometry"})
    elif not viewer and self.path == "/api/invite":
      self.reply(200, {"url": self.server.invite})
    else:
      self.reply(404, {"ok": False})

  def do_POST(self):
    if (self.server.viewer or not self.local_host() or self.headers.get("Origin") != "http://" + self.headers["Host"]
        or self.headers.get_content_type() != "application/json"):
      self.reply(403, {"ok": False})
      return
    if self.path != "/api/control":
      self.reply(404, {"ok": False})
      return
    try:
      size = int(self.headers.get("Content-Length", "0"))
      if not 0 < size <= 4096:
        raise ValueError("Invalid request size")
      request = json.loads(self.rfile.read(size))
      if not isinstance(request, dict) or request.get("member") not in ("a", "b", "all"):
        raise ValueError("Select a target")
    except (ValueError, UnicodeError) as exc:
      self.reply(400, {"ok": False, "detail": str(exc)})
      return
    self.control(request)

  def log_request(self, code="-", size="-"):
    if self.command != "GET" or code != 200:
      super().log_request(code, size)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--url", required=True)
  parser.add_argument("--key-file", type=Path, required=True)
  parser.add_argument("--port", type=int, default=18769)
  parser.add_argument("--viewer-address")
  parser.add_argument("--viewer-port", type=int, default=18770)
  args = parser.parse_args()
  with ExitStack() as stack:
    def listen(address, port, viewer):
      server = stack.enter_context(ThreadingHTTPServer((address, port), Dashboard))
      server.client = RemoteClient(args.url, args.key_file, member="admin")
      server.page = Path(__file__).with_name("dashboard.html").read_bytes()
      server.script = Path(__file__).with_name("board.js").read_bytes()
      server.viewer = viewer
      return server
    server = listen("127.0.0.1", args.port, False)
    server.invite = None
    if args.viewer_address:
      guest = listen(args.viewer_address, args.viewer_port, True)
      server.invite = f"http://{args.viewer_address}:{guest.server_port}/"
      threading.Thread(target=guest.serve_forever, daemon=True).start()
      stack.callback(guest.shutdown)
    server.serve_forever()


if __name__ == "__main__":
  main()
