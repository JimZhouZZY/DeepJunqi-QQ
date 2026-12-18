"""Authenticated HTTP transport for the host and two remote game clients."""

import http.client
import re
import secrets
import socket
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .coordination import (
  _NONCE,
  _NONCE_LIMIT,
  _SIGNATURE,
  _SKEW,
  _TIMEOUT,
  _endpoint,
  _parse,
  _payload,
  _private_address,
  _read_key,
  _sign,
  _signed,
)

_SYNC = "/v1/sync"
_CONTROL = "/v1/control"
_HEALTH = "/health"
_READY = b'{"ready":true,"service":"deepjunqi-remote-v1"}'
_MEMBER = "X-DeepJunqi-Member"
_ROLES = {_SYNC: frozenset({"a", "b"}), _CONTROL: frozenset({"admin"})}
_MEMBERS = _ROLES[_SYNC] | _ROLES[_CONTROL]
_LIMIT = 128 * 1024


class RemoteError(OSError):
  """The remote transport rejected a request or response."""


def _size(value):
  if value is None or re.fullmatch(r"[0-9]{1,6}", value) is None:
    raise ValueError("invalid HTTP content length")
  number = int(value)
  if not 0 < number <= _LIMIT:
    raise ValueError("remote JSON body is too large or empty")
  return number


def _encode(value):
  body = _payload(value)
  if len(body) > _LIMIT:
    raise ValueError("remote JSON body exceeds 128 KiB")
  return body


def _kind(route, member, direction):
  return f"remote-v1{route}/{member}/{direction}".encode("ascii")


def _fresh(issued):
  return type(issued) is int and abs(int(time.time()) - issued) <= _SKEW


def _report(session, seq, value):
  if not isinstance(session, str) or not 1 <= len(session) <= 128 or not session.isprintable():
    raise ValueError("invalid remote session")
  if type(seq) is not int or not 0 <= seq < 2**63:
    raise ValueError("invalid remote sequence")
  if not isinstance(value, dict):
    raise ValueError("remote report must be a JSON object")


class RemoteClient:
  """Read and write only the authenticated API for this member."""

  def __init__(self, url, key_file, *, member):
    if not isinstance(member, str) or member not in _MEMBERS:
      raise ValueError("remote member must be 'a', 'b', or 'admin'")
    self._host, self._port = _endpoint(url)
    self._key = _read_key(key_file)
    self._member = member

  def sync(self, session: str, seq: int, report: dict) -> dict:
    _report(session, seq, report)
    return self._post(_SYNC, {"session": session, "seq": seq, "report": report})

  def control(self, request: dict) -> dict:
    if not isinstance(request, dict):
      raise ValueError("remote control request must be a JSON object")
    return self._post(_CONTROL, {"request": request})

  def _post(self, route, value):
    member = self._member
    if member not in _ROLES[route]:
      raise RemoteError("remote member is unauthorized for this operation")
    nonce = secrets.token_hex(16)
    body = _encode({"issued": int(time.time()), "nonce": nonce, **value})
    signature = _sign(self._key, _kind(route, member, "request"), body)
    connection = http.client.HTTPConnection(self._host, self._port, timeout=_TIMEOUT)
    try:
      connection.request(
        "POST",
        route,
        body=body,
        headers={"Content-Type": "application/json", _MEMBER: member, _SIGNATURE: signature},
      )
      response = connection.getresponse()
      if response.status != 200:
        raise RemoteError(f"remote operation rejected (HTTP {response.status})")
      answer = response.read(_size(response.getheader("Content-Length")))
      if not _signed(
        self._key, _kind(route, member, "response"), answer, response.getheader(_SIGNATURE)
      ):
        raise RemoteError("remote response signature was invalid")
      result = _parse(answer)
      if (
        not isinstance(result, dict)
        or result.keys() != {"nonce", "issued", "reply"}
        or result["nonce"] != nonce
        or not _fresh(result["issued"])
        or not isinstance(result["reply"], dict)
      ):
        raise RemoteError("remote response did not match this request")
      return result["reply"]
    except (http.client.HTTPException, ValueError, RecursionError):
      raise RemoteError("invalid remote response") from None
    finally:
      connection.close()


class _ReplayWindow:
  def __init__(self):
    self._used = OrderedDict()
    self._lock = threading.Lock()

  def reserve(self, member, nonce):
    with self._lock:
      now = time.monotonic()
      while self._used and next(iter(self._used.values())) <= now:
        self._used.popitem(last=False)
      key = member, nonce
      if key in self._used or len(self._used) >= _NONCE_LIMIT:
        return False
      self._used[key] = now + 2 * _SKEW + 1
      return True


class _Handler(BaseHTTPRequestHandler):
  def setup(self):
    self.request.settimeout(_TIMEOUT)
    super().setup()

  def log_message(self, *args):
    pass

  def _reply(self, status, body=b"", signature=None):
    self.send_response(status)
    self.send_header("Content-Length", str(len(body)))
    self.send_header("Content-Type", "application/json")
    self.send_header("Cache-Control", "no-store")
    if signature is not None:
      self.send_header(_SIGNATURE, signature)
    self.end_headers()
    self.wfile.write(body)

  def do_GET(self):
    if self.path == _HEALTH:
      self._reply(200, _READY)
    else:
      self._reply(404)

  def _read_body(self, size):
    deadline = time.monotonic() + _TIMEOUT
    body = bytearray()
    while len(body) < size:
      remaining = deadline - time.monotonic()
      if remaining <= 0:
        raise TimeoutError("request body deadline")
      self.connection.settimeout(remaining)
      chunk = self.rfile.read1(size - len(body))
      if not chunk:
        break
      body.extend(chunk)
    self.connection.settimeout(_TIMEOUT)
    return bytes(body)

  def do_POST(self):
    route = self.path
    if route not in _ROLES:
      self._reply(404)
      return
    try:
      lengths = self.headers.get_all("Content-Length", ())
      if (
        len(lengths) != 1
        or self.headers.get("Transfer-Encoding") is not None
        or self.headers.get("Content-Type") != "application/json"
      ):
        raise ValueError("invalid remote HTTP framing")
      size = _size(lengths[0])
    except ValueError:
      self._reply(400)
      return

    members = self.headers.get_all(_MEMBER, ())
    signatures = self.headers.get_all(_SIGNATURE, ())
    if len(members) != 1 or len(signatures) != 1 or members[0] not in _MEMBERS:
      self._reply(401)
      return
    member = members[0]
    key = self.server.keys[member]
    body = self._read_body(size)
    if len(body) != size or not _signed(key, _kind(route, member, "request"), body, signatures[0]):
      self._reply(401)
      return
    if member not in _ROLES[route]:
      self._reply(403)
      return
    try:
      value = _parse(body)
      fields = {"session", "seq", "report"} if route == _SYNC else {"request"}
      if not isinstance(value, dict) or value.keys() != fields | {"issued", "nonce"}:
        raise ValueError("invalid remote request fields")
      issued, nonce = value["issued"], value["nonce"]
      if not isinstance(nonce, str) or _NONCE.fullmatch(nonce) is None:
        raise ValueError("invalid remote nonce")
      if route == _SYNC:
        _report(value["session"], value["seq"], value["report"])
      elif not isinstance(value["request"], dict):
        raise ValueError("remote control request must be a JSON object")
    except (ValueError, RecursionError):
      self._reply(400)
      return
    if not _fresh(issued) or not self.server.replays.reserve(member, nonce):
      self._reply(401)
      return
    try:
      if route == _SYNC:
        reply = self.server.handle_sync(member, value["session"], value["seq"], value["report"])
      else:
        reply = self.server.handle_control(value["request"])
      if not isinstance(reply, dict):
        raise ValueError("remote callback must return a JSON object")
      body = _encode({"nonce": nonce, "issued": int(time.time()), "reply": reply})
    except Exception:
      # Callback errors may contain private report data. Keep them out of HTTP and access logs.
      self._reply(500)
      return
    self._reply(200, body, _sign(key, _kind(route, member, "response"), body))


class _Server(ThreadingHTTPServer):
  def __init__(self, address, port, keys, handle_sync, handle_control):
    self.address_family = socket.AF_INET6 if address.version == 6 else socket.AF_INET
    self.keys = keys
    self.handle_sync = handle_sync
    self.handle_control = handle_control
    self.replays = _ReplayWindow()
    self._slots = threading.BoundedSemaphore(8)
    super().__init__((str(address), port), _Handler)

  def process_request(self, request, client_address):
    if not self._slots.acquire(blocking=False):
      self.shutdown_request(request)
      return
    try:
      super().process_request(request, client_address)
    except BaseException:
      self._slots.release()
      raise

  def process_request_thread(self, request, client_address):
    try:
      super().process_request_thread(request, client_address)
    finally:
      self._slots.release()


def create_remote_server(listen, port, keys, handle_sync, handle_control):
  """Bind to one private address. Keys are separate files for a, b, and admin."""
  if type(port) is not int or not 0 <= port <= 65535:
    raise ValueError("remote port must be between 0 and 65535")
  if not isinstance(keys, dict) or keys.keys() != _MEMBERS:
    raise ValueError("provide exactly three remote key files: a, b, admin")
  if not callable(handle_sync) or not callable(handle_control):
    raise ValueError("remote sync and control handlers must be callable")
  secrets_by_member = {member: _read_key(path) for member, path in keys.items()}
  if len(set(secrets_by_member.values())) != len(_MEMBERS):
    raise ValueError("remote member key files must contain different secrets")
  return _Server(_private_address(listen), port, secrets_by_member, handle_sync, handle_control)


def probe(url) -> bool:
  """Check readiness without supplying or querying a guest report."""
  host, port = _endpoint(url)
  connection = http.client.HTTPConnection(host, port, timeout=_TIMEOUT)
  try:
    connection.request("GET", _HEALTH)
    response = connection.getresponse()
    if response.status != 200 or response.read(len(_READY) + 1) != _READY:
      raise RemoteError("remote host health check failed")
  except http.client.HTTPException:
    raise RemoteError("invalid remote host health response") from None
  finally:
    connection.close()
  return True
