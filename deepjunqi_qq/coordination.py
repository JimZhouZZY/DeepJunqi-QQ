"""Share current visible room and seat information between two trusted machines."""

import argparse
import hashlib
import hmac
import http.client
import ipaddress
import json
import re
import secrets
import socket
import threading
import time
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from math import isfinite
from pathlib import Path
from urllib.parse import urlsplit

_EXCHANGE = "/v1/exchange"
_HEALTH = "/health"
_SIGNATURE = "X-DeepJunqi-Signature"
_MEMBERS = frozenset({"a", "b"})
_LIMIT = 1024
_TIMEOUT = 2.0
_SKEW = 60
_NONCE_LIMIT = 4096
_FRESH_SECONDS = 8.0
_NONCE = re.compile(r"[0-9a-f]{32}")
_TABLE_ID = re.compile(r"[1-9][0-9]{0,4}")
_LOCAL_NETWORKS = tuple(
  ipaddress.ip_network(network)
  for network in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7")
)


class CoordinatorError(OSError):
  """The coordinator could not authenticate, accept, or return a location."""


@dataclass(frozen=True, slots=True)
class Location:
  room: str
  table_id: str | None = None
  seat: int | None = None

  def __post_init__(self):
    if (
      not isinstance(self.room, str)
      or not 1 <= len(self.room) <= 100
      or self.room != self.room.strip()
      or any(unicodedata.category(c) in {"Cc", "Cf", "Cs"} for c in self.room)
    ):
      raise ValueError("expected a nonempty visible room name")
    if self.table_id is None and self.seat is None:
      return
    if (
      not isinstance(self.table_id, str)
      or _TABLE_ID.fullmatch(self.table_id) is None
      or type(self.seat) is not int
      or not 0 <= self.seat < 4
    ):
      raise ValueError("table and seat must be present together as a table number and seat 0–3")


def _private_address(host):
  address = ipaddress.ip_address(host)
  if getattr(address, "scope_id", None) is not None or not (
    address.is_loopback or any(address in network for network in _LOCAL_NETWORKS)
  ):
    raise ValueError("coordinator addresses must use loopback or private networking")
  return address


def _endpoint(url):
  if not isinstance(url, str) or not url or any(c.isspace() for c in url):
    raise ValueError("expected a private coordinator HTTP URL")
  parts = urlsplit(url)
  if (
    parts.scheme != "http"
    or parts.hostname is None
    or parts.username is not None
    or parts.password is not None
    or parts.path not in ("", "/")
    or parts.query
    or parts.fragment
    or not parts.port
  ):
    raise ValueError("coordinator URL must be http://private-IP:port")
  host = "127.0.0.1" if parts.hostname == "localhost" else parts.hostname
  return str(_private_address(host)), parts.port


@dataclass(frozen=True, slots=True)
class CoordinatorConfig:
  url: str
  key_file: Path

  def __post_init__(self):
    _endpoint(self.url)
    try:
      object.__setattr__(self, "key_file", Path(self.key_file))
    except TypeError:
      raise ValueError("coordinator key file must be a path") from None


def _read_key(path):
  with Path(path).open("rb") as file:
    key = file.read(_LIMIT + 1)
  if not 32 <= len(key) <= _LIMIT:
    raise ValueError("coordinator key file must contain 32–1024 bytes")
  return key


def _payload(value):
  return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode(
    "utf-8"
  )


def _unique_fields(items):
  fields = dict(items)
  if len(fields) != len(items):
    raise ValueError("duplicate JSON fields")
  return fields


def _parse(body):
  return json.loads(body.decode("utf-8"), object_pairs_hook=_unique_fields)


def _location(value):
  if value is None:
    return None
  if not isinstance(value, dict) or value.keys() != {"room", "table_id", "seat"}:
    raise ValueError("invalid location fields")
  return Location(**value)


def _encode_location(location):
  if location is None:
    return None
  return {"room": location.room, "table_id": location.table_id, "seat": location.seat}


def _sign(key, kind, payload):
  return hmac.new(
    key, b"deepjunqi-coordination-v1/" + kind + b"\n" + payload, hashlib.sha256
  ).hexdigest()


def _signed(key, kind, payload, signature):
  return (
    isinstance(signature, str)
    and len(signature) == 64
    and signature.isascii()
    and hmac.compare_digest(_sign(key, kind, payload), signature)
  )


def _size(value):
  if value is None or re.fullmatch(r"[0-9]{1,4}", value) is None:
    raise ValueError("invalid content length")
  size = int(value)
  if size > _LIMIT:
    raise ValueError("payload is too large")
  return size


class CoordinatorClient:
  """Publish one visible location and read the other member's current location."""

  def __init__(self, config: CoordinatorConfig, *, member: str):
    if not isinstance(member, str) or member not in _MEMBERS:
      raise ValueError("coordinator member must be 'a' or 'b'")
    self._host, self._port = _endpoint(config.url)
    self._key = _read_key(config.key_file)
    self._member = member

  def exchange(self, location: Location | None) -> Location | None:
    if location is not None and not isinstance(location, Location):
      raise ValueError("location must be a verified Location or None")
    nonce = secrets.token_hex(16)
    body = _payload(
      {
        "member": self._member,
        "issued": int(time.time()),
        "nonce": nonce,
        "location": _encode_location(location),
      }
    )
    connection = http.client.HTTPConnection(self._host, self._port, timeout=_TIMEOUT)
    try:
      connection.request(
        "POST",
        _EXCHANGE,
        body=body,
        headers={
          "Content-Type": "application/json",
          _SIGNATURE: _sign(self._key, b"request", body),
        },
      )
      response = connection.getresponse()
      if response.status != 200:
        raise CoordinatorError(f"coordinator rejected exchange (HTTP {response.status})")
      size = _size(response.getheader("Content-Length"))
      answer = response.read(size)
      if not _signed(self._key, b"response", answer, response.getheader(_SIGNATURE)):
        raise CoordinatorError("coordinator response signature was invalid")
      result = _parse(answer)
      if (
        not isinstance(result, dict)
        or result.keys() != {"nonce", "peer"}
        or result["nonce"] != nonce
      ):
        raise CoordinatorError("coordinator response did not match this request")
      return _location(result["peer"])
    except (http.client.HTTPException, ValueError, RecursionError):
      raise CoordinatorError("invalid coordinator response") from None
    finally:
      connection.close()


class _Registry:
  def __init__(self, ttl, clock):
    self.ttl = ttl
    self.clock = clock
    self.locations = {}
    self.used = OrderedDict()
    self.lock = threading.Lock()

  def exchange(self, member, nonce, location):
    with self.lock:
      now = self.clock()
      while self.used and next(iter(self.used.values())) <= now:
        self.used.popitem(last=False)
      marker = member, nonce
      if marker in self.used or len(self.used) >= _NONCE_LIMIT:
        raise CoordinatorError("expired or repeated coordination request")
      # The nonce must remain seen for the full interval during which its timestamp could be valid.
      self.used[marker] = now + 2 * _SKEW + 1
      for name, (_, expires) in tuple(self.locations.items()):
        if expires <= now:
          del self.locations[name]
      if location is None:
        self.locations.pop(member, None)
      else:
        self.locations[member] = location, now + self.ttl
      peer = self.locations.get("b" if member == "a" else "a")
      return peer[0] if peer is not None else None


class _Handler(BaseHTTPRequestHandler):
  def setup(self):
    self.request.settimeout(_TIMEOUT)
    super().setup()

  def log_message(self, *args):
    pass

  def _reply(self, status, body=b"", *, signed=False):
    self.send_response(status)
    self.send_header("Content-Type", "application/json")
    self.send_header("Content-Length", str(len(body)))
    self.send_header("Cache-Control", "no-store")
    if signed:
      self.send_header(_SIGNATURE, _sign(self.server.key, b"response", body))
    self.end_headers()
    self.wfile.write(body)

  def do_GET(self):
    if self.path == _HEALTH:
      self._reply(200, b'{"ready":true}')
    else:
      self._reply(404)

  def do_POST(self):
    if self.path != _EXCHANGE:
      self._reply(404)
      return
    try:
      lengths = self.headers.get_all("Content-Length", ())
      if len(lengths) != 1 or self.headers.get("Transfer-Encoding") is not None:
        raise ValueError("invalid HTTP framing")
      size = _size(lengths[0])
    except ValueError:
      self._reply(400)
      return
    signatures = self.headers.get_all(_SIGNATURE, ())
    if len(signatures) != 1 or len(signatures[0]) != 64:
      self._reply(401)
      return
    body = self.rfile.read(size)
    if len(body) != size or not _signed(self.server.key, b"request", body, signatures[0]):
      self._reply(401)
      return
    try:
      request = _parse(body)
      if not isinstance(request, dict) or request.keys() != {
        "issued",
        "member",
        "nonce",
        "location",
      }:
        raise ValueError("invalid request fields")
      member, issued, nonce = request["member"], request["issued"], request["nonce"]
      if (
        not isinstance(member, str)
        or member not in _MEMBERS
        or not isinstance(nonce, str)
        or _NONCE.fullmatch(nonce) is None
        or type(issued) is not int
      ):
        raise ValueError("invalid request identity")
      location = _location(request["location"])
    except (TypeError, ValueError, RecursionError):
      self._reply(400)
      return
    if abs(int(time.time()) - issued) > _SKEW:
      self._reply(401)
      return
    try:
      peer = self.server.registry.exchange(member, nonce, location)
    except CoordinatorError:
      self._reply(401)
      return
    self._reply(200, _payload({"nonce": nonce, "peer": _encode_location(peer)}), signed=True)


class _Server(ThreadingHTTPServer):
  def __init__(self, host, port, key, ttl, clock):
    self.address_family = socket.AF_INET6 if host.version == 6 else socket.AF_INET
    self._slots = threading.BoundedSemaphore(8)
    self.key = key
    self.registry = _Registry(ttl, clock)
    super().__init__((str(host), port), _Handler)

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


def create_server(listen, port, key_file, *, ttl=_FRESH_SECONDS, clock=time.monotonic):
  """Bind a coordinator on one explicit private address."""
  if type(port) is not int or not 0 <= port <= 65535:
    raise ValueError("coordinator port must be between 0 and 65535")
  if not isfinite(ttl) or not 0 < ttl <= 60:
    raise ValueError("location expiry must be between 0 and 60 seconds")
  return _Server(_private_address(listen), port, _read_key(key_file), ttl, clock)


def _probe(url):
  host, port = _endpoint(url)
  connection = http.client.HTTPConnection(host, port, timeout=_TIMEOUT)
  try:
    connection.request("GET", _HEALTH)
    response = connection.getresponse()
    if response.status != 200 or response.read(_LIMIT + 1) != b'{"ready":true}':
      raise CoordinatorError("coordinator health check failed")
  finally:
    connection.close()


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--listen", default="127.0.0.1", help="specific private or loopback IP")
  parser.add_argument("--port", type=int, default=18765)
  parser.add_argument("--key-file", type=Path, help="same secret key file on both peers and host")
  parser.add_argument("--probe", help="check a coordinator's health without publishing a location")
  args = parser.parse_args(argv)
  try:
    if args.probe:
      _probe(args.probe)
      print("DeepJunqi coordinator ready")
    else:
      if args.key_file is None:
        parser.error("--key-file is required when serving")
      with create_server(args.listen, args.port, args.key_file) as server:
        print(
          f"DeepJunqi coordinator listening on {args.listen} port {server.server_port}", flush=True
        )
        server.serve_forever()
  except KeyboardInterrupt:
    return 0
  except (OSError, ValueError, http.client.HTTPException) as error:
    parser.exit(1, f"{parser.prog}: {error}\n")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
