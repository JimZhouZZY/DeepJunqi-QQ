import http.client
import json
import time
from threading import Thread

import pytest

from deepjunqi_qq import coordination
from deepjunqi_qq.coordination import (
  CoordinatorClient,
  CoordinatorConfig,
  CoordinatorError,
  Location,
  create_server,
)


@pytest.fixture
def rendezvous(tmp_path):
  key_file = tmp_path / "coordination.key"
  key_file.write_bytes(bytes(range(32)))
  clock = [0.0]
  with create_server("127.0.0.1", 0, key_file, clock=lambda: clock[0]) as server:
    worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    worker.start()
    try:
      yield CoordinatorConfig(f"http://127.0.0.1:{server.server_port}", key_file), clock
    finally:
      server.shutdown()
      worker.join(timeout=2)


def test_two_loopback_clients_share_only_current_visible_locations(rendezvous):
  config, clock = rendezvous
  first = CoordinatorClient(config, member="a")
  second = CoordinatorClient(config, member="b")
  lobby = Location("练习房")
  seat = Location("练习房", "80", 2)
  other = Location("练习房", "80", 0)
  assert first.exchange(lobby) is None
  assert second.exchange(other) == lobby
  assert first.exchange(seat) == other
  assert second.exchange(None) == seat
  assert first.exchange(seat) is None
  clock[0] = 7.99
  assert second.exchange(other) == seat
  clock[0] = 8
  assert second.exchange(other) is None


def _submit(config, body, signature=None):
  host, port = coordination._endpoint(config.url)
  connection = http.client.HTTPConnection(host, port, timeout=1)
  try:
    headers = {"Content-Type": "application/json"}
    if signature is not None:
      headers[coordination._SIGNATURE] = signature
    connection.request("POST", coordination._EXCHANGE, body=body, headers=headers)
    response = connection.getresponse()
    return response.status, response.read()
  finally:
    connection.close()


def test_unauthenticated_and_replayed_requests_cannot_publish(rendezvous, tmp_path):
  config, _ = rendezvous
  observer = CoordinatorClient(config, member="b")
  seat = Location("练习房", "80", 2)
  wrong_file = tmp_path / "bad.key"
  wrong_file.write_bytes(b"x" * 32)
  wrong = CoordinatorClient(CoordinatorConfig(config.url, wrong_file), member="a")
  with pytest.raises(CoordinatorError, match="HTTP 401"):
    wrong.exchange(seat)
  assert _submit(config, b'{"untrusted":true}') == (401, b"")
  assert observer.exchange(None) is None

  request = {
    "member": "a",
    "nonce": "f" * 32,
    "issued": int(time.time()),
    "location": {"room": seat.room, "table_id": seat.table_id, "seat": seat.seat},
  }
  body = json.dumps(request).encode()
  key = config.key_file.read_bytes()
  signature = coordination._sign(key, b"request", body)
  assert _submit(config, body, signature)[0] == 200
  assert _submit(config, body, signature) == (401, b"")
  assert observer.exchange(None) == seat

  request["issued"] -= 3600
  request["nonce"] = "c" * 32
  request["location"] = None
  body = json.dumps(request).encode()
  assert _submit(config, body, coordination._sign(key, b"request", body)) == (401, b"")
  assert observer.exchange(None) == seat


def test_authenticated_but_invalid_locations_are_rejected(rendezvous):
  config, _ = rendezvous
  request = {
    "member": "a",
    "nonce": "b" * 32,
    "issued": int(time.time()),
    "location": {"room": "练习房", "table_id": "80", "seat": None},
  }
  body = json.dumps(request).encode()
  assert _submit(
    config, body, coordination._sign(config.key_file.read_bytes(), b"request", body)
  ) == (
    400,
    b"",
  )
  assert _submit(config, bytes(2048)) == (400, b"")
  assert CoordinatorClient(config, member="b").exchange(None) is None


def test_client_rejects_forged_response_before_accepting_location(rendezvous, monkeypatch):
  config, _ = rendezvous
  actual = http.client.HTTPConnection.getresponse

  def remove_signature(connection):
    response = actual(connection)
    del response.headers[coordination._SIGNATURE]
    return response

  monkeypatch.setattr(http.client.HTTPConnection, "getresponse", remove_signature)
  with pytest.raises(CoordinatorError, match="signature"):
    CoordinatorClient(config, member="a").exchange(None)


@pytest.mark.parametrize(
  "url",
  [
    "http://8.8.8.8:18765",
    "http://0.0.0.0:18765",
    "http://0.0.0.0",
    "http://localhost:2/x",
    "http://example.test:123",
    "http://user@localhost:123",
    "http://localhost:123?query=value",
  ],
)
def test_rejects_public_and_non_origin_addresses(url, tmp_path):
  with pytest.raises(ValueError):
    CoordinatorConfig(url, tmp_path / "unused.key")


@pytest.mark.parametrize(
  "values",
  [
    ("", None, None),
    ("room", "80", None),
    ("room", None, 2),
    ("room", "080", 2),
    ("room", "80", 4),
    ("room", "80", True),
    ("room\nextra", None, None),
  ],
)
def test_rejects_partial_or_non_visible_location(values):
  with pytest.raises(ValueError):
    Location(*values)


def test_health_probe_does_not_modify_peer_state(rendezvous, capsys):
  config, _ = rendezvous
  published = Location("练习房", "80", 0)
  CoordinatorClient(config, member="a").exchange(published)
  assert coordination.main(["--probe", config.url]) == 0
  assert "ready" in capsys.readouterr().out
  assert CoordinatorClient(config, member="b").exchange(None) == published
