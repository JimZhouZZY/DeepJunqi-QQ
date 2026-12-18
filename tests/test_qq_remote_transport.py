import http.client
import json
import time
from argparse import Namespace
from threading import Thread

import pytest

from deepjunqi_qq import remote, remote_transport
from deepjunqi_qq.remote_transport import RemoteClient, RemoteError, create_remote_server, probe


@pytest.fixture
def host(tmp_path):
  keys = {member: tmp_path / f"{member}.key" for member in ("a", "b", "admin")}
  for i, key in enumerate(keys.values(), start=1):
    key.write_bytes(bytes([i]) * 32)
  calls = []

  def sync(member, session, seq, report):
    if report.get("fail"):
      raise ValueError("private-error-marker")
    calls.append((member, session, seq, report))
    return {"ack": seq, "member": member}

  def control(request):
    calls.append(("admin", request))
    if request.get("op") == "status":
      return {"detail": "Waiting for client", "room": "高分房间1"}
    return {"accepted": True}

  with create_remote_server("127.0.0.1", 0, keys, sync, control) as server:
    worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    worker.start()
    try:
      yield f"http://127.0.0.1:{server.server_port}", keys, calls
    finally:
      server.shutdown()
      worker.join(timeout=2)


def _raw(url, keys, member, route, body, *, content_length=None, signature=True):
  hostname, port = remote_transport._endpoint(url)
  connection = http.client.HTTPConnection(hostname, port, timeout=2)
  try:
    headers = {"Content-Type": "application/json", remote_transport._MEMBER: member}
    if signature:
      headers[remote_transport._SIGNATURE] = remote_transport._sign(
        keys[member].read_bytes(), remote_transport._kind(route, member, "request"), body
      )
    if content_length is not None:
      headers["Content-Length"] = str(content_length)
    connection.request("POST", route, body=body, headers=headers)
    result = connection.getresponse()
    return result.status, result.read()
  finally:
    connection.close()


def _body(**values):
  return remote_transport._payload({"issued": int(time.time()), "nonce": "f" * 32, **values})


def test_loopback_reports_and_admin_control_dispatch_independently(host):
  url, keys, calls = host
  assert probe(url)
  a, b, admin = (RemoteClient(url, keys[role], member=role) for role in ("a", "b", "admin"))
  sample = {"room": "练习房", "visible": [1, 4, 8]}
  assert a.sync("guest-a", 0, sample) == {"ack": 0, "member": "a"}
  assert b.sync("guest-b", 11, sample) == {"ack": 11, "member": "b"}
  assert admin.control({"pause": True}) == {"accepted": True}
  assert calls == [
    ("a", "guest-a", 0, sample),
    ("b", "guest-b", 11, sample),
    ("admin", {"pause": True}),
  ]


def test_control_status_is_ascii_and_preserves_qq_room_name(host, capsys):
  url, keys, _ = host
  remote._control(Namespace(
    url=url, key_file=keys["admin"], operation="status", member="all", room=None, table_id=None,
  ))
  output = capsys.readouterr().out
  assert output.isascii()
  assert json.loads(output) == {"detail": "Waiting for client", "room": "高分房间1"}


def test_authentication_and_roles_are_enforced_on_server_and_client(host):
  url, keys, calls = host
  a = RemoteClient(url, keys["a"], member="a")
  admin = RemoteClient(url, keys["admin"], member="admin")
  impersonated = RemoteClient(url, keys["a"], member="b")
  with pytest.raises(RemoteError, match="unauthorized"):
    a.control({"pause": True})
  with pytest.raises(RemoteError, match="unauthorized"):
    admin.sync("not-a-guest", 0, {})
  with pytest.raises(RemoteError, match="HTTP 401"):
    impersonated.sync("not-peer-b", 0, {})
  control = _body(request={"pause": True})
  assert _raw(url, keys, "a", remote_transport._CONTROL, control) == (403, b"")
  report = _body(session="guest-a", seq=1, report={})
  assert _raw(url, keys, "a", remote_transport._SYNC, report, signature=False) == (401, b"")
  assert calls == []


def test_repeated_expired_and_future_requests_do_not_dispatch(host):
  url, keys, calls = host
  route = remote_transport._SYNC
  report = _body(session="guest-a", seq=1, report={})
  assert _raw(url, keys, "a", route, report)[0] == 200
  assert _raw(url, keys, "a", route, report) == (401, b"")
  for nonce, shift in (("a" * 32, -600), ("b" * 32, 600)):
    stale = _body(session="guest-a", seq=2, report={}, nonce=nonce, issued=int(time.time()) + shift)
    assert _raw(url, keys, "a", route, stale) == (401, b"")
  assert calls == [("a", "guest-a", 1, {})]


@pytest.mark.parametrize("field", ["nonce", "issued", "signature"])
def test_client_checks_signed_response_freshness(host, monkeypatch, field):
  url, keys, _ = host
  original_reply = remote_transport._Handler._reply

  def tamper(handler, status, body=b"", signature=None):
    if signature is not None:
      if field == "signature":
        signature = "0" * 64
      else:
        value = remote_transport._parse(body)
        value[field] = "b" * 32 if field == "nonce" else int(time.time()) - 600
        body = remote_transport._payload(value)
        signature = remote_transport._sign(
          keys["a"].read_bytes(), remote_transport._kind(handler.path, "a", "response"), body
        )
    original_reply(handler, status, body, signature)

  monkeypatch.setattr(remote_transport._Handler, "_reply", tamper)
  with pytest.raises(RemoteError):
    RemoteClient(url, keys["a"], member="a").sync("guest-a", 0, {})


def test_reports_are_bounded_and_callback_errors_remain_private(host, capsys):
  url, keys, calls = host
  a = RemoteClient(url, keys["a"], member="a")
  with pytest.raises(ValueError, match="128 KiB"):
    a.sync("guest-a", 1, {"data": "x" * (128 * 1024)})
  assert _raw(url, keys, "a", remote_transport._SYNC, b"", content_length=128 * 1024 + 1) == (
    400,
    b"",
  )
  with pytest.raises(RemoteError, match="HTTP 500") as error:
    a.sync("guest-a", 1, {"fail": True})
  assert "private-error-marker" not in str(error.value) + capsys.readouterr().err
  assert a.sync("guest-a", 2, {"data": "x" * (100 * 1024)})["ack"] == 2
  assert len(calls) == 1


def test_server_rejects_duplicate_secrets_and_public_bind(tmp_path):
  key = tmp_path / "only.key"
  key.write_bytes(b"x" * 32)
  with pytest.raises(ValueError, match="different secrets"):
    create_remote_server(
      "127.0.0.1", 0, {"a": key, "b": key, "admin": key}, lambda *_: {}, lambda _: {}
    )
  keys = dict(a=key, b=tmp_path / "b.key", admin=tmp_path / "admin.key")
  keys["b"].write_bytes(b"b" * 32)
  keys["admin"].write_bytes(b"a" * 32)
  with pytest.raises(ValueError, match="private networking"):
    create_remote_server("0.0.0.0", 0, keys, lambda *_: {}, lambda _: {})
