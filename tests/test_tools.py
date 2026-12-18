import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import hostctl  # noqa: E402


def test_host_config_example_resolves_paths_relative_to_its_folder(tmp_path):
  config = json.loads((ROOT / "examples" / "host.example.json").read_text(encoding="utf-8"))
  path = tmp_path / "host.json"
  path.write_text(json.dumps(config), encoding="utf-8")
  host = hostctl.Host(path)
  assert host.config == tmp_path / "remote-server.json"
  assert host.admin_key == tmp_path / "keys" / "admin.key"
  assert host.logs == tmp_path / "logs" and host.logs.is_dir()
  assert host.url == "http://0.0.0.0:18768"
  assert set(host.clients) == {"a", "b"}


def test_host_config_is_taken_from_the_command_line(tmp_path):
  path = tmp_path / "custom.json"
  path.write_text(json.dumps({"server": {"port": 19000}}), encoding="utf-8")
  argv = ["tool.py", "--host-config", str(path), "--dry-run"]
  host = hostctl.host_from_argv(argv)
  assert argv == ["tool.py", "--dry-run"]
  assert host.port == 19000 and host.dashboard_port == 19001 and host.verify_port == 19003


def test_server_config_example_is_accepted():
  from deepjunqi_qq.remote import _server_config

  configs, paths, knobs = _server_config(ROOT / "examples" / "remote-server.example.json")
  assert configs["a"].own_id == 10001 and configs["a"].peer_id == 10002
  assert paths["weights"] == (ROOT / "examples" / "models" / "move.pt").resolve()
  assert knobs["crowded_network_kl"] == 0.6
