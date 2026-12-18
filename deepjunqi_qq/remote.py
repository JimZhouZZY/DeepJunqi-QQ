"""Run the DeepJunqi decision server, Windows execution client, or host controls."""

import argparse
import json
import secrets
import sys
from pathlib import Path

from .coordination import _parse
from .remote_transport import RemoteClient, create_remote_server, probe

PORT = 18766
ROLES = ("a", "b", "admin")


def _key_paths(directory):
  return {role: directory / f"{role}.key" for role in ROLES}


def _init_keys(directory):
  directory.mkdir(parents=True, exist_ok=False)
  for path in _key_paths(directory).values():
    with path.open("xb") as key:
      key.write(secrets.token_bytes(32))
  print(f"Created two client keys and one admin key in {directory.resolve()}")


def _server_config(path):
  from .automation import AutomationConfig

  raw = _parse(path.read_bytes())
  if not isinstance(raw, dict) or raw.keys() - {"accounts", "room_name", "bootstrap", "inference", "confirm_each_match", "auto_surrender", "search"}:
    raise ValueError("Unexpected server configuration field")
  paths = raw.get("inference", {})
  if not isinstance(paths, dict) or paths.keys() - {"weights", "belief_weights", "training_layouts", "full_training_layouts", "cuda_search_library"}:
    raise ValueError("Unexpected inference configuration field")
  if any(not isinstance(value, str) or not value.strip() for value in paths.values()):
    raise ValueError("Inference paths must be nonempty strings")
  # Search knobs the deployment may turn. Anything absent keeps the search default.
  knobs = raw.get("search", {})
  if (not isinstance(knobs, dict) or knobs.keys() - {"crowded_network_kl", "crowded_pieces", "settled_pieces"}
      or any(type(value) not in (int, float) or value < 0 for value in knobs.values())):
    raise ValueError("search accepts crowded_network_kl, crowded_pieces and settled_pieces as nonnegative numbers")
  accounts = raw.get("accounts")
  if not isinstance(accounts, dict) or accounts.keys() != {"a", "b"}:
    raise ValueError("accounts must specify QQ IDs for both a and b")
  room = raw.get("room_name", "华山论剑2")
  bootstrap = raw.get("bootstrap", True)
  confirm = raw.get("confirm_each_match", False)
  auto_surrender = raw.get("auto_surrender", True)
  if type(auto_surrender) is not bool:
    raise ValueError("auto_surrender must be a boolean")
  if type(confirm) is not bool:
    raise ValueError("confirm_each_match must be a boolean")
  if not isinstance(room, str) or not room.strip() or len(room) > 160 or not room.isprintable():
    raise ValueError("room_name must match the full room name shown in the QQ lobby")
  if type(bootstrap) is not bool:
    raise ValueError("bootstrap must be a boolean")
  return {
    role: AutomationConfig(accounts[role], accounts[peer], room.strip(), bootstrap=bootstrap,
                           confirm_each_match=confirm, auto_surrender=auto_surrender)
    for role, peer in (("a", "b"), ("b", "a"))
  }, {name: (path.parent / value).resolve() for name, value in paths.items()}, dict(knobs)


def _serve(args):
  from .__main__ import DEFAULT_TRAINING_LAYOUTS, DEFAULT_WEIGHTS
  from .formation import load_training_layouts
  from .inference import Inference
  from .remote_protocol import decode_report, encode_command
  from .remote_session import Controller

  configs, paths, knobs = _server_config(args.config)
  weights = args.weights or paths.get("weights", DEFAULT_WEIGHTS)
  layout_path = args.training_layouts or paths.get("training_layouts", DEFAULT_TRAINING_LAYOUTS)
  library = args.cuda_search_library or paths.get("cuda_search_library")
  belief = paths.get("belief_weights")
  layouts = tuple(load_training_layouts(layout_path))
  full_path = paths.get("full_training_layouts")
  full_layouts = load_training_layouts(full_path) if full_path else ()
  if full_path and not set(layouts).issubset(full_layouts):
    raise ValueError("Ranked layouts must belong to the full training library")
  if len(set(layouts)) < 2:
    raise ValueError("The server requires at least two distinct training layouts")
  inference = Inference(
    weights,
    device=args.device,
    search=args.search or library is not None or belief is not None,
    belief_weights=belief,
    cuda_search_library=library,
    precision=args.precision,
    search_options=knobs,
  )
  if knobs:
    print(f"search knobs: {knobs}", flush=True)
  controller = Controller(configs, inference, layouts, full_layouts=full_layouts, clockwise=args.clockwise,
                          incident_dir=args.config.resolve().parent / "obs-incidents",
                          accept_draw_threshold=args.accept_draw_threshold,
                          offer_draw_threshold=args.offer_draw_threshold,
                          policy_path=args.config.resolve().with_suffix('.thresholds.json'))
  if args.start_stopped:
    controller.control({"op": "hold-ready"})
    controller.control({"op": "stop"})

  def sync(member, session, seq, payload):
    command, status = controller.sync(member, session, seq, decode_report(payload))
    return {"command": encode_command(command), "status": status, "lease": controller.lease(member)}

  try:
    with create_remote_server(
      args.listen, args.port, _key_paths(args.keys), sync, controller.control
    ) as server:
      print(
        f"DeepJunqi Server listening on {args.listen}:{server.server_port} ({inference.device}) "
        f"weights={weights.name} layouts={layout_path.name} count={len(layouts)} search={inference.searcher is not None} "
        f"belief={belief.name if belief else 'uniform'} full_layout_count={len(full_layouts)} "
        f"ranked_pool_probability={0.5 if full_layouts else 1.0}",
        flush=True,
      )
      server.serve_forever()
  finally:
    controller.close()


def _run_client(args):
  from .automation_runtime import read_config
  from .remote_client import run_client

  transport = RemoteClient(args.url, args.key_file, member=args.member)
  config = read_config(args.config)
  if not 0.05 <= args.interval <= 0.35:
    raise ValueError("Client polling interval must be between 0.05 and 0.35 seconds")
  return run_client(
    config, transport, dry_run=args.dry_run, title=args.title, interval=args.interval
  )


def _control(args):
  client = RemoteClient(args.url, args.key_file, member="admin")
  request = {"op": args.operation, "member": args.member}
  if args.operation == "room":
    if not args.room:
      raise ValueError("The room operation requires --room")
    request["room"] = args.room
  elif args.room is not None:
    raise ValueError("--room is only valid with the room operation")
  if args.operation == "table":
    if not args.table_id:
      raise ValueError("The table operation requires --table-id")
    request["table_id"] = args.table_id
  elif args.table_id is not None:
    raise ValueError("--table-id is only valid with the table operation")
  response = client.control(request)
  print(json.dumps(response, indent=2))


def main(argv=None):
  for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
      stream.reconfigure(encoding="ascii", errors="backslashreplace")
  parser = argparse.ArgumentParser(description=__doc__)
  modes = parser.add_subparsers(dest="mode", required=True)
  keys = modes.add_parser("init-keys", help="Create client and admin keys in a new directory")
  keys.add_argument("directory", type=Path)
  server = modes.add_parser("serve", help="Run the centralized state and inference server")
  server.add_argument("--config", type=Path, required=True)
  server.add_argument("--keys", type=Path, required=True)
  server.add_argument("--listen", default="127.0.0.1")
  server.add_argument("--start-stopped", action="store_true", help="Hold both members before accepting connections")
  server.add_argument("--port", type=int, default=PORT)
  server.add_argument("--weights", type=Path)
  server.add_argument("--training-layouts", type=Path)
  server.add_argument("--device", default="auto")
  server.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
  server.add_argument("--search", action="store_true")
  server.add_argument("--cuda-search-library", type=Path)
  server.add_argument("--clockwise", action="store_true")
  server.add_argument("--accept-draw-threshold", type=float, default=0.50)
  server.add_argument("--offer-draw-threshold", type=float, default=0.50)
  client = modes.add_parser("client", help="Observe and act in the Windows session running QQ")
  client.add_argument("--config", type=Path, required=True)
  client.add_argument("--url", required=True)
  client.add_argument("--key-file", type=Path, required=True)
  client.add_argument("--member", choices=("a", "b"), required=True)
  client.add_argument("--dry-run", action="store_true")
  client.add_argument("--title")
  client.add_argument("--interval", type=float, default=0.12)
  admin = modes.add_parser("control", help="Check status or issue commands from the host")
  admin.add_argument("--url", default=f"http://127.0.0.1:{PORT}")
  admin.add_argument("--key-file", type=Path, required=True)
  admin.add_argument("--member", choices=(*ROLES[:2], "all"), default="all")
  admin.add_argument("--room")
  admin.add_argument("--table-id")
  admin.add_argument(
    "operation",
    choices=("status", "room", "table", "offer-draw", "accept-draw", "surrender", "stop-after-match", "hold-ready", "allow-ready", "pause", "resume", "stop"),
  )
  check = modes.add_parser("probe", help="Check server connectivity and protocol compatibility")
  check.add_argument("url")
  args = parser.parse_args(argv)
  try:
    if args.mode == "init-keys":
      _init_keys(args.directory)
    elif args.mode == "serve":
      _serve(args)
    elif args.mode == "client":
      return _run_client(args)
    elif args.mode == "control":
      _control(args)
    else:
      probe(args.url)
      print("DeepJunqi Server ready")
  except KeyboardInterrupt:
    return 0
  except (OSError, ValueError, RuntimeError) as error:
    parser.exit(1, f"{parser.prog}: {error}\n")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
