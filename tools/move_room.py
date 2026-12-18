"""Move both bots to another QQ room between matches.

Usage: python tools/move_room.py [--host-config host.json] --room 华山论剑2 [--check]

The visual lobby recognises the room by the breadcrumb in its per-account template file
(%LOCALAPPDATA%\\DeepJunqi\\lobby-<own_id>.npz). Swapping templates while an account still sits at a table
only renames the room in the status; the accounts have to leave first. The steps:

  hold ready -> wait for a gap -> server `room` op (walks the pair off its table) -> pause -> click the
  场次选择 tab (room_tab_click.py, run in the desktop session by clients.<member>.gui_task) -> copy
  lobby-<own_id>.<room>.npz over lobby-<own_id>.npz -> restart the client -> point the server at the room
  -> resume -> allow ready -> check that both client logs say "Verified room".

Each client needs lobby-<own_id>.<room>.npz for the target room in its lobby folder. Windows clients only.
"""
import argparse
import json
import sys
import time

from hostctl import host_from_argv

LOG = "room-moves.log"
LOBBY_DIR = r"%LOCALAPPDATA%\DeepJunqi"


def wait(h, predicate, seconds, interval=4):
  deadline = time.time() + seconds
  while time.time() < deadline:
    state = h.members()
    if state and predicate(state):
      return state
    time.sleep(interval)
  return None


def main():
  h = host_from_argv()
  parser = argparse.ArgumentParser()
  parser.add_argument("--room", required=True, help="full room name as shown in the lobby")
  parser.add_argument("--check", action="store_true", help="only check files and connections")
  parser.add_argument("--max-wait", type=float, default=10800)
  args = parser.parse_args()
  room = args.room

  for member, client in h.clients.items():
    folder = client.get("lobby_dir", LOBBY_DIR)
    template = rf"{folder}\lobby-{client['own_id']}.{room}.npz"
    found = h.ssh(member, f'if exist "{template}" (echo found)')
    if "found" not in found or not client.get("gui_task"):
      h.log(LOG, f"move to {room}: {member} lacks {template} or clients.{member}.gui_task; nothing changed")
      return 1
  if h.members() is None:
    h.log(LOG, f"move to {room}: decision server unreachable; nothing changed")
    return 1
  if args.check:
    h.log(LOG, f"move to {room}: check passed")
    return 0

  h.log(LOG, f"move to {room}: holding ready and waiting for a gap between matches")
  h.control("--member", "all", "hold-ready")
  try:
    if not h.wait_for_gap(LOG, args.max_wait):
      h.log(LOG, f"move to {room}: no gap within the wait limit; nothing changed")
      return 1
    h.control("--member", "all", "--room", room, "room")
    left = wait(h, lambda s: all(v["phase"] not in ("table", "match", "result") for v in s.values()), 150)
    h.log(LOG, "left the table: " + " ".join(f"{k}:{v['phase']}" for k, v in (left or h.members() or {}).items()))
    h.control("--member", "all", "pause")
    time.sleep(3)
    for member, client in h.clients.items():
      out = h.ssh(member, f"schtasks /run /tn {client['gui_task']} >nul & ping -n 5 127.0.0.1 >nul & "
                          rf"type {LOBBY_DIR}\gui-helper.txt")
      h.log(LOG, f"{member}: room-list tab {out.strip()!r}")
    time.sleep(3)
    for member, client in h.clients.items():
      folder = client.get("lobby_dir", LOBBY_DIR)
      task = client.get("task", "DeepJunqiRemoteClient")
      h.ssh(member, (
        f"schtasks /end /tn {task} >nul 2>&1 & "
        "wmic process where \"name='python.exe' and commandline like '%deepjunqi_qq.remote client%'\" "
        "call terminate >nul 2>&1 & "
        rf'copy /y "{folder}\lobby-{client["own_id"]}.{room}.npz" "{folder}\lobby-{client["own_id"]}.npz" >nul & '
        f"schtasks /run /tn {task}"), timeout=120)
      h.log(LOG, f"{member}: client restarted with the {room} templates")
    config = json.loads(h.config.read_text(encoding="utf-8"))
    config["room_name"] = room
    h.config.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    back = wait(h, lambda s: all(v["connected"] for v in s.values()), 120, interval=5)
    h.log(LOG, f"clients back: {bool(back)}")
    h.control("--member", "all", "--room", room, "room")
    h.control("--member", "all", "resume")
  finally:
    h.release_ready()
  started = time.strftime("%H:%M:%S")
  seen = set()
  deadline = time.time() + 900
  while time.time() < deadline and len(seen) < len(h.clients):
    time.sleep(20)
    for member, client in h.clients.items():
      if member in seen:
        continue
      log = client.get("log", rf"{LOBBY_DIR}\client-events.log")
      tail = h.ssh(member, f'powershell -NoProfile -Command "Get-Content {log} -Tail 400"')
      if any("Verified room" in line and line[11:19] >= started for line in tail.splitlines()):
        seen.add(member)
  done = len(seen) == len(h.clients)
  h.log(LOG, f"ROOM MOVE {'DONE' if done else 'UNVERIFIED'} {room}: verified={sorted(seen)}")
  return 0 if done else 1


if __name__ == "__main__":
  sys.exit(main())
