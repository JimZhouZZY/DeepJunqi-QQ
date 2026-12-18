"""Summarize move execution health from the server log, saved incidents and the client logs.

Usage: python tools/move_health.py [--host-config host.json] [--since "YYYY-mm-dd HH:MM:SS"] [--no-clients]

Reads only. Client logs are fetched over SSH (clients.<member>.ssh and .log in host.json).
"""
import argparse
import collections
import datetime as dt
import json
import re
import sys
import urllib.request

from hostctl import host_from_argv

DEFAULT_CLIENT_LOG = r"%LOCALAPPDATA%\DeepJunqi\client-events.log"


def up(url):
  try:
    return urllib.request.urlopen(url, timeout=6).status == 200
  except OSError:
    return False


def incidents(h, since, server_log):
  counts = collections.Counter()
  folder = h.config.parent / "obs-incidents"
  for path in sorted(folder.glob("*.json")) if folder.is_dir() else ():
    when = dt.datetime.fromtimestamp(path.stat().st_mtime)
    if when < since:
      continue
    kind = re.sub(r"-[ab]-\d+-\d+\.json$", "", path.name)
    if kind == "obs-gap":
      # A gap is harmless when the partner's view replays the missed moves at once, or when it is this
      # seat leaving the match. It matters when the seat then sits idle on its own turn.
      member = path.name.split("-")[2]
      kind = "obs-gap/unknown"
      marks = [i for i, line in enumerate(server_log) if path.name in line]
      if marks:
        before = "\n".join(server_log[max(0, marks[-1] - 6):marks[-1]])
        kind = "obs-gap/healed"
        for line in server_log[marks[-1] + 1:marks[-1] + 400]:
          if f"own_turn_idle member={member} " in line:
            kind = "obs-gap/STALLED"
            break
          if f"member={member} move=" in line and "result=observed" in line:
            break
          if "surrender flow ended" in line or "kind=confirm-surrender" in before and f"member={member} " in before:
            kind = "obs-gap/own-exit"
            break
      if kind != "obs-gap/healed":
        print(f"  OBS-GAP {when:%m-%d %H:%M:%S} member={member} {kind.split('/')[1]} file={path.name}")
    counts[kind] += 1
    if kind == "move-mismatch":
      data = json.loads(path.read_text(encoding="utf8"))
      move, last = data["last_move"], data["last_result"]
      print(f"  TIMEOUT/MISMATCH {when:%m-%d %H:%M:%S} member={data['member']} ply={move['ply']} "
            f"{move['src']}->{move['dst']} submitted={move.get('submitted')} actual_pass={move.get('actual_pass')} "
            f"last={last.get('command')}/{last.get('reason')}")
  print("incidents:", dict(counts) or "none")


def client_summary(member, lines, since):
  results, forms, notes, last = collections.Counter(), collections.Counter(), [], ""
  phase, phase_at = None, since
  for line in lines:
    try:
      stamp = dt.datetime.strptime(line[:19], "%Y-%m-%d %H:%M:%S")
    except ValueError:
      continue
    last = line[:19]
    if stamp < since:
      continue
    found = re.search(r"move id=\w+ source_clicks=\d result=(\w+) reason=(\w*)", line)
    if found:
      results[f"{found[1]}/{found[2]}"] += 1
    elif "move_preflight_blocked" in line and "reason=" in line:
      results["blocked/move_preflight_blocked"] += 1
    found = re.search(r"command=(form|ready) id=\w+ result=(\w+)", line)
    if found:
      forms[f"{found[1]}/{found[2]}"] += 1
    found = re.search(r" phase=(\w+) board=", line)
    if found:
      if phase == "unknown" and found[1] != "unknown" and (stamp - phase_at).total_seconds() >= 60:
        notes.append(f"{phase_at:%Y-%m-%d %H:%M:%S} lobby unreadable for {(stamp - phase_at).total_seconds():.0f}s")
      if found[1] != phase:
        phase, phase_at = found[1], stamp
    if re.search(r"board_reclaim|input_suspended|Traceback|own_turn_wait|lobby_cover|unfinished reason|Minimized", line):
      notes.append(line[:330])
  total = sum(results.values())
  good = results.get("applied/destination_submitted", 0)
  print(f"client {member}: last log line {last}; moves {good}/{total} submitted cleanly"
        + (f" ({100 * good / total:.2f}%)" if total else ""))
  for key, count in results.most_common():
    if key != "applied/destination_submitted":
      print(f"    {count:4d} {key}")
  if phase == "unknown" and (dt.datetime.now() - phase_at).total_seconds() >= 60:
    notes.append(f"NOW lobby unreadable since {phase_at:%H:%M:%S}")
  if forms:
    print("    setup:", dict(forms))
  for note in notes[-12:]:
    print("    |", note)


def main():
  h = host_from_argv()
  parser = argparse.ArgumentParser()
  parser.add_argument("--since", default=(dt.datetime.now() - dt.timedelta(hours=6)).strftime("%Y-%m-%d %H:%M:%S"))
  parser.add_argument("--no-clients", action="store_true")
  args = parser.parse_args()
  since = dt.datetime.strptime(args.since, "%Y-%m-%d %H:%M:%S")
  print(f"== move health since {since} ==")
  try:
    server_log = (h.logs / f"server-{h.port}-out.txt").read_text(encoding="utf8", errors="replace").splitlines()
  except OSError:
    server_log = []
  incidents(h, since, server_log)
  weights = json.loads(h.config.read_text(encoding="utf8")).get("inference", {}).get("weights")
  viewer = f"http://{h.viewer_address}:{h.viewer_port}/" if h.viewer_address else None
  print(f"server listening={h.listening()} model={weights} console local={up(f'http://127.0.0.1:{h.dashboard_port}/')} "
        f"viewer={up(viewer) if viewer else 'n/a'}")
  for name in ("watchdog.log", "model-updates.log", "host-restarts.log"):
    path = h.logs / name
    if path.exists():
      for line in path.read_text(encoding="utf8").splitlines()[-2:]:
        print(f"  {name}: {line}")
  if args.no_clients:
    return 0
  for member, client in h.clients.items():
    log = client.get("log", DEFAULT_CLIENT_LOG)
    try:
      lines = h.ssh(member, f"type {log}.1 {log} 2>nul", timeout=90).splitlines()
    except Exception as exc:
      print(f"client {member}: log unavailable ({exc!r})")
      continue
    client_summary(member, lines, since)
  return 0


if __name__ == "__main__":
  sys.exit(main())
