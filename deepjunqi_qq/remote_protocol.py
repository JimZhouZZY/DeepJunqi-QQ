"""Wire contract for the thin QQ client and its decision server."""

import hashlib
import json
import re
from dataclasses import asdict, dataclass, fields

from junqi import CELLS, KINDS, Kind

from .automation import Action, Blocker, Observation, Phase, Table
from .vision import Frame

_FLAGS = frozenset(
  {
    "ready",
    "resign",
    "resign-confirm",
    "result-ack",
    "notice",
    "decline",
    "draw-offer",
    "seat-receipt",
    "unassigned-empty-setup",
    "side-seat-empty",
    "own-ready-badge",
    "desktop-board",
    "draw-accept",
    "settled",
    "paused",
    "leave-room",
    "browse-tables",
  }
)
_LOBBY_KINDS = frozenset(
  {
    Action.OPEN_GAME.value,
    Action.JOIN_ROOM.value,
    Action.SIT.value,
    Action.INSPECT_SEAT.value,
    Action.PAGE_UP.value,
    Action.PAGE_DOWN.value,
    Action.LEAVE_TABLE.value,
    Action.LEAVE_ROOM.value,
    Action.RETURN_ROOM.value,
  }
)
_KINDS = _LOBBY_KINDS | {
  "move",
  "form",
  "ready",
  "surrender",
  "confirm-surrender",
  "ack-result",
  "ack-notice",
  "decline-request",
  "offer-draw",
  "accept-draw",
  "verify-opposite",
  "leave-unassigned-setup",
  "target-room",
  "stop",
}
_ACKS = {"applied", "blocked", "stale", "failed"}
_STAMP = re.compile(r"[0-9a-f]{64}")
_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
_FRAME_FIELDS = {field.name for field in fields(Frame)}
_LOBBY_FIELDS = (
  "own_id",
  "game_name",
  "room_name",
  "games",
  "rooms",
  "tables_complete",
  "table_id",
  "own_ready",
  "return_available",
)


@dataclass(frozen=True, slots=True)
class Ack:
  id: str
  status: str
  reason: str = ""


@dataclass(frozen=True, slots=True)
class Report:
  stamp: str
  lobby: Observation
  frame: Frame | None = None
  flags: frozenset[str] = frozenset()
  ack: Ack | None = None
  seat_left: tuple[str, str, str] | None = None


@dataclass(frozen=True, slots=True)
class Command:
  id: str
  kind: str
  stamp: str
  args: dict
  until: float


def _fields(value, expected):
  if not isinstance(value, dict) or value.keys() != set(expected):
    raise ValueError("unexpected fields in remote QQ message")
  return value


def _number(value, low, high):
  if type(value) is not int or not low <= value <= high:
    raise ValueError("invalid integer in remote QQ message")
  return value


def _optional_number(value, low, high):
  return None if value is None else _number(value, low, high)


def _checkbox(value):
  if type(value) is not bool:
    raise ValueError("invalid boolean in remote QQ message")
  return value


def _label(value):
  if not isinstance(value, str) or not value or len(value) > 160 or not value.isprintable():
    raise ValueError("invalid label in remote QQ message")
  return value


def _list(value, limit, *, exact=False):
  if not isinstance(value, (list, tuple)) or len(value) > limit or exact and len(value) != limit:
    raise ValueError("invalid list in remote QQ message")
  return value


def _pattern(value, pattern):
  if not isinstance(value, str) or pattern.fullmatch(value) is None:
    raise ValueError("invalid identifier in remote QQ message")
  return value


def _point(value):
  return tuple(_number(item, -32768, 32767) for item in _list(value, 2, exact=True))


def _frame(value):
  if value is None:
    return None
  values = dict(_fields(value, _FRAME_FIELDS))
  for field, maximum in (("step", 100_000), ("turn", 3), ("selected", CELLS - 1)):
    values[field] = _optional_number(values[field], 0, maximum)
  for field in (
    "my_turn",
    "reliable",
    "spectating",
    "setting_up",
    "match_started",
    "setup_editable",
  ):
    values[field] = _checkbox(values[field])
  for field in ("hud_visible", "skip_visible", "board_reliable"):
    if values[field] is not None:
      values[field] = _checkbox(values[field])
  for field, maximum in (("owners", 3), ("kinds", KINDS - 1)):
    values[field] = tuple(
      _number(item, -1, maximum) for item in _list(values[field], CELLS, exact=True)
    )
  # QQ play exposes our own ranks and the public flags only.
  if any(
    owner != 2 and kind not in (-1, int(Kind.FLAG))
    for owner, kind in zip(values["owners"], values["kinds"])
  ):
    raise ValueError("unexpected piece rank outside the local seat")
  for field in ("red", "yellow"):
    values[field] = tuple(_number(item, 0, CELLS - 1) for item in _list(values[field], CELLS))
  values["points"] = tuple(_point(item) for item in _list(values["points"], CELLS, exact=True))
  values["skip"] = _point(values["skip"])
  if values["setup_finish"] is not None:
    values["setup_finish"] = _point(values["setup_finish"])

  def arrow(entry):
    cell, dx, dy = _list(entry, 3, exact=True)
    return _number(cell, 0, CELLS - 1), _number(dx, -1, 1), _number(dy, -1, 1)

  values["arrow_directions"] = tuple(
    arrow(item) for item in _list(values["arrow_directions"], CELLS * 2)
  )
  return Frame(**values)


def _lobby(value):
  result = dict(_fields(value, (*_LOBBY_FIELDS, "tables", "phase", "blocker")))
  result["phase"] = Phase(result["phase"])
  result["blocker"] = None if result["blocker"] is None else Blocker(result["blocker"])
  result["own_id"] = _optional_number(result["own_id"], 1, 999_999_999_999)
  for field in ("game_name", "room_name", "table_id"):
    if result[field] is not None:
      result[field] = _label(result[field])
  for field in ("rooms", "games"):
    result[field] = tuple(_label(item) for item in _list(result[field], 256))
  for field in ("own_ready", "tables_complete", "return_available"):
    result[field] = _checkbox(result[field])
  tables = []
  for item in _list(result["tables"], 256):
    _fields(item, ("id", "seats", "active"))
    seats = tuple(
      _optional_number(seat, 0, 999_999_999_999) for seat in _list(item["seats"], 4, exact=True)
    )
    tables.append(Table(_label(item["id"]), seats, _checkbox(item["active"])))
  result["tables"] = tuple(tables)
  return Observation(**result)


def encode_report(report, *, account_ids=None):
  lobby = report.lobby
  return {
    **({"seat_left": list(report.seat_left)} if report.seat_left else {}),
    "stamp": report.stamp,
    "flags": sorted(report.flags),
    "frame": asdict(report.frame) if report.frame is not None else None,
    "lobby": {
      **{field: getattr(lobby, field) for field in _LOBBY_FIELDS},
      "phase": lobby.phase.value,
      "blocker": lobby.blocker.value if lobby.blocker else None,
      "tables": [
        {
          "id": table.id,
          "active": table.active,
          "seats": [
            seat if account_ids is None or seat == 0 or seat in account_ids else None
            for seat in table.seats
          ],
        }
        for table in lobby.tables
      ],
    },
    "ack": {k: v for k, v in asdict(report.ack).items() if v} if report.ack is not None else None,
  }


def decode_report(value):
  keys = ("stamp", "lobby", "frame", "flags", "ack")
  has_exit = isinstance(value, dict) and "seat_left" in value
  _fields(value, (*keys, "seat_left") if has_exit else keys)
  departure = None
  if has_exit:
    room, table, event = _list(value["seat_left"], 3, exact=True)
    departure = _label(room), _pattern(table, re.compile(r"[1-9][0-9]{0,3}")), _pattern(event, _ID)
  flags = frozenset(_label(item) for item in _list(value["flags"], len(_FLAGS)))
  if flags - _FLAGS:
    raise ValueError("unknown remote QQ flag")
  ack = None
  if value["ack"] is not None:
    raw = value["ack"]
    fields = _fields(
      raw,
      ("id", "status", "reason") if isinstance(raw, dict) and "reason" in raw else ("id", "status"),
    )
    status = _label(fields["status"])
    if status not in _ACKS:
      raise ValueError("unknown remote QQ acknowledgement")
    reason = _pattern(fields["reason"], _ID) if "reason" in fields else ""
    ack = Ack(_pattern(fields["id"], _ID), status, reason)
  return Report(
    _pattern(value["stamp"], _STAMP),
    _lobby(value["lobby"]),
    _frame(value["frame"]),
    flags,
    ack,
    departure,
  )


def _command_args(kind, args):
  """Validate semantic command arguments before presenting them to a client."""
  if kind == "move":
    _fields(args, ("src", "dst"))
    src, dst = (_number(args[field], -1, CELLS - 1) for field in ("src", "dst"))
    if (src == -1) != (dst == -1) or src == dst and src != -1:
      raise ValueError("invalid QQ move")
    return {"src": src, "dst": dst}
  if kind == "form":
    _fields(args, ("layout",))
    return {
      "layout": tuple(_number(item, 0, KINDS - 1) for item in _list(args["layout"], 25, exact=True))
    }
  if kind == "target-room":
    _fields(args, ("room",))
    return {"room": _label(args["room"])}
  if kind in ("sit", "inspect-seat"):
    _fields(args, ("table_id", "seat"))
    return {"table_id": _label(args["table_id"]), "seat": _number(args["seat"], 0, 3)}
  if kind == "leave-table":
    _fields(args, ("table_id",))
    return {"table_id": _label(args["table_id"])}
  _fields(args, ())
  return {}


def encode_command(command):
  return None if command is None else asdict(command)


def decode_command(value):
  if value is None:
    return None
  _fields(value, ("id", "kind", "stamp", "args", "until"))
  kind = _label(value["kind"])
  until = value["until"]
  if kind not in _KINDS or type(until) not in (float, int) or not 0 < until < 1e12:
    raise ValueError("unknown or invalid remote QQ command")
  return Command(
    _pattern(value["id"], _ID),
    kind,
    _pattern(value["stamp"], _STAMP),
    _command_args(kind, value["args"]),
    until,
  )


def view_stamp(lobby, frame, flags, window_epoch):
  """Bind an action to local scene evidence without hashing animation or other tables."""
  board = (
    None
    if frame is None
    else (
      frame.owners,
      frame.kinds,
      frame.turn,
      frame.my_turn,
      frame.setting_up,
      frame.match_started,
      frame.spectating,
      frame.reliable,
      frame.setup_editable,
      frame.skip_visible,
    )
  )
  evidence = (
    window_epoch,
    lobby.phase.value,
    lobby.game_name,
    lobby.room_name,
    lobby.table_id,
    lobby.own_id,
    lobby.blocker.value if lobby.blocker else None,
    lobby.own_ready,
    [(table.id, table.seats, table.active) for table in lobby.tables if table.id == lobby.table_id],
    sorted(flags),
    board,
  )
  return hashlib.sha256(
    json.dumps(evidence, separators=(",", ":"), ensure_ascii=False).encode()
  ).hexdigest()
