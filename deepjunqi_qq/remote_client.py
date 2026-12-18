"""Read local QQ screens and execute only freshly verified server commands."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from logging.handlers import RotatingFileHandler
from pathlib import Path
from uuid import uuid4

import numpy as np
from junqi import KINDS, Kind, position_moves
from junqi import board as native_board

from . import windows as win
from .automation import Action, AutomationConfig, Blocker, Decision, Observation, Phase, Table
from .automation_lobby import LobbySnapshot
from .automation_table import read_table_controls
from .dialog import Dialog, read_dialog
from .formation import FormationChange, visible_layout
from .remote_protocol import Ack, Command, Report, decode_command, encode_report, view_stamp
from .vision import PIECE_COUNTS, Frame, Vision
from .visual_lobby import VisualLobby as LobbyAdapter
from .visual_lobby import empty_side_count
from .window_capture import WindowCapture

_LOCAL_SEAT = 2
_LINK_LEASE = 2.0
_LOBBY_INTERVAL = 0.7
_LEASE_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
_LOG = logging.getLogger("deepjunqi.remote.client")
_LOBBY_ACTIONS = {
  action.value: action
  for action in (
    Action.OPEN_GAME,
    Action.JOIN_ROOM,
    Action.SIT,
    Action.INSPECT_SEAT,
    Action.PAGE_UP,
    Action.PAGE_DOWN,
    Action.LEAVE_TABLE,
    Action.RETURN_ROOM,
    Action.LEAVE_ROOM,
  )
}
_DECISION_BUTTONS = {"surrender", "confirm-surrender", "offer-draw", "accept-draw"}
_BUTTONS = {
  "ready": "ready",
  "surrender": "resign",
  "confirm-surrender": "resign-confirm",
  "ack-result": "result-ack",
  "ack-notice": "notice",
  "decline-request": "decline",
  "offer-draw": "draw-offer",
  "accept-draw": "draw-accept",
}


@dataclass(frozen=True)
class _Board:
  hwnd: int | None = None
  pid: int = 0
  shot: win.Capture | None = None
  source: str = ""
  owner: int | None = None
  frame: Frame | None = None
  dialog: Dialog | None = None
  buttons: tuple[tuple[str, tuple[int, int]], ...] = ()
  ambiguous: bool = False
  piece_tooltip: bool = False

  @property
  def identity(self):
    return self.hwnd, self.pid, self.source, self.owner, self.shot.bounds if self.shot else None

  @property
  def immediate_evidence(self):
    frame = (self.frame.step, self.frame.points) if self.frame else None
    dialog = self.dialog.fingerprint if self.dialog else None
    return frame, dialog, self.buttons

  @property
  def desktop(self):
    return self.shot is not None and self.source in {"desktop", "desktop-dialog"}


@dataclass(frozen=True)
class _View:
  board: _Board
  lobby: LobbySnapshot
  stamp: str
  flags: frozenset[str]


def _empty_unassigned_setup(board):
  frame = board.frame
  return bool(board.shot and not board.dialog and frame and frame.setting_up
              and frame.setup_editable and not frame.match_started and frame.turn is None
              and frame.owners.count(_LOCAL_SEAT) == 25 and frame.owners.count(-1) == len(frame.owners) - 25
              and empty_side_count(board.shot.rgb) == 2)


@dataclass
class _Move:
  before: Frame
  source: int
  destination: int
  next_check: float
  retry_at: float
  aimed: bool = False
  retried: bool = False
  tooltip_cleared: bool = False
  selection_seen_at: float | None = None
  aim_failures: int = 0
  turn_lost_at: float | None = None
  trace: list = field(default_factory=list)
  dark_seen: bool = False
  box_seen: bool = False


# The right-hand player's privilege icon answers clicks well to the left of where it is drawn: over
# the right half of that army's bottom-right square (VM b, 2026-12-15: every click on the square's
# centre opened a web page in the browser, took the foreground and lost the move). Probed at 932x699:
# the centre and 9 px right or above it trigger it, 9 px left of the centre does not.
_ICON_COVERED_CELL = 59
_ICON_CLEAR_SHIFT = 9 / 932


def _cell_point(frame, cell, bounds):
  """Where to click or aim for a board square."""
  x, y = frame.points[cell]
  if cell == _ICON_COVERED_CELL:
    x -= round(bounds.width * _ICON_CLEAR_SHIFT)
  return x, y


def _has_piece_tooltip(rgb):
  # The classic QQ piece tooltip has a solid InfoBackground strip above its text.
  if rgb is None:
    return False
  pixels = np.asarray(rgb)[::2, ::2]
  mask = (pixels[:, :, 0] == 255) & (pixels[:, :, 1] == 255) & (pixels[:, :, 2] == 225)
  for row in mask[mask.sum(axis=1) >= 14]:
    edges = np.flatnonzero(np.diff(row, prepend=False, append=False))
    if (edges[1::2] - edges[::2] >= 14).any():
      return True
  return False


@dataclass
class _Active:
  command: Command
  identity: tuple
  move: _Move | None = None
  formation: FormationChange | None = None
  input_started: bool = False
  input_suspended: bool = False


def _board_frame_equal(before, after, *, hidden_source=None):
  if (before.step, before.turn, before.points) != (after.step, after.turn, after.points):
    return False
  if hidden_source is None:
    return (before.owners, before.kinds) == (after.owners, after.kinds)
  cell = hidden_source
  return after.owners[cell] == after.kinds[cell] == -1 and all(
    old[:cell] == new[:cell] and old[cell + 1 :] == new[cell + 1 :]
    for old, new in ((before.owners, after.owners), (before.kinds, after.kinds))
  )


def _lit_source_equal(before, after, source):
  """Same position with the source still standing. Its white selection frame can hide a thin rank glyph."""
  if (before.step, before.turn, before.points, before.owners) != (after.step, after.turn, after.points, after.owners):
    return False
  old, new = before.kinds, after.kinds
  return (old[:source] == new[:source] and old[source + 1 :] == new[source + 1 :]
          and (new[source] == old[source] or -1 in (new[source], old[source])))


def _blink_only(reported, fresh, source):
  """The frames show one position: they differ at most in the blinking selected source piece."""
  if not reported or not fresh or (reported.step, reported.turn, reported.points) != (fresh.step, fresh.turn, fresh.points):
    return False
  return all(
    old[:source] == new[:source] and old[source + 1 :] == new[source + 1 :]
    for old, new in ((reported.owners, fresh.owners), (reported.kinds, fresh.kinds))
  )


_TURN_LOSS_SECONDS = 0.6


def _own_turn(frame):
  return bool(
    frame
    and frame.match_started
    and not frame.setting_up
    and not frame.spectating
    and frame.my_turn
    and frame.turn == _LOCAL_SEAT
    and frame.skip_visible is True
  )


def _move_board_readable(frame):
  if frame.reliable:
    return True
  if frame.board_reliable is not True:
    return False
  own = [kind for owner, kind in zip(frame.owners, frame.kinds) if owner == _LOCAL_SEAT]
  return -1 in own and all(-1 <= kind < KINDS for kind in own) and all(
    own.count(kind) <= limit for kind, limit in enumerate(PIECE_COUNTS)
  )


def _move_cells(frame, args):
  if set(args) != {"src", "dst"} or not _own_turn(frame) or not _move_board_readable(frame):
    return None
  src, dst = args["src"], args["dst"]
  if type(src) is not int or type(dst) is not int:
    return None
  if (src, dst) == (-1, -1):
    return src, dst
  if (
    0 <= src < len(frame.points)
    and 0 <= dst < len(frame.points)
    and src != dst
    and frame.owners[src] == _LOCAL_SEAT
    and -1 <= frame.kinds[src] < KINDS
    and frame.kinds[src] not in (Kind.MINE, Kind.FLAG)
    and frame.owners[dst] not in (0, _LOCAL_SEAT)
  ):
    reach = position_moves(frame.owners, _LOCAL_SEAT)
    # The server tracks the rank of a source this capture cannot read. Such a source may
    # only take a route open to every movable rank, never an engineer-only rail turn.
    if reach[int(frame.kinds[src] == Kind.ENGINEER), src, dst]:
      return src, dst
  return None


def _response(response):
  if (
    not isinstance(response, dict)
    or not isinstance(response.get("status"), str)
    or "lease" not in response
  ):
    raise ValueError("invalid remote response")
  lease = response["lease"]
  if lease is not None and (not isinstance(lease, str) or not _LEASE_ID.fullmatch(lease)):
    raise ValueError("invalid remote input lease")
  command = decode_command(response.get("command"))
  if command is not None and command.id != lease:
    raise ValueError("remote command is not authorized by the response lease")
  return command, lease


def _board_buttons(table, dialog, confirm_resign):
  if dialog is None:
    points = {"ready": table.ready, "resign": table.resign, "draw-offer": table.draw_offer}
  elif table.resign_confirmation is not None:
    points = {"resign-confirm": table.resign_confirmation} if confirm_resign else {}
  elif dialog.settlement:
    points = {"result-ack": dialog.acknowledgment}
  elif dialog.decline is not None:
    # A correlated draw can be accepted by the host. Unrelated requests still have a negative action.
    points = {"decline": dialog.decline, "draw-accept": table.draw_accept}
  else:
    points = {"notice": dialog.acknowledgment}
  return tuple((name, point) for name, point in points.items() if point is not None)


class _Client:
  def __init__(self, config, *, dry_run, title):
    self.config = config
    self.dry_run = dry_run
    self.title = title
    self.lobby_adapter = LobbyAdapter(config)
    self.lobby = LobbySnapshot(Observation(Phase.UNKNOWN), "Waiting for the QQ lobby")
    self.next_lobby = 0.0
    self.lobby_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qq-lobby")
    self.lobby_job = None
    self.geometry = native_board()
    self.vision = Vision(self.geometry)
    self.capture = WindowCapture()
    self.hotkeys = win.Hotkeys()
    self.paused = False
    self.stopped = False
    self.last_link = float("-inf")
    self.lease = None
    self.epoch = 0
    self.epoch_key = None
    self.vision_key = None
    self.playing_window = None
    self.next_occlusion_check = 0.0
    self.active: _Active | None = None
    self.ack: Ack | None = None
    self.completed = {}
    self.samples = deque(maxlen=3)
    self.last_sample = -100.0
    self.wait_key = None
    self.surrender_window = None
    self.surrender_prompt_seen = False
    self.seat_left = None
    self.seat_receipt = None
    self.seated_window = None
    self.pending_window = None
    self.seat_file = (
      Path(os.environ.get("LOCALAPPDATA", ".")) / "DeepJunqi" / f"seat-{config.own_id}.json"
    )
    try:
      room, table, seat, hwnd, pid, birth = json.loads(self.seat_file.read_text(encoding="utf-8"))
      if (
        room == config.room_name
        and isinstance(table, str)
        and table.isdecimal()
        and type(seat) is int
        and 0 <= seat < 4
        and type(birth) is int
        and hwnd == win.find_game_window(title, unique=True)
        and win._process_id(hwnd) == pid
        and win._window_executable(hwnd) == "junqirpg.exe"
        and win.process_start_tick(pid) == birth
      ):
        self.seat_receipt = room, table, seat, time.monotonic()
        self.pending_window = hwnd, pid
        self.seated_window = hwnd, pid
    except (OSError, TypeError, ValueError):
      pass

  def keys(self):
    keys = self.hotkeys.poll()
    if "quit" in keys:
      self.stopped = True
    if "toggle" in keys:
      self.paused = not self.paused
      print("QQ Remote Client paused" if self.paused else "QQ Remote Client resumed", flush=True)
    if "reset" in keys:
      self.paused = True

  def board(self):
    hwnd = win.find_game_window(self.title, unique=True)
    if hwnd is None:
      self.vision_key = None
      return _Board(ambiguous=win.find_game_window(self.title) is not None)
    pid = win._process_id(hwnd)
    key = (hwnd, pid)
    if self.vision_key != key:
      self.vision_key = key
      self.vision = Vision(self.geometry)
      self.surrender_window = None
    if win._window_executable(hwnd) != "junqirpg.exe":
      return _Board(hwnd=hwnd, pid=pid)

    foreground = win.is_foreground(hwnd)
    if (
      not foreground
      and getattr(self, "seat_receipt", None)
      and not self.dry_run
      and not self.paused
      and win._foreground_dialog(hwnd) is None
    ):
      win.activate_window(hwnd)
      foreground = win.is_foreground(hwnd)
    owner = None
    shot = win.capture(hwnd) if foreground else None
    if shot is not None and not win._unobstructed_client(hwnd, shot.bounds, None, external_only=True):
      shot = None
    source = "desktop" if shot is not None else ""
    if shot is None and not foreground:
      owned = win.capture_with_owned_dialog(hwnd)
      if owned is not None:
        shot, owner = owned
        source = "desktop-dialog"
    if shot is None:
      if (
        self.seat_receipt and not self.paused and not self.dry_run and not owner
        and time.monotonic() >= getattr(self, "next_occlusion_check", 0.0)
      ):
        self.next_occlusion_check = time.monotonic() + 1.0
        if win.minimize_onedrive_over_board(hwnd):
          _LOG.info("Minimized overlapping OneDrive or File Explorer window; restoring game foreground %s",
                    getattr(win, "last_cover", None))
          win.activate_window(hwnd)
      shot = self.capture.capture(hwnd)
      source = "wgc" if shot is not None else ""
    if shot is None:
      return _Board(hwnd=hwnd, pid=pid)
    match_context = getattr(self, "playing_window", None) == key and bool(self.seat_receipt)
    if (match_context and source == "desktop" and _has_piece_tooltip(shot.rgb)
        and read_dialog(shot.rgb, match_context=True) is None):
      clean = self.capture.capture(hwnd, max_age=0.12)
      if clean is not None and clean.bounds == shot.bounds and not _has_piece_tooltip(clean.rgb):
        frame = self.vision.read(clean.rgb, spectator_mode=False) if read_dialog(clean.rgb) is None else None
      else:
        frame = None
      return _Board(hwnd, pid, shot, source, owner, frame, piece_tooltip=True)
    dialog = (
      read_dialog(shot.rgb, match_context=match_context) if match_context else read_dialog(shot.rgb)
    )
    # An unrelated owned notice can sit over the board for the entire setup.
    # WGC captures the board surface itself. Keep that image observation-only.
    if owner and dialog is None:
      clean = self.capture.capture(hwnd)
      if clean is not None and clean.bounds == shot.bounds:
        shot, source, owner = clean, "wgc", None
        dialog = read_dialog(shot.rgb)
    frame = self.vision.read(shot.rgb, spectator_mode=False) if not dialog and not owner else None
    if (frame and frame.setup_editable and frame.setting_up and self.seat_receipt
        and frame.owners.count(_LOCAL_SEAT) == 25 and visible_layout(frame) is None
        and time.monotonic() >= getattr(self, "next_setup_calibration", 0.0)):
      self.next_setup_calibration = time.monotonic() + 1.0
      fresh_vision = Vision(self.geometry)
      fresh_frame = fresh_vision.read(shot.rgb, spectator_mode=False)
      if fresh_frame and fresh_frame.setup_editable and visible_layout(fresh_frame) is not None:
        self.vision, frame = fresh_vision, fresh_frame
        _LOG.info("Recalibrated setup geometry; all 25 local ranks verified")
    if owner and dialog and not dialog.settlement and match_context:
      clean = self.capture.capture(hwnd)
      if clean and clean.bounds == shot.bounds and read_dialog(clean.rgb) is None:
        candidate = self.vision.read(clean.rgb, spectator_mode=False)
        if (
          candidate
          and candidate.match_started
          and not candidate.setting_up
          and candidate.board_reliable
        ):
          frame = candidate
    # QQ also shows the replay button during a player's editable deployment.
    if (
      frame
      and frame.spectating
      and frame.setup_editable
      and frame.setting_up
      and frame.setup_finish is not None
      and getattr(self, "seat_receipt", None)
      and visible_layout(frame) is not None
    ):
      frame = replace(frame, spectating=False)
    if frame and self.seat_receipt and self.lobby_adapter.ready_badge(shot.rgb):
      frame = replace(
        frame,
        setting_up=True,
        setup_editable=False,
        match_started=False,
        spectating=False,
        turn=None,
        my_turn=False,
      )
    if (
      frame
      and frame.match_started
      and not frame.setting_up
      and not frame.spectating
      and frame.turn is not None
    ):
      self.playing_window = key
    elif frame and frame.setup_editable and frame.setting_up:
      self.playing_window = None
    table = read_table_controls(shot.rgb, frame=frame, dialog=dialog)
    if self.surrender_window and (
      (frame and frame.setting_up) or (dialog and dialog.settlement)
      or frame and frame.board_reliable and dialog is None
      and (frame.owners != self.surrender_window[2] or self.surrender_prompt_seen and source == "desktop")
    ):
      self.surrender_window = None
    confirm_resign = bool(
      self.surrender_window and self.surrender_window[:2] == key
      and table.resign_confirmation and source.startswith("desktop")
    )
    if confirm_resign:
      if not self.surrender_prompt_seen:
        _LOG.info("Surrender confirmation observed on the game window")
      self.surrender_prompt_seen = True
    buttons = _board_buttons(table, dialog, confirm_resign)
    return _Board(hwnd, pid, shot, source, owner, frame, dialog, buttons)

  def observe(self, *, refresh_lobby=False):
    board = self.board()
    now = time.monotonic()
    if not board.hwnd:
      self.clear_lobby_cover()
    if self.lobby_job is not None and self.lobby_job.done():
      self.lobby = self.lobby_job.result()
      self.lobby_job = None
    if refresh_lobby:
      self.lobby = self.lobby_adapter.observe()
    elif self.lobby_job is None and now >= self.next_lobby:
      self.next_lobby = now + _LOBBY_INTERVAL
      self.lobby_job = self.lobby_pool.submit(self.lobby_adapter.observe)
    lobby = self.lobby
    receipt = getattr(self, "seat_receipt", None)
    empty_sides = 0
    if receipt:
      room, table, seat, sent = receipt
      identity = board.hwnd, board.pid
      if (
        self.pending_window is None
        and board.hwnd
        and not board.ambiguous
        and win._window_executable(board.hwnd) == "junqirpg.exe"
      ):
        self.pending_window = identity
        if birth := win.process_start_tick(board.pid):
          temporary = self.seat_file.with_suffix(".tmp")
          try:
            temporary.write_text(
              json.dumps([room, table, seat, *identity, birth]), encoding="utf-8"
            )
            temporary.replace(self.seat_file)
          except OSError:
            _LOG.warning("Could not save current seat confirmation")
      if (
        self.pending_window
        and self.pending_window != identity
        and win._process_id(self.pending_window[0]) != self.pending_window[1]
      ) or (not self.pending_window and now - sent > 30):
        if self.seated_window is not None:
          self.seat_left = room, table, uuid4().hex
          _LOG.info("seat_left room=%s table=%s event=%s", ascii(room), table, self.seat_left[2])
        self.seat_receipt = self.seated_window = self.pending_window = None
      elif (
        board.hwnd
        and not board.ambiguous
        and (
          self.seated_window == identity
          or (
            board.frame
            and not board.frame.spectating
            and board.frame.setting_up
            and board.frame.setup_editable
          )
        )
      ):
        self.seated_window = identity
        seats = tuple(self.config.own_id if i == seat else None for i in range(4))
        if board.frame and board.frame.setup_editable and board.shot:
          empty_sides = empty_side_count(board.shot.rgb)
        if empty_sides == 2:
          seats = tuple(0 if (i - seat) % 2 else account for i, account in enumerate(seats))
        if lobby.observation.blocker is None:
          obs = Observation(
            Phase.TABLE,
            own_id=self.config.own_id,
            game_name=self.config.game_name,
            room_name=room,
            table_id=table,
            tables=(Table(table, seats),),
          )
          lobby = LobbySnapshot(obs, "Board confirmed after taking the selected seat")
    lobby_key = (
      None if not lobby.tree else (lobby.tree.hwnd, lobby.tree.pid, lobby.tree.input_window)
    )
    key = (
      board.identity,
      board.ambiguous,
      lobby_key,
      board.dialog.fingerprint if board.dialog else None,
    )
    if self.epoch_key != key:
      self.epoch_key = key
      self.epoch += 1
    flags = {flag for flag, _ in board.buttons}
    self.capture_unhandled_dialog(board, bool(flags), now)
    self.restore_board_shape(board, now)
    if board.hwnd and not self.paused and not self.dry_run and now >= getattr(self, "next_hall_check", 0.0):
      self.next_hall_check = now + 20.0
      if (hall := win.minimize_game_hall()) is not None:
        _LOG.info("game_hall_minimized hall=%s board=%s", hall, board.hwnd)
    if empty_sides:
      flags.add("side-seat-empty")
    if not receipt and _empty_unassigned_setup(board):
      flags.add("unassigned-empty-setup")
    if board.source == "desktop" and not board.dialog and board.frame and board.frame.board_reliable:
      flags.add("desktop-board")
    if board.hwnd and getattr(self, "seat_receipt", None) and self.seated_window == (board.hwnd, board.pid):
      flags.add("seat-receipt")
      if board.frame and board.frame.setting_up and not board.frame.setup_editable and board.shot and self.lobby_adapter.ready_badge(board.shot.rgb):
        flags.add("own-ready-badge")
    if (
      board.hwnd is None
      and not board.ambiguous
      and any(t.action is Action.PAGE_DOWN for t in lobby.targets)
    ):
      flags.add("browse-tables")
    if board.dialog and board.dialog.settlement:
      flags.add("settled")
    if self.paused or self.dry_run:
      flags.add("paused")
    if (
      board.hwnd is None
      and not board.ambiguous
      and any(target.action is Action.LEAVE_ROOM for target in lobby.targets)
    ):
      flags.add("leave-room")
    flags = frozenset(flags)
    stamp = view_stamp(lobby.observation, board.frame, flags, self.epoch)
    return _View(board, lobby, stamp, flags)

  def permitted(self, command):
    self.keys()
    return (
      not self.paused
      and not self.stopped
      and not self.dry_run
      and self.lease == command.id
      and time.time() <= command.until
      and time.monotonic() - self.last_link <= _LINK_LEASE
    )

  def sample(self, board):
    if (
      board.shot is not None
      and hasattr(self, "samples")
      and time.monotonic() - self.last_sample >= 0.25
    ):
      self.last_sample = time.monotonic()
      self.samples.append((time.time_ns(), board.source, board.shot.rgb))

  def restore_board_shape(self, board, now):
    """While the formation is still editable, undo a resize that would make every board click miss."""
    frame = board.frame
    if (
      self.active is not None or self.paused or board.dialog or board.hwnd is None
      or not frame or not frame.setting_up or not frame.setup_editable or frame.match_started
      or now < getattr(self, "next_shape_check", 0.0)
    ):
      return
    self.next_shape_check = now + 3.0
    old = win.restore_board_shape(board.hwnd)
    if old is not None:
      _LOG.info("board_shape_restored board=%s from=%sx%s to=%sx%s", board.hwnd, *old, *win.BOARD_CLIENT_SIZE)

  def capture_unhandled_dialog(self, board, actionable, now):
    """Keep one picture of a game dialog that offers no recognised button, so it can be taught later."""
    if board.dialog is None or actionable or board.shot is None:
      self.plain_dialog_since = None
      return
    since = getattr(self, "plain_dialog_since", None)
    if since is None:
      self.plain_dialog_since, self.plain_dialog_saved = now, False
    elif now - since >= 1.0 and not self.plain_dialog_saved:
      self.plain_dialog_saved = True
      from PIL import Image

      folder = self.seat_file.parent / "action-failures"
      try:
        folder.mkdir(exist_ok=True)
        name = f"{time.time_ns()}-unhandled-dialog-{board.source}.png"
        Image.fromarray(board.shot.rgb).save(folder / name)
        _LOG.info("unhandled_dialog saved=%s own_turn=%s", name, _own_turn(board.frame))
      except OSError as exc:
        _LOG.warning("Failure capture unavailable: %s", exc)

  def save_samples(self, identifier, label):
    from PIL import Image

    folder = self.seat_file.parent / "action-failures"
    try:
      folder.mkdir(exist_ok=True)
      for stamp, source, rgb in self.samples:
        Image.fromarray(rgb).save(folder / f"{stamp}-{identifier}-{label}-{source}.png")
      for old in sorted(folder.glob("*.png"))[:-90]:
        old.unlink()
    except OSError as exc:
      _LOG.warning("Failure capture unavailable: %s", exc)

  def clear_lobby_cover(self):
    """Set aside a File Explorer or OneDrive window lying over the QQ lobby, where no command can reach."""
    now = time.monotonic()
    if self.paused or self.dry_run or now < getattr(self, "next_cover_check", 0.0):
      return False
    self.next_cover_check = now + 2.0
    if (notice := win.dismiss_vm_warning()) is not None:
      _LOG.info("vm_warning_closed hwnd=%s", notice)
    for window in win.windows():
      if window.class_name == "GRootViewClass" and win.minimize_onedrive_over_board(window.hwnd, lobby=True):
        _LOG.info("lobby_cover_minimized lobby=%s", window.hwnd)
        return True
    return False

  def reclaim_board(self, hwnd, label):
    """Bring the seated board back to the front while one of its own moves is waiting."""
    now = time.monotonic()
    # A move order on a readable own turn is enough. After QQ reconnects a dropped match the board
    # is a new window and the seat receipt is gone, yet the match goes on.
    if self.paused or self.dry_run or now < getattr(self, "next_reclaim", 0.0):
      return False
    self.next_reclaim = now + 0.5
    report = win.foreground_report(hwnd)
    # The game's own encoding notice is a same-process dialog. It can hold the foreground itself, so
    # close it before deciding that a real game dialog owns the front.
    notice = win.dismiss_encoding_warning(hwnd)
    # The game guard's virtual-machine notice also appears in the middle of a match, over the board.
    if (warning := win.dismiss_vm_warning()) is not None:
      _LOG.info("vm_warning_closed hwnd=%s over=board", warning)
    if win._foreground_dialog(hwnd) is not None and not notice:
      _LOG.info("board_reclaim %s restored=False cause=game_dialog_in_front %s", label, report)
      return False
    cover = win.minimize_onedrive_over_board(hwnd)
    restored = win.force_foreground(hwnd)
    _LOG.info("board_reclaim %s restored=%s encoding_notice_closed=%s cover_minimized=%s %s",
              label, restored, notice, cover, report)
    return restored

  def watch_turn(self, board):
    frame = board.frame
    if not frame or not frame.my_turn or frame.setting_up or frame.spectating or self.paused:
      self.wait_key = None
      return
    key = board.hwnd, frame.step, frame.turn
    now = time.monotonic()
    if self.wait_key != key:
      self.wait_key = key
      self.wait_start = now
      self.wait_saved = False
    self.sample(board)
    if not self.wait_saved and now - self.wait_start >= 6:
      incident = uuid4().hex
      self.save_samples(incident, "own-turn-wait")
      _LOG.warning(
        "own_turn_wait incident=%s seconds=%.1f selected=%s reliable=%s active=%s",
        incident,
        now - self.wait_start,
        frame.selected,
        frame.reliable,
        self.active.command.kind if self.active else None,
      )
      self.wait_saved = True

  def finish(self, command, status, reason=""):
    if (command.kind in ("form", "move") or command.kind in _DECISION_BUTTONS) and status != "applied" and getattr(self, "samples", None):
      self.save_samples(command.id, command.kind)
    if reason:
      _LOG.info("command=%s id=%s reason=%s", command.kind, command.id, reason)
    _LOG.info("command=%s id=%s result=%s", command.kind, command.id, status)
    if self.active and self.active.command.id == command.id:
      if self.active.move:
        _LOG.info("move id=%s source_clicks=%d result=%s reason=%s", command.id,
                  1 + int(self.active.move.retried), status, reason)
      self.active = None
    self.ack = self.completed[command.id] = Ack(command.id, status, reason)
    return self.ack

  def interrupt(self, active, status, reason=""):
    if active.move and reason not in {
      "pointer_blocked_before_destination",
      "board_changed_before_destination",
      "turn_changed_before_destination",
    }:
      _LOG.info(
        "move id=%s interrupted_before_destination cause=%s", active.command.id, reason or status
      )
      reason = "interrupted_before_destination"
    self.finish(active.command, "failed" if active.input_started else status, reason)

  def set_lease(self, lease):
    self.lease = lease
    if self.active and self.active.command.id != lease:
      self.interrupt(self.active, "blocked")

  def click(self, command, board, point):
    if not board.desktop or not self.permitted(command) or win._process_id(board.hwnd) != board.pid:
      return False
    bounds = board.shot.bounds
    target = (board.hwnd, bounds, point)
    if board.owner is not None:
      target = win.dialog_target(board.hwnd, bounds, point)
      if target is None or target[0] != board.owner:
        return False
    if not self.permitted(command):
      return False
    result = win.submit_client_click(*target)
    if "through=" in win.last_click_block:
      _LOG.info("click id=%s kind=%s point=%s %s", command.id, command.kind, point, win.last_click_block)
    return result is not win.ClickResult.BLOCKED

  def dispatch(self, command, reported):
    if command.id in self.completed:
      self.ack = self.completed[command.id]
      return
    if self.active and self.active.command.id == command.id:
      return
    if (command.kind in ("form", "move") or command.kind in _DECISION_BUTTONS) and hasattr(self, "samples"):
      self.samples.clear()
      self.last_sample = -100.0
      self.sample(reported.board)
    if self.lease != command.id:
      self.finish(command, "blocked")
      return
    if time.time() > command.until or command.stamp != reported.stamp:
      self.finish(command, "stale")
      return
    if self.active and command.kind != "stop":
      self.finish(command, "blocked")
      return
    fresh = self.observe(refresh_lobby=command.kind in _LOBBY_ACTIONS)
    if command.kind in _DECISION_BUTTONS:
      self.sample(fresh.board)
    if command.kind == "form" and visible_layout(reported.board.frame) is not None:
      deadline = min(time.monotonic() + 0.85, time.monotonic() + max(0, command.until - time.time()))
      while (
        fresh.board.identity == reported.board.identity and fresh.board.desktop
        and not fresh.board.dialog and fresh.board.frame and fresh.board.frame.setting_up
        and fresh.board.frame.setup_editable and fresh.board.frame.owners.count(_LOCAL_SEAT) == 24
        and self.permitted(command) and time.monotonic() < deadline
      ):
        # A selected piece periodically vanishes; reacquire its lit frame before rechecking the layout.
        time.sleep(0.045)
        fresh = self.observe()
    scene_changed = (
      command.stamp != fresh.stamp
      or fresh.board.immediate_evidence != reported.board.immediate_evidence
    )
    if (
      scene_changed
      and command.kind == "form"
      and fresh.board.identity == reported.board.identity
      and fresh.lobby.observation == reported.lobby.observation
    ):
      a, b = reported.board.frame, fresh.board.frame
      if (
        a
        and b
        and all(
          f.setting_up and f.setup_editable and not f.match_started and not f.spectating
          for f in (a, b)
        )
      ):
        layout = visible_layout(b)
        if layout is not None and visible_layout(a) == layout and fresh.board.dialog is None:
          scene_changed = False
    source = command.args.get("src") if command.kind == "move" else None
    if (
      scene_changed
      and type(source) is int
      and reported.board.frame
      and 0 <= source < len(reported.board.frame.owners)
    ):
      # An interrupted move leaves its source selected. The piece blinks, so the retry's frame and the
      # reported one can show opposite phases of one position. Wait for the lit phase, then compare.
      def same_position():
        return (
          fresh.board.identity == reported.board.identity and fresh.board.desktop and not fresh.board.dialog
          and _blink_only(reported.board.frame, fresh.board.frame, source)
        )

      deadline = min(time.monotonic() + 0.85, time.monotonic() + max(0, command.until - time.time()))
      while (
        same_position() and fresh.board.frame.owners[source] != _LOCAL_SEAT
        and self.permitted(command) and time.monotonic() < deadline
      ):
        time.sleep(0.045)
        fresh = self.observe()
      if (
        same_position()
        and fresh.board.frame.owners[source] == _LOCAL_SEAT
        and _own_turn(fresh.board.frame)
        and fresh.board.immediate_evidence == reported.board.immediate_evidence
        and fresh.lobby.observation == reported.lobby.observation
      ):
        scene_changed = False
    if (
      scene_changed
      or time.time() > command.until
      or fresh.board.identity != reported.board.identity
    ):
      self.finish(command, "stale", "expired" if time.time() > command.until else "scene_changed")
      return
    if command.kind == "stop" and not command.args:
      self.stopped = True
      if self.active:
        self.interrupt(self.active, "blocked")
      self.finish(command, "applied")
      return
    if command.kind == "target-room":
      room = command.args.get("room")
      if set(command.args) != {"room"} or not isinstance(room, str) or not room.strip():
        self.finish(command, "failed")
        return
      self.config = replace(self.config, room_name=room)
      if hasattr(self, "lobby_adapter"):
        self.lobby_adapter.capture.close()
        self.lobby_adapter.modal_capture.close()
      self.lobby_adapter = LobbyAdapter(self.config)
      if self.lobby_job is not None:
        self.lobby_job.cancel()
        self.lobby_job = None
      self.next_lobby = 0.0
      # Keep the old observation until the retargeted lobby is read.
      self.finish(command, "applied")
      return
    if not self.permitted(command):
      self.finish(command, "blocked")
      return
    if action := _LOBBY_ACTIONS.get(command.kind):
      self.lobby_action(command, fresh, action)
    elif command.kind == "move":
      self.start_move(command, fresh.board)
    elif command.kind == "form":
      self.start_formation(command, fresh.board)
    elif command.kind == "leave-unassigned-setup":
      board = fresh.board
      if (command.args or self.seat_receipt or not _empty_unassigned_setup(board)
          or not win.activate_window(board.hwnd)):
        self.finish(command, "blocked", "empty_setup_not_confirmed")
        return
      before = self.board()
      if (not before.desktop or (before.hwnd, before.pid) != (board.hwnd, board.pid)
          or not _empty_unassigned_setup(before)
          or self.board_account(command, before, (0.67, 0.82)) != self.config.own_id):
        self.finish(command, "blocked", "own_setup_identity_unverified")
        return
      after = self.board()
      closed = (after.identity == before.identity and _empty_unassigned_setup(after)
                and self.permitted(command) and win.close_setup_window(after.hwnd, after.pid))
      self.finish(command, "applied" if closed else "blocked", "close_submitted" if closed else "setup_changed")
    elif command.kind == "verify-opposite":
      account = self.board_partner(command, fresh.board)
      reason = "opposite_unreadable" if account is None else (
        "opposite_verified" if account == self.config.peer_id else "opposite_account_mismatch"
      )
      self.finish(command, "applied" if account is not None else "blocked", reason)
    elif flag := _BUTTONS.get(command.kind):
      if (command.kind in _DECISION_BUTTONS and not fresh.board.desktop and fresh.board.hwnd
          and self.permitted(command) and win.activate_window(fresh.board.owner or fresh.board.hwnd)):
        board = self.board()
        if ((board.hwnd, board.pid) == (fresh.board.hwnd, fresh.board.pid)
            and board.immediate_evidence == fresh.board.immediate_evidence):
          fresh = replace(fresh, board=board)
      point = dict(fresh.board.buttons).get(flag)
      if flag == "ready" and point is not None and getattr(self, "seated_window", None):
        peer = self.board_partner(command, fresh.board)
        if peer != self.config.peer_id:
          self.finish(command, "blocked", "opposite_unreadable" if peer is None else "opposite_account_mismatch")
          return
        sides = [self.board_account(command, fresh.board, point) for point in ((0.10, 0.53), (0.89, 0.53))]
        if None in sides or len({self.config.own_id, peer, *sides}) != 4:
          self.finish(command, "blocked", "waiting_for_four_players")
          return
        fresh = self.observe()
        point = (
          dict(fresh.board.buttons).get(flag)
          if fresh.board.identity == reported.board.identity
          else None
        )
      applied = not command.args and point is not None and self.click(command, fresh.board, point)
      if applied and flag == "resign":
        self.surrender_window = (fresh.board.hwnd, fresh.board.pid, fresh.board.frame.owners)
        self.surrender_prompt_seen = False
      if command.kind in _DECISION_BUTTONS:
        _LOG.info("decision_button kind=%s id=%s hwnd=%s dialog_owner=%s source=%s point=%s "
                  "visible=%s submitted=%s", command.kind, command.id, fresh.board.hwnd,
                  fresh.board.owner, fresh.board.source, point, tuple(dict(fresh.board.buttons)), applied)
      if applied:
        reason = {"resign": "surrender_button_submitted", "resign-confirm": "confirmation_button_submitted"}.get(flag, "button_submitted")
      elif point is None:
        reason = "button_not_visible"
      elif command.args:
        reason = "invalid_button_args"
      elif not fresh.board.desktop:
        reason = "capture_not_interactive"
      else:
        reason = "button_click_blocked"
      if applied and command.kind in _DECISION_BUTTONS and hasattr(self, "samples"):
        time.sleep(0.28)
        after = self.board()
        self.sample(after)
        remaining = (after.hwnd == fresh.board.hwnd and flag in dict(after.buttons))
        _LOG.info("decision_button_observation id=%s kind=%s source=%s same_window=%s "
                  "button_still_visible=%s visible=%s", command.id, command.kind, after.source,
                  after.hwnd == fresh.board.hwnd, remaining, tuple(dict(after.buttons)))
        if command.kind == "offer-draw" and remaining and after.desktop:
          reason = "offer_still_visible"
        if remaining or not after.desktop:
          self.save_samples(command.id, command.kind + "-unconfirmed")
      self.finish(command, "applied" if applied else "blocked", reason)
    else:
      self.finish(command, "failed")

  def lobby_action(self, command, view, action):
    expected = (
      {"table_id", "seat"}
      if action in (Action.SIT, Action.INSPECT_SEAT)
      else {"table_id"}
      if action is Action.LEAVE_TABLE
      else set()
    )
    board = view.board
    lobby = view.lobby
    if action is Action.SIT and getattr(self, "seat_receipt", None):
      self.finish(command, "blocked", "waiting_for_seat_window")
      return
    if action is Action.LEAVE_TABLE and board.hwnd and set(command.args) == expected:
      frame = board.frame
      valid = (
        self.seat_receipt
        and self.seat_receipt[1] == command.args["table_id"]
        and self.seated_window == (board.hwnd, board.pid)
        and board.desktop
        and not board.dialog
        and frame
        and frame.setting_up
        and not frame.match_started
        and not frame.spectating
        and (frame.setup_editable or self.lobby_adapter.ready_badge(board.shot.rgb))
      )
      closed = valid and self.permitted(command) and win.close_setup_window(board.hwnd, board.pid)
      self.finish(
        command,
        "applied" if closed else "blocked",
        "close_submitted" if closed else "setup_not_confirmed",
      )
      return
    reconnect = (
      action is Action.RETURN_ROOM
      and lobby.observation.blocker is Blocker.RECONNECT
      and lobby.observation.return_available
      and lobby.tree is not None
      and lobby.tree.modal_open
      and lobby.tree.modal_hwnd is not None
    )

    def permitted():
      if board.hwnd is None:
        current = win.find_game_window(self.title) is None
      else:
        current = (
          reconnect
          and win.find_game_window(self.title, unique=True) == board.hwnd
          and win._process_id(board.hwnd) == board.pid
          and win._window_executable(board.hwnd) == "junqirpg.exe"
        )
      return current and self.permitted(command)

    if board.ambiguous or set(command.args) != expected or not permitted():
      self.finish(command, "blocked")
      return
    args = command.args
    decision = Decision(action, table_id=args.get("table_id"), seat=args.get("seat"))
    applied = self.lobby_adapter.apply(
      lobby,
      decision,
      permitted=permitted,
      activate=True,
    )
    if applied and action is Action.SIT:
      self.seat_left = None
      self.seat_receipt = (
        self.config.room_name,
        decision.table_id,
        decision.seat,
        time.monotonic(),
      )
      self.seated_window = self.pending_window = None
      _LOG.info("seat submitted table=%s seat=%s", decision.table_id, decision.seat)
    self.finish(command, "applied" if applied else "blocked")

  def start_move(self, command, board):
    if board.source == "desktop" and not board.dialog and board.piece_tooltip:
      if not self.clear_piece_tooltip(command, board):
        self.finish(command, "blocked", "tooltip_pointer_blocked")
        return
      for _ in range(3):
        if board.frame is None or not self.permitted(command):
          break
        time.sleep(0.045)
        fresh = self.board()
        if fresh.identity != board.identity or fresh.dialog or not _own_turn(fresh.frame):
          break
        if fresh.piece_tooltip:
          continue
        if not _board_frame_equal(board.frame, fresh.frame):
          break
        board = fresh
        break
      if board.piece_tooltip:
        self.finish(command, "blocked", "tooltip_pointer_moved")
        return
    cells = _move_cells(board.frame, command.args)
    if cells is not None and board.hwnd and not board.desktop and not board.dialog and not board.owner:
      # The move is valid on the observation-only capture. Regain the desktop for the retry.
      self.reclaim_board(board.hwnd, "move id=" + command.id)
    if cells is None or board.source != "desktop" or board.dialog:
      _LOG.info("move preflight blocked id=%s args=%s capture=%s dialog=%s own_turn=%s board_reliable=%s",
                command.id, command.args, board.source, bool(board.dialog), _own_turn(board.frame),
                getattr(board.frame, "board_reliable", None))
      self.finish(command, "blocked", "move_preflight_blocked")
      return
    src, dst = cells
    frame = board.frame
    _LOG.info(
      "move id=%s src=%s dst=%s turn=%s selected_before=%s",
      command.id,
      src,
      dst,
      frame.turn,
      frame.selected,
    )
    point = frame.skip if src < 0 else _cell_point(frame, src, board.shot.bounds)
    if src >= 0 and not win.pointer_at_client_point(board.hwnd, board.shot.bounds, point):
      # QQ drops a press that arrives in the same instant as the jump onto the piece when its own
      # frame is slow (VM b, 2026-12-16 01:03: 13 source clicks lost in four minutes). Rest the
      # pointer on the piece until QQ frames it, then press.
      # A fixed pause only: fresh captures here took two seconds on a slow VM and let the order lapse.
      if self.permitted(command) and win.move_client_pointer(board.hwnd, board.shot.bounds, point):
        time.sleep(0.12)
    if not self.click(command, board, point):
      _LOG.info("move id=%s source_click_blocked %s", command.id,
                win.hit_report(board.hwnd, board.shot.bounds, point))
      self.finish(command, "blocked", "source_click_blocked")
    elif src < 0:
      self.finish(command, "applied")
    else:
      now = time.monotonic()
      self.active = _Active(
        command,
        board.identity,
        move=_Move(frame, src, dst, now + 0.10, now + 0.85),
        input_started=True,
      )

  def board_partner(self, command, board):
    return self.board_account(command, board, (0.334, 0.20))

  def clear_piece_tooltip(self, command, board):
    bounds = board.shot.bounds
    neutral = round(bounds.width * 0.08), round(bounds.height * 0.13)
    return self.permitted(command) and win.move_client_pointer(board.hwnd, bounds, neutral)

  def board_account(self, command, board, position):
    if (
      not board.desktop
      or not board.frame
      or not board.frame.setting_up
      or board.frame.match_started
      or not self.permitted(command)
    ):
      return None
    bounds = board.shot.bounds
    previous = win.board_player_menu(board.hwnd)
    if previous and not win.close_board_menu(board.hwnd, previous[0]):
      _LOG.info("Avatar lookup at %s blocked by previous QQ menu", position)
      return None
    point = round(bounds.width * position[0]), round(bounds.height * position[1])
    if (
      win.submit_client_click(board.hwnd, bounds, point, right_button=True)
      is not win.ClickResult.QUEUED
    ):
      return None
    deadline = time.monotonic() + 0.6
    while time.monotonic() < deadline:
      popup = win.board_player_menu(board.hwnd)
      if popup:
        menu, label = popup
        if not win.close_board_menu(board.hwnd, menu):
          _LOG.info("Avatar lookup at %s could not dismiss QQ menu", position)
          return None
        ids = re.findall(r"\[([1-9][0-9]{4,11})\]", label)
        if len(ids) == 1:
          _LOG.info("Board avatar at %s partner_match=%s", position, int(ids[0]) == self.config.peer_id)
          return int(ids[0])
        return None
      time.sleep(0.035)
    return None

  def start_formation(self, command, board):
    frame = board.frame
    layout = command.args.get("layout")
    if (
      set(command.args) != {"layout"}
      or not isinstance(layout, (tuple, list))
      or len(layout) != 25
      or any(type(kind) is not int or not 0 <= kind <= 11 for kind in layout)
    ):
      self.finish(command, "failed")
      return
    current = (
      visible_layout(frame)
      if (
        board.source == "desktop"
        and frame
        and frame.setup_editable
        and frame.setting_up
        and not frame.match_started
        and not frame.spectating
      )
      else None
    )
    if current is None:
      reason = "layout_unreadable"
      if board.source != "desktop":
        reason = "foreground_required"
        if board.hwnd and self.permitted(command) and win.dismiss_encoding_warning(board.hwnd):
          reason = "encoding_notice_closed"
          win.activate_window(board.hwnd)
      self.finish(command, "blocked", reason)
      return
    try:
      formation = FormationChange(current, tuple(layout), time.monotonic())
    except ValueError:
      self.finish(command, "failed")
      return
    self.active = _Active(command, board.identity, formation=formation)

  def advance(self):
    if not self.active:
      return
    active = self.active
    command = active.command
    if not self.permitted(command):
      self.interrupt(
        active,
        "stale" if time.time() > command.until else "blocked",
        "expired" if time.time() > command.until else "lease_lost",
      )
      return
    board = self.board()
    self.sample(board)
    if (
      active.move
      and (board.hwnd, board.pid) == active.identity[:2]
      and not board.desktop
      and not board.dialog
      and not board.owner
    ):
      if not active.input_suspended:
        _LOG.info("move id=%s input_suspended cause=foreground_lost", command.id)
      active.input_suspended = True
      active.move.aimed = False
      active.move.selection_seen_at = None
      self.reclaim_board(board.hwnd, "move id=" + command.id)
      return
    if board.identity != active.identity or board.dialog is not None:
      self.interrupt(active, "stale", "dialog_open" if board.dialog else "capture_changed")
      return
    if active.move:
      if board.piece_tooltip:
        active.move.selection_seen_at = None
        if not active.move.tooltip_cleared:
          _LOG.info("move id=%s clearing piece tooltip before verifying source", command.id)
        if self.clear_piece_tooltip(command, board):
          active.move.tooltip_cleared = True
          active.move.aimed = False
        return
      if active.input_suspended:
        _LOG.info("move id=%s foreground_restored checking_board_and_selection", command.id)
        active.input_suspended = False
      self.advance_move(active, board)
    elif active.formation:
      self.advance_formation(active, board)

  def observe_move_selection(self, board):
    active = self.active
    if not active or not active.move or not active.move.aimed:
      return
    move = active.move
    move.selection_seen_at = None
    frame = board.frame
    now = time.monotonic()
    if (board.identity != active.identity or not board.desktop or board.dialog or board.piece_tooltip
        or now < move.next_check or not _own_turn(frame)
        or not win.pointer_at_client_point(board.hwnd, board.shot.bounds, _cell_point(frame, move.destination, board.shot.bounds))):
      return
    if ((frame.selected == move.source and _move_board_readable(frame) and _lit_source_equal(move.before, frame, move.source))
        or (frame.selected in (None, move.source)
            and _board_frame_equal(move.before, frame, hidden_source=move.source))):
      move.selection_seen_at = now

  def advance_move(self, active, board):
    move = active.move
    command = active.command
    now = time.monotonic()
    if now < move.next_check:
      return
    frame = board.frame
    if not _own_turn(frame):
      # One frame can miss the skip button or the clock while the selected piece blinks.
      if move.turn_lost_at is None:
        move.turn_lost_at = now
      if now - move.turn_lost_at < _TURN_LOSS_SECONDS:
        return
      self.interrupt(active, "stale", "turn_changed_before_destination")
      return
    move.turn_lost_at = None
    same = _lit_source_equal(move.before, frame, move.source) and _move_board_readable(frame)
    blinking = _board_frame_equal(move.before, frame, hidden_source=move.source)
    if not same and not blinking:
      self.interrupt(active, "stale", "board_changed_before_destination")
      return
    bounds = board.shot.bounds
    point = _cell_point(frame, move.destination, bounds)
    selected = (blinking and frame.selected in (None, move.source)) or frame.selected == move.source
    # Only a selected piece goes dark in place. Once seen, a lit frame without QQ's white box is
    # the other half of the same blink (VM b, 2026-12-16 13:12: the second click cancelled it).
    move.dark_seen = move.dark_seen or (blinking and not same)
    # QQ's white box blinks too: a source boxed before the pointer moved and unboxed once it rests on
    # the target is still selected (a 07:41, b 08:14 on 2026-12-17: the retry click cancelled it).
    move.box_seen = move.box_seen or (frame.selected == move.source and same)
    selected = selected or ((move.dark_seen or move.box_seen) and move.aimed
                            and frame.selected in (None, move.source) and same)
    displaced = move.aimed and not win.pointer_at_client_point(board.hwnd, bounds, point)
    # Each look at the board while the selection is awaited, for the client log.
    move.trace.append("%.2f:%s/%s%s%s" % (
      move.retry_at - now, frame.selected, "b" if blinking else "", "s" if same else "", "a" if move.aimed else ""))
    del move.trace[:-16]
    if displaced or (not move.aimed and not move.tooltip_cleared):
      if displaced:
        move.selection_seen_at = None
        move.aim_failures += 1
      if move.aim_failures > 2:
        self.interrupt(active, "blocked", "pointer_blocked_before_destination")
        return
      if self.permitted(command) and win.move_client_pointer(board.hwnd, bounds, point):
        move.aimed = True
        move.next_check = now + 0.10
        move.retry_at = now + 0.85
      else:
        move.aim_failures += 1
        move.aimed = False
        move.tooltip_cleared = False
        move.selection_seen_at = None
        move.next_check = now + 0.10
    elif selected or (move.aimed and frame.selected is None and move.selection_seen_at is not None
                      and now - move.selection_seen_at <= 0.35):
      submitted = self.click(command, board, point)
      self.finish(
        command,
        "applied" if submitted else "failed",
        "destination_submitted" if submitted else "destination_blocked",
      )
    elif now >= move.retry_at:
      if move.retried or not self.click(command, board, _cell_point(frame, move.source, board.shot.bounds)):
        _LOG.info("move id=%s source_unconfirmed looks=%s", command.id, " ".join(move.trace))
        self.finish(command, "failed", "source_unconfirmed")
      else:
        move.retried = True
        move.dark_seen = move.box_seen = False
        move.selection_seen_at = None
        _LOG.info("move id=%s retry_source reason=selection_not_seen looks=%s", command.id, " ".join(move.trace))
        move.trace.clear()
        move.aimed = False
        move.next_check = now + 0.10
        move.retry_at = now + 0.85

  def advance_formation(self, active, board):
    frame = board.frame
    command = active.command
    if not frame or not frame.setup_editable or not frame.setting_up or frame.match_started:
      self.interrupt(active, "stale", "setup_changed")
      return
    hwnd, bounds = board.hwnd, board.shot.bounds
    formation = active.formation

    def click(point):
      submitted = self.click(command, board, point)
      active.input_started = active.input_started or submitted
      return submitted

    step = formation.progress
    formation.advance(
      frame,
      time.monotonic(),
      click,
      lambda point: self.permitted(command) and win.move_client_pointer(hwnd, bounds, point),
      lambda point: win.pointer_at_client_point(hwnd, bounds, point),
    )
    if step != formation.progress or formation.done:
      _LOG.info(
        "form id=%s phase=%s remaining=%d selected=%s",
        command.id,
        *formation.progress,
        frame.selected,
      )
    if formation.done:
      if visible_layout(frame) != formation.target:
        _LOG.info(
          "form id=%s unfinished reason=%s step=%s bounds=%s evidence=[%s] %s", command.id, formation.reason,
          formation._remaining[0] if formation._remaining else None, bounds.bbox,
          getattr(formation, "evidence", None), win.foreground_report(hwnd),
        )
      self.finish(
        command,
        "applied" if visible_layout(frame) == formation.target else "failed",
        formation.reason,
      )


def run_client(config: AutomationConfig, transport, *, dry_run=False, title=None, interval=0.12):
  """Run a capture-only QQ client with local pause/exit and expiring input commands."""
  if sys.platform != "win32":
    raise OSError("QQ Remote Client requires Windows")
  win.enable_dpi_awareness()
  directory = Path(os.environ.get("LOCALAPPDATA", ".")) / "DeepJunqi"
  directory.mkdir(exist_ok=True, parents=True)
  handler = RotatingFileHandler(
    directory / "client-events.log",
    maxBytes=1000000,
    backupCount=3,
    encoding="ascii",
    errors="backslashreplace",
  )
  handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
  _LOG.addHandler(handler)
  _LOG.setLevel(logging.INFO)
  client = _Client(config, dry_run=dry_run, title=title)
  session = uuid4().hex
  seq = 0
  previous = None

  def sync(view):
    nonlocal seq
    seq += 1
    report = Report(
      view.stamp, view.lobby.observation, view.board.frame, view.flags, client.ack, client.seat_left
    )
    packet = encode_report(report, account_ids={client.config.own_id, client.config.peer_id})
    command, lease = _response(transport.sync(session, seq, packet))
    client.last_link = time.monotonic()
    client.set_lease(lease)
    return command

  print("QQ Remote Client. F8 pauses or resumes. F10 exits.", flush=True)
  try:
    while not client.stopped:
      started = time.monotonic()
      client.keys()
      if client.stopped:
        break
      view = client.observe()
      client.observe_move_selection(view.board)
      client.watch_turn(view.board)
      evidence = (
        view.lobby.observation.phase.value,
        view.board.hwnd,
        view.board.source,
        bool(view.board.frame and view.board.frame.setup_editable),
        client.seat_receipt and client.seat_receipt[1:3],
        client.seated_window,
      )
      if evidence != previous:
        _LOG.info(
          "phase=%s board=%s source=%s setup=%s selected_seat=%s confirmed_window=%s", *evidence
        )
        previous = evidence
      try:
        command = sync(view)
      except (OSError, ValueError):
        command = None
        client.last_link = float("-inf")
        client.set_lease(None)
      if command is not None:
        client.dispatch(command, view)
      if client.stopped:
        if command is not None and command.kind == "stop" and client.ack is not None:
          try:
            sync(client.observe())
          except (OSError, ValueError):
            pass
        break
      client.advance()
      time.sleep(max(0.0, interval - (time.monotonic() - started)))
  finally:
    _LOG.removeHandler(handler)
    handler.close()
    client.lobby_pool.shutdown(wait=False, cancel_futures=True)
    client.capture.close()
    client.lobby_adapter.capture.close()
    client.lobby_adapter.modal_capture.close()
  return 0
