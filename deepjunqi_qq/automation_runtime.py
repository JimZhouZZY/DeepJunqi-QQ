"""Join the lobby workflow to independently captured board evidence."""

import json
from dataclasses import dataclass, replace
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread

from .automation import (
  Action,
  Automation,
  AutomationConfig,
  Blocker,
  Formation,
  History,
  Observation,
  Phase,
)
from .coordination import CoordinatorClient, CoordinatorConfig, Location


def read_config(path):
  data = json.loads(path.read_text(encoding="utf-8-sig"))
  if not isinstance(data, dict) or data.keys() - {
    "own_id",
    "peer_id",
    "bootstrap",
    "room_name",
    "coordinator",
  }:
    raise ValueError("Supported configuration fields: own_id, peer_id, bootstrap, room_name, coordinator")
  if not {"own_id", "peer_id"} <= data.keys():
    raise ValueError("Configuration requires own_id and peer_id")
  own_id, peer_id = data["own_id"], data["peer_id"]
  bootstrap = data.get("bootstrap", True)
  room_name = data.get("room_name", "华山论剑2")
  if (
    type(own_id) is not int
    or type(peer_id) is not int
    or min(own_id, peer_id) <= 0
    or own_id == peer_id
    or type(bootstrap) is not bool
  ):
    raise ValueError("own_id and peer_id must be distinct positive QQ account IDs. bootstrap must be a boolean")
  if not isinstance(room_name, str) or not room_name.strip() or not room_name.isprintable():
    raise ValueError("room_name must match the full room name shown in the QQ lobby")
  coordinator = None
  if "coordinator" in data:
    options = data["coordinator"]
    if (
      not isinstance(options, dict)
      or options.keys() != {"url", "key_file"}
      or any(not isinstance(value, str) or not value.strip() for value in options.values())
    ):
      raise ValueError("coordinator requires url and key_file")
    key_file = path.parent / Path(options["key_file"])
    coordinator = CoordinatorConfig(options["url"], key_file.resolve())
  return AutomationConfig(
    own_id=own_id,
    peer_id=peer_id,
    room_name=room_name.strip(),
    bootstrap=bootstrap,
    coordinator=coordinator,
  )


def _local_location(observation, config):
  if (
    type(observation.own_id) is not int
    or observation.own_id != config.own_id
    or observation.game_name != config.game_name
    or observation.room_name != config.room_name
    or observation.blocker is not None
    or observation.phase not in (Phase.ROOM, Phase.TABLE)
  ):
    return None
  try:
    room_location = Location(observation.room_name)
  except ValueError:
    return None
  if observation.phase is Phase.TABLE:
    seats = [
      (table, seat)
      for table in observation.tables
      for seat, account in enumerate(table.seats)
      if account == config.own_id
    ]
    if len(seats) == 1:
      table, seat = seats[0]
      if table.id == observation.table_id and not table.active:
        try:
          return Location(observation.room_name, table.id, seat)
        except ValueError:
          pass
  return room_location


@dataclass(frozen=True)
class BoardEvidence:
  hwnd: int | None
  active: bool = False
  reliable: bool = False
  fresh: bool = False
  setup: bool = False
  editable: bool = False
  settled: bool = False
  ready_available: bool = False
  result_ack_available: bool = False
  resign_available: bool = False
  resign_confirm_available: bool = False
  history_interrupted: bool = False


class LobbyWorker:
  """Isolate slow UI Automation reads from the screen capture loop."""

  def __init__(self, adapter, *, inspect_visual=False):
    self.adapter = adapter
    self.inspect_visual = inspect_visual
    self.visual_diagnostics = None
    self.output = SimpleQueue()
    self.busy = False
    self.permitted = Event()

  def set_input(self, permitted):
    if permitted:
      self.permitted.set()
    else:
      self.permitted.clear()

  def start(self, snapshot=None, decision=None):
    if self.busy:
      return False
    self.busy = True

    def run():
      try:
        if decision is None:
          snapshot = self.adapter.observe()
          self.visual_diagnostics = (
            self._inspect_visual(snapshot.hwnd) if self.inspect_visual and snapshot.hwnd else None
          )
          self.output.put((None, snapshot, ""))
        else:
          sent = self.adapter.apply(
            snapshot, decision, permitted=self.permitted.is_set, activate=True
          )
          self.output.put((decision, sent, ""))
      except Exception as error:
        self.output.put((decision, None, f"大厅控件读取或提交失败 · {error}"))

    Thread(target=run, daemon=True, name="qq-lobby-ui").start()
    return True

  @staticmethod
  def _inspect_visual(hwnd):
    from .lobby_diagnostics import inspect_frame
    from .windows import capture

    try:
      shot = capture(hwnd)
      return inspect_frame(shot.rgb) if shot is not None else None
    except (OSError, RuntimeError, ValueError):
      return {"lobby_screen_error": True}

  def poll(self):
    try:
      result = self.output.get_nowait()
    except Empty:
      return None
    self.busy = False
    return result


class _LocationExchange:
  """Renew position hints independently of lobby input and board capture."""

  INTERVAL = 1.25
  MAX_AGE = 3.0

  def __init__(self, client):
    self.client = client
    self.results = SimpleQueue()
    self.pending = False
    self.position = None
    self.peer = None
    self.connected = False
    self.next_exchange = 0.0
    self.last_reply = None

  def tick(self, position, now):
    try:
      peer, connected = self.results.get_nowait()
    except Empty:
      pass
    else:
      self.pending = False
      self.peer, self.connected = peer, connected
      self.last_reply = now

    if not self.pending and (position != self.position or now >= self.next_exchange):
      self.position = position
      self.pending = True
      self.next_exchange = now + self.INTERVAL

      def exchange():
        try:
          self.results.put((self.client.exchange(position), True))
        except OSError:
          self.results.put((None, False))

      Thread(target=exchange, daemon=True, name="qq-room-coordinator").start()

    if self.last_reply is None or now - self.last_reply > self.MAX_AGE:
      self.peer, self.connected = None, False
    return self.peer


class MatchAutomation:
  """Keep table and OBS continuity independent of lobby redraws and retries."""

  LOST_GRACE = 12.0
  SNAPSHOT_TTL = 3.0
  LOBBY_POLL = 0.65
  LOBBY_ACTIONS = frozenset(
    {Action.OPEN_GAME, Action.JOIN_ROOM, Action.SIT, Action.LEAVE_TABLE, Action.RETURN_ROOM}
  )

  def __init__(self, config, adapter, *, dry_run=False):
    self.workflow = Automation(config)
    self.worker = LobbyWorker(adapter, inspect_visual=dry_run)
    self.location_exchange = None
    if config.coordinator is not None:
      member = "a" if config.own_id < config.peer_id else "b"
      self.location_exchange = _LocationExchange(
        CoordinatorClient(config.coordinator, member=member)
      )
    self.dry_run = dry_run
    self.running = True
    self.snapshot = None
    self.snapshot_at = self.next_poll = self.next_focus = 0.0
    self.match_number = 0
    self.match_window = None
    self.match_table = None
    self.match_observation = None
    self.table_proof = None
    self.table_proof_at = 0.0
    self.setup_key = None
    self.setup_since = None
    self.departure_reads = 0
    self.history_seconds = 0.0
    self.last_bad_frame = None
    self.formation = Formation.UNKNOWN
    self.detail = "正在读取 QQ 游戏大厅"
    self.diagnostics = None

  def set_running(self, running):
    self.running = running
    if not running:
      self.worker.set_input(False)

  def report_input(self, decision, submitted):
    self.workflow.report_input(decision, submitted)

  def formation_result(self, succeeded):
    self.formation = Formation.VERIFIED if succeeded else Formation.FAILED

  def formation_started(self):
    self.formation = Formation.APPLYING

  def focus_due(self, now):
    if self.running and not self.dry_run and now >= self.next_focus:
      self.next_focus = now + 1.5
      return True
    return False

  def _history(self, board, now):
    if board.fresh and board.reliable and board.history_interrupted:
      if self.last_bad_frame is not None:
        gap = now - self.last_bad_frame
        if gap <= 1.0:
          self.history_seconds += gap
      self.last_bad_frame = now
      return History.LOST if self.history_seconds >= self.LOST_GRACE else History.UNCERTAIN
    self.last_bad_frame = None
    if board.reliable and not board.history_interrupted:
      self.history_seconds = 0.0
      return History.OK
    return History.UNCERTAIN

  def _end_match(self):
    self.workflow.end_match(str(self.match_number))
    self.match_window = self.match_table = self.match_observation = None
    self.table_proof = None
    self.setup_key = self.setup_since = None
    self.departure_reads = 0
    self.history_seconds = 0.0
    self.last_bad_frame = None
    self.formation = Formation.UNKNOWN

  def tick(self, board, now):
    polled = self.worker.poll()
    worker_detail = ""
    if polled is not None:
      decision, result, worker_detail = polled
      if decision is None:
        self.snapshot = result
        self.snapshot_at = now
        self.diagnostics = result.diagnostics if result is not None else None
        pixels = getattr(self.worker, "visual_diagnostics", None)
        if self.diagnostics is not None and pixels is not None:
          self.diagnostics = {**self.diagnostics, **pixels}
      else:
        self.report_input(decision, bool(result))
        self.snapshot = None
    snapshot = self.snapshot if now - self.snapshot_at <= self.SNAPSHOT_TTL else None
    lobby = snapshot.observation if snapshot is not None else Observation(Phase.UNKNOWN)
    recoverable_prompt = lobby.blocker is not None and lobby.return_available
    reconnecting_match = (
      self.match_window is not None
      and not board.active
      and lobby.blocker is Blocker.RECONNECT
      and lobby.return_available
      and lobby.own_id == self.workflow.config.own_id
    )
    if self.match_window is not None:
      related = board.hwnd == self.match_window
      if related and board.setup:
        if self.setup_since is None:
          self.setup_since = now
        elif now - self.setup_since >= 0.22:
          self._end_match()
          self.snapshot = snapshot = None
          lobby = Observation(Phase.UNKNOWN)
      elif polled is not None and polled[0] is None:
        returned = lobby.own_id == self.workflow.config.own_id and (
          not related
          and (
            lobby.phase in {Phase.HALL, Phase.GAME, Phase.ROOM}
            or lobby.phase is Phase.TABLE
            and board.setup
          )
          or not board.active
          and lobby.blocker in {Blocker.KICKED, Blocker.TIMEOUT}
          and lobby.return_available
        )
        self.departure_reads = self.departure_reads + 1 if returned else 0
        if self.departure_reads >= 2:
          self._end_match()
      else:
        self.setup_since = None

    if board.active and self.match_window is None:
      if (
        lobby.phase is Phase.UNKNOWN
        and self.table_proof is not None
        and self.table_proof[0] == board.hwnd
        and now - self.table_proof_at <= 5.0
      ):
        lobby = self.table_proof[1]
      self.match_number += 1
      self.match_window = board.hwnd
      self.match_table = lobby.table_id if lobby.phase is Phase.TABLE else None
      self.match_observation = lobby if self.match_table is not None else Observation(Phase.UNKNOWN)
      self.formation = Formation.UNKNOWN

    if self.match_window is not None:
      same_window = board.hwnd == self.match_window
      phase = Phase.RESULT if same_window and board.settled else Phase.MATCH
      observation = replace(
        self.match_observation,
        phase=phase,
        table_id=self.match_table,
        match_id=str(self.match_number),
        blocker=Blocker.RECONNECT if reconnecting_match else None,
        result_ack_available=same_window and board.result_ack_available,
        return_available=reconnecting_match,
        resign_available=same_window and board.resign_available,
        resign_confirm_available=same_window and board.resign_confirm_available,
        history=self._history(board, now) if same_window else History.UNCERTAIN,
      )
    elif lobby.phase is Phase.TABLE:
      setup_key = board.hwnd, lobby.table_id
      if setup_key != self.setup_key:
        self.formation = Formation.UNKNOWN
        self.setup_key = setup_key
      formation = self.formation
      if formation is Formation.UNKNOWN and board.editable:
        formation = Formation.EDITABLE
      observation = replace(
        lobby,
        ready_available=board.editable and board.ready_available,
        formation=formation,
      )
    elif (board.setup or board.settled) and not recoverable_prompt:
      observation = Observation(Phase.UNKNOWN)
    else:
      observation = lobby
      if lobby.phase in {Phase.HALL, Phase.GAME, Phase.ROOM}:
        self.setup_key = None
        self.formation = Formation.UNKNOWN

    peer_hint = None
    if self.location_exchange is not None:
      advertise = (
        self.running and not self.dry_run and self.match_window is None and not board.settled
      )
      local = _local_location(lobby, self.workflow.config) if advertise else None
      peer_hint = self.location_exchange.tick(local, now)
      if observation.phase is Phase.ROOM:
        observation = replace(observation, peer_hint=peer_hint)
      if self.diagnostics is not None:
        self.diagnostics = {
          **self.diagnostics,
          "coordinator_connected": self.location_exchange.connected,
          "peer_room": peer_hint.room if peer_hint else None,
          "peer_table": peer_hint.table_id if peer_hint else None,
          "peer_seat": peer_hint.seat if peer_hint else None,
        }

    visible_board = board.active or board.setup or board.settled
    self.worker.set_input(
      self.running
      and not self.dry_run
      and (
        reconnecting_match
        or self.match_window is None
        and (not visible_board or observation.phase is Phase.TABLE or recoverable_prompt)
      )
    )
    decision = self.workflow.update(
      observation, now, input_enabled=self.running and not self.dry_run
    )
    if decision.allow_setup and board.setup and lobby.phase is Phase.TABLE and snapshot is not None:
      self.table_proof = board.hwnd, lobby
      self.table_proof_at = self.snapshot_at
    elif lobby.phase in {Phase.HALL, Phase.GAME, Phase.ROOM} or (
      lobby.phase is Phase.TABLE
      and self.table_proof is not None
      and polled is not None
      and polled[0] is None
      and snapshot is not None
      and snapshot.pair is None
    ):
      self.table_proof = None
    self.detail = worker_detail or decision.detail
    if snapshot is not None and self.match_window is None and decision.action is None:
      self.detail = f"{snapshot.detail} · {decision.detail}" if decision.detail else snapshot.detail
    if self.location_exchange is not None and self.match_window is None:
      if not self.location_exchange.connected:
        self.detail += " · 中转未连接"
      elif peer_hint is None:
        self.detail += " · 中转已连接，等待对方位置"
      elif peer_hint.table_id is None:
        self.detail += f" · 对家报告在{peer_hint.room}"
      elif decision.action is not None or not decision.detail.startswith("Partner reported table "):
        side = "北东南西"[peer_hint.seat]
        self.detail += f" · 对家报告在{peer_hint.room}第 {peer_hint.table_id} 桌{side}席"
    if not self.running or self.dry_run:
      prefix = "协同已暂停" if not self.running else "只读预检"
      self.detail = f"{prefix} · {self.detail}"
    if (
      decision.action in self.LOBBY_ACTIONS
      and self.worker.permitted.is_set()
      and snapshot is not None
      and self.worker.start(snapshot, decision)
    ):
      self.next_poll = now + self.LOBBY_POLL
    elif decision.action in self.LOBBY_ACTIONS:
      self.report_input(decision, False)
    if now >= self.next_poll and (
      self.match_window is None or board.hwnd != self.match_window or not board.active
    ):
      if self.worker.start():
        self.next_poll = now + self.LOBBY_POLL
    game_input = (
      decision.allow_play
      and self.running
      and not self.dry_run
      and board.hwnd == self.match_window
      and observation.phase is Phase.MATCH
    )
    return decision, game_input
