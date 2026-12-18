"""根据已核实的界面状态协调两席自动对局。"""

from dataclasses import dataclass, replace
from enum import Enum
from math import isfinite
from typing import TYPE_CHECKING

if TYPE_CHECKING:
  from .coordination import CoordinatorConfig, Location


class Phase(Enum):
  UNKNOWN = "unknown"
  HALL = "hall"
  GAME = "game"
  ROOM = "room"
  TABLE = "table"
  MATCH = "match"
  RESULT = "result"


class Blocker(Enum):
  FULL = "full"
  KICKED = "kicked"
  TIMEOUT = "timeout"
  RECONNECT = "reconnect"
  OCCLUDED = "occluded"
  VM_WARNING = "vm-warning"


class Formation(Enum):
  UNKNOWN = "unknown"
  EDITABLE = "editable"
  APPLYING = "applying"
  VERIFIED = "verified"
  FAILED = "failed"


class History(Enum):
  OK = "ok"
  UNCERTAIN = "uncertain"
  LOST = "lost"


class Action(Enum):
  OPEN_GAME = "open-game"
  JOIN_ROOM = "join-room"
  SIT = "sit"
  INSPECT_SEAT = "inspect-seat"
  PAGE_UP = "tables-page-up"
  PAGE_DOWN = "tables-page-down"
  LEAVE_TABLE = "leave-table"
  LEAVE_ROOM = "leave-room"
  FORM = "form"
  READY = "ready"
  ACK_RESULT = "ack-result"
  RETURN_ROOM = "return-room"
  SURRENDER = "surrender"
  CONFIRM_SURRENDER = "confirm-surrender"


@dataclass(frozen=True, slots=True)
class AutomationConfig:
  own_id: int
  peer_id: int
  room_name: str
  game_name: str = "四国军棋"
  bootstrap: bool = False
  stabilize: float = 0.22
  retry_interval: float = 1.5
  max_attempts: int = 3
  bootstrap_wait: float = 20.0
  surrender_delay: float = 2.0
  confirmation_timeout: float = 6.0
  coordinator: "CoordinatorConfig | None" = None
  confirm_each_match: bool = False
  auto_surrender: bool = True

  def __post_init__(self):
    if (
      any(type(account) is not int or account <= 0 for account in (self.own_id, self.peer_id))
      or self.own_id == self.peer_id
    ):
      raise ValueError("The two QQ account IDs must be distinct positive integers")
    if not self.room_name.strip() or not self.game_name.strip():
      raise ValueError("Game and room names must not be empty")
    timings = (
      self.stabilize,
      self.retry_interval,
      self.bootstrap_wait,
      self.surrender_delay,
      self.confirmation_timeout,
    )
    if (
      any(not isfinite(t) or t <= 0 for t in timings)
      or type(self.max_attempts) is not int
      or self.max_attempts < 1
    ):
      raise ValueError("Wait intervals and retry limits must be positive")


@dataclass(frozen=True, slots=True)
class Table:
  id: str
  # 北、东、南、西；None 表示身份或状态待核实，0 表示已确认空座。
  seats: tuple[int | None, int | None, int | None, int | None]
  active: bool = False

  def __post_init__(self):
    if not isinstance(self.id, str) or not self.id or len(self.seats) != 4:
      raise ValueError("A table must have an ID and four seats ordered north, east, south, west")
    if any(seat is not None and (type(seat) is not int or seat < 0) for seat in self.seats):
      raise ValueError("A seat must contain a positive account ID, 0, or None")


@dataclass(frozen=True, slots=True)
class Observation:
  phase: Phase
  own_id: int | None = None
  game_name: str | None = None
  room_name: str | None = None
  games: tuple[str, ...] = ()
  rooms: tuple[str, ...] = ()
  tables: tuple[Table, ...] = ()
  tables_complete: bool = False
  table_id: str | None = None
  blocker: Blocker | None = None
  match_id: str | None = None
  formation: Formation = Formation.UNKNOWN
  ready_available: bool = False
  own_ready: bool = False
  result_ack_available: bool = False
  return_available: bool = False
  resign_available: bool = False
  resign_confirm_available: bool = False
  history: History = History.OK
  peer_hint: "Location | None" = None
  # Assigned by the server after both authenticated clients independently see an empty table.
  shared_empty_table: str | None = None
  own_surrender_prompt_verified: bool = False


@dataclass(frozen=True, slots=True)
class Decision:
  action: Action | None = None
  detail: str = ""
  table_id: str | None = None
  seat: int | None = None
  match_id: str | None = None
  allow_play: bool = False
  allow_setup: bool = False
  allow_dialog: bool = False
  serial: int | None = None


@dataclass(slots=True)
class _Attempt:
  count: int
  requested: float
  submitted: bool = True


_RECOVERABLE = {
  Blocker.FULL,
  Blocker.KICKED,
  Blocker.TIMEOUT,
  Blocker.RECONNECT,
  Blocker.VM_WARNING,
}
_ONCE_SUBMITTED = {Action.FORM, Action.SURRENDER, Action.CONFIRM_SURRENDER}
_REPEATABLE = {
  Action.FORM,
  Action.OPEN_GAME,
  Action.JOIN_ROOM,
  Action.SIT,
  Action.LEAVE_TABLE,
  Action.RETURN_ROOM,
  Action.READY,
}


class Automation:
  """只提交稳定观测支持的下一动作，观察实际界面核对后果。"""

  def __init__(self, config: AutomationConfig):
    self.config = config
    self._last: Observation | None = None
    self._last_at: float | None = None
    self._seen_at = 0.0
    self._input_enabled = True
    self._last_command: tuple[int, _Attempt] | None = None
    self._serial = 0
    self._attempts: dict[tuple, _Attempt] = {}
    self._paired_table: str | None = None
    self._paired_seat: int | None = None
    self._setup_table: str | None = None
    self._setup_paired = False
    self._formation_failed = False
    self._bootstrap: tuple[str, _Attempt] | None = None
    self._active = False
    self._active_table: str | None = None
    self._active_match: str | None = None
    self._active_pair = False
    self._active_seat: int | None = None
    self._last_result: tuple[str, str] | None = None
    self._result_allowed = False
    self._lost_since: float | None = None

  def report_input(self, decision: Decision, submitted: bool):
    """输入层可报告按键未提交，之后同一动作才允许按间隔重试。"""
    if self._last_command is not None and decision.serial == self._last_command[0]:
      self._last_command[1].submitted = submitted
      self._last_command = None

  def end_match(self, match_id: str | None) -> bool:
    """只在调用方已用可见结算、布阵或大厅验证本局结束时解除对局锁。"""
    if not self._active or self._active_match != match_id:
      return False
    self._last_result = self._active_table, self._active_match
    self._result_allowed = self._active_pair
    self._active = self._active_pair = False
    self._active_table = self._active_match = self._paired_table = self._setup_table = None
    self._active_seat = self._paired_seat = None
    self._formation_failed = self._setup_paired = False
    self._bootstrap = self._last_command = self._lost_since = None
    self._attempts.clear()
    return True

  def _issue(self, action, now, *, detail, table_id=None, seat=None, match_id=None, target=None):
    key = action, table_id, seat, match_id, target
    attempt = self._attempts.get(key)
    if attempt is not None:
      if action in _ONCE_SUBMITTED and attempt.submitted:
        return Decision(detail="Action submitted. Waiting for QQ to confirm")
      if attempt.count >= self.config.max_attempts and action not in _REPEATABLE:
        return Decision(detail="Retry limit reached without confirming the action")
      delay = self.config.retry_interval * 2 ** (attempt.count - 1)
      if now - attempt.requested < delay:
        return Decision(detail="Waiting for QQ to confirm the action")
    if not self._input_enabled:
      return Decision(action, detail, table_id, seat, match_id)
    count = 1 if attempt is None else min(attempt.count + 1, self.config.max_attempts)
    attempt = _Attempt(count, now)
    self._attempts[key] = attempt
    self._serial += 1
    self._last_command = self._serial, attempt
    if action is Action.SIT and target == "bootstrap":
      self._bootstrap = table_id, attempt
    return Decision(action, detail, table_id, seat, match_id, serial=self._serial)

  def _locations(self, observation):
    config = self.config
    own, peer = [], []
    for table in observation.tables:
      for seat, account in enumerate(table.seats):
        if account == config.own_id:
          own.append((table, seat))
        if account == config.peer_id:
          peer.append((table, seat))
    ambiguous = (
      len(own) > 1
      or len(peer) > 1
      or len({table.id for table in observation.tables}) != len(observation.tables)
    )
    if ambiguous:
      return None
    return own[0] if own else (None, None), peer[0] if peer else (None, None)

  def _pair(self, observation, locations):
    if locations is None:
      return False
    (table, own), (peer_table, peer) = locations
    return (
      table is not None
      and table.id == observation.table_id
      and peer_table == table
      and peer == (own + 2) % 4
    )

  def _begin_match(self, observation):
    self._active = True
    self._active_table = observation.table_id
    self._active_match = observation.match_id
    self._active_pair = self._active_table is not None and self._active_table == self._paired_table
    self._active_seat = self._paired_seat if self._active_pair else None

  def _during_match(self, observation, now):
    table = observation.table_id
    match = observation.match_id
    if not self._active:
      if self._last_result == (table, match):
        return Decision(detail="Waiting for the next match")
      self._begin_match(observation)
    if observation.own_id is not None and (
      type(observation.own_id) is not int or observation.own_id != self.config.own_id
    ):
      self._active_pair = False
    if observation.game_name not in (None, self.config.game_name) or (
      observation.room_name not in (None, self.config.room_name)
    ):
      self._active_pair = False
    if table != self._active_table:
      return Decision(detail="Waiting to verify the table for this match")
    if self._active_match is None and match:
      self._active_match = match
    if match != self._active_match or not match or not self._active_pair:
      return Decision(detail="The opposing seat or match ID has not been verified")
    locations = self._locations(observation)
    seats = next((item.seats for item in observation.tables if item.id == table), None)
    own = self._active_seat
    mismatch = (
      seats is not None
      and own is not None
      and (
        seats[own] not in (None, self.config.own_id)
        or seats[(own + 2) % 4] not in (None, self.config.peer_id)
      )
    )
    expected = (own, (own + 2) % 4) if own is not None else (None, None)
    if (
      locations is None
      or mismatch
      or any(
        item is not None and (item.id != table or seat != wanted)
        for (item, seat), wanted in zip(locations, expected)
      )
    ):
      self._active_pair = False
      return Decision(detail="Current table seats differ from the verified seats")
    if (
      observation.blocker is Blocker.RECONNECT
      and observation.return_available
      and observation.own_id == self.config.own_id
    ):
      self._lost_since = None
      return self._issue(
        Action.RETURN_ROOM,
        now,
        detail="Trying to rejoin this match while retaining confirmed OBS history",
        match_id=match,
        target=Blocker.RECONNECT,
      )
    surrender = self._attempts.get((Action.SURRENDER, table, None, match, None))
    dialog_allowed = observation.blocker in (None, Blocker.OCCLUDED)
    if (
      surrender and surrender.submitted
      and now - surrender.requested > self.config.confirmation_timeout
      and observation.blocker is None and not observation.resign_confirm_available
      and observation.history is History.OK
    ):
      # A queued click without a surviving prompt is not a completed surrender.
      for action in (Action.SURRENDER, Action.CONFIRM_SURRENDER):
        self._attempts.pop((action, table, None, match, None), None)
      surrender = None
    if surrender is not None and surrender.submitted:
      if observation.resign_confirm_available and dialog_allowed:
        if observation.own_surrender_prompt_verified or now - surrender.requested <= self.config.confirmation_timeout:
          return self._issue(
            Action.CONFIRM_SURRENDER,
            now,
            detail="Confirming surrender for this match",
            table_id=table,
            match_id=match,
          )
        return Decision(detail="Surrender confirmation timed out. Manual review required")
      return Decision(detail="Surrender requested. Waiting for confirmation in this match")
    if observation.resign_confirm_available:
      return Decision(detail="Detected a surrender prompt initiated outside DeepJunqi")
    if observation.blocker is not None or observation.history is History.UNCERTAIN:
      self._lost_since = None
      return Decision(detail="Waiting to verify the game board", allow_dialog=dialog_allowed)
    if observation.history is not History.LOST:
      self._lost_since = None
      return Decision(
        detail="Verified the partner's seat. Playing this match",
        table_id=table,
        match_id=match,
        allow_play=True,
        allow_dialog=True,
      )
    if self._lost_since is None:
      self._lost_since = now
    if now - self._lost_since >= self.config.surrender_delay and observation.resign_available:
      return self._issue(
        Action.SURRENDER,
        now,
        detail="OBS history cannot be recovered. Ending this match",
        table_id=table,
        match_id=match,
      )
    return Decision(
      detail="Waiting to verify the OBS gap and the Surrender button", allow_dialog=True
    )

  def _room(self, observation, locations, now):
    if locations is None:
      return Decision(detail="Table number or seat identity is ambiguous")
    (own_table, _), (peer_table, peer_seat) = locations
    if own_table is not None or observation.table_id is not None:
      return Decision(detail="Waiting for the table view")
    if peer_table is not None:
      opposite = (peer_seat + 2) % 4
      if peer_table.active or peer_table.seats[opposite] != 0:
        return Decision(detail="Waiting for the seat opposite the partner to become available")
      return self._issue(
        Action.SIT,
        now,
        detail="Taking the seat opposite the verified partner",
        table_id=peer_table.id,
        seat=opposite,
      )
    config = self.config
    hint = observation.peer_hint
    if hint is not None and hint.room == config.room_name and hint.table_id is not None:
      side = ("north", "east", "south", "west")[hint.seat]
      return Decision(
        detail=f"Partner reported table {hint.table_id}, {side} seat. Waiting to verify locally"
      )
    if (
      config.bootstrap
      and config.own_id < config.peer_id
      and (
        observation.shared_empty_table is not None
        or (
          observation.tables_complete
          and all(None not in table.seats for table in observation.tables)
        )
      )
    ):
      empty = sorted(
        table.id
        for table in observation.tables
        if not table.active
        and table.seats == (0, 0, 0, 0)
        and observation.shared_empty_table in (None, table.id)
      )
      if empty:
        return self._issue(
          Action.SIT,
          now,
          detail="Taking a seat at a verified empty table to wait for the partner",
          table_id=empty[0],
          seat=int(empty[0]) % 2 if empty[0].isascii() and empty[0].isdecimal() else 0,
          target="bootstrap",
        )
    return Decision(detail="Waiting for the configured partner to take a seat")

  def _table(self, observation, locations, now):
    if locations is None:
      return Decision(detail="Table number or seat identity is ambiguous")
    (table, own_seat), (peer_table, _) = locations
    table_id = observation.table_id
    if table is None or table.id != table_id or table.active:
      return Decision(detail="Waiting to verify this account's seat and table")
    self._attempts.pop((Action.SIT, table_id, own_seat, None, None), None)
    if self._setup_table != table_id:
      self._setup_table = table_id
      self._formation_failed = False
      self._setup_paired = False
      for key in tuple(self._attempts):
        if key[0] in (Action.FORM, Action.READY):
          del self._attempts[key]
    if not self._pair(observation, locations):
      opposite = table.seats[(own_seat + 2) % 4]
      left_pair = self._setup_paired and opposite not in (None, self.config.peer_id)
      temporary = (
        self._bootstrap is not None
        and self._bootstrap[0] == table_id
        and self._bootstrap[1].submitted
        and now - self._bootstrap[1].requested >= self.config.bootstrap_wait
      )
      if observation.return_available and (left_pair or temporary or peer_table is not None):
        return self._issue(
          Action.LEAVE_TABLE,
          now,
          detail="Returning to the room to verify the partner's seat",
          table_id=table_id,
        )
      return Decision(detail="Waiting for the configured partner to take the opposite seat")
    self._paired_table = table_id
    self._paired_seat = own_seat
    self._setup_paired = True
    if observation.own_ready:
      return Decision(detail="This seat is ready. Waiting for the match to start")
    formed = self._attempts.get((Action.FORM, table_id, None, None, None))
    failure = observation.formation is Formation.FAILED
    if failure and not self._formation_failed and formed is not None:
      formed.submitted = False
    self._formation_failed = failure
    if observation.formation is Formation.VERIFIED and formed is not None and formed.submitted:
      if table.seats[(own_seat + 1) % 4] == table.seats[(own_seat - 1) % 4] == 0:
        return Decision(
          detail="Both partners are seated. Waiting for other players before marking ready"
        )
      if observation.ready_available:
        return self._issue(
          Action.READY, now, detail="Formation verified. Marking ready", table_id=table_id
        )
      return Decision(detail="Waiting for the Ready button")
    if observation.formation in (Formation.EDITABLE, Formation.FAILED):
      return self._issue(
        Action.FORM, now, detail="Switching to a training formation", table_id=table_id
      )
    return Decision(detail="Waiting to verify this match's formation")

  def update(self, observation: Observation, now: float, *, input_enabled=True) -> Decision:
    """每次接收最新观测，返回至多一项操作。now 使用单调时钟秒数。"""
    if not isfinite(now) or self._last_at is not None and now < self._last_at:
      raise ValueError("Observation timestamps must be nondecreasing")
    self._last_at = now
    self._input_enabled = input_enabled
    phase = observation.phase
    exact_own = type(observation.own_id) is int and observation.own_id == self.config.own_id
    table_locations = self._locations(observation) if phase is Phase.TABLE else None
    table_paired = (
      phase is Phase.TABLE
      and exact_own
      and observation.game_name == self.config.game_name
      and observation.room_name == self.config.room_name
      and self._pair(observation, table_locations)
    )
    table_inactive = table_paired and not table_locations[0][0].active
    pair_changed_seat = (
      table_paired and self._paired_seat is not None and self._paired_seat != table_locations[0][1]
    )
    if (
      (phase is Phase.TABLE and not table_paired)
      or (
        not self._active
        and (
          phase in (Phase.HALL, Phase.GAME, Phase.ROOM)
          or observation.own_id is not None
          and not exact_own
        )
      )
      or pair_changed_seat
    ):
      self._paired_table = self._paired_seat = None
    if (
      phase is Phase.MATCH
      and not self._active
      and (observation.table_id, observation.match_id) != self._last_result
    ):
      self._begin_match(observation)
    if observation != self._last:
      self._last = observation
      self._seen_at = now
      if observation.phase is not Phase.MATCH or observation.history is not History.LOST:
        self._lost_since = None
    if now - self._seen_at < self.config.stabilize:
      setup = table_inactive and self._paired_table == observation.table_id and not self._active
      return Decision(
        detail="Waiting for the QQ view to settle",
        allow_setup=setup and observation.blocker is None,
      )

    if phase is Phase.MATCH:
      return self._during_match(observation, now)
    if self._active:
      same = (observation.table_id, observation.match_id) == (
        self._active_table,
        self._active_match,
      )
      if phase is not Phase.RESULT or not same or not observation.match_id:
        return Decision(detail="Waiting to confirm the current match has ended")
      if observation.own_id is not None and not exact_own:
        return Decision(detail="The current QQ account does not match the configuration")
      if observation.blocker is not None:
        return Decision(detail="Waiting to verify the match result screen")
      self.end_match(observation.match_id)
    if phase is Phase.RESULT:
      if (
        self._last_result != (observation.table_id, observation.match_id)
        or not self._result_allowed
      ):
        return Decision(detail="Waiting to verify which match the result belongs to")
      if observation.blocker is not None or observation.own_id is not None and not exact_own:
        return Decision(detail="Waiting to verify the match result and QQ account")
      match = observation.match_id
      if observation.result_ack_available:
        return self._issue(
          Action.ACK_RESULT, now, detail="Acknowledging this match's result", match_id=match
        )
      if observation.return_available:
        return self._issue(
          Action.RETURN_ROOM, now, detail="Returning to the configured room", match_id=match
        )
      return Decision(detail="Waiting for the result screen to close")

    if not exact_own:
      return Decision(detail="Waiting to verify this client's QQ account")
    if observation.blocker is not None:
      if observation.blocker in _RECOVERABLE and observation.return_available:
        return self._issue(
          Action.RETURN_ROOM, now, detail="Reconnecting to the room", target=observation.blocker
        )
      return Decision(detail="The current QQ view requires manual review")

    if phase in (Phase.HALL, Phase.GAME, Phase.ROOM):
      self._paired_table = self._setup_table = self._paired_seat = None
    if phase is Phase.HALL and observation.games.count(self.config.game_name) == 1:
      return self._issue(Action.OPEN_GAME, now, detail="Opening the configured game")
    if observation.game_name != self.config.game_name:
      return Decision(detail="Waiting to verify the game lobby")
    self._attempts.pop((Action.OPEN_GAME, None, None, None, None), None)
    if phase is Phase.GAME and observation.rooms.count(self.config.room_name) == 1:
      return self._issue(Action.JOIN_ROOM, now, detail="Joining the configured room")
    if observation.room_name != self.config.room_name:
      return Decision(detail="Waiting to verify the room")
    self._attempts.pop((Action.JOIN_ROOM, None, None, None, None), None)
    if phase is Phase.ROOM:
      for key in tuple(self._attempts):
        if key[0] in (Action.LEAVE_TABLE, Action.RETURN_ROOM):
          del self._attempts[key]
      return self._room(observation, self._locations(observation), now)
    if phase is Phase.TABLE:
      decision = self._table(observation, table_locations, now)
      return replace(decision, allow_setup=table_inactive and self._paired_table is not None)
    return Decision(detail="Waiting for a recognizable QQ view")
