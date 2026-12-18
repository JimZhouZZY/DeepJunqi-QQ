"""Central coordination using one independent, screen-derived OBS per membership."""

import json
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from random import choice
from threading import Lock
from time import monotonic, strftime, time
from uuid import UUID, uuid4

from junqi import CELLS, Kind, board, deployment_mask, judge

from .__main__ import StableFrames, ready, same_visible_board
from .automation import (
  Action,
  Automation,
  AutomationConfig,
  Blocker,
  Decision,
  Formation,
  History,
  Observation,
  Phase,
)
from .formation import visible_layout
from .remote_protocol import Command, Report
from .tracker import ATTACKER, BOARD, BOTH, QUIET, Tracker, live_seats, next_seat
from .vision import Frame


@dataclass(slots=True)
class _Pending:
  command: Command
  sent: float
  decision: Decision | None
  revoked: bool = False


@dataclass(slots=True)
class _Click:
  attempts: int = 0
  retry_at: float = 0.0

  def sent(self):
    self.attempts += 1
    self.retry_at = float("inf")

  def not_sent(self, now):
    self.retry_at = now + 0.8

  def ready(self, now):
    return self.attempts < 2 and now >= self.retry_at


@dataclass(slots=True)
class _Duel:
  key: tuple[tuple[str, str], tuple[str, str]]
  offerer: str | None = None
  offer: _Click = field(default_factory=_Click)
  accept: _Click = field(default_factory=_Click)
  recipient_seq: int = -1
  valid_until: float = 0.0
  uncertain_until: float = 0.0


@dataclass(slots=True)
class _Member:
  automation: Automation
  tracker: Tracker
  room: str
  table: str | None = None
  stable: StableFrames = field(default_factory=StableFrames)
  session: str | None = None
  retired: set[str] = field(default_factory=set)
  seq: int = -1
  seen: float = -1.0
  lobby: Observation | None = None
  pending: _Pending | None = None
  proof: tuple[Observation, float] | None = None
  match: str | None = None
  match_lobby: Observation | None = None
  match_paired: bool = False
  finish_unpaired: bool = False
  terminal_since: float | None = None
  terminal: bool = False
  flags: frozenset[str] = frozenset()
  reconnect_since: float | None = None
  reconnect: _Click = field(default_factory=_Click)
  duel_frames: int = 0
  duel_seen: float = -100.0
  four_seen: bool = False
  draw_clear_seq: int = -1
  setup_seen: bool = False
  formation: tuple[int, ...] | None = None
  formation_failed: bool = False
  formation_failures: int = 0
  board_summary: dict | None = None
  setup_frame: object | None = None
  recent_frames: deque = field(default_factory=lambda: deque(maxlen=32))
  pending_partner_exit: tuple[int, Frame] | None = None
  interrupted_since: float | None = None
  surrender: str | None = None
  operator_surrender: bool = False
  loss_surrender: bool = False
  surrender_issued: bool = False
  confirmation_issued: bool = False
  surrender_sent: bool = False
  stop_after: str | None = None
  paused: bool = False
  local_paused: bool = False
  ready_held: bool = False
  last_opposite_check: float = -100.0
  stopped: bool = False
  stop_requested: bool = False
  formation_location: tuple[str, str] | None = None
  # Where this seat's ready click was acknowledged; cleared with the formation.
  readied_location: tuple[str, str] | None = None
  paired_location: tuple[str, str] | None = None
  leave_with_peer: tuple[str, str] | None = None
  departure_seen: str = ""
  last_result: dict | None = None
  evaluation: dict | None = None
  value_revision: int | None = None
  evaluation_job: tuple | None = None
  evaluation_revision: int | None = None
  loss_peer_wait: tuple[int, float] | None = None
  value_draw_id: str | None = None
  manual_draw: tuple[str, int, float] | None = None
  manual_draw_id: str | None = None
  value_draw_ply: int = -1
  offer_retry_ply: int = -1
  retry_stall_logged: float = 0.0
  own_turn_since: float | None = None
  move_gate: str = "not_reached"
  own_turn_idle_logged: float = 0.0
  status_logged: str | None = None
  offer_ply: int = -1
  offer_time: float = float("-inf")
  button_retry_at: float = 0.0
  accept_sent: bool = False
  status: str = "Waiting for client"
  job: tuple[int, Future] | None = None
  search_prior: Future | None = None
  search_deadline: float = 0.0
  analysis: tuple[int, tuple[int, int] | None] | None = None
  move_attempt: tuple[int, int, float] | None = None
  move_check: dict | None = None
  source_blink: tuple[int, int, float] | None = None
  sent_dialog: set[str] = field(default_factory=set)
  dialog_sent_at: float = -100.0
  last_route: float = -100.0
  seat_hint: tuple[str, str, int, float] | None = None


class Controller:
  """Keep scoped client commands and game reconstruction separate from transport."""

  _VIEW_TIMEOUT = 5.0
  _COMMAND_TTL = 2.5
  _ACK_TIMEOUT = 4.0
  _FORMATION_TTL = 75.0
  _FORMATION_TIMEOUT = 80.0
  _DRAW_WINDOW = 5.0
  _OFFER_SETTLE = 1.6
  _FORMATION_RETRIES = 3
  _RECONNECT_WINDOW = 20.0
  _MAX_RETIRED_SESSIONS = 512
  _ACKS = frozenset({"applied", "blocked", "stale", "failed"})

  def __init__(
    self, configs: dict[str, AutomationConfig], inference, training_layouts, *, clockwise=False, incident_dir=None,
    accept_draw_threshold=0.50, offer_draw_threshold=0.50, full_layouts=(), policy_path=None
  ):
    if set(configs) != {"a", "b"}:
      raise ValueError("Remote coordination requires members a and b")
    if any(configs[a].own_id != configs[b].peer_id for a, b in (("a", "b"), ("b", "a"))):
      raise ValueError("The two remote accounts must identify each other as partners")
    self.inference = inference
    if not 0 <= accept_draw_threshold <= offer_draw_threshold <= 1:
      raise ValueError("Expected 0 <= accept draw threshold <= offer draw threshold <= 1")
    self.accept_draw_threshold = accept_draw_threshold
    self.offer_draw_threshold = offer_draw_threshold
    self.loss_threshold = 0.95
    self.policy_path = policy_path
    if policy_path is not None and policy_path.exists():
      self._set_thresholds(json.loads(policy_path.read_text(encoding="utf-8")), persist=False)
    self.incident_dir = incident_dir
    self.direction = 1 if clockwise else -1
    self._home_cells = tuple(
      frozenset(int(cell) for cell in cells) for cells in board()["deployment_cells"]
    )
    layouts = tuple(dict.fromkeys(tuple(map(int, layout)) for layout in training_layouts))
    self.layout_pools = (layouts, tuple(full_layouts)) if full_layouts else (layouts,)
    self.layouts = frozenset(layout for pool in self.layout_pools for layout in pool)
    for layout in self.layouts:
      deployment_mask(2, layout)
    self.members = {
      member: _Member(Automation(config), self._tracker(), config.room_name, ready_held=config.confirm_each_match)
      for member, config in configs.items()
    }
    self._lock = Lock()
    self._duel: _Duel | None = None
    self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qq-remote-obs")

  def _tracker(self):
    return Tracker(
      getattr(self.inference, "history_length", 256),
      self.direction,
      strict_history=True,
      search=getattr(self.inference, "searcher", None) is not None,
    )

  def close(self):
    self._executor.shutdown(wait=False, cancel_futures=True)

  def lease(self, member) -> str | None:
    with self._lock:
      state = self.members.get(member)
      if (
        state is None
        or state.pending is None
        or state.pending.revoked
        or monotonic() - state.seen > self._VIEW_TIMEOUT
      ):
        return None
      command = state.pending.command
      if time() >= command.until:
        return None
      if command.kind in {"offer-draw", "accept-draw"}:
        if command.id == state.value_draw_id:
          if state.value_draw_ply != state.tracker.ply or not self._value_draw_allowed(
            state, command.kind, manual=command.id == state.manual_draw_id
          ):
            return None
        elif not self._duel_lease(member, command):
          return None
      if (
        command.kind == "return-room"
        and state.pending.decision is None
        and (state.lobby.blocker is not Blocker.RECONNECT or not state.lobby.return_available)
      ):
        return None
      if command.kind == "leave-table" and state.board_summary and state.board_summary["playing"]:
        return None
      if command.kind in {"ready", "form", "sit"}:
        peer = self.members["b" if member == "a" else "a"]
        if state.leave_with_peer or peer.leave_with_peer or (peer.match and not peer.terminal):
          return None
      if command.kind == "stop" or not (state.paused or state.local_paused or state.stopped):
        return command.id
      return None

  def _reset_match(self, state):
    state.recent_frames.clear()
    state.pending_partner_exit = None
    state.tracker.reset()
    state.stable = StableFrames()
    if state.job is not None:
      state.job[1].cancel()
    state.job = state.analysis = state.move_attempt = state.move_check = state.source_blink = None
    state.search_prior = None
    state.evaluation = None
    state.loss_peer_wait = None
    state.value_revision = None
    state.value_draw_id = None
    state.manual_draw = state.manual_draw_id = None
    state.value_draw_ply = state.offer_retry_ply = state.offer_ply = -1
    state.offer_time = float("-inf")
    state.accept_sent = False
    if state.evaluation_job is not None:
      state.evaluation_job[2].cancel()
    state.evaluation_job = state.evaluation_revision = None
    state.match = state.match_lobby = state.proof = state.terminal_since = None
    state.finish_unpaired = False
    state.match_paired = state.terminal = state.setup_seen = state.surrender_sent = False
    state.reconnect_since = None
    state.reconnect = _Click()
    state.duel_frames, state.duel_seen, state.four_seen = 0, -100.0, False
    state.draw_clear_seq = -1
    state.surrender = state.formation = None
    state.operator_surrender = False
    state.loss_surrender = False
    state.surrender_issued = False
    state.confirmation_issued = False
    state.button_retry_at = 0.0
    state.formation_failed = False
    state.interrupted_since = None
    state.formation_location = state.readied_location = None
    state.sent_dialog.clear()

  def _new_session(self, state, session):
    if state.session is not None:
      state.retired.add(state.session)
    match, match_lobby = (state.match, state.match_lobby) if not state.terminal else (None, None)
    self._reset_match(state)
    # Keep the terminal observation obligation, without restoring click permission or OBS.
    state.match, state.match_lobby = match, match_lobby
    state.automation = Automation(state.automation.config)
    state.seq = -1
    state.session = session
    state.pending = state.lobby = None
    state.last_route = -100.0
    state.seat_hint = None

  def _queue(self, state, report, now, kind, args=None, decision=None, *, deadline=None):
    ttl = self._FORMATION_TTL if kind == "form" else 8.0 if kind == "move" else 5.0 if kind == "ready" else self._COMMAND_TTL
    if deadline is not None:
      ttl = min(ttl, deadline - now)
    command = Command(uuid4().hex, kind, report.stamp, args or {}, time() + ttl)
    state.pending = _Pending(command, now, decision)
    return command

  def _receive_ack(self, member, state, ack, now):
    pending = state.pending
    if pending is None:
      return
    command = pending.command
    status = ack.status if ack and ack.id == command.id and ack.status in self._ACKS else None
    timeout = (
      self._FORMATION_TIMEOUT
      if command.kind == "form"
      else 10.0 if command.kind == "move"
      else 7.0 if command.kind == "ready"
      else self._ACK_TIMEOUT
    )
    if status is None and now - pending.sent < timeout:
      return
    state.pending = None
    state.last_result = dict(
      command=command.kind,
      id=command.id,
      result=status or "timeout",
      reason=ack.reason if status else "no_ack",
      elapsed_s=round(now - pending.sent, 2),
    )
    if command.kind in {"surrender", "confirm-surrender", "offer-draw", "accept-draw"}:
      print(f"decision_button member={member} match={state.match} ply={state.tracker.ply} "
            f"flags={sorted(state.flags)} receipt={state.last_result}", flush=True)
    no_input = status in {"blocked", "stale"}
    if pending.decision is not None:
      state.automation.report_input(
        pending.decision, status == "applied" if command.kind == "form" else not no_input
      )
    if command.kind == "ready" and status == "applied" and state.formation_location is not None:
      state.readied_location = state.formation_location
    if command.kind == "sit" and status == "applied":
      state.seat_hint = state.room, command.args["table_id"], command.args["seat"], now
      state.formation = state.formation_location = state.readied_location = None
      state.formation_failed = False
    if command.kind == "move" and state.move_check and state.move_check["id"] == command.id:
      state.move_check["submitted"] = status == "applied" and ack.reason == "destination_submitted"
    if command.kind == "move" and state.move_attempt is not None:
      revision, count, _ = state.move_attempt
      safe_retry = (
        no_input
        or status == "failed"
        and ack.reason
        in {
          "source_unconfirmed",
          "destination_blocked",
          "pointer_blocked_before_destination",
          "interrupted_before_destination",
          "board_changed_before_destination",
          "turn_changed_before_destination",
        }
      )
      retry_at = now + min(2.0, 0.4 * count) if safe_retry else float("inf")
      destination_uncertain = status is None or status == "applied" and ack.reason == "destination_submitted"
      if destination_uncertain and command.args.get("src", -1) >= 0:
        # QQ can consume a destination click without making the move. Recheck the
        # same revision and live desktop before each bounded-rate retry.
        retry_at = now + min(4.0, 1.5 + 0.5 * count)
      state.move_attempt = revision, count, retry_at
    elif command.kind == "target-room":
      if status == "applied":
        state.automation = Automation(
          replace(state.automation.config, room_name=command.args["room"])
        )
        self._reset_match(state)
    elif command.kind == "form":
      state.formation_failed = status != "applied"
      state.formation_failures = state.formation_failures + 1 if state.formation_failed else 0
      if not no_input:
        state.formation = tuple(command.args["layout"])
    elif command.kind == "surrender":
      state.surrender_sent |= status == "applied"
      if no_input:
        state.surrender_issued = False
    elif command.kind == "confirm-surrender" and no_input:
      state.confirmation_issued = False
    elif command.kind in {"verify-opposite", "ready"} and status and ack.reason == "opposite_account_mismatch":
      local = self._place(state.lobby, state.automation.config)
      if local and state.match is None:
        state.leave_with_peer = state.lobby.room_name, local[0].id
        self._request_pair_exit(state.leave_with_peer)
    elif command.kind == "stop" and status == "applied":
      state.stop_requested = False
    elif command.id == state.value_draw_id:
      if (command.kind == "offer-draw" and (no_input or status and ack.reason == "offer_still_visible")
          and state.offer_retry_ply != state.offer_ply and state.offer_ply == state.tracker.ply):
        state.offer_retry_ply = state.offer_ply
        state.offer_ply = -1
        state.offer_time = now - 29.4
      if command.kind == "accept-draw" and no_input:
        state.accept_sent = False
      state.value_draw_id = None
    elif command.kind in {"offer-draw", "accept-draw"}:
      duel = self._duel
      if duel is not None and duel.key == self._duel_key():
        if command.kind == "offer-draw" and member == duel.offerer:
          if status == "applied" and not pending.revoked and not duel.valid_until:
            duel.valid_until = pending.sent + self._DRAW_WINDOW
          elif no_input:
            duel.offer.not_sent(now)
            if duel.offer.attempts >= 2:
              duel.uncertain_until = now + self._DRAW_WINDOW
          elif not duel.valid_until:
            # The click may have reached QQ. Wait out its prompt before another offer.
            duel.uncertain_until = pending.sent + self._DRAW_WINDOW
        elif command.kind == "accept-draw" and member != duel.offerer and no_input:
          duel.accept.not_sent(now)
    elif command.kind == "return-room" and state.reconnect_since is not None and no_input:
      state.reconnect.not_sent(now)

  @staticmethod
  def _place(lobby, config):
    if (
      lobby is None
      or lobby.phase is not Phase.TABLE
      or lobby.blocker is not None
      or lobby.own_id != config.own_id
      or lobby.game_name != config.game_name
      or lobby.room_name != config.room_name
    ):
      return None
    locations = [
      (table, index)
      for table in lobby.tables
      for index, account in enumerate(table.seats)
      if account == config.own_id
    ]
    if len(locations) == 1 and locations[0][0].id == lobby.table_id and not locations[0][0].active:
      return locations[0]
    return None

  def _pair_lobby(self, state, peer, lobby, now):
    """Corroborate only publicly visible seating. No board frame crosses this boundary."""
    if now - peer.seen > self._VIEW_TIMEOUT:
      return lobby
    local = self._place(lobby, state.automation.config)
    other = self._place(peer.lobby, peer.automation.config)
    if local is None or other is None or lobby.room_name != peer.lobby.room_name:
      return lobby
    table, seat = local
    other_table, other_seat = other
    if (
      table.id != other_table.id
      or other_seat != (seat + 2) % 4
      or table.seats[other_seat] is not None
    ):
      return lobby
    if any(state.automation.config.peer_id in item.seats for item in lobby.tables):
      return lobby
    if other_table.seats[seat] not in (None, state.automation.config.own_id):
      return lobby
    seats = list(table.seats)
    seats[other_seat] = state.automation.config.peer_id
    return replace(
      lobby,
      tables=tuple(
        replace(item, seats=tuple(seats)) if item is table else item for item in lobby.tables
      ),
    )

  @staticmethod
  def _playing(frame):
    return bool(frame and frame.match_started and not frame.setting_up and not frame.spectating)

  def _duel_frame(self, state, frame, flags, now):
    if not self._playing(frame) or not frame.reliable or state.terminal:
      return
    counts = tuple(frame.owners.count(seat) for seat in range(4))
    if counts[1] or counts[3]:
      state.four_seen = True
    if state.four_seen:
      if state.duel_frames < 2:
        state.duel_frames = 0
      return
    if counts == (25, 0, 25, 0) and self._duel_opening(state, frame):
      if state.duel_frames < 2:
        state.duel_frames = (
          min(2, state.duel_frames + 1) if now - state.duel_seen <= self._VIEW_TIMEOUT else 1
        )
      state.duel_seen = now
    elif state.duel_frames < 2:
      state.duel_frames = 0
    if (
      state.duel_frames
      and "draw-accept" not in flags
      and not flags & {"notice", "decline", "resign-confirm"}
    ):
      state.draw_clear_seq = state.seq

  def _duel_opening(self, state, frame):
    if frame.step is not None:
      return frame.step in (0, 1, 2) and frame.hud_visible is not False
    # A smaller client can omit the move counter. Use its clock and full deployments only
    # while a previously verified pair is entering this match.
    return (
      state.match_paired
      and frame.turn in (0, 2)
      and not (frame.red or frame.yellow or frame.arrow_directions)
      and all(frame.owners[cell] == seat for seat in (0, 2) for cell in self._home_cells[seat])
    )

  def _duel_key(self):
    places, keys = [], []
    room = None
    for state in self.members.values():
      if state.session is None or state.match is None or not state.match_paired or state.terminal:
        return None
      config = state.automation.config
      place = self._place(state.match_lobby, config)
      if place is None or room not in (None, state.match_lobby.room_name):
        return None
      room = state.match_lobby.room_name
      table, seat = place
      if table.seats[(seat + 2) % 4] != config.peer_id:
        return None
      places.append((table.id, seat))
      keys.append((state.session, state.match))
    if places[0][0] != places[1][0] or (places[0][1] + 2) % 4 != places[1][1]:
      return None
    return tuple(keys)

  def _duel_available(self, now):
    return all(
      state.duel_frames >= 2
      and not state.four_seen
      and state.reconnect_since is None
      and not state.stopped
      and not state.paused
      and not state.local_paused
      and now - state.seen <= self._VIEW_TIMEOUT
      for state in self.members.values()
    )

  def _duel_lease(self, member, command):
    duel = self._duel
    now = monotonic()
    if duel is None or duel.key != self._duel_key() or not self._duel_available(now):
      return False
    state = self.members[member]
    if command.kind == "offer-draw":
      other = self.members["b" if member == "a" else "a"]
      return (
        member == duel.offerer and "draw-offer" in state.flags and "draw-accept" not in other.flags
      )
    return member != duel.offerer and now < duel.valid_until and "draw-accept" in state.flags

  def _duel_action(self, member, state, peer, report, now):
    key = self._duel_key()
    if key is None or not self._duel_available(now):
      return None
    if self._duel is None or self._duel.key != key:
      if any(now - player.duel_seen > self._VIEW_TIMEOUT for player in (state, peer)):
        return None
      self._duel = _Duel(key)
    duel = self._duel
    if (
      (duel.valid_until or duel.uncertain_until)
      and now >= max(duel.valid_until, duel.uncertain_until)
      and "draw-accept" not in peer.flags
      and "draw-accept" not in state.flags
      and peer.draw_clear_seq == peer.seq
      and state.draw_clear_seq == state.seq
    ):
      self._duel = duel = _Duel(key)
    if (
      duel.offerer in (None, member)
      and duel.offer.ready(now)
      and "draw-offer" in report.flags
      and "draw-accept" not in report.flags
      and report.lobby.blocker is None
      and self._playing(report.frame)
      and report.frame.reliable
      and peer.draw_clear_seq == peer.seq
      and peer.lobby.blocker is None
    ):
      duel.offerer, duel.recipient_seq = member, peer.seq
      duel.offer.sent()
      return self._queue(state, report, now, "offer-draw")
    if (
      duel.offerer is not None
      and duel.offerer != member
      and now < duel.valid_until
      and state.seq > duel.recipient_seq
      and duel.accept.ready(now)
      and "draw-accept" in report.flags
      and report.lobby.blocker in (None, Blocker.OCCLUDED)
      and not report.flags & {"notice", "resign-confirm", "settled"}
    ):
      duel.accept.sent()
      return self._queue(state, report, now, "accept-draw", deadline=duel.valid_until)
    return None

  def _reconnect_state(self, state, report, now):
    if report.lobby.blocker is Blocker.RECONNECT:
      if state.reconnect_since is None:
        state.reconnect_since = now
        state.reconnect = _Click()
      state.terminal_since = None
      return True
    if state.reconnect_since is not None and (
      state.match is None
      or "settled" in report.flags
      or report.lobby.blocker is None
      and self._playing(report.frame)
      and report.frame.reliable
      or report.lobby.own_id == state.automation.config.own_id
      and report.lobby.blocker is None
      and report.lobby.phase is Phase.TABLE
      and report.frame is not None
      and report.frame.setting_up
      and report.frame.setup_editable
      and report.frame.reliable
    ):
      state.reconnect_since = None
    return state.reconnect_since is not None

  def _reconnect_action(self, state, report, now):
    lobby = report.lobby
    if now - state.reconnect_since >= self._RECONNECT_WINDOW and lobby.blocker is Blocker.RECONNECT:
      state.reconnect_since = now
      state.reconnect = _Click()
    if (
      lobby.blocker is Blocker.RECONNECT
      and lobby.return_available
      and lobby.own_id == state.automation.config.own_id
      and now - state.reconnect_since < self._RECONNECT_WINDOW
      and state.reconnect.ready(now)
    ):
      state.reconnect.sent()
      return self._queue(state, report, now, Action.RETURN_ROOM.value)
    return None

  def _partner_capture(self, state, peer, frame, now, *, defended=False):
    local, remote = state.tracker, peer.tracker
    proof = remote.last_defended_attack if defended else remote.last_own_flag_capture
    if (
      not state.match_paired or not peer.match_paired or peer.terminal
      or now - peer.seen > self._VIEW_TIMEOUT
      or not local.history_complete or not remote.history_complete or remote.history_interrupted
      or local.first is None or remote.first is None or (remote.first + 2) % 4 != local.first
      or proof is None or local.frame is None
      or state.match_lobby is None or peer.match_lobby is None
      or (state.match_lobby.room_name, state.match_lobby.table_id)
      != (peer.match_lobby.room_name, peer.match_lobby.table_id)
    ):
      return None
    ply, event, before, after = proof
    if ply != local.ply + 1 or remote.ply - ply not in (0, 1):
      return None
    rotation = BOARD["rotations"][2]
    if any(
      local_owners[int(rotation[cell])] != ((owner + 2) % 4 if owner >= 0 else -1)
      for local_owners, remote_owners in ((local.frame.owners, before), (frame.owners, after))
      for cell, owner in enumerate(remote_owners)
    ):
      return None
    return (event.actor + 2) % 4, int(rotation[event.src]), int(rotation[event.dst])

  def _recover_public_view(self, state, peer, raw, now):
    local, remote = state.tracker, peer.tracker
    if (
      local.frame is None or local.game is None
      or not state.match_paired or not peer.match_paired or peer.terminal
      or not local.history_complete or not remote.history_complete or remote.history_interrupted
      or now - peer.seen > self._VIEW_TIMEOUT
      or remote.first is None or local.first != (remote.first + 2) % 4
      or state.match_lobby is None or peer.match_lobby is None
      or (state.match_lobby.room_name, state.match_lobby.table_id)
      != (peer.match_lobby.room_name, peer.match_lobby.table_id)
    ):
      return None
    if local.viewer in local.frame.owners and not local.history_interrupted:
      # QQ can paint the two marshal flags in different frames. The fighting
      # partner can verify the full reveal with its own judge before we commit.
      if raw.owners == local.frame.owners:
        return None
      changes = [(old, new) for old, new in zip(local.frame.owners, raw.owners) if old != new]
      casualties = {old for old, new in changes if old >= 0 and new < 0}
      if (len(changes) != 2 or len(casualties) != 2 or local.viewer in casualties
          or (local.viewer + 2) % 4 not in casualties or not raw.reliable
          or len((local.visible_flags(raw).keys() - local.visible_flags(local.frame).keys()) & casualties) != 1):
        return None
      if remote.ply <= local.ply:
        return False
    if not raw.reliable or raw.turn is None or remote.ply <= local.ply:
      # Let the local judge verify the transition that removes our seat even
      # when the peer has not advanced. Only an already retired seat waits.
      return None if local.viewer in local.frame.owners or local.viewer in raw.owners else False
    # Both views must bracket the same ordered public moves. Copy no partner ranks.
    rotation = BOARD["rotations"][2]
    def rotated(owners):
      return tuple((owners[i] + 2) % 4 if owners[i] >= 0 else -1 for i in rotation)
    steps = []
    for ply, event, before, after in remote.public_transitions:
      if ply <= local.ply:
        continue
      if ply != local.ply + len(steps) + 1 or event.src < 0 or event.removed:
        return None
      actor = (event.actor + 2) % 4
      if not steps and (rotated(before) != local.frame.owners or actor != local.turn):
        return None
      owners = rotated(after)
      turn = next_seat(actor, local.direction, live_seats(owners))
      flags = tuple(int(rotation[cell]) if cell >= 0 else -1
                    for cell in event.flags[2:] + event.flags[:2])
      steps.append((int(rotation[event.src]), int(rotation[event.dst]), owners, turn, flags, event.outcome))
      if owners == raw.owners and turn == raw.turn:
        for src, dst, owners, turn, flags, outcome in steps:
          kinds = tuple(k if old == new else -1 for k, old, new in
                        zip(local.frame.kinds, local.frame.owners, owners))
          kinds = list(kinds)
          if local.frame.owners[src] == local.viewer and owners[dst] == local.viewer:
            kinds[dst] = local.frame.kinds[src]
          if owners == raw.owners and any(owner == local.viewer and known >= 0 and seen >= 0 and known != seen
                                         for owner, known, seen in zip(owners, kinds, raw.kinds)):
            return None
          for seat, cell in enumerate(flags):
            if cell >= 0:
              if owners[cell] != seat:
                return None
              kinds[cell] = int(Kind.FLAG)
          frame = replace(raw, owners=owners, kinds=tuple(kinds), turn=turn,
                          my_turn=raw.my_turn and owners == raw.owners and turn == raw.turn,
                          red=(dst,), yellow=(src,), arrow_directions=())
          if any(cell >= 0 for cell in flags):
            # A retired seat can see its partner's flag before the marshal dies.
            # The live seat records the public reveal even if these pixels stay unchanged.
            if not local.accept_public_reveal(frame, src, dst, outcome, flags):
              return None
          elif not local.accept(frame):
            return None
        return True
    return None if local.viewer in local.frame.owners or local.viewer in raw.owners else False

  def _update_board(self, state, frame, now, peer=None):
    tracker = state.tracker
    if self._playing(frame):
      # Other ranks are only visible as a revealed flag. The report remains seat-local.
      kinds = tuple(
        kind if owner == tracker.viewer or kind == int(Kind.FLAG) else -1
        for owner, kind in zip(frame.owners, frame.kinds, strict=True)
      )
      raw = tracker.complete_own_kinds(replace(frame, kinds=kinds))
      check = state.move_check
      if (check and check["ply"] == tracker.ply and tracker.frame is not None
          and tracker.turn == tracker.viewer == raw.turn and raw.my_turn
          and raw.reliable and raw.selected in (None, check["src"])):
        src = check["src"]
        before = tracker.frame.owners
        if (0 <= src < len(before) and before[src] == tracker.viewer and raw.owners[src] < 0
            and before[:src] == raw.owners[:src] and before[src+1:] == raw.owners[src+1:]):
          # The selected source blinks out while the previous player's arrows remain.
          # Wait for its visible phase or a real landing before advancing the OBS.
          state.stable.update(None, now)
          state.source_blink = tracker.ply, src, now
          return None
        blink = getattr(state, "source_blink", None)
        # An interrupted move leaves its source selected without a destination receipt,
        # and the selection frame itself can be unreadable while the piece blinks.
        blinking = blink is not None and blink[:2] == (tracker.ply, src) and now - blink[2] <= 1.5
        if (check["result"] == "awaiting_observation" and 0 <= src < len(before)
            and (check.get("submitted") and raw.selected == src or blinking)
            and tracker.frame.points == raw.points and same_visible_board(tracker.frame, raw)):
          # A selected source alternates between visible and empty faster than the
          # stability filter. Its visible phase confirms the already recorded board
          # for a retry, without adding a move or accepting the hidden phase.
          return raw
      if (check and check.get("submitted") and check["ply"] == tracker.ply and not state.surrender
          and tracker.accept_last_attack(raw, check["src"], check["dst"])):
        return tracker.frame
      if peer is not None:
        recovered = self._recover_public_view(state, peer, raw, now)
        if recovered is not None:
          return tracker.frame if recovered else None
      pending = state.pending_partner_exit
      if pending is not None and peer is not None:
        ply, prior_frame = pending
        if tracker.ply != ply:
          state.pending_partner_exit = None
        else:
          proof = self._partner_capture(state, peer, prior_frame, now)
          if proof is not None and tracker.accept(prior_frame, confirmed_capture=proof):
            state.pending_partner_exit = None
      captured = self._partner_capture(state, peer, raw, now) if peer is not None else None
      if peer is not None and raw.reliable and (tracker.viewer not in raw.owners or (tracker.viewer+2)%4 not in raw.owners):
        proof = self._partner_capture(state, peer, raw, now, defended=True)
        if proof is not None:
          actor, src, dst = proof
          if tracker.turn == actor:
            # A failed attack changes only the source. The other seat confirmed its destination.
            corroborated = replace(raw, red=(dst,), yellow=(src,), arrow_directions=())
            if tracker.accept(corroborated):
              return corroborated
      stable = state.stable.update(raw, now)
      partner = (tracker.viewer + 2) % 4
      if (peer is not None and tracker.frame is not None and tracker.turn == partner
          and partner in tracker.frame.owners and partner not in raw.owners
          and peer.match_paired and state.match_paired and peer.move_check
          and not peer.surrender_issued and peer.move_check.get("submitted") is not False
          and peer.move_check["ply"] == tracker.ply and peer.tracker.ply == tracker.ply
          and peer.move_check["result"] == "awaiting_observation" and now - peer.seen <= self._VIEW_TIMEOUT
          and now - state.stable.first_seen < 1.0):
        # The attacker's receipt and native move proof can arrive after the observer's first exit frame.
        return None
      if stable is None:
        if raw.reliable and raw.turn is not None:
          marked = state.stable.with_markers(raw)
          if tracker.accept(marked, arrow_only=True, confirmed_capture=captured) or tracker.accept_visible_exit(marked):
            return marked
        return None
      delay = 1.0
      move = state.move_check
      if (
        move and move["result"] == "awaiting_observation" and move["ply"] == tracker.ply
        and move["src"] >= 0 and move["src"] in raw.yellow
        and raw.owners[move["src"]] < 0 and raw.turn is None
      ):
        # A long rail animation can draw its arrows before the landing square or next clock.
        delay = 3.0
      recover = now - state.stable.first_seen >= delay
      # A stable whole-seat removal already proves the exit. A fast next move
      # can replace this frame before the general recovery delay expires.
      if tracker.accept_unclassified_exit(stable):
        print(f"match={state.match} ply={tracker.ply} seat={tracker.event.actor} exit=pass_limit_or_resignation", flush=True)
        return stable
      if (tracker.accept(stable, recover=recover, confirmed_capture=captured) or tracker.accept_visible_exit(stable)
          or tracker.accept_exit_then_move(stable, recover=recover)):
        return stable
      partner = (tracker.viewer + 2) % 4
      if (
        state.pending_partner_exit is None and state.match_paired and stable.reliable
        and tracker.history_complete and tracker.frame is not None
        and partner in tracker.frame.owners and partner not in stable.owners
      ):
        state.pending_partner_exit = (tracker.ply, stable)
    elif frame is not None and frame.setup_editable and frame.setting_up and not state.setup_seen:
      state.setup_seen = True
      tracker.note_setup()
    else:
      state.stable.update(None, now)
    return None

  def _terminal(self, state, lobby, frame, flags, now):
    if state.match is None or state.terminal:
      return
    config = state.automation.config
    returned = (
      not self._playing(frame)
      and lobby.own_id == config.own_id
      and lobby.blocker is None
      and lobby.phase in {Phase.HALL, Phase.GAME, Phase.ROOM, Phase.TABLE}
      and (lobby.phase is Phase.HALL or lobby.game_name == config.game_name)
      and (lobby.phase is not Phase.TABLE or frame is not None and frame.setup_editable)
    )
    # A verified lobby eviction dialog can cover the room list until acknowledged.
    # Require an absent board; a lobby behind an active board can also show notices.
    evicted = (
      frame is None and lobby.phase is Phase.UNKNOWN and lobby.return_available
      and lobby.own_id == config.own_id and lobby.game_name == config.game_name
      and lobby.blocker in (Blocker.KICKED, Blocker.TIMEOUT)
    )
    if "settled" not in flags and not (returned or evicted):
      state.terminal_since = None
      return
    if state.terminal_since is None:
      state.terminal_since = now
    elif now - state.terminal_since >= config.stabilize:
      state.terminal = True
      if state.surrender_issued:
        print(f"match={state.match} surrender flow ended; QQ terminal state observed", flush=True)
      state.automation.end_match(state.match)
      if state.stop_after == state.match:
        state.stopped = True
        state.stop_requested = True
        state.stop_after = None

  def _observation(self, state, lobby, frame, confirmed, flags, now):
    if state.match is not None and not state.terminal:
      base = state.match_lobby
      contradiction = (
        lobby.own_id not in (None, base.own_id)
        or lobby.room_name not in (None, base.room_name)
        or lobby.table_id not in (None, base.table_id)
      )
      if contradiction:
        state.match_paired = False
      blocker = lobby.blocker
      if {"notice", "decline", "resign-confirm"} & flags:
        blocker = blocker or Blocker.OCCLUDED
      if (
        state.tracker.history_interrupted
        and state.match_paired
        and state.tracker.ply > 0
        and not state.duel_frames
        and not state.reconnect_since
      ):
        if state.interrupted_since is None:
          state.interrupted_since = now
      else:
        state.interrupted_since = None
        if confirmed is not None and not state.tracker.history_interrupted and not (state.operator_surrender or state.loss_surrender) and "resign-confirm" not in flags:
          state.surrender = None
      intent = state.surrender == state.match
      history = (
        History.LOST
        if intent
        else (
          History.OK
          if confirmed is not None and not state.tracker.history_interrupted
          else History.UNCERTAIN
        )
      )
      return replace(
        base,
        phase=Phase.MATCH,
        match_id=state.match,
        blocker=blocker,
        history=history,
        resign_available=intent
        and frame is not None
        and state.tracker.viewer in frame.owners
        and frame.reliable
        and frame.my_turn
        and frame.skip_visible
        and not frame.spectating
        and not frame.setting_up
        and "resign" in flags,
        resign_confirm_available=intent and state.surrender_sent and "resign-confirm" in flags,
        own_surrender_prompt_verified=intent and state.surrender_sent and "resign-confirm" in flags,
      )
    if state.match is not None and "settled" in flags:
      return replace(
        state.match_lobby,
        phase=Phase.RESULT,
        match_id=state.match,
        result_ack_available="result-ack" in flags,
        return_available=False,
      )
    if lobby.phase is not Phase.TABLE:
      return replace(lobby, peer_hint=None)
    if (
      frame and frame.setting_up and not frame.setup_editable and not frame.match_started
      and not frame.spectating and "ready" not in flags and "seat-receipt" in flags
      and (locked_layout := visible_layout(frame)) in self.layouts
    ):
      state.formation = locked_layout
      return replace(lobby, formation=Formation.VERIFIED, ready_available=False, own_ready=True, peer_hint=None)
    layout = (
      visible_layout(frame)
      if frame is not None
      and frame.setup_editable
      and frame.setting_up
      and not frame.spectating
      and not frame.match_started
      else None
    )
    formation = Formation.UNKNOWN
    if layout is not None:
      formation = (
        Formation.EDITABLE
        if state.formation is None
        else (
          Formation.VERIFIED
          if layout == state.formation
          else Formation.FAILED
          if state.formation_failed
          else Formation.APPLYING
        )
      )
    return replace(
      lobby,
      formation=formation,
      ready_available=layout is not None and "ready" in flags and "side-seat-empty" not in flags,
      peer_hint=None,
    )

  def _value_voters(self, state, now):
    """Use a single vote only when the partner is absent from this game or eliminated."""
    peer = next(other for other in self.members.values() if other is not state)
    t = state.tracker
    if (not state.match or not (state.match_paired or state.finish_unpaired)
        or not state.four_seen or not t.frame or t.viewer not in t.frame.owners):
      return ()
    voters = (state,)
    if not state.finish_unpaired and (t.viewer + 2) % 4 in t.frame.owners:
      pt = peer.tracker
      if (not peer.match or not peer.match_paired or not peer.match_lobby or not state.match_lobby
          or not state.match_lobby.room_name or not state.match_lobby.table_id
          or (state.match_lobby.room_name, state.match_lobby.table_id, t.ply)
          != (peer.match_lobby.room_name, peer.match_lobby.table_id, pt.ply)
          or not pt.frame or t.turn is None or pt.turn != (t.turn + 2) % 4
          or any(t.frame.owners[i] != ((owner + 2) % 4 if owner >= 0 else -1)
                 for i, owner in zip(BOARD["rotations"][2], pt.frame.owners))):
        return ()
      voters = state, peer
    for seat in voters:
      if (seat.terminal or seat.duel_frames or seat.paused or seat.local_paused or seat.stopped
          or seat.reconnect_since is not None or now - seat.seen > self._VIEW_TIMEOUT
          or seat.tracker.history_interrupted or not seat.evaluation
          or seat.evaluation["ply"] != seat.tracker.ply or seat.value_revision != seat.tracker.revision):
        return ()
    return voters

  def _draw_voters(self, state, now):
    """An eliminated seat still gets QQ's draw request; it answers with its partner's vote."""
    t = state.tracker
    peer = next(other for other in self.members.values() if other is not state)
    if (state.match and state.match_paired and not state.finish_unpaired and t.frame
        and t.viewer not in t.frame.owners and peer.match_paired and peer.match_lobby
        and state.match_lobby and (state.match_lobby.room_name, state.match_lobby.table_id)
        == (peer.match_lobby.room_name, peer.match_lobby.table_id)):
      return self._value_voters(peer, now)
    return self._value_voters(state, now)

  def _check_team_loss(self, now):
    for state in self.members.values():
      if state.loss_surrender or not state.automation.config.auto_surrender:
        continue
      voters = self._value_voters(state, now)
      if voters and all(s.automation.config.auto_surrender and s.evaluation.get("loss", 0) > self.loss_threshold for s in voters):
        for seat in voters:
          seat.loss_surrender = True
          seat.surrender = seat.match
          if seat.pending and seat.pending.command.kind in {"move", "offer-draw"}:
            seat.pending.revoked = True
        print(f"team_loss_surrender match={state.match} ply={state.tracker.ply} "
              f"loss_votes={[s.evaluation['loss'] for s in voters]}", flush=True)

  def _value_draw_allowed(self, state, kind, *, manual=False):
    tracker = state.tracker
    if (not state.match or state.terminal or state.duel_frames or not state.four_seen
        or not (state.match_paired or state.finish_unpaired) or tracker.history_interrupted
        or state.paused or state.local_paused or state.stopped or state.reconnect_since is not None
        or state.surrender):
      return False
    if not manual:
      voters = (self._draw_voters if kind == "accept-draw" else self._value_voters)(state, monotonic())
      threshold = self.accept_draw_threshold if kind == "accept-draw" else self.offer_draw_threshold
      if not voters or not all(s.evaluation.get("draw", 0) > threshold for s in voters):
        return False
    if kind == "accept-draw":
      return "draw-accept" in state.flags
    return "draw-offer" in state.flags and "draw-accept" not in state.flags and tracker.turn == tracker.viewer

  def _offer_on_cooldown(self, state, now):
    return state.offer_ply == state.tracker.ply or any(
      now - other.offer_time < 30 for other in self.members.values()
      if other is state or (state.match_paired and other.match_paired)
    )

  def _value_draw(self, state, report, now, kind, *, manual=False):
    if not self._value_draw_allowed(state, kind, manual=manual):
      return None
    if kind == "accept-draw":
      if state.accept_sent and now < state.button_retry_at:
        return None
      state.accept_sent = True
      state.button_retry_at = now + 0.9
    else:
      if self._offer_on_cooldown(state, now):
        return None
      state.offer_time, state.offer_ply = now, state.tracker.ply
    command = self._queue(state, report, now, kind)
    state.value_draw_id, state.value_draw_ply = command.id, state.tracker.ply
    state.manual_draw_id = command.id if manual else None
    draw = (state.evaluation or {}).get("draw")
    print(f"value_draw kind={kind} id={command.id} ply={state.tracker.ply} draw={draw} votes={[s.evaluation.get('draw') for s in self._value_voters(state, now)]} manual={manual}", flush=True)
    return command

  def _off_turn_evaluation(self, state):
    tracker = state.tracker
    if state.evaluation_job:
      revision, ply, future = state.evaluation_job
      if not future.done():
        return
      state.evaluation_job = None
      if revision == tracker.revision:
        try:
          outcome = future.result().outcome
        except (OSError, ValueError, RuntimeError):
          outcome = None
        if outcome is not None:
          loss, draw, win = outcome
          state.evaluation = dict(ply=ply, win=win, draw=draw, loss=loss)
          state.value_revision = revision
    evaluate = getattr(self.inference, "evaluate", None)
    if (evaluate and tracker.game is not None and not tracker.game.done and not tracker.history_interrupted
        and (tracker.turn != tracker.viewer or "draw-accept" in state.flags)
        and tracker.revision != state.evaluation_revision):
      state.evaluation_revision = tracker.revision
      if tracker.unclassified_exits:
        future = self._executor.submit(self.inference.evaluate_variants, tracker.observation_variants(), direction=self.direction)
      else:
        future = self._executor.submit(evaluate, tracker.observation(), direction=self.direction)
      state.evaluation_job = tracker.revision, tracker.ply, future

  @staticmethod
  def _same_own_view(tracker, confirmed):
    """The recorded board and this frame agree on every square's owner and on the own ranks.

    An opponent's flag is drawn a moment after its commander falls, and a resized window can
    change whether it is readable. Neither changes the position, so it must not hold a move back.
    """
    before = tracker.frame
    return before.owners == confirmed.owners and all(
      old == new
      for owner, old, new in zip(before.owners, before.kinds, confirmed.kinds, strict=True)
      if owner == tracker.viewer
    )

  @staticmethod
  def _hold(state, gate):
    """Remember which condition kept this turn's move back, for the stall diagnostics."""
    state.move_gate = gate
    return None

  def _move(self, state, report, confirmed, now):
    tracker = state.tracker
    if state.surrender or self.inference is None or confirmed is None or not ready(tracker, confirmed):
      return self._hold(state, "gate1")
    approved = (
      (tracker.history_complete or tracker.opening_missing is not None)
      and not tracker.history_interrupted
      and not tracker.awaiting_first_turn
      and tracker.frame is not None
      and self._same_own_view(tracker, confirmed)
    )
    if not approved:
      return self._hold(state, "gate2")
    revision = tracker.revision
    count = 0
    if state.move_attempt is not None and state.move_attempt[0] == revision:
      _, count, retry = state.move_attempt
      if now < retry:
        return self._hold(state, "gate3")
      if state.last_result and state.last_result.get("reason") in {"destination_submitted", "no_ack"}:
        if ("desktop-board" not in report.flags or not confirmed.my_turn
            or not confirmed.reliable or confirmed.turn != tracker.viewer
            or not report.frame or not report.frame.reliable or not report.frame.my_turn
            or report.frame.turn != tracker.viewer or report.frame.owners != confirmed.owners):
          return self._hold(state, "gate4")
    use_prior = (state.job is not None and state.search_prior is not None and state.search_prior.done()
                 and now >= state.search_deadline and not state.job[1].done())
    if state.job is not None and (state.job[1].done() or use_prior):
      key, future = state.job
      if use_prior:
        future = state.search_prior
        print(f"search_budget_elapsed match={state.match} ply={tracker.ply} using_policy_prior", flush=True)
      state.search_prior = None
      state.job = None
      if key == revision:
        try:
          result = future.result()
        except (OSError, RuntimeError, ValueError):
          result = None
        move = result.moves[0] if result is not None and result.moves else None
        action = None
        if move is not None and move.src is None and move.dst is None:
          action = (-1, -1)
        elif (
          move is not None
          and move.src is not None
          and move.dst is not None
          and 0 <= move.src < CELLS
          and 0 <= move.dst < CELLS
        ):
          action = int(tracker.to_absolute[move.src]), int(tracker.to_absolute[move.dst])
        state.analysis = revision, action
        if (outcome := getattr(result, "outcome", None)) is not None:
          loss, draw, win = outcome
          state.evaluation = dict(ply=tracker.ply, win=win, draw=draw, loss=loss)
          state.value_revision = revision
          self._check_team_loss(now)
          if state.loss_surrender:
            return self._hold(state, "gate5")
    if state.analysis is None or state.analysis[0] != revision:
      if state.job is None:
        legal = (
          tuple(tracker.game.legal_actions(canonical=True)) if tracker.game is not None else None
        )
        search = None
        if tracker.search_trace is not None and not tracker.unclassified_exits:
          try:
            search = self.inference.search_state(tracker.game, tracker.search_trace)
          except (OSError, ValueError, RuntimeError):
            pass
        if tracker.unclassified_exits:
          future = self._executor.submit(self.inference.analyze_variants, tracker.observation_variants(), legal,
                                         direction=self.direction)
        else:
          state.search_prior = Future() if search is not None else None
          state.search_deadline = now + 2.5
          future = self._executor.submit(self._analyze, tracker.observation(), legal, search, state.search_prior)
        state.job = revision, future
      return self._hold(state, "gate6")
    if (state.evaluation and state.value_revision == revision and (
        state.automation.config.auto_surrender and state.evaluation.get("loss", 0) > self.loss_threshold
        or "draw-offer" in state.flags and state.evaluation.get("draw", 0) > self.offer_draw_threshold)):
      peer = next(other for other in self.members.values() if other is not state)
      if (state.match_paired and peer.match_paired and not peer.terminal and not peer.tracker.history_interrupted
          and (peer.tracker.ply != tracker.ply or peer.value_revision != peer.tracker.revision)):
        if state.loss_peer_wait is None or state.loss_peer_wait[0] != revision:
          state.loss_peer_wait = revision, now
        if now - state.loss_peer_wait[1] < 1.0:
          return self._hold(state, "gate7")
    if (state.offer_retry_ply == tracker.ply and state.offer_ply == -1
        and now - state.offer_time < 30 and self._value_draw_allowed(state, "offer-draw")):
      return self._hold(state, "gate8")
    if command := self._value_draw(state, report, now, "offer-draw"):
      return command
    receipt = state.last_result or {}
    if (state.offer_ply == tracker.ply and now - state.offer_time < self._OFFER_SETTLE
        and receipt.get("command") == "offer-draw" and receipt.get("reason") == "button_submitted"):
      # QQ answers a refused offer with a notice just after the click. A source selected
      # under that notice would be interrupted, so let the notice appear and close first.
      return self._hold(state, "gate9")
    action = state.analysis[1]
    if action is None or action == (-1, -1) and not confirmed.skip_visible:
      return self._hold(state, "gate10")
    state.move_attempt = revision, count + 1, float("inf")
    command = self._queue(
      state, report, now, "move", dict(zip(("src", "dst"), action, strict=True))
    )
    state.move_check = dict(
      id=command.id, ply=tracker.ply, src=action[0], dst=action[1], result="awaiting_observation"
    )
    if count:
      print(f"move_retry match={state.match} ply={tracker.ply} attempt={count + 1} "
            f"id={command.id} src={action[0]} dst={action[1]}", flush=True)
    state.move_gate = "issued"
    return command

  def _analyze(self, observation, legal, search, prior_ready=None):
    prior = self.inference.analyze(
      observation, direction=self.direction, legal_actions=legal, allow_pass=True, top=1
    )
    if search is not None and prior.moves:
      if prior_ready is not None:
        prior_ready.set_result(prior)
      try:
        return self.inference.search(search, prior, 1)[0]
      except (OSError, ValueError, RuntimeError):
        pass
    return prior

  def _request_pair_exit(self, location):
    for member in self.members.values():
      if member.paired_location == location:
        member.leave_with_peer = location
        if member.pending and member.pending.command.kind in {"sit", "form", "ready"}:
          member.pending.revoked = True

  def _route(self, state, report, lobby, now):
    config = state.automation.config
    if (
      "settled" in report.flags
      or self._playing(report.frame)
      or state.match is not None
      and not state.terminal
    ):
      return None
    requested = (
      state.room != config.room_name
      or lobby.room_name not in (None, config.room_name)
      or state.table is not None
      and lobby.phase is Phase.TABLE
      and lobby.table_id != state.table
    )
    if not requested:
      return None
    if lobby.blocker is not None or lobby.own_id != config.own_id or now - state.last_route < 1.5:
      return None
    kind = args = None
    if state.room != config.room_name:
      kind, args = "target-room", {"room": state.room}
    elif lobby.phase is Phase.TABLE and lobby.table_id is not None and (
      lobby.return_available or "seat-receipt" in report.flags and report.frame and report.frame.setting_up
    ):
      kind, args = Action.LEAVE_TABLE.value, {"table_id": lobby.table_id}
    elif (
      lobby.phase is Phase.ROOM
      and lobby.room_name != config.room_name
      and "leave-room" in report.flags
    ):
      kind = Action.LEAVE_ROOM.value
    if kind is not None:
      state.last_route = now
      return self._queue(state, report, now, kind, args)
    return None

  def _act(self, state, report, observed, confirmed, decision, now):
    action = decision.action
    if action is not None:
      args = {}
      if action is Action.CONFIRM_SURRENDER:
        if state.confirmation_issued:
          state.status = "Confirmation submitted; waiting for QQ to show the outcome"
          return None
        state.confirmation_issued = True
      if action is Action.SURRENDER:
        if state.surrender_issued:
          state.automation.report_input(decision, False)
          state.status = "Surrender already issued for this match; checking QQ response"
          return None
        state.surrender_issued = True
      if action is Action.SIT:
        if state.table is not None and decision.table_id != state.table:
          state.automation.report_input(decision, False)
          state.status = "Waiting for verified seats at the requested table"
          return None
        args = {"table_id": decision.table_id, "seat": decision.seat}
      elif action is Action.LEAVE_TABLE:
        self._request_pair_exit((observed.room_name, decision.table_id))
        args = {"table_id": decision.table_id}
      elif action is Action.FORM:
        present = visible_layout(report.frame)
        if present is None:
          state.automation.report_input(decision, False)
          return None
        target = state.formation
        # One swap that QQ keeps refusing must not hold the seat until the table expels it.
        stuck = state.formation_failures >= self._FORMATION_RETRIES
        if stuck or not (state.formation_failed and target in self.layouts and target != present):
          choices = [
            layout for layout in choice(self.layout_pools)
            if layout != present and not (stuck and layout == target)
          ]
          if not choices:
            state.automation.report_input(decision, False)
            return None
          target = choice(choices)
          state.formation_failures = 0
        args = {"layout": target}
      if observed.phase in {Phase.MATCH, Phase.RESULT} and not state.match_paired:
        state.automation.report_input(decision, False)
        return None
      return self._queue(state, report, now, action.value, args, decision)
    if not state.match_paired or state.terminal:
      return None
    if decision.allow_dialog and "resign-confirm" not in report.flags:
      kind = (
        "decline-request"
        if "decline" in report.flags
        else "ack-notice"
        if "notice" in report.flags
        else None
      )
      if kind is not None and (kind not in state.sent_dialog or now - state.dialog_sent_at >= 1.5):
        state.dialog_sent_at = now
        state.sent_dialog.add(kind)
        return self._queue(state, report, now, kind)
    if decision.allow_play:
      return self._move(state, report, confirmed, now)
    return None

  def _save_incident(self, kind, member, state, report, seq):
    if self.incident_dir is None:
      return
    try:
      self.incident_dir.mkdir(parents=True, exist_ok=True)
      path = self.incident_dir / f"{kind}-{member}-{int(time()*1000)}-{seq}.json"
      record = {
        "member": member, "match": state.match, "ply": state.tracker.ply,
        "tracker": {
          "first": state.tracker.first, "turn": state.tracker.turn,
          "viewer": state.tracker.viewer, "direction": state.tracker.direction,
          "passes": list(map(int, state.tracker.passes)),
          "reason": state.tracker.reason,
          "opening_layout": (state.tracker.search_trace.layout.tolist()
                             if state.tracker.search_trace is not None else None),
          "events": [asdict(event) for event in state.tracker.events],
        },
        "last_move": state.move_check, "last_result": state.last_result, "flags": sorted(report.flags),
        "confirmed": asdict(state.tracker.frame) if state.tracker.frame else None,
        "frames": [(n, asdict(f)) for n, f in state.recent_frames],
      }
      path.write_text(json.dumps(record, separators=(",", ":")), encoding="utf-8")
      for old in sorted(self.incident_dir.glob(f"{kind}-{member}-*.json"))[:-20]:
        old.unlink(missing_ok=True)
      print(f"member={member} incident saved: {path.name}", flush=True)
    except OSError as exc:
      print(f"member={member} incident capture failed: {exc!r}", flush=True)

  def sync(self, member, session, seq, report: Report) -> tuple[Command | None, str]:
    result = self._sync(member, session, seq, report)
    state = self.members.get(member)
    # Outside a match every wait is worth a line: a seat that forms up and is never told to
    # press ready is removed by QQ after about ninety seconds (b, 2026-12-15 16:08).
    if state is not None and not state.match and state.status != state.status_logged:
      state.status_logged = state.status
      command = result[0]
      print(f"lobby_status member={member} at={strftime('%H:%M:%S')} status={state.status!r} "
            f"command={getattr(command, 'kind', None)} flags={sorted(report.flags)}", flush=True)
    return result

  def _sync(self, member, session, seq, report: Report) -> tuple[Command | None, str]:
    try:
      session = str(UUID(session))
    except (ValueError, TypeError, AttributeError):
      return None, "Invalid client session"
    with self._lock:
      if member not in self.members or type(seq) is not int or seq < 0:
        return None, "Invalid member or report sequence number"
      state = self.members[member]
      peer = self.members["b" if member == "a" else "a"]
      if session in state.retired or session == state.session and seq <= state.seq:
        return None, "Ignoring stale client report"
      if session != state.session:
        if len(state.retired) >= self._MAX_RETIRED_SESSIONS:
          return None, "Client session limit reached"
        self._new_session(state, session)
      now = monotonic()
      state.seq, state.seen, state.lobby, state.flags = seq, now, report.lobby, report.flags
      if "draw-accept" not in state.flags:
        state.accept_sent = False
      elif state.pending and state.pending.command.kind == "move":
        state.pending.revoked = True
      frame = report.frame
      state.setup_frame = frame if frame and frame.setting_up else None
      state.board_summary = None if frame is None else {
        "step": frame.step, "turn": frame.turn, "reliable": frame.reliable,
        "counts": [frame.owners.count(i) for i in range(4)],
        "setup": frame.setting_up, "playing": self._playing(frame),
      }
      state.local_paused = "paused" in report.flags
      reconnecting = self._reconnect_state(state, report, now)
      if state.pending is not None and state.pending.command.kind != "stop":
        if state.local_paused or reconnecting and state.pending.command.kind != "return-room":
          state.pending.revoked = True
      self._receive_ack(member, state, report.ack, now)
      lobby = self._pair_lobby(state, peer, report.lobby, now)
      if (
        lobby.phase is Phase.ROOM
        and peer.lobby is not None
        and peer.lobby.phase is Phase.ROOM
        and now - peer.seen <= self._VIEW_TIMEOUT
        and peer.match is None
        and state.match is None
        and not (peer.paused or peer.stopped or peer.local_paused or peer.stop_requested)
        and lobby.own_id == state.automation.config.own_id
        and peer.lobby.own_id == peer.automation.config.own_id
        and lobby.game_name == peer.lobby.game_name == state.automation.config.game_name
        and lobby.room_name == peer.lobby.room_name == state.room == peer.room
        and not (lobby.blocker or peer.lobby.blocker or lobby.table_id or peer.lobby.table_id)
      ):
        empty = {
          table.id
          for table in peer.lobby.tables
          if not table.active and table.seats == (0, 0, 0, 0)
        }
        shared = [
          table.id
          for table in lobby.tables
          if table.id in empty
          and not table.active
          and table.seats == (0, 0, 0, 0)
          and state.table in (None, table.id)
          and peer.table in (None, table.id)
        ]
        if shared:
          lobby = replace(lobby, shared_empty_table=shared[0])
      local = self._place(lobby, state.automation.config)
      if local and local[0].seats[(local[1] + 2) % 4] == state.automation.config.peer_id:
        state.paired_location = lobby.room_name, local[0].id
      if report.seat_left and state.departure_seen != report.seat_left[2]:
        room, table, state.departure_seen = report.seat_left
        if peer.paired_location == (room, table) and state.paired_location == (room, table):
          peer.leave_with_peer = room, table
          if peer.pending and peer.pending.command.kind in {"ready", "form"}:
            peer.pending.revoked = True
        state.paired_location = None
        state.seat_hint = None
        state.formation_location = state.readied_location = None
        state.formation = None
        state.formation_failed = False
      if state.leave_with_peer:
        if (report.seat_left and report.seat_left[:2] == state.leave_with_peer) or (
          lobby.phase is Phase.ROOM and not lobby.table_id and "seat-receipt" not in report.flags
        ) or (
          local and (lobby.room_name, local[0].id) != state.leave_with_peer
        ):
          state.leave_with_peer = state.paired_location = None
        elif (
          local
          and (lobby.room_name, local[0].id) == state.leave_with_peer
          and report.frame
          and report.frame.setting_up
          and not report.frame.match_started
        ):
          if (
            peer.leave_with_peer == state.leave_with_peer and peer.lobby
            and peer.lobby.phase is Phase.TABLE and now - peer.seen <= self._VIEW_TIMEOUT
            and "own-ready-badge" in peer.flags and "own-ready-badge" not in report.flags
            and not peer.match
          ):
            state.status = "Waiting for the ready partner to leave first"
            return None, state.status
          state.status = "Leaving the paired table before preparing again"
          if (
            not (state.pending or state.paused or state.local_paused or state.stopped)
            and now - state.last_route >= 1
          ):
            state.last_route = now
            return self._queue(
              state, report, now, "leave-table", {"table_id": local[0].id}
            ), state.status
          return None, state.status
      confirmed = None
      if not reconnecting:
        if not ({"notice", "decline"} & report.flags):
          state.sent_dialog.clear()
        self._terminal(state, lobby, report.frame, report.flags, now)
        if state.terminal and "settled" not in report.flags and not self._playing(report.frame):
          self._reset_match(state)
        if self._playing(report.frame) and state.match is None:
          state.match = uuid4().hex
          if state.automation.config.confirm_each_match:
            state.ready_held = True
          state.match_paired = bool(
            state.proof
            and now - state.proof[1] <= self._VIEW_TIMEOUT
            and peer.session is not None
            and now - peer.seen <= self._VIEW_TIMEOUT
          )
          state.match_lobby = state.proof[0] if state.match_paired else lobby
        if (
          state.match and not state.match_paired and not state.terminal and not state.four_seen
          and self._playing(report.frame) and report.frame.reliable
          and "seat-receipt" in state.flags and "seat-receipt" in peer.flags
          and peer.match and not peer.terminal and not peer.four_seen
          and now - peer.seen <= self._VIEW_TIMEOUT
          and tuple(report.frame.owners.count(i) for i in range(4)) == (25, 0, 25, 0)
        ):
          local = self._place(lobby, state.automation.config)
          other = self._place(peer.lobby, peer.automation.config)
          if (
            local and other and lobby.room_name == peer.lobby.room_name
            and local[0].id == other[0].id and (local[1] + 2) % 4 == other[1]
            and local[0].seats[other[1]] == state.automation.config.peer_id
          ):
            state.match_lobby, state.match_paired = lobby, True
        if (state.match and not state.terminal and self._playing(report.frame)
            and "seat-receipt" in report.flags and local and not peer.match
            and peer.lobby and peer.lobby.phase is Phase.ROOM and now - peer.seen <= self._VIEW_TIMEOUT
            and (state.leave_with_peer == (lobby.room_name, local[0].id) or not state.match_paired
                 or state.four_seen and peer.departure_seen and not peer.paired_location)):
          state.finish_unpaired = True
          state.match_paired = False
        self._duel_frame(state, report.frame, report.flags, now)
        if state.finish_unpaired:
          state.duel_frames = 0
        if not state.duel_frames or state.terminal:
          was_interrupted = state.tracker.history_interrupted
          if self.incident_dir is not None and report.frame is not None and (
            not state.recent_frames or state.recent_frames[-1][1] != report.frame
          ):
            state.recent_frames.append((seq, report.frame))
          confirmed = self._update_board(state, report.frame, now, peer)
          attempt = state.move_attempt
          if (attempt is not None and attempt[0] == state.tracker.revision and now - attempt[2] > 3.0
              and state.pending is None and now - state.retry_stall_logged > 3.0):
            # A due retry that is not sent costs the turn. Record what holds it back.
            state.retry_stall_logged = now
            frame = report.frame
            print(f"retry_stalled member={member} match={state.match} ply={state.tracker.ply} due={now - attempt[2]:.1f}s "
                  f"confirmed={confirmed is not None} interrupted={state.tracker.history_interrupted} "
                  f"frame=[my_turn={getattr(frame, 'my_turn', None)} turn={getattr(frame, 'turn', None)} "
                  f"selected={getattr(frame, 'selected', None)} reliable={getattr(frame, 'reliable', None)}] "
                  f"blink={state.source_blink} check={state.move_check} last={state.last_result} flags={sorted(report.flags)} "
                  f"gate={state.move_gate} status={state.status!r} paired={state.match_paired} "
                  f"offer=({state.offer_ply},{state.offer_retry_ply},{now - state.offer_time:.1f}) evaluation={state.evaluation}",
                  flush=True)
          frame = report.frame
          check = state.move_check
          if (frame is None or not frame.my_turn or state.terminal or state.pending is not None or state.job is not None
              or (check is not None and check["ply"] == state.tracker.ply)):
            state.own_turn_since = None
          elif state.own_turn_since is None:
            state.own_turn_since = now
          elif now - state.own_turn_since > 6.0 and now - state.own_turn_idle_logged > 5.0:
            # The clock runs on the own turn while no search or move was started. Record every gate.
            state.own_turn_idle_logged = now
            try:
              tracker = state.tracker
              print(f"own_turn_idle member={member} match={state.match} ply={tracker.ply} idle={now - state.own_turn_since:.1f}s "
                    f"confirmed={confirmed is not None} ready={confirmed is not None and ready(tracker, confirmed)} "
                    f"same_board={confirmed is not None and tracker.frame is not None and same_visible_board(tracker.frame, confirmed)} "
                    f"interrupted={tracker.history_interrupted} complete={tracker.history_complete} first_turn={tracker.awaiting_first_turn} "
                    f"tracker_turn={tracker.turn} frame=[turn={frame.turn} reliable={frame.reliable} selected={frame.selected}] "
                    f"paired={state.match_paired} unpaired_finish={state.finish_unpaired} duel={state.duel_frames} "
                    f"surrender={state.surrender is not None} blocker={getattr(lobby, 'blocker', None)} status={state.status!r} "
                    f"attempt={state.move_attempt} last={state.last_result} flags={sorted(report.flags)} gate={state.move_gate} "
                    f"differs={[(i, tracker.frame.owners[i], tracker.frame.kinds[i], confirmed.owners[i], confirmed.kinds[i]) for i in range(len(confirmed.owners)) if (tracker.frame.owners[i], tracker.frame.kinds[i]) != (confirmed.owners[i], confirmed.kinds[i])][:6] if confirmed is not None and tracker.frame is not None else None}", flush=True)
            except Exception as exc:  # diagnostics must never disturb play
              print(f"own_turn_idle member={member} unavailable: {exc!r}", flush=True)
          state.move_gate = "not_reached"
          if state.match and not state.terminal:
            self._off_turn_evaluation(state)
            self._check_team_loss(now)
          if self.incident_dir is not None and not was_interrupted and state.tracker.history_interrupted:
            self._save_incident('obs-gap', member, state, report, seq)
      check = state.move_check
      if check and check["result"] == "awaiting_observation" and state.tracker.ply > check["ply"]:
        delta = state.tracker.ply - check["ply"]
        events = list(state.tracker.events)
        if delta <= len(events):
          actual = next((e for e in events[-delta:] if e.actor == state.tracker.viewer), None)
          if actual:
            matched = (
              actual.passed
              if check["src"] == -1
              else (actual.src, actual.dst) == (check["src"], check["dst"])
            )
            check["result"] = "observed" if matched else "different_move_observed"
            if not matched:
              check.update(actual_src=actual.src, actual_dst=actual.dst, actual_pass=actual.passed)
              self._save_incident("move-mismatch", member, state, report, seq)
            print(
              f"member={member} move={check['id']} src={check['src']} dst={check['dst']} result={check['result']} ply={state.tracker.ply}",
              flush=True,
            )
      if state.table is not None and lobby.phase is Phase.ROOM:
        lobby = replace(lobby, tables=tuple(t for t in lobby.tables if t.id == state.table))
      observed = self._observation(state, lobby, report.frame, confirmed, report.flags, now)
      if state.stop_requested and state.pending is None:
        state.status = "Waiting for client to stop"
        return self._queue(state, report, now, "stop"), state.status
      available = (
        not state.paused and not state.stopped and not state.local_paused and state.pending is None
      )
      if reconnecting:
        state.status = "Waiting for QQ to rejoin the match; confirmed OBS retained"
        command = self._reconnect_action(state, report, now) if available else None
        return command, state.status
      if (available and state.match and state.surrender == state.match and not state.terminal
          and not state.duel_frames and (state.match_paired or state.finish_unpaired)):
        kind = None
        if "resign-confirm" in report.flags and (state.surrender_issued or state.surrender_sent):
          kind = "confirm-surrender"
        elif observed.resign_available and observed.blocker is None:
          kind = "surrender"
        if kind:
          if now >= state.button_retry_at:
            state.button_retry_at = now + (1.2 if kind == "confirm-surrender" else 2.0)
            state.surrender_issued = True
            print(f"decision_button_submit member={member} match={state.match} ply={state.tracker.ply} "
                  f"kind={kind} flags={sorted(report.flags)}", flush=True)
            return self._queue(state, report, now, kind), "Submitting verified surrender control"
          return None, "Waiting for the QQ surrender control to change"
      if state.manual_draw:
        kind, revision, expires = state.manual_draw
        if now >= expires or state.tracker.revision != revision or not self._value_draw_allowed(state, kind, manual=True):
          state.manual_draw = None
        elif available:
          state.manual_draw = None
          command = self._value_draw(state, report, now, kind, manual=True)
          if command:
            return command, "Executing operator draw request"
      if (available and state.match and (state.match_paired or state.finish_unpaired)
          and state.four_seen and not state.duel_frames and not state.terminal
          and "decline" in report.flags and "resign-confirm" not in report.flags):
        if "draw-accept" in report.flags:
          if self._value_draw_allowed(state, "accept-draw"):
            return self._value_draw(state, report, now, "accept-draw"), "Value head favors accepting this draw"
          if any(s.evaluation_job and s.evaluation_job[0] == s.tracker.revision
                 for s in ((state, peer) if state.match_paired and not state.finish_unpaired else (state,))):
            return None, "Evaluating draw request"
        if "decline-request" not in state.sent_dialog or now - state.dialog_sent_at >= 1.5:
          if "decline-request" not in state.sent_dialog and "draw-accept" in report.flags:
            voters = self._draw_voters(state, now)
            print(f"draw_declined member={member} match={state.match} ply={state.tracker.ply} "
                  f"threshold={self.accept_draw_threshold} "
                  f"votes={[(s.evaluation or {}).get('draw') for s in voters]} "
                  f"interrupted={state.tracker.history_interrupted} paired={state.match_paired}", flush=True)
          state.sent_dialog.add("decline-request")
          state.dialog_sent_at = now
          return self._queue(state, report, now, "decline-request"), "Declining incoming request"
        return None, "Waiting for request dialog to close"
      if state.finish_unpaired and state.match and "seat-receipt" in report.flags:
        state.status = "Finishing current match before rejoining partner"
        if not available:
          return None, state.status
        if "settled" in report.flags and "result-ack" in report.flags:
          return self._queue(state, report, now, "ack-result"), state.status
        if not state.terminal and state.match_lobby and lobby.own_id == state.automation.config.own_id:
          for flag, kind in (("notice", "ack-notice"), ("decline", "decline-request")):
            if flag in report.flags and now - state.dialog_sent_at >= 1.5:
              state.dialog_sent_at = now
              return self._queue(state, report, now, kind), state.status
          if lobby.blocker is None and self._playing(report.frame):
            return self._move(state, report, confirmed, now), state.status
        return None, state.status
      if (not state.match and lobby.phase in (Phase.ROOM, Phase.TABLE) and lobby.blocker is None
          and (peer.match and not peer.terminal or peer.leave_with_peer and lobby.phase is Phase.ROOM)):
        if state.pending and state.pending.command.kind in {"sit", "form", "ready"}:
          state.pending.revoked = True
        state.status = "Waiting for partner to finish the match or leave the table"
        return None, state.status
      if state.duel_frames and not state.terminal:
        state.automation.update(observed, now, input_enabled=False)
        if state.pending is not None and state.pending.command.kind not in {
          "offer-draw",
          "accept-draw",
          "stop",
        }:
          state.pending.revoked = True
        state.status = (
          "Duel detected; verifying opposite seats before requesting a draw"
          if state.duel_frames >= 2
          else "Waiting to confirm a duel"
        )
        command = self._duel_action(member, state, peer, report, now) if available else None
        return command, state.status
      enabled = (
        available
        and observed.blocker is not Blocker.VM_WARNING
        and (observed.phase not in {Phase.MATCH, Phase.RESULT} or state.match_paired)
      )
      if enabled and (route := self._route(state, report, lobby, now)) is not None:
        state.status = "Changing to the verified room or table"
        return route, state.status
      if (enabled and not state.match and not state.seat_hint and lobby.phase is Phase.UNKNOWN
          and lobby.blocker is None and "unassigned-empty-setup" in report.flags
          and "seat-receipt" not in report.flags and now - state.last_route >= 4):
        state.last_route = now
        state.status = "Verifying local account before leaving an unassigned empty table"
        return self._queue(state, report, now, "leave-unassigned-setup"), state.status
      if (
        available and local and not state.match and not state.pending and "seat-receipt" in report.flags
        and report.frame and report.frame.setting_up and not report.frame.match_started
        and peer.lobby and peer.lobby.phase is Phase.ROOM and now - peer.seen <= self._VIEW_TIMEOUT
        and now - state.last_opposite_check >= 5
      ):
        state.last_opposite_check = now
        state.status = "Checking the opposite seat while the partner is in the room"
        return self._queue(state, report, now, "verify-opposite"), state.status
      other = self._place(peer.lobby, peer.automation.config)
      hint = peer.seat_hint
      location = (
        (peer.lobby.room_name, other[0].id, other[1])
        if other
        else (hint[:3] if hint and now - hint[3] < 30 else None)
      )
      if (
        enabled
        and "browse-tables" in report.flags
        and lobby.phase is Phase.ROOM
        and lobby.blocker is None
        and lobby.room_name == state.room
        and lobby.own_id == state.automation.config.own_id
      ):
        target = state.table or (location[1] if location and location[0] == state.room else None)
        if (
          not target
          and not lobby.shared_empty_table
          and peer.lobby
          and peer.lobby.phase is Phase.ROOM
          and now - peer.seen <= self._VIEW_TIMEOUT
        ):
          target = "85"
        visible = [int(t.id) for t in report.lobby.tables if t.id.isdecimal()]
        if (
          target
          and target.isdecimal()
          and visible
          and not min(visible) <= int(target) <= max(visible)
          and now - state.last_route >= 1
        ):
          state.last_route = now
          action = Action.PAGE_UP if int(target) < min(visible) else Action.PAGE_DOWN
          state.status = "Locating the target table"
          return self._queue(state, report, now, action.value), state.status
      if (
        enabled
        and location
        and now - peer.seen <= self._VIEW_TIMEOUT
        and lobby.phase is Phase.ROOM
        and lobby.room_name == location[0] == state.room
        and lobby.own_id == state.automation.config.own_id
        and state.table in (None, location[1])
        and lobby.blocker is None
        and now - state.last_route >= 3
      ):
        _, desk_id, seat = location
        target_table = next((t for t in lobby.tables if t.id == desk_id), None)
        if target_table and target_table.seats[seat] is None and target_table.seats[(seat + 2) % 4] == 0:
          state.last_route = now
          state.status = "Reading the partner's public seat card"
          return self._queue(
            state, report, now, "inspect-seat", {"table_id": desk_id, "seat": seat}
          ), state.status
      if observed.formation is Formation.VERIFIED and local:
        state.formation_location = lobby.room_name, local[0].id
      elif observed.formation in (Formation.EDITABLE, Formation.FAILED) or (
        local and state.formation_location != (lobby.room_name, local[0].id)
      ):
        state.formation_location = state.readied_location = None
      if (
        local
        and (
          state.seat_hint
          or not any(state.automation.config.peer_id in t.seats for t in report.lobby.tables)
        )
        and observed.ready_available
        and (
          now - peer.seen > self._VIEW_TIMEOUT
          or peer.formation_location != (lobby.room_name, local[0].id)
        )
      ):
        observed = replace(observed, ready_available=False)
        if observed.formation is Formation.VERIFIED:
          state.status = "Formation verified; waiting for partner formation at this table"
          return None, state.status
      ready_wait = None
      if observed.ready_available:
        if state.ready_held or state.leave_with_peer or peer.leave_with_peer:
          ready_wait = "Ready held by operator or pending table departure"
        elif member == "b" and not peer.ready_held and "seat-receipt" in report.flags:
          peer_frame = peer.setup_frame
          # A second ready order can be answered "stale" and overwrite the first receipt (b, 2026-12-16
          # 16:55: it waited for a partner that was ready and QQ removed it from the table).
          locked_after_ready = (
            (peer.readied_location == (lobby.room_name, lobby.table_id)
             or (peer.last_result and peer.last_result.get("command") == "ready"
                 and peer.last_result.get("result") == "applied"))
            and peer_frame
            and peer_frame.setting_up and not peer_frame.setup_editable
            and not peer_frame.match_started and not peer_frame.spectating
            and "ready" not in peer.flags and "seat-receipt" in peer.flags
            and peer.formation is not None and visible_layout(peer_frame) == peer.formation
          )
          if not (now - peer.seen <= self._VIEW_TIMEOUT and peer.lobby
                  and peer.lobby.phase is Phase.TABLE and peer.lobby.table_id == lobby.table_id
                  and peer.formation_location == (lobby.room_name, lobby.table_id)
                  and ("own-ready-badge" in peer.flags or locked_after_ready)):
            ready_wait = "Waiting for partner ready confirmation at this table"
        if ready_wait:
          observed = replace(observed, ready_available=False)
      decision = state.automation.update(observed, now, input_enabled=enabled)
      if decision.allow_setup and local is not None:
        state.proof = lobby, now
      elif state.match is None:
        state.proof = None
      if (enabled and decision.action is None and observed.phase is Phase.TABLE
          and observed.formation is Formation.VERIFIED and "side-seat-empty" in report.flags):
        state.status = "Waiting for four players; an opponent seat is visibly empty"
        return None, state.status
      if ready_wait and decision.action is None:
        state.status = ready_wait
        return None, state.status
      if state.pending is not None:
        state.status = "Waiting for client acknowledgment"
      else:
        state.status = (
          "Stopped"
          if state.stopped
          else "Paused"
          if not enabled and (state.paused or "paused" in report.flags)
          else decision.detail
        )
        if state.loss_surrender and state.match and not state.terminal and state.surrender == state.match:
          state.status = "Waiting for QQ surrender or confirmation"
      command = self._act(state, report, observed, confirmed, decision, now) if enabled else None
      return command, state.status

  def _live_position(self, state):
    lobby = state.match_lobby if state.match else state.lobby
    if state.terminal or not lobby:
      return None
    frame = state.tracker.frame if state.match else state.setup_frame
    if not frame or (not state.match and lobby.phase is not Phase.TABLE):
      return None
    tracker = state.tracker
    events = list(tracker.events)[-8:] if state.match and not tracker.history_interrupted else []
    event = events[-1] if events else None
    kinds = list(frame.kinds)
    if state.match and tracker.game is not None and not tracker.history_interrupted:
      native = judge.observe_for(tracker.game, tracker.viewer, history_limit=0)["cells"]
      for i, owner in enumerate(frame.owners):
        if owner == tracker.viewer and native[i, 1] == owner and native[i, 2] >= 0:
          kinds[i] = int(native[i, 2])
    # Retain committed events across repeated frames. Tracker.event only describes the last poll.
    transitions = [
      [int(e.src), int(e.dst), e.outcome in (QUIET, ATTACKER), bool(e.outcome == BOTH), int(e.removed)]
      for e in events
    ]
    return dict(room=lobby.room_name, table=lobby.table_id, setup=not state.match,
                owners=frame.owners, kinds=kinds, transitions=transitions, match_id=state.match,
                move=[int(event.src), int(event.dst)] if event and event.src >= 0 and event.dst >= 0 else None)

  def _set_thresholds(self, changes, *, persist):
    values = {"loss": self.loss_threshold, "accept_draw": self.accept_draw_threshold,
              "offer_draw": self.offer_draw_threshold}
    if (not isinstance(changes, dict) or not changes or changes.keys() - values.keys()
        or any(type(v) not in (float, int) or not 0 <= v <= 1 for v in changes.values())):
      raise ValueError("Expected probabilities from 0 to 1")
    values.update(changes)
    if values["accept_draw"] > values["offer_draw"]:
      raise ValueError("Accept threshold must not exceed offer threshold")
    if persist and self.policy_path is not None:
      tmp = self.policy_path.with_suffix(".tmp-" + uuid4().hex)
      try:
        tmp.write_text(json.dumps(values), encoding="utf-8")
        tmp.replace(self.policy_path)
      finally:
        tmp.unlink(missing_ok=True)
    self.loss_threshold = values["loss"]
    self.accept_draw_threshold = values["accept_draw"]
    self.offer_draw_threshold = values["offer_draw"]
    return values

  def control(self, request: dict) -> dict:
    with self._lock:
      if not isinstance(request, dict):
        return {"ok": False, "detail": "Invalid admin request"}
      op = request.get("op")
      member = request.get("member", "all")
      if member not in ("a", "b", "all"):
        return {"ok": False, "detail": "Unknown member"}
      targets = self.members if member == "all" else {member: self.members[member]}
      if op == "set-thresholds":
        if member != "all":
          return {"ok": False, "detail": "Thresholds apply to both members"}
        try:
          values = self._set_thresholds(request.get("thresholds"), persist=True)
        except (ValueError, OSError) as exc:
          return {"ok": False, "detail": str(exc)}
        print(f"policy_thresholds updated={values}", flush=True)
        return {"ok": True, "thresholds": values}
      if op in {"offer-draw", "accept-draw"}:
        if member == "all":
          return {"ok": False, "detail": "Select client A or B"}
        state = targets[member]
        now = monotonic()
        if (state.pending or state.manual_draw or now - state.seen > self._VIEW_TIMEOUT
            or not self._value_draw_allowed(state, op, manual=True)
            or (op == "accept-draw" and state.accept_sent)
            or (op == "offer-draw" and self._offer_on_cooldown(state, now))):
          return {"ok": False, "detail": "Draw control unavailable or already submitted"}
        state.manual_draw = op, state.tracker.revision, now + self._COMMAND_TTL
        return {"ok": True}
      if op == "geometry":
        geometry = board()
        return {"ok": True, **{key: geometry[key].tolist()
                for key in ("coordinates", "terrain", "road_edges", "rail_edges", "rotations")}}
      if op in ("status", "live"):
        now = monotonic()
        return {
          "ok": True,
          "draw_policy": {"accept_above": self.accept_draw_threshold, "offer_above": self.offer_draw_threshold},
          "team_surrender_policy": {"both_loss_above": self.loss_threshold,
                                    "enabled": all(s.automation.config.auto_surrender for s in self.members.values())},
          "members": {
            name: {
              "room": state.room,
              "table_id": state.table,
              "observed_room": state.lobby.room_name if state.lobby else None,
              "observed_table_id": state.lobby.table_id if state.lobby else None,
              "obs_step": state.tracker.ply if state.match is not None else None,
              "evaluation": state.evaluation if state.match and not state.terminal else None,
              "obs_turn": state.tracker.turn if state.match is not None else None,
              "pending": state.pending.command.kind if state.pending else None,
              "last_result": state.last_result,
              "last_move": state.move_check.copy() if state.move_check else None,
              "auto_surrender": state.automation.config.auto_surrender,
              "pending_seconds": round(now - state.pending.sent, 1) if state.pending else None,
              "phase": (
                Phase.RESULT
                if state.terminal
                else Phase.MATCH
                if state.match
                else state.lobby.phase
                if state.lobby
                else Phase.UNKNOWN
              ).value,
              "paired": state.match_paired
              if state.match
              else bool(state.proof and now - state.proof[1] <= self._VIEW_TIMEOUT),
              "finishing_unpaired": state.finish_unpaired,
              "peer_exit_pending": state.leave_with_peer is not None,
              "history_interrupted": state.tracker.history_interrupted,
              "unclassified_exits": dict(state.tracker.unclassified_exits),
              "unrecovered_seconds": round(now - state.interrupted_since, 1)
              if state.interrupted_since is not None
              else None,
              "duel": state.duel_frames >= 2,
              "board": state.board_summary,
              **({"position": self._live_position(state)} if op == "live" else {}),
              "flags": sorted(state.flags),
              "reconnecting": state.reconnect_since is not None,
              "paused": state.paused,
              "ready_held": state.ready_held,
              "stopped": state.stopped,
              "stop_after_match": state.stop_after is not None,
              "connected": 0 <= now - state.seen <= self._VIEW_TIMEOUT
              and state.session is not None,
              "detail": state.status,
            }
            for name, state in targets.items()
          },
        }
      if op not in {"room", "table", "surrender", "stop-after-match", "hold-ready", "allow-ready", "pause", "resume", "stop"}:
        return {"ok": False, "detail": "Unknown admin operation"}
      room, table = request.get("room"), request.get("table_id")
      if op == "room" and (
        not isinstance(room, str)
        or not room.strip()
        or len(room) > 160
        or not room.strip().isprintable()
      ):
        return {"ok": False, "detail": "Invalid room name"}
      if op == "table" and (
        type(table) not in (str, int)
        or not str(table).isascii()
        or not str(table).isdigit()
        or not 0 < int(table) <= 9999
      ):
        return {"ok": False, "detail": "Invalid table number"}
      if op == "surrender" and any(
        state.match is None
        or state.terminal
        or not state.match_paired
        or state.duel_frames
        or state.reconnect_since is not None
        for state in targets.values()
      ):
        return {"ok": False, "detail": "No verified active match for the selected members"}
      if op in {"room", "table"}:
        for state in targets.values():
          place = state.paired_location
          if place and (room.strip() != place[0] if op == "room" else str(int(table)) != place[1]):
            self._request_pair_exit(place)
      for state in targets.values():
        if (
          op in {"pause", "stop"}
          and state.pending is not None
          and state.pending.command.kind != "stop"
        ):
          state.pending.revoked = True
        if state.pending and (
          op == "hold-ready" and state.pending.command.kind == "ready"
          or op in {"room", "table"} and state.pending.command.kind in {"sit", "form", "ready"}
        ):
          state.pending.revoked = True
        if op in {"hold-ready", "allow-ready"}:
          state.ready_held = op == "hold-ready"
        elif op == "room":
          state.room, state.table = room.strip(), None
        elif op == "table":
          state.table = str(int(table))
        elif op == "surrender":
          state.surrender = state.match
          state.operator_surrender = True
        elif op == "stop-after-match":
          if state.match is not None and not state.terminal:
            state.stop_after = state.match
          else:
            state.stopped = state.stop_requested = True
        elif op == "pause":
          state.paused = True
        elif op == "resume":
          state.stopped = state.paused = False
          state.stop_requested = False
          state.stop_after = None
        elif op == "stop":
          state.stopped = state.stop_requested = True
          state.stop_after = None
      return {"ok": True}
