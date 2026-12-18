from concurrent.futures import Future
from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
from junqi import PASS_ACTION, Kind, board, judge

from deepjunqi_qq import remote_session
from deepjunqi_qq.automation import AutomationConfig, Blocker, Observation, Phase, Table
from deepjunqi_qq.inference import Analysis, Suggestion
from deepjunqi_qq.remote_protocol import Ack, Report
from deepjunqi_qq.remote_session import Controller
from deepjunqi_qq.tracker import Event
from deepjunqi_qq.vision import Frame

LAYOUT = (1, 1, 2, 0, 2, 1, 7, 6, 8, 0, 5, 5, 4, 4, 10, 9, 3, 2, 6, 3, 9, 11, 0, 9, 10)
PAIR = Table("7", (1001, None, 2002, None))


def test_live_board_keeps_last_committed_arrow_and_own_rank():
  controller = Controller.__new__(Controller)
  tracker = remote_session.Tracker(64, -1)
  frame = opening()
  assert tracker.accept(frame)
  event = Event(2, 61, 120)
  tracker.events.append(event)
  tracker.event = None  # The next report repeats the same position.
  tracker.frame = replace(frame, kinds=(-1,) * len(frame.kinds))
  state = SimpleNamespace(match="test", match_lobby=lobby(), terminal=False, tracker=tracker)
  pos = controller._live_position(state)
  assert pos["move"] == [61, 120] and pos["transitions"][-1][:3] == [61, 120, True]
  for i, owner in enumerate(frame.owners):
    assert pos["kinds"][i] == (frame.kinds[i] if owner == 2 else -1)
  tracker.events.append(Event(1, passed=True))
  assert controller._live_position(state)["move"] is None


def opening():
  game = judge.reported_game(LAYOUT, 2, 2, direction=-1, allow_pass=True)
  cells = judge.observe_for(game, 2, history_limit=0)["cells"]
  owners, kinds = cells[:, 1:3].T
  # Even injected enemy ranks on one member's wire frame never enter the other OBS.
  visible = np.where(owners == 2, kinds, np.where(owners >= 0, Kind.ENGINEER, -1))
  return Frame(
    0,
    tuple(map(int, owners)),
    tuple(map(int, visible)),
    True,
    2,
    (),
    (),
    ((0, 0),) * len(owners),
    (0, 0),
    True,
    match_started=True,
    skip_visible=True,
  )


def test_selected_source_can_blink_through_recovery_delay_before_landing():
  controller = Controller.__new__(Controller)
  tracker = remote_session.Tracker(256, -1, strict_history=True)
  state = SimpleNamespace(tracker=tracker, move_check=None, stable=remote_session.StableFrames(),
                          pending_partner_exit=None, match_paired=True)
  frame = opening()
  for now in (0, 1):
    controller._update_board(state, frame, now)
  assert tracker.history_complete
  src, dst = 63, 68
  state.move_check = dict(ply=0, src=src, dst=dst, result="awaiting_observation")
  owners, kinds = list(frame.owners), list(frame.kinds)
  owners[src] = kinds[src] = -1
  hidden = replace(frame, owners=tuple(owners), kinds=tuple(kinds), red=(30,), yellow=(34,))
  for now in (2, 4, 6):
    controller._update_board(state, hidden, now)
    assert tracker.ply == 0 and not tracker.history_interrupted
  state.surrender = None
  state.move_check["submitted"] = True
  visible = replace(frame, selected=src)
  for now in (6.1, 6.2, 6.3):
    assert controller._update_board(state, hidden, now) is None
    confirmed = controller._update_board(state, visible, now + 0.04)
    assert confirmed is not None and confirmed.selected == src
    assert tracker.ply == 0 and not tracker.history_interrupted
  owners[dst], kinds[dst] = frame.owners[src], frame.kinds[src]
  landed = replace(frame, my_turn=False, turn=1, owners=tuple(owners), kinds=tuple(kinds),
                   yellow=(src,), red=(dst,), step=1)
  for now in (7, 8):
    controller._update_board(state, landed, now)
  assert tracker.ply == 1 and not tracker.history_interrupted
  assert (tracker.events[-1].src, tracker.events[-1].dst) == (src, dst)


def test_interrupted_source_blink_confirms_the_board_for_a_retry():
  controller = Controller.__new__(Controller)
  tracker = remote_session.Tracker(256, -1, strict_history=True)
  state = SimpleNamespace(tracker=tracker, move_check=None, stable=remote_session.StableFrames(),
                          pending_partner_exit=None, match_paired=True, surrender=None)
  frame = opening()
  for now in (0, 1):
    controller._update_board(state, frame, now)
  src, dst = 63, 68
  # The client selected the source, a notice interrupted it, and no destination was sent.
  state.move_check = dict(ply=0, src=src, dst=dst, result="awaiting_observation", submitted=False)
  owners, kinds = list(frame.owners), list(frame.kinds)
  owners[src] = kinds[src] = -1
  hidden = replace(frame, owners=tuple(owners), kinds=tuple(kinds))
  # Without an observed blink the stability filter still guards a lone visible frame.
  state.stable.update(None, 2)
  assert controller._update_board(state, frame, 2) is None
  for now in (3.0, 3.3, 3.6):
    assert controller._update_board(state, hidden, now) is None
    confirmed = controller._update_board(state, frame, now + 0.12)
    assert confirmed is not None and confirmed.selected is None
    assert tracker.ply == 0 and not tracker.history_interrupted
  # The blink evidence expires, and it never applies to another source or ply.
  state.stable.update(None, 9)
  assert controller._update_board(state, frame, 9) is None
  assert controller._update_board(state, hidden, 9.2) is None
  state.move_check["src"] = 64
  state.stable.update(None, 9.3)
  assert controller._update_board(state, frame, 9.3) is None


def test_peer_at_same_ply_does_not_block_local_retirement_verification():
  controller = Controller.__new__(Controller)
  before = opening()
  after = replace(before, owners=tuple(-1 if o == 2 else o for o in before.owners),
                  my_turn=False, turn=1)
  local = SimpleNamespace(frame=before, game=object(), viewer=2, history_interrupted=True,
                          first=2, history_complete=True, ply=60)
  remote = SimpleNamespace(first=0, history_complete=True, history_interrupted=False, ply=60)
  state = SimpleNamespace(tracker=local, match_paired=True, match_lobby=lobby())
  peer = SimpleNamespace(tracker=remote, match_paired=True, match_lobby=lobby(), terminal=False, seen=1)
  assert controller._recover_public_view(state, peer, after, 1) is None
  local.frame = after
  assert controller._recover_public_view(state, peer, after, 1) is False


def test_partner_confirms_only_a_capture_from_the_same_successor_board():
  controller = Controller.__new__(Controller)
  rotation = board()["rotations"][2]
  original = opening()
  peer_frame = replace(original, owners=tuple(-1 if owner == 2 else owner for owner in original.owners))
  own_frame = replace(peer_frame, owners=tuple(
    (owner + 2) % 4 if owner >= 0 else -1
    for owner in (peer_frame.owners[int(cell)] for cell in rotation)
  ))
  location = SimpleNamespace(room_name="room", table_id="7")
  common = dict(history_complete=True, history_interrupted=False)
  local = SimpleNamespace(match_paired=True, match_lobby=location,
                          tracker=SimpleNamespace(ply=92, first=0, frame=original, **common))
  event = Event(1, 100, 88, outcome=1, removed=4, captured_flag=True)
  peer = SimpleNamespace(
    match_paired=True, terminal=False, match_lobby=location, seen=10.0,
    tracker=SimpleNamespace(ply=93, first=2, last_own_flag_capture=(
      93, event, original.owners, peer_frame.owners
    ), **common),
  )
  assert controller._partner_capture(local, peer, own_frame, 10.0) == (
    3, int(rotation[100]), int(rotation[88])
  )
  assert controller._partner_capture(local, peer, original, 10.0) is None
  peer.tracker.ply += 1
  assert controller._partner_capture(local, peer, own_frame, 10.0) is not None
  local.tracker.frame = own_frame
  assert controller._partner_capture(local, peer, own_frame, 10.0) is None
  local.tracker.frame = original
  peer.tracker.last_own_flag_capture = None
  assert controller._partner_capture(local, peer, own_frame, 10.0) is None


def lobby(member="a", phase=Phase.TABLE):
  return Observation(
    phase,
    own_id=1001 if member == "a" else 2002,
    game_name="四国军棋",
    room_name="华山论剑2",
    tables=(PAIR,) if phase is Phase.TABLE else (),
    table_id="7" if phase is Phase.TABLE else None,
  )


def setup(layout):
  frame = opening()
  kinds = list(frame.kinds)
  for cell, kind in zip(board()["deployment_cells"][2], layout, strict=True):
    kinds[cell] = kind
  return replace(
    frame,
    kinds=tuple(kinds),
    my_turn=False,
    turn=None,
    match_started=False,
    setup_editable=True,
    setting_up=True,
    skip_visible=False,
  )


def duel_opening(step=0):
  frame = opening()
  return replace(
    frame,
    step=step,
    hud_visible=True,
    owners=tuple(owner if owner in (0, 2) else -1 for owner in frame.owners),
    kinds=tuple(kind if owner in (0, 2) else -1 for owner, kind in zip(frame.owners, frame.kinds)),
  )


class Loop:
  def __init__(self, monkeypatch, *, inference=None, layouts=()):
    self.now = 100.0
    self.sessions = {m: uuid4().hex for m in ("a", "b")}
    self.seqs = {"a": 0, "b": 0}
    monkeypatch.setattr(remote_session, "monotonic", lambda: self.now)
    monkeypatch.setattr(remote_session, "time", lambda: 1000 + self.now)
    cfg = AutomationConfig(1001, 2002, "华山论剑2", surrender_delay=0.5)
    self.controller = Controller(
      {"a": cfg, "b": replace(cfg, own_id=2002, peer_id=1001)}, inference, layouts
    )

  def report(
    self, member="a", *, seconds=0.3, where=None, frame=None, flags=(), ack=None, seat_left=None
  ):
    self.now += seconds
    self.seqs[member] += 1
    report = Report(
      f"{member}:{self.seqs[member]}",
      where or lobby(member),
      frame,
      frozenset(flags),
      ack,
      seat_left,
    )
    command, _ = self.controller.sync(member, self.sessions[member], self.seqs[member], report)
    if command is not None:
      assert command.stamp == report.stamp and command.until > 1000 + self.now
    return command

  def pair(self):
    assert self.report("b") is None
    assert self.report("a") is None
    assert self.report("a") is None

  def pair_both(self):
    self.pair()
    assert self.report("b") is None

  def play(self, *, frame=None, **kwargs):
    return self.report(where=Observation(Phase.UNKNOWN), frame=frame or opening(), **kwargs)


class ImmediateInference:
  history_length = 64

  def analyze(self, observation, **kwargs):
    assert observation["global"][1] == 0
    cells = observation["cells"]
    enemy = (cells[:, 1] >= 0) & (cells[:, 1] != 0)
    assert (cells[enemy, 2] == -1).all()
    assert PASS_ACTION in kwargs["legal_actions"]
    return Analysis((Suggestion(PASS_ACTION, None, None, 1, 1),), None, 1)


@pytest.mark.parametrize("loss_b,stale,dead_b,expected", [
  (0.95, False, False, (False, False)),
  (0.99, True, False, (False, False)),
  (0.95001, False, False, (True, True)),
  (0.01, False, True, (True, False)),
])
def test_joint_loss_is_current_strict_and_skips_eliminated(monkeypatch, loss_b, stale, dead_b, expected):
  loop = Loop(monkeypatch)
  a, b = loop.controller.members.values()
  frame = opening()
  for member, state, loss, turn in (("a", a, 0.99, 0), ("b", b, loss_b, 2)):
    state.match, state.match_lobby = member, lobby(member)
    state.match_paired = state.four_seen = True
    state.seen = loop.now
    removed = 0 if member == "a" else 2
    owners = tuple(-1 if dead_b and owner == removed else owner for owner in frame.owners)
    state.tracker.frame = replace(frame, owners=owners)
    state.tracker.turn = turn
    state.value_revision = state.tracker.revision
    state.evaluation = dict(loss=loss, ply=state.tracker.ply)
  if stale:
    b.value_revision -= 1
  loop.controller._check_team_loss(loop.now)
  assert (a.loss_surrender, b.loss_surrender) == expected
  assert (a.surrender, b.surrender) == tuple(s.match if flag else None for s, flag in zip((a,b), expected))
  for seat in (a, b):
    seat.automation.config = replace(seat.automation.config, auto_surrender=False)
    seat.surrender = None
    seat.loss_surrender = False
  loop.controller._check_team_loss(loop.now)
  assert a.surrender is None and b.surrender is None
  loop.controller.close()


def test_slow_search_uses_ready_prior_on_current_turn(monkeypatch):
  loop = Loop(monkeypatch, inference=ImmediateInference())
  loop.pair_both()
  loop.play()
  state = loop.controller.members["a"]
  loop.play()
  state.analysis = state.pending = state.move_attempt = None
  state.job = state.tracker.revision, Future()
  state.search_prior = Future()
  state.search_prior.set_result(Analysis((Suggestion(PASS_ACTION, None, None, 1, 1),), None, 1))
  state.search_deadline = loop.now + 1
  assert loop.play(seconds=0.3) is None
  cmd = loop.play(seconds=1)
  assert cmd and cmd.kind == "move" and cmd.args == {"src": -1, "dst": -1}
  loop.controller.close()


def test_destination_receipts_retry_until_board_changes(monkeypatch):
  loop = Loop(monkeypatch, inference=ImmediateInference())
  try:
    loop.pair_both()
    flags = ("desktop-board", "seat-receipt")
    loop.play(flags=flags)
    state = loop.controller.members["a"]
    loop.play(flags=flags)
    state.analysis = state.tracker.revision, (67, 68)
    command = loop.play(flags=flags)
    for _ in range(2):
      assert command.kind == "move" and command.args == {"src": 67, "dst": 68}
      assert loop.play(flags=flags, ack=Ack(command.id, "applied", "destination_submitted")) is None
      assert loop.play(flags=("seat-receipt",), seconds=5) is None
      command = loop.play(flags=flags)
    assert command.kind == "move"
  finally:
    loop.controller.close()


def current_peer_vote(loop, probability):
  a, b = loop.controller.members.values()
  t, pt = a.tracker, b.tracker
  b.match = "peer-game"
  b.match_lobby = lobby("b")
  b.match_paired = b.four_seen = True
  b.seen = loop.now
  pt.frame = opening()
  pt.turn = (t.turn + 2) % 4
  b.value_revision = pt.revision
  b.evaluation = dict(ply=pt.ply, draw=probability)


@pytest.mark.parametrize("probability, expected", [(0.50, "move"), (0.50001, "offer-draw")])
def test_value_draw_offer_on_normal_move_path(monkeypatch, probability, expected):
  class Model(ImmediateInference):
    def analyze(self, observation, **kwargs):
      return replace(super().analyze(observation, **kwargs), outcome=(1-probability, probability, 0))

  loop = Loop(monkeypatch, inference=Model())
  try:
    loop.pair_both()
    flags = ("draw-offer", "seat-receipt")
    command = None
    for _ in range(8):
      command = loop.play(flags=flags)
      if loop.controller.members["a"].tracker.frame:
        current_peer_vote(loop, 0.75)
      job = loop.controller.members["a"].job
      if job:
        job[1].result(timeout=2)
      if command:
        break
    assert command.kind == expected and loop.controller.lease("a") == command.id
    if expected == "offer-draw":
      assert loop.play(flags=flags, ack=Ack(command.id, "applied", "offer_still_visible")) is None
      current_peer_vote(loop, 0.75)
      retry = loop.play(flags=flags, seconds=0.7)
      assert retry.kind == "offer-draw" and retry.id != command.id
      next_move = loop.play(flags=flags, ack=Ack(retry.id, "applied", "offer_still_visible"))
      assert next_move.kind == "move"
      assert loop.controller._offer_on_cooldown(loop.controller.members["b"], loop.now)
  finally:
    loop.controller.close()


def test_move_waits_for_the_notice_that_answers_a_submitted_offer(monkeypatch):
  class Model(ImmediateInference):
    def analyze(self, observation, **kwargs):
      return replace(super().analyze(observation, **kwargs), outcome=(0.4, 0.6, 0))

  loop = Loop(monkeypatch, inference=Model())
  try:
    loop.pair_both()
    flags = ("draw-offer", "seat-receipt")
    command = None
    for _ in range(8):
      command = loop.play(flags=flags)
      if loop.controller.members["a"].tracker.frame:
        current_peer_vote(loop, 0.75)
      job = loop.controller.members["a"].job
      if job:
        job[1].result(timeout=2)
      if command:
        break
    assert command.kind == "offer-draw"
    assert loop.play(flags=flags, ack=Ack(command.id, "applied", "button_submitted")) is None
    assert loop.play(flags=flags, seconds=0.5) is None
    assert loop.play(flags=flags, seconds=1.2).kind == "move"
  finally:
    loop.controller.close()


@pytest.mark.parametrize("probability,recognized,stale,expected", [
  (0.50, True, False, "decline-request"),
  (0.50001, True, False, "accept-draw"),
  (1.0, False, False, "decline-request"),
  (1.0, True, True, "decline-request"),
])
def test_value_draw_reply_to_timed_popup(monkeypatch, probability, recognized, stale, expected):
  loop = Loop(monkeypatch)
  try:
    loop.pair_both()
    loop.play()
    loop.play()
    state = loop.controller.members["a"]
    current_peer_vote(loop, 0.75)
    state.evaluation = dict(ply=state.tracker.ply, draw=probability)
    state.value_revision = state.tracker.revision - int(stale)
    flags = ("decline", "draw-accept") if recognized else ("decline",)
    command = loop.report(where=Observation(Phase.UNKNOWN), flags=flags)
    assert command.kind == expected and loop.controller.lease("a") == command.id
    if expected == "accept-draw":
      assert loop.report(where=Observation(Phase.UNKNOWN), flags=flags, ack=Ack(command.id, "applied")) is None
      assert loop.report(where=Observation(Phase.UNKNOWN), flags=flags) is None
  finally:
    loop.controller.close()


@pytest.mark.parametrize("peer_draw,solo,expected", [(0.5, False, False), (0.51, False, True), (0.0, True, True)])
def test_draw_requires_every_present_account(monkeypatch, peer_draw, solo, expected):
  loop = Loop(monkeypatch)
  try:
    loop.pair_both()
    loop.play()
    loop.play()
    a = loop.controller.members["a"]
    current_peer_vote(loop, peer_draw)
    a.flags = {"draw-accept"}
    a.finish_unpaired = solo
    a.evaluation = dict(ply=a.tracker.ply, draw=0.9)
    a.value_revision = a.tracker.revision
    assert loop.controller._value_draw_allowed(a, "accept-draw") == expected
  finally:
    loop.controller.close()


@pytest.mark.parametrize("peer_draw,expected", [(0.5, False), (0.51, True)])
def test_eliminated_seat_answers_a_draw_request_with_its_partners_vote(monkeypatch, peer_draw, expected):
  loop = Loop(monkeypatch)
  try:
    loop.pair_both()
    loop.play()
    loop.play()
    a, b = loop.controller.members.values()
    current_peer_vote(loop, peer_draw)
    t, pt = a.tracker, b.tracker
    t.frame = replace(t.frame, owners=tuple(-1 if o == t.viewer else o for o in t.frame.owners))
    pt.frame = replace(pt.frame, owners=tuple(-1 if o == (pt.viewer + 2) % 4 else o for o in pt.frame.owners))
    a.flags = {"draw-accept"}
    a.evaluation = None
    assert loop.controller._value_voters(a, loop.now) == ()
    assert loop.controller._value_draw_allowed(a, "accept-draw") == expected
  finally:
    loop.controller.close()


def test_operator_offer_expires_and_requires_same_turn(monkeypatch):
  loop = Loop(monkeypatch)
  try:
    loop.pair_both()
    for _ in range(3):
      loop.play(flags=("draw-offer",))
    control = loop.controller.control
    assert not control({"op": "offer-draw", "member": "all"})["ok"]
    assert not control({"op": "accept-draw", "member": "a"})["ok"]
    assert control({"op": "offer-draw", "member": "a"})["ok"]
    assert loop.play(seconds=3, flags=("draw-offer",)) is None
    assert control({"op": "offer-draw", "member": "a"})["ok"]
    cmd = loop.play(flags=("draw-offer",))
    assert cmd.kind == "offer-draw" and loop.controller.lease("a") == cmd.id
    loop.play(flags=())
    assert loop.controller.lease("a") is None
  finally:
    loop.controller.close()


def test_popup_waits_for_fresh_evaluation_and_retries_blocked_accept(monkeypatch):
  loop = Loop(monkeypatch)
  try:
    loop.pair_both()
    for _ in range(3):
      loop.play()
    state = loop.controller.members["a"]
    current_peer_vote(loop, 0.75)
    future = Future()
    state.evaluation_job = state.tracker.revision, state.tracker.ply, future
    flags = ("decline", "draw-accept")
    def popup(**kwargs):
      return loop.report(where=Observation(Phase.UNKNOWN), flags=flags, **kwargs)
    assert popup() is None
    future.set_result(Analysis((), (0.01, 0.97, 0.02), None))
    cmd = popup()
    assert cmd.kind == "accept-draw"
    retry = popup(ack=Ack(cmd.id, "blocked"))
    assert retry.kind == "accept-draw" and retry.id != cmd.id
    assert loop.controller.lease("a") == retry.id
    loop.report(where=Observation(Phase.UNKNOWN))
    assert loop.controller.lease("a") is None
  finally:
    loop.controller.close()


def test_bootstrap_with_two_partial_room_views(monkeypatch):
  loop = Loop(monkeypatch)
  try:
    leader = loop.controller.members["a"].automation
    leader.config = replace(leader.config, bootstrap=True)
    empty = Table("12", (0, 0, 0, 0))
    partial = Table("13", (0, None, None, None))
    room = replace(lobby(phase=Phase.ROOM), tables=(empty, partial))
    assert loop.report(where=room) is None
    assert loop.report(where=room) is None
    assert loop.report("b", where=replace(room, own_id=2002)) is None
    command = loop.report(where=room) or loop.report(where=room)
    assert command.kind == "sit" and command.args == {"table_id": "12", "seat": 0}
    state = loop.controller.members["a"]
    state.formation, state.formation_location = LAYOUT, (room.room_name, "11")
    loop.report(where=room, ack=Ack(command.id, "applied"))
    assert state.formation is None and state.formation_location is None
    follower = replace(room, own_id=2002, tables=(Table("12", (None, 0, 0, 0)),))
    occupied = replace(follower, tables=(Table("12", (None, 0, 3456, 0)),))
    assert loop.report("b", where=occupied) is None
    inspect = loop.report("b", where=follower)
    assert inspect.kind == "inspect-seat" and inspect.args == command.args
  finally:
    loop.controller.close()


def test_acks_bind_current_command_and_uncertain_move_never_repeats(monkeypatch):
  def submit(function, *args, **kwargs):
    result = Future()
    result.set_result(function(*args, **kwargs))
    return result

  loop = Loop(monkeypatch, inference=ImmediateInference())
  loop.controller._executor.shutdown()
  monkeypatch.setattr(loop.controller, "_executor", SimpleNamespace(submit=submit))
  loop.pair()
  assert loop.play() is None
  assert loop.play() is None
  assert loop.play() is None  # start inference
  move = loop.play(seconds=6)  # peer's stale bridge does not interrupt this member's match
  assert move.kind == "move" and move.args == {"src": -1, "dst": -1}
  assert loop.play(ack=Ack("other", "blocked")) is None
  assert loop.play(ack=Ack(move.id, "blocked")) is None
  retry = loop.play(seconds=1)
  assert retry.kind == "move" and retry.id != move.id
  assert loop.play(ack=Ack(retry.id, "failed")) is None
  assert loop.play(seconds=8) is None


def test_restart_retires_old_uuid_and_refuses_unverified_active_match(monkeypatch):
  loop = Loop(monkeypatch, inference=ImmediateInference())
  try:
    loop.pair()
    loop.play()
    old = loop.sessions["a"]
    stale = Report("still-old", lobby(), opening())
    assert loop.controller.sync("a", old, loop.seqs["a"], stale)[0] is None
    loop.sessions["a"] = uuid4().hex
    loop.seqs["a"] = 0
    for _ in range(4):
      assert loop.play() is None
    assert loop.controller.sync("a", old, 9999, stale)[0] is None
    assert loop.controller.control({"op": "surrender", "member": "a"})["ok"] is False
  finally:
    loop.controller.close()


def test_formation_requires_matching_board_after_ack_before_ready(monkeypatch):
  wanted = tuple(map(int, judge.random_layouts(seed=5)[2]))
  loop = Loop(monkeypatch, layouts=(wanted,))
  try:
    original = replace(setup(LAYOUT), reliable=False)
    assert loop.report("b") is None
    assert loop.report(frame=original, flags=("ready",)) is None
    form = loop.report(frame=original, flags=("ready",))
    assert form.kind == "form" and form.args == {"layout": wanted}
    assert form.until - (1000 + loop.now) > 10
    assert loop.report(frame=original, flags=("ready",), seconds=9) is None
    assert loop.report(frame=original, flags=("ready",), ack=Ack(form.id, "applied")) is None
    assert loop.report(frame=original, flags=("ready",)) is None
    applied = replace(setup(wanted), reliable=False)
    assert loop.report(frame=applied, flags=("ready",)) is None
    ready = loop.report(frame=applied, flags=("ready",))
    assert ready.kind == "ready" and ready.args == {}
  finally:
    loop.controller.close()


def test_formation_that_keeps_failing_moves_on_to_another_layout(monkeypatch):
  first, second = (tuple(map(int, layout)) for layout in judge.random_layouts(seed=5)[2:4])
  assert first != second
  loop = Loop(monkeypatch, layouts=(first, second))
  try:
    original = replace(setup(LAYOUT), reliable=False)
    assert loop.report("b") is None

    def next_form(ack=None):
      for _ in range(12):
        command = loop.report(frame=original, flags=("ready",), ack=ack, seconds=1)
        ack = None
        if command is not None:
          assert command.kind == "form"
          return command
      raise AssertionError("no formation command")

    form = next_form()
    refused = form.args["layout"]
    targets = []
    for _ in range(3):
      targets.append(form.args["layout"])
      form = next_form(Ack(form.id, "failed"))
    assert targets == [refused] * 3
    assert form.args["layout"] != refused
  finally:
    loop.controller.close()


def test_restarted_server_recognizes_locked_training_layout(monkeypatch):
  wanted = tuple(map(int, judge.random_layouts(seed=5)[2]))
  loop = Loop(monkeypatch, layouts=(wanted,))
  try:
    loop.pair_both()
    locked = replace(setup(wanted), setup_editable=False, reliable=False)
    for _ in range(3):
      assert loop.report(frame=locked, flags=("seat-receipt",)) is None
    state = loop.controller.members["a"]
    assert state.formation == wanted
    assert state.formation_location == (lobby().room_name, lobby().table_id)
  finally:
    loop.controller.close()


def test_interrupted_observation_does_not_request_resignation(monkeypatch):
  loop = Loop(monkeypatch)
  try:
    loop.pair()
    loop.play()
    state = loop.controller.members["a"]
    state.tracker.history_interrupted = True
    state.tracker.ply = 214
    state.interrupted_since = loop.now - 60
    frame = opening()
    owners = list(frame.owners)
    owners[next(i for i, owner in enumerate(owners) if owner == 2)] = -1
    frame = replace(frame, owners=tuple(owners), reliable=True, my_turn=True, skip_visible=True)
    obs = loop.controller._observation(state, lobby(), frame, None, {"desktop-board", "resign"}, loop.now)
    assert state.match and state.match_paired
    assert state.surrender is None and not obs.resign_available
  finally:
    loop.controller.close()


def test_threshold_control_persists_only_valid_changes(monkeypatch, tmp_path):
  loop = Loop(monkeypatch)
  try:
    controller = loop.controller
    controller.policy_path = tmp_path / "thresholds.json"
    def update(values):
      return controller.control({"op": "set-thresholds", "thresholds": values})
    assert update({"loss": 0.97})["ok"]
    assert controller.control({"op": "status"})["team_surrender_policy"]["both_loss_above"] == 0.97
    persisted = controller.policy_path.read_bytes()
    for invalid in ({"loss": True}, {"loss": float("nan")}, {"accept_draw": 0.99}):
      assert not update(invalid)["ok"]
      assert controller.policy_path.read_bytes() == persisted
    assert update({"loss": 0.95})["ok"]
  finally:
    loop.controller.close()


def test_second_ready_accepts_confirmed_locked_layout_without_badge(monkeypatch):
  wanted = tuple(map(int, judge.random_layouts(seed=5)[2]))
  loop = Loop(monkeypatch, layouts=(wanted,))
  try:
    loop.pair_both()
    for member in ("a", "b"):
      for _ in range(3):
        form = loop.report(member, frame=setup(LAYOUT), flags=("seat-receipt", "ready"))
        if form:
          break
      assert form.kind == "form"
      loop.report(member, frame=setup(wanted), flags=("seat-receipt", "ready"),
                  ack=Ack(form.id, "applied", "layout_verified"))
    for _ in range(4):
      assert loop.report("b", frame=setup(wanted), flags=("seat-receipt", "ready")) is None
    ready = None
    for _ in range(4):
      ready = loop.report("a", frame=setup(wanted), flags=("seat-receipt", "ready"))
      if ready:
        break
    assert ready.kind == "ready"
    loop.report("a", frame=replace(setup(wanted), setup_editable=False), flags=("seat-receipt",),
                ack=Ack(ready.id, "applied", "button_submitted"))
    for _ in range(4):
      ready = loop.report("b", frame=setup(wanted), flags=("seat-receipt", "ready"))
      if ready:
        break
    assert ready.kind == "ready"
  finally:
    loop.controller.close()


def test_pause_revokes_lease_and_stop_waits_for_pending_ack(monkeypatch):
  wanted = tuple(map(int, judge.random_layouts(seed=5)[2]))
  loop = Loop(monkeypatch, layouts=(wanted,))
  try:
    original = setup(LAYOUT)
    loop.report("b")
    loop.report(frame=original)
    form = loop.report(frame=original)
    assert loop.controller.lease("a") == form.id
    assert loop.controller.control({"op": "pause", "member": "a"})["ok"]
    assert loop.controller.lease("a") is None
    assert loop.controller.control({"op": "resume", "member": "a"})["ok"]
    assert loop.controller.lease("a") is None  # a cancelled ticket never regains a lease
    assert loop.controller.control({"op": "stop", "member": "a"})["ok"]
    assert loop.report(frame=original) is None  # client still resolving the revoked command
    end = loop.report(frame=original, ack=Ack(form.id, "failed"))
    assert end.kind == "stop" and loop.controller.lease("a") == end.id
    assert loop.report(frame=original, ack=Ack(end.id, "applied")) is None
    assert loop.controller.lease("a") is None
  finally:
    loop.controller.close()


def test_verified_lobby_eviction_ends_stale_match_only_after_board_disappears(monkeypatch):
  loop = Loop(monkeypatch)
  try:
    loop.pair()
    loop.play()
    state = loop.controller.members["a"]
    previous = state.match
    assert previous
    eviction = replace(lobby(phase=Phase.UNKNOWN), blocker=Blocker.KICKED, return_available=True)
    for frame, notice in ((opening(), eviction), (None, replace(eviction, own_id=2002))):
      for _ in range(2):
        loop.report(where=notice, frame=frame, seconds=1)
        assert state.match == previous
    loop.report(where=eviction)
    assert state.match == previous
    loop.report(where=eviction, seconds=1)
    assert state.match is None
  finally:
    loop.controller.close()


def test_surrender_ack_is_required_and_stop_waits_for_terminal(monkeypatch):
  loop = Loop(monkeypatch)
  try:
    seat = loop.controller.members["a"]
    seat.automation.config = replace(seat.automation.config, auto_surrender=False)
    loop.pair()
    assert loop.play() is None
    assert loop.controller.control({"op": "surrender", "member": "a"})["ok"]
    assert loop.controller.control({"op": "stop-after-match", "member": "a"})["ok"]
    for _ in range(4):
      surrender = loop.play(flags=("resign",))
      if surrender is not None:
        break
    assert surrender.kind == "surrender"
    assert loop.report(where=Observation(Phase.UNKNOWN), flags=("resign-confirm",)) is None
    assert (
      loop.report(
        where=Observation(Phase.UNKNOWN),
        flags=("resign-confirm",),
        ack=Ack(surrender.id, "applied"),
      )
      is None
    )
    confirm = loop.report(where=Observation(Phase.UNKNOWN), flags=("resign-confirm",), seconds=8)
    assert confirm.kind == "confirm-surrender"
    assert loop.report(where=Observation(Phase.UNKNOWN), flags=("resign-confirm",),
                       ack=Ack(confirm.id, "applied")) is None
    retry = loop.report(where=Observation(Phase.UNKNOWN), flags=("resign-confirm",), seconds=1.3)
    assert retry.kind == "confirm-surrender" and retry.id != confirm.id
    confirm = retry
    status = loop.controller.control({"op": "status", "member": "a"})["members"]["a"]
    assert status["stop_after_match"] and not status["stopped"]
    assert (
      loop.report(
        where=Observation(Phase.UNKNOWN), flags=("settled",), ack=Ack(confirm.id, "applied")
      )
      is None
    )
    assert loop.report(where=Observation(Phase.UNKNOWN), flags=("settled",)).kind == "stop"
    assert loop.controller.control({"op": "status", "member": "a"})["members"]["a"]["stopped"]
  finally:
    loop.controller.close()


def test_route_reconfigures_then_verified_leave_but_does_not_switch_live_board(monkeypatch):
  loop = Loop(monkeypatch)
  try:
    assert loop.controller.control({"op": "room", "member": "a", "room": "华山论剑1"})["ok"]
    in_room = lobby(phase=Phase.ROOM)
    target = loop.report(where=in_room)
    assert (target.kind, target.args) == ("target-room", {"room": "华山论剑1"})
    assert loop.report(where=in_room, flags=("leave-room",), ack=Ack(target.id, "applied")) is None
    exit_room = loop.report(where=in_room, seconds=2, flags=("leave-room",))
    assert (exit_room.kind, exit_room.args) == ("leave-room", {})
    new_room = replace(in_room, room_name="华山论剑1")
    assert loop.report(where=new_room, ack=Ack(exit_room.id, "applied")) is None
    assert loop.controller.control({"op": "room", "member": "a", "room": "华山论剑3"})["ok"]
    assert loop.report(where=new_room, frame=opening()) is None
  finally:
    loop.controller.close()


def test_duel_waits_for_both_openings_then_correlates_exact_draw_ack(monkeypatch):
  loop = Loop(monkeypatch, inference=ImmediateInference())
  try:
    loop.pair_both()
    small = duel_opening()
    assert loop.play(frame=small, flags=("draw-offer",)) is None
    assert loop.play(frame=small, flags=("draw-offer", "resign")) is None
    assert loop.controller.control({"op": "surrender", "member": "a"})["ok"] is False
    assert loop.play(member="b", frame=small) is None
    assert loop.play(frame=small, flags=("draw-offer",)) is None
    assert loop.play(member="b", frame=small) is None
    offer = loop.play(frame=small, flags=("draw-offer",))
    assert offer.kind == "offer-draw" and offer.args == {}
    assert loop.controller.lease("a") == offer.id

    unknown = Observation(Phase.UNKNOWN)
    popup = ("decline", "draw-accept")
    assert loop.report("b", where=unknown, flags=popup) is None
    assert loop.controller.lease("a") is None  # current peer popup prevents a fresh offer click
    assert loop.play(frame=small, ack=Ack("unrelated", "applied")) is None
    assert loop.report("b", where=unknown, flags=popup) is None
    assert loop.play(frame=small, ack=Ack(offer.id, "applied")) is None
    accept = loop.report("b", where=unknown, flags=popup)
    assert accept.kind == "accept-draw" and accept.args == {}
    assert loop.controller.lease("b") == accept.id
    assert loop.report("b", where=unknown, flags=popup, ack=Ack(accept.id, "applied")) is None
    assert loop.report("b", where=unknown, flags=popup) is None
    assert loop.play(frame=small, flags=("draw-offer",)) is None
  finally:
    loop.controller.close()


def test_duel_stale_draw_popup_and_ambiguous_offer_result_never_accept(monkeypatch):
  loop = Loop(monkeypatch)
  try:
    loop.pair_both()
    small = duel_opening()
    for member in ("a", "a", "b", "b"):
      assert loop.play(member=member, frame=small) is None
    unknown = Observation(Phase.UNKNOWN)
    popup = ("decline", "draw-accept")
    assert loop.report("b", where=unknown, flags=popup) is None
    assert loop.play(frame=small, flags=("draw-offer",)) is None
    assert loop.play(member="b", frame=small) is None
    offer = loop.play(frame=small, flags=("draw-offer",))
    assert offer.kind == "offer-draw"
    assert loop.play(frame=small, ack=Ack(offer.id, "failed")) is None
    assert loop.report("b", where=unknown, flags=popup) is None
    assert loop.play(member="b", frame=small, flags=("draw-offer",), seconds=1.5) is None
    assert loop.play(frame=small, flags=("draw-offer",)) is None
  finally:
    loop.controller.close()


def test_duel_opening_must_be_fresh_without_earlier_four_player_evidence(monkeypatch):
  loop = Loop(monkeypatch)
  try:
    loop.pair_both()
    small = duel_opening()
    assert loop.play() is None
    for _ in range(2):
      assert loop.play(frame=small, flags=("draw-offer",)) is None
      assert loop.play(member="b", frame=duel_opening(step=21), flags=("draw-offer",)) is None
    status = loop.controller.control({"op": "status"})["members"]
    assert not status["a"]["duel"] and not status["b"]["duel"]
  finally:
    loop.controller.close()


def test_duel_without_hud_uses_paired_intact_deployment_and_current_clock(monkeypatch):
  loop = Loop(monkeypatch)
  try:
    loop.pair_both()
    small = replace(duel_opening(step=None), hud_visible=False)
    opposite = replace(small, turn=0, my_turn=False)
    missing_clock = replace(small, turn=None, my_turn=False)
    marked_move = replace(small, red=(0,))
    for frame in (missing_clock, marked_move):
      assert loop.play(frame=frame, flags=("draw-offer",)) is None
    assert loop.controller.members["a"].duel_frames == 0
    for _ in range(2):
      assert loop.play(member="b", frame=opposite) is None
    assert loop.play(frame=small, flags=("draw-offer",)) is None
    assert loop.play(frame=small, flags=("draw-offer",)).kind == "offer-draw"
  finally:
    loop.controller.close()


def test_duel_accept_retries_only_within_offer_validity(monkeypatch):
  loop = Loop(monkeypatch)
  try:
    loop.pair_both()
    small = duel_opening()
    for member in ("a", "a", "b", "b"):
      assert loop.play(member=member, frame=small) is None
    offer = loop.play(frame=small, flags=("draw-offer",))
    assert offer.kind == "offer-draw"
    assert loop.play(frame=small, ack=Ack(offer.id, "applied")) is None
    unknown = Observation(Phase.UNKNOWN)
    popup = ("decline", "draw-accept")
    accept = loop.report("b", where=unknown, flags=popup, seconds=2.5)
    assert accept.kind == "accept-draw"
    assert loop.report("b", where=unknown, flags=popup, ack=Ack(accept.id, "blocked")) is None
    assert loop.play(frame=small) is None
    retry = loop.report("b", where=unknown, flags=popup, seconds=0.7)
    assert retry.kind == "accept-draw" and retry.id != accept.id
    assert retry.until < 1000 + loop.now + Controller._COMMAND_TTL
    assert loop.report("b", where=unknown, flags=popup, ack=Ack(retry.id, "stale")) is None
    assert loop.report("b", where=unknown, flags=popup, seconds=2) is None
    assert loop.play(member="b", frame=small) is None
    new_offer = loop.play(frame=small, flags=("draw-offer",))
    assert new_offer.kind == "offer-draw" and new_offer.id != offer.id
  finally:
    loop.controller.close()


def test_reconnect_has_priority_without_releasing_active_match_or_tracker(monkeypatch):
  loop = Loop(monkeypatch)
  try:
    loop.pair()
    for _ in range(4):
      assert loop.play() is None
    state = loop.controller.members["a"]
    original = state.match, state.tracker.frame, state.tracker.revision, state.stable
    assert original[0] and original[1] is not None
    prompt = replace(lobby(phase=Phase.UNKNOWN), blocker=Blocker.RECONNECT, return_available=True)
    blocked = replace(prompt, return_available=False)
    assert loop.report(where=blocked, flags=("settled", "resign-confirm")) is None
    reconnect = loop.report(where=prompt)
    assert reconnect.kind == "return-room" and reconnect.args == {}
    assert loop.controller.lease("a") == reconnect.id
    assert loop.controller.control({"op": "surrender", "member": "a"})["ok"] is False
    assert loop.report(where=prompt, ack=Ack(reconnect.id, "blocked")) is None
    retry = loop.report(where=prompt, seconds=1)
    assert retry.kind == "return-room" and retry.id != reconnect.id
    assert loop.report(where=prompt, ack=Ack(retry.id, "blocked")) is None
    assert loop.report(where=prompt, seconds=2) is None
    late = loop.report(where=prompt, seconds=25)
    assert late and late.kind == "return-room"
    assert loop.report(where=prompt, ack=Ack(late.id, "applied")) is None
    for _ in range(3):
      assert loop.report(where=lobby(phase=Phase.HALL)) is None
    assert (state.match, state.tracker.frame, state.tracker.revision, state.stable) == original
    assert not state.terminal and state.reconnect_since is not None
    assert loop.play() is None
    assert state.reconnect_since is None and state.match == original[0]
  finally:
    loop.controller.close()


def test_peer_departure_relay_requires_paired_table_and_setup(monkeypatch):
  loop = Loop(monkeypatch)
  try:
    loop.pair_both()
    room = lobby("a", Phase.ROOM)
    notice = (room.room_name, "7", "departure1")
    loop.report("a", where=room, seat_left=notice)
    # A delayed lobby frame or active match cannot produce a close-board command.
    command = loop.report("b", frame=opening())
    assert command is None or command.kind != "leave-table"
    command = loop.report("b", frame=setup(LAYOUT))
    assert command.kind == "leave-table" and command.args == {"table_id": "7"}
    loop.report(
      "b",
      where=lobby("b", Phase.ROOM),
      seat_left=(room.room_name, "7", "departure2"),
      ack=Ack(command.id, "applied"),
    )
    assert not loop.controller.members["b"].leave_with_peer
    loop.report("a", where=room, seat_left=notice)
    assert not loop.controller.members["b"].leave_with_peer
  finally:
    loop.controller.close()


def test_verified_seat_takeover_leaves_only_the_still_open_setup(monkeypatch):
  loop = Loop(monkeypatch)
  try:
    loop.pair_both()
    loop.report("b", where=lobby("b", Phase.ROOM))
    flags = ("seat-receipt",)
    probe = loop.report("a", frame=setup(LAYOUT), flags=flags)
    assert probe.kind == "verify-opposite"
    leave = loop.report("a", frame=setup(LAYOUT), flags=flags,
                        ack=Ack(probe.id, "applied", "opposite_account_mismatch"))
    assert leave and leave.kind == "leave-table" and leave.args["table_id"] == "7"
  finally:
    loop.controller.close()


def test_source_failure_retries_original_revision_but_lost_ack_does_not(monkeypatch):
  loop = Loop(monkeypatch, inference=ImmediateInference())
  loop.controller._executor.shutdown()

  def submit(fn, *args, **kwargs):
    f = Future()
    f.set_result(fn(*args, **kwargs))
    return f

  monkeypatch.setattr(loop.controller, "_executor", SimpleNamespace(submit=submit))
  loop.pair()
  for _ in range(3):
    loop.play()
  move = loop.play()
  for i in range(3):
    assert move.kind == "move"
    assert loop.play(ack=Ack(move.id, "failed", "interrupted_before_destination")) is None
    move = loop.play(seconds=3)
  assert loop.play(seconds=10) is None
  assert loop.play(seconds=10) is None

def test_ready_player_leaves_first_then_accidental_match_finishes(monkeypatch):
  loop = Loop(monkeypatch, inference=ImmediateInference())
  try:
    loop.pair_both()
    controller = loop.controller
    a, b = controller.members["a"], controller.members["b"]
    b.flags = frozenset(("own-ready-badge",))
    assert controller.control({"op": "table", "table_id": "8"})["ok"]
    assert loop.report("a", frame=setup(LAYOUT), flags=("seat-receipt",)) is None
    assert a.leave_with_peer == b.leave_with_peer == (lobby().room_name, "7")
    leave = loop.report("b", frame=setup(LAYOUT), flags=("seat-receipt", "own-ready-badge"))
    assert leave.kind == "leave-table"
    loop.report("a", where=lobby("a", Phase.ROOM), seat_left=(lobby().room_name, "7", "departed"))
    def submit(fn, *args, **kwargs):
      result = Future()
      result.set_result(fn(*args, **kwargs))
      return result

    monkeypatch.setattr(controller._executor, "submit", submit)
    loop.report("b", frame=opening(), flags=("seat-receipt",), ack=Ack(leave.id, "stale", "scene_changed"))
    assert b.finish_unpaired and not b.match_paired
    move = None
    for _ in range(5):
      move = loop.report("b", frame=opening(), flags=("seat-receipt",)) or move
    assert move and move.kind == "move" and move.args == {"src": -1, "dst": -1}
    assert controller.lease("b") == move.id
    assert loop.report("a", where=lobby("a", Phase.ROOM), flags=("browse-tables",)) is None
    assert "Waiting for partner" in a.status
    for _ in range(2):
      loop.report("b", where=lobby("b", Phase.ROOM), seconds=2)
    assert not b.match and not b.finish_unpaired
  finally:
    loop.controller.close()


def test_a_newly_drawn_opponent_flag_does_not_hold_the_move_back():
  from types import SimpleNamespace

  from deepjunqi_qq.remote_session import Controller

  # VM a, 2026-12-14 23:48: the left army's flag appeared after the board was recorded and the retry never came.
  before = SimpleNamespace(owners=(2, 3, 3, -1), kinds=(5, -1, -1, -1))
  tracker = SimpleNamespace(viewer=2, frame=before)
  flag_shown = SimpleNamespace(owners=(2, 3, 3, -1), kinds=(5, 11, -1, -1))
  own_rank_changed = SimpleNamespace(owners=(2, 3, 3, -1), kinds=(6, -1, -1, -1))
  moved = SimpleNamespace(owners=(2, 3, -1, 3), kinds=(5, -1, -1, -1))

  assert Controller._same_own_view(tracker, flag_shown)
  assert not Controller._same_own_view(tracker, own_rank_changed)
  assert not Controller._same_own_view(tracker, moved)


def test_server_config_passes_search_knobs_and_rejects_unknown_ones(tmp_path):
  import json

  import pytest

  from deepjunqi_qq.remote import _server_config

  path = tmp_path / "remote-server.json"
  base = {"accounts": {"a": 10001, "b": 10002}}
  path.write_text(json.dumps(base), encoding="utf-8")
  assert _server_config(path)[2] == {}
  knobs = {"crowded_network_kl": 0.2, "crowded_pieces": 49, "settled_pieces": 42}
  path.write_text(json.dumps(base | {"search": knobs}), encoding="utf-8")
  assert _server_config(path)[2] == knobs
  for bad in ({"network_kl": 0.1}, {"crowded_network_kl": -1}, {"crowded_network_kl": "0.2"}):
    path.write_text(json.dumps(base | {"search": bad}), encoding="utf-8")
    with pytest.raises(ValueError, match="search accepts"):
      _server_config(path)
