from dataclasses import replace

import pytest

from deepjunqi_qq.automation import (
  Action,
  Automation,
  AutomationConfig,
  Blocker,
  Formation,
  History,
  Observation,
  Phase,
  Table,
)

OWN, PEER = 101, 202
GAME, ROOM = "四国军棋", "练习房"
TABLE = Table("2", (PEER, 303, OWN, 404))


def room(*tables, complete=False):
  return Observation(Phase.ROOM, OWN, GAME, ROOM, tables=tables, tables_complete=complete)


def setup(*, tables=(TABLE,), formation=Formation.EDITABLE, ready_available=True):
  return Observation(
    Phase.TABLE,
    OWN,
    GAME,
    ROOM,
    tables=tables,
    table_id=TABLE.id,
    formation=formation,
    ready_available=ready_available,
  )


class Session:
  def __init__(self, **kwargs):
    self.automation = Automation(AutomationConfig(OWN, PEER, ROOM, **kwargs))
    self.now = 0.0

  def read(self, observation, *, advance=0.30, input_enabled=True):
    first = self.automation.update(observation, self.now, input_enabled=input_enabled)
    self.now += advance
    if first.action is not None:
      return first
    return self.automation.update(observation, self.now, input_enabled=input_enabled)

  def expect(self, observation, action):
    result = self.read(observation)
    assert result.action is action, result
    return result

  def enter(self):
    self.expect(setup(), Action.FORM)
    self.expect(setup(formation=Formation.VERIFIED), Action.READY)
    match = Observation(Phase.MATCH, table_id=TABLE.id, match_id="round-1")
    assert self.read(match).allow_play
    return match


def test_unattended_lobby_play_result_and_fresh_formation():
  app = Session()
  app.expect(Observation(Phase.HALL, OWN, games=(GAME,)), Action.OPEN_GAME)
  app.expect(Observation(Phase.GAME, OWN, GAME, rooms=(ROOM,)), Action.JOIN_ROOM)
  other_seated = Table(TABLE.id, (PEER, 0, 0, 0))
  sit = app.expect(room(other_seated), Action.SIT)
  assert (sit.table_id, sit.seat) == (TABLE.id, 2)
  match = app.enter()
  result = replace(match, phase=Phase.RESULT, result_ack_available=True)
  app.expect(result, Action.ACK_RESULT)
  app.expect(replace(result, result_ack_available=False, return_available=True), Action.RETURN_ROOM)
  # 进入下一次布阵时，屏幕若仍显示已确认布局，不能把上一局的布阵当成本局完成。
  assert app.read(setup(formation=Formation.VERIFIED)).action is None
  app.expect(setup(), Action.FORM)
  app.expect(setup(formation=Formation.VERIFIED), Action.READY)
  second = replace(match, match_id="round-2")
  assert app.read(second).allow_play


def test_two_opposite_players_can_form_but_wait_before_preparing():
  app = Session()
  alone = replace(TABLE, seats=(PEER, 0, OWN, 0))
  app.expect(setup(tables=(alone,)), Action.FORM)
  waiting = app.read(setup(tables=(alone,), formation=Formation.VERIFIED))
  assert waiting.action is None and "Waiting for other players" in waiting.detail
  app.expect(setup(tables=(TABLE,), formation=Formation.VERIFIED), Action.READY)


def test_verified_reconnect_takes_precedence_over_surrender_and_keeps_match():
  app = Session()
  match = app.enter()
  outage = replace(
    match,
    own_id=OWN,
    blocker=Blocker.RECONNECT,
    return_available=True,
    history=History.LOST,
    resign_available=True,
  )
  reconnect = app.expect(outage, Action.RETURN_ROOM)
  assert reconnect.match_id == match.match_id and not reconnect.allow_play
  assert app.read(match).allow_play


def test_navigation_seating_and_readiness_require_exact_evidence():
  app = Session()
  for scene in (
    Observation(Phase.HALL, None, games=(GAME,)),
    Observation(Phase.HALL, OWN, games=(GAME, GAME)),
    Observation(Phase.GAME, OWN, GAME + "测试", rooms=(ROOM,)),
    Observation(Phase.GAME, OWN, GAME, rooms=(ROOM + "2",)),
    room(Table("1", (PEER, 0, None, 0))),
    room(Table("1", (PEER, 0, 303, 0))),
    room(Table("1", (PEER, 0, 0, 0), active=True)),
    room(Table("1", (PEER, 0, 0, 0)), Table("2", (0, PEER, 0, 0))),
    setup(tables=(Table(TABLE.id, (0, PEER, OWN, 0)),)),
    setup(tables=(Table(TABLE.id, (None, 0, OWN, 0)),)),
    replace(setup(), own_id=303),
  ):
    result = app.read(scene)
    assert result.action is None and not result.allow_setup
  assert app.expect(setup(), Action.FORM).allow_setup
  assert app.read(setup(formation=Formation.APPLYING)).allow_setup
  assert not app.read(setup(tables=(Table(TABLE.id, (None, 0, OWN, 0)),))).allow_setup
  assert app.expect(setup(formation=Formation.VERIFIED), Action.READY).allow_setup


def test_optional_empty_table_bootstrap_is_leader_only_and_proof_bound():
  first = Table("1", (0, 0, 0, 0))
  other = Table("3", (0, 0, 0, 0))
  assert Session().read(room(first, complete=True)).action is None
  follower = Automation(AutomationConfig(PEER, OWN, ROOM, bootstrap=True))
  visible = replace(room(first, complete=True), own_id=PEER)
  follower.update(visible, 0)
  assert follower.update(visible, 1).action is None

  app = Session(bootstrap=True, bootstrap_wait=1)
  assert app.read(room(first)).action is None
  assert app.read(room(first, Table("4", (None, 0, 0, 0)), complete=True)).action is None
  sit = app.expect(room(other, first, complete=True), Action.SIT)
  assert (sit.table_id, sit.seat) == ("1", 1)
  temporary = replace(
    setup(tables=(Table("1", (0, OWN, 0, 0)),)),
    table_id="1",
    return_available=True,
  )
  assert app.read(temporary).action is None
  app.now += 1
  app.expect(temporary, Action.LEAVE_TABLE)


def test_dry_run_and_physical_rejection_do_not_consume_one_shot_actions():
  app = Session(retry_interval=1.0, max_attempts=2)
  obs = setup()
  dry = app.read(obs, input_enabled=False)
  assert dry.action is Action.FORM and dry.serial is None
  queued = app.automation.update(obs, app.now)
  assert queued.action is Action.FORM and queued.serial is not None
  app.automation.report_input(queued, submitted=False)
  assert app.read(obs).action is None
  app.now += 1.0
  retried = app.expect(obs, Action.FORM)
  app.automation.report_input(retried, submitted=True)
  app.now += 10
  assert app.read(obs).action is None


def test_verified_formation_failure_can_retry_but_persistent_failure_cannot_duplicate():
  app = Session(retry_interval=1.0)
  app.expect(setup(), Action.FORM)
  failed = setup(formation=Formation.FAILED)
  assert app.read(failed).action is None
  app.now += 1
  app.expect(failed, Action.FORM)
  app.now += 10
  assert app.read(failed).action is None
  app.expect(setup(formation=Formation.VERIFIED), Action.READY)


def test_active_match_never_recovers_lobby_or_uses_a_conflicting_identity():
  app = Session()
  match = app.enter()
  popup = replace(match, blocker=Blocker.OCCLUDED, history=History.UNCERTAIN)
  decision = app.read(popup)
  assert not decision.allow_play and decision.allow_dialog and decision.action is None
  wrong_phase = Observation(
    Phase.HALL, OWN, games=(GAME,), blocker=Blocker.KICKED, return_available=True
  )
  assert app.read(wrong_phase).action is None
  assert not app.read(replace(match, match_id="different")).allow_dialog
  assert not app.read(replace(match, table_id="other")).allow_dialog
  assert app.read(match).allow_play
  changed_peer = Table(TABLE.id, (303, None, OWN, None))
  assert not app.read(replace(match, tables=(changed_peer,))).allow_dialog
  assert not app.read(match).allow_play


def test_surrender_requires_stable_loss_then_confirms_only_its_own_popup():
  app = Session(surrender_delay=1, retry_interval=1)
  match = app.enter()
  old_popup = replace(match, resign_confirm_available=True)
  assert app.read(old_popup).action is None
  lost = replace(match, history=History.LOST, resign_available=True)
  assert app.read(lost).action is None
  app.now += 1
  op = app.expect(lost, Action.SURRENDER)
  assert not op.allow_play
  app.automation.report_input(op, submitted=False)
  assert app.read(lost).action is None
  app.now += 1
  app.expect(lost, Action.SURRENDER)
  popup = replace(old_popup, history=History.UNCERTAIN, blocker=Blocker.OCCLUDED)
  app.expect(popup, Action.CONFIRM_SURRENDER)
  app.now += 3
  assert app.read(popup).action is None
  assert app.read(lost).action is None


def test_surrender_click_without_prompt_does_not_latch_recovered_game():
  app = Session(surrender_delay=0.5, confirmation_timeout=4)
  match = app.enter()
  lost = replace(match, history=History.LOST, resign_available=True)
  app.read(lost)
  app.now += 1
  op = app.expect(lost, Action.SURRENDER)
  app.automation.report_input(op, submitted=True)
  app.now += 5
  for _ in range(4):
    assert app.read(lost).action is None
    app.now += 6
  assert app.read(match).allow_play


@pytest.mark.parametrize("blocker", [Blocker.KICKED, Blocker.FULL, Blocker.TIMEOUT])
def test_confirmed_lobby_recovery_requires_identified_notification(blocker):
  app = Session()
  blocked = Observation(Phase.UNKNOWN, OWN, blocker=blocker)
  assert app.read(blocked).action is None
  app.expect(replace(blocked, return_available=True), Action.RETURN_ROOM)


def test_verified_terminal_can_release_even_an_unpaired_match():
  app = Session()
  match = Observation(Phase.MATCH, OWN, table_id=TABLE.id, match_id="manual")
  assert not app.read(match).allow_play
  assert not app.automation.end_match("unrelated")
  hall = Observation(Phase.HALL, OWN, games=(GAME,))
  assert app.read(hall).action is None
  assert app.automation.end_match("manual")
  app.expect(hall, Action.OPEN_GAME)


def test_positive_departed_peer_releases_the_setup_lease_and_cannot_start_a_match():
  app = Session()
  app.expect(setup(), Action.FORM)
  peer_unreadable = replace(
    setup(tables=(Table(TABLE.id, (None, 0, OWN, 0)),)), return_available=True
  )
  result = app.read(peer_unreadable)
  assert result.action is None and not result.allow_setup
  peer_gone = replace(peer_unreadable, tables=(Table(TABLE.id, (0, 0, OWN, 0)),))
  assert not app.expect(peer_gone, Action.LEAVE_TABLE).allow_setup
  stale_board = Observation(Phase.MATCH, table_id=TABLE.id, match_id="wrong-pair")
  assert not app.read(stale_board).allow_play


def test_navigation_retry_backoff_is_bounded_while_same_action_is_unconfirmed():
  app = Session(retry_interval=1, max_attempts=3)
  obs = room(Table(TABLE.id, (PEER, 0, 0, 0)))
  first = app.expect(obs, Action.SIT)
  assert app.read(obs).action is None
  app.now += 1
  second = app.expect(obs, Action.SIT)
  app.now += 1
  assert app.read(obs).action is None
  app.now += 1
  third = app.expect(obs, Action.SIT)
  assert first.serial < second.serial < third.serial
  app.now += 5
  fourth = app.expect(obs, Action.SIT)
  assert fourth.serial > third.serial
  assert app.read(obs).action is None


def test_active_table_before_hud_keeps_exact_pair_but_releases_setup():
  app = Session()
  app.expect(setup(), Action.FORM)
  app.expect(setup(formation=Formation.VERIFIED), Action.READY)
  in_transition = app.read(setup(tables=(replace(TABLE, active=True),)))
  assert in_transition.action is None and not in_transition.allow_setup
  match = Observation(Phase.MATCH, table_id=TABLE.id, match_id="round-1")
  assert app.read(match).allow_play
