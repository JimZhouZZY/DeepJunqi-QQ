import json
from dataclasses import replace

import pytest

from deepjunqi_qq.automation import Action, AutomationConfig, Blocker, Observation, Phase, Table
from deepjunqi_qq.automation_lobby import LobbySnapshot
from deepjunqi_qq.automation_runtime import (
  BoardEvidence,
  MatchAutomation,
  _local_location,
  read_config,
)
from deepjunqi_qq.coordination import Location

CONFIG = AutomationConfig(own_id=1001, peer_id=2002, room_name="华山论剑2", bootstrap=True)
TABLE = Table("7", (1001, None, 2002, None))
PAIR = Observation(
  Phase.TABLE,
  own_id=CONFIG.own_id,
  game_name=CONFIG.game_name,
  room_name=CONFIG.room_name,
  tables=(TABLE,),
  table_id=TABLE.id,
)
SETUP = BoardEvidence(42, setup=True, editable=True, ready_available=True)
PLAY = BoardEvidence(42, active=True, reliable=True, fresh=True)


def test_config_resolves_optional_local_key_relative_to_guest_config(tmp_path):
  key = tmp_path / "qq-coordinator.key"
  key.write_bytes(bytes(range(32)))
  config = tmp_path / "automation.json"
  config.write_text(
    json.dumps(
      {
        "own_id": 1001,
        "peer_id": 2002,
        "coordinator": {"url": "http://127.0.0.1:18765", "key_file": key.name},
      }
    )
  )
  assert read_config(config).coordinator.key_file == key


def test_exchange_publishes_only_local_visible_room_and_confirmed_own_seat():
  assert _local_location(PAIR, CONFIG) == Location(CONFIG.room_name, TABLE.id, 0)
  room = replace(PAIR, phase=Phase.ROOM, table_id=None, tables=())
  assert _local_location(room, CONFIG) == Location(CONFIG.room_name)
  for unconfirmed in (
    replace(PAIR, table_id="9"),
    replace(PAIR, tables=(replace(TABLE, active=True),)),
    replace(PAIR, tables=(TABLE, replace(TABLE, id="10"))),
  ):
    assert _local_location(unconfirmed, CONFIG) == Location(CONFIG.room_name)
  assert _local_location(replace(PAIR, room_name="其他房间"), CONFIG) is None
  assert _local_location(replace(PAIR, own_id=None), CONFIG) is None
  assert _local_location(replace(PAIR, blocker=Blocker.OCCLUDED), CONFIG) is None


def test_peer_location_alone_never_authorizes_seating():
  from deepjunqi_qq.automation import Automation

  workflow = Automation(CONFIG)
  room = replace(
    PAIR,
    phase=Phase.ROOM,
    table_id=None,
    tables=(Table("9", (0, 0, 0, 0)), Table("10", (0, 0, 0, 0))),
    tables_complete=True,
    peer_hint=Location(CONFIG.room_name, "9", 0),
  )
  workflow.update(room, 0.0)
  pending = workflow.update(room, 0.3)
  assert pending.action is None and "Partner reported table 9" in pending.detail
  confirmed = replace(
    room, tables=(replace(room.tables[0], seats=(CONFIG.peer_id, None, 0, None)),)
  )
  workflow.update(confirmed, 0.4)
  decision = workflow.update(confirmed, 0.7)
  assert (decision.action, decision.table_id, decision.seat) == (Action.SIT, "9", 2)


class FakeWorker:
  def __init__(self, observation):
    self.observation = observation
    self.completed = None
    self.applied = []
    self.permitted = self
    self.input_enabled = False

  def set_input(self, permitted):
    self.input_enabled = permitted

  def is_set(self):
    return self.input_enabled

  def start(self, snapshot=None, decision=None):
    if self.completed is not None:
      return False
    if decision is None:
      self.completed = None, LobbySnapshot(self.observation, "模拟大厅"), ""
    else:
      self.applied.append(decision.action)
      self.completed = decision, True, ""
    return True

  def poll(self):
    completed, self.completed = self.completed, None
    return completed


def start_match():
  runtime = MatchAutomation(CONFIG, None)
  runtime.worker = FakeWorker(PAIR)
  runtime.tick(SETUP, 0.0)
  runtime.tick(SETUP, 0.2)
  assert runtime.tick(SETUP, 0.5)[0].action is Action.FORM
  runtime.formation_started()
  runtime.tick(SETUP, 0.7)
  runtime.formation_result(True)
  runtime.tick(SETUP, 1.0)
  assert runtime.tick(SETUP, 1.3)[0].action is Action.READY
  runtime.tick(PLAY, 2.0)
  assert runtime.tick(PLAY, 2.3)[1]
  return runtime


def test_config_defaults_to_huashan_and_accepts_specific_test_room(tmp_path):
  file = tmp_path / "automation.json"
  file.write_text(json.dumps({"own_id": 1001, "peer_id": 2002}), encoding="utf-8-sig")
  assert read_config(file) == CONFIG
  file.write_text(json.dumps({"own_id": 2002, "peer_id": 1001, "bootstrap": False}))
  assert not read_config(file).bootstrap
  file.write_text(json.dumps({"own_id": 1001, "peer_id": 2002, "room_name": " 50分以上 3号房间 "}))
  assert read_config(file).room_name == "50分以上 3号房间"
  file.write_text(json.dumps({"own_id": 1001, "peer_id": 2002, "room_name": " "}))
  with pytest.raises(ValueError, match="room_name"):
    read_config(file)


def test_authenticated_pregame_timeout_is_actionable_over_lingering_setup_frame():
  runtime = MatchAutomation(CONFIG, None)
  timeout = Observation(
    Phase.UNKNOWN, own_id=CONFIG.own_id, blocker=Blocker.TIMEOUT, return_available=True
  )
  runtime.worker = FakeWorker(timeout)
  runtime.tick(SETUP, 0.0)
  runtime.tick(SETUP, 0.2)
  runtime.tick(SETUP, 0.5)
  assert runtime.worker.applied == [Action.RETURN_ROOM]
  runtime.tick(PLAY, 0.8)
  assert not runtime.worker.input_enabled


def test_confirm_surrender_after_fresh_unrecoverable_obs_and_own_prompt():
  runtime = start_match()
  for now in range(3, 25):
    board = replace(PLAY, reliable=False, history_interrupted=True)
    assert runtime.tick(board, now)[0].action is None
  assert runtime.history_seconds == 0
  for now in range(25, 40):
    board = replace(PLAY, history_interrupted=True, resign_available=True)
    assert runtime.tick(board, now)[0].action is None
  decision, can_play = runtime.tick(board, 40.0)
  assert not can_play and decision.action is Action.SURRENDER
  runtime.report_input(decision, True)
  popup = BoardEvidence(42, resign_confirm_available=True)
  runtime.tick(popup, 40.4)
  decision, _ = runtime.tick(popup, 40.7)
  assert decision.action is Action.CONFIRM_SURRENDER
  runtime.report_input(decision, True)
  assert runtime.tick(popup, 41.0)[0].action is None
  assert not runtime.worker.applied


def test_transient_occlusion_preserves_match_and_disables_lobby_input():
  runtime = start_match()
  runtime.worker.observation = Observation(Phase.UNKNOWN, blocker=Blocker.OCCLUDED)
  no_capture = BoardEvidence(42)
  runtime.tick(no_capture, 3.0)
  decision, can_play = runtime.tick(no_capture, 3.5)
  assert decision.allow_dialog and not can_play
  assert runtime.match_window == 42 and runtime.match_number == 1
  assert not runtime.worker.input_enabled
  runtime.tick(PLAY, 4.0)
  assert runtime.tick(PLAY, 4.4)[1]


def test_departure_requires_authenticated_lobby_twice_and_reopens_next_round():
  runtime = start_match()
  room = replace(PAIR, phase=Phase.ROOM, table_id=None, tables=())
  runtime.worker.observation = replace(room, own_id=9999)
  for now in range(3, 7):
    assert not runtime.tick(BoardEvidence(None), now)[1]
  assert runtime.match_window == 42
  runtime.worker.observation = room
  runtime.tick(BoardEvidence(None), 7.0)
  runtime.tick(BoardEvidence(None), 8.0)
  assert runtime.match_window == 42
  runtime.tick(BoardEvidence(None), 9.0)
  assert runtime.match_window is None
  runtime.worker.observation = PAIR
  next_setup = replace(SETUP, hwnd=44)
  runtime.tick(next_setup, 10.0)
  runtime.tick(next_setup, 11.0)
  assert runtime.tick(next_setup, 11.4)[0].action is Action.FORM


def test_dry_run_reports_navigation_without_submitting():
  runtime = MatchAutomation(CONFIG, None, dry_run=True)
  hall = Observation(Phase.HALL, own_id=CONFIG.own_id, games=(CONFIG.game_name,))
  runtime.worker = FakeWorker(hall)
  idle = BoardEvidence(None)
  runtime.tick(idle, 0.0)
  runtime.tick(idle, 0.2)
  decision, can_play = runtime.tick(idle, 0.5)
  assert decision.action is Action.OPEN_GAME and decision.serial is None
  assert not can_play and not runtime.worker.applied and not runtime.worker.input_enabled


def test_full_room_keeps_retrying_after_backoff():
  runtime = MatchAutomation(CONFIG, None)
  game = Observation(
    Phase.GAME, own_id=CONFIG.own_id, game_name=CONFIG.game_name, rooms=(CONFIG.room_name,)
  )
  runtime.worker = FakeWorker(game)
  for now in range(70):
    runtime.tick(BoardEvidence(None), float(now))
  assert runtime.worker.applied.count(Action.JOIN_ROOM) > CONFIG.max_attempts
