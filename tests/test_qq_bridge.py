"""从连续可见棋盘检验 OBS64 重建和规范动作映射。"""

import json
from collections import Counter
from concurrent.futures import Future
from dataclasses import replace
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from junqi import (
  CELLS,
  PASS_ACTION,
  PASS_LIMIT,
  Kind,
  Outcome,
  action_id,
  board,
  decode_action,
  judge,
  position_moves,
)

from deepjunqi_qq import inference as bridge_inference
from deepjunqi_qq.__main__ import get_analysis, label, log_view
from deepjunqi_qq.inference import Analysis, Inference, LiveSearch, Suggestion
from deepjunqi_qq.tracker import BOTH, Tracker
from deepjunqi_qq.vision import Frame


def test_countdown_distinguishes_seat_badge_from_local_clock():
  from PIL import Image

  from deepjunqi_qq.vision import _has_countdown

  for name, expected in (("badge", False), ("clock", True)):
    with Image.open(Path(__file__).parent / "fixtures" / f"qq-vm-timer-{name}.png") as image:
      assert _has_countdown(np.asarray(image)) == expected

_VIEWER = 2
_DIRECTION = -1
_HISTORY = 64
_TOPOLOGY = board()
# 角色版蓝方的可见阵型，按南席原生格点顺序排列。
_LAYOUT = [1, 1, 2, 0, 2, 1, 7, 6, 8, 0, 5, 5, 4, 4, 10, 9, 3, 2, 6, 3, 9, 11, 0, 9, 10]
_MOVES = ((35, 36), (7, 6), (99, 98), (71, 66), (32, 38), (11, 16), (95, 96), (67, 68), (38, 42))


def _opening():
  return judge.reported_game(_LAYOUT, _VIEWER, 1, direction=_DIRECTION, allow_pass=True)


def _combat_replay():
  path = Path(__file__).with_name("fixtures") / "flag-capture-inventory.json"
  data = json.loads(path.read_text(encoding="utf-8"))
  game = judge.game_from_layouts(data["layouts"], first=data["first"], allow_pass=True)
  return game, data["actions"]


def _view(game, *, canonical=False):
  return judge.observe_for(game, _VIEWER, history_limit=_HISTORY, canonical=canonical)


def _frame(game, *, red=(), yellow=()):
  cells = _view(game)["cells"]
  owners, private, public = cells[:, 1:4].T
  # QQ 棋面显示本方棋名和亮出的军旗，工兵身份需要按路线推断。
  ranks = np.where(owners == _VIEWER, private, np.where(public == Kind.FLAG, Kind.FLAG, -1))
  return SimpleNamespace(
    step=game.ply,
    owners=tuple(map(int, owners)),
    kinds=tuple(map(int, ranks)),
    turn=game.turn if not game.done else None,
    my_turn=game.turn == _VIEWER and not game.done,
    red=red,
    yellow=yellow,
  )


def _play_quiet(game, src, dst):
  judge.report_step(game, action_id(src, dst), Outcome.QUIET, [-1] * 4, False, 0)


def _assert_native_view(tracker, game):
  assert tracker.game is not None and tracker.turn == game.turn
  actual, expected = tracker.observation(), _view(game, canonical=True)
  assert actual.keys() == expected.keys()
  for key in actual:
    assert actual[key].dtype == expected[key].dtype
    np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)


def test_qq_board_label_uses_seat_direction():
  assert label(60) == "南1-1"


def test_qq_tracker_replays_reference_moves_with_native_obs():
  reference = _opening()
  tracker = Tracker(_HISTORY, _DIRECTION)
  assert tracker.accept(_frame(reference))
  _assert_native_view(tracker, reference)

  for step, (src, dst) in enumerate(_MOVES, 1):
    _play_quiet(reference, src, dst)
    assert tracker.accept(_frame(reference, red=(dst,), yellow=(src,)))
    event = tracker.event
    assert (event.src, event.dst, event.outcome) == (src, dst, Outcome.QUIET)
    assert tracker.ply == step
    _assert_native_view(tracker, reference)


def test_qq_search_trace_uses_public_moves_and_ranks_the_posterior_first():
  reference = _opening()
  tracker = Tracker(_HISTORY, _DIRECTION, search=True)
  assert tracker.accept(_frame(reference))
  for src, dst in _MOVES[:3]:
    _play_quiet(reference, src, dst)
    assert tracker.accept(_frame(reference))
  assert tracker.turn == _VIEWER
  inference = Inference.__new__(Inference)
  inference.history_length = _HISTORY
  state = inference.search_state(tracker.game, tracker.search_trace)
  assert state.actions.tolist() == [action_id(*move) for move in _MOVES[:3]]
  assert state.supports.shape == (4, CELLS) and state.direction == _DIRECTION
  assert np.array_equal(state.final["cells"], _view(reference)["cells"])
  enemy = (state.observation["cells"][:, 1] >= 0) & (state.observation["cells"][:, 1] != 0)
  assert (state.observation["cells"][enemy, 2] == -1).all()

  raw_first, searched_first = map(int, state.step_actions[:2])
  raw_src, raw_dst = divmod(raw_first, CELLS)
  root_logits = tuple(np.zeros(len(state.step_actions)))
  prior = Analysis(
    (Suggestion(raw_first, raw_src, raw_dst, 0.7, 1),), (0.3, 0.1, 0.6), 0.1, root_logits
  )
  probability = np.zeros(len(state.step_actions))
  probability[:2] = 0.2, 0.8
  record = dict(searched=True, ply=3, rollouts=64, seconds=0.02)

  def distribution(snapshot, rng, *, root_logits):
    assert snapshot is state and root_logits is prior.root_logits
    return probability, record

  inference.searcher = SimpleNamespace(distribution=distribution)
  result, note = inference.search(state, prior, top=3)
  assert [move.action for move in result.moves] == [searched_first, raw_first]
  assert result.moves[0].probability == 0.8 and result.outcome == prior.outcome
  assert "搜索首选" in note


def test_qq_live_search_waits_and_discards_a_result_for_the_previous_board(monkeypatch):
  submitted = []

  def submit(function, state, prior, top):
    ready = Future()
    submitted.append((state, ready))
    return ready

  monkeypatch.setattr(
    bridge_inference, "ThreadPoolExecutor", lambda **kwargs: SimpleNamespace(submit=submit)
  )
  base = Analysis((Suggestion(PASS_ACTION, None, None, 1, 0),), (0.3, 0.1, 0.6), 1)
  backend = SimpleNamespace(search_state=lambda game, trace: game, search=None)
  tracker = SimpleNamespace(game="old", search_trace=True, ply=14)
  search = LiveSearch(backend)
  waiting, busy, _ = search.update(("old",), tracker, base, 3)
  assert busy and not waiting.moves and waiting.outcome == base.outcome

  tracker.game = "new"
  submitted[0][1].set_result((base, "stale"))
  waiting, busy, _ = search.update(("new",), tracker, base, 3)
  assert busy and not waiting.moves and [state for state, _ in submitted] == ["old", "new"]
  expected = Analysis((Suggestion(action_id(4, 5), 4, 5, 1, 0),), base.outcome, 0)
  submitted[1][1].set_result((expected, "current"))
  assert search.update(("new",), tracker, base, 3) == (expected, False, "current")


def test_qq_unreadable_landing_requires_a_valid_native_transition():
  reference = _opening()
  tracker = Tracker(_HISTORY, _DIRECTION, strict_history=True)
  assert tracker.accept(_frame(reference))
  for src, dst in _MOVES[:3]:
    _play_quiet(reference, src, dst)
    assert tracker.accept(_frame(reference))
  src, dst = _MOVES[3]
  shown_kind = tracker.frame.kinds[src]
  assert reference.turn == _VIEWER and shown_kind >= 0
  _play_quiet(reference, src, dst)
  after = _frame(reference)
  unreadable = Frame(
    **vars(after),
    points=tuple(map(tuple, _TOPOLOGY["coordinates"])),
    skip=(100, 120),
    reliable=False,
    match_started=True,
    board_reliable=True,
  )
  kinds = list(unreadable.kinds)
  kinds[dst] = -1
  unreadable = replace(unreadable, kinds=tuple(kinds))

  missing_clock = replace(unreadable, turn=None)
  assert tracker.complete_own_kinds(missing_clock) is missing_clock
  unreliable_board = replace(unreadable, board_reliable=False)
  assert tracker.complete_own_kinds(unreliable_board) is unreliable_board
  owners = list(unreadable.owners)
  owners[owners.index(0)] = -1
  unmatched = replace(unreadable, owners=tuple(owners))
  assert tracker.complete_own_kinds(unmatched) is unmatched

  repaired = tracker.complete_own_kinds(unreadable)
  assert repaired.reliable and repaired.kinds[dst] == shown_kind
  assert tracker.accept(repaired)
  _assert_native_view(tracker, reference)


def test_qq_obs_count_uses_events_when_hud_repeats_jumps_or_is_missing():
  reference = _opening()
  tracker = Tracker(_HISTORY, _DIRECTION)
  opening = _frame(reference)
  opening.step = None
  assert tracker.accept(opening)
  for displayed, (src, dst) in zip((98, 98, 6, None), _MOVES):
    _play_quiet(reference, src, dst)
    frame = _frame(reference, red=(dst,), yellow=(src,))
    frame.step = displayed
    assert tracker.accept(frame)
    assert (tracker.event.src, tracker.event.dst) == (src, dst)
    _assert_native_view(tracker, reference)

  revision = tracker.revision
  frame = _frame(reference)
  frame.step = 199
  assert tracker.accept(frame)
  assert tracker.event is None and tracker.revision == revision
  _assert_native_view(tracker, reference)

  judge.report_pass(reference, 0)
  frame = _frame(reference)
  frame.step = 199
  assert tracker.accept(frame)
  assert tracker.event.passed and tracker.revision > revision
  _assert_native_view(tracker, reference)


def test_qq_tracker_replays_combat_flags_and_retirements_from_visible_frames():
  reference, actions = _combat_replay()
  tracker = Tracker(_HISTORY, direction=1)
  assert tracker.accept(_frame(reference))
  outcomes = Counter()
  flag_revealed = seat_removed = False
  engineer_moves = {414: (93, 20, Outcome.ATTACKER_WINS), 610: (81, 114, Outcome.QUIET)}
  for ply, action in enumerate(actions, 1):
    if ply in engineer_moves:
      as_actor = judge.observe_for(reference, reference.turn, history_limit=0)["cells"]
      src, dst = decode_action(action)
      assert (src, dst) == engineer_moves[ply][:2] and as_actor[src, 2] == Kind.ENGINEER
      owners = np.asarray(tracker.frame.owners, dtype=np.int16)
      assert position_moves(owners, reference.turn)[:, src, dst].tolist() == [False, True]
    reference.step(action)
    native = _view(reference)["history"][-1]
    src, dst = map(int, native[1:3])
    assert tracker.accept(_frame(reference, red=(dst,), yellow=(src,)))
    _assert_native_view(tracker, reference)
    outcomes[tracker.event.outcome] += 1
    flag_revealed |= any(cell >= 0 for cell in tracker.event.flags)
    seat_removed |= bool(tracker.event.removed)
    if ply in engineer_moves:
      assert (tracker.event.src, tracker.event.dst, tracker.event.outcome) == engineer_moves[ply]
      obs = tracker.observation()
      canonical = tracker.to_canonical[dst]
      assert obs["cells"][canonical, 3:6].tolist() == [Kind.ENGINEER, 1, 1]
      assert obs["piece_support"][canonical] == 1 << Kind.ENGINEER
  assert reference.done and flag_revealed and seat_removed
  assert outcomes == dict(zip(Outcome, (602, 32, 15, 12)))


def test_qq_same_complete_position_can_have_two_indistinguishable_defender_wins():
  reference, actions = _combat_replay()
  alternative, _ = _combat_replay()
  tracker = Tracker(_HISTORY, direction=1, strict_history=True)
  assert tracker.accept(_frame(reference))
  for action in actions[:37]:
    reference.step(action)
    alternative.step(action)
    src, dst = decode_action(action)
    assert tracker.accept(_frame(reference, red=(dst,), yellow=(src,)))
  assert reference.turn == alternative.turn == 1
  for seat in range(4):
    left = judge.observe_for(reference, seat)
    right = judge.observe_for(alternative, seat)
    for field in left:
      np.testing.assert_array_equal(left[field], right[field])

  primary, other = actions[37], action_id(30, 122)
  assert decode_action(primary) == (30, 9)
  assert primary in reference.legal_actions() and other in alternative.legal_actions()
  attackers = judge.observe_for(reference, 1)["cells"]
  defenders = judge.observe_for(reference, 0)["cells"]
  assert attackers[30, 2] == Kind.COMPANY
  assert defenders[[9, 122], 2].tolist() == [Kind.BRIGADE, Kind.MARSHAL]

  before = _view(reference)
  reference.step(primary)
  alternative.step(other)
  left, right = _view(reference), _view(alternative)
  for obs, target in ((left, 9), (right, 122)):
    assert obs["history"][-1, :4].tolist() == [1, 30, target, Outcome.DEFENDER_WINS]
    assert np.flatnonzero(obs["cells"][:, 1] != before["cells"][:, 1]).tolist() == [30]
    assert obs["capture_counts"][target] == before["capture_counts"][target] + 1
  np.testing.assert_array_equal(left["cells"], right["cells"])
  np.testing.assert_array_equal(left["global"], right["global"])
  assert vars(_frame(reference)) == vars(_frame(alternative))
  last_committed = tracker.frame
  last_obs = tracker.observation()
  assert not tracker.accept(_frame(reference), recover=True)
  assert (
    tracker.frame is last_committed and tracker.history_complete and tracker.history_interrupted
  )
  for field, values in tracker.observation().items():
    np.testing.assert_array_equal(values, last_obs[field])
  assert tracker.ply == 37 and tracker.game is not None
  assert tracker.accept(_frame(reference, red=(9,), yellow=(30,)))
  assert tracker.history_complete and not tracker.history_interrupted
  _assert_native_view(tracker, reference)


@pytest.mark.parametrize("route", [(63, 62, 127, 128, 34, 39, 44, 49), (63, 62, 127, 124, 125, 32)])
def test_qq_directed_arrows_resolve_engineer_loss_without_a_red_box(route):
  reference, actions = _combat_replay()
  tracker = Tracker(_HISTORY, direction=1, strict_history=True)
  assert tracker.accept(_frame(reference))
  for action in actions[:302]:
    src, dst = decode_action(action)
    reference.step(action)
    assert tracker.accept(_frame(reference, red=(dst,), yellow=(src,)))

  src, dst = route[0], route[-1]
  before = tracker.frame
  reference.step(action_id(src, dst))
  after = _frame(reference, yellow=route[:-1])
  assert _view(reference)["history"][-1, 3] == Outcome.DEFENDER_WINS
  assert [i for i, (old, new) in enumerate(zip(before.owners, after.owners)) if old != new] == [src]
  coordinates = _TOPOLOGY["coordinates"]
  arrows = tuple(
    (a, *map(int, np.sign(coordinates[b] - coordinates[a]))) for a, b in zip(route, route[1:])
  )

  after.arrow_directions = arrows[:2]
  assert not tracker.accept(after, arrow_only=True)
  assert tracker.ply == 302 and tracker.frame is before and not tracker.history_interrupted
  after.arrow_directions = arrows
  before.arrow_directions = arrows
  assert not tracker.accept(after, arrow_only=True)
  before.arrow_directions = ()
  expected_turn, my_turn = after.turn, after.my_turn
  after.turn, after.my_turn = None, False
  assert not tracker.accept(after, arrow_only=True)
  after.turn, after.my_turn = expected_turn, my_turn
  assert tracker.accept(after, arrow_only=True)
  assert (tracker.event.src, tracker.event.dst, tracker.event.outcome) == (
    src,
    dst,
    Outcome.DEFENDER_WINS,
  )
  _assert_native_view(tracker, reference)


def test_qq_known_combat_history_rules_out_wrong_defender_without_flash():
  reference, actions = _combat_replay()
  tracker = Tracker(_HISTORY, direction=1)
  assert tracker.accept(_frame(reference))
  for action in actions[:619]:
    reference.step(action)
    src, dst = decode_action(action)
    assert tracker.accept(_frame(reference, red=(dst,), yellow=(src,)))
  assert tracker.ply == 619 and tracker.game is not None
  for dst, outcome in ((83, Outcome.DEFENDER_WINS), (125, Outcome.ATTACKER_WINS)):
    action = action_id(80, dst)
    assert action in judge.reported_actions(tracker.game)
    options = judge.reported_move_options(tracker.game, action)
    assert {option["outcome"] for option in options} == {outcome}

  reference.step(actions[619])
  assert tracker.accept(_frame(reference))
  assert (tracker.event.src, tracker.event.dst, tracker.event.outcome) == (
    80,
    83,
    Outcome.DEFENDER_WINS,
  )
  _assert_native_view(tracker, reference)


def test_qq_tracker_waits_for_combat_animation_before_committing_engineer_result():
  reference, actions = _combat_replay()
  tracker = Tracker(_HISTORY, direction=1, strict_history=True)
  assert tracker.accept(_frame(reference))
  for action in actions[:413]:
    src, dst = decode_action(action)
    reference.step(action)
    assert tracker.accept(_frame(reference, red=(dst,), yellow=(src,)))

  action = actions[413]
  src, dst = decode_action(action)
  assert (src, dst) == (93, 20)
  assert {option["outcome"] for option in judge.reported_move_options(tracker.game, action)} == {
    Outcome.ATTACKER_WINS,
    Outcome.DEFENDER_WINS,
  }
  before = tracker.frame
  owners, kinds = list(before.owners), list(before.kinds)
  owners[src] = kinds[src] = -1
  animation = SimpleNamespace(
    step=414,
    owners=tuple(owners),
    kinds=tuple(kinds),
    turn=None,
    my_turn=False,
    red=(dst,),
    yellow=(src,),
  )
  assert not tracker.accept(animation)
  assert tracker.ply == 413 and tracker.frame is before and not tracker.history_interrupted

  reference.step(action)
  assert tracker.accept(_frame(reference, red=(dst,), yellow=(src,)))
  assert tracker.event.outcome == Outcome.ATTACKER_WINS and tracker.ply == 414
  _assert_native_view(tracker, reference)


def test_qq_tracker_records_pass_on_unchanged_board():
  reference = _opening()
  tracker = Tracker(_HISTORY, _DIRECTION)
  assert tracker.accept(_frame(reference))
  for src, dst in _MOVES[:3]:
    _play_quiet(reference, src, dst)
    assert tracker.accept(_frame(reference))
  before = _frame(reference)
  assert before.turn == _VIEWER
  judge.report_pass(reference, 0)
  after = _frame(reference)
  assert (before.owners, before.kinds) == (after.owners, after.kinds)
  no_timer = _frame(reference)
  no_timer.turn = None
  assert tracker.accept(no_timer) and tracker.event is None and tracker.ply == before.step
  assert tracker.accept(after)
  assert tracker.event.passed and tracker.event.actor == _VIEWER
  assert tracker.observation()["history"][-1, :4].tolist() == [0, -1, -1, Outcome.QUIET]
  assert tracker.observation()["pass_history"][-1] == 0
  assert tracker.observation()["pass_remaining"].tolist() == [PASS_LIMIT - 1, *([PASS_LIMIT] * 3)]
  _assert_native_view(tracker, reference)
  assert tracker.accept(after)
  assert tracker.event is None
  _assert_native_view(tracker, reference)


@pytest.mark.parametrize("timer", (1, None, 3, 0))
@pytest.mark.parametrize("off_turn_timer", (3, None))
def test_qq_resignation_advances_only_active_seat_and_skips_retired_seats(timer, off_turn_timer):
  reference = _opening()
  tracker = Tracker(_HISTORY, _DIRECTION, strict_history=True)
  assert tracker.accept(_frame(reference))
  for move in _MOVES[:2]:
    _play_quiet(reference, *move)
    assert tracker.accept(_frame(reference))
  assert tracker.turn == 3 and tracker.event.actor == 0

  judge.report_resign(reference, _VIEWER)
  off_turn = _frame(reference)
  off_turn.turn = off_turn_timer
  assert tracker.accept(off_turn)
  assert tracker.event.resigned and tracker.event.actor == _VIEWER and tracker.turn == 3
  _assert_native_view(tracker, reference)

  before = tracker.frame
  judge.report_resign(reference, 3)
  assert reference.turn == 1
  after = _frame(reference)
  after.turn = timer
  if timer in (0, 3):
    assert not tracker.accept(after)
    assert tracker.frame is before and tracker.history_interrupted and tracker.ply == 3
  if timer == 0:
    assert not tracker.accept(after, recover=True)
    after.turn = 1
  assert tracker.accept(after, recover=True)
  assert tracker.event.resigned and tracker.event.actor == 3 and tracker.event.removed == 1 << 3
  assert tracker.history_complete and not tracker.history_interrupted and tracker.turn == 1
  assert tracker.passes.tolist() == [PASS_LIMIT] * 4
  obs = tracker.observation()
  assert obs["global"][3] == 2 and (obs["pass_history"] == -1).all()
  _assert_native_view(tracker, reference)


def test_qq_spectator_keeps_public_history_through_exit_without_timer():
  reference = _opening()
  tracker = Tracker(_HISTORY, _DIRECTION, strict_history=True, spectating=True)
  assert tracker.accept(_frame(reference))
  assert tracker.history_complete and tracker.game is None
  for seat in (0, 1):
    judge.report_resign(reference, seat)
    after = _frame(reference)
    after.turn = None
    assert tracker.accept(after)
    assert tracker.event.resigned and tracker.turn == reference.turn
    visible, native = tracker.observation(), _view(reference, canonical=True)
    for key in ("history", "global", "pass_history", "pass_remaining"):
      np.testing.assert_array_equal(visible[key], native[key])


def test_qq_unstable_visible_exit_records_before_the_next_seat_moves():
  reference = _opening()
  tracker = Tracker(_HISTORY, _DIRECTION, strict_history=True)
  assert tracker.accept(_frame(reference))
  _play_quiet(reference, *_MOVES[0])
  assert tracker.accept(_frame(reference))
  assert reference.turn == 0

  judge.report_resign(reference, 0)
  after_exit = _frame(reference)
  after_exit.reliable = True
  own_cell = after_exit.owners.index(_VIEWER)
  faded_kinds = list(after_exit.kinds)
  faded_kinds[own_cell] = -1
  for updates in ({"reliable": False}, {"turn": None}, {"kinds": tuple(faded_kinds)}):
    assert not tracker.accept_visible_exit(SimpleNamespace(**(vars(after_exit) | updates)))
    assert tracker.ply == 1 and not tracker.history_interrupted

  assert tracker.accept_visible_exit(after_exit)
  assert tracker.event.resigned and tracker.event.actor == 0 and tracker.turn == 3
  _assert_native_view(tracker, reference)
  assert not tracker.accept_visible_exit(after_exit)

  src, dst = _MOVES[2]
  _play_quiet(reference, src, dst)
  assert tracker.accept(_frame(reference, red=(dst,), yellow=(src,)))
  assert tracker.ply == 3 and (tracker.event.src, tracker.event.dst) == (src, dst)
  _assert_native_view(tracker, reference)


def test_qq_clear_active_seat_stays_ambiguous_when_fifth_pass_is_possible():
  reference, resigned = _opening(), _opening()
  tracker = Tracker(_HISTORY, _DIRECTION, strict_history=True)
  assert tracker.accept(_frame(reference))
  for _ in range(4 * (PASS_LIMIT - 1)):
    judge.report_pass(reference, 0)
    judge.report_pass(resigned, 0)
    assert tracker.accept(_frame(reference))
  _assert_native_view(tracker, reference)
  actor = reference.turn
  assert tracker.passes[actor] == 1

  judge.report_pass(reference, 0)
  judge.report_resign(resigned, actor)
  after = _frame(reference)
  assert vars(after) == vars(_frame(resigned))
  candidates = tracker._events_between(after)
  assert {(event.resigned, event.passed) for event in candidates} == {(True, False), (False, True)}
  after.reliable = True
  assert not tracker.accept_visible_exit(after)
  assert not tracker.history_interrupted
  assert not tracker.accept(after, recover=True)
  assert tracker.history_interrupted and tracker.ply == 4 * (PASS_LIMIT - 1)
  assert tracker.accept_unclassified_exit(after)
  assert not tracker.history_interrupted
  assert tracker.unclassified_exits == {tracker.ply: actor}
  for view, game in zip(tracker.observation_variants(), (reference, resigned), strict=True):
    expected = judge.observe_for(game, tracker.viewer, history_limit=_HISTORY, canonical=True)
    for key in expected:
      np.testing.assert_array_equal(view[key], expected[key])
  assert not tracker.accept_unclassified_exit(after)


def test_qq_spectator_tracks_public_flags_without_private_ranks():
  frame = _frame(_opening())
  ranks = [-1] * CELLS
  flag = frame.kinds.index(Kind.FLAG)
  ranks[flag] = Kind.FLAG
  frame.kinds = tuple(ranks)
  tracker = Tracker(_HISTORY, _DIRECTION, spectating=True)
  assert tracker.accept(frame)
  assert tracker.game is None
  observation = tracker.observation()
  assert (observation["cells"][:, 2] == -1).all()
  flag_cell = tracker.to_canonical[flag]
  assert observation["cells"][flag_cell, 3] == Kind.FLAG
  assert observation["piece_support"][flag_cell] == 1 << Kind.FLAG

  # 允许看棋的旁观者可以看到南方的旗，司令仍在场时这仍是私有信息。
  tracker.reset()
  assert tracker.accept(_frame(_opening()))
  observation = tracker.observation()
  assert (observation["cells"][:, 2] == -1).all()
  assert observation["cells"][flag_cell, 3] == -1


def test_qq_spectator_preview_requires_visible_ranks_and_preserves_public_obs():
  reference = _opening()
  tracker = Tracker(_HISTORY, _DIRECTION, spectating=True)
  assert tracker.accept(_frame(reference))
  assert tracker.spectator_observation() is None
  off_turn = tracker.spectator_observation(require_own_turn=False)
  assert off_turn is not None and off_turn["global"][1] == (reference.turn - _VIEWER) % 4
  off_turn_own = off_turn["cells"][:, 1] == 0
  assert (off_turn["cells"][off_turn_own, 2] >= 0).all()
  assert (off_turn["cells"][~off_turn_own, 2] == -1).all()
  for src, dst in _MOVES[:3]:
    _play_quiet(reference, src, dst)
    assert tracker.accept(_frame(reference, red=(dst,), yellow=(src,)))

  public = tracker.observation()
  preview = tracker.spectator_observation()
  assert preview is not None and preview["global"][10] == 3
  own = public["cells"][:, 1] == 0
  np.testing.assert_array_equal(
    preview["cells"][own, 2], _view(reference, canonical=True)["cells"][own, 2]
  )
  np.testing.assert_array_equal(preview["piece_support"][own], 1 << preview["cells"][own, 2])
  np.testing.assert_array_equal(preview["cells"][~own], public["cells"][~own])
  np.testing.assert_array_equal(preview["piece_support"][~own], public["piece_support"][~own])
  for field in set(public) - {"cells", "piece_support"}:
    np.testing.assert_array_equal(preview[field], public[field])
  assert (tracker.observation()["cells"][:, 2] == -1).all()

  frame = _frame(reference)
  frame.turn = None
  assert tracker.accept(frame)
  without_timer = tracker.spectator_observation()
  assert without_timer is not None
  for field in preview:
    np.testing.assert_array_equal(without_timer[field], preview[field])
  frame = _frame(reference)
  ranks = list(frame.kinds)
  ranks[frame.owners.index(_VIEWER)] = -1
  frame.kinds = tuple(ranks)
  assert tracker.accept(frame) and tracker.spectator_observation() is None
  assert tracker.spectator_observation(require_own_turn=False) is None


def test_qq_spectator_journal_preserves_public_and_model_views():
  reference = _opening()
  tracker = Tracker(_HISTORY, _DIRECTION, spectating=True)
  assert tracker.accept(_frame(reference))
  for move in _MOVES[:3]:
    _play_quiet(reference, *move)
    frame = _frame(reference)
    assert tracker.accept(frame)
  frame.arrow_directions = ()
  model_inputs = []

  def analyze(observation, *, direction, allow_pass, top):
    assert direction == _DIRECTION and allow_pass and top == 1
    model_inputs.append({key: value.tolist() for key, value in observation.items()})
    return Analysis((Suggestion(PASS_ACTION, None, None, 1.0, 0.0),), None, 1.0)

  inference = SimpleNamespace(analyze=analyze)
  stream = StringIO()
  public = get_analysis(inference, tracker, frame, 1, spectator_model=False)
  log_view(stream, tracker, frame, public)
  preview = get_analysis(inference, tracker, frame, 1, spectator_model=True)
  log_view(stream, tracker, frame, preview)
  public_row, preview_row = map(json.loads, stream.getvalue().splitlines())

  assert public_row["analysis"] is None and "inference_observation" not in public_row
  assert preview_row["analysis"]["moves"][0]["action"] == PASS_ACTION
  assert public_row["direction"] == preview_row["direction"] == _DIRECTION
  assert public_row["observation"] == preview_row["observation"]
  assert all(cell[2] == -1 for cell in preview_row["observation"]["cells"])
  assert model_inputs == [preview_row["inference_observation"]]
  own = [cell for cell in preview_row["inference_observation"]["cells"] if cell[1] == 0]
  assert len(own) == 25 and all(cell[2] >= 0 for cell in own)


@pytest.mark.parametrize("timer", (None, 3))
def test_qq_spectator_preview_uses_tracked_turn_unless_timer_disagrees(timer):
  reference = _opening()
  tracker = Tracker(_HISTORY, _DIRECTION, spectating=True)
  unknown_turn = _frame(reference)
  unknown_turn.turn = None
  assert tracker.accept(unknown_turn)
  assert tracker.spectator_observation() is None

  assert tracker.accept(_frame(reference))
  for src, dst in _MOVES[:2]:
    _play_quiet(reference, src, dst)
    assert tracker.accept(_frame(reference))

  assert tracker.turn == 3
  _play_quiet(reference, *_MOVES[2])
  frame = _frame(reference)
  frame.turn = timer
  assert tracker.accept(frame, recover=timer is not None)
  assert tracker.turn == _VIEWER
  preview = tracker.spectator_observation()
  if timer is None:
    assert preview is not None and preview["global"][1] == 0 and preview["global"][10] == 3
  else:
    assert preview is None


def test_qq_strict_spectator_starts_from_public_deployment_and_first_turn():
  reference = _opening()
  tracker = Tracker(_HISTORY, _DIRECTION, spectating=True, strict_history=True)
  tracker.note_setup()
  frame = _frame(reference)
  frame.step, frame.turn = 93, None
  frame.kinds = (-1,) * CELLS
  assert tracker.accept(frame)
  assert tracker.ply == 0 and not tracker.history_complete and not tracker.history_interrupted
  assert tracker.first is None

  first = _frame(reference)
  first.step = None
  first.kinds = (-1,) * CELLS
  assert tracker.accept(first)
  assert tracker.history_complete and tracker.game is None and tracker.first == 1
  for src, dst in _MOVES[:3]:
    _play_quiet(reference, src, dst)
    assert tracker.accept(_frame(reference))
  public = tracker.observation()
  assert tracker.history_complete and tracker.ply == 3 and public["global"][10] == 3
  assert (public["cells"][:, 2] == -1).all()
  assert tracker.spectator_observation() is not None

  tracker.note_setup()
  assert tracker.frame is None and not tracker.history_complete and not tracker.history_interrupted
  assert tracker.turn is None and tracker.ply == 0 and tracker.spectator_observation() is None


@pytest.mark.parametrize("saw_deployment_without_timer", (False, True))
def test_qq_strict_spectator_can_preview_after_missing_opening(saw_deployment_without_timer):
  reference = _opening()
  tracker = Tracker(256, _DIRECTION, spectating=True, strict_history=True)
  tracker.note_setup()
  if saw_deployment_without_timer:
    deployment = _frame(reference)
    deployment.turn = None
    assert tracker.accept(deployment) and tracker.awaiting_first_turn

  for move in _MOVES[:3]:
    _play_quiet(reference, *move)
  frame = _frame(reference)
  assert not tracker.accept(frame)
  assert tracker.accept(frame, recover=True)
  assert not tracker.history_complete and not tracker.history_interrupted
  assert not tracker.awaiting_first_turn and tracker.turn == _VIEWER

  preview = tracker.spectator_observation()
  assert preview is not None and preview["global"][10] == 0
  assert (preview["history"] == -1).all()
  own = preview["cells"][:, 1] == 0
  np.testing.assert_array_equal(
    preview["cells"][own, 2], _view(reference, canonical=True)["cells"][own, 2]
  )
  assert (tracker.observation()["cells"][:, 2] == -1).all()

  for move in _MOVES[3:7]:
    _play_quiet(reference, *move)
    assert tracker.accept(_frame(reference))
  preview = tracker.spectator_observation()
  assert preview is not None and preview["global"][10] == 4
  assert (preview["history"][:-4] == -1).all()


def test_qq_strict_setup_with_missed_opening_does_not_attach_partially():
  reference = _opening()
  tracker = Tracker(_HISTORY, _DIRECTION, strict_history=True)
  attach = Tracker(_HISTORY, _DIRECTION, strict_history=True)
  tracker.note_setup()
  _play_quiet(reference, *_MOVES[0])
  assert not tracker.accept(_frame(reference), recover=True)
  assert tracker.frame is None and not tracker.history_complete and tracker.history_interrupted

  assert attach.accept(_frame(reference), recover=True)
  assert attach.frame is not None and not attach.history_complete and not attach.history_interrupted


def test_qq_early_attach_keeps_elapsed_step_when_deployment_is_unchanged():
  reference = _opening()
  judge.report_pass(reference, 0)
  frame = _frame(reference)
  frame.reliable = frame.match_started = frame.hud_visible = True
  tracker = Tracker(_HISTORY, _DIRECTION, strict_history=True)
  tracker.note_setup()

  assert tracker.accept(frame, recover=True)
  assert tracker.opening_missing == tracker.ply == 1
  assert tracker.first == 1 and tracker.turn == reference.turn
  assert not tracker.history_complete and tracker.event is None
  assert tracker.passes[1] == PASS_LIMIT - 1
  assert (tracker.observation()["history"] == -1).all()


def test_qq_early_attach_keeps_pass_quota_when_board_proves_a_move():
  reference = _opening()
  actor = reference.turn
  source, destination = _MOVES[0]
  assert destination not in _TOPOLOGY["deployment_cells"][actor]
  _play_quiet(reference, source, destination)
  frame = _frame(reference)
  frame.reliable = frame.match_started = frame.hud_visible = True
  tracker = Tracker(_HISTORY, _DIRECTION, strict_history=True)
  tracker.note_setup()

  assert tracker.accept(frame, recover=True)
  assert tracker.opening_missing == tracker.ply == 1
  assert tracker.passes[actor] == PASS_LIMIT and tracker.moved[destination]
  assert not tracker.history_complete and tracker.event is None
  assert (tracker.observation()["history"] == -1).all()


def test_qq_early_attach_cross_checks_step_against_board_and_live_seats():
  reference = _opening()
  for move in _MOVES[:4]:
    _play_quiet(reference, *move)
  frame = _frame(reference)
  frame.reliable = frame.match_started = frame.hud_visible = True
  outside = sum(
    owner >= 0 and cell not in _TOPOLOGY["deployment_cells"][owner]
    for cell, owner in enumerate(frame.owners)
  )
  assert outside >= 2
  frame.step = outside - 1
  tracker = Tracker(_HISTORY, _DIRECTION, strict_history=True)
  tracker.note_setup()
  assert not tracker.accept(frame, recover=True)
  assert tracker.opening_missing is None

  judge.report_resign(reference, 1)
  frame = _frame(reference)
  frame.step = 4
  frame.reliable = frame.match_started = frame.hud_visible = True
  tracker.note_setup()
  assert not tracker.accept(frame, recover=True)
  assert tracker.opening_missing is None


def test_brief_vanishing_source_preserves_history_until_landing(monkeypatch):
  reference = _opening()
  tracker = Tracker(_HISTORY, _DIRECTION, strict_history=True)
  assert tracker.accept(_frame(reference))
  before = tracker.frame
  src, dst = _MOVES[0]
  transit = _frame(reference)
  transit.owners = tuple(-1 if i == src else value for i, value in enumerate(transit.owners))
  transit.kinds = tuple(-1 if i == src else value for i, value in enumerate(transit.kinds))
  assert not tracker.accept(transit)
  transit.turn, transit.my_turn = None, False
  assert not tracker.accept(transit)
  transit.yellow, transit.red = (src,), (dst,)
  assert not tracker.accept(transit, recover=True)
  assert tracker.frame is before and not tracker.history_interrupted
  transit.turn = (reference.turn + _DIRECTION) % 4
  with monkeypatch.context() as patch:
    from deepjunqi_qq.tracker import DEFENDER, Event

    patch.setattr(tracker, "_events_between", lambda *args, **kwargs: (
      Event(reference.turn, src, dst, DEFENDER),
    ))

    def rejected_attack(_event):
      raise ValueError("The partially painted move is not a legal attack")

    patch.setattr(tracker, "_apply_native", rejected_attack)
    assert not tracker.accept(transit)
  assert tracker.frame is before and not tracker.history_interrupted
  _play_quiet(reference, src, dst)
  assert tracker.accept(_frame(reference))
  _assert_native_view(tracker, reference)


def test_own_flag_capture_can_reveal_surviving_partners_flag():
  path = Path(__file__).parent / "fixtures" / "qq-own-elimination-ally-flag.json"
  before, after = (
    Frame(step=None, reliable=True, points=(), skip=None, match_started=True, **{
      key: tuple(tuple(item) if isinstance(item, list) else item for item in value)
      if isinstance(value, list) else value
      for key, value in raw.items()
    })
    for raw in json.loads(path.read_text(encoding="utf-8"))
  )
  tracker = Tracker(_HISTORY, _DIRECTION, strict_history=True)
  tracker.frame, tracker.turn, tracker.ply = before, before.turn, 408
  assert tracker.accept(after)
  assert tracker.event.captured_flag and tracker.event.removed == 1 << _VIEWER
  assert tracker.event.flags == (-1, -1, -1, -1)
  assert not tracker.history_interrupted


def test_trade_by_a_never_moved_piece_explains_its_armys_immobile_exit():
  path = Path(__file__).parent / "fixtures" / "qq-immobile-exit-after-trade.json"
  before, after = (
    Frame(step=None, reliable=True, points=(), skip=None, match_started=True, **{
      key: tuple(tuple(item) if isinstance(item, list) else item for item in value)
      if isinstance(value, list) else value
      for key, value in raw.items()
    })
    for raw in json.loads(path.read_text(encoding="utf-8"))
  )
  tracker = Tracker(_HISTORY, _DIRECTION, strict_history=True)
  tracker.frame, tracker.turn, tracker.ply = before, before.turn, 175
  assert tracker.accept(after)
  event = tracker.event
  assert (event.actor, event.src, event.dst, event.outcome, event.removed) == (1, 59, 54, BOTH, 1 << 1)
  assert not tracker.history_interrupted


def test_flag_capture_hidden_by_exit_notice_is_split_from_the_next_move():
  path = Path(__file__).parent / "fixtures" / "qq-flag-capture-then-fast-move.json"
  before, lifted, landed = (
    Frame(step=None, reliable=True, points=(), skip=None, match_started=True, **{
      key: tuple(tuple(item) if isinstance(item, list) else item for item in value)
      if isinstance(value, list) else value
      for key, value in raw.items()
    })
    for raw in json.loads(path.read_text(encoding="utf-8"))
  )
  tracker = Tracker(_HISTORY, _DIRECTION, strict_history=True)
  tracker.frame, tracker.turn, tracker.ply = before, before.turn, 98
  tracker.history_complete = True
  # The next player's piece is already lifted in the first frame after the notice.
  assert not tracker.accept(lifted, recover=True)
  capture = tracker.events[-1]
  assert (capture.actor, capture.src, capture.dst, capture.removed) == (2, 111, 116, 1 << 3)
  assert tracker.ply == 99 and tracker.turn == 1
  assert tracker.accept(landed, recover=True)
  assert (tracker.event.actor, tracker.event.src, tracker.event.dst) == (1, 75, 14)
  assert tracker.ply == 100 and not tracker.history_interrupted


def test_qq_strict_verified_opening_does_not_replace_history_after_a_gap():
  reference = _opening()
  tracker = Tracker(_HISTORY, _DIRECTION, strict_history=True)
  tracker.note_setup()
  assert tracker.accept(_frame(reference))
  assert tracker.history_complete
  before = tracker.frame
  for move in _MOVES[:2]:
    _play_quiet(reference, *move)
  assert not tracker.accept(_frame(reference), recover=True)
  assert tracker.history_interrupted and tracker.frame is before and tracker.game.ply == 0


def test_qq_strict_waits_for_visible_first_turn_before_reconstructing():
  reference = _opening()
  tracker = Tracker(_HISTORY, _DIRECTION, strict_history=True)
  before = _frame(reference)
  before.turn = None
  assert tracker.accept(before)
  _play_quiet(reference, *_MOVES[0])
  assert not tracker.accept(_frame(reference), recover=True)
  assert tracker.history_interrupted and not tracker.history_complete and tracker.frame is before


@pytest.mark.parametrize("timer", (None, 0))
def test_qq_first_quiet_move_recovers_native_opening_without_first_timer(timer):
  reference = _opening()
  tracker = Tracker(_HISTORY, _DIRECTION, strict_history=True)
  tracker.note_setup()
  drawable = _frame(reference)
  drawable.turn, drawable.step, drawable.match_started = None, 0, True
  expected = _view(reference, canonical=True)
  assert tracker.accept(drawable) and tracker.awaiting_first_turn
  assert tracker.recovered_opening is None

  _play_quiet(reference, *_MOVES[0])
  after = _frame(reference)
  after.turn = timer
  assert tracker.accept(after)
  assert tracker.history_complete and not tracker.history_interrupted
  assert not tracker.awaiting_first_turn and tracker.first == 1
  opening_frame, opening_obs = tracker.recovered_opening
  assert opening_frame is drawable
  for name, values in expected.items():
    np.testing.assert_array_equal(opening_obs[name], values, err_msg=name)
  _assert_native_view(tracker, reference)

  assert tracker.accept(after) and tracker.recovered_opening is None


@pytest.mark.parametrize(("first", "moves"), ((1, _MOVES[:2]), (0, ((0, 6), (90, 0)))))
@pytest.mark.parametrize("known_first", (False, True))
def test_qq_two_quiet_moves_restore_exact_opening_and_intermediate_observation(
  first, moves, known_first
):
  reference = judge.reported_game(_LAYOUT, _VIEWER, first, direction=_DIRECTION, allow_pass=True)
  tracker = Tracker(_HISTORY, _DIRECTION, strict_history=True)
  visible = Frame(
    **vars(_frame(reference)), points=(), skip=(0, 0), reliable=True, match_started=True
  )
  opening = visible if known_first else replace(visible, turn=None)
  assert tracker.accept(opening)
  opening_obs = _view(reference, canonical=True)
  _play_quiet(reference, *moves[0])
  middle_owners = _frame(reference).owners
  middle_turn = reference.turn
  middle_obs = _view(reference, canonical=True)
  _play_quiet(reference, *moves[1])
  after = Frame(
    **vars(_frame(reference)), points=(), skip=(0, 0), reliable=True, match_started=True
  )

  accepted = tracker.accept_two_opening_quiets(after) if known_first else tracker.accept(after)
  assert accepted and tracker.ply == 2 and tracker.first == first
  assert tracker.history_complete and not tracker.history_interrupted
  assert not tracker.awaiting_first_turn
  if known_first:
    assert tracker.recovered_opening is None
  else:
    recovered_frame, recovered_obs = tracker.recovered_opening
    assert recovered_frame is opening
    for key, expected in opening_obs.items():
      np.testing.assert_array_equal(recovered_obs[key], expected, err_msg=key)
  middle, actual_middle, first_event = tracker.recovered_opening_intermediate
  assert middle.step is None and middle.turn == middle_turn and middle.owners == middle_owners
  assert (first_event.actor, first_event.src, first_event.dst) == (first, *moves[0])
  assert (tracker.event.src, tracker.event.dst) == moves[1]
  for key, expected in middle_obs.items():
    np.testing.assert_array_equal(actual_middle[key], expected, err_msg=key)
  _assert_native_view(tracker, reference)
  assert tracker.accept(after) and tracker.recovered_opening_intermediate is None


def test_qq_two_quiet_opening_rejects_wrong_clock_kind_or_native_route():
  reference = _opening()
  tracker = Tracker(_HISTORY, _DIRECTION, strict_history=True)
  opening = Frame(
    **vars(_frame(reference)), points=(), skip=(0, 0), reliable=True, match_started=True
  )
  assert tracker.accept(opening)
  assert action_id(35, 124) not in judge.reported_actions(reference)
  for move in _MOVES[:2]:
    _play_quiet(reference, *move)
  after = Frame(
    **vars(_frame(reference)), points=(), skip=(0, 0), reliable=True, match_started=True
  )
  wrong_route = list(after.owners)
  wrong_route[124], wrong_route[36] = wrong_route[36], -1
  wrong_kind = list(after.kinds)
  wrong_kind[60] = int(Kind.FLAG)

  for changed in (
    replace(after, turn=None),
    replace(after, turn=1),
    replace(after, reliable=False),
    replace(after, owners=tuple(wrong_route)),
    replace(after, kinds=tuple(wrong_kind)),
  ):
    assert not tracker.accept_two_opening_quiets(changed)
    assert tracker.frame is opening and tracker.ply == 0 and tracker.game.ply == 0
    assert tracker.history_complete and tracker.recovered_opening_intermediate is None


@pytest.mark.parametrize(
  ("moves", "step", "timer"), ((2, 1, 3), (1, 2, 0), (1, None, 0), (1, 1, 3))
)
def test_qq_first_move_recovery_rejects_extra_differences_or_conflicting_hints(moves, step, timer):
  reference = _opening()
  tracker = Tracker(_HISTORY, _DIRECTION, strict_history=True)
  before = _frame(reference)
  before.turn, before.match_started = None, True
  assert tracker.accept(before) and tracker.awaiting_first_turn
  for move in _MOVES[:moves]:
    _play_quiet(reference, *move)
  after = _frame(reference)
  after.step, after.turn = step, timer
  assert not tracker.accept(after, recover=True)
  assert tracker.frame is before and tracker.awaiting_first_turn and tracker.history_interrupted
  assert not tracker.history_complete and tracker.recovered_opening is None


def test_qq_tracker_recovers_after_missed_frames_without_inventing_moves():
  reference = _opening()
  tracker = Tracker(_HISTORY, _DIRECTION)
  assert tracker.accept(_frame(reference))
  for move in _MOVES[:2]:
    _play_quiet(reference, *move)
  after_gap = _frame(reference)
  assert not tracker.accept(after_gap)
  assert tracker.frame.step == 0 and tracker.game is not None

  assert tracker.accept(after_gap, recover=True)
  assert tracker.game is None and tracker.event is None
  rebuilt = tracker.observation()
  assert rebuilt["global"][2] == 2 and rebuilt["global"][10] == 0
  assert (rebuilt["history"] == -1).all()
  assert (rebuilt["pass_history"] == -1).all()
  native_cells = _view(reference, canonical=True)["cells"]
  np.testing.assert_array_equal(rebuilt["cells"][:, :3], native_cells[:, :3])

  _play_quiet(reference, *_MOVES[2])
  assert tracker.accept(_frame(reference))
  assert (tracker.event.src, tracker.event.dst) == _MOVES[2]
  assert tracker.observation()["global"][10] == 1


def _two_target_frames():
  owners = [-1] * CELLS
  for square, owner in ((1, 1), (2, 0), (3, 1), (20, 0), (86, _VIEWER), (116, 3)):
    owners[square] = owner
  ranks = [-1] * CELLS
  ranks[86] = Kind.FLAG
  common = dict(kinds=tuple(ranks), my_turn=False, red=(), yellow=())
  before = SimpleNamespace(step=10, owners=tuple(owners), turn=0, **common)
  owners[2] = -1
  after = SimpleNamespace(step=11, owners=tuple(owners), turn=3, **common)
  return before, after


@pytest.mark.parametrize(
  ("before_red", "after_red", "after_yellow", "destination"),
  [((), (), (), None), ((1,), (1,), (), None), ((), (1,), (), 1), ((1,), (1,), (2,), 1)],
)
def test_qq_defender_survives_at_two_possible_targets(
  before_red, after_red, after_yellow, destination
):
  before, after = _two_target_frames()
  before.red = before_red
  after.red, after.yellow = after_red, after_yellow
  tracker = Tracker(_HISTORY, _DIRECTION)
  assert tracker.accept(before)
  if destination is None:
    assert not tracker.accept(after)
    assert tracker.frame is before
    assert tracker.accept(after, recover=True)
    assert tracker.event is None and tracker.observation()["global"][10] == 0
    assert not tracker.observation()["capture_counts"].any()
  else:
    assert tracker.accept(after)
    event = tracker.event
    assert (event.src, event.dst, event.outcome) == (2, 1, Outcome.DEFENDER_WINS)
    canonical_target = tracker.to_canonical[destination]
    assert tracker.observation()["capture_counts"][canonical_target] == 1


@pytest.mark.parametrize(
  ("landed", "reliable", "next_turn_at", "resolved"),
  [
    (True, True, 0.24, True),
    (True, False, 0.24, True),
    (False, True, 0.24, False),
    (True, True, 1.75, False),
  ],
)
def test_qq_stable_frames_keep_recent_target_flash_for_its_own_board(
  landed, reliable, next_turn_at, resolved
):
  pytest.importorskip("PIL")
  from deepjunqi_qq.__main__ import StableFrames
  from deepjunqi_qq.vision import Frame

  before, after = _two_target_frames()
  geometry = dict(
    points=tuple(map(tuple, _TOPOLOGY["coordinates"])), skip=(100, 120), reliable=True
  )
  before = Frame(**vars(before), **geometry)
  after = Frame(**vars(after), **geometry)
  stable = StableFrames()
  tracker = Tracker(_HISTORY, _DIRECTION)
  assert stable.update(before, 0.0) is None
  assert tracker.accept(stable.update(before, 0.17))

  # 红框只出现在一帧，计时器仍显示上一个行棋方。
  flash = replace(after if landed else before, turn=before.turn, red=(1,), reliable=reliable)
  stable.update(flash, 0.20)
  assert stable.update(after, next_turn_at) is None
  assert stable.update(after, next_turn_at + 0.08) is None
  confirmed = stable.update(after, next_turn_at + 0.17)
  assert confirmed.red == ((1,) if resolved else ())
  assert tracker.accept(confirmed) == resolved
  if resolved:
    event = tracker.event
    assert (event.src, event.dst, event.outcome) == (2, 1, Outcome.DEFENDER_WINS)
  else:
    assert tracker.event is None and tracker.turn == 0


def test_qq_inference_maps_counterclockwise_scores_back_to_native_actions():
  class OrderedPolicy:
    def predict(self, observation, ids, offsets):
      assert tuple(offsets) == (0, len(ids))
      assert observation["global"][11] == 1
      scores = np.linspace(0.0, 1.0, len(ids))
      return ids[None], scores[None], np.array([[0.0, 1.0, 2.0]])

  reference = _opening()
  for move in _MOVES[:3]:
    _play_quiet(reference, *move)
  assert reference.turn == _VIEWER
  observation = _view(reference, canonical=True)
  legal = reference.legal_actions(canonical=True)
  inference = Inference.__new__(Inference)
  inference.policy = OrderedPolicy()
  inference.history_length = _HISTORY

  result = inference.analyze_game(reference)
  assert result == inference.analyze(observation, direction=_DIRECTION)
  assert result.moves[0].action == PASS_ACTION
  assert result.moves[0].src is None and result.moves[0].dst is None
  assert result.pass_probability == result.moves[0].probability
  assert result.outcome[0] < result.outcome[1] < result.outcome[2]

  xy = _TOPOLOGY["coordinates"]
  cell_at = {tuple(point): cell for cell, point in enumerate(xy)}
  reflected = np.array([cell_at[(16 - x, y)] for x, y in xy])
  moves = legal[legal != PASS_ACTION]
  order = np.argsort(reflected[moves // CELLS] * CELLS + reflected[moves % CELLS])[::-1]
  assert [move.action for move in result.moves[1:]] == moves[order[:2]].tolist()
  for move in result.moves[1:]:
    assert (move.src, move.dst) == divmod(move.action, CELLS)
  no_pass = inference.analyze_game(reference, allow_pass=False)
  assert no_pass.pass_probability is None
  assert [move.action for move in no_pass.moves] == moves[order[:3]].tolist()


def test_whole_army_exit_is_accepted_while_the_last_moves_red_box_is_redrawn():
  # a, 2026-12-15 08:46: the right-hand army left on its turn and the frame also showed the red box
  # of our own previous attack. The tracker lost the history and two of our turns went unplayed.
  path = Path(__file__).parent / "fixtures" / "qq-exit-with-stale-red-box.json"
  before, after = (
    Frame(step=None, reliable=True, points=(), skip=None, match_started=True, **{
      key: tuple(tuple(item) if isinstance(item, list) else item for item in value)
      if isinstance(value, list) else value
      for key, value in raw.items()
    })
    for raw in json.loads(path.read_text(encoding="utf-8"))
  )
  assert after.red == (44,) and before.red == ()
  tracker = Tracker(_HISTORY, _DIRECTION, strict_history=True)
  tracker.frame, tracker.turn, tracker.ply = before, before.turn, 27
  tracker.history_complete = True
  assert not tracker.accept(after)
  tracker.history_interrupted = False
  assert tracker.accept_visible_exit(after)
  assert tracker.event.resigned and tracker.event.removed == 1 << 1
  assert tracker.ply == 28 and tracker.turn == 0 and not tracker.history_interrupted


def test_whole_army_exit_and_the_next_move_in_one_gap_are_both_accepted():
  # a and b, 2026-12-17 02:46: the left army left and the right seat moved before a quiet frame.
  # Both trackers lost the history and neither seat moved for about three minutes.
  from junqi import judge

  from deepjunqi_qq.tracker import action_id

  raw = json.loads((Path(__file__).parent / "fixtures" / "qq-exit-then-next-move.json").read_text(encoding="utf-8"))
  state = raw["tracker"]

  def frame(values):
    return Frame(**{
      key: tuple(tuple(item) if isinstance(item, list) else item for item in value)
      if isinstance(value, list) else value
      for key, value in values.items()
    })

  tracker = Tracker(_HISTORY, state["direction"], viewer=state["viewer"], strict_history=True)
  game = judge.reported_game(
    np.asarray(state["opening_layout"]), state["viewer"], state["first"], direction=state["direction"], allow_pass=True
  )
  for event in state["events"]:
    if event["resigned"]:
      judge.report_resign(game, event["actor"])
    elif event["passed"]:
      judge.report_pass(game, event["removed"])
    else:
      judge.report_step(
        game, action_id(event["src"], event["dst"]), event["outcome"], tuple(event["flags"]),
        bool(event["captured_flag"]), event["removed"],
      )
  before, after = frame(raw["before"]), frame(raw["after"])
  tracker.game, tracker.frame, tracker.turn = game, before, state["turn"]
  tracker.ply, tracker.first, tracker.history_complete = len(state["events"]), state["first"], True
  tracker.passes = np.asarray(state["passes"], dtype=np.uint8)
  assert not tracker.accept(after, recover=True)
  assert not tracker.accept_visible_exit(after)
  assert tracker.accept_exit_then_move(after)
  assert tracker.ply == 98 and not tracker.history_interrupted
  assert (tracker.event.actor, tracker.event.src, tracker.event.dst) == (3, 0, 109)
  assert tracker.turn == tracker.viewer


def test_marshal_trade_waits_while_qq_has_painted_only_one_flag():
  # a, 2026-12-17 08:06: two marshals removed each other and QQ painted the attacker's flag first.
  # A flagless trade was also legal, so the wait ended at once and the history was lost.
  from junqi import judge

  from deepjunqi_qq.tracker import action_id

  raw = json.loads((Path(__file__).parent / "fixtures" / "qq-marshal-trade-one-flag-first.json").read_text(encoding="utf-8"))
  state = raw["tracker"]

  def frame(values):
    return Frame(**{
      key: tuple(tuple(item) if isinstance(item, list) else item for item in value)
      if isinstance(value, list) else value
      for key, value in values.items()
    })

  tracker = Tracker(_HISTORY, state["direction"], viewer=state["viewer"], strict_history=True)
  game = judge.reported_game(
    np.asarray(state["opening_layout"]), state["viewer"], state["first"], direction=state["direction"], allow_pass=True
  )
  for event in state["events"]:
    judge.report_step(
      game, action_id(event["src"], event["dst"]), event["outcome"], tuple(event["flags"]),
      bool(event["captured_flag"]), event["removed"],
    )
  tracker.game, tracker.frame, tracker.turn = game, frame(raw["before"]), state["turn"]
  tracker.ply, tracker.first, tracker.history_complete = len(state["events"]), state["first"], True
  tracker.passes = np.asarray(state["passes"], dtype=np.uint8)
  after = frame(raw["after"])
  assert not tracker.accept(after, recover=True)
  assert not tracker.history_interrupted and tracker.ply == 35
  kinds = list(after.kinds)
  kinds[26] = 11
  assert tracker.accept(replace(after, kinds=tuple(kinds)), recover=True)
  assert tracker.ply == 36 and tracker.event.outcome == 3 and tracker.event.flags == (26, 58, -1, -1)


def test_a_move_and_the_next_seats_lost_attack_on_it_in_one_gap_are_both_accepted():
  # b, 2026-12-17 07:06: the left seat ran 128->110 on the railway and the right seat attacked it
  # from 111 and lost before a quiet frame. The tracker found no single event and lost the history.
  from junqi import judge

  from deepjunqi_qq.tracker import action_id

  raw = json.loads((Path(__file__).parent / "fixtures" / "qq-long-move-then-lost-attack.json").read_text(encoding="utf-8"))
  state = raw["tracker"]

  def frame(values):
    return Frame(**{
      key: tuple(tuple(item) if isinstance(item, list) else item for item in value)
      if isinstance(value, list) else value
      for key, value in values.items()
    })

  tracker = Tracker(_HISTORY, state["direction"], viewer=state["viewer"], strict_history=True)
  game = judge.reported_game(
    np.asarray(state["opening_layout"]), state["viewer"], state["first"], direction=state["direction"], allow_pass=True
  )
  for event in state["events"]:
    judge.report_step(
      game, action_id(event["src"], event["dst"]), event["outcome"], tuple(event["flags"]),
      bool(event["captured_flag"]), event["removed"],
    )
  tracker.game, tracker.frame, tracker.turn = game, frame(raw["before"]), state["turn"]
  tracker.ply, tracker.first, tracker.history_complete = len(state["events"]), state["first"], True
  tracker.passes = np.asarray(state["passes"], dtype=np.uint8)
  assert tracker.accept(frame(raw["after"]), recover=True)
  assert tracker.ply == 76 and not tracker.history_interrupted
  assert (tracker.event.actor, tracker.event.src, tracker.event.dst) == (3, 111, 110)
  assert tracker.turn == tracker.viewer


def test_last_pass_exit_is_accepted_when_the_partners_revealed_flag_fades():
  # a, 2026-12-17 14:23: the right seat, on its last pass, left the board on its turn while QQ stopped
  # drawing the partner's revealed flag. The exit check wanted every other square unchanged and the
  # tracker stalled on our own turn until the match ended.
  import numpy as np
  from junqi import judge

  from deepjunqi_qq.tracker import action_id

  raw = json.loads((Path(__file__).parent / "fixtures" / "qq-exit-with-faded-partner-flag.json").read_text(encoding="utf-8"))
  state = raw["tracker"]

  def frame(values):
    return Frame(**{
      key: tuple(tuple(item) if isinstance(item, list) else item for item in value)
      if isinstance(value, list) else value
      for key, value in values.items() if key in Frame.__dataclass_fields__
    })

  tracker = Tracker(_HISTORY, state["direction"], viewer=state["viewer"], strict_history=True)
  game = judge.reported_game(
    np.asarray(state["opening_layout"]), state["viewer"], state["first"], direction=state["direction"], allow_pass=True
  )
  for event in state["events"]:
    if event["resigned"]:
      judge.report_resign(game, event["actor"])
    elif event["passed"]:
      judge.report_pass(game, event["removed"])
    else:
      judge.report_step(
        game, action_id(event["src"], event["dst"]), event["outcome"], tuple(event["flags"]),
        bool(event["captured_flag"]), event["removed"],
      )
  tracker.game, tracker.frame, tracker.turn = game, frame(raw["before"]), state["turn"]
  tracker.ply, tracker.first, tracker.history_complete = len(state["events"]), state["first"], True
  tracker.passes = np.asarray(state["passes"], dtype=np.uint8)
  after = frame(raw["after"])
  assert raw["before"]["kinds"][26] == 11 and raw["after"]["kinds"][26] == -1
  assert tracker.accept_unclassified_exit(after)
  assert tracker.unclassified_exits == {146: 3}
  assert tracker.ply == 146 and not tracker.history_interrupted
  assert 3 not in tracker.frame.owners and tracker.turn == tracker.viewer



def test_unsettled_opening_frame_starts_the_history_before_a_fast_first_move():
  # b, 2026-12-18 01:52: the first mover captured on its first frame. The only opening frame never
  # settled, the tracker saw the move first and lost the history, and our seat timed out of the match.
  raw = json.loads((Path(__file__).parent / "fixtures" / "qq-opening-then-fast-first-move.json").read_text(encoding="utf-8"))

  def frame(values):
    return Frame(**{
      key: tuple(tuple(item) if isinstance(item, list) else item for item in value)
      if isinstance(value, list) else value
      for key, value in values.items() if key in Frame.__dataclass_fields__
    })

  tracker = Tracker(_HISTORY, raw["direction"], viewer=raw["viewer"], strict_history=True)
  tracker.note_setup()
  opening, first_move = frame(raw["opening"]), frame(raw["first_move"])
  assert tracker.accept(opening, arrow_only=True)
  assert tracker.history_complete and tracker.ply == 0 and tracker.first == 3
  assert tracker.accept(first_move)
  assert tracker.ply == 1 and not tracker.history_interrupted
  assert tracker.frame.owners[64] == 3


def test_unsettled_frame_without_a_setup_still_waits():
  raw = json.loads((Path(__file__).parent / "fixtures" / "qq-opening-then-fast-first-move.json").read_text(encoding="utf-8"))
  values = raw["opening"]
  opening = Frame(**{
    key: tuple(tuple(item) if isinstance(item, list) else item for item in value)
    if isinstance(value, list) else value
    for key, value in values.items() if key in Frame.__dataclass_fields__
  })
  tracker = Tracker(_HISTORY, raw["direction"], viewer=raw["viewer"], strict_history=True)
  assert not tracker.accept(opening, arrow_only=True)
  assert tracker.frame is None

def test_marshal_trade_waits_for_the_flags_qq_paints_after_the_pieces_go():
  # a, 2026-12-15 20:49: the partner's marshal and an enemy marshal removed each other. The stable
  # frame came before QQ painted the two flags, the judge found no trade without them, and the
  # tracker lost the history: five of our turns went unplayed and the seat timed out of the match.
  from junqi import judge

  from deepjunqi_qq.tracker import action_id

  raw = json.loads((Path(__file__).parent / "fixtures" / "qq-marshal-trade-before-flags.json").read_text(encoding="utf-8"))
  state = raw["tracker"]

  def frame(values, **flags):
    kinds = list(values["kinds"])
    for cell in flags.values():
      kinds[cell] = 11
    return Frame(step=None, reliable=True, points=(), skip=None, match_started=True, my_turn=False, **{
      key: tuple(tuple(item) if isinstance(item, list) else item for item in value)
      if isinstance(value, list) else value
      for key, value in (values | {"kinds": kinds}).items()
    })

  tracker = Tracker(_HISTORY, state["direction"], viewer=state["viewer"], strict_history=True)
  game = judge.reported_game(
    np.asarray(state["opening_layout"]), state["viewer"], state["first"], direction=state["direction"], allow_pass=True
  )
  for event in state["events"]:
    judge.report_step(
      game, action_id(event["src"], event["dst"]), event["outcome"], tuple(event["flags"]),
      bool(event["captured_flag"]), event["removed"],
    )
  tracker.game, tracker.frame, tracker.turn = game, frame(raw["before"]), state["turn"]
  tracker.ply, tracker.first, tracker.history_complete = len(state["events"]), state["first"], True
  tracker.passes = np.asarray(state["passes"], dtype=np.uint8)
  for recover in (False, True):
    assert not tracker.accept(frame(raw["after"]), recover=recover)
    assert not tracker.history_interrupted and tracker.ply == 88
  assert tracker.accept(frame(raw["after"], partner=26, enemy=116), recover=True)
  assert tracker.ply == 89 and tracker.event.outcome == 3 and tracker.event.flags == (26, -1, -1, 116)
