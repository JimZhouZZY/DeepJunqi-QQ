from dataclasses import replace
from types import SimpleNamespace

import pytest

from deepjunqi_qq import remote_client as remote
from deepjunqi_qq.automation import Action, AutomationConfig, Blocker, Observation, Phase
from deepjunqi_qq.automation_lobby import LobbySnapshot, LobbyTree
from deepjunqi_qq.dialog import Dialog
from deepjunqi_qq.remote_protocol import Command, encode_command, view_stamp
from deepjunqi_qq.vision import Frame
from deepjunqi_qq.windows import Bounds, Capture, ClickResult

_CONFIG = AutomationConfig(123456, 456789, "小兵专区 > 房间2")
_LOBBY = LobbySnapshot(Observation(Phase.ROOM, own_id=_CONFIG.own_id), "QQ")
_POINTS = tuple((20 * (cell % 13) + 15, 20 * (cell // 13) + 15) for cell in range(129))
_BOUNDS = Bounds(0, 0, 300, 300)
_SOURCE, _DESTINATION = 60, 61


def frame(**changes):
  owners, kinds = [-1] * 129, [-1] * 129
  owners[_SOURCE], kinds[_SOURCE] = 2, 0
  return replace(
    Frame(
      20,
      tuple(owners),
      tuple(kinds),
      True,
      2,
      (),
      (),
      _POINTS,
      (265, 275),
      True,
      match_started=True,
      skip_visible=True,
    ),
    **changes,
  )


def board(observation=None, **changes):
  return replace(
    remote._Board(23, 42, Capture(_BOUNDS, None), "desktop", frame=observation), **changes
  )


@pytest.fixture
def runner(monkeypatch):
  clock = SimpleNamespace(value=100.0)
  monkeypatch.setattr(
    remote, "time", SimpleNamespace(time=lambda: clock.value, monotonic=lambda: clock.value,
                                    sleep=lambda seconds: setattr(clock, "value", clock.value + seconds))
  )
  submitted = []
  moved = []
  monkeypatch.setattr(remote.win, "_process_id", lambda hwnd: 42)
  monkeypatch.setattr(
    remote.win, "submit_client_click", lambda *args: submitted.append(args) or ClickResult.QUEUED
  )
  monkeypatch.setattr(remote.win, "move_client_pointer", lambda *args: moved.append(args) or True)
  monkeypatch.setattr(remote.win, "pointer_at_client_point", lambda *args: True)
  client = remote._Client.__new__(remote._Client)
  client.config = _CONFIG
  client.title = None
  client.dry_run = False
  client.paused = client.stopped = False
  client.hotkeys = SimpleNamespace(poll=lambda: ())
  client.last_link = clock.value
  client.lease = "action"
  client.completed = {}
  client.active = client.ack = client.surrender_window = client.lobby_job = None
  current = SimpleNamespace(board=board(frame()))

  def sample(**_):
    stamp = view_stamp(_LOBBY.observation, current.board.frame, frozenset(), 1)
    return remote._View(current.board, _LOBBY, stamp, frozenset())

  client.observe = sample
  client.board = lambda: current.board
  return client, current, clock, submitted, moved


def command(client, kind, args=None, until=105.0):
  return Command("action", kind, client.observe().stamp, args or {}, until)


def test_late_surrender_dialog_clicks_only_owned_confirmation(runner, monkeypatch):
  from pathlib import Path

  import numpy as np
  from PIL import Image

  client, current, clock, submitted, _ = runner
  current.board = board(frame(), buttons=(("resign", (270, 280)),))
  client.dispatch(command(client, "surrender"), client.observe())
  assert client.ack.reason == "surrender_button_submitted"
  scene = Image.new("RGB", (800, 570))
  with Image.open(Path(__file__).parent / "fixtures/qq-surrender-confirm-vm.png") as popup:
    scene.paste(popup, (250, 214))
  shot = Capture(Bounds(0, 0, 800, 570), np.asarray(scene))
  client.vision_key = client.playing_window = (23, 42)
  client.seat_receipt = True
  monkeypatch.setattr(remote.win, "find_game_window", lambda *a, **kw: 23)
  monkeypatch.setattr(remote.win, "_window_executable", lambda hwnd: "junqirpg.exe")
  monkeypatch.setattr(remote.win, "is_foreground", lambda hwnd: True)
  monkeypatch.setattr(remote.win, "_unobstructed_client", lambda *a, **kw: True)
  monkeypatch.setattr(remote.win, "capture", lambda hwnd: shot)
  clock.value += 12
  client.last_link = clock.value
  current.board = remote._Client.board(client)
  assert current.board.buttons == (("resign-confirm", (347, 327)),)
  client.lease = "confirm"
  order = replace(command(client, "confirm-surrender", until=120), id=client.lease)
  client.dispatch(order, client.observe())
  client.dispatch(order, client.observe())
  assert [click[2] for click in submitted] == [(270, 280), (347, 327)]
  assert client.ack.reason == "confirmation_button_submitted"
  assert remote._Client.board(client).buttons == (("resign-confirm", (347, 327)),)


def test_pending_seat_receipt_blocks_second_sit_while_window_opens(runner):
  client, current, clock, _, _ = runner
  client.seat_receipt = (_CONFIG.room_name, "1", 3, clock.value)
  current.board = remote._Board()
  client.dispatch(command(client, "sit", {"table_id": "1", "seat": 3}), client.observe())
  assert client.ack.reason == "waiting_for_seat_window"
  assert client.seat_receipt == (_CONFIG.room_name, "1", 3, clock.value)


@pytest.mark.parametrize("matched", [False, True])
def test_unassigned_setup_close_checks_own_public_id(runner, monkeypatch, matched):
  client, current, _, _, _ = runner
  client.seat_receipt = None
  current.board = board(frame())
  closed = []
  monkeypatch.setattr(remote, "_empty_unassigned_setup", lambda board: True)
  monkeypatch.setattr(remote.win, "activate_window", lambda hwnd: True)
  monkeypatch.setattr(client, "board_account", lambda *args: _CONFIG.own_id if matched else None)
  monkeypatch.setattr(remote.win, "close_setup_window", lambda *args: closed.append(args) or True)
  client.dispatch(command(client, "leave-unassigned-setup"), client.observe())
  assert closed == ([(23, 42)] if matched else [])


def test_avatar_read_discards_stale_menu_before_reading_next_seat(runner, monkeypatch):
  client, _, _, submitted, _ = runner
  menus = iter([(56, "Other[654321]"), (78, "Partner[456789]")])
  closed = []
  monkeypatch.setattr(remote.win, "board_player_menu", lambda hwnd: next(menus))
  monkeypatch.setattr(remote.win, "close_board_menu", lambda hwnd, menu: closed.append(menu) or True)
  monkeypatch.setattr(remote.win, "submit_client_click",
                      lambda *args, **kwargs: submitted.append(args) or ClickResult.QUEUED)
  result = client.board_account(command(client, "ready"),
                                board(frame(setting_up=True, match_started=False)), (0.1, 0.53))
  assert result == _CONFIG.peer_id and closed == [56, 78] and len(submitted) == 1


def test_move_reconfirms_source_after_pointer_leaves_and_deduplicates(runner):
  client, current, clock, submitted, moved = runner
  order = command(client, "move", {"src": _SOURCE, "dst": _DESTINATION})
  client.dispatch(order, client.observe())
  assert [args[2] for args in submitted] == [_POINTS[_SOURCE]]
  assert client.active is not None and client.ack is None

  current.board = board(frame(selected=_SOURCE))
  clock.value += 0.2
  client.advance()
  assert [args[2] for args in moved] == [_POINTS[_DESTINATION]]
  assert len(submitted) == 1
  clock.value += 0.2
  client.advance()
  assert [args[2] for args in submitted] == [_POINTS[_SOURCE], _POINTS[_DESTINATION]]
  assert client.ack.status == "applied" and client.active is None
  client.dispatch(order, client.observe())
  assert len(submitted) == 2 and client.ack.status == "applied"


@pytest.mark.parametrize("delay,submitted_count", [(0.08, 2), (0.4, 1)])
def test_selection_blink_seen_in_report_frame_before_sync(runner, delay, submitted_count):
  client, current, clock, submitted, _ = runner
  order = command(client, "move", {"src": _SOURCE, "dst": _DESTINATION})
  client.dispatch(order, client.observe())
  clock.value += 0.2
  client.advance()
  clock.value += 0.2
  current.board = board(frame(selected=_SOURCE))
  client.observe_move_selection(current.board)
  current.board = board(frame())
  clock.value += delay
  client.advance()
  assert len(submitted) == submitted_count
  if submitted_count == 2:
    assert submitted[-1][2] == _POINTS[_DESTINATION]


def test_displaced_pointer_reaims_without_clicking_the_source_again(runner, monkeypatch):
  client, current, clock, submitted, moved = runner
  client.dispatch(command(client, "move", {"src": _SOURCE, "dst": _DESTINATION}), client.observe())
  clock.value += 0.2
  client.advance()
  current.board = board(frame(selected=_SOURCE))
  checks = iter((False, True))
  monkeypatch.setattr(remote.win, "pointer_at_client_point", lambda *args: next(checks))
  clock.value += 0.2
  client.advance()
  assert len(submitted) == 1 and len(moved) == 2
  clock.value += 0.2
  client.advance()
  assert [item[2] for item in submitted] == [_POINTS[_SOURCE], _POINTS[_DESTINATION]]
  assert client.ack.reason == "destination_submitted"


def test_move_clears_piece_tooltip_and_requires_fresh_selection(runner):
  from pathlib import Path

  from PIL import Image

  for name in ("tooltip", "clear"):
    with Image.open(Path(__file__).parent / f"fixtures/qq-piece-hover-{name}.png") as image:
      assert remote._has_piece_tooltip(image) == (name == "tooltip")
  client, current, clock, submitted, moved = runner
  order = command(client, "move", {"src": _SOURCE, "dst": _DESTINATION})
  client.dispatch(order, client.observe())
  current.board = board(None, piece_tooltip=True)
  client.advance()
  assert moved and moved[-1][2] != _POINTS[_DESTINATION] and len(submitted) == 1
  clock.value += 0.2
  current.board = board(frame())
  client.advance()
  assert len(submitted) == 1
  current.board = board(frame(selected=_SOURCE))
  client.advance()
  assert [entry[2] for entry in submitted] == [_POINTS[_SOURCE], _POINTS[_DESTINATION]]


def test_tooltip_already_visible_at_move_start_clears_without_clicking(runner):
  client, current, _, submitted, moved = runner
  current.board = board(frame(), piece_tooltip=True)
  order = command(client, "move", {"src": _SOURCE, "dst": _DESTINATION})
  client.dispatch(order, client.observe())
  assert not submitted and len(moved) == 1 and client.active is None
  assert client.ack.status == "blocked" and client.ack.reason == "tooltip_pointer_moved"


@pytest.mark.parametrize("step,clicks", [(20, 1), (21, 0)])
def test_cleared_tooltip_resumes_only_the_same_move(runner, step, clicks):
  client, current, _, submitted, _ = runner
  current.board = board(frame(), piece_tooltip=True)
  client.board = lambda: board(frame(step=step))
  order = command(client, "move", {"src": _SOURCE, "dst": _DESTINATION})
  client.dispatch(order, client.observe())
  assert len(submitted) == clicks
  assert (client.active is not None) == bool(clicks)


@pytest.mark.parametrize(
  "change", ["expired", "paused", "disconnect", "different-window", "changed-board"]
)
def test_in_progress_move_never_submits_destination_after_invalidated_scene(runner, change):
  client, current, clock, submitted, _ = runner
  order = command(client, "move", {"src": _SOURCE, "dst": _DESTINATION})
  client.dispatch(order, client.observe())
  if change == "expired":
    clock.value = order.until + 1
  elif change == "paused":
    client.hotkeys = SimpleNamespace(poll=lambda: ("toggle",))
  elif change == "disconnect":
    client.last_link = clock.value - 3
  elif change == "different-window":
    current.board = board(frame(selected=_SOURCE), hwnd=24)
  else:
    current.board = board(frame(step=21, selected=_SOURCE))
    clock.value += 0.2
  client.advance()
  assert len(submitted) == 1
  assert client.active is None and client.ack.status == "failed"


@pytest.mark.parametrize("lasting", [False, True])
def test_one_frame_without_the_skip_button_does_not_abandon_a_selected_source(runner, lasting):
  client, current, clock, submitted, _ = runner
  order = command(client, "move", {"src": _SOURCE, "dst": _DESTINATION})
  client.dispatch(order, client.observe())
  current.board = board(frame(selected=_SOURCE, skip_visible=False))
  clock.value += 0.2
  client.advance()
  assert client.active is not None and len(submitted) == 1
  if lasting:
    clock.value += 0.7
    client.advance()
    assert client.active is None and client.ack.status == "failed"
    assert client.ack.reason == "turn_changed_before_destination"
  else:
    current.board = board(frame(selected=_SOURCE))
    for _ in range(4):
      clock.value += 0.2
      client.advance()
    assert len(submitted) == 2 and client.ack.status == "applied"


@pytest.mark.parametrize("outcome", ["unchanged", "advanced", "expired"])
def test_focus_loss_after_source_revalidates_before_destination(runner, outcome):
  client, current, clock, submitted, moved = runner
  order = command(client, "move", {"src": _SOURCE, "dst": _DESTINATION})
  client.dispatch(order, client.observe())
  current.board = board(frame(selected=_SOURCE), source="wgc")
  clock.value += 0.2
  client.advance()
  assert client.active.input_suspended and len(submitted) == 1 and not moved
  current.board = board(frame(selected=_SOURCE, step=21 if outcome == "advanced" else 20))
  clock.value = order.until + 1 if outcome == "expired" else clock.value + 0.2
  client.advance()
  clock.value += 0.2
  client.advance()
  assert len(submitted) == (2 if outcome == "unchanged" else 1)
  assert client.active is None


def test_pass_submits_once_and_report_step_change_blocks_new_click(runner):
  client, current, _, submitted, _ = runner
  order = command(client, "move", {"src": -1, "dst": -1})
  observed = client.observe()
  current.board = board(frame(step=21))
  assert observed.stamp == client.observe().stamp
  client.dispatch(order, observed)
  assert client.ack.status == "stale" and not submitted

  updated = replace(order, id="new")
  client.set_lease(updated.id)
  view = client.observe()
  client.dispatch(updated, view)
  client.dispatch(updated, view)
  assert submitted == [(23, _BOUNDS, (265, 275))]


def test_private_coordinates_are_never_treated_as_command_arguments(runner):
  client, current, _, submitted, _ = runner
  current.board = board(frame(), buttons=(("resign", (1, 4)),))
  order = command(client, "surrender", {"x": 20, "y": 30})
  client.dispatch(order, client.observe())
  assert client.ack.status == "blocked" and not submitted


@pytest.mark.parametrize("kind,point", [("offer-draw", (220, 230)), ("accept-draw", (45, 70))])
def test_draw_action_uses_only_verified_local_control(runner, kind, point):
  client, current, _, submitted, _ = runner
  opening = kind == "offer-draw"
  dialog = None if opening else Dialog(decline=(98, 70), fingerprint=7)
  controls = SimpleNamespace(
    ready=None,
    resign=None,
    resign_confirmation=None,
    draw_offer=point if opening else None,
    draw_accept=None if opening else point,
  )
  buttons = remote._board_buttons(controls, dialog, False)
  assert dict(buttons)["draw-offer" if opening else "draw-accept"] == point
  if not opening:
    assert dict(buttons)["decline"] == (98, 70)
  current.board = board(frame() if opening else None, dialog=dialog, buttons=buttons)
  order = command(client, kind)
  client.dispatch(order, client.observe())
  assert client.ack.status == "applied" and submitted == [(23, _BOUNDS, point)]


def test_accept_draw_cannot_route_an_ordinary_negative_dialog(runner):
  client, current, _, submitted, _ = runner
  dialog = Dialog(decline=(90, 90), fingerprint=4)
  controls = SimpleNamespace(resign_confirmation=None, draw_accept=None)
  buttons = remote._board_buttons(controls, dialog, False)
  assert buttons == (("decline", (90, 90)),)
  current.board = board(dialog=dialog, buttons=buttons)
  client.dispatch(command(client, "accept-draw"), client.observe())
  assert client.ack.status == "blocked" and not submitted


@pytest.mark.parametrize(
  "blocker,modal,exe,selected,allowed",
  [
    (Blocker.RECONNECT, 40, "junqirpg.exe", 23, True),
    (Blocker.TIMEOUT, 40, "junqirpg.exe", 23, False),
    (Blocker.RECONNECT, None, "junqirpg.exe", 23, False),
    (Blocker.RECONNECT, 40, "other.exe", 23, False),
    (Blocker.RECONNECT, 40, "junqirpg.exe", 24, False),
  ],
)
def test_only_current_verified_board_allows_reconnect_lobby_recovery(
  runner, monkeypatch, blocker, modal, exe, selected, allowed
):
  client, _, _, submitted, _ = runner
  applied = []
  monkeypatch.setattr(remote.win, "find_game_window", lambda title, **kwargs: selected)
  monkeypatch.setattr(remote.win, "_window_executable", lambda hwnd: exe)

  def apply(view, decision, *, permitted, activate):
    assert permitted() and activate
    applied.append(decision.action)
    return True

  client.lobby_adapter = SimpleNamespace(apply=apply)
  popup = LobbyTree(11, 17, _BOUNDS, (), modal_open=bool(modal), modal_hwnd=modal)
  observed = LobbySnapshot(
    replace(_LOBBY.observation, blocker=blocker, return_available=True), "提示", tree=popup
  )
  view = replace(client.observe(), lobby=observed)
  client.lobby_action(command(client, "return-room"), view, Action.RETURN_ROOM)
  assert applied == ([Action.RETURN_ROOM] if allowed else [])
  assert client.ack.status == ("applied" if allowed else "blocked")
  assert not submitted


def test_client_validates_rank_and_uses_engineer_specific_rail_mask():
  original = frame()
  reach = remote.position_moves(original.owners, 2)
  engineer_only = next(
    cell for cell in range(len(_POINTS)) if reach[1, _SOURCE, cell] and not reach[0, _SOURCE, cell]
  )
  order = {"src": _SOURCE, "dst": engineer_only}
  assert remote._move_cells(original, order) == (_SOURCE, engineer_only)
  for rank in (remote.Kind.PLATOON, remote.Kind.MINE, remote.Kind.FLAG, -1):
    kinds = list(original.kinds)
    kinds[_SOURCE] = rank
    assert remote._move_cells(replace(original, kinds=tuple(kinds)), order) is None
  owners = list(original.owners)
  owners[_DESTINATION] = 0
  assert (
    remote._move_cells(
      replace(original, owners=tuple(owners)), {"src": _SOURCE, "dst": _DESTINATION}
    )
    is None
  )


def test_explicit_target_change_is_configuration_only(runner):
  client, _, _, submitted, moved = runner
  change = command(client, "target-room", {"room": "华山论剑2"})
  client.dispatch(change, client.observe())
  assert client.ack.status == "applied" and client.config.room_name == "华山论剑2"
  assert not submitted and not moved


def test_formation_cannot_resume_after_lease_loss_following_input(runner, monkeypatch):
  client, current, clock, submitted, _ = runner
  current.board = board(frame(setting_up=True, setup_editable=True, match_started=False))
  monkeypatch.setattr(remote, "visible_layout", lambda frame: (0,) * 25)

  class Formation:
    progress = ("source", 1)
    done = False

    def __init__(self, current_layout, target, now):
      self.target = target

    def advance(self, frame, now, click, move_pointer, pointer_at):
      assert click((10, 10))

  monkeypatch.setattr(remote, "FormationChange", Formation)
  order = command(client, "form", {"layout": [1] * 25}, until=112.0)
  client.dispatch(order, client.observe())
  client.advance()
  assert len(submitted) == 1 and client.active.input_started
  clock.value += 3
  client.advance()
  client.dispatch(order, client.observe())
  assert len(submitted) == 1 and client.ack.status == "failed"


def test_revoke_aborts_an_active_command_before_any_additional_click(runner):
  client, current, clock, submitted, moved = runner
  order = command(client, "move", {"src": _SOURCE, "dst": _DESTINATION})
  client.dispatch(order, client.observe())
  assert len(submitted) == 1
  client.set_lease(None)
  assert client.active is None and client.ack.status == "failed"
  current.board = board(frame(selected=_SOURCE))
  clock.value += 0.5
  client.advance()
  assert len(submitted) == 1 and not moved

  fresh = replace(order, id="next")
  client.dispatch(fresh, client.observe())
  assert client.ack.status == "blocked" and len(submitted) == 1


@pytest.mark.parametrize("lease", [None, "wrong-id", 9, "", "invalid id"])
def test_response_needs_a_valid_matching_lease_for_new_command(lease):
  order = Command("action", "move", "0" * 64, {"src": 60, "dst": 61}, 60.0)
  response = {"status": "running", "command": encode_command(order), "lease": lease}
  with pytest.raises(ValueError):
    remote._response(response)
  with pytest.raises(ValueError):
    remote._response({key: value for key, value in response.items() if key != "lease"})
  assert remote._response({**response, "lease": order.id}) == (order, order.id)
  assert remote._response({"status": "paused", "command": None, "lease": None}) == (None, None)


def test_unreadable_source_takes_only_routes_open_to_every_movable_rank():
  original = frame()
  kinds = list(original.kinds)
  kinds[_SOURCE] = -1
  unreadable = replace(original, kinds=tuple(kinds), reliable=False, board_reliable=True)
  reach = remote.position_moves(original.owners, 2)
  common = next(cell for cell in range(len(_POINTS)) if reach[0, _SOURCE, cell])
  engineer_only = next(
    cell for cell in range(len(_POINTS)) if reach[1, _SOURCE, cell] and not reach[0, _SOURCE, cell]
  )
  assert remote._move_cells(unreadable, {"src": _SOURCE, "dst": common}) == (_SOURCE, common)
  assert remote._move_cells(unreadable, {"src": _SOURCE, "dst": engineer_only}) is None
  assert remote._move_cells(replace(unreadable, board_reliable=False), {"src": _SOURCE, "dst": common}) is None


def test_suspended_move_reclaims_the_board_at_a_bounded_rate(runner, monkeypatch):
  client, current, clock, submitted, moved = runner
  calls = []
  monkeypatch.setattr(remote.win, "_foreground_dialog", lambda hwnd: None)
  monkeypatch.setattr(remote.win, "foreground_report", lambda hwnd: "foreground=[other]")
  monkeypatch.setattr(remote.win, "dismiss_encoding_warning", lambda hwnd: False)
  monkeypatch.setattr(remote.win, "force_foreground", lambda hwnd: calls.append(hwnd) or True)
  monkeypatch.setattr(remote.win, "minimize_onedrive_over_board", lambda hwnd, lobby=False: False)
  client.seat_receipt = True
  current.board = board(frame())
  order = command(client, "move", {"src": _SOURCE, "dst": _DESTINATION})
  client.dispatch(order, client.observe())
  assert client.active and client.active.move and len(submitted) == 1
  current.board = board(frame(), source="wgc")
  for _ in range(4):
    clock.value += 0.12
    client.advance()
  assert client.active.input_suspended and calls == [23]
  clock.value += 0.5
  client.advance()
  assert calls == [23, 23] and len(submitted) == 1
  client.paused = True
  clock.value += 1
  assert client.reclaim_board(23, "test") is False and calls == [23, 23]


def test_selection_frame_hiding_the_source_rank_does_not_abort_the_move(runner):
  client, current, clock, submitted, moved = runner
  current.board = board(frame())
  order = command(client, "move", {"src": _SOURCE, "dst": _DESTINATION})
  client.dispatch(order, client.observe())
  assert client.active and len(submitted) == 1
  kinds = list(frame().kinds)
  kinds[_SOURCE] = -1
  boxed = replace(frame(selected=_SOURCE), kinds=tuple(kinds), reliable=False, board_reliable=True)
  current.board = board(boxed)
  for _ in range(12):
    clock.value += 0.12
    client.observe_move_selection(current.board)
    client.advance()
    if client.active is None:
      break
  assert (client.ack.status, client.ack.reason) == ("applied", "destination_submitted") and len(submitted) == 2


@pytest.mark.parametrize("class_name, dialog", [("tooltips_class32", None), ("#32770", 77)])
def test_game_tooltip_in_front_is_not_a_dialog(monkeypatch, class_name, dialog):
  def get_class(hwnd, buffer, size):
    buffer.value = class_name
    return len(class_name)

  monkeypatch.setattr(remote.win, "_foreground", lambda: 77)
  monkeypatch.setattr(remote.win, "_ancestor", lambda hwnd, flag: hwnd)
  monkeypatch.setattr(remote.win, "_same_process_owners", lambda hwnd: iter([23]))
  monkeypatch.setattr(remote.win, "_get_class", get_class, raising=False)
  assert remote.win._foreground_dialog(23) == dialog


def test_board_is_reclaimed_for_a_move_after_a_reconnect_lost_the_seat_receipt(runner, monkeypatch):
  client, current, clock, submitted, moved = runner
  calls = []
  monkeypatch.setattr(remote.win, "_foreground_dialog", lambda hwnd: None)
  monkeypatch.setattr(remote.win, "foreground_report", lambda hwnd: "foreground=[lobby]")
  monkeypatch.setattr(remote.win, "dismiss_encoding_warning", lambda hwnd: False)
  monkeypatch.setattr(remote.win, "minimize_onedrive_over_board", lambda hwnd, lobby=False: False)
  monkeypatch.setattr(remote.win, "force_foreground", lambda hwnd: calls.append(hwnd) or True)
  client.seat_receipt = None
  clock.value += 5
  assert client.reclaim_board(23, "test") is True and calls == [23]


@pytest.mark.parametrize("class_name, front", [("tooltips_class32", True), ("#32770", False)])
def test_board_stays_foreground_under_its_own_tooltip(monkeypatch, class_name, front):
  def get_class(hwnd, buffer, size):
    buffer.value = class_name
    return len(class_name)

  monkeypatch.setattr(remote.win, "_foreground", lambda: 77)
  monkeypatch.setattr(remote.win, "_ancestor", lambda hwnd, flag: hwnd)
  monkeypatch.setattr(remote.win, "_same_process_owners", lambda hwnd: iter([23]))
  monkeypatch.setattr(remote.win, "_get_class", get_class, raising=False)
  assert remote.win.is_foreground(23) is front


@pytest.mark.parametrize("class_name, allowed", [("tooltips_class32", True), ("#32770", False)])
def test_click_passes_through_the_boards_own_tooltip(monkeypatch, class_name, allowed):
  def get_class(hwnd, buffer, size):
    buffer.value = class_name
    return len(class_name)

  bounds = remote.win.Bounds(0, 0, 100, 100)
  monkeypatch.setattr(remote.win, "client_bounds", lambda hwnd: bounds)
  monkeypatch.setattr(remote.win, "_at_point", lambda point: 77)
  monkeypatch.setattr(remote.win, "_foreground", lambda: 23)
  monkeypatch.setattr(remote.win, "_ancestor", lambda hwnd, flag: hwnd)
  monkeypatch.setattr(remote.win, "_same_process_owners", lambda hwnd: iter([23]))
  monkeypatch.setattr(remote.win, "_get_class", get_class, raising=False)
  assert remote.win._current_client_point(23, bounds, remote.win.w.POINT(10, 10)) is allowed


def test_board_tooltip_holding_the_activation_does_not_block_board_clicks(monkeypatch):
  # VM a, 2026-12-14 23:02: the piece tooltip stayed active and every source click was refused for a minute.
  board, tip, other = 23, 77, 55

  def thread(_, pointer):
    pointer._obj.hwndActive = state["active"]
    return True

  state = {"active": tip}
  monkeypatch.setattr(remote.win, "_get_gui_thread", thread, raising=False)
  monkeypatch.setattr(remote.win, "_ancestor", lambda hwnd, flag: hwnd)
  monkeypatch.setattr(remote.win, "_tooltip", lambda hwnd: hwnd == tip)
  monkeypatch.setattr(remote.win, "_same_process_owners", lambda hwnd: iter([board] if hwnd == tip else []))
  assert remote.win._normal_click_state(board)
  state["active"] = other
  assert not remote.win._normal_click_state(board)


def test_only_the_game_guards_warning_box_is_closed(monkeypatch):
  posted = []
  windows = [
    SimpleNamespace(hwnd=3, class_name="#32770", title="\u7f16\u7801\u68c0\u6d4b\u8b66\u544a"),
    SimpleNamespace(hwnd=4, class_name="GRootViewClass", title="Warning (lobby)"),
    SimpleNamespace(hwnd=5, class_name="#32770", title="Warning (3, 1053, 4227072) [ab]"),
  ]
  monkeypatch.setattr(remote.win, "windows", lambda: windows)
  monkeypatch.setattr(remote.win, "_visible", lambda hwnd: True)
  monkeypatch.setattr(remote.win, "_bind", lambda *a: lambda hwnd, message, *rest: posted.append((hwnd, message)) or 1)
  assert remote.win.dismiss_vm_warning() == 5 and posted == [(5, 0x10)]


@pytest.mark.parametrize("owners, front", [([23], True), ([], False)])
def test_owned_notice_counts_as_front_while_its_owner_holds_the_foreground(monkeypatch, owners, front):
  def get_class(hwnd, buffer, size):
    buffer.value = "GRootViewClass"
    return 14

  monkeypatch.setattr(remote.win, "_foreground", lambda: 23)
  monkeypatch.setattr(remote.win, "_ancestor", lambda hwnd, flag: hwnd)
  monkeypatch.setattr(remote.win, "_same_process_owners", lambda hwnd: iter(owners if hwnd == 77 else []))
  monkeypatch.setattr(remote.win, "_get_class", get_class, raising=False)
  assert remote.win.is_foreground(77) is front
  assert remote.win.is_foreground(23) is True


@pytest.mark.parametrize("owners, found", [([23], True), ([], False)])
def test_notice_over_a_lobby_point_is_addressed_in_its_own_coordinates(monkeypatch, owners, found):
  def get_class(hwnd, buffer, size):
    buffer.value = "GRootViewClass"
    return 14

  lobby, notice = remote.win.Bounds(0, 0, 1366, 728), remote.win.Bounds(475, 245, 415, 237)
  monkeypatch.setattr(remote.win, "_at_point", lambda point: 77)
  monkeypatch.setattr(remote.win, "_ancestor", lambda hwnd, flag: hwnd)
  monkeypatch.setattr(remote.win, "_same_process_owners", lambda hwnd: iter(owners))
  monkeypatch.setattr(remote.win, "_get_class", get_class, raising=False)
  monkeypatch.setattr(remote.win, "client_bounds", lambda hwnd: notice)
  result = remote.win.owned_window_at(23, lobby, (731, 438))
  assert result == ((77, notice, (256, 193)) if found else None)


@pytest.mark.parametrize("notice_closed", [False, True])
def test_reclaim_closes_the_encoding_notice_but_leaves_real_game_dialogs(runner, monkeypatch, notice_closed):
  client, current, clock, submitted, moved = runner
  calls = []
  monkeypatch.setattr(remote.win, "_foreground_dialog", lambda hwnd: 99)
  monkeypatch.setattr(remote.win, "foreground_report", lambda hwnd: "foreground=[dialog]")
  monkeypatch.setattr(remote.win, "dismiss_encoding_warning", lambda hwnd: notice_closed)
  monkeypatch.setattr(remote.win, "minimize_onedrive_over_board", lambda hwnd, lobby=False: calls.append("cover") or True)
  monkeypatch.setattr(remote.win, "force_foreground", lambda hwnd: calls.append(hwnd) or True)
  client.seat_receipt = True
  clock.value += 5
  assert client.reclaim_board(23, "test") is notice_closed
  assert calls == (["cover", 23] if notice_closed else [])


@pytest.mark.parametrize("case", ["reported_lit", "reported_dark", "other_piece_moved"])
def test_retried_move_tolerates_its_own_blinking_source(runner, case):
  client, current, clock, submitted, moved = runner
  lit = frame(selected=_SOURCE)
  owners, kinds = list(lit.owners), list(lit.kinds)
  owners[_SOURCE] = kinds[_SOURCE] = -1
  dark = replace(lit, owners=tuple(owners), kinds=tuple(kinds), selected=None)
  reported_frame, first = (lit, dark) if case != "reported_dark" else (dark, lit)
  current.board = board(reported_frame)
  reported = client.observe()
  order = command(client, "move", {"src": _SOURCE, "dst": _DESTINATION})
  later = lit
  if case == "other_piece_moved":
    owners, kinds = list(lit.owners), list(lit.kinds)
    owners[90], kinds[90] = 1, -1
    first = later = replace(lit, owners=tuple(owners), kinds=tuple(kinds))
  frames = iter([first, first, later])
  plain = client.observe

  def observe(**_):
    current.board = board(next(frames, later))
    return plain()

  client.observe = observe
  client.dispatch(order, reported)
  if case == "other_piece_moved":
    assert client.active is None and not submitted
    assert (client.ack.status, client.ack.reason) == ("stale", "scene_changed")
  else:
    assert client.active and client.active.move and len(submitted) == 1


def test_lobby_cover_is_cleared_at_a_bounded_rate_and_never_while_paused(runner, monkeypatch):
  client, current, clock, submitted, moved = runner
  calls = []
  windows = [SimpleNamespace(hwnd=5, class_name="Chrome_WidgetWin_1"), SimpleNamespace(hwnd=7, class_name="GRootViewClass")]
  monkeypatch.setattr(remote.win, "windows", lambda: windows)
  monkeypatch.setattr(
    remote.win, "minimize_onedrive_over_board", lambda hwnd, lobby=False: calls.append((hwnd, lobby)) or True
  )
  closed = []
  monkeypatch.setattr(remote.win, "dismiss_vm_warning", lambda: closed.append(1) and None)
  clock.value += 5
  assert client.clear_lobby_cover() is True and calls == [(7, True)] and closed == [1]
  clock.value += 1
  assert client.clear_lobby_cover() is False and calls == [(7, True)]
  clock.value += 1.5
  client.paused = True
  assert client.clear_lobby_cover() is False and calls == [(7, True)]
  client.paused = False
  assert client.clear_lobby_cover() is True and calls == [(7, True)] * 2


def test_source_boxed_before_aiming_is_still_selected_when_the_box_blinks_off(runner):
  client, current, clock, submitted, moved = runner
  initial = frame()
  current.board = board(initial)
  order = command(client, "move", {"src": _SOURCE, "dst": _DESTINATION})
  client.dispatch(order, client.observe())
  assert len(submitted) == 1
  current.board = board(replace(initial, selected=_SOURCE))
  clock.value += 0.2
  client.advance()
  assert moved and len(submitted) == 1 and client.active is not None
  current.board = board(initial)
  clock.value += 0.2
  client.advance()
  assert len(submitted) == 2 and client.active is None
  assert (client.ack.status, client.ack.reason) == ("applied", "destination_submitted")


@pytest.mark.parametrize("unreadable_bystander", [False, True])
def test_old_hover_during_source_click_waits_for_actual_selection(runner, unreadable_bystander):
  client, current, clock, submitted, moved = runner
  initial = frame()
  if unreadable_bystander:
    owners = list(initial.owners)
    owners[90] = 2
    initial = replace(initial, owners=tuple(owners), board_reliable=True, reliable=False)
    assert remote._move_cells(replace(initial, board_reliable=False),
                              {"src": _SOURCE, "dst": _DESTINATION}) is None
    assert remote._move_cells(initial, {"src": 90, "dst": _DESTINATION}) is None
  current.board = board(initial)
  order = command(client, "move", {"src": _SOURCE, "dst": _DESTINATION})
  client.dispatch(order, client.observe())
  current.board = board(replace(initial, selected=(_SOURCE + 1) % 129))
  clock.value += 0.2
  client.advance()
  clock.value += 0.2
  client.advance()
  assert moved and len(submitted) == 1 and client.active is not None
  current.board = board(replace(initial, selected=_SOURCE))
  clock.value += 0.2
  client.advance()
  assert len(submitted) == 2 and client.ack.reason == "destination_submitted"


@pytest.mark.parametrize("sides,allowed", [((101, None), False), ((101, 101), False), ((101, 102), True)])
def test_ready_requires_four_distinct_verified_accounts(runner, monkeypatch, sides, allowed):
  client, current, _, submitted, _ = runner
  current.board = board(frame(setting_up=True, match_started=False), buttons=(("ready", (25, 28)),))
  client.seated_window = (23, 42)
  monkeypatch.setattr(client, "board_partner", lambda *args: client.config.peer_id)
  accounts = iter(sides)
  monkeypatch.setattr(client, "board_account", lambda *args: next(accounts))
  order = command(client, "ready")
  client.dispatch(order, client.observe())
  assert bool(submitted) == allowed
  assert client.ack.status == ("applied" if allowed else "blocked")


def test_the_square_under_the_right_players_icon_is_clicked_left_of_its_centre():
  # VM b, 2026-12-15 01:55-03:54: five moves onto square 59 opened the browser instead of moving.
  from types import SimpleNamespace

  from deepjunqi_qq import remote_client as remote

  points = {54: (728, 437), 59: (767, 437)}
  frame = SimpleNamespace(points=points)
  bounds = SimpleNamespace(width=932, height=699)

  assert remote._cell_point(frame, 59, bounds) == (758, 437)
  assert remote._cell_point(frame, 54, bounds) == (728, 437)
  assert remote._cell_point(frame, 59, SimpleNamespace(width=868, height=651))[0] == 767 - 8
