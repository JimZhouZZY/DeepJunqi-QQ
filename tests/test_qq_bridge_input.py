"""Live QQ input behavior with simulated windows and mouse submissions."""

import json
from dataclasses import replace
from io import StringIO
from types import SimpleNamespace

import pytest
from junqi import CELLS, PASS_ACTION, Outcome, action_id, decode_action, judge

from deepjunqi_qq import __main__ as bridge
from deepjunqi_qq import dialog, overlay, window_capture, windows
from deepjunqi_qq.formation import plan_swaps
from deepjunqi_qq.frame_journal import FrameJournal
from deepjunqi_qq.inference import Analysis, Suggestion
from deepjunqi_qq.tracker import BOARD, Tracker
from deepjunqi_qq.vision import Frame


@pytest.fixture(autouse=True)
def mock_pointer(monkeypatch):
  monkeypatch.setattr(windows, "move_client_pointer", lambda *args: True)
  monkeypatch.setattr(windows, "pointer_at_client_point", lambda *args: True)


@pytest.mark.parametrize(
  "case",
  (
    "selection_kept",
    "selection_cleared",
    "turn_changed",
    "white_border",
    "already_selected",
    "hover_then_selected",
    "hover_without_selection",
    "wrong_border",
    "brief_blink",
  ),
)
def test_focus_loss_after_source_click_preserves_observation(monkeypatch, case):
  viewer = 2
  layout = judge.random_layouts(seed=29)[viewer].tolist()
  reference = judge.reported_game(layout, viewer, viewer, direction=-1, allow_pass=True)
  points = tuple(map(tuple, BOARD["coordinates"]))

  def observation():
    cells = judge.observe_for(reference, viewer, history_limit=0)["cells"]
    return Frame(
      reference.ply,
      tuple(map(int, cells[:, 1])),
      tuple(map(int, cells[:, 2])),
      reference.turn == viewer,
      reference.turn,
      (),
      (),
      points,
      (25, 25),
      True,
      match_started=True,
    )

  initial = observation()
  src, dst = next(
    (src, dst)
    for act in judge.reported_actions(reference)
    if act < CELLS * CELLS
    for src, dst in [decode_action(act)]
    if initial.owners[dst] < 0
  )
  if case == "turn_changed":
    judge.report_pass(reference, 0)
  else:
    judge.report_step(reference, action_id(src, dst), Outcome.QUIET, [-1] * 4, False, 0)
  advanced = observation()
  owners, kinds = list(initial.owners), list(initial.kinds)
  owners[src] = kinds[src] = -1
  blinking = replace(initial, owners=tuple(owners), kinds=tuple(kinds))
  outlined = replace(initial, selected=src)
  other_src = next(i for i, owner in enumerate(initial.owners) if owner == viewer and i != src)
  wrong_outline = replace(initial, selected=other_src)

  tracker = Tracker(64, -1, strict_history=True)
  model_src, model_dst = map(int, tracker.to_canonical[[src, dst]])
  analysis = Analysis(
    (Suggestion(action_id(model_src, model_dst), model_src, model_dst, 1, 0),), None, None
  )
  bounds = windows.Bounds(100, 100, 50, 50)
  cycle = -1
  last_desktop_cycle = -1
  clicks = []
  pointer = None
  probes = []

  def is_foreground(hwnd):
    return not 2 <= cycle <= 4

  def capture(hwnd):
    if points[dst] in clicks or case == "turn_changed" and cycle >= 3:
      frame = advanced
    elif case == "already_selected":
      frame = outlined
    elif not clicks:
      frame = initial
    elif case == "white_border":
      frame = outlined
    elif case in {"hover_then_selected", "hover_without_selection"}:
      confirmed = case == "hover_then_selected" and clicks.count(points[src]) > 1
      frame = outlined if confirmed or pointer == points[src] else initial
    elif case == "wrong_border":
      frame = wrong_outline
    elif case != "selection_cleared" or len(clicks) > 1:
      frame = blinking
    else:
      frame = initial
    return windows.Capture(bounds, frame)

  def capture_desktop(hwnd):
    nonlocal last_desktop_cycle
    shot = capture(hwnd)
    if case == "brief_blink" and last_desktop_cycle == cycle and shot.rgb is blinking:
      return windows.Capture(bounds, initial)
    last_desktop_cycle = cycle
    return shot

  def click(hwnd, actual_bounds, point):
    nonlocal pointer
    assert is_foreground(hwnd) and actual_bounds == bounds
    assert not tracker.history_interrupted
    pointer = point
    clicks.append(point)
    return windows.ClickResult.QUEUED

  def move_pointer(hwnd, actual_bounds, point):
    nonlocal pointer
    assert is_foreground(hwnd) and actual_bounds == bounds and point == points[dst]
    pointer = point
    probes.append(point)
    return True

  class FakeOverlay:
    def update(self):
      nonlocal cycle
      cycle += 1

    def standby(self, *args, **kwargs):
      pass

    def draw(self, *args, **kwargs):
      pass

    def close(self):
      pass

  monkeypatch.setattr(overlay, "Overlay", FakeOverlay)
  monkeypatch.setattr(
    window_capture,
    "WindowCapture",
    lambda: SimpleNamespace(
      last_error=None,
      capture=(lambda _: None) if case == "brief_blink" else capture,
      close=lambda: None,
    ),
  )
  monkeypatch.setattr(windows, "capture", capture_desktop)
  monkeypatch.setattr(windows, "capture_with_owned_dialog", lambda hwnd: None)
  monkeypatch.setattr(windows, "client_bounds", lambda hwnd: bounds)
  monkeypatch.setattr(windows, "find_game_window", lambda title: 42)
  monkeypatch.setattr(windows, "input_allowed", lambda hwnd: True)
  monkeypatch.setattr(windows, "is_foreground", is_foreground)
  monkeypatch.setattr(windows, "submit_client_click", click)
  if case in {"hover_then_selected", "hover_without_selection"}:
    monkeypatch.setattr(windows, "move_client_pointer", move_pointer)
    monkeypatch.setattr(
      windows, "pointer_at_client_point", lambda hwnd, bounds, point: pointer == point
    )
  monkeypatch.setattr(
    windows, "Hotkeys", lambda: SimpleNamespace(poll=lambda: ("quit",) if cycle >= 20 else ())
  )
  monkeypatch.setattr(
    bridge, "time", SimpleNamespace(monotonic=lambda: (cycle + 1) * 0.22, sleep=lambda _: None)
  )
  monkeypatch.setattr(bridge, "get_analysis", lambda *args, **kwargs: analysis)
  args = SimpleNamespace(
    spectate=False,
    spectator_model=False,
    panel=False,
    require_opening=True,
    auto=True,
    title=None,
    top=1,
    interval=0.11,
  )
  assert (
    bridge.live(args, SimpleNamespace(read=lambda rgb, **kwargs: rgb), tracker, None, None) == 0
  )

  expected = [] if case == "already_selected" else [points[src]]
  if case in {
    "selection_cleared",
    "wrong_border",
    "hover_then_selected",
    "hover_without_selection",
  }:
    expected.append(points[src])
  if case not in {"turn_changed", "wrong_border", "hover_without_selection"}:
    expected.append(points[dst])
  assert clicks == expected
  if case in {"hover_then_selected", "hover_without_selection"}:
    assert probes == [points[dst], points[dst]]
  assert tracker.ply == (0 if case in {"wrong_border", "hover_without_selection"} else 1)
  assert tracker.history_complete and not tracker.history_interrupted
  if tracker.events:
    assert tracker.events[-1].passed == (case == "turn_changed")


@pytest.mark.parametrize(
  "case",
  (
    "foreground",
    "owned",
    "changed_label",
    "spectator",
    "suggestions",
    "notice_first",
    "next_request",
    "save_replay",
  ),
)
def test_auto_declines_only_the_revalidated_reply(monkeypatch, case):
  tracker = Tracker(64, -1, strict_history=True)
  layout = judge.random_layouts(seed=29)[2].tolist()
  game = judge.reported_game(layout, 2, 1, direction=-1, allow_pass=True)
  cells = judge.observe_for(game, 2, history_limit=0)["cells"]
  board = Frame(
    0,
    tuple(map(int, cells[:, 1])),
    tuple(map(int, cells[:, 2])),
    False,
    1,
    (),
    (),
    tuple(map(tuple, BOARD["coordinates"])),
    (25, 25),
    True,
    match_started=True,
  )
  bounds = windows.Bounds(100, 100, 80, 80)
  popup_bounds = windows.Bounds(120, 125, 40, 40)
  button = (35, 40)
  ticks = -1
  clicks = []
  journal = StringIO()

  def modal_pixels():
    if ticks < 2 or ticks >= 6:
      return board
    if case == "save_replay":
      return "notice" if ticks < 4 else "score"
    if case == "next_request" and ticks >= 4:
      return "other_choice"
    return "notice" if case == "notice_first" and ticks < 4 else "choice"

  def capture(hwnd):
    pixels = "notice" if case == "changed_label" and 2 <= ticks < 6 else modal_pixels()
    return windows.Capture(bounds, pixels)

  def capture_owned(hwnd):
    return (windows.Capture(bounds, "choice"), 43) if case == "owned" and 2 <= ticks < 6 else None

  def click(hwnd, actual_bounds, point):
    clicks.append((hwnd, actual_bounds, point))
    return windows.ClickResult.QUEUED

  class FakeOverlay:
    def update(self):
      nonlocal ticks
      ticks += 1

    def standby(self, *args, **kwargs):
      pass

    def draw(self, *args, **kwargs):
      pass

    def close(self):
      pass

  monkeypatch.setattr(overlay, "Overlay", FakeOverlay)
  monkeypatch.setattr(
    window_capture,
    "WindowCapture",
    lambda: SimpleNamespace(
      last_error=None,
      capture=lambda hwnd: windows.Capture(bounds, board if case == "owned" else modal_pixels()),
      close=lambda: None,
    ),
  )
  monkeypatch.setattr(
    dialog,
    "read_dialog",
    lambda pixels: (
      {
        "choice": dialog.Dialog(decline=button, fingerprint=1),
        "other_choice": dialog.Dialog(decline=button, fingerprint=2),
        "notice": dialog.Dialog(acknowledgment=button, fingerprint=3),
        "score": dialog.Dialog(),
      }.get(pixels)
      if isinstance(pixels, str)
      else None
    ),
  )
  monkeypatch.setattr(windows, "capture", capture)
  monkeypatch.setattr(windows, "capture_with_owned_dialog", capture_owned)
  monkeypatch.setattr(windows, "dialog_target", lambda *args: (43, popup_bounds, (15, 15)))
  monkeypatch.setattr(windows, "client_bounds", lambda hwnd: bounds)
  monkeypatch.setattr(windows, "find_game_window", lambda title: 42)
  monkeypatch.setattr(windows, "input_allowed", lambda hwnd: True)
  monkeypatch.setattr(
    windows, "is_foreground", lambda hwnd: not (case == "owned" and 2 <= ticks < 6)
  )
  monkeypatch.setattr(windows, "submit_client_click", click)
  monkeypatch.setattr(
    windows, "Hotkeys", lambda: SimpleNamespace(poll=lambda: ("quit",) if ticks >= 8 else ())
  )
  monkeypatch.setattr(
    bridge, "time", SimpleNamespace(monotonic=lambda: (ticks + 1) * 0.22, sleep=lambda _: None)
  )
  monkeypatch.setattr(bridge, "get_analysis", lambda *args, **kwargs: None)
  args = SimpleNamespace(
    spectate=case == "spectator",
    spectator_model=False,
    panel=False,
    require_opening=True,
    auto=case != "suggestions",
    title=None,
    top=1,
    interval=0.11,
  )
  assert (
    bridge.live(
      args,
      SimpleNamespace(read=lambda rgb, **kwargs: rgb),
      tracker,
      None,
      None,
      frame_journal=FrameJournal(journal),
    )
    == 0
  )

  rows = [json.loads(line) for line in journal.getvalue().splitlines()]
  submitted = [row for row in rows if row["dialog_input"]]
  if case == "owned":
    assert clicks == [(43, popup_bounds, (15, 15))]
    assert submitted[0]["dialog_input"] == "decline" and submitted[0]["frame"] is not None
  elif case in {"foreground", "notice_first", "next_request", "save_replay"}:
    expected = {
      "foreground": ["decline"],
      "notice_first": ["acknowledge", "decline"],
      "next_request": ["decline", "decline"],
      "save_replay": ["acknowledge"],
    }[case]
    assert clicks == [(42, bounds, button)] * len(expected)
    assert [row["dialog_input"] for row in submitted] == expected
  else:
    assert clicks == submitted == []


def _mock_live_window(monkeypatch, bounds, *, capture, click, update, now, hotkeys):
  class FakeOverlay:
    hwnd = 20

    def update(self):
      update()

    def standby(self, *args, **kwargs):
      pass

    def draw(self, *args, **kwargs):
      pass

    def close(self):
      pass

  monkeypatch.setattr(overlay, "Overlay", FakeOverlay)
  monkeypatch.setattr(
    window_capture,
    "WindowCapture",
    lambda: SimpleNamespace(last_error=None, capture=capture, close=lambda: None),
  )
  monkeypatch.setattr(windows, "capture", capture)
  monkeypatch.setattr(windows, "capture_with_owned_dialog", lambda hwnd: None)
  monkeypatch.setattr(windows, "client_bounds", lambda hwnd: bounds)
  monkeypatch.setattr(windows, "find_game_window", lambda title: 42)
  monkeypatch.setattr(windows, "input_allowed", lambda hwnd: True)
  monkeypatch.setattr(windows, "is_foreground", lambda hwnd: True)
  monkeypatch.setattr(windows, "submit_client_click", click)
  monkeypatch.setattr(windows, "Hotkeys", lambda: SimpleNamespace(poll=hotkeys))
  monkeypatch.setattr(bridge, "time", SimpleNamespace(monotonic=now, sleep=lambda _: None))


@pytest.mark.parametrize(
  "case",
  (
    "editable",
    "locked",
    "starts_mid_swap",
    "blinking_source",
    "ignored_source",
    "cancel",
    "pointer_moved",
  ),
)
def test_one_click_training_formation_uses_only_editable_own_cells(monkeypatch, tmp_path, case):
  from junqi import deployment_mask

  viewer = 2
  cells = tuple(map(int, BOARD["deployment_cells"][viewer]))
  slot = {cell: index for index, cell in enumerate(cells)}
  original = tuple(map(int, judge.random_layouts(seed=29)[viewer]))
  target = tuple(map(int, judge.random_layouts(seed=42)[viewer]))
  expected = [cell for pair in plan_swaps(original, target, seat=viewer) for cell in pair]
  arrangement = list(original)
  training = tmp_path / "train.json"
  training.touch()
  points = tuple(map(tuple, BOARD["coordinates"]))
  point_to_cell = {points[cell]: cell for cell in cells}
  owners = [-1] * CELLS
  for cell in cells:
    owners[cell] = viewer
  bounds = windows.Bounds(10, 10, 100, 100)
  tick = -1
  clicked = []
  clicked_at = []
  aimed = []
  panels = []
  selected = None
  pointer = None
  selected_probes = 0
  dark_frames = 0

  def capture(hwnd):
    nonlocal selected_probes, dark_frames
    ranks = [-1] * CELLS
    for cell, kind in zip(cells, arrangement):
      ranks[cell] = kind
    started = case == "starts_mid_swap" and tick >= 5
    displayed_owners = list(owners)
    # QQ frames the piece under the pointer in white as well as the selected one.
    displayed_selection = selected if selected is not None else point_to_cell.get(pointer)
    if case == "blinking_source" and selected is not None:
      # 先看到完整盘面的采集也可能总在下一次前台复核时碰到闪烁暗相。
      selected_probes += 1
      if selected_probes % 2 == 0:
        displayed_owners[selected] = ranks[selected] = -1
        displayed_selection = None
        dark_frames += 1
    return windows.Capture(
      bounds,
      Frame(
        0 if started else None,
        tuple(displayed_owners),
        tuple(ranks),
        False,
        None,
        (),
        (),
        points,
        (25, 25),
        True,
        spectating=not started,
        setting_up=not started,
        match_started=started,
        selected=displayed_selection,
        setup_editable=not started and case != "locked",
      ),
    )

  def click(hwnd, actual_bounds, point):
    nonlocal pointer, selected, selected_probes
    assert hwnd == 42 and actual_bounds == bounds and case != "locked"
    assert case != "starts_mid_swap" or tick < 5
    cell = point_to_cell[point]
    clicked.append(cell)
    clicked_at.append((tick + 1) * 0.15)
    pointer = point
    if case == "ignored_source" and len(clicked) == 1:
      return windows.ClickResult.QUEUED
    if selected is None:
      selected = cell
      selected_probes = 0
    else:
      i, j = slot[selected], slot[cell]
      arrangement[i], arrangement[j] = arrangement[j], arrangement[i]
      deployment_mask(viewer, arrangement)
      selected = None
    return windows.ClickResult.QUEUED

  def aim(hwnd, actual_bounds, point):
    nonlocal pointer
    assert hwnd == 42 and actual_bounds == bounds and point in point_to_cell
    pointer = point
    aimed.append(point_to_cell[point])
    return True

  def update():
    nonlocal tick, pointer
    tick += 1
    if case == "pointer_moved" and len(aimed) >= 2:
      pointer = (-1, -1)

  _mock_live_window(
    monkeypatch,
    bounds,
    capture=capture,
    click=click,
    update=update,
    now=lambda: (tick + 1) * 0.15,
    hotkeys=lambda: ("quit",) if tick >= 100 else (),
  )

  def panel_events():
    if tick == 2:
      return ("formation",)
    if case == "cancel" and tick == 5:
      return ("formation_cancel",)
    return ()

  controls = SimpleNamespace(
    hwnd=None,
    poll=panel_events,
    update=lambda **state: panels.append(state),
    beside_board_in_foreground=lambda bounds: False,
  )
  monkeypatch.setattr(overlay.Overlay, "open_controls", lambda self, mode: controls, raising=False)
  monkeypatch.setattr(windows, "activate_window", lambda hwnd: True)
  monkeypatch.setattr(windows, "move_client_pointer", aim)
  monkeypatch.setattr(
    windows, "pointer_at_client_point", lambda hwnd, bounds, point: pointer == point
  )
  monkeypatch.setattr(bridge, "load_training_layouts", lambda path: [original, target])
  args = SimpleNamespace(
    spectate=False,
    spectator_model=False,
    panel=True,
    require_opening=True,
    auto=False,
    title=None,
    top=1,
    interval=0.11,
    training_layouts=training,
  )
  tracker = Tracker(64, -1, strict_history=True)
  assert bridge.live(args, SimpleNamespace(read=lambda rgb, **kw: rgb), tracker, None, None) == 0
  if case in {"editable", "blinking_source", "ignored_source"}:
    expected_clicks = expected[:1] + expected if case == "ignored_source" else expected
    assert clicked == expected_clicks and tuple(arrangement) == target
    assert any(s["forming"] for s in panels)
    assert "训练阵型已核对" in panels[-1]["detail"]
    if case == "blinking_source":
      assert dark_frames > 0
    if case == "ignored_source":
      assert clicked_at[1] - clicked_at[0] >= 1.0
  else:
    assert clicked == (expected[:1] if case != "locked" else [])
    assert tuple(arrangement) == original
    assert not panels[-1]["forming"]
    if case == "pointer_moved":
      assert aimed == expected[:2]
      assert "鼠标已移开" in panels[-1]["detail"]


@pytest.mark.parametrize("scene", ("editable", "locked", "in_play", "blocked", "unavailable"))
def test_training_formation_requests_foreground_when_background_has_no_frame(
  monkeypatch, tmp_path, scene
):
  cells = tuple(map(int, BOARD["deployment_cells"][2]))
  slots = {cell: index for index, cell in enumerate(cells)}
  original = tuple(map(int, judge.random_layouts(seed=29)[2]))
  other = tuple(map(int, judge.random_layouts(seed=42)[2]))
  source, destination = plan_swaps(original, other)[0]
  arrangement = list(original)
  expected = list(original)
  first, second = slots[source], slots[destination]
  expected[first], expected[second] = expected[second], expected[first]
  training = tmp_path / "train.json"
  training.touch()
  points = tuple(map(tuple, BOARD["coordinates"]))
  point_cell = {points[cell]: cell for cell in cells}
  owners = tuple(2 if cell in slots else -1 for cell in range(CELLS))
  bounds = windows.Bounds(10, 10, 100, 100)
  tick = -1
  foreground = False
  selected = pointer = None
  panels, activations, captures, clicks, aims = [], [], [], [], []

  def capture(hwnd):
    assert hwnd == 42 and foreground
    captures.append(tick)
    if scene == "unavailable":
      return None
    in_play = scene == "in_play"
    kinds = tuple(arrangement[slots[cell]] if cell in slots else -1 for cell in range(CELLS))
    return windows.Capture(
      bounds,
      Frame(
        3 if in_play else None,
        owners,
        kinds,
        False,
        1 if in_play else None,
        (),
        (),
        points,
        (25, 25),
        True,
        setting_up=not in_play,
        match_started=in_play,
        selected=selected,
        setup_editable=scene == "editable",
      ),
    )

  def activate(hwnd):
    nonlocal foreground
    assert hwnd == 42
    activations.append(tick)
    foreground = True
    return True

  def click(hwnd, actual_bounds, point):
    nonlocal selected
    assert hwnd == 42 and actual_bounds == bounds and foreground and scene == "editable"
    cell = point_cell[point]
    clicks.append(cell)
    if selected is None:
      selected = cell
    else:
      first, second = slots[selected], slots[cell]
      arrangement[first], arrangement[second] = arrangement[second], arrangement[first]
      selected = None
    return windows.ClickResult.QUEUED

  def aim(hwnd, actual_bounds, point):
    nonlocal pointer
    assert hwnd == 42 and actual_bounds == bounds and foreground and scene == "editable"
    aims.append(point_cell[point])
    pointer = point
    return True

  def update():
    nonlocal tick
    tick += 1

  _mock_live_window(
    monkeypatch,
    bounds,
    capture=capture,
    click=click,
    update=update,
    now=lambda: tick * 0.15,
    hotkeys=lambda: ("quit",) if tick >= 24 else (),
  )
  monkeypatch.setattr(
    window_capture,
    "WindowCapture",
    lambda: SimpleNamespace(last_error=None, capture=lambda hwnd: None, close=lambda: None),
  )
  monkeypatch.setattr(windows, "activate_window", activate)
  monkeypatch.setattr(windows, "input_allowed", lambda hwnd: scene != "blocked")
  monkeypatch.setattr(windows, "is_foreground", lambda hwnd: foreground)
  monkeypatch.setattr(windows, "move_client_pointer", aim)
  monkeypatch.setattr(
    windows, "pointer_at_client_point", lambda hwnd, bounds, point: pointer == point
  )

  def panel_events():
    # 被禁用的按钮不会发事件。仍模拟权限变化前已排队的旧请求，核对运行循环的权限门槛。
    if tick == 2 and (panels[-1]["can_form"] or scene == "blocked"):
      return ("formation",)
    return ()

  controls = SimpleNamespace(
    hwnd=None,
    poll=panel_events,
    update=lambda **state: panels.append(state),
    beside_board_in_foreground=lambda bounds: False,
  )
  monkeypatch.setattr(overlay.Overlay, "open_controls", lambda self, mode: controls, raising=False)
  monkeypatch.setattr(bridge, "load_training_layouts", lambda path: [original, tuple(expected)])
  args = SimpleNamespace(
    spectate=False,
    spectator_model=False,
    panel=True,
    require_opening=True,
    auto=False,
    title=None,
    top=1,
    interval=0.11,
    training_layouts=training,
  )
  tracker = Tracker(64, -1, strict_history=True)
  assert bridge.live(args, SimpleNamespace(read=lambda rgb, **kw: rgb), tracker, None, None) == 0
  assert panels[1]["connected"] and panels[1]["can_form"] == (scene != "blocked")
  assert not panels[-1]["forming"]
  if scene == "blocked":
    assert activations == captures == []
  else:
    assert activations == [2] and captures and captures[0] >= activations[0]
  if scene == "editable":
    assert clicks == [source, destination] and aims == [source, destination]
    assert arrangement == expected
  else:
    assert clicks == aims == [] and tuple(arrangement) == original
    if scene in {"locked", "in_play"}:
      assert not panels[-1]["can_form"]
    if scene == "in_play":
      assert any("QQ 已开局" in state["detail"] for state in panels)


@pytest.mark.parametrize(
  "case",
  (
    "blocked_source",
    "unconfirmed_move",
    "unconfirmed_move_timer",
    "queued_pass",
    "partial_pass",
    "stale_previous_destination",
    "landed_unreadable_behind_panel",
  ),
)
def test_auto_input_retries_only_with_same_turn_evidence(monkeypatch, case):
  viewer = 2
  is_pass = case.endswith("_pass")
  stale_border = case == "stale_previous_destination"
  unreadable_landing = case == "landed_unreadable_behind_panel"
  confirm_first_move = case == "blocked_source" or stale_border or unreadable_landing
  layout = judge.random_layouts(seed=29)[viewer].tolist()
  reference = judge.reported_game(layout, viewer, viewer, direction=-1, allow_pass=True)
  tracker = Tracker(64, -1, strict_history=True)
  points = tuple(map(tuple, BOARD["coordinates"]))
  skip = (25, 25)
  bounds = windows.Bounds(100, 100, 50, 50)
  tick = -1
  advance_tick = None if confirm_first_move else 44
  clicks = []

  def observation():
    cells = judge.observe_for(reference, viewer, history_limit=0)["cells"]
    return Frame(
      reference.ply,
      tuple(map(int, cells[:, 1])),
      tuple(map(int, cells[:, 2])),
      reference.turn == viewer,
      reference.turn,
      (),
      (),
      points,
      skip,
      True,
      match_started=True,
    )

  def quiet_move(frame, excluded=()):
    return next(
      (src, dst)
      for action in judge.reported_actions(reference)
      if action < CELLS * CELLS
      for src, dst in [decode_action(action)]
      if frame.owners[dst] < 0 and src not in excluded and dst not in excluded
    )

  def policy(move):
    if move == (-1, -1):
      return Analysis((Suggestion(PASS_ACTION, None, None, 1, 0),), None, 1)
    src, dst = map(int, tracker.to_canonical[list(move)])
    return Analysis((Suggestion(action_id(src, dst), src, dst, 1, 0),), None, None)

  initial = observation()
  first = (-1, -1) if is_pass else quiet_move(initial)
  if is_pass:
    judge.report_pass(reference, 0)
  else:
    judge.report_step(reference, action_id(*first), Outcome.QUIET, [-1] * 4, False, 0)
  following = [observation()]
  for _ in range(3):
    judge.report_pass(reference, 0)
    following.append(observation())
  if stale_border:
    second = first[1], first[0]
    assert action_id(*second) in judge.reported_actions(reference)
  else:
    second = (-1, -1) if is_pass else quiet_move(following[-1], excluded=first)
  choices = policy(first), policy(second)

  def later_turn():
    return advance_tick is not None and tick >= advance_tick + 9

  def foreground(hwnd):
    return not (
      unreadable_landing and advance_tick is not None and advance_tick <= tick < advance_tick + 6
    )

  def capture(hwnd):
    if advance_tick is not None and tick >= advance_tick:
      frame = following[min((tick - advance_tick) // 3, 3)]
      if unreadable_landing:
        kinds = list(frame.kinds)
        kinds[first[1]] = -1
        frame = replace(frame, reliable=False, board_reliable=True, kinds=tuple(kinds))
    else:
      frame = initial
    if not is_pass and frame.my_turn:
      src = second[0] if later_turn() else first[0]
      previously_outlined = stale_border and later_turn()
      if previously_outlined or any(
        point == points[src] and result is not windows.ClickResult.BLOCKED
        for _, point, result in clicks
      ):
        frame = replace(frame, selected=src)
    if case == "unconfirmed_move_timer":
      submitted = next((when for when, point, _ in clicks if point == points[first[1]]), None)
      if submitted is not None and 12 <= tick - submitted < 16:
        frame = replace(frame, my_turn=False, turn=None)
    return windows.Capture(bounds, frame)

  def click(hwnd, actual_bounds, point):
    nonlocal advance_tick
    assert hwnd == 42 and actual_bounds == bounds and foreground(hwnd) and capture(hwnd).rgb.my_turn
    if case == "blocked_source" and not clicks:
      result = windows.ClickResult.BLOCKED
    elif case == "partial_pass" and not clicks:
      result = windows.ClickResult.PARTIAL
    else:
      result = windows.ClickResult.QUEUED
    clicks.append((tick, point, result))
    if confirm_first_move and point == points[first[1]] and advance_tick is None:
      advance_tick = tick + 1
    return result

  def update():
    nonlocal tick
    tick += 1

  def hotkeys():
    end_tick = 20 if advance_tick is None else advance_tick + 18
    return ("quit",) if tick >= end_tick else ()

  _mock_live_window(
    monkeypatch,
    bounds,
    capture=capture,
    click=click,
    update=update,
    now=lambda: (tick + 1) * 0.25,
    hotkeys=hotkeys,
  )
  if unreadable_landing:

    def capture_behind_panel(hwnd, panel_hwnd, *, overlay_hwnd):
      assert (hwnd, panel_hwnd, overlay_hwnd) == (42, 51, 20) and not foreground(hwnd)
      return capture(hwnd)

    controls = SimpleNamespace(
      hwnd=51,
      poll=lambda: (),
      update=lambda **state: None,
      beside_board_in_foreground=lambda bounds: True,
    )
    monkeypatch.setattr(
      overlay.Overlay, "open_controls", lambda self, mode: controls, raising=False
    )
    monkeypatch.setattr(windows, "is_foreground", foreground)
    monkeypatch.setattr(windows, "capture_behind_panel", capture_behind_panel)
    monkeypatch.setattr(
      window_capture,
      "WindowCapture",
      lambda: SimpleNamespace(last_error=None, capture=lambda hwnd: None, close=lambda: None),
    )
  monkeypatch.setattr(
    bridge,
    "get_analysis",
    lambda *args, **kwargs: choices[tracker.ply > 0] if tracker.turn == viewer else None,
  )
  args = SimpleNamespace(
    spectate=False,
    spectator_model=False,
    panel=unreadable_landing,
    require_opening=True,
    auto=True,
    title=None,
    top=1,
    interval=0.11,
  )
  stream = StringIO()
  assert (
    bridge.live(
      args,
      SimpleNamespace(read=lambda rgb, **kwargs: rgb),
      tracker,
      None,
      None,
      frame_journal=FrameJournal(stream),
    )
    == 0
  )

  if is_pass:
    expected = [skip, skip]
    phases = ["skip", "skip"]
  elif stale_border or unreadable_landing:
    expected = [*map(points.__getitem__, first), *map(points.__getitem__, second)]
    phases = ["source", "destination", "source", "destination"]
  elif case == "blocked_source":
    expected = [
      points[first[0]],
      points[first[0]],
      points[first[1]],
      *map(points.__getitem__, second),
    ]
    phases = ["source", "source", "destination", "source", "destination"]
  else:
    expected = [
      points[first[0]],
      points[first[1]],
      points[first[1]],
      *map(points.__getitem__, second),
    ]
    phases = ["source", "destination", "destination", "source", "destination"]
  assert [point for _, point, _ in clicks] == expected
  if case.startswith("unconfirmed_move"):
    assert clicks[2][0] - clicks[1][0] >= (16 if case.endswith("_timer") else 12)
  if is_pass:
    assert clicks[1][0] >= advance_tick + 9
  assert tracker.history_complete and not tracker.history_interrupted and tracker.ply == 4

  rows = [json.loads(line) for line in stream.getvalue().splitlines()]
  assert rows and all(row["auto_enabled"] for row in rows)
  inputs = [row["move_input"] for row in rows if row["move_input"] is not None]
  assert len(inputs) == len(clicks)
  assert [entry[0] for entry in inputs] == phases
  assert [entry[1] for entry in inputs] == [result.value for _, _, result in clicks]
  assert [tuple(entry[2:]) for entry in inputs] == [
    first if when < advance_tick else second for when, _, _ in clicks
  ]
  if stale_border:
    assert any(
      row["move_input"] == ["source", "queued", *second] and row["frame"]["selected"] == first[1]
      for row in rows
    )
  if unreadable_landing:
    assert any(
      row["source"] == "desktop-panel"
      and not row["foreground"]
      and row["frame"]["board_reliable"]
      and not row["frame"]["reliable"]
      and row["frame"]["kinds"][first[1]] == -1
      for row in rows
    )


@pytest.mark.parametrize("first_step", (1, 4, 5))
def test_auto_input_can_attach_during_first_round(monkeypatch, first_step):
  viewer = 2
  direction = -1
  layout = judge.random_layouts(seed=29)[viewer].tolist()
  reference = judge.reported_game(
    layout, viewer, (viewer + first_step) % 4, direction=direction, allow_pass=True
  )
  tracker = Tracker(64, direction, strict_history=True)
  points = tuple(map(tuple, BOARD["coordinates"]))
  bounds = windows.Bounds(100, 100, 50, 50)
  tick = -1
  selected = None
  opponent_due = None
  decisions = []
  clicks = []

  def cells():
    return judge.observe_for(reference, viewer, history_limit=0)["cells"]

  def quiet_move():
    owners = cells()[:, 1]
    return next(
      (src, dst)
      for action in judge.reported_actions(reference)
      if action < CELLS * CELLS
      for src, dst in [decode_action(action)]
      if owners[dst] < 0 and dst // 30 == reference.turn
    )

  def play(move):
    judge.report_step(reference, action_id(*move), Outcome.QUIET, [-1] * 4, False, 0)

  for _ in range(first_step):
    play(quiet_move())
  assert reference.turn == viewer

  def capture(hwnd):
    assert hwnd == 42
    board = cells()
    own_turn = reference.turn == viewer
    return windows.Capture(
      bounds,
      Frame(
        step=reference.ply,
        owners=tuple(map(int, board[:, 1])),
        kinds=tuple(map(int, board[:, 2])),
        my_turn=own_turn,
        turn=reference.turn,
        red=(),
        yellow=(),
        points=points,
        skip=(25, 25),
        reliable=True,
        match_started=True,
        hud_visible=True,
        skip_visible=own_turn,
        selected=selected,
      ),
    )

  def analyze(observation, **kwargs):
    assert kwargs == {"direction": direction, "allow_pass": True, "top": 1}
    assert reference.turn == viewer and observation["global"][2] == reference.ply
    assert (observation["history"][:, 0] >= 0).sum() == (4 if decisions else 0)
    src, dst = quiet_move()
    decisions.append((src, dst))
    src, dst = map(int, tracker.to_canonical[[src, dst]])
    assert observation["cells"][src, 2] >= 0
    return Analysis((Suggestion(action_id(src, dst), src, dst, 1, 0),), None, None)

  def click(hwnd, actual_bounds, point):
    nonlocal selected, opponent_due
    assert hwnd == 42 and actual_bounds == bounds and reference.turn == viewer
    move = decisions[-1]
    if selected is None:
      assert point == points[move[0]]
      selected = move[0]
    else:
      assert point == points[move[1]]
      selected = None
      play(move)
      if len(decisions) == 1:
        opponent_due = tick + 3
    clicks.append(point)
    return windows.ClickResult.QUEUED

  def update():
    nonlocal tick, opponent_due
    tick += 1
    if tick == opponent_due:
      judge.report_pass(reference, 0)
      opponent_due = None if reference.turn == viewer else tick + 3

  _mock_live_window(
    monkeypatch,
    bounds,
    capture=capture,
    click=click,
    update=update,
    now=lambda: (tick + 1) * 0.25,
    hotkeys=lambda: ("quit",) if tick >= 40 else (),
  )
  args = SimpleNamespace(
    spectate=False,
    spectator_model=False,
    panel=False,
    require_opening=True,
    auto=True,
    title=None,
    top=1,
    interval=0.11,
  )
  obs, frames = StringIO(), StringIO()
  inference = SimpleNamespace(
    history_length=64,
    device="test",
    analyze=analyze,
    evaluate=lambda observation, **kwargs: Analysis((), (0.2, 0.1, 0.7), None),
  )
  assert (
    bridge.live(
      args,
      SimpleNamespace(read=lambda rgb, **kwargs: rgb),
      tracker,
      inference,
      obs,
      frame_journal=FrameJournal(frames),
    )
    == 0
  )
  observed = [json.loads(line) for line in frames.getvalue().splitlines()]
  assert observed[0]["frame"]["step"] == first_step
  assert all(row["auto_enabled"] for row in observed)
  submitted = [row["move_input"] for row in observed if row["move_input"] is not None]
  if first_step == 5:
    assert clicks == submitted == [] and tracker.opening_missing is None
    return

  assert len(decisions) == 2
  assert clicks == [points[cell] for move in decisions for cell in move]
  assert submitted == [
    [phase, "queued", *move] for move in decisions for phase in ("source", "destination")
  ]
  assert tracker.opening_missing == first_step and tracker.ply == first_step + 5
  assert not tracker.history_complete and not tracker.history_interrupted
  records = [json.loads(line) for line in obs.getvalue().splitlines()]
  assert records[0]["screen_step"] == records[0]["step"] == first_step
  assert records[0]["event"] is None and all(not row["complete"] for row in records)
  assert all(row["opening_missing"] == first_step for row in records)
  assert [row["event"]["passed"] for row in records[1:]] == [
    False,
    True,
    True,
    True,
    False,
  ]
