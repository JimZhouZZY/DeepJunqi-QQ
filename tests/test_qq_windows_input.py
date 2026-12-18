"""Exercise native mouse input guards without operating the desktop."""

import ctypes
from types import SimpleNamespace

import pytest

from deepjunqi_qq import windows

HWND = 42
BOUNDS = windows.Bounds(-1740, 75, 640, 480)
POINT = (150, 290)
SCREEN_POINT = (BOUNDS.left + POINT[0], BOUNDS.top + POINT[1])


@pytest.fixture
def desktop(monkeypatch):
  state = SimpleNamespace(
    bounds=BOUNDS,
    hit=43,
    foreground=HWND,
    left_down=False,
    mouse_capture=0,
    gui_flags=0,
    cursor=SCREEN_POINT,
    after_gui_probe=lambda: None,
    send_results=[],
    sent=[],
  )

  def gui_thread(thread, result):
    assert thread == 0
    info = ctypes.cast(result, ctypes.POINTER(windows._GuiThreadInfo)).contents
    assert info.cbSize == ctypes.sizeof(info)
    info.hwndActive = state.foreground
    info.hwndCapture = state.mouse_capture
    info.flags = state.gui_flags
    state.after_gui_probe()
    return True

  def cursor_pos(result):
    if state.cursor is None:
      return False
    pos = ctypes.cast(result, ctypes.POINTER(windows.w.POINT)).contents
    pos.x, pos.y = state.cursor
    return True

  def send_input(count, inputs, size):
    assert size == ctypes.sizeof(windows._Input)
    inputs = ctypes.cast(inputs, ctypes.POINTER(windows._Input))
    state.sent.append([(event.mi.dwFlags, event.mi.dx, event.mi.dy) for event in inputs[:count]])
    return state.send_results.pop(0) if state.send_results else count

  def hit(pos):
    assert max(abs(pos.x - SCREEN_POINT[0]), abs(pos.y - SCREEN_POINT[1])) <= 2
    return state.hit

  monkeypatch.setattr(windows, "client_bounds", lambda _: state.bounds)
  stubs = {
    "_get_gui_thread": gui_thread,
    "_get_cursor": cursor_pos,
    "_foreground": lambda: state.foreground,
    "_ancestor": lambda hwnd, _: {43: HWND, 91: 90}.get(hwnd, hwnd),
    "_at_point": hit,
    "_metric": {76: -1920, 77: -120, 78: 4480, 79: 1560}.__getitem__,
    "_key_state": lambda _: 0x8000 if state.left_down else 0,
    "_send_input": send_input,
  }
  for name, stub in stubs.items():
    monkeypatch.setattr(windows, name, stub, raising=False)
  return state


def test_hover_moves_without_clicking_and_click_submits_one_batch(desktop):
  desktop.mouse_capture = 43  # A child window of the game owns this capture.
  assert windows.move_client_pointer(HWND, BOUNDS, POINT)
  assert windows.submit_client_click(HWND, BOUNDS, POINT) is windows.ClickResult.QUEUED
  assert desktop.sent == [
    [(0xC001, 4834, 20395)],
    [(0xC001, 4834, 20395), (0x0002, 0, 0)],
    [(0x0004, 0, 0)],
  ]


@pytest.mark.parametrize(
  "field,value",
  (
    ("bounds", windows.Bounds(-1800, 75, 640, 480)),
    ("hit", 91),
    ("foreground", 90),
    ("left_down", True),
  ),
)
def test_both_submissions_recheck_changes_during_gui_probe(desktop, field, value):
  original = getattr(desktop, field)
  desktop.after_gui_probe = lambda: setattr(desktop, field, value)
  assert not windows.move_client_pointer(HWND, BOUNDS, POINT)
  setattr(desktop, field, original)
  assert windows.submit_client_click(HWND, BOUNDS, POINT) is windows.ClickResult.BLOCKED
  assert desktop.sent == []


@pytest.mark.parametrize("field,value", (("mouse_capture", 91), ("gui_flags", 0x10)))
def test_both_submissions_wait_during_foreign_capture_or_menu(desktop, field, value):
  setattr(desktop, field, value)
  assert not windows.move_client_pointer(HWND, BOUNDS, POINT)
  assert windows.submit_client_click(HWND, BOUNDS, POINT) is windows.ClickResult.BLOCKED
  assert desktop.sent == []


def test_pointer_arrival_requires_observed_position_and_current_game(desktop):
  x, y = SCREEN_POINT
  desktop.cursor = (x + 3, y)
  assert not windows.pointer_at_client_point(HWND, BOUNDS, POINT)
  desktop.cursor = (x - 2, y + 2)
  assert windows.pointer_at_client_point(HWND, BOUNDS, POINT)
  desktop.hit = 91
  assert not windows.pointer_at_client_point(HWND, BOUNDS, POINT)
  desktop.hit = 43
  desktop.foreground = 90
  assert not windows.pointer_at_client_point(HWND, BOUNDS, POINT)
  desktop.foreground = HWND
  desktop.cursor = None
  assert not windows.pointer_at_client_point(HWND, BOUNDS, POINT)
  assert desktop.sent == []


def test_partial_click_still_releases_button(desktop):
  desktop.send_results = [2, 0, 1]
  assert windows.submit_client_click(HWND, BOUNDS, POINT) is windows.ClickResult.PARTIAL
  assert [len(batch) for batch in desktop.sent] == [2, 1, 1]
  assert desktop.sent[-1] == [(0x0004, 0, 0)]


def test_taskbar_preview_over_the_board_is_hidden_and_the_pointer_leaves_the_taskbar(monkeypatch):
  # VM a, 2026-12-14 22:06: a taskbar hover preview covered the board for three minutes (four timeouts).
  from deepjunqi_qq import windows as win

  board, preview, calls = 10, 20, []
  monkeypatch.setattr(win, "client_bounds", lambda hwnd: win.Bounds(13, 43, 868, 651))
  monkeypatch.setattr(win, "_window_executable", lambda hwnd: "junqirpg.exe" if hwnd == board else "explorer.exe")
  monkeypatch.setattr(win, "_get_window", lambda hwnd, relation: preview if hwnd == board else 0)
  monkeypatch.setattr(win, "_visible", lambda hwnd: True)
  monkeypatch.setattr(win, "_minimized", lambda hwnd: False)
  monkeypatch.setattr(win, "_cloaked", lambda hwnd: False)

  def rect(hwnd, pointer):
    area = pointer._obj
    area.left, area.top, area.right, area.bottom = 0, 518, 1366, 728
    return True

  def class_name(hwnd, buffer, size):
    buffer.value = "TaskListThumbnailWnd"
    return 1

  monkeypatch.setattr(win, "_get_window_rect", rect)
  monkeypatch.setattr(win, "_get_class", class_name)
  monkeypatch.setattr(win, "_bind", lambda name, *types: lambda *args: calls.append((name, args)) or 1)

  assert win.minimize_onedrive_over_board(board)
  assert calls[0][0] == "SetCursorPos" and calls[0][1][1] < 518
  assert calls[1] == ("ShowWindowAsync", (preview, 0))


def test_a_stretched_board_window_is_set_back_to_its_usual_size(monkeypatch):
  # VM b, 2026-12-15 00:01: dragged to 923x680 the board missed every formation click (26 failures).
  from deepjunqi_qq import windows as win

  calls = []
  size = [923, 680]
  monkeypatch.setattr(win, "client_bounds", lambda hwnd: win.Bounds(10, 3, *size))
  monkeypatch.setattr(win, "_window_executable", lambda hwnd: "junqirpg.exe")

  def rect(hwnd, pointer):
    area = pointer._obj
    area.left, area.top, area.right, area.bottom = 7, 0, 7 + size[0] + 6, size[1] + 6
    return True

  monkeypatch.setattr(win, "_get_window_rect", rect)
  monkeypatch.setattr(win, "_bind", lambda name, *types: lambda *args: calls.append((name, args)) or 1)

  assert win.restore_board_shape(1) == (923, 680)
  assert calls == [("SetWindowPos", (1, 0, 7, 0, 938, 705, 0x0014))]

  calls.clear()
  for usual in ((932, 699), (868, 651), (915, 684)):
    size[:] = usual
    assert win.restore_board_shape(1) is None
  assert calls == []


def test_the_open_game_hall_is_minimized_and_other_windows_are_left_alone(monkeypatch):
  # VM b, 2026-12-15 00:22: the hall's store page held two cores while formations failed.
  from deepjunqi_qq import windows as win

  calls = []
  listed = [
    win.Window(1, "四国军棋", "GRootViewClass"),
    win.Window(2, "QQ游戏", "GRootViewClass"),
    win.Window(3, "QQ游戏", "Chrome_WidgetWin_1"),
  ]
  minimized = set()
  monkeypatch.setattr(win, "windows", lambda: listed)
  monkeypatch.setattr(win, "_window_executable", lambda hwnd: "qqgame.exe")
  monkeypatch.setattr(win, "_minimized", lambda hwnd: hwnd in minimized)
  monkeypatch.setattr(win, "_bind", lambda name, *types: lambda *args: calls.append((name, args)) or 1)

  assert win.minimize_game_hall() == 2
  assert calls == [("ShowWindowAsync", (2, 6))]
  minimized.add(2)
  assert win.minimize_game_hall() is None
  assert len(calls) == 1
