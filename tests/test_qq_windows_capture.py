"""Verify the foreground-panel desktop capture with Win32 calls mocked."""

import ctypes
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from deepjunqi_qq import windows

GAME, PANEL, OVERLAY, OTHER = 42, 60, 91, 100
BOUNDS = windows.Bounds(-225, 170, 70, 52)


@pytest.mark.skipif(sys.platform != "win32", reason="requires the native Win32 monitor API")
def test_overlay_keeps_native_monitor_capture_available():
  tk = pytest.importorskip("tkinter")
  from deepjunqi_qq.overlay import Overlay

  try:
    overlay = Overlay()
  except (tk.TclError, RuntimeError) as error:
    pytest.skip(f"desktop overlay unavailable: {error}")
  try:
    # Overlay initialization must not replace the ctypes signature used by desktop capture.
    assert windows._get_monitor_info.argtypes[1] is ctypes.POINTER(windows._MonitorInfo)
    work, anchored = windows.monitor_work_area(None)
    assert work is not None and not anchored
    board = windows.Bounds(work.left + 8, work.top + 8, 60, 40)
    assert windows._on_one_monitor(board)
    assert overlay._work_area(board) == (work, True)
  finally:
    overlay.close()


@pytest.fixture
def desktop(monkeypatch):
  state = SimpleNamespace(
    foreground=PANEL,
    bounds=BOUNDS,
    monitor=(-500, 0, 0, 480),
    windows_above={GAME: PANEL, PANEL: OVERLAY},
    rects={PANEL: (-140, 170, -20, 300), OVERLAY: BOUNDS.bbox, OTHER: BOUNDS.bbox},
    owner={GAME: 123, PANEL: os.getpid(), OVERLAY: os.getpid()},
    cloaked=set(),
    affinity=0x11,
    grabbed=[],
    after_grab=lambda: None,
  )

  def get_window(hwnd, relation):
    assert relation == 3
    return state.windows_above.get(hwnd, 0)

  def get_window_rect(hwnd, pointer):
    rect = state.rects.get(hwnd)
    if rect is None:
      return False
    client = ctypes.cast(pointer, ctypes.POINTER(windows.w.RECT)).contents
    client.left, client.top, client.right, client.bottom = rect
    return True

  def get_monitor_info(monitor, pointer):
    assert monitor == 1
    info = ctypes.cast(pointer, ctypes.POINTER(windows._MonitorInfo)).contents
    assert info.cbSize == ctypes.sizeof(info)
    info.rcMonitor = windows.w.RECT(*state.monitor)
    return True

  def get_dwm_attribute(hwnd, attribute, pointer, size):
    assert attribute == 14 and size == ctypes.sizeof(windows.w.DWORD)
    ctypes.cast(pointer, ctypes.POINTER(windows.w.DWORD)).contents.value = hwnd in state.cloaked
    return 0

  def get_affinity(hwnd, pointer):
    assert hwnd == OVERLAY
    ctypes.cast(pointer, ctypes.POINTER(windows.w.DWORD)).contents.value = state.affinity
    return True

  def grab(bounds):
    state.grabbed.append(bounds)
    state.after_grab()
    return np.zeros((bounds.height, bounds.width, 3), dtype=np.uint8)

  def never_submit(*_):
    pytest.fail("Background capture attempted to submit input")

  monkeypatch.setattr(ctypes, "set_last_error", lambda _: None, raising=False)
  monkeypatch.setattr(ctypes, "get_last_error", lambda: 0, raising=False)
  stubs = {
    "client_bounds": lambda hwnd: state.bounds if hwnd == GAME else None,
    "_foreground": lambda: state.foreground,
    "_process_id": lambda hwnd: state.owner.get(hwnd, 456),
    "_monitor_from_rect": lambda _rect, _flags: 1,
    "_get_monitor_info": get_monitor_info,
    "_get_window": get_window,
    "_get_window_rect": get_window_rect,
    "_dwm_window_attribute": get_dwm_attribute,
    "_get_affinity": get_affinity,
    "_visible": lambda _: True,
    "_minimized": lambda _: False,
    "_desktop_rgb": grab,
    "_send_input": never_submit,
  }
  for name, stub in stubs.items():
    monkeypatch.setattr(windows, name, stub, raising=False)
  return state


def test_background_capture_requires_own_nonoverlapping_panel(desktop):
  captured = windows.capture_behind_panel(GAME, PANEL, overlay_hwnd=OVERLAY)
  assert captured is not None
  assert captured.bounds == BOUNDS
  assert captured.rgb.shape == (BOUNDS.height, BOUNDS.width, 3)
  assert desktop.grabbed == [BOUNDS]


@pytest.mark.parametrize(
  "condition",
  (
    "panel-overlap",
    "other-foreground",
    "foreign-panel",
    "foreign-overlay",
    "overlay-affinity",
    "unidentified-overlay",
    "off-screen",
    "cloaked",
    "invalid-stacking",
  ),
)
def test_background_capture_rejects_unverified_visibility(desktop, condition):
  allowed_overlay = OVERLAY
  if condition == "panel-overlap":
    desktop.rects[PANEL] = BOUNDS.bbox
  elif condition == "other-foreground":
    desktop.foreground = OTHER
  elif condition == "foreign-panel":
    desktop.owner[PANEL] = 999
  elif condition == "foreign-overlay":
    desktop.owner[OVERLAY] = 999
  elif condition == "overlay-affinity":
    desktop.affinity = 1
  elif condition == "unidentified-overlay":
    allowed_overlay = None
  elif condition == "off-screen":
    desktop.monitor = (-200, 0, 0, 480)
  elif condition == "cloaked":
    desktop.cloaked.add(GAME)
  else:
    desktop.windows_above[OVERLAY] = GAME
  assert windows.capture_behind_panel(GAME, PANEL, overlay_hwnd=allowed_overlay) is None
  assert desktop.grabbed == []


def test_background_capture_discards_pixels_if_obstructed_during_grab(desktop):
  desktop.after_grab = lambda: desktop.windows_above.update({OVERLAY: OTHER})
  assert windows.capture_behind_panel(GAME, PANEL, overlay_hwnd=OVERLAY) is None
  assert desktop.grabbed == [BOUNDS]


@pytest.mark.parametrize(
  "field,value", (("bounds", windows.Bounds(-240, 170, 70, 52)), ("foreground", OTHER))
)
def test_background_capture_discards_pixels_if_focus_or_game_moves(desktop, field, value):
  desktop.after_grab = lambda: setattr(desktop, field, value)
  assert windows.capture_behind_panel(GAME, PANEL, overlay_hwnd=OVERLAY) is None
  assert desktop.grabbed == [BOUNDS]
