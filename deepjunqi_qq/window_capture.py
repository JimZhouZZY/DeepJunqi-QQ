"""通过 Windows Graphics Capture 从指定 HWND 读取棋盘。"""

from __future__ import annotations

import ctypes
import sys
import time
from ctypes import wintypes as w
from typing import TYPE_CHECKING

import numpy as np

from .windows import Bounds, Capture, _bind, client_bounds

if TYPE_CHECKING:
  from windows_capture import Frame, WindowsCapture


if sys.platform == "win32":
  _get_window_rect = _bind("GetWindowRect", w.BOOL, w.HWND, ctypes.POINTER(w.RECT))
  _dwm = ctypes.WinDLL("dwmapi")
  _dwm_frame_bounds = _dwm.DwmGetWindowAttribute
  _dwm_frame_bounds.argtypes = (w.HWND, w.DWORD, w.LPVOID, w.DWORD)
  _dwm_frame_bounds.restype = ctypes.c_long


def _client_crop(hwnd: int, bounds: Bounds, width: int, height: int) -> tuple[int, int] | None:
  if (width, height) == (bounds.width, bounds.height):
    return 0, 0

  def offset(rect):
    if (rect.right - rect.left, rect.bottom - rect.top) != (width, height):
      return None
    x, y = bounds.left - rect.left, bounds.top - rect.top
    if 0 <= x <= width - bounds.width and 0 <= y <= height - bounds.height:
      return x, y
    return None

  # WGC 常返回 DWM 可见窗框，也兼容像素范围与 GetWindowRect 相同的情况。
  rect = w.RECT()
  if _dwm_frame_bounds(hwnd, 9, ctypes.byref(rect), ctypes.sizeof(rect)) == 0:
    crop = offset(rect)
    if crop is not None:
      return crop
  if _get_window_rect(hwnd, ctypes.byref(rect)):
    return offset(rect)
  return None


class _WindowSession:
  def __init__(self, backend: type[WindowsCapture], hwnd: int) -> None:
    self.latest: tuple[float, Capture] | None = None
    self.closed = False
    self._hwnd = hwnd
    # Let Windows choose the capture border. Older Hyper-V guests reject
    # configuring this property even when asking to turn the border off.
    self._backend = backend(cursor_capture=False, draw_border=None, window_hwnd=hwnd)
    self._backend.event(self.on_frame_arrived)
    self._backend.event(self.on_closed)
    self.control = self._backend.start_free_threaded()

  def on_frame_arrived(self, frame: Frame, _) -> None:
    now = time.monotonic()
    latest = self.latest
    if latest is not None and now - latest[0] < 0.045:
      return
    bounds = client_bounds(self._hwnd)
    if bounds is None:
      self.latest = None
      return
    crop = _client_crop(self._hwnd, bounds, frame.width, frame.height)
    if crop is None:
      return
    x, y = crop
    # 回调退出后不能继续依赖 WGC 复用的底层像素缓冲。
    rgb = np.ascontiguousarray(
      frame.frame_buffer[y : y + bounds.height, x : x + bounds.width, 2::-1],
    )
    if client_bounds(self._hwnd) == bounds:
      self.latest = (now, Capture(bounds, rgb))

  def on_closed(self) -> None:
    self.closed = True
    self.latest = None


class WindowCapture:
  """持有一个窗口采集会话，读取最新的物理客户区 RGB 图像。"""

  def __init__(self) -> None:
    self._hwnd: int | None = None
    self._session: _WindowSession | None = None
    self._retry_at = 0.0
    self.last_error: str | None = None
    try:
      from windows_capture import WindowsCapture
    except ImportError as error:
      self._backend = None
      self.last_error = str(error)
    else:
      self._backend = WindowsCapture

  def capture(self, hwnd: int, *, max_age: float = 2.5) -> Capture | None:
    if self._backend is None:
      return None
    if hwnd != self._hwnd:
      self.close()
      self._hwnd = hwnd

    bounds = client_bounds(hwnd)
    if bounds is None:
      if self._session is not None:
        self._session.latest = None
      return None

    now = time.monotonic()
    if self._session is not None and (self._session.closed or self._session.control.is_finished()):
      self._stop_session()
      self._retry_at = now + 1.0
    if self._session is None and now >= self._retry_at:
      try:
        self._session = _WindowSession(self._backend, hwnd)
      except Exception as error:
        self.last_error = str(error)
        self._retry_at = time.monotonic() + 2.0
      else:
        self.last_error = None

    latest = self._session.latest if self._session is not None else None
    if latest is not None and latest[1].bounds == bounds and time.monotonic() - latest[0] < max_age:
      return latest[1]
    return None

  def _stop_session(self) -> None:
    session, self._session = self._session, None
    if session is not None:
      try:
        session.control.stop()
      except Exception as error:
        self.last_error = str(error)

  def close(self) -> None:
    self._stop_session()
    self._hwnd = None
    self._retry_at = 0.0
