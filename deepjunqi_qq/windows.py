"""Win32 客户区定位、屏幕抓取与前台点击。"""

from __future__ import annotations

import ctypes
import os
import sys
import time
from collections.abc import Iterator
from ctypes import wintypes as w
from dataclasses import dataclass
from enum import Enum
from pathlib import PureWindowsPath

import numpy as np
from PIL import ImageGrab


class _MouseInput(ctypes.Structure):
  _fields_ = [
    ("dx", w.LONG),
    ("dy", w.LONG),
    ("mouseData", w.DWORD),
    ("dwFlags", w.DWORD),
    ("time", w.DWORD),
    ("dwExtraInfo", ctypes.c_size_t),
  ]


class _Input(ctypes.Structure):
  _fields_ = [("type", w.DWORD), ("mi", _MouseInput)]


class _GuiThreadInfo(ctypes.Structure):
  _fields_ = [
    ("cbSize", w.DWORD),
    ("flags", w.DWORD),
    ("hwndActive", w.HWND),
    ("hwndFocus", w.HWND),
    ("hwndCapture", w.HWND),
    ("hwndMenuOwner", w.HWND),
    ("hwndMoveSize", w.HWND),
    ("hwndCaret", w.HWND),
    ("rcCaret", w.RECT),
  ]


class _MonitorInfo(ctypes.Structure):
  _fields_ = [("cbSize", w.DWORD), ("rcMonitor", w.RECT), ("rcWork", w.RECT), ("dwFlags", w.DWORD)]


def _bind(name, result, *arguments):
  api = getattr(_user32, name)
  api.restype = result
  api.argtypes = arguments
  return api


if sys.platform == "win32":
  _user32 = ctypes.WinDLL("user32", use_last_error=True)
  _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
  _advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
  _dwm = ctypes.WinDLL("dwmapi")
  _dwm_window_attribute = _dwm.DwmGetWindowAttribute
  _dwm_window_attribute.restype = ctypes.c_long
  _dwm_window_attribute.argtypes = (w.HWND, w.DWORD, w.LPVOID, w.DWORD)
  _window_callback = ctypes.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
  _enum_windows = _bind("EnumWindows", w.BOOL, _window_callback, w.LPARAM)
  _get_title = _bind("GetWindowTextW", ctypes.c_int, w.HWND, w.LPWSTR, ctypes.c_int)
  _get_class = _bind("GetClassNameW", ctypes.c_int, w.HWND, w.LPWSTR, ctypes.c_int)
  _visible = _bind("IsWindowVisible", w.BOOL, w.HWND)
  _minimized = _bind("IsIconic", w.BOOL, w.HWND)
  _get_client = _bind("GetClientRect", w.BOOL, w.HWND, ctypes.POINTER(w.RECT))
  _get_window_rect = _bind("GetWindowRect", w.BOOL, w.HWND, ctypes.POINTER(w.RECT))
  _to_screen = _bind("ClientToScreen", w.BOOL, w.HWND, ctypes.POINTER(w.POINT))
  _foreground = _bind("GetForegroundWindow", w.HWND)
  _ancestor = _bind("GetAncestor", w.HWND, w.HWND, w.UINT)
  _get_window = _bind("GetWindow", w.HWND, w.HWND, w.UINT)
  _get_affinity = _bind("GetWindowDisplayAffinity", w.BOOL, w.HWND, ctypes.POINTER(w.DWORD))
  _monitor_from_rect = _bind("MonitorFromRect", w.HMONITOR, ctypes.POINTER(w.RECT), w.DWORD)
  _monitor_from_point = _bind("MonitorFromPoint", w.HMONITOR, w.POINT, w.DWORD)
  _get_monitor_info = _bind("GetMonitorInfoW", w.BOOL, w.HMONITOR, ctypes.POINTER(_MonitorInfo))
  _at_point = _bind("WindowFromPoint", w.HWND, w.POINT)
  _get_cursor = _bind("GetCursorPos", w.BOOL, ctypes.POINTER(w.POINT))
  _key_state = _bind("GetAsyncKeyState", ctypes.c_short, ctypes.c_int)
  _metric = _bind("GetSystemMetrics", ctypes.c_int, ctypes.c_int)
  _send_input = _bind("SendInput", w.UINT, w.UINT, ctypes.POINTER(_Input), ctypes.c_int)
  _get_gui_thread = _bind("GetGUIThreadInfo", w.BOOL, w.DWORD, ctypes.POINTER(_GuiThreadInfo))
  _window_pid = _bind("GetWindowThreadProcessId", w.DWORD, w.HWND, ctypes.POINTER(w.DWORD))
  _kernel32.OpenProcess.restype = w.HANDLE
  _kernel32.OpenProcess.argtypes = (w.DWORD, w.BOOL, w.DWORD)
  _kernel32.QueryFullProcessImageNameW.restype = w.BOOL
  _kernel32.QueryFullProcessImageNameW.argtypes = (
    w.HANDLE,
    w.DWORD,
    w.LPWSTR,
    ctypes.POINTER(w.DWORD),
  )
  _kernel32.CloseHandle.restype = w.BOOL
  _kernel32.CloseHandle.argtypes = (w.HANDLE,)
  _kernel32.GetCurrentProcess.restype = w.HANDLE
  _kernel32.GetCurrentProcess.argtypes = ()
  _kernel32.GetCurrentThreadId.restype = w.DWORD
  _kernel32.GetCurrentThreadId.argtypes = ()
  _advapi32.OpenProcessToken.restype = w.BOOL
  _advapi32.OpenProcessToken.argtypes = (w.HANDLE, w.DWORD, ctypes.POINTER(w.HANDLE))
  _advapi32.GetTokenInformation.restype = w.BOOL
  _advapi32.GetTokenInformation.argtypes = (
    w.HANDLE,
    ctypes.c_int,
    w.LPVOID,
    w.DWORD,
    ctypes.POINTER(w.DWORD),
  )
  _advapi32.GetSidSubAuthorityCount.restype = ctypes.POINTER(w.BYTE)
  _advapi32.GetSidSubAuthorityCount.argtypes = (w.LPVOID,)
  _advapi32.GetSidSubAuthority.restype = ctypes.POINTER(w.DWORD)
  _advapi32.GetSidSubAuthority.argtypes = (w.LPVOID, w.DWORD)


@dataclass(frozen=True)
class Bounds:
  left: int
  top: int
  width: int
  height: int

  @property
  def bbox(self) -> tuple[int, int, int, int]:
    return self.left, self.top, self.left + self.width, self.top + self.height


@dataclass(frozen=True)
class Window:
  hwnd: int
  title: str
  class_name: str


@dataclass(frozen=True)
class Capture:
  bounds: Bounds
  rgb: np.ndarray


def enable_dpi_awareness() -> None:
  """在创建任何窗口前调用，使抓图、绘制和点击使用同一套物理像素。"""
  if sys.platform != "win32":
    raise OSError("QQ Junqi window integration requires Windows")
  try:
    per_monitor = _bind("SetProcessDpiAwarenessContext", w.BOOL, ctypes.c_void_p)
  except AttributeError:
    _bind("SetProcessDPIAware", w.BOOL)()
    return
  if not per_monitor(-4):  # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
    _bind("SetThreadDpiAwarenessContext", ctypes.c_void_p, ctypes.c_void_p)(-4)


def windows() -> list[Window]:
  """列出有标题的可见顶层窗口，可用于定位 QQ 游戏的窗口标题。"""
  found = []

  @_window_callback
  def collect(hwnd, _):
    if _visible(hwnd):
      title = ctypes.create_unicode_buffer(512)
      if _get_title(hwnd, title, len(title)):
        class_name = ctypes.create_unicode_buffer(256)
        _get_class(hwnd, class_name, len(class_name))
        found.append(Window(hwnd, title.value, class_name.value))
    return True

  _enum_windows(collect, 0)
  return found


def _process_id(hwnd: int) -> int:
  pid = w.DWORD()
  _window_pid(hwnd, ctypes.byref(pid))
  return pid.value


def _window_executable(hwnd: int) -> str:
  pid = _process_id(hwnd)
  process = _kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
  if not process:
    return ""
  try:
    path = ctypes.create_unicode_buffer(32768)
    size = w.DWORD(len(path))
    if _kernel32.QueryFullProcessImageNameW(process, 0, path, ctypes.byref(size)):
      return PureWindowsPath(path.value).name.casefold()
    return ""
  finally:
    _kernel32.CloseHandle(process)


def _game_title(title: str) -> str:
  # 模拟系统代码页下启动的旧客户端，窗口标题可能把 GBK 字节按西欧编码显示。
  for code_page in ("latin-1", "cp1252"):
    try:
      decoded = title.encode(code_page).decode("gbk")
    except UnicodeError:
      continue
    if "四国军棋" in decoded:
      return decoded
  return title


def _same_process_owners(hwnd: int) -> Iterator[int]:
  owner = _get_window(hwnd, 4)  # GW_OWNER
  process = _process_id(hwnd) if owner else 0
  visited = {hwnd}
  while owner and process and owner not in visited and _process_id(owner) == process:
    yield owner
    visited.add(owner)
    owner = _get_window(owner, 4)


def _board_in_owner_chain(hwnd: int, boards: set[int]) -> int:
  board = hwnd
  for owner in _same_process_owners(hwnd):
    if owner in boards:
      board = owner
  return board


def find_game_window(
  title: str | None = None, *, unique: bool = False, preferred: int | None = None
) -> int | None:
  """选中主棋盘；同一进程下的原生弹窗仍归属其棋盘窗口。"""
  available = [(window, _game_title(window.title)) for window in windows()]
  boards = [
    window.hwnd
    for window, game_title in available
    if "四国军棋" in game_title
    and (
      game_title.startswith(("QQ游戏", "四国军棋角色版"))
      or _window_executable(window.hwnd) == "junqirpg.exe"
    )
  ]
  if title:
    match = title.casefold()
    matching = [
      window.hwnd
      for window, game_title in available
      if match in window.title.casefold() or match in game_title.casefold()
    ]
  else:
    matching = boards
  known = set(boards) | set(matching)
  candidates = dict.fromkeys(_board_in_owner_chain(hwnd, known) for hwnd in matching)
  if preferred in candidates:
    return preferred
  if unique and len(candidates) != 1:
    return None
  foreground = _foreground()
  root = _ancestor(foreground, 2) if foreground else None
  if root:
    board = _board_in_owner_chain(root, known)
    if board in candidates:
      return board
  return next(iter(candidates), None)


def client_bounds(hwnd: int) -> Bounds | None:
  if not _visible(hwnd) or _minimized(hwnd):
    return None
  rect = w.RECT()
  origin = w.POINT(0, 0)
  if not (_get_client(hwnd, ctypes.byref(rect)) and _to_screen(hwnd, ctypes.byref(origin))):
    return None
  if rect.right <= 0 or rect.bottom <= 0:
    return None
  return Bounds(origin.x, origin.y, rect.right, rect.bottom)


def is_foreground(hwnd: int) -> bool:
  foreground = _foreground()
  root = _ancestor(foreground, 2) if foreground else None
  # The board's own hover tooltip can hold the foreground while the board still takes every click.
  if not root:
    return False
  if root == hwnd or _tooltip(root) and hwnd in _same_process_owners(root):
    return True
  # QQ keeps its lobby active under a notice it owns. The notice is on top and takes the click.
  return root in _same_process_owners(hwnd)


def _foreground_dialog(hwnd: int) -> int | None:
  foreground = _foreground()
  root = _ancestor(foreground, 2) if foreground else None
  if root and root != hwnd and hwnd in _same_process_owners(root) and not _tooltip(root):
    return root
  return None


def _tooltip(hwnd: int) -> bool:
  """The game's own hover tooltip can take the foreground. It is not a dialog and holds no question."""
  class_name = ctypes.create_unicode_buffer(64)
  _get_class(hwnd, class_name, len(class_name))
  return class_name.value == "tooltips_class32"


def dialog_target(
  hwnd: int,
  bounds: Bounds,
  point: tuple[int, int],
) -> tuple[int, Bounds, tuple[int, int]] | None:
  """将棋盘坐标换到当前同进程原生弹窗，需通过弹窗命中检测。"""
  x, y = map(round, point)
  if not (0 <= x < bounds.width and 0 <= y < bounds.height):
    return None
  dialog = _foreground_dialog(hwnd)
  if not dialog or client_bounds(hwnd) != bounds:
    return None
  dialog_bounds = client_bounds(dialog)
  if dialog_bounds is None:
    return None
  screen_x, screen_y = bounds.left + x, bounds.top + y
  local = screen_x - dialog_bounds.left, screen_y - dialog_bounds.top
  if not (0 <= local[0] < dialog_bounds.width and 0 <= local[1] < dialog_bounds.height):
    return None
  hit = _at_point(w.POINT(screen_x, screen_y))
  if not hit or _ancestor(hit, 2) != dialog or not is_foreground(dialog):
    return None
  return dialog, dialog_bounds, local


def close_setup_window(hwnd, pid):
  if (
    find_game_window(unique=True) != hwnd
    or _process_id(hwnd) != pid
    or _window_executable(hwnd) != "junqirpg.exe"
    or not is_foreground(hwnd)
  ):
    return False
  return bool(_bind("PostMessageW", w.BOOL, w.HWND, w.UINT, w.WPARAM, w.LPARAM)(hwnd, 0x10, 0, 0))


def dismiss_encoding_warning(board: int) -> bool:
  for window in windows():
    if (
      window.class_name == "#32770"
      and window.title == "编码检测警告"
      and _process_id(window.hwnd) == _process_id(board)
      and _window_executable(board) == "junqirpg.exe"
      and window.hwnd != board
    ):
      return bool(
        _bind("PostMessageW", w.BOOL, w.HWND, w.UINT, w.WPARAM, w.LPARAM)(window.hwnd, 0x10, 0, 0)
      )
  return False


def dismiss_vm_warning() -> int | None:
  """Close the game guard's virtual-machine notice. It only informs, yet it covers the lobby's own dialogs."""
  for window in windows():
    if window.class_name == "#32770" and window.title.startswith("Warning (") and _visible(window.hwnd):
      if _bind("PostMessageW", w.BOOL, w.HWND, w.UINT, w.WPARAM, w.LPARAM)(window.hwnd, 0x10, 0, 0):
        return window.hwnd
  return None


def _stray_cover(hwnd: int) -> bool:
  """OneDrive notices, Copilot, Edge pages and File Explorer folders are never part of the game."""
  executable = _window_executable(hwnd)
  if executable in ("onedrive.exe", "copilotapphost.exe", "copilotapp.exe", "msedge.exe"):
    return True
  if executable != "explorer.exe":
    return False
  class_name = ctypes.create_unicode_buffer(64)
  _get_class(hwnd, class_name, len(class_name))
  return class_name.value == "CabinetWClass"


def _taskbar_preview(hwnd: int) -> bool:
  """The taskbar's hover thumbnails stay up while the pointer rests on a taskbar button."""
  if _window_executable(hwnd) != "explorer.exe":
    return False
  class_name = ctypes.create_unicode_buffer(64)
  _get_class(hwnd, class_name, len(class_name))
  return class_name.value in ("TaskListThumbnailWnd", "TaskListOverlayWnd")


BOARD_CLIENT_SIZE = 932, 699


def minimize_game_hall() -> int | None:
  """Minimize the QQ game hall's main window; returns its handle when one was open.

  Left open, its store page keeps QQGameBrowser at close to two cores (VM b, 2026-12-15), the client
  loop slows down and formation swaps go unconfirmed. The room list is a window of its own.
  """
  for window in windows():
    if (
      window.title == "QQ游戏" and window.class_name == "GRootViewClass"
      and _window_executable(window.hwnd) == "qqgame.exe" and not _minimized(window.hwnd)
    ):
      _bind("ShowWindowAsync", w.BOOL, w.HWND, ctypes.c_int)(window.hwnd, 6)
      return window.hwnd
  return None


def restore_board_shape(hwnd: int) -> tuple[int, int] | None:
  """Set a stretched board window back to its usual client size; returns the old size when it did.

  The board is drawn 4:3. Dragged to another shape (923x680 on VM b) its squares no longer sit where
  the grid expects them and every formation click misses.
  """
  bounds = client_bounds(hwnd)
  if not bounds or _window_executable(hwnd) != "junqirpg.exe":
    return None
  width, height = bounds.width, bounds.height
  if abs(width * 3 - height * 4) <= 0.01 * width * 3:
    return None
  rect = w.RECT()
  if not _get_window_rect(hwnd, ctypes.byref(rect)):
    return None
  frame = rect.right - rect.left - width, rect.bottom - rect.top - height
  move = _bind("SetWindowPos", w.BOOL, w.HWND, w.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, w.UINT)
  # SWP_NOZORDER | SWP_NOACTIVATE: only the size changes.
  if not move(hwnd, 0, rect.left, rect.top, BOARD_CLIENT_SIZE[0] + frame[0], BOARD_CLIENT_SIZE[1] + frame[1], 0x0014):
    return None
  return width, height


last_cover = None  # the window minimize_onedrive_over_board last set aside, for the client log


def minimize_onedrive_over_board(hwnd: int, *, lobby=False) -> bool:
  global last_cover
  bounds = client_bounds(hwnd)
  if not bounds or _window_executable(hwnd) != ("qqgame.exe" if lobby else "junqirpg.exe"):
    return False
  left, top, right, bottom = bounds.bbox
  above = hwnd
  for _ in range(128):
    above = _get_window(above, 3)
    if not above:
      break
    if not _visible(above) or _minimized(above):
      continue
    rect = w.RECT()
    if not _get_window_rect(above, ctypes.byref(rect)):
      continue
    if max(left, rect.left) >= min(right, rect.right) or max(top, rect.top) >= min(bottom, rect.bottom):
      continue
    if _taskbar_preview(above) and _cloaked(above) is not True:
      last_cover = "preview " + _describe(above)
      # Take the pointer off the taskbar so the preview is not shown again, then hide it.
      _bind("SetCursorPos", w.BOOL, ctypes.c_int, ctypes.c_int)(
        left + round((right - left) * 0.08), top + round((bottom - top) * 0.13)
      )
      return bool(_bind("ShowWindowAsync", w.BOOL, w.HWND, ctypes.c_int)(above, 0))  # SW_HIDE
    if _stray_cover(above) and _cloaked(above) is not True:
      last_cover = "cover " + _describe(above)
      return bool(_bind("ShowWindowAsync", w.BOOL, w.HWND, ctypes.c_int)(above, 6))  # SW_MINIMIZE
  return False


def activate_window(hwnd: int) -> bool:
  """响应面板上的返回按钮。Windows 可以拒绝前台切换。"""
  if not _visible(hwnd):
    return False
  if _minimized(hwnd):
    _bind("ShowWindowAsync", w.BOOL, w.HWND, ctypes.c_int)(hwnd, 9)  # SW_RESTORE
  return is_foreground(hwnd) or bool(_bind("SetForegroundWindow", w.BOOL, w.HWND)(hwnd))


def _describe(hwnd: int) -> str:
  title = ctypes.create_unicode_buffer(128)
  class_name = ctypes.create_unicode_buffer(128)
  _get_title(hwnd, title, len(title))
  _get_class(hwnd, class_name, len(class_name))
  rect = w.RECT()
  _get_window_rect(hwnd, ctypes.byref(rect))
  return (f"hwnd={hwnd} exe={_window_executable(hwnd)} class={class_name.value} title={title.value[:40]!r} "
          f"rect=({rect.left},{rect.top},{rect.right},{rect.bottom})")


def foreground_report(hwnd: int) -> str:
  """Name the foreground window and the windows of other processes lying over the board."""
  foreground = _foreground()
  root = _ancestor(foreground, 2) if foreground else None
  parts = ["foreground=[" + (_describe(root) if root else "none") + "]"]
  bounds = client_bounds(hwnd)
  above = hwnd
  for _ in range(256):
    above = _get_window(above, 3)  # GW_HWNDPREV
    if not above or bounds is None or len(parts) >= 4:
      break
    if (not _visible(above) or _minimized(above) or _cloaked(above) is True
        or _process_id(above) == _process_id(hwnd)):
      continue
    rect = w.RECT()
    left, top, right, bottom = bounds.bbox
    if (_get_window_rect(above, ctypes.byref(rect)) and max(left, rect.left) < min(right, rect.right)
        and max(top, rect.top) < min(bottom, rect.bottom)):
      parts.append("over_board=[" + _describe(above) + "]")
  return " ".join(parts)


def force_foreground(hwnd: int) -> bool:
  """Activate the board even while Windows holds the foreground lock for another thread."""
  if activate_window(hwnd) and is_foreground(hwnd):
    return True
  if not _visible(hwnd):
    return False
  foreground = _foreground()
  current = _kernel32.GetCurrentThreadId()
  other = _window_pid(foreground, None) if foreground else 0
  attach = _bind("AttachThreadInput", w.BOOL, w.DWORD, w.DWORD, w.BOOL)
  attached = bool(other and other != current and attach(current, other, True))
  try:
    _bind("BringWindowToTop", w.BOOL, w.HWND)(hwnd)
    _bind("SetForegroundWindow", w.BOOL, w.HWND)(hwnd)
  finally:
    if attached:
      attach(current, other, False)
  return is_foreground(hwnd)


def _integrity(process: int) -> int | None:
  token = w.HANDLE()
  if not _advapi32.OpenProcessToken(process, 0x0008, ctypes.byref(token)):  # TOKEN_QUERY
    return None
  try:
    size = w.DWORD()
    _advapi32.GetTokenInformation(token, 25, None, 0, ctypes.byref(size))  # TokenIntegrityLevel
    if not size.value:
      return None
    buffer = ctypes.create_string_buffer(size.value)
    if not _advapi32.GetTokenInformation(token, 25, buffer, len(buffer), ctypes.byref(size)):
      return None
    sid = ctypes.c_void_p.from_buffer(buffer).value
    count = _advapi32.GetSidSubAuthorityCount(sid)[0]
    return _advapi32.GetSidSubAuthority(sid, count - 1)[0]
  finally:
    _kernel32.CloseHandle(token)


def process_start_tick(pid: int) -> int | None:
  handle = _kernel32.OpenProcess(0x1000, False, pid)
  if not handle:
    return None
  try:
    times = (ctypes.c_uint64 * 4)()
    query = _kernel32.GetProcessTimes
    query.argtypes = (w.HANDLE, w.LPVOID, w.LPVOID, w.LPVOID, w.LPVOID)
    if query(handle, *(ctypes.byref(times, i * 8) for i in range(4))):
      return times[0]
  finally:
    _kernel32.CloseHandle(handle)
  return None


def input_allowed(hwnd: int) -> bool | None:
  """判断 Windows UIPI 是否允许输入，无法读取完整性级别时返回 None。"""
  pid = w.DWORD()
  if not _window_pid(hwnd, ctypes.byref(pid)):
    return None
  target = _kernel32.OpenProcess(0x1000, False, pid)
  if not target:
    return None
  try:
    target_level = _integrity(target)
    own_level = _integrity(_kernel32.GetCurrentProcess())
  finally:
    _kernel32.CloseHandle(target)
  if target_level is None or own_level is None:
    return None
  return own_level >= target_level


def _desktop_rgb(bounds: Bounds) -> np.ndarray | None:
  try:
    with ImageGrab.grab(bbox=bounds.bbox, all_screens=True, include_layered_windows=False) as image:
      return np.asarray(image)
  except OSError:
    return None


def capture(hwnd: int) -> Capture | None:
  """抓取前台客户区，叠层通过 WDA_EXCLUDEFROMCAPTURE 排除。"""
  bounds = client_bounds(hwnd)
  if bounds is None or not is_foreground(hwnd):
    return None
  rgb = _desktop_rgb(bounds)
  if rgb is None or client_bounds(hwnd) != bounds or not is_foreground(hwnd):
    return None
  return Capture(bounds, rgb)


def _cloaked(hwnd: int) -> bool | None:
  flag = w.DWORD()
  status = _dwm_window_attribute(hwnd, 14, ctypes.byref(flag), ctypes.sizeof(flag))  # DWMWA_CLOAKED
  return bool(flag.value) if status == 0 else None


def _monitor_info(monitor: int | None) -> _MonitorInfo | None:
  info = _MonitorInfo(cbSize=ctypes.sizeof(_MonitorInfo))
  return info if monitor and _get_monitor_info(monitor, ctypes.byref(info)) else None


def monitor_work_area(bounds: Bounds | None) -> tuple[Bounds | None, bool]:
  """返回棋盘所在显示器的工作区，无棋盘时使用主显示器。"""
  monitor = _monitor_from_rect(ctypes.byref(w.RECT(*bounds.bbox)), 0) if bounds else None
  anchored = bool(monitor)
  if not monitor:
    monitor = _monitor_from_point(w.POINT(0, 0), 1)  # MONITOR_DEFAULTTOPRIMARY
  info = _monitor_info(monitor)
  if info is None:
    return None, False
  area = info.rcWork
  return Bounds(area.left, area.top, area.right - area.left, area.bottom - area.top), anchored


def _on_one_monitor(bounds: Bounds) -> bool:
  client = w.RECT(*bounds.bbox)
  monitor = _monitor_from_rect(ctypes.byref(client), 0)  # MONITOR_DEFAULTTONULL
  info = _monitor_info(monitor)
  if info is None:
    return False
  area = info.rcMonitor
  return (
    area.left <= client.left < client.right <= area.right
    and area.top <= client.top < client.bottom <= area.bottom
  )


def _capture_excluded(hwnd: int) -> bool:
  affinity = w.DWORD()
  return (
    _process_id(hwnd) == os.getpid()
    and bool(_get_affinity(hwnd, ctypes.byref(affinity)))
    and affinity.value == 0x11  # WDA_EXCLUDEFROMCAPTURE
  )


def _unobstructed_client(hwnd: int, bounds: Bounds, overlay_hwnd: int | None, *, external_only=False) -> bool:
  left, top, right, bottom = bounds.bbox
  seen = {hwnd}
  above = hwnd
  for _ in range(256):
    ctypes.set_last_error(0)
    above = _get_window(above, 3)  # GW_HWNDPREV
    if not above:
      return ctypes.get_last_error() == 0
    if above in seen:
      return False
    seen.add(above)
    if not _visible(above) or _minimized(above) or _cloaked(above) is True:
      continue
    if above == overlay_hwnd and _capture_excluded(above):
      continue
    if external_only and _process_id(above) == _process_id(hwnd):
      continue
    # 使用包含非客户区的外框，连可见对话框边缘也不能进入抓图范围。
    rect = w.RECT()
    if not _get_window_rect(above, ctypes.byref(rect)):
      return False
    if max(left, rect.left) < min(right, rect.right) and max(top, rect.top) < min(
      bottom, rect.bottom
    ):
      return False
  return False


def capture_behind_panel(
  hwnd: int,
  panel_hwnd: int,
  *,
  overlay_hwnd: int | None = None,
) -> Capture | None:
  """同进程控制面板在前台时，只读取无遮挡的完整 QQ 客户区。"""
  if hwnd == panel_hwnd or _foreground() != panel_hwnd or _process_id(panel_hwnd) != os.getpid():
    return None
  bounds = client_bounds(hwnd)
  if bounds is None:
    return None

  def exposed():
    return (
      _foreground() == panel_hwnd
      and _process_id(panel_hwnd) == os.getpid()
      and client_bounds(hwnd) == bounds
      and _cloaked(hwnd) is False
      and _on_one_monitor(bounds)
      and _unobstructed_client(hwnd, bounds, overlay_hwnd)
    )

  if not exposed():
    return None
  rgb = _desktop_rgb(bounds)
  if rgb is None or rgb.shape[:2] != (bounds.height, bounds.width) or not exposed():
    return None
  return Capture(bounds, rgb)


def capture_with_owned_dialog(hwnd: int) -> tuple[Capture, int] | None:
  """前台有重叠的同进程原生弹窗时，抓取棋盘客户区的合成画面。"""
  dialog = _foreground_dialog(hwnd)
  if dialog is None:
    return None
  bounds, popup = client_bounds(hwnd), client_bounds(dialog)
  if bounds is None or popup is None:
    return None
  left, top, right, bottom = bounds.bbox
  x1, y1, x2, y2 = popup.bbox
  if max(left, x1) >= min(right, x2) or max(top, y1) >= min(bottom, y2):
    return None
  rgb = _desktop_rgb(bounds)
  if (
    rgb is None
    or client_bounds(hwnd) != bounds
    or client_bounds(dialog) != popup
    or _foreground_dialog(hwnd) != dialog
  ):
    return None
  return Capture(bounds, rgb), dialog


def _own_popup_active(hwnd: int, active: int) -> bool:
  """The board's hover tooltip can keep the activation; the board under it still takes every click."""
  return bool(_tooltip(active) and hwnd in _same_process_owners(active))


def _normal_click_state(hwnd: int) -> bool:
  info = _GuiThreadInfo(cbSize=ctypes.sizeof(_GuiThreadInfo))
  if not _get_gui_thread(0, ctypes.byref(info)):
    return False
  active = _ancestor(info.hwndActive, 2) if info.hwndActive else None
  if not active or active != hwnd and active not in _same_process_owners(hwnd) and not _own_popup_active(hwnd, active):
    return False
  if info.hwndCapture and _ancestor(info.hwndCapture, 2) != hwnd:
    return False
  # GUI_INMOVESIZE、GUI_INMENUMODE、GUI_SYSTEMMENUMODE、GUI_POPUPMENUMODE。
  return not (info.flags & 0x001E or info.hwndMenuOwner or info.hwndMoveSize)


def _screen_point(bounds: Bounds, point: tuple[int, int]) -> w.POINT | None:
  x, y = map(round, point)
  if not (0 <= x < bounds.width and 0 <= y < bounds.height):
    return None
  return w.POINT(bounds.left + x, bounds.top + y)


def _current_client_point(hwnd: int, bounds: Bounds, point: w.POINT) -> bool:
  left, top, right, bottom = bounds.bbox
  if not (left <= point.x < right and top <= point.y < bottom):
    return False
  if client_bounds(hwnd) != bounds:
    return False
  hit = _at_point(point)
  root = _ancestor(hit, 2) if hit else None
  # The board's hover tooltip passes clicks through to the board, yet it answers the hit test here.
  own = root == hwnd or bool(root and _tooltip(root) and hwnd in _same_process_owners(root))
  return own and is_foreground(hwnd)


def owned_window_at(owner: int, bounds: Bounds, point: tuple[int, int]) -> tuple[int, Bounds, tuple[int, int]] | None:
  """The owner's own notice lying over one of its points, with that point in the notice's coordinates."""
  target = _screen_point(bounds, point)
  hit = _at_point(target) if target is not None else None
  root = _ancestor(hit, 2) if hit else None
  if not root or root == owner or owner not in _same_process_owners(root) or _tooltip(root):
    return None
  inner = client_bounds(root)
  if inner is None:
    return None
  return root, inner, (target.x - inner.left, target.y - inner.top)


def hit_report(hwnd: int, bounds: Bounds, point: tuple[int, int]) -> str:
  """Name the window under a board point, for the log of a click that was not allowed."""
  target = _screen_point(bounds, point)
  hit = _at_point(target) if target is not None else None
  root = _ancestor(hit, 2) if hit else None
  info = _GuiThreadInfo(cbSize=ctypes.sizeof(_GuiThreadInfo))
  _get_gui_thread(0, ctypes.byref(info))
  return "hit=[%s] board_foreground=%s bounds_current=%s click_state=%s active=%s capture=%s flags=%s button_down=%s target=%s" % (
    _describe(root) if root else None, is_foreground(hwnd), client_bounds(hwnd) == bounds, _normal_click_state(hwnd),
    _describe(info.hwndActive) if info.hwndActive else None, info.hwndCapture, info.flags, bool(_key_state(1) & 0x8000),
    (target.x, target.y) if target is not None else None)


def _can_submit_pointer(hwnd: int, bounds: Bounds, point: w.POINT) -> bool:
  return (
    _normal_click_state(hwnd)
    and _current_client_point(hwnd, bounds, point)
    and not (_key_state(1) & 0x8000)
  )


def _move_event(point: w.POINT) -> _Input | None:
  # SendInput 把虚拟桌面坐标归一到 0~65535。补半个像素可避免截断落在相邻像素。
  left, top, width, height = (_metric(index) for index in (76, 77, 78, 79))
  if not (left <= point.x < left + width and top <= point.y < top + height):
    return None
  x = int((point.x - left + 0.5) * 65536 / width)
  y = int((point.y - top + 0.5) * 65536 / height)
  return _Input(0, _MouseInput(dx=x, dy=y, dwFlags=0xC001))


last_click_block = ""


class ClickResult(Enum):
  """Windows 输入队列的提交结果。"""

  BLOCKED = "blocked"
  PARTIAL = "partial"
  QUEUED = "queued"


def submit_client_click(
  hwnd: int,
  expected_bounds: Bounds,
  point: tuple[int, int],
  *,
  right_button: bool = False,
) -> ClickResult:
  """检查前台和落点后提交左击，返回输入队列结果。"""
  global last_click_block
  target = _screen_point(expected_bounds, point)
  if target is None or (motion := _move_event(target)) is None:
    last_click_block = "point_outside point=%s bounds=%s" % (point, expected_bounds)
    return ClickResult.BLOCKED
  events = (_Input * 3)(
    motion,
    _Input(0, _MouseInput(dwFlags=0x0008 if right_button else 0x0002)),
    _Input(0, _MouseInput(dwFlags=0x0010 if right_button else 0x0004)),
  )
  if not _can_submit_pointer(hwnd, expected_bounds, target):
    hit = _at_point(target)
    last_click_block = "state click_state=%s point_current=%s button_down=%s hwnd=%s hit=%s hit_root=%s fg=%s fg_root=%s bounds=%s now=%s" % (
      _normal_click_state(hwnd), _current_client_point(hwnd, expected_bounds, target), bool(_key_state(1) & 0x8000),
      hwnd, hit, _ancestor(hit, 2) if hit else None, _foreground(), _ancestor(_foreground(), 2) if _foreground() else None,
      expected_bounds, client_bounds(hwnd))
    return ClickResult.BLOCKED
  hit = _at_point(target)
  root = _ancestor(hit, 2) if hit else None
  # Hold the button like a hand does. QQ reads the button once per drawn frame, and a press and
  # release queued in the same instant went unseen whenever the VM drew slowly (2026-12-16: pieces
  # framed by the pointer's hover never started to blink after the click).
  sent = _send_input(2, events, ctypes.sizeof(_Input))
  released = 0
  if sent == 2:
    time.sleep(0.06)
    released = _send_input(1, ctypes.byref(events[2]), ctypes.sizeof(_Input))
  # A click accepted through a window other than the board itself names that window for the log.
  last_click_block = "sent=%s" % (sent + released) + ("" if root == hwnd else " through=[%s]" % (_describe(root) if root else None))
  if sent == 2 and released != 1:
    _send_input(1, ctypes.byref(events[2]), ctypes.sizeof(_Input))
    return ClickResult.PARTIAL
  return ClickResult.QUEUED if sent == 2 else ClickResult.BLOCKED


def scroll_client(hwnd: int, bounds: Bounds, point: tuple[int, int], delta: int) -> bool:
  target = _screen_point(bounds, point)
  if (
    target is None
    or (move := _move_event(target)) is None
    or not _can_submit_pointer(hwnd, bounds, target)
  ):
    return False
  events = (_Input * 2)(move, _Input(0, _MouseInput(mouseData=delta & 0xFFFFFFFF, dwFlags=0x0800)))
  return _send_input(2, events, ctypes.sizeof(_Input)) == 2


def board_player_menu(hwnd):
  """Read the first displayed label of the game's own standard popup menu."""
  menu = _bind("FindWindowW", w.HWND, w.LPCWSTR, w.LPCWSTR)("#32768", None)
  if not menu or not _visible(menu) or _process_id(menu) != _process_id(hwnd):
    return None

  class BarInfo(ctypes.Structure):
    _fields_ = [
      ("size", w.DWORD),
      ("bounds", w.RECT),
      ("handle", w.HANDLE),
      ("window", w.HWND),
      ("flags", w.DWORD),
    ]

  info = BarInfo()
  info.size = ctypes.sizeof(info)
  if not _bind(
    "GetMenuBarInfo", w.BOOL, w.HWND, ctypes.c_long, ctypes.c_long, ctypes.POINTER(BarInfo)
  )(menu, -4, 0, ctypes.byref(info)):
    return None
  label = ctypes.create_unicode_buffer(256)
  _bind("GetMenuStringW", ctypes.c_int, w.HANDLE, w.UINT, w.LPWSTR, ctypes.c_int, w.UINT)(
    info.handle, 0, label, len(label), 0x400
  )
  return menu, label.value


def close_board_menu(hwnd, menu):
  current = board_player_menu(hwnd)
  if current and current[0] == menu:
    post = _bind("PostMessageW", w.BOOL, w.HWND, w.UINT, w.WPARAM, w.LPARAM)
    post(hwnd, 0x001F, 0, 0)  # WM_CANCELMODE terminates the owner's menu loop.
    if _visible(menu) and _process_id(menu) == _process_id(hwnd):
      post(menu, 0x100, 0x1B, 0)
    deadline = time.monotonic() + 0.45
    while _visible(menu) and _process_id(menu) == _process_id(hwnd):
      if time.monotonic() >= deadline:
        return False
      time.sleep(0.015)
    return True
  return False


def move_client_pointer(hwnd: int, expected_bounds: Bounds, point: tuple[int, int]) -> bool:
  """在前台客户区提交鼠标移动，返回是否入队。"""
  target = _screen_point(expected_bounds, point)
  if target is None or (motion := _move_event(target)) is None:
    return False
  if not _can_submit_pointer(hwnd, expected_bounds, target):
    return False
  return _send_input(1, ctypes.byref(motion), ctypes.sizeof(_Input)) == 1


def pointer_at_client_point(hwnd: int, expected_bounds: Bounds, point: tuple[int, int]) -> bool:
  """确认鼠标已到达同一前台客户区中的指定位置，允许两像素偏差。"""
  target = _screen_point(expected_bounds, point)
  cursor = w.POINT()
  return (
    target is not None
    and bool(_get_cursor(ctypes.byref(cursor)))
    and max(abs(cursor.x - target.x), abs(cursor.y - target.y)) <= 2
    and _current_client_point(hwnd, expected_bounds, cursor)
  )


def click_client(hwnd: int, expected_bounds: Bounds, point: tuple[int, int]) -> bool:
  """完整的左击已入队时返回 True。"""
  return submit_client_click(hwnd, expected_bounds, point) is ClickResult.QUEUED


class Hotkeys:
  """轮询 F8/F9/F10 的按下沿，避免按住时反复触发。"""

  def __init__(self) -> None:
    self._held = {key for key in (0x77, 0x78, 0x79) if _key_state(key) & 0x8000}

  def poll(self) -> tuple[str, ...]:
    pressed = []
    held = set()
    for key, action in ((0x77, "toggle"), (0x78, "reset"), (0x79, "quit")):
      state = _key_state(key)
      if state & 0x8000:
        held.add(key)
      if state & 0x8001 and key not in self._held:
        pressed.append(action)
    self._held = held
    return tuple(pressed)
