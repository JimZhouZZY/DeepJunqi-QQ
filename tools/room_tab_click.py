"""Runs on a client machine, in the signed-in user's desktop session: click the 场次选择 tab of the lobby.

move_room.py starts it through a scheduled task (clients.<member>.gui_task in host.json) because a program
started over SSH cannot reach the desktop. It writes what it did to %LOCALAPPDATA%\\DeepJunqi\\gui-helper.txt.
"""
import ctypes
import ctypes.wintypes as wintypes
import os
import time

LOBBY_TITLE, LOBBY_CLASS = "四国军棋", "GRootViewClass"
TAB = (75, 110)  # the 场次选择 tab, relative to the lobby window's top-left corner

user32 = ctypes.windll.user32
found = []


@ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
def _visit(hwnd, _):
  title, cls = ctypes.create_unicode_buffer(256), ctypes.create_unicode_buffer(128)
  user32.GetWindowTextW(hwnd, title, 256)
  user32.GetClassNameW(hwnd, cls, 128)
  if title.value == LOBBY_TITLE and cls.value == LOBBY_CLASS and user32.IsWindowVisible(hwnd):
    found.append(hwnd)
  return True


def main():
  user32.EnumWindows(_visit, 0)
  if not found:
    return "no lobby window"
  hwnd = found[0]
  if user32.IsIconic(hwnd):
    user32.ShowWindow(hwnd, 9)
  user32.SetForegroundWindow(hwnd)
  time.sleep(0.4)
  rect = wintypes.RECT()
  user32.GetWindowRect(hwnd, ctypes.byref(rect))
  x, y = rect.left + TAB[0], rect.top + TAB[1]
  user32.SetCursorPos(x, y)
  time.sleep(0.2)
  user32.mouse_event(2, 0, 0, 0, 0)
  time.sleep(0.06)
  user32.mouse_event(4, 0, 0, 0, 0)
  time.sleep(0.3)
  user32.SetCursorPos(rect.left + 700, rect.top + 60)
  return f"clicked {x},{y}"


if __name__ == "__main__":
  result = main()
  folder = os.path.join(os.environ["LOCALAPPDATA"], "DeepJunqi")
  os.makedirs(folder, exist_ok=True)
  with open(os.path.join(folder, "gui-helper.txt"), "w", encoding="utf-8") as handle:
    handle.write(result)
