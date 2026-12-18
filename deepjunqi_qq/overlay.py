"""显示在 QQ 客户区上的穿透式模型叠层。"""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes as w
from math import ceil
from typing import Literal

from .evaluation import draw_outcome_bar
from .windows import Bounds, _ancestor, _bind, client_bounds, monitor_work_area

OverlayState = Literal["normal", "idle", "warning", "error"]
_PALETTES = {
  "normal": ("#0c1720", "#314853", "#5cece3"),
  "idle": ("#16212b", "#435667", "#c5d3de"),
  "warning": ("#302317", "#845d36", "#ffd088"),
  "error": ("#341c24", "#914e5d", "#ffadb5"),
}


class Overlay:
  def __init__(self) -> None:
    import tkinter as tk

    self._root = tk.Tk()
    self._root.withdraw()
    self._root.overrideredirect(True)
    self._transparent = "#ff00ff"
    self._root.wm_attributes("-transparentcolor", self._transparent)
    self._canvas = tk.Canvas(self._root, bg=self._transparent, borderwidth=0, highlightthickness=0)
    self._canvas.pack(fill="both", expand=True)
    self._root.update_idletasks()

    # Tk 在 Windows 上另有一个顶层包装窗口。设置包装窗口的原生样式。
    self._hwnd = _ancestor(self._root.winfo_id(), 2)
    if not self._hwnd:
      self._root.destroy()
      raise RuntimeError("未能创建叠层窗口")
    long_ptr = ctypes.c_ssize_t
    suffix = "LongPtrW" if ctypes.sizeof(long_ptr) == 8 else "LongW"
    get_style = _bind("GetWindow" + suffix, long_ptr, w.HWND, ctypes.c_int)
    set_style = _bind("SetWindow" + suffix, long_ptr, w.HWND, ctypes.c_int, long_ptr)
    styles = 0x080800A0  # NOACTIVATE | LAYERED | TOOLWINDOW | TRANSPARENT
    set_style(self._hwnd, -20, (get_style(self._hwnd, -20) | styles) & ~0x00040000)
    self._set_pos = _bind(
      "SetWindowPos",
      w.BOOL,
      w.HWND,
      w.HWND,
      ctypes.c_int,
      ctypes.c_int,
      ctypes.c_int,
      ctypes.c_int,
      w.UINT,
    )
    show_window = _bind("ShowWindow", w.BOOL, w.HWND, ctypes.c_int)
    self._root.deiconify()
    self._root.update_idletasks()
    show_window(self._hwnd, 0)
    # 桌面合成后仅排除 layered 窗口不足以避免把叠层识别成棋盘内容。
    set_affinity = _bind("SetWindowDisplayAffinity", w.BOOL, w.HWND, w.DWORD)
    if sys.getwindowsversion().build < 19041 or not set_affinity(self._hwnd, 0x11):
      self._root.destroy()
      raise RuntimeError("无法将模型叠层排除在抓图之外，需要 Windows 10 2004 或更新版本")
    self._bounds: Bounds | None = None
    self._content: tuple | None = None
    self._standby_height = 0

  @property
  def hwnd(self) -> int:
    return self._hwnd

  def draw(
    self,
    bounds: Bounds,
    *,
    status: str,
    lines=(),
    source: tuple[int, int] | None = None,
    destination: tuple[int, int] | None = None,
    skip: tuple[int, int] | None = None,
    alternatives=(),
    state: OverlayState = "normal",
    evaluation: str = "",
    outcome: tuple[float, float, float] | None = None,
  ) -> None:
    """在客户区局部像素坐标绘制走法，随客户区移动及调整大小。"""
    lines = tuple(lines)
    alternatives = tuple(alternatives)
    content = (
      "board",
      bounds.width,
      bounds.height,
      status,
      lines,
      source,
      destination,
      skip,
      alternatives,
      state,
      evaluation,
      outcome,
    )
    if self._content != content:
      self._render(
        bounds, status, lines, source, destination, skip, alternatives, state, evaluation, outcome
      )
      self._content = content

    self._place(bounds)

  def standby(
    self,
    bounds: Bounds | None,
    *,
    status: str,
    lines=(),
    state: OverlayState = "idle",
    evaluation: str = "",
    outcome: tuple[float, float, float] | None = None,
  ) -> None:
    """只显示状态卡片，优先放在 QQ 客户区原有状态区域。"""
    area, anchored = self._work_area(bounds)
    scale = (
      self._board_scale(bounds) if anchored and bounds else self._root.winfo_fpixels("1i") / 96
    )
    width = min(round(294 * scale) + 2, area.width)
    lines = tuple(lines)
    content = "standby", width, scale, status, lines, state, evaluation, outcome
    if self._content != content:
      self._canvas.delete("all")
      bottom = self._draw_card(1, 1, width - 2, scale, status, lines, state, evaluation, outcome)
      self._standby_height = ceil(bottom) + 2
      self._content = content

    if anchored and bounds:
      x, y = bounds.left + round(14 * scale), bounds.top + round(70 * scale)
    else:
      margin = round(16 * scale)
      x, y = area.left + margin, area.top + margin
    height = min(area.height, self._standby_height)
    x = min(max(x, area.left), area.left + area.width - width)
    y = min(max(y, area.top), area.top + area.height - height)
    self._place(Bounds(x, y, width, height))

  def _work_area(self, bounds: Bounds | None) -> tuple[Bounds, bool]:
    area, anchored = monitor_work_area(bounds)
    if area is not None:
      return area, anchored
    return Bounds(0, 0, self._root.winfo_screenwidth(), self._root.winfo_screenheight()), False

  @staticmethod
  def _board_scale(bounds: Bounds) -> float:
    return min(1.6, max(0.70, min(bounds.width / 1200, bounds.height / 860)))

  def _place(self, bounds: Bounds) -> None:
    if self._bounds != bounds or client_bounds(self._hwnd) != bounds:
      # SetWindowPos 接受负数屏幕坐标，覆盖位于主屏左侧或上方的副屏。
      if self._set_pos(
        self._hwnd,
        -1,
        bounds.left,
        bounds.top,
        bounds.width,
        bounds.height,
        0x0050,
      ):  # SWP_SHOWWINDOW | SWP_NOACTIVATE
        self._bounds = bounds

  def _render(
    self, bounds, status, lines, source, destination, skip, alternatives, state, evaluation, outcome
  ) -> None:
    canvas = self._canvas
    canvas.delete("all")
    scale = self._board_scale(bounds)
    ink, ice = "#0c1720", "#5cece3"
    for start, end in alternatives[:3]:
      canvas.create_line(*start, *end, width=2, dash=(5, 5), fill="#a7c5d6", arrow="last")
    if source is not None and destination is not None:
      arrow = tuple(round(size * scale) for size in (17, 21, 7))
      canvas.create_line(
        *source, *destination, width=9 * scale, fill=ink, arrow="last", arrowshape=arrow
      )
      canvas.create_line(
        *source, *destination, width=4 * scale, fill=ice, arrow="last", arrowshape=arrow
      )
      for index, (x, y) in enumerate((source, destination)):
        radius = (13 + 3 * index) * scale
        coords = (x - radius, y - radius, x + radius, y + radius)
        canvas.create_oval(*coords, width=5 * scale, outline=ink)
        canvas.create_oval(*coords, width=2 * scale, outline=ice)
    if skip is not None:
      x, y = skip
      coords = (x - 48 * scale, y - 16 * scale, x + 48 * scale, y + 16 * scale)
      canvas.create_rectangle(*coords, width=6 * scale, outline=ink)
      canvas.create_rectangle(*coords, width=3 * scale, outline="#ffd46c")
      canvas.create_text(
        x,
        y - 32 * scale,
        text="模型建议跳过",
        fill="#ffd46c",
        font=("Microsoft YaHei UI", -round(15 * scale), "bold"),
      )

    x, y = round(14 * scale), round(70 * scale)
    panel_width = min(round(294 * scale), bounds.width - x - 8)
    if panel_width > 34:
      self._draw_card(x, y, panel_width, scale, status, lines, state, evaluation, outcome)

  def _draw_card(
    self, x, y, panel_width, scale, status, lines, state, evaluation, outcome
  ) -> float:
    canvas = self._canvas
    background, border, accent = _PALETTES[state]
    font_size = round(14 * scale)
    text = canvas.create_text(
      x + 13 * scale,
      y + 9 * scale,
      text=status,
      fill=accent,
      anchor="nw",
      width=panel_width - 23 * scale,
      font=("Microsoft YaHei UI", -font_size, "bold"),
    )
    bottom = canvas.bbox(text)[3]
    if evaluation:
      label = canvas.create_text(
        x + 13 * scale,
        bottom + 5 * scale,
        text=evaluation,
        fill="#eaf2f7",
        anchor="nw",
        width=panel_width - 23 * scale,
        font=("Microsoft YaHei UI", -round(12 * scale), "bold"),
      )
      bottom = canvas.bbox(label)[3]
      if outcome is not None:
        bottom += round(4 * scale)
        height = max(8, round(12 * scale))
        draw_outcome_bar(
          canvas, x + 13 * scale, bottom, round(panel_width - 25 * scale), height, outcome
        )
        bottom += height
    if lines:
      detail = canvas.create_text(
        x + 13 * scale,
        bottom + 5 * scale,
        text="\n".join(lines),
        fill="#e3edf0",
        anchor="nw",
        width=panel_width - 23 * scale,
        font=("Microsoft YaHei UI", -round(12 * scale)),
      )
      bottom = canvas.bbox(detail)[3]
    bottom += 8 * scale
    panel = canvas.create_rectangle(
      x, y, x + panel_width, bottom, fill=background, outline=border, width=1
    )
    canvas.tag_lower(panel, text)
    canvas.create_rectangle(x, y, x + 3 * scale, bottom, fill=accent, outline="")
    return bottom

  def update(self) -> None:
    self._root.update()

  def open_controls(self, mode, *, coordinated=False):
    from .control_panel import ControlPanel

    return ControlPanel(self._root, mode, coordinated=coordinated)

  def close(self) -> None:
    self._root.destroy()
