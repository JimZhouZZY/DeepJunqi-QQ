"""QQ 棋盘助手的桌面控制面板。"""

import tkinter as tk
from collections import deque

from .evaluation import draw_outcome_bar
from .windows import Bounds, _ancestor, client_bounds, is_foreground


class ControlPanel:
  """显示桥接状态，将窗口操作交给运行循环处理。"""

  def __init__(self, master, mode: str, *, coordinated=False) -> None:
    self._coordinated = coordinated
    self._events: deque[str] = deque()
    self._view: tuple | None = None
    self._window = tk.Toplevel(master)
    self._window.withdraw()
    self._window.title("DeepJunqi 控制台")
    self._window.protocol("WM_DELETE_WINDOW", lambda: self._events.append("quit"))
    self._window.configure(bg="#141c24")
    self._window.geometry("+30+80")
    self._window.resizable(False, False)

    density = self._window.winfo_fpixels("1i") / 96
    pad = round(16 * density)
    wrap = round(336 * density)
    self._window.minsize(wrap + 2 * pad, 1)
    body = tk.Frame(self._window, bg="#141c24")
    body.pack(fill="both", expand=True, padx=pad, pady=pad)

    self._connection = tk.Label(
      body,
      anchor="w",
      bg="#141c24",
      font=("Microsoft YaHei UI", 11, "bold"),
    )
    self._connection.pack(fill="x", pady=(0, 10))

    modes = tk.Frame(body, bg="#141c24")
    if not coordinated:
      modes.pack(fill="x", pady=(0, 12))
    self._mode = tk.StringVar(master=self._window, value=mode)
    for col, (value, label) in enumerate(
      (("play", "实战"), ("spectator-model", "观战推理"), ("spectate", "观战识别"))
    ):
      modes.columnconfigure(col, weight=1, uniform="mode")
      radio = tk.Radiobutton(
        modes,
        text=label,
        value=value,
        variable=self._mode,
        indicatoron=False,
        command=lambda value=value: self._events.append(f"mode:{value}"),
        bg="#233141",
        fg="#edf3f6",
        selectcolor="#27645e",
        activebackground="#344961",
        activeforeground="#ffffff",
        font=("Microsoft YaHei UI", 10),
        borderwidth=0,
        relief="flat",
        highlightthickness=1,
        highlightcolor="#6ae3d5",
        highlightbackground="#141c24",
        cursor="hand2",
        pady=6,
      )
      radio.grid(row=0, column=col, sticky="ew", padx=(0 if col == 0 else 3, 0))

    status_box = tk.Frame(body, bg="#1b2835", padx=10, pady=8)
    status_box.pack(fill="x", pady=(0, 12))
    self._status = tk.Label(
      status_box,
      fg="#edf3f6",
      bg="#1b2835",
      anchor="w",
      justify="left",
      wraplength=wrap - 20,
      font=("Microsoft YaHei UI", 10, "bold"),
    )
    self._status.pack(fill="x")
    self._detail = tk.Label(
      status_box,
      fg="#b0c3ce",
      bg="#1b2835",
      anchor="nw",
      justify="left",
      wraplength=wrap - 20,
      height=2,
      font=("Microsoft YaHei UI", 9),
    )
    self._detail.pack(fill="x", pady=(3, 0))
    self._evaluation = tk.Label(
      status_box,
      fg="#6ae3d5",
      bg="#1b2835",
      anchor="w",
      justify="left",
      wraplength=wrap - 20,
      font=("Microsoft YaHei UI", 9, "bold"),
    )
    self._evaluation_bar = tk.Canvas(
      status_box,
      bg="#1b2835",
      width=wrap - 20,
      height=max(8, round(12 * density)),
      borderwidth=0,
      highlightthickness=0,
    )

    self._toggle = self._button(body, "开启自动走棋", "toggle")
    self._toggle.pack(fill="x", pady=(0, 8))
    self._formation = self._button(body, "换训练阵型", "formation")
    if not coordinated:
      self._formation.pack(fill="x", pady=(0, 8))
    actions = tk.Frame(body, bg="#141c24")
    actions.pack(fill="x")
    for col, (label, event) in enumerate(
      (("返回 QQ", "focus"), ("重新同步", "reset"), ("退出", "quit"))
    ):
      actions.columnconfigure(col, weight=1, uniform="action")
      self._button(actions, label, event).grid(
        row=0,
        column=col,
        sticky="ew",
        padx=(0 if col == 0 else 3, 0),
      )
    tk.Label(
      body,
      text=f"F8 {'房间协同' if coordinated else '自动走棋'}  ·  F9 重新同步  ·  F10 退出",
      bg="#141c24",
      fg="#b0c3ce",
      font=("Microsoft YaHei UI", 9),
      anchor="w",
    ).pack(fill="x", pady=(8, 0))
    self.update(mode=mode, auto=False, can_toggle=False, connected=False, status="等待 QQ 对局窗口")
    self._window.deiconify()

  def _button(self, parent, text: str, event: str) -> tk.Button:
    return tk.Button(
      parent,
      text=text,
      command=lambda: self._events.append(event),
      bg="#233141",
      fg="#edf3f6",
      activebackground="#344961",
      activeforeground="#ffffff",
      disabledforeground="#8599a5",
      font=("Microsoft YaHei UI", 10),
      relief="flat",
      borderwidth=0,
      highlightthickness=1,
      highlightcolor="#6ae3d5",
      highlightbackground="#141c24",
      cursor="hand2",
      pady=6,
    )

  def poll(self) -> tuple[str, ...]:
    actions = tuple(self._events)
    self._events.clear()
    return actions

  @property
  def hwnd(self) -> int | None:
    return _ancestor(self._window.winfo_id(), 2)

  def beside_board_in_foreground(self, bounds: Bounds) -> bool:
    """面板取得焦点且与棋盘分开时，保留棋盘上的走法提示。"""
    hwnd = self.hwnd
    panel = client_bounds(hwnd) if hwnd and is_foreground(hwnd) else None
    if panel is None:
      return False
    left, top, right, bottom = panel.bbox
    x1, y1, x2, y2 = bounds.bbox
    return right <= x1 or x2 <= left or bottom <= y1 or y2 <= top

  def update(
    self,
    *,
    mode: str,
    auto: bool,
    can_toggle: bool,
    connected: bool,
    status: str,
    detail: str = "",
    evaluation: str = "",
    outcome: tuple[float, float, float] | None = None,
    can_form: bool = False,
    forming: bool = False,
  ) -> None:
    view = mode, auto, can_toggle, connected, status, detail, evaluation, outcome, can_form, forming
    if view == self._view:
      return
    self._view = view
    if self._mode.get() != mode:
      self._mode.set(mode)
    self._connection.configure(
      text="●  已连接 QQ 棋盘" if connected else "○  等待 QQ 棋盘",
      fg="#6ae3d5" if connected else "#b0c3ce",
    )
    self._status.configure(text=status)
    self._detail.configure(text=detail)
    self._evaluation.configure(text=evaluation)
    if evaluation and not self._evaluation.winfo_manager():
      self._evaluation.pack(fill="x", pady=(4, 0))
    elif not evaluation and self._evaluation.winfo_manager():
      self._evaluation.pack_forget()
    bar = self._evaluation_bar
    bar.delete("all")
    if evaluation and outcome is not None:
      draw_outcome_bar(bar, 0, 0, int(bar.cget("width")), int(bar.cget("height")), outcome)
      if not bar.winfo_manager():
        bar.pack(fill="x", pady=(3, 0))
    elif bar.winfo_manager():
      bar.pack_forget()
    enabled = auto or can_toggle
    accent = "#ffd46c" if auto else "#6ae3d5"
    operation = "房间协同" if self._coordinated else "自动走棋"
    self._toggle.configure(
      text=f"暂停{operation}" if auto else f"开启{operation}",
      state="normal" if enabled else "disabled",
      bg=accent if enabled else "#233141",
      fg="#14282a",
      activebackground=accent,
      activeforeground="#14282a",
    )
    self._formation.configure(
      text="取消换阵型" if forming else "换训练阵型",
      command=lambda: self._events.append("formation_cancel" if forming else "formation"),
      state="normal" if can_form or forming else "disabled",
    )
