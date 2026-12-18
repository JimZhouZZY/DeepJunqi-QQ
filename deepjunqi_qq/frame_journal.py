"""记录独立于棋局重建的屏幕识别结果。"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING, TextIO

if TYPE_CHECKING:
  from .vision import Frame


class FrameJournal:
  """将变动的原始观察附加到调用方打开的 UTF-8 JSONL 文件。"""

  def __init__(self, stream: TextIO) -> None:
    self._stream = stream
    self._start = time.monotonic()
    self._previous: dict | None = None

  def record(
    self,
    *,
    frame: Frame | None,
    window: int | None,
    foreground: bool,
    captured: bool,
    mode: str,
    source: str | None = None,
    obstruction: str | None = None,
    dialog_input: str | None = None,
    auto_enabled: bool | None = None,
    move_input: tuple[str, str, int, int] | None = None,
  ) -> None:
    observation = None
    if frame is not None:
      hud_visible = getattr(frame, "hud_visible", None)
      skip_visible = getattr(frame, "skip_visible", None)
      observation = dict(
        step=int(frame.step) if frame.step is not None else None,
        hud_visible=bool(hud_visible)
        if hud_visible is not None
        else (True if frame.step is not None else None),
        owners=tuple(map(int, frame.owners)),
        kinds=tuple(map(int, frame.kinds)),
        turn=int(frame.turn) if frame.turn is not None else None,
        my_turn=bool(frame.my_turn),
        skip_visible=bool(skip_visible)
        if skip_visible is not None
        else (True if frame.my_turn else None),
        spectating=bool(frame.spectating),
        setting_up=bool(frame.setting_up),
        setup_editable=bool(frame.setup_editable),
        match_started=bool(frame.match_started),
        reliable=bool(frame.reliable),
        board_reliable=frame.board_reliable,
        red=tuple(map(int, frame.red)),
        yellow=tuple(map(int, frame.yellow)),
        arrow_directions=frame.arrow_directions,
        selected=frame.selected,
      )
    state = dict(
      window=window,
      foreground=bool(foreground),
      captured=bool(captured),
      source=source,
      mode=mode,
      obstruction=obstruction,
      dialog_input=dialog_input,
      auto_enabled=auto_enabled,
      move_input=move_input,
      frame=observation,
    )
    if self._previous == state:
      return
    entry = dict(
      record_type="frame",
      time_utc=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
      elapsed_s=round(time.monotonic() - self._start, 6),
      **state,
    )
    self._stream.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
    self._stream.flush()
    self._previous = state
