"""异步保存故障前后可见的 QQ 棋盘和对应识别证据。"""

from __future__ import annotations

import json
import sys
import time
import zlib
from collections import deque
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Lock, Thread
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np
from PIL import Image

if TYPE_CHECKING:
  from .vision import Frame
  from .windows import Capture


_ROLL_SECONDS = 1.0
_RING_BYTES = 48 * 1024 * 1024
_WRITE_BYTES = 72 * 1024 * 1024


@dataclass
class _Picture:
  number: int
  rgb: np.ndarray
  queued: bool = False

  @property
  def path(self) -> str:
    return f"frames/{self.number:08d}.png"


@dataclass(frozen=True)
class _Sample:
  when: float
  state: dict
  picture: _Picture | None

  @property
  def key(self) -> tuple:
    return self.state, self.picture.number if self.picture else None


@dataclass
class _Episode:
  number: int
  issue: str
  reason: str
  started: float
  recovered: float | None = None
  last: tuple | None = None
  last_progress: tuple | None = None
  last_saved: float = float("-inf")


class ScreenshotJournal:
  """每种故障分别归档，重复图片共用一个 PNG。"""

  def __init__(self, root: Path) -> None:
    wall = datetime.now(timezone.utc)
    self.session_path = Path(root) / f"session-{wall:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    self._wall = wall
    self._started = time.monotonic()
    self._history: deque[_Sample] = deque()
    self._history_bytes = 0
    self._episodes: dict[str, _Episode] = {}
    self._last_picture: _Picture | None = None
    self._fingerprint: tuple | None = None
    self._picture_count = 0
    self._episode_count = 0
    self._last_sample: _Sample | None = None
    self._closed = False
    self._failed = False
    self._queue: Queue[tuple[dict, np.ndarray | None] | None] = Queue(maxsize=512)
    self._queue_lock = Lock()
    self._pending_bytes = 0
    self._dropped = 0
    self._worker: Thread | None = None

  def record(
    self,
    shot: Capture | None,
    *,
    frame: Frame | None = None,
    window: int | None = None,
    timestamp: float | None = None,
    source: str | None = None,
    issues: Mapping[str, str] | None = None,
    obs_step: int | None = None,
    obs_reason: str | None = None,
  ) -> None:
    """从每次轮询提供的图像和观测取证，timestamp 使用单调秒。"""
    if self._closed or self._failed:
      return
    now = time.monotonic() if timestamp is None else timestamp
    state = dict(
      window=window,
      source=source,
      captured=shot is not None,
      bounds=asdict(shot.bounds) if shot is not None else None,
      obs_step=obs_step,
      obs_reason=obs_reason,
      frame=None,
    )
    if frame is not None:
      state["frame"] = dict(
        step=frame.step,
        reliable=frame.reliable,
        turn=frame.turn,
        my_turn=frame.my_turn,
        spectating=frame.spectating,
        setting_up=frame.setting_up,
        setup_editable=frame.setup_editable,
        match_started=frame.match_started,
        hud_visible=getattr(frame, "hud_visible", None),
        skip_visible=getattr(frame, "skip_visible", None),
        red=frame.red,
        yellow=frame.yellow,
        arrow_directions=frame.arrow_directions,
        selected=frame.selected,
        owners=frame.owners,
        kinds=frame.kinds,
      )
    sample = _Sample(now, state, self._picture(shot))
    self._last_sample = sample
    current = issues or {}
    for issue, episode in tuple(self._episodes.items()):
      if episode.recovered is not None and now - episode.recovered >= _ROLL_SECONDS:
        self._event(episode, sample, "end")
        del self._episodes[issue]
    for issue, reason in current.items():
      episode = self._episodes.get(issue)
      if episode is None:
        self._episode_count += 1
        episode = self._episodes[issue] = _Episode(self._episode_count, issue, reason, now)
        self._event(episode, sample, "start")
        for past in self._history:
          if now - _ROLL_SECONDS <= past.when < now:
            self._snapshot(episode, past, "pre", force=True)
        self._snapshot(episode, sample, "fault", force=True)
      elif episode.recovered is not None:
        episode.recovered = None
        episode.reason = reason
        self._event(episode, sample, "recurrence")
        self._snapshot(episode, sample, "fault", force=True)
      elif episode.reason != reason:
        episode.reason = reason
        self._event(episode, sample, "reason_changed")
        self._snapshot(episode, sample, "fault", force=True)
      else:
        self._snapshot(episode, sample, "fault")

    for issue, episode in self._episodes.items():
      if issue in current:
        continue
      if episode.recovered is None:
        episode.recovered = now
        self._event(episode, sample, "recovered")
        self._snapshot(episode, sample, "post", force=True)
      else:
        self._snapshot(episode, sample, "post")
    self._retain(sample)

  def _picture(self, shot: Capture | None) -> _Picture | None:
    if shot is None or shot.rgb.nbytes > _RING_BYTES:
      return None
    rgb = np.ascontiguousarray(shot.rgb)
    digest = rgb.shape, zlib.crc32(rgb)
    if digest != self._fingerprint:
      self._fingerprint = digest
      self._picture_count += 1
      self._last_picture = _Picture(self._picture_count, rgb.copy())
    return self._last_picture

  def _retain(self, sample: _Sample) -> None:
    if not self._history or self._history[-1].key != sample.key:
      self._history.append(sample)
      self._history_bytes += sample.picture.rgb.nbytes if sample.picture else 0
    while self._history and (
      self._history[0].when < sample.when - _ROLL_SECONDS
      or self._history_bytes > _RING_BYTES
      or len(self._history) > 24
    ):
      previous = self._history.popleft()
      self._history_bytes -= previous.picture.rgb.nbytes if previous.picture else 0
    if not self._history:
      self._history.append(sample)
      self._history_bytes = sample.picture.rgb.nbytes if sample.picture else 0

  def _snapshot(
    self, episode: _Episode, sample: _Sample, phase: str, *, force: bool = False
  ) -> None:
    state = sample.state
    frame = state["frame"] or {}
    progress = (
      state["captured"],
      state["source"],
      state["obs_step"],
      frame.get("step"),
      frame.get("reliable"),
    )
    if not force:
      if episode.last == sample.key:
        return
      late_fault = phase == "fault" and sample.when - episode.started > _ROLL_SECONDS
      if late_fault and progress == episode.last_progress:
        return
      if sample.picture is not None and sample.when - episode.last_saved < 0.25:
        return
    episode.last = sample.key
    episode.last_progress = progress
    episode.last_saved = sample.when
    self._event(episode, sample, "snapshot", phase=phase, picture=sample.picture)

  def _event(
    self, episode: _Episode, sample: _Sample, kind: str, *, phase=None, picture=None
  ) -> None:
    elapsed = sample.when - self._started
    entry = dict(
      event=kind,
      incident=episode.number,
      issue=episode.issue,
      reason=episode.reason,
      elapsed_s=round(elapsed, 6),
      **sample.state,
    )
    if phase is not None:
      entry["phase"] = phase
    self._submit(entry, picture)

  @staticmethod
  def _warn(message: str) -> None:
    with suppress(UnicodeError, OSError):
      print(message, file=sys.stderr, flush=True)

  def _submit(self, entry: dict, picture: _Picture | None) -> None:
    if self._failed:
      return
    if self._worker is None:
      self._worker = Thread(target=self._write, name="qq-screenshot-journal", daemon=True)
      self._worker.start()
    rgb = picture.rgb if picture and not picture.queued else None
    with self._queue_lock:
      if rgb is not None and self._pending_bytes + rgb.nbytes > _WRITE_BYTES:
        rgb = None
        entry["image_omitted"] = "writer_backlog"
      entry["png"] = picture.path if picture and (picture.queued or rgb is not None) else None
      if self._dropped:
        entry["dropped_records"] = self._dropped
      try:
        self._queue.put_nowait((entry, rgb))
      except Full:
        self._dropped += 1
        return
      self._dropped = 0
      if rgb is not None and picture is not None:
        picture.queued = True
        self._pending_bytes += rgb.nbytes

  def _write(self) -> None:
    try:
      (self.session_path / "frames").mkdir(parents=True)
      with (self.session_path / "incidents.jsonl").open("w", encoding="utf-8") as manifest:
        while (job := self._queue.get()) is not None:
          entry, rgb = job
          entry["time_utc"] = (self._wall + timedelta(seconds=entry["elapsed_s"])).isoformat(
            timespec="milliseconds",
          )
          if entry["png"] is not None:
            dest = self.session_path / entry["png"]
            self._write_image(entry, dest, rgb)
          manifest.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
          manifest.flush()
          if rgb is not None:
            with self._queue_lock:
              self._pending_bytes -= rgb.nbytes
    except (OSError, ValueError, TypeError) as error:
      self._failed = True
      self._warn(f"故障截图日志写入失败 · {error}")
      with self._queue_lock:
        with suppress(Empty):
          while True:
            self._queue.get_nowait()
        self._pending_bytes = 0

  def _write_image(self, entry: dict, dest: Path, rgb: np.ndarray | None) -> None:
    temporary = dest.with_suffix(".tmp")
    try:
      if rgb is not None:
        Image.fromarray(rgb).save(temporary, format="PNG", compress_level=3)
        temporary.replace(dest)
      elif not dest.is_file():
        entry["png"] = None
        entry["image_omitted"] = "prior_write_failed"
    except (OSError, ValueError) as error:
      with suppress(OSError):
        temporary.unlink(missing_ok=True)
      entry["png"] = None
      entry["image_omitted"] = str(error)
      self._warn(f"故障截图保存失败 · {error}")

  def close(self) -> None:
    """结束仍打开的事件并等待已排队的文件保存。"""
    if self._closed:
      return
    self._closed = True
    if self._last_sample is not None:
      for episode in self._episodes.values():
        self._event(episode, self._last_sample, "closed")
    if self._worker is not None:
      while self._worker.is_alive():
        try:
          self._queue.put(None, timeout=0.05)
          break
        except Full:
          continue
      self._worker.join()
    if self._dropped:
      self._warn(f"故障截图日志队列已满 · {self._dropped} 条记录未写入")
