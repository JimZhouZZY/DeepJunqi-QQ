"""读取训练阵型，规划 QQ 己方布阵的合法换位。"""

import json
from collections import deque
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from junqi import LAYOUT_SIZE, Kind, board, deployment_mask
from junqi.agent import HumanLayoutPolicy, setup_geometry

from deepjunqi_qq.import_layouts import decode_jql

_DEPLOYMENT = tuple(tuple(map(int, cells)) for cells in board()["deployment_cells"])
_RESTRICTED_ORDER = {Kind.FLAG: 0, Kind.MINE: 1, Kind.BOMB: 2}


def _json_training_layouts(raw):
  data = json.loads(raw)
  if not isinstance(data, dict) or data.get("split") != "train":
    raise ValueError("Expected train.json from the training formation library")
  return HumanLayoutPolicy.from_data(data).layouts


def load_training_layouts(path):
  """读取训练分组，返回按南席原生布阵格顺序排列的去重阵型。"""
  path = Path(path)
  if path.is_dir():
    train = path if path.name == "train" else path / "train"
    layouts = [decode_jql(record.read_bytes()) for record in sorted(train.glob("*.jql"))]
  elif path.suffix.lower() == ".zip":
    with ZipFile(path) as archive:
      names = archive.namelist()
      if "train.json" in names:
        layouts = _json_training_layouts(archive.read("train.json"))
      else:
        members = sorted(
          name
          for name in names
          if PurePosixPath(name).parent == PurePosixPath("train") and name.lower().endswith(".jql")
        )
        layouts = [decode_jql(archive.read(name)) for name in members]
  else:
    layouts = _json_training_layouts(path.read_bytes())
  if not len(layouts):
    raise ValueError("The training formation library contains no usable formations")

  # 档案的每行从画面左到右，蓝方的原生格点从屏幕右到左。
  mirror = setup_geometry()[2]
  return tuple(dict.fromkeys(tuple(int(layout[slot]) for slot in mirror) for layout in layouts))


def visible_layout(frame, *, seat=2):
  """返回画面能完整确认并通过原生校验的该席 25 枚棋子。"""
  cells = _DEPLOYMENT[seat]
  if frame is None or frame.owners.count(seat) != LAYOUT_SIZE:
    return None
  if any(frame.owners[cell] != seat or frame.kinds[cell] < 0 for cell in cells):
    return None
  layout = tuple(frame.kinds[cell] for cell in cells)
  try:
    deployment_mask(seat, layout)
  except ValueError:
    return None
  return layout


def plan_swaps(current, target, *, seat=2):
  """按原生布阵格顺序读取阵型，返回可逐对点击的原生棋盘格编号。"""
  state = list(current)
  target = tuple(target)
  if len(state) != LAYOUT_SIZE or len(target) != LAYOUT_SIZE:
    raise ValueError("Swapping pieces requires two complete 25-piece formations")
  deployment_mask(seat, state)
  deployment_mask(seat, target)
  cells = _DEPLOYMENT[seat]

  # 军旗、地雷、炸弹的可用格依次扩大。先就位受限更多的棋子，
  # 留在错误格的棋子可进入本次换出的棋子原本所在格。
  swaps = []
  for destination in sorted(
    range(LAYOUT_SIZE), key=lambda slot: _RESTRICTED_ORDER.get(target[slot], 3)
  ):
    kind = target[destination]
    if state[destination] == kind:
      continue
    source = next(
      slot
      for slot, current_kind in enumerate(state)
      if current_kind == kind and target[slot] != kind
    )
    state[destination], state[source] = state[source], state[destination]
    deployment_mask(seat, state)
    swaps.append((cells[source], cells[destination]))
  return tuple(swaps)


class FormationChange:
  """逐击复核同一客户端的己方阵型，并逐对确认换位。"""

  def __init__(self, current, target, now, *, seat=2):
    self.target = target
    self.seat = seat
    self._slots = {cell: index for index, cell in enumerate(_DEPLOYMENT[seat])}
    self._remaining = deque()
    self._before = current
    self._expected = None
    self._phase = "source"
    self._check_after = now
    self._verify_until = now
    self._last_read = now
    self._blocked_since = None
    self._retry = False
    self._replanned = False
    self._cancels = 0
    self._trace = []
    self._hover_until = now
    self._hovers = 0
    self.done = False
    self.reason = ""
    self.status = "正在读取可编辑布阵"
    self._plan(current)

  @property
  def progress(self):
    return self._phase, len(self._remaining)

  def _plan(self, current):
    self._before = current
    self._remaining = deque(plan_swaps(current, self.target, seat=self.seat))
    self._phase = "source"

  def _finish(self, status, reason):
    self.reason = reason
    self.status = status
    self.done = True

  def _source_blinks(self, frame, source):
    # 只有刚提交选中的起子可以暂时消失，其余己方格必须逐一吻合。
    return (
      frame is not None
      and frame.setup_editable
      and frame.owners.count(self.seat) == LAYOUT_SIZE - 1
      and frame.owners[source] == frame.kinds[source] == -1
      and all(
        cell == source or (frame.owners[cell] == self.seat and frame.kinds[cell] == kind)
        for cell, kind in zip(_DEPLOYMENT[self.seat], self._before)
      )
    )

  def _stray_selection(self, frame):
    missing = [
      cell for cell in _DEPLOYMENT[self.seat] if frame is not None and frame.owners[cell] != self.seat
    ]
    return missing[0] if len(missing) == 1 and self._source_blinks(frame, missing[0]) else None

  def advance(self, frame, now, click, move_pointer, pointer_at):
    if self.done or now < self._check_after:
      return
    current = visible_layout(frame, seat=self.seat)
    if current == self.target:
      self._finish("训练阵型已核对 · 可点击完成调度", "layout_verified")
      return

    source, target = self._remaining[0]
    blink = self._phase != "source" and self._source_blinks(frame, source)
    if self._phase == "source" and current is None and (stray := self._stray_selection(frame)) is not None:
      # 上一次被打断的换阵会在 QQ 里留下一枚仍在闪烁的选中棋子，之后的点击都被当成与它换位。
      self._last_read = now
      if stray == source:
        self._phase, blink = "aim", True
      elif self._cancels < 2 and click(frame.points[stray]):
        self._cancels += 1
        self._check_after = now + 0.45
        return
    if current is None and not blink:
      if now - self._last_read >= 2.0:
        self._finish("换阵停止 · 无法复核己方棋盘", "layout_unreadable")
      return
    self._last_read = now

    if self._phase == "verify" and current == self._expected:
      self._remaining.popleft()
      self._before = current
      self._phase = "source"
      self._retry = False
      self._trace.clear()
    elif current is not None and current != self._before:
      if self._phase not in ("aim", "target") or self._replanned:
        self._finish("换阵停止 · 棋盘变化与计划不符", "unexpected_layout")
        return
      # 首击可能与手动留在棋盘上的选中棋子交换。只用实际画面重排一次。
      self._replanned = True
      self._plan(current)
      self._retry = False
    elif self._phase == "verify":
      if now < self._verify_until:
        return
      if self._retry:
        self._finish("换阵停止 · QQ 未确认本次换位", "swap_unconfirmed")
        return
      self._retry = True
      self._phase = "aim" if blink or frame.selected == source else "source"

    source, target = self._remaining[0]
    self.status = f"正在换阵型 · 剩余 {len(self._remaining)} 对"
    source_point, target_point = frame.points[source], frame.points[target]
    if self._phase == "target":
      # 白框也可能来自悬停。将指针移离起子后再用白框确认，暗帧则核对其余棋子。
      if not pointer_at(target_point):
        if now >= self._verify_until:
          self._finish("换阵停止 · 鼠标已移开或 QQ 窗口位置变化", "pointer_moved")
        return
      if not (blink or frame.selected == source):
        # Each frame of the wait, for the client log: whether the source ever went dark and which
        # other square kept the dark frame from counting.
        self._trace.append("%.2f:%s/%d/%d%s" % (
          now - self._verify_until + 1.2, frame.selected, frame.owners.count(self.seat), frame.owners[source],
          [
            (cell, kind, frame.kinds[cell])
            for cell, kind in zip(_DEPLOYMENT[self.seat], self._before)
            if cell != source and (frame.owners[cell] != self.seat or frame.kinds[cell] != kind)
          ][:3] if frame.owners[source] != self.seat else "",
        ))
        del self._trace[:-24]
        if now < self._verify_until:
          return
        if self._retry:
          # What the last frame showed against the recorded layout, for the client log.
          self.evidence = "selected=%s own=%d source=(%d,%d) editable=%s waits=%s differs=%s" % (
            frame.selected, frame.owners.count(self.seat), frame.owners[source], frame.kinds[source],
            frame.setup_editable, " ".join(self._trace),
            [
              (cell, kind, frame.owners[cell], frame.kinds[cell])
              for cell, kind in zip(_DEPLOYMENT[self.seat], self._before)
              if cell != source and (frame.owners[cell] != self.seat or frame.kinds[cell] != kind)
            ][:6],
          )
          self._finish("换阵停止 · QQ 未确认选中起子", "source_unconfirmed")
          return
        self._retry = True
        self._phase = "source"
        self._trace.append("retry")

    # QQ drops a press that arrives in the same instant as the jump onto the piece when its own
    # frame is slow. Rest the pointer on the source until QQ draws its hover frame, then press.
    hover = self._phase == "source" and not pointer_at(source_point)
    if hover and self._hovers >= 3:
      self._finish("换阵停止 · 鼠标已移开或 QQ 窗口位置变化", "pointer_moved")
      return
    if self._phase == "source" and not hover and frame.selected != source and now < self._hover_until:
      return
    if self._phase == "aim":
      submitted = move_pointer(target_point)
    elif hover:
      submitted = move_pointer(source_point)
    else:
      submitted = click(source_point if self._phase == "source" else target_point)
    if not submitted:
      if self._blocked_since is None:
        self._blocked_since = now
      elif now - self._blocked_since >= 2.0:
        self._finish("换阵停止 · QQ 未接收点击", "input_blocked")
        return
      self._check_after = now + 0.25
      self.status = "等待 QQ 可操作后继续换阵"
      return
    self._blocked_since = None
    self._check_after = now + 0.12
    if hover:
      self._hovers += 1
      self._hover_until = now + 0.6
      return
    self._hovers = 0
    if self._phase == "source":
      self._phase = "aim"
    elif self._phase == "aim":
      self._phase = "target"
      self._verify_until = now + 1.2
    else:
      expected = list(self._before)
      first, second = self._slots[source], self._slots[target]
      expected[first], expected[second] = expected[second], expected[first]
      self._expected = tuple(expected)
      self._phase = "verify"
      self._verify_until = now + 0.9
