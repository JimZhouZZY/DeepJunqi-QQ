"""Read table and seat geometry from the visible QQ Junqi room client."""

from dataclasses import dataclass

import numpy as np
from PIL import Image

Point = tuple[int, int]
Rect = tuple[int, int, int, int]


@dataclass(frozen=True)
class RoomSeat:
  center: Point
  bounds: Rect
  empty: bool | None = None


@dataclass(frozen=True)
class RoomTable:
  bounds: Rect
  center: Point
  seats: tuple[RoomSeat, ...]  # north, east, south, west
  number_bounds: Rect | None


@dataclass(frozen=True)
class RoomGrid:
  bounds: Rect
  tables: tuple[RoomTable, ...]
  obstructions: tuple[Rect, ...] = ()


def _mask(*rows):
  return np.array([[char == "#" for char in row] for row in rows])


# Empty seat icon at its visible silhouette boundary, normalized to 16 × 16.
_CHAIR = _mask(
  "......#####.....",
  "....#########...",
  "....#########...",
  "...###########..",
  "...###########..",
  "...############.",
  "..#############.",
  "..#############.",
  ".###############",
  "################",
  "################",
  "################",
  "..############..",
  "...###########..",
  "..#############.",
  "..############..",
)
_QUESTION = _mask(
  "................",
  "................",
  "................",
  "................",
  "................",
  ".......##.......",
  "......####......",
  "......#..##.....",
  "........##......",
  ".......##.......",
  ".......##.......",
  "........#.......",
  "................",
  "................",
  "................",
  "................",
)


def _runs(mask):
  edges = np.flatnonzero(np.diff(np.pad(mask, 1)))
  return zip(edges[::2], edges[1::2], strict=True)


def _longest(mask):
  return max(_runs(mask), key=lambda bounds: bounds[1] - bounds[0], default=(0, 0))


def _room_bounds(rgb):
  red, green, blue = rgb.transpose(2, 0, 1)
  ground = (red <= 15) & (green >= 57) & (green <= 78) & (blue >= 97) & (blue <= 119)
  top, bottom = _longest(ground.mean(axis=1) >= 0.09)
  if bottom - top < 170:
    return None
  left, right = _longest(ground[top:bottom].mean(axis=0) >= 0.08)
  if right - left < 270 or ground[top:bottom, left:right].mean() < 0.38:
    return None
  return tuple(map(int, (left, top, right, bottom)))


def _popup_bounds(rgb, scale):
  pale = (rgb.min(axis=2) >= 190) & (np.ptp(rgb, axis=2) <= 32)
  # Text interrupts short parts of each row. Broad blank rows recover the dialog body.
  width = round(115 * scale)
  runs = [list(_runs(row)) for row in pale[::3]]
  broad = [any(right - left >= width for left, right in row) for row in runs]
  groups = []
  for top, bottom in _runs(broad):
    for index in range(top, bottom):
      for left, right in runs[index]:
        if right - left < width:
          continue
        y = index * 3
        for box in reversed(groups):
          if y - box[3] <= round(23 * scale) and min(box[2], right) - max(box[0], left) >= width:
            box[:] = min(box[0], left), box[1], max(box[2], right), y + 3
            break
        else:
          groups.append([left, y, right, y + 3])
  return tuple(tuple(map(int, b)) for b in groups if b[3] - b[1] >= round(35 * scale))


def _intersects(a, b):
  return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def _box(x, y, offsets, scale):
  left, top, right, bottom = (round(delta * scale) for delta in offsets)
  return x + left, y + top, x + right, y + bottom


def _fit(box, size):
  width, height = size
  return 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height


def _crop(rgb, box):
  left, top, right, bottom = box
  return rgb[top:bottom, left:right]


def _desk_candidates(summed, scale):
  size = round(24 * scale)
  core = (
    summed[size:, size:] + summed[:-size, :-size] - summed[size:, :-size] - summed[:-size, size:]
  )
  dense = core >= 0.64 * size * size
  bands = []
  for top, bottom in _runs(dense.sum(axis=1) >= max(3, round(6 * scale))):
    if bottom - top > round(20 * scale):
      continue
    columns = []
    row = dense[top:bottom]
    for left, right in _runs(row.any(axis=0)):
      if right - left > round(22 * scale):
        continue
      yy, xx = np.nonzero(row[:, left:right])
      if xx.size >= max(3, round(6 * scale * scale)):
        columns.append(
          (round(2 * left + np.median(xx) * 2 + size), round(2 * top + np.median(yy) * 2 + size))
        )
    if len(columns) >= 2:
      bands.append(columns)
  return bands


def _lattice(color):
  summed = (
    np.pad(color, ((1, 0), (1, 0))).cumsum(axis=0, dtype=np.int32).cumsum(axis=1, dtype=np.int32)
  )
  best = None
  for scale in (1.0, 0.8, 1.25, 0.64, 1.56):
    bands = _desk_candidates(summed, scale)
    ys = [float(np.median([y for _, y in row])) for row in bands]
    pairs = [(i, i + 1) for i, step in enumerate(np.diff(ys)) if 138 * scale <= step <= 163 * scale]
    if not pairs:
      continue
    rows = sorted(set(index for pair in pairs for index in pair))
    dx = [b[0] - a[0] for index in rows for a, b in zip(bands[index], bands[index][1:])]
    dx = [step for step in dx if 145 * scale <= step <= 192 * scale]
    if len(dx) < 2:
      continue
    pitch = np.median(dx)
    anchor = max(
      (x for index in rows for x, _ in bands[index]),
      key=lambda x: sum(
        abs((other - x + pitch / 2) % pitch - pitch / 2) <= 7 * scale
        for index in rows
        for other, _ in bands[index]
      ),
    )
    matched = [
      (index, round((x - anchor) / pitch), x)
      for index in rows
      for x, _ in bands[index]
      if abs((x - anchor + pitch / 2) % pitch - pitch / 2) <= 7 * scale
    ]
    slots = [slot for _, slot, _ in matched]
    if len(matched) < 4 or len(set(slots)) < 2:
      continue
    pitch, anchor = np.polyfit(slots, [x for _, _, x in matched], 1)
    centers = [
      (round(anchor + slot * pitch), round(ys[index]))
      for index in rows
      for slot in range(min(slots), max(slots) + 1)
    ]
    if best is None or len(matched) > best[0]:
      refined_scale = float(np.median([ys[b] - ys[a] for a, b in pairs])) / 150
      best = len(matched), refined_scale, centers
  return None if best is None else best[1:]


def _iou(a, b):
  return np.count_nonzero(a & b) / np.count_nonzero(a | b)


def _empty(crop, scale):
  red, green, blue = crop.astype(np.int16).transpose(2, 0, 1)
  icon = (red >= 45) & (red <= 147) & (green - red >= 10) & (green - red <= 33)
  icon &= (blue - green >= 18) & (blue - green <= 46)
  left, right = _longest(icon.sum(axis=0) >= max(2, round(4 * scale)))
  top, bottom = _longest(icon.sum(axis=1) >= max(2, round(4 * scale)))
  if not (23 * scale <= right - left <= 35 * scale and 23 * scale <= bottom - top <= 35 * scale):
    return False
  box = np.s_[top:bottom, left:right]
  if np.count_nonzero(icon[box]) < round(340 * scale * scale):
    return False
  shape = (
    np.asarray(Image.fromarray(np.uint8(icon[box]) * 255).resize((16, 16), Image.Resampling.BOX))
    >= 96
  )
  question = icon & (red >= 84)
  ink = (
    np.asarray(
      Image.fromarray(np.uint8(question[box]) * 255).resize((16, 16), Image.Resampling.BOX)
    )
    >= 66
  )
  return _iou(shape, _CHAIR) >= 0.78 and _iou(ink, _QUESTION) >= 0.40


def read_room(rgb) -> RoomGrid | None:
  """Read visible desk pixels in an externally verified QQ room capture."""
  rgb = np.asarray(rgb)
  if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
    return None
  bounds = _room_bounds(rgb)
  if bounds is None:
    return None
  room = _crop(rgb, bounds)
  red, green, blue = room[::2, ::2].astype(np.int16).transpose(2, 0, 1)
  gray = (red >= 110) & (red <= 201) & (abs(red - green) <= 12) & (abs(green - blue) <= 15)
  tan = (red >= 160) & (red <= 246) & (red - green >= 7) & (red - green <= 65)
  tan &= (green - blue >= 11) & (green - blue <= 90)
  color = gray | tan
  fitted = _lattice(color)
  if fitted is None:
    return None
  scale, centers = fitted
  obstructed = _popup_bounds(room, scale)
  size = room.shape[1], room.shape[0]

  def client_point(point):
    return point[0] + bounds[0], point[1] + bounds[1]

  def client_rect(box):
    return client_point(box[:2]) + client_point(box[2:])

  tables = []
  for x, y in centers:
    desk = _box(x, y, (-27, -28, 27, 28), scale)
    if not _fit(desk, size) or any(_intersects(desk, popup) for popup in obstructed):
      continue
    inner = _box(x // 2, y // 2, (-10, -10, 11, 11), scale)
    if _crop(color, inner).mean() < 0.60:
      continue
    seats = []
    for dx, dy in ((4, -48), (50, 0), (4, 47), (-42, 0)):
      sx, sy = x + round(dx * scale), y + round(dy * scale)
      seat = _box(sx, sy, (-18, -18, 19, 19), scale)
      empty = (
        _fit(seat, size)
        and not any(_intersects(seat, popup) for popup in obstructed)
        and _empty(_crop(room, seat), scale)
      )
      seats.append(RoomSeat(client_point((sx, sy)), client_rect(seat), True if empty else None))
    left, top, right, bottom = _box(x, y, (-20, 64, 21, 77), scale)
    label = left, top, right, min(bottom, size[1])
    if (
      label[3] >= y + round(75 * scale)
      and _fit(label, size)
      and not any(_intersects(label, popup) for popup in obstructed)
    ):
      label = client_rect(label)
    else:
      label = None
    tables.append(RoomTable(client_rect(desk), client_point((x, y)), tuple(seats), label))
  return RoomGrid(bounds, tuple(tables), tuple(client_rect(box) for box in obstructed))
