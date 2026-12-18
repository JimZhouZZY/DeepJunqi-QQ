"""Read the public game board from RGB images of the QQ role-edition client."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .dialog import read_dialog

_REFERENCE_SIZE = 1221, 915
_XS = (202, 254, 304, 354, 406, 457, 505, 557, 608, 659, 711, 761, 811, 861, 912, 964, 1015)
_YS = (65, 116, 165, 216, 268, 319, 368, 419, 469, 520, 571, 622, 673, 724, 775, 826, 877)
_TIMERS = ((451, 312), (1180, 597), (885, 861), (153, 597))
_SETUP_SECTORS = ((608, 192), (861, 469), (608, 750), (354, 469))
_SKIP = (1069, 801)
_EMPTY = -1
_FLAG = 11
_LOCAL_SEAT = 2
PIECE_COUNTS = (3, 3, 3, 2, 2, 2, 2, 1, 1, 3, 2, 1)
_RANK_RADIUS = 21
_BIT_COUNTS = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(
  axis=1, dtype=np.uint8
)
_ARROW_DOWN = (
  "##........##",
  "###......###",
  "####....####",
  "#####..#####",
  "############",
  ".##########.",
  ".##########.",
  "..########..",
  "..########..",
  "...######...",
  "...######...",
  "....####....",
  "....####....",
  ".....##.....",
  ".....##.....",
)
_ARROW_UP_RIGHT = (
  "............#",
  ".........####",
  "......#######",
  "...#########.",
  "..##########.",
  ".###########.",
  "###########..",
  "###########..",
  "......#####..",
  "......####...",
  "......####...",
  "......###....",
  "......##.....",
  "......#......",
)


def _arrow_templates():
  templates = []
  for rows, initial in ((_ARROW_DOWN, (0, 1)), (_ARROW_UP_RIGHT, (1, -1))):
    mask = np.array([[pixel == "#" for pixel in row] for row in rows])
    dx, dy = initial
    for quarter in range(4):
      templates.append(((dx, dy), np.rot90(mask, quarter)))
      dx, dy = dy, -dx
  return tuple(templates)


_ARROW_TEMPLATES = _arrow_templates()


@dataclass(frozen=True)
class Frame:
  """Public screen observation with QQ's optional display counter."""

  step: int | None
  owners: tuple[int, ...]
  kinds: tuple[int, ...]
  my_turn: bool
  turn: int | None
  red: tuple[int, ...]
  yellow: tuple[int, ...]
  points: tuple[tuple[int, int], ...]
  skip: tuple[int, int]
  reliable: bool
  spectating: bool = False
  setting_up: bool = False
  match_started: bool = False
  hud_visible: bool | None = None
  skip_visible: bool | None = None
  # Three integers denote the cell and its signed x/y direction in screen coordinates.
  arrow_directions: tuple[tuple[int, int, int], ...] = ()
  selected: int | None = None
  setup_editable: bool = False
  board_reliable: bool | None = None
  setup_finish: tuple[int, int] | None = None


@dataclass(frozen=True)
class _Geometry:
  sx: float
  sy: float
  left: float
  top: float

  def map(self, x, y):
    return round(x * self.sx + self.left), round(y * self.sy + self.top)

  def normalize(self, image):
    return image.transform(
      _REFERENCE_SIZE,
      Image.Transform.AFFINE,
      (self.sx, 0, self.left, 0, self.sy, self.top),
      Image.Resampling.BILINEAR,
    )


def _white(rgb):
  return (rgb.min(axis=-1) >= 143) & (np.ptp(rgb, axis=-1) <= 83)


def _runs(active):
  edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
  return tuple(zip(edges[::2], edges[1::2]))


def _joined_runs(active, gap):
  spans = []
  for start, end in _runs(active):
    if spans and start - spans[-1][1] <= gap:
      spans[-1] = spans[-1][0], end
    else:
      spans.append((start, end))
  return spans


def _has_countdown(rgb):
  # 倒计时的亮部是 (248, 240, 40)，军衔等装饰使用的亮黄色蓝通道接近零。
  r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
  mask = (r >= 148) & (g >= 140) & (b >= 25) & (b <= 60)
  mask &= (r - g >= -6) & (r - g <= 22)
  bright = mask & (r >= 198) & (g >= 190)
  # Rank badges can also contain yellow strokes. Check the luminous digit core
  # inside the same component before accepting its seven-segment geometry.
  core = bright & (r >= 234) & (g >= 222) & (abs(r - g - 8) <= 6) & (abs(b - 40) <= 10)
  for left, right in _joined_runs(mask.any(axis=0), gap=2):
    columns = mask[:, left:right]
    for top, bottom in _joined_runs(columns.any(axis=1), gap=2):
      digits = columns[top:bottom]
      height, width = digits.shape
      if not 9 <= height <= 38 or not 1 <= width <= height * 1.75:
        continue
      if bright[top:bottom, left:right].mean() < 0.14 or digits.mean() < 0.18:
        continue
      if core[top:bottom, left:right].sum() < max(3, digits.sum() * 0.10):
        continue

      vertical = any(
        end - start >= max(3, round(height * 0.19)) for col in digits.T for start, end in _runs(col)
      )
      horizontal = any(
        end - start >= max(3, round(height * 0.19)) for row in digits for start, end in _runs(row)
      )
      # 单个数字 1 只包含竖线。其它数字同时包含水平和竖直线段。
      if vertical and (horizontal or width <= max(3, round(height * 0.26))):
        return True
  return False


def _setup_colors(rgb):
  r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
  title = (r > 180) & (g > 138) & (b < 80) & (r - g < 65)
  star = (r > 188) & (g < 126) & (b < 80) & (r - g > 126)
  trail = (r >= 185) & (g >= 177) & (b >= 150) & (r - g <= 35) & (g - b <= 35)
  return title, star, trail


def _mask_error(template, actual):
  overlap = np.count_nonzero(template & actual)
  return 1 - overlap / max(np.count_nonzero(template | actual), 1)


def _axis_profile(profile, center):
  """Locate the evenly spaced center rails in one projection."""
  width = len(profile)
  profile = np.convolve(profile, [0.2, 0.6, 0.2], mode="same")
  middles = np.arange(round(center - width * 0.115), round(center + width * 0.115))
  offsets = np.arange(max(24, round(width * 0.043)), round(width * 0.16))
  middle = middles[:, None]
  lhs, rhs = middle - offsets, middle + offsets
  weakest = np.minimum(np.minimum(profile[lhs], profile[rhs]), profile[middle])
  score = weakest + 0.22 * (profile[lhs] + profile[middle] + profile[rhs])
  score -= 0.28 * abs(middle - center) / width
  score[weakest <= 0] = -np.inf
  row, col = np.unravel_index(np.argmax(score), score.shape)
  if score[row, col] < 0.32:
    return None

  peaks = []
  for estimate in (lhs[row, col], middles[row], rhs[row, col]):
    margin = max(4, round(offsets[col] * 0.045))
    indices = np.arange(estimate - margin, estimate + margin + 1)
    weights = np.maximum(profile[indices] - 0.4 * max(profile[indices]), 0)
    if not weights.any():
      return None
    peaks.append(float(np.average(indices, weights=weights)))
  return peaks[1], (peaks[2] - peaks[0]) / 2


def _board_geometry(rgb, previous=None):
  height, width = rgb.shape[:2]
  if width < 550 or height < 440:
    return None

  r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
  rail = (r >= 82) & (r <= 175) & (g - r >= 22) & (g - r <= 49)
  rail &= (b - g >= 14) & (b - g <= 44)
  if previous is not None and _matches_rails(rail, previous):
    return previous

  x1, x2 = round(0.39 * width), round(0.61 * width)
  y1, y2 = round(0.395 * height), round(0.625 * height)
  x_axis = _axis_profile(np.mean(rail[y1:y2, :], axis=0), 0.499 * width)
  y_axis = _axis_profile(np.mean(rail[:, x1:x2], axis=1), 0.514 * height)
  if x_axis is None or y_axis is None:
    return None

  cx, half_x = x_axis
  cy, half_y = y_axis
  sx, sy = half_x / 103, half_y / 101.5
  geometry = _Geometry(sx, sy, cx - 608 * sx, cy - 469.5 * sy)
  return geometry if _matches_rails(rail, geometry) else None


def _matches_rails(rail, geometry):
  # 只检查站点之间的轨道，避免落在九宫格的棋子干扰配准。
  checks = []
  for x in (505, 608, 711):
    for start, end in ((391, 446), (493, 546)):
      x1, y1 = geometry.map(x - 4, start)
      x2, y2 = geometry.map(x + 4, end)
      checks.append(float(rail[y1:y2, x1:x2].any(axis=1).mean()))
  for y in (368, 469, 571):
    for start, end in ((528, 585), (632, 688)):
      x1, y1 = geometry.map(start, y - 4)
      x2, y2 = geometry.map(end, y + 4)
      checks.append(float(rail[y1:y2, x1:x2].any(axis=0).mean()))
  return sum(check >= 0.62 for check in checks) >= 10


def _rescale_mask(mask, size):
  return (
    np.asarray(Image.fromarray(np.uint8(mask) * 255).resize(size, Image.Resampling.BILINEAR)) >= 92
  )


def _arrow_direction(mask):
  rows = np.flatnonzero(mask.sum(axis=1) >= 2)
  cols = np.flatnonzero(mask.sum(axis=0) >= 2)
  if len(rows) < 7 or len(cols) < 7:
    return None
  y1, y2 = rows[0] - 1, rows[-1] + 2
  x1, x2 = cols[0] - 1, cols[-1] + 2
  if y1 < 0 or x1 < 0 or y2 > mask.shape[0] or x2 > mask.shape[1]:
    return None

  glyph = mask[y1:y2, x1:x2]
  y, x = np.where(glyph)
  if len(x) < 48 or mask.sum() - len(x) > 12:
    return None
  glyph = glyph[y.min() : y.max() + 1, x.min() : x.max() + 1]
  height, width = glyph.shape
  scores = []
  for direction, template in _ARROW_TEMPLATES:
    ref_height, ref_width = template.shape
    if not (0.65 <= height / ref_height <= 1.65 and 0.65 <= width / ref_width <= 1.65):
      continue
    observed = _rescale_mask(glyph, (ref_width, ref_height))
    scores.append((_mask_error(template, observed), direction))
  scores.sort()
  if len(scores) < 2 or scores[0][0] > 0.31 or scores[1][0] - scores[0][0] < 0.085:
    return None
  return scores[0][1]


def _digit_templates(digits, sx, sy):
  """Build grayscale samples at nearby pixel phases of a resized glyph."""
  offsets = (-0.55, -0.25, 0, 0.25, 0.55)
  templates = []
  for mask in digits:
    source = Image.fromarray(np.pad(np.uint8(mask) * 255, 2))
    size = round(source.width * sx), round(source.height * sy)
    shrink = min(sx, sy) < 0.98
    if shrink:
      source = source.resize((source.width * 2, source.height * 2), Image.Resampling.NEAREST)
    samples = []
    for dx in offsets:
      for dy in offsets:
        if shrink:
          shifted = source.transform(
            source.size,
            Image.Transform.AFFINE,
            (1, 0, 2 * dx, 0, 1, 2 * dy),
            Image.Resampling.BILINEAR,
          )
          glyph = shifted.resize(size, Image.Resampling.BILINEAR)
        else:
          glyph = source.transform(
            size,
            Image.Transform.AFFINE,
            (1 / sx, 0, dx, 0, 1 / sy, dy),
            Image.Resampling.BILINEAR,
          )
        samples.append(np.asarray(glyph))
    templates.append(samples)
  samples = np.asarray(templates, dtype=np.float32)
  norms = np.sqrt(np.square(samples).sum(axis=(-1, -2)))
  return samples, norms


class Vision:
  def __init__(self, board):
    coordinates = np.asarray(board["coordinates"])
    self._reference_points = tuple((_XS[x], _YS[y]) for x, y in coordinates)
    self._headquarters = np.asarray(board["terrain"]) == 2
    board_x, board_y = np.asarray(self._reference_points).T
    offsets = np.arange(-_RANK_RADIUS, _RANK_RADIUS + 1)
    self._crop_x = board_x[:, None, None] + offsets[None, None, :]
    self._crop_y = board_y[:, None, None] + offsets[None, :, None]
    asset = Path(__file__).with_name("assets") / "vision_masks.npz"
    with np.load(asset, allow_pickle=False) as masks:
      self._rank_masks = masks["ranks"]
      self._flag_masks = np.stack((masks["flag"], masks["ranks"][_FLAG]))
      self._step_templates = (
        (masks["step_label"], masks["digits"]),
        (masks["step_label_small"], masks["digits_small"]),
      )
      self._skip_text = masks["skip_text"]
      self._replay_text = masks["replay_text"]
      self._setup_badges = masks["setup_badges"]
      self._setup_controls = masks["setup_controls"]
    self._step_width = None
    self._digit_scale = None
    self._digit_samples = None
    self._geometry = None
    self._size = None
    self._seat_shifts = {}

  def _digit(self, strength, x, y, sx, sy, profile, exact):
    digits = self._step_templates[profile][1]
    height, width = digits.shape[1:]
    native_width = 0.9 <= sx <= 1.16
    if native_width and 0.93 <= sy <= 1.08 and exact.shape[0] == height and exact.shape[1] <= width:
      sample = np.zeros((height, width), dtype=bool)
      sample[:, : exact.shape[1]] = exact
      matches = np.flatnonzero(np.all(digits == sample, axis=(1, 2)))
      if len(matches) == 1:
        return int(matches[0])

    scale = profile, round(sx, 2), round(sy, 2)
    if scale != self._digit_scale:
      self._digit_samples = _digit_templates(digits, *scale[1:])
      self._digit_scale = scale
    templates, norms = self._digit_samples
    height, width = templates.shape[-2:]
    x -= round(2 * sx)
    y -= round(2 * sy)
    patch = strength[y - 2 : y + height + 2, x - 2 : x + width + 2]
    if patch.shape[0] < height or patch.shape[1] < width:
      return None

    variants = np.lib.stride_tricks.sliding_window_view(patch, (height, width)).reshape(
      -1, height, width
    )
    variant_norms = np.sqrt(np.square(variants).sum(axis=(-1, -2)))
    products = (templates[:, :, None] * variants).sum(axis=(-1, -2))
    scores = (products / (1 + norms[:, :, None] * variant_norms)).max(axis=(1, 2))
    guess = int(np.argmax(scores))
    if scores[guess] < 0.80 or scores[guess] - np.partition(scores, -2)[-2] < 0.041:
      return None
    return guess

  def _step_status(self, rgb):
    height, width = rgb.shape[:2]
    image_size = width, height
    r, g, b = rgb[: round(height * 0.14), : round(width * 0.22)].astype(np.int16).transpose(2, 0, 1)
    yellow = (r > 104) & (g > 105) & (b < 65) & (abs(r - g) < 58)
    strength = np.maximum(np.minimum(r, g) - 2 * b - 22, 0).astype(np.float32)
    title_visible = False
    for y1, y2 in _runs(yellow.sum(axis=1) >= max(3, round(width / 240))):
      if not 7 <= y2 - y1 <= 32:
        continue

      row = yellow[y1:y2, :]
      xs = np.flatnonzero(row.any(axis=0))
      if not len(xs):
        continue
      x = xs[0]
      # 横向从实测字宽找比例，允许窗口非等比缩放。
      if self._step_width and self._step_width[0] == image_size:
        _, profile, span = self._step_width
        template = self._step_templates[profile][0]
        if x + span <= row.shape[1]:
          label = _rescale_mask(row[:, x : x + span], template.shape[::-1])
          error = _mask_error(template, label)
          title_visible |= error <= 0.60
          if error <= 0.64:
            value = self._step_digits(row, strength, x + span, y1, span, profile)
            if value is not None:
              return value, True

      candidates = []
      for profile, (template, _) in enumerate(self._step_templates):
        reference_h, reference_w = template.shape
        min_width = round(reference_w * 0.48)
        max_width = min(round(reference_w * 2.3), row.shape[1] - x)
        best = 1.0, 0, profile
        for span in range(min_width, max_width + 1):
          label = _rescale_mask(row[:, x : x + span], (reference_w, reference_h))
          error = _mask_error(template, label)
          if error < best[0]:
            best = error, span, profile
        if best[0] <= 0.64:
          candidates.append(best)
      for error, span, profile in sorted(candidates):
        title_visible |= error <= 0.60
        value = self._step_digits(row, strength, x + span, y1, span, profile)
        if value is not None:
          self._step_width = image_size, profile, span
          return value, True
    return None, bool(title_visible)

  def _step_digits(self, row, strength, label_end, top, span, profile):
    reference_h, reference_w = self._step_templates[profile][0].shape
    sx = span / reference_w
    sy = row.shape[0] / reference_h
    left = label_end + int(2 * sx)
    numbers = row[:, left : left + round(57 * sx)]
    digits = []
    previous_stop = 0
    for start, stop in _runs(numbers.any(axis=0)):
      if digits and start - previous_stop >= max(4, round(7 * sx)):
        break
      if stop - start > round(9 * sx):
        return None
      digit = numbers[:, start:stop]
      ys = np.flatnonzero(digit.any(axis=1))
      digit = digit[ys[0] : ys[-1] + 1, :]
      if digit.shape[0] < row.shape[0] * 0.52:
        return None
      value = self._digit(strength, left + start, top + round(2 * sy), sx, sy, profile, digit)
      if value is None:
        return None
      digits.append(value)
      previous_stop = stop
    return int("".join(map(str, digits))) if digits else None

  def _controls(self, rgb, geometry, *, finish_points=None):
    height, width = rgb.shape[:2]
    left, top = round(width * 0.73), round(height * 0.70)
    region = rgb[top:, left:]
    r, g, b = region.astype(np.int16).transpose(2, 0, 1)
    orange = (r >= 195) & (g >= 75) & (g <= 185) & (b < 110) & (r - g > 48)
    best = (1.0, None)
    replay = False
    setup_matches = set()
    finish_visible = False
    lower = {}
    for y1, y2 in _runs(orange.sum(axis=1) >= max(24, round(width * 0.027))):
      if not 9 <= y2 - y1 <= 60:
        continue
      strip = orange[y1:y2, :]
      for x1, x2 in _runs(strip.mean(axis=0) >= 0.24):
        if not 32 <= x2 - x1 <= 195 or (x2 - x1) / (y2 - y1) < 1.8:
          continue

        w, h = x2 - x1, y2 - y1
        button_y = int(top + (y1 + y2) // 2)
        row_distance = (height - button_y) / h
        replay_row = 0.95 <= row_distance <= 2.18
        # 标题和棋盘的缩放可不同，按实际按钮边缘恢复标题位置。
        label_top = y1 + round(h * 0.16)
        label_bottom = y2 - round(h * 0.16)
        left_edge = region[y1:y2, max(0, x1 - 4) : x1]
        right_edge = region[y1:y2, x2 : x2 + 4]
        left_covered = bool(left_edge.size and _white(left_edge).mean() > 0.64)
        right_covered = bool(right_edge.size and _white(right_edge).mean() > 0.64)
        if left_covered or right_covered:
          if replay_row:
            replay |= self._covered_replay(
              region[label_top:label_bottom],
              x1,
              x2,
              h,
              left_covered,
              right_covered,
            )
          continue

        label = region[
          label_top:label_bottom,
          x1 + round(w * 0.29) : x2 - round(w * 0.29),
        ]
        actual = _rescale_mask(_white(label), self._skip_text.shape[::-1])
        error = self._match(self._skip_text[None], actual, margin=2)[1]
        button_text = _white(region[y1 + round(h * 0.21) : y2 - round(h * 0.21), x1:x2])
        text_columns = np.flatnonzero(button_text.sum(axis=0) >= max(2, round(h * 0.06)))
        centered_text = (
          len(text_columns) > 0 and text_columns[0] >= w * 0.26 and text_columns[-1] <= w * 0.74
        )
        skip_row = 4.05 <= row_distance <= 5.35
        if skip_row and centered_text and error < best[0]:
          best = error, (int(left + (x1 + x2) // 2), button_y)
        # The draw and resign buttons sit one and two rows below Skip and only show on the own turn.
        for rows, low, high in ((1.5, 2.45, 3.55), (3.0, 1.05, 2.05)):
          if centered_text and low <= row_distance <= high:
            lower[rows] = int(left + (x1 + x2) // 2), button_y - round(rows * h)
        replay_label = region[
          label_top:label_bottom,
          x1 + round(w * 0.16) : x2 - round(w * 0.16),
        ]
        actual = _rescale_mask(_white(replay_label), self._replay_text.shape[::-1])
        if replay_row:
          replay |= self._match(self._replay_text[None], actual, margin=2)[1] < 0.48
        for index, expected_distance in enumerate((6.29, 4.71, 3.12)):
          if abs(row_distance - expected_distance) <= 0.78:
            setup_error = self._match(self._setup_controls[index : index + 1], actual, margin=2)[1]
            if setup_error <= 0.41:
              setup_matches.add(index)
              if index == 0 and finish_points is not None:
                finish_points.append((int(left + (x1 + x2) // 2), button_y))
            if index == 0 and setup_error <= 0.27:
              finish_visible = True
    setup_controls = finish_visible or len(setup_matches) >= 2
    setup_editable = 0 in setup_matches and len(setup_matches) >= 2
    if replay or setup_controls:
      return False, geometry.map(*_SKIP), replay, setup_controls, setup_editable
    if best[1] is not None and best[0] < 0.45:
      return True, best[1], False, False, False
    if len(lower) == 2 and not setup_matches:
      # An opponent's chat bubble can cover Skip for a whole turn. The two buttons below it
      # together still prove the own turn, and Skip keeps its place above them.
      return True, lower[min(lower)], False, False, False
    return False, geometry.map(*_SKIP), False, False, False

  def _covered_replay(self, row, x1, x2, button_height, left_covered, right_covered):
    if left_covered == right_covered:
      return False
    # 原生控件边缘被弹出菜单遮住时，从仍可见的一边恢复四字标题。
    width = round(button_height * 89 / 24)
    inset = round(width * 0.16)
    text_width = width - 2 * inset
    h, w = self._replay_text.shape
    if right_covered:
      text = row[:, x1 + inset : x2]
    else:
      text = row[:, x1 : x2 - inset]
    visible = round(text.shape[1] * w / text_width)
    if not round(w * 0.42) <= visible < w:
      return False
    template = self._replay_text[:, :visible] if right_covered else self._replay_text[:, -visible:]
    actual = _rescale_mask(_white(text), (visible, h))
    return self._match(template[None], actual, margin=2)[1] < 0.48

  def _turn(self, rgb, geometry):
    height, width = rgb.shape[:2]
    matches = []
    rx = max(29, round(32 * geometry.sx))
    ry = max(32, round(22 * geometry.sy))
    for seat, (x, y) in enumerate(_TIMERS):
      bx, by = geometry.map(x, y)
      wx, wy = round(x * width / _REFERENCE_SIZE[0]), round(y * height / _REFERENCE_SIZE[1])
      left, right = max(0, min(bx, wx) - rx), min(width, max(bx, wx) + rx + 1)
      top, bottom = max(0, min(by, wy) - ry), min(height, max(by, wy) + ry + 1)
      if _has_countdown(rgb[top:bottom, left:right]):
        matches.append(seat)
    return matches[0] if len(matches) == 1 else None

  def _setting_up(self, normalized):
    for cx, cy in _SETUP_SECTORS:
      left, top = cx - 70, cy - 28
      title, _, _ = _setup_colors(normalized[top : cy + 66, left : cx + 70])
      for y1, y2 in _joined_runs(title.sum(axis=1) >= 6, gap=1):
        height = y2 - y1
        if not 12 <= height <= 29:
          continue
        line = title[y1:y2]
        for x1, x2 in _joined_runs(line.any(axis=0), gap=5):
          width = x2 - x1
          if not 56 <= width <= 118 or line[:, x1:x2].mean() < 0.29:
            continue

          # 用四字标题的包围框归一化图章，再核对上方的红星和白色尾迹。
          sx, sy = width / 81, height / 19
          x_start = left + x1 - round(6 * sx)
          x_stop = left + x2 + round(6 * sx)
          y_start = top + y1 - round(42 * sy)
          y_stop = top + y2 + round(3 * sy)
          patch = normalized[y_start:y_stop, x_start:x_stop]
          actual = [_rescale_mask(channel, (93, 64)) for channel in _setup_colors(patch)]
          for template in self._setup_badges:
            errors = [_mask_error(expected, got) for expected, got in zip(template, actual)]
            if errors[0] <= 0.40 and errors[1] <= 0.59 and errors[2] <= 0.60:
              return True
    return False

  @staticmethod
  def _match(templates, candidate, margin=2):
    pad = np.pad(candidate, margin)
    height, width = candidate.shape
    variants = np.lib.stride_tricks.sliding_window_view(pad, candidate.shape)
    variants = np.packbits(variants.reshape(-1, height * width), axis=1)
    packed = np.packbits(templates.reshape(len(templates), height * width), axis=1)
    overlap = _BIT_COUNTS[packed[:, None] & variants].sum(axis=-1)
    area = _BIT_COUNTS[packed].sum(axis=-1)[:, None] + _BIT_COUNTS[variants].sum(axis=-1)
    errors = (1 - overlap / np.maximum(area - overlap, 1)).min(axis=1)
    choice = int(np.argmin(errors))
    return (
      choice,
      float(errors[choice]),
      float(np.partition(errors, 1)[1] - errors[choice]) if len(errors) > 1 else 1.0,
    )

  def _offset_rank(self, normalized, point):
    # Recover text clipped by the original 43px crop, using real adjacent pixels.
    x, y = point
    wide = _white(normalized[y - 29:y + 30, x - 29:x + 30])
    matches = set()
    for rotation in range(4):
      face = np.rot90(wide, rotation)
      for dy in (-6, 0, 6):
        for dx in (-6, 0, 6):
          sample = face[16 + dy:43 + dy, 8 + dx:51 + dx]
          rank, error, margin = self._match(self._rank_masks, sample, margin=3)
          # A rotated piece on a side camp is drawn with thin strokes. Its error against the
          # bold templates is higher, so require a much clearer lead over the runner-up.
          if error <= 0.45 and margin >= 0.10 or error <= 0.50 and margin >= 0.20:
            matches.add(rank)
    return next(iter(matches)) if len(matches) == 1 else _EMPTY

  def _kinds(self, crops, owners, spectating, normalized=None):
    kinds = []
    for crop, owner, headquarters in zip(crops, owners, self._headquarters):
      local_face = owner == _LOCAL_SEAT
      if owner == _EMPTY or (not local_face and not headquarters):
        kinds.append(_EMPTY)
        continue
      whites = _white(crop)
      if whites.sum() < 40:
        kinds.append(_EMPTY)
        continue

      # 暗子可见的文字只认军旗。其他棋种只来自自己一侧的明子。
      templates = self._rank_masks if local_face else self._flag_masks
      orientations = tuple(np.rot90(whites, rotation) for rotation in range(4))
      best = (_EMPTY, 1.0, 0.0)
      for orientation in orientations:
        rank_crop = orientation[8:35]
        guess = self._match(templates, rank_crop, margin=3)
        if guess[1] > 0.34 or (local_face and guess[2] < 0.08):
          guess = self._match(templates, rank_crop, margin=4)
        if guess[1] < best[1]:
          best = guess
        if guess[1] < 0.32 and (not local_face or guess[2] >= 0.095):
          break
      rank, error, margin = best
      if not local_face:
        kinds.append(_FLAG if error <= 0.51 else _EMPTY)
        continue
      max_error = 0.42 if spectating else 0.52
      min_margin = 0.075 if spectating else 0.04
      if error <= max_error and margin >= min_margin:
        kinds.append(rank)
        continue

      # 棋名偏离格点中心时，文字可能被窄边裁掉。仅接受偏移后唯一的清晰结果。
      shifted_ranks = set()
      for orientation in orientations:
        for top in (6, 10):
          shifted, shifted_error, shifted_margin = self._match(
            templates, orientation[top : top + 27], margin=4
          )
          if shifted_error <= 0.38 and shifted_margin >= 0.10:
            shifted_ranks.add(shifted)
      if not shifted_ranks and normalized is not None and not spectating:
        kinds.append(self._offset_rank(normalized, self._reference_points[len(kinds)]))
      else:
        kinds.append(next(iter(shifted_ranks)) if len(shifted_ranks) == 1 else _EMPTY)
    return tuple(kinds)

  @staticmethod
  def _colors(crops):
    r, g, b = crops[:, 3:40, 3:40, :].astype(np.int16).transpose(3, 0, 1, 2)
    color_pixels = np.stack(
      (
        (r > 90) & (b > 102) & (r - g > 18) & (b - g > 35),
        (r > 160) & (g > 52) & (r - g > 55) & (b < 68),
        (b > 93) & (g > 58) & (b - g > 28) & (g - r > 32) & (r < 101),
        (r > 60) & (g > 94) & (g - r > 20) & (b < 32),
      )
    )
    coverage = color_pixels.mean(axis=(2, 3))
    owners = np.argmax(coverage, axis=0)
    strongest = coverage.max(axis=0)
    # 空格中间主要是棋盘底色。不可见或被遮挡的格点不能经此测试。
    r, g, b = crops[:, 12:31, 12:31, :].astype(np.int16).transpose(3, 0, 1, 2)
    ground = (r >= 35) & (r <= 110) & (abs(r - g) <= 20) & (b > 13) & (b <= 75)
    arrows = (r > 147) & (g > 135) & (b < 78) & (abs(r - g) < 70)
    ground_fraction = (ground | arrows).mean(axis=(1, 2))
    occupied = (strongest >= 0.265) | ((strongest >= 0.18) & (ground_fraction < 0.26))
    owners[~occupied] = _EMPTY
    clean = np.all(ground_fraction[~occupied] >= 0.53)
    return tuple(map(int, owners)), clean

  def _owners(self, colors, spectating):
    # 改变视角时，四种棋子颜色跟着四席旋转。大本营和后排的原色更稳定。
    scores = [0, 0, 0, 0]
    for cell, color in enumerate(colors[:120]):
      if color >= 0:
        seat, slot = divmod(cell, 30)
        scores[(seat - color) % 4] += 1 + slot // 10
    ranked = sorted(range(4), key=scores.__getitem__, reverse=True)
    best, other = ranked[:2]
    lead = scores[best] - scores[other]
    if lead >= max(5, scores[best] * 0.15):
      self._seat_shifts[spectating] = best
    shift = self._seat_shifts.get(spectating)
    if shift is None:
      return colors, False
    return tuple((color + shift) % 4 if color >= 0 else _EMPTY for color in colors), True

  @staticmethod
  def _markers(normalized, points, crops):
    red = []
    for cell, (x, y) in enumerate(points):
      marker = normalized[y - 27 : y + 28, x - 27 : x + 28]
      r, g, b = marker.transpose(2, 0, 1)
      ys, xs = np.where((r > 195) & (g < 75) & (b < 78))
      if len(xs) >= 26 and np.ptp(xs) >= 27 and np.ptp(ys) >= 25:
        if abs(float(xs.mean()) - 27) <= 9 and abs(float(ys.mean()) - 27) <= 9:
          red.append(cell)

    r, g, b = crops[:, 4:39, 4:39].astype(np.int16).transpose(3, 0, 1, 2)
    arrow_pixels = (r > 147) & (g > 135) & (b < 78) & (r - g >= 13) & (r - g < 50)
    yellow = tuple(map(int, np.flatnonzero(arrow_pixels[:, 6:-6, 6:-6].sum(axis=(1, 2)) >= 9)))
    directions = []
    for cell in yellow:
      direction = _arrow_direction(arrow_pixels[cell])
      if direction is not None:
        directions.append((cell, *direction))
    return tuple(red), yellow, tuple(directions)

  @staticmethod
  def _selected_piece(normalized, points, owners):
    selected = None
    for cell, (x, y) in enumerate(points):
      if owners[cell] != _LOCAL_SEAT:
        continue
      patch = normalized[y - 31 : y + 32, x - 31 : x + 32]
      white = (patch.min(axis=2) >= 180) & (np.ptp(patch, axis=2) <= 26)
      # 白框包围棋子，横竖摆放均可。只在字形之外找四条连续的框边。
      for outline in (white, white.T):
        horizontal = outline[:, 11:52].mean(axis=1)
        vertical = outline[18:45, :].mean(axis=0)
        if (
          horizontal[7:17].max() >= 0.86
          and horizontal[46:56].max() >= 0.86
          and vertical[2:11].max() >= 0.86
          and vertical[52:61].max() >= 0.86
        ):
          if selected is not None:
            return None
          selected = cell
          break
    return selected

  def read(self, image, *, spectator_mode: bool | None = None):
    """Read a frame, using the explicit mode for visual interpretation when supplied."""
    if not isinstance(image, Image.Image):
      image = Image.fromarray(image)
    image = image.convert("RGB")
    rgb = np.asarray(image)
    previous = self._geometry if self._size == image.size else None
    geometry = _board_geometry(rgb, previous)
    if geometry is None:
      return None
    self._geometry, self._size = geometry, image.size
    points = tuple(geometry.map(x, y) for x, y in self._reference_points)
    width, height = image.size
    if not all(0 <= x < width and 0 <= y < height for x, y in points):
      return None
    step, hud_visible = self._step_status(rgb)

    normalized = np.asarray(geometry.normalize(image))
    crops = normalized[self._crop_y, self._crop_x]
    colors, clean = self._colors(crops)
    finish_points = []
    skip_visible, skip, spectating, setup_controls, setup_editable = self._controls(
      rgb, geometry, finish_points=finish_points
    )
    setting_up = setup_controls or self._setting_up(normalized)
    # 对局结算可能覆盖棋盘但留下右下角布阵按钮。
    setup_editable = setup_editable and read_dialog(rgb) is None
    spectator_rules = spectating if spectator_mode is None else spectator_mode
    owners, mapped = self._owners(colors, spectator_rules)
    kinds = self._kinds(crops, owners, spectator_rules, normalized)
    turn = None if setting_up else self._turn(rgb, geometry)
    match_started = not setting_up and (hud_visible or turn is not None or skip_visible)
    my_turn = skip_visible and not spectating and turn == _LOCAL_SEAT
    red, yellow, arrow_directions = self._markers(normalized, self._reference_points, crops)
    local_selection_visible = (my_turn and not spectator_rules) or (
      setup_editable and spectator_mode is False
    )
    selected = (
      self._selected_piece(normalized, self._reference_points, owners)
      if local_selection_visible and mapped
      else None
    )
    own_kinds = [kind for owner, kind in zip(owners, kinds) if owner == _LOCAL_SEAT]
    board_reliable = (
      clean
      and mapped
      and all(owners.count(owner) <= 25 for owner in range(4))
      and 0 <= skip[0] < width
      and 0 <= skip[1] < height
    )
    reliable = board_reliable and (
      spectator_rules
      or (
        _EMPTY not in own_kinds
        and all(own_kinds.count(kind) <= count for kind, count in enumerate(PIECE_COUNTS))
      )
    )
    return Frame(
      step,
      owners,
      kinds,
      my_turn,
      turn,
      red,
      yellow,
      points,
      skip,
      bool(reliable),
      spectating,
      setting_up,
      match_started,
      hud_visible,
      skip_visible,
      arrow_directions,
      selected,
      setup_editable,
      bool(board_reliable),
      finish_points[0] if setup_editable and len(finish_points) == 1 else None,
    )
