"""Recognize QQ role-edition dialogs and their explicitly labeled actions."""

import zlib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .dialog_labels import (
  _best,
  _countdown,
  _label_masks,
  _references,
  _score,
  _word_and_countdown,
  compact_timed_confirmation,
  negative_label,
)

_PANEL_RGB = np.array((175, 213, 154), np.int16)
_PANEL_WIDTH = 377
_SCORE_SIZE = (277, 278)


def _ink(*rows):
  return np.array([[pixel == "#" for pixel in row] for row in rows])


# QQ's compact title, draw text after the nickname, and literal action labels.
_COMPACT_CHROME = _ink(
  "..........#######.########.............##..................####",
  "########.##################.########.#####.....####...###.#####",
  "########.##########..#.#####################..#####...###.##...",
  "#.###..#.##.##..##.#######..##..###..#######.########.#########",
  "#.###..#.#..###.##.#######..###.###..#######.########.#########",
  "##.#####.#.#######.####.....##..###..#######..##.##.#.##..###.#",
  "##..##.#.#..##.###.######..#########.#######..#######.#########",
  "#......#.#########...###...#########.#.....#..#.......########.",
  "########.#.################.##..#.#.##.....#..#......#########.",
  "#######..#########.########.#####.####...###..#################",
  "..........#######....##........#..........##...######....#.....",
)

# 「请求和棋,」 as this client draws it. The sender's name before it has any width, and a long
# name pushes the end of the sentence out of the panel, so the phrase is searched for along the line.
_DRAW_PHRASE = _ink(
  ".................................#.................#...............##..#........",
  ".................................#................##...............##..#........",
  "................................#.....###........##......##...##................",
  "...####....#####.....####............##..##.......##.....##..##.....####........",
  ".##...##............##...#.....###...##..##.......##.....##..##....#...##.......",
  ".##....#............#....#....#####..##..#........##.....##..#....##....#.......",
  ".##.................#........##...##..###.........##......###.....##....#.......",
  ".##.........####....#........##...##..............##....###.#....##.....#.......",
  "###........#...##..##........##...##..............##........#..#.##.....#.......",
  "###.......##...##..##........##...##..............##.......#####.##.....#.......",
  ".##.......#######...#........##...##..............##......##.###.##.....#.......",
  ".##.......##........#.........#####...............##......##.###..##....#.......",
  ".###...#..##....#...##...#........................##.....##.......##....#...##..",
  ".###..##...#...##...###..#........................##.....#.........#...##...###.",
  "....###.....####......###.......................#####...............####.....##.",
  "....#.................##....................................................#...",
  "....#.................##........................................................",
  "....#..................#........................................................",
)

_DRAW_TAIL_VM = _ink(
  ".........#...............###.................#......................#........#...........",
  "....#...#...#....#........##........#.......###...#.................#........##...#...#..",
  "..#....###.###...##..###.##.#......##..#..#.#....#..................#.......#..#.....#..#",
  "..#....#.##.#....##..##..#..#......##..##.#.#.#..#.......#....###...#.....###....##.....#",
  "###......##......##...###...#......###.##.#.###.##.......#....#.#...#......#.....###...#.",
  "#.#......#.......##..#####..#......###..###.#.#..#............#.#...#.......#....###.....",
  "#.###............##..#...##.#.##...#.#......#..#.#............#.#...#.......#..#.###.....",
  "...##............##.......##..#...#.........###...#...........#.#...#.........#..##......",
  "...#..............................................#......................................",
)

_DRAW_TAIL = _ink(
  "...................#........#.........#....#..##.....................#........#.........",
  ".............##....#...#.#....................##................#....#........##...#....",
  "##...##......#.#...#...#.#..##........#.......###..##............#............#...##....",
  "....#....###.#.#...#...#...#..#......##..#....#...##.#..........................#......#",
  "....#....#.#.##....#...##..#..#......##..#........##....................######..#.......",
  "###.#....#.#.......#....#.##..#......##..#....###.##......##....##..........##..#.###...",
  "###.#....#.#.......#...#####..#.....####.#.##.###.##......##................##..#.###...",
  "#...#....###.......#...###.#..#.....####..##......##.........................#..#.###...",
  "#.#.##.............#...#...#..#.#...####......#.#.##.#.........#..#..#..........#.#.#...",
  "###..##...........###.......##..#...#.##.....####...#..........#..#.###.......##..###...",
  ".....##.................................................................................",
  "........................................................................................",
)

_DRAW_AGREE = _ink(
  "#############.........#........",
  "##..........#...#############..",
  "#...........#...#############..",
  "#...........#.....##.....##....",
  "#############..###############.",
  "#...........#....##.......###..",
  "#...........#....##.......##...",
  "#..#######..#....###########...",
  "#..#....##..#....##........#...",
  "#..#....##..#....###########...",
  "#..###.###..#....############..",
  "#..#######..#.........##....#..",
  "#..##.......#...#..#.....##..##",
  "#........####..##.#########....",
  "#........####..#...#######.....",
)

_DRAW_REJECT = _ink(
  "......#########.........#.......",
  "...#..##...............######...",
  "..##..#................######...",
  "########............####...#....",
  "..##..########......##########..",
  "...#..##.....#..###..###.###.#..",
  "..##..#......#...##..........#..",
  "..######.....#...........##..#..",
  "####..########...####.#########.",
  "..##..##....##...##...##....###.",
  "..##..##.....#...##...#......#..",
  "..##..##..........#####.........",
  "..##..##........###...#.......##",
  "####..##########.#....##########",
  "###...#########.......#########.",
)

_SCORE_TITLE = _ink(
  ".....#........#########.......#####..............",
  "....###......##.......#...##.##...##....##...##..",
  "##########...##.......#..##..##...##...##.....##.",
  ".....##......##..............#.....#.............",
  ".................................................",
  ".................................................",
  ".##..#..#....#........#...#..............##....##",
  ".##.##..##...#.######.##..##.#######....##.....##",
  "#######.##...####..##.##..##.....###....##.....##",
  "##.####.###..########.##..##.#######...###.....##",
  "##..###..##..##....#..##..##..##.###...##.....###",
  "##..##...##..#....#####...#...##.##...###..#####.",
)


_SCORE_CONFIRM = _ink(
  "........#...............#.......................................",
  ".......###..............##......................................",
  "#####..######...........###..........#......#.........##....#...",
  "..##.##...##.....###############....#....####.......####.....#..",
  ".##.##########...##...........##....#...#####......##.##.....#..",
  ".##############.....................#...##..#......##.##......#.",
  ".####.##.##..##...................##........#.........##......##",
  ".##.#.#########..################.##........#.........##......##",
  "###.#.##.##..##........###........##........#.........##......##",
  "###.#.##.##..##.....#...#.........##........#.........##......##",
  "###.#.##.##..##.....#...##........##........#.........##......##",
  ".##.#.#########.....#...########..##........#.........##......##",
  ".####.##.##..##...###...##........##........#.........##......##",
  ".#######.##..##..#####..#..........##.......#.........##.....###",
  ".##..###.##..##..#########..........#.......#.........##.....##.",
  ".....##..######.#.....###########...#........................##.",
  ".....................................##.....................##..",
)


@dataclass(frozen=True)
class Dialog:
  acknowledgment: tuple[int, int] | None = None
  decline: tuple[int, int] | None = None
  fingerprint: int | None = field(default=None, compare=False)
  settlement: bool = field(default=False, compare=False)
  draw_accept: tuple[int, int] | None = None


@lru_cache(maxsize=1)
def _templates():
  path = Path(__file__).with_name("assets") / "dialog_masks.npz"
  with np.load(path, allow_pickle=False) as data:
    return {key: data[key] for key in data.files}


def _pale(rgb):
  return np.all(np.abs(rgb.astype(np.int16) - _PANEL_RGB) <= 7, axis=-1)


def _runs(active):
  edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
  return zip(edges[::2], edges[1::2])


def _panel(rgb):
  height, width = rgb.shape[:2]
  cx, cy = width // 2, height // 2
  probe = rgb[cy - 12 : cy + 13 : 4, cx - 24 : cx + 25 : 6]
  if not probe.size or _pale(probe).mean() < 0.42:
    return None

  top = max(0, cy - round(height * 0.08))
  colors = _pale(rgb[top : cy + round(height * 0.12)])
  lhs = (~colors[:, : cx + 1][:, ::-1]).argmax(axis=1)
  rhs = (~colors[:, cx:]).argmax(axis=1)
  row = int(np.argmax(lhs + rhs))
  x1, x2 = cx - int(lhs[row]) + 1, cx + int(rhs[row])
  panel_width = x2 - x1
  if not width * 0.15 <= panel_width <= width * 0.66:
    return None
  if abs((x1 + x2) / 2 - cx) > 0.04 * width:
    return None

  ys = _pale(rgb[:, x1:x2:3]).mean(axis=1) >= 0.50
  # 抗锯齿的正文可能遮满数行，合并仍在同一面板横向范围内的浅色行。
  spans = []
  for y1, y2 in _runs(ys):
    if spans and y1 - spans[-1][1] <= max(2, round(panel_width * 0.04)):
      spans[-1] = spans[-1][0], y2
    else:
      spans.append((y1, y2))
  for y1, y2 in spans:
    if y1 <= top + row < y2 and height * 0.07 <= y2 - y1 <= height * 0.30:
      if abs((y1 + y2) / 2 - cy) <= 0.075 * height:
        return x1, int(y1), x2, int(y2)
  return None


def _resize_rgb(rgb, size):
  if rgb.shape[:2] == size[::-1]:
    return rgb
  return np.asarray(Image.fromarray(rgb).resize(size, Image.Resampling.BILINEAR))


def _patch(rgb, bounds, box, sy):
  x1, y1, x2, _ = bounds
  sx = (x2 - x1) / _PANEL_WIDTH
  left, top, right, bottom = box
  patch = rgb[
    max(0, y1 + round(top * sy)) : y1 + round(bottom * sy),
    max(0, x1 + round(left * sx)) : x1 + round(right * sx),
  ]
  if not patch.size:
    return None
  return _resize_rgb(patch, (right - left, bottom - top))


def _similarity(observed, reference):
  height, width = reference.shape
  padded = np.pad(observed, 2)
  variants = np.lib.stride_tricks.sliding_window_view(padded, (height, width))
  overlap = (variants & reference).sum(axis=(-1, -2))
  union = (variants | reference).sum(axis=(-1, -2))
  return float(np.max(overlap / np.maximum(union, 1)))


def _normalized_ink(mask, reference):
  if mask is None:
    return 0.0
  image = Image.fromarray(np.uint8(mask) * 255)
  ink = np.asarray(image.resize(reference.shape[::-1], Image.Resampling.BILINEAR)) >= 100
  return _score(ink, reference)


def _chrome_scale(rgb, bounds, templates):
  sx = (bounds[2] - bounds[0]) / _PANEL_WIDTH
  compact = _patch(rgb, bounds, (26, -44, 157, -16), sx)
  if compact is not None:
    r, g, b = compact.astype(np.int16).transpose(2, 0, 1)
    gold = (r >= 131) & (g - b >= 62) & (np.abs(r - g) < 28)
    text = _trim(gold)
    if (
      text is not None
      and 92 <= text.shape[1] <= 122
      and _normalized_ink(text, _COMPACT_CHROME) >= 0.65
    ):
      return sx
  best_score, best_scale = 0.0, None
  references = (templates["title"], templates["title_compact"])
  # 桌面与沙盒的标题字形不同。只用标题估算纵向比例，正文高度不参与。
  for factor in (1.0, 0.9, 1.1, 0.8, 1.2, 2 / 3, 1.5):
    sy = sx * factor
    title = _patch(rgb, bounds, (28, -43, 154, -21), sy)
    if title is None:
      continue
    red, green, blue = title.astype(np.int16).transpose(2, 0, 1)
    gold = (green - blue >= 62) & (np.abs(red - green) < 28)
    score = max(
      _similarity(gold & (red >= level) & (red - blue >= level - 76), reference)
      for level in (131, 146, 158, 216)
      for reference in references
    )
    if score > best_score:
      best_score, best_scale = score, sy
    if score >= 0.93:
      break
  return best_scale if best_score >= 0.40 else None


def _trim(mask):
  ys, xs = np.nonzero(mask)
  if not len(xs):
    return None
  return mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def _glyph_score(mask, reference):
  height, width = reference.shape
  if not (0.65 <= mask.shape[0] / height <= 1.4 and 0.65 <= mask.shape[1] / width <= 1.4):
    return 0.0
  image = Image.fromarray(np.uint8(mask) * 255)
  resized = np.asarray(image.resize((width, height), Image.Resampling.BILINEAR)) >= 100
  return _similarity(resized, reference)


def _label_matches(dark, templates):
  glyphs = [_trim(dark[:, start:end]) for start, end in _runs(dark.any(axis=0))]
  if len(glyphs) not in (5, 6) or any(glyph is None for glyph in glyphs):
    return False
  prefix = [
    _glyph_score(actual, templates[name])
    for actual, name in zip(glyphs[:2], ("confirm1", "confirm2"))
  ]
  parentheses = (
    _glyph_score(glyphs[2], templates["open"]),
    _glyph_score(glyphs[-1], templates["close"]),
  )
  if min(prefix) < 0.48 or sum(prefix) < 1.04 or min(parentheses) < 0.53:
    return False
  digits = [_trim(x) for x in templates["digits"]]
  return all(
    max(_glyph_score(actual, digit) for digit in digits) >= 0.53 for actual in glyphs[3:-1]
  )


def _timed_label(button, templates):
  # 从同一行两端估计底色，缩放后仍可区分浅化笔画和按钮渐变。
  green = button[:, :, 1]
  if _label_matches(green < 112, templates):
    return True
  background = np.median(np.column_stack((green[:, :4], green[:, -4:])), axis=1)
  contrast = background[:, None] - green
  return any(
    _label_matches(contrast >= level, templates) for level in (44, 49, 54, 59, 64)
  ) or compact_timed_confirmation(button, templates)


def _panel_buttons(rgb, bounds, sy):
  left, top, right, bottom = bounds
  panel_height = round((bottom - top) / sy)
  panel = _resize_rgb(rgb[top:bottom, left:right], (_PANEL_WIDTH, panel_height))
  search_top = max(0, panel_height - 56)
  underside = ~_pale(panel[search_top : panel_height - 4])
  buttons = []
  for x1, x2 in _runs(underside.sum(axis=0) >= 10):
    if not 38 <= x2 - x1 <= 170:
      continue
    rows = underside[:, x1:x2].mean(axis=1) > 0.60
    for y1, y2 in _runs(rows):
      if 21 <= y2 - y1 <= 46:
        buttons.append((int(x1), int(y1 + search_top), int(x2), int(y2 + search_top)))
  return panel, buttons


def _green_button(panel, button):
  x1, y1, x2, y2 = button
  upper = panel[y1 + 5 : y1 + 9, x1 + 8 : x2 - 8]
  lower = panel[y2 - 10 : y2 - 5, x1 + 8 : x2 - 8]
  red, green, blue = np.median(upper, axis=(0, 1))
  # 鼠标悬停时按钮仍为绿色，不过纵向渐变的方向会对调。
  return green - red >= 24 and green - blue >= 23 and abs(green - np.median(lower[:, :, 1])) >= 25


def _button_text(panel, button):
  x1, y1, x2, _ = button
  return panel[y1 + 6 : y1 + 25, x1 + 4 : x2 - 4]


def _button_center(bounds, panel, button):
  left, top, right, bottom = bounds
  x1, y1, x2, y2 = button
  return (
    round(left + (x1 + x2) / 2 * (right - left) / panel.shape[1]),
    round(top + (y1 + y2) / 2 * (bottom - top) / panel.shape[0]),
  )


def _verified_buttons(panel, buttons):
  return [
    bounds
    for bounds in buttons
    if 65 <= bounds[2] - bounds[0] <= 96
    and 26 <= bounds[3] - bounds[1] <= 39
    and 30 <= panel.shape[0] - bounds[1] <= 52
    and _green_button(panel, bounds)
  ]


def _panel_actions(panel, buttons, templates, info_icon):
  # 任意未识别的额外按钮都会阻止单按钮确认。双按钮及三按钮只找明确拒绝字样。
  verified = _verified_buttons(panel, buttons)
  if len(buttons) != len(verified):
    return None, None
  if len(verified) == 1 and info_icon:
    button = verified[0]
    if abs((button[0] + button[2]) / 2 - _PANEL_WIDTH / 2) <= 9 and _timed_label(
      _button_text(panel, button), templates
    ):
      return button, None
  if len(verified) in (2, 3) and np.ptp([button[1] for button in verified]) <= 4:
    declines = [
      button for button in verified if negative_label(_button_text(panel, button), templates)
    ]
    if len(declines) == 1:
      return None, declines[0]
  return None, None


# Real requests score 0.69 and up: the name before the phrase shifts it by a fraction of a pixel.
_DRAW_PHRASE_FIT = 0.62


def _draw_phrase(text):
  """Best overlap of the draw-request phrase anywhere along the dialog's line of text."""
  height, width = _DRAW_PHRASE.shape
  if text.shape[1] < width:
    return 0.0
  rows = np.pad(text, ((2, max(2, height - text.shape[0] + 2)), (0, 0)))
  windows = np.lib.stride_tricks.sliding_window_view(rows, (height, width))
  overlap = (windows & _DRAW_PHRASE).sum(axis=(-1, -2))
  union = (windows | _DRAW_PHRASE).sum(axis=(-1, -2))
  return float((overlap / np.maximum(union, 1)).max())


def _draw_reply(panel, buttons, templates):
  if len(buttons) != 2 or len(_verified_buttons(panel, buttons)) != 2:
    return None
  agree, reject = sorted(buttons)
  if abs(agree[1] - reject[1]) > 4:
    return None
  text = _trim(panel[12:-55, 74:-12, 1] < 125)
  if text is None or not (14 <= text.shape[0] <= 23 and text.shape[1] >= 178):
    return None
  # The invariant request suffix excludes the sender's nickname.
  vm_tail = _normalized_ink(text[:, -178:], _DRAW_TAIL_VM) >= 0.85 or _draw_phrase(text) >= _DRAW_PHRASE_FIT
  if not vm_tail and _normalized_ink(text[:, -178:], _DRAW_TAIL) < 0.57:
    return None
  if not _agree_label(panel, agree):
    return None
  if vm_tail or _reject_label(panel, reject, templates):
    return agree, reject
  return None


def _agree_label(panel, button):
  references = _references()
  masks = _label_masks(_button_text(panel, button), (36, 40, 44, 52, 60, 66))
  return any(_best(mask, (_DRAW_AGREE, *references["agree"])) >= 0.60 for mask in masks)


def _reject_label(panel, button, templates):
  references = _references()
  rejects = (_DRAW_REJECT, *references["reject"])
  return any(
    _best(mask, rejects) >= 0.65
    or any(
      _best(word, rejects) >= 0.60 and _countdown(countdown, templates, references)
      for word, countdown in _word_and_countdown(mask)
    )
    for mask in _label_masks(_button_text(panel, button), (36, 40, 44, 52, 60, 66))
  )


def _timed_request(panel, buttons, templates):
  """Any request an opponent sends asks 同意 / 拒绝(n). Refusing is safe whatever its wording."""
  if len(buttons) != 2 or len(_verified_buttons(panel, buttons)) != 2:
    return None
  agree, reject = sorted(buttons)
  if abs(agree[1] - reject[1]) > 4:
    return None
  if _agree_label(panel, agree) and not _agree_label(panel, reject) and _reject_label(panel, reject, templates):
    return reject
  return None


def _score_rim(rgb):
  red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
  return (red >= 131) & (green >= 170) & (green - red >= 23) & (green - blue >= 28) & (blue >= 90)


def _score_bounds(rgb):
  height, width = rgb.shape[:2]
  cx, cy = width // 2, height // 2
  probe = rgb[cy - 12 : cy + 13 : 4, cx - 24 : cx + 25 : 6]
  table_color = np.all(np.abs(probe.astype(np.int16) - (72, 140, 112)) <= 12, axis=-1)
  if table_color.mean() < 0.45:
    return None

  search = round(min(220, height * 0.35))
  start, end = cy - search, cy + search
  rim_rows = _score_rim(rgb[start:end, cx - 30 : cx + 30 : 3]).mean(axis=1) >= 0.72
  rails = [(int(y1 + start), int(y2 + start)) for y1, y2 in _runs(rim_rows)]
  if not rails or not rails[0][0] < cy < rails[-1][0]:
    return None
  top, bottom = rails[0][0], rails[-1][1]
  bottom_rail = _score_rim(rgb[rails[-1][0] : bottom]).mean(axis=0) >= 0.35
  width_ranges = ((int(x1), int(x2)) for x1, x2 in _runs(bottom_rail) if x1 < cx < x2)
  horizontal = next(width_ranges, None)
  if horizontal is None:
    return None
  left, right = horizontal
  score_width, score_height = right - left, bottom - top
  if not (
    0.12 * width <= score_width <= 0.55 * width
    and 0.16 * height <= score_height <= 0.65 * height
    and 0.63 <= score_width / score_height <= 1.60
    and abs((left + right) / 2 - cx) <= width * 0.023
    and abs((top + bottom) / 2 - cy) <= height * 0.055
  ):
    return None
  return left, top, right, bottom


def _score_dialog(rgb, *, match_context=False):
  bounds = _score_bounds(rgb)
  if bounds is None:
    return None
  left, top, right, bottom = bounds
  panel = _resize_rgb(rgb[top:bottom, left:right], _SCORE_SIZE)
  red, green, blue = panel.astype(np.int16).transpose(2, 0, 1)
  title = (red[13:39, 113:214] > 145) & (red[13:39, 113:214] - blue[13:39, 113:214] > 47)
  question = ((red > 143) & (green > 140) & (red - blue > 97))[200:224, 21:273]
  # 结算卡的金色标题、蓝绿色表格和横贯底部的黄色保存询问独立于按钮标签。
  if title.mean() < 0.10:
    return None
  if (
    not match_context
    and min(block.mean() for block in np.array_split(question, 4, axis=1)) >= 0.040
  ):
    # 结算时由用户决定是否保存棋谱。仍需识别覆盖棋盘的结算画面。
    return Dialog(settlement=True)
  if _normalized_ink(_trim(title), _SCORE_TITLE) < 0.65:
    return None
  region = panel[222:267, 20:257].astype(np.int16)
  background = np.median(panel[222:267, 20:36], axis=1)
  foreground = np.max(np.abs(region - background[:, None]), axis=2) >= 27
  buttons = []
  for x1, x2 in _runs(foreground.sum(axis=0) >= 10):
    if not 62 <= x2 - x1 <= 99:
      continue
    for y1, y2 in _runs(foreground[:, x1:x2].mean(axis=1) >= 0.45):
      button = (x1 + 20, y1 + 222, x2 + 20, y2 + 222)
      if 23 <= y2 - y1 <= 38 and _green_button(panel, button):
        buttons.append(button)
  if match_context and len(buttons) == 2:
    first, second = sorted(buttons)
    if abs(first[1] - second[1]) <= 4 and first[2] < _SCORE_SIZE[0] / 2 < second[0]:
      return Dialog(acknowledgment=_button_center(bounds, panel, second), settlement=True)
  if len(buttons) == 1:
    button = buttons[0]
    if abs((button[0] + button[2]) / 2 - _SCORE_SIZE[0] / 2) <= 7:
      text = _button_text(panel, button)
      if (
        match_context
        or _timed_label(text, _templates())
        or any(
          _score(mask, _SCORE_CONFIRM) >= 0.60 for mask in _label_masks(text, (34, 40, 44, 52, 60))
        )
      ):
        return Dialog(acknowledgment=_button_center(bounds, panel, button), settlement=True)
  return Dialog(settlement=True)


def read_dialog(rgb, *, match_context=False) -> Dialog | None:
  """Identify a centered QQ modal and verified actions in client pixels."""
  rgb = np.asarray(rgb)
  if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] < 300 or rgb.shape[1] < 400:
    return None
  bounds = _panel(rgb)
  if bounds is None:
    return _score_dialog(rgb, match_context=match_context)
  templates = _templates()
  sy = _chrome_scale(rgb, bounds, templates)
  if sy is None:
    return _score_dialog(rgb, match_context=match_context)
  icon = _patch(rgb, bounds, (27, 22, 72, 67), sy)
  if icon is None:
    return Dialog()
  r, g, b = icon.astype(np.int16).transpose(2, 0, 1)
  green_icon = (g - r >= 18) & (g - b >= 65)
  green_ink = (r < 114) & (g >= 88) & (g < 197) & (b < 75) & (g - r > 34)
  info_icon = (
    _similarity(green_icon, templates["icon"]) >= 0.72
    and _similarity(green_ink, templates["icon_ink"]) >= 0.51
  )
  panel, buttons = _panel_buttons(rgb, bounds, sy)
  acknowledgment, decline = _panel_actions(panel, buttons, templates, info_icon)
  if (
    match_context
    and info_icon
    and acknowledgment is None
    and len(buttons) == 1
    and _verified_buttons(panel, buttons) == buttons
  ):
    one = buttons[0]
    if abs((one[0] + one[2]) / 2 - _PANEL_WIDTH / 2) <= 9:
      acknowledgment = one
  draw = _draw_reply(panel, buttons, templates)
  if draw is not None:
    _, decline = draw
  if decline is None and acknowledgment is None:
    decline = _timed_request(panel, buttons, templates)
  if acknowledgment is None and decline is None and draw is None:
    return Dialog()
  # 浅底色内的正文可用于分辨接连弹出的不同提示，按钮倒计时不参与。
  text_ink = panel[8:-54, 74:-16, 1] < 125
  return Dialog(
    acknowledgment=_button_center(bounds, panel, acknowledgment) if acknowledgment else None,
    decline=_button_center(bounds, panel, decline) if decline else None,
    fingerprint=zlib.crc32(np.packbits(text_ink).tobytes()),
    draw_accept=_button_center(bounds, panel, draw[0]) if draw else None,
  )
