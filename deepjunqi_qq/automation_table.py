"""从 QQ 对局客户区识别托管所需的可见控件。"""

from dataclasses import dataclass

import numpy as np
from PIL import Image

from .dialog import (
  _button_center,
  _button_text,
  _chrome_scale,
  _green_button,
  _panel,
  _panel_buttons,
  _templates,
  read_dialog,
)
from .dialog_labels import _best, _label_masks, _references, _score, _trim
from .formation import visible_layout
from .vision import _runs, _white


def _mask(*rows):
  return np.array([[pixel == "#" for pixel in row] for row in rows])


_DRAW_OFFER = _mask(
  "......#....................",
  "......#..##....######.###..",
  "..##########...#####.######",
  "#############....##..##..##",
  "......#....#...########..##",
  ".##...##..###..########..##",
  ".###..##.###....###..##..##",
  "..##..#####.....####.##..##",
  "....######.....########..##",
  "..###.#.###....####.###..##",
  ".###..#..###..##.##..##..##",
  "###..##...###....##..######",
  "#..####....#.....##..#####.",
  ".....#.....................",
)


_RESIGN = _mask(
  "..#........................",
  "..#...#####....####.######.",
  "..##.######...#####.######.",
  "#######..##...##.######.##.",
  ".######..####.##.#.#.####..",
  "..#.##....##..####.#######.",
  "..##.#######..##.##########",
  ".###########..##.#########.",
  "####.##...##..##.##########",
  "..#..###.##...######..##...",
  "..#...####....####.########",
  "..#...#####...##...########",
  "###.####.####.##......##...",
  ".#..##.....##..#...........",
)

# 当前 QQ 字体下「您确定要投降吗?」的正文，按两个实际界面规格归一化。
_RESIGN_QUESTIONS = (
  # The same question rendered with a non-GBK system code page.
  np.unpackbits(np.frombuffer(bytes.fromhex(
    "2020000008000001800006003801100600300000c00f00370bca0221b22401c68de17bd0c656540038d03c2f7218daca80c7002404ee4318795c18600c808ce8658f2b80040190119d6c33a7400080120232bf8654090010024046fc4ac2c1e002003018c3897000000040000018000000"
  ), dtype=np.uint8), count=900).reshape(12, 75).astype(bool),
  _mask(
    ".##.......#.........................#.........#.................#..........",
    "......#.................##..............#.........##...........##..........",
    ".........####.........####...#.##...##..##...##..###.#.....................",
    ".##......#..#.........##.#...#........#.##....#.####.#.#.......##...#...##.",
    ".##..#.#.#............##.#.........#..####....#.####.#.#..#.#..##...##....#",
    ".##..#.#.##...........##.#.........#..#.......#..###......#.#..##..###....#",
    ".##..#.#.###.....##.....##.........#..#.......#...##..###.#.#..##..#.#.....",
    ".##..#.#.#..............##.........#..#.......#...##..#.#.#.#..##..#..#..#.",
    "#..#..#..#..............##.........#..#.......#...##..#.#.#####..#.#.......",
    "#..#.....#..#...........##....................#...##....#.#...#..#...#..##.",
    "#..#.....###............##...........#.......##...##......#...#..#..#......",
    ".........................#.........................#.......................",
  ),
  _mask(
    "..##...#............................#..........................#...........",
    ".##....#..#.........................#.........#................##..........",
    "..#.......##..........####..##.##...##..#....#...###.#.#.......#...........",
    ".##......##.#.........####...#.......##.##...#..####.#.#.......#...##...###",
    ".##..##.###...........####.........#..####...#..####.#....#.#..##...#..#..#",
    ".##..##.###......##....###.........#..#......#...###..#...#.#..##..###....#",
    ".###.##.###............###.........#..#......#....##..###.#.#.###..#.##..#.",
    "####.######............###.........#..#......#....##..#.#.###.###..#.##..#.",
    "##.#..#####............###.........#..#......#....##..#.#.###.#.#..#.#.....",
    "##.#.....##............###...........##......##...##...##.#...#.##.#....##.",
    "#..#.....###...........###..........#........##...##..........#..#..#......",
    ".......................###........................##.......................",
  ),
)


@dataclass(frozen=True)
class TableControls:
  """已识别坐标位于客户区，点击前仍需重新抓图核对。"""

  ready: tuple[int, int] | None = None
  resign: tuple[int, int] | None = None
  settled: bool = False
  resign_confirmation: tuple[int, int] | None = None
  result_ack: tuple[int, int] | None = None
  draw_offer: tuple[int, int] | None = None
  draw_accept: tuple[int, int] | None = None


def _orange_actions(rgb, skip):
  height, width = rgb.shape[:2]
  x, y = skip
  if not (0 <= x < width and 0 <= y < height):
    return {}
  radius = round(width * 0.066)
  left, right = max(0, x - radius), min(width, x + radius)
  region = rgb[y:, left:right]
  red, green, blue = region.astype(np.int16).transpose(2, 0, 1)
  orange = (red >= 195) & (green >= 75) & (green <= 185) & (blue < 110) & (red - green > 48)
  matches = {"resign": [], "draw_offer": []}
  for y1, y2 in _runs(orange.sum(axis=1) >= max(22, round(width * 0.027))):
    h = y2 - y1
    center_y = y + (y1 + y2) // 2
    if not 9 <= h <= 60:
      continue
    down = (center_y - y) / h
    if 2.3 <= down <= 3.95:
      action, reference = "resign", _RESIGN
    elif 1.06 <= down <= 1.9:
      action, reference = "draw_offer", _DRAW_OFFER
    else:
      continue
    strip = orange[y1:y2]
    for x1, x2 in _runs(strip.mean(axis=0) >= 0.24):
      w = x2 - x1
      center_x = left + (x1 + x2) // 2
      if not (32 <= w <= 195 and w / h >= 1.8 and abs(center_x - x) <= w * 0.13):
        continue
      inset_x, inset_y = round(w * 0.22), round(h * 0.16)
      label = region[y1 + inset_y : y2 - inset_y, x1 + inset_x : x2 - inset_x]
      if _score(_trim(_white(label)), reference) >= 0.63:
        matches[action].append((int(center_x), int(center_y)))
  return {action: points[0] for action, points in matches.items() if len(points) == 1}


def _match_resign_question(panel):
  text = _trim(panel[12:-55, 78:-12, 1] < 125)
  if text is None or not (13 <= text.shape[0] <= 22 and 127 <= text.shape[1] <= 172):
    return False
  image = Image.fromarray(np.uint8(text) * 255)
  mask = np.asarray(image.resize((75, 12), Image.Resampling.BILINEAR)) >= 92
  return _best(mask, _RESIGN_QUESTIONS) >= 0.62


def _resign_confirmation(rgb, dialog):
  if dialog.decline is None or dialog.acknowledgment is not None:
    return None
  bounds = _panel(rgb)
  if bounds is None or (scale := _chrome_scale(rgb, bounds, _templates())) is None:
    return None
  panel, buttons = _panel_buttons(rgb, bounds, scale)
  if len(buttons) != 2 or not all(_green_button(panel, button) for button in buttons):
    return None
  if not _match_resign_question(panel):
    return None

  # 仅接收确定和取消，排除来其他席的同意、拒绝请求。
  yes, no = sorted(buttons)
  if _button_center(bounds, panel, no) != dialog.decline:
    return None
  references = _references()
  for button, word in ((yes, "confirm"), (no, "cancel")):
    text = _button_text(panel, button)
    if not any(_best(mask, references[word]) >= 0.65 for mask in _label_masks(text, (44, 52, 60))):
      return None
  return _button_center(bounds, panel, yes)


def read_table_controls(rgb, *, frame=None, dialog=None):
  """读取托管控件及已核实的对局弹窗操作。"""
  rgb = np.asarray(rgb)
  if rgb.ndim != 3 or rgb.shape[2] != 3:
    return TableControls()
  dialog = read_dialog(rgb) if dialog is None else dialog
  if dialog is not None:
    return TableControls(
      settled=dialog.settlement,
      resign_confirmation=_resign_confirmation(rgb, dialog),
      result_ack=dialog.acknowledgment if dialog.settlement else None,
      draw_accept=dialog.draw_accept,
    )
  if frame is None:
    return TableControls()
  if frame.setup_editable and frame.setting_up and not frame.match_started and not frame.spectating:
    ready = frame.setup_finish if visible_layout(frame) is not None else None
    return TableControls(ready=ready)
  if (
    frame.reliable
    and frame.match_started
    and frame.my_turn
    and frame.skip_visible
    and not frame.spectating
  ):
    return TableControls(**_orange_actions(rgb, frame.skip))
  return TableControls()
