"""Screen-only room geometry and positive empty-seat evidence."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from deepjunqi_qq.lobby_vision import _CHAIR, _QUESTION, read_room
from deepjunqi_qq.visual_lobby import VisualLobby, _number


def test_table_number_with_selected_border_or_touching_digits():
  one = np.array([list(row) for row in ("00111", "11111", *("00011",) * 7)]) == "1"
  three = np.array([list(row) for row in (
    "0111110", "1110110", "0000110", "0000110", "0111100", "0000110", "0000111", "1100110", "0111110",
  )]) == "1"
  templates = {f"digit{i}": np.zeros((9, 4), dtype=bool) for i in range(10)}
  templates.update(digit1=one, digit3=three)
  fixtures = Path(__file__).parent / "fixtures"
  with Image.open(fixtures / "qq-adjacent-table-digits.png") as image:
    assert _number(np.asarray(image), (0, 0, *image.size), templates) == "31"
  templates["digit7"] = one.copy()
  templates["digit7"][-1] = (True, True, False, False, False)
  with Image.open(fixtures / "qq-selected-table-number.png") as image:
    rgb, bounds = np.asarray(image), (0, 0, *image.size)
    assert _number(rgb, bounds, templates) is None
    templates["digit7"] = np.zeros((9, 4), dtype=bool)
    assert _number(rgb, bounds, templates) == "1"


def test_only_local_ready_badge_unlocks_ready_sequence():
  fixtures = Path(__file__).parent / "fixtures"
  board = np.zeros((570, 800, 3), dtype=np.uint8)
  adapter = SimpleNamespace(templates={})
  with Image.open(fixtures / "qq-own-ready-compact.png") as ready:
    board[120:211, 344:456] = ready
    board[416:507, 344:456] = ready
  assert VisualLobby.ready_badge(adapter, board)
  with Image.open(fixtures / "qq-own-ready-editable.png") as editable:
    board[416:507, 344:456] = editable
  assert not VisualLobby.ready_badge(adapter, board)


def room_pixels(pitch):
  window = Image.new("RGB", (850, 660), (235, 234, 232))
  draw = ImageDraw.Draw(window)
  draw.rectangle((8, 122, 721, 642), fill=(5, 67, 108))
  for y in (220, 370, 520):
    for column in range(4):
      x = 80 + column * pitch
      color = (161, 161, 161) if column % 2 else (216, 192, 152)
      draw.rounded_rectangle((x - 25, y - 26, x + 25, y + 26), radius=10, fill=color)
  return np.array(window)


def paint_seat(rgb, x, y, *, question):
  def scale(mask):
    image = Image.fromarray(np.uint8(mask) * 255)
    return np.asarray(image.resize((29, 29), Image.Resampling.NEAREST)) > 0

  icon = rgb[y - 14 : y + 15, x - 14 : x + 15]
  icon[scale(_CHAIR)] = 63, 82, 117
  if question:
    icon[scale(_QUESTION)] = 111, 134, 165


def table_near(grid, x, y):
  return next(
    (t for t in grid.tables if abs(t.center[0] - x) <= 3 and abs(t.center[1] - y) <= 3), None
  )


@pytest.mark.parametrize(("pitch", "scale"), [(159, 1), (173, 1), (159, 0.8), (173, 1.2)])
def test_fits_room_across_desk_spacing_and_display_scales(pitch, scale):
  rgb = room_pixels(pitch)
  paint_seat(rgb, 84, 172, question=True)
  paint_seat(rgb, 130, 220, question=False)
  paint_seat(rgb, 84, 267, question=True)
  image = Image.fromarray(rgb).resize(
    (round(850 * scale), round(660 * scale)), Image.Resampling.BILINEAR
  )

  grid = read_room(image)
  assert grid is not None and len(grid.tables) == 12
  assert grid.obstructions == ()
  table = table_near(grid, 80 * scale, 220 * scale)
  assert table is not None and table.number_bounds is not None
  assert tuple(seat.empty for seat in table.seats) == (True, None, True, None)
  north, east, south, west = (seat.center for seat in table.seats)
  assert north[1] < east[1] < south[1]
  assert west[0] < south[0] < east[0]


def test_popup_over_desk_or_seat_masks_only_the_covered_regions():
  rgb = room_pixels(159)
  paint_seat(rgb, 402, 472, question=True)
  paint_seat(rgb, 84, 472, question=True)
  grid = read_room(rgb)
  assert table_near(grid, 398, 520).seats[0].empty

  rgb[343:488, 352:499] = 245, 247, 250
  grid = read_room(rgb)
  assert grid.obstructions
  assert table_near(grid, 398, 370) is None
  assert table_near(grid, 398, 520).seats[0].empty is None
  assert table_near(grid, 80, 520).seats[0].empty


def test_room_color_and_blue_avatar_shapes_do_not_establish_a_desk():
  rgb = room_pixels(159)
  rgb[122:643, 8:722] = 5, 67, 108
  for x in (80, 239, 398, 557):
    for y in (220, 370, 520):
      paint_seat(rgb, x, y, question=True)
  assert read_room(rgb) is None


def _lobby_page(monkeypatch):
  import cv2

  from deepjunqi_qq import visual_lobby

  rng = np.random.default_rng(7)
  rgb = np.full((728, 1366, 3), 255, np.uint8)
  rgb[10:70, 10:90] = rng.integers(0, 255, (60, 80, 1), dtype=np.uint8)
  rgb[60:80, 100:180] = rng.integers(0, 255, (20, 80, 1), dtype=np.uint8)
  gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
  notice = rng.integers(0, 255, (44, 248), dtype=np.uint8)
  adapter = SimpleNamespace(
    templates={"account": np.array(7), "room_name": np.array("room"), "logo": gray[10:70, 10:90].copy(),
               "header": gray[60:80, 100:180].copy(), "warning": rng.integers(0, 255, (30, 30), dtype=np.uint8),
               "crumb": rng.integers(0, 255, (12, 40), dtype=np.uint8),
               "section": rng.integers(0, 255, (12, 40), dtype=np.uint8), "no_seat_available": notice},
    config=SimpleNamespace(own_id=7, game_name="game", room_name="room"), verified=None, blank_since=None)
  clock = SimpleNamespace(value=100.0)
  monkeypatch.setattr(visual_lobby.time, "monotonic", lambda: clock.value)
  tree = SimpleNamespace(modal_bounds=None, bounds=None, pid=1, hwnd=2)
  return adapter, rgb, notice, clock, tree


def test_full_room_notice_is_acknowledged_with_its_right_button(monkeypatch):
  from deepjunqi_qq.automation import Action, Blocker

  adapter, rgb, notice, clock, tree = _lobby_page(monkeypatch)
  rgb[334:378, 586:834] = notice[:, :, None]
  result = VisualLobby._pixels(adapter, rgb, tree)
  assert result.observation.blocker is Blocker.FULL
  target, = result.targets
  assert target.action is Action.RETURN_ROOM and target.element.rect[:2] == (731, 438)


def test_empty_room_page_returns_to_the_room_list_only_after_a_page_load_has_had_time(monkeypatch):
  from deepjunqi_qq.automation import Action, Phase

  adapter, rgb, notice, clock, tree = _lobby_page(monkeypatch)
  assert VisualLobby._pixels(adapter, rgb, tree) is None
  clock.value += 19
  assert VisualLobby._pixels(adapter, rgb, tree) is None
  clock.value += 2
  result = VisualLobby._pixels(adapter, rgb, tree)
  target, = result.targets
  assert result.observation.phase is Phase.GAME and target.action is Action.JOIN_ROOM
  assert target.element.rect[:2] == (75, 111)
  loaded = rgb.copy()
  loaded[300:320, 300:400] = 0
  assert VisualLobby._pixels(adapter, loaded, tree) is None and adapter.blank_since is None
