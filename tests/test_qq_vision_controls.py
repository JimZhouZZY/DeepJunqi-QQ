"""Regression cases for QQ's visible controls and board markers."""

from types import SimpleNamespace

import junqi
import numpy as np

from deepjunqi_qq.automation_table import _DRAW_OFFER, _RESIGN, read_table_controls
from deepjunqi_qq.vision import Vision, _axis_profile, _Geometry, _rescale_mask


def paint_button(rgb, vision, label, *, y, cover=None):
  x, width, height = 1024, 89, 24
  rgb[y : y + height, x : x + width] = 248, 124, 24
  texts = {
    "skip": vision._skip_text,
    "replay": vision._replay_text,
    "finish": vision._setup_controls[0],
    "load": vision._setup_controls[1],
    "save": vision._setup_controls[2],
  }
  dx = round(width * (0.29 if label == "skip" else 0.16))
  dy = round(height * 0.16)
  text = rgb[y + dy : y + height - dy, x + dx : x + width - dx]
  text[_rescale_mask(texts[label], text.shape[:2][::-1])] = 248, 252, 248
  if cover is not None:
    rgb[y - 50 :, x + cover :] = 248, 248, 248


def button_scene(vision, label, *, y, cover=None):
  rgb = np.empty((915, 1221, 3), dtype=np.uint8)
  rgb[:] = 64, 64, 36
  paint_button(rgb, vision, label, y=y, cover=cover)
  return rgb


def test_clear_skip_is_distinct_from_replay_and_other_button_rows():
  vision = Vision(junqi.board())
  geometry = _Geometry(1, 1, 0, 0)
  skip = button_scene(vision, "skip", y=790)
  replay = button_scene(vision, "replay", y=866)
  different_row = button_scene(vision, "skip", y=866)

  assert vision._controls(skip, geometry) == (True, (1068, 802), False, False, False)
  assert vision._controls(replay, geometry)[:3:2] == (False, True)
  assert vision._controls(different_row, geometry)[:3:2] == (False, False)


def test_chat_bubble_over_skip_keeps_the_own_turn_and_skip_position():
  from pathlib import Path

  from PIL import Image

  # VM b, 2026-12-14 21:23: an opponent's chat bubble hid Skip for the whole turn and the move timed out.
  image = Image.open(Path(__file__).parent / "fixtures" / "qq-chat-bubble-over-skip.png")
  frame = Vision(junqi.board()).read(image)

  assert frame.my_turn and frame.skip_visible
  assert abs(frame.skip[0] - 781) <= 3 and abs(frame.skip[1] - 567) <= 4


def test_resign_target_needs_exact_enabled_button_and_own_turn():
  vision = Vision(junqi.board())
  rgb = button_scene(vision, "skip", y=790)
  button = rgb[864:891, 1024:1113]
  label = button[7:21, 31:58]
  button[:] = 248, 124, 24
  label[_RESIGN] = 248, 252, 248
  frame = SimpleNamespace(
    reliable=True,
    setup_editable=False,
    match_started=True,
    my_turn=True,
    skip_visible=True,
    spectating=False,
    skip=(1068, 802),
  )
  assert read_table_controls(rgb, frame=frame).resign == (1068, 877)

  frame.my_turn = False
  assert read_table_controls(rgb, frame=frame).resign is None
  frame.my_turn = True
  button[:] = 124, 124, 124
  label[_RESIGN] = 248, 252, 248
  assert read_table_controls(rgb, frame=frame).resign is None

  paint_button(rgb, vision, "skip", y=864)
  assert read_table_controls(rgb, frame=frame).resign is None


def test_draw_offer_requires_enabled_middle_row_and_exact_label():
  vision = Vision(junqi.board())
  rgb = button_scene(vision, "skip", y=790)
  frame = SimpleNamespace(
    reliable=True,
    setup_editable=False,
    match_started=True,
    my_turn=True,
    skip_visible=True,
    spectating=False,
    skip=(1068, 802),
  )
  button = rgb[826:853, 1024:1113]
  label = button[7:21, 31:58]
  button[:] = 248, 124, 24
  label[_DRAW_OFFER] = 248, 252, 248
  assert read_table_controls(rgb, frame=frame).draw_offer == (1068, 839)
  assert read_table_controls(rgb, frame=frame).resign is None

  frame.my_turn = False
  assert read_table_controls(rgb, frame=frame).draw_offer is None
  frame.my_turn = True
  button[:] = 124, 124, 124
  label[_DRAW_OFFER] = 248, 252, 248
  assert read_table_controls(rgb, frame=frame).draw_offer is None

  button[:] = 248, 124, 24
  label[_RESIGN] = 248, 252, 248
  assert read_table_controls(rgb, frame=frame).draw_offer is None


def test_ready_target_requires_complete_own_formation_during_editable_setup():
  vision = Vision(junqi.board())
  rgb = button_scene(vision, "finish", y=762)
  owners, kinds = [-1] * 129, [-1] * 129
  cells = junqi.board()["deployment_cells"][2]
  layout = (2, 0, 6, 1, 4, 7, 10, 2, 10, 0, 8, 5, 4, 1, 2, 9, 0, 6, 9, 3, 5, 1, 9, 11, 3)
  for cell, kind in zip(cells, layout, strict=True):
    owners[cell], kinds[cell] = 2, kind
  frame = SimpleNamespace(
    reliable=False,
    spectating=False,
    setup_editable=True,
    setting_up=True,
    match_started=False,
    setup_finish=(1068, 774),
    owners=tuple(owners),
    kinds=tuple(kinds),
  )
  assert read_table_controls(rgb, frame=frame).ready == frame.setup_finish

  frame.setup_editable = False
  assert read_table_controls(rgb, frame=frame).ready is None
  frame.setup_editable = True
  kinds[cells[-1]] = -1
  frame.kinds = tuple(kinds)
  assert read_table_controls(rgb, frame=frame).ready is None


def test_partly_covered_replay_stays_spectating():
  vision = Vision(junqi.board())
  geometry = _Geometry(1, 1, 0, 0)
  replay = button_scene(vision, "replay", y=866, cover=63)
  covered_skip = button_scene(vision, "skip", y=790, cover=63)

  assert vision._controls(replay, geometry)[:3:2] == (False, True)
  assert vision._controls(covered_skip, geometry)[0] is False


def paint_countdown(rgb, x, y, color):
  glyphs = (
    " #######   ####### ",
    "  ##### # # ##### #",
    "       ## ##     ##",
    "       ## ##     ##",
    "       ## ##     ##",
    "       ## ##     ##",
    "       ## ##     ##",
    "  ##### # # ##### #",
    " #######   ####### ",
    "#                 #",
    "##               ##",
    "##               ##",
    "##               ##",
    "##               ##",
    "# #####     ##### #",
    " #######   ####### ",
  )
  mask = np.array([[p == "#" for p in row] for row in glyphs])
  height, width = mask.shape
  rgb[y : y + height, x : x + width][mask] = color


def test_resized_countdown_disambiguates_yellow_seat_badges():
  vision = Vision(junqi.board())
  geometry = _Geometry(0.754, 0.759, 74.1, 6.2)
  rgb = np.empty((703, 1070, 3), dtype=np.uint8)
  rgb[:] = 64, 64, 36
  paint_countdown(rgb, 366, 225, (248, 248, 0))
  paint_countdown(rgb, 930, 443, (248, 208, 0))
  paint_countdown(rgb, 151, 442, (248, 240, 40))

  assert vision._turn(rgb, geometry) == 3

  paint_countdown(rgb, 727, 630, (248, 240, 40))
  assert vision._turn(rgb, geometry) is None

  paint_countdown(rgb, 151, 442, (64, 64, 36))
  assert vision._turn(rgb, geometry) == 2


def test_axis_calibration_waits_for_all_three_rails():
  profile = np.zeros(1000)
  profile[495:505] = 1
  profile[595:605] = 1
  assert _axis_profile(profile, 499) is None

  profile[395:405] = 1
  center, spacing = _axis_profile(profile, 499)
  assert 495 <= center <= 505
  assert 95 <= spacing <= 105


def test_deployment_badge_requires_title_star_and_trail_in_a_sector():
  vision = Vision(junqi.board())
  rgb = np.empty((915, 1221, 3), dtype=np.uint8)
  ground = 64, 64, 36
  rgb[:] = ground
  badge = rgb[440:504, 310:403]
  title, star, trail = vision._setup_badges[0]
  badge[title] = 248, 232, 0
  badge[star] = 230, 50, 0
  badge[trail] = 248, 244, 240
  assert vision._setting_up(rgb)

  badge[star] = ground
  assert not vision._setting_up(rgb)

  badge[star] = 230, 50, 0
  rgb[730:794, 890:983] = badge
  badge[:] = ground
  assert not vision._setting_up(rgb)


def test_player_setup_buttons_can_share_the_replay_button():
  vision = Vision(junqi.board())
  geometry = _Geometry(1, 1, 0, 0)
  rgb = button_scene(vision, "replay", y=866)
  assert vision._controls(rgb, geometry) == (False, (1069, 801), True, False, False)
  paint_button(rgb, vision, "load", y=790)
  paint_button(rgb, vision, "save", y=828)
  assert vision._controls(rgb, geometry) == (False, (1069, 801), True, True, False)

  rgb = button_scene(vision, "finish", y=752)
  assert vision._controls(rgb, geometry) == (False, (1069, 801), False, True, False)
  paint_button(rgb, vision, "load", y=790)
  assert vision._controls(rgb, geometry) == (False, (1069, 801), False, True, True)


def test_game_hud_title_survives_missing_step_number():
  vision = Vision(junqi.board())
  rgb = np.empty((915, 1221, 3), dtype=np.uint8)
  rgb[:] = 64, 64, 36
  assert vision._step_status(rgb) == (None, False)

  title, _ = vision._step_templates[0]
  height, width = title.shape
  rgb[46 : 46 + height, 18 : 18 + width][title] = 248, 248, 0
  assert vision._step_status(rgb) == (None, True)


def test_offset_rank_crop_preserves_rotated_own_piece_identity():
  vision = Vision(junqi.board())

  def paint_rank(kind, offset, rotation):
    mask = np.zeros((43, 43), dtype=bool)
    mask[8 + offset : 35 + offset] = vision._rank_masks[kind]
    crop = np.full((43, 43, 3), (97, 145, 0), dtype=np.uint8)
    crop[np.rot90(mask, rotation)] = (248, 252, 248)
    return crop

  for kind, offset in ((junqi.Kind.REGIMENT, 6), (junqi.Kind.ARMY, -6)):
    for rotation in (1, 3):
      centered = paint_rank(kind, 0, rotation)
      displaced = paint_rank(kind, offset, rotation)
      crops = np.stack((centered, displaced, displaced))
      assert vision._kinds(crops, (2, 2, 1), False) == (kind, kind, -1)


def test_selection_requires_one_own_white_outline_in_either_orientation():
  vision = Vision(junqi.board())
  points = ((42, 42), (99, 42))
  white, red = (248, 252, 248), (255, 0, 0)

  def paint_outline(pixels, x, y, width, height, color):
    box = pixels[y - height : y + height + 1, x - width : x + width + 1]
    box[[0, -1], :] = color
    box[:, [0, -1]] = color

  for width, height in ((26, 20), (20, 26)):
    rgb = np.full((85, 142, 3), (120, 64, 152), np.uint8)
    rgb[33:52:5, 28:57] = white
    rgb[32:52, 38:41] = white
    paint_outline(rgb, 99, 42, width, height, red)
    assert vision._selected_piece(rgb, points, (2, 2)) is None

    paint_outline(rgb, 42, 42, width, height, white)
    assert vision._selected_piece(rgb, points, (2, 2)) == 0
    assert vision._selected_piece(rgb, points, (0, 2)) is None

    paint_outline(rgb, 99, 42, width, height, white)
    assert vision._selected_piece(rgb, points, (2, 2)) is None
