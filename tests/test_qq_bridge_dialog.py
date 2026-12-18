"""Timed acknowledgment recognition from control colors and glyphs."""

from pathlib import Path

import numpy as np
from PIL import Image

from deepjunqi_qq.automation_table import _RESIGN_QUESTIONS, read_table_controls
from deepjunqi_qq.dialog import (
  _DRAW_AGREE,
  _DRAW_REJECT,
  _DRAW_TAIL,
  _SCORE_TITLE,
  Dialog,
  _templates,
  _trim,
  read_dialog,
)
from deepjunqi_qq.dialog_labels import _references


def test_live_vm_surrender_confirmation_has_distinct_confirm_and_cancel():
  screen = Image.new("RGB", (800, 570))
  with Image.open(Path(__file__).parent / "fixtures/qq-surrender-confirm-vm.png") as popup:
    screen.paste(popup, (250, 214))
  rgb = np.asarray(screen)
  dialog = read_dialog(rgb, match_context=True)
  assert dialog.decline == (451, 327)
  controls = read_table_controls(rgb, dialog=dialog)
  assert controls.resign_confirmation == (347, 327)
  assert controls.draw_accept is None


def dialog_pixels(*, digit=3, body_height=124, title="title"):
  rgb = np.empty((985, 1370, 3), dtype=np.uint8)
  rgb[:] = 74, 73, 55
  x, y = 495, 452 - (body_height - 124) // 2
  rgb[y : y + body_height, x : x + 377] = 175, 213, 154

  templates = _templates()
  rgb[y - 43 : y - 21, x + 28 : x + 154][templates[title]] = 255, 255, 0
  icon = rgb[y + 22 : y + 67, x + 27 : x + 72]
  icon[templates["icon"]] = 156, 232, 105
  icon[templates["icon_ink"]] = 69, 144, 27

  bottom_row = y + body_height
  button = rgb[bottom_row - 44 : bottom_row - 9, x + 148 : x + 228]
  gradient = np.array(
    [np.linspace(173, 61, 35), np.linspace(228, 142, 35), np.linspace(140, 106, 35)]
  )
  button[:] = gradient.T[:, None, :]
  numeral = _trim(templates["digits"][digit])
  glyphs = (
    (12, 7, templates["confirm1"]),
    (29, 8, templates["confirm2"]),
    (47, 9, templates["open"]),
    (53, 9, numeral),
    (54 + numeral.shape[1], 9, templates["close"]),
  )
  for left, top, glyph in glyphs:
    height, width = glyph.shape
    button[top : top + height, left : left + width][glyph] = 11, 28, 0
  return rgb


def test_timed_dialog_accepts_single_countdown_control():
  for digit in (0, 3, 4, 9):
    assert read_dialog(dialog_pixels(digit=digit)) == Dialog((683, 550))


def test_dialog_without_verified_unique_button_still_blocks_board():
  rgb = dialog_pixels()
  rgb[532:567, 744:824] = rgb[532:567, 643:723]
  assert read_dialog(rgb) == Dialog()

  rgb = dialog_pixels()
  rgb[541:557, 690:714] = rgb[541:557, 714:715]
  assert read_dialog(rgb) == Dialog()


def test_dialog_panel_remains_visible_in_a_reduced_frame():
  rgb = dialog_pixels()
  reduced = Image.fromarray(rgb).resize((822, 591), Image.Resampling.BILINEAR)
  assert read_dialog(reduced) is not None
  rgb[400:452, 495:872] = 75, 74, 55
  assert read_dialog(rgb) is None


def test_extra_message_height_leaves_same_chrome_and_button_offset():
  for body_height in (138, 150):
    rgb = dialog_pixels(body_height=body_height)
    expected_y = round(549.5 + (body_height - 124) / 2)
    assert read_dialog(rgb) == Dialog((683, expected_y))


def write_label(button, glyph):
  height, width = glyph.shape
  left = (button.shape[1] - width) // 2
  button[8 : 8 + height, left : left + width][glyph] = 8, 28, 0


def test_compact_sandbox_dialogs_distinguish_confirmation_from_request():
  rgb = dialog_pixels(title="title_compact")
  refs = _references()
  countdown = refs["countdown"][-1]

  def timed_word(word):
    label = np.zeros(
      (max(word.shape[0], countdown.shape[0]), word.shape[1] + 1 + countdown.shape[1]), bool
    )
    label[: word.shape[0], : word.shape[1]] = word
    label[: countdown.shape[0], -countdown.shape[1] :] = countdown
    return label

  button = rgb[532:567, 643:723]
  gradient = button[:, :1].copy()
  button[:] = gradient
  write_label(button, timed_word(refs["compact_confirm"][0]))
  assert read_dialog(rgb) == Dialog(acknowledgment=(683, 550))

  button[:] = 175, 213, 154
  rgb[474:519, 522:567] = 175, 213, 154
  affirmative = rgb[532:567, 575:655]
  affirmative[:] = gradient[::-1]
  write_label(affirmative, refs["agree"][-1])
  decline = rgb[532:567, 713:793]
  decline[:] = gradient
  write_label(decline, timed_word(refs["reject"][-1]))
  assert read_dialog(rgb) == Dialog(decline=(753, 550))
  rgb[500, 575:790] = 24, 34, 20
  assert read_dialog(rgb) == Dialog(decline=(753, 550))


def test_two_buttons_follow_the_decline_label_in_either_position():
  references = _references()
  cancel, confirm = references["cancel"][0], references["confirm"][0]
  for labels, expected_x in (((confirm, cancel), 753), ((cancel, confirm), 615)):
    rgb = dialog_pixels()
    button = rgb[532:567, 643:723].copy()
    button[:] = button[:, :1]
    rgb[532:567, 643:723] = 175, 213, 154
    # 问句图标不必为普通提示所用的绿色信息图标。
    rgb[474:519, 522:567] = 175, 213, 154
    for left, glyph in zip((575, 713), labels):
      region = rgb[532:567, left : left + 80]
      region[:] = button
      write_label(region, glyph)
    assert read_dialog(rgb) == Dialog(decline=(expected_x, 550))
    rgb[532:567, 713:793] = button
    write_label(rgb[532:567, 713:793], cancel)
    rgb[532:567, 575:655] = rgb[532:567, 713:793]
    assert read_dialog(rgb) == Dialog()


def test_dialog_fingerprint_tracks_message_text_but_ignores_button_countdown():
  original = dialog_pixels(digit=3)
  countdown = dialog_pixels(digit=9)
  message = dialog_pixels(digit=3)
  message[483:486, 587:604] = 10, 29, 5
  assert read_dialog(original).fingerprint == read_dialog(countdown).fingerprint
  assert read_dialog(original).fingerprint != read_dialog(message).fingerprint


def test_surrender_confirmation_requires_specific_question_and_two_labels():
  rgb = dialog_pixels()
  gradient = rgb[532:567, 643:644].copy()
  rgb[532:567, 643:723] = 175, 213, 154
  rgb[474:519, 522:567] = 175, 213, 154
  refs = _references()
  for left, title in ((575, "confirm"), (713, "cancel")):
    button = rgb[532:567, left : left + 80]
    button[:] = gradient
    write_label(button, refs[title][0])

  assert read_dialog(rgb) == Dialog(decline=(753, 550))
  assert read_table_controls(rgb).resign_confirmation is None

  question = Image.fromarray(np.uint8(_RESIGN_QUESTIONS[0]) * 255)
  mask = np.asarray(question.resize((150, 17), Image.Resampling.NEAREST)) > 0
  rgb[484:501, 588:738][mask] = 11, 28, 0
  assert read_table_controls(rgb).resign_confirmation == (615, 550)

  rgb[532:567, 575:655] = gradient
  write_label(rgb[532:567, 575:655], refs["agree"][0])
  assert read_table_controls(rgb).resign_confirmation is None


def test_draw_accept_requires_draw_message_and_both_exact_replies():
  rgb = dialog_pixels()
  button = rgb[532:567, 643:644].copy()
  rgb[532:567, 643:723] = 175, 213, 154
  rgb[474:519, 522:567] = 175, 213, 154
  rgb[532:567, 575:655] = button
  rgb[532:567, 713:793] = button
  write_label(rgb[532:567, 575:655], _DRAW_AGREE)
  countdown = _references()["countdown"][-1]
  reply = np.zeros((max(countdown.shape[0], 15), 33 + countdown.shape[1]), dtype=bool)
  reply[:15, :32] = _DRAW_REJECT
  reply[: countdown.shape[0], 33:] = countdown
  write_label(rgb[532:567, 713:793], reply)
  assert read_table_controls(rgb).draw_accept is None

  suffix = Image.fromarray(np.uint8(_DRAW_TAIL) * 255)
  ink = np.asarray(suffix.resize((178, 18), Image.Resampling.NEAREST)) > 0
  rgb[483:501, 620:798][ink] = 11, 28, 0
  assert read_table_controls(rgb).draw_accept == (615, 550)

  rgb[532:567, 575:655] = button
  write_label(rgb[532:567, 575:655], _references()["confirm"][0])
  assert read_table_controls(rgb).draw_accept is None


def score_pixels():
  rgb = np.empty((985, 1374, 3), dtype=np.uint8)
  rgb[:] = 72, 68, 40
  panel = rgb[361:639, 548:825]
  panel[:] = 80, 112, 64
  panel[47:191, 11:-11] = 72, 140, 112
  panel[:6] = 160, 192, 136
  panel[-5:] = 160, 192, 136
  panel[16:30:2, 119:205] = 216, 204, 144
  panel[205:217:2, 22:272] = 248, 252, 0
  references = _references()
  for left, name in ((42, "yes"), (150, "no")):
    button = panel[234:265, left : left + 78]
    gradient = np.array(
      [np.linspace(173, 61, 31), np.linspace(228, 142, 31), np.linspace(140, 106, 31)]
    )
    button[:] = gradient.T[:, None, :]
    write_label(button, references[name][0])
  return rgb


def test_save_score_has_no_automatic_click_target():
  rgb = score_pixels()
  assert read_dialog(rgb) == Dialog()
  controls = read_table_controls(rgb)
  assert controls.settled
  assert controls.result_ack is None
  rgb[595:626, 698:776] = rgb[595:626, 590:668]
  assert read_dialog(rgb) == Dialog()
  rgb[566:579, 570:820] = 80, 112, 64
  assert read_dialog(rgb) is None


def test_single_score_confirmation_has_separate_result_target():
  rgb = score_pixels()
  panel = rgb[361:639, 548:825]
  panel[13:39, 113:214] = 80, 112, 64
  title = Image.fromarray(np.uint8(_SCORE_TITLE) * 255)
  ink = np.asarray(title.resize((87, 20), Image.Resampling.NEAREST)) > 0
  panel[16:36, 117:204][ink] = 216, 204, 144
  panel[200:224, 21:273] = 80, 112, 64
  panel[222:267, 22:255] = 90, 123, 74
  button = dialog_pixels()[532:567, 643:723]
  panel[230:265, 99:179] = button
  controls = read_table_controls(rgb)
  assert controls.settled and controls.result_ack is not None
  assert (
    max(abs(actual - expected) for actual, expected in zip(controls.result_ack, (687, 609))) <= 1
  )

  panel[230:265, 40:120] = button
  controls = read_table_controls(rgb)
  assert controls.settled and controls.result_ack is None


def test_draw_request_from_a_long_name_offers_accept_and_timed_reject():
  from pathlib import Path

  import numpy as np
  from PIL import Image

  from deepjunqi_qq.dialog import read_dialog

  # VM b, 2026-12-14 23:31: this draw request was not recognised and blocked the board for ten seconds.
  rgb = np.asarray(Image.open(Path(__file__).parent / "fixtures" / "qq-timed-request-reject.png").convert("RGB"))
  dialog = read_dialog(rgb)

  # A long sender name cuts the sentence off at the panel edge; the draw phrase is still in the line.
  assert dialog is not None and dialog.acknowledgment is None
  assert dialog.decline is not None and abs(dialog.decline[0] - 513) <= 4 and abs(dialog.decline[1] - 387) <= 4
  assert dialog.draw_accept is not None and abs(dialog.draw_accept[0] - 409) <= 4
