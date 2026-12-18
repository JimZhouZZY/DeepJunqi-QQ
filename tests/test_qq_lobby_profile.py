import pytest
from PIL import Image, ImageDraw

from deepjunqi_qq.lobby_profile import ProfileCard, read_profile_card


def _paint_card(image, left=32, top=20):
  draw = ImageDraw.Draw(image)
  draw.rectangle((left, top, left + 309, top + 119), fill=(245, 247, 250))
  draw.line((left - 1, top + 120, left + 309, top + 120), fill=(222, 222, 222))
  draw.rectangle((left, top + 121, left + 309, top + 260), fill="white")
  draw.line((left + 3, top + 205, left + 305, top + 205), fill=(222, 222, 222))


def test_profile_card_uses_independent_header_and_desk_readings():
  image = Image.new("RGB", (390, 325), (5, 67, 108))
  _paint_card(image)

  def ocr(requests):
    assert [language for language, _ in requests] == [
      "en-US",
      "en-US",
      "zh-Hans-CN",
      "zh-Hans-CN",
      "zh-Hans-CN",
    ]
    assert requests[0][1].size != requests[1][1].size
    assert requests[3][1].size != requests[4][1].size
    return [
      "Test [123 456789]",
      "Test［123456789］",
      "测试[123456789]",
      "正在第81桌游戏（旁观第81桌）",
      "正 在 81 游 戏 〔 旁 观 81 〕",
    ]

  card = read_profile_card(image, ocr=ocr)
  assert card == ProfileCard((32, 20, 342, 281), 123456789, 81, "playing")
  assert "123456789" not in repr(card)


@pytest.mark.parametrize(
  "names,desks,account,table",
  [
    (
      ["A[123456789]", "A[123456780]", "A[123456789]"],
      ["正在81游戏〔旁观81〕", "正在82游戏〔旁观82〕"],
      None,
      None,
    ),
    (
      ["[123456789]", "昵称123456789", "有两个[123456780][123456789]"],
      ["正在第81桌游戏（旁观第82桌）", "积分81，桌号81"],
      None,
      None,
    ),
    (
      ["A[1234O6789]", "A[1234O6789]", "A[1234O6789]"],
      ["正在第81桌游戏（旁观第81桌）", "正在81游戏〔旁观81〕"],
      None,
      81,
    ),
  ],
)
def test_profile_card_leaves_unverified_fields_empty(names, desks, account, table):
  image = Image.new("RGB", (390, 325), (5, 67, 108))
  _paint_card(image)
  card = read_profile_card(image, ocr=lambda _: names + desks)
  assert card is not None
  assert (card.account_id, card.table_id) == (account, table)


@pytest.mark.parametrize(
  "lines,expected",
  [
    (["正在第16桌等待（加入第16桌游戏）", "正 在 16 等 〔 加 入 16 游 戏 〕"], (16, "waiting")),
    (["正在第16桌等待（加入第16桌游戏）", "正在第16桌游戏（旁观第16桌）"], (None, None)),
    (["正在第15桌等待（加入第15桌游戏）", "正在第16桌等待（加入第16桌游戏）"], (None, None)),
    (["正在第15桌等待（加入第16桌游戏）", "正在第16桌等待（加入第16桌游戏）"], (None, None)),
    (["正在第16桌等待（旁观第16桌）", "正在第16桌等待（旁观第16桌）"], (None, None)),
  ],
)
def test_card_requires_agreement_on_waiting_status_and_desk(lines, expected):
  image = Image.new("RGB", (390, 325), (5, 67, 108))
  _paint_card(image)
  names = ["Player [123456789]", "Player［123456789］", "Player [123456789]"]
  card = read_profile_card(image, ocr=lambda _: names + lines)
  assert card is not None and card.account_id == 123456789
  assert (card.table_id, card.status) == expected


def test_multiple_or_truncated_cards_do_not_call_ocr():
  image = Image.new("RGB", (760, 325), (5, 67, 108))
  _paint_card(image, left=32)
  _paint_card(image, left=401)

  def unexpected_ocr(_):
    pytest.fail("ambiguous or truncated cards cannot provide numeric identifiers")

  assert read_profile_card(image, ocr=unexpected_ocr) is None
  assert read_profile_card(image.crop((0, 0, 390, 270)), ocr=unexpected_ocr) is None
