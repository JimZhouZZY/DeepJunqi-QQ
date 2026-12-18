import json
from dataclasses import replace

import pytest
from junqi import CELLS

from deepjunqi_qq.automation import Observation, Phase, Table
from deepjunqi_qq.remote_protocol import (
  Ack,
  Command,
  Report,
  decode_command,
  decode_report,
  encode_command,
  encode_report,
  view_stamp,
)
from deepjunqi_qq.vision import Frame


def frame():
  return Frame(
    2,
    (2, 1, *([-1] * (CELLS - 2))),
    (0, -1, *([-1] * (CELLS - 2))),
    True,
    2,
    (3,),
    (4,),
    tuple((index, index) for index in range(CELLS)),
    (20, 20),
    True,
    match_started=True,
    skip_visible=True,
  )


def test_report_round_trip_masks_other_players_and_rejects_other_seats_hidden_ranks():
  lobby = Observation(
    Phase.TABLE,
    100001,
    "四国军棋",
    "高分房间1",
    tables=(Table("5", (100002, 999999, 100001, 0)),),
    table_id="5",
  )
  board = frame()
  report = Report(
    view_stamp(lobby, board, (), "window1"), lobby, board, ack=Ack("ticket1", "applied")
  )
  wire = json.loads(json.dumps(encode_report(report, account_ids={100001, 100002})))
  decoded = decode_report(wire)
  assert decoded.frame == board and decoded.ack == report.ack
  assert decoded.lobby.tables[0].seats == (100002, None, 100001, 0)
  wire["frame"]["kinds"][1] = 0
  with pytest.raises(ValueError, match="outside the local seat"):
    decode_report(wire)


def test_stamp_uses_native_board_turn_and_scope_and_tolerates_selection_blink_annotations():
  lobby = Observation(Phase.TABLE, 100001, "四国军棋", "高分房间1", table_id="5")
  board = frame()
  stamp = view_stamp(lobby, board, (), 1)
  assert view_stamp(lobby, replace(board, red=(), selected=0, step=3), (), 1) == stamp
  assert view_stamp(lobby, replace(board, turn=3, my_turn=False), (), 1) != stamp
  assert view_stamp(replace(lobby, table_id="6"), board, (), 1) != stamp
  assert view_stamp(lobby, board, (), 2) != stamp


def test_command_codec_only_accepts_allowed_semantic_actions():
  command = Command("ticket1", "move", "a" * 64, {"src": 0, "dst": 3}, 1_765_000_000.0)
  assert decode_command(encode_command(command)) == command
  for invalid in (
    {**encode_command(command), "kind": "shell"},
    {**encode_command(command), "args": {"x": 0, "y": 3}},
    {**encode_command(command), "args": {"src": -1, "dst": 3}},
    {**encode_command(command), "until": float("inf")},
  ):
    with pytest.raises(ValueError):
      decode_command(invalid)
