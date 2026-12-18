"""按四暗行棋模型在 QQ 南席首手的胜率评估训练阵型。"""

import argparse
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
from junqi import RULESET, judge
from junqi.agent import (
  four_dark_policy_inputs,
  load_move_weights,
  pad_legal,
  setup_geometry,
  softmax,
  tensor_observation,
)
from junqi.checkpoint import read_checkpoint, write_json

from .formation import load_training_layouts

_SOUTH = 2
_QQ_DIRECTION = -1


def _digest(path):
  if path.is_dir():
    return None
  digest = sha256()
  with path.open("rb") as source:
    while chunk := source.read(1024 * 1024):
      digest.update(chunk)
  return digest.hexdigest()


def opening_rows(layouts, history_length):
  """从南席先走且尚未行棋的四暗裁判生成模型观察和动作。"""
  views, actions = [], []
  for layout in layouts:
    game = judge.reported_game(layout, _SOUTH, _SOUTH, direction=_QQ_DIRECTION, allow_pass=True)
    view, model_actions, _ = four_dark_policy_inputs(game, history_length)
    views.append(view)
    actions.append(model_actions)
  return (
    {key: np.stack([view[key] for view in views]) for key in views[0]},
    pad_legal(np.concatenate(actions), np.cumsum([0, *map(len, actions)])),
  )


def score_openings(model, layouts, device, batch_size, description):
  """返回原顺序的负、和、胜价值头概率。"""
  import torch

  probabilities = []
  with torch.inference_mode():
    for begin in range(0, len(layouts), batch_size):
      end = min(begin + batch_size, len(layouts))
      view, legal = opening_rows(layouts[begin:end], model.history_length)
      inputs = tensor_observation(view, device, include_capture_counts=model.use_capture_counts)
      _, logits = model(inputs, torch.as_tensor(legal, device=device), return_outcome_logits=True)
      probabilities.extend(softmax(row).tolist() for row in logits.cpu().numpy())
      if begin == 0 or end == len(layouts) or end // 256 > begin // 256:
        print(f"{description}  {end}/{len(layouts)}", flush=True)
  return probabilities


def _probabilities(values):
  loss, draw, win = values
  return dict(win_probability=win, draw_probability=draw, loss_probability=loss)


def main():
  import torch

  for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
      stream.reconfigure(encoding="utf-8")
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=Path, required=True, help="四暗行棋模型权重")
  parser.add_argument("--layouts", type=Path, required=True, help="包含训练分组的 JSON 或 ZIP")
  parser.add_argument("--output", type=Path, required=True, help="写入完整排名的 JSON 文件")
  parser.add_argument("--device", default="auto", help="auto、cpu、cuda 或指定 CUDA 设备")
  parser.add_argument("--batch-size", type=int, default=32, help="单批评估的阵型数")
  parser.add_argument("--with-mirror", action="store_true", help="同时记录每个阵型镜像后的敏感性")
  args = parser.parse_args()
  if args.batch_size < 1:
    parser.error("每批至少需要一个阵型")
  if args.output.exists():
    parser.error("输出文件已存在，请指定新文件")

  device = torch.device(
    ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
  )
  if device.type == "cpu":
    torch.set_num_threads(min(torch.get_num_threads(), 4))
  layouts = load_training_layouts(args.layouts)
  saved = read_checkpoint(args.checkpoint, inference=True)
  if saved["model_config"].get("architecture") != "ataraxos":
    parser.error("排名要求具备负和胜价值头的 Ataraxos 棋力模型")
  model, weights_key = load_move_weights(saved, device)
  if saved.get("history_limit", model.history_length) != model.history_length:
    parser.error("权重与模型配置的历史长度不一致")

  scores = score_openings(model, layouts, device, args.batch_size, "原方向")
  mirrored = None
  if args.with_mirror:
    slots = setup_geometry()[2]
    mirrored = score_openings(
      model,
      tuple(tuple(layout[slot] for slot in slots) for layout in layouts),
      device,
      args.batch_size,
      "左右镜像",
    )
  ordering = sorted(range(len(layouts)), key=lambda index: (-scores[index][2], index))
  ranking = []
  for rank, index in enumerate(ordering, start=1):
    row = dict(
      rank=rank, archive_index=index, layout=layouts[index], **_probabilities(scores[index])
    )
    if mirrored is not None:
      row["mirrored"] = _probabilities(mirrored[index])
    ranking.append(row)
  metadata = dict(
    format="junqi-qq-opening-ranking-v1",
    ruleset=RULESET,
    score="win_probability",
    value_head_order=["loss", "draw", "win"],
    scenario=dict(viewer=_SOUTH, first=_SOUTH, direction=_QQ_DIRECTION, ply=0, allow_pass=True),
    layout_order="southern_native_deployment_cells",
    archive_index_order="unique_training_layouts_in_source_order_zero_based",
    source=dict(path=str(args.layouts.resolve()), sha256=_digest(args.layouts), split="train"),
    checkpoint=dict(
      path=str(args.checkpoint.resolve()),
      sha256=_digest(args.checkpoint),
      update=saved.get("update"),
      model_config=saved["model_config"],
      weights=weights_key,
      pass_policy=model.pass_policy is not None,
    ),
    torch_version=str(torch.__version__),
    device=str(device),
    batch_size=args.batch_size,
    mirrored_sensitivity=args.with_mirror,
  )
  write_json(args.output, {"metadata": metadata, "layouts": ranking}, indent=None, compact=True)
  print(f"已保存 {len(ranking)} 个阵型的排名  {args.output.resolve()}", flush=True)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
