"""QQ JQL 阵型导入、镜像分组切分和原方向阵型池采样。"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from junqi import LAYOUT_SIZE, RULESET, Kind, board, deployment_mask
from junqi.agent import HUMAN_LAYOUT_FORMAT as FORMAT
from junqi.agent import setup_geometry
from junqi.checkpoint import write_json

_JQL_HEADER = b"QQGame JQL File\0"
# QQ 的阵型与复盘文件共用棋子编号 2..13。
QQ_KINDS = (
  Kind.FLAG,
  Kind.MINE,
  Kind.BOMB,
  Kind.MARSHAL,
  Kind.ARMY,
  Kind.DIVISION,
  Kind.BRIGADE,
  Kind.REGIMENT,
  Kind.BATTALION,
  Kind.COMPANY,
  Kind.PLATOON,
  Kind.ENGINEER,
)


def decode_jql(record, *, mirror=False):
  """读取 20 字节文件头之后的 6×5 QQ 阵型。

  JQL 每行从棋手的左手存到右手，而裁判的布阵格从右手数起。按原格序读入等于把阵型
  左右翻转：顺时针对局本身就是 QQ 的镜像，下家仍在原来的一侧，训练阵型池沿用这种读
  法。逆时针对局与 QQ 的座次一致，要传 `mirror=True` 才能摆出与 QQ 相同的阵型。
  """
  if len(record) != 50 or not record.startswith(_JQL_HEADER):
    raise ValueError("expected a 50-byte QQ Game JQL file")
  grid = np.frombuffer(record[20:], dtype=np.uint8)
  if mirror:
    grid = grid.reshape(6, 5)[:, ::-1].reshape(-1)
  occupied = board()["deployment_cells"][0]
  codes = grid[occupied]
  if np.count_nonzero(grid) != LAYOUT_SIZE or np.any((codes < 2) | (codes > 13)):
    raise ValueError("invalid JQL board cells or piece codes")
  layout = bytes(QQ_KINDS[code - 2] for code in codes)
  deployment_mask(0, layout)
  return layout


def _compatible_category(components):
  if any(
    any(tag in component for tag in ("全明", "单挑", "單挑", "两国", "兩國"))
    or ("双明" in component and "四暗" not in component)
    or ("双控" in component and "非双控" not in component)
    for component in components
  ):
    return "other-mode"
  return "four-dark" if any("四暗" in component for component in components) else "unlabelled"


def _family(layout, mirror):
  reflected = bytes(layout[index] for index in mirror)
  return min(layout, reflected)


def _split_families(families, holdout_fraction, seed):
  if len(families) < 2:
    raise ValueError("need at least two distinct layout families")
  # 互为镜像的记录归入同一组，避免阵型跨训练集与留出集泄漏。
  salt = str(seed).encode("ascii") + b":"
  ordered = sorted(families, key=lambda layout: hashlib.sha256(salt + layout).digest())
  held_out = min(len(ordered) - 1, max(1, round(len(ordered) * holdout_fraction)))
  return ordered[held_out:], ordered[:held_out]


def import_layouts(source, *, include_unlabelled=False, holdout_fraction=0.1, seed=0):
  """Keep source orientations and keep mirror pairs together when splitting."""
  source = Path(source)
  if not source.is_dir():
    raise ValueError(f"expected an extracted JQL directory: {source}")
  if not 0 < holdout_fraction < 1:
    raise ValueError("holdout fraction must be between zero and one")
  _, _, mirror = setup_geometry()
  stats = Counter()
  families = {}
  for path in sorted(source.rglob("*")):
    if path.suffix.lower() != ".jql" or not path.is_file() or path.is_symlink():
      continue
    stats["jql_files"] += 1
    category = _compatible_category((source.name, *path.relative_to(source).parts[:-1]))
    try:
      layout = decode_jql(path.read_bytes())
    except ValueError:
      stats["invalid_jql"] += 1
      continue
    stats["valid_jql"] += 1
    stats[f"valid_{category.replace('-', '_')}"] += 1
    if category == "other-mode" or (category == "unlabelled" and not include_unlabelled):
      continue
    stats["selected_files"] += 1
    families.setdefault(_family(layout, mirror), set()).add(layout)
  train_keys, holdout_keys = _split_families(families, holdout_fraction, seed)
  training = [row for key in train_keys for row in sorted(families[key])]
  holdout = [row for key in holdout_keys for row in sorted(families[key])]
  stats.update(
    unique_layouts=len(training) + len(holdout),
    unique_mirror_families=len(families),
    train_layouts=len(training),
    holdout_layouts=len(holdout),
    train_families=len(train_keys),
    holdout_families=len(holdout_keys),
  )
  return training, holdout, dict(stats)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("source", type=Path, help="directory containing extracted JQL files")
  parser.add_argument("--train-output", type=Path, required=True)
  parser.add_argument("--holdout-output", type=Path, required=True)
  parser.add_argument("--report", type=Path, required=True)
  parser.add_argument("--archive", type=Path, help="optional input archive for source provenance")
  parser.add_argument("--include-unlabelled", action="store_true")
  parser.add_argument("--holdout-fraction", type=float, default=0.1)
  parser.add_argument("--seed", type=int, default=0)
  args = parser.parse_args()
  try:
    outputs = (args.train_output, args.holdout_output, args.report)
    if len({path.resolve() for path in outputs}) != len(outputs):
      raise ValueError("train, holdout and report outputs must be different paths")
    training, holdout, stats = import_layouts(
      args.source,
      include_unlabelled=args.include_unlabelled,
      holdout_fraction=args.holdout_fraction,
      seed=args.seed,
    )
    metadata = {
      "source": args.archive.name if args.archive else args.source.name,
      "source_sha256": (
        hashlib.sha256(args.archive.read_bytes()).hexdigest() if args.archive else None
      ),
      "selection": "four-dark-and-unlabelled" if args.include_unlabelled else "tagged-four-dark",
      "split_seed": args.seed,
      "holdout_fraction": args.holdout_fraction,
      "deduplication": "exact-layout",
      "split_group": "mirror-family",
      "sampling": "original-orientation",
    }
    for path, layouts, split in (
      (args.train_output, training, "train"),
      (args.holdout_output, holdout, "holdout"),
    ):
      write_json(
        path,
        {
          "format": FORMAT,
          "ruleset": RULESET,
          "split": split,
          "provenance": metadata,
          "layouts": [list(layout) for layout in layouts],
        },
        indent=None,
        ensure_ascii=False,
        compact=True,
      )
    write_json(
      args.report,
      {"provenance": metadata, **stats},
      indent=None,
      ensure_ascii=False,
      compact=True,
    )
    print(json.dumps(stats, ensure_ascii=False), flush=True)
  except (OSError, ValueError) as error:
    parser.error(str(error))


if __name__ == "__main__":
  main()
