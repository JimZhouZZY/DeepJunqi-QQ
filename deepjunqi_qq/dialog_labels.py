"""Recognize complete negative and timed labels on QQ dialog buttons."""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

_NEGATIVE = frozenset(("reject", "disagree", "no", "cancel"))
_POSITIVE = frozenset(("yes", "agree", "confirm", "compact_confirm", "exit", "agree_exit"))


@lru_cache(maxsize=1)
def _references():
  path = Path(__file__).with_name("assets") / "dialog_negative_masks.npz"
  groups = defaultdict(list)
  with np.load(path, allow_pickle=False) as data:
    for key in data.files:
      name = key.split("_real")[0] if "_real" in key else key.rsplit("_", 2)[0]
      groups[name].append(data[key])
  return dict(groups)


def _trim(mask):
  rows, columns = np.nonzero(mask)
  return mask[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1] if rows.size else None


def _score(mask, reference):
  if mask is None or reference is None:
    return 0.0
  h, w = reference.shape
  sy, sx = mask.shape[0] / h, mask.shape[1] / w
  if not (0.63 <= sy <= 1.56 and 0.63 <= sx <= 1.56 and 0.73 <= sx / sy <= 1.37):
    return 0.0
  if mask.shape != (h, w):
    image = Image.fromarray(np.uint8(mask) * 255)
    mask = np.asarray(image.resize((w, h), Image.Resampling.BILINEAR)) >= 112
  shifted = np.lib.stride_tricks.sliding_window_view(np.pad(mask, 1), (h, w))
  overlap = (shifted & reference).sum(axis=(-1, -2))
  union = (shifted | reference).sum(axis=(-1, -2))
  return float((overlap / np.maximum(union, 1)).max())


def _best(mask, references):
  return max((_score(mask, reference) for reference in references), default=0.0)


def _negative_word(mask, references):
  negative = max(_best(mask, references[label]) for label in _NEGATIVE)
  if negative < 0.65:
    return False
  positive = max(_best(mask, references[label]) for label in _POSITIVE)
  return positive < 0.60 and negative - positive >= 0.10


def _fits(mask, references, threshold):
  return any(_score(mask, reference) >= threshold for reference in references)


def _countdown(mask, templates, references):
  if _fits(mask, references["countdown"], 0.70):
    return True
  left = (_trim(templates["open"]), *references["left"])
  right = (_trim(templates["close"]), *references["right"])
  digits = (
    *map(_trim, templates["digits"]),
    *(variant for digit in range(10) for variant in references["digit" + str(digit)]),
  )
  height, width = mask.shape
  # 数字和右括号可能共用非空列。枚举紧邻切分，核对整个后缀。
  max_left = round(max(v.shape[1] / v.shape[0] for v in left) * height) + 2
  max_right = round(max(v.shape[1] / v.shape[0] for v in right) * height) + 2
  for start in range(2, min(max_left + 1, width - 4)):
    if not _fits(_trim(mask[:, :start]), left, 0.52):
      continue
    for length in range(2, min(max_right + 1, width - start - 2)):
      if not _fits(_trim(mask[:, -length:]), right, 0.52):
        continue
      number = mask[:, start : width - length]
      if _fits(_trim(number), digits, 0.58):
        return True
      for cut in range(2, number.shape[1] - 1):
        if _fits(_trim(number[:, :cut]), digits, 0.58) and _fits(
          _trim(number[:, cut:]), digits, 0.58
        ):
          return True
  return False


def _label_masks(button_text_rgb, thresholds):
  rgb = np.asarray(button_text_rgb)
  if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 7:
    return
  green = rgb[:, :, 1].astype(np.int16)
  background = np.median(np.column_stack((green[:, :3], green[:, -3:])), axis=1)
  contrast = background[:, None] - green
  for dark in (green < 112, *(contrast >= level for level in thresholds)):
    label = _trim(dark)
    if label is not None:
      yield label


def _word_and_countdown(label):
  cuts = np.flatnonzero(np.diff(label.any(axis=0).astype(np.int8)) == -1) + 1
  for cut in cuts:
    word, suffix = _trim(label[:, :cut]), _trim(label[:, cut:])
    if suffix is not None:
      yield word, suffix


def negative_label(button_text_rgb, templates) -> bool:
  """Return true only for a full negative label in a button's inner text crop."""
  references = _references()
  for label in _label_masks(button_text_rgb, (52, 44, 60)):
    if _negative_word(label, references):
      return True
    if any(
      _negative_word(word, references) and _countdown(suffix, templates, references)
      for word, suffix in _word_and_countdown(label)
    ):
      return True
  return False


def compact_timed_confirmation(button_text_rgb, templates) -> bool:
  """Read the sandbox's compact 确定 label followed by a verified countdown."""
  references = _references()
  for label in _label_masks(button_text_rgb, (52, 44, 60)):
    if any(
      _fits(word, references["compact_confirm"], 0.65) and _countdown(suffix, templates, references)
      for word, suffix in _word_and_countdown(label)
    ):
      return True
  return False
