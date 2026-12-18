"""Read the verified numeric fields of QQ's public player cards."""

import base64
import io
import json
import re
import subprocess
import sys
import unicodedata
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from PIL import Image, ImageOps


@dataclass(frozen=True, slots=True)
class ProfileCard:
  """Coordinates are half-open in the input image. Absent fields were not corroborated."""

  bounds: tuple[int, int, int, int]
  account_id: int | None = field(default=None, repr=False)
  table_id: int | None = None
  status: Literal["waiting", "playing"] | None = None


_ACCOUNT = re.compile(r"\[([1-9][0-9]{4,11})\]")
_PLAYING_TABLE = re.compile(
  r"正在(?:第)?([1-9][0-9]{0,3})(?:桌)?游戏\(旁观(?:第)?([1-9][0-9]{0,3})(?:桌)?\)"
)
_WAITING_TABLE = re.compile(
  r"正在(?:第)?([1-9][0-9]{0,3})(?:桌)?等(?:待)?\(加入(?:第)?([1-9][0-9]{0,3})(?:桌)?游戏\)"
)
_CARD_WIDTH = 310
_CARD_HEIGHT = 261
_SEPARATOR_Y = 120


def _text(value):
  return "".join(unicodedata.normalize("NFKC", value).split())


def _account(text):
  text = _text(text)
  numbers = list(_ACCOUNT.finditer(text))
  if len(numbers) == 1 and numbers[0].end() == len(text):
    return int(numbers[0][1])
  return None


def _table(text):
  # OCR may omit classifiers or one part of 等待. Both verbs and desk numbers must agree.
  text = _text(text).replace("〔", "(").replace("〕", ")")
  for pattern, status in ((_PLAYING_TABLE, "playing"), (_WAITING_TABLE, "waiting")):
    match = pattern.fullmatch(text)
    if match is not None and match[1] == match[2]:
      return int(match[1]), status
  return None


def _consensus(readings, parse):
  values = [value for text in readings if (value := parse(text)) is not None]
  return values[0] if len(values) >= 2 and len(set(values)) == 1 else None


def _profile_bounds(rgb):
  """Locate the full card using the horizontal divider and its two background colors."""
  red, green, blue = rgb.transpose(2, 0, 1)
  lightest = np.maximum(np.maximum(red, green), blue)
  darkest = np.minimum(np.minimum(red, green), blue)
  gray = (darkest >= 209) & (darkest <= 244) & (lightest - darkest <= 4)
  transitions = np.diff(np.pad(gray.astype(np.int8), ((0, 0), (1, 1))), axis=1)
  lines, lefts = np.where(transitions == 1)
  _, rights = np.where(transitions == -1)
  candidates = []
  height, width = gray.shape
  for y, start, right in zip(lines, lefts, rights):
    if not 180 <= right - start <= 630:
      continue
    scale = (right - start) / (_CARD_WIDTH + 1)
    left = int(start + round(scale))
    y0 = int(y - round(_SEPARATOR_Y * scale))
    y1 = int(y0 + round(_CARD_HEIGHT * scale))
    margin = max(2, round(6 * scale))
    if left < margin or right + margin > width or y0 < 0 or y1 + margin > height:
      continue
    interior = slice(left + margin, right - margin)
    # The submenu separator below this line has white on both sides.
    upper = rgb[[y0 + margin, y - margin], interior].astype(np.int16)
    if np.mean(np.all(np.abs(upper - [245, 247, 250]) <= 6, axis=-1)) < 0.91:
      continue
    lower = rgb[[y + margin, y1 - margin], interior]
    if np.mean(np.all(lower >= 248, axis=-1)) < 0.93:
      continue
    side = rgb[y - 3 * margin : y + 3 * margin, [left - margin, right + margin - 1]]
    if np.mean(np.all(side > 224, axis=-1)) > 0.35:
      continue
    if np.mean(np.all(rgb[y1 + margin - 1, interior] > 235, axis=-1)) > 0.30:
      continue
    bounds = left, y0, int(right), y1
    strength = float(red[y, interior].mean())
    for i, (old_strength, old) in enumerate(candidates):
      if max(abs(a - b) for a, b in zip(bounds, old)) <= 3:
        if strength < old_strength:
          candidates[i] = strength, bounds
        break
    else:
      candidates.append((strength, bounds))
  return candidates[0][1] if len(candidates) == 1 else None


def _ocr_image(card, coordinates, scale, resampling):
  sx, sy = card.width / _CARD_WIDTH, card.height / _CARD_HEIGHT
  x0, y0, x1, y1 = coordinates
  patch = card.crop((round(x0 * sx), round(y0 * sy), round(x1 * sx), round(y1 * sy)))
  enlarged = patch.resize(((x1 - x0) * scale, (y1 - y0) * scale), resampling)
  return ImageOps.expand(enlarged, border=12, fill="white")


def read_profile_card(rgb, *, ocr=None, bounds=None) -> ProfileCard | None:
  """Return a single supported player card, keeping conflicting OCR fields empty.

  `ocr` may replace Windows OCR for offline tests. It receives a tuple of
  (language, PIL image) requests and returns one string per request.
  """
  rgb = np.asarray(rgb)
  if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
    return None
  bounds = bounds or _profile_bounds(rgb)
  if bounds is None:
    return None
  card = Image.fromarray(rgb).crop(bounds)
  resample = Image.Resampling
  requests = (
    ("en-US", _ocr_image(card, (44, 18, 294, 39), 5, resample.BICUBIC)),
    ("en-US", _ocr_image(card, (45, 18, 294, 40), 4, resample.BICUBIC)),
    ("zh-Hans-CN", _ocr_image(card, (45, 18, 294, 40), 4, resample.LANCZOS)),
    # Keep the full glyph line and a little white margin so OCR separates 5 and 6.
    ("zh-Hans-CN", _ocr_image(card, (37, 126, 246, 146), 3, resample.BICUBIC)),
    ("zh-Hans-CN", _ocr_image(card, (37, 128, 246, 150), 3, resample.LANCZOS)),
  )
  readings = (ocr or _windows_ocr)(requests)
  if len(readings) != len(requests) or any(not isinstance(text, str) for text in readings):
    return ProfileCard(bounds)
  names = readings[:3]
  account = None
  if all(len(_ACCOUNT.findall(_text(name))) <= 1 for name in names):
    account = _consensus(names, _account)
  table, status = _consensus(readings[3:], _table) or (None, None)
  return ProfileCard(bounds, account, table, status)


# The child's output goes directly into memory. No image or recognized account is written to disk.
_WIN_OCR = r"""
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null=[Windows.Globalization.Language,Windows.Globalization,ContentType=WindowsRuntime]
$null=[Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime]
$null=[Windows.Media.Ocr.OcrResult,Windows.Foundation,ContentType=WindowsRuntime]
$null=[Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics.Imaging,ContentType=WindowsRuntime]
$null=[Windows.Graphics.Imaging.SoftwareBitmap,Windows.Graphics.Imaging,ContentType=WindowsRuntime]
$null=[Windows.Storage.Streams.InMemoryRandomAccessStream,Windows.Storage.Streams,ContentType=WindowsRuntime]
$null=[Windows.Storage.Streams.DataWriter,Windows.Storage.Streams,ContentType=WindowsRuntime]
$convert = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
  $_.Name -eq 'AsTask' -and $_.IsGenericMethodDefinition -and
  $_.GetGenericArguments().Length -eq 1 -and $_.GetParameters().Length -eq 1
} | Select-Object -First 1
function Complete($request, [type]$type) {
  $task = $convert.MakeGenericMethod($type).Invoke($null, @($request))
  $task.GetAwaiter().GetResult()
}
$engines = @{}
$results = @(foreach ($item in ([Console]::In.ReadToEnd() | ConvertFrom-Json)) {
  if (!$engines.ContainsKey($item.language)) {
    $engines[$item.language] = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage([Windows.Globalization.Language]::new($item.language))
  }
  if ($null -eq $engines[$item.language]) { ''; continue }
  $stream = [Windows.Storage.Streams.InMemoryRandomAccessStream]::new()
  $writer = [Windows.Storage.Streams.DataWriter]::new($stream)
  $writer.WriteBytes([Convert]::FromBase64String($item.image))
  $null = Complete ($writer.StoreAsync()) ([uint32])
  $null = $writer.DetachStream()
  $writer.Dispose()
  $stream.Seek(0)
  $decoder = Complete ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
  $bitmap = Complete ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
  $result = Complete ($engines[$item.language].RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
  $result.Text
  $bitmap.Dispose()
  $stream.Dispose()
})
ConvertTo-Json -Compress -InputObject @($results)
"""


def _windows_ocr(requests):
  if sys.platform != "win32":
    return ()
  inputs = []
  for language, image in requests:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    inputs.append({"language": language, "image": base64.b64encode(buffer.getvalue()).decode()})
  command = base64.b64encode(_WIN_OCR.encode("utf-16-le")).decode()
  try:
    result = subprocess.run(
      ["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", command],
      input=json.dumps(inputs).encode(),
      stdout=subprocess.PIPE,
      stderr=subprocess.DEVNULL,
      creationflags=subprocess.CREATE_NO_WINDOW,
      timeout=6,
    )
    if result.returncode == 0:
      values = json.loads(result.stdout)
      if isinstance(values, list):
        return values
  except (OSError, ValueError, subprocess.TimeoutExpired):
    pass
  return ()
