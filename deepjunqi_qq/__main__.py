"""用棋盘观测分析 QQ 四国军棋角色版，支持在本方回合自动落子。"""

import argparse
import json
import random
import sys
import time
from collections import deque
from contextlib import closing, nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING
from zipfile import ZipFile

from junqi import judge
from junqi.agent import HumanLayoutPolicy, setup_geometry
from PIL import Image

from deepjunqi_qq.import_layouts import decode_jql

from .evaluation import PositionEvaluation, evaluation_text
from .formation import FormationChange, load_training_layouts, visible_layout
from .inference import Inference, LiveSearch
from .tracker import BOARD, EARLY_OPENING_LIMIT, Tracker
from .vision import Frame, Vision

if TYPE_CHECKING:
  from .windows import Bounds

SEAT_DIRECTIONS = ("北", "东", "南", "西")
PIECE_NAMES = (
  "工兵",
  "排长",
  "连长",
  "营长",
  "团长",
  "旅长",
  "师长",
  "军长",
  "司令",
  "地雷",
  "炸弹",
  "军旗",
)
# Defaults when neither the command line nor the server config names the files (see the README).
DEFAULT_WEIGHTS = Path("models") / "move.pt"
DEFAULT_TRAINING_LAYOUTS = Path("models") / "training-layouts.json"


def read_layout(path, index, split):
  if path is None:
    return None
  if path.suffix.lower() == ".jql":
    layout = decode_jql(path.read_bytes())
  else:
    if path.suffix.lower() == ".zip":
      with ZipFile(path) as archive:
        raw = archive.read(f"{split}.json")
    else:
      raw = path.read_bytes()
    layout = HumanLayoutPolicy.from_data(json.loads(raw)).layouts[index]
  # QQ 布阵文件从画面左往右；蓝方朝下时原生席位的阵型列从右往左。
  return [int(layout[i]) for i in setup_geometry()[2]]


def label(cell):
  if cell >= 120:
    row, col = divmod(cell - 120, 3)
    return f"中央{row + 1}-{col + 1}"
  seat, slot = divmod(cell, 30)
  row, col = divmod(slot, 5)
  return f"{SEAT_DIRECTIONS[seat]}{row + 1}-{col + 1}"


def same_visible_board(left, right):
  return (left.owners, left.kinds) == (right.owners, right.kinds)


def _blinking_piece(before, frame, viewer):
  if before is None or frame is None or not frame.reliable or not frame.my_turn:
    return None
  changed = [i for i, (old, new) in enumerate(zip(before.owners, frame.owners)) if old != new]
  if len(changed) != 1:
    return None
  src = changed[0]
  if (
    before.owners[src] != viewer
    or frame.owners[src] != -1
    or frame.kinds[src] != -1
    or src in frame.yellow
    and src not in before.yellow
    or before.kinds[:src] != frame.kinds[:src]
    or before.kinds[src + 1 :] != frame.kinds[src + 1 :]
  ):
    return None
  return src


@dataclass
class SelectedMove:
  revision: int
  frame: Frame
  src: int
  dst: int
  check_after: float
  visible_since: float | None = None
  reselected: bool = False
  pointer_probe: tuple["Bounds", tuple[int, int]] | None = None


@dataclass
class PendingMove:
  revision: int
  submitted_at: float
  frame: Frame
  src: int
  dst: int
  timed_out: bool = False
  result_visible: bool = False


class StableFrames:
  def __init__(self):
    self.frame = None
    self.first_seen = 0.0
    self.markers = deque()

  def update(self, frame, now):
    before = self.frame
    # 红框和黄箭头可能先于计时器出现。按占位短存动画信号，留给同一盘面。
    while self.markers and now - self.markers[0][0] > 1.5:
      self.markers.popleft()
    if frame is None:
      self.markers.clear()
    elif frame.red or frame.yellow:
      self.markers.append((now, frame.owners, frame.red, frame.yellow, frame.arrow_directions))

    if frame is None or not frame.reliable:
      self.frame = None
      return None
    if (
      before is None
      or not same_visible_board(before, frame)
      or (before.points, before.my_turn, before.turn) != (frame.points, frame.my_turn, frame.turn)
    ):
      self.first_seen = now
      self.frame = frame
      return None
    self.frame = frame
    if now - self.first_seen < 0.16:
      return None
    return self.with_markers(frame)

  def with_markers(self, frame):
    red, yellow, directions = set(), set(), set()
    for _, owners, targets, path, arrows in self.markers:
      if owners == frame.owners:
        red.update(targets)
        yellow.update(path)
        directions.update(arrows)
    return replace(
      frame,
      red=tuple(sorted(red)),
      yellow=tuple(sorted(yellow)),
      arrow_directions=tuple(sorted(directions)),
    )


def ready(tracker, frame):
  if tracker.spectating or frame.spectating or not frame.my_turn or tracker.turn != tracker.viewer:
    return False
  own = [i for i, owner in enumerate(frame.owners) if owner == tracker.viewer]
  if not own or any(frame.kinds[i] < 0 for i in own):
    return False
  if tracker.game is None:
    return True
  game = tracker.game
  if game.done or game.turn != tracker.viewer:
    return False
  cells = judge.observe_for(game, tracker.viewer, history_limit=0)["cells"]
  return tuple(cells[:, 1]) == frame.owners and all(cells[i, 2] == frame.kinds[i] for i in own)


def get_analysis(inference, tracker, frame, top, *, spectator_model=False):
  if tracker.spectating:
    if not spectator_model or inference is None:
      return None
    visible = tracker.spectator_observation()
    if visible is None:
      return None
    return inference.analyze(visible, direction=tracker.direction, allow_pass=True, top=top)
  if not ready(tracker, frame):
    return None
  if tracker.game is not None:
    return inference.analyze_game(tracker.game, allow_pass=True, top=top)
  return inference.analyze(
    tracker.observation(), direction=tracker.direction, allow_pass=True, top=top
  )


def evaluation_observation(tracker):
  if tracker.spectating:
    return tracker.spectator_observation(require_own_turn=False)
  frame = tracker.frame
  if frame is None or tracker.turn is None or tracker.turn < 0 or frame.spectating:
    return None
  own = [kind for owner, kind in zip(frame.owners, frame.kinds) if owner == tracker.viewer]
  return tracker.observation() if own and min(own) >= 0 else None


def destinations(analysis, tracker, frame):
  result = []
  for move in analysis.moves:
    if move.src is None:
      result.append((frame.skip,))
    else:
      result.append(tuple(frame.points[tracker.to_absolute[cell]] for cell in (move.src, move.dst)))
  return result


def screen_step(frame):
  return f"QQ 显示 {frame.step} 步" if frame.step is not None else "QQ 步数未知"


def spectator_waiting(tracker, frame):
  if tracker.turn is None or tracker.turn < 0:
    return "正在确认行棋方"
  if frame.turn is not None and frame.turn != tracker.turn:
    return "正在同步回合"
  if tracker.turn != tracker.viewer:
    return "轮到南方时显示走法"
  ranks = [kind for owner, kind in zip(frame.owners, frame.kinds) if owner == tracker.viewer]
  if not ranks:
    return "南方已无在盘棋子"
  visible = sum(kind >= 0 for kind in ranks)
  if visible < len(ranks):
    return f"南方棋种已识别 {visible}/{len(ranks)} 枚"
  return "正在核对南方棋种"


def overlay_content(analysis, tracker, frame, auto, notice, *, spectator_model=False):
  if tracker.spectating:
    counts = "  ".join(f"{side} {frame.owners.count(i)}" for i, side in enumerate(SEAT_DIRECTIONS))
    lines = [f"场上棋子  {counts}"]
    if tracker.turn is not None and tracker.turn >= 0:
      lines.append(f"当前行棋  {SEAT_DIRECTIONS[tracker.turn]}")
    status = f"{screen_step(frame)} · {'模型预览' if spectator_model else '旁观识别'}"
    if analysis is None:
      if spectator_model:
        lines.append(spectator_waiting(tracker, frame))
      else:
        lines.append("旁观 OBS 使用公开盘面")
      alternatives = ()
      if tracker.events and tracker.events[-1].src >= 0:
        event = tracker.events[-1]
        alternatives = ((frame.points[event.src], frame.points[event.dst]),)
      return dict(status=status, lines=lines, alternatives=alternatives)
    history_label = "从开局追踪" if tracker.history_complete else "部分历史"
    lines.append(f"南方视角 · OBS {history_label}")
  else:
    from_opening = tracker.history_complete or tracker.opening_missing is not None
    turn_number = f"OBS 第 {tracker.ply} 手" if from_opening else screen_step(frame)
    status = f"{turn_number} · {'自动走棋' if auto else '建议模式'}"
    lines = ["OBS 从开局重建" if tracker.history_complete else "OBS 部分重建 · 历史缺失"]
    if tracker.opening_missing is not None:
      lines = [f"OBS 部分历史 · 从开局第 {tracker.opening_missing} 手后接入"]
    if from_opening and frame.step is not None and frame.step != tracker.ply:
      lines.append(screen_step(frame))
    if notice:
      lines.append(notice)
  moves = destinations(analysis, tracker, frame) if analysis is not None else []
  if not moves:
    lines.append(
      "当前盘面无可评分走法"
      if tracker.spectating
      else "等待本方"
      if not frame.my_turn
      else "等待验证当前棋盘"
    )
    return dict(status=status, lines=lines)
  for i, move in enumerate(analysis.moves, 1):
    if move.src is None:
      desc = "跳过"
    else:
      src, dst = map(int, tracker.to_absolute[[move.src, move.dst]])
      desc = f"{PIECE_NAMES[frame.kinds[src]]} {label(src)} → {label(dst)}"
    lines.append(f"{i}. {desc}  {move.probability:.1%}")
  if analysis.pass_probability is not None and all(move.src is not None for move in analysis.moves):
    lines.append(f"跳过  {analysis.pass_probability:.1%}")
  primary = moves[0]
  return dict(
    status=status,
    lines=lines,
    source=primary[0] if len(primary) == 2 else None,
    destination=primary[1] if len(primary) == 2 else None,
    skip=primary[0] if len(primary) == 1 else None,
    alternatives=tuple(move for move in moves[1:] if len(move) == 2),
  )


def log_view(file, tracker, frame, analysis):
  if file is None:
    return

  def write(step, frame, turn, reason, observation, event=None, analysis=None):
    record = dict(
      step=step,
      screen_step=frame.step,
      turn=turn,
      complete=tracker.history_complete,
      opening_missing=tracker.opening_missing,
      spectating=tracker.spectating,
      direction=tracker.direction,
      tracking=reason,
      event=asdict(event) if event is not None else None,
      red_cells=frame.red,
      yellow_cells=frame.yellow,
      arrow_directions=frame.arrow_directions,
      observation={key: value.tolist() for key, value in observation.items()},
      analysis=(
        dict(
          moves=[asdict(move) for move in analysis.moves],
          outcome=analysis.outcome,
          pass_probability=analysis.pass_probability,
        )
        if analysis is not None
        else None
      ),
    )
    if analysis is not None and tracker.spectating:
      visible = tracker.spectator_observation(require_own_turn=False)
      if visible is not None:
        record["inference_observation"] = {key: value.tolist() for key, value in visible.items()}
    file.write(json.dumps(record, ensure_ascii=False) + "\n")

  if tracker.recovered_opening is not None:
    opening_frame, opening_obs = tracker.recovered_opening
    write(0, opening_frame, tracker.first, "由开局走法确认起点", opening_obs)
  if tracker.recovered_opening_intermediate is not None:
    middle_frame, middle_obs, middle_event = tracker.recovered_opening_intermediate
    write(1, middle_frame, middle_frame.turn, "由开局走法补回首手", middle_obs, middle_event)
  write(
    tracker.ply,
    frame,
    tracker.turn,
    tracker.reason,
    tracker.observation(),
    tracker.event,
    analysis,
  )
  file.flush()


def run_screenshots(paths, vision, tracker, inference, top, journal, *, spectate, spectator_model):
  failed = False
  for path in paths:
    with Image.open(path) as image:
      frame = vision.read(image, spectator_mode=True if spectate else None)
    if frame is None:
      print(f"{path.name}  未识别到对局棋盘")
      failed = True
      continue
    if frame.setting_up:
      tracker.reset()
      print(f"{path.name}  布阵中 · 已识别完成调度")
      continue
    spectating = spectate or frame.spectating or (tracker.spectating and not frame.my_turn)
    if tracker.spectating != spectating:
      tracker.spectating = spectating
      tracker.reset()
    counts = "/".join(str(frame.owners.count(i)) for i in range(4))
    seat_order = "北东南西"
    if not frame.reliable or not tracker.accept(frame, recover=True):
      print(f"{path.name}  {screen_step(frame)} · {seat_order} {counts} · 画面未通过验证")
      failed = True
      continue
    result = get_analysis(inference, tracker, frame, top, spectator_model=spectator_model)
    search_note = ""
    if (
      result is not None
      and getattr(inference, "searcher", None) is not None
      and tracker.search_trace is not None
    ):
      state = inference.search_state(tracker.game, tracker.search_trace)
      result, search_note = inference.search(state, result, top)
    content = overlay_content(
      result, tracker, frame, False, search_note, spectator_model=spectator_model
    )
    if result is None and inference is not None and (not tracker.spectating or spectator_model):
      position = evaluation_observation(tracker)
      if position is not None:
        result = inference.evaluate(position, direction=tracker.direction)
    print(f"{path.name}  {screen_step(frame)} · {seat_order} {counts}")
    if result is not None and result.outcome is not None:
      side = "南方阵营" if tracker.spectating else "我方"
      print(evaluation_text(result.outcome, tracker.ply, side))
    print("\n".join(f"  {line}" for line in content["lines"]))
    log_view(journal, tracker, frame, result)
  return int(failed)


def _confirm_dialog_target(hwnd, bounds, action, point, fingerprint, expected_owner):
  from .dialog import read_dialog
  from .windows import capture, capture_with_owned_dialog, dialog_target, is_foreground

  owner = None
  if is_foreground(hwnd):
    fresh = capture(hwnd)
  else:
    owned = capture_with_owned_dialog(hwnd)
    if owned is None:
      return None
    fresh, owner = owned
  if (
    fresh is None
    or fresh.bounds != bounds
    or expected_owner is not None
    and owner != expected_owner
  ):
    return None
  confirmed = read_dialog(fresh.rgb)
  if confirmed is None or action == "acknowledge" and confirmed.decline is not None:
    return None
  if fingerprint is not None and confirmed.fingerprint != fingerprint:
    return None
  actual = confirmed.decline if action == "decline" else confirmed.acknowledgment
  if actual is None or max(abs(actual[0] - point[0]), abs(actual[1] - point[1])) > 3:
    return None
  if owner is None:
    return hwnd, bounds, actual
  target = dialog_target(hwnd, bounds, actual)
  return target if target is not None and target[0] == owner else None


def _read_click_frame(hwnd, bounds, vision, tracker):
  from .dialog import read_dialog
  from .windows import capture

  shot = capture(hwnd)
  if shot is None or shot.bounds != bounds or read_dialog(shot.rgb) is not None:
    return None
  frame = tracker.complete_own_kinds(vision.read(shot.rgb, spectator_mode=False))
  if frame and frame.reliable and frame.my_turn and not frame.spectating and not frame.setting_up:
    return frame
  return None


def _confirm_automation_target(hwnd, bounds, expected_owner, action, point, vision):
  from .automation_table import read_table_controls
  from .dialog import read_dialog
  from .windows import capture, capture_with_owned_dialog, dialog_target, is_foreground

  owner = None
  if is_foreground(hwnd):
    fresh = capture(hwnd)
  else:
    owned = capture_with_owned_dialog(hwnd)
    if owned is None:
      return None
    fresh, owner = owned
  if fresh is None or fresh.bounds != bounds or owner != expected_owner:
    return None
  dialog = read_dialog(fresh.rgb)
  frame = vision.read(fresh.rgb, spectator_mode=False) if dialog is None else None
  current = getattr(read_table_controls(fresh.rgb, frame=frame, dialog=dialog), action)
  if current is None or max(abs(a - b) for a, b in zip(current, point)) > 3:
    return None
  if owner is None:
    return hwnd, bounds, current
  target = dialog_target(hwnd, bounds, current)
  return target if target is not None and target[0] == owner else None


def live(args, vision, tracker, inference, journal, *, frame_journal=None, screenshot_journal=None):
  from .dialog import read_dialog
  from .overlay import Overlay
  from .windows import (
    ClickResult,
    Hotkeys,
    activate_window,
    capture,
    capture_behind_panel,
    capture_with_owned_dialog,
    client_bounds,
    find_game_window,
    input_allowed,
    is_foreground,
    move_client_pointer,
    pointer_at_client_point,
    submit_client_click,
  )

  try:
    from .window_capture import WindowCapture

    window_capture = WindowCapture()
    if window_capture.last_error:
      print(f"后台窗口捕获不可用，继续监测前台 QQ。{window_capture.last_error}", flush=True)
  except (ImportError, OSError) as error:
    window_capture = None
    print(f"后台窗口捕获不可用，继续监测前台 QQ。{error}", flush=True)

  overlay = Overlay()
  overlay.standby(None, status="等待 QQ 四国军棋对局")
  automation = None
  config = getattr(args, "automation_config", None)
  if config is not None:
    from .automation import Action
    from .automation_lobby import LobbyAdapter
    from .automation_runtime import BoardEvidence, MatchAutomation
    from .automation_table import TableControls, read_table_controls

    automation = MatchAutomation(
      config,
      LobbyAdapter(config),
      dry_run=args.automation_dry_run,
    )
  mode = "spectator-model" if args.spectator_model else "spectate" if args.spectate else "play"
  if mode == "play" and args.require_opening:
    tracker.note_setup()
  controls = None
  if args.panel:
    controls = (
      overlay.open_controls(mode, coordinated=True)
      if automation is not None
      else overlay.open_controls(mode)
    )
  training_path = getattr(args, "training_layouts", DEFAULT_TRAINING_LAYOUTS)
  training_available = controls is not None and training_path.exists()
  training_pool = None
  formation = None
  formation_requested_until = None
  formation_status = ""
  hotkeys = Hotkeys()
  stable = StableFrames()
  window = None
  auto = args.auto and mode == "play"
  focus_on_enable = False
  click_permitted = None
  last_key = None
  logged = None
  root_analysis = None
  position_evaluation = PositionEvaluation() if inference is not None else None
  live_search = LiveSearch(inference) if getattr(inference, "searcher", None) is not None else None
  pending = None
  attempted = None
  retried_revision = None
  next_click_at = 0.0
  selected_move = None
  reset_queued = False
  setting_up = False
  match_started = False
  last_seen_play = False
  dialog_submission = None
  waiting_for_new_table = False
  notice = ""
  automation_status = ""
  automation_diagnostics = None
  engine = (
    "旁观识别" if inference is None else f"OBS{inference.history_length} · {inference.device}"
  )
  if args.spectator_model:
    engine += " · 旁观模型预览"
  if live_search is not None:
    engine += " · 搜索首选"
  print(f"{engine} · 等待 QQ 四暗对局", flush=True)
  keys_help = "F9 重新同步 · F10 退出"
  if automation is not None:
    keys_help = "F8 切换房间协同 · " + keys_help
  elif mode == "play" or controls is not None:
    keys_help = "F8 切换自动走棋 · " + keys_help
  print(keys_help, flush=True)
  try:
    while True:
      start = time.monotonic()
      overlay.update()
      keys = hotkeys.poll() + (controls.poll() if controls is not None else ())
      if "quit" in keys:
        break
      selected = next(
        (key.split(":", 1)[1] for key in reversed(keys) if key.startswith("mode:")), mode
      )
      if automation is not None:
        selected = mode
        if "toggle" in keys:
          automation.set_running(not automation.running)
        if "reset" in keys:
          automation.set_running(False)
      switched = selected != mode
      mode = selected
      spectate = mode != "play"
      spectator_model = mode == "spectator-model"
      was_spectating = tracker.spectating
      if switched:
        tracker.spectating = spectate
        click_permitted = input_allowed(window) if window is not None and not spectate else None
      if (
        automation is None
        and "toggle" in keys
        and not spectate
        and not tracker.spectating
        and click_permitted is not False
      ):
        auto = not auto
        focus_on_enable = auto
        notice = ""
        print("自动走棋已开启" if auto else "自动走棋已暂停", flush=True)
      if switched or reset_queued or "reset" in keys:
        preserve_history = (
          switched and was_spectating and spectate and not reset_queued and "reset" not in keys
        )
        if not preserve_history:
          if spectate:
            tracker.reset()
          else:
            tracker.note_setup()
          stable = StableFrames()
          setting_up = False
        reset_queued = False
        auto = False
        focus_on_enable = False
        last_key = logged = pending = attempted = None
        if position_evaluation is not None:
          position_evaluation.reset()
        selected_move = None
        formation = formation_requested_until = None
        formation_status = ""
        notice = "已切换模式 · 自动走棋已暂停" if switched else "已清空记录 · 等待新一局开局"

      hwnd = (
        find_game_window(args.title, unique=True, preferred=automation.match_window)
        if automation is not None
        else find_game_window(args.title)
      )
      if hwnd is None and window is None:
        waiting_for_new_table = True
      if hwnd is not None and hwnd != window:
        preserve_match = automation is not None and automation.match_window is not None
        if (window is not None or waiting_for_new_table) and not preserve_match:
          tracker.spectating = spectate
          if spectate:
            tracker.reset()
          else:
            tracker.note_setup()
          waiting_for_new_table = False
          stable = StableFrames()
          last_key = logged = pending = attempted = None
          if position_evaluation is not None:
            position_evaluation.reset()
          selected_move = None
          formation = formation_requested_until = None
          formation_status = ""
          match_started = False
          if window is not None:
            auto = False
            focus_on_enable = False
          setting_up = False
          if window is not None:
            notice = "已换窗 · 自动走棋已暂停"
        window = hwnd
        last_seen_play = False
        dialog_submission = None
        click_permitted = input_allowed(hwnd) if hwnd is not None and not spectate else None
      if focus_on_enable and click_permitted is False:
        auto = False
        focus_on_enable = False
      if "formation_cancel" in keys and (formation_requested_until is not None or formation):
        formation = formation_requested_until = None
        formation_status = "已取消换阵型 · 可手动布阵"
      activating_auto = auto and focus_on_enable
      formation_available = (
        hwnd is not None and not spectate and click_permitted is not False and training_available
      )
      requesting_formation = (
        automation is None
        and formation_available
        and "formation" in keys
        and "formation_cancel" not in keys
        and formation is None
        and formation_requested_until is None
      )
      if requesting_formation:
        formation_requested_until = start + 2.0
        formation_status = "正在切回 QQ · 等待确认布阵"
      if hwnd and (
        "focus" in keys or automation is None and (activating_auto or requesting_formation)
      ):
        focus_on_enable = False
        if activate_window(hwnd):
          notice = ""
        else:
          notice = "自动走棋已开启 · 请手动切回 QQ" if activating_auto else "请点击 QQ 对局窗口继续"
      foreground = bool(hwnd and is_foreground(hwnd))
      status = "QQ 已连接 · 等待新画面" if hwnd else "等待 QQ 四国军棋对局"
      detail = "" if spectate else notice
      state = "error" if tracker.history_interrupted else "idle"
      board_preview = None
      position_key = None
      show_evaluation = position_evaluation is not None and (not spectate or spectator_model)
      if show_evaluation:
        position_evaluation.poll()
      screenshot_issues = {}
      if click_permitted is False:
        detail = "建议可用 · 自动点击需要同等权限"
      checking_formation = formation_requested_until is not None or formation is not None
      # 控制面板可能刚抢走前台，WGC 仍可能留着先前的相位。换阵以切回 QQ 后的画面为准。
      shot = (
        capture(hwnd) if foreground and (checking_formation or automation is not None) else None
      )
      source = "desktop" if shot is not None else None
      if shot is None and hwnd and not foreground and controls is not None:
        panel_hwnd = controls.hwnd
        if panel_hwnd:
          shot = capture_behind_panel(hwnd, panel_hwnd, overlay_hwnd=overlay.hwnd)
          if shot is not None:
            source = "desktop-panel"
      if shot is None and hwnd and window_capture is not None:
        shot = window_capture.capture(hwnd)
        if shot is not None:
          source = "wgc"
      if shot is None and foreground and not checking_formation:
        shot = capture(hwnd)
        if shot is not None:
          source = "desktop"
      dialog = read_dialog(shot.rgb) if shot is not None else None
      can_answer = auto and not spectate and not tracker.spectating and click_permitted is not False
      visible_dialog, visible_shot = dialog, shot
      owned_window = None
      if (
        hwnd
        and not foreground
        and (shot is None or (can_answer or automation is not None) and dialog is None)
      ):
        owned_capture = capture_with_owned_dialog(hwnd)
        if owned_capture is not None:
          owned_shot, owned_window = owned_capture
          visible_dialog = read_dialog(owned_shot.rgb)
          if visible_dialog is not None:
            visible_shot = owned_shot
            if shot is None:
              shot, source, dialog = owned_shot, "desktop-dialog", visible_dialog
      captured_frame = (
        vision.read(shot.rgb, spectator_mode=spectate)
        if shot is not None and dialog is None
        else None
      )
      raw = tracker.complete_own_kinds(captured_frame)
      if (
        pending is not None
        and raw is not None
        and raw.match_started
        and (raw.reliable or raw.board_reliable)
        and (
          (raw.turn is not None and raw.turn != tracker.viewer)
          or (
            pending.src >= 0
            and raw.owners[pending.src] < 0
            and raw.owners[pending.dst] == tracker.viewer
          )
        )
      ):
        pending.result_visible = True
      editable = (
        not spectate and raw is not None and raw.setup_editable and click_permitted is not False
      )
      automation_input = None
      if automation is not None:
        board_controls = (
          read_table_controls(shot.rgb, frame=captured_frame, dialog=dialog)
          if shot is not None
          else TableControls()
        )
        popup_controls = (
          read_table_controls(visible_shot.rgb, dialog=visible_dialog)
          if visible_dialog is not None and visible_shot is not shot
          else board_controls
        )
        active_board = bool(raw and raw.match_started and not raw.spectating and not raw.setting_up)
        previous_setup = automation.setup_key
        decision, auto = automation.tick(
          BoardEvidence(
            hwnd,
            active=active_board,
            reliable=active_board and raw.reliable,
            fresh=source == "desktop" and foreground,
            setup=bool(raw and raw.setup_editable and raw.setup_finish is not None),
            editable=editable,
            settled=popup_controls.settled,
            ready_available=board_controls.ready is not None,
            result_ack_available=popup_controls.result_ack is not None,
            resign_available=board_controls.resign is not None,
            resign_confirm_available=popup_controls.resign_confirmation is not None,
            history_interrupted=tracker.history_interrupted,
          ),
          start,
        )
        if previous_setup != automation.setup_key:
          formation = formation_requested_until = None
        auto = auto and click_permitted is not False
        can_answer = (
          decision.allow_dialog
          and automation.running
          and not automation.dry_run
          and click_permitted is not False
          and hwnd == automation.match_window
        )
        if automation.detail != automation_status:
          automation_status = automation.detail
          print(f"QQ 协同 · {automation_status}", flush=True)
        if automation.dry_run and automation.diagnostics != automation_diagnostics:
          automation_diagnostics = automation.diagnostics
          if automation_diagnostics is not None:
            print(json.dumps(automation_diagnostics, ensure_ascii=False), flush=True)
        if not automation.running or automation.dry_run:
          if formation is not None or formation_requested_until is not None:
            automation.formation_result(False)
          formation = formation_requested_until = None
        elif (
          hwnd is not None
          and not foreground
          and visible_dialog is None
          and (
            auto
            and active_board
            and raw.my_turn
            or decision.allow_setup
            and (checking_formation or decision.action in {Action.FORM, Action.READY})
          )
          and automation.focus_due(start)
        ):
          activate_window(hwnd)
        if decision.action is Action.FORM:
          if (
            automation.running
            and not automation.dry_run
            and formation_available
            and formation is None
            and formation_requested_until is None
          ):
            formation_requested_until = start + 4.0
            formation_status = "等待确认可编辑布阵"
            automation.formation_started()
          else:
            automation.report_input(decision, False)
        automation_controls = {
          Action.READY: ("ready", board_controls.ready, shot, None),
          Action.SURRENDER: ("resign", board_controls.resign, shot, None),
          Action.CONFIRM_SURRENDER: (
            "resign_confirmation",
            popup_controls.resign_confirmation,
            visible_shot,
            owned_window,
          ),
          Action.ACK_RESULT: ("result_ack", popup_controls.result_ack, visible_shot, owned_window),
        }
        if decision.action in automation_controls:
          action, point, input_shot, owner = automation_controls[decision.action]
          submitted = False
          if (
            automation.running
            and not automation.dry_run
            and click_permitted is not False
            and hwnd is not None
            and input_shot is not None
            and point is not None
          ):
            target = _confirm_automation_target(
              hwnd, input_shot.bounds, owner, action, point, vision
            )
            if target is not None:
              interrupted = hotkeys.poll()
              if "quit" in interrupted:
                break
              if interrupted:
                reset_queued = "reset" in interrupted
                automation.set_running(False)
                auto = can_answer = False
              else:
                submitted = submit_client_click(*target) is not ClickResult.BLOCKED
          automation.report_input(decision, submitted)
          if submitted:
            automation_input = action
            auto = False
            print(f"QQ 协同已提交 · {action}", flush=True)
        if automation.match_window is not None and (
          hwnd != automation.match_window or raw is not None and raw.setting_up
        ):
          shot = captured_frame = raw = dialog = visible_dialog = None
          editable = False
        if automation.match_window is None and match_started and not active_board and not editable:
          tracker.note_setup()
          stable = StableFrames()
          last_key = logged = pending = attempted = selected_move = None
          match_started = False
          if position_evaluation is not None:
            position_evaluation.reset()
      if raw is not None and raw.match_started and (not checking_formation or source == "desktop"):
        if checking_formation:
          detail = notice = "QQ 已开局 · 未执行换阵型"
        formation = formation_requested_until = None
        formation_status = ""
      elif checking_formation and (automation is None or decision.allow_setup):
        fresh_setup = raw if source == "desktop" and editable else None
        if formation_requested_until is not None:
          current = visible_layout(fresh_setup, seat=tracker.viewer)
          if current is not None:
            formation_requested_until = None
            try:
              if training_pool is None:
                training_pool = load_training_layouts(training_path)
              candidates = [layout for layout in training_pool if layout != current]
              if not candidates:
                formation_status = "训练库中没有不同的阵型"
              else:
                formation = FormationChange(
                  current, random.choice(candidates), start, seat=tracker.viewer
                )
                tracker.layout = None
            except (OSError, ValueError, KeyError, IndexError) as error:
              formation_status = f"无法换阵型 · {error}"
          elif start >= formation_requested_until:
            formation_requested_until = None
            formation_status = "未读到当前可编辑布阵"
          if formation_requested_until is None and formation is None and automation is not None:
            automation.formation_result(False)
        if formation is not None:
          formation.advance(
            fresh_setup,
            start,
            lambda point: submit_client_click(hwnd, shot.bounds, point) is not ClickResult.BLOCKED,
            lambda point: move_client_pointer(hwnd, shot.bounds, point),
            lambda point: pointer_at_client_point(hwnd, shot.bounds, point),
          )
          formation_status = formation.status
          if formation.done:
            if formation_status.startswith("换阵停止"):
              screenshot_issues["formation-unconfirmed"] = formation_status
            if automation is not None:
              automation.formation_result(formation_status.startswith("训练阵型已核对"))
            formation = None
      if raw is not None and raw.reliable:
        last_seen_play = raw.match_started and not raw.spectating and not raw.setting_up
        if visible_dialog is None and owned_window is None:
          dialog_submission = None
      if (
        shot is not None
        and dialog is None
        and (
          captured_frame is None or not captured_frame.reliable and not captured_frame.setting_up
        )
      ):
        screenshot_issues["screen-decode"] = (
          "未识别出棋盘"
          if captured_frame is None
          else "己方棋种已用已确认盘面补全"
          if raw.reliable
          else "识别到棋盘，但画面未通过可靠性检查"
        )
      dialog_input = automation_input
      move_input = None
      if (
        can_answer
        and visible_dialog is not None
        and automation_input is None
        and (
          automation is None
          or not popup_controls.settled
          and popup_controls.resign_confirmation is None
        )
      ):
        if visible_dialog.decline is not None:
          action, point = "decline", visible_dialog.decline
        elif (dialog is not None or automation is not None) and match_started and last_seen_play:
          action, point = "acknowledge", visible_dialog.acknowledgment
        else:
          action, point = None, None
        if point is not None:
          previous = dialog_submission
          fingerprint = visible_dialog.fingerprint
          same_reply = (
            previous is not None
            and previous[0] == action
            and all(abs(a - b) <= 3 for a, b in zip(previous[1], point))
            and previous[2] == fingerprint
            and (owned_window is None or previous[3] is None or previous[3] == owned_window)
          )
          if not same_reply:
            target = _confirm_dialog_target(
              hwnd, visible_shot.bounds, action, point, fingerprint, owned_window
            )
            if target is not None:
              interrupted = hotkeys.poll()
              if "quit" in interrupted:
                break
              if interrupted:
                reset_queued = "reset" in interrupted
                auto = False
                if automation is not None:
                  automation.set_running(False)
              elif submit_client_click(*target) is not ClickResult.BLOCKED:
                dialog_submission = action, point, fingerprint, owned_window
                dialog_input = action
                label = "已提交拒绝请求" if action == "decline" else "已提交确定提示"
                print(f"OBS 第 {tracker.ply} 手 · {label}", flush=True)
      if dialog is not None:
        stable.frame = None
        status = "QQ 提示弹窗遮挡棋盘"
        detail = f"保留 OBS 第 {tracker.ply} 手 · 等待画面恢复"
        if state != "error":
          state = "warning"
        screenshot_issues["dialog-occlusion"] = status
        if dialog_submission is not None and dialog_submission[2] == dialog.fingerprint:
          label = "已提交拒绝请求" if dialog_submission[0] == "decline" else "已提交确定提示"
          detail = f"{label} · 等待恢复 OBS 第 {tracker.ply} 手后的画面"
      elif shot is None:
        stable.update(None, start)
        if match_started:
          screenshot_issues["capture-gap"] = "对局中未收到 QQ 画面"
        elif not spectate and formation_status:
          detail = formation_status
        if match_started and state != "error":
          state = "warning"
        if hwnd and not foreground and not checking_formation:
          detail = "QQ 在后台或被遮挡 · 点「返回 QQ」继续采集"
        if pending is not None:
          detail = f"保留 OBS 第 {tracker.ply} 手 · {detail or '等画面恢复后核对走子'}"
      elif raw is not None and raw.setting_up:
        if not setting_up:
          tracker.note_setup()
          stable = StableFrames()
          last_key = logged = pending = attempted = None
          selected_move = None
          setting_up = True
        match_started = False
        if position_evaluation is not None:
          position_evaluation.reset()
        state = "idle"
        status = "QQ 布阵中"
        detail = formation_status or "已识别布阵控件或标记 · 等待开局"
      elif not match_started and not (raw is not None and raw.match_started):
        status = "等待 QQ 开局"
        detail = "正在确认首个行棋画面"
      else:
        setting_up = False
        match_started = True
        status = "QQ 已开局 · 正在识别棋盘"
        blink = (
          _blinking_piece(tracker.frame, raw, tracker.viewer)
          if not spectate and tracker.turn == tracker.viewer
          else None
        )
        # 选中棋子的暗相位不是一次盘面变化。原始帧仍保留在诊断日志中。
        frame = stable.update(raw, start) if blink is None else None
        accepted_early = False
        if (
          frame is None
          and blink is None
          and raw is not None
          and raw.reliable
          and raw.turn is not None
        ):
          marked = stable.with_markers(raw)
          if tracker.accept(marked, arrow_only=True) or tracker.accept_visible_exit(marked):
            frame = marked
            accepted_early = True
        if frame is None:
          if blink is not None:
            status = f"OBS 第 {tracker.ply} 手 · 己方棋子已选中"
          elif pending is not None:
            detail = f"画面已收到 · 正在核对 OBS 第 {tracker.ply} 手后的结果"
            if not pending.timed_out and start - pending.submitted_at >= 3.0:
              pending.timed_out = True
              screenshot_issues["move-unconfirmed"] = detail
          if state != "error":
            state = "warning" if raw is None or not raw.reliable else "normal"
        elif (
          not (
            accepted := accepted_early
            or tracker.accept(frame, recover=start - stable.first_seen >= 1.0)
          )
          or tracker.history_interrupted
          or tracker.awaiting_first_turn
        ):
          if not accepted and not tracker.history_interrupted:
            screenshot_issues["transition-unconfirmed"] = "画面已识别，暂时无法确认这一步"
          if tracker.history_interrupted and start - stable.first_seen >= 1.0:
            state = "error"
            if tracker.frame is None:
              status = "QQ 已开局 · 缺少完整起点"
              detail = "本局首手未确认 · 继续采集画面"
            else:
              status = "QQ 已开局 · 完整历史待恢复"
              detail = f"OBS 确认到第 {tracker.ply} 手 · 画面继续采集\n{tracker.reason}"
          elif tracker.awaiting_first_turn:
            state = "idle"
            status = "QQ 已开局 · 已读到初始盘面"
            detail = "等待确认首手行棋方"
          else:
            if state != "error":
              state = "warning"
            status = "QQ 已开局 · 正在同步走法"
        else:
          key = (
            tracker.revision,
            frame.owners,
            frame.kinds,
            tracker.turn,
            frame.turn,
            frame.my_turn,
          )
          if pending is not None:
            if tracker.revision != pending.revision:
              expected = pending.src, pending.dst
              pending = None
              notice = ""
              event = tracker.event
              if (
                auto
                and event is not None
                and event.actor == tracker.viewer
                and (
                  (event.src, event.dst) != expected or (expected == (-1, -1) and not event.passed)
                )
              ):
                auto = False
                notice = (
                  "实际走法与建议不同 · 继续按已确认的 OBS 走棋"
                  if automation is not None
                  else "未确认建议已执行 · 自动走棋已暂停"
                )
                screenshot_issues["move-mismatch"] = notice
            elif auto and foreground and start - pending.submitted_at >= 3.0:
              if (
                pending.src >= 0
                and pending.revision != retried_revision
                and not pending.result_visible
                and same_visible_board(pending.frame, frame)
                and ready(tracker, frame)
              ):
                retried_revision = pending.revision
                selected_move = SelectedMove(
                  pending.revision,
                  pending.frame,
                  pending.src,
                  pending.dst,
                  time.monotonic() + 0.085,
                )
                pending = None
                notice = "未确认落子 · 重新核对原走法"
                screenshot_issues["move-unconfirmed"] = notice
              elif not pending.timed_out:
                pending.timed_out = True
                notice = "等待确认本手结果 · 自动走棋保持开启"
                screenshot_issues["move-unconfirmed"] = notice
          if key != last_key:
            root_analysis = get_analysis(
              inference, tracker, frame, args.top, spectator_model=spectator_model
            )
            last_key = key
          analysis, searching, search_note = root_analysis, False, ""
          if live_search is not None and not tracker.spectating:
            analysis, searching, search_note = live_search.update(
              key, tracker, root_analysis, args.top
            )
          if show_evaluation and (not tracker.spectating or spectator_model):
            position_key = tracker.revision, tracker.turn, frame.owners, frame.kinds
            position_evaluation.observe(
              position_key,
              tracker.ply,
              analysis,
              lambda: evaluation_observation(tracker),
              inference.evaluate,
              tracker.direction,
            )
          if logged != key:
            log_view(journal, tracker, frame, analysis)
            logged = key

          blocked = (
            args.require_opening
            and not tracker.history_complete
            and tracker.opening_missing is None
          )
          status_note = notice or ("正在核对已提交的操作" if pending is not None else search_note)
          if click_permitted is False:
            status_note = "QQ 权限高于桥接程序 · 无法自动点击"
          elif auto and blocked and not notice:
            status_note = "等待从开局接入"
          if tracker.spectating:
            count = f"OBS 第 {tracker.ply} 手" if tracker.history_complete else screen_step(frame)
            status = f"{count} · 旁观"
            detail = (
              "已显示模型建议"
              if analysis is not None
              else spectator_waiting(tracker, frame)
              if spectator_model
              else "只读盘面追踪"
            )
          elif tracker.history_complete:
            status = f"OBS 第 {tracker.ply} 手 · 从开局追踪"
            detail = status_note
          elif tracker.opening_missing is not None:
            status = f"OBS 第 {tracker.ply} 手 · 开局部分历史"
            detail = status_note or tracker.reason
          else:
            status = f"{screen_step(frame)} · 部分历史"
            detail = status_note
          state = "normal" if tracker.history_complete else "warning"
          if (
            foreground or controls is not None and controls.beside_board_in_foreground(shot.bounds)
          ):
            board_preview = overlay_content(
              analysis,
              tracker,
              frame,
              auto and click_permitted is not False,
              status_note,
              spectator_model=spectator_model,
            )
          if (
            auto
            and not accepted_early
            and foreground
            and click_permitted is not False
            and not blocked
            and not searching
            and analysis
            and analysis.moves
            and pending is None
            and selected_move is None
            and attempted != tracker.revision
            and start >= next_click_at
            and ready(tracker, frame)
          ):
            fresh = _read_click_frame(hwnd, shot.bounds, vision, tracker)
            if (
              fresh is not None
              and same_visible_board(frame, fresh)
              and fresh.points == frame.points
              and fresh.skip == frame.skip
            ):
              interrupted = hotkeys.poll()
              if "quit" in interrupted:
                break
              if interrupted:
                reset_queued = "reset" in interrupted
                auto = False
                if automation is not None:
                  automation.set_running(False)
                notice = "自动走棋已暂停"
                continue
              move = destinations(analysis, tracker, fresh)[0]
              src, dst = (-1, -1)
              if len(move) == 2:
                src, dst = map(
                  int, tracker.to_absolute[[analysis.moves[0].src, analysis.moves[0].dst]]
                )
              previous_destination = next(
                (event.dst for event in reversed(tracker.events) if event.actor == tracker.viewer),
                None,
              )
              # 新回合里，上一次己方落点可能仍带着白框，需要明确点击起点。
              already_selected = src >= 0 and fresh.selected == src and src != previous_destination
              result = None if already_selected else submit_client_click(hwnd, shot.bounds, move[0])
              if result is not None:
                move_input = ("skip" if src < 0 else "source", result.value, src, dst)
              if result is ClickResult.BLOCKED:
                next_click_at = start + 0.25
                if is_foreground(hwnd):
                  notice = "点击暂未提交 · 等待复核后重试"
                  screenshot_issues["input-blocked"] = notice
                else:
                  notice = "等待切回 QQ 后选子"
              else:
                attempted = tracker.revision
                if len(move) == 1:
                  pending = PendingMove(tracker.revision, time.monotonic(), fresh, src, dst)
                  notice = "已提交跳过 · 等待回合确认"
                  print(f"OBS 第 {tracker.ply} 手 · 已提交跳过", flush=True)
                else:
                  selected_move = SelectedMove(
                    tracker.revision, fresh, src, dst, time.monotonic() + 0.085
                  )
                  notice = "正在核对选中棋子" if already_selected else "等候确认选中棋子"
      if selected_move is not None:
        if tracker.revision != selected_move.revision:
          selected_move = None
          if auto:
            notice = ""
        elif (
          not auto
          or not foreground
          or shot is None
          or dialog is not None
          or tracker.history_interrupted
        ):
          selected_move.visible_since = None
          selected_move.pointer_probe = None
          if auto and not foreground:
            notice = "QQ 在后台 · 切回后确认已选棋子"
        elif start >= selected_move.check_after:
          notice = "正在核对选中棋子"
          probe = selected_move.pointer_probe
          pointer_settled = (
            probe is not None and probe[0] == shot.bounds and pointer_at_client_point(hwnd, *probe)
          )
          fresh = _read_click_frame(hwnd, shot.bounds, vision, tracker)
          if fresh is None:
            selected_move.visible_since = None
            selected_move.pointer_probe = None
          else:
            blink = _blinking_piece(selected_move.frame, fresh, tracker.viewer)
            same_board = same_visible_board(selected_move.frame, fresh)
            destination = shot.bounds, fresh.points[selected_move.dst]
            needs_probe = False
            if fresh.selected is not None:
              outlined = fresh.selected == selected_move.src and same_board
              # 白框可能来自鼠标悬停。先移开鼠标，再看白框是否仍在起点。
              selected = (
                outlined
                and pointer_settled
                and probe == destination
                and pointer_at_client_point(hwnd, *destination)
              )
              needs_probe = outlined and not selected
            else:
              # The desktop can show the bright phase again on the immediate second capture.
              selected = blink == selected_move.src or (
                same_board
                and source == "desktop"
                and raw is not None
                and fresh.points == raw.points
                and _blinking_piece(selected_move.frame, raw, tracker.viewer) == selected_move.src
              )
            if selected_move.visible_since is None:
              selected_move.visible_since = start
            can_reselect = same_board or blink is not None
            reselect = can_reselect and start - selected_move.visible_since >= 1.0
            if not can_reselect:
              selected_move.visible_since = None
            if selected or needs_probe or reselect:
              interrupted = hotkeys.poll()
              if "quit" in interrupted:
                break
              if interrupted:
                reset_queued = "reset" in interrupted
                auto = False
                if automation is not None:
                  automation.set_running(False)
                selected_move.visible_since = None
                notice = "自动走棋已暂停"
              elif selected:
                result = submit_client_click(hwnd, *destination)
                move_input = ("destination", result.value, selected_move.src, selected_move.dst)
                if result is ClickResult.BLOCKED:
                  selected_move.check_after = start + 0.25
                  notice = "落点点击暂未提交 · 等待复核后重试"
                  screenshot_issues["input-blocked"] = notice
                else:
                  pending = PendingMove(
                    tracker.revision,
                    time.monotonic(),
                    selected_move.frame,
                    selected_move.src,
                    selected_move.dst,
                  )
                  selected_move = None
                  notice = "已提交走子 · 等待棋盘或回合确认"
                  print(f"OBS 第 {tracker.ply} 手 · 已提交走子", flush=True)
              elif needs_probe:
                if move_client_pointer(hwnd, *destination):
                  selected_move.pointer_probe = destination
                  selected_move.check_after = time.monotonic() + 0.11
                else:
                  selected_move.pointer_probe = None
                  selected_move.check_after = time.monotonic() + 0.25
                  notice = "等待窗口可操作后复核选子"
                  screenshot_issues["input-blocked"] = notice
              elif selected_move.reselected:
                notice = "等待确认棋子选中 · 自动走棋保持开启"
                screenshot_issues["selection-unconfirmed"] = notice
              else:
                # 有些客户端切回后会取消选中。只补选一次，并继续等待可见的选中证据。
                result = submit_client_click(hwnd, shot.bounds, fresh.points[selected_move.src])
                move_input = ("reselect", result.value, selected_move.src, selected_move.dst)
                if result is ClickResult.BLOCKED:
                  selected_move.check_after = start + 0.25
                  notice = "选子点击暂未提交 · 等待复核后重试"
                  screenshot_issues["input-blocked"] = notice
                else:
                  selected_move.reselected = True
                  selected_move.visible_since = None
                  selected_move.pointer_probe = None
                  selected_move.check_after = time.monotonic() + 0.085
                  notice = "已重新选子 · 等待画面确认"
      if frame_journal is not None:
        frame_journal.record(
          frame=captured_frame,
          source=source,
          window=hwnd,
          foreground=foreground,
          captured=shot is not None,
          mode=mode,
          obstruction="qq-dialog" if dialog is not None else None,
          dialog_input=dialog_input,
          auto_enabled=auto,
          move_input=move_input,
        )
      if screenshot_journal is not None:
        if match_started and tracker.history_interrupted:
          screenshot_issues["obs-interruption"] = tracker.reason
        screenshot_journal.record(
          shot,
          frame=captured_frame,
          window=hwnd,
          timestamp=start,
          source=source,
          issues=screenshot_issues,
          obs_step=tracker.ply,
          obs_reason=tracker.reason,
        )
      if shot is not None and not foreground and dialog is None:
        status += " · 后台记录"
      if automation is not None and not match_started:
        if shot is None or not (raw and raw.setting_up):
          status = "QQ 房间协同"
        detail = formation_status if formation is not None else automation_status
      evaluation, outcome = "", None
      if show_evaluation and match_started and (not tracker.spectating or spectator_model):
        side = "南方阵营" if tracker.spectating else "我方"
        evaluation, outcome = position_evaluation.view(position_key, step=tracker.ply, side=side)
      if board_preview is not None:
        overlay.draw(
          shot.bounds, state=state, evaluation=evaluation, outcome=outcome, **board_preview
        )
      else:
        bounds = shot.bounds if shot is not None else client_bounds(hwnd) if hwnd else None
        overlay.standby(
          bounds,
          status=status,
          lines=(detail,) if detail else (),
          state=state,
          evaluation=evaluation,
          outcome=outcome,
        )
      if controls is not None:
        controls.update(
          mode=mode,
          auto=auto if automation is None else automation.running and not automation.dry_run,
          can_toggle=(
            not spectate and not tracker.spectating and click_permitted is not False
            if automation is None
            else not automation.dry_run
          ),
          connected=bool(hwnd),
          status=status,
          detail=detail,
          evaluation=evaluation,
          outcome=outcome,
          can_form=(
            automation is None
            and formation_available
            and (editable or raw is None and visible_dialog is None)
          ),
          forming=formation is not None or formation_requested_until is not None,
        )
      time.sleep(max(0.0, args.interval - (time.monotonic() - start)))
  finally:
    if automation is not None:
      automation.set_running(False)
    if live_search is not None:
      live_search.close()
    if position_evaluation is not None:
      position_evaluation.close()
    if window_capture is not None:
      window_capture.close()
    overlay.close()
  return 0


def main():
  for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
      stream.reconfigure(encoding="utf-8")
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="行棋权重路径")
  parser.add_argument("--device", default="auto", help="auto、cpu 或 cuda 等 PyTorch 设备")
  parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32", help="模型推理精度")
  parser.add_argument("--search", action="store_true", help="用 CUDA 网络评估搜索分支并选排序第一")
  parser.add_argument("--cuda-search-library", type=Path, help="CUDA 搜索模拟裁判的共享库")
  parser.add_argument("--title", help="可选的对局窗口标题片段")
  parser.add_argument("--auto", action="store_true", help="启动即开启自动走棋，F8 可暂停")
  parser.add_argument("--panel", action="store_true", help="打开桌面控制面板")
  parser.add_argument("--automation-config", type=Path, help="双席房间协同的 QQ 号配置 JSON")
  parser.add_argument(
    "--automation-dry-run", action="store_true", help="只读核对房间和桌号，不发送点击"
  )
  parser.add_argument("--spectate", action="store_true", help="在旁观窗口只读取公开盘面和显示叠层")
  parser.add_argument(
    "--spectator-model", action="store_true", help="只读旁观预览，轮到棋种完整可见的南方时显示推理"
  )
  parser.add_argument(
    "--require-opening",
    action="store_true",
    help=f"实战自动走棋从完整开局或前 {EARLY_OPENING_LIMIT} 手以内的可核对盘面接入",
  )
  parser.add_argument("--clockwise", action="store_true", help="顺时针轮转，默认 QQ 逆时针")
  parser.add_argument(
    "--layout", type=Path, help="可选，已部署的己方 JQL、JSON 或 train/holdout ZIP"
  )
  parser.add_argument("--layout-index", type=int, default=0, help="JSON 布局序号，从 0 开始")
  parser.add_argument("--split", choices=("train", "holdout"), default="holdout")
  parser.add_argument(
    "--training-layouts",
    type=Path,
    default=DEFAULT_TRAINING_LAYOUTS,
    help="控制面板换阵型使用的训练 JSON、ZIP 或 JQL 训练目录",
  )
  parser.add_argument("--top", type=int, choices=range(1, 5), default=3, help="显示的候选数")
  parser.add_argument("--interval", type=float, default=0.11, help="轮询间隔（秒）")
  parser.add_argument("--log", type=Path, help="保存已确认的 OBS，实时模式另存连续画面识别记录")
  parser.add_argument("--debug-screenshots", type=Path, help="实时识别故障截图的保存目录")
  modes = parser.add_mutually_exclusive_group()
  modes.add_argument("--screenshots", nargs="+", type=Path, help="按给定顺序离线识别截图")
  modes.add_argument(
    "--lobby-screenshots", nargs="+", type=Path, help="离线核对 QQ 房间、空位及资料卡截图"
  )
  modes.add_argument("--list-windows", action="store_true", help="列出可见窗口的标题")
  args = parser.parse_args()
  args.spectate = args.spectate or args.spectator_model
  if not 0.03 <= args.interval <= 0.35 or args.layout_index < 0:
    parser.error("轮询间隔必须为 0.03–0.35 秒，布局序号不能为负数")
  if args.panel and (args.screenshots or args.lobby_screenshots or args.list_windows):
    parser.error("控制面板用于实时对局")
  if args.automation_dry_run and args.automation_config is None:
    parser.error("只读预检需要 --automation-config")
  if args.automation_config is not None:
    from .automation_runtime import read_config

    if (
      args.spectate or args.screenshots or args.lobby_screenshots or args.list_windows or args.auto
    ):
      parser.error("房间协同是独立的实时模式，请省略 --auto 和旁观或离线选项")
    try:
      args.automation_config = read_config(args.automation_config)
      if not args.automation_dry_run:
        if len(set(load_training_layouts(args.training_layouts))) < 2:
          raise ValueError("协同需要至少两套不同的训练阵型")
    except (OSError, ValueError, KeyError, IndexError) as error:
      parser.error(f"无法启用房间协同 · {error}")
    args.panel = args.require_opening = True
  if args.cuda_search_library is not None:
    if not args.cuda_search_library.is_file():
      parser.error("CUDA 搜索模拟裁判库不存在")
    args.search = True
  try:
    if args.lobby_screenshots:
      from .lobby_diagnostics import run_screenshots as run_lobby_screenshots

      return run_lobby_screenshots(args.lobby_screenshots)
    if not args.screenshots:
      from .windows import enable_dpi_awareness, windows

      enable_dpi_awareness()
      if args.list_windows:
        for window in windows():
          print(f"{window.hwnd:#x}  {window.title}  [{window.class_name}]")
        return 0
    layout = (
      None
      if args.spectate and not args.panel
      else read_layout(args.layout, args.layout_index, args.split)
    )
    inference = (
      None
      if args.spectate and not (args.spectator_model or args.panel)
      else Inference(
        args.weights,
        device=args.device,
        search=args.search,
        cuda_search_library=args.cuda_search_library,
        precision=args.precision,
      )
    )
    tracker = Tracker(
      inference.history_length if inference else 64,
      1 if args.clockwise else -1,
      layout=layout,
      spectating=args.spectate,
      strict_history=not args.screenshots,
      search=args.search,
    )
    vision = Vision(BOARD)
    with args.log.open("a", encoding="utf-8") if args.log else nullcontext() as journal:
      if args.screenshots:
        return run_screenshots(
          args.screenshots,
          vision,
          tracker,
          inference,
          args.top,
          journal,
          spectate=args.spectate,
          spectator_model=args.spectator_model,
        )
      from .screenshot_journal import ScreenshotJournal

      debug_root = args.debug_screenshots or (
        args.log.with_suffix(".debug") if args.log else Path("artifacts") / "qq-obs-debug"
      )
      with closing(ScreenshotJournal(debug_root)) as screenshots:
        if args.log is None:
          return live(args, vision, tracker, inference, journal, screenshot_journal=screenshots)
        from .frame_journal import FrameJournal

        with args.log.with_suffix(".frames.jsonl").open("a", encoding="utf-8") as frames:
          return live(
            args,
            vision,
            tracker,
            inference,
            journal,
            frame_journal=FrameJournal(frames),
            screenshot_journal=screenshots,
          )
  except (OSError, ValueError, KeyError, IndexError, RuntimeError) as error:
    parser.exit(1, f"{parser.prog}: {error}\n")
  except KeyboardInterrupt:
    return 0


if __name__ == "__main__":
  raise SystemExit(main())
