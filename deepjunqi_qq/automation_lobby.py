"""Read the logged-in QQ lobby through Windows UI Automation."""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path

from . import windows as win
from .automation import Action, AutomationConfig, Blocker, Decision, Observation, Phase, Table

_ACCOUNT_NUMBER = r"([1-9][0-9]{4,11})"
_ACCOUNT = re.compile(rf"QQ(?:号码|号|账号)[：:\s]+{_ACCOUNT_NUMBER}", re.IGNORECASE)
_OWN_ACCOUNT = re.compile(
  rf"(?:当前|本机|我的|已登录)\s*QQ(?:号码|号|账号)[：:\s]+{_ACCOUNT_NUMBER}", re.IGNORECASE
)
_TABLE_NAME = re.compile(r"(?:第\s*)?([0-9]+)\s*(?:号)?\s*(?:棋桌|桌)")
_DIRECTIONS = "北东南西"
_SEAT_NAME = re.compile(
  r"(?:(北|东|南|西)(?:方|侧)?(?:座位|座|席位)|(?:座位|席位)\s*([0-9]+))"
  r"(?:\s*[：:]\s*(.*))?"
)
_ACTIONS = frozenset({"Button", "TreeItem", "ListItem", "TabItem", "Hyperlink", "Custom"})
_CONTAINERS = frozenset({"Group", "Pane", "ListItem", "DataItem", "Custom"})
_EMPTY = frozenset({"空座", "空位", "无人", "未入座"})
_WAITING = frozenset({"等待开始", "等待玩家", "未开始", "空闲"})
_PLAYING = frozenset({"游戏中", "对局中", "进行中"})
_HIGH_SCORE_ROOM = re.compile(r"(高分房间[1-9][0-9]*)(?:\([0-9]+\))?")
_HIGH_SCORE_SECTION = "高分专区(50分以上)"
_HIGH_SCORE_CATEGORY = re.compile(r"高分专区\(50分以上\)(?:\([0-9]+\))?")
_GENERIC_ROOM = re.compile(r"房间[1-9][0-9]*")
_CARD_IDENTITY = re.compile(rf"([^\[\]\r\n]+?)\s*\[\s*{_ACCOUNT_NUMBER}\s*\]")
_CARD_NUMBER = re.compile(rf"\[\s*{_ACCOUNT_NUMBER}\s*\]")
_CARD_LOCATIONS = (
  re.compile(r"正在第\s*([0-9]+)\s*桌游戏\s*\(\s*旁观第\s*([0-9]+)\s*桌\s*\)"),
  re.compile(r"正在第\s*([0-9]+)\s*桌等待\s*\(\s*加入第\s*([0-9]+)\s*桌游戏\s*\)"),
)
_TABLE_IDLE_MESSAGE = "对不起，由于本桌长时间未开始游戏，您已自动退出。"
_SERVER_DISCONNECTED_MESSAGE = "对不起，服务器已断开，请检查您的网络状况。"
_BLOCKERS = (
  (
    "VM_WARNING",
    (
      "不支持在虚拟机",
      "不能在虚拟机",
      "当前设备为虚拟机",
      "检测到虚拟机",
      "Game cannot run in virtual machines. Please change your game device and try again",
    ),
  ),
  ("RECONNECT", ("重新连接", "网络连接中断", "连接已断开", "与服务器的连接已断开")),
  (
    "KICKED",
    ("已被踢出", "您被移出房间", "您已离开房间", "被请出房间", "被系统请出棋桌"),
  ),
  ("FULL", ("房间已满", "房间人数已满", "桌子已满", "棋桌已满", "座位已被占用")),
  (
    "TIMEOUT",
    ("连接超时", "请求超时", "长时间未操作", "由于长时间没有操作", "由于您长时间未有进入对局"),
  ),
)


@dataclass(frozen=True)
class LobbyProfile:
  """Optional exact AutomationIds from a verified QQ client UIA inspection."""

  own_account_id: str = ""
  seat_account_id: str = ""
  current_game_id: str = ""
  current_room_id: str = ""
  breadcrumb_id: str = ""

  @property
  def value_ids(self) -> tuple[str, ...]:
    return tuple(x for x in (self.own_account_id, self.seat_account_id) if x)


@dataclass(frozen=True)
class LobbyElement:
  key: str
  parent: str | None
  role: str
  name: str
  automation_id: str = ""
  value: str = ""
  rect: tuple[float, float, float, float] | None = None
  visible: bool = True
  enabled: bool = True
  labeled_by: str = ""


@dataclass(frozen=True)
class LobbyTree:
  hwnd: int
  pid: int
  bounds: win.Bounds
  elements: tuple[LobbyElement, ...]
  modal: tuple[LobbyElement, ...] = ()
  modal_open: bool = False
  click_point: tuple[int, int] | None = None
  modal_hwnd: int | None = None
  modal_bounds: win.Bounds | None = None

  @property
  def input_window(self) -> tuple[int, win.Bounds | None]:
    return (self.modal_hwnd, self.modal_bounds) if self.modal_hwnd else (self.hwnd, self.bounds)


@dataclass(frozen=True)
class TablePairEvidence:
  """Positive observation of both configured accounts at opposite seats in the exact room."""

  hwnd: int
  pid: int
  room_name: str
  table_id: str
  own_seat: int
  peer_seat: int
  observed_at: float


@dataclass(frozen=True)
class _Target:
  action: Action
  element: LobbyElement
  table_id: str | None = None
  seat: int | None = None
  bootstrap: bool = False


@dataclass(frozen=True)
class LobbySnapshot:
  observation: Observation
  detail: str
  pair: TablePairEvidence | None = None
  tree: LobbyTree | None = None
  targets: tuple[_Target, ...] = ()

  @property
  def hwnd(self) -> int | None:
    return self.tree.hwnd if self.tree else None

  @property
  def diagnostics(self) -> dict[str, int | bool | str]:
    """Console-safe diagnostics. No labels, peer identifiers or account values."""
    tree = self.tree
    tables = self.observation.tables
    return {
      "phase": self.observation.phase.value,
      "reason": self.detail,
      "controls": len(tree.elements) if tree else 0,
      "modal_controls": len(tree.modal) if tree else 0,
      "tables": len(tables),
      "known_seats": sum(seat is not None for table in tables for seat in table.seats),
      "account_present": self.observation.own_id is not None,
      "paired": self.pair is not None,
      "actions": len(self.targets),
    }


def _one(items):
  values = tuple(items)
  return values[0] if len(values) == 1 else None


def _descendants(nodes, parent):
  stack = [parent.key]
  while stack:
    for node in nodes.get(stack.pop(), ()):
      yield node
      stack.append(node.key)


def _account(element, field_id, label=_ACCOUNT):
  exact = label.fullmatch(element.name.strip())
  if exact:
    return int(exact[1])
  if field_id and element.automation_id == field_id:
    number = re.fullmatch(_ACCOUNT_NUMBER, (element.value or element.name).strip())
    if number:
      return int(number[1])
  return None


def _room_key(label):
  label = "".join(unicodedata.normalize("NFKC", label).split())
  if match := _HIGH_SCORE_ROOM.fullmatch(label):
    return match[1]
  return re.sub(r"(?<=[0-9])号房间$", "", label)


def _section_key(label):
  key = _room_key(label)
  return _HIGH_SCORE_SECTION if _HIGH_SCORE_CATEGORY.fullmatch(key) else key


def _room_path(label, game):
  parts = tuple(part.strip() for part in unicodedata.normalize("NFKC", label).split(">"))
  if len(parts) > 1 and parts[0] == game:
    parts = parts[1:]
  if not all(parts):
    return None
  sections = tuple(_section_key(part) for part in parts[:-1])
  leaf = re.sub(r"^-\s+", "", parts[-1]) if sections else parts[-1]
  return sections, _room_key(leaf)


def _room_button(elements, selected):
  sections, room_key = selected
  if not sections and _HIGH_SCORE_ROOM.fullmatch(room_key):
    sections = (_HIGH_SCORE_SECTION,)
  if not sections:
    if _GENERIC_ROOM.fullmatch(room_key):
      return None
    return _one(
      node
      for node in elements
      if node.enabled and node.role in _ACTIONS and _room_key(node.name) == room_key
    )
  children = {}
  for node in elements:
    children.setdefault(node.parent, []).append(node)
  scope = elements
  for section in sections:
    category = _one(
      node
      for node in scope
      if node.role in _CONTAINERS | {"TreeItem"} and _section_key(node.name) == section
    )
    if category is None:
      return None
    scope = tuple(_descendants(children, category))
  target = _one(
    node
    for node in scope
    if node.role in _ACTIONS and _room_key(re.sub(r"^\s*-\s+", "", node.name)) == room_key
  )
  return target if target and target.enabled else None


def _context(elements, prefix, automation_id, normalize=lambda label: label):
  values = set()
  for element in elements:
    label = element.name.strip()
    match = re.fullmatch(rf"{prefix}\s*[：:]\s*(\S.*?)", label)
    if match or automation_id and element.automation_id == automation_id and label:
      value = normalize(match[1] if match else label)
      if value is not None:
        values.add(value)
  return (next(iter(values)) if len(values) == 1 else None), len(values) > 1


def _breadcrumb(elements, game, profile):
  paths = set()
  by_key = {node.key: node for node in elements}
  for node in elements:
    if node.role not in {"Text", "StatusBar", "Group", "Pane", "Custom"}:
      continue
    parent = by_key.get(node.parent)
    verified_id = profile.breadcrumb_id and node.automation_id == profile.breadcrumb_id
    if (
      not verified_id
      and node.role != "StatusBar"
      and parent
      and parent.role not in {"Window", "ToolBar"}
    ):
      continue
    label = unicodedata.normalize("NFKC", node.name).strip()
    if label.split(">", 1)[0].strip() == game and label.count(">") >= 2:
      if path := _room_path(label, game):
        paths.add(path)
  return (next(iter(paths)) if len(paths) == 1 else None), len(paths) > 1


def _same_room(observed, expected):
  actual_sections, actual_leaf = observed
  sections, leaf = expected
  if actual_leaf != leaf:
    return False
  if sections:
    return actual_sections == sections
  if _GENERIC_ROOM.fullmatch(leaf):
    return False
  if _HIGH_SCORE_ROOM.fullmatch(leaf) and actual_sections:
    return actual_sections == (_HIGH_SCORE_SECTION,)
  return True


def _seats(seats):
  """Require a distinct seat in each cardinal direction around the layout center."""
  if len(seats) != 4 or any(node.rect is None for node, _ in seats):
    return ()
  centers = [((r[0] + r[2]) / 2, (r[1] + r[3]) / 2) for r in (n.rect for n, _ in seats)]
  width = max(x for x, _ in centers) - min(x for x, _ in centers)
  height = max(y for _, y in centers) - min(y for _, y in centers)
  if width < 8 or height < 8:
    return ()
  cx = sum(x for x, _ in centers) / 4
  cy = sum(y for _, y in centers) / 4
  by_direction = {}
  for (node, match), (x, y) in zip(seats, centers, strict=True):
    dx, dy = (x - cx) / width, (y - cy) / height
    if max(abs(dx), abs(dy)) < 0.22 or min(abs(dx), abs(dy)) > max(abs(dx), abs(dy)) / 2:
      return ()
    direction = (1 if dx > 0 else 3) if abs(dx) > abs(dy) else (2 if dy > 0 else 0)
    if direction in by_direction or match[1] and match[1] != _DIRECTIONS[direction]:
      return ()
    by_direction[direction] = node, match[3]
  return tuple(by_direction[direction] for direction in range(4))


def _card_accounts(card, children, nickname, table_id):
  fields = tuple(
    unicodedata.normalize("NFKC", field.name).strip()
    for field in children.get(card.key, ())
    if field.role in {"Text", "Hyperlink", "Custom"}
  )
  location = _one(
    match for field in fields for pattern in _CARD_LOCATIONS if (match := pattern.fullmatch(field))
  )
  if location is None or any(str(int(number)) != table_id for number in location.groups()):
    return set()
  named = {
    int(match[2])
    for field in fields
    if (match := _CARD_IDENTITY.fullmatch(field)) and match[1].strip() == nickname
  }
  if fields.count(nickname) == 1:
    named.update(int(match[1]) for field in fields if (match := _CARD_NUMBER.fullmatch(field)))
  return named


def _tables(elements, children, profile):
  linked_cards = {}
  for element in elements:
    if element.role in _CONTAINERS and element.labeled_by:
      linked_cards.setdefault(element.labeled_by, []).append(element)
  tables = []
  for group in elements:
    table = _TABLE_NAME.fullmatch(group.name.strip()) if group.role in _CONTAINERS else None
    if not table:
      continue
    table_id = str(int(table[1]))
    descendants = tuple(_descendants(children, group))
    candidates = []
    for node in descendants:
      match = _SEAT_NAME.fullmatch(node.name.strip())
      if match and node.role in _ACTIONS | _CONTAINERS:
        candidates.append((node, match))
    seats = _seats(candidates)
    if not seats:
      continue
    statuses = {node.name.strip() for node in descendants if node.role in {"Text", "StatusBar"}}
    active = bool(statuses & _PLAYING) or not statuses & _WAITING
    occupants = []
    empty_buttons = []
    for node, suffix in seats:
      subtree = (node, *_descendants(children, node))
      ids = {number for child in subtree if (number := _account(child, profile.seat_account_id))}
      if suffix and (match := _ACCOUNT.fullmatch(suffix)):
        ids.add(int(match[1]))
      nickname = suffix or _one(
        child.name.strip() for child in children.get(node.key, ()) if child.role == "Text"
      )
      if nickname and nickname not in _EMPTY:
        nickname = unicodedata.normalize("NFKC", nickname).strip()
        cards = (*subtree, *linked_cards.get(node.key, ()))
        for card in cards:
          if card.role in _CONTAINERS:
            ids.update(_card_accounts(card, children, nickname, table_id))
      empty = suffix in _EMPTY or (
        suffix is None and any(child.name.strip() in _EMPTY for child in subtree)
      )
      occupants.append(
        next(iter(ids)) if len(ids) == 1 and not empty else 0 if empty and not ids else None
      )
      buttons = [child for child in subtree if child.enabled and child.role in _ACTIONS]
      labeled = [child for child in buttons if child.name.strip() in _EMPTY | {"坐下"}]
      root_button = node if node.enabled and node.role in _ACTIONS else None
      empty_buttons.append(_one(labeled) if labeled else root_button)
    tables.append((Table(table_id, tuple(occupants), active=active), tuple(empty_buttons)))
  ids = [table.id for table, _ in tables]
  return tuple((table, buttons) for table, buttons in tables if ids.count(table.id) == 1)


def _modal_body(tree, message):
  return tree.modal_open and any(
    node.visible and node.role == "Text" and "".join(node.name.split()) == message
    for node in tree.modal
  )


def _blocker(tree):
  if _modal_body(tree, _TABLE_IDLE_MESSAGE):
    return Blocker.TIMEOUT, _TABLE_IDLE_MESSAGE
  if _modal_body(tree, _SERVER_DISCONNECTED_MESSAGE):
    return Blocker.RECONNECT, _SERVER_DISCONNECTED_MESSAGE
  texts = [node.name.strip() for node in tree.modal if node.visible]
  texts += [
    node.name.strip()
    for node in tree.elements
    if node.visible
    and node.role == "Alert"
    and node.name.strip().casefold().rstrip(".") != "page failed to load"
  ]
  for label, markers in _BLOCKERS:
    if any(marker in text for marker in markers for text in texts):
      return getattr(Blocker, label, Blocker.OCCLUDED), next(
        marker for marker in markers if any(marker in text for text in texts)
      )
  if tree.modal_open or texts:
    return Blocker.OCCLUDED, "QQ 大厅弹窗内容未确认"
  return None, ""


def _return_button(tree, blocker):
  if not tree.modal_open or blocker is Blocker.OCCLUDED:
    return None
  buttons = tuple(node for node in tree.modal if node.visible and node.role == "Button")
  if blocker is Blocker.TIMEOUT and _modal_body(tree, _TABLE_IDLE_MESSAGE):
    acknowledgment = _one(node for node in buttons if node.name.strip() == "我知道了")
    others = tuple(node.name.strip() for node in buttons if node.enabled and node != acknowledgment)
    if acknowledgment and acknowledgment.enabled and others in ((), ("开通蓝钻",)):
      return acknowledgment
    return None
  if blocker is Blocker.RECONNECT and _modal_body(tree, _SERVER_DISCONNECTED_MESSAGE):
    enabled = tuple(node for node in buttons if node.enabled)
    if len(enabled) == 2 and {node.name.strip() for node in enabled} == {"重回游戏", "退出"}:
      return next(node for node in enabled if node.name.strip() == "重回游戏")
    return None
  button = _one(node for node in buttons if node.enabled)
  if button is None:
    return None
  label = button.name.strip()
  dismiss = {"确定", "关闭", "我知道了"}
  if blocker is Blocker.VM_WARNING:
    dismiss |= {"OK", "Close"}
  allowed = dismiss if blocker is Blocker.VM_WARNING else dismiss | {"返回大厅", "返回房间"}
  if blocker is Blocker.RECONNECT:
    allowed = allowed | {"重新连接"}
  return button if label in allowed else None


class LobbyAdapter:
  """Translate lobby observations and freshly verify decisions before a guarded click."""

  def __init__(
    self, config: AutomationConfig, backend=None, *, profile: LobbyProfile | None = None
  ):
    self.config = config
    self.profile = profile or LobbyProfile()
    self.backend = backend if backend is not None else _WindowsLobby(self.profile)

  def observe(self) -> LobbySnapshot:
    return self._snapshot(self.backend.read())

  def _snapshot(self, tree: LobbyTree | None) -> LobbySnapshot:
    if tree is None:
      return LobbySnapshot(Observation(Phase.UNKNOWN), "等待已登录的 QQ 游戏大厅")
    config = self.config
    elements = tuple(node for node in tree.elements if node.visible)
    ids = {
      n for node in elements if (n := _account(node, self.profile.own_account_id, _OWN_ACCOUNT))
    }
    own = next(iter(ids)) if len(ids) == 1 else None
    blocker, detail = _blocker(tree)
    if blocker is not None:
      button = _return_button(tree, blocker) if own == config.own_id else None
      return LobbySnapshot(
        Observation(
          Phase.UNKNOWN, own_id=own, blocker=blocker, return_available=button is not None
        ),
        detail,
        tree=tree,
        targets=(_Target(Action.RETURN_ROOM, button),) if button else (),
      )
    if own != config.own_id:
      return LobbySnapshot(
        Observation(Phase.UNKNOWN, own_id=own), "大厅未确认本机 QQ 号", tree=tree
      )

    buttons = tuple(node for node in elements if node.enabled and node.role in _ACTIONS)
    game_button = _one(node for node in buttons if node.name.strip() == config.game_name)
    expected = _room_path(config.room_name, config.game_name)
    if expected is None:
      return LobbySnapshot(Observation(Phase.UNKNOWN, own_id=own), "房间配置缺少名称", tree=tree)
    room_button = _room_button(elements, expected)
    game, game_conflict = _context(elements, "当前游戏", self.profile.current_game_id)
    explicit_room, room_conflict = _context(
      elements,
      "当前房间",
      self.profile.current_room_id,
      lambda label: _room_path(label, config.game_name),
    )
    breadcrumb, breadcrumb_conflict = _breadcrumb(elements, config.game_name, self.profile)
    if (
      breadcrumb
      and explicit_room
      and (
        explicit_room[1] != breadcrumb[1] or explicit_room[0] and explicit_room[0] != breadcrumb[0]
      )
    ):
      room_conflict = True
    if breadcrumb and game not in (None, config.game_name):
      game_conflict = True
    if game_conflict or room_conflict or breadcrumb_conflict:
      return LobbySnapshot(
        Observation(Phase.UNKNOWN, own_id=own), "大厅报告了多个游戏或房间", tree=tree
      )
    if breadcrumb:
      game = config.game_name
    current = breadcrumb or explicit_room
    room = None
    if current:
      verified = _same_room(current, expected)
      room = config.room_name if verified else " > ".join((*current[0], current[1]))
      if not verified and room == config.room_name:
        return LobbySnapshot(
          Observation(Phase.UNKNOWN, own_id=own), "房间名称缺少可核实的专区", tree=tree
        )
    phase = Phase.HALL
    games = (config.game_name,) if game_button else ()
    rooms = ()
    targets = []
    known_tables = ()
    tables_complete = False
    return_available = False
    table_id = None
    pair = None
    detail = "等待四国军棋入口"
    return_to_game = _one(
      node
      for node in buttons
      if node.role == "Button" and node.name.strip() in {"离开房间", "退出房间"}
    )
    if game is None and room is None and game_button:
      targets.append(_Target(Action.OPEN_GAME, game_button))
    if game == config.game_name and room != config.room_name:
      phase, detail = Phase.GAME, "等待指定房间入口"
      if room_button and room is None:
        rooms = (config.room_name,)
        targets.append(_Target(Action.JOIN_ROOM, room_button))
    if game == config.game_name and room is not None:
      children = {}
      for node in elements:
        children.setdefault(node.parent, []).append(node)
      table_controls = _tables(elements, children, self.profile)
      known_tables = tuple(table for table, _ in table_controls)
      # 离开房间是明确的本地控件，不能用离桌、退出大厅或弹窗按钮代替。
      if known_tables and all(None not in t.seats and own not in t.seats for t in known_tables):
        if return_to_game:
          targets.append(_Target(Action.LEAVE_ROOM, return_to_game))
    if game == config.game_name and room == config.room_name:
      phase, detail = Phase.ROOM, "等待读取明确的牌桌席位和对方 QQ 号"
      if not known_tables:
        detail = "房间没有提供可核实的牌桌编号与四席位置"
      totals = {
        int(match[1])
        for node in elements
        if node.role in {"Text", "StatusBar"}
        and (match := re.fullmatch(r"棋桌总数\s*[：:]\s*([0-9]+)", node.name.strip()))
      }
      tables_complete = bool(known_tables) and totals == {len(known_tables)}
      peer = config.peer_id
      peer_seats = sum(t.seats.count(peer) for t in known_tables)
      own_table = _one(table for table in known_tables if own in table.seats)
      if own_table and own_table.seats.count(own) == 1:
        phase, table_id = Phase.TABLE, own_table.id
        seat = own_table.seats.index(own)
        if peer_seats == 1 and own_table.seats[(seat + 2) % 4] == peer:
          pair = TablePairEvidence(
            tree.hwnd, tree.pid, room, table_id, seat, (seat + 2) % 4, time.monotonic()
          )
          detail = "已核对同桌两个 QQ 号和对座"
        leave = _one(node for node in buttons if node.name.strip() in {"离开棋桌", "退出座位"})
        if leave and not own_table.active:
          return_available = True
          targets.append(_Target(Action.LEAVE_TABLE, leave, table_id))
      elif not any(own in table.seats for table in known_tables):
        bootstrap = (
          config.bootstrap
          and own < peer
          and tables_complete
          and peer_seats == 0
          and all(None not in t.seats for t in known_tables)
        )
        for table, seat_buttons in table_controls:
          if table.active:
            continue
          empty_bootstrap = bootstrap and table.seats == (0, 0, 0, 0)
          if peer_seats == 1 and peer in table.seats:
            seat = (table.seats.index(peer) + 2) % 4
          elif empty_bootstrap:
            seat = int(table.id) % 2 if table.id.isascii() and table.id.isdecimal() else 0
          else:
            continue
          if table.seats[seat] == 0 and (button := seat_buttons[seat]):
            targets.append(_Target(Action.SIT, button, table.id, seat, bootstrap=empty_bootstrap))

    observation = Observation(
      phase,
      own_id=own,
      game_name=game,
      room_name=room,
      games=games,
      rooms=rooms,
      tables=known_tables,
      tables_complete=tables_complete,
      table_id=table_id,
      return_available=return_available,
    )
    return LobbySnapshot(observation, detail, pair, tree, tuple(targets))

  def apply(
    self, previous: LobbySnapshot, decision: Decision, *, permitted=None, activate=False
  ) -> bool:
    """Only submit the same decision if independent fresh UIA evidence still supports it."""
    if previous.tree is None or decision.action is None:
      return False

    def matching(snapshot):
      return _one(
        target
        for target in snapshot.targets
        if (target.action, target.table_id, target.seat)
        == (decision.action, decision.table_id, decision.seat)
      )

    def context(snapshot):
      state = snapshot.observation
      return (
        state.phase,
        state.own_id,
        state.game_name,
        state.room_name,
        state.table_id,
        state.blocker,
      )

    def revalidate(old):
      fresh = self._snapshot(self.backend.read(old.element))
      if fresh.tree is None or context(fresh) != context(previous):
        return None
      if old.action is Action.RETURN_ROOM and fresh.detail != previous.detail:
        return None
      if (fresh.tree.hwnd, fresh.tree.pid, fresh.tree.input_window) != (
        previous.tree.hwnd,
        previous.tree.pid,
        previous.tree.input_window,
      ):
        return None
      new = matching(fresh)
      if (
        new
        and old.action is Action.JOIN_ROOM
        and _HIGH_SCORE_ROOM.fullmatch(_room_key(re.sub(r"^\s*-\s+", "", old.element.name)))
      ):
        # Online headcounts may change while the same room control stays in place.
        new = replace(new, element=replace(new.element, name=old.element.name))
      return fresh if new == old else None

    old = matching(previous)
    if old is None:
      return False
    if permitted is not None and not permitted():
      return False
    fresh = revalidate(old)
    if fresh is None:
      return False
    if activate and not self.backend.foreground(fresh.tree):
      if not self.backend.activate(fresh.tree, permitted):
        return False
      fresh = revalidate(old)
      if fresh is None:
        return False
    return self.backend.click(fresh.tree, old.element, permitted)


# Read-only UI Automation runs outside the capture loop with a fixed timeout. The
# actual click still follows the existing foreground, bounds and hit-test guards.
_UIA_QUERY = r"""
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Console]::InputEncoding = [Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName UIAutomationClient,UIAutomationTypes,WindowsBase
$request = [Console]::In.ReadToEnd() | ConvertFrom-Json
$targetPid = [int]$request.pid
if ((Get-Process -Id $targetPid).ProcessName -ine 'QQGame') { exit 2 }
$root = [Windows.Automation.AutomationElement]::FromHandle([IntPtr][long]$request.hwnd)
if ($root.Current.ProcessId -ne $targetPid) { exit 2 }
$walker = [Windows.Automation.TreeWalker]::ControlViewWalker
$rows = [Collections.Generic.List[object]]::new()
$targets = [Collections.Generic.List[object]]::new()
function MatchName([string]$name) {
  if (!$request.roomKey) { return $name -ceq $request.name }
  $key = $name.Normalize([Text.NormalizationForm]::FormKC) -replace '\s', ''
  return $key -match '^(高分房间[1-9][0-9]*)(?:\([0-9]+\))?$' -and $Matches[1] -ceq $request.roomKey
}
function Walk($element, $parent, [int]$depth) {
  if ($depth -gt 35 -or $rows.Count -ge 1800) { throw 'QQ lobby tree exceeded the limit.' }
  $current = $element.Current
  if ($current.ProcessId -ne $targetPid) { return }
  $key = $element.GetRuntimeId() -join ':'
  if (!$key) { throw 'QQ lobby control identity unavailable.' }
  $name = [string]$current.Name
  $aid = [string]$current.AutomationId
  $role = $current.ControlType.ProgrammaticName.Split('.')[-1]
  $rect = $current.BoundingRectangle
  $offscreen = $current.IsOffscreen
  $enabled = $current.IsEnabled
  $labeledBy = ''
  if ($role -in @('Group', 'Pane', 'ListItem', 'DataItem', 'Custom')) {
    $label = $current.LabeledBy
    if ($label -and $label.Current.ProcessId -eq $targetPid) { $labeledBy = $label.GetRuntimeId() -join ':' }
  }
  $value = ''
  if (!$current.IsPassword -and $aid -and $request.valueIds -ccontains $aid) {
    $pattern = $null
    if ($element.TryGetCurrentPattern([Windows.Automation.ValuePattern]::Pattern, [ref]$pattern)) {
      $value = [string]$pattern.Current.Value
      if ($value -notmatch '^[1-9][0-9]{4,11}$') { $value = '' }
    }
  }
  $box = $null
  if (!$rect.IsEmpty -and $rect.Width -gt 0 -and $rect.Height -gt 0) {
    $box = @($rect.Left, $rect.Top, $rect.Right, $rect.Bottom)
  }
  if ($request.key -and $key -ceq $request.key -and (MatchName $name) -and
      $aid -ceq $request.aid -and $role -ceq $request.role -and !$offscreen -and $enabled) {
    $targets.Add($element)
  }
  $rows.Add(@{key=$key; parent=$parent; role=$role; name=$name; aid=$aid; value=$value;
    rect=$box; visible=!$offscreen; enabled=$enabled; labeledBy=$labeledBy})
  for ($child = $walker.GetFirstChild($element); $child; $child = $walker.GetNextSibling($child)) {
    Walk $child $key ($depth + 1)
  }
}
Walk $root $null 0
$click = $null
if ($targets.Count -eq 1) {
  $current = $targets[0].Current
  $point = [Windows.Point]::new()
  if ($current.IsEnabled -and !$current.IsOffscreen -and (MatchName $current.Name) -and
      $current.AutomationId -ceq $request.aid -and $targets[0].TryGetClickablePoint([ref]$point)) {
    $click = @([int][Math]::Round($point.X), [int][Math]::Round($point.Y))
  }
}
ConvertTo-Json -InputObject @{rows=$rows.ToArray(); point=$click} -Depth 5 -Compress
"""
_ENCODED_UIA = base64.b64encode(_UIA_QUERY.encode("utf-16-le")).decode("ascii")


def _query(hwnd, pid, profile, element=None):
  args = {"hwnd": hwnd, "pid": pid, "valueIds": profile.value_ids}
  if element:
    args.update(key=element.key, name=element.name, aid=element.automation_id, role=element.role)
    room_key = _room_key(element.name)
    if _HIGH_SCORE_ROOM.fullmatch(room_key):
      args["roomKey"] = room_key
  executable = Path(os.environ.get("SystemRoot", r"C:\Windows")) / (
    "System32/WindowsPowerShell/v1.0/powershell.exe"
  )
  try:
    proc = subprocess.run(
      [str(executable), "-NoProfile", "-NonInteractive", "-Mta", "-EncodedCommand", _ENCODED_UIA],
      input=json.dumps(args).encode("utf-8"),
      capture_output=True,
      check=True,
      timeout=3,
      creationflags=subprocess.CREATE_NO_WINDOW,
    )
    return json.loads(proc.stdout)
  except (OSError, subprocess.SubprocessError, ValueError):
    return None


def _elements(data):
  if not data:
    return ()
  try:
    return tuple(
      LobbyElement(
        row["key"],
        row["parent"],
        row["role"],
        row["name"],
        row["aid"],
        row["value"],
        tuple(row["rect"]) if row["rect"] else None,
        row["visible"],
        row["enabled"],
        row.get("labeledBy", ""),
      )
      for row in data["rows"]
    )
  except (KeyError, TypeError):
    return ()


def _lobby_root(windows):
  usable = tuple(
    (window, bounds) for window in windows if (bounds := win.client_bounds(window.hwnd)) is not None
  )
  game_windows = tuple(
    pair
    for pair in usable
    if pair[0].title.strip() == "四国军棋" and not tuple(win._same_process_owners(pair[0].hwnd))
  )
  if game_windows:
    return _one(game_windows)
  return _one(
    pair
    for pair in usable
    if pair[0].title.strip().startswith("QQ游戏")
    and not tuple(win._same_process_owners(pair[0].hwnd))
  )


class _WindowsLobby:
  def __init__(self, profile):
    self.profile = profile

  def read(self, element=None):
    if sys.platform != "win32":
      return None
    windows = tuple(
      window for window in win.windows() if win._window_executable(window.hwnd) == "qqgame.exe"
    )
    selected = _lobby_root(windows)
    if selected is None:
      return None
    root, bounds = selected
    pid = win._process_id(root.hwnd)
    modals = tuple(
      window
      for window in windows
      if window.hwnd != root.hwnd
      and root.hwnd in win._same_process_owners(window.hwnd)
      and window.class_name.casefold() != "tooltips_class32"
    )
    if modals:
      chosen = _one(window for window in modals if win.is_foreground(window.hwnd)) or _one(modals)
      modal_bounds = win.client_bounds(chosen.hwnd) if chosen else None
      controls = _elements(_query(root.hwnd, pid, self.profile))
      data = _query(chosen.hwnd, pid, self.profile, element) if modal_bounds else None
      return LobbyTree(
        root.hwnd,
        pid,
        bounds,
        controls,
        _elements(data),
        modal_open=True,
        click_point=_click_point(data),
        modal_hwnd=chosen.hwnd if chosen else None,
        modal_bounds=modal_bounds,
      )
    data = _query(root.hwnd, pid, self.profile, element)
    controls = _elements(data)
    return (
      LobbyTree(root.hwnd, pid, bounds, controls, click_point=_click_point(data))
      if controls
      else None
    )

  @staticmethod
  def _matches_input(tree):
    hwnd, bounds = tree.input_window
    if win._window_executable(hwnd) != "qqgame.exe" or win._process_id(hwnd) != tree.pid:
      return False
    if tree.modal_open and (hwnd == tree.hwnd or tree.hwnd not in win._same_process_owners(hwnd)):
      return False
    return bounds is not None

  def foreground(self, tree):
    return win.is_foreground(tree.input_window[0])

  def activate(self, tree, permitted):
    if tree.click_point is None or not self._matches_input(tree):
      return False
    hwnd, bounds = tree.input_window
    if win.client_bounds(hwnd) != bounds or permitted is not None and not permitted():
      return False
    return win.activate_window(hwnd)

  def click(self, tree, element, permitted):
    if tree.click_point is None or not self.foreground(tree) or not self._matches_input(tree):
      return False
    hwnd, bounds = tree.input_window
    x, y = tree.click_point
    if element.rect is None or not (
      element.rect[0] <= x < element.rect[2] and element.rect[1] <= y < element.rect[3]
    ):
      return False
    if permitted is not None and not permitted():
      return False
    return (
      win.submit_client_click(hwnd, bounds, (x - bounds.left, y - bounds.top))
      is not win.ClickResult.BLOCKED
    )


def _click_point(data):
  point = data.get("point") if isinstance(data, dict) else None
  return (
    tuple(point)
    if isinstance(point, list) and len(point) == 2 and all(type(v) is int for v in point)
    else None
  )
