from dataclasses import replace

import pytest

from deepjunqi_qq import automation_lobby as lobby
from deepjunqi_qq.automation import (
  Action,
  Automation,
  AutomationConfig,
  Blocker,
  Decision,
  Phase,
)
from deepjunqi_qq.windows import Bounds, ClickResult, Window

_OWN, _PEER = 123456, 456789
_CONFIG = AutomationConfig(_OWN, _PEER, "华山论剑 2")
_BOUNDS = Bounds(0, 0, 1000, 800)


def test_visible_exact_qq_game_child_is_preferred_over_the_main_hall(monkeypatch):
  hall = Window(11, "QQ游戏", "Hall")
  junqi = Window(12, "四国军棋", "Game")
  similar = Window(13, "四国军棋翻新版", "Game")
  other = Window(14, "四国军棋", "Game")
  visible = {11, 12, 13, 14}
  monkeypatch.setattr(
    lobby.win, "client_bounds", lambda handle: _BOUNDS if handle in visible else None
  )
  monkeypatch.setattr(lobby.win, "_same_process_owners", lambda handle: ())
  assert lobby._lobby_root((hall, junqi, similar)) == (junqi, _BOUNDS)
  assert lobby._lobby_root((hall, junqi, other)) is None
  visible.remove(12)
  assert lobby._lobby_root((hall, junqi, similar)) == (hall, _BOUNDS)


def node(key, name, *, parent=None, role="Text", **properties):
  return lobby.LobbyElement(key, parent, role, name, **properties)


def tree(*nodes, **properties):
  return lobby.LobbyTree(11, 21, _BOUNDS, tuple(nodes), **properties)


def account(value=_OWN):
  return node("own", f"当前QQ号：{value}")


def room(*controls, name=_CONFIG.room_name):
  return tree(
    account(), node("game", "当前游戏：四国军棋"), node("room", f"当前房间：{name}"), *controls
  )


def table(occupants, *, key="17", status="等待开始", centers=None):
  centers = centers or ((400, 260), (510, 360), (400, 460), (290, 360))
  group = f"table-{key}"
  yield node(group, f"第 {key} 桌", role="Group")
  yield node(f"status-{key}", status, parent=group)
  for side, (x, y), owner in zip("北东南西", centers, occupants, strict=True):
    key = f"{group}-{side}"
    name = f"{side}座" if owner else f"{side}座：空座"
    yield node(key, name, parent=group, role="Button", rect=(x - 20, y - 15, x + 20, y + 15))
    if owner:
      displayed = owner if isinstance(owner, str) else f"QQ号：{owner}"
      yield node(f"{key}-person", displayed, parent=key)


class Backend:
  def __init__(self, view):
    self.view = view
    self.clicked = []

  def read(self, desired=None):
    return self.view

  def click(self, view, target, permitted):
    if permitted is not None and not permitted():
      return False
    self.clicked.append((view.input_window[0], target.key))
    return True


def test_only_exact_logged_in_game_and_exact_room_controls_are_actionable():
  backend = Backend(tree(account(), node("game", "四国军棋", role="TreeItem")))
  adapter = lobby.LobbyAdapter(_CONFIG, backend)
  hall = adapter.observe()
  assert hall.observation.phase is Phase.HALL
  assert hall.observation.games == ("四国军棋",)
  assert adapter.apply(hall, Decision(Action.OPEN_GAME))
  backend.view = tree(
    account(),
    node("selected", "当前游戏：四国军棋"),
    node("wrong", "华山论剑 20", role="TreeItem"),
    node("right", "华山论剑２号房间", role="TreeItem"),
  )
  game = adapter.observe()
  assert game.observation.phase is Phase.GAME
  assert game.observation.rooms == ("华山论剑 2",)
  assert adapter.apply(game, Decision(Action.JOIN_ROOM))
  assert backend.clicked == [(11, "game"), (11, "right")]

  backend.view = tree(node("nickname", str(_OWN)), node("game", "四国军棋", role="TreeItem"))
  assert adapter.observe().observation.phase is Phase.UNKNOWN
  assert not adapter.apply(hall, Decision(Action.OPEN_GAME))


@pytest.mark.parametrize("ordinal", [1, 2, 3, 4])
def test_high_score_population_labels_preserve_category_and_exact_ordinal(ordinal):
  config = replace(_CONFIG, room_name=f"高分房间{ordinal}")
  parent = node("high", "高分专区(50分以上) (345)", role="TreeItem")
  entries = (
    node("one", "高分房间1 (310)", parent="high", role="TreeItem"),
    node("two", "高分房间2 (3)", parent="high", role="TreeItem"),
    node("three", "高分房间3 (1)", parent="high", role="TreeItem"),
    node("four", "高分房间4", parent="high", role="TreeItem"),
    node("eleven", "高分房间11 (310)", parent="high", role="TreeItem"),
    node("foreign", config.room_name, parent="other", role="TreeItem"),
  )
  backend = Backend(tree(account(), node("game", "当前游戏：四国军棋"), parent, *entries))
  adapter = lobby.LobbyAdapter(config, backend)
  snapshot = adapter.observe()
  assert snapshot.observation.rooms == (config.room_name,)
  intended = entries[ordinal - 1]
  backend.view = replace(
    backend.view,
    elements=tuple(
      replace(control, name=f"{config.room_name} （52）") if control == intended else control
      for control in backend.view.elements
    ),
  )
  assert adapter.apply(snapshot, Decision(Action.JOIN_ROOM))
  assert backend.clicked == [(11, intended.key)]
  backend.view = replace(
    backend.view, elements=(*backend.view.elements, replace(intended, key="duplicate"))
  )
  assert not adapter.observe().targets
  backend.view = tree(account(), node("game", "当前游戏：四国军棋"), *entries)
  assert not adapter.observe().targets


def test_breadcrumb_certifies_exact_room_and_category_without_extra_clicks():
  config = replace(_CONFIG, room_name="小兵专区 > 房间2")
  lobby_header = node("game", "当前游戏：四国军棋")
  category = node("category", "小兵专区", role="TreeItem")
  correct = node("correct", "房间2", parent="category", role="TreeItem")
  backend = Backend(
    tree(
      account(),
      lobby_header,
      category,
      correct,
      node("different-category", "区外分组", role="TreeItem"),
      node("misleading", "房间2", parent="different-category", role="TreeItem"),
      node("twenty", "房间20", parent="category", role="TreeItem"),
    )
  )
  adapter = lobby.LobbyAdapter(config, backend)
  game = adapter.observe()
  assert game.observation.phase is Phase.GAME and game.observation.rooms == (config.room_name,)
  assert adapter.apply(game, Decision(Action.JOIN_ROOM))
  assert backend.clicked == [(11, "correct")]

  breadcrumb = node("breadcrumb", "四国军棋 > 小兵专区 > - 房间2", role="StatusBar")
  backend.view = tree(account(), breadcrumb, *table((_PEER, 0, 0, 0)))
  joined = adapter.observe()
  assert joined.observation.phase is Phase.ROOM
  assert joined.observation.game_name == "四国军棋"
  assert joined.observation.room_name == config.room_name
  assert not adapter.apply(game, Decision(Action.JOIN_ROOM))

  for name in ("四国军棋 > 区外分组 > - 房间2", "四国军棋 > 小兵专区 > - 房间20"):
    backend.view = tree(account(), replace(breadcrumb, name=name), *table((_PEER, 0, 0, 0)))
    observed = adapter.observe()
    assert observed.observation.room_name != config.room_name and not observed.targets
  backend.view = tree(account(), breadcrumb, node("disagreement", "当前房间：房间20"))
  assert adapter.observe().observation.phase is Phase.UNKNOWN


def test_named_room_breadcrumb_and_generic_room_qualification():
  named = replace(_CONFIG, room_name="华山论剑1")
  backend = Backend(tree(account(), node("breadcrumb", "四国军棋 > 等级专区 > - 华山论剑1")))
  assert lobby.LobbyAdapter(named, backend).observe().observation.phase is Phase.ROOM

  generic = replace(_CONFIG, room_name="房间2")
  backend.view = tree(account(), node("breadcrumb", "四国军棋 > 小兵专区 > - 房间2"))
  assert lobby.LobbyAdapter(generic, backend).observe().observation.phase is not Phase.ROOM
  backend.view = tree(
    account(),
    node("chat", "聊天记录", role="ListItem"),
    node("spoof", "四国军棋 > 等级专区 > - 华山论剑1", parent="chat"),
  )
  assert lobby.LobbyAdapter(named, backend).observe().observation.phase is not Phase.ROOM


@pytest.mark.parametrize("relation", ["descendant", "uia-label"])
@pytest.mark.parametrize("separate_fields", [False, True])
def test_exact_profile_card_binds_verified_seat_and_table(relation, separate_fields):
  occupant = "对手昵称"
  seat = "table-80-北"
  card = node(
    "card",
    "玩家资料",
    role="Group",
    parent=seat if relation == "descendant" else None,
    labeled_by=seat if relation == "uia-label" else "",
  )
  identity = (
    (node("nickname", occupant, parent="card"), node("numeric", f"[{_PEER}]", parent="card"))
    if separate_fields
    else (node("nickname", f"{occupant} [{_PEER}]", parent="card"),)
  )
  location = node("location", "正在第80桌游戏（旁观第80桌）", parent="card", role="Hyperlink")
  report = node("report", "举报", parent="card", role="Button")
  add = node("add", "加为好友", parent="card", role="Button")
  seats = tuple(table((occupant, 0, _OWN, 0), key="80"))
  backend = Backend(room(*seats, card, *identity, location, report, add))
  adapter = lobby.LobbyAdapter(_CONFIG, backend)
  observed = adapter.observe()
  assert observed.observation.tables[0].seats == (_PEER, 0, _OWN, 0)
  assert observed.pair and observed.pair.table_id == "80"
  assert not observed.targets and backend.clicked == []

  # Card with a different tabletop, actor, or no provider relation supplies no identity.
  for altered in (
    room(*seats, card, *identity, replace(location, name="正在第81桌游戏（旁观第81桌）")),
    room(*seats, replace(card, parent=None, labeled_by=""), *identity, location),
    room(*seats, card, node("other", f"其他昵称 [{_PEER}]", parent="card"), location),
    room(*seats, card, *identity, replace(location, parent=None)),
  ):
    backend.view = altered
    invalid = adapter.observe()
    assert invalid.observation.tables[0].seats[0] is None and invalid.pair is None


def waiting_card(desk, direction, *, joined_desk=None, related=True):
  nickname = "等待中的对手"
  occupants = tuple(nickname if side == direction else 0 for side in "北东南西")
  anchor = f"table-{desk}-{direction}" if related else ""
  join = joined_desk if joined_desk is not None else desk
  return room(
    *table(occupants, key=str(desk), status="等待玩家"),
    node("waiting-card", "玩家资料", role="Group", labeled_by=anchor),
    node("identity", f"{nickname} [{_PEER}]", parent="waiting-card"),
    node(
      "table-link",
      f"正在第{desk}桌等待（加入第{join}桌游戏）",
      parent="waiting-card",
      role="Hyperlink",
    ),
    node("card-action", f"加入第{join}桌游戏", parent="waiting-card", role="Button"),
  )


def test_waiting_card_rechecks_table_and_chooses_geometric_opposite_button():
  backend = Backend(waiting_card(9, "东"))
  adapter = lobby.LobbyAdapter(_CONFIG, backend)
  old = adapter.observe()
  east = Decision(Action.SIT, table_id="9", seat=3)
  assert old.observation.tables[0].seats == (0, _PEER, 0, 0)
  assert not adapter.apply(old, Decision(Action.SIT, table_id="9", seat=2))
  assert adapter.apply(old, east)

  backend.view = waiting_card(16, "北")
  north = Decision(Action.SIT, table_id="16", seat=2)
  new = adapter.observe()
  assert new.observation.tables[0].seats == (_PEER, 0, 0, 0)
  assert not adapter.apply(old, east)
  assert adapter.apply(new, north)
  assert backend.clicked == [(11, "table-9-西"), (11, "table-16-南")]


@pytest.mark.parametrize("joined_desk,related", [(16, True), (9, False)])
def test_waiting_card_needs_both_matching_desk_numbers_and_seat_relation(joined_desk, related):
  backend = Backend(waiting_card(9, "东", joined_desk=joined_desk, related=related))
  snapshot = lobby.LobbyAdapter(_CONFIG, backend).observe()
  assert snapshot.observation.tables[0].seats[1] is None
  assert not snapshot.targets


def test_side_page_alert_lets_room_observation_continue_but_help_modal_stays_unknown():
  view = waiting_card(9, "东")
  pane_error = node("side-pane", "Page failed to load.", role="Alert")
  backend = Backend(replace(view, elements=(*view.elements, pane_error)))
  adapter = lobby.LobbyAdapter(_CONFIG, backend)
  initial = adapter.observe()
  assert initial.observation.phase is Phase.ROOM and initial.observation.blocker is None
  assert adapter.apply(initial, Decision(Action.SIT, table_id="9", seat=3))

  backend.view = replace(
    view,
    modal_open=True,
    modal=(node("error", "显示编码有误，请浏览帮助。"), node("help", "帮助", role="Button")),
  )
  snapshot = adapter.observe()
  assert snapshot.observation.blocker is Blocker.OCCLUDED
  assert not snapshot.observation.return_available and not snapshot.targets
  assert not adapter.apply(snapshot, Decision(Action.RETURN_ROOM))


def test_explicit_leave_room_uses_recognized_button_only_with_verified_no_local_seat():
  quit_game = node("quit-game", "退出游戏", role="Button")
  leave_room = node("leave-room", "离开房间", role="Button")
  backend = Backend(room(*table((_PEER, 0, 0, 0)), quit_game, leave_room))
  adapter = lobby.LobbyAdapter(_CONFIG, backend)
  before = adapter.observe()
  leave = Decision(Action.LEAVE_ROOM)
  assert adapter.apply(before, leave)
  assert backend.clicked == [(11, "leave-room")]
  backend.view = room(*table((_PEER, 0, _OWN, 0)), leave_room)
  assert not adapter.apply(before, leave)
  backend.view = room(*table((_PEER, 0, 0, 0)), quit_game)
  assert all(target.action is not Action.LEAVE_ROOM for target in adapter.observe().targets)


@pytest.mark.parametrize("returned_to", ["room", "game", "hall"])
def test_lobby_launch_and_idle_recovery_in_configured_50_point_room(returned_to):
  config = replace(_CONFIG, room_name="50分以上 3号房间")
  hall = tree(account(), node("open-game", "四国军棋", role="TreeItem"))
  game = tree(
    account(),
    node("selected", "当前游戏：四国军棋"),
    node("wrong-room", "50分以上 30号房间", role="TreeItem"),
    node("join-test-room", config.room_name, role="TreeItem"),
  )
  occupied = room(*table((_PEER, 0, 0, 0)), name=config.room_name)
  own_at_table = room(*table((_PEER, 0, _OWN, 0)), name=config.room_name)
  body = (
    "由于长时间未准备，您已被系统请出棋桌"
    if returned_to == "room"
    else "由于长时间没有操作，您已被系统移出房间"
  )
  modal = tree(
    account(),
    modal=(node("body", body), node("return", "确定", role="Button")),
    modal_open=True,
    modal_hwnd=40,
  )
  backend = Backend(hall)
  adapter = lobby.LobbyAdapter(config, backend)
  workflow = Automation(config)
  now = 0.0

  def advance(view, expected):
    nonlocal now
    backend.view = view
    snapshot = adapter.observe()
    workflow.update(snapshot.observation, now)
    now += 0.5
    decision = workflow.update(snapshot.observation, now)
    assert decision.action is expected
    if expected is not None:
      assert adapter.apply(snapshot, decision)
    now += 2

  advance(hall, Action.OPEN_GAME)
  advance(game, Action.JOIN_ROOM)
  advance(occupied, Action.SIT)
  advance(own_at_table, None)
  advance(modal, Action.RETURN_ROOM)
  if returned_to == "hall":
    advance(hall, Action.OPEN_GAME)
  if returned_to in {"game", "hall"}:
    advance(game, Action.JOIN_ROOM)
  advance(occupied, Action.SIT)

  expected = ["open-game", "join-test-room", "table-17-南", "return"]
  if returned_to == "hall":
    expected.append("open-game")
  if returned_to in {"game", "hall"}:
    expected.append("join-test-room")
  expected.append("table-17-南")
  assert [target for _, target in backend.clicked] == expected


_TABLE_IDLE_BODY = "对不起，由于本桌长时间未开始游戏，您已自动退出。"


def idle_table_modal(body, *buttons):
  return tree(
    account(),
    modal=(
      node("modal-title", "提示信息", role="Window"),
      node("body", body, parent="modal-title"),
      node("promotion", "开通蓝钻，体验更多蓝钻特权。", parent="modal-title"),
      *buttons,
    ),
    modal_open=True,
    modal_hwnd=40,
  )


@pytest.mark.parametrize("promotion_button", [False, True])
def test_desk_idle_acknowledgment_rejoins_verified_opposite_seat(promotion_button):
  config = replace(_CONFIG, room_name="小兵专区 房间2")
  backend = Backend(room(*table((_PEER, 0, _OWN, 0)), name=config.room_name))
  adapter = lobby.LobbyAdapter(config, backend)
  automation = Automation(config)
  before = adapter.observe()
  assert before.observation.phase is Phase.TABLE and before.pair is not None
  automation.update(before.observation, now=0)
  automation.update(before.observation, now=1)

  ack = node("know", "我知道了", parent="modal-title", role="Button")
  upgrade = node("upgrade", "开通蓝钻", parent="modal-title", role="Button")
  buttons = (upgrade, ack) if promotion_button else (ack,)
  backend.view = idle_table_modal(_TABLE_IDLE_BODY, *buttons)
  prompt = adapter.observe()
  assert prompt.observation.blocker is Blocker.TIMEOUT and prompt.observation.return_available
  automation.update(prompt.observation, now=2)
  recover = automation.update(prompt.observation, now=3)
  assert recover.action is Action.RETURN_ROOM
  assert adapter.apply(prompt, recover)
  automation.report_input(recover, submitted=True)

  backend.view = room(*table((_PEER, 0, 0, 0)), name=config.room_name)
  resumed = adapter.observe()
  assert resumed.observation.phase is Phase.ROOM
  automation.update(resumed.observation, now=4)
  reseat = automation.update(resumed.observation, now=5)
  assert (reseat.action, reseat.table_id, reseat.seat) == (Action.SIT, "17", 2)
  assert adapter.apply(resumed, reseat)
  assert backend.clicked == [(40, "know"), (11, "table-17-南")]


@pytest.mark.parametrize(
  ("body", "labels"),
  [
    ("对不起，由于上桌长时间未开始游戏，您已自动退出。", ("开通蓝钻", "我知道了")),
    ("连接超时", ("开通蓝钻", "我知道了")),
    (_TABLE_IDLE_BODY, ("开通蓝钻",)),
    (_TABLE_IDLE_BODY, ("开通蓝钻", "确定")),
    (_TABLE_IDLE_BODY, ("继续游戏", "我知道了")),
    (_TABLE_IDLE_BODY, ("开通蓝钻", "我知道了", "取消")),
    (_TABLE_IDLE_BODY, ("开通蓝钻", "我知道了", "我知道了")),
  ],
)
def test_desk_idle_confirmation_rejects_different_bodies_and_buttons(body, labels):
  ack = node("know", "我知道了", parent="modal-title", role="Button")
  backend = Backend(idle_table_modal(_TABLE_IDLE_BODY, ack))
  adapter = lobby.LobbyAdapter(_CONFIG, backend)
  old = adapter.observe()
  buttons = tuple(
    node(f"button-{index}", label, parent="modal-title", role="Button")
    for index, label in enumerate(labels)
  )
  backend.view = idle_table_modal(body, *buttons)
  assert not adapter.observe().observation.return_available
  assert not adapter.apply(old, Decision(Action.RETURN_ROOM))
  assert not backend.clicked


def test_sit_requires_numeric_id_empty_opposite_and_unchanged_fresh_evidence():
  backend = Backend(room(*table((_PEER, 0, 0, 0))))
  adapter = lobby.LobbyAdapter(_CONFIG, backend)
  initial = adapter.observe()
  assert initial.observation.tables[0].seats == (_PEER, 0, 0, 0)
  choice = Decision(Action.SIT, table_id="17", seat=2)
  assert not adapter.apply(initial, Decision(Action.SIT, table_id="17", seat=1))
  permissions = iter((True, False))
  assert not adapter.apply(initial, choice, permitted=lambda: next(permissions))
  assert backend.clicked == []
  assert adapter.apply(initial, choice)
  assert backend.clicked == [(11, "table-17-南")]

  backend.view = room(*table((str(_PEER), 0, 0, 0)))
  assert adapter.observe().observation.tables[0].seats[0] is None
  assert not adapter.apply(initial, choice)
  backend.view = room(*table((_PEER, 0, 0, 0), status="对局中"))
  assert not adapter.apply(initial, choice)
  backend.view = room(*table((_PEER, 0, 0, 0)), name="华山论剑 20")
  assert not adapter.apply(initial, choice)


def test_pair_evidence_binds_two_accounts_exact_table_and_geometric_opposition():
  backend = Backend(room(*table((_PEER, 0, _OWN, 0)), name="华山论剑2号房间"))
  adapter = lobby.LobbyAdapter(_CONFIG, backend)
  result = adapter.observe()
  assert result.hwnd == 11 and result.observation.phase is Phase.TABLE
  assert result.pair is not None
  assert (result.pair.hwnd, result.pair.pid, result.pair.room_name, result.pair.table_id) == (
    11,
    21,
    "华山论剑 2",
    "17",
  )
  assert (result.pair.own_seat, result.pair.peer_seat) == (2, 0)
  assert result.diagnostics["known_seats"] == 4
  assert str(_PEER) not in repr(result.diagnostics)
  backend.view = room(*table((_PEER, _OWN, 0, 0)))
  assert adapter.observe().pair is None
  backend.view = room(*table((_PEER, 0, _OWN, 0), centers=((1, 1), (90, 1), (90, 90), (1, 90))))
  blocked = adapter.observe()
  assert blocked.pair is None and blocked.observation.tables == ()


def test_duplicate_table_ids_and_unproven_empty_seats_are_not_actions():
  backend = Backend(room(*table((_PEER, 0, 0, 0)), *table((0, _PEER, 0, 0))))
  adapter = lobby.LobbyAdapter(_CONFIG, backend)
  assert not adapter.observe().targets

  backend.view = room(*table((_PEER, 0, "玩家正在进入", 0)))
  observation = adapter.observe()
  assert observation.observation.tables[0].seats[2] is None
  assert not observation.targets


def test_fresh_sit_allows_other_table_churn_but_rejects_duplicate_peer():
  desired = tuple(table((_PEER, 0, 0, 0)))
  backend = Backend(room(*desired, *table((0, 0, 0, 0), key="18")))
  adapter = lobby.LobbyAdapter(_CONFIG, backend)
  initial = adapter.observe()
  action = Decision(Action.SIT, table_id="17", seat=2)
  backend.view = room(*desired, *table((0, 789123, 0, 0), key="18"))
  assert adapter.apply(initial, action)
  backend.view = room(*desired, *table((0, _PEER, 0, 0), key="18"))
  assert not adapter.apply(initial, action)


def test_bootstrap_waits_for_explicit_complete_room_inventory():
  config = replace(_CONFIG, bootstrap=True)
  backend = Backend(room(*table((0, 0, 0, 0))))
  adapter = lobby.LobbyAdapter(config, backend)
  assert not adapter.observe().targets
  backend.view = room(*table((0, 0, 0, 0)), node("count", "棋桌总数：1"))
  observed = adapter.observe()
  assert observed.observation.tables_complete
  automation = Automation(config)
  automation.update(observed.observation, now=1)
  decision = automation.update(observed.observation, now=2)
  assert decision.action is Action.SIT and decision.seat == 1
  assert adapter.apply(observed, decision)


@pytest.mark.parametrize(
  ("text", "label", "kind"),
  [
    ("房间已满，请稍后再试", "确定", Blocker.FULL),
    ("您已被踢出房间", "返回大厅", Blocker.KICKED),
    ("与服务器的连接已断开", "重新连接", Blocker.RECONNECT),
    ("由于长时间没有操作，本次连接已超时", "返回房间", Blocker.TIMEOUT),
    (
      "非常抱歉，由于您长时间未有进入对局，系统自动释放资源给其他的用户，请合理安排您的游戏时间！",
      "确定",
      Blocker.TIMEOUT,
    ),
    ("检测到虚拟机，本游戏无法启动", "我知道了", Blocker.VM_WARNING),
    (
      "Game cannot run in virtual machines. Please change your game device and try again",
      "OK",
      Blocker.VM_WARNING,
    ),
  ],
)
def test_modal_recovery_is_scoped_and_revalidated(text, label, kind):
  body = node("body", text)
  button = node("dismiss", label, role="Button")
  backend = Backend(tree(account(), modal=(body, button), modal_open=True, modal_hwnd=40))
  adapter = lobby.LobbyAdapter(_CONFIG, backend)
  seen = adapter.observe()
  assert seen.observation.blocker is kind and seen.observation.return_available
  action = Decision(Action.RETURN_ROOM)
  assert adapter.apply(seen, action)
  assert backend.clicked == [(40, "dismiss")]
  backend.view = replace(
    backend.view, modal=(*backend.view.modal, node("second", "继续", role="Button"))
  )
  assert not adapter.apply(seen, action)
  backend.view = replace(backend.view, modal=(body, button), elements=())
  assert not adapter.observe().observation.return_available


def test_two_button_server_disconnect_can_only_reenter_game():
  body = node("body", "对不起，服务器已断开，请检查您的网络状况。")
  reenter = node("reenter", "重回游戏", role="Button")
  leave = node("exit", "退出", role="Button")
  dialog = tree(account(), modal=(body, leave, reenter), modal_open=True, modal_hwnd=40)
  backend = Backend(dialog)
  adapter = lobby.LobbyAdapter(_CONFIG, backend)
  snapshot = adapter.observe()
  assert snapshot.observation.blocker is Blocker.RECONNECT and snapshot.observation.return_available
  action = Decision(Action.RETURN_ROOM)
  assert adapter.apply(snapshot, action)
  assert backend.clicked == [(40, "reenter")]

  for other in (
    (body, leave),
    (body, leave, replace(reenter, enabled=False)),
    (body, reenter),
    (body, reenter, leave, node("confirm", "确定", role="Button")),
    (node("other", "网络连接中断"), leave, reenter),
  ):
    backend.view = replace(dialog, modal=other)
    assert not adapter.observe().observation.return_available
    assert not adapter.apply(snapshot, action)
  assert backend.clicked == [(40, "reenter")]


def test_native_click_does_not_activate_and_requires_modal_owner_and_last_permission(monkeypatch):
  backend = lobby._WindowsLobby(lobby.LobbyProfile())
  bounds = Bounds(50, 75, 300, 180)
  view = tree(
    account(), modal_open=True, modal_hwnd=12, modal_bounds=bounds, click_point=(145, 170)
  )
  target = node("dismiss", "确定", role="Button", rect=(120, 150, 175, 195))
  queued = []
  monkeypatch.setattr(lobby.win, "is_foreground", lambda hwnd: hwnd == 12)
  monkeypatch.setattr(lobby.win, "_process_id", lambda hwnd: 21)
  monkeypatch.setattr(lobby.win, "_window_executable", lambda hwnd: "qqgame.exe")
  monkeypatch.setattr(lobby.win, "_same_process_owners", lambda hwnd: iter(()))
  monkeypatch.setattr(
    lobby.win,
    "submit_client_click",
    lambda *args: queued.append(args) or ClickResult.QUEUED,
  )
  assert not backend.click(view, target, None)
  monkeypatch.setattr(lobby.win, "_same_process_owners", lambda hwnd: iter((11,)))
  assert not backend.click(view, target, lambda: False)
  assert not queued
  assert backend.click(view, target, lambda: True)
  assert queued == [(12, bounds, (95, 95))]


def test_opt_in_activation_requires_unchanged_state_after_focus():
  class ChangesOnFocus(Backend):
    foreground = staticmethod(lambda view: False)

    def activate(self, view, permitted):
      if not permitted():
        return False
      self.view = room(*table((0, _PEER, 0, 0)))
      return True

  backend = ChangesOnFocus(room(*table((_PEER, 0, 0, 0))))
  adapter = lobby.LobbyAdapter(_CONFIG, backend)
  before = adapter.observe()
  decision = Decision(Action.SIT, table_id="17", seat=2)
  assert not adapter.apply(before, decision, permitted=lambda: True, activate=True)
  assert backend.clicked == []
