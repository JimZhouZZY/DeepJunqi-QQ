"""将稳定的 QQ 棋盘帧转换为 DeepJunqi 本席观测。"""

from collections import defaultdict, deque
from dataclasses import dataclass, is_dataclass, replace

import numpy as np
from junqi import (
  CELLS,
  INVENTORY,
  KINDS,
  PASS_ACTION,
  PASS_LIMIT,
  Kind,
  Outcome,
  Terrain,
  action_id,
  board,
  combat_outcomes,
  judge,
  position_moves,
  rail_paths,
)

FLAG, MARSHAL, MINE, ENGINEER = map(int, (Kind.FLAG, Kind.MARSHAL, Kind.MINE, Kind.ENGINEER))
QUIET, ATTACKER, DEFENDER, BOTH = map(
  int, (Outcome.QUIET, Outcome.ATTACKER_WINS, Outcome.DEFENDER_WINS, Outcome.BOTH_REMOVED)
)
BOARD = board()
DEPLOYMENT = tuple(frozenset(map(int, cells)) for cells in BOARD["deployment_cells"])
COMBAT = combat_outcomes()
RAIL_PATHS = rail_paths()
EARLY_OPENING_LIMIT = 4


def _arrow_neighbors():
  coordinates = BOARD["coordinates"]
  neighbors = {}
  for rail, edges in ((False, BOARD["road_edges"]), (True, BOARD["rail_edges"])):
    for a, b in edges:
      dx, dy = map(int, np.sign(coordinates[b] - coordinates[a]))
      neighbors[int(a), dx, dy] = int(b), rail
      neighbors[int(b), -dx, -dy] = int(a), rail
  return neighbors


_ARROW_NEIGHBORS = _arrow_neighbors()


def live_seats(owners):
  return {owner for owner in owners if owner >= 0}


def next_seat(actor, direction, alive):
  return next(
    ((actor + direction * n) % 4 for n in range(1, 5) if (actor + direction * n) % 4 in alive), None
  )


def known_flags(frame):
  return {
    owner: cell
    for cell, (owner, kind) in enumerate(zip(frame.owners, frame.kinds))
    if owner >= 0 and kind == FLAG
  }


@dataclass(frozen=True)
class Event:
  actor: int
  src: int = -1
  dst: int = -1
  outcome: int = QUIET
  flags: tuple[int, ...] = (-1, -1, -1, -1)
  removed: int = 0
  captured_flag: bool | None = False
  passed: bool = False
  resigned: bool = False


class Tracker:
  """优先重放原生外部裁判。缺失手数时保留新画面及可证明的公开信息。"""

  def __init__(
    self,
    history_length,
    direction,
    viewer=2,
    layout=None,
    *,
    spectating=False,
    strict_history=False,
    search=False,
  ):
    self.history_length = history_length
    self.direction = direction
    self.viewer = viewer
    self.layout = layout
    self.spectating = spectating
    self.strict_history = strict_history
    self.search = search
    self.to_canonical = BOARD["rotations"][-viewer % 4]
    self.to_absolute = BOARD["rotations"][viewer]
    self.revision = 0
    self.reset()

  def reset(self):
    self.revision += 1
    self._flag_waits = 0
    self.game = None
    self.search_trace = None
    self.frame = None
    self._raw_spectator_frame = None
    self.history_complete = False
    self.history_interrupted = False
    self.opening_missing: int | None = None
    self._setup_seen = False
    self._awaiting_first_turn = False
    self.recovered_opening = None
    self.recovered_opening_intermediate = None
    self.turn = None
    self.ply = 0
    self.first = None
    self.quiet = 0
    self.moved = np.zeros(CELLS, dtype=bool)
    self.engineer = np.zeros(CELLS, dtype=bool)
    self.captures = np.zeros(CELLS, dtype=np.uint8)
    self.passes = np.full(4, PASS_LIMIT, dtype=np.uint8)
    self.unclassified_exits = {}
    self.events = deque(maxlen=self.history_length)
    self.public_transitions = deque(maxlen=self.history_length)
    self.last_defended_attack = None
    self.last_own_flag_capture = None
    self.event = None
    self.reason = "等待开局画面"

  def note_setup(self):
    """收到明确的布阵画面，开始等待新一局的完整开局。"""
    self.reset()
    self._setup_seen = True
    self.reason = "已识别布阵，等待开局"

  @property
  def awaiting_first_turn(self):
    return self._awaiting_first_turn

  def observed_turn(self, frame):
    return self.viewer if frame.my_turn and not self.spectating else frame.turn

  def complete_own_kinds(self, frame):
    """Copy unreadable local ranks only when the confirmed board proves their identity."""
    before = self.frame
    if (
      frame is None
      or frame.reliable
      or not frame.board_reliable
      or not frame.match_started
      or frame.setting_up
      or frame.spectating
      or self.spectating
      or before is None
      or self.game is None
      or self.game.done
    ):
      return frame
    own = [i for i, owner in enumerate(frame.owners) if owner == self.viewer]
    missing = [i for i in own if frame.kinds[i] < 0]
    if not missing:
      return frame

    event = None
    if frame.owners != before.owners:
      changes = [i for i, (old, new) in enumerate(zip(before.owners, frame.owners)) if old != new]
      # 选子闪烁的暗帧稍后由输入状态机处理。这里仅补仍在原位的己方棋种。
      selection_blink = (
        frame.my_turn
        and self.turn == self.viewer
        and len(changes) == 1
        and before.owners[changes[0]] == self.viewer
        and frame.owners[changes[0]] == -1
        and changes[0] not in set(frame.yellow) - set(before.yellow)
      )
      if not selection_blink:
        if self.observed_turn(frame) is None:
          return frame
        candidates = self._events_between(frame)
        if len(candidates) != 1:
          return frame
        event = candidates[0]
        if event.src >= 0 and event.outcome != QUIET and not self._native_captures(event):
          return frame

    kinds = list(frame.kinds)
    for i in missing:
      if before.owners[i] == self.viewer:
        kinds[i] = before.kinds[i]
      elif (
        event is not None
        and event.actor == self.viewer
        and event.dst == i
        and event.outcome in (QUIET, ATTACKER)
      ):
        kinds[i] = before.kinds[event.src]
    own_kinds = [kinds[i] for i in own]
    if any(not 0 <= kind < KINDS for kind in own_kinds):
      return frame
    if (np.bincount(own_kinds, minlength=KINDS) > INVENTORY).any():
      return frame
    return replace(frame, kinds=tuple(kinds), reliable=True)

  def visible_flags(self, frame):
    flags = known_flags(frame)
    # 允许看棋的旁观席能看到南方的私有棋面，司令在场时这面旗仍未向全局亮出。
    if self.spectating and any(
      owner == self.viewer and kind == MARSHAL for owner, kind in zip(frame.owners, frame.kinds)
    ):
      flags.pop(self.viewer, None)
    return flags

  def _opening(self, frame):
    # 初始阵型可保持不动，例如先手跳过。已显示正数时不能把它当成第 0 手。
    if (
      not self.spectating
      and getattr(frame, "match_started", False)
      and getattr(frame, "hud_visible", None) is not False
      and frame.step is not None
      and frame.step > 0
    ):
      return False, None
    if any(seat != self.viewer for seat in known_flags(frame)):
      return False, None
    for seat, cells in enumerate(BOARD["deployment_cells"]):
      if {i for i, owner in enumerate(frame.owners) if owner == seat} != set(cells):
        return False, None
    if self.spectating:
      return self.strict_history, None
    cells = BOARD["deployment_cells"][self.viewer]
    seen = [frame.kinds[cell] for cell in cells]
    if self.layout is not None:
      if any(kind >= 0 and kind != expected for kind, expected in zip(seen, self.layout)):
        raise ValueError("可见的己方开局阵型与指定布局不一致")
      return True, self.layout
    return (True, seen) if min(seen) >= 0 else (False, None)

  def _exact_opening(self, frame):
    if self.spectating or not getattr(frame, "reliable", False) or self.observed_turn(frame) is None:
      return False
    try:
      return self._opening(frame)[0]
    except ValueError:
      return False

  def _start(self, frame, layout):
    turn = self.observed_turn(frame)
    self.frame = frame
    self.turn = self.first = turn
    self.ply = 0
    self._awaiting_first_turn = turn is None
    self.reason = "开局已识别，等待首轮提示"
    if turn is not None:
      if not self.spectating:
        self.game = judge.reported_game(
          layout, self.viewer, turn, direction=self.direction, allow_pass=True
        )
        self.search_trace = self._new_search_trace(self.game, layout, turn)
      self.history_complete = True
      self.history_interrupted = False
      self.reason = "从开局重建"

  def _new_search_trace(self, game, layout, first):
    if not self.search:
      return None
    from junqi.search import InformationTrace

    # 外部裁判使用原生默认结算规则，另按 QQ 设定允许跳过。
    rules = dict(
      immediate_no_move_elimination=True, last_flag_draw=False, allow_pass=game.allow_pass
    )
    return InformationTrace(self.viewer, layout, first, self.direction, rules)

  @staticmethod
  def _report_search_move(game, trace, action, report, *args):
    if trace is not None:
      trace.before(game)
    try:
      report(game, *args)
    except ValueError:
      if trace is not None:
        trace.supports.pop()
        trace.owners.pop()
      raise
    if trace is not None:
      trace.after(game, action)

  def _recover_first_quiet(self, frame):
    if frame.step == 2:
      return self.accept_two_opening_quiets(frame)
    before = self.frame
    if self.spectating or not getattr(before, "match_started", False) or frame.step != 1:
      return False
    if sum(old != now for old, now in zip(before.owners, frame.owners)) != 2:
      return False
    candidates = self._events_between(frame)
    if len(candidates) != 1 or candidates[0].outcome != QUIET:
      return False
    event = candidates[0]
    opening, layout = self._opening(before)
    if not opening:
      return False

    # 布阵已验证进入对局。只允许一个原生可走的空格移动确立首席。
    try:
      game = judge.reported_game(
        layout, self.viewer, event.actor, direction=self.direction, allow_pass=True
      )
      trace = self._new_search_trace(game, layout, event.actor)
      opening_obs = judge.observe_for(
        game, self.viewer, history_limit=self.history_length, canonical=True
      )
      action = action_id(event.src, event.dst)
      self._report_search_move(
        game, trace, action, judge.report_step, action, QUIET, event.flags, False, 0
      )
    except ValueError:
      return False
    self.game = game
    self.search_trace = trace
    self.first = event.actor
    self._awaiting_first_turn = False
    self.history_complete = True
    self.reason = "从开局重建"
    self._remember(frame, event)
    self.recovered_opening = (before, opening_obs)
    return True

  def accept_two_opening_quiets(self, frame):
    """恢复可唯一证明的两手空走，并保留首手之后的盘面、观测和事件。"""
    before = self.frame
    next_turn = self.observed_turn(frame)
    if (
      self.spectating
      or self.ply != 0
      or before is None
      or not getattr(before, "reliable", False)
      or not getattr(before, "match_started", False)
      or before.step not in (None, 0)
      or frame.step != 2
      or frame.turn is None
      or frame.turn != next_turn
      or not getattr(frame, "reliable", False)
      or not getattr(frame, "match_started", False)
    ):
      return False
    first = (next_turn - 2 * self.direction) % 4
    second = (next_turn - self.direction) % 4
    if not self._awaiting_first_turn and (
      self.game is None or self.game.ply != 0 or self.first != first or self.turn != first
    ):
      return False
    opening, layout = self._opening(before)
    if not opening:
      return False

    # 两个不同席位都必须恰好少一个起点、多一个落点，第二席可以走入第一席刚腾空的格子。
    changes = [
      (cell, old, new)
      for cell, (old, new) in enumerate(zip(before.owners, frame.owners))
      if old != new
    ]
    if not 3 <= len(changes) <= 4:
      return False
    events = []
    for actor in (first, second):
      sources = [cell for cell, old, _ in changes if old == actor]
      targets = [cell for cell, _, new in changes if new == actor]
      if len(sources) != 1 or len(targets) != 1:
        return False
      events.append(Event(actor, sources[0], targets[0]))
    first_event, second_event = events

    # 在独立原生裁判上核对两个事件，只有整盘吻合时才提交历史。
    try:
      game = judge.reported_game(
        layout, self.viewer, first, direction=self.direction, allow_pass=True
      )
      trace = self._new_search_trace(game, layout, first)
      opening_obs = (
        judge.observe_for(game, self.viewer, history_limit=self.history_length, canonical=True)
        if self._awaiting_first_turn
        else None
      )
      first_action = action_id(first_event.src, first_event.dst)
      self._report_search_move(
        game,
        trace,
        first_action,
        judge.report_step,
        first_action,
        QUIET,
        first_event.flags,
        False,
        0,
      )
      middle_obs = judge.observe_for(
        game, self.viewer, history_limit=self.history_length, canonical=True
      )
      middle_cells = judge.observe_for(game, self.viewer, history_limit=0)["cells"]
      second_action = action_id(second_event.src, second_event.dst)
      self._report_search_move(
        game,
        trace,
        second_action,
        judge.report_step,
        second_action,
        QUIET,
        second_event.flags,
        False,
        0,
      )
    except ValueError:
      return False
    final_cells = judge.observe_for(game, self.viewer, history_limit=0)["cells"]
    if game.turn != next_turn or not np.array_equal(final_cells[:, 1], frame.owners):
      return False
    final_kinds = np.where(final_cells[:, 1] == self.viewer, final_cells[:, 2], final_cells[:, 3])
    if any(seen >= 0 and seen != expected for seen, expected in zip(frame.kinds, final_kinds)):
      return False

    middle = replace(
      frame,
      step=None,
      owners=tuple(map(int, middle_cells[:, 1])),
      kinds=tuple(map(int, np.where(middle_cells[:, 1] == self.viewer, middle_cells[:, 2], -1))),
      turn=second,
      my_turn=second == self.viewer,
      red=(),
      yellow=(),
      arrow_directions=(),
      selected=None,
      hud_visible=False,
      skip_visible=None,
    )
    self.game = game
    self.search_trace = trace
    self.first = first
    self._awaiting_first_turn = False
    self.history_complete = True
    self.history_interrupted = False
    self.reason = "从开局重建"
    self._remember(middle, first_event)
    self._remember(frame, second_event)
    self.recovered_opening = (before, opening_obs) if opening_obs is not None else None
    self.recovered_opening_intermediate = (middle, middle_obs, first_event)
    return True

  def _early_opening_step(self, frame):
    step = frame.step
    turn = self.observed_turn(frame)
    if (
      self.spectating
      or not self.strict_history
      or not getattr(frame, "reliable", False)
      or not getattr(frame, "match_started", False)
      or getattr(frame, "hud_visible", None) is False
      or step is None
      or not 1 <= step <= EARLY_OPENING_LIMIT
      or turn not in range(4)
    ):
      return None
    deployed = BOARD["deployment_cells"]
    counts = [frame.owners.count(seat) for seat in range(4)]
    if any(not 0 < count <= len(cells) for count, cells in zip(counts, deployed)):
      return None
    if any(
      not 0 <= kind < KINDS
      for owner, kind in zip(frame.owners, frame.kinds)
      if owner == self.viewer
    ):
      return None
    intact = sum(
      frame.owners[cell] == seat for seat, cells in enumerate(deployed) for cell in cells
    )
    displaced = sum(map(len, deployed)) - intact
    outside_deployment = sum(counts) - intact
    if outside_deployment > step or displaced > 2 * step:
      return None
    if self.first is not None and (self.first + self.direction * step) % 4 != turn:
      return None
    return step

  def _lose_history(self, frame, reason, recover):
    waiting_for_opening = self._setup_seen or self._awaiting_first_turn
    if recover and (
      self.frame is None
      or waiting_for_opening
      or (
        self.ply < EARLY_OPENING_LIMIT
        and (self.history_complete or self.opening_missing is not None)
      )
    ):
      step = self._early_opening_step(frame)
      if step is not None and step > self.ply:
        self._break_history(frame, f"由开局第 {step} 手后的画面接入")
        self.opening_missing = step
        self.first = (self.turn - self.direction * step) % 4
        # 前四手每席至多行动一次。在起始布阵格以外的存活棋子能证明该席走过棋。
        moved_seats = set()
        for cell, owner in enumerate(frame.owners):
          if owner >= 0 and cell not in DEPLOYMENT[owner]:
            self.moved[cell] = True
            moved_seats.add(owner)
        for index in range(step):
          actor = (self.first + self.direction * index) % 4
          if actor not in moved_seats:
            self.passes[actor] -= 1
        return True
    if self.strict_history and (
      self.history_complete
      or self.opening_missing is not None
      or (waiting_for_opening and not self.spectating)
    ):
      self.history_interrupted = True
      self.reason = reason
      return False
    if not recover:
      return False
    self._break_history(frame, reason + "，从当前盘面继续")
    return True

  def _break_history(self, frame, reason):
    self.reset()
    self.frame = frame
    self.first = self.turn = self.observed_turn(frame)
    # 首次接入用 HUD 作为起点，后续按可确认的事件推进。
    self.ply = frame.step if frame.step is not None else 0
    self.reason = reason

  def _arrow_destinations(self, frame):
    before = self.frame
    previous = set(getattr(before, "arrow_directions", ()))
    directions = defaultdict(set)
    for cell, dx, dy in getattr(frame, "arrow_directions", ()):
      directions[cell].add((dx, dy))

    destinations = set()
    for source, options in directions.items():
      if before.owners[source] < 0 or frame.owners[source] >= 0 or len(options) != 1:
        continue
      if (source, *next(iter(options))) in previous:
        continue

      # 黄箭头画在起点和沿途的空格上。第一枚棋子处结束路径，守方留在原地也一样。
      route, visited, only_rails = [], {source}, True
      cell = source
      while len(directions.get(cell, ())) == 1:
        dx, dy = next(iter(directions[cell]))
        edge = _ARROW_NEIGHBORS.get((cell, dx, dy))
        if edge is None:
          break
        cell, rail = edge
        only_rails &= rail
        if cell in visited or (route and not only_rails):
          break
        route.append(cell)
        if before.owners[cell] >= 0 or frame.owners[cell] >= 0:
          if self._arrow_route_legal(source, route):
            destinations.add((source, cell))
          break
        visited.add(cell)
    return destinations

  def _arrow_route_legal(self, source, route):
    if len(route) == 1 or any(
      tuple(map(int, ray[: len(route)])) == tuple(route) for ray in RAIL_PATHS[source]
    ):
      return True
    kind = self.frame.kinds[source]
    if kind >= 0:
      return kind == ENGINEER
    if self.game is None:
      return True
    observed = judge.observe_for(self.game, self.viewer, history_limit=0)
    return bool(observed["piece_support"][source] & (1 << ENGINEER))

  def _events_between(self, frame, *, allow_stale_turn=False, arrow_only=False):
    before = self.frame
    alive_before = live_seats(before.owners)
    alive = live_seats(frame.owners)
    removed = alive_before - alive
    if alive - alive_before:
      return []
    removal_mask = sum(1 << seat for seat in removed)
    visible_turn = self.observed_turn(frame)
    actor = self.turn
    actors = [actor] if actor is not None else sorted(alive_before)
    baseline = tuple(owner if owner not in removed else -1 for owner in before.owners)
    displaced = {i for i, (old, new) in enumerate(zip(baseline, frame.owners)) if old != new}
    vanished = {
      i for i, (old, new) in enumerate(zip(before.owners, frame.owners)) if old >= 0 and old != new
    }
    old_flags, new_flags = self.visible_flags(before), self.visible_flags(frame)
    if not self.spectating and self.viewer in removed:
      # QQ can expose the partner's flag to an eliminated player. This change
      # in visibility does not mean the partner lost its commander in this move.
      partner = (self.viewer + 2) % 4
      if partner not in old_flags:
        new_flags.pop(partner, None)
    newly_revealed = {seat: cell for seat, cell in new_flags.items() if seat not in old_flags}
    new_sources = set(frame.yellow) - set(before.yellow)
    new_targets = set(frame.red) - set(before.red)
    candidates = []
    clean_exit = False
    if len(removed) == 1 and not displaced and not newly_revealed and actor is not None:
      resigned = next(iter(removed))
      on_turn = resigned == actor
      expected = next_seat(actor, self.direction, alive) if on_turn else actor
      if (
        visible_turn is None
        or visible_turn == expected
        or (allow_stale_turn and visible_turn == actor)
      ):
        clean_exit = True
        candidates.append(Event(resigned, removed=removal_mask, resigned=True))
        if on_turn and self._could_be_final_pass(resigned):
          candidates.append(Event(resigned, removed=removal_mask, passed=True))
    for player in actors:
      following = next_seat(player, self.direction, alive)
      if visible_turn is not None and visible_turn != following and not allow_stale_turn:
        continue
      if not displaced and not newly_revealed:
        rotated = visible_turn is not None and visible_turn == following and visible_turn != player
        if not removed and rotated:
          candidates.append(Event(player, removed=removal_mask, passed=True))
      sources = [i for i in vanished if before.owners[i] == player]
      if not sources:
        continue
      if self.game is not None:
        moves = [
          (int(a) // CELLS, int(a) % CELLS)
          for a in judge.reported_actions(self.game)
          if 0 <= int(a) < CELLS * CELLS
        ]
      else:
        masks = position_moves(np.asarray(before.owners, dtype=np.int16), player)
        moves = []
        for src in sources:
          kind = before.kinds[src]
          if kind not in (FLAG, MINE):
            moves.extend(
              (src, int(dst)) for dst in np.flatnonzero(masks[int(kind in (-1, ENGINEER)), src])
            )
      for src, dst in moves:
        if src not in sources or displaced - {src, dst}:
          continue
        # 整席退场、其他棋子原地不动时，需要这一步的动画来确认是否发生碰子。
        if clean_exit and src not in new_sources and dst not in new_targets:
          continue
        defender = before.owners[dst]
        dst_owner = frame.owners[dst]
        if frame.owners[src] >= 0:
          continue
        if defender < 0:
          outcomes = (QUIET,)
        else:
          outcomes = (ATTACKER, DEFENDER, BOTH)
          if self.game is None:
            attacker_kind = ENGINEER if self.engineer[src] else before.kinds[src]
            defender_kind = ENGINEER if self.engineer[dst] else before.kinds[dst]
            if attacker_kind >= 0 and defender_kind >= 0:
              outcomes = (int(COMBAT[attacker_kind, defender_kind]),)
        for outcome in outcomes:
          survivor = (
            player if outcome in (QUIET, ATTACKER) else defender if outcome == DEFENDER else -1
          )
          if dst_owner != (survivor if survivor not in removed else -1):
            continue
          if survivor == self.viewer:
            previous = before.kinds[src if survivor == player else dst]
            if previous >= 0 and frame.kinds[dst] >= 0 and previous != frame.kinds[dst]:
              continue
          casualties = {}
          if outcome in (DEFENDER, BOTH):
            casualties[player] = src
          if outcome in (ATTACKER, BOTH):
            casualties[defender] = dst
          if newly_revealed.keys() - casualties.keys():
            continue
          flags = dict(newly_revealed)
          if self.viewer in casualties and before.kinds[casualties[self.viewer]] == MARSHAL:
            if self.viewer in new_flags:
              flags[self.viewer] = new_flags[self.viewer]
          captured = False
          if defender in casualties and defender in removed:
            kind = before.kinds[dst]
            captured = (
              kind == FLAG
              if kind >= 0 or old_flags.get(defender) is not None
              else None
              if BOARD["terrain"][dst] == Terrain.HEADQUARTERS
              else False
            )
          candidates.append(
            Event(
              player,
              src,
              dst,
              outcome,
              tuple(flags.get(s, -1) for s in range(4)),
              removal_mask,
              captured,
            )
          )

    if self.game is not None and len(candidates) > 1:
      # 完整历史收紧了棋种和库存约束。先排除与可见战果不相容的走法，再看动画。
      candidates = [
        event for event in candidates if event.outcome == QUIET or self._native_captures(event)
      ]
    if self.game is not None and len(removed) == 2 and actor in removed:
      # QQ tests only the two fighters for immobility, defender first.
      defender = next(iter(removed - {actor}))
      supports = judge.observe_for(self.game, self.viewer, history_limit=0)["piece_support"]
      possible = []
      resolved = [
        replace(event, captured_flag=captured)
        for event in candidates if event.src >= 0 and before.owners[event.dst] == defender
        for captured in self._native_captures(event)
      ]
      for event in resolved:
        owners = np.array(before.owners, dtype=np.int16)
        owners[event.src] = -1
        if event.outcome == ATTACKER:
          owners[event.dst] = actor
        elif event.outcome == BOTH:
          owners[event.dst] = -1
        for seat in (defender, actor):
          if seat != defender or event.captured_flag is not True:
            moves = position_moves(owners, seat)
            mobile = False
            for cell in np.flatnonzero(owners == seat):
              origin = event.src if cell == event.dst and seat == actor else cell
              mask = int(supports[origin])
              movable = mask and not mask & ((1 << FLAG) | (1 << MINE))
              if movable and moves[int(mask == 1 << ENGINEER), cell].any():
                mobile = True
                break
            if mobile:
              break
          owners[owners == seat] = -1
        else:
          possible.append(event)
      candidates = possible
    if len(removed) == 1 and displaced and (len(candidates) > 1 or any(e.captured_flag is None for e in candidates)):
      # QQ clears the retired army in the combat frame. Reconstruct its squares
      # immediately after combat to check whether immobility explains the exit.
      retired = next(iter(removed))
      possible = []
      for event in candidates:
        if event.src < 0 or event.captured_flag is True:
          possible.append(event)
          continue
        owners = np.array(before.owners, dtype=np.int16)
        owners[event.src] = -1
        if event.outcome in (QUIET, ATTACKER):
          owners[event.dst] = event.actor
        elif event.outcome == BOTH:
          owners[event.dst] = -1
        moves = position_moves(owners, retired)
        for cell in np.flatnonzero(owners == retired):
          # The piece that has just moved is mobile by that very move, even if it never moved before.
          mover = cell == event.dst and event.actor == retired and event.outcome in (QUIET, ATTACKER)
          origin = event.src if mover else cell
          kind = before.kinds[origin]
          if (mover or self.moved[origin] or kind not in (-1, MINE, FLAG)) and moves[int(kind == ENGINEER), cell].any():
            if event.captured_flag is None and event.outcome == ATTACKER and event.dst in frame.red and event.src in frame.yellow:
              # The marked HQ capture removed an army with a provably mobile survivor.
              possible.append(replace(event, captured_flag=True))
            elif event.captured_flag is None:
              possible.append(event)
            break
        else:
          possible.append(event)
      if possible:
        candidates = possible
    if arrow_only or len(candidates) > 1:
      destinations = self._arrow_destinations(frame)
      routed = [event for event in candidates if (event.src, event.dst) in destinations]
      if routed:
        # 新红框若明确指向另一个候选，等下一帧确认，而不是任选一种信号。
        if any(event.dst in new_targets for event in candidates):
          return [event for event in routed if event.dst in new_targets]
        return routed
      if arrow_only:
        return []
    if len(candidates) <= 1:
      return candidates
    # 红框可能延续上一手。重用同一落点的红框时，需要这手的新路径共同确认。
    scores = []
    for event in candidates:
      source_marked = event.src in new_sources
      target_marked = event.dst in new_targets or (source_marked and event.dst in frame.red)
      scores.append(source_marked + target_marked)
    best = max(scores)
    return [event for event, score in zip(candidates, scores) if score == best]

  def _could_be_final_pass(self, seat):
    if self.game is not None:
      return self.passes[seat] == 1 and PASS_ACTION in judge.reported_actions(self.game)
    if self.opening_missing is not None:
      return self.passes[seat] <= 1
    return self.passes[seat] == 1 or not self.history_complete

  def _native_captures(self, event):
    options = judge.reported_move_options(self.game, action_id(event.src, event.dst))
    return {
      option["flag_captured"]
      for option in options
      if option["outcome"] == event.outcome
      and tuple(option["flag_cells"]) == event.flags
      and (event.captured_flag is None or option["flag_captured"] == event.captured_flag)
    }

  def _apply_native(self, event):
    if event.resigned:
      judge.report_resign(self.game, event.actor)
      self.search_trace = None
      return event
    if event.passed:
      removed = (
        event.removed & ~(1 << event.actor) if self.passes[event.actor] == 1 else event.removed
      )
      self._report_search_move(
        self.game, self.search_trace, PASS_ACTION, judge.report_pass, removed
      )
      return event
    action = action_id(event.src, event.dst)
    captured = event.captured_flag
    defender = self.frame.owners[event.dst]
    if captured is None:
      options = self._native_captures(event)
      if len(options) != 1:
        raise ValueError("无法区分夺旗与同时退场")
      captured = options.pop()
    removed = event.removed & ~(1 << defender) if captured else event.removed
    self._report_search_move(
      self.game,
      self.search_trace,
      action,
      judge.report_step,
      action,
      event.outcome,
      event.flags,
      captured,
      removed,
    )
    return replace(event, captured_flag=captured)

  def _flags_not_painted(self, event):
    # Two marshals removing each other show both flags, and QQ paints the flags after the pieces go.
    options = [
      tuple(option["flag_cells"])
      for option in judge.reported_move_options(self.game, action_id(event.src, event.dst))
      if option["outcome"] == event.outcome
    ]
    # Wait only when no option matches what is painted but one still extends it. QQ can paint one of
    # the two flags first (a, 2026-12-17 08:06), so a flagless option must not end the wait.
    return event.flags not in options and any(
      all(seen < 0 or seen == cell for seen, cell in zip(event.flags, cells)) for cells in options
    )

  def _remember(self, frame, event):
    self._flag_waits = 0
    if event.src >= 0:
      src, dst = event.src, event.dst
      if event.outcome in (QUIET, ATTACKER):
        before = np.asarray(self.frame.owners, dtype=np.int16)
        self.engineer[dst] = (
          self.engineer[src] or not position_moves(before, event.actor)[0, src, dst]
        )
        self.moved[dst] = True
        self.captures[dst] = self.captures[src] + int(event.outcome == ATTACKER)
      elif event.outcome == DEFENDER:
        self.captures[dst] += 1
    if event.passed and self.passes[event.actor] > 0:
      self.passes[event.actor] -= 1
    empty = np.asarray(frame.owners) < 0
    self.engineer[empty] = False
    self.moved[empty] = False
    self.captures[empty] = 0
    if event.src >= 0:
      self.quiet = self.quiet + 1 if event.outcome == QUIET else 0
    self.ply += 1
    self.revision += 1
    self.events.append(event)
    self.public_transitions.append((self.ply, event, self.frame.owners, frame.owners))
    if event.outcome == DEFENDER:
      self.last_defended_attack = (self.ply, event, self.frame.owners, frame.owners)
    if event.captured_flag is True and event.removed == 1 << self.viewer:
      self.last_own_flag_capture = (self.ply, event, self.frame.owners, frame.owners)
    self.event = event
    self.frame = frame
    if self.game is not None:
      self.turn = self.game.turn
    elif not event.resigned or event.actor == self.turn:
      self.turn = next_seat(event.actor, self.direction, live_seats(frame.owners))
    if self.first is None:
      self.first = event.actor

  def accept_public_reveal(self, frame, src, dst, outcome, flags):
    candidates = [event for event in self._events_between(frame)
                  if (event.src, event.dst, event.outcome) == (src, dst, outcome)
                  and all(cell < 0 or cell == flag for cell, flag in zip(event.flags, flags))]
    if len(candidates) != 1:
      return False
    event = replace(candidates[0], flags=flags)
    if event.captured_flag not in self._native_captures(event):
      return False
    try:
      event = self._apply_native(event)
    except ValueError:
      return False
    self._remember(frame, event)
    self.history_interrupted = False
    self.reason = "Retired seat recovered a verified public flag reveal"
    return True

  def accept_last_attack(self, frame, src, dst):
    """Verify a submitted attack when losing the attacker clears the whole local army."""
    before = self.frame
    if (self.game is None or before is None or self.turn != self.viewer or not frame.reliable
        or not (0 <= src < CELLS and 0 <= dst < CELLS)
        or before.owners[src] != self.viewer or before.owners[dst] not in ((self.viewer+1)%4, (self.viewer-1)%4)
        or self.observed_turn(frame) != next_seat(self.turn, self.direction, live_seats(frame.owners))
        or tuple(-1 if x == self.viewer else x for x in before.owners) != frame.owners):
      return False
    owners = np.asarray(before.owners, dtype=np.int16).copy()
    owners[src] = -1
    moves = position_moves(owners, self.viewer)
    for cell in np.flatnonzero(owners == self.viewer):
      kind = before.kinds[cell]
      if kind < 0 or (kind not in (MINE, FLAG) and moves[int(kind == ENGINEER), cell].any()):
        return False
    marked = replace(frame, red=(dst,), yellow=(src,), arrow_directions=())
    candidates = self._events_between(marked)
    if len(candidates) != 1 or (candidates[0].src, candidates[0].dst, candidates[0].outcome) != (src,dst,DEFENDER):
      return False
    return self.accept(marked)

  def accept_visible_exit(self, frame):
    """确认短暂可见的整席退场，并按正常流程提交一次事件。"""
    before = self.frame
    if (
      not frame.reliable
      or (not self.history_complete and self.opening_missing is None)
      or before is None
      or self.turn is None
      or self.observed_turn(frame) is None
    ):
      return False
    removed = live_seats(before.owners) - live_seats(frame.owners)
    if len(removed) != 1:
      return False
    seat = removed.pop()
    if before.owners.count(seat) < 2 or not _only_seat_left(before, frame, seat):
      return False

    # The board proves the exit by itself. QQ can redraw the previous move's red box in the same
    # frame (a, 2026-12-15 08:46); read as a new target it leaves no event that explains the frame.
    markers = {"red": before.red, "yellow": before.yellow}
    frame = replace(frame, **markers) if is_dataclass(frame) else type(frame)(**(vars(frame) | markers))
    candidates = self._events_between(frame)
    return len(candidates) == 1 and candidates[0].resigned and self.accept(frame)

  def accept_exit_then_move(self, frame, *, recover=True):
    """Split one seat's whole-army exit from the next seat's move when no frame came between them.

    a and b, 2026-12-17 02:46: the left army left and the right seat moved before a quiet frame.
    Neither tracker could explain both changes and both seats stalled for about three minutes.
    """
    before = self.frame
    if (not frame.reliable or self.game is None or before is None or self.turn is None
        or (not self.history_complete and self.opening_missing is None)):
      return False
    removed = live_seats(before.owners) - live_seats(frame.owners)
    if len(removed) != 1:
      return False
    seat = removed.pop()
    if before.owners.count(seat) < 2:
      return False
    owners = tuple(-1 if owner == seat else owner for owner in before.owners)
    kinds = tuple(-1 if owner == seat else kind for owner, kind in zip(before.owners, before.kinds))
    if owners == frame.owners:
      return False
    following = next_seat(seat, self.direction, live_seats(owners))
    changes = {"owners": owners, "kinds": kinds, "turn": following, "my_turn": following == self.viewer}
    middle = replace(before, **changes) if is_dataclass(before) else type(before)(**(vars(before) | changes))
    # A seat on its last pass can leave by passing or by resigning; keep both, as for a lone exit.
    if not self.accept_unclassified_exit(middle):
      candidates = self._events_between(middle)
      if len(candidates) != 1 or not candidates[0].resigned or not self.accept(middle):
        return False
    # The vanished army proves the exit on its own; if the move still cannot be read, the next frame
    # only has that one move left to explain.
    return self.accept(frame, recover=recover)

  def accept_unclassified_exit(self, frame):
    """Keep both public histories when a final pass looks identical to an on-turn resignation."""
    actor = self.turn
    if (not frame.reliable or self.game is None or self.frame is None or actor is None
        or self.passes[actor] != 1 or self.frame.owners.count(actor) < 2
        or actor in frame.owners or self.observed_turn(frame) != next_seat(
            actor, self.direction, live_seats(frame.owners))):
      return False
    if not _only_seat_left(self.frame, frame, actor):
      return False
    candidates = self._events_between(frame)
    if len(candidates) != 2 or {(e.passed, e.resigned) for e in candidates} != {(True, False), (False, True)}:
      return False
    event = next(e for e in candidates if e.passed)
    self._remember(frame, self._apply_native(event))
    self.unclassified_exits[self.ply] = actor
    self.history_interrupted = False
    self.reason = "整席退场已确认，最后一次跳过与主动退出均保留"
    return True

  def observation_variants(self):
    views = [self.observation()]
    for ply, actor in self.unclassified_exits.items():
      seat = (actor - self.viewer) % 4
      for base in tuple(views):
        remaining = base["pass_remaining"].copy()
        remaining[seat] = 1
        history = base["pass_history"].copy()
        slot = len(history) - 1 - (self.ply - ply)
        if slot >= 0:
          history[slot] = -1
        views.append(dict(base, pass_remaining=remaining, pass_history=history))
    return views

  def accept(self, frame, *, recover=False, arrow_only=False, confirmed_capture=None):
    """Return True for a committed frame. Give an unresolved transition time to settle."""
    if arrow_only and self.frame is None and self._setup_seen and self._exact_opening(frame):
      # The first mover can act within one frame of the opening (b, 2026-12-18 01:52). An exact
      # four-seat deployment with a known turn cannot be a half-drawn move, so it needs no settling.
      arrow_only = False
    if arrow_only and (
      self.frame is None
      or self.awaiting_first_turn
      or self.turn is None
      or (observed := self.observed_turn(frame)) is None
      or observed == self.turn
      or self.frame.owners == frame.owners
      or not getattr(frame, "arrow_directions", ())
    ):
      return False
    self.recovered_opening = None
    self.recovered_opening_intermediate = None
    previous_event = self.event
    if not self._accept(frame, recover=recover, arrow_only=arrow_only, confirmed_capture=confirmed_capture):
      if arrow_only or self.history_interrupted:
        self.event = previous_event
      return False
    self._raw_spectator_frame = frame if self.spectating else None
    if self.event is not None and self.history_interrupted:
      self.history_interrupted = False
      self.reason = (
        "从开局重建"
        if self.opening_missing is None
        else f"由开局第 {self.opening_missing} 手后的画面接入"
      )
    return True

  def _capture_before_next_move(self, frame):
    """The board right after a capture that retired one army, when the frame already shows the next move."""
    before, actor = self.frame, self.turn
    remaining = live_seats(frame.owners)
    retired = live_seats(before.owners) - remaining
    if len(retired) != 1 or actor not in remaining:
      return None
    loser = next(iter(retired))
    second = next_seat(actor, self.direction, remaining)
    if second is None or second == actor:
      return None
    src = [i for i in range(CELLS) if before.owners[i] == actor and frame.owners[i] != actor]
    dst = [i for i in range(CELLS) if before.owners[i] == loser and frame.owners[i] == actor]
    if len(src) != 1 or len(dst) != 1:
      return None
    owners = [x if x != loser else -1 for x in before.owners]
    kinds = [k if o >= 0 else -1 for o, k in zip(owners, before.kinds)]
    owners[dst[0]] = actor
    kinds[dst[0]] = frame.kinds[dst[0]] if frame.kinds[dst[0]] >= 0 else before.kinds[src[0]]
    owners[src[0]], kinds[src[0]] = -1, -1
    changes = [i for i in range(CELLS) if owners[i] != frame.owners[i]]
    lifted = [i for i in changes if owners[i] == second and frame.owners[i] != second]
    # Only the next player's single move, lifted or landed, may separate the two boards.
    if len(lifted) != 1 or len(changes) > 2:
      return None
    return replace(before, owners=tuple(owners), kinds=tuple(kinds), turn=second,
                   my_turn=second == self.viewer, yellow=(src[0],), red=(dst[0],), arrow_directions=())

  def _missing_quiet_frame(self, frame):
    before = self.frame
    alive = live_seats(before.owners)
    remaining = live_seats(frame.owners)
    if len(alive - remaining) == 2 and self.turn in alive - remaining:
      # A flag capture can retire both fighters before QQ paints the next quiet move.
      second = next_seat(self.turn, self.direction, remaining)
      if second is None or self.observed_turn(frame) != next_seat(second, self.direction, remaining):
        return None
      owners = tuple(x if x in remaining else -1 for x in before.owners)
      changes = [i for i in range(CELLS) if owners[i] != frame.owners[i]]
      if len(changes) != 2 or {(owners[i], frame.owners[i]) for i in changes} != {(second, -1), (-1, second)}:
        return None
      src = next(i for i in changes if owners[i] == second)
      dst = next(i for i in changes if frame.owners[i] == second)
      moves = position_moves(np.array(owners, dtype=np.int16), second)
      if not moves[int(before.kinds[src] in (-1, ENGINEER)), src, dst]:
        return None
      kinds = tuple(k if o >= 0 else -1 for o, k in zip(owners, before.kinds))
      return replace(before, owners=owners, kinds=kinds,
                     turn=second, my_turn=second == self.viewer, yellow=(), red=(), arrow_directions=())
    second = next_seat(self.turn, self.direction, alive)
    if second == self.turn or self.observed_turn(frame) != next_seat(second, self.direction, alive):
      return None
    changes = [i for i in range(CELLS) if before.owners[i] != frame.owners[i]]
    if len(changes) == 3:
      # The next seat attacked the piece that had just moved and lost; only its attacker vanished
      # (b, 2026-12-17 07:06). The judge still checks both steps.
      src = [i for i in changes if before.owners[i] == self.turn and frame.owners[i] == -1]
      dst = [i for i in changes if before.owners[i] == -1 and frame.owners[i] == self.turn]
      lost = [i for i in changes if before.owners[i] == second and frame.owners[i] == -1]
      if len(src) != 1 or len(dst) != 1 or len(lost) != 1 or lost[0] not in frame.yellow:
        return None
      owners, kinds = list(before.owners), list(before.kinds)
      owners[dst[0]], kinds[dst[0]] = owners[src[0]], kinds[src[0]]
      owners[src[0]], kinds[src[0]] = -1, -1
      return replace(before, owners=tuple(owners), kinds=tuple(kinds), turn=second,
                     my_turn=second == self.viewer, yellow=(), red=(), arrow_directions=())
    if len(changes) != 4:
      return None
    moves = []
    for player in (self.turn, second):
      src = [i for i in changes if before.owners[i] == player and frame.owners[i] == -1]
      dst = [i for i in changes if before.owners[i] == -1 and frame.owners[i] == player]
      if len(src) != 1 or len(dst) != 1:
        return None
      moves.append((src[0], dst[0]))
    (src, dst), (last_src, last_dst) = moves
    if last_src not in frame.yellow or last_dst not in frame.red:
      return None
    owners, kinds = list(before.owners), list(before.kinds)
    owners[dst], kinds[dst] = owners[src], kinds[src]
    owners[src], kinds[src] = -1, -1
    if not position_moves(np.asarray(owners, dtype=np.int16), second)[int(kinds[last_src] in (-1, ENGINEER)), last_src, last_dst]:
      return None
    return replace(before, owners=tuple(owners), kinds=tuple(kinds), turn=second,
                   my_turn=second == self.viewer, yellow=(), red=(), arrow_directions=())

  def _accept(self, frame, *, recover, arrow_only, confirmed_capture):
    self.event = None
    early_step = self._early_opening_step(frame) if self.ply < EARLY_OPENING_LIMIT else None
    if self.frame is None:
      if early_step is not None:
        return self._lose_history(frame, "开局已有走法，尚未读到起点", recover)
      opening, layout = self._opening(frame)
      if opening:
        self.reset()
        self._start(frame, layout)
      else:
        if self.strict_history and self._setup_seen:
          return self._lose_history(frame, "已识别布阵，但未读到完整开局", recover)
        self._break_history(frame, "中盘接入，开局历史缺失")
      return True

    before = self.frame
    if self.strict_history and self._awaiting_first_turn:
      opening, layout = self._opening(frame)
      if not opening or early_step is not None:
        if self._recover_first_quiet(frame):
          return True
        return self._lose_history(frame, "未确认首轮，棋盘已经变化", recover)
      self._start(frame, layout)
      return True
    if (
      early_step is not None
      and early_step - self.ply > 1
      and (self.history_complete or self.opening_missing is not None)
    ):
      if self.ply == 0 and early_step == 2 and self.accept_two_opening_quiets(frame):
        return True
      return not arrow_only and self._lose_history(frame, "开局有多手未收到画面", recover)
    if any(frame.owners.count(seat) > before.owners.count(seat) for seat in range(4)):
      opening, layout = self._opening(frame)
      if opening:
        if arrow_only:
          return False
        self.reset()
        self._start(frame, layout)
        return True
    kinds = list(frame.kinds)
    for seat, cell in self.visible_flags(before).items():
      if (seat != self.viewer or self.spectating) and frame.owners[cell] == seat:
        kinds[cell] = FLAG
    if tuple(kinds) != frame.kinds:
      frame = replace(frame, kinds=tuple(kinds))
    observed = self.observed_turn(frame)
    unchanged = before.owners == frame.owners
    rotated = observed is not None and self.turn is not None and observed != self.turn
    if unchanged and not rotated:
      if not self.spectating and any(
        before.kinds[i] != frame.kinds[i]
        for i, owner in enumerate(frame.owners)
        if owner == self.viewer
      ):
        return self._lose_history(frame, "未确认本席棋种变化", False)
      if self.game is not None and frame.kinds != before.kinds:
        if self.strict_history:
          return self._lose_history(frame, "棋种更新尚未与走法核对", recover)
        if not recover:
          return False
        self.game = None
        self.history_complete = False
        self.reason = "亮旗晚于碰子画面，后续按可见盘面追踪"
        self.revision += 1
      if self.game is None and self.ply == 0 and self.first is None and observed is not None:
        opening, layout = self._opening(frame)
        if opening:
          self._start(frame, layout)
      self.frame = frame
      if self.game is None and observed is not None:
        self.turn = observed
        if self.first is None:
          self.first = observed
      return True
    source_in_transit = False
    if self.strict_history and self.turn is not None:
      # QQ can hide the moving piece during selection or travel before painting its destination.
      # A whole-seat removal still goes through the ordinary resignation rules.
      changes = [i for i, old in enumerate(before.owners) if old != frame.owners[i]]
      source_in_transit = (
        len(changes) == 1 and before.owners[changes[0]] == self.turn
        and frame.owners[changes[0]] == -1 and self.turn in frame.owners
      )
      if recover and source_in_transit:
        # QQ can mark a landing cell before repainting it, including during combat.
        source_in_transit = (
          observed in (None, self.turn) and changes[0] in frame.yellow
          and any(before.owners[cell] in (-1, (self.turn + 1) % 4, (self.turn - 1) % 4)
                  for cell in set(frame.red) - set(before.red))
        )
      if source_in_transit and observed in (None, self.turn):
        return False
    if recover and self.game is not None and getattr(frame, "reliable", False) and self.turn is not None:
      middle = self._missing_quiet_frame(frame)
      if middle is not None:
        # Each transition still passes the native judge and updates the search trace.
        self._accept(middle, recover=False, arrow_only=False, confirmed_capture=None)
    if recover and not arrow_only and getattr(frame, "reliable", False) and self.turn is not None:
      middle = self._capture_before_next_move(frame)
      # QQ's exit notice hid the capture frame. Accept it alone, then read this frame as the next move.
      if middle is not None and len(self._events_between(middle)) == 1 and self._accept(
        middle, recover=False, arrow_only=False, confirmed_capture=None
      ):
        return self._accept(frame, recover=recover, arrow_only=False, confirmed_capture=confirmed_capture)
    candidates = self._events_between(frame, arrow_only=arrow_only)
    if (
      not candidates
      and recover
      and not arrow_only
      and not unchanged
      and self.turn is not None
      and (not self.strict_history or observed == self.turn)
    ):
      # 棋盘已明确变化，计时器可能仍在显示上一手。用裁判与可见落点核对。
      candidates = self._events_between(frame, allow_stale_turn=True)
    if len(candidates) != 1:
      if arrow_only or source_in_transit:
        return False
      return self._lose_history(frame, "这一步无法唯一还原", recover)
    event = candidates[0]
    if event.captured_flag is None and (event.actor, event.src, event.dst) == confirmed_capture:
      event = replace(event, captured_flag=True)
    if self.strict_history and event.outcome == DEFENDER:
      # 碰子动画先移走进攻方，目标格可能仍画着防守方。下一席计时出现再确认败子。
      following = next_seat(event.actor, self.direction, live_seats(frame.owners))
      if observed != following:
        if recover:
          return self._lose_history(frame, "等待碰子动画结束及下一席计时", recover)
        return False
    if (
      self.game is not None and event.outcome == BOTH and self._flag_waits < 60
      and self._flags_not_painted(event)
    ):
      # Give QQ time to paint the flags instead of calling the move unreadable.
      self._flag_waits += 1
      return False
    if self.game is not None:
      try:
        event = self._apply_native(event)
      except ValueError as error:
        if arrow_only or source_in_transit:
          return False
        return self._lose_history(frame, f"裁判无法接受画面变化：{error}", recover)
    self._remember(frame, event)
    return True

  def observation(self):
    """Return the canonical OBS, plus optional full opening reconstruction in self.game."""
    if self.game is not None:
      return judge.observe_for(
        self.game, self.viewer, history_limit=self.history_length, canonical=True
      )
    frame = self.frame
    cells = np.full((CELLS, 8), -1, dtype=np.int16)
    cells[:, 0] = BOARD["terrain"]
    cells[:, 6:8] = BOARD["coordinates"]
    support = np.zeros(CELLS, dtype=np.uint16)
    own = self.viewer
    flags = self.visible_flags(frame)
    for i, (owner, kind) in enumerate(zip(frame.owners, frame.kinds)):
      if owner < 0:
        continue
      cell = self.to_canonical[i]
      private = kind if owner == own and not self.spectating else -1
      known = (
        FLAG if private < 0 and flags.get(owner) == i else ENGINEER if self.engineer[i] else -1
      )
      cells[cell, 1:6] = (owner - own) % 4, private, known, self.moved[i], self.engineer[i]
      if private >= 0 or known >= 0 or self.engineer[i]:
        support[cell] = 1 << (max(private, known) if max(private, known) >= 0 else ENGINEER)
      else:
        candidates = (1 << KINDS) - 1
        if self.moved[i] or i // 30 != owner or i % 30 < 20:
          candidates ^= 1 << MINE
        if self.moved[i] or i // 30 != owner or BOARD["terrain"][i] != Terrain.HEADQUARTERS:
          candidates ^= 1 << FLAG
        support[cell] = candidates
    history = np.full((self.history_length, 10), -1, dtype=np.int16)
    pass_history = np.full(self.history_length, -1, dtype=np.int8)
    seats = [(own + i) % 4 for i in range(4)]
    alive = live_seats(frame.owners)
    for i, event in enumerate(self.events, self.history_length - len(self.events)):
      actor = (event.actor - own) % 4
      move = [self.to_canonical[cell] if cell >= 0 else -1 for cell in (event.src, event.dst)]
      flags = [self.to_canonical[event.flags[s]] if event.flags[s] >= 0 else -1 for s in seats]
      removed = sum(((event.removed >> s) & 1) << j for j, s in enumerate(seats))
      history[i] = (actor, *move, event.outcome, *flags, removed, -1)
      if event.passed:
        pass_history[i] = actor
    # 此网络要求首席为有效编号。中盘接入用最先看到的席位作为近似。
    first = (self.first - own) % 4 if self.first is not None else 0
    turn = (self.turn - own) % 4 if self.turn is not None else -1
    status = np.asarray(
      (0, turn, self.ply, self.quiet, 0, -1, *(s in alive for s in seats), len(self.events), first),
      dtype=np.int32,
    )
    return {
      "cells": cells,
      "history": history,
      "global": status,
      "piece_support": support,
      "capture_counts": self.captures[self.to_absolute],
      "pass_history": pass_history,
      "pass_remaining": self.passes[seats],
    }

  def spectator_observation(self, *, require_own_turn=True):
    """仅为分析使用观战画面上看得见的本席棋种。"""
    frame = self._raw_spectator_frame
    if (
      not self.spectating
      or self.history_interrupted
      or frame is None
      or self.turn is None
      or self.turn < 0
      or require_own_turn
      and self.turn != self.viewer
      or frame.turn not in (None, self.turn)
    ):
      return None

    own = np.flatnonzero(np.asarray(frame.owners) == self.viewer)
    kinds = np.asarray(frame.kinds, dtype=np.int16)[own]
    if not len(own) or not ((0 <= kinds) & (kinds < KINDS)).all():
      return None
    if (np.bincount(kinds, minlength=KINDS) > INVENTORY).any():
      return None

    view = self.observation()
    canonical = self.to_canonical[own]
    view["cells"][canonical, 2] = kinds
    view["piece_support"][canonical] = np.left_shift(np.uint16(1), kinds)
    return view


def _only_seat_left(before, frame, seat):
  """True when the frame differs from before only by seat's army leaving the board.

  Only a revealed flag may fade: QQ can stop drawing it, which reads as an unknown kind on a square
  whose owner is unchanged
  (a, 2026-12-17 14:23: the partner's flag faded as the right seat left, and the exit stalled).
  """
  for old_owner, old_kind, owner, kind in zip(before.owners, before.kinds, frame.owners, frame.kinds):
    if old_owner == seat:
      if (owner, kind) != (-1, -1):
        return False
    elif owner != old_owner or (kind != old_kind and not (old_kind == FLAG and kind == -1)):
      return False
  return True
