"""将 QQ 画面重建的四暗观测交给 DeepJunqi 行棋策略。"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from junqi import CELLS, PASS_ACTION, SEATS, Kind, position_moves
from junqi.agent import (
  CheckpointPolicy,
  _four_dark_mirror,
  _mirror_four_dark_observation,
  analyze_policy,
  four_dark_policy_inputs,
  softmax,
)
from junqi.search import BeliefSampler, SearchPolicy


@dataclass(frozen=True, slots=True)
class Suggestion:
  action: int
  src: int | None
  dst: int | None
  probability: float
  score: float


@dataclass(frozen=True, slots=True)
class Analysis:
  moves: tuple[Suggestion, ...]
  outcome: tuple[float, float, float] | None
  pass_probability: float | None
  root_logits: tuple[float, ...] | None = field(default=None, repr=False, compare=False)


class LiveSearch:
  """后台搜索同一份已确认盘面，只交付仍对应当前盘面的结果。"""

  def __init__(self, inference):
    self.inference = inference
    self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qq-search")
    self._job = None
    self._result = None

  def update(self, key, tracker, prior, top):
    if self._job is not None and self._job[1].done():
      prepared_key, future = self._job
      self._job = None
      if prepared_key == key:
        try:
          analysis, note = future.result()
        except (OSError, ValueError, RuntimeError) as error:
          print(f"OBS ply {tracker.ply} - Search failed - {ascii(str(error))}", flush=True)
          analysis, note = prior, "搜索失败 · 使用模型首选"
        self._result = key, analysis, note
    if prior is None or tracker.game is None or tracker.search_trace is None:
      return prior, False, "当前 OBS 未提供完整搜索信息" if prior is not None else ""
    if self._result is not None and self._result[0] == key:
      return self._result[1], False, self._result[2]
    if self._job is None:
      state = self.inference.search_state(tracker.game, tracker.search_trace)
      job = self._executor.submit(self.inference.search, state, prior, top)
      self._job = key, job
    return Analysis((), prior.outcome, None), True, "CUDA 搜索中"

  def close(self):
    self._executor.shutdown(wait=False, cancel_futures=True)


def _board_actions(observation):
  cells = observation["cells"]
  owners, kinds = cells[:, 1:3].T
  own = owners == 0
  if (kinds[own] < 0).any():
    raise ValueError("Some pieces belonging to this seat could not be identified")
  mobile = own & (kinds != Kind.MINE) & (kinds != Kind.FLAG)
  reachable = position_moves(owners, 0)
  destinations = reachable[(kinds == Kind.ENGINEER).astype(np.intp), np.arange(CELLS)]
  return np.flatnonzero(destinations & mobile[:, None]).astype(np.int32)


class Inference:
  """返回本席朝北的原始格点编号和负、和、胜概率。"""

  def __init__(
    self, checkpoint, device="auto", *, search=False, cuda_search_library=None, precision="fp32",
    belief_weights=None, search_options=None,
  ):
    import torch

    if device == "auto":
      device = "cuda" if torch.cuda.is_available() else "cpu"
    self.policy = CheckpointPolicy(checkpoint, device=device, greedy=True, precision=precision)
    self.device = self.policy.device
    self.history_length = self.policy.history_length
    if search and torch.device(self.device).type != "cuda":
      raise ValueError("QQ search requires a CUDA device")
    self.searcher = (
      SearchPolicy(
        self.policy,
        rollouts=64,
        depth=8,
        worlds=8,
        max_candidates=8,
        batch_size=32,
        greedy=True,
        belief=BeliefSampler.load(belief_weights, self.device, precision=precision) if belief_weights else None,
        # Only DeepJunqi builds with the native CUDA rollout accept this; leave it out otherwise.
        **({"cuda_library": cuda_search_library} if cuda_search_library is not None else {}),
        **(search_options or {}),
      )
      if search
      else None
    )

  def search_state(self, game, trace):
    searcher = getattr(self, "searcher", None)
    history = getattr(searcher, "history_length", self.history_length)
    return trace.state(game, *four_dark_policy_inputs(game, history))

  def search(self, state, prior, top):
    distribution, record = self.searcher.distribution(
      state, np.random.default_rng(), root_logits=prior.root_logits
    )
    if not record["searched"]:
      if reason := record.get("fallback_reason"):
        print(f"OBS ply {record['ply']} - CUDA rollout replay failed - {ascii(str(reason))}", flush=True)
        return prior, "CUDA 模拟复盘未通过 · 使用模型首选"
      if record.get("quiet_skip"):
        return prior, "静默盘面 · 使用模型首选"
      return prior, "模型首选 · 当前盘面无需搜索" if record["candidates"] == 1 else (
        "搜索未找到相容局面 · 使用模型首选"
      )
    actions = state.step_actions
    order = np.argsort(-distribution, kind="stable")
    moves = []
    for index in order[distribution[order] > 0][:top]:
      action = int(actions[index])
      probability = float(distribution[index])
      src, dst = (None, None) if action == PASS_ACTION else divmod(action, CELLS)
      moves.append(Suggestion(action, src, dst, probability, float(np.log(probability))))
    passes = distribution[actions == PASS_ACTION]
    rollout_backend = record.get("backend") == "cuda"
    backend = "CUDA rollout" if rollout_backend else "CUDA evaluation"
    rollouts, seconds = record["rollouts"], record["seconds"]
    print(f"OBS ply {record['ply']} - {backend} search - {rollouts} simulations in {seconds:.2f}s", flush=True)
    note = f"{'CUDA 模拟' if rollout_backend else 'CUDA 估值'}搜索首选 · {rollouts} 次模拟 · {seconds:.2f} 秒"
    return Analysis(tuple(moves), prior.outcome, float(passes[0]) if passes.size else None), note

  def analyze_game(self, game, *, allow_pass=True, top=3):
    """使用裁判构造本席 OBS 和候选动作，遵循项目的逆时针镜像约定。"""
    if game.done:
      return Analysis((), None, None)
    view, model_actions, actions = four_dark_policy_inputs(game, self.history_length)
    if not allow_pass:
      keep = actions != PASS_ACTION
      model_actions, actions = model_actions[keep], actions[keep]
    retain_logits = allow_pass and getattr(self, "searcher", None) is not None
    return self._score(view, model_actions, actions, top, retain_logits=retain_logits)

  def analyze(self, observation, *, direction=1, allow_pass=True, legal_actions=None, top=3):
    """对已经转换到本席朝北、顺时针编号的画面观测推理。"""
    if direction not in (-1, 1):
      raise ValueError("Turn direction must be 1 or -1")
    if observation["global"][4]:
      return Analysis((), None, None)
    if not np.array_equal(observation["global"][:2], [0, 0]):
      raise ValueError("Move inference requires an observation from this seat on its turn")
    quotas = observation.get("pass_remaining")
    can_pass = allow_pass and quotas is not None and quotas[0] > 0
    actions = (
      _board_actions(observation)
      if legal_actions is None
      else np.asarray(legal_actions, dtype=np.int32)
    )
    if can_pass and legal_actions is None:
      actions = np.append(actions, np.int32(PASS_ACTION))
    if not can_pass:
      actions = actions[actions != PASS_ACTION]
    if direction == 1:
      return self._score(observation, actions, actions, top)

    cells, seats, masks = _four_dark_mirror()
    model_actions = actions.copy()
    moves = actions != PASS_ACTION
    model_actions[moves] = cells[actions[moves] // CELLS] * CELLS + cells[actions[moves] % CELLS]
    order = np.argsort(model_actions, kind="stable")
    mirrored = _mirror_four_dark_observation(observation, cells, seats, masks)
    return self._score(mirrored, model_actions[order], actions[order], top)

  def evaluate(self, observation, *, direction):
    """Estimate the viewer's team result without suggesting a move."""
    if direction not in (-1, 1):
      raise ValueError("Turn direction must be 1 or -1")
    status = observation["global"]
    if status[4]:
      return Analysis((), None, None)
    if status[0] != 0 or not 0 <= status[1] < SEATS:
      raise ValueError("Evaluation requires an observation oriented north with a known turn")
    owners, kinds = observation["cells"][:, 1:3].T
    own = owners == 0
    if not own.any() and status[6]:
      return Analysis((), None, None)
    if (kinds[own] < 0).any():
      raise ValueError("Some pieces belonging to this seat could not be identified")
    if direction == -1:
      observation = _mirror_four_dark_observation(observation, *_four_dark_mirror())
    empty = np.empty(0, dtype=np.int32)
    return self._score(observation, empty, empty, 0, evaluate_empty=True)

  def _score(self, view, model_actions, actions, top, *, evaluate_empty=False, retain_logits=False):
    if not len(actions) and not evaluate_empty:
      return Analysis((), None, None)
    scores, probabilities, value = analyze_policy(
      self.policy, view, model_actions, np.array([0, len(model_actions)])
    )
    order = np.argsort(-scores, kind="stable")[:top]
    suggestions = []
    for index in order:
      action = int(actions[index])
      src, dst = (None, None) if action == PASS_ACTION else divmod(action, CELLS)
      suggestions.append(
        Suggestion(action, src, dst, float(probabilities[index]), float(scores[index]))
      )
    outcome = None
    if value is not None and value.ndim == 2:
      loss, draw, win = softmax(value[0])
      outcome = (float(loss), float(draw), float(win))
    pass_candidates = probabilities[actions == PASS_ACTION]
    pass_probability = float(pass_candidates[0]) if pass_candidates.size else None
    logits = tuple(map(float, scores)) if retain_logits else None
    return Analysis(tuple(suggestions), outcome, pass_probability, logits)

  def evaluate_variants(self, views, *, direction):
    values = [self.evaluate(view, direction=direction).outcome for view in views]
    outcome = None if any(v is None for v in values) else tuple(np.mean(values, axis=0))
    return Analysis((), outcome, None)

  def analyze_variants(self, views, legal, *, direction):
    # The surviving seats have identical legal moves in every possible history.
    results = [self.analyze(view, direction=direction, legal_actions=legal, top=len(legal))
               for view in views]
    if not legal or any(not result.moves for result in results):
      return Analysis((), None, None)
    distributions = [{move.action: move for move in result.moves} for result in results]
    common = set.intersection(*(set(moves) for moves in distributions))
    if not common:
      return Analysis((), None, None)
    probabilities = {a: float(np.mean([moves[a].probability for moves in distributions])) for a in common}
    action = max(sorted(common), key=probabilities.get)
    move = distributions[0][action]
    p = probabilities[action]
    choice = Suggestion(action, move.src, move.dst, p, float(np.log(max(p, 1e-30))))
    values = [result.outcome for result in results]
    outcome = None if any(v is None for v in values) else tuple(np.mean(values, axis=0))
    return Analysis((choice,), outcome, probabilities.get(PASS_ACTION))
