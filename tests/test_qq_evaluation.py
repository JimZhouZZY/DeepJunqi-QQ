"""验证估值更新与胜和负比例条的展示。"""

from concurrent.futures import Future
from types import SimpleNamespace

from deepjunqi_qq import evaluation
from deepjunqi_qq.inference import Analysis


def test_outcome_bar_is_proportional_in_win_draw_loss_order():
  rectangles = []
  canvas = SimpleNamespace(
    create_rectangle=lambda *args, **kwargs: rectangles.append((args, kwargs))
  )
  evaluation.draw_outcome_bar(canvas, 4, 8, 100, 7, (0.25, 0.10, 0.65))
  assert [coords for coords, _ in rectangles] == [
    (4, 8, 69, 15),
    (69, 8, 79, 15),
    (79, 8, 104, 15),
  ]
  assert [style["fill"] for _, style in rectangles] == ["#37c495", "#b9c5d4", "#ef7777"]
  rectangles.clear()
  evaluation.draw_outcome_bar(canvas, 0, 0, 90, 7, (0.0, 1.0, 0.0))
  assert [coords for coords, _ in rectangles] == [(0, 0, 90, 7)]


def test_position_evaluation_uses_confirmed_steps_and_drops_old_game_work(monkeypatch):
  submitted = []

  def submit(infer, observation, *, direction):
    future = Future()
    future.set_running_or_notify_cancel()
    submitted.append((infer, observation, direction, future))
    return future

  monkeypatch.setattr(
    evaluation, "ThreadPoolExecutor", lambda **kwargs: SimpleNamespace(submit=submit)
  )
  estimates = evaluation.PositionEvaluation()
  own = Analysis((), (0.15, 0.15, 0.70), None)
  other = Analysis((), (0.30, 0.10, 0.60), None)
  board = object()

  def infer(*args, **kwargs):
    return other

  estimates.observe(17, 8, own, lambda: board, infer, -1)
  assert not submitted
  text, outcome = estimates.view(17, step=8, side="我方")
  assert "模型估计 · OBS 8" in text and outcome == own.outcome

  estimates.observe(18, 9, None, lambda: board, infer, -1)
  estimates.observe(19, 10, None, lambda: board, infer, -1)
  assert len(submitted) == 1 and submitted[0][:3] == (infer, board, -1)
  text, outcome = estimates.view(18, step=9, side="我方")
  assert "最近估计 · OBS 8" in text and outcome == own.outcome

  submitted[0][3].set_result(other)
  estimates.poll()
  assert "模型估计 · OBS 9" in estimates.view(18, step=9, side="我方")[0]
  assert "最近估计 · OBS 9" in estimates.view(None, step=9, side="我方")[0]
  estimates.observe(19, 10, None, lambda: board, infer, -1)
  assert len(submitted) == 2
  estimates.reset()
  submitted[1][3].set_result(other)
  estimates.poll()
  assert estimates.view(None, step=0, side="我方")[1] is None
