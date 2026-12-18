"""局面评估的更新、视图标签和胜和负概率条。"""

from concurrent.futures import ThreadPoolExecutor

_COLORS = ("#37c495", "#b9c5d4", "#ef7777")


def draw_outcome_bar(canvas, x, y, width, height, outcome):
  """按胜、和、负的顺序绘制模型概率，输入沿用模型的负、和、胜顺序。"""
  _, draw, win = outcome
  left = x
  ends = (x + round(width * win), x + round(width * (win + draw)), x + width)
  for right, color in zip(ends, _COLORS):
    if right > left:
      canvas.create_rectangle(left, y, right, y + height, fill=color, outline="")
    left = right


class PositionEvaluation:
  """复用己方回合的价值头，其他回合只在后台评估最新确认的 OBS。"""

  def __init__(self):
    self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qq-evaluation")
    self._job = None
    self._requested = None
    self._latest = None

  def reset(self):
    if self._job is not None:
      self._job[2].cancel()
    self._job = self._requested = self._latest = None

  def poll(self):
    if self._job is None or not self._job[2].done():
      return
    key, step, result = self._job
    self._job = None
    try:
      analysis = result.result()
    except (ValueError, RuntimeError) as error:
      print(f"OBS 第 {step} 手 · 局面评估失败 · {error}", flush=True)
      return
    if key == self._requested and analysis.outcome is not None:
      self._latest = key, step, analysis.outcome

  def observe(self, key, step, analysis, position, infer, direction):
    if key == self._requested:
      return
    if analysis is not None:
      self._requested = key
      if analysis.outcome is not None:
        self._latest = key, step, analysis.outcome
    elif self._job is None:
      observation = position()
      if observation is not None:
        self._requested = key
        self._job = key, step, self._executor.submit(infer, observation, direction=direction)

  def view(self, key, *, step, side):
    if self._latest is None or self._latest[1] > step:
      return f"{side}模型估计 · 等待可评估的盘面", None
    evaluated, estimate_step, outcome = self._latest
    return evaluation_text(outcome, estimate_step, side, recent=evaluated != key), outcome

  def close(self):
    self._executor.shutdown(wait=False, cancel_futures=True)


def evaluation_text(outcome, step, side, *, recent=False):
  loss, draw, win = outcome
  title = f"{side}{'最近估计' if recent else '模型估计'}"
  return f"{title} · OBS {step}\n胜 {win:.0%}     和 {draw:.0%}     负 {loss:.0%}"
