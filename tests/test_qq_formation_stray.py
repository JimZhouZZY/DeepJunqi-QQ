"""An interrupted formation change leaves one piece selected in QQ. The next change must clear it."""

from types import SimpleNamespace

import pytest
from junqi import deployment_mask, judge

from deepjunqi_qq.formation import _DEPLOYMENT, FormationChange

CELLS = _DEPLOYMENT[2]


class Setup:
  """QQ's setup board: a click selects, a second click on that piece clears, another piece swaps if legal."""

  def __init__(self, layout, selected=None):
    self.layout, self.selected, self.pointer, self.ticks, self.clicks = list(layout), selected, None, 0, []

  def frame(self):
    self.ticks += 1
    owners, kinds = [-1] * 129, [-1] * 129
    for cell, kind in zip(CELLS, self.layout):
      owners[cell], kinds[cell] = 2, kind
    if self.selected is not None and self.ticks % 2:
      owners[self.selected] = kinds[self.selected] = -1
    return SimpleNamespace(
      owners=tuple(owners), kinds=tuple(kinds), setup_editable=True, selected=None, points=tuple(range(129))
    )

  def click(self, cell):
    self.clicks.append(cell)
    if self.selected is None:
      self.selected = cell
    elif self.selected == cell:
      self.selected = None
    else:
      first, second = CELLS.index(self.selected), CELLS.index(cell)
      swapped = list(self.layout)
      swapped[first], swapped[second] = swapped[second], swapped[first]
      try:
        deployment_mask(2, tuple(swapped))
      except ValueError:
        return True
      self.layout, self.selected = swapped, None
    return True

  def move(self, cell):
    self.pointer = cell
    return True


def run(board, target, seconds=60.0):
  change = FormationChange(tuple(board.layout), target, 0.0)
  now = 0.0
  while not change.done and now < seconds:
    now += 0.13
    change.advance(board.frame(), now, board.click, board.move, lambda cell: board.pointer == cell)
  return change


def layouts():
  original, target = (tuple(map(int, layout)) for layout in (judge.random_layouts(seed=29)[2], judge.random_layouts(seed=42)[2]))
  return original, target


def test_clean_board_reaches_the_target():
  original, target = layouts()
  board = Setup(original)
  change = run(board, target)
  assert change.reason == "layout_verified" and tuple(board.layout) == target


@pytest.mark.parametrize("slot", range(25))
def test_stray_selection_is_cleared_before_the_first_swap(slot):
  original, target = layouts()
  board = Setup(original, selected=CELLS[slot])
  change = run(board, target)
  assert change.reason == "layout_verified" and tuple(board.layout) == target
  assert board.selected is None
