"""Read-only diagnostics for room pictures, without logging player identifiers."""

import json

import numpy as np
from PIL import Image

from .lobby_profile import read_profile_card
from .lobby_vision import read_room


def inspect_frame(rgb):
  grid = read_room(rgb)
  card = read_profile_card(rgb) if grid is not None and grid.obstructions else None
  return {
    "lobby_grid_visible": grid is not None,
    "visible_desks": len(grid.tables) if grid is not None else 0,
    "confirmed_empty_seats": (
      sum(seat.empty is True for table in grid.tables for seat in table.seats)
      if grid is not None
      else 0
    ),
    "obstructions": len(grid.obstructions) if grid is not None else 0,
    "profile_id_read": card is not None and card.account_id is not None,
    "profile_table": card.table_id if card is not None else None,
    "profile_status": card.status if card is not None else None,
  }


def run_screenshots(paths):
  for path in paths:
    with Image.open(path) as image:
      diagnostics = inspect_frame(np.asarray(image.convert("RGB")))
    print(json.dumps({"screenshot": path.name, **diagnostics}, ensure_ascii=False), flush=True)
  return 0
