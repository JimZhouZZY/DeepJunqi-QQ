"""Pixel fallback for calibrated QQ lobbies which expose only a CEF container to UIA."""

import logging
import os
import time
from pathlib import Path
from threading import RLock

import cv2
import numpy as np

from . import windows as win
from .automation import Action, Blocker, Observation, Phase, Table
from .automation_lobby import (
  LobbyAdapter,
  LobbyElement,
  LobbySnapshot,
  LobbyTree,
  _lobby_root,
  _Target,
)
from .lobby_profile import _profile_bounds, read_profile_card
from .lobby_vision import read_room
from .window_capture import WindowCapture

_LOG = logging.getLogger("deepjunqi.remote.client")

# White lettering of QQ's "Invite friends" button on an empty side seat.
_INVITE_TEXT = np.unpackbits(np.frombuffer(bytes.fromhex(
  "0000000000000000000000000000000000000000000262097023d020012d06ba1019ffe013e01c3e081800099006090808002749bf248c07f0193840027f870c0504241123028404821208e0012600428904100100008000020400060000020110008c4000002000000008000000000000000000000000000000"
), dtype=np.uint8), count=17 * 57).reshape(17, 57)

# QQ also renders a slightly narrower version of the four ready glyphs.
_READY_COMPACT = 255 * np.unpackbits(np.frombuffer(bytes.fromhex(
  "030000000000000e003633e01c03ff98f8dfc7ff0c067ff0499b3037f9ee19766ff03f061274d9b3c0001f68dfe67c0ffe7de24198003fc19309767fe03327dd3f5bb383cf9ffcf7eefc0e3e4b70c33f3c0000000000000000000000000000"
), dtype=np.uint8), count=14 * 54).reshape(14, 54)


_BLANK_ROOM_SECONDS = 20.0


def empty_side_count(rgb):
  h, w = rgb.shape[:2]
  count = 0
  for left, right in ((0, 0.25), (0.75, 1)):
    patch = rgb[int(0.38*h):int(0.69*h), int(left*w):int(right*w)]
    ink = (patch.min(2) > 175).astype(np.uint8)
    if _locate(ink, _INVITE_TEXT, (0, 0, ink.shape[1], ink.shape[0])) is not None:
      count += 1
  return count


def _seat_signature(rgb, x, y):
  return (
    rgb[max(0, y - 9) : y + 9, max(0, x - 9) : x + 9].tobytes(),
    rgb[max(0, y - 12) : y + 3, max(0, x - 55) : max(0, x - 19)].tobytes(),
  )


def _locate(gray, template, area):
  x, y, right, bottom = area
  crop = gray[y:bottom, x:right]
  h, w = template.shape
  if crop.shape[0] < h or crop.shape[1] < w:
    return None
  scores = cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED)
  _, score, _, (dx, dy) = cv2.minMaxLoc(scores)
  if score < 0.965:
    return None
  return x + dx + w // 2, y + dy + h // 2


def _number(rgb, bounds, templates):
  if not bounds:
    return None
  x, y, r, b = bounds
  mask = rgb[y:b, x:r].max(2) > 135
  # The selected desk draws a horizontal border through the bottom of this crop.
  # A full-width row cannot be part of the separated dashes and number glyphs.
  border = mask.all(axis=1)
  mask[border] = False
  xs = np.flatnonzero(mask.any(0))
  groups = np.split(xs, np.where(np.diff(xs) > 1)[0] + 1)
  if not 3 <= len(groups) <= 5:
    return None
  if any(mask[:, dash].any(1).sum() > 2 for dash in (groups[0], groups[-1])):
    return None
  digits = mask[:, groups[1][0] : groups[-2][-1] + 1]
  rows = np.flatnonzero(digits.any(1))
  clipped = (
    len(rows) == 8 and rows[-1] - rows[0] == 7
    and rows[-1] + 1 < len(border) and border[rows[-1] + 1]
  )
  digits = digits[rows[0] : rows[-1] + 1]
  glyphs = [templates[f"digit{i}"] for i in range(10)]
  if clipped:
    glyphs = [glyph[:-1] for glyph in glyphs]

  def read_from(column, prefix):
    while column < digits.shape[1] and not digits[:, column].any():
      column += 1
    if column == digits.shape[1]:
      return [prefix]
    if len(prefix) == 3:
      return []
    readings = []
    for value, glyph in enumerate(glyphs):
      end = column + glyph.shape[1]
      if (value or prefix) and np.array_equal(digits[:, column:end], glyph):
        readings.extend(read_from(end, prefix + str(value)))
    return readings

  readings = read_from(0, "")
  return readings[0] if len(readings) == 1 else None


class VisualLobby(LobbyAdapter):
  def __init__(self, config):
    super().__init__(config)
    directory = Path(os.environ.get("LOCALAPPDATA", ".")) / "DeepJunqi"
    path = directory / f"lobby-{config.own_id}.npz"
    self.templates = {}
    if path.is_file():
      with np.load(path, allow_pickle=False) as data:
        self.templates = dict(data)
      for name in ("seat_taken", "seat_unusable", "no_seat_available"):
        asset = Path(__file__).with_name("assets") / (name.replace("_", "-") + ".png")
        if asset.is_file():
          self.templates[name] = cv2.imdecode(np.fromfile(asset, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    self.capture = WindowCapture()
    self.modal_capture = WindowCapture()
    self.lock = RLock()
    self.verified = None
    self.peer_card = None
    self.blank_since = None
    timeout_asset = Path(__file__).with_name("assets") / "hall-table-timeout.png"
    self.hall_timeout = cv2.imread(str(timeout_asset), cv2.IMREAD_GRAYSCALE) if timeout_asset.is_file() else None

  def ready_badge(self, rgb):
    badge = self.templates.get("own_ready_badge")
    h, w = rgb.shape[:2]
    r, g, b = rgb.transpose(2, 0, 1)
    mask = np.uint8((r > 205) & (g > 140) & (b < 75)) * 255
    area = (int(w * 0.43), int(h * 0.73), int(w * 0.57), int(h * 0.89))
    return any(_locate(mask, glyphs, area) is not None
               for glyphs in (badge, _READY_COMPACT) if glyphs is not None)

  def _pixels(self, rgb, tree):
    t, cfg = self.templates, self.config
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape

    def find(name, area):
      return _locate(gray, t[name], area)

    if int(t["account"]) != cfg.own_id or not find("logo", (0, 0, min(150, w), 110)):
      return None
    if not find("header", (65, 40, 205, 100)):
      self.verified = None
      return None
    target_room = str(t["room_name"])

    def snapshot(phase, detail, action=None, point=None, **fields):
      obs = Observation(phase, own_id=cfg.own_id, game_name=cfg.game_name, **fields)
      targets = ()
      if point and action:
        element = LobbyElement("pixels:" + detail, None, "Button", detail, rect=(*point, *point))
        targets = (_Target(action, element),)
      return LobbySnapshot(obs, detail, tree=tree, targets=targets)

    middle = (w // 8, h // 6, w * 7 // 8, h * 5 // 6)
    if tree.modal_bounds:
      m, root = tree.modal_bounds, tree.bounds
      middle = (max(0, m.left - root.left), max(0, m.top - root.top),
                min(w, m.left + m.width - root.left), min(h, m.top + m.height - root.top))
    # Each crop contains a refused-seat message and its single OK button.
    for name, detail in (("seat_taken", "Seat already occupied"), ("seat_unusable", "Seat cannot be used")):
      if t.get(name) is not None and (taken := find(name, middle)):
        return snapshot(Phase.UNKNOWN, detail, Action.RETURN_ROOM,
                        (taken[0], taken[1] + 37), blocker=Blocker.FULL, return_available=True)
    # A full room refuses entry with this notice. Its right button only acknowledges it.
    if t.get("no_seat_available") is not None and (full := find("no_seat_available", middle)):
      return snapshot(Phase.UNKNOWN, "Room has no free seat", Action.RETURN_ROOM,
                      (full[0] + 21, full[1] + 82), blocker=Blocker.FULL, return_available=True)
    if "idle_quick_body" in t and (body := find("idle_quick_body", middle)):
      x, y = body
      close = find("idle_close", (x + 130, y - 74, x + 183, y - 32))
      quick = find("idle_quick_button", (x - 50, y + 48, x + 105, y + 105))
      if quick and close:
        return snapshot(
          Phase.UNKNOWN,
          "Close table timeout",
          Action.RETURN_ROOM,
          close,
          blocker=Blocker.TIMEOUT,
          return_available=True,
        )
    for msg, button, blocker in (
      ("idle_msg", "idle_ok", Blocker.TIMEOUT),
      ("room_full", "room_full_ok", Blocker.FULL),
      ("disconnect_msg", "rejoin", Blocker.RECONNECT),
      ("kicked_msg", "kicked_ok", Blocker.KICKED),
      ("diamond_seat_loss", "kicked_ok", Blocker.KICKED),
      ("table_idle", "table_idle_ok", Blocker.TIMEOUT),
    ):
      if msg in t and find(msg, middle) and (point := find(button, middle)):
        return snapshot(
          Phase.UNKNOWN, msg, Action.RETURN_ROOM, point, blocker=blocker, return_available=True
        )
    if find("warning", middle):
      return snapshot(Phase.UNKNOWN, "VM warning", blocker=Blocker.VM_WARNING)
    # A refused room entry leaves its tab empty for good. Wait out a normal page load, then go back
    # to the room list so that entry is tried again.
    blank = (not tree.modal_bounds and h > 640 and w > 400
             and bool(np.all(gray[135 : h - 110, 10 : w - 20] == 255)))
    if not blank:
      self.blank_since = None
    else:
      now = time.monotonic()
      if self.blank_since is None:
        self.blank_since = now
      if now - self.blank_since >= _BLANK_ROOM_SECONDS:
        return snapshot(Phase.GAME, "Leave empty room page", Action.JOIN_ROOM, (75, 111), rooms=(target_room,))
      return None
    if find("crumb", (0, 95, min(500, w), 200)):
      if "card_link" in t and find("card_link", (0, 160, w, h)):
        return snapshot(
          Phase.GAME, "Close player card", Action.JOIN_ROOM, (165, 112), rooms=(target_room,)
        )
      right = (max(0, w - 340), 160, w, min(385, h))
      id_column = find("list_id", right)
      identity = find("identity", right)
      key = tree.pid, tree.hwnd
      if id_column:
        if (
          not identity
          or abs(identity[0] - id_column[0]) > 42
          or not 45 < identity[1] - id_column[1] < 72
        ):
          self.verified = None
          return None
        self.verified = key
      if self.verified != key:
        if cfg.room_name == target_room and find("list_name", right):
          # Finish the server's room-entry command by exposing the QQ number
          # column in the player list. Confirm both thumb and track.
          thumb = np.all(rgb[h // 3 : h - 30, w - 296] == (193, 196, 206), axis=1)
          track = np.all(rgb[h // 3 : h - 30, w - 20] == 255, axis=1)
          rows = np.flatnonzero(thumb & track)
          runs = np.split(rows, np.where(np.diff(rows) > 1)[0] + 1)
          bars = [run for run in runs if 8 <= len(run) <= 12]
          if len(bars) == 1:
            return snapshot(
              Phase.GAME,
              "Verify room account",
              Action.JOIN_ROOM,
              (w - 20, h // 3 + int(bars[0][len(bars[0]) // 2])),
              rooms=(target_room,),
            )
        return snapshot(Phase.UNKNOWN, "Waiting for the local numeric account column")
      grid = read_room(rgb)
      tables = []
      targets = []
      for desk in grid.tables if grid else ():
        number = _number(rgb, desk.number_bounds, t)
        if number:
          seats = [0 if s.empty else None for s in desk.seats]
          for i, s in enumerate(desk.seats):
            if s.empty or seats[(i + 2) % 4] != 0:
              continue
            x, y = s.center
            signature = _seat_signature(rgb, x, y)
            identity = (key, number, i, signature)
            proven = (
              self.peer_card
              and self.peer_card[0] == identity
              and time.monotonic() < self.peer_card[1]
            )
            if proven:
              seats[i] = cfg.peer_id
            action = Action.SIT if proven else Action.INSPECT_SEAT
            seat = (i + 2) % 4 if proven else i
            px, py = desk.seats[seat].center
            element = LobbyElement(
              "pixels:" + action.value + number + str(seat),
              None,
              "Button",
              action.value,
              rect=(px, py, px, py),
            )
            targets.append(_Target(action, element, table_id=number, seat=seat))
          seats = tuple(seats)
          tables.append(Table(number, seats))
          if seats == (0, 0, 0, 0) and not grid.obstructions:
            for seat, position in enumerate(desk.seats):
              x, y = position.center
              element = LobbyElement(
                f"pixels:seat-{number}-{seat}", None, "Button", "Empty seat", rect=(x, y, x, y)
              )
              targets.append(_Target(Action.SIT, element, table_id=number, seat=seat, bootstrap=True))
      if len(tables) != len({table.id for table in tables}):
        tables.clear()
        targets.clear()
      if tables and grid and not grid.obstructions:
        left, top, right, bottom = grid.bounds
        x, y = (left + right) // 2, (top + bottom) // 2
        for action in (Action.PAGE_UP, Action.PAGE_DOWN):
          element = LobbyElement(
            "pixels:" + action.value, None, "Pane", "Table list", rect=(x, y, x, y)
          )
          targets.append(_Target(action, element))
      room = snapshot(
        Phase.ROOM, "Verified room and account", room_name=target_room, tables=tuple(tables)
      )
      return LobbySnapshot(room.observation, room.detail, tree=tree, targets=tuple(targets))
    if cfg.room_name == target_room and (section := find("section", (0, 155, min(235, w), h))):
      row_offset = int(t.get("entry_offset", 24))
      entry = find("entry", (0, section[1] + row_offset - 15, min(210, w), min(h, section[1] + row_offset + 16)))
      return snapshot(
        Phase.GAME,
        "Enter room" if entry else "Expand section",
        Action.JOIN_ROOM,
        entry or section,
        rooms=(target_room,),
      )
    return None

  def _read_pixels(self):
    result = self._read_game_pixels()
    if result or self.hall_timeout is None:
      return result
    # QQ may close the room window and put its timeout dialog over the main hall.
    for window in win.windows():
      hwnd = window.hwnd
      if window.class_name != "GRootViewClass" or win._window_executable(hwnd) != "qqgame.exe":
        continue
      bounds = win.client_bounds(hwnd)
      if not bounds or not (370 <= bounds.width <= 650 and 155 <= bounds.height <= 350):
        continue
      rgb = win._desktop_rgb(bounds)
      if rgb is None:
        continue
      gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
      point = _locate(gray, self.hall_timeout, (0, 0, bounds.width, bounds.height))
      blocker = Blocker.TIMEOUT
      if point is not None:
        x, y = point[0] + 171, point[1] - 67
      elif "diamond_seat_loss" in self.templates and "kicked_ok" in self.templates:
        body = _locate(gray, self.templates["diamond_seat_loss"], (0, 0, bounds.width, bounds.height))
        if body is None:
          continue
        button = _locate(gray, self.templates["kicked_ok"],
                         (0, body[1] + 32, bounds.width, min(bounds.height, body[1] + 124)))
        if button is None:
          continue
        x, y = button
        blocker = Blocker.KICKED
      else:
        continue
      # QQ can leave a hidden console in the foreground. Check the actual
      # window under the close button; apply() rechecks after activation.
      hit = win._at_point(win.w.POINT(bounds.left + x, bounds.top + y))
      if win._ancestor(hit, 2) != hwnd or win.client_bounds(hwnd) != bounds:
        continue
      tree = LobbyTree(hwnd, win._process_id(hwnd), bounds, ())
      element = LobbyElement("pixels:hall-timeout", None, "Button", "Close timeout", rect=(x, y, x, y))
      observation = Observation(Phase.UNKNOWN, own_id=self.config.own_id, game_name=self.config.game_name,
                                blocker=blocker, return_available=True)
      return LobbySnapshot(observation, "Dismiss hall seat removal", tree=tree,
                           targets=(_Target(Action.RETURN_ROOM, element),))
    return None

  def _read_game_pixels(self):
    if not self.templates:
      return None
    windows = [
      window for window in win.windows() if win._window_executable(window.hwnd) == "qqgame.exe"
    ]
    pair = _lobby_root(windows)
    if not pair:
      return None
    window, bounds = pair
    # The guest desktop can remain visible while the active window is a hidden
    # console. Verify pixel ownership on both sides of a desktop read.
    children = [
      m
      for m in windows
      if window.hwnd in win._same_process_owners(m.hwnd)
      and win.client_bounds(m.hwnd)
      and m.class_name != "tooltips_class32"
    ]
    def exposed_center(child):
      rect = win.client_bounds(child.hwnd)
      if rect is None:
        return False
      hit = win._at_point(win.w.POINT(rect.left + rect.width // 2, rect.top + rect.height // 2))
      return win._ancestor(hit, 2) == child.hwnd

    exposed = next((child for child in children if exposed_center(child)), None)
    if not children or exposed is not None:
      modal = exposed
      mb = win.client_bounds(modal.hwnd) if modal else None

      def visible_at(hwnd, x, y):
        return win._ancestor(win._at_point(win.w.POINT(x, y)), 2) == hwnd

      def visible():
        return (
          win.client_bounds(window.hwnd) == bounds
          and visible_at(window.hwnd, bounds.left + 105, bounds.top + 70)
          and (
            not modal
            or (
              win.client_bounds(modal.hwnd) == mb
              and visible_at(modal.hwnd, mb.left + mb.width // 2, mb.top + mb.height // 2)
            )
          )
        )

      if visible():
        rgb = win._desktop_rgb(bounds)
        if rgb is not None and visible():
          tree = LobbyTree(
            window.hwnd,
            win._process_id(window.hwnd),
            bounds,
            (),
            modal_open=bool(modal),
            modal_hwnd=modal.hwnd if modal else None,
            modal_bounds=mb,
          )
          result = self._pixels(rgb, tree)
          if result and not modal and result.detail == "Waiting for the local numeric account column":
            clean = self.capture.capture(window.hwnd)
            if clean and clean.bounds == bounds:
              underlying = self._pixels(clean.rgb, tree)
              if underlying and underlying.targets:
                return underlying
          if result and result.observation.blocker is Blocker.VM_WARNING and not modal:
            clean = self.capture.capture(window.hwnd)
            if clean and clean.bounds == bounds:
              underlying = self._pixels(clean.rgb, tree)
              if underlying and underlying.observation.blocker is None:
                return underlying
          if result and (not modal or result.observation.blocker):
            return result
    owned = win.capture_with_owned_dialog(window.hwnd)
    if owned:
      composite, dialog = owned
      dialog_bounds = win.client_bounds(dialog)
      if dialog_bounds and composite.bounds == bounds:
        tree = LobbyTree(
          window.hwnd,
          win._process_id(window.hwnd),
          bounds,
          (),
          modal_open=True,
          modal_hwnd=dialog,
          modal_bounds=dialog_bounds,
        )
        result = self._pixels(composite.rgb, tree)
        if result and result.observation.blocker:
          return result
    shot = win.capture(window.hwnd)
    if shot is None:
      shot = self.capture.capture(window.hwnd)
    if shot is None or shot.bounds != bounds:
      return None
    tree = LobbyTree(window.hwnd, win._process_id(window.hwnd), bounds, ())
    modals = [
      m
      for m in windows
      if window.hwnd in win._same_process_owners(m.hwnd)
      and win.client_bounds(m.hwnd)
      and m.class_name != "tooltips_class32"
    ]
    if modals:
      if len(modals) != 1:
        return None
      modal = modals[0]
      overlay = win.capture(modal.hwnd) or self.modal_capture.capture(modal.hwnd)
      if overlay is None:
        return None
      dx, dy = overlay.bounds.left - bounds.left, overlay.bounds.top - bounds.top
      if (
        dx < 0
        or dy < 0
        or dx + overlay.bounds.width > bounds.width
        or dy + overlay.bounds.height > bounds.height
      ):
        return None
      rgb = shot.rgb.copy()
      rgb[dy : dy + overlay.bounds.height, dx : dx + overlay.bounds.width] = overlay.rgb
      tree = LobbyTree(
        window.hwnd,
        tree.pid,
        bounds,
        (),
        modal_open=True,
        modal_hwnd=modal.hwnd,
        modal_bounds=overlay.bounds,
      )
      result = self._pixels(rgb, tree)
      return result if result and result.observation.blocker else None
    return self._pixels(shot.rgb, tree)

  def observe(self):
    with self.lock:
      result = self._read_pixels()
    return result if result is not None else super().observe()

  def apply(self, previous, decision, *, permitted=None, activate=False):
    candidates = [
      t
      for t in previous.targets
      if t.action is decision.action and t.element.key.startswith("pixels:")
    ]
    if decision.action in (Action.SIT, Action.INSPECT_SEAT):
      candidates = [
        t for t in candidates if (t.table_id, t.seat) == (decision.table_id, decision.seat)
      ]
    if not candidates:
      if decision.action is Action.INSPECT_SEAT:
        _LOG.info("Seat inspection target no longer visible")
        return False
      return super().apply(previous, decision, permitted=permitted, activate=activate)
    with self.lock:
      def refused(reason):
        _LOG.info("lobby action=%s not applied reason=%s detail=%s", decision.action.name, reason,
                  previous.detail)
        return False

      fresh = self._read_pixels()
      if not fresh or fresh.tree != previous.tree or candidates[0] not in fresh.targets:
        return refused("view_changed" if fresh else "view_unreadable")
      target = candidates[0]
      hwnd, bounds = fresh.tree.input_window
      if activate and (permitted is None or permitted()):
        win.minimize_onedrive_over_board(hwnd, lobby=True)
      if not win.is_foreground(hwnd):
        if not activate:
          return refused("not_foreground")
        # Windows may refuse a plain activation while the lobby itself holds the foreground.
        if not win.activate_window(hwnd) and not win.force_foreground(hwnd):
          return refused("activation_refused")
        if not win.is_foreground(hwnd) and not win.force_foreground(hwnd):
          return refused("activation_lost " + win.foreground_report(hwnd))
      fresh = self._read_pixels()
      if not fresh or target not in fresh.targets or fresh.tree != previous.tree:
        return refused("view_changed_after_activation" if fresh else "view_unreadable_after_activation")
      if permitted is not None and not permitted():
        return refused("not_permitted")
      x, y = target.element.rect[:2]
      if decision.action in (Action.PAGE_UP, Action.PAGE_DOWN):
        return win.scroll_client(
          hwnd, bounds, (x, y), 360 if decision.action is Action.PAGE_UP else -360
        )
      if decision.action is Action.INSPECT_SEAT:
        before = win.capture(hwnd)
        if before is None or before.bounds != bounds or _profile_bounds(before.rgb):
          _LOG.info("Seat inspection requires a clear foreground room")
          return False
        signature = _seat_signature(before.rgb, x, y)
        if (
          win.submit_client_click(hwnd, bounds, (x, y), right_button=True)
          is not win.ClickResult.QUEUED
        ):
          _LOG.info("Seat inspection right click was not queued")
          return False
        end = time.monotonic() + 0.8
        while time.monotonic() < end:
          rgb = win._desktop_rgb(bounds)
          card_bounds = None
          if rgb is not None and "card_link" in self.templates:
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            link = _locate(
              gray, self.templates["card_link"], (0, 160, gray.shape[1], gray.shape[0])
            )
            if link:
              left, top = link[0] - 62, link[1] - 166
              if 0 <= left <= gray.shape[1] - 310 and 0 <= top <= gray.shape[0] - 261:
                card_bounds = left, top, left + 310, top + 261
          if rgb is not None and (card_bounds or _profile_bounds(rgb)):
            # Click the active room tab away from its close button.
            if (permitted is None or permitted()) and win.activate_window(hwnd):
              win.click_client(hwnd, bounds, (165, 112))
            card = read_profile_card(rgb, bounds=card_bounds)
            full_id = False
            if (
              card
              and "peer_card_text" in self.templates
              and int(self.templates["peer_card_account"]) == self.config.peer_id
            ):
              left, top, right, _ = card.bounds
              full_id = bool(
                _locate(
                  cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY),
                  self.templates["peer_card_text"],
                  (left + 38, top + 10, right - 30, top + 48),
                )
              )
            _LOG.info(
              "Seat card read account_match=%s table_match=%s",
              bool(card and card.account_id == self.config.peer_id),
              bool(card and card.table_id == int(decision.table_id)),
            )
            if (
              card
              and (card.account_id == self.config.peer_id or (card.account_id is None and full_id))
              and card.table_id in (None, int(decision.table_id))
            ):
              self.peer_card = (
                ((fresh.tree.pid, hwnd), decision.table_id, decision.seat, signature),
                time.monotonic() + 10,
              )
            return True
          time.sleep(0.05)
        _LOG.info("Seat card did not appear before the deadline")
        return False
      point = x + fresh.tree.bounds.left - bounds.left, y + fresh.tree.bounds.top - bounds.top
      # A notice was read through the lobby's own capture, yet it is a window of its own on top.
      if fresh.observation.blocker and (notice := win.owned_window_at(hwnd, bounds, point)):
        hwnd, bounds, point = notice
      return win.click_client(hwnd, bounds, point) or refused("click_blocked " + win.last_click_block + " " + win.hit_report(hwnd, bounds, point))
