"""Foreground shape recovery must not mistake bright flowers for scissors."""
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from friend_harvest import FriendHarvester


ROOT = Path(__file__).resolve().parents[1]


def helper():
    return FriendHarvester(SimpleNamespace(device=None,
        vision=SimpleNamespace(assets=ROOT / 'assets/farm')))


def translucent_patch(h):
    patch = h.templates['small_scissors'].copy()
    # Preserve the actual scissors, replacing only the translucent scenery.
    patch[h.scissors_mask == 0] = (240, 220, 245)
    return patch


def test_bright_flower_background_recovers_each_scissor_once():
    h = helper()
    frame = np.zeros((200, 300, 3), np.uint8)
    patch = translucent_patch(h)
    points = [(20, 30), (90, 60), (160, 90)]
    for x, y in points:
        frame[y:y+28, x:x+28] = patch
    assert h.scan_markers(frame, (0, 0, 300, 200)) == []
    h.scissors_foreground_recovery = True
    assert set(h.scan_markers(frame, (0, 0, 300, 200))) == set(points)


def test_clean_template_remains_single_and_keeps_legacy_position():
    h = helper()
    frame = np.zeros((120, 160, 3), np.uint8)
    frame[40:68, 50:78] = h.templates['small_scissors']
    legacy = h.scan_markers(frame, (0, 0, 160, 120))
    h.scissors_foreground_recovery = True
    assert h.scan_markers(frame, (0, 0, 160, 120)) == legacy == [(50, 40)]


def test_petals_without_orange_handle_are_not_scissors():
    h = helper()
    h.scissors_foreground_recovery = True
    patch = translucent_patch(h)
    hue, sat, value = cv2.split(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
    patch[(hue < 28) & (sat > 80) & (value > 110)] = (230, 200, 240)
    frame = np.full((150, 220, 3), (235, 215, 245), np.uint8)
    frame[50:78, 70:98] = patch
    assert h.scan_markers(frame, (0, 0, 220, 150)) == []


def test_orange_area_without_blade_is_not_scissors():
    h = helper()
    h.scissors_foreground_recovery = True
    patch = translucent_patch(h)
    hue, sat, value = cv2.split(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
    patch[(sat < 65) & (value > 135)] = (20, 140, 240)
    frame = np.zeros((150, 220, 3), np.uint8)
    frame[50:78, 70:98] = patch
    assert h.scan_markers(frame, (0, 0, 220, 150)) == []
