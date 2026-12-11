from itertools import product
from pathlib import Path

import cv2
import farm_board
import numpy as np
import pytest
from PIL import Image

from farm import FarmVision
from farm_board import (
    BoardLayout, corroborated_front_layout, fits_static_front_rim, nearby_plot_centers,
)


ASSETS = Path(__file__).resolve().parents[1] / 'assets' / 'farm'
CELLS = list(product(range(6), range(4)))


def garden_frame(vision, stage, *, x=518, sparkle=False):
    """One fixed physical grid with only the vegetation changing."""
    frame = np.full((1920, 852, 3), (52, 112, 63), np.uint8)
    model = BoardLayout(x, 1060, 90, 42)
    corners = ((-.5, -.5), (-.5, 3.5), (5.5, 3.5), (5.5, -.5))
    cv2.fillConvexPoly(frame, np.array([model.point(r, c) for r, c in corners]),
                       (75, 182, 238), cv2.LINE_AA)
    cv2.rectangle(frame, (49, 685), (320, 837), (125, 96, 66), -1)
    cv2.rectangle(frame, (540, 739), (720, 857), (156, 92, 70), -1)
    for k in range(5):
        cv2.line(frame, (54, 694+28*k), (311, 724+28*k), (216, 209, 98), 7)
        cv2.line(frame, (542, 744+21*k), (713, 767+21*k), (235, 219, 132), 9)
    h, w = vision.go_space.shape[:2]
    frame[494:494+h, 353:353+w] = vision.go_space
    for r, c in CELLS:
        px, py = model.point(r, c)
        diamond = np.array(((px-83, py), (px, py-39), (px+83, py), (px, py+39)))
        shade = 145+(r*13+c*7)%24
        cv2.fillConvexPoly(frame, diamond, (50, 100, shade), cv2.LINE_AA)
    for r, c in CELLS:
        px, py = model.point(r, c)
        state = ('empty', 'sprout', 'growing', 'mature')[(r*4+c)%4] if stage == 'mixed' else stage
        if state == 'empty':
            continue
        size = {'sprout': (9, 4), 'growing': (14, 7), 'mature': (21, 9)}[state]
        cv2.line(frame, (px, py+1), (px+2, py-11), (33, 105, 43), 3)
        for s in (-1, 1):
            cv2.ellipse(frame, (px+s*8, py-9), size, -s*28, 0, 360, (11, 179, 38), -1)
        if state == 'growing':
            cv2.ellipse(frame, (px, py-21), (7, 11), 4, 0, 360, (190, 128, 210), -1)
        elif state == 'mature':
            for ox, oy in ((-12, -26), (8, -34), (15, -18)):
                cv2.ellipse(frame, (px+ox, py+oy), (9, 10), 8, 0, 360, (225, 158, 231), -1)
    if sparkle:
        cv2.circle(frame, model.point(4, 2), 2, (225, 228, 226), -1)
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), model


@pytest.mark.parametrize('stage', ['empty', 'sprout', 'growing', 'mature', 'mixed'])
@pytest.mark.parametrize('size', [(1260, 2844), (1316, 2832)])
def test_fixed_grid_is_recognized_independently_of_growth(stage, size):
    vision = FarmVision(ASSETS)
    first, expected = garden_frame(vision, stage)
    fresh, _ = garden_frame(vision, stage, sparkle=True)
    first, fresh = (p.resize(size, Image.Resampling.BILINEAR) for p in (first, fresh))
    assert vision.confirm_repeated_pair(first, fresh)
    actual = vision.board_layout(fresh)
    assert nearby_plot_centers(expected, actual, horizontal=.19, vertical=.24)
    assert vision.detect_grid(fresh) == CELLS


def test_matching_growth_does_not_override_offscreen_or_blank_geometry():
    vision = FarmVision(ASSETS)
    offscreen, _ = garden_frame(vision, 'sprout', x=604)
    assert not vision.confirm_repeated_pair(offscreen, offscreen.copy())
    black = Image.new('RGB', offscreen.size)
    assert not vision.confirm_repeated_pair(black, black.copy())


def test_sprout_grid_can_use_both_static_channels_without_saturation_texture():
    vision = FarmVision(ASSETS)
    im, expected = garden_frame(vision, 'sprout')
    hsv = cv2.cvtColor(vision.bgr(im), cv2.COLOR_BGR2HSV)
    hsv[900:1580, :, 1] = 162  # removes the previous texture signal, keeps soil hue
    frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    assert cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[900:1580, :, 1].std() < 3
    raw = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    actual = vision.repeated_candidate(raw, frame)
    assert actual is not None and nearby_plot_centers(expected, actual, horizontal=.19, vertical=.24)


def test_front_candidates_are_intersected_without_guessing_on_persistent_ambiguity():
    earlier = BoardLayout(517, 1050, 90, 43)
    fresh = earlier.translated(-2, 1)
    rival = BoardLayout(519, 1059, 90, 42)
    assert corroborated_front_layout([(rival, 3), (earlier, 2)], [(fresh, 2)]) == (earlier, fresh)
    assert corroborated_front_layout([(rival, 3), (earlier, 2)], [(fresh, 2), (rival, 1)]) is None
    assert corroborated_front_layout([(earlier, 2)], [(fresh.translated(0, 10), 2)]) is None


def test_static_base_prefers_supported_pitch_but_cannot_resolve_origin_by_itself():
    real = BoardLayout(517, 1050, 90, 43)
    wrong_pitch = BoardLayout(519, 1059, 90, 42)
    wrong_origin = real.translated(0, 10)
    frame = np.full((1920, 852, 3), 60, dtype=np.uint8)
    x, y = real.point(5.5, 3.5)
    for end in (0, 851):
        for offset in (23, 41, 60):
            cv2.line(frame, (x, y+offset), (end, round(y+offset-abs(end-x)*43/90)),
                     (215, 215, 215), 2)
    fits = fits_static_front_rim(frame, [(real, 2), (wrong_pitch, 3), (wrong_origin, 1)])
    assert fits == [(real, 2), (wrong_origin, 1)]
    assert corroborated_front_layout(fits, fits) is None
    frame[:, x:] = 60
    assert not fits_static_front_rim(frame, [(real, 2), (wrong_pitch, 3)])


@pytest.mark.parametrize('rear_support', [.25, .56])
def test_no_periodicity_requires_both_rear_transitions(monkeypatch, rear_support):
    frame = np.zeros((1920, 852, 3), dtype=np.uint8)
    monkeypatch.setattr(farm_board, 'layout_guesses',
                        lambda *a, **k: [((515, 1140, 86, 42), (0, 851))])
    monkeypatch.setattr(farm_board, 'repeated_board_steps', lambda *a, **k: None)
    monkeypatch.setattr(farm_board, 'static_front_rim_pitch', lambda *a: 43/90)
    monkeypatch.setattr(farm_board, 'soil_support', lambda *a: 24)
    monkeypatch.setattr(farm_board, 'seam_evidence',
                        lambda gray, choices: np.tile([[32], [.85]], (1, len(choices))))
    monkeypatch.setattr(farm_board, 'four_soil_edges',
                        lambda soil, choices: np.tile([[.64], [.64], [.64], [rear_support]],
                                                      (1, len(choices))))
    found = list(farm_board.front_supported_layouts(
        frame, lambda layout: layout.dx == 90 and abs(layout.x-515) < 2 and abs(layout.y-1140) < 2))
    assert bool(found) is (rear_support > .42)
