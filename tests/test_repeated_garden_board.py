from itertools import product
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from PIL import Image

from farm import FarmRunner, FarmVision, GardenPositionUnavailable, VIRTUAL
from farm_board import (BoardLayout, fit_front_supported_board, fit_repeated_board,
                        nearby_plot_centers, soil_pixels)


ASSETS = Path(__file__).resolve().parents[1] / 'assets' / 'farm'


def garden(*, x=520, plants=True):
    frame = np.full((1920, 852, 3), (48, 110, 58), np.uint8)
    board = BoardLayout(x, 1060, 90, 42)
    corners = ((-.5, -.5), (-.5, 3.5), (5.5, 3.5), (5.5, -.5))
    cv2.fillConvexPoly(frame, np.array([board.point(r, c) for r, c in corners]),
                       (80, 190, 234), cv2.LINE_AA)
    for row, col in product(range(6), range(4)):
        x, y = board.point(row, col)
        cv2.fillConvexPoly(frame, np.array(((x-83, y), (x, y-39), (x+83, y), (x, y+39))),
                           (55, 104, 158), cv2.LINE_AA)
        if plants:
            cv2.ellipse(frame, (x, y-11), (16, 12), 12, 0, 360, (8, 179, 30), -1)
            cv2.ellipse(frame, (x-7, y-31), (10, 14), 15, 0, 360, (225, 162, 238), -1)
    return frame, board


@pytest.mark.parametrize('size', [(1260, 2844), (1316, 2832)])
def test_clipped_decorated_board_uses_current_strides_and_never_widens_click_margin(size):
    frame, expected = garden()
    vision = FarmVision(ASSETS)
    frame = vision.bgr(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize(size))
    fit = fit_repeated_board(frame)
    assert fit is not None and nearby_plot_centers(expected, fit)
    assert vision.complete_round_fit(Image.new('RGB', size), frame, fit) == list(product(range(6), range(4)))
    assert fit_repeated_board(garden(x=591)[0]) is None  # outer centers not safe


def test_repetition_alone_cannot_accept_a_grid_without_plot_boundaries():
    frame, _ = garden()
    # Keep repeated crops but paint over the visible soil.
    frame[soil_pixels(frame)] = (48, 110, 58)
    assert fit_repeated_board(frame) is None


@pytest.mark.parametrize('size', [(1260, 2844), (1316, 2832)])
def test_mature_canopy_obscures_rear_edges_but_not_plot_centers(size):
    frame, expected = garden()
    # Hide the rear soil transitions, keeping the repeating interior and
    # both front borders. The old four-edge fallback must reject this view.
    for swapped, length in ((False, 4), (True, 6)):
        corners = ((-.9, -.5), (-.9, length-.5), (-.24, length-.5), (-.24, -.5))
        polygon = [expected.point(b, a) if swapped else expected.point(a, b) for a, b in corners]
        cv2.fillConvexPoly(frame, np.array(polygon), (92, 119, 66), cv2.LINE_AA)
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize(size)
    vision = FarmVision(ASSETS)
    frame = vision.bgr(image)
    assert fit_repeated_board(frame) is None
    fit = fit_front_supported_board(frame, lambda layout: vision.complete_round_fit(image, frame, layout))
    assert fit is not None and nearby_plot_centers(expected, fit)
    assert vision.complete_round_fit(image, frame, fit) == list(product(range(6), range(4)))
    assert fit_front_supported_board(frame, lambda _: False) is None
    cv2.rectangle(frame, expected.point(5, 2), (510, 1460), (0, 0, 0), -1)
    assert fit_front_supported_board(frame, lambda _: True) is None


def test_independent_frames_are_required_and_failed_pair_reaches_third_capture():
    job = object.__new__(FarmRunner)
    job.vision = FarmVision(ASSETS)
    job.wait = Mock()
    job.log = Mock()
    job.garden_page = Mock(return_value=('garden', .97, (425, 513)))
    job.is_reward_popup = Mock(return_value=False)
    first, second, third = (Image.new('RGB', VIRTUAL, (i, 0, 0)) for i in range(3))
    job.transition_screenshot = Mock(side_effect=[second, third])
    job.check_home_grid = Mock(side_effect=GardenPositionUnavailable('边界比分不足'))
    job.vision.clear_garden_frame = Mock(return_value=True)
    job.vision.confirm_rimless_pair = Mock(return_value=False)
    assert not job.vision.confirm_repeated_pair(first, first)
    assert not job.vision.confirm_repeated_pair(first, Image.new('RGB', (100, 200)))
    job.vision.confirm_repeated_pair = Mock(side_effect=[False, True])
    job.recenter_edge_margin_pair = Mock(return_value=None)
    job.click = Mock()
    job.reset_garden = Mock()
    assert job.recheck_home_grid(first) is third
    assert [call.args for call in job.vision.confirm_repeated_pair.call_args_list] == [(first, second), (second, third)]
    job.click.assert_not_called()
    job.reset_garden.assert_not_called()
