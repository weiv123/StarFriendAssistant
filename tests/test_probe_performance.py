from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

import farm
from farm_board import BoardLayout


ASSETS = Path(__file__).resolve().parents[1] / 'assets' / 'farm'


def runner(tmp_path):
    return farm.FarmRunner(SimpleNamespace(), ASSETS, tmp_path, '紫色听海铃', 60,
                           ASSETS / 'yellow.png', Event(), Mock())


@pytest.mark.parametrize('covered', [False, True])
def test_probe_reuses_current_normalized_frame_without_skipping_witness(tmp_path, monkeypatch, covered):
    work = runner(tmp_path)
    before, after = Image.new('RGB', (1260, 2844)), Image.new('RGB', (1260, 2844))
    frame = np.zeros((1920, 852, 3), dtype=np.uint8)
    layout = BoardLayout(518, 1052, 90, 43)
    work.vision.grid = [(2, 2)]
    point = layout.point(2, 2)
    work.probe_reference = (before, (point,))
    work.vision.board_layout = Mock(return_value=layout)
    work.vision.bgr = Mock(return_value=frame)
    work.garden_page = Mock(return_value=('garden', .99, (425, 601)))
    work.vision.overlay_scores = Mock(return_value=(.2, .2))
    work.vision.countdown_popup_score = Mock(return_value=.2)
    work.is_reward_popup = Mock(return_value=covered)
    work.transition_screenshot = Mock(return_value=after)
    work.wait = Mock()
    shift = Mock(return_value=(0, 0))
    tile = Mock(return_value=True)
    monkeypatch.setattr(farm, 'board_surface_shift', shift)
    monkeypatch.setattr(farm, 'probe_tile_supported', tile)

    if covered:
        with pytest.raises(farm.GardenCalibrationRequired, match='未点击'):
            work.checked_probe_point([point], 0)
        tile.assert_not_called()
        shift.assert_not_called()
        assert work.vision.bgr.call_count == 3
        assert '2 次取图' in work.log.call_args.args[0]
    else:
        assert work.checked_probe_point([point], 0) == point
        assert work.vision.bgr.call_count == 2
        tile.assert_called_once_with(frame, layout, (2, 2))
        assert work.vision.board_layout.call_args.kwargs['normalized_frame'] is frame
        assert '网格及露土' in work.log.call_args.args[0]
    assert work.garden_page.call_args.kwargs['normalized_frame'] is frame
    assert work.vision.overlay_scores.call_args.kwargs['normalized_frame'] is frame
    assert work.vision.countdown_popup_score.call_args.kwargs['normalized_frame'] is frame


def test_plot_response_reuses_one_frame_and_measures_timer_ocr(tmp_path):
    work = runner(tmp_path)
    shot = Image.new('RGB', (1260, 2844))
    frame = np.zeros((1920, 852, 3), dtype=np.uint8)
    work.transition_screenshot = Mock(return_value=shot)
    work.vision.bgr = Mock(return_value=frame)
    work.vision.seedbar_visible = Mock(return_value=False)
    work.vision.basket_position = Mock(return_value=None)
    work.vision.countdown_popup_score = Mock(return_value=.96)
    work.popup_countdown_text = Mock(return_value='紫色听海铃 00:30:12')
    assert work.read_plot_response() == ('growing', shot, None)
    work.vision.bgr.assert_called_once_with(shot)
    for matcher in (work.vision.seedbar_visible, work.vision.basket_position,
                    work.vision.countdown_popup_score):
        assert matcher.call_args.kwargs['normalized_frame'] is frame
    assert any('倒计时 OCR' in event.args[0] for event in work.log.call_args_list)


def test_only_confirmed_harvest_frame_can_close_before_grid_is_visible(tmp_path):
    work = runner(tmp_path)
    basket, clean = Image.new('RGB', (1260, 2844)), Image.new('RGB', (1260, 2844))
    work.transition_screenshot = Mock(return_value=basket)
    work.vision.seedbar_visible = Mock(return_value=False)
    work.vision.basket_position = Mock(return_value=(430, 1730))
    work.vision.countdown_popup_score = Mock(return_value=.2)
    assert work.read_plot_response() == ('mature', basket, (430, 1730))
    work.vision.board_position = Mock(side_effect=lambda image: (1, 2) if image is clean else
                                      (_ for _ in ()).throw(farm.GardenPositionUnavailable('网格被遮挡')))
    work.vision.overlay_scores = Mock(return_value=(.99, .2))
    work.dismiss_garden_overlay = Mock(return_value=clean)
    assert work.close_overlay(basket, force=True) is clean
    work.vision.board_position.assert_called_once_with(clean)
    with pytest.raises(farm.GardenPositionUnavailable, match='网格被遮挡'):
        work.close_overlay(basket.copy(), force=True)
    work.dismiss_garden_overlay.assert_called_once_with()


@pytest.mark.parametrize('case', ['fresh', 'stale', 'moved', 'no_soil', 'static_movement'])
def test_probe_without_static_shift_needs_complete_same_pose_and_current_tile(tmp_path, monkeypatch, case):
    work = runner(tmp_path)
    before, after = Image.new('RGB', (1260, 2844)), Image.new('RGB', (1260, 2844))
    origin = BoardLayout(518, 1052, 90, 43)
    actual = origin.translated(1, 0 if case != 'moved' else 15)
    cell = (2, 2)
    point = origin.point(*cell)
    work.vision.grid = [cell]
    work.probe_reference = (before, (point,))
    work.vision.board_layout = Mock(return_value=origin)
    work.vision.bgr = Mock(return_value=np.zeros((1920, 852, 3), dtype=np.uint8))
    work.vision.clear_garden_frame = Mock(return_value=True)
    work.garden_page = Mock(return_value=('garden', .99, (425, 601)))
    work.is_reward_popup = Mock(return_value=False)
    work.transition_screenshot = Mock(return_value=after)
    work.wait = Mock()
    def corroborate(old, current):
        assert old is before and current is after
        work.vision.verified_garden_frame = (before if case == 'stale' else after, actual)
        return True
    work.vision.confirm_repeated_pair = Mock(side_effect=corroborate)
    monkeypatch.setattr(farm, 'board_surface_shift', Mock(return_value=(0, 16) if case == 'static_movement' else None))
    monkeypatch.setattr(farm, 'board_scenery_shift', Mock(return_value=None))
    tile = Mock(return_value=case != 'no_soil')
    monkeypatch.setattr(farm, 'probe_tile_supported', tile)
    if case == 'fresh':
        assert work.checked_probe_point([point], 0) == actual.point(*cell)
        tile.assert_called_once()
    else:
        with pytest.raises(farm.GardenCalibrationRequired, match='未点击'):
            work.checked_probe_point([point], 0)
        if case != 'no_soil':
            tile.assert_not_called()
        if case == 'static_movement':
            work.vision.confirm_repeated_pair.assert_not_called()
