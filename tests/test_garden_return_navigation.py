from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from PIL import Image

from farm import (FarmNeedsReview, FarmRunner, FarmVision, STAR_BUNDLE, GardenCalibrationRequired, GardenPositionUnavailable,
                  GardenReturnRequired, VIRTUAL)
from farm_board import BoardLayout
from garden_control import GardenCoordinator


ASSETS = Path(__file__).resolve().parents[1] / 'assets' / 'farm'
GARDEN = ('garden', .97, (426, 513))
SPACE = ('space', 1.0, (425, 1698))
EARLY = ('space', .891, (425, 1645))
UNKNOWN = ('unknown', .75, None)


def runner():
    job = object.__new__(FarmRunner)
    job.vision = FarmVision(ASSETS)
    job.log = Mock()
    job.wait = Mock()
    job.click = Mock()
    job.is_reward_popup = Mock(return_value=False)
    return job


def images(count, size=VIRTUAL):
    return [Image.new('RGB', size, color=(i, 0, 0)) for i in range(count)]


def test_already_in_garden_rechecks_failed_geometry_without_reset():
    job = runner()
    first, fresh = images(2)
    job.vision.board_layout = Mock(side_effect=[GardenPositionUnavailable('边界 0.474'), BoardLayout(519, 1127, 90, 42)])
    job.vision.clear_garden_frame = Mock(return_value=True)
    job.garden_page = Mock(return_value=GARDEN)
    job.transition_screenshot = Mock(return_value=fresh)
    job.reset_garden = Mock()
    assert job.locate_open_garden(first) is fresh
    assert [c.args[0] for c in job.is_reward_popup.call_args_list] == [first]
    job.transition_screenshot.assert_called_once()
    job.reset_garden.assert_not_called()
    job.click.assert_not_called()
    assert any('原地复核' in item.args[0] for item in job.log.call_args_list)


def test_cold_start_transition_takes_one_short_retry_and_keeps_foreground_guard():
    job = runner()
    first, fresh = images(2)
    job.stop = SimpleNamespace(is_set=lambda: False)
    job.auto_open, job.overlay_when_star_closed = True, False
    job.device = SimpleNamespace(foreground_bundles=Mock(return_value={STAR_BUNDLE}))
    frames = iter((first, fresh))
    def capture():
        job.last_image = next(frames)
        return job.last_image
    job.transition_screenshot = capture
    job.vision.board_layout = Mock(side_effect=[GardenPositionUnavailable('过渡帧'), BoardLayout(519, 1127, 90, 42)])
    job.garden_page = Mock(return_value=UNKNOWN)
    job.vision.overlay_scores = Mock(return_value=(0, 0))
    job.close_overlay = lambda image: image
    assert job.prepare_garden() is fresh
    job.wait.assert_called_once_with(.3)
    assert job.device.foreground_bundles.call_count == 2
    job.click.assert_not_called()


def test_reward_on_new_geometry_frame_is_not_skipped():
    job = runner()
    first, fresh = images(2)
    job.vision.board_layout = Mock(side_effect=GardenPositionUnavailable('边界'))
    job.vision.clear_garden_frame = Mock(return_value=True)
    job.vision.round_fit_candidates = Mock(return_value=[])
    job.garden_page = Mock(return_value=GARDEN)
    job.is_reward_popup = Mock(side_effect=[False, True])
    job.transition_screenshot = Mock(return_value=fresh)
    with pytest.raises(FarmNeedsReview, match='图鉴等级奖励'):
        job.locate_open_garden(first)
    assert [c.args[0] for c in job.is_reward_popup.call_args_list] == [first, fresh]
    job.click.assert_not_called()


def test_persistent_uncertain_geometry_parks_in_garden():
    job = runner()
    job.recenter_edge_margin_pair = Mock(return_value=None)
    first, fresh = images(2)
    job.vision.board_layout = Mock(side_effect=GardenPositionUnavailable('边界 0.474'))
    job.vision.clear_garden_frame = Mock(return_value=True)
    job.vision.confirm_rimless_pair = Mock(return_value=False)
    job.garden_page = Mock(return_value=GARDEN)
    job.transition_screenshot = Mock(return_value=fresh)
    with pytest.raises(GardenCalibrationRequired, match='没有离开花园'):
        job.locate_open_garden(first)
    job.click.assert_not_called()


def test_only_two_confirmed_offscreen_views_allow_startup_reset():
    job = runner()
    first, fresh, result = images(3)
    job.vision.board_layout = Mock(return_value=BoardLayout(624, 1038, 90, 42))
    job.garden_page = Mock(return_value=GARDEN)
    job.transition_screenshot = Mock(return_value=fresh)
    job.reset_garden = Mock(return_value=result)
    assert job.locate_open_garden(first) is result
    job.reset_garden.assert_called_once_with(fresh)


def test_rim_clipping_by_itself_does_not_start_a_round_trip():
    job = runner()
    home = images(1)[0]
    job.vision.board_layout = Mock(return_value=BoardLayout(470, 1090, 90, 42))
    job.garden_page = Mock(return_value=GARDEN)
    job.transition_screenshot = Mock()
    job.reset_garden = Mock()
    assert job.locate_open_garden(home) is home
    job.transition_screenshot.assert_not_called()
    job.reset_garden.assert_not_called()


@pytest.mark.parametrize('size', ((1260, 2844), (1316, 2832)))
def test_early_return_button_is_not_clicked_before_its_position_settles(size):
    job = runner()
    first, *next_frames = images(4, size)
    job.vision.board_layout = Mock(side_effect=GardenPositionUnavailable('不是花园'))
    job.garden_page = Mock(side_effect=[EARLY, EARLY, SPACE, SPACE, GARDEN])
    job.transition_screenshot = Mock(side_effect=next_frames)
    job.recheck_home_grid = Mock(side_effect=lambda im, **_: im)
    assert job.locate_open_garden(first) is next_frames[-1]
    job.click.assert_called_once_with(SPACE[2])
    job.recheck_home_grid.assert_called_once()


def test_confirmed_space_allows_one_retry_then_defers_without_extra_taps():
    job = runner()
    old = ('space', .95, (425, 1651))
    job.garden_page = Mock(side_effect=[old, old, SPACE, SPACE] + [SPACE]*8)
    job.transition_screenshot = Mock(side_effect=images(12))
    with pytest.raises(GardenReturnRequired, match='仍在星空，不再重复点击') as ex:
        job.return_from_space()
    assert [call.args[0] for call in job.click.call_args_list] == [old[2], SPACE[2]]
    worker = object.__new__(GardenCoordinator)
    worker.control = SimpleNamespace(auto_recover=True)
    worker.log, worker.pause_failed = Mock(), Mock()
    worker.retries = {}
    worker.farm = None
    worker.capture = None
    worker.alerts = None
    worker.defer_wireless_error = Mock(return_value=False)
    with patch.object(worker, 'restore_garden') as restore:
        worker.defer_recovery('种植', ex.value)
    restore.assert_not_called()
    worker.pause_failed.assert_not_called()
    assert worker.retries['种植'][1] is ex.value


def test_unknown_screen_after_return_press_does_not_allow_a_retry():
    job = runner()
    job.garden_page = Mock(side_effect=[SPACE, SPACE] + [UNKNOWN]*10)
    job.transition_screenshot = Mock(side_effect=images(12))
    with pytest.raises(GardenReturnRequired, match='未确认到达自己的花园'):
        job.return_from_space()
    job.click.assert_called_once_with(SPACE[2])


def test_explicit_reset_does_not_treat_unchanged_home_as_a_completed_round_trip():
    job = runner()
    job.garden_page = Mock(return_value=GARDEN)
    job.transition_screenshot = Mock(side_effect=images(12))
    with pytest.raises(GardenReturnRequired, match='未确认进入星空'):
        job.return_from_space(leaving_garden=True)
    job.click.assert_not_called()
