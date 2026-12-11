from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest

import farm
from farm_board import BoardLayout


ASSETS = Path(__file__).resolve().parents[1] / 'assets' / 'farm'


@pytest.mark.parametrize('case', ['same', 'fresh_generic_proof', 'already_checked', 'shifted_fit', 'stale', 'used', 'new_screen', 'other_phone',
                                 'profile_changed', 'other_page', 'panel', 'reward', 'soil', 'background',
                                 'slow_mode', 'expired_during_check'])
def test_probe_reuses_only_current_unchanged_calibrated_frame(tmp_path, monkeypatch, case):
    size = (1260, 2844)
    device = SimpleNamespace(device='original', screen_size=size, verified_fingerprint='a'*64,
                             foreground_bundles=Mock(return_value={farm.STAR_BUNDLE}))
    runner = farm.FarmRunner(device, ASSETS, tmp_path, '作物', 60, ASSETS/'yellow.png', Event(), Mock())
    before, fresh = [Image.new('RGB', size) for _ in range(2)]
    frame = np.zeros((1920, 852, 3), dtype=np.uint8)
    layout = BoardLayout(530, 1052, 90, 43)
    cell = (2, 1)
    point = layout.point(*cell)
    runner.vision.grid = [cell]
    runner.vision.positions = object()
    runner.vision.remember_verified_frame(before, layout, from_outfit_profile=case != 'fresh_generic_proof',
                                           unchanged_pose=case != 'shifted_fit')
    runner.last_image = before
    runner.probe_reference = (before, (point,))
    runner._probe_capture = (before, 1.0 if case == 'stale' else 8.0, device.device,
                             runner.daily_grid_identity(), runner.vision.positions)
    if case == 'used':
        runner._probe_capture = None
    if case == 'new_screen':
        device.screen_size = (1316, 2832)
    if case == 'other_phone':
        device.verified_fingerprint = 'b'*64
    if case == 'profile_changed':
        runner.vision.positions = object()
    runner.vision.bgr = Mock(return_value=frame)
    runner.garden_page = Mock(side_effect=lambda shot, **_: (
        'space' if shot is before and case == 'other_page' else 'garden', .99, (425, 602)))
    runner.vision.clear_garden_frame = Mock(side_effect=lambda shot, *_a, **_kw:
                                            not (shot is before and case == 'panel'))
    runner.is_reward_popup = Mock(side_effect=lambda shot: shot is before and case == 'reward')
    if case == 'already_checked':
        runner._clean_probe_frame = before
    runner.slow_mode_enabled = Mock(return_value=case == 'slow_mode')
    tick = [10.0]
    def foreground():
        if case == 'expired_during_check':
            tick[0] = 20.0
        return {'other.app'} if case == 'background' else {farm.STAR_BUNDLE}
    device.foreground_bundles.side_effect = foreground
    runner.transition_screenshot = Mock(return_value=fresh)
    runner.vision.board_layout = Mock(return_value=layout)
    monkeypatch.setattr(farm.time, 'monotonic', lambda: tick[0])
    monkeypatch.setattr(farm, 'board_surface_shift', lambda *a: (0, 0))
    # Before and after use the same mock pixels; reject only the first call in
    # the soil case so that the legacy new-frame recovery still has evidence.
    monkeypatch.setattr(farm, 'probe_tile_supported', Mock(side_effect=[False, True])
                        if case == 'soil' else Mock(return_value=True))
    assert runner.checked_probe_point([point], 0) == point
    if case in ('same', 'fresh_generic_proof', 'already_checked'):
        runner.transition_screenshot.assert_not_called()
        runner.vision.board_layout.assert_called_once_with(before)
        if case == 'already_checked':
            runner.garden_page.assert_not_called()
            runner.is_reward_popup.assert_not_called()
    else:
        runner.transition_screenshot.assert_called_once()


@pytest.mark.parametrize('action', ['click', 'swipe', 'back'])
def test_touch_or_navigation_invalidates_capture_before_dispatch(tmp_path, action):
    device = SimpleNamespace(screen_size=(1260, 2844))
    runner = farm.FarmRunner(device, ASSETS, tmp_path, '作物', 60, ASSETS/'yellow.png', Event(), Mock())
    runner._probe_capture = object()
    def sent(*args, **kwargs):
        assert runner._probe_capture is None
    device.click = Mock(side_effect=sent)
    device.command = Mock(side_effect=sent)
    if action == 'click':
        runner.click((425, 1180))
        device.click.assert_called_once()
    elif action == 'swipe':
        runner.swipe((140, 500), (300, 500), 800)
        device.command.assert_called_once()
    else:
        runner.garden_input((), 'shell', 'uitest', 'uiInput', 'keyEvent', 'Back')
        device.command.assert_called_once()


@pytest.mark.parametrize('shift', [0, 6])
def test_outfit_match_marks_only_original_position_as_unchanged(shift, monkeypatch):
    vision = farm.FarmVision(ASSETS)
    image = Image.new('RGB', (1260, 2844))
    frame = np.zeros((1920, 852, 3), dtype=np.uint8)
    vision.positions = SimpleNamespace(values={'farm_outfit_profiles': [
        {'appearance': [], 'board': [530, 1052, 90, 43]},
    ]})
    vision.bgr = Mock(return_value=frame)
    vision.ground_match = Mock(return_value=(.45, (0, 0)))
    vision.is_garden_frame = Mock(return_value=True)
    vision.track_confirmed_layout = Mock(side_effect=lambda _frame, layout:
                                         layout.translated(shift, 0) if shift else layout)
    monkeypatch.setattr(farm, 'matches_outfit', lambda *_: True)
    assert vision.board_layout(image).point(0, 0) == (530 + shift, 1052)
    assert vision.used_outfit_profile(image)
    assert vision.verified_unchanged_outfit_pose is (not shift)
