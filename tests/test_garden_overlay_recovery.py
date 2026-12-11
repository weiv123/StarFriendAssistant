import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import farm
import garden_control
from garden_control import GardenCoordinator


def frame(kind, size=(1316, 2832)):
    return SimpleNamespace(kind=kind, size=size)


def runner(*frames):
    r = farm.FarmRunner.__new__(farm.FarmRunner)
    r.stop = threading.Event()
    r.log = Mock()
    r.device = SimpleNamespace(foreground_bundles=Mock(return_value={farm.STAR_BUNDLE}))
    r.garden_input = Mock()
    r.click = Mock(side_effect=AssertionError('blind click'))
    r.pending_phase = None
    r.confirmed_countdown_frame = None
    r.confirmed_harvest_frame = None
    r.wait = Mock()
    r.vision = SimpleNamespace(
        overlay_scores=lambda f: (.92 if f.kind == 'basket' else 0, .94 if f.kind == 'tray' else 0),
        countdown_popup_score=lambda f: .96 if f.kind == 'timer' else 0,
        board_position=Mock())
    r.transition_screenshot = Mock(side_effect=frames)
    r.garden_page = lambda f: (f.kind, 1., None)
    r.is_reward_popup = lambda f: f.kind == 'reward'
    r.check_home_grid = Mock()
    return r


@pytest.mark.parametrize('kind', ['timer', 'basket', 'tray'])
def test_verified_panel_uses_one_back_then_validates_home(kind):
    clean = frame('garden')
    r = runner(frame(kind), frame(kind), clean)
    assert r.close_overlay(frame(kind)) is clean
    r.garden_input.assert_called_once_with((), 'shell', 'uitest', 'uiInput', 'keyEvent', 'Back')
    r.check_home_grid.assert_called_once_with(clean)


@pytest.mark.parametrize('kind', ['unknown', 'reward'])
def test_unknown_or_reward_uses_recoverable_path_without_input(kind):
    r = runner(frame(kind))
    with pytest.raises(farm.FarmNeedsReview) as error:
        r.dismiss_garden_overlay()
    assert not GardenCoordinator.waiting_for_calibration(error.value)
    assert not GardenCoordinator.needs_manual_return(error.value)
    r.garden_input.assert_not_called()


def test_pending_unchanged_when_back_ignored():
    r = runner(*(frame('timer') for _ in range(4)))
    r.pending_phase = '播种'
    with pytest.raises(farm.PostBatchGardenUnavailable):
        r.dismiss_garden_overlay()
    assert r.pending_phase == '播种'
    assert r.garden_input.call_count == 1


def test_foreign_foreground_and_cancellation_never_send_back():
    r = runner(frame('tray'), frame('tray'))
    r.device.foreground_bundles.side_effect = [{farm.STAR_BUNDLE}, {'another-app'}]
    with pytest.raises(farm.FarmForegroundUnavailable):
        r.dismiss_garden_overlay()
    r.stop.set()
    with pytest.raises(farm.FarmStopped, match='暂停'):
        r.dismiss_garden_overlay()
    r.garden_input.assert_not_called()


def test_changed_dimensions_and_duplicate_capture_not_proof():
    pic = frame('timer')
    for other in (pic, frame('timer', (852, 1920)), frame('basket')):
        r = runner(pic, other)
        with pytest.raises(farm.FarmNeedsReview):
            r.dismiss_garden_overlay()
        r.garden_input.assert_not_called()


def test_panel_already_gone_on_second_frame_does_not_send_back():
    clean = frame('garden')
    r = runner(frame('timer'), clean)
    assert r.dismiss_garden_overlay() is clean
    r.garden_input.assert_not_called()


def test_only_confirmed_space_uses_verified_return_and_failure_is_recoverable():
    space = frame('space')
    r = runner(frame('timer'), frame('timer'), space)
    r.return_from_space = Mock(side_effect=farm.GardenReturnRequired('按钮消失'))
    with pytest.raises(farm.FarmNeedsReview) as error:
        r.dismiss_garden_overlay()
    assert not GardenCoordinator.needs_manual_return(error.value)
    r.return_from_space.assert_called_once_with(space)


@pytest.mark.parametrize('pending,delay', [(None, garden_control.RECOVERY_INTERVAL),
                                         ('收获', garden_control.POST_BATCH_RECOVERY_INTERVAL)])
def test_actual_dispatch_sets_recovery_deadline_and_preserves_pending(pending, delay, monkeypatch):
    r = runner(frame('unknown'))
    r.pending_phase = pending
    with pytest.raises(farm.FarmStopped) as error:
        r.dismiss_garden_overlay()
    coordinator = GardenCoordinator.__new__(GardenCoordinator)
    coordinator.farm = r
    r.diagnostic = Mock()
    coordinator.capture = coordinator.alerts = None
    coordinator.defer_wireless_error = lambda _: False
    coordinator.log = Mock()
    coordinator.retries = {}
    coordinator.recovery_attempts = {'种植': 0}
    coordinator.control = SimpleNamespace(auto_recover=True)
    monkeypatch.setattr(garden_control.time, 'monotonic', lambda: 1000.)
    coordinator.defer_recovery('种植', error.value)
    assert coordinator.retries['种植'] == (1000. + delay, error.value)
    assert r.pending_phase == pending
    coordinator.control.auto_recover = False
    coordinator.pause_failed = Mock()
    coordinator.defer_recovery('种植', error.value)
    coordinator.pause_failed.assert_called_once_with('种植', error.value)
    assert not coordinator.retries
