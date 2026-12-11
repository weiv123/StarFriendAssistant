from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import farm


def make_runner(results, launch_error=None):
    runner = object.__new__(farm.FarmRunner)
    runner.stop = Event()
    runner.auto_open = True
    runner.overlay_when_star_closed = False
    runner.log = Mock()
    runner.wait = Mock()
    runner.vision = object()
    runner.device = SimpleNamespace(
        foreground_bundles=Mock(side_effect=results),
        start_star_service=Mock(side_effect=launch_error))
    frame = object()
    runner.transition_screenshot = Mock(return_value=frame)
    runner.locate_open_garden = Mock(return_value=frame)
    runner.close_overlay = Mock(return_value=frame)
    return runner


@pytest.mark.parametrize('transient', [set(), RuntimeError('launch transition')])
def test_successful_launch_rechecks_unknown_foreground_without_extra_capture(transient):
    runner = make_runner([{'other'}, transient, {farm.STAR_BUNDLE}])
    runner.prepare_garden()
    runner.wait.assert_called_once_with(.3)
    runner.transition_screenshot.assert_called_once()
    runner.locate_open_garden.assert_called_once()


def test_fast_retries_are_bounded_then_use_normal_wait():
    runner = make_runner([{'other'}, set(), set(), set(), {farm.STAR_BUNDLE}])
    runner.prepare_garden()
    assert [c.args for c in runner.wait.call_args_list] == [(.3,), (.3,), (2,)]
    runner.transition_screenshot.assert_called_once()


def test_failed_launch_retains_normal_wait():
    runner = make_runner([{'other'}, set(), {farm.STAR_BUNDLE}], RuntimeError('failed'))
    runner.prepare_garden()
    runner.wait.assert_called_once_with(2)


def test_lock_after_launch_still_propagates_without_capture():
    runner = make_runner([{'other'}, farm.FarmDeviceLocked('locked')])
    with pytest.raises(farm.FarmDeviceLocked):
        runner.prepare_garden()
    runner.wait.assert_not_called()
    runner.transition_screenshot.assert_not_called()


def test_confirmed_other_app_uses_normal_wait_and_consumes_fast_budget():
    runner = make_runner([{'other'}, {'other'}, set(), {farm.STAR_BUNDLE}])
    runner.prepare_garden()
    assert [c.args for c in runner.wait.call_args_list] == [(2,), (2,)]


def test_already_foreground_has_no_added_query_or_wait():
    runner = make_runner([{farm.STAR_BUNDLE}])
    runner.prepare_garden()
    runner.device.foreground_bundles.assert_called_once()
    runner.device.start_star_service.assert_not_called()
    runner.wait.assert_not_called()
    runner.transition_screenshot.assert_called_once()
