import queue
import threading
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import app
from extreme_farm import ExtremeConfigurationError, ExtremeUnavailable, ExtremeResult


def controller():
    return SimpleNamespace(stop=threading.Event(), events=queue.Queue(), log=Mock(),
        require_garden_automation=Mock(), start_screen_awake=Mock(), screen_awake=Mock())


def test_extreme_menu_name_in_both_interfaces(tmp_path):
    from desktop_ui import DesktopWindow

    c = SimpleNamespace(tabs=Mock(), make_task_button=Mock(),
                        bind_extreme_phone=Mock(), count_extreme_orders=Mock())
    with (patch.object(app, 'DATA', tmp_path),
          patch.object(app, 'ttk', Mock()), patch.object(app.tk, 'StringVar')):
        app.App.build_extreme_tab(c)
    assert c.tabs.add.call_args.kwargs['text'] == '极限种植'
    farm_index = DesktopWindow.PAGES.index('自动种植')
    assert DesktopWindow.PAGES[farm_index + 1] == '极限种植'


def test_worker_one_cycle_uses_isolated_engine_and_releases_awake():
    c = controller()
    device = Mock()
    result = ExtremeResult(180, 9.2, 1, 'growing', 60)
    with patch.object(app, 'FarmRunLock', return_value=nullcontext()), patch.object(app, 'ExtremeFarmEngine') as engine:
        engine.return_value.run_cycle.return_value = result
        app.App.extreme_worker(c, device, '彩色向日葵', 50, run_once=True)
    engine.return_value.run_cycle.assert_called_once()
    c.screen_awake.stop.assert_called_once()
    assert c.events.get()[0] == 'extreme_status'


def test_worker_retries_transient_without_recreating_engine():
    c = controller()
    c.stop = Mock()
    c.stop.is_set.return_value = False
    c.stop.wait.side_effect = [False, True]
    with patch.object(app, 'FarmRunLock', return_value=nullcontext()), patch.object(app, 'ExtremeFarmEngine') as engine:
        engine.return_value.run_cycle.side_effect = [ExtremeUnavailable('短时遮挡'), ExtremeResult(10, 2, 1, 'growing')]
        app.App.extreme_worker(c, Mock(), '彩色向日葵', 50)
    assert engine.call_count == 1
    assert engine.return_value.run_cycle.call_count == 2
    assert c.stop.wait.call_args_list[0].args == (5,)


def test_worker_does_not_retry_wrong_device():
    c = controller()
    with patch.object(app, 'FarmRunLock', return_value=nullcontext()), patch.object(app, 'ExtremeFarmEngine') as engine:
        engine.return_value.run_cycle.side_effect = ExtremeConfigurationError('设备不匹配')
        with pytest.raises(ExtremeConfigurationError):
            app.App.extreme_worker(c, Mock(), '彩色向日葵', 50)
    engine.return_value.run_cycle.assert_called_once()
    c.screen_awake.stop.assert_called_once()


def test_start_does_not_take_over_existing_task():
    c = SimpleNamespace(running=True, launch=Mock())
    with patch.object(app.messagebox, 'showinfo'):
        assert app.App.start_extreme_farm(c) is False
    c.launch.assert_not_called()


def test_order_count_uses_same_lock_and_never_runs_crop_cycle():
    c = controller()
    with patch.object(app, 'FarmRunLock', return_value=nullcontext()) as lock, patch.object(app, 'ExtremeFarmEngine') as engine:
        engine.return_value.check_orders.return_value = dict(total=3, ready=1, refreshing=2)
        app.App.extreme_worker(c, Mock(), '彩色向日葵', 50, orders_only=True)
    lock.assert_called_once()
    engine.return_value.check_orders.assert_called_once()
    engine.return_value.run_cycle.assert_not_called()
    assert '订单总数 3' in c.events.get()[1]


def test_order_deadline_wakes_before_crop():
    c = controller()
    c.stop = Mock()
    c.stop.is_set.return_value = False
    c.stop.wait.return_value = True
    with patch.object(app, 'FarmRunLock', return_value=nullcontext()), patch.object(app, 'ExtremeFarmEngine') as engine:
        engine.return_value.run_cycle.return_value = ExtremeResult(180, 2, 1, 'growing', 30)
        app.App.extreme_worker(c, Mock(), '彩色向日葵', 50)
    c.stop.wait.assert_called_once_with(30)


def test_order_wake_counts_readonly_without_running_crop_again():
    c = controller()
    c.stop = Mock()
    c.stop.is_set.return_value = False
    c.stop.wait.side_effect = [False, True]
    with (patch.object(app, 'FarmRunLock', return_value=nullcontext()),
          patch.object(app, 'ExtremeFarmEngine') as engine):
        engine.return_value.run_cycle.return_value = ExtremeResult(180, 2, 1, 'growing', 30)
        engine.return_value.check_orders.return_value = dict(total=3, ready=1, refreshing=2)
        app.App.extreme_worker(c, Mock(), '彩色向日葵', 50)
    engine.return_value.run_cycle.assert_called_once()
    engine.return_value.check_orders.assert_called_once()
    assert '订单总数 3' in c.events.queue[-1][1]


def test_extreme_task_state_and_stop_are_exclusive():
    c = SimpleNamespace(running=True, foreground_task='extreme', stop=threading.Event())
    assert app.App.task_button_state(c, 'extreme') == 'active'
    c.stop.set()
    assert app.App.task_button_state(c, 'extreme') == 'stopping'
    c.foreground_task = 'comments'
    assert app.App.task_button_state(c, 'extreme') == 'idle'
