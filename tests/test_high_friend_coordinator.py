import threading
import time
from unittest.mock import Mock, patch

import pytest

from garden_control import GardenControl, GardenCoordinator


def test_friend_modes_are_exclusive_and_record_switch_defaults_off():
    control = GardenControl(threading.Event())
    control.start_friends()
    assert control.runtime_settings()['friend_mode'] == 'normal'
    assert control.runtime_settings()['friend_high_record'] is False
    with pytest.raises(RuntimeError, match='暂停'):
        control.start_friends(mode='high')
    control.pause_friends()
    with pytest.raises(RuntimeError, match='暂停'):
        control.start_friends(mode='high')
    control.acknowledge_pauses()
    control.start_friends(mode='high', record_high=True)
    assert control.runtime_settings()['friend_mode'] == 'high'
    assert control.runtime_settings()['friend_high_record'] is True


def test_high_round_state_survives_recreated_harvester_and_preemption():
    stop = threading.Event()
    control = GardenControl(stop)
    control.start_friends(mode='high')
    log = Mock()
    make = Mock(side_effect=[object(), object()])
    coordinator = GardenCoordinator(Mock(device='phone'), control, Mock(), make, log)
    states = []

    def high(_deadline, _should_stop, state):
        states.append(state)
        if len(states) == 2:
            stop.set()
            return False
        return None

    first, second = (Mock(run_high=Mock(side_effect=high)) for _ in range(2))
    with patch('friend_harvest.FriendHarvester', side_effect=[first, second]):
        coordinator._run_tasks()
    assert len(states) == 2 and states[0] is states[1]
    assert not first.run.called and not second.run.called
    assert any('重新搜索名单' in call.args[0] for call in log.call_args_list)


def test_planting_wait_uses_high_search_and_the_same_task_lifecycle():
    stop = threading.Event()
    control = GardenControl(stop)
    control.start_farm({'friend_harvest_high':True,'friend_refresh_interval_seconds':75})
    assert control.farm_enabled.is_set() and control.friend_enabled.is_set()
    assert control.runtime_settings()['friend_mode']=='high'
    helper=Mock()
    helper.run_high.side_effect=lambda *_: (stop.set() or False)
    coordinator=GardenCoordinator(Mock(device='phone'),control,Mock(),Mock(return_value=object()),Mock())
    coordinator.set_farm=Mock()
    coordinator.order_deadline=Mock(return_value=None)
    coordinator.farm_due=time.monotonic()+90
    control.wait=lambda *_: stop.set()
    with patch('friend_harvest.FriendHarvester', return_value=helper):
        coordinator._run_tasks()
    helper.run_high.assert_called_once()
    helper.run.assert_not_called()
    assert helper.run_high.call_args.args[0] == coordinator.farm_due
    assert 74 <= coordinator.friend_due-time.monotonic() <= 75
    stop.clear()
    control.pause_friends()
    assert control.farm_enabled.is_set() and not control.friend_enabled.is_set()


def test_planting_wait_does_not_take_over_an_active_normal_friend_task():
    control=GardenControl(threading.Event())
    control.start_friends()
    with pytest.raises(RuntimeError,match='暂停普通好友'):
        control.start_farm({'friend_harvest_high':True})
    assert not control.farm_enabled.is_set()
    assert control.friend_enabled.is_set() and control.runtime_settings()['friend_mode']=='normal'
    control.pause_friends()
    control.acknowledge_pauses()
    control.start_farm({'friend_harvest_high':True})
    control.start_farm({'friend_harvest_high':True})
    assert control.runtime_settings()['friend_mode']=='high'
    control.pause_farm()
    assert not control.farm_enabled.is_set() and control.friend_enabled.is_set()


def test_bounded_search_cleanup_is_not_repeated_when_coordinator_pauses():
    from friend_harvest import FriendHarvestNeedsReview
    stop=threading.Event()
    control=GardenControl(stop)
    control.start_friends(mode='high')
    helper=Mock()
    helper.run_high.side_effect=FriendHarvestNeedsReview('已尝试返回两次',cleanup_attempted=True)
    coordinator=GardenCoordinator(Mock(device='phone'),control,Mock(),Mock(return_value=object()),Mock())
    coordinator.ensure_friend_home=Mock()
    control.wait=lambda *_: stop.set()
    with patch('friend_harvest.FriendHarvester',return_value=helper):
        coordinator._run_tasks()
    coordinator.ensure_friend_home.assert_not_called()
    assert not control.friend_enabled.is_set()
    assert coordinator.friend_needs_home
