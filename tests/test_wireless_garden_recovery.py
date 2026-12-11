import hashlib
import json
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from app import App, Device, forget_tcp_address, load_tcp_history, remember_tcp_address
from garden_control import GardenControl, GardenCoordinator, WirelessGardenRecovery

OLD = '192.168.1.5:43925'
NEW = '192.168.2.5:39999'
OTHER = '192.168.9.5:43925'
UDID = 'ab12' * 16
FINGERPRINT = hashlib.sha256(UDID.encode('ascii')).hexdigest()


def make_recovery(history, *, address=OLD):
    device = Mock(address=address, device=address, screen_size=(1260, 2844))
    device.device_fingerprint.return_value = FINGERPRINT
    device.connected_tcp_targets.return_value = set()
    control = GardenControl(threading.Event())
    control.start_farm({})
    log, restored = Mock(), Mock()
    recovery = WirelessGardenRecovery(device, control, lambda: history, log, restored)
    return recovery, log, restored


def test_garden_discovers_preconnected_tcp_target_and_recovers_from_history(tmp_path):
    from PIL import Image

    path = tmp_path / 'tcp_history.json'
    remember_tcp_address(path, NEW)
    messages = []
    device = Device('hdc', 'ocr', log=messages.append)
    control = GardenControl(threading.Event())
    control.start_farm({})
    events = Mock()
    app = Mock(stop=control.stop_all, tcp_history_path=path, events=events, log=messages.append)
    app.launch.side_effect = lambda work: work(device)
    clock = [0]
    offline = False
    attempted = []
    udid_targets = []

    def hdc(client, *args, **kwargs):
        if args == ('list', 'targets'):
            assert not offline
            return OLD
        if args == ('list', 'targets', '-v'):
            assert offline
            return '[Empty]'
        if args == ('shell', 'bm', 'get', '--udid'):
            udid_targets.append(client.device)
            return UDID
        if args == ('shell', 'echo', 'star-friend-online'):
            assert offline and client.device == OLD
            raise RuntimeError('[Fail][E001005] Device not found or connected')
        if args[0] == 'tconn':
            assert offline and client.device is None
            attempted.append(args[1])
            if args[1] == OLD:
                raise RuntimeError('Connect failed')
            assert args[1] == NEW
            return 'Connect OK'
        if args[:2] == ('shell', 'snapshot_display'):
            assert client.device == (NEW if offline else OLD)
            return ''
        if args[:2] == ('file', 'recv'):
            Image.new('RGB', (2, 4)).save(args[-1])
            return ''
        raise AssertionError(args)

    def run_tasks(coordinator):
        nonlocal offline
        assert control.accepts_wireless_reconnect
        assert coordinator.wireless.fingerprint == FINGERPRINT
        assert device.address == device.device == OLD
        assert attempted == []
        offline = True
        assert not coordinator.service_wireless()
        clock[0] = coordinator.connection_check_due
        assert not coordinator.service_wireless()
        assert coordinator.expected_device == device.address == device.device == NEW

    with patch('app.DATA', tmp_path), patch('app.FarmRunLock'), patch(
            'app.time.monotonic', side_effect=lambda: clock[0]), patch.object(
            Device, 'command', autospec=True, side_effect=hdc), patch.object(
            GardenCoordinator, '_run_tasks', autospec=True, side_effect=run_tasks):
        App.launch_garden(app, control)

    assert udid_targets == [OLD, NEW]
    assert attempted == [OLD, NEW]
    assert isinstance(app.start_screen_awake.call_args.args[2], WirelessGardenRecovery)
    assert events.put.call_args_list[0].args == (('wireless_target_changed', ('', OLD)),)
    assert events.put.call_args_list[-1].args == (('wireless_target_changed', (OLD, NEW)),)
    assert any(f'自动识别已连接的 TCP 目标 {OLD}' in message for message in messages)
    assert any(f'已接回 {OLD} → {NEW}' in message for message in messages)
    assert all(UDID not in message for message in messages)


def test_udid_parses_wireless_shell_output_and_redacts_failure():
    device = Device('hdc', 'ocr', OLD)
    device.device = OLD
    with patch.object(device, 'command', return_value=f'udid of current device is :\n{UDID.upper()}') as command:
        assert device.device_fingerprint() == FINGERPRINT
        command.assert_called_once_with('shell', 'bm', 'get', '--udid', timeout=4)
    with patch.object(device, 'command', side_effect=RuntimeError(f'fail {UDID}')):
        with pytest.raises(ConnectionError) as exc:
            device.device_fingerprint()
        assert UDID not in str(exc.value)
    with patch.object(device, 'command', return_value='0' * 64):
        with pytest.raises(ConnectionError, match='未返回有效标识'):
            device.device_fingerprint()


def test_wrong_phone_is_rejected_before_screenshot_and_only_new_connection_is_removed():
    device = Device('hdc', 'ocr', OLD)
    device.device = OLD
    log = Mock()
    with patch('app.time.monotonic', return_value=0), patch.object(
            Device, 'command', side_effect=['Connect OK', 'c9de' * 16, 'success']) as command, patch.object(
            Device, 'screenshot') as screenshot:
        with pytest.raises(ConnectionError, match='UDID 不匹配'):
            device.probe_wireless_target(OTHER, False, FINGERPRINT, 15, lambda: False, log)
    assert command.call_args_list[-1].args == ('tconn', OTHER, '-remove')
    screenshot.assert_not_called()
    assert device.device == OLD
    assert UDID not in str(log.call_args_list)


def test_same_phone_is_validated_with_current_screenshot_before_adoption(tmp_path):
    device = Device('hdc', 'ocr', OLD)
    device.device, device.screen_size = OLD, (1260, 2844)
    device._page_positions['farm'] = object()
    device._friend_search = object()
    seen = []

    def hdc(target, *args, **kwargs):
        seen.append((target.device, args, kwargs['timeout']))
        if args == ('shell', 'bm', 'get', '--udid'):
            return UDID
        if args[:2] == ('file', 'recv'):
            from PIL import Image
            Image.new('RGB', (2, 4)).save(args[-1])
        return ''

    with patch('app.DATA', tmp_path), patch('app.time.monotonic', return_value=0), patch.object(
            Device, 'command', autospec=True, side_effect=hdc):
        probe = device.probe_wireless_target(NEW, True, FINGERPRINT, 15, lambda: False, Mock())
    assert all(target == NEW and timeout <= 3 for target, _, timeout in seen)
    assert device.device == OLD
    device.adopt_wireless_target(probe)
    assert device.device == device.address == NEW
    assert device.screen_size == (2, 4)
    assert not device._page_positions and device._friend_search is None


def test_rotates_history_across_budgeted_rounds_then_backs_off():
    history = [f'phone{i}:43925' for i in range(9)]
    recovery, _, _ = make_recovery(history)
    clock = [0]
    handoff = Mock()

    def slow_failure(address, connected, fingerprint, deadline, cancelled, log):
        clock[0] += min(5.5, deadline - clock[0])
        raise TimeoutError('offline')

    recovery.device.probe_wireless_target.side_effect = slow_failure
    with patch('garden_control.time.monotonic', side_effect=lambda: clock[0]):
        recovery.disconnect(ConnectionError('offline'))
        for count in [2, 4, 6, 8, 10]:
            before = clock[0]
            assert recovery.ready()
            assert not recovery.attempt(handoff)
            assert clock[0] - before <= 15
            assert recovery.device.probe_wireless_target.call_count == count
            assert recovery.next_round - clock[0] == (300 if count == 10 else 10)
            clock[0] = recovery.next_round
        assert not recovery.tried
    assert [call.args[0] for call in recovery.device.probe_wireless_target.call_args_list] == [OLD, *history]
    handoff.assert_not_called()


def test_connected_candidate_precedes_offline_current_and_rebinds_one_shared_state():
    recovery, log, restored = make_recovery([NEW, OTHER])
    device = recovery.device
    device.connected_tcp_targets.return_value = {NEW, 'unrelated:43925'}
    device.probe_wireless_target.return_value = SimpleNamespace(device=NEW, screen_size=(1260, 2844))
    coordinator = GardenCoordinator(device, recovery.control, Mock(), Mock(), log, wireless=recovery)
    coordinator.farm = Mock(last_image=object())
    coordinator.farm_due = 600
    coordinator.orders = Mock(due=400)
    coordinator.friend = friend = Mock(last_image=object())
    coordinator.note_wireless_disconnect(ConnectionError('offline'))
    assert coordinator.defer_wireless_error(ConnectionError('order offline'))
    assert not coordinator.service_wireless()
    assert recovery.next_round is None
    assert coordinator.expected_device == NEW
    assert coordinator.farm_due == 600 and coordinator.orders.due == 400
    assert coordinator.farm.last_image is None and coordinator.farm.verify_pending_after_reconnect
    assert coordinator.friend is friend and friend.last_image is None
    assert device.probe_wireless_target.call_count == 1
    assert device.probe_wireless_target.call_args.args[:3] == (NEW, True, FINGERPRINT)
    restored.assert_called_once_with(OLD, NEW)


def test_manual_new_address_and_cancel_during_verification():
    recovery, _, restored = make_recovery([OTHER])
    c = recovery.control
    c.accepts_wireless_reconnect = True
    coordinator = GardenCoordinator(recovery.device, c, Mock(), Mock(), Mock(), wireless=recovery)
    c.request_wireless_reconnect(NEW)

    def pause(address, connected, fingerprint, deadline, cancelled, log):
        assert address == NEW and not cancelled()
        c.pause_farm()
        assert cancelled()
        return SimpleNamespace(device=NEW, screen_size=(1260, 2844))

    recovery.device.probe_wireless_target.side_effect = pause
    assert coordinator.service_wireless()
    recovery.device.adopt_wireless_target.assert_not_called()
    restored.assert_not_called()


def test_delete_history_updates_dropdown_and_preserves_current_input(tmp_path):
    path = tmp_path / 'tcp_history.json'
    path.write_text(json.dumps([OLD, NEW, OTHER]), encoding='utf8')
    address = Mock()
    address.get.return_value = NEW
    app = SimpleNamespace(tcp_address=address, tcp_history_path=path, tcp_box={}, log=Mock())
    App.delete_tcp_history(app)
    assert app.tcp_box['values'] == load_tcp_history(path) == [OLD, OTHER]
    address.set.assert_not_called()
    assert forget_tcp_address(path, NEW) == [OLD, OTHER]
    assert remember_tcp_address(path, NEW) == [NEW, OLD, OTHER]


def test_two_idle_probe_failures_schedule_shared_recovery_and_pause_cancels_it():
    recovery, _, _ = make_recovery([NEW])
    clock = [0]
    device = recovery.device
    device.check_connection.side_effect = ConnectionError('offline')
    coordinator = GardenCoordinator(device, recovery.control, Mock(), Mock(), Mock(), wireless=recovery)
    with patch('garden_control.time.monotonic', side_effect=lambda: clock[0]):
        coordinator.check_wireless_connection()
        assert recovery.next_round is None
        clock[0] = 30
        coordinator.check_wireless_connection()
        assert recovery.next_round == 30
        recovery.control.pause_farm()
        assert coordinator.service_wireless()
        device.probe_wireless_target.assert_not_called()


def test_missing_initial_udid_pauses_instead_of_trusting_the_same_address():
    device = Mock(address=OLD, device=OLD)
    device.device_fingerprint.side_effect = ConnectionError('读取 UDID 失败')
    control = GardenControl(threading.Event())
    control.start_farm({})
    control.start_friends()
    log = Mock()
    recovery = WirelessGardenRecovery(device, control, lambda: [NEW], log, Mock())
    coordinator = GardenCoordinator(device, control, Mock(), Mock(), log, wireless=recovery)
    coordinator.note_wireless_disconnect(ConnectionError('offline'))
    assert coordinator.service_wireless()
    assert not control.farm_enabled.is_set() and not control.friend_enabled.is_set()
    device.probe_wireless_target.assert_not_called()
    assert '原手机 UDID 不可用' in str(log.call_args_list)
