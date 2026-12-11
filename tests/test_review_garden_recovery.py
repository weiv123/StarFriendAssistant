import subprocess
import threading
from unittest.mock import Mock

import pytest

from garden_control import GardenControl, GardenCoordinator, ManualPhoneRequest, WirelessGardenRecovery


@pytest.mark.parametrize('manual', [False, True])
def test_wireless_final_probe_keeps_manual_target_and_bypasses_backoff(monkeypatch, manual):
    now = 100
    monkeypatch.setattr('garden_control.time.monotonic', lambda: now)
    control = GardenControl(threading.Event())
    control.start_farm({})
    control.accepts_wireless_reconnect = True
    control.wait = Mock()
    current, requested = '192.0.2.1:1234', '192.0.2.1:5678'
    phone = Mock(address=current, device=current)
    phone.device_fingerprint.return_value = 'a' * 64
    phone.connected_tcp_targets.return_value = set()
    phone.probe_wireless_target.side_effect = RuntimeError('test phone still offline')
    recovery = WirelessGardenRecovery(phone, control, lambda: (), Mock(), Mock())
    recovery.next_round = 400
    worker = GardenCoordinator(phone, control, Mock(), Mock(), Mock(),
                               wireless=recovery, offline_reminder=Mock())
    worker.connection_disconnected = True
    worker.farm_due = 121  # Final probe is eleven seconds before the reminder.
    if manual:
        assert control.request_wireless_reconnect(requested)

    assert worker.service_wireless()

    assert worker.reminder_final_probe
    assert phone.probe_wireless_target.call_args_list[0].args[0] == (requested if manual else current)


@pytest.mark.parametrize(('order_due', 'restore_until'), [(190, 121), (123, 117), (119, None)])
def test_manual_phone_restoration_has_time_after_work_times_out(monkeypatch, order_due, restore_until):
    now = 100
    monkeypatch.setattr('garden_control.time.monotonic', lambda: now)
    control = GardenControl(threading.Event())
    control.start_farm({})
    phone = Mock(device='phone', screen_size=(1260, 2844))
    control.manual_phone_device = phone
    log = Mock()
    worker = GardenCoordinator(phone, control, Mock(), Mock(), log)
    worker.generation = control.farm_generation
    worker.farm_due = 300
    worker.orders = Mock(due=190)

    def work(device, deadline):
        nonlocal now
        assert device is phone
        assert deadline == 112
        now = 113
        # Model the next order deadline changing during the operation.
        worker.orders.due = order_due
        raise subprocess.TimeoutExpired('mock phone work', 12)

    report, restore = Mock(), Mock()
    request = ManualPhoneRequest(work, report, 12, lambda request, _: request.answer(True), restore)
    assert control.request_manual_phone(request)

    assert worker.service_manual_phone()

    report.assert_called_once_with('手机操作超时，自动调度将继续，请重试。')
    if restore_until is None:
        restore.assert_not_called()
        log.assert_called_once()
    else:
        restore.assert_called_once_with(phone, restore_until)
    assert control.manual_phone_request is None
