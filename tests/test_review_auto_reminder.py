import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from harvest_reminder import (arm_automatic_reminder, automatic_reminder_data, cancel_automatic_reminder,
                              execute_harvest_reminder, pairing_id)
from scheduling import FarmRunLock, HARVEST_REMINDER, read_job, write_job
from wol_push import Pairing, PairingStore


TARGET = '10.0.0.1:1234'
FINGERPRINT = 'a' * 64


def make_pairing(data):
    pairing = Pairing(TARGET, 'b' * 32, 'test-token', fingerprint=FINGERPRINT)
    PairingStore(data).save(pairing)
    return pairing


@pytest.mark.parametrize('now, minutes, first_trigger, catch_up, catch_up_end', [
    (990, 5, 1000, None, None),
    (1059, 5, 1300, None, None),
    (1010, 5, 1300, 1012, 1060),
    (1005, .1, 1012, 1007, 1012),
])
def test_recurrence_stays_on_maturity_phase(tmp_path, now, minutes, first_trigger, catch_up, catch_up_end):
    make_pairing(tmp_path)
    (tmp_path / 'farm_maturity.json').write_text(json.dumps({'target': TARGET, 'maturity_at': 1000}))
    sender = Mock()
    sender.harvest_subscription_enabled.return_value = True
    with patch('harvest_reminder.PushSender.for_pairing', return_value=sender), \
         patch('harvest_reminder.time.time', return_value=now), patch('scheduling.powershell') as powershell:
        job = arm_automatic_reminder(tmp_path, tmp_path, TARGET, minutes, Mock(), FINGERPRINT)
    assert job['next_run_at'] == 1000
    assert job['trigger_at'] == first_trigger
    assert job.get('catch_up_at') == catch_up
    script = powershell.call_args.args[0]
    assert f'FromUnixTimeMilliseconds({first_trigger * 1000} + $phase' in script
    if catch_up is None:
        assert '$catchUp' not in script
    else:
        assert f'$catchUpAt=[DateTimeOffset]::FromUnixTimeMilliseconds({catch_up * 1000})' in script
        assert f'$catchUp.EndBoundary=[DateTimeOffset]::FromUnixTimeMilliseconds({catch_up_end * 1000})' in script
        assert '$triggers = @($triggers) + $catchUp' in script


def make_job(data, pairing):
    folder = automatic_reminder_data(data)
    folder.mkdir()
    job = {'task_name': 'StarGarden_' + '1' * 24, 'event_id': '2' * 32,
           'target': TARGET, 'pairing_id': pairing_id(pairing), 'kind': HARVEST_REMINDER,
           'automatic': True, 'status': 'armed', 'next_run_at': 1000, 'repeat_seconds': 300}
    write_job(folder, job)
    return folder, job


def test_unconfirmed_maturity_reports_separate_local_issue_without_scheduling(tmp_path):
    from harvest_reminder import HarvestMaturityUnconfirmed
    make_pairing(tmp_path)
    sender=Mock()
    sender.harvest_subscription_enabled.return_value=True
    with patch('harvest_reminder.PushSender.for_pairing',return_value=sender), \
         patch('scheduling.powershell') as schedule:
        with pytest.raises(HarvestMaturityUnconfirmed,match='可靠成熟时间'):
            arm_automatic_reminder(tmp_path,tmp_path,TARGET,60,Mock(),FINGERPRINT)
    schedule.assert_not_called()


@pytest.mark.parametrize('outcome', ['cancelled', 'accepted'])
def test_reconnect_during_send_cancels_without_waiting_for_lock(tmp_path, outcome):
    folder, job = make_job(tmp_path, make_pairing(tmp_path))
    sender = Mock()

    def send(token, event, ttl, is_current):
        assert is_current()
        assert not cancel_automatic_reminder(tmp_path, TARGET, 'c' * 64, defer_if_busy=True)
        assert is_current()
        assert cancel_automatic_reminder(tmp_path, TARGET, FINGERPRINT, defer_if_busy=True)
        assert not is_current()
        return SimpleNamespace(outcome=outcome, request_id='')

    sender.send.side_effect = send
    with patch('harvest_reminder.PushSender.for_pairing', return_value=sender), \
         patch('harvest_reminder.time.time', return_value=1001), \
         patch('harvest_reminder.windows_uptime', return_value=1000), \
         patch('scheduling.unregister_job') as unregister:
        assert execute_harvest_reminder(tmp_path, Mock(), automatic=True) is (outcome == 'accepted')
        sender.send.assert_called_once()
        unregister.assert_called_once_with(job['task_name'])
    assert read_job(folder)['status'] == 'cancelled'
    assert not list(folder.glob('cancel_*.pending'))


@pytest.mark.parametrize('replace_job', [False, True])
def test_pending_cancellation_is_limited_to_original_episode(tmp_path, replace_job):
    folder, job = make_job(tmp_path, make_pairing(tmp_path))
    with FarmRunLock(folder):
        assert cancel_automatic_reminder(tmp_path, TARGET, FINGERPRINT, defer_if_busy=True)
        assert read_job(folder)['status'] == 'armed'
    if replace_job:
        write_job(folder, {**job, 'event_id': '3' * 32})
    sender = Mock()
    sender.send.return_value = SimpleNamespace(outcome='accepted', request_id='')
    with patch('harvest_reminder.PushSender.for_pairing', return_value=sender), \
         patch('harvest_reminder.time.time', return_value=1001), \
         patch('harvest_reminder.windows_uptime', return_value=1000), \
         patch('scheduling.unregister_job') as unregister:
        assert execute_harvest_reminder(tmp_path, Mock(), automatic=True) is replace_job
        if replace_job:
            unregister.assert_not_called()
            sender.send.assert_called_once()
            assert read_job(folder)['status'] == 'armed'
        else:
            unregister.assert_called_once_with(job['task_name'])
            sender.send.assert_not_called()
            assert read_job(folder)['status'] == 'cancelled'
