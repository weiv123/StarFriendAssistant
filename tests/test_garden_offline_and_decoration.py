import json
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from PIL import Image, ImageDraw

from farm import FarmRunner, FarmVision, GardenPositionUnavailable
from garden_control import GardenControl, GardenCoordinator, ManualPhoneRequest
from harvest_reminder import (arm_automatic_reminder, automatic_reminder_data, cancel_automatic_reminder,
                              execute_harvest_reminder, remember_maturity_identity)
from page_positions import PagePositions
from scheduling import ScheduleError, read_job
from wol_notifications import sync_pairing_target
from wol_push import Pairing, PairingStore

ROOT = Path(__file__).resolve().parents[1]
OLD = '10.0.0.1:1234'
NEW = '10.0.0.2:1234'
FINGERPRINT = 'a' * 64
KEY = 'b' * 32


def test_pairing_migration_preserves_credentials_and_rejects_another_phone(tmp_path):
    store = PairingStore(tmp_path)
    pair = Pairing(OLD, KEY, 'push-token', 'c' * 64, 'd' * 64, 2, FINGERPRINT)
    store.save(pair)
    stop = threading.Event()
    assert sync_pairing_target(tmp_path, 'hdc', NEW, 'f' * 64, stop) is None
    assert store.load() == pair
    with patch('wol_notifications.WolPhone') as phone:
        assert sync_pairing_target(tmp_path, 'hdc', NEW, FINGERPRINT, stop) == pair
        phone.assert_not_called()
    saved = store.load()
    assert (saved.target, saved.key, saved.token, saved.public_send, saved.public_subscription) == (
        NEW, KEY, pair.token, pair.public_send, pair.public_subscription)


def test_legacy_pairing_requires_old_registration(tmp_path):
    store = PairingStore(tmp_path)
    pair = Pairing(OLD, KEY, 'push-token')
    store.save(pair)
    with patch('wol_notifications.WolPhone') as phone:
        request = phone.return_value.request
        request.return_value = {'ok': True, 'pushToken': 'unexpected'}
        assert sync_pairing_target(tmp_path, 'hdc', NEW, FINGERPRINT, threading.Event()) is None
        request.return_value = {'ok': True, 'pushToken': pair.token}
        assert sync_pairing_target(tmp_path, 'hdc', NEW, FINGERPRINT, threading.Event()) == pair
        request.assert_called_with('pushRegistration', pairingKey=KEY)
    assert store.load().fingerprint == FINGERPRINT


def test_offline_reminder_uses_first_deadline_and_resets_on_recovery():
    control = GardenControl(threading.Event())
    control.start_farm({'minutes': 60})
    reminder, restored = Mock(), Mock()
    worker = GardenCoordinator(SimpleNamespace(device=OLD), control, Mock(), Mock(), Mock(),
                               offline_reminder=reminder, connection_restored=restored)
    worker.farm_due = 200
    worker.orders = SimpleNamespace(due=150)
    worker.connection_disconnected = True
    with patch('garden_control.time.monotonic', return_value=139.9) as clock:
        worker.service_offline_reminder()
        reminder.assert_not_called()
        clock.return_value = 140
        worker.service_offline_reminder()
        worker.service_offline_reminder()
        reminder.assert_called_once_with(OLD, 60)
        worker.note_connection_restored()
        worker.service_offline_reminder()
        restored.assert_called_once_with(OLD)
        assert reminder.call_count == 1


def test_automatic_reminder_keeps_maturity_and_survives_tcp_change(tmp_path):
    store = PairingStore(tmp_path)
    pair = Pairing(OLD, KEY, 'push-token', fingerprint=FINGERPRINT)
    store.save(pair)
    (tmp_path / 'farm_maturity.json').write_text(json.dumps({'target': OLD, 'maturity_at': 1002}))
    remember_maturity_identity(tmp_path, pair, FINGERPRINT)
    assert sync_pairing_target(tmp_path, 'hdc', NEW, FINGERPRINT, threading.Event()) == pair
    sender = Mock()
    sender.send.return_value = SimpleNamespace(outcome='accepted', request_id='')
    with patch('harvest_reminder.PushSender.for_pairing', return_value=sender), \
         patch('scheduling.register_task') as register, patch('harvest_reminder.time.time', return_value=1001.7) as clock:
        sender.harvest_subscription_enabled.return_value = False
        with pytest.raises(ScheduleError, match='订阅'):
            arm_automatic_reminder(tmp_path, ROOT, NEW, 60, Mock(), FINGERPRINT)
        register.assert_not_called()
        sender.harvest_subscription_enabled.return_value = True
        job = arm_automatic_reminder(tmp_path, ROOT, NEW, 60, Mock(), FINGERPRINT)
        assert job['next_run_at'] == 1002 and job['trigger_at'] > 1002
        assert read_job(tmp_path) is None
        assert sync_pairing_target(tmp_path, 'hdc', OLD, FINGERPRINT, threading.Event()) is not None
        clock.return_value = 1004
        with patch('harvest_reminder.windows_uptime', return_value=1000):
            assert execute_harvest_reminder(tmp_path, Mock(), automatic=True)
        sender.send.assert_called_once()
        with patch('scheduling.unregister_job') as unregister:
            assert cancel_automatic_reminder(tmp_path, OLD, FINGERPRINT)
            unregister.assert_called_once_with(job['task_name'])
    assert read_job(automatic_reminder_data(tmp_path))['status'] == 'cancelled'


@pytest.mark.parametrize('stamp', ('180943', '181041'))
def test_decorated_plot_replay_and_fresh_frame_check(tmp_path, stamp):
    paths = ROOT.joinpath('data', 'farm_diagnostics').glob(f'20261208_{stamp}*_pause_*.jpg')
    path = next((path for path in paths if '_marked' not in path.stem), None)
    if path is None:
        pytest.skip('本机故障截图不随仓库分发')
    with Image.open(path) as image:
        positions = PagePositions(tmp_path, 'phone', image.size, 'farm')
        vision = FarmVision(ROOT / 'assets' / 'farm', positions)
        with pytest.raises(GardenPositionUnavailable):
            vision.board_position(image, force=True)
        runner = object.__new__(FarmRunner)
        runner.vision, runner.data, runner.stop, runner.log = vision, tmp_path, threading.Event(), Mock()
        runner.device = SimpleNamespace(device='phone')
        runner.screenshot = Mock(return_value=image.copy())
        with patch('farm.model_endpoint') as model, patch('farm.propose_garden_board', return_value=(0, 1540, 1260, 2300)) as propose:
            model.return_value.__enter__.return_value = 8080, None
            runner.calibrate_decorated_board(image, True, lambda previews: 0)
            propose.assert_called_once_with(image, port=8080, key=None)
        assert len(vision.detect_grid(image.copy())) == 24
        occluded = image.copy()
        ImageDraw.Draw(occluded).rectangle((0, 1500, image.width, 2350), fill='black')
        with pytest.raises(GardenPositionUnavailable):
            vision.board_position(occluded)
        before = positions.path.read_bytes()
        runner.screenshot.return_value = occluded
        with pytest.raises(GardenPositionUnavailable, match='新截图'):
            runner.calibrate_decorated_board(image, False, lambda previews: 0)
        assert positions.path.read_bytes() == before


def test_my_garden_menu_uses_grid_calibration():
    from app import App

    app = Mock()
    App.redetect_page(app, '我的花园')
    app.redetect_farm_grid.assert_called_once_with(title='重新识别页面位置 · 我的花园')


@pytest.mark.parametrize('saved', (False, True))
def test_grid_repair_can_use_recovery_time_but_keeps_unfixed_retry(saved):
    control = GardenControl(threading.Event())
    control.start_farm({'minutes': 60})
    phone = SimpleNamespace(device='phone', screen_size=(1260, 2844))
    worker = GardenCoordinator(phone, control, Mock(), Mock(), Mock())
    worker.generation = control.farm_generation
    control.manual_phone_device = phone
    work, report = Mock(return_value=saved), Mock()
    with patch('garden_control.time.monotonic', return_value=100):
        worker.retries['种植'] = (105, GardenPositionUnavailable('边缘模板不匹配'))
        request = ManualPhoneRequest(work, report, 45, repair_garden=True)
        assert control.request_manual_phone(request)
        assert worker.service_manual_phone()
    work.assert_called_once_with(phone, 145)
    report.assert_not_called()
    assert worker.waiting_for_garden_position() is not saved


def test_verified_garden_refits_on_shifted_live_view(tmp_path):
    from farm_board import verify_open_layout

    diagnostics = ROOT / 'data' / 'farm_diagnostics'
    original = diagnostics / '20261208_195359_live_board_debug.jpg'
    shifted = diagnostics / '20261208_194447_767279_pause_0b81f9.jpg'
    if not (original.is_file() and shifted.is_file()):
        pytest.skip('本机真机画面不随仓库分发')
    with Image.open(original) as base, Image.open(shifted) as fresh:
        positions = PagePositions(tmp_path, 'phone', base.size, 'farm')
        vision = FarmVision(ROOT / 'assets' / 'farm', positions)
        candidates, _ = vision.preview_layouts(base)
        layout, expected = candidates[0]
        positions.save(confirmed_board=(layout.x, layout.y, layout.dx, layout.dy))
        assert not verify_open_layout(vision.bgr(fresh), layout)
        assert vision.board_layout(fresh) != layout
        assert vision.detect_grid(fresh) == expected
        # A scene shift that clips a click center cannot reuse this calibration.
        clipped = fresh.copy()
        clipped.paste(fresh.crop((150, 1550, fresh.width, 2320)), (0, 1550))
        ImageDraw.Draw(clipped).rectangle((fresh.width - 150, 1550, fresh.width, 2320), fill='black')
        assert vision.track_confirmed_layout(vision.bgr(clipped), layout) is None


def test_confirmed_grid_survives_mature_crop_cover(tmp_path):
    from farm_board import confirmed_layout, verify_open_layout

    diagnostics = ROOT / 'data' / 'farm_diagnostics'
    original = diagnostics / '20261208_195359_live_board_debug.jpg'
    mature = diagnostics / '20261208_201715_030780_pause_01605e.jpg'
    if not (original.is_file() and mature.is_file()):
        pytest.skip('本机真机画面不随仓库分发')
    with Image.open(original) as base, Image.open(mature) as fresh:
        positions = PagePositions(tmp_path, 'phone', base.size, 'farm')
        vision = FarmVision(ROOT / 'assets' / 'farm', positions)
        candidates, _ = vision.preview_layouts(base)
        layout, plots = candidates[0]
        positions.save(confirmed_board=(layout.x, layout.y, layout.dx, layout.dy))
        saved = confirmed_layout(positions.values['confirmed_board'])
        frame = vision.bgr(fresh)
        assert not verify_open_layout(frame, saved)
        assert verify_open_layout(frame, saved, confirmed=True)
        assert vision.plot_points(fresh, plots) == [saved.point(*plot) for plot in plots]

        covered = fresh.copy()
        ImageDraw.Draw(covered).rectangle((0, 2140, 840, 2310), fill='black')
        assert vision.is_garden_frame(vision.bgr(covered))
        assert not verify_open_layout(vision.bgr(covered), saved, confirmed=True)
        assert vision.track_confirmed_layout(vision.bgr(covered), saved) is None


def test_front_edges_disambiguate_shift_after_harvest(tmp_path):
    diagnostics = ROOT / 'data' / 'farm_diagnostics'
    original = diagnostics / '20261208_195359_live_board_debug.jpg'
    empty = diagnostics / '20261208_202007_103800_pause_13d7e2.jpg'
    if not (original.is_file() and empty.is_file()):
        pytest.skip('本机真机画面不随仓库分发')
    with Image.open(original) as base, Image.open(empty) as fresh:
        positions = PagePositions(tmp_path, 'phone', base.size, 'farm')
        vision = FarmVision(ROOT / 'assets' / 'farm', positions)
        candidates, _ = vision.preview_layouts(base)
        layout, plots = candidates[0]
        positions.save(confirmed_board=(layout.x, layout.y, layout.dx, layout.dy))
        refitted = vision.board_layout(fresh)
        assert refitted != layout
        assert vision.detect_grid(fresh) == plots
        assert len(vision.plot_points(fresh, plots)) == 24
