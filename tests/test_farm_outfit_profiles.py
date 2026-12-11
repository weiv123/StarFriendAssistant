from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import pytest
from PIL import Image

from app import Device
from farm import FarmRunner, FarmVision, GardenPositionUnavailable
from farm_board import BoardLayout, matches_outfit, outfit_signature, outfit_view
from page_positions import PagePositions


ROOT = Path(__file__).resolve().parents[1]


def connected_phone(target, fingerprint, size=(1260, 2844)):
    phone = Device('hdc', None)
    phone.device, phone.screen_size = target, size
    phone.device_fingerprint = Mock(return_value=fingerprint)
    return phone


def test_outfit_file_follows_full_verified_phone_not_endpoint(monkeypatch, tmp_path):
    monkeypatch.setattr('app.DATA', tmp_path)
    first = connected_phone('phone:1001', 'a' * 64)
    store = first.farm_outfit_positions()
    store.save(farm_outfit_profiles=[{'board': [500, 1150, 86, 42]}])
    assert first.farm_outfit_positions() is store
    first.device_fingerprint.assert_called_once_with(timeout=2)

    # A different connection (manual, scheduled or wireless) looks up the
    # same persistent file after verifying the hardware, not the address.
    other_port = connected_phone('phone:1002', 'a' * 64)
    reread = other_port.farm_outfit_positions()
    assert reread.path == store.path
    assert reread.values == store.values
    assert other_port.page_positions('farm').path != first.page_positions('farm').path
    assert other_port.page_positions('farm_seedbar').path != first.page_positions('farm_seedbar').path
    reread.save(farm_outfit_profiles=[{'board': [505, 1150, 86, 42]}])
    assert first.reload_page_positions() == {'farm'}
    assert store.values == reread.values

    # Even an identical log prefix does not identify the same phone.
    other_phone = connected_phone('phone:1001', 'a' * 16 + 'b' * 48)
    assert other_phone.farm_outfit_positions().values == {}
    other_size = connected_phone('phone:1001', 'a' * 64, (1080, 2438))
    assert other_size.farm_outfit_positions().values == {}


def test_reconnect_inherits_verified_fingerprint_without_another_probe(monkeypatch, tmp_path):
    monkeypatch.setattr('app.DATA', tmp_path)
    phone = connected_phone('phone:1001', 'a' * 64)
    before = phone.farm_outfit_positions()
    replacement = connected_phone('phone:1002', 'a' * 64)
    replacement.verified_fingerprint = 'a' * 64
    phone.adopt_wireless_target(replacement)
    assert phone.farm_outfit_positions().path == before.path
    assert phone.device_fingerprint.call_count == 1


def test_failed_identity_cannot_load_or_migrate_endpoint_calibration(monkeypatch, tmp_path):
    monkeypatch.setattr('app.DATA', tmp_path)
    phone = connected_phone('phone:1001', None)
    phone.device_fingerprint.side_effect = ConnectionError('no UDID')
    legacy = phone.page_positions('farm')
    legacy.save(confirmed_board=[500, 1150, 86, 42])
    vision = FarmVision(ROOT / 'assets' / 'farm', legacy)
    vision.outfit_positions_provider = phone.farm_outfit_positions
    assert vision.confirmed_outfit_layout(None) is None
    with pytest.raises(GardenPositionUnavailable, match='无法验证手机身份'):
        vision.save_confirmed_outfit(None, BoardLayout(500, 1150, 86, 42))
    phone.device_fingerprint.assert_called_once_with(timeout=2)
    assert legacy.values == {'confirmed_board': [500, 1150, 86, 42]}
    # A verified new store also does not silently import the unsigned record.
    phone.verified_fingerprint = 'c' * 64
    assert phone.farm_outfit_positions().values == {}
    assert vision.confirmed_outfit_layout(None) is None
    assert legacy.values == {'confirmed_board': [500, 1150, 86, 42]}


def test_outfit_profiles_are_separate_and_survive_force_reset(tmp_path):
    positions = PagePositions(tmp_path, 'phone', (1260, 2844), 'farm')
    vision = FarmVision(ROOT / 'assets' / 'farm', positions)
    rng = np.random.default_rng(25)
    first_frame, second_frame, unseen = [rng.integers(0, 256, (240, 106, 3), dtype=np.uint8) for _ in range(3)]
    first = BoardLayout(490, 1160, 86, 40)
    second = BoardLayout(520, 1200, 88, 41)
    vision.save_confirmed_outfit(first_frame, first)
    vision.save_confirmed_outfit(second_frame, second)
    positions.save(replace=True, ground_edge=(25, 700, 55, 730))
    positions.reload()
    assert len(positions.values['farm_outfit_profiles']) == 2
    assert PagePositions(tmp_path, 'phone', (1080, 2438), 'farm').values == {}
    assert PagePositions(tmp_path, 'another-phone', (1260, 2844), 'farm').values == {}
    with (patch.object(vision, 'is_garden_frame', return_value=True),
          patch.object(vision, 'track_confirmed_layout', side_effect=lambda _frame, layout: layout) as recheck):
        assert vision.confirmed_outfit_layout(first_frame) == first
        assert vision.confirmed_outfit_layout(second_frame) == second
        assert vision.confirmed_outfit_layout(unseen) is None
        assert recheck.call_count == 2
    # Saving a new confirmation for one outfit replaces only that outfit.
    vision.save_confirmed_outfit(first_frame, first.translated(5, 0))
    assert len(positions.values['farm_outfit_profiles']) == 2


def test_outfit_appearance_never_overrides_current_geometry_or_page(tmp_path):
    positions = PagePositions(tmp_path, 'phone', (1260, 2844), 'farm')
    vision = FarmVision(ROOT / 'assets' / 'farm', positions)
    frame = np.random.default_rng(12).integers(0, 256, (240, 106, 3), dtype=np.uint8)
    appearance = outfit_signature(outfit_view(frame))
    a = {'appearance': appearance, 'board': [490, 1160, 86, 40]}
    b = {'appearance': appearance, 'board': [520, 1200, 88, 41]}
    positions.save(farm_outfit_profiles=[a, b])
    with (patch.object(vision, 'is_garden_frame', return_value=True),
          patch.object(vision, 'track_confirmed_layout', side_effect=lambda _frame, layout: layout)):
        assert vision.confirmed_outfit_layout(frame) is None
    with (patch.object(vision, 'is_garden_frame', return_value=True),
          patch.object(vision, 'track_confirmed_layout', return_value=None)):
        assert vision.confirmed_outfit_layout(frame) is None
    with (patch.object(vision, 'is_garden_frame', return_value=False),
          patch.object(vision, 'track_confirmed_layout') as recheck):
        assert vision.confirmed_outfit_layout(frame) is None
        recheck.assert_not_called()


def test_wood_and_technology_outfits_replay_on_same_real_viewport(tmp_path):
    diagnostics = ROOT / 'data' / 'farm_diagnostics'
    names = ('20261209_000058_673085_garden_orders_dea2bc.jpg',
             '20261208_195359_live_board_debug.jpg',
             '20261208_201715_030780_pause_01605e.jpg')
    paths = [diagnostics / name for name in names]
    if not all(path.is_file() for path in paths):
        pytest.skip('本机真机诊断截图不随仓库分发')
    wood, tech, mature = [Image.open(path).convert('RGB') for path in paths]
    positions = PagePositions(tmp_path, 'phone', wood.size, 'farm')
    vision = FarmVision(ROOT / 'assets' / 'farm', positions)
    assert len(vision.detect_grid(wood)) == 24
    with pytest.raises(GardenPositionUnavailable):
        vision.board_layout(tech)
    layout, plots = vision.preview_layouts(tech)[0][0]
    assert len(plots) == 24
    appearance = outfit_signature(outfit_view(vision.bgr(tech)))
    assert matches_outfit(outfit_view(vision.bgr(mature)), appearance)
    assert not matches_outfit(outfit_view(vision.bgr(wood)), appearance)
    vision.save_confirmed_outfit(vision.bgr(tech), layout)
    assert vision.plot_points(mature, plots) == [layout.point(*plot) for plot in plots]
    vision.board_layout(wood, force=True)
    assert len(positions.values['farm_outfit_profiles']) == 1
    assert vision.detect_grid(tech.copy()) == plots


def test_incident_replay_after_manual_preview_on_another_port(monkeypatch, tmp_path):
    diagnostics = ROOT / 'data' / 'farm_diagnostics'
    names = ('20261209_110836_183718_pause_d19a1f.jpg',
             '20261208_201715_030780_pause_01605e.jpg',
             '20261209_000058_673085_garden_orders_dea2bc.jpg')
    paths = [diagnostics / name for name in names]
    if not all(path.is_file() for path in paths):
        pytest.skip('本机真机诊断截图不随仓库分发')
    incident, mature, wood = [Image.open(path).convert('RGB') for path in paths]
    monkeypatch.setattr('app.DATA', tmp_path)
    manual = connected_phone('phone:1001', 'd' * 64)
    auto = connected_phone('phone:1002', 'd' * 64)
    assets = ROOT / 'assets' / 'farm'
    runner = FarmRunner(manual, assets, tmp_path, '检测', 1, assets / 'yellow.png', Event(), Mock())
    manual.screenshot = Mock(return_value=incident.copy())
    assert runner.calibrate_decorated_board(runner.screenshot(), False, lambda previews: 0)
    assert 'confirmed_board' not in manual.page_positions('farm').values
    assert len(auto.farm_outfit_positions().values['farm_outfit_profiles']) == 1
    vision = FarmVision(assets, auto.page_positions('farm'))
    vision.outfit_positions_provider = auto.farm_outfit_positions
    plots = vision.detect_grid(incident.copy())
    assert len(plots) == 24
    assert len(vision.plot_points(mature, plots)) == 24
    assert vision.confirmed_outfit_layout(vision.bgr(wood)) is None
    assert len(vision.detect_grid(wood)) == 24
    default_phone = connected_phone('usb-serial', None)
    default_vision = FarmVision(assets, default_phone.page_positions('farm'))
    default_vision.outfit_positions_provider = default_phone.farm_outfit_positions
    assert len(default_vision.detect_grid(wood)) == 24
    default_phone.device_fingerprint.assert_not_called()
