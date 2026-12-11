from datetime import date
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from farm import FarmRunner, FarmStopped, FarmVision, GardenCalibrationRequired, GardenPositionUnavailable, VIRTUAL
from farm_board import (BoardLayout, board_surface_shift, nearby_plot_centers,
                        outfit_signature, outfit_view)


ROOT = Path(__file__).resolve().parents[1]


def vision():
    return FarmVision(ROOT / 'assets' / 'farm')


def runner_for(workdir, garden_vision, screenshot):
    runner = object.__new__(FarmRunner)
    runner.data, runner.vision = workdir, garden_vision
    runner.device = SimpleNamespace(device='test-device')
    runner.grid_model_beta = False
    runner.live_setting = lambda key, default: default
    runner.wait, runner.log = Mock(), Mock()
    runner.screenshot = Mock(side_effect=screenshot)
    return runner


def test_anisotropic_navigation_preserves_real_center_and_rejects_duplicate():
    v = vision()
    frame = np.zeros((VIRTUAL[1], VIRTUAL[0], 3), dtype=np.uint8)
    template = cv2.resize(v.go_space, None, fx=.95, fy=1, interpolation=cv2.INTER_LINEAR)
    h, w = template.shape[:2]
    left, top = 355, 492
    frame[top:top+h, left:left+w] = template
    score, point = v.navigation(frame, 'go_space', .71, (left, top))
    assert score >= .88
    assert point == (left+w//2, top+h//2)
    frame[top+180:top+180+h, left:left+w] = template
    assert v.navigation(frame, 'go_space', .71, (left, top))[1] is None


def test_shoulders_need_current_layout_and_cannot_use_a_single_soil_side():
    v = vision()
    im = Image.new('RGB', VIRTUAL, '#307421')
    layout = BoardLayout(500, 1100, 85, 42)
    x, y = layout.point(0, 0)
    draw = ImageDraw.Draw(im)
    draw.rectangle((x-38, y-17, x-26, y-4), fill='#996030')
    v.verified_garden_frame = (im, layout)
    assert v.exposed_plot_shoulders(im, [(0, 0)], layout) == set()
    draw.rectangle((x+26, y-17, x+38, y-4), fill='#996030')
    assert v.exposed_plot_shoulders(im, [(0, 0), (0, 1)], layout) == {(0, 0)}
    assert v.exposed_plot_shoulders(im.copy(), [(0, 0)], layout) == set()


def test_refuses_stale_geometry_if_final_capture_loses_grid(tmp_path):
    v = vision()
    good = Image.new('RGB', VIRTUAL)
    obscured = Image.new('RGB', VIRTUAL)
    layout = BoardLayout(500, 1100, 85, 42)

    def current_layout(image, *, normalized_frame=None):
        if image is obscured:
            raise GardenPositionUnavailable('地块不清')
        return layout

    v.board_layout = Mock(side_effect=current_layout)
    v.detect_grid = Mock(side_effect=[GardenPositionUnavailable('地块不清'), ([(0, 0)], [(0, 1)])])
    v.exposed_plot_shoulders = Mock(return_value={(0, 1)})
    v.is_garden_frame = Mock(return_value=True)
    runner = runner_for(tmp_path, v, lambda: obscured)
    runner.reset_garden = Mock(return_value=good)
    with pytest.raises(GardenCalibrationRequired, match='最后一张截图'):
        runner.detect_daily_grid(good)
    assert runner.screenshot.call_count == 3
    assert not (tmp_path / 'farm_grid.json').exists()


def test_second_phone_real_mature_board_replay(tmp_path):
    path = ROOT / 'data/farm_diagnostics/20261209_185404_880976_pause_3b8a45.jpg'
    if not path.exists():
        pytest.skip('仅在有本机诊断截图的环境运行')
    v = vision()
    with Image.open(path) as im:
        assert v.is_garden_frame(v.bgr(im))
        layout = v.board_layout(im)
        direct, uncertain = v.detect_grid(im, allow_uncertain=True, layout=layout)
        assert len(direct) == 15
        assert len(uncertain) == 9
        runner = runner_for(tmp_path, v, im.copy)
        final = runner.detect_daily_grid(im)
        assert v.grid == [(row, col) for row in range(6) for col in range(4)]
        assert len(v.plot_points(final)) == 24


def test_second_phone_panned_view_does_not_invent_offscreen_centers():
    path = ROOT / 'data/farm_diagnostics/20261209_185705_090961_pause_ee04e1.jpg'
    if not path.exists():
        pytest.skip('仅在有本机诊断截图的环境运行')
    v = vision()
    with Image.open(path) as im:
        assert v.is_garden_frame(v.bgr(im))
        with pytest.raises(GardenPositionUnavailable):
            v.board_layout(im)


def test_same_hdc_endpoint_cannot_reuse_another_phones_daily_grid(tmp_path):
    def classify(image, allow_uncertain=False):
        if not allow_uncertain:
            raise GardenPositionUnavailable('复查')
        return [(0, 0)], [(0, 1)]

    # Use an offline vision adapter so this test exercises identity and
    # daily-grid reuse independently from the real image classifier.
    runner = runner_for(tmp_path, SimpleNamespace(detect_grid=classify, plot_points=Mock()), lambda: 'occluded')
    runner.reset_garden = Mock(return_value='occluded')
    runner.device = SimpleNamespace(device='127.0.0.1:15556', screen_size=(1316, 2832),
                                    verified_fingerprint='b' * 64)
    cache = tmp_path / 'farm_grid.json'
    payload = dict(date=date.today().isoformat(), fingerprint='a' * 64,
                   size=[1316, 2832], plots=[[0, 0], [0, 1]])
    cache.write_text(json.dumps(payload), encoding='utf-8')
    with pytest.raises(FarmStopped, match='多帧复查'):
        runner.detect_daily_grid('occluded')
    assert json.loads(cache.read_text(encoding='utf-8')) == payload
    runner.device.verified_fingerprint = 'a' * 64
    runner.device.device = 'new-endpoint'
    assert runner.detect_daily_grid('occluded') == 'occluded'
    assert runner.vision.grid == [(0, 0), (0, 1)]


def test_grid_motion_is_measured_from_static_features_and_scales_by_both_tile_axes():
    rng = np.random.default_rng(44)
    source = rng.integers(0, 256, (1920, 852, 3), dtype=np.uint8)
    layout = BoardLayout(500, 1135, 86, 42)
    translated = cv2.warpAffine(source, np.float32([[1, 0, 12], [0, 1, -10]]), (852, 1920))
    assert board_surface_shift(source, translated, layout) == (12, -10)
    assert not nearby_plot_centers(layout, layout.translated(12, -10))
    assert nearby_plot_centers(layout, layout.translated(7, -7))
    small = BoardLayout(500, 1135, 60, 30)
    assert not nearby_plot_centers(small, small.translated(7, -7))
    assert nearby_plot_centers(small, small.translated(5, -5))
    assert board_surface_shift(source, np.zeros_like(source), layout) is None


def test_real_move_restarts_evidence_and_requires_an_independent_current_frame(tmp_path):
    v = vision()
    first, moved, confirm = [Image.new('RGB', VIRTUAL) for _ in range(3)]
    old = BoardLayout(500, 1135, 86, 42)
    new = old.translated(12, -10)
    v.board_layout = Mock(side_effect=lambda im: old if im is first else new)
    v.detect_grid = Mock(side_effect=[FarmStopped('暂不能识别'), ([(0, 0)], [(0, 1)]),
                                     ([(0, 1)], []), ([(0, 1)], [])])
    v.exposed_plot_shoulders = Mock(return_value=set())
    runner = runner_for(tmp_path, v, [moved, confirm])
    runner.save_detected_grid = Mock()
    with (patch('farm.board_surface_shift', side_effect=[(12, -10), (0, 0)]),
          patch('farm.verify_open_layout', return_value=False)):
        assert runner.detect_daily_grid(first) is confirm
    assert runner.screenshot.call_count == 2
    assert v.grid == [(0, 1)]
    assert any('确认视角移动' in call.args[0] for call in runner.log.call_args_list)


def test_candidate_jump_without_surface_proof_does_not_authorize_new_grid(tmp_path):
    v = vision()
    first, uncertain = [Image.new('RGB', VIRTUAL) for _ in range(2)]
    old = BoardLayout(500, 1135, 86, 42)
    v.board_layout = Mock(side_effect=lambda im: old if im is first else old.translated(14, 12))
    v.is_garden_frame = Mock(return_value=True)
    v.detect_grid = Mock(side_effect=[FarmStopped('暂不能识别'), ([(0, 0)], [(0, 1)])])
    v.exposed_plot_shoulders = Mock(return_value=set())
    runner = runner_for(tmp_path, v, lambda: uncertain.copy())
    with patch('farm.board_surface_shift', return_value=None):
        with pytest.raises(GardenCalibrationRequired, match='网格候选不一致，未证实视角移动'):
            runner.detect_daily_grid(first)
    assert v.detect_grid.call_count == 2
    assert not (tmp_path/'farm_grid.json').exists()


@pytest.mark.parametrize('last_capture', ('incident', 'recompressed'))
def test_real_return_rechecks_same_complete_grid_without_using_other_phone_cache(tmp_path, last_capture):
    folder = ROOT / 'data/farm_diagnostics'
    paths = [folder/'20261209_210226_009062_pause_5bb921.jpg',
             folder/'20261209_210731_411144_pause_d4f8bd.jpg']
    if not all(p.exists() for p in paths):
        pytest.skip('本机真机截图不随仓库分发')
    initial, fresh = [Image.open(p).convert('RGB') for p in paths]
    if last_capture == 'recompressed':
        buf = BytesIO()
        fresh.save(buf, 'JPEG', quality=85)
        fresh = Image.open(buf).convert('RGB')
    v = vision()
    appearance = outfit_signature(outfit_view(v.bgr(initial)))
    v.positions = SimpleNamespace(values={'farm_outfit_profiles': [
        {'appearance': appearance, 'board': [496.0285034, 1150.3638333, 86.6494558, 41.4782333]}
    ]}, box=lambda _: None, save=lambda **kw: None)
    layout = v.board_layout(initial)
    direct, unclear = v.detect_grid(initial, allow_uncertain=True, layout=layout, calibrated=True)
    assert len(direct) < 24 and unclear
    runner = runner_for(tmp_path, v, [fresh, fresh.copy(), fresh.copy()])
    runner.device = SimpleNamespace(device='tunnel', verified_fingerprint='b'*64, screen_size=initial.size)
    legacy = tmp_path/'farm_grid.json'
    legacy.write_text(json.dumps(dict(date=date.today().isoformat(), fingerprint='a'*64,
                                      size=[1260, 2844], plots=[[0, 0]])), encoding='utf-8')
    final = runner.detect_daily_grid(initial)
    assert len(v.grid) == 24
    assert len(v.plot_points(final)) == 24
    assert any('同一网格跨两帧复核' in call.args[0] for call in runner.log.call_args_list)
    assert json.loads(legacy.read_text(encoding='utf-8'))['fingerprint'] == 'a'*64
    assert runner.daily_grid_path(runner.daily_grid_identity()).exists()


def test_daily_grid_writes_only_its_own_verified_phone_and_viewport_file(tmp_path):
    board = BoardLayout(500, 1100, 86, 42)
    v = SimpleNamespace(board_layout=lambda _: board, detect_grid=lambda _: [(0, 0)])
    runner = runner_for(tmp_path, v, lambda: None)
    runner.grid_preview = Mock(return_value=Image.new('RGB', (40, 40)))
    image = Image.new('RGB', (1316, 2832))
    a1 = SimpleNamespace(device='direct', verified_fingerprint='a'*64, screen_size=(1316, 2832))
    a2 = SimpleNamespace(device='direct', verified_fingerprint='a'*64, screen_size=(1260, 2844))
    b1 = SimpleNamespace(device='tunnel', verified_fingerprint='b'*64, screen_size=(1316, 2832))
    runner.device = a1
    a_identity = runner.daily_grid_identity()
    a_path = runner.daily_grid_path(a_identity)
    legacy = tmp_path/'farm_grid.json'
    old = dict(date=date.today().isoformat(), **a_identity, plots=[[0, 0]])
    legacy.write_text(json.dumps(old), encoding='utf-8')
    assert runner.read_daily_grid(a_identity) == ([[0, 0]], True)
    runner.detect_daily_grid(image)  # Fresh confirmation can migrate the matching old record.
    assert a_path.exists() and runner.read_daily_grid(a_identity) == ([[0, 0]], False)
    for phone, plots in ((a2, [(0, 1)]), (b1, [(3, 2)])):
        runner.device = phone
        assert runner.read_daily_grid(runner.daily_grid_identity()) == (None, False)
        runner.save_detected_grid(image, plots)
    assert len(list((tmp_path/'farm_grid_cache').glob('*.json'))) == 3
    a1.device = 'new-tunnel'
    runner.device = a1
    assert runner.daily_grid_path(runner.daily_grid_identity()) == a_path
    assert runner.read_daily_grid(runner.daily_grid_identity()) == ([[0, 0]], False)
    assert json.loads(legacy.read_text(encoding='utf-8')) == old
    a_path.write_text('{}', encoding='utf-8')
    assert runner.read_daily_grid(a_identity) == (None, False)
