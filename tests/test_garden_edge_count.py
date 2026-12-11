from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image

import farm
from farm_board import BoardLayout, plot_center_is_safe


def vision(monkeypatch, candidates):
    v = farm.FarmVision.__new__(farm.FarmVision)
    v.bgr = Mock(return_value=object())
    v.edge_count_candidates = Mock(side_effect=candidates)
    v.remember_verified_frame = Mock()
    monkeypatch.setattr(farm, 'outfit_view', lambda x: x)
    monkeypatch.setattr(farm, 'outfit_signature', lambda x: 'outfit')
    monkeypatch.setattr(farm, 'matches_outfit', lambda *a: True)
    monkeypatch.setattr(farm, 'soil_pixels', Mock(return_value=object()))
    monkeypatch.setattr(farm, 'probe_tile_supported',
                        lambda frame, fit, cell, *, soil: soil is farm.soil_pixels.return_value and cell == (2, 3))
    return v


def test_edge_count_keeps_tap_margin_and_frame_scope(monkeypatch):
    layout = BoardLayout(500, 1142, 91, 41)
    first, fresh = Image.new('RGB', (852, 1920)), Image.new('RGB', (852, 1920))
    v = vision(monkeypatch, [[layout], [layout]])
    assert v.confirm_edge_count_pair(first, fresh)
    assert v.edge_probe_cells == {(2, 3)}
    farm.soil_pixels.assert_called_once()
    assert not plot_center_is_safe(*layout.point(5, 0), 852, 1920)
    assert len(v.detect_grid(fresh, layout=layout)) == 24
    assert v.edge_count_frame[0] is fresh


@pytest.mark.parametrize('case', ['same_frame', 'size', 'missing', 'shifted'])
def test_edge_count_rejects_missing_or_disagreeing_proof(monkeypatch, case):
    layout = BoardLayout(500, 1142, 91, 41)
    first, fresh = Image.new('RGB', (852, 1920)), Image.new('RGB', (852, 1920))
    choices = [[layout], [layout]]
    if case == 'same_frame': fresh = first
    if case == 'size': fresh = Image.new('RGB', (800, 1920))
    if case == 'missing': choices[1] = []
    if case == 'shifted': choices[1] = [layout.translated(50, 0)]
    v = vision(monkeypatch, choices)
    assert not v.confirm_edge_count_pair(first, fresh)
    v.remember_verified_frame.assert_not_called()


def test_recorded_two_independent_garden_failures():
    paths = [Path('data/farm_diagnostics') / name for name in (
        '20261211_100245_384336_pause_2905f8.jpg',
        '20261211_101200_162699_live_garden_regression_16f83d.jpg')]
    if not all(p.is_file() for p in paths):
        pytest.skip('private local replay images are not shipped')
    v = farm.FarmVision('assets/farm')
    first, fresh = map(Image.open, paths)
    assert v.confirm_edge_count_pair(first, fresh)
    assert len(v.detect_grid(fresh)) == 24
    assert all(plot_center_is_safe(*v.edge_count_frame[1].point(*cell), 852, 1920)
               for cell in v.edge_probe_cells)


@pytest.mark.parametrize('supported', [23, 24])
def test_every_cell_requires_current_evidence(monkeypatch, supported):
    v = farm.FarmVision.__new__(farm.FarmVision)
    v.bgr = Mock(return_value=object())
    v.clear_garden_frame = Mock(return_value=True)
    layout = BoardLayout(500, 1142, 91, 41)
    monkeypatch.setattr(farm, 'soil_pixels', lambda frame: frame)
    monkeypatch.setattr(farm, 'fit_open_board', lambda frame: [(layout, True)])
    monkeypatch.setattr(farm, 'board_centers_are_safe', lambda *a, **kw: False)
    monkeypatch.setattr(farm, 'soil_support', lambda *a: supported)
    assert bool(v.edge_count_candidates(Image.new('RGB', (852, 1920)))) == (supported == 24)


def test_expired_capture_uses_one_fresh_scoped_edge_probe(tmp_path):
    from threading import Event
    from types import SimpleNamespace
    from time import monotonic
    first, fresh = Image.new('RGB', (852, 1920)), Image.new('RGB', (852, 1920))
    layout = BoardLayout(500, 1142, 91, 41)
    r = farm.FarmRunner.__new__(farm.FarmRunner)
    r.vision = farm.FarmVision.__new__(farm.FarmVision)
    r.vision.grid = [(row, col) for row in range(6) for col in range(4)]
    r.vision.positions = object()
    r.vision.edge_count_frame = (first, layout)
    r.vision.edge_probe_cells = {(2, 3)}
    r.vision.board_layout = Mock(return_value=layout)
    r.vision.bgr = Mock(return_value=object())
    r.vision.clear_garden_frame = Mock(return_value=True)
    r.vision.verified_garden_frame = (fresh, layout)
    r.vision.confirm_edge_count_pair = Mock(return_value=True)
    r.device = SimpleNamespace(device='phone', foreground_bundles=lambda: {farm.STAR_BUNDLE})
    r.stop, r.data, r.phase = Event(), tmp_path, 'inspect'
    r.log = Mock()
    r.garden_page = Mock(return_value=('garden', 1, (0, 0)))
    r.is_reward_popup = Mock(return_value=False)
    r.cached_probe_point = Mock(return_value=None)
    r.daily_grid_identity = Mock(return_value='scope')
    scope = ('phone', 'scope', r.vision.positions)
    points = [layout.point(*cell) for cell in r.vision.grid]
    r.probe_reference = (first, tuple(points))
    r._batch_probe_reference = (first, layout, tuple(r.vision.grid), scope)
    def capture():
        r.last_image = fresh
        r._probe_capture = (fresh, monotonic(), *scope)
        return fresh
    r.transition_screenshot = Mock(side_effect=capture)
    assert r.checked_probe_point(points, 9) == layout.point(2, 3)
    assert r._probe_selected_index == 11
    r.transition_screenshot.assert_called_once()


@pytest.mark.parametrize('confirmed', [True, False])
def test_timer_cleanup_only_requires_page_when_timer_confirmed(confirmed):
    r = farm.FarmRunner.__new__(farm.FarmRunner)
    image = Image.new('RGB', (852, 1920))
    r.confirmed_countdown_frame = image if confirmed else None
    r.observed_maturity_at = 12345 if confirmed else None
    r.close_overlay = Mock()
    r.finish_countdown(image)
    r.close_overlay.assert_called_once_with(image, force=True, **({'page_only': True} if confirmed else {}))
    assert r.observed_maturity_at == (12345 if confirmed else None)
