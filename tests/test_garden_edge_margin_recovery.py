from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

import farm
import farm_board as board


@pytest.mark.parametrize('x,safe_rival,accept', [(492, False, True), (515, False, False), (492, True, False)])
def test_margin_recovery_is_opt_in_and_rejects_safe_alternatives(monkeypatch, x, safe_rival, accept):
    frame = np.zeros((1920, 852, 3), np.uint8)
    fits = [(board.BoardLayout(x+d, 1050, 90, 42), True) for d in (0, 2, 4)]
    if safe_rival:
        fits.append((board.BoardLayout(515, 1050, 90, 42), True))
    monkeypatch.setattr(board, 'layout_guesses', lambda *a, **k: iter([((x, 1050, 90, 42), (0, 851))]))
    monkeypatch.setattr(board, 'fit_open_board', lambda f: iter(fits))
    assert board.clipped_corner_candidates(frame) is None
    result = board.clipped_corner_candidates(frame, include_margin=True)
    assert (result is not None) == accept
    if result:
        assert result[0] == 'left'


@pytest.mark.parametrize('guard', ['ok', 'same_frame', 'size', 'pending', 'opposite', 'moved', 'page', 'popup', 'background', 'stopped'])
def test_two_fresh_same_edge_frames_allow_only_one_navigation(tmp_path, monkeypatch, guard):
    assets = Path(__file__).resolve().parents[1] / 'assets' / 'farm'
    r = farm.FarmRunner(SimpleNamespace(foreground_bundles=lambda: {farm.STAR_BUNDLE}),
                        assets, tmp_path, '作物', 60, assets/'purple_tinghai.png', Event(), Mock())
    first, fresh, centered = [Image.new('RGB', (1260, 2844)) for _ in range(3)]
    r.garden_page = Mock(return_value=('garden', .99, (425, 601)))
    r.vision.clear_garden_frame = Mock(return_value=True)
    r.is_reward_popup = Mock(return_value=False)
    r.reset_garden = Mock(return_value=centered)
    before = ('left', [board.BoardLayout(492, 1050, 90, 42)])
    after = ('right' if guard == 'opposite' else 'left',
             [board.BoardLayout(592 if guard == 'moved' else 492, 1050, 90, 42)])
    monkeypatch.setattr(farm, 'clipped_corner_candidates', Mock(side_effect=[before, after]))
    if guard == 'same_frame':
        fresh = first
    elif guard == 'size':
        fresh = Image.new('RGB', (1316, 2832))
    elif guard == 'pending':
        (tmp_path/'farm_pending.json').write_text('{}')
    elif guard == 'page':
        r.garden_page.return_value = ('unknown', 0, None)
    elif guard == 'popup':
        r.is_reward_popup.return_value = True
    elif guard == 'background':
        r.device.foreground_bundles = lambda: {'other'}
    elif guard == 'stopped':
        r.stop.set()
    assert r.recenter_edge_margin_pair(first, fresh) is (centered if guard == 'ok' else None)
    if guard == 'ok':
        r.reset_garden.assert_called_once_with(fresh)
        assert r.recenter_edge_margin_pair(first, fresh) is None
        r.reset_garden.assert_called_once()
    else:
        r.reset_garden.assert_not_called()
    if guard == 'pending':
        assert (tmp_path/'farm_pending.json').read_text() == '{}'
