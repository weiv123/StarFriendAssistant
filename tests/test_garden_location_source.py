from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
from PIL import Image

from farm import FarmRunner, FarmStopped
from farm_board import BoardLayout


CELLS = [(r, c) for r in range(6) for c in range(4)]


def make_runner(tmp_path, monkeypatch):
    messages = []
    runner = FarmRunner(SimpleNamespace(device='offline'), Path(__file__).resolve().parents[1] / 'assets/farm',
                        tmp_path, '', 60, tmp_path / 'missing', Event(), messages.append)
    monkeypatch.setattr(runner, 'read_daily_grid', lambda *_: ([list(c) for c in CELLS], False))
    return runner, messages


def test_source_reflects_accepted_route_not_profile_presence(tmp_path, monkeypatch):
    runner, logs = make_runner(tmp_path, monkeypatch)
    v = runner.vision
    v.positions = SimpleNamespace(values={'farm_outfit_profiles': [{}]}, save=lambda **kw: None)
    layout = BoardLayout(515, 1050, 90, 43)
    template_matches = False
    monkeypatch.setattr(v, 'ground_match', lambda *_: ((1 if template_matches else 0), (0, 0)))
    monkeypatch.setattr(v, 'confirmed_outfit_layout', lambda _: layout)
    def recognized(image):
        v.board_layout(image)
        return CELLS
    monkeypatch.setattr(v, 'detect_grid', recognized)
    frame = Image.new('RGB', (426, 960))
    runner.detect_daily_grid(frame)
    runner.detect_daily_grid(frame)
    template_matches = True
    runner.detect_daily_grid(frame.copy())
    runner.detect_daily_grid(frame.copy())
    template_matches = False
    runner.detect_daily_grid(frame.copy())
    assert logs == ['地块定位来源：命中已保存校准。', '地块定位来源：使用通用识别。',
                    '地块定位来源：命中已保存校准。']


def test_fresh_generic_frame_and_rejected_grid_never_report_saved_hit(tmp_path, monkeypatch):
    runner, logs = make_runner(tmp_path, monkeypatch)
    v = runner.vision
    layout = BoardLayout(515, 1050, 90, 43)
    first = Image.new('RGB', (426, 960))
    fresh = first.copy()
    v.remember_verified_frame(first, layout, from_outfit_profile=True)
    assert not v.used_outfit_profile(fresh)
    v.remember_verified_frame(fresh, layout)
    monkeypatch.setattr(v, 'detect_grid', lambda *_: CELLS)
    runner.detect_daily_grid(fresh)
    assert logs == ['地块定位来源：使用通用识别。']
    v.remember_verified_frame(first, layout, from_outfit_profile=True)
    monkeypatch.setattr(runner, 'read_daily_grid', lambda *_: ([[0, 0]], False))
    with pytest.raises(FarmStopped, match='今日检测结果不一致'):
        runner.detect_daily_grid(first)
    assert logs == ['地块定位来源：使用通用识别。']
