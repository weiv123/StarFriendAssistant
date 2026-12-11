"""Offline landings: never turn a green lawn or an old screenshot into a tap."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from farm import FarmRunner, GardenCalibrationRequired, GardenPositionUnavailable
from farm_board import BoardLayout, board_scenery_shift, probe_tile_supported


def test_tile_witness_rejects_grass_at_old_point():
    layout = BoardLayout(425, 1100, 90, 42)
    frame = np.full((1920, 852, 3), (20, 150, 20), np.uint8)
    x, y = layout.point(2, 1)
    assert not probe_tile_supported(frame, layout, (2, 1))
    frame[y-20:y+20,x-40:x+40] = (40, 100, 155)
    assert probe_tile_supported(frame, layout, (2, 1))
    assert not probe_tile_supported(frame, layout.translated(0, 170), (2, 1))


def test_two_sided_scenery_requires_texture_and_agreement():
    layout = BoardLayout(515, 1060, 87, 42)
    a = np.random.default_rng(7).integers(0, 255, (1920, 852, 3), dtype=np.uint8)
    b = np.roll(a, (3, -4), axis=(0, 1))
    assert board_scenery_shift(a,b,layout) == (-4,3)
    b[:, :426] = 0
    assert board_scenery_shift(a,b,layout) is None


def test_calibration_black_system_bar_is_not_a_lock_diagnosis():
    screen = Image.new('RGB', (400,800))
    screen.paste('white',(160,784,240,787))
    with pytest.raises(GardenPositionUnavailable,match='截图为空白或过暗'):
        FarmRunner.require_calibration_frame(SimpleNamespace(),screen)


def test_unrelated_or_stale_probe_list_cannot_click():
    runner = SimpleNamespace(probe_reference=(object(), ((20, 30),)), click=Mock())
    with pytest.raises(GardenCalibrationRequired,match='原始网格截图'):
        FarmRunner.checked_probe_point(runner, [(20, 31)], 0)
    runner.click.assert_not_called()


@pytest.mark.parametrize('basket,bar,clock', [(.85,0,0),(0,.78,0),(0,0,.88)])
def test_order_garden_never_taps_through_known_plot_panels(basket,bar,clock):
    from farm import FarmNeedsReview
    r = SimpleNamespace(garden_page=lambda _:('garden', .98, (20,20)),is_reward_popup=lambda _:False,
                        vision=SimpleNamespace(overlay_scores=lambda _:(basket,bar),countdown_popup_score=lambda _:clock),
                        click=Mock())
    with pytest.raises(FarmNeedsReview,match='未点击订单入口'):
        FarmRunner.locate_order_garden(r, object())
    r.click.assert_not_called()


@pytest.mark.parametrize('pending,text', [(False, '其他作物 00:10:00'), (True, '当前作物 00:10:00')])
def test_preexisting_timer_cannot_verify_wrong_crop_or_pending_batch(tmp_path,pending,text):
    from farm import FarmVision
    vision = Mock(spec=FarmVision)
    vision.grid = [(0, 0)]
    vision.countdown_popup_score.return_value = .99
    if pending:
        (tmp_path / 'farm_pending.json').write_text('{}')
    runner = SimpleNamespace(vision=vision,data=tmp_path,crop_name='当前作物',minutes=60,
                             popup_countdown_text=lambda _:text,popup_text=lambda _:text,
                             probe_points=Mock(side_effect=RuntimeError('normal probe required')))
    with pytest.raises(RuntimeError,match='normal probe required'):
        FarmRunner.inspect_plot(runner, object(), '检查本批状态')
