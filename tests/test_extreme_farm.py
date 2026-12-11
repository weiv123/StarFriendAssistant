import json
import threading
import time
from unittest.mock import MagicMock, Mock, patch

import pytest

import extreme_farm as ef


@pytest.fixture
def device():
    d = Mock()
    d.device = 'test-target'
    d.screen_size = (1260, 2844)
    d.device_fingerprint.return_value = 'a' * 64
    d.foreground_bundles.return_value = {ef.BUNDLE}
    return d


@pytest.fixture
def engine(tmp_path, device):
    ef.bind_profile(tmp_path, device)
    with patch.object(ef, '_Primitives') as factory:
        r = factory.return_value
        r.crop_name = 'test crop'
        r.observed_maturity_at = time.time() + 180
        e = ef.ExtremeFarmEngine(device, tmp_path/'assets'/'farm', tmp_path,
                                'test crop', 3, tmp_path/'seed.png', threading.Event(), Mock())
    image = Mock(size=(1260, 2844))
    r.screenshot.return_value = image
    r.garden_page.return_value = ('garden', 1., (1, 1))
    r.vision.bgr.return_value = MagicMock()
    r.vision.match.side_effect = lambda frame, template: (
        (.98, (0, 0)) if template is r.vision.go_space else (.25, (0, 0)))
    r.vision.clear_garden_frame.return_value = True
    r.is_reward_popup.return_value = False
    r.crop_position.return_value = ((430, 1730), image)
    e._orders = Mock(return_value=120)
    return e


def test_bind_is_explicit_local_and_no_private_constant(tmp_path, device):
    p = ef.bind_profile(tmp_path, device)
    assert p['fingerprint'] == 'a'*64
    assert (tmp_path/'extreme_farm'/'profile.json').exists()
    assert not (tmp_path/'farm_pending.json').exists()


@pytest.mark.parametrize('name', ['farm_pending.json', 'extreme_farm/pending.json'])
def test_binding_never_clears_pending(tmp_path, device, name):
    path = tmp_path/name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{}')
    with pytest.raises(ef.ExtremeUnavailable):
        ef.bind_profile(tmp_path, device)
    assert path.exists()


def test_wrong_device_no_touches(engine):
    engine.device.device_fingerprint.return_value = 'b'*64
    with pytest.raises(ef.ExtremeUnavailable):
        engine.run_cycle()
    engine.runner.click.assert_not_called()


def test_growing_path_never_batch(engine):
    engine._probe = Mock(return_value=('growing', Mock(), None))
    with patch.object(ef, 'close_star_after_planting') as close:
        result = engine.run_cycle()
    assert result.state == 'growing'
    assert result.next_check_seconds > 0
    engine.runner.click_batch_on_device.assert_not_called()
    close.assert_called_once()


def test_full_cycle_each_batch_once(engine):
    engine._probe = Mock(side_effect=[('mature', Mock(), (430, 1730)),
                                     ('empty', Mock(), None), ('growing', Mock(), None)])
    with patch.object(ef, 'close_star_after_planting'):
        result = engine.run_cycle()
    assert engine.runner.click_batch_on_device.call_count == 2
    assert not engine.pending.exists()
    assert result.state == 'growing'


def test_dispatch_exception_is_durable_and_never_replayed(engine):
    engine._probe = Mock(return_value=('mature', Mock(), (430, 1730)))
    engine.runner.click_batch_on_device.side_effect = RuntimeError('transport lost')
    with patch.object(ef, 'close_star_after_planting'):
        with pytest.raises(RuntimeError):
            engine.run_cycle()
        engine._probe.return_value = ('empty', Mock(), None)
        with pytest.raises(ef.ExtremeUnavailable):
            engine.run_cycle()
    assert engine.pending.exists()
    assert engine.runner.click_batch_on_device.call_count == 1
    with pytest.raises(ef.ExtremeUnavailable):
        ef.assert_no_extreme_pending(engine.data)


def test_complete_sow_receipt_can_age_to_mature(engine):
    engine._profile()
    engine._batch('sow', (430, 1730))
    engine.runner.minutes = 3
    with pytest.raises(ef.ExtremeUnavailable):
        engine._resolve('mature')
    assert engine.pending.exists()
    with patch.object(ef.time, 'time', return_value=time.time()+181):
        engine._resolve('mature')
    assert not engine.pending.exists()


def test_unknown_page_no_fixed_click(engine):
    engine._profile()
    engine.runner.vision.match.side_effect = None
    engine.runner.vision.match.return_value = (.25, (0, 0))
    engine.runner.garden_page.return_value = ('unknown', 0., None)
    with pytest.raises(ef.ExtremeUnavailable):
        engine._probe(Mock(size=(1260, 2844)))
    engine.runner.click.assert_not_called()


def test_fixed_probe_uses_saved_point_and_game_response_without_board(engine):
    engine._profile()
    engine.runner.read_plot_response.return_value = ('growing', Mock(), None)
    assert engine._probe(engine.runner.screenshot.return_value)[0] == 'growing'
    engine.runner.click.assert_called_once_with((425, 1179))
    engine.runner.garden_page.assert_not_called()
    engine.runner.read_plot_response.assert_called_once_with(max_frames=2)


def test_modal_blocks_and_unclear_response_does_not_repeat_touch(engine):
    engine._profile()
    image = engine.runner.screenshot.return_value
    engine.runner.is_reward_popup.return_value = True
    with pytest.raises(ef.ExtremeUnavailable):
        engine._probe(image)
    engine.runner.click.assert_not_called()
    engine.runner.is_reward_popup.return_value = False
    engine.runner.read_plot_response.side_effect = ef.FarmStopped('不明回执')
    with pytest.raises(ef.ExtremeUnavailable):
        engine._probe(image)
    engine.runner.click.assert_called_once_with((425, 1179))
    engine.runner.click_batch_on_device.assert_not_called()


@pytest.mark.parametrize('cold, tries', [(False, 3), (True, 6)])
def test_startup_falls_back_to_full_page_check_only_at_last_frame(engine, cold, tries):
    engine._profile()
    calls = []
    engine._fast_home = Mock(side_effect=lambda frame: calls.append('fast') or False)
    engine.runner.garden_page.side_effect = lambda *a, **kw: calls.append('full') or ('garden', 1., (1, 1))
    engine._ready_garden_frame(cold=cold)
    assert calls == ['fast'] * tries + ['full']


def test_orders_count_is_explicit_readonly(engine):
    with patch('garden_orders.GardenOrders') as cls:
        orders = cls.return_value
        orders.count.total, orders.count.ready, orders.count.refreshing = 7, 2, 5
        orders.due = time.monotonic()+20
        result = engine.check_orders()
    assert result['total'] == 7
    assert orders.step.call_args.kwargs['manual'] is True
    assert orders.step.call_args.kwargs['can_submit']() is False


def test_shared_pending_blocks_extreme(engine):
    (engine.data/'farm_pending.json').write_text('{}')
    with pytest.raises(ef.ExtremeUnavailable):
        engine.run_cycle()
    engine.runner.screenshot.assert_not_called()


def test_stop_before_input(engine):
    engine.stop.set()
    with pytest.raises(ef.FarmStopped):
        engine.run_cycle()
    engine.runner.click.assert_not_called()


def test_same_transport_different_size_requires_rebind(engine):
    engine.device.screen_size = (1316, 2832)
    with pytest.raises(ef.ExtremeConfigurationError):
        engine.run_cycle()


def test_orders_future_cache_avoids_recognition(engine):
    engine._profile()
    ef._write(engine.home/'order_timer.json', dict(fingerprint='a'*64, due=time.time()+100))
    with patch('garden_orders.GardenOrders') as cls:
        seconds = ef.ExtremeFarmEngine._orders(engine, Mock())
    assert 90 < seconds <= 100
    cls.assert_not_called()


def test_corrupt_pending_preserved(engine):
    engine._profile()
    engine.pending.write_text('invalid json')
    with pytest.raises(ef.ExtremeConfigurationError):
        engine._resolve('growing')
    assert engine.pending.exists()
