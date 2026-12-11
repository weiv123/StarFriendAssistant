"""Pure normalization reuse must not reuse capture or recognition evidence."""
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import pytest
from PIL import Image

from farm import FarmRunner, FarmVision


def vision():
    return object.__new__(FarmVision)


def test_class_and_standalone_converter_remain_uncached():
    image = Image.new('RGB', (126, 284), 'red')
    standalone = vision()
    first = FarmVision.bgr(image)
    image.paste('blue', (0, 0, *image.size))
    assert not np.array_equal(first, standalone.bgr(image))
    assert 'bgr' not in standalone.__dict__


def test_same_capture_reuses_conversion_but_returns_independent_results():
    image = Image.new('RGB', (126, 284), 'red')
    before = image.tobytes()
    v = vision()
    v.bind_normalization_capture(image)
    with patch.object(FarmVision, 'bgr', wraps=FarmVision.bgr) as convert:
        first, second = v.bgr(image), v.bgr(image)
        assert convert.call_count == 1
        assert np.array_equal(first, second)
        first[:] = 0
        assert np.array_equal(second, v.bgr(image))
    assert image.tobytes() == before


def test_mutated_source_refreshes_instead_of_returning_stale_pixels():
    image = Image.new('RGB', (126, 284), 'red')
    v = vision()
    v.bind_normalization_capture(image)
    first = v.bgr(image)
    image.paste('blue', (0, 0, *image.size))
    assert not np.array_equal(first, v.bgr(image))
    assert np.array_equal(FarmVision.bgr(image), v.bgr(image))


def test_new_capture_or_clear_evicts_previous_frame():
    first = Image.new('RGB', (126, 284), 'red')
    fresh = first.copy()
    v = vision()
    v.bind_normalization_capture(first)
    v.bgr(first)
    v.bind_normalization_capture(fresh)
    with patch.object(FarmVision, 'bgr', wraps=FarmVision.bgr) as convert:
        v.bgr(fresh)
        v.bgr(fresh)
        assert convert.call_count == 1
        v.bgr(first)
        v.bgr(first)
        assert convert.call_count == 3
        v.clear_normalization_capture()
        v.bgr(fresh)
        v.bgr(fresh)
        assert convert.call_count == 5


def runner():
    r = object.__new__(FarmRunner)
    r.stop = Event()
    r.vision = vision()
    r.device = Mock(screen_size=None, device='test')
    r.log = Mock()
    r.phase = 'test'
    r.settings_provider = None
    r.device_batch = True
    r.vision.bind_normalization_capture(Image.new('RGB', (12, 28)))
    return r


def test_capture_failure_cannot_leave_previous_normalization_cached():
    r = runner()
    r.device.screenshot.side_effect = RuntimeError('transport failed')
    with pytest.raises(RuntimeError):
        r.screenshot()
    assert r.vision._normalization_image is None


def test_new_device_capture_replaces_old_scope():
    r = runner()
    fresh = Image.new('RGB', (13, 29), 'blue')
    r.device.device = 'different-target'
    r.device.screenshot.return_value = fresh
    assert r.screenshot() is fresh
    assert r.vision._normalization_image is fresh


@pytest.mark.parametrize('operation', ['click', 'swipe', 'batch'])
def test_scene_inputs_invalidate_memo(operation):
    r = runner()
    if operation == 'click':
        r.click((20, 20))
    elif operation == 'swipe':
        r.swipe((20, 20), (30, 30), 100)
    else:
        r.click_batch((20, 20), 0)
    assert r.vision._normalization_image is None


def test_non_rgb_stays_uncached_including_palette_changes():
    image = Image.new('P', (12, 28))
    v = vision()
    v.bind_normalization_capture(image)
    with patch.object(FarmVision, 'bgr', wraps=FarmVision.bgr) as convert:
        v.bgr(image)
        v.bgr(image)
        assert convert.call_count == 2
