from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest

from extreme_capture import WIRE_SIZE, capture_extreme_frame


def test_compact_hdc_preserves_the_bound_physical_viewport(tmp_path):
    calls = []
    def command(*args, **kwargs):
        calls.append(args)
        if args[:2] == ('file', 'recv'):
            Image.new('RGB', WIRE_SIZE).save(Path(args[-1]))
    device = SimpleNamespace(screen_size=(1260, 2844), command=command)
    image = capture_extreme_frame(device, tmp_path)
    assert image.size == device.screen_size == (1260, 2844)
    assert calls[0][-4:] == ('-w', '852', '-h', '1920')
    assert calls[1][:2] == ('file', 'recv')
    assert not list(tmp_path.iterdir())
    assert '852×1920' in device.last_screenshot_timing


@pytest.mark.parametrize('size', [(1316, 2832), (2844, 1260), None])
def test_compact_hdc_rejects_unverified_or_other_viewports(tmp_path, size):
    device = SimpleNamespace(screen_size=size)
    assert capture_extreme_frame(device, tmp_path) is None
