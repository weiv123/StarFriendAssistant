"""Optional compact HDC capture for the bound-device extreme farming mode."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from PIL import Image


WIRE_SIZE = (852, 1920)
VERIFIED_PANEL_SIZE = (1260, 2844)
REMOTE_JPEG = '/data/local/tmp/star_friend_extreme_frame.jpeg'


def capture_extreme_frame(device, data, *, timeout_for=None):
    """Receive fewer JPEG bytes without changing physical input coordinates.

    Use only after a full-size frame established the real panel size. The
    caller is responsible for current-page/foreground and lifecycle checks.
    """
    if (getattr(device, 'screen_size', None) != VERIFIED_PANEL_SIZE
            or getattr(device, 'garden_capture', None) is not None):
        return None
    started = perf_counter()
    width, height = WIRE_SIZE
    limits = lambda: {'timeout': timeout_for(3)} if timeout_for else {'timeout': 5}
    with TemporaryDirectory(dir=Path(data)) as folder:
        local = Path(folder) / 'frame.jpeg'
        device.command('shell', 'snapshot_display', '-f', REMOTE_JPEG,
                       '-w', str(width), '-h', str(height), **limits())
        captured = perf_counter()
        device.command('file', 'recv', REMOTE_JPEG, str(local), **limits())
        received = perf_counter()
        with Image.open(local) as source:
            if source.size != WIRE_SIZE:
                raise ValueError('HDC compact capture did not return the requested viewport.')
            result = source.convert('RGB').resize(VERIFIED_PANEL_SIZE, Image.Resampling.BILINEAR)
    ready = perf_counter()
    device.last_screenshot_timing = (
        f'手机截图 {(captured-started)*1000:.0f}、传回 {(received-captured)*1000:.0f}、'
        f'解码及坐标恢复 {(ready-received)*1000:.0f} 毫秒（852×1920 传输）')
    return result
