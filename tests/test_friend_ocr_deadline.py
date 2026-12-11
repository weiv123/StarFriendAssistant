from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from app import Device


@pytest.mark.parametrize('kwargs, explicit, manual', (
    ({}, 30, False),
    ({'timeout': 2}, 2, False),
    ({'timeout': 2}, 2, True),
))
def test_friend_ocr_uses_bounded_timeout_without_changing_ordinary_calls(tmp_path, kwargs, explicit, manual):
    window = Mock() if manual else None
    if window is not None:
        window.timeout.return_value = 1.25
    device = SimpleNamespace(ocr=str(tmp_path / 'tesseract.exe'), manual_window=window)
    image = Mock()
    with patch('app.DATA', tmp_path), patch('app.subprocess.run') as tesseract:
        tesseract.return_value = SimpleNamespace(returncode=0, stdout='193/200\n')
        assert Device.recognize(device, image, 'friend_game_quota', **kwargs) == '193/200\n'
    assert tesseract.call_args.kwargs['timeout'] == (1.25 if manual else explicit)
    if window is not None:
        window.timeout.assert_called_once_with(explicit)
