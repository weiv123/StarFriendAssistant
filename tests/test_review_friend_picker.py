from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

import app
from friend_harvest import SIZE


def open_mock_picker(monkeypatch, screen_height):
    window = Mock()
    window.winfo_screenheight.return_value = screen_height
    picker = Mock()
    picker.dialog_window.return_value = window
    picker.save_garden_selection.return_value = nullcontext()
    preview = Mock()
    monkeypatch.setattr(app.ttk, 'Frame', Mock())
    monkeypatch.setattr(app.ttk, 'Button', Mock())
    monkeypatch.setattr(app.ttk, 'Label', Mock(side_effect=lambda *a, **kw: preview if 'image' in kw else Mock()))
    photo = Mock(side_effect=lambda image, **kw: image)
    monkeypatch.setattr(app.ImageTk, 'PhotoImage', photo)
    return picker, window, preview, photo


@pytest.mark.parametrize('screen_height, expected_height', [(1000, 633), (720, 575)])
def test_bottom_probe_candidate_is_visible_and_saves_original_coordinates(
        monkeypatch, screen_height, expected_height):
    picker, window, preview, photo = open_mock_picker(monkeypatch, screen_height)
    sample = ((300, 1126), object())
    positions = Mock()
    source = ('phone', SIZE)
    app.App.show_friend_crop_picker(
        picker, Image.new('RGB', SIZE), '蓝色筑梦花', [sample],
        probe_context=(positions, (True, (220, 1000))), source=source)

    shown = photo.call_args.args[0]
    assert shown.height == expected_height
    if screen_height == 1000:
        assert shown.getpixel((300, 632)) == (112, 255, 224)
    click = preview.bind.call_args.args[1]
    click(SimpleNamespace(x=round(300 * shown.width / SIZE[0]),
                          y=round((1126 - 510) * shown.height / 633)))
    picker.save_garden_selection.assert_called_once_with(source)
    positions.reload.assert_called_once()
    positions.save.assert_called_once_with(**{'蓝色筑梦花': (80, 126, 1)})
    window.destroy.assert_called_once()


def test_standard_picker_keeps_original_preview_and_saves_sample(monkeypatch, tmp_path):
    picker, window, preview, photo = open_mock_picker(monkeypatch, 1000)
    path = tmp_path / 'sample.png'
    monkeypatch.setattr(app, 'friend_crop_sample_path', lambda data, crop: path)
    save_sample = Mock()
    monkeypatch.setattr(app, 'save_device_seed', save_sample)
    sample = ((300, 840), np.zeros((32, 40, 3), dtype=np.uint8))
    app.App.show_friend_crop_picker(picker, Image.new('RGB', SIZE), '蓝色筑梦花', [sample])

    assert photo.call_args.args[0].size == (SIZE[0], 590)
    window.winfo_screenheight.assert_not_called()
    click = preview.bind.call_args.args[1]
    click(SimpleNamespace(x=300, y=330))
    output, destination = save_sample.call_args.args
    assert output.size == (36, 28)
    assert destination == path
    window.destroy.assert_called_once()
