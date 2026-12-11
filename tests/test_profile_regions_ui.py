import queue
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image
import pytest
import app


FINGERPRINT = 'a' * 64


def controller():
    c = SimpleNamespace(events=queue.Queue(), log=Mock())
    c.launch_garden_tool = Mock(return_value=True)
    return c


def device(image=None):
    d = Mock()
    d.device = 'test-target'
    d.device_fingerprint.return_value = FINGERPRINT
    d.screenshot.return_value = image or Image.new('RGB', (1260, 2844))
    return d


def run_work(c, d):
    c.launch_garden_tool.call_args.args[1](d)


def test_capture_only_emits_verified_current_profile():
    c, d = controller(), device()
    with patch('friend_profile_ocr.profile_page', return_value=object()):
        assert app.App.capture_profile_regions(c)
        run_work(c, d)
    kind, (image, fingerprint, target) = c.events.get_nowait()
    assert kind == 'profile_regions_picker'
    assert image is d.screenshot.return_value
    assert (fingerprint, target) == (FINGERPRINT, 'test-target')
    d.click.assert_not_called()
    d.garden_input.assert_not_called()
    assert 'return_from' not in c.launch_garden_tool.call_args.kwargs


@pytest.mark.parametrize('reason', ['changed_phone', 'not_profile', 'no_fingerprint'])
def test_capture_rejects_untrusted_source(reason):
    c, d = controller(), device()
    if reason == 'changed_phone':
        d.device_fingerprint.side_effect = [FINGERPRINT, 'b'*64]
    if reason == 'no_fingerprint':
        d.device_fingerprint.return_value = None
    with patch('friend_profile_ocr.profile_page', return_value=None):
        app.App.capture_profile_regions(c)
        with pytest.raises(app.FarmStopped):
            run_work(c, d)
    assert c.events.empty()


def test_save_uses_captured_image_and_optional_name_without_touching_phone():
    c, d = controller(), device()
    original = Image.new('RGB', (1260, 2844))
    box = (600, 950, 850, 1000)
    with (patch('friend_profile_ocr.profile_page', return_value=object()),
          patch('friend_profile_regions.ProfileRegions') as store):
        app.App.save_profile_regions(c, original, FINGERPRINT, 'test-target', box, None)
        run_work(c, d)
    store.return_value.save.assert_called_once_with(FINGERPRINT, original, d.recognize_private, box, None)
    store.return_value.clear.assert_not_called()
    assert c.events.get_nowait() == ('profile_regions_saved', (None, False))
    d.garden_input.assert_not_called()


@pytest.mark.parametrize('reason', ['target', 'fingerprint', 'size', 'profile', 'changed_after_shot'])
def test_save_rejects_device_or_page_changes(reason):
    c, d = controller(), device()
    original = Image.new('RGB', (1260, 2844))
    if reason == 'target': d.device = 'another-target'
    if reason == 'fingerprint': d.device_fingerprint.return_value = 'b'*64
    if reason == 'size': d.screenshot.return_value = Image.new('RGB', (1316, 2832))
    if reason == 'changed_after_shot': d.device_fingerprint.side_effect = [FINGERPRINT, 'b'*64]
    with (patch('friend_profile_ocr.profile_page', return_value=None if reason == 'profile' else object()),
          patch('friend_profile_regions.ProfileRegions') as store):
        app.App.save_profile_regions(c, original, FINGERPRINT, 'test-target', (1,2,3,4), None)
        with pytest.raises(app.FarmStopped): run_work(c, d)
    store.return_value.save.assert_not_called()
    assert c.events.empty()


def test_clear_is_scoped_to_verified_phone_and_size():
    c, d = controller(), device()
    original = Image.new('RGB', (1260, 2844))
    with patch('friend_profile_regions.ProfileRegions') as store:
        app.App.save_profile_regions(c, original, FINGERPRINT, 'test-target', None, None, clear=True)
        run_work(c, d)
    store.return_value.clear.assert_called_once_with(FINGERPRINT, original.size)
    store.return_value.save.assert_not_called()


def test_picker_requires_id_and_keeps_name_optional():
    import tkinter as tk
    from tkinter import ttk
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    try:
        window = tk.Toplevel(root)
        c = SimpleNamespace(dialog_window=Mock(return_value=window), save_profile_regions=Mock())
        image = Image.new('RGB', (1260, 2844))
        app.App.show_profile_regions_picker(c, image, FINGERPRINT, 'test-target')
        root.update()
        def widgets(w):
            for item in w.winfo_children():
                yield item
                yield from widgets(item)
        all_widgets = list(widgets(window))
        save = next(w for w in all_widgets if isinstance(w, ttk.Button) and w.cget('text') == '保存区域')
        canvas = next(w for w in all_widgets if isinstance(w, tk.Canvas))
        assert save.instate(['disabled'])
        canvas.event_generate('<ButtonPress-1>', x=30, y=60)
        canvas.event_generate('<B1-Motion>', x=90, y=80)
        canvas.event_generate('<ButtonRelease-1>', x=90, y=80)
        root.update()
        assert not save.instate(['disabled'])
        save.invoke()
        args = c.save_profile_regions.call_args.args
        assert args[:3] == (image, FINGERPRINT, 'test-target')
        assert args[4] is None
        assert args[3][0] < args[3][2] <= image.width
        assert args[3][1] < args[3][3] <= image.height
    finally:
        root.destroy()
