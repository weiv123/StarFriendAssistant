import queue
import subprocess
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from PIL import Image
import app


FP = 'a' * 64


@pytest.fixture(autouse=True)
def local_test_data(monkeypatch,tmp_path):
    monkeypatch.setattr(app,'DATA',tmp_path)


def setup():
    controller = SimpleNamespace(events=queue.Queue(), log=Mock(), garden_control=None,
                                 launch_garden_tool=Mock(return_value=True))
    device = Mock()
    device.device = 'phone'
    device.device_fingerprint.return_value = FP
    device.screenshot.side_effect = [Image.new('RGB', (1260, 2844)), Image.new('RGB', (1260, 2844))]
    return controller, device


@pytest.mark.parametrize('previous,name,changed,message', [
    ([], '名称', True, '已新增'),
    ([], '', True, '名称未确认'),
    ([('0123456789', '')], '名称', True, '已补充名称'),
    ([('0123456789', '原名')], '新名', False, '保留原名称'),
])
def test_manual_import_read_only_and_preserves_names(previous, name, changed, message):
    c, d = setup()
    with (patch('friend_profile_regions.read_manual_profile', create=True,
                return_value=SimpleNamespace(account='0123456789', name=name)) as read,
          patch('app.HighFriendList') as store):
        store.return_value.entries.return_value = previous
        store.return_value.upsert.return_value = changed
        assert app.App.capture_current_friend_profile(c)
        c.launch_garden_tool.call_args.args[1](d)
    assert d.screenshot.call_count == 2
    first, fresh, recognize = read.call_args.args
    assert first is not fresh
    assert recognize is d.recognize_private
    store.return_value.upsert.assert_called_once_with('0123456789', name, preserve_name=True, keep_existing_name=True)
    d.click.assert_not_called()
    d.garden_input.assert_not_called()
    assert 'return_from' not in c.launch_garden_tool.call_args.kwargs
    assert c.launch_garden_tool.call_args.kwargs['prepare'] is None
    messages=[call.args[0] for call in c.log.call_args_list]
    assert any(message in item for item in messages)
    assert all('0123456789' not in item for item in messages)


@pytest.mark.parametrize('failure', ['fingerprint', 'changed', 'size', 'ocr', 'changed_after_read', 'same_image', 'invalid_id'])
def test_invalid_input_never_writes(failure):
    c, d = setup()
    if failure == 'fingerprint': d.device_fingerprint.return_value = None
    if failure == 'changed': d.device_fingerprint.side_effect = [FP, 'b' * 64]
    if failure == 'changed_after_read': d.device_fingerprint.side_effect = [FP, FP, 'b' * 64]
    if failure == 'size': d.screenshot.side_effect = [Image.new('RGB', (1260, 2844)), Image.new('RGB', (1316, 2832))]
    if failure == 'same_image': d.screenshot.side_effect = [Image.new('RGB', (1260, 2844))] * 2
    with (patch('friend_profile_regions.read_manual_profile', create=True,
                side_effect=ValueError('未确认资料') if failure == 'ocr' else None,
                return_value=SimpleNamespace(account='' if failure == 'invalid_id' else '0123456789', name='')),
          patch('app.HighFriendList') as store):
        app.App.capture_current_friend_profile(c)
        with pytest.raises((app.FarmStopped, ValueError)):
            c.launch_garden_tool.call_args.args[1](d)
    store.assert_not_called()


def test_queued_import_requires_user_ready_on_current_profile():
    c, _ = setup()
    c.garden_control = object()
    with patch('friend_profile_regions.read_manual_profile', create=True):
        app.App.capture_current_friend_profile(c)
    assert '当前仍是要录入' in c.launch_garden_tool.call_args.kwargs['prepare']


def test_both_interfaces_expose_manual_import():
    assert "command=self.capture_current_friend_profile" in Path(app.__file__).read_text(encoding='utf-8')
    source = Path(app.__file__).with_name('desktop_ui.py').read_text(encoding='utf-8')
    assert "self.action('capture_current_friend_profile', '录入当前好友资料')" in source


TCP = '192.0.2.17:43925'


def set_fresh_tcp_device(device, *, address=TCP):
    device.device = None
    device.hdc = r'C:\Tools\hdc.exe'
    device.address = address
    def connect(*, verify_screenshot=True):
        assert not verify_screenshot
        device.device = address or TCP
        device.screen_size = (1260, 2844)
        return device.device
    device.connect.side_effect = connect
    return device


def click_import(controller, device):
    app.App.capture_current_friend_profile(controller)
    assert controller.launch_garden_tool.call_args.kwargs['connect_standalone'] is False
    controller.launch_garden_tool.call_args.args[1](device)


def test_first_manual_import_connects_then_next_reuses_tcp_without_extra_image(tmp_path):
    c, first = setup()
    _, second = setup()
    set_fresh_tcp_device(first)
    set_fresh_tcp_device(second)
    with (patch('app.DATA',tmp_path),
          patch('friend_profile_regions.read_manual_profile',
                return_value=SimpleNamespace(account='0123456789',name='同一个人'))):
        click_import(c,first)
        click_import(c,second)
    first.connect.assert_called_once_with(verify_screenshot=False)
    second.connect.assert_not_called()
    assert first.screenshot.call_count == second.screenshot.call_count == 2
    assert second.device == TCP
    assert any('复用已验证的TCP' in call.args[0] for call in c.log.call_args_list)


def test_cached_tcp_screenshot_failure_reconnects_and_discards_partial_pair(tmp_path):
    c, d = setup()
    set_fresh_tcp_device(d)
    c._manual_profile_connection = (app.App.manual_profile_connection_key(d),TCP,FP,(1260,2844))
    discarded, first, fresh = (Image.new('RGB',(1260,2844)) for _ in range(3))
    d.screenshot.side_effect = [discarded,subprocess.TimeoutExpired('截图',15),first,fresh]
    with (patch('app.DATA',tmp_path),
          patch('friend_profile_regions.read_manual_profile',
                return_value=SimpleNamespace(account='0123456789',name='')) as read):
        click_import(c,d)
    d.connect.assert_called_once_with(verify_screenshot=False)
    assert read.call_args.args[:2] == (first,fresh)
    assert all(image is not discarded for image in read.call_args.args[:2])


def test_connection_setting_change_does_not_use_prior_tcp_session(tmp_path):
    c, d = setup()
    set_fresh_tcp_device(d,address='192.0.2.18:43925')
    c._manual_profile_connection = ((app.App.manual_profile_connection_key(d)[0],TCP,''),TCP,FP,(1260,2844))
    with (patch('app.DATA',tmp_path),
          patch('friend_profile_regions.read_manual_profile',
                return_value=SimpleNamespace(account='0123456789',name=''))):
        click_import(c,d)
    d.connect.assert_called_once_with(verify_screenshot=False)
    assert c._manual_profile_connection[1] == '192.0.2.18:43925'


def test_same_tcp_address_with_different_phone_cannot_import():
    c, d = setup()
    set_fresh_tcp_device(d)
    c._manual_profile_connection = (app.App.manual_profile_connection_key(d),TCP,FP,(1260,2844))
    d.device_fingerprint.return_value = 'b'*64
    with patch('app.HighFriendList') as store, pytest.raises(app.FarmStopped,match='手机身份已变化'):
        click_import(c,d)
    d.screenshot.assert_not_called()
    store.assert_not_called()


def test_manual_connection_check_seeds_profile_reuse():
    c, d = setup()
    set_fresh_tcp_device(d)
    d.device = TCP
    d.screen_size = (1260,2844)
    c.garden_alerts = Mock()
    c.sync_wol_connection = Mock()
    c.stop = Mock()
    app.App.report_connected(c,d,TCP)
    assert c._manual_profile_connection == (app.App.manual_profile_connection_key(d), TCP, FP, (1260,2844))

def test_auto_discovered_phone_reuses_transport_but_rechecks_one_device():
    c, first = setup()
    _, second = setup()
    set_fresh_tcp_device(first,address='')
    set_fresh_tcp_device(second,address='')
    second.command.return_value = TCP+'\n'
    with patch('friend_profile_regions.read_manual_profile',
               return_value=SimpleNamespace(account='0123456789',name='')):
        click_import(c,first)
        click_import(c,second)
    assert first.screenshot.call_count==second.screenshot.call_count==2
    first.connect.assert_called_once_with(verify_screenshot=False)
    second.command.assert_called_once_with('list','targets',timeout=4)
    second.connect.assert_not_called()


def test_refuses_auto_reuse_when_a_second_device_appears():
    c,d=setup()
    set_fresh_tcp_device(d,address='')
    c._manual_profile_connection=(app.App.manual_profile_connection_key(d),TCP,FP,(1260,2844))
    d.command.return_value=TCP+'\nsecond-device\n'
    d.connect.side_effect=RuntimeError('多台设备')
    with pytest.raises(RuntimeError,match='多台设备'):
        click_import(c,d)
    d.connect.assert_called_once_with(verify_screenshot=False)
    d.screenshot.assert_not_called()
    assert '无图可保存' in str(c.log.call_args_list)


def test_failed_ocr_logs_two_clickable_local_diagnostics_and_separate_timing(tmp_path):
    c,d=setup()
    with patch('friend_profile_regions.read_manual_profile',
               return_value=SimpleNamespace(account=None,name='')):
        with pytest.raises(app.FarmStopped,match='完整 ID'):
            click_import(c,d)
    paths=list((tmp_path/'farm_diagnostics').glob('*.jpg'))
    assert len(paths)==2
    messages=[call.args[0] for call in c.log.call_args_list]
    for path in paths:
        assert any(str(path.resolve()) in message and '诊断图' in message for message in messages)
    assert any('第一张图' in message and '第二张图' in message and '资料识别' in message for message in messages)


def test_classic_preview_links_a_manual_diagnostic_image(tmp_path):
    image = tmp_path/'farm_diagnostics'/'manual_profile_frame_1.jpg'
    image.parent.mkdir()
    Image.new('RGB',(24,30)).save(image)
    c=SimpleNamespace(logbox=Mock())
    c.logbox.index.return_value='1.0'
    app.App.append_log_preview(c, f'手动录入诊断图（第 1 张）：{image}')
    tag,event,handler=c.logbox.tag_bind.call_args.args
    assert tag.startswith('log_image_') and event=='<Button-1>'
    with patch('app.os.startfile') as open_image:
        handler(None)
    open_image.assert_called_once_with(str(image.resolve()))


def test_connection_discovery_defers_its_capture_when_profile_will_take_it():
    device=app.Device('hdc.exe','tesseract.exe')
    device._connect_command=Mock(return_value=TCP+'\n')
    device.screenshot=Mock()
    assert device.connect(verify_screenshot=False)==TCP
    device.screenshot.assert_not_called()
    assert device.screen_size is None
