import json
import re
import subprocess
from unittest.mock import Mock

import pytest

from app import Device, FarmDeviceLocked, HdcServerUnavailable, STAR_BUNDLE


def phone():
    d = Device('hdc', 'ocr')
    d.device, d.verified_fingerprint = 'phone', 'a' * 64
    return d


def tree(bundle=STAR_BUNDLE):
    return {'children':[{'attributes':{'type':'root','focused':'true','visible':'true',
                                      'bundleName':bundle, 'text':'error or failed'}}]}


def response(cmd, data, *, defect=None):
    token = re.search(r'sfa_focus_([a-f0-9]+)\.json', cmd)[1]
    path = f'/data/local/tmp/sfa_focus_{token}.json'
    begin, end = f'SFA_FOCUS_{token}_BEGIN', f'SFA_FOCUS_{token}_END'
    if defect == 'wrong_path':
        path = '/data/local/tmp/old.json'
    if defect == 'missing_end':
        end = ''
    if defect == 'duplicate_mark':
        begin = f'{begin}\n{begin}'
    return f'DumpLayout saved to:{path}\n{begin}\n{json.dumps(data)}\n{end}'


def test_verified_phone_uses_one_request_and_fresh_tree_every_time():
    d=phone()
    replies=iter([tree(),tree('another.app')])
    d.command=Mock(side_effect=lambda shell,cmd,**_kw: response(cmd,next(replies)))
    assert d.foreground_bundles() == {STAR_BUNDLE}
    assert d.foreground_bundles() == {'another.app'}
    first, second = d.command.call_args_list
    assert first.kwargs==second.kwargs=={'timeout':8,'check_output':False}
    assert first.args[1]!=second.args[1]


@pytest.mark.parametrize('defect', ['missing_end','duplicate_mark','wrong_path','non_dict'])
def test_partial_or_invalid_fast_reply_rebuilds_with_compatible_path(defect):
    d=phone()
    legacy=Mock(return_value=tree('legacy.app'))
    d.window_layout=legacy
    d.command=Mock(side_effect=lambda shell,cmd,**kw:
                   response(cmd,None if defect=='non_dict' else tree(),defect=defect))
    assert d.foreground_bundles() == {'legacy.app'}
    assert d.foreground_bundles() == {'legacy.app'}
    assert d.command.call_count==1 and legacy.call_count==2
    d.device='other-phone'
    d.command.side_effect=lambda shell,cmd,**kw: response(cmd,tree())
    assert d.foreground_bundles() == {STAR_BUNDLE}


def test_lock_screen_still_raises_after_one_request():
    d=phone()
    screen={'children':[{'attributes':{'type':'WindowScene','bundleName':'com.ohos.sceneboard',
                                       'focused':'true','visible':'true'},
                         'children':[{'attributes':{'id':'ScreenLockRootComponent'}}]}]}
    d.command=Mock(side_effect=lambda shell,cmd,**_:response(cmd,screen))
    with pytest.raises(FarmDeviceLocked):
        d.foreground_bundles()
    d.command.assert_called_once()


@pytest.mark.parametrize('error',[subprocess.TimeoutExpired('hdc',8),HdcServerUnavailable('server')])
def test_transport_failures_are_not_accepted_or_retried(error):
    d=phone()
    d.command=Mock(side_effect=error)
    d.window_layout=Mock()
    with pytest.raises(type(error)):
        d.foreground_bundles()
    d.window_layout.assert_not_called()


def test_changed_phone_during_request_does_not_fall_back_or_authorize():
    d=phone()
    d.window_layout=Mock()
    def changed(shell,cmd,**_):
        d.device='replacement'
        return response(cmd,tree())
    d.command=Mock(side_effect=changed)
    with pytest.raises(RuntimeError,match='手机连接已变化'):
        d.foreground_bundles()
    d.window_layout.assert_not_called()
