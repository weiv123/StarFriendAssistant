"""Failure-only search recovery; no live phone or account fixtures."""
from types import SimpleNamespace
from unittest.mock import Mock, patch
import pytest
from friend_search import HighFriendNavigator, HighFriendNavigationError


def cleanup(frames):
    n = HighFriendNavigator.__new__(HighFriendNavigator)
    n.raw = Mock(side_effect=frames)
    n.norm = lambda raw: raw
    n.search = lambda raw: object() if raw.startswith('search') else None
    n.profile = lambda raw: None
    n.garden = lambda raw: False
    n.home = lambda raw: raw == 'home'
    n.hit = lambda *a: None
    n.back = Mock()
    n.runner = SimpleNamespace(wait=Mock(), log=Mock())
    n._remember_frame = Mock()
    return n


def test_search_back_may_close_input_layer_then_confirmed_modal():
    n = cleanup(['search-ime', 'search', 'search', 'home'])
    n.return_home()
    assert n.back.call_count == 2
    assert n.raw.call_count == 4
    n._remember_frame.assert_called_with('_recent_home', 'home')


def test_delayed_close_reuses_settled_home_without_second_back():
    n = cleanup(['search', 'search-transition', 'home'])
    n.return_home()
    n.back.assert_called_once()
    assert n.raw.call_count == 3


def test_unknown_after_back_never_receives_another_back():
    n = cleanup(['search', 'unknown'])
    with pytest.raises(HighFriendNavigationError, match='盲退'):
        n.return_home()
    n.back.assert_called_once()


def test_stuck_search_is_bounded_not_infinite_back():
    n = cleanup(['search'] * 5)
    with pytest.raises(HighFriendNavigationError, match='两次返回'):
        n.return_home()
    assert n.back.call_count == 2


def visit_setup(field, cards):
    n = HighFriendNavigator.__new__(HighFriendNavigator)
    blank = SimpleNamespace(state='empty',result=lambda:('unknown',None,None))
    filled = SimpleNamespace(state='filled',image=object())
    raw = SimpleNamespace(size=(1260,2844))
    n.raw = Mock(return_value=raw); n.check = lambda: None
    n.home = lambda raw: True; n.profile = lambda raw: None
    n.norm = lambda raw: raw; n.hit = lambda *a: (1,2)
    n.search = Mock(side_effect=[None, blank] + [filled] * 4)
    n.tap = Mock(); n.await_raw = Mock(return_value=raw)
    n.list_entry = lambda raw: (20,30)
    n.cards = lambda view: [] if view is blank else cards
    n.field = lambda view, **kwargs: field
    n.result_avatar = Mock(return_value=None)
    n.device = Mock(); n.device.search_input_point.return_value = (10,20)
    n.runner = Mock(); n.ocr = Mock(); n.return_home = Mock()
    n._remember_frame = Mock()
    return n


@pytest.mark.parametrize('field,reason',[(None,'OCR 未通过'),('1111111111','不一致')])
def test_bad_input_is_not_mislabeled_no_result_or_clicked(field,reason):
    n = visit_setup(field,[])
    with patch('friend_search._label_point',return_value=(20,30)):
        assert n.visit_id('0012345678') is None
    assert reason in str(n.runner.log.call_args_list)
    n.result_avatar.assert_not_called()
    n.return_home.assert_called_once()
    assert n.tap.call_count == 2


def test_explicit_no_result_with_verified_field_skips_and_reuses_cleanup():
    n = visit_setup('0012345678',[])
    with patch('friend_search._label_point',return_value=(20,30)):
        assert n.visit_id('0012345678') is None
    n.return_home.assert_called_once()
    assert n.raw.call_count == 2
    assert n.tap.call_count == 2
    assert n._remember_frame.call_args.args[0] == '_search_cleanup_frame'


def test_no_result_banner_with_card_is_conflict_not_safe_skip():
    n = visit_setup('0012345678',[(10,20,30,40)])
    with patch('friend_search._label_point',return_value=(20,30)):
        assert n.visit_id('0012345678') is None
    n.return_home.assert_called_once()
    assert '结果卡1个' in str(n.runner.log.call_args_list)
    assert n.tap.call_count == 2


def test_search_recovery_failure_cannot_be_reported_as_skipped():
    n = visit_setup(None,[])
    n.return_home.side_effect = HighFriendNavigationError('cleanup failed')
    with pytest.raises(HighFriendNavigationError,match='cleanup failed'):
        n.visit_id('0012345678')
    assert '已回家；仅本轮跳过' not in str(n.runner.log.call_args_list)


def test_search_page_lost_never_dispatches_cleanup_back():
    n = visit_setup(None,[])
    blank = SimpleNamespace(state='empty',result=lambda:('unknown',None,None))
    n.search = Mock(side_effect=[None,blank,None,None,None,None])
    with pytest.raises(HighFriendNavigationError,match='未点击'):
        n.visit_id('0012345678')
    n.return_home.assert_not_called()


def test_unreadable_mini_card_skips_only_after_confirmed_cleanup():
    n = visit_setup('0012345678', [(10,20,30,40)])
    from PIL import Image
    raw = Image.new('RGB', (1260,2844))
    n.raw.return_value = raw
    n.result_avatar.return_value = (220,1112)
    n._last_raw = raw
    n._mini_failure = '小卡完整 ID 未读清'
    def await_raw(predicate, **kwargs):
        if kwargs.get('diagnostic') == 'high_friend_search_profile':
            raise HighFriendNavigationError('资料未确认')
        return raw
    n.await_raw = await_raw
    assert n.visit_id('0012345678') is None
    n.return_home.assert_called_once()
    assert n.tap.call_count == 3  # list, search, avatar only; never Visit
    assert '资料识别未确认，已回家' in str(n.runner.log.call_args_list)


def test_unreadable_mini_unknown_screen_does_not_back_or_claim_skipped():
    n = visit_setup('0012345678', [(10,20,30,40)])
    from PIL import Image
    raw = Image.new('RGB', (1260,2844))
    n.raw.return_value = raw
    n.result_avatar.return_value = (220,1112)
    blank = SimpleNamespace(state='empty',result=lambda:('unknown',None,None))
    filled = SimpleNamespace(state='filled')
    n.search = Mock(side_effect=[None,blank,filled,None])
    n.cards = lambda v: [] if v is blank else [(10,20,30,40)]
    n._last_raw = raw
    def await_raw(predicate, **kwargs):
        if kwargs.get('diagnostic') == 'high_friend_search_profile':
            raise HighFriendNavigationError('资料未确认')
        return raw
    n.await_raw = await_raw
    with pytest.raises(HighFriendNavigationError, match='资料未确认'):
        n.visit_id('0012345678')
    n.return_home.assert_not_called()
    assert '资料识别未确认，已回家' not in str(n.runner.log.call_args_list)


def test_search_field_alternate_exact_target_is_equally_authoritative():
    from PIL import Image
    n = HighFriendNavigator.__new__(HighFriendNavigator)
    view = SimpleNamespace(image=Image.new('RGB',(1260,2844)))
    for first in ('12', '0012345679', ''):
        n.ocr = Mock(side_effect=[first, '0012345678'])
        assert n.field(view, expected='0012345678') == '0012345678'
    n.ocr = Mock(side_effect=['12', '0012345679'])
    assert n.field(view, expected='0012345678') is None


def test_unreadable_mini_cleanup_failure_is_not_reported_as_success():
    from PIL import Image
    n = visit_setup('0012345678', [(10,20,30,40)])
    raw = Image.new('RGB',(1260,2844))
    n.raw.return_value = raw
    n._last_raw = raw
    n.result_avatar.return_value = (220,1112)
    n.return_home.side_effect = HighFriendNavigationError('cleanup failed')
    def await_raw(predicate, **kwargs):
        if kwargs.get('diagnostic') == 'high_friend_search_profile':
            raise HighFriendNavigationError('资料未确认')
        return raw
    n.await_raw = await_raw
    with pytest.raises(HighFriendNavigationError,match='cleanup failed'):
        n.visit_id('0012345678')
    assert '资料识别未确认，已回家' not in str(n.runner.log.call_args_list)
    assert n.tap.call_count == 3


def test_return_home_failure_keeps_click_source_without_extra_capture_or_touch():
    from PIL import Image
    n = HighFriendNavigator.__new__(HighFriendNavigator)
    raw = Image.new('RGB',(1260,2844))
    n.raw = Mock(return_value=raw)
    n.norm = lambda im: im
    n.profile = lambda im: None
    n.search = lambda im: None
    n.garden = lambda im: True
    n.hit = lambda *args: (600,1200)
    n.h = Mock()
    n.await_transition = Mock(side_effect=HighFriendNavigationError('return timeout'))
    n.return_home_diagnostic = Mock()
    with pytest.raises(HighFriendNavigationError,match='return timeout'):
        n.return_home()
    n.h.tap.assert_called_once_with(600,1200)
    n.raw.assert_called_once()
    n.return_home_diagnostic.assert_called_once_with(raw,(600,1200))
    assert n.await_transition.call_args.kwargs['diagnostic'] == 'high_friend_return_home_after'


def test_known_mini_cleanup_closes_one_layer_then_search_and_home():
    from PIL import Image
    mini, search, home = [Image.new('RGB',(1260,2844)) for _ in range(3)]
    n = HighFriendNavigator.__new__(HighFriendNavigator)
    n.device = SimpleNamespace(device='phone')
    result = ('0012345678',(370,930),(260,900,220,74))
    n._mini_cleanup_context = ('phone',mini.size,(220,1112),mini,result)
    n.raw = Mock(side_effect=[mini,search,home])
    n.norm = lambda raw: raw
    n.search_mini_profile = Mock(return_value=None)
    n.profile = lambda raw: None
    n.search = lambda raw: object() if raw is search else None
    n.garden = lambda raw: False
    n.home = lambda raw: raw is home
    n.hit = lambda *args: None
    n.back = Mock()
    n.runner = Mock()
    n._remember_frame = Mock()
    n.return_home()
    assert n.back.call_count == 2
    assert n.raw.call_count == 3
    n._remember_frame.assert_called_with('_recent_home',home)


def test_stuck_mini_back_is_bounded_and_unknown_frame_is_not_blindly_closed():
    from PIL import Image
    for still_mini in (True,False):
        mini, next_frame = [Image.new('RGB',(1260,2844)) for _ in range(2)]
        n = HighFriendNavigator.__new__(HighFriendNavigator)
        n.device = SimpleNamespace(device='phone')
        result = ('0012345678',(370,930),(260,900,220,74))
        n._mini_cleanup_context = ('phone',mini.size,(220,1112),mini,result)
        n.raw = Mock(side_effect=[mini,next_frame])
        n.norm = lambda raw: raw
        n.search_mini_profile = Mock(return_value=result if still_mini else None)
        n.profile = n.search = lambda raw: None
        n.garden = n.home = lambda raw: False
        n.hit = lambda *args: None
        n.back = Mock()
        with pytest.raises(HighFriendNavigationError):
            n.return_home()
        n.back.assert_called_once()


def test_mini_cleanup_context_is_device_and_size_scoped():
    from PIL import Image
    raw = Image.new('RGB',(1260,2844))
    n = HighFriendNavigator.__new__(HighFriendNavigator)
    n.device = SimpleNamespace(device='other')
    n._mini_cleanup_context = ('phone',raw.size,(220,1112),raw,object())
    assert n.cleanup_mini(raw) is None
    assert n._mini_cleanup_context is None

@pytest.mark.parametrize('home_after_failure',[True,False])
def test_failed_friend_list_open_only_retries_from_reconfirmed_home(home_after_failure):
    n=visit_setup('0012345678',[])
    start, last = object(),object()
    n.raw=Mock(return_value=start)
    n._last_raw=last
    n.home=lambda frame: frame is start or home_after_failure
    n.search=lambda frame: None
    n.await_raw=Mock(side_effect=[HighFriendNavigationError('首次列表超时'),last])
    n.list_entry=lambda frame: None
    with pytest.raises(HighFriendNavigationError,match='添加好友' if home_after_failure else '首次列表超时'):
        n.visit_id('0012345678')
    assert n.tap.call_count == (2 if home_after_failure else 1)


@pytest.mark.parametrize('settled', [True, False])
def test_first_own_garden_miss_only_refreshes_once_before_any_touch(settled):
    n = visit_setup('0012345678', [])
    first, fresh = object(), object()
    n.raw = Mock(side_effect=[first, fresh])
    n.home = lambda frame: settled and frame is fresh
    n.search = n.profile = lambda frame: None
    def await_raw(predicate, **kwargs):
        if kwargs.get('diagnostic') == 'high_friend_home_before_visit':
            n.tap.assert_not_called()
            assert kwargs['attempts'] == 1
            if predicate(n.raw()):
                return fresh
            raise HighFriendNavigationError('重新确认自己的花园失败')
        raise HighFriendNavigationError('停止测试')
    n.await_raw = await_raw
    with pytest.raises(HighFriendNavigationError, match='停止测试' if settled else '重新确认自己的花园'):
        n.visit_id('0012345678')
    assert n.raw.call_count == 2
    assert n.tap.call_count == (1 if settled else 0)
