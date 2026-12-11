"""Synthetic screens only: no phone, persisted account IDs or OCR setup."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch, Mock
from PIL import Image, ImageDraw

from friend_search import (HighFriendNavigator, HighFriendNavigationError,
                           HighFriendInterrupted, SearchView, ICON, REFERENCE_SIZE)


def card_view(offset=0, two=False, portrait=True):
    screen = Image.new('RGB', REFERENCE_SIZE, (80,110,150))
    draw = ImageDraw.Draw(screen)
    ys = [1020+offset]+([1300] if two else [])
    for y in ys:
        draw.rounded_rectangle((112,y,1152,y+219), 15, fill=(254,248,236))
        if portrait:
            draw.ellipse((148,y+34,288,y+174),fill=(84,50,35),outline='white',width=4)
            draw.ellipse((169,y+55,267,y+152),fill=(130,100,60))
    return SearchView(screen,ICON,'filled')


class HighFriendScreenTests(TestCase):
    def setUp(self):
        self.n = HighFriendNavigator.__new__(HighFriendNavigator)

    def test_card_no_add_button_and_two_vertical_positions(self):
        for dy in (0,130):
            v=card_view(dy)
            self.assertEqual(v.result()[0],'unknown')
            point=self.n.result_avatar(v)
            self.assertIsNotNone(point)
            self.assertLess(abs(point[0]-218),6)
            self.assertLess(abs(point[1]-(1124+dy)),6)

    def test_card_ambiguous_or_missing_avatar_no_tap(self):
        self.assertIsNone(self.n.result_avatar(card_view(two=True)))
        self.assertIsNone(self.n.result_avatar(card_view(portrait=False)))

    def test_mini_profile_reads_only_labeled_id_and_visit_button(self):
        raw = Image.new('RGB', REFERENCE_SIZE, (90,182,220))
        ImageDraw.Draw(raw).rounded_rectangle((265,894,498,969),30,fill=(245,168,103))
        self.n.ocr = Mock(side_effect=['拜访','星空|D:0012345678','星空ID:0012345678'])
        match = self.n.search_mini_profile(raw,(218,1113))
        self.assertEqual(match[0],'0012345678')
        self.assertEqual(match[1],(382,932))
        for reads in (
            ['添加好友'],
            ['拜访','0012345678','星空专属ID:0012345678'],
            ['拜访','星空ID:0012345678','星空ID:0012345679'],
            ['拜访','星空ID:00123456789','星空ID:00123 45678'],
        ):
            self.n.ocr = Mock(side_effect=reads)
            self.assertIsNone(self.n.search_mini_profile(raw,(218,1113)))

    def test_short_profile_visits_from_one_confirmed_frame_or_skips_mismatch(self):
        for account, should_visit in [('0012345678',True),('0012345679',False)]:
            n = self.n
            raw = Image.new('RGB',REFERENCE_SIZE)
            blank=SimpleNamespace(state='empty',result=lambda:('unknown',None,None))
            filled=SimpleNamespace(state='filled')
            n.raw=Mock(side_effect=[raw,raw]); n.check=lambda:None
            n.home=lambda _:True; n.profile=lambda _:None; n.norm=lambda im:im; n.hit=lambda *a:(1,2)
            n.search=Mock(side_effect=[None,blank,filled]); n.tap=Mock()
            def await_raw(predicate, **kw):
                if kw.get('diagnostic')=='high_friend_search_profile':
                    self.assertTrue(predicate(raw))
                return raw
            n.await_raw=await_raw
            n.list_entry=lambda im:(30,50); n.cards=lambda v:[]
            n.field=lambda v, **kw:'0012345678'
            n.result_avatar=lambda v:(218,1113)
            n.device=Mock(); n.device.search_input_point.return_value=(100,200)
            n.runner=Mock()
            n.return_home=Mock()
            n.search_mini_profile=Mock(return_value=(account,(382,932),(265,894,234,76)))
            if should_visit:
                self.assertIs(n.visit_id('0012345678'),raw)
                self.assertEqual(n.tap.call_args.args[0],(382,932))
            else:
                self.assertIsNone(n.visit_id('0012345678'))
                n.return_home.assert_called_once()
                self.assertEqual(n.tap.call_count,3)
            self.assertEqual(n.raw.call_count,2)

    def test_field_requires_independent_exact_reads(self):
        v=card_view()
        for values,valid in [(['0012345678','0012345678'],'0012345678'),
                             (['0012345678','0012345679'],None),
                             (['00-12345678','00-12345678'],None)]:
            self.n.ocr=Mock(side_effect=values)
            self.assertEqual(self.n.field(v),valid)
        self.n.ocr=Mock(return_value='0012345678')
        self.assertEqual(self.n.field(v,expected='0012345678'),'0012345678')
        self.n.ocr.assert_called_once()

    def test_soft_pause_never_dispatches_tap(self):
        self.n.should_stop=lambda:True
        self.n.runner=Mock()
        with self.assertRaises(HighFriendInterrupted):
            self.n.tap((10,20),(100,200))
        self.n.runner.click.assert_not_called()

    def test_profile_id_mismatch_must_not_visit_or_harvest(self):
        n=self.n
        raw=Image.new('RGB',(400,900))
        blank=SimpleNamespace(state='empty',result=lambda:('unknown',None,None))
        filled=SimpleNamespace(state='filled')
        n.raw=Mock(return_value=raw); n.check=lambda:None
        n.home=lambda _:True; n.profile=lambda _:None
        n.search=Mock(side_effect=[None,blank,filled])
        n.norm=lambda im:im; n.hit=lambda *a:(1,2)
        n.tap=Mock(); n.await_raw=Mock(return_value=raw)
        n.list_entry=lambda im:(30,50); n.cards=lambda v:[]
        n.field=lambda v, **kw:'0012345678'; n.result_avatar=lambda v:(110,115)
        n.device=Mock();n.device.search_input_point.return_value=(100,200)
        n.runner=Mock(); n.ocr=Mock()
        with patch('friend_profile_ocr.read_profile_id',return_value='0012345679'):
            with self.assertRaisesRegex(HighFriendNavigationError,'未拜访'):
                n.visit_id('0012345678')
        self.assertEqual([c.args[0] for c in n.tap.call_args_list],
                         [(1,2),(30,50),(110,115)])
        n.device.garden_input.assert_called_once()

    def test_complete_profile_uses_calibrated_id(self):
        n = self.n
        raw = Image.new('RGB',(400,900))
        fresh_profile = raw.copy()
        blank = SimpleNamespace(state='empty',result=lambda:('unknown',None,None))
        filled = SimpleNamespace(state='filled')
        n.raw=Mock(side_effect=[raw,raw,fresh_profile]); n.check=lambda:None
        n.home=lambda _:True
        n.profile=Mock(side_effect=[None,SimpleNamespace(id_box=(0,0,100,230))])
        n.search=Mock(side_effect=[None,blank,filled]); n.norm=lambda im:im; n.hit=lambda *a:(1,2)
        n.tap=Mock(); n.await_raw=Mock(return_value=raw)
        n.list_entry=lambda im:(30,50); n.cards=lambda v:[]
        n.field=Mock(return_value='0012345678'); n.result_avatar=Mock(return_value=(110,115))
        n.device=Mock(); n.device.search_input_point.return_value=(100,200)
        n.device.farm_view_identity.return_value=('a'*64,raw.size)
        n.runner=Mock(); n.ocr=Mock()
        with patch('friend_profile_regions.read_profile_regions',return_value=SimpleNamespace(account='0012345678',source='calibrated')) as read, \
             patch('friend_search._label_point',return_value=(260,480)):
            self.assertIs(n.visit_id('0012345678'),raw)
        self.assertEqual(n.field.call_count,1)
        n.result_avatar.assert_called_once()
        self.assertEqual(read.call_args.kwargs['fingerprint'],'a'*64)
        self.assertEqual([c.args[0] for c in n.tap.call_args_list],[(1,2),(30,50),(110,115),(260,480)])

    def test_unknown_screen_no_blind_recovery(self):
        n=self.n
        n.raw=lambda:object(); n.norm=lambda im:im
        n.profile=lambda _:None;n.search=lambda _:None;n.home=lambda _:False
        n.hit=lambda *a:None;n.garden=lambda _:False;n.back=Mock();n.h=Mock()
        with self.assertRaisesRegex(HighFriendNavigationError,'盲退'):
            n.return_home()
        n.back.assert_not_called()
        n.h.ensure_home.assert_not_called()

    def test_return_uses_recent_unmodified_garden_and_confirms_home_once(self):
        n = self.n
        garden = Image.new('RGB',(630,1422))
        home = garden.copy()
        n.device=SimpleNamespace(device='linked',screen_size=garden.size)
        n.runner=SimpleNamespace(last_image=garden,log=Mock())
        n.h=Mock(); n.norm=lambda im:im; n.profile=lambda im:None; n.search=lambda im:None
        n.garden=lambda im: im is garden
        n.home=lambda im: im is home
        n.hit=lambda im,key,_: (550,1110) if im is garden and key=='return_home' else None
        n._last_raw=garden; n._last_raw_at=100
        def need_home():
            n._last_raw=home; n._last_raw_at=101; n.runner.last_image=home
            return home
        n.raw=Mock(side_effect=need_home)
        with patch('friend_search.time.monotonic',return_value=101.5):
            n._remember_frame('_recent_garden',garden)
            n.return_home(reuse_visited=True)
            self.assertIs(n._take_frame('_recent_home'),home)
            self.assertIsNone(n._take_frame('_recent_home'))
        n.raw.assert_called_once()
        n.h.tap.assert_called_once_with(550,1110)
        n.h.ensure_home.assert_not_called()

    def test_navigation_cache_refuses_stale_replaced_or_other_device_frame(self):
        n = self.n
        screen=Image.new('RGB',(630,1422))
        n._last_raw=screen; n._last_raw_at=100
        for now,target,last in [(105,'first',screen),(102,'other',screen),(102,'first',screen.copy())]:
            n.device=SimpleNamespace(device='first',screen_size=screen.size)
            n.runner=SimpleNamespace(last_image=last)
            n._remember_frame('_recent_home',screen)
            n.device.device=target
            with patch('friend_search.time.monotonic',return_value=now):
                self.assertIsNone(n._take_frame('_recent_home'))

    def test_search_view_is_located_once_per_screen_including_a_miss(self):
        n = self.n
        first, second = object(),object()
        view = object()
        n.device=Mock()
        n.device.locate_friend_search.side_effect=[RuntimeError(),view]
        self.assertIsNone(n.search(first))
        self.assertIsNone(n.search(first))
        self.assertIs(n.search(second),view)
        self.assertIs(n.search(second),view)
        self.assertEqual(n.device.locate_friend_search.call_count,2)

    def test_adaptive_transition_wait_requires_two_observed_early_frames_and_resets_on_change(self):
        n = self.n
        n.device=SimpleNamespace(device='phone',screen_size=(630,1422))
        n.runner=Mock()
        n.check=Mock()
        settled=object()
        def observed(predicate, **kwargs):
            self.assertFalse(predicate(object()))
            self.assertTrue(predicate(settled))
            return settled
        n.await_raw=observed
        predicate=lambda im: im is settled
        n.await_transition('visit',predicate)
        n.await_transition('visit',predicate)
        n.runner.wait.assert_not_called()
        self.assertIs(n.await_transition('visit',predicate),settled)
        n.runner.wait.assert_called_once_with(.65)
        n.runner.wait.reset_mock()
        n.await_transition('home',predicate,cleanup=True)
        n.runner.wait.assert_not_called()
        n.device.screen_size=(650,1400)
        n.await_transition('visit',predicate)
        n.runner.wait.assert_not_called()

    def recording_nav(self, frames):
        n = self.n
        n.raw = Mock(side_effect=frames)
        n.check = Mock()
        n.runner = Mock()
        n.back = Mock()
        n.norm = lambda im: im
        n.recording_diagnostic = Mock()
        return n

    def test_recording_recovery_needs_two_fresh_original_garden_frames(self):
        a,b = object(),object()
        n = self.recording_nav([a,b])
        n.profile = lambda im: None
        n.same_recording_garden = Mock(return_value=True)
        self.assertIs(n.recover_recording('origin'), b)
        n.back.assert_not_called()
        self.assertEqual(n.raw.call_count, 2)

    def test_recording_recovery_known_profile_back_once_then_original(self):
        panel,a,b = object(),object(),object()
        n = self.recording_nav([panel,a,b])
        n.profile = lambda im: object() if im is panel else None
        n.same_recording_garden = Mock(return_value=True)
        self.assertIs(n.recover_recording('origin'), b)
        n.back.assert_called_once()
        self.assertTrue(n._recording_back_sent)

    def test_recording_recovery_unknown_never_back_or_reuse_one_frame(self):
        for same in (False, True):
            raw = object()
            n = self.recording_nav([raw]*3)
            n.profile = lambda im: None
            n.same_recording_garden = Mock(return_value=same)
            with self.assertRaises(HighFriendNavigationError):
                n.recover_recording('origin')
            n.back.assert_not_called()

    def test_failed_close_is_not_replayed_by_recovery(self):
        panel = object()
        n = self.recording_nav([panel])
        n.profile = lambda im: object()
        n._recording_back_sent = True
        with self.assertRaises(HighFriendNavigationError):
            n.recover_recording('origin')
        n.back.assert_not_called()

    def test_recording_back_intent_survives_transport_failure(self):
        n = self.recording_nav([])
        n.back.side_effect = RuntimeError('lost receipt')
        with self.assertRaises(RuntimeError):
            n._back_recording()
        self.assertTrue(n._recording_back_sent)
        with self.assertRaises(HighFriendNavigationError):
            n._back_recording()
        n.back.assert_called_once()

    def test_recording_recovery_propagates_stop_without_input(self):
        n = self.recording_nav([])
        n.check.side_effect = HighFriendInterrupted('stop')
        with self.assertRaises(HighFriendInterrupted):
            n.recover_recording('origin')
        n.raw.assert_not_called()
        n.back.assert_not_called()

    def test_translucent_unknown_modal_cannot_resume_on_visible_header(self):
        import numpy as np
        n = self.n
        n.garden = lambda im: True
        n.profile = lambda im: None
        n.search = lambda im: None
        n.norm = lambda im: im
        n.h = Mock()
        n.h.card_layout.return_value = ((1,2,3,4,5), [])
        n.h.friend_similarity.return_value = 1.
        n.h.card_identity.return_value = ('avatar','name')
        n.h.card_scores.return_value = (1.,1.)
        n.h.confirmed_card.return_value = True
        original = np.full((1422,630,3),100,np.uint8)
        self.assertTrue(n.same_recording_garden(original.copy(), original))
        overlay = original.copy()
        overlay[500:1000,100:530] = 150
        self.assertFalse(n.same_recording_garden(overlay, original))
