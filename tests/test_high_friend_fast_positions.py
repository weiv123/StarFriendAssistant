"""Stable anchors still require current visual evidence; no phone or real IDs."""
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
from PIL import Image, ImageDraw
from friend_search import FriendSearch, HighFriendNavigator, TITLE, ICON, REFERENCE_SIZE


def form():
    f = FriendSearch.__new__(FriendSearch)
    f.positions = SimpleNamespace(box=lambda name: None, save=Mock())
    f.templates = {'title': np.full((130,490,3),100,np.uint8),
                   'filled': np.full((100,95,3),220,np.uint8),
                   'empty': np.full((100,95,3),40,np.uint8)}
    def find(frame,name,*args,**kwargs):
        if name == 'title': return .99,TITLE
        if name == 'filled': return .99,ICON
    f.find = Mock(side_effect=find)
    image = Image.new('RGB',REFERENCE_SIZE)
    image.paste(Image.fromarray(f.templates['title']),TITLE[:2])
    image.paste(Image.fromarray(f.templates['filled']),ICON[:2])
    return f,image


def test_form_three_independent_observations_then_no_broad_search():
    f,image = form()
    for _ in range(3): f.locate(image.copy())
    f.find.reset_mock()
    assert f.locate(image.copy()).state == 'filled'
    assert f.find.call_count == 0
    empty = image.copy()
    empty.paste(Image.fromarray(f.templates['empty']),ICON[:2])
    assert f.locate(empty).state == 'empty'
    assert f.find.call_count == 0


def test_same_frame_cannot_train_stability():
    f,image = form()
    for _ in range(4): f.locate(image)
    assert f._stable_form[4] == 1
    assert f.find.call_count == 12


def test_near_positions_accumulate_and_non_search_pages_do_not_erase():
    f,image=form()
    for offset in (0,1,2):
        def find(frame,name,*args,**kwargs):
            box=TITLE if name=='title' else ICON
            if name=='empty': return None
            return .99,tuple(v+offset for v in box)
        f.find.side_effect=find
        f.locate(image.copy())
    assert f._stable_form[4]==3
    learned=f._stable_form
    f.find.side_effect=lambda *a,**kw:None
    import pytest
    with pytest.raises(RuntimeError): f.locate(Image.new('RGB',REFERENCE_SIZE))
    assert f._stable_form is learned
    # A successfully recognized displaced layout begins learning anew.
    f.find.side_effect=lambda frame,name,*a,**kw: ((.99,tuple(v+30 for v in (TITLE if name=='title' else ICON))) if name!='empty' else None)
    f.locate(image.copy())
    assert f._stable_form[4]==1


def test_force_scope_and_current_pixel_changes_fall_back():
    for change in ('force','size','positions','pixels'):
        f,image = form()
        for _ in range(3): f.locate(image.copy())
        f.find.reset_mock()
        if change == 'size': image = image.resize((630,1422))
        if change == 'positions': f.positions = SimpleNamespace(box=lambda name:None,save=Mock())
        if change == 'pixels': image.paste((0,0,0),TITLE)
        f.locate(image,force=change=='force')
        assert f.find.call_count == 3


def footer():
    n = HighFriendNavigator.__new__(HighFriendNavigator)
    n.device = SimpleNamespace(device='device-one')
    n.norm = lambda raw: np.asarray(raw)[:,:,::-1].copy()
    n.hit = lambda *a: (300,400)
    n.ocr = Mock(return_value='添加好友')
    raw=Image.new('RGB',(630,1422),(40,40,40))
    d=ImageDraw.Draw(raw)
    d.rectangle((60,1200,260,1259),fill=(20,180,240))
    d.rectangle((330,1200,530,1259),fill=(245,170,80))
    # Distinct high-contrast label texture, separate from geometry.
    for x in range(390,500,12): d.rectangle((x,1215,x+4,1240),fill=(255,255,255))
    return n,raw


def test_footer_reuses_label_after_three_frames_but_not_identity():
    n,raw=footer()
    points=[n.list_entry(raw.copy()) for _ in range(4)]
    assert all(p is not None and p==points[0] for p in points)
    assert n.ocr.call_count == 3
    n.device.device='device-two'
    assert n.list_entry(raw.copy()) is not None
    assert n.ocr.call_count == 4


def test_footer_current_title_loss_invalidates_cache():
    n,raw=footer()
    for _ in range(3): assert n.list_entry(raw.copy()) is not None
    n.hit=lambda *a:None
    assert n.list_entry(raw.copy()) is None
    n.hit=lambda *a:(300,400)
    assert n.list_entry(raw.copy()) is not None
    assert n.ocr.call_count==4


def test_footer_changed_label_does_not_reuse_old_point():
    n,raw=footer()
    for _ in range(3): n.list_entry(raw.copy())
    ImageDraw.Draw(raw).rectangle((380,1210,520,1245),fill=(245,170,80))
    n.ocr.return_value='邀请'
    with patch('friend_search._label_point',return_value=None):
        assert n.list_entry(raw) is None
    assert n.ocr.call_count==4
