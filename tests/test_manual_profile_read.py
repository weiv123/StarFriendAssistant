from unittest.mock import patch
import pytest
from PIL import Image
import friend_profile_regions as m
from friend_profile_ocr import ProfilePage

PAGE = ProfilePage((400,500,800,550),(600,960,820,990),
                   label_box=(370,960,500,990))

def row(text, x=540, y=900, w=180, h=35, conf=95):
    return f"5\t1\t1\t1\t1\t1\t{x}\t{y}\t{w}\t{h}\t{conf}\t{text}"

@pytest.mark.parametrize("scale",[.5,1,1.5])
def test_name_relative_geometry(scale):
    im=Image.new("RGB",(round(1260*scale),round(2844*scale)))
    page=ProfilePage(*(tuple(round(v*scale) for v in box)
                       for box in (PAGE.title_box,PAGE.id_box)),
                     label_box=tuple(round(v*scale) for v in PAGE.label_box))
    tsv=row("小伙伴",*(round(v*scale) for v in (540,900,180,35)))
    def ocr(image,**kw):
        return tsv if kw.get("tsv") else "小伙伴"
    assert m._manual_name(im,page,ocr)=="小伙伴"

@pytest.mark.parametrize("tsv,text",[
    (row("小伙伴",conf=50),"小伙伴"),
    (row("小伙伴")+"\n"+row("另一个",y=855),"小伙伴"),
    (row("小伙伴"),"读错了"),
    (row("个人资料"),"个人资料"),
    (row("123456"),"123456"),
    (row("小伙伴",x=10),"小伙伴"),
])
def test_ambiguous_or_low_confidence_name_blank(tsv,text):
    im=Image.new("RGB",(1260,2844))
    assert m._manual_name(im,PAGE,lambda image,**kw:tsv if kw.get("tsv") else text)==""

@pytest.mark.parametrize("names,expected",[(["甲","甲"],"甲"),(["甲","乙"],""),(["",""],"")])
def test_manual_optional_name_never_loses_id(tmp_path,names,expected):
    a,b=Image.new("RGB",(1260,2844)),Image.new("RGB",(1260,2844))
    with patch.object(m,"read_profile_regions",return_value=m.ProfileRead("0123456789")), \
         patch.object(m,"profile_page",return_value=PAGE), \
         patch.object(m,"_manual_name",side_effect=names):
        got=m.read_manual_profile(a,b,None,data=tmp_path,fingerprint="a"*64)
    assert got.account=="0123456789"
    assert got.name==expected

def test_calibrated_name_no_extra_ocr(tmp_path):
    saved=m.ProfileRead("0123456789","原名","calibrated")
    with patch.object(m,"read_profile_regions",return_value=saved), \
         patch.object(m,"profile_page") as page:
        assert m.read_manual_profile(None,None,None,data=tmp_path,fingerprint="a"*64)==saved
    page.assert_not_called()

def test_invalid_id_does_not_read_name(tmp_path):
    with patch.object(m,"read_profile_regions",return_value=m.ProfileRead()), \
         patch.object(m,"profile_page") as page:
        assert not m.read_manual_profile(None,None,None,data=tmp_path,fingerprint="a"*64).account
    page.assert_not_called()

def test_same_frame_rejected(tmp_path):
    im=Image.new("RGB",(1260,2844))
    assert not m.read_manual_profile(im,im,None,data=tmp_path,fingerprint="a"*64).account

def test_manual_reuses_full_screen_ocr_without_sharing_between_frames(tmp_path):
    a=Image.new('RGB',(1260,2844)); b=a.copy()
    seen=[]
    def ocr(im, **kwargs):
        if kwargs.get('tsv'):
            seen.append(id(im))
            return '\n'.join((row('个人资料',400,500,400,50),
                               row('星空专属ID:',370,960,130,30),
                               row('0123456789',600,960,220,30),
                               row('好友名称')))
        return '0123456789' if kwargs['language']=='eng' else '好友名称'
    got=m.read_manual_profile(a,b,ocr,data=tmp_path,fingerprint='a'*64)
    assert got.account=='0123456789'
    assert got.name=='好友名称'
    assert seen==[id(a),id(b)]


@pytest.mark.parametrize('tail, local, accepted',[
    ('0123456789','0123456789','0123456789'),
    ('0123456789','0123456788',None),
    ('O123456789','0123456789',None),
    ('01234567890','0123456789',None),
])
def test_manual_label_alias_does_not_change_id_digits_or_automatic_read(tmp_path,tail,local,accepted):
    a=Image.new('RGB',(1260,2844)); b=a.copy()
    def ocr(im, **kwargs):
        if kwargs.get('tsv'):
            return '\n'.join((row('个人资料',400,500,400,50),
                               row('星空专属|D:',370,960,130,30),
                               row(tail,600,960,220,30)))
        return local
    assert m.read_profile_id(a,b,ocr) is None
    assert m.read_manual_profile(a,b,ocr,data=tmp_path,fingerprint='a'*64).account==accepted
