import json
from unittest.mock import Mock

import pytest
from PIL import Image
import friend_profile_regions as regions
from friend_profile_ocr import ProfilePage


FP='a'*64
SIZE=(1260,2844)
PAGE=ProfilePage((450,500,810,560),(350,960,560,1000),label_box=(350,960,560,1000))
ID=(580,956,860,1004)
NAME=(430,850,850,906)


def setup(tmp_path,monkeypatch,name=True):
    monkeypatch.setattr(regions,'profile_page',lambda image,ocr:PAGE)
    store=regions.ProfileRegions(tmp_path)
    image=Image.new('RGB',SIZE,'gray')
    store.save(FP,image,Mock(),ID,NAME if name else None)
    return store,image


def test_local_geometry_only_storage_and_device_size_isolation(tmp_path,monkeypatch):
    store,image=setup(tmp_path,monkeypatch)
    record=store.load(FP,SIZE)
    assert record['size']==list(SIZE)
    content=next((tmp_path/'profile_regions').glob('*.json')).read_text()
    assert FP not in content and 'account' not in content and 'screenshot' not in content
    assert store.load('b'*64,SIZE) is None
    assert store.load(FP,(2844,1260)) is None
    assert store.load('10.1.2.3:123',SIZE) is None
    assert store.clear(FP,SIZE)
    assert not store.clear(FP,SIZE)


def test_save_requires_positive_page_and_verified_fingerprint(tmp_path,monkeypatch):
    store=regions.ProfileRegions(tmp_path)
    image=Image.new('RGB',SIZE)
    with pytest.raises(ValueError): store.save('short',image,Mock(),ID)
    monkeypatch.setattr(regions,'profile_page',lambda image,ocr:None)
    with pytest.raises(ValueError): store.save(FP,image,Mock(),ID)


@pytest.mark.parametrize('box',[(20,200,320,250),(300,960,800,1000),
                               (700,1300,900,1350),(-1,960,800,1000),
                               (580,956,float('nan'),1004)])
def test_reject_id_outside_label_line(tmp_path,monkeypatch,box):
    monkeypatch.setattr(regions,'profile_page',lambda image,ocr:PAGE)
    with pytest.raises(ValueError):
        regions.ProfileRegions(tmp_path).save(FP,Image.new('RGB',SIZE),Mock(),box)


def test_reject_name_overlapping_id(tmp_path,monkeypatch):
    monkeypatch.setattr(regions,'profile_page',lambda image,ocr:PAGE)
    with pytest.raises(ValueError):
        regions.ProfileRegions(tmp_path).save(FP,Image.new('RGB',SIZE),Mock(),ID,ID)


def test_two_calibrated_frames_keep_zero_and_name(tmp_path,monkeypatch):
    store,image=setup(tmp_path,monkeypatch)
    recognize=Mock(side_effect=['0012345678','0012345678','小马','小马'])
    fallback=Mock()
    result=regions.read_profile_regions(image,image.copy(),recognize,data=tmp_path,fingerprint=FP,fallback=fallback)
    assert (result.account,result.name,result.source)==('0012345678','小马','calibrated')
    fallback.assert_not_called()
    assert recognize.call_count==4


def test_optional_name_mismatch_is_empty_not_failed_id(tmp_path,monkeypatch):
    _,image=setup(tmp_path,monkeypatch)
    result=regions.read_profile_regions(image,image.copy(),Mock(side_effect=['0012345678','0012345678','小马','小鸟']),
                                       data=tmp_path,fingerprint=FP)
    assert result.account=='0012345678' and result.name==''


def test_name_ocr_io_failure_keeps_verified_account(tmp_path,monkeypatch):
    _,image=setup(tmp_path,monkeypatch)
    fallback=Mock()
    result=regions.read_profile_regions(image,image.copy(),
                                       Mock(side_effect=['0012345678','0012345678',OSError('OCR unavailable')]),
                                       data=tmp_path,fingerprint=FP,fallback=fallback)
    assert result.account=='0012345678' and result.name==''
    fallback.assert_not_called()


def test_fallback_failure_is_not_retried(tmp_path,monkeypatch):
    _,image=setup(tmp_path,monkeypatch,name=False)
    monkeypatch.setattr(regions,'profile_page',lambda *a:None)
    fallback=Mock(side_effect=ValueError('automatic OCR failure'))
    with pytest.raises(ValueError):
        regions.read_profile_regions(image,image.copy(),Mock(),data=tmp_path,fingerprint=FP,fallback=fallback)
    fallback.assert_called_once()


def test_preemption_is_not_swallowed_as_optional_name_failure(tmp_path,monkeypatch):
    _,image=setup(tmp_path,monkeypatch)
    from friend_search import HighFriendInterrupted
    fallback=Mock()
    with pytest.raises(HighFriendInterrupted):
        regions.read_profile_regions(image,image.copy(),
                                     Mock(side_effect=['0012345678','0012345678',HighFriendInterrupted('stop')]),
                                     data=tmp_path,fingerprint=FP,fallback=fallback)
    fallback.assert_not_called()


@pytest.mark.parametrize('value',['00123 45678','OO12345678','00123456789','001234567'])
def test_bad_digits_fall_back_without_manufacturing_id(tmp_path,monkeypatch,value):
    _,image=setup(tmp_path,monkeypatch,name=False)
    fallback=Mock(return_value=None)
    result=regions.read_profile_regions(image,image.copy(),Mock(return_value=value),data=tmp_path,fingerprint=FP,fallback=fallback)
    assert result.account is None and result.source=='automatic'
    fallback.assert_called_once()


def test_disagreement_falls_back(tmp_path,monkeypatch):
    _,image=setup(tmp_path,monkeypatch,name=False)
    fallback=Mock(return_value=None)
    result=regions.read_profile_regions(image,image.copy(),Mock(side_effect=['0012345678','9912345678']),
                                       data=tmp_path,fingerprint=FP,fallback=fallback)
    assert result.account is None
    fallback.assert_called_once()


def test_small_modal_translation_maps_both_boxes(tmp_path,monkeypatch):
    store,image=setup(tmp_path,monkeypatch,name=False)
    def move(box): return tuple(v+(8 if i%2==0 else 5) for i,v in enumerate(box))
    shifted=ProfilePage(move(PAGE.title_box),move(PAGE.id_box),label_box=move(PAGE.label_box))
    assert regions._mapped(store.load(FP,SIZE),shifted,SIZE)[0]==move(ID)
    monkeypatch.setattr(regions,'profile_page',lambda image,ocr:shifted)
    result=regions.read_profile_regions(image,image.copy(),Mock(return_value='0012345678'),
                                       data=tmp_path,fingerprint=FP,fallback=Mock())
    assert result.source=='calibrated'


def test_changed_layout_or_wrong_phone_uses_automatic(tmp_path,monkeypatch):
    _,image=setup(tmp_path,monkeypatch)
    wrong=ProfilePage((450,300,810,360),PAGE.id_box,label_box=PAGE.label_box)
    monkeypatch.setattr(regions,'profile_page',lambda image,ocr:wrong)
    fallback=Mock(return_value='0012345678')
    result=regions.read_profile_regions(image,image.copy(),Mock(),data=tmp_path,fingerprint=FP,fallback=fallback)
    assert result.source=='automatic'
    assert result.account=='0012345678'


def test_same_object_size_change_never_calls_ocr(tmp_path,monkeypatch):
    _,image=setup(tmp_path,monkeypatch)
    recognize,fallback=Mock(),Mock()
    for fresh in (image,Image.new('RGB',(1316,2832))):
        result=regions.read_profile_regions(image,fresh,recognize,data=tmp_path,fingerprint=FP,fallback=fallback)
        assert result.account is None
    recognize.assert_not_called()
    fallback.assert_not_called()


def test_changed_portrait_abstains(tmp_path,monkeypatch):
    _,image=setup(tmp_path,monkeypatch,name=False)
    fresh=image.copy()
    fresh.paste('white',(500,600,760,940))
    fallback=Mock(return_value=None)
    result=regions.read_profile_regions(image,fresh,Mock(),data=tmp_path,fingerprint=FP,fallback=fallback)
    assert result.account is None
    fallback.assert_called_once()


def test_corrupt_record_is_not_used(tmp_path,monkeypatch):
    store,image=setup(tmp_path,monkeypatch)
    # Corrupt metadata is treated as a cache miss, never as click authority.
    path=next((tmp_path/'profile_regions').glob('*.json'))
    record=json.loads(path.read_text())
    record['anchors']['gap']=0
    path.write_text(json.dumps(record))
    fallback=Mock(return_value=None)
    result=regions.read_profile_regions(image,image.copy(),Mock(),data=tmp_path,fingerprint=FP,fallback=fallback)
    assert result.account is None
    fallback.assert_called_once()
