from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from high_friend_audit import HighFriendHarvestAudit, friend_identity


def audit(tmp_path):
    runner=SimpleNamespace(data=tmp_path,log=Mock())
    frame=np.zeros((80,80,3),np.uint8)
    result=HighFriendHarvestAudit(runner,'0123456789','测试','作物',frame,[(5,6)],(15,20))
    return result,runner,frame


def test_identity_preserves_leading_zero_and_empty_name():
    assert friend_identity('0123456789') == 'ID 0123456789，名称「」'
    assert '\n' not in friend_identity('0123456789','甲\n乙')


def test_partial_verified_result_saves_two_existing_frames(tmp_path):
    a,r,frame=audit(tmp_path)
    before=frame.copy()
    a.confirm((120,200),(129,200),frame)
    a.finish()
    files=list((tmp_path/'farm_diagnostics').glob('*.jpg'))
    assert len(files)==2
    assert np.array_equal(before,frame)
    logs='\n'.join(c.args[0] for c in r.log.call_args_list)
    assert '0123456789' in logs and '测试' in logs and '累计增加 9 次' in logs
    for f in files: assert str(f.resolve()) in logs


def test_two_verified_batches_aggregate_to_twenty_four_no_partial_images(tmp_path):
    a,r,frame=audit(tmp_path)
    a.confirm((120,200),(129,200),frame)
    a.confirm((129,200),(144,200),frame)
    a.finish()
    assert not (tmp_path/'farm_diagnostics').exists()
    assert '2 批' in r.log.call_args.args[0]
    assert '累计增加 24 次' in r.log.call_args.args[0]


def test_quota_limited_partial_is_not_called_detector_failure(tmp_path):
    a,r,frame=audit(tmp_path)
    a.confirm((193,200),(200,200),frame)
    a.finish()
    assert len(list((tmp_path/'farm_diagnostics').glob('*.jpg')))==2
    assert '已到游戏额度上限' in r.log.call_args.args[0]


def test_no_confirmed_batch_does_not_fabricate_count_or_dump_images(tmp_path):
    a,r,frame=audit(tmp_path)
    a.finish()
    r.log.assert_not_called()
    assert not (tmp_path/'farm_diagnostics').exists()


@pytest.mark.parametrize('before,after',[((5,200),(4,200)),((5,200),(6,201)),((5,200),(201,200))])
def test_invalid_quota_is_not_audit_evidence(tmp_path,before,after):
    a,r,frame=audit(tmp_path)
    a.confirm(before,after,frame)
    a.finish()
    r.log.assert_not_called()


def test_image_save_error_does_not_stop_collection(tmp_path,monkeypatch):
    import high_friend_audit
    a,r,frame=audit(tmp_path)
    a.confirm((10,200),(11,200),frame)
    monkeypatch.setattr(high_friend_audit,'save_diagnostic',Mock(side_effect=OSError('disk full')))
    a.finish()
    assert '保存失败' in r.log.call_args.args[0]


def test_full_scissors_without_crop_writes_one_local_diagnostic_per_game_day(tmp_path):
    from high_friend_audit import report_unconfirmed_full_garden
    _, runner, frame = audit(tmp_path)
    markers = [(i,10) for i in range(24)]
    report_unconfirmed_full_garden(runner,'0123456789','测试','作物',frame,markers[:-1],
                                   (4,6),{},'2026-12-11')
    assert not (tmp_path/'farm_diagnostics').exists()
    report_unconfirmed_full_garden(runner,'0123456789','测试','作物',frame,markers,
                                   (4,6),{'样本分数低':21,'相邻剪刀气泡遮挡':3},'2026-12-11')
    photos = list((tmp_path/'farm_diagnostics').glob('*.jpg'))
    assert len(photos)==1
    assert str(photos[0].resolve()) in runner.log.call_args.args[0]
    assert '未发送采集' in runner.log.call_args.args[0]
    assert '样本分数低 21 处' in runner.log.call_args.args[0]
    report_unconfirmed_full_garden(runner,'0123456789','测试','作物',frame,markers,
                                   (4,6),{},'2026-12-11')
    assert len(list((tmp_path/'farm_diagnostics').glob('*.jpg')))==1
    assert '今日同条件首图' in runner.log.call_args.args[0]
    report_unconfirmed_full_garden(runner,'0123456789','测试','作物',frame,markers,
                                   (4,6),{},'2026-12-12')
    assert len(list((tmp_path/'farm_diagnostics').glob('*.jpg')))==2
