import json
from unittest.mock import patch

import pytest

from high_friend_visits import (HighFriendVisits, estimated_cycle_seconds,
                               configured_cooldown_minutes, set_cooldown_minutes)

FP = 'a' * 64
ACCOUNT = '0123456789'
CROP = '草莓毛绒绒'
NOW = 1800000000.0


def record(store, **changes):
    args = dict(requested_crop=CROP, observed_crop=CROP, visible_scissors=24,
                confirmed_collected=24, remaining_scissors=0, outcome='collected', now=NOW)
    args.update(changes)
    return store.record_visit(ACCOUNT, '测试好友', **args)


def arm(store, **changes):
    args = dict(fresh_same_friend=True, now=NOW)
    args.update(changes)
    return store.defer_after_full_collection(ACCOUNT, CROP, **args)


def test_exact_duration_only_or_explicit_policy():
    assert estimated_cycle_seconds(CROP) == 14400
    assert estimated_cycle_seconds('芋泥毛绒绒') is None
    assert estimated_cycle_seconds('芋泥毛绒绒', 240) == 14400
    assert estimated_cycle_seconds(CROP, 0) is None
    for value in (False, -1, float('nan'), float('inf'), '240', 10081):
        assert estimated_cycle_seconds(CROP, value) is None


def test_persists_across_restart_and_midnight(tmp_path):
    store = HighFriendVisits(tmp_path, FP)
    assert record(store)
    assert arm(store)
    restarted = HighFriendVisits(tmp_path, FP.upper())
    delay = restarted.next_visit(ACCOUNT, CROP, now=NOW+3600)
    assert delay.until == NOW+14400
    assert delay.remaining_seconds == 10800
    assert delay.source == 'estimated_cycle'
    assert delay.cycle_seconds == 14400
    assert restarted.observation(ACCOUNT)['name'] == '测试好友'
    assert restarted.next_visit(ACCOUNT, CROP, now=NOW+14400) is None
    assert restarted.observation(ACCOUNT)['next_visit_at'] is None


@pytest.mark.parametrize('changes',[
    {'confirmed_collected':9}, {'confirmed_collected':0}, {'remaining_scissors':1},
    {'remaining_scissors':None}, {'observed_crop':None}, {'observed_crop':'黄色向日葵'},
    {'outcome':'pending'}, {'outcome':'no_scissors'}, {'outcome':'quota_full'},
])
def test_partial_unknown_and_pending_never_skip(tmp_path, changes):
    store=HighFriendVisits(tmp_path,FP)
    assert record(store,**changes)
    assert not arm(store)
    assert store.next_visit(ACCOUNT,CROP,now=NOW+1) is None


@pytest.mark.parametrize('changes',[
    {'fresh_same_friend':False}, {'pending':True}, {'expected_count':9},
    {'configured_minutes':0}, {'now':NOW+31}, {'now':NOW-1},
])
def test_delay_requires_fresh_full_receipt(tmp_path,changes):
    store=HighFriendVisits(tmp_path,FP)
    assert record(store)
    assert not arm(store,**changes)


def test_device_account_and_crop_scope(tmp_path):
    store=HighFriendVisits(tmp_path,FP)
    assert record(store) and arm(store)
    assert HighFriendVisits(tmp_path,'b'*64).next_visit(ACCOUNT,CROP,now=NOW+1) is None
    assert HighFriendVisits(tmp_path,'unknown').next_visit(ACCOUNT,CROP,now=NOW+1) is None
    assert store.next_visit('1234567890',CROP,now=NOW+1) is None
    assert store.next_visit(ACCOUNT,'芋泥毛绒绒',now=NOW+1) is None
    assert store.next_visit(ACCOUNT,CROP,now=NOW+2) is None


def test_new_observation_invalidates_old_delay(tmp_path):
    store=HighFriendVisits(tmp_path,FP)
    assert record(store) and arm(store)
    assert record(store,confirmed_collected=0,outcome='no_scissors',now=NOW+10)
    assert store.next_visit(ACCOUNT,CROP,now=NOW+11) is None


def test_unknown_named_crop_needs_explicit_minutes(tmp_path):
    store=HighFriendVisits(tmp_path,FP)
    assert record(store,requested_crop='芋泥毛绒绒',observed_crop='芋泥毛绒绒')
    assert not store.defer_after_full_collection(ACCOUNT,'芋泥毛绒绒',fresh_same_friend=True,now=NOW)
    assert store.defer_after_full_collection(ACCOUNT,'芋泥毛绒绒',fresh_same_friend=True,
                                           configured_minutes=240,now=NOW)
    assert store.observation(ACCOUNT)['estimate_basis']=='configured'


def test_rollback_after_restart_invalidates_not_extends(tmp_path):
    store=HighFriendVisits(tmp_path,FP)
    assert record(store) and arm(store)
    assert store.next_visit(ACCOUNT,CROP,now=NOW+100)
    restarted=HighFriendVisits(tmp_path,FP)
    assert restarted.next_visit(ACCOUNT,CROP,now=NOW+50) is None
    assert restarted.next_visit(ACCOUNT,CROP,now=NOW+110) is None


def test_corrupt_or_unwritable_state_does_not_block(tmp_path):
    store=HighFriendVisits(tmp_path,FP)
    assert record(store) and arm(store)
    with patch('high_friend_visits.os.replace',side_effect=OSError('denied')):
        assert store.next_visit(ACCOUNT,CROP,now=NOW+1) is None
        assert not record(store,now=NOW+2)
    path=store._path(ACCOUNT)
    path.write_text('{broken',encoding='utf-8')
    assert store.next_visit(ACCOUNT,CROP,now=NOW+3) is None
    assert record(store,now=NOW+4)


@pytest.mark.parametrize('bad', ['unknown','a'*63,None,'../../foo'])
def test_unverified_identity_never_shares_state(tmp_path,bad):
    store=HighFriendVisits(tmp_path,bad)
    assert not record(store)
    assert not arm(store)
    assert store.observation(ACCOUNT) is None


def test_invalid_record_arguments_fail_open(tmp_path):
    store=HighFriendVisits(tmp_path,FP)
    for changes in ({'confirmed_collected':True},{'now':float('nan')},
                    {'visible_scissors':-1},{'remaining_scissors':False}):
        assert not record(store,**changes)
    assert not store.record_visit('../escape',requested_crop=CROP,now=NOW)


def test_tampered_or_foreign_delay_not_used(tmp_path):
    store=HighFriendVisits(tmp_path,FP)
    assert record(store) and arm(store)
    path=store._path(ACCOUNT)
    value=json.loads(path.read_text())
    value['next_visit_at']=NOW+9999999
    path.write_text(json.dumps(value),encoding='utf-8')
    assert store.next_visit(ACCOUNT,CROP,now=NOW+1) is None


def test_crop_policy_persists_and_does_not_affect_other_crops(tmp_path):
    assert configured_cooldown_minutes(tmp_path,CROP) is None
    assert set_cooldown_minutes(tmp_path,CROP,180)
    assert set_cooldown_minutes(tmp_path,'芋泥毛绒绒',240)
    assert configured_cooldown_minutes(tmp_path,CROP)==180
    assert configured_cooldown_minutes(tmp_path,'芋泥毛绒绒')==240
    assert configured_cooldown_minutes(tmp_path,'未知作物') is None
    assert set_cooldown_minutes(tmp_path,CROP,0)
    assert configured_cooldown_minutes(tmp_path,CROP)==0
    assert set_cooldown_minutes(tmp_path,CROP,None)
    assert configured_cooldown_minutes(tmp_path,CROP) is None
    assert configured_cooldown_minutes(tmp_path,'芋泥毛绒绒')==240


def test_policy_exact_case_no_partial_name_matching(tmp_path):
    assert set_cooldown_minutes(tmp_path,'TestCrop',240)
    assert configured_cooldown_minutes(tmp_path,'testcrop') is None
    assert configured_cooldown_minutes(tmp_path,'Test') is None


@pytest.mark.parametrize('minutes',[True,False,-1,10081,1.5,'240',float('nan')])
def test_invalid_policy_not_written(tmp_path,minutes):
    assert not set_cooldown_minutes(tmp_path,CROP,minutes)
    assert configured_cooldown_minutes(tmp_path,CROP) is None


def test_corrupt_policy_disables_estimates_and_preserves_file(tmp_path):
    assert set_cooldown_minutes(tmp_path,CROP,240)
    path=tmp_path/'high_friends'/'revisit_policy.json'
    for broken in ('{bad',json.dumps({'version':1,'crops':{CROP:True}}),
                   json.dumps({'version':2,'crops':{CROP:240}})):
        path.write_text(broken,encoding='utf-8')
        assert configured_cooldown_minutes(tmp_path,CROP)==0
        assert not set_cooldown_minutes(tmp_path,CROP,240)
        assert path.read_text(encoding='utf-8')==broken


def test_policy_write_failure_keeps_previous(tmp_path):
    assert set_cooldown_minutes(tmp_path,CROP,240)
    with patch('high_friend_visits.os.replace',side_effect=OSError('denied')):
        assert not set_cooldown_minutes(tmp_path,CROP,180)
    assert configured_cooldown_minutes(tmp_path,CROP)==240
