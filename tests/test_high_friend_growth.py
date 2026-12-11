import numpy as np
from PIL import Image
import pytest

from crops import friend_crop_sample_path
from high_friend_growth import growth_path, load_growth_sample, passive_stage, save_growth_sample
from high_friend_visits import HighFriendVisits, growth_priority_minutes, set_growth_priority_minutes


CROP = '彩色向日葵'
OTHER = '黄色向日葵'
ACCOUNT = '0123456789'
NOW = 1800000000.
DEVICE = 'a' * 64


def plants():
    rng = np.random.default_rng(28)
    growing, ripe = rng.integers(0, 256, (2, 24, 28, 3), dtype=np.uint8)
    return growing, ripe


def test_stage_sample_is_separate_and_bound_to_crop(tmp_path):
    growing, _ = plants()
    save_growth_sample(tmp_path, CROP, Image.fromarray(growing[:, :, ::-1]))
    assert growth_path(tmp_path, CROP).is_file()
    assert not friend_crop_sample_path(tmp_path, CROP).exists()
    assert np.array_equal(load_growth_sample(tmp_path, CROP), growing)
    assert load_growth_sample(tmp_path, OTHER) is None
    with pytest.raises(ValueError):
        save_growth_sample(tmp_path, CROP, Image.new('RGB', (24, 24)))


def test_stage_needs_two_distinct_hits_and_rejects_conflict():
    growing, ripe = plants()
    frame = np.zeros((160, 220, 3), dtype=np.uint8)
    region = (0, 0, 220, 160)
    frame[15:39, 40:68] = growing
    assert passive_stage(frame, region, CROP, {OTHER: ripe}, growing) == (None, 'unknown')
    frame[75:99, 100:128] = growing
    assert passive_stage(frame, region, CROP, {OTHER: ripe}, growing) == (CROP, 'growing')
    frame[75:99, 150:178] = ripe
    assert passive_stage(frame, region, CROP, {OTHER: ripe}, growing) == (None, 'unknown')
    frame[75:99, 100:128] = ripe
    assert passive_stage(frame, region, CROP, {OTHER: ripe}, None) == (OTHER, 'mature')


def test_growth_wait_persists_and_priority_is_due_only(tmp_path):
    assert growth_priority_minutes(tmp_path, CROP) == 0
    assert set_growth_priority_minutes(tmp_path, CROP, 15)
    assert growth_priority_minutes(tmp_path, CROP) == 15
    assert growth_priority_minutes(tmp_path, OTHER) == 0
    h = HighFriendVisits(tmp_path, DEVICE)
    assert h.record_visit(ACCOUNT, requested_crop=CROP, observed_crop=CROP, scissors_known=True,
                          crop_match='target', growth_stage='growing', growth_minutes=15, now=NOW)
    h = HighFriendVisits(tmp_path, DEVICE)
    delay = h.peek_next_visit(ACCOUNT, CROP, now=NOW + 100)
    assert delay.source == 'growth_observation' and delay.until == NOW + 900
    assert h.priority_rank(ACCOUNT, CROP, now=NOW + 100) == 1
    assert h.peek_next_visit(ACCOUNT, CROP, now=NOW + 900) is None
    assert h.priority_rank(ACCOUNT, CROP, now=NOW + 900) == 0
    assert h.priority_rank(ACCOUNT, OTHER, now=NOW + 900) == 1
    assert HighFriendVisits(tmp_path, 'b' * 64).observation(ACCOUNT) is None


def test_roster_snapshot_reads_one_coherent_record(tmp_path, monkeypatch):
    h = HighFriendVisits(tmp_path, DEVICE)
    reads = []
    original = h._read
    monkeypatch.setattr(h, '_read', lambda account: (reads.append(account), original(account))[1])
    assert h.record_visit(ACCOUNT, requested_crop=CROP, observed_crop=CROP,
                          scissors_known=True, crop_match='target', growth_stage='growing',
                          growth_minutes=15, now=NOW)
    record, delay, rank = h.roster_snapshot(ACCOUNT, CROP, now=NOW + 1)
    assert reads == [ACCOUNT]
    assert record['growth_stage'] == 'growing' and delay.until == NOW + 900 and rank == 1


@pytest.mark.parametrize('change', [
    {'visible_scissors': 1}, {'scissors_known': False}, {'growth_stage': 'mature'},
    {'growth_stage': 'seedling'}, {'crop_match': 'unknown'}, {'observed_crop': OTHER},
])
def test_no_delay_without_confirmed_target_growth_and_no_visible_scissors(tmp_path, change):
    h = HighFriendVisits(tmp_path, DEVICE)
    values = dict(requested_crop=CROP, observed_crop=CROP, scissors_known=True, growth_stage='growing',
                  crop_match='target', growth_minutes=15, now=NOW)
    values.update(change)
    assert h.record_visit(ACCOUNT, **values)
    assert h.peek_next_visit(ACCOUNT, CROP, now=NOW+1) is None
