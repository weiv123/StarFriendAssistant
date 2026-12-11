import base64
import io
import os
import shutil
import subprocess
import threading
import time
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from crops import CUSTOM_FRIEND_CROP
from farm import FarmStopped
from friend_harvest import (
    FriendHarvester, FriendHarvestNeedsReview, SIZE, game_quota_images, parse_game_quota,
)


@pytest.mark.parametrize('text, expected', [
    ('193/200\n', (193, 200)), ('0/275', (0, 275)), (' 200 / 200 ', (200, 200)),
    ('201/200', None), ('0/0', None), ('193200', None), ('?93/200', None),
    ('193/200 0/200', None), (None, None),
])
def test_strict_game_quota(text, expected):
    assert parse_game_quota(text) == expected


def harvester(tmp_path, before=(193, 200), after=(200, 200)):
    original, overlay, result = object(), object(), object()
    r = SimpleNamespace(data=tmp_path, stop=threading.Event(), friend_interval_ms=50,
                        live_setting=lambda _, default: default,
                        click_batch_on_device=Mock(), log=Mock(), wait=Mock())
    f = object.__new__(FriendHarvester)
    f.runner = r
    f.open_scissors = Mock(return_value=overlay)
    f.frame = Mock(return_value=result)
    f.match = lambda frame, name: (
        ((1., (291, 1220)) if frame is overlay else (0., (0, 0)))
        if name == 'large_scissors' else (1., (550, 1050)))
    f.read_game_quota = Mock(side_effect=lambda frame, **_: before if frame is original else after)
    f.confirm_friend_identity = Mock(side_effect=lambda _, frame, **__: frame)
    markers = [(i * 20, 850) for i in range(24)]
    f.markers = Mock(return_value=markers)
    return f, original, result, markers


def test_193_of_200_caps_a_24_scissors_garden_at_seven(tmp_path):
    f, start, result, markers = harvester(tmp_path)
    (tmp_path / 'friend_daily_limit.json').write_text('not a quota source')
    assert f.harvest_game_budget(start, markers, time.monotonic()+90, None) == (result, True)
    f.runner.click_batch_on_device.assert_called_once_with((291, 1220), 7, interval_ms=50, reference=SIZE)
    f.read_game_quota.assert_any_call(start)
    f.read_game_quota.assert_any_call(result)
    f.frame.assert_called_once()
    f.markers.assert_not_called()
    assert (tmp_path / 'friend_daily_limit.json').read_text() == 'not a quota source'


def test_no_open_at_game_limit_even_if_local_file_is_missing(tmp_path):
    f, start, _, markers = harvester(tmp_path, before=(200, 200))
    assert f.harvest_game_budget(start, markers, time.monotonic()+90, None) == (start, True)
    f.open_scissors.assert_not_called()
    f.runner.click_batch_on_device.assert_not_called()


def test_full_first_garden_stops_round_without_looking_for_requested_crop(tmp_path):
    f, start, _, _ = harvester(tmp_path, before=(200, 200))
    f.runner.live_setting = lambda field, default: CUSTOM_FRIEND_CROP if field == 'friend_crop' else default
    f.crop_samples = Mock(return_value={CUSTOM_FRIEND_CROP: object()})
    f.refresh_for_target = Mock(return_value=start)
    f.next_friend = Mock()
    f.ensure_home = Mock()
    assert f.run(time.monotonic()+90) is True
    f.read_game_quota.assert_called_once_with(start)
    f.markers.assert_not_called()
    f.next_friend.assert_not_called()
    f.ensure_home.assert_called_once()


def test_no_touches_if_both_reads_are_unclear(tmp_path):
    f, start, _, markers = harvester(tmp_path, before=None, after=None)
    with pytest.raises(FriendHarvestNeedsReview, match='未发送采集'):
        f.harvest_game_budget(start, markers, time.monotonic()+90, None)
    f.open_scissors.assert_not_called()
    f.runner.click_batch_on_device.assert_not_called()


@pytest.mark.parametrize('after', [(193, 200), (3, 250), None])
def test_uncertain_batch_is_never_resent(tmp_path, after):
    f, start, _, markers = harvester(tmp_path, after=after)
    with pytest.raises(FriendHarvestNeedsReview, match='不会补点'):
        f.harvest_game_budget(start, markers, time.monotonic()+90, None)
    f.runner.click_batch_on_device.assert_called_once()


def test_high_friend_stable_overflow_keeps_batch_pending_and_never_resends(tmp_path):
    from friend_harvest import HighFriendReceiptOverflow
    f, start, _, markers = harvester(tmp_path,before=(116,200),after=(120,200))
    f._high_receipt=Mock()
    with pytest.raises(HighFriendReceiptOverflow) as problem:
        f.harvest_game_budget(start,markers[:1],time.monotonic()+90,None)
    assert problem.value.quota==(120,200)
    f._high_receipt.begin.assert_called_once()
    f._high_receipt.confirm.assert_not_called()
    f.runner.click_batch_on_device.assert_called_once()


def test_unreadable_post_batch_frame_rechecks_then_continues_to_next_friend(tmp_path):
    f, start, result, markers = harvester(tmp_path, before=(72, 200))
    fresh = object()
    f.runner.live_setting = lambda field, default: CUSTOM_FRIEND_CROP if field == 'friend_crop' else default
    f.crop_samples = Mock(return_value={CUSTOM_FRIEND_CROP: object()})
    f.refresh_for_target = Mock(return_value=start)
    f.target_crop_markers = Mock(return_value=([markers[0]], False))
    f.last_capture_timing = ''
    f.switch_capture_ms = 0.
    f.read_game_quota.side_effect = [(72, 200), None, (96, 200)]
    f.frame.side_effect = [result, fresh]
    f.next_friend = Mock(return_value=None)
    f.go_home = Mock()
    assert f.run(time.monotonic()+90) is False
    assert f.frame.call_count == 2
    assert callable(f.frame.call_args.kwargs['timeout_for'])
    f.next_friend.assert_called_once_with(fresh)
    f.runner.click_batch_on_device.assert_called_once()


def test_read_only_receipt_can_use_time_reserved_from_new_batches(tmp_path):
    f, start, result, markers = harvester(tmp_path, before=(72, 200))
    clock = [0.]
    f.runner.click_batch_on_device.side_effect = lambda *a, **k: clock.__setitem__(0, 35.)
    f.read_game_quota.side_effect = [(72, 200), None, (96, 200)]
    with patch('friend_harvest.time.monotonic', side_effect=lambda: clock[0]):
        assert f.harvest_game_budget(start, markers, 50, None) == (result, False)
    assert f.frame.call_count == 2
    f.runner.click_batch_on_device.assert_called_once()


def test_post_batch_priority_request_saves_actual_failed_frame_and_stops(tmp_path):
    f, start, _, markers = harvester(tmp_path, before=(72, 200))
    result = np.full((60, 40, 3), 96, dtype=np.uint8)
    f.frame.return_value = result
    f.read_game_quota.side_effect = [(72, 200), None]
    request = threading.Event()
    f.runner.click_batch_on_device.side_effect = lambda *a, **k: request.set()
    with pytest.raises(FriendHarvestNeedsReview, match='收到手动清点订单请求.*不会补点'):
        f.harvest_game_budget(start, markers, time.monotonic()+90,
                              lambda: '收到手动清点订单请求' if request.is_set() else None)
    f.frame.assert_called_once()
    f.runner.wait.assert_not_called()
    f.runner.click_batch_on_device.assert_called_once()
    assert len(list((tmp_path / 'farm_diagnostics').glob('*friend_quota_receipt*.jpg'))) == 1


def test_receipt_keeps_cleanup_headroom_near_business_deadline(tmp_path):
    f, start, _, markers = harvester(tmp_path, before=(72, 200))
    clock = [0.]
    f.runner.click_batch_on_device.side_effect = lambda *a, **k: clock.__setitem__(0, 45.)
    f.read_game_quota.side_effect = [(72, 200), None]
    with patch('friend_harvest.time.monotonic', side_effect=lambda: clock[0]):
        with pytest.raises(FriendHarvestNeedsReview, match='临近种植或订单截止'):
            f.harvest_game_budget(start, markers, 50, None)
    f.frame.assert_called_once()
    f.runner.wait.assert_not_called()
    f.runner.click_batch_on_device.assert_called_once()


def test_receipt_reads_only_when_same_friend_is_verified(tmp_path):
    f, start, result, markers = harvester(tmp_path, before=(72, 200))
    obscured, fresh = object(), object()
    f.frame.side_effect = [result, obscured, fresh]
    f.confirm_friend_identity.side_effect = [result, FarmStopped('好友不匹配'), fresh]
    f.read_game_quota.side_effect = [(72, 200), None, (96, 200)]
    assert f.harvest_game_budget(start, markers, time.monotonic()+90, None) == (fresh, False)
    assert f.frame.call_count == 3
    assert [call.args[0] for call in f.read_game_quota.call_args_list] == [start, result, fresh]
    f.runner.click_batch_on_device.assert_called_once()


def test_no_batch_when_business_deadline_arrives_during_ocr(tmp_path):
    f, start, _, markers = harvester(tmp_path)
    stop = threading.Event()
    f.read_game_quota.side_effect = lambda _: (stop.set() or (193, 200))
    assert f.harvest_game_budget(start, markers, time.monotonic()+90, stop.is_set) == (None, False)
    f.open_scissors.assert_not_called()
    f.runner.click_batch_on_device.assert_not_called()


def test_preemption_after_modal_restores_own_garden_without_sending_batch(tmp_path):
    f, start, _, _ = harvester(tmp_path)
    stop = threading.Event()
    opened = f.open_scissors.return_value
    f.open_scissors.side_effect = lambda _: (stop.set() or opened)
    f.refresh_for_target = Mock(return_value=start)
    f.ensure_home = Mock()
    f.next_friend = Mock()
    f.last_capture_timing = ''
    assert f.run(time.monotonic()+90, stop.is_set) is None
    f.open_scissors.assert_called_once()
    f.runner.click_batch_on_device.assert_not_called()
    f.next_friend.assert_not_called()
    f.ensure_home.assert_called_once()


def test_stop_matching_on_first_reliable_specimen(tmp_path):
    f, _, _, markers = harvester(tmp_path)
    crop = CUSTOM_FRIEND_CROP
    frame, patch = np.zeros((1422, 630, 3), dtype=np.uint8), object()
    f.crop_patch = Mock(return_value=((300, 700), patch))
    f.crop_scores = Mock(side_effect=[[(.60, crop)], [(.99, crop)], [(.99, '混种不属于此模式')]])
    targets, _ = f.target_crop_markers(frame, markers, crop, {crop: patch}, first_only=True)
    assert targets == [markers[1]]
    assert f.crop_scores.call_count == 2


def incident_quota_frame(dx=0, dy=0, clipped=False):
    # Thresholded incident crop, with the missing final 0 reconstructed
    # from the preceding 0 in the same screenshot. Contains only the HUD.
    data = base64.b64decode(
        'eNrFUMENwjAMvCRW6CMS8DOvpht0A/JiDj8YJFERMzBO1AdzMEYfSCVVQydAwq8723cnG/'
        'hfqXn3orOa2lgbgzMso/OVdgNujR/dggPACKL5mBbKAOHAuJOUScEwcIQuPbiKozbgcLWV'
        'iorR8SnVKEb22lqRlRKEVdrEBj0hy4WqODeqLKzJpbxF7rXzuXoZeMbTfb3UzPt3m6btzvCbd30AHb0fKw=='
    )
    mask = np.unpackbits(np.frombuffer(zlib.decompress(data), dtype=np.uint8))[:28*122].reshape(28, 122)
    if clipped:
        mask[:, 426-340:] = 0
    frame = np.zeros((1422, 630, 3), dtype=np.uint8)
    frame[1138+dy:1166+dy, 340+dx:462+dx] = (mask * 225)[:, :, None]
    return frame


@pytest.mark.parametrize('dx, dy', [(0, 0), (-3, 1), (4, -1)])
def test_locates_complete_quota_beyond_old_crop_and_excludes_icon(dx, dy):
    first, other = game_quota_images(incident_quota_frame(dx, dy))
    assert other == (2, 3)
    assert first[0].size == first[1].size
    assert first[0].tobytes() != first[1].tobytes()


def test_clipped_zero_and_missing_label_fail_closed():
    assert game_quota_images(incident_quota_frame(clipped=True)) is None
    assert game_quota_images(np.zeros((1422, 630, 3), dtype=np.uint8)) is None


def test_ocr_disagreement_and_dropped_glyph_fail_closed(tmp_path):
    f, _, _, _ = harvester(tmp_path)
    frame = incident_quota_frame()
    f.runner.device = SimpleNamespace(recognize=Mock(side_effect=[
        '72/201', '72/200', '72/80', '72/80', '72/200', '72/200',
    ]))
    assert FriendHarvester.read_game_quota(f, frame) is None
    assert FriendHarvester.read_game_quota(f, frame) is None
    assert FriendHarvester.read_game_quota(f, frame) == (72, 200)
    calls = f.runner.device.recognize.call_args_list
    assert calls[0].args[0] is not calls[1].args[0]
    assert all(call.kwargs == {'timeout': 2} for call in calls)


def test_real_tesseract_reads_reconstructed_incident(tmp_path):
    from app import OCR_DEFAULT
    binary = str(OCR_DEFAULT) if OCR_DEFAULT.is_file() else shutil.which('tesseract')
    if not binary:
        pytest.skip('Tesseract is not installed')
    env = os.environ.copy()
    tessdata = Path(binary).resolve().parent / 'tessdata'
    if tessdata.is_dir():
        env['TESSDATA_PREFIX'] = str(tessdata)

    def recognize(image, name, language, mode, whitelist, *, timeout):
        buffer = io.BytesIO()
        image.save(buffer, format='PNG')
        result = subprocess.run(
            [binary, 'stdin', 'stdout', '-l', language, '--psm', mode,
             '-c', f'tessedit_char_whitelist={whitelist}'],
            input=buffer.getvalue(), capture_output=True, check=True, env=env, timeout=timeout,
        )
        return result.stdout.decode('utf-8')

    f, _, _, _ = harvester(tmp_path)
    f.runner.device = SimpleNamespace(recognize=recognize)
    assert FriendHarvester.read_game_quota(f, incident_quota_frame()) == (72, 200)
