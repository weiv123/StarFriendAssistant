"""Offline replay of a white-avatar friend switch; no device calls."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from PIL import Image

from friend_harvest import FriendHarvestNeedsReview, FriendHarvester


ROOT = Path(__file__).resolve().parents[1]
DIAGNOSTICS = ROOT / 'data' / 'farm_diagnostics'
BEFORE = '20261209_003908_133393_friend_switch_before_2642bf.jpg'
AFTER = '20261209_003908_140455_friend_switch_after_a4f8cb.jpg'
WRONG = (
    '20261209_004130_273973_friend_switch_after_7c7c60.jpg',
    '20261209_004418_324796_friend_switch_after_e46e4e.jpg',
)


def frame(name):
    image = DIAGNOSTICS / name
    if not image.is_file():
        pytest.skip('local phone diagnostic screenshot not available')
    with Image.open(image) as opened:
        return cv2.cvtColor(np.array(opened.convert('RGB')), cv2.COLOR_RGB2BGR)


def harvester(tmp_path, frames):
    runner = SimpleNamespace(data=tmp_path, device=SimpleNamespace(),
                             vision=SimpleNamespace(assets=ROOT / 'assets' / 'farm'),
                             wait=Mock(), log=Mock())
    h = FriendHarvester(runner)
    h.frame = Mock(side_effect=frames)
    h.tap = Mock()
    return h


def test_white_avatar_switch_accepts_two_stable_matching_frames(tmp_path):
    before, after = frame(BEFORE), frame(AFTER)
    h = harvester(tmp_path, [after, after.copy()])
    assert np.array_equal(h.next_friend(before), after)
    assert h.frame.call_count == 2
    h.tap.assert_called_once()


@pytest.mark.parametrize('after_file', WRONG)
def test_white_avatar_switch_different_destination_pauses_friend_collection(tmp_path, after_file):
    before, after = frame(BEFORE), frame(after_file)
    h = harvester(tmp_path, [after] * 8)
    with pytest.raises(FriendHarvestNeedsReview):
        h.next_friend(before)
    h.tap.assert_called_once()


def test_white_avatar_switch_rejects_same_name_without_header_agreement(tmp_path):
    before, after, wrong = frame(BEFORE), frame(AFTER), frame(WRONG[0])
    after[164:200, 113:247] = wrong[164:200, 113:247]
    h = harvester(tmp_path, [after] * 8)
    with pytest.raises(FriendHarvestNeedsReview):
        h.next_friend(before)
    h.tap.assert_called_once()


def test_white_avatar_switch_requires_distinct_visible_name(tmp_path):
    before, after = frame(BEFORE), frame(AFTER)
    h = harvester(tmp_path, [])
    original, row = h.card_layout(before)
    previous = h.card_identity(before, original)
    target = h.card_identity(before, h.adjacent_card(original, row))
    layout = h.card_layout(after)
    selected = h.card_identity(after, layout[0])
    wanted = h.card_scores(target, selected)
    assert h.review_white_avatar_switch(after, layout, target, selected, previous, [], wanted) is not None
    assert h.review_white_avatar_switch(after, layout, target, selected, previous, [target], wanted) is None


def test_name_shape_ignores_small_noise_without_matching_blank_avatars():
    ink = np.zeros((28, 80), dtype=np.uint8)
    cv2.putText(ink, 'AB', (18, 20), cv2.FONT_HERSHEY_SIMPLEX, .65, 150, 1)
    noisy = ink.copy()
    noisy[0, 0] = 240
    shape = FriendHarvester.name_shape(ink)
    assert FriendHarvester.shape_score(shape, FriendHarvester.name_shape(noisy)) > .98
    assert FriendHarvester.name_shape(np.zeros_like(ink)) is None
    assert FriendHarvester.avatar_score(np.full((48, 48), 255), np.full((48, 48), 255)) == 0.


DEC11_BEFORE = '20261211_003034_156419_friend_switch_before_19517f.jpg'
DEC11_AFTER = '20261211_003034_163750_friend_switch_after_b26998.jpg'


def dec11_harvester(tmp_path, after_frames):
    before = frame(DEC11_BEFORE)
    h = harvester(tmp_path, after_frames)
    find_layout = h.card_layout
    # The saved diagnostic has colored annotation borders. Use the live-log
    # rectangles for the annotated pre-click cards, not freshly detected boxes
    # whose borders include the diagnostic overlay. All image evidence is real.
    original_layout = find_layout(before)
    current = (247, 1213, 139, 176, 0.)
    target = (394, 1214, 135, 173, 0.)
    row = [card for card in original_layout[1]
           if card[0] < 200 or card[0] > 530] + [current, target]
    h.card_layout = lambda image: (current, sorted(row)) if image is before else find_layout(image)
    return before, h


def test_dec11_default_avatar_and_header_font_variation_accept_two_frames(tmp_path):
    after = frame(DEC11_AFTER)
    before, h = dec11_harvester(tmp_path, [after, after.copy()])
    assert np.array_equal(h.next_friend(before), after)
    assert h.frame.call_count == 2
    h.tap.assert_called_once()


def test_dec11_default_avatar_requires_page_title_not_only_card_name(tmp_path):
    after = frame(DEC11_AFTER)
    after[164:200, 113:247] = 0
    before, h = dec11_harvester(tmp_path, [after.copy() for _ in range(8)])
    with pytest.raises(FriendHarvestNeedsReview):
        h.next_friend(before)
    h.tap.assert_called_once()


def test_dec11_default_avatar_requires_original_card_to_move_left(tmp_path):
    after = frame(DEC11_AFTER)
    after[1213:1387, 103:238] = 0
    before, h = dec11_harvester(tmp_path, [after.copy() for _ in range(8)])
    with pytest.raises(FriendHarvestNeedsReview):
        h.next_friend(before)
    h.tap.assert_called_once()


def test_header_name_smoothing_keeps_blank_and_aspect_rejection():
    shape = FriendHarvester.name_shape(np.zeros((28, 80), np.uint8))
    assert FriendHarvester.header_name_shape_score(shape, shape) == 0.
    ink = np.zeros((35, 100), np.uint8)
    cv2.putText(ink, 'AB', (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 1., 255, 2)
    assert FriendHarvester.header_name_shape_score((2., ink), (2., ink)) > .99
    assert FriendHarvester.header_name_shape_score((2., ink), (5., ink)) == 0.
