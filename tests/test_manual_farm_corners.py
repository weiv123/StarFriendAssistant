from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest
from PIL import Image

from farm import FarmRunner, FarmVision, GardenPositionUnavailable, VIRTUAL
from farm_board import (MANUAL_CORNERS, BoardLayout, board_is_visible, manual_board_fit,
                        same_plot_centers, verify_open_layout)
from page_positions import PagePositions


ROOT = Path(__file__).resolve().parents[1]


def garden_sample(board, size):
    frame = np.full((VIRTUAL[1], VIRTUAL[0], 3), (66, 137, 46), dtype=np.uint8)
    rng = np.random.default_rng(10)
    landmarks = rng.integers(0, 256, (240, 106, 3), dtype=np.uint8)
    frame[:865] = cv2.resize(landmarks, VIRTUAL, interpolation=cv2.INTER_NEAREST)[:865]
    for row in range(6):
        for col in range(4):
            xy = [board.point(r, c) for r, c in ((row-.5, col-.5), (row-.5, col+.5),
                                                  (row+.5, col+.5), (row+.5, col-.5))]
            polygon = np.asarray(xy, dtype=np.int32)
            cv2.fillConvexPoly(frame, polygon, (43, 109, 165))
            cv2.polylines(frame, [polygon], True, (142, 192, 231), thickness=8)
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize(size)


def phone_corners(board, size):
    return [tuple(round(c * size[i] / VIRTUAL[i]) for i, c in enumerate(board.point(*spot)))
            for spot in MANUAL_CORNERS]


@pytest.mark.parametrize('size', [(1260, 2844), (1316, 2832), (1080, 2504)])
def test_zero_candidates_accepts_clipped_rim_and_persists_only_after_fresh_check(size, tmp_path):
    board = BoardLayout(460, 1060, 86, 42)
    image = garden_sample(board, size)
    positions = PagePositions(tmp_path, 'verified-test-phone', image.size, 'farm')
    assets = ROOT / 'assets' / 'farm'
    runner = FarmRunner(SimpleNamespace(device='phone'), assets, tmp_path, '检测', 1,
                        assets / 'yellow.png', Event(), Mock())
    runner.vision.positions = positions
    runner.vision.is_garden_frame = Mock(return_value=True)
    runner.vision.clear_garden_frame = Mock(return_value=True)
    runner.is_reward_popup = Mock(return_value=False)
    runner.screenshot = Mock(return_value=image.copy())
    runner.vision.preview_layouts = Mock(return_value=([], False))
    frame = runner.vision.bgr(image)
    assert not board_is_visible(board, frame)
    assert not verify_open_layout(frame, board)
    corners = phone_corners(board, size)
    choose = Mock(side_effect=[list(reversed(corners)), corners])

    def confirm(previews):
        assert previews and not positions.values
        return 0

    assert runner.calibrate_decorated_board(image, False, confirm, choose_corners=choose)
    assert choose.call_count == 2
    runner.screenshot.assert_called_once()
    positions.reload()
    assert positions.values['farm_outfit_profiles'][0]['manual_corners'] is True
    saved = runner.vision.confirmed_outfit_layout(frame)
    assert saved.manual and same_plot_centers(saved, board, 8)
    plots = runner.vision.detect_grid(image.copy())
    assert len(plots) == 24
    assert min(x for x, _ in runner.vision.plot_points(image.copy(), plots)) < 48
    before = positions.path.read_bytes()
    runner.screenshot.return_value = Image.new('RGB', size, '#151515')
    with pytest.raises(GardenPositionUnavailable, match='截图为空白或过暗'):
        runner.calibrate_decorated_board(image, False, lambda _: 0,
                                         choose_corners=lambda _: corners)
    assert positions.path.read_bytes() == before


def test_manual_rejects_wrong_order_invisible_center_and_plain_screen():
    board = BoardLayout(460, 1060, 86, 42)
    image = garden_sample(board, VIRTUAL)
    frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    corners = phone_corners(board, VIRTUAL)
    assert manual_board_fit(frame, corners)
    assert not manual_board_fit(frame, corners[::-1])
    assert not manual_board_fit(frame, [*corners[:-1], (0, corners[-1][1])])
    assert not manual_board_fit(np.zeros_like(frame), corners)


def test_desktop_corner_picker_submission_maps_back_to_the_full_phone_image():
    from app import App

    controller = Mock()
    window = controller.dialog_window.return_value
    window.winfo_screenheight.return_value = 800
    image = Image.new('RGB', (1316, 2832))
    stop, answered, selected = Event(), Event(), []
    with (patch('app.tk.Canvas') as canvas, patch('app.ImageTk.PhotoImage'),
          patch('app.ttk.Label'), patch('app.ttk.Frame'), patch('app.ttk.Button') as button):
        App.show_farm_grid_corners(controller, image, stop, answered, selected)
        controller.dialog_window.assert_called_once_with('手动标记四角地块中心', transient=True)
        click = canvas.return_value.bind.call_args.args[1]
        width, height = [canvas.call_args.kwargs[axis] for axis in ('width', 'height')]
        points = [(154, 310), (242, 364), (111, 440), (14, 397)]
        commands = {call.kwargs['text']: call.kwargs['command'] for call in button.call_args_list}
        for x, y in points[:3]:
            click(SimpleNamespace(x=x, y=y))
        commands['查看编号预览']()
        assert not selected
        # A real disabled button doesn't run. Start a fresh dialog to test undo.
        button.reset_mock()
        answered = Event()
        App.show_farm_grid_corners(controller, image, stop, answered, selected)
        click = canvas.return_value.bind.call_args.args[1]
        commands = {call.kwargs['text']: call.kwargs['command'] for call in button.call_args_list}
        for x, y in points[:3]:
            click(SimpleNamespace(x=x, y=y))
        commands['撤销上一步']()
        for x, y in points[2:]:
            click(SimpleNamespace(x=x, y=y))
        assert not answered.is_set()
        commands['查看编号预览']()
        assert answered.is_set()
        assert selected == [tuple((round(x*image.width/width), round(y*image.height/height)) for x, y in points)]


def test_manual_corners_real_purple_garden_replay(tmp_path):
    path = ROOT / 'data/farm_diagnostics/20261209_191300_790742_pause_201596.jpg'
    if not path.exists():
        pytest.skip('本机真机截图不随仓库分发')
    image = Image.open(path).convert('RGB')
    assets = ROOT / 'assets' / 'farm'
    runner = FarmRunner(SimpleNamespace(device='phone'), assets, tmp_path, '检测', 1,
                        assets / 'yellow.png', Event(), Mock())
    runner.vision.positions = PagePositions(tmp_path, 'verified-test-phone', image.size, 'farm')
    runner.screenshot = Mock(return_value=image.copy())
    # Reproduce the zero-candidate entry point without reusing the local profile.
    with patch.object(runner.vision, 'preview_layouts', return_value=([], False)):
        assert runner.calibrate_decorated_board(image, False, lambda _: 0, choose_corners=lambda _:
            phone_corners(BoardLayout(496, 1150, 86.65, 41.48), image.size))
    assert len(runner.vision.detect_grid(image.copy())) == 24
