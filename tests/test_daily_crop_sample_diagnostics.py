from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from PIL import Image
import app


def test_crop_sample_reports_actual_overlay_before_masked_home():
    controller = SimpleNamespace(log=Mock(), launch_garden_tool=Mock())
    device = Mock()
    device.screenshot.return_value = Image.new('RGB',(630,1422))
    with patch('friend_harvest.FriendHarvester') as factory:
        helper = factory.return_value
        helper.match.return_value = (.979,(460,1030))
        app.App.capture_friend_crop(controller,'霞汐水晶莲')
        with pytest.raises(app.FarmStopped,match='关闭大剪刀，保留地块上的小剪刀'):
            controller.launch_garden_tool.call_args.args[1](device)
        helper.require_return_home.assert_not_called()
        helper.harvest_diagnostic.assert_called_once_with(
            helper.image_frame.return_value,'friend_crop_scissors_overlay')
    device.click.assert_not_called()
