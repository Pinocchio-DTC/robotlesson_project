import unittest
from unittest.mock import patch

import numpy as np

from handeye import transform
from jaka_coordinates import BaseCoordinates, add_base_centers, load_handeye
from jaka_handeye import configuration


class CoordinateTests(unittest.TestCase):
    def setUp(self):
        quarter = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        self.tool_camera = transform(quarter, [4, 5, 6])
        self.base_tool = transform(quarter, [100, 20, -30])
        self.reader = BaseCoordinates(None, self.tool_camera)
        self.item = dict(center_camera_mm=[1, 2, 100], frame_sequence=7,
                         board_pose_sequence=7, measurement_valid=True)

    def sample(self, stamp, tool=None, lag=0.01):
        pose = self.base_tool if tool is None else tool
        with patch("jaka_coordinates.read_pose", return_value=(pose, [])), \
                patch("jaka_coordinates.time.monotonic", side_effect=[stamp, stamp + lag]):
            return self.reader.sample(stamp)[0]

    def test_order_and_units(self):
        self.assertIsNone(self.sample(1))
        self.assertIsNone(self.sample(1.15))
        base_camera = self.sample(1.3)
        add_base_centers([self.item], base_camera, 7)
        self.assertEqual(self.item["center_base_mm"], [94, 22, 76])
        self.assertEqual(self.item["center_camera_mm"], [1, 2, 100])

    def test_login_failure_reports_controller_and_preserves_sdk_code(self):
        with patch("jaka_coordinates.load_sdk") as load_sdk:
            robot = load_sdk.return_value.RC.return_value
            robot.login.return_value = (-1,)
            with self.assertRaisesRegex(RuntimeError, r"10\.5\.5\.100.*-1.*网线"):
                BaseCoordinates.connect("sdk", "10.5.5.100", self.tool_camera)
            robot.logout.assert_not_called()

    def test_motion_timeout_and_disconnect_clear_pose(self):
        self.sample(1)
        self.sample(1.15)
        moved = self.base_tool.copy()
        moved[0, 3] += 1
        self.assertIsNone(self.sample(1.3, moved))
        self.assertIsNone(self.sample(1.45))
        self.assertIsNone(self.sample(1.6, lag=0.4))
        self.assertIsNone(self.sample(2.1))
        with patch("jaka_coordinates.read_pose", side_effect=RuntimeError("offline")):
            self.assertIsNone(self.reader.sample(2.25)[0])
        self.assertFalse(self.reader.history)

    def test_no_reuse(self):
        for changes in ({"measurement_valid": False}, {"frame_sequence": 6},
                        {"board_pose_sequence": 5}, {"center_camera_mm": None},
                        {"center_camera_mm": [0, 0, float("nan")]}):
            item = dict(self.item, center_base_mm=[1, 2, 3], **changes)
            add_base_centers([item], np.eye(4), 7)
            self.assertIsNone(item["center_base_mm"])
        add_base_centers([self.item], None, 7)
        self.assertIsNone(self.item["center_base_mm"])

    def test_reject_wrong_calibration(self):
        camera = configuration()["camera"]
        cfg = dict(camera=camera, camera_name="USB", tool_id=0, user_frame_id=0, ip="test")
        result = dict(unit="mm", T_tool_camera=self.tool_camera.tolist())
        data = dict(config=cfg, result=result)
        with patch("jaka_coordinates.read_json", return_value=data):
            np.testing.assert_allclose(load_handeye(None, camera, "USB", "test")[0], self.tool_camera)
            for key, value in [("tool_id", 1), ("camera_name", "other"), ("ip", "other"),
                               ("camera", dict(camera, image_width=640))]:
                with patch.dict(cfg, {key: value}), self.assertRaises(ValueError):
                    load_handeye(None, camera, "USB", "test")
            with patch.dict(result, unit="m"), self.assertRaises(ValueError):
                load_handeye(None, camera, "USB", "test")
            with patch.dict(data, result=None), self.assertRaises(ValueError):
                load_handeye(None, camera, "USB", "test")
