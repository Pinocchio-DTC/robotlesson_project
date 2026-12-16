import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

import jaka_teach as teach


def point(z):
    tcp = [11, 22, z, 0, 0, 0]
    return dict(time="test", tcp_mm_rad=tcp,
                T_base_tool=teach.transform(np.eye(3), tcp[:3]).tolist())


class TeachTest(unittest.TestCase):
    def setUp(self):
        self.robot = Mock(spec=["is_in_pos", "get_user_frame_id", "get_tool_id",
                                "get_actual_tcp_position", "rpy_to_rot_matrix"])
        self.robot.is_in_pos.return_value = (0, 1)
        self.robot.get_user_frame_id.return_value = (0, 0)
        self.robot.get_tool_id.return_value = (0, 0)
        self.robot.get_actual_tcp_position.return_value = (0, point(300)["tcp_mm_rad"])
        self.robot.rpy_to_rot_matrix.return_value = (0, np.eye(3))
        self.args = Mock(ip="test")
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "teach.json"
        self.draft = self.path.with_suffix(".draft.json")
        for p in (patch.object(teach, "OUTPUT", self.path), patch.object(teach, "DRAFT", self.draft),
                  patch("time.sleep"), patch("sys.stdout", new_callable=io.StringIO)):
            p.start()
            self.addCleanup(p.stop)

    def test_read_only(self):
        sample = teach.capture(self.robot)
        self.assertEqual(sample["tcp_mm_rad"], point(300)["tcp_mm_rad"])
        self.assertEqual(self.robot.get_actual_tcp_position.call_count, 5)

    def test_initial_communication_retry_only(self):
        self.robot.is_in_pos.side_effect = [(-3,)] + [(0, 1)] * 5
        self.assertEqual(teach.capture(self.robot)["tcp_mm_rad"][2], 300)
        self.robot.is_in_pos.side_effect = [(0, 1), (-3,)]
        with self.assertRaises(RuntimeError):
            teach.capture(self.robot)
        self.robot.is_in_pos.side_effect = [(-3,)] * 6
        with self.assertRaises(RuntimeError):
            teach.capture(self.robot)

    def test_reject_motion(self):
        self.robot.get_actual_tcp_position.side_effect = [
            (0, point(z)["tcp_mm_rad"]) for z in [300, 300, 301, 300, 300]]
        with self.assertRaises(ValueError):
            teach.capture(self.robot)

    def test_reject_busy_or_wrong_frame(self):
        self.robot.is_in_pos.return_value = (0, 0)
        with self.assertRaises(ValueError):
            teach.capture(self.robot)
        self.robot.is_in_pos.return_value = (0, 1)
        self.robot.get_tool_id.return_value = (0, 1)
        with self.assertRaises(ValueError):
            teach.capture(self.robot)

    def test_reject_repeated_or_higher_position(self):
        for height in [300, 300.01, 400]:
            with self.assertRaises(ValueError):
                teach.finish(dict(recognition=point(300)), point(height))

    def test_resume_and_backup(self):
        with patch("builtins.input", side_effect=["", "y", "q"]), \
                patch.object(teach, "read_stationary", return_value=point(300)), \
                self.assertRaises(SystemExit):
            teach.teach(self.args)
        self.assertTrue(self.draft.exists())
        self.assertFalse(self.path.exists())
        self.path.write_text('{"ip":"test","grasp_z_mm":98}', encoding="utf8")
        with patch("builtins.input", side_effect=["2", "", "y"]), \
                patch.object(teach, "read_stationary", return_value=point(101)):
            teach.teach(self.args)
        data = teach.read_json(self.path)
        self.assertEqual(data["recognition"], point(300))
        self.assertEqual(data["grasp_z_mm"], 101)
        self.assertFalse(self.draft.exists())
        self.assertEqual(teach.read_json(next(self.path.parent.glob("teach.*.json")))["grasp_z_mm"], 98)

    def test_cancel_does_not_save(self):
        with patch("builtins.input", side_effect=["", "", "q"]), \
                patch.object(teach, "read_stationary", return_value=point(300)), \
                self.assertRaises(SystemExit):
            teach.teach(self.args)
        self.assertFalse(self.draft.exists())
        self.assertFalse(self.path.exists())
