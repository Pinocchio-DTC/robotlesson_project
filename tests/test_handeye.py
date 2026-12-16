import tempfile
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from handeye import Board, HALF_TURN, difference, solve, transform
from jaka_handeye import ROOT, Session, capture, configuration, read_pose
from usb_camera_detect import ChessboardPose, load_camera_calibration


def pose(degrees, xyz):
    return transform(cv2.Rodrigues(np.deg2rad(degrees))[0], xyz)


X = pose([9, -4, 24], [-35, 51, 80])
FIXED = pose([0, 0, -20], [410, -120, 10])


def dataset(count=25, board_distance=(160, 230)):
    rng = np.random.default_rng(13)
    pairs = []
    for _ in range(count):
        board = pose(rng.uniform(-25, 25, 3), rng.uniform([-15, -12, board_distance[0]], [15, 12, board_distance[1]]))
        pairs.append((FIXED @ np.linalg.inv(X @ board), board))
    return pairs


def record(g, b):
    return {"T_base_tool": g.tolist(), "T_camera_board": b.tolist(), "corners_px": []}


def render_board(model, b):
    # Project the configured inner-corner pattern onto a supersampled image.
    w, h = model.size
    image = np.full((h * 2, w * 2), 255, np.uint8)
    rv = cv2.Rodrigues(b[:3, :3])[0]
    square_rows, square_cols = model.pattern[1] + 1, model.pattern[0] + 1
    for row in range(square_rows):
        for col in range(square_cols):
            if (row + col) % 2:
                continue
            obj = np.array([[col + i - square_cols / 2, row + j - square_rows / 2, 0] for i, j in
                            [(0, 0), (1, 0), (1, 1), (0, 1)]]) * model.step
            pts = cv2.projectPoints(obj, rv, b[:3, 3], model.k, model.d)[0]
            cv2.fillConvexPoly(image, np.rint(pts.reshape(-1, 2) * 2).astype(np.int32), 0)
    return cv2.cvtColor(cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)


class FakeRobot:
    def __init__(self, g, speed=0):
        self.g = g.copy()
        self.speed = speed

    def get_user_frame_id(self):
        return 0, 0

    def get_tool_id(self):
        return 0, 0

    def get_actual_tcp_position(self):
        self.g[0, 3] += self.speed
        return 0, self.g[:3, 3].tolist() + [0, 0, 0]

    def rpy_to_rot_matrix(self, rpy):
        return 0, self.g[:3, :3]


class FakeCamera:
    def __init__(self, image):
        self.image = image
        self.seq = 0

    def get(self):
        self.seq += 1
        return self.image, self.seq, time.monotonic()


class HandEyeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.config = configuration()
        self.session = Session(self.tmp.name, self.config)
        self.image = np.zeros((10, 12, 3), np.uint8)

    def test_separate_measurement_and_handeye_boards(self):
        folder = ROOT / "相机标定"
        hand = Board(**self.config)
        self.assertEqual((hand.pattern, hand.step), ((11, 8), 30.0))
        cal = load_camera_calibration(folder / "calibration_1280x960.json", hand.size)
        measurement = ChessboardPose(folder / "measurement_board.json", cal, interval_s=None)
        self.addCleanup(measurement.close)
        small = Board(self.config["camera"], measurement.config)
        self.assertEqual((small.pattern, small.step), ((8, 6), 10.0))
        raw = render_board(small, pose([0, 0, 90], [0, 0, 430]))
        frame = cv2.remap(raw, cal["map_x"], cal["map_y"], cv2.INTER_LINEAR)
        result = measurement.estimate(frame, 12)
        self.assertTrue(result["valid"])
        self.assertEqual(len(result["corners"]), 48)
        self.assertAlmostEqual(result["plane_distance_mm"], 430, delta=2)

    def test_resume_ignores_description_but_rejects_changed_geometry(self):
        self.session.commit(self.session.data)
        board = dict(self.config["board"], note="旧版棋盘说明")
        Session(self.tmp.name, dict(self.config, board=board))
        for changed in (dict(board, square_size_mm=10), dict(board, inner_corners=[8, 6])):
            with self.assertRaises(ValueError):
                Session(self.tmp.name, dict(self.config, board=changed))

    def test_orientation_validation_resume_and_undo(self):
        data = dataset()
        for i, (g, b) in enumerate(data):
            if i == 20:
                self.session.fit()
            if i % 3 == 1:
                b = b @ HALF_TURN
            self.session.add(self.image, record(g, b), "train" if i < 20 else "check")
        s = Session(self.tmp.name, self.config)
        self.assertLess(max(difference(X, np.array(s.data["result"]["T_tool_camera"]))), 1e-4)
        self.assertLess(max(s.data["validation"]["max_mm_deg"]), 1e-4)
        self.assertEqual(len(s.data["result"]["used"]), 20)
        self.assertTrue(s.data["samples"][1]["reversed"])
        with self.assertRaises(ValueError):
            Session(self.tmp.name, dict(self.config, tool_id=1))
        with self.assertRaises(ValueError):
            s.add(self.image, record(*data[0]), "check")
        for _ in range(5):
            s.undo()
        self.assertIsNone(s.data["validation"])
        self.assertIsNotNone(s.data["result"])
        s.undo()
        self.assertIsNone(Session(self.tmp.name).data["result"])

    def test_validation_uses_training_reference(self):
        data = dataset()
        result = solve(data[:20])
        g, b = data[-1]
        g[0, 3] += 9
        validation = Session.evaluate([dict(record(g, b), kind="check")], result)
        self.assertAlmostEqual(validation["max_mm_deg"][0], 9)

    def test_degenerate_motion_rejected(self):
        for axis in (0, 1):
            pairs = []
            for i in range(15):
                b = pose([0, 0, i * axis * 3], [i * 5, 0, 200])
                pairs.append((FIXED @ np.linalg.inv(X @ b), b))
            with self.assertRaises(ValueError):
                solve(pairs)

    def test_outlier(self):
        data = dataset()
        data[7][1][0, 3] += 20
        result = solve(data)
        self.assertEqual(result["excluded"], [8])
        self.assertLess(max(result["rms_mm_deg"]), 1e-4)

    def test_projected_images_to_independent_validation(self):
        board = Board(**self.config)
        for i, (g, b) in enumerate(dataset(board_distance=(480, 650))):
            image = render_board(board, b)
            detected, corners, rms = board.detect(image)
            entry = dict(record(g, detected), corners_px=corners.reshape(-1, 2).tolist(),
                         reprojection_px=rms)
            if i == 20:
                self.session.fit()
            self.session.add(image, entry, "train" if i < 20 else "check")
        saved = Session(self.tmp.name).data
        self.assertEqual(len(saved["validation"]["errors_mm_deg"]), 5)
        self.assertLess(max(saved["validation"]["max_mm_deg"]), 0.5)
        self.assertLess(max(difference(X, np.array(saved["result"]["T_tool_camera"]))), 0.6)

    def test_board_and_fresh_frame(self):
        board = Board(**self.config)
        g, b = dataset(board_distance=(480, 650))[0]
        image = render_board(board, b)
        _, entry = capture(FakeCamera(image), FakeRobot(g), board)
        self.assertGreaterEqual(entry["sequence"], 3)
        self.assertLess(entry["reprojection_px"], 0.6)
        detected = np.array(entry["T_camera_board"])
        self.assertLess(np.linalg.norm(b[:3, 3] - detected[:3, 3]), 0.5)
        with self.assertRaises(ValueError):
            board.detect(image[::2, ::2])
        with self.assertRaises(ValueError):
            board.detect(np.full_like(image, 255))
        with self.assertRaisesRegex(ValueError, "稳定"):
            capture(FakeCamera(image), FakeRobot(g, speed=1), board)

    def test_stale_feedback_and_wrong_frame(self):
        robot = FakeRobot(X)
        with patch.object(robot, "get_tool_id", return_value=(0, 1)):
            with self.assertRaises(ValueError):
                read_pose(robot)
        with patch.object(robot, "get_user_frame_id", return_value=(-3,)):
            with self.assertRaises(RuntimeError):
                read_pose(robot)
        camera = FakeCamera(self.image)
        with patch.object(camera, "get", return_value=(self.image, 1, 0)), \
                patch("jaka_handeye.time.monotonic", side_effect=[0., 0., 4.]):
            with self.assertRaisesRegex(ValueError, "超时"):
                capture(camera, robot, None)


if __name__ == "__main__":
    unittest.main()
