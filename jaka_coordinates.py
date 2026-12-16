"""Read-only JAKA feedback and camera-to-base conversion for stationary frames."""
from collections import deque
from itertools import combinations
import time

import numpy as np

from handeye import difference, transform
from jaka_handeye import checked, load_sdk, read_json, read_pose


class JakaLoginError(RuntimeError):
    """The SDK could not open a controller session."""


def load_handeye(path, camera, name, ip):
    data = read_json(path)
    config, result = data["config"], data.get("result")
    if not result or result.get("unit") != "mm":
        raise ValueError("手眼标定尚未求解或长度单位错误")
    if (config.get("tool_id"), config.get("user_frame_id"), config.get("ip")) != (0, 0, ip):
        raise ValueError("手眼标定的控制器地址或坐标系 ID 不匹配")
    keys = ("image_width", "image_height", "camera_matrix", "distortion_coefficients")
    if config["camera_name"] != name or any(config["camera"][k] != camera[k] for k in keys):
        raise ValueError("当前相机或内参与手眼标定不匹配")
    matrix = np.asarray(result["T_tool_camera"], dtype=float)
    if matrix.shape != (4, 4) or not np.allclose(matrix[3], [0, 0, 0, 1]):
        raise ValueError("手眼矩阵格式错误")
    return transform(matrix[:3, :3], matrix[:3, 3]), data.get("validation")


class BaseCoordinates:
    def __init__(self, robot, tool_camera):
        self.robot = robot
        self.tool_camera = tool_camera
        self.history = deque(maxlen=32)

    @classmethod
    def connect(cls, sdk, ip, tool_camera):
        robot = load_sdk(sdk).RC(ip)
        result = robot.login()
        if not result or result[0] != 0:
            raise JakaLoginError(
                f"无法登录 JAKA 控制器 {ip}，SDK 返回 {result!r}。"
                "请检查控制柜是否在线、网线是否接好，以及电脑有线网口能否访问控制器。"
            )
        return cls(robot, tool_camera)

    def close(self):
        checked(self.robot.logout(), "注销 JAKA")

    def sample(self, frame_stamp):
        """Require actual pose readings on both sides of the USB frame receipt."""
        start = time.monotonic()
        try:
            tool, _ = read_pose(self.robot)
        except (RuntimeError, ValueError, OSError) as exc:
            self.history.clear()
            return None, "pose error", str(exc)
        end = time.monotonic()
        if not frame_stamp <= start <= end <= frame_stamp + 0.30:
            self.history.clear()
            return None, "stale pose", "图像或反馈超时"
        if self.history and end - self.history[-1][0] > 0.5:
            self.history.clear()
        self.history.append((end, tool))
        # Keep one pre-frame reading at least 200 ms before receipt, plus all newer ones.
        while len(self.history) > 3 and self.history[1][0] <= frame_stamp - 0.20:
            self.history.popleft()
        if len(self.history) < 3 or self.history[0][0] > frame_stamp - 0.20:
            return None, "waiting", "等待连续的位姿反馈"
        for (_, a), (_, b) in combinations(self.history, 2):
            mm, deg = difference(a, b)
            if mm > 0.25 or deg > 0.15:
                return None, "unstable", "末端未停稳"
        return tool @ self.tool_camera, "OK", None


def add_base_centers(measurements, base_camera, sequence):
    for item in measurements:
        item["center_base_mm"] = None
        center = item.get("center_camera_mm")
        if (base_camera is None or not item.get("measurement_valid") or center is None
                or item.get("frame_sequence") != sequence or item.get("board_pose_sequence") != sequence):
            continue
        point = np.asarray(center, float)
        if point.shape == (3,) and np.isfinite(point).all() and point[2] > 0:
            xyz = base_camera[:3, :3] @ point + base_camera[:3, 3]
            item["center_base_mm"] = xyz.round(2).tolist()


class BaseDisplay:
    """Smooth the display per track while leaving raw coordinates intact."""
    def __init__(self):
        self.samples = {}
        self.pose = None
        self.stamp = None

    def update(self, measurements, base_camera, stamp):
        if base_camera is None:
            self.pose = None
        elif self.pose is not None:
            mm, deg = difference(base_camera, self.pose)
            if mm > 0.25 or deg > 0.15:
                self.pose = None
        if self.pose is None or self.stamp is None or stamp - self.stamp > 0.4:
            self.samples.clear()
            self.pose = base_camera
        self.stamp = stamp
        present = set()
        for item in measurements:
            item["center_base_display_mm"] = None
            base = item.get("center_base_mm")
            if base_camera is None or base is None or not item.get("measurement_valid"):
                continue
            key = item["track_id"]
            present.add(key)
            history = self.samples.setdefault(key, deque(maxlen=5))
            point = np.asarray(base)
            if history and np.linalg.norm(point - np.median(history, axis=0)) > 2.0:
                history.clear()
            history.append(point)
            item["center_base_display_mm"] = np.median(history, axis=0).round(2).tolist()
        for key in self.samples.keys() - present:
            del self.samples[key]
