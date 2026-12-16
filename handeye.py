"""Eye-in-hand geometry. T_a_b maps points from frame b into a. Lengths in mm."""
from itertools import combinations

import cv2
import numpy as np


def transform(rotation, translation):
    t = np.eye(4)
    t[:3, :3] = rotation
    t[:3, 3] = np.asarray(translation).reshape(3)
    if (not np.isfinite(t).all() or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(t[:3, :3]) < 0):
        raise ValueError("位姿数据无效")
    return t


def angle(r):
    return float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))))


def difference(a, b):
    return (float(np.linalg.norm(a[:3, 3] - b[:3, 3])),
            angle(a[:3, :3].T @ b[:3, :3]))


class Board:
    """PnP on the original distorted frame. Use board centre as the origin."""

    def __init__(self, camera, board):
        self.size = (camera["image_width"], camera["image_height"])
        self.k = np.array(camera["camera_matrix"], float)
        self.d = np.array(camera["distortion_coefficients"], float)
        self.pattern = tuple(board["inner_corners"])
        w, h = self.pattern
        self.step = float(board["square_size_mm"])
        self.limit = float(board["max_reprojection_error_px"])
        if not board.get("confirmed") or min(w, h) < 3 or self.step <= 0 or self.limit <= 0:
            raise ValueError("请核对 handeye_board.json 中的实测格长、内角点数与 confirmed")
        self.obj = np.zeros((w * h, 3), np.float32)
        self.obj[:, :2] = np.mgrid[:w, :h].T.reshape(-1, 2)
        self.obj -= self.obj.mean(axis=0)
        self.obj *= self.step

    def detect(self, frame):
        if frame.shape[1::-1] != self.size:
            raise ValueError("实际图像尺寸与相机内参不一致")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
        ok, corners = cv2.findChessboardCorners(gray, self.pattern, flags)
        if not ok:
            raise ValueError("未检测到完整棋盘，请检查遮挡、对焦和板面反光")
        corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1),
                                   (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
        ok, rv, tv = cv2.solvePnP(self.obj, corners, self.k, self.d)
        if not ok or tv[2, 0] <= 0:
            raise ValueError("棋盘位姿解算失败")
        projected = cv2.projectPoints(self.obj, rv, tv, self.k, self.d)[0]
        delta = corners.reshape(-1, 2) - projected.reshape(-1, 2)
        rms = float(np.sqrt(np.mean(np.sum(delta**2, axis=1))))
        if not np.isfinite(rms) or rms > self.limit:
            raise ValueError(f"重投影误差 {rms:.2f} px 超过 {self.limit:g} px，请重采")
        return transform(cv2.Rodrigues(rv)[0], tv), corners, rms


# Resolve reversed corner ordering by comparing robot and board relative rotations (AX = XB).
HALF_TURN = np.diag([-1., -1., 1., 1.])


def orient_board(tool, board, pairs):
    if not pairs:
        return board, False
    costs = []
    for choice in (board, board @ HALF_TURN):
        errors = [abs(difference(tool, g)[1] - difference(choice, b)[1]) for g, b in pairs]
        costs.append(float(np.median(errors)))
    if min(costs) > 6 or abs(costs[0] - costs[1]) < 2:
        raise ValueError("棋盘方向与末端姿态不一致，请检查板是否移动，换一个角度重采")
    flipped = costs[1] < costs[0]
    return (board @ HALF_TURN if flipped else board), flipped


def _quat_vector(r):
    v = cv2.Rodrigues(r)[0].reshape(3)
    theta = np.linalg.norm(v)
    return v * np.sinc(theta / (2 * np.pi)) / 2


def _skew(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def tsai(pairs):
    """Solve G_i X B_i = constant using Tsai-Lenz on relative motions."""
    motions, lhs, rhs = [], [], []
    for (gi, bi), (gj, bj) in combinations(pairs, 2):
        a = np.linalg.inv(gj) @ gi
        b = bj @ np.linalg.inv(bi)
        # Small rotations amplify measurement noise. Half turns have ambiguous sign.
        if not (5 < angle(a[:3, :3]) < 160 and 5 < angle(b[:3, :3]) < 160):
            continue
        pa, pb = _quat_vector(a[:3, :3]), _quat_vector(b[:3, :3])
        lhs.append(_skew(pa + pb))
        rhs.append(pb - pa)
        motions.append((a, b))
    if len(motions) < 3:
        raise ValueError("姿态变化太小，请增加绕两个不同轴的倾斜")
    v, _, rank, s = np.linalg.lstsq(np.vstack(lhs), np.concatenate(rhs), rcond=None)
    if rank < 3 or s[-1] < 0.12 * s[0]:
        raise ValueError("旋转方向过于单一，请增加另一个轴的倾斜")
    # v = quaternion.xyz / quaternion.w
    cross = _skew(v)
    r = np.eye(3) + 2 * (cross + cross @ cross) / (1 + v @ v)
    m = np.vstack([a[:3, :3] - np.eye(3) for a, _ in motions])
    y = np.concatenate([r @ b[:3, 3] - a[:3, 3] for a, b in motions])
    t, _, rank, s = np.linalg.lstsq(m, y, rcond=None)
    if rank < 3 or s[-1] < 0.12 * s[0]:
        raise ValueError("平移解不稳定，请绕不同轴采集")
    return transform(r, t)


def _reference(poses):
    # Project the mean onto SO(3).
    u, _, vt = np.linalg.svd(np.mean([p[:3, :3] for p in poses], axis=0))
    u[:, -1] *= np.linalg.det(u @ vt)
    return transform(u @ vt, np.mean([p[:3, 3] for p in poses], axis=0))


def residuals(pairs, x, ref):
    return np.array([difference(g @ x @ b, ref) for g, b in pairs]).reshape(-1, 2)


def solve(pairs):
    """Discard isolated outliers, never treat hold-out poses as training data."""
    if len(pairs) < 8:
        raise ValueError("至少采集 8 组不同位姿，建议 20 组")
    keep = list(range(len(pairs)))
    while True:
        subset = [pairs[i] for i in keep]
        x = tsai(subset)
        ref = _reference([g @ x @ b for g, b in subset])
        err = residuals(subset, x, ref)
        med = np.median(err, axis=0)
        mad = np.median(abs(err - med), axis=0)
        cutoff = med + np.maximum(4 * 1.4826 * mad, [1.0, 0.5])
        scores = np.max(err / cutoff, axis=1)
        if max(scores) <= 1:
            break
        if len(keep) - 1 < max(8, 0.8 * len(pairs)):
            raise ValueError("异常样本过多，请检查棋盘固定、位姿同步和内参，补采或重采")
        keep.pop(int(np.argmax(scores)))
    if np.max(err[:, 0]) > 5 or np.max(err[:, 1]) > 3:
        raise ValueError("拟合偏差过大（超过 5 mm 或 3°），请检查棋盘固定和相机参数后重采")
    return {
        "method": "Tsai-Lenz", "unit": "mm",
        "T_tool_camera": x.tolist(), "T_base_board": ref.tolist(),
        "used": [i + 1 for i in keep],
        "excluded": [i + 1 for i in range(len(pairs)) if i not in keep],
        "residuals_mm_deg": residuals(pairs, x, ref).tolist(),
        "rms_mm_deg": np.sqrt(np.mean(err**2, axis=0)).tolist(),
        "max_mm_deg": err.max(axis=0).tolist(),
    }
