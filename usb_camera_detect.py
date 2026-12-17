"""Detect and segment steel balls from a Windows USB camera."""

import argparse
import json
import os
import threading
import time
from statistics import median
from pathlib import Path

import cv2
import numpy as np

from ball_tracking import TemporalBallTracker
from jaka_coordinates import JakaLoginError
from sorting_sizes import SORT_SIZES

ROOT = Path(__file__).resolve().parent
WINDOW = "USB Camera - Steel Ball Detection"
DEFAULT_PADDING_PERCENT = 12
PADDING_CONTROL = "ROI padding per side (%)"
BLUR_CONTROL = "Gaussian blur radius (px)"


class LatestFrame:
    def __init__(self, camera, width=640, height=480):
        self.cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {camera}")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.reported_fps = None
        self.lock = threading.Lock()
        self.ready = threading.Event()
        self.frame = None
        self.sequence = 0
        self.updated = time.monotonic()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()
        if not self.ready.wait(timeout=6.0):
            self.close()
            raise RuntimeError(f"USB camera did not return a frame for {width}x{height}")
        with self.lock:
            self.configured_frame_size = list(self.frame.shape[1::-1])

    def _read(self):
        try:
            while not self.stop.is_set():
                ok, frame = self.cap.read()
                if ok:
                    with self.lock:
                        self.frame = frame
                        self.sequence += 1
                        self.updated = time.monotonic()
                        if not self.ready.is_set():
                            fps = self.cap.get(cv2.CAP_PROP_FPS)
                            self.reported_fps = fps if fps > 0 else None
                            self.ready.set()
                else:
                    self.stop.wait(0.03)
        finally:
            self.cap.release()

    def get(self):
        with self.lock:
            return self.frame, self.sequence, self.updated

    def close(self):
        self.stop.set()
        self.thread.join(timeout=3)


class ChessboardPose:
    """Estimate the board plane pose asynchronously so detection FPS stays high."""

    def __init__(self, config_path, calibration, interval_s=0.2):
        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        if len(self.config.get("inner_corners", [])) != 2 or min(self.config["inner_corners"]) < 2:
            raise ValueError("measurement_board.json inner_corners must be [columns, rows], both >= 2")
        if float(self.config.get("square_size_mm", 0)) <= 0:
            raise ValueError("measurement_board.json square_size_mm must be positive")
        self.calibration = calibration
        self.max_reprojection_error_px = float(self.config.get("max_reprojection_error_px", 0.5))
        self.interval_s = interval_s
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.result = {"valid": False, "reason": "等待棋盘格"}
        self.sequence = -1
        cols, rows = self.config["inner_corners"]
        square = float(self.config["square_size_mm"])
        object_points = np.zeros((cols * rows, 3), dtype=np.float32)
        object_points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
        self.object_points = object_points
        self.flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
        self.thread = None
        if interval_s is not None:
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()

    def estimate(self, frame, sequence):
        # Synchronous mode pairs the board and steel balls from this exact frame.
        cols, rows = self.config["inner_corners"]
        square = float(self.config["square_size_mm"])
        object_points, flags = self.object_points, self.flags
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(gray, (cols, rows), flags)
            if not found:
                result = {"valid": False, "reason": "未检测到完整棋盘格", "sequence": sequence}
            else:
                corners = cv2.cornerSubPix(
                    gray, corners, (5, 5), (-1, -1),
                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 20, 0.03),
                )
                ok, rvec, tvec = cv2.solvePnP(
                    object_points, corners, self.calibration["matrix"],
                    np.zeros(5, dtype=np.float64), flags=cv2.SOLVEPNP_ITERATIVE,
                )
                if not ok:
                    result = {"valid": False, "reason": "棋盘位姿解算失败", "sequence": sequence}
                else:
                    projected, _ = cv2.projectPoints(
                        object_points, rvec, tvec, self.calibration["matrix"],
                        np.zeros(5, dtype=np.float64),
                    )
                    reproj = float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - corners.reshape(-1, 2)) ** 2, axis=1))))
                    rotation, _ = cv2.Rodrigues(rvec)
                    normal = rotation[:, 2].astype(np.float64)
                    offset = float(normal @ tvec.reshape(3))
                    if offset < 0:
                        normal = -normal
                        offset = -offset
                    outer_points = np.array(
                        [[-1, -1, 0], [cols, -1, 0],
                         [cols, rows, 0], [-1, rows, 0]],
                        dtype=np.float32,
                    ) * square
                    board_polygon, _ = cv2.projectPoints(
                        outer_points, rvec, tvec, self.calibration["matrix"],
                        np.zeros(5, dtype=np.float64),
                    )
                    valid = reproj <= self.max_reprojection_error_px
                    result = {
                        "valid": valid,
                        "reason": "ok" if valid else "棋盘重投影误差过大",
                        "sequence": sequence,
                        "rvec": rvec.reshape(3).tolist(),
                        "tvec_mm": tvec.reshape(3).tolist(),
                        "normal_camera": normal.tolist(),
                        "plane_distance_mm": offset,
                        "reprojection_error_px": reproj,
                        "board_polygon_px": board_polygon.reshape(-1, 2).tolist(),
                        "corners": corners.reshape(-1, 2).tolist(),
                    }
        except cv2.error as exc:
            result = {"valid": False, "reason": f"棋盘检测异常: {exc}", "sequence": sequence}
        result["metric_enabled"] = bool(self.config.get("confirmed", False))
        return result

    def submit(self, frame, sequence):
        with self.lock:
            self.frame = frame.copy()
            self.sequence = sequence

    def get(self):
        with self.lock:
            return self.result.copy()

    def _run(self):
        while not self.stop.is_set():
            with self.lock:
                frame = getattr(self, "frame", None)
                sequence = self.sequence
                self.frame = None
            if frame is not None:
                result = self.estimate(frame, sequence)
                with self.lock:
                    self.result = result
            self.stop.wait(self.interval_s)

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=2)


def write_status(path, status):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def load_camera_calibration(path, frame_size):
    """Load calibration and build undistortion maps for the capture resolution."""
    if not path.is_file():
        return None
    calibration = json.loads(path.read_text(encoding="utf-8"))
    width, height = frame_size
    cal_width = int(calibration["image_width"])
    cal_height = int(calibration["image_height"])
    if (width, height) != (cal_width, cal_height):
        raise ValueError(
            f"Calibration is for {cal_width}x{cal_height}, but camera is {width}x{height}; "
            "use the calibrated resolution or provide matching calibration"
        )
    matrix = np.asarray(calibration["camera_matrix"], dtype=np.float64)
    distortion = np.asarray(calibration["distortion_coefficients"], dtype=np.float64)
    map_x, map_y = cv2.initUndistortRectifyMap(
        matrix, distortion, None, matrix, (width, height), cv2.CV_32FC1
    )
    return {"data": calibration, "matrix": matrix, "map_x": map_x, "map_y": map_y}


def load_work_area(path, frame_size):
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    normalized = data.get("normalized_xyxy")
    if not isinstance(normalized, list) or len(normalized) != 4:
        return None
    width, height = frame_size
    x1, y1, x2, y2 = normalized
    area = (
        max(0, min(width, int(round(x1 * width)))),
        max(0, min(height, int(round(y1 * height)))),
        max(0, min(width, int(round(x2 * width)))),
        max(0, min(height, int(round(y2 * height)))),
    )
    return area if area[2] - area[0] >= 32 and area[3] - area[1] >= 32 else None


def save_work_area(path, area, frame_size, source):
    width, height = frame_size
    x1, y1, x2, y2 = area
    write_status(path, {
        "frame_size": [width, height],
        "xyxy": list(area),
        "normalized_xyxy": [x1 / width, y1 / height, x2 / width, y2 / height],
        "source": source,
    })


def find_white_work_area(frame, board_pose):
    polygon = board_pose.get("board_polygon_px") if board_pose else None
    if polygon is None:
        return None
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    white = ((hsv[:, :, 1] < 90) & (hsv[:, :, 2] > 125)).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(white, 8)
    if count <= 1:
        return None
    paper = max(range(1, count), key=lambda index: stats[index, cv2.CC_STAT_AREA])
    paper_x, paper_y, paper_width, paper_height, paper_area = stats[paper]
    if paper_area < width * height * 0.12:
        return None

    board = np.asarray(polygon, dtype=np.float32)
    board_left, board_right = float(board[:, 0].min()), float(board[:, 0].max())
    paper_left, paper_right = float(paper_x), float(paper_x + paper_width)
    margin = max(8, int(round(min(width, height) * 0.015)))
    left_space = board_left - paper_left
    right_space = paper_right - board_right
    if max(left_space, right_space) < 80:
        return None
    if left_space >= right_space:
        x1, x2 = int(paper_left + margin), int(board_left - margin)
    else:
        x1, x2 = int(board_right + margin), int(paper_right - margin)
    y1 = int(paper_y + margin)
    y2 = int(paper_y + paper_height - margin)
    area = (max(0, x1), max(0, y1), min(width, x2), min(height, y2))
    return area if area[2] - area[0] >= 80 and area[3] - area[1] >= 80 else None


def ball_roi_bounds(box, frame_shape, *, padded=False):
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = (int(round(value)) for value in box)
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    if not padded:
        return x1, y1, x2, y2
    padding = max(3, int(round(max(x2 - x1, y2 - y1) * 0.30)))
    return max(0, x1 - padding), max(0, y1 - padding), min(width, x2 + padding), min(height, y2 + padding)


def expand_ball_box(box, frame_shape, padding_percent):
    """Expand each side by a fraction of its detector-box dimension."""
    x1, y1, x2, y2 = ball_roi_bounds(box, frame_shape)
    if x2 <= x1 or y2 <= y1:
        return x1, y1, x2, y2
    pad_x = int(np.ceil((x2 - x1) * padding_percent / 100))
    pad_y = int(np.ceil((y2 - y1) * padding_percent / 100))
    height, width = frame_shape[:2]
    return max(0, x1 - pad_x), max(0, y1 - pad_y), min(width, x2 + pad_x), min(height, y2 + pad_y)


def fit_ball_circle(crop, center, box_width, box_height):
    """Fit strong, circularly consistent outward edges while excluding soft shadows."""
    expected = (box_width + box_height) / 4.0
    gray = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (3, 3), 0.65).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
    angles = np.arange(64, dtype=np.float32) * (2 * np.pi / 64)
    cosine, sine = np.cos(angles), np.sin(angles)
    radii = np.arange(max(3.0, 0.55 * expected), 2.0 * expected, 0.5, dtype=np.float32)
    mx = (center[0] + radii[:, None] * cosine).astype(np.float32)
    my = (center[1] + radii[:, None] * sine).astype(np.float32)
    dx, dy = cv2.remap(gx, mx, my, cv2.INTER_LINEAR), cv2.remap(gy, mx, my, cv2.INTER_LINEAR)
    radial = dx * cosine + dy * sine
    alignment = radial / (np.hypot(dx, dy) + 1e-5)
    local_peak = np.zeros(radial.shape, dtype=bool)
    local_peak[1:-1] = (radial[1:-1] >= radial[:-2]) & (radial[1:-1] > radial[2:])
    threshold = np.maximum(2.5, np.max(radial, axis=0) * 0.48)
    peaks = local_peak & (radial >= threshold) & (alignment >= .70)
    valid = peaks.any(axis=0)
    if valid.sum() < 28:
        return None
    peak_index = np.argmax(np.where(peaks, radial, -np.inf), axis=0)
    directions = np.flatnonzero(valid)
    points = np.c_[mx[peak_index[valid], directions], my[peak_index[valid], directions]]
    # Surface reflections can produce an inner ring. Use the strongest outward
    # edge on each ray, then reject samples inconsistent with a single circle.
    rng = np.random.default_rng(23)
    triples = np.array([rng.choice(len(points), 3, replace=False) for _ in range(160)])
    triples = points[triples]
    a, b, c = triples[:, 0], triples[:, 1], triples[:, 2]
    determinant = 2 * (a[:, 0] * (b[:, 1] - c[:, 1]) + b[:, 0] * (c[:, 1] - a[:, 1]) + c[:, 0] * (a[:, 1] - b[:, 1]))
    nondegenerate = np.abs(determinant) > 1.0
    a, b, c, determinant = a[nondegenerate], b[nondegenerate], c[nondegenerate], determinant[nondegenerate]
    if not len(a):
        return None
    sa, sb, sc = (p[:, 0]**2 + p[:, 1]**2 for p in (a, b, c))
    cx = (sa * (b[:, 1]-c[:, 1]) + sb * (c[:, 1]-a[:, 1]) + sc * (a[:, 1]-b[:, 1])) / determinant
    cy = (sa * (c[:, 0]-b[:, 0]) + sb * (a[:, 0]-c[:, 0]) + sc * (b[:, 0]-a[:, 0])) / determinant
    rr = np.hypot(a[:, 0]-cx, a[:, 1]-cy)
    candidate = (rr >= expected*.60) & (rr <= expected*1.7) & (np.hypot(cx-center[0], cy-center[1]) <= expected*.7)
    cx, cy, rr = cx[candidate], cy[candidate], rr[candidate]
    if not len(cx):
        return None
    errors = np.abs(np.hypot(points[None, :, 0]-cx[:, None], points[None, :, 1]-cy[:, None])-rr[:, None])
    tolerance = max(1.0, expected*.06)
    support = errors <= tolerance
    score = support.sum(axis=1) - np.minimum(errors, tolerance*2).mean(axis=1)
    best = int(np.argmax(score))
    keep = support[best]
    if keep.sum()<max(24, len(points)*.45):
        return None
    for _ in range(3):
        if keep.sum() < 24:
            return None
        pts = points[keep]
        design = np.c_[2*pts[:, 0], 2*pts[:, 1], np.ones(len(pts))]
        bx, by, constant = np.linalg.lstsq(design, (pts**2).sum(axis=1), rcond=None)[0]
        radius = np.sqrt(max(0, constant+bx*bx+by*by))
        keep = np.abs(np.hypot(points[:, 0]-bx, points[:, 1]-by)-radius)<=tolerance
    if keep.sum()<24 or not .60*expected<=radius<=1.7*expected:
        return None
    if np.hypot(bx-center[0],by-center[1])>expected*.7:
        return None
    if np.median(radial[peak_index[valid], directions][keep]) < 6.0:
        return None
    if bx - radius < 0 or by - radius < 0 or bx + radius >= crop.shape[1] or by + radius >= crop.shape[0]:
        return None
    sectors = np.unique((directions[keep]//8))
    if len(sectors)<4:
        return None
    return float(bx), float(by), float(radius), float(keep.sum()/64)



def segment_ball(frame, box, *, search_box=None, blur_radius=0, preview_images=None,
                 dark_background=False):
    """Measure a circular sphere rim, rejecting soft shadow extensions."""
    x1, y1, x2, y2 = ball_roi_bounds(box, frame.shape)
    full_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    if x2 - x1 < 5 or y2 - y1 < 5:
        return full_mask
    if search_box is None:
        search_box = expand_ball_box(box, frame.shape, DEFAULT_PADDING_PERCENT)
    _, prepared, (left, top, right, bottom) = preprocess_ball_roi(frame, search_box, blur_radius)
    if preview_images is not None:
        preview_images["roi"] = prepared
        preview_images["mask"] = full_mask[top:bottom, left:right]
    center = ((x1 + x2 - 1) / 2 - left, (y1 + y2 - 1) / 2 - top)
    fit_input = cv2.bitwise_not(prepared) if dark_background else prepared
    fit = fit_ball_circle(fit_input, center, x2 - x1, y2 - y1)
    if fit is None:
        return full_mask
    cx, cy, radius, support = fit
    rows, cols = np.ogrid[:prepared.shape[0], :prepared.shape[1]]
    full_mask[top:bottom, left:right] = ((cols - cx)**2 + (rows - cy)**2 <= radius**2).astype(np.uint8) * 255
    return full_mask


def preprocess_ball_roi(frame, search_box, blur_radius=0):
    """Add a background margin and optionally smooth the actual GrabCut input."""
    x1, y1, x2, y2 = ball_roi_bounds(search_box, frame.shape, padded=True)
    roi = frame[y1:y2, x1:x2]
    prepared = roi
    if blur_radius > 0 and roi.size:
        kernel_size = 2 * blur_radius + 1
        prepared = cv2.GaussianBlur(roi, (kernel_size, kernel_size), 0)
    return roi, prepared, (x1, y1, x2, y2)


def measure_ball_diameter(mask, box=None):
    """Measure the area-equivalent diameter of one object's final binary mask."""
    area = cv2.countNonZero(mask)
    if area < 3:
        return 0.0, area
    diameter_px = 2.0 * (area / np.pi) ** 0.5
    return round(diameter_px, 2), area


def round_diameter_mm(diameter):
    whole, fraction = divmod(diameter, 1.0)
    return int(whole) + int(fraction >= 0.5)


def stabilize_ball_diameters(measurements, previous):
    """Match balls by position, then debounce changes to rounded diameters."""
    available = previous.copy()
    tracks = []
    for measurement in measurements:
        raw = measurement["diameter_mm_raw"]
        if raw is None or not np.isfinite(raw) or raw <= 0:
            continue

        x1, y1, x2, y2 = measurement["box_xyxy"]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        max_move = 0.4 * min(x2 - x1, y2 - y1)
        distances = [(cx - t["center"][0]) ** 2 + (cy - t["center"][1]) ** 2 for t in available]
        nearest = min(range(len(distances)), key=distances.__getitem__, default=None)
        if nearest is not None and distances[nearest] <= max_move ** 2:
            track = available.pop(nearest)
        else:
            track = {"samples": [], "shown": round_diameter_mm(raw), "pending": None, "count": 0}

        track["center"] = (cx, cy)
        track["samples"] = (track["samples"] + [raw])[-5:]
        estimate = round_diameter_mm(median(track["samples"]))
        if estimate == track["shown"]:
            track["pending"], track["count"] = None, 0
        elif estimate != track["pending"]:
            track["pending"], track["count"] = estimate, 1
        else:
            track["count"] += 1
            if track["count"] >= 3:
                track["shown"] = estimate
                track["pending"], track["count"] = None, 0
        measurement["diameter_mm"] = track["shown"]
        tracks.append(track)
    return tracks


SIZE_CLASSES = ("small", "medium", "large")
SIZE_LABELS = {"small": "Small", "medium": "Medium", "large": "Large"}
SIZE_COLORS = {"small": (0, 255, 0), "medium": (0, 255, 255), "large": (0, 0, 255)}
SIZE_PENDING_COLOR = (190, 190, 190)


class RelativeBallSizeClassifier:
    """Learn separated diameters from stabilized measurements."""

    MIN_TRACK_SAMPLES = 5
    LEARNING_FRAMES = 12
    CLASS_CONFIRMATION_FRAMES = 3
    SMOOTHING_SAMPLES = 15
    MAX_MISSED_FRAMES = 3
    LEARNING_WINDOW_FRAMES = 60

    def __init__(self, max_ball_mm=12.0, *, sorting=False):
        if not np.isfinite(max_ball_mm) or max_ball_mm <= 0:
            raise ValueError("max_ball_mm must be positive and finite")
        self.max_ball_mm = float(max_ball_mm)
        self.sorting = sorting
        self.generation = 0
        self.reset()

    def reset(self, *, keep_centers=False):
        if not keep_centers:
            self.centers = None
        self.candidates = []
        self.observations = []
        self.recent_tracks = []
        self.frame = 0
        self.generation += 1
        self.sorting_state = 'learning'

    def class_keys(self):
        if self.sorting:
            return tuple(reversed(tuple(SORT_SIZES)[:len(self.centers or [])]))
        return SIZE_CLASSES

    def restore_groups(self, record, ip):
        if not self.sorting or not isinstance(record, dict) or record.get('ip') != ip:
            raise ValueError('请检查上批记录与当前控制器是否匹配。')
        centers = record.get('centers_mm')
        if not isinstance(centers, dict) or not centers or set(centers) != set(tuple(SORT_SIZES)[:len(centers)]):
            raise ValueError('上批尺寸分组缺失或放置位无效。')
        ordered = [centers[key] for key in reversed(tuple(SORT_SIZES)[:len(centers)])]
        if (any(not isinstance(value, (int, float)) or not 0 < value <= self.max_ball_mm for value in ordered)
                or any(left >= right for left, right in zip(ordered, ordered[1:]))):
            raise ValueError('上批直径中心无效。')
        self.reset()
        self.centers = ordered
        self.sorting_state = 'ready'

    @staticmethod
    def _sorting_centers(tracks):
        ordered = sorted(tracks, key=lambda track: track['estimate'])
        groups = [[ordered[0]]]
        for left, right in zip(ordered, ordered[1:]):
            gap = right['estimate'] - left['estimate']
            noise = max(left['noise'], right['noise'])
            if gap > max(.35, 4 * noise):
                groups.append([])
            groups[-1].append(right)
        return [float(median(t['estimate'] for t in group)) for group in groups]

    def _learn_sorting(self, active, frame_count):
        if (not active or len(active) != frame_count
                or any(len(t['samples']) < self.MIN_TRACK_SAMPLES
                       or not 0 < t['estimate'] <= self.max_ball_mm for t in active)):
            self.candidates = []
            self.sorting_state = 'learning'
            return
        sizes = self._sorting_centers(active)
        if len(sizes) > len(SORT_SIZES):
            self.candidates = []
            self.sorting_state = 'too_many_sizes'
            return
        # Match the population and approximate centers across consecutive frames.
        candidate = (frame_count, sizes)
        if self.candidates:
            count, reference = self.candidates[0]
            if (count != frame_count or len(reference) != len(sizes)
                    or any(abs(a - b) > .15 for a, b in zip(reference, sizes))):
                self.candidates = []
        self.candidates.append(candidate)
        self.candidates = self.candidates[-self.LEARNING_FRAMES:]
        self.sorting_state = 'learning'
        if len(self.candidates) < self.LEARNING_FRAMES:
            return
        centers = [float(median(values)) for values in zip(*(entry[1] for entry in self.candidates))]
        if (self.centers is None or len(centers) != len(self.centers)
                or any(abs(a - b) > .15 for a, b in zip(centers, self.centers))):
            self.centers = centers
            self.generation += 1
        self.sorting_state = 'ready'

    def _three_centers(self, tracks):
        stable = sorted(
            (track for track in tracks
             if len(track["samples"]) >= self.MIN_TRACK_SAMPLES
             and 0 < track["estimate"] <= self.max_ball_mm),
            key=lambda track: track["estimate"],
        )
        if len(stable) < 3:
            return None
        # Split at the two strongest size gaps, allowing spatial measurement
        # variation inside one nominal size. Each cut still needs real evidence
        # above the noise floor; one/two noisy sizes cannot supply arbitrary cuts.
        gaps = [right["estimate"] - left["estimate"]
                for left, right in zip(stable, stable[1:])]
        cuts = sorted(sorted(range(len(gaps)), key=gaps.__getitem__, reverse=True)[:2])
        for cut in cuts:
            noise = max(stable[cut]["noise"], stable[cut + 1]["noise"])
            if gaps[cut] <= max(0.35, 4.0 * noise):
                return None
        groups = [stable[:cuts[0] + 1], stable[cuts[0] + 1:cuts[1] + 1], stable[cuts[1] + 1:]]
        centers = [sum(t["estimate"] for t in group) / len(group) for group in groups]
        center_gaps = [centers[1] - centers[0], centers[2] - centers[1]]
        for index, group in enumerate(groups):
            gap = center_gaps[0] if index == 0 else center_gaps[-1] if index == 2 else min(center_gaps)
            uncertainty = max(abs(t["estimate"] - centers[index]) + 2.0 * t["noise"]
                              for t in group)
            if uncertainty > 0.45 * gap:
                return None
        return centers

    def _learn(self, tracks):
        centers = self._three_centers(tracks)
        self.observations = [(frame, values) for frame, values in self.observations
                             if self.frame - frame < self.LEARNING_WINDOW_FRAMES]
        if centers is not None:
            self.observations.append((self.frame, centers))
        if not self.observations:
            self.candidates = []
            return
        # Count coherent three-size observations across brief detection gaps.
        # Never synthesize a third class from observations of fewer sizes.
        reference = self.observations[-1][1]
        gap = min(reference[1] - reference[0], reference[2] - reference[1])
        tolerance = max(0.10, 0.15 * gap)
        self.candidates = [values for _, values in self.observations
                           if max(abs(a - b) for a, b in zip(values, reference)) <= tolerance]
        if len(self.candidates) >= self.LEARNING_FRAMES:
            self.centers = [sum(values) / len(values) for values in zip(*self.candidates)]

    def _assign(self, track):
        if track.get("size_generation") != self.generation:
            track.update(size_generation=self.generation, size_class=None,
                         pending_class=None, pending_class_frames=0)
        if self.centers is None:
            track.update(size_class=None, size_pending_reason="learning_sizes")
            return
        estimate = track["estimate"]
        candidate = None
        reason = "collecting_samples"
        if not 0 < estimate <= self.max_ball_mm:
            reason = "outside_physical_range"
        elif len(track["samples"]) >= 3:
            keys = self.class_keys()
            boundaries = [(a + b) / 2 for a, b in zip(self.centers, self.centers[1:])]
            index = sum(estimate >= boundary for boundary in boundaries)
            previous = track["size_class"]
            if previous is not None:
                old_index = keys.index(previous)
                lower = 0.0
                if old_index > 0:
                    lower = (boundaries[old_index - 1]
                             - 0.05 * (self.centers[old_index] - self.centers[old_index - 1]))
                upper = self.max_ball_mm
                if old_index < len(keys) - 1:
                    upper = (boundaries[old_index]
                             + 0.05 * (self.centers[old_index + 1] - self.centers[old_index]))
                if lower < estimate <= upper:
                    index = old_index
            candidate = keys[index]
            reason = "confirming_class"
        if candidate == track["size_class"]:
            track["pending_class"], track["pending_class_frames"] = None, 0
        elif candidate != track["pending_class"]:
            track["pending_class"], track["pending_class_frames"] = candidate, 1
        else:
            track["pending_class_frames"] += 1
        if track["pending_class_frames"] >= self.CLASS_CONFIRMATION_FRAMES:
            track["size_class"] = candidate
            track["pending_class"], track["pending_class_frames"] = None, 0
        track["size_pending_reason"] = reason if track["size_class"] is None else None

    def update(self, measurements, tracks, *, freeze_groups=False):
        # Diameter tracks follow the valid metric measurements in the same order.
        valid = []
        for measurement in measurements:
            measurement.update(
                size_class=None, size_label="Pending", size_color_bgr=list(SIZE_PENDING_COLOR),
                diameter_mm_smoothed=None, size_pending_reason="metric_unavailable"
                if measurement["diameter_mm_raw"] is None else "invalid_diameter",
            )
            raw = measurement["diameter_mm_raw"]
            if raw is not None and np.isfinite(raw) and raw > 0:
                valid.append(measurement)
        if len(valid) != len(tracks):
            raise ValueError("Diameter tracks must match valid measurements in order")
        self.frame += 1
        available = [track for track in self.recent_tracks
                     if self.frame - track["last_seen"] <= self.MAX_MISSED_FRAMES + 1]
        active = []
        for measurement, diameter_track in zip(valid, tracks):
            cx, cy = diameter_track["center"]
            x1, y1, x2, y2 = measurement["box_xyxy"]
            max_move = 0.4 * min(x2 - x1, y2 - y1)
            distances = [(cx - t["center"][0]) ** 2 + (cy - t["center"][1]) ** 2
                         for t in available]
            nearest = min(range(len(distances)), key=distances.__getitem__, default=None)
            if nearest is not None and distances[nearest] <= max_move ** 2:
                track = available.pop(nearest)
            else:
                track = {"samples": []}
            track.update(center=(cx, cy), last_seen=self.frame)
            track["samples"] = (track["samples"] + [measurement["diameter_mm_raw"]])[-self.SMOOTHING_SAMPLES:]
            active.append(track)
        self.recent_tracks = active + available
        for track in active:
            track["estimate"] = float(median(track["samples"]))
            track["noise"] = max(0.02, 1.4826 * median(
                [abs(value - track["estimate"]) for value in track["samples"]],
            ))
        if self.sorting:
            if freeze_groups:
                self.sorting_state = 'ready' if self.centers is not None else 'learning'
            else:
                self._learn_sorting(active, len(measurements))
        elif self.centers is None:
            self._learn(active)
        for measurement, track in zip(valid, active):
            self._assign(track)
            size_class = track["size_class"]
            label, color = SIZE_LABELS.get(size_class, 'Pending'), SIZE_COLORS.get(size_class, SIZE_PENDING_COLOR)
            if self.sorting:
                if self.sorting_state == 'ready' and size_class in SORT_SIZES:
                    _, label, color = SORT_SIZES[size_class]
                else:
                    size_class, label, color = None, 'Pending', SIZE_PENDING_COLOR
            measurement.update(
                diameter_mm_smoothed=round(track["estimate"], 4),
                size_class=size_class, size_label=label,
                size_pending_reason=track["size_pending_reason"],
                size_color_bgr=list(color),
            )

    def status(self):
        return {
            "state": self.sorting_state if self.sorting else ("ready" if self.centers is not None else "learning"),
            "centers_mm": dict(zip(self.class_keys(), self.centers or [])),
            "stable_frames": len(self.candidates),
            "required_stable_frames": self.LEARNING_FRAMES,
            "minimum_track_samples": self.MIN_TRACK_SAMPLES,
            "smoothing_samples": self.SMOOTHING_SAMPLES,
            "max_missed_frames": self.MAX_MISSED_FRAMES,
            "learning_window_frames": self.LEARNING_WINDOW_FRAMES,
            "reset_key": "C",
            "max_ball_mm": self.max_ball_mm,
            "decision_boundaries_mm": [(a + b) / 2 for a, b in zip(self.centers, self.centers[1:])]
            if self.centers is not None else [],
        }


def draw_size_class_legend(view, classifier):
    for x, size_class in zip((12, 112, 242), SIZE_CLASSES):
        cv2.putText(view, SIZE_LABELS[size_class], (x, 79),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, SIZE_COLORS[size_class], 1, cv2.LINE_AA)
    if classifier.centers is None:
        text = f"Learning {len(classifier.candidates)}/{classifier.LEARNING_FRAMES}: show all 3 sizes"
    else:
        text = "Ready S/M/L: " + " / ".join(f"{value:.2f}" for value in classifier.centers) + " mm"
    cv2.putText(view, text, (335, 79), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (220, 220, 220), 1, cv2.LINE_AA)


def measure_sphere_on_plane(mask, box, board_pose, camera_matrix):
    """Estimate a sphere resting on a known plane from its apparent diameter."""
    if not board_pose or not board_pose.get("valid") or not board_pose.get("metric_enabled"):
        return None
    diameter_px, _ = measure_ball_diameter(mask)
    if diameter_px < 3:
        return None

    left, top, width, height = cv2.boundingRect(mask)
    moments = cv2.moments(mask[top:top + height, left:left + width], binaryImage=True)
    u = left + moments["m10"] / moments["m00"]
    v = top + moments["m01"] / moments["m00"]
    pixel = np.array([u, v, 1.0], dtype=np.float64)
    ray = np.linalg.inv(camera_matrix) @ pixel
    normal = np.asarray(board_pose["normal_camera"], dtype=np.float64)
    normal_dot_ray = float(normal @ ray)
    focal = float(np.sqrt(camera_matrix[0, 0] * camera_matrix[1, 1]))
    if normal_dot_ray <= 1e-6:
        return None

    # For a sphere tangent to the board, its center is radius units toward
    # the camera from the plane; apparent diameter supplies the missing scale.
    a = 2.0 * focal * normal_dot_ray
    radius_mm = diameter_px * board_pose["plane_distance_mm"] / (a + diameter_px)
    center_depth_mm = board_pose["plane_distance_mm"] - radius_mm
    ray_scale = center_depth_mm / normal_dot_ray
    center_camera = ray * ray_scale
    if radius_mm <= 0 or center_depth_mm <= 0 or not np.all(np.isfinite(center_camera)):
        return None
    diameter_mm_raw = 2.0 * radius_mm
    return {
        "diameter_mm": round_diameter_mm(diameter_mm_raw),
        "diameter_mm_raw": diameter_mm_raw,
        "center_camera_mm": [round(float(value), 2) for value in center_camera],
        "center_pixel": [round(float(u), 2), round(float(v), 2)],
        "diameter_measurement_px": round(diameter_px, 2),
    }


def draw_ball_measurement(view, measurement):
    row_index = measurement["ball_index"]
    identity = measurement.get("track_id", row_index)
    size_label = measurement.get("size_label", "Pending")
    color = tuple(measurement.get("size_color_bgr", SIZE_PENDING_COLOR))
    held = not measurement.get("measurement_valid", True)
    center = measurement["center_camera_mm"]
    if held:
        diameter = "--"
        source = f"Hold {measurement['observation_age_seconds']:.2f}s"
        coordinates = "XYZ: no measurement this frame"
    else:
        diameter_mm, diameter_px = measurement["diameter_mm"], measurement["diameter_px"]
        diameter = f"{diameter_px:.1f}px/{diameter_mm}mm" if diameter_mm is not None else f"{diameter_px:.1f}px"
        source = "Tracked" if measurement.get("tracking_state") == "recovered" else f"conf={measurement['score']:.3f}"
        if center is None:
            coordinates = "XYZ: waiting for board"
        else:
            x, y, z = center
            coordinates = f"X={x:+.2f}  Y={y:+.2f}  Z={z:.2f} mm"
    label = f"Ball {identity} {size_label} {source}  D={diameter}"
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.55
    lines = [label, coordinates]
    if "center_base_mm" in measurement:
        lines[1] = "Cam   " + coordinates
        base = measurement.get("center_base_display_mm", measurement["center_base_mm"])
        lines.append("Base  --" if base is None else
                     f"Base  X={base[0]:+.1f}  Y={base[1]:+.1f}  Z={base[2]:+.1f} mm")
    text_width = max(cv2.getTextSize(line, font, scale, 1)[0][0] for line in lines)
    left, top = 12, 114 + (row_index - 1) * (22 * len(lines) + 10)
    bottom = top + 22 * (len(lines) - 1) + 6
    if bottom >= view.shape[0]:
        return
    cv2.rectangle(view, (left - 2, top - 17), (left + text_width + 2, bottom), (25, 25, 25), -1)
    for i, line in enumerate(lines):
        cv2.putText(view, line, (left, top + 22 * i), font, scale, color, 1, cv2.LINE_AA)


def ball_boxes_are_duplicates(box, other):
    x1, y1, x2, y2 = box
    u1, v1, u2, v2 = other
    overlap_width = min(x2, u2) - max(x1, u1)
    overlap_height = min(y2, v2) - max(y1, v1)
    if overlap_width <= 0 or overlap_height <= 0:
        return False

    dx = (x1 + x2 - u1 - u2) / 2
    dy = (y1 + y2 - v1 - v2) / 2
    other_min_side = min(u2 - u1, v2 - v1)
    radius_sum = (min(x2 - x1, y2 - y1) + other_min_side) / 2
    if dx * dx + dy * dy > (0.6 * radius_sum) ** 2:
        return False

    overlap = overlap_width * overlap_height
    area = (x2 - x1) * (y2 - y1)
    other_area = (u2 - u1) * (v2 - v1)
    # A smaller prediction can be inside another even with a low IoU.
    return (overlap >= 0.45 * (area + other_area - overlap)
            or overlap >= 0.5 * min(area, other_area))


def deduplicate_ball_boxes(boxes, scores):
    """Keep the highest-confidence detection among boxes for the same ball."""
    if len(boxes) < 2:
        return boxes, scores

    keep = []
    for index in sorted(range(len(boxes)), key=scores.__getitem__, reverse=True):
        if not any(ball_boxes_are_duplicates(boxes[index], boxes[other]) for other in keep):
            keep.append(index)
    return [boxes[i] for i in keep], [scores[i] for i in keep]


def max_ball_box_size_px(box, board_pose, camera_matrix, diameter_mm):
    """Project a sphere resting on the board into the current capture resolution."""
    x1, y1, x2, y2 = box
    pixel = np.array([(x1 + x2) / 2, (y1 + y2) / 2, 1.0])
    ray = np.linalg.solve(camera_matrix, pixel)
    normal_dot_ray = float(np.dot(board_pose["normal_camera"], ray))
    normal_distance = board_pose["plane_distance_mm"] - diameter_mm / 2
    if normal_dot_ray <= 0 or normal_distance <= 0:
        return 0.0
    focal = max(camera_matrix[0, 0], camera_matrix[1, 1])
    # Allow for perspective and localization slack in the detector's box.
    return 1.15 * focal * diameter_mm * normal_dot_ray / normal_distance


def suppress_nearby_shadow_candidates(boxes, scores, board_pose, camera_matrix,
                                     max_ball_diameter_mm):
    if not board_pose or not board_pose.get("valid") or len(boxes) < 2:
        return boxes, scores

    retained = []
    for index in sorted(range(len(boxes)), key=scores.__getitem__, reverse=True):
        box = boxes[index]
        x1, y1, x2, y2 = box
        area = (x2 - x1) * (y2 - y1)
        center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
        shadow = False
        for other_index in retained:
            other = boxes[other_index]
            if scores[index] > 0.3 * scores[other_index]:
                continue
            ox1, oy1, ox2, oy2 = other
            other_area = (ox2 - ox1) * (oy2 - oy1)
            overlap = max(0, min(x2, ox2) - max(x1, ox1)) * max(
                0, min(y2, oy2) - max(y1, oy1)
            )
            if overlap < 0.25 * min(area, other_area) or area < 1.25 * other_area:
                continue
            other_center_x, other_center_y = (ox1 + ox2) / 2, (oy1 + oy2) / 2
            center_distance = np.hypot(center_x - other_center_x, center_y - other_center_y)
            ball_size = max_ball_box_size_px(
                other, board_pose, camera_matrix, max_ball_diameter_mm,
            )
            if center_distance <= 0.45 * ball_size:
                shadow = True
                break
        if not shadow:
            retained.append(index)
    return [boxes[i] for i in retained], [scores[i] for i in retained]


def minimum_ball_box_size_px(box, board_pose, camera_matrix, diameter_mm):
    x1, y1, x2, y2 = box
    pixel = np.array([(x1 + x2) / 2, (y1 + y2) / 2, 1.0])
    ray = np.linalg.solve(camera_matrix, pixel)
    normal_dot_ray = float(np.dot(board_pose["normal_camera"], ray))
    normal_distance = board_pose["plane_distance_mm"] - diameter_mm / 2
    if normal_dot_ray <= 0 or normal_distance <= 0:
        return float("inf")
    focal = max(camera_matrix[0, 0], camera_matrix[1, 1])
    return 0.68 * focal * diameter_mm * normal_dot_ray / normal_distance


def background_fraction(frame, box, *, dark):
    x1, y1, x2, y2 = map(int, map(round, box))
    padding = max(5, int(round(max(x2 - x1, y2 - y1) * 0.8)))
    left, top = max(0, x1 - padding), max(0, y1 - padding)
    right, bottom = min(frame.shape[1], x2 + padding), min(frame.shape[0], y2 + padding)
    patch = frame[top:bottom, left:right]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    rows, columns = np.indices(patch.shape[:2])
    inside_box = (
        (columns + left >= x1) & (columns + left < x2)
        & (rows + top >= y1) & (rows + top < y2)
    )
    ring = ~inside_box
    if not np.any(ring):
        return 0.0
    intensity = hsv[:, :, 2]
    background = intensity <= 100 if dark else (intensity >= 135) & (hsv[:, :, 1] <= 100)
    return float(np.count_nonzero(background & ring) / np.count_nonzero(ring))


def is_dark_work_area(image):
    # The user-selected region may include a little white paper at the edge.
    samples = image[::4, ::4]
    return float(np.median(samples.max(axis=2))) <= 95


def has_steel_highlight(frame, box, min_contrast=30.0, min_highlight_fraction=0.04):
    x1, y1, x2, y2 = map(int, map(round, box))
    inset_x, inset_y = max(1, (x2 - x1) // 10), max(1, (y2 - y1) // 10)
    x1, x2 = max(0, x1 + inset_x), min(frame.shape[1], x2 - inset_x)
    y1, y2 = max(0, y1 + inset_y), min(frame.shape[0], y2 - inset_y)
    if x2 <= x1 or y2 <= y1:
        return False
    gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    median = float(np.median(gray))
    contrast = float(np.percentile(gray, 90)) - median
    highlight_fraction = float(np.mean(gray >= median + 40))
    return contrast >= min_contrast and highlight_fraction >= min_highlight_fraction


def detection_is_in_work_area(box, frame, work_area, board_pose,
                              min_size=10.0, max_size=60.0, min_background_fraction=0.60,
                              *, dark_background=False):
    x1, y1, x2, y2 = map(float, box)
    area_x1, area_y1, area_x2, area_y2 = work_area
    if x1 < area_x1 or y1 < area_y1 or x2 > area_x2 or y2 > area_y2:
        return False
    width, height = x2 - x1, y2 - y1
    if min(width, height) < min_size or max(width, height) > max_size:
        return False
    if max(width, height) / max(min(width, height), 1e-6) > 1.7:
        return False
    center = ((x1 + x2) / 2, (y1 + y2) / 2)
    polygon = board_pose.get("board_polygon_px") if board_pose else None
    if polygon is not None and cv2.pointPolygonTest(
        np.asarray(polygon, dtype=np.float32), center, False
    ) >= 0:
        return False
    return (background_fraction(frame, box, dark=dark_background) >= min_background_fraction
            and has_steel_highlight(frame, box))


def predict_work_area(model, image, area, imgsz, confidence, device, half):
    result = model.predict(image, imgsz=imgsz, conf=confidence, iou=0.5,
                           device=device, half=half, verbose=False)[0]
    x, y = area[:2]
    boxes = (result.boxes.xyxy.cpu().numpy() + [x, y, x, y]).tolist()
    return boxes, result.boxes.conf.cpu().tolist(), result.speed.get('inference')


def filter_work_area_boxes(boxes, scores, frame, area, board, matrix,
                           pixel_scale, max_ball_mm, dark_background):
    filtered_boxes, filtered_scores = [], []
    for box, score in zip(boxes, scores):
        if board.get('valid'):
            min_size = minimum_ball_box_size_px(box, board, matrix, 3.0 if dark_background else 5.0)
            max_size = max_ball_box_size_px(box, board, matrix, max_ball_mm)
        else:
            min_size = (3.5 if dark_background else 5.0) * pixel_scale
            max_size = 60.0 * pixel_scale
        if detection_is_in_work_area(box, frame, area, board, min_size=min_size,
                                     max_size=max_size, dark_background=dark_background):
            filtered_boxes.append(box)
            filtered_scores.append(score)
    return filtered_boxes, filtered_scores


def ball_proposals(tracker, frame, boxes, scores, now, fallback_boxes, fallback_scores):
    proposals = tracker.proposals(frame, boxes, scores, now)
    direct_count = len(boxes)
    fallback = (dict(box=box, score=score, source='yolo_original', track_hint=None)
                for box, score in zip(fallback_boxes, fallback_scores))
    yield from proposals[:direct_count]
    yield from fallback
    yield from proposals[direct_count:]


def make_roi_preview(roi, prepared, mask, box, diameter_px):
    """Build a compact original / preprocessed / segmented ROI diagnostic image."""
    if roi.size == 0:
        return None
    x1, y1, x2, y2 = box
    binary = mask[y1:y2, x1:x2]
    if binary.size == 0:
        return None
    display_h = max(100, roi.shape[0] * 5)
    display_w = max(100, roi.shape[1] * 5)
    original_panel = cv2.resize(roi, (display_w, display_h), interpolation=cv2.INTER_NEAREST)
    prepared_panel = cv2.resize(prepared, (display_w, display_h), interpolation=cv2.INTER_NEAREST)
    mask_panel = cv2.resize(binary, (display_w, display_h), interpolation=cv2.INTER_NEAREST)
    mask_panel = cv2.cvtColor(mask_panel, cv2.COLOR_GRAY2BGR)
    cv2.putText(mask_panel, f"D={diameter_px:.2f}px", (4, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
    return np.hstack((original_panel, prepared_panel, mask_panel))


def arrange_preview_windows():
    windows = (WINDOW, "Camera - Original", "Segmentation - Input ROI", "Measurement - Mask")
    for index, name in enumerate(windows):
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        width, height = (520, 390) if index < 2 else (420, 270)
        if name == WINDOW:
            cv2.createTrackbar(PADDING_CONTROL, WINDOW, DEFAULT_PADDING_PERCENT, 35, lambda _: None)
            cv2.createTrackbar(BLUR_CONTROL, WINDOW, 0, 3, lambda _: None)
        cv2.resizeWindow(name, width, height)
        cv2.moveWindow(name, 16 + 570 * (index % 2), 24 + 510 * (index // 2))


def fit_preview_image(image):
    """Preview the input and mask at the same scale without stretching pixels."""
    height, width = image.shape[:2]
    scale = min(420 / width, 270 / height)
    scaled = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                        interpolation=cv2.INTER_NEAREST)
    pad_y, pad_x = 270 - scaled.shape[0], 420 - scaled.shape[1]
    return cv2.copyMakeBorder(scaled, pad_y // 2, pad_y - pad_y // 2,
                              pad_x // 2, pad_x - pad_x // 2, cv2.BORDER_CONSTANT)


def show_preview_windows(result, original, preview_images):
    cv2.imshow(WINDOW, result)
    cv2.imshow("Camera - Original", original)
    for key, title, message in (
        ("roi", "Segmentation - Input ROI", "No ROI this frame"),
        ("mask", "Measurement - Mask", "No mask this frame"),
    ):
        image = preview_images.get(key)
        if image is None:
            panel = np.zeros((270, 420), dtype=np.uint8)
            cv2.putText(panel, message, (20, 140), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, 180, 1, cv2.LINE_AA)
        else:
            panel = fit_preview_image(image)
        cv2.imshow(title, panel)


def main():
    # Hand-eye calibration shares LatestFrame without loading the detection model stack.
    import torch
    from ultralytics import YOLO

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handeye", type=Path, help="手眼标定 JSON，指定时只读 JAKA 位姿并显示基座坐标")
    parser.add_argument("--pick-panel", action="store_true", help="显示钢珠视觉与夹取控制界面")
    parser.add_argument("--ip", default="10.5.5.100", help="JAKA 控制器地址")
    parser.add_argument("--sdk", default=os.getenv("JAKA_SDK_DIR"), help="JAKA SDK 的 python3 目录")
    parser.add_argument("--camera", type=int, default=None)
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--width", type=int, default=1280, help="USB camera capture width")
    parser.add_argument("--height", type=int, default=960, help="USB camera capture height")
    parser.add_argument("--imgsz", type=int,
                        help="YOLO inference size for the cropped work area (default: 768)")
    parser.add_argument("--board-conf", type=float, default=0.005,
                        help="confidence threshold for balls on a confirmed measurement board")
    parser.add_argument("--max-ball-mm", type=float, default=12.0,
                        help="largest nominal ball diameter for the board's box-size filter")
    args = parser.parse_args()
    if args.pick_panel and not args.handeye:
        parser.error("--pick-panel 需要 --handeye 提供手眼标定文件")
    if not np.isfinite(args.max_ball_mm) or args.max_ball_mm <= 0:
        parser.error("--max-ball-mm must be a positive finite number")
    runtime = ROOT / "runtime"
    runtime.mkdir(exist_ok=True)
    status_path = runtime / "status.json"
    status = {
        "pid": os.getpid(), "state": "starting",
        "coordinate_system": {
            "frame": "camera", "origin": "optical_center", "point": "sphere_center",
            "unit": "mm", "axes": {"x": "right", "y": "down", "z": "forward"},
        },
    }
    write_status(status_path, status)
    camera = None
    base_reader = None
    panel = None
    try:
        from pygrabber.dshow_graph import FilterGraph

        devices = FilterGraph().get_input_devices()
        camera_index = args.camera
        if camera_index is None:
            candidates = [i for i, name in enumerate(devices) if "usb camera" in name.lower()]
            if len(candidates) != 1:
                raise RuntimeError(f"Select a camera using --camera INDEX; devices: {devices!r}")
            camera_index = candidates[0]
        model_path = ROOT / "原始模型文件" / "best(1).pt"
        device = 0 if torch.cuda.is_available() else "cpu"
        half = torch.cuda.is_available()
        camera = LatestFrame(camera_index, args.width, args.height)
        width, height = camera.configured_frame_size
        pixel_scale = width / 640
        imgsz = args.imgsz if args.imgsz is not None else 768
        calibration_name = "calibration.json" if (width, height) == (640, 480) else f"calibration_{width}x{height}.json"
        calibration_path = ROOT / "相机标定" / calibration_name
        calibration = load_camera_calibration(calibration_path, (width, height))
        if calibration is None:
            raise FileNotFoundError(f"Camera calibration not found: {calibration_path}")
        model = YOLO(str(model_path))
        model.predict(
            source=np.zeros((height, width, 3), dtype=np.uint8),
            imgsz=imgsz, device=device, half=half, verbose=False,
        )
        board_config_path = ROOT / "相机标定" / "measurement_board.json"
        board_pose = ChessboardPose(board_config_path, calibration, interval_s=None if args.handeye else 0.2)
        cols, rows = board_pose.config["inner_corners"]
        board_spec = f"{cols}x{rows} / {board_pose.config['square_size_mm']:g} mm"
        if args.handeye:
            from jaka_coordinates import BaseCoordinates, BaseDisplay, add_base_centers, load_handeye
            from jaka_handeye import DEFAULT_SDK
            tool_camera, validation = load_handeye(
                args.handeye, calibration["data"], devices[camera_index], args.ip)
            base_reader = BaseCoordinates.connect(args.sdk or DEFAULT_SDK, args.ip, tool_camera)
            base_display = BaseDisplay()
            status["handeye"] = {"file": str(args.handeye.resolve()), "validation": validation,
                                 "frame": "JAKA base", "unit": "mm", "ip": args.ip}
            print("JAKA 只读模式，独立验证组数", len((validation or {}).get("errors_mm_deg", [])), flush=True)
        work_area_path = runtime / ("work_area_base.json" if args.handeye else "work_area.json")
        work_area = load_work_area(work_area_path, (width, height))
        work_area_source = "saved" if work_area else None
        if args.pick_panel:
            from jaka_pick_panel import LAST_GROUPS, PickPanel
            panel = PickPanel(base_reader.robot, args.ip)
        else:
            arrange_preview_windows()
        status.update({"camera_index": camera_index, "camera_name": devices[camera_index],
                       "model": str(model_path), "classes": model.names,
                       "device": str(device), "half_precision": half,
                       "imgsz": imgsz, "confidence_threshold": args.conf,
                       "board_confidence_threshold": args.board_conf,
                       "max_ball_mm": args.max_ball_mm,
                       "requested_camera_size": [args.width, args.height],
                       "configured_camera_size": camera.configured_frame_size,
                       "reported_camera_fps": camera.reported_fps,
                       "calibration_file": str(calibration_path) if calibration else None,
                       "calibration_rms_px": calibration["data"].get("heldout_rms_px"),
                       "calibration_resolution_transfer": calibration["data"].get("resolution_transfer"),
                       "measurement_board_config": str(board_config_path),
                       "measurement_board_inner_corners": board_pose.config["inner_corners"],
                       "measurement_board_square_size_mm": board_pose.config["square_size_mm"],
                       "measurement_board_config_confirmed": bool(board_pose.config.get("confirmed", False)),
                        "work_area_file": str(work_area_path),
                        "work_area_xyxy": list(work_area) if work_area else None,
                       "metric_diameter_enabled": bool(board_pose.config.get("confirmed", False))})
        print(json.dumps(status, ensure_ascii=False), flush=True)
        previous_sequence = -1
        diameter_tracks = []
        size_classifier = RelativeBallSizeClassifier(max_ball_mm=args.max_ball_mm, sorting=args.pick_panel)
        ball_tracker = TemporalBallTracker()
        previous_preprocessing = None
        last_board_submitted_sequence = -6
        processed = 0
        last_report = time.monotonic()
        last_frame_time = last_report
        fps = 0.0
        started = last_report
        while True:
            if panel is not None:
                panel.pump()
                if panel.closed:
                    break
                if panel.restore_requested:
                    panel.restore_requested = False
                    try:
                        record = json.loads(LAST_GROUPS.read_text(encoding='utf-8'))
                        size_classifier.restore_groups(record, args.ip)
                        panel.keep_failed_groups = True
                        diameter_tracks = []
                        ball_tracker.reset()
                        panel.state.set('已恢复上批分组，等待新画面。请核对放置位后重新锁定。')
                    except (OSError, ValueError) as exc:
                        panel.state.set(f'无法恢复分组。{exc}')
                if panel.regroup_requested:
                    size_classifier.reset()
                    diameter_tracks = []
                    ball_tracker.reset()
                    panel.regroup_requested = False
                if panel.cycle is not None:
                    base_reader.history.clear()
                    base_display = BaseDisplay()
                    # Do not publish old coordinates as live while the arm moves.
                    if status["state"] != "picking":
                        status.update(state="picking", base_pose=None, ball_measurements=[], ball_count=0)
                        write_status(status_path, status)
                        ball_tracker.reset()
                        size_classifier.reset(keep_centers=panel.freeze_sort_groups)
                        diameter_tracks = []
                    time.sleep(.006)
                    continue
            preview_images = {}
            frame, sequence, updated = camera.get()
            now = time.monotonic()
            if now - updated > 5:
                raise RuntimeError("USB camera stopped returning frames for 5 seconds")
            if sequence == previous_sequence or frame is None:
                if panel is None and cv2.waitKey(1) & 0xFF in (27, ord("q"), ord("Q")):
                    break
                time.sleep(0.002)
                continue
            previous_sequence = sequence
            if base_reader:
                base_camera, pose_state, pose_error = base_reader.sample(updated)
            if calibration is not None:
                frame = cv2.remap(
                    frame, calibration["map_x"], calibration["map_y"],
                    interpolation=cv2.INTER_LINEAR,
                )
            if base_reader:
                current_board_pose = board_pose.estimate(frame, sequence)
            else:
                if sequence - last_board_submitted_sequence >= 6:
                    board_pose.submit(frame, sequence)
                    last_board_submitted_sequence = sequence
                current_board_pose = board_pose.get()
            if work_area is None:
                work_area = find_white_work_area(frame, current_board_pose)
                if work_area is not None:
                    work_area_source = "auto-white-paper"
                    save_work_area(work_area_path, work_area, (width, height), work_area_source)
            use_board_conf = bool(
                current_board_pose.get("valid") and current_board_pose.get("metric_enabled")
            )
            detection_conf = args.board_conf if use_board_conf else args.conf
            boxes, scores = [], []
            fallback_boxes, fallback_scores = [], []
            inference_ms = None
            dark_background = False
            if work_area is not None:
                area_x1, area_y1, area_x2, area_y2 = work_area
                work_image = frame[area_y1:area_y2, area_x1:area_x2]
                dark_background = work_area_source != "auto-white-paper" and is_dark_work_area(work_image)
                detection_image = work_image
                if dark_background:
                    # Inversion gives the bright rim on a dark surface the polarity used on white paper.
                    detection_image = cv2.bitwise_not(work_image)
                    # A valid board gives the size filter a physical scale.
                    # Keep weaker proposals for the existing rim fit in that case.
                    detection_conf = args.board_conf if use_board_conf else max(0.025, args.board_conf)
                boxes, scores, inference_ms = predict_work_area(
                    model, detection_image, work_area, imgsz, detection_conf, device, half)
                if dark_background:
                    # Only add same-frame candidates. The original image can give better
                    # boxes when the inverted image misses a reflective sphere.
                    fallback_boxes, fallback_scores, fallback_ms = predict_work_area(
                        model, work_image, work_area, imgsz, max(0.04, detection_conf), device, half)
                    if inference_ms is not None and fallback_ms is not None:
                        inference_ms += fallback_ms
            processed += 1
            now = time.monotonic()
            instantaneous = 1 / max(now - last_frame_time, 1e-6)
            fps = instantaneous if not fps else fps * 0.9 + instantaneous * 0.1
            last_frame_time = now
            if work_area is not None:
                filters = (frame, work_area, current_board_pose, calibration['matrix'],
                           pixel_scale, args.max_ball_mm, dark_background)
                boxes, scores = filter_work_area_boxes(boxes, scores, *filters)
                fallback_boxes, fallback_scores = filter_work_area_boxes(fallback_boxes, fallback_scores, *filters)
            candidate_count = len(boxes)
            boxes, scores = deduplicate_ball_boxes(boxes, scores)
            before_shadow_filter = len(boxes)
            boxes, scores = suppress_nearby_shadow_candidates(
                boxes, scores, current_board_pose, calibration["matrix"], args.max_ball_mm,
            )
            shadow_boxes_removed = before_shadow_filter - len(boxes)
            duplicate_count = candidate_count - len(boxes)
            if panel is not None:
                padding_percent, blur_radius = panel.padding.get(), panel.blur.get()
            elif cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            else:
                padding_percent = cv2.getTrackbarPos(PADDING_CONTROL, WINDOW)
                blur_radius = cv2.getTrackbarPos(BLUR_CONTROL, WINDOW)
            preprocessing = (padding_percent, blur_radius)
            if preprocessing != previous_preprocessing:
                diameter_tracks = []
                size_classifier.reset(keep_centers=panel is not None and panel.freeze_sort_groups)
                ball_tracker.reset()
                previous_preprocessing = preprocessing
            mask = np.zeros(frame.shape[:2], dtype="uint8")
            measurements = []
            ball_contours = []
            object_masks = []
            rim_fit_rejections = 0
            mask_duplicates_removed = 0
            for candidate in ball_proposals(ball_tracker, frame, boxes, scores, now,
                                            fallback_boxes, fallback_scores):
                box, score = candidate["box"], candidate["score"]
                if candidate['source'] == 'yolo_original' and any(
                    box[0] <= m['center_pixel'][0] <= box[2] and box[1] <= m['center_pixel'][1] <= box[3]
                    for m in measurements
                ):
                    continue
                if candidate["source"] == "local_recovery":
                    if ball_tracker.already_measured(measurements, candidate["track_hint"]):
                        continue
                    max_size = max_ball_box_size_px(
                        box, current_board_pose, calibration["matrix"], args.max_ball_mm,
                    ) if current_board_pose.get("valid") else 60.0 * pixel_scale
                    if work_area is None or not detection_is_in_work_area(
                            box, frame, work_area, current_board_pose,
                            min_size=(3.5 if dark_background else 5.0) * pixel_scale,
                            max_size=max_size, dark_background=dark_background):
                        continue
                search_box = expand_ball_box(box, frame.shape, padding_percent)
                object_preview = {} if not measurements else None
                object_mask = segment_ball(
                    frame, box, search_box=search_box, blur_radius=blur_radius,
                    preview_images=object_preview, dark_background=dark_background,
                )
                diameter_px, area_px = measure_ball_diameter(object_mask)
                if area_px < 3:
                    rim_fit_rejections += 1
                    continue
                overlaps_existing_ball = any(
                    cv2.countNonZero(cv2.bitwise_and(object_mask, previous_mask))
                    >= 0.65 * min(area_px, measurements[i]["mask_area_px"])
                    for i, previous_mask in enumerate(object_masks)
                )
                if overlaps_existing_ball:
                    mask_duplicates_removed += 1
                    continue
                if object_preview is not None:
                    preview_images.update(object_preview)
                mask_left, mask_top, mask_width, mask_height = cv2.boundingRect(object_mask)
                if candidate["source"] == "local_recovery" and not ball_tracker.recovery_is_consistent(
                        {"diameter_px": diameter_px, "center_pixel":
                         [mask_left + (mask_width - 1) / 2, mask_top + (mask_height - 1) / 2]},
                        candidate["track_hint"]):
                    continue
                search_box = (
                    min(search_box[0], mask_left), min(search_box[1], mask_top),
                    max(search_box[2], mask_left + mask_width),
                    max(search_box[3], mask_top + mask_height),
                )
                object_masks.append(object_mask)
                roi_bounds = tuple(int(round(value)) for value in box)
                physical = measure_sphere_on_plane(
                    object_mask, box, current_board_pose, calibration["matrix"]
                )
                measurements.append({
                    "ball_index": len(measurements) + 1,
                    "frame_sequence": sequence,
                    "detection_source": candidate["source"],
                    "recovery_track_id": candidate["track_hint"],
                    "segmentation_method": "circular_image_edges",
                    "box_xyxy": [round(float(v), 2) for v in box],
                    "segmentation_box_xyxy": list(search_box),
                    "score": round(float(score), 4),
                    "roi_size_px": [max(0, roi_bounds[2] - roi_bounds[0]),
                                    max(0, roi_bounds[3] - roi_bounds[1])],
                    "mask_area_px": area_px,
                    "diameter_px": diameter_px,
                    "diameter_mm": physical["diameter_mm"] if physical else None,
                    "diameter_mm_raw": physical["diameter_mm_raw"] if physical else None,
                    "center_camera_mm": physical["center_camera_mm"] if physical else None,
                    "center_pixel": physical["center_pixel"] if physical else
                    [mask_left + (mask_width - 1) / 2, mask_top + (mask_height - 1) / 2],
                    "board_pose_sequence": current_board_pose.get("sequence"),
                })
                contours, _ = cv2.findContours(object_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                ball_contours.append(contours)
            duplicate_count += mask_duplicates_removed
            measurements, object_masks, ball_contours = ball_tracker.update(
                measurements, object_masks, ball_contours, frame, now,
            )
            boxes = [item["box_xyxy"] for item in measurements]
            scores = [item["score"] for item in measurements]
            for object_mask in object_masks:
                cv2.bitwise_or(mask, object_mask, dst=mask)
            diameter_tracks = stabilize_ball_diameters(measurements, diameter_tracks)
            size_classifier.update(measurements, diameter_tracks,
                                   freeze_groups=panel is not None and panel.freeze_sort_groups)
            ball_tracker.remember_classes(measurements)
            if base_reader:
                add_base_centers(measurements, base_camera, sequence)
                base_display.update(measurements, base_camera, updated)
                status["base_pose"] = {"sequence": sequence, "state": pose_state, "error": pose_error,
                                       "T_base_camera": base_camera.tolist() if base_camera is not None else None}
            overlay = frame.copy()
            overlay[mask > 0] = (0, 180, 255)
            view = cv2.addWeighted(overlay, 0.42, frame, 0.58, 0)
            if work_area is not None:
                cv2.rectangle(view, work_area[:2], (work_area[2] - 1, work_area[3] - 1),
                              (255, 0, 255), 2)
            polygon = current_board_pose.get("board_polygon_px") if current_board_pose.get("valid") else None
            if polygon is not None:
                cv2.polylines(view, [np.asarray(polygon, dtype=np.int32)], True, (255, 120, 0), 2)
            for (box, score, measurement), contours in zip(zip(boxes, scores, measurements), ball_contours):
                x1, y1, x2, y2 = map(lambda v: int(round(v)), measurement["display_box_xyxy"])
                state_label = " hold" if measurement["tracking_state"] == "held" else ""
                color = tuple(measurement["size_color_bgr"])
                cv2.drawContours(view, contours, -1, color, 1)
                cv2.rectangle(view, (x1, y1), (x2 - 1, y2 - 1), color, 2)
                cv2.putText(view, f"#{measurement['track_id']} {measurement['size_label']}{state_label}",
                            (max(0, x1), max(14 if panel is not None else 108, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                cv2.drawMarker(view, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 12, 1)
            surface = "dark" if dark_background else "light"
            diameters = [item["diameter_px"] for item in measurements]
            if panel is None:
                cv2.rectangle(view, (0, 0), (view.shape[1], 91), (25, 25, 25), -1)
                diameter_text = ", ".join(
                    "--" if not item["measurement_valid"] else
                    f"{item['diameter_mm']}mm" if item["diameter_mm"] is not None
                    else f"{item['diameter_px']:.1f}px"
                    for item in measurements
                ) or "--"
                if current_board_pose.get("valid") and current_board_pose.get("metric_enabled"):
                    board_text = "board: OK"
                elif current_board_pose.get("valid"):
                    board_text = "board: CHECK CONFIG"
                elif current_board_pose.get("reprojection_error_px") is not None:
                    board_text = f"board: REJECT {current_board_pose['reprojection_error_px']:.2f}px"
                else:
                    board_text = "board: --"
                text = f"{width}x{height} | {board_text} ({board_spec}) | {fps:.1f} FPS | Balls: {len(boxes)} | D: {diameter_text}"
                cv2.putText(view, text, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                shortcut_text = f"W: select area ({surface})  R: auto white  C: relearn  S: save  Q: quit"
                cv2.putText(view, shortcut_text, (12, 53),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)
                draw_size_class_legend(view, size_classifier)
                if base_reader:
                    cv2.putText(view, f"JAKA pose: {pose_state}", (925, 79), cv2.FONT_HERSHEY_SIMPLEX,
                                0.60, (120, 255, 160) if base_camera is not None else (0, 170, 255), 2)
                for measurement in measurements:
                    draw_ball_measurement(view, measurement)
                show_preview_windows(view, frame, preview_images)
            now = time.monotonic()
            report_due = now - last_report >= 2
            if base_reader:
                status["frame_time_unix"] = time.time() - (now - updated)
            if base_reader or report_due:
                status.update({"state": "running", "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                               "frames": processed, "captured_frames": sequence,
                               "uptime_seconds": round(now - started, 1), "fps": round(fps, 1),
                               "frame_size": [frame.shape[1], frame.shape[0]],
                               "board_pose": {key: value for key, value in current_board_pose.items()
                                              if key != "corners"},
                               "preprocessing": {"roi_padding_percent": padding_percent,
                                                 "gaussian_blur_radius_px": blur_radius},
                                "work_area_xyxy": list(work_area) if work_area else None,
                                "work_area_source": work_area_source,
                               "work_area_background": surface if work_area is not None else None,
                               "ball_count": len(boxes), "boxes_xyxy": boxes, "scores": scores,
                               "duplicate_boxes_removed": duplicate_count,
                                "shadow_boxes_removed": shadow_boxes_removed,
                                "mask_duplicates_removed": mask_duplicates_removed,
                                "rim_fit_rejections": rim_fit_rejections,
                               "diameters_px": diameters,
                               "diameters_mm": [item["diameter_mm"] for item in measurements],
                               "ball_measurements": measurements,
                               "size_classification": size_classifier.status(),
                               "tracking": ball_tracker.stats,
                               "measured_ball_count": sum(item["measurement_valid"] for item in measurements),
                               "mask_pixels": cv2.countNonZero(mask),
                                "inference_ms": inference_ms})
                write_status(status_path, status)
            if panel is not None:
                panel.show(view, status)
                panel.prepare_start()
                panel.start_if_fresh()
                panel.rescan_after_placement()
                key = ord("w") if panel.select_requested else -1
                panel.select_requested = False
            else:
                key = cv2.waitKey(1) & 0xFF
            if panel is None and (key in (27, ord("q"), ord("Q"))
                                  or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1):
                break
            if key in (ord("c"), ord("C")):
                size_classifier.reset()
                diameter_tracks = []
                ball_tracker.reset()
            if key in (ord("s"), ord("S")):
                stem = "snapshot_" + time.strftime("%Y%m%d_%H%M%S")
                filename = runtime / (stem + ".jpg")
                cv2.imencode(".jpg", view)[1].tofile(str(filename))
                cv2.imencode(".png", frame)[1].tofile(str(runtime / (stem + "_raw.png")))
                cv2.imencode(".png", mask)[1].tofile(str(runtime / (stem + "_mask.png")))
                if base_reader:
                    write_status(runtime / (stem + ".json"), status)
            if key in (ord("w"), ord("W")):
                selected = cv2.selectROI("Select ball area", frame,
                                         showCrosshair=True, fromCenter=False)
                cv2.destroyWindow("Select ball area")
                select_x, select_y, select_width, select_height = map(int, selected)
                if select_width >= 80 and select_height >= 80:
                    work_area = (select_x, select_y,
                                 select_x + select_width, select_y + select_height)
                    work_area_source = "manual"
                    save_work_area(work_area_path, work_area, (width, height), work_area_source)
                    diameter_tracks = []
                    ball_tracker.reset()
                    if panel is not None:
                        size_classifier.reset(keep_centers=panel.freeze_sort_groups)
            if key in (ord("r"), ord("R")):
                work_area = find_white_work_area(frame, current_board_pose)
                work_area_source = "auto-white-paper" if work_area else None
                if work_area is not None:
                    save_work_area(work_area_path, work_area, (width, height), work_area_source)
                elif work_area_path.exists():
                    work_area_path.unlink()
                diameter_tracks = []
                ball_tracker.reset()
            if report_due:
                for index, (measurement, object_mask) in enumerate(zip(measurements, object_masks), start=1):
                    if not measurement["measurement_valid"]:
                        continue
                    roi, prepared_roi, roi_bounds = preprocess_ball_roi(
                        frame, measurement["segmentation_box_xyxy"], blur_radius,
                    )
                    preview = make_roi_preview(
                        roi, prepared_roi, object_mask, roi_bounds, measurement["diameter_px"]
                    )
                    if preview is not None:
                        cv2.imencode(".jpg", preview)[1].tofile(
                            str(runtime / f"latest_ball_{index}_roi.jpg")
                        )
                cv2.imencode(".jpg", view)[1].tofile(str(runtime / "latest_detection.jpg"))
                cv2.imencode(".png", mask)[1].tofile(str(runtime / "latest_mask.png"))
                print(json.dumps({k: status[k] for k in (
                    "frames", "fps", "ball_count", "scores",
                    "coordinate_system", "size_classification", "ball_measurements",
                )}), flush=True)
                last_report = now
        status["state"] = "stopped"
    except Exception as exc:
        status.update({"state": "error", "error": str(exc)})
        raise
    finally:
        if panel is not None:
            try:
                panel.shutdown()
            except (RuntimeError, OSError) as exc:
                print(exc, flush=True)
        if base_reader:
            status["base_pose"] = None
            for item in status.get("ball_measurements", []):
                item["center_base_mm"] = None
                item["center_base_display_mm"] = None
            try:
                base_reader.close()
            except (RuntimeError, OSError) as exc:
                print(exc, flush=True)
        if camera is not None:
            camera.close()
        if "board_pose" in locals():
            board_pose.close()
        cv2.destroyAllWindows()
        write_status(status_path, status)


if __name__ == "__main__":
    try:
        main()
    except JakaLoginError as exc:
        raise SystemExit(str(exc)) from None
