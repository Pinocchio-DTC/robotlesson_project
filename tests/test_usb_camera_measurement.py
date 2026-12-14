import importlib.util
import unittest
from pathlib import Path

import cv2
import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "usb_camera_detect.py"
SPEC = importlib.util.spec_from_file_location("steel_ball_detector", SCRIPT)
detector = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(detector)


class SteelBallMeasurementTests(unittest.TestCase):
    def test_shifted_duplicate_is_removed_without_merging_adjacent_balls(self):
        primary = [417.37, 536.18, 463.39, 580.41]
        duplicate = [435.0, 528.4, 471.5, 568.5]
        separate = [467.0, 295.3, 519.6, 345.5]
        boxes, scores = detector.deduplicate_ball_boxes(
            [primary, duplicate, separate], [0.736, 0.007, 0.695],
        )
        self.assertEqual(boxes, [primary, separate])
        self.assertEqual(scores, [0.736, 0.695])
        touching = [[20, 20, 60, 60], [62, 20, 102, 60]]
        self.assertEqual(detector.deduplicate_ball_boxes(touching, [0.8, 0.5])[0], touching)

    def test_shadow_does_not_expand_known_sphere_radius(self):
        rows, columns = np.indices((128, 144), dtype=np.float32)
        center_x, center_y, radius = 65.2, 62.3, 18.8
        distance = np.hypot(columns - center_x, rows - center_y)
        alpha = np.clip(radius + 0.5 - distance, 0, 1)
        truth = alpha >= 0.5
        body = 42 + 35 * np.maximum(0, 1 - distance / radius)
        body += 165 * np.exp(-((columns - center_x + 5)**2 + (rows - center_y + 3)**2) / 18)
        for direction in (0, 90, 180, 270):
            angle = np.deg2rad(direction)
            along = (columns - center_x) * np.cos(angle) + (rows - center_y) * np.sin(angle)
            across = -(columns - center_x) * np.sin(angle) + (rows - center_y) * np.cos(angle)
            shadow = 0.62 * np.exp(-0.5 * (((along - 18) / 22)**2 + (across / 15)**2))
            gray = 205 * (1 - shadow) * (1 - alpha) + body * alpha
            frame = cv2.cvtColor(np.clip(np.round(gray), 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            for box in ((46, 43, 85, 82), (43, 40, 99, 85)):
                for blur_radius in (0, 3):
                    with self.subTest(direction=direction, box=box, blur=blur_radius):
                        preview = {}
                        mask = detector.segment_ball(
                            frame, box, blur_radius=blur_radius, preview_images=preview,
                        )
                        pixels = mask > 0
                        intersection = np.count_nonzero(pixels & truth)
                        union = np.count_nonzero(pixels | truth)
                        self.assertGreater(intersection / max(1, union), 0.93)
                        diameter, area = detector.measure_ball_diameter(mask)
                        self.assertLess(abs(diameter / 2 - radius), 0.8)
                        self.assertEqual(area, np.count_nonzero(preview["mask"]))

    def test_reflective_inner_ring_is_not_the_measured_boundary(self):
        rows, columns = np.indices((128, 144), dtype=np.float32)
        distance = np.hypot(columns - 65.2, rows - 62.3)
        radius = 18.8
        alpha = np.clip(radius + 0.5 - distance, 0, 1)
        body = np.where(distance < 0.78 * radius, 25, 100)
        body = body + 130 * np.exp(-((columns - 60)**2 + (rows - 59)**2) / 15)
        gray = 205 * (1 - alpha) + body * alpha
        frame = cv2.cvtColor(np.clip(gray, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        mask = detector.segment_ball(frame, (46, 43, 85, 82))
        diameter, _ = detector.measure_ball_diameter(mask)
        self.assertLess(abs(diameter / 2 - radius), 0.8)

    def test_smooth_shadow_and_flat_paper_have_no_measured_radius(self):
        rows, columns = np.indices((128, 144), dtype=np.float32)
        shadow = 205 * (1 - 0.62 * np.exp(
            -0.5 * (((columns - 83) / 22)**2 + ((rows - 60) / 15)**2),
        ))
        regions = (np.full(rows.shape, 170), shadow, np.where(columns < 65, 50, 205))
        for gray in regions:
            frame = cv2.cvtColor(np.clip(gray, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            mask = detector.segment_ball(frame, (46, 43, 85, 82))
            self.assertEqual(cv2.countNonZero(mask), 0)
            self.assertEqual(detector.measure_ball_diameter(mask), (0.0, 0))


if __name__ == "__main__":
    unittest.main()
