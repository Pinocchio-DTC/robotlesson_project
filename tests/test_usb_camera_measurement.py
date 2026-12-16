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
    def test_bright_ball_rim_on_dark_work_area(self):
        y, x = np.indices((100, 100), dtype=np.float32)
        radius = 9.0
        alpha = np.clip(radius + 0.5 - np.hypot(x - 50, y - 50), 0, 1)
        body = 110 + 120 * np.exp(-((x - 48)**2 + (y - 48)**2) / 22)
        gray = (36 * (1 - alpha) + body * alpha).astype(np.uint8)
        frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        box = (41, 41, 60, 60)
        area = (10, 10, 90, 90)
        self.assertTrue(detector.is_dark_work_area(frame[10:90, 10:90]))
        self.assertFalse(detector.detection_is_in_work_area(box, frame, area, None))
        self.assertTrue(detector.detection_is_in_work_area(
            box, frame, area, None, dark_background=True,
        ))
        mask = detector.segment_ball(frame, box, dark_background=True)
        diameter, _ = detector.measure_ball_diameter(mask)
        self.assertAlmostEqual(diameter / 2, radius, delta=1.0)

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


class RelativeBallSizeTests(unittest.TestCase):
    @staticmethod
    def step(classifier, tracks, values, reverse=False):
        measurements = []
        for identity, value in values:
            x = 30 + identity * 90
            measurements.append({
                "ball_index": identity + 1, "box_xyxy": [x, 220, x + 40, 260],
                "diameter_mm_raw": value,
                "diameter_mm": detector.round_diameter_mm(value)
                if value is not None and np.isfinite(value) and value > 0 else None,
            })
        if reverse:
            measurements.reverse()
        tracks = detector.stabilize_ball_diameters(measurements, tracks)
        classifier.update(measurements, tracks)
        return measurements, tracks

    def learn(self, diameters):
        classifier = detector.RelativeBallSizeClassifier()
        tracks = []
        for frame in range(25):
            values = [(i, value + 0.025 * np.sin(frame + i))
                      for i, value in enumerate(diameters)]
            measurements, tracks = self.step(classifier, tracks, values, reverse=bool(frame % 2))
        self.assertEqual(classifier.status()["state"], "ready")
        return classifier, measurements, tracks

    def test_arbitrary_triples_and_multiple_balls_share_ordered_colors(self):
        for triple in ((5, 6, 7), (7, 8, 9), (4.6, 6.8, 10.2), (5.1, 5.8, 8.45)):
            with self.subTest(triple=triple):
                diameters = [triple[2], triple[0], triple[1], triple[0], triple[2]]
                classifier, measurements, _ = self.learn(diameters)
                for measured, expected in zip(classifier.centers, triple):
                    self.assertAlmostEqual(measured, expected, delta=0.06)
                for item in measurements:
                    nominal = diameters[item["ball_index"] - 1]
                    expected = detector.SIZE_CLASSES[triple.index(nominal)]
                    self.assertEqual(item["size_class"], expected)
                    self.assertEqual(item["size_color_bgr"], list(detector.SIZE_COLORS[expected]))

    def test_one_or_two_noisy_sizes_are_not_forced_into_three_classes(self):
        for diameters in ((7, 7, 7, 7), (5, 5, 8, 8, 8)):
            classifier = detector.RelativeBallSizeClassifier()
            tracks = []
            for frame in range(45):
                values = [(i, value + 0.08 * np.sin(frame * 0.6 + i))
                          for i, value in enumerate(diameters)]
                measurements, tracks = self.step(classifier, tracks, values)
            self.assertIsNone(classifier.centers)
            self.assertTrue(all(item["size_class"] is None for item in measurements))

    def test_transient_third_size_does_not_complete_learning(self):
        classifier = detector.RelativeBallSizeClassifier()
        tracks = []
        for _ in range(10):
            _, tracks = self.step(classifier, tracks, [(0, 5), (1, 7), (2, 9)])
        for _ in range(65):
            _, tracks = self.step(classifier, tracks, [(0, 5), (1, 7)])
        self.assertIsNone(classifier.centers)
        self.assertEqual(classifier.status()["stable_frames"], 0)

    def test_brief_missed_detections_do_not_restart_batch_learning(self):
        classifier = detector.RelativeBallSizeClassifier()
        tracks = []
        for frame in range(50):
            values = [(0, 4), (1, 6), (2, 10)]
            if frame % 5 == 4:
                values.pop()
            measurements, tracks = self.step(classifier, tracks, values, reverse=bool(frame % 2))
        self.assertEqual(classifier.status()["state"], "ready")
        self.assertEqual(classifier.centers, [4, 6, 10])
        for _ in range(3):
            measurements, tracks = self.step(classifier, tracks, [(0, 4), (1, 6), (2, 10)])
        self.assertEqual([m["size_class"] for m in measurements], list(detector.SIZE_CLASSES))

    def test_missing_classes_and_board_loss_keep_learned_size_meanings(self):
        classifier, _, tracks = self.learn([5, 7, 10])
        centers = classifier.centers.copy()
        for _ in range(12):
            measurements, tracks = self.step(classifier, tracks, [(1, 7.04), (2, 9.98)])
            self.assertEqual([m["size_class"] for m in measurements], ["medium", "large"])
        measurements, tracks = self.step(classifier, tracks, [(1, None), (2, None)])
        self.assertTrue(all(m["size_class"] is None for m in measurements))
        _, tracks = self.step(classifier, tracks, [])
        for _ in range(8):
            measurements, tracks = self.step(classifier, tracks, [(2, 10.02)])
        self.assertEqual(measurements[0]["size_class"], "large")
        self.assertEqual(classifier.centers, centers)

    def test_raw_diameters_classify_even_when_rounded_displays_match(self):
        classifier = detector.RelativeBallSizeClassifier()
        tracks = []
        for _ in range(25):
            measurements, tracks = self.step(classifier, tracks, [(0, 5.1), (1, 5.49), (2, 8.2)])
        self.assertEqual([m["diameter_mm"] for m in measurements[:2]], [5, 5])
        self.assertEqual([m["size_class"] for m in measurements], list(detector.SIZE_CLASSES))

    def test_uneven_size_gaps_use_each_neighbor_boundary(self):
        classifier, _, tracks = self.learn([4, 5, 10])
        for value in [5.0] + [5.55, 5.6] * 12:
            measurements, tracks = self.step(classifier, tracks, [(0, 4), (1, value), (2, 10)])
            self.assertEqual(measurements[1]["size_class"], "medium")
        self.assertAlmostEqual(classifier.centers[1], 5, delta=0.06)

    def test_spatial_variation_within_one_size_does_not_block_learning(self):
        classifier = detector.RelativeBallSizeClassifier()
        tracks = []
        readings = [4.7115, 9.8751, 4.084, 4.8179, 4.139, 5.7559, 4.0988]
        for _ in range(30):
            measurements, tracks = self.step(classifier, tracks, list(enumerate(readings)))
        self.assertEqual(classifier.status()["state"], "ready")
        self.assertEqual([m["size_class"] for m in measurements],
                         ["small", "large", "small", "small", "small", "medium", "small"])

    def test_learned_small_class_accepts_stable_lower_tail_from_live_scene(self):
        classifier = detector.RelativeBallSizeClassifier()
        classifier.centers = [4.7545113174623586, 5.680740104329906, 9.881454540272165]
        tracks = []
        values = [(0, 4.09), (1, 4.14), (2, 4.19), (3, 5.42), (4, 9.88), (5, 10.8)]
        for _ in range(25):
            measurements, tracks = self.step(classifier, tracks, values)
        self.assertEqual([m["size_class"] for m in measurements],
                         ["small", "small", "small", "medium", "large", "large"])

    def test_boundary_jitter_keeps_previous_class_without_gray_gaps(self):
        classifier, _, tracks = self.learn([5, 7, 10])
        for value in [5.98, 6.02] * 15:
            measurements, tracks = self.step(classifier, tracks, [(0, value), (1, 7), (2, 10)])
            self.assertEqual(measurements[0]["size_class"], "small")
        for _ in range(25):
            measurements, tracks = self.step(classifier, tracks, [(0, 6.8), (1, 7), (2, 10)])
        self.assertEqual(measurements[0]["size_class"], "medium")

    def test_classification_respects_configured_physical_limit(self):
        classifier = detector.RelativeBallSizeClassifier(max_ball_mm=20)
        tracks = []
        for _ in range(25):
            measurements, tracks = self.step(classifier, tracks, [(0, 12), (1, 15), (2, 18)])
        self.assertEqual([m["size_class"] for m in measurements], list(detector.SIZE_CLASSES))
        for _ in range(25):
            measurements, tracks = self.step(classifier, tracks, [(0, 22)])
        self.assertIsNone(measurements[0]["size_class"])
        self.assertEqual(measurements[0]["size_pending_reason"], "outside_physical_range")

    def test_jitter_outliers_and_batch_reset(self):
        classifier, _, tracks = self.learn([5, 7, 10])
        for value in (5.03, 6.1, 4.98, 5.02, 4.99, 12.0, 5.01, 5.03):
            measurements, tracks = self.step(classifier, tracks, [(0, value), (1, 7), (2, 10)])
            self.assertEqual(measurements[0]["size_class"], "small")
        for _ in range(22):
            measurements, tracks = self.step(classifier, tracks, [(0, 13), (1, 7), (2, 10)])
        self.assertIsNone(measurements[0]["size_class"])
        classifier.reset()
        measurements, tracks = self.step(classifier, tracks, [(0, 4), (1, 6), (2, 11)])
        self.assertTrue(all(m["size_class"] is None for m in measurements))
        for _ in range(30):
            measurements, tracks = self.step(classifier, tracks, [(0, 4), (1, 6), (2, 11)])
        self.assertEqual([m["size_class"] for m in measurements], list(detector.SIZE_CLASSES))
        self.assertEqual(classifier.centers, [4, 6, 11])
        measurements, _ = self.step(classifier, tracks, [(0, float("nan")), (1, -1), (2, None)])
        self.assertTrue(all(m["size_class"] is None for m in measurements))


if __name__ == "__main__":
    unittest.main()
