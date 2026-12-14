import unittest

import cv2
import numpy as np

import usb_camera_detect as detector
from ball_tracking import TemporalBallTracker


class TemporalBallTrackingTests(unittest.TestCase):
    @staticmethod
    def scene(centers=((60, 65),)):
        frame = np.full((150, 210, 3), 205, dtype=np.uint8)
        for x, y in centers:
            cv2.circle(frame, (x, y), 16, (45, 45, 45), -1, cv2.LINE_AA)
            cv2.circle(frame, (x - 5, y - 4), 4, (240, 240, 240), -1, cv2.LINE_AA)
        return frame

    @staticmethod
    def observation(frame, box, source="yolo", identity=None, sequence=1):
        mask = detector.segment_ball(frame, box)
        diameter, area = detector.measure_ball_diameter(mask)
        if not area:
            raise AssertionError("Test scene must have a measured circular rim")
        x, y, w, h = cv2.boundingRect(mask)
        outline, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        measurement = dict(
            box_xyxy=list(box), segmentation_box_xyxy=[x, y, x + w, y + h],
            diameter_px=diameter, mask_area_px=area, diameter_mm_raw=6.0, diameter_mm=6,
            center_pixel=[x + (w - 1) / 2, y + (h - 1) / 2], center_camera_mm=[1, 2, 100],
            detection_source=source, recovery_track_id=identity, frame_sequence=sequence,
            board_pose_sequence=sequence, score=0.8 if source == "yolo" else 0.0,
            size_class="small", size_label="Small", size_color_bgr=[0, 255, 0],
        )
        return measurement, mask, outline

    def update(self, tracker, frame, observations, now):
        if observations:
            measurements, masks, contours = map(list, zip(*observations))
        else:
            measurements, masks, contours = [], [], []
        result = tracker.update(measurements, masks, contours, frame, now)
        tracker.remember_classes(result[0])
        return result

    def confirmed(self):
        tracker = TemporalBallTracker()
        frame = self.scene()
        for sequence, now in enumerate((0.0, 0.14), start=1):
            result = self.update(tracker, frame, [self.observation(frame, (43, 48, 78, 83), sequence=sequence)], now)
        self.assertEqual(len(result[0]), 1)
        return tracker, frame, result[0][0]["track_id"]

    def test_single_frame_false_positive_is_not_published(self):
        tracker = TemporalBallTracker()
        frame = self.scene()
        measurements, _, _ = self.update(tracker, frame, [self.observation(frame, (43, 48, 78, 83))], 0.0)
        self.assertEqual(measurements, [])
        self.assertEqual(self.update(tracker, frame, [], 0.14)[0], [])
        self.assertEqual(tracker.tracks, {})

    def test_hold_is_bounded_and_never_reuses_numeric_measurements(self):
        tracker, frame, identity = self.confirmed()
        for missed, now in enumerate((0.28, 0.42), start=1):
            measurements, masks, _ = self.update(tracker, frame, [], now)
            self.assertEqual(len(measurements), 1)
            held = measurements[0]
            self.assertEqual(held["track_id"], identity)
            self.assertEqual(held["tracking_state"], "held")
            self.assertEqual(held["observation_age_frames"], missed)
            self.assertFalse(held["measurement_valid"])
            for field in ("diameter_mm", "diameter_mm_raw", "diameter_px", "center_camera_mm"):
                self.assertIsNone(held[field])
            self.assertEqual(cv2.countNonZero(masks[0]), 0)
            self.assertEqual(held["size_class"], "small")
        self.assertEqual(self.update(tracker, frame, [], 0.56)[0], [])

    def test_current_image_recovery_retains_id_and_measures_new_position(self):
        tracker, _, identity = self.confirmed()
        shifted = self.scene(((63, 67),))
        proposals = tracker.proposals(shifted, [], [], 0.28)
        self.assertEqual(len(proposals), 1)
        proposal = proposals[0]
        self.assertEqual(proposal["source"], "local_recovery")
        observation = self.observation(shifted, proposal["box"], proposal["source"], proposal["track_hint"])
        self.assertTrue(tracker.recovery_is_consistent(observation[0], identity))
        measurements, masks, _ = self.update(tracker, shifted, [observation], 0.28)
        measured = measurements[0]
        self.assertEqual(measured["track_id"], identity)
        self.assertEqual(measured["tracking_state"], "recovered")
        self.assertTrue(measured["measurement_valid"])
        self.assertFalse(measured["detector_observed"])
        self.assertAlmostEqual(measured["center_pixel"][0], 63, delta=1)
        self.assertAlmostEqual(measured["center_pixel"][1], 67, delta=1)
        self.assertGreater(cv2.countNonZero(masks[0]), 700)

    def test_flat_paper_or_smooth_shadow_cannot_supply_recovery_measurement(self):
        tracker, frame, _ = self.confirmed()
        flat = np.full(frame.shape, 205, dtype=np.uint8)
        self.assertEqual(tracker.proposals(flat, [], [], 0.28), [])
        y, x = np.indices(frame.shape[:2])
        shadow = 205 * (1 - 0.55 * np.exp(-0.5 * (((x - 65) / 24)**2 + ((y - 66) / 18)**2)))
        shadow = cv2.cvtColor(shadow.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        for proposal in tracker.proposals(shadow, [], [], 0.28):
            mask = detector.segment_ball(shadow, proposal["box"])
            self.assertEqual(cv2.countNonZero(mask), 0)

    def test_adjacent_balls_keep_ids_when_detector_order_changes(self):
        tracker = TemporalBallTracker()
        frame = self.scene(((60, 65), (98, 65)))
        left, right = (43, 48, 78, 83), (81, 48, 116, 83)
        self.update(tracker, frame, [self.observation(frame, left), self.observation(frame, right)], 0.0)
        measurements, _, _ = self.update(tracker, frame, [self.observation(frame, right), self.observation(frame, left)], 0.14)
        self.assertEqual([m["track_id"] for m in measurements], [1, 2])
        self.assertLess(measurements[0]["center_pixel"][0], measurements[1]["center_pixel"][0])
        measurements, _, _ = self.update(tracker, frame, [self.observation(frame, right)], 0.28)
        self.assertEqual([m["track_id"] for m in measurements], [1, 2])
        self.assertEqual([m["tracking_state"] for m in measurements], ["held", "detected"])

    def test_recovery_requires_recent_detector_confirmation(self):
        tracker, frame, _ = self.confirmed()
        for now in (0.28, 0.42, 0.56, 0.70, 0.84):
            proposal = tracker.proposals(frame, [], [], now)[0]
            observation = self.observation(frame, proposal["box"], proposal["source"], proposal["track_hint"])
            self.update(tracker, frame, [observation], now)
        self.assertEqual(tracker.proposals(frame, [], [], 1.01), [])

    def test_display_smoothing_preserves_actual_measurement(self):
        tracker, _, _ = self.confirmed()
        shifted = self.scene(((62, 65),))
        observation = self.observation(shifted, (45, 48, 80, 83))
        original_box = observation[0]["box_xyxy"].copy()
        original_diameter = observation[0]["diameter_px"]
        measurements, _, _ = self.update(tracker, shifted, [observation], 0.28)
        measured = measurements[0]
        self.assertEqual(measured["box_xyxy"], original_box)
        self.assertEqual(measured["diameter_px"], original_diameter)
        display_center = (measured["display_box_xyxy"][0] + measured["display_box_xyxy"][2]) / 2
        self.assertLess(display_center, measured["center_pixel"][0])


if __name__ == "__main__":
    unittest.main()
