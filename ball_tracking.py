"""Short-gap tracking with current-image recovery for small steel balls."""

import cv2
import numpy as np


class TemporalBallTracker:
    MIN_HITS = 2
    MAX_HOLD_FRAMES = 2
    MAX_HOLD_SECONDS = 0.35
    MAX_RECOVERY_SECONDS = 0.85

    def __init__(self):
        self.reset()

    def reset(self):
        self.tracks = {}
        self.next_id = 1
        self.frame = 0
        self.stats = {}

    @staticmethod
    def _center(measurement):
        center = measurement.get("center_pixel")
        if center is not None:
            return np.asarray(center, dtype=float)
        x1, y1, x2, y2 = measurement["segmentation_box_xyxy"]
        return np.asarray([(x1 + x2) / 2, (y1 + y2) / 2])

    def _cost(self, measurement, track):
        diameter = measurement["diameter_px"]
        previous = track["last_measurement"]["diameter_px"]
        if not previous or not 0.55 <= diameter / previous <= 1.8:
            return None
        distance = float(np.linalg.norm(self._center(measurement) - track["center"]))
        limit = max(6.0, 0.65 * max(diameter, previous))
        return distance / limit if distance <= limit else None

    def proposals(self, frame, boxes, scores, now):
        proposals = [dict(box=box, score=score, source="yolo", track_hint=None)
                     for box, score in zip(boxes, scores)]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for identity, track in sorted(self.tracks.items()):
            if (not track["confirmed"] or now - track["last_yolo"] > self.MAX_RECOVERY_SECONDS
                    or now - track["last_seen"] > self.MAX_HOLD_SECONDS):
                continue
            template = track["template"]
            x1, y1, x2, y2 = track["template_box"]
            margin = max(6, int(round(0.55 * max(template.shape))))
            left, top = max(0, x1 - margin), max(0, y1 - margin)
            right, bottom = min(gray.shape[1], x2 + margin), min(gray.shape[0], y2 + margin)
            search = gray[top:bottom, left:right]
            if min(template.shape) < 5 or float(template.std()) < 5 or any(
                    a < b for a, b in zip(search.shape, template.shape)):
                continue
            response = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
            _, correlation, _, location = cv2.minMaxLoc(response)
            if correlation < 0.65:
                continue
            x, y = left + location[0], top + location[1]
            proposals.append(dict(box=[x, y, x + template.shape[1], y + template.shape[0]],
                                  score=0.0, source="local_recovery", track_hint=identity))
        return proposals

    def already_measured(self, measurements, identity):
        track = self.tracks.get(identity)
        return track is None or any(self._cost(m, track) is not None for m in measurements)

    def recovery_is_consistent(self, measurement, identity):
        track = self.tracks.get(identity)
        return track is not None and self._cost(measurement, track) is not None

    def update(self, measurements, masks, contours, frame, now):
        self.frame += 1
        self.stats = dict(recovered=0, held=0, tentative=0, detected=0)
        assignments, used = {}, set()
        pairs = []
        for index, measurement in enumerate(measurements):
            for identity, track in self.tracks.items():
                if now - track["last_seen"] > self.MAX_HOLD_SECONDS:
                    continue
                cost = self._cost(measurement, track)
                if cost is not None:
                    hint = measurement.get("recovery_track_id")
                    pairs.append((cost - (1 if hint == identity else 0), index, identity))
        for _, index, identity in sorted(pairs):
            if index not in assignments and identity not in used:
                assignments[index] = identity
                used.add(identity)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        output = []
        for index, (measurement, mask, outline) in enumerate(zip(measurements, masks, contours)):
            identity = assignments.get(index)
            if identity is None:
                if measurement["detection_source"] != "yolo":
                    continue
                identity = self.next_id
                self.next_id += 1
                self.tracks[identity] = dict(hits=0, confirmed=False, last_yolo=now)
            used.add(identity)
            track = self.tracks[identity]
            center = self._center(measurement)
            left, top, width, height = cv2.boundingRect(mask)
            target_box = np.asarray([left - 2, top - 2, left + width + 2, top + height + 2], dtype=float)
            target_box[[0, 2]] = np.clip(target_box[[0, 2]], 0, frame.shape[1])
            target_box[[1, 3]] = np.clip(target_box[[1, 3]], 0, frame.shape[0])
            alpha = 0.55
            if "center" not in track or np.linalg.norm(center - track["center"]) > 0.25 * measurement["diameter_px"]:
                alpha = 1.0
            old_box = track.get("display_box", target_box)
            track["display_box"] = old_box * (1 - alpha) + target_box * alpha
            track["hits"] += 1
            track["confirmed"] = track["confirmed"] or track["hits"] >= self.MIN_HITS
            if measurement["detection_source"] == "yolo":
                track["last_yolo"] = now
            x1, y1, x2, y2 = map(int, target_box)
            track.update(center=center, last_seen=now, missed=0,
                         template=gray[y1:y2, x1:x2].copy(), template_box=(x1, y1, x2, y2))
            recovered = measurement["detection_source"] == "local_recovery"
            measurement.update(
                track_id=identity, tracking_state="recovered" if recovered else "detected",
                measurement_valid=True, detector_observed=not recovered,
                observation_age_frames=0, observation_age_seconds=0.0,
                display_box_xyxy=[round(float(v), 2) for v in track["display_box"]],
                last_observed_sequence=measurement.get("frame_sequence"),
            )
            track["last_measurement"] = measurement.copy()
            if track["confirmed"]:
                output.append((measurement, mask, outline))
                self.stats["recovered" if recovered else "detected"] += 1
            else:
                self.stats["tentative"] += 1
        for identity, track in list(self.tracks.items()):
            if identity in used:
                continue
            track["missed"] = track.get("missed", 0) + 1
            age = now - track["last_seen"]
            if (not track["confirmed"] or track["missed"] > self.MAX_HOLD_FRAMES
                    or age > self.MAX_HOLD_SECONDS):
                del self.tracks[identity]
                continue
            held = track["last_measurement"].copy()
            held.update(
                tracking_state="held", detection_source="held", score=0.0,
                measurement_valid=False, detector_observed=False,
                observation_age_frames=track["missed"], observation_age_seconds=round(age, 3),
                diameter_px=None, diameter_mm=None, diameter_mm_raw=None, center_camera_mm=None,
                mask_area_px=0, frame_sequence=None, board_pose_sequence=None,
            )
            output.append((held, np.zeros(frame.shape[:2], dtype=np.uint8), []))
            self.stats["held"] += 1
        output.sort(key=lambda row: row[0]["track_id"])
        for index, (measurement, _, _) in enumerate(output, start=1):
            measurement["ball_index"] = index
        if not output:
            return [], [], []
        return tuple([row[index] for row in output] for index in range(3))

    def remember_classes(self, measurements):
        for measurement in measurements:
            track = self.tracks[measurement["track_id"]]
            if measurement["tracking_state"] == "held":
                previous = track["last_measurement"]
                for key in ("size_class", "size_label", "size_color_bgr"):
                    if key in previous:
                        measurement[key] = previous[key]
                measurement["size_pending_reason"] = "temporarily_unobserved"
            else:
                track["last_measurement"] = measurement.copy()
