import time
import unittest
from collections import Counter
from unittest.mock import Mock, patch

import numpy as np

from grasp_geometry import Gripper
from jaka_pick import frame_targets
from jaka_pick_panel import PickPanel, SortBatch, mark_pick


def frame(*ids):
    entries = [
        dict(track_id=identity, center_pixel=[240 + i * 20, 200],
             center_base_mm=[400, i * 6, 0], measurement_valid=True,
             tracking_state='detected', frame_sequence=2, board_pose_sequence=2,
             diameter_mm_smoothed=4., size_class='small')
        for i, identity in enumerate(ids)
    ]
    return dict(state='running', frame_time_unix=time.time(), captured_frames=2,
                base_pose=dict(state='OK', sequence=2),
                board_pose=dict(valid=True, metric_enabled=True, sequence=2),
                ball_count=len(ids), ball_measurements=entries)


class PickMarkerTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((400, 520, 3), dtype=np.uint8)
        self.panel = PickPanel.__new__(PickPanel)
        for name in ('table', 'preview', 'image_slot', 'render', 'save_frame', 'begin_cycle',
                     'state', 'preview_state', 'vision_summary', 'group_summary'):
            setattr(self.panel, name, Mock())
        self.panel.table.get_children.return_value = ()
        self.panel.locked = self.panel.sort_batch = None
        self.panel.gripper = Gripper()
        self.panel.require_frame_after = 0
        self.panel.save_frame.return_value.name = 'frame.json'

    def test_adjacent_balls_are_marked_individually(self):
        entries = frame(3, 4)['ball_measurements']
        for identity, x, other_x in [(3, 240, 260), (4, 260, 240)]:
            marked = mark_pick(self.image, entries, identity)
            self.assertTrue(marked[190, x].any())
            self.assertFalse(marked[196:205, other_x-4:other_x+5].any())
            self.assertFalse(marked[200, x].any())
        self.assertFalse(self.image.any())
        self.assertIs(mark_pick(self.image, entries, 99), self.image)

    def test_invalid_frame_and_blocked_pair_have_no_prediction(self):
        self.panel.gripper = Gripper(width_mm=20.)
        status = frame(3, 4)
        status['ball_measurements'][1]['center_base_mm'][1] = 4.2
        self.panel.show(self.image, status)
        self.assertIs(self.panel.render.call_args.args[0], self.image)
        status['base_pose'] = None
        status['ball_measurements'][1]['center_base_mm'][1] = 6
        self.panel.show(self.image, status)
        self.assertIs(self.panel.render.call_args.args[0], self.image)

    @patch('jaka_pick_panel.PickCycle')
    @patch('jaka_pick_panel.make_plan', return_value=(None, None, []))
    def test_current_plan_overrides_locked_id_and_rescan_clears_marker(self, plan, cycle):
        panel = self.panel
        panel.gripper = Gripper(width_mm=6.)
        panel.ip, panel.robot, panel.connection = 'test', None, None
        status = frame(3, 4)
        panel.show(self.image, status)
        panel.lock_frame()
        status.update(frame(13, 14))
        panel.show_locked()
        self.assertIn('夹取 #3', panel.preview_state.set.call_args.args[0])
        panel.sort_batch = SortBatch(({}, {}), Counter(small=2), panel.gripper)
        panel.start_next_ball(frame_targets(status)[::-1])
        self.assertEqual(plan.call_args.args[3][0]['track_id'], 14)
        self.assertEqual(plan.call_args.kwargs['grasp'].shift_xy, (0., 0.))
        self.assertNotEqual(plan.call_args.kwargs['grasp'].turn_deg, 0.)
        panel.preview_state.set.assert_called_with('正在执行 · 夹取 #14')
        self.assertTrue(panel.render.call_args.args[0][190, 260].any())
        panel.wait_for_rescan()
        panel.show(self.image, frame(13))
        self.assertIs(panel.render.call_args.args[0], self.image)


if __name__ == '__main__':
    unittest.main()
