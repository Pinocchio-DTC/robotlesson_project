import math
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from grasp_geometry import Grasp, Gripper, next_grasp
from handeye import transform
from jaka_pick import Action, PickCycle, make_plan, make_return_plan, turn_profile
from pick_offset import PickOffsets


def ball(identity, x, y, diameter=4., size='small'):
    return dict(track_id=identity, xy_mm=[x, y], diameter_mm=diameter, size_class=size)


def point(x, y, z):
    return dict(tcp_mm_rad=[x, y, z, math.pi, 0., 0.],
                T_base_tool=transform(np.diag([1., -1., -1.]), [x, y, z]).tolist())


class GraspTests(unittest.TestCase):
    def setUp(self):
        self.pair = [ball(3, 424.35, 30.28, 3.9237), ball(4, 424.17, 36.25, 3.9996)]

    def test_wide_fingers_turn_and_center_edge_in_gap(self):
        for targets in (self.pair, self.pair[::-1]):
            selected, grasp = next_grasp(targets, Gripper(width_mm=20.), allow_neighbor_shift=True)
            self.assertIs(selected, targets[0])
            self.assertAlmostEqual(grasp.turn_deg, -88.273, places=3)
            delta = np.subtract(targets[1]['xy_mm'], selected['xy_mm'])
            self.assertLess(np.dot(delta, grasp.shift_xy), 0)
            axis = math.radians(90 + grasp.turn_deg)
            self.assertAlmostEqual(np.dot(delta, (math.cos(axis), math.sin(axis))), 0.)
            target_gap = 10 - math.hypot(*grasp.shift_xy) - selected['diameter_mm'] / 2
            neighbor_gap = np.linalg.norm(delta - grasp.shift_xy) - 10 - targets[1]['diameter_mm'] / 2
            self.assertAlmostEqual(target_gap, neighbor_gap)
            self.assertGreater(neighbor_gap, 1.)

    def test_narrow_finger_and_changed_installation_angle(self):
        _, grasp = next_grasp(self.pair, Gripper(width_mm=6., closing_deg=100.))
        self.assertEqual(grasp.shift_xy, (0., 0.))
        self.assertAlmostEqual(grasp.turn_deg, 81.727, places=3)
        _, already_clear = next_grasp(self.pair, Gripper(width_mm=6., closing_deg=0.))
        self.assertEqual(already_clear, Grasp())

    def test_wide_fingers_skip_pair_that_requires_off_center_grasp(self):
        gripper = Gripper(width_mm=20.)
        with self.assertRaisesRegex(ValueError, '关闭自动偏心'):
            next_grasp(self.pair, gripper)
        free = ball(5, 460, 25, size='smallest')
        self.assertEqual(next_grasp([*self.pair, free], gripper), (free, Grasp()))

    def test_centered_rotation_can_use_angle_between_neighbor_axes(self):
        target = ball(1, 0., 0., size='large')
        neighbor_angle = math.radians(150.)
        targets = [target, ball(2, 6., 0.),
                   ball(3, 6. * math.cos(neighbor_angle), 6. * math.sin(neighbor_angle))]
        selected, grasp = next_grasp(targets, Gripper(width_mm=6.))
        self.assertIs(selected, target)
        self.assertEqual(grasp.shift_xy, (0., 0.))
        self.assertGreater(grasp.turn_deg, -30.)
        self.assertLess(grasp.turn_deg, 0.)

    def test_single_ball_and_distant_neighbors_preserve_pose(self):
        for targets in (self.pair[1:], [self.pair[0], ball(5, 460, 25)]):
            self.assertEqual(next_grasp(targets, Gripper())[1], Grasp())

    def test_third_ball_blocks_back_of_shifted_jaws(self):
        targets = [ball(1, 0, 0, size='large'), ball(2, 0, 6), ball(3, 0, -6)]
        selected, grasp = next_grasp(targets, Gripper(width_mm=20.), allow_neighbor_shift=True)
        self.assertEqual(selected['track_id'], 2)
        self.assertGreater(grasp.shift_xy[1], 0.)

    def test_insufficient_room_stops_or_defers(self):
        pair = [ball(1, 0, 0), ball(2, 0, 4.6)]
        gripper = Gripper(width_mm=20.)
        with self.assertRaisesRegex(ValueError, '无满足间隙'):
            next_grasp(pair, gripper)
        free = ball(3, 50, 0, size='smallest')
        self.assertIs(next_grasp(pair + [free], gripper)[0], free)

    def test_bad_parameters_and_missing_diameter(self):
        for kwargs in (dict(width_mm=0), dict(outer_span_mm=float('nan')),
                       dict(closing_deg=181), dict(margin_mm=-1)):
            with self.assertRaises(ValueError):
                Gripper(**kwargs)
        for diameter in (None, 0, float('nan')):
            with self.assertRaises(ValueError):
                next_grasp([ball(3, 0, 0, diameter)], Gripper())

    def test_turns_only_above_work_and_recovers_drop_center(self):
        config = dict(ip='test', user_frame_id=0, tool_id=0)
        teach = dict(config, recognition=point(500, 40, 250),
                     grasp_reference=point(400, 40, 95), grasp_z_mm=95)
        places = dict(config, place_poses={'small': point(400, -50, 115)})
        target, grasp = next_grasp(self.pair, Gripper())
        start, _, actions = make_plan(teach, places, 'test', [target], 70, 90, grasp=grasp)
        turns = [i for i, a in enumerate(actions) if a.turn_only]
        self.assertEqual(len(turns), 2)
        for i in turns:
            self.assertEqual(actions[i].pose[:3], actions[i-1].pose[:3])
            self.assertGreaterEqual(actions[i].pose[2], 165.)
        pick, drop = [actions[i-1].pose for i, a in enumerate(actions) if i and a.angle is not None]
        self.assertEqual(actions[turns[0]].pose[:2], pick[:2])
        np.testing.assert_allclose(pick[:2], np.array(target['xy_mm']) + [-2., -4.] + grasp.shift_xy)
        _, _, straight = make_plan(teach, places, 'test', [target], 70, 90)
        unturned = next(straight[i-1].pose for i, a in enumerate(straight) if a.angle == 90)
        np.testing.assert_allclose(unturned[:2], np.array(target['xy_mm']) + [-2., 0.])
        self.assertAlmostEqual(pick[5], math.radians(grasp.turn_deg))
        c, s = math.cos(pick[5]), math.sin(pick[5])
        held_offset = np.array([[c, s], [-s, c]]) @ np.negative(grasp.shift_xy)
        np.testing.assert_allclose(drop[:2] + held_offset, [400, -50])
        self.assertEqual(drop[2:], (115, math.pi, 0., 0.))
        self.assertEqual(actions[-1].pose, start)

    def test_independent_base_offsets_do_not_change_drop_or_return(self):
        config = dict(ip='test', user_frame_id=0, tool_id=0)
        teach = dict(config, recognition=point(500, 40, 250),
                     grasp_reference=point(400, 40, 95), grasp_z_mm=95)
        places = dict(config, place_poses={'small': point(400, -50, 115)})
        target = self.pair[0]
        offsets = PickOffsets(-1.5, 2.3, 3.1, -4.6)
        for turn, correction in [(0., [-1.5, 2.3]), (-85., [3.1, -4.6]), (45., [3.1, -4.6])]:
            grasp = Grasp(turn, (1., -2.))
            args = (teach, places, 'test', [target], 70, 90)
            actions = make_plan(*args, grasp=grasp, offsets=offsets)[2]
            default = make_plan(*args, grasp=grasp)[2]
            close = next(i for i, a in enumerate(actions) if a.angle == 90)
            expected = np.array(target['xy_mm']) + grasp.shift_xy + correction
            np.testing.assert_allclose(actions[close-1].pose[:2], expected)
            np.testing.assert_allclose(actions[close+1].pose[:2], expected)
            release = next(i for i, a in enumerate(actions) if i > close and a.angle == 70)
            default_release = next(i for i, a in enumerate(default) if i and a.angle == 70)
            self.assertEqual(actions[release-1:], default[default_release-1:])


class ReturnTests(unittest.TestCase):
    def setUp(self):
        self.teach = dict(ip='test', user_frame_id=0, tool_id=0, recognition=point(541, 88, 246),
                          grasp_reference=point(400, 40, 96), grasp_z_mm=96)

    def plan(self, yaw, tilt=0., z=166):
        start = (421., 43., z, math.pi + math.radians(tilt), 0., math.radians(yaw))
        rz = cv2.Rodrigues(np.array([0., 0., start[5]]))[0]
        rx = cv2.Rodrigues(np.array([start[3], 0., 0.]))[0]
        matrix = transform(rz @ rx, start[:3])
        return make_return_plan(self.teach, 'test', start, matrix, 80., 30.)[1]

    def test_interrupt_lifts_before_unwinding_then_returns(self):
        for yaw in (-46.79, 90., -90., -91.4):
            lift, turn, home = self.plan(yaw)
            self.assertEqual(lift.pose[:3], (421., 43., 246))
            self.assertEqual(lift.pose[5], math.radians(yaw))
            self.assertTrue(turn.turn_only)
            self.assertEqual(turn.pose[:3], lift.pose[:3])
            self.assertEqual(turn.pose[3:], home.pose[3:])
            self.assertEqual(home.pose, tuple(self.teach['recognition']['tcp_mm_rad']))
            self.assertTrue(all(a.angle is None for a in (lift, turn, home)))

    def test_rejects_tilt_and_unexpected_yaw(self):
        for yaw, tilt in ((-47., 1.), (0., .6), (105., 0.)):
            with self.assertRaises(ValueError):
                self.plan(yaw, tilt)

    def test_no_descent_until_back_over_observation(self):
        turn, move, lower = self.plan(45., z=270.)
        self.assertTrue(turn.turn_only)
        self.assertEqual(turn.pose[2], 270.)
        self.assertEqual(move.pose[:3], (541, 88, 270.))
        self.assertEqual(lower.pose[:3], (541, 88, 246))


class TurnTimingTests(unittest.TestCase):
    def test_planned_duration_includes_acceleration_and_override(self):
        for angle in (.25, 10., 45., -86.31, 90.):
            for rate in (.17, .21, .25):
                speed, accel = turn_profile(angle, rate)
                self.assertTrue(0 < speed <= 3.14)
                self.assertTrue(0 < accel <= 12.56)
                ramp = speed / accel
                cruise_angle = math.radians(abs(angle)) - accel * ramp ** 2
                self.assertGreaterEqual(cruise_angle, -1e-9)
                duration = (2 * ramp + cruise_angle / speed) / rate
                self.assertLessEqual(duration, 4.65)

    def setUp(self):
        self.robot = Mock()
        self.robot.get_actual_joint_position.return_value = (0, [0.] * 6)
        self.robot.kine_inverse.return_value = (0, [0.] * 6)
        self.robot.rot_matrix_to_rpy.return_value = (0, [0.] * 3)
        self.robot.linear_move_extend_ori.return_value = (0,)
        self.robot.motion_abort.return_value = (0,)
        self.robot.is_in_estop.return_value = self.robot.is_in_collision.return_value = (0, 0)
        self.robot.is_on_limit.return_value = (0, 0)
        self.robot.is_in_pos.return_value = (0, 1)
        self.robot.get_rapidrate.return_value = (0, .21)
        self.goal = (0., 0., 0., 0., 0., math.pi / 2)
        self.rotation = transform(cv2.Rodrigues(np.array(self.goal[3:]))[0], self.goal[:3])
        self.robot.rpy_to_rot_matrix.return_value = (0, self.rotation[:3, :3])
        self.port = Mock()
        actions = [Action('转向', self.goal, 80., turn_only=True), Action('闭合', angle=90)]
        self.cycle = PickCycle(self.robot, self.port, (0.,) * 6, np.eye(4), actions)
        self.cycle.check_ready = Mock(return_value=(.21, (0.,) * 6, np.eye(4)))

    def test_low_override_allows_turn_longer_than_five_seconds(self):
        self.cycle.check_ready.return_value = (.1, (0.,) * 6, np.eye(4))
        while not self.cycle.active:
            next(self.cycle.iterator)
        speed, accel = self.robot.linear_move_extend_ori.call_args.args[-2:]
        self.assertGreater((math.pi / 2 / speed + speed / accel) / .1, 5.)
        self.assertLessEqual(speed, 3.14)
        self.assertLessEqual(accel, 12.56)
        self.cycle.abort()
        self.robot.motion_abort.assert_called_once()
        self.port.write.assert_not_called()

    def test_route_rejects_j6_limit_and_selects_opposite_turn_before_motion(self):
        self.robot.get_actual_joint_position.return_value = (0, [0.] * 5 + [math.radians(-280.)])
        self.robot.rpy_to_rot_matrix.side_effect = lambda rpy: (0, cv2.Rodrigues(np.array(rpy))[0])
        self.robot.rot_matrix_to_rpy.side_effect = lambda rot: (0, cv2.Rodrigues(np.array(rot))[0].ravel())
        self.robot.kine_inverse.side_effect = lambda seed, pose: (
            0, [0.] * 5 + [math.radians(-280.) - pose[5]])
        primary = (0., 0., 0., 0., 0., math.radians(88.6))
        opposite = (0., 0., 0., 0., 0., math.radians(-91.4))
        self.cycle.actions = [Action('原方向', primary, 80., turn_only=True),
                              Action('转回', (0.,) * 6, 80., turn_only=True)]
        self.cycle.alternate_actions = [Action('反方向', opposite, 80., turn_only=True),
                                        self.cycle.actions[1]]
        for _ in self.cycle.check_route():
            pass
        self.assertEqual(self.cycle.actions[0].pose, opposite)
        self.assertAlmostEqual(self.cycle.turn_start_joints[1], -188.6)
        self.robot.linear_move_extend_ori.assert_not_called()
        self.port.write.assert_not_called()

        self.cycle.actions = [Action('原方向', primary, 80., turn_only=True)]
        self.cycle.alternate_actions = None
        with self.assertRaisesRegex(RuntimeError, '限位余量不足'):
            list(self.cycle.check_route())
        self.robot.linear_move_extend_ori.assert_not_called()
        self.port.write.assert_not_called()

    def test_waits_at_79_degrees_then_requires_two_confirmations_without_deadline(self):
        partial = transform(cv2.Rodrigues(np.array([0., 0., math.radians(79.)]))[0], self.goal[:3])
        with patch('jaka_pick.time.monotonic', return_value=100.) as clock, \
                patch('jaka_pick.read_pose', return_value=(partial, self.goal)) as feedback:
            while not self.cycle.active:
                next(self.cycle.iterator)
            command = self.robot.linear_move_extend_ori.call_args.args
            np.testing.assert_allclose(command[-2:], turn_profile(90., .21))
            clock.return_value = 105.
            self.assertIn('剩余 11.00°', next(self.cycle.iterator))
            clock.return_value = 160.
            feedback.return_value = self.rotation, self.goal
            self.robot.is_in_pos.return_value = (0, 0)
            self.assertIn('等待到位 0/2', next(self.cycle.iterator))
            self.robot.is_in_pos.return_value = (0, 1)
            clock.return_value = 160.05
            self.assertIn('等待到位 1/2', next(self.cycle.iterator))
            self.assertTrue(self.cycle.active)
            self.port.write.assert_not_called()
            clock.return_value = 160.1
            self.assertEqual(next(self.cycle.iterator), '闭合')
            self.assertAlmostEqual(self.cycle.turn_times[0], 60.1)
            self.robot.motion_abort.assert_not_called()
            self.robot.linear_move_extend_ori.assert_called_once()

    def test_collision_after_five_seconds_still_interrupts_turn(self):
        with patch('jaka_pick.time.monotonic', return_value=100.) as clock:
            while not self.cycle.active:
                next(self.cycle.iterator)
            clock.return_value = 106.
            self.robot.is_in_collision.return_value = (0, 1)
            with self.assertRaisesRegex(RuntimeError, 'is_in_collision'):
                next(self.cycle.iterator)
            self.cycle.abort()
        self.robot.motion_abort.assert_called_once()
        self.port.write.assert_not_called()

    def test_completed_turn_stopped_at_79_degrees_never_closes_gripper(self):
        partial = transform(cv2.Rodrigues(np.array([0., 0., math.radians(79.)]))[0], self.goal[:3])
        with patch('jaka_pick.time.monotonic', return_value=100.) as clock, \
                patch('jaka_pick.read_pose', return_value=(partial, self.goal)):
            self.robot.is_in_pos.return_value = (0, 0)
            while not self.cycle.active:
                next(self.cycle.iterator)
            clock.return_value = 109.
            self.assertIn('剩余 11.00°', next(self.cycle.iterator))
            self.robot.is_in_pos.return_value = (0, 1)
            clock.return_value = 110.
            next(self.cycle.iterator)
            clock.return_value = 110.1
            next(self.cycle.iterator)
            clock.return_value = 110.4
            with self.assertRaisesRegex(RuntimeError, '控制器已结束运动.*剩余 11.00°'):
                next(self.cycle.iterator)
            self.cycle.abort()
        self.robot.motion_abort.assert_called_once()
        self.port.write.assert_not_called()

    def test_turn_reports_soft_limit(self):
        with patch('jaka_pick.time.monotonic', return_value=100.) as clock:
            while not self.cycle.active:
                next(self.cycle.iterator)
            self.robot.is_on_limit.return_value = (0, 1)
            clock.return_value = 101.
            with self.assertRaisesRegex(RuntimeError, '关节软限位'):
                next(self.cycle.iterator)
            self.cycle.abort()
        self.robot.motion_abort.assert_called_once()
        self.port.write.assert_not_called()

    def test_linear_move_still_has_its_own_timeout(self):
        self.cycle.actions[0] = Action('平移', (10., 0., 0., 0., 0., 0.), 80.)
        self.robot.rpy_to_rot_matrix.return_value = (0, np.eye(3))
        self.robot.linear_move.return_value = (0,)
        with patch('jaka_pick.time.monotonic', return_value=100.) as clock:
            while not self.cycle.active:
                next(self.cycle.iterator)
            clock.return_value = 120.
            with self.assertRaisesRegex(RuntimeError, '平移.*未确认到位'):
                next(self.cycle.iterator)
            self.cycle.abort()
        self.robot.motion_abort.assert_called_once()
        self.port.write.assert_not_called()

    def test_confirmed_elapsed_time_is_recorded(self):
        with patch('jaka_pick.time.monotonic', return_value=100.) as clock, \
                patch('jaka_pick.read_pose', return_value=(self.rotation, self.goal)):
            while not self.cycle.active:
                next(self.cycle.iterator)
            clock.return_value = 104.
            next(self.cycle.iterator)
            clock.return_value = 104.06
            self.assertEqual(next(self.cycle.iterator), '闭合')
            self.assertAlmostEqual(self.cycle.turn_times[0], 4.06)
            self.assertFalse(self.cycle.active)
