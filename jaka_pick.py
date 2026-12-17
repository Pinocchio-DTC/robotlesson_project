"""Frame locking, CH340 servo protocol and cooperative JAKA pick sequence."""
import math
import time
from dataclasses import dataclass

import numpy as np
import cv2
import serial
from serial.tools import list_ports

from grasp_geometry import Grasp
from handeye import angle as rotation_angle, difference, transform
from jaka_handeye import ROOT, checked, read_pose
from jaka_teach import validate_point
from jaka_z_jog import ready, require_state
from pick_offset import PickOffsets
from sorting_sizes import SORT_SIZES

DEFAULT_TRAVEL_SPEED = 7.0
DEFAULT_APPROACH_SPEED = 5.0
ALIGN_RAD_S = .025
TURN_TARGET_S = 4.  # Nominal 90-degree profile only, never a completion deadline.
# SDK orientation defaults bound the requested profile, before speed override.
TURN_MAX_RAD_S = 3.14
TURN_MAX_RAD_S2 = 12.56
APPROACH_MM = 20.0
LIFT_MM = 70.0
TAUGHT_POSE_ANGLE_DEG = .5
MAX_ALTERNATE_TURN_DEG = 100.
J6_LIMIT_DEG = 360.  # JAKA Zu3 hardware manual, joint 6.
J6_MARGIN_DEG = 3.
PLACE_POSES = ROOT / 'runtime' / 'jaka_place_poses.json'
SIZE_NAMES = {key: entry[0] for key, entry in SORT_SIZES.items()}
SERVO_WAIT = 1.0
FRAME_AGE_S = 1.0


def ch340_ports():
    return [p.device for p in list_ports.comports()
            if (p.vid, p.pid) in {(0x1A86, 0x7523), (0x1A86, 0x5523)}
            or 'CH340' in p.description.upper()]


def servo_packet(angle):
    if type(angle) is not int or not 0 <= angle <= 180:
        raise ValueError('舵机角度须为 0–180 的整数。')
    return bytes((0xAA, 0x55, 2, 1, angle, (3 + angle) & 0xFF))


def open_gripper_port(port):
    if port not in ch340_ports():
        raise ValueError('未找到所选 CH340 串口，请刷新并检查 USB 连接。')
    return serial.Serial(port=port, baudrate=115200, bytesize=serial.EIGHTBITS,
                         parity=serial.PARITY_NONE, stopbits=serial.STOPBITS_ONE,
                         timeout=0, write_timeout=.25, xonxoff=False, rtscts=False, dsrdtr=False)


def send_servo(connection, angle):
    payload = servo_packet(angle)
    if connection.write(payload) != len(payload):
        raise RuntimeError('夹爪串口只写入了部分指令。')


def frame_targets(status, now=None, *, allow_empty=False):
    now = time.time() if now is None else now
    stamp = float(status.get('frame_time_unix', 0))
    sequence = status.get('captured_frames')
    board = status.get('board_pose') or {}
    base = status.get('base_pose') or {}
    if (status.get('state') != 'running' or not 0 <= now - stamp <= FRAME_AGE_S
            or sequence is None or base.get('state') != 'OK' or base.get('sequence') != sequence
            or not board.get('valid') or not board.get('metric_enabled') or board.get('sequence') != sequence):
        raise ValueError('请等当前画面显示有效棋盘与 JAKA 位姿，再锁定这一帧。')
    entries = status.get('ball_measurements') or []
    if (not entries and not allow_empty) or len(entries) != status.get('ball_count'):
        raise ValueError('当前帧没有可锁定的钢珠。')
    targets, ids = [], set()
    for ball in entries:
        identity = ball.get('track_id')
        center = np.asarray(ball.get('center_base_mm'), dtype=float)
        if (not isinstance(identity, int) or identity in ids or center.shape != (3,)
                or not np.isfinite(center).all() or not ball.get('measurement_valid')
                or ball.get('tracking_state') != 'detected'
                or ball.get('frame_sequence') != sequence or ball.get('board_pose_sequence') != sequence):
            raise ValueError('画面中有钢珠缺少本帧直接检测或有效坐标，请等下一帧。')
        xy = center[:2].tolist()
        if any(math.dist(xy, existing['xy_mm']) < 1.0 for existing in targets):
            raise ValueError('两个钢珠坐标过近，无法生成独立夹取目标。')
        ids.add(identity)
        targets.append({'track_id': identity, 'xy_mm': xy, 'size_class': ball.get('size_class'),
                        'diameter_mm': ball.get('diameter_mm_smoothed')})
    return targets


def check_current_targets(locked, current):
    # Track IDs may change after a rejected frame. Compare physical positions.
    if len(locked) != len(current):
        raise ValueError('钢珠数量已改变，请重新锁定画面。')
    unused = list(current)
    matched = []
    for entry in locked:
        index = min(range(len(unused)), key=lambda i: math.dist(entry['xy_mm'], unused[i]['xy_mm']))
        observed = unused.pop(index)
        if math.dist(entry['xy_mm'], observed['xy_mm']) > 1.0:
            raise ValueError('钢珠位置变化超过 1 mm，请重新锁定画面。')
        if entry.get('size_class') != observed.get('size_class'):
            raise ValueError('钢珠大小分类已变化，请等分类稳定后重新锁定画面。')
        matched.append(observed)
    return matched


@dataclass(frozen=True)
class Action:
    label: str
    pose: tuple | None = None
    speed: float = 0.
    angle: int | None = None
    turn_only: bool = False


def turn_profile(angle_deg, rate):
    """Time-scale a triangular or trapezoidal rotation without changing the controller override."""
    angle = math.radians(abs(angle_deg))
    if not (math.isfinite(angle) and 0 < rate <= .25):
        raise ValueError('无法规划高位转向，请检查转角和控制器倍率。')
    peak = min(TURN_MAX_RAD_S, math.sqrt(angle * TURN_MAX_RAD_S2))
    if not peak:
        return 0., 0.
    # Acceleration + cruise + deceleration at the command limits.
    minimum = angle / peak + peak / TURN_MAX_RAD_S2
    # Short adjustments can finish earlier, with the same gentle ramp as a 90° turn.
    target = TURN_TARGET_S * math.sqrt(min(abs(angle_deg) / 90., 1.))
    scale = min(1., minimum / (target * rate))
    return peak * scale, TURN_MAX_RAD_S2 * scale ** 2


def validate_speeds(travel, approach):
    if not (math.isfinite(travel) and math.isfinite(approach)
            and 0 < approach <= travel):
        raise ValueError('速度须为有限数值，且 0 < 接近速度 ≤ 最大移速。')


def teaching_pose(teach, ip):
    if (teach.get('ip'), teach.get('user_frame_id'), teach.get('tool_id')) != (ip, 0, 0):
        raise ValueError('示教记录的控制器、基座或工具 ID 与当前配置不符。')
    recognition = teach['recognition']
    grasp = validate_point(teach['grasp_reference'])
    reference = validate_point(recognition)
    pose = tuple(recognition['tcp_mm_rad'])
    grasp_z = float(teach['grasp_z_mm'])
    high_z = pose[2]
    if (not math.isfinite(grasp_z) or not math.isclose(grasp_z, grasp[2, 3], abs_tol=.001)
            or high_z <= grasp_z or reference[2, 2] > -.999 or difference(reference, grasp)[1] > .25):
        raise ValueError('示教高度或工具朝向不适合当前夹取流程。')
    return pose, reference, grasp_z


def approach_path(start, target, label, travel, approach):
    distance = math.dist(start[:3], target[:3])
    actions = []
    if distance > APPROACH_MM:
        entry = tuple(b + (a - b) * APPROACH_MM / distance for a, b in zip(start[:3], target[:3]))
        actions.append(Action(f'{label} · 常速段', (*entry, *target[3:]), travel))
    actions.append(Action(f'{label} · 接近段', target, approach))
    return actions


def raise_clear(start, hover, grasp_z, label, travel, approach):
    actions = []
    boundary = grasp_z + APPROACH_MM
    if start[2] < boundary:
        slow_end = min(hover[2], boundary)
        actions.append(Action(f'{label} · 接近段', (*start[:2], slow_end, *hover[3:]), approach))
    if hover[2] > max(start[2], boundary):
        actions.append(Action(f'{label} · 常速段', hover, travel))
    return actions


def make_plan(teach, placements, ip, targets, open_angle, close_angle,
              travel=DEFAULT_TRAVEL_SPEED, approach=DEFAULT_APPROACH_SPEED, *, grasp=Grasp(),
              offsets=PickOffsets()):
    validate_speeds(travel, approach)
    servo_packet(open_angle)
    servo_packet(close_angle)
    if open_angle == close_angle:
        raise ValueError('张开角和闭合角必须不同。')
    pose, reference, grasp_z = teaching_pose(teach, ip)
    if not targets:
        raise ValueError('尚未锁定钢珠目标。')
    if grasp != Grasp() and len(targets) != 1:
        raise ValueError('转向或偏心夹取须逐颗复扫规划。')
    if (placements.get('ip'), placements.get('user_frame_id'), placements.get('tool_id')) != (ip, 0, 0):
        raise ValueError('放置位的控制器、基座或工具 ID 与当前配置不符。')
    drops = {}
    for ball in targets:
        size = ball.get('size_class')
        if size not in SIZE_NAMES:
            raise ValueError(f"#{ball['track_id']} 的大小尚未确定，请等分类稳定后重新锁定画面。")
        if size not in drops:
            point = placements.get('place_poses', {}).get(size)
            if point is None:
                raise ValueError(f'尚未示教{SIZE_NAMES[size]}放置位。')
            if difference(reference, validate_point(point))[1] > TAUGHT_POSE_ANGLE_DEG:
                raise ValueError(f'{SIZE_NAMES[size]}放置位的法兰姿态与观察位差异过大。')
            drops[size] = tuple(point['tcp_mm_rad'])
    actions = [Action('张开夹爪', angle=open_angle)]
    previous = pose
    for ball in targets:
        dx, dy = grasp.shift_xy
        offset_x, offset_y = offsets.xy(rotated=bool(grasp.turn_deg))
        x = ball['xy_mm'][0] + dx + offset_x
        y = ball['xy_mm'][1] + dy + offset_y
        turn = math.radians(grasp.turn_deg)
        # JAKA RPY is Rz(yaw) Ry(pitch) Rx(roll). Turn about the base Z axis.
        yaw = math.remainder(pose[5] + turn, math.tau) if turn else pose[5]
        pick_rpy = (*pose[3:5], yaw)
        drop = drops[ball['size_class']]
        if dx or dy:
            # Carry the off-center contact point back into the taught drop frame.
            # The vision correction belongs only to the base-frame pick point.
            drop_turn = drop[5] - yaw
            c, s = math.cos(drop_turn), math.sin(drop_turn)
            drop = (drop[0] + c * dx - s * dy, drop[1] + s * dx + c * dy, *drop[2:])
        carry_z = max(grasp_z + LIFT_MM, drop[2] + APPROACH_MM)
        hover = (x, y, max(previous[2], carry_z), *pose[3:])
        bottom = (x, y, grasp_z, *pick_rpy)
        lift = (x, y, grasp_z + LIFT_MM, *pick_rpy)
        carry = (x, y, carry_z, *pick_rpy)
        drop_hover = (*drop[:2], carry_z, *drop[3:])
        exit_pose = (*drop[:2], drop[2] + LIFT_MM, *drop[3:])
        tag = f"#{ball['track_id']}"
        raised = (*previous[:2], hover[2], *previous[3:])
        if raised[2] > previous[2]:
            actions.append(Action(f'{tag} 抬升至转运高度', raised, travel))
        actions.extend(approach_path(raised, hover, f'{tag} 水平对准', travel, approach))
        if turn:
            hover = (*hover[:3], *pick_rpy)
            actions.append(Action(f'{tag} 高位转向 {grasp.turn_deg:+.1f}°', hover, approach, turn_only=True))
        actions.extend(approach_path(hover, bottom, f'{tag} 下降到夹取高度', travel, approach))
        actions.append(Action(f'{tag} 闭合夹爪', angle=close_angle))
        actions.extend(raise_clear(bottom, lift, grasp_z, f'{tag} 夹取后抬升 {LIFT_MM:g} mm', travel, approach))
        if carry_z > lift[2]:
            actions.append(Action(f'{tag} 升至放置位上方高度', carry, travel))
        if turn:
            carry = (*carry[:3], *pose[3:])
            actions.append(Action(f'{tag} 高位转回观察姿态', carry, approach, turn_only=True))
        size = SIZE_NAMES[ball['size_class']]
        actions.extend(approach_path(carry, drop_hover, f'{tag} 移往{size}放置位上方', travel, approach))
        actions.extend(approach_path(drop_hover, drop, f'{tag} 下降到{size}放置位', travel, approach))
        actions.append(Action(f'{tag} 在{size}放置位打开夹爪', angle=open_angle))
        actions.extend(raise_clear(drop, exit_pose, drop[2], f'{tag} 放置后抬升 {LIFT_MM:g} mm', travel, approach))
        previous = exit_pose
    actions.extend(return_actions(pose, previous, grasp_z, travel, approach))
    return pose, reference, actions


def make_return_plan(teach, ip, start, matrix, travel, approach):
    validate_speeds(travel, approach)
    pose, reference, grasp_z = teaching_pose(teach, ip)
    _, angle = difference(reference, matrix)
    if angle <= TAUGHT_POSE_ANGLE_DEG:
        return matrix, return_actions(pose, start, grasp_z, travel, approach)

    # An interrupted pick can leave an arbitrary fraction of the planned base-Z turn.
    # Remove only that yaw before applying the existing tilt tolerance.
    relative = reference[:3, :3] @ matrix[:3, :3].T
    yaw = math.atan2(relative[1, 0] - relative[0, 1], relative[0, 0] + relative[1, 1])
    undo_yaw = cv2.Rodrigues(np.array([0., 0., -yaw]))[0]
    residual = rotation_angle(undo_yaw @ relative)
    if (residual > TAUGHT_POSE_ANGLE_DEG
            or abs(math.degrees(yaw)) > MAX_ALTERNATE_TURN_DEG + TAUGHT_POSE_ANGLE_DEG):
        raise ValueError(f'返程需绕基座 Z 转 {math.degrees(yaw):+.2f}°，倾斜偏差 {residual:.3f}°，'
                         '超出夹取姿态范围。请用示教器调整。')
    height = max(start[2], pose[2], grasp_z + LIFT_MM)
    raised = (*start[:2], height, *start[3:])
    aligned = (*start[:2], height, *pose[3:])
    actions = raise_clear(start, raised, grasp_z, '保持姿态竖直抬升', travel, approach)
    actions.append(Action(f'返程高位转正 {math.degrees(yaw):+.2f}°', aligned, approach, turn_only=True))
    actions.extend(return_actions(pose, aligned, grasp_z, travel, approach))
    return matrix, actions


def return_actions(pose, start, grasp_z, travel, approach):
    height = max(start[2], pose[2])
    raised = (*start[:2], height, *start[3:])
    above_observation = (*pose[:2], height, *pose[3:])
    actions = raise_clear(start, raised, grasp_z, '抬升至观察高度', travel, approach)
    actions.append(Action('返回观察位 XY', above_observation, travel))
    if height > pose[2]:
        actions.append(Action('回到观察高度', pose, travel))
    return actions


class RouteRejected(RuntimeError):
    pass


class PickCycle:
    """The GUI and this iterator take turns using the one SDK session."""

    def __init__(self, robot, serial_port, start, reference, actions,
                 completion='夹取流程结束，机械臂已返回视觉识别位。请现场核对夹取结果。',
                 *, alternate_actions=None, recovering=False):
        self.robot = robot
        self.serial_port = serial_port
        self.start = start
        self.reference = reference
        self.actions = actions
        self.alternate_actions = alternate_actions
        self.recovering = recovering
        self.turn_start_joints = {}
        self.completion = completion
        self.turn_times = []
        self.stage = '准备检查路线'
        self.active = False
        self.next_due = 0.
        self.iterator = self.run()

    def abort(self):
        if self.active:
            checked(self.robot.motion_abort(), '发送软件停止')
            self.active = False

    def pose_matrix(self, pose):
        rotation = checked(self.robot.rpy_to_rot_matrix(list(pose[3:])), '转换计划姿态')
        return transform(rotation, pose[:3])

    def check_ready(self, expected, expected_matrix):
        rate = ready(self.robot)
        matrix, pose = read_pose(self.robot)
        if math.dist(pose[:3], expected[:3]) > .5 or difference(expected_matrix, matrix)[1] > .25:
            raise RuntimeError('实际位姿偏离计划。请用示教器检查当前位置。')
        return rate, pose, matrix

    def read_joints(self):
        joints = np.asarray(checked(self.robot.get_actual_joint_position(), '读取关节角'), dtype=float)
        if joints.shape != (6,) or not np.isfinite(joints).all():
            raise RuntimeError('控制器关节反馈无效。')
        return joints

    def check_route(self):
        self.stage = '正在检查夹取及返程路线的逆解。'
        yield self.stage
        initial_rate, actual, matrix = self.check_ready(self.start, self.reference)
        joints = self.read_joints()
        routes = [self.actions]
        if self.alternate_actions is not None:
            routes.append(self.alternate_actions)
        checked_routes, failures = [], []
        for route in routes:
            try:
                margin, turn_starts = yield from self.sample_route(route, actual, matrix, joints)
                checked_routes.append((margin, route, turn_starts))
            except RouteRejected as exc:
                failures.append(str(exc))
        if not checked_routes:
            raise RuntimeError('；'.join(failures))
        margin, self.actions, self.turn_start_joints = max(checked_routes, key=lambda route: route[0])
        if any(action.turn_only for action in self.actions):
            selected = next(action.label for action in self.actions if action.turn_only)
            self.stage = f'已选路线 · {selected} · 第 6 轴最小余量 {margin:.1f}°'
            print(self.stage, flush=True)
            yield self.stage
            return initial_rate
        return None

    def sample_route(self, actions, actual, previous_matrix, seed):
        robot = self.robot
        previous = tuple(actual)
        movements = [(index, item) for index, item in enumerate(actions) if item.pose is not None]
        min_margin = J6_LIMIT_DEG - abs(math.degrees(seed[5]))
        if min_margin <= 0:
            raise RouteRejected('第 6 轴已达到软件限位，请由现场人员检查。')
        # A recovery can start near the limit, but must move away from it.
        required_margin = min(J6_MARGIN_DEG, min_margin) if self.recovering else J6_MARGIN_DEG
        if not self.recovering and min_margin < required_margin:
            raise RouteRejected('第 6 轴起点余量不足，请先返回观察位或由现场人员检查。')
        turn_starts = {}
        for segment, (index, item) in enumerate(movements, 1):
            self.stage = f'检查路线 {segment}/{len(movements)} · {item.label}'
            if item.turn_only:
                turn_starts[index] = math.degrees(seed[5])
            length = math.dist(previous[:3], item.pose[:3])
            target_matrix = self.pose_matrix(item.pose)
            rotation_change = difference(previous_matrix, target_matrix)[1]
            rotation_vector = cv2.Rodrigues(previous_matrix[:3, :3].T @ target_matrix[:3, :3])[0]
            count = max(1, math.ceil(length / 4), math.ceil(rotation_change / .15))
            yield self.stage
            # Keep the same IK samples, but only return to Tk once per short time slice.
            next_refresh = time.monotonic() + .012
            for i in range(1, count + 1):
                xyz = [a + (b - a) * i / count for a, b in zip(previous[:3], item.pose[:3])]
                rpy = item.pose[3:]
                if rotation_change > .01 and i < count:
                    rotation = previous_matrix[:3, :3] @ cv2.Rodrigues(rotation_vector * i / count)[0]
                    rpy = checked(robot.rot_matrix_to_rpy(rotation.tolist()), '转换沿途姿态')
                solution = np.asarray(checked(robot.kine_inverse(seed.tolist(), [*xyz, *rpy]),
                                              f'{item.label} 沿途逆解'), dtype=float)
                if solution.shape != (6,) or not np.isfinite(solution).all():
                    raise RuntimeError(f'{item.label} 的逆解反馈无效。')
                if np.max(np.abs(np.degrees(solution - seed))) > 6:
                    raise RouteRejected(f'{item.label} 的沿途关节角变化过大。')
                j6 = math.degrees(solution[5])
                margin = J6_LIMIT_DEG - abs(j6)
                if margin <= 0 or margin < required_margin - 1e-6:
                    raise RouteRejected(f'{item.label}预计第 6 轴到 {j6:+.2f}°，限位余量不足。')
                min_margin = min(min_margin, margin)
                if self.recovering:
                    required_margin = min(J6_MARGIN_DEG, max(required_margin, margin))
                seed = solution
                if time.monotonic() >= next_refresh:
                    yield None
                    next_refresh = time.monotonic() + .012
            previous = item.pose
            previous_matrix = target_matrix
        return min_margin, turn_starts

    def run(self):
        robot = self.robot
        turn_rate = yield from self.check_route()
        previous = self.start
        previous_matrix = self.reference
        for index, item in enumerate(self.actions):
            self.stage = item.label
            yield self.stage
            rate, actual, initial_matrix = self.check_ready(previous, previous_matrix)
            if turn_rate is not None and abs(rate - turn_rate) > .002:
                raise RuntimeError('转向规划后控制器倍率发生变化，请重新规划。')
            if item.angle is not None:
                send_servo(self.serial_port, item.angle)
                self.next_due = time.monotonic() + SERVO_WAIT
                yield f'{item.label}指令已发送（{item.angle}°）'
                continue
            origin = np.asarray(actual[:3])
            end = np.asarray(item.pose[:3])
            direction = end - origin
            distance = float(np.linalg.norm(direction))
            target_matrix = self.pose_matrix(item.pose)
            rotation_change = difference(initial_matrix, target_matrix)[1]
            if distance <= .15 and rotation_change <= .15:
                previous = item.pose
                previous_matrix = target_matrix
                continue
            if item.turn_only:
                current_j6 = math.degrees(self.read_joints()[5])
                if abs(current_j6 - self.turn_start_joints[index]) > 1.:
                    raise RuntimeError('第 6 轴实际起点偏离已检查的路线，已取消转向。')
                angular_speed, angular_accel = turn_profile(rotation_change, rate)
                # Keep polling position and faults until arrival or an explicit stop.
                timeout = math.inf
            else:
                angular_speed, angular_accel = ALIGN_RAD_S, .1
                timeout = max(distance / item.speed, math.radians(rotation_change) / angular_speed) / rate + 15
            started = time.monotonic()
            deadline = started + timeout
            self.active = True
            if item.turn_only or distance <= .15:
                checked(robot.linear_move_extend_ori(list(item.pose), 0, False, min(item.speed, 2.),
                                                     10., 0., angular_speed, angular_accel), item.label)
            else:
                checked(robot.linear_move(list(item.pose), 0, False, item.speed), item.label)
            settled = 0
            stopped_short_pose = None
            stopped_short_since = None
            progress = None
            while True:
                self.next_due = min(deadline, time.monotonic() + (.05 if item.turn_only else .15))
                yield progress
                if time.monotonic() >= deadline:
                    raise RuntimeError(f'{item.label} 在 {timeout:g} 秒内未确认到位。')
                for name in ('is_in_estop', 'is_in_collision'):
                    require_state(robot, name, 0)
                if item.turn_only and checked(robot.is_on_limit(), '读取关节限位') == 1:
                    raise RuntimeError(f'{item.label}触发关节软限位，已取消后续动作。')
                if abs(checked(robot.get_rapidrate(), '读取速度倍率') - rate) > .002:
                    raise RuntimeError('运动中控制器速度倍率发生变化。')
                matrix, pose = read_pose(robot)
                xyz = np.asarray(pose[:3])
                fraction = float(np.clip(np.dot(xyz - origin, direction) / distance**2, 0, 1)) if distance else 0.
                angle_to_goal = difference(target_matrix, matrix)[1]
                rotation_path = difference(initial_matrix, matrix)[1] + angle_to_goal
                if math.dist(xyz, origin + fraction * direction) > 1. or rotation_path > rotation_change + .3:
                    raise RuntimeError(f'{item.label} 偏离规划路径。')
                at_target = math.dist(xyz, end) <= .3 and angle_to_goal <= .15
                stopped = checked(robot.is_in_pos(), '读取到位状态') == 1
                feedback_time = time.monotonic()
                if feedback_time >= deadline:
                    raise RuntimeError(f'{item.label} 在 {timeout:g} 秒内未确认到位。')
                settled = settled + 1 if stopped and at_target else 0
                if item.turn_only:
                    # A completed SDK command can leave the flange short of the target.
                    # Confirm that the pose is stable before treating that as a fault.
                    if stopped and not at_target:
                        if stopped_short_pose is None:
                            stopped_short_pose, stopped_short_since = matrix, feedback_time
                        else:
                            drift_mm, drift_deg = difference(stopped_short_pose, matrix)
                            if drift_mm > .05 or drift_deg > .05:
                                stopped_short_pose, stopped_short_since = matrix, feedback_time
                            elif feedback_time - stopped_short_since >= .3:
                                raise RuntimeError(
                                    f'控制器已结束运动，但法兰未到目标。剩余 {angle_to_goal:.2f}°，'
                                    f'位置差 {math.dist(xyz, end):.2f} mm，已取消后续动作。')
                    else:
                        stopped_short_pose = stopped_short_since = None
                    progress = (f'{item.label} · 已用 {feedback_time - started:.1f} 秒 · '
                                f'剩余 {angle_to_goal:.2f}° · 等待到位 {settled}/2')
                if settled >= 2:
                    self.active = False
                    if item.turn_only:
                        elapsed = feedback_time - started
                        self.turn_times.append(elapsed)
                        print(f'{item.label} · 倍率 {rate:.1%} · 到位用时 {elapsed:.2f} 秒', flush=True)
                    break
            previous = item.pose
            previous_matrix = target_matrix
