"""Top-down parallel-jaw planning in the JAKA base XY plane (mm, degrees)."""
from dataclasses import dataclass
import math

from sorting_sizes import SORT_SIZES


SIZE_RANK = {key: index for index, key in enumerate(SORT_SIZES)}
ALLOW_NEIGHBOR_SHIFT = False  # Temporarily require centered grasps.


@dataclass(frozen=True)
class Gripper:
    width_mm: float = 2.
    outer_span_mm: float = 10.
    closing_deg: float = 90.
    margin_mm: float = .5
    finger_thickness_mm: float = 2.

    @property
    def inner_gap_mm(self):
        return self.outer_span_mm - 2 * self.finger_thickness_mm

    def __post_init__(self):
        dimensions = (self.width_mm, self.outer_span_mm, self.margin_mm, self.finger_thickness_mm)
        if not all(math.isfinite(v) and v > 0 for v in dimensions):
            raise ValueError('爪尖尺寸和预留间隙须为正数。')
        if self.inner_gap_mm <= 0:
            raise ValueError('张开外宽须大于两侧爪尖的厚度之和。')
        if not math.isfinite(self.closing_deg) or not 0 <= self.closing_deg <= 180:
            raise ValueError('观察位闭合方向须在 0–180°，沿基座 X 为 0°，沿 Y 为 90°。')


@dataclass(frozen=True)
class Grasp:
    turn_deg: float = 0.
    # Displacement of the jaw midpoint from the ball, in base coordinates.
    shift_xy: tuple = (0., 0.)

    def describe(self, ball):
        dx, dy = self.shift_xy
        return (f"#{ball['track_id']}  基座 Z 转 {self.turn_deg:+.1f}°，"
                f"爪中心偏移 X {dx:+.2f} / Y {dy:+.2f} mm")


def _radius(ball):
    value = ball.get('diameter_mm')
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"#{ball['track_id']} 缺少有效直径，请重新识别。")
    return value / 2


def _find_grasp(ball, targets, gripper, allow_neighbor_shift):
    radius = _radius(ball)
    half_width = gripper.width_mm / 2
    half_span = gripper.outer_span_mm / 2
    margin = gripper.margin_mm
    if gripper.inner_gap_mm <= 2 * radius or half_width <= margin:
        return None
    x, y = ball['xy_mm']
    neighbors = []
    for other in targets:
        if other is ball:
            continue
        ox, oy = other['xy_mm']
        dx, dy = ox - x, oy - y
        distance = math.hypot(dx, dy)
        other_radius = _radius(other)
        if distance <= radius + other_radius:
            return None
        neighbors.append((distance, dx, dy, other_radius))
    neighbors.sort()

    def clears_all(axis_x, axis_y, shift):
        # Test every neighbor disk against the entire rectangular finger sweep.
        for _, dx, dy, other_radius in neighbors:
            along = abs(dx * axis_x + dy * axis_y + shift)
            across = abs(dy * axis_x - dx * axis_y)
            distance = math.hypot(max(0., along - half_width), max(0., across - half_span))
            if distance < other_radius + margin:
                return False
        return True

    initial = math.radians(gripper.closing_deg)
    if clears_all(-math.sin(initial), math.cos(initial), 0.):
        return Grasp()
    if not allow_neighbor_shift:
        # Every rotated sweep contains this disk, so some pairs cannot fit at any angle.
        inscribed_radius = min(half_width, half_span)
        if any(distance < inscribed_radius + other_radius + margin
               for distance, _, _, other_radius in neighbors):
            return None
        # Try the axes parallel and perpendicular to each neighbor first.
        for distance, dx, dy, _ in neighbors:
            for axis_x, axis_y in ((dx / distance, dy / distance), (-dy / distance, dx / distance)):
                if clears_all(axis_x, axis_y, 0.):
                    closing = math.degrees(math.atan2(axis_y, axis_x)) + 90.
                    return Grasp((closing - gripper.closing_deg + 90.) % 180. - 90.)
        # With several neighbors the clear angle can lie between their axes.
        for step in range(1, 181):
            for turn in (-step / 2, step / 2):
                closing = initial + math.radians(turn)
                if clears_all(-math.sin(closing), math.cos(closing), 0.):
                    return Grasp(turn)
        return None
    for distance, dx, dy, other_radius in neighbors:
        axis_x, axis_y = dx / distance, dy / distance
        # The jaw face runs along the line of centers. With wide fingers put
        # its near edge halfway into the gap, sharing tolerance between balls.
        gap = distance - radius - other_radius
        shift = 0.
        if half_width + other_radius + margin > distance:
            if gap < 2 * margin:
                continue
            shift = half_width - (radius + gap / 2)
        if not clears_all(axis_x, axis_y, shift):
            continue
        closing = math.degrees(math.atan2(dy, dx)) + 90.
        turn = (closing - gripper.closing_deg + 90.) % 180. - 90.
        return Grasp(turn, (-shift * axis_x, -shift * axis_y)) if shift else Grasp(turn)
    return None


def next_grasp(targets, gripper, *, allow_neighbor_shift=ALLOW_NEIGHBOR_SHIFT):
    """Prefer larger balls, bypassing targets obstructed by other balls."""
    if not targets or any(ball.get('size_class') not in SIZE_RANK for ball in targets):
        raise ValueError('请等钢珠完成直径分组后再规划。')
    for ball in sorted(targets, key=lambda item: SIZE_RANK[item['size_class']]):
        grasp = _find_grasp(ball, targets, gripper, allow_neighbor_shift)
        if grasp is not None:
            return ball, grasp
    ids = '、'.join(f"#{ball['track_id']}" for ball in targets)
    if not allow_neighbor_shift:
        closest = min((math.dist(a['xy_mm'], b['xy_mm']) for i, a in enumerate(targets)
                       for b in targets[i + 1:]), default=None)
        spacing = f'最近球心距 {closest:.1f} mm，' if closest is not None else ''
        raise ValueError(f'{ids} 无满足间隙的夹取方案。已关闭自动偏心，{spacing}'
                         f'爪面宽 {gripper.width_mm:g} mm、张开外宽 {gripper.outer_span_mm:g} mm、'
                         f'内侧净空 {gripper.inner_gap_mm:g} mm。'
                         '请分开钢珠或核对球高处的实际爪尖尺寸。')
    raise ValueError(f'{ids} 无满足间隙的夹取方案。请分开钢珠并核对爪尖尺寸。')
