"""Tk panel over the same annotated frame used by the vision pipeline."""
import math
import time
import tkinter as tk
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime
from tkinter import messagebox, ttk

import cv2
from PIL import Image, ImageTk

from grasp_geometry import ALLOW_NEIGHBOR_SHIFT, Gripper, next_grasp
from handeye import difference
from jaka_handeye import ROOT, read_json, read_pose
from jaka_pick import (APPROACH_MM, LIFT_MM, MAX_ALTERNATE_TURN_DEG, PLACE_POSES, SIZE_NAMES,
                       PickCycle, ch340_ports,
                       check_current_targets, frame_targets, make_plan,
                       make_return_plan, open_gripper_port, send_servo, servo_packet,
                       validate_speeds)
from jaka_teach import OUTPUT, save
from pick_offset import PickOffsets, read_offsets
from sorting_sizes import SORT_SIZES
from tune_pick_offset import OffsetEditor

DEFAULT_GRIPPER_PORT = 'COM10'
LAST_GROUPS = ROOT / 'runtime' / 'last_sort_groups.json'


def record_interruption(message):
    print(message, flush=True)
    try:
        with (ROOT / 'runtime' / 'pick_interruptions.log').open('a', encoding='utf-8') as log:
            log.write(f'{datetime.now().isoformat(timespec="seconds")} {message}\n')
    except OSError as exc:
        print(f'未能写入中断记录。{exc}', flush=True)


@dataclass
class SortBatch:
    plan_args: tuple
    remaining: Counter
    gripper: Gripper
    offsets: PickOffsets = PickOffsets()
    active_size: str | None = None
    placed: int = 0
    previous_targets: list | None = None
    stable_frames: int = 0
    scan_deadline: float = 0.
    observed_count: int | None = None


def describe_pick(ball, grasp, offsets):
    x, y = offsets.xy(rotated=bool(grasp.turn_deg))
    return grasp.describe(ball) + f'，另补 X {x:+g} / Y {y:+g} mm'


def preview_grasps(targets, gripper, offsets):
    remaining = list(targets)
    lines = []
    while remaining:
        try:
            ball, grasp = next_grasp(remaining, gripper)
        except ValueError as exc:
            if not lines:
                raise
            lines.append(f'预计暂停 · {exc}')
            break
        lines.append(describe_pick(ball, grasp, offsets))
        remaining.remove(ball)
    return '\n'.join(lines)


def preview_pick_id(targets, gripper):
    try:
        ball, _ = next_grasp(targets, gripper)
    except ValueError:
        return None
    return ball['track_id']


def mark_pick(image, measurements, track_id):
    """Mark the selected sphere, keeping the camera frame and nearby centers clear."""
    if track_id is None:
        return image
    height, width = image.shape[:2]
    centers = {}
    for item in measurements:
        point = item.get('center_pixel')
        if point is None:
            continue
        x, y = point
        if 0 <= x < width and 0 <= y < height:
            centers[item['track_id']] = (round(x), round(y))
    if track_id not in centers:
        return image
    x, y = centers.pop(track_id)
    distance = min((math.dist((x, y), pt) for pt in centers.values()), default=40)
    radius = max(5, min(16, round(distance * .5)))
    label = f'PICK #{track_id}'
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(label, font, .8, 2)

    # Keep both the arrow and its label clear of other balls and the image edge.
    def clearance(direction):
        dx, dy = direction
        bx, by = x + dx * (50 + tw // 2), y + dy * 56
        edge = min(bx - tw // 2 - 12, width - bx - tw // 2 - 12, by - 20, height - by - 20)
        if edge < 0:
            return edge
        space = 80
        for px, py in centers.values():
            label_gap = math.hypot(max(0, abs(px - bx) - tw // 2 - 12), max(0, abs(py - by) - 21))
            space = min(space, label_gap, math.hypot(px - x - dx * 28, py - y - dy * 28))
        return space

    dx, dy = max(((1, 1), (-1, 1), (1, -1), (-1, -1)), key=clearance)
    left = x + 40 if dx > 0 else x - 60 - tw
    mid = y + dy * 56
    start = (x + dx * 56, mid)
    tip = (x + dx * (radius + 4), y + dy * (radius + 4))
    marked = image.copy()
    ink, cyan = (25, 24, 18), (255, 245, 0)
    for color, stroke in ((ink, 6), (cyan, 3)):
        cv2.circle(marked, (x, y), radius, color, stroke, cv2.LINE_AA)
        cv2.arrowedLine(marked, start, tip, color, stroke, cv2.LINE_AA, tipLength=.24)
    cv2.rectangle(marked, (left - 2, mid - 21), (left + tw + 22, mid + 21), ink, -1)
    cv2.rectangle(marked, (left, mid - 19), (left + tw + 20, mid + 19), cyan, -1)
    cv2.putText(marked, label, (left + 10, mid + th // 2), font, .8, ink, 2, cv2.LINE_AA)
    return marked


class PickPanel:
    def __init__(self, robot, ip):
        self.robot, self.ip = robot, ip
        self.root = tk.Tk()
        self.root.title('钢珠视觉与夹取控制')
        self.root.minsize(850, 540)
        self.root.protocol('WM_DELETE_WINDOW', self.exit)
        self.root.bind('<Escape>', lambda _: self.stop())
        self.closed = False
        self.cycle = None
        self.sort_batch = None
        self.keep_failed_groups = False
        self.regroup_requested = False
        self.restore_requested = False
        self.pending_start = self.approved_start = None
        self.return_requested = False
        self.connection = None
        self.locked = self.latest = None
        self.fault = False
        self.require_frame_after = 0.
        self.gripper = Gripper()
        self.select_requested = False
        self.port = tk.StringVar(self.root)
        self.open_angle = tk.StringVar(self.root, '70')
        self.close_angle = tk.StringVar(self.root, '90')
        self.travel_speed = tk.StringVar(self.root, '250')
        self.approach_speed = tk.StringVar(self.root, '80')
        self.state = tk.StringVar(self.root, '等待相机画面')
        self.preview_state = tk.StringVar(self.root, '实时画面')
        self.vision_summary = tk.StringVar(self.root, '等待视觉状态')
        self.group_summary = tk.StringVar(self.root, '等待稳定的直径分组')
        self.servo_state = tk.StringVar(self.root, '夹爪实际位置未确认')
        self.padding = tk.IntVar(self.root, 12)
        self.blur = tk.IntVar(self.root, 0)
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)
        self.vision_status = ttk.Label(self.root, textvariable=self.vision_summary, padding=(10, 5))
        self.vision_status.grid(row=0, column=0, sticky='ew')
        self.turn_summary = tk.StringVar(self.root, '高位转向 · 确认到位后继续')
        ttk.Label(self.root, textvariable=self.turn_summary, padding=(8, 5)).grid(row=0, column=1, sticky='w')
        self.preview = tk.Canvas(self.root, bg='#17191c', highlightthickness=0)
        self.preview.grid(row=1, column=0, sticky='nsew', padx=(10, 6), pady=(0, 10))
        self.preview.create_text(22, 25, text='正在接收相机画面', fill='white', anchor='nw', tags='waiting')
        self.image_slot = self.preview.create_image(0, 0, anchor='center')
        sidebar = ttk.Frame(self.root, padding=(8, 10))
        sidebar.grid(row=1, column=1, sticky='ns')
        ttk.Label(sidebar, textvariable=self.preview_state).pack(anchor='w')
        self.table = ttk.Treeview(sidebar, columns=('id', 'size', 'diameter', 'x', 'y'), show='headings', height=6)
        for column, title, width in (('id', '编号', 48), ('size', '放置位', 56), ('diameter', '直径 mm', 65),
                                     ('x', '基座 X', 65), ('y', '基座 Y', 65)):
            self.table.heading(column, text=title)
            self.table.column(column, width=width, anchor='center', stretch=False)
        for key, (_, _, (b, g, r)) in SORT_SIZES.items():
            self.table.tag_configure(key, background=f'#{r:02x}{g:02x}{b:02x}', foreground='#17191c')
        self.table.pack(fill='x', pady=(5, 4))
        ttk.Label(sidebar, textvariable=self.group_summary, wraplength=290).pack(anchor='w', pady=(0, 4))
        self.lock_button = ttk.Button(sidebar, text='确定画面并保存坐标', command=self.lock_frame)
        self.lock_button.pack(fill='x', pady=3)
        self.live_button = ttk.Button(sidebar, text='返回实时画面', command=self.unlock)
        self.live_button.pack(fill='x', pady=3)
        self.roi_button = ttk.Button(sidebar, text='重选钢珠区域', command=self.select_area)
        self.roi_button.pack(fill='x', pady=3)
        gripper = ttk.LabelFrame(sidebar, text='夹爪', padding=6)
        gripper.pack(fill='x', pady=8)
        self.port_box = ttk.Combobox(gripper, textvariable=self.port, state='readonly', width=10)
        self.port_box.grid(row=0, column=0, padx=(0, 3), sticky='ew')
        self.refresh_button = ttk.Button(gripper, text='刷新串口', command=self.refresh_ports)
        self.refresh_button.grid(row=0, column=1, sticky='ew')
        ttk.Label(gripper, text='张开角 °').grid(row=1, column=0, sticky='w')
        ttk.Label(gripper, text='闭合角 °').grid(row=1, column=1, sticky='w')
        self.open_entry = ttk.Entry(gripper, textvariable=self.open_angle, width=10)
        self.close_entry = ttk.Entry(gripper, textvariable=self.close_angle, width=10)
        self.open_entry.grid(row=2, column=0, sticky='ew', padx=(0, 3))
        self.close_entry.grid(row=2, column=1, sticky='ew')
        self.open_button = ttk.Button(gripper, text='打开夹爪', command=lambda: self.manual('open'))
        self.close_button = ttk.Button(gripper, text='闭合夹爪', command=lambda: self.manual('close'))
        self.open_button.grid(row=3, column=0, sticky='ew', pady=4)
        self.close_button.grid(row=3, column=1, sticky='ew', pady=4)
        ttk.Label(gripper, textvariable=self.servo_state, wraplength=210).grid(row=4, columnspan=2, sticky='w')
        self.start_button = ttk.Button(sidebar, text='开始依次夹取', command=self.start)
        self.start_button.pack(fill='x', pady=(3, 7))
        self.return_button = ttk.Button(sidebar, text='返回观察位', command=self.return_to_observation)
        self.return_button.pack(fill='x', pady=(0, 5))
        speeds = ttk.LabelFrame(sidebar, text='命令速度（mm/s）', padding=6)
        speeds.pack(fill='x', pady=(0, 6))
        ttk.Label(speeds, text='最大移速').grid(row=0, column=0, sticky='w', padx=(0, 10))
        ttk.Label(speeds, text='接近速度').grid(row=0, column=1, sticky='w')
        self.travel_entry = ttk.Entry(speeds, textvariable=self.travel_speed, width=10)
        self.approach_entry = ttk.Entry(speeds, textvariable=self.approach_speed, width=10)
        self.travel_entry.grid(row=1, column=0, sticky='ew', padx=(0, 10))
        self.approach_entry.grid(row=1, column=1, sticky='ew')
        ttk.Label(speeds, text=f'XY、Z 最后 {APPROACH_MM:g} mm 减速').grid(row=2, columnspan=2, sticky='w')
        bottom = ttk.Frame(self.root, padding=(10, 0, 10, 8))
        bottom.grid(row=2, columnspan=2, sticky='ew')
        self.regroup_button = ttk.Button(bottom, text='重新学习尺寸分组', command=self.request_regroup)
        self.regroup_button.pack(side='left')
        self.restore_button = ttk.Button(bottom, text='恢复上批分组', command=self.restore_groups)
        self.restore_button.pack(side='left', padx=(8, 0))
        self.geometry_button = ttk.Button(bottom, text='爪尖尺寸与抓取预览', command=self.configure_gripper)
        self.geometry_button.pack(side='left', padx=8)
        self.offset_button = ttk.Button(bottom, text='抓取 XY 补偿', command=self.configure_offset)
        self.offset_button.pack(side='left')
        ttk.Spinbox(bottom, from_=0, to=3, width=3, textvariable=self.blur, state='readonly').pack(side='right')
        ttk.Label(bottom, text='模糊 ').pack(side='right')
        ttk.Spinbox(bottom, from_=0, to=35, width=4, textvariable=self.padding, state='readonly').pack(side='right')
        ttk.Label(bottom, text='边框扩张 % ').pack(side='right')
        footer = ttk.Frame(self.root, padding=(10, 0, 10, 8))
        footer.grid(row=3, columnspan=2, sticky='ew')
        self.stop_button = tk.Button(footer, text='急停（软件） · Esc', bg='#a51f2f', fg='white',
                                     activebackground='#8a1825', activeforeground='white',
                                     font=('Microsoft YaHei UI', 12, 'bold'), command=self.stop)
        self.stop_button.pack(side='right', padx=(10, 0), ipady=5)
        self.message_label = ttk.Label(footer, textvariable=self.state, wraplength=600, justify='left')
        self.message_label.pack(side='left', fill='x', expand=True)
        self.widgets = [self.lock_button, self.live_button, self.roi_button, self.refresh_button,
                        self.open_entry, self.close_entry, self.open_button, self.close_button,
                        self.start_button, self.return_button, self.travel_entry, self.approach_entry,
                        self.port_box, self.regroup_button, self.restore_button, self.geometry_button,
                        self.offset_button]
        self.refresh_ports()
        self.root.geometry('1180x790')

    def configure_offset(self):
        if self.cycle or self.sort_batch or self.pending_start or self.approved_start:
            return
        dialog = tk.Toplevel(self.root)
        dialog.transient(self.root)
        OffsetEditor(dialog)
        dialog.grab_set()

    def configure_gripper(self):
        if self.cycle or self.sort_batch or self.pending_start or self.approved_start:
            return
        dialog = tk.Toplevel(self.root)
        dialog.title('相邻钢珠 · 抓取预览')
        dialog.transient(self.root)
        body = ttk.Frame(dialog, padding=14)
        body.pack(fill='both', expand=True)
        fields = (
            ('单边爪面宽度（垂直开合方向，mm）', self.gripper.width_mm),
            ('当前张开角下两指最外侧距离（mm）', self.gripper.outer_span_mm),
            ('观察位闭合方向（基座 X 为 0°，Y 为 90°）', self.gripper.closing_deg),
            ('预留间隙（mm）', self.gripper.margin_mm),
            ('单侧爪尖厚度（沿开合方向，mm）', self.gripper.finger_thickness_mm),
        )
        entries = []
        for row, (label, value) in enumerate(fields):
            ttk.Label(body, text=label).grid(row=row, column=0, sticky='w', pady=4)
            entry = ttk.Entry(body, width=10)
            entry.insert(0, f'{value:g}')
            entry.grid(row=row, column=1, padx=6)
            entries.append(entry)
        output = tk.StringVar(dialog)
        ttk.Label(body, textvariable=output, wraplength=480, justify='left').grid(
            row=len(fields), columnspan=2, sticky='w', pady=10)

        def apply_settings(save_changes):
            try:
                values = [float(entry.get()) for entry in entries]
            except ValueError:
                output.set('请在各输入框中填写数字。')
                return
            try:
                gripper = Gripper(*values)
                if save_changes:
                    self.gripper = gripper
                    if self.locked is not None:
                        self.show_locked()
                    dialog.destroy()
                    self.state.set(f'已应用爪尖参数，内侧净空 {gripper.inner_gap_mm:g} mm，本次运行有效。')
                    return
                gap = f'张开内侧净空 {gripper.inner_gap_mm:g} mm。\n'
                if self.locked is None:
                    output.set(gap + '先点击「确定画面并保存坐标」即可预览各球转角和偏移。')
                else:
                    output.set(gap + '锁定帧预览 · 实际按每次复扫更新\n' +
                               preview_grasps(self.locked[0], gripper, read_offsets()))
            except (ValueError, OSError) as exc:
                output.set(str(exc))

        ttk.Button(body, text='重新预览', command=lambda: apply_settings(False)).grid(row=len(fields) + 1, column=0, sticky='w')
        ttk.Button(body, text='应用', command=lambda: apply_settings(True)).grid(row=len(fields) + 1, column=1)
        apply_settings(False)
        dialog.grab_set()

    def refresh_ports(self):
        ports = ch340_ports()
        self.port_box.configure(values=ports)
        if self.port.get() in ports:
            return
        if DEFAULT_GRIPPER_PORT in ports:
            self.port.set(DEFAULT_GRIPPER_PORT)
        else:
            self.port.set(ports[0] if len(ports) == 1 else '')

    def select_area(self):
        self.unlock()
        self.latest = None
        self.select_requested = True

    @property
    def freeze_sort_groups(self):
        return self.locked is not None or self.sort_batch is not None or self.keep_failed_groups

    def request_regroup(self):
        if self.cycle is not None or self.sort_batch is not None or self.fault:
            return
        self.pending_start = self.approved_start = None
        self.latest = None
        self.unlock()
        self.keep_failed_groups = False
        self.restore_requested = False
        self.regroup_requested = True
        self.state.set('正在重新学习画面中钢珠的尺寸分组。')

    def restore_groups(self):
        if self.cycle is not None or self.sort_batch is not None or self.fault:
            return
        if not LAST_GROUPS.exists():
            self.state.set('暂无已保存的分拣批次。')
            return
        self.pending_start = self.approved_start = None
        self.latest = None
        self.unlock()
        self.regroup_requested = False
        self.restore_requested = True

    def pump(self):
        if self.closed:
            return
        self.root.update()
        if self.cycle is not None and not self.fault and time.monotonic() >= self.cycle.next_due:
            try:
                message = next(self.cycle.iterator)
                if message:
                    self.state.set(message)
                if self.cycle.turn_times:
                    times = ' / '.join(f'{t:.2f}' for t in self.cycle.turn_times)
                    self.turn_summary.set(f'最近转向用时 {times} 秒')
            except StopIteration:
                if self.sort_batch is None:
                    self.end_cycle(self.cycle.completion)
                else:
                    self.wait_for_rescan()
            except (RuntimeError, ValueError, OSError) as exc:
                self.stop(f'流程中断 · {self.cycle.stage}。{exc}')

    def wait_for_rescan(self):
        batch = self.sort_batch
        batch.previous_targets = None
        batch.stable_frames = 0
        batch.observed_count = None
        batch.scan_deadline = time.monotonic() + 10
        self.cycle = None
        self.locked = self.latest = None
        self.require_frame_after = time.time()
        self.preview.itemconfigure(self.image_slot, image='')
        self.table.delete(*self.table.get_children())
        self.preview_state.set('已回观察位 · 等待新画面')
        self.state.set(f'第 {batch.placed + 1} 次夹取动作结束，正在复扫确认。')

    def rescan_after_placement(self):
        batch = self.sort_batch
        if batch is None or self.cycle is not None or self.latest is None:
            return
        placement = batch.placed + 1
        expected = batch.remaining - Counter({batch.active_size: 1})
        if time.monotonic() >= batch.scan_deadline:
            detail = '未获得稳定且数量、分组相符的新坐标。'
            expected_count = sum(expected.values())
            if batch.observed_count is not None and batch.observed_count > expected_count:
                detail = (f'预计剩 {expected_count} 颗，复扫仍检出 {batch.observed_count} 颗。'
                          '请检查是否漏抓或掉回识别区。')
            self.stop(f'第 {placement} 次夹取未通过复扫确认。{detail} 已保留原尺寸分组。')
            return
        image, status = self.latest
        batch.observed_count = None
        try:
            if status['frame_time_unix'] <= self.require_frame_after:
                raise ValueError('等待返程完成后的新画面。')
            targets = frame_targets(status, allow_empty=True)
            batch.observed_count = len(targets)
            if Counter(t['size_class'] for t in targets) != expected:
                raise ValueError('等待剩余钢珠数量和大小分类稳定。')
        except ValueError:
            batch.previous_targets = None
            batch.stable_frames = 0
            return
        if batch.previous_targets is not None:
            try:
                check_current_targets(batch.previous_targets, targets)
            except ValueError:
                batch.stable_frames = 0
        batch.previous_targets = targets
        batch.stable_frames += 1
        if batch.stable_frames < 3:
            return
        try:
            file = self.save_frame(image, status, targets, after_placement=placement)
            batch.remaining = expected
            batch.active_size = None
            batch.placed = placement
            self.state.set(f'第 {placement} 次重新识别 · 剩余 {len(targets)} 颗 · {file.name}')
            if targets:
                self.start_next_ball(targets)
            else:
                self.keep_failed_groups = False
                self.end_cycle(f'分拣结束，观察区未检出剩余钢珠。复扫结果已保存至 {file.name}。')
        except (RuntimeError, ValueError, OSError, KeyError, TypeError) as exc:
            self.stop(f'重新识别后无法继续。{exc}')

    def show(self, image, status):
        # Called with the exact image/status pair from the current detection iteration.
        self.latest = image, status
        if self.locked is None:
            target_id = None
            if self.sort_batch is None:
                title = f"实时画面 · 帧 {status['captured_frames']}"
                try:
                    target_id = preview_pick_id(frame_targets(status), self.gripper)
                except ValueError:
                    pass  # No prediction until this frame can be locked.
            else:
                title = '复扫中 · 等待稳定画面'
            self.display_frame(image, status, title, target_id)
            board = status.get('board_pose') or {}
            pose = status.get('base_pose') or {}
            board_ready = board.get('valid') and board.get('metric_enabled')
            self.vision_summary.set(
                f"棋盘 {'OK' if board_ready else '待确认'}  ·  JAKA 位姿 {pose.get('state') or '待确认'}"
                f"  ·  钢珠 {status.get('ball_count', 0)} 颗  ·  {status.get('fps', 0):.1f} FPS"
            )
            grouping = status.get('size_classification') or {}
            centers = grouping.get('centers_mm', {})
            group_state = grouping.get('state')
            if group_state == 'ready':
                if self.keep_failed_groups:
                    self.group_summary.set(f'保留原分组 · 共 {len(centers)} 组')
                else:
                    self.group_summary.set(f'已分 {len(centers)} 组 · 按直径从大到小对应放置位')
            elif group_state == 'too_many_sizes':
                self.group_summary.set('检测到超过六组直径，暂不能分拣。')
            else:
                self.group_summary.set('等待稳定的直径分组')

    def display_frame(self, image, status, title, target_id):
        measurements = status['ball_measurements']
        self.render(mark_pick(image, measurements, target_id))
        self.preview_state.set(title if target_id is None else f'{title} · 夹取 #{target_id}')
        self.table.delete(*self.table.get_children())
        for ball in measurements:
            xyz = ball.get('center_base_mm')
            if xyz is not None:
                key = ball.get('size_class')
                size = SIZE_NAMES.get(key, '待定')
                diameter = ball.get('diameter_mm_smoothed')
                reading = '--' if diameter is None else f'{diameter:.2f}'
                tags = (key,) if key in SORT_SIZES else ()
                identity = ball['track_id']
                number = f'▶{identity}' if target_id is not None and identity == target_id else identity
                self.table.insert('', 'end', values=(number, size, reading,
                                                     f'{xyz[0]:.2f}', f'{xyz[1]:.2f}'), tags=tags)

    def show_locked(self):
        targets, (image, status) = self.locked
        self.display_frame(image, status, f"已锁定 · 帧 {status['captured_frames']}",
                           preview_pick_id(targets, self.gripper))

    def render(self, image):
        width = self.preview.winfo_width()
        height = self.preview.winfo_height()
        scale = min(max(width, 1) / image.shape[1], max(height, 1) / image.shape[0])
        if width < 10 or height < 10:
            return
        shown = cv2.resize(image, (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))),
                           interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB)))
        self.preview.delete('waiting')
        self.preview.itemconfigure(self.image_slot, image=self.photo)
        self.preview.coords(self.image_slot, width / 2, height / 2)

    def lock_frame(self):
        if self.locked is not None:
            self.state.set('画面已锁定，点击「返回实时画面」可重新选择。')
            return
        try:
            if self.latest is None:
                raise ValueError('等待相机画面。')
            image, status = self.latest
            targets = frame_targets(status)
            if any(item['size_class'] not in SORT_SIZES for item in targets):
                raise ValueError('请等画面中所有钢珠完成直径分组，再锁定。')
            if status['frame_time_unix'] <= self.require_frame_after:
                raise ValueError('等待流程结束后的新画面。')
            file = self.save_frame(image, status, targets)
            # The camera loop replaces fields in the same status dict every frame.
            self.locked = targets, (image, status.copy())
            self.show_locked()
            self.state.set(f'坐标已存到 runtime/pick_frames/{file.name}')
        except (RuntimeError, ValueError, OSError) as exc:
            self.state.set(str(exc))

    def save_frame(self, image, status, targets, *, after_placement=None):
        folder = ROOT / 'runtime' / 'pick_frames'
        folder.mkdir(parents=True, exist_ok=True)
        file = folder / datetime.now().strftime('%Y%m%d_%H%M%S_%f.json')
        ok, encoded = cv2.imencode('.png', image)
        if not ok:
            raise RuntimeError('无法编码识别画面。')
        encoded.tofile(str(file.with_suffix('.png')))
        record = {'image': file.with_suffix('.png').name, 'sequence': status['captured_frames'],
                  'frame_time_unix': status['frame_time_unix'], 'frame': 'JAKA base',
                  'unit': 'mm', 'targets': targets}
        if after_placement is not None:
            record['after_placement'] = after_placement
        save(file, record)
        if after_placement is not None:
            print(f'第 {after_placement} 次重新识别，基座 XY（mm） {targets}，已保存至 {file}', flush=True)
        return file

    def unlock(self):
        self.locked = None
        self.preview_state.set('实时画面')
        self.state.set('等待有效棋盘和位姿，可重新锁定。')

    def angle(self, kind):
        field = self.open_angle if kind == 'open' else self.close_angle
        try:
            value = int(field.get())
            servo_packet(value)
            return value
        except ValueError:
            raise ValueError('请填写已现场确认的张开角或闭合角（0–180°）。') from None

    def manual(self, kind):
        if self.cycle is not None or self.sort_batch is not None or self.fault or self.approved_start:
            return
        try:
            angle = self.angle(kind)
            with open_gripper_port(self.port.get()) as connection:
                send_servo(connection, angle)
            self.servo_state.set(f'已发送 {angle}° · 协议无到位回执')
        except (RuntimeError, ValueError, OSError) as exc:
            self.state.set(str(exc))

    def speeds(self):
        try:
            travel, approach = float(self.travel_speed.get()), float(self.approach_speed.get())
        except ValueError:
            raise ValueError('请填写有效的最大移速和接近速度。') from None
        validate_speeds(travel, approach)
        return travel, approach

    def begin_cycle(self, cycle):
        self.cycle = cycle
        self.reset_return_request()
        for widget in self.widgets:
            widget.state(['disabled'])
        if self.sort_batch is None:
            if self.latest is not None:
                self.display_frame(*self.latest, '正在返程 · 相机预览暂停', None)
            else:
                self.preview_state.set('正在返程 · 相机预览暂停')

    def reset_return_request(self):
        self.return_requested = False
        self.return_button.configure(text='返回观察位')

    def return_to_observation(self):
        if self.fault:
            self.state.set('请确认实体急停状态，重新启动程序。')
            return
        if self.cycle is not None or self.sort_batch is not None or self.pending_start or self.approved_start:
            self.state.set('已有流程在执行或等待确认。可按 Esc 取消。')
            return
        try:
            travel, approach = self.speeds()
            if not self.return_requested:
                self.return_requested = True
                self.return_button.configure(text='确认返程')
                self.state.set('确认竖直抬升、高位转正、相机线缆和横移路径净空，核对夹爪状态后点「确认返程」。Esc 取消。')
                return
            self.reset_return_request()
            teaching = read_json(OUTPUT)
            measured, start = read_pose(self.robot)
            start_matrix, actions = make_return_plan(teaching, self.ip, start, measured, travel, approach)
            print(f'返回观察位请求已确认，起点 XYZ={start[:3]}，目标 XYZ={actions[-1].pose[:3]}', flush=True)
            self.state.set('返程已确认，正在检查沿途逆解。')
            self.begin_cycle(PickCycle(self.robot, None, start, start_matrix, actions,
                                       completion='机械臂已返回观察位。', recovering=True))
        except (RuntimeError, ValueError, OSError, KeyError, TypeError) as exc:
            self.reset_return_request()
            message = f'无法返回观察位。{exc}'
            self.state.set(message)
            record_interruption(message)

    def start(self):
        if (self.cycle is not None or self.sort_batch is not None or self.fault or getattr(self, 'pending_start', None)
                or getattr(self, 'approved_start', None)):
            return
        self.reset_return_request()
        try:
            if self.locked is None:
                raise ValueError('请先确定画面并保存坐标。')
            opened, closed = self.angle('open'), self.angle('close')
            targets, _ = self.locked
            teaching = read_json(OUTPUT)
            placements = read_json(PLACE_POSES)
            options = (teaching, placements, opened, closed, *self.speeds())
            # Keep the confirmed correction for the entire batch, including rescans.
            batch = SortBatch(options, Counter(t['size_class'] for t in targets),
                              self.gripper, offsets=read_offsets())
            _, matrix, _ = make_plan(teaching, placements, self.ip, targets, *options[2:],
                                     offsets=batch.offsets)
            if self.port.get() not in ch340_ports():
                raise ValueError('请选择现场夹爪的 CH340 串口。')
            self.state.set('正在等下一张有效画面核对锁定坐标。')
            self.pending_start = (targets, matrix, batch, time.monotonic() + 8)
        except (RuntimeError, ValueError, OSError, KeyError, TypeError) as exc:
            self.state.set(str(exc))

    def prepare_start(self):
        pending = getattr(self, 'pending_start', None)
        if pending is None or self.latest is None:
            return
        targets, matrix, batch, deadline = pending
        gripper = batch.gripper
        if time.monotonic() > deadline:
            self.pending_start = None
            self.state.set('未等到同时有效的棋盘、位姿和目标，请重新锁定。')
            return
        try:
            current = frame_targets(self.latest[1])
        except ValueError:
            return
        self.pending_start = None
        try:
            if self.locked is None or self.locked[0] is not targets:
                raise ValueError('锁定画面已更新，请重新开始。')
            ordered = check_current_targets(targets, current)
            preview = preview_grasps(ordered, gripper, batch.offsets)
            measured, _ = read_pose(self.robot)
            mm, deg = difference(matrix, measured)
            if mm > .5 or deg > .25:
                raise ValueError('机械臂未停在已保存的视觉识别位。')
            self.display_frame(*self.latest, '待确认', preview_pick_id(ordered, gripper))
            # A modal dialog can outlive the frame. Re-lock on the next frame after approval.
            if not messagebox.askokcancel('确认夹取',
                    f'爪面宽 {gripper.width_mm:g} mm，张开外宽 {gripper.outer_span_mm:g} mm，'
                    f'内侧净空 {gripper.inner_gap_mm:g} mm，'
                    f'闭合方向 {gripper.closing_deg:g}°，预留 {gripper.margin_mm:g} mm。\n'
                    f'本批基座固定补偿为{batch.offsets.describe()}。\n'
                    f'自动避让偏移：{"开启" if ALLOW_NEIGHBOR_SHIFT else "关闭"}。\n'
                    '高位转向和转回不限时，连续两次确认到位后继续。按 Esc 可请求停止。\n'
                    f'程序会按第 6 轴余量选择转向，单侧最多 {MAX_ALTERNATE_TURN_DEG:g}°。'
                    '请确认两侧转向时相机和线缆均有净空。\n'
                    f'当前帧预计方案（每次复扫后重算）\n{preview}\n\n'
                    f'将分拣 {len(targets)} 颗钢珠。每颗夹取后抬升 {LIFT_MM:g} mm，送到对应放置位，'
                    f'释放后抬升 {LIFT_MM:g} mm 并回观察位。下一颗按重新识别的坐标夹取。\n'
                    '请确认钢珠固定、爪尖参数与开合角已核对，放置及相机随法兰转动的路径净空，'
                    '并有人在实体急停旁。', parent=self.root):
                self.show_locked()
                self.state.set('已取消开始。')
                return
            self.require_start_frame = time.time()
            self.approved_start = (targets, batch, self.port.get(), time.monotonic() + 8)
            self.state.set('等待确认后的新画面。')
        except (RuntimeError, ValueError, OSError) as exc:
            self.state.set(str(exc))

    def start_if_fresh(self):
        pending = getattr(self, 'approved_start', None)
        if pending is None or self.latest is None:
            return
        targets, batch, port, deadline = pending
        if time.monotonic() > deadline:
            self.approved_start = None
            self.state.set('确认后没有可用的新画面，请重新开始。')
            return
        status = self.latest[1]
        if status['frame_time_unix'] <= self.require_start_frame:
            return
        try:
            current = frame_targets(status)
        except ValueError:
            return
        self.approved_start = None
        try:
            if self.locked is None or self.locked[0] is not targets:
                raise ValueError('锁定画面已更新，请重新开始。')
            ordered = check_current_targets(targets, current)
            centers = status.get('size_classification', {}).get('centers_mm')
            if centers:
                save(LAST_GROUPS, {'ip': self.ip, 'centers_mm': centers})
            self.connection = open_gripper_port(port)
            self.sort_batch = batch
            self.start_next_ball(ordered)
        except (RuntimeError, ValueError, OSError, KeyError, TypeError) as exc:
            self.end_cycle(f'无法开始分拣。{exc}')

    def start_next_ball(self, targets):
        batch = self.sort_batch
        ball, grasp = next_grasp(targets, batch.gripper)
        teaching, placements, *params = batch.plan_args
        pose, matrix, actions = make_plan(teaching, placements, self.ip, [ball], *params,
                                          grasp=grasp, offsets=batch.offsets)
        alternate_actions = None
        if grasp.turn_deg:
            opposite_turn = grasp.turn_deg - math.copysign(180., grasp.turn_deg)
            if abs(opposite_turn) <= MAX_ALTERNATE_TURN_DEG:
                opposite = replace(grasp, turn_deg=opposite_turn)
                _, _, alternate_actions = make_plan(teaching, placements, self.ip, [ball], *params,
                                                     grasp=opposite, offsets=batch.offsets)
        self.display_frame(*self.latest, '正在执行', ball['track_id'])
        description = describe_pick(ball, grasp, batch.offsets)
        self.state.set(description)
        print(description, flush=True)
        batch.active_size = ball['size_class']
        self.begin_cycle(PickCycle(self.robot, self.connection, pose, matrix, actions,
                                   alternate_actions=alternate_actions))

    def end_cycle(self, message):
        if self.cycle is not None:
            self.preview.itemconfigure(self.image_slot, image='')
            self.table.delete(*self.table.get_children())
        self.cycle = None
        self.sort_batch = None
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        self.require_frame_after = time.time()
        self.latest = None
        self.unlock()
        self.state.set(message)
        for widget in self.widgets:
            widget.state(['!disabled'])
        self.servo_state.set('请现场确认夹爪状态 · 协议无回执')

    def stop(self, message='已请求软件停止。后续动作已取消，请确认现场状态。'):
        self.pending_start = self.approved_start = None
        self.reset_return_request()
        interrupted = self.cycle is not None or self.sort_batch is not None
        if self.sort_batch is not None:
            self.keep_failed_groups = True
        if self.cycle is not None:
            try:
                self.cycle.abort()
            except (ValueError, RuntimeError, OSError) as exc:
                self.fault = True
                self.state.set(f'软件停止未获确认，请立即使用实体急停。{exc}')
                self.cycle.iterator.close()
                record_interruption(f'{message} {self.state.get()}')
                return
        if self.fault:
            self.state.set('请确认实体急停状态，重新启动程序。')
            return
        if interrupted:
            record_interruption(message)
        self.end_cycle(message)

    def exit(self):
        self.stop()
        if not self.fault:
            self.closed = True

    def shutdown(self):
        try:
            self.stop()
        finally:
            if self.connection is not None:
                self.connection.close()
            self.root.destroy()
