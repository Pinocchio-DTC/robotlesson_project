"""Tk panel over the same annotated frame used by the vision pipeline."""
import time
import tkinter as tk
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from tkinter import messagebox, ttk

import cv2
from PIL import Image, ImageTk

from handeye import difference
from jaka_handeye import ROOT, read_json, read_pose
from jaka_pick import (APPROACH_MM, LIFT_MM, PLACE_POSES, SIZE_NAMES, PickCycle, ch340_ports,
                       check_current_targets, frame_targets, make_plan,
                       make_return_plan, open_gripper_port, send_servo, servo_packet,
                       validate_speeds)
from jaka_teach import OUTPUT, save
from sorting_sizes import SORT_SIZES

SORT_RANK = {key: index for index, key in enumerate(SORT_SIZES)}
DEFAULT_GRIPPER_PORT = 'COM10'


@dataclass
class SortBatch:
    plan_args: tuple
    remaining: Counter
    active_size: str | None = None
    placed: int = 0
    previous_targets: list | None = None
    stable_frames: int = 0
    scan_deadline: float = 0.
    observed_count: int | None = None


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
        self.pending_start = self.approved_start = None
        self.return_requested = False
        self.connection = None
        self.locked = self.latest = None
        self.fault = False
        self.require_frame_after = 0.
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
        self.vision_status.grid(row=0, column=0, columnspan=2, sticky='ew')
        self.preview = tk.Canvas(self.root, bg='#17191c', highlightthickness=0)
        self.preview.grid(row=1, column=0, sticky='nsew', padx=(10, 6), pady=(0, 10))
        self.preview.create_text(22, 25, text='正在接收相机画面', fill='white', anchor='nw', tags='waiting')
        self.image_slot = self.preview.create_image(0, 0, anchor='center')
        sidebar = ttk.Frame(self.root, padding=(8, 10))
        sidebar.grid(row=1, column=1, sticky='ns')
        ttk.Label(sidebar, textvariable=self.preview_state).pack(anchor='w')
        self.table = ttk.Treeview(sidebar, columns=('id', 'size', 'diameter', 'x', 'y'), show='headings', height=6)
        for column, title, width in (('id', '编号', 36), ('size', '放置位', 56), ('diameter', '直径 mm', 65),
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
                        self.port_box, self.regroup_button]
        self.refresh_ports()
        self.root.geometry('1180x790')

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
        self.regroup_requested = True
        self.state.set('正在重新学习画面中钢珠的尺寸分组。')

    def pump(self):
        if self.closed:
            return
        self.root.update()
        if self.cycle is not None and not self.fault and time.monotonic() >= self.cycle.next_due:
            try:
                message = next(self.cycle.iterator)
                if message:
                    self.state.set(message)
            except StopIteration:
                if self.sort_batch is None:
                    self.end_cycle(self.cycle.completion)
                else:
                    self.wait_for_rescan()
            except (RuntimeError, ValueError, OSError) as exc:
                self.stop(f'流程中断。{exc}')

    def wait_for_rescan(self):
        batch = self.sort_batch
        batch.previous_targets = None
        batch.stable_frames = 0
        batch.observed_count = None
        batch.scan_deadline = time.monotonic() + 10
        self.cycle = None
        self.locked = self.latest = None
        self.require_frame_after = time.time()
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
                self.start_next_ball(min(targets, key=lambda target: SORT_RANK[target['size_class']]))
            else:
                self.keep_failed_groups = False
                self.end_cycle(f'分拣结束，观察区未检出剩余钢珠。复扫结果已保存至 {file.name}。')
        except (RuntimeError, ValueError, OSError, KeyError, TypeError) as exc:
            self.stop(f'重新识别后无法继续。{exc}')

    def show(self, image, status):
        # Called with the exact image/status pair from the current detection iteration.
        self.latest = image, status
        if self.locked is None:
            self.render(image)
            self.preview_state.set(f"实时画面 · 帧 {status['captured_frames']}")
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
            for row in self.table.get_children():
                self.table.delete(row)
            for ball in status['ball_measurements']:
                xyz = ball.get('center_base_mm')
                if xyz is not None:
                    key = ball.get('size_class')
                    size = SIZE_NAMES.get(key, '待定')
                    diameter = ball.get('diameter_mm_smoothed')
                    reading = '--' if diameter is None else f'{diameter:.2f}'
                    tags = (key,) if key in SORT_SIZES else ()
                    self.table.insert('', 'end', values=(ball['track_id'], size, reading,
                                                         f'{xyz[0]:.2f}', f'{xyz[1]:.2f}'), tags=tags)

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
            self.locked = targets, status
            self.render(image)
            self.preview_state.set(f"已锁定 · 帧 {status['captured_frames']} · {len(targets)} 颗")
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
        text = '正在执行 · 显示锁定画面' if self.locked else '正在执行 · 相机预览暂停'
        self.preview_state.set(text)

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
                self.state.set('确认抬升和横移路径净空、夹爪状态安全后，再点「确认返程」。Esc 取消。')
                return
            self.reset_return_request()
            teaching = read_json(OUTPUT)
            measured, start = read_pose(self.robot)
            start_matrix, actions = make_return_plan(teaching, self.ip, start, measured, travel, approach)
            print(f'返回观察位请求已确认，起点 XYZ={start[:3]}，目标 XYZ={actions[-1].pose[:3]}', flush=True)
            self.state.set('返程已确认，正在检查沿途逆解。')
            self.begin_cycle(PickCycle(self.robot, None, start, start_matrix, actions,
                                       completion='机械臂已返回观察位。'))
        except (RuntimeError, ValueError, OSError, KeyError, TypeError) as exc:
            self.reset_return_request()
            self.state.set(f'无法返回观察位。{exc}')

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
            _, matrix, _ = make_plan(teaching, placements, self.ip, targets, *options[2:])
            if self.port.get() not in ch340_ports():
                raise ValueError('请选择现场夹爪的 CH340 串口。')
            self.state.set('正在等下一张有效画面核对锁定坐标。')
            self.pending_start = (targets, matrix, options, time.monotonic() + 8)
        except (RuntimeError, ValueError, OSError, KeyError, TypeError) as exc:
            self.state.set(str(exc))

    def prepare_start(self):
        pending = getattr(self, 'pending_start', None)
        if pending is None or self.latest is None:
            return
        targets, matrix, options, deadline = pending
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
            check_current_targets(targets, current)
            measured, _ = read_pose(self.robot)
            mm, deg = difference(matrix, measured)
            if mm > .5 or deg > .25:
                raise ValueError('机械臂未停在已保存的视觉识别位。')
            # A modal dialog can outlive the frame. Re-lock on the next frame after approval.
            if not messagebox.askokcancel('确认夹取',
                    f'将分拣 {len(targets)} 颗钢珠。每颗夹取后抬升 {LIFT_MM:g} mm，送到对应放置位，'
                    f'释放后抬升 {LIFT_MM:g} mm 并回观察位。下一颗按重新识别的坐标夹取。\n'
                    '请确认钢珠固定、夹爪角度已试验、整段路径净空，并有人在实体急停旁。', parent=self.root):
                self.state.set('已取消开始。')
                return
            self.require_start_frame = time.time()
            self.approved_start = (targets, options, self.port.get(), time.monotonic() + 8)
            self.state.set('等待确认后的新画面。')
        except (RuntimeError, ValueError, OSError) as exc:
            self.state.set(str(exc))

    def start_if_fresh(self):
        pending = getattr(self, 'approved_start', None)
        if pending is None or self.latest is None:
            return
        targets, options, port, deadline = pending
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
            self.connection = open_gripper_port(port)
            self.sort_batch = SortBatch(options, Counter(t['size_class'] for t in ordered))
            self.start_next_ball(min(ordered, key=lambda target: SORT_RANK[target['size_class']]))
        except (RuntimeError, ValueError, OSError, KeyError, TypeError) as exc:
            self.end_cycle(f'无法开始分拣。{exc}')

    def start_next_ball(self, ball):
        batch = self.sort_batch
        teaching, placements, *params = batch.plan_args
        pose, matrix, actions = make_plan(teaching, placements, self.ip, [ball], *params)
        batch.active_size = ball['size_class']
        self.begin_cycle(PickCycle(self.robot, self.connection, pose, matrix, actions))

    def end_cycle(self, message):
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
        if self.sort_batch is not None:
            self.keep_failed_groups = True
        if self.cycle is not None:
            try:
                self.cycle.abort()
            except (ValueError, RuntimeError, OSError) as exc:
                self.fault = True
                self.state.set(f'软件停止未获确认，请立即使用实体急停。{exc}')
                self.cycle.iterator.close()
                return
        if self.fault:
            self.state.set('请确认实体急停状态，重新启动程序。')
            return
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
