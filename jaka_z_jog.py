"""Hold a movement key to jog the JAKA flange along a base axis."""
import argparse
import ctypes
from ctypes import wintypes
import math
import os
import time
import tkinter as tk
from tkinter import ttk

import numpy as np

from handeye import difference
from jaka_handeye import DEFAULT_SDK, checked, load_sdk, read_pose

SEGMENT_MM = 3.0
MIN_SPEED_MM_S = 2
DEFAULT_SPEED_MM_S = 4
MOVE_KEYS = {
    "w": (0, 1), "s": (0, -1),
    "a": (1, 1), "d": (1, -1),
    "r": (2, 1), "f": (2, -1),
}
SPEED_KEYS = {"up": 1, "down": -1}


class WindowsKeyboard:
    """Read physical key and foreground state between SDK calls."""

    def __init__(self, root):
        user32 = ctypes.WinDLL("user32")
        self.key_state = user32.GetAsyncKeyState
        self.key_state.argtypes = (ctypes.c_int,)
        self.key_state.restype = ctypes.c_short
        self.foreground = user32.GetForegroundWindow
        self.foreground.argtypes = ()
        self.foreground.restype = wintypes.HWND
        ancestor = user32.GetAncestor
        ancestor.argtypes = (wintypes.HWND, wintypes.UINT)
        ancestor.restype = wintypes.HWND
        self.window = ancestor(root.winfo_id(), 2)
        if not self.window:
            raise RuntimeError("无法获取点动窗口句柄。")

    def has_focus(self):
        return self.foreground() == self.window

    def movement_keys(self):
        return {key for key in MOVE_KEYS if self.key_state(ord(key.upper())) & 0x8000}


def require_state(robot, method, expected):
    actual = checked(getattr(robot, method)(), method)
    if actual != expected:
        raise RuntimeError(f"{method} 状态异常（{actual!r}）")


def ready(robot):
    for method, expected in (("get_robot_state", (0, 1, 1)), ("get_program_state", 0),
                             ("is_in_estop", 0), ("is_in_collision", 0), ("is_in_drag_mode", 0),
                             ("is_in_servomove", 0), ("is_in_pos", 1)):
        require_state(robot, method, expected)
    rate = checked(robot.get_rapidrate(), "读取控制器速度倍率")
    if not 0 < rate <= .25:
        raise RuntimeError("请将控制器速度倍率设在 0% 以上、25% 以内。")
    return rate


class Jog:
    def __init__(self, robot):
        self.robot = robot
        self.target = None
        self.speed = DEFAULT_SPEED_MM_S
        if robot is None:
            self.pose = [439.32, 90.45, 189.27, math.pi, 0., 2.988]
        else:
            ready(robot)
            self.reference, self.pose = read_pose(robot)
            tilt = math.degrees(math.acos(np.clip(-self.reference[2, 2], -1, 1)))
            if tilt > .2:
                raise RuntimeError(f"工具轴偏离基座负 Z 方向 {tilt:.2f}°，请先调平。")

    def change_speed(self, direction):
        self.speed = max(MIN_SPEED_MM_S, self.speed + direction)

    def feedback(self):
        matrix, self.pose = read_pose(self.robot)
        if difference(self.reference, matrix)[1] > .25:
            raise RuntimeError("法兰姿态偏离点动起始姿态。")

    def step(self, axis, direction, still_held):
        if self.target is not None:
            return "等待本步完成。"
        if self.robot is not None:
            self.rate = ready(self.robot)
            self.feedback()
        goal = self.pose.copy()
        goal[axis] += direction * SEGMENT_MM
        if self.robot is None:
            if not still_held():
                return "已松开移动键。"
            self.target = goal
            self.deadline = time.monotonic() + .15
            return "模拟点动中。"
        joint = np.asarray(checked(self.robot.get_actual_joint_position(), "读取关节位置"))
        if joint.shape != (6,) or not np.isfinite(joint).all():
            raise RuntimeError("关节位置反馈无效。")
        for offset in (SEGMENT_MM / 2, SEGMENT_MM):
            waypoint = self.pose.copy()
            waypoint[axis] += direction * offset
            inverse = np.asarray(checked(self.robot.kine_inverse(joint.tolist(), waypoint), "点动逆解"))
            if inverse.shape != (6,) or not np.isfinite(inverse).all() or max(abs(np.degrees(inverse - joint))) > 3:
                raise RuntimeError("点动逆解的关节变化超出预期。")
            joint = inverse
        if not still_held():
            return "移动键已松开或窗口已失焦。"
        self.target = goal
        self.segment_axis = axis
        self.segment_bounds = sorted((self.pose[axis], goal[axis]))
        self.settled = 0
        speed = self.speed
        self.deadline = time.monotonic() + 5. + SEGMENT_MM / (speed * self.rate)
        checked(self.robot.linear_move(goal, 0, False, speed), "发送直线点动")
        return "点动中。"

    def poll(self):
        if self.target is None:
            return False
        if self.robot is None:
            if time.monotonic() < self.deadline:
                return False
            self.pose, self.target = self.target, None
            return True
        require_state(self.robot, "is_in_estop", 0)
        require_state(self.robot, "is_in_collision", 0)
        if abs(checked(self.robot.get_rapidrate(), "读取速度倍率") - self.rate) > .002:
            raise RuntimeError("运动中控制器速度倍率发生变化。")
        self.feedback()
        axis = self.segment_axis
        low, high = self.segment_bounds
        nearest = self.target[:3]
        nearest[axis] = min(high, max(low, self.pose[axis]))
        if math.dist(self.pose[:3], nearest) > .35:
            raise RuntimeError("实际法兰位置偏离本步路径。")
        reached = checked(self.robot.is_in_pos(), "读取到位状态") == 1
        at_target = math.dist(self.pose[:3], self.target[:3]) <= .25
        self.settled = self.settled + 1 if reached and at_target else 0
        if self.settled >= 2:
            self.target = None
            return True
        if time.monotonic() > self.deadline:
            raise RuntimeError("点动等待到位超时。")
        return False

    def stop(self):
        if self.target is not None and self.robot is not None:
            checked(self.robot.motion_abort(), "发送软件停止")
        self.target = None


class JogWindow:
    def __init__(self, root, jog):
        self.root, self.jog = root, jog
        self.enabled = False
        self.held = set()
        self.move_key = None
        self.details = tk.StringVar(root)
        self.status = tk.StringVar(root, "确认运动区域净空后，点击启用点动。")
        root.title("JAKA 三轴键盘点动" + (" · 模拟" if jog.robot is None else ""))
        frame = ttk.Frame(root, padding=18)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="W 前 +X    S 后 −X    A 左 +Y    D 右 −Y\n"
                              "R 上 +Z    F 下 −Z    按住移动，松开停止\n"
                              "↑ 加速    ↓ 减速    Esc 停止并停用").pack(anchor="w")
        ttk.Label(frame, textvariable=self.details).pack(anchor="w", pady=(12, 4))
        ttk.Label(frame, textvariable=self.status, wraplength=440).pack(anchor="w", pady=(0, 12))
        self.enable = ttk.Button(frame, text="启用点动", command=self.arm, takefocus=False)
        self.enable.pack(side="left")
        ttk.Button(frame, text="停止并停用", command=self.disarm, takefocus=False).pack(side="left", padx=8)
        root.bind("<KeyPress>", self.key_press)
        root.update_idletasks()
        self.keyboard = WindowsKeyboard(root) if jog.robot is not None else None
        root.bind("<KeyRelease>", self.key_release)
        root.bind("<FocusOut>", lambda _: root.after_idle(self.check_focus))
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh()
        root.after(50, self.tick)

    def refresh(self):
        x, y, z = self.jog.pose[:3]
        self.details.set(f"法兰 X  {x:.2f}    Y  {y:.2f}    Z  {z:.2f} mm\n"
                         f"下一步命令速度  {self.jog.speed:g} mm/s")

    def arm(self):
        if self.pressed_moves():
            self.status.set("请先松开所有移动键，再启用点动。")
            return
        self.root.focus_set()
        self.enabled = True
        self.held.clear()
        self.enable.state(["disabled"])
        self.status.set("已启用。按住一个移动键，松开停止。")

    def disarm(self, message="已停用点动。"):
        self.enabled = False
        self.held.clear()
        self.move_key = None
        try:
            self.jog.stop()
        except (RuntimeError, OSError) as exc:
            self.enable.state(["disabled"])
            self.status.set(f"软件停止未获确认，请使用现场急停。{exc}")
            return False
        self.enable.state(["!disabled"])
        self.status.set(message)
        return True

    def has_focus(self):
        if self.keyboard is not None:
            return self.keyboard.has_focus()
        focus = self.root.focus_displayof()
        return focus is not None and focus.winfo_toplevel() is self.root

    def check_focus(self):
        if self.enabled and not self.has_focus():
            self.disarm("窗口失去焦点，点动已停用。")

    def pressed_moves(self):
        if self.keyboard is not None:
            return self.keyboard.movement_keys()
        return self.held.intersection(MOVE_KEYS)

    def can_move(self, key):
        return self.enabled and self.has_focus() and self.pressed_moves() == {key}

    def release_motion(self):
        self.move_key = None
        self.jog.stop()
        self.status.set("已请求停止。")

    def key_release(self, event):
        key = event.keysym.lower()
        self.held.discard(key)
        if key == self.move_key:
            try:
                self.release_motion()
            except (RuntimeError, ValueError, OSError) as exc:
                self.disarm(f"点动已停用。{exc}")

    def close(self):
        if self.disarm():
            self.root.destroy()

    def key_press(self, event):
        key = event.keysym.lower()
        if key == "escape":
            self.disarm()
            return "break"
        if not self.enabled or (key not in MOVE_KEYS and key not in SPEED_KEYS):
            return None
        if key not in self.held:
            self.held.add(key)
            try:
                if key in SPEED_KEYS:
                    self.jog.change_speed(SPEED_KEYS[key])
                elif self.move_key is None and self.can_move(key):
                    self.move_key = key
                elif self.move_key is not None and key != self.move_key:
                    self.disarm("同时按下多个移动键，点动已停用。")
                self.refresh()
            except (RuntimeError, ValueError, OSError) as exc:
                self.disarm(f"点动已停用。{exc}")
        return "break"

    def tick(self):
        try:
            self.check_focus()
            key = self.move_key
            if key is not None:
                if not self.can_move(key):
                    self.release_motion()
                else:
                    self.jog.poll()
                    if not self.can_move(key):
                        self.release_motion()
                    elif self.jog.target is None:
                        self.status.set(self.jog.step(*MOVE_KEYS[key], lambda: self.can_move(key)))
            self.refresh()
        except (RuntimeError, ValueError, OSError) as exc:
            self.disarm(f"点动已停用。{exc}")
        self.root.after(50, self.tick)


def main():
    parser = argparse.ArgumentParser(description="使用键盘点动 JAKA 基座 XYZ 三轴")
    parser.add_argument("--ip", default="10.5.5.100")
    parser.add_argument("--sdk", default=os.getenv("JAKA_SDK_DIR", str(DEFAULT_SDK)))
    parser.add_argument("--simulate", action="store_true", help="离线模拟键盘操作")
    args = parser.parse_args()
    robot = None
    jog = None
    try:
        if not args.simulate:
            client = load_sdk(args.sdk).RC(args.ip)
            checked(client.login(), f"登录 JAKA {args.ip}")
            robot = client
            time.sleep(.35)
        jog = Jog(robot)
        root = tk.Tk()
        JogWindow(root, jog)
        root.mainloop()
    finally:
        try:
            if jog is not None:
                jog.stop()
        finally:
            if robot is not None:
                checked(robot.logout(), "注销 JAKA")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError, ImportError, tk.TclError) as exc:
        raise SystemExit(f"点动程序错误。{exc}") from None
