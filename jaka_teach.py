"""Two-point JAKA teaching. No camera access or motion commands."""
import argparse
from datetime import datetime
from itertools import combinations
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

from handeye import difference, transform
from jaka_handeye import DEFAULT_SDK, ROOT, checked, load_sdk, read_json, read_pose

OUTPUT = ROOT / "runtime" / "jaka_teach.json"
DRAFT = OUTPUT.with_suffix(".draft.json")


def capture(robot):
    samples = []
    for i in range(5):
        if i:
            time.sleep(0.15)
        start = time.monotonic()
        status = robot.is_in_pos()
        # Some SDK sessions briefly report ERR_COMMUNICATION_ERR after login.
        # Only wait before the first sample. Never bridge gaps in a sample set.
        if not i:
            for _ in range(5):
                if not status or status[0] != -3:
                    break
                time.sleep(0.2)
                start = time.monotonic()
                status = robot.is_in_pos()
        if checked(status, "读取到位状态") != 1:
            raise ValueError("机械臂未到位，请停稳后再采集")
        matrix, tcp = read_pose(robot)
        if time.monotonic() - start > 0.4:
            raise ValueError("反馈超时，请重新采集")
        values = np.asarray(tcp, dtype=float)
        if values.shape != (6,) or not np.isfinite(values).all():
            raise ValueError("实际位姿无效")
        samples.append(matrix)
    for a, b in combinations(samples, 2):
        mm, deg = difference(a, b)
        if mm > 0.25 or deg > 0.15:
            raise ValueError("末端未停稳，请重新采集")
    return {"time": datetime.now().astimezone().isoformat(timespec="seconds"),
            "tcp_mm_rad": values.tolist(), "T_base_tool": matrix.tolist()}


def read_stationary(args):
    robot = load_sdk(args.sdk).RC(args.ip)
    checked(robot.login(), "登录 JAKA")
    try:
        return capture(robot)
    finally:
        checked(robot.logout(), "注销 JAKA")


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
        tmp.write(body.encode("utf-8"))
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def show(label, point):
    x, y, z, rx, ry, rz = point["tcp_mm_rad"]
    print(f"{label}  {point['time']}\n  X {x:.3f}   Y {y:.3f}   Z {z:.3f} mm"
          f"\n  RPY {rx:.6f}   {ry:.6f}   {rz:.6f} rad")


def validate_point(point):
    pose = np.asarray(point["tcp_mm_rad"], dtype=float)
    matrix = np.asarray(point["T_base_tool"], dtype=float)
    if (pose.shape != (6,) or not np.isfinite(pose).all() or matrix.shape != (4, 4)
            or not np.allclose(matrix, transform(matrix[:3, :3], pose[:3]))):
        raise ValueError("记录的位姿无效，请重新示教")
    return matrix


def finish(draft, grasp):
    a = validate_point(draft["recognition"])
    b = validate_point(grasp)
    if b[2, 3] >= a[2, 3] - 0.25:
        raise ValueError("抓取位应低于识别位，请核对两次示教的位置")
    return dict(draft, grasp_reference=grasp, grasp_z_mm=float(b[2, 3]),
                orientation_difference_deg=difference(a, b)[1])


def choose(prompt, options):
    while True:
        key = input(prompt).strip().lower()
        if key == "q":
            raise SystemExit(0)
        if key in options:
            return key


def teach(args):
    print("JAKA 两步示教  |  只读  |  Q 回车退出")
    print("请在示教器上选择低速手动模式。程序不控制运动、速度或使能。")
    print(f"控制器 {args.ip}   基坐标系 0   法兰 0")
    config = dict(ip=args.ip, user_frame_id=0, tool_id=0)
    draft = None
    if OUTPUT.exists():
        old = read_json(OUTPUT)
        print(f"已有记录（{old['ip']}），抓取法兰 Z = {old['grasp_z_mm']:.3f} mm")
    if DRAFT.exists():
        prev = read_json(DRAFT)
        if all(prev.get(k) == v for k, v in config.items()):
            validate_point(prev["recognition"])
            show("上次未完成的识别位", prev["recognition"])
            if choose("2 继续采集抓取位，1 重新示教，Q 退出 > ", ("1", "2")) == "2":
                draft = prev
        else:
            choose("草稿来自其他控制器或坐标系。输入 1 重新示教，Q 退出 > ", ("1",))
            print("重新采集后将替换旧草稿。")
    while True:
        label = "第 1 步 · 识别位" if draft is None else "第 2 步 · 抓取位"
        print("\n" + label)
        if draft is None:
            print("用示教器将末端置于预定观察位置，确认相机视野合适。")
        else:
            print("用示教器将夹具置于实际抓取姿态和高度。只取此时法兰 Z 作为抓取高度。")
            print("输入 1 回车可重采识别位。")
        if choose("停稳后按回车读取，Q 退出 > ", ("", "1") if draft else ("",)) == "1":
            draft = None
            continue
        try:
            point = read_stationary(args)
            show(label, point)
            if draft is not None:
                record = finish(draft, point)
                print(f"抓取法兰 Z = {record['grasp_z_mm']:.3f} mm，"
                      f"两次姿态相差 {record['orientation_difference_deg']:.2f}°")
                print("抓取高度仅适用于示教时的夹具、抓取姿态和工作面。")
        except (RuntimeError, ValueError, OSError) as exc:
            print("本次未记录。", exc)
            continue
        if choose("Y 确认，回车重采，Q 退出 > ", ("y", "")) != "y":
            continue
        if draft is None:
            draft = dict(config, recognition=point)
            save(DRAFT, draft)
            print("识别位已存为草稿，可退出后继续。")
            continue
        if OUTPUT.exists():
            backup = OUTPUT.with_suffix(datetime.now().strftime(".%Y%m%d_%H%M%S_%f.json"))
            backup.write_bytes(OUTPUT.read_bytes())
            print("旧记录已备份到", backup)
        save(OUTPUT, record)
        DRAFT.unlink(missing_ok=True)
        print("两步示教完成，已保存到", OUTPUT)
        return


def main():
    parser = argparse.ArgumentParser(description="只读采集 JAKA 识别位和抓取法兰高度")
    parser.add_argument("--ip", default="10.5.5.100")
    parser.add_argument("--sdk", default=os.getenv("JAKA_SDK_DIR", str(DEFAULT_SDK)))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="只读检查当前位姿，不保存")
    mode.add_argument("--show", action="store_true", help="离线查看已保存的完整记录")
    args = parser.parse_args()
    if args.check:
        show("当前法兰位姿（未保存）", read_stationary(args))
    elif args.show:
        if not OUTPUT.exists():
            print("尚无完整示教记录。")
            return
        result = read_json(OUTPUT)
        print("控制器", result["ip"])
        show("识别位", result["recognition"])
        show("抓取参考位", result["grasp_reference"])
        print(f"抓取法兰 Z = {result['grasp_z_mm']:.3f} mm")
    else:
        teach(args)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("已退出。")
    except (RuntimeError, ValueError, OSError, ImportError, KeyError, TypeError) as error:
        sys.exit(f"示教失败：{error}")
