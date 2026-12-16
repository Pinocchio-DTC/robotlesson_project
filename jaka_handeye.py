"""Read-only JAKA Zu 3 eye-in-hand capture, fit and verification."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from handeye import Board, difference, orient_board, residuals, solve, transform

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "runtime" / "handeye"
DEFAULT_SDK = (Path.home() / "Downloads" / "2.3.4" / "2.3.4" / "SDK V2.3.4" /
               "Windows" / "WINDOWS_MSVC_V142_x64" / "Windows" / "python3")
FILE = "handeye_calibration.json"
WINDOW = "JAKA Zu 3 | Hand-eye calibration"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def configuration():
    folder = ROOT / "相机标定"
    return {"camera": read_json(folder / "calibration_1280x960.json"),
            "board": read_json(folder / "handeye_board.json")}


def acquisition_config(config):
    # Older sessions stored a shared board description. Only the note is cosmetic.
    board = {k: v for k, v in config["board"].items() if k != "note"}
    return dict(config, board=board)


def load_sdk(folder):
    folder = Path(folder).resolve()
    if (folder / "x64").is_dir():
        folder /= "x64"
    for name in ("jkrc.pyd", "jakaAPI.dll"):
        if not (folder / name).is_file():
            raise FileNotFoundError(f"缺少 {folder / name}，用 --sdk 指定 SDK 的 python3 目录")
    sys.path.insert(0, str(folder))
    with os.add_dll_directory(str(folder)):
        import jkrc
    return jkrc


def checked(result, name):
    if not result or result[0] != 0:
        raise RuntimeError(f"{name}失败，SDK 返回 {result!r}")
    return result[1] if len(result) > 1 else None


def read_pose(robot):
    if checked(robot.get_user_frame_id(), "读取用户坐标系") != 0:
        raise ValueError("请使用基坐标系（用户坐标系 ID 0）")
    if checked(robot.get_tool_id(), "读取工具坐标系") != 0:
        raise ValueError("请使用末端法兰（工具 ID 0），程序不会改变控制器设置")
    tcp = checked(robot.get_actual_tcp_position(), "读取实际 TCP")
    rot = checked(robot.rpy_to_rot_matrix(list(tcp[3:6])), "转换 RPY 姿态")
    return transform(rot, tcp[:3]), list(tcp)


def capture(camera, robot, board):
    """Bracket new camera frames with actual TCP reads, with no motion commands."""
    _, seq, _ = camera.get()
    ticks = []
    start = time.monotonic()
    for i in range(3):
        tool, tcp = read_pose(robot)
        ticks.append((tool, tcp))
        if i == 2:
            break
        # Let the camera thread discard buffered frames. Do not use the preview pose.
        wait_until = time.monotonic() + 0.20
        while True:
            frame, n, stamp = camera.get()
            if time.monotonic() - start > 3:
                raise ValueError("相机或机械臂反馈超时，请重采")
            if frame is not None and n > seq and stamp >= wait_until:
                seq = n
                break
            time.sleep(0.01)
    if time.monotonic() - stamp > 0.30 or time.monotonic() - start > 3:
        raise ValueError("位姿反馈延迟过高，请重采")
    for i in range(3):
        for j in range(i):
            mm, deg = difference(ticks[i][0], ticks[j][0])
            if mm > 0.25 or deg > 0.15:
                raise ValueError("末端尚未稳定，请停稳后重采")
    target, corners, rms = board.detect(frame)
    return frame, {
        "time": datetime.now().isoformat(timespec="milliseconds"), "sequence": seq,
        "tcp_mm_rad": tcp, "tcp_checks": [item[1] for item in ticks],
        "T_base_tool": tool.tolist(), "T_camera_board": target.tolist(),
        "corners_px": corners.reshape(-1, 2).tolist(), "reprojection_px": rms,
    }


class Session:
    def __init__(self, folder, config=None):
        self.folder = Path(folder)
        self.path = self.folder / FILE
        if self.path.exists():
            self.data = read_json(self.path)
            if config is not None and acquisition_config(self.data["config"]) != acquisition_config(config):
                raise ValueError("相机、棋盘或控制器配置已改变，请新建一批数据")
        elif config is None:
            raise FileNotFoundError(self.path)
        else:
            self.data = {"config": config, "samples": [], "result": None, "validation": None}

    def commit(self, data):
        self.folder.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
        os.replace(temp, self.path)
        self.data = data

    @staticmethod
    def pairs(samples, kind="train"):
        return [(np.array(s["T_base_tool"]), np.array(s["T_camera_board"]))
                for s in samples if s["kind"] == kind]

    @staticmethod
    def evaluate(samples, result):
        tests = Session.pairs(samples, "check")
        if not tests or not result:
            return None
        e = residuals(tests, np.array(result["T_tool_camera"]), np.array(result["T_base_board"]))
        return {"errors_mm_deg": e.tolist(), "rms_mm_deg": np.sqrt(np.mean(e**2, axis=0)).tolist(),
                "max_mm_deg": e.max(axis=0).tolist()}

    def add(self, frame, entry, kind):
        samples = self.data["samples"]
        result = self.data["result"]
        if kind == "check" and not result:
            raise ValueError("请先按 C 求解，再换一个新姿态按 V 验证")
        if kind == "train" and any(s["kind"] == "check" for s in samples):
            raise ValueError("已有独立验证数据，如需补采训练数据，请先撤销验证记录")
        pairs = self.pairs(samples)
        g = np.array(entry["T_base_tool"])
        for old, _ in pairs + self.pairs(samples, "check"):
            mm, deg = difference(g, old)
            if mm < 3 and deg < 2:
                raise ValueError("与已有位姿太接近，请换一个位置或角度")
        b, flipped = orient_board(g, np.array(entry["T_camera_board"]), pairs)
        if flipped:
            entry = {**entry, "T_camera_board": b.tolist(), "corners_px": entry["corners_px"][::-1]}
        name = f"{kind}_{len(samples)+1:03d}_{datetime.now():%H%M%S_%f}.png"
        self.folder.mkdir(parents=True, exist_ok=True)
        ok, image = cv2.imencode(".png", frame)
        if not ok:
            raise OSError("无法编码原始图像")
        with (self.folder / name).open("xb") as f:
            f.write(image.tobytes())
        samples = samples + [dict(entry, kind=kind, image=name, reversed=flipped)]
        if kind == "train":
            result = None
        validation = self.evaluate(samples, result)
        self.commit(dict(self.data, samples=samples, result=result, validation=validation))
        if validation:
            mm, deg = validation["errors_mm_deg"][-1]
            return f"本次验证偏差 {mm:.2f} mm / {deg:.2f}°"
        return f"已保存第 {len(samples)} 组" + ("，已校正棋盘方向" if flipped else "")

    def undo(self):
        if not self.data["samples"]:
            raise ValueError("本批还没有样本")
        samples = self.data["samples"][:-1]
        result = self.data["result"] if self.data["samples"][-1]["kind"] == "check" else None
        self.commit(dict(self.data, samples=samples, result=result, validation=self.evaluate(samples, result)))
        return "已撤销最后一组，原图仍保留"

    def fit(self):
        samples = self.data["samples"]
        result = solve(self.pairs(samples))
        self.commit(dict(self.data, result=result, validation=self.evaluate(samples, result)))
        print("相机到末端法兰 T_tool_camera (mm)\n",
              np.array(result["T_tool_camera"]), "\n保存至", self.path, flush=True)
        excluded = result["excluded"]
        return "求解完成，换姿态按 V 验证" + (f"。剔除编号 {excluded}" if excluded else "")


def gui(camera, robot, board, session):
    import tkinter as tk
    from PIL import Image, ImageTk

    root = tk.Tk()
    root.title(WINDOW + ("  /  仅预览" if robot is None else "  /  只读采集"))
    root.configure(bg="#101920")
    scale = min(1., root.winfo_screenwidth() / 1300, root.winfo_screenheight() / 850)
    width = int(800 * scale)
    view = tk.Label(root, bg="#101920")
    view.grid(row=0, column=0, padx=12, pady=10)
    panel = tk.Frame(root, bg="#152734", padx=18, pady=14)
    panel.grid(row=0, column=1, sticky="nsew")

    def line(text="", size=11, color="#e6eef3"):
        w = tk.Label(panel, text=text, anchor="w", justify="left", fg=color, bg="#152734",
                     font=("Microsoft YaHei UI", -int(size * 1.35 * scale)), wraplength=int(365 * scale))
        w.pack(fill="x", pady=3)
        return w

    line("眼在手上  /  JAKA Zu 3", 16)
    line(f"{board.size[0]} × {board.size[1]}   ·   {board.pattern[0]} × {board.pattern[1]} 内角点"
         f"   ·   {board.step:g} mm", 10, "#a4c1d2")
    board_label = line()
    pose_label = line("仅预览，未连接控制器" if robot is None else "等待 TCP 反馈…")
    count_label = line(size=13, color="#6ae5ce")
    errors = line()
    message = line("固定棋盘，末端停稳后再采集。", 11, "#ffcc82")

    def update_stats():
        samples = session.data["samples"]
        n = sum(s["kind"] == "train" for s in samples)
        count_label.config(text=f"标定 {n} 组（建议 20）   验证 {len(samples) - n} 组")
        result, validation = session.data["result"], session.data["validation"]
        text = "尚未求解。请从不同方向倾斜观察棋盘。"
        if result:
            mm, deg = result["rms_mm_deg"]
            text = f"拟合 RMS   {mm:.2f} mm / {deg:.2f}°   有效 {len(result['used'])} 组"
            if result["excluded"]:
                text += f"\n剔除序号 {result['excluded']}"
            if validation:
                a, b = validation["rms_mm_deg"]
                x, y = validation["max_mm_deg"]
                text += f"\n验证 RMS   {a:.2f} mm / {b:.2f}°\n验证最大   {x:.2f} mm / {y:.2f}°"
            else:
                text += "\n待独立验证"
        errors.config(text=text)

    def action(key):
        if key in ("q", "escape"):
            root.destroy()
            return
        if robot is None or key not in ("s", "d", "c", "v"):
            return
        try:
            if key in ("s", "v"):
                message.config(text="正在采集新画面与位姿，请保持静止…")
                root.update_idletasks()
                image, record = capture(camera, robot, board)
                info = session.add(image, record, "train" if key == "s" else "check")
            elif key == "c":
                info = session.fit()
            else:
                info = session.undo()
            update_stats()
            message.config(text=info, fg="#6ae5ce")
            print(info, flush=True)
        except (ValueError, RuntimeError, OSError, cv2.error, np.linalg.LinAlgError) as e:
            message.config(text=str(e), fg="#ffae91")
            print(e, flush=True)
        root.focus_set()

    controls = tk.Frame(panel, bg="#152734")
    controls.pack(side="bottom", fill="x", pady=5)
    for i, (key, title) in enumerate([("s", "采集"), ("d", "撤销"), ("c", "求解"), ("v", "独立验证"), ("q", "退出")]):
        button = tk.Button(controls, text=f"{key.upper()}   {title}", relief="flat",
                           font=("Microsoft YaHei UI", -int(16 * scale)), pady=6, fg="white",
                           bg="#0c796c" if key == "s" else "#30516a", command=lambda k=key: action(k))
        button.grid(row=i // 2, column=i % 2, sticky="ew", padx=3, pady=3, columnspan=2 if key == "q" else 1)
        if robot is None and key != "q":
            button.config(state="disabled")
    for col in (0, 1):
        controls.columnconfigure(col, weight=1, uniform="buttons", minsize=int(180 * scale))
    last_seq = -1
    last_read = 0.

    def refresh():
        nonlocal last_seq, last_read
        frame, seq, stamp = camera.get()
        if time.monotonic() - stamp > 2:
            board_label.config(text="摄像头画面已超时，请检查连接", fg="#ffae91")
            view.configure(image="")
        elif seq != last_seq:
            last_seq = seq
            image = frame.copy()
            try:
                _, corners, rms = board.detect(image)
                cv2.drawChessboardCorners(image, board.pattern, corners, True)
                board_label.config(text=f"棋盘有效    重投影 RMS {rms:.3f} px", fg="#6ae5ce")
            except (ValueError, cv2.error) as exc:
                board_label.config(text=str(exc), fg="#ffcc82")
            small = cv2.resize(image, (width, width * 3 // 4), interpolation=cv2.INTER_AREA)
            view.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
            view.configure(image=view.photo)
        if robot is not None and time.monotonic() - last_read >= 0.45:
            try:
                _, tcp = read_pose(robot)
                pose_label.config(text="法兰在基座下的位姿   ID 0 / 0\nXYZ (mm)   " +
                                  "   ".join(f"{v:.2f}" for v in tcp[:3]) + "\nRPY (rad)    " +
                                  "   ".join(f"{v:.4f}" for v in tcp[3:]), fg="#e6eef3")
            except (ValueError, RuntimeError) as e:
                pose_label.config(text=str(e), fg="#ffae91")
            last_read = time.monotonic()
        root.after(45, refresh)

    update_stats()
    root.bind("<KeyPress>", lambda e: action(e.keysym.lower()))
    root.after(1, refresh)
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(description="JAKA Zu 3 只读手眼标定")
    parser.add_argument("--ip", default="10.5.5.100")
    parser.add_argument("--sdk", default=os.getenv("JAKA_SDK_DIR", str(DEFAULT_SDK)))
    parser.add_argument("--camera", type=int, help="DirectShow 摄像头编号")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--preview", action="store_true", help="只预览相机，不连接 JAKA")
    group.add_argument("--resume", type=Path, help="继续指定批次目录（棋盘和相机安装须保持不变）")
    group.add_argument("--solve", type=Path, help="对指定批次目录离线重新求解")
    args = parser.parse_args()
    if args.solve:
        session = Session(args.solve)
        print(session.fit())
        print("拟合 RMS (mm, deg)", session.data["result"]["rms_mm_deg"])
        print("独立验证", session.data["validation"])
        return

    from pygrabber.dshow_graph import FilterGraph
    from usb_camera_detect import LatestFrame

    devices = FilterGraph().get_input_devices()
    index = args.camera
    if index is None:
        choices = [i for i, name in enumerate(devices) if "usb camera" in name.lower()]
        if len(choices) != 1:
            raise ValueError(f"请通过 --camera 编号选择相机，当前设备 {list(enumerate(devices))}")
        index = choices[0]
    if not 0 <= index < len(devices):
        raise ValueError(f"找不到相机 {index}，当前设备 {list(enumerate(devices))}")
    config = dict(configuration(), camera_name=devices[index], ip=args.ip, user_frame_id=0, tool_id=0)
    board = Board(config["camera"], config["board"])
    folder = args.resume or DATA / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if args.resume and not (folder / FILE).is_file():
        raise FileNotFoundError(folder / FILE)
    session = Session(folder, config)
    print("正在打开相机", index, devices[index], flush=True)
    camera = LatestFrame(index, *board.size)
    robot = None
    try:
        if tuple(camera.configured_frame_size) != board.size:
            raise ValueError(f"相机返回 {camera.configured_frame_size}，内参要求 {board.size}")
        if not args.preview:
            client = load_sdk(args.sdk).RC(args.ip)
            checked(client.login(), "登录 JAKA")
            robot = client
            print("已登录，只读模式。批次目录", folder, flush=True)
        gui(camera, robot, board, session)
    finally:
        camera.close()
        if robot is not None:
            checked(robot.logout(), "注销 JAKA")
            print("已注销 JAKA")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError, ImportError, cv2.error) as error:
        sys.exit(f"无法完成操作：{error}")
