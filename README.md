# USB 相机钢珠检测与测量

机器人学课程项目。使用 Windows USB 相机采集图像，通过 YOLO 定位钢珠，在白色工作区拟合圆形外轮廓，再结合相机标定和棋盘平面估算直径与球心的相机坐标。

## 功能

- 1280×960 原始采集，四个窗口显示检测结果、原图、分割输入和最终测量掩膜。
- 棋盘格与钢珠区域位于同一平面，棋盘提供位姿，钢珠放在旁边的白色区域。
- 检测框外扩、高斯模糊实时滑条，以及检测前后两阶段去重。
- 依据多方向一致的圆形图像边缘排除软阴影和球面内部反光边缘。
- 直径按四舍五入输出整毫米，使用逐球历史中位数与连续帧确认减少跳动。
- 输出球心 `[X, Y, Z]`，单位 mm。原点为相机光心，X 向右、Y 向下、Z 沿光轴向前。

## 安装与运行

USB 相机采集使用 Windows DirectShow。安装 Python、创建虚拟环境后执行以下命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe usb_camera_detect.py
```

也可以双击 `启动USB实时识别.bat`。启动脚本优先使用项目内的 `.venv`，然后使用系统 `python`，支持传入检测脚本的命令行参数。程序自动选择名称中含有 `USB Camera` 的设备；也可通过 `--camera INDEX` 指定 DirectShow 相机索引。

```powershell
.\.venv\Scripts\python.exe usb_camera_detect.py --help
```

当前设备实测采集与处理约 7 FPS。性能取决于相机模式、运行设备和场景。本机验证环境使用 NumPy 2.1.3、OpenCV 5.0.0.93、PyTorch 2.9.1+cu128、Ultralytics 8.3.197 和 pygrabber 0.2。

## 布置与标定

1. 将 `棋盘格.svg` 按实际尺寸打印。该图每格 10 mm，9×7 个方格、8×6 个内角点，附有 50 mm 校验线。量取打印后的格长，并写入 `相机标定/measurement_board.json`。
2. 将棋盘和钢珠放在同一张平整的哑光白纸上，棋盘完整入镜，钢珠放在旁边的留白区。
3. 启动后程序尝试自动选择白色工作区。按 W 可重新框选，按 R 可重新自动选择。工作区会保存到本地 `runtime/work_area.json`。

仓库中的 `calibration.json` 和 `calibration_1280x960.json` 来自本项目使用的相机。更换相机、焦距或采集分辨率时，需要提供匹配的标定参数。毫米换算依赖棋盘实测格长、有效位姿，以及钢珠与纸面接触的几何假设。

在当前样机的一次静止短测中，已知直径 10 mm 的钢珠连续八次原始读数为 9.89–9.96 mm，整毫米显示为 10 mm。该结果用于记录当时的验证情况，其他摆位和尺寸需要另行验证。

## 操作与输出

- `ROI padding per side (%)` 调整检测框每边外扩比例，默认 12%。
- `Gaussian blur radius (px)` 调整预处理模糊半径，默认 0。
- W 框选白色工作区，选择后按 Enter 或空格确认，Esc 取消。
- R 自动重选工作区。
- S 保存当前原图、标注图和掩膜。
- Q 或 Esc 退出。

画面左上角列出各球的直径与相机坐标，球框使用当帧编号对应。终端每约两秒输出一次 JSON，完整状态写入 `runtime/status.json`。每个球的坐标位于 `ball_measurements[i].center_camera_mm`，原始直径位于 `diameter_mm_raw`，整毫米显示位于 `diameter_mm`。棋盘位姿无效时，毫米坐标为空。

## 工程内容

- `usb_camera_detect.py` 为当前 Windows 实时检测入口。
- `tests/test_usb_camera_measurement.py` 覆盖重复框、相邻钢珠、阴影半径和内部反光环。
- `原始模型文件/` 保存 PyTorch、ONNX 和 K230 模型。实时入口使用 `best(1).pt`。
- `数据集（已标注）/` 包含 193 张钢珠图像及对应 XML 框标注。
- `完整工程/` 保存早期嵌入式部署脚本、模型与配置。
- `相机标定/` 保存相机内参、棋盘规格与打印参考图。

运行回归测试。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_usb_camera_measurement.py -v
```

调研参考项目为 [Ball-Diameter-Measurement](https://github.com/janardhan45-alla/Ball-Diameter-Measurement)。
