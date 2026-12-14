# USB 相机钢珠检测与测量

机器人学课程项目。使用 Windows USB 相机采集图像，通过 YOLO 定位钢珠，在白色工作区拟合圆形外轮廓，再结合相机标定和棋盘平面估算直径与球心的相机坐标。

## 功能

- 1280×960 原始采集，四个窗口显示检测结果、原图、分割输入和最终测量掩膜。
- 棋盘格与钢珠区域位于同一平面，棋盘提供位姿，钢珠放在旁边的白色区域。
- 检测框外扩、高斯模糊实时滑条，以及检测前后两阶段去重。
- 依据多方向一致的圆形图像边缘排除软阴影和球面内部反光边缘。
- 直径按四舍五入输出整毫米，使用逐球历史中位数与连续帧确认减少跳动。
- 自动学习本批次的三种物理直径，以小球绿框、中球黄框、大球红框显示；同尺寸多球使用同色。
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
- C 清空本批次尺寸分类并重新学习；更换钢珠批次时使用。
- S 保存当前原图、标注图和掩膜。
- Q 或 Esc 退出。

画面左上角列出各球的直径与相机坐标，球框与列表使用稳定的 track_id 对应，ball_index 仍表示当前列表的行号。终端每约两秒输出一次 JSON，完整状态写入 `runtime/status.json`。每个球的坐标位于 `ball_measurements[i].center_camera_mm`，原始直径位于 `diameter_mm_raw`，整毫米显示位于 `diameter_mm`。棋盘位姿无效时，毫米坐标为空。

## 短时漏检与跟踪

新目标连续两帧通过图像验证后显示，减少一闪而过的误框。已确认目标使用稳定的 track_id，检测结果的置信度排序变化不会重新分配编号；显示框使用轻度平滑，原始掩膜和直径测量不做同样的显示平滑。

YOLO 偶尔漏框或当前检测框拟合失败时，程序在上一位置附近匹配当前图像，并重新检查白色背景、金属高光及圆形外沿。补检通过后显示 Tracked，直径和相机坐标来自当前帧。局部补检需要最近 0.85 秒内有 YOLO 确认，防止无期限自行延续。

若当前图像仍无法确认目标，仅保留框和类别最多两帧且不超过 0.35 秒，并显示 hold。此时 measurement_valid=false，直径和 center_camera_mm 为 null，掩膜不包含保留的旧区域。超过期限后移除目标。外部程序使用坐标前应检查 measurement_valid 和 center_camera_mm。

JSON 新增 detection_source（yolo/local_recovery/held）、tracking_state（detected/recovered/held）、detector_observed、observation_age_frames/seconds、display_box_xyxy 和 track_id。ball_count 是当前显示的已确认目标数，可能包含短暂保留框；measured_ball_count 只统计当前帧有效测量。tracking 分别报告 detected、recovered、held 和 tentative 数量。

## 大、中、小自动分类

启动后将三种尺寸的钢珠同时放进工作区，每种至少一颗。程序逐球保留最近 15 次未取整直径，至少取得 5 次有效测量后，用中位数、测量波动和两个主要类间间隔筛选三组尺寸，允许同一档因位置产生一定读数差异，并在最近 60 个处理帧中累计 12 帧一致的三组观测。允许连续 3 帧的短暂漏检，不会每次漏检都从头学习。约 7 FPS 时，静止且检测连续的场景通常需要约 2–3 秒。学习完成后按组均值从小到大显示 Small 绿框、Medium 黄框、Large 红框。无需填写具体直径，也不限于连续的整数尺寸。

学习期间或无法可靠归类时显示灰色 Pending。只有一两种尺寸、尺寸差异过小、棋盘位姿无效或测量波动较大时，不强行分成三档。学习完成后，本批次的三组中心保持固定；拿走其中一类不会改变其他类别的颜色。分类还使用连续帧确认，减少短暂测量波动造成的颜色切换。

更换批次时按 C，重新将三种尺寸同时入镜。调节预处理滑条也会自动重置分类；重启程序需要重新学习。分类依赖现有毫米测量结果，不能修正直径测量本身的系统误差。检测尺寸上限仍由 --max-ball-mm 控制，默认 12 mm，与自动学习的三类中心独立。

分类采用相邻尺寸中心的两个中点作为分界；最小档向下覆盖有效正直径，最大档向上覆盖至 --max-ball-mm，避免较小或较大的正常读数落在三档之外而一直显示灰色。已有类别在分界附近保留 5% 相邻档距的滞回，再配合连续帧确认抑制变色。Pending 的原因可查看 size_pending_reason：learning_sizes（学习中）、collecting_samples（样本不足）、confirming_class（确认类别）、metric_unavailable（毫米测量不可用）或 outside_physical_range（超出配置的物理尺寸范围）。

JSON 每颗球新增 size_class（small/medium/large，待分类时为 null）、size_label、size_color_bgr 和 diameter_mm_smoothed；整体 size_classification 包含学习状态与三组 centers_mm。原有直径和 XYZ 字段继续保留。

## 工程内容

- `usb_camera_detect.py` 为当前 Windows 实时检测入口。
- ball_tracking.py 实现局部补检、短暂保留和稳定编号。
- tests/test_ball_tracking.py 覆盖短时漏检、球被移走、阴影拒绝、相邻球编号和测量有效性。
- tests/test_usb_camera_measurement.py 覆盖重复框、相邻钢珠、阴影半径、内部反光环，以及任意三档尺寸、缺席类别、多球与抖动分类。
- `原始模型文件/` 保存 PyTorch、ONNX 和 K230 模型。实时入口使用 `best(1).pt`。
- `数据集（已标注）/` 包含 193 张钢珠图像及对应 XML 框标注。
- `完整工程/` 保存早期嵌入式部署脚本、模型与配置。
- `相机标定/` 保存相机内参、棋盘规格与打印参考图。

运行回归测试。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

调研参考项目为 [Ball-Diameter-Measurement](https://github.com/janardhan45-alla/Ball-Diameter-Measurement)。
