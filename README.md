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

1. 钢珠测量使用白纸上的小棋盘，9×7 个方格、8×6 个内角点，默认每格 10 mm。根目录的 `棋盘格.svg` 按 A4 原尺寸打印。实测格长如有变化，只改 `相机标定/measurement_board.json`。手眼标定使用独立配置 `相机标定/handeye_board.json` 和大板（11×8 内角点，每格 30 mm）。
2. 将棋盘和钢珠放在同一张平整的哑光白纸上，棋盘完整入镜，钢珠放在旁边的留白区。
3. 启动后程序尝试自动选择白色工作区。按 W 可重新框选，按 R 可重新自动选择。工作区会保存到本地 `runtime/work_area.json`。

仓库中的 `calibration.json` 和 `calibration_1280x960.json` 来自本项目使用的相机。更换相机、焦距或采集分辨率时，需要提供匹配的标定参数。毫米换算依赖棋盘实测格长、有效位姿，以及钢珠与纸面接触的几何假设。

在当前样机的一次静止短测中，已知直径 10 mm 的钢珠连续八次原始读数为 9.89–9.96 mm，整毫米显示为 10 mm。该结果用于记录当时的验证情况，其他摆位和尺寸需要另行验证。

## JAKA Zu 3 眼在手上标定

先退出钢珠识别窗口，双击 `启动手眼标定.bat`。按 S 采集、C 求解、V 独立验证、D 撤销、Q 退出。相机固定在法兰上，棋盘固定在桌上，全程由现场人员调整机械臂姿态。程序只读机械臂反馈。详见[手眼标定操作说明](相机标定/手眼标定.md)。

## 查看钢珠在 JAKA 基座下的坐标

两个快捷入口都指定本机批次 `20261216_154854_204366`。更换相机安装或法兰后重新标定，并更新两个脚本中的批次路径。基座坐标启动脚本针对小板旁的工作区使用 `--imgsz 512`，普通 `启动USB实时识别.bat` 仍使用 768。该参数只调整 YOLO 推理尺寸，相机采集和测量仍为 1280×960。

1. 若原标定窗口还开着，直接继续验证。若已关闭且棋盘相对基座、相机相对法兰均未动，双击 `继续手眼验证.bat`。每个新的静止姿态按 V，建议累计至少 5 组，记录验证 RMS 和最大偏差。棋盘挪过就不能与原来的固定中心直接比较。按 Q 退出，释放相机。
2. 手眼标定结束后可移开大板。把钢珠放在小棋盘旁的同一张平整白纸上，完整小棋盘与钢珠同时入镜。只要相机与法兰的相对安装、相机参数保持不变，换测量板可沿用原手眼矩阵。初次建议用一颗已知直径的球。
3. 双击 `启动钢珠基座坐标.bat`。在主窗口按 W，只框选钢珠所在的白色区域，避开刻度尺和棋盘，四周留少量空白，按 Enter 确认。棋盘在整幅图中检测。这个模式使用独立的 `runtime/work_area_base.json`。视角改变后检查紫色框，必要时重新框选。
4. 等待画面显示 `board: OK` 和 `JAKA pose: OK`。球的 Cam 和 Base 两行分别表示光心坐标系和机械臂基座坐标系下的球心 XYZ，单位为 mm。Pending 仅代表尺寸分类尚未完成。按 S 同时保存图片和 `runtime/snapshot_*.json`。固定同一颗球，换 3 至 5 个视角，停稳后比较 Base 三维坐标的差异。再与独立测得的已知点对比，按任务要求判断绝对精度。球心坐标不包含夹具偏移。

基座模式只读取实际法兰反馈，使用同一帧解算棋盘与球心，按 `T_base_tool @ T_tool_camera @ [X,Y,Z,1]` 变换。软件用帧接收前后的位姿检查静止状态，无硬件同步。未停稳、反馈错误、无有效棋盘或仅保留历史检测框时，Base 显示 --。检查 `runtime/status.json` 中的 `base_pose.error`、`board_pose.reason`。读取实时坐标时确认 `state=running`、`frame_time_unix` 新鲜、`measurement_valid=true` 且 `ball_measurements[i].center_base_mm` 非空。停止时实时基座坐标清空，快照仍保留。 钢珠测量按实际处理图像的棋盘重投影误差筛选，默认上限 0.5 px。界面 Base 按球显示最近最多 5 次有效观测的中位数，保留 0.1 mm 显示位数。JSON 的 center_base_mm 保留同帧原始值，center_base_display_mm 为显示值。无本帧有效测量时两者都为空。

## 操作与输出

深灰色台面用 W 手动框选钢珠区域，尽量避开棋盘纸边、料槽、线缆和反光杂物。窗口显示 `select area (dark)` 时，程序已根据选区亮度切换到深色背景识别。R 仍用于自动找白色工作区。计算基座坐标时，小棋盘要完整入镜，其棋盘平面需与钢珠承托面共面。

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

## JAKA 两步示教

双击 `一键示教识别位与抓取高度.bat`。程序只在采集时连接控制器，不打开相机，不改变使能、速度或坐标系，不控制机械臂运动。手动移动速度由现场示教器控制，请使用低速。沿用基坐标系 ID 0 和法兰工具 ID 0，位置单位 mm，RPY 单位 rad。

1. 将机械臂手动移到已确认视野合适的识别位，停稳后按回车。核对六维法兰位姿，输入 Y 回车确认，直接回车重采。确认后写入 `runtime/jaka_teach.draft.json`。Q 回车退出，下次可以输入 2 继续。
2. 将夹具手动置于实际抓取姿态和高度，停稳后按回车。核对抓取法兰 Z，输入 Y 回车确认。输入 1 可返回重采识别位。抓取位须低于识别位超过 0.25 mm，避免在同一位置重复记录。

每次读取 5 组反馈，要求到位且任意两组位置差不超过 0.25 mm、姿态差不超过 0.15°。两步完成后写入 `runtime/jaka_teach.json`，若已有完整结果则先按时间备份。识别位读取 `recognition.tcp_mm_rad`，抓取高度读取 `grasp_z_mm`。抓取参考位 `grasp_reference` 用于核对姿态，不应将其中的 XY 当作目标位置。抓取 Z 是该夹具和抓取姿态下的法兰基座高度，工作面、夹具或抓取姿态变化后需重新确认。

运行 `python -X utf8 jaka_teach.py --show` 离线查看完整记录，`--check` 只读检查实机反馈，不写点位。
