# `auv-tank-pose` — 水下对角双相机 6D 位姿估计：创新点、数据与实验设置、核心参数与算法库

面向 **“玻璃拖曳水池 + 水下内侧高低错位对角双相机（`FOUNDER FD-UAC-01`）+ 鱼雷构型 AUV（`REMUS`）”** 的水下跨介质折射双目 6D 位姿估计核心代码库。

本仓库面向同行 review 与 PR 协作，完整整理并保留了最核心的四部分内容：
1. **核心创新点**（系统几何、光学折射、三阶段无标记网络/CAD 精修、水动力 SE(3) EKF 与计量防呆机制）
2. **数据生成 Setting 与完整实验设置**（Isaac Sim RTX 采样分布、6 Hz 未见 3D 轨迹公式、清水/浑水/未见 OOD 三场景与 7 帧遮挡消融协议、指标定义）
3. **所有参数与具体设定**（水池/相机/视窗折射/`REMUS` 7 表面关键点/双模型训练超参/EKF 水动力参数）
4. **核心实验结果图集与算法源码**（`docs/figures/`、`docs/results/`、`src/auv_tank_pose/`、`scripts/`；不包含大体积数据集、模型权重与第三方子仓库）

---

## 一、 核心创新点

1. **高低错位水下内侧对角双相机布局（消除 180° 共线三角化退化面）**
   - 常规水池四角同高对置双目在池中心水平巡航面附近射线夹角趋近 180°，极易诱发深度三角化奇异；本方案采用 **26 cm 垂向错层对角布置**（`Cam1 Z = 0.42 m`，`Cam2 Z = 0.68 m`，基线 `5.743 m`）并距两内壁预留 `0.22 m` 壳体与穿舱尾线安全裕量，将 180° 退化线倾斜移出主巡航面，使核心 3D 工作区满足 `≥ 2°` 视差条件的良态双目覆盖率达到 **`85.5%`**（任意单/双目总可见 **`100.0%`**）。
2. **精确双层 Flat-Port Snell 折射建模与前景不连续保护 RGB-D 重映射**
   - 在 `SubmergedCamera` 中实现带可选空气镜头畸变矫正的 `Air → Glass → Water` 双层 Snell 折射精确正反投影（往返闭合误差 **`4.69 × 10⁻¹³ px`**），并对相机后方及视窗内部点严格返回 `valid=False / NaN`，彻底消除常规针孔近似导致的 `~290 mm / 26°` 系统折射误差；仿真端采用 `float32` 缓存水下射线网格与前景深度跳变保护重映射（边界测试 `0` 漏列）。
3. **三阶段无标记 6D 位姿估计：手性保持粗定位 → 高分辨 ROI-DSNT 各向异性不确定度 → Z-Buffer CAD 轮廓精修**
   - **Stage-1（手性保持粗定位）**：训练 `YOLO11n-Pose` 时强制禁用水平/垂直镜像（`fliplr=0, flipud=0`），严格保护 3D 左右舵（`port/starboard`）与上下舵（`dorsal/ventral`）手性；浑水低对比度下支持 Gray-World + CLAHE 自适应增强兜底。
   - **Stage-2（ROI-Zoom DSNT + 自遮挡不确定度正则 + 三层证据门控）**：对目标做保长宽比 `2:1` 局部放大（`384×192 → 192×96` stride-2 FPN），通过可微 Spatial-Softmax（DSNT）输出亚像素坐标与各向异性空间标准差 `(σ_u, σ_v)`；训练时仅在真可见点（`v=2`）监督坐标与热图，并对 3D 自遮挡点（`v=1`）施加空间展宽惩罚 `ReLU(0.095 - std)` 使网络自动降权遮挡特征；推理端结合梯度能量、热图峰值概率与空间离散度构建三层当前帧证据门控（在空图与 10 组随机噪声图上即使给先验位姿误报率仍为 **`0`**）。
   - **Stage-3（3D 射线自遮挡剔除 + Z-Buffer 前表面 CAD 轮廓精修）**：用向量化 Möller-Trumbore 射线-网格求交区分透明亚克力中段（`|x| ≤ 0.235 m`）与不透明 3D 打印首尾段，仅剔除真实自遮挡关键点；轮廓精修通过正面剔除 + 画家算法三角面 ID Z-Buffer + 射线精确求交，确保仅匹配真实可见前表面（回归测试 **`0`** 个背面穿透点 `> 5 mm`），并支持拖曳试验一键屏蔽背部 `60 mm` 拖杆支座遮挡区（`ignore_dorsal_sting_mount=True`）。
4. **Fossen 6-DoF 水动力学 SE(3) 右误差状态 EKF 与单目视线各向异性融合**
   - 在 `100 Hz RK2` 完整 6-DoF 水动力学（附加质量 + 线性/二次阻尼 + 科氏力 + 浮心-重心静回复力矩）上通过中心差分求取精确 `12×12` 离散误差转移雅可比；严格满足 `dt=0` 零协方差增长；量测更新后执行 $SO(3)$ 右雅可比切空间协方差重置 $P \leftarrow G P G^T$；单目退化时沿水下观测射线构造各向异性协方差（横向 `0.03 m` vs 沿视线深度 `1.80 m`），并通过 3 帧轨迹平滑一致性缓冲区拦截随机异常跳变（对抗测试 `3/3` 全拦截）。
5. **防误覆、零泄漏的计量级水下标定与回归验证体系**
   - 双面背靠背防水 ChArUco 水下折射联合平差（显式记录 `world_frame`，锚点板未检出时拒绝静默回退，自检隔离在 `/tmp`）；双路 RTSP 采用单调时钟 + 严格递增序号 `StereoPairGate` 防止冻帧重复写盘；全流程通过 SHA-256 零重叠数据审计与 9/9 自动化回归测试。

---

## 二、 数据生成 Setting 与实验设置

### 2.1 合成数据生成 Setting（[`scripts/generate_isaac_dataset.py`](scripts/generate_isaac_dataset.py)）

| 维度 | 具体设定 |
| :--- | :--- |
| **仿真渲染引擎** | Isaac Sim 6.0.1 RTX + IsaacLab 3.0（物理步长 `dt = 1/60 s`），玻璃四壁 `IOR = 1.52`，池水 `n_water = 1.3330`，渲染原生 **`1920 × 1080`** RGB + 深度图后经 `warp_pinhole_rgbd_to_flatport` 物理重映射至平板视窗水下折射影像 |
| **训练 / 验证集划分** | 随机种子 `2026`，共采样 `260` 对立体视角（`220` train + `40` val pairs），剔除可见关键点 `< 4` 或框宽 `< 16 px` 样本后得到 **`499` 张有效图像**（训练集 **`423`** 张、验证集 **`76`** 张，JPEG `Q=94`） |
| **训练集 3D 位姿采样范围** | 位置均匀采样：`X ∈ [1.05, 4.23] m`，`Y ∈ [0.75, 2.77] m`，`Z ∈ [0.24, 0.83] m`；姿态均匀采样：`Roll ∈ [-75°, +75°]`，`Pitch ∈ [-22°, +22°]`，`Yaw ∈ [-180°, +180°]`（`xyz` 欧拉角） |
| **光照域随机化** | 穹顶光强 `intensity ∈ [1450, 3300]`，水体色偏 `RGB ∈ [0.70..0.96, 0.86..1.00, 0.90..1.00]` |
| **真实 3D 自遮挡标注** | 仅将不透明 3D 打印首尾段三角面（`|x_body| > 0.235 m`，下采样至 ~4000 面）纳入 Möller-Trumbore 射线求交（容差 `6 mm`），透明亚克力中段透光；全集共标注 `v=2`（真可见）`3,344` 点、`v=1`（自遮挡）`111` 点 |
| **未见测试轨迹（`48` 帧）** | 独立渲染无标记与 AprilTag 两套对齐测试序列（各 `48 × 2 = 96` 张原生 `1920 × 1080` PNG），按标称 `6 Hz`（`dt = 1/6 s`）生成连续 3D S 型运动学轨迹（`s = i / 47`）：<br>`x = 1.38 + 2.38 s`，`y = 2.08 - 0.54 s + 0.22 sin(2πs)`，`z = 0.56 - 0.10 sin(πs) + 0.04 cos(3πs)`；<br>`Yaw = atan2(dy, dx)`，`Pitch = 7.5° cos(2πs)`，`Roll = 24.0° sin(2πs + 0.3)`<br>*（明确标注为 `kinematic_pose_placement_at_nominal_6hz_not_dynamic_fluid_sim`，非闭环流固耦合动力学真值）* |
| **严格数据零泄漏校验** | `dataset_manifest.json` 记录 `config_sha256` 与每张图解码后的 BGR SHA-256，回归测试证实 `train (423)` / `val (76)` / `eval_markerless (96)` / `eval_apriltag (96)` 之间图像重叠数为 **`0`** |

### 2.2 完整实验设置与评测协议

- **计算平台与依赖**：单卡 NVIDIA RTX 4090 / PyTorch `2.5.1+cu121` / Ultralytics `8.4.228` / OpenCV `4.9.0` / SciPy `1.17.1` / Open3D `0.18.0`。
- **严格隔离原则**：所有对比方法各自维护独立历史状态，**严禁跨分支借用位姿初值**；冷启动分支显式关闭先验框与单目兜底（`allow_prior_box=False, allow_monocular_fallback=False`）；EKF 分支仅使用自身预测先验（初始体速度 `[0.30, 0, 0] m/s`，标称巡航推力 `tau_cruise = [0.65, 0, 0, 0, 0, 0] N`）。
- **三类核心实验设计**：
  1. **实验一：基础闭环与 7 帧单目黑屏遮挡消融**（[`scripts/evaluate_sim_closed_loop.py`](scripts/evaluate_sim_closed_loop.py)，组 `1 ~ 6b`）
     - 对比 `1080P AprilTag`、单目 `Cam1`、双目普通针孔、双目 Snell 折射（V1）及水动力 EKF；
     - 在组 `6a / 6b` 中对第 `20..26` 帧（连续 7 帧）直接将 `Cam 1` 像素物理置零（`np.zeros_like`）模拟眩光/遮挡完全丢帧，分别汇报 7 帧遮挡窗与其余 41 帧误差。
  2. **实验二：无标记三阶段升级与跨域鲁棒性评测**（[`scripts/evaluate_tro_markerless_upgrade.py`](scripts/evaluate_tro_markerless_upgrade.py)，场景 `A / B / C`）
     - **场景 A（清水标准域，`A1–A6`）**：逐层消融 `Naive Pinhole → V1 全图 YOLO+Snell → V2 ROI-DSNT → V2+ ZBuf-CAD（冷启动 vs 自历史）→ V2+ Full EKF`，并与 `1080P AprilTag` 对照。
     - **场景 B（同族合成降质，`B1–B3`，种子 `20261207`）**：叠加 `degrade_underwater_image`（三通道非均匀衰减 `t_B∈[0.62,0.94], t_G∈[0.68,0.96], t_R∈[0.35,0.78]` + 垂向散射雾层 + 18–65 颗微气泡斑点 + 高斯模糊 + Gamma 偏移 + 传感器噪声）。
     - **场景 C（未见 OOD 相机流，`C1–C2`，种子 `990812`）**：叠加训练期**从未出现**的 `degrade_ood_camera_stream`（黄褐色泥沙偏色 `trans=[0.52,0.74,0.78]` + 径向暗角 + 偏轴顶光炫斑 + `5×1` 水平定向运动模糊 + JPEG `Q=28` 块压缩）。
  3. **实验三：9 项自动化物理/光学/对抗回归测试**（[`scripts/run_regression_tests.py`](scripts/run_regression_tests.py)）
     - 全部 `9/9` 通过：关键点贴合 CAD 残差 `0.000638 mm`、Snell 往返 `4.69e-13 px`、RGB-D 前景跳变 `0` 漏列、共线三角化无奇异崩溃、空图/10 组噪声 `0` 误报、CAD 前表面 `0` 背面穿透、EKF `dt=0` 不变性及 `3/3` 对抗跳变拦截、RTSP 冻帧去重 `0` 重复、数据集 `0` 重叠。
- **评测指标定义与分母披露**：
  - 位置误差：$\|t_{\text{est}} - t_{\text{gt}}\|_2$（mm，均值 & 中位数）
  - 俯仰/偏航角误差：$\frac{1}{2}(|\Delta\text{Pitch}| + |\Delta\text{Yaw}|)$（deg）；横滚角误差：$|\Delta\text{Roll}|$（deg，均值 & 中位数）
  - $SO(3)$ 总旋转测地误差：$\arccos\big((\mathrm{tr}(R_{\text{est}}^T R_{\text{gt}})-1)/2\big)$（deg）
  - 严格披露每组 `dual_solved / mono_solved / no_solution` 帧数，避免隐式跳帧掩盖失败样本。

---

## 三、 所有参数与具体设定

完整机读配置文件见 [`configs/tank_and_cameras.yaml`](configs/tank_and_cameras.yaml)。

### 3.1 水池、光学介质与双相机布局（`FOUNDER FD-UAC-01`）

| 类别 | 参数项 | 数值 / 设定 | 依据 / 备注 |
| :--- | :--- | :--- | :--- |
| **水池几何** | 玻璃内壁净空间 (`X × Y × Z`) | **`5.280 × 3.520 × 1.280 m`** | 实测 `Towing_Tank_Upgrade.stl`（四壁厚 `16.0 mm`） |
| | 拟定实验/仿真水深 | `1.05 m` | 现场可调，需实测液面高度 |
| | 龙门架标称可用空间 / 初始点 `P0` | `5.60 × 3.68 × 0.92 m` / `(1.47, 2.10, 0.90) m` | `tank_to_gantry_transform_calibrated: false`（现场需配准） |
| | 顶部竖直拖杆支座遮挡豁免区 | `60.15 × 60.0 × 73.77 mm`（算法豁免半宽 `±45 mm`） | 拖曳试验开启 `ignore_dorsal_sting_mount=True` |
| **光学折射率** | `n_air / n_glass / n_water` | `1.0003 / 1.5200 / 1.3330` | 标称先验，现场结合水温与视窗材质复核 |
| **相机型号与壳体** | 型号 / 分辨率 / 镜头 | `FOUNDER FD-UAC-01` / **`1920 × 1080`** / `2.8 mm`（`F1.2`） | 316L 不锈钢平面视窗壳体，`50 m` 防水，RTSP/ONVIF |
| | 壳体实测尺寸 | 筒径 `Ø70 mm`，含接头总长 `109.8 mm`，光轴高 `90 mm`，总高 `125 mm` | 距两内壁均留 `0.22 m`（反光轴侧裕量 `> 264 mm`） |
| | 同步方式 | 主机单调时钟配对 + 严格递增序号门控 | 无硬件同步线，真机需闪光法标定曝光偏移 |
| **双机内参（先验）** | `fx, fy, cx, cy` / `dist_coeffs` | `965.5, 965.5, 960.0, 540.0` / `[0, 0, 0, 0, 0]` | 仿真标称先验，真机下水前须空气畸变+水下折射标定 |
| | 平面视窗参数（`flat_port`） | `port_distance_m = 0.008 m`，`port_glass_thickness_m = 0.005 m` | 空气-玻璃-水双层 Snell 折射 |
| **高低错位机位** | `cam_1` 位置 / 朝向 | `[0.22, 0.22, 0.42] m` → `[2.64, 1.76, 0.54] m` | 高低错位 `26 cm`，对角基线 **`5.743 m`** |
| | `cam_2` 位置 / 朝向 | `[5.06, 3.30, 0.68] m` → `[2.64, 1.76, 0.54] m` | 水下有效视场 `63.87° × 42.94°`，核心双目覆盖 **`85.5%`** |

### 3.2 鱼雷型 AUV（`REMUS`）几何与 7 表面关键点

视觉本体坐标系：`+X` 朝机首、`+Y` 朝左舷、`+Z` 朝背部凸台。外壳水密网格总长 `0.778428 m`、主筒径 `0.114570 m`、翼展 `0.157162 m`、排水体积 `6.736042 L`（浮心 `[+0.036840, 0.0, +0.003406] m`）。全部 7 个关键点严格吸附于外表面网格（最大残差 `0.000638 mm`）：

| # | 关键点名称 | `X (m)` | `Y (m)` | `Z (m)` | 几何位置 |
| :-: | :--- | ---: | ---: | ---: | :--- |
| 0 | `nose_tip` | `+0.389214` | `0.000000` | `+0.019414` | 艇首尖端 |
| 1 | `tail_tip` | `-0.389205` | `-0.000001` | `+0.000621` | 尾部尖端 |
| 2 | `dorsal_tower_top` | `+0.314791` | `0.000000` | `+0.082691` | 前段背部凸台顶部 |
| 3 | `dorsal_fin_tip` | `-0.356391` | `-0.000400` | `+0.088372` | 尾部上舵尖端 |
| 4 | `ventral_fin_tip` | `-0.323280` | `+0.000002` | `-0.069409` | 尾部下舵尖端 |
| 5 | `port_fin_tip` | `-0.355800` | `+0.078581` | `+0.010195` | 尾部左舵尖端 |
| 6 | `starboard_fin_tip` | `-0.355798` | `-0.078581` | `+0.009338` | 尾部右舵尖端 |

### 3.3 双模型训练超参

- **Stage-1 `YOLO11n-Pose`（[`scripts/train_yolo_pose.py`](scripts/train_yolo_pose.py)）**：
  - `imgsz=960`，`epochs=60`，`batch=16`，`pose=16.0`，`fliplr=0.0, flipud=0.0`（保手性），`mosaic=0.4`, `degrees=10.0`, `scale=0.35`, `hsv=(0.02, 0.35, 0.35)`；验证集 Pose mAP50 = **`0.952`**。
- **Stage-2 `ROIZoomDSNTNet`（[`scripts/train_tro_roi_net.py`](scripts/train_tro_roi_net.py)）**：
  - 裁剪与增强：保长宽比 `2:1` 裁剪 `384 × 192`，训练期 `pad_scale ∈ [1.22, 1.58]`、中心抖动 `±8% / ±10%`，70% 概率叠加 `degrade_underwater_image(severity ∈ [0.45, 1.35])`；
  - 网络与优化器：`ResNet34` + Stride-2 FPN（输出 `192 × 96` 概率图，`temperature=16.0`），`AdamW (lr=9e-4, wd=1e-4)` + `CosineAnnealingLR (90 epochs, eta_min=2e-5)`，`batch=32`，AMP；
  - 复合损失：`L = 2.2·L1(v=2) + 0.30·Anisotropic_NLL(v=2) + 0.20·KL_Heatmap(σ=0.016, v=2) + 0.25·ReLU(0.095 - std)(v=1)`。

### 3.4 水动力 EKF、标定与合作标记参数

| 模块 | 关键参数 | 设定值 |
| :--- | :--- | :--- |
| **Fossen 6-DoF EKF** (`hydro_ekf.py`) | 质量与转动惯量 (`m, Ixx, Iyy, Izz`) | `6.736042 kg`, `0.014, 0.245, 0.245 kg·m²`（标称先验，待实测） |
| | 附加质量 (`X_udot..N_rdot`) | `0.42, 5.85, 5.85 kg`; `0.004, 0.180, 0.180 kg·m²` |
| | 线性 / 二次阻尼 (`6-DoF`) | `(1.2, 8.5, 8.5, 0.08, 1.4, 1.4)` / `(2.6, 38.0, 38.0, 0.15, 3.2, 3.2)` |
| | 浮心-重心垂向距 `BG_z` / 积分子步 | `0.012 m` / `100 Hz RK2` + 12×12 中心差分精确离散雅可比 |
| | 过程噪声 PSD / 马氏门控 / 重锁 | `q_vel=0.28²dt, q_omg=1.10²dt` / `gate=5.5σ` / 3 帧轨迹一致性重锁 |
| **ChArUco 标定** (`calibration_charuco.py`) | 棋盘规格 / 字典 | `7×5`，方格 `80.0 mm`，ArUco `60.0 mm`（`DICT_4X4_50`），支持双面背靠背联合平差 |
| **AprilTag 参考** (`apriltag_pose.py`) | 布局与尺寸 | `tag36h11`（ID `0..3`），`76 mm` 贴于前/后灰色不透明段左右两侧（避开中间亚克力管） |

---

## 四、 核心定量结果与可视化图集

> **边界声明**：下表全部指标产自 **Isaac Sim 6.0.1 RTX 原生 `1920×1080` 仿真渲染**；仿真误差不可直接外推为真机指标，真机精度需在现场完成实拍标定、双机闪光同步测偏与独立真值采集后实测。

### 4.1 无标记三阶段升级对比（清水 / 同族合成降质 / 未见 OOD 流）

完整 JSON：[`docs/results/tro_markerless_upgrade_results.json`](docs/results/tro_markerless_upgrade_results.json)

| 评测场景与管线 | 双目/单目/未解 | Mean Pos (已解帧) | Med Pos | Pitch/Yaw | Mean Roll | Med Roll | Med SO(3) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A1. AprilTag + Snell (1080P 合作参考)** | 48 / 0 / 0 | 77.21 mm *(前15帧远距斜视单标)* | **7.99 mm** | 12.67° | 10.15° | **0.22°** | **0.33°** |
| **A2. V1 YOLO + 双目普通针孔 (无折射)** | 32 / 0 / 16 | 290.55 mm | 306.82 mm | 12.18° | 15.60° | 17.14° | 26.17° |
| **A3. V1: 全图 YOLO + Snell (基线)** | 43 / 0 / 5 | 30.93 mm | 20.03 mm | 2.88° | 14.32° | 16.65° | 17.84° |
| **A4. V2: ROI-DSNT + Snell (冷启动, 无 CAD)** | 43 / 0 / 5 | 20.68 mm | **6.52 mm** | 0.79° | 2.96° | **1.64°** | **2.11°** |
| **A5a. V2+: ROI-DSNT + ZBuf-CAD (冷启动)** | 43 / 0 / 5 | **17.94 mm** | **6.52 mm** | **0.70°** | **2.95°** | **1.64°** | **2.11°** |
| **A5b. V2+: ROI-DSNT + ZBuf-CAD (自历史纯视觉)** | 43 / 5 / 0 | 47.29 mm *(含5帧单目)* | 6.85 mm | 0.89° | 3.23° | 1.80° | 2.27° |
| **A6. V2+ Full: ROI-DSNT + ZBuf-CAD + EKF** | 43 / 4 / 1 | **18.17 mm** | **6.41 mm** | **0.81°** | 5.97° | 4.62° | 4.85° |
| **B1. 同族合成降质: V1 全图 YOLO + Snell** | 21 / 0 / 27 | 67.40 mm *(全41帧 84.45 mm)* | 38.85 mm | 3.88° | 17.72° | 19.35° | 20.69° |
| **B2a. 同族合成降质: V2+ 冷启动** | 33 / 0 / 15 | **24.37 mm** | **8.97 mm** | **0.87°** | **4.61°** | **2.03°** | **2.83°** |
| **B2b. 同族合成降质: V2+ 自历史纯视觉** | 41 / 7 / 0 | 42.56 mm | 11.74 mm | 1.05° | 4.85° | 2.69° | 3.51° |
| **B3. 同族合成降质: V2+ Full + EKF** | 40 / 3 / 5 | **28.75 mm** | **9.34 mm** | **1.05°** | 7.00° | 5.07° | 5.21° |
| **C1. 未见 OOD 流: V1 全图 YOLO + Snell** | 43 / 0 / 5 | 33.06 mm | 23.03 mm | 3.37° | 13.87° | 15.48° | 17.11° |
| **C2. 未见 OOD 流: V2+ Full + EKF** | 35 / 6 / 7 | **17.12 mm** | **9.69 mm** | **0.86°** | **8.49°** | **6.60°** | **6.62°** |

> **基础闭环与 7 帧 Cam1 置黑遮挡消融**（[`docs/results/sim_closed_loop_results.json`](docs/results/sim_closed_loop_results.json)）：在帧 `20..26` Cam1 图像物理置黑条件下，水动力 EKF 将遮挡窗位置误差由纯视觉 `109.65 mm` 降至 `88.80 mm`，全序列均值由 `38.97 mm` 降至 `29.88 mm`（中位 `18.51 mm`）。

### 4.2 核心结果图集

#### (1) ROI-Zoom DSNT + Z-Buffer 前表面 CAD 轮廓精修展示
![ROI-DSNT + Z-Buffer CAD 轮廓展示](docs/figures/tro_roi_cad_showcase.png)

#### (2) 无标记三阶段升级与浑水 / 未见 OOD 对比曲线
![T-RO 无标记升级曲线](docs/figures/tro_markerless_upgrade_curves.png)

#### (3) 基础闭环轨迹与 7 帧单目遮挡消融曲线 & 双目叠加图
![基础闭环曲线](docs/figures/sim_closed_loop_curves.png)

| 无标记双目 Snell 重投影叠加 | AprilTag 合作标记双目叠加 |
| :---: | :---: |
| ![无标记双目叠加](docs/figures/sim_closed_loop_overlay.png) | ![AprilTag 双目叠加](docs/figures/sim_apriltag_overlay.png) |

#### (4) 水池 CAD、错位双机覆盖率与折射几何示意
| FD-UAC-01 双机视场与 `≥2°` 视差覆盖图 | 拖曳水池与顶部拖杆支座 CAD 拆解图 |
| :---: | :---: |
| ![双机覆盖率](docs/figures/fduac01_tank_coverage.png) | ![水池 CAD 渲染](docs/figures/towing_tank_cad_render.png) |

| 双相机水下折射 3D 光路示意 | 双相机 2D 折射投影对比 |
| :---: | :---: |
| ![3D 折射光路](docs/figures/preview_3d_refraction.png) | ![2D 投影对比](docs/figures/preview_dual_cam_2d.png) |

#### (5) Isaac Sim 6.0 RTX 数字孪生视图与可打印标定板
| Isaac Sim 水池全景 | Cam1 仿真视角 | Cam2 仿真视角 |
| :---: | :---: | :---: |
| ![全景](docs/figures/isaac_remus_overview.png) | ![Cam1](docs/figures/isaac_remus_cam1.png) | ![Cam2](docs/figures/isaac_remus_cam2.png) |

<details>
<summary>展开查看：可打印 80 mm 防水 ChArUco 标定板（整图 600×440 mm，打印后须钢尺复测格宽）</summary>

![ChArUco 7x5 80mm](docs/figures/printable_charuco_7x5_80mm.png)
</details>

---

## 五、 核心算法目录结构

```text
src/auv_tank_pose/
├── refractive_stereo.py    # Flat/Dome-Port 双层 Snell 折射几何、RGB-D 折射重映射与多/单目折射 PnP
├── tro_markerless_pose.py  # 三阶段无标记 6D 位姿（YOLO 粗框 -> ROI-DSNT + 证据门控 -> 3D 遮挡剔除 + Z-Buffer CAD 精修）
├── hydro_ekf.py            # Fossen 6-DoF 离散中心差分雅可比 SE(3) EKF、SO(3) 切空间重置与 3 帧一致性重锁
├── calibration_charuco.py  # 单/双面 80 mm 防水 ChArUco 水下折射联合标定器（含世界系锚点校验）
└── apriltag_pose.py        # 4 枚无重叠侧面 tag36h11 跨视角 Snell 折射 6D 位姿解算
```

---

## 六、 Clone、零数据依赖自检与 PR 指南

```bash
git clone https://github.com/6615/auv-tank-pose.git
cd auv-tank-pose
pip install -e .
# 按需安装：opencv-contrib-python torch torchvision ultralytics trimesh matplotlib
```

无需下载仿真数据集或权重即可直接运行以下独立验证脚本：
```bash
# 1) 5.28×3.52×1.28 m 水池双机 Snell 折射 vs 普通针孔数值对比（0.5 px 噪声）
python scripts/demo_dual_cam_pose_synthetic.py

# 2) 双相机水下 ChArUco 折射联合标定自检（输出隔离至 /tmp）
python scripts/calibrate_dual_charuco.py --self_test

# 3) FD-UAC-01 视场覆盖率与视差条件分析
python scripts/analyze_fduac01_coverage.py

# 4) 双路 RTSP 防冻帧去重采集自检
python scripts/capture_rtsp_dual_fduac01.py --self_test_freeze
```

### 欢迎重点 Review 与提 PR 的方向
- `src/auv_tank_pose/tro_markerless_pose.py`：ROI-DSNT 结构、各向异性权重映射与 Z-Buffer CAD 轮廓采样加速
- `src/auv_tank_pose/hydro_ekf.py`：快速强迫横滚机动下的过程噪声/静回复力矩自适应调参（缓解约 `2.5°~3°` 滤波横滚相位滞后）
- `src/auv_tank_pose/refractive_stereo.py` & `calibration_charuco.py`：实拍有畸变镜头的折射联合平差数值稳定性
- `scripts/train_*.py`：面向未见 OOD 域偏移的数据增强策略
