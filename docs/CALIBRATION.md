# 相机内参与水下双目折射标定规程（WP5）

本规程适用于 **FOUNDER FD-UAC-01（平板视窗不锈钢防水壳体，1920×1080）** 双机系统。标定分两步进行：
1. **空气中隔着防水视窗标定单机内参与镜头畸变**（`scripts/calibrate_intrinsics_air.py`）；
2. **水下双面/单面 ChArUco 联合折射平差标定外参与世界坐标系锚定**（`scripts/calibrate_dual_charuco.py`）。

> 切勿在真机实验中使用 `configs/tank_and_cameras.yaml` 中的仿真先验内参（`dist_coeffs = [0, 0, 0, 0, 0]`）。未标定畸变和内参会在水下折射模型中被放大为系统性位姿偏差。

---

## 一、 标定板准备与尺度核验

- 使用仓库提供的 `7 × 5`、`80.0 mm` 方格 ChArUco 板（`docs/figures/printable_charuco_7x5_80mm.png`，含 `20 mm` 白边整幅 `600 × 440 mm`），也可运行 `python scripts/calibrate_dual_charuco.py --export_printable_png ...` 重新导出。
- 印制在防水哑光材料并裱贴在平整刚性背板上（双面板时记录背板含双面贴膜总厚度 `board_thickness_m`，典型约 `5 mm`）。
- **必须用钢尺实测打印后的单个黑方格边长**（跨 5 格量总长除以 5），将实测值（米）通过 `--square_len_m` 与 `--marker_len_m` 传入标定脚本。

---

## 二、 第一步：空气中隔着平板视窗标定内参与畸变（WP5.3）

在空气中隔着 5 mm 平板玻璃（`n = 1.52`）拍摄时，斜入射光线会产生与板距 $1/Z$ 成反比的平行侧移（45°、0.5 m 处达 `4.58 px`）。`calibrate_intrinsics_air.py` 采用两阶段标定：
- **Step 1**：`cv2.calibrateCamera`（支持 5 参数 `k5` 与 8 参数 `rational` 模型）+ 离群视角剔除（超过中位数 `3×` 且 `> 0.75 px` 最多两轮）；
- **Step 2**：以 Step 1 为初值，采用 **空气 → 玻璃 → 空气** 精确平板折射模型联合精修 `(fx, fy, cx, cy, dist)` 与每帧板位姿，并强制通过畸变单调性检查（`check_distortion_monotonic`，防止边缘折返不可逆）。

### 实拍操作清单
1. **保持壳体完好**：隔着实际防水视窗玻璃在空气中拍摄（不要拆下玻璃标完再装回，也不要在拆装后改变镜座位置）。
2. **码流一致性**：使用与水池实验完全相同的主码流（`1920 × 1080`），提高码率或使用单帧抓图接口以降低压缩块对角点的影响。
3. **关闭几何预处理**：在相机 Web/ONVIF 后台关闭电子防抖、畸变校正或去鱼眼功能；若硬件固件无法关闭，后续所有实验必须保持完全相同的设置。
4. **采集 25–40 张图像**：
   - 板距覆盖 **`0.4 – 1.5 m`**（兼顾近距大视场角与远距）；
   - 姿态倾角覆盖 **`±45°`**（俯仰、偏航、滚转多方向变化）；
   - **必须覆盖图像四个角与四条边缘**（否则高阶项 `k3` 容易在画面角落外推折返）。

### 运行命令
```bash
# 合成自检（验证标定代码精度，输出至 /tmp）
python scripts/calibrate_intrinsics_air.py --self_test

# 真机标定（分别对 cam_1 和 cam_2 执行）
python scripts/calibrate_intrinsics_air.py \
  --images /path/to/air_calib_cam1 \
  --camera cam_1 \
  --model k5 \
  --flat_port \
  --glass_thickness_m 0.005 \
  --n_glass 1.52 \
  --square_len_m 0.080 \
  --marker_len_m 0.060 \
  --out configs/intrinsics_cam_1.yaml
```

### 合格判定线
- 总重投影 `rms_px < 0.50 px`（合成自检实测 `~0.14 px`）；
- `16 × 9` 网格角点覆盖率 `coverage ≥ 0.80`；
- `monotonic_ok: true`（不通过时脚本直接报错拒绝输出）；
- 若下节敏感性容差表对 `fx/fy`、`cx/cy` 或 `k1` 有更严约束，以容差表为准。

---

## 三、 第二步：水下双目 ChArUco 折射联合标定（WP5.4 / WP5.6）

1. 将两台相机固定在水池对角错层工位后，使用 `scripts/capture_rtsp_dual_fduac01.py --mode calib` 采集 15–30 对同步双面（或单面）水下 ChArUco 图像（板在核心工作区多位置、多倾角摆放）。
2. 若需与水池重力垂向（Z-up）及龙门架对齐，准备一块已知水池世界系位姿 `T_w_board` 的锚定帧 YAML（`--world_anchor_yaml`）。
3. 传入第一步生成的两份内参文件运行联合折射平差：
```bash
python scripts/calibrate_dual_charuco.py \
  --cam1_dir /path/to/underwater_calib/cam1 \
  --cam2_dir /path/to/underwater_calib/cam2 \
  --intrinsics1 configs/intrinsics_cam_1.yaml \
  --intrinsics2 configs/intrinsics_cam_2.yaml \
  --square_len_m 0.080 \
  --marker_len_m 0.060 \
  --board_thickness_m 0.005 \
  --world_anchor_yaml /path/to/world_anchor.yaml \
  --estimate_front_back \
  --out configs/calibrated_rig.yaml
```
- `--estimate_front_back`：双面板建议开启，可联合估计正背面贴膜错位（高斯先验 `2 mm / 0.5°`），防止双面印刷偏移直接污染外参 `T_{C2 <- C1}`。
- `--optimize_port_tilt`：可选估计视窗玻璃法向倾角（限幅 `±3°`、高斯先验 `1°`），并自动计算参数相关系数矩阵，相关性 `> 0.95` 时触发警告。

### 标定后必检指标（自动写入 `calibrated_rig.yaml`）
1. **20% 留出帧重投影 RMS**（`holdout_reproj_rmse_px`）：目标 **`< 0.70 px`**；
2. **双目三角化相邻角点尺度检查**（`adjacent_corner_scale_check.median_bias_mm`）：实测相邻角点 3D 距离减去钢尺实测方格边长的中位偏差应满足 **`|median_bias_mm| < 0.30 mm`**，并记录离散度 `mad_mm`；
3. **世界系锚定检查**：`world_frame` 必须为 `"tank_world"` 方可启用重力相关水动力 EKF 或龙门架对比；
4. **内参溯源检查**：`intrinsics_source` 应为 `"air_calibrated"` 并完整记录 `intrinsics_provenance` SHA-256。

---

## 四、 敏感性容差表与更严合格线说明（WP6.1）

下表由 `scripts/sensitivity_study.py --publish` 在 **21 条轨迹（README 48 帧 + 20 条三族随机轨迹，共 368 个位姿）** 上采用公共随机数（CRN）测得（完整数据见 `docs/results/sensitivity_study.json`）：

![标定误差与时间偏移龙卷风敏感性图](figures/sensitivity_tornado.png)

判定阈值：**位置中位误差增量 `≤ +2.0 mm` 且 SO(3) 旋转中位误差增量 `≤ +0.2°`**（在实测扰动档位之间线性插值，取无标记与 AprilTag 两者中的更严值）：

| 参数项 | 作用范围 | 单位 | 无标记容差 (+2mm/+0.2°) | AprilTag 容差 (+2mm/+0.2°) | 建议标定上限（取更严值） |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `cx_cy_px` | `both_cams` | px | ≤ 0.336 px | ≤ 0.229 px | **≤ 0.229 px** |
| `cx_cy_px` | `cam1_only` | px | ≤ 0.915 px | ≤ 0.433 px | **≤ 0.433 px** |
| `fx_fy_pct` | `cam1_only` | % | ≤ 0.347 % | ≤ 0.223 % | **≤ 0.223 %** |
| `fx_fy_pct` | `both_cams` | % | ≤ 0.706 % | ≤ 0.464 % | **≤ 0.464 %** |
| `unmodeled_k1` | `cam1_only` | `\|k1\|` | ≤ 0.0122 | ≤ 0.0157 | **≤ 0.0122** |
| `unmodeled_k1` | `both_cams` | `\|k1\|` | ≤ 0.0136 | ≤ 0.0211 | **≤ 0.0136** |
| `extrinsic_rot_x_deg` | `cam2_only` | deg | ≤ 0.164 deg | ≤ 0.0208 deg | **≤ 0.0208 deg** |
| `extrinsic_rot_y_deg` | `cam2_only` | deg | ≤ 0.0496 deg | ≤ 0.0227 deg | **≤ 0.0227 deg** |
| `extrinsic_rot_z_deg` | `cam2_only` | deg | >0.2 deg | ≤ 0.16 deg | **≤ 0.16 deg** |
| `extrinsic_trans_x_mm` | `cam2_only` | mm | ≤ 2.73 mm | ≤ 1.26 mm | **≤ 1.26 mm** |
| `extrinsic_trans_y_mm` | `cam2_only` | mm | >5 mm | ≤ 1.18 mm | **≤ 1.18 mm** |
| `extrinsic_trans_z_mm` | `cam2_only` | mm | >5 mm | >5 mm | >5 mm |
| `port_tilt_y_deg` | `both_cams` | deg | ≤ 0.0554 deg | ≤ 0.0366 deg | **≤ 0.0366 deg** |
| `port_tilt_y_deg` | `cam1_only` | deg | ≤ 0.168 deg | ≤ 0.0776 deg | **≤ 0.0776 deg** |
| `port_tilt_x_deg` | `cam1_only` | deg | ≤ 0.587 deg | ≤ 0.0734 deg | **≤ 0.0734 deg** |
| `port_tilt_x_deg` | `both_cams` | deg | ≤ 0.367 deg | ≤ 0.256 deg | **≤ 0.256 deg** |
| `time_offset_ms` | `cam2_only` | ms | ≤ 25.1 ms | ≤ 10.5 ms | **≤ 10.5 ms** |
| `port_distance_mm` | `cam1_only` / `both` | mm | >4 mm | >4 mm | >4 mm |
| `glass_thickness_mm` | `cam1_only` / `both` | mm | >1 mm | >1 mm | >1 mm |
| `n_water` | `both_cams` | Δn | >0.005 Δn | >0.005 Δn | >0.005 Δn |
| `n_glass` | `cam1_only` / `both` | Δn | >0.02 Δn | >0.02 Δn | >0.02 Δn |

### 相对 WP5 原初步合格线更严的关键约束（以本表为准）
1. **主点 `cx, cy`**：容差表要求 **`≤ 0.23–0.43 px`**（远严于 WP5.3 初步设定的 `2 px`；需确保空气标定 25–40 视角完整覆盖四角、RMS `< 0.3 px`，合成自检已达 `0.12–0.14 px`）。
2. **外参旋转（`extrinsic_rot_x/y`）与视窗倾角（`port_tilt_y`）**：在 `5.74 m` 长基线下，仅 `0.05°` 角度偏置即可造成 `5 mm` 射线偏移，AprilTag 容差严至 **`0.02°–0.04°`**（双机自检实测旋转误差 `0.012°`，满足要求；若视窗装配存在明显偏斜应启用 `--optimize_port_tilt` 并检查相关性警告）。
3. **未建模畸变 `k1`**：允许上限仅 **`|k1| ≤ 0.012`**，真机 2.8 mm 广角镜（`|k1| ~ 0.15–0.25`）必须完成 WP5.3 空气标定。
4. **双机时间同步偏移（`time_offset_ms`）**：动态工况下 AprilTag 要求 **`≤ 10.5 ms`**、无标记要求 **`≤ 25.1 ms`**；单帧量化（30 fps 下 `±33 ms`）已超出容差，必须使用 `scripts/estimate_flash_offset.py` 启用亚帧插值完成闪光同步标定（实测误差 `< 5 ms`）。
5. **非敏感项**：视窗空气距（`> 4 mm`）、玻璃厚度（`> 1 mm`）、玻璃与水折射率（`> 0.02` / `> 0.005`）在当前标称精度下对位姿影响较小，按图纸标称值即可。

