# Changelog

All notable changes to `auv-tank-pose` are documented in this file.

## [0.2.0] - 2026-12-07

Comprehensive engineering hardening, calibration toolchain, AprilTag & EKF root-cause fixes, and CI suite following the WP1–WP9 action plan:

### Packaging, CI & Assets (WP1–WP3)
- Split heavy optional dependencies into extras (`viz`, `mesh`, `apriltag`, `vision`, `train`, `dev`, `all`); added PEP 562 lazy imports so `import auv_tank_pose` succeeds on a clean install without `torch`/`trimesh`/`ultralytics` while preserving all 21 `__all__` symbols.
- Split `tro_markerless_pose.py` into `underwater_degradation.py`, `roi.py`, `cad_refiner.py`, and `roi_dsnt_net.py` with full backwards-compatible re-exports; added `cad_decimation="auto"|"open3d"|"stride"` tracking and unified config/camera loader (`config.py`).
- Defaulted script outputs to `outputs/<script>/` (gitignored) with `--publish`, `--results_suffix`, `*.meta.json`, and `scripts/compare_results.py` so existing `docs/results/` and `docs/figures/` are never silently overwritten.
- Added modular `src/auv_tank_pose/regression.py`, `src/auv_tank_pose/capture.py`, full `pytest` suite (`tests/`), and GitHub Actions CI (`.github/workflows/ci.yml` on Python 3.10 & 3.12 + `vision-smoke` + `workflow_dispatch` slow job).
- Added stdlib-only `scripts/fetch_assets.py` (SHA-256 + safe tar extraction), `scripts/make_asset_manifest.py` (reproducible tar.gz), `scripts/verify_metric_mesh.py`, `scripts/build_remus_apriltag_usd.py`, `assets/manifest.json`, `docs/ASSETS.md`, and `docs/ENVIRONMENT.md`.

### AprilTag Reference Fix (WP4)
- Added `tag_source="opencv"|"apriltag_official"` corner-permutation selector, lazy `pupil_apriltags` detector loading, vector A4 PDF sheet generator (`scripts/make_apriltag_sheet.py`), and `docs/APRILTAG_PRINTING.md`.
- Added IPPE dual-solution candidate seeding (`_tag_ippe_candidates`), `init_strategy="refine_all"`, sub-pixel planar ambiguity detection (`ambiguous`, `selected_by`, `cost_ratio_second_best`), eliminating all 30 legacy single-tag flips across 20 synthetic seeds (`0` unambiguous flips).

### Lens & Underwater Calibration Toolchain (WP5)
- Fixed OpenCV 4/5 iterative undistortion convergence (`_undistort_to_normalized`), reducing distorted round-trip error from `3.07 px` to `< 1e-12 px`.
- Added radial+tangential monotonicity verification (`check_distortion_monotonic`) and `SubmergedCamera(..., image_size=...)` warning.
- Extracted `render_planar_target` (`synthetic_render.py`) with bit-exact `(8, 6)` legacy parity and sub-0.1 px anti-aliased `(32, 24)` fine-grid rendering.
- Added two-stage in-air flat-port calibration (`intrinsics_calibration.py`, `scripts/calibrate_intrinsics_air.py`), `--intrinsics1/--intrinsics2` provenance tracking, 20% holdout RMS & triangulated adjacent-corner scale checks, `--estimate_front_back`, `--optimize_port_tilt` (with `> 0.95` correlation warnings), and `docs/CALIBRATION.md`.

### Sensitivity Analysis & Time Synchronization (WP6)
- Added 21-trajectory Common-Random-Numbers calibration & time-offset sensitivity study (`scripts/sensitivity_study.py`), tornado chart (`docs/figures/sensitivity_tornado.png`), and tolerance table integrated into `docs/CALIBRATION.md`.
- Hardened `scripts/capture_rtsp_dual_fduac01.py` with per-frame flushed+fsynced `sync_timestamps.jsonl` and `--no_preview`; added `scripts/estimate_flash_offset.py` with MAD flash onset detection, sub-frame rising-edge interpolation (`<= 5 ms` error at 30 fps), and optional PTS regression.

### EKF Redesign & Multi-Trajectory Evaluation (WP7)
- Added `motion_model="constant_velocity"`, configurable `process_noise` & `P0_diag`, and `max_coast_s`/`is_stale()` to `TorpedoHydroEKF` (verified bit-for-bit identical under default legacy settings against pre-WP7 gold standard).
- Added `PoseFusion` (`fusion.py`) supporting `legacy` and `vision_first` policies, wired into both evaluation scripts with `--tau_cruise`, `--ekf_motion_model`, `--ekf_config`, `--fusion_policy`, and `--ekf_init_speed`.
- Added multi-family trajectory generator (`kinematic`, `hydro`, `towed`), `scripts/eval_ekf_pose_level.py` (tuned strictly on seeds `0..29` -> `configs/ekf_tuned.yaml`; evaluated on held-out seeds `30..49` with 2000-resample bootstrap 95% CIs, passing all 4 acceptance criteria with `0.57%` outlier acceptance vs `30.3%` legacy), and `docs/EKF_TUNING.md`.

### Field Verification Tools & Hygiene (WP8–WP9)
- Added GT-free offline recording inference (`scripts/run_pose_on_recording.py`), Kabsch gantry registration (`scripts/register_gantry.py`), and gantry/inclinometer evaluation (`scripts/eval_vs_gantry.py`).
- Fixed silent water-rendering exception swallowing in `generate_isaac_dataset.py` (`--require_water_rendering` + `water_rendering_applied` metadata), replaced `assert` with `ValueError` in `calibration_charuco.py`, renamed `dsnt_js_heatmap_loss` to `dsnt_kl_heatmap_loss` (keeping alias), documented uncalibrated spread & network downloads, added `--seed` & device-aware AMP to training scripts, and unified `acrylic_mid_tube_half_length_m: 0.235` in config.

## [0.1.0] - 2026-12-06
- Initial release with dual flat-port Snell refraction geometry, 3-stage T-RO markerless pipeline, hydrodynamic EKF, ChArUco calibration, and Isaac Sim 6.0 RTX evaluation scripts.
