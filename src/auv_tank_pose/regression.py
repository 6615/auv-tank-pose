"""
Modular, independent 9-item physics/optics/vision/EKF/capture/dataset regression suite.

Checks 2, 3, 4, 7, 8 require only core dependencies (E0, zero external assets).
Checks 1, 5, 6, 9 require optional assets/weights and raise `SkipCheck` when absent.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ._compat import warn_if_multiple_opencv
from .capture import freeze_self_test
from .config import load_config
from .hydro_ekf import TorpedoHydroEKF
from .refractive_stereo import SubmergedCamera, triangulate_rays_midpoint


class SkipCheck(Exception):
    """Raised when an optional asset or optional dependency required for a check is missing."""


def _require_files(paths: Iterable[Path], hint: str = "python scripts/fetch_assets.py") -> None:
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise SkipCheck(f"Missing required asset(s): {', '.join(missing)} (fetch with: {hint})")


def _load_eval_cameras(ml_meta: dict) -> List[SubmergedCamera]:
    return [
        SubmergedCamera(
            K=np.array(cd["K"], dtype=np.float64),
            T_w_c=np.array(cd["T_w_c"], dtype=np.float64),
            port_type=cd["port_type"],
            port_distance_m=cd["port_distance_m"],
            port_glass_thickness_m=cd["port_glass_thickness_m"],
            n_air=cd["n_air"],
            n_glass=cd["n_glass"],
            n_water=cd["n_water"],
            dist_coeffs=np.asarray(cd.get("dist_coeffs", [0, 0, 0, 0, 0]), dtype=np.float64),
        )
        for cd in ml_meta["cameras"]
    ]


def check_01_raw_inputs_and_keypoints(proj: Path) -> str:
    raw_dir = proj / "docs/raw_inputs"
    raw_files = [
        raw_dir / "01_gantry_envelope_diagram.jpg",
        raw_dir / "02_REMUS_raw.stl",
        raw_dir / "03_camera_FD-UAC-01_datasheet.jpg",
        raw_dir / "04_Towing_Tank_Upgrade_raw.stl",
    ]
    mesh_path = proj / "datasets/models/REMUS_metric_outer.obj"
    _require_files([*raw_files, mesh_path])

    try:
        import trimesh
    except ModuleNotFoundError as exc:
        raise SkipCheck("Missing optional dependency 'trimesh' (pip install -e '.[mesh]')") from exc

    cfg = load_config(proj / "configs/tank_and_cameras.yaml")
    mesh = trimesh.load(str(mesh_path), force="mesh")
    kpts_b = np.array(list(cfg["torpedo_auv"]["keypoints_body_m"].values()), dtype=np.float64)
    _, dists, _ = trimesh.proximity.closest_point(mesh, kpts_b)
    max_kpt_dist_mm = float(np.max(dists) * 1000.0)
    assert max_kpt_dist_mm < 0.05, f"Keypoint off CAD surface by {max_kpt_dist_mm:.3f} mm!"
    return f"Raw inputs present & all 7 keypoints on REMUS outer CAD (max residual = {max_kpt_dist_mm:.6f} mm)"


def check_02_flatport_snell_domain(proj: Path) -> str:
    cfg = load_config(proj / "configs/tank_and_cameras.yaml")
    med = cfg["media"]
    c1_cfg = cfg["cameras"]["cam_1"]
    K1 = np.array(
        [
            [c1_cfg["fx"], 0.0, c1_cfg["cx"]],
            [0.0, c1_cfg["fy"], c1_cfg["cy"]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    cam1 = SubmergedCamera(
        K=K1,
        T_w_c=np.eye(4, dtype=np.float64),
        port_type=c1_cfg["port_type"],
        port_distance_m=c1_cfg["port_distance_m"],
        port_glass_thickness_m=c1_cfg["port_glass_thickness_m"],
        n_air=med["n_air"],
        n_glass=med["n_glass"],
        n_water=med["n_water"],
    )
    uv_in = np.array([[420.0, 260.0], [960.0, 540.0], [1510.0, 810.0]], dtype=np.float64)
    oc, dc = cam1.pixel_to_water_ray_cam(uv_in, force_pinhole=False)
    pts_c = oc + 2.5 * dc
    uv_rt, ok_rt = cam1.project_cam_point(pts_c, force_pinhole=False, return_valid=True)
    rt_err = float(np.max(np.linalg.norm(uv_rt - uv_in, axis=1)))
    assert np.all(ok_rt) and rt_err < 1e-8, f"Snell roundtrip failed: {rt_err}"

    invalid_pts = np.array([[0.0, 0.0, -2.0], [0.2, 0.1, 0.001], [0.0, 0.0, 0.0]], dtype=np.float64)
    uv_inv, ok_inv = cam1.project_cam_point(invalid_pts, force_pinhole=False, return_valid=True)
    assert not np.any(ok_inv) and np.all(np.isnan(uv_inv)), f"Invalid domain points were not rejected: {ok_inv}, {uv_inv}"
    return f"Flat-port Snell roundtrip ({rt_err:.2e} px) & behind-camera/in-housing NaN guard verified"


def check_03_rgbd_flatport_warp(proj: Path) -> str:
    H, W = 180, 320
    K_small = np.array([[220.0, 0.0, W * 0.5], [0.0, 220.0, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    cam_small = SubmergedCamera(
        K=K_small,
        T_w_c=np.eye(4),
        port_type="flat_port",
        port_distance_m=0.012,
        port_glass_thickness_m=0.006,
        n_air=1.0,
        n_glass=1.52,
        n_water=1.333,
    )
    rgb_pin = np.zeros((H, W, 3), dtype=np.uint8)
    depth_pin = np.full((H, W), 3.0, dtype=np.float32)
    rgb_pin[:, : W // 2] = (0, 255, 0)
    depth_pin[:, : W // 2] = 0.30
    rgb_pin[:, W // 2 :] = (255, 0, 0)
    rgb_warp = cam_small.warp_pinhole_rgbd_to_flatport(rgb_pin, depth_pin, K_pinhole=K_small)
    row_mid = rgb_warp[H // 2]
    us = np.arange(W, dtype=np.float64)
    uv_row = np.column_stack([us, np.full(W, H // 2, dtype=np.float64)])
    o_r, d_r = cam_small.pixel_to_water_ray_cam(uv_row, force_pinhole=False)
    t_fg = (0.30 - o_r[:, 2]) / np.maximum(d_r[:, 2], 1e-6)
    x_at_fg = o_r[:, 0] + t_fg * d_r[:, 0]
    true_fg = x_at_fg < -1e-3
    got_fg = row_mid[:, 1] > 180
    missed_fg_cols = int(np.sum(true_fg & (~got_fg)))
    assert missed_fg_cols == 0, f"Foreground occlusion warp missed {missed_fg_cols} columns!"
    return f"RGB-D flat-port warp foreground discontinuity check ({missed_fg_cols} missed cols)"


def check_04_collinear_triangulation(proj: Path) -> str:
    p_col, skew_col = triangulate_rays_midpoint(
        np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]),
        np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]),
    )
    assert np.all(np.isnan(p_col)) and np.isinf(skew_col), f"Collinear rays should return (NaN, inf), got {p_col}, {skew_col}"
    return "Collinear ray triangulation returns (NaN, inf) without singular-matrix crash"


def check_05_markerless_evidence_gate(proj: Path) -> str:
    ml_json = proj / "datasets/sim_eval_traj/markerless/gt_poses_and_rig.json"
    yolo_w = proj / "weights/remus_yolo11n_pose_best.pt"
    roi_w = proj / "weights/remus_tro_roi_dsnt_best.pt"
    mesh_path = proj / "datasets/models/REMUS_metric_outer.obj"
    _require_files([ml_json, yolo_w, roi_w, mesh_path])

    try:
        from .tro_markerless_pose import TROMarkerlessEstimator
    except ModuleNotFoundError as exc:
        raise SkipCheck(f"Missing optional vision dependency: {exc.name} (pip install -e '.[vision]')") from exc

    ml_meta = json.loads(ml_json.read_text(encoding="utf-8"))
    cams_eval = _load_eval_cameras(ml_meta)
    pts_eval = np.array(ml_meta["keypoints_body_m"], dtype=np.float64)
    tro_est = TROMarkerlessEstimator(yolo_w, roi_w, mesh_path, pts_eval)
    T_prior = np.array(ml_meta["frames"][24]["T_w_b"], dtype=np.float64)

    blank = np.full((1080, 1920, 3), 128, dtype=np.uint8)
    for use_p in [None, T_prior]:
        r_blk = tro_est.estimate_pose(cams_eval, [blank, blank], T_init_guess=use_p, use_cad_contour_refinement=True)
        assert not r_blk["success"], f"Blank image produced false positive (prior={use_p is not None})!"

    noise_fps = 0
    for seed in range(731, 741):
        rng = np.random.default_rng(seed)
        n1 = rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8)
        n2 = rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8)
        rn = tro_est.estimate_pose(cams_eval, [n1, n2], T_init_guess=T_prior, use_cad_contour_refinement=True)
        if rn["success"]:
            noise_fps += 1
    assert noise_fps == 0, f"Random noise produced {noise_fps}/10 false positives!"
    return "Markerless evidence gate: 0/2 blank & 0/10 random noise false positives (with prior)"


def check_06_cad_contour_front_surface(proj: Path) -> str:
    ml_json = proj / "datasets/sim_eval_traj/markerless/gt_poses_and_rig.json"
    img_f24 = proj / "datasets/sim_eval_traj/markerless/cam1/frame_024.png"
    mesh_path = proj / "datasets/models/REMUS_metric_outer.obj"
    _require_files([ml_json, img_f24, mesh_path])

    try:
        import trimesh
    except ModuleNotFoundError as exc:
        raise SkipCheck("Missing optional dependency 'trimesh' (pip install -e '.[mesh]')") from exc

    from .cad_refiner import RefractiveCADContourRefiner

    ml_meta = json.loads(ml_json.read_text(encoding="utf-8"))
    cams_eval = _load_eval_cameras(ml_meta)
    T_prior = np.array(ml_meta["frames"][24]["T_w_b"], dtype=np.float64)
    mesh = trimesh.load(str(mesh_path), force="mesh")
    cad_refiner = RefractiveCADContourRefiner(mesh_path, target_faces=2500)

    im1_f24 = cv2.imread(str(img_f24))
    assert im1_f24 is not None, f"Failed to read {img_f24}"
    im1_gray = cv2.cvtColor(im1_f24, cv2.COLOR_BGR2GRAY)
    vb_s, _, _ = cad_refiner._extract_contour_correspondences(cams_eval[0], im1_gray, T_prior)
    assert len(vb_s) >= 15, f"Too few visible contour samples: {len(vb_s)}"

    R_p, t_p = T_prior[:3, :3], T_prior[:3, 3]
    vw_s = vb_s @ R_p.T + t_p
    uv_s = cams_eval[0].project_world_point(vw_s, force_pinhole=False)
    ow_s, dw_s = cams_eval[0].pixel_to_water_ray_world(uv_s, force_pinhole=False)
    ob_s = (ow_s - t_p) @ R_p
    db_s = dw_s @ R_p
    locs, idx_ray, _ = mesh.ray.intersects_location(ob_s, db_s, multiple_hits=True)
    behind_cnt = 0
    for i in range(len(vb_s)):
        hits = locs[idx_ray == i]
        if len(hits) == 0:
            continue
        t_hits = np.sum((hits - ob_s[i]) * db_s[i], axis=1)
        t_first = float(np.min(t_hits[t_hits > 0.0]))
        t_sample = float(np.dot(vb_s[i] - ob_s[i], db_s[i]))
        if (t_sample - t_first) > 0.005:
            behind_cnt += 1
    assert behind_cnt == 0, f"{behind_cnt}/{len(vb_s)} sampled CAD contour points were >5 mm behind first ray hit!"
    return (
        f"Z-buffer CAD contour front-surface check ({behind_cnt}/{len(vb_s)} >5 mm behind first ray hit, "
        f"decimation={cad_refiner.decimation_used})"
    )


def check_07_hydro_ekf_invariants(proj: Path) -> str:
    ekf = TorpedoHydroEKF(np.eye(4))
    P0 = ekf.P.copy()
    ekf.predict(0.0)
    assert float(np.max(np.abs(ekf.P - P0))) == 0.0, "EKF predict(dt=0) modified covariance!"

    ekf_j = TorpedoHydroEKF(np.eye(4))
    ekf_j.v_b = np.array([0.8, 0.2, -0.1])
    ekf_j.w_b = np.array([0.1, -0.2, 0.3])
    dt_j = 0.2
    F = ekf_j.compute_discrete_jacobian(dt_j, np.zeros(6))
    eps = 1e-5
    R_p = ekf_j.R_wb @ Rotation.from_rotvec([eps, 0.0, 0.0]).as_matrix()
    R_m = ekf_j.R_wb @ Rotation.from_rotvec([-eps, 0.0, 0.0]).as_matrix()
    _, Rp1, _, wp1 = ekf_j._propagate_state(ekf_j.p_w, R_p, ekf_j.v_b, ekf_j.w_b, dt_j, np.zeros(6))
    _, Rm1, _, wm1 = ekf_j._propagate_state(ekf_j.p_w, R_m, ekf_j.v_b, ekf_j.w_b, dt_j, np.zeros(6))
    fd_33 = float(Rotation.from_matrix(Rm1.T @ Rp1).as_rotvec()[0] / (2.0 * eps))
    fd_93 = float((wp1[0] - wm1[0]) / (2.0 * eps))
    assert np.all(np.isfinite(F)) and abs(F[9, 3] - fd_93) < 1e-4 and abs(F[3, 3] - fd_33) < 1e-4 and F[9, 3] < -1.0, (
        f"EKF Jacobian mismatch: F[9,3]={F[9,3]:.5f} vs {fd_93:.5f}, F[3,3]={F[3,3]:.5f} vs {fd_33:.5f}"
    )

    ekf_adv = TorpedoHydroEKF(np.eye(4))
    for _ in range(5):
        ekf_adv.predict(0.05)
        ekf_adv.update_pose(np.eye(4))
    for shift_x in [0.5, -0.7, 1.2]:
        ekf_adv.predict(0.05)
        T_bad = np.eye(4)
        T_bad[0, 3] = shift_x
        _, acc = ekf_adv.update_pose(T_bad)
        assert not acc, f"Adversarial outlier shift={shift_x}m was accepted!"
        assert abs(ekf_adv.p_w[0]) < 0.05, f"EKF teleported to x={ekf_adv.p_w[0]:.3f}m!"
    return f"Hydro EKF dt=0 invariance, discrete Jacobian (F[9,3]={F[9,3]:.4f}), & 3/3 adversarial rejection"


def check_08_rtsp_freeze_dedup(proj: Path) -> str:
    ok = freeze_self_test(verbose=False)
    assert ok
    return "RTSP StereoPairGate frozen-stream deduplication self-test passed (0 duplicates)"


def check_09_dataset_split_isolation(proj: Path) -> str:
    manifest_p = proj / "datasets/remus_yolo_pose/dataset_manifest.json"
    ml_json = proj / "datasets/sim_eval_traj/markerless/gt_poses_and_rig.json"
    at_json = proj / "datasets/sim_eval_traj/apriltag/gt_poses_and_rig.json"
    img_f24 = proj / "datasets/sim_eval_traj/markerless/cam1/frame_024.png"
    _require_files([manifest_p, ml_json, at_json, img_f24])

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    ml_meta = json.loads(ml_json.read_text(encoding="utf-8"))
    at_meta = json.loads(at_json.read_text(encoding="utf-8"))
    im1_f24 = cv2.imread(str(img_f24))
    assert im1_f24 is not None, f"Failed to read {img_f24}"

    train_h = {r["bgr_sha256"] for r in manifest["files"] if r["split"] == "train"}
    val_h = {r["bgr_sha256"] for r in manifest["files"] if r["split"] == "val"}
    eval_ml_h = {f["cam1_bgr_sha256"] for f in ml_meta["frames"]} | {f["cam2_bgr_sha256"] for f in ml_meta["frames"]}
    eval_at_h = {f["cam1_bgr_sha256"] for f in at_meta["frames"]} | {f["cam2_bgr_sha256"] for f in at_meta["frames"]}
    assert len(train_h & val_h) == 0, "Train/Val SHA-256 overlap!"
    assert len(train_h & eval_ml_h) == 0 and len(val_h & eval_ml_h) == 0, "Train/Val vs Eval(markerless) SHA-256 overlap!"
    assert len(train_h & eval_at_h) == 0 and len(val_h & eval_at_h) == 0, "Train/Val vs Eval(apriltag) SHA-256 overlap!"
    assert im1_f24.shape[:2] == (1080, 1920), f"Eval image not 1080P: {im1_f24.shape}"
    assert not (proj / "configs/calibrated_rig.yaml").exists(), "Stale synthetic calibrated_rig.yaml found in configs/!"
    return (
        f"Dataset isolation verified (train={len(train_h)}, val={len(val_h)}, "
        f"eval_ml={len(eval_ml_h)}, eval_at={len(eval_at_h)}, overlap=0, res=1920x1080)"
    )


ALL_CHECKS: List[Tuple[int, Callable[[Path], str]]] = [
    (1, check_01_raw_inputs_and_keypoints),
    (2, check_02_flatport_snell_domain),
    (3, check_03_rgbd_flatport_warp),
    (4, check_04_collinear_triangulation),
    (5, check_05_markerless_evidence_gate),
    (6, check_06_cad_contour_front_surface),
    (7, check_07_hydro_ekf_invariants),
    (8, check_08_rtsp_freeze_dedup),
    (9, check_09_dataset_split_isolation),
]


def run_all_checks(
    proj: Path,
    only: Optional[Iterable[int]] = None,
    require_all: bool = False,
) -> Dict[str, int]:
    """Execute selected regression checks independently and return PASS/SKIP/FAIL counts."""
    warn_if_multiple_opencv()
    selected = set(only) if only is not None else {idx for idx, _ in ALL_CHECKS}
    counts = {"PASS": 0, "SKIP": 0, "FAIL": 0}
    total = len(ALL_CHECKS)

    for idx, fn in ALL_CHECKS:
        if idx not in selected:
            continue
        try:
            msg = fn(proj)
            print(f"  [PASS {idx}/{total}] {msg}")
            counts["PASS"] += 1
        except SkipCheck as exc:
            if require_all:
                print(f"  [FAIL {idx}/{total}] (required) {exc}")
                counts["FAIL"] += 1
            else:
                print(f"  [SKIP {idx}/{total}] {exc}")
                counts["SKIP"] += 1
        except Exception as exc:
            print(f"  [FAIL {idx}/{total}] {type(exc).__name__}: {exc}")
            counts["FAIL"] += 1

    print(f"SUMMARY: {counts['PASS']} PASS, {counts['SKIP']} SKIP, {counts['FAIL']} FAIL")
    return counts
