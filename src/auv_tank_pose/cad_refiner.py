"""Vectorized Möller-Trumbore ray-mesh visibility & Z-buffered front-surface CAD refiner."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple
import warnings

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .refractive_stereo import SubmergedCamera


def ray_triangles_first_hit(
    ray_origins: np.ndarray,
    ray_dirs: np.ndarray,
    tri_v0: np.ndarray,
    tri_e1: np.ndarray,
    tri_e2: np.ndarray,
    eps: float = 1e-7,
) -> np.ndarray:
    """
    Vectorized Möller-Trumbore ray-triangle first-intersection distance t_min (M,)
    for M rays against F triangles in pure NumPy.
    Returns np.inf for rays with no forward intersection.
    """
    O = ray_origins[:, None, :]
    D = ray_dirs[:, None, :]
    h = np.cross(D, tri_e2[None, :, :])
    a = np.sum(tri_e1[None, :, :] * h, axis=-1)  # (M, F)
    valid = np.abs(a) > eps
    f = np.where(valid, 1.0 / np.where(valid, a, 1.0), 0.0)

    s = O - tri_v0[None, :, :]
    u = f * np.sum(s * h, axis=-1)
    valid &= (u >= 0.0) & (u <= 1.0)

    q = np.cross(s, tri_e1[None, :, :])
    v = f * np.sum(D * q, axis=-1)
    valid &= (v >= 0.0) & (u + v <= 1.0)

    t = f * np.sum(tri_e2[None, :, :] * q, axis=-1)
    valid &= t > 1e-4
    t_masked = np.where(valid, t, np.inf)
    return np.min(t_masked, axis=1)


class RefractiveCADContourRefiner:
    """
    Refines 6-DoF pose T_{W <- B} by aligning VISIBLE FRONT-SURFACE 3D CAD occluding silhouette
    points against image gradient edges across dual underwater flat-port cameras.
    Uses front-face Z-buffer silhouette extraction + batched Möller-Trumbore first-hit ray casting
    so back-facing hidden surfaces can NEVER be matched to 2D silhouette edges.
    """

    def __init__(
        self,
        cad_mesh_path: str | Path,
        target_faces: int = 900,
        decimation: str = "auto",
        acrylic_half_length_m: float = 0.235,
    ) -> None:
        if decimation not in ("auto", "open3d", "stride"):
            raise ValueError(f"Unsupported decimation='{decimation}'; expected 'auto', 'open3d', or 'stride'.")

        try:
            import trimesh
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "RefractiveCADContourRefiner requires the optional 'mesh' dependency (missing: trimesh). "
                "Install it with: pip install -e '.[mesh]'"
            ) from exc

        self.acrylic_half_length_m = float(acrylic_half_length_m)
        mesh = trimesh.load_mesh(str(cad_mesh_path))
        if len(mesh.faces) > target_faces:
            use_o3d = False
            if decimation in ("auto", "open3d"):
                try:
                    import open3d as o3d

                    o3m = o3d.geometry.TriangleMesh(
                        o3d.utility.Vector3dVector(np.asarray(mesh.vertices, dtype=np.float64)),
                        o3d.utility.Vector3iVector(np.asarray(mesh.faces, dtype=np.int32)),
                    )
                    o3m = o3m.simplify_quadric_decimation(target_number_of_triangles=target_faces)
                    o3m.compute_triangle_normals()
                    self.verts_b = np.asarray(o3m.vertices, dtype=np.float64)
                    self.faces = np.asarray(o3m.triangles, dtype=np.int32)
                    self.face_normals_b = np.asarray(o3m.triangle_normals, dtype=np.float64)
                    self.decimation_used = "open3d"
                    use_o3d = True
                except Exception as exc:
                    if decimation == "open3d":
                        raise RuntimeError(
                            f"decimation='open3d' requested but Open3D quadric decimation failed: {exc}"
                        ) from exc
                    warnings.warn(
                        f"Open3D quadric decimation unavailable ({exc}); falling back to stride face sampling. "
                        "Results may differ slightly from Open3D-decimated meshes.",
                        RuntimeWarning,
                        stacklevel=2,
                    )

            if not use_o3d:
                step = max(1, len(mesh.faces) // target_faces)
                self.faces = np.asarray(mesh.faces[::step], dtype=np.int32)
                used_v, inv = np.unique(self.faces.ravel(), return_inverse=True)
                self.verts_b = np.asarray(mesh.vertices[used_v], dtype=np.float64)
                self.faces = inv.reshape(-1, 3)
                sub_m = trimesh.Trimesh(vertices=self.verts_b, faces=self.faces, process=False)
                self.face_normals_b = np.asarray(sub_m.face_normals, dtype=np.float64)
                self.decimation_used = "stride"
        else:
            self.verts_b = np.asarray(mesh.vertices, dtype=np.float64)
            self.faces = np.asarray(mesh.faces, dtype=np.int32)
            self.face_normals_b = np.asarray(mesh.face_normals, dtype=np.float64)
            self.decimation_used = "none"

        self.tri_v0_b = self.verts_b[self.faces[:, 0]]
        self.tri_e1_b = self.verts_b[self.faces[:, 1]] - self.tri_v0_b
        self.tri_e2_b = self.verts_b[self.faces[:, 2]] - self.tri_v0_b

    def check_keypoints_3d_visibility(
        self,
        cam: SubmergedCamera,
        T_w_b: np.ndarray,
        kpts_body: np.ndarray,
        occlusion_tol_m: float = 0.008,
    ) -> np.ndarray:
        """
        Test whether each 3D surface keypoint is truly visible from `cam` or occluded by the opaque
        3D-printed hull/tail sections (excluding the translucent acrylic mid-tube |x_body| <= acrylic_half_length_m).
        """
        R_wb = T_w_b[:3, :3]
        t_wb = T_w_b[:3, 3]
        kpts_w = kpts_body @ R_wb.T + t_wb
        uv_k, ok_k = cam.project_world_point(kpts_w, return_valid=True)
        vis_3d = ok_k.copy()
        idx_ok = np.where(ok_k)[0]
        if len(idx_ok) == 0:
            return vis_3d

        o_w, d_w = cam.pixel_to_water_ray_world(uv_k[idx_ok])
        o_b = (o_w - t_wb) @ R_wb
        d_b = d_w @ R_wb
        d_b = d_b / np.clip(np.linalg.norm(d_b, axis=1, keepdims=True), 1e-12, None)
        dist_kpt = np.linalg.norm(kpts_body[idx_ok] - o_b, axis=1)

        tri_cx = (
            self.verts_b[self.faces[:, 0], 0]
            + self.verts_b[self.faces[:, 1], 0]
            + self.verts_b[self.faces[:, 2], 0]
        ) / 3.0
        opaque = np.abs(tri_cx) > self.acrylic_half_length_m
        t_first = ray_triangles_first_hit(
            o_b,
            d_b,
            self.tri_v0_b[opaque],
            self.tri_e1_b[opaque],
            self.tri_e2_b[opaque],
        )
        unoccluded = t_first >= (dist_kpt - occlusion_tol_m)
        vis_3d[idx_ok] = unoccluded
        return vis_3d

    def _extract_contour_correspondences(
        self,
        cam: SubmergedCamera,
        img_gray: np.ndarray,
        T_w_b: np.ndarray,
        max_samples: int = 56,
        search_radius_px: int = 5,
        min_grad_thresh: float = 16.0,
        ignore_dorsal_sting_mount: bool = False,
        sting_x_range_body_m: Tuple[float, float] = (-0.015, 0.085),
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Z-buffer front-facing triangles -> outer silhouette -> exact visible front-surface 3D vertex attribution.
        """
        H, W = img_gray.shape[:2]
        R_wb, t_wb = T_w_b[:3, :3], T_w_b[:3, 3]
        verts_w = self.verts_b @ R_wb.T + t_wb
        uv_verts, ok_v = cam.project_world_point(verts_w, force_pinhole=False, return_valid=True)
        if not np.all(ok_v):
            return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 2))

        u_min = int(max(10, np.floor(uv_verts[:, 0].min()) - 16))
        u_max = int(min(W - 10, np.ceil(uv_verts[:, 0].max()) + 16))
        v_min = int(max(10, np.floor(uv_verts[:, 1].min()) - 16))
        v_max = int(min(H - 10, np.ceil(uv_verts[:, 1].max()) + 16))
        rw, rh = u_max - u_min, v_max - v_min
        if rw < 24 or rh < 14 or rw > W or rh > H:
            return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 2))

        tri_centers_w = verts_w[self.faces].mean(axis=1)
        normals_w = self.face_normals_b @ R_wb.T
        view_vecs_w = tri_centers_w - cam.T_w_c[:3, 3]
        front_mask = np.sum(normals_w * view_vecs_w, axis=1) < 1e-4
        front_ids = np.where(front_mask)[0]
        if len(front_ids) < 10:
            return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 2))

        tri_depths = np.linalg.norm(view_vecs_w[front_ids], axis=1)
        paint_order = front_ids[np.argsort(-tri_depths)]

        tri_id_buf = np.zeros((rh, rw), dtype=np.int32)
        uv_local = np.round(uv_verts - np.array([[u_min, v_min]])).astype(np.int32)
        for f_id in paint_order:
            cv2.fillConvexPoly(tri_id_buf, uv_local[self.faces[f_id]], int(f_id) + 1)

        mask = (tri_id_buf > 0).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 2))
        cnt = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
        if len(cnt) < 20:
            return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 2))

        step = max(1, len(cnt) // max_samples)
        idxs = np.arange(0, len(cnt), step)[:max_samples]

        roi_gray = cv2.GaussianBlur(img_gray[v_min:v_max, u_min:u_max], (3, 3), 0.7)
        gx = cv2.Scharr(roi_gray, cv2.CV_32F, 1, 0) / 16.0
        gy = cv2.Scharr(roi_gray, cv2.CV_32F, 0, 1) / 16.0

        cand_ploc, cand_ncand, cand_uv_in1, cand_uv_in2 = [], [], [], []
        for k_i in idxs:
            p_loc = cnt[k_i]
            p_prev = cnt[(k_i - 3) % len(cnt)]
            p_next = cnt[(k_i + 3) % len(cnt)]
            tang = p_next - p_prev
            tn = np.linalg.norm(tang)
            if tn < 1e-4:
                continue
            tang /= tn
            n_cand = np.array([tang[1], -tang[0]], dtype=np.float64)
            probe_out = np.round(p_loc + 2.0 * n_cand).astype(int)
            if 0 <= probe_out[0] < rw and 0 <= probe_out[1] < rh and mask[probe_out[1], probe_out[0]] > 0:
                n_cand = -n_cand
            cand_ploc.append(p_loc)
            cand_ncand.append(n_cand)
            cand_uv_in1.append(p_loc - 1.25 * n_cand + np.array([u_min, v_min], dtype=np.float64))
            cand_uv_in2.append(p_loc - 2.50 * n_cand + np.array([u_min, v_min], dtype=np.float64))

        if not cand_ploc:
            return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 2))

        uv1 = np.asarray(cand_uv_in1, dtype=np.float64)
        uv2 = np.asarray(cand_uv_in2, dtype=np.float64)
        ow1, dw1 = cam.pixel_to_water_ray_world(uv1)
        ob1 = (ow1 - t_wb) @ R_wb
        db1 = dw1 @ R_wb
        db1 /= np.clip(np.linalg.norm(db1, axis=1, keepdims=True), 1e-12, None)
        t1 = ray_triangles_first_hit(ob1, db1, self.tri_v0_b, self.tri_e1_b, self.tri_e2_b)

        miss = (~np.isfinite(t1)) | (t1 <= 0.05)
        if np.any(miss):
            ow2, dw2 = cam.pixel_to_water_ray_world(uv2[miss])
            ob2 = (ow2 - t_wb) @ R_wb
            db2 = dw2 @ R_wb
            db2 /= np.clip(np.linalg.norm(db2, axis=1, keepdims=True), 1e-12, None)
            t2 = ray_triangles_first_hit(ob2, db2, self.tri_v0_b, self.tri_e1_b, self.tri_e2_b)
            ob1[miss] = ob2
            db1[miss] = db2
            t1[miss] = t2

        matched_vb, matched_n2d, matched_euv = [], [], []
        for idx_c, (p_loc, n_cand) in enumerate(zip(cand_ploc, cand_ncand)):
            t_hit = float(t1[idx_c])
            if not np.isfinite(t_hit) or t_hit <= 0.05:
                continue
            vb = ob1[idx_c] + t_hit * db1[idx_c]
            p_full = p_loc + np.array([u_min, v_min], dtype=np.float64)

            if ignore_dorsal_sting_mount and (sting_x_range_body_m[0] <= vb[0] <= sting_x_range_body_m[1]) and vb[2] > 0.03:
                continue

            best_score = -1.0
            best_s = 0.0
            for s in range(-search_radius_px, search_radius_px + 1):
                sx = int(round(p_loc[0] + s * n_cand[0]))
                sy = int(round(p_loc[1] + s * n_cand[1]))
                if 2 <= sx < rw - 2 and 2 <= sy < rh - 2:
                    g_proj = abs(float(gx[sy, sx]) * n_cand[0] + float(gy[sy, sx]) * n_cand[1])
                    score = g_proj * (1.0 - 0.04 * abs(s))
                    if g_proj >= min_grad_thresh and score > best_score:
                        best_score = score
                        best_s = float(s)

            if best_score > 0.0:
                matched_vb.append(vb)
                matched_n2d.append(n_cand)
                matched_euv.append(p_full + best_s * n_cand)

        if not matched_vb:
            return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 2))
        return np.array(matched_vb), np.array(matched_n2d), np.array(matched_euv)

    def refine_pose(
        self,
        cameras: List[SubmergedCamera],
        images_bgr: List[np.ndarray],
        T_init: np.ndarray,
        kpts_body: np.ndarray,
        uv_kpts_list: List[np.ndarray],
        vis_list: List[np.ndarray],
        sigma_uv_px_list: List[np.ndarray],
        contour_weight: float = 0.16,
        n_outer_iters: int = 2,
        ignore_dorsal_sting_mount: bool = False,
        sting_x_range_body_m: Tuple[float, float] = (-0.015, 0.085),
    ) -> np.ndarray:
        """Jointly optimize Anisotropic Sub-Pixel Keypoints + Visible Front-Surface CAD Silhouette Normals."""
        grays = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im for im in images_bgr]
        T_curr = T_init.copy()

        for _ in range(n_outer_iters):
            corr_per_cam = [
                self._extract_contour_correspondences(
                    cam,
                    gr,
                    T_curr,
                    ignore_dorsal_sting_mount=ignore_dorsal_sting_mount,
                    sting_x_range_body_m=sting_x_range_body_m,
                )
                for cam, gr in zip(cameras, grays)
            ]
            if sum(len(c[0]) for c in corr_per_cam) < 8:
                break

            rvec0 = Rotation.from_matrix(T_curr[:3, :3]).as_rotvec()
            x0 = np.concatenate([rvec0, T_curr[:3, 3]])

            def residuals(x: np.ndarray) -> np.ndarray:
                Rm = Rotation.from_rotvec(x[:3]).as_matrix()
                tm = x[3:6]
                res_parts = []

                kw = kpts_body @ Rm.T + tm
                for cam, uv_obs, vis, sig_uv in zip(cameras, uv_kpts_list, vis_list, sigma_uv_px_list):
                    idx = np.where(vis)[0]
                    if len(idx) > 0:
                        uv_p = cam.project_world_point(kw[idx], force_pinhole=False)
                        w_inv_uv = 10.0 / np.clip(sig_uv[idx], 3.0, 50.0)
                        diff = np.nan_to_num(uv_p - uv_obs[idx], nan=500.0, posinf=500.0, neginf=-500.0) * w_inv_uv
                        res_parts.append(diff.ravel())

                for cam, (vb, n2d, euv) in zip(cameras, corr_per_cam):
                    if len(vb) > 0:
                        vw = vb @ Rm.T + tm
                        uv_v = cam.project_world_point(vw, force_pinhole=False)
                        diff_v = np.nan_to_num(uv_v - euv, nan=500.0, posinf=500.0, neginf=-500.0)
                        n_err = np.sum(diff_v * n2d, axis=1) * contour_weight
                        res_parts.append(n_err)

                return np.concatenate(res_parts)

            cost_before = float(np.sum(residuals(x0) ** 2))
            sol = least_squares(
                residuals,
                x0,
                bounds=(
                    x0 - np.array([0.30, 0.30, 0.30, 0.10, 0.10, 0.10]),
                    x0 + np.array([0.30, 0.30, 0.30, 0.10, 0.10, 0.10]),
                ),
                method="trf",
                loss="soft_l1",
                f_scale=1.5,
                max_nfev=30,
            )
            cost_after = float(np.sum(residuals(sol.x) ** 2))
            if sol.success and np.all(np.isfinite(sol.x)) and cost_after <= cost_before:
                R_new = Rotation.from_rotvec(sol.x[:3]).as_matrix()
                if np.all(np.isfinite(R_new)) and abs(np.linalg.det(R_new) - 1.0) < 1e-3:
                    T_curr = np.eye(4, dtype=np.float64)
                    T_curr[:3, :3] = R_new
                    T_curr[:3, 3] = sol.x[3:6]

        return T_curr
