#!/usr/bin/env python3
"""
Build `datasets/models/REMUS_with_apriltags.usd` from `datasets/models/REMUS_metric.usd` (WP3).

Attaches 4 vector-crisp waterproof `tag36h11` AprilTag fiducial plates (OpenCV generator,
matching `tag_source="opencv"`) onto the REMUS AUV hull using `default_remus_apriltag_collar`.
Requires Isaac Sim / OpenUSD (`pxr`).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import cv2
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

from auv_tank_pose.apriltag_pose import default_remus_apriltag_collar


def _tag_cell_grid(tag_id: int) -> np.ndarray:
    """Return (10, 10) uint8 grid (0=black, 255=white): 8x8 tag36h11 inside 1-cell white border."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    inner_8x8 = cv2.aruco.generateImageMarker(aruco_dict, tag_id, 8, borderBits=1)
    grid_10x10 = np.full((10, 10), 255, dtype=np.uint8)
    grid_10x10[1:9, 1:9] = inner_8x8
    return grid_10x10


def main() -> None:
    proj = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Attach 4 vector-crisp AprilTags onto REMUS_metric.usd")
    parser.add_argument("--src_usd", type=str, default=str(proj / "datasets" / "models" / "REMUS_metric.usd"))
    parser.add_argument("--dst_usd", type=str, default=str(proj / "datasets" / "models" / "REMUS_with_apriltags.usd"))
    parser.add_argument("--tag_size_m", type=float, default=0.076)
    args = parser.parse_args()

    shutil.copyfile(args.src_usd, args.dst_usd)
    stage = Usd.Stage.Open(args.dst_usd)

    def make_flat_mat(path: str, rgb: tuple[float, float, float]) -> UsdShade.Material:
        mat = UsdShade.Material.Define(stage, path)
        sh = UsdShade.Shader.Define(stage, path + "/Shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.85)
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        return mat

    mat_black = make_flat_mat("/REMUS/Looks/TagBlack", (0.015, 0.015, 0.015))
    mat_white = make_flat_mat("/REMUS/Looks/TagWhite", (0.97, 0.97, 0.97))

    tags = default_remus_apriltag_collar(tag_size_m=args.tag_size_m)
    black_pts, black_counts, black_indices = [], [], []
    white_pts, white_counts, white_indices = [], [], []

    for t in tags:
        xr = t.x_right_body / np.linalg.norm(t.x_right_body)
        yu = t.y_up_body / np.linalg.norm(t.y_up_body)
        normal = np.cross(xr, yu)
        normal /= np.linalg.norm(normal)

        cell_m = t.tag_size_m / 8.0
        grid = _tag_cell_grid(t.tag_id)
        center = t.center_body_m

        for r in range(10):
            y_hi = (5 - r) * cell_m
            y_lo = (4 - r) * cell_m
            for c in range(10):
                x_lo = (c - 5) * cell_m
                x_hi = (c - 4) * cell_m
                q0 = center + x_lo * xr + y_lo * yu
                q1 = center + x_hi * xr + y_lo * yu
                q2 = center + x_hi * xr + y_hi * yu
                q3 = center + x_lo * xr + y_hi * yu

                if grid[r, c] < 128:
                    base = len(black_pts)
                    black_pts.extend([Gf.Vec3f(*q0.tolist()), Gf.Vec3f(*q1.tolist()), Gf.Vec3f(*q2.tolist()), Gf.Vec3f(*q3.tolist())])
                    black_counts.append(4)
                    black_indices.extend([base, base + 1, base + 2, base + 3])
                else:
                    base = len(white_pts)
                    white_pts.extend([Gf.Vec3f(*q0.tolist()), Gf.Vec3f(*q1.tolist()), Gf.Vec3f(*q2.tolist()), Gf.Vec3f(*q3.tolist())])
                    white_counts.append(4)
                    white_indices.extend([base, base + 1, base + 2, base + 3])

        half_full = 5.0 * cell_m
        bp_c = t.center_body_m - 0.003 * normal
        b0 = bp_c - half_full * xr - half_full * yu
        b1 = bp_c - half_full * xr + half_full * yu
        b2 = bp_c + half_full * xr + half_full * yu
        b3 = bp_c + half_full * xr - half_full * yu
        base = len(black_pts)
        black_pts.extend([Gf.Vec3f(*b0.tolist()), Gf.Vec3f(*b1.tolist()), Gf.Vec3f(*b2.tolist()), Gf.Vec3f(*b3.tolist())])
        black_counts.append(4)
        black_indices.extend([base, base + 1, base + 2, base + 3])

    for name, pts, cnts, idxs, mat in (
        ("/REMUS/AprilTagsBlack", black_pts, black_counts, black_indices, mat_black),
        ("/REMUS/AprilTagsWhite", white_pts, white_counts, white_indices, mat_white),
    ):
        m = UsdGeom.Mesh.Define(stage, name)
        m.CreatePointsAttr(Vt.Vec3fArray(pts))
        m.CreateFaceVertexCountsAttr(Vt.IntArray(cnts))
        m.CreateFaceVertexIndicesAttr(Vt.IntArray(idxs))
        m.CreateDoubleSidedAttr(False)
        m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        UsdShade.MaterialBindingAPI(m.GetPrim()).Bind(mat)

    stage.GetRootLayer().Save()
    print(f"[PASS] Saved REMUS with 4 vector-crisp waterproof AprilTags: {args.dst_usd}")


if __name__ == "__main__":
    main()
