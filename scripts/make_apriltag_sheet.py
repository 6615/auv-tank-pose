#!/usr/bin/env python3
"""
Generate an exact-scale A4 vector PDF printable sheet of the 4 REMUS tag36h11 markers (WP4.1).

Uses OpenCV `DICT_APRILTAG_36h11` bit matrices (matching `generate_tag36h11_texture` and
`tag_source="opencv"`) drawn as exact vector rectangles (9.5 mm per cell -> 76.0 mm active
black outer border, + 9.5 mm white quiet zone on all sides = 95.0 mm total quad).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

A4_WIDTH_MM = 210.0
A4_HEIGHT_MM = 297.0
MM_PER_INCH = 25.4

TAG_LAYOUT = [
    (0, "ID 0 | Fore Port (+Y)\nRight -> Aft (-X), Up -> +Z"),
    (1, "ID 1 | Fore Starboard (-Y)\nRight -> Fore (+X), Up -> +Z"),
    (2, "ID 2 | Aft Port (+Y)\nRight -> Aft (-X), Up -> +Z"),
    (3, "ID 3 | Aft Starboard (-Y)\nRight -> Fore (+X), Up -> +Z"),
]


def _extract_8x8_tag_bits(tag_id: int) -> np.ndarray:
    """Return 8x8 binary array (0=black, 1=white) matching OpenCV DICT_APRILTAG_36h11."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    img = cv2.aruco.generateImageMarker(aruco_dict, tag_id, 80, borderBits=1)
    cells = img.reshape(8, 10, 8, 10).mean(axis=(1, 3))
    return (cells > 127.0).astype(np.uint8)


def generate_apriltag_a4_pdf(
    out_pdf: str | Path,
    black_size_mm: float = 76.0,
) -> Dict[str, object]:
    """Render 4 vector tag36h11 markers onto A4 PDF and return exact geometric metadata."""
    out_path = Path(out_pdf)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cell_mm = black_size_mm / 8.0
    total_mm = black_size_mm + 2.0 * cell_mm  # 1-cell white quiet border on each side

    fig = plt.figure(figsize=(A4_WIDTH_MM / MM_PER_INCH, A4_HEIGHT_MM / MM_PER_INCH))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, A4_WIDTH_MM)
    ax.set_ylim(0.0, A4_HEIGHT_MM)
    ax.set_aspect("equal")
    ax.axis("off")

    # Header & print instruction
    ax.text(
        A4_WIDTH_MM * 0.5,
        A4_HEIGHT_MM - 11.0,
        "REMUS AUV Waterproof AprilTag Collar (OpenCV DICT_APRILTAG_36h11, tag_source='opencv')",
        ha="center",
        va="top",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.text(
        A4_WIDTH_MM * 0.5,
        A4_HEIGHT_MM - 18.0,
        f"Print at 100% scale (NO fit-to-page!). Verify black outer square = {black_size_mm:.1f} +/- 0.2 mm & 50.0 mm ruler below with steel ruler.",
        ha="center",
        va="top",
        fontsize=8.2,
    )

    # 2x2 grid of 95 x 95 mm quads centered on A4
    gap_x = 10.0
    gap_y = 24.0
    x_starts = [
        0.5 * (A4_WIDTH_MM - 2.0 * total_mm - gap_x),
        0.5 * (A4_WIDTH_MM + gap_x),
    ]
    y_starts = [152.0, 152.0 - total_mm - gap_y]

    tag_boxes = []
    for idx, (tag_id, caption) in enumerate(TAG_LAYOUT):
        row = idx // 2
        col = idx % 2
        qx = x_starts[col]
        qy = y_starts[row]

        # Quiet white zone outline (light cut guide)
        ax.add_patch(
            Rectangle((qx, qy), total_mm, total_mm, facecolor="white", edgecolor="#94a3b8", linewidth=0.5, linestyle="--")
        )

        # Draw 8x8 vector cells inside [qx + cell_mm, qy + cell_mm]
        bits = _extract_8x8_tag_bits(tag_id)
        bx0 = qx + cell_mm
        by0 = qy + cell_mm
        for r in range(8):
            for c in range(8):
                if bits[r, c] == 0:
                    # Row 0 of image is top edge (+Y in PDF coordinates)
                    cx = bx0 + c * cell_mm
                    cy = by0 + (7 - r) * cell_mm
                    ax.add_patch(Rectangle((cx, cy), cell_mm, cell_mm, facecolor="black", edgecolor="none"))

        # Upward (+Z) orientation arrow outside quiet border
        ax.annotate(
            "",
            xy=(qx + total_mm - 4.0, qy + total_mm + 9.0),
            xytext=(qx + total_mm - 4.0, qy + total_mm + 1.5),
            arrowprops=dict(arrowstyle="->", lw=1.4, color="black"),
        )
        ax.text(qx + total_mm - 1.5, qy + total_mm + 5.0, "+Z", va="center", ha="left", fontsize=7.5, fontweight="bold")
        ax.text(qx + 1.0, qy + total_mm + 2.0, caption, va="bottom", ha="left", fontsize=7.2)

        tag_boxes.append(
            {
                "tag_id": tag_id,
                "black_bbox_mm": [bx0, by0, bx0 + black_size_mm, by0 + black_size_mm],
                "total_bbox_mm": [qx, qy, qx + total_mm, qy + total_mm],
            }
        )

    # 50.0 mm verification scale bar at bottom
    rx0, ry0 = 20.0, 14.0
    ax.add_patch(Rectangle((rx0, ry0), 50.0, 3.0, facecolor="black", edgecolor="black", linewidth=0.6))
    for tick in range(0, 51, 10):
        ax.plot([rx0 + tick, rx0 + tick], [ry0 + 3.0, ry0 + 5.5], color="black", lw=0.7)
        ax.text(rx0 + tick, ry0 + 6.2, f"{tick}", ha="center", va="bottom", fontsize=7.0)
    ax.text(rx0 + 54.0, ry0 + 1.5, "50.0 mm Reference Scale Bar (check with steel ruler)", va="center", ha="left", fontsize=8.0)

    fig.savefig(out_path, format="pdf")
    plt.close(fig)

    return {
        "pdf_path": str(out_path),
        "page_size_mm": [A4_WIDTH_MM, A4_HEIGHT_MM],
        "cell_mm": cell_mm,
        "black_outer_size_mm": black_size_mm,
        "total_quad_size_mm": total_mm,
        "tag_source": "opencv",
        "tags": tag_boxes,
    }


def main() -> None:
    proj = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Generate exact-scale A4 vector PDF for REMUS AprilTag collar.")
    parser.add_argument("--out", type=Path, default=proj / "outputs" / "make_apriltag_sheet" / "remus_apriltags_76mm_a4.pdf")
    parser.add_argument("--black_size_mm", type=float, default=76.0, help="Active black border square width (mm)")
    args = parser.parse_args()
    info = generate_apriltag_a4_pdf(args.out, black_size_mm=args.black_size_mm)
    print(
        f"[OK] Generated A4 vector PDF: {info['pdf_path']} "
        f"(black={info['black_outer_size_mm']:.1f} mm, total={info['total_quad_size_mm']:.1f} mm, cell={info['cell_mm']:.2f} mm)"
    )


if __name__ == "__main__":
    main()
