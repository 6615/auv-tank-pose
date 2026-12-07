"""Unified vision + EKF fusion policy controller (`legacy` and `vision_first`, WP7.2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple, Union
import numpy as np
import yaml

from .hydro_ekf import RemusHydroParams, TorpedoHydroEKF


def load_ekf_config(path: Optional[Union[str, Path]]) -> Dict[str, Any]:
    """Load an EKF configuration YAML (process noise, P0_diag, measurement noise, hydro params)."""
    if path is None:
        return {}
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in EKF config {p}, got {type(raw).__name__}")
    return raw


def build_ekf_from_config(
    T_init: np.ndarray,
    motion_model: str = "hydro",
    init_speed_m_s: float = 0.30,
    ekf_cfg: Optional[Mapping[str, Any]] = None,
    max_coast_s: Optional[float] = None,
) -> TorpedoHydroEKF:
    """Construct a `TorpedoHydroEKF` from CLI options + optional YAML config."""
    cfg = dict(ekf_cfg or {})
    hydro_kw = cfg.get("hydro_params")
    params = RemusHydroParams(**hydro_kw) if isinstance(hydro_kw, Mapping) else None
    process_noise = cfg.get("process_noise")
    p0_diag = cfg.get("P0_diag")
    coast = max_coast_s if max_coast_s is not None else cfg.get("max_coast_s")
    return TorpedoHydroEKF(
        T_init,
        v_body_init=np.array([float(init_speed_m_s), 0.0, 0.0], dtype=np.float64),
        params=params,
        motion_model=motion_model,
        process_noise=process_noise,
        P0_diag=p0_diag,
        max_coast_s=coast,
    )


class PoseFusion:
    """
    Combines per-frame vision pose estimates with a `TorpedoHydroEKF` tracker.

    Policies:
      - `"legacy"`: Exact replication of the original A6 / closed-loop EKF branch
        (outputs filtered EKF pose on accepted dual/mono updates; None when rejected/uninitialized).
      - `"vision_first"`: Outputs raw dual-camera vision pose whenever accepted by the
        EKF Mahalanobis gate (preserving zero attitude lag from EKF dynamics), while keeping
        the EKF warm internally to bridge outliers, monocular frames, and short dropouts up to
        `max_coast_s`.
    """

    def __init__(
        self,
        ekf_factory: Callable[[np.ndarray], TorpedoHydroEKF],
        policy: str = "legacy",
        max_coast_s: Optional[float] = 1.0,
        pos_std_m: float = 0.011,
        rot_std_rad: Union[float, Sequence[float]] = (0.045, 0.022, 0.022),
        mahalanobis_gate: float = 6.5,
        mono_lateral_std_m: float = 0.030,
        mono_depth_std_m: float = 1.80,
        mono_rot_std_rad: Union[float, Sequence[float]] = (0.45, 0.12, 0.12),
        mono_gate: float = 5.5,
    ) -> None:
        if policy not in ("legacy", "vision_first"):
            raise ValueError(f"Unsupported fusion policy='{policy}'; expected 'legacy' or 'vision_first'.")
        self.ekf_factory = ekf_factory
        self.policy = policy
        self.max_coast_s = None if max_coast_s is None else float(max_coast_s)
        self.pos_std_m = float(pos_std_m)
        self.rot_std_rad = rot_std_rad
        self.mahalanobis_gate = float(mahalanobis_gate)
        self.mono_lateral_std_m = float(mono_lateral_std_m)
        self.mono_depth_std_m = float(mono_depth_std_m)
        self.mono_rot_std_rad = mono_rot_std_rad
        self.mono_gate = float(mono_gate)
        self.ekf: Optional[TorpedoHydroEKF] = None

    def prior_pose(self) -> Optional[np.ndarray]:
        return self.ekf.current_pose() if self.ekf is not None else None

    def _is_stale(self) -> bool:
        if self.ekf is None:
            return True
        if self.ekf.is_stale():
            return True
        if self.max_coast_s is not None and self.ekf.coast_time_s > self.max_coast_s:
            return True
        return False

    def step(
        self,
        dt: float,
        vision_result: Dict[str, object],
        tau_ctrl_body: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[np.ndarray], str]:
        """
        Process one frame and return `(T_out | None, source)` where `source` is one of:
        `"vision"`, `"ekf_update"`, `"ekf_predict"`, `"ekf_mono_update"`, or `"none"`.

        Expected `vision_result` keys:
          - `success`: bool
          - `num_active_views`: int (0, 1, or >=2)
          - `T_w_b`: 4x4 ndarray (when success=True)
          - `cam_pos_w`: (3,) ndarray (optional, for monocular ray update)
          - `obs_water_ray_dir_w`: (3,) ndarray (optional, for monocular ray update)
        """
        ok = bool(vision_result.get("success", False))
        n_views = int(vision_result.get("num_active_views", 0)) if ok else 0
        T_vis = vision_result.get("T_w_b") if ok else None

        if self.ekf is None:
            if n_views >= 2 and T_vis is not None:
                self.ekf = self.ekf_factory(np.asarray(T_vis, dtype=np.float64))
                return np.asarray(T_vis, dtype=np.float64), ("vision" if self.policy == "vision_first" else "ekf_update")
            return None, "none"

        self.ekf.predict(dt, tau_ctrl_body=tau_ctrl_body)

        if n_views >= 2 and T_vis is not None:
            T_upd, acc = self.ekf.update_pose(
                np.asarray(T_vis, dtype=np.float64),
                pos_std_m=self.pos_std_m,
                rot_std_rad=self.rot_std_rad,
                mahalanobis_gate=self.mahalanobis_gate,
            )
            if self.policy == "legacy":
                return (T_upd, "ekf_update") if acc else (None, "none")
            # vision_first: trust raw 2-cam vision when gate accepts; coast on EKF when outlier rejected!
            if acc:
                return np.asarray(T_vis, dtype=np.float64), "vision"
            if not self._is_stale():
                return self.ekf.current_pose(), "ekf_predict"
            return None, "none"

        if n_views == 1 and T_vis is not None and vision_result.get("cam_pos_w") is not None:
            T_upd, acc = self.ekf.update_monocular_ray_pose(
                np.asarray(T_vis, dtype=np.float64),
                cam_pos_w=np.asarray(vision_result["cam_pos_w"], dtype=np.float64),
                obs_water_ray_dir_w=(
                    None
                    if vision_result.get("obs_water_ray_dir_w") is None
                    else np.asarray(vision_result["obs_water_ray_dir_w"], dtype=np.float64)
                ),
                lateral_std_m=self.mono_lateral_std_m,
                depth_std_m=self.mono_depth_std_m,
                rot_std_rad=self.mono_rot_std_rad,
                mahalanobis_gate=self.mono_gate,
            )
            if self.policy == "legacy":
                return (T_upd, "ekf_mono_update") if acc else (None, "none")
            if acc:
                return T_upd, "ekf_mono_update"
            if not self._is_stale():
                return self.ekf.current_pose(), "ekf_predict"
            return None, "none"

        # No vision measurement on this frame
        if self.policy == "legacy":
            return None, "none"
        if not self._is_stale():
            return self.ekf.current_pose(), "ekf_predict"
        return None, "none"
