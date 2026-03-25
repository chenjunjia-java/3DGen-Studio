from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional


def _dig(cfg: Any, *keys: str, default: Any = None) -> Any:
    cur = cfg
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def load_resolved_ds3d_config(path: Path) -> dict[str, Any]:
    """Load DS3D UI yaml with OmegaConf interpolation resolved (same as training)."""
    if not path.is_file():
        return {}
    try:
        from omegaconf import OmegaConf

        cfg = OmegaConf.load(str(path))
        OmegaConf.resolve(cfg)
        resolved = OmegaConf.to_container(cfg, resolve=True)
        return resolved if isinstance(resolved, dict) else {}
    except Exception:
        return {}


@dataclass(frozen=True, slots=True)
class StagePanelDefaults:
    """Values shown in ParamsConfigPanel / passed as OmegaConf overrides."""

    guidance2d_scale: float
    guidance3d_scale: float
    min_step_percent: float
    max_step_percent: float
    resolution: int
    max_step: int


def stage_panel_defaults(
    stage: Literal["coarse", "refine"],
    config_path: Path,
) -> Optional[StagePanelDefaults]:
    """Extract UI defaults from ui_coarse.yaml or ui_refine.yaml."""
    cfg = load_resolved_ds3d_config(config_path)
    if not cfg:
        return None

    data = cfg.get("data") or {}
    h = int(data.get("height", 64))
    w = int(data.get("width", h))
    resolution = h if h == w else min(h, w)

    max_step = cfg.get("max_step")
    if max_step is None:
        trainer = cfg.get("trainer") or {}
        max_step = trainer.get("max_steps", 1000)
    max_step_i = int(max_step)

    sys = cfg.get("system") or {}

    if stage == "refine":
        g2 = float(_dig(sys, "guidance", "guidance_scale", default=1.0))
        min_p = float(_dig(sys, "guidance", "min_step_percent", default=0.2))
        max_p = float(_dig(sys, "guidance", "max_step_percent", default=0.6))
        g3 = float(_dig(sys, "guidance_3d", "guidance_scale", default=0.5))
    else:
        g3_raw = _dig(sys, "guidance_3d", "guidance_scale")
        g3 = float(g3_raw) if g3_raw is not None else 5.0
        min_p = float(_dig(sys, "guidance_3d", "min_step_percent", default=0.2))
        max_p = float(_dig(sys, "guidance_3d", "max_step_percent", default=0.6))
        g2_raw = _dig(sys, "guidance", "guidance_scale")
        g2 = float(g2_raw) if g2_raw is not None else 1.0

    return StagePanelDefaults(
        guidance2d_scale=g2,
        guidance3d_scale=g3,
        min_step_percent=min_p,
        max_step_percent=max_p,
        resolution=resolution,
        max_step=max_step_i,
    )
