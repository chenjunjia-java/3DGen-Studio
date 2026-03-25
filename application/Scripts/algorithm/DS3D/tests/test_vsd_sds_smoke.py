"""Smoke test for SDS forward path in stable_zero123_unified_guidance.

验证 Story 2.2 Acceptance Criteria:
- AC3: 非 VSD 模式下，SDS 路径返回 loss_sds，不引入回归
- AC4: loss 值数值合理，grad_norm 可计算

本测试通过 mock configure() 完全绕过模型加载，直接测试 forward() 代码路径。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch


def _find_repo_root(start: Path) -> Path:
    p = start.resolve()
    for _ in range(12):
        if (p / "application").exists():
            return p
        if p.parent == p:
            break
        p = p.parent
    raise RuntimeError("Cannot locate repo root containing 'application/'")


def _build_mock_cfg(guidance_type: str = "sds", **overrides) -> dict:
    cfg = {
        "guidance_type": guidance_type,
        "pretrained_model_name_or_path": "mock/path",
        "half_precision_weights": False,
        "vsd_phi_model_name_or_path": None,
        "vsd_guidance_scale_phi": 1.0,
        "vsd_use_lora": False,
        "weighting_strategy": "dreamfusion",
        "min_step_percent": 0.02,
        "max_step_percent": 0.98,
        "grad_clip": None,
        "guidance_scale": 5.0,
        "return_rgb_1step_orig": False,
        "n_rgb_multistep_orig_steps": 4,
        "cond_image_path": "",
        "cond_elevation_deg": 0.0,
        "cond_azimuth_deg": 0.0,
        "cond_camera_distance": 1.2,
        "vsd_lora_cfg_training": False,
        "vsd_lora_n_timestamp_samples": 1,
        "vsd_lora_training_interval": 1,
        "vsd_lora_learning_rate": 1e-4,
        "vsd_use_camera_condition": True,
        "vsd_camera_condition_type": "extrinsics",
        "sds_threshold_start": 2.0,
        "sds_threshold_end": 8.0,
    }
    cfg.update(overrides)
    return cfg


def _make_mock_unet_out(B=1, C=4, H=32, W=32, seed=0):
    torch.manual_seed(seed)
    return SimpleNamespace(sample=torch.randn(B, C, H, W) * 0.1)


def _build_mock_pipe(seed=0):
    pipe = MagicMock()
    pipe.scheduler.config = SimpleNamespace(
        num_train_timesteps=16, prediction_type="epsilon"
    )
    pipe.unet.return_value = _make_mock_unet_out(seed=seed)
    pipe.unet.config = SimpleNamespace(
        cross_attention_dim=16, block_out_channels=[128, 128]
    )
    pipe.vae.config = SimpleNamespace(scaling_factor=0.18215)
    fixed_latent = torch.randn(1, 4, 32, 32)
    pipe.vae.encode.return_value = MagicMock(
        latent_dist=MagicMock(
            mode=MagicMock(return_value=fixed_latent),
            sample=MagicMock(return_value=fixed_latent),
        )
    )
    pipe.image_encoder = MagicMock()
    pipe.clip_camera_projection = MagicMock()
    return pipe


class TestSDSSmoke(unittest.TestCase):
    """Smoke tests for SDS forward path (non-VSD mode)."""

    @classmethod
    def setUpClass(cls) -> None:
        repo_root = _find_repo_root(Path(__file__))
        ds3d_root = repo_root / "application" / "Scripts" / "algorithm" / "DS3D"
        if str(ds3d_root) not in sys.path:
            sys.path.insert(0, str(ds3d_root))

        from threestudio.models.guidance.stable_zero123_unified_guidance import (
            Zero123UnifiedGuidance,
        )
        cls._cls = Zero123UnifiedGuidance

    def _build_guidance(self, guidance_type: str = "sds", **overrides) -> Any:
        """Build a guidance instance and fully mock configure() to bypass model loading."""
        from omegaconf import OmegaConf

        cfg = _build_mock_cfg(guidance_type, **overrides)
        guidance = self._cls.__new__(self._cls)
        # Initialize nn.Module internal state properly
        torch.nn.Module.__init__(guidance)
        # OmegaConf.create makes dict support attribute access like .cond_elevation_deg
        guidance.cfg = OmegaConf.create(cfg)
        guidance.device = torch.device("cpu")
        guidance.weights_dtype = torch.float32

        # Set up all attributes that forward() needs
        guidance.num_train_timesteps = 16
        T = 16
        torch.manual_seed(0)
        guidance.alphas_cumprod = torch.rand(T)
        guidance.alphas = guidance.alphas_cumprod ** 0.5
        guidance.sigmas = (1 - guidance.alphas_cumprod) ** 0.5
        guidance.lambdas = guidance.sigmas / guidance.alphas

        guidance.min_step = 1
        guidance.max_step = 15

        guidance.clip_image_embeddings = torch.randn(1, 1, 512)
        torch.manual_seed(0)
        guidance.image_latents = torch.randn(1, 4, 32, 32)

        guidance._non_trainable_modules = SimpleNamespace(
            pipe=_build_mock_pipe(seed=0),
            pipe_phi=_build_mock_pipe(seed=1),
        )

        # Replace vae_encode, forward_unet, and scheduler.add_noise with pure mocks
        # on the instance to avoid dtype/device compatibility issues with MagicMock.
        _g = guidance  # capture in closure

        def mock_vae_encode(vae, imgs, mode=False):
            B = imgs.shape[0]
            torch.manual_seed(0)
            return torch.randn(B, 4, 32, 32)

        def mock_forward_unet(
            unet,
            latents,
            t,
            encoder_hidden_states,
            class_labels=None,
            cross_attention_kwargs=None,
            down_block_additional_residuals=None,
            mid_block_additional_residual=None,
            velocity_to_epsilon=False,
        ):
            B = latents.shape[0]
            t_val = int(t[0].cpu().item()) if hasattr(t[0], "cpu") else int(t[0])
            torch.manual_seed(t_val)
            out = torch.randn(B, 4, 32, 32) * 0.1
            return out

        def mock_add_noise(latents, noise, t):
            return latents + 0.05 * noise

        guidance.vae_encode = lambda *args, **kw: mock_vae_encode(*args, **kw)
        guidance.forward_unet = lambda *args, **kw: mock_forward_unet(*args, **kw)
        guidance.scheduler = SimpleNamespace(add_noise=mock_add_noise)

        # Mock get_image_camera_embeddings to return a real tensor instead of MagicMock
        def mock_get_image_camera_embeddings(elevation_deg, azimuth_deg, camera_distances):
            B = elevation_deg.shape[0]
            return torch.randn(B, 1, 512)

        guidance.get_image_camera_embeddings = mock_get_image_camera_embeddings

        return guidance

    def _sds_forward(self, guidance, **kwargs) -> dict:
        """Helper: run SDS forward with defaults."""
        defaults = {
            "rgb": torch.rand(1, 256, 256, 3),
            "elevation": torch.tensor([0.0]),
            "azimuth": torch.tensor([0.0]),
            "camera_distances": torch.tensor([1.0]),
        }
        defaults.update(kwargs)
        return guidance.forward(**defaults)

    # -------------------------------------------------------------------------
    # AC3: SDS path returns loss_sds, no VSD fields
    # -------------------------------------------------------------------------

    def test_sds_path_returns_loss_sds(self):
        """SDS 模式 forward() 返回 loss_sds 字段。"""
        guidance = self._build_guidance(guidance_type="sds")
        result = self._sds_forward(guidance)
        self.assertIn("loss_sds", result)
        self.assertNotIn("loss_vsd", result)
        self.assertIn("grad_norm", result)

    def test_sds_loss_value_is_finite(self):
        """SDS loss 值有限（非 NaN/Inf）。"""
        guidance = self._build_guidance(guidance_type="sds")
        result = self._sds_forward(guidance)
        self.assertTrue(torch.isfinite(result["loss_sds"]))
        self.assertGreaterEqual(float(result["loss_sds"].item()), 0.0)

    def test_sds_grad_norm_is_finite(self):
        """grad_norm 值有限且大于 0。"""
        guidance = self._build_guidance(guidance_type="sds")
        result = self._sds_forward(guidance)
        self.assertTrue(torch.isfinite(result["grad_norm"]))
        self.assertGreater(float(result["grad_norm"].item()), 0.0)

    def test_sds_grad_norm_reasonable_magnitude(self):
        """grad_norm 量级合理（不是极小值也不是爆炸值）。"""
        guidance = self._build_guidance(guidance_type="sds")
        result = self._sds_forward(guidance)
        grad_norm = float(result["grad_norm"].item())
        self.assertGreater(grad_norm, 1e-8)
        self.assertLess(grad_norm, 1e6)

    def test_sds_no_vsd_field_in_output(self):
        """SDS 路径不应产生 loss_vsd、loss_train_phi 等 VSD 特有字段。"""
        guidance = self._build_guidance(guidance_type="sds")
        result = self._sds_forward(guidance)
        for key in ["loss_vsd", "loss_train_phi"]:
            self.assertNotIn(key, result, f"SDS path should not produce '{key}'")

    def test_sds_different_batch_sizes(self):
        """SDS forward 对不同 batch size 均可正常返回。"""
        for B in [1, 2, 4]:
            guidance = self._build_guidance(guidance_type="sds")
            result = self._sds_forward(guidance, rgb=torch.rand(B, 256, 256, 3))
            self.assertIn("loss_sds", result)
            self.assertIn("grad_norm", result)
            self.assertTrue(torch.isfinite(result["loss_sds"]))

    def test_sds_uses_weighting_strategy(self):
        """SDS forward 支持不同 weighting_strategy。"""
        for strategy in ["dreamfusion", "uniform", "fantasia3d"]:
            guidance = self._build_guidance(
                guidance_type="sds", weighting_strategy=strategy
            )
            result = self._sds_forward(guidance)
            self.assertIn("loss_sds", result)
            self.assertTrue(torch.isfinite(result["loss_sds"]))

    def test_sds_guidance_scale_affects_grad(self):
        """不同 guidance_scale 产生不同的 grad_norm。"""
        guidance1 = self._build_guidance(guidance_type="sds", guidance_scale=1.0)
        guidance2 = self._build_guidance(guidance_type="sds", guidance_scale=10.0)
        rgb = torch.rand(1, 256, 256, 3)

        gn1 = float(self._sds_forward(guidance1, rgb=rgb.clone())["grad_norm"].item())
        gn2 = float(self._sds_forward(guidance2, rgb=rgb.clone())["grad_norm"].item())

        # Different guidance scales should produce different grad_norms
        self.assertNotAlmostEqual(gn1, gn2, places=4)

    def test_sds_azimuth_camera_distance_varied(self):
        """SDS forward 对不同相机角度/距离均正常返回。"""
        guidance = self._build_guidance(guidance_type="sds")
        result = self._sds_forward(
            guidance,
            elevation=torch.tensor([30.0]),
            azimuth=torch.tensor([90.0]),
            camera_distances=torch.tensor([2.0]),
        )
        self.assertIn("loss_sds", result)
        self.assertTrue(torch.isfinite(result["loss_sds"]))


if __name__ == "__main__":
    unittest.main()
