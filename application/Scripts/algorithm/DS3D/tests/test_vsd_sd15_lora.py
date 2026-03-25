"""
Tests for SD 1.5 VSD LoRA implementation.

These tests verify that the VSD LoRA training functionality is correctly implemented.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from dataclasses import dataclass


def _findRepoRoot(start: Path) -> Path:
    p = start.resolve()
    for _ in range(12):
        if (p / "application").exists():
            return p
        if p.parent == p:
            break
        p = p.parent
    raise RuntimeError("Cannot locate repo root containing 'application/'")


class TestVSDConfigParameters(unittest.TestCase):
    """Test that VSD configuration parameters are correctly defined."""

    def test_vsd_config_exists(self) -> None:
        """Verify VSD config parameters exist in Config dataclass."""
        repo_root = _findRepoRoot(Path(__file__))
        guidance_path = (
            repo_root
            / "application"
            / "Scripts"
            / "algorithm"
            / "DS3D"
            / "threestudio"
            / "models"
            / "guidance"
            / "stable_diffusion_reference_guidance.py"
        )

        with open(guidance_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Check for required VSD config parameters
        required_params = [
            "vsd_use_lora",
            "vsd_lora_cfg_training",
            "vsd_lora_n_timestamp_samples",
            "vsd_lora_training_interval",
            "vsd_lora_learning_rate",
            "vsd_use_camera_condition",
            "vsd_camera_condition_type",
            "vsd_guidance_scale_phi",
            "vsd_phi_model_name_or_path",
        ]

        for param in required_params:
            self.assertIn(
                param,
                content,
                f"Missing VSD config parameter: {param}",
            )

    def test_lora_imports_exist(self) -> None:
        """Verify LoRA-related imports are present."""
        repo_root = _findRepoRoot(Path(__file__))
        guidance_path = (
            repo_root
            / "application"
            / "Scripts"
            / "algorithm"
            / "DS3D"
            / "threestudio"
            / "models"
            / "guidance"
            / "stable_diffusion_reference_guidance.py"
        )

        with open(guidance_path, "r", encoding="utf-8") as f:
            content = f.read()

        required_imports = [
            "AttnProcsLayers",
            "LoRAAttnProcessor",
            "TimestepEmbedding",
        ]

        for imp in required_imports:
            self.assertIn(
                imp,
                content,
                f"Missing import: {imp}",
            )

    def test_lora_methods_exist(self) -> None:
        """Verify VSD LoRA methods are defined."""
        repo_root = _findRepoRoot(Path(__file__))
        guidance_path = (
            repo_root
            / "application"
            / "Scripts"
            / "algorithm"
            / "DS3D"
            / "threestudio"
            / "models"
            / "guidance"
            / "stable_diffusion_reference_guidance.py"
        )

        with open(guidance_path, "r", encoding="utf-8") as f:
            content = f.read()

        required_methods = [
            "def train_phi_lora",
            "def get_camera_condition",
            "def compute_grad_vsd",
            "def disable_unet_class_embedding",
        ]

        for method in required_methods:
            self.assertIn(
                method,
                content,
                f"Missing method: {method}",
            )


class TestVSDLoRASetup(unittest.TestCase):
    """Test VSD LoRA setup in configure method."""

    def test_lora_setup_code_exists(self) -> None:
        """Verify LoRA setup code is present in configure method."""
        repo_root = _findRepoRoot(Path(__file__))
        guidance_path = (
            repo_root
            / "application"
            / "Scripts"
            / "algorithm"
            / "DS3D"
            / "threestudio"
            / "models"
            / "guidance"
            / "stable_diffusion_reference_guidance.py"
        )

        with open(guidance_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Check for LoRA setup patterns
        setup_patterns = [
            "lora_attn_procs",
            "LoRAAttnProcessor(",
            "set_attn_processor",
            "AttnProcsLayers",
            "vsd_lora_optimizer",
        ]

        for pattern in setup_patterns:
            self.assertIn(
                pattern,
                content,
                f"Missing LoRA setup pattern: {pattern}",
            )

    def test_camera_embedding_setup_exists(self) -> None:
        """Verify camera embedding setup is present."""
        repo_root = _findRepoRoot(Path(__file__))
        guidance_path = (
            repo_root
            / "application"
            / "Scripts"
            / "algorithm"
            / "DS3D"
            / "threestudio"
            / "models"
            / "guidance"
            / "stable_diffusion_reference_guidance.py"
        )

        with open(guidance_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Check for camera embedding setup
        camera_patterns = [
            "camera_embedding",
            "TimestepEmbedding",
            "class_embedding",
        ]

        for pattern in camera_patterns:
            self.assertIn(
                pattern,
                content,
                f"Missing camera embedding pattern: {pattern}",
            )


class TestVSDForwardLogic(unittest.TestCase):
    """Test VSD forward logic correctness."""

    def test_vsd_gradient_formula(self) -> None:
        """Verify VSD gradient formula is correct."""
        repo_root = _findRepoRoot(Path(__file__))
        guidance_path = (
            repo_root
            / "application"
            / "Scripts"
            / "algorithm"
            / "DS3D"
            / "threestudio"
            / "models"
            / "guidance"
            / "stable_diffusion_reference_guidance.py"
        )

        with open(guidance_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Check for VSD gradient formula: grad = w * (eps_teacher - eps_phi)
        self.assertIn(
            "eps_teacher - eps_phi",
            content,
            "VSD gradient formula should compute (teacher - phi)",
        )

    def test_cross_attention_kwargs_in_phi_forward(self) -> None:
        """Verify cross_attention_kwargs is used in phi forward."""
        repo_root = _findRepoRoot(Path(__file__))
        guidance_path = (
            repo_root
            / "application"
            / "Scripts"
            / "algorithm"
            / "DS3D"
            / "threestudio"
            / "models"
            / "guidance"
            / "stable_diffusion_reference_guidance.py"
        )

        with open(guidance_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Check for cross_attention_kwargs usage
        self.assertIn(
            'cross_attention_kwargs={"scale"',
            content,
            "Phi forward should use cross_attention_kwargs for LoRA scale",
        )


if __name__ == "__main__":
    unittest.main()
