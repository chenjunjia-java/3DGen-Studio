"""Test VSD configuration loading and field validation.

验证 Story 3.2 的 Acceptance Criteria:
- AC1: VSD 示例配置包含所有关键字段
- AC3: 与现有 SDS 配置兼容，未显式启用 guidance_type: "vsd" 时不改变行为
- AC4: 配置可被 OmegaConf 正常解析
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

try:
    from omegaconf import DictConfig, OmegaConf
except ImportError:
    OmegaConf = None  # type: ignore[assignment, used-before-def]


def _find_repo_root(start: Path) -> Path:
    p = start.resolve()
    for _ in range(12):
        if (p / "application").exists():
            return p
        if p.parent == p:
            break
        p = p.parent
    raise RuntimeError("Cannot locate repo root containing 'application/'")


# ---------------------------------------------------------------------------
# VSD field schema — mirrors StableZero123UnifiedGuidance.Config
# and StableDiffusionReferenceGuidance.Config
# ---------------------------------------------------------------------------
VSD_2D_FIELDS = {
    "guidance_loss_type",  # "sds" | "vsd"
    "vsd_phi_model_name_or_path",  # str | null
    "vsd_guidance_scale_phi",  # float
}

VSD_3D_FIELDS = {
    "guidance_type",  # "sds" | "vsd"
    "vsd_phi_model_name_or_path",  # str | null
    "vsd_guidance_scale_phi",  # float
    "vsd_use_lora",  # bool
    "vsd_lora_cfg_training",  # bool
    "vsd_lora_n_timestamp_samples",  # int
    "vsd_lora_training_interval",  # int
    "vsd_lora_learning_rate",  # float
    "vsd_use_camera_condition",  # bool
    "vsd_camera_condition_type",  # str
}


class TestVSDConfigFields(unittest.TestCase):
    """Verify all VSD-related fields are present and well-typed in the configs."""

    @classmethod
    def setUpClass(cls) -> None:
        repo_root = _find_repo_root(Path(__file__))
        cls.configs_dir = (
            repo_root
            / "application"
            / "Scripts"
            / "algorithm"
            / "DS3D"
            / "configs"
        )
        if OmegaConf is None:
            raise unittest.SkipTest("OmegaConf not installed")

    def _load_config(self, filename: str) -> DictConfig:
        path = self.configs_dir / filename
        self.assertTrue(
            path.exists(), f"Config file not found: {path}"
        )
        return OmegaConf.load(path)

    def _get_nested(self, cfg: DictConfig, *keys: str) -> Any:
        """Safely navigate nested keys like 'system.guidance.guidance_loss_type'."""
        node = cfg
        for k in keys:
            self.assertIn(
                k, node, f"Key '{'.'.join(keys)}' not found in config"
            )
            node = node[k]
        return node

    # -------------------------------------------------------------------------
    # AC1: VSD 示例配置包含所有关键字段
    # -------------------------------------------------------------------------
    def test_vsd_example_config_exists(self) -> None:
        """VSD 示例配置文件存在于配置目录中。"""
        path = self.configs_dir / "dynamic123-refine-vsd-example.yaml"
        self.assertTrue(path.exists(), f"VSD example config not found: {path}")

    def test_vsd_example_2d_guidance_has_all_fields(self) -> None:
        """VSD 示例配置的 guidance (2D) 包含所有 VSD 关键字段。"""
        cfg = self._load_config("dynamic123-refine-vsd-example.yaml")
        guidance = cfg.system.guidance
        for field in VSD_2D_FIELDS:
            self.assertIn(
                field, guidance, f"VSD 2D field '{field}' missing in example config"
            )

    def test_vsd_example_3d_guidance_has_all_fields(self) -> None:
        """VSD 示例配置的 guidance_3d (3D) 包含所有 VSD 关键字段。"""
        cfg = self._load_config("dynamic123-refine-vsd-example.yaml")
        guidance_3d = cfg.system.guidance_3d
        for field in VSD_3D_FIELDS:
            self.assertIn(
                field, guidance_3d, f"VSD 3D field '{field}' missing in example config"
            )

    def test_vsd_example_uses_vsd_type(self) -> None:
        """VSD 示例配置将 guidance_type / guidance_loss_type 设为 "vsd"。"""
        cfg = self._load_config("dynamic123-refine-vsd-example.yaml")
        self.assertEqual(
            cfg.system.guidance.guidance_loss_type, "vsd",
            "VSD example should set guidance_loss_type: 'vsd'"
        )
        self.assertEqual(
            cfg.system.guidance_3d.guidance_type, "vsd",
            "VSD example should set guidance_3d.guidance_type: 'vsd'"
        )

    def test_vsd_example_phi_null_shares_base(self) -> None:
        """VSD 示例中 phi_model_name_or_path 为 null 表示与 teacher 共享 base。"""
        cfg = self._load_config("dynamic123-refine-vsd-example.yaml")
        self.assertIsNone(cfg.system.guidance.vsd_phi_model_name_or_path)
        self.assertIsNone(cfg.system.guidance_3d.vsd_phi_model_name_or_path)

    def test_vsd_example_lora_defaults(self) -> None:
        """VSD 示例中 LoRA 相关字段有合理的默认值。"""
        cfg = self._load_config("dynamic123-refine-vsd-example.yaml")
        g3d = cfg.system.guidance_3d
        self.assertTrue(g3d.vsd_use_lora, "vsd_use_lora should default to true")
        self.assertEqual(g3d.vsd_lora_n_timestamp_samples, 1)
        self.assertGreater(g3d.vsd_lora_learning_rate, 0)
        self.assertIn(
            g3d.vsd_camera_condition_type,
            {"extrinsics", "mvp", "spherical"},
        )

    # -------------------------------------------------------------------------
    # AC3: 与现有 SDS 配置兼容，不破坏旧流程
    # -------------------------------------------------------------------------
    def test_sds_config_guidance_loss_type_is_sds(self) -> None:
        """ui_refine.yaml 默认 guidance_loss_type 为 "sds"，保持向后兼容。"""
        cfg = self._load_config("ui_refine.yaml")
        self.assertEqual(
            cfg.system.guidance.guidance_loss_type, "sds",
            "SDS config should default to guidance_loss_type: 'sds'"
        )
        self.assertEqual(
            cfg.system.guidance_3d.guidance_type, "sds",
            "SDS config should default to guidance_3d.guidance_type: 'sds'"
        )

    def test_dynamic123_refine_sds_defaults(self) -> None:
        """dynamic123-refine.yaml 的 SDS 默认值（guidance_loss_type: sds）保持不变。"""
        cfg = self._load_config("dynamic123-refine.yaml")
        self.assertEqual(cfg.system.guidance.guidance_loss_type, "sds")
        self.assertEqual(cfg.system.guidance_3d.guidance_type, "sds")

    def test_sds_config_phi_field_is_null(self) -> None:
        """SDS 配置中 vsd_phi_model_name_or_path 为 null，不引入额外依赖。"""
        cfg = self._load_config("ui_refine.yaml")
        self.assertIsNone(cfg.system.guidance.vsd_phi_model_name_or_path)
        self.assertIsNone(cfg.system.guidance_3d.vsd_phi_model_name_or_path)

    # -------------------------------------------------------------------------
    # AC4: 配置可被 OmegaConf 正常加载与校验
    # -------------------------------------------------------------------------
    def test_vsd_example_loads_without_error(self) -> None:
        """VSD 示例配置可被 OmegaConf 正常加载，无解析错误。"""
        cfg = self._load_config("dynamic123-refine-vsd-example.yaml")
        self.assertIsInstance(cfg, DictConfig)

    def test_ui_refine_loads_without_error(self) -> None:
        """ui_refine.yaml（含新增 VSD 字段）可被 OmegaConf 正常加载。"""
        cfg = self._load_config("ui_refine.yaml")
        self.assertIsInstance(cfg, DictConfig)

    def test_dynamic123_refine_loads_without_error(self) -> None:
        """现有 dynamic123-refine.yaml 可正常加载（向后兼容验证）。"""
        cfg = self._load_config("dynamic123-refine.yaml")
        self.assertIsInstance(cfg, DictConfig)

    def test_vsd_example_interpolation_resolves(self) -> None:
        """VSD 示例中的 ${...} 插值可正常解析。"""
        cfg = self._load_config("dynamic123-refine-vsd-example.yaml")
        # 验证插值字段在加载后有具体值（非保留字面量）
        self.assertNotEqual(cfg.data.image_path, "${image_path}")
        self.assertNotEqual(cfg.trainer.max_steps, "${max_step}")

    def test_sds_phi_path_not_required_for_sds_mode(self) -> None:
        """SDS 模式下 vsd_phi_model_name_or_path 为 null 不应导致加载失败。"""
        cfg = self._load_config("ui_refine.yaml")
        # guidance_loss_type == "sds" → phi path should not be required
        self.assertEqual(cfg.system.guidance.guidance_loss_type, "sds")
        self.assertIsNone(cfg.system.guidance.vsd_phi_model_name_or_path)
        # 验证 NullConfig 不影响后续字段访问
        self.assertIsNotNone(cfg.system.guidance.pretrained_model_name_or_path)


class TestVSDConfigReadmeExists(unittest.TestCase):
    """Verify the VSD configuration documentation exists."""

    @classmethod
    def setUpClass(cls) -> None:
        repo_root = _find_repo_root(Path(__file__))
        cls.readme_path = (
            repo_root
            / "application"
            / "Scripts"
            / "algorithm"
            / "DS3D"
            / "configs"
            / "VSD_CONFIG_README.md"
        )

    def test_readme_exists(self) -> None:
        """VSD_CONFIG_README.md 存在于配置目录。"""
        self.assertTrue(
            self.readme_path.exists(),
            f"VSD README not found: {self.readme_path}",
        )

    def test_readme_contains_key_sections(self) -> None:
        """README 包含必要章节：字段速查表、迁移路径、与 Story 关系。"""
        content = self.readme_path.read_text(encoding="utf-8")
        self.assertIn("字段速查表", content)
        self.assertIn("从 SDS 迁移", content)
        self.assertIn("与其他 Story 的关系", content)
        self.assertIn("vsd_phi_model_name_or_path", content)
        self.assertIn("vsd_guidance_scale_phi", content)
        self.assertIn("vsd_use_lora", content)
        self.assertIn("vsd_camera_condition_type", content)


if __name__ == "__main__":
    unittest.main()
