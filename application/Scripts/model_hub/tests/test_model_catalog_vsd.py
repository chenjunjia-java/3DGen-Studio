from __future__ import annotations

import sys
import unittest
from pathlib import Path


def _findRepoRoot(start: Path) -> Path:
    p = start.resolve()
    for _ in range(12):
        if (p / "application").exists():
            return p
        if p.parent == p:
            break
        p = p.parent
    raise RuntimeError("Cannot locate repo root containing 'application/'")


class TestModelCatalogNoVsdEntries(unittest.TestCase):
    """VSD 复用 Zero123 模型，无需独立下载条目。

    VSD 的 teacher 和 phi 模型都从 ds3d_zero123 加载：
    - teacher: 直接使用 Zero123 权重
    - phi: 从 Zero123 初始化，通过 LoRA 在线训练
    """

    def test_catalog_has_no_vsd_entries(self) -> None:
        """验证 catalog 中不再有独立的 VSD 条目。"""
        repo_root = _findRepoRoot(Path(__file__))
        scripts_dir = repo_root / "application" / "Scripts"
        sys.path.insert(0, str(scripts_dir))

        from model_hub.models.model_catalog import ModelCatalog  # noqa: PLC0415

        catalog_path = (
            repo_root / "application" / "RawAssets" / "config" / "model_catalog.json"
        )
        items, err = ModelCatalog(catalog_path=catalog_path).load()
        self.assertIsNone(err, msg=f"Expected catalog to load without error, got: {err}")

        by_id = {x.id: x for x in items}
        # VSD 条目已移除，因为复用 Zero123
        self.assertNotIn("ds3d_vsd_base", by_id, "ds3d_vsd_base should be removed (VSD reuses Zero123)")
        self.assertNotIn("ds3d_vsd_phi", by_id, "ds3d_vsd_phi should be removed (VSD phi uses LoRA training)")

    def test_zero123_exists_for_vsd(self) -> None:
        """验证 Zero123 条目存在，VSD 会复用它。"""
        repo_root = _findRepoRoot(Path(__file__))
        scripts_dir = repo_root / "application" / "Scripts"
        sys.path.insert(0, str(scripts_dir))

        from model_hub.models.model_catalog import ModelCatalog  # noqa: PLC0415

        catalog_path = (
            repo_root / "application" / "RawAssets" / "config" / "model_catalog.json"
        )
        items, err = ModelCatalog(catalog_path=catalog_path).load()
        self.assertIsNone(err, msg=f"Expected catalog to load without error, got: {err}")

        by_id = {x.id: x for x in items}
        self.assertIn("ds3d_zero123", by_id, "ds3d_zero123 must exist for VSD to reuse")

        # 验证 Zero123 的 HF 配置完整
        zero123 = by_id["ds3d_zero123"]
        self.assertEqual(zero123.downloadType.lower(), "huggingface")
        self.assertTrue(zero123.hfRepoId)
        self.assertTrue(zero123.hfAllowPatterns)


class TestModelCatalogRegression(unittest.TestCase):
    """回归验证 — 确保移除 VSD 条目后现有模型加载正常。"""

    def test_existing_models_still_load(self) -> None:
        """验证原有模型条目（SDS/Zero123/BLIP/Depth）仍然可正常加载，字段完整。"""
        repo_root = _findRepoRoot(Path(__file__))
        scripts_dir = repo_root / "application" / "Scripts"
        sys.path.insert(0, str(scripts_dir))

        from model_hub.models.model_catalog import ModelCatalog  # noqa: PLC0415

        catalog_path = repo_root / "application" / "RawAssets" / "config" / "model_catalog.json"
        items, err = ModelCatalog(catalog_path=catalog_path).load()
        self.assertIsNone(err, msg=f"Expected catalog to load without error: {err}")

        by_id = {x.id: x for x in items}
        existing_ids = ["ds3d_sd15", "ds3d_zero123", "ds3d_blip", "ds3d_depth_anything_v2"]
        for model_id in existing_ids:
            self.assertIn(model_id, by_id, msg=f"{model_id} should still exist in catalog")
            mi = by_id[model_id]
            self.assertTrue(mi.downloadType, msg=f"{model_id}: downloadType must not be empty")
            # HF 模型需有 repo
            if mi.downloadType.lower() == "huggingface":
                self.assertTrue(mi.hfRepoId, msg=f"{model_id}: hfRepoId required for huggingface type")

    def test_model_count_after_vsd_removal(self) -> None:
        """验证移除 VSD 条目后，总模型数量符合预期（4个核心模型）。"""
        repo_root = _findRepoRoot(Path(__file__))
        scripts_dir = repo_root / "application" / "Scripts"
        sys.path.insert(0, str(scripts_dir))

        from model_hub.models.model_catalog import ModelCatalog  # noqa: PLC0415

        catalog_path = repo_root / "application" / "RawAssets" / "config" / "model_catalog.json"
        items, err = ModelCatalog(catalog_path=catalog_path).load()
        self.assertIsNone(err, msg=f"Expected catalog to load without error: {err}")

        # 4 个核心模型（sd15/zero123/blip/depth），VSD 复用 zero123
        self.assertEqual(len(items), 4, msg=f"Expected 4 models, got {len(items)}")

    def test_no_duplicate_ids(self) -> None:
        """验证无重复 id。"""
        repo_root = _findRepoRoot(Path(__file__))
        scripts_dir = repo_root / "application" / "Scripts"
        sys.path.insert(0, str(scripts_dir))

        from model_hub.models.model_catalog import ModelCatalog  # noqa: PLC0415

        catalog_path = repo_root / "application" / "RawAssets" / "config" / "model_catalog.json"
        items, err = ModelCatalog(catalog_path=catalog_path).load()
        self.assertIsNone(err, msg=f"Expected catalog to load without error: {err}")

        ids = [x.id for x in items]
        self.assertEqual(len(ids), len(set(ids)), msg="Duplicate model ids detected")


if __name__ == "__main__":
    unittest.main()
