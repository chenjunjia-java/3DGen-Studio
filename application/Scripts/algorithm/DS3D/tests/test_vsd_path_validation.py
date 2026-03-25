"""Test validate_local_only_dependencies for VSD path validation.

验证 Story 3.3 Acceptance Criteria:
- AC1: guidance_type == "vsd" 且 vsd_phi_model_name_or_path 非空时触发校验
- AC2: 路径存在时通过；路径不存在时抛出 FileNotFoundError（含 key 与路径信息）
- AC3: 复用 Zero123 相同校验管线，不引入特例代码
- AC4: guidance_type != "vsd" 或未配置 vsd_phi_model_name_or_path 时零影响
- AC5: 自动化测试覆盖所有场景
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any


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
# Helpers to build mock cfg objects that mimic OmegaConf / dataclass objects
# ---------------------------------------------------------------------------


def _make_ns(**kwargs: Any) -> SimpleNamespace:
    """Create a nested namespace from flat or nested kwargs."""
    root = SimpleNamespace()
    for key, value in kwargs.items():
        parts = key.split(".")
        node = root
        for part in parts[:-1]:
            if not hasattr(node, part):
                setattr(node, part, SimpleNamespace())
            node = getattr(node, part)
        setattr(node, parts[-1], value)
    return root


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------


class TestValidateLocalOnlyDependencies(unittest.TestCase):
    """Verify VSD path validation integrates with the shared validation pipeline."""

    def _call_validate(self, cfg: Any) -> None:
        """Import and call validate_local_only_dependencies on the given cfg."""
        # Import locally to avoid side-effects at module load time.
        sys.path.insert(0, str(_find_repo_root(Path(__file__)) / "application" / "Scripts" / "algorithm" / "DS3D"))
        try:
            import run as ds3d_run
        except ModuleNotFoundError:
            self.skipTest("DS3D run.py not on path")
        algo = ds3d_run.DS3DAlgorithm(verbose=False, typecheck=False)
        algo.validate_local_only_dependencies(cfg)

    # -------------------------------------------------------------------------
    # AC4 — non-VSD mode has zero impact (no extra checks, no exceptions)
    # -------------------------------------------------------------------------

    def test_non_vsd_mode_no_exception(self) -> None:
        """SDS 模式下 validate_local_only_dependencies 不抛出任何异常（即使 phi path 未配置）。"""
        cfg = _make_ns(
            **{
                "system.prompt_processor.pretrained_model_name_or_path": "some/path",
                "system.guidance.pretrained_model_name_or_path": "another/path",
                "system.guidance_3d.pretrained_model_name_or_path": "third/path",
                "system.guidance_3d.guidance_type": "sds",
                "system.guidance_3d.vsd_phi_model_name_or_path": None,
            }
        )
        # Should not raise — SDS mode silently skips VSD path check
        self._call_validate(cfg)

    def test_non_vsd_mode_phi_null_no_exception(self) -> None:
        """guidance_type 为 SDS 且 vsd_phi_model_name_or_path 为 null 时不抛异常。"""
        cfg = _make_ns(
            **{
                "system.prompt_processor.pretrained_model_name_or_path": "sd/path",
                "system.guidance.pretrained_model_name_or_path": "sd/path",
                "system.guidance_3d.pretrained_model_name_or_path": "z123/path",
                "system.guidance_3d.guidance_type": "sds",
                "system.guidance_3d.vsd_phi_model_name_or_path": None,
            }
        )
        self._call_validate(cfg)

    # -------------------------------------------------------------------------
    # AC2 — path not found raises FileNotFoundError with useful info
    # -------------------------------------------------------------------------

    def test_vsd_phi_path_not_found_raises(self) -> None:
        """vsd_phi_model_name_or_path 指向不存在的路径时抛出 FileNotFoundError。"""
        cfg = _make_ns(
            **{
                "system.prompt_processor.pretrained_model_name_or_path": "sd/path",
                "system.guidance.pretrained_model_name_or_path": "sd/path",
                "system.guidance_3d.pretrained_model_name_or_path": "z123/path",
                "system.guidance_3d.guidance_type": "vsd",
                "system.guidance_3d.vsd_phi_model_name_or_path": "/nonexistent/model/path",
            }
        )
        with self.assertRaises(FileNotFoundError) as ctx:
            self._call_validate(cfg)
        exc_msg = str(ctx.exception)
        # 错误信息中包含配置 key 与具体路径（平台无关：检查 "nonexistent" 子串）
        self.assertIn("vsd_phi_guidance", exc_msg)
        self.assertIn("nonexistent", exc_msg)

    def test_vsd_phi_relative_path_not_found_raises(self) -> None:
        """基于相对路径的 vsd_phi_model_name_or_path 不存在时抛出 FileNotFoundError。"""
        cfg = _make_ns(
            **{
                "system.prompt_processor.pretrained_model_name_or_path": "sd/path",
                "system.guidance.pretrained_model_name_or_path": "sd/path",
                "system.guidance_3d.pretrained_model_name_or_path": "z123/path",
                "system.guidance_3d.guidance_type": "vsd",
                "system.guidance_3d.vsd_phi_model_name_or_path": "relative/model/path",
            }
        )
        with self.assertRaises(FileNotFoundError) as ctx:
            self._call_validate(cfg)
        exc_msg = str(ctx.exception)
        self.assertIn("vsd_phi_guidance", exc_msg)

    def test_vsd_phi_path_empty_string_skipped(self) -> None:
        """vsd_phi_model_name_or_path 为空字符串时不抛异常（视为未配置）。"""
        cfg = _make_ns(
            **{
                "system.prompt_processor.pretrained_model_name_or_path": "sd/path",
                "system.guidance.pretrained_model_name_or_path": "sd/path",
                "system.guidance_3d.pretrained_model_name_or_path": "z123/path",
                "system.guidance_3d.guidance_type": "vsd",
                "system.guidance_3d.vsd_phi_model_name_or_path": "",
            }
        )
        # Empty string is treated as not-configured → skip validation
        self._call_validate(cfg)

    def test_vsd_phi_path_null_skipped(self) -> None:
        """vsd_phi_model_name_or_path 为 None 时跳过校验（允许共享 base）。"""
        cfg = _make_ns(
            **{
                "system.prompt_processor.pretrained_model_name_or_path": "sd/path",
                "system.guidance.pretrained_model_name_or_path": "sd/path",
                "system.guidance_3d.pretrained_model_name_or_path": "z123/path",
                "system.guidance_3d.guidance_type": "vsd",
                "system.guidance_3d.vsd_phi_model_name_or_path": None,
            }
        )
        # null / None means share base → skip validation, no exception
        self._call_validate(cfg)

    # -------------------------------------------------------------------------
    # AC2 — HF repo ID format bypasses local path validation
    # -------------------------------------------------------------------------

    def test_vsd_phi_hf_repo_id_bypasses_local_check(self) -> None:
        """vsd_phi_model_name_or_path 符合 HF repo id 格式时不校验本地路径。"""
        cfg = _make_ns(
            **{
                "system.prompt_processor.pretrained_model_name_or_path": "sd/path",
                "system.guidance.pretrained_model_name_or_path": "sd/path",
                "system.guidance_3d.pretrained_model_name_or_path": "z123/path",
                "system.guidance_3d.guidance_type": "vsd",
                "system.guidance_3d.vsd_phi_model_name_or_path": "ashawkey/stable-diffusers",
            }
        )
        # HF repo id should not trigger local path existence check
        self._call_validate(cfg)

    def test_vsd_phi_hf_repo_id_with_org_bypasses(self) -> None:
        """org/name 格式的 HF repo id 不触发本地路径校验。"""
        cfg = _make_ns(
            **{
                "system.prompt_processor.pretrained_model_name_or_path": "sd/path",
                "system.guidance.pretrained_model_name_or_path": "sd/path",
                "system.guidance_3d.pretrained_model_name_or_path": "z123/path",
                "system.guidance_3d.guidance_type": "vsd",
                "system.guidance_3d.vsd_phi_model_name_or_path": "some-org/some-model-name",
            }
        )
        self._call_validate(cfg)

    def test_vsd_phi_path_with_backslash_not_treated_as_repo_id(self) -> None:
        """含反斜杠（Windows 路径）的 vsd_phi_model_name_or_path 视为本地路径。"""
        cfg = _make_ns(
            **{
                "system.prompt_processor.pretrained_model_name_or_path": "sd/path",
                "system.guidance.pretrained_model_name_or_path": "sd/path",
                "system.guidance_3d.pretrained_model_name_or_path": "z123/path",
                "system.guidance_3d.guidance_type": "vsd",
                "system.guidance_3d.vsd_phi_model_name_or_path": "C:\\nonexistent\\model\\path",
            }
        )
        with self.assertRaises(FileNotFoundError) as ctx:
            self._call_validate(cfg)
        self.assertIn("vsd_phi_guidance", str(ctx.exception))

    # -------------------------------------------------------------------------
    # AC3 — VSD uses the same validation pipeline as Zero123 (same helper,
    # same error format, same entry point)
    # -------------------------------------------------------------------------

    def test_vsd_and_zero123_use_same_error_format(self) -> None:
        """VSD 与 Zero123 的路径不存在错误信息格式一致（均包含 key= 与路径）。"""
        cfg_z123 = _make_ns(
            **{
                "system.prompt_processor.pretrained_model_name_or_path": "sd/path",
                "system.guidance.pretrained_model_name_or_path": "sd/path",
                "system.guidance_3d.pretrained_model_name_or_path": "/nonexistent/zero123/path",
                "system.guidance_3d.guidance_type": "sds",
            }
        )
        cfg_vsd = _make_ns(
            **{
                "system.prompt_processor.pretrained_model_name_or_path": "sd/path",
                "system.guidance.pretrained_model_name_or_path": "sd/path",
                "system.guidance_3d.pretrained_model_name_or_path": "z123/path",
                "system.guidance_3d.guidance_type": "vsd",
                "system.guidance_3d.vsd_phi_model_name_or_path": "/nonexistent/vsd/phi/path",
            }
        )
        with self.assertRaises(FileNotFoundError) as ctx_z123:
            self._call_validate(cfg_z123)
        with self.assertRaises(FileNotFoundError) as ctx_vsd:
            self._call_validate(cfg_vsd)

        # Both error messages contain "本地模型路径不存在" and the key name
        for msg in [str(ctx_z123.exception), str(ctx_vsd.exception)]:
            self.assertIn("本地模型路径不存在", msg)
            self.assertIn("=", msg)  # format: key=value

    def test_vsd_only_adds_one_extra_check(self) -> None:
        """guidance_type == "vsd" 时，checks 列表仅多一项 vsd_phi_guidance。"""
        # This is a code-structure test: verify vsd_phi_guidance name appears
        # in the error when phi path is missing (vsd_phi_guidance key in message).
        cfg = _make_ns(
            **{
                "system.prompt_processor.pretrained_model_name_or_path": "sd/path",
                "system.guidance.pretrained_model_name_or_path": "sd/path",
                "system.guidance_3d.pretrained_model_name_or_path": "z123/path",
                "system.guidance_3d.guidance_type": "vsd",
                "system.guidance_3d.vsd_phi_model_name_or_path": "/missing/vsd/phi",
            }
        )
        with self.assertRaises(FileNotFoundError) as ctx:
            self._call_validate(cfg)
        # The VSD-specific check key should appear in the error
        self.assertIn("vsd_phi_guidance", str(ctx.exception))

    # -------------------------------------------------------------------------
    # AC1 — validation trigger condition
    # -------------------------------------------------------------------------

    def test_guidance_type_case_insensitive(self) -> None:
        """guidance_type 大小写不敏感，VSD/vsd/Vsd 均触发校验。"""
        for gtype in ("vsd", "VSD", "Vsd", "  vsd  "):
            cfg = _make_ns(
                **{
                    "system.prompt_processor.pretrained_model_name_or_path": "sd/path",
                    "system.guidance.pretrained_model_name_or_path": "sd/path",
                    "system.guidance_3d.pretrained_model_name_or_path": "z123/path",
                    "system.guidance_3d.guidance_type": gtype,
                    "system.guidance_3d.vsd_phi_model_name_or_path": "/missing/path",
                }
            )
            with self.assertRaises(FileNotFoundError):
                self._call_validate(cfg)

    def test_guidance_type_not_vsd_skips_phi_check(self) -> None:
        """guidance_type 为非 vsd 值时，即使 vsd_phi_model_name_or_path 配置了也不会触发校验。"""
        cfg = _make_ns(
            **{
                "system.prompt_processor.pretrained_model_name_or_path": "sd/path",
                "system.guidance.pretrained_model_name_or_path": "sd/path",
                "system.guidance_3d.pretrained_model_name_or_path": "z123/path",
                "system.guidance_3d.guidance_type": "sds",
                "system.guidance_3d.vsd_phi_model_name_or_path": "/missing/vsd/phi",
            }
        )
        # SDS mode → VSD phi path should be silently ignored
        self._call_validate(cfg)


if __name__ == "__main__":
    unittest.main()
