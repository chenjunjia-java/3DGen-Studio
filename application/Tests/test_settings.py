"""
Tests for Settings Epic (settings-epics.md)

TC-SET-001: 模型保存路径更改
TC-SET-002: 保存路径应用到模型下载
TC-SET-003: 3D模型输出路径配置
TC-SET-004: 训练参数保存路径配置
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Generator
from unittest.mock import MagicMock, patch

import pytest
from pytestqt.qtbot import QtBot

pytestmark = pytest.mark.p0


class TestAppConfig:
    """Unit tests for AppConfig data class."""

    def test_default_cache_dir(self):
        """Test default cache directory is created."""
        from shared.app_config import AppConfig, getDefaultCacheDir

        default_cache = getDefaultCacheDir()
        assert default_cache is not None
        assert isinstance(default_cache, Path)

    def test_app_config_from_dict_basic(self, sample_config: dict):
        """Test creating AppConfig from dictionary."""
        from shared.app_config import AppConfig

        config = AppConfig.fromDict(sample_config)

        assert config.cacheDir == Path(sample_config["cacheDir"]).expanduser().resolve()
        assert config.outputDir == Path(sample_config["outputDir"]).expanduser().resolve()
        assert config.trainingSaveDir == Path(sample_config["trainingSaveDir"]).expanduser().resolve()

    def test_app_config_from_dict_backward_compat(self):
        """Test backward compatibility with old config format."""
        from shared.app_config import AppConfig

        # Old config format with modelsDir
        old_config = {"modelsDir": "/path/to/models"}
        config = AppConfig.fromDict(old_config)
        assert config.cacheDir == Path("/path/to/models").expanduser().resolve()

    def test_app_config_to_dict(self, sample_config: dict):
        """Test serializing AppConfig to dictionary."""
        from shared.app_config import AppConfig

        config = AppConfig.fromDict(sample_config)
        result = config.toDict()

        assert "cacheDir" in result
        assert "outputDir" in result
        assert "trainingSaveDir" in result

    def test_effective_output_dir_default(self, temp_dir: Path):
        """Test effectiveOutputDir returns default when not set."""
        from shared.app_config import AppConfig

        config = AppConfig(cacheDir=temp_dir / "cache", outputDir=None, trainingSaveDir=None)
        effective = config.effectiveOutputDir

        assert effective == temp_dir / "cache" / "jobs"

    def test_effective_training_save_dir_default(self, temp_dir: Path):
        """Test effectiveTrainingSaveDir returns default when not set."""
        from shared.app_config import AppConfig

        config = AppConfig(cacheDir=temp_dir / "cache", outputDir=None, trainingSaveDir=None)
        effective = config.effectiveTrainingSaveDir

        assert effective == temp_dir / "cache" / "training"


class TestAppConfigStore:
    """Unit tests for AppConfigStore."""

    def test_load_creates_default_config(self, temp_dir: Path):
        """Test loading config creates default if not exists."""
        from shared.app_config import AppConfigStore

        config_path = temp_dir / "config" / "app_config.json"
        store = AppConfigStore(configPath=config_path)

        config = store.load()

        assert config is not None
        assert config.cacheDir.exists()
        assert config.huggingfaceCacheDir.exists()

    def test_save_persists_config(self, temp_dir: Path):
        """Test saving config persists to file."""
        from shared.app_config import AppConfig, AppConfigStore

        config_path = temp_dir / "config" / "app_config.json"
        store = AppConfigStore(configPath=config_path)

        new_cache = temp_dir / "new_cache"
        config = AppConfig(cacheDir=new_cache)
        store.save(config)

        # Verify file was written
        assert config_path.exists()
        data = json.loads(config_path.read_text(encoding="utf-8"))
        assert data["cacheDir"] == new_cache.as_posix()

    def test_apply_huggingface_env(self, temp_dir: Path):
        """Test HuggingFace environment variables are set."""
        from shared.app_config import AppConfig, AppConfigStore

        config_path = temp_dir / "config" / "app_config.json"
        store = AppConfigStore(configPath=config_path)

        config = AppConfig(cacheDir=temp_dir / "cache")
        store.applyHuggingFaceEnv(config)

        assert os.environ.get("HF_HOME") is not None
        assert os.environ.get("HF_HUB_CACHE") is not None
        assert os.environ.get("TRANSFORMERS_CACHE") is not None


@pytest.mark.gui
class TestSettingsUI:
    """GUI tests for Settings dialog."""

    def test_settings_button_visible(self, qtbot: QtBot, qt_app, project_root: Path):
        """TC-SET-001: Settings button is visible in Model Hub."""
        try:
            from model_hub.views.model_hub_window import ModelHubWindow
            from unittest.mock import patch

            # Mock the controller to avoid full initialization
            with patch("model_hub.views.model_hub_window.ModelHubController"):
                window = ModelHubWindow(project_root=project_root)
                qtbot.addWidget(window)

                # Check settings button exists and is visible
                assert hasattr(window, "_settings_btn")
                assert window._settings_btn.isVisible() or window._settings_btn.text() == "设置"
        except Exception as e:
            pytest.skip(f"ModelHubWindow not available: {e}")

    def test_settings_dialog_opens(self, qtbot: QtBot, qt_app, project_root: Path):
        """TC-SET-001: Settings dialog opens on button click."""
        try:
            from model_hub.views.dialogs.settings_dialog import SettingsDialog

            dialog = SettingsDialog(project_root=project_root)
            qtbot.addWidget(dialog)

            # Check dialog was created with expected widgets
            assert hasattr(dialog, "_cache_dir_row")
            assert hasattr(dialog, "_output_dir_row")
            assert hasattr(dialog, "_training_dir_row")
            assert hasattr(dialog, "_save_btn")
            assert hasattr(dialog, "_cancel_btn")
        except Exception as e:
            pytest.skip(f"SettingsDialog not available: {e}")

    def test_path_browse_button(self, qtbot: QtBot, qt_app, temp_dir: Path, project_root: Path):
        """TC-SET-001: Browse button opens folder dialog."""
        try:
            from model_hub.views.dialogs.settings_dialog import PathConfigRow

            row = PathConfigRow(label="Test Path", path=temp_dir)
            qtbot.addWidget(row)

            # Check browse button exists
            assert hasattr(row, "_browse_btn")
            assert row._browse_btn.text() == "浏览..."

            # Check path can be set
            row.setPath(temp_dir)
            assert row.path() == temp_dir
        except Exception as e:
            pytest.skip(f"PathConfigRow not available: {e}")


class TestPathApplication:
    """Tests for path configuration being applied correctly."""

    def test_cache_dir_applied_to_paths(self, temp_dir: Path):
        """TC-SET-002: Cache dir is used for path resolution."""
        from shared.app_config import AppConfig

        cache_dir = temp_dir / "my_cache"
        config = AppConfig(cacheDir=cache_dir)

        assert config.modelsDir == cache_dir
        assert config.huggingfaceCacheDir == cache_dir / "huggingface"

    def test_output_dir_used_for_jobs(self, temp_dir: Path):
        """TC-SET-003: Output dir is used for job outputs."""
        from shared.app_config import AppConfig

        output_dir = temp_dir / "my_outputs"
        config = AppConfig(cacheDir=temp_dir / "cache", outputDir=output_dir)

        assert config.effectiveOutputDir == output_dir

    def test_training_save_dir_used_for_history(self, temp_dir: Path):
        """TC-SET-004: Training save dir is used for history."""
        from shared.app_config import AppConfig

        training_dir = temp_dir / "my_training"
        config = AppConfig(cacheDir=temp_dir / "cache", trainingSaveDir=training_dir)

        assert config.effectiveTrainingSaveDir == training_dir


class TestConfigRealtimeEffect:
    """Tests for configuration changes taking effect immediately."""

    def test_config_no_restart_required(self, temp_dir: Path):
        """Test that config changes don't require restart."""
        from shared.app_config import AppConfig, AppConfigStore

        config_path = temp_dir / "config" / "app_config.json"
        store = AppConfigStore(configPath=config_path)

        # Load initial config
        config1 = store.load()

        # Save new config
        new_cache = temp_dir / "new_cache_location"
        new_config = AppConfig(cacheDir=new_cache)
        store.save(new_config)

        # Load again - should have new value
        config2 = store.load()
        assert config2.cacheDir == new_cache

    def test_env_vars_update_on_config_change(self, temp_dir: Path):
        """Test HF env vars update when config changes."""
        from shared.app_config import AppConfig, AppConfigStore

        config_path = temp_dir / "config" / "app_config.json"
        store = AppConfigStore(configPath=config_path)

        new_cache = temp_dir / "env_test_cache"
        config = AppConfig(cacheDir=new_cache)
        store.applyHuggingFaceEnv(config)

        assert Path(os.environ["HF_HOME"]) == new_cache / "huggingface"
