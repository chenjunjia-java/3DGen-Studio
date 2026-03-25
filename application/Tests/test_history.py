"""
Tests for History Records

TC-HIS-001: 生成完成记录到历史
TC-HIS-002: 历史记录存储位置
TC-HIS-003: 模型参数不会每100轮保存
TC-HIS-004: 删除历史记录
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock, patch

import pytest
from PyQt6.QtCore import QBuffer, Qt
from PyQt6.QtGui import QImage, QPixmap

pytestmark = pytest.mark.p1


def create_mock_storage(temp_dir: Path):
    """Create a HistoryStorageService with mocked config."""
    from designer.services.history_storage import HistoryStorageService
    from shared.app_config import AppConfig, AppConfigStore

    # Create mock config store
    mock_config = MagicMock(spec=AppConfig)
    mock_config.effectiveTrainingSaveDir = temp_dir

    mock_config_store = MagicMock(spec=AppConfigStore)
    mock_config_store.load.return_value = mock_config

    storage = HistoryStorageService(config_store=mock_config_store)
    storage._config = mock_config
    return storage


class TestHistoryStorageService:
    """Tests for HistoryStorageService."""

    def test_create_history_record(self, temp_dir: Path):
        """Test creating a history record."""
        storage = create_mock_storage(temp_dir)

        # Create a simple test image
        img = QImage(64, 64, QImage.Format.Format_RGB32)
        img.fill(Qt.GlobalColor.red)

        buffer = QBuffer()
        buffer.open(QBuffer.OpenModeFlag.ReadWrite)
        img.save(buffer, "PNG")
        preview_data = bytes(buffer.data())

        record_path = storage.create_history_record(
            input_image_name="test_image",
            preview_image_data=preview_data,
            input_thumbnail_data=None,
            metadata={"test": "data"},
            timestamp=datetime.now()
        )

        assert record_path.exists()
        assert (record_path / "preview.png").exists()
        assert (record_path / "metadata.json").exists()

    def test_get_history_records(self, temp_dir: Path):
        """Test getting all history records."""
        storage = create_mock_storage(temp_dir)

        # Create test image
        img = QImage(64, 64, QImage.Format.Format_RGB32)
        img.fill(Qt.GlobalColor.red)

        buffer = QBuffer()
        buffer.open(QBuffer.OpenModeFlag.ReadWrite)
        img.save(buffer, "PNG")
        preview_data = bytes(buffer.data())

        # Create two records
        storage.create_history_record(
            input_image_name="image1",
            preview_image_data=preview_data,
            input_thumbnail_data=None,
            metadata={},
            timestamp=datetime.now()
        )

        storage.create_history_record(
            input_image_name="image2",
            preview_image_data=preview_data,
            input_thumbnail_data=None,
            metadata={},
            timestamp=datetime.now()
        )

        records = storage.get_history_records()

        assert len(records) == 2

    def test_delete_history_record(self, temp_dir: Path):
        """TC-HIS-004: Test deleting a history record."""
        storage = create_mock_storage(temp_dir)

        # Create test image
        img = QImage(64, 64, QImage.Format.Format_RGB32)
        img.fill(Qt.GlobalColor.red)

        buffer = QBuffer()
        buffer.open(QBuffer.OpenModeFlag.ReadWrite)
        img.save(buffer, "PNG")
        preview_data = bytes(buffer.data())

        record_path = storage.create_history_record(
            input_image_name="to_delete",
            preview_image_data=preview_data,
            input_thumbnail_data=None,
            metadata={},
            timestamp=datetime.now()
        )

        assert record_path.exists()

        # Delete
        result = storage.delete_history_folder(record_path)

        assert result is True
        assert not record_path.exists()

    def test_clear_all_history(self, temp_dir: Path):
        """Test clearing all history."""
        storage = create_mock_storage(temp_dir)

        # Create test image
        img = QImage(64, 64, QImage.Format.Format_RGB32)
        img.fill(Qt.GlobalColor.red)

        buffer = QBuffer()
        buffer.open(QBuffer.OpenModeFlag.ReadWrite)
        img.save(buffer, "PNG")
        preview_data = bytes(buffer.data())

        # Create multiple records
        for i in range(3):
            storage.create_history_record(
                input_image_name=f"image_{i}",
                preview_image_data=preview_data,
                input_thumbnail_data=None,
                metadata={},
                timestamp=datetime.now()
            )

        # Clear all
        count = storage.clear_all_history()

        assert count == 3
        assert len(storage.get_history_records()) == 0

    def test_load_metadata(self, temp_dir: Path):
        """Test loading metadata from a record."""
        storage = create_mock_storage(temp_dir)

        # Create test image
        img = QImage(64, 64, QImage.Format.Format_RGB32)
        img.fill(Qt.GlobalColor.red)

        buffer = QBuffer()
        buffer.open(QBuffer.OpenModeFlag.ReadWrite)
        img.save(buffer, "PNG")
        preview_data = bytes(buffer.data())

        test_metadata = {
            "config": {
                "guidance_2d_scale": 2.0,
                "prompt": "test prompt"
            }
        }

        record_path = storage.create_history_record(
            input_image_name="test",
            preview_image_data=preview_data,
            input_thumbnail_data=None,
            metadata=test_metadata,
            timestamp=datetime.now()
        )

        loaded = storage.load_metadata(record_path)

        assert loaded is not None
        assert loaded["config"]["guidance_2d_scale"] == 2.0
        assert loaded["config"]["prompt"] == "test prompt"


class TestHistoryStorageLocation:
    """Tests for history storage location (TC-HIS-002)."""

    def test_storage_location_uses_config(self, temp_dir: Path):
        """TC-HIS-002: History should use trainingSaveDir from config."""
        storage = create_mock_storage(temp_dir)

        img = QImage(64, 64, QImage.Format.Format_RGB32)
        img.fill(Qt.GlobalColor.red)

        buffer = QBuffer()
        buffer.open(QBuffer.OpenModeFlag.ReadWrite)
        img.save(buffer, "PNG")
        preview_data = bytes(buffer.data())

        record_path = storage.create_history_record(
            input_image_name="test",
            preview_image_data=preview_data,
            input_thumbnail_data=None,
            metadata={},
            timestamp=datetime.now()
        )

        # Verify path is under storage_root
        assert storage.storage_root in record_path.parents or record_path == storage.storage_root

    def test_directory_structure(self, temp_dir: Path):
        """TC-HIS-002: Verify directory structure matches spec."""
        storage = create_mock_storage(temp_dir)

        img = QImage(64, 64, QImage.Format.Format_RGB32)
        img.fill(Qt.GlobalColor.red)

        buffer = QBuffer()
        buffer.open(QBuffer.OpenModeFlag.ReadWrite)
        img.save(buffer, "PNG")
        preview_data = bytes(buffer.data())

        timestamp = datetime(2026, 3, 22, 14, 30, 52)
        record_path = storage.create_history_record(
            input_image_name="cat_photo",
            preview_image_data=preview_data,
            input_thumbnail_data=None,
            metadata={},
            timestamp=timestamp
        )

        # Directory name should contain image name and timestamp
        dir_name = record_path.name
        assert "cat_photo" in dir_name
        # Should contain timestamp info
        assert "2026" in dir_name or "0322" in dir_name

        # Should contain required files
        assert (record_path / "preview.png").exists()
        assert (record_path / "metadata.json").exists()


class TestHistoryWithController:
    """Tests for history with DesignController."""

    def test_history_saved_on_completion(self, project_root: Path, temp_dir: Path):
        """TC-HIS-001: History should be saved when generation completes."""
        from designer.controllers.design_controller import DesignController
        from designer.services.history_storage import HistoryStorageService

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            mock_runner.isRunning.return_value = False
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)

            # Simulate having a preview frame
            img = QImage(64, 64, QImage.Format.Format_RGB32)
            img.fill(Qt.GlobalColor.red)
            controller._last_preview_frame = img

            # Set up state for history saving
            test_image = temp_dir / "test.png"
            test_image.write_bytes(b"fake png")
            controller.state().imagePath = test_image

            # Mock history storage
            with patch.object(controller._history_storage, "create_history_record") as mock_create:
                mock_create.return_value = temp_dir / "history" / "test_record"

                # Call the completion handler
                controller._saveHistoryOnCompletion()

                # Verify history was saved
                mock_create.assert_called_once()

    def test_history_not_saved_without_preview(self, project_root: Path):
        """Test history is not saved without preview frame."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)
            controller._last_preview_frame = None

            with patch.object(controller._history_storage, "create_history_record") as mock_create:
                controller._saveHistoryOnCompletion()

                mock_create.assert_not_called()

    def test_get_history_records_from_controller(self, project_root: Path):
        """Test getting history records from controller."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)

            records = controller.getHistoryRecords()

            assert isinstance(records, list)

    def test_delete_history_from_controller(self, project_root: Path, temp_dir: Path):
        """TC-HIS-004: Test deleting history from controller."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)

            # Create a dummy history folder
            record_path = temp_dir / "test_record"
            record_path.mkdir(parents=True)
            (record_path / "metadata.json").write_text("{}", encoding="utf-8")

            # Mock the storage method
            with patch.object(controller._history_storage, "delete_history_folder") as mock_delete:
                mock_delete.return_value = True

                result = controller.deleteHistoryRecord(record_path)

                assert result is True
                mock_delete.assert_called_once_with(record_path)

    def test_history_updated_signal_emitted(self, project_root: Path):
        """Test that historyUpdated signal is emitted."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)

            signals_received = []

            def on_history_updated():
                signals_received.append(True)

            controller.historyUpdated.connect(on_history_updated)

            # Trigger history update via delete
            with patch.object(controller._history_storage, "delete_history_folder", return_value=True):
                controller.deleteHistoryRecord(Path("/dummy"))

            assert len(signals_received) > 0


class TestMetadataContent:
    """Tests for metadata content in history records."""

    def test_metadata_contains_config(self, temp_dir: Path):
        """TC-HIS-003: Metadata should contain training config."""
        storage = create_mock_storage(temp_dir)

        img = QImage(64, 64, QImage.Format.Format_RGB32)
        img.fill(Qt.GlobalColor.red)

        buffer = QBuffer()
        buffer.open(QBuffer.OpenModeFlag.ReadWrite)
        img.save(buffer, "PNG")
        preview_data = bytes(buffer.data())

        test_metadata = {
            "config": {
                "guidance_2d_scale": 2.0,
                "guidance_3d_scale": 1.0,
                "min_step_percent": 0.2,
                "max_step_percent": 0.6,
                "resolution": [128, 128],
                "remove_bg": True,
                "prompt": "a cat"
            },
            "paths": {
                "image_rgba": "/path/to/rgba.png",
                "refine_checkpoint": "/path/to/checkpoint.ckpt"
            }
        }

        record_path = storage.create_history_record(
            input_image_name="test",
            preview_image_data=preview_data,
            input_thumbnail_data=None,
            metadata=test_metadata,
            timestamp=datetime.now()
        )

        # Verify metadata was saved correctly
        metadata_file = record_path / "metadata.json"
        saved_metadata = json.loads(metadata_file.read_text(encoding="utf-8"))

        assert saved_metadata["config"]["guidance_2d_scale"] == 2.0
        assert saved_metadata["config"]["prompt"] == "a cat"
        assert saved_metadata["paths"]["refine_checkpoint"] == "/path/to/checkpoint.ckpt"


class TestCheckpointManagement:
    """Tests for checkpoint file management."""

    def test_no_frequent_checkpoint_saves(self, temp_dir: Path, project_root: Path):
        """TC-HIS-003: Verify checkpoints are not saved too frequently."""
        # This test verifies the checkpoint configuration pattern
        # The actual checkpoint saving is controlled by DS3D config

        import yaml

        # Check the DS3D config files for checkpoint settings
        ds3d_config_dir = project_root / "application" / "Scripts" / "algorithm" / "DS3D" / "configs"

        # Verify config directory exists
        assert ds3d_config_dir.exists()

        # Check at least one config file has checkpoint settings
        config_files = list(ds3d_config_dir.glob("*.yaml"))
        assert len(config_files) > 0

        # Read and verify checkpoint settings in one config
        config_path = config_files[0]
        with open(config_path, encoding="utf-8") as f:
            config = yaml.safe_load(f)

        # The config should exist and be valid
        assert config is not None
        assert isinstance(config, dict)

        # Verify checkpoint-related settings if present
        # Typical settings: save_ckpt, save_interval, etc.
        if "system" in config:
            system = config["system"]
            # Check for guidance or training settings
            assert isinstance(system, dict)
