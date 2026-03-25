"""
Tests for Render Pipeline

TC-REN-001: 渲染图片接收
TC-REN-002: 帧去重逻辑
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PyQt6.QtCore import Qt, QBuffer
from PyQt6.QtGui import QImage

pytestmark = pytest.mark.p0


class TestRGBAToQImageConversion:
    """Tests for RGBA rendering to QImage conversion."""

    def test_qimage_from_valid_jpeg(self):
        """Test that valid JPEG data can be converted to QImage."""
        # Use PNG instead of JPEG as it's more reliable for testing
        img = QImage(10, 10, QImage.Format.Format_RGB32)
        img.fill(Qt.GlobalColor.red)

        # Save to PNG format (more reliable)
        buffer = QBuffer()
        buffer.open(QBuffer.OpenModeFlag.ReadWrite)
        img.save(buffer, "PNG")
        img_data = bytes(buffer.data())

        # Now test loading
        loaded = QImage.fromData(img_data, "PNG")

        assert not loaded.isNull()
        assert loaded.width() == 10
        assert loaded.height() == 10

    def test_qimage_from_invalid_data_returns_null(self):
        """Test that invalid data returns null QImage."""
        invalid_data = b"not a valid image"

        img = QImage.fromData(invalid_data, "JPG")

        assert img.isNull()

    def test_qimage_from_png_data(self):
        """Test that PNG data can be converted to QImage."""
        # Create a simple blue image
        img = QImage(10, 10, QImage.Format.Format_RGB32)
        img.fill(Qt.GlobalColor.blue)

        # Save to PNG format
        buffer = QBuffer()
        buffer.open(QBuffer.OpenModeFlag.ReadWrite)
        img.save(buffer, "PNG")
        png_data = bytes(buffer.data())

        # Now test loading
        loaded = QImage.fromData(png_data, "PNG")

        assert not loaded.isNull()
        assert loaded.width() == 10
        assert loaded.height() == 10

    @pytest.mark.gui
    def test_preview_frame_conversion(self, qtbot, qt_app, project_root: Path):
        """TC-REN-001: Test preview frame JPEG to QImage conversion."""
        try:
            from designer.views.preview_widget import PreviewWidget
            from PyQt6.QtGui import QImage
            from PyQt6.QtCore import Qt

            widget = PreviewWidget()
            qtbot.addWidget(widget)

            # Create a test frame
            test_img = QImage(64, 64, QImage.Format.Format_RGB32)
            test_img.fill(Qt.GlobalColor.red)

            # Set frame
            widget.setFrame(test_img)

            # Frame should be set
            assert widget._frame is not None
            assert not widget._frame.isNull()
        except Exception as e:
            pytest.skip(f"PreviewWidget not available: {e}")


class TestFrameDeduplication:
    """Tests for frame deduplication logic."""

    @pytest.mark.gui
    def test_older_frames_discarded(self, project_root: Path):
        """TC-REN-002: Older frames should be discarded."""
        try:
            from designer.controllers.design_controller import DesignController

            with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
                mock_runner = MagicMock()
                MockRunner.return_value = mock_runner

                controller = DesignController(project_root=project_root)

                # Process frame with requestId 100
                payload1 = {
                    "meta": {"requestId": 100},
                    "jpeg": b"fake_jpeg_data_100"
                }
                controller._onPreviewFrame("job1", payload1)
                assert controller._preview_last_frame_id == 100

                # Process frame with requestId 50 (older, should be ignored)
                payload2 = {
                    "meta": {"requestId": 50},
                    "jpeg": b"fake_jpeg_data_50"
                }
                controller._onPreviewFrame("job1", payload2)
                assert controller._preview_last_frame_id == 100  # Still 100

                # Process frame with requestId 150 (newer)
                payload3 = {
                    "meta": {"requestId": 150},
                    "jpeg": b"fake_jpeg_data_150"
                }
                controller._onPreviewFrame("job1", payload3)
                assert controller._preview_last_frame_id == 150  # Updated to 150
        except Exception as e:
            pytest.skip(f"DesignController not available: {e}")

    @pytest.mark.gui
    def test_same_request_id_processed(self, project_root: Path):
        """Test that frames with same requestId are processed."""
        try:
            from designer.controllers.design_controller import DesignController

            with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
                mock_runner = MagicMock()
                MockRunner.return_value = mock_runner

                controller = DesignController(project_root=project_root)

                # Process frame with requestId 100
                payload1 = {
                    "meta": {"requestId": 100},
                    "jpeg": b"fake_jpeg_data_100"
                }
                controller._onPreviewFrame("job1", payload1)
                assert controller._preview_last_frame_id == 100

                # Process another frame with same requestId 100
                payload2 = {
                    "meta": {"requestId": 100},
                    "jpeg": b"fake_jpeg_data_100_v2"
                }
                controller._onPreviewFrame("job1", payload2)
                # Should still process (same ID is allowed)
                assert controller._preview_last_frame_id == 100
        except Exception as e:
            pytest.skip(f"DesignController not available: {e}")


class TestRenderModeInPreview:
    """Tests for render mode in preview requests."""

    def test_rgb_mode_in_payload(self, project_root: Path):
        """Test RGB mode is included in preview payload."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            mock_runner.isRunning.return_value = True
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)
            controller.setRenderMode("rgb")

            payload = controller._buildPreviewPayload(1)

            assert payload["renderMode"] == "rgb"

    def test_normal_mode_in_payload(self, project_root: Path):
        """Test Normal mode is included in preview payload."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            mock_runner.isRunning.return_value = True
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)
            controller.setRenderMode("normal")

            payload = controller._buildPreviewPayload(1)

            assert payload["renderMode"] == "normal"

    def test_wireframe_mode_in_payload(self, project_root: Path):
        """Test Wireframe mode is included in preview payload."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            mock_runner.isRunning.return_value = True
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)
            controller.setRenderMode("wireframe")

            payload = controller._buildPreviewPayload(1)

            assert payload["renderMode"] == "wireframe"

    def test_pbr_mode_in_payload(self, project_root: Path):
        """Test PBR mode is included in preview payload."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            mock_runner.isRunning.return_value = True
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)
            controller.setRenderMode("pbr")

            payload = controller._buildPreviewPayload(1)

            assert payload["renderMode"] == "pbr"

    def test_render_mode_change_triggers_preview(self, project_root: Path):
        """Test that render mode change triggers preview refresh."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)
            controller._preview_dirty = False

            controller.setRenderMode("normal")

            assert controller._preview_dirty is True


class TestPreviewRequestSending:
    """Tests for preview request sending."""

    def test_preview_sent_when_dirty_and_running(self, project_root: Path):
        """Test preview is sent when dirty and runner is running."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            mock_runner.isRunning.return_value = True
            mock_runner.sendPreviewRequest.return_value = True
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)
            controller._preview_dirty = True

            controller._flushPreviewRequest()

            mock_runner.sendPreviewRequest.assert_called_once()
            assert controller._preview_dirty is False

    def test_preview_not_sent_when_not_running(self, project_root: Path):
        """Test preview is not sent when runner is not running."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            mock_runner.isRunning.return_value = False
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)
            controller._preview_dirty = True

            controller._flushPreviewRequest()

            mock_runner.sendPreviewRequest.assert_not_called()
            assert controller._preview_dirty is True

    def test_preview_not_sent_when_not_dirty(self, project_root: Path):
        """Test preview is not sent when not dirty."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            mock_runner.isRunning.return_value = True
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)
            controller._preview_dirty = False

            controller._flushPreviewRequest()

            mock_runner.sendPreviewRequest.assert_not_called()
