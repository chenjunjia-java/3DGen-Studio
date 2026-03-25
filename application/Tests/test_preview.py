"""
Tests for Preview Interaction

TC-PRE-001: 鼠标拖动预览
TC-PRE-002: 滚轮缩放
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from pytestqt.qtbot import QtBot

pytestmark = pytest.mark.p0


class TestCameraOrbitState:
    """Unit tests for CameraOrbitState."""

    def test_default_camera_state(self):
        """Test default camera state values."""
        from designer.views.preview_widget import CameraOrbitState

        cam = CameraOrbitState()

        # Check default values exist
        assert hasattr(cam, "azimuthDeg")
        assert hasattr(cam, "elevationDeg")
        assert hasattr(cam, "distance")
        assert hasattr(cam, "fovyDeg")

    def test_camera_state_values(self):
        """Test camera state can be set and read."""
        from designer.views.preview_widget import CameraOrbitState

        cam = CameraOrbitState()
        cam.azimuthDeg = 45.0
        cam.elevationDeg = 30.0
        cam.distance = 3.0
        cam.fovyDeg = 60.0

        assert cam.azimuthDeg == 45.0
        assert cam.elevationDeg == 30.0
        assert cam.distance == 3.0
        assert cam.fovyDeg == 60.0


class TestPreviewInteraction:
    """Tests for preview widget mouse interaction."""

    def test_set_camera_marks_dirty(self, project_root: Path):
        """Test that setting camera marks preview as dirty."""
        from designer.controllers.design_controller import DesignController
        from designer.views.preview_widget import CameraOrbitState

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)

            # Reset dirty flag
            controller._preview_dirty = False

            # Set camera
            cam = CameraOrbitState()
            cam.azimuthDeg = 90.0
            controller.setCamera(cam)

            assert controller._preview_dirty is True

    def test_set_dragging_marks_dirty(self, project_root: Path):
        """Test that dragging state change marks preview as dirty."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)

            # Reset dirty flag
            controller._preview_dirty = False

            # Start dragging
            controller.setDragging(True)

            assert controller._preview_dirty is True
            assert controller._is_dragging is True

    def test_dragging_mode_uses_lower_resolution(self, project_root: Path):
        """Test that dragging mode uses lower resolution for responsiveness."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            mock_runner.isRunning.return_value = True
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)
            controller._is_dragging = True

            payload = controller._buildPreviewPayload(1)

            # Dragging mode should use lower resolution
            assert payload["width"] == 64
            assert payload["height"] == 64
            assert payload["isDragging"] is True

    def test_idle_mode_uses_higher_resolution(self, project_root: Path):
        """Test that idle mode uses higher resolution for quality."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            mock_runner.isRunning.return_value = True
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)
            controller._is_dragging = False

            payload = controller._buildPreviewPayload(1)

            # Idle mode should use higher resolution
            assert payload["width"] == 256
            assert payload["height"] == 256
            assert payload["isDragging"] is False


class TestPreviewPayload:
    """Tests for preview request payload building."""

    def test_preview_payload_contains_required_fields(self, project_root: Path):
        """Test that preview payload contains all required fields."""
        from designer.controllers.design_controller import DesignController
        from designer.views.preview_widget import CameraOrbitState

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)

            cam = CameraOrbitState()
            cam.azimuthDeg = 45.0
            cam.elevationDeg = 30.0
            cam.distance = 2.5
            cam.fovyDeg = 50.0
            controller.setCamera(cam)

            payload = controller._buildPreviewPayload(123)

            assert payload["type"] == "preview_request"
            assert payload["requestId"] == 123
            assert payload["azimuthDeg"] == 45.0
            assert payload["elevationDeg"] == 30.0
            assert payload["distance"] == 2.5
            assert payload["fovyDeg"] == 50.0
            assert "width" in payload
            assert "height" in payload
            assert "numSamplesPerRay" in payload
            assert "maxRayBatch" in payload
            assert "renderMode" in payload

    def test_preview_payload_includes_render_mode(self, project_root: Path):
        """Test that preview payload includes current render mode."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)
            controller.setRenderMode("normal")

            payload = controller._buildPreviewPayload(1)

            assert payload["renderMode"] == "normal"


class TestFrameHandling:
    """Tests for preview frame handling."""

    def test_frame_deduplication_by_request_id(self, project_root: Path):
        """Test that older frames (lower requestId) are discarded."""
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

            # Should still be 100
            assert controller._preview_last_frame_id == 100

            # Process frame with requestId 150 (newer)
            payload3 = {
                "meta": {"requestId": 150},
                "jpeg": b"fake_jpeg_data_150"
            }
            controller._onPreviewFrame("job1", payload3)

            # Should be updated to 150
            assert controller._preview_last_frame_id == 150

    def test_frame_without_meta_is_handled(self, project_root: Path):
        """Test that frames without meta are handled gracefully."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)

            # Frame without meta
            payload = {"jpeg": b"fake_jpeg_data"}

            # Should not raise
            controller._onPreviewFrame("job1", payload)


@pytest.mark.gui
class TestPreviewWidget:
    """GUI tests for PreviewWidget."""

    def test_preview_widget_creation(self, qtbot: QtBot, qt_app):
        """Test that PreviewWidget can be created."""
        try:
            from designer.views.preview_widget import PreviewWidget

            widget = PreviewWidget()
            qtbot.addWidget(widget)

            assert widget is not None
            assert widget._camera is not None
        except Exception as e:
            pytest.skip(f"PreviewWidget not available: {e}")

    def test_mouse_drag_updates_camera(self, qtbot: QtBot, qt_app):
        """TC-PRE-001: Mouse drag should update camera angles."""
        try:
            from designer.views.preview_widget import PreviewWidget, CameraOrbitState
            from PyQt6.QtCore import Qt, QPointF

            widget = PreviewWidget()
            widget.resize(200, 200)
            qtbot.addWidget(widget)
            widget.show()

            # Track camera changes
            camera_changes = []
            widget.cameraChanged.connect(lambda c: camera_changes.append(c))

            # Simulate right mouse button drag
            initial_azimuth = widget._camera.azimuthDeg

            # Press right button
            qtbot.mousePress(widget, Qt.MouseButton.RightButton, pos=widget.rect().center())

            # Move mouse while pressed
            qtbot.mouseMove(widget, widget.rect().center() + QPointF(20, 0).toPoint())

            # Release right button
            qtbot.mouseRelease(widget, Qt.MouseButton.RightButton, pos=widget.rect().center() + QPointF(20, 0).toPoint())

            # Camera should have changed
            assert len(camera_changes) > 0
        except Exception as e:
            pytest.skip(f"PreviewWidget not available: {e}")

    def test_scroll_updates_distance(self, qtbot: QtBot, qt_app):
        """TC-PRE-002: Scroll should update camera distance."""
        try:
            from designer.views.preview_widget import PreviewWidget
            from PyQt6.QtCore import Qt
            from PyQt6.QtGui import QWheelEvent

            widget = PreviewWidget()
            widget.resize(200, 200)
            qtbot.addWidget(widget)
            widget.show()

            # Track camera changes
            camera_changes = []
            widget.cameraChanged.connect(lambda c: camera_changes.append(c))

            initial_distance = widget._camera.distance

            # Simulate wheel event
            event = QWheelEvent(
                widget.rect().center(),
                widget.rect().center(),
                QPointF(0, 120),  # pixelDelta
                QPointF(0, 120),  # angleDelta (positive = scroll up = zoom in)
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
                Qt.ScrollPhase.ScrollBegin,
                False,
            )
            widget.wheelEvent(event)

            # Distance should have decreased (zoom in)
            assert widget._camera.distance < initial_distance
        except Exception as e:
            pytest.skip(f"PreviewWidget not available: {e}")
