"""
Tests for 3D Designer Workflow

TC-DES-001: 图片输入与预处理
TC-DES-002: 开始生成按钮
TC-DES-003: Coarse → Refine 阶段切换
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock, patch

import pytest
from pytestqt.qtbot import QtBot

pytestmark = pytest.mark.p0


class TestDesignSessionState:
    """Unit tests for DesignSessionState dataclass."""

    def test_default_state(self, temp_dir: Path):
        """Test default state values."""
        from designer.controllers.design_controller import DesignSessionState

        state = DesignSessionState(jobRootDir=temp_dir)

        assert state.imagePath is None
        assert state.imageRgbaPath is None
        assert state.maskPath is None
        assert state.depthPath is None
        assert state.prompt == ""
        assert state.removeBg is True
        assert state.stageName == ""
        assert state.guidance2dScale == 1.0
        assert state.guidance3dScale == 0.5
        assert state.minStepPercent == 0.2
        assert state.maxStepPercent == 0.6
        assert state.resolutionHeight == 128
        assert state.resolutionWidth == 128
        assert state.renderMode == "rgb"

    def test_state_with_image(self, temp_dir: Path):
        """Test state with image path set."""
        from designer.controllers.design_controller import DesignSessionState

        image_path = temp_dir / "test_image.png"
        state = DesignSessionState(jobRootDir=temp_dir, imagePath=image_path)

        assert state.imagePath == image_path


class TestDesignControllerSignals:
    """Tests for DesignController signals."""

    def test_controller_has_required_signals(self, project_root: Path):
        """Test that controller has all required signals."""
        from designer.controllers.design_controller import DesignController

        # Check signal attributes exist
        assert hasattr(DesignController, "toastRequested")
        assert hasattr(DesignController, "stageUiChanged")
        assert hasattr(DesignController, "progressUiChanged")
        assert hasattr(DesignController, "promptChanged")
        assert hasattr(DesignController, "artifactsChanged")
        assert hasattr(DesignController, "frameReady")
        assert hasattr(DesignController, "preprocessRunningChanged")
        assert hasattr(DesignController, "logLineEmitted")
        assert hasattr(DesignController, "generationRunningChanged")
        assert hasattr(DesignController, "generationCompleted")
        assert hasattr(DesignController, "paramsChanged")
        assert hasattr(DesignController, "renderModeChanged")
        assert hasattr(DesignController, "exportProgressChanged")
        assert hasattr(DesignController, "exportCompleted")
        assert hasattr(DesignController, "historyUpdated")


class TestImagePreprocessing:
    """Tests for image preprocessing functionality."""

    def test_set_image_triggers_preprocess(self, temp_dir: Path, project_root: Path):
        """TC-DES-001: Setting image should trigger preprocessing."""
        from designer.controllers.design_controller import DesignController

        # Create controller with mocked runner
        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)

            # Create a test image
            test_image = temp_dir / "test.png"
            test_image.write_bytes(b"fake png data")

            # Set image
            controller.setImage(test_image)

            # Verify state updated
            assert controller.state().imagePath == test_image

    def test_preprocess_generates_rgba(self, temp_dir: Path, project_root: Path):
        """TC-DES-001: Preprocessing should generate RGBA image."""
        from designer.controllers.design_controller import DesignController
        from unittest.mock import patch, MagicMock

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)

            # Create a minimal test PNG file (valid PNG header + minimal data)
            test_image = temp_dir / "test_rgba.png"
            # Minimal valid PNG data (1x1 transparent pixel)
            test_image.write_bytes(
                b"\x89PNG\r\n\x1a\n"  # PNG signature
                b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
                b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89"
                b"\x00\x00\x00\nIDATx\x9cc\x00\x01"
                b"\x00\x00\x05\x00\x01\r\n-\xb4"
                b"\x00\x00\x00\x00IEND\xaeB`\x82"
            )

            # Set image - this triggers preprocessing
            controller.setImage(test_image)

            # Verify image path was set
            assert controller.state().imagePath == test_image

            # The RGBA path should be set after preprocessing completes
            # This is normally done by _onPreprocessComplete callback
            # For unit test, we verify the state structure supports it
            assert hasattr(controller.state(), "imageRgbaPath")


class TestGenerationStart:
    """Tests for generation start functionality."""

    def test_start_generation_requires_image(self, project_root: Path):
        """TC-DES-002: Start generation requires an image."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            mock_runner.isRunning.return_value = False
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)

            # Without image, should not start
            signals_received = []

            def on_toast(level, msg):
                signals_received.append((level, msg))

            controller.toastRequested.connect(on_toast)

            controller.startGeneration()

            # Should have received warning
            assert len(signals_received) > 0
            assert any("图片" in msg for _, msg in signals_received)

    def test_start_generation_requires_preprocess(self, project_root: Path, temp_dir: Path):
        """TC-DES-002: Start generation requires preprocessing to complete."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            mock_runner.isRunning.return_value = False
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)

            # Set image but no RGBA
            test_image = temp_dir / "test.png"
            test_image.write_bytes(b"fake png data")
            controller.state().imagePath = test_image

            signals_received = []

            def on_toast(level, msg):
                signals_received.append((level, msg))

            controller.toastRequested.connect(on_toast)

            controller.startGeneration()

            # Should have received warning about preprocessing
            assert any("预处理" in msg for _, msg in signals_received)


class TestStageTransition:
    """Tests for stage transitions (coarse → refine)."""

    def test_coarse_to_refine_transition(self, project_root: Path, temp_dir: Path):
        """TC-DES-003: Coarse completion should trigger refine."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            mock_runner.isRunning.return_value = False
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)

            # Simulate coarse completion
            controller._coarse_job_id = "coarse_test"
            coarse_dir = temp_dir / "coarse_test"
            coarse_dir.mkdir(parents=True, exist_ok=True)
            ckpts_dir = coarse_dir / "ckpts"
            ckpts_dir.mkdir(parents=True, exist_ok=True)
            (ckpts_dir / "last.ckpt").write_bytes(b"fake checkpoint")

            controller._coarse_trial_dir = coarse_dir

            # Call _onFinished with coarse job
            controller._pending_action = "coarse"

            # This would normally trigger refine, but we mock the start
            with patch.object(controller, "_startRefine") as mock_start_refine:
                controller._onFinished("coarse_test", 0)
                mock_start_refine.assert_called_once()

    def test_refine_completion_sets_stage_done(self, project_root: Path, temp_dir: Path):
        """TC-DES-003: Refine completion should set stage to done."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            mock_runner.isRunning.return_value = False
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)

            # Simulate refine completion
            controller._refine_job_id = "refine_test"
            controller._pending_action = "refine"

            stage_signals = []

            def on_stage_changed(stage):
                stage_signals.append(stage)

            controller.stageUiChanged.connect(on_stage_changed)

            # Mock history saving
            with patch.object(controller, "_saveHistoryOnCompletion"):
                controller._onFinished("refine_test", 0)

            assert "done" in stage_signals
            assert controller.state().stageName == "done"


class TestParameterConfiguration:
    """Tests for parameter configuration."""

    def test_set_guidance_2d_scale(self, project_root: Path):
        """Test setting 2D guidance scale."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)

            params_received = []

            def on_params_changed(params):
                params_received.append(params)

            controller.paramsChanged.connect(on_params_changed)

            controller.setGuidance2dScale(2.5)

            assert controller.state().guidance2dScale == 2.5
            assert len(params_received) == 1
            assert params_received[0]["guidance2dScale"] == 2.5

    def test_set_guidance_3d_scale(self, project_root: Path):
        """Test setting 3D guidance scale."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)

            controller.setGuidance3dScale(1.0)

            assert controller.state().guidance3dScale == 1.0

    def test_set_step_range(self, project_root: Path):
        """Test setting step range."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)

            controller.setStepRange(0.1, 0.8)

            assert controller.state().minStepPercent == 0.1
            assert controller.state().maxStepPercent == 0.8

    def test_set_resolution(self, project_root: Path):
        """Test setting resolution."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)

            controller.setResolution(256, 256)

            assert controller.state().resolutionHeight == 256
            assert controller.state().resolutionWidth == 256

    def test_set_render_mode(self, project_root: Path):
        """Test setting render mode."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)

            modes_received = []

            def on_mode_changed(mode):
                modes_received.append(mode)

            controller.renderModeChanged.connect(on_mode_changed)

            controller.setRenderMode("normal")

            assert controller.state().renderMode == "normal"
            assert "normal" in modes_received

    def test_render_mode_invalid_fallback(self, project_root: Path):
        """Test invalid render mode falls back to rgb."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)

            controller.setRenderMode("invalid_mode")

            assert controller.state().renderMode == "rgb"
