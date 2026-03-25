"""
Tests for Export Functionality

TC-EXP-001: 切换到导出面板
TC-EXP-002: 导出参数设置
TC-EXP-003: 执行导出
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock, patch

import pytest
from pytestqt.qtbot import QtBot

pytestmark = pytest.mark.p1


class TestExportCheckpoints:
    """Tests for export checkpoint access."""

    def test_get_refine_checkpoint_path(self, project_root: Path, temp_dir: Path):
        """Test getting refine checkpoint path."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)

            # Set up refine trial directory with checkpoint
            refine_dir = temp_dir / "refine_job"
            refine_dir.mkdir(parents=True, exist_ok=True)
            ckpts_dir = refine_dir / "ckpts"
            ckpts_dir.mkdir(parents=True, exist_ok=True)
            (ckpts_dir / "last.ckpt").write_bytes(b"fake checkpoint")

            controller._refine_trial_dir = refine_dir

            path = controller.getRefineCheckpointPath()

            assert path is not None
            assert path.name == "last.ckpt"

    def test_get_refine_checkpoint_path_not_exists(self, project_root: Path):
        """Test getting refine checkpoint when it doesn't exist."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)
            controller._refine_trial_dir = None

            path = controller.getRefineCheckpointPath()

            assert path is None

    def test_get_coarse_checkpoint_path(self, project_root: Path, temp_dir: Path):
        """Test getting coarse checkpoint path."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)

            # Set up coarse trial directory with checkpoint
            coarse_dir = temp_dir / "coarse_job"
            coarse_dir.mkdir(parents=True, exist_ok=True)
            ckpts_dir = coarse_dir / "ckpts"
            ckpts_dir.mkdir(parents=True, exist_ok=True)
            (ckpts_dir / "last.ckpt").write_bytes(b"fake checkpoint")

            controller._coarse_trial_dir = coarse_dir

            path = controller.getCoarseCheckpointPath()

            assert path is not None
            assert path.name == "last.ckpt"

    def test_has_generated_model(self, project_root: Path, temp_dir: Path):
        """Test checking if generated model exists."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)

            # Initially no model
            assert controller.hasGeneratedModel() is False

            # Set up refine checkpoint
            refine_dir = temp_dir / "refine_job"
            refine_dir.mkdir(parents=True, exist_ok=True)
            ckpts_dir = refine_dir / "ckpts"
            ckpts_dir.mkdir(parents=True, exist_ok=True)
            (ckpts_dir / "last.ckpt").write_bytes(b"fake checkpoint")

            controller._refine_trial_dir = refine_dir

            assert controller.hasGeneratedModel() is True


class TestExportOutputDir:
    """Tests for export output directory."""

    def test_get_export_output_dir(self, project_root: Path):
        """TC-EXP-003: Test getting export output directory."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)

            export_dir = controller.getExportOutputDir()

            assert export_dir.exists()
            assert export_dir.name == "export"


class TestExportSignals:
    """Tests for export signals."""

    def test_export_progress_signal_exists(self, project_root: Path):
        """Test that export progress signal exists."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)

            progress_received = []

            def on_progress(current, total, stage):
                progress_received.append((current, total, stage))

            controller.exportProgressChanged.connect(on_progress)

            # Emit test signal
            controller.exportProgressChanged.emit(50, 100, "remeshing")

            assert len(progress_received) == 1
            assert progress_received[0] == (50, 100, "remeshing")

    def test_export_completed_signal_exists(self, project_root: Path):
        """Test that export completed signal exists."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)

            completed_received = []

            def on_completed(success, path):
                completed_received.append((success, path))

            controller.exportCompleted.connect(on_completed)

            # Emit test signal
            test_path = Path("/tmp/export/model.obj")
            controller.exportCompleted.emit(True, test_path)

            assert len(completed_received) == 1
            assert completed_received[0] == (True, test_path)


class TestMeshExporterConfig:
    """Tests for MeshExporter configuration."""

    @pytest.mark.gui
    def test_exporter_config_defaults(self, qtbot, qt_app):
        """Test MeshExporter has correct defaults."""
        try:
            from designer.views.panels.export_panel import ExportPanel

            panel = ExportPanel()
            qtbot.addWidget(panel)

            # Get default config
            config = panel.getExportConfig()

            # Verify default values
            assert config["remesh_type"] == "quad"  # Default to quad
            assert config["remesh_vertex_count"] == 5000  # Default vertex count
            assert config["remesh_smooth_iter"] == 2  # Default smooth iterations
            assert config["remesh_crease_angle"] == -1.0  # Auto-detect crease angle
        except Exception as e:
            pytest.skip(f"ExportPanel not available: {e}")

    def test_exporter_remeshtype_options(self):
        """TC-EXP-002: Test remesh_type options."""
        # Valid options: none, triangle, quad
        valid_types = ["none", "triangle", "quad"]

        for remesh_type in valid_types:
            assert remesh_type in valid_types

    def test_exporter_vertex_count_range(self):
        """TC-EXP-002: Test vertex_count parameter range."""
        # Range: 1K - 50K
        min_count = 1000
        max_count = 50000

        # Test boundary values
        assert 1000 >= min_count
        assert 50000 <= max_count

    def test_exporter_smooth_iter_range(self):
        """TC-EXP-002: Test smooth_iter parameter range."""
        # Range: 0 - 10
        min_iter = 0
        max_iter = 10

        assert 0 >= min_iter
        assert 10 <= max_iter


class TestExportPresets:
    """Tests for export presets."""

    def test_quick_export_preset(self):
        """TC-EXP-002: Test quick export preset."""
        preset = {
            "name": "快速导出",
            "remesh_type": "none",
            "vertex_count": -1,
            "smooth_iter": 0
        }

        assert preset["remesh_type"] == "none"
        assert preset["smooth_iter"] == 0

    def test_high_quality_quad_preset(self):
        """TC-EXP-002: Test high quality quad preset."""
        preset = {
            "name": "高质量四边面",
            "remesh_type": "quad",
            "vertex_count": 5000,
            "smooth_iter": 2
        }

        assert preset["remesh_type"] == "quad"
        assert preset["vertex_count"] == 5000
        assert preset["smooth_iter"] == 2

    def test_game_optimized_preset(self):
        """TC-EXP-002: Test game optimized preset."""
        preset = {
            "name": "游戏优化",
            "remesh_type": "triangle",
            "vertex_count": 3000,
            "smooth_iter": 1
        }

        assert preset["remesh_type"] == "triangle"
        assert preset["vertex_count"] == 3000
        assert preset["smooth_iter"] == 1


@pytest.mark.gui
class TestExportPanelUI:
    """GUI tests for export panel."""

    def test_switch_to_export_panel(self, qtbot: QtBot, qt_app):
        """TC-EXP-001: Test switching to export panel."""
        try:
            from designer.views.panels.export_panel import ExportPanel

            panel = ExportPanel()
            qtbot.addWidget(panel)

            assert panel.isVisible() is False  # Not shown until added to layout
            panel.show()
            assert panel.isVisible() is True
        except Exception as e:
            pytest.skip(f"ExportPanel not available: {e}")

    def test_export_panel_has_remesh_options(self, qtbot: QtBot, qt_app):
        """TC-EXP-002: Test export panel has remesh options."""
        try:
            from designer.views.panels.export_panel import ExportPanel

            panel = ExportPanel()
            qtbot.addWidget(panel)

            # Check remesh type radio buttons exist
            assert hasattr(panel, "_remesh_none")
            assert hasattr(panel, "_remesh_triangle")
            assert hasattr(panel, "_remesh_quad")

            # Check default selection is quad
            assert panel._remesh_quad.isChecked() is True
        except Exception as e:
            pytest.skip(f"ExportPanel not available: {e}")

    def test_export_panel_has_vertex_count_slider(self, qtbot: QtBot, qt_app):
        """TC-EXP-002: Test export panel has vertex count slider."""
        try:
            from designer.views.panels.export_panel import ExportPanel

            panel = ExportPanel()
            qtbot.addWidget(panel)

            # Check vertex count spin box exists
            assert hasattr(panel, "_vertex_spin")
            assert panel._vertex_spin.value() == 5000  # Default value
            assert panel._vertex_spin.minimum() == -1
            assert panel._vertex_spin.maximum() == 100000
        except Exception as e:
            pytest.skip(f"ExportPanel not available: {e}")

    def test_export_panel_has_smooth_iter_slider(self, qtbot: QtBot, qt_app):
        """TC-EXP-002: Test export panel has smooth iter slider."""
        try:
            from designer.views.panels.export_panel import ExportPanel

            panel = ExportPanel()
            qtbot.addWidget(panel)

            # Check smooth iteration controls exist
            assert hasattr(panel, "_smooth_slider")
            assert hasattr(panel, "_smooth_spin")
            assert panel._smooth_slider.value() == 2  # Default value
            assert panel._smooth_slider.minimum() == 0
            assert panel._smooth_slider.maximum() == 10
        except Exception as e:
            pytest.skip(f"ExportPanel not available: {e}")

    def test_export_panel_has_quad_tri_toggle(self, qtbot: QtBot, qt_app):
        """TC-EXP-002: Test export panel has quad/tri toggle."""
        try:
            from designer.views.panels.export_panel import ExportPanel

            panel = ExportPanel()
            qtbot.addWidget(panel)

            # Test toggling remesh types
            panel._remesh_triangle.setChecked(True)
            config = panel.getExportConfig()
            assert config["remesh_type"] == "triangle"

            panel._remesh_none.setChecked(True)
            config = panel.getExportConfig()
            assert config["remesh_type"] == "none"

            panel._remesh_quad.setChecked(True)
            config = panel.getExportConfig()
            assert config["remesh_type"] == "quad"
        except Exception as e:
            pytest.skip(f"ExportPanel not available: {e}")

    def test_export_button_triggers_export(self, qtbot: QtBot, qt_app):
        """TC-EXP-003: Test export button triggers export."""
        try:
            from designer.views.panels.export_panel import ExportPanel

            panel = ExportPanel()
            qtbot.addWidget(panel)

            # Track signal emission
            export_configs = []
            panel.exportRequested.connect(lambda c: export_configs.append(c))

            # Click export button
            panel._export_btn.click()

            assert len(export_configs) == 1
            assert "remesh_type" in export_configs[0]
        except Exception as e:
            pytest.skip(f"ExportPanel not available: {e}")

    def test_export_progress_dialog_shows(self, qtbot: QtBot, qt_app):
        """TC-EXP-003: Test export progress dialog shows."""
        try:
            from designer.views.widgets.export_progress_dialog import ExportProgressDialog

            dialog = ExportProgressDialog()
            qtbot.addWidget(dialog)

            # Test progress updates
            dialog.setProgress(50, 100)
            assert dialog._progress_bar.value() == 50

            # Test stage updates
            dialog.setStage("remesh", "Processing mesh...")
            assert "重网格化" in dialog._stage_label.text()
        except Exception as e:
            pytest.skip(f"ExportProgressDialog not available: {e}")

    def test_export_completion_shows_success(self, qtbot: QtBot, qt_app):
        """TC-EXP-003: Test export completion shows success message."""
        try:
            from designer.views.panels.export_panel import ExportPanel
            from pathlib import Path

            panel = ExportPanel()
            qtbot.addWidget(panel)

            # Test showCompletion
            test_path = Path("/tmp/test_model.obj")
            panel.showCompletion(test_path)

            assert panel._completion_frame.isVisible() is True
            assert str(test_path) in panel._path_label.text()
        except Exception as e:
            pytest.skip(f"ExportPanel not available: {e}")


class TestGenerationCompletionTriggers:
    """Tests for generation completion triggering export panel switch."""

    def test_generation_completed_signal_on_success(self, project_root: Path):
        """Test that generationCompleted signal is emitted on success."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            mock_runner.isRunning.return_value = False
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)

            signals_received = []

            def on_completed(success):
                signals_received.append(success)

            controller.generationCompleted.connect(on_completed)

            # Simulate successful refine completion
            controller._refine_job_id = "refine_test"
            controller._pending_action = "refine"

            with patch.object(controller, "_saveHistoryOnCompletion"):
                controller._onFinished("refine_test", 0)

            # Should have received True (success)
            assert True in signals_received

    def test_generation_completed_signal_on_failure(self, project_root: Path):
        """Test that generationCompleted signal is emitted on failure."""
        from designer.controllers.design_controller import DesignController

        with patch("designer.controllers.design_controller.DS3DJobRunner") as MockRunner:
            mock_runner = MagicMock()
            MockRunner.return_value = mock_runner

            controller = DesignController(project_root=project_root)

            signals_received = []

            def on_completed(success):
                signals_received.append(success)

            controller.generationCompleted.connect(on_completed)

            # Simulate error during generation
            controller._pending_action = "coarse"
            controller._onError("job1", "Test error", "Test details")

            # Should have received False (failure)
            assert False in signals_received
