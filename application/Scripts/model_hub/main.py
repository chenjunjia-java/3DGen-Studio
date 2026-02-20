from __future__ import annotations

import os
import sys
from pathlib import Path

scripts_root = Path(__file__).resolve().parents[1]
if str(scripts_root) not in sys.path:
    sys.path.insert(0, str(scripts_root))


def _bootstrapQtPluginPaths() -> None:
    """Ensure Qt platform plugins can be found (esp. under debugger on Windows).

    When running under debugpy or a non-standard launcher, Qt may fail to locate
    the "windows" platform plugin even if PyQt6/Qt6 is installed correctly.
    """
    prefix = Path(sys.prefix).resolve()

    # Conda Qt plugin locations (varies by channel/package layout).
    # - defaults/Qt5 often: <env>/Library/plugins/platforms/qwindows.dll
    # - conda-forge/Qt6 often: <env>/Library/lib/qt6/plugins/platforms/qwindows.dll
    plugin_candidates = [
        prefix / "Library" / "plugins",
        prefix / "Library" / "lib" / "qt6" / "plugins",
    ]
    for plugins_root in plugin_candidates:
        platforms = plugins_root / "platforms"
        if not platforms.exists():
            continue
        # Do not use setdefault: debuggers may pre-set empty strings.
        if not str(os.environ.get("QT_PLUGIN_PATH", "")).strip():
            os.environ["QT_PLUGIN_PATH"] = str(plugins_root)
        if not str(os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH", "")).strip():
            os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(platforms)
        break

    # Also ensure the common Qt DLL directory is on PATH (best-effort).
    conda_bin = prefix / "Library" / "bin"
    if conda_bin.exists():
        path = os.environ.get("PATH", "")
        os.environ["PATH"] = str(conda_bin) + os.pathsep + path

    # Last-resort fallback: some installations keep plugins under PyQt6 package.
    # Keep this best-effort and safe even if PyQt6 is not importable yet.
    if not str(os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH", "")).strip():
        pyqt6_plugins = prefix / "Lib" / "site-packages" / "PyQt6" / "Qt6" / "plugins" / "platforms"
        if pyqt6_plugins.exists():
            os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(pyqt6_plugins)


_bootstrapQtPluginPaths()

from PyQt6.QtWidgets import QApplication  # noqa: E402

from model_hub.controllers.model_hub_controller import ModelHubController  # noqa: E402
from model_hub.views.model_hub_window import ModelHubWindow  # noqa: E402


def _load_qss(*paths: Path) -> str:
    chunks: list[str] = []
    for path in paths:
        try:
            chunks.append(path.read_text(encoding="utf-8"))
        except OSError:
            continue
    return "\n".join(chunks)


def main() -> int:
    app = QApplication(sys.argv)

    project_root = Path(__file__).resolve().parents[3]
    demo_qss = project_root / "application" / "RawAssets" / "QssStyle" / "demo.qss"
    hub_qss = (
        project_root / "application" / "RawAssets" / "QssStyle" / "model_hub.qss"
    )
    designer_qss = project_root / "application" / "RawAssets" / "QssStyle" / "designer.qss"
    app.setStyleSheet(_load_qss(demo_qss, hub_qss, designer_qss))

    controller = ModelHubController(project_root=project_root)
    window = ModelHubWindow(controller=controller, project_root=project_root)
    window.show()
    controller.startup()
    app.aboutToQuit.connect(controller.shutdown)

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

