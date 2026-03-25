"""
Pytest configuration and fixtures for 3DDesigner tests.

Usage:
    pytest application/Tests/ -v --tb=short
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Generator, Optional

import pytest
from pytestqt.qtbot import QtBot

# Add project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_PATH = PROJECT_ROOT / "application" / "Scripts"
if str(SCRIPTS_PATH) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_PATH))


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Return the project root path."""
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def test_data_dir() -> Path:
    """Return the test data directory."""
    return Path(__file__).parent / "fixtures"


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Create a temporary directory for test outputs."""
    with tempfile.TemporaryDirectory(prefix="3ddesigner_test_") as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def temp_config_dir(temp_dir: Path) -> Path:
    """Create a temporary config directory with app_config.json."""
    config_dir = temp_dir / "config"
    config_dir.mkdir(parents=True, exist_ok=True)

    config_data = {
        "cacheDir": str(temp_dir / "cache"),
        "outputDir": str(temp_dir / "output"),
        "trainingSaveDir": str(temp_dir / "training"),
    }

    config_file = config_dir / "app_config.json"
    config_file.write_text(json.dumps(config_data, indent=2), encoding="utf-8")

    return config_dir


@pytest.fixture
def sample_config(temp_dir: Path) -> dict:
    """Return a sample configuration dictionary."""
    return {
        "cacheDir": str(temp_dir / "cache"),
        "outputDir": str(temp_dir / "output"),
        "trainingSaveDir": str(temp_dir / "training"),
    }


@pytest.fixture
def sample_image_path(test_data_dir: Path) -> Optional[Path]:
    """Return path to a sample test image."""
    image_path = test_data_dir / "test_image.png"
    if image_path.exists():
        return image_path
    # Create a simple test image if it doesn't exist
    return None


@pytest.fixture
def qt_app(qtbot: QtBot):
    """Ensure QApplication is available."""
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


# Pytest markers configuration
def pytest_configure(config):
    """Configure custom pytest markers."""
    config.addinivalue_line("markers", "p0: High priority tests")
    config.addinivalue_line("markers", "p1: Medium priority tests")
    config.addinivalue_line("markers", "slow: Slow running tests")
    config.addinivalue_line("markers", "gui: Tests requiring GUI/display")
    config.addinivalue_line("markers", "integration: Integration tests")
    config.addinivalue_line("markers", "unit: Unit tests")


# Skip tests based on conditions
def pytest_collection_modifyitems(config, items):
    """Modify test collection based on markers and conditions."""
    import os

    # Check if --rungui is specified
    run_gui = config.getoption("--rungui", default=False)

    # Check if we're in a headless environment
    # Set SKIP_GUI_TESTS=1 to skip GUI tests
    skip_gui = os.environ.get("SKIP_GUI_TESTS", "").lower() in ("1", "true", "yes")

    # Also skip if no DISPLAY on non-Windows platforms
    if not skip_gui and sys.platform != "win32":
        skip_gui = not os.environ.get("DISPLAY")

    # On Windows, check if we can create a Qt application
    # If QT_QPA_PLATFORM is set to offscreen, we can still run
    if not skip_gui and sys.platform == "win32":
        # Try to detect if we're in a headless environment
        # by checking for common CI environment variables
        ci_env = os.environ.get("CI", "").lower() in ("true", "1")
        github_ci = os.environ.get("GITHUB_ACTIONS", "").lower() == "true"
        no_display = os.environ.get("NO_DISPLAY", "").lower() in ("true", "1")

        if ci_env or github_ci or no_display:
            skip_gui = True

    # If --rungui is specified, don't skip GUI tests
    if run_gui:
        skip_gui = False

    for item in items:
        # Mark slow tests
        if "slow" in item.keywords and not config.getoption("--runslow", default=False):
            item.add_marker(pytest.mark.skip(reason="need --runslow option to run"))

        # Skip GUI tests in headless environment
        if "gui" in item.keywords and skip_gui:
            item.add_marker(pytest.mark.skip(reason="GUI tests skipped (headless environment or SKIP_GUI_TESTS=1)"))


# Command line options
def pytest_addoption(parser):
    """Add custom command line options."""
    parser.addoption(
        "--runslow",
        action="store_true",
        default=False,
        help="Run slow tests",
    )
    parser.addoption(
        "--runintegration",
        action="store_true",
        default=False,
        help="Run integration tests (requires full setup)",
    )
    parser.addoption(
        "--rungui",
        action="store_true",
        default=False,
        help="Run GUI tests (requires display)",
    )
