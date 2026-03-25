from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

_CONFIG_FILE_NAME: Final[str] = "app_config.json"
_APP_DIR_NAME: Final[str] = "3DGenStudio"
_DEFAULT_CACHE_DIR_NAME: Final[str] = "cachedir"

def _local_app_data_dir() -> Path:
    env = os.getenv("LOCALAPPDATA")
    if env:
        return Path(env)
    # Non-Windows fallback (tests/CI)
    return Path.home() / ".local" / "share"


def getDefaultConfigPath() -> Path:
    """Return the per-user config file path for this app."""
    return _local_app_data_dir() / _APP_DIR_NAME / _CONFIG_FILE_NAME


def getProjectConfigPath() -> Path:
    """Best-effort project config path (for dev/testing)."""
    # .../application/Scripts/shared/app_config.py -> project root is 3 levels up from application/
    p = Path(__file__).resolve()
    project_root = p.parents[3]
    return project_root / "application" / "RawAssets" / "config" / _CONFIG_FILE_NAME


def getDefaultCacheDir() -> Path:
    """Default DS3D cache root directory (single configured cacheDir)."""
    return _local_app_data_dir() / _APP_DIR_NAME / _DEFAULT_CACHE_DIR_NAME


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Application configuration loaded from a JSON file."""

    # Single source of truth:
    # - cacheDir/<deps...>            (Stable Diffusion v1.5 / Zero123 / BLIP, etc.)
    # - cacheDir/huggingface/<...>    (Hugging Face cache)
    cacheDir: Path

    # New fields for settings epic:
    # - outputDir: 3D model output directory (default: cacheDir/jobs)
    # - trainingSaveDir: training parameters save directory (default: cacheDir/training)
    outputDir: Path | None = None
    trainingSaveDir: Path | None = None

    @property
    def modelsDir(self) -> Path:
        """Download target root for dependency repos (kept for backward-compat callers)."""
        return self.cacheDir

    @property
    def huggingfaceCacheDir(self) -> Path:
        """Hugging Face cache root (always under cacheDir/huggingface)."""
        return self.cacheDir / "huggingface"

    @property
    def effectiveOutputDir(self) -> Path:
        """Get output directory, defaulting to cacheDir/jobs if not set."""
        if self.outputDir:
            return self.outputDir
        return self.cacheDir / "jobs"

    @property
    def effectiveTrainingSaveDir(self) -> Path:
        """Get training save directory, defaulting to cacheDir/training if not set."""
        if self.trainingSaveDir:
            return self.trainingSaveDir
        return self.cacheDir / "training"

    @staticmethod
    def fromDict(data: dict[str, Any]) -> "AppConfig":
        # New config: cacheDir only.
        raw_cache = data.get("cacheDir", "") if isinstance(data, dict) else ""
        raw_cache = str(raw_cache or "").strip()
        if raw_cache:
            cache_dir = Path(raw_cache)
        else:
            # Backward-compat migration:
            # - If modelsDir was set, treat it as the cache root.
            # - Else if huggingfaceCacheDir was set, treat its parent as cache root
            #   (assuming legacy path was .../huggingface or .../hf_cache).
            raw_models = data.get("modelsDir", "") if isinstance(data, dict) else ""
            raw_models = str(raw_models or "").strip()
            if raw_models:
                cache_dir = Path(raw_models)
            else:
                raw_hf = data.get("huggingfaceCacheDir", "") if isinstance(data, dict) else ""
                raw_hf = str(raw_hf or "").strip()
                if raw_hf:
                    hf_dir = Path(raw_hf)
                    # If legacy config pointed directly to a hf cache folder, use its parent as cacheDir.
                    if hf_dir.name.lower() in {"huggingface", "hf_cache"}:
                        cache_dir = hf_dir.parent
                    else:
                        cache_dir = hf_dir
                else:
                    cache_dir = getDefaultCacheDir()

        cache_dir = cache_dir.expanduser().resolve()

        # Parse new optional fields
        raw_output = data.get("outputDir", "") if isinstance(data, dict) else ""
        raw_output = str(raw_output or "").strip()
        output_dir = Path(raw_output).expanduser().resolve() if raw_output else None

        raw_training = data.get("trainingSaveDir", "") if isinstance(data, dict) else ""
        raw_training = str(raw_training or "").strip()
        training_dir = Path(raw_training).expanduser().resolve() if raw_training else None

        return AppConfig(
            cacheDir=cache_dir,
            outputDir=output_dir,
            trainingSaveDir=training_dir,
        )

    def toDict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "cacheDir": self.cacheDir.as_posix(),
        }
        if self.outputDir is not None:
            result["outputDir"] = self.outputDir.as_posix()
        if self.trainingSaveDir is not None:
            result["trainingSaveDir"] = self.trainingSaveDir.as_posix()
        return result


class AppConfigStore:
    """Load/save config and provide derived paths for HF libraries."""

    def __init__(self, *, configPath: Path | None = None) -> None:
        if configPath is not None:
            chosen = configPath
        else:
            # Prefer project config for dev/testing; fall back to per-user config.
            proj = getProjectConfigPath()
            chosen = proj if proj.exists() else getDefaultConfigPath()
        self._config_path = chosen.expanduser().resolve()

    def configPath(self) -> Path:
        return self._config_path

    def load(self) -> AppConfig:
        p = self._config_path
        if not p.exists():
            cfg = AppConfig(
                cacheDir=getDefaultCacheDir().expanduser().resolve(),
            )
            self.save(cfg)
            return cfg

        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("config root must be an object")
            cfg = AppConfig.fromDict(data)
        except Exception:
            # If config is corrupted, fall back to defaults but don't overwrite the file automatically.
            cfg = AppConfig(
                cacheDir=getDefaultCacheDir().expanduser().resolve(),
            )

        cfg.cacheDir.mkdir(parents=True, exist_ok=True)
        cfg.huggingfaceCacheDir.mkdir(parents=True, exist_ok=True)
        # Ensure new directories exist
        cfg.effectiveOutputDir.mkdir(parents=True, exist_ok=True)
        cfg.effectiveTrainingSaveDir.mkdir(parents=True, exist_ok=True)
        return cfg

    def save(self, config: AppConfig) -> None:
        p = self._config_path
        p.parent.mkdir(parents=True, exist_ok=True)
        config.cacheDir.mkdir(parents=True, exist_ok=True)
        config.huggingfaceCacheDir.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(config.toDict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def applyHuggingFaceEnv(self, config: AppConfig | None = None) -> AppConfig:
        """Inject env vars for huggingface_hub/transformers/diffusers.

        This function is intentionally the single place we set these env vars,
        so we never rely on external PowerShell/session configuration.
        """
        cfg = config or self.load()
        hf_home = cfg.huggingfaceCacheDir
        hf_home.mkdir(parents=True, exist_ok=True)

        # Use explicit assignment: we want config to be authoritative.
        os.environ["HF_HOME"] = str(hf_home)
        os.environ["HF_HUB_CACHE"] = str(hf_home / "hub")
        os.environ["TRANSFORMERS_CACHE"] = str(hf_home / "transformers")
        os.environ["HF_DATASETS_CACHE"] = str(hf_home / "datasets")
        os.environ["DIFFUSERS_CACHE"] = str(hf_home / "diffusers")
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        return cfg

