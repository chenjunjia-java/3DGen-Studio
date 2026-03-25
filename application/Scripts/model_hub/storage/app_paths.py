from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _local_app_data_dir() -> Path:
    env = os.getenv("LOCALAPPDATA")
    if env:
        return Path(env)
    # Fallback for non-Windows environments (tests/CI), still uses a user-writable dir.
    return Path.home() / ".local" / "share"


@dataclass(frozen=True, slots=True)
class AppPaths:
    baseDir: Path
    # Download target root for dependency repos (i.e. DS3D cache root).
    modelsDir: Path
    hfCacheDir: Path
    stateFile: Path
    # Output directory for job results (uses configured outputDir or cacheDir/jobs)
    outputDir: Path

    @staticmethod
    def default() -> "AppPaths":
        base = _local_app_data_dir() / "3DGenStudio"
        # Single source of truth: shared AppConfigStore
        try:
            from shared.app_config import AppConfigStore  # type: ignore

            cfg = AppConfigStore().load()
            models = cfg.modelsDir
            hf_cache = cfg.huggingfaceCacheDir
            output_dir = cfg.effectiveOutputDir
        except Exception:
            models = base / "cachedir"
            hf_cache = models / "huggingface"
            output_dir = models / "jobs"
        state = base / "state.json"
        return AppPaths(baseDir=base, modelsDir=models, hfCacheDir=hf_cache, stateFile=state, outputDir=output_dir)

    def ensure(self) -> None:
        self.baseDir.mkdir(parents=True, exist_ok=True)
        self.modelsDir.mkdir(parents=True, exist_ok=True)
        self.hfCacheDir.mkdir(parents=True, exist_ok=True)
        self.outputDir.mkdir(parents=True, exist_ok=True)

