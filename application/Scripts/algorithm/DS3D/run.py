from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any, Optional


class DS3DAlgorithm:
    """DS3D facade API.

    This module intentionally provides **no CLI entrypoint**. It must be invoked
    by an orchestrator (e.g. `worker_main.py`) which controls cwd/env/model_root.
    """

    class ColoredFilter(logging.Filter):
        RESET = "\033[0m"
        RED = "\033[31m"
        GREEN = "\033[32m"
        YELLOW = "\033[33m"
        BLUE = "\033[34m"
        MAGENTA = "\033[35m"
        CYAN = "\033[36m"

        COLORS = {
            "WARNING": YELLOW,
            "INFO": GREEN,
            "DEBUG": BLUE,
            "CRITICAL": MAGENTA,
            "ERROR": RED,
        }

        RESET = "\x1b[0m"

        def filter(self, record):  # noqa: ANN001
            if record.levelname in self.COLORS:
                color_start = self.COLORS[record.levelname]
                record.levelname = f"{color_start}[{record.levelname}]"
                record.msg = f"{record.msg}{self.RESET}"
            return True

    def __init__(self, *, verbose: bool = False, typecheck: bool = False) -> None:
        self._verbose = bool(verbose)
        self._typecheck = bool(typecheck)

    def build_cfg(self, config_path: str, cli_overrides: list[str], n_gpus: int) -> Any:
        from threestudio.utils.config import load_yaml, resolve_config

        cfg = load_yaml(config_path, cli_args=cli_overrides, n_gpus=n_gpus)
        return resolve_config(cfg)

    def ensure_prompt(self, cfg: Any) -> None:
        prompt = getattr(cfg, "prompt", None)
        if prompt is None or str(prompt).strip() == "":
            raise ValueError("cfg.prompt 为空：请在预处理阶段生成或 overrides 传入 prompt=...")

    def validate_local_only_dependencies(self, cfg: Any) -> None:
        def _validate_path(value: Any, name: str) -> None:
            raw = str(value)
            if "/" in raw and not Path(raw).exists():
                return
            p = Path(raw)
            if (p.is_absolute() or p.exists()) and (not p.exists()):
                raise FileNotFoundError(f"本地模型路径不存在：{name}={p}")

        for getter, name in [
            (lambda: cfg.system.prompt_processor.pretrained_model_name_or_path, "sd_prompt_processor"),
            (lambda: cfg.system.guidance.pretrained_model_name_or_path, "sd_guidance"),
            (lambda: cfg.system.guidance_3d.pretrained_model_name_or_path, "zero123_guidance"),
        ]:
            try:
                _validate_path(getter(), name)
            except Exception:
                pass

    def run_from_cfg(
        self,
        cfg: Any,
        *,
        config_path: str,
        mode: str = "train",
        extra_callbacks: Optional[list[Any]] = None,
    ) -> str:
        import warnings

        warnings.filterwarnings("ignore")

        import pytorch_lightning as pl
        from pytorch_lightning import Trainer
        from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
        from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger
        from pytorch_lightning.utilities.rank_zero import rank_zero_only

        if self._typecheck:
            from jaxtyping import install_import_hook

            install_import_hook("threestudio", "typeguard.typechecked")

        import threestudio
        from threestudio.systems.base import BaseSystem
        from threestudio.utils.callbacks import ConfigSnapshotCallback, CustomProgressBar

        logger = logging.getLogger("pytorch_lightning")
        if self._verbose:
            logger.setLevel(logging.DEBUG)

        for handler in logger.handlers:
            if handler.stream == sys.stderr:  # type: ignore[attr-defined]
                handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
                handler.addFilter(self.ColoredFilter())

        self.ensure_prompt(cfg)
        self.validate_local_only_dependencies(cfg)

        pl.seed_everything(cfg.seed)

        dm = threestudio.find(cfg.data_type)(cfg.data)
        system: BaseSystem = threestudio.find(cfg.system_type)(
            cfg.system, resumed=cfg.resume is not None
        )
        system.set_save_dir(os.path.join(cfg.trial_dir, "save"))

        callbacks: list[Any] = []
        if mode == "train":
            enable_pbar = bool(getattr(cfg.trainer, "enable_progress_bar", True))
            callbacks += [
                ModelCheckpoint(dirpath=os.path.join(cfg.trial_dir, "ckpts"), **cfg.checkpoint),
                LearningRateMonitor(logging_interval="step"),
                *( [CustomProgressBar(refresh_rate=1)] if enable_pbar else [] ),
                ConfigSnapshotCallback(
                    config_path,
                    cfg,
                    os.path.join(cfg.trial_dir, "configs"),
                    use_version=False,
                ),
            ]
        if extra_callbacks:
            callbacks += list(extra_callbacks)

        def write_to_text(file: str, lines: list[str]) -> None:
            with open(file, "w", encoding="utf-8") as f:
                for line in lines:
                    f.write(line + "\n")

        loggers: list[Any] = []
        if mode == "train":
            rank_zero_only(lambda: os.makedirs(os.path.join(cfg.trial_dir, "tb_logs"), exist_ok=True))()
            loggers += [
                TensorBoardLogger(cfg.trial_dir, name="tb_logs"),
                CSVLogger(cfg.trial_dir, name="csv_logs"),
            ] + system.get_loggers()
            rank_zero_only(
                lambda: write_to_text(
                    os.path.join(cfg.trial_dir, "log.txt"),
                    ["python " + " ".join(sys.argv), str(cfg)],
                )
            )()

        trainer = Trainer(callbacks=callbacks, logger=loggers, inference_mode=False, **cfg.trainer)

        if mode == "train":
            trainer.fit(system, datamodule=dm, ckpt_path=cfg.resume)
            trainer.test(system, datamodule=dm, ckpt_path=cfg.resume)
            trainer.predict(system, datamodule=dm, ckpt_path=cfg.resume)
        elif mode == "test":
            trainer.test(system, datamodule=dm, ckpt_path=cfg.resume)
        elif mode == "export":
            trainer.predict(system, datamodule=dm, ckpt_path=cfg.resume)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        return str(cfg.trial_dir)

    def run(
        self,
        *,
        config_path: str,
        cli_overrides: list[str],
        gpu: str,
        mode: str = "train",
        extra_callbacks: Optional[list[Any]] = None,
    ) -> str:
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        n_gpus = len(str(gpu).split(","))
        cfg = self.build_cfg(config_path, cli_overrides, n_gpus=n_gpus)
        return self.run_from_cfg(cfg, config_path=config_path, mode=mode, extra_callbacks=extra_callbacks)
