from __future__ import annotations

import logging
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Optional

from ds3d_api.debug_utils import create_debug_print

_debug_print = create_debug_print("ds3d")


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
        _debug_print(f"DS3DAlgorithm初始化: verbose={verbose}, typecheck={typecheck}")

    def build_cfg(self, config_path: str, cli_overrides: list[str], n_gpus: int) -> Any:
        _debug_print(f"构建配置: config={config_path}, n_gpus={n_gpus}")
        _debug_print(f"CLI覆盖项({len(cli_overrides)}个): {cli_overrides[:3]}..." if len(cli_overrides) > 3 else f"CLI覆盖项: {cli_overrides}")

        try:
            from threestudio.utils.config import load_yaml, resolve_config
            _debug_print("配置工具导入成功")
        except Exception as e:
            _debug_print(f"配置工具导入失败: {e}")
            raise

        try:
            cfg = load_yaml(config_path, cli_args=cli_overrides, n_gpus=n_gpus)
            _debug_print("YAML加载完成")
        except Exception as e:
            _debug_print(f"YAML加载失败: {e}\n{traceback.format_exc()}")
            raise

        try:
            resolved_cfg = resolve_config(cfg)
            _debug_print("配置解析完成")
            return resolved_cfg
        except Exception as e:
            _debug_print(f"配置解析失败: {e}\n{traceback.format_exc()}")
            raise

    def ensure_prompt(self, cfg: Any) -> None:
        prompt = getattr(cfg, "prompt", None)
        if prompt is None or str(prompt).strip() == "":
            _debug_print("错误: prompt为空")
            raise ValueError("cfg.prompt 为空：请在预处理阶段生成或 overrides 传入 prompt=...")
        _debug_print(f"prompt验证通过: {prompt[:50]}..." if len(str(prompt)) > 50 else f"prompt验证通过: {prompt}")

    def validate_local_only_dependencies(self, cfg: Any) -> None:
        _debug_print("开始验证本地依赖...")

        def _looksLikeRepoId(raw: str) -> bool:
            """判断字符串是否像 HuggingFace repo id（如 'org/name'）。

            排除以下情况：
            - Windows 路径（包含反斜杠）
            - Unix 绝对路径（以 '/' 开头）
            - 相对路径（以 './' 或 '../' 开头，或中间包含 '..'）
            """
            if "\\" in raw:
                return False
            # Exclude Unix absolute paths (e.g. /foo/bar) which have 2 parts but are local.
            if raw.startswith("/"):
                return False
            # Exclude relative paths with ./ or ../ prefix
            if raw.startswith("./") or raw.startswith("../"):
                return False
            # Exclude paths containing '..' anywhere (e.g., "foo/../bar")
            if ".." in raw.split("/"):
                return False
            parts = [x for x in raw.split("/") if x]
            return len(parts) == 2

        def _validate_path(value: Any, name: str) -> None:
            raw = str(value or "").strip()
            if not raw:
                return
            if _looksLikeRepoId(raw):
                # 看起来像 HF repo id，跳过本地路径校验（将使用在线下载）
                _debug_print(f"{name}: 使用HuggingFace在线模型 ({raw})")
                return
            p = Path(raw).expanduser()
            if not p.exists():
                _debug_print(f"错误: 本地模型路径不存在: {name}={p}")
                raise FileNotFoundError(f"本地模型路径不存在：{name}={p.resolve()}")
            _debug_print(f"{name}: 本地路径验证通过 ({p})")

        # 获取 guidance_type 以动态确定校验名称
        try:
            g3d_type = str(getattr(cfg.system.guidance_3d, "guidance_type", "")).strip().lower()
        except AttributeError:
            g3d_type = ""
        _debug_print(f"guidance_type: {g3d_type or '未设置(默认SDS)'}")

        # 基础校验项
        checks = [
            (lambda: cfg.system.prompt_processor.pretrained_model_name_or_path, "sd_prompt_processor"),
            (lambda: cfg.system.guidance.pretrained_model_name_or_path, "sd_guidance"),
        ]

        # guidance_3d 模型校验：根据 guidance_type 动态命名
        g3d_model_name = "vsd_base_guidance" if g3d_type == "vsd" else "zero123_guidance"
        checks.append(
            (lambda: cfg.system.guidance_3d.pretrained_model_name_or_path, g3d_model_name)
        )

        # VSD 模式下额外校验 phi 模型路径
        if g3d_type == "vsd":
            checks.append(
                (
                    lambda: getattr(cfg.system.guidance_3d, "vsd_phi_model_name_or_path", ""),
                    "vsd_phi_guidance",
                )
            )

        validated_count = 0
        for getter, name in checks:
            try:
                _validate_path(getter(), name)
                validated_count += 1
            except AttributeError:
                # 属性不存在时静默跳过（配置可能不包含该字段）
                _debug_print(f"{name}: 配置项不存在，跳过")
                continue

        _debug_print(f"依赖验证完成: {validated_count}项通过")

    def run_from_cfg(
        self,
        cfg: Any,
        *,
        config_path: str,
        mode: str = "train",
        extra_callbacks: Optional[list[Any]] = None,
    ) -> str:
        _debug_print(f"开始运行DS3D: mode={mode}, config={config_path}")

        import warnings
        warnings.filterwarnings("ignore")

        try:
            import pytorch_lightning as pl
            from pytorch_lightning import Trainer
            from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
            from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger
            from pytorch_lightning.utilities.rank_zero import rank_zero_only
            _debug_print("PyTorch Lightning导入成功")
        except Exception as e:
            _debug_print(f"PyTorch Lightning导入失败: {e}")
            raise

        if self._typecheck:
            try:
                from jaxtyping import install_import_hook
                install_import_hook("threestudio", "typeguard.typechecked")
                _debug_print("类型检查已启用")
            except Exception as e:
                _debug_print(f"类型检查启用失败(将忽略): {e}")

        try:
            import threestudio
            from threestudio.systems.base import BaseSystem
            from threestudio.utils.callbacks import ConfigSnapshotCallback, CustomProgressBar
            _debug_print("threestudio模块导入成功")
        except Exception as e:
            _debug_print(f"threestudio模块导入失败: {e}")
            raise

        logger = logging.getLogger("pytorch_lightning")
        if self._verbose:
            logger.setLevel(logging.DEBUG)

        for handler in logger.handlers:
            if handler.stream == sys.stderr:  # type: ignore[attr-defined]
                handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
                handler.addFilter(self.ColoredFilter())

        _debug_print("验证配置...")
        self.ensure_prompt(cfg)
        self.validate_local_only_dependencies(cfg)

        _debug_print(f"设置随机种子: {cfg.seed}")
        pl.seed_everything(cfg.seed)

        try:
            _debug_print(f"创建数据模块: data_type={cfg.data_type}")
            dm = threestudio.find(cfg.data_type)(cfg.data)
            _debug_print("数据模块创建成功")
        except Exception as e:
            _debug_print(f"数据模块创建失败: {e}\n{traceback.format_exc()}")
            raise

        try:
            _debug_print(f"创建系统: system_type={cfg.system_type}")
            system: BaseSystem = threestudio.find(cfg.system_type)(
                cfg.system, resumed=cfg.resume is not None
            )
            system.set_save_dir(os.path.join(cfg.trial_dir, "save"))
            _debug_print(f"系统创建成功, trial_dir={cfg.trial_dir}")
        except Exception as e:
            _debug_print(f"系统创建失败: {e}\n{traceback.format_exc()}")
            raise

        callbacks: list[Any] = []
        if mode == "train":
            enable_pbar = bool(getattr(cfg.trainer, "enable_progress_bar", True))
            _debug_print(f"创建训练回调: enable_pbar={enable_pbar}")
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
            _debug_print(f"添加{len(extra_callbacks)}个额外回调")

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
            _debug_print(f"日志器配置完成: {len(loggers)}个")

        _debug_print("创建Trainer...")
        try:
            trainer = Trainer(callbacks=callbacks, logger=loggers, inference_mode=False, **cfg.trainer)
            _debug_print("Trainer创建成功")
        except Exception as e:
            _debug_print(f"Trainer创建失败: {e}\n{traceback.format_exc()}")
            raise

        try:
            if mode == "train":
                _debug_print("开始训练...")
                trainer.fit(system, datamodule=dm, ckpt_path=cfg.resume)
                _debug_print("训练完成，开始测试...")
                trainer.test(system, datamodule=dm, ckpt_path=cfg.resume)
                # 训练模式完成后不自动导出，由用户在UI中手动触发导出
                # 这样用户可以在导出前配置导出参数（四边面/三边面、平滑参数等）
                is_refinement = bool(getattr(cfg.system, "refinement", False))
                if is_refinement:
                    _debug_print("Refine阶段完成，等待用户手动导出")
                else:
                    _debug_print("Coarse阶段完成，跳过predict/export")
            elif mode == "test":
                _debug_print("开始测试...")
                trainer.test(system, datamodule=dm, ckpt_path=cfg.resume)
            elif mode == "export":
                # 导出模式：加载checkpoint并执行predict进行导出
                _debug_print("开始导出...")
                trainer.predict(system, datamodule=dm, ckpt_path=cfg.resume)
                _debug_print("导出完成")
            else:
                raise ValueError(f"Unknown mode: {mode}")

            _debug_print(f"DS3D运行完成: trial_dir={cfg.trial_dir}")
            return str(cfg.trial_dir)
        except RuntimeError as e:
            # 常见的CUDA错误
            if "CUDA out of memory" in str(e):
                _debug_print(f"CUDA显存不足: {e}")
            elif "CUDA" in str(e):
                _debug_print(f"CUDA运行时错误: {e}")
            else:
                _debug_print(f"运行时错误: {e}\n{traceback.format_exc()}")
            raise
        except Exception as e:
            _debug_print(f"运行失败: {e}\n{traceback.format_exc()}")
            raise

    def run(
        self,
        *,
        config_path: str,
        cli_overrides: list[str],
        gpu: str,
        mode: str = "train",
        extra_callbacks: Optional[list[Any]] = None,
    ) -> str:
        _debug_print(f"DS3D.run() 启动: config={config_path}, gpu={gpu}, mode={mode}")
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        n_gpus = len(str(gpu).split(","))
        _debug_print(f"CUDA环境设置: GPU={gpu}, n_gpus={n_gpus}")

        cfg = self.build_cfg(config_path, cli_overrides, n_gpus=n_gpus)
        return self.run_from_cfg(cfg, config_path=config_path, mode=mode, extra_callbacks=extra_callbacks)
