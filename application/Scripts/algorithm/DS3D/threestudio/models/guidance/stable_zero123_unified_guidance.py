import os
from pathlib import Path
import random
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field

import cv2
import torch
import numpy as np
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    DPMSolverSinglestepScheduler,
    UniPCMultistepScheduler,
    UNet2DConditionModel, DPMSolverMultistepScheduler, ControlNetModel, DDIMScheduler,
)
from diffusers.loaders import AttnProcsLayers
from diffusers.models.attention import BasicTransformerBlock
from diffusers.models.attention_processor import LoRAAttnProcessor, Attention, AttentionProcessor, AttnProcessor
from diffusers.models.embeddings import TimestepEmbedding
from PIL import Image
from diffusers.utils.torch_utils import randn_tensor
from tqdm import tqdm

import threestudio
from extern.zero123 import Zero123Pipeline
from threestudio.models.networks import ToDTypeWrapper
from threestudio.models.prompt_processors.base import PromptProcessorOutput
from threestudio.utils.base import BaseModule
from threestudio.utils.misc import C, cleanup, enable_gradient, parse_version
from threestudio.utils.typing import *

# 导入统一的调试工具
try:
    from ds3d_api.debug_utils import create_debug_print
    _debug_print = create_debug_print("zero123")
except ImportError:
    # 回退方案
    def _debug_print(msg: str) -> None:
        print(f"[DEBUG zero123] {msg}", file=sys.stderr, flush=True)

def torch_dfs(model: torch.nn.Module):
    result = [model]
    for child in model.children():
        result += torch_dfs(child)
    return result

@threestudio.register("stable-zero123-unified-guidance")
class Zero123UnifiedGuidance(BaseModule):
    @dataclass
    class Config(BaseModule.Config):
        # guidance type, in ["sds", "vsd"]
        guidance_type: str = "sds"

        pretrained_model_name_or_path: str = "ashawkey/stable-zero123-diffusers"
        guidance_scale: float = 5.0
        weighting_strategy: str = "dreamfusion"

        min_step_percent: Any = 0.02
        max_step_percent: Any = 0.98
        grad_clip: Optional[Any] = None

        return_rgb_1step_orig: bool = False
        n_rgb_multistep_orig_steps: int = 4

        cond_image_path: str = ""
        cond_elevation_deg: float = 0.0
        cond_azimuth_deg: float = 0.0
        cond_camera_distance: float = 1.2

        # efficiency-related configurations
        half_precision_weights: bool = True

        # VSD configurations, only used when guidance_type is "vsd"
        vsd_phi_model_name_or_path: Optional[str] = None
        vsd_guidance_scale_phi: float = 1.0
        vsd_use_lora: bool = True
        vsd_lora_cfg_training: bool = False
        vsd_lora_n_timestamp_samples: int = 1
        vsd_lora_training_interval: int = 1
        vsd_lora_learning_rate: float = 1e-4
        vsd_use_camera_condition: bool = True
        # camera condition type, in ["extrinsics", "mvp", "spherical"]
        vsd_camera_condition_type: Optional[str] = "extrinsics"
        # sds_threshold
        sds_threshold_start: float = 2.0
        sds_threshold_end: float = 8.0

        # 动态guidance scale配置（专利方法：视角相关三角函数缩放）
        # 公式: λ(θ) = λ_min + α · sin^β(θ/2)
        use_dynamic_scale: bool = True  # 开关控制是否使用动态scale
        dynamic_scale_beta: float = 0.6  # β参数，<1时前期增长快后期平缓
        dynamic_scale_min_gs: float = 7.0  # 正面视图最小guidance scale

        # 时间步退火配置（提高训练稳定性）
        use_timestep_anneal: bool = True  # 开关控制是否使用时间步退火
        timestep_anneal_start: int = 5000  # 开始退火的步数
        timestep_anneal_end: int = 15000  # 退火完成的步数
        guidance_scale_min_ratio: float = 0.5  # 退火完成后的最小比例

        # CLIP相似度动态调节配置
        use_clip_dynamic: bool = True  # 开关控制是否使用CLIP动态调节
        clip_dynamic_alpha: float = 5.0  # CLIP动态scale缩放系数
        clip_dynamic_beta: float = 10.0  # 对数函数缩放系数
        clip_sliding_window: int = 10  # 滑动窗口大小

        # VSD模式适配配置
        vsd_phi_use_dynamic_scale: bool = False  # Phi模型是否使用动态scale（默认False保持稳定）

        # ===== 颜色感知Guidance配置（解决颜色漂移/过饱和问题）=====
        use_color_aware_guidance: bool = True  # 开关控制是否使用颜色感知guidance
        color_guidance_strength: float = 0.3  # 颜色保护强度 (0-1)，越大颜色约束越强
        color_stats_update_interval: int = 50  # 颜色统计更新间隔（步数）
        color_drift_threshold: float = 0.1  # 颜色漂移阈值，超过此值触发保护
        color_guidance_decay: float = 0.95  # 颜色guidance衰减因子，随训练逐渐减弱保护

    cfg: Config

    def configure(self) -> None:
        _debug_print(f"开始配置Zero123UnifiedGuidance: guidance_type={self.cfg.guidance_type}")
        _debug_print(f"配置: pretrained_model={self.cfg.pretrained_model_name_or_path}")
        _debug_print(f"配置: guidance_scale={self.cfg.guidance_scale}, half_precision={self.cfg.half_precision_weights}")

        self.min_step: Optional[int] = None
        self.max_step: Optional[int] = None
        self.grad_clip_val: Optional[float] = None
        # CLIP相似度历史记录（用于动态调节）
        self.clip_similarity_history: list = []

        @dataclass
        class NonTrainableModules:
            pipe: Zero123Pipeline
            pipe_phi: Optional[Zero123Pipeline] = None

        self.weights_dtype = (
            torch.float16 if self.cfg.half_precision_weights else torch.float32
        )
        _debug_print(f"权重数据类型: {self.weights_dtype}")

        threestudio.info("Loading Zero123 ...")
        _debug_print("加载Zero123模型...")

        # Robust path: do not depend on cwd.
        extern_dir = Path(__file__).resolve().parents[3] / "extern"
        if extern_dir.exists() and str(extern_dir) not in sys.path:
            sys.path.insert(0, str(extern_dir))
            _debug_print(f"添加extern目录到sys.path: {extern_dir}")

        pipe_kwargs = {
            "safety_checker": None,
            "requires_safety_checker": False,
            "torch_dtype": self.weights_dtype,
            "trust_remote_code": True,
            "local_files_only": True,
        }
        _debug_print(f"从本地加载模型: {self.cfg.pretrained_model_name_or_path}")

        try:
            pipe = Zero123Pipeline.from_pretrained(
                self.cfg.pretrained_model_name_or_path,
                **pipe_kwargs,
            ).to(self.device)
            _debug_print("Zero123主模型加载成功")
        except Exception as e:
            _debug_print(f"Zero123模型加载失败: {e}")
            raise

        self.prepare_pipe(pipe)
        pipe_phi: Optional[Zero123Pipeline] = None
        self.lora_layers: Optional[AttnProcsLayers] = None
        self.vsd_lora_optimizer: Optional[torch.optim.Optimizer] = None
        self._vsd_forward_step: int = 0

        self.vsd_share_model = (
            self.cfg.guidance_type == "vsd"
            and self.cfg.vsd_phi_model_name_or_path is None
        )
        if self.cfg.guidance_type == "vsd":
            _debug_print(f"VSD模式: vsd_phi_model={self.cfg.vsd_phi_model_name_or_path}, share_model={self.vsd_share_model}")
            if self.cfg.vsd_phi_model_name_or_path is None:
                pipe_phi = pipe
                _debug_print("VSD phi模型与teacher共享")
            else:
                _debug_print(f"加载VSD phi模型: {self.cfg.vsd_phi_model_name_or_path}")
                try:
                    pipe_phi = Zero123Pipeline.from_pretrained(
                        self.cfg.vsd_phi_model_name_or_path,
                        **pipe_kwargs,
                    ).to(self.device)
                    self.prepare_pipe(pipe_phi)
                    _debug_print("VSD phi模型加载成功")
                except Exception as e:
                    _debug_print(f"VSD phi模型加载失败: {e}")
                    raise

            if self.cfg.vsd_use_lora:
                _debug_print("配置VSD LoRA层...")
                lora_attn_procs = {}
                for name in pipe_phi.unet.attn_processors.keys():
                    cross_attention_dim = (
                        None
                        if name.endswith("attn1.processor")
                        else pipe_phi.unet.config.cross_attention_dim
                    )
                    if name.startswith("mid_block"):
                        hidden_size = pipe_phi.unet.config.block_out_channels[-1]
                    elif name.startswith("up_blocks"):
                        block_id = int(name[len("up_blocks.")])
                        hidden_size = list(
                            reversed(pipe_phi.unet.config.block_out_channels)
                        )[block_id]
                    elif name.startswith("down_blocks"):
                        block_id = int(name[len("down_blocks.")])
                        hidden_size = pipe_phi.unet.config.block_out_channels[block_id]
                    else:
                        continue

                    lora_attn_procs[name] = LoRAAttnProcessor(
                        hidden_size=hidden_size,
                        cross_attention_dim=cross_attention_dim,
                    )

                pipe_phi.unet.set_attn_processor(lora_attn_procs)
                self.lora_layers = AttnProcsLayers(pipe_phi.unet.attn_processors).to(
                    self.device
                )
                self.lora_layers._load_state_dict_pre_hooks.clear()
                self.lora_layers._state_dict_hooks.clear()
                self.vsd_lora_optimizer = torch.optim.Adam(
                    self.lora_layers.parameters(),
                    lr=self.cfg.vsd_lora_learning_rate,
                    betas=(0.9, 0.99),
                    eps=1.0e-8,
                )
                lora_params = sum(p.numel() for p in self.lora_layers.parameters())
                _debug_print(f"VSD LoRA配置完成: {lora_params}个参数, lr={self.cfg.vsd_lora_learning_rate}")

        threestudio.info("Loaded Stable Diffusion!")
        _debug_print("Stable Diffusion加载完成")

        self.scheduler = DDIMScheduler.from_config(
            pipe.scheduler.config,
            beta_schedule="scaled_linear",
            clip_sample=False,
            set_alpha_to_one=False,
            steps_offset=1,
        )

        self.num_train_timesteps = self.scheduler.config.num_train_timesteps

        # q(z_t|x) = N(alpha_t x, sigma_t^2 I)
        # in DDPM, alpha_t = sqrt(alphas_cumprod_t), sigma_t^2 = 1 - alphas_cumprod_t
        self.alphas_cumprod: Float[Tensor, "T"] = self.scheduler.alphas_cumprod.to(
            self.device
        )
        self.alphas: Float[Tensor, "T"] = self.alphas_cumprod**0.5
        self.sigmas: Float[Tensor, "T"] = (1 - self.alphas_cumprod) ** 0.5
        # log SNR
        self.lambdas: Float[Tensor, "T"] = self.sigmas / self.alphas

        self._non_trainable_modules = NonTrainableModules(
            pipe=pipe,
            pipe_phi=pipe_phi,
        )

        # self.clip_image_embeddings and self.image_latents
        self.prepare_image_embeddings()

        # VSD模式配置日志
        if self.cfg.guidance_type == "vsd":
            threestudio.info(
                f"[VSD Mode] Teacher uses dynamic scale: {self.cfg.use_dynamic_scale}, "
                f"Phi uses dynamic scale: {self.cfg.vsd_phi_use_dynamic_scale}, "
                f"vsd_guidance_scale_phi: {self.cfg.vsd_guidance_scale_phi}"
            )

        # 颜色感知Guidance初始化
        self.reference_color_stats: Optional[Dict[str, torch.Tensor]] = None
        self._color_guidance_step: int = 0
        if self.cfg.use_color_aware_guidance:
            threestudio.info(
                f"[ColorAwareGuidance] Enabled: strength={self.cfg.color_guidance_strength}, "
                f"drift_threshold={self.cfg.color_drift_threshold}, decay={self.cfg.color_guidance_decay}"
            )

    @property
    def pipe(self) -> Zero123Pipeline:
        return self._non_trainable_modules.pipe

    @property
    def pipe_phi(self) -> Zero123Pipeline:
        if self._non_trainable_modules.pipe_phi is None:
            raise RuntimeError("phi model is not available.")
        return self._non_trainable_modules.pipe_phi

    def prepare_pipe(self, pipe: Zero123Pipeline):
        cleanup()

        pipe.image_encoder.eval()
        pipe.vae.eval()
        pipe.unet.eval()
        pipe.clip_camera_projection.eval()

        enable_gradient(pipe.image_encoder, enabled=False)
        enable_gradient(pipe.vae, enabled=False)
        enable_gradient(pipe.unet, enabled=False)
        enable_gradient(pipe.clip_camera_projection, enabled=False)

        # disable progress bar
        pipe.set_progress_bar_config(disable=True)

    def prepare_image_embeddings(self) -> None:
        _debug_print(f"准备图像embeddings: cond_image={self.cfg.cond_image_path}")
        if not os.path.exists(self.cfg.cond_image_path):
            _debug_print(f"错误: 条件图像不存在: {self.cfg.cond_image_path}")
            raise RuntimeError(
                f"Condition image not found at {self.cfg.cond_image_path}"
            )
        _debug_print("加载条件图像...")
        image = Image.open(self.cfg.cond_image_path).convert("RGBA").resize((256, 256))
        _debug_print(f"条件图像尺寸: {image.size}")
        image = (
            TF.to_tensor(image)
            .unsqueeze(0)
            .to(device=self.device, dtype=torch.float32)
        )
        # rgba -> rgb, apply white background
        image = image[:, :3] * image[:, 3:4] + (1 - image[:, 3:4])

        # 存储参考图像用于颜色感知Guidance
        self.reference_image_rgb: Float[Tensor, "1 3 H W"] = image.clone()

        with torch.no_grad():
            _debug_print("提取CLIP图像embeddings...")
            self.clip_image_embeddings: Float[
                Tensor, "1 1 D"
            ] = self.extract_clip_image_embeddings(image)
            _debug_print(f"CLIP embeddings形状: {self.clip_image_embeddings.shape}")

            # encoded latents should be multiplied with vae.config.scaling_factor
            # but zero123 was not trained this way
            _debug_print("VAE编码图像...")
            self.image_latents: Float[Tensor, "1 4 Hl Wl"] = (
                self.vae_encode(self.pipe.vae, image * 2.0 - 1.0, mode=True)
                / self.pipe.vae.config.scaling_factor
            )
            _debug_print(f"图像latents形状: {self.image_latents.shape}")
        _debug_print("图像embeddings准备完成")

    def extract_clip_image_embeddings(
        self, images: Float[Tensor, "B 3 H W"]
    ) -> Float[Tensor, "B 1 D"]:
        # expect images in [0, 1]
        images_pil = [TF.to_pil_image(image) for image in images]
        images_processed = self.pipe.feature_extractor(
            images=images_pil, return_tensors="pt"
        ).pixel_values.to(device=self.device, dtype=self.weights_dtype)
        clip_image_embeddings = self.pipe.image_encoder(images_processed).image_embeds
        return clip_image_embeddings.to(images.dtype)

    def get_image_camera_embeddings(
        self,
        elevation_deg: Float[Tensor, "B"],
        azimuth_deg: Float[Tensor, "B"],
        camera_distances: Float[Tensor, "B"],
    ) -> Float[Tensor, "B 1 D"]:
        batch_size = elevation_deg.shape[0]
        camera_embeddings: Float[Tensor, "B 1 4"] = torch.stack(
            [
                torch.deg2rad(
                    (90 - elevation_deg) - (90 - self.cfg.cond_elevation_deg)
                ),
                torch.sin(torch.deg2rad(azimuth_deg - self.cfg.cond_azimuth_deg)),
                torch.cos(torch.deg2rad(azimuth_deg - self.cfg.cond_azimuth_deg)),
                torch.deg2rad(
                    90 - torch.full_like(elevation_deg, self.cfg.cond_elevation_deg)
                ),
            ],
            dim=-1,
        )[:, None, :]

        image_camera_embeddings = self.pipe.clip_camera_projection(
            torch.cat(
                [
                    self.clip_image_embeddings.repeat(batch_size, 1, 1),
                    camera_embeddings,
                ],
                dim=-1,
            ).to(self.weights_dtype)
        )

        return image_camera_embeddings

    @torch.cuda.amp.autocast(enabled=False)
    def forward_unet(
        self,
        unet: UNet2DConditionModel,
        latents: Float[Tensor, "..."],
        t: Int[Tensor, "..."],
        encoder_hidden_states: Float[Tensor, "..."],
        class_labels: Optional[Float[Tensor, "..."]] = None,
        cross_attention_kwargs: Optional[Dict[str, Any]] = None,
        down_block_additional_residuals: Optional[Float[Tensor, "..."]] = None,
        mid_block_additional_residual: Optional[Float[Tensor, "..."]] = None,
        velocity_to_epsilon: bool = False,
    ) -> Float[Tensor, "..."]:
        input_dtype = latents.dtype
        pred = unet(
            latents.to(unet.dtype),
            t.to(unet.dtype),
            encoder_hidden_states=encoder_hidden_states.to(unet.dtype),
            class_labels=class_labels,
            cross_attention_kwargs=cross_attention_kwargs,
            down_block_additional_residuals=down_block_additional_residuals,
            mid_block_additional_residual=mid_block_additional_residual,
        ).sample
        if velocity_to_epsilon:
            pred = latents * self.sigmas[t].view(-1, 1, 1, 1) + pred * self.alphas[
                t
            ].view(-1, 1, 1, 1)
        return pred.to(input_dtype)

    @torch.cuda.amp.autocast(enabled=False)
    def vae_encode(
        self, vae: AutoencoderKL, imgs: Float[Tensor, "B 3 H W"], mode=False
    ) -> Float[Tensor, "B 4 Hl Wl"]:
        # expect input in [-1, 1]
        input_dtype = imgs.dtype
        posterior = vae.encode(imgs.to(vae.dtype)).latent_dist
        if mode:
            latents = posterior.mode()
        else:
            latents = posterior.sample()
        latents = latents * vae.config.scaling_factor
        return latents.to(input_dtype)

    @torch.cuda.amp.autocast(enabled=False)
    def vae_decode(
        self, vae: AutoencoderKL, latents: Float[Tensor, "B 4 Hl Wl"]
    ) -> Float[Tensor, "B 3 H W"]:
        # output in [0, 1]
        input_dtype = latents.dtype
        latents = 1 / vae.config.scaling_factor * latents
        image = vae.decode(latents.to(vae.dtype)).sample
        image = (image * 0.5 + 0.5).clamp(0, 1)
        return image.to(input_dtype)

    @contextmanager
    def disable_unet_class_embedding(self, unet: UNet2DConditionModel):
        class_embedding = unet.class_embedding
        try:
            unet.class_embedding = None
            yield unet
        finally:
            unet.class_embedding = class_embedding

    @contextmanager
    def set_scheduler(self, pipe: Zero123Pipeline, scheduler_class: Any, **kwargs):
        scheduler_orig = pipe.scheduler
        pipe.scheduler = scheduler_class.from_config(scheduler_orig.config, **kwargs)
        yield pipe
        pipe.scheduler = scheduler_orig

    def img_clip_loss(self, clip_model, rgb1, rgb2):
        # rgb1和rgb2形状: [B, C, H, W]
        image_z_1 = clip_model.encode_image(self.aug(rgb1))  # [B, D]
        image_z_2 = clip_model.encode_image(self.aug(rgb2))  # [B, D]

        # 归一化特征
        image_z_1 = image_z_1 / image_z_1.norm(dim=-1, keepdim=True)
        image_z_2 = image_z_2 / image_z_2.norm(dim=-1, keepdim=True)

        # 逐样本计算相似度
        similarity = (image_z_1 * image_z_2).sum(dim=-1)  # [B]
        loss = -similarity.mean()  # 平均所有样本
        return loss

    def img_text_clip_loss(self, clip_model, rgb, text_z):
        # texts是长度为B的列表
        image_z = clip_model.encode_image(self.aug(rgb))  # [B, D]
        image_z = image_z / image_z.norm(dim=-1, keepdim=True)

        # 逐样本计算图像-文本相似度
        similarity = (image_z * text_z).sum(dim=-1)  # [B]
        loss = -similarity.mean()
        return loss

    def adaptive_angle_scale(self, azimuth, min_value, max_value, beta=1.0):
        """
        视角相关的三角函数缩放策略（专利方法）

        公式: λ(θ) = λ_min + α * sin^β(θ/2)

        优势：
        - 正面(0°)时 guidance_scale = min_value，保持参考图一致性
        - 背面(180°)时 guidance_scale = max_value，但增长曲线更平缓
        - 避免线性增长导致背部 guidance scale 过高造成的纹理失真/变黑

        Args:
            azimuth: 方位角（度）
            min_value: 正面视图的最小引导尺度
            max_value: 背面视图的最大引导尺度
            beta: 控制增长曲线形状，默认1.0为标准sin曲线
                  beta < 1: 前期增长快，后期平缓（推荐，避免背部过高）
                  beta > 1: 前期增长慢，后期加速
        """
        azimuth_abs = torch.abs(azimuth)
        # 将角度转换为弧度
        theta_rad = torch.deg2rad(azimuth_abs)
        # α = max_value - min_value，控制总增长幅度
        alpha = max_value - min_value
        # sin^β(θ/2)，θ范围0-π，sin(θ/2)范围0-1
        # 当θ=0（正面）时，sin(0)=0，guidance_scale = min_value
        # 当θ=π（背面）时，sin(π/2)=1，guidance_scale = min_value + alpha = max_value
        sin_factor = torch.sin(theta_rad / 2).pow(beta)
        return min_value + alpha * sin_factor

    def get_timestep_annealed_guidance_scale(
        self, base_scale, global_step: int
    ):
        """
        时间步退火的guidance scale（提高训练稳定性）

        在训练后期逐渐降低guidance scale，防止过拟合和纹理失真。

        Args:
            base_scale: 基础guidance scale（可以是标量或tensor）
            global_step: 当前训练步数

        Returns:
            退火后的guidance scale
        """
        start_step = self.cfg.timestep_anneal_start
        end_step = self.cfg.timestep_anneal_end
        min_ratio = self.cfg.guidance_scale_min_ratio

        if global_step < start_step:
            return base_scale

        if global_step >= end_step:
            return base_scale * min_ratio

        # 线性退火
        progress = (global_step - start_step) / (end_step - start_step)
        annealed_ratio = 1.0 - progress * (1.0 - min_ratio)

        return base_scale * annealed_ratio

    def compute_clip_dynamic_scale(self, clip_similarity: float) -> float:
        """
        根据CLIP相似度变化率计算动态guidance scale增量

        公式: λ_CLIP = α · ln(1 + β · ReLU(ΔS_CLIP))

        当生成质量提升快时增强引导，提升放缓时平滑引导力度。

        Args:
            clip_similarity: 当前CLIP相似度值

        Returns:
            CLIP动态scale增量
        """
        import math

        alpha = self.cfg.clip_dynamic_alpha
        beta = self.cfg.clip_dynamic_beta
        window_size = self.cfg.clip_sliding_window

        # 添加到历史记录
        self.clip_similarity_history.append(clip_similarity)

        # 保持滑动窗口大小
        if len(self.clip_similarity_history) > window_size:
            self.clip_similarity_history = self.clip_similarity_history[-window_size:]

        # 需要至少2个值才能计算变化率
        if len(self.clip_similarity_history) < 2:
            return 0.0

        # 计算滑动窗口内的平均变化率
        delta_sum = 0.0
        for i in range(1, len(self.clip_similarity_history)):
            delta_sum += self.clip_similarity_history[i] - self.clip_similarity_history[i - 1]
        delta_s_clip = delta_sum / (len(self.clip_similarity_history) - 1)

        # λ_CLIP = α · ln(1 + β · ReLU(ΔS_CLIP))
        # ReLU确保只有正向改进才增加scale
        delta_positive = max(0.0, delta_s_clip)
        clip_scale = alpha * math.log(1 + beta * delta_positive)

        return clip_scale

    def compute_color_statistics(
        self,
        rgb: torch.Tensor,  # [B, C, H, W] or [B, H, W, C], range [0, 1]
        is_bchw: bool = True,
    ) -> dict:
        """
        计算RGB图像的颜色统计信息

        Args:
            rgb: RGB图像张量
            is_bchw: 是否为BCHW格式，否则为BHWC格式

        Returns:
            包含颜色统计的字典: mean, std, per_channel_mean, per_channel_std
        """
        if not is_bchw:
            rgb = rgb.permute(0, 3, 1, 2)  # BHWC -> BCHW

        # 计算全局统计（在空间维度上）
        per_channel_mean = rgb.mean(dim=[2, 3])  # [B, 3]
        per_channel_std = rgb.std(dim=[2, 3])    # [B, 3]

        # 计算整体统计
        global_mean = per_channel_mean.mean(dim=-1)  # [B]
        global_std = per_channel_std.mean(dim=-1)    # [B]

        return {
            "mean": global_mean,
            "std": global_std,
            "per_channel_mean": per_channel_mean,
            "per_channel_std": per_channel_std,
        }

    def compute_color_drift(
        self,
        rendered_rgb: torch.Tensor,  # [B, H, W, C], range [0, 1]
        is_bchw: bool = False,
    ) -> tuple:
        """
        计算渲染图像与参考图像之间的颜色漂移

        Args:
            rendered_rgb: 渲染的RGB图像
            is_bchw: 是否为BCHW格式

        Returns:
            (color_drift_score, color_drift_per_channel)
        """
        if self.reference_image_rgb is None:
            return 0.0, None

        # 计算渲染图像的颜色统计
        rendered_stats = self.compute_color_statistics(rendered_rgb, is_bchw=is_bchw)

        # 计算参考图像的颜色统计（只需计算一次）
        if self.reference_color_stats is None:
            self.reference_color_stats = self.compute_color_statistics(
                self.reference_image_rgb, is_bchw=True
            )

        ref_stats = self.reference_color_stats

        # 计算颜色均值漂移（每通道）
        mean_diff = (rendered_stats["per_channel_mean"] - ref_stats["per_channel_mean"].squeeze(0)).abs()
        # mean_diff: [B, 3]

        # 计算颜色标准差漂移（饱和度指标）
        std_diff = (rendered_stats["per_channel_std"] - ref_stats["per_channel_std"].squeeze(0)).abs()

        # 综合颜色漂移分数
        # 过高的std_diff表示饱和度异常（过饱和或欠饱和）
        # 过高的mean_diff表示颜色偏移
        color_drift_score = (mean_diff.mean() + std_diff.mean()) / 2.0

        return color_drift_score, {
            "mean_diff": mean_diff,
            "std_diff": std_diff,
            "rendered_mean": rendered_stats["per_channel_mean"],
            "ref_mean": ref_stats["per_channel_mean"].squeeze(0),
        }

    def get_color_aware_guidance_adjustment(
        self,
        rendered_rgb: torch.Tensor,  # [B, H, W, C]
        global_step: int,
    ) -> tuple:
        """
        基于颜色漂移计算guidance scale的调整因子

        核心思想：
        - 当检测到颜色漂移超过阈值时，降低guidance scale
        - 随着训练进行，逐渐减弱颜色保护（让模型学习更丰富的纹理）
        - 针对过饱和（std过高）特别处理

        Args:
            rendered_rgb: 渲染的RGB图像 [B, H, W, C]
            global_step: 当前训练步数

        Returns:
            (guidance_scale_factor, color_drift_info)
        """
        if not self.cfg.use_color_aware_guidance:
            return 1.0, None

        self._color_guidance_step += 1

        # 每隔一定步数才计算颜色漂移（节省计算）
        if self._color_guidance_step % self.cfg.color_stats_update_interval != 0:
            return 1.0, None

        color_drift_score, drift_info = self.compute_color_drift(rendered_rgb, is_bchw=False)

        if drift_info is None:
            return 1.0, None

        # 计算衰减因子：随训练进行逐渐减弱颜色保护
        # decay_factor 从1.0逐渐降到接近0
        decay_steps = max(1, self.cfg.timestep_anneal_end - self.cfg.timestep_anneal_start)
        if global_step < self.cfg.timestep_anneal_start:
            decay_factor = 1.0
        elif global_step > self.cfg.timestep_anneal_end:
            decay_factor = 0.1  # 保留最小的颜色保护
        else:
            progress = (global_step - self.cfg.timestep_anneal_start) / decay_steps
            decay_factor = 1.0 - progress * 0.9  # 从1.0降到0.1

        # 计算饱和度异常惩罚
        # 如果渲染图像的std比参考图像高很多，说明过饱和
        std_ratio = drift_info["std_diff"].mean() / (drift_info["ref_mean"].mean() + 1e-6)

        # 基于颜色漂移和饱和度异常计算调整因子
        if color_drift_score > self.cfg.color_drift_threshold:
            # 颜色漂移超过阈值，需要保护
            # 漂移越大，guidance scale降低越多
            excess_drift = color_drift_score - self.cfg.color_drift_threshold
            # 使用sigmoid将excess_drift映射到(0, 1)范围
            reduction = torch.sigmoid(excess_drift * 10.0) * self.cfg.color_guidance_strength
            reduction = reduction * decay_factor

            # 如果检测到过饱和（std_ratio > 0.5），额外降低guidance
            if std_ratio > 0.3:
                saturation_penalty = min(0.3, std_ratio * 0.5) * decay_factor
                reduction = min(0.5, reduction + saturation_penalty)

            guidance_scale_factor = 1.0 - reduction
        else:
            guidance_scale_factor = 1.0

        # 确保factor在合理范围内
        guidance_scale_factor = max(0.5, min(1.0, float(guidance_scale_factor)))

        return guidance_scale_factor, {
            "drift_score": float(color_drift_score),
            "std_ratio": float(std_ratio),
            "decay_factor": float(decay_factor),
            "adjustment": guidance_scale_factor,
        }

    def get_eps_pretrain(
        self,
        latents_noisy: Float[Tensor, "B 4 Hl Wl"],
        t: Int[Tensor, "B"],
        azimuth,
        guidance_scale,
        image_camera_embeddings: Float[Tensor, "B 1 D"],
    ) -> Float[Tensor, "B 4 Hl Wl"]:
        # sample noise
        batch_size = latents_noisy.shape[0]

        with torch.no_grad():
            latents_concat = torch.cat(
                        [
                            torch.cat([latents_noisy] * 2, dim=0),
                            torch.cat(
                                [
                                    self.image_latents.repeat(batch_size, 1, 1, 1),
                                    torch.zeros_like(self.image_latents).repeat(
                                        batch_size, 1, 1, 1
                                    ),
                                ],
                                dim=0,
                            ),
                        ],
                        dim=1,
                    )
            hidden_states = torch.cat(
                [
                    image_camera_embeddings,
                    torch.zeros_like(image_camera_embeddings),
                ],
                dim=0,
            )

            with self.disable_unet_class_embedding(self.pipe.unet) as unet:
                noise_pred = self.forward_unet(
                    unet,
                    latents_concat,
                    torch.cat([t] * 2, dim=0),
                    encoder_hidden_states=hidden_states,
                    cross_attention_kwargs={"scale": 0.0},
                    velocity_to_epsilon=self.pipe.scheduler.config.prediction_type== "v_prediction",
                )

        noise_pred_image, noise_pred_uncond = noise_pred.chunk(2)

        diff = noise_pred_image - noise_pred_uncond
        # Allow external per-step / per-view guidance scale override.
        # guidance_scale can be float or tensor broadcastable to diff.
        gs = self.cfg.guidance_scale if guidance_scale is None else guidance_scale
        # 确保 gs 可以正确广播到 diff 的形状 [B, 4, H, W]
        if isinstance(gs, torch.Tensor):
            gs = gs.view(-1, 1, 1, 1)
        noise_pred = noise_pred_uncond + gs * diff

        return noise_pred

    def get_eps_phi(
        self,
        latents_noisy: Float[Tensor, "B 4 Hl Wl"],
        t: Int[Tensor, "B"],
        image_camera_embeddings: Float[Tensor, "B 1 D"],
    ) -> Float[Tensor, "B 4 Hl Wl"]:
        batch_size = latents_noisy.shape[0]
        with torch.no_grad():
            latents_concat = torch.cat(
                [
                    torch.cat([latents_noisy] * 2, dim=0),
                    torch.cat(
                        [
                            self.image_latents.repeat(batch_size, 1, 1, 1),
                            torch.zeros_like(self.image_latents).repeat(
                                batch_size, 1, 1, 1
                            ),
                        ],
                        dim=0,
                    ),
                ],
                dim=1,
            )
            hidden_states = torch.cat(
                [
                    image_camera_embeddings,
                    torch.zeros_like(image_camera_embeddings),
                ],
                dim=0,
            )
            with self.disable_unet_class_embedding(self.pipe_phi.unet) as unet:
                noise_pred = self.forward_unet(
                    unet,
                    latents_concat,
                    torch.cat([t] * 2, dim=0),
                    encoder_hidden_states=hidden_states,
                    cross_attention_kwargs={"scale": 1.0},
                    velocity_to_epsilon=self.pipe_phi.scheduler.config.prediction_type
                    == "v_prediction",
                )

        noise_pred_camera, noise_pred_uncond = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + self.cfg.vsd_guidance_scale_phi * (
            noise_pred_camera - noise_pred_uncond
        )
        return noise_pred

    def train_phi_lora(
        self,
        latents: Float[Tensor, "B 4 Hl Wl"],
        elevation: Float[Tensor, "B"],
        azimuth: Float[Tensor, "B"],
        camera_distances: Float[Tensor, "B"],
    ) -> Float[Tensor, ""]:
        if self.vsd_lora_optimizer is None:
            return torch.zeros([], device=self.device, dtype=latents.dtype)

        batch_size = latents.shape[0]
        latents_train = latents.detach().repeat(
            self.cfg.vsd_lora_n_timestamp_samples, 1, 1, 1
        )
        n_batch = latents_train.shape[0]
        t = torch.randint(
            0,
            self.pipe_phi.scheduler.config.num_train_timesteps,
            [n_batch],
            dtype=torch.long,
            device=self.device,
        )
        noise = torch.randn_like(latents_train)
        latents_noisy = self.pipe_phi.scheduler.add_noise(latents_train, noise, t)

        elevation_train = elevation.repeat(self.cfg.vsd_lora_n_timestamp_samples)
        azimuth_train = azimuth.repeat(self.cfg.vsd_lora_n_timestamp_samples)
        camera_distances_train = camera_distances.repeat(
            self.cfg.vsd_lora_n_timestamp_samples
        )
        image_camera_embeddings = self.get_image_camera_embeddings(
            elevation_train, azimuth_train, camera_distances_train
        )
        if self.cfg.vsd_lora_cfg_training and random.random() < 0.1:
            image_camera_embeddings = torch.zeros_like(image_camera_embeddings)

        latents_concat = torch.cat(
            [
                latents_noisy,
                self.image_latents.repeat(n_batch, 1, 1, 1),
            ],
            dim=1,
        )
        with self.disable_unet_class_embedding(self.pipe_phi.unet) as unet:
            noise_pred = self.forward_unet(
                unet,
                latents_concat,
                t,
                encoder_hidden_states=image_camera_embeddings,
                cross_attention_kwargs={"scale": 1.0},
            )

        if self.pipe_phi.scheduler.config.prediction_type == "epsilon":
            target = noise
        elif self.pipe_phi.scheduler.config.prediction_type == "v_prediction":
            target = self.pipe_phi.scheduler.get_velocity(latents_train, noise, t)
        else:
            raise ValueError(
                f"Unknown prediction type {self.pipe_phi.scheduler.config.prediction_type}"
            )
        loss_train_phi = F.mse_loss(
            noise_pred.float(), target.float(), reduction="mean"
        )
        self.vsd_lora_optimizer.zero_grad(set_to_none=True)
        loss_train_phi.backward()
        self.vsd_lora_optimizer.step()
        return loss_train_phi.detach()

    def forward(
        self,
        rgb: Float[Tensor, "B H W C"],
        elevation: Float[Tensor, "B"],
        azimuth: Float[Tensor, "B"],
        camera_distances: Float[Tensor, "B"],
        guidance_scale = None,
        **kwargs,
    ):
        batch_size = rgb.shape[0]
        global_step = kwargs.get("global_step", None)
        step_num = int(global_step) if global_step is not None else -1

        # 每100步输出一次调试信息
        if step_num % 100 == 0:
            _debug_print(f"Forward: step={step_num}, batch_size={batch_size}")
            _debug_print(f"  azimuth_mean={float(azimuth.mean().detach().item()):.1f}°, elevation_mean={float(elevation.mean().detach().item()):.1f}°")

        rgb = rgb.permute(0, 3, 1, 2)
        latents: Float[Tensor, "B 4 32 32"]

        # treat input rgb as rgb
        # input rgb should be in range [0, 1]
        rgb_BCHW = F.interpolate(
            rgb, (256, 256), mode="bilinear", align_corners=False
        )
        # encode image into latents with vae
        latents = self.vae_encode(self.pipe.vae, rgb_BCHW * 2.0 - 1.0)

        # sample timestep
        # use the same timestep for each batch
        assert self.min_step is not None and self.max_step is not None
        t = torch.randint(
            self.min_step,
            self.max_step + 1,
            [1],
            dtype=torch.long,
            device=self.device,
        ).repeat(batch_size)

        noise = torch.randn_like(latents)
        latents_noisy = self.scheduler.add_noise(latents, noise, t)

        # image-camera feature condition
        image_camera_embeddings = self.get_image_camera_embeddings(
            elevation, azimuth, camera_distances
        )

        # 动态guidance scale计算（专利方法：视角相关三角函数缩放）
        # 公式: λ(θ) = λ_min + α · sin^β(θ/2)
        if self.cfg.use_dynamic_scale:
            # 参数验证
            if self.cfg.dynamic_scale_beta <= 0:
                raise ValueError(
                    f"dynamic_scale_beta must be > 0, got {self.cfg.dynamic_scale_beta}"
                )
            if self.cfg.dynamic_scale_min_gs >= self.cfg.guidance_scale:
                raise ValueError(
                    f"dynamic_scale_min_gs ({self.cfg.dynamic_scale_min_gs}) must be < "
                    f"guidance_scale ({self.cfg.guidance_scale})"
                )
            min_gs = self.cfg.dynamic_scale_min_gs
            max_gs = self.cfg.guidance_scale
            dynamic_gs = self.adaptive_angle_scale(
                azimuth, min_gs, max_gs, beta=self.cfg.dynamic_scale_beta
            )
        else:
            dynamic_gs = guidance_scale if guidance_scale is not None else self.cfg.guidance_scale

        # 可选debug日志：输出动态guidance scale信息
        global_step_val = kwargs.get("global_step", None)
        if global_step_val is not None:
            # 使用.item()避免GPU同步点
            step_num = global_step_val.item() if isinstance(global_step_val, torch.Tensor) else int(global_step_val)
            if step_num % 100 == 0:
                if self.cfg.use_dynamic_scale:
                    # 使用isinstance检查替代hasattr
                    if isinstance(dynamic_gs, torch.Tensor):
                        avg_gs = float(dynamic_gs.mean().detach().item())
                    else:
                        avg_gs = float(dynamic_gs)
                    threestudio.info(
                        f"[DynamicScale] step={step_num} "
                        f"azimuth_mean={float(azimuth.abs().mean().detach().item()):.1f}° "
                        f"gs_avg={avg_gs:.2f} (min={self.cfg.dynamic_scale_min_gs:.1f}, max={self.cfg.guidance_scale:.1f}, β={self.cfg.dynamic_scale_beta})"
                    )

        # 时间步退火（在角度缩放之后应用）
        # 在训练后期逐渐降低guidance scale，防止过拟合和纹理失真
        global_step_val = kwargs.get("global_step", 0)
        step_num = global_step_val.item() if isinstance(global_step_val, torch.Tensor) else int(global_step_val) if global_step_val is not None else 0

        if self.cfg.use_timestep_anneal:
            dynamic_gs = self.get_timestep_annealed_guidance_scale(dynamic_gs, step_num)
            # 退火debug日志
            if step_num % 100 == 0 and step_num >= self.cfg.timestep_anneal_start:
                if isinstance(dynamic_gs, torch.Tensor):
                    annealed_avg = float(dynamic_gs.mean().detach().item())
                else:
                    annealed_avg = float(dynamic_gs)
                progress = max(0, min(1, (step_num - self.cfg.timestep_anneal_start) /
                            max(1, self.cfg.timestep_anneal_end - self.cfg.timestep_anneal_start)))
                anneal_ratio = 1.0 - progress * (1.0 - self.cfg.guidance_scale_min_ratio)
                threestudio.info(
                    f"[TimestepAnneal] step={step_num} "
                    f"anneal_ratio={anneal_ratio:.2f} gs_annealed={annealed_avg:.2f}"
                )

        # CLIP相似度动态调节（在时间步退火之后应用）
        # 当生成质量提升快时增强引导，提升放缓时平滑引导力度
        if self.cfg.use_clip_dynamic:
            clip_similarity = kwargs.get("clip_similarity", None)
            if clip_similarity is not None:
                clip_scale = self.compute_clip_dynamic_scale(float(clip_similarity))
                # 将CLIP动态scale增量加到guidance scale上
                if isinstance(dynamic_gs, torch.Tensor):
                    dynamic_gs = dynamic_gs + clip_scale
                else:
                    dynamic_gs = dynamic_gs + clip_scale
                # CLIP动态调节日志
                if step_num % 100 == 0 and clip_scale > 0:
                    threestudio.info(
                        f"[CLIPDynamic] step={step_num} "
                        f"clip_sim={float(clip_similarity):.4f} clip_scale={clip_scale:.2f}"
                    )

        # 颜色感知Guidance调节（在所有其他调节之后应用）
        # 检测颜色漂移并动态调整guidance scale以保护颜色一致性
        color_drift_info = None
        if self.cfg.use_color_aware_guidance:
            # 使用原始rgb（未permute的）进行颜色统计
            original_rgb = rgb.permute(0, 2, 3, 1) if rgb.dim() == 4 and rgb.shape[1] == 3 else rgb
            color_gs_factor, color_drift_info = self.get_color_aware_guidance_adjustment(
                original_rgb, step_num
            )
            if color_gs_factor != 1.0:
                if isinstance(dynamic_gs, torch.Tensor):
                    dynamic_gs = dynamic_gs * color_gs_factor
                else:
                    dynamic_gs = dynamic_gs * color_gs_factor
                # 颜色感知调节日志
                if step_num % 100 == 0 and color_drift_info is not None:
                    threestudio.info(
                        f"[ColorAware] step={step_num} "
                        f"drift={color_drift_info['drift_score']:.4f} "
                        f"std_ratio={color_drift_info['std_ratio']:.3f} "
                        f"gs_factor={color_gs_factor:.3f}"
                    )

        noise_pred_teacher = self.get_eps_pretrain(
            latents_noisy,
            t,
            azimuth,
            dynamic_gs,
            image_camera_embeddings,
        )

        if self.cfg.weighting_strategy == "dreamfusion":
            w = (1.0 - self.alphas[t]).view(-1, 1, 1, 1)
        elif self.cfg.weighting_strategy == "uniform":
            w = 1.0
        elif self.cfg.weighting_strategy == "fantasia3d":
            w = (self.alphas[t] ** 0.5 * (1 - self.alphas[t])).view(-1, 1, 1, 1)
        else:
            raise ValueError(
                f"Unknown weighting strategy: {self.cfg.weighting_strategy}"
            )
        if self.cfg.guidance_type == "vsd":
            noise_pred_phi = self.get_eps_phi(
                latents_noisy=latents_noisy,
                t=t,
                image_camera_embeddings=image_camera_embeddings,
            )
            grad = w * (noise_pred_teacher - noise_pred_phi)
            target = (latents - grad).detach()
            loss_vsd = 0.5 * F.mse_loss(latents, target, reduction="sum") / batch_size
            if not torch.isfinite(loss_vsd):
                raise RuntimeError(
                    "loss_vsd has NaN/Inf values. Please check guidance scales and timestep range."
                )
            self._vsd_forward_step += 1
            loss_train_phi = None
            interval = max(int(self.cfg.vsd_lora_training_interval), 1)
            should_train_phi = (
                self.training
                and self.cfg.vsd_use_lora
                and self.vsd_lora_optimizer is not None
                and self._vsd_forward_step % interval == 0
            )
            if should_train_phi:
                loss_train_phi = self.train_phi_lora(
                    latents=latents,
                    elevation=elevation,
                    azimuth=azimuth,
                    camera_distances=camera_distances,
                )
                if not torch.isfinite(loss_train_phi):
                    raise RuntimeError(
                        "loss_train_phi has NaN/Inf values. Please reduce lora lr or adjust training interval."
                    )
            global_step = kwargs.get("global_step", None)
            if global_step is not None and int(global_step) % 50 == 0:
                log_msg = (
                    f"[VSD] step={int(global_step)} loss_vsd={float(loss_vsd.detach().item()):.6f} "
                    f"grad_norm={float(grad.norm().detach().item()):.6f}"
                )
                if loss_train_phi is not None:
                    log_msg += (
                        f" loss_train_phi={float(loss_train_phi.detach().item()):.6f}"
                    )
                threestudio.info(
                    log_msg
                )
            guidance_out = {
                "loss_sds": loss_vsd,
                "loss_vsd": loss_vsd,
                "grad_norm": grad.norm(),
                "timesteps": t,
                "min_step": self.min_step,
                "max_step": self.max_step,
            }
            if loss_train_phi is not None:
                guidance_out["loss_train_phi"] = loss_train_phi
            return guidance_out

        # default SDS path (unchanged behavior for non-VSD mode)
        grad = w * (noise_pred_teacher - noise)
        target = (latents - grad).detach()
        loss_sd = 0.5 * F.mse_loss(latents, target, reduction="sum") / batch_size

        return {
            "loss_sds": loss_sd,
            "grad_norm": grad.norm(),
        }

    def update_step(self, epoch: int, global_step: int, on_load_weights: bool = False):
        # clip grad for stable training as demonstrated in
        # Debiasing Scores and Prompts of 2D Diffusion for Robust Text-to-3D Generation
        # http://arxiv.org/abs/2303.15413
        if self.cfg.grad_clip is not None:
            self.grad_clip_val = C(self.cfg.grad_clip, epoch, global_step)

        self.min_step = int(
            self.num_train_timesteps * C(self.cfg.min_step_percent, epoch, global_step)
        )
        self.max_step = int(
            self.num_train_timesteps * C(self.cfg.max_step_percent, epoch, global_step)
        )
