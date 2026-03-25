from contextlib import contextmanager
from dataclasses import dataclass, field
import clip, os
import random
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from diffusers import DDIMScheduler, UniPCMultistepScheduler, StableDiffusionPipeline, UNet2DConditionModel
from diffusers.utils.import_utils import is_xformers_available
from diffusers.utils.torch_utils import randn_tensor
from diffusers.models.attention import BasicTransformerBlock
from diffusers.loaders import AttnProcsLayers
from diffusers.models.attention_processor import LoRAAttnProcessor
from diffusers.models.embeddings import TimestepEmbedding
from tqdm import tqdm

import threestudio
from threestudio.models.prompt_processors.base import PromptProcessorOutput
from threestudio.utils.base import BaseObject
from threestudio.utils.misc import C, cleanup, parse_version
from threestudio.utils.ops import perpendicular_component
from threestudio.utils.typing import *

# 导入统一的调试工具
try:
    from ds3d_api.debug_utils import create_debug_print
    _debug_print = create_debug_print("sd_reference")
except ImportError:
    # 回退方案
    def _debug_print(msg: str) -> None:
        print(f"[DEBUG sd_reference] {msg}", file=sys.stderr, flush=True)


CFG, MODE = None, None
strategy = 3


class ToWeightsDType(nn.Module):
    """Helper module to convert output to specified dtype."""

    def __init__(self, module: nn.Module, dtype: torch.dtype):
        super().__init__()
        self.module = module
        self.dtype = dtype

    def forward(self, x: Float[Tensor, "..."]) -> Float[Tensor, "..."]:
        return self.module(x).to(self.dtype)


def torch_dfs(model: torch.nn.Module):
    result = [model]
    for child in model.children():
        result += torch_dfs(child)
    return result

@threestudio.register("stable-diffusion-reference-guidance")
class StableDiffusionReferenceGuidance(BaseObject):
    @dataclass
    class Config(BaseObject.Config):
        pretrained_model_name_or_path: str = "runwayml/stable-diffusion-v1-5"
        # loss path switch: keep legacy SDS by default
        guidance_loss_type: str = "sds"  # one of ["sds", "vsd"]
        vsd_phi_model_name_or_path: Optional[str] = None
        vsd_guidance_scale_phi: float = 1.0

        # VSD LoRA training configuration
        vsd_use_lora: bool = True  # Enable LoRA for phi model
        vsd_lora_cfg_training: bool = True  # CFG training for LoRA
        vsd_lora_n_timestamp_samples: int = 1  # Number of timestamp samples for LoRA training
        vsd_lora_training_interval: int = 1  # Train LoRA every N forward steps
        vsd_lora_learning_rate: float = 1e-4  # LoRA learning rate

        # VSD camera condition configuration
        vsd_use_camera_condition: bool = True  # Enable camera conditioning
        vsd_camera_condition_type: str = "extrinsics"  # one of ["extrinsics", "mvp", "spherical"]
        enable_memory_efficient_attention: bool = False
        enable_sequential_cpu_offload: bool = False
        enable_attention_slicing: bool = False
        enable_channels_last_format: bool = False
        guidance_scale: float = 7.0
        grad_clip: Optional[
            Any
        ] = None  # field(default_factory=lambda: [0, 2.0, 8.0, 1000])
        half_precision_weights: bool = True

        weighting_strategy: str = "sds"

        min_step_percent: float = 0.02
        max_step_percent: float = 0.98
        max_step_percent_annealed: float = 0.5
        anneal_start_step: Optional[int] = None

        token_merging: bool = False
        token_merging_params: Optional[dict] = field(default_factory=dict)

        view_dependent_prompting: bool = True

        do_classifier_free_guidance: bool = True
        attention_auto_machine_weight: float = 1.0
        style_fidelity: float = 0.0
        reference_attn: bool = True

        # sds threshold
        sds_threshold_start: float = 2.0
        sds_threshold_end: float = 8.0

        # 动态 guidance scale 三角函数缩放参数（专利方法）
        # beta < 1: 前期增长快，后期平缓（推荐，避免背部 guidance scale 过高）
        # beta = 1: 标准 sin 曲线
        # beta > 1: 前期增长慢，后期加速
        dynamic_scale_beta: float = 0.6

        # CLIP相似度动态调节参数（专利方法）
        clip_dynamic_alpha: float = 5.0  # CLIP变化率的缩放系数
        clip_dynamic_beta: float = 10.0  # 对数函数的缩放系数
        clip_sliding_window: int = 10  # 滑动窗口大小

        # 时间步退火参数
        timestep_anneal_start: int = 5000  # 开始退火的步数
        timestep_anneal_end: int = 15000  # 退火完成的步数
        guidance_scale_min_ratio: float = 0.5  # 退火后的最小比例

    cfg: Config

    def configure(self) -> None:
        _debug_print(f"开始配置StableDiffusionReferenceGuidance")
        _debug_print(f"配置: pretrained_model={self.cfg.pretrained_model_name_or_path}")
        _debug_print(f"配置: guidance_loss_type={self.cfg.guidance_loss_type}, guidance_scale={self.cfg.guidance_scale}")
        _debug_print(f"配置: half_precision={self.cfg.half_precision_weights}")

        threestudio.info(f"Loading Stable Diffusion ...")

        self.weights_dtype = (
            torch.float16 if self.cfg.half_precision_weights else torch.float32
        )
        _debug_print(f"权重数据类型: {self.weights_dtype}")

        pipe_kwargs = {
            "tokenizer": None,
            "safety_checker": None,
            "feature_extractor": None,
            "requires_safety_checker": False,
            "torch_dtype": self.weights_dtype,
            "local_files_only": True,
        }

        _debug_print(f"从本地加载SD模型: {self.cfg.pretrained_model_name_or_path}")
        try:
            self.pipe = StableDiffusionPipeline.from_pretrained(
                self.cfg.pretrained_model_name_or_path,
                **pipe_kwargs
            ).to(self.device)
            _debug_print("SD主模型加载成功")
        except Exception as e:
            _debug_print(f"SD模型加载失败: {e}")
            raise

        self.pipe_phi = None

        if self.cfg.enable_memory_efficient_attention:
            if parse_version(torch.__version__) >= parse_version("2"):
                threestudio.info(
                    "PyTorch2.0 uses memory efficient attention by default."
                )
                _debug_print("PyTorch2.0默认使用memory efficient attention")
            elif not is_xformers_available():
                threestudio.warn(
                    "xformers is not available, memory efficient attention is not enabled."
                )
                _debug_print("xformers不可用")
            else:
                self.pipe.enable_xformers_memory_efficient_attention()
                _debug_print("xformers memory efficient attention已启用")

        if self.cfg.enable_sequential_cpu_offload:
            self.pipe.enable_sequential_cpu_offload()
            _debug_print("sequential CPU offload已启用")

        if self.cfg.enable_attention_slicing:
            self.pipe.enable_attention_slicing(1)
            _debug_print("attention slicing已启用")

        if self.cfg.enable_channels_last_format:
            self.pipe.unet.to(memory_format=torch.channels_last)
            _debug_print("channels last format已启用")

        del self.pipe.text_encoder
        cleanup()
        _debug_print("text_encoder已删除，内存已清理")

        # if LoRA_path is not None:
        #     ...

        # Create model
        self.vae = self.pipe.vae.eval()
        self.unet = self.pipe.unet.eval()

        # freeze the network
        for p in self.vae.parameters():
            p.requires_grad_(False)
        for p in self.unet.parameters():
            p.requires_grad_(False)

        self.scheduler = DDIMScheduler.from_pretrained(
            self.cfg.pretrained_model_name_or_path,
            subfolder="scheduler",
            torch_dtype=self.weights_dtype,
            local_files_only=True,
        )
        if self.cfg.guidance_loss_type == "vsd":
            _debug_print("配置VSD模式...")
            phi_model = (
                self.cfg.vsd_phi_model_name_or_path
                if self.cfg.vsd_phi_model_name_or_path is not None
                else self.cfg.pretrained_model_name_or_path
            )
            _debug_print(f"VSD phi模型路径: {phi_model}")

            try:
                self.pipe_phi = StableDiffusionPipeline.from_pretrained(
                    phi_model,
                    **pipe_kwargs,
                ).to(self.device)
                _debug_print("VSD phi模型加载成功")
            except Exception as e:
                _debug_print(f"VSD phi模型加载失败: {e}")
                raise

            del self.pipe_phi.text_encoder
            cleanup()

            # Share VAE between teacher and phi to save memory
            self.pipe_phi.vae = self.vae
            self.unet_phi = self.pipe_phi.unet.eval()

            # Freeze base UNet parameters
            for p in self.unet_phi.parameters():
                p.requires_grad_(False)

            # VSD: Check if using single model (phi shares weights with teacher)
            self.vsd_single_model = (phi_model == self.cfg.pretrained_model_name_or_path)
            _debug_print(f"VSD single_model={self.vsd_single_model}")

            # Setup camera embedding for phi (if using camera condition)
            self.lora_layers: Optional[AttnProcsLayers] = None
            self.vsd_lora_optimizer: Optional[torch.optim.Optimizer] = None
            self._vsd_forward_step: int = 0

            if self.cfg.vsd_use_camera_condition:
                _debug_print("配置camera condition embedding...")
                # FIXME: hard-coded dims for SD 1.5 UNet
                self.camera_embedding = ToWeightsDType(
                    TimestepEmbedding(16, 1280), self.weights_dtype
                ).to(self.device)
                self.unet_phi.class_embedding = self.camera_embedding

            # Setup LoRA layers for phi
            if self.cfg.vsd_use_lora:
                _debug_print("配置VSD LoRA层...")
                lora_attn_procs = {}
                for name in self.unet_phi.attn_processors.keys():
                    cross_attention_dim = (
                        None
                        if name.endswith("attn1.processor")
                        else self.unet_phi.config.cross_attention_dim
                    )
                    if name.startswith("mid_block"):
                        hidden_size = self.unet_phi.config.block_out_channels[-1]
                    elif name.startswith("up_blocks"):
                        block_id = int(name[len("up_blocks.")])
                        hidden_size = list(
                            reversed(self.unet_phi.config.block_out_channels)
                        )[block_id]
                    elif name.startswith("down_blocks"):
                        block_id = int(name[len("down_blocks.")])
                        hidden_size = self.unet_phi.config.block_out_channels[block_id]
                    else:
                        continue

                    lora_attn_procs[name] = LoRAAttnProcessor(
                        hidden_size=hidden_size,
                        cross_attention_dim=cross_attention_dim,
                    )

                self.unet_phi.set_attn_processor(lora_attn_procs)
                self.lora_layers = AttnProcsLayers(self.unet_phi.attn_processors).to(
                    self.device
                )
                self.lora_layers._load_state_dict_pre_hooks.clear()
                self.lora_layers._state_dict_hooks.clear()

                # Create LoRA optimizer
                self.vsd_lora_optimizer = torch.optim.Adam(
                    self.lora_layers.parameters(),
                    lr=self.cfg.vsd_lora_learning_rate,
                    betas=(0.9, 0.99),
                    eps=1e-8,
                )
                lora_params = sum(p.numel() for p in self.lora_layers.parameters())
                _debug_print(f"VSD LoRA配置完成: {lora_params}个参数, lr={self.cfg.vsd_lora_learning_rate}")
                threestudio.info(
                    f"[VSD] LoRA enabled with {lora_params} parameters"
                )

            # Create scheduler for phi
            self.scheduler_phi = DDIMScheduler.from_pretrained(
                phi_model,
                subfolder="scheduler",
                torch_dtype=self.weights_dtype,
                local_files_only=True,
            )
            self.scheduler_phi.alphas_cumprod = self.scheduler_phi.alphas_cumprod.to(self.device)

            _debug_print(
                f"[VSD Mode] single_model={self.vsd_single_model}, "
                f"use_lora={self.cfg.vsd_use_lora}, "
                f"use_camera_condition={self.cfg.vsd_use_camera_condition}"
            )
            threestudio.info(
                f"[VSD Mode] single_model={self.vsd_single_model}, "
                f"use_lora={self.cfg.vsd_use_lora}, "
                f"use_camera_condition={self.cfg.vsd_use_camera_condition}"
            )

        self.num_train_timesteps = self.scheduler.config.num_train_timesteps

        self.min_step = int(self.num_train_timesteps * self.cfg.min_step_percent)
        self.max_step = int(self.num_train_timesteps * self.cfg.max_step_percent)
        self.scheduler.alphas_cumprod = self.scheduler.alphas_cumprod.to(self.device)

        self.aug = T.Compose([
            T.Resize((224, 224)),
            T.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
        ])
        self.text_latents = {}

        self.alphas: Float[Tensor, "..."] = self.scheduler.alphas_cumprod.to(
            self.device
        )

        self.grad_clip_val: Optional[float] = None

        # CLIP相似度历史记录（用于动态调节）
        self.clip_similarity_history: list = []
        self.current_clip_scale: float = 0.0

        ##### !!!! Modify self attention and group norm
        global CFG, MODE
        CFG = self.cfg
        MODE = "write"
        def inject_inner_forward(
            self,
            hidden_states: torch.FloatTensor,  # image latent
            attention_mask: Optional[torch.FloatTensor] = None,
            encoder_hidden_states: Optional[torch.FloatTensor] = None,  # text_emb
            encoder_attention_mask: Optional[torch.FloatTensor] = None,
            timestep: Optional[torch.LongTensor] = None,
            cross_attention_kwargs: Dict[str, Any] = None,
            class_labels: Optional[torch.LongTensor] = None,
        ):
            if self.use_ada_layer_norm:
                norm_hidden_states = self.norm1(hidden_states, timestep)
            elif self.use_ada_layer_norm_zero:
                norm_hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.norm1(
                    hidden_states, timestep, class_labels, hidden_dtype=hidden_states.dtype
                )
            else:
                norm_hidden_states = self.norm1(hidden_states).to(hidden_states.dtype)

            # 1. Self-Attention
            cross_attention_kwargs = cross_attention_kwargs if cross_attention_kwargs is not None else {}
            if MODE == "write":
                self.bank.append(norm_hidden_states.detach().clone())
                attn_output = self.attn1(
                    norm_hidden_states,
                    encoder_hidden_states=encoder_hidden_states if self.only_cross_attention else None,
                    attention_mask=attention_mask,
                    **cross_attention_kwargs,
                )
            if MODE == "read":
                if CFG.attention_auto_machine_weight > self.attn_weight:
                    attn_output_uc = self.attn1(
                        norm_hidden_states,
                        encoder_hidden_states=torch.cat([norm_hidden_states] + self.bank, dim=1),
                        attention_mask=torch.cat([attention_mask] * 2, dim=-1) if attention_mask is not None else attention_mask,
                        **cross_attention_kwargs,
                    )
                    attn_output_c = attn_output_uc.clone()
                    if CFG.do_classifier_free_guidance and CFG.style_fidelity > 0:
                        # Build unconditional mask dynamically for arbitrary batch sizes.
                        batch_twice = norm_hidden_states.shape[0]
                        uc_mask = torch.zeros(
                            batch_twice,
                            dtype=torch.bool,
                            device=norm_hidden_states.device,
                        )
                        uc_mask[batch_twice // 2:] = True
                        attn_output_c[uc_mask] = self.attn1(
                            norm_hidden_states[uc_mask],
                            encoder_hidden_states=norm_hidden_states[uc_mask],
                            attention_mask=attention_mask,
                            **cross_attention_kwargs,
                        )
                    attn_output = CFG.style_fidelity * attn_output_c + (1.0 - CFG.style_fidelity) * attn_output_uc
                    self.bank.clear()
                else:
                    attn_output = self.attn1(
                        norm_hidden_states,
                        encoder_hidden_states=encoder_hidden_states if self.only_cross_attention else None,
                        attention_mask=attention_mask,
                        **cross_attention_kwargs,
                    )
                    self.bank.clear()
            if self.use_ada_layer_norm_zero:
                attn_output = gate_msa.unsqueeze(1) * attn_output
            hidden_states = attn_output + hidden_states

            # 2. Cross-Attention
            if self.attn2 is not None:
                norm_hidden_states = (
                    self.norm2(hidden_states, timestep) if self.use_ada_layer_norm else self.norm2(hidden_states)
                )

                attn_output = self.attn2(
                    norm_hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    attention_mask=encoder_attention_mask,
                    **cross_attention_kwargs,
                )
                hidden_states = attn_output + hidden_states

            # 3. Feed-forward
            norm_hidden_states = self.norm3(hidden_states)

            if self.use_ada_layer_norm_zero:
                norm_hidden_states = norm_hidden_states * (1 + scale_mlp[:, None]) + shift_mlp[:, None]

            ff_output = self.ff(norm_hidden_states)

            if self.use_ada_layer_norm_zero:
                ff_output = gate_mlp.unsqueeze(1) * ff_output

            hidden_states = ff_output + hidden_states

            return hidden_states

        attn_modules = [module for module in torch_dfs(self.pipe.unet) if isinstance(module, BasicTransformerBlock)]
        attn_modules = sorted(attn_modules, key=lambda x: -x.norm1.normalized_shape[0])

        for i, module in enumerate(attn_modules):
            module._original_inner_forward = module.forward
            module.forward = inject_inner_forward.__get__(module, BasicTransformerBlock)
            module.bank = []
            module.attn_weight = float(i) / float(len(attn_modules))

        threestudio.info(f"Loaded Stable Diffusion!")

    @torch.cuda.amp.autocast(enabled=False)
    def forward_unet(
        self,
        latents: Float[Tensor, "..."],
        t: Float[Tensor, "..."],
        encoder_hidden_states: Float[Tensor, "..."],
        attention_mask=None,
    ) -> Float[Tensor, "..."]:
        input_dtype = latents.dtype
        return self.unet(
            latents.to(self.weights_dtype),
            t.to(self.weights_dtype),
            encoder_hidden_states=encoder_hidden_states.to(self.weights_dtype),
            return_dict=False,
            attention_mask=attention_mask,
        )[0].to(input_dtype)

    @torch.cuda.amp.autocast(enabled=False)
    def encode_images(
        self, imgs: Float[Tensor, "B 3 512 512"]
    ) -> Float[Tensor, "B 4 64 64"]:
        input_dtype = imgs.dtype
        imgs = imgs * 2.0 - 1.0
        posterior = self.vae.encode(imgs.to(self.weights_dtype)).latent_dist
        latents = posterior.sample() * self.vae.config.scaling_factor
        return latents.to(input_dtype)

    @torch.cuda.amp.autocast(enabled=False)
    def decode_latents(
        self,
        latents: Float[Tensor, "B 4 H W"],
    ) -> Float[Tensor, "B 3 512 512"]:
        input_dtype = latents.dtype
        latents = 1 / self.vae.config.scaling_factor * latents
        image = self.vae.decode(latents.to(self.weights_dtype)).sample
        image = (image * 0.5 + 0.5).clamp(0, 1)
        return image.to(input_dtype)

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

    def compute_clip_dynamic_scale(self, clip_similarity: float) -> float:
        """
        基于CLIP相似度的动态引导尺度调节（专利方法）

        公式: λ_CLIP^k = λ_min + α · ln(1 + β · ReLU(ΔS_CLIP))

        核心思想：
        - 当模型生成质量提升较快时，适当增强引导以加速收敛
        - 当提升放缓或趋于稳定时，通过对数函数平滑引导力度，防止过拟合

        Args:
            clip_similarity: 当前迭代的CLIP相似度

        Returns:
            float: CLIP动态调节的guidance scale增量
        """
        # 添加到历史记录
        self.clip_similarity_history.append(clip_similarity)

        # 保持滑动窗口大小
        window_size = self.cfg.clip_sliding_window
        if len(self.clip_similarity_history) > window_size:
            self.clip_similarity_history = self.clip_similarity_history[-window_size:]

        # 计算滑动窗口内的平均相似度变化率
        if len(self.clip_similarity_history) < 2:
            return 0.0

        # 计算变化率 ΔS_CLIP
        delta_sum = 0.0
        for i in range(1, len(self.clip_similarity_history)):
            delta_sum += self.clip_similarity_history[i] - self.clip_similarity_history[i - 1]
        delta_s_clip = delta_sum / (len(self.clip_similarity_history) - 1)

        # 使用对数映射计算动态scale
        # λ_CLIP = α · ln(1 + β · ReLU(ΔS_CLIP))
        # ReLU确保只有正向改进才增加scale
        alpha = self.cfg.clip_dynamic_alpha
        beta = self.cfg.clip_dynamic_beta

        # 使用ReLU防止负变化率
        delta_positive = max(0.0, delta_s_clip)

        # 对数函数软饱和，防止初期scale过大
        clip_scale = alpha * np.log(1 + beta * delta_positive)

        self.current_clip_scale = clip_scale
        return clip_scale

    def get_timestep_annealed_guidance_scale(self, base_scale: float, global_step: int) -> float:
        """
        时间步退火的guidance scale（提高训练稳定性）

        在训练后期逐渐降低guidance scale，避免过拟合和纹理失真

        Args:
            base_scale: 基础guidance scale
            global_step: 当前全局步数

        Returns:
            float: 退火后的guidance scale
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

    def _prepare_guidance_scale_batch(
        self,
        guidance_scale,
        expected_batch: int,
        device: torch.device,
    ) -> Float[Tensor, "B"]:
        """
        Normalize scalar / 1D / broadcast-shaped guidance_scale into a per-sample vector.
        """
        if isinstance(guidance_scale, torch.Tensor):
            gs = guidance_scale.to(device=device, dtype=torch.float32)
            if gs.ndim == 0:
                gs = gs.expand(expected_batch)
            else:
                gs = gs.reshape(gs.shape[0], -1)[:, 0]
        else:
            gs = torch.full(
                (expected_batch,),
                float(guidance_scale),
                device=device,
                dtype=torch.float32,
            )

        current_batch = gs.shape[0]
        if current_batch == expected_batch:
            return gs
        if expected_batch % current_batch == 0:
            return gs.repeat(expected_batch // current_batch)
        if current_batch % expected_batch == 0:
            return gs.view(expected_batch, current_batch // expected_batch).mean(dim=1)

        raise RuntimeError(
            f"Cannot align guidance scale batch {current_batch} to expected batch {expected_batch}"
        )


    def get_dynamic_guidance_scale(
        self,
        azimuth,
        guidance_scale,
        clip_similarity: float = 0.0,
        global_step: int = 0,
        use_clip_dynamic: bool = True,
        use_timestep_anneal: bool = True,
    ):
        """
        专利方法的动态guidance scale计算

        结合三个机制：
        1. 视角相关的三角函数缩放：λ(θ) = λ_min + α · sin^β(θ/2)
        2. CLIP相似度动态调节：λ_CLIP = α · ln(1 + β · ReLU(ΔS_CLIP))
        3. 时间步退火：后期降低guidance scale

        Args:
            azimuth: 方位角
            guidance_scale: 基础guidance scale
            clip_similarity: 当前CLIP相似度
            global_step: 全局训练步数
            use_clip_dynamic: 是否使用CLIP动态调节
            use_timestep_anneal: 是否使用时间步退火

        Returns:
            动态调整后的guidance scale
        """
        device = azimuth.device

        # 1. 视角相关的三角函数缩放（专利核心）
        # 使用较低的min_value避免正面过拟合，使用合理的max_value避免背部变黑
        min_gs = 7.0  # 正面最小guidance scale
        max_gs = self._prepare_guidance_scale_batch(
            guidance_scale, azimuth.shape[0], device
        )  # 背面最大guidance scale

        angle_scale = self.adaptive_angle_scale(
            azimuth, min_gs, max_gs, beta=self.cfg.dynamic_scale_beta
        )

        # 2. CLIP相似度动态调节（可选）
        clip_scale = 0.0
        if use_clip_dynamic and clip_similarity > 0:
            clip_scale = self.compute_clip_dynamic_scale(clip_similarity)

        # 3. 时间步退火（可选）
        base_scale = angle_scale + clip_scale
        if use_timestep_anneal and global_step > 0:
            # 对每个样本分别应用退火
            annealed_scale = torch.tensor([
                self.get_timestep_annealed_guidance_scale(bs.item(), global_step)
                for bs in base_scale
            ], device=device)
        else:
            annealed_scale = base_scale

        return annealed_scale

    def get_camera_condition(
        self,
        elevation: Float[Tensor, "B"],
        azimuth: Float[Tensor, "B"],
        camera_distances: Float[Tensor, "B"],
        mvp_mtx: Optional[Float[Tensor, "B 4 4"]] = None,
        c2w: Optional[Float[Tensor, "B 4 4"]] = None,
    ) -> Float[Tensor, "B 16"]:
        """
        Encode camera pose for VSD phi model conditioning.

        Args:
            elevation: Elevation angles in degrees
            azimuth: Azimuth angles in degrees
            camera_distances: Camera distances
            mvp_mtx: Model-view-projection matrix (optional)
            c2w: Camera-to-world matrix (optional)

        Returns:
            Camera condition tensor of shape [B, 16]
        """
        batch_size = elevation.shape[0]

        if self.cfg.vsd_camera_condition_type == "extrinsics" and c2w is not None:
            # Use camera extrinsics (c2w matrix flattened)
            camera_condition = c2w.view(batch_size, -1)
        elif self.cfg.vsd_camera_condition_type == "mvp" and mvp_mtx is not None:
            # Use MVP matrix flattened
            camera_condition = mvp_mtx.view(batch_size, -1)
        elif self.cfg.vsd_camera_condition_type == "spherical":
            # Use spherical coordinates (elevation, azimuth, distance)
            camera_condition = torch.stack(
                [
                    torch.deg2rad(elevation),
                    torch.deg2rad(azimuth),
                    camera_distances,
                    torch.zeros_like(elevation),
                ],
                dim=-1,
            )
            # Pad to 16 dims for compatibility with class_embedding
            camera_condition = F.pad(camera_condition, (0, 12))
        else:
            # Fallback: use elevation and azimuth only
            camera_condition = torch.stack(
                [
                    torch.deg2rad(elevation),
                    torch.deg2rad(azimuth),
                    camera_distances,
                    torch.zeros_like(elevation),
                ],
                dim=-1,
            )
            camera_condition = F.pad(camera_condition, (0, 12))

        return camera_condition

    @contextmanager
    def disable_unet_class_embedding(self, unet: UNet2DConditionModel):
        """Temporarily disable class_embedding for teacher model."""
        class_embedding = getattr(unet, "class_embedding", None)
        try:
            if class_embedding is not None:
                unet.class_embedding = None
            yield unet
        finally:
            if class_embedding is not None:
                unet.class_embedding = class_embedding

    def train_phi_lora(
        self,
        latents: Float[Tensor, "B 4 64 64"],
        text_embeddings: Float[Tensor, "BB 77 768"],
        camera_condition: Float[Tensor, "B 16"],
    ) -> Optional[Float[Tensor, ""]]:
        """
        Train phi LoRA layers with online learning.

        This implements the VSD phi training where the LoRA layers learn to
        estimate the distribution of rendered images.

        Args:
            latents: Encoded image latents [B, 4, 64, 64]
            text_embeddings: Text embeddings for conditioning [B*2, 77, 768]
            camera_condition: Camera condition tensor [B, 16]

        Returns:
            LoRA training loss or None if not training
        """
        if self.lora_layers is None or self.vsd_lora_optimizer is None:
            return None

        B = latents.shape[0]

        # Repeat latents for multiple timestamp samples
        latents_train = latents.detach().repeat(
            self.cfg.vsd_lora_n_timestamp_samples, 1, 1, 1
        )
        n_batch = latents_train.shape[0]

        # Sample timesteps uniformly from full range
        t = torch.randint(
            0,
            self.scheduler_phi.config.num_train_timesteps,
            [n_batch],
            dtype=torch.long,
            device=self.device,
        )

        # Add noise
        noise = torch.randn_like(latents_train)
        latents_noisy = self.scheduler_phi.add_noise(latents_train, noise, t)

        # Prepare camera condition for training
        camera_condition_train = camera_condition.repeat(
            self.cfg.vsd_lora_n_timestamp_samples, 1
        )

        # CFG training: randomly zero out camera condition
        if self.cfg.vsd_lora_cfg_training and random.random() < 0.1:
            camera_condition_train = torch.zeros_like(camera_condition_train)

        # Get conditional text embeddings (view-independent for phi)
        text_embeddings_cond, _ = text_embeddings.chunk(2)
        text_embeddings_train = text_embeddings_cond.repeat(
            self.cfg.vsd_lora_n_timestamp_samples, 1, 1
        )

        # Forward pass through phi UNet with LoRA enabled
        noise_pred = self.unet_phi(
            latents_noisy.to(self.weights_dtype),
            t.to(self.weights_dtype),
            encoder_hidden_states=text_embeddings_train.to(self.weights_dtype),
            class_labels=camera_condition_train.to(self.weights_dtype),
            cross_attention_kwargs={"scale": 1.0},  # Enable LoRA
            return_dict=False,
        )[0].to(latents_train.dtype)

        # Handle v-prediction if needed
        if self.scheduler_phi.config.prediction_type == "epsilon":
            target = noise
        elif self.scheduler_phi.config.prediction_type == "v_prediction":
            target = self.scheduler_phi.get_velocity(latents_train, noise, t)
        else:
            raise ValueError(
                f"Unknown prediction type {self.scheduler_phi.config.prediction_type}"
            )

        # Compute loss and update LoRA
        loss_lora = F.mse_loss(noise_pred.float(), target.float(), reduction="mean")

        self.vsd_lora_optimizer.zero_grad(set_to_none=True)
        loss_lora.backward()
        self.vsd_lora_optimizer.step()

        return loss_lora.detach()

    def compute_grad_sds(
        self,
        latents: Float[Tensor, "B 4 64 64"],
        ref_image_latents: Float[Tensor, "B 4 64 64"],
        t: Int[Tensor, "B"],
        azimuth,
        guidance_scale,
        text_embeddings,
        # clip condition
        with_clip_loss,
        clip_model,
        ref_rgb,
        text_z,
        # 训练稳定性参数
        clip_similarity: float = 0.0,
        global_step: int = 0,
        use_dynamic_scale: bool = True,
    ):
        global MODE
        _debug_print(f"compute_grad_sds input shapes: latents={latents.shape}, ref_image_latents={ref_image_latents.shape}, azimuth={azimuth.shape}, text_embeddings={text_embeddings.shape}")
        with torch.no_grad():
            # add noise
            noise = randn_tensor(ref_image_latents.shape, device=self.device, dtype=ref_image_latents.dtype)
            latents_noisy = self.scheduler.add_noise(latents, noise, t)
            ref_xt = self.scheduler.add_noise(ref_image_latents, noise, t)

            # reference
            ref_xt = torch.cat([ref_xt] * 2)
            t_twice = torch.cat([t] * 2)
            ref_xt = self.scheduler.scale_model_input(ref_xt, t_twice)
            MODE = "write"
            self.unet(
                ref_xt.to(self.weights_dtype),
                t_twice.to(self.weights_dtype),
                encoder_hidden_states=text_embeddings.to(self.weights_dtype),
                return_dict=False,
            )

            # pred noise
            latent_model_input = torch.cat([latents_noisy] * 2, dim=0)
            MODE = "read"
            noise_pred = self.forward_unet(
                latent_model_input,
                t_twice,
                encoder_hidden_states=text_embeddings,
            )

        # perform guidance
        noise_pred_text, noise_pred_uncond = noise_pred.chunk(2)

        diff = noise_pred_text - noise_pred_uncond
        fixed_gs = self._prepare_guidance_scale_batch(
            guidance_scale, diff.shape[0], diff.device
        ).view(-1, 1, 1, 1)
        if use_dynamic_scale:
            # 使用专利方法的动态guidance scale
            _debug_print(f"compute_grad_sds shapes: noise_pred_text={noise_pred_text.shape}, azimuth={azimuth.shape}, latents={latents.shape}")
            dynamic_gs = self.get_dynamic_guidance_scale(
                azimuth, guidance_scale,
                clip_similarity=clip_similarity,
                global_step=global_step,
            )
            dynamic_gs = self._prepare_guidance_scale_batch(
                dynamic_gs, diff.shape[0], diff.device
            )
            _debug_print(f"dynamic_gs shape: {dynamic_gs.shape}, diff shape: {diff.shape}")

            # 确保dynamic_gs的batch size与diff匹配
            expected_batch = diff.shape[0]
            gs_batch = dynamic_gs.shape[0]
            if gs_batch != expected_batch:
                if expected_batch % gs_batch == 0:
                    # 扩展dynamic_gs以匹配（每个azimuth对应多个latents）
                    repeat_factor = expected_batch // gs_batch
                    dynamic_gs = dynamic_gs.repeat(repeat_factor)
                    _debug_print(f"Expanded dynamic_gs from {gs_batch} to {dynamic_gs.shape[0]} to match diff batch {expected_batch}")
                    noise_pred = noise_pred_text + dynamic_gs.view(-1, 1, 1, 1) * diff
                elif gs_batch % expected_batch == 0:
                    # 收缩dynamic_gs以匹配（多个azimuth对应同一个latent）
                    shrink_factor = gs_batch // expected_batch
                    # 通过平均来收缩
                    dynamic_gs = dynamic_gs.view(expected_batch, shrink_factor).mean(dim=1)
                    _debug_print(f"Shrunk dynamic_gs from {gs_batch} to {dynamic_gs.shape[0]} to match diff batch {expected_batch}")
                    noise_pred = noise_pred_text + dynamic_gs.view(-1, 1, 1, 1) * diff
                else:
                    # 如果不能整除，使用默认guidance_scale作为fallback
                    _debug_print(f"Warning: Cannot align dynamic_gs (batch {gs_batch}) with diff (batch {expected_batch}), using fixed guidance_scale={guidance_scale}")
                    noise_pred = noise_pred_text + fixed_gs * diff
            else:
                noise_pred = noise_pred_text + dynamic_gs.view(-1, 1, 1, 1) * diff
        else:
            noise_pred = noise_pred_text + fixed_gs * diff

        if with_clip_loss:
            grad = torch.zeros_like(noise_pred)
            # 计算每个样本的时间条件 mask & (azimuth.abs() < 30)
            mask_clip = (t / self.num_train_timesteps <= 0.3)
            indices_clip = mask_clip.nonzero(as_tuple=True)[0]
            indices_else = (~mask_clip).nonzero(as_tuple=True)[0]

            for i in indices_clip:
                self.scheduler.set_timesteps(self.num_train_timesteps, device=self.device)
                latents_denoised = self.scheduler.step(
                    noise_pred[i].unsqueeze(0),
                    t[i].unsqueeze(0),
                    latents_noisy[i].unsqueeze(0)
                )['prev_sample']
                imgs = self.decode_latents(latents_denoised.type(self.weights_dtype))
                clip_loss = self.img_clip_loss(clip_model, imgs, ref_rgb)
                text_clip_loss = self.img_text_clip_loss(clip_model, imgs, text_z[i])
                grad[i] = 1. * (clip_loss + text_clip_loss)

            if indices_else.numel() > 0:
                t_else = t[indices_else]
                if self.cfg.weighting_strategy == "sds":
                    w = (1 - self.alphas[t_else]).view(-1, 1, 1, 1)
                elif self.cfg.weighting_strategy == "uniform":
                    w = 1
                elif self.cfg.weighting_strategy == "fantasia3d":
                    w = (self.alphas[t_else] ** 0.5 * (1 - self.alphas[t_else])).view(-1, 1, 1, 1)
                else:
                    raise ValueError(f"Unknown weighting strategy: {self.cfg.weighting_strategy}")
                grad[indices_else] = w * (noise_pred[indices_else] - noise[indices_else])
        else:
            if self.cfg.weighting_strategy == "sds":
                # w(t), sigma_t^2
                w = (1 - self.alphas[t]).view(-1, 1, 1, 1)
            elif self.cfg.weighting_strategy == "uniform":
                w = 1
            elif self.cfg.weighting_strategy == "fantasia3d":
                w = (self.alphas[t] ** 0.5 * (1 - self.alphas[t])).view(-1, 1, 1, 1)
            else:
                raise ValueError(
                    f"Unknown weighting strategy: {self.cfg.weighting_strategy}"
                )

            grad = w * (noise_pred - noise)

        return grad

    def compute_grad_vsd(
        self,
        latents: Float[Tensor, "B 4 64 64"],
        ref_image_latents: Float[Tensor, "B 4 64 64"],
        t: Int[Tensor, "B"],
        text_embeddings,
        camera_condition: Optional[Float[Tensor, "B 16"]] = None,
    ):
        """
        Compute VSD gradient: grad = w * (eps_teacher - eps_phi)

        Args:
            latents: Rendered image latents
            ref_image_latents: Reference image latents
            t: Timesteps
            text_embeddings: Text embeddings for conditioning
            camera_condition: Camera condition for phi model (optional)

        Returns:
            VSD gradient tensor
        """
        if self.pipe_phi is None:
            raise RuntimeError("VSD is enabled but phi pipeline is not initialized.")

        B = latents.shape[0]

        with torch.no_grad():
            noise = randn_tensor(
                ref_image_latents.shape,
                device=self.device,
                dtype=ref_image_latents.dtype,
            )
            latents_noisy = self.scheduler.add_noise(latents, noise, t)
            ref_xt = self.scheduler.add_noise(ref_image_latents, noise, t)

            # Teacher path with reference attention
            ref_xt_teacher = torch.cat([ref_xt] * 2)
            t_twice = torch.cat([t] * 2)
            ref_xt_teacher = self.scheduler.scale_model_input(ref_xt_teacher, t_twice)
            global MODE
            MODE = "write"
            self.unet(
                ref_xt_teacher.to(self.weights_dtype),
                t_twice.to(self.weights_dtype),
                encoder_hidden_states=text_embeddings.to(self.weights_dtype),
                return_dict=False,
            )

            latent_model_input_teacher = torch.cat([latents_noisy] * 2, dim=0)
            MODE = "read"
            noise_pred_teacher = self.forward_unet(
                latent_model_input_teacher,
                t_twice,
                encoder_hidden_states=text_embeddings,
            )
            noise_pred_text, noise_pred_uncond = noise_pred_teacher.chunk(2)
            eps_teacher = noise_pred_uncond + self.cfg.guidance_scale * (
                noise_pred_text - noise_pred_uncond
            )

            # Phi path with camera condition and LoRA
            latent_model_input_phi = torch.cat([latents_noisy] * 2, dim=0)

            # Prepare camera condition for phi (CFG format: [cond, uncond])
            if self.cfg.vsd_use_camera_condition and camera_condition is not None:
                class_labels_phi = torch.cat(
                    [
                        camera_condition,
                        torch.zeros_like(camera_condition),
                    ],
                    dim=0,
                )
            else:
                class_labels_phi = None

            # Use view-independent text embeddings for phi (like threestudio)
            text_embeddings_cond, _ = text_embeddings.chunk(2)
            text_embeddings_phi = torch.cat([text_embeddings_cond] * 2, dim=0)

            # Determine LoRA scale based on single_model setting
            lora_scale = 0.0 if self.vsd_single_model else 1.0

            noise_pred_phi_raw = self.unet_phi(
                latent_model_input_phi.to(self.weights_dtype),
                t_twice.to(self.weights_dtype),
                encoder_hidden_states=text_embeddings_phi.to(self.weights_dtype),
                class_labels=class_labels_phi.to(self.weights_dtype) if class_labels_phi is not None else None,
                cross_attention_kwargs={"scale": lora_scale},
                return_dict=False,
            )[0].to(latents_noisy.dtype)

            noise_pred_phi_camera, noise_pred_phi_uncond = noise_pred_phi_raw.chunk(2)

            # Handle v-prediction for phi (like threestudio)
            eps_phi_raw = noise_pred_phi_camera  # default
            if self.scheduler_phi.config.prediction_type == "v_prediction":
                alphas_cumprod_phi = self.scheduler_phi.alphas_cumprod.to(
                    device=latents_noisy.device, dtype=latents_noisy.dtype
                )
                alpha_t = alphas_cumprod[t] ** 0.5
                sigma_t = (1 - alphas_cumprod[t]) ** 0.5
                # Convert v-prediction to epsilon: eps = (z_t - alpha * v) / sigma
                eps_phi_raw = latent_model_input_phi.chunk(2)[0] * sigma_t.view(-1, 1, 1, 1) + noise_pred_phi_camera * alpha_t.view(-1, 1, 1, 1)

            eps_phi_raw_uncond = noise_pred_phi_uncond
            if self.scheduler_phi.config.prediction_type == "v_prediction":
                # Also convert uncond
                eps_phi_raw_uncond = latent_model_input_phi.chunk(2)[1] * sigma_t.view(-1, 1, 1, 1) + noise_pred_phi_uncond * alpha_t.view(-1, 1, 1, 1)

            eps_phi = eps_phi_raw_uncond + self.cfg.vsd_guidance_scale_phi * (
                eps_phi_raw - eps_phi_raw_uncond
            )

        # Compute weighting
        if self.cfg.weighting_strategy == "sds":
            w = (1 - self.alphas[t]).view(-1, 1, 1, 1)
        elif self.cfg.weighting_strategy == "uniform":
            w = 1
        elif self.cfg.weighting_strategy == "fantasia3d":
            w = (self.alphas[t] ** 0.5 * (1 - self.alphas[t])).view(-1, 1, 1, 1)
        else:
            raise ValueError(f"Unknown weighting strategy: {self.cfg.weighting_strategy}")

        # VSD gradient: w * (teacher - phi)
        grad = w * (eps_teacher - eps_phi)
        return grad

    def __call__(
        self,
        rgb: Float[Tensor, "B H W C"],
        ref_image: Float[Tensor, "B H W C"],
        prompt_utils,
        elevation: Float[Tensor, "B"],
        azimuth: Float[Tensor, "B"],
        camera_distances: Float[Tensor, "B"],
        with_clip_loss,
        clip_model,
        text_z,
        guidance_scale,
        clip_similarity: float = 0.0,
        global_step: int = 0,
        use_dynamic_scale: bool = True,
        mvp_mtx: Optional[Float[Tensor, "B 4 4"]] = None,
        c2w: Optional[Float[Tensor, "B 4 4"]] = None,
        **kwargs,
    ):
        batch_size = rgb.shape[0]
        _debug_print(f"__call__ batch sizes: rgb={rgb.shape}, azimuth={azimuth.shape}, ref_image={ref_image.shape}")

        # 每100步输出一次调试信息
        if global_step % 100 == 0:
            _debug_print(f"__call__: step={global_step}, batch_size={batch_size}")
            _debug_print(f"  azimuth_mean={float(azimuth.mean().detach().item()):.1f}°, elevation_mean={float(elevation.mean().detach().item()):.1f}°")
            _debug_print(f"  guidance_loss_type={self.cfg.guidance_loss_type}, guidance_scale={guidance_scale}")

        rgb_BCHW = rgb.permute(0, 3, 1, 2)
        ref_image = ref_image.permute(0, 3, 1, 2) # BHWC --> BCHW, range[0, 1]
        # encode image into latents with vae
        latents = self.encode_images(rgb_BCHW)

        # Prepare reference latent variables
        ref_image_encoded = self.encode_images(ref_image)
        ref_batch = ref_image_encoded.shape[0]
        _debug_print(f"ref_image_encoded shape: {ref_image_encoded.shape}, batch_size={batch_size}")
        if ref_batch == batch_size:
            # ref_image已经有正确的batch size，不需要repeat
            ref_image_latents = ref_image_encoded
        elif ref_batch == 1:
            # ref_image是单个图像，需要repeat
            ref_image_latents = ref_image_encoded.repeat(batch_size, 1, 1, 1)
        else:
            # ref_image的batch与rgb不匹配，尝试调整
            if batch_size % ref_batch == 0:
                repeat_factor = batch_size // ref_batch
                ref_image_latents = ref_image_encoded.repeat(repeat_factor, 1, 1, 1)
                _debug_print(f"Warning: ref_image batch ({ref_batch}) != rgb batch ({batch_size}), repeating by factor {repeat_factor}")
            else:
                # 无法调整，使用第一个样本repeat
                ref_image_latents = ref_image_encoded[0:1].repeat(batch_size, 1, 1, 1)
                _debug_print(f"Warning: ref_image batch ({ref_batch}) != rgb batch ({batch_size}), using first sample only")

        t = torch.randint(
            self.min_step,
            self.max_step + 1,
            [batch_size],
            dtype=torch.long,
            device=self.device,
        )

        text_embeddings = prompt_utils.get_text_embeddings(
            elevation, azimuth, camera_distances, self.cfg.view_dependent_prompting
        )

        if self.cfg.guidance_loss_type == "vsd":
            # Compute camera condition for VSD phi
            camera_condition = None
            if self.cfg.vsd_use_camera_condition:
                camera_condition = self.get_camera_condition(
                    elevation, azimuth, camera_distances,
                    mvp_mtx=mvp_mtx, c2w=c2w,
                )

            grad = self.compute_grad_vsd(
                latents=latents,
                ref_image_latents=ref_image_latents,
                t=t,
                text_embeddings=text_embeddings,
                camera_condition=camera_condition,
            )

            # Train phi LoRA (online learning)
            loss_train_phi = None
            if self.cfg.vsd_use_lora:
                self._vsd_forward_step += 1
                interval = max(int(self.cfg.vsd_lora_training_interval), 1)
                should_train = (
                    self.training
                    and self.lora_layers is not None
                    and self._vsd_forward_step % interval == 0
                )
                if should_train and camera_condition is not None:
                    loss_train_phi = self.train_phi_lora(
                        latents=latents,
                        text_embeddings=text_embeddings,
                        camera_condition=camera_condition,
                    )
                    if global_step % 100 == 0 and loss_train_phi is not None:
                        _debug_print(f"  VSD LoRA训练: loss_train_phi={float(loss_train_phi.item()):.6f}")
        else:
            grad = self.compute_grad_sds(
                latents,
                ref_image_latents,
                t,
                azimuth,
                guidance_scale,
                text_embeddings,
                with_clip_loss,
                clip_model,
                ref_image,
                text_z,
                clip_similarity=clip_similarity,
                global_step=global_step,
                use_dynamic_scale=use_dynamic_scale,
            )

        #
        grad = torch.nan_to_num(grad)

        # loss = SpecifyGradient.apply(latents, grad)
        # SpecifyGradient is not straghtforward, use a reparameterization trick instead
        target = (latents - grad).detach()
        # d(loss)/d(latents) = latents - target = latents - (latents - grad) = grad
        loss_sds = 0.5 * F.mse_loss(latents, target, reduction="sum") / batch_size

        # 输出loss调试信息
        if global_step % 100 == 0:
            _debug_print(f"  loss_sds={float(loss_sds.item()):.6f}, grad_norm={float(grad.norm().item()):.6f}")

        guidance_out = {"loss_sds": loss_sds, "grad_norm": grad.norm()}
        if self.cfg.guidance_loss_type == "vsd":
            guidance_out["loss_vsd"] = loss_sds
            if loss_train_phi is not None:
                guidance_out["loss_train_phi"] = loss_train_phi

        return guidance_out

    def update_step(self, epoch: int, global_step: int, on_load_weights: bool = False):
        # clip grad for stable training as demonstrated in
        # Debiasing Scores and Prompts of 2D Diffusion for Robust Text-to-3D Generation
        # http://arxiv.org/abs/2303.15413
        if self.cfg.grad_clip is not None:
            self.grad_clip_val = C(self.cfg.grad_clip, epoch, global_step)

        # t annealing from ProlificDreamer
        if (
            self.cfg.anneal_start_step is not None
            and global_step > self.cfg.anneal_start_step
        ):
            self.max_step = int(
                self.num_train_timesteps * self.cfg.max_step_percent_annealed
            )
