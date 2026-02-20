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
        vsd_use_camera_condition: bool = True
        # camera condition type, in ["extrinsics", "mvp", "spherical"]
        vsd_camera_condition_type: Optional[str] = "extrinsics"
        # sds_threshold
        sds_threshold_start: float = 2.0
        sds_threshold_end: float = 8.0

    cfg: Config

    def configure(self) -> None:
        self.min_step: Optional[int] = None
        self.max_step: Optional[int] = None
        self.grad_clip_val: Optional[float] = None

        @dataclass
        class NonTrainableModules:
            pipe: Zero123Pipeline
            pipe_phi: Optional[Zero123Pipeline] = None

        self.weights_dtype = (
            torch.float16 if self.cfg.half_precision_weights else torch.float32
        )

        threestudio.info(f"Loading Zero123 ...")

        # Robust path: do not depend on cwd.
        extern_dir = Path(__file__).resolve().parents[3] / "extern"
        if extern_dir.exists() and str(extern_dir) not in sys.path:
            sys.path.insert(0, str(extern_dir))

        pipe_kwargs = {
            "safety_checker": None,
            "requires_safety_checker": False,
            "torch_dtype": self.weights_dtype,
            "trust_remote_code": True,
            "local_files_only": True,
        }
        pipe = Zero123Pipeline.from_pretrained(
            self.cfg.pretrained_model_name_or_path,
            **pipe_kwargs,
        ).to(self.device)
        self.prepare_pipe(pipe)

        threestudio.info(f"Loaded Stable Diffusion!")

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
        )

        # self.clip_image_embeddings and self.image_latents
        self.prepare_image_embeddings()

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
        if not os.path.exists(self.cfg.cond_image_path):
            raise RuntimeError(
                f"Condition image not found at {self.cfg.cond_image_path}"
            )
        image = Image.open(self.cfg.cond_image_path).convert("RGBA").resize((256, 256))
        image = (
            TF.to_tensor(image)
            .unsqueeze(0)
            .to(device=self.device, dtype=torch.float32)
        )
        # rgba -> rgb, apply white background
        image = image[:, :3] * image[:, 3:4] + (1 - image[:, 3:4])

        with torch.no_grad():
            self.clip_image_embeddings: Float[
                Tensor, "1 1 D"
            ] = self.extract_clip_image_embeddings(image)

            # encoded latents should be multiplied with vae.config.scaling_factor
            # but zero123 was not trained this way
            self.image_latents: Float[Tensor, "1 4 Hl Wl"] = (
                self.vae_encode(self.pipe.vae, image * 2.0 - 1.0, mode=True)
                / self.pipe.vae.config.scaling_factor
            )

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

    def adaptive_angle_scale(self, atimuth, min_value, max_value):
        atimuth_abs = torch.abs(atimuth)
        return min_value + (max_value - min_value) * (atimuth_abs / 180.0)

    # def get_dynamic_guidance_scale(
    #     self,
    #     diff,  # [B, C, H, W] = noise_pred_image - noise_pred_uncond
    #     azimuth,
    #     guidance_scale,
    #     visibility_map,  # [B, C, H, W]
    #     alpha=1.0, gamma=1.0, beta=0.5
    # ):
    #     B, C, H, W = diff.shape
    #
    #     device = diff.device
    #
    #     sobel_x = torch.tensor(
    #         [[[[1, 0, -1], [2, 0, -2], [1, 0, -1]]]],
    #         device=device, dtype=torch.float32
    #     ).repeat(C, 1, 1, 1)
    #     sobel_y = torch.tensor(
    #         [[[[1, 2, 1], [0, 0, 0], [-1, -2, -1]]]],
    #         device=device, dtype=torch.float32
    #     ).repeat(C, 1, 1, 1)
    #
    #     grad_x = torch.nn.functional.conv2d(
    #         diff, sobel_x, padding=1, groups=C
    #     )  # [B, C, H, W]
    #     grad_y = torch.nn.functional.conv2d(
    #         diff, sobel_y, padding=1, groups=C
    #     )  # [B, C, H, W]
    #     grad_norm = torch.sqrt(grad_x ** 2 + grad_y ** 2)  # [B, C, H, W]
    #
    #     def normalize_map(x: torch.Tensor) -> torch.Tensor:
    #         # x: [B, H, W]
    #         flat = x.view(B, -1)
    #         mn = flat.amin(dim=1, keepdim=True)
    #         mx = flat.amax(dim=1, keepdim=True)
    #         normed = (flat - mn) / (mx - mn + 1e-5)
    #         return normed.view(B, C, H, W)
    #
    #     grad_norm = normalize_map(grad_norm)
    #
    #     if visibility_map is not None:
    #         I = alpha * grad_norm + gamma * visibility_map
    #     else:
    #         I = alpha * grad_norm
    #     # * (1 + beta * I)
    #     dynamic_scale = (
    #         self.adaptive_angle_scale(azimuth, 5., guidance_scale).view(4, 1, 1, 1)
    #     )
    #
    #     return dynamic_scale

    def get_eps_pretrain(
        self,
        latents_noisy: Float[Tensor, "B 4 Hl Wl"],
        t: Int[Tensor, "B"],
        azimuth,
        guidance_scale,
        image_camera_embeddings: Float[Tensor, "B 1 D"],
        visibility_map: Optional[Float[Tensor, "..."]] = None,
        use_visibility_map=False,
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
        # if use_visibility_map:
        #     noise_pred = noise_pred_uncond + self.get_dynamic_guidance_scale(diff, azimuth, guidance_scale, visibility_map, alpha=1.0, beta=1.0, gamma=6.) * diff
        # else:
        # Allow external per-step / per-view guidance scale override.
        # guidance_scale can be float or tensor broadcastable to diff.
        gs = self.cfg.guidance_scale if guidance_scale is None else guidance_scale
        noise_pred = noise_pred_uncond + gs * diff

        return noise_pred

    def forward(
        self,
        rgb: Float[Tensor, "B H W C"],
        elevation: Float[Tensor, "B"],
        azimuth: Float[Tensor, "B"],
        camera_distances: Float[Tensor, "B"],
        visibility_map = None,
        guidance_scale = None,
        use_visibility_map=False,
        **kwargs,
    ):
        batch_size = rgb.shape[0]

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

        if visibility_map is not None:
            visibility_map = F.interpolate(visibility_map, size=latents.shape[-2:], mode='bilinear')

        noise_pred = self.get_eps_pretrain(
            latents_noisy,
            t,
            azimuth,
            guidance_scale,
            image_camera_embeddings,
            visibility_map,
            use_visibility_map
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
        # * (1. + 1. * visibility_map)
        grad = w * (noise_pred - noise)

        # reparameterization trick:
        # d(loss)/d(latents) = latents - target = latents - (latents - grad) = grad
        target = (latents - grad).detach()
        loss_sd = 0.5 * F.mse_loss(latents, target, reduction="sum") / batch_size

        guidance_out = {
            "loss_sds": loss_sd,
            "grad_norm": grad.norm(),
        }
        return guidance_out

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
