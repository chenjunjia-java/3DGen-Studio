from dataclasses import dataclass, field
import clip, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from diffusers import DDIMScheduler, UniPCMultistepScheduler, StableDiffusionPipeline
from diffusers.utils.import_utils import is_xformers_available
from diffusers.utils.torch_utils import randn_tensor
from diffusers.models.attention import BasicTransformerBlock
from tqdm import tqdm

import threestudio
from threestudio.models.guidance.stable_diffusion_ddim_step import ddim_step
from threestudio.models.prompt_processors.base import PromptProcessorOutput
from threestudio.utils.base import BaseObject
from threestudio.utils.misc import C, cleanup, parse_version
from threestudio.utils.ops import perpendicular_component
from threestudio.utils.typing import *

CFG, MODE, uc_mask = None, None, None
strategy = 3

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

    cfg: Config

    def configure(self) -> None:
        threestudio.info(f"Loading Stable Diffusion ...")

        self.weights_dtype = (
            torch.float16 if self.cfg.half_precision_weights else torch.float32
        )

        pipe_kwargs = {
            "tokenizer": None,
            "safety_checker": None,
            "feature_extractor": None,
            "requires_safety_checker": False,
            "torch_dtype": self.weights_dtype,
            "local_files_only": True,
        }

        self.pipe = StableDiffusionPipeline.from_pretrained(
            self.cfg.pretrained_model_name_or_path,
            **pipe_kwargs
        ).to(self.device)

        if self.cfg.enable_memory_efficient_attention:
            if parse_version(torch.__version__) >= parse_version("2"):
                threestudio.info(
                    "PyTorch2.0 uses memory efficient attention by default."
                )
            elif not is_xformers_available():
                threestudio.warn(
                    "xformers is not available, memory efficient attention is not enabled."
                )
            else:
                self.pipe.enable_xformers_memory_efficient_attention()

        if self.cfg.enable_sequential_cpu_offload:
            self.pipe.enable_sequential_cpu_offload()

        if self.cfg.enable_attention_slicing:
            self.pipe.enable_attention_slicing(1)

        if self.cfg.enable_channels_last_format:
            self.pipe.unet.to(memory_format=torch.channels_last)

        del self.pipe.text_encoder
        cleanup()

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

        ##### !!!! Modify self attention and group norm
        global CFG, MODE, uc_mask
        CFG = self.cfg
        MODE = "write"
        uc_mask = (
            torch.Tensor([0] + [1]).to(self.device)
            .bool()
        )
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
                    self.bankmask.clear()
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

    def adaptive_angle_scale(self, atimuth, min_value, max_value):
        atimuth_abs = torch.abs(atimuth)
        return min_value + (max_value - min_value) * (atimuth_abs / 180.0)

    def get_dynamic_guidance_scale(
        self,
        diff,  # [B, C, H, W] = noise_pred_image - noise_pred_uncond
        atimuth,
        guidance_scale,
        visibility_map,  # [B, C, H, W]
        alpha=1.0, gamma=1.0, beta=0.5
    ):
        B, C, H, W = diff.shape

        device = diff.device

        sobel_x = torch.tensor(
            [[[[1, 0, -1], [2, 0, -2], [1, 0, -1]]]],
            device=device, dtype=torch.float32
        ).repeat(C, 1, 1, 1)
        sobel_y = torch.tensor(
            [[[[1, 2, 1], [0, 0, 0], [-1, -2, -1]]]],
            device=device, dtype=torch.float32
        ).repeat(C, 1, 1, 1)

        grad_x = torch.nn.functional.conv2d(
            diff, sobel_x, padding=1, groups=C
        )  # [B, C, H, W]
        grad_y = torch.nn.functional.conv2d(
            diff, sobel_y, padding=1, groups=C
        )  # [B, C, H, W]
        grad_norm = torch.sqrt(grad_x ** 2 + grad_y ** 2)  # [B, C, H, W]

        def normalize_map(x: torch.Tensor) -> torch.Tensor:
            # x: [B, H, W]
            flat = x.view(B, -1)
            mn = flat.amin(dim=1, keepdim=True)
            mx = flat.amax(dim=1, keepdim=True)
            normed = (flat - mn) / (mx - mn + 1e-5)
            return normed.view(B, C, H, W)

        grad_norm = normalize_map(grad_norm)

        if visibility_map is not None:
            I = alpha * grad_norm + gamma * visibility_map
        else:
            I = alpha * grad_norm
        # *(1 + beta * I)
        dynamic_scale = (
            self.adaptive_angle_scale(atimuth, 7., guidance_scale).view(4, 1, 1, 1)
        )

        return dynamic_scale

    def compute_grad_sds(
        self,
        latents: Float[Tensor, "B 4 64 64"],
        ref_image_latents: Float[Tensor, "B 4 64 64"],
        visibility_map,
        t: Int[Tensor, "B"],
        azimuth,
        guidance_scale,
        text_embeddings,
        # clip condition
        with_clip_loss,
        clip_model,
        ref_rgb,
        text_z,
        use_visibility_map=False,
    ):
        global MODE
        with torch.no_grad():
            # add noise
            noise = randn_tensor(ref_image_latents.shape, device=self.device, dtype=ref_image_latents.dtype)
            latents_noisy = self.scheduler.add_noise(latents, noise, t)
            ref_xt = self.scheduler.add_noise(ref_image_latents, noise, t)

            # reference
            ref_xt = torch.cat([ref_xt] * 2)
            ref_xt = self.scheduler.scale_model_input(ref_xt, t)
            MODE = "write"
            self.unet(
                ref_xt.to(self.weights_dtype),
                torch.cat([t] * 2).to(self.weights_dtype),
                encoder_hidden_states=text_embeddings.to(self.weights_dtype),
                return_dict=False,
            )

            # pred noise
            latent_model_input = torch.cat([latents_noisy] * 2, dim=0)
            MODE = "read"
            noise_pred = self.forward_unet(
                latent_model_input,
                torch.cat([t] * 2),
                encoder_hidden_states=text_embeddings,
            )

        # perform guidance
        noise_pred_text, noise_pred_uncond = noise_pred.chunk(2)

        diff = noise_pred_text - noise_pred_uncond
        if use_visibility_map:
            noise_pred = noise_pred_text + self.get_dynamic_guidance_scale(diff, azimuth, guidance_scale, visibility_map, alpha=1.0, beta=1.0, gamma=10.) * diff
        else:
            noise_pred = noise_pred_text + guidance_scale * diff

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
        visibility_map=None,
        use_visibility_map = False,
        **kwargs,
    ):
        batch_size = rgb.shape[0]
        rgb_BCHW = rgb.permute(0, 3, 1, 2)
        ref_image = ref_image.permute(0, 3, 1, 2) # BHWC --> BCHW, range[0, 1]
        # encode image into latents with vae
        latents = self.encode_images(rgb_BCHW)

        # Prepare reference latent variables
        ref_image_latents = self.encode_images(ref_image).repeat(batch_size, 1, 1, 1)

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

        if visibility_map is not None:
            visibility_map = F.interpolate(visibility_map, size=latents.shape[-2:], mode='bilinear')

        grad = self.compute_grad_sds(
            latents,
            ref_image_latents,
            visibility_map,
            t,
            azimuth,
            guidance_scale,
            text_embeddings,
            with_clip_loss,
            clip_model,
            ref_image,
            text_z,
            use_visibility_map
        )
        #
        grad = torch.nan_to_num(grad)
        # grad = grad * (1. + 1. * visibility_map)

        # loss = SpecifyGradient.apply(latents, grad)
        # SpecifyGradient is not straghtforward, use a reparameterization trick instead
        target = (latents - grad).detach()
        # d(loss)/d(latents) = latents - target = latents - (latents - grad) = grad
        loss_sds = 0.5 * F.mse_loss(latents, target, reduction="sum") / batch_size

        guidance_out = {
            "loss_sds": loss_sds,
            "grad_norm": grad.norm(),
        }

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
