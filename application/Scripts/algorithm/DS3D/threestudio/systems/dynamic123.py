import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import clip
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image, ImageDraw
from torchmetrics import PearsonCorrCoef

import threestudio
from threestudio.systems.base import BaseLift3DSystem
from threestudio.utils.ops import binary_cross_entropy, dot, get_ray_directions, get_rays
from threestudio.utils.typing import *


@threestudio.register("dynamic123-system")
class Magic123(BaseLift3DSystem):
    @dataclass
    class Config(BaseLift3DSystem.Config):
        refinement: bool = False
        render_rgb: bool = False
        guidance_3d_type: str = ""
        guidance_3d: dict = field(default_factory=dict)
        clip_threshold: float = 0.92
        guidance_2d_scale: List[float] = field(default_factory=list)
        guidance_3d_scale: List[float] = field(default_factory=list)
        use_visibility_map: bool = True
        # --- dynamic guidance scale (from doc) ---
        dynamic_guidance_window: int = 20
        dynamic_guidance_update_interval: int = 20
        dynamic_guidance_log_beta: float = 10.0
        dynamic_guidance_delta_cap: float = 0.01
        view_angle_sin_beta: float = 1.0

    cfg: Config

    def configure(self):
        # create geometry, material, background, renderer
        super().configure()
        self.prompt_processor = threestudio.find(self.cfg.prompt_processor_type)(
            self.cfg.prompt_processor
        )
        self.prompt_utils = self.prompt_processor()
        self.guidance_3d = threestudio.find(self.cfg.guidance_3d_type)(
            self.cfg.guidance_3d
        )
        if self.cfg.refinement:
            self.guidance = threestudio.find(self.cfg.guidance_type)(self.cfg.guidance)

            self.clip_model, self.clip_preprocess = clip.load("ViT-B/16", device=self.device, jit=False)
            self.aug = T.Compose([
                T.Resize((224, 224)),
                T.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
            ])
            for p in self.clip_model.parameters():
                p.requires_grad = False

        self.text_latents = {}

        # sliding window of CLIP similarity (higher is better)
        self.clip_sim_window: deque[torch.Tensor] = deque(
            maxlen=max(int(self.cfg.dynamic_guidance_window), 2)
        )

        self.use_dynamic_scale = False
        self.guidance_2d_scale_base: float = 0.0
        self.guidance_3d_scale_base: float = 0.0

        self.pearson = PearsonCorrCoef().to(self.device)
        self._preview_skip_train_batch = False

    def forward(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        render_out = self.renderer(**batch)
        return {
            **render_out,
        }

    def on_fit_start(self) -> None:
        super().on_fit_start()

    def img_clip_loss(self, rgb1, rgb2):
        # rgb1和rgb2形状: [B, C, H, W]
        image_z_1 = self.clip_model.encode_image(self.aug(rgb1))  # [B, D]
        image_z_2 = self.clip_model.encode_image(self.aug(rgb2))  # [B, D]

        # 归一化特征
        image_z_1 = image_z_1 / image_z_1.norm(dim=-1, keepdim=True)
        image_z_2 = image_z_2 / image_z_2.norm(dim=-1, keepdim=True)

        # 逐样本计算相似度
        similarity = (image_z_1 * image_z_2).sum(dim=-1)  # [B]
        loss = -similarity.mean()  # 平均所有样本
        return loss

    def img_text_clip_loss(self, rgb, text_z):
        # texts是长度为B的列表
        image_z = self.clip_model.encode_image(self.aug(rgb))  # [B, D]
        image_z = image_z / image_z.norm(dim=-1, keepdim=True)

        # 逐样本计算图像-文本相似度
        similarity = (image_z * text_z).sum(dim=-1)  # [B]
        loss = -similarity.mean()
        return loss

    def training_step(self, batch, batch_idx):
        if bool(getattr(self, "_preview_skip_train_batch", False)):
            self.log("train/preview_skip", 1, on_step=True, prog_bar=False, logger=True)
            return None

        if self.cfg.refinement and self.true_global_step > 40:
            self.use_dynamic_scale = True

        out_input = self(batch)
        out_random_camera = self(batch["random_camera"])

        gt_rgb = batch["image"]
        gt_mask = batch["mask"]
        depth_mask = batch["depth_mask"]

        # color loss
        gt_rgb = gt_rgb * gt_mask.float() + out_input["comp_rgb_bg"] * (1.0 - gt_mask.float())

        loss = 0.0

        visibility_map = (
            out_random_camera["visibility_map"].permute(0, 3, 1, 2)
            if ("visibility_map" in out_random_camera and out_random_camera["visibility_map"] is not None)
            else None
        )

        if self.cfg.refinement:
            step_ratio = self.true_global_step / self.trainer.max_steps
            sds_ratio = math.exp(-step_ratio)
            use_clip_loss = False
            if self.true_global_step < 400:
                use_clip_loss = True
            batch_size = out_random_camera["comp_rgb"].shape[0]  # 获取batch大小
            gt_rgb_permute = gt_rgb.permute(0, 3, 1, 2)
            comp_rgb_permute = out_random_camera["comp_rgb"].permute(0, 3, 1, 2)
            loss_ref = self.img_clip_loss(comp_rgb_permute, gt_rgb_permute)

            guidance_2d_scale_min, guidance_2d_scale_max = self.cfg.guidance_2d_scale
            guidance_3d_scale_min, guidance_3d_scale_max = self.cfg.guidance_3d_scale

            # --- dynamic guidance scale: sliding-window delta + log mapping ---
            # img_clip_loss = -mean(similarity), so similarity = -loss
            with torch.no_grad():
                clip_sim = (-loss_ref.detach()).float()
                self.clip_sim_window.append(clip_sim)

            if self.use_dynamic_scale:
                if (
                    self.true_global_step % int(self.cfg.dynamic_guidance_update_interval) == 0
                    and len(self.clip_sim_window) >= 2
                ):
                    # Average delta over window:
                    # ΔS̄ = (1/(L-1)) * Σ (S_i - S_{i-1}) = (S_last - S_first)/(L-1)
                    first = self.clip_sim_window[0]
                    last = self.clip_sim_window[-1]
                    delta_avg = (last - first) / float(len(self.clip_sim_window) - 1)
                    delta_pos = float(torch.relu(delta_avg).item())

                    beta = float(self.cfg.dynamic_guidance_log_beta)
                    cap = max(float(self.cfg.dynamic_guidance_delta_cap), 1.0e-6)
                    denom = math.log1p(beta * cap)
                    if denom <= 0:
                        norm = 0.0
                    else:
                        norm = math.log1p(beta * delta_pos) / denom
                    norm = max(0.0, min(norm, 1.0))

                    self.guidance_2d_scale_base = guidance_2d_scale_min + (guidance_2d_scale_max - guidance_2d_scale_min) * norm
                    self.guidance_3d_scale_base = guidance_3d_scale_min + (guidance_3d_scale_max - guidance_3d_scale_min) * norm
                    print("clip_sim", float(clip_sim.item()), "delta_avg", float(delta_avg.item()), "norm", norm)
                    print("guidance_2d_scale_base", self.guidance_2d_scale_base)
                    print("guidance_3d_scale_base", self.guidance_3d_scale_base)
                else:
                    # keep previous base scales (or initialize to mins)
                    if self.guidance_2d_scale_base == 0.0:
                        self.guidance_2d_scale_base = guidance_2d_scale_min
                    if self.guidance_3d_scale_base == 0.0:
                        self.guidance_3d_scale_base = guidance_3d_scale_min
            else:
                self.guidance_2d_scale_base = guidance_2d_scale_min
                self.guidance_3d_scale_base = guidance_3d_scale_min

            # --- view-angle sin scaling (azimuth-driven) ---
            azimuth = batch["random_camera"]["azimuth"]  # [B] in degrees, range [-180, 180]
            theta = torch.deg2rad(torch.clamp(azimuth.abs(), 0.0, 180.0))  # [0, pi]
            sin_factor = torch.sin(theta / 2.0).clamp(0.0, 1.0) ** float(self.cfg.view_angle_sin_beta)  # [B]
            base_2d = torch.full_like(azimuth, float(self.guidance_2d_scale_base), dtype=torch.float32)
            base_3d = torch.full_like(azimuth, float(self.guidance_3d_scale_base), dtype=torch.float32)
            guidance_2d_scale = guidance_2d_scale_min + (base_2d - guidance_2d_scale_min) * sin_factor  # [B]
            guidance_3d_scale = guidance_3d_scale_min + (base_3d - guidance_3d_scale_min) * sin_factor  # [B]
            guidance_2d_scale = guidance_2d_scale.to(self.device).view(-1, 1, 1, 1)
            guidance_3d_scale = guidance_3d_scale.to(self.device).view(-1, 1, 1, 1)

            text_z = []
            if use_clip_loss:
                # 生成每个样本的文本提示（向量化实现）
                for i in range(batch_size):
                    # 遍历所有方向条件，为第i个样本生成提示
                    direction_prompt = ''
                    view_dir = ''
                    elevation = batch["random_camera"]["elevation"][i]
                    azimuth = batch["random_camera"]["azimuth"][i]
                    camera_distances = batch["random_camera"]["camera_distances"][i]
                    for d in self.prompt_utils.directions:
                        if d.condition(
                            elevation,
                            azimuth,
                            camera_distances
                        ):
                            direction_prompt = f', {d.name} view'
                            view_dir = d.name
                    if view_dir in self.text_latents:
                        text_z_i = self.text_latents[view_dir]
                        text_z.append(text_z_i)
                    else:
                        text = self.cfg.prompt_processor.prompt + direction_prompt
                        text_tokens = clip.tokenize(text).to(self.device)  # [B, context_length]
                        text_z_i = self.clip_model.encode_text(text_tokens)  # [B, D]
                        text_z_i = text_z_i / text_z_i.norm(dim=-1, keepdim=True)
                        self.text_latents[view_dir] = text_z_i.detach()
                        text_z.append(text_z_i)
                loss_clip_text = self.img_text_clip_loss(comp_rgb_permute, torch.stack(text_z))
                loss += self.cfg.loss.lambda_clip * (loss_ref + loss_clip_text)

            guidance_3d_out = self.guidance_3d(
                out_random_camera["comp_rgb"],
                **batch["random_camera"],
                rgb_as_latents=False,
                visibility_map=visibility_map,
                guidance_scale=guidance_3d_scale,
                # avoid guidance-internal linear azimuth scaling overriding our sin scaling
                use_visibility_map=False
            )
            #10. * (0.7 / 10.) ** (step_ratio ** 0.5)
            guidance_out = self.guidance(
                out_random_camera["comp_rgb"],
                gt_rgb,
                self.prompt_utils,
                **batch["random_camera"],
                with_clip_loss = use_clip_loss,
                clip_model = self.clip_model,
                text_z = text_z,
                visibility_map = visibility_map,
                guidance_scale=guidance_2d_scale,
                # avoid guidance-internal linear azimuth scaling overriding our sin scaling
                use_visibility_map=False
            )
            loss += (1. - sds_ratio) * guidance_out["loss_sds"] + sds_ratio * guidance_3d_out["loss_sds"]
        else:
            guidance_3d_out = self.guidance_3d(
                out_random_camera["comp_rgb"],
                **batch["random_camera"],
                rgb_as_latents=False,
                visibility_map=visibility_map,
                guidance_scale=3.,
                use_visibility_map=self.cfg.use_visibility_map
            )
            loss += self.C(self.cfg.loss.lambda_3d_sds) * guidance_3d_out["loss_sds"]

        loss_rgb = F.mse_loss(
            out_input["comp_rgb"], gt_rgb,
        )
        self.log("train/loss_rgb", loss_rgb)
        loss += loss_rgb * self.C(self.cfg.loss.lambda_rgb)

        loss_mask = F.binary_cross_entropy(
            out_input["opacity"].clamp(1.0e-5, 1.0 - 1.0e-5),
            gt_mask.float(),
        )
        self.log("train/loss_mask", loss_mask)
        loss += loss_mask * self.C(self.cfg.loss.lambda_mask)

        if self.C(self.cfg.loss.lambda_depth_rel) > 0:
            valid_gt_depth = batch["ref_depth"][depth_mask]  # [B,]
            valid_pred_depth = out_input["depth"][depth_mask.permute(0, 2, 3, 1)]  # [B,]
            loss += self.cfg.loss.lambda_depth_rel * (1 - self.pearson(valid_pred_depth, valid_gt_depth))

        if not self.cfg.refinement:
            if self.C(self.cfg.loss.lambda_3d_normal_smooth) > 0:
                normals = out_random_camera["normal"]
                normals_perturb = out_random_camera["normal_perturb"]
                loss += self.C(self.cfg.loss.lambda_3d_normal_smooth) * (normals - normals_perturb).abs().mean()

            if self.C(self.cfg.loss.lambda_orient) > 0:
                if "normal" not in out_random_camera:
                    raise ValueError(
                        "Normal is required for orientation loss, no normal is found in the output."
                    )
                loss_orient = (
                    out_random_camera["weights"].detach()
                    * dot(out_random_camera["normal"], out_random_camera["t_dirs"]).clamp_min(0.0) ** 2
                ).sum() / (out_random_camera["opacity"] > 0).sum()
                self.log("train/loss_orient", loss_orient)
                loss += loss_orient * self.C(self.cfg.loss.lambda_orient)

            if self.C(self.cfg.loss.lambda_normal_smoothness_2d) > 0:
                if "comp_normal" not in out_random_camera:
                    raise ValueError(
                        "comp_normal is required for 2D normal smoothness loss, no comp_normal is found in the output."
                    )
                normal = out_random_camera["comp_normal"]
                loss_normal_smoothness_2d = (
                    normal[:, 1:, :, :] - normal[:, :-1, :, :]
                ).square().mean() + (
                    normal[:, :, 1:, :] - normal[:, :, :-1, :]
                ).square().mean()
                self.log("trian/loss_normal_smoothness_2d", loss_normal_smoothness_2d)
                loss += loss_normal_smoothness_2d * self.C(
                    self.cfg.loss.lambda_normal_smoothness_2d
                )

            loss_sparsity = (out_random_camera["opacity"] ** 2 + 0.01).sqrt().mean()
            self.log("train/loss_sparsity", loss_sparsity)
            loss += loss_sparsity * self.C(self.cfg.loss.lambda_sparsity)

            opacity_clamped = out_random_camera["opacity"].clamp(1.0e-3, 1.0 - 1.0e-3)
            loss_opaque = binary_cross_entropy(opacity_clamped, opacity_clamped)
            self.log("train/loss_opaque", loss_opaque)
            loss += loss_opaque * self.C(self.cfg.loss.lambda_opaque)

            if "z_variance" in out_random_camera and "lambda_z_variance" in self.cfg.loss:
                loss_z_variance = out_random_camera["z_variance"][out_random_camera["opacity"] > 0.5].mean()
                self.log("train/loss_z_variance", loss_z_variance)
                loss += loss_z_variance * self.C(self.cfg.loss.lambda_z_variance)
        else:
            loss_normal_consistency = out_random_camera["mesh"].normal_consistency()
            self.log("train/loss_normal_consistency", loss_normal_consistency)
            loss += loss_normal_consistency * self.C(
                self.cfg.loss.lambda_normal_consistency
            )

            if self.C(self.cfg.loss.lambda_laplacian_smoothness) > 0:
                loss_laplacian_smoothness = out_random_camera["mesh"].laplacian()
                self.log("train/loss_laplacian_smoothness", loss_laplacian_smoothness)
                loss += loss_laplacian_smoothness * self.C(
                    self.cfg.loss.lambda_laplacian_smoothness
                )

        return {"loss": loss}

    def validation_step(self, batch, batch_idx):
        pass
        # out = self(batch)
        # self.save_image_grid(
        #     f"it{self.true_global_step}-{batch['index'][0]}.png",
        #     [
        #         {
        #             "type": "rgb",
        #             "img": out["comp_rgb"][0],
        #             "kwargs": {"data_format": "HWC"},
        #         },
        #     ]
        #     + (
        #         [
        #             {
        #                 "type": "rgb",
        #                 "img": out["comp_normal"][0],
        #                 "kwargs": {"data_format": "HWC", "data_range": (0, 1)},
        #             }
        #         ]
        #         if "comp_normal" in out
        #         else []
        #     )
        #     + [
        #         {
        #             "type": "grayscale",
        #             "img": out["opacity"][0, :, :, 0],
        #             "kwargs": {"cmap": None, "data_range": (0, 1)},
        #         },
        #     ]
        #     + (
        #         [
        #             {
        #                 "type": "grayscale",
        #                 "img": out["disparity"][0, :, :, 0],
        #                 "kwargs": {"cmap": None, "data_range": (0, 1)},
        #             }
        #         ]
        #         if "disparity" in out
        #         else []
        #     )
        #     + (
        #         [
        #             {
        #                 "type": "grayscale",
        #                 "img": out["visibility_map"][0, :, :, 0],
        #                 "kwargs": {"cmap": None, "data_range": (0, 1)},
        #             }
        #         ]
        #         if "visibility_map" in out
        #         else []
        #     )
        #     ,
        #     name="validation_step",
        #     step=self.true_global_step,
        # )

    def on_validation_epoch_end(self):
        pass

    def test_step(self, batch, batch_idx):
        pass
        # out = self(batch)
        # self.save_image_grid(
        #     f"it{self.true_global_step}-test/it000{batch['index'][0]}.png",
        #     [
        #         {
        #             "type": "rgb",
        #             "img": out["comp_rgb"][0],
        #             "kwargs": {"data_format": "HWC"},
        #         },
        #     ],
        #     name="test_step",
        #     step=self.true_global_step,
        # )

    def on_test_epoch_end(self):
        pass
        # self.save_img_sequence(
        #     f"it{self.true_global_step}-test",
        #     f"it{self.true_global_step}-test",
        #     "(\d+)\.png",
        #     save_format="mp4",
        #     fps=30,
        #     name="test",
        #     step=self.true_global_step,
        # )

    def renderPreviewFrame(self, req) -> Dict[str, Any]:
        width = max(16, int(getattr(req, "width", 64)))
        height = max(16, int(getattr(req, "height", 64)))
        is_dragging = bool(getattr(req, "isDragging", False))

        # High-quality path may fragment cache after long training.
        if (not is_dragging) and torch.cuda.is_available():
            torch.cuda.empty_cache()

        try:
            image = self._render_preview_once(req, width=width, height=height)
            return {"image": image, "error": ""}
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                return {"image": self._build_error_frame(width, height, f"Render Error: {exc}"), "error": str(exc)}
            # OOM fallback to ultra-low quality
            self._cleanup_after_oom()
            try:
                image = self._render_preview_once(req, width=32, height=32, num_samples_override=16, max_ray_batch_override=8192)
                return {"image": image, "error": "CUDA OOM fallback"}
            except Exception as exc2:  # noqa: BLE001
                self._cleanup_after_oom()
                return {
                    "image": self._build_error_frame(width, height, "CUDA OOM"),
                    "error": f"CUDA OOM: {exc2}",
                }
        except Exception as exc:  # noqa: BLE001
            return {"image": self._build_error_frame(width, height, f"Render Error: {exc}"), "error": str(exc)}

    def _render_preview_once(
        self,
        req,
        *,
        width: int,
        height: int,
        num_samples_override: Optional[int] = None,
        max_ray_batch_override: Optional[int] = None,
    ) -> np.ndarray:
        rays_o, rays_d, light_positions = self._build_preview_rays(
            azimuth_deg=float(getattr(req, "azimuthDeg", 0.0)),
            elevation_deg=float(getattr(req, "elevationDeg", 10.0)),
            distance=float(getattr(req, "distance", 2.5)),
            fovy_deg=float(getattr(req, "fovyDeg", 40.0)),
            width=width,
            height=height,
        )

        old_mode = self.training
        old_samples = int(getattr(self.renderer.cfg, "num_samples_per_ray", 128))
        old_chunk = int(getattr(self.renderer.cfg, "eval_chunk_size", 160000))
        new_samples = int(num_samples_override if num_samples_override is not None else int(getattr(req, "numSamplesPerRay", old_samples)))
        new_chunk = int(max_ray_batch_override if max_ray_batch_override is not None else int(getattr(req, "maxRayBatch", old_chunk)))

        # Temporarily switch renderer quality for preview.
        self.renderer.cfg.num_samples_per_ray = max(8, new_samples)
        self.renderer.cfg.eval_chunk_size = max(4096, new_chunk)
        if hasattr(self.renderer, "render_step_size") and hasattr(self.renderer.cfg, "radius"):
            self.renderer.render_step_size = 1.732 * 2 * self.renderer.cfg.radius / float(self.renderer.cfg.num_samples_per_ray)

        try:
            self.eval()
            with torch.no_grad():
                out = self.renderer(
                    rays_o=rays_o,
                    rays_d=rays_d,
                    light_positions=light_positions,
                )
                rgb = out["comp_rgb"][0].detach().clamp(0.0, 1.0)
                img = (rgb * 255.0).to(torch.uint8).cpu().numpy()
                return img
        finally:
            self.renderer.cfg.num_samples_per_ray = old_samples
            self.renderer.cfg.eval_chunk_size = old_chunk
            if hasattr(self.renderer, "render_step_size") and hasattr(self.renderer.cfg, "radius"):
                self.renderer.render_step_size = 1.732 * 2 * self.renderer.cfg.radius / float(self.renderer.cfg.num_samples_per_ray)
            if old_mode:
                self.train()
            else:
                self.eval()

    def _build_preview_rays(
        self,
        *,
        azimuth_deg: float,
        elevation_deg: float,
        distance: float,
        fovy_deg: float,
        width: int,
        height: int,
    ):
        device = self.device
        elevation = torch.tensor([math.radians(elevation_deg)], dtype=torch.float32, device=device)
        azimuth = torch.tensor([math.radians(azimuth_deg)], dtype=torch.float32, device=device)
        cam_dist = torch.tensor([distance], dtype=torch.float32, device=device)

        camera_position = torch.stack(
            [
                cam_dist * torch.cos(elevation) * torch.cos(azimuth),
                cam_dist * torch.cos(elevation) * torch.sin(azimuth),
                cam_dist * torch.sin(elevation),
            ],
            dim=-1,
        )
        center = torch.zeros_like(camera_position)
        up = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=device)
        lookat = F.normalize(center - camera_position, dim=-1)
        right = F.normalize(torch.cross(lookat, up, dim=-1), dim=-1)
        up = F.normalize(torch.cross(right, lookat, dim=-1), dim=-1)
        c2w = torch.cat(
            [torch.stack([right, up, -lookat], dim=-1), camera_position[:, :, None]],
            dim=-1,
        )
        c2w4x4 = torch.cat([c2w, torch.zeros_like(c2w[:, :1])], dim=1)
        c2w4x4[:, 3, 3] = 1.0

        fovy = torch.tensor([math.radians(max(1.0, fovy_deg))], dtype=torch.float32, device=device)
        focal = 0.5 * float(height) / torch.tan(0.5 * fovy)
        directions = get_ray_directions(H=height, W=width, focal=float(focal.item())).to(device)
        rays_o, rays_d = get_rays(
            directions,
            c2w4x4,
            keepdim=True,
            noise_scale=0.0,
            normalize=True,
        )
        light_positions = camera_position
        return rays_o, rays_d, light_positions

    def _cleanup_after_oom(self) -> None:
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    def _build_error_frame(self, width: int, height: int, message: str) -> np.ndarray:
        w = max(64, int(width))
        h = max(64, int(height))
        img = Image.new("RGB", (w, h), (0, 0, 0))
        draw = ImageDraw.Draw(img)
        msg = str(message or "Render Error")
        draw.rectangle([(0, 0), (w, 20)], fill=(100, 0, 0))
        draw.text((4, 4), msg[: min(80, len(msg))], fill=(255, 80, 80))
        return np.asarray(img, dtype=np.uint8)
