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
from threestudio.utils.ops import (
    binary_cross_entropy,
    dot,
    get_mvp_matrix,
    get_projection_matrix,
    get_ray_directions,
    get_rays,
)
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
        # 实际训练步数计数器（不受预览拖动影响）
        self._actual_train_step = 0

    @property
    def actual_train_step(self) -> int:
        """返回实际训练步数（不受预览拖动影响）。"""
        return self._actual_train_step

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

    def depth_smoothness_loss(
        self,
        depth: torch.Tensor,  # [B, H, W, 1]
        rgb: torch.Tensor,    # [B, H, W, 3]
        alpha: float = 1.0
    ) -> torch.Tensor:
        """
        边缘感知的深度平滑损失

        公式: L_smooth = ||∇d ⊙ exp(-α||∇I||)||²

        核心思想：
        - 在RGB平滑区域（物体表面）：强制深度平滑
        - 在RGB边缘区域（物体轮廓）：允许深度跳变

        Args:
            depth: 深度图 [B, H, W, 1]
            rgb: RGB图像 [B, H, W, 3]
            alpha: 边缘敏感度系数，值越大对边缘越敏感

        Returns:
            深度平滑损失值
        """
        # 计算深度梯度 (相邻像素差分)
        # depth: [B, H, W, 1]
        depth_grad_x = depth[:, :, 1:, :] - depth[:, :, :-1, :]   # [B, H, W-1, 1]
        depth_grad_y = depth[:, 1:, :, :] - depth[:, :-1, :, :]   # [B, H-1, W, 1]

        # 计算RGB梯度（取各通道绝对值的平均）
        # rgb: [B, H, W, 3]
        rgb_grad_x = (rgb[:, :, 1:, :] - rgb[:, :, :-1, :]).abs().mean(dim=-1, keepdim=True)  # [B, H, W-1, 1]
        rgb_grad_y = (rgb[:, 1:, :, :] - rgb[:, :-1, :, :]).abs().mean(dim=-1, keepdim=True)  # [B, H-1, W, 1]

        # 边缘权重：RGB梯度越大，权重越小（允许深度跳变）
        # exp(-α * |∇I|) 使得边缘处权重接近0，平滑处权重接近1
        weight_x = torch.exp(-alpha * rgb_grad_x)
        weight_y = torch.exp(-alpha * rgb_grad_y)

        # 加权深度平滑损失
        loss_x = (depth_grad_x * weight_x).square().mean()
        loss_y = (depth_grad_y * weight_y).square().mean()

        loss = loss_x + loss_y

        # 防止NaN
        if torch.isnan(loss) or torch.isinf(loss):
            return torch.tensor(0.0, device=self.device, dtype=depth.dtype)

        return loss

    def density_gradient_loss(
        self,
        num_samples: int = 4096,
        eps: float = 0.01
    ) -> torch.Tensor:
        """
        密度梯度正则化损失（适用于密度场，非SDF）

        核心思想：
        - 使用有限差分计算密度梯度
        - 鼓励密度场梯度在局部保持一致（避免突变）

        这是一种简化的Eikonal-like正则化，适用于密度场表示。

        Args:
            num_samples: 随机采样点数量
            eps: 有限差分的步长

        Returns:
            密度梯度正则化损失
        """
        # 在单位球内随机采样点
        # bbox 通常是 [-1, 1]^3
        random_points = torch.randn(
            num_samples, 3, device=self.device, dtype=torch.float32
        )
        # 归一化到单位球内
        random_points = random_points / (random_points.norm(dim=-1, keepdim=True) + 1e-8)
        random_points = random_points * torch.rand(num_samples, 1, device=self.device)

        # 使用有限差分计算梯度
        # 沿x, y, z三个方向偏移
        offsets = torch.tensor([
            [eps, 0, 0], [-eps, 0, 0],
            [0, eps, 0], [0, -eps, 0],
            [0, 0, eps], [0, 0, -eps]
        ], device=self.device, dtype=torch.float32)  # [6, 3]

        # 扩展采样点 [num_samples, 6, 3]
        points_offset = random_points.unsqueeze(1) + offsets.unsqueeze(0)

        # 获取密度值 - 通过geometry的forward_density方法
        # 需要将点展平
        points_flat = points_offset.view(-1, 3)

        # 调用geometry的forward_density
        density_flat = self.geometry.forward_density(points_flat)
        density_offset = density_flat.view(num_samples, 6, 1)

        # 计算梯度（中心差分）
        # grad_x = (density[x+eps] - density[x-eps]) / (2*eps)
        grad_x = (density_offset[:, 0, 0] - density_offset[:, 1, 0]) / (2 * eps)
        grad_y = (density_offset[:, 2, 0] - density_offset[:, 3, 0]) / (2 * eps)
        grad_z = (density_offset[:, 4, 0] - density_offset[:, 5, 0]) / (2 * eps)

        gradients = torch.stack([grad_x, grad_y, grad_z], dim=-1)  # [num_samples, 3]

        # 梯度平滑性损失：鼓励梯度在局部保持一致
        # 使用梯度的L2范数作为正则化
        grad_norm = gradients.norm(dim=-1)  # [num_samples]

        # 鼓励梯度范数不要过大（防止剧烈变化）
        loss = grad_norm.square().mean()

        # 防止NaN
        if torch.isnan(loss) or torch.isinf(loss):
            return torch.tensor(0.0, device=self.device, dtype=torch.float32)

        return loss

    def depth_reprojection_loss(
        self,
        out_random_camera: Dict[str, torch.Tensor],
        batch: Dict[str, Any],
    ) -> torch.Tensor:
        """
        深度重投影一致性损失

        核心思想：
        将视角A的深度图反投影到3D点，再投影到视角B，比较深度差异。

        输入（均已在batch中可用）：
        - depth: [B, H, W, 1] 深度图
        - c2w: [B, 4, 4] 相机外参（camera-to-world矩阵）
        - fovy: [B] 视场角
        - height, width: 图像尺寸

        Args:
            out_random_camera: 渲染输出，包含depth等
            batch: 包含random_camera的batch数据

        Returns:
            深度重投影损失
        """
        depth = out_random_camera["depth"]  # [B, H, W, 1]
        c2w = batch["random_camera"]["c2w"]  # [B, 4, 4]
        fovy = batch["random_camera"]["fovy"]  # [B]

        # 获取图像尺寸（可能是int或tensor）
        H = batch["random_camera"]["height"]
        W = batch["random_camera"]["width"]
        if isinstance(H, torch.Tensor):
            H = int(H.item())
        if isinstance(W, torch.Tensor):
            W = int(W.item())

        B = depth.shape[0]

        # 只在batch_size >= 2时计算
        if B < 2:
            return torch.tensor(0.0, device=self.device, dtype=depth.dtype)

        # 1. 从fovy计算焦距 (假设cx=H/2, cy=W/2，主点在图像中心)
        focal = 0.5 * float(H) / torch.tan(0.5 * fovy)  # [B]
        fx = focal
        fy = focal
        cx = float(W) / 2.0
        cy = float(H) / 2.0

        # 2. 创建像素坐标网格
        # u: [0, W-1], v: [0, H-1]
        u = torch.arange(W, device=self.device, dtype=torch.float32)  # [W]
        v = torch.arange(H, device=self.device, dtype=torch.float32)  # [H]
        u_grid, v_grid = torch.meshgrid(u, v, indexing='xy')  # [H, W], [H, W]

        # 3. 配对视图：视图0和视图1
        # 视图A (索引0) -> 视图B (索引1)
        idx_a, idx_b = 0, 1

        # 获取视图A的数据
        depth_a = depth[idx_a, :, :, 0]  # [H, W]
        c2w_a = c2w[idx_a]  # [4, 4]
        fx_a, fy_a = fx[idx_a], fy[idx_a]

        # 获取视图B的数据
        c2w_b = c2w[idx_b]  # [4, 4]
        fx_b, fy_b = fx[idx_b], fy[idx_b]

        # 4. 反投影：视图A的深度图 -> 3D点（相机坐标系）
        # 相机坐标系：x向右，y向下，z向前
        # 公式：X_c = (u - cx) * d / fx, Y_c = (v - cy) * d / fy, Z_c = d
        x_c = (u_grid - cx) * depth_a / fx_a  # [H, W]
        y_c = (v_grid - cy) * depth_a / fy_a  # [H, W]
        z_c = depth_a  # [H, W]

        # 5. 转换到世界坐标系
        # points_cam: [H, W, 3]
        points_cam = torch.stack([x_c, y_c, z_c], dim=-1)  # [H, W, 3]
        # 转换到世界坐标：P_world = c2w @ [P_cam, 1]^T
        points_cam_homo = torch.cat([
            points_cam,
            torch.ones_like(points_cam[..., :1])
        ], dim=-1)  # [H, W, 4]
        # c2w_a: [4, 4], points_cam_homo: [H, W, 4]
        points_world = torch.einsum('ij,hwj->hwi', c2w_a, points_cam_homo)  # [H, W, 4]
        points_world = points_world[..., :3]  # [H, W, 3]

        # 6. 投影到视图B
        # 世界坐标 -> 相机B坐标：P_cam_b = w2c_b @ P_world
        w2c_b = torch.inverse(c2w_b)  # [4, 4]
        points_world_homo = torch.cat([
            points_world,
            torch.ones_like(points_world[..., :1])
        ], dim=-1)  # [H, W, 4]
        points_cam_b = torch.einsum('ij,hwj->hwi', w2c_b, points_world_homo)  # [H, W, 4]
        points_cam_b = points_cam_b[..., :3]  # [H, W, 3]

        # 相机B坐标系中的深度（z坐标）
        depth_b_proj = points_cam_b[..., 2]  # [H, W]

        # 7. 投影到图像平面
        # u_proj = fx_b * X / Z + cx
        # v_proj = fy_b * Y / Z + cy
        # 避免除零
        z_valid = depth_b_proj.abs() > 1e-6
        u_proj = torch.where(z_valid, fx_b * points_cam_b[..., 0] / (depth_b_proj + 1e-8) + cx, torch.zeros_like(depth_b_proj))
        v_proj = torch.where(z_valid, fy_b * points_cam_b[..., 1] / (depth_b_proj + 1e-8) + cy, torch.zeros_like(depth_b_proj))

        # 8. 归一化到[-1, 1]用于grid_sample
        u_norm = 2.0 * u_proj / (W - 1) - 1.0  # [H, W]
        v_norm = 2.0 * v_proj / (H - 1) - 1.0  # [H, W]

        # 9. 采样视图B的实际深度
        grid = torch.stack([u_norm, v_norm], dim=-1).unsqueeze(0)  # [1, H, W, 2]
        depth_b_sampled = F.grid_sample(
            depth[idx_b:idx_b+1].permute(0, 3, 1, 2),  # [1, 1, H, W]
            grid,
            mode='bilinear',
            padding_mode='border',
            align_corners=True
        ).squeeze()  # [H, W]

        # 10. 计算深度差异
        # 只在有效区域内计算（点在视图B内，深度有效）
        valid_mask = (
            (u_proj >= 0) & (u_proj < W) &
            (v_proj >= 0) & (v_proj < H) &
            (depth_a > 0) &
            (depth_b_proj > 0) &
            (depth_b_sampled > 0)
        )

        if valid_mask.sum() > 0:
            # 相对深度误差，更稳定
            depth_diff = (depth_b_proj - depth_b_sampled).abs()
            # 相对误差
            rel_diff = depth_diff / (depth_b_sampled.abs() + 1e-6)
            loss = rel_diff[valid_mask].mean()

            # NaN检查
            if not torch.isfinite(loss):
                loss = torch.tensor(0.0, device=self.device, dtype=depth.dtype)
        else:
            loss = torch.tensor(0.0, device=self.device, dtype=depth.dtype)

        return loss

    def training_step(self, batch, batch_idx):
        if bool(getattr(self, "_preview_skip_train_batch", False)):
            self.log("train/preview_skip", 1, on_step=True, prog_bar=False, logger=True)
            return None

        # 只有实际训练时才增加计数器
        self._actual_train_step += 1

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
            guidance_2d_scale = guidance_2d_scale.to(self.device)
            guidance_3d_scale = guidance_3d_scale.to(self.device)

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

        # BCE is unsafe with autocast, disable it for this operation
        with torch.amp.autocast('cuda', enabled=False):
            loss_mask = F.binary_cross_entropy(
                out_input["opacity"].float().clamp(1.0e-5, 1.0 - 1.0e-5),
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

            # 深度平滑损失：边缘感知的深度正则化
            if self.C(self.cfg.loss.lambda_depth_smooth) > 0:
                if "depth" not in out_random_camera:
                    raise ValueError(
                        "depth is required for depth smoothness loss, no depth is found in the output."
                    )
                loss_depth_smooth = self.depth_smoothness_loss(
                    depth=out_random_camera["depth"],
                    rgb=out_random_camera["comp_rgb"],
                    alpha=1.0
                )
                self.log("train/loss_depth_smooth", loss_depth_smooth)
                loss += loss_depth_smooth * self.C(self.cfg.loss.lambda_depth_smooth)

            # 密度梯度正则化（Eikonal-like for density field）
            if self.C(self.cfg.loss.lambda_density_grad) > 0:
                loss_density_grad = self.density_gradient_loss(
                    num_samples=4096,
                    eps=0.01
                )
                self.log("train/loss_density_grad", loss_density_grad)
                loss += loss_density_grad * self.C(self.cfg.loss.lambda_density_grad)

            # 深度重投影一致性损失
            if self.C(self.cfg.loss.lambda_depth_reproj) > 0:
                loss_depth_reproj = self.depth_reprojection_loss(
                    out_random_camera=out_random_camera,
                    batch=batch
                )
                self.log("train/loss_depth_reproj", loss_depth_reproj)
                loss += loss_depth_reproj * self.C(self.cfg.loss.lambda_depth_reproj)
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
        preview_camera = self._build_preview_camera(
            azimuth_deg=float(getattr(req, "azimuthDeg", 0.0)),
            elevation_deg=float(getattr(req, "elevationDeg", 10.0)),
            distance=float(getattr(req, "distance", 2.5)),
            fovy_deg=float(getattr(req, "fovyDeg", 40.0)),
            width=width,
            height=height,
        )
        render_mode = str(getattr(req, "renderMode", "rgb")).strip().lower() or "rgb"
        if render_mode not in {"rgb", "normal", "wireframe", "pbr"}:
            render_mode = "rgb"

        old_mode = self.training
        old_samples = self._safe_preview_cfg_get("num_samples_per_ray")
        old_chunk = self._safe_preview_cfg_get("eval_chunk_size")
        new_samples = int(num_samples_override if num_samples_override is not None else int(getattr(req, "numSamplesPerRay", old_samples)))
        new_chunk = int(max_ray_batch_override if max_ray_batch_override is not None else int(getattr(req, "maxRayBatch", old_chunk)))

        # Temporarily switch renderer quality for preview.
        if old_samples is not None:
            self._safe_preview_cfg_set("num_samples_per_ray", max(8, new_samples))
        if old_chunk is not None:
            self._safe_preview_cfg_set("eval_chunk_size", max(4096, new_chunk))
        radius = self._safe_preview_cfg_get("radius")
        current_samples = self._safe_preview_cfg_get("num_samples_per_ray")
        if (
            current_samples is not None
            and radius is not None
            and hasattr(self.renderer, "render_step_size")
        ):
            self.renderer.render_step_size = 1.732 * 2 * float(radius) / float(current_samples)

        try:
            self.eval()
            with torch.no_grad():
                if self._preview_uses_rasterizer():
                    out = self.renderer(
                        mvp_mtx=preview_camera["mvp_mtx"],
                        c2w=preview_camera["c2w"],
                        camera_positions=preview_camera["camera_positions"],
                        light_positions=preview_camera["light_positions"],
                        height=height,
                        width=width,
                        render_rgb=render_mode in {"rgb", "pbr"},
                    )
                else:
                    out = self.renderer(
                        rays_o=preview_camera["rays_o"],
                        rays_d=preview_camera["rays_d"],
                        light_positions=preview_camera["light_positions"],
                    )
                return self._compose_preview_image(
                    out,
                    render_mode=render_mode,
                    camera_positions=preview_camera["camera_positions"],
                )
        finally:
            if old_samples is not None:
                self._safe_preview_cfg_set("num_samples_per_ray", old_samples)
            if old_chunk is not None:
                self._safe_preview_cfg_set("eval_chunk_size", old_chunk)
            restored_samples = self._safe_preview_cfg_get("num_samples_per_ray")
            restored_radius = self._safe_preview_cfg_get("radius")
            if (
                restored_samples is not None
                and restored_radius is not None
                and hasattr(self.renderer, "render_step_size")
            ):
                self.renderer.render_step_size = (
                    1.732 * 2 * float(restored_radius) / float(restored_samples)
                )
            if old_mode:
                self.train()
            else:
                self.eval()

    def _safe_preview_cfg_get(self, name: str) -> Optional[Any]:
        try:
            return getattr(self.renderer.cfg, name)
        except Exception:
            return None

    def _safe_preview_cfg_set(self, name: str, value: Any) -> bool:
        try:
            setattr(self.renderer.cfg, name, value)
            return True
        except Exception:
            return False

    def _preview_uses_rasterizer(self) -> bool:
        renderer_type = str(getattr(self.cfg, "renderer_type", "")).lower()
        return "rasterizer" in renderer_type

    def _compose_preview_image(
        self,
        out: Dict[str, Any],
        *,
        render_mode: str,
        camera_positions: torch.Tensor,
    ) -> np.ndarray:
        comp_rgb = out.get("comp_rgb")
        comp_normal = out.get("comp_normal")
        opacity = out.get("opacity")
        depth = out.get("depth")

        if render_mode == "normal":
            if comp_normal is not None:
                return self._preview_tensor_to_image(comp_normal[0])
            raise KeyError("comp_normal not available")

        if render_mode == "wireframe":
            if comp_normal is not None or depth is not None or opacity is not None:
                return self._build_wireframe_preview(
                    comp_normal=comp_normal[0] if comp_normal is not None else None,
                    depth=depth[0] if depth is not None else None,
                    opacity=opacity[0] if opacity is not None else None,
                )
            raise KeyError("wireframe data not available")

        if render_mode == "pbr":
            if comp_normal is not None:
                return self._build_pbr_preview(
                    base_rgb=comp_rgb[0] if comp_rgb is not None else None,
                    comp_normal=comp_normal[0],
                    opacity=opacity[0] if opacity is not None else None,
                    camera_position=camera_positions[0],
                )
            if comp_rgb is not None:
                return self._preview_tensor_to_image(comp_rgb[0])
            raise KeyError("pbr preview data not available")

        if comp_rgb is not None:
            return self._preview_tensor_to_image(comp_rgb[0])
        if comp_normal is not None:
            return self._preview_tensor_to_image(comp_normal[0])
        raise KeyError("preview image not available")

    def _preview_tensor_to_image(self, image: torch.Tensor) -> np.ndarray:
        img = image.detach().float().clamp(0.0, 1.0)
        if img.ndim == 2:
            img = img.unsqueeze(-1)
        if img.shape[-1] == 1:
            img = img.repeat(1, 1, 3)
        return (img * 255.0).to(torch.uint8).cpu().numpy()

    def _build_wireframe_preview(
        self,
        *,
        comp_normal: Optional[torch.Tensor],
        depth: Optional[torch.Tensor],
        opacity: Optional[torch.Tensor],
    ) -> np.ndarray:
        edge = None

        if comp_normal is not None:
            normal = comp_normal.detach().float() * 2.0 - 1.0
            grad_x = torch.zeros_like(normal[..., :1])
            grad_y = torch.zeros_like(normal[..., :1])
            grad_x[:, :-1] = (normal[:, 1:] - normal[:, :-1]).abs().mean(dim=-1, keepdim=True)
            grad_y[:-1, :] = (normal[1:, :] - normal[:-1, :]).abs().mean(dim=-1, keepdim=True)
            edge = grad_x + grad_y

        if depth is not None:
            depth_img = depth.detach().float()
            if depth_img.ndim == 2:
                depth_img = depth_img.unsqueeze(-1)
            depth_grad = torch.zeros_like(depth_img)
            depth_grad[:, :-1] += (depth_img[:, 1:] - depth_img[:, :-1]).abs()
            depth_grad[:-1, :] += (depth_img[1:, :] - depth_img[:-1, :]).abs()
            edge = depth_grad if edge is None else edge + depth_grad

        if opacity is not None:
            alpha = opacity.detach().float()
            alpha_grad = torch.zeros_like(alpha)
            alpha_grad[:, :-1] += (alpha[:, 1:] - alpha[:, :-1]).abs()
            alpha_grad[:-1, :] += (alpha[1:, :] - alpha[:-1, :]).abs()
            edge = alpha_grad if edge is None else edge + alpha_grad * 2.0

        if edge is None:
            raise KeyError("wireframe preview requires normal/depth/opacity")

        edge = edge.clamp_min(0.0)
        edge = edge / edge.amax().clamp_min(1e-6)
        edge = edge.pow(0.6)
        edge = (edge > 0.18).float() * edge
        rgb = edge.repeat(1, 1, 3)
        return self._preview_tensor_to_image(rgb)

    def _build_pbr_preview(
        self,
        *,
        base_rgb: Optional[torch.Tensor],
        comp_normal: torch.Tensor,
        opacity: Optional[torch.Tensor],
        camera_position: torch.Tensor,
    ) -> np.ndarray:
        normal = F.normalize(comp_normal.detach().float() * 2.0 - 1.0, dim=-1)
        albedo = (
            base_rgb.detach().float().clamp(0.0, 1.0)
            if base_rgb is not None
            else torch.full_like(normal, 0.75)
        )

        view_dir = F.normalize(camera_position.view(1, 1, 3), dim=-1)
        light_dir = view_dir
        half_vec = F.normalize(light_dir + view_dir, dim=-1)

        diffuse = (normal * light_dir).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
        specular = (normal * half_vec).sum(dim=-1, keepdim=True).clamp(0.0, 1.0).pow(32.0)

        shaded = albedo * (0.18 + 0.72 * diffuse) + 0.18 * specular
        shaded = shaded.clamp(0.0, 1.0)

        if opacity is not None:
            alpha = opacity.detach().float().clamp(0.0, 1.0)
            bg = torch.full_like(shaded, 0.04)
            shaded = torch.lerp(bg, shaded, alpha)

        return self._preview_tensor_to_image(shaded)

    def _build_preview_camera(
        self,
        *,
        azimuth_deg: float,
        elevation_deg: float,
        distance: float,
        fovy_deg: float,
        width: int,
        height: int,
    ) -> Dict[str, torch.Tensor]:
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
        proj_mtx = get_projection_matrix(
            fovy,
            float(width) / float(max(1, height)),
            0.01,
            100.0,
        )
        mvp_mtx = get_mvp_matrix(c2w4x4, proj_mtx)
        light_positions = camera_position
        return {
            "rays_o": rays_o,
            "rays_d": rays_d,
            "light_positions": light_positions,
            "camera_positions": camera_position,
            "c2w": c2w4x4,
            "mvp_mtx": mvp_mtx,
        }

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
