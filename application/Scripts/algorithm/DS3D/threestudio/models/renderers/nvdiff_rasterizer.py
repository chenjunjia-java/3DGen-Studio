import math
from dataclasses import dataclass
from einops import repeat

import torch
import torch.nn.functional as F

import threestudio
from threestudio.models.background.base import BaseBackground
from threestudio.models.geometry.base import BaseImplicitGeometry
from threestudio.models.materials.base import BaseMaterial
from threestudio.models.renderers.base import Rasterizer, VolumeRenderer
from threestudio.utils.misc import get_device
from threestudio.utils.rasterize import NVDiffRasterizerContext
from threestudio.utils.typing import *

def c2wtow2c(c2w):
    """transfer camera2world to world2camera matrix"""

    w2c: Float[Tensor, "B 4 4"] = torch.zeros(c2w.shape[0], 4, 4).to(c2w)
    w2c[:, :3, :3] = c2w[:, :3, :3].permute(0, 2, 1)
    w2c[:, :3, 3:] = -c2w[:, :3, :3].permute(0, 2, 1) @ c2w[:, :3, 3:]
    w2c[:, 3, 3] = 1.0

    return w2c


def homo_proj(p: Float[Tensor, "B n 3"], matrix: Float[Tensor, "B 4 4"]):
    # NOTE that only at homo_weight = 1

    r_p: Float[Tensor, "B n 3"] = (matrix[:, :3, :3] @ p.transpose(2, 1)).transpose(
        2, 1
    )
    t_p: Float[Tensor, "B 1 3"] = matrix[:, :3, 3][:, None, :]
    return r_p + t_p


@threestudio.register("nvdiff-rasterizer")
class NVDiffRasterizer(Rasterizer):
    @dataclass
    class Config(VolumeRenderer.Config):
        context_type: str = "gl"

    cfg: Config

    def configure(
        self,
        geometry: BaseImplicitGeometry,
        material: BaseMaterial,
        background: BaseBackground,
    ) -> None:
        super().configure(geometry, material, background)
        self.ctx = NVDiffRasterizerContext(self.cfg.context_type, get_device())

    def depth_normalization(
        self,
        depth,
        camera_distances=None,
        radius=1.
    ):
        depth_tmp = depth

        camera_distances = camera_distances.reshape(-1, 1, 1, 1)

        near = camera_distances - radius * math.sqrt(3)
        far = camera_distances + radius * math.sqrt(3)

        depth_norm = (far - depth_tmp) / (far - near)

        depth_norm = torch.clamp(depth_norm, 0, 1)

        return depth_norm

    def forward(
        self,
        mvp_mtx: Float[Tensor, "B 4 4"],
        camera_positions: Float[Tensor, "B 3"],
        light_positions: Float[Tensor, "B 3"],
        height: int,
        width: int,
        render_rgb: bool = True,
        render_visibility_map: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        batch_size = mvp_mtx.shape[0]
        mesh = self.geometry.isosurface()

        v_pos_clip: Float[Tensor, "B Nv 4"] = self.ctx.vertex_transform(
            mesh.v_pos, mvp_mtx
        )
        rast, _ = self.ctx.rasterize(v_pos_clip, mesh.t_pos_idx, (height, width))
        mask = rast[..., 3:] > 0
        mask_aa = self.ctx.antialias(mask.float(), rast, v_pos_clip, mesh.t_pos_idx)

        out = {"opacity": mask_aa, "mesh": mesh}

        gb_normal, _ = self.ctx.interpolate_one(mesh.v_nrm, rast, mesh.t_pos_idx)
        gb_normal = F.normalize(gb_normal, dim=-1)
        gb_normal_aa = torch.lerp(
            torch.zeros_like(gb_normal), (gb_normal + 1.0) / 2.0, mask.float()
        )
        gb_normal_aa = self.ctx.antialias(
            gb_normal_aa, rast, v_pos_clip, mesh.t_pos_idx
        )
        out.update({"comp_normal": gb_normal_aa})  # in [0, 1]

        # for depth
        w2c = c2wtow2c(kwargs["c2w"])
        batch_v_pos = repeat(mesh.v_pos, "n c -> b n c", b=batch_size)
        camera_v_pos = homo_proj(batch_v_pos, w2c)
        depth = -camera_v_pos[..., 2:].contiguous()
        depth, _ = self.ctx.interpolate(depth, rast, mesh.t_pos_idx)

        out["depth"] = depth

        # if render_visibility_map:
            # verts = mesh.v_pos
            # faces = mesh.t_pos_idx
            # t_center = verts[faces].mean(dim=1)  # (T,3)
            # t_normals = mesh.v_nrm[faces].mean(dim=1)  # (T,3)
            # t_normals = t_center + t_normals
            # w_t_normals = F.normalize(t_normals, dim=-1)  # (T,3)
            #
            # t_viewdirs = F.normalize(
            #     camera_positions.unsqueeze(1) - t_center.unsqueeze(0),
            #     p=2, dim=-1
            # )  # (n_cam, T, 3)
            # dots = torch.einsum('ntc,tc->nt', t_viewdirs, w_t_normals)  # (n_cam, T)
            # max_dots, _ = dots.max(dim=0)  # (T,)
            #
            # x = (max_dots - 0.0) / (0.5 - 0.0)
            # x = x.clamp(0.0, 1.0)
            # visibility = x * x * (3.0 - 2.0 * x)  # smoothstep(x)
            #
            # visibility = 1. - visibility
            #
            # visibility_map = visibility.unsqueeze(0).unsqueeze(-1).expand(
            #     batch_size, visibility.shape[0], 1
            # ).contiguous()  # (B, T, 1)
            # visibility_map, _ = self.ctx.interpolate(visibility_map, rast, mesh.t_pos_idx)
            # out.update({"visibility_map": visibility_map.detach()})

        if render_rgb:
            selector = mask[..., 0]

            gb_pos, _ = self.ctx.interpolate_one(mesh.v_pos, rast, mesh.t_pos_idx)
            gb_viewdirs = F.normalize(
                gb_pos - camera_positions[:, None, None, :], dim=-1
            )
            gb_light_positions = light_positions[:, None, None, :].expand(
                -1, height, width, -1
            )

            positions = gb_pos[selector]
            geo_out = self.geometry(positions, output_normal=False)

            extra_geo_info = {}
            if self.material.requires_normal:
                extra_geo_info["shading_normal"] = gb_normal[selector]
            if self.material.requires_tangent:
                gb_tangent, _ = self.ctx.interpolate_one(
                    mesh.v_tng, rast, mesh.t_pos_idx
                )
                gb_tangent = F.normalize(gb_tangent, dim=-1)
                extra_geo_info["tangent"] = gb_tangent[selector]

            rgb_fg = self.material(
                viewdirs=gb_viewdirs[selector],
                positions=positions,
                light_positions=gb_light_positions[selector],
                **extra_geo_info,
                **geo_out
            )
            gb_rgb_fg = torch.zeros(batch_size, height, width, 3).to(rgb_fg)
            gb_rgb_fg[selector] = rgb_fg

            gb_rgb_bg = self.background(dirs=gb_viewdirs)
            gb_rgb = torch.lerp(gb_rgb_bg, gb_rgb_fg, mask.float())
            gb_rgb_aa = self.ctx.antialias(gb_rgb, rast, v_pos_clip, mesh.t_pos_idx)

            out.update({"comp_rgb": gb_rgb_aa, "comp_rgb_bg": gb_rgb_bg})

        return out
