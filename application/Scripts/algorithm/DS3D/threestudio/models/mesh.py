from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

import threestudio
from threestudio.utils.ops import dot
from threestudio.utils.typing import *


class Mesh:
    def __init__(
        self, v_pos: Float[Tensor, "Nv 3"], t_pos_idx: Integer[Tensor, "Nf 3"], **kwargs
    ) -> None:
        self.v_pos: Float[Tensor, "Nv 3"] = v_pos
        self.t_pos_idx: Integer[Tensor, "Nf 3"] = t_pos_idx
        self._v_nrm: Optional[Float[Tensor, "Nv 3"]] = None
        self._v_tng: Optional[Float[Tensor, "Nv 3"]] = None
        self._v_tex: Optional[Float[Tensor, "Nt 3"]] = None
        self._t_tex_idx: Optional[Float[Tensor, "Nf 3"]] = None
        self._v_rgb: Optional[Float[Tensor, "Nv 3"]] = None
        self._edges: Optional[Integer[Tensor, "Ne 2"]] = None
        self.extras: Dict[str, Any] = {}
        for k, v in kwargs.items():
            self.add_extra(k, v)

    def add_extra(self, k, v) -> None:
        self.extras[k] = v

    def remove_outlier(self, outlier_n_faces_threshold: Union[int, float]) -> Mesh:
        if self.requires_grad:
            threestudio.debug("Mesh is differentiable, not removing outliers")
            return self

        # use trimesh to first split the mesh into connected components
        # then remove the components with less than n_face_threshold faces
        import trimesh

        # construct a trimesh object
        mesh = trimesh.Trimesh(
            vertices=self.v_pos.detach().cpu().numpy(),
            faces=self.t_pos_idx.detach().cpu().numpy(),
        )

        # split the mesh into connected components
        components = mesh.split(only_watertight=False)
        # log the number of faces in each component
        threestudio.debug(
            "Mesh has {} components, with faces: {}".format(
                len(components), [c.faces.shape[0] for c in components]
            )
        )

        # Handle empty mesh case - return original mesh if no components found
        if len(components) == 0:
            threestudio.warn(
                "Mesh has no connected components, skipping outlier removal. "
                "This may indicate a degenerate or empty mesh."
            )
            return self

        n_faces_threshold: int
        if isinstance(outlier_n_faces_threshold, float):
            # set the threshold to the number of faces in the largest component multiplied by outlier_n_faces_threshold
            n_faces_threshold = int(
                max([c.faces.shape[0] for c in components]) * outlier_n_faces_threshold
            )
        else:
            # set the threshold directly to outlier_n_faces_threshold
            n_faces_threshold = outlier_n_faces_threshold

        # log the threshold
        threestudio.debug(
            "Removing components with less than {} faces".format(n_faces_threshold)
        )

        # remove the components with less than n_face_threshold faces
        components = [c for c in components if c.faces.shape[0] >= n_faces_threshold]

        # log the number of faces in each component after removing outliers
        threestudio.debug(
            "Mesh has {} components after removing outliers, with faces: {}".format(
                len(components), [c.faces.shape[0] for c in components]
            )
        )
        # merge the components
        mesh = trimesh.util.concatenate(components)

        # convert back to our mesh format
        v_pos = torch.from_numpy(mesh.vertices).to(self.v_pos)
        t_pos_idx = torch.from_numpy(mesh.faces).to(self.t_pos_idx)

        clean_mesh = Mesh(v_pos, t_pos_idx)
        # keep the extras unchanged

        if len(self.extras) > 0:
            clean_mesh.extras = self.extras
            threestudio.debug(
                f"The following extra attributes are inherited from the original mesh unchanged: {list(self.extras.keys())}"
            )
        return clean_mesh

    @property
    def requires_grad(self):
        return self.v_pos.requires_grad

    @property
    def v_nrm(self):
        if self._v_nrm is None:
            self._v_nrm = self._compute_vertex_normal()
        return self._v_nrm

    @property
    def v_tng(self):
        if self._v_tng is None:
            self._v_tng = self._compute_vertex_tangent()
        return self._v_tng

    @property
    def v_tex(self):
        if self._v_tex is None:
            self._v_tex, self._t_tex_idx = self._unwrap_uv()
        return self._v_tex

    @property
    def t_tex_idx(self):
        if self._t_tex_idx is None:
            self._v_tex, self._t_tex_idx = self._unwrap_uv()
        return self._t_tex_idx

    @property
    def v_rgb(self):
        return self._v_rgb

    @property
    def edges(self):
        if self._edges is None:
            self._edges = self._compute_edges()
        return self._edges

    def _compute_vertex_normal(self):
        i0 = self.t_pos_idx[:, 0]
        i1 = self.t_pos_idx[:, 1]
        i2 = self.t_pos_idx[:, 2]

        v0 = self.v_pos[i0, :]
        v1 = self.v_pos[i1, :]
        v2 = self.v_pos[i2, :]

        face_normals = torch.cross(v1 - v0, v2 - v0)

        # Splat face normals to vertices
        v_nrm = torch.zeros_like(self.v_pos)
        v_nrm.scatter_add_(0, i0[:, None].repeat(1, 3), face_normals)
        v_nrm.scatter_add_(0, i1[:, None].repeat(1, 3), face_normals)
        v_nrm.scatter_add_(0, i2[:, None].repeat(1, 3), face_normals)

        # Normalize, replace zero (degenerated) normals with some default value
        v_nrm = torch.where(
            dot(v_nrm, v_nrm) > 1e-20, v_nrm, torch.as_tensor([0.0, 0.0, 1.0]).to(v_nrm)
        )
        v_nrm = F.normalize(v_nrm, dim=1)

        if torch.is_anomaly_enabled():
            assert torch.all(torch.isfinite(v_nrm))

        return v_nrm

    def _compute_vertex_tangent(self):
        vn_idx = [None] * 3
        pos = [None] * 3
        tex = [None] * 3
        for i in range(0, 3):
            pos[i] = self.v_pos[self.t_pos_idx[:, i]]
            tex[i] = self.v_tex[self.t_tex_idx[:, i]]
            # t_nrm_idx is always the same as t_pos_idx
            vn_idx[i] = self.t_pos_idx[:, i]

        tangents = torch.zeros_like(self.v_nrm)
        tansum = torch.zeros_like(self.v_nrm)

        # Compute tangent space for each triangle
        uve1 = tex[1] - tex[0]
        uve2 = tex[2] - tex[0]
        pe1 = pos[1] - pos[0]
        pe2 = pos[2] - pos[0]

        nom = pe1 * uve2[..., 1:2] - pe2 * uve1[..., 1:2]
        denom = uve1[..., 0:1] * uve2[..., 1:2] - uve1[..., 1:2] * uve2[..., 0:1]

        # Avoid division by zero for degenerated texture coordinates
        tang = nom / torch.where(
            denom > 0.0, torch.clamp(denom, min=1e-6), torch.clamp(denom, max=-1e-6)
        )

        # Update all 3 vertices
        for i in range(0, 3):
            idx = vn_idx[i][:, None].repeat(1, 3)
            tangents.scatter_add_(0, idx, tang)  # tangents[n_i] = tangents[n_i] + tang
            tansum.scatter_add_(
                0, idx, torch.ones_like(tang)
            )  # tansum[n_i] = tansum[n_i] + 1
        tangents = tangents / tansum

        # Normalize and make sure tangent is perpendicular to normal
        tangents = F.normalize(tangents, dim=1)
        tangents = F.normalize(tangents - dot(tangents, self.v_nrm) * self.v_nrm)

        if torch.is_anomaly_enabled():
            assert torch.all(torch.isfinite(tangents))

        return tangents

    def _unwrap_uv(
        self, xatlas_chart_options: dict = {}, xatlas_pack_options: dict = {}
    ):
        threestudio.info("Using xatlas to perform UV unwrapping, may take a while ...")

        import xatlas

        atlas = xatlas.Atlas()
        atlas.add_mesh(
            self.v_pos.detach().cpu().numpy(),
            self.t_pos_idx.cpu().numpy(),
        )
        co = xatlas.ChartOptions()
        po = xatlas.PackOptions()
        for k, v in xatlas_chart_options.items():
            setattr(co, k, v)
        for k, v in xatlas_pack_options.items():
            setattr(po, k, v)
        atlas.generate(co, po)
        vmapping, indices, uvs = atlas.get_mesh(0)
        vmapping = (
            torch.from_numpy(
                vmapping.astype(np.uint64, casting="same_kind").view(np.int64)
            )
            .to(self.v_pos.device)
            .long()
        )
        uvs = torch.from_numpy(uvs).to(self.v_pos.device).float()
        indices = (
            torch.from_numpy(
                indices.astype(np.uint64, casting="same_kind").view(np.int64)
            )
            .to(self.v_pos.device)
            .long()
        )
        return uvs, indices

    def unwrap_uv(
        self, xatlas_chart_options: dict = {}, xatlas_pack_options: dict = {}
    ):
        self._v_tex, self._t_tex_idx = self._unwrap_uv(
            xatlas_chart_options, xatlas_pack_options
        )

    def unwrap_uv_optimized(
        self,
        island_padding: float = 4.0,
        max_chart_area: float = 0.0,
        max_boundary_length: float = 0.0,
        normal_deviation_weight: float = 2.0,
        normal_seam_weight: float = 4.0,
        texture_seam_weight: float = 0.5,
        cost_smoothing_weight: float = 0.0,
    ) -> None:
        """
        Perform optimized UV unwrapping with enhanced parameters for better UV space utilization.

        Args:
            island_padding: Padding between UV islands (in pixels).
            max_chart_area: Maximum chart area threshold (0 = no limit).
            max_boundary_length: Maximum boundary length threshold (0 = no limit).
            normal_deviation_weight: Weight for normal deviation in charting.
            normal_seam_weight: Weight for normal seams in charting.
            texture_seam_weight: Weight for texture seams in charting.
            cost_smoothing_weight: Weight for cost smoothing in charting.
        """
        threestudio.info("Performing optimized UV unwrapping...")

        import xatlas

        # Set up chart options with optimized parameters
        chart_options = {
            "max_chart_area": max_chart_area,
            "max_boundary_length": max_boundary_length,
            "normal_deviation_weight": normal_deviation_weight,
            "normal_seam_weight": normal_seam_weight,
            "texture_seam_weight": texture_seam_weight,
            "cost_smoothing_weight": cost_smoothing_weight,
        }

        # Set up pack options with optimized parameters
        pack_options = {
            "padding": island_padding,
            "texels_per_unit": 0.0,  # Auto-compute
            "resolution": 0,  # Auto-compute based on texture size
            "block_align": False,
            "brute_force": False,  # Use faster algorithm
        }

        self._v_tex, self._t_tex_idx = self._unwrap_uv(chart_options, pack_options)
        threestudio.info("Optimized UV unwrapping complete.")

    def set_vertex_color(self, v_rgb):
        assert v_rgb.shape[0] == self.v_pos.shape[0]
        self._v_rgb = v_rgb

    def _compute_edges(self):
        # Compute edges
        edges = torch.cat(
            [
                self.t_pos_idx[:, [0, 1]],
                self.t_pos_idx[:, [1, 2]],
                self.t_pos_idx[:, [2, 0]],
            ],
            dim=0,
        )
        edges = edges.sort()[0]
        edges = torch.unique(edges, dim=0)
        return edges

    def normal_consistency(self) -> Float[Tensor, ""]:
        edge_nrm: Float[Tensor, "Ne 2 3"] = self.v_nrm[self.edges]
        nc = (
            1.0 - torch.cosine_similarity(edge_nrm[:, 0], edge_nrm[:, 1], dim=-1)
        ).mean()
        return nc

    def _laplacian_uniform(self):
        # from stable-dreamfusion
        # https://github.com/ashawkey/stable-dreamfusion/blob/8fb3613e9e4cd1ded1066b46e80ca801dfb9fd06/nerf/renderer.py#L224
        verts, faces = self.v_pos, self.t_pos_idx

        V = verts.shape[0]
        F = faces.shape[0]

        # Neighbor indices
        ii = faces[:, [1, 2, 0]].flatten()
        jj = faces[:, [2, 0, 1]].flatten()
        adj = torch.stack([torch.cat([ii, jj]), torch.cat([jj, ii])], dim=0).unique(
            dim=1
        )
        adj_values = torch.ones(adj.shape[1]).to(verts)

        # Diagonal indices
        diag_idx = adj[0]

        # Build the sparse matrix
        idx = torch.cat((adj, torch.stack((diag_idx, diag_idx), dim=0)), dim=1)
        values = torch.cat((-adj_values, adj_values))

        # The coalesce operation sums the duplicate indices, resulting in the
        # correct diagonal
        return torch.sparse_coo_tensor(idx, values, (V, V)).coalesce()

    def laplacian(self) -> Float[Tensor, ""]:
        with torch.no_grad():
            L = self._laplacian_uniform()
        v = self.v_pos
        # CUDA sparse-dense matmul has no fp16/bf16 implementation, and autocast
        # may still downcast this op even when v is nominally float32.
        if v.is_cuda:
            with torch.amp.autocast("cuda", enabled=False):
                Lf = torch.sparse_coo_tensor(
                    L.indices(), L.values().float(), L.shape, device=L.device
                ).coalesce()
                diff = Lf.mm(v.float())
                loss = diff.norm(dim=1).mean()
            if v.dtype in (torch.float16, torch.bfloat16):
                loss = loss.to(v.dtype)
        else:
            loss = L.mm(v).norm(dim=1).mean()
        return loss

    def quad_remesh(
        self,
        quad_vertex_count: int = -1,
        quad_rosy: int = 4,
        quad_crease_angle: float = -1.0,
        quad_smooth_iter: int = 2,
        quad_align_to_boundaries: bool = False,
    ) -> "Mesh":
        """
        Convert triangular mesh to quad mesh using pynim.

        Args:
            quad_vertex_count: Target vertex count. -1 means keep original vertex count.
            quad_rosy: Rotationally symmetric field direction (4 for quad).
            quad_crease_angle: Crease angle for feature preservation. -1 means automatic.
            quad_smooth_iter: Number of smoothing iterations.
            quad_align_to_boundaries: Whether to align to mesh boundaries.

        Returns:
            A new Mesh object with quad topology.
        """
        import trimesh

        try:
            import pynim
        except ImportError:
            threestudio.warn(
                "pynim not installed. Please install it with: pip install pynim"
            )
            return self

        threestudio.info("Performing quad remeshing...")

        # Convert to numpy for pynim processing (CPU only)
        v_pos_np = self.v_pos.detach().cpu().numpy().astype(np.float64)
        t_pos_idx_np = self.t_pos_idx.detach().cpu().numpy().astype(np.int64)

        # Create trimesh for validation
        trimesh_obj = trimesh.Trimesh(vertices=v_pos_np, faces=t_pos_idx_np)

        # Perform quad remeshing using pynim
        try:
            v_remesh, f_remesh = pynim.remesh(
                v_pos_np,
                t_pos_idx_np,
                quad_vertex_count,
                rosy=quad_rosy,
                posy=4,
                creaseAngle=quad_crease_angle,
                smooth_iter=quad_smooth_iter,
                align_to_boundaries=quad_align_to_boundaries,
            )
        except Exception as e:
            threestudio.warn(f"Quad remeshing failed: {e}. Returning original mesh.")
            return self

        # Convert back to torch tensors
        v_remesh = torch.from_numpy(v_remesh).to(self.v_pos.device).float()
        f_remesh = torch.from_numpy(f_remesh.astype(np.int64)).to(self.t_pos_idx.device)

        threestudio.info(
            f"Quad remeshing complete: {v_remesh.shape[0]} vertices, {f_remesh.shape[0]} faces"
        )

        return Mesh(v_remesh, f_remesh)

    def triangle_remesh(
        self,
        triangle_average_edge_length_multiplier: Optional[float] = None,
        triangle_remesh_steps: int = 10,
        triangle_vertex_count: int = -1,
    ) -> "Mesh":
        """
        Perform high-quality triangle remeshing using gpytoolbox.

        Args:
            triangle_average_edge_length_multiplier: Multiplier for average edge length.
                If None, computed automatically from target vertex count.
            triangle_remesh_steps: Number of remeshing steps for topology optimization.
            triangle_vertex_count: Target vertex count. -1 means keep original vertex count.

        Returns:
            A new Mesh object with optimized triangle topology.
        """
        import trimesh

        try:
            import gpytoolbox
        except ImportError:
            threestudio.warn(
                "gpytoolbox not installed. Please install it with: pip install gpytoolbox"
            )
            return self

        threestudio.info("Performing triangle remeshing...")

        # Convert to numpy for gpytoolbox processing (CPU only)
        v_pos_np = self.v_pos.detach().cpu().numpy().astype(np.float64)
        t_pos_idx_np = self.t_pos_idx.detach().cpu().numpy().astype(np.int64)

        current_vertex_count = v_pos_np.shape[0]

        # Handle vertex count adjustment
        if triangle_vertex_count > 0 and triangle_vertex_count != current_vertex_count:
            if triangle_vertex_count < current_vertex_count:
                # Decimate mesh
                threestudio.info(
                    f"Decimating mesh from {current_vertex_count} to {triangle_vertex_count} vertices..."
                )
                try:
                    v_pos_np, t_pos_idx_np = gpytoolbox.decimate(
                        v_pos_np, t_pos_idx_np, triangle_vertex_count
                    )
                except Exception as e:
                    threestudio.warn(f"Decimation failed: {e}. Using original mesh.")
            else:
                # Subdivide mesh
                threestudio.info(
                    f"Subdividing mesh from {current_vertex_count} to {triangle_vertex_count} vertices..."
                )
                try:
                    v_pos_np, t_pos_idx_np = gpytoolbox.subdivide(
                        v_pos_np, t_pos_idx_np, iters=1
                    )
                except Exception as e:
                    threestudio.warn(f"Subdivision failed: {e}. Using original mesh.")

        # Compute target edge length if not specified
        if triangle_average_edge_length_multiplier is None:
            # Estimate average edge length from current mesh
            trimesh_obj = trimesh.Trimesh(vertices=v_pos_np, faces=t_pos_idx_np)
            edges = trimesh_obj.edges_unique
            edge_lengths = np.linalg.norm(
                v_pos_np[edges[:, 0]] - v_pos_np[edges[:, 1]], axis=1
            )
            avg_edge_length = np.mean(edge_lengths)
            triangle_average_edge_length_multiplier = avg_edge_length
        else:
            # Compute from multiplier
            trimesh_obj = trimesh.Trimesh(vertices=v_pos_np, faces=t_pos_idx_np)
            edges = trimesh_obj.edges_unique
            edge_lengths = np.linalg.norm(
                v_pos_np[edges[:, 0]] - v_pos_np[edges[:, 1]], axis=1
            )
            avg_edge_length = np.mean(edge_lengths)
            triangle_average_edge_length_multiplier = (
                avg_edge_length * triangle_average_edge_length_multiplier
            )

        # Perform Botsch remeshing for topology optimization
        try:
            v_remesh, f_remesh = gpytoolbox.remesh_botsch(
                v_pos_np,
                t_pos_idx_np,
                triangle_remesh_steps,
                h=triangle_average_edge_length_multiplier,
            )
        except Exception as e:
            threestudio.warn(f"Botsch remeshing failed: {e}. Returning current mesh.")
            v_remesh, f_remesh = v_pos_np, t_pos_idx_np

        # Convert back to torch tensors
        v_remesh = torch.from_numpy(v_remesh).to(self.v_pos.device).float()
        f_remesh = torch.from_numpy(f_remesh.astype(np.int64)).to(self.t_pos_idx.device)

        threestudio.info(
            f"Triangle remeshing complete: {v_remesh.shape[0]} vertices, {f_remesh.shape[0]} faces"
        )

        return Mesh(v_remesh, f_remesh)
