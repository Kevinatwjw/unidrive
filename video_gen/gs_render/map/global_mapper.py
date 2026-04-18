import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from geometry.pose_utils import world2ego_from_ego2global
from geometry.point_transform import (
    points_ego_to_world,
    points_world_to_ego,
    quat_ego_to_world,
    quat_world_to_ego,
)

from .semantic_config import SemanticConfig

# =============================================================================
# Helper Functions: SH Utils (Reference: Official Gaussian Splatting)
# =============================================================================
# SH Constant for Order 0 (DC component)
C0 = 0.28209479177387814

def sh2rgb(sh_dc: torch.Tensor) -> torch.Tensor:
    """
    将 SH DC 分量转换为 RGB 颜色 (Inria Official Logic)。
    公式: RGB = SH * C0 + 0.5
    Assumption: SH was produced by RGB2SH ((rgb - 0.5) / C0)
    """
    return sh_dc * C0 + 0.5


def alpha_t(
    t_tensor: torch.Tensor,
    t0: torch.Tensor,
    alpha: torch.Tensor,
    gamma0: torch.Tensor,
    gamma1: float = 0.1,
) -> torch.Tensor:
    """DGGT-style temporal decay for static opacity."""
    gamma1_tensor = torch.tensor(gamma1, device=alpha.device, dtype=alpha.dtype)
    sigma = torch.log(gamma1_tensor) / (gamma0**2 + 1e-6)
    decay_factor = torch.exp(sigma * (t_tensor - t0) ** 2)
    return alpha * decay_factor


# =============================================================================
# Differentiable Scene Aggregator (训练用)
# =============================================================================


class DifferentiableSceneAggregator:
    """
    专门用于训练阶段的可微场景聚合器。

    设计目标：
    1. 保留梯度，允许损失回传到每一帧的高斯参数。
    2. 不进行体素降采样（不可微），保持完整的时序约束。
    3. 全部使用 PyTorch 原生算子，保证可微性。

    使用方式：
        aggregator = DifferentiableSceneAggregator()
        render_inputs = aggregator.aggregate_and_distribute(model_outputs)
    """

    def __init__(self) -> None:
        self.logger = logging.getLogger(self.__class__.__name__)

    def aggregate_and_distribute(
        self,
        model_outputs: Dict[str, torch.Tensor],
        ego2global_batch: Optional[torch.Tensor] = None,
    ) -> List[Dict[str, torch.Tensor]]:
        """
        输入:
            model_outputs:
                ModelWrapper 的输出字典，字段至少包含：
                - 'xyz': [T, N, 3] 或 [B, T, N, 3]
                - 'rot': [T, N, 4] 或 [B, T, N, 4]
                - 'scale': [T, N, 3] 或 [B, T, N, 3]
                - 'opacity': [T, N, 1] 或 [B, T, N, 1]
                - 'rgb_sh': [T, N, D, 3] 或 [B, T, N, D, 3]
                - 'dynamic_mask': [T, N] 或 [B, T, N]
                可选：
                - 'semantic': [T, N] 或 [B, T, N]
                - 'ego2global': [T, 4, 4] 或 [B, T, 4, 4]
            ego2global_batch:
                可选。外部传入的位姿 [T, 4, 4] 或 [B, T, 4, 4]。
                若为 None，则尝试从 model_outputs['ego2global'] 读取。

        返回:
            render_inputs_list:
                长度为 T 的列表，每个元素是一个字典，包含用于渲染第 t 帧的完整高斯数据
                (Global Static + Current Dynamic)，并处于第 t 帧 Ego 坐标系下。
        """
        outputs, ego2global = self._normalize_inputs(model_outputs, ego2global_batch)
        time_steps = outputs['xyz'].shape[0]
        device = outputs['xyz'].device
        t_tensor = torch.arange(time_steps, device=device, dtype=outputs['opacity'].dtype)
        
        # valid_points_mask 和 dynamic_mask 都是必需的，缺失则报错
        # 这些 mask 用于区分：1) 真实点 vs 填充点  2) 静态点 vs 动态点
        valid_mask = outputs.get('valid_points_mask', None)
        dyn_mask = outputs.get('dynamic_mask', None)
        
        if valid_mask is None:
            raise ValueError(
                "Missing 'valid_points_mask' in model outputs. "
                "This mask is required to distinguish real points from padding. "
                "Ensure model_wrapper outputs 'valid_points_mask'."
            )
        if dyn_mask is None:
            raise ValueError(
                "Missing 'dynamic_mask' in model outputs. "
                "This mask is required to distinguish static from dynamic points. "
                "Ensure model_wrapper outputs 'dynamic_mask'."
            )
        
        assert valid_mask.dtype == torch.bool, f"valid_mask dtype: {valid_mask.dtype}"
        assert dyn_mask.dtype == torch.bool, f"dynamic_mask dtype: {dyn_mask.dtype}"
        assert valid_mask.shape == dyn_mask.shape, (
            f"mask shape mismatch: valid={valid_mask.shape}, dyn={dyn_mask.shape}"
        )
        assert valid_mask.shape[:2] == outputs['xyz'].shape[:2], (
            f"mask vs xyz shape: mask={valid_mask.shape[:2]}, xyz={outputs['xyz'].shape[:2]}"
        )

        static_pool_world: Dict[str, List[torch.Tensor]] = {
            'xyz': [],
            'rot': [],
            'scale': [],
            'opacity': [],
            'sh': [],
            'semantic': [],
            'dynamic_mask': [],
        }
        if 'lifespan' in outputs:
            static_pool_world['lifespan'] = []
            static_pool_world['timestamp'] = []

        for t in range(time_steps):
            # 静态有效点 = 有效点 & 非动态点
            static_mask = valid_mask[t] & (~dyn_mask[t])
            if static_mask.sum() == 0:
                continue

            s_xyz = outputs['xyz'][t][static_mask]
            s_rot = outputs['rot'][t][static_mask]
            s_scale = outputs['scale'][t][static_mask]
            s_opac = outputs['opacity'][t][static_mask]
            s_sh = outputs['rgb_sh'][t][static_mask]
            s_sem = None
            if 'semantic' in outputs:
                s_sem = outputs['semantic'][t][static_mask]
            s_gamma = None
            s_t0 = None
            if 'lifespan' in outputs:
                s_gamma = outputs['lifespan'][t][static_mask]
                s_t0 = torch.full(
                    (s_gamma.shape[0], 1),
                    fill_value=float(t),
                    device=device,
                    dtype=s_gamma.dtype,
                )

            pose = ego2global[t].float()
            s_xyz_world, s_rot_world = self._ego_to_world(s_xyz, s_rot, pose)

            static_pool_world['xyz'].append(s_xyz_world)
            static_pool_world['rot'].append(s_rot_world)
            static_pool_world['scale'].append(s_scale)
            static_pool_world['opacity'].append(s_opac)
            static_pool_world['sh'].append(s_sh)

            if s_sem is not None:
                static_pool_world['semantic'].append(s_sem)
            if s_gamma is not None and s_t0 is not None:
                static_pool_world['lifespan'].append(s_gamma)
                static_pool_world['timestamp'].append(s_t0)
            static_pool_world['dynamic_mask'].append(
                torch.zeros(s_xyz.shape[0], dtype=torch.bool, device=device)
            )

        if len(static_pool_world['xyz']) == 0:
            self.logger.warning("No static points found across the sequence.")
            return []

        global_static = self._concat_static_pool(static_pool_world)

        render_inputs_list: List[Dict[str, torch.Tensor]] = []
        for t in range(time_steps):
            pose = ego2global[t].float()
            world2ego = world2ego_from_ego2global(pose)

            bg_xyz_ego, bg_rot_ego = self._world_to_ego(
                global_static['xyz'],
                global_static['rot'],
                world2ego,
            )

            bg_scale = global_static['scale']
            bg_opac = global_static['opacity']
            if 'lifespan' in global_static and 'timestamp' in global_static:
                bg_opac = alpha_t(
                    t_tensor=t_tensor[t],
                    t0=global_static['timestamp'],
                    alpha=global_static['opacity'],
                    gamma0=global_static['lifespan'],
                    gamma1=0.1,
                )
            bg_sh = global_static['sh']
            bg_sem = global_static.get('semantic', None)
            bg_dyn = global_static.get('dynamic_mask', None)

            # 动态有效点 = 有效点 & 动态点
            dyn_valid_mask = valid_mask[t] & dyn_mask[t]
            fg_xyz = outputs['xyz'][t][dyn_valid_mask]
            fg_rot = outputs['rot'][t][dyn_valid_mask]
            fg_scale = outputs['scale'][t][dyn_valid_mask]
            fg_opac = outputs['opacity'][t][dyn_valid_mask]
            fg_sh = outputs['rgb_sh'][t][dyn_valid_mask]

            fg_sem = None
            if 'semantic' in outputs:
                fg_sem = outputs['semantic'][t][dyn_valid_mask]
            fg_dyn = torch.ones(fg_xyz.shape[0], dtype=torch.bool, device=device)

            final_xyz = torch.cat([bg_xyz_ego, fg_xyz], dim=0)
            final_rot = torch.cat([bg_rot_ego, fg_rot], dim=0)
            final_scale = torch.cat([bg_scale, fg_scale], dim=0)
            final_opac = torch.cat([bg_opac, fg_opac], dim=0)
            final_sh = torch.cat([bg_sh, fg_sh], dim=0)

            render_inputs: Dict[str, torch.Tensor] = {
                'xyz': final_xyz,
                'rot': final_rot,
                'scale': final_scale,
                'opacity': final_opac,
                'sh': final_sh,
            }

            if bg_sem is not None and fg_sem is not None:
                render_inputs['semantic'] = torch.cat([bg_sem, fg_sem], dim=0)
            if bg_dyn is not None:
                render_inputs['dynamic_mask'] = torch.cat([bg_dyn, fg_dyn], dim=0)

            render_inputs_list.append(render_inputs)

        return render_inputs_list

    def _normalize_inputs(
        self,
        model_outputs: Dict[str, torch.Tensor],
        ego2global_batch: Optional[torch.Tensor],
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """将输入统一为 [T, ...]，并解析 ego2global。"""
        xyz = model_outputs['xyz']
        if xyz.dim() == 4:
            outputs = {
                k: v[0]
                for k, v in model_outputs.items()
                if isinstance(v, torch.Tensor)
            }
        else:
            outputs = model_outputs

        if ego2global_batch is None:
            if 'ego2global' not in model_outputs:
                raise ValueError("Missing ego2global. Please pass ego2global_batch.")
            ego2global = model_outputs['ego2global']
        else:
            ego2global = ego2global_batch

        if ego2global.dim() == 4:
            ego2global = ego2global[0]

        if ego2global.dim() != 3 or ego2global.shape[-2:] != (4, 4):
            raise ValueError("ego2global must have shape [T, 4, 4] or [B, T, 4, 4].")

        return outputs, ego2global

    def _ego_to_world(
        self,
        xyz: torch.Tensor,
        rot: torch.Tensor,
        ego2global: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Ego 坐标系 -> World 坐标系（可微）"""
        xyz = xyz.float()
        rot = rot.float()
        ego2global = ego2global.float()
        return points_ego_to_world(xyz, ego2global), quat_ego_to_world(rot, ego2global)

    def _world_to_ego(
        self,
        xyz_world: torch.Tensor,
        rot_world: torch.Tensor,
        world2ego: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """World 坐标系 -> Ego 坐标系（可微）"""
        xyz_world = xyz_world.float()
        rot_world = rot_world.float()
        world2ego = world2ego.float()
        return points_world_to_ego(xyz_world, world2ego), quat_world_to_ego(
            rot_world, world2ego
        )

    def _concat_static_pool(
        self,
        static_pool_world: Dict[str, List[torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        """合并静态池中的所有字段。"""
        merged = {
            'xyz': torch.cat(static_pool_world['xyz'], dim=0),
            'rot': torch.cat(static_pool_world['rot'], dim=0),
            'scale': torch.cat(static_pool_world['scale'], dim=0),
            'opacity': torch.cat(static_pool_world['opacity'], dim=0),
            'sh': torch.cat(static_pool_world['sh'], dim=0),
            'dynamic_mask': torch.cat(static_pool_world['dynamic_mask'], dim=0),
        }
        if static_pool_world['semantic']:
            merged['semantic'] = torch.cat(static_pool_world['semantic'], dim=0)
        if static_pool_world.get('lifespan'):
            merged['lifespan'] = torch.cat(static_pool_world['lifespan'], dim=0)
        if static_pool_world.get('timestamp'):
            merged['timestamp'] = torch.cat(static_pool_world['timestamp'], dim=0)
        return merged


# =============================================================================
# Global Scene Aggregator (推理 / Monitor)
# =============================================================================


class GlobalSceneAggregator:
    def __init__(self, device='cpu'):
        self.device = device
        
        # 运行时缓存 (List模式，用于增量聚合)
        self.points_xyz = []
        self.points_rot = []
        self.points_scale = []
        self.points_opacity = []
        self.points_semantic = []
        self.points_dynamic = []
        self.points_sh = []
        
        # 编译后的全局地图 (Tensor模式，用于快速渲染)
        self._static_cache = None
        
        self.frame_count = 0

    # -------------------------------------------------------------------------
    # 功能模块 1: 处理与保存 (Processing & Saving)
    # -------------------------------------------------------------------------
    @torch.no_grad()
    def process_and_save(
        self,
        outputs,
        ego2global,
        frame_info,
        output_root,
        save_full_ply=False,
        save_static_pt=True,
        scene_name=None,
    ):
        """
        核心处理函数：
        1. 导出完整单帧 PLY (Ego坐标系，含动静物体) -> 用于查看当前帧效果
        2. 导出静态中间数据 PT (World坐标系，仅静态) -> 用于后续地图聚合
        
        Args:
            outputs: model_wrapper 输出字典，必须包含 'semantic' 字段
            ego2global: [4, 4] Ego->World 变换矩阵
            frame_info: PKL 中的帧信息字典，必须包含 'token'。
                       对于 2Hz pkl 结构为 {scene_name: [frames...]} 的情况，
                       frame 字典里可能没有 'scene_name'，此时请通过参数 scene_name 传入。
            output_root: 输出根目录（例如 './output/gs_frames'）
            save_full_ply: 是否保存完整单帧 PLY (Ego坐标系，含语义)
            save_static_pt: 是否保存静态数据 PT (World坐标系，含语义)
            scene_name: 可选。外部传入的场景名（推荐用于 2Hz pkl）
        
        目录结构示例:
            output_root/
                scene-0103/
                    3e8750f331d7499e9b5123e9eb70f2e2/
                        gaussian_full.ply          # Ego坐标系完整场景（含动静+语义）
                        gaussian_static.pt         # World坐标系静态数据（含语义）
        """
        # 提取 token 和 scene_name
        token = frame_info.get('token')
        resolved_scene_name = (
            scene_name
            or frame_info.get('scene_name')
            or frame_info.get('scene')
        )
        
        if not token or not resolved_scene_name:
            raise ValueError(
                "Missing token/scene_name. Need frame_info['token'] and either "
                "frame_info['scene_name'] or process_and_save(scene_name=...)."
            )
        
        gpu_device = outputs['xyz'].device
        ego2global = ego2global.to(gpu_device).float()
        
        # 解包数据（确保包含 semantic）
        xyz = outputs['xyz'][0]
        rot = outputs['rot'][0]
        scale = outputs['scale'][0]
        opac = outputs['opacity'][0]
        sh = outputs['rgb_sh'][0]
        sem = outputs['semantic'][0]
        mask = outputs['dynamic_mask'][0]  # True=Dynamic
        valid_mask = outputs.get('valid_points_mask', None)
        if valid_mask is not None:
            valid_mask = valid_mask[0]
            xyz = xyz[valid_mask]
            rot = rot[valid_mask]
            scale = scale[valid_mask]
            opac = opac[valid_mask]
            sh = sh[valid_mask]
            sem = sem[valid_mask]
            mask = mask[valid_mask]

        # 创建目录结构: output_root/scene_name/token/
        output_dir = os.path.join(output_root, resolved_scene_name, token)
        os.makedirs(output_dir, exist_ok=True)

        # --- A. 保存完整单帧 (Ego Space, Full Scene with Semantic) ---
        if save_full_ply:
            ply_path = os.path.join(output_dir, "gaussian_full.ply")
            frame_data_ego = {
                'xyz': xyz.cpu(),
                'rot': rot.cpu(),
                'scale': scale.cpu(),
                'opacity': opac.cpu(),
                'sh': sh.cpu(),
                'semantic': sem.cpu(),           # [关键] 语义信息
                'dynamic_mask': mask.cpu(),      # [关键] 动静掩码（True=Dynamic）
            }
            # 默认使用 appearance 模式，也可以通过参数切换为 semantic 伪彩
            self._write_ply(ply_path, frame_data_ego, color_mode='appearance')
            print(f"[Full PLY] Saved to {ply_path}")

        # --- B. 保存静态数据用于聚合 (World Space, Static Only with Semantic) ---
        if save_static_pt:
            # 1. 动静剔除
            static_mask = ~mask
            if static_mask.sum() == 0:
                print(f"Warning: Token {token} has no static points, skipping PT save.")
                return

            s_xyz = xyz[static_mask]
            s_rot = rot[static_mask]
            s_scale = scale[static_mask]
            s_opac = opac[static_mask]
            s_sh = sh[static_mask]
            s_sem = sem[static_mask]  # [关键] 静态部分的语义信息

            # 2. 坐标变换 (Ego -> World)
            global_xyz = points_ego_to_world(s_xyz, ego2global)
            global_rot = quat_ego_to_world(s_rot, ego2global)

            # 3. 保存轻量级中间文件 (.pt，包含语义）
            pt_path = os.path.join(output_dir, "gaussian_static.pt")
            frame_data_world = {
                'xyz': global_xyz.cpu(),
                'rot': global_rot.cpu(),
                'scale': s_scale.cpu(),
                'opacity': s_opac.cpu(),
                'sh': s_sh.cpu(),
                'semantic': s_sem.cpu(),  # [关键] 语义信息（用于后续聚合时的筛选）
                'token': token,           # [元数据] 便于追溯
                'scene_name': resolved_scene_name,  # [元数据] 便于追溯
                # 静态文件里也保留 dynamic_mask 字段，便于后处理统一接口（全 False）
                'dynamic_mask': torch.zeros_like(s_sem, dtype=torch.bool).cpu(),
            }
            torch.save(frame_data_world, pt_path)
            print(f"[Static PT] Saved {s_xyz.shape[0]} static points to {pt_path}")

    # -------------------------------------------------------------------------
    # 功能模块 2: 聚合 (Aggregation)
    # -------------------------------------------------------------------------
    def load_and_aggregate(self, pt_file_list):
        """
        读取保存的 .pt 文件列表，加载到内存并编译为 Tensor 缓存。
        不做体素下采样；若需降采样可另行调用 voxel_downsample。
        
        Args:
            pt_file_list: .pt 文件路径列表
        """
        print(f"Loading {len(pt_file_list)} frames for aggregation...")
        self.reset()  # 清空旧数据

        for fpath in pt_file_list:
            if not os.path.exists(fpath):
                print(f"Warning: File not found: {fpath}, skipping.")
                continue
            try:
                data = torch.load(fpath, map_location='cpu')
                self.points_xyz.append(data['xyz'])
                self.points_rot.append(data['rot'])
                self.points_scale.append(data['scale'])
                self.points_opacity.append(data['opacity'])
                self.points_sh.append(data['sh'])
                if 'semantic' in data:
                    self.points_semantic.append(data['semantic'])
                else:
                    self.points_semantic.append(torch.zeros(data['xyz'].shape[0], dtype=torch.long))
                if 'dynamic_mask' in data:
                    self.points_dynamic.append(data['dynamic_mask'])
                else:
                    self.points_dynamic.append(
                        torch.zeros(data['xyz'].shape[0], dtype=torch.bool)
                    )
            except Exception as e:
                print(f"Error loading {fpath}: {e}, skipping.")
                continue

        if not self.points_xyz:
            print("Error: No valid frames loaded.")
            return

        self.compile()

    def voxel_downsample(self, voxel_size=0.05):
        """
        [解决策略] 使用体素网格过滤，每个网格只保留 Opacity 最大的点。
        这能有效消除 Z-fighting 和密度爆炸。
        
        Args:
            voxel_size: 体素网格大小（米）
        """
        if not self.points_xyz:
            return
        
        print(f"Applying voxel downsampling (grid={voxel_size}m)...")

        # 合并所有帧的数据
        xyz = torch.cat(self.points_xyz, dim=0)
        opac = torch.cat(self.points_opacity, dim=0).squeeze()
        
        # 1. 计算 Grid ID (体素坐标)
        grid_coords = torch.round(xyz / voxel_size).long()
        
        # 2. 按 Opacity 降序排序
        # 这样 unique 函数保留的第一个元素就是 Opacity 最大的
        sorted_indices = torch.argsort(opac, descending=True)
        sorted_grid_coords = grid_coords[sorted_indices]
        
        # 3. Unique 去重（每个体素保留 opacity 最大的点）
        # torch.unique 不返回 index，因此我们用 “(inverse, position)” 的组合排序来稳定取每组第一个。
        _, inverse = torch.unique(sorted_grid_coords, dim=0, return_inverse=True)
        pos = torch.arange(inverse.numel(), device=inverse.device, dtype=torch.long)
        # key 唯一：先按 inverse 分组，再按 pos 升序（pos 越小表示越靠前=opacity越大）
        key = inverse.to(torch.long) * (inverse.numel() + 1) + pos
        order = torch.argsort(key)
        inv_sorted = inverse[order]
        first_mask = torch.ones_like(inv_sorted, dtype=torch.bool)
        first_mask[1:] = inv_sorted[1:] != inv_sorted[:-1]
        first_pos_in_sorted = order[first_mask]
        best_indices = sorted_indices[first_pos_in_sorted]
        
        reduction_ratio = 1.0 - (best_indices.shape[0] / xyz.shape[0])
        print(f"  Points reduced: {xyz.shape[0]} -> {best_indices.shape[0]} "
              f"({reduction_ratio*100:.1f}% removed)")

        # 5. 重构数据列表 (准备 compile)
        def filter_and_wrap(data_list):
            full_tensor = torch.cat(data_list, dim=0)
            return [full_tensor[best_indices]]  # 包装回 list 格式以便兼容 compile

        self.points_xyz = filter_and_wrap(self.points_xyz)
        self.points_rot = filter_and_wrap(self.points_rot)
        self.points_scale = filter_and_wrap(self.points_scale)
        self.points_opacity = filter_and_wrap(self.points_opacity)
        self.points_sh = filter_and_wrap(self.points_sh)
        if self.points_semantic:
            self.points_semantic = filter_and_wrap(self.points_semantic)
        if self.points_dynamic:
            self.points_dynamic = filter_and_wrap(self.points_dynamic)

    def compile(self):
        """将 List 转换为紧凑的 Tensor 缓存，准备推理"""
        if self._static_cache is not None:
            print("Warning: Static cache already exists, overwriting...")
        
        if not self.points_xyz:
            print("Warning: No points to compile.")
            return

        print("Compiling global map to device...")
        self._static_cache = {
            'xyz': torch.cat(self.points_xyz, dim=0).to(self.device),
            'rot': torch.cat(self.points_rot, dim=0).to(self.device),
            'scale': torch.cat(self.points_scale, dim=0).to(self.device),
            'opacity': torch.cat(self.points_opacity, dim=0).to(self.device),
            'sh': torch.cat(self.points_sh, dim=0).to(self.device)
        }
        
        if self.points_semantic:
            self._static_cache['semantic'] = torch.cat(self.points_semantic, dim=0).to(self.device)
        if self.points_dynamic:
            self._static_cache['dynamic_mask'] = torch.cat(self.points_dynamic, dim=0).to(self.device)
        
        # 释放 List 内存（但保留 _static_cache）
        self._clear_lists()

    def _clear_lists(self):
        """清空 List 缓存，但保留 _static_cache"""
        self.points_xyz = []
        self.points_rot = []
        self.points_scale = []
        self.points_opacity = []
        self.points_semantic = []
        self.points_dynamic = []
        self.points_sh = []

    # -------------------------------------------------------------------------
    # 功能模块 3: WorldSplat 场景组装 (Rendering)
    # -------------------------------------------------------------------------
    @torch.no_grad()
    def assemble_4d_scene(self, current_outputs, ego2global, include_dynamic=True):
        """
        实现 WorldSplat 公式：G_4D = GlobalStatic U (G_t * M_t)
        
        Args:
            current_outputs: 当前帧模型输出 (Ego Space)
            ego2global: 当前帧 Ego->World 矩阵
            include_dynamic: 是否包含动态物体 (False 则仅渲染静态背景)
        
        Returns:
            merged_scene: 合并后的场景字典，包含 'xyz', 'rot', 'scale', 'opacity', 'sh'
        """
        if self._static_cache is None:
            raise RuntimeError("Map not compiled. Call load_and_aggregate() first.")

        gpu_device = current_outputs['xyz'].device
        ego2global = ego2global.to(gpu_device).float()

        # 1. 准备静态背景 (Global Static)
        scene_parts = {
            'xyz': [self._static_cache['xyz'].to(gpu_device)],
            'rot': [self._static_cache['rot'].to(gpu_device)],
            'scale': [self._static_cache['scale'].to(gpu_device)],
            'opacity': [self._static_cache['opacity'].to(gpu_device)],
            'sh': [self._static_cache['sh'].to(gpu_device)]
        }
        
        # 可选：添加语义信息和动静掩码
        if 'semantic' in self._static_cache:
            scene_parts['semantic'] = [self._static_cache['semantic'].to(gpu_device)]
        
        # 添加静态背景的动静掩码（全部为 False，表示静态）
        if 'dynamic_mask' in self._static_cache:
            scene_parts['dynamic_mask'] = [self._static_cache['dynamic_mask'].to(gpu_device)]
        else:
            # 如果缓存里没有 dynamic_mask，默认全为 False (Static)
            N_static = self._static_cache['xyz'].shape[0]
            scene_parts['dynamic_mask'] = [torch.zeros(N_static, dtype=torch.bool, device=gpu_device)]

        # 2. 处理动态物体 (Current Dynamic)
        if include_dynamic:
            # 解包当前帧
            cur_xyz = current_outputs['xyz'][0]
            cur_rot = current_outputs['rot'][0]
            cur_scale = current_outputs['scale'][0]
            cur_opac = current_outputs['opacity'][0]
            cur_sh = current_outputs['rgb_sh'][0]
            cur_mask = current_outputs['dynamic_mask'][0]

            # 筛选动态部分 (G_t * M_t)
            dyn_xyz = cur_xyz[cur_mask]
            
            if dyn_xyz.shape[0] > 0:
                # 变换到世界坐标
                ones = torch.ones(dyn_xyz.shape[0], 1, device=gpu_device)
                dyn_xyz_world = points_ego_to_world(dyn_xyz, ego2global)
                dyn_rot_world = quat_ego_to_world(cur_rot[cur_mask], ego2global)
                
                # 添加到列表
                scene_parts['xyz'].append(dyn_xyz_world)
                scene_parts['rot'].append(dyn_rot_world)
                scene_parts['scale'].append(cur_scale[cur_mask])
                scene_parts['opacity'].append(cur_opac[cur_mask])
                scene_parts['sh'].append(cur_sh[cur_mask])
                
                # 可选：添加动态物体的语义信息
                if 'semantic' in current_outputs:
                    scene_parts.setdefault('semantic', []).append(
                        current_outputs['semantic'][0][cur_mask].to(gpu_device)
                    )
                
                # 添加动态物体的动静掩码（全部为 True，表示动态）
                if 'dynamic_mask' not in scene_parts:
                    scene_parts['dynamic_mask'] = []
                scene_parts['dynamic_mask'].append(
                    torch.ones(dyn_xyz.shape[0], dtype=torch.bool, device=gpu_device)
                )

        # 3. 合并 (Union)
        merged_scene = {k: torch.cat(v, dim=0) for k, v in scene_parts.items()}
        return merged_scene

    # -------------------------------------------------------------------------
    # 辅助: IO 工具
    # -------------------------------------------------------------------------
    def reset(self):
        """完全重置，清空所有缓存"""
        self._clear_lists()
        self._static_cache = None
        self.frame_count = 0

    def _write_ply(self, filepath, data_dict, color_mode='appearance'):
        """
        通用 PLY 写入函数
        
        Args:
            filepath: 输出文件路径
            data_dict: 数据字典，必须包含 'xyz', 'rot', 'scale', 'opacity', 'sh'
            color_mode: 'appearance' (SH->RGB) | 'semantic' (语义伪彩)
        """
        # 转换为 numpy
        if isinstance(data_dict['xyz'], torch.Tensor):
            xyz = data_dict['xyz'].cpu().numpy()
        else:
            xyz = data_dict['xyz']
        
        if isinstance(data_dict['opacity'], torch.Tensor):
            opac = data_dict['opacity'].cpu().numpy().flatten()
        else:
            opac = data_dict['opacity'].flatten()
        
        if isinstance(data_dict['scale'], torch.Tensor):
            scale = data_dict['scale'].cpu().numpy()
        else:
            scale = data_dict['scale']
        
        if isinstance(data_dict['rot'], torch.Tensor):
            rot = data_dict['rot'].cpu().numpy()
        else:
            rot = data_dict['rot']
        
        sh = data_dict['sh']
        if isinstance(sh, torch.Tensor):
            sh = sh.cpu()
        
        # 语义/动静（作为 scalar field 写进 PLY，支持后期编辑/筛选）
        sem = None
        dyn = None
        if 'semantic' in data_dict:
            sem = data_dict['semantic']
            if isinstance(sem, torch.Tensor):
                sem = sem.cpu().numpy().astype(np.uint32)
            else:
                sem = np.asarray(sem).astype(np.uint32)
        if 'dynamic_mask' in data_dict:
            dyn = data_dict['dynamic_mask']
            if isinstance(dyn, torch.Tensor):
                dyn = dyn.cpu().numpy().astype(np.uint8)
            else:
                dyn = np.asarray(dyn).astype(np.uint8)

        # 颜色处理
        if color_mode == 'semantic' and 'semantic' in data_dict:
            rgb = SemanticConfig.to_rgb(torch.from_numpy(sem.astype(np.int64)))
        else:
            # SH -> RGB (提取 DC 分量)
            base_sh = sh[:, 0, :] if sh.dim() == 3 else sh
            rgb_float = torch.clamp(sh2rgb(base_sh), 0.0, 1.0)
            rgb = (rgb_float.numpy() * 255).astype(np.uint8)

        num_points = xyz.shape[0]
        
        # 写入 PLY 文件
        with open(filepath, 'wb') as f:
            header = (
                f"ply\n"
                f"format binary_little_endian 1.0\n"
                f"element vertex {num_points}\n"
                f"property float x\n"
                f"property float y\n"
                f"property float z\n"
                f"property uchar red\n"
                f"property uchar green\n"
                f"property uchar blue\n"
                f"property float opacity\n"
                f"property float scale_0\n"
                f"property float scale_1\n"
                f"property float scale_2\n"
                f"property float rot_0\n"
                f"property float rot_1\n"
                f"property float rot_2\n"
                f"property float rot_3\n"
                f"property uint semantic\n"
                f"property uchar is_dynamic\n"
                f"end_header\n"
            )
            f.write(header.encode('utf-8'))
            
            dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
                     ('r', 'u1'), ('g', 'u1'), ('b', 'u1'),
                     ('op', 'f4'),
                     ('sx', 'f4'), ('sy', 'f4'), ('sz', 'f4'),
                     ('rw', 'f4'), ('rx', 'f4'), ('ry', 'f4'), ('rz', 'f4'),
                     ('sem', 'u4'), ('dyn', 'u1')]
            
            elements = np.empty(num_points, dtype=dtype)
            elements['x'] = xyz[:, 0]
            elements['y'] = xyz[:, 1]
            elements['z'] = xyz[:, 2]
            elements['r'] = rgb[:, 0]
            elements['g'] = rgb[:, 1]
            elements['b'] = rgb[:, 2]
            elements['op'] = opac
            elements['sx'] = scale[:, 0]
            elements['sy'] = scale[:, 1]
            elements['sz'] = scale[:, 2]
            elements['rw'] = rot[:, 0]
            elements['rx'] = rot[:, 1]
            elements['ry'] = rot[:, 2]
            elements['rz'] = rot[:, 3]
            if sem is None:
                sem = np.zeros((num_points,), dtype=np.uint32)
            if dyn is None:
                dyn = np.zeros((num_points,), dtype=np.uint8)
            elements['sem'] = sem.reshape(-1)
            elements['dyn'] = dyn.reshape(-1)
            
            elements.tofile(f)

    def save_ply(self, filepath, color_mode='appearance'):
        """
        导出当前内存/缓存中的点云为 PLY 文件
        
        Args:
            filepath: 输出文件路径
            color_mode: 'appearance' (SH->RGB) | 'semantic' (语义伪彩)
        """
        if self._static_cache is not None:
            # 从 Tensor 缓存导出
            data = {k: v.cpu() for k, v in self._static_cache.items()}
            if 'semantic' not in data and color_mode == 'semantic':
                print("Warning: Semantic mode requested but no semantic data in cache.")
                color_mode = 'appearance'
        elif self.points_xyz:
            # 从 List 缓存导出
            data = {
                'xyz': torch.cat(self.points_xyz, dim=0).cpu(),
                'rot': torch.cat(self.points_rot, dim=0).cpu(),
                'scale': torch.cat(self.points_scale, dim=0).cpu(),
                'opacity': torch.cat(self.points_opacity, dim=0).cpu(),
                'sh': torch.cat(self.points_sh, dim=0).cpu()
            }
            if self.points_semantic:
                data['semantic'] = torch.cat(self.points_semantic, dim=0).cpu()
            if self.points_dynamic:
                data['dynamic_mask'] = torch.cat(self.points_dynamic, dim=0).cpu()
        else:
            print("Warning: No points to save.")
            return
        
        self._write_ply(filepath, data, color_mode)
        print(f"Saved PLY to {filepath}")
