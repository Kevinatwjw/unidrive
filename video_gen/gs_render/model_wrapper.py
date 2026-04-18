import os
import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from gaussian_model.gaussian_network import GaussianNetwork
from gaussian_model.sky import SkyGaussian
from geometry.geometry_util import get_plucker_rays
from gaussian_model.utils import depth2pc
from gaussian_model.gaussian_renderer import render
from map.semantic_config import SemanticConfig
from geometry.pose_utils import world2cam_from_e2c, get_projection_matrix_c
from geometry.point_transform import points_ego_to_world, quat_ego_to_world

class Stage1ModelWrapper(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        
        # ========================================================================
        # 0. 全局条件配置（Weather / Daytime）
        # ========================================================================
        # 条件向量维度：每个条件（weather/daytime）投影到 cond_each 维，总共 cond_dim
        self.cond_each = 16  # 每个条件的嵌入维度
        self.cond_dim = self.cond_each * 2  # weather + daytime = 32
        
        # 加载离线生成的 CLIP 条件嵌入表（如果存在）
        weather_path = "ckpt/semantic_enc/weather_text_embed.pt"
        daytime_path = "ckpt/semantic_enc/daytime_text_embed.pt"
        
        if os.path.exists(weather_path) and os.path.exists(daytime_path):
            weather_text = torch.load(weather_path, map_location="cpu")  # [2, 512]
            daytime_text = torch.load(daytime_path, map_location="cpu")  # [2, 512]
            self.register_buffer("weather_text_embed", weather_text.float(), persistent=False)
            self.register_buffer("daytime_text_embed", daytime_text.float(), persistent=False)
            
            d_text = weather_text.shape[1]  # 512
            self.weather_proj = nn.Linear(d_text, self.cond_each, bias=False)
            self.daytime_proj = nn.Linear(d_text, self.cond_each, bias=False)
            self._use_condition = True
        else:
            # 如果条件表不存在，禁用条件调制
            self._use_condition = False
            self.cond_dim = 0
        
        # ========================================================================
        # 1. 初始化核心网络
        # ========================================================================
        # semantic_dim=20 (nuScenes classes)
        # depth_dim=1
        # ray_dim=6 (Plucker rays)
        # cond_dim: 全局条件维度（weather + daytime）
        self.net = GaussianNetwork(
            semantic_dim=SemanticConfig.NUM_CLASSES,
            depth_dim=1,
            ray_dim=6,
            norm_fn='group',
            sem_ckpt_path="../ckpt/semantic_enc/class_text_embed.pt",
            sem_out_dim=32,
            cond_dim=self.cond_dim,  # 传入条件维度
        )
        
        # Sky 网络：输入维度 = 128 (global_feat) + cond_dim (条件)
        sky_feature_dim = 128 + self.cond_dim if self._use_condition else 128
        self.sky_model = SkyGaussian(num_points=4096, radius=100.0, feature_dim=sky_feature_dim)
        
        # ========================================================================
        # 2. 其他配置
        # ========================================================================
        # 设置深度反归一化阈值，必须与 dataset.py 中的 max_depth 保持一致
        self.max_depth = 51.2
        self.register_buffer('bg_color', torch.tensor([0, 0, 0], dtype=torch.float32))
        self.register_buffer(
            'dynamic_class_ids', 
            torch.tensor(list(SemanticConfig.DYNAMIC_CLASS_IDS), dtype=torch.long)
        )
    
    def _lookup_condition(
        self,
        weather_id: torch.Tensor,
        daytime_id: torch.Tensor,
        ref_device: torch.device,
        ref_dtype: torch.dtype,
    ) -> torch.Tensor:
        """
        根据 weather/daytime ID 查表得到条件向量。
        
        Args:
            weather_id: [*] 天气 ID（0=sunny, 1=rainy）
            daytime_id: [*] 昼夜 ID（0=day, 1=night）
            ref_device: 目标设备
            ref_dtype: 目标 dtype
            
        Returns:
            cond: [*, cond_dim] 条件向量
        """
        if not self._use_condition:
            raise RuntimeError("Condition embedding not available")
        
        # 投影表：[2, 512] -> [2, cond_each]
        w_table = self.weather_proj(self.weather_text_embed).to(device=ref_device, dtype=ref_dtype)
        d_table = self.daytime_proj(self.daytime_text_embed).to(device=ref_device, dtype=ref_dtype)
        
        weather_id = weather_id.to(device=ref_device, dtype=torch.long)
        daytime_id = daytime_id.to(device=ref_device, dtype=torch.long)
        
        w = F.embedding(weather_id, w_table)  # [*, cond_each]
        d = F.embedding(daytime_id, d_table)  # [*, cond_each]
        return torch.cat([w, d], dim=-1)  # [*, cond_dim]

    def get_projection_matrix(self, znear, zfar, K, h, w):
        """Build projection matrix from camera intrinsics.

        This method is a convenience wrapper that extracts intrinsics from K
        and calls the unified get_projection_matrix_c function.

        Args:
            znear: Near plane distance.
            zfar: Far plane distance.
            K: (3, 3) camera intrinsic matrix.
            h: Image height (pixels).
            w: Image width (pixels).

        Returns:
            (4, 4) projection matrix with same device/dtype as K.
        """
        fx = float(K[0, 0].item())
        fy = float(K[1, 1].item())
        cx = float(K[0, 2].item())
        cy = float(K[1, 2].item())

        P = get_projection_matrix_c(fx, fy, cx, cy, w, h, znear, zfar)
        return P.to(device=K.device, dtype=K.dtype)

    def build_sky_points(self, inputs, global_feat: torch.Tensor):
        """
        为每个视角构建以各自相机中心为中心的天空高斯点云。
        
        关键设计：
        - 天空不能绑定到 world/global 融合坐标系（否则会随场景范围漂移）
        - 天空必须绑定到每个视角的相机中心 camera_center（每个 view 一个中心）
        - 天空半径再大也没问题：它永远是"相机中心外的远背景球面"
        - 如果启用条件调制，会将 weather/daytime 条件 concat 到 global_feat
        
        维度变化：
        - 输入：c2e [B, V, 4, 4]，global_feat [B, 128]
        - 中间：提取相机中心 [B, V, 4, 4] -> [B*V, 3]，扩展特征 [B, 128+cond] -> [B*V, 128+cond]
        - 输出：天空点云 [B*V, N_sky, ...] -> reshape -> [B, V, N_sky, ...]
        
        Args:
            inputs: 输入字典，包含 c2e [B, V, 4, 4]（用于提取相机中心）
                    可选：weather [B] 或 [B, V]，daytime [B] 或 [B, V]
            global_feat: 全局特征 [B, 128]
            
        Returns:
            points_sky 字典，包含：
            - xyz:     [B, V, N_sky, 3] 每个视角独立的天空点坐标（以各自相机中心为中心）
            - sh:      [B, V, N_sky, sh_dim, 3] 球谐函数系数
            - opacity: [B, V, N_sky, 1] 不透明度
            - scale:   [B, V, N_sky, 3] 尺度
            - rot:     [B, V, N_sky, 4] 旋转（四元数）
        """
        B, V, _, H, W = inputs["depth"].shape
        
        # 提取每个视角的相机中心：c2e 的第 4 列前 3 个元素是相机在 Ego 坐标系中的位置
        # [B, V, 4, 4] -> [B, V, 3] -> [B*V, 3]
        cam_center = inputs["c2e"][:, :, :3, 3].reshape(B * V, 3)
        
        # =========================================================
        # 条件调制：将 weather/daytime 条件 concat 到 global_feat
        # =========================================================
        if self._use_condition:
            # 获取 weather/daytime，默认 sunny/day = 0
            weather = inputs.get("weather", None)
            daytime = inputs.get("daytime", None)
            
            if weather is None:
                weather = torch.zeros((B,), device=global_feat.device, dtype=torch.long)
            if daytime is None:
                daytime = torch.zeros((B,), device=global_feat.device, dtype=torch.long)
            
            # 如果是 [B, V] 格式，取第一个视角（所有视角共享同一 scene-level 条件）
            if weather.dim() == 2:
                weather = weather[:, 0]
            if daytime.dim() == 2:
                daytime = daytime[:, 0]
            
            # 查表得到条件向量 [B, cond_dim]
            cond_scene = self._lookup_condition(
                weather, daytime, global_feat.device, global_feat.dtype
            )  # [B, cond_dim]
            
            # 将条件 concat 到 global_feat：[B, 128] + [B, cond_dim] -> [B, 128+cond_dim]
            global_feat = torch.cat([global_feat, cond_scene], dim=-1)
        
        # 将全局特征扩展到每个视角：[B, D] -> [B, 1, D] -> expand -> [B, V, D] -> [B*V, D]
        global_feat_expanded = global_feat[:, None, :].expand(B, V, -1).reshape(B * V, -1)

        # 生成天空点云：输入 [B*V, 3] 相机中心 + [B*V, D] 特征
        # 输出：sky 字典，所有属性形状为 [B*V, N_sky, ...]
        sky = self.sky_model(cam_center, global_feat_expanded)
        N = sky["xyz"].shape[1]  # 天空点数量
        sh_dim = sky["sh"].shape[2]  # 球谐函数维度

        # 将 [B*V, N_sky, ...] 重塑为 [B, V, N_sky, ...] 格式
        xyz = sky["xyz"].view(B, V, N, 3)              # [B, V, N_sky, 3]
        opacity = sky["opacity"].view(B, V, N, 1)      # [B, V, N_sky, 1]
        scale = sky["scale"].view(B, V, N, 3)         # [B, V, N_sky, 3]
        rot = sky["rot"].view(B, V, N, 4)             # [B, V, N_sky, 4]
        sh = sky["sh"].view(B, V, N, sh_dim, 3)       # [B, V, N_sky, sh_dim, 3]

        return {"xyz": xyz, "opacity": opacity, "scale": scale, "rot": rot, "sh": sh}

    def render_fg_sky(self, points_fg: dict, inputs: dict, global_feat: torch.Tensor):
        """
        渲染前景点云 + 天空背景，然后进行 Alpha 合成。
        
        流程：
        1. 渲染前景点云（所有视角共享同一组点云）
        2. 生成并渲染天空（每个视角独立，以各自相机中心为中心）
        3. Alpha 合成：final = fg * alpha + sky * (1 - alpha)
        
        维度变化：
        - 前景渲染：points_fg [B, N, 3] -> render -> [B, V, 3, H, W]
        - 天空渲染：build_sky_points -> [B, V, N_sky, 3] -> render -> [B, V, 3, H, W]
        - 合成：fg [B, V, 3, H, W] + sky [B, V, 3, H, W] -> [B, V, 3, H, W]
        
        Args:
            points_fg: 前景点云字典（xyz 形状为 [B, N, 3]）
            inputs: 输入字典，包含相机参数
            global_feat: 全局特征 [B, 128]
            
        Returns:
            包含 render_images, render_depths, render_alphas 的字典
            - render_images: [B, V, 3, H, W] 最终合成的 RGB 图像
            - render_depths: [B, V, 1, H, W] 最终合成的深度图
            - render_alphas: [B, V, 1, H, W] 前景不透明度（用于后续 alpha 正则）
        """
        # 渲染前景点云（所有视角共享）
        fg_out = self.render_from_points(points_fg, inputs)  # 输入 [B, N, 3]，输出 [B, V, 3, H, W]
        fg_rgb = fg_out["render_images"]      # [B, V, 3, H, W]
        fg_depth = fg_out["render_depths"]   # [B, V, 1, H, W]
        fg_alpha = fg_out["render_alphas"].clamp(0, 1)  # [B, V, 1, H, W]

        # 形状断言：确保渲染输出是 channel-first 格式（开发期尽早发现 silent bug）
        assert fg_rgb.dim() == 5 and fg_rgb.shape[2] == 3, \
            f"fg_rgb expected [B, V, 3, H, W], got {fg_rgb.shape}"
        assert fg_depth.dim() == 5 and fg_depth.shape[2] == 1, \
            f"fg_depth expected [B, V, 1, H, W], got {fg_depth.shape}"
        assert fg_alpha.dim() == 5 and fg_alpha.shape[2] == 1, \
            f"fg_alpha expected [B, V, 1, H, W], got {fg_alpha.shape}"

        # 生成并渲染天空（每个视角独立）
        points_sky = self.build_sky_points(inputs, global_feat)  # [B, V, N_sky, 3]
        sky_out = self.render_from_points(points_sky, inputs)  # [B, V, 3, H, W]
        sky_rgb = sky_out["render_images"]  # [B, V, 3, H, W]

        # Alpha 合成：前景不透明的地方显示前景，前景透明的地方显示天空
        # [B, V, 3, H, W] = [B, V, 3, H, W] * [B, V, 1, H, W] + [B, V, 3, H, W] * (1 - [B, V, 1, H, W])
        render_images = fg_rgb * fg_alpha + sky_rgb * (1.0 - fg_alpha)
        
        # 值域保护（可选）：正常训练后 SH 输出应在 [0,1]，clamp 作为安全兜底
        # 开销极小（单次 element-wise 操作），保留以防训练初期/异常情况
        render_images = render_images.clamp(0.0, 1.0)
        
        # 深度图处理：
        # 前景渲染 backend 已在 alpha<0.10 的像素处把 depth 置为 max_depth，
        # 这里无需再做一次 where()（避免重复的全图张量操作）。
        render_depths = fg_depth  # [B, V, 1, H, W]

        return {
            "render_images": render_images,
            "render_depths": render_depths,
            "render_alphas": fg_alpha,
        }

    def render_from_points(self, points, inputs):
        """
        从点云渲染图像（支持两种模式）。
        
        模式 1 - 前景点云：xyz [B, N, 3]
        - 所有视角共享相同的点云
        - 用于渲染场景物体
        
        模式 2 - 天空点云：xyz [B, V, N, 3]
        - 每个视角有独立的点云（以各自相机中心为中心）
        - 用于渲染 per-view 天空
        
        维度变化：
        - 输入：points 字典，xyz 可能是 [B, N, 3] 或 [B, V, N, 3]
        - 输出：render_images [B, V, 3, H, W]，render_depths [B, V, 1, H, W]，render_alphas [B, V, 1, H, W]
        
        Args:
            points: 点云字典，包含 xyz, rot, scale, opacity, sh 等
            inputs: 输入字典，包含 depth, intrinsics, e2c, c2e 等
            
        Returns:
            包含 render_images, render_depths, render_alphas 的字典
        """
        B, V, _, H, W = inputs['depth'].shape
        xyz = points['xyz']
        rot = points['rot']
        scale = points['scale']
        opacity = points['opacity']
        sh = points.get('rgb_sh', points.get('sh'))
        valid_pts_mask = points.get('valid_points_mask', None)  # 点级有效掩码

        # 在这里一次性把点云属性统一到 float32，避免在每个 view 里反复 .to(dtype=...)
        xyz = xyz.float()
        rot = rot.float()
        scale = scale.float()
        opacity = opacity.float()
        sh = sh.float()

        # 处理维度：如果是 [N, ...] 格式（单样本无 batch），添加 batch 维度
        # [N, 3] -> [1, N, 3]
        if xyz.dim() == 2:
            xyz = xyz.unsqueeze(0)
            rot = rot.unsqueeze(0)
            scale = scale.unsqueeze(0)
            opacity = opacity.unsqueeze(0)
            sh = sh.unsqueeze(0)
            if valid_pts_mask is not None and valid_pts_mask.dim() == 1:
                valid_pts_mask = valid_pts_mask.unsqueeze(0)

        rendered_images = []
        rendered_depths = []
        rendered_alphas = []
        
        # 判断是否为 per-view 点云模式（天空模式），提前计算避免重复判断
        # - 前景点云：xyz [B, N, 3]（所有视角共享）
        # - 天空点云：xyz [B, V, N, 3]（每个视角独立，以各自相机中心为中心）
        per_view = (xyz.dim() == 4)
        
        for b in range(B):
            batch_imgs = []
            batch_depths = []
            batch_alphas = []
            
            # 前景点云模式：提取当前 batch 的点云（所有视角共享）
            # 维度：[B, N, ...] -> [N, ...]
            if not per_view:
                xyz_b = xyz[b]      # [N, 3]
                rot_b = rot[b]      # [N, 4]
                scale_b = scale[b]  # [N, 3]
                opacity_b = opacity[b]  # [N, 1]
                sh_b = sh[b]        # [N, sh_dim, 3]
                # 应用有效点掩码（如果有）
                if valid_pts_mask is not None:
                    valid_b = valid_pts_mask[b]  # [N] bool
                    xyz_b = xyz_b[valid_b]      # [valid_count, 3]
                    rot_b = rot_b[valid_b]      # [valid_count, 4]
                    scale_b = scale_b[valid_b]  # [valid_count, 3]
                    opacity_b = opacity_b[valid_b]  # [valid_count, 1]
                    sh_b = sh_b[valid_b]        # [valid_count, sh_dim, 3]

            # 逐视角渲染
            for v in range(V):
                # 天空点云模式：为每个视角提取独立的点云
                # 维度：[B, V, N, ...] -> [N, ...]
                if per_view:
                    xyz_b = xyz[b, v]  # [N, 3]
                    # 其他属性如果也是 per-view 格式则提取，否则共享
                    rot_b = rot[b, v] if rot.dim() == 4 else rot[b]
                    scale_b = scale[b, v] if scale.dim() == 4 else scale[b]
                    opacity_b = opacity[b, v] if opacity.dim() == 4 else opacity[b]
                    sh_b = sh[b, v] if sh.dim() == 5 else sh[b]

                # 获取当前视角的相机参数
                K = inputs['intrinsics'][b, v].float()    # [3, 3] 内参矩阵
                e2c = inputs['e2c'][b, v].float()         # [4, 4] Ego -> Camera

                # =========================================================
                # 坐标系对齐：gsplat 期望 viewmats 是 world->cam
                # - 我们的点云默认在 ego 坐标
                # - 若提供 ego2global，则将点云转到 global(world) 并构造 w2c
                # =========================================================
                if "ego2global" in inputs:
                    ego2global = inputs["ego2global"][b]
                    # 严格检查：ego2global 应该是 per-frame [4, 4]，不是 per-view [V, 4, 4]
                    # 同一时刻所有相机共享同一个 ego 位姿，如果是 [V, 4, 4] 说明数据 pipeline 有 bug
                    if ego2global.dim() == 3:
                        raise ValueError(
                            f"ego2global has shape {ego2global.shape} (likely [V, 4, 4]). "
                            f"This is a data bug: ego2global should be [4, 4] per frame, "
                            f"not per camera. All cameras share the same ego pose at each timestamp. "
                            f"Please check your data pipeline."
                        )
                    ego2global = ego2global.float()  # [4, 4]
                    w2c = world2cam_from_e2c(e2c=e2c, ego2global=ego2global)
                    xyz_world = points_ego_to_world(
                        xyz_ego=xyz_b.float(), ego2global=ego2global
                    ).contiguous()
                    rot_world = quat_ego_to_world(
                        rot_ego_wxyz=rot_b.float(), ego2global=ego2global
                    ).contiguous()
                else:
                    raise ValueError(
                        "Missing required input 'ego2global' for rendering. "
                        "This pipeline uses global/world coordinates for gsplat "
                        "(viewmats=world-to-cam), so ego coordinates cannot be treated "
                        "as world. Please pass ego2global for each frame."
                    )

                bg_color = self.bg_color.to(device=xyz_b.device, dtype=torch.float32)

                # 执行高斯点渲染
                # 输入：点云 [N, 3]，属性 [N, ...]
                # 输出：render [H, W, 3]，depth [H, W, 1]，alpha [H, W, 1]
                render_result = render(
                    K=K,
                    w2c=w2c,
                    height=H,
                    width=W,
                    pts_xyz=xyz_world,  # [N, 3] in world coordinates
                    pts_rgb=None,
                    rotations=rot_world,  # [N, 4] in world coordinates
                    scales=scale_b,  # [N, 3]
                    opacity=opacity_b,  # [N, 1]
                    shs=sh_b,  # [N, sh_dim, 3]
                    bg_color=bg_color,
                )

                # 收集当前视角的渲染结果
                # render_result["render_color"]: [H, W, 3] -> 添加到列表
                batch_imgs.append(render_result["render_color"])    # [H, W, 3]
                batch_depths.append(render_result["depth"])   # [H, W, 1]
                batch_alphas.append(render_result["alpha"])   # [H, W, 1]

            # 将 V 个视角的渲染结果堆叠：[H, W, 3] * V -> [V, H, W, 3]
            rendered_images.append(torch.stack(batch_imgs))    # [V, H, W, 3]
            rendered_depths.append(torch.stack(batch_depths))  # [V, H, W, 1]
            rendered_alphas.append(torch.stack(batch_alphas))  # [V, H, W, 1]

        # 将 B 个 batch 的渲染结果堆叠并转换为 channel-first 格式
        # [V, H, W, 3] * B -> stack -> [B, V, H, W, 3] -> permute -> [B, V, 3, H, W]
        imgs = torch.stack(rendered_images)   # [B, V, H, W, 3]
        deps = torch.stack(rendered_depths)   # [B, V, H, W, 1]
        alph = torch.stack(rendered_alphas)   # [B, V, H, W, 1]

        # 转换为 channel-first 格式：[B, V, H, W, C] -> [B, V, C, H, W]
        # images: [B, V, H, W, 3] -> [B, V, 3, H, W]
        if imgs.dim() == 5 and imgs.shape[-1] == 3:
            imgs = imgs.permute(0, 1, 4, 2, 3).contiguous()

        # depths: [B, V, H, W, 1] -> [B, V, 1, H, W]
        if deps.dim() == 5 and deps.shape[-1] == 1:
            deps = deps.permute(0, 1, 4, 2, 3).contiguous()
        elif deps.dim() == 4:
            # 如果是 [B, V, H, W]，添加 channel 维度
            deps = deps.unsqueeze(2).contiguous()

        # alphas: [B, V, H, W, 1] -> [B, V, 1, H, W]
        if alph.dim() == 5 and alph.shape[-1] == 1:
            alph = alph.permute(0, 1, 4, 2, 3).contiguous()
        elif alph.dim() == 4:
            # 如果是 [B, V, H, W]，添加 channel 维度
            alph = alph.unsqueeze(2).contiguous()

        return {
            'render_images': imgs,   # [B, V, 3, H, W]
            'render_depths': deps,   # [B, V, 1, H, W]
            "render_alphas": alph,   # [B, V, 1, H, W]
        }

    def forward(self, inputs, return_points_only: bool = False):
        """
        inputs: 来自 Dataset 的字典
          - semantic: [B, 6, H, W] (Long/Index)
          - depth:    [B, 6, 1, H, W] (Float, 0-1 normalized)
          - intrinsics: [B, 6, 3, 3]
          - c2e:      [B, 6, 4, 4] (Camera-to-Ego, 用于几何构建)
          - e2c:      [B, 6, 4, 4] (Ego-to-Camera, 用于渲染)
        """
        # =========================================================
        # 0. Render-only 模式（DDP 兼容）
        # =========================================================
        # 训练脚本在时序聚合后，会得到“聚合后的前景点云 points_fg（单帧）”，并希望直接渲染：
        # - 不能在 DDP 的 forward() 之外调用 self.render_fg_sky / self.sky_model
        #   否则会触发 DDP 的 “Expected to mark a variable ready only once” 报错。
        #
        # 因此：当 inputs 中显式提供 points_fg/global_feat 时，forward 只做渲染，不再跑网络预测点云。
        if isinstance(inputs, dict) and "points_fg" in inputs:
            points_fg = inputs["points_fg"]
            global_feat = inputs.get("global_feat", None)
            if global_feat is None:
                raise ValueError(
                    "inputs['global_feat'] is required when inputs['points_fg'] is provided."
                )
            return self.render_fg_sky(points_fg, inputs, global_feat)

        # 获取原始维度: Batch, Views, Channels, Height, Width
        B, V, _, H, W = inputs['depth'].shape
        
        # =========================================================
        # 步骤 1：维度展平（将多视角视为独立样本并行处理）
        # =========================================================
        # 输入：[B, V, H, W] -> 输出：[BV, H, W]
        # 目的：将 B 个样本、每个 V 个视角，展平为 BV 个独立样本并行推理
        # 注意：语义标签强制转为 Long 类型，确保后续 embedding lookup 正确
        sem_bv   = inputs['semantic'].reshape(B * V, H, W).to(torch.long)  # [BV, H, W] (Long)
        depth_bv = inputs['depth'].reshape(B * V, 1, H, W)                 # [BV, 1, H, W]
        K_bv     = inputs['intrinsics'].reshape(B * V, 3, 3)               # [BV, 3, 3]
        c2e_bv   = inputs['c2e'].reshape(B * V, 4, 4)                      # [BV, 4, 4] (用于 Plucker 射线)
        e2c_bv   = inputs['e2c'].reshape(B * V, 4, 4)                      # [BV, 4, 4] (用于 depth2pc)

        # =========================================================
        # 步骤 1.5：语义标签清洗（确保在有效范围内）
        # =========================================================
        # 功能：将语义标签限制在 [0, semantic_dim-1] 范围内，超出范围的设为 0（背景）
        # 输入：[BV, H, W] -> 输出：[BV, H, W]（值域 [0, semantic_dim-1]）
        sem_bv_clean = sem_bv.clamp_min(0)
        invalid_semantic = sem_bv_clean >= self.net.semantic_dim
        if invalid_semantic.any():
            sem_bv_clean = sem_bv_clean.masked_fill(invalid_semantic, 0)
        if sem_bv_clean.numel() > 0:
            assert sem_bv_clean.max() < self.net.semantic_dim

        # =========================================================
        # 步骤 2：生成 Plucker 射线（用于几何编码）
        # =========================================================
        # 功能：为每个像素生成从相机中心出发的射线（Plucker 坐标表示）
        # 输入：K_bv [BV, 3, 3]（内参），c2e_bv [BV, 4, 4]（相机到 Ego 变换）
        # 输出：rays [BV, 6, H, W]（每个像素 6 维 Plucker 坐标）
        rays = get_plucker_rays(K_bv, c2e_bv, H, W)
        
        # =========================================================
        # 步骤 2.5：构建全局条件向量（Weather / Daytime）
        # =========================================================
        cond_bv = None
        if self._use_condition:
            # 获取 weather/daytime，默认 sunny/day = 0
            weather = inputs.get("weather", None)
            daytime = inputs.get("daytime", None)
            
            if weather is None:
                weather = torch.zeros((B,), device=depth_bv.device, dtype=torch.long)
            if daytime is None:
                daytime = torch.zeros((B,), device=depth_bv.device, dtype=torch.long)
            
            # 支持 [B] 或 [B, V] 格式；都变成 [BV]
            if weather.dim() == 1:
                weather_bv = weather[:, None].expand(B, V).reshape(B * V)
            else:
                weather_bv = weather.reshape(B * V)
                
            if daytime.dim() == 1:
                daytime_bv = daytime[:, None].expand(B, V).reshape(B * V)
            else:
                daytime_bv = daytime.reshape(B * V)
            
            # 查表得到条件向量 [BV, cond_dim]
            cond_bv = self._lookup_condition(
                weather_bv, daytime_bv, depth_bv.device, depth_bv.dtype
            )
        
        # =========================================================
        # 步骤 3：网络推理（生成高斯点属性）
        # =========================================================
        # 输入：
        #   sem_bv_clean: [BV, H, W] 语义标签（清洗后，网络内部会做 embedding lookup）
        #   depth_bv: [BV, 1, H, W] 归一化深度 [0, 1]
        #   rays: [BV, 6, H, W] Plucker 射线
        #   cond_bv: [BV, cond_dim] 全局条件向量（weather + daytime），可选
        # 输出：所有属性都是 [BV, C, H, W] 格式
        #   rot_map: [BV, 4, H, W] 旋转（四元数）
        #   scale_map: [BV, 3, H, W] 尺度
        #   opacity_map: [BV, 1, H, W] 不透明度
        #   sh_map: [BV, D_sh, H, W] 球谐函数系数（颜色）
        #   lifespan_map: [BV, 1, H, W] 寿命参数
        #   global_feat: [BV, 128] 全局特征（用于生成天空）
        rot_map, scale_map, opacity_map, sh_map, lifespan_map, global_feat = self.net(
            sem_bv_clean, depth_bv, rays, cond_bv
        )

        # =========================================================
        # 步骤 4：深度反投影（计算 3D 坐标）
        # =========================================================
        # 功能：利用深度图和相机参数，将像素坐标反投影到 3D 空间
        # 输入：
        #   depth_bv: [BV, 1, H, W] 归一化深度 [0, 1]
        #   e2c_bv: [BV, 4, 4] Ego 到相机坐标系变换（depth2pc 期望 e2c，不是 c2e！）
        #   K_bv: [BV, 3, 3] 相机内参
        # 输出：
        #   xyz: [BV, H*W, 3] 每个像素对应的 3D 点坐标（Ego 坐标系）
        # 维度变化：[BV, 1, H, W] -> [BV, H*W, 3]（空间维度展平）
        #    传入 c2e 会导致坐标变换方向错误，点云被"扭到不可能的位置"！
        depth_metric = (depth_bv * self.max_depth).float()  # [BV, 1, H, W] 反归一化为米，强制 float32
        xyz = depth2pc(depth_metric, e2c_bv.float(), K_bv.float())  # [BV, H*W, 3] float32

        # 步骤 5：从图像空间聚合到点云空间，将 [B*V, C, H, W] 的特征图转换为 [B, N, C] 的点云格式
        # 有效点掩码：排除背景 noise（0）和天空区域（如果提供了 sky_mask）
        # 输入：[BV, H, W] -> 输出：[B, V*H*W]（展平后的布尔掩码）
        valid_px_mask = (sem_bv_clean != 0)  # [BV, H, W] 像素级掩码，仅排除背景
        
        # 如果提供了 sky_mask，排除天空区域（sky_mask=1 表示天空）
        # sky_mask 形状：[B, V, H, W] 或 [B, V, 1, H, W]，值域 [0, 1]，1.0=sky
        if "sky_mask" in inputs:
            sky_mask_bv = inputs["sky_mask"]  # [B, V, H, W] 或 [B, V, 1, H, W]
            if sky_mask_bv.dim() == 5:
                sky_mask_bv = sky_mask_bv.squeeze(2)  # [B, V, 1, H, W] -> [B, V, H, W]
            # 展平到 [BV, H, W] 格式
            sky_mask_bv = sky_mask_bv.reshape(B * V, H, W)  # [BV, H, W]
            # 排除天空区域：sky_mask > 0.5 表示天空（阈值化）
            sky_px_mask = (sky_mask_bv > 0.5)  # [BV, H, W] bool，True=sky
            # 有效点 = 非背景 AND 非天空
            valid_px_mask = valid_px_mask & (~sky_px_mask)  # [BV, H, W]
        
        mask_flat = valid_px_mask.view(B, V, H, W).reshape(B, -1)  # [B, V*H*W]
        counts = mask_flat.sum(dim=1)  # [B] 每个 batch 的有效点数
        max_count = int(counts.max().item()) if counts.numel() else 0  # 所有 batch 中的最大点数
        
        # 向量化构建 valid_pts_mask（替代 for-loop）
        # valid_pts_mask: 点级有效掩码，形状 [B, max_count]
        if max_count > 0:
            range_tensor = torch.arange(max_count, device=counts.device).unsqueeze(0)
            valid_pts_mask = range_tensor < counts.unsqueeze(1)
        else:
            valid_pts_mask = mask_flat.new_zeros((B, 0), dtype=torch.bool)
        
        # 预计算每个 batch 的有效点索引，避免重复布尔索引
        indices = []
        for b in range(B):
            if counts[b] > 0:
                indices.append(mask_flat[b].nonzero(as_tuple=False).squeeze(1))
            else:
                indices.append(torch.tensor([], dtype=torch.long, device=mask_flat.device))

        def apply_idx(points, pad_value=None):
            """
            使用预计算的索引提取有效点，并填充到统一长度。
            
            维度变化：
            - 输入：points [B, V*H*W, C]（包含所有像素点）
            - 输出：out [B, max_count, C]（只保留有效点，不足的用 pad_value 填充）
            
            功能：避免重复布尔索引，使用预计算的 indices 列表直接索引。
            """
            if max_count == 0:
                return points.new_zeros((B, 0, points.shape[-1]))
            out = points.new_zeros((B, max_count, points.shape[-1]))
            if pad_value is not None:
                if torch.is_tensor(pad_value):
                    pad = pad_value.to(device=points.device, dtype=points.dtype)
                else:
                    pad = torch.tensor(pad_value, device=points.device, dtype=points.dtype)
                out[:] = pad.view(1, 1, -1)  # 初始化填充值
            for b in range(B):
                if counts[b] > 0:
                    # 使用预计算的索引提取有效点：[V*H*W, C] -> [counts[b], C]
                    out[b, :counts[b]] = points[b][indices[b]]
            return out

        def map_to_points(feature_map, pad_value=None):
            """
            将特征图转换为点云格式。
            
            维度变化：
            - 输入：feature_map [B*V, C, H, W]
            - 中间：permute -> [B*V, H, W, C]，reshape -> [B*V, H*W, C]，reshape -> [B, V*H*W, C]
            - 输出：apply_idx -> [B, max_count, C]（只保留有效点）
            """
            # [B*V, C, H, W] -> [B*V, H, W, C]
            points = feature_map.permute(0, 2, 3, 1)
            # [B*V, H, W, C] -> [B*V, H*W, C]（展平空间维度）
            points = points.reshape(B * V, -1, points.shape[-1])
            # [B*V, H*W, C] -> [B, V*H*W, C]（合并 batch 和 view）
            points = points.reshape(B, -1, points.shape[-1])
            return apply_idx(points, pad_value)

        # 将所有属性从图像空间聚合到点云空间
        # 输入：[B*V, H*W, 3] -> 输出：[B, max_count, 3]
        xyz = apply_idx(xyz.reshape(B, -1, 3))  # [B, max_count, 3]
        
        # 输入：[B*V, C, H, W] -> 输出：[B, max_count, C]
        rot = map_to_points(rot_map, pad_value=[1.0, 0.0, 0.0, 0.0])      # [B, max_count, 4]
        scale = map_to_points(scale_map, pad_value=1e-4)                   # [B, max_count, 3]
        opacity = map_to_points(opacity_map, pad_value=0.0)               # [B, max_count, 1]
        lifespan = map_to_points(lifespan_map, pad_value=10000.0)         # [B, max_count, 1]

        # 球谐函数系数特殊处理（RGB 三个通道分别有 sh_dim 个系数）
        # 输入：[B*V, D_sh, H, W] -> 中间处理 -> 输出：[B, max_count, sh_dim, 3]
        sh_dim = self.net.d_sh
        # [B*V, D_sh, H, W] -> [B*V, 3, sh_dim, H, W]（RGB 分离）
        sh_map = sh_map.view(B * V, 3, sh_dim, H, W).permute(0, 2, 1, 3, 4)  # [B*V, sh_dim, 3, H, W]
        # 应用 sh_mask 掩码（某些阶的系数可能被禁用）
        sh_map = sh_map * self.net.sh_mask.view(1, sh_dim, 1, 1, 1)  # [B*V, sh_dim, 3, H, W]
        # 重新展平：[B*V, sh_dim, 3, H, W] -> [B*V, sh_dim*3, H, W]
        sh_map = sh_map.reshape(B * V, sh_dim * 3, H, W)
        # 聚合到点云并 reshape：[B, max_count, sh_dim*3] -> [B, max_count, sh_dim, 3]
        sh = map_to_points(sh_map, pad_value=0.0).view(B, -1, sh_dim, 3)  # [B, max_count, sh_dim, 3]

        # ========================================================================
        # 步骤 6：计算并聚合语义标签和动态物体掩码
        # ========================================================================
        # 功能：判断每个像素是否属于动态物体类别（车辆、行人等）
        # 输入：sem_bv_clean [BV, H, W]
        # 输出：
        #   semantic: [B, max_count] 语义标签（Long）
        #   dynamic_mask: [B, max_count] 动态物体掩码（Bool）
        dynamic_mask_map = torch.isin(sem_bv_clean, self.dynamic_class_ids)  # [BV, H, W]
        # [BV, H, W] -> unsqueeze -> [BV, 1, H, W] -> map_to_points -> [B, max_count, 1] -> squeeze -> [B, max_count]
        # sem_bv_clean 本身就是 long 类型，无需 float→long 转换
        semantic = map_to_points(sem_bv_clean.unsqueeze(1), pad_value=0).squeeze(-1)  # [B, max_count] (Long)
        # dynamic_mask_map 本身就是 bool 类型，无需 float→bool 转换
        dynamic_mask = map_to_points(
            dynamic_mask_map.unsqueeze(1),  # [B*V, 1, H, W] (Bool)
            pad_value=False,
        ).squeeze(-1)  # [B, max_count] (Bool)

        # ========================================================================
        # Defensive Asserts：dtype / shape 一致性检查（防止 silent cast/broadcast bug）
        # ========================================================================
        assert valid_pts_mask.dtype == torch.bool, f"valid_pts_mask dtype mismatch: {valid_pts_mask.dtype}"
        assert dynamic_mask.dtype == torch.bool, f"dynamic_mask dtype mismatch: {dynamic_mask.dtype}"
        assert valid_pts_mask.shape == dynamic_mask.shape, (
            f"mask shape mismatch: valid={valid_pts_mask.shape}, dynamic={dynamic_mask.shape}"
        )
        assert valid_pts_mask.shape == xyz.shape[:2], (
            f"mask vs xyz shape mismatch: mask={valid_pts_mask.shape}, xyz={xyz.shape[:2]}"
        )

        # ========================================================================
        # 步骤 7：构建前景点云字典
        # ========================================================================
        # 功能：汇总所有点云属性，构建完整的前景点云字典
        # 全局特征处理：将多视角特征平均为单一全局特征
        # 输入：global_feat [B*V, 128] -> reshape -> [B, V, 128] -> mean -> [B, 128]
        # 目的：生成天空时只需要一个全局特征，而不是每个视角一个
        global_feat = global_feat.view(B, V, -1).mean(dim=1)  # [B*V, 128] -> [B, V, 128] -> [B, 128]

        assert sh.dim() == 4
        assert sh.shape[2] == self.net.d_sh
        assert sh.shape[3] == 3

        points_fg = {
            'xyz': xyz,
            'opacity': opacity,
            'lifespan': lifespan,
            'rot': rot,
            'scale': scale,
            'rgb_sh': sh,
            'semantic': semantic,
            'dynamic_mask': dynamic_mask,
            'valid_points_mask': valid_pts_mask,  # 点级有效掩码 [B, max_count]
            'ego2global': inputs.get('ego2global', None),
            'token': inputs.get('token', None),
            'scene_name': inputs.get('scene_name', None),
            'global_feat': global_feat,
        }

        # 如果只需要返回点云数据，直接返回前景点云
        if return_points_only:
            return points_fg

        # ========================================================================
        # 步骤 3: 渲染前景 + 天空（天空以每个视角的相机中心为中心）
        # ========================================================================
        # 使用统一的 render_fg_sky 接口：
        # - 前景点云正常渲染（所有视角共享）
        # - 天空以每个视角的相机中心为中心独立生成和渲染
        # - 自动进行 Alpha 合成
        render_out = self.render_fg_sky(points_fg, inputs, global_feat)
        render_images = render_out["render_images"]   # [B, V, 3, H, W] 最终合成的 RGB 图像
        render_depths = render_out["render_depths"]   # [B, V, 1, H, W] 最终合成的深度图
        fg_alpha = render_out["render_alphas"]       # [B, V, 1, H, W] 前景不透明度

        # 返回合并后的渲染结果和前景点云信息
        return {
            **points_fg,
            "render_images": render_images,   # [B, V, 3, H, W] 最终合成的 RGB 图像
            "render_depths": render_depths,  # [B, V, 1, H, W] 最终合成的深度图
            "render_alphas": fg_alpha,       # [B, V, 1, H, W] 前景不透明度
        }
