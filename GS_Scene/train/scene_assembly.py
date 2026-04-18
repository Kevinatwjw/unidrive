"""Scene assembly utilities for multi-frame Gaussian rendering."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import reduce, repeat
from torch import Tensor

from utils.aggregator import temporal_confidence_gate
from utils.geometry import quat_ego_to_world, quat_world_to_ego

from .sanity_checks import check_dyn_partition, check_dyn_prob

_SCENE_PART_KEYS: tuple[str, ...] = (
    "xyz",
    "rot",
    "scale",
    "opacity",
    "importance",
    "query_keep",
    "flat_up_alignment",
    "flat_vertical_extent",
    "visible_query_mask",
    "prior_confidence",
    "propagated_support",
    "sem",
    "gamma",
    "sh_dc",     # SH 路径 l=0 分量
    "sh_rest",   # SH 路径 l>=1 分量
    "dyn_prob",    # DGGT soft dynamic confidence [M, 1] float ∈ [0, 1]
    "dyn_logits",  # raw logits before sigmoid [M, 1]
)
_SCENE_CULL_KEYS: tuple[str, ...] = _SCENE_PART_KEYS + ("_dyn_flag",)
_SCENE_FINAL_KEYS: tuple[str, ...] = (
    "xyz",
    "rot",
    "scale",
    "opacity",
    "importance",
    "query_keep",
    "flat_up_alignment",
    "flat_vertical_extent",
    "visible_query_mask",
    "prior_confidence",
    "propagated_support",
    "sem",
    "rgb",
    "sh_dc",
    "sh_rest",
    "gamma",
    "_dyn_flag",
    "dyn_prob",
    "dyn_logits",
)
_DYNAMIC_RENDER_KEYS: tuple[str, ...] = (
    "xyz",
    "rot",
    "scale",
    "opacity",
    "sem",
    "rgb",
    "sh_dc",
    "sh_rest",
)


def _get_dyn_flag(gs: dict[str, Tensor]) -> Tensor:
    """Per-gaussian dynamic flag in [0, 1] (continuous).

    动静仅由模型预测的 dyn_prob 驱动（连续概率）。
    """
    if "dyn_prob" not in gs:
        raise KeyError(
            "Missing 'dyn_prob' in gs. Dynamic/static must be driven by dyn_prob only."
        )
    return gs["dyn_prob"].squeeze(-1)  # [M] float ∈ [0, 1]


def _dyn_partition(
    dyn_flag: Tensor,
    tau_hi: float,
    tau_lo: float,
) -> tuple[Tensor, Tensor]:
    """用双阈值 `tau_hi / tau_lo` 对高斯做硬互斥分区。

    * `dyn_prob >= tau_hi`          → 硬动态
    * `dyn_prob <= tau_lo`          → 硬静态
    * 模糊区 `(tau_lo, tau_hi)`     → 视为 *弱静态*（默认归入静态分支，再在
      opacity 上乘 `(1 - dyn_prob)` 做软调制，避免产生重影）。

    这样可以用显式阈值减少目标帧静/动分割抖动，并让 loss / 可视化有
    confident 与 uncertain 两个区间。
    """
    if tau_hi < tau_lo:
        raise ValueError(f"tau_hi ({tau_hi}) must >= tau_lo ({tau_lo})")
    check_dyn_prob(dyn_flag, source="_dyn_partition")
    dynamic = dyn_flag >= tau_hi
    static = ~dynamic  # 包括 hard static + uncertain
    check_dyn_partition(static, dynamic, source="_dyn_partition")
    return static, dynamic


def _prune_scene(scene: dict[str, Tensor], keys: tuple[str, ...]) -> dict[str, Tensor]:
    return {key: scene[key] for key in keys if key in scene}


def _select_scene_rows(scene: dict[str, Tensor], keep_idx: Tensor) -> dict[str, Tensor]:
    if scene.get("xyz") is None or scene["xyz"].numel() == 0:
        return scene

    n = scene["xyz"].shape[0]
    if keep_idx.numel() == n:
        expected = torch.arange(n, device=keep_idx.device, dtype=keep_idx.dtype)
        if torch.equal(keep_idx, expected):
            return scene

    selected: dict[str, Tensor] = {}
    for key, value in scene.items():
        if isinstance(value, Tensor) and value.ndim > 0 and value.shape[0] == n:
            selected[key] = value.index_select(0, keep_idx)
        else:
            selected[key] = value
    return selected


def _apply_budget_keep(scene: dict[str, Tensor], use_budget_mask: bool) -> dict[str, Tensor]:
    if not use_budget_mask:
        return scene
    query_keep = scene.get("query_keep")
    if query_keep is None or query_keep.numel() == 0:
        return scene
    keep = query_keep
    while keep.dim() > 1:
        keep = keep.squeeze(-1)
    keep_idx = torch.nonzero(keep > 0.5, as_tuple=False).squeeze(1)
    if keep_idx.numel() == 0:
        return scene
    return _select_scene_rows(scene, keep_idx)


def _distance_prefilter_scene(
    scene: dict[str, Tensor] | None,
    render_max_distance: float,
) -> dict[str, Tensor] | None:
    if (
        scene is None
        or scene.get("xyz") is None
        or scene["xyz"].numel() == 0
        or render_max_distance <= 0
    ):
        return scene

    dist = torch.linalg.norm(scene["xyz"], dim=-1)
    keep_idx = torch.nonzero(dist <= render_max_distance, as_tuple=False).squeeze(1)
    if keep_idx.numel() == 0:
        return None
    return _select_scene_rows(scene, keep_idx)


def attach_shs_for_render(gs_dict: dict[str, Tensor]) -> dict[str, Tensor]:
    """把 `sh_dc (M,3)` + `sh_rest (M, M_rest, 3)` 合成 `shs (M, (D+1)^2, 3)`。

    供 render_rgb_pass 使用。若不存在 `sh_dc`，直接返回原 dict。
    """
    if "sh_dc" not in gs_dict:
        return gs_dict
    sh_dc = gs_dict["sh_dc"]
    sh_rest = gs_dict.get("sh_rest")
    if sh_rest is None or sh_rest.numel() == 0:
        gs_dict["shs"] = sh_dc.unsqueeze(1)
    else:
        gs_dict["shs"] = torch.cat([sh_dc.unsqueeze(1), sh_rest], dim=1)
    return gs_dict


def _merge_scene_parts(parts: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    if not parts:
        return {}
    merged: dict[str, Tensor] = {}
    keys = set().union(*(part.keys() for part in parts))
    for key in keys:
        template = next((part[key] for part in parts if key in part), None)
        if template is None:
            continue
        values: list[Tensor] = []
        for part in parts:
            n = part["xyz"].shape[0]
            if key in part:
                values.append(part[key])
            else:
                values.append(
                    torch.zeros(
                        (n,) + template.shape[1:],
                        dtype=template.dtype,
                        device=template.device,
                    )
                )
        merged[key] = torch.cat(values, dim=0)
    return merged


def decouple_frame_gs(
    gs_all: dict[str, Tensor],
    sem_labels: Tensor,
    batch_idxs: Tensor,
    num_frames: int,
    K_per_voxel: int,
) -> list[dict[str, Tensor]]:
    frame_gs: list[dict[str, Tensor]] = []
    for fi in range(num_frames):
        voxel_mask = batch_idxs == fi
        gs_mask = repeat(voxel_mask, "v -> (v k)", k=K_per_voxel)
        gs_fi = {k: v[gs_mask] for k, v in gs_all.items()}
        sem_fi = sem_labels[voxel_mask]
        gs_fi["_sem_ids"] = repeat(sem_fi, "v -> (v k)", k=K_per_voxel)
        frame_gs.append(gs_fi)
    return frame_gs


def _combined_score(scene_dict: dict[str, Tensor]) -> Tensor:
    if "_score" in scene_dict:
        score = scene_dict["_score"]
    else:
        score = scene_dict["opacity"]
    return reduce(score, "n ... -> n", "max")


def _cull_scene(
    scene: dict[str, Tensor],
    render_max_distance: float,
    render_max_gaussians: int,
) -> dict[str, Tensor]:
    if scene.get("xyz") is None or scene["xyz"].numel() == 0:
        return scene

    n = scene["xyz"].shape[0]
    keep_idx = torch.arange(n, device=scene["xyz"].device, dtype=torch.long)
    if render_max_distance > 0:
        dist = torch.linalg.norm(scene["xyz"], dim=-1)
        keep_idx = torch.nonzero(dist <= render_max_distance, as_tuple=False).squeeze(1)
    if keep_idx.numel() == 0:
        raise RuntimeError(
            "All gaussians were culled before rendering. "
            f"Please check render_max_distance={render_max_distance} and coordinates."
        )

    if render_max_gaussians > 0 and keep_idx.numel() > render_max_gaussians:
        score = _combined_score(scene).index_select(0, keep_idx)
        dyn_flag = scene.get("_dyn_flag")
        if dyn_flag is None:
            keep_idx = keep_idx.index_select(
                0,
                torch.topk(score, k=render_max_gaussians, largest=True).indices,
            )
            return _select_scene_rows(scene, keep_idx)

        dyn_mask = dyn_flag.index_select(0, keep_idx) > 0.5
        num_dyn = int(dyn_mask.sum().item())
        num_total = int(keep_idx.shape[0])
        if num_dyn == 0 or num_total <= render_max_gaussians:
            keep_idx = keep_idx.index_select(
                0,
                torch.topk(score, k=min(render_max_gaussians, num_total), largest=True).indices,
            )
            return _select_scene_rows(scene, keep_idx)

        dyn_budget = min(max(1, int(render_max_gaussians * 0.25)), num_dyn)
        static_budget = max(0, render_max_gaussians - dyn_budget)

        dyn_pos = dyn_mask.nonzero(as_tuple=False).squeeze(1)
        dyn_keep = dyn_pos.index_select(
            0,
            torch.topk(score.index_select(0, dyn_pos), k=min(dyn_budget, dyn_pos.shape[0]), largest=True).indices,
        )

        static_pos = (~dyn_mask).nonzero(as_tuple=False).squeeze(1)
        static_k = min(static_budget, static_pos.shape[0])
        if static_k > 0:
            static_keep = static_pos.index_select(
                0,
                torch.topk(score.index_select(0, static_pos), k=static_k, largest=True).indices,
            )
            keep_idx = keep_idx.index_select(0, torch.cat([dyn_keep, static_keep], dim=0))
        else:
            keep_idx = keep_idx.index_select(0, dyn_keep)

    return _select_scene_rows(scene, keep_idx)


def _temporal_score_scale(scene: dict[str, Tensor], t_render: Tensor | float, t_source: Tensor | float) -> Tensor:
    if "gamma" not in scene:
        return scene["opacity"].new_ones(scene["opacity"].shape)
    return temporal_confidence_gate(
        t_render=t_render,
        t_source=t_source,
        gamma=scene["gamma"],
    )


def assemble_scene_for_render(
    frame_gs: list[dict[str, Tensor]],
    target_t_idx: int,
    T: int,
    b_idx: int,
    timestamps: Tensor | None,
    ego2global: Tensor | None,
    target_ego2global_inv: Tensor | None,
    render_max_distance: float = 90.0,
    render_max_gaussians: int = 1200000,
    use_budget_mask: bool = True,
    temporal_decay_enabled: bool = True,
    dyn_tau_hi: float = 0.5,
    dyn_tau_lo: float = 0.5,
    static_crossframe_pool: bool = True,
) -> dict[str, Tensor]:
    fi_target = b_idx * T + target_t_idx
    parts: list[dict[str, Tensor]] = []

    if T == 1:
        gs = _apply_budget_keep(frame_gs[fi_target], use_budget_mask)
        dyn_flag = _get_dyn_flag(gs)
        scene_part = _prune_scene(gs, _SCENE_PART_KEYS)
        scene_part["_dyn_flag"] = dyn_flag
        scene_part["_score"] = scene_part["opacity"]
        scene_part = _distance_prefilter_scene(scene_part, render_max_distance)
        if scene_part is None or scene_part["xyz"].numel() == 0:
            raise RuntimeError("No gaussian parts assembled for rendering.")
        merged = _merge_scene_parts([scene_part])
        culled = _cull_scene(merged, render_max_distance, render_max_gaussians)
        return _prune_scene(culled, _SCENE_FINAL_KEYS)

    t_render = timestamps[target_t_idx] if timestamps is not None else 0.0

    for t_idx in range(T):
        fi = b_idx * T + t_idx
        gs = _apply_budget_keep(frame_gs[fi], use_budget_mask)
        if gs["xyz"].shape[0] == 0:
            continue

        # 双阈值硬互斥：> tau_hi 即动态，其余视为静态（含不确定区），
        # 静态分支再用 (1 - dyn_prob) 做软 opacity 调制。
        dyn_flag_all = _get_dyn_flag(gs)  # [M] float ∈ [0, 1]
        static_mask, dynamic_mask = _dyn_partition(
            dyn_flag_all,
            tau_hi=dyn_tau_hi,
            tau_lo=dyn_tau_lo,
        )

        if t_idx == target_t_idx:
            # 目标帧：静态+动态都保留
            if static_mask.any():
                static_gs = {k: gs[k][static_mask] for k in _SCENE_PART_KEYS if k in gs}
                static_gs["_dyn_flag"] = dyn_flag_all[static_mask]
                # DGGT opacity gating: static 分支（含弱静态）按 (1 - dyn_prob)
                # 做软调制，压制"语义归静态但 dyn_head 仍残留动态把握"的高斯。
                if "dyn_prob" in static_gs:
                    dyn_p = static_gs["dyn_prob"].clamp(0.0, 1.0)
                    static_gs["opacity"] = static_gs["opacity"] * (1.0 - dyn_p)
                static_gs["_score"] = static_gs["opacity"]
                static_gs = _distance_prefilter_scene(static_gs, render_max_distance)
                if static_gs is not None and static_gs["xyz"].numel() > 0:
                    parts.append(static_gs)

            if dynamic_mask.any():
                dyn_gs = {k: gs[k][dynamic_mask] for k in _SCENE_PART_KEYS if k in gs}
                dyn_gs["_dyn_flag"] = dyn_flag_all[dynamic_mask]
                dyn_gs["_score"] = dyn_gs["opacity"]
                # 动态分支保留原 opacity，不做 gating；dyn_prob 仍保留用于 loss。
                dyn_gs = _distance_prefilter_scene(dyn_gs, render_max_distance)
                if dyn_gs is not None and dyn_gs["xyz"].numel() > 0:
                    parts.append(dyn_gs)
            continue

        # 非目标帧：仅在 static_crossframe_pool=True 时做"静态跨帧池"
        # （参考 WorldSplat 的 static reservoir / StreamGS multi-frame static）。
        if not static_crossframe_pool:
            continue
        if not static_mask.any():
            continue

        static_gs = {k: gs[k][static_mask] for k in _SCENE_PART_KEYS if k in gs}
        static_gs["_dyn_flag"] = dyn_flag_all[static_mask]
        if temporal_decay_enabled and timestamps is not None:
            static_gs["_score"] = static_gs["opacity"] * _temporal_score_scale(
                static_gs,
                t_render,
                timestamps[t_idx],
            )
        else:
            static_gs["_score"] = static_gs["opacity"]

        # 非当前帧的静态高斯同样施加 dyn_prob gating（保留 key 用于 loss）
        if "dyn_prob" in static_gs:
            dyn_p = static_gs["dyn_prob"].clamp(0.0, 1.0)
            static_gs["opacity"] = static_gs["opacity"] * (1.0 - dyn_p)

        if ego2global is not None and target_ego2global_inv is not None:
            src_e2g = ego2global[b_idx, t_idx]
            xyz_homo = F.pad(static_gs["xyz"], (0, 1), value=1.0)
            xyz_global = (src_e2g @ xyz_homo.T).T[:, :3]
            static_gs["xyz"] = (
                target_ego2global_inv @ F.pad(xyz_global, (0, 1), value=1.0).T
            ).T[:, :3]
            rot_global = quat_ego_to_world(static_gs["rot"], src_e2g)
            static_gs["rot"] = quat_world_to_ego(rot_global, target_ego2global_inv)

        static_gs = _distance_prefilter_scene(static_gs, render_max_distance)
        if static_gs is not None and static_gs["xyz"].numel() > 0:
            parts.append(static_gs)

    if not parts:
        raise RuntimeError(
            "No gaussian parts assembled for rendering. "
            "This indicates an upstream data/model issue."
        )

    merged = _merge_scene_parts(parts)
    culled = _cull_scene(merged, render_max_distance, render_max_gaussians)
    return _prune_scene(culled, _SCENE_FINAL_KEYS)


def extract_dynamic_only_gs(
    scene_gs: dict[str, Tensor],
    frame_gs: list[dict[str, Tensor]],
    target_t_idx: int,
    b_idx: int,
    T: int,
) -> dict[str, Tensor]:
    """Extract dynamic gaussians from target frame for dyn_aux supervision.

    Uses model-predicted dyn_prob when available, falls back to semantic rules.
    """
    del scene_gs
    fi = b_idx * T + target_t_idx
    gs = frame_gs[fi]
    if gs["xyz"].shape[0] == 0:
        return {"xyz": gs["xyz"][:0]}
    dyn_flag = _get_dyn_flag(gs)
    dyn_mask = dyn_flag >= 0.5
    if not dyn_mask.any():
        return {"xyz": gs["xyz"][:0]}
    return {k: gs[k][dyn_mask] for k in _DYNAMIC_RENDER_KEYS if k in gs}
