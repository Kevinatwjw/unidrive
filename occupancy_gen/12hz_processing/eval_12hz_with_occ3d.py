# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""A minimal training script for DiT using PyTorch DDP."""
import argparse
import os
from collections import OrderedDict
from time import time

import imageio
import numpy as np
import torch
# 开启 TF32 加速矩阵运算 (针对 A100/3090 等新显卡)
# the first flag below was False when we tested this script but True makes A100 training a lot faster:
# torch.backends.cuda.matmul.allow_tf32 = True
# torch.backends.cudnn.allow_tf32 = True
import torch.distributed as dist
from dataload_util import CustomDataset_Tframe_12hz
from dataset import get_nuScenes_label_name
from diffusion import create_diffusion
from diffusion.models import OccDiT
from download import find_model
from mmengine import Config
from mmengine.registry import MODELS
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
from visualize_nuscenes_occupancy import draw_nusc_occupancy_Bev_Front
from model_vae.VAE.vae_2d_resnet_DwT import VAERes2D_DwT
# from diffusers.models import AutoencoderKL


#################################################################################
#                                  Helper Functions                             #
#################################################################################


@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """更新 EMA (Exponential Moving Average) 模型权重"""
    """Step the EMA model towards the current model."""
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())

    for name, param in model_params.items():
        # TODO: Consider applying only to params that require_grad to avoid small numerical changes of pos_embed
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def requires_grad(model, flag=True):
    """设置模型参数是否需要梯度"""
    """Set requires_grad flag for all parameters in a model."""
    for p in model.parameters():
        p.requires_grad = flag


def cleanup():
    """销毁 DDP 进程组"""
    """End DDP training."""
    dist.destroy_process_group()


def generate_list(m, Tframe=5):
    """生成滑动窗口索引列表"""
    result = []
    for i in range(0, m - Tframe, Tframe):
        result.append(i)

    if m % Tframe != 0:
        result.append(m - Tframe)

    return result


# find token in gts

#################################################################################
#                                  Eval Loop                                    #
#################################################################################


def main(args):
    """DiT 模型 12Hz 生成评测主函数"""
    """Trains a new DiT model."""
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."

    torch.set_grad_enabled(False) # 全程关闭梯度计算
    # Variables for monitoring/logging purposes:
    time()

    # ==========================
    # 1. DDP 分布式环境初始化
    # ==========================
    dist.init_process_group("nccl")
    assert args.global_batch_size % dist.get_world_size() == 0, f"Batch size must be divisible by world size."
    rank = dist.get_rank()
    # rank=args.local_rank
    device = rank % torch.cuda.device_count()
    seed = args.global_seed * dist.get_world_size() + rank

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.set_device(device)
    print(f"Starting rank={rank}, seed={seed}, world_size={dist.get_world_size()}.")

    # ==========================
    # 2. 参数配置
    # ==========================
    Tframe = 5 # 时间窗口长度
    use_bev_concat = True # 是否拼接 BEV 特征
    use_occ_meta = True # 是否使用 Pose 等元数据
    use_vq = False # 是否使用 Vector Quantization (VAE类型)

    # 元数据维度计算模式
    meta_num_mode = 3
    if meta_num_mode == 1:
        meta_num = 4 * Tframe + 12 * (Tframe - 1)
    elif meta_num_mode == 2:
        meta_num = 4 + 12 * (Tframe - 1)
    else:
        meta_num = 4

    in_ch = args.in_ch # 输入通道数 (Latent Dim)
    vis = args.vis # 是否可视化
    ref_idx = 0 # 参考帧索引
    scale_factor = 70 # Latent 缩放因子
    
     # BEV 通道选择 (过滤掉不需要的语义类)
    bev_ch_use = [0, 2, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
    lambda_np = args.lambda_noise_prior

    # DiT 模型配置字典
    DiT_cfg = {
        "depth": 12,
        "in_channels": in_ch,
        "hidden_size": 512,
        "use_label": False,
        "use_bev_concat": use_bev_concat,
        "bev_in_ch": 1,
        "bev_out_ch": 1,
        "use_meta": use_occ_meta,
        "meta_num": meta_num,
        "direct_concat": True,
        "Tframe": Tframe,
    }

    
    # ==========================
    # 3. 构建与加载 DiT 模型
    # ==========================
    Dit_model = OccDiT(**DiT_cfg).to(device)

    ckpt_path = args.ckpt or f"DiT-XL-2-{args.image_size}x{args.image_size}.pt"
    state_dict = find_model(ckpt_path)
    Dit_model.load_state_dict(state_dict, strict=True)
    Dit_model.eval()  # 必须开启 Eval 模式！

    # 日志路径设置
    ckpt_path_list = ckpt_path.split("/")
    if args.log_path is not None:
        log_path = args.log_path
    else:
        log_path = "/".join(ckpt_path_list[:-2])

    # 创建扩散采样器 (DDIM 50步)
    # diffusion = create_diffusion(str(args.num_sampling_steps))  # default: 1000 steps, linear noise schedule
    diffusion = create_diffusion("ddim50")  # default: 1000 steps, linear noise schedule
    iter_num = ckpt_path_list[-1].split(".")[0]

    # 可视化输出目录
    # vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{args.vae}").to(device)
    if args.vis_root is not None:
        vis_root = args.vis_root
    else:
        vis_root = "/".join(ckpt_path_list[:-2]) + f"/vis_continuous/video12hz_inversion_{args.cfg_scale}_withocc3d/"
    
    if args.zvis_root is not None:
        zvis_root = args.zvis_root
    else:
        zvis_root = "/".join(ckpt_path_list[:-2]) + "/vis_continuous/zvis/"

    # 包装 DDP 模型
    Dit_model = DDP(Dit_model.to(device), device_ids=[rank])

    # ==========================
    # 4. 数据集与加载器 (Dataset & Loader)
    # ==========================
    # 使用命令行参数指定的数据路径
    imageset = args.imageset
    occ_base_path = args.occ_base_path
    bev_path = args.bev_path
    gen_occ_save_path = args.gen_occ_save_path

     # 初始化 12Hz Dataset
    dataset = CustomDataset_Tframe_12hz(
        imageset, occ_base_path, bev_path, bev_ch_use, meta_num=4, Tframe=Tframe, use_clip=True, return_token=True
    )

    # print("succeess")

    bz = int(args.global_batch_size // dist.get_world_size())
    # bz=1
    if vis:
        bz = 1   # 可视化模式强制 Batch Size 为 1
    sampler = DistributedSampler(
        dataset, num_replicas=dist.get_world_size(), rank=rank, shuffle=True, seed=args.global_seed
    )
    loader = DataLoader(
        dataset,
        batch_size=bz,
        shuffle=False,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    # ==========================
    # 5. 加载 VAE 模型 (用于 Latent 解码)
    # ==========================
    # Prepare models for training:
    # update_ema(ema, model.module, decay=0)  # Ensure EMA is initialized with synced weights
    Dit_model.eval()  # important! This enables embedding dropout for classifier-free guidance
    # ema.eval()  # EMA model should always be in eval mode
    cfg1 = Config.fromfile(args.vae_config)
    OccVAE = MODELS.build(cfg1.model)
    OccVAE = OccVAE.to(device)
    resume_from = args.vae_ckpt
    vae_ckpt = torch.load(resume_from, map_location="cpu")
    OccVAE.load_state_dict(vae_ckpt["state_dict"], strict=True)
    # OccVAE = DDP(OccVAE.to(device), device_ids=[rank])
    # OccVAE = OccVAE.to(device)
    # # eval
    OccVAE.eval()

    # from model_vae.VAE.AE_eval import Autoencoder_2D
    # ae_eval = Autoencoder_2D(num_classes=18,expansion=4)

    # ae_ckpt_path = args.ae_ckpt
    # ae_ckpt = torch.load(ae_ckpt_path,map_location='cpu')
    # ae_eval.load_state_dict(ae_ckpt['state_dict'], strict=True)
    # ae_eval = ae_eval.to(device)
    # ae_eval.eval()

    # 初始化 Logger
    from mmengine.logging import MMLogger

    if not vis:
        # 确保日志目录存在
        os.makedirs(log_path, exist_ok=True)
        log_file = os.path.join(log_path, f"Dit_eval_12hz_withocc3d_{iter_num}_{args.cfg_scale}_{lambda_np}.log")
        logger = MMLogger("genocc", log_file=log_file)
        MMLogger._instance_dict["genocc"] = logger
        logger.info(f"Cfg scale:{args.cfg_scale}")

    # 获取标签映射名称 (用于 IOU 计算等，此处仅做准备)
    label_name = get_nuScenes_label_name(cfg1.label_mapping)
    unique_label = np.asarray(cfg1.unique_label)
    [label_name[l] for l in unique_label]

    # CalMeanIou_sem = multi_step_MeanIou(unique_label, cfg1.get('ignore_label', -100), unique_label_str, 'sem', times=p_time)
    # CalMeanIou_sem.reset()
    # CalMeanIou_vox = multi_step_MeanIou([1], cfg1.get('ignore_label', -100), ['occupied'], 'vox', times=p_time)
    # CalMeanIou_vox.reset()

    # Cal_fid_mmd = multi_step_fid_mmd()
    # Cal_TC = multi_step_TemporalConsistency("TC",times=p_time)
    # Cal_TC.reset()
    os.makedirs(gen_occ_save_path, exist_ok=True)

    # ==========================
    # 6. 推理循环 (Inference Loop)
    # ==========================
    with torch.no_grad():
        # 遍历数据加载器
        # for epoch in range(start_epoch, args.epochs):
        #     sampler.set_epoch(epoch)

        # for i_iter_val, (occ_ori_all,y_all,occ_meta_all, pose_meta_all,tokens) in enumerate(tqdm(loader)):
        # y: BEV Layout (条件), occ_meta/pose_meta: 姿态信息
        for i_iter_val, (occ_ori, y, occ_meta, pose_meta, tokens, bev_ori) in enumerate(tqdm(loader)):
            # ================= 断点续跑检查 =================
            # 1. 检查数据文件 (.npz) 是否完整
            data_files_exist = True
            for i_t in range(Tframe):
                token_name = tokens[i_t][0]
                expected_npz_path = os.path.join(gen_occ_save_path, f"{token_name}.npz")
                if not os.path.exists(expected_npz_path):
                    data_files_exist = False
                    break
            
            # 2. 检查可视化文件 (.mp4) 是否完整 (仅当开启可视化时检查)
            vis_files_exist = True
            if vis:
                expected_vis_folder = os.path.join(vis_root, str(i_iter_val))
                expected_video_path = os.path.join(expected_vis_folder, "output.mp4")
                if not os.path.exists(expected_video_path) or os.path.getsize(expected_video_path) == 0:
                    vis_files_exist = False
            if data_files_exist and vis_files_exist:
                print(f"Skipping batch {i_iter_val} (All data & vis exist)")
                continue
            # ===========================================
            occ_ori = occ_ori.to(device)
            y = y.to(device)

            # n_time=z_ori.shape[1]-1
            
            # --- Step 1: VAE Encode ---
            # 将 GT Occupancy 编码为 Latent Space z_ori
            with torch.no_grad():
                z_ori = OccVAE.encode(occ_ori) * scale_factor  # x: B C T H W
            
            # --- Step 2: 准备条件 ---
            z = z_ori # 此时 z 还等于 z_ori

            # 为 Classifier-Free Guidance (CFG) 准备输入:
            # 复制一份 z 
            z = torch.cat([z, z], 0)
            # 准备 Null Condition (空条件)，用于 CFG 中的无条件生成分支
            y_null = -torch.ones_like(y)
            y = torch.cat([y, y_null], 0)
            # 准备 Meta (Pose) 信息
            if use_occ_meta:
                if meta_num_mode == 1:
                    new_meta = torch.cat(
                        (occ_meta.reshape(-1, 4 * Tframe), pose_meta.reshape(-1, 12 * (Tframe - 1))), dim=1
                    )
                elif meta_num_mode == 2:
                    new_meta = torch.cat((occ_meta[:, ref_idx], pose_meta.reshape(-1, 12 * (Tframe - 1))), dim=1)
                else:
                    new_meta = occ_meta[:, ref_idx]
                new_meta = new_meta.to(device)

                # Meta 也需要复制一份用于 Batch 拼接
                new_meta = torch.cat([new_meta, new_meta], 0)

                # new_meta_null = torch.zeros_like(new_meta)
                # new_meta = torch.cat([new_meta, new_meta_null], 0)
                model_kwargs = dict(y=y, meta=new_meta, cfg_scale=args.cfg_scale)

            else:
                model_kwargs = dict(y=y, cfg_scale=args.cfg_scale)

            # use ddim inversion
            # --- Step 3: DDIM Inversion (关键步骤) ---
            # 目的：从真实图像(Latent)反推噪声，作为生成的起点，能更好地保留结构。
            z_ori_inv = torch.cat([z_ori, z_ori], 0)  # ddim inversion
            latent = z_ori_inv.clone().detach()
            # 在 Inversion 过程中，cfg_scale 设为 1 (不使用 guidance)
            model_kwargs_inv = dict(y=y, meta=new_meta, cfg_scale=1)
            # 反向采样循环: 从 t=20 到 t=50 (args.num_sampling_steps)
            # 这不是完全的反向（0->T），而是局部反向，类似于 SDEdit 的思路
            for t in range(20, args.num_sampling_steps):
                t_inv = torch.full((z.shape[0],), t).to(device)
                # t_inv = torch.randint(0, 1, (z.shape[0],), device=device)
                ddim_inversion_samples = diffusion.ddim_reverse_sample(
                    Dit_model.module.forward_with_cfg, latent, t_inv, model_kwargs=model_kwargs_inv
                )
                # c_latent,uc_latent = ddim_inversion_samples['sample'].chunk(2, dim=0)
                # latent = torch.cat([c_latent, c_latent], 0)
                latent = ddim_inversion_samples["sample"]
                # vis_matrix(latent[0,1,0].cpu().numpy(),zvis_root+f"{i_iter_val}_01_{t}.png")
            inversion_noise, _ = latent.chunk(2, dim=0)
            # z = torch.cat([inversion_noise, inversion_noise], 0)

            # --- Step 4: 构造初始噪声 (Noise Mixing) ---
            # z = 0.8 * 高斯随机噪声 + 0.5 * Inversion得到的噪声
            # 这种混合策略可以在增加多样性的同时，保留一部分原始数据的结构先验
            z = 0.8 * torch.randn((bz, in_ch, Tframe, 50, 50), device=device) + 0.5 * inversion_noise
            z = torch.cat([z, z], 0) # 再次为 CFG 复制

            samples = diffusion.ddim_sample_loop(
                Dit_model.module.forward_with_cfg,
                z.shape,
                z,
                clip_denoised=False,
                model_kwargs=model_kwargs,
                progress=False,
                device=device,
            )

            samples, _ = samples.chunk(2, dim=0)    # 移除 Null class 的生成结果
            samples = samples / scale_factor # 还原 Scale

            # --- Step 6: VAE Decode ---
            rec_shape = [bz, Tframe, 200, 200, 16]
            if use_vq == False:
                result = OccVAE.generate(samples, rec_shape)
            else:
                result = OccVAE.generate_vq(samples, rec_shape)
            logit = result["logits"]
            pred = logit.argmax(dim=-1)   # 最终预测类别 (200, 200, 16)
            dist.barrier()

            # --- Step 7: 保存结果 ---
            # Save Generated npz
            for i_t in range(Tframe):
                pred_bz0 = pred.squeeze().cpu().numpy()
                print(pred_bz0.shape, tokens[i_t])
                np.savez_compressed(f"{gen_occ_save_path}/{tokens[i_t][0]}.npz", occ=pred_bz0[i_t])

            # --- Step 8: 可视化 (如果开启) ---
            if vis:
                # bz = 1
                # dst_dir = os.path.join(vis_root,str(i_iter_val))
                os.makedirs(vis_root, exist_ok=True)
                os.makedirs(zvis_root, exist_ok=True)

                y[0].squeeze().cpu().numpy()
                pred = pred.squeeze().cpu().numpy()
                occ_ori = occ_ori.squeeze().cpu().numpy()

                save_path = f"{vis_root}/{i_iter_val}"
                video_filepath = os.path.join(save_path, "output.mp4")
                images = []
                for i in range(Tframe):
                    # if len(images)>i+i_t:
                    #     continue
                    pred_i = pred[i]
                    token = tokens[i][0]
                    bev_layout = bev_ori[0][i].cpu().numpy()
                    save_folder = os.path.join(save_path, "{}_assets".format(token))
                    cat_save_file = os.path.join(save_path, "{}_cat_vis.png".format(token))
                    # for i_cam in range(6):
                    #     cam_positions.append([118.7195754824976, 118.70290907014409, 120.11124225247899])
                    #     focal_positions.append([0.008333206176757812, -0.008333206176757812, 1.399999976158142])
                    #
                    # 调用可视化函数绘制 3D 场景
                    cat_image = draw_nusc_occupancy_Bev_Front(
                        voxels=pred_i,
                        vox_origin=np.array([-40, -40, -1]),
                        voxel_size=np.array([0.4, 0.4, 0.4]),
                        # vox_origin=np.array([-50, -50, -5]),
                        # voxel_size=np.array([0.5, 0.5, 0.5]),
                        grid=np.array([200, 200, 16]),
                        pred_lidarseg=None,
                        target_lidarseg=None,
                        save_folder=save_folder,
                        cat_save_file=cat_save_file,
                        cam_positions=None,
                        focal_positions=None,
                        bev_layout=bev_layout,
                    )

                    images.append(cat_image)
                # 合成视频
                with imageio.get_writer(video_filepath, fps=2) as video:
                    for image in images:
                        image = np.array(image)
                        video.append_data(image)


if __name__ == "__main__":
    # Default args here will train DiT-XL/2 with the hyperparameters we used in our paper (except training iters).
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-size", type=int, choices=[256, 128], default=256)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--global-batch-size", type=int, default=1)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--vae", type=str, choices=["ema", "mse"], default="ema")  # Choice doesn't affect training
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--cfg-scale", type=float, default=4.0)
    parser.add_argument("--in_ch", type=int, default=4)
    # parser.add_argument("--log-every", type=int, default=500)
    # parser.add_argument("--ckpt-every", type=int, default=5000)
    parser.add_argument("--ckpt", type=str, default="ckpt/DiT/0600000.pt")
    parser.add_argument("--vis", action="store_true", default=False)
    # parser.add_argument("--local_rank", type=int,default=0)
    parser.add_argument("--vae_ckpt", type=str, default="ckpt/VAE/epoch_296.pth")
    parser.add_argument("--vae_config", type=str, default="config/train_vae_4_DwT_L_me.py")
    parser.add_argument("--ae_ckpt", type=str, default="ckpt/AE_eval/epoch_196.pth")
    parser.add_argument("--lambda_noise_prior", type=float, default=0.05)
    # parser.add_argument('--py-config', default='./config/train_vqvae_4.py')
    parser.add_argument("--num-sampling-steps", type=int, default=50)  # 1000
    parser.add_argument("--imageset", type=str, default="./data/nuscenes_mmdet3d-12Hz/nuscenes_mini_advanced_12Hz_infos_val.pkl", 
                        help="12Hz 数据集信息文件路径")
    parser.add_argument("--occ-base-path", type=str, default="./data/GT_occupancy_mini_12Hz_800_800/dense_voxels_with_semantic/",
                        help="12Hz 占据体数据路径，GT Occ 路径")
    parser.add_argument("--bev-path", type=str, default="./data/bev_layout/12hz_200_200_mini/val",
                        help="BEV Layout 路径 (由 save_bevlayout_12hz.py 生成)")
    parser.add_argument("--gen-occ-save-path", type=str, default="./data/results/occupancy/eval_results_mini_200_200_12Hz/val",
                        help="生成结果保存路径")
    parser.add_argument("--log-path", type=str, default=None,
                        help="日志保存路径，默认从 ckpt 路径自动推导")
    parser.add_argument("--vis-root", type=str, default=None,
                        help="可视化输出根目录，默认从 ckpt 路径自动推导")
    parser.add_argument("--zvis-root", type=str, default=None,
                        help="Latent 可视化输出根目录，默认从 ckpt 路径自动推导")
    args = parser.parse_args()
    main(args)


"""
export PYTHONPATH=$PYTHONPATH:$(pwd)/occupancy_gen
torchrun --nnodes=1 --nproc_per_node=1 \
    occupancy_gen/12hz_processing/eval_12hz_with_occ3d.py \
    --ckpt "./ckpt/DiT/0600000.pt" \
    --vae_ckpt "./ckpt/VAE/epoch_296.pth" \
    --vae_config "./occupancy_gen/config/train_vae_4_DwT_L_me.py" \
    --imageset "./data/nuscenes_mmdet3d-12Hz/nuscenes_mini_advanced_12Hz_infos_val.pkl" \
    --occ-base-path "./data/GT_occupancy_mini_12Hz_800_800/dense_voxels_with_semantic/" \
    --bev-path "./data/bev_layout/12hz_200_200_mini/val" \
    --gen-occ-save-path "./data/results/occupancy/eval_results_mini_200_200_12Hz/val" \
    --vis-root "./data/results/occupancy/eval_results_mini_200_200_12Hz/val/vis_output_val" \
    --zvis-root "./data/results/occupancy/eval_results_mini_200_200_12Hz/val/vis_output_val" \
    --num-workers 0 \
    --log-path "./data/results/occupancy/eval_results_mini_200_200_12Hz/train/log"


export PYTHONPATH=$PYTHONPATH:$(pwd)/occupancy_gen
torchrun --nnodes=1 --nproc_per_node=1 \
    occupancy_gen/12hz_processing/eval_12hz_with_occ3d.py \
    --ckpt "./ckpt/DiT/0600000.pt" \
    --vae_ckpt "./ckpt/VAE/epoch_296.pth" \
    --vae_config "./occupancy_gen/config/train_vae_4_DwT_L_me.py" \
    --imageset "./data/nuscenes_mmdet3d-12Hz/nuscenes_mini_advanced_12Hz_infos_train.pkl" \
    --occ-base-path "./data/GT_occupancy_mini_12Hz_800_800/dense_voxels_with_semantic/" \
    --bev-path "./data/bev_layout/12hz_200_200_mini/train" \
    --gen-occ-save-path "./data/results/occupancy/eval_results_mini_200_200_12Hz/train" \
    --vis-root "./data/results/occupancy/eval_results_mini_200_200_12Hz/train/vis_output_train" \
    --zvis-root "./data/results/occupancy/eval_results_mini_200_200_12Hz/train/vis_output_train" \
    --num-workers 0 \
    --log-path "./data/results/occupancy/eval_results_mini_200_200_12Hz/train/log"

export PYTHONPATH=$PYTHONPATH:$(pwd)/occupancy_gen
torchrun --nnodes=1 --nproc_per_node=1 \
    occupancy_gen/12hz_processing/eval_12hz_with_occ3d.py \
    --ckpt "./ckpt/DiT/0600000.pt" \
    --vae_ckpt "./ckpt/VAE/epoch_296.pth" \
    --vae_config "./occupancy_gen/config/train_vae_4_DwT_L_me.py" \
    --num-workers 16 \
    --vis

export PYTHONPATH=$PYTHONPATH:$(pwd)/occupancy_gen
torchrun --nnodes=1 --nproc_per_node=1 \
    occupancy_gen/12hz_processing/eval_12hz_with_occ3d.py \
    --ckpt "./ckpt/DiT/0600000.pt" \
    --vae_ckpt "./ckpt/VAE/epoch_296.pth" \
    --vae_config "./occupancy_gen/config/train_vae_4_DwT_L_me.py" \
    --num-workers 16\
    --global-batch-size 1
"""