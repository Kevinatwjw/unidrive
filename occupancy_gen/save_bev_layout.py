import argparse
import os
import os.path as osp
import time
import warnings

import numpy as np
import torch
from mmengine import Config
from mmengine.logging import MMLogger
# from mmengine.registry import MODELS
from mmengine.runner import set_random_seed
from tqdm import tqdm
# from occupancy_gen.model_vae.VAE.vae_2d_resnet_DwT import VAERes2D_DwT

warnings.filterwarnings("ignore")


def pass_print(*args, **kwargs):
    pass


def main(args):
    # ==========================
    # 1. 全局设置 (Global Settings)
    # ==========================
    # 设置随机种子，确保实验可复现
    set_random_seed(args.seed)
    # 设置 CUDNN 为确定性模式（牺牲少量性能换取可复现性）
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    # ==========================
    # 2. 加载配置 (Load Config)
    # ==========================
    # 从 python 配置文件中读取配置对象
    cfg = Config.fromfile(args.py_config)
    cfg.work_dir = args.work_dir

    # 创建工作目录用于保存日志
    os.makedirs(args.work_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    # 定义日志文件路径
    log_file = osp.join(args.work_dir, f'{cfg.get("data_type", "gts")}_visualize_autoreg_{timestamp}.log')
    # 初始化 MMLogger
    logger = MMLogger("genocc", log_file=log_file)
    MMLogger._instance_dict["genocc"] = logger
    logger.info(f"Config:\n{cfg.pretty_text}")

    # # ==========================
    # # 3. 构建模型 (Build Model) —— 仅保存 bevmaps 时不推理，注释以缩短启动时间
    # # ==========================
    # # 使用 mmengine 的注册机制构建模型
    # my_model = MODELS.build(cfg.model)
    # my_model.init_weights()
    # n_parameters = sum(p.numel() for p in my_model.parameters() if p.requires_grad)
    # logger.info(f"Number of params: {n_parameters}")
    # my_model = my_model.cuda()
    # raw_model = my_model
    # logger.info("done ddp model")

    # 导入获取 DataLoader 的函数 (假设在当前目录的 dataset.py 中)
    from dataset import get_dataloader
    # 获取训练和验证的数据加载器
    train_dataset_loader, val_dataset_loader = get_dataloader(
        cfg.train_dataset_config,
        cfg.val_dataset_config,
        cfg.train_wrapper_config,
        cfg.val_wrapper_config,
        cfg.train_loader,
        cfg.val_loader,
        dist=False,
    )

    # # ==========================
    # # 4. 加载检查点 (Load Checkpoint) —— 仅保存 bevmaps 时不推理，注释以缩短启动时间
    # # ==========================
    # cfg.resume_from = ""
    # if osp.exists(osp.join(args.work_dir, "latest.pth")):
    #     cfg.resume_from = osp.join(args.work_dir, "latest.pth")
    # if args.resume_from:
    #     cfg.resume_from = args.resume_from
    # logger.info("resume from: " + cfg.resume_from)
    # logger.info("work dir: " + args.work_dir)
    # epoch = "last"
    # if cfg.resume_from and osp.exists(cfg.resume_from):
    #     map_location = "cpu"
    #     ckpt = torch.load(cfg.resume_from, map_location=map_location)
    #     print(raw_model.load_state_dict(ckpt["state_dict"], strict=False))
    #     epoch = ckpt["epoch"]
    #     print(f"successfully resumed from epoch {epoch}")
    # elif cfg.load_from:
    #     ckpt = torch.load(cfg.load_from, map_location="cpu")
    #     if "state_dict" in ckpt:
    #         state_dict = ckpt["state_dict"]
    #     else:
    #         state_dict = ckpt
    #     print(raw_model.load_state_dict(state_dict, strict=False))

    # ==========================
    # 5. 准备评估/生成 (Prepare Eval)
    # ==========================
    logger.info("work dir: " + args.work_dir)
    os.environ["eval"] = "true"
    # 硬编码保存根目录
    # save_root = "./data/step2"
    save_root = "./data/bev_layout/2hz_200_200_16" # 根据需要修改保存路径

    # 保存格式控制：是否使用命名键 "bev_map"（默认 False，保持原有格式）
    use_named_key = getattr(args, "use_named_key", False)
    overwrite = getattr(args, "overwrite", False)
    if overwrite:
        logger.info("overwrite=True：已存在的文件将被覆盖")
    else:
        logger.info("断点续跑：已存在的 .npz 将跳过，使用 --overwrite 可覆盖")

    with torch.no_grad(): # 关闭梯度计算，节省显存

        # ==========================
        # 6. 处理训练集 (Process Train)
        # ==========================
        save_path = f"{save_root}/train"
        bev_save_path = f"{save_path}"
        os.makedirs(bev_save_path, exist_ok=True)

        # 注意：这里并没有把数据输入 my_model，而是直接保存 dataset 加载出来的 bevmaps
        for i_iter_val, (input_occs, target_occs, metas, bevmaps) in enumerate(tqdm(train_dataset_loader)):
            scene_len = len(metas[0]["scene_token"])
            bevmap = np.squeeze(bevmaps.cpu().numpy())

            # save code保存逻辑（断点续跑：存在则跳过，除非 --overwrite）
            for i in range(scene_len):
                scene_token = metas[0]["scene_token"][i]
                bev_save_filepath = os.path.join(bev_save_path, f"{scene_token}")
                out_file = bev_save_filepath + ".npz"
                if not overwrite and osp.exists(out_file):
                    continue
                if use_named_key:
                    np.savez(bev_save_filepath, bev_map=bevmap[i])
                else:
                    np.savez(bev_save_filepath, bevmap[i])

        # ==========================
        # 7. 处理验证集 (Process Val)
        # ==========================
        save_path = f"{save_root}/val"
        bev_save_path = f"{save_path}"
        os.makedirs(bev_save_path, exist_ok=True)

        for i_iter_val, (input_occs, target_occs, metas, bevmaps) in enumerate(tqdm(val_dataset_loader)):
            scene_len = len(metas[0]["scene_token"])
            bevmap = np.squeeze(bevmaps.cpu().numpy())

            for i in range(scene_len):
                scene_token = metas[0]["scene_token"][i]
                bev_save_filepath = os.path.join(bev_save_path, f"{scene_token}")
                out_file = bev_save_filepath + ".npz"
                if not overwrite and osp.exists(out_file):
                    continue
                if use_named_key:
                    np.savez(bev_save_filepath, bev_map=bevmap[i])
                else:
                    np.savez(bev_save_filepath, bevmap[i])


if __name__ == "__main__":
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="")
    # 配置文件路径
    parser.add_argument("--py-config", default="config/save_step2_me.py")
    # 工作目录/日志保存路径
    parser.add_argument("--work-dir", type=str, default="./ckpt/VAE/")
    # 恢复权重的路径
    parser.add_argument("--resume-from", type=str, default="")
    # 可视化目录名(本脚本实际未使用)
    parser.add_argument("--dir-name", type=str, default="vis")
    # 随机种子
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-trials", type=int, default=10)
    # 保存格式控制
    parser.add_argument(
        "--use-named-key",
        action="store_true",
        help="使用命名键 'bev_map' 保存（默认 False，使用未命名格式 'arr_0'）"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖已存在的 .npz 文件；不加则断点续跑（已存在则跳过）"
    )
    args = parser.parse_args()

    ngpus = 1
    args.gpus = ngpus

    main(args)


"""
使用示例：

# 默认格式 + 断点续跑（已存在的 .npz 跳过）
python ./occupancy_gen/save_bev_layout.py \
    --py-config="occupancy_gen/config/save_step2_me.py" \
    --work-dir="ckpt/VAE/"

# 覆盖已存在文件
python ./occupancy_gen/save_bev_layout.py \
    --py-config="occupancy_gen/config/save_step2_me.py" \
    --work-dir="ckpt/VAE/" \
    --overwrite

# 命名键 + 断点续跑
python ./occupancy_gen/save_bev_layout.py \
    --py-config="occupancy_gen/config/save_step2_me.py" \
    --work-dir="ckpt/VAE/" \
    --use-named-key
"""
