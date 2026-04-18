"""
@file   extract_masks.py
@author Jianfei Guo, Shanghai AI Lab
@brief  Extract semantic mask (Sky Mask) using SegFormer

Using SegFormer, 2021. Cityscapes 83.2%
Relies on timm==0.3.2 & pytorch 1.8.1 (buggy on pytorch >= 1.9)

Installation:
    NOTE: mmcv-full==1.2.7 requires another pytorch version & conda env.
        Currently mmcv-full==1.2.7 does not support pytorch>=1.9; 
            will raise AttributeError: 'super' object has no attribute '_specify_ddp_gpu_num'
        Hence, a seperate conda env is needed.

    git clone https://github.com/NVlabs/SegFormer

    conda create -n segformer python=3.8
    conda activate segformer
    pip install torch==1.8.1+cu111 torchvision==0.9.1+cu111 torchaudio==0.8.1 -f https://download.pytorch.org/whl/torch_stable.html
    pip install timm==0.3.2 pylint debugpy opencv-python attrs ipython tqdm imageio scikit-image omegaconf
    pip install mmcv-full==1.2.7 --no-cache-dir
    
    cd SegFormer
    pip install .

Usage:
    python extract_masks.py \
        --data_root ./data/nuscenes \
        --train_pkl_path ./data/nuscenes_mini_infos_temporal_train_scene_v2.pkl \
        --render_path ./data/results/video/render_maps_2Hz_mini/train \
        --segformer_path /path/to/SegFormer \
        --device cuda:0 \
        --index_list 0 1 2  # 可选，不指定则处理全部
"""

from mmseg.apis import inference_segmentor, init_segmentor
import os
import pickle
import imageio
import numpy as np
from tqdm import tqdm
from argparse import ArgumentParser
from PIL import Image

# Cityscapes 语义类别（SegFormer 输出）
# sky 的 ID 是 10（Cityscapes 标准）
SKY_CLASS_ID = 10

# nuScenes 相机列表
cams = ["CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT"]


def extract_sky_mask_for_token(
    item_data: dict,
    base_path: str,
    data_root: str,
    model,
    logger=None,
):
    """
    为单个 token 的所有相机提取 sky_mask。
    
    Args:
        item_data: PKL 中的 frame 数据，包含 token、cams 等信息
        base_path: 输出根目录（与 render_eval_condition_gussian.py 的 base_path 相同）
        data_root: nuScenes 数据根目录（用于加载原始图像）
        model: SegFormer 模型
        logger: 日志记录器（可选）
    """
    sample_token = item_data["token"]
    
    if logger:
        logger.info(f"Processing token: {sample_token}")
    
    # 创建 token 目录和 sky_mask_dir
    token_dir = os.path.join(base_path, sample_token)
    sky_mask_dir = os.path.join(token_dir, "sky_mask_dir")
    os.makedirs(sky_mask_dir, exist_ok=True)
    
    # 遍历所有相机
    for cam in cams:
        if cam not in item_data["cams"]:
            if logger:
                logger.warning(f"Camera {cam} not found in token {sample_token}, skipping...")
            continue
        
        cam_info = item_data["cams"][cam]
        
        # 获取图像路径
        # 处理相对路径: pkl 里可能是 './data/nuscenes/samples/...' 或 'samples/...'
        rel_path = cam_info.get("data_path", None)
        if rel_path is None:
            if logger:
                logger.warning(f"data_path not found for {cam} in token {sample_token}, skipping...")
            continue
        
        # 移除开头的 "./"
        if rel_path.startswith("./"):
            rel_path = rel_path[2:]
        
        # 如果 rel_path 里包含 "samples/..."，就从 "samples" 开始截断
        if "samples/" in rel_path:
            rel_path = rel_path.split("samples/")[-1]
            rel_path = os.path.join("samples", rel_path)
        
        # 防止 rel_path 是绝对路径导致 join 失效
        rel_path = rel_path.lstrip("/")
        
        img_path = os.path.join(data_root, rel_path)
        
        # 检查图像文件是否存在
        if not os.path.exists(img_path):
            if logger:
                logger.warning(f"Image not found: {img_path}, skipping...")
            continue
        
        # 使用 SegFormer 进行语义分割
        try:
            result = inference_segmentor(model, img_path)
            mask = result[0].astype(np.uint8)  # [H, W] Cityscapes label IDs
            
            # 提取 sky mask (ID=10)
            sky_mask = (mask == SKY_CLASS_ID).astype(np.uint8) * 255  # [H, W] 0/255
            
            # 保存 sky mask: base_path/token/sky_mask_dir/CAM_NAME.png
            sky_mask_save_path = os.path.join(sky_mask_dir, f"{cam}.png")
            imageio.imwrite(sky_mask_save_path, sky_mask)
            
            if logger:
                logger.info(f"Saved sky mask: {sky_mask_save_path}")
        
        except Exception as e:
            if logger:
                logger.error(f"Error processing {cam} for token {sample_token}: {e}")
            continue


if __name__ == "__main__":
    parser = ArgumentParser(description="Extract sky masks using SegFormer")
    parser.add_argument("--data_root", type=str, required=True,
                        help="nuScenes 数据根目录（用于加载原始图像）")
    parser.add_argument("--train_pkl_path", type=str, required=True,
                        help="PKL 文件路径（包含 frame 信息）")
    parser.add_argument("--render_path", type=str, required=True,
                        help="输出根目录（与 render_eval_condition_gussian.py 的 base_path 相同）")
    parser.add_argument("--segformer_path", type=str, default=None,
                        help="SegFormer 代码库路径（如果未指定 config/checkpoint，则从此路径查找）")
    parser.add_argument("--config", type=str, default=None,
                        help="SegFormer 配置文件路径（可以是绝对路径或相对于 segformer_path 的路径）")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="SegFormer 模型权重路径（可以是绝对路径或相对于 segformer_path 的路径）")
    parser.add_argument("--device", default="cuda:0",
                        help="推理设备")
    parser.add_argument("--index_list", nargs="+", type=int, default=None,
                        help="要处理的 frame 索引列表（不指定则处理全部）")
    parser.add_argument("--ignore_existing", action="store_true",
                        help="跳过已存在的 sky_mask 文件")
    parser.add_argument("--log_dir", type=str, default="./video_gen/log",
                        help="日志目录")
    
    args = parser.parse_args()
    
    # 设置 SegFormer 配置和权重路径
    # 如果用户提供了绝对路径的 config/checkpoint，直接使用
    # 否则，需要 segformer_path 来构建路径
    if args.config is None or args.checkpoint is None:
        if args.segformer_path is None:
            raise ValueError(
                "必须提供 --segformer_path 或同时提供 --config 和 --checkpoint。\n"
                "示例：--segformer_path /path/to/SegFormer\n"
                "或者：--config /path/to/config.py --checkpoint /path/to/checkpoint.pth"
            )
        if not os.path.exists(args.segformer_path):
            raise FileNotFoundError(
                f"SegFormer 路径不存在: {args.segformer_path}\n"
                f"请确保已克隆 SegFormer 仓库并设置正确的路径。"
            )
    
    # 设置默认 config 路径
    if args.config is None:
        args.config = os.path.join(args.segformer_path, "local_configs", "segformer", "B5", 
                                   "segformer.b5.1024x1024.city.160k.py")
    elif not os.path.isabs(args.config):
        # 如果是相对路径，先尝试相对于当前工作目录，如果不存在再相对于 segformer_path
        if os.path.exists(args.config):
            args.config = os.path.abspath(args.config)
        elif args.segformer_path:
            args.config = os.path.join(args.segformer_path, args.config)
    
    # 设置默认 checkpoint 路径
    if args.checkpoint is None:
        args.checkpoint = os.path.join(args.segformer_path, "pretrained", 
                                      "segformer.b5.1024x1024.city.160k.pth")
    elif not os.path.isabs(args.checkpoint):
        # 如果是相对路径，先尝试相对于当前工作目录，如果不存在再相对于 segformer_path
        if os.path.exists(args.checkpoint):
            args.checkpoint = os.path.abspath(args.checkpoint)
        elif args.segformer_path:
            args.checkpoint = os.path.join(args.segformer_path, args.checkpoint)
    
    # 验证文件是否存在
    if not os.path.exists(args.config):
        raise FileNotFoundError(
            f"配置文件不存在: {args.config}\n"
            f"请检查路径是否正确，或使用 --config 指定正确的配置文件路径。"
        )
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(
            f"模型权重文件不存在: {args.checkpoint}\n"
            f"请检查路径是否正确，或使用 --checkpoint 指定正确的权重文件路径。\n"
            f"可以从以下链接下载预训练权重：\n"
            f"https://github.com/NVlabs/SegFormer#pretrained-models"
        )
    
    # 初始化 SegFormer 模型
    print(f"Loading SegFormer model...")
    print(f"  Config: {args.config}")
    print(f"  Checkpoint: {args.checkpoint}")
    model = init_segmentor(args.config, args.checkpoint, device=args.device)
    print("SegFormer model loaded successfully!")
    
    # 加载 PKL 文件
    print(f"Loading infos from {args.train_pkl_path}...")
    pkl_data = pickle.load(open(args.train_pkl_path, "rb"))
    raw_infos = pkl_data["infos"]
    
    # 兼容两种 PKL 结构：
    # 1. dict[scene_name] -> list[frame] (temporal PKL)
    # 2. list[frame] (12Hz frame-list PKL)
    items_data = []
    if isinstance(raw_infos, dict):
        # 新格式：dict[scene_name] -> list[frame]
        for scene_name, frames in raw_infos.items():
            for frame in frames:
                # 注入 scene_name，解决后续查找问题
                frame['scene_name'] = scene_name
                items_data.append(frame)
    elif isinstance(raw_infos, list):
        # 旧格式：list[frame]（12Hz frame-list）
        items_data = raw_infos
        # 如果 frame 中没有 scene_name，尝试从其他字段推断或设为 None
        for frame in items_data:
            if 'scene_name' not in frame:
                frame['scene_name'] = frame.get('scene_token', None)
    else:
        raise ValueError(f"Unsupported infos type: {type(raw_infos)}")
    
    print(f"Total frames loaded: {len(items_data)}")
    
    # 确定要处理的索引列表
    if args.index_list is None:
        print(f"未指定 index_list，将处理全部 {len(items_data)} 帧数据...")
        index_list = range(len(items_data))
    else:
        index_list = args.index_list
    
    # 创建日志记录器（可选）
    import logging
    if not os.path.exists(args.log_dir):
        os.makedirs(args.log_dir, exist_ok=True)
    log_filepath = os.path.join(args.log_dir, "extract_sky_masks.log")
    logger = logging.getLogger("SkyMaskExtractor")
    logger.setLevel(logging.INFO)
    file_handler = logging.FileHandler(log_filepath, mode='w')
    file_handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.info("=== Sky Mask Extraction Started ===")
    logger.info(f"Command Args: {args}")
    logger.info(f"Total frames to process: {len(index_list)}")
    
    # 处理每个 frame
    success_count = 0
    error_count = 0
    
    for index in tqdm(index_list, desc="Processing frames", unit="frame", dynamic_ncols=True):
        try:
            item = items_data[index]
            sample_token = item["token"]
            
            # 检查是否已存在（如果启用 ignore_existing）
            if args.ignore_existing:
                sky_mask_dir = os.path.join(args.render_path, sample_token, "sky_mask_dir")
                all_exist = True
                for cam in cams:
                    sky_mask_path = os.path.join(sky_mask_dir, f"{cam}.png")
                    if not os.path.exists(sky_mask_path):
                        all_exist = False
                        break
                if all_exist:
                    tqdm.write(f"Skipping token {sample_token} (all sky masks exist)")
                    continue
            
            # 提取 sky mask
            extract_sky_mask_for_token(
                item_data=item,
                base_path=args.render_path,
                data_root=args.data_root,
                model=model,
                logger=logger,
            )
            success_count += 1
            
        except Exception as e:
            error_count += 1
            err_msg = f"Error processing index {index}: {e}"
            tqdm.write(err_msg)
            logger.error(err_msg, exc_info=True)
            continue
    
    logger.info("=== Sky Mask Extraction Finished ===")
    logger.info(f"Success: {success_count}, Errors: {error_count}")
    print(f"\nProcessing complete! Success: {success_count}, Errors: {error_count}")
    print(f"Log saved to: {log_filepath}")

"""
使用示例：
# 从项目根目录运行（推荐）
python video_gen/gs_render/gaussian_model/extract_masks.py \
    --data_root data/nuscenes \
    --train_pkl_path data/nuscenes_mini_infos_temporal_train_scene_v2.pkl \
    --render_path data/results/video/render_maps_2Hz_mini/train \
    --segformer_path third_party/SegFormer \
    --checkpoint video_gen/ckpt/segformer/segformer.b5.1024x1024.city.160k.pth \
    --device cuda:0
"""
