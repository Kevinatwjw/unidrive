"""推理与可视化脚本。

用于模型推理和结果可视化。
"""

import argparse
import logging
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from datasets import VoxelDataset
from models import GeoRefiner

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    Returns:
        解析后的参数命名空间。
    """
    parser = argparse.ArgumentParser(description="推理与可视化")

    # 数据相关
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="数据路径",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="批次大小",
    )

    # 模型相关
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="模型检查点路径",
    )

    # 输出相关
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./outputs",
        help="输出目录",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="是否可视化结果",
    )

    # 设备相关
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="推理设备",
    )

    return parser.parse_args()


def inference(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    output_dir: Path,
    visualize: bool = False,
) -> None:
    """执行推理。

    Args:
        model: 模型。
        dataloader: 数据加载器。
        device: 推理设备。
        output_dir: 输出目录。
        visualize: 是否可视化结果。
    """
    model.eval()
    output_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            # 将数据移到设备
            voxel_features = batch["features"].to(device)
            voxel_coords = batch["coords"].to(device)
            bev_map = batch["bev_map"].to(device)

            # 前向传播（bev_map 必需）
            pred_dict = model(voxel_features, voxel_coords, bev_map)

            # 保存结果
            output_path = output_dir / f"result_{batch_idx}.pt"
            torch.save(
                {
                    "coords": voxel_coords.cpu(),
                    "predictions": {k: v.cpu() for k, v in pred_dict.items()},
                },
                output_path,
            )

            logger.info(f"批次 {batch_idx} 结果已保存: {output_path}")

            # 可视化（如果启用）
            if visualize:
                visualize_results(pred_dict, voxel_coords, batch_idx, output_dir)


def visualize_results(
    pred_dict: dict[str, torch.Tensor],
    coords: torch.Tensor,
    batch_idx: int,
    output_dir: Path,
) -> None:
    """可视化推理结果。

    Args:
        pred_dict: 预测结果字典。
        coords: 体素坐标。
        batch_idx: 批次索引。
        output_dir: 输出目录。
    """
    # TODO: 实现可视化逻辑
    # 可以使用 matplotlib、open3d 等库进行可视化
    logger.info(f"可视化批次 {batch_idx} 的结果（待实现）")


def main() -> None:
    """主推理函数。"""
    args = parse_args()

    # 设置设备
    device = torch.device(args.device)
    logger.info(f"使用设备: {device}")

    # 创建数据集和数据加载器
    dataset = VoxelDataset(args.data_path)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,  # 推理时通常不需要多进程
    )

    # 创建模型
    model = GeoRefiner().to(device)

    # 加载检查点
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    logger.info(f"已加载检查点: {args.checkpoint}")

    # 执行推理
    output_dir = Path(args.output_dir)
    inference(model, dataloader, device, output_dir, args.visualize)

    logger.info("推理完成！")


if __name__ == "__main__":
    main()
