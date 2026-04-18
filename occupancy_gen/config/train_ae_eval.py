# ============================================================================
# 训练基础参数配置
# ============================================================================

# 梯度裁剪的最大范数，防止梯度爆炸
grad_max_norm = 35

# 每10个迭代步骤打印一次训练信息（损失、精度等）
print_freq = 10

# 总训练轮数
max_epochs = 200

# 学习率预热的迭代步数（前1000步线性提高学习率）
warmup_iters = 1000

# 时间序列返回长度：每个样本包含5个连续时间帧的数据
return_len_ = 5

# ============================================================================
# 学习率调度器配置
# ============================================================================

# 是否使用多步衰减学习率策略
multisteplr = False

# 多步衰减配置（当multisteplr=True时生效）
# - decay_t: 在第87*500=43500步衰减学习率
# - decay_rate: 衰减率为0.1（学习率乘以0.1）
# - warmup_t: 预热步数
# - warmup_lr_init: 预热开始的初始学习率
# - t_in_epochs: False表示按迭代步数计数，不按轮数计数
multisteplr_config = dict(
    decay_t=[87 * 500], decay_rate=0.1, warmup_t=warmup_iters, warmup_lr_init=1e-6, t_in_epochs=False
)

# ============================================================================
# 优化器配置
# ============================================================================

optimizer = dict(
    optimizer=dict(
        type="AdamW",  # 使用AdamW优化器（带权重衰减的Adam）
        lr=1e-3,  # 初始学习率为0.001
        weight_decay=0.01,  # L2正则化系数，防止过拟合
    ),
)

# ============================================================================
# 数据路径配置
# ============================================================================

# NuScenes数据集的根目录路径
data_path = "data/nuscenes/"

# ============================================================================
# 训练数据集配置
# ============================================================================

train_dataset_config = dict(
    type="nuScenesSceneDatasetLidar_ori",  # 数据集类型：NuScenes场景激光雷达数据集
    data_path=data_path,  # 数据集路径
    return_len=return_len_,  # 返回5帧连续数据
    offset=0,  # 数据偏移量
    nusc_dataroot="data/nuscenes",  # NuScenes数据库根目录
    imageset="data/nuscenes_infos_train_temporal_v3_scene.pkl",  # 训练集元数据文件
    # imageset="data/nuscenes_mini_infos_temporal_train_scene.pkl",  # 训练集元数据文件
)

# ============================================================================
# 验证数据集配置
# ============================================================================

val_dataset_config = dict(
    type="nuScenesSceneDatasetLidar_ori",  # 数据集类型：同训练集
    data_path=data_path,
    return_len=return_len_,
    offset=0,
    nusc_dataroot="data/nuscenes",
    imageset="data/nuscenes_infos_val_temporal_v3_scene.pkl",  # 验证集元数据文件
    # imageset="data/nuscenes_mini_infos_temporal_val_scene.pkl",  # 验证集元数据文件
    
)
# ============================================================================
# 数据集包装器配置（数据预处理管道）
# ============================================================================

train_wrapper_config = dict(
    type="tpvformer_dataset_nuscenes",  # 使用TPVFormer格式的NuScenes数据包装器
    phase="train",  # 训练阶段（不同阶段可能有不同的数据增强）
)

val_wrapper_config = dict(
    type="tpvformer_dataset_nuscenes",  # 验证阶段数据包装器
    phase="val",  # 验证阶段（通常不做数据增强）
)
# ============================================================================
# 数据加载器配置
# ============================================================================

train_loader = dict(
    batch_size=1,  # 每个批次包含1个样本（受显存限制）
    shuffle=True,  # 训练时打乱数据顺序
    num_workers=5,  # 用5个进程并行加载数据
)

val_loader = dict(
    batch_size=1,  # 验证时批次大小为1
    shuffle=False,  # 验证时不打乱顺序（便于结果复现）
    num_workers=5,  # 并行加载数据
)


# ============================================================================
# 损失函数配置
# ============================================================================

loss = dict(
    type="MultiLoss",  # 使用多个损失函数的组合
    loss_cfgs=[
        # 主要损失：重构损失（交叉熵）
        dict(
            type="ReconLoss",  # 重构损失类型
            weight=10.0,  # 损失权重为10.0（在总损失中占比最大）
            ignore_label=-100,  # 忽略标签值为-100的样本（无效标签）
            use_weight=False,  # 是否使用类别权重平衡
            cls_weight=None,  # 类别权重（None表示不使用）
            input_dict={"logits": "logits", "labels": "inputs"},  # 输入映射：logits和标签来自模型输出
        ),
        # 辅助损失：Lovasz损失（分割任务的凸松弛损失）
        dict(
            type="ReconLoss",
            weight=10.0,
            ignore_label=-100,
            use_weight=False,
            cls_weight=None,
            input_dict={"logits": "logits", "labels": "inputs"},
        ),
        dict(type="LovaszLoss", weight=1.0, input_dict={"logits": "logits", "labels": "inputs"}),
    ],
)

# 损失函数输入转换映射
loss_input_convertion = dict(
    logits="logits",  # 模型输出的logits（原始得分）
    # kl_loss ='kl_loss'  # 可选：KL散度损失（如果启用变分自编码器）
    # embed_loss='embed_loss'  # 可选：嵌入损失
)


# ============================================================================
# 模型加载配置
# ============================================================================

# 预训练权重文件路径（为空表示从头训练）
load_from = ""


# ============================================================================
# 模型结构参数
# ============================================================================

# 特征膨胀系数（用于调整模型容量）
expansion = 4

# 语义分割的类别数：0-17共18个类别
num_classes = 18

# 以下为模型定义（当前被注释，可根据需要激活）
# model = dict(
#     num_classes=18,
#     expansion=expansion)

# ============================================================================
# 占有栅格配置
# ============================================================================

# 不同分辨率层级的占有栅格大小
# shapes = [[200, 200], [100, 100], [50, 50], [25, 25]]
#   - 第一层：200×200分辨率（最粗粒度）
#   - 第二层：100×100分辨率
#   - 第三层：50×50分辨率
#   - 第四层：25×25分辨率（最细粒度）
shapes = [[200, 200], [100, 100], [50, 50], [25, 25]]

# ============================================================================
# 标签映射配置
# ============================================================================

# NuScenes数据集中的有效类别ID列表（0-16共17个类别，加上背景类共18个）
# 类别包括：car, truck, bus, pedestrian, motorcycle, bicycle, 
#          traffic_cone, barrier, driveable_surface, other_flat, 
#          sidewalk, terrain, manmade, vegetation, unlabeled_0, unlabeled_1, unlabeled_2
unique_label = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]

# 标签映射文件路径（将原始NuScenes标签映射到统一的标签ID）
label_mapping = "./config/label_mapping/nuscenes-occ.yaml"
