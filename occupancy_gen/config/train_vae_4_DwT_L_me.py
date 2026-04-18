# ============================================================================
# 训练基础参数配置（VAE变分自编码器模型）
# ============================================================================

# 梯度裁剪的最大范数，防止梯度爆炸（VAE相比AutoEncoder更严格）
grad_max_norm = 10

# 每10个迭代步骤打印一次训练信息（损失、精度等）
print_freq = 10

# 总训练轮数（VAE训练通常需要更多轮数）
max_epochs = 300

# 学习率预热的迭代步数（前1000步线性提高学习率）
warmup_iters = 1000

# 时间序列返回长度：每个样本包含5个连续时间帧的数据用于时空建模
return_len_ = 5

# ============================================================================
# 学习率调度器配置（多步衰减）
# ============================================================================

# 启用多步衰减学习率策略
multisteplr = True

# 多步衰减详细配置
# - decay_t: 在指定的12个时间点衰减学习率，间隔为10000步
# - decay_rate: 每次衰减为0.8倍（保留80%的学习率）
# - warmup_t: 预热步数为1000
# - warmup_lr_init: 预热开始的初始学习率为1e-6
# - t_in_epochs: False表示按迭代步数计数，不按训练轮数计数
multisteplr_config = dict(
    decay_t=[1000, 10000, 20000, 30000, 40000, 50000, 60000, 70000, 80000, 90000, 100000, 110000],
    decay_rate=0.8,
    warmup_t=warmup_iters,
    warmup_lr_init=1e-6,
    t_in_epochs=False,
)


# ============================================================================
# 优化器配置
# ============================================================================

optimizer = dict(
    optimizer=dict(
        type="AdamW",  # 使用AdamW优化器（带权重衰减的Adam）
        lr=1e-3,  # 初始学习率为0.001
        weight_decay=0.1,  # L2正则化系数为0.1，比AE更大（VAE需要更强的正则化）
    ),
)

# ============================================================================
# 数据路径配置
# ============================================================================

# 【可修改项】NuScenes数据集的根目录路径
# 如果数据存储在其他位置，修改此处：
# data_path = "data/nuscenes/"  # 相对路径示例
# data_path = "/mnt/data/nuscenes/"  # 绝对路径示例
# data_path = "/path/to/your/dataset/"  # 自定义路径
data_path = "data/nuscenes/"


# ============================================================================
# 训练数据集配置
# ============================================================================

train_dataset_config = dict(
    type="nuScenesSceneDatasetLidar_ori",  # 数据集类型：NuScenes场景激光雷达数据集
    data_path=data_path,  # 数据集路径（来自上面的data_path变量）
    return_len=return_len_,  # 返回5帧连续数据用于时空建模
    offset=0,  # 数据偏移量（通常保持为0）
    nusc_dataroot="data/nuscenes",  # 【可修改项】NuScenes数据库根目录
    # 如需修改，改为：nusc_dataroot="/path/to/nuscenes" 或其他路径
    #imageset="data/nuscenes_infos_train_temporal_v3_scene.pkl",  # 【可修改项】训练集元数据文件
    imageset="data/nuscenes_mmdet3d-12Hz/nuscenes_mini_infos_temporal_train_scene.pkl",  # 【可修改项】不同数据版本可使用其他pkl文件
    # 不同的数据版本可使用其他pkl文件，如：
    # imageset="data/nuscenes_infos_train_temporal_v3.pkl"
    # imageset="data/nuscenes_infos_train.pkl"
)

# ============================================================================
# 验证数据集配置
# ============================================================================

val_dataset_config = dict(
    type="nuScenesSceneDatasetLidar_ori",  # 数据集类型：同训练集
    data_path=data_path,
    return_len=return_len_,
    offset=0,
    nusc_dataroot="data/nuscenes",  # 【可修改项】同训练集路径
    # imageset="data/nuscenes_infos_val_temporal_v3_scene.pkl",  # 【可修改项】验证集元数据文件
    imageset="data/nuscenes_mmdet3d-12Hz/nuscenes_mini_infos_temporal_val_scene.pkl",  # 【可修改项】
    # 对应的训练集版本改变时，此处也要相应调整
)

# ============================================================================
# 数据集包装器配置（数据预处理管道）
# ============================================================================

train_wrapper_config = dict(
    type="tpvformer_dataset_nuscenes",  # 使用TPVFormer格式的NuScenes数据包装器
    phase="train",  # 训练阶段（启用数据增强）
)

val_wrapper_config = dict(
    type="tpvformer_dataset_nuscenes",  # 验证阶段数据包装器
    phase="val",  # 验证阶段（不进行数据增强）
)

# ============================================================================
# 数据加载器配置
# ============================================================================

train_loader = dict(
    batch_size=1,  # 每个批次包含1个样本（受显存限制，VAE模型较大）
    shuffle=True,  # 训练时打乱数据顺序
    num_workers=3,  # 用3个进程并行加载数据（少于AE配置）
)

val_loader = dict(
    batch_size=1,  # 验证时批次大小为1
    shuffle=False,  # 验证时不打乱顺序（便于结果复现）
    num_workers=3,  # 并行加载数据
)


# ============================================================================
# 损失函数配置
# ============================================================================

loss = dict(
    type="MultiLoss",  # 使用多个损失函数的组合
    loss_cfgs=[
        # 主要损失：重构损失（交叉熵）
        dict(
            type="ReconLoss",  # 重构损失：衡量解码后的占有栅格与真实标签的差异
            weight=10.0,  # 损失权重为10.0（在总损失中占比最大）
            ignore_label=-100,  # 忽略标签值为-100的样本（无效/未标注的区域）
            use_weight=False,  # 是否使用类别权重平衡（某些类别可能样本不均衡）
            cls_weight=None,  # 类别权重（None表示不使用）
            input_dict={"logits": "logits", "labels": "inputs"},  # 输入映射
        ),
        # 辅助损失1：Lovasz损失
        dict(
            type="ReconLoss",
            weight=10.0,
            ignore_label=-100,
            use_weight=False,
            cls_weight=None,
            input_dict={"logits": "logits", "labels": "inputs"},
        ),
        dict(type="LovaszLoss", weight=1.0, input_dict={"logits": "logits", "labels": "inputs"}),
        dict(type="KL_Loss", weight=1.0),
        # dict(
        #     type='VQVAEEmbedLoss',
        #     weight=1.0),
    ],
)

# 损失函数输入转换映射
loss_input_convertion = dict(
    logits="logits",  # 模型输出的logits（原始得分）
    kl_loss="kl_loss"  # KL损失的输入字段
    # embed_loss='embed_loss'  # 可选：嵌入损失（注释状态）
)


# ============================================================================
# 模型加载配置
# ============================================================================

# 【可修改项】预训练权重文件路径
load_from = ""


# ============================================================================
# 模型结构参数和配置
# ============================================================================

# 【模型容量参数】
_dim_ = 16  # 编码器输出的特征维度
expansion = 8  # 特征膨胀系数（用于调整模型容量）
base_channel = 4  # 基础通道数（所有层的通道数都基于此）
# base_channel = 64  # 更大的模型容量版本（已注释）

# 【VQ-VAE相关参数（当前未启用）】
n_e_ = 512  # 码本大小（VQ-VAE中离散代码的数量）
ch_multi_rate = 16  # 通道乘法率（用于编码器）

# 【残差块数量】
num_res = 2  # 编码器和解码器中的残差块数量

# 【模型定义】
model = dict(
    type="VAERes2D_DwT",  # 模型类型：2D残差VAE，带DwT（Discrete Wavelet Transform）
    
    # 编码器配置：将占有栅格编码为潜在向量
    encoder_cfg=dict(
        type="Encoder2D_new2",  # 编码器类型
        ch=base_channel * ch_multi_rate,  # 编码器基础通道数（4*16=64）
        out_ch=base_channel * 2,  # 输出通道数（8，实际未使用）
        ch_mult=(1, 2, 4),  # 【可修改项】各层通道倍增系数
        # 如需减少模型参数：改为 ch_mult=(1, 2) 或 ch_mult=(1,)
        # 如需增加模型容量：改为 ch_mult=(1, 2, 4, 8)
        num_res_blocks=num_res,  # 每层的残差块数量
        attn_resolutions=(50,),  # 在哪些分辨率使用注意力机制
        dropout=0.0,  # 【可修改项】dropout率，增加可改为0.1或0.2防止过拟合
        resamp_with_conv=True,  # 使用卷积进行上下采样
        in_channels=_dim_ * expansion,  # 输入通道数（16*8=128）
        resolution=200,  # 【可修改项】输入分辨率（BEV占有栅格尺寸）
        # 如使用不同分辨率：改为 resolution=100 或 resolution=256
        z_channels=base_channel,  # 潜在向量通道数
        double_z=True,  # 是否使用两倍通道数（用于μ和σ）
    ),
    
    # 解码器配置：从潜在向量重构占有栅格
    decoder_cfg=dict(
        type="Decoder3D_withT",  # 解码器类型：3D解码器，带时间维度
        z_channels=base_channel,  # 潜在向量通道数
        ch_mult=(4, 2, 1),  # 【可修改项】各层通道倍增系数（编码器的逆序）
        n_hiddens=base_channel * ch_multi_rate,  # 隐层通道数
        n_res_layers=num_res,  # 残差块数量
        upsample=(1, 4, 4),  # 【可修改项】上采样倍数（时间、高度、宽度）
        # 调整上采样可改为：upsample=(2, 4, 4) 或 upsample=(1, 2, 2)
    ),
    
    num_classes=18,  # 语义分割的类别数
    expansion=expansion,  # 特征膨胀系数
    
    # VQ-VAE配置（当前被注释，可启用用于离散化）
    # vqvae_cfg=dict(
    #     type='VectorQuantizer',
    #     n_e = n_e_,  # 码本大小
    #     e_dim = 256,  # 码本向量维度
    #     beta = 1.,  # 损失权重
    #     z_channels = base_channel,
    #     use_voxel=True)
)

# ============================================================================
# 占有栅格配置
# ============================================================================

# 【可修改项】不同分辨率层级的占有栅格大小（BEV视图）
# shapes = [[200, 200], [100, 100], [50, 50], [25, 25]]
#   - 第一层：200×200分辨率（最粗粒度，覆盖整个场景）
#   - 第二层：100×100分辨率（四倍下采样）
#   - 第三层：50×50分辨率（十倍下采样）
#   - 第四层：25×25分辨率（最细粒度，八倍下采样）
shapes = [[200, 200], [100, 100], [50, 50], [25, 25]]

# ============================================================================
# 标签映射配置
# ============================================================================

# NuScenes数据集中的有效类别ID列表（0-16共17个类别，加上背景类共18个）
# 类别包括：
#  0: car, 1: truck, 2: bus, 3: pedestrian, 4: motorcycle, 5: bicycle,
#  6: traffic_cone, 7: barrier, 8: driveable_surface, 9: other_flat,
#  10: sidewalk, 11: terrain, 12: manmade, 13: vegetation,
#  14-16: unlabeled_0, unlabeled_1, unlabeled_2
unique_label = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]

# 【可修改项】标签映射文件路径（YAML格式）
# 该文件定义了如何将原始NuScenes标签映射到统一的ID
# 修改示例：
# label_mapping = "./config/label_mapping/nuscenes-occ.yaml"  # 默认
# label_mapping = "./config/label_mapping/custom-mapping.yaml"  # 自定义映射
# label_mapping = "/mnt/labels/nuscenes-mapping.yaml"  # 绝对路径
label_mapping = "occupancy_gen/config/label_mapping/nuscenes-occ.yaml"
