# 梯度裁剪的最大范数，防止梯度爆炸
grad_max_norm = 35
# 日志打印频率（每10个iter打印一次）
print_freq = 10
# 最大训练轮数
max_epochs = 200
# 预热迭代次数
warmup_iters = 200
# 时序序列长度（每次读取 10 帧数据）
return_len_ = 10

# 是否使用多步学习率衰减策略
multisteplr = False
# 学习率调度器配置
multisteplr_config = dict(
    decay_t=[87 * 500], decay_rate=0.1, warmup_t=warmup_iters, warmup_lr_init=1e-6, t_in_epochs=False
)

# 优化器配置
optimizer = dict(
    optimizer=dict(
        type="AdamW", # 使用 AdamW 优化器
        lr=1e-3,      # 初始学习率 0.001
        weight_decay=0.01, # 权重衰减，防止过拟合
    ),
)

# NuScenes 数据集根目录
data_path = "data"

# ==========================
# 训练集数据配置
# ==========================
train_dataset_config = dict(
    type="nuScenesSceneDatasetLidar", # 对应 dataset.py 中的类名
    data_path=data_path,
    return_len=return_len_,       # 返回序列长度: 10
    offset=0,                     # 偏移量
    # nusc_dataroot=None,  #'data/nuscenes',
    nusc_dataroot='data/nuscenes/',
    nusc_version='v1.0-mini',         # <--- 这里指定版本！
    # imageset="data/nuscenes_infos_train_temporal_v3_scene.pkl", # 训练集元数据索引文件（需要修改）
    imageset="data/nuscenes_mini_infos_temporal_train_scene.pkl",
)

# ==========================
# 验证集数据配置
# ==========================
val_dataset_config = dict(
    type="nuScenesSceneDatasetLidar",
    data_path=data_path,
    return_len=return_len_,
    offset=0,
    # nusc_dataroot=None,  #'data/nuscenes',
    nusc_dataroot='data/nuscenes/',
    nusc_version='v1.0-mini',         # <--- 这里指定版本！
    # imageset="data/nuscenes_infos_val_temporal_v3_scene.pkl",
    imageset="data/nuscenes_mini_infos_temporal_val_scene.pkl",
)

# 数据集包装器配置 (Wrapper)
# "tpvformer_dataset_nuscenes_step2_wobev" 可能是一个特定的 wrapper 类
# "wobev" 通常指 "WithOut BEV" (不带BEV) 或 "With Occupancy BEV"
# 在 save_bev_layout.py 中，虽然配置写着 wobev，但 Dataset 类本身生成了 BEV
train_wrapper_config = dict(
    type="tpvformer_dataset_nuscenes_step2",
    phase="train",
)

val_wrapper_config = dict(
    type="tpvformer_dataset_nuscenes_step2",
    phase="val",
)

# ==========================
# DataLoader 配置
# ==========================
train_loader = dict(
    batch_size=8,
    shuffle=False,
    num_workers=16,
    pin_memory=True,
)

val_loader = dict(
    batch_size=8,
    shuffle=False,
    num_workers=16,
    pin_memory=True,
)

# ==========================
# 损失函数配置 (Loss)
# ==========================
# 这里定义了 VAE 训练所需的多种损失
loss = dict(
    type="MultiLoss",
    loss_cfgs=[
        dict(
            type="ReconLoss", # 重建损失 (预测值与 GT 的差异)
            weight=1.0,
            ignore_label=-100,
            use_weight=False,
            cls_weight=None,
            input_dict={"logits": "logits", "labels": "inputs"},
        ),
         # Lovasz Softmax Loss (优化 IoU)
        dict(type="LovaszLoss", weight=1.0, input_dict={"logits": "logits", "labels": "inputs"}),
         # KL 散度损失 (约束 Latent 分布接近高斯)
        dict(type="KL_Loss", weight=1.0),
         # 如果是 VQ-VAE 则需要 Embedding Loss
        # dict(
        #     type='VQVAEEmbedLoss',
        #     weight=1.0),
    ],
)

# 损失输入映射
loss_input_convertion = dict(
    logits="logits",
    kl_loss="kl_loss"
    # embed_loss='embed_loss'
)

# 预训练模型加载路径
load_from = ""

# ==========================
# 模型结构配置 (Model Architecture)
# ==========================
# 这是一个时序 VAE 模型 (VAE + Time)
_dim_ = 16          # 基础维度
expansion = 8       # 扩展倍数
# base_channel = 64
base_channel = 4    # 基础通道数
n_e_ = 512          # VQ 字典大小 (如果用 VQ 的话)
ch_multi_rate = 16  # 通道倍率
num_res = 2         # 残差块数量

model = dict(
    type="VAERes2D_DwT", # 模型类型: 2D 残差编码器 + 带时间维度的解码器
    # 编码器配置 (2D Encoder)
    # 将 3D/BEV 数据压缩到 Latent Space
    encoder_cfg=dict(
        type="Encoder2D_new2",
        ch=base_channel * ch_multi_rate,
        out_ch=base_channel * 2,  # useless
        ch_mult=(1, 2, 4),
        num_res_blocks=num_res,
        attn_resolutions=(50,),
        dropout=0.0,
        resamp_with_conv=True,
        in_channels=_dim_ * expansion,
        resolution=200,
        z_channels=base_channel,
        double_z=True,
    ),
    # 解码器配置 (3D Decoder with Time)
    # 将 Latent Space 还原回 3D 空间
    decoder_cfg=dict(
        type="Decoder3D_withT",
        z_channels=base_channel,
        ch_mult=(4, 2, 1),
        n_hiddens=base_channel * ch_multi_rate,
        n_res_layers=num_res,
        upsample=(1, 4, 4),
    ),
    num_classes=18,         # 类别数 (18类: 8静态+10动态)
    expansion=expansion,
    # vqvae_cfg=dict(
    #     type='VectorQuantizer',
    #     n_e = n_e_,
    #     e_dim = 256,
    #     beta = 1.,
    #     z_channels = base_channel,
    #     use_voxel=True)
)

# 形状定义 (用于多尺度训练或验证)
shapes = [[200, 200], [100, 100], [50, 50], [25, 25]]
# 标签映射配置
unique_label = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
label_mapping = "./config/label_mapping/nuscenes-occ.yaml"
