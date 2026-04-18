import argparse
import io
import os
import pickle
import random

import numpy as np
import torch
from einops import rearrange
from nuscenes.nuscenes import NuScenes
from PIL import Image
from pytorch_lightning import seed_everything
from sample_utils import (
    do_sample_occ,          # [核心] 执行采样循环的函数
    init_embedder_options,  # 初始化嵌入向量（如 FPS embedding）
    init_model,             # 加载模型架构和权重
    init_sampling,          # 初始化采样器 (EulerEDM)
    perform_save_locally,   # 保存视频结果
    set_lowvram_mode,       # 显存优化
)
from torchvision import transforms

# 模型版本配置：指定了配置文件 (.yaml) 和 预训练权重 (.safetensors) 的路径
VERSION2SPECS = {
    "vwm": {
        "config": "configs/example/nusc_mv.yaml",
        "ckpt": "ckpt/Video/video_pretrained.safetensors",
    }
}

# 数据集路径配置
DATASET2SOURCES = {
    "NUSCENES_OCC": {
        "data_root": "./data/nuscenes/",
    },
}

# 6 个相机的名称列表
cam_names = [
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_FRONT_LEFT",
]

# 初始化 NuScenes SDK，用于查询位姿 (Pose) 等元数据
data_root = "./data/nuscenes/"
#需要修使用数据集的版本
version = "v1.0-mini"
nusc = NuScenes(version=version, dataroot=data_root, verbose=True)

# 加载预处理好的 pickle 文件
# 这些文件包含了视频帧的索引、路径映射等，避免每次都遍历整个数据集文件夹
with open("./data/annos/video_pickle_data.pkl", "rb") as f:
    anno_data = pickle.load(f)
    occ_anno_file = anno_data["occ_samples"]
    anno_file = anno_data["anno_file"]
    occ_samples = anno_data["anno_file_occ"]    # Occupancy 样本索引
    nusc_all_cam_data = anno_data["nusc_all_cam_data"]
    nusc_all_cam_path_data = anno_data["nusc_all_cam_path_data"]

# -----------------------------------------------------------------------------
# 参数解析函数
# -----------------------------------------------------------------------------
def parse_args(**parser_kwargs):
    parser = argparse.ArgumentParser(**parser_kwargs)
    parser.add_argument("--dataset", type=str, default="NUSCENES_OCC", help="dataset name")
    parser.add_argument(
        "--occ_data_root",
        type=str,
        default="None",
    )

    parser.add_argument("--annos", type=str, default="video_pickle_file.pkl", help="number of frames for each round")
    parser.add_argument("--n_frames", type=int, default=8, help="number of frames for each round")
    parser.add_argument("--n_rounds", type=int, default=1, help="number of sampling rounds")
    parser.add_argument(
        "--action",
        type=str,
        default="free",  # "trajectory",
        help="action mode for control, such as trajectory, cmd, steer, goal",
    )
    parser.add_argument("--height", type=int, default=256, help="target height of the generated video")
    parser.add_argument("--width", type=int, default=512, help="target width of the generated video")
    parser.add_argument(
        "--rand_gen", default=False, action="store_false", help="whether to generate samples randomly or sequentially"
    )

    parser.add_argument("--low_vram", action="store_true", help="whether to save memory or not")
    parser.add_argument("--version", type=str, default="vwm", help="model version")
    parser.add_argument("--save", type=str, default="None", help="directory to save samples")
    parser.add_argument("--n_conds", type=int, default=1, help="number of initial condition frames for the first round")
    parser.add_argument("--seed", type=int, default=23, help="random seed for seed_everything")
    # 引导尺度 (CFG Scale): 控制条件对生成的强弱影响
    # scale 越大，生成的视频越符合 Condition，但多样性降低
    parser.add_argument("--cfg_scale", type=float, default=2.5, help="scale of the classifier-free guidance")
    parser.add_argument("--cond_aug", type=float, default=0.0, help="strength of the noise augmentation")
    # 采样步数：步数越多画质越好，但速度越慢。通常 50 步足够。
    parser.add_argument("--n_steps", type=int, default=50, help="number of sampling steps")

    return parser


# -----------------------------------------------------------------------------
# 获取位姿数据的辅助函数
# -----------------------------------------------------------------------------
def get_pose(frame_path="samples/CAM_FRONT/n008-2018-08-01-15-16-36-0400__CAM_FRONT__1533151523912404.jpg"):
    """
    根据图片路径，从 NuScenes SDK 中查询车辆位姿 (Ego Pose) 和 传感器校准参数。
    用于后续的几何变换（Warping）。
    """
    index = nusc_all_cam_path_data.index(frame_path)
    ego_pose_token = nusc_all_cam_data[index]["ego_pose_token"]
    calibrated_sensor_token = nusc_all_cam_data[index]["calibrated_sensor_token"]
    ego_pose = nusc.get("ego_pose", ego_pose_token)
    calibrated_sensor = nusc.get("calibrated_sensor", calibrated_sensor_token)
    return {"ego_pose": ego_pose, "calibrated_sensor": calibrated_sensor}

# -----------------------------------------------------------------------------
# 数据加载核心函数：获取一个样本序列
# -----------------------------------------------------------------------------
def get_sample(
    selected_index=0,
    dataset_name="NUSCENES",
    num_frames=20,
    action_mode="free",
    depth_path=["depth_cor", "depth_data"],
    semantic_path=["semantic_color", "semantic"],
    occ_samples=None,
    n_rounds=None,
    occ_data_root=None,
):
    """
    功能：构建一个样本的时间序列数据。
    它会收集：
    1. 真实图像路径 (image_path) - 用于对比或作为起始帧
    2. 渲染的语义图路径 (occ_semantic_paths) - [关键条件]
    3. 渲染的深度图路径 (occ_depth_paths) - [关键条件]
    4. 位姿信息 (pose_list)
    """
    dataset_dict = DATASET2SOURCES[dataset_name]
    action_dict = None
    occ_semantic_path_list = None
    occ_depth_path_list = None

    if dataset_name == "IMG":
        image_list = os.listdir(dataset_dict["data_root"])
        total_length = len(image_list)
        while selected_index >= total_length:
            selected_index -= total_length
        image_file = image_list[selected_index]

        path_list = [os.path.join(dataset_dict["data_root"], image_file)] * num_frames
    else:
        all_samples = anno_file
        total_length = len(all_samples)

        while selected_index >= total_length:
            selected_index -= total_length
        sample_dict = all_samples[selected_index]

        pose_list = list()
        path_list = list()
        occ_semantic_path_list = list()
        occ_depth_path_list = list()

        if dataset_name == "NUSCENES_OCC":
            # 循环获取所需帧数的数据
            for index in range(num_frames * n_rounds):
                ring_pose_path = []
                ring_image_path = []
                ring_occ_semantic_paths = []
                ring_occ_depth_paths = []
                for i in range(len(cam_names)):
                    image_path = os.path.join(
                        dataset_dict["data_root"], sample_dict["frames"][cam_names[i]][index]
                    )  ## modify
                    # 2. [重要] 获取之前渲染脚本生成的 .npz 文件路径
                    # 这里的 occ_data_root 就是你运行 inference_video.py 时传入的参数
                    # ------------------------------更改路径适配----------------------------------------
                    # 获取 pkl 中的原始 token 路径 (可能是 "SampleToken" 也可能是 "SampleToken/LidarToken")
                    raw_token_path = occ_samples[sample_dict["frames"][cam_names[i]][index]]
                    
                    # 【核心修改】只取第一层目录 (SampleToken)，丢弃后面可能存在的子目录
                    # 这样就能匹配 render_eval_condition_gt.py 生成的扁平结构了
                    token_folder = raw_token_path.split("/")[0]

                    occ_semantic_paths = os.path.join(
                        occ_data_root,
                        token_folder, # 使用处理后的 token_folder
                        semantic_path[1] + ".npz",
                    )
                    occ_depth_paths = os.path.join(
                        occ_data_root, 
                        token_folder, # 使用处理后的 token_folder
                        depth_path[1] + ".npz"
                    )
                    # ------------------------------更改路径适配----------------------------------------
                    # occ_semantic_paths = os.path.join(
                    #     occ_data_root,
                    #     occ_samples[sample_dict["frames"][cam_names[i]][index]],
                    #     semantic_path[1] + ".npz",  # 读取 semantic.npz
                    # )
                    # occ_depth_paths = os.path.join(
                    #     occ_data_root, occ_samples[sample_dict["frames"][cam_names[i]][index]], depth_path[1] + ".npz",  # 读取 depth_data.npz
                    # )
                    ring_pose_path.append(get_pose(frame_path=os.path.join(*image_path.split("/")[-3:])))
                    ring_image_path.append(image_path)
                    ring_occ_semantic_paths.append(occ_semantic_paths)
                    ring_occ_depth_paths.append(occ_depth_paths)

                ring_image_path = ring_image_path[-1:] + ring_image_path[:-1]

                pose_list.append(ring_pose_path)
                path_list.append(ring_image_path)
                occ_semantic_path_list.append(ring_occ_semantic_paths)
                occ_depth_path_list.append(ring_occ_depth_paths)

            if action_mode != "free":
                action_dict = dict()
                if action_mode == "traj" or action_mode == "trajectory":
                    action_dict["trajectory"] = torch.tensor(sample_dict["traj"][2:])
                elif action_mode == "cmd" or action_mode == "command":
                    action_dict["command"] = torch.tensor(sample_dict["cmd"])
                elif action_mode == "steer":
                    # scene might be empty
                    if sample_dict["speed"]:
                        action_dict["speed"] = torch.tensor(sample_dict["speed"][1:])
                    # scene might be empty
                    if sample_dict["angle"]:
                        action_dict["angle"] = torch.tensor(sample_dict["angle"][1:]) / 780
                elif action_mode == "goal":
                    # point might be invalid
                    if sample_dict["z"] > 0 and 0 < sample_dict["goal"][0] < 1600 and 0 < sample_dict["goal"][1] < 900:
                        action_dict["goal"] = torch.tensor(
                            [sample_dict["goal"][0] / 1600, sample_dict["goal"][1] / 900]
                        )
                else:
                    raise ValueError(f"Unsupported action mode {action_mode}")

        else:
            raise ValueError(f"Invalid dataset {dataset_name}")
    return path_list, selected_index, total_length, action_dict, occ_semantic_path_list, occ_depth_path_list, pose_list

def load_img(
file_name,             # 文件路径
    target_height=320,     # 目标高度（模型要求的输入尺寸）
    target_width=576,      # 目标宽度
    device="cuda",         # 计算设备（通常是显卡）
    dataset=None,          # 数据集标签（可选）
    flag="image",          # 处理类型：普通图片(image)、语义图(semantic)或深度图(depth)
    current_cam_name=None, # 当前相机索引（用于从 .npz 中提取特定视角数据）
    current_frame_name=None,# 当前帧索引
):
    """
    功能：读取图片/npz文件，裁剪、缩放并转为 Tensor。
    flag 参数决定了读取方式：
    - "image": 读取普通 jpg/png
    - "semantic": 读取 npz 中的语义索引，缩放使用最近邻插值 (NEAREST) 以保持整数类别 ID
    - "depth": 读取 npz 中的深度值，缩放使用最近邻插值
    """
    # 相机名称到 ID 的映射字典，用于在多视角处理时精确定位
    cam_dict = {
        "CAM_FRONT_LEFT": 5,
        "CAM_FRONT": 0,
        "CAM_FRONT_RIGHT": 1,
        "CAM_BACK_RIGHT": 2,
        "CAM_BACK": 3,
        "CAM_BACK_LEFT": 4,
    }

    if file_name is not None:
        with open(file_name, "rb") as file:
            image_data = file.read()
            if flag == "image":
                image = Image.open(io.BytesIO(image_data))
            elif flag == "semantic":
                image = np.load(io.BytesIO(image_data), allow_pickle=True)[f'arr_{current_cam_name}']
                image = Image.fromarray(np.array(image, dtype=np.uint8))
            elif flag == "depth":
                image = np.load(io.BytesIO(image_data), allow_pickle=True)[f'arr_{current_cam_name}']
                image = Image.fromarray(np.array(image, dtype=np.uint8))

        if not image.mode == "RGB":
            image = image.convert("RGB")
    else:
        raise ValueError(f"Invalid image file {file_name}")
    
    ori_w, ori_h = image.size # 获取原始宽度和高度
    # 计算纵横比：width / height
    # 情况 A：原始图片比目标尺寸更“宽”
    if ori_w / ori_h > target_width / target_height:
        # 以原始高度为基准，计算在保持目标比例下的预期宽度
        tmp_w = int(target_width / target_height * ori_h)
        # 数学计算：计算左右两边需要切除的像素，实现“中心裁剪”
        left = (ori_w - tmp_w) // 2
        right = (ori_w + tmp_w) // 2
        image = image.crop((left, 0, right, ori_h)) # 裁剪左右，保留中间

        if flag == "semantic" or flag == "depth":
            # NEAREST 保证像素值永远是整数 ID
            image = image.resize((target_width, target_height), resample=Image.NEAREST)
        else:
            # 普通图片使用 LANCZOS（高质量下采样），画面更平滑
            image = image.resize((target_width, target_height), resample=Image.LANCZOS)

    elif ori_w / ori_h < target_width / target_height:
        tmp_h = int(target_height / target_width * ori_w)
        top = (ori_h - tmp_h) // 2
        bottom = (ori_h + tmp_h) // 2
        image = image.crop((0, top, ori_w, bottom))

        if flag == "semantic" or flag == "depth":
            image = image.resize((target_width, target_height), resample=Image.NEAREST)
        else:
            image = image.resize((target_width, target_height), resample=Image.LANCZOS)

    if not image.mode == "RGB":
        image = image.convert("RGB")

    if flag == "semantic":
        image = torch.from_numpy(np.array(image)).permute(2, 0, 1) # （3, H， W）

    elif flag == "depth":
        image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float()
        
        # 基础缩放：将 0-40 映射到 0-0.8 左右
        image = (image / 100.0) * 2.0
        
        # --- 差异化处理逻辑 ---
        # 索引 0, 1, 2 分别对应 CAM_FRONT, CAM_FRONT_RIGHT, CAM_BACK_RIGHT
        # 索引 3, 4, 5 分别对应 CAM_BACK, CAM_BACK_LEFT, CAM_FRONT_LEFT
        if current_cam_name in [3, 4, 2]:
            # 对后三个相机执行 -1.0 归一化
            image = image - 1.0
            # 此时对于后三个相机，数值范围变为了 [-1.0, -0.2] 左右
        else:
            # 前三个相机保持原样 [0.0, 0.8]
            pass
        
        # 安全截断，防止 Warping 时分母为 0 导致 NaN
        # 注意：如果执行了 -1.0，min 应该设为 -1.0
        image = torch.clamp(image, min=-1.0 if current_cam_name in [3, 4, 2] else 1e-4)
    else:
        image = transforms.Compose([transforms.ToTensor(), transforms.Lambda(lambda x: x * 2.0 - 1.0)])(image)

    return image.to(device)

# -----------------------------------------------------------------------------
# 主程序入口
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    parser = parse_args()
    opt, unknown = parser.parse_known_args()
    set_lowvram_mode(opt.low_vram)
    version_dict = VERSION2SPECS[opt.version]

    model = init_model(version_dict)    # 加载 VideoUNet, VAE, ControlNet 等组件
    unique_keys = set([x.input_key for x in model.conditioner.embedders])
    # 更改起始位置
    sample_index = 1045
    count_index = 10
    while sample_index >= 0:
        seed_everything(opt.seed)

        (
            frame_list,
            sample_index,
            dataset_length,
            action_dict,
            occ_semantic_path_list,
            occ_depth_path_list,
            pose_list,
        ) = get_sample(
            sample_index,
            opt.dataset,
            opt.n_frames,
            opt.action,
            occ_samples=occ_samples,
            n_rounds=opt.n_rounds,
            occ_data_root=opt.occ_data_root,
        )

        if opt.dataset == "NUSCENES_OCC":
            # 新增：定义位移后的位置索引映射到 .npz 原始索引
            # 顺序: [0:FL, 1:F, 2:FR, 3:BR, 4:B, 5:BL] -> 对应 npz 索引: [5, 0, 1, 2, 3, 4]
            idx_map = {0: 5, 1: 0, 2: 1, 3: 2, 4: 3, 5: 4}
            pose_seq = list()
            img_seq = list()
            occ_semantic_seq = list()
            occ_depth_seq = list()

            if isinstance(frame_list[0], list):  ## modify

                for each_path in frame_list:
                    img_seq_mv = []
                    for each_cam_path in each_path:
                        img = load_img(each_cam_path, opt.height, opt.width, dataset=opt.dataset)
                        img_seq_mv.append(img)
                    img_seq_mv_torch = torch.stack(img_seq_mv)
                    img_seq.append(img_seq_mv_torch)
                i = 0

                for each_path in pose_list:
                    pose_mv = []
                    j = 0
                    for each_pos_path in each_path:
                        pose_mv.append(each_pos_path)
                        j += 1
                    pose_mv = pose_mv[-1:] + pose_mv[:-1]
                    pose_seq.append(pose_mv)
                    i += 1
                i = 0

                for each_path in occ_semantic_path_list:
                    img_seq_mv = []
                    j = 0
                    for each_cam_path in each_path:
                        # 打印当前正在处理的视角路径
                        # 正常应显示类似：data/results/video/render_maps/val/xxxx/semantic.npz
                        # print(f"DEBUG [Path Check]: Frame_{i}, Cam_Index_{j}, Path: {each_cam_path}")
                        if each_cam_path == "None":
                            print(f"WARNING !!!: Camera {j} path is NONE. Model will receive ZEROS.")
                            img = torch.zeros(img.shape).cuda().to(torch.float16)
                        else:
                            img = load_img(
                                each_cam_path,
                                opt.height,
                                opt.width,
                                dataset=opt.dataset,
                                flag="semantic",
                                current_cam_name=j,
                                current_frame_name=i,
                            )
                            # 3. 核心数值调试：打印张量的均值和最大值
                            # 如果均值是 -1.0 且最大值也是 -1.0，说明图是空的（归一化后的全黑）
                            img_mean = img.to(torch.float32).mean().item()
                            
                            img_max = img.to(torch.float32).max().item()
                            # print(f"  [+] Tensor OK: Cam_{j}, Shape: {list(img.shape)}, Mean: {img_mean:.4f}, Max: {img_max:.4f}")
                        img_seq_mv.append(img)
                        j += 1

                    img_seq_mv = img_seq_mv[-1:] + img_seq_mv[:-1]
                    img_seq_mv_torch = torch.stack(img_seq_mv)
                    occ_semantic_seq.append(img_seq_mv_torch)
                    # print(f"DEBUG [Sequence Status]: Frame_{i} stacked. Current seq length: {len(occ_semantic_seq)}")
                    i += 1
                i = 0

                for each_path in occ_depth_path_list:
                    img_seq_mv = []
                    j = 0
                    for each_cam_path in each_path:
                        if each_cam_path == "None":
                            img = torch.zeros(img.shape).cuda().to(torch.float16)
                        else:
                            img = load_img(
                                each_cam_path,
                                opt.height,
                                opt.width,
                                dataset=opt.dataset,
                                flag="depth",
                                current_cam_name=j,
                                current_frame_name=i,
                            )
                            # --- 增加以下调试 ---
                            d_min = img.min().item()
                            d_max = img.max().item()
                            d_mean = img.mean().item()
                            # print(f"DEBUG [Depth Check]: Cam_{j}, Min: {d_min:.4f}, Max: {d_max:.4f}, Mean: {d_mean:.4f}")
                    
                        img_seq_mv.append(img)
                        j += 1

                    img_seq_mv = img_seq_mv[-1:] + img_seq_mv[:-1]
                    img_seq_mv_torch = torch.stack(img_seq_mv)
                    occ_depth_seq.append(img_seq_mv_torch)
                    i += 1
            else:
                for each_path in frame_list:
                    img = load_img(each_path, opt.height, opt.width, dataset=opt.dataset)
                    img_seq.append(img)
            img_seq = torch.stack(img_seq)
            images = img_seq.permute(1, 0, 2, 3, 4)
            occ_semantic_seq = torch.stack(occ_semantic_seq)
            occ_semantic_seq = occ_semantic_seq.permute(1, 0, 2, 3, 4)
            occ_depth_seq = torch.stack(occ_depth_seq)
            occ_depth_seq = occ_depth_seq.permute(1, 0, 2, 3, 4)

            value_dict = init_embedder_options(unique_keys)
            cond_img = img_seq[0][None]

            value_dict["cond_frames_without_noise"] = cond_img
            value_dict["cond_frames"] = cond_img + opt.cond_aug * torch.randn_like(cond_img)
            value_dict["cond_aug"] = opt.cond_aug
            value_dict["occ_semantic"] = occ_semantic_seq
            value_dict["occ_depth"] = occ_depth_seq

            if action_dict is not None:
                for key, value in action_dict.items():
                    value_dict[key] = value

        if opt.n_rounds > 1:
            guider = "TrianglePredictionGuider"
        else:
            guider = "VanillaCFG"
        sampler = init_sampling(guider=guider, steps=opt.n_steps, cfg_scale=opt.cfg_scale, num_frames=opt.n_frames)

        if opt.dataset == "NUSCENES_OCC":
            uc_keys = [
                "cond_frames",
                "cond_frames_without_noise",
                "command",
                "trajectory",
                "speed",
                "angle",
                "goal",
                "occ_semantic",
                "occ_depth",
            ]
            out = do_sample_occ(
                images,
                model,
                sampler,
                value_dict,
                num_rounds=opt.n_rounds,
                num_frames=opt.n_frames,
                num_cameras=6,
                force_uc_zero_embeddings=uc_keys,
                initial_cond_indices=[index for index in range(opt.n_conds)],
                pose_seq=pose_seq,
            )
            if isinstance(out, (tuple, list)):
                samples, samples_z, inputs = out
                inputs = rearrange(inputs, "v t c h w -> (v t) c h w")
                virtual_path = os.path.join(opt.save, "virtual")
                real_path = os.path.join(opt.save, "real")
                print("---------------------------------", virtual_path + "//" + str(sample_index))
                # --- [新增步骤]：在保存视频前，先保存每一帧图片用于调试 ---
                # 保存真实的原始图片序列
                perform_save_locally(
                    real_path,
                    inputs,
                    "images",           # 模式设为 images
                    opt.dataset,
                    sample_index,
                    opt.n_frames,
                    opt.n_rounds,
                    save_names=frame_list,
                )
                # 保存 AI 生成的每一帧图片序列 (对应相机名命名)
                # 这将帮助你检查在拼接视频前，图像内容是否已经因为之前的索引错位而损坏
                perform_save_locally(
                    virtual_path,
                    samples,
                    "images",           # 模式设为 images
                    opt.dataset,
                    sample_index,
                    opt.n_frames,
                    opt.n_rounds,
                    save_names=frame_list,
                )
                perform_save_locally(
                    real_path,
                    inputs,
                    "videos",
                    opt.dataset,
                    sample_index,
                    opt.n_frames,
                    opt.n_rounds,
                    save_names=frame_list,
                )
                perform_save_locally(
                    virtual_path,
                    samples,
                    "videos",
                    opt.dataset,
                    sample_index,
                    opt.n_frames,
                    opt.n_rounds,
                    save_names=frame_list,
                )  ## modify  -->n_frames

            else:
                raise TypeError

        if opt.rand_gen:
            sample_index += random.randint(1, dataset_length - 1)
        else:
            sample_index += 1
            if dataset_length <= sample_index + 1:
                sample_index = dataset_length - 1
                count_index = -1

        if count_index == -1:
            break

        count_index = count_index + 1


"""
python inference_video.py \
    --dataset NUSCENES_OCC \
    --occ_data_root ./data/results/video/render_maps_gen_ori/val \
    --save ./data/results/video/output_gen_ori \
    --n_frames 8 \
    --n_rounds 2 \
    --cfg_scale 2.5 \
    --version vwm

python inference_video.py \
    --dataset NUSCENES_OCC \
    --occ_data_root ./data/results/video/render_maps_gen_left_lane_change/val \
    --save ./data/results/video/output_gen_left_lane_change \
    --n_frames 8 \
    --n_rounds 2 \
    --cfg_scale 2.5 \
    --version vwm

python inference_video.py \
    --dataset NUSCENES_OCC \
    --occ_data_root ./data/results/video/render_maps_gt_40_40/train \
    --save ./data/results/video/output \
    --n_frames 8 \
    --n_rounds 2 \
    --cfg_scale 2.5 \
    --version vwm
    
python inference_video.py \
    --dataset NUSCENES_OCC \
    --occ_data_root ./data/results/video/render_maps_gen_50/val \
    --save ./data/results/video/output_gen \
    --n_frames 8 \
    --n_rounds 1 \
    --cfg_scale 2.5 \
    --version vwm
"""