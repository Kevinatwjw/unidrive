import logging
import os
import pickle
from typing import Dict, List, Tuple
import numpy as np
import torch
from PIL import Image
from pyquaternion import Quaternion
from torch.utils.data import Dataset
from torchvision import transforms
from .builder import VIDEOGEN_DATASET

@VIDEOGEN_DATASET.register_module()
class GuassianDataset(Dataset):
    def __init__(
        self,
        data_root,              # nuScenes 原始数据根目录 (./data/nuscenes)
        info_pkl,               # 包含相机位姿的 pkl 文件路径
        render_output_path,     # 上一步渲染生成的 semantic/depth 根目录
        render_output_path_gt=None,
        render_output_path_gen=None,
        gen_ratio=0.0,
        gen_ratio_schedule=None,
        split='train',
        resize=(512, 800),      # 目标分辨率 (H, W)
        max_depth=51.2,         # 深度归一化上限
        cams=None,
        return_len=1,           # 时序长度 T
        offset=0,               # 时序偏移（对齐未来帧）
        sample_stride=1,        # 时间步长（控制时间稀疏采样）
        times=1,                # 每个 scene 的重复采样次数
        random_sample=True,     # 训练时随机采样
        max_retry=10,           # 数据缺失时最大重试次数
    ):
        super().__init__()
        self.logger = logging.getLogger(self.__class__.__name__)
        self.data_root = data_root
        self.render_root = render_output_path
        self.render_root_gt = render_output_path_gt or render_output_path
        self.render_root_gen = render_output_path_gen
        self.gen_ratio = gen_ratio
        self.gen_ratio_schedule = gen_ratio_schedule or {}
        self.epoch = 0
        self.split = split
        self.resize = resize
        self.max_depth = max_depth
        self.return_len = return_len
        self.offset = offset
        self.sample_stride = sample_stride
        self.times = times
        self.random_sample = random_sample
        self.max_retry = max_retry
        
        if cams is None:
            self.cams = [
                "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", 
                "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT"
            ]
        else:
            self.cams = cams

        # 加载并解析 PKL（保留场景级结构）
        self.scene_infos, self.scene_names, self.scene_lens = self._load_infos(
            info_pkl
        )
        
        # 图像预处理
        self.img_transform = transforms.Compose([
            transforms.Resize(resize),
            transforms.ToTensor(), # [0, 1]
            # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) # 视后续需求开启
        ])

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        if not self.render_root_gen:
            return
        if not self.gen_ratio_schedule:
            return
        start_epoch = self.gen_ratio_schedule.get("start_epoch", 0)
        end_epoch = self.gen_ratio_schedule.get("end_epoch", start_epoch)
        start_ratio = self.gen_ratio_schedule.get("start_ratio", 0.0)
        end_ratio = self.gen_ratio_schedule.get("end_ratio", self.gen_ratio)

        if end_epoch <= start_epoch:
            self.gen_ratio = end_ratio if self.epoch >= start_epoch else start_ratio
            return

        if self.epoch <= start_epoch:
            self.gen_ratio = start_ratio
        elif self.epoch >= end_epoch:
            self.gen_ratio = end_ratio
        else:
            progress = (self.epoch - start_epoch) / float(end_epoch - start_epoch)
            self.gen_ratio = start_ratio + progress * (end_ratio - start_ratio)

    @staticmethod
    def _parse_weather(weather) -> int:
        """将 weather 字符串或 ID 转换为整数 ID。"""
        WEATHER2ID = {"sunny": 0, "rainy": 1, "clear": 0, "rain": 1}
        if isinstance(weather, str):
            return WEATHER2ID.get(weather.lower(), 0)
        elif isinstance(weather, (int, np.integer)):
            return int(weather)
        return 0  # 默认 sunny
    
    @staticmethod
    def _parse_daytime(daytime) -> int:
        """将 daytime 字符串或 ID 转换为整数 ID。"""
        DAYTIME2ID = {"day": 0, "night": 1, "daytime": 0, "nighttime": 1}
        if isinstance(daytime, str):
            return DAYTIME2ID.get(daytime.lower(), 0)
        elif isinstance(daytime, (int, np.integer)):
            return int(daytime)
        return 0  # 默认 day

    def _load_infos(
        self, pkl_path: str
    ) -> Tuple[Dict[str, List[dict]], List[str], List[int]]:
        """保留场景级结构，便于时序采样。"""
        self.logger.info("Loading infos from %s...", pkl_path)
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)
        raw_infos = data["infos"]

        scene_infos: Dict[str, List[dict]] = {}
        scene_names: List[str] = []
        scene_lens: List[int] = []
        total_frames = 0
        for scene_name, frames in raw_infos.items():
            frames.sort(key=lambda x: x['timestamp']) # 按时间戳排序
            for frame in frames:
                frame["scene_name"] = scene_name
            scene_infos[scene_name] = frames
            scene_names.append(scene_name)
            scene_lens.append(len(frames))
            total_frames += len(frames)
        self.logger.info(
            "Loaded %s frames across %s scenes for %s split.",
            total_frames,
            len(scene_names),
            self.split,
        )
        return scene_infos, scene_names, scene_lens

    def process_depth(self, depth_map: np.ndarray) -> torch.Tensor:
        """
        处理深度图：归一化到 [0, 1]
        depth_map: numpy array [H, W] or [6, H, W]
        """
        depth_tensor = torch.from_numpy(depth_map).float()
        # 截断并归一化
        depth_norm = torch.clamp(depth_tensor, 0, self.max_depth) / self.max_depth
        return depth_norm

    def __len__(self) -> int:
        return len(self.scene_names) * self.times

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        scene_name, frame_indices = self._sample_sequence_indices(idx)
        frame_infos = [self.scene_infos[scene_name][i] for i in frame_indices]

        for _ in range(self.max_retry):
            try:
                frames = [self._load_single_frame(info) for info in frame_infos]
                return self._stack_sequence(frames, scene_name, frame_indices)
            except FileNotFoundError as e:
                self.logger.warning("Missing data: %s. Resampling...", e)
                scene_name, frame_indices = self._sample_sequence_indices(
                    np.random.randint(len(self))
                )
                frame_infos = [self.scene_infos[scene_name][i] for i in frame_indices]
            except Exception as e:
                self.logger.warning("Corrupt data: %s. Resampling...", e)
                scene_name, frame_indices = self._sample_sequence_indices(
                    np.random.randint(len(self))
                )
                frame_infos = [self.scene_infos[scene_name][i] for i in frame_indices]

        raise RuntimeError("Max retries exceeded when loading sequence.")

    def _sample_sequence_indices(self, idx: int) -> Tuple[str, List[int]]:
        """从同一场景中采样连续 T 帧。"""
        scene_idx = idx % len(self.scene_names)
        scene_name = self.scene_names[scene_idx]
        scene_len = self.scene_lens[scene_idx]

        if self.return_len <= 0:
            raise ValueError("return_len must be > 0.")
        if self.sample_stride <= 0:
            raise ValueError("sample_stride must be > 0.")

        effective_span = (self.return_len - 1) * self.sample_stride + 1 + self.offset
        if scene_len < effective_span:
            raise ValueError(
                f"Scene {scene_name} length {scene_len} < required {effective_span}."
            )

        if self.split == "train" and self.random_sample:
            start = np.random.randint(0, scene_len - effective_span + 1)
        else:
            max_start = scene_len - effective_span
            start = int((idx // len(self.scene_names)) % max(1, max_start + 1))

        indices = [
            start + self.offset + i * self.sample_stride for i in range(self.return_len)
        ]
        return scene_name, indices

    def _load_single_frame(self, info: dict) -> Dict[str, torch.Tensor]:
        """加载单帧数据（不带时间维度）。"""
        token = info["token"]

        # =========================================================
        # 1. 加载 Condition Data (Rendered .npz)
        # =========================================================
        # 你的路径结构是: render_root/token/semantic.npz
        base_dir = self._select_render_root(token)
        
        sem_path = os.path.join(base_dir, 'semantic.npz')
        depth_path = os.path.join(base_dir, 'depth_data.npz')
        
        # 数据已经是 (6, H, W) 格式，直接读取即可
        sem_data = np.load(sem_path)["arr_0"]     # int8
        depth_data = np.load(depth_path)["arr_0"]  # float32

        # ===== 条件图尺寸检查：必须与 self.resize 一致 =====
        target_h, target_w = self.resize
        sem_h, sem_w = sem_data.shape[-2], sem_data.shape[-1]
        dep_h, dep_w = depth_data.shape[-2], depth_data.shape[-1]

        if (sem_h, sem_w) != (target_h, target_w) or (dep_h, dep_w) != (target_h, target_w):
            raise FileNotFoundError(
                f"Condition size mismatch for token={token}. "
                f"semantic={sem_data.shape[-2:]} depth={depth_data.shape[-2:]} "
                f"expected={(target_h, target_w)}. "
                f"Please re-render conditions at target resolution or use resize option."
            )
        # 转换 Semantic: int8 -> LongTensor (用于 One-Hot/Embedding)
        semantic_tensor = torch.from_numpy(sem_data).long()  # [6, H, W]
        
        # 转换 Depth: 归一化并增加通道维度
        depth_tensor = self.process_depth(depth_data)
        depth_tensor = depth_tensor.unsqueeze(1)  # [6, 1, H, W]

        # =========================================================
        # 1.5. 加载 Sky Mask（如果存在）
        # =========================================================
        # sky_mask 保存在: render_root/token/sky_mask_dir/CAM_NAME.png
        # 格式：0/255 灰度图，需要归一化到 0/1，并 resize 到目标尺寸
        sky_mask_dir = os.path.join(base_dir, "sky_mask_dir")
        sky_masks = []
        has_sky_mask = os.path.exists(sky_mask_dir)
        
        if has_sky_mask:
            for cam_name in self.cams:
                sky_mask_path = os.path.join(sky_mask_dir, f"{cam_name}.png")
                if not os.path.exists(sky_mask_path):
                    raise FileNotFoundError(
                        f"Sky mask file not found: {sky_mask_path} for token {token}, camera {cam_name}. "
                        f"Please run extract_masks.py to generate sky masks."
                    )
                # 加载 PNG 图像（0/255 格式）
                sky_mask_img = Image.open(sky_mask_path).convert('L')  # 转为灰度图
                # Resize 到目标尺寸
                sky_mask_img = sky_mask_img.resize((target_w, target_h), Image.NEAREST)
                # 转换为 numpy array 并归一化到 [0, 1]
                sky_mask_array = np.array(sky_mask_img, dtype=np.float32) / 255.0  # [H, W] 0.0-1.0
                sky_mask_tensor = torch.from_numpy(sky_mask_array)  # [H, W]
                sky_masks.append(sky_mask_tensor)
            # 堆叠所有相机的 sky_mask: [6, H, W]
            sky_mask_tensor = torch.stack(sky_masks)
        else:
            # 如果 sky_mask_dir 不存在，设置为 None（训练时会回退到基于深度的方法）
            sky_mask_tensor = None

        # =========================================================
        # 2. 加载 GT RGB Images & Camera Params
        # =========================================================
        gt_images = []
        intrinsics = []
        # [修改 1] 定义明确的矩阵列表
        sensor2ego_mats = [] # 对应 PKL 中的 sensor2ego (c2e)
        ego2sensor_mats = [] # 对应 PKL 中的 sensor2ego 的逆 (w2c/ego2cam)
        target_h, target_w = self.resize
        
        for cam_name in self.cams:
            cam_info = info["cams"][cam_name]
            
            # --- A. Load Image ---
            # 处理相对路径: pkl 里是 './data/nuscenes/samples/...'
            # 我们需要把它拼接到 self.data_root
            rel_path = cam_info["data_path"]
            
            # 移除开头的 ./data/nuscenes 或 data/nuscenes
            # 统一去掉开头的 "./"
            if rel_path.startswith("./"):
                rel_path = rel_path[2:]

            # 如果 rel_path 里包含 "samples/..."，就从 "samples" 开始截断
            if "samples/" in rel_path:
                rel_path = rel_path.split("samples/")[0] and rel_path.split("samples/")[-1]
                rel_path = os.path.join("samples", rel_path)

            # 防止 rel_path 是绝对路径导致 join 失效
            rel_path = rel_path.lstrip("/")

            img_path = os.path.join(self.data_root, rel_path)
            
            try:
                img = Image.open(img_path).convert('RGB')
                orig_w, orig_h = img.size
                scale_x = target_w / orig_w
                scale_y = target_h / orig_h
                img_tensor = self.img_transform(img)  # [3, H, W], value 0-1
                gt_images.append(img_tensor)
            except Exception as e:
                raise FileNotFoundError(f"Failed to load image: {img_path}, err={e}")

            # --- B. Load Intrinsic (K) ---
            K = cam_info["cam_intrinsic"].copy()
            K[0, :] *= scale_x 
            K[1, :] *= scale_y 
            intrinsics.append(K)
            
            # --- C. Load Extrinsic (E) ---
            # 1.Sensor -> Ego 变换矩阵
            # 从 pkl 中直接读取 rotation (list) 和 translation (list)
            sensor2ego_r = Quaternion(cam_info["sensor2ego_rotation"])
            sensor2ego_t = np.array(cam_info["sensor2ego_translation"])
            
            # 2. 构建 sensor2ego_rt (4x4)
            # 物理含义: 相机坐标系 -> Ego坐标系
            sensor2ego_rt = np.eye(4)
            sensor2ego_rt[:3, :3] = sensor2ego_r.rotation_matrix
            sensor2ego_rt[:3, 3] = sensor2ego_t
            # 3. 构建 ego2sensor_rt (4x4)
            # 物理含义: Ego坐标系 -> 相机坐标系 (即 View Matrix)
            ego2sensor_rt = np.linalg.inv(sensor2ego_rt)

            # 4. 存入列表
            sensor2ego_mats.append(sensor2ego_rt)
            ego2sensor_mats.append(ego2sensor_rt)
            
        # =========================================================
        # 3. 加载 Ego -> Global 矩阵 (用于全局地图聚合)
        # =========================================================
        # nuScenes info 中通常包含 'ego2global_translation' 和 'ego2global_rotation'
        ego2global_t = np.array(info["ego2global_translation"])
        ego2global_r = Quaternion(info["ego2global_rotation"])
        
        ego2global_mat = np.eye(4)
        ego2global_mat[:3, :3] = ego2global_r.rotation_matrix
        ego2global_mat[:3, 3] = ego2global_t
        
        ego2global_tensor = torch.from_numpy(ego2global_mat).float()  # [4, 4]

        # 堆叠数据
        imgs_tensor = torch.stack(gt_images)
        K_tensor = torch.from_numpy(np.stack(intrinsics)).float()
        
        # 转换为 Tensor
        sensor2ego_tensor = torch.from_numpy(np.stack(sensor2ego_mats)).float()  # [6, 4, 4]
        ego2sensor_tensor = torch.from_numpy(np.stack(ego2sensor_mats)).float()  # [6, 4, 4]

        # =========================================================
        # 可选：Weather / Daytime 条件（如果 pkl 中提供）
        # =========================================================
        # 默认值：sunny=0, day=0
        # 如果 info 中有 weather/daytime 字段，则使用；否则默认
        weather_id = self._parse_weather(info.get("weather", "sunny"))
        daytime_id = self._parse_daytime(info.get("daytime", "day"))
        
        result = {
            "token": token,
            "scene_name": info["scene_name"],
            "semantic": semantic_tensor,  # [6, H, W]
            "depth": depth_tensor,        # [6, 1, H, W]
            "gt_image": imgs_tensor,      # [6, 3, H, W]
            "intrinsics": K_tensor,       # [6, 3, 3]
            "c2e": sensor2ego_tensor,     # 对应表中 Camera-to-Ego
            "e2c": ego2sensor_tensor,     # Ego -> Camera（view matrix for ego-frame points）
            "ego2global": ego2global_tensor,  # [4, 4] Ego -> Global(World)
            "weather": torch.tensor(weather_id, dtype=torch.long),  # scalar
            "daytime": torch.tensor(daytime_id, dtype=torch.long),  # scalar
        }
        
        # 如果 sky_mask 存在，添加到返回字典中
        if sky_mask_tensor is not None:
            result["sky_mask"] = sky_mask_tensor  # [6, H, W] 0.0-1.0，1.0=sky
        
        return result

    def _select_render_root(self, token: str) -> str:
        if not self.render_root_gen:
            return os.path.join(self.render_root_gt, token)

        gt_dir = os.path.join(self.render_root_gt, token)
        gen_dir = os.path.join(self.render_root_gen, token)

        def _has_condition_files(root_dir: str) -> bool:
            return (
                os.path.exists(os.path.join(root_dir, "semantic.npz"))
                and os.path.exists(os.path.join(root_dir, "depth_data.npz"))
            )

        use_gen = np.random.rand() < self.gen_ratio
        if use_gen and _has_condition_files(gen_dir):
            return gen_dir
        if _has_condition_files(gt_dir):
            return gt_dir
        if _has_condition_files(gen_dir):
            return gen_dir
        return gt_dir

    def _stack_sequence(
        self,
        frames: List[Dict[str, torch.Tensor]],
        scene_name: str,
        frame_indices: List[int],
    ) -> Dict[str, torch.Tensor]:
        """将 T 帧堆叠为时序输入。"""
        tokens = [frame["token"] for frame in frames]
        stacked = {
            "token": tokens,
            "scene_name": scene_name,
            "frame_indices": torch.tensor(frame_indices, dtype=torch.long),
            "semantic": torch.stack([f["semantic"] for f in frames], dim=0),
            "depth": torch.stack([f["depth"] for f in frames], dim=0),
            "gt_image": torch.stack([f["gt_image"] for f in frames], dim=0),
            "intrinsics": torch.stack([f["intrinsics"] for f in frames], dim=0),
            "c2e": torch.stack([f["c2e"] for f in frames], dim=0),
            "e2c": torch.stack([f["e2c"] for f in frames], dim=0),
            "ego2global": torch.stack([f["ego2global"] for f in frames], dim=0),
            # Weather / Daytime 条件：[T]
            "weather": torch.stack([f["weather"] for f in frames], dim=0),
            "daytime": torch.stack([f["daytime"] for f in frames], dim=0),
        }
        
        # 堆叠 sky_mask（如果存在）
        # 检查第一帧是否有 sky_mask，如果有则堆叠所有帧
        if "sky_mask" in frames[0]:
            stacked["sky_mask"] = torch.stack([f["sky_mask"] for f in frames], dim=0)  # [T, 6, H, W]
        
        return stacked

    def get_sequence(
        self,
        scene_name: str,
        start_idx: int,
        num_frames: int,
    ) -> Dict[str, torch.Tensor]:
        """Fetch a fixed, contiguous sequence for monitoring/visualization."""
        if scene_name not in self.scene_infos:
            raise ValueError(f"Unknown scene name: {scene_name}")
        if num_frames <= 0:
            raise ValueError("num_frames must be > 0.")
        scene_frames = self.scene_infos[scene_name]
        end_idx = start_idx + num_frames
        if start_idx < 0 or end_idx > len(scene_frames):
            raise ValueError(
                f"Scene {scene_name} length {len(scene_frames)} "
                f"is smaller than requested range [{start_idx}, {end_idx})."
            )
        frame_infos = [scene_frames[i] for i in range(start_idx, end_idx)]
        frames = [self._load_single_frame(info) for info in frame_infos]
        return self._stack_sequence(
            frames,
            scene_name,
            list(range(start_idx, end_idx)),
        )


"""
dataset = GuassianDataset(
    data_root="data/nuscenes",
    info_pkl="data/infos_temporal.pkl",
    render_output_path="data/rendered_conditions",
    split="train",
    return_len=4,       # T=4
    offset=0,           # 可选
    sample_stride=1,    # 连续帧
    times=5,            # 每个场景采样次数
)
"""
