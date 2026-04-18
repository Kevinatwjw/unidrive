"""
离线生成 Weather/Daytime CLIP 文本嵌入表。

运行方式：
    python condition_embed.py

输出：
    ckpt/semantic_enc/weather_text_embed.pt  [2, 512]
    ckpt/semantic_enc/daytime_text_embed.pt  [2, 512]

设计说明：
    - 与语义 CLIP 方案同构：离线表 + 在线投影查表
    - 每个类别使用多 prompt ensemble，提升鲁棒性
    - 在线输入只需 0/1 索引，查表得到 CLIP 特征
"""
import os
import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPTokenizer

# 天气/昼夜 ID 映射
WEATHER2ID = {"sunny": 0, "rainy": 1}
DAYTIME2ID = {"day": 0, "night": 1}

# 反向映射（用于 dataset 字符串转换）
ID2WEATHER = {v: k for k, v in WEATHER2ID.items()}
ID2DAYTIME = {v: k for k, v in DAYTIME2ID.items()}


def encode_prompt_ensemble(
    model: CLIPModel,
    tokenizer: CLIPTokenizer,
    prompts: list[str],
    device: str,
) -> torch.Tensor:
    """
    将多个 prompt 编码为 CLIP 文本向量，然后取平均。
    
    Args:
        model: CLIP 模型
        tokenizer: CLIP tokenizer
        prompts: 多个描述同一类别的 prompt
        device: 设备
        
    Returns:
        normalized embedding [512]
    """
    inputs = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
    with torch.no_grad():
        feat = model.get_text_features(**inputs)  # [K, 512]
        feat = F.normalize(feat, dim=-1)
        feat = feat.mean(dim=0)  # [512]
        feat = F.normalize(feat, dim=-1)
    return feat


def main():
    """生成并保存 weather/daytime CLIP 嵌入表。"""
    model_name = "ckpt/semantic_enc/clip-vit-base-patch32"
    out_dir = "ckpt/semantic_enc"
    os.makedirs(out_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading CLIP model from {model_name}...")
    tokenizer = CLIPTokenizer.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name).to(device).eval()

    # 天气 prompts（多个描述同一类别，ensemble 更鲁棒）
    weather_prompts = {
        "sunny": [
            "a sunny driving scene",
            "a clear sunny day on an urban road",
            "driving under clear blue sky",
            "bright sunlight on the road",
        ],
        "rainy": [
            "a rainy urban road",
            "wet road after rain in a driving scene",
            "driving in rain with wet reflective road",
            "rainy weather with puddles on the street",
        ],
    }

    # 昼夜 prompts
    daytime_prompts = {
        "day": [
            "daytime driving scene",
            "driving in the daytime",
            "a bright day on the road",
            "daylight urban street view",
        ],
        "night": [
            "nighttime driving scene",
            "driving at night with street lights",
            "a dark night on an urban road",
            "night driving with headlights",
        ],
    }

    # 生成天气嵌入表 [2, 512]
    weather_table = torch.zeros(2, 512, dtype=torch.float32)
    for name, idx in WEATHER2ID.items():
        weather_table[idx] = encode_prompt_ensemble(
            model, tokenizer, weather_prompts[name], device
        ).cpu()
        print(f"  Weather '{name}' (id={idx}): encoded from {len(weather_prompts[name])} prompts")

    # 生成昼夜嵌入表 [2, 512]
    daytime_table = torch.zeros(2, 512, dtype=torch.float32)
    for name, idx in DAYTIME2ID.items():
        daytime_table[idx] = encode_prompt_ensemble(
            model, tokenizer, daytime_prompts[name], device
        ).cpu()
        print(f"  Daytime '{name}' (id={idx}): encoded from {len(daytime_prompts[name])} prompts")

    # 保存
    weather_path = os.path.join(out_dir, "weather_text_embed.pt")
    daytime_path = os.path.join(out_dir, "daytime_text_embed.pt")
    torch.save(weather_table, weather_path)
    torch.save(daytime_table, daytime_path)
    
    print(f"\nSaved:")
    print(f"  {weather_path}: shape={weather_table.shape}")
    print(f"  {daytime_path}: shape={daytime_table.shape}")


if __name__ == "__main__":
    main()
