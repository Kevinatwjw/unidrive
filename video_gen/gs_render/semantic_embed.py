# semantic_embed.py
import os
import torch
from transformers import CLIPModel, CLIPTokenizer,CLIPProcessor
from map.semantic_config import SemanticConfig

def main():
    model_name = "./ckpt/semantic_enc/clip-vit-base-patch32"  # text dim = 512 (CLIPModel投影后)
    out_path = "ckpt/semantic_enc/class_text_embed.pt"

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = CLIPTokenizer.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name).to(device).eval()

    # 类名列表（按 id 顺序）
    label_names = [SemanticConfig.LABEL_NAMES[i] for i in range(SemanticConfig.NUM_CLASSES)]

    # 你原来的 prompt
    prompts = [f"a photo of a {name} in a driving scene" for name in label_names]

    inputs = tokenizer(prompts, padding=True, return_tensors="pt").to(device)

    with torch.no_grad():
        text_feat = model.get_text_features(**inputs)  # [C, 512]
        text_feat = torch.nn.functional.normalize(text_feat, dim=-1)  # 归一化更稳

    # 保存到 CPU，避免加载时设备问题
    torch.save(text_feat.cpu().float(), out_path)
    print(f"Saved {out_path}, shape={tuple(text_feat.shape)}")

if __name__ == "__main__":
    main()
