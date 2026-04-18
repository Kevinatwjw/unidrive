# 颜色短期跳出偏黑状态的方案

## 一、训练日志观察

### 现象

- **color_floor**：`clamp(0.1 - gs_rgb, 0).mean()`，越高表示 per-Gaussian RGB 越偏黑
- **偏黑 batch 特征**：color_floor > 0.04 时，raw_l1、raw_ssim 通常偏低


| Batch | raw_l1 | raw_ssim | color_floor | 说明   |
| ----- | ------ | -------- | ----------- | ---- |
| 180   | 0.0745 | 0.4754   | 0.0547      | 明显偏黑 |
| 200   | 0.1670 | 0.6322   | 0.0563      | 偏黑   |
| 310   | 0.0698 | 0.7294   | 0.0833      | 严重偏黑 |
| 120   | 0.1124 | 0.5982   | 0.0454      | 偏黑   |


### 当前机制

- **color_floor_loss** = `clamp(color_floor_threshold - gs_rgb, 0).mean() * color_floor_weight`
- threshold=0.1，weight=0.3（visual_polish）
- 当 gs_rgb < 0.1 时产生梯度，推动颜色变亮

---

## 二、方案总览


| 方案                              | 成本  | 预期效果 | 说明                       |
| ------------------------------- | --- | ---- | ------------------------ |
| **A. 提高 color_floor_weight**    | 低   | 中    | 直接增强惩罚                   |
| **B. 提高 color_floor_threshold** | 低   | 中    | 0.1→0.15，扩大惩罚范围          |
| **C. 亮度目标 loss**                | 中   | 高    | 约束 mean(gs_rgb) ≥ target |
| **D. 自适应 color_floor burst**    | 中   | 高    | 检测到偏黑时临时加大 weight        |
| **E. ColorHead 输出偏置**           | 低   | 中    | logits 加小正偏置，避免饱和到 0     |


---

## 三、方案 A：提高 color_floor_weight

在 visual_polish 或偏黑阶段，将 `color_floor_weight` 从 0.3 提到 0.5~1.0。

**实现**：修改 PhaseConfig 或添加 `--color_floor_weight` 覆盖。

---

## 四、方案 B：提高 color_floor_threshold

将 `color_floor_threshold` 从 0.1 提到 0.15 或 0.2，使更多暗色被惩罚。

**实现**：`LossConfig.color_floor_threshold = 0.15`

---

## 五、方案 C：亮度目标 loss（推荐）

```python
# 约束整体亮度不低于 target
target_brightness = 0.25  # 希望 mean(gs_rgb) 至少 0.25
brightness = gs_rgb.mean()
loss_brightness = F.relu(target_brightness - brightness)
loss_rgb += color_brightness_weight * loss_brightness
```

**优点**：直接约束整体亮度，梯度明确。
**实现**：在 criterion 中增加 `color_brightness_weight`、`color_brightness_target`。

---

## 六、方案 D：自适应 color_floor burst

当连续 N 个 batch 的 color_floor > 0.04 时，临时将 `color_floor_weight` 提升到 1.0~~2.0，持续 200~~500 步后恢复。

**实现**：在 train_step 或 criterion 中维护滑动窗口，动态调整 weight。

---

## 七、方案 E：ColorHead 输出偏置

在 `logits = gate*mlp_out + rgb_prior` 后加小正偏置：

```python
logits = logits + 0.3  # sigmoid(0.3)≈0.57，避免整体过暗
```

**注意**：会改变已训练模型行为，需重新训练或仅在新实验中使用。

---

## 八、推荐组合

1. **快速尝试**：方案 A + B，提高 weight 和 threshold
2. **更稳**：方案 C，增加亮度目标 loss
3. **自适应**：方案 D，检测偏黑时自动加强惩罚

