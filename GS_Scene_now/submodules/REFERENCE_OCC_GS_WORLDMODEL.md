# Occ-driven World Model + Feed-forward 3DGS Reference Projects

Summary of cloned open-source projects for Occ-to-Geometry, feed-forward NVS, and spatiotemporal modeling.

---

## 1. HyRF - Hybrid Radiance Fields

**Paper**: NeurIPS 2025 | **Repo**: `HyRF/` | https://github.com/wzpscott/hybrid-radiance-fields

**Key**: Grid neural field + sparse explicit Gaussians at surface boundaries. 20x model compression.

**Reusable**: `scene/gaussian_model.py`, `gaussian_renderer/`, `train.py`

---

## 2. QuadricFormer - Superquadrics for Occupancy

**Paper**: arXiv 2506.10977 | **Repo**: `QuadricFormer/` | https://github.com/zuosc19/QuadricFormer

**Key**: Superquadrics instead of ellipsoids for sharp geometry (trucks, buildings).

**Reusable**: `model/`, `loss/`, `utils/`

---

## 3. MuDG - Multi-modal Diffusion + Gaussian Splatting

**Paper**: arXiv 2503.10604 | **Repo**: `MuDG/` | https://github.com/heiheishuang/MuDG

**Key**: Diffusion prior + 3DGS for feed-forward urban NVS without per-scene optimization.

**Reusable**: `lvdm/`, `virtual_render/`, `data_process/`

---

## 4. ALOcc - BEV Cost Volume Flow

**Paper**: ICCV 2025 | **Repo**: `ALOcc/` | https://github.com/cdb342/ALOcc

**Key**: BEV cost volume for occupancy flow, occlusion-aware adaptive lifting.

**Reusable**: `mmdet3d/`, `configs/`, `tools/`

---

## 5. GaussianWorld - Streaming Gaussian World Model

**Paper**: CVPR 2025 | **Repo**: `GaussianWorld/` | https://github.com/zuosc19/GaussianWorld

**Key**: 4D occupancy forecasting, streaming inference, scene evolution (ego/dynamic/completion).

**Reusable**: `model/segmentor/gaussian_segmentor_stream.py`, `model/decoder/gaussian_decoder_stream.py`, `dataset/dataset_wrapper_nusc_occ_stream.py`

---

## Task-to-Project Mapping

| Need | Project | Path |
|------|---------|------|
| Occ to high-freq geometry | HyRF | scene/, gaussian_renderer/ |
| Sharp geometry | QuadricFormer | model/, loss/ |
| Feed-forward NVS + texture | MuDG | lvdm/, virtual_render/ |
| Occupancy flow | ALOcc | mmdet3d/ |
| Streaming temporal | GaussianWorld | model/segmentor/, model/decoder/ |

---

*Updated: 2025-02-28*
