# InternImage for MIMIC-CXR Multi-Label Classification

Fine-tuned [InternImage](https://github.com/OpenGVLab/InternImage) for multi-label chest X-ray classification on the [MIMIC-CXR](https://physionet.org/content/mimic-cxr/2.0.0/) dataset.

## Highlights

- **77.53% Mean AUC** across 14 pathology classes
- Fine-tuned from ImageNet-1K pretrained InternImage-B weights
- Multi-label classification with Binary Cross-Entropy loss

## Results

### Overall Performance

| Backbone | Pretrain | Resolution | Mean AUC | Loss | #Params |
|:--------:|:--------:|:----------:|:--------:|:----:|:-------:|
| InternImage-B | IN-1K 224 | 224x224 | **77.53%** | 0.2404 | 97M |

### Per-Class AUC Scores

| Pathology | AUC | Positive Samples | Negative Samples |
|-----------|:---:|:----------------:|:----------------:|
| Pleural Effusion | **90.63%** | 335 | 1,136 |
| Support Devices | **90.60%** | 367 | 1,104 |
| Edema | **90.01%** | 168 | 1,303 |
| No Finding | **87.03%** | 557 | 914 |
| Atelectasis | 82.98% | 280 | 1,191 |
| Pneumothorax | 81.13% | 55 | 1,416 |
| Cardiomegaly | 80.73% | 260 | 1,211 |
| Consolidation | 78.92% | 60 | 1,411 |
| Lung Opacity | 73.24% | 287 | 1,184 |
| Enlarged Cardiomediastinum | 70.88% | 44 | 1,427 |
| Pneumonia | 70.73% | 97 | 1,374 |
| Pleural Other | 70.46% | 12 | 1,459 |
| Lung Lesion | 70.10% | 54 | 1,417 |
| Fracture | 48.03% | 16 | 1,455 |

### Training Progression

| Epoch | Mean AUC | Loss |
|:-----:|:--------:|:----:|
| 0 | 62.45% | 0.548 |
| 5 | 72.97% | 0.269 |
| 10 | 75.91% | 0.251 |
| 15 | 77.00% | 0.244 |
| 20 | **77.53%** | 0.240 |

## Model Architecture

- **Backbone**: InternImage-B
- **Core Operator**: DCNv3 (Deformable Convolution v3)
- **Depths**: [4, 4, 21, 4]
- **Channels**: 112
- **Groups**: [7, 14, 28, 56]

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Input Size | 224 x 224 |
| Batch Size | 32 per GPU |
| Optimizer | AdamW |
| Base Learning Rate | 3e-5 |
| Weight Decay | 0.05 |
| LR Scheduler | Cosine |
| Warmup Epochs | 5 |
| Total Epochs | 200 (best at 20) |
| Loss Function | Binary Cross-Entropy |
| Mixed Precision | FP16 (O1) |

## Dataset

- **Dataset**: [MIMIC-CXR v2.0.0](https://physionet.org/content/mimic-cxr/2.0.0/)
- **Task**: Multi-label classification (14 pathologies)
- **Validation Images**: 2,942

## Requirements

```bash
pip install -r requirements.txt
```

Key dependencies:
- PyTorch >= 1.10
- timm
- scikit-learn
- DCNv3 operators (see `ops_dcnv3/`)

## Usage

### Training

```bash
torchrun --nproc_per_node=2 main.py \
    --cfg configs/internimage_b_mimic_224_pretrained.yaml \
    --batch-size 32 \
    --output output/mimic_internimage_b_pretrained \
    --pretrained pretrained/internimage_b_1k_224.pth
```

### Resume Training

```bash
torchrun --nproc_per_node=2 main.py \
    --cfg configs/internimage_b_mimic_224_pretrained.yaml \
    --batch-size 32 \
    --output output/mimic_internimage_b_pretrained \
    --resume output/mimic_internimage_b_pretrained/internimage_b_mimic_224_pretrained/ckpt_epoch_best.pth
```

## Pretrained Weights

Download InternImage-B pretrained on ImageNet-1K:
- [internimage_b_1k_224.pth](https://huggingface.co/OpenGVLab/InternImage/resolve/main/internimage_b_1k_224.pth)

Place in `pretrained/` directory.

## Key Findings

1. **Strong performers (>80% AUC)**: Pleural Effusion, Support Devices, Edema, No Finding, Atelectasis, Pneumothorax, Cardiomegaly

2. **Moderate performers (70-80% AUC)**: Consolidation, Lung Opacity, Enlarged Cardiomediastinum, Pneumonia, Pleural Other, Lung Lesion

3. **Poor performer**: Fracture (48.03%) - limited by only 16 positive samples in validation

4. **Transfer learning benefit**: AUC improved 15+ percentage points from epoch 0 to best checkpoint

## Acknowledgements

- [InternImage](https://github.com/OpenGVLab/InternImage) by OpenGVLab
- [MIMIC-CXR](https://physionet.org/content/mimic-cxr/2.0.0/) by MIT-LCP

## Citation

```bibtex
@inproceedings{wang2023internimage,
  title={Internimage: Exploring large-scale vision foundation models with deformable convolutions},
  author={Wang, Wenhai and Dai, Jifeng and Chen, Zhe and Huang, Zhenhang and Li, Zhiqi and Zhu, Xizhou and Hu, Xiaowei and Lu, Tong and Lu, Lewei and Li, Hongsheng and others},
  booktitle={Proceedings of the IEEE/CVF conference on computer vision and pattern recognition},
  pages={14408--14419},
  year={2023}
}

@article{johnson2019mimic,
  title={MIMIC-CXR, a de-identified publicly available database of chest radiographs with free-text reports},
  author={Johnson, Alistair EW and others},
  journal={Scientific data},
  volume={6},
  number={1},
  pages={317},
  year={2019}
}
```
