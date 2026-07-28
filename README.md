# DeepFake Detection via Efficient Neural Networks

基于高效神经网络的虚假图像检测 —— 双教师证据知识蒸馏 (EKD)

> 轻量级学生模型通过双教师证据知识蒸馏，在保持高精度的同时实现 6 倍推理加速。

---

## 目录

- [项目概述](#项目概述)
- [模型架构](#模型架构)
- [项目结构](#项目结构)
- [环境准备](#环境准备)
- [数据准备](#数据准备)
- [训练](#训练)
- [关键技术](#关键技术)
- [实验结果](#实验结果)

---

## 项目概述

本项目构建了一个基于 **证据知识蒸馏（Evidence Knowledge Distillation, EKD）** 的轻量级 AI 生成图像（DeepFake）检测系统。核心思路：使用两个大型教师模型（DinoV3 + SwinV2）通过证据深度学习（Evidence Deep Learning, EDL）输出，将知识蒸馏到一个轻量级学生模型中。

**核心创新：**
- **双教师知识蒸馏**：DinoV3 提供全局语义特征，SwinV2 提供局部结构特征，互补协同
- **证据知识蒸馏**：不仅对齐预测概率（一阶矩），还对 **齐不确定性分布**（二阶矩，即 Dirichlet 方差），使学生学会"知道自己不知道什么"
- **不确定性分解**：将预测不确定性分解为认知不确定性（模型知识不足）和数据不确定性（数据固有噪声）
- **7 分量损失函数**：NLL、Evidence、Variance、Uncertainty、Logits、Feature、Calibration

**最终成果：** 学生模型（MobileNet 骨干）在 Macro F1 0.9530 的同时达到 214.5 FPS，是 Dino 教师的 6 倍。

---

## 模型架构

```
                           ┌─────────────────────────┐
                           │     EKD Distillation     │
                           │    (Evidence Matching)   │
                           └───────────┬─────────────┘
                                       │
                   ┌───────────────────┼───────────────────┐
                   │                   │                   │
              ┌────▼─────┐       ┌─────▼────┐       ┌─────▼────┐
              │  DinoV3   │       │  SwinV2  │       │  Student │
              │  Teacher  │       │  Teacher  │       │  (Fusion)│
              │  (ViT)    │       │  (CNN-T)  │       │          │
              └────┬─────┘       └─────┬────┘       └─────┬────┘
                   │                   │                   │
              ┌────▼─────┐       ┌─────▼────┐       ┌─────▼────┐
              │  Global   │       │  Local   │       │  Light-  │
              │  Semantic │       │ Structural│      │  weight  │
              │  Features │       │ Features  │       │  Fusion  │
              └──────────┘       └──────────┘       └──────────┘
```

**教师模型：**
| 模型 | 骨干网络 | 特点 | 输出 |
|------|---------|------|------|
| **DinoTeacher** | DinoV3 ViT-S/16 | 全局语义，门控注意力聚合 CLS + Patch tokens | Evidence 向量 + 特征投影 |
| **SwinTeacher** | SwinV2-Tiny | 4 阶多尺度特征 + GeM 池化 | Evidence 向量 + 多尺度特征 |

**学生模型：**
- **EKDDistillModel**：EKD 蒸馏学生，内部使用 LogitsFusionBaseline 作为双编码器融合骨干
- **LogitsFusionBaseline**：Dino + Swin 双编码器融合基线，可学习模型级加权

---

## 项目结构

```
DeepFakeDetection/
├── scripts/
│   ├── train_teacher.py              # 教师模型训练入口
│   └── train_distillation.py         # EKD 蒸馏训练入口
├── src/
│   ├── models/
│   │   ├── components.py              # 共享组件（GatedAttention, GateMLP）
│   │   ├── teacher/
│   │   │   ├── dino_teacher.py       # DinoV3 教师模型
│   │   │   └── swin_teacher.py       # SwinV2 教师模型
│   │   └── student/
│   │       ├── ekd_distill_model.py  # EKD 蒸馏学生模型
│   │       └── logits_fusion_baseline.py  # 双编码器融合基线
│   ├── training/
│   │   ├── trainer.py                # 基础训练器（AMP/GradAccum/PCGrad/EarlyStop）
│   │   ├── ekd_trainer.py            # EKD 蒸馏训练器
│   │   ├── config.py                 # 教师训练配置 (TrainingConfig)
│   │   └── ekd_config.py            # EKD 蒸馏配置 (EKDDistillationConfig)
│   ├── utils/
│   │   ├── config_utils.py            # 共享配置合并工具
│   │   ├── model_utils.py             # 共享模型加载工具
│   │   ├── dataloader_utils.py        # 共享数据加载工具
│   │   ├── ekd_loss.py                # ImprovedEKDLoss（7 分量 EKD 损失）
│   │   ├── general_teacher_loss.py   # 教师损失（Focal + SupCon + EDL）
│   │   ├── dataset.py                # 数据集（GenImage/MSCOCOAI/DDA-COCO）
│   │   ├── transform.py              # 数据增强 + DDA 对齐
│   │   ├── pcgrad.py                 # PCGrad 多任务梯度冲突处理
│   │   ├── patience.py               # Pareto 早停策略
│   │   ├── metrics.py                # 混淆矩阵 + 完整评估指标
│   │   ├── logger.py                 # Rich 增强日志系统
│   │   ├── visualization.py          # 训练曲线/混淆矩阵/特征可视化
│   │   ├── data_utils.py             # 批次解析/AMP 上下文/诊断
│   │   └── training_utils.py         # 时间/内存/checkpoint 工具
│   └── tools/
│       ├── dda_alignment.py          # DDA 双数据对齐（DCT Mixup + 像素 Mixup）
│       ├── gpu_dda_mixup.py          # GPU 加速 DDA Mixup
│       ├── gem_pooling.py            # GeM 可学习广义均值池化
│       ├── threshold_search.py       # 最优阈值搜索
│       ├── report_generator.py       # Markdown 训练报告生成
│       └── sequence_attention_loss.py # 序列注意力损失
├── configs/
│   ├── ekd_distillation.yaml         # EKD 蒸馏配置模板
│   └── img_type.yaml                 # 类别映射 (nature/ai)
├── requirements.txt                   # 依赖列表
├── pyproject.toml                     # 项目元数据与配置
├── setup.py                           # setuptools 安装
└── README.md
```

---

## 环境准备

### 要求

- Python >= 3.8
- PyTorch >= 2.0（推荐 CUDA 11.8+）
- 8GB+ GPU 显存（教师训练 >= 12GB）

### 安装

```bash
git clone https://github.com/SilverAsh215/DeepFakeDetection.git
cd DeepFakeDetection
pip install -r requirements.txt

# 或开发模式安装
pip install -e ".[dev]"
```

### DinoV3 源码

本项目依赖 Meta 官方的 DinoV3 代码库，需单独克隆到项目根目录：

```bash
cd DeepFakeDetection
git clone https://github.com/facebookresearch/dinov3.git Dinov3
```

### 预训练权重

下载 DinoV3 ViT-S/16 预训练权重到 `pre-trained/` 目录：

```bash
mkdir -p pre-trained
# 从 HuggingFace 下载
wget https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m/resolve/main/dinov3_vits16_pretrain_lvd1689m-08c60483.pth \
     -O pre-trained/dinov3_vits16_pretrain_lvd1689m-08c60483.pth
```

> 注意：教师模型训练后，将 checkpoint 保存到 `checkpoints/teachers/` 目录，蒸馏时需指定路径。

---

## 数据准备

支持三种数据集格式：

### 1. MS COCOAI（推荐）

```python
dataset_root = "your/path/to/mscocoai"
# 自动从 HuggingFace (Rajarshi-Roy-research/Defactify_Image_Dataset) 加载
```

### 2. GenImage / 文件夹格式

```
dataset_root/
├── train/
│   ├── nature/    # 真实图像
│   └── ai/        # AI 生成图像
├── val/
│   ├── nature/
│   └── ai/
└── test/
    ├── nature/
    └── ai/
```

### 3. DDA-COCO（域自适应）

```python
dataset_root = "your/path/to/dda_coco"
# 从 ModelScope (JunweiXi/DDA-COCO) 加载
```

> 数据集自动检测：脚本会根据 `dataset_root` 路径自动选择正确的数据集类。

---

## 训练

### 教师模型训练

```bash
# 训练 DinoV3 教师
python scripts/train_teacher.py \
    --teacher_type dino \
    --dataset_root path/to/mscocoai \
    --batch_size 16 \
    --num_epochs 30 \
    --learning_rate 1e-4 \
    --input_size 224 \
    --use_lora \
    --lora_r 8 \
    --lora_alpha 16 \
    --use_dda_mixup \
    --save_dir checkpoints/teachers/dino

# 训练 SwinV2 教师
python scripts/train_teacher.py \
    --teacher_type swin \
    --dataset_root path/to/mscocoai \
    --batch_size 16 \
    --num_epochs 30 \
    --learning_rate 1e-4 \
    --input_size 224 \
    --use_lora \
    --lora_r 8 \
    --lora_alpha 16 \
    --use_dda_mixup \
    --save_dir checkpoints/teachers/swin
```

**关键参数：**

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--teacher_type` | 教师类型 (`dino` / `swin`) | 无（必选） |
| `--dataset_root` | 数据集路径 | 无（必选） |
| `--input_size` | 输入图像尺寸 | 224 |
| `--batch_size` | 批次大小 | 16 |
| `--num_epochs` | 训练轮数 | 30 |
| `--learning_rate` | 学习率 | 1e-4 |
| `--use_lora` | 启用 LoRA 微调 | False |
| `--lora_r` | LoRA rank | 8 |
| `--use_dda_mixup` | 启用 DDA Mixup 增强 | False |
| `--use_pcgrad` | 启用 PCGrad 梯度冲突处理 | False |
| `--use_early_stopping` | 启用早停 | False |
| `--amp` | 混合精度训练 | True |

### EKD 蒸馏训练

```bash
# 从 YAML 配置文件加载
python scripts/train_distillation.py --config configs/ekd_distillation.yaml

# 或从命令行覆盖
python scripts/train_distillation.py \
    --teacher_dino_path checkpoints/teachers/dino/best.pth \
    --teacher_swin_path checkpoints/teachers/swin/best.pth \
    --dataset_root path/to/mscocoai \
    --batch_size 16 \
    --num_epochs 30 \
    --learning_rate 1e-4 \
    --lambda_evidence 0.01 \
    --lambda_variance 0.01 \
    --lambda_uncertainty 0.005 \
    --temperature 4.0 \
    --evidence_temperature 4.0 \
    --use_knowledge_distillation \
    --save_dir checkpoints/ekd_student
```

**EKD 特定参数：**

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--teacher_dino_path` | Dino 教师权重路径 | 无（必选） |
| `--teacher_swin_path` | Swin 教师权重路径 | 无（必选） |
| `--lambda_nll` | EDL NLL 损失权重 | 1.0 |
| `--lambda_evidence` | 一阶矩蒸馏权重 | 0.01 |
| `--lambda_variance` | 二阶矩方差蒸馏权重 | 0.01 |
| `--lambda_uncertainty` | 不确定性蒸馏权重 | 0.005 |
| `--lambda_logits` | Logits 蒸馏权重 | 0.1 |
| `--lambda_feature` | 特征蒸馏权重 | 0.5 |
| `--lambda_calibration` | 校准正则化权重 | 0.05 |
| `--temperature` | Logits 蒸馏温度 | 4.0 |
| `--evidence_temperature` | Evidence 蒸馏温度 | 4.0 |
| `--use_knowledge_distillation` | 启用蒸馏模式 | False |

---

## 关键技术

### 1. 证据知识蒸馏 (EKD)

基于 ICCV 2025 提出的 EKD 框架，从证据分布的角度传递知识。核心是将教师和学生输出的 Dirichlet 分布进行对齐：

| 损失分量 | 公式 | 作用 |
|---------|------|------|
| **NLL Loss** | -log(α_y / α₀) | EDL 监督学习，Dirichlet 负对数似然 |
| **Evidence Loss** | KL(p_teacher ‖ p_student) | 一阶矩蒸馏：期望概率对齐 |
| **Variance Loss** | ‖Var[Dir(α_t)] - Var[Dir(α_s)]‖² | 二阶矩蒸馏：不确定性分布对齐 |
| **Uncertainty Loss** | MSE(au_t, au_s) + MSE(du_t, du_s) | 认知 + 数据不确定性分解对齐 |
| **Logits Loss** | KL(softmax(z_t/T) ‖ softmax(z_s/T)) | 温度缩放 logits 蒸馏 |
| **Feature Loss** | MSE(f_t, proj(f_s)) | 特征空间对齐 |
| **Calibration Loss** | -Spearman(u, error_rate) | 不确定性应随准确率下降而上升 |

实现：[src/utils/ekd_loss.py](src/utils/ekd_loss.py)

### 2. 门控注意力聚合 (Gated Attention)

在 Dino Teacher 和 LogitsFusionBaseline 中使用，通过 CLS token 对 Patch tokens 的交叉注意力 + 门控 MLP 自适应融合全局和局部特征。

### 3. GeM 可学习池化

广义均值池化，可学习参数 p 控制池化强度：p=1 等价 GAP，p→∞ 等价 GMP。实现在 [src/tools/gem_pooling.py](src/tools/gem_pooling.py)。

### 4. LoRA 低秩适应

对教师模型 backbone 使用 LoRA 进行参数高效微调，减少 ~87% 可训练参数。适用于 DinoV3 和 SwinV2。

### 5. PCGrad 多任务梯度冲突处理

当主任务损失和对比学习损失的梯度方向冲突时，自动将冲突梯度投影到彼此的法平面，确保两个任务互不干扰。

### 6. Pareto 早停

基于 Pareto 前沿的多目标早停策略，同时监控 AUC、F1、Balanced Accuracy 和 Validation Loss，在新解被已有解支配时触发早停。

---

## 实验结果

基于 MS COCOAI 数据集 + GenImage 的 5 种子集（Stable Diffusion V1.4、Midjourney、ADM、GLIDE、Wukong）：

| 模型 | Macro F1 | FPS | FLOPs (G) | 综合得分 |
|------|----------|-----|-----------|---------|
| **Swin Teacher** | 0.9766 | 7.0 | 6.8 | 0.0281 |
| **Dino Teacher** | 0.9726 | 35.4 | 3.6 | 0.0807 |
| **FastViT 学生** | 0.9790 | 113.1 | 3.8 | 0.2228 |
| **EfficientNet 学生** | 0.9795 | 136.2 | 0.7 | 0.4769 |
| **RepVGG 学生** | 0.9656 | 176.4 | 7.0 | 0.2628 |
| **GhostNet 学生** | 0.9717 | 104.2 | 0.3 | 0.6774 |
| **MobileNet 学生** | 0.9530 | **214.5** | 0.4 | **0.8158** |

- 综合得分 = Normalized(Macro F1) / [Normalized(FLOPs) + Normalized(Latency)]

> 综合最佳：**MobileNet**，FPS 是 Dino 教师的 6 倍  
> 精度最高：**EfficientNet**，Macro F1 反超教师  
> 最轻量：**GhostNet**，最低 FLOPs 和参数量
