"""
Configuration management for training
教师模型训练配置文件

使用方法：
    from src.training.config import TrainingConfig
    config = TrainingConfig.from_args()
    
    # 或直接使用配置文件
    python scripts/train_teacher.py --dataset_root ./datasets --teacher_type dino
"""
import argparse
from dataclasses import dataclass
from typing import Tuple, Optional
import torch


@dataclass
class TrainingConfig:
    """
    教师模型训练配置类
    
    包含所有训练相关的核心超参数，经过详细分析和优化
    
    配置组织：
    1. 核心参数（必需）
    2. 训练超参数（关键）
    3. 数据加载与增强
    4. 模型与优化
    5. 正则化与防止过拟合
    6. 输出与日志
    """
    
    # ========================================================================
    #                           1. 核心参数（必需）
    # ========================================================================
    
    dataset_root: str = "./datasets"
    """数据集根目录路径（必需参数）"""

    teacher_type: str = 'dino'
    """
    教师模型类型
    可选：'dino', 'swin'
    推荐：'dino'（Vision Transformer，性能最佳）
    """
    
    dataset_type: str = 'mscocoai'
    """
    数据集类型
    可选：'folder'（文件夹格式）, 'mscocoai', 'dda'
    推荐：'folder'（通用格式）
    """
    
    # ========================================================================
    #                         2. 训练超参数（关键）
    # ========================================================================
    
    batch_size: int = 16    
    """
    批次大小
    推荐：16, 32, 64（根据显存调整）
    """
    
    num_epochs: int = 20
    """
    训练总轮数
    推荐：100-500（配合 early_stopping 使用）
    """
    
    learning_rate: float = 1e-4
    """
    初始学习率
    推荐：1e-4 到 5e-5
    """
    
    optimizer: str = "AdamW"
    """优化器类型：'AdamW'（推荐）或 'SGD'"""
    
    # ========================================================================
    #                       3. 数据加载与增强
    # ========================================================================
    
    input_size: Tuple[int, int] = (224, 224)
    """输入图像尺寸（高，宽）"""
    
    num_workers: int = 8
    """数据加载线程数（根据 CPU 核心数调整）"""
    
    persistent_workers: bool = True
    """持久化数据加载进程（推荐启用）"""
    
    pin_memory: bool = True
    """使用锁定内存加速 CPU→GPU 传输"""
    
    prefetch_factor: int = 8
    """预取因子（每个 worker 预取的 batch 数）"""
    
    # --- DDA Mixup 数据增强（核心！） ---
    
    use_dda_mixup: bool = False
    """启用 DDA Mixup 数据增强（推荐）"""
    
    dda_gpu_accelerated: bool = True
    """GPU 加速 DDA Mixup（强烈推荐，速度提升 3-5 倍）"""
    
    dda_pixelmix_prob: float = 0.2
    """Pixel Mixup 应用概率（官方：0.2，建议增加到 0.4 以提升泛化能力）"""
    
    dda_r_pixelmix: float = 0.8
    """Pixel Mixup 混合比例上限（官方：[0.0, 0.8]）"""
    
    dda_r_pixelmix_min: float = 0.0
    """Pixel Mixup 混合比例下限（官方：0.0）"""
    
    dda_freqmix_prob: float = 0.2
    """Frequency Mixup 应用概率（官方：0.2，建议增加到 0.4 以提升泛化能力）"""
    
    dda_r_freqmix: float = 0.8
    """Frequency Mixup 混合比例上限（官方：[0.0, 0.8]）"""
    
    dda_r_freqmix_min: float = 0.0
    """Frequency Mixup 混合比例下限"""
    
    # --- 多尺度缩放（DDA 核心功能！） ---
    
    use_multi_scale: bool = True
    """
    使用 DDA 风格的多尺度缩放（强烈推荐！）
    """
    
    multi_scale_down_range: Tuple[float, float] = (0.2, 1.0)
    """下缩放范围（推荐：(0.2, 1.0)，DDA 官方配置）"""
    
    multi_scale_up_range: Tuple[float, float] = (1.0, 3.5)
    """上缩放范围（推荐：(1.0, 3.5)，DDA 官方配置）"""
    
    dda_cache_dir: str = "./datasets"
    """DDA 数据集缓存目录"""
    
    use_jpeg_compression: bool = False
    """配对 JPEG 压缩（官方 DDA 核心步骤）"""
    
    jpeg_quality_json: str = "src/utils/MSCOCO_train2017.json"
    """JPEG 质量因子映射文件路径"""
    
    # ========================================================================
    #                         4. 模型与优化
    # ========================================================================
    
    use_paired_split: bool = False
    """使用配对数据划分（配对数据集必须启用）"""
    
    pretrained: str = 'pre-trained/dinov3_vits16_pretrain_lvd1689m-08c60483.pth'
    """预训练权重路径"""
    
    # --- LoRA 配置 ---
    
    use_lora: bool = True
    """使用 LoRA 低秩适配微调（推荐）"""
    
    lora_r: int = 4
    """LoRA 秩（推荐：16）"""
    
    lora_alpha: float = 1.0
    """LoRA alpha 参数（推荐：16.0，与 lora_r 一致）"""
    
    # --- 损失函数配置 (Focal + SupCon + EDL) ---
    
    # 主任务损失：Focal Loss
    loss_type: str = 'focal'
    """主任务损失类型：'focal' (推荐), 'bce', 'cross_entropy'"""
    
    focal_alpha: float = 0.25
    """Focal Loss alpha：AI 类别权重（推荐：0.75，处理类别不平衡）"""
    
    focal_gamma: float = 2.0
    """Focal Loss gamma：聚焦难样本参数（推荐：2.0）"""
    
    # 对比损失：SupCon Loss
    lambda_contrastive: float = 0.01
    """SupCon 损失初始权重（推荐：0.5）"""
    
    learnable_contrastive_weight: bool = False
    """使用可学习的 SupCon 权重（Uncertainty Weighting，推荐：True）"""
    
    supcon_temperature: float = 0.07
    """SupCon 温度参数（推荐：0.07）"""
    
    # 不确定性估计：Evidence Deep Learning (EDL)
    lambda_edl: float = 1.0
    """EDL 损失初始权重（推荐：0.1-0.5）"""
    
    learnable_edl_weight: bool = False
    """使用可学习的 EDL 权重（Uncertainty Weighting，推荐：True）"""
    
    # 其他损失相关
    label_smoothing: float = 0.0
    """Label smoothing 参数（推荐：0.0，与 Mixup 不兼容）"""
    
    use_class_weights: bool = False
    """使用类别权重（处理严重类别不平衡）"""
    
    class_weight_nature: float = 1.0
    """Nature 类别权重"""
    
    class_weight_ai: float = 1.0
    """AI 类别权重"""
    
    # --- 学习率调度器 ---
    
    warmup_epochs: int = 0
    """学习率预热轮数（推荐：3-10）"""
    
    use_cosine_annealing: bool = True
    """使用余弦退火学习率调度器（推荐）"""
    
    cosine_eta_min: float = 1e-6
    """余弦退火的最小学习率（绝对值，推荐：1e-6 到 1e-4）"""
    
    # --- 梯度优化 ---
    
    gradient_accumulation_steps: int = 4
    """梯度累积步数"""
    
    max_grad_norm: float = 1.0
    """最大梯度范数（梯度裁剪）"""
    
    # --- 模型加速 ---
    
    compile: bool = False
    """使用 torch.compile 加速（PyTorch 2.0+，可加速 20-50%）"""
    
    compile_mode: str = 'default'
    """torch.compile 编译模式（可选：'default', 'max-autotune-no-cudagraphs', 'reduce-overhead'）"""
    
    amp: bool = True
    """自动混合精度训练（加速 30-50%，减少显存占用）"""
    
    # ========================================================================
    #                     5. 正则化与防止过拟合
    # ========================================================================
    
    # --- Early Stopping（早停） ---
    
    use_early_stopping: bool = True
    """验证集指标不再提升时提前停止（推荐）"""
    
    early_stopping_patience: int = 3
    """早停耐心值（等待多少轮没有 Pareto 改善，推荐：5-8）"""
    
    early_stopping_min_delta: float = 0.001
    """最小提升阈值（用于判断单指标是否改善）"""
    
    early_stopping_min_epochs: int = 5
    """最小训练 epoch 数（达到此值前不触发早停）"""
    
    # --- 分层学习率 ---
  
    lora_learning_rate: float = 1e-4
    """LoRA 学习率（微调预训练 backbone）"""
    
    classifier_learning_rate: float = 5e-4
    """分类头学习率"""
    
    backbone_learning_rate: float = 5e-5
    """Backbone 学习率（非 LoRA 时使用）"""
    
    # --- 分层 Weight Decay ---

    lora_weight_decay: float = 0.0
    """LoRA 的 weight decay"""
    
    classifier_weight_decay: float = 0.1
    """分类头的 weight decay"""
    
    backbone_weight_decay: float = 0.0
    """Backbone 的 weight decay"""
    
    # --- 分层 Dropout ---
    
    lora_dropout: float = 0.2
    """LoRA dropout"""
    
    classifier_dropout: float = 0.2
    """分类头 dropout"""
    
    backbone_dropout: float = 0.0
    """Backbone dropout（使用 LoRA 时）"""
    
    # --- 梯度解耦（PCGrad） ---
    
    use_pcgrad: bool = True
    """启用 PCGrad（Gradient Surgery）解决多任务梯度冲突"""
    
    pcgrad_eps: float = 1e-8
    """PCGrad 数值稳定性参数"""
    
    monitor_gradient_conflict: bool = True
    """监控梯度冲突情况"""
    
    contrastive_weight_max_grad: Optional[float] = 1.0
    """对比损失可学习权重的最大梯度范数"""
    
    contrastive_weight_learning_rate: float = 1e-3
    """对比损失可学习权重的学习率（推荐：1e-3）"""
    
    # --- 投影头（用于对比学习） ---
    
    use_projection_head: bool = True
    """启用投影头（Projection Head）用于对比学习"""
    
    projection_head_dim: int = 256
    """投影头输出维度"""
    
    # --- 阈值搜索 ---
    
    use_threshold_search: bool = True
    """验证时自动搜索最佳阈值（推荐）"""
    
    threshold_search_range: Tuple[float, float] = (0.2, 0.8)
    """阈值搜索范围（min, max）"""
    
    threshold_search_step: float = 0.05
    """阈值搜索步长"""
    
    # ========================================================================
    #                         6. 输出与日志
    # ========================================================================
    
    save_dir: str = 'checkpoints/teachers/srm/experiment4'
    """模型检查点保存目录"""
    
    save_freq: int = 5
    """定期保存频率（每多少个 epoch 保存一次）"""
    
    save_multiple_best: bool = True
    """保存多指标 Best 模型（强烈推荐：True）"""
    
    use_tensorboard: bool = True
    """启用 TensorBoard 日志（默认开启）"""
    
    tensorboard_log_dir: Optional[str] = None
    """TensorBoard 日志目录（None 表示使用 save_dir/tensorboard）"""
    
    # ========================================================================
    #                         7. 其他（可选）
    # ========================================================================
    
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    """训练设备（自动检测）"""
    
    distributed: bool = False
    """分布式训练（通常不需要）"""
    
    dist_backend: str = 'nccl'
    """分布式后端（'nccl' 用于 GPU，'gloo' 用于 CPU）"""
    
    max_samples: Optional[int] = None
    """最大样本数限制（用于快速测试，None 表示使用全部样本）"""
    
    resample_per_epoch: bool = False
    """每个 epoch 重新采样训练集（仅当 max_samples 设置时有效）"""
    
    # --- 数据集混合（用于缓解类别不平衡） ---
    
    use_coco_domain_adaptation: bool = False
    """使用 COCO 数据集混合（混合 COCO2017 和 MS COCOAI，用于缓解类别不平衡）"""
    
    coco2017_num_per_epoch: int = 28000
    """每个 epoch 使用的 COCO2017 样本数（用于混合数据集）"""
    
    coco2017_root: str = './datasets/COCO2017'
    """COCO2017 数据集路径"""
    
    # --- 数据增强（可选） ---
    
    disable_augmentation: bool = False
    """禁用数据增强（仅使用归一化和 Resize）"""
    
    augment_strength: str = 'dda'
    """数据增强强度：'light', 'medium', 'strong', 'dda'"""
    
    @classmethod
    def from_args(cls) -> 'TrainingConfig':
        """从命令行参数创建配置对象"""
        parser = argparse.ArgumentParser(
            description='Train Teacher Models for DeepFake Detection',
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog="""
示例:
  # 基础训练
  python scripts/train_teacher_from_config.py --dataset_root /path/to/data
  
  # 使用 DDA Mixup（推荐）
  python scripts/train_teacher_from_config.py --dataset_root /path/to/data --use_dda_mixup
  
  # 调整学习率和正则化
  python scripts/train_teacher_from_config.py \\
      --dataset_root /path/to/data \\
      --learning_rate 5e-4 \\
      --use_differentiated_lr \\
      --lora_learning_rate 5e-5 \\
      --classifier_learning_rate 1e-3 \\
      --classifier_weight_decay 0.05
            """
        )
        
        # 核心参数
        parser.add_argument('--dataset_root', type=str, required=True,
                          help='[必需] 数据集根目录路径')
        parser.add_argument('--teacher_type', type=str, default='swin',
                          choices=['dino', 'swin'],
                          help='[默认：swin] 教师模型类型')
        parser.add_argument('--dataset_type', type=str, default='folder',
                          choices=['folder', 'mscocoai', 'dda'],
                          help='[默认：folder] 数据集类型')
        parser.add_argument('--use_paired_split', action='store_true',
                          help='[推荐] 使用配对数据划分')
        
        # 训练参数
        parser.add_argument('--batch_size', type=int, default=32,
                          help='[默认：32] 批次大小')
        parser.add_argument('--num_epochs', type=int, default=30,
                          help='[默认：30] 训练总轮数')
        parser.add_argument('--learning_rate', type=float, default=1e-4,
                          help='[默认：1e-4] 初始学习率')
        parser.add_argument('--optimizer', type=str, default='AdamW',
                          choices=['AdamW', 'SGD'],
                          help='[默认：AdamW] 优化器类型')
        parser.add_argument('--warmup_epochs', type=int, default=0,
                          help='[默认：0] 学习率预热轮数')
        parser.add_argument('--use_cosine_annealing', action='store_true', default=True,
                          help='[推荐] 使用余弦退火学习率调度器')
        parser.add_argument('--cosine_eta_min', type=float, default=0.01,
                          help='[默认：0.01] 余弦退火最小学习率系数')
        
        # 数据加载
        parser.add_argument('--input_size', type=int, nargs=2, default=[224, 224],
                          metavar=('H', 'W'),
                          help='[默认：224 224] 输入图像尺寸（高 宽）')
        parser.add_argument('--num_workers', type=int, default=16,
                          help='[默认：16] 数据加载线程数')
        parser.add_argument('--persistent_workers', action='store_true', default=True,
                          help='[推荐] 持久化数据加载进程')
        parser.add_argument('--pin_memory', action='store_true', default=True,
                          help='[推荐] 使用锁定内存')
        parser.add_argument('--prefetch_factor', type=int, default=8,
                          help='[默认：8] 预取因子')
        
        # DDA Mixup
        parser.add_argument('--use_dda_mixup', action='store_true', default=True,
                          help='[推荐] 启用 DDA Mixup')
        parser.add_argument('--dda_gpu_accelerated', action='store_true', default=True,
                          help='[强烈推荐] GPU 加速 DDA Mixup')
        parser.add_argument('--dda_pixelmix_prob', type=float, default=0.2,
                          help='[默认：0.2] Pixel Mixup 应用概率')
        parser.add_argument('--dda_r_pixelmix', type=float, default=0.8,
                          help='[默认：0.8] Pixel Mixup 比例上限')
        parser.add_argument('--dda_r_pixelmix_min', type=float, default=0.0,
                          help='[默认：0.0] Pixel Mixup 比例下限')
        parser.add_argument('--dda_freqmix_prob', type=float, default=0.2,
                          help='[默认：0.2] Frequency Mixup 应用概率')
        parser.add_argument('--dda_r_freqmix', type=float, default=0.8,
                          help='[默认：0.8] Frequency Mixup 比例上限')
        parser.add_argument('--dda_r_freqmix_min', type=float, default=0.0,
                          help='[默认：0.0] Frequency Mixup 比例下限')
        parser.add_argument('--dda_cache_dir', type=str, default=None,
                          help='[可选] DDA 缓存目录')
        
        # DDA 多尺度缩放（核心功能！）
        # 注意：使用 default=True 和 action='store_true' 会导致默认值为 False
        # 所以改用 type=str 和 choices 方案，确保默认启用
        parser.add_argument('--use_multi_scale', type=str, default='true',
                          choices=['true', 'false'],
                          help='[强烈推荐！] 使用 DDA 多尺度缩放（参考 Dual-Data-Alignment/Training/data/datasets.py line 243-256）')
        parser.add_argument('--multi_scale_down_range', type=float, nargs=2, default=[0.2, 1.0],
                          help='[默认：0.2 1.0] 下缩放范围（推荐：(0.2, 1.0)，DDA 官方配置）')
        parser.add_argument('--multi_scale_up_range', type=float, nargs=2, default=[1.0, 3.5],
                          help='[默认：1.0 3.5] 上缩放范围（推荐：(1.0, 3.5)，DDA 官方配置）')
        parser.add_argument('--multi_scale_loss_weight', type=float, default=1.0,
                          help='[默认：1.0] 多尺度损失权重（=1.0：权重相等，>1.0：强调多尺度，<1.0：弱化，=0.0：禁用）')
        
        # JPEG 压缩
        parser.add_argument('--use_jpeg_compression', action='store_true', default=True,
                          help='[推荐] 使用配对 JPEG 压缩')
        parser.add_argument('--jpeg_quality_json', type=str, 
                          default='src/utils/MSCOCO_train2017.json',
                          help='[默认：src/utils/MSCOCO_train2017.json] JPEG 质量因子映射')
        
        # LoRA
        parser.add_argument('--use_lora', action='store_true', default=True,
                          help='[推荐] 使用 LoRA 微调')
        parser.add_argument('--lora_r', type=int, default=8,
                          help='[默认：8] LoRA 秩')
        parser.add_argument('--lora_alpha', type=float, default=1.0,
                          help='[默认：1.0] LoRA alpha')
        parser.add_argument('--lora_dropout', type=float, default=0.1,
                          help='[默认：0.1] LoRA dropout')
        
        # ========== 损失函数配置 (Focal + SupCon + EDL) ==========
        
        # 主任务损失：Focal Loss
        parser.add_argument('--loss_type', type=str, default='focal',
                          choices=['focal', 'bce', 'cross_entropy'],
                          help='[默认：focal] 主任务损失类型')
        parser.add_argument('--focal_alpha', type=float, default=0.75,
                          help='[默认：0.75] Focal Loss alpha（AI 类别权重）')
        parser.add_argument('--focal_gamma', type=float, default=2.0,
                          help='[默认：2.0] Focal Loss gamma（聚焦难样本）')
        
        # 对比损失：SupCon Loss
        parser.add_argument('--lambda_contrastive', type=float, default=0.5,
                          help='[默认：0.5] SupCon 初始权重')
        parser.add_argument('--learnable_contrastive_weight', type=str, default='true',
                          choices=['true', 'false'],
                          help='[推荐] 使用可学习的 SupCon 权重（Uncertainty Weighting）')
        parser.add_argument('--supcon_temperature', type=float, default=0.07,
                          help='[默认：0.07] SupCon 温度参数')
        
        # 不确定性估计：Evidence Deep Learning (EDL)
        parser.add_argument('--lambda_edl', type=float, default=0.1,
                          help='[默认：0.1] EDL 损失初始权重（推荐：0.1-0.5）')
        parser.add_argument('--learnable_edl_weight', type=str, default='true',
                          choices=['true', 'false'],
                          help='[推荐] 使用可学习的 EDL 权重（Uncertainty Weighting）')
        
        # 其他损失相关
        parser.add_argument('--label_smoothing', type=float, default=0.0,
                          help='[默认：0.0] Label smoothing（与 Mixup 不兼容）')
        parser.add_argument('--use_class_weights', type=str, default='false',
                          choices=['true', 'false'],
                          help='使用类别权重（处理严重类别不平衡）')
        parser.add_argument('--class_weight_nature', type=float, default=1.0,
                          help='[默认：1.0] Nature 类别权重')
        parser.add_argument('--class_weight_ai', type=float, default=1.0,
                          help='[默认：1.0] AI 类别权重')
        
        # 分层学习率
        parser.add_argument('--use_differentiated_lr', type=str, default='true',
                          choices=['true', 'false'],
                          help='[强烈推荐] 使用分层学习率')
        parser.add_argument('--lora_learning_rate', type=float, default=1e-4,
                          help='[默认：1e-4] LoRA 学习率')
        parser.add_argument('--classifier_learning_rate', type=float, default=1e-3,
                          help='[默认：1e-3] 分类头学习率')
        parser.add_argument('--backbone_learning_rate', type=float, default=5e-5,
                          help='[默认：5e-5] Backbone 学习率')
        
        # 分层 Weight Decay
        parser.add_argument('--use_differentiated_wd', type=str, default='true',
                          choices=['true', 'false'],
                          help='[强烈推荐] 使用分层 Weight Decay')
        parser.add_argument('--lora_weight_decay', type=float, default=0.0,
                          help='[默认：0.0] LoRA weight decay')
        parser.add_argument('--classifier_weight_decay', type=float, default=0.05,
                          help='[默认：0.05] 分类头 weight decay')
        parser.add_argument('--backbone_weight_decay', type=float, default=0.0,
                          help='[默认：0.0] Backbone weight decay')

        # 分层 Dropout
        parser.add_argument('--use_differentiated_dropout', action='store_true', default=False,
                          help='[可选] 使用分层 Dropout')
        parser.add_argument('--classifier_dropout', type=float, default=0.3,
                          help='[默认：0.3] 分类头 dropout')
        parser.add_argument('--backbone_dropout', type=float, default=0.0,
                          help='[默认：0.0] Backbone dropout')
        
        # 梯度优化
        parser.add_argument('--gradient_accumulation_steps', type=int, default=4,
                          help='[默认：4] 梯度累积步数')
        parser.add_argument('--max_grad_norm', type=float, default=1.0,
                          help='[默认：1.0] 梯度裁剪阈值')
        
        # 可学习参数学习率
        parser.add_argument('--contrastive_weight_learning_rate', type=float, default=1e-3,
                          help='[默认：1e-3] 对比损失可学习权重的学习率')
        
        # 加速
        parser.add_argument('--compile', action='store_true', default=False,
                          help='[推荐] 使用 torch.compile')
        parser.add_argument('--compile_mode', type=str, default='default',
                          choices=['default', 'max-autotune-no-cudagraphs', 'reduce-overhead'],
                          help='[默认：default] 编译模式')
        parser.add_argument('--amp', action='store_true', default=True,
                          help='[推荐] 自动混合精度')
        
        # 输出
        parser.add_argument('--save_dir', type=str, 
                          default='checkpoints/teachers/swin/experiment9',
                          help='[默认：checkpoints/teachers/swin/experiment9] 保存目录')
        parser.add_argument('--save_freq', type=int, default=5,
                          help='[默认：5] 定期保存频率')
        parser.add_argument('--save_multiple_best', action='store_true', default=True,
                          help='[推荐] 保存多指标 Best 模型')
        parser.add_argument('--pretrained', type=str, 
                          default='pre-trained/dinov3_vits16_pretrain_lvd1689m-08c60483.pth',
                          help='[默认：pre-trained/...] 预训练权重')
        
        # 其他
        parser.add_argument('--device', type=str, default=None,
                          choices=['cuda', 'cpu'],
                          help='[自动检测] 训练设备')
        parser.add_argument('--distributed', action='store_true', default=False,
                          help='[通常不需要] 分布式训练')
        parser.add_argument('--max_samples', type=int, default=None,
                          help='[可选] 最大样本数限制')
        
        args = parser.parse_args()
        
        # 自动检测设备
        if args.device is None:
            args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # 转换 input_size 为整数 tuple
        if args.input_size:
            input_size = (int(args.input_size[0]), int(args.input_size[1]))
        else:
            input_size = (224, 224)
        
        # 处理 dda_cache_dir
        if args.dda_cache_dir is None:
            args.dda_cache_dir = args.dataset_root
        
        return cls(
            # 核心
            dataset_root=args.dataset_root,
            teacher_type=args.teacher_type,
            dataset_type=args.dataset_type,
            use_paired_split=args.use_paired_split,
            
            # 训练
            batch_size=args.batch_size,
            num_epochs=args.num_epochs,
            learning_rate=args.learning_rate,
            optimizer=args.optimizer,
            warmup_epochs=args.warmup_epochs,
            use_cosine_annealing=args.use_cosine_annealing,
            cosine_eta_min=args.cosine_eta_min,
            
            # 数据加载
            input_size=input_size,
            num_workers=args.num_workers,
            persistent_workers=args.persistent_workers,
            pin_memory=args.pin_memory,
            prefetch_factor=args.prefetch_factor,
            
            # DDA Mixup
            use_dda_mixup=args.use_dda_mixup,
            dda_gpu_accelerated=args.dda_gpu_accelerated,
            dda_pixelmix_prob=args.dda_pixelmix_prob,
            dda_r_pixelmix=args.dda_r_pixelmix,
            dda_r_pixelmix_min=args.dda_r_pixelmix_min,
            dda_freqmix_prob=args.dda_freqmix_prob,
            dda_r_freqmix=args.dda_r_freqmix,
            dda_r_freqmix_min=args.dda_r_freqmix_min,
            dda_cache_dir=args.dda_cache_dir,
            
            # DDA 多尺度缩放（核心功能！）
            # 将字符串 'true'/'false' 转换为布尔值
            use_multi_scale=args.use_multi_scale.lower() == 'true',
            multi_scale_down_range=tuple(args.multi_scale_down_range),
            multi_scale_up_range=tuple(args.multi_scale_up_range),
            
            # JPEG
            use_jpeg_compression=args.use_jpeg_compression,
            jpeg_quality_json=args.jpeg_quality_json,
            
            # LoRA
            use_lora=args.use_lora,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            
            # 损失函数
            loss_type=args.loss_type,
            focal_alpha=args.focal_alpha,
            focal_gamma=args.focal_gamma,
            lambda_contrastive=args.lambda_contrastive,
            learnable_contrastive_weight=args.learnable_contrastive_weight.lower() == 'true',
            supcon_temperature=args.supcon_temperature,
            lambda_edl=args.lambda_edl,
            learnable_edl_weight=args.learnable_edl_weight.lower() == 'true',
            label_smoothing=args.label_smoothing,
            use_class_weights=args.use_class_weights.lower() == 'true',
            class_weight_nature=args.class_weight_nature,
            class_weight_ai=args.class_weight_ai,
            
            # 分层学习率
            lora_learning_rate=args.lora_learning_rate,
            classifier_learning_rate=args.classifier_learning_rate,
            backbone_learning_rate=args.backbone_learning_rate,
            
            # 分层 Weight Decay
            lora_weight_decay=args.lora_weight_decay,
            classifier_weight_decay=args.classifier_weight_decay,
            backbone_weight_decay=args.backbone_weight_decay,
            
            # 分层 Dropout
            classifier_dropout=args.classifier_dropout,
            backbone_dropout=args.backbone_dropout,
            
            # 梯度优化
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            max_grad_norm=args.max_grad_norm,
            
            # 可学习参数学习率
            contrastive_weight_learning_rate=args.contrastive_weight_learning_rate,
            
            # 加速
            compile=args.compile,
            compile_mode=args.compile_mode,
            amp=args.amp,
            
            # 输出
            save_dir=args.save_dir,
            save_freq=args.save_freq,
            save_multiple_best=args.save_multiple_best,
            pretrained=args.pretrained,
            
            # 其他
            device=args.device,
            distributed=args.distributed,
            max_samples=args.max_samples,
        )
    
    def get_save_dir(self) -> str:
        """获取保存目录"""
        return self.save_dir


# ============================================================================
#                       Optuna 超参数优化配置
# ============================================================================

from typing import Dict, Any, List


@dataclass
class OptunaSearchSpace:
    """
    Optuna 超参数搜索空间配置
    
    定义每个超参数的类型和范围
    
    使用示例:
    ```python
    search_space = OptunaSearchSpace()
    params = search_space.get_search_space()
    ```
    """
    
    # 学习率配置
    learning_rate_low: float = 1e-5
    learning_rate_high: float = 1e-3
    learning_rate_type: str = 'loguniform'
    
    # 批次大小配置
    batch_size_choices: List[int] = None
    
    def __post_init__(self):
        """初始化默认值"""
        if self.batch_size_choices is None:
            self.batch_size_choices = [16, 32, 64]
    
    def get_search_space(self) -> Dict[str, Dict[str, Any]]:
        """
        获取搜索空间字典（用于 OptunaOptimizer）
        
        Returns:
            搜索空间字典
        """
        return {
            'learning_rate': {
                'type': self.learning_rate_type,
                'low': self.learning_rate_low,
                'high': self.learning_rate_high,
            },
            'batch_size': {
                'type': 'categorical',
                'choices': self.batch_size_choices,
            },
            'focal_gamma': {
                'type': 'uniform',
                'low': 1.0,
                'high': 5.0,
            },
            'focal_alpha': {
                'type': 'uniform',
                'low': 0.5,
                'high': 0.8,
            },
            'lambda_contrastive': {
                'type': 'uniform',
                'low': 0.1,
                'high': 0.7,
            },
            'lambda_edl': {
                'type': 'uniform',
                'low': 0.1,
                'high': 0.7,
            },
            'lora_r': {
                'type': 'categorical',
                'choices': [4, 8, 16],
            },
            'lora_alpha': {
                'type': 'categorical',
                'choices': [0.5, 1.0, 2.0],
            },
            'early_stopping_patience': {
                'type': 'int',
                'low': 3,
                'high': 8,
            },
        }


@dataclass
class OptunaConfig:
    """
    Optuna 优化配置类
    
    包含所有 Optuna 相关的配置参数
    
    使用示例:
    ```python
    from src.training.config import OptunaConfig
    
    config = OptunaConfig(
        study_name='dino_teacher',
        n_trials=50,
        timeout=3600*12,
    )
    ```
    """
    
    # Study 基本配置
    study_name: str = 'dino_teacher'
    """Study 名称"""
    
    storage_path: str = 'optuna.db'
    """SQLite 数据库路径"""
    
    direction: str = 'maximize'
    """优化方向 ('maximize' 或 'minimize')"""
    
    # 试验配置
    n_trials: int = 50
    """试验次数"""
    
    timeout: int = 3600 * 12
    """超时时间（秒），默认 12 小时"""
    
    # Pruner 配置
    pruner_type: str = 'hyperband'
    """
    Pruner 类型
    可选：'hyperband'（推荐）, 'median', 'percentile'
    """
    
    pruner_min_resource: int = 5
    """Hyperband Pruner 最小资源"""
    
    pruner_max_resource: int = 20
    """Hyperband Pruner 最大资源"""
    
    pruner_reduction_factor: int = 2
    """Hyperband Pruner 缩减因子"""
    
    pruner_n_startup_trials: int = 5
    """Median Pruner 启动试验次数"""
    
    pruner_n_warmup_steps: int = 3
    """Median Pruner 预热步数"""
    
    pruner_percentile: float = 25.0
    """Percentile Pruner 百分位数"""
    
    # Sampler 配置
    sampler_type: str = 'tpe'
    """
    Sampler 类型
    可选：'tpe'（推荐）, 'random'
    """
    
    sampler_seed: int = 42
    """Sampler 随机种子"""
    
    sampler_n_startup_trials: int = 10
    """TPE Sampler 启动试验次数"""
    
    sampler_n_ei_candidates: int = 24
    """TPE Sampler EI 候选数"""
    
    # 其他配置
    load_if_exists: bool = True
    """如果 study 已存在则加载"""
    
    gc_after_trial: bool = True
    """每个 trial 后进行垃圾回收"""
    
    show_progress_bar: bool = True
    """显示进度条"""
    
    # 训练配置（用于优化时的快速训练）
    optuna_num_epochs: int = 20
    """优化时每个 trial 的训练 epoch 数（较少以加快速度）"""
    
    optuna_use_tensorboard: bool = False
    """优化时是否使用 TensorBoard（默认关闭以节省时间）"""
    
    def get_pruner_params(self) -> Dict[str, Any]:
        """
        获取 Pruner 参数字典
        
        Returns:
            Pruner 参数
        """
        if self.pruner_type == 'hyperband':
            return {
                'min_resource': self.pruner_min_resource,
                'max_resource': self.pruner_max_resource,
                'reduction_factor': self.pruner_reduction_factor,
            }
        elif self.pruner_type == 'median':
            return {
                'n_startup_trials': self.pruner_n_startup_trials,
                'n_warmup_steps': self.pruner_n_warmup_steps,
                'interval': 1,
                'min_trials': 3,
            }
        elif self.pruner_type == 'percentile':
            return {
                'percentile': self.pruner_percentile,
                'n_startup_trials': self.pruner_n_startup_trials,
                'n_warmup_steps': self.pruner_n_warmup_steps,
                'interval': 1,
            }
        else:
            return {}
    
    def get_sampler_params(self) -> Dict[str, Any]:
        """
        获取 Sampler 参数字典
        
        Returns:
            Sampler 参数
        """
        if self.sampler_type == 'tpe':
            return {
                'seed': self.sampler_seed,
                'n_startup_trials': self.sampler_n_startup_trials,
                'n_ei_candidates': self.sampler_n_ei_candidates,
            }
        elif self.sampler_type == 'random':
            return {
                'seed': self.sampler_seed,
            }
        else:
            return {}
    
    def to_optuna_config_dict(self) -> Dict[str, Any]:
        """
        转换为 optuna_utils.OptunaConfig 所需的字典
        
        Returns:
            配置字典
        """
        return {
            'study_name': self.study_name,
            'storage_path': self.storage_path,
            'direction': self.direction,
            'n_trials': self.n_trials,
            'timeout': self.timeout,
            'pruner_type': self.pruner_type,
            'pruner_params': self.get_pruner_params(),
            'sampler_type': self.sampler_type,
            'sampler_params': self.get_sampler_params(),
            'load_if_exists': self.load_if_exists,
            'gc_after_trial': self.gc_after_trial,
            'show_progress_bar': self.show_progress_bar,
        }
    
    def create_training_config_for_trial(
        self, 
        base_config: 'TrainingConfig',
        trial_params: Dict[str, Any],
        trial_number: int,
    ) -> 'TrainingConfig':
        """
        为 trial 创建训练配置
        
        Args:
            base_config: 基础训练配置
            trial_params: Optuna 建议的超参数
            trial_number: trial 编号
            
        Returns:
            训练配置
        """
        # 创建 TrainingConfig 的副本
        from dataclasses import replace
        
        config = replace(
            base_config,
            batch_size=trial_params.get('batch_size', self.optuna_num_epochs),
            num_epochs=self.optuna_num_epochs,
            learning_rate=trial_params.get('learning_rate', 1e-4),
            focal_gamma=trial_params.get('focal_gamma', 2.0),
            focal_alpha=trial_params.get('focal_alpha', 0.65),
            lambda_contrastive=trial_params.get('lambda_contrastive', 0.5),
            lambda_edl=trial_params.get('lambda_edl', 0.1),
            lora_r=trial_params.get('lora_r', 8),
            early_stopping_patience=trial_params.get('early_stopping_patience', 5),
            use_early_stopping=True,
            use_lora=True,
            use_dda_mixup=True,
            use_multi_scale=True,
            amp=True,
            save_dir=f"checkpoints/teachers/dino/optuna_trial_{trial_number}",
            use_tensorboard=self.optuna_use_tensorboard,
        )
        
        return config


# 预定义的常用搜索空间配置
OPTUNA_PRESET_SEARCH_SPACES = {
    'default': OptunaSearchSpace(),
    
    'narrow_lr': OptunaSearchSpace(
        learning_rate_low=1e-4,
        learning_rate_high=5e-4,
        batch_size_choices=[16, 32],
    ),
    
    'wide_lr': OptunaSearchSpace(
        learning_rate_low=1e-5,
        learning_rate_high=1e-2,
        batch_size_choices=[8, 16, 32, 64],
    ),
    
    'fast': OptunaSearchSpace(
        learning_rate_low=1e-4,
        learning_rate_high=5e-4,
        batch_size_choices=[32, 64],
    ),
    
    'thorough': OptunaSearchSpace(
        learning_rate_low=1e-5,
        learning_rate_high=1e-3,
        batch_size_choices=[8, 16, 32, 64],
    ),
}
