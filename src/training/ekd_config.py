"""
EKD (Evidence Knowledge Distillation) Configuration
EKD 证据知识蒸馏配置文件

Usage:
    from src.training.ekd_config import EKDDistillationConfig
    
    config = EKDDistillationConfig()  # 默认配置
    config = EKDDistillationConfig.from_args()  # 命令行参数
    config = EKDDistillationConfig.from_yaml('config.yaml')  # YAML 文件
"""
import argparse
from dataclasses import dataclass
from typing import Tuple, Optional, List
import torch
import os


@dataclass
class EKDDistillationConfig:
    """EKD 双教师蒸馏配置类"""
    
    # ==================== 核心参数 ====================
    teacher_dino_path: str = 'checkpoints/teachers/dino/experiment38/dino_teacher_best_auc.pth'
    teacher_swin_path: str = 'checkpoints/teachers/swin/experiment27/swin_teacher_best_auc.pth'
    dataset_root: str = "./datasets"
    
    # ==================== 学生模型配置 ====================
    use_knowledge_distillation: bool = False  # 是否使用知识蒸馏（False=纯训练，不加载教师）
    student_type: str = 'ekd_distill_model'
    student_pretrained: bool = True
    backbone_name: str = 'efficientnet_b0'
    feature_dim: int = 64
    teacher_feature_dim: int = 512
    
    # ==================== EKD 损失权重 ====================
    # 核心权重（基于 ICCV 2025 EKD 论文官方配置）
    lambda_nll: float = 1.0          # EDL NLL 损失（监督）
    lambda_evidence: float = 2.0     # 一阶矩蒸馏（期望概率对齐，核心）
    lambda_variance: float = 0.01    # 二阶矩蒸馏（Dirichlet 方差，微调）
    lambda_uncertainty: float = 0.01 # 不确定性蒸馏（认知/数据不确定性，微调）
    
    # 辅助权重（额外改进项）
    lambda_logits: float = 0.5       # Logits 蒸馏（KL 散度）
    lambda_feature: float = 0.2      # 特征蒸馏（MSE）
    lambda_calibration: float = 0.1  # 校准正则化（不确定性 - 准确率相关性）
    
    # ==================== 类别权重 ====================
    use_class_weights: bool = True
    class_weight_nature: float = 5.0
    class_weight_ai: float = 1.0
    
    # ==================== 温度参数 ====================
    temperature: float = 4.0
    evidence_temperature: float = 4.0
    
    # ==================== 训练超参数 ====================
    batch_size: int = 16
    num_epochs: int = 30
    learning_rate: float = 1e-4
    optimizer: str = "AdamW"
    weight_decay: float = 0.01
    
    # ==================== 数据加载 ====================
    input_size: Tuple[int, int] = (224, 224)
    num_workers: int = 8
    persistent_workers: bool = True
    pin_memory: bool = True
    prefetch_factor: int = 8
    dataset_type: str = 'mscocoai'
    num_classes: int = 2
    resample_per_epoch: bool = False
    use_paired_split: bool = False
    
    # ==================== DDA Mixup 增强 ====================
    disable_augmentation: bool = False
    augment_strength: str = 'dda'
    use_dda_mixup: bool = False
    dda_gpu_accelerated: bool = True
    dda_precompute_dct: bool = False
    dda_pixelmix_prob: float = 0.5
    dda_r_pixelmix: float = 0.5
    dda_r_pixelmix_min: float = 0.0
    dda_freqmix_prob: float = 0.5
    dda_r_freqmix: float = 0.5
    dda_r_freqmix_min: float = 0.0
    
    # ==================== 多尺度与 JPEG ====================
    use_multi_scale: bool = True
    multi_scale_down_range: Tuple[float, float] = (0.2, 1.0)
    multi_scale_up_range: Tuple[float, float] = (1.0, 3.5)
    use_jpeg_compression: bool = False
    jpeg_quality_json: Optional[str] = None
    
    # ==================== 域适应 ====================
    use_coco_domain_adaptation: bool = False
    coco2017_root: str = ''
    coco2017_num_per_epoch: int = 1000
    lambda_domain: float = 0.1
    
    # ==================== 梯度优化 ====================
    gradient_accumulation_steps: int = 4
    max_grad_norm: float = 1.0
    amp: bool = True
    compile: bool = True
    compile_mode: str = 'default'
    
    # ==================== 学习率调度 ====================
    warmup_epochs: int = 0
    use_cosine_annealing: bool = True
    cosine_eta_min: float = 1e-6
    
    # ==================== 正则化 ====================
    use_early_stopping: bool = False
    early_stopping_patience: int = 5
    early_stopping_min_delta: float = 0.001
    use_pcgrad: bool = True
    pcgrad_eps: float = 1e-8
    
    # ==================== 输出与日志 ====================
    save_dir: str = 'checkpoints/student/eff/ex3'
    save_freq: int = 5
    save_multiple_best: bool = True
    use_tensorboard: bool = True
    tensorboard_log_dir: Optional[str] = None
    
    # ==================== 评估指标 ====================
    metrics: Tuple[str, ...] = ('accuracy', 'ece', 'nll', 'brier_score')
    use_threshold_search: bool = True
    threshold_search_range: Tuple[float, float] = (0.2, 0.8)
    threshold_search_step: float = 0.05
    
    # ==================== 其他 ====================
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    seed: int = 42
    distributed: bool = False
    max_samples: Optional[int] = None
    
    @classmethod
    def from_args(cls) -> 'EKDDistillationConfig':
        """从命令行参数创建配置对象"""
        parser = argparse.ArgumentParser(
            description='EKD Evidence Knowledge Distillation Training',
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog="""
示例:
  python scripts/train_distillation.py --teacher_dino checkpoints/dino/best.pth \\
      --teacher_swin checkpoints/swin/best.pth --batch_size 16 --num_epochs 30
            """
        )
        
        # 辅助函数：添加布尔参数
        def add_bool_arg(name, default, help_text):
            parser.add_argument(f'--{name}', action='store_true', default=default, help=help_text)
            parser.add_argument(f'--no-{name}', action='store_false', dest=name, help=argparse.SUPPRESS)
        
        # 核心参数
        parser.add_argument('--teacher_dino', type=str, default=cls.teacher_dino_path)
        parser.add_argument('--teacher_swin', type=str, default=cls.teacher_swin_path)
        parser.add_argument('--dataset_root', type=str, default=cls.dataset_root)
        
        # 学生模型
        add_bool_arg('use_knowledge_distillation', cls.use_knowledge_distillation, '使用知识蒸馏')
        parser.add_argument('--student_type', type=str, default=cls.student_type,
                          choices=['ekd_distill_model', 'ekd_dual_teacher_distillation'])
        parser.add_argument('--student_pretrained', action='store_true', default=cls.student_pretrained)
        parser.add_argument('--backbone_name', type=str, default=cls.backbone_name)
        parser.add_argument('--feature_dim', type=int, default=cls.feature_dim)
        parser.add_argument('--teacher_feature_dim', type=int, default=cls.teacher_feature_dim)
        
        # EKD 损失权重
        for name in ['lambda_nll', 'lambda_evidence', 'lambda_logits', 'lambda_feature',
                     'lambda_variance', 'lambda_uncertainty', 'lambda_calibration']:
            parser.add_argument(f'--{name}', type=float, default=getattr(cls, name))
        
        # 类别权重
        parser.add_argument('--use_class_weights', type=str, default='true' if cls.use_class_weights else 'false',
                          choices=['true', 'false'])
        parser.add_argument('--class_weight_nature', type=float, default=cls.class_weight_nature)
        parser.add_argument('--class_weight_ai', type=float, default=cls.class_weight_ai)
        
        # 温度参数
        parser.add_argument('--temperature', type=float, default=cls.temperature)
        parser.add_argument('--evidence_temperature', type=float, default=cls.evidence_temperature)
        
        # 训练参数
        parser.add_argument('--batch_size', type=int, default=cls.batch_size)
        parser.add_argument('--num_epochs', type=int, default=cls.num_epochs)
        parser.add_argument('--learning_rate', type=float, default=cls.learning_rate)
        parser.add_argument('--optimizer', type=str, default=cls.optimizer, choices=['AdamW', 'SGD'])
        parser.add_argument('--weight_decay', type=float, default=cls.weight_decay)
        
        # 数据加载
        parser.add_argument('--input_size', type=int, nargs=2, default=list(cls.input_size), metavar=('H', 'W'))
        parser.add_argument('--num_workers', type=int, default=cls.num_workers)
        parser.add_argument('--persistent_workers', action='store_true', default=cls.persistent_workers)
        parser.add_argument('--pin_memory', action='store_true', default=cls.pin_memory)
        parser.add_argument('--prefetch_factor', type=int, default=cls.prefetch_factor)
        parser.add_argument('--dataset_type', type=str, default=cls.dataset_type,
                          choices=['folder', 'mscocoai', 'dda'])
        
        # DDA Mixup
        parser.add_argument('--disable_augmentation', action='store_true', default=cls.disable_augmentation)
        parser.add_argument('--augment_strength', type=str, default=cls.augment_strength,
                          choices=['light', 'medium', 'strong', 'dda'])
        add_bool_arg('use_dda_mixup', cls.use_dda_mixup, '启用 DDA Mixup')
        add_bool_arg('dda_gpu_accelerated', cls.dda_gpu_accelerated, 'GPU 加速 DDA')
        parser.add_argument('--dda_precompute_dct', action='store_true', default=cls.dda_precompute_dct)
        for name in ['dda_pixelmix_prob', 'dda_r_pixelmix', 'dda_r_pixelmix_min',
                     'dda_freqmix_prob', 'dda_r_freqmix', 'dda_r_freqmix_min']:
            parser.add_argument(f'--{name}', type=float, default=getattr(cls, name))
        
        # 多尺度与 JPEG
        add_bool_arg('use_multi_scale', cls.use_multi_scale, '使用多尺度缩放')
        parser.add_argument('--multi_scale_down_range', type=float, nargs=2, default=list(cls.multi_scale_down_range))
        parser.add_argument('--multi_scale_up_range', type=float, nargs=2, default=list(cls.multi_scale_up_range))
        add_bool_arg('use_jpeg_compression', cls.use_jpeg_compression, '使用 JPEG 压缩')
        parser.add_argument('--jpeg_quality_json', type=str, default=cls.jpeg_quality_json)
        
        # 域适应
        add_bool_arg('use_coco_domain_adaptation', cls.use_coco_domain_adaptation, '使用 COCO 域适应')
        parser.add_argument('--coco2017_root', type=str, default=cls.coco2017_root)
        parser.add_argument('--coco2017_num_per_epoch', type=int, default=cls.coco2017_num_per_epoch)
        parser.add_argument('--lambda_domain', type=float, default=cls.lambda_domain)
        
        # 梯度优化
        parser.add_argument('--gradient_accumulation_steps', type=int, default=cls.gradient_accumulation_steps)
        parser.add_argument('--max_grad_norm', type=float, default=cls.max_grad_norm)
        parser.add_argument('--amp', type=str, default='true' if cls.amp else 'false', choices=['true', 'false'])
        add_bool_arg('compile', cls.compile, '使用 torch.compile')
        parser.add_argument('--compile_mode', type=str, default=cls.compile_mode,
                          choices=['default', 'max-autotune-no-cudagraphs', 'reduce-overhead'])
        
        # 学习率调度
        parser.add_argument('--warmup_epochs', type=int, default=cls.warmup_epochs)
        add_bool_arg('use_cosine_annealing', cls.use_cosine_annealing, '使用余弦退火')
        parser.add_argument('--cosine_eta_min', type=float, default=cls.cosine_eta_min)
        
        # 正则化
        add_bool_arg('use_early_stopping', cls.use_early_stopping, '使用早停')
        parser.add_argument('--early_stopping_patience', type=int, default=cls.early_stopping_patience)
        parser.add_argument('--early_stopping_min_delta', type=float, default=cls.early_stopping_min_delta)
        add_bool_arg('use_pcgrad', cls.use_pcgrad, '使用 PCGrad')
        parser.add_argument('--pcgrad_eps', type=float, default=cls.pcgrad_eps)
        
        # 输出与日志
        parser.add_argument('--save_dir', type=str, default=cls.save_dir)
        parser.add_argument('--save_freq', type=int, default=cls.save_freq)
        add_bool_arg('save_multiple_best', cls.save_multiple_best, '保存多指标最佳模型')
        add_bool_arg('use_tensorboard', cls.use_tensorboard, '使用 TensorBoard')
        parser.add_argument('--tensorboard_log_dir', type=str, default=cls.tensorboard_log_dir)
        
        # 评估指标
        add_bool_arg('use_threshold_search', cls.use_threshold_search, '自动搜索阈值')
        parser.add_argument('--threshold_search_range', type=float, nargs=2, default=list(cls.threshold_search_range))
        parser.add_argument('--threshold_search_step', type=float, default=cls.threshold_search_step)
        
        # 其他
        parser.add_argument('--device', type=str, default=None, choices=['cuda', 'cpu'])
        parser.add_argument('--seed', type=int, default=cls.seed)
        add_bool_arg('distributed', cls.distributed, '分布式训练')
        parser.add_argument('--max_samples', type=int, default=cls.max_samples)
        
        args = parser.parse_args()
        
        # 自动检测设备
        if args.device is None:
            args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # 转换布尔值字符串
        def str_to_bool(s):
            return s.lower() == 'true'
        
        return cls(
            teacher_dino_path=args.teacher_dino,
            teacher_swin_path=args.teacher_swin,
            dataset_root=args.dataset_root,
            use_knowledge_distillation=args.use_knowledge_distillation,
            student_type=args.student_type,
            student_pretrained=args.student_pretrained,
            backbone_name=args.backbone_name,
            feature_dim=args.feature_dim,
            teacher_feature_dim=args.teacher_feature_dim,
            lambda_nll=args.lambda_nll,
            lambda_evidence=args.lambda_evidence,
            lambda_logits=args.lambda_logits,
            lambda_feature=args.lambda_feature,
            lambda_variance=args.lambda_variance,
            lambda_uncertainty=args.lambda_uncertainty,
            lambda_calibration=args.lambda_calibration,
            use_class_weights=str_to_bool(args.use_class_weights),
            class_weight_nature=args.class_weight_nature,
            class_weight_ai=args.class_weight_ai,
            temperature=args.temperature,
            evidence_temperature=args.evidence_temperature,
            batch_size=args.batch_size,
            num_epochs=args.num_epochs,
            learning_rate=args.learning_rate,
            optimizer=args.optimizer,
            weight_decay=args.weight_decay,
            input_size=tuple(args.input_size),
            num_workers=args.num_workers,
            persistent_workers=args.persistent_workers,
            pin_memory=args.pin_memory,
            prefetch_factor=args.prefetch_factor,
            dataset_type=args.dataset_type,
            disable_augmentation=args.disable_augmentation,
            augment_strength=args.augment_strength,
            use_dda_mixup=args.use_dda_mixup,
            dda_gpu_accelerated=args.dda_gpu_accelerated,
            dda_precompute_dct=args.dda_precompute_dct,
            dda_pixelmix_prob=args.dda_pixelmix_prob,
            dda_r_pixelmix=args.dda_r_pixelmix,
            dda_r_pixelmix_min=args.dda_r_pixelmix_min,
            dda_freqmix_prob=args.dda_freqmix_prob,
            dda_r_freqmix=args.dda_r_freqmix,
            dda_r_freqmix_min=args.dda_r_freqmix_min,
            use_multi_scale=args.use_multi_scale,
            multi_scale_down_range=tuple(args.multi_scale_down_range),
            multi_scale_up_range=tuple(args.multi_scale_up_range),
            use_jpeg_compression=args.use_jpeg_compression,
            jpeg_quality_json=args.jpeg_quality_json,
            use_coco_domain_adaptation=args.use_coco_domain_adaptation,
            coco2017_root=args.coco2017_root,
            coco2017_num_per_epoch=args.coco2017_num_per_epoch,
            lambda_domain=args.lambda_domain,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            max_grad_norm=args.max_grad_norm,
            amp=str_to_bool(args.amp),
            compile=args.compile,
            compile_mode=args.compile_mode,
            warmup_epochs=args.warmup_epochs,
            use_cosine_annealing=args.use_cosine_annealing,
            cosine_eta_min=args.cosine_eta_min,
            use_early_stopping=args.use_early_stopping,
            early_stopping_patience=args.early_stopping_patience,
            early_stopping_min_delta=args.early_stopping_min_delta,
            use_pcgrad=args.use_pcgrad,
            pcgrad_eps=args.pcgrad_eps,
            save_dir=args.save_dir,
            save_freq=args.save_freq,
            save_multiple_best=args.save_multiple_best,
            use_tensorboard=args.use_tensorboard,
            tensorboard_log_dir=args.tensorboard_log_dir,
            use_threshold_search=args.use_threshold_search,
            threshold_search_range=tuple(args.threshold_search_range),
            threshold_search_step=args.threshold_search_step,
            device=args.device,
            seed=args.seed,
            distributed=args.distributed,
            max_samples=args.max_samples,
        )
    
    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'EKDDistillationConfig':
        """从 YAML 文件加载配置"""
        import yaml
        
        with open(yaml_path, 'r', encoding='utf-8') as f:
            config_dict = yaml.load(f, Loader=yaml.FullLoader)
        
        # 转换 list 为 tuple
        tuple_fields = ['input_size', 'multi_scale_down_range', 'multi_scale_up_range',
                       'threshold_search_range', 'metrics']
        for field in tuple_fields:
            if field in config_dict and isinstance(config_dict[field], list):
                config_dict[field] = tuple(config_dict[field])
        
        return cls(**config_dict)
    
    def to_yaml(self, yaml_path: str):
        """保存配置到 YAML 文件"""
        import yaml
        
        config_dict = {k: v for k, v in self.__dict__.items() if not k.startswith('_')}
        for key, value in config_dict.items():
            if isinstance(value, tuple):
                config_dict[key] = list(value)
        
        with open(yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(config_dict, f, allow_unicode=True, default_flow_style=False)
    
    def get_save_dir(self) -> str:
        """获取保存目录"""
        return self.save_dir
    
    def validate(self) -> List[str]:
        """验证配置，返回错误列表"""
        errors = []
        
        if not os.path.exists(self.teacher_dino_path):
            errors.append(f"Dino 教师模型路径不存在：{self.teacher_dino_path}")
        if not os.path.exists(self.teacher_swin_path):
            errors.append(f"Swin 教师模型路径不存在：{self.teacher_swin_path}")
        if self.dataset_type == 'folder' and not os.path.exists(self.dataset_root):
            errors.append(f"数据集路径不存在：{self.dataset_root}")
        
        if self.lambda_nll < 0 or self.lambda_evidence < 0:
            errors.append("损失权重必须 >= 0")
        if self.temperature <= 0 or self.evidence_temperature <= 0:
            errors.append("温度参数必须 > 0")
        if self.batch_size <= 0 or self.learning_rate <= 0:
            errors.append("batch_size 和 learning_rate 必须 > 0")
        
        return errors


# 兼容性别名
EKDConfig = EKDDistillationConfig
