from collections import deque
from typing import Optional, Tuple, List, Dict, Literal
from enum import Enum
import math


class Mode(Enum):
    """早停模式枚举"""
    MIN = 'min'
    MAX = 'max'


class ParetoEarlyStopping:
    """
    基于 Pareto 前沿的多目标早停策略
    
    核心思想:
    1. 将多指标优化视为多目标优化问题
    2. 使用 Pareto 前沿判断是否继续训练
    3. 当新的解被现有 Pareto 前沿支配时，计数器 +1
    4. 当计数器超过 patience 时触发早停
    
    优势:
    - 自动平衡多个指标的权衡 (trade-off)
    - 不需要手动设置指标权重
    - 能够捕捉真正的"最优"模型
    """
    
    # 默认监控的指标及其方向 (True=越高越好，False=越低越好)
    DEFAULT_METRICS = {
        'auc': True,              # AUC 越高越好
        'f1': True,               # F1 越高越好
        'balanced_acc': True,     # Balanced Acc 越高越好
        'val_loss': False,        # Loss 越低越好
    }
    
    # 默认指标权重 (用于计算综合评分作为辅助参考)
    DEFAULT_WEIGHTS = {
        'auc': 0.35,
        'f1': 0.30,
        'balanced_acc': 0.25,
        'val_loss': 0.10,
    }
    
    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 0.001,
        verbose: bool = False,
        min_epochs: int = 5,
        # Pareto 前沿配置
        monitor_metrics: Optional[List[str]] = None,
        use_pareto_frontier: bool = True,
        # 综合评分配置 (辅助判断)
        use_composite_score: bool = True,
        metric_weights: Optional[Dict[str, float]] = None,
        # 趋势预测配置
        use_trend_prediction: bool = True,
        trend_window: int = 3,
        trend_threshold: float = -0.005,
        # 自适应阈值配置
        use_adaptive_threshold: bool = True,
        threshold_decay: float = 0.98,
    ):
        """
        初始化 Pareto 早停
        
        Args:
            patience: 早停耐心值 (允许连续多少个 epoch 没有 Pareto 改善)
            min_delta: 最小改善阈值 (用于判断单指标是否改善)
            verbose: 是否打印详细信息
            min_epochs: 最小训练 epoch 数 (达到此值前不触发早停)
            
            monitor_metrics: 要监控的指标列表，默认 ['auc', 'f1', 'balanced_acc', 'val_loss']
            use_pareto_frontier: 是否使用 Pareto 前沿判断 (推荐 True)
            
            use_composite_score: 是否使用综合评分作为辅助判断
            metric_weights: 指标权重配置，默认使用 DEFAULT_WEIGHTS
            
            use_trend_prediction: 是否使用趋势预测
            trend_window: 趋势预测窗口大小 (使用最近 N 个 epoch)
            trend_threshold: 趋势斜率阈值 (低于此值视为下降趋势)
            
            use_adaptive_threshold: 是否使用自适应阈值
            threshold_decay: 阈值衰减率 (每 epoch 乘以该值)
        """
        # 基础参数验证
        if patience < 0:
            raise ValueError(f"patience must be non-negative, got {patience}")
        if min_delta < 0:
            raise ValueError(f"min_delta must be non-negative, got {min_delta}")
        
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.min_epochs = min_epochs
        
        # Pareto 前沿配置
        self.monitor_metrics = monitor_metrics or list(self.DEFAULT_METRICS.keys())
        self.use_pareto_frontier = use_pareto_frontier
        self.metric_directions = {
            k: v for k, v in self.DEFAULT_METRICS.items() 
            if k in self.monitor_metrics
        }
        
        # 综合评分配置
        self.use_composite_score = use_composite_score
        self.metric_weights = metric_weights or {
            k: v for k, v in self.DEFAULT_WEIGHTS.items() 
            if k in self.monitor_metrics
        }
        # 归一化权重
        total_weight = sum(self.metric_weights.values())
        if total_weight > 0:
            self.metric_weights = {k: v / total_weight for k, v in self.metric_weights.items()}
        
        # 趋势预测配置
        self.use_trend_prediction = use_trend_prediction
        self.trend_window = trend_window
        self.trend_threshold = trend_threshold
        self.recent_scores = deque(maxlen=trend_window)
        
        # 自适应阈值配置
        self.use_adaptive_threshold = use_adaptive_threshold
        self.base_min_delta = min_delta
        self.threshold_decay = threshold_decay
        self.current_min_delta = min_delta
        
        # 状态变量
        self.pareto_frontier: List[Dict] = []  # Pareto 最优解列表
        self.counter = 0
        self.best_epoch: Optional[int] = None
        self.best_score: Optional[float] = None
        self.best_metrics: Optional[Dict[str, float]] = None
        self.early_stop = False
        self.save_model = False
        
        # 历史记录
        self.metrics_history = deque(maxlen=patience + 10)
        self.score_history = deque(maxlen=patience + 10)
        
        # 容错计数器
        self.tolerance_count = 2
        self.consecutive_deteriorations = 0
    
    def _is_better(self, value1: float, value2: float, higher_is_better: bool = True) -> bool:
        """
        判断 value1 是否优于 value2
        
        Args:
            value1: 当前值
            value2: 参考值
            higher_is_better: True=越高越好，False=越低越好
        
        Returns:
            value1 是否优于 value2
        """
        if higher_is_better:
            return value1 > value2 + self.current_min_delta
        else:
            return value1 < value2 - self.current_min_delta
    
    def _is_dominated(self, new_metrics: Dict[str, float], existing_metrics: Dict[str, float]) -> bool:
        """
        判断 new_metrics 是否被 existing_metrics 支配
        
        支配定义：existing 在所有指标上都不差于 new，且至少一个指标严格更好
        
        Args:
            new_metrics: 新的指标字典
            existing_metrics: 现有的指标字典
        
        Returns:
            new_metrics 是否被支配
        """
        at_least_one_strictly_better = False
        
        for metric in self.monitor_metrics:
            new_val = new_metrics.get(metric)
            existing_val = existing_metrics.get(metric)
            
            if new_val is None or existing_val is None:
                continue
            
            higher_is_better = self.metric_directions.get(metric, True)
            
            # existing 在该指标上比 new 差
            if higher_is_better:
                if existing_val < new_val - self.current_min_delta:
                    return False  # existing 更差，不支配
            else:
                if existing_val > new_val + self.current_min_delta:
                    return False  # existing 更差，不支配
            
            # existing 在该指标上比 new 严格更好
            if higher_is_better:
                if existing_val > new_val + self.current_min_delta:
                    at_least_one_strictly_better = True
            else:
                if existing_val < new_val - self.current_min_delta:
                    at_least_one_strictly_better = True
        
        return at_least_one_strictly_better
    
    def update_pareto_frontier(self, metrics: Dict[str, float], epoch: int) -> bool:
        """
        更新 Pareto 前沿
        
        Args:
            metrics: 当前 epoch 的指标字典
            epoch: 当前 epoch
        
        Returns:
            是否为新的 Pareto 最优解
        """
        # 检查是否被现有前沿支配
        for existing in self.pareto_frontier:
            if self._is_dominated(metrics, existing['metrics']):
                if self.verbose:
                    print(f"Epoch {epoch}: 被 Pareto 前沿支配 (epoch {existing['epoch']})")
                return False
        
        # 是新的 Pareto 最优解，移除被它支配的旧解
        self.pareto_frontier = [
            p for p in self.pareto_frontier
            if not self._is_dominated(p['metrics'], metrics)
        ]
        
        # 添加到前沿
        self.pareto_frontier.append({
            'metrics': metrics,
            'epoch': epoch,
            'score': self._calculate_composite_score(metrics)
        })
        
        if self.verbose:
            print(f"Epoch {epoch}: ✨ 新的 Pareto 最优解！前沿大小：{len(self.pareto_frontier)}")
        
        return True
    
    def _calculate_composite_score(self, metrics: Dict[str, float]) -> float:
        """
        计算综合评分 (辅助判断)
        
        Args:
            metrics: 指标字典
        
        Returns:
            综合评分
        """
        if not self.use_composite_score:
            return 0.0
        
        score = 0.0
        for metric, weight in self.metric_weights.items():
            value = metrics.get(metric)
            if value is None:
                continue
            
            # Loss 需要特殊处理 (越低越好 → 转换为越高越好)
            if metric == 'val_loss':
                # 归一化到 [0, 1]
                normalized_value = 1.0 / (1.0 + value)
            else:
                normalized_value = value
            
            score += weight * normalized_value
        
        return score
    
    def predict_trend(self) -> Tuple[str, float]:
        """
        使用线性回归预测趋势
        
        Returns:
            (趋势方向，斜率)
            - 'improving': 斜率 > 0.005
            - 'plateau': -0.005 <= 斜率 <= 0.005
            - 'declining': 斜率 < -0.005
        """
        if not self.use_trend_prediction or len(self.recent_scores) < 2:
            return 'unknown', 0.0
        
        # 简单线性回归
        n = len(self.recent_scores)
        x_mean = (n - 1) / 2
        y_mean = sum(self.recent_scores) / n
        
        numerator = sum(
            (i - x_mean) * (score - y_mean) 
            for i, score in enumerate(self.recent_scores)
        )
        denominator = sum((i - x_mean) ** 2 for i in range(n))
        
        slope = numerator / denominator if denominator != 0 else 0.0
        
        if slope > 0.005:
            return 'improving', slope
        elif slope < -0.005:
            return 'declining', slope
        else:
            return 'plateau', slope
    
    def get_adaptive_threshold(self, epoch: int) -> float:
        """
        根据训练阶段动态调整阈值
        
        Args:
            epoch: 当前 epoch
        
        Returns:
            自适应阈值
        """
        if not self.use_adaptive_threshold:
            return self.base_min_delta
        
        # 基础衰减
        threshold = self.base_min_delta * (self.threshold_decay ** epoch)
        
        # 阶段调整
        if epoch < 5:
            # 早期放宽 2 倍
            threshold *= 2.0
        elif epoch > 15:
            # 后期收紧 30%
            threshold *= 0.7
        
        return max(threshold, 1e-6)  # 避免过小
    
    def __call__(
        self,
        metrics: Dict[str, float],
        epoch: int,
        check_only: bool = False
    ) -> Tuple[bool, bool]:
        """
        在每个 epoch 结束时调用
        
        Args:
            metrics: 指标字典，必须包含 monitor_metrics 中的所有指标
            epoch: 当前 epoch
            check_only: 如果 True，只检查不更新状态
        
        Returns:
            (should_stop, should_save_model)
        """
        # 更新自适应阈值
        self.current_min_delta = self.get_adaptive_threshold(epoch)
        
        # 验证指标完整性
        for metric in self.monitor_metrics:
            if metric not in metrics:
                raise ValueError(f"Missing metric: {metric}")
        
        # 计算综合评分
        current_score = self._calculate_composite_score(metrics)
        
        # 更新历史记录
        self.metrics_history.append(metrics)
        self.score_history.append(current_score)
        if self.use_trend_prediction:
            self.recent_scores.append(current_score)
        
        if check_only:
            return self.early_stop, self.save_model
        
        # 首次调用，初始化最佳值
        if self.best_metrics is None:
            self.best_metrics = metrics.copy()
            self.best_score = current_score
            self.best_epoch = epoch
            self.save_model = True
            self.pareto_frontier.append({
                'metrics': metrics.copy(),
                'epoch': epoch,
                'score': current_score
            })
            
            if self.verbose:
                print(f"Epoch {epoch}: 初始化最佳模型")
                print(f"  Metrics: {metrics}")
                print(f"  Score: {current_score:.6f}")
            
            return False, True
        
        # 1. Pareto 前沿判断
        is_pareto_optimal = False
        if self.use_pareto_frontier:
            is_pareto_optimal = self.update_pareto_frontier(metrics, epoch)
        
        # 2. 综合评分判断
        score_improved = current_score > self.best_score + self.current_min_delta
        
        # 3. 趋势预测
        trend_direction, trend_slope = 'unknown', 0.0
        if self.use_trend_prediction and len(self.recent_scores) >= self.trend_window:
            trend_direction, trend_slope = self.predict_trend()
        
        # 决策逻辑
        if is_pareto_optimal or score_improved:
            # 有改善，重置计数器
            self.best_metrics = metrics.copy()
            self.best_score = current_score
            self.best_epoch = epoch
            self.counter = 0
            self.consecutive_deteriorations = 0
            self.save_model = True
            
            if self.verbose:
                print(f"Epoch {epoch}: ✅ 改善")
                print(f"  Pareto Optimal: {is_pareto_optimal}")
                print(f"  Score Improved: {score_improved} ({current_score:.6f} vs {self.best_score:.6f})")
                print(f"  Trend: {trend_direction} (slope={trend_slope:.6f})")
            
            return False, True
        
        # 没有改善
        self.save_model = False
        self.consecutive_deteriorations += 1
        
        if self.consecutive_deteriorations >= self.tolerance_count:
            self.counter += 1
            self.consecutive_deteriorations = 0
        
        # 检查趋势
        if self.use_trend_prediction and trend_direction == 'declining':
            # 下降趋势，额外增加计数器
            self.counter += 1
            if self.verbose:
                print(f"Epoch {epoch}: ⚠️ 下降趋势 (slope={trend_slope:.6f})")
        
        # 检查是否触发早停
        should_stop = (
            self.counter >= self.patience and 
            epoch >= self.min_epochs
        )
        
        if should_stop:
            self.early_stop = True
            if self.verbose:
                print(f"Epoch {epoch}: 🛑 触发早停!")
                print(f"  最佳 epoch: {self.best_epoch}")
                print(f"  最佳 Score: {self.best_score:.6f}")
                print(f"  Pareto 前沿大小：{len(self.pareto_frontier)}")
                print(f"  计数器：{self.counter}/{self.patience}")
        
        return should_stop, self.save_model
    
    def reset(self) -> None:
        """重置早停状态"""
        self.pareto_frontier = []
        self.counter = 0
        self.best_epoch = None
        self.best_score = None
        self.best_metrics = None
        self.early_stop = False
        self.save_model = False
        self.metrics_history.clear()
        self.score_history.clear()
        self.recent_scores.clear()
        self.consecutive_deteriorations = 0
        self.current_min_delta = self.base_min_delta
    
    def get_best_epoch(self) -> Optional[int]:
        """获取最佳 epoch"""
        return self.best_epoch
    
    def get_best_score(self) -> Optional[float]:
        """获取最佳综合评分"""
        return self.best_score
    
    def get_pareto_frontier_size(self) -> int:
        """获取 Pareto 前沿大小"""
        return len(self.pareto_frontier)
    
    def get_pareto_frontier(self) -> List[Dict]:
        """获取 Pareto 前沿"""
        return self.pareto_frontier.copy()


# 向后兼容的别名
EarlyStopping = ParetoEarlyStopping
