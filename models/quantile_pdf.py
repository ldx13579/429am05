import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Any, Callable
from scipy import interpolate
from scipy.interpolate import PchipInterpolator, UnivariateSpline
from scipy.stats import norm
import warnings
warnings.filterwarnings('ignore')


def isotonic_regression(y: np.ndarray, 
                         weights: Optional[np.ndarray] = None,
                         increasing: bool = True) -> np.ndarray:
    """
    保序回归 (Isotonic Regression) - 使用Pool Adjacent Violators Algorithm (PAVA)
    
    确保预测序列满足单调性约束，这是修正分位数预测单调性的标准方法。
    
    Parameters:
    -----------
    y : 输入序列
    weights : 权重，可选
    increasing : 是否要求递增
    
    Returns:
    --------
    y_iso : 保序回归后的序列
    """
    y = np.asarray(y, dtype=float).flatten()
    n = len(y)
    
    if n == 0:
        return y
    
    if weights is None:
        weights = np.ones(n, dtype=float)
    weights = np.asarray(weights, dtype=float).flatten()
    
    if not increasing:
        return -isotonic_regression(-y, weights, increasing=True)
    
    blocks = []
    for i in range(n):
        blocks.append({'mean': y[i], 'weight': weights[i], 'start': i, 'end': i})
    
    i = 0
    while i < len(blocks) - 1:
        if blocks[i]['mean'] > blocks[i + 1]['mean']:
            block1 = blocks[i]
            block2 = blocks[i + 1]
            
            total_weight = block1['weight'] + block2['weight']
            weighted_mean = (block1['mean'] * block1['weight'] + 
                            block2['mean'] * block2['weight']) / total_weight
            
            merged_block = {
                'mean': weighted_mean,
                'weight': total_weight,
                'start': block1['start'],
                'end': block2['end']
            }
            
            blocks = blocks[:i] + [merged_block] + blocks[i + 2:]
            
            if i > 0:
                i -= 1
        else:
            i += 1
    
    y_iso = np.zeros(n)
    for block in blocks:
        y_iso[block['start']:block['end'] + 1] = block['mean']
    
    return y_iso


def smooth_predictions(predictions: np.ndarray, 
                        quantiles: np.ndarray,
                        window_size: int = 3,
                        method: str = 'moving_average') -> np.ndarray:
    """
    多点平滑 - 使用滑动窗口平均或其他平滑方法
    
    Parameters:
    -----------
    predictions : 预测值数组
    quantiles : 对应的分位数（用于加权）
    window_size : 窗口大小
    method : 平滑方法 ('moving_average', 'weighted', 'savitzky_golay')
    
    Returns:
    --------
    smoothed : 平滑后的预测值
    """
    predictions = np.asarray(predictions).flatten()
    n = len(predictions)
    
    if n < window_size:
        return predictions
    
    if method == 'moving_average':
        smoothed = np.zeros(n)
        half_window = window_size // 2
        
        for i in range(n):
            start = max(0, i - half_window)
            end = min(n, i + half_window + 1)
            smoothed[i] = np.mean(predictions[start:end])
        
        return smoothed
    
    elif method == 'weighted':
        smoothed = np.zeros(n)
        half_window = window_size // 2
        
        for i in range(n):
            start = max(0, i - half_window)
            end = min(n, i + half_window + 1)
            window_indices = np.arange(start, end)
            
            distances = np.abs(window_indices - i)
            weights = 1.0 / (1.0 + distances)
            weights = weights / np.sum(weights)
            
            smoothed[i] = np.sum(predictions[start:end] * weights)
        
        return smoothed
    
    elif method == 'savitzky_golay':
        try:
            from scipy.signal import savgol_filter
            poly_order = min(2, window_size - 1)
            return savgol_filter(predictions, window_size, poly_order)
        except ImportError:
            return smooth_predictions(predictions, quantiles, window_size, 'weighted')
    
    else:
        return predictions


class MonotonicSplineInterpolator:
    """
    单调样条插值器 - 用于将离散分位数转换为连续概率密度函数
    
    特点:
    1. 使用PCHIP插值保持单调性
    2. 确保CDF在[0, 1]范围内严格递增
    3. 支持从CDF反演计算任意分位数
    4. 使用保序回归修正单调性违反
    5. 保留原始索引用于追溯
    """
    
    MONOTONICITY_METHODS = ['isotonic', 'smooth', 'hybrid', 'simple']
    PIT_EPS = 1e-6
    
    def __init__(self, quantiles: List[float] = None, extrapolate: bool = True,
                 monotonicity_method: str = 'isotonic',
                 smooth_window: int = 3,
                 original_index: Any = None):
        """
        初始化单调样条插值器
        
        Parameters:
        -----------
        quantiles : 分位数列表，如 [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
        extrapolate : 是否允许外推
        monotonicity_method : 单调性修正方法
            - 'isotonic': 保序回归 (推荐，全局最优)
            - 'smooth': 多点平滑
            - 'hybrid': 保序回归 + 平滑
            - 'simple': 简单相邻修正 (旧方法)
        smooth_window : 平滑窗口大小
        original_index : 原始索引，用于追溯非整数索引样本
        """
        self.quantiles = quantiles
        self.extrapolate = extrapolate
        self.monotonicity_method = monotonicity_method
        self.smooth_window = smooth_window
        self.original_index = original_index
        
        self._cdf_spline: Optional[PchipInterpolator] = None
        self._pdf_spline: Optional[Callable] = None
        self._inverse_cdf_spline: Optional[PchipInterpolator] = None
        self._x_min: float = -np.inf
        self._x_max: float = np.inf
        self._is_fitted: bool = False
        
        self._original_quantiles: Optional[np.ndarray] = None
        self._original_predictions: Optional[np.ndarray] = None
        self._sorted_indices: Optional[np.ndarray] = None
        self._monotonicity_corrected: bool = False
        self._correction_details: Dict = {}
    
    def fit(self, quantile_values: np.ndarray, predictions: np.ndarray) -> 'MonotonicSplineInterpolator':
        """
        拟合单调样条插值器
        
        Parameters:
        -----------
        quantile_values : 分位数点 [0.05, 0.1, ..., 0.95]
        predictions : 对应的预测值
        
        Returns:
        --------
        self : 拟合后的插值器
        """
        quantile_values = np.asarray(quantile_values).flatten()
        predictions = np.asarray(predictions).flatten()
        
        if len(quantile_values) != len(predictions):
            raise ValueError("分位数和预测值的长度必须相同")
        
        if len(quantile_values) < 3:
            raise ValueError("至少需要3个分位数点进行插值")
        
        self._original_quantiles = quantile_values.copy()
        self._original_predictions = predictions.copy()
        
        sort_idx = np.argsort(quantile_values)
        self._sorted_indices = sort_idx
        
        q_sorted = quantile_values[sort_idx]
        pred_sorted = predictions[sort_idx]
        
        if not np.all(np.diff(pred_sorted) >= 0):
            self._monotonicity_corrected = True
            pred_sorted = self._enforce_monotonicity(pred_sorted, q_sorted)
        
        pred_range = pred_sorted[-1] - pred_sorted[0]
        pred_std = np.std(pred_sorted)
        extension = max(pred_std, pred_range * 0.1)
        
        self._x_min = pred_sorted[0] - extension
        self._x_max = pred_sorted[-1] + extension
        
        q_extended = np.concatenate([[self.PIT_EPS], q_sorted, [1.0 - self.PIT_EPS]])
        pred_extended = np.concatenate([
            [self._x_min],
            pred_sorted,
            [self._x_max]
        ])
        
        self._cdf_spline = PchipInterpolator(pred_extended, q_extended, extrapolate=self.extrapolate)
        
        self._inverse_cdf_spline = PchipInterpolator(q_extended, pred_extended, extrapolate=self.extrapolate)
        
        def pdf_function(x: np.ndarray) -> np.ndarray:
            x = np.atleast_1d(x)
            pdf = np.zeros_like(x)
            
            valid_mask = (x >= self._x_min) & (x <= self._x_max)
            
            if np.any(valid_mask):
                x_valid = x[valid_mask]
                delta = 1e-5
                cdf_plus = self._cdf_spline(x_valid + delta)
                cdf_minus = self._cdf_spline(x_valid - delta)
                pdf[valid_mask] = (cdf_plus - cdf_minus) / (2 * delta)
                
                pdf[valid_mask] = np.maximum(pdf[valid_mask], 1e-10)
            
            return pdf
        
        self._pdf_spline = pdf_function
        
        self.quantiles = q_sorted.tolist()
        self._predictions = pred_sorted
        self._is_fitted = True
        
        return self
    
    def _enforce_monotonicity(self, predictions: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
        """
        强制预测值保持单调性
        
        根据选择的方法进行修正：
        - isotonic: 保序回归 (PAVA算法)
        - smooth: 多点平滑
        - hybrid: 保序回归 + 平滑
        - simple: 简单相邻修正
        
        Parameters:
        -----------
        predictions : 预测值数组（已按分位数排序）
        quantiles : 分位数数组
        
        Returns:
        --------
        corrected : 修正后的预测值
        """
        n = len(predictions)
        original = predictions.copy()
        
        violations = np.where(np.diff(predictions) < 0)[0]
        self._correction_details = {
            'original': original.tolist(),
            'violation_indices': violations.tolist(),
            'method': self.monotonicity_method
        }
        
        if len(violations) == 0:
            return predictions
        
        if self.monotonicity_method == 'isotonic':
            weights = np.ones(n)
            for i in range(n):
                if i > 0 and i < n - 1:
                    weights[i] = 1.0 + 0.5 * (quantiles[i] - quantiles[i-1]) + 0.5 * (quantiles[i+1] - quantiles[i])
                elif i == 0:
                    weights[i] = 1.0 + (quantiles[i+1] - quantiles[i])
                else:
                    weights[i] = 1.0 + (quantiles[i] - quantiles[i-1])
            
            corrected = isotonic_regression(predictions, weights=weights, increasing=True)
            
        elif self.monotonicity_method == 'smooth':
            corrected = smooth_predictions(
                predictions, quantiles, 
                window_size=self.smooth_window,
                method='weighted'
            )
            
            if not np.all(np.diff(corrected) >= 0):
                corrected = isotonic_regression(corrected, increasing=True)
        
        elif self.monotonicity_method == 'hybrid':
            corrected = isotonic_regression(predictions, increasing=True)
            corrected = smooth_predictions(
                corrected, quantiles,
                window_size=self.smooth_window,
                method='weighted'
            )
            if not np.all(np.diff(corrected) >= 0):
                corrected = isotonic_regression(corrected, increasing=True)
        
        else:
            corrected = self._simple_monotonicity_fix(predictions, quantiles)
        
        min_step = 1e-8 * np.maximum(np.abs(predictions).mean(), 1.0)
        for i in range(1, len(corrected)):
            if corrected[i] <= corrected[i-1]:
                corrected[i] = corrected[i-1] + min_step
        
        self._correction_details['corrected'] = corrected.tolist()
        self._correction_details['adjustment'] = (corrected - original).tolist()
        
        return corrected
    
    def _simple_monotonicity_fix(self, predictions: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
        """
        简单的单调性修正方法（旧方法，作为备选）
        """
        corrected = predictions.copy()
        
        for i in range(1, len(corrected)):
            if corrected[i] < corrected[i-1]:
                alpha = (quantiles[i] - quantiles[i-1]) / (quantiles[-1] - quantiles[0])
                correction = (corrected[i-1] - corrected[i]) * alpha
                corrected[i] = corrected[i-1] + 1e-6
                
                for j in range(i+1, len(corrected)):
                    if corrected[j] < corrected[i]:
                        corrected[j] = corrected[i] + (corrected[j] - corrected[i]) * 0.5
        
        return corrected
    
    def get_original_index(self) -> Any:
        """获取原始索引"""
        return self.original_index
    
    def get_correction_details(self) -> Dict:
        """获取单调性修正的详细信息"""
        return self._correction_details.copy()
    
    def was_monotonicity_corrected(self) -> bool:
        """检查是否进行了单调性修正"""
        return self._monotonicity_corrected
    
    def _boundary_stretch_cdf(self, cdf_value: float) -> float:
        """
        边界拉伸：确保CDF值严格在(PIT_EPS, 1-PIT_EPS)内
        
        使用线性拉伸将[0, 1]映射到[eps, 1-eps]
        """
        eps = self.PIT_EPS
        
        stretched = eps + cdf_value * (1 - 2 * eps)
        
        stretched = np.clip(stretched, eps, 1 - eps)
        
        return stretched
    
    def _boundary_stretch_ppf(self, q: float) -> float:
        """
        PPF的边界拉伸反向操作
        """
        eps = self.PIT_EPS
        q_clipped = np.clip(q, eps, 1 - eps)
        return (q_clipped - eps) / (1 - 2 * eps)
    
    def cdf(self, x: np.ndarray) -> np.ndarray:
        """
        计算累积分布函数 P(X <= x)
        
        加入边界拉伸确保PIT值严格在(0,1)内
        
        Parameters:
        -----------
        x : 要计算CDF的值
        
        Returns:
        --------
        cdf_values : CDF值 [PIT_EPS, 1-PIT_EPS]
        """
        if not self._is_fitted:
            raise ValueError("插值器尚未拟合，请先调用 fit() 方法")
        
        x = np.atleast_1d(x)
        
        cdf_values = self._cdf_spline(x)
        
        cdf_values = np.vectorize(self._boundary_stretch_cdf)(cdf_values)
        
        return np.asarray(cdf_values).flatten()
    
    def pdf(self, x: np.ndarray) -> np.ndarray:
        """
        计算概率密度函数
        
        Parameters:
        -----------
        x : 要计算PDF的值
        
        Returns:
        --------
        pdf_values : PDF值
        """
        if not self._is_fitted:
            raise ValueError("插值器尚未拟合，请先调用 fit() 方法")
        
        return self._pdf_spline(x).flatten()
    
    def ppf(self, q: np.ndarray) -> np.ndarray:
        """
        百分点函数（CDF的逆函数）- 计算分位数
        
        Parameters:
        -----------
        q : 分位数水平 [0, 1]
        
        Returns:
        --------
        quantile_values : 对应的分位数值
        """
        if not self._is_fitted:
            raise ValueError("插值器尚未拟合，请先调用 fit() 方法")
        
        q = np.atleast_1d(q)
        
        eps = self.PIT_EPS
        q = np.clip(q, eps, 1 - eps)
        
        return self._inverse_cdf_spline(q).flatten()
    
    def predict_quantile(self, q: float) -> float:
        """预测单个分位数"""
        return self.ppf([q])[0]
    
    def predict_interval(self, confidence_level: float) -> Tuple[float, float]:
        """
        计算任意置信水平的预测区间
        
        Parameters:
        -----------
        confidence_level : 置信水平，如 0.95 表示 95% 置信区间
        
        Returns:
        --------
        lower : 区间下界
        upper : 区间上界
        """
        alpha = (1 - confidence_level) / 2
        lower = self.ppf(alpha)
        upper = self.ppf(1 - alpha)
        return float(lower), float(upper)
    
    def calculate_probability(self, lower: float, upper: float) -> float:
        """
        计算 P(lower < X <= upper)
        
        Parameters:
        -----------
        lower : 下界
        upper : 上界
        
        Returns:
        --------
        probability : 概率值
        """
        cdf_upper = self.cdf(upper)
        cdf_lower = self.cdf(lower)
        return float(cdf_upper - cdf_lower)
    
    def get_distribution_summary(self) -> Dict:
        """
        获取分布摘要统计
        
        Returns:
        --------
        summary : 包含均值、中位数、标准差等的字典
        """
        if not self._is_fitted:
            raise ValueError("插值器尚未拟合")
        
        summary = {
            'median': float(self.ppf(0.5)),
            'q25': float(self.ppf(0.25)),
            'q75': float(self.ppf(0.75)),
            'q05': float(self.ppf(0.05)),
            'q95': float(self.ppf(0.95)),
            'iqr': float(self.ppf(0.75) - self.ppf(0.25)),
        }
        
        try:
            x_points = np.linspace(self._x_min, self._x_max, 1000)
            pdf_values = self.pdf(x_points)
            cdf_values = self.cdf(x_points)
            
            dx = x_points[1] - x_points[0]
            mean = np.sum(x_points * pdf_values * dx)
            var = np.sum((x_points - mean) ** 2 * pdf_values * dx)
            
            summary.update({
                'mean': float(mean),
                'std': float(np.sqrt(max(var, 0))),
                'x_min': float(self._x_min),
                'x_max': float(self._x_max)
            })
        except:
            pass
        
        return summary
    
    def plot_distribution(self, n_points: int = 1000) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        获取用于绘图的分布数据
        
        Parameters:
        -----------
        n_points : 采样点数
        
        Returns:
        --------
        x : x值
        pdf : 概率密度
        cdf : 累积分布
        """
        if not self._is_fitted:
            raise ValueError("插值器尚未拟合")
        
        x = np.linspace(self._x_min, self._x_max, n_points)
        pdf = self.pdf(x)
        cdf = self.cdf(x)
        
        return x, pdf, cdf


class QuantilePDF:
    """
    分位数概率密度预测类
    
    将LightGBM输出的多个分位数转换为连续概率密度函数，
    支持：
    1. 任意置信水平的预测区间
    2. 概率密度和累积分布函数计算
    3. 概率校准
    4. 原始索引追溯
    """
    
    def __init__(self, quantiles: List[float] = None,
                 monotonicity_method: str = 'isotonic',
                 smooth_window: int = 3):
        self.quantiles = quantiles
        self.monotonicity_method = monotonicity_method
        self.smooth_window = smooth_window
        self._interpolators: Dict[int, MonotonicSplineInterpolator] = {}
        self._index_mapping: Dict[int, Any] = {}
        self._original_to_internal: Dict[Any, int] = {}
        self._is_fitted: bool = False
        
    def fit_from_predictions(self, predictions_df: pd.DataFrame) -> 'QuantilePDF':
        """
        从DataFrame格式的预测结果拟合
        
        Parameters:
        -----------
        predictions_df : 包含分位数预测的DataFrame，列名如 'q_0.05', 'q_0.1' 等
        
        Returns:
        --------
        self : 拟合后的对象
        """
        quantile_cols = [col for col in predictions_df.columns if col.startswith('q_')]
        
        if not quantile_cols:
            raise ValueError("DataFrame中没有找到分位列 (q_xxx 格式)")
        
        quantiles = [float(col.replace('q_', '')) for col in quantile_cols]
        self.quantiles = sorted(quantiles)
        
        internal_idx = 0
        for idx in predictions_df.index:
            row_predictions = []
            for q in self.quantiles:
                col_name = f'q_{q}'
                if col_name in predictions_df.columns:
                    row_predictions.append(predictions_df.loc[idx, col_name])
            
            row_predictions = np.array(row_predictions)
            quantile_array = np.array(self.quantiles)
            
            interpolator = MonotonicSplineInterpolator(
                quantiles=self.quantiles,
                monotonicity_method=self.monotonicity_method,
                smooth_window=self.smooth_window,
                original_index=idx
            )
            interpolator.fit(quantile_array, row_predictions)
            
            self._interpolators[internal_idx] = interpolator
            self._index_mapping[internal_idx] = idx
            self._original_to_internal[idx] = internal_idx
            internal_idx += 1
        
        self._is_fitted = True
        return self
    
    def fit_single_sample(self, quantiles: List[float], 
                          predictions: np.ndarray,
                          original_index: Any = None) -> 'QuantilePDF':
        """
        拟合单一样本的概率密度函数
        
        Parameters:
        -----------
        quantiles : 分位数列表
        predictions : 对应的预测值
        original_index : 原始索引，用于追溯
        
        Returns:
        --------
        self : 拟合后的对象
        """
        self.quantiles = sorted(quantiles)
        
        interpolator = MonotonicSplineInterpolator(
            quantiles=self.quantiles,
            monotonicity_method=self.monotonicity_method,
            smooth_window=self.smooth_window,
            original_index=original_index
        )
        interpolator.fit(np.array(self.quantiles), np.array(predictions))
        
        self._interpolators[0] = interpolator
        self._index_mapping[0] = original_index
        if original_index is not None:
            self._original_to_internal[original_index] = 0
        self._is_fitted = True
        
        return self
    
    def get_interpolator(self, sample_idx: int = 0) -> MonotonicSplineInterpolator:
        """获取指定样本的插值器"""
        if not self._is_fitted:
            raise ValueError("模型尚未拟合")
        
        if sample_idx not in self._interpolators:
            raise ValueError(f"样本索引 {sample_idx} 不存在")
        
        return self._interpolators[sample_idx]
    
    def get_interpolator_by_original_index(self, original_index: Any) -> MonotonicSplineInterpolator:
        """通过原始索引获取插值器"""
        if not self._is_fitted:
            raise ValueError("模型尚未拟合")
        
        if original_index not in self._original_to_internal:
            raise ValueError(f"原始索引 {original_index} 不存在")
        
        internal_idx = self._original_to_internal[original_index]
        return self._interpolators[internal_idx]
    
    def get_original_index(self, internal_idx: int) -> Any:
        """获取内部索引对应的原始索引"""
        return self._index_mapping.get(internal_idx)
    
    def get_internal_index(self, original_index: Any) -> Optional[int]:
        """获取原始索引对应的内部索引"""
        return self._original_to_internal.get(original_index)
    
    def get_index_mapping(self) -> Dict[int, Any]:
        """获取完整的索引映射"""
        return self._index_mapping.copy()
    
    def has_original_index(self, original_index: Any) -> bool:
        """检查是否存在指定的原始索引"""
        return original_index in self._original_to_internal
    
    def predict_interval(self, confidence_level: float, sample_idx: int = 0) -> Tuple[float, float]:
        """
        预测任意置信水平的区间
        
        Parameters:
        -----------
        confidence_level : 置信水平 (0-1)
        sample_idx : 样本索引
        
        Returns:
        --------
        lower, upper : 区间上下界
        """
        interpolator = self.get_interpolator(sample_idx)
        return interpolator.predict_interval(confidence_level)
    
    def predict_all_intervals(self, confidence_levels: List[float], 
                                sample_idx: int = 0) -> Dict[float, Tuple[float, float]]:
        """
        预测多个置信水平的区间
        
        Parameters:
        -----------
        confidence_levels : 置信水平列表
        sample_idx : 样本索引
        
        Returns:
        --------
        intervals : 置信水平到区间的映射
        """
        intervals = {}
        for cl in confidence_levels:
            intervals[cl] = self.predict_interval(cl, sample_idx)
        return intervals
    
    def calculate_cdf(self, x: float, sample_idx: int = 0) -> float:
        """计算CDF"""
        interpolator = self.get_interpolator(sample_idx)
        return float(interpolator.cdf([x])[0])
    
    def calculate_pdf(self, x: float, sample_idx: int = 0) -> float:
        """计算PDF"""
        interpolator = self.get_interpolator(sample_idx)
        return float(interpolator.pdf([x])[0])
    
    def get_distribution_summary(self, sample_idx: int = 0) -> Dict:
        """获取分布摘要"""
        interpolator = self.get_interpolator(sample_idx)
        return interpolator.get_distribution_summary()


def create_pdf_from_lightgbm(predictions_df: pd.DataFrame,
                              monotonicity_method: str = 'isotonic',
                              smooth_window: int = 3) -> List[QuantilePDF]:
    """
    从LightGBM的预测结果创建概率密度函数列表
    
    Parameters:
    -----------
    predictions_df : LightGBM输出的分位数预测DataFrame
    monotonicity_method : 单调性修正方法
        - 'isotonic': 保序回归 (推荐，全局最优)
        - 'smooth': 多点平滑
        - 'hybrid': 保序回归 + 平滑
        - 'simple': 简单相邻修正 (旧方法)
    smooth_window : 平滑窗口大小
    
    Returns:
    --------
    pdf_list : 每个样本的QuantilePDF对象列表
    """
    quantile_cols = [col for col in predictions_df.columns if col.startswith('q_')]
    quantiles = sorted([float(col.replace('q_', '')) for col in quantile_cols])
    
    pdf_list = []
    
    for original_idx in predictions_df.index:
        predictions = []
        for q in quantiles:
            col_name = f'q_{q}'
            predictions.append(predictions_df.loc[original_idx, col_name])
        
        pdf = QuantilePDF(
            quantiles=quantiles,
            monotonicity_method=monotonicity_method,
            smooth_window=smooth_window
        )
        pdf.fit_single_sample(quantiles, np.array(predictions), original_index=original_idx)
        pdf_list.append(pdf)
    
    return pdf_list


def batch_predict_intervals(pdf_list: List[QuantilePDF], 
                             confidence_level: float) -> np.ndarray:
    """
    批量预测所有样本的区间
    
    Parameters:
    -----------
    pdf_list : QuantilePDF对象列表
    confidence_level : 置信水平
    
    Returns:
    --------
    intervals : shape (n_samples, 2) 的数组，每行是 [lower, upper]
    """
    intervals = []
    for pdf in pdf_list:
        lower, upper = pdf.predict_interval(confidence_level)
        intervals.append([lower, upper])
    return np.array(intervals)


if __name__ == "__main__":
    print("=" * 60)
    print("单调样条插值和概率密度函数测试")
    print("=" * 60)
    
    np.random.seed(42)
    
    print("\n1. 测试单样本插值:")
    
    quantiles = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
    
    base_value = 100
    predictions = np.array([
        base_value - 30,
        base_value - 25,
        base_value - 15,
        base_value,
        base_value + 15,
        base_value + 25,
        base_value + 30
    ])
    
    print(f"   分位数: {quantiles}")
    print(f"   预测值: {predictions}")
    
    pdf = QuantilePDF(quantiles=quantiles)
    pdf.fit_single_sample(quantiles, predictions)
    
    print("\n2. 测试任意置信水平区间预测:")
    for cl in [0.5, 0.8, 0.9, 0.95, 0.99]:
        lower, upper = pdf.predict_interval(cl)
        print(f"   {cl*100:.0f}% 置信区间: [{lower:.2f}, {upper:.2f}]")
    
    print("\n3. 测试CDF和PDF计算:")
    test_values = [70, 85, 100, 115, 130]
    for x in test_values:
        cdf_val = pdf.calculate_cdf(x)
        pdf_val = pdf.calculate_pdf(x)
        print(f"   x={x}: CDF={cdf_val:.4f}, PDF={pdf_val:.6f}")
    
    print("\n4. 测试分布摘要:")
    summary = pdf.get_distribution_summary()
    for key, value in summary.items():
        print(f"   {key}: {value:.4f}")
    
    print("\n5. 测试从DataFrame拟合:")
    
    n_samples = 5
    test_data = []
    for i in range(n_samples):
        base = 100 + i * 10
        row = {
            'q_0.05': base - 30 - i * 2,
            'q_0.1': base - 25 - i * 2,
            'q_0.25': base - 15 - i,
            'q_0.5': base,
            'q_0.75': base + 15 + i,
            'q_0.9': base + 25 + i * 2,
            'q_0.95': base + 30 + i * 2
        }
        test_data.append(row)
    
    test_df = pd.DataFrame(test_data)
    print(f"   测试DataFrame:\n{test_df}")
    
    pdf_list = create_pdf_from_lightgbm(test_df)
    print(f"\n   创建了 {len(pdf_list)} 个PDF对象")
    
    for i, pdf_obj in enumerate(pdf_list[:2]):
        lower, upper = pdf_obj.predict_interval(0.9)
        print(f"   样本 {i}: 90% 区间 = [{lower:.2f}, {upper:.2f}]")
    
    print("\n" + "=" * 60)
    print("测试完成!")
    print("=" * 60)
