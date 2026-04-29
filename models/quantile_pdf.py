import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Any, Callable
from scipy import interpolate
from scipy.interpolate import PchipInterpolator, UnivariateSpline
from scipy.stats import norm
import warnings
warnings.filterwarnings('ignore')


class MonotonicSplineInterpolator:
    """
    单调样条插值器 - 用于将离散分位数转换为连续概率密度函数
    
    特点:
    1. 使用PCHIP插值保持单调性
    2. 确保CDF在[0, 1]范围内严格递增
    3. 支持从CDF反演计算任意分位数
    """
    
    def __init__(self, quantiles: List[float] = None, extrapolate: bool = True):
        """
        初始化单调样条插值器
        
        Parameters:
        -----------
        quantiles : 分位数列表，如 [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
        extrapolate : 是否允许外推
        """
        self.quantiles = quantiles
        self.extrapolate = extrapolate
        self._cdf_spline: Optional[PchipInterpolator] = None
        self._pdf_spline: Optional[Callable] = None
        self._inverse_cdf_spline: Optional[PchipInterpolator] = None
        self._x_min: float = -np.inf
        self._x_max: float = np.inf
        self._is_fitted: bool = False
        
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
        
        sort_idx = np.argsort(quantile_values)
        q_sorted = quantile_values[sort_idx]
        pred_sorted = predictions[sort_idx]
        
        if not np.all(np.diff(pred_sorted) >= 0):
            pred_sorted = self._enforce_monotonicity(pred_sorted, q_sorted)
        
        self._x_min = pred_sorted[0] - 3 * np.std(pred_sorted)
        self._x_max = pred_sorted[-1] + 3 * np.std(pred_sorted)
        
        q_extended = np.concatenate([[0.001], q_sorted, [0.999]])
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
        强制预测值保持单调性（如果原始预测违反单调性）
        
        使用相邻违反点的线性插值进行修正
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
    
    def cdf(self, x: np.ndarray) -> np.ndarray:
        """
        计算累积分布函数 P(X <= x)
        
        Parameters:
        -----------
        x : 要计算CDF的值
        
        Returns:
        --------
        cdf_values : CDF值 [0, 1]
        """
        if not self._is_fitted:
            raise ValueError("插值器尚未拟合，请先调用 fit() 方法")
        
        x = np.atleast_1d(x)
        
        cdf_values = self._cdf_spline(x)
        
        cdf_values = np.clip(cdf_values, 0.001, 0.999)
        
        return cdf_values.flatten()
    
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
        q = np.clip(q, 0.001, 0.999)
        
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
    """
    
    def __init__(self, quantiles: List[float] = None):
        self.quantiles = quantiles
        self._interpolators: Dict[int, MonotonicSplineInterpolator] = {}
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
        
        for idx in predictions_df.index:
            row_predictions = []
            for q in self.quantiles:
                col_name = f'q_{q}'
                if col_name in predictions_df.columns:
                    row_predictions.append(predictions_df.loc[idx, col_name])
            
            row_predictions = np.array(row_predictions)
            quantile_array = np.array(self.quantiles)
            
            interpolator = MonotonicSplineInterpolator(quantiles=self.quantiles)
            interpolator.fit(quantile_array, row_predictions)
            
            if isinstance(idx, int):
                self._interpolators[idx] = interpolator
            else:
                self._interpolators[len(self._interpolators)] = interpolator
        
        self._is_fitted = True
        return self
    
    def fit_single_sample(self, quantiles: List[float], predictions: np.ndarray) -> 'QuantilePDF':
        """
        拟合单一样本的概率密度函数
        
        Parameters:
        -----------
        quantiles : 分位数列表
        predictions : 对应的预测值
        
        Returns:
        --------
        self : 拟合后的对象
        """
        self.quantiles = sorted(quantiles)
        
        interpolator = MonotonicSplineInterpolator(quantiles=self.quantiles)
        interpolator.fit(np.array(self.quantiles), np.array(predictions))
        
        self._interpolators[0] = interpolator
        self._is_fitted = True
        
        return self
    
    def get_interpolator(self, sample_idx: int = 0) -> MonotonicSplineInterpolator:
        """获取指定样本的插值器"""
        if not self._is_fitted:
            raise ValueError("模型尚未拟合")
        
        if sample_idx not in self._interpolators:
            raise ValueError(f"样本索引 {sample_idx} 不存在")
        
        return self._interpolators[sample_idx]
    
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


def create_pdf_from_lightgbm(predictions_df: pd.DataFrame) -> List[QuantilePDF]:
    """
    从LightGBM的预测结果创建概率密度函数列表
    
    Parameters:
    -----------
    predictions_df : LightGBM输出的分位数预测DataFrame
    
    Returns:
    --------
    pdf_list : 每个样本的QuantilePDF对象列表
    """
    quantile_cols = [col for col in predictions_df.columns if col.startswith('q_')]
    quantiles = sorted([float(col.replace('q_', '')) for col in quantile_cols])
    
    pdf_list = []
    
    for idx in range(len(predictions_df)):
        predictions = []
        for q in quantiles:
            col_name = f'q_{q}'
            predictions.append(predictions_df.iloc[idx][col_name])
        
        pdf = QuantilePDF(quantiles=quantiles)
        pdf.fit_single_sample(quantiles, np.array(predictions))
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
