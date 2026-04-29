import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Any, Callable
from scipy import stats
from scipy.optimize import minimize
import warnings
warnings.filterwarnings('ignore')

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))


def isotonic_regression_single(y: np.ndarray, weights: Optional[np.ndarray] = None) -> np.ndarray:
    """
    单样本保序回归 - 使用Pool Adjacent Violators Algorithm (PAVA)
    
    用于修正分位数预测的单调性违反。
    
    Parameters:
    -----------
    y : 输入序列
    weights : 权重，可选
    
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


def validate_and_correct_quantiles(quantile_preds: np.ndarray, 
                                     quantiles: np.ndarray,
                                     method: str = 'isotonic',
                                     raise_on_violation: bool = False) -> Tuple[np.ndarray, Dict]:
    """
    验证并修正分位数预测的单调性
    
    Parameters:
    -----------
    quantile_preds : 分位数预测值数组，按分位数顺序排列
    quantiles : 对应的分位数水平
    method : 修正方法 ('isotonic', 'clip', 'none')
    raise_on_violation : 检测到违反时是否抛出异常
    
    Returns:
    --------
    corrected_preds : 修正后的预测值
    validation_report : 验证报告
    """
    quantile_preds = np.asarray(quantile_preds).flatten()
    quantiles = np.asarray(quantiles).flatten()
    
    if len(quantile_preds) != len(quantiles):
        raise ValueError("分位数预测值和分位数水平的长度必须相同")
    
    sort_idx = np.argsort(quantiles)
    q_sorted = quantiles[sort_idx]
    preds_sorted = quantile_preds[sort_idx]
    
    violations = np.where(np.diff(preds_sorted) < 0)[0]
    n_violations = len(violations)
    
    report = {
        'original_preds': quantile_preds.tolist(),
        'sorted_quantiles': q_sorted.tolist(),
        'sorted_preds': preds_sorted.tolist(),
        'violation_indices': violations.tolist(),
        'n_violations': n_violations,
        'is_monotonic': n_violations == 0,
        'correction_method': method,
        'was_corrected': False
    }
    
    if n_violations == 0:
        return preds_sorted, report
    
    if raise_on_violation:
        raise ValueError(f"检测到 {n_violations} 个单调性违反点: {violations}")
    
    report['was_corrected'] = True
    
    if method == 'isotonic':
        weights = np.ones(len(preds_sorted))
        for i in range(len(preds_sorted)):
            if i > 0 and i < len(preds_sorted) - 1:
                weights[i] = 1.0 + 0.5 * (q_sorted[i] - q_sorted[i-1]) + 0.5 * (q_sorted[i+1] - q_sorted[i])
            elif i == 0:
                weights[i] = 1.0 + (q_sorted[i+1] - q_sorted[i])
            else:
                weights[i] = 1.0 + (q_sorted[i] - q_sorted[i-1])
        
        corrected = isotonic_regression_single(preds_sorted, weights)
        
        min_step = 1e-8 * np.maximum(np.abs(preds_sorted).mean(), 1.0)
        for i in range(1, len(corrected)):
            if corrected[i] <= corrected[i-1]:
                corrected[i] = corrected[i-1] + min_step
        
        report['correction_applied'] = 'isotonic_regression'
        
    elif method == 'clip':
        corrected = preds_sorted.copy()
        for i in range(1, len(corrected)):
            if corrected[i] < corrected[i-1]:
                corrected[i] = corrected[i-1] + 1e-10
        report['correction_applied'] = 'clipping'
        
    else:
        corrected = preds_sorted
        report['correction_applied'] = 'none'
    
    report['corrected_preds'] = corrected.tolist()
    
    return corrected, report


def sort_quantile_dict(quantile_predictions: Dict[float, np.ndarray],
                        quantiles: List[float]) -> Tuple[List[float], Dict[float, np.ndarray]]:
    """
    对分位数预测字典进行排序
    
    Parameters:
    -----------
    quantile_predictions : 分位数预测字典 {分位数: 预测值数组}
    quantiles : 分位数列表
    
    Returns:
    --------
    sorted_quantiles : 排序后的分位数列表
    sorted_predictions : 排序后的预测字典
    """
    sorted_quantiles = sorted(quantiles)
    
    sorted_predictions = {}
    for q in sorted_quantiles:
        if q in quantile_predictions:
            sorted_predictions[q] = quantile_predictions[q]
    
    return sorted_quantiles, sorted_predictions


class CRPSEvaluator:
    """
    CRPS评分计算器
    
    计算连续排名概率评分，用于评估概率预测的质量。
    支持：
    1. 基于分位数的CRPS计算
    2. 基于集合的CRPS计算
    3. 基于概率密度函数的CRPS计算
    """
    
    VALIDATION_METHODS = ['isotonic', 'clip', 'none']
    
    @staticmethod
    def crps_from_quantiles(y_true: np.ndarray,
                              quantile_predictions: Dict[float, np.ndarray],
                              quantiles: List[float],
                              validation_method: str = 'isotonic',
                              raise_on_violation: bool = False,
                              return_details: bool = False) -> Any:
        """
        从分位数预测计算CRPS
        
        计算前强制对分位数预测排序，并检查单调递增性。
        发现单调性违反时，使用保序回归自动修正。
        
        CRPS = E[|X - y|] - 0.5 * E[|X - X'|]
        
        其中 X 和 X' 是预测分布的独立样本
        
        Parameters:
        -----------
        y_true : 真实值 array of shape (n_samples,)
        quantile_predictions : 分位数预测字典 {分位数: 预测值数组}
        quantiles : 分位数列表
        validation_method : 单调性验证和修正方法
            - 'isotonic': 使用保序回归修正 (推荐)
            - 'clip': 简单裁剪修正
            - 'none': 不修正，仅记录
        raise_on_violation : 检测到单调性违反时是否抛出异常
        return_details : 是否返回详细信息
        
        Returns:
        --------
        crps_score : 平均CRPS值
        details : 如果 return_details=True，返回包含详细信息的字典
        """
        y_true = np.asarray(y_true).flatten()
        n_samples = len(y_true)
        
        if validation_method not in CRPSEvaluator.VALIDATION_METHODS:
            raise ValueError(f"无效的验证方法: {validation_method}. "
                           f"有效值: {CRPSEvaluator.VALIDATION_METHODS}")
        
        sorted_quantiles = sorted(quantiles)
        q_array = np.array(sorted_quantiles)
        
        validation_reports = []
        total_violations = 0
        corrected_samples = 0
        
        crps_scores = np.zeros(n_samples)
        
        for i in range(n_samples):
            y = y_true[i]
            q_preds = np.array([quantile_predictions[q][i] for q in sorted_quantiles])
            
            q_preds_corrected, report = validate_and_correct_quantiles(
                q_preds, q_array,
                method=validation_method,
                raise_on_violation=raise_on_violation
            )
            
            validation_reports.append(report)
            if report['was_corrected']:
                corrected_samples += 1
            total_violations += report['n_violations']
            
            crps = 0.0
            
            for j in range(len(q_preds_corrected) - 1):
                q1, q2 = q_preds_corrected[j], q_preds_corrected[j + 1]
                p1, p2 = q_array[j], q_array[j + 1]
                
                if q2 <= q1:
                    continue
                
                if y <= q1:
                    crps += (p2 - p1) * (y - q1) ** 2 / (q2 - q1)
                elif y >= q2:
                    crps += (p2 - p1) * (y - q2) ** 2 / (q2 - q1)
                else:
                    t = (y - q1) / (q2 - q1)
                    crps += (p2 - p1) * (t * (y - q2) ** 2 + (1 - t) * (y - q1) ** 2) / (q2 - q1)
            
            crps_scores[i] = crps / 2
        
        mean_crps = float(np.mean(crps_scores))
        
        details = {
            'mean_crps': mean_crps,
            'total_samples': n_samples,
            'total_violations': total_violations,
            'corrected_samples': corrected_samples,
            'violation_rate': corrected_samples / n_samples if n_samples > 0 else 0.0,
            'validation_method': validation_method,
            'validation_reports': validation_reports
        }
        
        if return_details:
            return mean_crps, details
        
        return mean_crps
    
    @staticmethod
    def crps_from_ensemble(y_true: np.ndarray,
                            ensemble_predictions: np.ndarray) -> float:
        """
        从集合预测计算CRPS
        
        使用Gneiting-Raftery公式：
        CRPS = (1/m) * Σ|x_i - y| - (1/(2m²)) * ΣΣ|x_i - x_j|
        
        Parameters:
        -----------
        y_true : 真实值 array of shape (n_samples,)
        ensemble_predictions : 集合预测 array of shape (n_samples, n_members)
        
        Returns:
        --------
        crps_score : 平均CRPS值
        """
        y_true = np.asarray(y_true).flatten()
        n_samples = len(y_true)
        
        if len(ensemble_predictions.shape) == 1:
            ensemble_predictions = ensemble_predictions.reshape(-1, 1)
        
        n_members = ensemble_predictions.shape[1]
        
        crps_scores = np.zeros(n_samples)
        
        for i in range(n_samples):
            y = y_true[i]
            preds = ensemble_predictions[i, :]
            
            term1 = np.mean(np.abs(preds - y))
            
            term2 = 0.0
            for j in range(n_members):
                for k in range(n_members):
                    term2 += np.abs(preds[j] - preds[k])
            term2 /= (2 * n_members * n_members)
            
            crps_scores[i] = term1 - term2
        
        return np.mean(crps_scores)
    
    @staticmethod
    def crps_from_pdf(y_true: np.ndarray,
                       pdf_function: Callable,
                       cdf_function: Callable,
                       x_range: Tuple[float, float] = None,
                       n_points: int = 1000) -> float:
        """
        从概率密度函数计算CRPS
        
        CRPS = ∫ (F(x) - I(x >= y))² dx
        
        Parameters:
        -----------
        y_true : 真实值
        pdf_function : 概率密度函数
        cdf_function : 累积分布函数
        x_range : 积分范围 (min, max)
        n_points : 积分点数
        
        Returns:
        --------
        crps_score : 平均CRPS值
        """
        y_true = np.asarray(y_true).flatten()
        n_samples = len(y_true)
        
        if x_range is None:
            y_min, y_max = y_true.min(), y_true.max()
            x_range = (y_min - 3 * (y_max - y_min), y_max + 3 * (y_max - y_min))
        
        x_points = np.linspace(x_range[0], x_range[1], n_points)
        dx = x_points[1] - x_points[0]
        
        crps_scores = np.zeros(n_samples)
        
        for i in range(n_samples):
            y = y_true[i]
            
            cdf_values = cdf_function(x_points)
            indicator = (x_points >= y).astype(float)
            
            integrand = (cdf_values - indicator) ** 2
            
            crps_scores[i] = np.trapz(integrand, dx=dx)
        
        return np.mean(crps_scores)
    
    @staticmethod
    def crps_decomposition(y_true: np.ndarray,
                            ensemble_predictions: np.ndarray) -> Dict[str, float]:
        """
        CRPS分解为可靠性和分辨率
        
        CRPS = Reliability - Resolution + Uncertainty
        
        Parameters:
        -----------
        y_true : 真实值
        ensemble_predictions : 集合预测
        
        Returns:
        --------
        decomposition : 包含各分量的字典
        """
        y_true = np.asarray(y_true).flatten()
        n_samples = len(y_true)
        n_members = ensemble_predictions.shape[1]
        
        crps = CRPSEvaluator.crps_from_ensemble(y_true, ensemble_predictions)
        
        ensemble_mean = np.mean(ensemble_predictions, axis=1)
        ensemble_var = np.var(ensemble_predictions, axis=1)
        
        uncertainty = np.mean((y_true - np.mean(y_true)) ** 2)
        
        reliability = np.mean((ensemble_mean - y_true) ** 2)
        
        resolution = np.mean((ensemble_mean - np.mean(y_true)) ** 2)
        
        return {
            'crps': crps,
            'reliability': reliability,
            'resolution': resolution,
            'uncertainty': uncertainty,
            'crps_formula': f'CRPS = Reliability - Resolution + Uncertainty',
        }


class ProbabilityCalibrator:
    """
    概率校准器
    
    用于校准概率预测，使其更符合实际观测频率。
    支持：
    1. Platt缩放
    2. Isotonic回归
    3. 分位数校准
    """
    
    def __init__(self, method: str = 'platt'):
        """
        初始化校准器
        
        Parameters:
        -----------
        method : 校准方法 ('platt', 'isotonic', 'quantile')
        """
        self.method = method
        self._is_fitted = False
        self._calibration_params: Dict = {}
        
    def fit_platt(self, predictions: np.ndarray, y_true: np.ndarray) -> 'ProbabilityCalibrator':
        """
        Platt缩放校准（用于概率预测）
        
        拟合 sigmoid 函数：P(y=1|f) = 1 / (1 + exp(A*f + B))
        
        Parameters:
        -----------
        predictions : 原始预测值
        y_true : 真实值（二分类或连续值）
        
        Returns:
        --------
        self : 拟合后的校准器
        """
        from scipy.optimize import minimize_scalar
        
        predictions = np.asarray(predictions).flatten()
        y_true = np.asarray(y_true).flatten()
        
        def sigmoid(z):
            return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
        
        def platt_loss(params):
            A, B = params
            calibrated = sigmoid(A * predictions + B)
            
            epsilon = 1e-15
            log_loss = -np.mean(
                y_true * np.log(calibrated + epsilon) +
                (1 - y_true) * np.log(1 - calibrated + epsilon)
            )
            return log_loss
        
        from scipy.optimize import minimize
        initial_params = np.array([1.0, 0.0])
        result = minimize(platt_loss, initial_params, method='L-BFGS-B')
        
        self._calibration_params['A'] = result.x[0]
        self._calibration_params['B'] = result.x[1]
        self._is_fitted = True
        
        return self
    
    def fit_quantile_calibration(self, 
                                   quantile_predictions: Dict[float, np.ndarray],
                                   y_true: np.ndarray,
                                   quantiles: List[float]) -> 'ProbabilityCalibrator':
        """
        分位数校准
        
        为每个分位数学习校准函数，使预测分位数更符合实际经验分位数
        
        Parameters:
        -----------
        quantile_predictions : 分位数预测字典
        y_true : 真实值
        quantiles : 分位数列表
        
        Returns:
        --------
        self : 拟合后的校准器
        """
        y_true = np.asarray(y_true).flatten()
        
        self._calibration_params['quantile_calibration'] = {}
        
        for q in quantiles:
            preds = quantile_predictions[q]
            
            empirical_quantile = np.percentile(y_true, q * 100)
            pred_mean = np.mean(preds)
            pred_std = np.std(preds)
            
            below_ratio = np.mean(y_true <= preds)
            calibration_error = below_ratio - q
            
            self._calibration_params['quantile_calibration'][q] = {
                'predicted_quantile_mean': float(pred_mean),
                'predicted_quantile_std': float(pred_std),
                'empirical_quantile': float(empirical_quantile),
                'below_ratio': float(below_ratio),
                'calibration_error': float(calibration_error),
                'bias': float(pred_mean - empirical_quantile),
            }
        
        self._is_fitted = True
        
        return self
    
    def calibrate_quantiles(self,
                              quantile_predictions: Dict[float, np.ndarray],
                              quantiles: List[float]) -> Dict[float, np.ndarray]:
        """
        校准分位数预测
        
        Parameters:
        -----------
        quantile_predictions : 原始分位数预测
        quantiles : 分位数列表
        
        Returns:
        --------
        calibrated_predictions : 校准后的分位数预测
        """
        if not self._is_fitted:
            raise ValueError("校准器尚未拟合")
        
        if 'quantile_calibration' not in self._calibration_params:
            return quantile_predictions
        
        calibrated = {}
        
        for q in quantiles:
            if q in self._calibration_params['quantile_calibration']:
                params = self._calibration_params['quantile_calibration'][q]
                
                bias = params.get('bias', 0)
                calibration_error = params.get('calibration_error', 0)
                
                adjustment = bias * 0.5 + calibration_error * params.get('predicted_quantile_std', 1) * 0.1
                
                calibrated[q] = quantile_predictions[q] - adjustment
            else:
                calibrated[q] = quantile_predictions[q]
        
        return calibrated
    
    def get_calibration_report(self) -> pd.DataFrame:
        """
        获取校准报告
        
        Returns:
        --------
        report_df : 校准报告DataFrame
        """
        if not self._is_fitted:
            raise ValueError("校准器尚未拟合")
        
        if 'quantile_calibration' in self._calibration_params:
            data = []
            for q, params in self._calibration_params['quantile_calibration'].items():
                row = {'quantile': q}
                row.update(params)
                data.append(row)
            return pd.DataFrame(data)
        
        return pd.DataFrame()


class EnsemblePredictor:
    """
    集合预测器
    
    结合多个模型或多个集合成员的预测，生成概率性集合预测。
    支持：
    1. 简单平均集合
    2. 加权平均集合
    3. 分位数组合
    4. CRPS优化加权
    """
    
    def __init__(self):
        self._weights: Optional[np.ndarray] = None
        self._is_fitted: bool = False
        
    def simple_average(self, predictions_list: List[np.ndarray]) -> np.ndarray:
        """
        简单平均集合
        
        Parameters:
        -----------
        predictions_list : 预测列表，每个元素 shape (n_samples,) 或 (n_samples, n_members)
        
        Returns:
        --------
        ensemble_pred : 集合预测
        """
        n_samples = predictions_list[0].shape[0]
        n_models = len(predictions_list)
        
        all_preds = []
        for preds in predictions_list:
            if len(preds.shape) == 1:
                all_preds.append(preds.reshape(-1, 1))
            else:
                all_preds.append(preds)
        
        combined = np.concatenate(all_preds, axis=1)
        return np.mean(combined, axis=1)
    
    def fit_weights_by_crps(self,
                             predictions_list: List[np.ndarray],
                             y_true: np.ndarray) -> 'EnsemblePredictor':
        """
        通过最小化CRPS拟合权重
        
        Parameters:
        -----------
        predictions_list : 预测列表
        y_true : 真实值
        
        Returns:
        --------
        self : 拟合后的预测器
        """
        n_models = len(predictions_list)
        
        def crps_loss(weights):
            weights = np.clip(weights, 0, 1)
            weights = weights / np.sum(weights)
            
            weighted_pred = np.zeros_like(y_true, dtype=float)
            for i, preds in enumerate(predictions_list):
                if len(preds.shape) > 1:
                    weighted_pred += weights[i] * np.mean(preds, axis=1)
                else:
                    weighted_pred += weights[i] * preds
            
            abs_error = np.mean(np.abs(weighted_pred - y_true))
            return abs_error
        
        from scipy.optimize import minimize
        initial_weights = np.ones(n_models) / n_models
        bounds = [(0, 1)] * n_models
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        
        result = minimize(
            crps_loss,
            initial_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        
        self._weights = result.x / np.sum(result.x)
        self._is_fitted = True
        
        return self
    
    def weighted_ensemble(self,
                           predictions_list: List[np.ndarray]) -> np.ndarray:
        """
        加权平均集合
        
        Parameters:
        -----------
        predictions_list : 预测列表
        
        Returns:
        --------
        ensemble_pred : 加权集合预测
        """
        if not self._is_fitted or self._weights is None:
            return self.simple_average(predictions_list)
        
        n_samples = predictions_list[0].shape[0]
        weighted_pred = np.zeros(n_samples, dtype=float)
        
        for i, preds in enumerate(predictions_list):
            if len(preds.shape) > 1:
                weighted_pred += self._weights[i] * np.mean(preds, axis=1)
            else:
                weighted_pred += self._weights[i] * preds
        
        return weighted_pred
    
    def combine_quantiles(self,
                           quantile_predictions_list: List[Dict[float, np.ndarray]],
                           quantiles: List[float],
                           method: str = 'average') -> Dict[float, np.ndarray]:
        """
        组合分位数预测
        
        Parameters:
        -----------
        quantile_predictions_list : 分位数预测字典列表
        quantiles : 分位数列表
        method : 组合方法 ('average', 'median', 'weighted')
        
        Returns:
        --------
        combined_quantiles : 组合后的分位数预测
        """
        combined = {}
        
        for q in quantiles:
            q_preds = []
            for pred_dict in quantile_predictions_list:
                if q in pred_dict:
                    q_preds.append(pred_dict[q])
            
            if len(q_preds) == 0:
                continue
            
            q_array = np.array(q_preds)
            
            if method == 'average':
                combined[q] = np.mean(q_array, axis=0)
            elif method == 'median':
                combined[q] = np.median(q_array, axis=0)
            elif method == 'weighted' and self._weights is not None:
                if len(self._weights) == len(q_preds):
                    combined[q] = np.average(q_array, axis=0, weights=self._weights)
                else:
                    combined[q] = np.mean(q_array, axis=0)
            else:
                combined[q] = np.mean(q_array, axis=0)
        
        return combined
    
    def get_weights(self) -> Optional[np.ndarray]:
        """获取权重"""
        return self._weights


def calculate_pit(y_true: np.ndarray,
                   cdf_function: Callable,
                   n_bins: int = 10,
                   eps: float = 1e-6) -> Dict:
    """
    计算概率积分变换 (Probability Integral Transform)
    
    PIT = F(y_true) 应该服从均匀分布如果预测是校准的
    
    加入边界拉伸确保PIT值严格在(0,1)内。
    
    Parameters:
    -----------
    y_true : 真实值
    cdf_function : CDF函数
    n_bins : PIT直方图的bin数量
    eps : 边界值，确保PIT严格在(eps, 1-eps)内
    
    Returns:
    --------
    pit_result : 包含PIT分析的字典
    """
    y_true = np.asarray(y_true).flatten()
    
    pit_values = cdf_function(y_true)
    
    pit_values = np.asarray(pit_values).flatten()
    
    def boundary_stretch(pit: float) -> float:
        """
        边界拉伸：确保PIT严格在(eps, 1-eps)内
        
        对于太接近边界的值，使用对数拉伸将其拉回内部。
        """
        if pit <= eps:
            return eps + (eps / 10) * np.log(1 + (eps - pit) / eps)
        elif pit >= 1 - eps:
            return 1 - eps - (eps / 10) * np.log(1 + (pit - (1 - eps)) / eps)
        return pit
    
    pit_values = np.vectorize(boundary_stretch)(pit_values)
    
    pit_values = np.clip(pit_values, eps, 1 - eps)
    
    pit_min = np.min(pit_values)
    pit_max = np.max(pit_values)
    boundary_issues = {
        'at_lower_bound': int(np.sum(pit_values <= eps)),
        'at_upper_bound': int(np.sum(pit_values >= 1 - eps)),
        'original_min': float(pit_min),
        'original_max': float(pit_max)
    }
    
    counts, bin_edges = np.histogram(pit_values, bins=n_bins, range=(0, 1))
    expected = len(pit_values) / n_bins
    
    chi_square = np.sum((counts - expected) ** 2 / expected)
    p_value = 1 - stats.chi2.cdf(chi_square, n_bins - 1)
    
    try:
        uniformity_stat, uniformity_p = stats.kstest(pit_values, 'uniform')
    except:
        uniformity_stat, uniformity_p = np.nan, np.nan
    
    return {
        'pit_values': pit_values,
        'histogram_counts': counts,
        'histogram_edges': bin_edges,
        'expected_counts': expected,
        'chi_square': chi_square,
        'chi_square_pvalue': p_value,
        'ks_statistic': uniformity_stat,
        'ks_pvalue': uniformity_p,
        'mean_pit': float(np.mean(pit_values)),
        'std_pit': float(np.std(pit_values)),
        'min_pit': float(pit_min),
        'max_pit': float(pit_max),
        'boundary_issues': boundary_issues,
        'epsilon': eps
    }


if __name__ == "__main__":
    print("=" * 60)
    print("CRPS评估和概率校准测试")
    print("=" * 60)
    
    np.random.seed(42)
    
    print("\n1. 测试CRPS计算:")
    
    n_samples = 1000
    y_true = np.random.normal(100, 15, n_samples)
    
    quantiles = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
    quantile_preds = {}
    for q in quantiles:
        scale_factor = stats.norm.ppf(q)
        quantile_preds[q] = 100 + scale_factor * 15 + np.random.normal(0, 2, n_samples)
    
    crps_quantiles = CRPSEvaluator.crps_from_quantiles(y_true, quantile_preds, quantiles)
    print(f"   基于分位数的CRPS: {crps_quantiles:.4f}")
    
    n_members = 10
    ensemble_preds = np.random.normal(100, 15, (n_samples, n_members))
    crps_ensemble = CRPSEvaluator.crps_from_ensemble(y_true, ensemble_preds)
    print(f"   基于集合的CRPS: {crps_ensemble:.4f}")
    
    print("\n2. 测试CRPS分解:")
    decomposition = CRPSEvaluator.crps_decomposition(y_true, ensemble_preds)
    for key, value in decomposition.items():
        if isinstance(value, float):
            print(f"   {key}: {value:.4f}")
        else:
            print(f"   {key}: {value}")
    
    print("\n3. 测试分位数校准:")
    
    uncalibrated_preds = {}
    for q in quantiles:
        scale_factor = stats.norm.ppf(q)
        uncalibrated_preds[q] = 100 + scale_factor * 12 + np.random.normal(0, 3, n_samples)
    
    calibrator = ProbabilityCalibrator(method='quantile')
    calibrator.fit_quantile_calibration(uncalibrated_preds, y_true, quantiles)
    
    calibration_report = calibrator.get_calibration_report()
    print(f"\n   校准报告:")
    print(calibration_report.to_string(index=False))
    
    calibrated_preds = calibrator.calibrate_quantiles(uncalibrated_preds, quantiles)
    
    crps_before = CRPSEvaluator.crps_from_quantiles(y_true, uncalibrated_preds, quantiles)
    crps_after = CRPSEvaluator.crps_from_quantiles(y_true, calibrated_preds, quantiles)
    
    print(f"\n   校准前CRPS: {crps_before:.4f}")
    print(f"   校准后CRPS: {crps_after:.4f}")
    print(f"   改进: {(crps_before - crps_after) / crps_before * 100:.2f}%")
    
    print("\n4. 测试集合预测器:")
    
    predictor = EnsemblePredictor()
    
    preds_list = [
        np.random.normal(100, 15, n_samples),
        np.random.normal(102, 14, n_samples),
        np.random.normal(98, 16, n_samples),
    ]
    
    simple_avg = predictor.simple_average(preds_list)
    simple_mae = np.mean(np.abs(simple_avg - y_true))
    print(f"   简单平均 MAE: {simple_mae:.4f}")
    
    predictor.fit_weights_by_crps(preds_list, y_true)
    print(f"   学习到的权重: {predictor.get_weights()}")
    
    weighted_avg = predictor.weighted_ensemble(preds_list)
    weighted_mae = np.mean(np.abs(weighted_avg - y_true))
    print(f"   加权平均 MAE: {weighted_mae:.4f}")
    
    print("\n" + "=" * 60)
    print("测试完成!")
    print("=" * 60)
