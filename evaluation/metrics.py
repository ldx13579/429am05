import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from scipy import stats
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from config.settings import EVALUATION


class PredictionIntervalEvaluator:
    """预测区间评估器"""
    
    def __init__(self, quantile_pairs: List[Tuple[float, float]] = None):
        self.quantile_pairs = quantile_pairs or EVALUATION['coverage_quantiles']
    
    def calculate_picp(self, y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
        """
        计算预测区间覆盖率（Prediction Interval Coverage Probability, PICP）
        
        PICP = 实际值落在预测区间内的比例
        
        Parameters:
        -----------
        y_true : 真实值
        lower : 预测区间下界
        upper : 预测区间上界
        
        Returns:
        --------
        picp : 覆盖率（0-1之间）
        """
        if len(y_true) != len(lower) or len(y_true) != len(upper):
            raise ValueError("所有数组长度必须相同")
        
        in_interval = ((y_true >= lower) & (y_true <= upper)).astype(float)
        picp = np.mean(in_interval)
        
        return picp
    
    def calculate_piw(self, lower: np.ndarray, upper: np.ndarray, 
                       normalize: bool = False, y_true: np.ndarray = None) -> Dict:
        """
        计算预测区间宽度（Prediction Interval Width, PIW）
        
        Parameters:
        -----------
        lower : 预测区间下界
        upper : 预测区间上界
        normalize : 是否归一化
        y_true : 用于归一化的真实值
        
        Returns:
        --------
        包含平均宽度、标准差、中位数等的字典
        """
        if len(lower) != len(upper):
            raise ValueError("数组长度必须相同")
        
        widths = upper - lower
        
        if normalize and y_true is not None:
            if len(widths) != len(y_true):
                raise ValueError("y_true 长度必须与 widths 相同")
            y_range = np.max(y_true) - np.min(y_true)
            if y_range > 0:
                widths = widths / y_range
        
        return {
            'mean_width': np.mean(widths),
            'std_width': np.std(widths),
            'median_width': np.median(widths),
            'min_width': np.min(widths),
            'max_width': np.max(widths),
            'widths': widths
        }
    
    def calculate_sharpness(self, lower: np.ndarray, upper: np.ndarray) -> float:
        """
        计算锐度（Sharpness）
        
        锐度定义为预测区间的平均宽度，越窄越好（在满足覆盖率的前提下）
        
        Parameters:
        -----------
        lower : 预测区间下界
        upper : 预测区间上界
        
        Returns:
        --------
        sharpness : 锐度值
        """
        return np.mean(upper - lower)
    
    def calculate_interval_score(self, y_true: np.ndarray, lower: np.ndarray, 
                                   upper: np.ndarray, alpha: float = 0.1) -> float:
        """
        计算区间评分（Interval Score）
        
        这是一个综合评分，同时考虑覆盖率和区间宽度
        
        公式: 
        score = (upper - lower) + (2/alpha) * (lower - y_true) * I(y_true < lower)
                                        + (2/alpha) * (y_true - upper) * I(y_true > upper)
        
        Parameters:
        -----------
        y_true : 真实值
        lower : 预测区间下界
        upper : 预测区间上界
        alpha : 显著性水平（例如，90%置信区间对应 alpha=0.1）
        
        Returns:
        --------
        interval_score : 平均区间评分
        """
        if alpha <= 0 or alpha >= 1:
            raise ValueError("alpha 必须在 (0, 1) 之间")
        
        penalty_low = np.maximum(lower - y_true, 0)
        penalty_high = np.maximum(y_true - upper, 0)
        
        scores = (upper - lower) + (2 / alpha) * (penalty_low + penalty_high)
        
        return np.mean(scores)
    
    def calculate_crps(self, y_true: np.ndarray, quantile_predictions: Dict[float, np.ndarray],
                       quantiles: List[float]) -> float:
        """
        计算连续排名概率评分（Continuous Ranked Probability Score, CRPS）
        
        CRPS 评估整个预测分布的质量，而不仅仅是特定的分位数
        
        Parameters:
        -----------
        y_true : 真实值
        quantile_predictions : 分位数预测字典 {分位数: 预测值}
        quantiles : 分位数列表
        
        Returns:
        --------
        crps : 平均 CRPS 值
        """
        sorted_quantiles = sorted(quantiles)
        n = len(y_true)
        
        crps_values = []
        
        for i in range(n):
            y = y_true[i]
            q_preds = np.array([quantile_predictions[q][i] for q in sorted_quantiles])
            
            cdf = np.array(sorted_quantiles)
            
            indicator = (q_preds >= y).astype(int)
            
            integral = np.trapz((cdf - indicator) ** 2, q_preds)
            
            crps_values.append(integral)
        
        return np.mean(crps_values)
    
    def calculate_crps_empirical(self, y_true: np.ndarray, 
                                   predictions_df: pd.DataFrame) -> float:
        """
        使用经验分布计算 CRPS
        
        Parameters:
        -----------
        y_true : 真实值
        predictions_df : 包含分位数预测的DataFrame，列名如 'q_0.05', 'q_0.1' 等
        
        Returns:
        --------
        crps : 平均 CRPS 值
        """
        quantiles = [float(col.replace('q_', '')) for col in predictions_df.columns if col.startswith('q_')]
        quantiles.sort()
        
        crps_total = 0.0
        n = len(y_true)
        
        for i in range(n):
            y = y_true[i]
            pred_values = []
            for q in quantiles:
                col_name = f'q_{q}'
                if col_name in predictions_df.columns:
                    pred_values.append(predictions_df[col_name].iloc[i])
            
            pred_values = np.array(pred_values)
            quantiles_array = np.array(quantiles)
            
            sort_idx = np.argsort(pred_values)
            pred_sorted = pred_values[sort_idx]
            q_sorted = quantiles_array[sort_idx]
            
            crps_i = 0.0
            for j in range(len(pred_sorted) - 1):
                q1, q2 = q_sorted[j], q_sorted[j + 1]
                p1, p2 = pred_sorted[j], pred_sorted[j + 1]
                
                if y <= p1:
                    crps_i += (q2 - q1) * (y - p1) ** 2
                elif y >= p2:
                    crps_i += (q2 - q1) * (y - p2) ** 2
                else:
                    t = (y - p1) / (p2 - p1)
                    crps_i += (q2 - q1) * (t * (y - p2) ** 2 + (1 - t) * (y - p1) ** 2)
            
            crps_total += crps_i / 2
        
        return crps_total / n
    
    def evaluate_all_intervals(self, y_true: np.ndarray, 
                                predictions_df: pd.DataFrame) -> Dict:
        """
        评估所有预测区间
        
        Parameters:
        -----------
        y_true : 真实值
        predictions_df : 包含分位数预测的DataFrame
        
        Returns:
        --------
        results : 包含所有评估指标的字典
        """
        results = {
            'interval_evaluations': {},
            'overall_metrics': {}
        }
        
        for lower_q, upper_q in self.quantile_pairs:
            lower_col = f'q_{lower_q}'
            upper_col = f'q_{upper_q}'
            
            if lower_col not in predictions_df.columns or upper_col not in predictions_df.columns:
                continue
            
            lower = predictions_df[lower_col].values
            upper = predictions_df[upper_col].values
            
            alpha = upper_q - lower_q
            nominal_coverage = upper_q - lower_q
            
            picp = self.calculate_picp(y_true, lower, upper)
            piw = self.calculate_piw(lower, upper)
            sharpness = self.calculate_sharpness(lower, upper)
            interval_score = self.calculate_interval_score(y_true, lower, upper, alpha=1-alpha)
            
            coverage_error = picp - nominal_coverage
            
            interval_name = f'[{lower_q}, {upper_q}]'
            results['interval_evaluations'][interval_name] = {
                'nominal_coverage': nominal_coverage,
                'picp': picp,
                'coverage_error': coverage_error,
                'sharpness': sharpness,
                'mean_width': piw['mean_width'],
                'std_width': piw['std_width'],
                'interval_score': interval_score,
                'lower_quantile': lower_q,
                'upper_quantile': upper_q
            }
        
        quantiles = [float(col.replace('q_', '')) for col in predictions_df.columns if col.startswith('q_')]
        quantile_predictions = {q: predictions_df[f'q_{q}'].values for q in quantiles}
        
        if len(quantiles) > 1:
            try:
                crps = self.calculate_crps(y_true, quantile_predictions, quantiles)
                results['overall_metrics']['crps'] = crps
            except Exception as e:
                print(f"CRPS 计算警告: {e}")
        
        picp_values = [v['picp'] for v in results['interval_evaluations'].values()]
        sharpness_values = [v['sharpness'] for v in results['interval_evaluations'].values()]
        score_values = [v['interval_score'] for v in results['interval_evaluations'].values()]
        
        if picp_values:
            results['overall_metrics']['mean_picp'] = np.mean(picp_values)
            results['overall_metrics']['mean_sharpness'] = np.mean(sharpness_values)
            results['overall_metrics']['mean_interval_score'] = np.mean(score_values)
        
        return results
    
    def evaluate_quantile_accuracy(self, y_true: np.ndarray, 
                                     predictions_df: pd.DataFrame) -> Dict:
        """
        评估各个分位数的准确性
        
        Parameters:
        -----------
        y_true : 真实值
        predictions_df : 包含分位数预测的DataFrame
        
        Returns:
        --------
        results : 每个分位数的准确性指标
        """
        results = {}
        
        for col in predictions_df.columns:
            if col.startswith('q_'):
                q = float(col.replace('q_', ''))
                pred = predictions_df[col].values
                
                residual = y_true - pred
                
                pinball = np.mean(np.where(residual >= 0, 
                                            q * residual, 
                                            (1 - q) * (-residual)))
                
                below_count = np.sum(y_true < pred)
                below_ratio = below_count / len(y_true)
                
                results[q] = {
                    'pinball_loss': pinball,
                    'below_quantile_ratio': below_ratio,
                    'expected_ratio': q,
                    'ratio_error': below_ratio - q
                }
        
        return results


def summarize_evaluation(eval_results: Dict) -> pd.DataFrame:
    """
    汇总评估结果为DataFrame
    
    Parameters:
    -----------
    eval_results : evaluate_all_intervals 的结果
    
    Returns:
    --------
    summary_df : 汇总的DataFrame
    """
    interval_data = []
    
    for interval_name, metrics in eval_results.get('interval_evaluations', {}).items():
        row = {
            'interval': interval_name,
            'nominal_coverage': metrics.get('nominal_coverage'),
            'actual_coverage (PICP)': metrics.get('picp'),
            'coverage_error': metrics.get('coverage_error'),
            'sharpness': metrics.get('sharpness'),
            'mean_width': metrics.get('mean_width'),
            'interval_score': metrics.get('interval_score')
        }
        interval_data.append(row)
    
    return pd.DataFrame(interval_data)


if __name__ == "__main__":
    np.random.seed(42)
    
    n = 1000
    y_true = np.random.normal(100, 20, n)
    
    test_predictions = pd.DataFrame({
        'q_0.05': y_true - np.random.normal(30, 5, n),
        'q_0.1': y_true - np.random.normal(25, 4, n),
        'q_0.25': y_true - np.random.normal(15, 3, n),
        'q_0.5': y_true + np.random.normal(0, 5, n),
        'q_0.75': y_true + np.random.normal(15, 3, n),
        'q_0.9': y_true + np.random.normal(25, 4, n),
        'q_0.95': y_true + np.random.normal(30, 5, n),
    })
    
    evaluator = PredictionIntervalEvaluator()
    
    print("=" * 60)
    print("预测区间评估示例")
    print("=" * 60)
    
    print("\n1. 预测区间评估:")
    eval_results = evaluator.evaluate_all_intervals(y_true, test_predictions)
    
    for interval_name, metrics in eval_results['interval_evaluations'].items():
        print(f"\n   区间 {interval_name}:")
        print(f"   - 标称覆盖率: {metrics['nominal_coverage']:.2%}")
        print(f"   - 实际覆盖率 (PICP): {metrics['picp']:.2%}")
        print(f"   - 覆盖率误差: {metrics['coverage_error']:.2%}")
        print(f"   - 锐度: {metrics['sharpness']:.2f}")
        print(f"   - 区间评分: {metrics['interval_score']:.2f}")
    
    print("\n2. 分位数准确性评估:")
    quantile_results = evaluator.evaluate_quantile_accuracy(y_true, test_predictions)
    
    for q, metrics in quantile_results.items():
        print(f"\n   分位数 {q}:")
        print(f"   - Pinball Loss: {metrics['pinball_loss']:.4f}")
        print(f"   - 实际低于比例: {metrics['below_quantile_ratio']:.2%}")
        print(f"   - 期望比例: {metrics['expected_ratio']:.2%}")
        print(f"   - 比例误差: {metrics['ratio_error']:.2%}")
    
    print("\n" + "=" * 60)
    print("评估完成!")
    print("=" * 60)
