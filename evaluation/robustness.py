import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Any, Callable
from dataclasses import dataclass
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from config.settings import EXTREME_WEATHER, QUANTILES


@dataclass
class ExtremeWeatherCondition:
    """极端天气条件定义"""
    name: str
    condition_func: Callable
    description: str


class ExtremeWeatherAnalyzer:
    """极端天气分析器"""
    
    def __init__(self, thresholds: Dict = None):
        self.thresholds = thresholds or EXTREME_WEATHER
        self.conditions = self._define_conditions()
        
    def _define_conditions(self) -> Dict[str, ExtremeWeatherCondition]:
        """定义极端天气条件"""
        conditions = {
            'extreme_heat': ExtremeWeatherCondition(
                name='极端高温',
                condition_func=lambda df: df['temperature'] > self.thresholds['temperature_threshold_high'],
                description=f"温度 > {self.thresholds['temperature_threshold_high']}°C"
            ),
            'extreme_cold': ExtremeWeatherCondition(
                name='极端低温',
                condition_func=lambda df: df['temperature'] < self.thresholds['temperature_threshold_low'],
                description=f"温度 < {self.thresholds['temperature_threshold_low']}°C"
            ),
            'high_humidity': ExtremeWeatherCondition(
                name='高湿度',
                condition_func=lambda df: df['humidity'] > self.thresholds['humidity_threshold_high'],
                description=f"湿度 > {self.thresholds['humidity_threshold_high']}%"
            ),
            'strong_wind': ExtremeWeatherCondition(
                name='大风',
                condition_func=lambda df: df['wind_speed'] > self.thresholds['wind_speed_threshold_high'],
                description=f"风速 > {self.thresholds['wind_speed_threshold_high']} m/s"
            ),
            'heat_and_humidity': ExtremeWeatherCondition(
                name='高温高湿',
                condition_func=lambda df: (
                    df['temperature'] > self.thresholds['temperature_threshold_high'] - 5) & 
                    (df['humidity'] > self.thresholds['humidity_threshold_high'] - 10
                ),
                description=f"温度 > {self.thresholds['temperature_threshold_high'] - 5}°C 且 湿度 > {self.thresholds['humidity_threshold_high'] - 10}%"
            ),
            'normal_weather': ExtremeWeatherCondition(
                name='正常天气',
                condition_func=lambda df: (
                    (df['temperature'] >= self.thresholds['temperature_threshold_low']) &
                    (df['temperature'] <= self.thresholds['temperature_threshold_high']) &
                    (df['humidity'] <= self.thresholds['humidity_threshold_high']) &
                    (df['wind_speed'] <= self.thresholds['wind_speed_threshold_high'])
                ),
                description='正常天气条件（用于对比')
            )
        }
        
        return conditions
    
    def identify_extreme_samples(self, df: pd.DataFrame, 
                               condition_name: str = None) -> Dict[str, pd.DataFrame]:
        """
        识别极端天气样本
        
        Parameters:
        -----------
        df : 包含气象特征的DataFrame
        condition_name : 指定条件名称，为None时返回所有条件
        
        Returns:
        --------
        extreme_samples : 各条件名到对应样本的映射
        """
        result = {}
        
        if condition_name is not None:
            if condition_name not in self.conditions:
                raise ValueError(f"未知的天气条件: {condition_name}")
            
            condition = self.conditions[condition_name]
            mask = condition.condition_func(df)
            result[condition_name] = df[mask].copy()
        else:
            for name, condition in self.conditions.items():
                mask = condition.condition_func(df)
                result[name] = df[mask].copy()
        
        return result
    
    def get_condition_stats(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        获取各极端天气条件的统计信息
        
        Parameters:
        -----------
        df : 包含气象特征的DataFrame
        
        Returns:
        --------
        stats_df : 统计信息DataFrame
        """
        stats = []
        
        for name, condition in self.conditions.items():
            mask = condition.condition_func(df)
            count = mask.sum()
            percentage = count / len(df) * 100
            
            stats.append({
                'condition': name,
                'condition_name': condition.name,
                'description': condition.description,
                'sample_count': count,
                'percentage': f"{percentage:.2f}%",
                'percentage_value': percentage
            })
        
        return pd.DataFrame(stats)


class RobustnessTester:
    """鲁棒性测试器"""
    
    def __init__(self, extreme_analyzer: ExtremeWeatherAnalyzer = None):
        self.extreme_analyzer = extreme_analyzer or ExtremeWeatherAnalyzer()
        
    def test_model_robustness(self, 
                                  model: Any,
                                  X_test: pd.DataFrame,
                                  y_test: pd.Series,
                                  original_features: pd.DataFrame,
                                  metric_func: Callable = None) -> Dict:
        """
        测试模型在不同天气条件下的鲁棒性
        
        Parameters:
        -----------
        model : 模型对象，需要有 predict 和 evaluate 方法
        X_test : 测试集特征
        y_test : 测试集目标
        original_features : 原始特征（用于识别极端天气）
        metric_func : 自定义评估函数
        
        Returns:
        --------
        robustness_results : 鲁棒性测试结果
        """
        results = {
            'conditions': {},
            'overall': {}
        }
        
        condition_stats = self.extreme_analyzer.get_condition_stats(original_features)
        
        for condition_name in self.extreme_analyzer.conditions.keys():
            condition = self.extreme_analyzer.conditions[condition_name]
            mask = condition.condition_func(original_features)
            
            if mask.sum() == 0:
                print(f"警告: 条件 {condition_name} 没有样本")
                continue
            
            X_extreme = X_test[mask]
            y_extreme = y_test[mask]
            
            try:
                predictions = model.predict(X_extreme)
            except Exception as e:
                print(f"预测失败 ({condition_name}): {e}")
                continue
            
            try:
                metrics = model.evaluate(X_extreme, y_extreme)
            except Exception as e:
                print(f"评估失败 ({condition_name}): {e}")
                metrics = {}
            
            if metric_func is not None:
                try:
                    custom_metrics = metric_func(y_extreme, predictions)
                    metrics.update(custom_metrics)
                except Exception as e:
                    print(f"自定义指标计算失败: {e}")
            
            results['conditions'][condition_name] = {
                'condition_info': {
                    'name': condition.name,
                    'description': condition.description,
                    'sample_count': int(mask.sum()),
                    'percentage': float(mask.sum() / len(original_features) * 100)
                },
                'metrics': metrics,
                'predictions': predictions,
                'y_true': y_extreme
            }
        
        results['overall'] = self._calculate_robustness_summary(results['conditions'])
        
        return results
    
    def _calculate_robustness_summary(self, condition_results: Dict) -> Dict:
        """
        计算鲁棒性汇总指标
        
        Parameters:
        -----------
        condition_results : 各条件的结果
        
        Returns:
        --------
        summary : 鲁棒性汇总
        """
        summary = {
            'metric_comparison': {},
            'degradation_scores': {}
        }
        
        if 'normal_weather' not in condition_results:
            normal_metrics = condition_results['normal_weather']['metrics']
            
            for condition_name, result in condition_results.items():
                if condition_name == 'normal_weather':
                    continue
                
                condition_metrics = result['metrics']
                degradation = {}
                
                for metric_name, normal_value in normal_metrics.items():
                    if metric_name in condition_metrics:
                        cond_value = condition_metrics[metric_name]
                        
                        if normal_value != 0:
                            degradation_ratio = (cond_value - normal_value) / abs(normal_value) * 100
                        else:
                            degradation_ratio = 0.0 if cond_value == 0 else float('inf')
                        
                        degradation[metric_name] = {
                            'normal_value': normal_value,
                            'extreme_value': cond_value,
                            'degradation_percent': degradation_ratio
                        }
                
                summary['degradation_scores'][condition_name] = degradation
        
        return summary
    
    def compare_models_robustness(self,
                                    models: Dict[str, Any],
                                    X_test: pd.DataFrame,
                                    y_test: pd.Series,
                                    original_features: pd.DataFrame) -> Dict:
        """
        比较多个模型的鲁棒性
        
        Parameters:
        -----------
        models : 模型字典 {模型名: 模型对象}
        X_test : 测试集特征
        y_test : 测试集目标
        original_features : 原始特征
        
        Returns:
        --------
        comparison_results : 模型比较结果
        """
        results = {}
        
        for model_name, model in models.items():
            print(f"\n测试模型: {model_name}")
            results[model_name] = self.test_model_robustness(
                model, X_test, y_test, original_features
            )
        
        comparison = self._summarize_comparison(results)
        
        return {
            'individual_results': results,
            'comparison_summary': comparison
        }
    
    def _summarize_comparison(self, all_results: Dict) -> pd.DataFrame:
        """
        汇总模型比较结果
        
        Parameters:
        -----------
        all_results : 所有模型的结果
        
        Returns:
        --------
        comparison_df : 比较DataFrame
        """
        comparison_data = []
        
        for model_name, model_result in all_results.items():
            for condition_name, cond_result in model_result.get('conditions', {}).items():
                metrics = cond_result.get('metrics', {})
                condition_info = cond_result.get('condition_info', {})
                
                row = {
                    'model': model_name,
                    'condition': condition_name,
                    'condition_name': condition_info.get('name', ''),
                    'sample_count': condition_info.get('sample_count', 0)
                }
                
                for metric_name, metric_value in metrics.items():
                    row[metric_name] = metric_value
                
                comparison_data.append(row)
        
        return pd.DataFrame(comparison_data)


def calculate_robustness_index(model_results: Dict, reference_condition: str = 'normal_weather') -> pd.DataFrame:
    """
    计算鲁棒性指数
    
    鲁棒性指数 = 1 - (极端条件性能下降百分比 / 正常条件性能
    
    Parameters:
    -----------
    model_results : 模型结果
    reference_condition : 参考条件（正常天气）
    
    Returns:
    --------
    robustness_df : 鲁棒性指数DataFrame
    """
    if reference_condition not in model_results.get('conditions', {}):
        raise ValueError(f"参考条件 {reference_condition} 不存在")
    
    reference_metrics = model_results['conditions'][reference_condition]['metrics']
    
    robustness_data = []
    
    for condition_name, cond_result in model_results['conditions'].items():
        if condition_name == reference_condition:
            continue
        
        metrics = cond_result.get('metrics', {})
        
        for metric_name, ref_value in reference_metrics.items():
            if metric_name in metrics:
                cond_value = metrics[metric_name]
                
                if ref_value != 0:
                    degradation = (cond_value - ref_value) / abs(ref_value)
                else:
                    degradation = 0.0 if cond_value == 0 else float('inf')
                
                robustness_index = 1 - degradation
                
                robustness_data.append({
                    'condition': condition_name,
                    'condition_name': cond_result['condition_info']['name'],
                    'metric': metric_name,
                    'reference_value': ref_value,
                    'extreme_value': cond_value,
                    'degradation_ratio': degradation,
                    'robustness_index': robustness_index
                })
    
    return pd.DataFrame(robustness_data)


if __name__ == "__main__":
    np.random.seed(42)
    
    print("=" * 60)
    print("极端天气鲁棒性测试示例")
    print("=" * 60)
    
    n_samples = 1000
    
    dates = pd.date_range('2023-01-01', periods=n_samples, freq='H')
    
    original_features = pd.DataFrame({
        'temperature': np.random.normal(20, 10, n_samples),
        'humidity': np.random.uniform(40, 90, n_samples),
        'wind_speed': np.random.gamma(2, 2, n_samples),
        'solar_radiation': np.random.uniform(0, 800, n_samples)
    }, index=dates)
    
    original_features.loc[:100, 'temperature'] = np.random.uniform(36, 42, 100)
    original_features.loc[100:150, 'temperature'] = np.random.uniform(-10, 0, 50)
    original_features.loc[200:300, 'humidity'] = np.random.uniform(92, 98, 101)
    
    print("\n1. 测试极端天气分析器:")
    analyzer = ExtremeWeatherAnalyzer()
    
    stats = analyzer.get_condition_stats(original_features)
    print("\n天气条件统计:")
    print(stats[['condition', 'condition_name', 'sample_count', 'percentage']])
    
    print("\n2. 识别极端天气样本:")
    extreme_samples = analyzer.identify_extreme_samples(original_features)
    for name, samples in extreme_samples.items():
        print(f"  {name}: {len(samples)} 个样本")
    
    print("\n" + "=" * 60)
    print("测试完成!")
    print("=" * 60)
