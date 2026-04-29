import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Any, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from data.ensemble_forecast import MeteorologicalEnsembleGenerator
from models.quantile_pdf import QuantilePDF, create_pdf_from_lightgbm, batch_predict_intervals
from evaluation.metrics import PredictionIntervalEvaluator
from evaluation.calibration import CRPSEvaluator, ProbabilityCalibrator, EnsemblePredictor


@dataclass
class ExtremeWeatherScenario:
    """极端天气场景定义"""
    name: str
    description: str
    intensity_levels: List[str]
    load_effect: float
    weather_params: Dict


class ExtremeWeatherTester:
    """
    极端天气测试器
    
    用于测试模型在台风等罕见天气下的性能，对比不同方法的预测区间覆盖率。
    支持：
    1. 台风场景测试
    2. 极端高温/低温测试
    3. 暴雨场景测试
    4. 预测区间覆盖率对比
    5. CRPS评分对比
    """
    
    EXTREME_SCENARIOS = {
        'typhoon': ExtremeWeatherScenario(
            name='台风',
            description='台风天气，伴随强风、暴雨、降温',
            intensity_levels=['weak', 'moderate', 'strong', 'super'],
            load_effect=0.3,
            weather_params={
                'wind_scale': [1.5, 2.0, 3.0, 4.0],
                'rain_scale': [2.0, 3.0, 5.0, 8.0],
                'temp_drop': [3, 5, 7, 10],
            }
        ),
        'extreme_heat': ExtremeWeatherScenario(
            name='极端高温',
            description='持续高温天气，空调负荷激增',
            intensity_levels=['mild', 'severe', 'extreme'],
            load_effect=0.25,
            weather_params={
                'temp_offset': [5, 8, 12],
                'duration_hours': [24, 72, 120],
            }
        ),
        'extreme_cold': ExtremeWeatherScenario(
            name='极端低温',
            description='寒潮天气，采暖负荷激增',
            intensity_levels=['mild', 'severe', 'extreme'],
            load_effect=0.2,
            weather_params={
                'temp_offset': [-5, -10, -15],
                'wind_boost': [1.5, 2.0, 2.5],
            }
        ),
        'heavy_rain': ExtremeWeatherScenario(
            name='暴雨',
            description='持续强降雨，影响工业和商业活动',
            intensity_levels=['moderate', 'heavy', 'torrential'],
            load_effect=0.15,
            weather_params={
                'rain_intensity': [20, 50, 100],
                'duration_hours': [12, 24, 48],
            }
        ),
    }
    
    def __init__(self, random_seed: int = 42):
        self.random_seed = random_seed
        np.random.seed(random_seed)
        self.ensemble_generator = MeteorologicalEnsembleGenerator(n_members=10, random_seed=random_seed)
        self.evaluator = PredictionIntervalEvaluator()
    
    def generate_typhoon_scenario(self,
                                    n_samples: int = 72,
                                    intensity: str = 'strong',
                                    base_temperature: float = 30.0,
                                    base_humidity: float = 75.0) -> Dict[str, Any]:
        """
        生成台风场景测试数据
        
        台风特征：
        1. 台风中心附近风速最大
        2. 台风伴随强降雨
        3. 台风经过时温度下降
        4. 湿度升高
        
        Parameters:
        -----------
        n_samples : 样本数量（小时）
        intensity : 台风强度 ('weak', 'moderate', 'strong', 'super')
        base_temperature : 基础温度
        base_humidity : 基础湿度
        
        Returns:
        --------
        scenario_data : 包含台风场景数据的字典
        """
        scenario = self.EXTREME_SCENARIOS['typhoon']
        intensity_idx = scenario.intensity_levels.index(intensity)
        
        time_idx = np.arange(n_samples)
        typhoon_center = n_samples // 2
        distance = np.abs(time_idx - typhoon_center)
        
        typhoon_profile = np.exp(-distance ** 2 / (2 * (n_samples / 6) ** 2))
        
        wind_scale = scenario.weather_params['wind_scale'][intensity_idx]
        rain_scale = scenario.weather_params['rain_scale'][intensity_idx]
        temp_drop = scenario.weather_params['temp_drop'][intensity_idx]
        
        base_wind = 10 + wind_scale * 10 * typhoon_profile
        base_rain = rain_scale * 50 * typhoon_profile
        base_temp = base_temperature - temp_drop * typhoon_profile
        base_humidity = base_humidity + 10 * typhoon_profile
        
        hour = np.tile(np.arange(24), n_samples // 24 + 1)[:n_samples]
        month = np.ones(n_samples) * 8
        
        ensemble_temp = self.ensemble_generator.generate_ensemble_temperature(
            base_temp, hour, month, uncertainty_scale=1.5
        )
        ensemble_rain = self.ensemble_generator.generate_ensemble_rainfall(
            base_rain, base_temp, base_humidity, uncertainty_scale=2.0
        )
        ensemble_wind = self.ensemble_generator.generate_ensemble_wind_speed(
            base_wind, month, uncertainty_scale=1.5
        )
        ensemble_humidity = self.ensemble_generator.generate_ensemble_humidity(
            base_humidity, base_temp, uncertainty_scale=1.2
        )
        
        load_base = 500
        temp_effect = np.where(base_temp > 26, 1.0 + 0.02 * (base_temp - 26), 1.0)
        temp_effect = np.where(base_temp < 18, 1.0 + 0.015 * (18 - base_temp), temp_effect)
        
        wind_effect = np.where(base_wind > 15, 0.9, 1.0)
        rain_effect = np.where(base_rain > 10, 0.95, 1.0)
        
        load_true = load_base * temp_effect * wind_effect * rain_effect
        load_true += np.random.normal(0, 20, n_samples)
        
        return {
            'scenario_type': 'typhoon',
            'intensity': intensity,
            'n_samples': n_samples,
            'typhoon_profile': typhoon_profile,
            'typhoon_center': typhoon_center,
            
            'ensemble_temperature': ensemble_temp,
            'ensemble_rainfall': ensemble_rain,
            'ensemble_wind_speed': ensemble_wind,
            'ensemble_humidity': ensemble_humidity,
            
            'base_temperature': base_temp,
            'base_rainfall': base_rain,
            'base_wind_speed': base_wind,
            'base_humidity': base_humidity,
            
            'load_true': load_true,
            'hour': hour,
            'month': month,
            
            'weather_params': {
                'wind_scale': wind_scale,
                'rain_scale': rain_scale,
                'temp_drop': temp_drop,
            }
        }
    
    def generate_extreme_temperature_scenario(self,
                                                n_samples: int = 168,
                                                scenario_type: str = 'extreme_heat',
                                                intensity: str = 'severe',
                                                base_temperature: float = None) -> Dict[str, Any]:
        """
        生成极端温度场景测试数据
        
        Parameters:
        -----------
        n_samples : 样本数量（小时）
        scenario_type : 场景类型 ('extreme_heat' 或 'extreme_cold')
        intensity : 强度等级
        base_temperature : 基础温度
        
        Returns:
        --------
        scenario_data : 包含场景数据的字典
        """
        scenario = self.EXTREME_SCENARIOS[scenario_type]
        intensity_idx = scenario.intensity_levels.index(intensity)
        
        time_idx = np.arange(n_samples)
        extreme_start = n_samples // 4
        extreme_end = 3 * n_samples // 4
        extreme_duration = extreme_end - extreme_start
        
        extreme_profile = np.zeros(n_samples)
        extreme_profile[extreme_start:extreme_end] = 1.0
        
        hour = np.tile(np.arange(24), n_samples // 24 + 1)[:n_samples]
        month = np.ones(n_samples) * (7 if scenario_type == 'extreme_heat' else 1)
        
        if base_temperature is None:
            base_temperature = 28 if scenario_type == 'extreme_heat' else 5
        
        temp_offset = scenario.weather_params['temp_offset'][intensity_idx]
        
        diurnal_variation = 5 * np.sin(2 * np.pi * (hour - 14) / 24)
        
        base_temp = base_temperature + diurnal_variation + temp_offset * extreme_profile
        
        base_humidity = np.where(scenario_type == 'extreme_heat',
                                   40 - 10 * extreme_profile,
                                   70 + 5 * extreme_profile)
        
        base_wind = 5 + np.random.normal(0, 2, n_samples)
        if scenario_type == 'extreme_cold':
            wind_boost = scenario.weather_params['wind_boost'][intensity_idx]
            base_wind *= wind_boost * extreme_profile + (1 - extreme_profile)
        
        base_rain = np.zeros(n_samples)
        
        ensemble_temp = self.ensemble_generator.generate_ensemble_temperature(
            base_temp, hour, month, uncertainty_scale=1.3
        )
        ensemble_humidity = self.ensemble_generator.generate_ensemble_humidity(
            base_humidity, base_temp, uncertainty_scale=1.2
        )
        ensemble_wind = self.ensemble_generator.generate_ensemble_wind_speed(
            base_wind, month, uncertainty_scale=1.3
        )
        
        load_base = 500
        if scenario_type == 'extreme_heat':
            load_effect = np.where(base_temp > 26, 1.0 + 0.025 * (base_temp - 26), 1.0)
        else:
            load_effect = np.where(base_temp < 18, 1.0 + 0.02 * (18 - base_temp), 1.0)
        
        load_true = load_base * load_effect
        load_true += np.random.normal(0, 15, n_samples)
        
        return {
            'scenario_type': scenario_type,
            'intensity': intensity,
            'n_samples': n_samples,
            'extreme_profile': extreme_profile,
            'extreme_start': extreme_start,
            'extreme_end': extreme_end,
            
            'ensemble_temperature': ensemble_temp,
            'ensemble_humidity': ensemble_humidity,
            'ensemble_wind_speed': ensemble_wind,
            
            'base_temperature': base_temp,
            'base_humidity': base_humidity,
            'base_wind_speed': base_wind,
            'base_rainfall': base_rain,
            
            'load_true': load_true,
            'hour': hour,
            'month': month,
        }
    
    def compare_methods_on_extreme_weather(self,
                                             scenario_data: Dict,
                                             original_model_predictions: pd.DataFrame,
                                             pdf_method_predictions: pd.DataFrame = None,
                                             quantiles: List[float] = None,
                                             confidence_levels: List[float] = None) -> Dict:
        """
        对比不同方法在极端天气下的性能
        
        Parameters:
        -----------
        scenario_data : 场景数据
        original_model_predictions : 原始分位数回归模型预测
        pdf_method_predictions : PDF方法预测（可选）
        quantiles : 分位数列表
        confidence_levels : 置信水平列表
        
        Returns:
        --------
        comparison_results : 对比结果
        """
        if quantiles is None:
            quantiles = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
        if confidence_levels is None:
            confidence_levels = [0.5, 0.8, 0.9, 0.95]
        
        y_true = scenario_data['load_true']
        
        results = {
            'scenario_info': {
                'type': scenario_data['scenario_type'],
                'intensity': scenario_data['intensity'],
                'n_samples': len(y_true),
            },
            'methods': {}
        }
        
        print(f"\n评估原始分位数回归方法...")
        orig_evaluation = self._evaluate_method(
            y_true, original_model_predictions, quantiles, confidence_levels
        )
        results['methods']['original_quantile_regression'] = orig_evaluation
        
        if pdf_method_predictions is not None:
            print(f"\n评估PDF插值方法...")
            pdf_evaluation = self._evaluate_method(
                y_true, pdf_method_predictions, quantiles, confidence_levels
            )
            results['methods']['pdf_interpolation'] = pdf_evaluation
            
            results['improvement'] = self._calculate_improvement(
                orig_evaluation, pdf_evaluation
            )
        
        if 'ensemble_temperature' in scenario_data:
            print(f"\n评估集合预报方法...")
            ensemble_crps = CRPSEvaluator.crps_from_ensemble(
                y_true, scenario_data['ensemble_temperature']
            )
            results['ensemble_crps'] = ensemble_crps
        
        return results
    
    def _evaluate_method(self,
                          y_true: np.ndarray,
                          predictions: pd.DataFrame,
                          quantiles: List[float],
                          confidence_levels: List[float]) -> Dict:
        """
        评估单个方法的性能
        
        Parameters:
        -----------
        y_true : 真实值
        predictions : 预测结果
        quantiles : 分位数列表
        confidence_levels : 置信水平列表
        
        Returns:
        --------
        evaluation : 评估结果
        """
        evaluation = {}
        
        print("  计算CRPS评分...")
        quantile_preds_dict = {}
        for q in quantiles:
            col_name = f'q_{q}'
            if col_name in predictions.columns:
                quantile_preds_dict[q] = predictions[col_name].values
        
        if quantile_preds_dict:
            crps = CRPSEvaluator.crps_from_quantiles(
                y_true, quantile_preds_dict, list(quantile_preds_dict.keys())
            )
            evaluation['crps'] = crps
            print(f"    CRPS: {crps:.4f}")
        
        print("  计算预测区间覆盖率...")
        coverage_results = {}
        
        for cl in confidence_levels:
            alpha = (1 - cl) / 2
            lower_q = alpha
            upper_q = 1 - alpha
            
            lower_col = f'q_{lower_q}'
            upper_col = f'q_{upper_q}'
            
            if lower_col in predictions.columns and upper_col in predictions.columns:
                lower = predictions[lower_col].values
                upper = predictions[upper_col].values
                
                picp = self.evaluator.calculate_picp(y_true, lower, upper)
                sharpness = self.evaluator.calculate_sharpness(lower, upper)
                interval_score = self.evaluator.calculate_interval_score(
                    y_true, lower, upper, alpha=1-cl
                )
                
                coverage_results[cl] = {
                    'nominal_coverage': cl,
                    'actual_coverage': picp,
                    'coverage_error': picp - cl,
                    'sharpness': sharpness,
                    'interval_score': interval_score,
                }
                
                print(f"    {cl*100:.0f}% 区间: PICP={picp:.2%}, 锐度={sharpness:.2f}")
        
        evaluation['coverage_analysis'] = coverage_results
        
        return evaluation
    
    def _calculate_improvement(self,
                                 original_eval: Dict,
                                 pdf_eval: Dict) -> Dict:
        """
        计算PDF方法相对于原始方法的改进
        
        Parameters:
        -----------
        original_eval : 原始方法评估结果
        pdf_eval : PDF方法评估结果
        
        Returns:
        --------
        improvement : 改进结果
        """
        improvement = {}
        
        if 'crps' in original_eval and 'crps' in pdf_eval:
            crps_improvement = (original_eval['crps'] - pdf_eval['crps']) / original_eval['crps'] * 100
            improvement['crps_improvement_percent'] = crps_improvement
            print(f"\nCRPS改进: {crps_improvement:.2f}%")
        
        if 'coverage_analysis' in original_eval and 'coverage_analysis' in pdf_eval:
            coverage_improvements = {}
            
            for cl in original_eval['coverage_analysis'].keys():
                if cl in pdf_eval['coverage_analysis']:
                    orig_cov = original_eval['coverage_analysis'][cl]
                    pdf_cov = pdf_eval['coverage_analysis'][cl]
                    
                    orig_coverage_error = abs(orig_cov['coverage_error'])
                    pdf_coverage_error = abs(pdf_cov['coverage_error'])
                    
                    error_reduction = (orig_coverage_error - pdf_coverage_error)
                    error_reduction_percent = (error_reduction / orig_coverage_error * 100) if orig_coverage_error > 0 else 0
                    
                    sharpness_improvement = (orig_cov['sharpness'] - pdf_cov['sharpness']) / orig_cov['sharpness'] * 100
                    
                    coverage_improvements[cl] = {
                        'original_coverage_error': orig_coverage_error,
                        'pdf_coverage_error': pdf_coverage_error,
                        'error_reduction_absolute': error_reduction,
                        'error_reduction_percent': error_reduction_percent,
                        'sharpness_improvement_percent': sharpness_improvement,
                    }
            
            improvement['coverage_improvements'] = coverage_improvements
        
        return improvement
    
    def run_comprehensive_typhoon_test(self,
                                         model_predict_func: Callable,
                                         n_scenarios: int = 5) -> pd.DataFrame:
        """
        运行全面的台风场景测试
        
        Parameters:
        -----------
        model_predict_func : 模型预测函数
        n_scenarios : 每个强度测试的场景数量
        
        Returns:
        --------
        results_df : 结果DataFrame
        """
        all_results = []
        
        intensities = ['weak', 'moderate', 'strong', 'super']
        
        for intensity in intensities:
            print(f"\n{'='*50}")
            print(f"测试台风强度: {intensity}")
            print(f"{'='*50}")
            
            for scenario_idx in range(n_scenarios):
                print(f"\n场景 {scenario_idx + 1}/{n_scenarios}")
                
                scenario_data = self.generate_typhoon_scenario(
                    n_samples=72,
                    intensity=intensity,
                    base_temperature=30.0 + np.random.normal(0, 2),
                    base_humidity=75.0 + np.random.normal(0, 5)
                )
                
                predictions = model_predict_func(scenario_data)
                
                quantiles = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
                quantile_preds_dict = {}
                for q in quantiles:
                    col_name = f'q_{q}'
                    if col_name in predictions.columns:
                        quantile_preds_dict[q] = predictions[col_name].values
                
                crps = CRPSEvaluator.crps_from_quantiles(
                    scenario_data['load_true'],
                    quantile_preds_dict,
                    list(quantile_preds_dict.keys())
                )
                
                result_row = {
                    'scenario_type': 'typhoon',
                    'intensity': intensity,
                    'scenario_idx': scenario_idx,
                    'crps': crps,
                    'max_wind': scenario_data['base_wind_speed'].max(),
                    'max_rain': scenario_data['base_rainfall'].max(),
                    'max_temp_drop': scenario_data['base_temperature'].min() - 30.0,
                }
                
                for cl in [0.9, 0.95]:
                    alpha = (1 - cl) / 2
                    lower_q = alpha
                    upper_q = 1 - alpha
                    
                    lower_col = f'q_{lower_q}'
                    upper_col = f'q_{upper_q}'
                    
                    if lower_col in predictions.columns and upper_col in predictions.columns:
                        lower = predictions[lower_col].values
                        upper = predictions[upper_col].values
                        
                        picp = self.evaluator.calculate_picp(
                            scenario_data['load_true'], lower, upper
                        )
                        sharpness = self.evaluator.calculate_sharpness(lower, upper)
                        
                        result_row[f'picp_{int(cl*100)}'] = picp
                        result_row[f'sharpness_{int(cl*100)}'] = sharpness
                
                all_results.append(result_row)
        
        return pd.DataFrame(all_results)


if __name__ == "__main__":
    print("=" * 60)
    print("极端天气场景测试")
    print("=" * 60)
    
    tester = ExtremeWeatherTester(random_seed=42)
    
    print("\n1. 生成台风场景:")
    typhoon_data = tester.generate_typhoon_scenario(
        n_samples=72,
        intensity='strong',
        base_temperature=30.0,
        base_humidity=75.0
    )
    
    print(f"   场景类型: {typhoon_data['scenario_type']}")
    print(f"   强度: {typhoon_data['intensity']}")
    print(f"   样本数: {typhoon_data['n_samples']}")
    print(f"   最大风速: {typhoon_data['base_wind_speed'].max():.2f} m/s")
    print(f"   最大降雨: {typhoon_data['base_rainfall'].max():.2f} mm/h")
    print(f"   温度范围: [{typhoon_data['base_temperature'].min():.1f}, {typhoon_data['base_temperature'].max():.1f}] °C")
    print(f"   负荷范围: [{typhoon_data['load_true'].min():.1f}, {typhoon_data['load_true'].max():.1f}]")
    
    print("\n2. 生成极端高温场景:")
    heat_data = tester.generate_extreme_temperature_scenario(
        n_samples=168,
        scenario_type='extreme_heat',
        intensity='severe'
    )
    
    print(f"   场景类型: {heat_data['scenario_type']}")
    print(f"   强度: {heat_data['intensity']}")
    print(f"   温度范围: [{heat_data['base_temperature'].min():.1f}, {heat_data['base_temperature'].max():.1f}] °C")
    
    print("\n3. 生成极端低温场景:")
    cold_data = tester.generate_extreme_temperature_scenario(
        n_samples=168,
        scenario_type='extreme_cold',
        intensity='severe'
    )
    
    print(f"   场景类型: {cold_data['scenario_type']}")
    print(f"   强度: {cold_data['intensity']}")
    print(f"   温度范围: [{cold_data['base_temperature'].min():.1f}, {cold_data['base_temperature'].max():.1f}] °C")
    
    print("\n" + "=" * 60)
    print("测试完成!")
    print("=" * 60)
