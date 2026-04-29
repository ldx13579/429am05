import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
from datetime import datetime, timedelta
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))


@dataclass
class EnsembleMember:
    """集合预报成员"""
    member_id: int
    member_name: str
    perturbation_type: str
    bias: float
    variance_scale: float


class MeteorologicalEnsembleGenerator:
    """
    气象集合预报数据生成器
    
    生成多成员的气象集合预报，模拟真实数值天气预报(NWP)的不确定性。
    支持：
    1. 多成员温度预报
    2. 多成员降雨量预报
    3. 多成员风速、湿度预报
    4. 台风等极端天气场景模拟
    5. 集合统计信息计算
    """
    
    DEFAULT_MEMBERS = [
        EnsembleMember(0, 'control', 'control', 0.0, 1.0),
        EnsembleMember(1, 'pert_pos_1', 'initial', 0.5, 1.2),
        EnsembleMember(2, 'pert_neg_1', 'initial', -0.5, 1.2),
        EnsembleMember(3, 'pert_pos_2', 'model', 0.8, 1.5),
        EnsembleMember(4, 'pert_neg_2', 'model', -0.8, 1.5),
        EnsembleMember(5, 'stoch_1', 'stochastic', 0.3, 1.3),
        EnsembleMember(6, 'stoch_2', 'stochastic', -0.3, 1.3),
        EnsembleMember(7, 'multi_1', 'multimodel', 1.0, 1.1),
        EnsembleMember(8, 'multi_2', 'multimodel', -1.0, 1.1),
        EnsembleMember(9, 'hybrid', 'hybrid', 0.0, 1.4),
    ]
    
    def __init__(self, n_members: int = 10, random_seed: int = 42):
        """
        初始化集合预报生成器
        
        Parameters:
        -----------
        n_members : 集合成员数量
        random_seed : 随机种子
        """
        self.n_members = min(n_members, len(self.DEFAULT_MEMBERS))
        self.members = self.DEFAULT_MEMBERS[:self.n_members]
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
    def generate_ensemble_temperature(self, 
                                        base_temperature: np.ndarray,
                                        hour: np.ndarray,
                                        month: np.ndarray,
                                        uncertainty_scale: float = 1.0) -> np.ndarray:
        """
        生成多成员温度集合预报
        
        Parameters:
        -----------
        base_temperature : 基础温度（控制预报）
        hour : 小时 (0-23)
        month : 月份 (1-12)
        uncertainty_scale : 不确定性缩放因子
        
        Returns:
        --------
        ensemble_temp : shape (n_samples, n_members) 的温度集合
        """
        n_samples = len(base_temperature)
        ensemble_temp = np.zeros((n_samples, self.n_members))
        
        diurnal_variation = 2.0 * np.sin(2 * np.pi * (hour - 14) / 24)
        seasonal_variation = 1.5 * np.sin(2 * np.pi * (month - 7) / 12)
        
        for i, member in enumerate(self.members):
            temp_perturbation = (
                np.random.normal(0, 1.5, n_samples) * member.variance_scale +
                member.bias +
                diurnal_variation * np.random.uniform(0.5, 1.5) +
                seasonal_variation * np.random.uniform(0.5, 1.5)
            ) * uncertainty_scale
            
            if member.perturbation_type == 'stochastic':
                random_walk = np.cumsum(np.random.normal(0, 0.3, n_samples))
                temp_perturbation += random_walk * 0.5
            elif member.perturbation_type == 'multimodel':
                model_bias = np.random.choice([-2, -1, 0, 1, 2], n_samples, 
                                               p=[0.1, 0.2, 0.4, 0.2, 0.1])
                temp_perturbation += model_bias
            
            ensemble_temp[:, i] = base_temperature + temp_perturbation
        
        return ensemble_temp
    
    def generate_ensemble_rainfall(self,
                                     base_rainfall: np.ndarray,
                                     temperature: np.ndarray,
                                     humidity: np.ndarray,
                                     uncertainty_scale: float = 1.0) -> np.ndarray:
        """
        生成多成员降雨量集合预报
        
        降雨量预报通常具有更大的不确定性，使用对数正态分布模拟
        
        Parameters:
        -----------
        base_rainfall : 基础降雨量
        temperature : 温度
        humidity : 湿度
        uncertainty_scale : 不确定性缩放因子
        
        Returns:
        --------
        ensemble_rain : shape (n_samples, n_members) 的降雨量集合
        """
        n_samples = len(base_rainfall)
        ensemble_rain = np.zeros((n_samples, self.n_members))
        
        convective_potential = np.maximum(0, temperature - 20) * (humidity - 50) / 100
        
        for i, member in enumerate(self.members):
            rain_perturbation = np.zeros(n_samples)
            
            rain_mask = base_rainfall > 0.1
            
            if np.any(rain_mask):
                log_rain = np.log(base_rainfall[rain_mask] + 1e-6)
                log_rain_perturbed = (
                    log_rain + 
                    np.random.normal(member.bias * 0.1, 0.5 * member.variance_scale, 
                                     np.sum(rain_mask)) * uncertainty_scale
                )
                rain_perturbation[rain_mask] = np.exp(log_rain_perturbed) - 1e-6
            
            dry_mask = ~rain_mask
            rain_prob = 0.1 * (1 + convective_potential[dry_mask] / 10)
            random_rain = np.random.uniform(0, 1, np.sum(dry_mask)) < rain_prob
            
            if np.any(random_rain):
                rain_perturbation[dry_mask][random_rain] = np.random.lognormal(
                    np.log(2), 0.8, np.sum(random_rain)
                ) * member.variance_scale
            
            ensemble_rain[:, i] = rain_perturbation
        
        return np.maximum(0, ensemble_rain)
    
    def generate_ensemble_wind_speed(self,
                                       base_wind: np.ndarray,
                                       month: np.ndarray,
                                       uncertainty_scale: float = 1.0) -> np.ndarray:
        """
        生成多成员风速集合预报
        
        Parameters:
        -----------
        base_wind : 基础风速
        month : 月份
        uncertainty_scale : 不确定性缩放因子
        
        Returns:
        --------
        ensemble_wind : shape (n_samples, n_members) 的风速集合
        """
        n_samples = len(base_wind)
        ensemble_wind = np.zeros((n_samples, self.n_members))
        
        seasonal_wind_variation = 0.5 + 0.5 * np.sin(2 * np.pi * (month - 3) / 12)
        
        for i, member in enumerate(self.members):
            wind_perturbation = (
                np.random.gamma(2, 1, n_samples) * member.variance_scale - 2 +
                member.bias * 0.5 +
                seasonal_wind_variation * np.random.uniform(-1, 1, n_samples)
            ) * uncertainty_scale
            
            ensemble_wind[:, i] = np.maximum(0, base_wind + wind_perturbation)
        
        return ensemble_wind
    
    def generate_ensemble_humidity(self,
                                     base_humidity: np.ndarray,
                                     temperature: np.ndarray,
                                     uncertainty_scale: float = 1.0) -> np.ndarray:
        """
        生成多成员湿度集合预报
        
        Parameters:
        -----------
        base_humidity : 基础湿度
        temperature : 温度
        uncertainty_scale : 不确定性缩放因子
        
        Returns:
        --------
        ensemble_humidity : shape (n_samples, n_members) 的湿度集合
        """
        n_samples = len(base_humidity)
        ensemble_humidity = np.zeros((n_samples, self.n_members))
        
        temp_effect = -0.5 * (temperature - 20) / 10
        
        for i, member in enumerate(self.members):
            humidity_perturbation = (
                np.random.normal(0, 3, n_samples) * member.variance_scale +
                member.bias * 2 +
                temp_effect * np.random.uniform(0.5, 1.5, n_samples)
            ) * uncertainty_scale
            
            ensemble_humidity[:, i] = np.clip(
                base_humidity + humidity_perturbation, 10, 100
            )
        
        return ensemble_humidity
    
    def generate_typhoon_scenario(self,
                                    n_samples: int,
                                    typhoon_intensity: str = 'strong') -> Dict[str, np.ndarray]:
        """
        生成台风极端天气场景
        
        Parameters:
        -----------
        n_samples : 样本数量（小时）
        typhoon_intensity : 台风强度 ('weak', 'moderate', 'strong', 'super')
        
        Returns:
        --------
        typhoon_data : 包含台风特征的字典
        """
        intensity_params = {
            'weak': {'wind_scale': 1.5, 'rain_scale': 2.0, 'temp_drop': 3},
            'moderate': {'wind_scale': 2.0, 'rain_scale': 3.0, 'temp_drop': 5},
            'strong': {'wind_scale': 3.0, 'rain_scale': 5.0, 'temp_drop': 7},
            'super': {'wind_scale': 4.0, 'rain_scale': 8.0, 'temp_drop': 10},
        }
        
        params = intensity_params.get(typhoon_intensity, intensity_params['strong'])
        
        time_idx = np.arange(n_samples)
        typhoon_center = n_samples // 2
        
        distance = np.abs(time_idx - typhoon_center)
        typhoon_profile = np.exp(-distance ** 2 / (2 * (n_samples / 6) ** 2))
        
        base_wind = 10 + params['wind_scale'] * 10 * typhoon_profile
        base_rain = params['rain_scale'] * 50 * typhoon_profile
        base_temp = 28 - params['temp_drop'] * typhoon_profile
        base_humidity = 85 + 10 * typhoon_profile
        
        hour = np.tile(np.arange(24), n_samples // 24 + 1)[:n_samples]
        month = np.ones(n_samples) * 8
        
        ensemble_temp = self.generate_ensemble_temperature(
            base_temp, hour, month, uncertainty_scale=1.5
        )
        ensemble_rain = self.generate_ensemble_rainfall(
            base_rain, base_temp, base_humidity, uncertainty_scale=2.0
        )
        ensemble_wind = self.generate_ensemble_wind_speed(
            base_wind, month, uncertainty_scale=1.5
        )
        ensemble_humidity = self.generate_ensemble_humidity(
            base_humidity, base_temp, uncertainty_scale=1.2
        )
        
        return {
            'ensemble_temperature': ensemble_temp,
            'ensemble_rainfall': ensemble_rain,
            'ensemble_wind_speed': ensemble_wind,
            'ensemble_humidity': ensemble_humidity,
            'base_temperature': base_temp,
            'base_rainfall': base_rain,
            'base_wind_speed': base_wind,
            'base_humidity': base_humidity,
            'typhoon_profile': typhoon_profile,
            'typhoon_intensity': typhoon_intensity,
            'hour': hour,
            'month': month,
        }
    
    def calculate_ensemble_statistics(self, ensemble_data: np.ndarray) -> Dict:
        """
        计算集合统计信息
        
        Parameters:
        -----------
        ensemble_data : shape (n_samples, n_members) 的集合数据
        
        Returns:
        --------
        stats : 包含统计信息的字典
        """
        if len(ensemble_data.shape) != 2:
            raise ValueError("集合数据应为2维数组 (n_samples, n_members)")
        
        stats = {
            'mean': np.mean(ensemble_data, axis=1),
            'median': np.median(ensemble_data, axis=1),
            'std': np.std(ensemble_data, axis=1),
            'min': np.min(ensemble_data, axis=1),
            'max': np.max(ensemble_data, axis=1),
            'q10': np.percentile(ensemble_data, 10, axis=1),
            'q25': np.percentile(ensemble_data, 25, axis=1),
            'q50': np.percentile(ensemble_data, 50, axis=1),
            'q75': np.percentile(ensemble_data, 75, axis=1),
            'q90': np.percentile(ensemble_data, 90, axis=1),
            'spread': np.percentile(ensemble_data, 90, axis=1) - 
                     np.percentile(ensemble_data, 10, axis=1),
        }
        
        return stats
    
    def generate_full_ensemble(self,
                                base_features: pd.DataFrame,
                                feature_mapping: Dict[str, str] = None) -> Dict[str, np.ndarray]:
        """
        从基础特征生成完整的集合预报
        
        Parameters:
        -----------
        base_features : 包含基础气象特征的DataFrame
        feature_mapping : 列名映射 {'temperature': 'temperature_col', ...}
        
        Returns:
        --------
        ensemble_data : 包含所有集合预报的字典
        """
        default_mapping = {
            'temperature': 'temperature',
            'humidity': 'humidity',
            'wind_speed': 'wind_speed',
            'rainfall': None,
            'hour': 'hour',
            'month': 'month',
        }
        
        if feature_mapping:
            default_mapping.update(feature_mapping)
        
        hour = base_features.get(default_mapping['hour'], 
                                  base_features.index.hour if hasattr(base_features.index, 'hour') 
                                  else np.zeros(len(base_features))).values
        month = base_features.get(default_mapping['month'],
                                   base_features.index.month if hasattr(base_features.index, 'month')
                                   else np.ones(len(base_features)) * 6).values
        
        ensemble_data = {}
        
        temp_col = default_mapping.get('temperature')
        if temp_col and temp_col in base_features.columns:
            base_temp = base_features[temp_col].values
            ensemble_data['temperature'] = self.generate_ensemble_temperature(
                base_temp, hour, month
            )
            ensemble_data['base_temperature'] = base_temp
        
        humidity_col = default_mapping.get('humidity')
        if humidity_col and humidity_col in base_features.columns:
            base_humidity = base_features[humidity_col].values
            base_temp = ensemble_data.get('base_temperature', 
                                          np.ones(len(base_features)) * 20)
            ensemble_data['humidity'] = self.generate_ensemble_humidity(
                base_humidity, base_temp
            )
            ensemble_data['base_humidity'] = base_humidity
        
        wind_col = default_mapping.get('wind_speed')
        if wind_col and wind_col in base_features.columns:
            base_wind = base_features[wind_col].values
            ensemble_data['wind_speed'] = self.generate_ensemble_wind_speed(
                base_wind, month
            )
            ensemble_data['base_wind_speed'] = base_wind
        
        rain_col = default_mapping.get('rainfall')
        if rain_col and rain_col in base_features.columns:
            base_rain = base_features[rain_col].values
            base_temp = ensemble_data.get('base_temperature',
                                          np.ones(len(base_features)) * 20)
            base_humidity = ensemble_data.get('base_humidity',
                                               np.ones(len(base_features)) * 60)
            ensemble_data['rainfall'] = self.generate_ensemble_rainfall(
                base_rain, base_temp, base_humidity
            )
            ensemble_data['base_rainfall'] = base_rain
        
        ensemble_data['hour'] = hour
        ensemble_data['month'] = month
        
        return ensemble_data


def create_ensemble_features(ensemble_data: Dict[str, np.ndarray]) -> pd.DataFrame:
    """
    从集合预报数据创建特征（用于模型训练）
    
    计算集合统计特征：均值、标准差、分位数等
    
    Parameters:
    -----------
    ensemble_data : 集合预报数据字典
    
    Returns:
    --------
    features_df : 包含集合统计特征的DataFrame
    """
    features = {}
    
    for var_name in ['temperature', 'humidity', 'wind_speed', 'rainfall']:
        if var_name in ensemble_data:
            data = ensemble_data[var_name]
            stats = {
                f'{var_name}_ensemble_mean': np.mean(data, axis=1),
                f'{var_name}_ensemble_std': np.std(data, axis=1),
                f'{var_name}_ensemble_q10': np.percentile(data, 10, axis=1),
                f'{var_name}_ensemble_q90': np.percentile(data, 90, axis=1),
                f'{var_name}_ensemble_spread': (
                    np.percentile(data, 90, axis=1) - 
                    np.percentile(data, 10, axis=1)
                ),
            }
            features.update(stats)
    
    return pd.DataFrame(features)


if __name__ == "__main__":
    print("=" * 60)
    print("气象集合预报生成器测试")
    print("=" * 60)
    
    generator = MeteorologicalEnsembleGenerator(n_members=10, random_seed=42)
    
    print(f"\n集合成员: {generator.n_members}")
    for member in generator.members:
        print(f"  {member.member_id}: {member.member_name} "
              f"(类型: {member.perturbation_type}, "
              f"偏差: {member.bias}, 方差缩放: {member.variance_scale})")
    
    print("\n1. 测试常规集合预报生成:")
    
    n_samples = 100
    base_temp = 20 + 10 * np.sin(np.linspace(0, 4 * np.pi, n_samples))
    base_humidity = 60 + 15 * np.cos(np.linspace(0, 2 * np.pi, n_samples))
    base_wind = 5 + 3 * np.random.rand(n_samples)
    base_rain = np.where(np.random.rand(n_samples) > 0.7,
                         np.random.lognormal(1, 1, n_samples), 0)
    hour = np.tile(np.arange(24), n_samples // 24 + 1)[:n_samples]
    month = np.ones(n_samples) * 7
    
    ensemble_temp = generator.generate_ensemble_temperature(
        base_temp, hour, month
    )
    print(f"   温度集合形状: {ensemble_temp.shape}")
    
    stats = generator.calculate_ensemble_statistics(ensemble_temp)
    print(f"   温度统计:")
    print(f"     均值范围: [{stats['mean'].min():.2f}, {stats['mean'].max():.2f}]")
    print(f"     标准差范围: [{stats['std'].min():.2f}, {stats['std'].max():.2f}]")
    print(f"     集合离散度 (q90-q10): [{stats['spread'].min():.2f}, {stats['spread'].max():.2f}]")
    
    print("\n2. 测试台风极端天气场景:")
    
    typhoon_data = generator.generate_typhoon_scenario(
        n_samples=72, typhoon_intensity='strong'
    )
    
    print(f"   台风强度: {typhoon_data['typhoon_intensity']}")
    print(f"   温度集合形状: {typhoon_data['ensemble_temperature'].shape}")
    print(f"   降雨集合形状: {typhoon_data['ensemble_rainfall'].shape}")
    print(f"   风速集合形状: {typhoon_data['ensemble_wind_speed'].shape}")
    
    wind_stats = generator.calculate_ensemble_statistics(
        typhoon_data['ensemble_wind_speed']
    )
    print(f"   最大风速均值: {wind_stats['mean'].max():.2f} m/s")
    
    rain_stats = generator.calculate_ensemble_statistics(
        typhoon_data['ensemble_rainfall']
    )
    print(f"   最大降雨量均值: {rain_stats['mean'].max():.2f} mm/h")
    
    print("\n3. 测试集合特征创建:")
    
    ensemble_dict = {
        'temperature': ensemble_temp,
        'humidity': generator.generate_ensemble_humidity(base_humidity, base_temp),
        'wind_speed': generator.generate_ensemble_wind_speed(base_wind, month),
        'rainfall': generator.generate_ensemble_rainfall(base_rain, base_temp, base_humidity),
    }
    
    ensemble_features = create_ensemble_features(ensemble_dict)
    print(f"   集合特征形状: {ensemble_features.shape}")
    print(f"   特征列: {list(ensemble_features.columns)}")
    
    print("\n" + "=" * 60)
    print("测试完成!")
    print("=" * 60)
