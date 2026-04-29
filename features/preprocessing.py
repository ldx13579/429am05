import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_selection import mutual_info_regression, SelectKBest, RFE
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from config.settings import FEATURES, EVALUATION


class DataPreprocessor:
    """数据预处理器"""
    
    def __init__(self, target_col: str = 'electricity_load'):
        self.target_col = target_col
        self.scalers = {}
        self.feature_importance = None
        
    def load_data(self, file_path: str) -> pd.DataFrame:
        """加载数据"""
        df = pd.read_csv(file_path, index_col=0, parse_dates=True)
        return df
    
    def split_time_series(self, df: pd.DataFrame, 
                          test_size: float = None,
                          validation_size: float = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        按时间序列分割数据，避免数据泄露
        
        分割策略:
        - 训练集: 最早的 (1 - test_size - validation_size) 比例的数据
        - 验证集: 紧随训练集之后的 validation_size 比例的数据
        - 测试集: 最后的 test_size 比例的数据
        
        验证集起点严格基于训练集结束时间，确保没有未来数据泄露
        """
        if test_size is None:
            test_size = EVALUATION['test_size']
        if validation_size is None:
            validation_size = EVALUATION['validation_size']
        
        if test_size + validation_size >= 1.0:
            raise ValueError("test_size + validation_size 必须小于 1.0")
        
        if not isinstance(df.index, pd.DatetimeIndex):
            if isinstance(df.index, pd.RangeIndex) or df.index.is_monotonic_increasing:
                pass
            else:
                raise ValueError("DataFrame 必须具有 DatetimeIndex 或单调递增的索引以进行时间序列分割")
        
        n = len(df)
        
        train_ratio = 1.0 - test_size - validation_size
        
        train_end_idx = int(n * train_ratio)
        val_end_idx = int(n * (train_ratio + validation_size))
        
        train_df = df.iloc[:train_end_idx].copy()
        val_df = df.iloc[train_end_idx:val_end_idx].copy()
        test_df = df.iloc[val_end_idx:].copy()
        
        if isinstance(df.index, pd.DatetimeIndex):
            self._split_info = {
                'train_start': str(train_df.index[0]),
                'train_end': str(train_df.index[-1]),
                'val_start': str(val_df.index[0]),
                'val_end': str(val_df.index[-1]),
                'test_start': str(test_df.index[0]),
                'test_end': str(test_df.index[-1]),
                'train_samples': len(train_df),
                'val_samples': len(val_df),
                'test_samples': len(test_df),
            }
            
            if train_df.index[-1] >= val_df.index[0]:
                raise ValueError("数据分割错误: 训练集结束时间 >= 验证集开始时间")
            if val_df.index[-1] >= test_df.index[0]:
                raise ValueError("数据分割错误: 验证集结束时间 >= 测试集开始时间")
        
        return train_df, val_df, test_df
    
    def get_split_info(self) -> Dict:
        """获取数据分割信息"""
        if hasattr(self, '_split_info'):
            return self._split_info
        return {}
    
    def separate_features_target(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """分离特征和目标变量"""
        X = df.drop(columns=[self.target_col])
        y = df[self.target_col]
        return X, y
    
    def scale_features(self, train_df: pd.DataFrame, 
                       val_df: pd.DataFrame = None,
                       test_df: pd.DataFrame = None,
                       method: str = 'standard') -> Tuple:
        """特征标准化/归一化"""
        feature_cols = train_df.drop(columns=[self.target_col]).columns.tolist()
        
        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'minmax':
            scaler = MinMaxScaler()
        else:
            raise ValueError(f"不支持的缩放方法: {method}")
        
        train_scaled = train_df.copy()
        train_scaled[feature_cols] = scaler.fit_transform(train_df[feature_cols])
        
        self.scalers[method] = scaler
        
        result = [train_scaled]
        
        if val_df is not None:
            val_scaled = val_df.copy()
            val_scaled[feature_cols] = scaler.transform(val_df[feature_cols])
            result.append(val_scaled)
        
        if test_df is not None:
            test_scaled = test_df.copy()
            test_scaled[feature_cols] = scaler.transform(test_df[feature_cols])
            result.append(test_scaled)
        
        return tuple(result) if len(result) > 1 else result[0]
    
    def inverse_transform_target(self, y_scaled: np.ndarray, 
                                 method: str = 'standard') -> np.ndarray:
        """逆转换目标变量"""
        if method not in self.scalers:
            raise ValueError(f"未找到方法 {method} 的缩放器")
        
        scaler = self.scalers[method]
        return scaler.inverse_transform(y_scaled.reshape(-1, 1)).flatten()


class DynamicFeatureSelector:
    """动态特征选择器"""
    
    DEFAULT_K_RATIO = 0.7
    MIN_K = 5
    MAX_K = 30
    
    def __init__(self, feature_groups: Dict = None, k_ratio: float = None):
        self.feature_groups = feature_groups or FEATURES
        self.selected_features = None
        self.feature_scores = None
        self.k_ratio = k_ratio or self.DEFAULT_K_RATIO
        
    def _calculate_dynamic_k(self, n_features: int, k: int = None) -> int:
        """
        按特征总数的比例动态确定k值
        
        规则:
        - 如果k已指定，使用k值
        - 否则使用 k_ratio * n_features
        - 结果在 [MIN_K, MAX_K] 范围内，但不超过 n_features
        """
        if k is not None:
            return min(k, n_features)
        
        k_calculated = int(n_features * self.k_ratio)
        
        k_final = max(self.MIN_K, min(k_calculated, self.MAX_K, n_features))
        
        return k_final
    
    def get_all_features(self) -> List[str]:
        """获取所有特征"""
        all_features = []
        for features in self.feature_groups.values():
            all_features.extend(features)
        return all_features
    
    def select_by_correlation(self, X: pd.DataFrame, y: pd.Series, 
                               threshold: float = 0.1) -> List[str]:
        """基于相关性选择特征"""
        correlations = X.corrwith(y).abs()
        selected = correlations[correlations > threshold].index.tolist()
        return selected
    
    def select_by_mutual_info(self, X: pd.DataFrame, y: pd.Series,
                               k: int = None) -> List[str]:
        """
        基于互信息选择特征
        
        k值按特征总数的比例动态确定
        """
        k = self._calculate_dynamic_k(X.shape[1], k)
        
        selector = SelectKBest(score_func=mutual_info_regression, k=k)
        selector.fit(X, y)
        
        scores = pd.Series(selector.scores_, index=X.columns)
        self.feature_scores = scores.sort_values(ascending=False)
        
        selected = X.columns[selector.get_support()].tolist()
        return selected
    
    def select_by_rfe(self, X: pd.DataFrame, y: pd.Series,
                       n_features: int = None,
                       estimator: Any = None) -> List[str]:
        """
        基于递归特征消除选择特征
        
        n_features按特征总数的比例动态确定
        """
        n_features = self._calculate_dynamic_k(X.shape[1], n_features)
        
        if estimator is None:
            estimator = RandomForestRegressor(n_estimators=50, random_state=42)
        
        selector = RFE(estimator, n_features_to_select=n_features)
        selector.fit(X, y)
        
        selected = X.columns[selector.get_support()].tolist()
        return selected
    
    def select_by_group(self, X: pd.DataFrame, y: pd.Series,
                        groups: List[str] = None) -> Dict[str, List[str]]:
        """按特征组选择"""
        if groups is None:
            groups = list(self.feature_groups.keys())
        
        selected_by_group = {}
        for group in groups:
            if group in self.feature_groups:
                group_features = [f for f in self.feature_groups[group] if f in X.columns]
                selected_by_group[group] = group_features
        
        return selected_by_group
    
    def dynamic_selection(self, X: pd.DataFrame, y: pd.Series,
                          method: str = 'hybrid',
                          k: int = None) -> List[str]:
        """
        动态特征选择：组合多种方法
        
        k值按特征总数的比例动态确定
        """
        k = self._calculate_dynamic_k(X.shape[1], k)
        
        if method == 'correlation':
            selected = self.select_by_correlation(X, y)
        elif method == 'mutual_info':
            selected = self.select_by_mutual_info(X, y, k)
        elif method == 'rfe':
            selected = self.select_by_rfe(X, y, k)
        elif method == 'hybrid':
            corr_features = self.select_by_correlation(X, y)
            mi_features = self.select_by_mutual_info(X, y, k)
            rfe_features = self.select_by_rfe(X, y, k)
            
            from collections import Counter
            all_selected = corr_features + mi_features + rfe_features
            feature_counts = Counter(all_selected)
            
            selected = [f for f, count in feature_counts.most_common(k)]
        else:
            raise ValueError(f"不支持的特征选择方法: {method}")
        
        self.selected_features = selected
        return selected
    
    def get_feature_scores(self) -> pd.Series:
        """获取特征重要性分数"""
        return self.feature_scores


def create_cyclical_features(df: pd.DataFrame) -> pd.DataFrame:
    """创建周期性特征（将小时、星期、月份转换为正弦余弦特征）"""
    result_df = df.copy()
    
    if 'hour' in result_df.columns:
        result_df['hour_sin'] = np.sin(2 * np.pi * result_df['hour'] / 24)
        result_df['hour_cos'] = np.cos(2 * np.pi * result_df['hour'] / 24)
        result_df = result_df.drop(columns=['hour'])
    
    if 'day_of_week' in result_df.columns:
        result_df['day_sin'] = np.sin(2 * np.pi * result_df['day_of_week'] / 7)
        result_df['day_cos'] = np.cos(2 * np.pi * result_df['day_of_week'] / 7)
        result_df = result_df.drop(columns=['day_of_week'])
    
    if 'month' in result_df.columns:
        result_df['month_sin'] = np.sin(2 * np.pi * result_df['month'] / 12)
        result_df['month_cos'] = np.cos(2 * np.pi * result_df['month'] / 12)
        result_df = result_df.drop(columns=['month'])
    
    return result_df


def create_temperature_features(df: pd.DataFrame) -> pd.DataFrame:
    """创建温度相关特征（制冷/制热需求）"""
    result_df = df.copy()
    
    if 'temperature' in result_df.columns:
        result_df['cooling_degree'] = np.maximum(0, result_df['temperature'] - 26)
        result_df['heating_degree'] = np.maximum(0, 18 - result_df['temperature'])
        
        temp_bins = [-15, 0, 10, 20, 26, 32, 45]
        result_df['temperature_bin'] = pd.cut(result_df['temperature'], bins=temp_bins, 
                                                 labels=range(len(temp_bins)-1))
    
    return result_df


def create_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """创建特征交互项"""
    result_df = df.copy()
    
    if all(col in result_df.columns for col in ['temperature', 'humidity']):
        result_df['temp_humidity_interaction'] = result_df['temperature'] * result_df['humidity'] / 100
    
    if all(col in result_df.columns for col in ['solar_radiation', 'temperature']):
        result_df['solar_temp_interaction'] = result_df['solar_radiation'] * result_df['temperature'] / 100
    
    if 'is_holiday' in result_df.columns and 'is_weekend' in result_df.columns:
        result_df['is_holiday_or_weekend'] = ((result_df['is_holiday'] == 1) | 
                                                 (result_df['is_weekend'] == 1)).astype(int)
    
    return result_df


def preprocess_pipeline(file_path: str, 
                        use_cyclical: bool = True,
                        use_temp_features: bool = True,
                        use_interactions: bool = True,
                        feature_selection_method: str = 'hybrid',
                        n_selected_features: int = None) -> Dict:
    """完整的数据预处理管道"""
    print("=" * 60)
    print("开始数据预处理")
    print("=" * 60)
    
    preprocessor = DataPreprocessor()
    
    print("\n1. 加载数据...")
    df = preprocessor.load_data(file_path)
    print(f"数据形状: {df.shape}")
    
    print("\n2. 特征工程...")
    if use_cyclical:
        print("  - 创建周期性特征...")
        df = create_cyclical_features(df)
    
    if use_temp_features:
        print("  - 创建温度相关特征...")
        df = create_temperature_features(df)
    
    if use_interactions:
        print("  - 创建特征交互项...")
        df = create_interaction_features(df)
    
    print("\n3. 时间序列分割...")
    train_df, val_df, test_df = preprocessor.split_time_series(df)
    print(f"训练集: {train_df.shape}, 验证集: {val_df.shape}, 测试集: {test_df.shape}")
    
    print("\n4. 特征标准化...")
    train_scaled, val_scaled, test_scaled = preprocessor.scale_features(
        train_df, val_df, test_df, method='standard'
    )
    
    print("\n5. 分离特征和目标...")
    X_train, y_train = preprocessor.separate_features_target(train_scaled)
    X_val, y_val = preprocessor.separate_features_target(val_scaled)
    X_test, y_test = preprocessor.separate_features_target(test_scaled)
    
    print("\n6. 动态特征选择...")
    selector = DynamicFeatureSelector()
    
    selected_features = selector.dynamic_selection(
        X_train, y_train,
        method=feature_selection_method,
        k=n_selected_features
    )
    
    print(f"选择的特征: {selected_features}")
    
    X_train_selected = X_train[selected_features]
    X_val_selected = X_val[selected_features]
    X_test_selected = X_test[selected_features]
    
    feature_scores = selector.get_feature_scores()
    if feature_scores is not None:
        print("\n特征重要性分数:")
        print(feature_scores)
    
    result = {
        'X_train': X_train_selected,
        'y_train': y_train,
        'X_val': X_val_selected,
        'y_val': y_val,
        'X_test': X_test_selected,
        'y_test': y_test,
        'selected_features': selected_features,
        'feature_scores': feature_scores,
        'preprocessor': preprocessor,
        'selector': selector,
        'original_df': df
    }
    
    print("\n" + "=" * 60)
    print("数据预处理完成!")
    print("=" * 60)
    
    return result


if __name__ == "__main__":
    from config.settings import DATA_DIR
    
    data_path = DATA_DIR / 'electricity_load_data.csv'
    
    if data_path.exists():
        result = preprocess_pipeline(
            str(data_path),
            feature_selection_method='hybrid',
            n_selected_features=10
        )
        print(f"\n训练集特征形状: {result['X_train'].shape}")
        print(f"选择的特征: {result['selected_features']}")
    else:
        print(f"数据文件不存在: {data_path}")
        print("请先运行 data/generate_data.py 生成数据")
