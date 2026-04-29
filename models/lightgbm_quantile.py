import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional, Any
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from config.settings import QUANTILES, MODEL_PARAMS


class LightGBMQuantileRegressor:
    """LightGBM分位数回归模型"""
    
    def __init__(self, quantiles: List[float] = None, params: Dict = None):
        self.quantiles = quantiles or QUANTILES
        self.params = params or MODEL_PARAMS['lightgbm'].copy()
        self.models: Dict[float, lgb.LGBMRegressor] = {}
        self.feature_names = None
        self.is_trained = False
        
    def _get_quantile_loss(self, alpha: float) -> callable:
        """获取分位数损失函数"""
        def quantile_objective(y_true, y_pred):
            residual = y_true - y_pred
            grad = np.where(residual > 0, -alpha, -(1 - alpha))
            hess = np.ones_like(y_pred)
            return grad, hess
        return quantile_objective
    
    def fit(self, X_train: pd.DataFrame, y_train: pd.Series,
            X_val: pd.DataFrame = None, y_val: pd.Series = None,
            early_stopping_rounds: int = 50,
            verbose: int = 0) -> 'LightGBMQuantileRegressor:
        """训练每个分位数的模型"""
        self.feature_names = X_train.columns.tolist()
        
        train_data = lgb.Dataset(X_train, label=y_train)
        
        valid_sets = [train_data]
        if X_val is not None and y_val is not None:
            valid_data = lgb.Dataset(X_val, label=y_val)
            valid_sets.append(valid_data)
        
        print(f"\n开始训练LightGBM分位数回归模型...")
        print(f"分位数列表: {self.quantiles}")
        
        for q in self.quantiles:
            print(f"\n训练分位数: {q}")
            
            params = self.params.copy()
            params['alpha'] = q
            
            if 'objective' in params and params['objective'] == 'quantile':
                pass
            
            model = lgb.LGBMRegressor(**params)
            
            if X_val is not None and y_val is not None:
                model.fit(
                    X_train, y_train,
                    eval_set=[(X_val, y_val)],
                    early_stopping_rounds=early_stopping_rounds,
                    verbose=verbose
                )
            else:
                model.fit(X_train, y_train, verbose=verbose)
            
            self.models[q] = model
            print(f"  分位数 {q} 模型训练完成")
        
        self.is_trained = True
        print(f"\n所有分位数模型训练完成!")
        
        return self
    
    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """预测所有分位数"""
        if not self.is_trained:
            raise ValueError("模型尚未训练，请先调用 fit() 方法")
        
        predictions = {}
        for q, model in self.models.items():
            predictions[f'q_{q}'] = model.predict(X)
        
        return pd.DataFrame(predictions, index=X.index)
    
    def predict_interval(self, X: pd.DataFrame, 
                         lower_quantile: float = 0.05,
                         upper_quantile: float = 0.95) -> Tuple[np.ndarray, np.ndarray]:
        """预测区间"""
        if lower_quantile not in self.quantiles:
            raise ValueError(f"低分位数 {lower_quantile} 未训练")
        if upper_quantile not in self.quantiles:
            raise ValueError(f"高分位数 {upper_quantile} 未训练")
        
        lower = self.models[lower_quantile].predict(X)
        upper = self.models[upper_quantile].predict(X)
        
        return lower, upper
    
    def get_feature_importance(self, quantile: float = None,
                                importance_type: str = 'gain') -> pd.DataFrame:
        """获取特征重要性"""
        if quantile is not None:
            if quantile not in self.models:
                raise ValueError(f"分位数 {quantile} 未训练")
            
            model = self.models[quantile]
            importance = model.feature_importances_
            return pd.DataFrame({
                'feature': self.feature_names,
                'importance': importance
            }).sort_values('importance', ascending=False)
        else:
            all_importance = {}
            for q, model in self.models.items():
                all_importance[q] = model.feature_importances_
            
            df = pd.DataFrame(all_importance, index=self.feature_names)
            df['mean_importance'] = df.mean(axis=1)
            return df.sort_values('mean_importance', ascending=False)
    
    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """评估模型性能"""
        predictions = self.predict(X)
        
        metrics = {}
        
        for q in self.quantiles:
            pred = predictions[f'q_{q}']
            residual = y - pred
            
            pinball_loss = np.mean(np.where(residual >= 0, 
                                               q * residual, 
                                               (1 - q) * (-residual)))
            
            metrics[f'pinball_loss_q{q}'] = pinball_loss
        
        q50_pred = predictions.get('q_0.5', None)
        if q50_pred is not None:
            metrics['rmse'] = np.sqrt(mean_squared_error(y, q50_pred))
            metrics['mae'] = mean_absolute_error(y, q50_pred)
        
        return metrics
    
    def save(self, filepath: str):
        """保存模型"""
        joblib.dump({
            'models': self.models,
            'quantiles': self.quantiles,
            'params': self.params,
            'feature_names': self.feature_names,
            'is_trained': self.is_trained
        }, filepath)
        print(f"模型已保存到: {filepath}")
    
    def load(self, filepath: str) -> 'LightGBMQuantileRegressor':
        """加载模型"""
        data = joblib.load(filepath)
        self.models = data['models']
        self.quantiles = data['quantiles']
        self.params = data['params']
        self.feature_names = data['feature_names']
        self.is_trained = data['is_trained']
        print(f"模型已从 {filepath} 加载")
        return self


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    """计算分位数损失（Pinball Loss）"""
    residual = y_true - y_pred
    loss = np.mean(np.where(residual >= 0, 
                             alpha * residual, 
                             (1 - alpha) * (-residual)))
    return loss


def combined_quantile_loss(y_true: np.ndarray, predictions: Dict[float, np.ndarray],
                        quantiles: List[float]) -> float:
    """计算组合分位数损失"""
    total_loss = 0.0
    for q in quantiles:
        total_loss += pinball_loss(y_true, predictions[q], q)
    return total_loss / len(quantiles)


def train_lightgbm_quantile(X_train: pd.DataFrame, y_train: pd.Series,
                               X_val: pd.DataFrame = None, y_val: pd.Series = None,
                               quantiles: List[float] = None,
                               params: Dict = None,
                               early_stopping_rounds: int = 50) -> LightGBMQuantileRegressor:
    """训练LightGBM分位数回归模型的便捷函数"""
    model = LightGBMQuantileRegressor(quantiles=quantiles, params=params)
    model.fit(X_train, y_train, X_val, y_val, early_stopping_rounds)
    return model


if __name__ == "__main__":
    from features.preprocessing import preprocess_pipeline
    from config.settings import DATA_DIR
    
    data_path = DATA_DIR / 'electricity_load_data.csv'
    
    if data_path.exists():
        print("加载预处理数据...")
        result = preprocess_pipeline(str(data_path))
        
        print("\n训练LightGBM分位数回归模型...")
        model = train_lightgbm_quantile(
            result['X_train'], result['y_train'],
            result['X_val'], result['y_val']
        )
        
        print("\n评估模型...")
        metrics = model.evaluate(result['X_test'], result['y_test'])
        print(f"\n测试集评估指标:")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")
        
        print("\n预测示例...")
        predictions = model.predict(result['X_test'].head(5))
        print(predictions)
        
        print("\n特征重要性...")
        importance = model.get_feature_importance()
        print(importance)
    else:
        print(f"数据文件不存在: {data_path}")
