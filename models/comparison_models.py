import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Any
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from config.settings import QUANTILES, MODEL_PARAMS


class GBRQuantileRegressor:
    """梯度提升回归树分位数回归模型"""
    
    def __init__(self, quantiles: List[float] = None, params: Dict = None):
        self.quantiles = quantiles or QUANTILES
        self.params = params or MODEL_PARAMS['gbr'].copy()
        self.models: Dict[float, GradientBoostingRegressor] = {}
        self.feature_names = None
        self.is_trained = False
        self.best_iterations_: Dict[float, int] = {}
        
    def fit(self, X_train: pd.DataFrame, y_train: pd.Series,
            X_val: pd.DataFrame = None, y_val: pd.Series = None,
            early_stopping_rounds: int = 20,
            verbose: int = 0) -> 'GBRQuantileRegressor':
        """
        训练每个分位数的模型，支持早停
        
        当提供验证集时，使用验证集监控损失并早停
        """
        self.feature_names = X_train.columns.tolist()
        
        print(f"\n开始训练GBR分位数回归模型...")
        print(f"分位数列表: {self.quantiles}")
        
        use_early_stopping = X_val is not None and y_val is not None
        
        if use_early_stopping:
            print(f"使用早停机制: early_stopping_rounds={early_stopping_rounds}")
        
        for q in self.quantiles:
            print(f"\n训练分位数: {q}")
            
            params = self.params.copy()
            params['loss'] = 'quantile'
            params['alpha'] = q
            
            model = GradientBoostingRegressor(**params)
            
            if use_early_stopping:
                n_estimators = params.get('n_estimators', 100)
                best_iter = n_estimators
                best_val_loss = float('inf')
                patience_counter = 0
                
                model.warm_start = True
                
                for i in range(1, n_estimators + 1):
                    model.set_params(n_estimators=i)
                    model.fit(X_train, y_train)
                    
                    val_pred = model.predict(X_val)
                    residual = y_val - val_pred
                    val_loss = np.mean(np.where(residual >= 0, 
                                                 q * residual, 
                                                 (1 - q) * (-residual)))
                    
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_iter = i
                        patience_counter = 0
                    else:
                        patience_counter += 1
                    
                    if verbose > 0 and i % verbose == 0:
                        print(f"  Iteration {i}, Val Pinball Loss: {val_loss:.4f}")
                    
                    if patience_counter >= early_stopping_rounds:
                        print(f"  早停于迭代 {i}, 最佳迭代: {best_iter}")
                        break
                
                model.set_params(n_estimators=best_iter, warm_start=False)
                model.fit(X_train, y_train)
                self.best_iterations_[q] = best_iter
            else:
                model.fit(X_train, y_train)
            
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
    
    def get_feature_importance(self, quantile: float = None) -> pd.DataFrame:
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
        import joblib
        joblib.dump({
            'models': self.models,
            'quantiles': self.quantiles,
            'params': self.params,
            'feature_names': self.feature_names,
            'is_trained': self.is_trained
        }, filepath)
        print(f"模型已保存到: {filepath}")
    
    def load(self, filepath: str) -> 'GBRQuantileRegressor':
        """加载模型"""
        import joblib
        data = joblib.load(filepath)
        self.models = data['models']
        self.quantiles = data['quantiles']
        self.params = data['params']
        self.feature_names = data['feature_names']
        self.is_trained = data['is_trained']
        print(f"模型已从 {filepath} 加载")
        return self


class NeuralQuantileRegressor:
    """基于神经网络的分位数回归模型（模拟深度信念网络）"""
    
    def __init__(self, quantiles: List[float] = None, params: Dict = None):
        self.quantiles = quantiles or QUANTILES
        self.params = params or MODEL_PARAMS['dbn'].copy()
        self.models: Dict[float, Any] = {}
        self.feature_names = None
        self.is_trained = False
        self._scaler_X = None
        self._scaler_y = None
        
    def _build_model(self, input_dim: int, quantile: float) -> Any:
        """构建神经网络模型"""
        try:
            import torch
            import torch.nn as nn
            from torch.utils.data import DataLoader, TensorDataset
            
            hidden_layers = self.params.get('hidden_layers', [128, 64, 32])
            dropout_rate = self.params.get('dropout_rate', 0.2)
            
            layers = []
            prev_dim = input_dim
            
            for hidden_dim in hidden_layers:
                layers.extend([
                    nn.Linear(prev_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout_rate),
                    nn.BatchNorm1d(hidden_dim)
                ])
                prev_dim = hidden_dim
            
            layers.append(nn.Linear(prev_dim, 1))
            
            model = nn.Sequential(*layers)
            
            return model
        except ImportError:
            print("PyTorch 未安装，使用简化版线性模型")
            return None
    
    def _quantile_loss(self, y_pred: Any, y_true: Any, quantile: float) -> Any:
        """分位数损失函数"""
        try:
            import torch
            residual = y_true - y_pred
            return torch.mean(torch.max(quantile * residual, (quantile - 1) * residual))
        except ImportError:
            residual = y_true - y_pred
            return np.mean(np.maximum(quantile * residual, (quantile - 1) * residual))
    
    def fit(self, X_train: pd.DataFrame, y_train: pd.Series,
            X_val: pd.DataFrame = None, y_val: pd.Series = None) -> 'NeuralQuantileRegressor':
        """训练模型"""
        self.feature_names = X_train.columns.tolist()
        
        print(f"\n开始训练神经网络分位数回归模型...")
        print(f"分位数列表: {self.quantiles}")
        
        try:
            import torch
            import torch.optim as optim
            from torch.utils.data import DataLoader, TensorDataset
            
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            print(f"使用设备: {device}")
            
            X_train_tensor = torch.FloatTensor(X_train.values).to(device)
            y_train_tensor = torch.FloatTensor(y_train.values).reshape(-1, 1).to(device)
            
            if X_val is not None and y_val is not None:
                X_val_tensor = torch.FloatTensor(X_val.values).to(device)
                y_val_tensor = torch.FloatTensor(y_val.values).reshape(-1, 1).to(device)
            
            batch_size = self.params.get('batch_size', 64)
            epochs = self.params.get('epochs', 100)
            learning_rate = self.params.get('learning_rate', 0.001)
            
            train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            
            input_dim = X_train.shape[1]
            
            for q in self.quantiles:
                print(f"\n训练分位数: {q}")
                
                model = self._build_model(input_dim, q)
                model = model.to(device)
                optimizer = optim.Adam(model.parameters(), lr=learning_rate)
                scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)
                
                best_val_loss = float('inf')
                patience = 10
                patience_counter = 0
                
                for epoch in range(epochs):
                    model.train()
                    train_loss = 0.0
                    
                    for batch_X, batch_y in train_loader:
                        optimizer.zero_grad()
                        outputs = model(batch_X)
                        loss = self._quantile_loss(outputs, batch_y, q)
                        loss.backward()
                        optimizer.step()
                        train_loss += loss.item()
                    
                    train_loss /= len(train_loader)
                    
                    if X_val is not None and y_val is not None:
                        model.eval()
                        with torch.no_grad():
                            val_outputs = model(X_val_tensor)
                            val_loss = self._quantile_loss(val_outputs, y_val_tensor, q).item()
                        
                        if val_loss < best_val_loss:
                            best_val_loss = val_loss
                            patience_counter = 0
                        else:
                            patience_counter += 1
                        
                        if (epoch + 1) % 20 == 0:
                            print(f"  Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
                        
                        if patience_counter >= patience:
                            print(f"  早停于 Epoch {epoch+1}")
                            break
                    else:
                        if (epoch + 1) % 20 == 0:
                            print(f"  Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.4f}")
                    
                    scheduler.step()
                
                self.models[q] = model.to('cpu')
                print(f"  分位数 {q} 模型训练完成")
            
            self.is_trained = True
            
        except ImportError:
            print("\nPyTorch 未安装，使用简化版线性分位数回归")
            self._fit_simple(X_train, y_train)
        
        return self
    
    def _fit_simple(self, X_train: pd.DataFrame, y_train: pd.Series):
        """简化版训练（当PyTorch不可用时）"""
        from sklearn.linear_model import QuantileRegressor
        
        for q in self.quantiles:
            print(f"\n训练简化版分位数: {q}")
            
            model = QuantileRegressor(quantile=q, alpha=0.1, solver='highs')
            model.fit(X_train, y_train)
            
            self.models[q] = model
            print(f"  分位数 {q} 模型训练完成")
        
        self.is_trained = True
    
    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """预测所有分位数"""
        if not self.is_trained:
            raise ValueError("模型尚未训练，请先调用 fit() 方法")
        
        predictions = {}
        
        try:
            import torch
            device = torch.device('cpu')
            
            X_tensor = torch.FloatTensor(X.values).to(device)
            
            for q, model in self.models.items():
                model.eval()
                with torch.no_grad():
                    pred = model(X_tensor).numpy().flatten()
                predictions[f'q_{q}'] = pred
        except ImportError:
            for q, model in self.models.items():
                predictions[f'q_{q}'] = model.predict(X)
        
        return pd.DataFrame(predictions, index=X.index)
    
    def predict_interval(self, X: pd.DataFrame, 
                         lower_quantile: float = 0.05,
                         upper_quantile: float = 0.95) -> Tuple[np.ndarray, np.ndarray]:
        """预测区间"""
        predictions = self.predict(X)
        
        lower_col = f'q_{lower_quantile}'
        upper_col = f'q_{upper_quantile}'
        
        if lower_col not in predictions.columns:
            raise ValueError(f"低分位数 {lower_quantile} 未训练")
        if upper_col not in predictions.columns:
            raise ValueError(f"高分位数 {upper_quantile} 未训练")
        
        return predictions[lower_col].values, predictions[upper_col].values
    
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
        import joblib
        joblib.dump({
            'models': self.models,
            'quantiles': self.quantiles,
            'params': self.params,
            'feature_names': self.feature_names,
            'is_trained': self.is_trained
        }, filepath)
        print(f"模型已保存到: {filepath}")
    
    def load(self, filepath: str) -> 'NeuralQuantileRegressor':
        """加载模型"""
        import joblib
        data = joblib.load(filepath)
        self.models = data['models']
        self.quantiles = data['quantiles']
        self.params = data['params']
        self.feature_names = data['feature_names']
        self.is_trained = data['is_trained']
        print(f"模型已从 {filepath} 加载")
        return self


if __name__ == "__main__":
    np.random.seed(42)
    
    n_samples = 1000
    X = pd.DataFrame({
        'feature1': np.random.randn(n_samples),
        'feature2': np.random.randn(n_samples),
        'feature3': np.random.randn(n_samples),
    })
    
    y = 10 * X['feature1'] + 5 * X['feature2'] + np.random.randn(n_samples) * 2
    
    print("=" * 60)
    print("测试对比模型")
    print("=" * 60)
    
    print("\n1. 测试 GBR 分位数回归模型:")
    gbr_model = GBRQuantileRegressor(quantiles=[0.1, 0.5, 0.9])
    gbr_model.fit(X, y)
    
    gbr_preds = gbr_model.predict(X.head(5))
    print("\nGBR 预测结果 (前5条):")
    print(gbr_preds)
    
    gbr_metrics = gbr_model.evaluate(X, y)
    print("\nGBR 评估指标:")
    for k, v in gbr_metrics.items():
        print(f"  {k}: {v:.4f}")
    
    print("\n2. 测试神经网络分位数回归模型:")
    nn_model = NeuralQuantileRegressor(quantiles=[0.1, 0.5, 0.9], 
                                          params={'epochs': 10, 'batch_size': 32})
    nn_model.fit(X, y)
    
    nn_preds = nn_model.predict(X.head(5))
    print("\n神经网络预测结果 (前5条):")
    print(nn_preds)
    
    nn_metrics = nn_model.evaluate(X, y)
    print("\n神经网络评估指标:")
    for k, v in nn_metrics.items():
        print(f"  {k}: {v:.4f}")
    
    print("\n" + "=" * 60)
    print("测试完成!")
    print("=" * 60)
