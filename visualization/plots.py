import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Any
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from config.settings import RESULTS_DIR, QUANTILES


class Visualizer:
    """结果可视化器"""
    
    def __init__(self, output_dir: str = None):
        self.output_dir = Path(output_dir) if output_dir else RESULTS_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._matplotlib_available = self._check_matplotlib()
        
    def _check_matplotlib(self) -> bool:
        """检查matplotlib是否可用"""
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            return True
        except ImportError:
            print("警告: matplotlib未安装，将无法生成图表")
            return False
    
    def plot_prediction_intervals(self, y_true: pd.Series,
                                     predictions: pd.DataFrame,
                                     lower_quantile: float = 0.05,
                                     upper_quantile: float = 0.95,
                                     title: str = "预测区间可视化",
                                     n_samples: int = 200) -> Dict:
        """
        绘制预测区间图
        
        Parameters:
        -----------
        y_true : 真实值
        predictions : 预测结果DataFrame
        lower_quantile : 下限分位数
        upper_quantile : 上限分位数
        title : 图表标题
        n_samples : 显示的样本数
        
        Returns:
        --------
        plot_info : 图表信息
        """
        if not self._matplotlib_available:
            return {'error': 'matplotlib not available'}
        
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        lower_col = f'q_{lower_quantile}'
        upper_col = f'q_{upper_quantile}'
        median_col = 'q_0.5'
        
        if lower_col not in predictions.columns or upper_col not in predictions.columns:
            return {'error': f'Quantile columns {lower_col} or {upper_col} not found'}
        
        if len(y_true) > n_samples:
            indices = np.random.choice(len(y_true), n_samples, replace=False)
            indices = np.sort(indices)
            y_true_plot = y_true.iloc[indices]
            lower_plot = predictions[lower_col].iloc[indices]
            upper_plot = predictions[upper_col].iloc[indices]
            if median_col in predictions.columns:
                median_plot = predictions[median_col].iloc[indices]
            else:
                median_plot = None
        else:
            y_true_plot = y_true
            lower_plot = predictions[lower_col]
            upper_plot = predictions[upper_col]
            median_plot = predictions[median_col] if median_col in predictions.columns else None
        
        fig, ax = plt.subplots(figsize=(14, 7))
        
        x = np.arange(len(y_true_plot))
        
        ax.fill_between(x, lower_plot, upper_plot, alpha=0.3, color='blue', 
                        label=f'预测区间 [{lower_quantile}, {upper_quantile}]')
        
        if median_plot is not None:
            ax.plot(x, median_plot, color='orange', linewidth=2, label='中位数预测 (q=0.5)')
        
        ax.scatter(x, y_true_plot, color='red', s=15, alpha=0.7, label='真实值')
        
        in_interval = ((y_true_plot >= lower_plot) & (y_true_plot <= upper_plot))
        ax.scatter(x[in_interval], y_true_plot[in_interval], color='green', s=15, alpha=0.7, 
                   label='在区间内')
        ax.scatter(x[~in_interval], y_true_plot[~in_interval], color='purple', s=15, alpha=0.7,
                   label='在区间外')
        
        ax.set_xlabel('样本索引')
        ax.set_ylabel('电力负荷')
        ax.set_title(title)
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        coverage = in_interval.mean() * 100
        ax.text(0.02, 0.98, f'实际覆盖率: {coverage:.1f}%', transform=ax.transAxes,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        output_path = self.output_dir / 'prediction_intervals.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return {
            'path': str(output_path),
            'coverage': coverage,
            'n_samples': len(y_true_plot),
            'in_interval': int(in_interval.sum()),
            'out_of_interval': int((~in_interval).sum())
        }
    
    def plot_quantile_comparison(self, y_true: pd.Series,
                                   predictions: pd.DataFrame,
                                   quantiles: List[float] = None,
                                   title: str = "多分位数预测对比") -> Dict:
        """
        绘制多分位数预测对比图
        
        Parameters:
        -----------
        y_true : 真实值
        predictions : 预测结果DataFrame
        quantiles : 分位数列表
        title : 图表标题
        
        Returns:
        --------
        plot_info : 图表信息
        """
        if not self._matplotlib_available:
            return {'error': 'matplotlib not available'}
        
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        if quantiles is None:
            quantiles = []
            for col in predictions.columns:
                if col.startswith('q_'):
                    try:
                        q = float(col.replace('q_', ''))
                        quantiles.append(q)
                    except:
                        pass
            quantiles = sorted(quantiles)
        
        n_samples = min(100, len(y_true))
        indices = np.sort(np.random.choice(len(y_true), n_samples, replace=False))
        
        fig, axes = plt.subplots(len(quantiles), 1, figsize=(12, 4 * len(quantiles)))
        if len(quantiles) == 1:
            axes = [axes]
        
        for ax, q in zip(axes, quantiles):
            col = f'q_{q}'
            if col not in predictions.columns:
                continue
            
            pred = predictions[col].iloc[indices]
            true = y_true.iloc[indices]
            x = np.arange(len(true))
            
            ax.scatter(x, true, color='red', s=20, alpha=0.6, label='真实值')
            ax.scatter(x, pred, color='blue', s=20, alpha=0.6, label=f'预测 (q={q})')
            
            for i in range(len(x)):
                ax.plot([x[i], x[i]], [true.iloc[i], pred.iloc[i]], 
                        color='gray', alpha=0.3, linewidth=1)
            
            residual = true - pred
            pinball = np.mean(np.where(residual >= 0, q * residual, (1 - q) * (-residual)))
            
            ax.set_xlabel('样本索引')
            ax.set_ylabel('电力负荷')
            ax.set_title(f'分位数 {q} 预测 (Pinball Loss: {pinball:.3f})')
            ax.legend(loc='best')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        output_path = self.output_dir / 'quantile_comparison.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return {
            'path': str(output_path),
            'quantiles': quantiles,
            'n_samples': n_samples
        }
    
    def plot_feature_importance(self, feature_importance: pd.DataFrame,
                                 quantile: float = None,
                                 top_n: int = 15,
                                 title: str = "特征重要性") -> Dict:
        """
        绘制特征重要性图
        
        Parameters:
        -----------
        feature_importance : 特征重要性DataFrame
        quantile : 分位数
        top_n : 显示前N个特征
        title : 图表标题
        
        Returns:
        --------
        plot_info : 图表信息
        """
        if not self._matplotlib_available:
            return {'error': 'matplotlib not available'}
        
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        if 'feature' not in feature_importance.columns:
            return {'error': 'feature column not found in feature_importance'}
        
        importance_col = 'mean_abs_shap' if 'mean_abs_shap' in feature_importance.columns else 'importance'
        
        if importance_col not in feature_importance.columns:
            return {'error': f'{importance_col} column not found'}
        
        df_plot = feature_importance.head(top_n).copy()
        df_plot = df_plot.sort_values(importance_col, ascending=True)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        colors = plt.cm.viridis(np.linspace(0, 1, len(df_plot)))
        bars = ax.barh(df_plot['feature'], df_plot[importance_col], color=colors)
        
        ax.set_xlabel(f'重要性 ({importance_col})')
        ax.set_ylabel('特征')
        
        if quantile is not None:
            ax.set_title(f'{title} (分位数 q={quantile})')
        else:
            ax.set_title(title)
        
        ax.grid(True, alpha=0.3, axis='x')
        
        for i, (bar, value) in enumerate(zip(bars, df_plot[importance_col])):
            ax.text(value, i, f' {value:.4f}', va='center', fontsize=9)
        
        plt.tight_layout()
        output_path = self.output_dir / f'feature_importance_{quantile if quantile else "all"}.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return {
            'path': str(output_path),
            'quantile': quantile,
            'top_features': df_plot['feature'].tolist(),
            'top_importance': df_plot[importance_col].tolist()
        }
    
    def plot_coverage_comparison(self, eval_results: Dict,
                                  title: str = "预测区间覆盖率对比") -> Dict:
        """
        绘制覆盖率对比图
        
        Parameters:
        -----------
        eval_results : 评估结果
        title : 图表标题
        
        Returns:
        --------
        plot_info : 图表信息
        """
        if not self._matplotlib_available:
            return {'error': 'matplotlib not available'}
        
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        intervals = eval_results.get('interval_evaluations', {})
        
        if not intervals:
            return {'error': 'No interval evaluations found'}
        
        interval_names = []
        nominal_coverages = []
        actual_coverages = []
        sharpness_values = []
        
        for name, metrics in intervals.items():
            interval_names.append(name)
            nominal_coverages.append(metrics.get('nominal_coverage', 0) * 100)
            actual_coverages.append(metrics.get('picp', 0) * 100)
            sharpness_values.append(metrics.get('sharpness', 0))
        
        x = np.arange(len(interval_names))
        width = 0.35
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        bars1 = ax1.bar(x - width/2, nominal_coverages, width, label='标称覆盖率', alpha=0.7)
        bars2 = ax1.bar(x + width/2, actual_coverages, width, label='实际覆盖率 (PICP)', alpha=0.7)
        
        ax1.set_xlabel('预测区间')
        ax1.set_ylabel('覆盖率 (%)')
        ax1.set_title(title)
        ax1.set_xticks(x)
        ax1.set_xticklabels(interval_names)
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3, axis='y')
        ax1.axhline(y=95, color='gray', linestyle='--', alpha=0.5, label='95%参考线')
        
        for bar1, bar2, nom, actual in zip(bars1, bars2, nominal_coverages, actual_coverages):
            ax1.text(bar1.get_x() + bar1.get_width()/2, bar1.get_height(), 
                    f'{nom:.1f}%', ha='center', va='bottom', fontsize=8)
            ax1.text(bar2.get_x() + bar2.get_width()/2, bar2.get_height(), 
                    f'{actual:.1f}%', ha='center', va='bottom', fontsize=8)
        
        bars3 = ax2.bar(interval_names, sharpness_values, color='orange', alpha=0.7)
        ax2.set_xlabel('预测区间')
        ax2.set_ylabel('锐度 (平均区间宽度)')
        ax2.set_title('预测区间锐度对比')
        ax2.grid(True, alpha=0.3, axis='y')
        
        for bar, sharp in zip(bars3, sharpness_values):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height(), 
                    f'{sharp:.2f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        output_path = self.output_dir / 'coverage_comparison.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return {
            'path': str(output_path),
            'intervals': interval_names,
            'nominal_coverages': nominal_coverages,
            'actual_coverages': actual_coverages,
            'sharpness_values': sharpness_values
        }
    
    def plot_robustness_comparison(self, comparison_df: pd.DataFrame,
                                     title: str = "模型鲁棒性对比") -> Dict:
        """
        绘制模型鲁棒性对比图
        
        Parameters:
        -----------
        comparison_df : 比较DataFrame
        title : 图表标题
        
        Returns:
        --------
        plot_info : 图表信息
        """
        if not self._matplotlib_available:
            return {'error': 'matplotlib not available'}
        
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        if comparison_df.empty:
            return {'error': 'Empty comparison DataFrame'}
        
        models = comparison_df['model'].unique()
        conditions = comparison_df['condition'].unique()
        
        metric_cols = [col for col in comparison_df.columns 
                      if col not in ['model', 'condition', 'condition_name', 'sample_count']]
        
        if not metric_cols:
            return {'error': 'No metric columns found'}
        
        n_metrics = min(3, len(metric_cols))
        metric_cols = metric_cols[:n_metrics]
        
        fig, axes = plt.subplots(len(metric_cols), 1, figsize=(12, 5 * len(metric_cols)))
        if len(metric_cols) == 1:
            axes = [axes]
        
        x = np.arange(len(conditions))
        width = 0.8 / len(models)
        
        for ax, metric in zip(axes, metric_cols):
            for i, model in enumerate(models):
                model_data = comparison_df[comparison_df['model'] == model]
                values = []
                for cond in conditions:
                    cond_data = model_data[model_data['condition'] == cond]
                    if len(cond_data) > 0:
                        values.append(cond_data[metric].values[0])
                    else:
                        values.append(0)
                
                ax.bar(x + i * width - width * (len(models)-1) / 2, values, width, 
                       label=model, alpha=0.7)
            
            ax.set_xlabel('天气条件')
            ax.set_ylabel(metric)
            ax.set_title(f'{title} - {metric}')
            ax.set_xticks(x)
            ax.set_xticklabels(conditions, rotation=45)
            ax.legend(loc='best')
            ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        output_path = self.output_dir / 'robustness_comparison.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return {
            'path': str(output_path),
            'models': models.tolist(),
            'conditions': conditions.tolist(),
            'metrics': metric_cols
        }
    
    def plot_shap_summary(self, shap_values: np.ndarray,
                          X: pd.DataFrame,
                          quantile: float = None,
                          title: str = "SHAP值汇总") -> Dict:
        """
        绘制SHAP值汇总图（简化版，不依赖shap库的绘图）
        
        Parameters:
        -----------
        shap_values : SHAP值数组
        X : 特征数据
        quantile : 分位数
        title : 图表标题
        
        Returns:
        --------
        plot_info : 图表信息
        """
        if not self._matplotlib_available:
            return {'error': 'matplotlib not available'}
        
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
        
        feature_importance = pd.DataFrame({
            'feature': X.columns.tolist(),
            'mean_abs_shap': mean_abs_shap
        }).sort_values('mean_abs_shap', ascending=False)
        
        return self.plot_feature_importance(feature_importance, quantile=quantile, title=title)
    
    def plot_direction_analysis(self, direction_df: pd.DataFrame,
                                  title: str = "特征影响方向分析") -> Dict:
        """
        绘制特征影响方向分析图
        
        Parameters:
        -----------
        direction_df : 方向分析DataFrame
        title : 图表标题
        
        Returns:
        --------
        plot_info : 图表信息
        """
        if not self._matplotlib_available:
            return {'error': 'matplotlib not available'}
        
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        if direction_df.empty:
            return {'error': 'Empty direction DataFrame'}
        
        quantiles = direction_df['quantile'].unique()
        features = direction_df['feature'].unique()
        
        if len(quantiles) == 0 or len(features) == 0:
            return {'error': 'No quantiles or features found'}
        
        n_features = min(10, len(features))
        top_features = features[:n_features]
        
        fig, axes = plt.subplots(len(quantiles), 1, figsize=(12, 4 * len(quantiles)))
        if len(quantiles) == 1:
            axes = [axes]
        
        for ax, q in zip(axes, quantiles):
            q_data = direction_df[direction_df['quantile'] == q]
            
            features_plot = []
            pos_pcts = []
            neg_pcts = []
            
            for feat in top_features:
                feat_data = q_data[q_data['feature'] == feat]
                if len(feat_data) > 0:
                    features_plot.append(feat)
                    pos_pcts.append(feat_data['positive_percentage'].values[0])
                    neg_pcts.append(feat_data['negative_percentage'].values[0])
            
            x = np.arange(len(features_plot))
            width = 0.35
            
            ax.bar(x - width/2, pos_pcts, width, label='正向影响', color='green', alpha=0.7)
            ax.bar(x + width/2, neg_pcts, width, label='负向影响', color='red', alpha=0.7)
            
            ax.set_xlabel('特征')
            ax.set_ylabel('影响比例 (%)')
            ax.set_title(f'分位数 q={q} 的特征影响方向')
            ax.set_xticks(x)
            ax.set_xticklabels(features_plot, rotation=45)
            ax.legend(loc='best')
            ax.grid(True, alpha=0.3, axis='y')
            ax.set_ylim(0, 100)
        
        plt.tight_layout()
        output_path = self.output_dir / 'direction_analysis.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return {
            'path': str(output_path),
            'quantiles': quantiles.tolist(),
            'features': features_plot if 'features_plot' in dir() else []
        }


def save_results_to_csv(results: Dict, output_dir: str = None):
    """
    保存结果到CSV文件
    
    Parameters:
    -----------
    results : 结果字典
    output_dir : 输出目录
    """
    output_dir = Path(output_dir) if output_dir else RESULTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if 'evaluation' in results:
        eval_results = results['evaluation']
        
        intervals = eval_results.get('interval_evaluations', {})
        if intervals:
            interval_data = []
            for name, metrics in intervals.items():
                row = {'interval': name}
                row.update(metrics)
                interval_data.append(row)
            
            interval_df = pd.DataFrame(interval_data)
            interval_df.to_csv(output_dir / 'interval_evaluation.csv', index=False)
    
    if 'robustness' in results:
        robustness = results['robustness']
        comparison_df = robustness.get('comparison_summary', pd.DataFrame())
        if not comparison_df.empty:
            comparison_df.to_csv(output_dir / 'robustness_comparison.csv', index=False)
    
    if 'shap' in results:
        shap_results = results['shap']
        
        for q, analysis in shap_results.get('quantile_analysis', {}).items():
            fi = analysis.get('feature_importance', pd.DataFrame())
            if not fi.empty:
                fi.to_csv(output_dir / f'feature_importance_q{q}.csv', index=False)


if __name__ == "__main__":
    print("=" * 60)
    print("可视化模块测试")
    print("=" * 60)
    
    try:
        import matplotlib
        print("\nmatplotlib已安装，可以生成图表")
    except ImportError:
        print("\nmatplotlib未安装，无法生成图表")
    
    print("\n提示: 运行主程序 main.py 以执行完整的分析流程")
    print("=" * 60)
