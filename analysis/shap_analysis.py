import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Any
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from config.settings import QUANTILES


class SHAPAnalyzer:
    """SHAP值分析器 - 解释特征对不同分位数的影响"""
    
    def __init__(self, model: Any = None, feature_names: List[str] = None):
        self.model = model
        self.feature_names = feature_names
        self.shap_values = {}
        self.explainers = {}
        self._shap_available = self._check_shap_availability()
        
    def _check_shap_availability(self) -> bool:
        """检查SHAP库是否可用"""
        try:
            import shap
            return True
        except ImportError:
            print("警告: SHAP库未安装，将使用简化版特征重要性分析")
            return False
    
    def analyze_lightgbm_quantiles(self, model_dict: Dict[float, Any],
                                     X: pd.DataFrame,
                                     quantiles: List[float] = None) -> Dict:
        """
        分析LightGBM分位数回归模型的SHAP值
        
        Parameters:
        -----------
        model_dict : 分位数到模型的映射字典
        X : 特征数据
        quantiles : 分位数列表
        
        Returns:
        --------
        shap_results : SHAP分析结果
        """
        if quantiles is None:
            quantiles = list(model_dict.keys())
        
        self.feature_names = X.columns.tolist()
        
        results = {
            'quantile_analysis': {},
            'comparison': {}
        }
        
        if self._shap_available:
            import shap
            
            for q in quantiles:
                if q not in model_dict:
                    continue
                
                model = model_dict[q]
                print(f"\n分析分位数 {q} 的SHAP值...")
                
                try:
                    explainer = shap.TreeExplainer(model)
                    shap_values = explainer.shap_values(X)
                    
                    self.explainers[q] = explainer
                    self.shap_values[q] = shap_values
                    
                    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
                    
                    feature_importance = pd.DataFrame({
                        'feature': self.feature_names,
                        'mean_abs_shap': mean_abs_shap,
                        'mean_shap': np.mean(shap_values, axis=0)
                    }).sort_values('mean_abs_shap', ascending=False)
                    
                    positive_influence = {}
                    negative_influence = {}
                    
                    for i, feat in enumerate(self.feature_names):
                        feat_shap = shap_values[:, i]
                        
                        positive_mask = feat_shap > 0
                        negative_mask = feat_shap < 0
                        
                        if np.sum(positive_mask) > 0:
                            positive_influence[feat] = {
                                'count': int(np.sum(positive_mask)),
                                'percentage': float(np.sum(positive_mask) / len(feat_shap) * 100),
                                'mean_value': float(np.mean(feat_shap[positive_mask]))
                            }
                        
                        if np.sum(negative_mask) > 0:
                            negative_influence[feat] = {
                                'count': int(np.sum(negative_mask)),
                                'percentage': float(np.sum(negative_mask) / len(feat_shap) * 100),
                                'mean_value': float(np.mean(feat_shap[negative_mask]))
                            }
                    
                    results['quantile_analysis'][q] = {
                        'feature_importance': feature_importance,
                        'shap_values': shap_values,
                        'explainer': explainer,
                        'positive_influence': positive_influence,
                        'negative_influence': negative_influence,
                        'base_value': float(explainer.expected_value) if hasattr(explainer, 'expected_value') else None
                    }
                    
                except Exception as e:
                    print(f"  警告: 分位数 {q} 的SHAP分析失败: {e}")
            
            if len(results['quantile_analysis']) > 1:
                results['comparison'] = self._compare_quantile_influences(
                    results['quantile_analysis'], quantiles
                )
        
        else:
            print("\nSHAP库不可用，使用模型内置特征重要性...")
            results = self._fallback_feature_importance(model_dict, X, quantiles)
        
        return results
    
    def _fallback_feature_importance(self, model_dict: Dict[float, Any],
                                       X: pd.DataFrame,
                                       quantiles: List[float]) -> Dict:
        """
        当SHAP不可用时的后备方案：使用模型内置特征重要性
        
        Parameters:
        -----------
        model_dict : 分位数到模型的映射字典
        X : 特征数据
        quantiles : 分位数列表
        
        Returns:
        --------
        results : 特征重要性分析结果
        """
        results = {
            'quantile_analysis': {},
            'comparison': {}
        }
        
        self.feature_names = X.columns.tolist()
        
        for q in quantiles:
            if q not in model_dict:
                continue
            
            model = model_dict[q]
            
            try:
                if hasattr(model, 'feature_importances_'):
                    importance = model.feature_importances_
                elif hasattr(model, 'coef_'):
                    importance = np.abs(model.coef_)
                else:
                    print(f"  警告: 模型 {q} 没有可用的特征重要性")
                    continue
                
                feature_importance = pd.DataFrame({
                    'feature': self.feature_names,
                    'importance': importance
                }).sort_values('importance', ascending=False)
                
                results['quantile_analysis'][q] = {
                    'feature_importance': feature_importance,
                    'shap_values': None,
                    'explainer': None,
                    'positive_influence': {},
                    'negative_influence': {},
                    'base_value': None
                }
                
            except Exception as e:
                print(f"  警告: 分位数 {q} 的特征重要性分析失败: {e}")
        
        if len(results['quantile_analysis']) > 1:
            results['comparison'] = self._compare_quantile_importance(
                results['quantile_analysis'], quantiles
            )
        
        return results
    
    def _compare_quantile_influences(self, quantile_analysis: Dict,
                                        quantiles: List[float]) -> Dict:
        """
        比较不同分位数间的特征影响
        
        Parameters:
        -----------
        quantile_analysis : 各分位数的分析结果
        quantiles : 分位数列表
        
        Returns:
        --------
        comparison : 比较结果
        """
        comparison = {
            'feature_ranking_changes': {},
            'influence_direction_changes': {},
            'magnitude_changes': {}
        }
        
        sorted_quantiles = sorted(quantiles)
        
        for feat in self.feature_names:
            rankings = []
            mean_abs_shaps = []
            directions = []
            
            for q in sorted_quantiles:
                if q not in quantile_analysis:
                    continue
                
                analysis = quantile_analysis[q]
                fi = analysis['feature_importance']
                
                rank = fi[fi['feature'] == feat].index[0] + 1
                mean_abs = fi[fi['feature'] == feat]['mean_abs_shap'].values[0]
                
                rankings.append(rank)
                mean_abs_shaps.append(mean_abs)
                
                pos_inf = analysis['positive_influence'].get(feat, {})
                neg_inf = analysis['negative_influence'].get(feat, {})
                
                pos_pct = pos_inf.get('percentage', 0)
                neg_pct = neg_inf.get('percentage', 0)
                
                if pos_pct > neg_pct:
                    directions.append('positive')
                elif neg_pct > pos_pct:
                    directions.append('negative')
                else:
                    directions.append('mixed')
            
            if len(rankings) > 1:
                comparison['feature_ranking_changes'][feat] = {
                    'quantiles': sorted_quantiles,
                    'rankings': rankings,
                    'rank_range': max(rankings) - min(rankings)
                }
                
                comparison['magnitude_changes'][feat] = {
                    'quantiles': sorted_quantiles,
                    'mean_abs_shaps': mean_abs_shaps,
                    'shap_range': max(mean_abs_shaps) - min(mean_abs_shaps) if mean_abs_shaps else 0
                }
                
                if len(set(directions)) > 1:
                    comparison['influence_direction_changes'][feat] = {
                        'quantiles': sorted_quantiles,
                        'directions': directions,
                        'direction_changes': len(set(directions))
                    }
        
        return comparison
    
    def _compare_quantile_importance(self, quantile_analysis: Dict,
                                       quantiles: List[float]) -> Dict:
        """
        比较不同分位数间的特征重要性（后备方案）
        
        Parameters:
        -----------
        quantile_analysis : 各分位数的分析结果
        quantiles : 分位数列表
        
        Returns:
        --------
        comparison : 比较结果
        """
        comparison = {
            'feature_ranking_changes': {},
            'magnitude_changes': {}
        }
        
        sorted_quantiles = sorted(quantiles)
        
        for feat in self.feature_names:
            rankings = []
            importances = []
            
            for q in sorted_quantiles:
                if q not in quantile_analysis:
                    continue
                
                analysis = quantile_analysis[q]
                fi = analysis['feature_importance']
                
                if 'importance' in fi.columns:
                    rank = fi[fi['feature'] == feat].index[0] + 1
                    importance = fi[fi['feature'] == feat]['importance'].values[0]
                    
                    rankings.append(rank)
                    importances.append(importance)
            
            if len(rankings) > 1:
                comparison['feature_ranking_changes'][feat] = {
                    'quantiles': sorted_quantiles,
                    'rankings': rankings,
                    'rank_range': max(rankings) - min(rankings)
                }
                
                comparison['magnitude_changes'][feat] = {
                    'quantiles': sorted_quantiles,
                    'importances': importances,
                    'importance_range': max(importances) - min(importances) if importances else 0
                }
        
        return comparison
    
    def get_feature_direction_summary(self, shap_results: Dict) -> pd.DataFrame:
        """
        获取特征影响方向的汇总表
        
        Parameters:
        -----------
        shap_results : SHAP分析结果
        
        Returns:
        --------
        summary_df : 汇总DataFrame
        """
        summary_data = []
        
        for q, analysis in shap_results.get('quantile_analysis', {}).items():
            pos_inf = analysis.get('positive_influence', {})
            neg_inf = analysis.get('negative_influence', {})
            
            all_features = set(list(pos_inf.keys()) + list(neg_inf.keys()))
            
            for feat in all_features:
                pos_data = pos_inf.get(feat, {})
                neg_data = neg_inf.get(feat, {})
                
                summary_data.append({
                    'quantile': q,
                    'feature': feat,
                    'positive_count': pos_data.get('count', 0),
                    'positive_percentage': pos_data.get('percentage', 0),
                    'positive_mean_value': pos_data.get('mean_value', 0),
                    'negative_count': neg_data.get('count', 0),
                    'negative_percentage': neg_data.get('percentage', 0),
                    'negative_mean_value': neg_data.get('mean_value', 0),
                    'dominant_direction': 'positive' if pos_data.get('percentage', 0) > neg_data.get('percentage', 0) else 'negative'
                })
        
        return pd.DataFrame(summary_data)
    
    def summarize_quantile_comparison(self, shap_results: Dict) -> pd.DataFrame:
        """
        汇总不同分位数间的比较结果
        
        Parameters:
        -----------
        shap_results : SHAP分析结果
        
        Returns:
        --------
        comparison_df : 比较DataFrame
        """
        comparison = shap_results.get('comparison', {})
        
        ranking_data = []
        for feat, data in comparison.get('feature_ranking_changes', {}).items():
            for i, q in enumerate(data['quantiles']):
                ranking_data.append({
                    'feature': feat,
                    'quantile': q,
                    'rank': data['rankings'][i],
                    'rank_range': data['rank_range']
                })
        
        ranking_df = pd.DataFrame(ranking_data) if ranking_data else pd.DataFrame()
        
        magnitude_data = []
        for feat, data in comparison.get('magnitude_changes', {}).items():
            for i, q in enumerate(data['quantiles']):
                magnitude_data.append({
                    'feature': feat,
                    'quantile': q,
                    'mean_abs_shap': data.get('mean_abs_shaps', [0])[i] if data.get('mean_abs_shaps') else data.get('importances', [0])[i],
                    'change_range': data.get('shap_range', data.get('importance_range', 0))
                })
        
        magnitude_df = pd.DataFrame(magnitude_data) if magnitude_data else pd.DataFrame()
        
        direction_data = []
        for feat, data in comparison.get('influence_direction_changes', {}).items():
            for i, q in enumerate(data['quantiles']):
                direction_data.append({
                    'feature': feat,
                    'quantile': q,
                    'direction': data['directions'][i],
                    'direction_changes': data['direction_changes']
                })
        
        direction_df = pd.DataFrame(direction_data) if direction_data else pd.DataFrame()
        
        return {
            'ranking': ranking_df,
            'magnitude': magnitude_df,
            'direction': direction_df
        }


if __name__ == "__main__":
    print("=" * 60)
    print("SHAP分析示例")
    print("=" * 60)
    
    try:
        import shap
        print("\nSHAP库已安装，可以使用完整的SHAP分析功能")
    except ImportError:
        print("\nSHAP库未安装，将使用简化版特征重要性分析")
    
    print("\n提示: 运行主程序 main.py 以执行完整的分析流程")
    print("=" * 60)
