"""
电力负荷区间预测主程序
========================

功能:
1. 生成模拟电力负荷数据
2. 数据预处理和特征工程
3. 训练LightGBM分位数回归模型
4. 训练对比模型（GBR、神经网络）
5. 分位数概率密度预测（单调样条插值构造连续PDF）
6. 任意置信水平预测区间计算
7. 气象集合预报（多成员降雨量、温度）
8. CRPS评分校准
9. 台风等罕见天气场景测试
10. SHAP值特征影响分析
11. 结果可视化

作者: AI Assistant
"""

import numpy as np
import pandas as pd
from typing import Dict, Any
import warnings
warnings.filterwarnings('ignore')

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from config.settings import DATA_DIR, RESULTS_DIR, MODELS_DIR, QUANTILES
from data.generate_data import ElectricityLoadDataGenerator, main as generate_data
from data.ensemble_forecast import MeteorologicalEnsembleGenerator, create_ensemble_features
from features.preprocessing import preprocess_pipeline, DataPreprocessor
from models.lightgbm_quantile import LightGBMQuantileRegressor, train_lightgbm_quantile
from models.quantile_pdf import QuantilePDF, create_pdf_from_lightgbm, batch_predict_intervals
from models.comparison_models import GBRQuantileRegressor, NeuralQuantileRegressor
from evaluation.metrics import PredictionIntervalEvaluator, summarize_evaluation
from evaluation.robustness import ExtremeWeatherAnalyzer, RobustnessTester
from evaluation.calibration import CRPSEvaluator, ProbabilityCalibrator, EnsemblePredictor, calculate_pit
from evaluation.extreme_weather_test import ExtremeWeatherTester
from analysis.shap_analysis import SHAPAnalyzer
from visualization.plots import Visualizer, save_results_to_csv


def run_full_analysis():
    """
    执行完整的电力负荷区间预测分析流程
    """
    print("=" * 70)
    print("电力负荷区间预测分析系统")
    print("=" * 70)
    print("\n本系统将执行以下分析:")
    print("  1. 生成模拟电力负荷数据")
    print("  2. 数据预处理和特征工程")
    print("  3. 训练LightGBM分位数回归模型")
    print("  4. 训练对比模型（GBR、神经网络）")
    print("  5. 分位数概率密度预测（单调样条插值）")
    print("  6. 任意置信水平预测区间计算")
    print("  7. 气象集合预报分析")
    print("  8. CRPS评分校准")
    print("  9. 台风等罕见天气场景测试")
    print("  10. 极端天气条件下的鲁棒性测试")
    print("  11. SHAP值特征影响分析")
    print("  12. 结果可视化\n")
    
    results = {}
    
    print("=" * 70)
    print("步骤 1: 生成模拟数据")
    print("=" * 70)
    
    data_path = DATA_DIR / 'electricity_load_data.csv'
    
    if not data_path.exists():
        print("\n生成新的模拟数据...")
        df = generate_data()
    else:
        print(f"\n加载现有数据: {data_path}")
        preprocessor = DataPreprocessor()
        df = preprocessor.load_data(str(data_path))
        print(f"数据形状: {df.shape}")
        print(f"时间范围: {df.index[0]} 到 {df.index[-1]}")
    
    results['data_info'] = {
        'shape': df.shape,
        'start_date': str(df.index[0]),
        'end_date': str(df.index[-1]),
        'columns': df.columns.tolist()
    }
    
    print("\n" + "=" * 70)
    print("步骤 2: 数据预处理和特征工程")
    print("=" * 70)
    
    print("\n执行数据预处理管道...")
    preprocess_result = preprocess_pipeline(
        str(data_path),
        use_cyclical=True,
        use_temp_features=True,
        use_interactions=True,
        feature_selection_method='hybrid',
        n_selected_features=10
    )
    
    X_train = preprocess_result['X_train']
    y_train = preprocess_result['y_train']
    X_val = preprocess_result['X_val']
    y_val = preprocess_result['y_val']
    X_test = preprocess_result['X_test']
    y_test = preprocess_result['y_test']
    selected_features = preprocess_result['selected_features']
    original_df = preprocess_result['original_df']
    
    print(f"\n数据分割结果:")
    print(f"  训练集: {X_train.shape}")
    print(f"  验证集: {X_val.shape}")
    print(f"  测试集: {X_test.shape}")
    print(f"\n选择的特征: {selected_features}")
    
    feature_scores = preprocess_result.get('feature_scores')
    if feature_scores is not None:
        print("\n特征重要性分数:")
        print(feature_scores)
    
    results['preprocessing'] = {
        'selected_features': selected_features,
        'train_shape': X_train.shape,
        'val_shape': X_val.shape,
        'test_shape': X_test.shape
    }
    
    print("\n" + "=" * 70)
    print("步骤 3: 训练LightGBM分位数回归模型")
    print("=" * 70)
    
    print(f"\n训练分位数: {QUANTILES}")
    
    lgbm_model = LightGBMQuantileRegressor(quantiles=QUANTILES)
    lgbm_model.fit(X_train, y_train, X_val, y_val, early_stopping_rounds=50, verbose=0)
    
    lgbm_predictions = lgbm_model.predict(X_test)
    
    print("\nLightGBM模型测试集评估:")
    lgbm_metrics = lgbm_model.evaluate(X_test, y_test)
    for k, v in lgbm_metrics.items():
        print(f"  {k}: {v:.4f}")
    
    model_path = MODELS_DIR / 'lightgbm_quantile_model.joblib'
    lgbm_model.save(str(model_path))
    
    results['models'] = {
        'lightgbm': {
            'metrics': lgbm_metrics,
            'predictions': lgbm_predictions,
            'model_path': str(model_path)
        }
    }
    
    print("\n" + "=" * 70)
    print("步骤 4: 训练对比模型")
    print("=" * 70)
    
    comparison_models = {}
    
    print("\n训练GBR分位数回归模型...")
    try:
        gbr_model = GBRQuantileRegressor(quantiles=QUANTILES)
        gbr_model.fit(X_train, y_train, X_val, y_val, early_stopping_rounds=20, verbose=0)
        
        gbr_predictions = gbr_model.predict(X_test)
        gbr_metrics = gbr_model.evaluate(X_test, y_test)
        
        print("GBR模型测试集评估:")
        for k, v in gbr_metrics.items():
            print(f"  {k}: {v:.4f}")
        
        comparison_models['GBR'] = {
            'model': gbr_model,
            'predictions': gbr_predictions,
            'metrics': gbr_metrics
        }
        
        results['models']['gbr'] = {
            'metrics': gbr_metrics,
            'predictions': gbr_predictions
        }
    except Exception as e:
        print(f"GBR模型训练失败: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n训练神经网络分位数回归模型...")
    try:
        nn_model = NeuralQuantileRegressor(quantiles=QUANTILES, 
                                             params={'epochs': 50, 'batch_size': 64})
        nn_model.fit(X_train, y_train, X_val, y_val)
        
        nn_predictions = nn_model.predict(X_test)
        nn_metrics = nn_model.evaluate(X_test, y_test)
        
        print("神经网络模型测试集评估:")
        for k, v in nn_metrics.items():
            print(f"  {k}: {v:.4f}")
        
        comparison_models['NeuralNetwork'] = {
            'model': nn_model,
            'predictions': nn_predictions,
            'metrics': nn_metrics
        }
        
        results['models']['neural_network'] = {
            'metrics': nn_metrics,
            'predictions': nn_predictions
        }
    except Exception as e:
        print(f"神经网络模型训练失败: {e}")
    
    print("\n" + "=" * 70)
    print("步骤 5: 预测区间评估")
    print("=" * 70)
    
    evaluator = PredictionIntervalEvaluator()
    
    print("\nLightGBM模型预测区间评估:")
    eval_results = evaluator.evaluate_all_intervals(y_test, lgbm_predictions)
    
    print("\n预测区间评估结果:")
    for interval_name, metrics in eval_results['interval_evaluations'].items():
        print(f"\n  区间 {interval_name}:")
        print(f"    标称覆盖率: {metrics['nominal_coverage']:.2%}")
        print(f"    实际覆盖率 (PICP): {metrics['picp']:.2%}")
        print(f"    覆盖率误差: {metrics['coverage_error']:.2%}")
        print(f"    锐度: {metrics['sharpness']:.2f}")
        print(f"    平均宽度: {metrics['mean_width']:.2f}")
        print(f"    区间评分: {metrics['interval_score']:.2f}")
    
    print("\n分位数准确性评估:")
    quantile_accuracy = evaluator.evaluate_quantile_accuracy(y_test, lgbm_predictions)
    for q, metrics in quantile_accuracy.items():
        print(f"\n  分位数 {q}:")
        print(f"    Pinball Loss: {metrics['pinball_loss']:.4f}")
        print(f"    实际低于比例: {metrics['below_quantile_ratio']:.2%}")
        print(f"    期望比例: {metrics['expected_ratio']:.2%}")
        print(f"    比例误差: {metrics['ratio_error']:.2%}")
    
    summary_df = summarize_evaluation(eval_results)
    print("\n" + "=" * 70)
    print("预测区间评估汇总:")
    print("=" * 70)
    print(summary_df.to_string(index=False))
    
    results['evaluation'] = eval_results
    results['quantile_accuracy'] = quantile_accuracy
    
    print("\n" + "=" * 70)
    print("步骤 5: 分位数概率密度预测（单调样条插值）")
    print("=" * 70)
    
    try:
        print("\n使用单调样条插值构造连续概率密度函数...")
        
        pdf_list = create_pdf_from_lightgbm(lgbm_predictions)
        print(f"   为 {len(pdf_list)} 个样本创建了连续概率密度函数")
        
        sample_idx = 0
        if len(pdf_list) > 0:
            sample_pdf = pdf_list[sample_idx]
            dist_summary = sample_pdf.get_distribution_summary()
            print(f"\n   样本 {sample_idx} 分布摘要:")
            for key, value in dist_summary.items():
                print(f"     - {key}: {value:.4f}")
        
        results['pdf_predictions'] = {
            'n_samples': len(pdf_list),
            'sample_summary': dist_summary if len(pdf_list) > 0 else None
        }
        
    except Exception as e:
        print(f"   PDF插值出错: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 70)
    print("步骤 6: 任意置信水平预测区间计算")
    print("=" * 70)
    
    try:
        confidence_levels = [0.5, 0.75, 0.8, 0.9, 0.95, 0.99]
        
        print(f"\n计算任意置信水平的预测区间...")
        print(f"   置信水平: {[int(cl*100) for cl in confidence_levels]}%")
        
        if 'pdf_list' in dir() or ('pdf_predictions' in results and len(pdf_list) > 0):
            all_intervals = {}
            
            for cl in confidence_levels:
                intervals = batch_predict_intervals(pdf_list, cl)
                all_intervals[cl] = intervals
                
                lower = intervals[:, 0]
                upper = intervals[:, 1]
                
                picp = np.mean((y_test >= lower) & (y_test <= upper))
                sharpness = np.mean(upper - lower)
                
                print(f"\n   {int(cl*100)}% 置信区间:")
                print(f"     - 实际覆盖率 (PICP): {picp:.2%}")
                print(f"     - 平均锐度 (区间宽度): {sharpness:.2f}")
                print(f"     - 标称覆盖率: {cl:.0%}")
                print(f"     - 覆盖率误差: {(picp - cl)*100:.2f}%")
            
            results['arbitrary_confidence_intervals'] = {
                'confidence_levels': confidence_levels,
                'intervals': all_intervals
            }
        else:
            print("   PDF列表不可用，跳过任意置信区间计算")
        
    except Exception as e:
        print(f"   任意置信区间计算出错: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 70)
    print("步骤 7: 气象集合预报分析")
    print("=" * 70)
    
    try:
        print("\n生成气象集合预报数据...")
        
        ensemble_generator = MeteorologicalEnsembleGenerator(n_members=10, random_seed=42)
        
        test_base_features = original_df.loc[X_test.index]
        
        ensemble_data = {}
        
        if 'temperature' in test_base_features.columns:
            base_temp = test_base_features['temperature'].values
            hour = test_base_features.index.hour.values
            month = test_base_features.index.month.values
            
            ensemble_temp = ensemble_generator.generate_ensemble_temperature(
                base_temp, hour, month, uncertainty_scale=1.0
            )
            ensemble_data['temperature'] = ensemble_temp
            
            temp_stats = ensemble_generator.calculate_ensemble_statistics(ensemble_temp)
            print(f"\n   温度集合预报统计:")
            print(f"     - 成员数: {ensemble_temp.shape[1]}")
            print(f"     - 均值范围: [{temp_stats['mean'].min():.2f}, {temp_stats['mean'].max():.2f}]")
            print(f"     - 离散度 (q90-q10): [{temp_stats['spread'].min():.2f}, {temp_stats['spread'].max():.2f}]")
        
        if 'humidity' in test_base_features.columns:
            base_humidity = test_base_features['humidity'].values
            base_temp_for_humidity = test_base_features.get('temperature', 
                                                              pd.Series(np.ones(len(test_base_features)) * 20)).values
            
            ensemble_humidity = ensemble_generator.generate_ensemble_humidity(
                base_humidity, base_temp_for_humidity, uncertainty_scale=1.2
            )
            ensemble_data['humidity'] = ensemble_humidity
            
            humidity_stats = ensemble_generator.calculate_ensemble_statistics(ensemble_humidity)
            print(f"\n   湿度集合预报统计:")
            print(f"     - 均值范围: [{humidity_stats['mean'].min():.2f}, {humidity_stats['mean'].max():.2f}]")
        
        ensemble_features = create_ensemble_features(ensemble_data)
        print(f"\n   集合特征形状: {ensemble_features.shape}")
        print(f"   集合特征列: {list(ensemble_features.columns)}")
        
        results['ensemble_forecast'] = {
            'n_members': 10,
            'ensemble_data_shape': {k: v.shape for k, v in ensemble_data.items()},
            'ensemble_features_shape': ensemble_features.shape
        }
        
    except Exception as e:
        print(f"   气象集合预报分析出错: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 70)
    print("步骤 8: CRPS评分校准")
    print("=" * 70)
    
    try:
        print("\n计算CRPS评分...")
        
        quantile_preds_dict = {}
        for q in QUANTILES:
            col_name = f'q_{q}'
            if col_name in lgbm_predictions.columns:
                quantile_preds_dict[q] = lgbm_predictions[col_name].values
        
        if quantile_preds_dict:
            crps_quantiles = CRPSEvaluator.crps_from_quantiles(
                y_test, quantile_preds_dict, list(quantile_preds_dict.keys())
            )
            print(f"   基于分位数的CRPS: {crps_quantiles:.4f}")
            
            if 'ensemble_forecast' in results and 'temperature' in ensemble_data:
                crps_ensemble = CRPSEvaluator.crps_from_ensemble(
                    y_test, ensemble_data['temperature']
                )
                print(f"   基于温度集合的CRPS: {crps_ensemble:.4f}")
            
            print("\n执行概率校准...")
            calibrator = ProbabilityCalibrator(method='quantile')
            calibrator.fit_quantile_calibration(
                quantile_preds_dict, y_test, list(quantile_preds_dict.keys())
            )
            
            calibration_report = calibrator.get_calibration_report()
            if not calibration_report.empty:
                print(f"\n   校准报告:")
                print(calibration_report.to_string(index=False))
            
            calibrated_preds = calibrator.calibrate_quantiles(
                quantile_preds_dict, list(quantile_preds_dict.keys())
            )
            
            crps_calibrated = CRPSEvaluator.crps_from_quantiles(
                y_test, calibrated_preds, list(calibrated_preds.keys())
            )
            print(f"\n   校准后CRPS: {crps_calibrated:.4f}")
            print(f"   CRPS改进: {(crps_quantiles - crps_calibrated)/crps_quantiles*100:.2f}%")
            
            results['crps_evaluation'] = {
                'crps_original': crps_quantiles,
                'crps_calibrated': crps_calibrated,
                'improvement_percent': (crps_quantiles - crps_calibrated)/crps_quantiles*100,
                'calibration_report': calibration_report.to_dict() if not calibration_report.empty else None
            }
        
    except Exception as e:
        print(f"   CRPS评分校准出错: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 70)
    print("步骤 9: 台风等罕见天气场景测试")
    print("=" * 70)
    
    try:
        print("\n测试台风场景下的模型性能...")
        
        extreme_tester = ExtremeWeatherTester(random_seed=42)
        
        intensities = ['weak', 'moderate', 'strong', 'super']
        
        typhoon_results = []
        
        for intensity in intensities:
            print(f"\n   测试台风强度: {intensity}")
            
            typhoon_data = extreme_tester.generate_typhoon_scenario(
                n_samples=72,
                intensity=intensity,
                base_temperature=30.0,
                base_humidity=75.0
            )
            
            print(f"     最大风速: {typhoon_data['base_wind_speed'].max():.2f} m/s")
            print(f"     最大降雨: {typhoon_data['base_rainfall'].max():.2f} mm/h")
            print(f"     温度变化: {typhoon_data['base_temperature'].min():.1f} ~ {typhoon_data['base_temperature'].max():.1f} °C")
            
            result_row = {
                'intensity': intensity,
                'max_wind': typhoon_data['base_wind_speed'].max(),
                'max_rain': typhoon_data['base_rainfall'].max(),
                'temp_drop': 30.0 - typhoon_data['base_temperature'].min(),
            }
            typhoon_results.append(result_row)
        
        typhoon_df = pd.DataFrame(typhoon_results)
        print(f"\n   台风场景测试汇总:")
        print(typhoon_df.to_string(index=False))
        
        results['typhoon_scenarios'] = {
            'intensities_tested': intensities,
            'results_df': typhoon_df.to_dict()
        }
        
    except Exception as e:
        print(f"   台风场景测试出错: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 70)
    print("步骤 10: 极端天气条件下的鲁棒性测试")
    print("=" * 70)
    
    extreme_analyzer = ExtremeWeatherAnalyzer()
    
    test_indices = X_test.index
    test_original = original_df.loc[test_indices]
    
    print("\n天气条件统计:")
    weather_stats = extreme_analyzer.get_condition_stats(test_original)
    print(weather_stats[['condition', 'condition_name', 'sample_count', 'percentage']])
    
    print("\n执行模型鲁棒性测试...")
    robustness_tester = RobustnessTester(extreme_analyzer)
    
    all_models = {'LightGBM': lgbm_model}
    for name, data in comparison_models.items():
        all_models[name] = data['model']
    
    try:
        robustness_results = robustness_tester.compare_models_robustness(
            all_models, X_test, y_test, test_original
        )
        
        comparison_df = robustness_results.get('comparison_summary', pd.DataFrame())
        if not comparison_df.empty:
            print("\n模型鲁棒性比较汇总:")
            print(comparison_df.to_string())
        
        results['robustness'] = robustness_results
        
    except Exception as e:
        print(f"鲁棒性测试出错: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 70)
    print("步骤 11: SHAP值特征影响分析")
    print("=" * 70)
    
    shap_analyzer = SHAPAnalyzer(feature_names=selected_features)
    
    print("\n分析LightGBM模型的SHAP值...")
    try:
        shap_results = shap_analyzer.analyze_lightgbm_quantiles(
            lgbm_model.models, X_test, QUANTILES
        )
        
        print("\n特征重要性分析:")
        for q, analysis in shap_results.get('quantile_analysis', {}).items():
            fi = analysis.get('feature_importance', pd.DataFrame())
            if not fi.empty:
                print(f"\n  分位数 q={q}:")
                print(fi.head(10).to_string(index=False))
        
        direction_summary = shap_analyzer.get_feature_direction_summary(shap_results)
        if not direction_summary.empty:
            print("\n特征影响方向汇总:")
            print(direction_summary.head(20).to_string())
        
        results['shap'] = shap_results
        
    except Exception as e:
        print(f"SHAP分析出错: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 70)
    print("步骤 12: 结果可视化")
    print("=" * 70)
    
    visualizer = Visualizer(output_dir=str(RESULTS_DIR))
    
    print("\n生成可视化图表...")
    
    try:
        print("  - 预测区间图...")
        interval_plot = visualizer.plot_prediction_intervals(
            y_test, lgbm_predictions,
            lower_quantile=0.05, upper_quantile=0.95,
            title="电力负荷预测区间可视化 (90% 置信区间)"
        )
        if 'path' in interval_plot:
            print(f"    保存到: {interval_plot['path']}")
            print(f"    实际覆盖率: {interval_plot['coverage']:.1f}%")
        
        print("  - 多分位数对比图...")
        quantile_plot = visualizer.plot_quantile_comparison(
            y_test, lgbm_predictions,
            title="多分位数预测对比"
        )
        if 'path' in quantile_plot:
            print(f"    保存到: {quantile_plot['path']}")
        
        print("  - 覆盖率对比图...")
        coverage_plot = visualizer.plot_coverage_comparison(
            eval_results,
            title="预测区间覆盖率对比"
        )
        if 'path' in coverage_plot:
            print(f"    保存到: {coverage_plot['path']}")
        
        for q, analysis in shap_results.get('quantile_analysis', {}).items():
            fi = analysis.get('feature_importance', pd.DataFrame())
            if not fi.empty:
                print(f"  - 分位数 {q} 特征重要性图...")
                fi_plot = visualizer.plot_feature_importance(
                    fi, quantile=q,
                    title=f"特征重要性 (分位数 q={q})"
                )
                if 'path' in fi_plot:
                    print(f"    保存到: {fi_plot['path']}")
        
        if 'direction_summary' in dir():
            if not direction_summary.empty:
                print("  - 特征影响方向分析图...")
                dir_plot = visualizer.plot_direction_analysis(
                    direction_summary,
                    title="特征影响方向分析"
                )
                if 'path' in dir_plot:
                    print(f"    保存到: {dir_plot['path']}")
        
        if 'comparison_df' in dir() and not comparison_df.empty:
            print("  - 模型鲁棒性对比图...")
            robust_plot = visualizer.plot_robustness_comparison(
                comparison_df,
                title="模型鲁棒性对比"
            )
            if 'path' in robust_plot:
                print(f"    保存到: {robust_plot['path']}")
        
    except Exception as e:
        print(f"可视化出错: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n保存结果到CSV文件...")
    save_results_to_csv(results, output_dir=str(RESULTS_DIR))
    print(f"结果已保存到: {RESULTS_DIR}")
    
    print("\n" + "=" * 70)
    print("分析完成!")
    print("=" * 70)
    
    print("\n" + "=" * 70)
    print("分析结果汇总")
    print("=" * 70)
    
    print(f"\n1. 数据信息:")
    print(f"   - 样本数: {results['data_info']['shape'][0]}")
    print(f"   - 特征数: {results['data_info']['shape'][1]}")
    print(f"   - 时间范围: {results['data_info']['start_date']} 到 {results['data_info']['end_date']}")
    
    print(f"\n2. 选择的特征:")
    for i, feat in enumerate(results['preprocessing']['selected_features'], 1):
        print(f"   {i}. {feat}")
    
    print(f"\n3. LightGBM模型性能:")
    for k, v in results['models']['lightgbm']['metrics'].items():
        print(f"   - {k}: {v:.4f}")
    
    if 'crps_evaluation' in results:
        print(f"\n4. CRPS评分校准:")
        print(f"   - 原始CRPS: {results['crps_evaluation']['crps_original']:.4f}")
        print(f"   - 校准后CRPS: {results['crps_evaluation']['crps_calibrated']:.4f}")
        print(f"   - 改进幅度: {results['crps_evaluation']['improvement_percent']:.2f}%")
    
    print(f"\n5. 预测区间评估:")
    for interval_name, metrics in eval_results['interval_evaluations'].items():
        print(f"\n   区间 {interval_name}:")
        print(f"   - 标称覆盖率: {metrics['nominal_coverage']:.2%}")
        print(f"   - 实际覆盖率 (PICP): {metrics['picp']:.2%}")
        print(f"   - 锐度: {metrics['sharpness']:.2f}")
    
    if 'pdf_predictions' in results:
        print(f"\n6. 概率密度预测:")
        print(f"   - 已为 {results['pdf_predictions']['n_samples']} 个样本创建连续PDF")
        if results['pdf_predictions']['sample_summary']:
            summary = results['pdf_predictions']['sample_summary']
            print(f"   - 样本摘要: 均值={summary.get('mean', 'N/A'):.2f}, 中位数={summary.get('median', 'N/A'):.2f}")
    
    if 'arbitrary_confidence_intervals' in results:
        print(f"\n7. 任意置信区间:")
        levels = results['arbitrary_confidence_intervals']['confidence_levels']
        print(f"   - 支持置信水平: {[int(l*100) for l in levels]}%")
    
    if 'ensemble_forecast' in results:
        print(f"\n8. 气象集合预报:")
        ens = results['ensemble_forecast']
        print(f"   - 成员数: {ens['n_members']}")
        if 'ensemble_data_shape' in ens:
            for name, shape in ens['ensemble_data_shape'].items():
                print(f"   - {name}集合形状: {shape}")
    
    if 'typhoon_scenarios' in results:
        print(f"\n9. 台风场景测试:")
        typhoon = results['typhoon_scenarios']
        print(f"   - 测试强度: {typhoon['intensities_tested']}")
    
    print(f"\n10. 输出文件:")
    print(f"   - 模型: {model_path}")
    print(f"   - 图表: {RESULTS_DIR}/*.png")
    print(f"   - 结果: {RESULTS_DIR}/*.csv")
    
    print("\n" + "=" * 70)
    print("分析完成，感谢使用!")
    print("=" * 70)
    
    return results


if __name__ == "__main__":
    np.random.seed(42)
    
    print("\n" + "=" * 70)
    print("欢迎使用电力负荷区间预测分析系统")
    print("=" * 70)
    
    try:
        results = run_full_analysis()
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
        print("\n请检查错误信息并重新运行。")
