import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300

class ModelEvaluator:
    """
    模型评估与可视化类
    """
    
    def __init__(self, plots_dir='plots', reports_dir='reports'):
        self.plots_dir = plots_dir
        self.reports_dir = reports_dir
        
    def plot_true_vs_predicted(self, y_test, predictions_dict):
        """
        绘制真实值vs预测值散点图
        """
        print("绘制真实值vs预测值散点图...")
        
        n_models = len(predictions_dict)
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for i, (model_name, y_pred) in enumerate(predictions_dict.items()):
            if i >= len(axes):
                break
                
            ax = axes[i]
            ax.scatter(y_test, y_pred, alpha=0.5, s=20)
            
            min_val = min(y_test.min(), y_pred.min())
            max_val = max(y_test.max(), y_pred.max())
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='完美预测')
            
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            r2 = r2_score(y_test, y_pred)
            
            ax.set_title(f'{model_name}\nRMSE={rmse:.2f}, R2={r2:.2f}', fontsize=12, fontweight='bold')
            ax.set_xlabel('真实配送时长 (分钟)', fontsize=10)
            ax.set_ylabel('预测配送时长 (分钟)', fontsize=10)
            ax.legend()
            ax.grid(alpha=0.3)
        
        for j in range(i + 1, len(axes)):
            axes[j].axis('off')
        
        plt.tight_layout()
        plt.savefig(f'{self.plots_dir}/true_vs_predicted.png', bbox_inches='tight')
        plt.close()
        
    def plot_error_distribution(self, y_test, predictions_dict):
        """
        绘制误差分布图
        """
        print("绘制误差分布图...")
        
        n_models = len(predictions_dict)
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for i, (model_name, y_pred) in enumerate(predictions_dict.items()):
            if i >= len(axes):
                break
                
            ax = axes[i]
            errors = y_pred - y_test
            
            sns.histplot(errors, kde=True, bins=30, ax=ax, color='skyblue')
            
            mean_error = np.mean(errors)
            std_error = np.std(errors)
            
            ax.axvline(mean_error, color='red', linestyle='--', linewidth=2, label=f'均值={mean_error:.2f}')
            ax.axvline(mean_error + std_error, color='orange', linestyle='--', linewidth=1, label=f'±1σ')
            ax.axvline(mean_error - std_error, color='orange', linestyle='--', linewidth=1)
            
            ax.set_title(f'{model_name} - 误差分布', fontsize=12, fontweight='bold')
            ax.set_xlabel('预测误差 (分钟)', fontsize=10)
            ax.set_ylabel('频数', fontsize=10)
            ax.legend()
            ax.grid(alpha=0.3)
        
        for j in range(i + 1, len(axes)):
            axes[j].axis('off')
        
        plt.tight_layout()
        plt.savefig(f'{self.plots_dir}/error_distribution.png', bbox_inches='tight')
        plt.close()
        
    def plot_metrics_comparison(self, results_df):
        """
        绘制各模型指标对比柱状图
        """
        print("绘制模型指标对比图...")
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()
        
        metrics = ['MAE', 'RMSE', 'R2', 'MAPE']
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
        
        for i, (metric, color) in enumerate(zip(metrics, colors)):
            ax = axes[i]
            
            sorted_df = results_df.sort_values(metric, ascending=(metric != 'R2'))
            bars = ax.bar(sorted_df['model'], sorted_df[metric], color=color, edgecolor='black', alpha=0.8)
            
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.2f}' if metric != 'MAPE' else f'{height:.1f}%',
                       ha='center', va='bottom', fontweight='bold')
            
            ax.set_title(f'各模型{metric}对比', fontsize=14, fontweight='bold')
            ax.set_xlabel('模型', fontsize=12)
            ax.set_ylabel(metric, fontsize=12)
            ax.grid(alpha=0.3, axis='y')
            plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
        
        plt.tight_layout()
        plt.savefig(f'{self.plots_dir}/metrics_comparison.png', bbox_inches='tight')
        plt.close()
        
    def plot_feature_importance(self, feature_importance_df, model_name, top_n=15):
        """
        绘制特征重要性排序图
        """
        print(f"绘制{model_name}特征重要性图...")
        
        if feature_importance_df is None or len(feature_importance_df) == 0:
            print("特征重要性数据为空，跳过绘制")
            return
        
        top_features = feature_importance_df.head(top_n)
        
        plt.figure(figsize=(12, 8))
        bars = plt.barh(range(len(top_features)), top_features['importance'], 
                        color='skyblue', edgecolor='black')
        
        for i, (bar, importance) in enumerate(zip(bars, top_features['importance'])):
            plt.text(importance, bar.get_y() + bar.get_height()/2,
                    f'{importance:.4f}', va='center', ha='left', fontweight='bold')
        
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.gca().invert_yaxis()
        plt.title(f'{model_name} - 特征重要性Top{top_n}', fontsize=16, fontweight='bold')
        plt.xlabel('重要性', fontsize=12)
        plt.ylabel('特征', fontsize=12)
        plt.grid(alpha=0.3, axis='x')
        plt.tight_layout()
        plt.savefig(f'{self.plots_dir}/feature_importance_{model_name}.png', bbox_inches='tight')
        plt.close()
        
    def analyze_high_error_samples(self, X_test, y_test, y_pred, threshold=10):
        """
        分析高误差样本
        """
        print(f"分析误差 > {threshold}分钟的样本...")
        
        errors = np.abs(y_pred - y_test)
        high_error_idx = errors > threshold
        
        high_error_df = X_test[high_error_idx].copy()
        high_error_df['true_time'] = y_test[high_error_idx]
        high_error_df['pred_time'] = y_pred[high_error_idx]
        high_error_df['error'] = errors[high_error_idx]
        
        print(f"高误差样本数: {len(high_error_df)} ({len(high_error_df)/len(y_test)*100:.1f}%)")
        print(f"平均误差: {high_error_df['error'].mean():.2f}分钟")
        
        return high_error_df
    
    def generate_evaluation_report(self, results_df, feature_importance_df=None):
        """
        生成模型评估报告
        """
        print("\n" + "="*60)
        print("生成模型评估报告")
        print("="*60 + "\n")
        
        report = []
        report.append("="*70)
        report.append("外卖配送时长预测 - 模型评估报告")
        report.append("="*70 + "\n")
        
        report.append("1. 模型性能对比")
        report.append("-"*50)
        report.append(results_df.to_string(index=False))
        report.append("")
        
        best_model = results_df.loc[results_df['RMSE'].idxmin()]
        report.append(f"最佳模型: {best_model['model']}")
        report.append(f"  RMSE: {best_model['RMSE']:.4f}")
        report.append(f"  MAE:  {best_model['MAE']:.4f}")
        report.append(f"  R2:   {best_model['R2']:.4f}")
        report.append(f"  MAPE: {best_model['MAPE']:.2f}%")
        report.append("")
        
        report.append("2. 业务解读")
        report.append("-"*50)
        report.append("误差标准:")
        report.append("  - 优秀: 误差 ≤ 3分钟")
        report.append("  - 合格: 误差 ≤ 5分钟")
        report.append("")
        
        for _, row in results_df.iterrows():
            mae = row['MAE']
            if mae <= 3:
                performance = "优秀"
            elif mae <= 5:
                performance = "合格"
            else:
                performance = "待提升"
            report.append(f"{row['model']:20s}: MAE={mae:.2f}分钟 - {performance}")
        report.append("")
        
        if feature_importance_df is not None and len(feature_importance_df) > 0:
            report.append("3. 影响配送时长的重要因素 (Top 10)")
            report.append("-"*50)
            for i, (_, row) in enumerate(feature_importance_df.head(10).iterrows()):
                report.append(f"  {i+1}. {row['feature']}: {row['importance']:.4f}")
            report.append("")
        
        report.append("4. 运营建议")
        report.append("-"*50)
        report.append("  1. 高峰时段增派骑手，缓解配送压力")
        report.append("  2. 恶劣天气增加补贴，提高骑手接单积极性")
        report.append("  3. 拥堵路段优化配送路径，减少路途时间")
        report.append("  4. 均衡分配订单，避免骑手负载过重")
        report.append("  5. 加强对高评分骑手的激励，提升整体效率")
        report.append("  6. 对商家出餐慢的情况进行重点优化")
        report.append("")
        
        report.append("5. 改进方向")
        report.append("-"*50)
        report.append("  1. 收集更多真实数据，提升模型泛化能力")
        report.append("  2. 加入更多特征：如实时交通数据、商家历史出餐时间等")
        report.append("  3. 尝试模型融合，进一步提升预测精度")
        report.append("  4. 引入时序特征，捕捉用户下单规律")
        report.append("  5. 针对不同区域建立独立模型")
        
        report_text = "\n".join(report)
        
        with open(f'{self.reports_dir}/model_evaluation_report.txt', 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print(report_text)
        print(f"\n报告已保存到: {self.reports_dir}/model_evaluation_report.txt")
        
        return report
    
    def full_evaluation(self, y_test, predictions_dict, results_df, 
                        feature_importance_df=None, X_test=None):
        """
        完整的模型评估流程
        """
        print("\n" + "="*60)
        print("开始模型评估可视化")
        print("="*60 + "\n")
        
        self.plot_true_vs_predicted(y_test, predictions_dict)
        self.plot_error_distribution(y_test, predictions_dict)
        self.plot_metrics_comparison(results_df)
        
        if feature_importance_df is not None:
            self.plot_feature_importance(feature_importance_df, 'XGBoost')
        
        if X_test is not None and 'xgboost' in predictions_dict:
            high_error_df = self.analyze_high_error_samples(
                X_test, y_test, predictions_dict['xgboost'], threshold=10
            )
            high_error_df.to_csv(f'{self.reports_dir}/high_error_samples.csv', index=False)
        
        self.generate_evaluation_report(results_df, feature_importance_df)
        
        print("\n" + "="*60)
        print("模型评估完成！所有图表和报告已保存")
        print("="*60 + "\n")

if __name__ == '__main__':
    from data_generator import generate_delivery_data
    from preprocessing import DataPreprocessor
    from model_training import ModelTrainer
    
    df = generate_delivery_data(5000)
    preprocessor = DataPreprocessor()
    X_train, X_test, y_train, y_test, feature_names = preprocessor.full_preprocessing_pipeline(df)
    
    trainer = ModelTrainer()
    trainer.train_all_models(X_train, y_train, X_test, y_test)
    results_df = trainer.evaluate_models(y_test)
    
    feature_importance = trainer.get_feature_importance('xgboost', feature_names)
    
    evaluator = ModelEvaluator()
    evaluator.full_evaluation(y_test, trainer.predictions, results_df, feature_importance, X_test)
