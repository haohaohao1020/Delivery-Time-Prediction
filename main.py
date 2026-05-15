import os
import sys
import warnings
warnings.filterwarnings('ignore')

from data_generator import generate_delivery_data, save_dataset
from preprocessing import DataPreprocessor
from eda_visualization import EDAVisualizer
from model_training import ModelTrainer
from model_evaluation import ModelEvaluator

def print_banner(text):
    """打印横幅"""
    print("\n" + "="*70)
    print(f"  {text}")
    print("="*70 + "\n")

def main():
    """主程序入口"""
    
    print_banner("外卖配送时长预测系统 - 完整流程")
    
    print("📋 项目结构说明:")
    print("  - data/: 数据集目录")
    print("  - models/: 模型保存目录")
    print("  - plots/: 可视化图表目录")
    print("  - reports/: 分析报告目录\n")
    
    for dir_path in ['data', 'models', 'plots', 'reports']:
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)
            print(f"✅ 创建目录: {dir_path}/")
    
    print()
    
    print_banner("第1步：生成模拟数据集")
    
    n_samples = 10000
    print(f"正在生成 {n_samples} 条配送数据...")
    df = generate_delivery_data(n_samples)
    print(f"✅ 数据集生成完成，共 {len(df)} 条记录")
    print(f"   特征数: {len(df.columns) - 1}")
    print(f"   标签范围: {df['delivery_time'].min():.1f} - {df['delivery_time'].max():.1f} 分钟")
    print(f"   平均配送时长: {df['delivery_time'].mean():.1f} 分钟")
    
    save_dataset(df, 'data/delivery_dataset.csv')
    print("✅ 数据集已保存到 data/delivery_dataset.csv")
    
    print_banner("第2步：EDA探索性数据分析")
    
    visualizer = EDAVisualizer()
    print("正在生成可视化图表...")
    visualizer.generate_all_plots(df)
    print("✅ 所有EDA图表已保存到 plots/ 目录")
    
    print("\n正在生成数据分析报告...")
    visualizer.generate_report(df)
    print("✅ 分析报告已保存到 reports/eda_report.txt")
    
    print_banner("第3步：数据预处理与特征工程")
    
    preprocessor = DataPreprocessor()
    X_train, X_test, y_train, y_test, feature_names = preprocessor.full_preprocessing_pipeline(df)
    
    print(f"✅ 训练集形状: {X_train.shape}")
    print(f"✅ 测试集形状: {X_test.shape}")
    print(f"   训练集占比: {len(X_train)/len(df)*100:.1f}%")
    print(f"   测试集占比: {len(X_test)/len(df)*100:.1f}%")
    
    print_banner("第4步：训练机器学习模型")
    
    trainer = ModelTrainer()
    trainer.train_all_models(X_train, y_train, X_test, y_test)
    
    print("\n正在评估模型性能...")
    results_df = trainer.evaluate_models(y_test)
    
    print("\n正在保存最佳模型...")
    trainer.save_best_model('xgboost')
    trainer.save_best_model('lightgbm')
    
    print_banner("第5步：模型评估与可视化")
    
    evaluator = ModelEvaluator()
    feature_importance = trainer.get_feature_importance('xgboost', feature_names)
    
    print("正在生成评估可视化图表...")
    evaluator.full_evaluation(y_test, trainer.predictions, results_df, feature_importance, X_test)
    
    print("✅ 模型评估完成，所有图表已保存到 plots/ 目录")
    print("✅ 评估报告已保存到 reports/model_evaluation_report.txt")
    
    print_banner("项目完成！")
    
    print("📊 输出文件汇总:")
    print("  ✅ 数据集: data/delivery_dataset.csv")
    print("  ✅ EDA报告: reports/eda_report.txt")
    print("  ✅ 模型评估报告: reports/model_evaluation_report.txt")
    print("  ✅ XGBoost模型: models/xgboost_model.pkl")
    print("  ✅ LightGBM模型: models/lightgbm_model.pkl")
    print("  ✅ 所有可视化图表: plots/*.png")
    
    print("\n🚀 下一步操作:")
    print("  1. 查看 plots/ 目录下的可视化图表")
    print("  2. 查看 reports/ 目录下的分析报告")
    print("  3. 运行 Web 界面: streamlit run streamlit_app.py")
    print("  4. 测试预测接口: python prediction_api.py")
    
    print("\n" + "="*70)
    print("  感谢使用外卖配送时长预测系统！")
    print("="*70 + "\n")

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n程序被用户中断")
        sys.exit(0)
    except Exception as e:
        print(f"\n\n程序运行出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
