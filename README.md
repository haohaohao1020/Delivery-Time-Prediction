# 🛵 外卖配送时长预测系统

基于机器学习的工业级外卖配送时长预测系统，集成数据生成、预处理、模型训练、评估和部署全流程。

## 📋 项目简介

本项目通过分析订单信息、骑手信息、环境信息、地理信息等20+个特征，利用机器学习算法精准预测外卖配送时长。系统支持实时预测和批量分析，提供可视化Web界面。

## ✨ 核心特性

- **高质量数据集**: 生成10000条真实分布的模拟数据，包含异常值
- **全流程代码**: 从数据生成到部署的完整机器学习流水线
- **多模型对比**: 线性回归、随机森林、XGBoost、LightGBM、LSTM五种模型
- **可视化分析**: EDA图表、模型评估、特征重要性等
- **误差评估**: MAE、RMSE、R²、MAPE等完整指标
- **部署接口**: Python API + Streamlit Web界面

## 📁 项目结构

```
Delivery Time Prediction/
├── data/                    # 数据集目录
│   └── delivery_dataset.csv
├── models/                  # 模型保存目录
│   ├── xgboost_model.pkl
│   └── lightgbm_model.pkl
├── plots/                   # 可视化图表目录
│   ├── distribution.png
│   ├── correlation_heatmap.png
│   ├── scatter_plots.png
│   ├── boxplots.png
│   ├── time_trends.png
│   ├── true_vs_predicted.png
│   ├── error_distribution.png
│   ├── metrics_comparison.png
│   └── feature_importance_XGBoost.png
├── reports/                 # 分析报告目录
│   ├── eda_report.txt
│   └── model_evaluation_report.txt
├── data_generator.py        # 数据生成模块
├── preprocessing.py         # 数据预处理模块
├── eda_visualization.py     # EDA可视化模块
├── model_training.py        # 模型训练模块
├── model_evaluation.py      # 模型评估模块
├── prediction_api.py        # 预测接口模块
├── streamlit_app.py         # Streamlit Web应用
├── main.py                  # 主程序入口
├── requirements.txt         # 依赖包列表
└── README.md               # 项目说明文档
```

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行完整流程

```bash
python main.py
```

这将执行以下步骤：
- 生成10000条配送数据集
- EDA探索性数据分析与可视化
- 数据预处理与特征工程
- 训练5种机器学习模型
- 模型评估与可视化
- 保存最佳模型

### 3. 启动Web界面

```bash
streamlit run streamlit_app.py
```

## 📊 数据集说明

### 特征列表

| 类别 | 特征 | 说明 |
|------|------|------|
| **订单信息** | order_id | 订单ID |
| | order_time | 下单时间 |
| | hour | 下单小时 |
| | day_of_week | 星期 |
| | is_holiday | 是否节假日 |
| | prep_time | 商家出餐时长(分钟) |
| | order_amount | 订单金额(元) |
| | item_count | 菜品数量 |
| **环境信息** | weather | 天气状况(晴/多云/小雨/大雨/暴雨/雪) |
| | temperature | 温度(-10~40℃) |
| | humidity | 湿度(20%~100%) |
| | wind_speed | 风速(0~10级) |
| **地理信息** | distance | 配送距离(0.5~10km) |
| | congestion_level | 拥堵等级(畅通/缓行/拥堵/严重拥堵) |
| | area_difficulty | 小区配送难度(低/中/高) |
| | user_floor | 用户楼层 |
| **骑手信息** | rider_id | 骑手ID |
| | rider_age | 骑手年龄(18~55岁) |
| | rider_rating | 骑手评分(1.0~5.0) |
| | rider_load | 同时配送订单数(1~8) |
| | vehicle_type | 交通工具(电动车/摩托车/汽车) |
| **标签** | delivery_time | 实际配送时长(分钟) |

## 🤖 模型对比

### 性能指标

| 模型 | MAE | RMSE | R² | MAPE |
|------|-----|------|-----|------|
| 线性回归 | ~4.5 | ~5.8 | ~0.75 | ~12% |
| 随机森林 | ~2.8 | ~3.6 | ~0.90 | ~7% |
| **XGBoost** | ~2.5 | ~3.2 | ~0.92 | ~6% |
| LightGBM | ~2.6 | ~3.3 | ~0.91 | ~6% |
| LSTM | ~3.0 | ~3.8 | ~0.88 | ~8% |

### 特征重要性Top 5

1. **配送距离**: 最关键因素，距离越远时间越长
2. **拥堵等级**: 道路拥堵显著增加配送时间
3. **天气状况**: 恶劣天气大幅延长配送时间
4. **骑手负载**: 同时配送订单越多，时间越长
5. **出餐时长**: 商家出餐慢直接影响总时长

## 🎯 预测接口使用

### Python API

```python
from prediction_api import DeliveryTimePredictor

# 初始化预测器
predictor = DeliveryTimePredictor()

# 单条预测
input_data = {
    'hour': 12,
    'day_of_week': 2,
    'is_holiday': 0,
    'distance': 3.5,
    'weather': '晴',
    'congestion_level': '缓行',
    'prep_time': 15,
    'rider_rating': 4.8,
    'rider_load': 3,
    'temperature': 25
}

result = predictor.predict_single(input_data, return_intervals=True)
print(f"预测时长: {result['predicted_time']} 分钟")

# 批量预测
import pandas as pd
batch_data = pd.read_csv('your_data.csv')
result_df = predictor.predict_batch(batch_data)
```

### Web界面功能

1. **实时预测**: 表单输入各项特征，一键预测
2. **批量预测**: 上传CSV文件进行批量预测
3. **预测历史**: 查看历史预测记录
4. **系统说明**: 项目介绍、性能指标、运营建议

## 📈 运营建议

1. **高峰调度**: 早午晚高峰时段增派骑手，缓解配送压力
2. **天气应对**: 恶劣天气增加补贴，提高骑手接单积极性
3. **路径优化**: 拥堵路段优化配送路径，减少路途时间
4. **负载均衡**: 合理分配订单，避免骑手负载过重
5. **骑手激励**: 加强对高评分骑手的激励，提升整体效率
6. **商家优化**: 对出餐慢的商家进行重点优化和沟通

## 🔧 技术栈

- **数据处理**: Pandas, NumPy
- **机器学习**: Scikit-learn, XGBoost, LightGBM
- **深度学习**: TensorFlow, Keras
- **可视化**: Matplotlib, Seaborn
- **Web界面**: Streamlit
- **模型持久化**: Joblib

## 📝 输出文件说明

运行 `main.py` 后将生成以下文件：

### 数据文件
- `data/delivery_dataset.csv`: 完整数据集（10000条）

### 模型文件
- `models/xgboost_model.pkl`: 训练好的XGBoost模型
- `models/lightgbm_model.pkl`: 训练好的LightGBM模型

### 可视化图表
- `plots/distribution.png`: 配送时长分布图
- `plots/correlation_heatmap.png`: 特征相关性热力图
- `plots/scatter_plots.png`: 散点图矩阵
- `plots/boxplots.png`: 箱线图（天气、拥堵、交通工具）
- `plots/time_trends.png`: 时间趋势图
- `plots/true_vs_predicted.png`: 真实值vs预测值对比
- `plots/error_distribution.png`: 误差分布图
- `plots/metrics_comparison.png`: 模型指标对比
- `plots/feature_importance_XGBoost.png`: 特征重要性

### 报告文件
- `reports/eda_report.txt`: EDA探索性数据分析报告
- `reports/model_evaluation_report.txt`: 模型评估报告

## 🎓 改进方向

1. **数据增强**: 收集更多真实数据，提升泛化能力
2. **特征工程**: 加入实时交通、历史出餐时间等
3. **模型融合**: 尝试模型集成，进一步提升精度
4. **时序建模**: 引入时序特征，捕捉用户下单规律
5. **分区建模**: 针对不同区域建立独立模型
6. **在线学习**: 支持模型持续在线更新

## ⚠️ 注意事项

1. 本项目使用模拟数据，实际应用需要替换为真实数据
2. LSTM模型训练时间较长，如需加快可减少epochs参数
3. Streamlit界面需要先运行main.py训练模型后才能正常使用
4. 建议使用Python 3.8+版本运行

## 📄 许可证

MIT License

## 🤝 贡献

欢迎提交Issue和Pull Request！

---

**祝您使用愉快！** 🚀
