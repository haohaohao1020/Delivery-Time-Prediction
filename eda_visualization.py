import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300

class EDAVisualizer:
    """
    EDA探索性数据分析与可视化类
    """
    
    def __init__(self, save_dir='plots'):
        self.save_dir = save_dir
        
    def plot_distribution(self, df, target_col='delivery_time'):
        """
        绘制目标变量分布直方图和核密度曲线
        """
        print("绘制配送时长分布图...")
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        sns.histplot(data=df, x=target_col, bins=30, kde=True, ax=axes[0], color='skyblue')
        axes[0].set_title('配送时长分布直方图', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('配送时长 (分钟)', fontsize=12)
        axes[0].set_ylabel('频数', fontsize=12)
        axes[0].axvline(df[target_col].mean(), color='red', linestyle='--', label=f'均值: {df[target_col].mean():.1f}')
        axes[0].axvline(df[target_col].median(), color='green', linestyle='--', label=f'中位数: {df[target_col].median():.1f}')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        sns.kdeplot(data=df, x=target_col, fill=True, ax=axes[1], color='lightcoral')
        axes[1].set_title('配送时长核密度曲线', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('配送时长 (分钟)', fontsize=12)
        axes[1].set_ylabel('密度', fontsize=12)
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/distribution.png', bbox_inches='tight')
        plt.close()
        
    def plot_correlation_heatmap(self, df):
        """
        绘制特征相关性热力图
        """
        print("绘制特征相关性热力图...")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        corr_matrix = df[numeric_cols].corr()
        
        plt.figure(figsize=(16, 14))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
                    center=0, square=True, linewidths=1, cbar_kws={'shrink': 0.8},
                    annot_kws={'size': 8})
        plt.title('特征相关性热力图', fontsize=16, fontweight='bold', pad=20)
        plt.xticks(rotation=45, ha='right', fontsize=9)
        plt.yticks(fontsize=9)
        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/correlation_heatmap.png', bbox_inches='tight')
        plt.close()
        
    def plot_scatter_plots(self, df, target_col='delivery_time'):
        """
        绘制散点图：距离vs时长、骑手评分vs时长、负载vs时长
        """
        print("绘制散点图...")
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        sns.scatterplot(data=df, x='distance', y=target_col, alpha=0.5, ax=axes[0], color='blue')
        sns.regplot(data=df, x='distance', y=target_col, scatter=False, ax=axes[0], color='red', line_kws={'linestyle': '--'})
        axes[0].set_title('配送距离 vs 配送时长', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('配送距离 (km)', fontsize=12)
        axes[0].set_ylabel('配送时长 (分钟)', fontsize=12)
        axes[0].grid(alpha=0.3)
        
        sns.scatterplot(data=df, x='rider_rating', y=target_col, alpha=0.5, ax=axes[1], color='green')
        sns.regplot(data=df, x='rider_rating', y=target_col, scatter=False, ax=axes[1], color='red', line_kws={'linestyle': '--'})
        axes[1].set_title('骑手评分 vs 配送时长', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('骑手评分', fontsize=12)
        axes[1].set_ylabel('配送时长 (分钟)', fontsize=12)
        axes[1].grid(alpha=0.3)
        
        sns.scatterplot(data=df, x='rider_load', y=target_col, alpha=0.5, ax=axes[2], color='orange')
        sns.regplot(data=df, x='rider_load', y=target_col, scatter=False, ax=axes[2], color='red', line_kws={'linestyle': '--'})
        axes[2].set_title('骑手负载 vs 配送时长', fontsize=14, fontweight='bold')
        axes[2].set_xlabel('同时配送订单数', fontsize=12)
        axes[2].set_ylabel('配送时长 (分钟)', fontsize=12)
        axes[2].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/scatter_plots.png', bbox_inches='tight')
        plt.close()
        
    def plot_boxplots(self, df, target_col='delivery_time'):
        """
        绘制箱线图：天气、拥堵等级、交通工具对时长的分布
        """
        print("绘制箱线图...")
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        weather_order = ['晴', '多云', '小雨', '大雨', '暴雨', '雪']
        sns.boxplot(data=df, x='weather', y=target_col, ax=axes[0], order=weather_order, palette='Set2')
        axes[0].set_title('天气对配送时长的影响', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('天气', fontsize=12)
        axes[0].set_ylabel('配送时长 (分钟)', fontsize=12)
        axes[0].grid(alpha=0.3, axis='y')
        axes[0].tick_params(axis='x', rotation=45)
        
        congestion_order = ['畅通', '缓行', '拥堵', '严重拥堵']
        sns.boxplot(data=df, x='congestion_level', y=target_col, ax=axes[1], order=congestion_order, palette='Set1')
        axes[1].set_title('拥堵等级对配送时长的影响', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('拥堵等级', fontsize=12)
        axes[1].set_ylabel('配送时长 (分钟)', fontsize=12)
        axes[1].grid(alpha=0.3, axis='y')
        
        vehicle_order = ['电动车', '摩托车', '汽车']
        sns.boxplot(data=df, x='vehicle_type', y=target_col, ax=axes[2], order=vehicle_order, palette='Set3')
        axes[2].set_title('交通工具对配送时长的影响', fontsize=14, fontweight='bold')
        axes[2].set_xlabel('交通工具', fontsize=12)
        axes[2].set_ylabel('配送时长 (分钟)', fontsize=12)
        axes[2].grid(alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/boxplots.png', bbox_inches='tight')
        plt.close()
        
    def plot_time_trends(self, df, target_col='delivery_time'):
        """
        绘制折线图：小时、星期、节假日的平均时长趋势
        """
        print("绘制时间趋势图...")
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        hour_avg = df.groupby('hour')[target_col].mean()
        axes[0].plot(hour_avg.index, hour_avg.values, marker='o', linewidth=2, color='blue')
        axes[0].fill_between(hour_avg.index, hour_avg.values, alpha=0.3)
        axes[0].set_title('各小时平均配送时长', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('小时', fontsize=12)
        axes[0].set_ylabel('平均配送时长 (分钟)', fontsize=12)
        axes[0].set_xticks(range(0, 24, 2))
        axes[0].axvspan(7, 9, alpha=0.2, color='red', label='高峰')
        axes[0].axvspan(11, 13, alpha=0.2, color='red')
        axes[0].axvspan(17, 20, alpha=0.2, color='red')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        day_names = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
        day_avg = df.groupby('day_of_week')[target_col].mean()
        axes[1].bar(range(7), day_avg.values, color='skyblue', edgecolor='black')
        axes[1].set_title('各星期平均配送时长', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('星期', fontsize=12)
        axes[1].set_ylabel('平均配送时长 (分钟)', fontsize=12)
        axes[1].set_xticks(range(7))
        axes[1].set_xticklabels(day_names)
        axes[1].grid(alpha=0.3, axis='y')
        
        holiday_avg = df.groupby('is_holiday')[target_col].mean()
        holiday_labels = ['工作日', '节假日']
        axes[2].bar(range(2), holiday_avg.values, color=['lightgreen', 'orange'], edgecolor='black')
        axes[2].set_title('节假日对配送时长的影响', fontsize=14, fontweight='bold')
        axes[2].set_xlabel('', fontsize=12)
        axes[2].set_ylabel('平均配送时长 (分钟)', fontsize=12)
        axes[2].set_xticks(range(2))
        axes[2].set_xticklabels(holiday_labels)
        for i, v in enumerate(holiday_avg.values):
            axes[2].text(i, v + 0.5, f'{v:.1f}', ha='center', fontweight='bold')
        axes[2].grid(alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/time_trends.png', bbox_inches='tight')
        plt.close()
        
    def generate_all_plots(self, df):
        """
        生成所有EDA可视化图表
        """
        print("\n" + "="*50)
        print("开始生成EDA可视化图表")
        print("="*50 + "\n")
        
        self.plot_distribution(df)
        self.plot_correlation_heatmap(df)
        self.plot_scatter_plots(df)
        self.plot_boxplots(df)
        self.plot_time_trends(df)
        
        print("\n" + "="*50)
        print("所有EDA图表生成完成！")
        print(f"图表已保存到: {self.save_dir}/")
        print("="*50 + "\n")
        
    def generate_report(self, df):
        """
        生成数据分析报告
        """
        print("\n" + "="*50)
        print("生成数据分析报告")
        print("="*50 + "\n")
        
        report = []
        report.append("="*60)
        report.append("外卖配送时长预测 - 数据分析报告")
        report.append("="*60 + "\n")
        
        report.append("1. 数据基本信息")
        report.append("-"*40)
        report.append(f"总样本数: {len(df)}")
        report.append(f"特征数: {len(df.columns) - 1}")
        report.append(f"时间范围: {df['order_time'].min()} 至 {df['order_time'].max()}")
        report.append("")
        
        report.append("2. 配送时长统计")
        report.append("-"*40)
        report.append(f"平均配送时长: {df['delivery_time'].mean():.2f} 分钟")
        report.append(f"中位数: {df['delivery_time'].median():.2f} 分钟")
        report.append(f"标准差: {df['delivery_time'].std():.2f} 分钟")
        report.append(f"最小值: {df['delivery_time'].min():.2f} 分钟")
        report.append(f"最大值: {df['delivery_time'].max():.2f} 分钟")
        report.append("")
        
        report.append("3. 关键影响因素分析")
        report.append("-"*40)
        
        weather_avg = df.groupby('weather')['delivery_time'].mean().sort_values()
        report.append("天气影响:")
        for w, t in weather_avg.items():
            report.append(f"  {w}: {t:.1f} 分钟")
        report.append(f"  差异: {weather_avg.max() - weather_avg.min():.1f} 分钟")
        report.append("")
        
        congestion_avg = df.groupby('congestion_level')['delivery_time'].mean().sort_values()
        report.append("拥堵等级影响:")
        for c, t in congestion_avg.items():
            report.append(f"  {c}: {t:.1f} 分钟")
        report.append(f"  差异: {congestion_avg.max() - congestion_avg.min():.1f} 分钟")
        report.append("")
        
        peak_avg = df.groupby(df['hour'].apply(lambda x: '高峰' if (7<=x<=9 or 11<=x<=13 or 17<=x<=20) else '平峰'))['delivery_time'].mean()
        report.append("时段影响:")
        for p, t in peak_avg.items():
            report.append(f"  {p}: {t:.1f} 分钟")
        report.append("")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        corr = df[numeric_cols].corr()['delivery_time'].abs().sort_values(ascending=False)
        report.append("相关性Top5特征:")
        for i, (col, c) in enumerate(corr.head(6).items()):
            if col != 'delivery_time':
                report.append(f"  {i}. {col}: {c:.3f}")
        
        report_text = "\n".join(report)
        
        with open('reports/eda_report.txt', 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print(report_text)
        print(f"\n报告已保存到: reports/eda_report.txt")
        
        return report

if __name__ == '__main__':
    from data_generator import generate_delivery_data
    
    df = generate_delivery_data(2000)
    visualizer = EDAVisualizer()
    visualizer.generate_all_plots(df)
    visualizer.generate_report(df)
