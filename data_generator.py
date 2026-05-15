import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

def generate_delivery_data(n_samples=10000):
    """
    生成外卖配送时长预测数据集
    
    参数:
        n_samples: 样本数量，默认10000
    
    返回:
        DataFrame: 包含20+特征的数据集
    """
    print(f"正在生成 {n_samples} 条配送数据...")
    
    data = {}
    
    data['order_id'] = [f'ORD{i:06d}' for i in range(1, n_samples + 1)]
    
    base_date = datetime(2024, 1, 1)
    order_dates = [base_date + timedelta(minutes=np.random.randint(0, 90*24*60)) for _ in range(n_samples)]
    order_dates.sort()
    data['order_time'] = order_dates
    data['hour'] = [d.hour for d in order_dates]
    data['day_of_week'] = [d.weekday() for d in order_dates]
    
    holidays = set()
    for i in range(90):
        current_date = base_date + timedelta(days=i)
        if current_date.weekday() >= 5 or np.random.random() < 0.05:
            holidays.add(current_date.date())
    
    data['is_holiday'] = [1 if d.date() in holidays else 0 for d in order_dates]
    
    weather_probs = [0.45, 0.25, 0.15, 0.08, 0.04, 0.03]
    weather_types = ['晴', '多云', '小雨', '大雨', '暴雨', '雪']
    data['weather'] = np.random.choice(weather_types, n_samples, p=weather_probs)
    
    season_effect = [np.sin((d.month - 1) * np.pi / 6) * 15 for d in order_dates]
    data['temperature'] = np.clip(20 + np.array(season_effect) + np.random.normal(0, 5, n_samples), -10, 40)
    
    data['humidity'] = np.clip(60 + np.random.normal(0, 15, n_samples), 20, 100)
    data['wind_speed'] = np.random.randint(0, 11, n_samples)
    
    distance = np.random.gamma(shape=2, scale=1.5, size=n_samples)
    distance = np.clip(distance, 0.5, 10)
    road_correction = 1.2 + np.random.normal(0, 0.15, n_samples)
    data['distance'] = np.round(distance * road_correction, 2)
    
    congestion_probs = [0.35, 0.35, 0.20, 0.10]
    congestion_levels = ['畅通', '缓行', '拥堵', '严重拥堵']
    data['congestion_level'] = np.random.choice(congestion_levels, n_samples, p=congestion_probs)
    
    for i in range(n_samples):
        hour = data['hour'][i]
        if (7 <= hour <= 9) or (11 <= hour <= 13) or (17 <= hour <= 20):
            if np.random.random() < 0.4:
                data['congestion_level'][i] = np.random.choice(['拥堵', '严重拥堵'])
    
    data['prep_time'] = np.clip(15 + np.random.normal(0, 5, n_samples), 5, 30)
    
    data['rider_id'] = [f'RIDER{np.random.randint(1, 201):03d}' for _ in range(n_samples)]
    
    data['rider_age'] = np.random.randint(18, 56, n_samples)
    data['rider_rating'] = np.clip(3.5 + np.random.normal(0, 0.5, n_samples), 1.0, 5.0)
    data['rider_load'] = np.random.poisson(lam=3, size=n_samples)
    data['rider_load'] = np.clip(data['rider_load'], 1, 8)
    
    vehicle_probs = [0.60, 0.30, 0.10]
    vehicle_types = ['电动车', '摩托车', '汽车']
    data['vehicle_type'] = np.random.choice(vehicle_types, n_samples, p=vehicle_probs)
    
    floor = np.random.randint(0, 31, n_samples)
    floor[floor > 30] = 30
    data['user_floor'] = floor
    
    difficulty_probs = [0.50, 0.35, 0.15]
    difficulty_levels = ['低', '中', '高']
    data['area_difficulty'] = np.random.choice(difficulty_levels, n_samples, p=difficulty_probs)
    
    data['order_amount'] = np.round(np.random.gamma(shape=2, scale=25, size=n_samples), 2)
    data['order_amount'] = np.clip(data['order_amount'], 10, 200)
    data['item_count'] = np.random.poisson(lam=3, size=n_samples)
    data['item_count'] = np.clip(data['item_count'], 1, 20)
    
    df = pd.DataFrame(data)
    
    df = calculate_actual_delivery_time(df)
    
    n_outliers = int(n_samples * 0.05)
    outlier_indices = np.random.choice(df.index, n_outliers, replace=False)
    df.loc[outlier_indices, 'delivery_time'] *= np.random.uniform(1.5, 2.5, n_outliers)
    df.loc[outlier_indices, 'delivery_time'] = np.clip(df.loc[outlier_indices, 'delivery_time'], 10, 120)
    
    df['delivery_time'] = np.round(df['delivery_time'], 1)
    
    print(f"数据集生成完成！共 {len(df)} 条记录")
    print(f"特征数量: {len(df.columns) - 1}")
    print(f"标签范围: {df['delivery_time'].min():.1f} - {df['delivery_time'].max():.1f} 分钟")
    print(f"平均配送时长: {df['delivery_time'].mean():.1f} 分钟")
    
    return df

def calculate_actual_delivery_time(df):
    """
    根据业务规则计算实际配送时长
    """
    base_time = 15
    
    distance_effect = df['distance'] * 2.5
    
    weather_effect = df['weather'].map({
        '晴': 0,
        '多云': 1,
        '小雨': 5,
        '大雨': 12,
        '暴雨': 20,
        '雪': 18
    })
    
    congestion_effect = df['congestion_level'].map({
        '畅通': 0,
        '缓行': 4,
        '拥堵': 10,
        '严重拥堵': 18
    })
    
    peak_hours = df['hour'].apply(lambda x: (7 <= x <= 9) or (11 <= x <= 13) or (17 <= x <= 20))
    peak_effect = peak_hours * 8
    
    holiday_effect = df['is_holiday'] * 5
    
    prep_effect = df['prep_time'] * 0.6
    
    load_effect = (df['rider_load'] - 1) * 2.5
    
    rating_effect = (5 - df['rider_rating']) * 1.5
    
    vehicle_effect = df['vehicle_type'].map({
        '电动车': 0,
        '摩托车': -3,
        '汽车': -5
    })
    
    floor_effect = df['user_floor'].apply(lambda x: 0 if x == 0 else x * 0.2)
    
    difficulty_effect = df['area_difficulty'].map({
        '低': 0,
        '中': 3,
        '高': 8
    })
    
    noise = np.random.normal(0, 3, len(df))
    
    total_time = (base_time + distance_effect + weather_effect + congestion_effect +
                  peak_effect + holiday_effect + prep_effect + load_effect +
                  rating_effect + vehicle_effect + floor_effect + difficulty_effect + noise)
    
    df['delivery_time'] = np.clip(total_time, 10, 90)
    
    return df

def save_dataset(df, filepath='data/delivery_dataset.csv'):
    """
    保存数据集到CSV文件
    """
    df.to_csv(filepath, index=False, encoding='utf-8-sig')
    print(f"数据集已保存到: {filepath}")

if __name__ == '__main__':
    df = generate_delivery_data(10000)
    save_dataset(df)
    print("\n数据集前5行预览:")
    print(df.head())
    print("\n数据统计信息:")
    print(df.describe())
