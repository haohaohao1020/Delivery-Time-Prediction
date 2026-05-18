import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings('ignore')

class DeliveryTimePredictor:
    """
    配送时长预测接口类
    """
    
    def __init__(self, model_path='models/xgboost_model.pkl', scaler=None):
        """
        初始化预测器
        """
        self.model = self.load_model(model_path)
        self.scaler = scaler
        self.prediction_history = []
        
    def load_model(self, model_path):
        """
        加载训练好的模型
        """
        try:
            model = joblib.load(model_path)
            print(f"模型加载成功: {model_path}")
            return model
        except Exception as e:
            print(f"模型加载失败: {e}")
            return None
    
    def preprocess_input(self, input_data):
        """
        预处理输入数据
        """
        if isinstance(input_data, dict):
            df = pd.DataFrame([input_data])
        else:
            df = input_data.copy()
        
        weather_map = {'晴': 1, '多云': 2, '小雨': 3, '大雨': 4, '暴雨': 5, '雪': 6}
        congestion_map = {'畅通': 1, '缓行': 2, '拥堵': 3, '严重拥堵': 4}
        vehicle_map = {'电动车': 1, '摩托车': 2, '汽车': 3}
        difficulty_map = {'低': 1, '中': 2, '高': 3}
        
        if 'weather' in df.columns:
            df['weather_score'] = df['weather'].map(weather_map).fillna(1)
        if 'congestion_level' in df.columns:
            df['congestion_score'] = df['congestion_level'].map(congestion_map).fillna(1)
        if 'vehicle_type' in df.columns:
            df['vehicle_type_score'] = df['vehicle_type'].map(vehicle_map).fillna(1)
        if 'area_difficulty' in df.columns:
            df['area_difficulty'] = df['area_difficulty'].map(difficulty_map).fillna(1)
        
        if 'distance' in df.columns and 'congestion_score' in df.columns:
            df['distance_congestion'] = df['distance'] * df['congestion_score']
        if 'weather_score' in df.columns and 'wind_speed' in df.columns:
            df['weather_wind'] = df['weather_score'] * df['wind_speed']
        if 'rider_load' in df.columns and 'prep_time' in df.columns:
            df['load_prep'] = df['rider_load'] * df['prep_time']
        
        if 'hour' in df.columns:
            df['is_peak'] = df['hour'].apply(lambda x: 1 if (7<=x<=9 or 11<=x<=13 or 17<=x<=20) else 0)
            df['is_weekend'] = ((df['day_of_week'] >= 5).astype(int) if 'day_of_week' in df.columns else 0)
            df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
            df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        
        feature_order = [
            'hour', 'day_of_week', 'is_holiday', 'temperature', 'humidity',
            'wind_speed', 'distance', 'prep_time', 'rider_age', 'rider_rating',
            'rider_load', 'user_floor', 'area_difficulty', 'order_amount',
            'item_count', 'is_peak', 'is_weekend', 'hour_sin', 'hour_cos',
            'congestion_score', 'weather_score', 'distance_congestion',
            'weather_wind', 'load_prep'
        ]
        
        for col in feature_order:
            if col not in df.columns:
                df[col] = 0
        
        df_encoded = df[feature_order].copy()
        
        # 确保所有可能的类别列都存在 (即使值为0)
        all_categories = {
            'weather': ['晴', '多云', '小雨', '大雨', '暴雨', '雪'],
            'congestion_level': ['畅通', '缓行', '拥堵', '严重拥堵'],
            'vehicle_type': ['电动车', '摩托车', '汽车']
        }
        
        for col in ['weather', 'congestion_level', 'vehicle_type']:
            if col in df.columns:
                # 为每个可能的类别创建列
                for cat in all_categories[col]:
                    col_name = f"{col}_{cat}"
                    df_encoded[col_name] = (df[col] == cat).astype(int)
        
        # 确保列顺序和训练时一致 (XGBoost对列顺序敏感)
        if hasattr(self.model, 'feature_names_in_'):
            # sklearn模型有feature_names_in_属性
            expected_features = list(self.model.feature_names_in_)
            # 只保留模型期望的特征，并按正确顺序
            df_encoded = df_encoded.reindex(columns=expected_features, fill_value=0)
        elif hasattr(self.model, 'get_booster'):
            # XGBoost模型
            booster = self.model.get_booster()
            expected_features = booster.feature_names
            if expected_features is not None:
                df_encoded = df_encoded.reindex(columns=expected_features, fill_value=0)
        
        return df_encoded
    
    def predict_single(self, input_data, return_intervals=False):
        """
        单条预测
        """
        if self.model is None:
            return None
        
        X = self.preprocess_input(input_data)
        
        # 检测模型类型并调用正确的预测方式
        model_type = str(type(self.model)).lower()
        
        if 'keras' in model_type or 'tensorflow' in model_type:
            # LSTM / Keras模型需要3D输入
            X_np = X.values
            if len(X_np.shape) == 2:
                X_np = X_np.reshape(X_np.shape[0], 1, X_np.shape[1])
            try:
                prediction = self.model.predict(X_np, verbose=0).flatten()[0]
            except:
                prediction = self.model.predict(X_np).flatten()[0]
        else:
            # Scikit-learn, XGBoost, LightGBM等传统模型
            # 对于XGBoost，使用numpy数组避免特征名问题
            if 'xgboost' in model_type:
                prediction = self.model.predict(X.values)[0]
            else:
                prediction = self.model.predict(X)[0]
        
        confidence_interval = (prediction - 3, prediction + 3)
        
        result = {
            'predicted_time': round(float(prediction), 1),
            'confidence_interval': (round(confidence_interval[0], 1), round(confidence_interval[1], 1)),
            'input_data': input_data
        }
        
        self.prediction_history.append(result)
        
        if return_intervals:
            return result
        else:
            return round(float(prediction), 1)
    
    def predict_batch(self, input_df):
        """
        批量预测
        """
        if self.model is None:
            return None
        
        results = []
        for _, row in input_df.iterrows():
            pred = self.predict_single(row.to_dict())
            results.append(pred)
        
        output_df = input_df.copy()
        output_df['predicted_delivery_time'] = results
        
        return output_df
    
    def get_prediction_history(self):
        """
        获取预测历史
        """
        return self.prediction_history
    
    def clear_history(self):
        """
        清空预测历史
        """
        self.prediction_history = []
        print("预测历史已清空")

def create_sample_input():
    """
    创建示例输入数据
    """
    sample = {
        'hour': 12,
        'day_of_week': 2,
        'is_holiday': 0,
        'temperature': 25,
        'humidity': 60,
        'wind_speed': 2,
        'distance': 3.5,
        'prep_time': 15,
        'rider_age': 28,
        'rider_rating': 4.8,
        'rider_load': 3,
        'vehicle_type': '电动车',
        'user_floor': 5,
        'area_difficulty': '中',
        'order_amount': 45.0,
        'item_count': 2,
        'weather': '晴',
        'congestion_level': '缓行'
    }
    return sample

if __name__ == '__main__':
    print("="*50)
    print("外卖配送时长预测接口测试")
    print("="*50)
    
    try:
        predictor = DeliveryTimePredictor()
        
        print("\n测试单条预测:")
        sample_input = create_sample_input()
        print("输入数据:")
        for k, v in sample_input.items():
            print(f"  {k}: {v}")
        
        result = predictor.predict_single(sample_input, return_intervals=True)
        print(f"\n预测配送时长: {result['predicted_time']} 分钟")
        print(f"置信区间: {result['confidence_interval'][0]} - {result['confidence_interval'][1]} 分钟")
        
        print("\n测试批量预测:")
        batch_data = pd.DataFrame([
            sample_input,
            {**sample_input, 'distance': 5.0, 'weather': '大雨', 'hour': 18},
            {**sample_input, 'distance': 2.0, 'rider_load': 5, 'congestion_level': '严重拥堵'},
        ])
        
        batch_result = predictor.predict_batch(batch_data)
        print(batch_result[['distance', 'weather', 'hour', 'predicted_delivery_time']])
        
        print("\n预测历史记录数:", len(predictor.get_prediction_history()))
        
    except Exception as e:
        print(f"测试出错: {e}")
        print("请先运行完整流程训练模型")
