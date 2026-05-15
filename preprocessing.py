import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class DataPreprocessor:
    """
    数据预处理与特征工程类
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.encoder = OneHotEncoder(sparse_output=False, drop='first')
        self.label_encoder = LabelEncoder()
        self.feature_names = None
        self.numeric_features = ['distance', 'prep_time', 'rider_age', 'rider_rating', 
                                 'rider_load', 'temperature', 'humidity', 'wind_speed', 
                                 'user_floor', 'order_amount', 'item_count']
        self.categorical_features = ['weather', 'congestion_level', 'vehicle_type']
        self.ordinal_features = ['area_difficulty']
        
    def clean_data(self, df):
        """
        数据清洗：处理异常值、缺失值、重复值
        """
        print("开始数据清洗...")
        
        df_cleaned = df.copy()
        
        print(f"原始数据量: {len(df_cleaned)}")
        
        df_cleaned = df_cleaned.drop_duplicates()
        print(f"删除重复值后: {len(df_cleaned)}")
        
        for col in self.numeric_features + ['delivery_time']:
            if col in df_cleaned.columns:
                Q1 = df_cleaned[col].quantile(0.25)
                Q3 = df_cleaned[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 3 * IQR
                upper_bound = Q3 + 3 * IQR
                outliers = df_cleaned[(df_cleaned[col] < lower_bound) | (df_cleaned[col] > upper_bound)].index
                if len(outliers) > 0:
                    print(f"  {col}: 删除 {len(outliers)} 个异常值")
                    df_cleaned = df_cleaned.drop(outliers)
        
        missing_values = df_cleaned.isnull().sum().sum()
        if missing_values > 0:
            print(f"处理缺失值: {missing_values} 个")
            for col in df_cleaned.columns:
                if df_cleaned[col].isnull().sum() > 0:
                    if col in self.numeric_features:
                        df_cleaned[col] = df_cleaned[col].fillna(df_cleaned[col].median())
                    else:
                        df_cleaned[col] = df_cleaned[col].fillna(df_cleaned[col].mode()[0])
        
        print(f"清洗后数据量: {len(df_cleaned)}")
        return df_cleaned
    
    def feature_engineering(self, df):
        """
        特征工程：时间特征、地理特征、类别特征、交互特征
        """
        print("开始特征工程...")
        
        df_features = df.copy()
        
        df_features = self._create_time_features(df_features)
        df_features = self._create_geographic_features(df_features)
        df_features = self._create_interaction_features(df_features)
        
        print(f"特征工程完成，特征数量: {len(df_features.columns)}")
        return df_features
    
    def _create_time_features(self, df):
        """
        创建时间特征
        """
        def get_time_period(hour):
            if 7 <= hour <= 9:
                return '早高峰'
            elif 11 <= hour <= 13:
                return '午高峰'
            elif 17 <= hour <= 20:
                return '晚高峰'
            elif 22 <= hour <= 24 or 0 <= hour < 6:
                return '夜间'
            else:
                return '平峰'
        
        df['time_period'] = df['hour'].apply(get_time_period)
        df['is_peak'] = df['time_period'].isin(['早高峰', '午高峰', '晚高峰']).astype(int)
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        
        return df
    
    def _create_geographic_features(self, df):
        """
        创建地理特征
        """
        df['distance_bin'] = pd.cut(df['distance'], 
                                    bins=[0, 2, 5, float('inf')],
                                    labels=['0-2km', '2-5km', '5km+'])
        return df
    
    def _create_interaction_features(self, df):
        """
        创建交互特征
        """
        congestion_map = {'畅通': 1, '缓行': 2, '拥堵': 3, '严重拥堵': 4}
        df['congestion_score'] = df['congestion_level'].map(congestion_map)
        
        weather_map = {'晴': 1, '多云': 2, '小雨': 3, '大雨': 4, '暴雨': 5, '雪': 6}
        df['weather_score'] = df['weather'].map(weather_map)
        
        df['distance_congestion'] = df['distance'] * df['congestion_score']
        df['weather_wind'] = df['weather_score'] * df['wind_speed']
        df['load_prep'] = df['rider_load'] * df['prep_time']
        
        return df
    
    def encode_features(self, df, is_train=True):
        """
        特征编码：One-Hot编码、标签编码、标准化
        """
        print("开始特征编码...")
        
        df_encoded = df.copy()
        
        for col in self.ordinal_features:
            if is_train:
                df_encoded[col] = self.label_encoder.fit_transform(df_encoded[col])
            else:
                df_encoded[col] = self.label_encoder.transform(df_encoded[col])
        
        if is_train:
            encoded_cats = self.encoder.fit_transform(df_encoded[self.categorical_features])
            encoded_df = pd.DataFrame(encoded_cats, 
                                      columns=self.encoder.get_feature_names_out(self.categorical_features),
                                      index=df_encoded.index)
        else:
            encoded_cats = self.encoder.transform(df_encoded[self.categorical_features])
            encoded_df = pd.DataFrame(encoded_cats, 
                                      columns=self.encoder.get_feature_names_out(self.categorical_features),
                                      index=df_encoded.index)
        
        df_encoded = pd.concat([df_encoded, encoded_df], axis=1)
        df_encoded = df_encoded.drop(self.categorical_features, axis=1)
        
        if 'time_period' in df_encoded.columns:
            df_encoded = df_encoded.drop('time_period', axis=1)
        if 'distance_bin' in df_encoded.columns:
            df_encoded = df_encoded.drop('distance_bin', axis=1)
        
        return df_encoded
    
    def scale_features(self, df, is_train=True):
        """
        数值特征标准化
        """
        print("开始特征标准化...")
        
        df_scaled = df.copy()
        
        features_to_scale = [col for col in self.numeric_features if col in df_scaled.columns]
        
        if is_train:
            df_scaled[features_to_scale] = self.scaler.fit_transform(df_scaled[features_to_scale])
        else:
            df_scaled[features_to_scale] = self.scaler.transform(df_scaled[features_to_scale])
        
        return df_scaled
    
    def split_by_time(self, df, train_ratio=0.8):
        """
        按时间划分数据集，避免数据泄露
        """
        print(f"按时间划分数据集: 训练集{train_ratio*100:.0f}%, 测试集{(1-train_ratio)*100:.0f}%")
        
        df_sorted = df.sort_values('order_time').reset_index(drop=True)
        split_idx = int(len(df_sorted) * train_ratio)
        
        train_df = df_sorted[:split_idx].reset_index(drop=True)
        test_df = df_sorted[split_idx:].reset_index(drop=True)
        
        print(f"训练集大小: {len(train_df)}, 测试集大小: {len(test_df)}")
        
        return train_df, test_df
    
    def prepare_for_modeling(self, df, target_col='delivery_time', drop_cols=['order_id', 'order_time', 'rider_id']):
        """
        准备建模数据：分离特征和标签，删除不需要的列
        """
        X = df.drop(drop_cols + [target_col], axis=1, errors='ignore')
        y = df[target_col]
        
        self.feature_names = X.columns.tolist()
        
        return X, y
    
    def full_preprocessing_pipeline(self, df, is_train=True, train_ratio=0.8):
        """
        完整的预处理流程
        """
        print("\n" + "="*50)
        print("开始完整的数据预处理流程")
        print("="*50 + "\n")
        
        df_cleaned = self.clean_data(df)
        
        if is_train:
            train_df, test_df = self.split_by_time(df_cleaned, train_ratio)
            
            train_features = self.feature_engineering(train_df)
            test_features = self.feature_engineering(test_df)
            
            train_encoded = self.encode_features(train_features, is_train=True)
            test_encoded = self.encode_features(test_features, is_train=False)
            
            train_scaled = self.scale_features(train_encoded, is_train=True)
            test_scaled = self.scale_features(test_encoded, is_train=False)
            
            X_train, y_train = self.prepare_for_modeling(train_scaled)
            X_test, y_test = self.prepare_for_modeling(test_scaled)
            
            print("\n" + "="*50)
            print("数据预处理完成！")
            print("="*50 + "\n")
            
            return X_train, X_test, y_train, y_test, self.feature_names
        else:
            df_features = self.feature_engineering(df_cleaned)
            df_encoded = self.encode_features(df_features, is_train=False)
            df_scaled = self.scale_features(df_encoded, is_train=False)
            X, _ = self.prepare_for_modeling(df_scaled)
            return X

if __name__ == '__main__':
    from data_generator import generate_delivery_data
    
    df = generate_delivery_data(1000)
    preprocessor = DataPreprocessor()
    X_train, X_test, y_train, y_test, feature_names = preprocessor.full_preprocessing_pipeline(df)
    
    print(f"\n训练集特征形状: {X_train.shape}")
    print(f"测试集特征形状: {X_test.shape}")
    print(f"\n特征列表: {feature_names}")
    print(f"\n训练集前3行:")
    print(X_train.head(3))
