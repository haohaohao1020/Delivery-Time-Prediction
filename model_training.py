import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import warnings
warnings.filterwarnings('ignore')

class ModelTrainer:
    """
    模型训练类：对比5种主流模型
    """
    
    def __init__(self, models_dir='models'):
        self.models_dir = models_dir
        self.models = {}
        self.predictions = {}
        self.results = {}
        
    def train_linear_regression(self, X_train, y_train, X_test, y_test):
        """
        训练线性回归模型（基准模型）
        """
        print("\n" + "="*50)
        print("训练线性回归模型")
        print("="*50)
        
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
        
        print(f"训练集RMSE: {train_rmse:.4f}")
        print(f"测试集RMSE: {test_rmse:.4f}")
        
        self.models['linear_regression'] = model
        self.predictions['linear_regression'] = y_pred_test
        
        return model, y_pred_test
    
    def train_random_forest(self, X_train, y_train, X_test, y_test, use_grid_search=False):
        """
        训练随机森林回归模型
        """
        print("\n" + "="*50)
        print("训练随机森林回归模型")
        print("="*50)
        
        if use_grid_search:
            param_grid = {
                'n_estimators': [100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2]
            }
            
            rf = RandomForestRegressor(random_state=42, n_jobs=-1)
            grid_search = GridSearchCV(rf, param_grid, cv=3, scoring='neg_mean_squared_error', 
                                      n_jobs=-1, verbose=1)
            grid_search.fit(X_train, y_train)
            
            print(f"最佳参数: {grid_search.best_params_}")
            model = grid_search.best_estimator_
        else:
            model = RandomForestRegressor(
                n_estimators=200,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
            model.fit(X_train, y_train)
        
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
        
        print(f"训练集RMSE: {train_rmse:.4f}")
        print(f"测试集RMSE: {test_rmse:.4f}")
        
        self.models['random_forest'] = model
        self.predictions['random_forest'] = y_pred_test
        
        return model, y_pred_test
    
    def train_xgboost(self, X_train, y_train, X_test, y_test, use_grid_search=False):
        """
        训练XGBoost回归模型
        """
        print("\n" + "="*50)
        print("训练XGBoost回归模型")
        print("="*50)
        
        if use_grid_search:
            param_grid = {
                'n_estimators': [100, 200],
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.1],
                'subsample': [0.8, 1.0]
            }
            
            xgb_model = xgb.XGBRegressor(random_state=42, n_jobs=-1, objective='reg:squarederror')
            grid_search = GridSearchCV(xgb_model, param_grid, cv=3, 
                                      scoring='neg_mean_squared_error', 
                                      n_jobs=-1, verbose=1)
            grid_search.fit(X_train, y_train)
            
            print(f"最佳参数: {grid_search.best_params_}")
            model = grid_search.best_estimator_
        else:
            model = xgb.XGBRegressor(
                n_estimators=200,
                max_depth=7,
                learning_rate=0.1,
                subsample=0.8,
                random_state=42,
                n_jobs=-1,
                objective='reg:squarederror'
            )
            model.fit(X_train, y_train, 
                     eval_set=[(X_test, y_test)],
                     verbose=False)
        
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
        
        print(f"训练集RMSE: {train_rmse:.4f}")
        print(f"测试集RMSE: {test_rmse:.4f}")
        
        self.models['xgboost'] = model
        self.predictions['xgboost'] = y_pred_test
        
        return model, y_pred_test
    
    def train_lightgbm(self, X_train, y_train, X_test, y_test, use_grid_search=False):
        """
        训练LightGBM回归模型
        """
        print("\n" + "="*50)
        print("训练LightGBM回归模型")
        print("="*50)
        
        if use_grid_search:
            param_grid = {
                'n_estimators': [100, 200],
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.1],
                'num_leaves': [31, 63]
            }
            
            lgb_model = lgb.LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1)
            grid_search = GridSearchCV(lgb_model, param_grid, cv=3, 
                                      scoring='neg_mean_squared_error', 
                                      n_jobs=-1, verbose=1)
            grid_search.fit(X_train, y_train)
            
            print(f"最佳参数: {grid_search.best_params_}")
            model = grid_search.best_estimator_
        else:
            model = lgb.LGBMRegressor(
                n_estimators=200,
                max_depth=7,
                learning_rate=0.1,
                num_leaves=63,
                random_state=42,
                n_jobs=-1,
                verbose=-1
            )
            model.fit(X_train, y_train, 
                     eval_set=[(X_test, y_test)],
                     verbose=False)
        
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
        
        print(f"训练集RMSE: {train_rmse:.4f}")
        print(f"测试集RMSE: {test_rmse:.4f}")
        
        self.models['lightgbm'] = model
        self.predictions['lightgbm'] = y_pred_test
        
        return model, y_pred_test
    
    def train_lstm(self, X_train, y_train, X_test, y_test, epochs=100, batch_size=32):
        """
        训练LSTM神经网络模型
        """
        print("\n" + "="*50)
        print("训练LSTM神经网络模型")
        print("="*50)
        
        X_train_lstm = X_train.values.reshape((X_train.shape[0], 1, X_train.shape[1]))
        X_test_lstm = X_test.values.reshape((X_test.shape[0], 1, X_test.shape[1]))
        
        model = Sequential([
            LSTM(128, input_shape=(1, X_train.shape[1]), return_sequences=True),
            Dropout(0.2),
            LSTM(64, return_sequences=False),
            Dropout(0.2),
            Dense(32, activation='relu'),
            Dense(1)
        ])
        
        model.compile(optimizer='adam', loss='mse')
        
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        )
        
        history = model.fit(
            X_train_lstm, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(X_test_lstm, y_test),
            callbacks=[early_stopping],
            verbose=1
        )
        
        y_pred_train = model.predict(X_train_lstm, verbose=0).flatten()
        y_pred_test = model.predict(X_test_lstm, verbose=0).flatten()
        
        train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
        
        print(f"训练集RMSE: {train_rmse:.4f}")
        print(f"测试集RMSE: {test_rmse:.4f}")
        
        self.models['lstm'] = model
        self.predictions['lstm'] = y_pred_test
        
        return model, y_pred_test, history
    
    def train_all_models(self, X_train, y_train, X_test, y_test, use_grid_search=False):
        """
        训练所有模型
        """
        print("\n" + "="*60)
        print("开始训练所有模型")
        print("="*60)
        
        self.train_linear_regression(X_train, y_train, X_test, y_test)
        self.train_random_forest(X_train, y_train, X_test, y_test, use_grid_search)
        self.train_xgboost(X_train, y_train, X_test, y_test, use_grid_search)
        self.train_lightgbm(X_train, y_train, X_test, y_test, use_grid_search)
        self.train_lstm(X_train, y_train, X_test, y_test)
        
        print("\n" + "="*60)
        print("所有模型训练完成！")
        print("="*60 + "\n")
        
        return self.models, self.predictions
    
    def evaluate_models(self, y_test):
        """
        评估所有模型性能
        """
        print("\n" + "="*60)
        print("模型性能评估")
        print("="*60 + "\n")
        
        results = []
        
        for model_name, y_pred in self.predictions.items():
            mae = mean_absolute_error(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test, y_pred)
            mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
            
            results.append({
                'model': model_name,
                'MAE': mae,
                'MSE': mse,
                'RMSE': rmse,
                'R2': r2,
                'MAPE': mape
            })
            
            print(f"{model_name:20s}: MAE={mae:.4f}, RMSE={rmse:.4f}, R2={r2:.4f}, MAPE={mape:.2f}%")
        
        self.results = pd.DataFrame(results)
        
        best_model = self.results.loc[self.results['RMSE'].idxmin()]
        print(f"\n最佳模型: {best_model['model']} (RMSE={best_model['RMSE']:.4f})")
        
        return self.results
    
    def save_best_model(self, model_name='xgboost'):
        """
        保存最佳模型
        """
        if model_name in self.models:
            model = self.models[model_name]
            
            if model_name == 'lstm':
                model.save(f'{self.models_dir}/{model_name}_model.h5')
                print(f"LSTM模型已保存到: {self.models_dir}/{model_name}_model.h5")
            else:
                joblib.dump(model, f'{self.models_dir}/{model_name}_model.pkl')
                print(f"{model_name}模型已保存到: {self.models_dir}/{model_name}_model.pkl")
            
            return model
        else:
            print(f"模型 {model_name} 不存在！")
            return None
    
    def get_feature_importance(self, model_name, feature_names):
        """
        获取特征重要性
        """
        if model_name not in self.models:
            print(f"模型 {model_name} 不存在！")
            return None
        
        model = self.models[model_name]
        
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
            feature_importance = pd.DataFrame({
                'feature': feature_names,
                'importance': importance
            }).sort_values('importance', ascending=False)
            
            return feature_importance
        else:
            print(f"模型 {model_name} 不支持特征重要性！")
            return None

if __name__ == '__main__':
    from data_generator import generate_delivery_data
    from preprocessing import DataPreprocessor
    
    df = generate_delivery_data(5000)
    preprocessor = DataPreprocessor()
    X_train, X_test, y_train, y_test, feature_names = preprocessor.full_preprocessing_pipeline(df)
    
    trainer = ModelTrainer()
    trainer.train_all_models(X_train, y_train, X_test, y_test)
    trainer.evaluate_models(y_test)
    trainer.save_best_model('xgboost')
