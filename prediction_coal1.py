# Newcastle Coal Futures Price Prediction Model
# Complete ML/AI Pipeline Implementation

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Import ML libraries
from sklearn.model_selection import train_test_split, TimeSeriesSplit, GridSearchCV
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor
from sklearn.svm import SVR
import xgboost as xgb
import lightgbm as lgb

# Deep Learning
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# Time series specific
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
import ta  # Technical Analysis library

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ========================
# 1. DATA LOADING & CLEANING
# ========================

def load_and_clean_data(filepath):
    """Load and clean the Newcastle Coal Futures data"""
    df = pd.read_csv(filepath)
    
    # Convert Date to datetime
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Clean percentage strings
    df['Change %'] = df['Change %'].str.replace('%', '').astype(float) / 100
    
    # Clean volume
    df['Vol.'] = df['Vol.'].str.replace('K', '').fillna(0)
    df['Vol.'] = pd.to_numeric(df['Vol.'], errors='coerce') * 1000
    
    # Sort by date
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Handle missing values
    df = df.fillna(method='ffill')
    
    return df

# ========================
# 2. FEATURE ENGINEERING
# ========================

def create_technical_features(df):
    """Create technical indicators and features"""
    df = df.copy()
    
    # Price-based features
    df['HL_Range'] = df['High'] - df['Low']
    df['OC_Range'] = abs(df['Open'] - df['Price'])
    df['HL_Ratio'] = df['High'] / df['Low']
    df['Price_Position'] = (df['Price'] - df['Low']) / (df['High'] - df['Low'] + 1e-10)
    
    # Moving Averages
    for window in [5, 10, 20, 50, 100, 200]:
        df[f'MA_{window}'] = df['Price'].rolling(window=window).mean()
        df[f'Price_MA_{window}_Ratio'] = df['Price'] / df[f'MA_{window}']
    
    # Exponential Moving Averages
    for span in [12, 26]:
        df[f'EMA_{span}'] = df['Price'].ewm(span=span).mean()
    
    # MACD
    df['MACD'] = df['EMA_12'] - df['EMA_26']
    df['MACD_Signal'] = df['MACD'].ewm(span=9).mean()
    df['MACD_Histogram'] = df['MACD'] - df['MACD_Signal']
    
    # RSI
    df['RSI'] = ta.momentum.RSIIndicator(df['Price'], window=14).rsi()
    
    # Bollinger Bands
    bb = ta.volatility.BollingerBands(df['Price'], window=20, window_dev=2)
    df['BB_Upper'] = bb.bollinger_hband()
    df['BB_Lower'] = bb.bollinger_lband()
    df['BB_Middle'] = bb.bollinger_mavg()
    df['BB_Width'] = df['BB_Upper'] - df['BB_Lower']
    df['BB_Position'] = (df['Price'] - df['BB_Lower']) / (df['BB_Width'] + 1e-10)
    
    # Stochastic Oscillator
    stoch = ta.momentum.StochasticOscillator(df['High'], df['Low'], df['Price'])
    df['Stochastic_K'] = stoch.stoch()
    df['Stochastic_D'] = stoch.stoch_signal()
    
    # ATR (Average True Range)
    df['ATR'] = ta.volatility.AverageTrueRange(df['High'], df['Low'], df['Price']).average_true_range()
    
    # Volatility
    df['Volatility_20'] = df['Price'].rolling(window=20).std()
    df['Volatility_60'] = df['Price'].rolling(window=60).std()
    
    # Price Lags
    for lag in range(1, 31):
        df[f'Price_Lag_{lag}'] = df['Price'].shift(lag)
        
    # Volume Lags
    for lag in range(1, 11):
        df[f'Volume_Lag_{lag}'] = df['Vol.'].shift(lag)
    
    # Returns
    df['Returns_1'] = df['Price'].pct_change(1)
    df['Returns_5'] = df['Price'].pct_change(5)
    df['Returns_10'] = df['Price'].pct_change(10)
    df['Returns_20'] = df['Price'].pct_change(20)
    
    # Cumulative Returns
    df['Cumulative_Returns'] = (1 + df['Returns_1']).cumprod()
    
    # Time-based features
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Day'] = df['Date'].dt.day
    df['DayOfWeek'] = df['Date'].dt.dayofweek
    df['Quarter'] = df['Date'].dt.quarter
    df['DayOfYear'] = df['Date'].dt.dayofyear
    df['WeekOfYear'] = df['Date'].dt.isocalendar().week
    
    # Cyclical encoding for time features
    df['Month_sin'] = np.sin(2 * np.pi * df['Month'] / 12)
    df['Month_cos'] = np.cos(2 * np.pi * df['Month'] / 12)
    df['Day_sin'] = np.sin(2 * np.pi * df['Day'] / 31)
    df['Day_cos'] = np.cos(2 * np.pi * df['Day'] / 31)
    df['DayOfWeek_sin'] = np.sin(2 * np.pi * df['DayOfWeek'] / 7)
    df['DayOfWeek_cos'] = np.cos(2 * np.pi * df['DayOfWeek'] / 7)
    
    # Market Regime Detection
    df['Market_Regime'] = pd.cut(df['Volatility_20'], 
                                  bins=[0, df['Volatility_20'].quantile(0.33), 
                                        df['Volatility_20'].quantile(0.67), np.inf],
                                  labels=['Low_Vol', 'Med_Vol', 'High_Vol'])
    
    # Trend Indicators
    df['Trend_20'] = np.where(df['MA_20'] > df['MA_20'].shift(1), 1, -1)
    df['Trend_50'] = np.where(df['MA_50'] > df['MA_50'].shift(1), 1, -1)
    
    # Support and Resistance Levels
    df['Resistance_21'] = df['High'].rolling(window=21).max()
    df['Support_21'] = df['Low'].rolling(window=21).min()
    df['Distance_from_Resistance'] = df['Price'] - df['Resistance_21']
    df['Distance_from_Support'] = df['Price'] - df['Support_21']
    
    return df

# ========================
# 3. MODEL IMPLEMENTATIONS
# ========================

class CoalPricePredictor:

    def plot_all_predictions_vs_actual(self, y_test):
        """Plot all model predictions vs actuals on a single line graph, using correct test dates."""
        # Use the index of y_test to select the correct dates from the dataframe
        if hasattr(y_test, 'index'):
            test_dates = self.df.loc[y_test.index, 'Date']
        else:
            # fallback: use last len(y_test) dates (legacy behavior)
            test_dates = self.df['Date'].iloc[-len(y_test):]
        plt.figure(figsize=(12, 6))
        plt.plot(test_dates, y_test, label='Actual', linewidth=2)
        for model_name, y_pred in self.predictions.items():
            if len(y_pred) == len(y_test):
                plt.plot(test_dates, y_pred, label=f'Predicted - {model_name}')
        plt.xlabel('Date')
        plt.ylabel('Price')
        plt.title('Coal Futures: Actual vs Predicted (All Models)')
        plt.legend()
        plt.tight_layout()
        plt.show()
    def __init__(self, df):
        self.df = df
        self.models = {}
        self.predictions = {}
        self.metrics = {}
        
    def prepare_data(self, target_col='Price', feature_cols=None, test_size=0.2, split_date=None):
        """Prepare data for modeling with correct scaling and chronological split."""
        df_clean = self.df.dropna()
        if feature_cols is None:
            feature_cols = [col for col in df_clean.select_dtypes(include=[np.number]).columns 
                            if col not in [target_col, 'Date'] and not col.startswith('Price_Lag')][:50]
        X = df_clean[feature_cols]
        y = df_clean[target_col]
        # Chronological split by date if split_date provided, else by index
        if split_date is not None:
            X_train = X[df_clean['Date'] < split_date]
            X_test = X[df_clean['Date'] >= split_date]
            y_train = y[df_clean['Date'] < split_date]
            y_test = y[df_clean['Date'] >= split_date]
        else:
            split_index = int(len(X) * (1 - test_size))
            X_train, X_test = X[:split_index], X[split_index:]
            y_train, y_test = y[:split_index], y[split_index:]
        # Scale features only
        self.scaler_X = StandardScaler()
        X_train_scaled = self.scaler_X.fit_transform(X_train)
        X_test_scaled = self.scaler_X.transform(X_test)
        # For deep learning, scale y as well
        self.scaler_y = StandardScaler()
        y_train_scaled = self.scaler_y.fit_transform(y_train.values.reshape(-1, 1)).ravel()
        y_test_scaled = self.scaler_y.transform(y_test.values.reshape(-1, 1)).ravel()
        # Return both scaled and raw y for use in different model types
        return X_train_scaled, X_test_scaled, y_train, y_test, y_train_scaled, y_test_scaled, X_train, X_test
    
    def train_linear_models(self, X_train, X_test, y_train, y_test):
        """Train linear regression models"""
        models = {
            'Linear': LinearRegression(),
            'Ridge': Ridge(alpha=2.0),
            'Lasso': Lasso(alpha=0.01)
        }
        
        for name, model in models.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            self.models[name] = model
            self.predictions[name] = y_pred
            self.metrics[name] = self.calculate_metrics(y_test, y_pred)
            print(f"{name} Model - R²: {self.metrics[name]['r2']:.4f}")
    
    def train_tree_models(self, X_train, X_test, y_train, y_test):
        """Train tree-based models"""
        models = {
            'RandomForest': RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            ),
            'GradientBoost': GradientBoostingRegressor(
                n_estimators=100,
                max_depth=15,
                learning_rate=0.001,
                random_state=42
            ),
            'XGBoost': xgb.XGBRegressor(
                n_estimators=100,
                max_depth=15,
                learning_rate=0.001,
                random_state=42
            ),
            'LightGBM': lgb.LGBMRegressor(
                n_estimators=100,
                max_depth=15,
                learning_rate=0.001,
                random_state=42,
                verbose=-1
            )
        }
        
        for name, model in models.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            self.models[name] = model
            self.predictions[name] = y_pred
            self.metrics[name] = self.calculate_metrics(y_test, y_pred)
            print(f"{name} Model - R²: {self.metrics[name]['r2']:.4f}")
    
    def build_lstm_model(self, input_shape):
        """Build LSTM neural network"""
        model = models.Sequential([
            layers.LSTM(100, return_sequences=True, input_shape=input_shape),
            layers.Dropout(0.2),
            layers.LSTM(100, return_sequences=True),
            layers.Dropout(0.2),
            layers.LSTM(50, return_sequences=False),
            layers.Dropout(0.2),
            layers.Dense(25, activation='relu'),
            layers.Dense(1)
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        return model
    
    def build_gru_model(self, input_shape):
        """Build GRU neural network"""
        model = models.Sequential([
            layers.GRU(100, return_sequences=True, input_shape=input_shape),
            layers.Dropout(0.2),
            layers.GRU(100, return_sequences=True),
            layers.Dropout(0.2),
            layers.GRU(50, return_sequences=False),
            layers.Dropout(0.2),
            layers.Dense(25, activation='relu'),
            layers.Dense(1)
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        return model
    
    def build_cnn_lstm_model(self, input_shape):
        """Build CNN-LSTM hybrid model"""
        model = models.Sequential([
            layers.Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=input_shape),
            layers.MaxPooling1D(pool_size=2),
            layers.LSTM(100, return_sequences=True),
            layers.Dropout(0.2),
            layers.LSTM(50, return_sequences=False),
            layers.Dropout(0.2),
            layers.Dense(25, activation='relu'),
            layers.Dense(1)
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        return model
    
    def prepare_sequences(self, data, n_steps):
        """Prepare sequences for LSTM/GRU models"""
        X, y = [], []
        for i in range(n_steps, len(data)):
            X.append(data[i-n_steps:i])
            y.append(data[i])
        return np.array(X), np.array(y)
    
    def train_deep_learning_models(self, n_steps=30, epochs=50):
        """Train deep learning models"""
        # Prepare data
        prices = self.df['Price'].values
        prices_scaled = self.scaler_y.fit_transform(prices.reshape(-1, 1)).ravel()
        
        X, y = self.prepare_sequences(prices_scaled, n_steps)
        
        # Split data
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # Reshape for LSTM
        X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
        X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
        
        # Callbacks
        early_stop = EarlyStopping(patience=10, restore_best_weights=True)
        reduce_lr = ReduceLROnPlateau(factor=0.5, patience=5)
        
        # Train LSTM
        print("Training LSTM...")
        lstm_model = self.build_lstm_model((n_steps, 1))
        lstm_model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=32,
            validation_split=0.1,
            callbacks=[early_stop, reduce_lr],
            verbose=0
        )
        
        lstm_pred = lstm_model.predict(X_test, verbose=0)
        lstm_pred = self.scaler_y.inverse_transform(lstm_pred)
        y_test_inv = self.scaler_y.inverse_transform(y_test.reshape(-1, 1))
        
        self.models['LSTM'] = lstm_model
        self.predictions['LSTM'] = lstm_pred.ravel()
        self.metrics['LSTM'] = self.calculate_metrics(y_test_inv.ravel(), lstm_pred.ravel())
        print(f"LSTM Model - R²: {self.metrics['LSTM']['r2']:.4f}")
        
        # Train GRU
        print("Training GRU...")
        gru_model = self.build_gru_model((n_steps, 1))
        gru_model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=32,
            validation_split=0.1,
            callbacks=[early_stop, reduce_lr],
            verbose=0
        )
        
        gru_pred = gru_model.predict(X_test, verbose=0)
        gru_pred = self.scaler_y.inverse_transform(gru_pred)
        
        self.models['GRU'] = gru_model
        self.predictions['GRU'] = gru_pred.ravel()
        self.metrics['GRU'] = self.calculate_metrics(y_test_inv.ravel(), gru_pred.ravel())
        print(f"GRU Model - R²: {self.metrics['GRU']['r2']:.4f}")
        
        # Train CNN-LSTM
        print("Training CNN-LSTM...")
        cnn_lstm_model = self.build_cnn_lstm_model((n_steps, 1))
        cnn_lstm_model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=32,
            validation_split=0.1,
            callbacks=[early_stop, reduce_lr],
            verbose=0
        )
        
        cnn_lstm_pred = cnn_lstm_model.predict(X_test, verbose=0)
        cnn_lstm_pred = self.scaler_y.inverse_transform(cnn_lstm_pred)
        
        self.models['CNN-LSTM'] = cnn_lstm_model
        self.predictions['CNN-LSTM'] = cnn_lstm_pred.ravel()
        self.metrics['CNN-LSTM'] = self.calculate_metrics(y_test_inv.ravel(), cnn_lstm_pred.ravel())
        print(f"CNN-LSTM Model - R²: {self.metrics['CNN-LSTM']['r2']:.4f}")
        
        return X_test, y_test_inv.ravel()
    
    def train_arima_model(self, order=(5,1,2)):
        """Train ARIMA model"""
        # Prepare data
        train_size = int(len(self.df) * 0.8)
        train_data = self.df['Price'][:train_size]
        test_data = self.df['Price'][train_size:]
        
        # Fit ARIMA
        model = ARIMA(train_data, order=order)
        model_fit = model.fit()
        
        # Make predictions
        predictions = model_fit.forecast(steps=len(test_data))
        
        self.models['ARIMA'] = model_fit
        self.predictions['ARIMA'] = predictions
        self.metrics['ARIMA'] = self.calculate_metrics(test_data.values, predictions)
        print(f"ARIMA Model - R²: {self.metrics['ARIMA']['r2']:.4f}")
    
    def train_prophet_model(self):
        """Train Prophet model"""
        # Prepare data for Prophet
        prophet_data = self.df[['Date', 'Price']].rename(columns={'Date': 'ds', 'Price': 'y'})
        
        # Split data
        train_size = int(len(prophet_data) * 0.8)
        train_data = prophet_data[:train_size]
        test_data = prophet_data[train_size:]
        
        # Initialize and fit Prophet
        model = Prophet(
            changepoint_prior_scale=0.05,
            seasonality_mode='multiplicative',
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False
        )
        
        model.fit(train_data)
        
        # Make predictions
        future = model.make_future_dataframe(periods=len(test_data), freq='D')
        forecast = model.predict(future)
        
        predictions = forecast['yhat'][train_size:].values
        
        self.models['Prophet'] = model
        self.predictions['Prophet'] = predictions
        self.metrics['Prophet'] = self.calculate_metrics(test_data['y'].values, predictions)
        print(f"Prophet Model - R²: {self.metrics['Prophet']['r2']:.4f}")
    
    def train_ensemble_model(self, X_train, X_test, y_train, y_test):
        """Train ensemble model combining multiple models"""
        # Get best performing models
        base_models = [
            ('rf', RandomForestRegressor(n_estimators=100, random_state=42)),
            ('gb', GradientBoostingRegressor(n_estimators=100, random_state=42)),
            ('xgb', xgb.XGBRegressor(n_estimators=100, random_state=42))
        ]
        
        ensemble = VotingRegressor(base_models)
        ensemble.fit(X_train, y_train)
        
        y_pred = ensemble.predict(X_test)
        
        self.models['Ensemble'] = ensemble
        self.predictions['Ensemble'] = y_pred
        self.metrics['Ensemble'] = self.calculate_metrics(y_test, y_pred)
        print(f"Ensemble Model - R²: {self.metrics['Ensemble']['r2']:.4f}")
    
    def calculate_metrics(self, y_true, y_pred):
        """Calculate evaluation metrics"""
        return {
            'mse': mean_squared_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred),
            'mape': np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        }
    
    def plot_predictions(self, model_name, y_true, y_pred):
        """Plot predictions vs actual values"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Time series plot
        axes[0, 0].plot(y_true, label='Actual', alpha=0.7)
        axes[0, 0].plot(y_pred, label='Predicted', alpha=0.7)
        axes[0, 0].set_title(f'{model_name} - Time Series Comparison')
        axes[0, 0].set_xlabel('Time')
        axes[0, 0].set_ylabel('Price')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Scatter plot
        axes[0, 1].scatter(y_true, y_pred, alpha=0.5)
        axes[0, 1].plot([y_true.min(), y_true.max()], 
                       [y_true.min(), y_true.max()], 
                       'r--', lw=2)
        axes[0, 1].set_title(f'{model_name} - Actual vs Predicted')
        axes[0, 1].set_xlabel('Actual Price')
        axes[0, 1].set_ylabel('Predicted Price')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Residuals
        residuals = y_true - y_pred
        axes[1, 0].hist(residuals, bins=50, edgecolor='black')
        axes[1, 0].set_title(f'{model_name} - Residuals Distribution')
        axes[1, 0].set_xlabel('Residuals')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Error over time
        axes[1, 1].plot(np.abs(residuals))
        axes[1, 1].set_title(f'{model_name} - Absolute Error Over Time')
        axes[1, 1].set_xlabel('Time')
        axes[1, 1].set_ylabel('Absolute Error')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def compare_models(self):
        """Compare all trained models"""
        metrics_df = pd.DataFrame(self.metrics).T
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # R² Score comparison
        metrics_df['r2'].plot(kind='bar', ax=axes[0, 0], color='skyblue')
        axes[0, 0].set_title('R² Score Comparison')
        axes[0, 0].set_xlabel('Model')
        axes[0, 0].set_ylabel('R² Score')
        axes[0, 0].grid(True, alpha=0.3)
        
        # RMSE comparison
        metrics_df['rmse'].plot(kind='bar', ax=axes[0, 1], color='lightcoral')
        axes[0, 1].set_title('RMSE Comparison')
        axes[0, 1].set_xlabel('Model')
        axes[0, 1].set_ylabel('RMSE')
        axes[0, 1].grid(True, alpha=0.3)
        
        # MAE comparison
        metrics_df['mae'].plot(kind='bar', ax=axes[1, 0], color='lightgreen')
        axes[1, 0].set_title('MAE Comparison')
        axes[1, 0].set_xlabel('Model')
        axes[1, 0].set_ylabel('MAE')
        axes[1, 0].grid(True, alpha=0.3)
        
        # MAPE comparison
        metrics_df['mape'].plot(kind='bar', ax=axes[1, 1], color='gold')
        axes[1, 1].set_title('MAPE Comparison')
        axes[1, 1].set_xlabel('Model')
        axes[1, 1].set_ylabel('MAPE (%)')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return metrics_df
    
    def forecast_future(self, model_name, n_days=30):
        """Generate future predictions"""
        if model_name == 'Prophet':
            model = self.models[model_name]
            future = model.make_future_dataframe(periods=n_days, freq='D')
            forecast = model.predict(future)
            return forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(n_days)
        
        elif model_name in ['LSTM', 'GRU', 'CNN-LSTM']:
            model = self.models[model_name]
            last_sequence = self.df['Price'].values[-30:]
            last_sequence_scaled = self.scaler_y.transform(last_sequence.reshape(-1, 1)).ravel()
            
            predictions = []
            current_sequence = last_sequence_scaled.copy()
            
            for _ in range(n_days):
                current_input = current_sequence.reshape(1, -1, 1)
                next_pred = model.predict(current_input, verbose=0)[0, 0]
                predictions.append(next_pred)
                current_sequence = np.append(current_sequence[1:], next_pred)
            
            predictions = self.scaler_y.inverse_transform(np.array(predictions).reshape(-1, 1)).ravel()
            
            future_dates = pd.date_range(start=self.df['Date'].iloc[-1] + timedelta(days=1), 
                                        periods=n_days, freq='D')
            
            return pd.DataFrame({
                'Date': future_dates,
                'Prediction': predictions
            })
        
        else:
            # For other models, use simple extrapolation
            print(f"Future forecasting not implemented for {model_name}")
            return None

# ========================
# 4. MAIN EXECUTION
# ========================

def main():
    # Load data
    print("Loading data...")
    df = load_and_clean_data('Newcastle Coal Futures Historical Data.csv')
    print(f"Data loaded: {len(df)} rows")
    
    # Create features
    print("\nCreating technical features...")
    df_features = create_technical_features(df)
    print(f"Features created: {len(df_features.columns)} columns")
    
    # Initialize predictor
    predictor = CoalPricePredictor(df_features)
    
    # Prepare data
    print("\nPreparing data for modeling...")
    X_train_scaled, X_test_scaled, y_train, y_test, y_train_scaled, y_test_scaled, X_train, X_test = predictor.prepare_data()
    # Train models
    print("\n" + "="*50)
    print("TRAINING MODELS")
    print("="*50)
    print("\n1. Linear Models:")
    predictor.train_linear_models(X_train_scaled, X_test_scaled, y_train.values, y_test.values)
    print("\n2. Tree-based Models:")
    predictor.train_tree_models(X_train_scaled, X_test_scaled, y_train.values, y_test.values)
    print("\n3. Deep Learning Models:")
    X_test_dl, y_test_dl = predictor.train_deep_learning_models()
    print("\n4. Time Series Models:")
    predictor.train_arima_model()
    predictor.train_prophet_model()
    print("\n5. Ensemble Model:")
    predictor.train_ensemble_model(X_train_scaled, X_test_scaled, y_train.values, y_test.values)
    
    # Compare models
    print("\n" + "="*50)
    print("MODEL COMPARISON")
    print("="*50)
    metrics_df = predictor.compare_models()
    print("\n", metrics_df.round(4))
    
    # Find best model
    best_model = metrics_df['r2'].idxmax()
    print(f"\nBest Model: {best_model} with R² = {metrics_df.loc[best_model, 'r2']:.4f}")
    
    # Generate future predictions
    print("\n" + "="*50)
    print("FUTURE PREDICTIONS")
    print("="*50)

    
    if best_model in ['Prophet', 'LSTM', 'GRU', 'CNN-LSTM']:
        future_predictions = predictor.forecast_future(best_model, n_days=30)
        print(f"\n30-day forecast using {best_model}:")
        print(future_predictions)
        
        # Plot future predictions
        plt.figure(figsize=(15, 6))
        plt.plot(df['Date'][-180:], df['Price'][-180:], label='Historical', alpha=0.7)
        
        if best_model == 'Prophet':
            plt.plot(future_predictions['ds'], future_predictions['yhat'], 
                    label='Forecast', color='red', linestyle='--')
            plt.fill_between(future_predictions['ds'], 
                           future_predictions['yhat_lower'], 
                           future_predictions['yhat_upper'], 
                           alpha=0.3, color='red')
        else:
            plt.plot(future_predictions['Date'], future_predictions['Prediction'], 
                    label='Forecast', color='red', linestyle='--')
        
        plt.title(f'Newcastle Coal Futures - {best_model} Forecast')
        plt.xlabel('Date')
        plt.ylabel('Price ($)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
    
    # Save results
    print("\nSaving results...")
    metrics_df.to_csv('model_metrics.csv')
    print("Results saved to 'model_metrics.csv'")
    
    # Plot all predictions vs actuals for test set
    predictor.plot_all_predictions_vs_actual(y_test)
    return predictor, metrics_df

if __name__ == "__main__":
    predictor, metrics = main()
           