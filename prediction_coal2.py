# Advanced Model Optimization for Newcastle Coal Futures
# Hyperparameter Tuning, Cross-Validation, and Production Deployment

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Optimization libraries
from sklearn.model_selection import (
    TimeSeriesSplit, 
    RandomizedSearchCV, 
    GridSearchCV,
    cross_val_score,
    validation_curve,
    learning_curve
)
from sklearn.preprocessing import RobustScaler, PowerTransformer
from sklearn.feature_selection import (
    SelectKBest, 
    f_regression,
    mutual_info_regression,
    RFE
)
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

# Advanced ML
import optuna
from skopt import BayesSearchCV
from skopt.space import Real, Integer, Categorical
import shap

# Deep Learning optimization
from keras_tuner import RandomSearch, BayesianOptimization, Hyperband
from tensorflow import keras

# ========================
# 1. ADVANCED FEATURE ENGINEERING
# ========================

class AdvancedFeatureEngineer:
    """Advanced feature engineering with automatic feature generation"""
    
    def __init__(self):
        self.feature_importance = {}
        self.selected_features = []
        
    def create_interaction_features(self, df, top_n=10):
        """Create interaction features between top features"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Calculate correlation with target
        correlations = df[numeric_cols].corrwith(df['Price']).abs().sort_values(ascending=False)
        top_features = correlations.head(top_n).index.tolist()
        
        # Create polynomial features
        from sklearn.preprocessing import PolynomialFeatures
        poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=True)
        
        interaction_features = poly.fit_transform(df[top_features])
        feature_names = poly.get_feature_names_out(top_features)
        
        # Add to dataframe
        interaction_df = pd.DataFrame(interaction_features, columns=feature_names, index=df.index)
        df = pd.concat([df, interaction_df], axis=1)
        
        return df
    
    def create_fourier_features(self, df, n_components=10):
        """Create Fourier features for capturing seasonality"""
        dates = pd.to_datetime(df['Date'])
        day_of_year = dates.dt.dayofyear
        
        for i in range(1, n_components + 1):
            df[f'fourier_sin_{i}'] = np.sin(2 * np.pi * i * day_of_year / 365.25)
            df[f'fourier_cos_{i}'] = np.cos(2 * np.pi * i * day_of_year / 365.25)
        
        return df
    
    def create_wavelet_features(self, df, column='Price'):
        """Create wavelet decomposition features"""
        import pywt  # PyWavelets
        # Perform wavelet decomposition
        coeffs = pywt.wavedec(df[column].values, 'db4', level=4)
        # Reconstruct approximations and details
        for i, coeff in enumerate(coeffs):
            if len(coeff) == len(df):
                df[f'wavelet_level_{i}'] = coeff
            else:
                # Interpolate to match dataframe length
                from scipy import interpolate
                x_old = np.linspace(0, 1, len(coeff))
                x_new = np.linspace(0, 1, len(df))
                f = interpolate.interp1d(x_old, coeff, kind='linear', fill_value='extrapolate')
                df[f'wavelet_level_{i}'] = f(x_new)
        return df
    
    def select_features_multimethod(self, X, y, n_features=50):
        """Select features using multiple methods and ensemble"""
        
        from sklearn.ensemble import RandomForestRegressor
        methods = {
            'f_regression': SelectKBest(f_regression, k=n_features),
            'mutual_info': SelectKBest(mutual_info_regression, k=n_features),
            'rfe': RFE(RandomForestRegressor(n_estimators=50, random_state=42), n_features_to_select=n_features)
        }
        
        selected_features_dict = {}
        
        for name, selector in methods.items():
            selector.fit(X, y)
            selected_features_dict[name] = X.columns[selector.get_support()].tolist()
        
        # Find features selected by multiple methods
        all_features = []
        for features in selected_features_dict.values():
            all_features.extend(features)
        
        from collections import Counter
        feature_counts = Counter(all_features)
        
        # Select features that appear in at least 2 methods
        self.selected_features = [f for f, count in feature_counts.items() if count >= 2]
        
        return self.selected_features

# ========================
# 2. HYPERPARAMETER OPTIMIZATION
# ========================

class HyperparameterOptimizer:
    """Advanced hyperparameter optimization using multiple methods"""
    
    def __init__(self, X_train, X_test, y_train, y_test):
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.best_params = {}
        
    def optimize_xgboost_optuna(self, n_trials=100):
        """Optimize XGBoost using Optuna"""
        import xgboost as xgb
        
        def objective(trial):
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 50, 500),
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'learning_rate': trial.suggest_float('learning_rate', 0.001, 0.3, log=True),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'gamma': trial.suggest_float('gamma', 0, 5),
                'reg_alpha': trial.suggest_float('reg_alpha', 0, 2),
                'reg_lambda': trial.suggest_float('reg_lambda', 0, 2),
                'min_child_weight': trial.suggest_int('min_child_weight', 1, 10)
            }
            
            model = xgb.XGBRegressor(**params, random_state=42, n_jobs=-1)
            
            # Use time series cross-validation
            tscv = TimeSeriesSplit(n_splits=5)
            scores = cross_val_score(model, self.X_train, self.y_train, 
                                   cv=tscv, scoring='neg_mean_squared_error')
            
            return -scores.mean()
        
        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        
        self.best_params['xgboost'] = study.best_params
        
        # Visualize optimization
        fig = optuna.visualization.plot_optimization_history(study)
        fig.show()
        
        return study.best_params
    
    def optimize_lightgbm_bayesian(self):
        """Optimize LightGBM using Bayesian optimization"""
        import lightgbm as lgb
        
        search_spaces = {
            'n_estimators': Integer(50, 500),
            'max_depth': Integer(3, 15),
            'learning_rate': Real(0.001, 0.3, prior='log-uniform'),
            'num_leaves': Integer(20, 300),
            'feature_fraction': Real(0.5, 1.0),
            'bagging_fraction': Real(0.5, 1.0),
            'bagging_freq': Integer(1, 10),
            'min_child_samples': Integer(5, 100),
            'reg_alpha': Real(0, 2),
            'reg_lambda': Real(0, 2)
        }
        
        lgb_model = lgb.LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1)
        
        bayes_cv = BayesSearchCV(
            lgb_model,
            search_spaces,
            n_iter=50,
            cv=TimeSeriesSplit(n_splits=5),
            scoring='neg_mean_squared_error',
            n_jobs=-1,
            random_state=42
        )
        
        bayes_cv.fit(self.X_train, self.y_train)
        
        self.best_params['lightgbm'] = bayes_cv.best_params_
        
        return bayes_cv.best_params_
    
    def optimize_neural_network(self, input_dim):
        """Optimize neural network architecture using Keras Tuner"""
        def build_model(hp):
            model = keras.Sequential()
            # First layer
            model.add(keras.layers.Dense(
                hp.Int('first_layer', 32, 512, step=32),
                activation='relu',
                input_shape=(input_dim,)
            ))
            model.add(keras.layers.Dropout(hp.Float('dropout_1', 0, 0.5, step=0.1)))
            # Hidden layers
            for i in range(hp.Int('n_layers', 2, 6)):
                model.add(keras.layers.Dense(
                    hp.Int(f'layer_{i}', 16, 256, step=16),
                    activation=hp.Choice('activation', ['relu', 'tanh', 'elu'])
                ))
                model.add(keras.layers.Dropout(hp.Float(f'dropout_{i+2}', 0, 0.5, step=0.1)))
            # Output layer
            model.add(keras.layers.Dense(1))
            # Compile model
            model.compile(
                optimizer=keras.optimizers.Adam(hp.Float('learning_rate', 1e-4, 1e-2, sampling='LOG')),
                loss='mse',
                metrics=['mae']
            )
            return model
        tuner = BayesianOptimization(
            build_model,
            objective='val_loss',
            max_trials=50,
            directory='nn_tuning',
            project_name='coal_price_nn'
        )
        early_stop = keras.callbacks.EarlyStopping(patience=10)
        tuner.search(
            self.X_train, self.y_train,
            epochs=50,
            validation_split=0.2,
            callbacks=[early_stop],
            verbose=0
        )
        self.best_params['neural_network'] = tuner.get_best_hyperparameters()[0].values
        return tuner.get_best_models(num_models=1)[0]
    
    def optimize_lstm_network(self, sequence_length, n_features):
        """Optimize LSTM architecture"""
        def build_lstm(hp):
            model = keras.Sequential()
            # First LSTM layer
            model.add(keras.layers.LSTM(
                hp.Int('lstm_1', 32, 256, step=32),
                return_sequences=True,
                input_shape=(sequence_length, n_features)
            ))
            model.add(keras.layers.Dropout(hp.Float('dropout_1', 0, 0.5, step=0.1)))
            # Additional LSTM layers
            for i in range(hp.Int('n_lstm_layers', 1, 3)):
                return_seq = i < hp.Int('n_lstm_layers', 1, 3) - 1
                model.add(keras.layers.LSTM(
                    hp.Int(f'lstm_{i+2}', 16, 128, step=16),
                    return_sequences=return_seq
                ))
                model.add(keras.layers.Dropout(hp.Float(f'dropout_{i+2}', 0, 0.5, step=0.1)))
            # Dense layers
            for i in range(hp.Int('n_dense_layers', 1, 3)):
                model.add(keras.layers.Dense(
                    hp.Int(f'dense_{i}', 16, 128, step=16),
                    activation='relu'
                ))
            model.add(keras.layers.Dense(1))
            # Optimizer selection
            optimizer_choice = hp.Choice('optimizer', ['adam', 'sgd', 'rmsprop'])
            if optimizer_choice == 'adam':
                optimizer = keras.optimizers.Adam(hp.Float('learning_rate', 1e-4, 1e-2, sampling='LOG'))
            elif optimizer_choice == 'sgd':
                optimizer = keras.optimizers.SGD(hp.Float('learning_rate', 1e-4, 1e-2, sampling='LOG'))
            else:
                optimizer = keras.optimizers.RMSprop(hp.Float('learning_rate', 1e-4, 1e-2, sampling='LOG'))
            model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
            return model
        tuner = Hyperband(
            build_lstm,
            objective='val_loss',
            max_epochs=50,
            factor=3,
            directory='lstm_tuning',
            project_name='coal_lstm'
        )
        # Reshape data for LSTM
        X_train_lstm = self.X_train.reshape((self.X_train.shape[0], sequence_length, n_features))
        X_test_lstm = self.X_test.reshape((self.X_test.shape[0], sequence_length, n_features))
        tuner.search(
            X_train_lstm, self.y_train,
            validation_split=0.2,
            epochs=50,
            callbacks=[keras.callbacks.EarlyStopping(patience=10)]
        )
        self.best_params['lstm'] = tuner.get_best_hyperparameters()[0].values
        return tuner.get_best_models(num_models=1)[0]

# ========================
# 3. MODEL INTERPRETABILITY
# ========================

class ModelInterpreter:
    """Interpret and explain model predictions"""
    
    def __init__(self, model, X_train, X_test, feature_names):
        self.model = model
        self.X_train = X_train
        self.X_test = X_test
        self.feature_names = feature_names
        
    def calculate_shap_values(self):
        """Calculate SHAP values for feature importance"""
        
        # Create SHAP explainer
        if hasattr(self.model, 'predict_proba'):
            explainer = shap.TreeExplainer(self.model)
        else:
            explainer = shap.KernelExplainer(self.model.predict, self.X_train[:100])
        
        # Calculate SHAP values
        shap_values = explainer.shap_values(self.X_test[:100])
        
        # Plot summary
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values, self.X_test[:100], 
                         feature_names=self.feature_names, show=False)
        plt.title('SHAP Feature Importance')
        plt.tight_layout()
        plt.show()
        
        # Plot waterfall for first prediction
        shap.waterfall_plot(shap.Explanation(values=shap_values[0], 
                                            base_values=explainer.expected_value,
                                            data=self.X_test[0],
                                            feature_names=self.feature_names))
        
        return shap_values
    
    def plot_partial_dependence(self, features, n_jobs=-1):
        """Plot partial dependence for selected features"""
        from sklearn.inspection import PartialDependenceDisplay
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.ravel()
        
        PartialDependenceDisplay.from_estimator(
            self.model, self.X_test, features[:6],
            feature_names=self.feature_names,
            n_jobs=n_jobs, grid_resolution=50,
            ax=axes
        )
        
        plt.suptitle('Partial Dependence Plots')
        plt.tight_layout()
        plt.show()
    
    def analyze_prediction_confidence(self, n_bootstrap=100):
        """Analyze prediction confidence using bootstrap"""
        predictions = []
        
        for _ in range(n_bootstrap):
            # Sample with replacement
            indices = np.random.choice(len(self.X_train), len(self.X_train), replace=True)
            X_bootstrap = self.X_train[indices]
            y_bootstrap = self.y_train[indices]
            
            # Train model on bootstrap sample
            import sklearn
            model_copy = sklearn.base.clone(self.model)
            model_copy.fit(X_bootstrap, y_bootstrap)
            
            # Make predictions
            pred = model_copy.predict(self.X_test)
            predictions.append(pred)
        
        predictions = np.array(predictions)
        
        # Calculate confidence intervals
        mean_pred = np.mean(predictions, axis=0)
        std_pred = np.std(predictions, axis=0)
        lower_bound = np.percentile(predictions, 2.5, axis=0)
        upper_bound = np.percentile(predictions, 97.5, axis=0)
        
        # Plot
        plt.figure(figsize=(15, 6))
        plt.plot(mean_pred, label='Mean Prediction', color='blue')
        plt.fill_between(range(len(mean_pred)), lower_bound, upper_bound, 
                        alpha=0.3, color='blue', label='95% CI')
        plt.plot(self.y_test, label='Actual', alpha=0.7, color='red')
        plt.xlabel('Sample')
        plt.ylabel('Price')
        plt.title('Prediction Confidence Intervals')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
        
        return mean_pred, lower_bound, upper_bound

# ========================
# 4. PRODUCTION MODEL PIPELINE
# ========================

class ProductionPipeline:
    """Production-ready model pipeline with monitoring"""
    
    def __init__(self):
        self.pipeline = None
        self.model_version = None
        self.performance_history = []
        
    def create_pipeline(self, model, scaler='robust', n_features=50):
        """Create full preprocessing and model pipeline"""
        
        # Choose scaler
        from sklearn.preprocessing import StandardScaler
        if scaler == 'robust':
            scaler_obj = RobustScaler()
        elif scaler == 'power':
            scaler_obj = PowerTransformer()
        else:
            scaler_obj = StandardScaler()
        
        # Create pipeline
        self.pipeline = Pipeline([
            ('scaler', scaler_obj),
            ('feature_selection', SelectKBest(f_regression, k=n_features)),
            ('model', model)
        ])
        
        return self.pipeline
    
    def train_with_validation(self, X, y, validation_size=0.2):
        """Train model with validation monitoring"""
        
        # Split data
        split_idx = int(len(X) * (1 - validation_size))
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        # Train pipeline
        self.pipeline.fit(X_train, y_train)
        
        # Validate
        train_score = self.pipeline.score(X_train, y_train)
        val_score = self.pipeline.score(X_val, y_val)
        
        print(f"Training R²: {train_score:.4f}")
        print(f"Validation R²: {val_score:.4f}")
        
        # Check for overfitting
        if train_score - val_score > 0.1:
            print("⚠️ Warning: Possible overfitting detected!")
        
        return train_score, val_score
    
    def save_model(self, filepath='coal_price_model.pkl'):
        """Save model to disk"""
        
        model_data = {
            'pipeline': self.pipeline,
            'version': self.model_version,
            'timestamp': datetime.now().isoformat(),
            'performance_history': self.performance_history
        }
        
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='coal_price_model.pkl'):
        """Load model from disk"""
        
        model_data = joblib.load(filepath)
        self.pipeline = model_data['pipeline']
        self.model_version = model_data['version']
        self.performance_history = model_data['performance_history']
        
        print(f"Model loaded from {filepath}")
        print(f"Version: {self.model_version}")
        
        return self.pipeline
    
    def monitor_performance(self, X_new, y_new):
        """Monitor model performance on new data"""
        
        predictions = self.pipeline.predict(X_new)
        
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        metrics = {
            'timestamp': datetime.now().isoformat(),
            'mse': mean_squared_error(y_new, predictions),
            'mae': mean_absolute_error(y_new, predictions),
            'r2': r2_score(y_new, predictions),
            'n_samples': len(y_new)
        }
        
        self.performance_history.append(metrics)
        
        # Check for performance degradation
        if len(self.performance_history) > 1:
            prev_r2 = self.performance_history[-2]['r2']
            curr_r2 = metrics['r2']
            
            if curr_r2 < prev_r2 * 0.9:  # 10% degradation
                print("⚠️ Warning: Model performance degradation detected!")
                print(f"Previous R²: {prev_r2:.4f}, Current R²: {curr_r2:.4f}")
        
        return metrics
    
    def predict_with_confidence(self, X, confidence_level=0.95):
        """Make predictions with confidence intervals"""
        
        # Make point predictions
        predictions = self.pipeline.predict(X)
        
        # Estimate prediction intervals (simplified)
        # In production, use proper prediction intervals based on model type
        residuals = self.performance_history[-1]['mse'] ** 0.5 if self.performance_history else 10
        
        z_score = 1.96 if confidence_level == 0.95 else 2.576
        margin = z_score * residuals
        
        lower_bound = predictions - margin
        upper_bound = predictions + margin
        
        return predictions, lower_bound, upper_bound

# ========================
# 5. AUTOMATED TRADING SIGNALS
# ========================

class TradingSignalGenerator:
    """Generate trading signals based on predictions"""
    
    def __init__(self, model, threshold_buy=0.02, threshold_sell=-0.02):
        self.model = model
        self.threshold_buy = threshold_buy
        self.threshold_sell = threshold_sell
        self.signals = []
        
    def generate_signals(self, current_price, predicted_prices):
        """Generate buy/sell/hold signals"""
        
        signals = []
        
        for i, pred_price in enumerate(predicted_prices):
            returns = (pred_price - current_price) / current_price
            
            if returns > self.threshold_buy:
                signal = 'BUY'
                confidence = min(returns / self.threshold_buy, 2.0) / 2.0
            elif returns < self.threshold_sell:
                signal = 'SELL'
                confidence = min(abs(returns) / abs(self.threshold_sell), 2.0) / 2.0
            else:
                signal = 'HOLD'
                confidence = 1 - abs(returns) / max(self.threshold_buy, abs(self.threshold_sell))
            
            signals.append({
                'day': i + 1,
                'predicted_price': pred_price,
                'expected_return': returns,
                'signal': signal,
                'confidence': confidence,
                'timestamp': datetime.now() + timedelta(days=i+1)
            })
        
        self.signals = signals
        return signals
    
    def backtest_strategy(self, historical_prices, predictions, initial_capital=10000):
        """Backtest trading strategy"""
        
        capital = initial_capital
        position = 0
        trades = []
        
        for i in range(len(predictions)):
            current_price = historical_prices[i]
            pred_return = (predictions[i] - current_price) / current_price
            
            if pred_return > self.threshold_buy and position == 0:
                # Buy signal
                position = capital / current_price
                capital = 0
                trades.append({
                    'type': 'BUY',
                    'price': current_price,
                    'quantity': position,
                    'date': i
                })
                
            elif pred_return < self.threshold_sell and position > 0:
                # Sell signal
                capital = position * current_price
                position = 0
                trades.append({
                    'type': 'SELL',
                    'price': current_price,
                    'capital': capital,
                    'date': i
                })
        
        # Final value
        final_value = capital + (position * historical_prices[-1])
        total_return = (final_value - initial_capital) / initial_capital
        
        # Calculate Sharpe ratio
        if len(trades) > 1:
            returns = []
            for i in range(1, len(trades)):
                if trades[i]['type'] == 'SELL' and trades[i-1]['type'] == 'BUY':
                    ret = (trades[i]['capital'] - trades[i-1]['quantity'] * trades[i-1]['price']) / (trades[i-1]['quantity'] * trades[i-1]['price'])
                    returns.append(ret)
            
            if returns:
                sharpe = np.mean(returns) / (np.std(returns) + 1e-10) * np.sqrt(252)
            else:
                sharpe = 0
        else:
            sharpe = 0
        
        return {
            'initial_capital': initial_capital,
            'final_value': final_value,
            'total_return': total_return,
            'n_trades': len(trades),
            'sharpe_ratio': sharpe,
            'trades': trades
        }

# ========================
# 6. MAIN OPTIMIZATION PIPELINE
# ========================

def run_optimization_pipeline(df):
    """Run complete optimization pipeline"""
    
    print("="*60)
    print("ADVANCED MODEL OPTIMIZATION PIPELINE")
    print("="*60)
    
    # 1. Advanced Feature Engineering
    print("\n1. Advanced Feature Engineering...")
    feature_engineer = AdvancedFeatureEngineer()
    
    df = feature_engineer.create_interaction_features(df)
    df = feature_engineer.create_fourier_features(df)
    df = feature_engineer.create_wavelet_features(df)
    
    print(f"Total features created: {len(df.columns)}")
    
    # 2. Feature Selection
    print("\n2. Feature Selection...")
    X = df.select_dtypes(include=[np.number]).drop(['Price'], axis=1)
    y = df['Price']
    
    selected_features = feature_engineer.select_features_multimethod(X, y, n_features=50)
    print(f"Selected {len(selected_features)} features")
    
    # 3. Prepare data
    X_selected = X[selected_features]
    split_idx = int(len(X_selected) * 0.8)
    X_train = X_selected[:split_idx].values
    X_test = X_selected[split_idx:].values
    y_train = y[:split_idx].values
    y_test = y[split_idx:].values
    
    # 4. Hyperparameter Optimization
    print("\n3. Hyperparameter Optimization...")
    optimizer = HyperparameterOptimizer(X_train, X_test, y_train, y_test)
    
    # Optimize XGBoost
    print("Optimizing XGBoost...")
    xgb_params = optimizer.optimize_xgboost_optuna(n_trials=50)
    print(f"Best XGBoost params: {xgb_params}")
    
    # Optimize LightGBM
    print("\nOptimizing LightGBM...")
    lgb_params = optimizer.optimize_lightgbm_bayesian()
    print(f"Best LightGBM params: {lgb_params}")
    
    # 5. Train optimized model
    print("\n4. Training Optimized Model...")
    import xgboost as xgb
    best_model = xgb.XGBRegressor(**xgb_params, random_state=42)
    best_model.fit(X_train, y_train)
    
    # 6. Model Interpretation
    print("\n5. Model Interpretation...")
    interpreter = ModelInterpreter(best_model, X_train, X_test, selected_features)
    
    # SHAP values
    shap_values = interpreter.calculate_shap_values()
    
    # Partial dependence
    top_features_idx = [0, 1, 2, 3, 4, 5]  # Top 6 features
    interpreter.plot_partial_dependence(top_features_idx)
    
    # 7. Production Pipeline
    print("\n6. Creating Production Pipeline...")
    production = ProductionPipeline()
    production.model_version = "1.0.0"
    
    pipeline = production.create_pipeline(best_model, scaler='robust', n_features=50)
    train_score, val_score = production.train_with_validation(X_selected.values, y.values)
    
    # Save model
    production.save_model('optimized_coal_model.pkl')
    
    # 8. Trading Signals
    print("\n7. Generating Trading Signals...")
    signal_gen = TradingSignalGenerator(best_model)
    
    # Make predictions for next 7 days
    last_features = X_test[-1].reshape(1, -1)
    predicted_prices = []
    for _ in range(7):
        pred = best_model.predict(last_features)[0]
        predicted_prices.append(pred)
        # Simple feature update (in practice, update all features)
        last_features = last_features  # Simplified
    
    current_price = y_test[-1]
    signals = signal_gen.generate_signals(current_price, predicted_prices)
    
    print("\nTrading Signals for Next 7 Days:")
    for signal in signals:
        print(f"Day {signal['day']}: {signal['signal']} "
              f"(Confidence: {signal['confidence']:.2%}, "
              f"Expected Return: {signal['expected_return']:.2%})")
    
    # 9. Backtest
    print("\n8. Backtesting Strategy...")
    predictions = best_model.predict(X_test)
    backtest_results = signal_gen.backtest_strategy(y_test, predictions)
    
    print(f"\nBacktest Results:")
    print(f"Initial Capital: ${backtest_results['initial_capital']:,.2f}")
    print(f"Final Value: ${backtest_results['final_value']:,.2f}")
    print(f"Total Return: {backtest_results['total_return']:.2%}")
    print(f"Number of Trades: {backtest_results['n_trades']}")
    print(f"Sharpe Ratio: {backtest_results['sharpe_ratio']:.2f}")
    
    return production, signal_gen, optimizer

# ========================
# 7. REAL-TIME PREDICTION API
# ========================

class PredictionAPI:
    """API for real-time predictions"""
    
    def __init__(self, model_path='optimized_coal_model.pkl'):
        self.model = joblib.load(model_path)
        self.predictions_cache = {}
        
    def predict_single(self, features):
        """Make single prediction"""
        
        features_array = np.array(features).reshape(1, -1)
        prediction = self.model.predict(features_array)[0]
        
        return {
            'prediction': float(prediction),
            'timestamp': datetime.now().isoformat()
        }
    
    def predict_batch(self, features_batch):
        """Make batch predictions"""
        
        predictions = self.model.predict(features_batch)
        
        return {
            'predictions': predictions.tolist(),
            'n_predictions': len(predictions),
            'timestamp': datetime.now().isoformat()
        }
    
    def predict_future(self, n_days=30, features=None):
        """Predict future prices"""
        
        if features is None:
            # Use last known features (simplified)
            features = np.random.randn(1, 50)  # Placeholder
        
        predictions = []
        current_features = features
        
        for i in range(n_days):
            pred = self.model.predict(current_features)[0]
            predictions.append({
                'day': i + 1,
                'date': (datetime.now() + timedelta(days=i+1)).strftime('%Y-%m-%d'),
                'predicted_price': float(pred)
            })
            
            # Update features (simplified)
            current_features = current_features  # In practice, update based on prediction
        
        return {
            'predictions': predictions,
            'n_days': n_days,
            'model_version': self.model.get('version', 'unknown'),
            'timestamp': datetime.now().isoformat()
        }

# Example usage
if __name__ == "__main__":
    # Load your data
    print("Loading and optimizing model...")
    
    # This would be your actual data loading
    df = pd.read_csv('Newcastle Coal Futures Historical Data.csv')
    # df = create_technical_features(df)  # From previous implementation
    
    # Run optimization pipeline
    production, signals, optimizer = run_optimization_pipeline(df)
    
    print("\nOptimization complete!")
    print("Model saved as 'optimized_coal_model.pkl'")
    print("\nYou can now use PredictionAPI for real-time predictions:")
    print("api = PredictionAPI('optimized_coal_model.pkl')")
    print("prediction = api.predict_future(n_days=30)")