# Newcastle Coal Futures - Comprehensive Analysis & Risk Management System
# Advanced Analytics, Portfolio Optimization, and Real-time Monitoring

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.optimize import minimize
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st
from datetime import datetime, timedelta
import yfinance as yf
import warnings
warnings.filterwarnings('ignore')

# Risk Management
from scipy.stats import norm, t
import arch
from arch import arch_model

# Portfolio Optimization

from pypfopt import EfficientFrontier, risk_models, expected_returns
from pypfopt.discrete_allocation import DiscreteAllocation, get_latest_prices

# Add missing sklearn.metrics imports
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ========================
# 1. COMPREHENSIVE MODEL EVALUATION
# ========================

class ModelEvaluator:
    """Comprehensive model evaluation and comparison"""
    
    def __init__(self, models_dict, X_test, y_test):
        self.models = models_dict
        self.X_test = X_test
        self.y_test = y_test
        self.evaluation_results = {}
        
    def evaluate_all_models(self):
        """Evaluate all models with comprehensive metrics"""
        
        results = {}
        
        for name, model in self.models.items():
            print(f"Evaluating {name}...")
            
            # Make predictions
            y_pred = model.predict(self.X_test)
            
            # Calculate metrics
            metrics = self.calculate_comprehensive_metrics(self.y_test, y_pred)
            
            # Store results
            results[name] = metrics
            
        self.evaluation_results = pd.DataFrame(results).T
        return self.evaluation_results
    
    def calculate_comprehensive_metrics(self, y_true, y_pred):
        """Calculate comprehensive evaluation metrics"""
        
        # Basic metrics
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        # Advanced metrics
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        smape = 100 * np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_pred) + np.abs(y_true)))
        
        # Directional accuracy
        direction_actual = np.diff(y_true) > 0
        direction_pred = np.diff(y_pred) > 0
        directional_accuracy = np.mean(direction_actual == direction_pred)
        
        # Theil's U statistic
        n = len(y_true)
        numerator = np.sqrt(np.mean((y_pred - y_true)**2))
        denominator = np.sqrt(np.mean(y_pred**2)) + np.sqrt(np.mean(y_true**2))
        theil_u = numerator / denominator
        
        # Maximum error
        max_error = np.max(np.abs(y_true - y_pred))
        
        # Percentile errors
        errors = y_true - y_pred
        percentile_5 = np.percentile(np.abs(errors), 5)
        percentile_95 = np.percentile(np.abs(errors), 95)
        
        return {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2,
            'MAPE': mape,
            'SMAPE': smape,
            'Directional_Accuracy': directional_accuracy,
            'Theil_U': theil_u,
            'Max_Error': max_error,
            'Error_5th_Percentile': percentile_5,
            'Error_95th_Percentile': percentile_95
        }
    
    def plot_model_comparison(self):
        """Create comprehensive model comparison visualizations"""
        
        fig = make_subplots(
            rows=2, cols=3,
            subplot_titles=('R² Score', 'RMSE', 'Directional Accuracy', 
                          'MAPE', 'Theil U', 'Error Distribution'),
            specs=[[{'type': 'bar'}, {'type': 'bar'}, {'type': 'bar'}],
                   [{'type': 'bar'}, {'type': 'bar'}, {'type': 'box'}]]
        )
        
        # R² Score
        fig.add_trace(
            go.Bar(x=self.evaluation_results.index, y=self.evaluation_results['R2'],
                  marker_color='lightblue', name='R²'),
            row=1, col=1
        )
        
        # RMSE
        fig.add_trace(
            go.Bar(x=self.evaluation_results.index, y=self.evaluation_results['RMSE'],
                  marker_color='lightcoral', name='RMSE'),
            row=1, col=2
        )
        
        # Directional Accuracy
        fig.add_trace(
            go.Bar(x=self.evaluation_results.index, y=self.evaluation_results['Directional_Accuracy'],
                  marker_color='lightgreen', name='Dir. Accuracy'),
            row=1, col=3
        )
        
        # MAPE
        fig.add_trace(
            go.Bar(x=self.evaluation_results.index, y=self.evaluation_results['MAPE'],
                  marker_color='lightyellow', name='MAPE'),
            row=2, col=1
        )
        
        # Theil U
        fig.add_trace(
            go.Bar(x=self.evaluation_results.index, y=self.evaluation_results['Theil_U'],
                  marker_color='lightpink', name='Theil U'),
            row=2, col=2
        )
        
        # Error Distribution (Box plot for best model)
        best_model = self.evaluation_results['R2'].idxmax()
        y_pred = self.models[best_model].predict(self.X_test)
        errors = self.y_test - y_pred
        
        fig.add_trace(
            go.Box(y=errors, name=f'{best_model} Errors'),
            row=2, col=3
        )
        
        fig.update_layout(height=800, showlegend=False, 
                         title_text="Comprehensive Model Comparison")
        fig.show()
        
        return fig
    
    def statistical_model_comparison(self):
        """Perform statistical tests for model comparison"""
        
        results = {}
        model_predictions = {}
        
        # Get predictions for all models
        for name, model in self.models.items():
            model_predictions[name] = model.predict(self.X_test)
        
        # Diebold-Mariano test for predictive accuracy
        from statsmodels.stats.diagnostic import acorr_ljungbox
        
        for model1 in model_predictions:
            for model2 in model_predictions:
                if model1 < model2:  # Avoid duplicates
                    errors1 = self.y_test - model_predictions[model1]
                    errors2 = self.y_test - model_predictions[model2]
                    
                    # Diebold-Mariano test
                    d = errors1**2 - errors2**2
                    mean_d = np.mean(d)
                    std_d = np.std(d)
                    dm_stat = mean_d / (std_d / np.sqrt(len(d)))
                    p_value = 2 * (1 - norm.cdf(abs(dm_stat)))
                    
                    results[f'{model1}_vs_{model2}'] = {
                        'DM_statistic': dm_stat,
                        'p_value': p_value,
                        'better_model': model1 if dm_stat < 0 else model2
                    }
        
        return pd.DataFrame(results).T

# ========================
# 2. RISK ANALYSIS
# ========================

class RiskAnalyzer:
    """Comprehensive risk analysis for coal price predictions"""
    
    def __init__(self, prices, predictions):
        self.prices = prices
        self.predictions = predictions
        self.returns = np.diff(prices) / prices[:-1]
        
    def calculate_var_cvar(self, confidence_level=0.95):
        """Calculate Value at Risk and Conditional Value at Risk"""
        
        # Historical VaR
        var_historical = np.percentile(self.returns, (1 - confidence_level) * 100)
        
        # Parametric VaR (assuming normal distribution)
        mean_return = np.mean(self.returns)
        std_return = np.std(self.returns)
        var_parametric = norm.ppf(1 - confidence_level, mean_return, std_return)
        
        # CVaR (Expected Shortfall)
        cvar = np.mean(self.returns[self.returns <= var_historical])
        
        # Monte Carlo VaR
        n_simulations = 10000
        simulated_returns = np.random.normal(mean_return, std_return, n_simulations)
        var_monte_carlo = np.percentile(simulated_returns, (1 - confidence_level) * 100)
        
        return {
            'VaR_Historical': var_historical,
            'VaR_Parametric': var_parametric,
            'VaR_MonteCarlo': var_monte_carlo,
            'CVaR': cvar,
            'Confidence_Level': confidence_level
        }
    
    def garch_volatility_forecast(self, horizon=30):
        """Forecast volatility using GARCH model"""
        
        # Fit GARCH(1,1) model
        model = arch_model(self.returns * 100, vol='Garch', p=1, q=1)
        model_fitted = model.fit(disp='off')
        
        # Forecast volatility
        forecast = model_fitted.forecast(horizon=horizon)
        volatility_forecast = np.sqrt(forecast.variance.values[-1])
        
        # Plot results
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        # Historical volatility
        axes[0].plot(self.returns * 100, alpha=0.5)
        axes[0].set_title('Historical Returns')
        axes[0].set_ylabel('Returns (%)')
        axes[0].grid(True, alpha=0.3)
        
        # Forecasted volatility
        axes[1].plot(volatility_forecast, color='red', linewidth=2)
        axes[1].fill_between(range(horizon), 
                            volatility_forecast - 2*np.std(volatility_forecast),
                            volatility_forecast + 2*np.std(volatility_forecast),
                            alpha=0.3, color='red')
        axes[1].set_title('GARCH Volatility Forecast')
        axes[1].set_xlabel('Days Ahead')
        axes[1].set_ylabel('Volatility (%)')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return volatility_forecast
    
    def stress_testing(self, scenarios):
        """Perform stress testing with different scenarios"""
        
        results = {}
        
        for scenario_name, scenario_params in scenarios.items():
            # Apply stress scenario
            stressed_prices = self.prices.copy()
            
            if 'shock' in scenario_params:
                # Immediate shock
                stressed_prices = stressed_prices * (1 + scenario_params['shock'])
            
            if 'trend' in scenario_params:
                # Gradual trend
                trend = np.linspace(0, scenario_params['trend'], len(stressed_prices))
                stressed_prices = stressed_prices * (1 + trend)
            
            if 'volatility' in scenario_params:
                # Increased volatility
                noise = np.random.normal(0, scenario_params['volatility'], len(stressed_prices))
                stressed_prices = stressed_prices * (1 + noise)
            
            # Calculate impact
            impact = (stressed_prices[-1] - self.prices[-1]) / self.prices[-1]
            max_drawdown = np.min(stressed_prices / np.maximum.accumulate(stressed_prices)) - 1
            
            results[scenario_name] = {
                'Final_Impact': impact,
                'Max_Drawdown': max_drawdown,
                'Stressed_Final_Price': stressed_prices[-1],
                'Original_Final_Price': self.prices[-1]
            }
        
        return pd.DataFrame(results).T
    
    def tail_risk_analysis(self):
        """Analyze tail risks using extreme value theory"""
        
        # Fit Generalized Pareto Distribution to tail
        threshold = np.percentile(np.abs(self.returns), 95)
        tail_returns = self.returns[np.abs(self.returns) > threshold]
        
        # Estimate tail index (simplified)
        tail_index = 1 / np.mean(np.log(np.abs(tail_returns) / threshold))
        
        # Calculate tail risk metrics
        expected_tail_loss = np.mean(tail_returns[tail_returns < 0])
        tail_probability = len(tail_returns) / len(self.returns)
        
        # Plot tail distribution
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Q-Q plot
        stats.probplot(self.returns, dist="norm", plot=axes[0])
        axes[0].set_title('Q-Q Plot - Testing for Fat Tails')
        axes[0].grid(True, alpha=0.3)
        
        # Tail distribution
        axes[1].hist(self.returns, bins=50, alpha=0.7, density=True, label='Empirical')
        x = np.linspace(self.returns.min(), self.returns.max(), 100)
        axes[1].plot(x, norm.pdf(x, np.mean(self.returns), np.std(self.returns)), 
                    'r-', label='Normal', linewidth=2)
        axes[1].set_title('Return Distribution with Fat Tails')
        axes[1].set_xlabel('Returns')
        axes[1].set_ylabel('Density')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return {
            'Tail_Index': tail_index,
            'Expected_Tail_Loss': expected_tail_loss,
            'Tail_Probability': tail_probability,
            'Threshold': threshold
        }

# ========================
# 3. PORTFOLIO OPTIMIZATION
# ========================

class PortfolioOptimizer:
    """Optimize portfolio with coal futures and other assets"""
    
    def __init__(self, coal_prices, other_assets=None):
        self.coal_prices = coal_prices
        self.other_assets = other_assets if other_assets else self.fetch_comparison_assets()
        
    def fetch_comparison_assets(self):
        """Fetch comparison assets data"""
        
        # Define tickers for energy and commodity assets
        tickers = ['CL=F', 'NG=F', 'GC=F', 'SI=F', 'HG=F']  # Oil, Natural Gas, Gold, Silver, Copper
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=1000)
        
        data = {}
        for ticker in tickers:
            try:
                df = yf.download(ticker, start=start_date, end=end_date, progress=False)
                data[ticker] = df['Close']
            except:
                print(f"Could not fetch {ticker}")
        
        return pd.DataFrame(data)
    
    def optimize_portfolio(self, risk_free_rate=0.02):
        """Optimize portfolio using Modern Portfolio Theory"""
        
        # Combine coal prices with other assets
        all_assets = self.other_assets.copy()
        all_assets['COAL'] = self.coal_prices[-len(all_assets):]
        
        # Calculate returns
        returns = all_assets.pct_change().dropna()
        
        # Calculate expected returns and covariance
        mu = expected_returns.mean_historical_return(all_assets)
        S = risk_models.sample_cov(all_assets)
        
        # Optimize for maximum Sharpe ratio
        ef = EfficientFrontier(mu, S)
        weights = ef.max_sharpe(risk_free_rate=risk_free_rate)
        cleaned_weights = ef.clean_weights()
        
        # Get performance
        performance = ef.portfolio_performance(verbose=False)
        
        # Plot efficient frontier
        self.plot_efficient_frontier(mu, S, cleaned_weights)
        
        return {
            'weights': cleaned_weights,
            'expected_return': performance[0],
            'volatility': performance[1],
            'sharpe_ratio': performance[2]
        }
    
    def plot_efficient_frontier(self, mu, S, optimal_weights):
        """Plot the efficient frontier"""
        
        # Generate random portfolios
        n_portfolios = 10000
        n_assets = len(mu)
        
        weights = np.random.random((n_portfolios, n_assets))
        weights /= weights.sum(axis=1, keepdims=True)
        
        portfolio_returns = []
        portfolio_volatilities = []
        
        for w in weights:
            portfolio_returns.append(np.dot(w, mu))
            portfolio_volatilities.append(np.sqrt(np.dot(w.T, np.dot(S, w))))
        
        portfolio_returns = np.array(portfolio_returns)
        portfolio_volatilities = np.array(portfolio_volatilities)
        
        # Calculate optimal portfolio metrics
        opt_weights_array = np.array(list(optimal_weights.values()))
        opt_return = np.dot(opt_weights_array, mu)
        opt_volatility = np.sqrt(np.dot(opt_weights_array.T, np.dot(S, opt_weights_array)))
        
        # Create plot
        fig = go.Figure()
        
        # Random portfolios
        fig.add_trace(go.Scatter(
            x=portfolio_volatilities,
            y=portfolio_returns,
            mode='markers',
            marker=dict(
                size=5,
                color=portfolio_returns / portfolio_volatilities,  # Sharpe ratio
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Sharpe Ratio")
            ),
            text='Random Portfolio',
            name='Random Portfolios'
        ))
        
        # Optimal portfolio
        fig.add_trace(go.Scatter(
            x=[opt_volatility],
            y=[opt_return],
            mode='markers',
            marker=dict(size=15, color='red', symbol='star'),
            name='Optimal Portfolio'
        ))
        
        fig.update_layout(
            title='Efficient Frontier with Coal Futures',
            xaxis_title='Volatility (Risk)',
            yaxis_title='Expected Return',
            showlegend=True,
            height=600
        )
        
        fig.show()
        
    def calculate_portfolio_metrics(self, weights, lookback_days=252):
        """Calculate detailed portfolio metrics"""
        
        # Get recent data
        all_assets = self.other_assets.copy()
        all_assets['COAL'] = self.coal_prices[-len(all_assets):]
        
        # Calculate portfolio value
        portfolio_value = (all_assets * list(weights.values())).sum(axis=1)
        
        # Calculate returns
        returns = portfolio_value.pct_change().dropna()
        
        # Metrics
        annual_return = returns.mean() * 252
        annual_volatility = returns.std() * np.sqrt(252)
        sharpe_ratio = annual_return / annual_volatility
        
        # Maximum drawdown
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()
        
        # Calmar ratio
        calmar_ratio = annual_return / abs(max_drawdown)
        
        # Sortino ratio
        downside_returns = returns[returns < 0]
        downside_deviation = np.sqrt(np.mean(downside_returns**2)) * np.sqrt(252)
        sortino_ratio = annual_return / downside_deviation
        
        return {
            'Annual_Return': annual_return,
            'Annual_Volatility': annual_volatility,
            'Sharpe_Ratio': sharpe_ratio,
            'Max_Drawdown': max_drawdown,
            'Calmar_Ratio': calmar_ratio,
            'Sortino_Ratio': sortino_ratio,
            'Skewness': returns.skew(),
            'Kurtosis': returns.kurtosis()
        }

# ========================
# 4. REAL-TIME MONITORING DASHBOARD
# ========================

def create_monitoring_dashboard():
    """Create Streamlit dashboard for real-time monitoring"""
    
    st.set_page_config(page_title="Coal Price Prediction Monitor", layout="wide")
    
    st.title("🔥 Newcastle Coal Futures - AI/ML Prediction & Risk Monitor")
    
    # Sidebar for controls
    st.sidebar.header("Configuration")
    
    model_type = st.sidebar.selectbox(
        "Select Model",
        ["LSTM", "XGBoost", "Ensemble", "Prophet", "ARIMA"]
    )
    
    prediction_horizon = st.sidebar.slider(
        "Prediction Horizon (days)",
        1, 90, 30
    )
    
    confidence_level = st.sidebar.slider(
        "Confidence Level",
        0.80, 0.99, 0.95, 0.01
    )
    
    # Main dashboard
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Current Price", "$101.50", "+0.79%")
    
    with col2:
        st.metric("Predicted Price (1d)", "$102.35", "+0.84%")
    
    with col3:
        st.metric("Model R²", "0.924", "+0.012")
    
    with col4:
        st.metric("Risk Score", "Medium", "↔")
    
    # Tabs for different views
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["📈 Predictions", "⚠️ Risk Analysis", "💼 Portfolio", "📊 Model Performance", "🔔 Alerts"]
    )
    
    with tab1:
        st.header("Price Predictions")
        
        # Prediction chart
        dates = pd.date_range(start=datetime.now(), periods=prediction_horizon, freq='D')
        predictions = np.random.randn(prediction_horizon).cumsum() + 101.5
        upper_bound = predictions + np.random.rand(prediction_horizon) * 5
        lower_bound = predictions - np.random.rand(prediction_horizon) * 5
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=dates, y=predictions, name='Prediction',
                                 line=dict(color='blue', width=2)))
        fig.add_trace(go.Scatter(x=dates, y=upper_bound, name='Upper Bound',
                                 line=dict(color='rgba(0,100,255,0.2)'),
                                 fill=None))
        fig.add_trace(go.Scatter(x=dates, y=lower_bound, name='Lower Bound',
                                 line=dict(color='rgba(0,100,255,0.2)'),
                                 fill='tonexty'))
        
        fig.update_layout(title=f'{model_type} Model Predictions',
                         xaxis_title='Date',
                         yaxis_title='Price ($)',
                         height=500)
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Prediction table
        st.subheader("Detailed Predictions")
        pred_df = pd.DataFrame({
            'Date': dates[:7],
            'Predicted Price': predictions[:7],
            'Lower Bound': lower_bound[:7],
            'Upper Bound': upper_bound[:7],
            'Confidence': ['High', 'High', 'Medium', 'Medium', 'Low', 'Low', 'Low']
        })
        st.dataframe(pred_df)
    
    with tab2:
        st.header("Risk Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Value at Risk (VaR)")
            var_data = {
                'Method': ['Historical', 'Parametric', 'Monte Carlo'],
                'VaR (95%)': [-5.2, -4.8, -5.0],
                'CVaR': [-7.1, -6.5, -6.8]
            }
            st.dataframe(pd.DataFrame(var_data))
            
            # VaR chart
            fig_var = go.Figure()
            returns = np.random.randn(1000) * 2
            fig_var.add_trace(go.Histogram(x=returns, nbinsx=50, name='Returns'))
            fig_var.add_vline(x=np.percentile(returns, 5), 
                            line_dash="dash", line_color="red",
                            annotation_text="VaR (95%)")
            fig_var.update_layout(title='Return Distribution',
                                xaxis_title='Returns (%)',
                                yaxis_title='Frequency')
            st.plotly_chart(fig_var, use_container_width=True)
        
        with col2:
            st.subheader("Stress Testing")
            scenarios = {
                'Scenario': ['Energy Crisis', 'Supply Shock', 'Demand Collapse', 'Black Swan'],
                'Impact (%)': ['+25%', '+40%', '-30%', '-50%'],
                'Probability': ['Medium', 'Low', 'Low', 'Very Low']
            }
            st.dataframe(pd.DataFrame(scenarios))
            
            # Risk heatmap
            risk_matrix = np.random.rand(5, 5)
            fig_heat = go.Figure(data=go.Heatmap(
                z=risk_matrix,
                x=['Very Low', 'Low', 'Medium', 'High', 'Very High'],
                y=['Very Low', 'Low', 'Medium', 'High', 'Very High'],
                colorscale='RdYlGn_r'
            ))
            fig_heat.update_layout(title='Risk Heatmap',
                                 xaxis_title='Probability',
                                 yaxis_title='Impact')
            st.plotly_chart(fig_heat, use_container_width=True)
    
    with tab3:
        st.header("Portfolio Optimization")
        
        # Portfolio weights
        weights = {
            'Coal Futures': 0.35,
            'Natural Gas': 0.20,
            'Oil': 0.15,
            'Gold': 0.20,
            'Bonds': 0.10
        }
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig_pie = go.Figure(data=[go.Pie(labels=list(weights.keys()), 
                                            values=list(weights.values()))])
            fig_pie.update_layout(title='Optimal Portfolio Allocation')
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col2:
            metrics = {
                'Expected Return': '12.5%',
                'Volatility': '18.2%',
                'Sharpe Ratio': '0.69',
                'Max Drawdown': '-15.3%',
                'Calmar Ratio': '0.82'
            }
            for metric, value in metrics.items():
                st.metric(metric, value)
    
    with tab4:
        st.header("Model Performance Monitoring")
        
        # Performance over time
        dates = pd.date_range(end=datetime.now(), periods=30, freq='D')
        performance = pd.DataFrame({
            'Date': dates,
            'R2_Score': np.random.rand(30) * 0.1 + 0.85,
            'RMSE': np.random.rand(30) * 2 + 3,
            'MAE': np.random.rand(30) * 1.5 + 2
        })
        
        fig_perf = make_subplots(rows=3, cols=1,
                                subplot_titles=('R² Score', 'RMSE', 'MAE'))
        
        fig_perf.add_trace(go.Scatter(x=performance['Date'], y=performance['R2_Score'],
                                     name='R²'), row=1, col=1)
        fig_perf.add_trace(go.Scatter(x=performance['Date'], y=performance['RMSE'],
                                     name='RMSE'), row=2, col=1)
        fig_perf.add_trace(go.Scatter(x=performance['Date'], y=performance['MAE'],
                                     name='MAE'), row=3, col=1)
        
        fig_perf.update_layout(height=800, showlegend=False)
        st.plotly_chart(fig_perf, use_container_width=True)
    
    with tab5:
        st.header("Alerts & Notifications")
        
        st.warning("⚠️ Volatility spike detected - 20% above normal levels")
        st.info("ℹ️ Model retrained successfully with latest data")
        st.success("✅ Portfolio rebalancing completed")
        st.error("🚨 Price prediction exceeded confidence bounds")
        
        # Alert configuration
        st.subheader("Configure Alerts")
        
        col1, col2 = st.columns(2)
        with col1:
            st.checkbox("Price movement > 5%")
            st.checkbox("Model accuracy < 80%")
            st.checkbox("VaR breach")
        
        with col2:
            st.checkbox("Volatility spike")
            st.checkbox("Portfolio rebalancing needed")
            st.checkbox("New pattern detected")
    
    # Auto-refresh
    if st.sidebar.checkbox("Auto-refresh (5s)"):
        st.experimental_rerun()

# ========================
# 5. MAIN EXECUTION
# ========================

def main():
    """Main execution function"""
    
    print("="*60)
    print("COMPREHENSIVE ANALYSIS & RISK MANAGEMENT SYSTEM")
    print("="*60)
    
    # Load data (placeholder - use your actual data)
    print("\n1. Loading data...")
    # df = pd.read_csv('Newcastle Coal Futures Historical Data.csv')
    # prices = df['Price'].values
    
    # For demonstration, generate sample data
    prices = np.cumsum(np.random.randn(1000)) + 100
    predictions = prices[-100:] + np.random.randn(100) * 2
    
    # Model Evaluation
    print("\n2. Model Evaluation...")
    # evaluator = ModelEvaluator(models_dict, X_test, y_test)
    # results = evaluator.evaluate_all_models()
    # print(results)
    
    # Risk Analysis
    print("\n3. Risk Analysis...")
    risk_analyzer = RiskAnalyzer(prices, predictions)
    
    var_results = risk_analyzer.calculate_var_cvar()
    print("\nVaR Analysis:")
    for key, value in var_results.items():
        print(f"{key}: {value:.4f}")
    
    # Stress Testing
    scenarios = {
        'Energy Crisis': {'shock': 0.3, 'volatility': 0.05},
        'Supply Disruption': {'shock': 0.5, 'trend': 0.2},
        'Demand Collapse': {'shock': -0.3, 'trend': -0.1}
    }
    
    stress_results = risk_analyzer.stress_testing(scenarios)
    print("\nStress Testing Results:")
    print(stress_results)
    
    # Portfolio Optimization
    print("\n4. Portfolio Optimization...")
    optimizer = PortfolioOptimizer(prices)
    # portfolio = optimizer.optimize_portfolio()
    # print("\nOptimal Portfolio:")
    # print(portfolio)
    
    # Launch Dashboard
    print("\n5. Launching Monitoring Dashboard...")
    print("Run: streamlit run dashboard.py")
    
    return risk_analyzer, optimizer

if __name__ == "__main__":
    # Run main analysis
    risk_analyzer, optimizer = main()
    
    # To launch dashboard, save the dashboard code and run:
    # streamlit run dashboard.py
    
    print("\nAnalysis complete!")
    print("Dashboard available at http://localhost:8501")