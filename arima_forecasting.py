"""
Comprehensive Coal ARIMA Analysis Suite
======================================
Professional-grade time series analysis with full diagnostics and forecasting
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from datetime import datetime, timedelta
from scipy import stats
import itertools

# Statistical modeling
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.stats.stattools import jarque_bera

# Machine learning metrics
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

class ComprehensiveCoalARIMA:
    def __init__(self, csv_file="Newcastle Coal Futures Historical Data.csv"):
        self.csv_file = csv_file
        self.df = None
        self.ts_data = None
        self.train_data = None
        self.test_data = None
        
        # Model results storage
        self.model_results = {}
        self.best_model = None
        self.best_order = None
        self.diagnostics = {}
        self.forecasts = {}
        
        print("COMPREHENSIVE COAL ARIMA ANALYSIS SUITE")
        print("=" * 50)
    
    def load_and_prepare_data(self):
        """Load and prepare the coal price data with comprehensive cleaning"""
        print("\n📊 DATA LOADING AND PREPARATION")
        print("-" * 35)
        
        try:
            # Load data
            self.df = pd.read_csv(self.csv_file)
            print(f"✅ Loaded: {len(self.df)} records")
            
            # Parse dates and clean data
            self.df['Date'] = pd.to_datetime(self.df['Date'], format='%m/%d/%Y')
            self.df['Price'] = pd.to_numeric(self.df['Price'], errors='coerce')
            
            # Remove invalid data
            initial_count = len(self.df)
            self.df = self.df.dropna(subset=['Date', 'Price'])
            
            # Sort by date and remove future dates
            self.df = self.df.sort_values('Date')
            today = pd.Timestamp.now()
            self.df = self.df[self.df['Date'] <= today]
            
            print(f"📅 Date range: {self.df['Date'].min().date()} to {self.df['Date'].max().date()}")
            print(f"🧹 After cleaning: {len(self.df)} records ({len(self.df)} retained)")
            
            # Create time series with proper frequency
            self.ts_data = self.df.set_index('Date')['Price']
            
            # Infer and set frequency
            freq = pd.infer_freq(self.ts_data.index)
            if freq is None:
                # Calculate most common difference and set frequency
                diffs = self.ts_data.index.to_series().diff().dt.days
                most_common_diff = diffs.mode().iloc[0] if len(diffs.mode()) > 0 else 1
                
                if most_common_diff == 1:
                    freq = 'D'  # Daily
                elif most_common_diff == 7:
                    freq = 'W'  # Weekly
                else:
                    freq = 'D'  # Default to daily
            
            # Resample to ensure consistent frequency
            self.ts_data = self.ts_data.asfreq(freq, method='ffill')
            
            print(f"💰 Price range: ${self.ts_data.min():.2f} - ${self.ts_data.max():.2f}")
            print(f"📈 Mean price: ${self.ts_data.mean():.2f}")
            print(f"📊 Volatility (std): ${self.ts_data.std():.2f}")
            print(f"🔄 Frequency: {freq}")
            
            return True
            
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return False
    
    def exploratory_data_analysis(self):
        """Comprehensive exploratory data analysis"""
        print("\n📈 EXPLORATORY DATA ANALYSIS")
        print("-" * 32)
        
        # Basic statistics
        stats_dict = {
            'Count': len(self.ts_data),
            'Mean': self.ts_data.mean(),
            'Median': self.ts_data.median(),
            'Std Dev': self.ts_data.std(),
            'Min': self.ts_data.min(),
            'Max': self.ts_data.max(),
            'Skewness': self.ts_data.skew(),
            'Kurtosis': self.ts_data.kurtosis()
        }
        
        for key, value in stats_dict.items():
            print(f"{key:12}: {value:8.4f}")
        
        # Outlier detection
        Q1 = self.ts_data.quantile(0.25)
        Q3 = self.ts_data.quantile(0.75)
        IQR = Q3 - Q1
        outliers = self.ts_data[(self.ts_data < Q1 - 1.5*IQR) | (self.ts_data > Q3 + 1.5*IQR)]
        
        print(f"\n🔍 Outliers detected: {len(outliers)} ({len(outliers)/len(self.ts_data)*100:.2f}%)")
        
        # Normality test
        jb_stat, jb_pvalue, _, _ = jarque_bera(self.ts_data.dropna())
        print(f"📊 Jarque-Bera test p-value: {jb_pvalue:.6f}")
        print(f"📊 Normal distribution: {'No' if jb_pvalue < 0.05 else 'Yes'}")
        
        # Store results
        self.diagnostics['eda'] = {
            'stats': stats_dict,
            'outliers_count': len(outliers),
            'normality_pvalue': jb_pvalue
        }
        
        return True
    
    def stationarity_analysis(self):
        """Comprehensive stationarity testing"""
        print("\n🔬 STATIONARITY ANALYSIS")
        print("-" * 25)
        
        results = {}
        
        # Test original series
        print("📊 Original Series:")
        adf_orig = adfuller(self.ts_data.dropna(), autolag='AIC')
        
        print(f"  ADF Statistic: {adf_orig[0]:.6f}")
        print(f"  p-value: {adf_orig[1]:.6f}")
        print(f"  Stationary: {'Yes' if adf_orig[1] <= 0.05 else 'No'}")
        
        results['original'] = {
            'adf_stat': adf_orig[0],
            'adf_pvalue': adf_orig[1],
            'is_stationary': adf_orig[1] <= 0.05
        }
        
        # Test first difference
        ts_diff1 = self.ts_data.diff().dropna()
        print("\n📊 First Difference:")
        adf_diff1 = adfuller(ts_diff1, autolag='AIC')
        
        print(f"  ADF Statistic: {adf_diff1[0]:.6f}")
        print(f"  p-value: {adf_diff1[1]:.6f}")
        print(f"  Stationary: {'Yes' if adf_diff1[1] <= 0.05 else 'No'}")
        
        results['first_diff'] = {
            'adf_stat': adf_diff1[0],
            'adf_pvalue': adf_diff1[1],
            'is_stationary': adf_diff1[1] <= 0.05
        }
        
        # Test second difference if needed
        if not results['first_diff']['is_stationary']:
            ts_diff2 = ts_diff1.diff().dropna()
            print("\n📊 Second Difference:")
            adf_diff2 = adfuller(ts_diff2, autolag='AIC')
            
            print(f"  ADF Statistic: {adf_diff2[0]:.6f}")
            print(f"  p-value: {adf_diff2[1]:.6f}")
            print(f"  Stationary: {'Yes' if adf_diff2[1] <= 0.05 else 'No'}")
            
            results['second_diff'] = {
                'adf_stat': adf_diff2[0],
                'adf_pvalue': adf_diff2[1],
                'is_stationary': adf_diff2[1] <= 0.05
            }
        
        # Determine optimal d
        if results['original']['is_stationary']:
            d_optimal = 0
        elif results['first_diff']['is_stationary']:
            d_optimal = 1
        else:
            d_optimal = 2
        
        print(f"\n🎯 Recommended differencing (d): {d_optimal}")
        
        self.diagnostics['stationarity'] = results
        self.diagnostics['optimal_d'] = d_optimal
        
        return d_optimal
    
    def seasonal_analysis(self):
        """Analyze seasonal patterns in the data"""
        print("\n🌤️  SEASONAL ANALYSIS")
        print("-" * 20)
        
        try:
            # Try different seasonal periods
            periods_to_test = [252, 365, 30, 7]  # Trading days, calendar days, monthly, weekly
            
            seasonal_results = {}
            
            for period in periods_to_test:
                if len(self.ts_data) >= 2 * period:
                    try:
                        decomposition = seasonal_decompose(
                            self.ts_data, 
                            model='additive', 
                            period=period
                        )
                        
                        # Calculate seasonal strength
                        seasonal_var = np.var(decomposition.seasonal)
                        residual_var = np.var(decomposition.resid.dropna())
                        
                        if residual_var > 0:
                            seasonal_strength = seasonal_var / (seasonal_var + residual_var)
                        else:
                            seasonal_strength = 0
                        
                        seasonal_results[period] = {
                            'strength': seasonal_strength,
                            'decomposition': decomposition
                        }
                        
                        print(f"  Period {period:3d}: Seasonal strength = {seasonal_strength:.4f}")
                        
                    except Exception as e:
                        print(f"  Period {period:3d}: Failed - {str(e)[:50]}")
            
            if seasonal_results:
                best_period = max(seasonal_results.keys(), 
                                key=lambda x: seasonal_results[x]['strength'])
                best_strength = seasonal_results[best_period]['strength']
                
                print(f"\n🎯 Best seasonal period: {best_period} (strength: {best_strength:.4f})")
                
                # Determine if seasonal modeling is warranted
                seasonal_recommended = best_strength > 0.3
                print(f"📊 Seasonal ARIMA recommended: {'Yes' if seasonal_recommended else 'No'}")
                
                self.diagnostics['seasonality'] = {
                    'best_period': best_period,
                    'best_strength': best_strength,
                    'recommended': seasonal_recommended,
                    'all_results': {k: v['strength'] for k, v in seasonal_results.items()}
                }
                
                return best_period if seasonal_recommended else None
            else:
                print("  No seasonal patterns detected")
                return None
                
        except Exception as e:
            print(f"  Seasonal analysis failed: {e}")
            return None
    
    def split_data(self, test_ratio=0.1):
        """Split data into training and testing sets"""
        print(f"\n🔀 DATA SPLITTING")
        print("-" * 15)
        
        split_point = int((1 - test_ratio) * len(self.ts_data))
        self.train_data = self.ts_data.iloc[:split_point]
        self.test_data = self.ts_data.iloc[split_point:]
        
        print(f"📊 Training data: {len(self.train_data)} observations")
        print(f"📊 Test data: {len(self.test_data)} observations")
        print(f"📅 Train period: {self.train_data.index[0].date()} to {self.train_data.index[-1].date()}")
        print(f"📅 Test period: {self.test_data.index[0].date()} to {self.test_data.index[-1].date()}")
        
        return True
    
    def grid_search_arima(self):
        """Comprehensive ARIMA model selection using grid search"""
        print(f"\n🔍 ARIMA MODEL GRID SEARCH")
        print("-" * 28)
        
        # Define parameter ranges
        p_values = [0, 1, 2, 3]
        d_values = [self.diagnostics['optimal_d']]  # Use optimal d from stationarity test
        q_values = [0, 1, 2, 3]
        
        # If seasonal period detected, add seasonal ARIMA
        seasonal_period = self.diagnostics.get('seasonality', {}).get('best_period')
        seasonal_recommended = self.diagnostics.get('seasonality', {}).get('recommended', False)
        
        print(f"📊 Testing p: {p_values}")
        print(f"📊 Testing d: {d_values}")
        print(f"📊 Testing q: {q_values}")
        
        if seasonal_recommended and seasonal_period:
            print(f"📊 Including seasonal terms with period: {seasonal_period}")
            # Add seasonal parameters
            P_values = [0, 1]
            D_values = [0, 1]
            Q_values = [0, 1]
        else:
            P_values = [0]
            D_values = [0]
            Q_values = [0]
        
        results = []
        total_models = len(p_values) * len(d_values) * len(q_values) * len(P_values) * len(D_values) * len(Q_values)
        model_count = 0
        
        print(f"🔄 Testing {total_models} model combinations...")
        
        for p, d, q, P, D, Q in itertools.product(p_values, d_values, q_values, P_values, D_values, Q_values):
            try:
                model_count += 1
                
                if seasonal_recommended and seasonal_period and (P > 0 or D > 0 or Q > 0):
                    # SARIMA model
                    model = SARIMAX(
                        self.train_data, 
                        order=(p, d, q),
                        seasonal_order=(P, D, Q, seasonal_period),
                        enforce_stationarity=False,
                        enforce_invertibility=False
                    )
                    model_name = f"SARIMA({p},{d},{q})({P},{D},{Q},{seasonal_period})"
                else:
                    # Regular ARIMA model
                    model = ARIMA(self.train_data, order=(p, d, q))
                    model_name = f"ARIMA({p},{d},{q})"
                
                fitted_model = model.fit()
                
                # Calculate metrics
                aic = fitted_model.aic
                bic = fitted_model.bic
                
                # Out-of-sample forecast
                if len(self.test_data) > 0:
                    forecast = fitted_model.forecast(steps=len(self.test_data))
                    mse = mean_squared_error(self.test_data, forecast)
                    mae = mean_absolute_error(self.test_data, forecast)
                    mape = mean_absolute_percentage_error(self.test_data, forecast)
                else:
                    mse = mae = mape = np.nan
                
                # Residual diagnostics
                residuals = fitted_model.resid
                ljung_box = acorr_ljungbox(residuals, lags=10, return_df=True)
                ljung_box_p = ljung_box['lb_pvalue'].iloc[-1]
                
                results.append({
                    'model': model_name,
                    'order': (p, d, q),
                    'seasonal_order': (P, D, Q, seasonal_period) if seasonal_recommended else None,
                    'fitted_model': fitted_model,
                    'aic': aic,
                    'bic': bic,
                    'mse': mse,
                    'mae': mae,
                    'mape': mape,
                    'ljung_box_p': ljung_box_p,
                    'forecast': forecast if len(self.test_data) > 0 else None
                })
                
                if model_count % 10 == 0 or model_count == total_models:
                    print(f"  Progress: {model_count}/{total_models} models tested")
                
            except Exception as e:
                print(f"    ⚠️  {model_name} failed: {e}")
                continue
        
        if not results:
            print("❌ No models converged successfully!")
            return False
        
        # Sort by AIC (primary) and BIC (secondary)
        results.sort(key=lambda x: (x['aic'], x['bic']))
        
        # Store results
        self.model_results = results
        self.best_model = results[0]['fitted_model']
        self.best_order = results[0]['order']
        
        print(f"\n🏆 BEST MODEL FOUND:")
        print(f"   Model: {results[0]['model']}")
        print(f"   AIC: {results[0]['aic']:.2f}")
        print(f"   BIC: {results[0]['bic']:.2f}")
        
        if not np.isnan(results[0]['mse']):
            print(f"   Test MSE: {results[0]['mse']:.4f}")
            print(f"   Test MAE: {results[0]['mae']:.4f}")
            print(f"   Test MAPE: {results[0]['mape']:.4f}%")
        
        print(f"   Ljung-Box p-value: {results[0]['ljung_box_p']:.4f}")
        
        return True
    
    def model_diagnostics(self):
        """Comprehensive model diagnostic analysis"""
        print(f"\n🔬 MODEL DIAGNOSTICS")
        print("-" * 20)
        
        if self.best_model is None:
            print("❌ No model available for diagnostics")
            return False
        
        residuals = self.best_model.resid
        
        # Residual statistics
        print(f"📊 Residual Statistics:")
        print(f"   Mean: {residuals.mean():.6f}")
        print(f"   Std Dev: {residuals.std():.4f}")
        print(f"   Skewness: {residuals.skew():.4f}")
        print(f"   Kurtosis: {residuals.kurtosis():.4f}")
        
        # Ljung-Box test for autocorrelation
        ljung_box = acorr_ljungbox(residuals, lags=20, return_df=True)
        significant_lags = (ljung_box['lb_pvalue'] < 0.05).sum()
        
        print(f"\n🔍 Autocorrelation Tests:")
        print(f"   Ljung-Box significant lags: {significant_lags}/20")
        print(f"   Overall p-value: {ljung_box['lb_pvalue'].iloc[-1]:.4f}")
        
        # Normality test on residuals
        jb_stat, jb_pvalue, _, _ = jarque_bera(residuals)
        print(f"\n📊 Normality Tests:")
        print(f"   Jarque-Bera p-value: {jb_pvalue:.6f}")
        print(f"   Residuals normal: {'Yes' if jb_pvalue > 0.05 else 'No'}")
        
        # ARCH test for heteroskedasticity
        try:
            from statsmodels.stats.diagnostic import het_arch
            arch_stat, arch_pvalue = het_arch(residuals, nlags=5)
            print(f"   ARCH test p-value: {arch_pvalue:.6f}")
            print(f"   Homoskedastic: {'Yes' if arch_pvalue > 0.05 else 'No'}")
        except:
            print("   ARCH test: Not available")
        
        # Store diagnostics
        self.diagnostics['model_diagnostics'] = {
            'ljung_box_significant': significant_lags,
            'ljung_box_p': ljung_box['lb_pvalue'].iloc[-1],
            'normality_p': jb_pvalue,
            'residual_stats': {
                'mean': residuals.mean(),
                'std': residuals.std(),
                'skewness': residuals.skew(),
                'kurtosis': residuals.kurtosis()
            }
        }
        
        return True
    
    def generate_forecasts(self, periods=30):
        """Generate comprehensive forecasts"""
        print(f"\n🔮 GENERATING FORECASTS")
        print("-" * 23)
        
        if self.best_model is None:
            print("❌ No model available for forecasting")
            return False
        
        try:
            # Generate forecasts with confidence intervals
            forecast_result = self.best_model.get_forecast(steps=periods)
            forecast = forecast_result.predicted_mean
            conf_int = forecast_result.conf_int()
            
            # Create forecast dates
            last_date = self.ts_data.index[-1]
            freq = self.ts_data.index.freq or pd.infer_freq(self.ts_data.index) or 'D'
            
            if freq == 'D':
                forecast_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=periods, freq='D')
            else:
                forecast_dates = pd.date_range(start=last_date, periods=periods+1, freq=freq)[1:]
            
            # Create forecast DataFrame
            forecast_df = pd.DataFrame({
                'Forecast': forecast.values,
                'Lower_CI': conf_int.iloc[:, 0].values,
                'Upper_CI': conf_int.iloc[:, 1].values,
                'Date': forecast_dates
            })
            forecast_df.set_index('Date', inplace=True)
            
            # Calculate forecast summary statistics
            current_price = self.ts_data.iloc[-1]
            forecast_mean = forecast.mean()
            price_change = ((forecast_mean - current_price) / current_price) * 100
            
            print(f"📊 Forecast Summary ({periods} periods):")
            print(f"   Current price: ${current_price:.2f}")
            print(f"   Next period: ${forecast.iloc[0]:.2f}")
            print(f"   Final period: ${forecast.iloc[-1]:.2f}")
            print(f"   Average forecast: ${forecast_mean:.2f}")
            print(f"   Expected change: {price_change:+.2f}%")
            
            # Trend analysis
            if forecast.iloc[-1] > forecast.iloc[0]:
                trend = "INCREASING"
                recommendation = "Consider forward purchasing"
            elif forecast.iloc[-1] < forecast.iloc[0] * 0.95:
                trend = "DECREASING"
                recommendation = "Consider delaying purchases"
            else:
                trend = "STABLE"
                recommendation = "Continue normal operations"
            
            print(f"   Trend: {trend}")
            print(f"   Recommendation: {recommendation}")
            
            # Store forecasts
            self.forecasts = {
                'forecast_df': forecast_df,
                'periods': periods,
                'current_price': current_price,
                'trend': trend,
                'recommendation': recommendation,
                'price_change_pct': price_change
            }
            
            return True
            
        except Exception as e:
            print(f"❌ Forecast generation failed: {e}")
            return False
    
    def create_comprehensive_plots(self):
        """Create comprehensive analysis and forecast plots"""
        print(f"\n🎨 CREATING COMPREHENSIVE VISUALIZATIONS")
        print("-" * 42)
        
        # Create figure with multiple subplots
        fig = plt.figure(figsize=(20, 16))
        gs = fig.add_gridspec(4, 3, hspace=0.4, wspace=0.3)
        
        # 1. Full time series (top row, spans 2 columns)
        ax1 = fig.add_subplot(gs[0, :2])
        self.ts_data.plot(ax=ax1, linewidth=1, alpha=0.8, color='steelblue')
        ax1.set_title('Newcastle Coal Futures - Complete Price History', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Price (USD/tonne)')
        ax1.grid(True, alpha=0.3)
        
        # 2. Price distribution
        ax2 = fig.add_subplot(gs[0, 2])
        self.ts_data.hist(bins=50, ax=ax2, alpha=0.7, color='skyblue')
        ax2.set_title('Price Distribution', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Price (USD/tonne)')
        ax2.set_ylabel('Frequency')
        ax2.grid(True, alpha=0.3)
        
        # 3. ACF plot
        ax3 = fig.add_subplot(gs[1, 0])
        try:
            plot_acf(self.ts_data.dropna(), lags=40, ax=ax3, alpha=0.05)
            ax3.set_title('Autocorrelation Function', fontsize=12, fontweight='bold')
        except:
            ax3.text(0.5, 0.5, 'ACF plot failed', ha='center', va='center', transform=ax3.transAxes)
        
        # 4. PACF plot
        ax4 = fig.add_subplot(gs[1, 1])
        try:
            plot_pacf(self.ts_data.dropna(), lags=40, ax=ax4, alpha=0.05, method='ols')
            ax4.set_title('Partial Autocorrelation Function', fontsize=12, fontweight='bold')
        except:
            ax4.text(0.5, 0.5, 'PACF plot failed', ha='center', va='center', transform=ax4.transAxes)
        
        # 5. Residuals plot
        ax5 = fig.add_subplot(gs[1, 2])
        if self.best_model is not None:
            residuals = self.best_model.resid
            residuals.plot(ax=ax5, linewidth=1, alpha=0.8, color='green')
            ax5.axhline(0, color='red', linestyle='--', alpha=0.7)
            ax5.set_title('Model Residuals', fontsize=12, fontweight='bold')
            ax5.set_ylabel('Residuals')
        else:
            ax5.text(0.5, 0.5, 'No model fitted', ha='center', va='center', transform=ax5.transAxes)
        ax5.grid(True, alpha=0.3)
        
        # 6. Q-Q Plot of residuals
        ax6 = fig.add_subplot(gs[2, 0])
        if self.best_model is not None:
            residuals = self.best_model.resid.dropna()
            stats.probplot(residuals, dist="norm", plot=ax6)
            ax6.set_title('Q-Q Plot (Residuals)', fontsize=12, fontweight='bold')
        else:
            ax6.text(0.5, 0.5, 'No residuals', ha='center', va='center', transform=ax6.transAxes)
        
        # 7. Residual distribution
        ax7 = fig.add_subplot(gs[2, 1])
        if self.best_model is not None:
            residuals = self.best_model.resid
            residuals.hist(bins=30, ax=ax7, alpha=0.7, color='lightgreen')
            ax7.set_title('Residual Distribution', fontsize=12, fontweight='bold')
            ax7.set_xlabel('Residual Value')
            ax7.set_ylabel('Frequency')
        ax7.grid(True, alpha=0.3)
        
        # 8. Model comparison (top 5 models)
        ax8 = fig.add_subplot(gs[2, 2])
        if hasattr(self, 'model_results') and self.model_results:
            top_models = self.model_results[:5]
            model_names = [result['model'] for result in top_models]
            aics = [result['aic'] for result in top_models]
            
            bars = ax8.barh(range(len(top_models)), aics, alpha=0.7)
            ax8.set_yticks(range(len(top_models)))
            ax8.set_yticklabels([name.replace('ARIMA', 'A').replace('SARIMA', 'SA') for name in model_names])
            ax8.set_xlabel('AIC Score')
            ax8.set_title('Top 5 Models (by AIC)', fontsize=12, fontweight='bold')
            
            # Highlight best model
            bars[0].set_color('darkgreen')
        
        ax8.grid(True, alpha=0.3)
        
        # 9. Forecast plot (bottom row, spans all columns)
        ax9 = fig.add_subplot(gs[3, :])
        
        # Plot recent historical data
        recent_data = self.ts_data.tail(min(500, len(self.ts_data)))
        recent_data.plot(ax=ax9, linewidth=2, label='Historical', color='steelblue')
        
        # Plot forecast if available
        if self.forecasts and 'forecast_df' in self.forecasts:
            forecast_df = self.forecasts['forecast_df']
            
            # Plot forecast line
            ax9.plot(forecast_df.index, forecast_df['Forecast'], 
                    linewidth=2, label='Forecast', color='red', linestyle='--')
            
            # Plot confidence intervals
            ax9.fill_between(forecast_df.index, 
                           forecast_df['Lower_CI'], 
                           forecast_df['Upper_CI'],
                           alpha=0.3, color='red', label='95% Confidence Interval')
            
            # Add trend annotation
            trend = self.forecasts.get('trend', 'Unknown')
            change_pct = self.forecasts.get('price_change_pct', 0)
            ax9.text(0.02, 0.98, f'Trend: {trend} ({change_pct:+.1f}%)', 
                    transform=ax9.transAxes, bbox=dict(boxstyle="round", facecolor='wheat', alpha=0.8),
                    verticalalignment='top', fontsize=10, fontweight='bold')
        
        ax9.set_title('Price Forecast with Confidence Intervals', fontsize=14, fontweight='bold')
        ax9.set_xlabel('Date')
        ax9.set_ylabel('Price (USD/tonne)')
        ax9.legend(loc='upper left')
        ax9.grid(True, alpha=0.3)
        
        plt.suptitle('Comprehensive Coal Price ARIMA Analysis', fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        
        return fig
    
    def generate_comprehensive_report(self):
        """Generate detailed analysis report"""
        report = []
        
        report.append("COMPREHENSIVE COAL ARIMA ANALYSIS REPORT")
        report.append("=" * 55)
        report.append(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Dataset: {self.csv_file}")
        report.append(f"Total Observations: {len(self.ts_data):,}")
        
        if self.ts_data is not None:
            report.append(f"Date Range: {self.ts_data.index[0].date()} to {self.ts_data.index[-1].date()}")
            years = (self.ts_data.index[-1] - self.ts_data.index[0]).days / 365.25
            report.append(f"Time Span: {years:.1f} years")
        
        # Data Quality Assessment
        if 'eda' in self.diagnostics:
            eda = self.diagnostics['eda']
            report.append(f"\n📊 DATA QUALITY ASSESSMENT")
            report.append("-" * 30)
            stats = eda['stats']
            report.append(f"Mean Price: ${stats['Mean']:.2f}")
            report.append(f"Price Volatility: ${stats['Std Dev']:.2f}")
            report.append(f"Price Range: ${stats['Min']:.2f} - ${stats['Max']:.2f}")
            report.append(f"Distribution: {'Non-normal' if eda['normality_pvalue'] < 0.05 else 'Approximately normal'}")
            report.append(f"Outliers: {eda['outliers_count']} observations")
        
        # Stationarity Results
        if 'stationarity' in self.diagnostics:
            report.append(f"\n🔬 STATIONARITY ANALYSIS")
            report.append("-" * 25)
            stationarity = self.diagnostics['stationarity']
            report.append(f"Original Series: {'Stationary' if stationarity['original']['is_stationary'] else 'Non-stationary'}")
            report.append(f"ADF p-value: {stationarity['original']['adf_pvalue']:.6f}")
            report.append(f"Differencing Required: {self.diagnostics['optimal_d']}")
        
        # Seasonality Analysis
        if 'seasonality' in self.diagnostics:
            seasonality = self.diagnostics['seasonality']
            report.append(f"\n🌤️  SEASONALITY ANALYSIS")
            report.append("-" * 20)
            if seasonality['recommended']:
                report.append(f"Seasonal Period: {seasonality['best_period']} observations")
                report.append(f"Seasonal Strength: {seasonality['best_strength']:.4f}")
                report.append("Seasonal ARIMA: Recommended")
            else:
                report.append("Seasonal patterns: Not significant")
                report.append("Seasonal ARIMA: Not recommended")
        
        # Best Model Results
        if self.model_results:
            best = self.model_results[0]
            report.append(f"\n🏆 BEST MODEL: {best['model']}")
            report.append("-" * 30)
            report.append(f"AIC: {best['aic']:.2f}")
            report.append(f"BIC: {best['bic']:.2f}")
            
            if not np.isnan(best['mse']):
                report.append(f"Test MSE: {best['mse']:.4f}")
                report.append(f"Test MAE: {best['mae']:.4f}")
                report.append(f"Test MAPE: {best['mape']:.2f}%")
            
            report.append(f"Ljung-Box p-value: {best['ljung_box_p']:.4f}")
            
            # Model interpretation
            if best['ljung_box_p'] > 0.05:
                report.append("✅ Residuals: No autocorrelation detected")
            else:
                report.append("⚠️  Residuals: Some autocorrelation remains")
        
        # Model Comparison
        if len(self.model_results) > 1:
            report.append(f"\n📊 MODEL COMPARISON (Top 5)")
            report.append("-" * 30)
            for i, result in enumerate(self.model_results[:5], 1):
                report.append(f"{i}. {result['model']}: AIC={result['aic']:.2f}")
        
        # Forecast Results
        if self.forecasts:
            forecast_info = self.forecasts
            report.append(f"\n🔮 FORECAST RESULTS")
            report.append("-" * 20)
            report.append(f"Forecast Horizon: {forecast_info['periods']} periods")
            report.append(f"Current Price: ${forecast_info['current_price']:.2f}")
            
            if 'forecast_df' in forecast_info:
                forecast_df = forecast_info['forecast_df']
                next_price = forecast_df['Forecast'].iloc[0]
                final_price = forecast_df['Forecast'].iloc[-1]
                
                report.append(f"Next Period: ${next_price:.2f}")
                report.append(f"Final Period: ${final_price:.2f}")
                report.append(f"Expected Change: {forecast_info['price_change_pct']:+.2f}%")
                report.append(f"Price Trend: {forecast_info['trend']}")
        
        # Strategic Recommendations
        report.append(f"\n💡 STRATEGIC RECOMMENDATIONS")
        report.append("-" * 30)
        
        if self.forecasts:
            recommendation = self.forecasts.get('recommendation', 'Monitor market conditions')
            report.append(f"Primary: {recommendation}")
            
            trend = self.forecasts.get('trend', 'STABLE')
            if trend == 'INCREASING':
                report.append("• Accelerate coal purchasing before price increases")
                report.append("• Consider forward contracts to lock in current prices")
                report.append("• Implement inventory build-up strategy")
            elif trend == 'DECREASING':
                report.append("• Delay non-critical coal purchases")
                report.append("• Reduce inventory levels if possible")
                report.append("• Monitor for buying opportunities")
            else:
                report.append("• Continue normal procurement operations")
                report.append("• Monitor for any trend changes")
        
        # Model Reliability Assessment
        if 'model_diagnostics' in self.diagnostics:
            diagnostics = self.diagnostics['model_diagnostics']
            ljung_box_ok = diagnostics['ljung_box_p'] > 0.05
            residuals_normal = diagnostics['normality_p'] > 0.05
            
            report.append(f"\n📈 MODEL RELIABILITY")
            report.append("-" * 20)
            
            if ljung_box_ok and residuals_normal:
                report.append("✅ HIGH - Model passes key diagnostic tests")
                report.append("• Forecasts can be used for strategic planning")
                report.append("• Consider for automated procurement decisions")
            elif ljung_box_ok or residuals_normal:
                report.append("⚠️  MODERATE - Some diagnostic concerns")
                report.append("• Use forecasts with caution")
                report.append("• Supplement with human judgment")
            else:
                report.append("❌ LOW - Model fails multiple diagnostic tests")
                report.append("• Use forecasts for directional guidance only")
                report.append("• Consider alternative modeling approaches")
        
        return report
    
    def save_results(self):
        """Save all results to files"""
        print(f"\n💾 SAVING RESULTS")
        print("-" * 15)
        
        # Save forecast data
        if self.forecasts and 'forecast_df' in self.forecasts:
            forecast_df = self.forecasts['forecast_df'].copy()
            forecast_df.reset_index(inplace=True)
            forecast_df.to_csv('comprehensive_coal_forecast.csv', index=False)
            print("✅ Forecast data: comprehensive_coal_forecast.csv")
        
        # Save comprehensive Excel report
        with pd.ExcelWriter('comprehensive_coal_arima_analysis.xlsx', engine='openpyxl') as writer:
            
            # Historical data
            if self.ts_data is not None:
                self.ts_data.to_excel(writer, sheet_name='Historical_Data')
            
            # Forecast results
            if self.forecasts and 'forecast_df' in self.forecasts:
                forecast_df = self.forecasts['forecast_df'].copy()
                forecast_df.reset_index(inplace=True)
                forecast_df.to_excel(writer, sheet_name='Forecasts', index=False)
            
            # Model comparison
            if self.model_results:
                comparison_data = []
                for result in self.model_results[:10]:  # Top 10 models
                    comparison_data.append({
                        'Model': result['model'],
                        'AIC': result['aic'],
                        'BIC': result['bic'],
                        'Test_MSE': result['mse'],
                        'Test_MAE': result['mae'],
                        'Test_MAPE': result['mape'],
                        'Ljung_Box_p': result['ljung_box_p']
                    })
                
                comparison_df = pd.DataFrame(comparison_data)
                comparison_df.to_excel(writer, sheet_name='Model_Comparison', index=False)
            
            # Analysis report
            if hasattr(self, 'report'):
                report_df = pd.DataFrame(self.report, columns=['Analysis_Report'])
                report_df.to_excel(writer, sheet_name='Executive_Report', index=False)
        
        print("✅ Excel report: comprehensive_coal_arima_analysis.xlsx")
        
        return True
    
    def run_complete_analysis(self):
        """Execute the complete ARIMA analysis pipeline"""
        
        print("Starting Comprehensive Coal ARIMA Analysis...")
        
        # Step 1: Load and prepare data
        if not self.load_and_prepare_data():
            return False
        
        # Step 2: Exploratory data analysis
        self.exploratory_data_analysis()
        
        # Step 3: Stationarity analysis
        self.stationarity_analysis()
        
        # Step 4: Seasonal analysis
        self.seasonal_analysis()
        
        # Step 5: Split data
        self.split_data()
        
        # Step 6: Grid search for best ARIMA model
        if not self.grid_search_arima():
            return False
        
        # Step 7: Model diagnostics
        self.model_diagnostics()
        
        # Step 8: Generate forecasts
        self.generate_forecasts()
        
        # Step 9: Create comprehensive visualizations
        fig = self.create_comprehensive_plots()
        
        # Step 10: Generate report
        self.report = self.generate_comprehensive_report()
        
        # Print executive summary
        print("\n" + "="*60)
        print("EXECUTIVE SUMMARY")
        print("="*60)
        for line in self.report:
            print(line)
        
        # Step 11: Save all results
        self.save_results()
        
        # Display and save plots
        if fig:
            plt.savefig('comprehensive_coal_arima_plots.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        print(f"\n🎉 COMPREHENSIVE ANALYSIS COMPLETE!")
        print("📊 All results saved to files")
        print("📈 Professional-quality forecasts generated")
        print("💼 Ready for strategic decision making")
        
        return True, fig

def main():
    """Main execution function"""
    
    # Initialize comprehensive analyzer
    analyzer = ComprehensiveCoalARIMA()
    
    # Run complete analysis
    success, figure = analyzer.run_complete_analysis()
    
    if success:
        print(f"\n✅ SUCCESS: Comprehensive ARIMA analysis completed")
        return analyzer, figure
    else:
        print(f"\n❌ FAILED: Analysis encountered errors")
        return None, None

if __name__ == "__main__":
    coal_analyzer, analysis_figure = main()