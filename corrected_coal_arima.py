
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_squared_error, mean_absolute_error

def corrected_coal_arima():
    print("CORRECTED NEWCASTLE COAL ARIMA ANALYSIS")
    print("=" * 45)
    
    # Load data
    df = pd.read_csv("Newcastle Coal Futures Historical Data.csv")
    print(f"Loaded: {len(df)} records")
    
    # Parse dates correctly
    df['Date'] = pd.to_datetime(df['Date'], format='%m/%d/%Y')
    df['Price'] = pd.to_numeric(df['Price'], errors='coerce')
    
    # Remove any invalid data
    df = df.dropna(subset=['Date', 'Price'])
    
    # Sort by date (oldest first) and remove any future dates
    df = df.sort_values('Date')
    today = pd.Timestamp.now()
    df = df[df['Date'] <= today]
    
    print(f"After cleaning: {len(df)} records")
    print(f"Date range: {df['Date'].min().date()} to {df['Date'].max().date()}")
    
    if len(df) == 0:
        print("❌ No valid historical data found!")
        return
    
    # Create time series
    ts_data = df.set_index('Date')['Price']
    print(f"Price range: ${ts_data.min():.2f} - ${ts_data.max():.2f}")
    
    # Stationarity test
    adf_result = adfuller(ts_data.dropna())
    print(f"\nStationarity Test:")
    print(f"ADF p-value: {adf_result[1]:.6f}")
    
    d = 1 if adf_result[1] > 0.05 else 0
    print(f"Differencing needed (d): {d}")
    
    # Split data (90% train, 10% test)
    split_point = int(0.9 * len(ts_data))
    train_data = ts_data.iloc[:split_point]
    test_data = ts_data.iloc[split_point:]
    
    print(f"\nTrain data: {len(train_data)} points")
    print(f"Test data: {len(test_data)} points")
    
    # Fit ARIMA model
    print(f"\nFitting ARIMA(1,{d},1)...")
    
    try:
        model = ARIMA(train_data, order=(1, d, 1))
        fitted_model = model.fit()
        
        print(f"✅ Model fitted successfully!")
        print(f"AIC: {fitted_model.aic:.2f}")
        print(f"BIC: {fitted_model.bic:.2f}")
        
        # Test set evaluation
        if len(test_data) > 0:
            test_forecast = fitted_model.forecast(steps=len(test_data))
            test_mse = mean_squared_error(test_data, test_forecast)
            test_mae = mean_absolute_error(test_data, test_forecast)
            
            print(f"\nTest Set Performance:")
            print(f"MSE: {test_mse:.2f}")
            print(f"MAE: {test_mae:.2f}")
            print(f"RMSE: {np.sqrt(test_mse):.2f}")
        
        # Generate future forecast
        forecast_periods = 30
        future_forecast = fitted_model.forecast(steps=forecast_periods)
        forecast_ci = fitted_model.get_forecast(steps=forecast_periods).conf_int()
        
        # Validate forecast
        if np.any(np.isnan(future_forecast)):
            print("❌ ERROR: Forecast contains NaN values!")
            return
        
        print(f"\n{forecast_periods}-Day Forecast:")
        print(f"Next day: ${future_forecast.iloc[0]:.2f}")
        print(f"Day 7: ${future_forecast.iloc[6]:.2f}")
        print(f"Day 30: ${future_forecast.iloc[29]:.2f}")
        print(f"Average: ${future_forecast.mean():.2f}")
        
        # Price trend analysis
        current_price = train_data.iloc[-1]
        forecast_avg = future_forecast.mean()
        trend_pct = ((forecast_avg - current_price) / current_price) * 100
        
        print(f"\nPrice Outlook:")
        print(f"Current price: ${current_price:.2f}")
        print(f"Forecast trend: {trend_pct:+.1f}%")
        
        if trend_pct > 5:
            print("Direction: RISING (consider forward buying)")
        elif trend_pct < -5:
            print("Direction: FALLING (delay purchases)")
        else:
            print("Direction: STABLE (continue normal operations)")
        
        # Create visualization
        plt.figure(figsize=(15, 8))
        
        # Plot historical data (last 500 points for clarity)
        recent_data = ts_data.tail(500)
        plt.plot(recent_data.index, recent_data.values, 
                label='Historical', color='blue', linewidth=1)
        
        # Plot forecast
        last_date = ts_data.index[-1]
        forecast_dates = pd.date_range(start=last_date + pd.Timedelta(days=1),
                                     periods=forecast_periods, freq='D')
        
        plt.plot(forecast_dates, future_forecast, 
                label='Forecast', color='red', linewidth=2, linestyle='--')
        
        # Plot confidence intervals
        plt.fill_between(forecast_dates, forecast_ci.iloc[:, 0], forecast_ci.iloc[:, 1],
                        alpha=0.3, color='red', label='95% Confidence')
        
        plt.title('Newcastle Coal Futures - ARIMA Forecast', fontsize=14, fontweight='bold')
        plt.xlabel('Date')
        plt.ylabel('Price (USD/tonne)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save results
        plt.savefig('corrected_coal_forecast.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Save forecast data
        forecast_df = pd.DataFrame({
            'Date': forecast_dates,
            'Forecast': future_forecast.values,
            'Lower_CI': forecast_ci.iloc[:, 0].values,
            'Upper_CI': forecast_ci.iloc[:, 1].values
        })
        
        forecast_df.to_csv('coal_price_forecast.csv', index=False)
        print(f"\n💾 Forecast saved to: coal_price_forecast.csv")
        
        return fitted_model, forecast_df
        
    except Exception as e:
        print(f"❌ ARIMA modeling failed: {e}")
        return None, None

if __name__ == "__main__":
    model, forecast = corrected_coal_arima()
    if model is not None:
        print("\n✅ Analysis completed successfully!")
    else:
        print("\n❌ Analysis failed!")
