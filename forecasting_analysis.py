"""
Coal Import Forecasting Analysis
===============================
Generates forecasts for future coal imports using multiple methods
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import re
from datetime import datetime, timedelta
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

def extract_month_year(filename):
    """Extract month and year from filename"""
    patterns = [
        r'(\d{4})(\w{3,9})',  # 2025May
        r'(\w{3,9})(\d{4})', 
        r'(\d{4})-(\w{3,9})' # Your format: 2024-Aug
    ]
    
    month_map = {
        'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'may': 5, 'jun': 6,
        'jul': 7, 'aug': 8, 'sep': 9, 'oct': 10, 'nov': 11, 'dec': 12,
        'january': 1, 'february': 2, 'march': 3, 'april': 4,
        'may': 5, 'june': 6, 'july': 7, 'august': 8,
        'september': 9, 'october': 10, 'november': 11, 'december': 12
    }
    
    for pattern in patterns:
        match = re.search(pattern, filename.lower())
        if match:
            part1, part2 = match.groups()
            
            if part1.isdigit():
                year, month_name = int(part1), part2.lower()
            else:
                month_name, year = part1.lower(), int(part2)
            
            month = month_map.get(month_name, 1)
            return datetime(year, month, 1)
    
    return None

from interactive_etl import InteractiveCoalETL

def load_coal_data():
    """Load data using robust ETL system"""
    etl = InteractiveCoalETL()
    df = etl.process_all_files()
    
    if df.empty:
        return pd.DataFrame()
    
    # Rename column for compatibility with existing analysis code
    df = df.rename(columns={'import_receipts': 'total_import'})
    
    # Add derived columns that analysis scripts expect
    df['month'] = df['date'].dt.month
    df['year'] = df['date'].dt.year
    df['quarter'] = 'Q' + ((df['date'].dt.month-1)//3 + 1).astype(str)
    df['half_year'] = df['date'].dt.month.apply(lambda x: 'H1' if x <= 6 else 'H2')
    
    return df
def simple_moving_average(data, window=3):
    """Simple moving average forecast"""
    if len(data) < window:
        return data.iloc[-1]
    return data.iloc[-window:].mean()

def exponential_smoothing(data, alpha=0.3):
    """Exponential smoothing forecast"""
    if len(data) == 1:
        return data.iloc[0]
    
    result = [data.iloc[0]]
    for i in range(1, len(data)):
        result.append(alpha * data.iloc[i] + (1 - alpha) * result[i-1])
    
    # Forecast next value
    return alpha * data.iloc[-1] + (1 - alpha) * result[-1]

def linear_trend_forecast(data, periods=1):
    """Linear trend forecast"""
    x = np.arange(len(data)).reshape(-1, 1)
    y = data.values
    
    model = LinearRegression()
    model.fit(x, y)
    
    # Forecast future periods
    future_x = np.arange(len(data), len(data) + periods).reshape(-1, 1)
    forecast = model.predict(future_x)
    
    return forecast[0] if periods == 1 else forecast

def seasonal_naive_forecast(data, season_length=12):
    """Seasonal naive forecast"""
    if len(data) >= season_length:
        return data.iloc[-season_length]
    else:
        return data.iloc[-1]

def perform_forecasting_analysis(forecast_periods=6):
    """Perform forecasting analysis"""
    df = load_coal_data()
    
    if df.empty:
        print("No data to analyze")
        return
    
    if len(df) < 3:
        print("Need at least 3 months of data for forecasting")
        return
    
    print(f"Loaded data for {len(df)} months")
    print(f"Generating forecasts for next {forecast_periods} months")
    
    # Prepare data
    data = df['total_import']
    dates = df['date']
    
    # Generate forecasts using different methods
    forecasts = {}
    
    # Method 1: Simple Moving Average (3-month)
    forecasts['SMA_3'] = simple_moving_average(data, 3)
    
    # Method 2: Exponential Smoothing
    forecasts['Exp_Smooth'] = exponential_smoothing(data, alpha=0.3)
    
    # Method 3: Linear Trend
    forecasts['Linear_Trend'] = linear_trend_forecast(data, 1)
    
    # Method 4: Seasonal Naive (if enough data)
    if len(data) >= 12:
        forecasts['Seasonal_Naive'] = seasonal_naive_forecast(data, 12)
    
    # Generate future dates
    last_date = dates.iloc[-1]
    future_dates = []
    for i in range(1, forecast_periods + 1):
        if last_date.month == 12:
            next_date = datetime(last_date.year + 1, 1, 1)
        else:
            next_date = datetime(last_date.year, last_date.month + 1, 1)
        future_dates.append(next_date)
        last_date = next_date
    
    # Extended forecasts for multiple periods
    extended_forecasts = {}
    for method in forecasts.keys():
        extended_forecasts[method] = []
        current_data = data.copy()
        
        for period in range(forecast_periods):
            if method == 'SMA_3':
                forecast_val = simple_moving_average(current_data, 3)
            elif method == 'Exp_Smooth':
                forecast_val = exponential_smoothing(current_data, 0.3)
            elif method == 'Linear_Trend':
                forecast_val = linear_trend_forecast(current_data, 1)
            elif method == 'Seasonal_Naive' and len(current_data) >= 12:
                forecast_val = seasonal_naive_forecast(current_data, 12)
            else:
                forecast_val = current_data.iloc[-1]  # Fallback
            
            extended_forecasts[method].append(forecast_val)
            # Add forecast to data for next iteration
            current_data = pd.concat([current_data, pd.Series([forecast_val])])
    
    # Create plots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # Plot 1: Historical data with forecasts
    ax1.plot(dates, data, 'b-', linewidth=2, marker='o', markersize=6, label='Historical Data')
    
    colors = ['red', 'green', 'orange', 'purple']
    for i, (method, forecast_values) in enumerate(extended_forecasts.items()):
        ax1.plot(future_dates, forecast_values, '--', 
                linewidth=2, marker='s', markersize=6, 
                color=colors[i % len(colors)], label=f'{method} Forecast')
    
    ax1.set_title('Coal Import Forecasts', fontweight='bold', fontsize=14)
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Imports (Tonnes)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    
    # Plot 2: Forecast comparison (next month only)
    ax2.bar(range(len(forecasts)), list(forecasts.values()), 
           color=['red', 'green', 'orange', 'purple'][:len(forecasts)], alpha=0.7)
    ax2.set_title('Next Month Forecast Comparison', fontweight='bold')
    ax2.set_ylabel('Predicted Imports (Tonnes)')
    ax2.set_xticks(range(len(forecasts)))
    ax2.set_xticklabels(list(forecasts.keys()), rotation=45)
    ax2.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for i, (method, value) in enumerate(forecasts.items()):
        ax2.text(i, value + value*0.02, f'{value:,.0f}', 
                ha='center', va='bottom', fontsize=10)
    
    # Plot 3: Forecast accuracy (using last 3 months as test)
    if len(data) >= 6:
        train_data = data.iloc[:-3]
        test_data = data.iloc[-3:]
        
        # Generate forecasts for test period
        test_forecasts = {}
        for i in range(3):
            current_train = data.iloc[:-(3-i)]
            
            test_forecasts.setdefault('SMA_3', []).append(simple_moving_average(current_train, 3))
            test_forecasts.setdefault('Exp_Smooth', []).append(exponential_smoothing(current_train, 0.3))
            test_forecasts.setdefault('Linear_Trend', []).append(linear_trend_forecast(current_train, 1))
        
        # Plot accuracy
        x_pos = np.arange(3)
        width = 0.2
        
        ax3.bar(x_pos - width, test_data.values, width, label='Actual', alpha=0.7)
        for i, (method, predictions) in enumerate(test_forecasts.items()):
            ax3.bar(x_pos + (i-1)*width, predictions, width, 
                   label=method, alpha=0.7)
        
        ax3.set_title('Forecast Accuracy Test', fontweight='bold')
        ax3.set_ylabel('Imports (Tonnes)')
        ax3.set_xlabel('Test Period')
        ax3.set_xticks(x_pos)
        ax3.set_xticklabels(['T-2', 'T-1', 'T'])
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, 'Not enough data\nfor accuracy test', 
                ha='center', va='center', transform=ax3.transAxes, fontsize=12)
        ax3.set_title('Forecast Accuracy Test', fontweight='bold')
    
    # Plot 4: Confidence intervals
    ax4.plot(dates, data, 'b-', linewidth=2, marker='o', markersize=6, label='Historical')
    
    # Use linear trend for confidence intervals
    trend_forecasts = []
    current_data = data.copy()
    for period in range(forecast_periods):
        forecast_val = linear_trend_forecast(current_data, 1)
        trend_forecasts.append(forecast_val)
        current_data = pd.concat([current_data, pd.Series([forecast_val])])
    
    # Simple confidence interval (±15% of forecast)
    trend_forecasts = np.array(trend_forecasts)
    upper_bound = trend_forecasts * 1.15
    lower_bound = trend_forecasts * 0.85
    
    ax4.plot(future_dates, trend_forecasts, 'r--', linewidth=2, label='Forecast')
    ax4.fill_between(future_dates, lower_bound, upper_bound, 
                    alpha=0.3, color='red', label='Confidence Interval (±15%)')
    
    ax4.set_title('Forecast with Confidence Interval', fontweight='bold')
    ax4.set_xlabel('Date')
    ax4.set_ylabel('Imports (Tonnes)')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('coal_forecasting_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print forecast summary
    print(f"\nForecasting Analysis Results:")
    print("="*40)
    
    print(f"Next Month Forecasts:")
    for method, forecast_val in forecasts.items():
        print(f"  {method}: {forecast_val:,.0f} tonnes")
    
    # Calculate ensemble forecast
    ensemble_forecast = np.mean(list(forecasts.values()))
    print(f"  Ensemble Average: {ensemble_forecast:,.0f} tonnes")
    
    print(f"\n6-Month Forecast Summary:")
    for i, date in enumerate(future_dates):
        month_forecasts = [extended_forecasts[method][i] for method in extended_forecasts.keys()]
        avg_forecast = np.mean(month_forecasts)
        print(f"  {date.strftime('%b %Y')}: {avg_forecast:,.0f} tonnes")
    
    # Forecast statistics
    recent_avg = data.iloc[-3:].mean()
    next_month_avg = np.mean(list(forecasts.values()))
    change_pct = ((next_month_avg - recent_avg) / recent_avg) * 100
    
    print(f"\nForecast vs Recent Performance:")
    print(f"  Recent 3-month average: {recent_avg:,.0f} tonnes")
    print(f"  Next month forecast: {next_month_avg:,.0f} tonnes")
    print(f"  Expected change: {change_pct:+.1f}%")

if __name__ == "__main__":
    perform_forecasting_analysis()