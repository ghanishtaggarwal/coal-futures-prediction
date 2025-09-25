"""
Coal Import Volatility Analysis
==============================
Analyzes volatility and stability of coal imports
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import re
from datetime import datetime

def extract_month_year(filename):
    """Extract month and year from filename"""
    patterns = [
        r'(\d{4})(\w{3,9})',  # 2025May
        r'(\w{3,9})(\d{4})',  # May2025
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
def calculate_volatility_metrics(df):
    """Calculate various volatility metrics"""
    df = df.copy()
    
    # Basic volatility measures
    df['returns'] = df['total_import'].pct_change()
    df['rolling_std_3m'] = df['total_import'].rolling(window=3).std()
    df['rolling_cv_3m'] = (df['rolling_std_3m'] / df['total_import'].rolling(window=3).mean()) * 100
    
    # Deviation from moving average
    df['ma_6m'] = df['total_import'].rolling(window=6, min_periods=1).mean()
    df['deviation_from_ma'] = ((df['total_import'] - df['ma_6m']) / df['ma_6m']) * 100
    
    return df

def perform_volatility_analysis():
    """Perform volatility analysis"""
    df = load_coal_data()
    
    if df.empty:
        print("No data to analyze")
        return
    
    if len(df) < 3:
        print("Need at least 3 months of data for volatility analysis")
        return
    
    print(f"Loaded data for {len(df)} months")
    
    # Calculate volatility metrics
    df = calculate_volatility_metrics(df)
    
    # Create plots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: Imports with volatility bands
    mean_import = df['total_import'].mean()
    std_import = df['total_import'].std()
    
    ax1.plot(df['date'], df['total_import'], 'b-', linewidth=2, label='Actual Imports')
    ax1.axhline(y=mean_import, color='green', linestyle='-', alpha=0.7, label='Mean')
    ax1.axhline(y=mean_import + std_import, color='red', linestyle='--', alpha=0.7, label='+1 Std Dev')
    ax1.axhline(y=mean_import - std_import, color='red', linestyle='--', alpha=0.7, label='-1 Std Dev')
    ax1.fill_between(df['date'], mean_import - std_import, mean_import + std_import, 
                     alpha=0.2, color='red', label='Volatility Band')
    
    ax1.set_title('Coal Imports with Volatility Bands', fontweight='bold')
    ax1.set_ylabel('Imports (Tonnes)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    
    # Plot 2: Rolling coefficient of variation
    cv_data = df.dropna(subset=['rolling_cv_3m'])
    if not cv_data.empty:
        ax2.plot(cv_data['date'], cv_data['rolling_cv_3m'], 'o-', 
                linewidth=2, markersize=6, color='purple')
        ax2.set_title('Rolling 3-Month Coefficient of Variation', fontweight='bold')
        ax2.set_ylabel('CV (%)')
        ax2.grid(True, alpha=0.3)
        ax2.tick_params(axis='x', rotation=45)
    
    # Plot 3: Deviation from moving average
    deviation_data = df.dropna(subset=['deviation_from_ma'])
    if not deviation_data.empty:
        colors = ['green' if x >= 0 else 'red' for x in deviation_data['deviation_from_ma']]
        ax3.bar(deviation_data['date'], deviation_data['deviation_from_ma'], 
               color=colors, alpha=0.7, width=20)
        ax3.axhline(y=0, color='black', linestyle='-', alpha=0.7)
        ax3.set_title('Deviation from 6-Month Moving Average', fontweight='bold')
        ax3.set_ylabel('Deviation (%)')
        ax3.set_xlabel('Date')
        ax3.grid(True, alpha=0.3)
        ax3.tick_params(axis='x', rotation=45)
    
    # Plot 4: Volatility clustering (returns vs date, bar plot)
    returns_data = df.dropna(subset=['returns'])
    if len(returns_data) > 1:
        colors = ['green' if x >= 0 else 'red' for x in returns_data['returns']]
        ax4.bar(returns_data['date'], returns_data['returns'] * 100, color=colors, alpha=0.7)
        ax4.axhline(y=0, color='black', linestyle='--', alpha=0.7)
        ax4.set_title('Month-to-Month Returns (Volatility Clustering)', fontweight='bold')
        ax4.set_ylabel('Returns (%)')
        ax4.set_xlabel('Date')
        ax4.grid(True, alpha=0.3)
        ax4.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('coal_volatility_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print volatility summary
    print(f"\nVolatility Analysis Results:")
    print("="*40)
    
    # Basic statistics
    print(f"Import Statistics:")
    print(f"  Mean: {df['total_import'].mean():,.0f} tonnes")
    print(f"  Std Dev: {df['total_import'].std():,.0f} tonnes")
    print(f"  Coefficient of Variation: {(df['total_import'].std() / df['total_import'].mean()) * 100:.1f}%")
    print(f"  Min: {df['total_import'].min():,.0f} tonnes")
    print(f"  Max: {df['total_import'].max():,.0f} tonnes")
    print(f"  Range: {df['total_import'].max() - df['total_import'].min():,.0f} tonnes")
    
    # Volatility classification
    cv = (df['total_import'].std() / df['total_import'].mean()) * 100
    if cv < 10:
        volatility_level = "LOW"
    elif cv < 25:
        volatility_level = "MODERATE"
    else:
        volatility_level = "HIGH"
    
    print(f"\nVolatility Level: {volatility_level}")
    
    # Extreme periods
    mean_val = df['total_import'].mean()
    std_val = df['total_import'].std()
    
    high_volatility = df[df['total_import'] > mean_val + std_val]
    low_volatility = df[df['total_import'] < mean_val - std_val]
    
    if not high_volatility.empty:
        print(f"\nHigh import periods (above +1 std dev):")
        for _, row in high_volatility.iterrows():
            print(f"  {row['date'].strftime('%b %Y')}: {row['total_import']:,.0f} tonnes")
    
    if not low_volatility.empty:
        print(f"\nLow import periods (below -1 std dev):")
        for _, row in low_volatility.iterrows():
            print(f"  {row['date'].strftime('%b %Y')}: {row['total_import']:,.0f} tonnes")

if __name__ == "__main__":
    perform_volatility_analysis()