"""
Coal Import Trend Analysis
=========================
Analyzes long-term trends in coal imports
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
        r'(\w{3,9})(\d{4})',
        r'(\d{4})-(\w{3,9})' # Your format: 2024-Aug  # May2025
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
def perform_trend_analysis():
    """Perform trend analysis on coal import data"""
    # Load data
    df = load_coal_data()
    
    if df.empty:
        print("No data to analyze")
        return
    
    print(f"Loaded data for {len(df)} months")
    
    # Calculate trend
    df['month_num'] = range(len(df))
    trend_coef = np.polyfit(df['month_num'], df['total_import'], 1)
    trend_line = np.poly1d(trend_coef)
    
    # Create plot
    plt.figure(figsize=(12, 8))
    
    # Plot actual data
    plt.plot(df['date'], df['total_import'], 'o-', 
             linewidth=2, markersize=8, label='Actual Imports')
    
    # Plot trend line
    plt.plot(df['date'], trend_line(df['month_num']), '--', 
             linewidth=2, color='red', label=f'Trend (slope: {trend_coef[0]:.0f} tonnes/month)')
    
    plt.title('Coal Import Trend Analysis', fontsize=16, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Coal Imports (Tonnes)', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    # Save plot
    plt.savefig('coal_trend_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print summary
    print(f"\nTrend Analysis Results:")
    print(f"Average monthly import: {df['total_import'].mean():,.0f} tonnes")
    print(f"Trend slope: {trend_coef[0]:,.0f} tonnes per month")
    print(f"Total change over period: {trend_coef[0] * (len(df)-1):,.0f} tonnes")
    
    if trend_coef[0] > 0:
        print("Trend: INCREASING imports")
    else:
        print("Trend: DECREASING imports")

if __name__ == "__main__":
    perform_trend_analysis()