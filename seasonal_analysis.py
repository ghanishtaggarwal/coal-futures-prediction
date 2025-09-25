"""
Coal Import Seasonal Analysis
============================
Identifies seasonal patterns in coal imports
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
        r'(\d{4})-(\w{3,9})' # Your format: 2024-Aug # May2025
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
def perform_seasonal_analysis():
    """Perform seasonal analysis on coal import data"""
    df = load_coal_data()
    
    if df.empty:
        print("No data to analyze")
        return
    
    print(f"Loaded data for {len(df)} months")
    
    # Calculate monthly averages
    monthly_avg = df.groupby('month')['total_import'].agg(['mean', 'std', 'count']).reset_index()
    monthly_avg['month_name'] = monthly_avg['month'].apply(lambda x: datetime(2024, x, 1).strftime('%b'))
    
    # Create seasonal plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # Plot 1: Monthly averages
    bars = ax1.bar(monthly_avg['month_name'], monthly_avg['mean'], 
                   color='steelblue', alpha=0.7, edgecolor='black')
    ax1.set_title('Seasonal Pattern: Average Coal Imports by Month', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Average Imports (Tonnes)', fontsize=12)
    ax1.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars, monthly_avg['mean']):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{value:,.0f}', ha='center', va='bottom', fontsize=10)
    
    # Plot 2: Time series with seasonal highlighting
    colors = plt.cm.Set3(np.linspace(0, 1, 12))
    month_colors = {i+1: colors[i] for i in range(12)}
    
    for _, row in df.iterrows():
        ax2.scatter(row['date'], row['total_import'], 
                   color=month_colors[row['month']], s=80, alpha=0.7)
    
    ax2.plot(df['date'], df['total_import'], 'k-', alpha=0.3, linewidth=1)
    ax2.set_title('Coal Imports Over Time (Color-coded by Month)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Date', fontsize=12)
    ax2.set_ylabel('Imports (Tonnes)', fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('coal_seasonal_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print seasonal summary
    print(f"\nSeasonal Analysis Results:")
    print("="*40)
    
    # Find peak and low seasons
    peak_month = monthly_avg.loc[monthly_avg['mean'].idxmax()]
    low_month = monthly_avg.loc[monthly_avg['mean'].idxmin()]
    
    print(f"Peak import month: {peak_month['month_name']} ({peak_month['mean']:,.0f} tonnes)")
    print(f"Lowest import month: {low_month['month_name']} ({low_month['mean']:,.0f} tonnes)")
    print(f"Seasonal variation: {(peak_month['mean'] - low_month['mean']):,.0f} tonnes")
    
    # Calculate seasonal index
    overall_avg = df['total_import'].mean()
    print(f"\nSeasonal Indices (100 = average):")
    for _, row in monthly_avg.iterrows():
        seasonal_index = (row['mean'] / overall_avg) * 100
        print(f"{row['month_name']}: {seasonal_index:.1f}")

if __name__ == "__main__":
    perform_seasonal_analysis()