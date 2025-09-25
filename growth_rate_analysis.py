"""
Coal Import Growth Rate Analysis
===============================
Analyzes month-over-month and year-over-year growth rates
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
def calculate_growth_rates(df):
    """Calculate various growth rates"""
    df = df.copy()
    
    # Month-over-month growth
    df['mom_growth'] = df['total_import'].pct_change() * 100
    
    # Year-over-year growth (if data spans multiple years)
    df['yoy_growth'] = None
    for i, row in df.iterrows():
        same_month_prev_year = df[(df['month'] == row['month']) & 
                                  (df['year'] == row['year'] - 1)]
        if not same_month_prev_year.empty:
            prev_value = same_month_prev_year['total_import'].iloc[0]
            df.at[i, 'yoy_growth'] = ((row['total_import'] - prev_value) / prev_value) * 100
    
    # Rolling 3-month growth
    df['rolling_3m_growth'] = df['total_import'].rolling(window=3).apply(
        lambda x: ((x.iloc[-1] - x.iloc[0]) / x.iloc[0]) * 100 if len(x) == 3 else None
    )
    
    return df

def perform_growth_analysis():
    """Perform growth rate analysis"""
    df = load_coal_data()
    
    if df.empty:
        print("No data to analyze")
        return
    
    if len(df) < 2:
        print("Need at least 2 months of data for growth analysis")
        return
    
    print(f"Loaded data for {len(df)} months")
    
    # Calculate growth rates
    df = calculate_growth_rates(df)
    
    # Create plots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: Month-over-month growth
    ax1.plot(df['date'][1:], df['mom_growth'][1:], 'o-', linewidth=2, markersize=6)
    ax1.axhline(y=0, color='red', linestyle='--', alpha=0.7)
    ax1.set_title('Month-over-Month Growth Rate', fontweight='bold')
    ax1.set_ylabel('Growth Rate (%)')
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    
    # Plot 2: Year-over-year growth (if available)
    yoy_data = df.dropna(subset=['yoy_growth'])
    if not yoy_data.empty:
        ax2.plot(yoy_data['date'], yoy_data['yoy_growth'], 's-', 
                linewidth=2, markersize=6, color='green')
        ax2.axhline(y=0, color='red', linestyle='--', alpha=0.7)
        ax2.set_title('Year-over-Year Growth Rate', fontweight='bold')
        ax2.set_ylabel('Growth Rate (%)')
        ax2.grid(True, alpha=0.3)
        ax2.tick_params(axis='x', rotation=45)
    else:
        ax2.text(0.5, 0.5, 'Not enough data\nfor YoY analysis\n(need multiple years)', 
                ha='center', va='center', transform=ax2.transAxes, fontsize=12)
        ax2.set_title('Year-over-Year Growth Rate', fontweight='bold')
    
    # Plot 3: Rolling 3-month growth
    rolling_data = df.dropna(subset=['rolling_3m_growth'])
    if len(rolling_data) >= 3:
        ax3.plot(rolling_data['date'], rolling_data['rolling_3m_growth'], '^-', 
                linewidth=2, markersize=6, color='orange')
        ax3.axhline(y=0, color='red', linestyle='--', alpha=0.7)
        ax3.set_title('Rolling 3-Month Growth Rate', fontweight='bold')
        ax3.set_ylabel('Growth Rate (%)')
        ax3.grid(True, alpha=0.3)
        ax3.tick_params(axis='x', rotation=45)
    else:
        ax3.text(0.5, 0.5, 'Need at least\n3 months of data', 
                ha='center', va='center', transform=ax3.transAxes, fontsize=12)
        ax3.set_title('Rolling 3-Month Growth Rate', fontweight='bold')
    
    # Plot 4: Growth rate distribution
    growth_data = df['mom_growth'].dropna()
    if not growth_data.empty:
        ax4.hist(growth_data, bins=10, alpha=0.7, color='skyblue', edgecolor='black')
        ax4.axvline(x=growth_data.mean(), color='red', linestyle='--', 
                   label=f'Mean: {growth_data.mean():.1f}%')
        ax4.set_title('Growth Rate Distribution', fontweight='bold')
        ax4.set_xlabel('Growth Rate (%)')
        ax4.set_ylabel('Frequency')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('coal_growth_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print growth summary
    print(f"\nGrowth Rate Analysis Results:")
    print("="*40)
    
    mom_data = df['mom_growth'].dropna()
    if not mom_data.empty:
        print(f"Month-over-Month Growth:")
        print(f"  Average: {mom_data.mean():.1f}%")
        print(f"  Std Dev: {mom_data.std():.1f}%")
        print(f"  Best month: {mom_data.max():.1f}%")
        print(f"  Worst month: {mom_data.min():.1f}%")
    
    yoy_data = df['yoy_growth'].dropna()
    if not yoy_data.empty:
        print(f"\nYear-over-Year Growth:")
        print(f"  Average: {yoy_data.mean():.1f}%")
        print(f"  Latest: {yoy_data.iloc[-1]:.1f}%")
    
    # Growth trend
    if not mom_data.empty:
        positive_months = (mom_data > 0).sum()
        negative_months = (mom_data < 0).sum()
        print(f"\nGrowth Pattern:")
        print(f"  Months with positive growth: {positive_months}")
        print(f"  Months with negative growth: {negative_months}")

if __name__ == "__main__":
    perform_growth_analysis()