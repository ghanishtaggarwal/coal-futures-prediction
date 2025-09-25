"""
Robust Fixed Coal Import Analysis
================================
Fixed to extract correct import receipt data (not capacity)
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import re
from datetime import datetime

def extract_month_year(filename):
    """Extract month and year from filename"""
    filename_lower = filename.lower()
    
    # Pattern for your format: monthImportCoal1-2024-Aug.xls
    pattern_main = r'(\d{4})-(\w{3,9})'
    match = re.search(pattern_main, filename_lower)
    
    if match:
        year, month_name = match.groups()
        year = int(year)
        month_name = month_name.lower()
        
        month_map = {
            'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'may': 5, 'jun': 6,
            'jul': 7, 'aug': 8, 'sep': 9, 'oct': 10, 'nov': 11, 'dec': 12,
            'january': 1, 'february': 2, 'march': 3, 'april': 4,
            'may': 5, 'june': 6, 'july': 7, 'august': 8,
            'september': 9, 'october': 10, 'november': 11, 'december': 12
        }
        
        month = month_map.get(month_name, None)
        if month:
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
def perform_simple_analysis():
    """Perform simple time series analysis"""
    df = load_coal_data()
    
    if df.empty:
        print("No data to analyze")
        return
    
    print(f"\n📊 ANALYSIS RESULTS:")
    print(f"Loaded data for {len(df)} months")
    print(f"Date range: {df['date'].min().strftime('%b %Y')} to {df['date'].max().strftime('%b %Y')}")
    print(f"Import range: {df['total_import'].min():,.1f} to {df['total_import'].max():,.1f} tonnes")
    
    # Create simple time series plot
    plt.figure(figsize=(12, 8))
    
    # Plot time series
    plt.subplot(2, 1, 1)
    plt.plot(df['date'], df['total_import'], 'o-', linewidth=2, markersize=8, color='steelblue')
    plt.title('Coal Import Receipts Over Time', fontsize=14, fontweight='bold')
    plt.ylabel('Import Receipts (Tonnes)')
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    # Add trend line
    if len(df) >= 3:
        z = np.polyfit(range(len(df)), df['total_import'], 1)
        trend_line = np.poly1d(z)
        plt.plot(df['date'], trend_line(range(len(df))), '--', 
                color='red', linewidth=2, alpha=0.7, 
                label=f'Trend: {z[0]:+.0f} tonnes/month')
        plt.legend()
    
    # Monthly comparison
    plt.subplot(2, 1, 2)
    monthly_avg = df.groupby('month')['total_import'].mean()
    month_names = [datetime(2024, m, 1).strftime('%b') for m in monthly_avg.index]
    
    bars = plt.bar(month_names, monthly_avg.values, alpha=0.7, color='orange')
    plt.title('Average Monthly Coal Imports', fontsize=14, fontweight='bold')
    plt.ylabel('Average Imports (Tonnes)')
    plt.grid(True, alpha=0.3)
    
    # Add value labels
    for bar, value in zip(bars, monthly_avg.values):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + height*0.02,
                f'{value:,.0f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('coal_import_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print summary statistics
    print(f"\n📈 SUMMARY STATISTICS:")
    print(f"Average monthly imports: {df['total_import'].mean():,.1f} tonnes")
    print(f"Highest month: {df.loc[df['total_import'].idxmax(), 'date'].strftime('%b %Y')} - {df['total_import'].max():,.1f} tonnes")
    print(f"Lowest month: {df.loc[df['total_import'].idxmin(), 'date'].strftime('%b %Y')} - {df['total_import'].min():,.1f} tonnes")
    print(f"Standard deviation: {df['total_import'].std():,.1f} tonnes")
    
    # Monthly breakdown
    print(f"\n📅 MONTHLY DATA:")
    for _, row in df.iterrows():
        print(f"  {row['date'].strftime('%b %Y')}: {row['total_import']:,.1f} tonnes")

if __name__ == "__main__":
    perform_simple_analysis()