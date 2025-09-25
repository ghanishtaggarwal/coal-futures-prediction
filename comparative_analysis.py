"""
Coal Import Comparative Analysis
===============================
Compares different periods and identifies patterns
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
def perform_comparative_analysis():
    """Perform comparative analysis"""
    df = load_coal_data()
    
    if df.empty:
        print("No data to analyze")
        return
    
    print(f"Loaded data for {len(df)} months")
    
    # Create comparison plots
    fig = plt.figure(figsize=(16, 12))
    
    # Plot 1: Year-over-year comparison
    ax1 = plt.subplot(2, 3, 1)
    years = df['year'].unique()
    if len(years) > 1:
        for year in sorted(years):
            year_data = df[df['year'] == year]
            ax1.plot(year_data['month'], year_data['total_import'], 
                    'o-', label=str(year), linewidth=2, markersize=6)
        ax1.set_title('Year-over-Year Comparison', fontweight='bold')
        ax1.set_xlabel('Month')
        ax1.set_ylabel('Imports (Tonnes)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_xticks(range(1, 13))
    else:
        ax1.text(0.5, 0.5, f'Only {years[0]} data\navailable', 
                ha='center', va='center', transform=ax1.transAxes)
        ax1.set_title('Year-over-Year Comparison', fontweight='bold')
    
    # Plot 2: Quarterly comparison
    ax2 = plt.subplot(2, 3, 2)
    quarterly_data = df.groupby(['year', 'quarter'])['total_import'].sum().reset_index()
    if len(quarterly_data) > 1:
        quarters = quarterly_data['quarter'].unique()
        years = quarterly_data['year'].unique()
        
        if len(years) > 1:
            for year in sorted(years):
                year_q_data = quarterly_data[quarterly_data['year'] == year]
                ax2.bar([f"{q}\n{year}" for q in year_q_data['quarter']], 
                       year_q_data['total_import'], alpha=0.7, label=str(year))
        else:
            ax2.bar(quarterly_data['quarter'], quarterly_data['total_import'], 
                   alpha=0.7, color='steelblue')
        
        ax2.set_title('Quarterly Comparison', fontweight='bold')
        ax2.set_ylabel('Imports (Tonnes)')
        ax2.tick_params(axis='x', rotation=45)
        ax2.grid(True, alpha=0.3)
        if len(years) > 1:
            ax2.legend()
    
    # Plot 3: Half-yearly comparison
    ax3 = plt.subplot(2, 3, 3)
    half_yearly_data = df.groupby(['year', 'half_year'])['total_import'].sum().reset_index()
    if len(half_yearly_data) > 1:
        years = half_yearly_data['year'].unique()
        if len(years) > 1:
            h1_data = half_yearly_data[half_yearly_data['half_year'] == 'H1']
            h2_data = half_yearly_data[half_yearly_data['half_year'] == 'H2']
            
            x_pos = np.arange(len(years))
            width = 0.35
            
            ax3.bar(x_pos - width/2, h1_data['total_import'] if not h1_data.empty else [], 
                   width, label='H1', alpha=0.7)
            ax3.bar(x_pos + width/2, h2_data['total_import'] if not h2_data.empty else [], 
                   width, label='H2', alpha=0.7)
            
            ax3.set_title('Half-Yearly Comparison', fontweight='bold')
            ax3.set_ylabel('Imports (Tonnes)')
            ax3.set_xlabel('Year')
            ax3.set_xticks(x_pos)
            ax3.set_xticklabels(years)
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        else:
            ax3.bar(half_yearly_data['half_year'], half_yearly_data['total_import'], 
                   alpha=0.7, color='orange')
            ax3.set_title('Half-Yearly Comparison', fontweight='bold')
            ax3.set_ylabel('Imports (Tonnes)')
    
    # Plot 4: Period performance ranking
    ax4 = plt.subplot(2, 3, 4)
    monthly_avg = df.groupby('month')['total_import'].mean().sort_values(ascending=False)
    month_names = [datetime(2024, m, 1).strftime('%b') for m in monthly_avg.index]
    
    bars = ax4.bar(month_names, monthly_avg.values, alpha=0.7, 
                   color=plt.cm.viridis(np.linspace(0, 1, len(monthly_avg))))
    ax4.set_title('Monthly Performance Ranking', fontweight='bold')
    ax4.set_ylabel('Average Imports (Tonnes)')
    ax4.tick_params(axis='x', rotation=45)
    ax4.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars, monthly_avg.values):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{value:,.0f}', ha='center', va='bottom', fontsize=8)
    
    # Plot 5: Percentage change analysis
    ax5 = plt.subplot(2, 3, 5)
    df_sorted = df.sort_values('date')
    df_sorted['pct_change'] = df_sorted['total_import'].pct_change() * 100
    
    colors = ['green' if x >= 0 else 'red' for x in df_sorted['pct_change'].fillna(0)]
    ax5.bar(range(len(df_sorted)), df_sorted['pct_change'].fillna(0), 
           color=colors, alpha=0.7)
    ax5.axhline(y=0, color='black', linestyle='-', alpha=0.7)
    ax5.set_title('Month-to-Month Change (%)', fontweight='bold')
    ax5.set_ylabel('Change (%)')
    ax5.set_xlabel('Time Period')
    ax5.grid(True, alpha=0.3)
    
    # Plot 6: Cumulative comparison
    ax6 = plt.subplot(2, 3, 6)
    years = df['year'].unique()
    if len(years) > 1:
        for year in sorted(years):
            year_data = df[df['year'] == year].sort_values('month')
            cumulative = year_data['total_import'].cumsum()
            ax6.plot(year_data['month'], cumulative, 'o-', 
                    label=str(year), linewidth=2, markersize=6)
        ax6.set_title('Cumulative Imports Comparison', fontweight='bold')
        ax6.set_xlabel('Month')
        ax6.set_ylabel('Cumulative Imports (Tonnes)')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        ax6.set_xticks(range(1, 13))
    else:
        # Single year cumulative
        df_sorted = df.sort_values('date')
        cumulative = df_sorted['total_import'].cumsum()
        ax6.plot(range(len(df_sorted)), cumulative, 'o-', linewidth=2, markersize=6)
        ax6.set_title('Cumulative Imports', fontweight='bold')
        ax6.set_ylabel('Cumulative Imports (Tonnes)')
        ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('coal_comparative_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print comparative summary
    print(f"\nComparative Analysis Results:")
    print("="*40)
    
    # Year comparison
    years = df['year'].unique()
    if len(years) > 1:
        print(f"Year Comparison:")
        for year in sorted(years):
            year_total = df[df['year'] == year]['total_import'].sum()
            year_avg = df[df['year'] == year]['total_import'].mean()
            print(f"  {year}: Total = {year_total:,.0f}, Average = {year_avg:,.0f} tonnes/month")
    
    # Best and worst periods
    print(f"\nBest and Worst Months:")
    best_month = df.loc[df['total_import'].idxmax()]
    worst_month = df.loc[df['total_import'].idxmin()]
    print(f"  Best: {best_month['date'].strftime('%b %Y')} - {best_month['total_import']:,.0f} tonnes")
    print(f"  Worst: {worst_month['date'].strftime('%b %Y')} - {worst_month['total_import']:,.0f} tonnes")
    
    # Quarterly averages
    quarterly_avg = df.groupby('quarter')['total_import'].mean().sort_values(ascending=False)
    print(f"\nQuarterly Averages (best to worst):")
    for quarter, avg in quarterly_avg.items():
        print(f"  {quarter}: {avg:,.0f} tonnes")

if __name__ == "__main__":
    perform_comparative_analysis()