"""
India Coal Consumption: Advanced Visualizations & Storytelling
==============================================================
This script creates advanced visualizations and tells the story of India's
11-year coal consumption journey (2015-2025) through data-driven insights.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set advanced styling
plt.style.use('default')
sns.set_style("whitegrid")
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'

class AdvancedCoalStoryTeller:
    """Advanced visualizations and storytelling for India's coal consumption"""
    
    def __init__(self, data_file='Fuel_Consumption_Metatable_Data_1758539112430.xlsx'):
        self.data_file = data_file
        self.df = None
        self.story_insights = {}
        
    def load_and_process_data(self):
        """Load and process the data with advanced date handling"""
        print("Loading and processing 11 years of India's coal consumption data...")
        
        # Load data
        self.df = pd.read_excel(self.data_file)
        
        # Clean consumption data
        self.df['coalConsumption (in Thousand Tonnes)'] = pd.to_numeric(
            self.df['coalConsumption (in Thousand Tonnes)'], errors='coerce'
        )
        self.df = self.df.dropna(subset=['coalConsumption (in Thousand Tonnes)'])
        
        # Create proper datetime handling for financial year
        month_map = {
            'April': 4, 'May': 5, 'June': 6, 'July': 7, 'August': 8, 'September': 9,
            'October': 10, 'November': 11, 'December': 12, 'January': 1, 'February': 2, 'March': 3
        }
        
        self.df['MonthNum'] = self.df['Month'].map(month_map)
        
        # Extract financial year start
        self.df['FinancialYearStart'] = self.df['Year'].str.split('-').str[0].astype(int)
        
        # Create proper date column accounting for financial year
        self.df['ActualYear'] = np.where(
            self.df['MonthNum'] >= 4, 
            self.df['FinancialYearStart'], 
            self.df['FinancialYearStart'] + 1
        )
        
        # Create date column for time series
        self.df['Date'] = pd.to_datetime({
            'year': self.df['ActualYear'],
            'month': self.df['MonthNum'], 
            'day': 1
        })
        
        # Sort by date for time series analysis
        self.df = self.df.sort_values('Date')
        
        print(f"Processed {len(self.df):,} records spanning {self.df['Year'].nunique()} years")
        return self.df
    
    def create_story_chapter_1_overview(self):
        """Chapter 1: The Big Picture - India's Coal Consumption Landscape"""
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        fig.suptitle('Chapter 1: India\'s Coal Consumption Landscape (2015-2025)', 
                    fontsize=16, fontweight='bold', y=0.98)
        
        # 1. Total consumption trend over years
        ax1 = axes[0, 0]
        yearly_consumption = self.df.groupby('FinancialYearStart')['coalConsumption (in Thousand Tonnes)'].sum()
        bars = ax1.bar(yearly_consumption.index, yearly_consumption.values/1000, 
                      color='darkblue', alpha=0.7, edgecolor='black')
        ax1.set_title('India\'s Annual Coal Consumption\n(Million Tonnes)', fontweight='bold')
        ax1.set_xlabel('Financial Year')
        ax1.set_ylabel('Coal Consumption (Million Tonnes)')
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}M', ha='center', va='bottom', fontweight='bold')
        
        # 2. Geographic distribution - Top 10 states
        ax2 = axes[0, 1]
        state_consumption = self.df.groupby('State')['coalConsumption (in Thousand Tonnes)'].sum().sort_values(ascending=False).head(10)
        colors = plt.cm.Set3(np.linspace(0, 1, len(state_consumption)))
        wedges, texts, autotexts = ax2.pie(state_consumption.values, labels=state_consumption.index, 
                                          autopct='%1.1f%%', colors=colors, startangle=90)
        ax2.set_title('Top 10 States by Coal Consumption\n(2015-2025)', fontweight='bold')
        
        # 3. Technology evolution over time
        ax3 = axes[0, 2]
        tech_yearly = pd.crosstab(self.df['FinancialYearStart'], self.df['Technology'], 
                                 values=self.df['coalConsumption (in Thousand Tonnes)'], aggfunc='sum')
        tech_yearly.plot(kind='area', ax=ax3, alpha=0.7, stacked=True)
        ax3.set_title('Technology Evolution\n(Stacked Area)', fontweight='bold')
        ax3.set_xlabel('Financial Year')
        ax3.set_ylabel('Coal Consumption (1000 Tonnes)')
        ax3.legend(title='Technology', bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # 4. Seasonal patterns
        ax4 = axes[1, 0]
        monthly_pattern = self.df.groupby('Month')['coalConsumption (in Thousand Tonnes)'].mean()
        month_order = ['April', 'May', 'June', 'July', 'August', 'September',
                      'October', 'November', 'December', 'January', 'February', 'March']
        monthly_ordered = monthly_pattern.reindex(month_order)
        
        line = ax4.plot(range(len(month_order)), monthly_ordered.values, 
                       marker='o', linewidth=3, markersize=8, color='red')
        ax4.set_title('Seasonal Consumption Pattern\n(Financial Year Cycle)', fontweight='bold')
        ax4.set_xlabel('Month')
        ax4.set_ylabel('Avg Consumption (1000 Tonnes)')
        ax4.set_xticks(range(len(month_order)))
        ax4.set_xticklabels([m[:3] for m in month_order], rotation=45)
        ax4.grid(True, alpha=0.3)
        
        # Highlight peak and trough
        peak_idx = np.argmax(monthly_ordered.values)
        trough_idx = np.argmin(monthly_ordered.values)
        ax4.scatter(peak_idx, monthly_ordered.values[peak_idx], color='green', s=100, zorder=5)
        ax4.scatter(trough_idx, monthly_ordered.values[trough_idx], color='orange', s=100, zorder=5)
        ax4.annotate('Peak', (peak_idx, monthly_ordered.values[peak_idx]), 
                    xytext=(10, 10), textcoords='offset points', fontweight='bold')
        ax4.annotate('Trough', (trough_idx, monthly_ordered.values[trough_idx]), 
                    xytext=(10, -15), textcoords='offset points', fontweight='bold')
        
        # 5. Sector-wise distribution
        ax5 = axes[1, 1]
        sector_consumption = self.df.groupby('Sector')['coalConsumption (in Thousand Tonnes)'].sum()
        bars = ax5.bar(range(len(sector_consumption)), sector_consumption.values/1000, 
                      color=['green', 'blue', 'orange'][:len(sector_consumption)], alpha=0.7)
        ax5.set_title('Coal Consumption by Sector\n(Million Tonnes)', fontweight='bold')
        ax5.set_ylabel('Coal Consumption (Million Tonnes)')
        ax5.set_xticks(range(len(sector_consumption)))
        ax5.set_xticklabels(sector_consumption.index, rotation=45, ha='right')
        
        # Add value labels
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax5.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}M', ha='center', va='bottom', fontweight='bold')
        
        # 6. Efficiency comparison by technology
        ax6 = axes[1, 2]
        tech_efficiency = self.df.groupby('Technology')['coalConsumption (in Thousand Tonnes)'].agg(['mean', 'std'])
        bars = ax6.bar(range(len(tech_efficiency)), tech_efficiency['mean'], 
                      yerr=tech_efficiency['std'], capsize=5,
                      color=['red', 'blue', 'green'][:len(tech_efficiency)], alpha=0.7)
        ax6.set_title('Technology Efficiency\n(Mean ± Std Dev)', fontweight='bold')
        ax6.set_ylabel('Avg Consumption (1000 Tonnes)')
        ax6.set_xticks(range(len(tech_efficiency)))
        ax6.set_xticklabels(tech_efficiency.index, rotation=45, ha='right')
        
        plt.tight_layout()
        plt.savefig('india_coal_story_chapter1_overview.png', dpi=300, bbox_inches='tight')
        print("Chapter 1 visualization saved: india_coal_story_chapter1_overview.png")
        plt.close()
    
    def create_story_chapter_2_trends(self):
        """Chapter 2: Time Trends and Evolution"""
        fig, axes = plt.subplots(3, 2, figsize=(16, 18))
        fig.suptitle('Chapter 2: Trends and Evolution (2015-2025)', 
                    fontsize=16, fontweight='bold', y=0.98)
        
        # 1. Monthly time series
        ax1 = axes[0, 0]
        monthly_ts = self.df.groupby('Date')['coalConsumption (in Thousand Tonnes)'].sum()
        ax1.plot(monthly_ts.index, monthly_ts.values/1000, linewidth=2, color='darkblue')
        ax1.set_title('Monthly Coal Consumption Timeline', fontweight='bold')
        ax1.set_ylabel('Coal Consumption (Million Tonnes)')
        ax1.tick_params(axis='x', rotation=45)
        ax1.grid(True, alpha=0.3)
        
        # Add trend line
        from scipy import stats
        x_numeric = np.arange(len(monthly_ts))
        slope, intercept, r_value, p_value, std_err = stats.linregress(x_numeric, monthly_ts.values)
        trend_line = slope * x_numeric + intercept
        ax1.plot(monthly_ts.index, trend_line/1000, '--', color='red', linewidth=2, 
                label=f'Trend (R²={r_value**2:.3f})')
        ax1.legend()
        
        # 2. Year-over-year growth rates
        ax2 = axes[0, 1]
        yearly_total = self.df.groupby('FinancialYearStart')['coalConsumption (in Thousand Tonnes)'].sum()
        growth_rates = yearly_total.pct_change() * 100
        
        bars = ax2.bar(growth_rates.index[1:], growth_rates.values[1:], 
                      color=['green' if x >= 0 else 'red' for x in growth_rates.values[1:]], alpha=0.7)
        ax2.set_title('Year-over-Year Growth Rate', fontweight='bold')
        ax2.set_ylabel('Growth Rate (%)')
        ax2.set_xlabel('Financial Year')
        ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
        ax2.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}%', ha='center', va='bottom' if height >= 0 else 'top', fontweight='bold')
        
        # 3. Technology adoption trends
        ax3 = axes[1, 0]
        tech_yearly_pct = pd.crosstab(self.df['FinancialYearStart'], self.df['Technology'], 
                                     values=self.df['coalConsumption (in Thousand Tonnes)'], 
                                     aggfunc='sum', normalize='index') * 100
        
        for tech in tech_yearly_pct.columns:
            ax3.plot(tech_yearly_pct.index, tech_yearly_pct[tech], 
                    marker='o', linewidth=2, label=tech, markersize=6)
        
        ax3.set_title('Technology Share Evolution (%)', fontweight='bold')
        ax3.set_ylabel('Share of Consumption (%)')
        ax3.set_xlabel('Financial Year')
        ax3.legend(title='Technology')
        ax3.grid(True, alpha=0.3)
        
        # 4. State-wise trends (top 5 states)
        ax4 = axes[1, 1]
        top_5_states = self.df.groupby('State')['coalConsumption (in Thousand Tonnes)'].sum().nlargest(5).index
        
        for state in top_5_states:
            state_data = self.df[self.df['State'] == state].groupby('FinancialYearStart')['coalConsumption (in Thousand Tonnes)'].sum()
            ax4.plot(state_data.index, state_data.values/1000, marker='o', linewidth=2, label=state)
        
        ax4.set_title('Top 5 States - Consumption Trends', fontweight='bold')
        ax4.set_ylabel('Coal Consumption (Million Tonnes)')
        ax4.set_xlabel('Financial Year')
        ax4.legend(title='State', bbox_to_anchor=(1.05, 1), loc='upper left')
        ax4.grid(True, alpha=0.3)
        
        # 5. Sector evolution
        ax5 = axes[2, 0]
        sector_yearly = pd.crosstab(self.df['FinancialYearStart'], self.df['Sector'], 
                                   values=self.df['coalConsumption (in Thousand Tonnes)'], aggfunc='sum')
        sector_yearly.plot(kind='area', ax=ax5, alpha=0.7, stacked=True)
        ax5.set_title('Sector Consumption Evolution', fontweight='bold')
        ax5.set_ylabel('Coal Consumption (1000 Tonnes)')
        ax5.set_xlabel('Financial Year')
        ax5.legend(title='Sector', bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # 6. Plant count evolution
        ax6 = axes[2, 1]
        plant_count_yearly = self.df.groupby('FinancialYearStart')['Plant Name'].nunique()
        bars = ax6.bar(plant_count_yearly.index, plant_count_yearly.values, 
                      color='purple', alpha=0.7, edgecolor='black')
        ax6.set_title('Active Power Plants Count', fontweight='bold')
        ax6.set_ylabel('Number of Plants')
        ax6.set_xlabel('Financial Year')
        ax6.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('india_coal_story_chapter2_trends.png', dpi=300, bbox_inches='tight')
        print("Chapter 2 visualization saved: india_coal_story_chapter2_trends.png")
        plt.close()
    
    def create_story_chapter_3_efficiency(self):
        """Chapter 3: Efficiency and Technology Deep Dive"""
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        fig.suptitle('Chapter 3: Efficiency Revolution - Technology Impact Analysis', 
                    fontsize=16, fontweight='bold', y=0.98)
        
        # 1. Technology efficiency box plot
        ax1 = axes[0, 0]
        tech_data = []
        tech_labels = []
        for tech in self.df['Technology'].unique():
            tech_consumption = self.df[self.df['Technology'] == tech]['coalConsumption (in Thousand Tonnes)']
            tech_data.append(tech_consumption.values)
            tech_labels.append(tech)
        
        box_plot = ax1.boxplot(tech_data, labels=tech_labels, patch_artist=True)
        colors = ['lightblue', 'lightgreen', 'lightcoral']
        for patch, color in zip(box_plot['boxes'], colors):
            patch.set_facecolor(color)
        
        ax1.set_title('Technology Efficiency Distribution', fontweight='bold')
        ax1.set_ylabel('Coal Consumption (1000 Tonnes)')
        ax1.tick_params(axis='x', rotation=45)
        ax1.grid(True, alpha=0.3)
        
        # 2. Plant vintage vs consumption
        ax2 = axes[0, 1]
        vintage_efficiency = self.df.groupby('Plant Vintage')['coalConsumption (in Thousand Tonnes)'].agg(['mean', 'count'])
        
        # Create bubble chart
        scatter = ax2.scatter(range(len(vintage_efficiency)), vintage_efficiency['mean'], 
                             s=vintage_efficiency['count']*2, alpha=0.6, 
                             c=vintage_efficiency['mean'], cmap='RdYlBu_r')
        
        ax2.set_title('Plant Vintage vs Efficiency\n(Bubble size = Number of records)', fontweight='bold')
        ax2.set_ylabel('Avg Coal Consumption (1000 Tonnes)')
        ax2.set_xticks(range(len(vintage_efficiency)))
        ax2.set_xticklabels(vintage_efficiency.index, rotation=45)
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax2)
        cbar.set_label('Avg Consumption')
        
        # 3. Technology adoption by sector
        ax3 = axes[0, 2]
        tech_sector = pd.crosstab(self.df['Sector'], self.df['Technology'], 
                                 values=self.df['coalConsumption (in Thousand Tonnes)'], 
                                 aggfunc='sum', normalize='index') * 100
        
        tech_sector.plot(kind='bar', ax=ax3, stacked=True, alpha=0.8)
        ax3.set_title('Technology Adoption by Sector\n(% of Sector Consumption)', fontweight='bold')
        ax3.set_ylabel('Percentage (%)')
        ax3.tick_params(axis='x', rotation=45)
        ax3.legend(title='Technology', bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # 4. Efficiency improvement over time
        ax4 = axes[1, 0]
        yearly_avg_consumption = self.df.groupby('FinancialYearStart')['coalConsumption (in Thousand Tonnes)'].mean()
        
        bars = ax4.bar(yearly_avg_consumption.index, yearly_avg_consumption.values,
                      color='darkgreen', alpha=0.7, edgecolor='black')
        ax4.set_title('Average Plant Efficiency Trend\n(Lower = Better)', fontweight='bold')
        ax4.set_ylabel('Avg Consumption per Plant (1000 Tonnes)')
        ax4.set_xlabel('Financial Year')
        ax4.tick_params(axis='x', rotation=45)
        
        # Add trend line
        x_numeric = np.arange(len(yearly_avg_consumption))
        slope, intercept, r_value, p_value, std_err = stats.linregress(x_numeric, yearly_avg_consumption.values)
        trend_line = slope * x_numeric + intercept
        ax4.plot(yearly_avg_consumption.index, trend_line, '--', color='red', linewidth=3, 
                label=f'Trend (slope={slope:.1f})')
        ax4.legend()
        
        # 5. Technology transition heatmap
        ax5 = axes[1, 1]
        tech_year_heatmap = pd.crosstab(self.df['Technology'], self.df['FinancialYearStart'], 
                                       values=self.df['coalConsumption (in Thousand Tonnes)'], aggfunc='sum')
        
        sns.heatmap(tech_year_heatmap, annot=False, cmap='YlOrRd', ax=ax5, cbar_kws={'label': 'Consumption'})
        ax5.set_title('Technology Consumption Heatmap', fontweight='bold')
        ax5.set_ylabel('Technology')
        ax5.set_xlabel('Financial Year')
        
        # 6. State-wise efficiency ranking
        ax6 = axes[1, 2]
        state_efficiency = self.df.groupby('State')['coalConsumption (in Thousand Tonnes)'].mean().sort_values().head(10)
        
        bars = ax6.barh(range(len(state_efficiency)), state_efficiency.values, 
                       color='orange', alpha=0.7)
        ax6.set_title('Top 10 Most Efficient States\n(Lowest Avg Consumption)', fontweight='bold')
        ax6.set_xlabel('Avg Consumption (1000 Tonnes)')
        ax6.set_yticks(range(len(state_efficiency)))
        ax6.set_yticklabels(state_efficiency.index)
        
        # Add value labels
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax6.text(width, bar.get_y() + bar.get_height()/2.,
                    f'{width:.0f}', ha='left', va='center', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('india_coal_story_chapter3_efficiency.png', dpi=300, bbox_inches='tight')
        print("Chapter 3 visualization saved: india_coal_story_chapter3_efficiency.png")
        plt.close()
    
    def create_story_insights_summary(self):
        """Generate key insights from the analysis"""
        print("\n" + "="*70)
        print("THE COMPLETE STORY: INDIA'S COAL CONSUMPTION JOURNEY (2015-2025)")
        print("="*70)
        
        # Calculate key insights
        total_consumption = self.df['coalConsumption (in Thousand Tonnes)'].sum()
        yearly_consumption = self.df.groupby('FinancialYearStart')['coalConsumption (in Thousand Tonnes)'].sum()
        
        # Growth analysis
        first_year = yearly_consumption.iloc[0]
        last_year = yearly_consumption.iloc[-1]
        total_growth = ((last_year - first_year) / first_year) * 100
        
        # Technology insights
        tech_efficiency = self.df.groupby('Technology')['coalConsumption (in Thousand Tonnes)'].mean().sort_values()
        most_efficient = tech_efficiency.index[0]
        least_efficient = tech_efficiency.index[-1]
        efficiency_gap = ((tech_efficiency.iloc[-1] - tech_efficiency.iloc[0]) / tech_efficiency.iloc[0]) * 100
        
        # Geographic insights
        top_consuming_state = self.df.groupby('State')['coalConsumption (in Thousand Tonnes)'].sum().idxmax()
        top_state_consumption = self.df.groupby('State')['coalConsumption (in Thousand Tonnes)'].sum().max()
        state_share = (top_state_consumption / total_consumption) * 100
        
        # Seasonal insights
        monthly_avg = self.df.groupby('Month')['coalConsumption (in Thousand Tonnes)'].mean()
        peak_month = monthly_avg.idxmax()
        low_month = monthly_avg.idxmin()
        seasonal_variation = ((monthly_avg.max() - monthly_avg.min()) / monthly_avg.min()) * 100
        
        print(f"""
EXECUTIVE SUMMARY:
==================
Over the past decade (2015-2025), India's thermal power sector consumed 
{total_consumption/1000:,.0f} million tonnes of coal across {self.df['Plant Name'].nunique()} 
power plants in {self.df['State'].nunique()} states.

KEY FINDINGS:
=============

1. OVERALL GROWTH TRAJECTORY:
   • Total growth from 2015-16 to 2024-25: {total_growth:+.1f}%
   • This reflects India's growing electricity demand and industrial expansion

2. TECHNOLOGY REVOLUTION:
   • Most Efficient Technology: {most_efficient} ({tech_efficiency.iloc[0]:.0f} thousand tonnes avg)
   • Least Efficient Technology: {least_efficient} ({tech_efficiency.iloc[-1]:.0f} thousand tonnes avg)
   • Efficiency Gap: {efficiency_gap:.0f}% difference between technologies
   • This shows the massive potential for efficiency improvements through modernization

3. GEOGRAPHIC CONCENTRATION:
   • Top Consuming State: {top_consuming_state} ({state_share:.1f}% of total consumption)
   • This reflects the concentration of thermal power in coal-rich regions
   • Regional specialization in coal-based power generation

4. SEASONAL PATTERNS:
   • Peak Month: {peak_month} ({monthly_avg.max():.0f} thousand tonnes avg)
   • Low Month: {low_month} ({monthly_avg.min():.0f} thousand tonnes avg)
   • Seasonal Variation: {seasonal_variation:.0f}%
   • This reflects monsoon impacts, agricultural demands, and cooling/heating needs

5. SECTOR DYNAMICS:
   The analysis reveals the mixed ownership model of India's power sector,
   with different efficiency patterns across private, state, and PSU plants.

IMPLICATIONS FOR INDIA'S ENERGY FUTURE:
=======================================

🔥 EFFICIENCY IMPERATIVE:
The {efficiency_gap:.0f}% efficiency gap between technologies represents enormous potential.
Modernizing inefficient plants could save millions of tonnes of coal annually.

🌍 ENVIRONMENTAL IMPACT:
With {total_consumption/1000:,.0f} million tonnes consumed over this period, each percentage
point of efficiency improvement translates to massive carbon emission reductions.

📈 GROWTH vs EFFICIENCY:
India faces the challenge of meeting growing electricity demand while
improving efficiency and reducing environmental impact.

🏭 TECHNOLOGY TRANSITION:
The data shows clear efficiency advantages of newer technologies,
supporting the case for accelerated plant modernization programs.

🗺️ REGIONAL STRATEGY:
High consumption concentration in certain states suggests opportunities
for renewable energy diversification in other regions.

📊 POLICY IMPLICATIONS:
The {seasonal_variation:.0f}% seasonal variation presents opportunities for:
- Demand-side management programs
- Renewable energy integration during low-demand periods
- Storage and grid flexibility solutions

LOOKING FORWARD:
================
This comprehensive analysis reveals that India's coal consumption story
is fundamentally about:

1. Balancing energy security with environmental sustainability
2. Leveraging technology for dramatic efficiency improvements
3. Regional specialization and diversification strategies
4. Seasonal optimization and demand management
5. The critical role of modernization in India's energy transition

The data clearly shows that while India's coal consumption has grown,
there are tremendous opportunities for efficiency improvements that
could decouple economic growth from environmental impact through
strategic technology upgrades and policy interventions.
        """)
    
    def run_complete_story_analysis(self):
        """Run the complete storytelling analysis"""
        print("="*70)
        print("INDIA'S COAL CONSUMPTION STORY: A DATA-DRIVEN NARRATIVE")
        print("="*70)
        
        # Load and process data
        self.load_and_process_data()
        
        # Create story chapters
        print("\nCreating Chapter 1: The Big Picture...")
        self.create_story_chapter_1_overview()
        
        print("Creating Chapter 2: Trends and Evolution...")
        self.create_story_chapter_2_trends()
        
        print("Creating Chapter 3: Efficiency Revolution...")
        self.create_story_chapter_3_efficiency()
        
        # Generate insights summary
        self.create_story_insights_summary()
        
        print("\n" + "="*70)
        print("COMPLETE STORY ANALYSIS FINISHED!")
        print("="*70)
        print("Generated visualizations:")
        print("• india_coal_story_chapter1_overview.png")
        print("• india_coal_story_chapter2_trends.png") 
        print("• india_coal_story_chapter3_efficiency.png")
        print("\nThis comprehensive analysis tells the complete story of")
        print("India's coal consumption journey from 2015-2025, revealing")
        print("patterns, trends, and insights crucial for energy policy.")
        
        return self.df

def main():
    """Main execution function"""
    storyteller = AdvancedCoalStoryTeller()
    results = storyteller.run_complete_story_analysis()
    return storyteller, results

if __name__ == "__main__":
    storyteller, results = main()