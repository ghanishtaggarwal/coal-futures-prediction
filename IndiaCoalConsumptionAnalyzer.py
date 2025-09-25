"""
India Coal Consumption Analysis: A Comprehensive Story
=====================================================
This script analyzes thermal power plant coal consumption data across India
to reveal patterns, trends, and insights about the country's energy landscape.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('default')
sns.set_palette("husl")

class IndiaCoalConsumptionAnalyzer:
    """
    Comprehensive analyzer for India's coal consumption patterns
    """
    
    def __init__(self, data_file='Fuel_Consumption_Metatable_Data_1758539112430.xlsx'):
        """Initialize the analyzer with the coal consumption data"""
        self.data_file = data_file
        self.df = None
        self.processed_df = None
        
    def load_and_prepare_data(self):
        """Load and prepare the coal consumption data"""
        print("="*70)
        print("INDIA COAL CONSUMPTION ANALYSIS")
        print("Unveiling the Story of Thermal Power Generation")
        print("="*70)
        
        # Load the Excel file
        print("Loading coal consumption data...")
        self.df = pd.read_excel(self.data_file)
        
        # Display basic info about the dataset
        print(f"\nDataset Overview:")
        print(f"Total Records: {len(self.df):,}")
        print(f"Time Period: {self.df['Year'].unique()}")
        print(f"Columns: {list(self.df.columns)}")
        
        # Clean and prepare data
        print("\nPreparing data for analysis...")
        
        # Create a copy for processing
        self.processed_df = self.df.copy()
        
        # Convert consumption to numeric
        self.processed_df['coalConsumption (in Thousand Tonnes)'] = pd.to_numeric(
            self.processed_df['coalConsumption (in Thousand Tonnes)'], errors='coerce'
        )
        
        # Remove any rows with missing consumption data
        initial_rows = len(self.processed_df)
        self.processed_df = self.processed_df.dropna(subset=['coalConsumption (in Thousand Tonnes)'])
        final_rows = len(self.processed_df)
        
        print(f"Cleaned dataset: {final_rows:,} records (removed {initial_rows-final_rows} invalid entries)")
        
        # Create date column for time series analysis
        month_map = {
            'April': 4, 'May': 5, 'June': 6, 'July': 7, 'August': 8, 
            'September': 9, 'October': 10, 'November': 11, 'December': 12,
            'January': 1, 'February': 2, 'March': 3
        }
        
        self.processed_df['MonthNum'] = self.processed_df['Month'].map(month_map)
        self.processed_df['YearNum'] = self.processed_df['Year'].str[:4].astype(int)
        
        # Adjust year for April-March financial year
        self.processed_df['FinancialYear'] = np.where(
            self.processed_df['MonthNum'] >= 4, 
            self.processed_df['YearNum'], 
            self.processed_df['YearNum'] - 1
        )
        
        return self.processed_df
    
    def generate_summary_statistics(self):
        """Generate comprehensive summary statistics"""
        print("\n" + "="*60)
        print("SUMMARY STATISTICS - THE BIG PICTURE")
        print("="*60)
        
        df = self.processed_df
        consumption_col = 'coalConsumption (in Thousand Tonnes)'
        
        # Overall consumption statistics
        total_consumption = df[consumption_col].sum()
        avg_monthly_consumption = df[consumption_col].mean()
        max_monthly_consumption = df[consumption_col].max()
        min_monthly_consumption = df[consumption_col].min()
        
        print(f"\nOVERALL COAL CONSUMPTION:")
        print(f"• Total Coal Consumed: {total_consumption:,.0f} thousand tonnes")
        print(f"• Average Monthly Plant Consumption: {avg_monthly_consumption:.1f} thousand tonnes")
        print(f"• Highest Monthly Plant Consumption: {max_monthly_consumption:.1f} thousand tonnes")
        print(f"• Lowest Monthly Plant Consumption: {min_monthly_consumption:.1f} thousand tonnes")
        
        # Geographic distribution
        state_consumption = df.groupby('State')[consumption_col].agg(['sum', 'count', 'mean']).round(1)
        state_consumption.columns = ['Total_Consumption', 'Number_of_Records', 'Avg_Monthly_Consumption']
        state_consumption = state_consumption.sort_values('Total_Consumption', ascending=False)
        
        print(f"\nGEOGRAPHIC DISTRIBUTION:")
        print(f"• Number of States: {len(df['State'].unique())}")
        print(f"• Top 5 Coal Consuming States:")
        for i, (state, data) in enumerate(state_consumption.head().iterrows(), 1):
            print(f"  {i}. {state}: {data['Total_Consumption']:,.0f} thousand tonnes")
        
        # Technology breakdown
        tech_consumption = df.groupby('Technology')[consumption_col].agg(['sum', 'count', 'mean']).round(1)
        tech_consumption.columns = ['Total_Consumption', 'Number_of_Records', 'Avg_Monthly_Consumption']
        tech_consumption = tech_consumption.sort_values('Total_Consumption', ascending=False)
        
        print(f"\nTECHNOLOGY BREAKDOWN:")
        for tech, data in tech_consumption.iterrows():
            percentage = (data['Total_Consumption'] / total_consumption) * 100
            print(f"• {tech}: {data['Total_Consumption']:,.0f} thousand tonnes ({percentage:.1f}%)")
        
        # Sector analysis
        sector_consumption = df.groupby('Sector')[consumption_col].agg(['sum', 'count', 'mean']).round(1)
        sector_consumption.columns = ['Total_Consumption', 'Number_of_Records', 'Avg_Monthly_Consumption']
        sector_consumption = sector_consumption.sort_values('Total_Consumption', ascending=False)
        
        print(f"\nSECTOR ANALYSIS:")
        for sector, data in sector_consumption.iterrows():
            percentage = (data['Total_Consumption'] / total_consumption) * 100
            print(f"• {sector}: {data['Total_Consumption']:,.0f} thousand tonnes ({percentage:.1f}%)")
        
        # Plant vintage analysis
        vintage_consumption = df.groupby('Plant Vintage')[consumption_col].agg(['sum', 'count', 'mean']).round(1)
        vintage_consumption.columns = ['Total_Consumption', 'Number_of_Records', 'Avg_Monthly_Consumption']
        vintage_consumption = vintage_consumption.sort_values('Total_Consumption', ascending=False)
        
        print(f"\nPLANT VINTAGE ANALYSIS:")
        for vintage, data in vintage_consumption.iterrows():
            percentage = (data['Total_Consumption'] / total_consumption) * 100
            print(f"• {vintage}: {data['Total_Consumption']:,.0f} thousand tonnes ({percentage:.1f}%)")
            
        return {
            'state_consumption': state_consumption,
            'tech_consumption': tech_consumption,
            'sector_consumption': sector_consumption,
            'vintage_consumption': vintage_consumption
        }
    
    def analyze_temporal_patterns(self):
        """Analyze temporal consumption patterns"""
        print("\n" + "="*60)
        print("TEMPORAL PATTERNS - SEASONAL AND YEARLY TRENDS")
        print("="*60)
        
        df = self.processed_df
        consumption_col = 'coalConsumption (in Thousand Tonnes)'
        
        # Monthly patterns
        monthly_consumption = df.groupby('Month')[consumption_col].agg(['mean', 'sum', 'count']).round(1)
        monthly_consumption.columns = ['Avg_Consumption', 'Total_Consumption', 'Records']
        
        # Reorder months to follow calendar year
        month_order = ['January', 'February', 'March', 'April', 'May', 'June',
                      'July', 'August', 'September', 'October', 'November', 'December']
        monthly_consumption = monthly_consumption.reindex([m for m in month_order if m in monthly_consumption.index])
        
        print("\nMONTHLY CONSUMPTION PATTERNS:")
        print("(Following the Indian Financial Year: April-March)")
        for month, data in monthly_consumption.iterrows():
            print(f"• {month}: {data['Avg_Consumption']:.1f} thousand tonnes (avg per plant)")
        
        # Identify peak and low consumption months
        peak_month = monthly_consumption['Avg_Consumption'].idxmax()
        low_month = monthly_consumption['Avg_Consumption'].idxmin()
        print(f"\n• Peak Consumption Month: {peak_month} ({monthly_consumption.loc[peak_month, 'Avg_Consumption']:.1f})")
        print(f"• Lowest Consumption Month: {low_month} ({monthly_consumption.loc[low_month, 'Avg_Consumption']:.1f})")
        
        # Yearly comparison (if multiple years available)
        if len(df['FinancialYear'].unique()) > 1:
            yearly_consumption = df.groupby('FinancialYear')[consumption_col].agg(['mean', 'sum', 'count']).round(1)
            yearly_consumption.columns = ['Avg_Consumption', 'Total_Consumption', 'Records']
            
            print(f"\nYEARLY COMPARISON:")
            for year, data in yearly_consumption.iterrows():
                print(f"• FY {year}-{year+1}: {data['Total_Consumption']:,.0f} thousand tonnes total")
                
            # Calculate year-over-year change if applicable
            if len(yearly_consumption) == 2:
                years = sorted(yearly_consumption.index)
                change = yearly_consumption.loc[years[1], 'Total_Consumption'] - yearly_consumption.loc[years[0], 'Total_Consumption']
                change_pct = (change / yearly_consumption.loc[years[0], 'Total_Consumption']) * 100
                print(f"• Year-over-Year Change: {change:+,.0f} thousand tonnes ({change_pct:+.1f}%)")
        
        return monthly_consumption
    
    def analyze_efficiency_patterns(self):
        """Analyze efficiency patterns by technology and vintage"""
        print("\n" + "="*60)
        print("EFFICIENCY ANALYSIS - TECHNOLOGY AND VINTAGE IMPACT")
        print("="*60)
        
        df = self.processed_df
        consumption_col = 'coalConsumption (in Thousand Tonnes)'
        
        # Technology efficiency analysis
        tech_efficiency = df.groupby('Technology')[consumption_col].agg(['mean', 'median', 'std']).round(2)
        tech_efficiency.columns = ['Mean_Consumption', 'Median_Consumption', 'Std_Deviation']
        tech_efficiency = tech_efficiency.sort_values('Mean_Consumption', ascending=True)
        
        print("TECHNOLOGY EFFICIENCY RANKING (Lower consumption = Higher efficiency):")
        for i, (tech, data) in enumerate(tech_efficiency.iterrows(), 1):
            print(f"{i}. {tech}:")
            print(f"   • Average: {data['Mean_Consumption']:.1f} thousand tonnes/month")
            print(f"   • Median: {data['Median_Consumption']:.1f} thousand tonnes/month")
            print(f"   • Variability (Std Dev): {data['Std_Deviation']:.1f}")
        
        # Plant vintage efficiency analysis
        vintage_efficiency = df.groupby('Plant Vintage')[consumption_col].agg(['mean', 'median', 'count']).round(2)
        vintage_efficiency.columns = ['Mean_Consumption', 'Median_Consumption', 'Plant_Count']
        vintage_efficiency = vintage_efficiency.sort_values('Mean_Consumption', ascending=True)
        
        print(f"\nPLANT VINTAGE EFFICIENCY ANALYSIS:")
        for vintage, data in vintage_efficiency.iterrows():
            print(f"• {vintage}:")
            print(f"   • Average: {data['Mean_Consumption']:.1f} thousand tonnes/month")
            print(f"   • Number of plants: {data['Plant_Count']:.0f}")
        
        # Combined technology-vintage analysis
        tech_vintage_analysis = df.groupby(['Technology', 'Plant Vintage'])[consumption_col].agg(['mean', 'count']).round(2)
        tech_vintage_analysis.columns = ['Mean_Consumption', 'Count']
        
        print(f"\nTECHNOLOGY-VINTAGE COMBINATIONS (Top efficiency combinations):")
        top_combinations = tech_vintage_analysis.sort_values('Mean_Consumption').head(10)
        for i, ((tech, vintage), data) in enumerate(top_combinations.iterrows(), 1):
            print(f"{i}. {tech} + {vintage}: {data['Mean_Consumption']:.1f} thousand tonnes/month")
        
        return tech_efficiency, vintage_efficiency
    
    def create_comprehensive_visualizations(self):
        """Create comprehensive visualizations of the coal consumption story"""
        print("\n" + "="*60)
        print("GENERATING COMPREHENSIVE VISUALIZATIONS")
        print("="*60)
        
        df = self.processed_df
        consumption_col = 'coalConsumption (in Thousand Tonnes)'
        
        # Create a large figure with multiple subplots
        fig = plt.figure(figsize=(24, 16))
        fig.suptitle('India Coal Consumption Analysis: The Complete Story', fontsize=20, fontweight='bold')
        
        # 1. State-wise consumption (Top 15)
        ax1 = plt.subplot(3, 4, 1)
        state_consumption = df.groupby('State')[consumption_col].sum().sort_values(ascending=False).head(15)
        state_consumption.plot(kind='bar', ax=ax1, color='darkblue', alpha=0.7)
        ax1.set_title('Top 15 States by Coal Consumption', fontweight='bold')
        ax1.set_ylabel('Coal Consumption (1000 tonnes)')
        ax1.tick_params(axis='x', rotation=45)
        
        # 2. Monthly consumption patterns
        ax2 = plt.subplot(3, 4, 2)
        month_order = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                      'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        monthly_avg = df.groupby('Month')[consumption_col].mean()
        month_mapping = {'January': 'Jan', 'February': 'Feb', 'March': 'Mar', 'April': 'Apr',
                        'May': 'May', 'June': 'Jun', 'July': 'Jul', 'August': 'Aug',
                        'September': 'Sep', 'October': 'Oct', 'November': 'Nov', 'December': 'Dec'}
        
        monthly_data = []
        month_labels = []
        for full_month, short_month in month_mapping.items():
            if full_month in monthly_avg.index:
                monthly_data.append(monthly_avg[full_month])
                month_labels.append(short_month)
        
        ax2.plot(month_labels, monthly_data, marker='o', linewidth=2, markersize=6, color='red')
        ax2.set_title('Seasonal Consumption Patterns', fontweight='bold')
        ax2.set_ylabel('Avg Consumption (1000 tonnes)')
        ax2.tick_params(axis='x', rotation=45)
        ax2.grid(True, alpha=0.3)
        
        # 3. Technology distribution
        ax3 = plt.subplot(3, 4, 3)
        tech_distribution = df.groupby('Technology')[consumption_col].sum()
        colors = ['#FF9999', '#66B2FF', '#99FF99', '#FFCC99', '#FF99CC']
        wedges, texts, autotexts = ax3.pie(tech_distribution.values, labels=tech_distribution.index, 
                                          autopct='%1.1f%%', colors=colors)
        ax3.set_title('Technology Distribution', fontweight='bold')
        
        # 4. Sector analysis
        ax4 = plt.subplot(3, 4, 4)
        sector_consumption = df.groupby('Sector')[consumption_col].sum().sort_values(ascending=True)
        sector_consumption.plot(kind='barh', ax=ax4, color='green', alpha=0.7)
        ax4.set_title('Coal Consumption by Sector', fontweight='bold')
        ax4.set_xlabel('Coal Consumption (1000 tonnes)')
        
        # 5. Plant vintage efficiency
        ax5 = plt.subplot(3, 4, 5)
        vintage_efficiency = df.groupby('Plant Vintage')[consumption_col].mean().sort_values()
        vintage_efficiency.plot(kind='bar', ax=ax5, color='orange', alpha=0.7)
        ax5.set_title('Average Efficiency by Plant Vintage', fontweight='bold')
        ax5.set_ylabel('Avg Consumption (1000 tonnes)')
        ax5.tick_params(axis='x', rotation=45)
        
        # 6. Technology efficiency comparison
        ax6 = plt.subplot(3, 4, 6)
        tech_efficiency = df.groupby('Technology')[consumption_col].mean().sort_values()
        tech_efficiency.plot(kind='bar', ax=ax6, color='purple', alpha=0.7)
        ax6.set_title('Technology Efficiency Comparison', fontweight='bold')
        ax6.set_ylabel('Avg Consumption (1000 tonnes)')
        ax6.tick_params(axis='x', rotation=45)
        
        # 7. Consumption distribution histogram
        ax7 = plt.subplot(3, 4, 7)
        ax7.hist(df[consumption_col], bins=50, alpha=0.7, color='brown', edgecolor='black')
        ax7.set_title('Coal Consumption Distribution', fontweight='bold')
        ax7.set_xlabel('Monthly Consumption (1000 tonnes)')
        ax7.set_ylabel('Frequency')
        ax7.axvline(df[consumption_col].mean(), color='red', linestyle='--', linewidth=2, label='Mean')
        ax7.legend()
        
        # 8. State-wise plant count
        ax8 = plt.subplot(3, 4, 8)
        plant_count = df.groupby('State')['Plant Name'].nunique().sort_values(ascending=False).head(10)
        plant_count.plot(kind='bar', ax=ax8, color='teal', alpha=0.7)
        ax8.set_title('Top 10 States by Number of Plants', fontweight='bold')
        ax8.set_ylabel('Number of Power Plants')
        ax8.tick_params(axis='x', rotation=45)
        
        # 9. Fuel type analysis
        ax9 = plt.subplot(3, 4, 9)
        fuel_type_consumption = df.groupby('FuelType')[consumption_col].sum()
        if len(fuel_type_consumption) > 1:
            fuel_type_consumption.plot(kind='pie', ax=ax9, autopct='%1.1f%%')
            ax9.set_title('Fuel Type Distribution', fontweight='bold')
        else:
            ax9.text(0.5, 0.5, f'Single Fuel Type:\n{fuel_type_consumption.index[0]}', 
                    ha='center', va='center', transform=ax9.transAxes, fontsize=12)
            ax9.set_title('Fuel Type Distribution', fontweight='bold')
        
        # 10. Year-over-year comparison (if applicable)
        ax10 = plt.subplot(3, 4, 10)
        if len(df['FinancialYear'].unique()) > 1:
            yearly_consumption = df.groupby('FinancialYear')[consumption_col].sum()
            yearly_consumption.plot(kind='bar', ax=ax10, color='navy', alpha=0.7)
            ax10.set_title('Year-over-Year Consumption', fontweight='bold')
            ax10.set_ylabel('Total Consumption (1000 tonnes)')
            ax10.tick_params(axis='x', rotation=0)
        else:
            ax10.text(0.5, 0.5, 'Single Year Data Available', ha='center', va='center', 
                     transform=ax10.transAxes, fontsize=12)
            ax10.set_title('Year-over-Year Comparison', fontweight='bold')
        
        # 11. Top 15 consuming plants
        ax11 = plt.subplot(3, 4, 11)
        plant_consumption = df.groupby('Plant Name')[consumption_col].sum().sort_values(ascending=False).head(15)
        plant_consumption.plot(kind='barh', ax=ax11, color='darkred', alpha=0.7)
        ax11.set_title('Top 15 Coal Consuming Plants', fontweight='bold')
        ax11.set_xlabel('Coal Consumption (1000 tonnes)')
        
        # 12. Summary statistics box
        ax12 = plt.subplot(3, 4, 12)
        ax12.axis('off')
        
        # Calculate key statistics
        total_consumption = df[consumption_col].sum()
        avg_consumption = df[consumption_col].mean()
        num_plants = df['Plant Name'].nunique()
        num_states = df['State'].nunique()
        
        stats_text = f"""
KEY STATISTICS

Total Coal Consumption:
{total_consumption:,.0f} thousand tonnes

Average Monthly Consumption:
{avg_consumption:.1f} thousand tonnes

Number of Power Plants:
{num_plants:,}

Number of States:
{num_states}

Most Efficient Technology:
{df.groupby('Technology')[consumption_col].mean().idxmin()}

Least Efficient Technology:
{df.groupby('Technology')[consumption_col].mean().idxmax()}
        """
        
        ax12.text(0.05, 0.95, stats_text, transform=ax12.transAxes, fontsize=11,
                 verticalalignment='top', fontfamily='monospace',
                 bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig('india_coal_consumption_comprehensive_analysis.png', dpi=300, bbox_inches='tight')
        print("Comprehensive analysis saved to: india_coal_consumption_comprehensive_analysis.png")
        plt.close()
        
        return fig
    
    def generate_detailed_insights(self):
        """Generate detailed insights and story from the data"""
        print("\n" + "="*70)
        print("DETAILED INSIGHTS: THE STORY OF INDIA'S COAL CONSUMPTION")
        print("="*70)
        
        df = self.processed_df
        consumption_col = 'coalConsumption (in Thousand Tonnes)'
        
        # Calculate key metrics for insights
        total_consumption = df[consumption_col].sum()
        num_plants = df['Plant Name'].nunique()
        num_states = df['State'].nunique()
        
        # Top consuming states
        top_states = df.groupby('State')[consumption_col].sum().sort_values(ascending=False).head(5)
        
        # Technology efficiency
        tech_efficiency = df.groupby('Technology')[consumption_col].mean().sort_values()
        most_efficient_tech = tech_efficiency.index[0]
        least_efficient_tech = tech_efficiency.index[-1]
        
        # Vintage analysis
        vintage_efficiency = df.groupby('Plant Vintage')[consumption_col].mean().sort_values()
        
        # Monthly patterns
        monthly_avg = df.groupby('Month')[consumption_col].mean()
        peak_month = monthly_avg.idxmax()
        low_month = monthly_avg.idxmin()
        
        # Sector analysis
        sector_consumption = df.groupby('Sector')[consumption_col].sum().sort_values(ascending=False)
        dominant_sector = sector_consumption.index[0]
        
        print(f"""
THE BIG PICTURE:
================
India's thermal power sector consumed {total_consumption:,.0f} thousand tonnes of coal
across {num_plants} power plants in {num_states} states. This massive consumption 
reflects India's continued dependence on coal for electricity generation.

GEOGRAPHIC STORY:
=================
The coal consumption pattern reveals India's industrial geography:

1. {top_states.index[0]} leads with {top_states.iloc[0]:,.0f} thousand tonnes ({(top_states.iloc[0]/total_consumption)*100:.1f}%)
2. {top_states.index[1]} follows with {top_states.iloc[1]:,.0f} thousand tonnes ({(top_states.iloc[1]/total_consumption)*100:.1f}%)
3. {top_states.index[2]} consumes {top_states.iloc[2]:,.0f} thousand tonnes ({(top_states.iloc[2]/total_consumption)*100:.1f}%)

These top states are typically coal-rich regions with established mining infrastructure,
making them natural hubs for thermal power generation.

TECHNOLOGY EVOLUTION:
====================
The efficiency analysis reveals the impact of technological advancement:

• Most Efficient: {most_efficient_tech} plants consume an average of {tech_efficiency[most_efficient_tech]:.1f} thousand tonnes/month
• Least Efficient: {least_efficient_tech} plants consume an average of {tech_efficiency[least_efficient_tech]:.1f} thousand tonnes/month

This {((tech_efficiency[least_efficient_tech]/tech_efficiency[most_efficient_tech])-1)*100:.1f}% difference highlights the importance of 
modernizing India's thermal power infrastructure.

SEASONAL PATTERNS:
==================
Coal consumption follows predictable seasonal patterns:

• Peak Month: {peak_month} ({monthly_avg[peak_month]:.1f} thousand tonnes average)
• Low Month: {low_month} ({monthly_avg[low_month]:.1f} thousand tonnes average)

This {((monthly_avg[peak_month]/monthly_avg[low_month])-1)*100:.1f}% seasonal variation likely reflects:
- Monsoon impacts on power demand
- Agricultural electricity needs
- Industrial production cycles

OWNERSHIP PATTERNS:
===================
The {dominant_sector} sector dominates with {sector_consumption[dominant_sector]:,.0f} thousand tonnes 
({(sector_consumption[dominant_sector]/total_consumption)*100:.1f}% of total consumption).

This reflects India's power sector structure and investment patterns.

INFRASTRUCTURE AGE:
===================
Plant vintage analysis shows consumption patterns by construction era:
        """)
        
        for vintage, avg_consumption in vintage_efficiency.items():
            plant_count = df[df['Plant Vintage'] == vintage]['Plant Name'].nunique()
            print(f"• {vintage}: {avg_consumption:.1f} thousand tonnes/month (avg) - {plant_count} plants")
        
        print(f"""

IMPLICATIONS FOR INDIA'S ENERGY FUTURE:
=======================================
1. EFFICIENCY IMPERATIVE: The {((tech_efficiency.iloc[-1]/tech_efficiency.iloc[0])-1)*100:.0f}% efficiency gap between technologies 
   suggests significant potential for reducing coal consumption through modernization.

2. REGIONAL CONCENTRATION: Heavy consumption in coal-rich states may indicate 
   opportunities for renewable energy integration in other regions.

3. SEASONAL OPTIMIZATION: The {((monthly_avg.max()/monthly_avg.min())-1)*100:.0f}% seasonal variation presents opportunities 
   for demand management and renewable energy complementarity.

4. INFRASTRUCTURE MODERNIZATION: Older plants show higher consumption patterns,
   indicating the need for continued investment in efficient technologies.

ENVIRONMENTAL CONTEXT:
======================
With {total_consumption:,.0f} thousand tonnes consumed in this dataset period alone,
India's thermal power sector represents a massive carbon footprint. Each percentage
point improvement in efficiency could save thousands of tonnes of coal annually.

ECONOMIC IMPLICATIONS:
=====================
The efficiency differences translate to significant cost variations:
- Most efficient plants: Lower fuel costs per unit electricity
- Least efficient plants: Higher operational costs
- Regional variations: Transport and logistics cost implications

This analysis reveals that India's coal consumption story is not just about energy 
security, but about technological evolution, regional development, and the urgent 
need for sustainable energy transition while maintaining power security.
        """)
    
    def run_complete_analysis(self):
        """Run the complete analysis workflow"""
        # Load and prepare data
        self.load_and_prepare_data()
        
        # Generate summary statistics
        summary_stats = self.generate_summary_statistics()
        
        # Analyze temporal patterns
        temporal_patterns = self.analyze_temporal_patterns()
        
        # Analyze efficiency patterns
        efficiency_analysis = self.analyze_efficiency_patterns()
        
        # Create comprehensive visualizations
        self.create_comprehensive_visualizations()
        
        # Generate detailed insights
        self.generate_detailed_insights()
        
        print("\n" + "="*70)
        print("ANALYSIS COMPLETE!")
        print("="*70)
        print("Files generated:")
        print("• india_coal_consumption_comprehensive_analysis.png")
        print("\nThe complete story of India's coal consumption has been revealed!")
        print("This analysis provides insights for policy makers, energy planners,")
        print("and environmental strategists working on India's energy transition.")
        
        return {
            'summary_stats': summary_stats,
            'temporal_patterns': temporal_patterns,
            'efficiency_analysis': efficiency_analysis,
            'processed_data': self.processed_df
        }

def main():
    """Main execution function"""
    analyzer = IndiaCoalConsumptionAnalyzer()
    results = analyzer.run_complete_analysis()
    return analyzer, results

if __name__ == "__main__":
    analyzer, results = main()