"""
Comprehensive Growth Trend & Market Evolution Time-Series Analysis
=================================================================
Analyzes growth trends, market evolution, and strategic shifts across multiple months
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Import the ETL system
import sys
sys.path.append('.')
from coal_data_etl import CompleteCoalDataETL

class GrowthTrendAnalyzer:
    def __init__(self, import_folder="folder1", domestic_folder="folder2"):
        self.etl = CompleteCoalDataETL(import_folder, domestic_folder)
        self.data = None
        # Growth thresholds for categorization
        self.growth_thresholds = {
            'high_growth': 25,
            'moderate_growth': 10,
            'stable': 5,
            'moderate_decline': -10,
            'sharp_decline': -25
        }
        
    def load_and_process_data(self):
        """Load and process all monthly data"""
        print("Loading and processing all monthly data...")
        self.data = self.etl.process_all_files()
        
        if self.data.empty:
            print("No data found!")
            return False
        
        # Create plant-level growth time series
        self.plant_growth_timeseries = self.create_plant_growth_timeseries()
        
        # Create monthly market evolution summary
        self.monthly_market_summary = self.create_monthly_market_summary()
        
        return True
    
    def create_plant_growth_timeseries(self):
        """Create plant-level growth and market evolution time series"""
        if self.data.empty:
            return pd.DataFrame()
        
        # Combine import and domestic data by plant and date
        import_data = self.data[self.data['Data_Source'] == 'Import'].copy()
        domestic_data = self.data[self.data['Data_Source'] == 'Domestic'].copy()
        
        # Merge datasets
        combined = pd.merge(
            import_data[['Clean_Plant_Name', 'Date', 'PowerUtility', 'Capacity_MW', 'Current_Month_Import', 
                        'Previous_Year_Month', 'Growth_Monthly', 'Cumulative_Import']],
            domestic_data[['Clean_Plant_Name', 'Date', 'Total_Domestic', 'CIL_Receipt', 'SCCL_Receipt', 'Captive_Receipt']],
            on=['Clean_Plant_Name', 'Date'], 
            how='outer'
        ).fillna(0)
        
        # Calculate total supply and market metrics
        combined['Total_Supply'] = combined['Current_Month_Import'] + combined['Total_Domestic']
        
        # Sort by plant and date for time series calculations
        combined = combined.sort_values(['Clean_Plant_Name', 'Date'])
        
        # Calculate month-over-month growth rates
        combined['Import_MoM_Growth'] = combined.groupby('Clean_Plant_Name')['Current_Month_Import'].pct_change() * 100
        combined['Total_Supply_MoM_Growth'] = combined.groupby('Clean_Plant_Name')['Total_Supply'].pct_change() * 100
        combined['Domestic_MoM_Growth'] = combined.groupby('Clean_Plant_Name')['Total_Domestic'].pct_change() * 100
        
        # Calculate year-over-year growth where possible
        combined['Import_YoY_Growth'] = np.where(
            combined['Previous_Year_Month'] > 0,
            ((combined['Current_Month_Import'] - combined['Previous_Year_Month']) / 
             combined['Previous_Year_Month'] * 100),
            combined['Growth_Monthly']  # Use provided growth rate as fallback
        )
        
        # Market share calculations (system-wide for each month)
        monthly_totals = combined.groupby('Date').agg({
            'Current_Month_Import': 'sum',
            'Total_Supply': 'sum'
        })
        
        combined = pd.merge(combined, monthly_totals, on='Date', suffixes=('', '_system'))
        
        combined['Import_Market_Share'] = np.where(
            combined['Current_Month_Import_system'] > 0,
            combined['Current_Month_Import'] / combined['Current_Month_Import_system'] * 100,
            0
        )
        
        combined['Total_Market_Share'] = np.where(
            combined['Total_Supply_system'] > 0,
            combined['Total_Supply'] / combined['Total_Supply_system'] * 100,
            0
        )
        
        # Market share change over time
        combined['Import_Market_Share_Change'] = combined.groupby('Clean_Plant_Name')['Import_Market_Share'].diff()
        
        # Growth trend categorization
        def categorize_growth(growth_rate):
            if pd.isna(growth_rate):
                return 'No Data'
            elif growth_rate >= self.growth_thresholds['high_growth']:
                return 'High Growth'
            elif growth_rate >= self.growth_thresholds['moderate_growth']:
                return 'Moderate Growth'
            elif growth_rate >= -self.growth_thresholds['stable']:
                return 'Stable'
            elif growth_rate >= self.growth_thresholds['moderate_decline']:
                return 'Moderate Decline'
            else:
                return 'Sharp Decline'
        
        combined['Growth_Category'] = combined['Import_MoM_Growth'].apply(categorize_growth)
        
        # Strategic shift indicators
        combined['New_Importer'] = (combined.groupby('Clean_Plant_Name')['Current_Month_Import'].shift(1) == 0) & (combined['Current_Month_Import'] > 0)
        combined['Exit_Importer'] = (combined.groupby('Clean_Plant_Name')['Current_Month_Import'].shift(1) > 0) & (combined['Current_Month_Import'] == 0)
        combined['Scaling_Up'] = combined['Import_MoM_Growth'] > self.growth_thresholds['high_growth']
        combined['Scaling_Down'] = combined['Import_MoM_Growth'] < self.growth_thresholds['moderate_decline']
        
        # Supply strategy shifts (import vs domestic balance changes)
        combined['Import_Dependency'] = np.where(
            combined['Total_Supply'] > 0,
            combined['Current_Month_Import'] / combined['Total_Supply'],
            0
        )
        
        combined['Import_Dependency_Change'] = combined.groupby('Clean_Plant_Name')['Import_Dependency'].diff()
        
        # Volatility measures (rolling 3-month coefficient of variation)
        combined['Import_Volatility'] = combined.groupby('Clean_Plant_Name')['Current_Month_Import'].rolling(
            window=3, min_periods=1
        ).apply(lambda x: x.std() / x.mean() * 100 if x.mean() > 0 else 0).reset_index(0, drop=True)
        
        # Momentum indicators (acceleration/deceleration)
        combined['Growth_Acceleration'] = combined.groupby('Clean_Plant_Name')['Import_MoM_Growth'].diff()
        
        # Add time-based columns
        combined['Year'] = combined['Date'].dt.year
        combined['Month'] = combined['Date'].dt.month
        combined['Quarter'] = 'Q' + ((combined['Date'].dt.month - 1) // 3 + 1).astype(str)
        
        return combined
    
    def create_monthly_market_summary(self):
        """Create monthly system-wide market evolution summary"""
        if self.plant_growth_timeseries.empty:
            return pd.DataFrame()
        
        # Aggregate monthly market metrics
        monthly_summary = self.plant_growth_timeseries.groupby('Date').agg({
            'Current_Month_Import': 'sum',
            'Total_Supply': 'sum',
            'Total_Domestic': 'sum',
            'Import_MoM_Growth': 'mean',
            'Total_Supply_MoM_Growth': 'mean',
            'Import_Volatility': 'mean',
            'Clean_Plant_Name': 'count'
        }).reset_index()
        
        monthly_summary.rename(columns={'Clean_Plant_Name': 'Active_Plants'}, inplace=True)
        
        # System-wide growth rates
        monthly_summary = monthly_summary.sort_values('Date')
        monthly_summary['System_Import_Growth'] = monthly_summary['Current_Month_Import'].pct_change() * 100
        monthly_summary['System_Total_Growth'] = monthly_summary['Total_Supply'].pct_change() * 100
        monthly_summary['System_Domestic_Growth'] = monthly_summary['Total_Domestic'].pct_change() * 100
        
        # Market composition
        monthly_summary['Import_Share'] = (
            monthly_summary['Current_Month_Import'] / monthly_summary['Total_Supply'] * 100
        )
        monthly_summary['Import_Share_Change'] = monthly_summary['Import_Share'].diff()
        
        # Strategic shift counts
        shift_counts = self.plant_growth_timeseries.groupby('Date').agg({
            'New_Importer': 'sum',
            'Exit_Importer': 'sum',
            'Scaling_Up': 'sum',
            'Scaling_Down': 'sum'
        })
        
        monthly_summary = pd.merge(monthly_summary, shift_counts, on='Date', how='left')
        
        # Growth category distribution
        growth_dist = self.plant_growth_timeseries.groupby('Date')['Growth_Category'].value_counts().unstack(fill_value=0)
        monthly_summary = pd.merge(monthly_summary, growth_dist, on='Date', how='left').fillna(0)
        
        # Market concentration (Herfindahl-Hirschman Index)
        market_concentration = self.plant_growth_timeseries.groupby('Date').apply(
            lambda x: (x['Import_Market_Share'] / 100).pow(2).sum() if x['Import_Market_Share'].sum() > 0 else 0
        ).reset_index(name='Market_Concentration_Index')
        
        monthly_summary = pd.merge(monthly_summary, market_concentration, on='Date', how='left')
        
        return monthly_summary
    
    def analyze_growth_trends(self):
        """Analyze growth trends and market evolution patterns"""
        results = {}
        
        if self.plant_growth_timeseries.empty:
            return results
        
        # System-wide growth metrics
        active_plants = self.plant_growth_timeseries[
            self.plant_growth_timeseries['Total_Supply'] > 0
        ]
        
        results['system_growth_metrics'] = {
            'total_active_plants': active_plants['Clean_Plant_Name'].nunique(),
            'avg_import_growth': active_plants['Import_MoM_Growth'].mean(),
            'avg_total_growth': active_plants['Total_Supply_MoM_Growth'].mean(),
            'growth_volatility': active_plants['Import_MoM_Growth'].std(),
            'high_growth_plants': (active_plants['Growth_Category'] == 'High Growth').sum(),
            'declining_plants': active_plants['Growth_Category'].isin(['Moderate Decline', 'Sharp Decline']).sum()
        }
        
        # Strategic shift analysis
        results['strategic_shifts'] = {
            'new_importers': active_plants['New_Importer'].sum(),
            'exit_importers': active_plants['Exit_Importer'].sum(),
            'scaling_up_plants': active_plants['Scaling_Up'].sum(),
            'scaling_down_plants': active_plants['Scaling_Down'].sum()
        }
        
        # Plant performance analysis
        plant_performance = active_plants.groupby('Clean_Plant_Name').agg({
            'Import_MoM_Growth': ['mean', 'std'],
            'Total_Supply_MoM_Growth': 'mean',
            'Import_Market_Share': ['mean', 'max'],
            'Import_Market_Share_Change': 'sum',
            'Import_Volatility': 'mean',
            'Capacity_MW': 'mean',
            'Current_Month_Import': 'mean',
            'Date': 'count'
        }).round(2)
        
        # Flatten column names
        plant_performance.columns = ['_'.join(col).strip() for col in plant_performance.columns]
        
        # Identify top performers
        results['top_growth_performers'] = plant_performance.nlargest(10, 'Import_MoM_Growth_mean').index.tolist()
        results['top_declining_performers'] = plant_performance.nsmallest(10, 'Import_MoM_Growth_mean').index.tolist()
        results['market_share_gainers'] = plant_performance.nlargest(10, 'Import_Market_Share_Change_sum').index.tolist()
        results['market_share_losers'] = plant_performance.nsmallest(10, 'Import_Market_Share_Change_sum').index.tolist()
        results['most_volatile_plants'] = plant_performance.nlargest(10, 'Import_Volatility_mean').index.tolist()
        
        # Growth by capacity analysis
        active_plants['Capacity_Category'] = pd.cut(
            active_plants['Capacity_MW'], 
            bins=[0, 500, 1000, 2000, float('inf')], 
            labels=['Small (<500MW)', 'Medium (500-1000MW)', 'Large (1000-2000MW)', 'Very Large (>2000MW)']
        )
        
        capacity_growth = active_plants.groupby('Capacity_Category').agg({
            'Import_MoM_Growth': 'mean',
            'Total_Supply_MoM_Growth': 'mean',
            'Import_Market_Share': 'mean',
            'Clean_Plant_Name': 'nunique'
        }).round(2)
        
        results['growth_by_capacity'] = capacity_growth.to_dict('index')
        
        # Temporal trend analysis
        if len(active_plants['Date'].unique()) > 1:
            # Overall system growth trend
            if not self.monthly_market_summary.empty:
                monthly_growth = self.monthly_market_summary['System_Import_Growth'].dropna()
                
                if len(monthly_growth) > 1:
                    x = np.arange(len(monthly_growth))
                    y = monthly_growth.values
                    trend_coefficient = np.polyfit(x, y, 1)[0]
                    
                    results['growth_trend_direction'] = 'Accelerating' if trend_coefficient > 1 else 'Decelerating' if trend_coefficient < -1 else 'Stable'
                    results['growth_trend_magnitude'] = abs(trend_coefficient)
        
        # Seasonal growth patterns
        active_plants['Season'] = active_plants['Month'].map({
            12: 'Winter', 1: 'Winter', 2: 'Winter',
            3: 'Spring', 4: 'Spring', 5: 'Spring',
            6: 'Summer', 7: 'Summer', 8: 'Summer',
            9: 'Autumn', 10: 'Autumn', 11: 'Autumn'
        })
        
        seasonal_growth = active_plants.groupby('Season').agg({
            'Import_MoM_Growth': 'mean',
            'Total_Supply_MoM_Growth': 'mean',
            'Import_Market_Share': 'mean'
        }).round(2)
        
        results['seasonal_growth_patterns'] = seasonal_growth.to_dict('index')
        
        # Market concentration analysis
        if not self.monthly_market_summary.empty:
            avg_concentration = self.monthly_market_summary['Market_Concentration_Index'].mean()
            results['market_concentration'] = {
                'average_hhi': avg_concentration,
                'concentration_level': 'High' if avg_concentration > 0.25 else 'Moderate' if avg_concentration > 0.15 else 'Low'
            }
        
        return results
    
    def create_visualizations(self):
        """Create comprehensive growth trend visualizations"""
        if self.plant_growth_timeseries.empty:
            print("No data for visualization")
            return None
        
        fig = plt.figure(figsize=(20, 16))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. System-wide growth trends (top row, spans 2 columns)
        ax1 = fig.add_subplot(gs[0, :2])
        
        if not self.monthly_market_summary.empty:
            months = self.monthly_market_summary['Date']
            
            ax1_twin = ax1.twinx()
            
            line1 = ax1.plot(months, self.monthly_market_summary['System_Import_Growth'], 
                           marker='o', linewidth=2, color='#FF6B6B', label='Import Growth %')
            line2 = ax1.plot(months, self.monthly_market_summary['System_Total_Growth'], 
                           marker='s', linewidth=2, color='#4ECDC4', label='Total Supply Growth %')
            line3 = ax1_twin.plot(months, self.monthly_market_summary['Import_Share'], 
                                marker='^', linewidth=2, color='#45B7D1', label='Import Share %')
            
            ax1.axhline(y=0, color='black', linestyle='-', alpha=0.5)
            ax1.set_xlabel('Date')
            ax1.set_ylabel('Growth Rate (%)', color='black')
            ax1_twin.set_ylabel('Import Share (%)', color='#45B7D1')
            ax1.set_title('System-wide Growth Trends & Market Evolution', fontsize=14, fontweight='bold')
            ax1.grid(True, alpha=0.3)
            ax1.tick_params(axis='x', rotation=45)
            
            # Combine legends
            lines = line1 + line2 + line3
            labels = [l.get_label() for l in lines]
            ax1.legend(lines, labels, loc='upper left')
        
        # 2. Growth category distribution (top-right)
        ax2 = fig.add_subplot(gs[0, 2])
        
        active_plants = self.plant_growth_timeseries[
            self.plant_growth_timeseries['Total_Supply'] > 0
        ]
        
        if not active_plants.empty:
            growth_counts = active_plants['Growth_Category'].value_counts()
            colors = ['#FF4444', '#FF8C42', '#F9E79F', '#A8E6CF', '#77DD77', '#87CEEB']
            
            ax2.pie(growth_counts.values, labels=growth_counts.index, autopct='%1.1f%%',
                   colors=colors[:len(growth_counts)], startangle=90)
            ax2.set_title('Growth Category Distribution', fontsize=14, fontweight='bold')
        
        # 3. Market share evolution (middle-left)
        ax3 = fig.add_subplot(gs[1, 0])
        
        # Top 10 plants by average market share
        top_plants_market = active_plants.groupby('Clean_Plant_Name')['Import_Market_Share'].mean().nlargest(10)
        
        if not top_plants_market.empty:
            # Plot market share evolution for top plants
            for plant in top_plants_market.index[:5]:  # Show top 5 for clarity
                plant_data = active_plants[active_plants['Clean_Plant_Name'] == plant].sort_values('Date')
                if len(plant_data) > 1:
                    ax3.plot(plant_data['Date'], plant_data['Import_Market_Share'], 
                           marker='o', linewidth=2, label=plant[:15] + '...' if len(plant) > 15 else plant)
            
            ax3.set_xlabel('Date')
            ax3.set_ylabel('Import Market Share (%)')
            ax3.set_title('Market Share Evolution (Top 5 Plants)', fontsize=14, fontweight='bold')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            ax3.tick_params(axis='x', rotation=45)
        
        # 4. Growth vs volatility scatter (middle-center)
        ax4 = fig.add_subplot(gs[1, 1])
        
        plant_summary = active_plants.groupby('Clean_Plant_Name').agg({
            'Import_MoM_Growth': 'mean',
            'Import_Volatility': 'mean',
            'Capacity_MW': 'mean'
        })
        
        if not plant_summary.empty:
            scatter = ax4.scatter(plant_summary['Import_Volatility'], 
                                 plant_summary['Import_MoM_Growth'],
                                 c=plant_summary['Capacity_MW'], cmap='viridis', 
                                 alpha=0.6, s=60)
            
            ax4.axhline(y=0, color='red', linestyle='--', alpha=0.7, label='Zero Growth')
            ax4.axvline(x=plant_summary['Import_Volatility'].median(), color='blue', 
                       linestyle='--', alpha=0.7, label='Median Volatility')
            
            ax4.set_xlabel('Import Volatility (%)')
            ax4.set_ylabel('Average Growth Rate (%)')
            ax4.set_title('Growth vs Volatility Matrix', fontsize=14, fontweight='bold')
            plt.colorbar(scatter, ax=ax4, label='Capacity (MW)')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        
        # 5. Strategic shifts over time (middle-right)
        ax5 = fig.add_subplot(gs[1, 2])
        
        if not self.monthly_market_summary.empty:
            months = self.monthly_market_summary['Date']
            
            ax5.bar(months, self.monthly_market_summary['New_Importer'], 
                   label='New Importers', color='#90EE90', alpha=0.8)
            ax5.bar(months, -self.monthly_market_summary['Exit_Importer'], 
                   label='Exit Importers', color='#FF6B6B', alpha=0.8)
            
            ax5.set_xlabel('Date')
            ax5.set_ylabel('Number of Plants')
            ax5.set_title('Strategic Market Entry/Exit', fontsize=14, fontweight='bold')
            ax5.legend()
            ax5.grid(True, alpha=0.3)
            ax5.tick_params(axis='x', rotation=45)
        
        # 6. Top growth performers (bottom-left)
        ax6 = fig.add_subplot(gs[2, 0])
        
        plant_avg_growth = active_plants.groupby('Clean_Plant_Name')['Import_MoM_Growth'].mean()
        top_growers = plant_avg_growth.nlargest(10)
        bottom_growers = plant_avg_growth.nsmallest(5)
        
        combined_performance = pd.concat([bottom_growers, top_growers])
        colors = ['red'] * 5 + ['green'] * 10
        
        y_pos = np.arange(len(combined_performance))
        bars = ax6.barh(y_pos, combined_performance.values, color=colors, alpha=0.7)
        
        ax6.set_yticks(y_pos)
        ax6.set_yticklabels([name[:15] + '...' if len(name) > 15 else name 
                            for name in combined_performance.index])
        ax6.set_xlabel('Average Growth Rate (%)')
        ax6.set_title('Growth Performance Leaders & Laggards', fontsize=14, fontweight='bold')
        ax6.axvline(x=0, color='black', linestyle='-', alpha=0.5)
        ax6.grid(True, alpha=0.3)
        
        # 7. Seasonal growth patterns (bottom-center)
        ax7 = fig.add_subplot(gs[2, 1])
        
        active_plants['Season'] = active_plants['Month'].map({
            12: 'Winter', 1: 'Winter', 2: 'Winter',
            3: 'Spring', 4: 'Spring', 5: 'Spring',
            6: 'Summer', 7: 'Summer', 8: 'Summer',
            9: 'Autumn', 10: 'Autumn', 11: 'Autumn'
        })
        
        seasonal_data = active_plants.groupby('Season').agg({
            'Import_MoM_Growth': 'mean',
            'Total_Supply_MoM_Growth': 'mean'
        })
        
        x = np.arange(len(seasonal_data))
        width = 0.35
        
        bars1 = ax7.bar(x - width/2, seasonal_data['Import_MoM_Growth'], width, 
                       label='Import Growth', color='#FF6B6B', alpha=0.8)
        bars2 = ax7.bar(x + width/2, seasonal_data['Total_Supply_MoM_Growth'], width, 
                       label='Total Supply Growth', color='#4ECDC4', alpha=0.8)
        
        ax7.axhline(y=0, color='black', linestyle='-', alpha=0.5)
        ax7.set_xlabel('Season')
        ax7.set_ylabel('Average Growth Rate (%)')
        ax7.set_title('Seasonal Growth Patterns', fontsize=14, fontweight='bold')
        ax7.set_xticks(x)
        ax7.set_xticklabels(seasonal_data.index)
        ax7.legend()
        ax7.grid(True, alpha=0.3)
        
        # 8. Market concentration trends (bottom-right)
        ax8 = fig.add_subplot(gs[2, 2])
        
        if not self.monthly_market_summary.empty:
            ax8.plot(self.monthly_market_summary['Date'], 
                    self.monthly_market_summary['Market_Concentration_Index'],
                    marker='o', linewidth=2, color='#9B59B6')
            ax8.fill_between(self.monthly_market_summary['Date'], 
                           self.monthly_market_summary['Market_Concentration_Index'],
                           alpha=0.3, color='#9B59B6')
            
            # Add concentration level guidelines
            ax8.axhline(y=0.25, color='red', linestyle='--', alpha=0.7, label='High Concentration')
            ax8.axhline(y=0.15, color='orange', linestyle='--', alpha=0.7, label='Moderate Concentration')
            
            ax8.set_xlabel('Date')
            ax8.set_ylabel('HHI Concentration Index')
            ax8.set_title('Market Concentration Evolution', fontsize=14, fontweight='bold')
            ax8.legend()
            ax8.grid(True, alpha=0.3)
            ax8.tick_params(axis='x', rotation=45)
        
        plt.suptitle('Comprehensive Growth Trends & Market Evolution Analysis', 
                    fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        
        return fig
    
    def generate_growth_insights(self, analysis_results):
        """Generate key growth insights"""
        insights = []
        
        if 'system_growth_metrics' in analysis_results:
            metrics = analysis_results['system_growth_metrics']
            
            insights.append("System Growth Overview:")
            insights.append(f"  - Total Active Plants: {metrics['total_active_plants']}")
            insights.append(f"  - Average Import Growth Rate: {metrics['avg_import_growth']:.1f}%")
            insights.append(f"  - Average Total Supply Growth: {metrics['avg_total_growth']:.1f}%")
            insights.append(f"  - Growth Volatility (Std Dev): {metrics['growth_volatility']:.1f}%")
            insights.append(f"  - High Growth Plants: {metrics['high_growth_plants']}")
            insights.append(f"  - Declining Plants: {metrics['declining_plants']}")
            
            # Growth assessment
            if metrics['avg_import_growth'] > 10:
                growth_status = "STRONG - System experiencing robust growth"
            elif metrics['avg_import_growth'] > 0:
                growth_status = "MODERATE - System showing positive growth"
            elif metrics['avg_import_growth'] > -10:
                growth_status = "STABLE - System growth near equilibrium"
            else:
                growth_status = "DECLINING - System experiencing contraction"
            
            insights.append(f"  - Overall Growth Assessment: {growth_status}")
        
        if 'strategic_shifts' in analysis_results:
            shifts = analysis_results['strategic_shifts']
            insights.append(f"\nStrategic Market Shifts:")
            insights.append(f"  - New Market Entrants: {shifts['new_importers']}")
            insights.append(f"  - Market Exits: {shifts['exit_importers']}")
            insights.append(f"  - Plants Scaling Up: {shifts['scaling_up_plants']}")
            insights.append(f"  - Plants Scaling Down: {shifts['scaling_down_plants']}")
        
        if 'top_growth_performers' in analysis_results:
            insights.append(f"\nTop Growth Performers:")
            for i, plant in enumerate(analysis_results['top_growth_performers'][:5], 1):
                insights.append(f"  {i}. {plant[:50]}...")
        
        if 'market_share_gainers' in analysis_results:
            insights.append(f"\nMarket Share Gainers:")
            for i, plant in enumerate(analysis_results['market_share_gainers'][:5], 1):
                insights.append(f"  {i}. {plant[:50]}...")
        
        if 'growth_by_capacity' in analysis_results:
            insights.append(f"\nGrowth by Plant Size:")
            for size, data in analysis_results['growth_by_capacity'].items():
                insights.append(f"  - {size}: {data['Import_MoM_Growth']:.1f}% avg growth, {data['Clean_Plant_Name']} plants")
        
        if 'growth_trend_direction' in analysis_results:
            insights.append(f"\nTrend Analysis:")
            insights.append(f"  - Overall Growth Trend: {analysis_results['growth_trend_direction']}")
        
        if 'seasonal_growth_patterns' in analysis_results:
            seasonal = analysis_results['seasonal_growth_patterns']
            best_season = max(seasonal.keys(), key=lambda x: seasonal[x]['Import_MoM_Growth'])
            worst_season = min(seasonal.keys(), key=lambda x: seasonal[x]['Import_MoM_Growth'])
            
            insights.append(f"\nSeasonal Growth Patterns:")
            insights.append(f"  - Strongest Growth Season: {best_season}")
            insights.append(f"  - Weakest Growth Season: {worst_season}")
        
        if 'market_concentration' in analysis_results:
            conc = analysis_results['market_concentration']
            insights.append(f"\nMarket Structure:")
            insights.append(f"  - Market Concentration Level: {conc['concentration_level']}")
            insights.append(f"  - HHI Index: {conc['average_hhi']:.3f}")
        
        return insights
    
    def run_comprehensive_analysis(self):
        """Run the complete growth trend analysis"""
        print("Starting Comprehensive Growth Trend Analysis...")
        print("=" * 60)
        
        # Load data
        if not self.load_and_process_data():
            return None, None
        
        # Analyze growth trends
        analysis_results = self.analyze_growth_trends()
        
        # Generate insights
        insights = self.generate_growth_insights(analysis_results)
        
        # Print insights
        print("\nKey Growth Insights:")
        print("=" * 25)
        for insight in insights:
            print(insight)
        
        # Create visualizations
        print("\nGenerating visualizations...")
        fig = self.create_visualizations()
        
        # Save results
        output_file = "comprehensive_growth_trend_analysis_results.xlsx"
        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            if not self.plant_growth_timeseries.empty:
                self.plant_growth_timeseries.to_excel(writer, sheet_name='Plant_Growth_Timeseries', index=False)
            
            if not self.monthly_market_summary.empty:
                self.monthly_market_summary.to_excel(writer, sheet_name='Monthly_Market_Summary', index=False)
            
            # Analysis results
            for key, value in analysis_results.items():
                if isinstance(value, (list, dict)):
                    if isinstance(value, list):
                        df = pd.DataFrame(value, columns=[key])
                    else:
                        df = pd.DataFrame.from_dict(value, orient='index')
                    df.to_excel(writer, sheet_name=f'Analysis_{key}')
        
        print(f"\nResults saved to: {output_file}")
        
        if fig:
            plt.savefig('comprehensive_growth_trend_analysis.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        return analysis_results, fig

def main():
    """Main execution function"""
    # Initialize analyzer
    analyzer = GrowthTrendAnalyzer(import_folder="/Users/ghanishtaggarwal/MEC+/REC/CEA/coal_import/database/", domestic_folder="/Users/ghanishtaggarwal/MEC+/REC/CEA/coal_supply/database/")
    
    # Run comprehensive analysis
    results, figure = analyzer.run_comprehensive_analysis()
    
    return results, figure

if __name__ == "__main__":
    analysis_results, figure = main()