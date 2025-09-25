"""
Comprehensive Capacity Utilization & Efficiency Time-Series Analysis
====================================================================
Analyzes capacity utilization and efficiency patterns across multiple months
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

class CapacityEfficiencyAnalyzer:
    def __init__(self, import_folder="folder1", domestic_folder="folder2"):
        self.etl = CompleteCoalDataETL(import_folder, domestic_folder)
        self.data = None
        # Standard coal consumption benchmarks (tonnes per MW per month)
        self.efficiency_benchmarks = {
            'excellent': 0.40,
            'good': 0.60,
            'average': 0.80,
            'poor': 1.20
        }
        
    def load_and_process_data(self):
        """Load and process all monthly data"""
        print("Loading and processing all monthly data...")
        self.data = self.etl.process_all_files()
        
        if self.data.empty:
            print("No data found!")
            return False
        
        # Create plant-level efficiency time series
        self.plant_efficiency_timeseries = self.create_plant_efficiency_timeseries()
        
        # Create monthly efficiency summary
        self.monthly_efficiency_summary = self.create_monthly_efficiency_summary()
        
        return True
    
    def create_plant_efficiency_timeseries(self):
        """Create plant-level efficiency time series"""
        if self.data.empty:
            return pd.DataFrame()
        
        # Combine import and domestic data by plant and date
        import_data = self.data[self.data['Data_Source'] == 'Import'].copy()
        domestic_data = self.data[self.data['Data_Source'] == 'Domestic'].copy()
        
        # Merge datasets
        combined = pd.merge(
            import_data[['Clean_Plant_Name', 'Date', 'PowerUtility', 'Capacity_MW', 'Current_Month_Import']],
            domestic_data[['Clean_Plant_Name', 'Date', 'Total_Domestic', 'CIL_Receipt', 'SCCL_Receipt', 'Captive_Receipt']],
            on=['Clean_Plant_Name', 'Date'], 
            how='outer'
        ).fillna(0)
        
        # Calculate efficiency metrics
        combined['Total_Coal_Consumption'] = combined['Current_Month_Import'] + combined['Total_Domestic']
        
        # Coal intensity (tonnes per MW)
        combined['Coal_Intensity'] = np.where(
            combined['Capacity_MW'] > 0,
            combined['Total_Coal_Consumption'] / combined['Capacity_MW'],
            0
        )
        
        # Capacity utilization estimate (based on coal consumption vs benchmark)
        combined['Capacity_Utilization_Estimate'] = np.where(
            combined['Capacity_MW'] > 0,
            np.minimum((combined['Total_Coal_Consumption'] / combined['Capacity_MW']) / 
                      self.efficiency_benchmarks['average'] * 100, 150),  # Cap at 150%
            0
        )
        
        # Efficiency rating
        def rate_efficiency(intensity):
            if intensity == 0:
                return 'Not Operating'
            elif intensity <= self.efficiency_benchmarks['excellent']:
                return 'Excellent'
            elif intensity <= self.efficiency_benchmarks['good']:
                return 'Good'
            elif intensity <= self.efficiency_benchmarks['average']:
                return 'Average'
            elif intensity <= self.efficiency_benchmarks['poor']:
                return 'Poor'
            else:
                return 'Very Poor'
        
        combined['Efficiency_Rating'] = combined['Coal_Intensity'].apply(rate_efficiency)
        
        # Calculate underutilized capacity
        combined['Underutilized_Capacity'] = np.where(
            combined['Capacity_Utilization_Estimate'] < 50,
            combined['Capacity_MW'] * (1 - combined['Capacity_Utilization_Estimate'] / 100),
            0
        )
        
        # Add time-based columns
        combined['Year'] = combined['Date'].dt.year
        combined['Month'] = combined['Date'].dt.month
        combined['Quarter'] = 'Q' + ((combined['Date'].dt.month - 1) // 3 + 1).astype(str)
        
        # Calculate efficiency trends for each plant
        combined = combined.sort_values(['Clean_Plant_Name', 'Date'])
        combined['Coal_Intensity_Change'] = combined.groupby('Clean_Plant_Name')['Coal_Intensity'].pct_change() * 100
        combined['Utilization_Change'] = combined.groupby('Clean_Plant_Name')['Capacity_Utilization_Estimate'].diff()
        
        return combined
    
    def create_monthly_efficiency_summary(self):
        """Create monthly system-wide efficiency summary"""
        if self.plant_efficiency_timeseries.empty:
            return pd.DataFrame()
        
        # Filter out non-operating plants
        operating_plants = self.plant_efficiency_timeseries[
            self.plant_efficiency_timeseries['Total_Coal_Consumption'] > 0
        ]
        
        monthly_summary = operating_plants.groupby('Date').agg({
            'Total_Coal_Consumption': 'sum',
            'Capacity_MW': 'sum',
            'Coal_Intensity': 'mean',
            'Capacity_Utilization_Estimate': 'mean',
            'Underutilized_Capacity': 'sum',
            'Clean_Plant_Name': 'count'  # Number of operating plants
        }).reset_index()
        
        monthly_summary.rename(columns={'Clean_Plant_Name': 'Operating_Plants_Count'}, inplace=True)
        
        # System-wide efficiency metrics
        monthly_summary['System_Coal_Intensity'] = (
            monthly_summary['Total_Coal_Consumption'] / monthly_summary['Capacity_MW']
        )
        
        monthly_summary['System_Utilization_Rate'] = (
            monthly_summary['Capacity_Utilization_Estimate']
        )
        
        monthly_summary['Underutilization_Rate'] = (
            monthly_summary['Underutilized_Capacity'] / monthly_summary['Capacity_MW'] * 100
        )
        
        # Calculate month-over-month changes
        monthly_summary = monthly_summary.sort_values('Date')
        monthly_summary['Efficiency_Improvement'] = -monthly_summary['System_Coal_Intensity'].pct_change() * 100
        monthly_summary['Utilization_Change'] = monthly_summary['System_Utilization_Rate'].diff()
        
        return monthly_summary
    
    def analyze_efficiency_trends(self):
        """Analyze efficiency and capacity utilization trends"""
        results = {}
        
        if self.plant_efficiency_timeseries.empty:
            return results
        
        # Overall system efficiency trends
        operating_data = self.plant_efficiency_timeseries[
            self.plant_efficiency_timeseries['Total_Coal_Consumption'] > 0
        ]
        
        results['system_metrics'] = {
            'total_operating_plants': operating_data['Clean_Plant_Name'].nunique(),
            'total_capacity': operating_data['Capacity_MW'].sum(),
            'avg_coal_intensity': operating_data['Coal_Intensity'].mean(),
            'avg_capacity_utilization': operating_data['Capacity_Utilization_Estimate'].mean(),
            'total_underutilized_capacity': operating_data['Underutilized_Capacity'].sum(),
            'efficiency_volatility': operating_data['Coal_Intensity'].std()
        }
        
        # Efficiency rating distribution
        efficiency_distribution = operating_data.groupby('Date')['Efficiency_Rating'].value_counts().unstack(fill_value=0)
        results['efficiency_trends'] = efficiency_distribution.to_dict('index')
        
        # Plant performance analysis
        plant_performance = operating_data.groupby('Clean_Plant_Name').agg({
            'Coal_Intensity': ['mean', 'std', 'min', 'max'],
            'Capacity_Utilization_Estimate': ['mean', 'std'],
            'Total_Coal_Consumption': 'mean',
            'Capacity_MW': 'mean',
            'Date': 'count'
        }).round(3)
        
        # Flatten column names
        plant_performance.columns = ['_'.join(col).strip() for col in plant_performance.columns]
        
        # Identify top and bottom performers
        results['top_efficient_plants'] = plant_performance.nsmallest(10, 'Coal_Intensity_mean').index.tolist()
        results['least_efficient_plants'] = plant_performance.nlargest(10, 'Coal_Intensity_mean').index.tolist()
        results['most_utilized_plants'] = plant_performance.nlargest(10, 'Capacity_Utilization_Estimate_mean').index.tolist()
        results['least_utilized_plants'] = plant_performance.nsmallest(10, 'Capacity_Utilization_Estimate_mean').index.tolist()
        
        # Capacity size analysis
        operating_data['Capacity_Category'] = pd.cut(
            operating_data['Capacity_MW'], 
            bins=[0, 500, 1000, 2000, float('inf')], 
            labels=['Small (<500MW)', 'Medium (500-1000MW)', 'Large (1000-2000MW)', 'Very Large (>2000MW)']
        )
        
        capacity_analysis = operating_data.groupby('Capacity_Category').agg({
            'Coal_Intensity': 'mean',
            'Capacity_Utilization_Estimate': 'mean',
            'Clean_Plant_Name': 'nunique'
        }).round(2)
        
        results['capacity_size_analysis'] = capacity_analysis.to_dict('index')
        
        # Seasonal efficiency patterns
        operating_data['Season'] = operating_data['Month'].map({
            12: 'Winter', 1: 'Winter', 2: 'Winter',
            3: 'Spring', 4: 'Spring', 5: 'Spring',
            6: 'Summer', 7: 'Summer', 8: 'Summer',
            9: 'Autumn', 10: 'Autumn', 11: 'Autumn'
        })
        
        seasonal_efficiency = operating_data.groupby('Season').agg({
            'Coal_Intensity': 'mean',
            'Capacity_Utilization_Estimate': 'mean'
        }).round(2)
        
        results['seasonal_efficiency'] = seasonal_efficiency.to_dict('index')
        
        return results
    
    def create_visualizations(self):
        """Create comprehensive efficiency and capacity visualizations"""
        if self.plant_efficiency_timeseries.empty:
            print("No data for visualization")
            return None
        
        fig = plt.figure(figsize=(20, 16))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. System-wide efficiency trends (top row, spans 2 columns)
        ax1 = fig.add_subplot(gs[0, :2])
        
        if not self.monthly_efficiency_summary.empty:
            months = self.monthly_efficiency_summary['Date']
            
            ax1_twin = ax1.twinx()
            
            line1 = ax1.plot(months, self.monthly_efficiency_summary['System_Coal_Intensity'], 
                           marker='o', linewidth=2, color='#FF6B6B', label='Coal Intensity')
            line2 = ax1_twin.plot(months, self.monthly_efficiency_summary['System_Utilization_Rate'], 
                                marker='s', linewidth=2, color='#4ECDC4', label='Utilization Rate')
            
            ax1.set_xlabel('Date')
            ax1.set_ylabel('Coal Intensity (Tonnes/MW)', color='#FF6B6B')
            ax1_twin.set_ylabel('Capacity Utilization (%)', color='#4ECDC4')
            ax1.set_title('System-wide Efficiency & Utilization Trends', fontsize=14, fontweight='bold')
            ax1.grid(True, alpha=0.3)
            ax1.tick_params(axis='x', rotation=45)
            
            # Add benchmark line
            ax1.axhline(y=self.efficiency_benchmarks['average'], color='green', 
                       linestyle='--', alpha=0.7, label='Average Benchmark')
            
            # Combine legends
            lines = line1 + line2
            labels = [l.get_label() for l in lines]
            ax1.legend(lines, labels, loc='upper left')
        
        # 2. Efficiency rating distribution over time (top-right)
        ax2 = fig.add_subplot(gs[0, 2])
        
        operating_data = self.plant_efficiency_timeseries[
            self.plant_efficiency_timeseries['Total_Coal_Consumption'] > 0
        ]
        
        if not operating_data.empty:
            efficiency_counts = operating_data['Efficiency_Rating'].value_counts()
            colors = ['#2E8B57', '#90EE90', '#FFD700', '#FFA500', '#FF6B6B', '#8B0000']
            
            ax2.pie(efficiency_counts.values, labels=efficiency_counts.index, autopct='%1.1f%%',
                   colors=colors[:len(efficiency_counts)], startangle=90)
            ax2.set_title('Overall Efficiency Rating Distribution', fontsize=14, fontweight='bold')
        
        # 3. Capacity utilization vs efficiency scatter (middle-left)
        ax3 = fig.add_subplot(gs[1, 0])
        
        latest_data = operating_data.loc[operating_data.groupby('Clean_Plant_Name')['Date'].idxmax()]
        
        if not latest_data.empty:
            scatter = ax3.scatter(latest_data['Capacity_Utilization_Estimate'], 
                                 latest_data['Coal_Intensity'],
                                 c=latest_data['Capacity_MW'], cmap='viridis', 
                                 alpha=0.6, s=60)
            
            ax3.set_xlabel('Capacity Utilization (%)')
            ax3.set_ylabel('Coal Intensity (Tonnes/MW)')
            ax3.set_title('Utilization vs Efficiency Matrix', fontsize=14, fontweight='bold')
            
            # Add benchmark lines
            ax3.axhline(y=self.efficiency_benchmarks['average'], color='red', 
                       linestyle='--', alpha=0.7, label='Efficiency Benchmark')
            ax3.axvline(x=75, color='blue', linestyle='--', alpha=0.7, label='Utilization Target')
            
            plt.colorbar(scatter, ax=ax3, label='Capacity (MW)')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        
        # 4. Top and bottom performers (middle-center)
        ax4 = fig.add_subplot(gs[1, 1])
        
        # Top 5 efficient and bottom 5 inefficient plants
        plant_avg_efficiency = operating_data.groupby('Clean_Plant_Name')['Coal_Intensity'].mean()
        top_5 = plant_avg_efficiency.nsmallest(5)
        bottom_5 = plant_avg_efficiency.nlargest(5)
        
        combined_performance = pd.concat([bottom_5, top_5])
        colors = ['red'] * 5 + ['green'] * 5
        
        y_pos = np.arange(len(combined_performance))
        bars = ax4.barh(y_pos, combined_performance.values, color=colors, alpha=0.7)
        
        ax4.set_yticks(y_pos)
        ax4.set_yticklabels([name[:15] + '...' if len(name) > 15 else name 
                            for name in combined_performance.index])
        ax4.set_xlabel('Coal Intensity (Tonnes/MW)')
        ax4.set_title('Best & Worst Efficiency Performers', fontsize=14, fontweight='bold')
        ax4.axvline(x=self.efficiency_benchmarks['average'], color='blue', 
                   linestyle='--', alpha=0.7, label='Benchmark')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 5. Capacity size analysis (middle-right)
        ax5 = fig.add_subplot(gs[1, 2])
        
        operating_data['Capacity_Category'] = pd.cut(
            operating_data['Capacity_MW'], 
            bins=[0, 500, 1000, 2000, float('inf')], 
            labels=['<500MW', '500-1000MW', '1000-2000MW', '>2000MW']
        )
        
        capacity_efficiency = operating_data.groupby('Capacity_Category')['Coal_Intensity'].mean()
        
        bars = ax5.bar(range(len(capacity_efficiency)), capacity_efficiency.values, 
                      color='skyblue', alpha=0.7)
        ax5.set_xticks(range(len(capacity_efficiency)))
        ax5.set_xticklabels(capacity_efficiency.index, rotation=45)
        ax5.set_ylabel('Average Coal Intensity (Tonnes/MW)')
        ax5.set_title('Efficiency by Plant Size Category', fontsize=14, fontweight='bold')
        ax5.axhline(y=self.efficiency_benchmarks['average'], color='red', 
                   linestyle='--', alpha=0.7, label='Benchmark')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # 6. Underutilized capacity trends (bottom-left)
        ax6 = fig.add_subplot(gs[2, 0])
        
        if not self.monthly_efficiency_summary.empty:
            ax6.plot(self.monthly_efficiency_summary['Date'], 
                    self.monthly_efficiency_summary['Underutilized_Capacity'],
                    marker='o', linewidth=2, color='#FF6B6B')
            ax6.fill_between(self.monthly_efficiency_summary['Date'], 
                           self.monthly_efficiency_summary['Underutilized_Capacity'],
                           alpha=0.3, color='#FF6B6B')
            
            ax6.set_xlabel('Date')
            ax6.set_ylabel('Underutilized Capacity (MW)')
            ax6.set_title('Underutilized Capacity Trends', fontsize=14, fontweight='bold')
            ax6.grid(True, alpha=0.3)
            ax6.tick_params(axis='x', rotation=45)
        
        # 7. Seasonal efficiency patterns (bottom-center)
        ax7 = fig.add_subplot(gs[2, 1])
        
        operating_data['Season'] = operating_data['Month'].map({
            12: 'Winter', 1: 'Winter', 2: 'Winter',
            3: 'Spring', 4: 'Spring', 5: 'Spring',
            6: 'Summer', 7: 'Summer', 8: 'Summer',
            9: 'Autumn', 10: 'Autumn', 11: 'Autumn'
        })
        
        seasonal_data = operating_data.groupby('Season').agg({
            'Coal_Intensity': 'mean',
            'Capacity_Utilization_Estimate': 'mean'
        })
        
        x = np.arange(len(seasonal_data))
        width = 0.35
        
        bars1 = ax7.bar(x - width/2, seasonal_data['Coal_Intensity'], width, 
                       label='Coal Intensity', color='#FF6B6B', alpha=0.8)
        
        ax7_twin = ax7.twinx()
        bars2 = ax7_twin.bar(x + width/2, seasonal_data['Capacity_Utilization_Estimate'], width, 
                           label='Utilization %', color='#4ECDC4', alpha=0.8)
        
        ax7.set_xlabel('Season')
        ax7.set_ylabel('Coal Intensity (Tonnes/MW)', color='#FF6B6B')
        ax7_twin.set_ylabel('Capacity Utilization (%)', color='#4ECDC4')
        ax7.set_title('Seasonal Efficiency Patterns', fontsize=14, fontweight='bold')
        ax7.set_xticks(x)
        ax7.set_xticklabels(seasonal_data.index)
        
        # Combine legends
        ax7.legend(loc='upper left')
        ax7_twin.legend(loc='upper right')
        ax7.grid(True, alpha=0.3)
        
        # 8. Efficiency improvement trends (bottom-right)
        ax8 = fig.add_subplot(gs[2, 2])
        
        if not self.monthly_efficiency_summary.empty:
            improvement_data = self.monthly_efficiency_summary.dropna(subset=['Efficiency_Improvement'])
            
            if not improvement_data.empty:
                colors = ['green' if x > 0 else 'red' for x in improvement_data['Efficiency_Improvement']]
                
                bars = ax8.bar(improvement_data['Date'], improvement_data['Efficiency_Improvement'],
                              color=colors, alpha=0.7)
                ax8.axhline(y=0, color='black', linestyle='-', alpha=0.5)
                
                ax8.set_xlabel('Date')
                ax8.set_ylabel('Efficiency Improvement (%)')
                ax8.set_title('Month-over-Month Efficiency Changes', fontsize=14, fontweight='bold')
                ax8.grid(True, alpha=0.3)
                ax8.tick_params(axis='x', rotation=45)
        
        plt.suptitle('Comprehensive Capacity Utilization & Efficiency Analysis', 
                    fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        
        return fig
    
    def generate_efficiency_insights(self, analysis_results):
        """Generate key efficiency insights"""
        insights = []
        
        if 'system_metrics' in analysis_results:
            metrics = analysis_results['system_metrics']
            
            insights.append("System Efficiency Overview:")
            insights.append(f"  - Total Operating Plants: {metrics['total_operating_plants']}")
            insights.append(f"  - Total Capacity: {metrics['total_capacity']:,.0f} MW")
            insights.append(f"  - Average Coal Intensity: {metrics['avg_coal_intensity']:.2f} tonnes/MW")
            insights.append(f"  - Average Capacity Utilization: {metrics['avg_capacity_utilization']:.1f}%")
            insights.append(f"  - Underutilized Capacity: {metrics['total_underutilized_capacity']:,.0f} MW")
            
            # Efficiency assessment
            if metrics['avg_coal_intensity'] <= self.efficiency_benchmarks['good']:
                efficiency_status = "GOOD - System performing above average"
            elif metrics['avg_coal_intensity'] <= self.efficiency_benchmarks['average']:
                efficiency_status = "AVERAGE - System meeting standard benchmarks"
            else:
                efficiency_status = "POOR - System below efficiency benchmarks"
            
            insights.append(f"  - Overall Assessment: {efficiency_status}")
        
        if 'top_efficient_plants' in analysis_results:
            insights.append(f"\nTop Efficient Plants:")
            for i, plant in enumerate(analysis_results['top_efficient_plants'][:5], 1):
                insights.append(f"  {i}. {plant[:40]}...")
        
        if 'least_efficient_plants' in analysis_results:
            insights.append(f"\nLeast Efficient Plants (Need Attention):")
            for i, plant in enumerate(analysis_results['least_efficient_plants'][:5], 1):
                insights.append(f"  {i}. {plant[:40]}...")
        
        if 'capacity_size_analysis' in analysis_results:
            insights.append(f"\nEfficiency by Plant Size:")
            for size, data in analysis_results['capacity_size_analysis'].items():
                insights.append(f"  - {size}: {data['Coal_Intensity']:.2f} tonnes/MW avg intensity")
        
        if 'seasonal_efficiency' in analysis_results:
            seasonal = analysis_results['seasonal_efficiency']
            best_season = min(seasonal.keys(), key=lambda x: seasonal[x]['Coal_Intensity'])
            worst_season = max(seasonal.keys(), key=lambda x: seasonal[x]['Coal_Intensity'])
            
            insights.append(f"\nSeasonal Patterns:")
            insights.append(f"  - Most Efficient Season: {best_season}")
            insights.append(f"  - Least Efficient Season: {worst_season}")
        
        return insights
    
    def run_comprehensive_analysis(self):
        """Run the complete capacity efficiency analysis"""
        print("Starting Comprehensive Capacity Efficiency Analysis...")
        print("=" * 70)
        
        # Load data
        if not self.load_and_process_data():
            return None, None
        
        # Analyze efficiency trends
        analysis_results = self.analyze_efficiency_trends()
        
        # Generate insights
        insights = self.generate_efficiency_insights(analysis_results)
        
        # Print insights
        print("\nKey Efficiency Insights:")
        print("=" * 30)
        for insight in insights:
            print(insight)
        
        # Create visualizations
        print("\nGenerating visualizations...")
        fig = self.create_visualizations()
        
        # Save results
        output_file = "comprehensive_capacity_efficiency_analysis_results.xlsx"
        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            if not self.plant_efficiency_timeseries.empty:
                self.plant_efficiency_timeseries.to_excel(writer, sheet_name='Plant_Efficiency_Timeseries', index=False)
            
            if not self.monthly_efficiency_summary.empty:
                self.monthly_efficiency_summary.to_excel(writer, sheet_name='Monthly_Summary', index=False)
            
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
            plt.savefig('comprehensive_capacity_efficiency_analysis.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        return analysis_results, fig

def main():
    """Main execution function"""
    # Initialize analyzer
    analyzer = CapacityEfficiencyAnalyzer(import_folder="/Users/ghanishtaggarwal/MEC+/REC/CEA/coal_import/database/", domestic_folder="/Users/ghanishtaggarwal/MEC+/REC/CEA/coal_supply/database/")
    
    # Run comprehensive analysis
    results, figure = analyzer.run_comprehensive_analysis()
    
    return results, figure

if __name__ == "__main__":
    analysis_results, figure = main()