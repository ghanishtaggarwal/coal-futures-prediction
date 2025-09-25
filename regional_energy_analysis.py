"""
Comprehensive Regional Energy Security Time-Series Analysis
===========================================================
Analyzes regional energy security patterns across multiple months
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

class RegionalSecurityAnalyzer:
    def __init__(self, import_folder="folder1", domestic_folder="folder2"):
        self.etl = CompleteCoalDataETL(import_folder, domestic_folder)
        self.data = None
        self.regional_mapping = {
            'Northern': ['PUNJAB', 'HARYANA', 'RAJASTHAN', 'UP', 'UTTAR PRADESH', 'DELHI', 'HIMACHAL', 
                        'JAMMU', 'DADRI', 'GHATAMPUR', 'INDIRA GANDHI', 'PANIPAT', 'ROPAR', 'TALWANDI',
                        'BARKHERA', 'ANPARA', 'HARDUAGANJ', 'JAWAHARPUR', 'KOTA', 'LALITPUR', 'OBRA',
                        'RIHAND', 'ROSA', 'SINGRAULI', 'UNCHAHAR', 'YAMUNA NAGAR'],
            'Western': ['GUJARAT', 'MAHARASHTRA', 'MADHYA PRADESH', 'GOA', 'ADANI', 'MUNDRA', 'KAWAI', 
                       'RAIPUR', 'TIRODA', 'DAHANU', 'SHIRPUR', 'GSECL', 'MAHAGENCO', 'CHANDRAPUR',
                       'KORADI', 'KHAPARKHEDA', 'SOLAPUR', 'WANAKBORI', 'UKAI', 'GANDHI NAGAR',
                       'AKALTARA', 'BHILAI', 'KORBA', 'SIPAT', 'GADARWARA', 'SASAN', 'VINDHYACHAL'],
            'Southern': ['ANDHRA', 'KARNATAKA', 'TAMIL', 'KERALA', 'TELANGANA', 'UDUPI', 'TUTICORIN', 
                        'VIZAG', 'SIMHAPURI', 'RATNAGIRI', 'TORANGALLU', 'TANGEDCO', 'CHENNAI',
                        'METTUR', 'VALLUR', 'NORTH CHENNAI', 'BELLARY', 'DAMODARAM', 'RAICHUR',
                        'RAMAGUNDEM', 'RAYALASEEMA', 'SIMHADRI', 'KUDGI', 'KAKATIYA', 'KOTHAGUDEM'],
            'Eastern': ['WEST BENGAL', 'ODISHA', 'JHARKHAND', 'BIHAR', 'CHHATTISGARH', 'DVC', 'NTPC',
                       'FARAKKA', 'BAKRESWAR', 'BANDEL', 'BUDGE BUDGE', 'KOLAGHAT', 'SAGARDIGHI',
                       'KAHALGAON', 'BARH', 'NABINAGAR', 'BARAUNI', 'IB VALLEY', 'TALCHER',
                       'DARLIPALI', 'VEDANTA', 'MAITHON', 'MEJIA', 'CHANDRAPURA'],
            'North Eastern': ['ASSAM', 'MEGHALAYA', 'TRIPURA', 'MANIPUR', 'MIZORAM', 'NAGALAND', 
                             'ARUNACHAL', 'BONGAIGAON']
        }
        
    def assign_region(self, plant_name):
        """Assign region based on plant name"""
        if pd.isna(plant_name):
            return 'Unknown'
        
        plant_name_upper = str(plant_name).upper()
        
        for region, keywords in self.regional_mapping.items():
            for keyword in keywords:
                if keyword in plant_name_upper:
                    return region
        
        return 'Unknown'
    
    def load_and_process_data(self):
        """Load and process all monthly data with regional assignments"""
        print("Loading and processing all monthly data...")
        self.data = self.etl.process_all_files()
        
        if self.data.empty:
            print("No data found!")
            return False
        
        # Assign regions to all plants
        self.data['Region'] = self.data['PowerUtility'].apply(self.assign_region)
        
        # Create regional time series
        self.regional_timeseries = self.create_regional_timeseries()
        
        # Create monthly regional summary
        self.monthly_regional_summary = self.create_monthly_regional_summary()
        
        return True
    
    def create_regional_timeseries(self):
        """Create regional-level time series data"""
        if self.data.empty:
            return pd.DataFrame()
        
        # Separate import and domestic data
        import_data = self.data[self.data['Data_Source'] == 'Import'].copy()
        domestic_data = self.data[self.data['Data_Source'] == 'Domestic'].copy()
        
        # Regional aggregation for imports
        regional_imports = import_data.groupby(['Region', 'Date']).agg({
            'Current_Month_Import': 'sum',
            'Cumulative_Import': 'sum',
            'Previous_Year_Month': 'sum',
            'Capacity_MW': 'sum'
        }).reset_index()
        
        # Regional aggregation for domestic
        regional_domestic = domestic_data.groupby(['Region', 'Date']).agg({
            'Total_Domestic': 'sum',
            'CIL_Receipt': 'sum',
            'SCCL_Receipt': 'sum',
            'Captive_Receipt': 'sum',
            'Capacity_MW': 'sum'
        }).reset_index()
        
        # Merge regional data
        regional_combined = pd.merge(regional_imports, regional_domestic, 
                                   on=['Region', 'Date'], how='outer', 
                                   suffixes=('_import', '_domestic')).fillna(0)
        
        # Calculate security metrics
        regional_combined['Total_Coal_Supply'] = (regional_combined['Current_Month_Import'] + 
                                                regional_combined['Total_Domestic'])
        
        regional_combined['Import_Dependency'] = np.where(
            regional_combined['Total_Coal_Supply'] > 0,
            regional_combined['Current_Month_Import'] / regional_combined['Total_Coal_Supply'],
            0
        )
        
        # Supply diversification index
        regional_combined['Supply_Diversity_Index'] = np.where(
            regional_combined['Total_Coal_Supply'] > 0,
            1 - ((regional_combined['Current_Month_Import'] / regional_combined['Total_Coal_Supply']) ** 2 +
                 (regional_combined['CIL_Receipt'] / regional_combined['Total_Coal_Supply']) ** 2 +
                 (regional_combined['SCCL_Receipt'] / regional_combined['Total_Coal_Supply']) ** 2 +
                 (regional_combined['Captive_Receipt'] / regional_combined['Total_Coal_Supply']) ** 2),
            0
        )
        
        # Calculate growth rates
        regional_combined = regional_combined.sort_values(['Region', 'Date'])
        regional_combined['Import_Growth'] = regional_combined.groupby('Region')['Current_Month_Import'].pct_change() * 100
        regional_combined['Total_Growth'] = regional_combined.groupby('Region')['Total_Coal_Supply'].pct_change() * 100
        
        # Security risk scoring
        regional_combined['Security_Risk_Score'] = (
            regional_combined['Import_Dependency'] * 0.4 +
            (1 - regional_combined['Supply_Diversity_Index']) * 0.3 +
            (np.abs(regional_combined['Import_Growth']).fillna(0) / 100 * 0.3)
        )
        
        # Add time-based columns
        regional_combined['Year'] = regional_combined['Date'].dt.year
        regional_combined['Month'] = regional_combined['Date'].dt.month
        regional_combined['Quarter'] = 'Q' + ((regional_combined['Date'].dt.month - 1) // 3 + 1).astype(str)
        
        return regional_combined
    
    def create_monthly_regional_summary(self):
        """Create monthly summary across all regions"""
        if self.regional_timeseries.empty:
            return pd.DataFrame()
        
        monthly_summary = self.regional_timeseries.groupby('Date').agg({
            'Current_Month_Import': 'sum',
            'Total_Domestic': 'sum',
            'Total_Coal_Supply': 'sum',
            'Import_Dependency': 'mean',
            'Security_Risk_Score': 'mean',
            'Supply_Diversity_Index': 'mean'
        }).reset_index()
        
        # Calculate system-wide import dependency
        monthly_summary['System_Import_Dependency'] = (
            monthly_summary['Current_Month_Import'] / monthly_summary['Total_Coal_Supply']
        )
        
        return monthly_summary
    
    def analyze_regional_security_trends(self):
        """Analyze regional security trends over time"""
        results = {}
        
        if self.regional_timeseries.empty:
            return results
        
        # Overall regional analysis
        regional_stats = self.regional_timeseries.groupby('Region').agg({
            'Import_Dependency': ['mean', 'std', 'min', 'max'],
            'Security_Risk_Score': ['mean', 'std'],
            'Supply_Diversity_Index': 'mean',
            'Total_Coal_Supply': 'mean',
            'Current_Month_Import': 'mean',
            'Date': 'count'
        }).round(3)
        
        # Flatten column names
        regional_stats.columns = ['_'.join(col).strip() for col in regional_stats.columns]
        
        # Identify most and least secure regions
        avg_risk = regional_stats['Security_Risk_Score_mean']
        results['most_secure_region'] = avg_risk.idxmin()
        results['least_secure_region'] = avg_risk.idxmax()
        results['regional_stats'] = regional_stats.to_dict('index')
        
        # Trend analysis
        trend_analysis = {}
        for region in self.regional_timeseries['Region'].unique():
            if region != 'Unknown':
                region_data = self.regional_timeseries[self.regional_timeseries['Region'] == region].sort_values('Date')
                
                if len(region_data) > 1:
                    # Linear trend in import dependency
                    x = np.arange(len(region_data))
                    y = region_data['Import_Dependency'].values
                    
                    if len(x) > 0 and len(y) > 0:
                        trend_coef = np.polyfit(x, y, 1)[0]
                        trend_analysis[region] = {
                            'dependency_trend': trend_coef,
                            'volatility': region_data['Import_Dependency'].std(),
                            'avg_risk': region_data['Security_Risk_Score'].mean()
                        }
        
        results['trend_analysis'] = trend_analysis
        
        # Seasonal analysis by region
        seasonal_analysis = {}
        for region in self.regional_timeseries['Region'].unique():
            if region != 'Unknown':
                region_data = self.regional_timeseries[self.regional_timeseries['Region'] == region].copy()
                region_data['Season'] = region_data['Month'].map({
                    12: 'Winter', 1: 'Winter', 2: 'Winter',
                    3: 'Spring', 4: 'Spring', 5: 'Spring',
                    6: 'Summer', 7: 'Summer', 8: 'Summer',
                    9: 'Autumn', 10: 'Autumn', 11: 'Autumn'
                })
                
                seasonal_stats = region_data.groupby('Season').agg({
                    'Import_Dependency': 'mean',
                    'Security_Risk_Score': 'mean'
                }).round(3)
                
                seasonal_analysis[region] = seasonal_stats.to_dict('index')
        
        results['seasonal_analysis'] = seasonal_analysis
        
        return results
    
    def create_visualizations(self):
        """Create comprehensive regional security visualizations"""
        if self.regional_timeseries.empty:
            print("No data for visualization")
            return None
        
        fig = plt.figure(figsize=(20, 16))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. Regional import dependency trends over time (top row, spans 3 columns)
        ax1 = fig.add_subplot(gs[0, :])
        
        regions = [r for r in self.regional_timeseries['Region'].unique() if r != 'Unknown']
        colors = plt.cm.Set3(np.linspace(0, 1, len(regions)))
        
        for region, color in zip(regions, colors):
            region_data = self.regional_timeseries[self.regional_timeseries['Region'] == region].sort_values('Date')
            if not region_data.empty:
                ax1.plot(region_data['Date'], region_data['Import_Dependency'] * 100, 
                        marker='o', linewidth=2, label=region, color=color)
        
        ax1.set_title('Regional Import Dependency Trends Over Time', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Date')
        ax1.set_ylabel('Import Dependency (%)')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax1.grid(True, alpha=0.3)
        ax1.tick_params(axis='x', rotation=45)
        
        # 2. Security risk evolution (middle-left)
        ax2 = fig.add_subplot(gs[1, 0])
        
        for region, color in zip(regions, colors):
            region_data = self.regional_timeseries[self.regional_timeseries['Region'] == region].sort_values('Date')
            if not region_data.empty:
                ax2.plot(region_data['Date'], region_data['Security_Risk_Score'], 
                        marker='s', linewidth=2, label=region, color=color, alpha=0.8)
        
        ax2.set_title('Regional Security Risk Evolution', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Security Risk Score')
        ax2.grid(True, alpha=0.3)
        ax2.tick_params(axis='x', rotation=45)
        
        # 3. Current regional comparison (middle-center)
        ax3 = fig.add_subplot(gs[1, 1])
        
        # Get latest data for each region
        latest_data = self.regional_timeseries.loc[
            self.regional_timeseries.groupby('Region')['Date'].idxmax()
        ]
        latest_data = latest_data[latest_data['Region'] != 'Unknown']
        
        x = np.arange(len(latest_data))
        ax3.bar(x, latest_data['Import_Dependency'] * 100, 
               color=colors[:len(latest_data)], alpha=0.7)
        ax3.set_xlabel('Regions')
        ax3.set_ylabel('Import Dependency (%)')
        ax3.set_title('Current Regional Import Dependency', fontsize=14, fontweight='bold')
        ax3.set_xticks(x)
        ax3.set_xticklabels(latest_data['Region'], rotation=45)
        ax3.grid(True, alpha=0.3)
        
        # 4. Supply diversity index (middle-right)
        ax4 = fig.add_subplot(gs[1, 2])
        
        ax4.bar(x, latest_data['Supply_Diversity_Index'], 
               color=colors[:len(latest_data)], alpha=0.7)
        ax4.set_xlabel('Regions')
        ax4.set_ylabel('Supply Diversity Index')
        ax4.set_title('Regional Supply Diversification', fontsize=14, fontweight='bold')
        ax4.set_xticks(x)
        ax4.set_xticklabels(latest_data['Region'], rotation=45)
        ax4.grid(True, alpha=0.3)
        
        # 5. Coal supply composition by region (bottom-left)
        ax5 = fig.add_subplot(gs[2, 0])
        
        supply_composition = latest_data.groupby('Region').agg({
            'Current_Month_Import': 'sum',
            'CIL_Receipt': 'sum',
            'SCCL_Receipt': 'sum',
            'Captive_Receipt': 'sum'
        })
        
        bottom = np.zeros(len(supply_composition))
        sources = ['Current_Month_Import', 'CIL_Receipt', 'SCCL_Receipt', 'Captive_Receipt']
        source_labels = ['Import', 'CIL', 'SCCL', 'Captive']
        source_colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
        
        for source, label, color in zip(sources, source_labels, source_colors):
            ax5.bar(range(len(supply_composition)), supply_composition[source], 
                   bottom=bottom, label=label, color=color, alpha=0.8)
            bottom += supply_composition[source]
        
        ax5.set_xlabel('Regions')
        ax5.set_ylabel('Coal Supply (000 Tonnes)')
        ax5.set_title('Regional Coal Supply Composition', fontsize=14, fontweight='bold')
        ax5.set_xticks(range(len(supply_composition)))
        ax5.set_xticklabels(supply_composition.index, rotation=45)
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # 6. System-wide security trends (bottom-center)
        ax6 = fig.add_subplot(gs[2, 1])
        
        if not self.monthly_regional_summary.empty:
            ax6.plot(self.monthly_regional_summary['Date'], 
                    self.monthly_regional_summary['System_Import_Dependency'] * 100,
                    marker='o', linewidth=3, color='#FF6B6B', label='Import Dependency')
            
            ax6_twin = ax6.twinx()
            ax6_twin.plot(self.monthly_regional_summary['Date'], 
                         self.monthly_regional_summary['Security_Risk_Score'],
                         marker='s', linewidth=3, color='#45B7D1', label='Risk Score')
            
            ax6.set_xlabel('Date')
            ax6.set_ylabel('System Import Dependency (%)', color='#FF6B6B')
            ax6_twin.set_ylabel('Average Risk Score', color='#45B7D1')
            ax6.set_title('System-wide Security Trends', fontsize=14, fontweight='bold')
            ax6.grid(True, alpha=0.3)
            ax6.tick_params(axis='x', rotation=45)
        
        # 7. Regional volatility analysis (bottom-right)
        ax7 = fig.add_subplot(gs[2, 2])
        
        regional_volatility = self.regional_timeseries.groupby('Region').agg({
            'Import_Dependency': 'std',
            'Security_Risk_Score': 'mean'
        })
        regional_volatility = regional_volatility[regional_volatility.index != 'Unknown']
        
        if not regional_volatility.empty:
            scatter = ax7.scatter(regional_volatility['Import_Dependency'], 
                                 regional_volatility['Security_Risk_Score'],
                                 s=100, alpha=0.7, c=range(len(regional_volatility)), 
                                 cmap='viridis')
            
            for i, region in enumerate(regional_volatility.index):
                ax7.annotate(region, 
                           (regional_volatility['Import_Dependency'].iloc[i], 
                            regional_volatility['Security_Risk_Score'].iloc[i]),
                           xytext=(5, 5), textcoords='offset points', fontsize=9)
            
            ax7.set_xlabel('Import Dependency Volatility (Std Dev)')
            ax7.set_ylabel('Average Security Risk Score')
            ax7.set_title('Regional Risk vs Volatility Matrix', fontsize=14, fontweight='bold')
            ax7.grid(True, alpha=0.3)
        
        plt.suptitle('Comprehensive Regional Energy Security Analysis', fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        
        return fig
    
    def generate_security_insights(self, analysis_results):
        """Generate key security insights"""
        insights = []
        
        if 'regional_stats' in analysis_results:
            insights.append("Regional Security Overview:")
            
            # Find most and least secure
            if 'most_secure_region' in analysis_results:
                insights.append(f"  - Most Secure Region: {analysis_results['most_secure_region']}")
            if 'least_secure_region' in analysis_results:
                insights.append(f"  - Least Secure Region: {analysis_results['least_secure_region']}")
            
            # Regional statistics
            for region, stats in analysis_results['regional_stats'].items():
                if region != 'Unknown':
                    insights.append(f"  - {region}:")
                    insights.append(f"    * Avg Import Dependency: {stats['Import_Dependency_mean']*100:.1f}%")
                    insights.append(f"    * Security Risk Score: {stats['Security_Risk_Score_mean']:.2f}")
                    insights.append(f"    * Supply Diversity: {stats['Supply_Diversity_Index_mean']:.2f}")
        
        if 'trend_analysis' in analysis_results:
            insights.append("\nTrend Analysis:")
            for region, trends in analysis_results['trend_analysis'].items():
                trend_direction = "Increasing" if trends['dependency_trend'] > 0.01 else "Decreasing" if trends['dependency_trend'] < -0.01 else "Stable"
                insights.append(f"  - {region}: {trend_direction} import dependency trend")
        
        # System-wide insights
        if hasattr(self, 'monthly_regional_summary') and not self.monthly_regional_summary.empty:
            avg_system_dependency = self.monthly_regional_summary['System_Import_Dependency'].mean() * 100
            latest_risk = self.monthly_regional_summary['Security_Risk_Score'].iloc[-1]
            
            insights.append(f"\nSystem-wide Metrics:")
            insights.append(f"  - Average System Import Dependency: {avg_system_dependency:.1f}%")
            insights.append(f"  - Current Average Risk Score: {latest_risk:.2f}")
        
        return insights
    
    def run_comprehensive_analysis(self):
        """Run the complete regional security analysis"""
        print("Starting Comprehensive Regional Security Analysis...")
        print("=" * 65)
        
        # Load data
        if not self.load_and_process_data():
            return None, None
        
        # Analyze security trends
        analysis_results = self.analyze_regional_security_trends()
        
        # Generate insights
        insights = self.generate_security_insights(analysis_results)
        
        # Print insights
        print("\nKey Security Insights:")
        print("=" * 25)
        for insight in insights:
            print(insight)
        
        # Create visualizations
        print("\nGenerating visualizations...")
        fig = self.create_visualizations()
        
        # Save results
        output_file = "comprehensive_regional_security_analysis_results.xlsx"
        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            if not self.regional_timeseries.empty:
                self.regional_timeseries.to_excel(writer, sheet_name='Regional_Timeseries', index=False)
            
            if not self.monthly_regional_summary.empty:
                self.monthly_regional_summary.to_excel(writer, sheet_name='Monthly_Summary', index=False)
            
            # Analysis results
            for key, value in analysis_results.items():
                if isinstance(value, dict) and key != 'most_secure_region' and key != 'least_secure_region':
                    df = pd.DataFrame.from_dict(value, orient='index')
                    df.to_excel(writer, sheet_name=f'Analysis_{key}')
        
        print(f"\nResults saved to: {output_file}")
        
        if fig:
            plt.savefig('comprehensive_regional_security_analysis.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        return analysis_results, fig

def main():
    """Main execution function"""
    # Initialize analyzer
    analyzer = RegionalSecurityAnalyzer(import_folder="/Users/ghanishtaggarwal/MEC+/REC/CEA/coal_import/database/", domestic_folder="/Users/ghanishtaggarwal/MEC+/REC/CEA/coal_supply/database/")
    
    # Run comprehensive analysis
    results, figure = analyzer.run_comprehensive_analysis()
    
    return results, figure

if __name__ == "__main__":
    analysis_results, figure = main()