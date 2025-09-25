"""
Comprehensive Supply Risk & Dependency Time-Series Analysis
===========================================================
Analyzes supply risk and dependency patterns across multiple months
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

class SupplyRiskAnalyzer:
    def __init__(self, import_folder="folder1", domestic_folder="folder2"):
        self.etl = CompleteCoalDataETL(import_folder, domestic_folder)
        self.data = None
        # Risk thresholds
        self.risk_thresholds = {
            'high_import_dependency': 0.7,
            'high_concentration': 0.8,
            'high_volatility': 0.5,
            'critical_capacity': 1000  # MW
        }
        
    def load_and_process_data(self):
        """Load and process all monthly data"""
        print("Loading and processing all monthly data...")
        self.data = self.etl.process_all_files()
        
        if self.data.empty:
            print("No data found!")
            return False
        
        # Create plant-level risk time series
        self.plant_risk_timeseries = self.create_plant_risk_timeseries()
        
        # Create monthly risk summary
        self.monthly_risk_summary = self.create_monthly_risk_summary()
        
        return True
    
    def create_plant_risk_timeseries(self):
        """Create plant-level supply risk time series"""
        if self.data.empty:
            return pd.DataFrame()
        
        # Combine import and domestic data by plant and date
        import_data = self.data[self.data['Data_Source'] == 'Import'].copy()
        domestic_data = self.data[self.data['Data_Source'] == 'Domestic'].copy()
        
        # Merge datasets
        combined = pd.merge(
            import_data[['Clean_Plant_Name', 'Date', 'PowerUtility', 'Capacity_MW', 'Current_Month_Import', 
                        'Previous_Year_Month', 'Growth_Monthly']],
            domestic_data[['Clean_Plant_Name', 'Date', 'Total_Domestic', 'CIL_Receipt', 'SCCL_Receipt', 'Captive_Receipt']],
            on=['Clean_Plant_Name', 'Date'], 
            how='outer'
        ).fillna(0)
        
        # Calculate total supply and dependencies
        combined['Total_Supply'] = combined['Current_Month_Import'] + combined['Total_Domestic']
        
        # Import dependency ratio
        combined['Import_Dependency'] = np.where(
            combined['Total_Supply'] > 0,
            combined['Current_Month_Import'] / combined['Total_Supply'],
            0
        )
        
        # Supply concentration index (Herfindahl-Hirschman Index)
        combined['Supply_Concentration'] = np.where(
            combined['Total_Supply'] > 0,
            ((combined['Current_Month_Import'] / combined['Total_Supply']) ** 2 + 
             (combined['CIL_Receipt'] / combined['Total_Supply']) ** 2 + 
             (combined['SCCL_Receipt'] / combined['Total_Supply']) ** 2 + 
             (combined['Captive_Receipt'] / combined['Total_Supply']) ** 2),
            0
        )
        
        # Calculate rolling volatility (3-month rolling standard deviation of import dependency)
        combined = combined.sort_values(['Clean_Plant_Name', 'Date'])
        combined['Import_Volatility'] = combined.groupby('Clean_Plant_Name')['Import_Dependency'].rolling(
            window=3, min_periods=1
        ).std().reset_index(0, drop=True)
        
        # Growth volatility
        combined['Growth_Volatility'] = np.abs(combined['Growth_Monthly'].fillna(0)) / 100
        
        # System criticality (based on capacity)
        max_capacity = combined['Capacity_MW'].max()
        combined['System_Criticality'] = combined['Capacity_MW'] / max_capacity if max_capacity > 0 else 0
        
        # Overall supply risk score (0-1 scale, higher = more risk)
        combined['Supply_Risk_Score'] = (
            combined['Import_Dependency'] * 0.35 +
            combined['Supply_Concentration'] * 0.25 +
            combined['Import_Volatility'].fillna(0) * 0.20 +
            combined['Growth_Volatility'] * 0.10 +
            combined['System_Criticality'] * 0.10
        )
        
        # Risk categorization
        def categorize_risk(score):
            if score < 0.3:
                return 'Low Risk'
            elif score < 0.6:
                return 'Medium Risk'
            else:
                return 'High Risk'
        
        combined['Risk_Category'] = combined['Supply_Risk_Score'].apply(categorize_risk)
        
        # Critical flags
        combined['High_Import_Dependency_Flag'] = combined['Import_Dependency'] > self.risk_thresholds['high_import_dependency']
        combined['High_Concentration_Flag'] = combined['Supply_Concentration'] > self.risk_thresholds['high_concentration']
        combined['High_Volatility_Flag'] = combined['Import_Volatility'].fillna(0) > self.risk_thresholds['high_volatility']
        combined['Critical_Capacity_Flag'] = combined['Capacity_MW'] > self.risk_thresholds['critical_capacity']
        
        # Calculate supply resilience indicators
        combined['Supply_Diversification'] = 1 - combined['Supply_Concentration']
        combined['Import_Stability'] = 1 - combined['Import_Volatility'].fillna(0)
        
        # Trend analysis (calculate changes over time for each plant)
        combined['Risk_Score_Change'] = combined.groupby('Clean_Plant_Name')['Supply_Risk_Score'].diff()
        combined['Dependency_Change'] = combined.groupby('Clean_Plant_Name')['Import_Dependency'].diff()
        
        # Add time-based columns
        combined['Year'] = combined['Date'].dt.year
        combined['Month'] = combined['Date'].dt.month
        combined['Quarter'] = 'Q' + ((combined['Date'].dt.month - 1) // 3 + 1).astype(str)
        
        return combined
    
    def create_monthly_risk_summary(self):
        """Create monthly system-wide risk summary"""
        if self.plant_risk_timeseries.empty:
            return pd.DataFrame()
        
        # Filter plants with supply data
        active_plants = self.plant_risk_timeseries[
            self.plant_risk_timeseries['Total_Supply'] > 0
        ]
        
        monthly_summary = active_plants.groupby('Date').agg({
            'Supply_Risk_Score': ['mean', 'std', 'max'],
            'Import_Dependency': ['mean', 'std'],
            'Supply_Concentration': 'mean',
            'Import_Volatility': 'mean',
            'Total_Supply': 'sum',
            'Current_Month_Import': 'sum',
            'Capacity_MW': 'sum',
            'Clean_Plant_Name': 'count'
        }).round(4)
        
        # Flatten column names
        monthly_summary.columns = ['_'.join(col).strip() for col in monthly_summary.columns]
        monthly_summary.reset_index(inplace=True)
        
        # System-wide metrics
        monthly_summary['System_Import_Dependency'] = (
            monthly_summary['Current_Month_Import_sum'] / monthly_summary['Total_Supply_sum']
        )
        
        # Count high-risk plants
        high_risk_counts = active_plants.groupby('Date')['Risk_Category'].value_counts().unstack(fill_value=0)
        for col in ['Low Risk', 'Medium Risk', 'High Risk']:
            if col in high_risk_counts.columns:
                monthly_summary[f'{col.replace(" ", "_")}_Count'] = high_risk_counts[col].values
        
        # Critical flags summary
        flag_summary = active_plants.groupby('Date').agg({
            'High_Import_Dependency_Flag': 'sum',
            'High_Concentration_Flag': 'sum',
            'High_Volatility_Flag': 'sum',
            'Critical_Capacity_Flag': 'sum'
        })
        
        monthly_summary = pd.merge(monthly_summary, flag_summary, on='Date', how='left')
        
        # Calculate month-over-month changes
        monthly_summary = monthly_summary.sort_values('Date')
        monthly_summary['Risk_Score_Trend'] = monthly_summary['Supply_Risk_Score_mean'].diff()
        monthly_summary['Dependency_Trend'] = monthly_summary['System_Import_Dependency'].diff()
        
        return monthly_summary
    
    def analyze_supply_risk_trends(self):
        """Analyze supply risk trends over time"""
        results = {}
        
        if self.plant_risk_timeseries.empty:
            return results
        
        # System-wide risk assessment
        active_plants = self.plant_risk_timeseries[
            self.plant_risk_timeseries['Total_Supply'] > 0
        ]
        
        results['system_risk_metrics'] = {
            'total_active_plants': active_plants['Clean_Plant_Name'].nunique(),
            'avg_risk_score': active_plants['Supply_Risk_Score'].mean(),
            'avg_import_dependency': active_plants['Import_Dependency'].mean(),
            'high_risk_plants': (active_plants['Risk_Category'] == 'High Risk').sum(),
            'critical_dependency_plants': active_plants['High_Import_Dependency_Flag'].sum(),
            'system_capacity_at_risk': active_plants[active_plants['Risk_Category'] == 'High Risk']['Capacity_MW'].sum()
        }
        
        # Plant-level risk analysis
        plant_risk_analysis = active_plants.groupby('Clean_Plant_Name').agg({
            'Supply_Risk_Score': ['mean', 'std', 'max'],
            'Import_Dependency': ['mean', 'std'],
            'Supply_Concentration': 'mean',
            'Import_Volatility': 'mean',
            'Capacity_MW': 'mean',
            'Total_Supply': 'mean',
            'Date': 'count'
        }).round(3)
        
        # Flatten column names
        plant_risk_analysis.columns = ['_'.join(col).strip() for col in plant_risk_analysis.columns]
        
        # Identify high-risk plants
        results['highest_risk_plants'] = plant_risk_analysis.nlargest(10, 'Supply_Risk_Score_mean').index.tolist()
        results['most_volatile_plants'] = plant_risk_analysis.nlargest(10, 'Import_Volatility_mean').index.tolist()
        results['most_dependent_plants'] = plant_risk_analysis.nlargest(10, 'Import_Dependency_mean').index.tolist()
        results['largest_capacity_at_risk'] = plant_risk_analysis[
            plant_risk_analysis['Supply_Risk_Score_mean'] > 0.6
        ].nlargest(10, 'Capacity_MW_mean').index.tolist()
        
        # Risk concentration analysis
        risk_by_capacity = active_plants.copy()
        risk_by_capacity['Capacity_Category'] = pd.cut(
            risk_by_capacity['Capacity_MW'], 
            bins=[0, 500, 1000, 2000, float('inf')], 
            labels=['Small (<500MW)', 'Medium (500-1000MW)', 'Large (1000-2000MW)', 'Very Large (>2000MW)']
        )
        
        capacity_risk = risk_by_capacity.groupby('Capacity_Category').agg({
            'Supply_Risk_Score': 'mean',
            'Import_Dependency': 'mean',
            'Clean_Plant_Name': 'nunique',
            'Capacity_MW': 'sum'
        }).round(3)
        
        results['risk_by_capacity'] = capacity_risk.to_dict('index')
        
        # Temporal risk trends
        if len(active_plants['Date'].unique()) > 1:
            # Calculate overall trend in system risk
            monthly_avg_risk = active_plants.groupby('Date')['Supply_Risk_Score'].mean()
            
            if len(monthly_avg_risk) > 1:
                x = np.arange(len(monthly_avg_risk))
                y = monthly_avg_risk.values
                trend_coefficient = np.polyfit(x, y, 1)[0]
                
                results['risk_trend_direction'] = 'Increasing' if trend_coefficient > 0.01 else 'Decreasing' if trend_coefficient < -0.01 else 'Stable'
                results['risk_trend_magnitude'] = abs(trend_coefficient)
        
        # Seasonal risk patterns
        active_plants['Season'] = active_plants['Month'].map({
            12: 'Winter', 1: 'Winter', 2: 'Winter',
            3: 'Spring', 4: 'Spring', 5: 'Spring',
            6: 'Summer', 7: 'Summer', 8: 'Summer',
            9: 'Autumn', 10: 'Autumn', 11: 'Autumn'
        })
        
        seasonal_risk = active_plants.groupby('Season').agg({
            'Supply_Risk_Score': 'mean',
            'Import_Dependency': 'mean',
            'Import_Volatility': 'mean'
        }).round(3)
        
        results['seasonal_risk_patterns'] = seasonal_risk.to_dict('index')
        
        return results
    
    def create_visualizations(self):
        """Create comprehensive supply risk visualizations"""
        if self.plant_risk_timeseries.empty:
            print("No data for visualization")
            return None
        
        fig = plt.figure(figsize=(20, 16))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. System-wide risk evolution (top row, spans 2 columns)
        ax1 = fig.add_subplot(gs[0, :2])
        
        if not self.monthly_risk_summary.empty:
            months = self.monthly_risk_summary['Date']
            
            ax1_twin = ax1.twinx()
            
            line1 = ax1.plot(months, self.monthly_risk_summary['Supply_Risk_Score_mean'], 
                           marker='o', linewidth=2, color='#FF6B6B', label='Average Risk Score')
            line2 = ax1_twin.plot(months, self.monthly_risk_summary['System_Import_Dependency'] * 100, 
                                marker='s', linewidth=2, color='#4ECDC4', label='System Import Dependency')
            
            # Add risk bands
            ax1.fill_between(months, 0, 0.3, alpha=0.2, color='green', label='Low Risk Zone')
            ax1.fill_between(months, 0.3, 0.6, alpha=0.2, color='yellow', label='Medium Risk Zone')
            ax1.fill_between(months, 0.6, 1, alpha=0.2, color='red', label='High Risk Zone')
            
            ax1.set_xlabel('Date')
            ax1.set_ylabel('Average Risk Score', color='#FF6B6B')
            ax1_twin.set_ylabel('System Import Dependency (%)', color='#4ECDC4')
            ax1.set_title('System-wide Supply Risk Evolution', fontsize=14, fontweight='bold')
            ax1.grid(True, alpha=0.3)
            ax1.tick_params(axis='x', rotation=45)
            ax1.set_ylim(0, 1)
            
            # Combine legends
            lines = line1 + line2
            labels = [l.get_label() for l in lines]
            ax1.legend(lines, labels, loc='upper left')
        
        # 2. Risk category distribution (top-right)
        ax2 = fig.add_subplot(gs[0, 2])
        
        active_plants = self.plant_risk_timeseries[
            self.plant_risk_timeseries['Total_Supply'] > 0
        ]
        
        if not active_plants.empty:
            risk_counts = active_plants['Risk_Category'].value_counts()
            colors = ['#90EE90', '#FFD700', '#FF6B6B']  # Green, Yellow, Red
            
            ax2.pie(risk_counts.values, labels=risk_counts.index, autopct='%1.1f%%',
                   colors=colors, startangle=90)
            ax2.set_title('Overall Risk Category Distribution', fontsize=14, fontweight='bold')
        
        # 3. Risk vs dependency scatter plot (middle-left)
        ax3 = fig.add_subplot(gs[1, 0])
        
        latest_data = active_plants.loc[active_plants.groupby('Clean_Plant_Name')['Date'].idxmax()]
        
        if not latest_data.empty:
            scatter = ax3.scatter(latest_data['Import_Dependency'] * 100, 
                                 latest_data['Supply_Risk_Score'],
                                 c=latest_data['Capacity_MW'], cmap='viridis', 
                                 alpha=0.6, s=60)
            
            # Add risk threshold lines
            ax3.axhline(y=0.6, color='red', linestyle='--', alpha=0.7, label='High Risk Threshold')
            ax3.axvline(x=70, color='orange', linestyle='--', alpha=0.7, label='High Dependency Threshold')
            
            ax3.set_xlabel('Import Dependency (%)')
            ax3.set_ylabel('Supply Risk Score')
            ax3.set_title('Risk vs Dependency Matrix', fontsize=14, fontweight='bold')
            plt.colorbar(scatter, ax=ax3, label='Capacity (MW)')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        
        # 4. Top high-risk plants (middle-center)
        ax4 = fig.add_subplot(gs[1, 1])
        
        high_risk_plants = active_plants[active_plants['Risk_Category'] == 'High Risk']
        if not high_risk_plants.empty:
            top_risk = high_risk_plants.groupby('Clean_Plant_Name')['Supply_Risk_Score'].mean().nlargest(10)
            
            y_pos = np.arange(len(top_risk))
            bars = ax4.barh(y_pos, top_risk.values, color='#FF6B6B', alpha=0.7)
            
            ax4.set_yticks(y_pos)
            ax4.set_yticklabels([name[:20] + '...' if len(name) > 20 else name 
                                for name in top_risk.index])
            ax4.set_xlabel('Average Risk Score')
            ax4.set_title('Top 10 Highest Risk Plants', fontsize=14, fontweight='bold')
            ax4.grid(True, alpha=0.3)
        
        # 5. Risk by capacity category (middle-right)
        ax5 = fig.add_subplot(gs[1, 2])
        
        active_plants['Capacity_Category'] = pd.cut(
            active_plants['Capacity_MW'], 
            bins=[0, 500, 1000, 2000, float('inf')], 
            labels=['<500MW', '500-1000MW', '1000-2000MW', '>2000MW']
        )
        
        capacity_risk = active_plants.groupby('Capacity_Category').agg({
            'Supply_Risk_Score': 'mean',
            'Import_Dependency': 'mean'
        })
        
        x = np.arange(len(capacity_risk))
        width = 0.35
        
        bars1 = ax5.bar(x - width/2, capacity_risk['Supply_Risk_Score'], width, 
                       label='Risk Score', color='#FF6B6B', alpha=0.8)
        
        ax5_twin = ax5.twinx()
        bars2 = ax5_twin.bar(x + width/2, capacity_risk['Import_Dependency'], width, 
                           label='Import Dependency', color='#4ECDC4', alpha=0.8)
        
        ax5.set_xlabel('Plant Size Category')
        ax5.set_ylabel('Average Risk Score', color='#FF6B6B')
        ax5_twin.set_ylabel('Average Import Dependency', color='#4ECDC4')
        ax5.set_title('Risk Analysis by Plant Size', fontsize=14, fontweight='bold')
        ax5.set_xticks(x)
        ax5.set_xticklabels(capacity_risk.index, rotation=45)
        
        ax5.legend(loc='upper left')
        ax5_twin.legend(loc='upper right')
        ax5.grid(True, alpha=0.3)
        
        # 6. Supply volatility trends (bottom-left)
        ax6 = fig.add_subplot(gs[2, 0])
        
        if not self.monthly_risk_summary.empty:
            ax6.plot(self.monthly_risk_summary['Date'], 
                    self.monthly_risk_summary['Import_Volatility_mean'],
                    marker='o', linewidth=2, color='#9B59B6')
            ax6.fill_between(self.monthly_risk_summary['Date'], 
                           self.monthly_risk_summary['Import_Volatility_mean'],
                           alpha=0.3, color='#9B59B6')
            
            ax6.axhline(y=self.risk_thresholds['high_volatility'], color='red', 
                       linestyle='--', alpha=0.7, label='High Volatility Threshold')
            
            ax6.set_xlabel('Date')
            ax6.set_ylabel('Average Import Volatility')
            ax6.set_title('System-wide Import Volatility Trends', fontsize=14, fontweight='bold')
            ax6.legend()
            ax6.grid(True, alpha=0.3)
            ax6.tick_params(axis='x', rotation=45)
        
        # 7. Seasonal risk patterns (bottom-center)
        ax7 = fig.add_subplot(gs[2, 1])
        
        active_plants['Season'] = active_plants['Month'].map({
            12: 'Winter', 1: 'Winter', 2: 'Winter',
            3: 'Spring', 4: 'Spring', 5: 'Spring',
            6: 'Summer', 7: 'Summer', 8: 'Summer',
            9: 'Autumn', 10: 'Autumn', 11: 'Autumn'
        })
        
        seasonal_data = active_plants.groupby('Season').agg({
            'Supply_Risk_Score': 'mean',
            'Import_Dependency': 'mean'
        })
        
        x = np.arange(len(seasonal_data))
        width = 0.35
        
        bars1 = ax7.bar(x - width/2, seasonal_data['Supply_Risk_Score'], width, 
                       label='Risk Score', color='#FF6B6B', alpha=0.8)
        bars2 = ax7.bar(x + width/2, seasonal_data['Import_Dependency'], width, 
                       label='Import Dependency', color='#4ECDC4', alpha=0.8)
        
        ax7.set_xlabel('Season')
        ax7.set_ylabel('Average Values')
        ax7.set_title('Seasonal Risk Patterns', fontsize=14, fontweight='bold')
        ax7.set_xticks(x)
        ax7.set_xticklabels(seasonal_data.index)
        ax7.legend()
        ax7.grid(True, alpha=0.3)
        
        # 8. Critical capacity at risk (bottom-right)
        ax8 = fig.add_subplot(gs[2, 2])
        
        if not self.monthly_risk_summary.empty:
            # Calculate capacity at risk over time
            risk_capacity_data = []
            for date in self.monthly_risk_summary['Date']:
                date_data = active_plants[active_plants['Date'] == date]
                high_risk_capacity = date_data[date_data['Risk_Category'] == 'High Risk']['Capacity_MW'].sum()
                total_capacity = date_data['Capacity_MW'].sum()
                risk_percentage = (high_risk_capacity / total_capacity * 100) if total_capacity > 0 else 0
                risk_capacity_data.append(risk_percentage)
            
            ax8.plot(self.monthly_risk_summary['Date'], risk_capacity_data,
                    marker='o', linewidth=2, color='#FF6B6B')
            ax8.fill_between(self.monthly_risk_summary['Date'], risk_capacity_data,
                           alpha=0.3, color='#FF6B6B')
            
            ax8.set_xlabel('Date')
            ax8.set_ylabel('Capacity at High Risk (%)')
            ax8.set_title('System Capacity at Risk Trends', fontsize=14, fontweight='bold')
            ax8.grid(True, alpha=0.3)
            ax8.tick_params(axis='x', rotation=45)
        
        plt.suptitle('Comprehensive Supply Risk & Dependency Analysis', 
                    fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        
        return fig
    
    def generate_risk_insights(self, analysis_results):
        """Generate key risk insights"""
        insights = []
        
        if 'system_risk_metrics' in analysis_results:
            metrics = analysis_results['system_risk_metrics']
            
            insights.append("System Risk Overview:")
            insights.append(f"  - Total Active Plants: {metrics['total_active_plants']}")
            insights.append(f"  - Average Risk Score: {metrics['avg_risk_score']:.3f}")
            insights.append(f"  - Average Import Dependency: {metrics['avg_import_dependency']*100:.1f}%")
            insights.append(f"  - High Risk Plants: {metrics['high_risk_plants']}")
            insights.append(f"  - Critical Dependency Plants (>70%): {metrics['critical_dependency_plants']}")
            insights.append(f"  - Capacity at High Risk: {metrics['system_capacity_at_risk']:,.0f} MW")
            
            # Risk assessment
            if metrics['avg_risk_score'] < 0.3:
                risk_status = "LOW - System has good supply security"
            elif metrics['avg_risk_score'] < 0.6:
                risk_status = "MEDIUM - Some supply vulnerabilities exist"
            else:
                risk_status = "HIGH - Significant supply security concerns"
            
            insights.append(f"  - Overall Risk Assessment: {risk_status}")
        
        if 'highest_risk_plants' in analysis_results:
            insights.append(f"\nHighest Risk Plants (Need Immediate Attention):")
            for i, plant in enumerate(analysis_results['highest_risk_plants'][:5], 1):
                insights.append(f"  {i}. {plant[:50]}...")
        
        if 'largest_capacity_at_risk' in analysis_results:
            insights.append(f"\nLargest Capacity Plants at Risk:")
            for i, plant in enumerate(analysis_results['largest_capacity_at_risk'][:5], 1):
                insights.append(f"  {i}. {plant[:50]}...")
        
        if 'risk_by_capacity' in analysis_results:
            insights.append(f"\nRisk Analysis by Plant Size:")
            for size, data in analysis_results['risk_by_capacity'].items():
                insights.append(f"  - {size}: {data['Supply_Risk_Score']:.3f} avg risk, {data['Clean_Plant_Name']} plants")
        
        if 'risk_trend_direction' in analysis_results:
            insights.append(f"\nTrend Analysis:")
            insights.append(f"  - Overall Risk Trend: {analysis_results['risk_trend_direction']}")
        
        if 'seasonal_risk_patterns' in analysis_results:
            seasonal = analysis_results['seasonal_risk_patterns']
            highest_risk_season = max(seasonal.keys(), key=lambda x: seasonal[x]['Supply_Risk_Score'])
            lowest_risk_season = min(seasonal.keys(), key=lambda x: seasonal[x]['Supply_Risk_Score'])
            
            insights.append(f"\nSeasonal Risk Patterns:")
            insights.append(f"  - Highest Risk Season: {highest_risk_season}")
            insights.append(f"  - Lowest Risk Season: {lowest_risk_season}")
        
        return insights
    
    def run_comprehensive_analysis(self):
        """Run the complete supply risk analysis"""
        print("Starting Comprehensive Supply Risk Analysis...")
        print("=" * 60)
        
        # Load data
        if not self.load_and_process_data():
            return None, None
        
        # Analyze risk trends
        analysis_results = self.analyze_supply_risk_trends()
        
        # Generate insights
        insights = self.generate_risk_insights(analysis_results)
        
        # Print insights
        print("\nKey Risk Insights:")
        print("=" * 20)
        for insight in insights:
            print(insight)
        
        # Create visualizations
        print("\nGenerating visualizations...")
        fig = self.create_visualizations()
        
        # Save results
        output_file = "comprehensive_supply_risk_analysis_results.xlsx"
        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            if not self.plant_risk_timeseries.empty:
                self.plant_risk_timeseries.to_excel(writer, sheet_name='Plant_Risk_Timeseries', index=False)
            
            if not self.monthly_risk_summary.empty:
                self.monthly_risk_summary.to_excel(writer, sheet_name='Monthly_Risk_Summary', index=False)
            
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
            plt.savefig('comprehensive_supply_risk_analysis.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        return analysis_results, fig

def main():
    """Main execution function"""
    # Initialize analyzer
    analyzer = SupplyRiskAnalyzer(import_folder="/Users/ghanishtaggarwal/MEC+/REC/CEA/coal_import/database/", domestic_folder="/Users/ghanishtaggarwal/MEC+/REC/CEA/coal_supply/database/")
    
    # Run comprehensive analysis
    results, figure = analyzer.run_comprehensive_analysis()
    
    return results, figure

if __name__ == "__main__":
    analysis_results, figure = main()