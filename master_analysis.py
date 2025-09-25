IMPORT_FOLDER = "/Users/ghanishtaggarwal/MEC+/REC/CEA/coal_import/database/"
DOMESTIC_FOLDER = "/Users/ghanishtaggarwal/MEC+/REC/CEA/coal_supply/database/"
IMPORT_FOLDER = "/Users/ghanishtaggarwal/MEC+/REC/CEA/coal_import/database/"
DOMESTIC_FOLDER = "/Users/ghanishtaggarwal/MEC+/REC/CEA/coal_supply/database/"
"""
Master Analysis - Separate Folders Version
==========================================
Complete analysis suite that works with separate import and domestic folders
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')
from datetime import datetime
import sys
import traceback

# Import the complete ETL system
from coal_data_etl import CompleteCoalDataETL

class MasterCoalAnalyzerSeparateFolders:
    def __init__(self, import_folder=IMPORT_FOLDER, domestic_folder=DOMESTIC_FOLDER):
        self.import_folder = import_folder
        self.domestic_folder = domestic_folder
        self.analysis_results = {}
        self.figures = {}
        self.executive_summary = {}
        # Initialize ETL system
        self.etl = CompleteCoalDataETL(import_folder, domestic_folder)
        
    def run_data_validation(self):
        """Validate data availability and quality for separate folders"""
        print("Running Data Validation...")
        print("=" * 30)
        
        validation_results = {
            'import_folder_exists': Path(self.import_folder).exists(),
            'domestic_folder_exists': Path(self.domestic_folder).exists(),
            'import_files_count': 0,
            'domestic_files_count': 0,
            'data_quality_issues': []
        }
        
        # Check folders and count files
        if validation_results['import_folder_exists']:
            import_files = list(Path(self.import_folder).glob("*.xls*"))
            validation_results['import_files_count'] = len(import_files)
            print(f"✓ Import folder found: {len(import_files)} files")
        else:
            print(f"✗ Import folder not found: {self.import_folder}")
            
        if validation_results['domestic_folder_exists']:
            domestic_files = list(Path(self.domestic_folder).glob("*.xls*"))
            validation_results['domestic_files_count'] = len(domestic_files)
            print(f"✓ Domestic folder found: {len(domestic_files)} files")
        else:
            print(f"✗ Domestic folder not found: {self.domestic_folder}")
        
        # Load sample data for quality check
        try:
            sample_data = self.etl.process_all_files()
            if not sample_data.empty:
                validation_results['total_records'] = len(sample_data)
                validation_results['date_range'] = f"{sample_data['Date'].min()} to {sample_data['Date'].max()}"
                validation_results['unique_plants'] = sample_data['Clean_Plant_Name'].nunique()
                validation_results['import_records'] = len(sample_data[sample_data['Data_Source'] == 'Import'])
                validation_results['domestic_records'] = len(sample_data[sample_data['Data_Source'] == 'Domestic'])
                
                print(f"✓ Data loaded: {len(sample_data)} records")
                print(f"✓ Date range: {validation_results['date_range']}")
                print(f"✓ Unique plants: {validation_results['unique_plants']}")
                print(f"✓ Import records: {validation_results['import_records']}")
                print(f"✓ Domestic records: {validation_results['domestic_records']}")
            else:
                validation_results['data_quality_issues'].append("No data could be loaded")
        except Exception as e:
            validation_results['data_quality_issues'].append(f"Data loading error: {str(e)}")
        
        self.validation_results = validation_results
        return validation_results
    
    def load_combined_data(self):
        """Load and process all data from both folders"""
        print("\nLoading Combined Data from Both Folders...")
        print("=" * 50)
        
        try:
            self.combined_data = self.etl.process_all_files()
            
            if self.combined_data.empty:
                print("❌ No data could be loaded!")
                return False
            
            # Create monthly summary
            self.monthly_summary = self.etl.create_monthly_summary(self.combined_data)
            
            print(f"✅ Successfully loaded {len(self.combined_data)} records")
            print(f"📅 Date range: {self.combined_data['Date'].min()} to {self.combined_data['Date'].max()}")
            print(f"🏭 Unique plants: {self.combined_data['Clean_Plant_Name'].nunique()}")
            
            return True
            
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return False
    
    def run_comprehensive_analysis(self):
        """Run comprehensive analysis on the combined dataset"""
        print("\nRunning Comprehensive Analysis...")
        print("=" * 40)
        
        # Energy Mix Analysis
        print("\n1. Energy Mix Analysis...")
        try:
            energy_mix_results = self.analyze_energy_mix()
            self.analysis_results['energy_mix'] = energy_mix_results
            print("✅ Energy mix analysis completed")
        except Exception as e:
            print(f"❌ Energy mix analysis failed: {e}")
            self.analysis_results['energy_mix'] = None
        
        # Supply Risk Analysis
        print("\n2. Supply Risk Analysis...")
        try:
            risk_results = self.analyze_supply_risk()
            self.analysis_results['supply_risk'] = risk_results
            print("✅ Supply risk analysis completed")
        except Exception as e:
            print(f"❌ Supply risk analysis failed: {e}")
            self.analysis_results['supply_risk'] = None
        
        # Growth Trend Analysis
        print("\n3. Growth Trend Analysis...")
        try:
            growth_results = self.analyze_growth_trends()
            self.analysis_results['growth_trends'] = growth_results
            print("✅ Growth trend analysis completed")
        except Exception as e:
            print(f"❌ Growth trend analysis failed: {e}")
            self.analysis_results['growth_trends'] = None
        
        # Capacity Analysis
        print("\n4. Capacity Analysis...")
        try:
            capacity_results = self.analyze_capacity_utilization()
            self.analysis_results['capacity'] = capacity_results
            print("✅ Capacity analysis completed")
        except Exception as e:
            print(f"❌ Capacity analysis failed: {e}")
            self.analysis_results['capacity'] = None
    
    def analyze_energy_mix(self):
        """Analyze energy mix patterns"""
        results = {}
        
        # Separate data sources
        import_data = self.combined_data[self.combined_data['Data_Source'] == 'Import']
        domestic_data = self.combined_data[self.combined_data['Data_Source'] == 'Domestic']
        
        # Monthly totals
        if not self.monthly_summary.empty:
            results['monthly_trends'] = {
                'avg_import_share': self.monthly_summary['Import_Share'].mean(),
                'max_import_share': self.monthly_summary['Import_Share'].max(),
                'min_import_share': self.monthly_summary['Import_Share'].min(),
                'import_volatility': self.monthly_summary['Import_Share'].std(),
                'months_analyzed': len(self.monthly_summary)
            }
        
        # Plant-level analysis
        if not import_data.empty and not domestic_data.empty:
            # Merge import and domestic data by plant and date
            plant_analysis = pd.merge(
                import_data[['Clean_Plant_Name', 'Date', 'Current_Month_Import', 'Capacity_MW']],
                domestic_data[['Clean_Plant_Name', 'Date', 'Total_Domestic']],
                on=['Clean_Plant_Name', 'Date'],
                how='outer'
            ).fillna(0)
            
            plant_analysis['Total_Supply'] = plant_analysis['Current_Month_Import'] + plant_analysis['Total_Domestic']
            plant_analysis['Import_Dependency'] = np.where(
                plant_analysis['Total_Supply'] > 0,
                plant_analysis['Current_Month_Import'] / plant_analysis['Total_Supply'],
                0
            )
            
            # Plant categories
            plant_avg_dependency = plant_analysis.groupby('Clean_Plant_Name')['Import_Dependency'].mean()
            
            results['plant_categories'] = {
                'high_dependency': (plant_avg_dependency > 0.7).sum(),
                'medium_dependency': ((plant_avg_dependency >= 0.3) & (plant_avg_dependency <= 0.7)).sum(),
                'low_dependency': (plant_avg_dependency < 0.3).sum(),
                'total_plants': len(plant_avg_dependency)
            }
        
        return results
    
    def analyze_supply_risk(self):
        """Analyze supply risk patterns"""
        results = {}
        
        import_data = self.combined_data[self.combined_data['Data_Source'] == 'Import']
        domestic_data = self.combined_data[self.combined_data['Data_Source'] == 'Domestic']
        
        # Risk indicators
        if not import_data.empty:
            results['import_risk'] = {
                'total_import_capacity': import_data['Capacity_MW'].sum(),
                'high_import_plants': len(import_data[import_data['Current_Month_Import'] > 100]),
                'import_concentration': len(import_data) / self.combined_data['Clean_Plant_Name'].nunique()
            }
        
        if not domestic_data.empty:
            # Supply source diversification
            domestic_data['CIL_Share'] = domestic_data['CIL_Receipt'] / (domestic_data['Total_Domestic'] + 0.001)
            domestic_data['SCCL_Share'] = domestic_data['SCCL_Receipt'] / (domestic_data['Total_Domestic'] + 0.001)
            domestic_data['Captive_Share'] = domestic_data['Captive_Receipt'] / (domestic_data['Total_Domestic'] + 0.001)
            
            results['domestic_risk'] = {
                'avg_cil_share': domestic_data['CIL_Share'].mean(),
                'avg_sccl_share': domestic_data['SCCL_Share'].mean(),
                'avg_captive_share': domestic_data['Captive_Share'].mean(),
                'total_domestic_capacity': domestic_data['Capacity_MW'].sum()
            }
        
        return results
    
    def analyze_growth_trends(self):
        """Analyze growth trends"""
        results = {}
        
        if not self.monthly_summary.empty and len(self.monthly_summary) > 1:
            # Calculate growth rates
            self.monthly_summary = self.monthly_summary.sort_values('Date')
            
            results['system_growth'] = {
                'import_cagr': self.calculate_growth_rate(self.monthly_summary['Total_Import']),
                'domestic_cagr': self.calculate_growth_rate(self.monthly_summary['Total_Domestic']),
                'total_cagr': self.calculate_growth_rate(self.monthly_summary['Total_Coal']),
                'months_with_growth': (self.monthly_summary['Total_MoM_Change'] > 0).sum(),
                'months_with_decline': (self.monthly_summary['Total_MoM_Change'] < 0).sum()
            }
        
        return results
    
    def analyze_capacity_utilization(self):
        """Analyze capacity utilization patterns"""
        results = {}
        
        # Combine capacity data from both sources
        total_capacity = self.combined_data.groupby('Clean_Plant_Name')['Capacity_MW'].first().sum()
        total_coal = self.combined_data.groupby(['Clean_Plant_Name', 'Date']).agg({
            'Current_Month_Import': 'sum',
            'Total_Domestic': 'sum'
        }).sum().sum()
        
        results['capacity_metrics'] = {
            'total_system_capacity': total_capacity,
            'avg_coal_intensity': total_coal / total_capacity if total_capacity > 0 else 0,
            'unique_operating_plants': self.combined_data['Clean_Plant_Name'].nunique()
        }
        
        return results
    
    def calculate_growth_rate(self, series):
        """Calculate compound annual growth rate"""
        if len(series) < 2 or series.iloc[0] == 0:
            return 0
        
        periods = len(series) - 1
        start_value = series.iloc[0]
        end_value = series.iloc[-1]
        
        return ((end_value / start_value) ** (12 / periods) - 1) * 100  # Annualized
    
    def create_executive_summary(self):
        """Create executive summary from all analyses"""
        print("\nCreating Executive Summary...")
        print("=" * 35)
        
        summary = {
            'analysis_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'data_period': '',
            'key_metrics': {},
            'critical_insights': [],
            'recommendations': [],
            'risk_alerts': []
        }
        
        # Extract key metrics
        if 'energy_mix' in self.analysis_results and self.analysis_results['energy_mix']:
            energy_results = self.analysis_results['energy_mix']
            if 'monthly_trends' in energy_results:
                trends = energy_results['monthly_trends']
                summary['key_metrics']['avg_import_share'] = f"{trends.get('avg_import_share', 0):.1f}%"
                summary['critical_insights'].append(f"Average import dependency: {trends.get('avg_import_share', 0):.1f}%")
        
        if 'supply_risk' in self.analysis_results and self.analysis_results['supply_risk']:
            risk_results = self.analysis_results['supply_risk']
            if 'import_risk' in risk_results:
                summary['key_metrics']['total_import_capacity'] = f"{risk_results['import_risk'].get('total_import_capacity', 0):,.0f} MW"
        
        if 'growth_trends' in self.analysis_results and self.analysis_results['growth_trends']:
            growth_results = self.analysis_results['growth_trends']
            if 'system_growth' in growth_results:
                growth = growth_results['system_growth']
                summary['key_metrics']['total_growth_rate'] = f"{growth.get('total_cagr', 0):.1f}%"
        
        # Add period information
        if hasattr(self, 'combined_data') and not self.combined_data.empty:
            summary['data_period'] = f"{self.combined_data['Date'].min().strftime('%B %Y')} to {self.combined_data['Date'].max().strftime('%B %Y')}"
        
        # Standard recommendations
        summary['recommendations'] = [
            "Monitor import dependency levels to ensure supply security",
            "Diversify coal sources to reduce concentration risk",
            "Optimize capacity utilization across all plants",
            "Implement early warning systems for supply disruptions",
            "Regular review of energy mix strategy"
        ]
        
        self.executive_summary = summary
        return summary
    
    def create_unified_dashboard(self):
        """Create unified dashboard"""
        print("\nCreating Unified Dashboard...")
        print("=" * 35)
        
        try:
            fig = plt.figure(figsize=(20, 12))
            gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
            
            # 1. Monthly trends (top row, spans 2 columns)
            ax1 = fig.add_subplot(gs[0, :2])
            
            if hasattr(self, 'monthly_summary') and not self.monthly_summary.empty:
                months = self.monthly_summary['Date']
                ax1.plot(months, self.monthly_summary['Total_Import'], 
                        marker='o', linewidth=2, label='Import', color='#FF6B6B')
                ax1.plot(months, self.monthly_summary['Total_Domestic'], 
                        marker='s', linewidth=2, label='Domestic', color='#4ECDC4')
                ax1.set_title('Monthly Coal Supply Trends', fontsize=14, fontweight='bold')
                ax1.set_xlabel('Date')
                ax1.set_ylabel('Coal Quantity (000 Tonnes)')
                ax1.legend()
                ax1.grid(True, alpha=0.3)
                ax1.tick_params(axis='x', rotation=45)
            
            # 2. Import share evolution (top-right)
            ax2 = fig.add_subplot(gs[0, 2])
            
            if hasattr(self, 'monthly_summary') and not self.monthly_summary.empty:
                ax2.plot(months, self.monthly_summary['Import_Share'], 
                        marker='o', linewidth=2, color='#FF6B6B')
                ax2.set_title('Import Share Evolution', fontsize=14, fontweight='bold')
                ax2.set_xlabel('Date')
                ax2.set_ylabel('Import Share (%)')
                ax2.grid(True, alpha=0.3)
                ax2.tick_params(axis='x', rotation=45)
            
            # 3. Key metrics summary (middle row)
            ax3 = fig.add_subplot(gs[1, :])
            ax3.axis('off')
            
            metrics_text = "KEY METRICS SUMMARY:\n" + "="*25 + "\n"
            for key, value in self.executive_summary.get('key_metrics', {}).items():
                metrics_text += f"{key.replace('_', ' ').title()}: {value}\n"
            
            insights_text = "\nCRITICAL INSIGHTS:\n" + "="*20 + "\n"
            for insight in self.executive_summary.get('critical_insights', [])[:3]:
                insights_text += f"• {insight}\n"
            
            combined_text = metrics_text + insights_text
            
            ax3.text(0.05, 0.95, combined_text, transform=ax3.transAxes, fontsize=12,
                    verticalalignment='top', bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.7))
            
            # 4. Data source comparison (bottom left)
            ax4 = fig.add_subplot(gs[2, 0])
            
            if hasattr(self, 'combined_data') and not self.combined_data.empty:
                source_counts = self.combined_data['Data_Source'].value_counts()
                ax4.pie(source_counts.values, labels=source_counts.index, autopct='%1.1f%%',
                       colors=['#FF6B6B', '#4ECDC4'], startangle=90)
                ax4.set_title('Data Source Distribution', fontsize=14, fontweight='bold')
            
            # 5. Monthly plant activity (bottom center)
            ax5 = fig.add_subplot(gs[2, 1])
            
            if hasattr(self, 'monthly_summary') and not self.monthly_summary.empty:
                ax5.plot(months, self.monthly_summary['Total_Plants'], 
                        marker='s', linewidth=2, color='#45B7D1')
                ax5.set_title('Active Plants Over Time', fontsize=14, fontweight='bold')
                ax5.set_xlabel('Date')
                ax5.set_ylabel('Number of Plants')
                ax5.grid(True, alpha=0.3)
                ax5.tick_params(axis='x', rotation=45)
            
            # 6. Recommendations (bottom right)
            ax6 = fig.add_subplot(gs[2, 2])
            ax6.axis('off')
            
            rec_text = "RECOMMENDATIONS:\n" + "="*17 + "\n"
            for i, rec in enumerate(self.executive_summary.get('recommendations', [])[:4], 1):
                rec_text += f"{i}. {rec[:30]}...\n"
            
            ax6.text(0.05, 0.95, rec_text, transform=ax6.transAxes, fontsize=10,
                    verticalalignment='top', bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgreen", alpha=0.7))
            
            plt.suptitle('Coal Supply Chain Analytics - Executive Dashboard', 
                        fontsize=16, fontweight='bold', y=0.98)
            plt.tight_layout()
            
            self.dashboard_figure = fig
            return fig
            
        except Exception as e:
            print(f"Error creating dashboard: {e}")
            return None
    
    def save_comprehensive_results(self):
        """Save all results to comprehensive Excel report"""
        print("\nSaving Comprehensive Results...")
        print("=" * 40)
        
        output_file = f"master_coal_analysis_report_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx"
        
        try:
            with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
                # Executive Summary
                summary_df = pd.DataFrame.from_dict(self.executive_summary, orient='index').T
                summary_df.to_excel(writer, sheet_name='Executive_Summary', index=False)
                
                # Combined data
                if hasattr(self, 'combined_data') and not self.combined_data.empty:
                    self.combined_data.to_excel(writer, sheet_name='All_Data', index=False)
                
                # Monthly summary
                if hasattr(self, 'monthly_summary') and not self.monthly_summary.empty:
                    self.monthly_summary.to_excel(writer, sheet_name='Monthly_Summary', index=False)
                
                # Analysis results
                for analysis_name, results in self.analysis_results.items():
                    if results:
                        results_df = pd.DataFrame.from_dict(results, orient='index')
                        results_df.to_excel(writer, sheet_name=f'Analysis_{analysis_name}')
            
            print(f"✓ Comprehensive report saved: {output_file}")
            
        except Exception as e:
            print(f"✗ Error saving results: {e}")
    
    def run_master_analysis(self):
        """Execute the complete master analysis pipeline"""
        print("🚀 STARTING MASTER COAL ANALYSIS SUITE")
        print("="*60)
        print("Separate Folders Version")
        print("="*60)
        
        start_time = datetime.now()
        
        # Step 1: Validate data
        validation_results = self.run_data_validation()
        
        if not validation_results.get('import_folder_exists') and not validation_results.get('domestic_folder_exists'):
            print("\n❌ CRITICAL ERROR: Required data folders not found!")
            return None
        
        # Step 2: Load combined data
        if not self.load_combined_data():
            print("\n❌ CRITICAL ERROR: Could not load data!")
            return None
        
        # Step 3: Run analyses
        self.run_comprehensive_analysis()
        
        # Step 4: Create executive summary
        self.create_executive_summary()
        
        # Step 5: Create dashboard
        dashboard_fig = self.create_unified_dashboard()
        
        # Step 6: Save results
        self.save_comprehensive_results()
        
        # Step 7: Generate report
        self.generate_analysis_report()
        
        # Calculate runtime
        end_time = datetime.now()
        runtime = end_time - start_time
        
        print(f"\n🎉 MASTER ANALYSIS COMPLETED!")
        print(f"Total Runtime: {runtime}")
        
        # Show dashboard
        if dashboard_fig:
            plt.savefig(f'master_coal_analysis_dashboard_{start_time.strftime("%Y%m%d_%H%M")}.png', 
                       dpi=300, bbox_inches='tight')
            plt.show()
        
        return {
            'validation_results': validation_results,
            'analysis_results': self.analysis_results,
            'executive_summary': self.executive_summary,
            'dashboard_figure': dashboard_fig,
            'runtime': runtime
        }
    
    def generate_analysis_report(self):
        """Generate comprehensive analysis report"""
        print("\n" + "="*80)
        print("COMPREHENSIVE COAL SUPPLY CHAIN ANALYSIS REPORT")
        print("="*80)
        print(f"Generated: {self.executive_summary.get('analysis_date', 'Unknown')}")
        print(f"Data Period: {self.executive_summary.get('data_period', 'Multiple months')}")
        
        print(f"\n{'-'*60}")
        print("EXECUTIVE SUMMARY")
        print(f"{'-'*60}")
        
        # Key Metrics
        print("\nKEY SYSTEM METRICS:")
        for metric, value in self.executive_summary.get('key_metrics', {}).items():
            print(f"  • {metric.replace('_', ' ').title()}: {value}")
        
        # Critical Insights
        print("\nCRITICAL INSIGHTS:")
        for i, insight in enumerate(self.executive_summary.get('critical_insights', []), 1):
            print(f"  {i}. {insight}")
        
        # Recommendations
        print("\nSTRATEGIC RECOMMENDATIONS:")
        for i, rec in enumerate(self.executive_summary.get('recommendations', []), 1):
            print(f"  {i}. {rec}")
        
        print(f"\n{'-'*60}")
        print("END OF REPORT")
        print(f"{'-'*60}")

def main():
    """Main execution function"""
    print("Coal Supply Chain Analytics - Master Analysis Suite")
    print("=" * 60)
    print("Separate Folders Version")
    print("=" * 60)
    
    print(f"\nUsing folders:")
    print(f"  Import: {IMPORT_FOLDER}")
    print(f"  Domestic: {DOMESTIC_FOLDER}")
    # Initialize and run master analyzer
    master_analyzer = MasterCoalAnalyzerSeparateFolders()
    results = master_analyzer.run_master_analysis()
    return results

if __name__ == "__main__":
    master_results = main()