"""
Energy Mix Analysis - Debug and Fix Version
===========================================
Debugs column issues and provides a robust analysis framework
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
sys.path.append('.')  # Add current directory to path
from coal_data_etl import CompleteCoalDataETL

class EnergyMixAnalyzer:
    def __init__(self, import_folder="folder1", domestic_folder="folder2"):
        self.etl = CompleteCoalDataETL(import_folder, domestic_folder)
        self.data = None
        self.monthly_summary = None
        self.column_mapping = {}  # Store actual column names
        
    def debug_data_structure(self):
        """Debug the data structure to understand column names"""
        print("DEBUGGING DATA STRUCTURE")
        print("=" * 50)
        
        # Load raw data first
        raw_data = self.etl.process_all_files()
        print(f"Raw data shape: {raw_data.shape}")
        print(f"Raw data columns: {list(raw_data.columns)}")
        print()
        
        # Check monthly summary structure
        monthly_summary = self.etl.create_monthly_summary(raw_data)
        print(f"Monthly summary shape: {monthly_summary.shape}")
        print(f"Monthly summary columns: {list(monthly_summary.columns)}")
        print()
        
        # Show sample data
        if not monthly_summary.empty:
            print("Sample monthly summary data:")
            print(monthly_summary.head())
            print()
        
        return raw_data, monthly_summary
    
    def create_column_mapping(self, monthly_summary):
        """Create mapping between expected and actual column names"""
        actual_columns = list(monthly_summary.columns)
        
        # Define expected column mappings (case-insensitive matching)
        expected_mappings = {
            'import': ['Current_Month_Import', 'import', 'Import_Coal', 'Monthly_Import'],
            'domestic': ['Total_Domestic', 'domestic', 'Domestic_Coal', 'Total_Domestic_Coal'],
            'cil': ['CIL_Receipt', 'CIL', 'cil_receipt'],
            'sccl': ['SCCL_Receipt', 'SCCL', 'sccl_receipt'],
            'captive': ['Captive_Receipt', 'Captive', 'captive_receipt'],
            'total': ['Total_Coal', 'total', 'Total_Supply'],
            'import_share': ['Import_Share', 'import_share', 'Import_Percentage']
        }
        
        mapping = {}
        
        for key, possible_names in expected_mappings.items():
            found_column = None
            for possible_name in possible_names:
                # Try exact match first
                if possible_name in actual_columns:
                    found_column = possible_name
                    break
                # Try case-insensitive match
                for actual_col in actual_columns:
                    if possible_name.lower() == actual_col.lower():
                        found_column = actual_col
                        break
                if found_column:
                    break
            
            if found_column:
                mapping[key] = found_column
                print(f"Mapped '{key}' to column: '{found_column}'")
            else:
                print(f"WARNING: Could not find column for '{key}'. Tried: {possible_names}")
        
        return mapping
    
    def load_and_process_data(self):
        """Load and process all monthly data with debugging"""
        print("Loading and processing all monthly data...")
        
        # Debug first to understand structure
        raw_data, monthly_summary = self.debug_data_structure()
        
        if monthly_summary.empty:
            print("No data found!")
            return False
        
        # Create column mapping
        self.column_mapping = self.create_column_mapping(monthly_summary)
        
        # Store the data
        self.data = raw_data
        self.monthly_summary = monthly_summary
        
        # Create calculated columns if missing
        self.monthly_summary = self.ensure_required_columns(self.monthly_summary)
        
        # Create plant-level time series
        self.plant_timeseries = self.create_plant_timeseries()
        
        return True
    
    def ensure_required_columns(self, df):
        """Ensure all required columns exist, creating them if necessary"""
        df = df.copy()
        
        # Get mapped column names
        import_col = self.column_mapping.get('import')
        domestic_col = self.column_mapping.get('domestic')
        total_col = self.column_mapping.get('total')
        import_share_col = self.column_mapping.get('import_share')
        
        # Create Total_Coal if missing
        if total_col is None and import_col and domestic_col:
            df['Total_Coal'] = df[import_col] + df[domestic_col]
            self.column_mapping['total'] = 'Total_Coal'
            print("Created Total_Coal column")
        
        # Create Import_Share if missing
        if import_share_col is None and import_col and self.column_mapping.get('total'):
            total_col = self.column_mapping['total']
            df['Import_Share'] = np.where(
                df[total_col] > 0,
                (df[import_col] / df[total_col]) * 100,
                0
            )
            self.column_mapping['import_share'] = 'Import_Share'
            print("Created Import_Share column")
        
        # Add standard column aliases for easier access
        if import_col:
            df['Current_Month_Import'] = df[import_col]
        if domestic_col:
            df['Total_Domestic'] = df[domestic_col]
        
        return df
    
    def create_plant_timeseries(self):
        """Create plant-level time series data with robust column handling"""
        if self.data.empty:
            return pd.DataFrame()
        
        try:
            # Use mapped column names
            import_col = self.column_mapping.get('import', 'Current_Month_Import')
            domestic_col = self.column_mapping.get('domestic', 'Total_Domestic')
            
            # Combine import and domestic data by plant and date
            import_data = self.data[self.data['Data_Source'] == 'Import'].copy()
            domestic_data = self.data[self.data['Data_Source'] == 'Domestic'].copy()
            
            # Get available columns for merge
            import_cols = ['Clean_Plant_Name', 'Date']
            domestic_cols = ['Clean_Plant_Name', 'Date']
            
            # Add available columns
            for col in ['PowerUtility', 'Capacity_MW']:
                if col in import_data.columns:
                    import_cols.append(col)
            
            # Add import amount column
            if import_col in import_data.columns:
                import_cols.append(import_col)
            elif 'Current_Month_Import' in import_data.columns:
                import_cols.append('Current_Month_Import')
                import_col = 'Current_Month_Import'
            
            # Add domestic columns
            for col in ['Total_Domestic', 'CIL_Receipt', 'SCCL_Receipt', 'Captive_Receipt']:
                if col in domestic_data.columns:
                    domestic_cols.append(col)
            
            # Merge by plant name and date
            combined = pd.merge(
                import_data[import_cols],
                domestic_data[domestic_cols],
                on=['Clean_Plant_Name', 'Date'], 
                how='outer'
            ).fillna(0)
            
            # Calculate energy mix metrics
            import_amount = combined[import_col] if import_col in combined.columns else 0
            domestic_amount = combined.get('Total_Domestic', 0)
            
            combined['Total_Coal'] = import_amount + domestic_amount
            combined['Import_Dependency'] = np.where(
                combined['Total_Coal'] > 0,
                import_amount / combined['Total_Coal'],
                0
            )
            
            # Supply diversification index (Herfindahl-Hirschman Index)
            # Only calculate if we have all components
            if all(col in combined.columns for col in ['CIL_Receipt', 'SCCL_Receipt', 'Captive_Receipt']):
                combined['Supply_Diversity_Index'] = np.where(
                    combined['Total_Coal'] > 0,
                    1 - ((import_amount / combined['Total_Coal']) ** 2 + 
                         (combined['CIL_Receipt'] / combined['Total_Coal']) ** 2 + 
                         (combined['SCCL_Receipt'] / combined['Total_Coal']) ** 2 + 
                         (combined['Captive_Receipt'] / combined['Total_Coal']) ** 2),
                    0
                )
            else:
                combined['Supply_Diversity_Index'] = 0
                
            return combined
            
        except Exception as e:
            print(f"Error creating plant timeseries: {e}")
            return pd.DataFrame()
    
    def safe_column_access(self, df, column_key, default_value=0):
        """Safely access columns using the mapping"""
        if column_key in self.column_mapping:
            actual_column = self.column_mapping[column_key]
            if actual_column in df.columns:
                return df[actual_column]
        
        # Try direct access as fallback
        if column_key in df.columns:
            return df[column_key]
        
        # Return default
        return pd.Series([default_value] * len(df), index=df.index)
    
    def analyze_energy_mix_trends(self):
        """Analyze energy mix trends over time with robust column handling"""
        results = {}
        
        if self.monthly_summary.empty:
            return results
        
        # Get data using safe column access
        import_data = self.safe_column_access(self.monthly_summary, 'import')
        domestic_data = self.safe_column_access(self.monthly_summary, 'domestic')
        total_data = self.safe_column_access(self.monthly_summary, 'total')
        import_share_data = self.safe_column_access(self.monthly_summary, 'import_share')
        
        # Calculate total if not available
        if total_data.sum() == 0:
            total_data = import_data + domestic_data
        
        # Calculate import share if not available
        if import_share_data.sum() == 0:
            import_share_data = np.where(total_data > 0, (import_data / total_data) * 100, 0)
        
        # System-wide trends
        results['system_trends'] = {
            'total_months': len(self.monthly_summary),
            'avg_monthly_import': import_data.mean(),
            'avg_monthly_domestic': domestic_data.mean(),
            'avg_import_share': import_share_data.mean(),
            'import_volatility': (import_data.std() / import_data.mean() * 100) if import_data.mean() > 0 else 0,
            'trend_correlation': self.monthly_summary['Date'].map(lambda x: x.toordinal()).corr(pd.Series(import_share_data))
        }
        
        # Calculate growth rates
        monthly_sorted = self.monthly_summary.sort_values('Date').copy()
        monthly_sorted['Import_Growth'] = import_data.pct_change() * 100
        monthly_sorted['Domestic_Growth'] = domestic_data.pct_change() * 100
        monthly_sorted['Total_Growth'] = total_data.pct_change() * 100
        
        # Update the monthly summary with growth rates
        self.monthly_summary = monthly_sorted
        
        # Seasonal analysis if we have Month column
        if 'Month' in self.monthly_summary.columns:
            self.monthly_summary['Season'] = self.monthly_summary['Month'].map({
                12: 'Winter', 1: 'Winter', 2: 'Winter',
                3: 'Spring', 4: 'Spring', 5: 'Spring',
                6: 'Summer', 7: 'Summer', 8: 'Summer',
                9: 'Autumn', 10: 'Autumn', 11: 'Autumn'
            })
            
            # Create temporary dataframe for seasonal analysis
            seasonal_df = self.monthly_summary.copy()
            seasonal_df['Import_Value'] = import_data
            seasonal_df['Domestic_Value'] = domestic_data
            seasonal_df['Import_Share_Value'] = import_share_data
            
            seasonal_analysis = seasonal_df.groupby('Season').agg({
                'Import_Value': 'mean',
                'Domestic_Value': 'mean',
                'Import_Share_Value': 'mean'
            }).round(2)
            
            # Rename columns for output
            seasonal_analysis.columns = ['Current_Month_Import', 'Total_Domestic', 'Import_Share']
            
            results['seasonal_patterns'] = seasonal_analysis.to_dict('index')
        
        # Plant-level analysis
        if not self.plant_timeseries.empty:
            try:
                plant_analysis = self.plant_timeseries.groupby('Clean_Plant_Name').agg({
                    'Import_Dependency': ['mean', 'std', 'min', 'max'],
                    'Supply_Diversity_Index': 'mean',
                    'Total_Coal': 'mean',
                    'Date': 'count'
                }).round(3)
                
                # Flatten column names
                plant_analysis.columns = ['_'.join(col).strip() for col in plant_analysis.columns]
                
                # Identify different plant categories
                results['plant_categories'] = {
                    'import_dependent': plant_analysis[plant_analysis['Import_Dependency_mean'] > 0.7].index.tolist(),
                    'mixed_supply': plant_analysis[(plant_analysis['Import_Dependency_mean'] >= 0.3) & 
                                                 (plant_analysis['Import_Dependency_mean'] <= 0.7)].index.tolist(),
                    'domestic_focused': plant_analysis[plant_analysis['Import_Dependency_mean'] < 0.3].index.tolist(),
                    'most_diversified': plant_analysis.nlargest(5, 'Supply_Diversity_Index_mean').index.tolist(),
                    'least_diversified': plant_analysis.nsmallest(5, 'Supply_Diversity_Index_mean').index.tolist()
                }
            except Exception as e:
                print(f"Warning: Could not complete plant-level analysis: {e}")
                results['plant_categories'] = {
                    'import_dependent': [],
                    'mixed_supply': [],
                    'domestic_focused': [],
                    'most_diversified': [],
                    'least_diversified': []
                }
        
        return results
    
    def create_visualizations(self):
        """Create comprehensive energy mix visualizations with robust column handling"""
        if self.monthly_summary.empty:
            print("No data for visualization")
            return None
        
        # Get data using safe column access
        import_data = self.safe_column_access(self.monthly_summary, 'import')
        domestic_data = self.safe_column_access(self.monthly_summary, 'domestic')
        total_data = import_data + domestic_data
        import_share_data = np.where(total_data > 0, (import_data / total_data) * 100, 0)
        
        fig = plt.figure(figsize=(20, 16))
        
        # Create a 3x3 grid
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. Monthly coal supply trends (top-left, spans 2 columns)
        ax1 = fig.add_subplot(gs[0, :2])
        
        months = self.monthly_summary['Date']
        ax1.plot(months, import_data, 
                marker='o', linewidth=2, label='Imported Coal', color='#FF6B6B')
        ax1.plot(months, domestic_data, 
                marker='s', linewidth=2, label='Domestic Coal', color='#4ECDC4')
        ax1.plot(months, total_data, 
                marker='^', linewidth=2, label='Total Coal', color='#45B7D1', linestyle='--')
        
        ax1.set_title('Monthly Coal Supply Trends', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Date')
        ax1.set_ylabel('Coal Quantity (000 Tonnes)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.tick_params(axis='x', rotation=45)
        
        # 2. Import share evolution (top-right)
        ax2 = fig.add_subplot(gs[0, 2])
        
        ax2.plot(months, import_share_data, 
                marker='o', linewidth=2, color='#FF6B6B')
        ax2.fill_between(months, import_share_data, alpha=0.3, color='#FF6B6B')
        ax2.set_title('Import Dependency Evolution', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Import Share (%)')
        ax2.grid(True, alpha=0.3)
        ax2.tick_params(axis='x', rotation=45)
        
        # 3. Seasonal patterns (middle-left) - only if we have seasonal data
        ax3 = fig.add_subplot(gs[1, 0])
        
        if 'Season' in self.monthly_summary.columns:
            seasonal_df = self.monthly_summary.copy()
            seasonal_df['Import_Data'] = import_data
            seasonal_df['Domestic_Data'] = domestic_data
            
            seasonal_summary = seasonal_df.groupby('Season').agg({
                'Import_Data': 'mean',
                'Domestic_Data': 'mean'
            })
            
            seasons = seasonal_summary.index
            x = np.arange(len(seasons))
            width = 0.35
            
            ax3.bar(x - width/2, seasonal_summary['Import_Data'], width, 
                   label='Import', color='#FF6B6B', alpha=0.8)
            ax3.bar(x + width/2, seasonal_summary['Domestic_Data'], width, 
                   label='Domestic', color='#4ECDC4', alpha=0.8)
            
            ax3.set_title('Seasonal Coal Supply Patterns', fontsize=14, fontweight='bold')
            ax3.set_xlabel('Season')
            ax3.set_ylabel('Average Coal (000 Tonnes)')
            ax3.set_xticks(x)
            ax3.set_xticklabels(seasons)
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        else:
            ax3.text(0.5, 0.5, 'Seasonal data not available', 
                    ha='center', va='center', transform=ax3.transAxes)
            ax3.set_title('Seasonal Analysis', fontsize=14, fontweight='bold')
        
        # 4. Growth rates time series (middle-center)
        ax4 = fig.add_subplot(gs[1, 1])
        
        if 'Import_Growth' in self.monthly_summary.columns:
            growth_data = self.monthly_summary.dropna(subset=['Import_Growth'])
            if not growth_data.empty:
                ax4.plot(growth_data['Date'], growth_data['Import_Growth'], 
                        marker='o', linewidth=2, label='Import Growth', color='#FF6B6B')
                if 'Domestic_Growth' in growth_data.columns:
                    ax4.plot(growth_data['Date'], growth_data['Domestic_Growth'], 
                            marker='s', linewidth=2, label='Domestic Growth', color='#4ECDC4')
                ax4.axhline(y=0, color='black', linestyle='-', alpha=0.5)
                
                ax4.set_title('Month-over-Month Growth Rates', fontsize=14, fontweight='bold')
                ax4.set_xlabel('Date')
                ax4.set_ylabel('Growth Rate (%)')
                ax4.legend()
                ax4.grid(True, alpha=0.3)
                ax4.tick_params(axis='x', rotation=45)
            else:
                ax4.text(0.5, 0.5, 'Growth data not available', 
                        ha='center', va='center', transform=ax4.transAxes)
        else:
            ax4.text(0.5, 0.5, 'Growth data not available', 
                    ha='center', va='center', transform=ax4.transAxes)
        
        # 5. Supply source composition (middle-right)
        ax5 = fig.add_subplot(gs[1, 2])
        
        latest_month_idx = self.monthly_summary['Date'].idxmax()
        latest_import = import_data.iloc[-1] if len(import_data) > 0 else 0
        latest_domestic = domestic_data.iloc[-1] if len(domestic_data) > 0 else 0
        
        # Try to get detailed breakdown if available
        latest_cil = self.safe_column_access(self.monthly_summary, 'cil').iloc[-1] if len(self.monthly_summary) > 0 else 0
        latest_sccl = self.safe_column_access(self.monthly_summary, 'sccl').iloc[-1] if len(self.monthly_summary) > 0 else 0
        latest_captive = self.safe_column_access(self.monthly_summary, 'captive').iloc[-1] if len(self.monthly_summary) > 0 else 0
        
        if latest_cil + latest_sccl + latest_captive > 0:
            sizes = [latest_import, latest_cil, latest_sccl, latest_captive]
            labels = ['Imported', 'CIL', 'SCCL', 'Captive']
        else:
            sizes = [latest_import, latest_domestic]
            labels = ['Imported', 'Domestic']
        
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'][:len(sizes)]
        
        # Remove zero values
        non_zero_data = [(size, label, color) for size, label, color in zip(sizes, labels, colors) if size > 0]
        if non_zero_data:
            sizes, labels, colors = zip(*non_zero_data)
            
            ax5.pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors, startangle=90)
            latest_date = self.monthly_summary['Date'].iloc[-1]
            ax5.set_title(f'Supply Mix - {latest_date.strftime("%B %Y")}', 
                         fontsize=14, fontweight='bold')
        else:
            ax5.text(0.5, 0.5, 'No supply data available', 
                    ha='center', va='center', transform=ax5.transAxes)
        
        # 6. Plant dependency distribution (bottom-left)
        ax6 = fig.add_subplot(gs[2, 0])
        
        if not self.plant_timeseries.empty and 'Import_Dependency' in self.plant_timeseries.columns:
            # Get latest data for each plant
            latest_plant_data = self.plant_timeseries.loc[
                self.plant_timeseries.groupby('Clean_Plant_Name')['Date'].idxmax()
            ]
            
            dependency_categories = pd.cut(latest_plant_data['Import_Dependency'], 
                                         bins=[0, 0.1, 0.3, 0.7, 1.0], 
                                         labels=['Domestic Only', 'Low Import', 'Mixed', 'High Import'])
            
            category_counts = dependency_categories.value_counts()
            
            if not category_counts.empty:
                ax6.pie(category_counts.values, labels=category_counts.index, autopct='%1.1f%%',
                       colors=['#4ECDC4', '#96CEB4', '#FFD93D', '#FF6B6B'], startangle=90)
                ax6.set_title('Plant Import Dependency Distribution', fontsize=14, fontweight='bold')
            else:
                ax6.text(0.5, 0.5, 'Plant dependency data not available', 
                        ha='center', va='center', transform=ax6.transAxes)
        else:
            ax6.text(0.5, 0.5, 'Plant data not available', 
                    ha='center', va='center', transform=ax6.transAxes)
        
        # 7. Top coal consuming plants (bottom-center)
        ax7 = fig.add_subplot(gs[2, 1])
        
        if not self.plant_timeseries.empty and 'Total_Coal' in self.plant_timeseries.columns:
            top_plants = self.plant_timeseries.groupby('Clean_Plant_Name')['Total_Coal'].mean().nlargest(10)
            
            if not top_plants.empty:
                y_pos = np.arange(len(top_plants))
                bars = ax7.barh(y_pos, top_plants.values, color='#45B7D1', alpha=0.7)
                
                ax7.set_yticks(y_pos)
                ax7.set_yticklabels([name[:20] + '...' if len(name) > 20 else name 
                                    for name in top_plants.index])
                ax7.set_xlabel('Average Monthly Coal (000 Tonnes)')
                ax7.set_title('Top 10 Coal Consuming Plants', fontsize=14, fontweight='bold')
                ax7.grid(True, alpha=0.3)
            else:
                ax7.text(0.5, 0.5, 'Plant consumption data not available', 
                        ha='center', va='center', transform=ax7.transAxes)
        else:
            ax7.text(0.5, 0.5, 'Plant data not available', 
                    ha='center', va='center', transform=ax7.transAxes)
        
        # 8. Data summary (bottom-right)
        ax8 = fig.add_subplot(gs[2, 2])
        
        # Create a simple summary table
        summary_text = f"""
Data Summary:
• Total months: {len(self.monthly_summary)}
• Date range: {self.monthly_summary['Date'].min().strftime('%b %Y')} - {self.monthly_summary['Date'].max().strftime('%b %Y')}
• Avg monthly import: {import_data.mean():.0f}k tonnes
• Avg monthly domestic: {domestic_data.mean():.0f}k tonnes
• Avg import share: {import_share_data.mean():.1f}%
• Total plants: {len(self.plant_timeseries['Clean_Plant_Name'].unique()) if not self.plant_timeseries.empty else 'N/A'}
        """.strip()
        
        ax8.text(0.05, 0.95, summary_text, transform=ax8.transAxes, 
                fontsize=11, verticalalignment='top', fontfamily='monospace')
        ax8.set_xlim(0, 1)
        ax8.set_ylim(0, 1)
        ax8.axis('off')
        ax8.set_title('Analysis Summary', fontsize=14, fontweight='bold')
        
        plt.suptitle('Comprehensive Energy Mix Analysis - Time Series', fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        
        return fig
    
    def generate_insights(self, analysis_results):
        """Generate key insights from the analysis"""
        insights = []
        
        if 'system_trends' in analysis_results:
            trends = analysis_results['system_trends']
            
            insights.append(f"System Overview:")
            insights.append(f"  - Analyzed {trends['total_months']} months of data")
            insights.append(f"  - Average monthly import: {trends['avg_monthly_import']:,.0f} thousand tonnes")
            insights.append(f"  - Average import share: {trends['avg_import_share']:.1f}%")
            insights.append(f"  - Import volatility: {trends['import_volatility']:.1f}%")
            
            if trends['trend_correlation'] > 0.5:
                insights.append(f"  - Strong increasing trend in import dependency")
            elif trends['trend_correlation'] < -0.5:
                insights.append(f"  - Strong decreasing trend in import dependency")
            else:
                insights.append(f"  - Stable import dependency pattern")
        
        if 'seasonal_patterns' in analysis_results:
            seasonal = analysis_results['seasonal_patterns']
            if seasonal:
                max_import_season = max(seasonal.keys(), key=lambda x: seasonal[x]['Import_Share'])
                min_import_season = min(seasonal.keys(), key=lambda x: seasonal[x]['Import_Share'])
                
                insights.append(f"\nSeasonal Patterns:")
                insights.append(f"  - Highest import dependency in {max_import_season}: {seasonal[max_import_season]['Import_Share']:.1f}%")
                insights.append(f"  - Lowest import dependency in {min_import_season}: {seasonal[min_import_season]['Import_Share']:.1f}%")
        
        if 'plant_categories' in analysis_results:
            categories = analysis_results['plant_categories']
            insights.append(f"\nPlant Categorization:")
            insights.append(f"  - Import dependent plants (>70%): {len(categories['import_dependent'])}")
            insights.append(f"  - Mixed supply plants (30-70%): {len(categories['mixed_supply'])}")
            insights.append(f"  - Domestic focused plants (<30%): {len(categories['domestic_focused'])}")
        
        return insights
    
    def run_comprehensive_analysis(self):
        """Run the complete energy mix analysis with debugging"""
        print("Starting Comprehensive Energy Mix Analysis (Debug Version)...")
        print("=" * 60)
        
        # Load data with debugging
        if not self.load_and_process_data():
            return None, None
        
        print(f"\nColumn mapping established: {self.column_mapping}")
        print(f"Final monthly summary columns: {list(self.monthly_summary.columns)}")
        
        # Analyze trends
        analysis_results = self.analyze_energy_mix_trends()
        
        # Generate insights
        insights = self.generate_insights(analysis_results)
        
        # Print insights
        print("\nKey Insights:")
        print("=" * 20)
        for insight in insights:
            print(insight)
        
        # Create visualizations
        print("\nGenerating visualizations...")
        fig = self.create_visualizations()
        
        # Save results
        output_file = "comprehensive_energy_mix_analysis_results_debug.xlsx"
        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            if not self.monthly_summary.empty:
                self.monthly_summary.to_excel(writer, sheet_name='Monthly_Summary', index=False)
            
            if not self.plant_timeseries.empty:
                self.plant_timeseries.to_excel(writer, sheet_name='Plant_Timeseries', index=False)
            
            # Column mapping
            mapping_df = pd.DataFrame(list(self.column_mapping.items()), 
                                    columns=['Expected_Column', 'Actual_Column'])
            mapping_df.to_excel(writer, sheet_name='Column_Mapping', index=False)
            
            # Analysis results
            for key, value in analysis_results.items():
                if isinstance(value, dict):
                    try:
                        df = pd.DataFrame.from_dict(value, orient='index')
                        df.to_excel(writer, sheet_name=f'Analysis_{key}')
                    except:
                        # If conversion fails, save as text
                        text_df = pd.DataFrame({'Key': list(value.keys()), 'Value': list(value.values())})
                        text_df.to_excel(writer, sheet_name=f'Analysis_{key}', index=False)
        
        print(f"\nResults saved to: {output_file}")
        print("Column mapping and debug info included in the Excel file")
        
        if fig:
            plt.savefig('comprehensive_energy_mix_analysis_debug.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        return analysis_results, fig

def main():
    """Main execution function"""
    # Initialize analyzer with debug version
    analyzer = EnergyMixAnalyzer(
        import_folder="/Users/ghanishtaggarwal/MEC+/REC/CEA/coal_import/database/", 
        domestic_folder="/Users/ghanishtaggarwal/MEC+/REC/CEA/coal_supply/database/"
    )
    
    # Run comprehensive analysis
    results, figure = analyzer.run_comprehensive_analysis()
    
    return results, figure

if __name__ == "__main__":
    analysis_results, figure = main()