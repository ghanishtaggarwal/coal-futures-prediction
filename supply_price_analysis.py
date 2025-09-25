"""
Integrated Coal Supply & Pricing Analysis
========================================
Combines energy mix data with coal pricing to generate comprehensive insights
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings('ignore')

# Import the ETL system
import sys
sys.path.append('.')
from coal_data_etl import CompleteCoalDataETL

class IntegratedCoalAnalyzer:
    def __init__(self, import_folder="folder1", domestic_folder="folder2", 
                 price_csv="Newcastle Coal Futures Historical Data.csv", 
                 price_index_xlsx="Coal Price Index_updated 992025.xlsx"):
        self.etl = CompleteCoalDataETL(import_folder, domestic_folder)
        self.price_csv = price_csv
        self.price_index_xlsx = price_index_xlsx
        
        # Data storage
        self.supply_data = None
        self.monthly_summary = None
        self.price_data = None
        self.price_index_data = None
        self.integrated_data = None
        
        # Analysis results
        self.correlations = {}
        self.economic_metrics = {}
        self.predictive_models = {}
        
    def load_price_data(self):
        """Load and process coal price data"""
        print("Loading coal price data...")
        
        # Load Newcastle Coal Futures
        try:
            self.price_data = pd.read_csv(self.price_csv)
            print(f"Newcastle futures data loaded: {self.price_data.shape}")
            
            # Clean and process price data
            self.price_data['Date'] = pd.to_datetime(self.price_data['Date'], format='%m/%d/%Y')
            
            # Clean numerical columns
            price_cols = ['Price', 'Open', 'High', 'Low']
            for col in price_cols:
                if col in self.price_data.columns:
                    self.price_data[col] = pd.to_numeric(self.price_data[col], errors='coerce')
            
            # Clean volume and change columns
            if 'Vol.' in self.price_data.columns:
                self.price_data['Volume'] = self.price_data['Vol.'].str.replace('-', '0').str.replace('K', '000').str.replace('M', '000000')
                self.price_data['Volume'] = pd.to_numeric(self.price_data['Volume'], errors='coerce')
            
            if 'Change %' in self.price_data.columns:
                self.price_data['Change_Pct'] = self.price_data['Change %'].str.replace('%', '').str.replace('-', '0')
                self.price_data['Change_Pct'] = pd.to_numeric(self.price_data['Change_Pct'], errors='coerce')
            
            # Calculate additional price metrics
            self.price_data['Price_MA_30'] = self.price_data['Price'].rolling(window=30).mean()
            self.price_data['Price_Volatility_30'] = self.price_data['Price'].rolling(window=30).std()
            self.price_data['Price_Range'] = self.price_data['High'] - self.price_data['Low']
            
            print(f"Price data date range: {self.price_data['Date'].min()} to {self.price_data['Date'].max()}")
            
        except Exception as e:
            print(f"Error loading Newcastle price data: {e}")
            self.price_data = pd.DataFrame()
        
        # Load Price Index Excel
        try:
            self.price_index_data = pd.read_excel(self.price_index_xlsx, sheet_name=0)
            print(f"Price index data loaded: {self.price_index_data.shape}")
            print(f"Price index columns: {list(self.price_index_data.columns)}")
            
            # Try to identify date column
            date_columns = [col for col in self.price_index_data.columns 
                           if 'date' in col.lower() or 'time' in col.lower() or 'period' in col.lower()]
            
            if date_columns:
                date_col = date_columns[0]
                self.price_index_data['Date'] = pd.to_datetime(self.price_index_data[date_col], errors='coerce')
                print(f"Using {date_col} as date column")
            else:
                # Try to use the second column as dates if it exists
                if len(self.price_index_data.columns) > 1:
                    second_col = self.price_index_data.columns[1]
                    try:
                        self.price_index_data['Date'] = pd.to_datetime(self.price_index_data[second_col], errors='coerce')
                        if self.price_index_data['Date'].notna().any():
                            print(f"Using {second_col} as date column")
                        else:
                            print("No valid date column found in price index data")
                            # Create a simple date range if we can't find dates
                            start_date = pd.Timestamp('2024-01-01')
                            self.price_index_data['Date'] = pd.date_range(
                                start=start_date, 
                                periods=len(self.price_index_data), 
                                freq='M'
                            )
                            print("Created monthly date range for price index")
                    except:
                        print("Could not parse dates from price index")
                        # Create a simple date range
                        start_date = pd.Timestamp('2024-01-01')
                        self.price_index_data['Date'] = pd.date_range(
                            start=start_date, 
                            periods=len(self.price_index_data), 
                            freq='M'
                        )
                        print("Created monthly date range for price index")
                else:
                    print("No obvious date column found in price index data")
                
        except Exception as e:
            print(f"Error loading price index data: {e}")
            self.price_index_data = pd.DataFrame()
        
        return True
    
    def load_supply_data(self):
        """Load and process supply data using the debug approach"""
        print("Loading supply data...")
        
        # Load raw data
        self.supply_data = self.etl.process_all_files()
        if self.supply_data.empty:
            print("No supply data found!")
            return False
        
        # Create monthly summary
        self.monthly_summary = self.etl.create_monthly_summary(self.supply_data)
        
        # Ensure we have the right columns
        self.monthly_summary = self.ensure_supply_columns(self.monthly_summary)
        
        print(f"Supply data loaded: {self.supply_data.shape}")
        print(f"Monthly summary: {self.monthly_summary.shape}")
        print(f"Supply date range: {self.monthly_summary['Date'].min()} to {self.monthly_summary['Date'].max()}")
        
        return True
    
    def ensure_supply_columns(self, df):
        """Ensure supply data has standardized column names"""
        df = df.copy()
        
        # Map common column variations
        column_mapping = {}
        for col in df.columns:
            col_lower = col.lower()
            if 'import' in col_lower and 'month' in col_lower:
                column_mapping['Import'] = col
            elif 'domestic' in col_lower and 'total' in col_lower:
                column_mapping['Domestic'] = col
            elif 'cil' in col_lower:
                column_mapping['CIL'] = col
            elif 'sccl' in col_lower:
                column_mapping['SCCL'] = col
            elif 'captive' in col_lower:
                column_mapping['Captive'] = col
        
        # Create standardized columns
        if 'Import' in column_mapping:
            df['Monthly_Import'] = df[column_mapping['Import']]
        else:
            df['Monthly_Import'] = 0
            
        if 'Domestic' in column_mapping:
            df['Monthly_Domestic'] = df[column_mapping['Domestic']]
        else:
            df['Monthly_Domestic'] = 0
        
        df['Monthly_Total'] = df['Monthly_Import'] + df['Monthly_Domestic']
        df['Import_Share'] = np.where(df['Monthly_Total'] > 0, 
                                     df['Monthly_Import'] / df['Monthly_Total'] * 100, 0)
        
        return df
    
    def integrate_data(self):
        """Integrate supply and price data"""
        print("Integrating supply and price data...")
        
        if self.monthly_summary.empty or self.price_data.empty:
            print("Cannot integrate - missing supply or price data")
            return False
        
        # Prepare supply data for integration
        supply_monthly = self.monthly_summary.copy()
        supply_monthly['Year_Month'] = supply_monthly['Date'].dt.to_period('M')
        
        # Prepare price data for integration
        price_monthly = self.price_data.copy()
        price_monthly['Year_Month'] = price_monthly['Date'].dt.to_period('M')
        
        # Aggregate price data to monthly level
        price_agg = price_monthly.groupby('Year_Month').agg({
            'Price': ['mean', 'min', 'max', 'std'],
            'Volume': 'sum',
            'Change_Pct': 'mean',
            'Price_Range': 'mean'
        }).round(2)
        
        # Flatten column names
        price_agg.columns = ['_'.join(col).strip() for col in price_agg.columns]
        price_agg = price_agg.reset_index()
        
        # Merge supply and price data
        self.integrated_data = pd.merge(
            supply_monthly, price_agg,
            on='Year_Month', how='inner'
        )
        
        print(f"Integrated dataset created: {self.integrated_data.shape}")
        print(f"Date range: {self.integrated_data['Date'].min()} to {self.integrated_data['Date'].max()}")
        
        # Calculate additional economic metrics
        if 'Price_mean' in self.integrated_data.columns and 'Monthly_Import' in self.integrated_data.columns:
            self.integrated_data['Import_Cost_Indicator'] = (
                self.integrated_data['Monthly_Import'] * self.integrated_data['Price_mean']
            )
        else:
            self.integrated_data['Import_Cost_Indicator'] = 0
        
        # Calculate rolling correlation properly
        if 'Price_mean' in self.integrated_data.columns and 'Import_Share' in self.integrated_data.columns:
            if len(self.integrated_data) >= 6:
                # Calculate correlation using a more robust method
                correlation_values = []
                for i in range(len(self.integrated_data)):
                    if i < 5:  # Not enough data for 6-period window
                        correlation_values.append(np.nan)
                    else:
                        price_window = self.integrated_data['Price_mean'].iloc[i-5:i+1]
                        import_window = self.integrated_data['Import_Share'].iloc[i-5:i+1]
                        if price_window.std() > 0 and import_window.std() > 0:
                            corr = price_window.corr(import_window)
                        else:
                            corr = np.nan
                        correlation_values.append(corr)
                
                self.integrated_data['Price_Import_Correlation'] = correlation_values
            else:
                self.integrated_data['Price_Import_Correlation'] = np.nan
        else:
            self.integrated_data['Price_Import_Correlation'] = np.nan
        
        return True
    
    def analyze_price_supply_relationships(self):
        """Analyze relationships between price and supply patterns"""
        print("Analyzing price-supply relationships...")
        
        if self.integrated_data.empty:
            return {}
        
        results = {}
        
        # Basic correlations
        correlations = {}
        price_cols = ['Price_mean', 'Price_min', 'Price_max', 'Price_std']
        supply_cols = ['Monthly_Import', 'Monthly_Domestic', 'Monthly_Total', 'Import_Share']
        
        for price_col in price_cols:
            if price_col in self.integrated_data.columns:
                for supply_col in supply_cols:
                    if supply_col in self.integrated_data.columns:
                        corr = self.integrated_data[price_col].corr(self.integrated_data[supply_col])
                        correlations[f"{price_col}_vs_{supply_col}"] = round(corr, 3)
        
        results['correlations'] = correlations
        
        # Price elasticity analysis
        if 'Price_mean' in self.integrated_data.columns and 'Monthly_Import' in self.integrated_data.columns:
            # Calculate price changes and import changes
            self.integrated_data['Price_Change'] = self.integrated_data['Price_mean'].pct_change()
            self.integrated_data['Import_Change'] = self.integrated_data['Monthly_Import'].pct_change()
            
            # Remove infinite and NaN values
            elasticity_data = self.integrated_data[
                (self.integrated_data['Price_Change'].notna()) &
                (self.integrated_data['Import_Change'].notna()) &
                (np.isfinite(self.integrated_data['Price_Change'])) &
                (np.isfinite(self.integrated_data['Import_Change'])) &
                (self.integrated_data['Price_Change'] != 0)
            ]
            
            if len(elasticity_data) > 5:
                # Price elasticity of import demand
                elasticity = (elasticity_data['Import_Change'] / elasticity_data['Price_Change']).mean()
                results['import_price_elasticity'] = round(elasticity, 3)
                
                # Regression analysis
                X = elasticity_data[['Price_mean', 'Price_std']].values
                y = elasticity_data['Monthly_Import'].values
                
                model = LinearRegression()
                model.fit(X, y)
                
                results['price_regression'] = {
                    'r_squared': round(model.score(X, y), 3),
                    'price_coefficient': round(model.coef_[0], 3),
                    'volatility_coefficient': round(model.coef_[1], 3) if len(model.coef_) > 1 else 0
                }
        
        # Seasonal price-supply patterns
        self.integrated_data['Month'] = self.integrated_data['Date'].dt.month
        self.integrated_data['Season'] = self.integrated_data['Month'].map({
            12: 'Winter', 1: 'Winter', 2: 'Winter',
            3: 'Spring', 4: 'Spring', 5: 'Spring',
            6: 'Summer', 7: 'Summer', 8: 'Summer',
            9: 'Autumn', 10: 'Autumn', 11: 'Autumn'
        })
        
        seasonal_analysis = self.integrated_data.groupby('Season').agg({
            'Price_mean': 'mean',
            'Monthly_Import': 'mean',
            'Monthly_Domestic': 'mean',
            'Import_Share': 'mean'
        }).round(2)
        
        results['seasonal_patterns'] = seasonal_analysis.to_dict('index')
        
        # Price volatility impact
        if 'Price_std' in self.integrated_data.columns:
            high_volatility = self.integrated_data['Price_std'] > self.integrated_data['Price_std'].quantile(0.75)
            low_volatility = self.integrated_data['Price_std'] < self.integrated_data['Price_std'].quantile(0.25)
            
            results['volatility_impact'] = {
                'high_volatility_import_share': self.integrated_data[high_volatility]['Import_Share'].mean(),
                'low_volatility_import_share': self.integrated_data[low_volatility]['Import_Share'].mean(),
                'volatility_correlation_with_imports': self.integrated_data['Price_std'].corr(self.integrated_data['Monthly_Import'])
            }
        
        return results
    
    def economic_efficiency_analysis(self):
        """Analyze economic efficiency of supply decisions"""
        print("Analyzing economic efficiency...")
        
        if self.integrated_data.empty:
            return {}
        
        results = {}
        
        # Cost-benefit analysis
        if 'Price_mean' in self.integrated_data.columns and 'Monthly_Import' in self.integrated_data.columns and 'Monthly_Domestic' in self.integrated_data.columns:
            # Assume domestic coal has a cost advantage (typically 20-30% lower than international prices)
            # This is a simplified assumption - in practice, you'd have actual domestic pricing data
            domestic_cost_factor = 0.75  # Assume domestic is 25% cheaper
            
            # Calculate costs with error handling
            try:
                self.integrated_data['Import_Cost'] = (
                    self.integrated_data['Monthly_Import'] * self.integrated_data['Price_mean']
                )
                
                self.integrated_data['Domestic_Estimated_Cost'] = (
                    self.integrated_data['Monthly_Domestic'] * self.integrated_data['Price_mean'] * domestic_cost_factor
                )
                
                self.integrated_data['Total_Estimated_Cost'] = (
                    self.integrated_data['Import_Cost'] + self.integrated_data['Domestic_Estimated_Cost']
                )
                
                self.integrated_data['Cost_Per_Tonne'] = np.where(
                    self.integrated_data['Monthly_Total'] > 0,
                    self.integrated_data['Total_Estimated_Cost'] / self.integrated_data['Monthly_Total'],
                    0
                )
                
                # Remove infinite values
                self.integrated_data['Cost_Per_Tonne'] = self.integrated_data['Cost_Per_Tonne'].replace([np.inf, -np.inf], np.nan)
                
                # Efficiency metrics
                cost_data = self.integrated_data['Cost_Per_Tonne'].dropna()
                if len(cost_data) > 0:
                    results['cost_efficiency'] = {
                        'avg_cost_per_tonne': round(cost_data.mean(), 2),
                        'cost_volatility': round(cost_data.std(), 2),
                        'most_efficient_month': self.integrated_data.loc[cost_data.idxmin(), 'Date'].strftime('%Y-%m') if cost_data.min() > 0 else 'N/A',
                        'least_efficient_month': self.integrated_data.loc[cost_data.idxmax(), 'Date'].strftime('%Y-%m') if cost_data.max() < np.inf else 'N/A'
                    }
                
            except Exception as e:
                print(f"Error in cost calculation: {e}")
                results['cost_efficiency'] = {'error': str(e)}
        
        # Supply security vs cost trade-off
        try:
            self.integrated_data['Supply_Diversity'] = 1 - abs(self.integrated_data['Import_Share'] - 50) / 50
            
            if 'Price_std' in self.integrated_data.columns and 'Cost_Per_Tonne' in self.integrated_data.columns:
                # Risk-adjusted efficiency
                price_std_clean = self.integrated_data['Price_std'].fillna(0)
                cost_clean = self.integrated_data['Cost_Per_Tonne'].fillna(0)
                
                self.integrated_data['Risk_Adjusted_Cost'] = (
                    cost_clean * (1 + price_std_clean / 100)
                )
                
                # Remove infinite values
                self.integrated_data['Risk_Adjusted_Cost'] = self.integrated_data['Risk_Adjusted_Cost'].replace([np.inf, -np.inf], np.nan)
                
                risk_cost_data = self.integrated_data['Risk_Adjusted_Cost'].dropna()
                supply_diversity_data = self.integrated_data['Supply_Diversity'].dropna()
                
                if len(risk_cost_data) > 0 and len(supply_diversity_data) > 0:
                    results['risk_adjusted_metrics'] = {
                        'avg_risk_adjusted_cost': round(risk_cost_data.mean(), 2),
                        'best_risk_cost_month': self.integrated_data.loc[risk_cost_data.idxmin(), 'Date'].strftime('%Y-%m') if len(risk_cost_data) > 0 else 'N/A',
                        'supply_diversity_correlation': round(supply_diversity_data.corr(risk_cost_data), 3) if len(supply_diversity_data) == len(risk_cost_data) else 'N/A'
                    }
        
        except Exception as e:
            print(f"Error in risk analysis: {e}")
            results['risk_adjusted_metrics'] = {'error': str(e)}
        
        return results
    
    def predictive_analysis(self):
        """Build predictive models for supply planning"""
        print("Building predictive models...")
        
        if self.integrated_data.empty or len(self.integrated_data) < 12:
            return {}
        
        results = {}
        
        try:
            # Prepare features for modeling
            features = []
            feature_names = []
            
            # Price features
            if 'Price_mean' in self.integrated_data.columns:
                features.append(self.integrated_data['Price_mean'].values)
                feature_names.append('Price_mean')
                
            if 'Price_std' in self.integrated_data.columns:
                features.append(self.integrated_data['Price_std'].values)
                feature_names.append('Price_volatility')
            
            # Seasonal features
            features.append(self.integrated_data['Month'].values)
            feature_names.append('Month')
            
            # Time trend
            features.append(np.arange(len(self.integrated_data)))
            feature_names.append('Time_trend')
            
            if len(features) >= 2:
                X = np.column_stack(features)
                
                # Model 1: Predict import share
                y_import_share = self.integrated_data['Import_Share'].values
                
                # Remove any NaN or infinite values
                valid_indices = np.isfinite(X).all(axis=1) & np.isfinite(y_import_share)
                X_clean = X[valid_indices]
                y_clean = y_import_share[valid_indices]
                
                if len(X_clean) > 5:
                    model_import = LinearRegression()
                    model_import.fit(X_clean, y_clean)
                    
                    results['import_share_model'] = {
                        'r_squared': round(model_import.score(X_clean, y_clean), 3),
                        'feature_importance': {
                            feature_names[i]: round(coef, 3) 
                            for i, coef in enumerate(model_import.coef_)
                        },
                        'intercept': round(model_import.intercept_, 3)
                    }
                
                # Model 2: Predict total coal demand
                y_total = self.integrated_data['Monthly_Total'].values
                valid_indices_total = np.isfinite(X).all(axis=1) & np.isfinite(y_total)
                X_total = X[valid_indices_total]
                y_total_clean = y_total[valid_indices_total]
                
                if len(X_total) > 5:
                    model_total = LinearRegression()
                    model_total.fit(X_total, y_total_clean)
                    
                    results['total_demand_model'] = {
                        'r_squared': round(model_total.score(X_total, y_total_clean), 3),
                        'feature_importance': {
                            feature_names[i]: round(coef, 3) 
                            for i, coef in enumerate(model_total.coef_)
                        },
                        'intercept': round(model_total.intercept_, 3)
                    }
        
        except Exception as e:
            print(f"Error in predictive modeling: {e}")
            results['error'] = str(e)
        
        return results
    
    def create_comprehensive_visualizations(self):
        """Create comprehensive integrated visualizations"""
        if self.integrated_data.empty:
            print("No integrated data for visualization")
            return None
        
        fig = plt.figure(figsize=(24, 20))
        gs = fig.add_gridspec(4, 4, hspace=0.3, wspace=0.3)
        
        # 1. Price vs Supply Time Series (spans 2 columns)
        ax1 = fig.add_subplot(gs[0, :2])
        
        dates = self.integrated_data['Date']
        
        # Dual y-axis plot
        ax1_twin = ax1.twinx()
        
        # Supply data
        ax1.plot(dates, self.integrated_data['Monthly_Import'], 
                color='#FF6B6B', linewidth=2, label='Monthly Import')
        ax1.plot(dates, self.integrated_data['Monthly_Domestic'], 
                color='#4ECDC4', linewidth=2, label='Monthly Domestic')
        
        # Price data
        if 'Price_mean' in self.integrated_data.columns:
            ax1_twin.plot(dates, self.integrated_data['Price_mean'], 
                         color='#FFD93D', linewidth=2, label='Coal Price', linestyle='--')
        
        ax1.set_xlabel('Date')
        ax1.set_ylabel('Coal Quantity (000 Tonnes)', color='black')
        ax1_twin.set_ylabel('Price (USD/Tonne)', color='#FFD93D')
        
        # Combine legends
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax1_twin.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
        
        ax1.set_title('Coal Supply vs Price Trends', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.tick_params(axis='x', rotation=45)
        
        # 2. Price-Import Correlation Scatter (top-right, spans 2 columns)
        ax2 = fig.add_subplot(gs[0, 2:])
        
        if 'Price_mean' in self.integrated_data.columns:
            scatter = ax2.scatter(self.integrated_data['Price_mean'], self.integrated_data['Monthly_Import'],
                                 c=self.integrated_data['Import_Share'], cmap='RdYlBu_r', 
                                 s=60, alpha=0.7)
            
            # Add trend line
            z = np.polyfit(self.integrated_data['Price_mean'], self.integrated_data['Monthly_Import'], 1)
            p = np.poly1d(z)
            ax2.plot(self.integrated_data['Price_mean'], p(self.integrated_data['Price_mean']), 
                    "r--", alpha=0.8, linewidth=2)
            
            plt.colorbar(scatter, ax=ax2, label='Import Share (%)')
            ax2.set_xlabel('Average Coal Price (USD/Tonne)')
            ax2.set_ylabel('Monthly Import (000 Tonnes)')
            ax2.set_title('Price vs Import Relationship', fontsize=14, fontweight='bold')
            ax2.grid(True, alpha=0.3)
        
        # 3. Import Share vs Price Volatility (second row, left)
        ax3 = fig.add_subplot(gs[1, 0])
        
        if 'Price_std' in self.integrated_data.columns:
            ax3.scatter(self.integrated_data['Price_std'], self.integrated_data['Import_Share'],
                       alpha=0.6, s=50, color='#9B59B6')
            
            # Add trend line
            z = np.polyfit(self.integrated_data['Price_std'].dropna(), 
                          self.integrated_data.loc[self.integrated_data['Price_std'].notna(), 'Import_Share'], 1)
            p = np.poly1d(z)
            x_trend = np.linspace(self.integrated_data['Price_std'].min(), 
                                 self.integrated_data['Price_std'].max(), 100)
            ax3.plot(x_trend, p(x_trend), "r--", alpha=0.8, linewidth=2)
            
            ax3.set_xlabel('Price Volatility (Std Dev)')
            ax3.set_ylabel('Import Share (%)')
            ax3.set_title('Import Share vs Price Volatility', fontsize=12, fontweight='bold')
            ax3.grid(True, alpha=0.3)
        
        # 4. Seasonal Price-Supply Patterns (second row, center)
        ax4 = fig.add_subplot(gs[1, 1])
        
        if 'Season' in self.integrated_data.columns and 'Price_mean' in self.integrated_data.columns:
            seasonal_data = self.integrated_data.groupby('Season').agg({
                'Price_mean': 'mean',
                'Import_Share': 'mean',
                'Monthly_Total': 'mean'
            })
            
            x = np.arange(len(seasonal_data))
            width = 0.25
            
            ax4_twin = ax4.twinx()
            
            bars1 = ax4.bar(x - width, seasonal_data['Import_Share'], width, 
                           label='Import Share (%)', color='#FF6B6B', alpha=0.7)
            bars2 = ax4_twin.bar(x, seasonal_data['Price_mean'], width, 
                               label='Avg Price', color='#FFD93D', alpha=0.7)
            
            ax4.set_xlabel('Season')
            ax4.set_ylabel('Import Share (%)', color='#FF6B6B')
            ax4_twin.set_ylabel('Price (USD/Tonne)', color='#FFD93D')
            ax4.set_xticks(x)
            ax4.set_xticklabels(seasonal_data.index)
            
            # Combined legend
            lines1, labels1 = ax4.get_legend_handles_labels()
            lines2, labels2 = ax4_twin.get_legend_handles_labels()
            ax4.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
            
            ax4.set_title('Seasonal Patterns', fontsize=12, fontweight='bold')
        
        # 5. Economic Efficiency Timeline (second row, right, spans 2 columns)
        ax5 = fig.add_subplot(gs[1, 2:])
        
        if 'Cost_Per_Tonne' in self.integrated_data.columns:
            ax5.plot(dates, self.integrated_data['Cost_Per_Tonne'], 
                    color='#2ECC71', linewidth=2, label='Cost per Tonne')
            
            if 'Risk_Adjusted_Cost' in self.integrated_data.columns:
                ax5.plot(dates, self.integrated_data['Risk_Adjusted_Cost'], 
                        color='#E74C3C', linewidth=2, label='Risk-Adjusted Cost', linestyle='--')
            
            ax5.set_xlabel('Date')
            ax5.set_ylabel('Cost (USD/Tonne)')
            ax5.set_title('Economic Efficiency Over Time', fontsize=12, fontweight='bold')
            ax5.legend()
            ax5.grid(True, alpha=0.3)
            ax5.tick_params(axis='x', rotation=45)
        
        # 6. Supply Diversity vs Cost (third row, left)
        ax6 = fig.add_subplot(gs[2, 0])
        
        if 'Supply_Diversity' in self.integrated_data.columns and 'Cost_Per_Tonne' in self.integrated_data.columns:
            scatter = ax6.scatter(self.integrated_data['Supply_Diversity'], 
                                 self.integrated_data['Cost_Per_Tonne'],
                                 alpha=0.6, s=50, color='#3498DB')
            
            ax6.set_xlabel('Supply Diversity Index')
            ax6.set_ylabel('Cost per Tonne (USD)')
            ax6.set_title('Supply Diversity vs Cost', fontsize=12, fontweight='bold')
            ax6.grid(True, alpha=0.3)
        
        # 7. Price Distribution by Import Category (third row, center)
        ax7 = fig.add_subplot(gs[2, 1])
        
        if 'Price_mean' in self.integrated_data.columns:
            # Categorize import dependency
            self.integrated_data['Import_Category'] = pd.cut(
                self.integrated_data['Import_Share'],
                bins=[0, 30, 70, 100],
                labels=['Low Import', 'Mixed', 'High Import']
            )
            
            import_categories = self.integrated_data['Import_Category'].dropna().unique()
            price_data_by_category = [
                self.integrated_data[self.integrated_data['Import_Category'] == cat]['Price_mean'].dropna()
                for cat in import_categories
            ]
            
            if price_data_by_category:
                ax7.boxplot(price_data_by_category, labels=import_categories)
                ax7.set_xlabel('Import Dependency Category')
                ax7.set_ylabel('Price (USD/Tonne)')
                ax7.set_title('Price Distribution by Import Level', fontsize=12, fontweight='bold')
                ax7.grid(True, alpha=0.3)
        
        # 8. Correlation Heatmap (third row, right, spans 2 columns)
        ax8 = fig.add_subplot(gs[2, 2:])
        
        # Select relevant columns for correlation
        corr_columns = []
        for col in ['Price_mean', 'Monthly_Import', 'Monthly_Domestic', 'Import_Share', 'Price_std']:
            if col in self.integrated_data.columns:
                corr_columns.append(col)
        
        if len(corr_columns) > 2:
            correlation_matrix = self.integrated_data[corr_columns].corr()
            
            sns.heatmap(correlation_matrix, annot=True, cmap='RdBu_r', center=0, 
                       ax=ax8, cbar_kws={'shrink': 0.8})
            ax8.set_title('Supply-Price Correlation Matrix', fontsize=12, fontweight='bold')
        
        # 9. Monthly Performance Dashboard (bottom row, spans all columns)
        ax9 = fig.add_subplot(gs[3, :])
        
        # Create a multi-metric timeline
        if len(self.integrated_data) > 0:
            # Normalize metrics for comparison
            scaler = StandardScaler()
            metrics = ['Monthly_Total', 'Import_Share', 'Price_mean']
            available_metrics = [m for m in metrics if m in self.integrated_data.columns]
            
            if available_metrics:
                normalized_data = pd.DataFrame(
                    scaler.fit_transform(self.integrated_data[available_metrics]),
                    columns=available_metrics,
                    index=self.integrated_data.index
                )
                normalized_data['Date'] = self.integrated_data['Date']
                
                for i, metric in enumerate(available_metrics):
                    ax9.plot(normalized_data['Date'], normalized_data[metric], 
                            linewidth=2, label=metric, alpha=0.8)
                
                ax9.set_xlabel('Date')
                ax9.set_ylabel('Normalized Values')
                ax9.set_title('Integrated Performance Dashboard (Normalized)', fontsize=14, fontweight='bold')
                ax9.legend()
                ax9.grid(True, alpha=0.3)
                ax9.tick_params(axis='x', rotation=45)
        
        plt.suptitle('Integrated Coal Supply & Pricing Analysis', fontsize=18, fontweight='bold', y=0.98)
        plt.tight_layout()
        
        return fig
    
    def generate_strategic_insights(self, price_supply_results, economic_results, predictive_results):
        """Generate strategic insights from integrated analysis"""
        insights = []
        
        insights.append("INTEGRATED COAL SUPPLY & PRICING ANALYSIS")
        insights.append("=" * 50)
        
        # Price-Supply Relationships
        if 'correlations' in price_supply_results:
            correlations = price_supply_results['correlations']
            key_correlations = {k: v for k, v in correlations.items() 
                              if 'Price_mean_vs_' in k and abs(v) > 0.3}
            
            if key_correlations:
                insights.append("\n🔗 Price-Supply Correlations:")
                for relation, corr in key_correlations.items():
                    direction = "positive" if corr > 0 else "negative"
                    strength = "strong" if abs(corr) > 0.7 else "moderate"
                    insights.append(f"  - {relation.replace('_', ' ')}: {corr} ({strength} {direction})")
        
        # Economic Efficiency
        if 'cost_efficiency' in economic_results:
            cost_eff = economic_results['cost_efficiency']
            insights.append(f"\n💰 Economic Efficiency:")
            insights.append(f"  - Average cost per tonne: ${cost_eff['avg_cost_per_tonne']:.2f}")
            insights.append(f"  - Cost volatility: ${cost_eff['cost_volatility']:.2f}")
            insights.append(f"  - Most efficient period: {cost_eff['most_efficient_month']}")
            insights.append(f"  - Least efficient period: {cost_eff['least_efficient_month']}")
        
        # Import Price Elasticity
        if 'import_price_elasticity' in price_supply_results:
            elasticity = price_supply_results['import_price_elasticity']
            insights.append(f"\n📊 Price Elasticity:")
            insights.append(f"  - Import price elasticity: {elasticity}")
            
            if elasticity < -1:
                insights.append("  - Import demand is highly price-sensitive (elastic)")
            elif elasticity < 0:
                insights.append("  - Import demand is moderately price-sensitive")
            else:
                insights.append("  - Unusual positive elasticity - imports increase with price")
        
        # Seasonal Patterns
        if 'seasonal_patterns' in price_supply_results:
            seasonal = price_supply_results['seasonal_patterns']
            
            # Find season with highest and lowest import share
            max_import_season = max(seasonal.keys(), key=lambda x: seasonal[x]['Import_Share'])
            min_import_season = min(seasonal.keys(), key=lambda x: seasonal[x]['Import_Share'])
            
            insights.append(f"\n🔄 Seasonal Patterns:")
            insights.append(f"  - Peak import dependency: {max_import_season} ({seasonal[max_import_season]['Import_Share']:.1f}%)")
            insights.append(f"  - Lowest import dependency: {min_import_season} ({seasonal[min_import_season]['Import_Share']:.1f}%)")
            
            # Price seasonality
            max_price_season = max(seasonal.keys(), key=lambda x: seasonal[x]['Price_mean'])
            min_price_season = min(seasonal.keys(), key=lambda x: seasonal[x]['Price_mean'])
            
            insights.append(f"  - Highest prices: {max_price_season} (${seasonal[max_price_season]['Price_mean']:.2f})")
            insights.append(f"  - Lowest prices: {min_price_season} (${seasonal[min_price_season]['Price_mean']:.2f})")
        
        # Volatility Impact
        if 'volatility_impact' in price_supply_results:
            volatility = price_supply_results['volatility_impact']
            insights.append(f"\n⚡ Price Volatility Impact:")
            insights.append(f"  - Import share during high volatility: {volatility['high_volatility_import_share']:.1f}%")
            insights.append(f"  - Import share during low volatility: {volatility['low_volatility_import_share']:.1f}%")
            
            if volatility['high_volatility_import_share'] > volatility['low_volatility_import_share']:
                insights.append("  - Higher import dependency during volatile periods")
            else:
                insights.append("  - Lower import dependency during volatile periods")
        
        # Predictive Insights
        if 'import_share_model' in predictive_results:
            model = predictive_results['import_share_model']
            insights.append(f"\n🔮 Predictive Model Performance:")
            insights.append(f"  - Import share model R²: {model['r_squared']}")
            
            if 'feature_importance' in model:
                top_features = sorted(model['feature_importance'].items(), 
                                    key=lambda x: abs(x[1]), reverse=True)[:3]
                insights.append("  - Top predictive factors:")
                for feature, importance in top_features:
                    direction = "increases" if importance > 0 else "decreases"
                    insights.append(f"    * {feature}: {direction} import share by {abs(importance):.3f}")
        
        # Strategic Recommendations
        insights.append(f"\n🎯 Strategic Recommendations:")
        
        # Based on price elasticity
        if 'import_price_elasticity' in price_supply_results:
            elasticity = price_supply_results['import_price_elasticity']
            if elasticity < -0.5:
                insights.append("  - Consider flexible sourcing strategies due to price sensitivity")
                insights.append("  - Implement price hedging for import planning")
        
        # Based on seasonality
        if 'seasonal_patterns' in price_supply_results:
            insights.append("  - Optimize import timing based on seasonal price patterns")
            insights.append("  - Build strategic inventory during low-price periods")
        
        # Based on volatility
        if 'volatility_impact' in price_supply_results:
            volatility = price_supply_results['volatility_impact']
            if abs(volatility['volatility_correlation_with_imports']) > 0.3:
                insights.append("  - Develop volatility-responsive supply strategies")
                insights.append("  - Consider domestic capacity expansion for supply security")
        
        # Risk management
        if 'risk_adjusted_metrics' in economic_results:
            insights.append("  - Focus on risk-adjusted cost optimization, not just price")
            insights.append("  - Diversify supply sources to reduce price exposure")
        
        return insights
    
    def run_comprehensive_analysis(self):
        """Run the complete integrated analysis"""
        print("Starting Integrated Coal Supply & Pricing Analysis...")
        print("=" * 60)
        
        # Load all data
        if not self.load_supply_data():
            return None, None, None
        
        if not self.load_price_data():
            return None, None, None
        
        if not self.integrate_data():
            return None, None, None
        
        # Run analyses
        price_supply_results = self.analyze_price_supply_relationships()
        economic_results = self.economic_efficiency_analysis()
        predictive_results = self.predictive_analysis()
        
        # Generate insights
        insights = self.generate_strategic_insights(price_supply_results, economic_results, predictive_results)
        
        # Print insights
        for insight in insights:
            print(insight)
        
        # Create visualizations
        print("\nGenerating integrated visualizations...")
        fig = self.create_comprehensive_visualizations()
        
        # Save comprehensive results
        output_file = "integrated_coal_analysis_results.xlsx"
        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            if not self.integrated_data.empty:
                self.integrated_data.to_excel(writer, sheet_name='Integrated_Data', index=False)
            
            if not self.monthly_summary.empty:
                self.monthly_summary.to_excel(writer, sheet_name='Supply_Summary', index=False)
            
            if not self.price_data.empty:
                self.price_data.to_excel(writer, sheet_name='Price_Data', index=False)
            
            # Analysis results
            for sheet_name, results in [
                ('Price_Supply_Analysis', price_supply_results),
                ('Economic_Analysis', economic_results),
                ('Predictive_Analysis', predictive_results)
            ]:
                if results:
                    # Convert nested dictionaries to flat structure for Excel
                    flat_results = {}
                    for key, value in results.items():
                        if isinstance(value, dict):
                            for subkey, subvalue in value.items():
                                flat_results[f"{key}_{subkey}"] = subvalue
                        else:
                            flat_results[key] = value
                    
                    results_df = pd.DataFrame(list(flat_results.items()), 
                                            columns=['Metric', 'Value'])
                    results_df.to_excel(writer, sheet_name=sheet_name, index=False)
            
            # Insights as text
            insights_df = pd.DataFrame(insights, columns=['Insights'])
            insights_df.to_excel(writer, sheet_name='Strategic_Insights', index=False)
        
        print(f"\nComprehensive results saved to: {output_file}")
        
        if fig:
            plt.savefig('integrated_coal_analysis.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        return {
            'price_supply': price_supply_results,
            'economic': economic_results,
            'predictive': predictive_results
        }, fig, insights

def main():
    """Main execution function"""
    # Initialize analyzer
    analyzer = IntegratedCoalAnalyzer(
        import_folder="/Users/ghanishtaggarwal/MEC+/REC/CEA/coal_import/database/", 
        domestic_folder="/Users/ghanishtaggarwal/MEC+/REC/CEA/coal_supply/database/",
        price_csv="Newcastle Coal Futures Historical Data.csv",
        price_index_xlsx="Coal Price Index_updated_9-9-2025.xlsx"
    )
    
    # Run comprehensive analysis
    results, figure, insights = analyzer.run_comprehensive_analysis()
    
    return results, figure, insights

if __name__ == "__main__":
    analysis_results, figure, strategic_insights = main()