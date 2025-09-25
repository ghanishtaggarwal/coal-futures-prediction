"""
Indian Coal Price Analysis - Modified for Local Data
===================================================
Focus on economically meaningful patterns and relationships
using Indian-specific economic data.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from datetime import datetime
from statsmodels.tsa.stattools import coint
from sklearn.preprocessing import StandardScaler
import openpyxl
warnings.filterwarnings('ignore')

class IndianCoalAnalyzer:
    """Focus on economically meaningful coal price analysis using Indian data."""
    
    def __init__(self):
        self.data = None
        self.insights = {}
    
    def load_indian_data(self):
        """Load Indian coal and related economic data from local files."""
        
        print("Loading Indian economic dataset...")
        all_data = {}
        
        try:
            # 1. Load Newcastle Coal Futures Data
            print("  → Loading coal futures data...")
            coal_df = pd.read_csv('Newcastle Coal Futures Historical Data.csv')
            # Convert date and clean price data
            coal_df['Date'] = pd.to_datetime(coal_df['Date'], format='%m/%d/%Y')
            coal_df.set_index('Date', inplace=True)
            coal_df['Price'] = pd.to_numeric(coal_df['Price'], errors='coerce')
            # Sort by date (oldest first)
            coal_df.sort_index(inplace=True)
            all_data['coal'] = coal_df['Price'].dropna()
            print(f"    ✓ Coal: {len(all_data['coal'])} observations")
            
            # 2. Load CPI Data (General Index)
            print("  → Loading CPI data...")
            try:
                cpi_df = pd.read_csv('CPIndex_Jan13-To-Aug25.csv', skiprows=1)  # Skip the base year info
                cpi_df = cpi_df[cpi_df['State'] == 'ALL India'].copy()
                cpi_df = cpi_df[cpi_df['Description'] == 'General Index (All Groups)'].copy()
                # Create date column
                cpi_df['Date'] = pd.to_datetime(cpi_df['Year'].astype(str) + '-' + cpi_df['Month'], format='%Y-%B')
                cpi_df.set_index('Date', inplace=True)
                cpi_df['Combined'] = pd.to_numeric(cpi_df['Combined'], errors='coerce')
                cpi_df.sort_index(inplace=True)
                all_data['cpi'] = cpi_df['Combined'].dropna()
                print(f"    ✓ CPI: {len(all_data['cpi'])} observations")
            except Exception as e:
                print(f"    ✗ CPI: Error loading data - {e}")
            
            # 3. Load Electricity Price Index
            print("  → Loading electricity price data...")
            try:
                elec_df = pd.read_csv('CPIndex_Jan13-To-Aug25_electricity.csv', skiprows=1)
                elec_df = elec_df[elec_df['State'] == 'ALL India'].copy()
                elec_df = elec_df[elec_df['Description'] == 'Fuel and light'].copy()
                elec_df['Date'] = pd.to_datetime(elec_df['Year'].astype(str) + '-' + elec_df['Month'], format='%Y-%B')
                elec_df.set_index('Date', inplace=True)
                elec_df['Combined'] = pd.to_numeric(elec_df['Combined'], errors='coerce')
                elec_df.sort_index(inplace=True)
                all_data['electricity'] = elec_df['Combined'].dropna()
                print(f"    ✓ Electricity: {len(all_data['electricity'])} observations")
            except Exception as e:
                print(f"    ✗ Electricity: Error loading data - {e}")
            
            # 4. Load Oil Price Data
            print("  → Loading oil price data...")
            try:
                oil_df = pd.read_excel('Imported Crude Oil Price Trend.xlsx')
                # Clean and convert year format (e.g., "2005-06" to date)
                oil_df = oil_df.dropna(subset=['Year'])  # Remove rows with NaN years
                oil_df['Year'] = oil_df['Year'].astype(str)  # Convert to string first
                # Extract first year from formats like "2005-06"
                oil_df['Year_Clean'] = oil_df['Year'].str.split('-').str[0]
                # Convert to numeric, handling any remaining issues
                oil_df['Year_Num'] = pd.to_numeric(oil_df['Year_Clean'], errors='coerce')
                oil_df = oil_df.dropna(subset=['Year_Num'])  # Remove invalid years
                oil_df['Date'] = pd.to_datetime(oil_df['Year_Num'], format='%Y')
                oil_df.set_index('Date', inplace=True)
                oil_df['Price USD per bbl'] = pd.to_numeric(oil_df['Price USD per bbl'], errors='coerce')
                oil_df.sort_index(inplace=True)
                all_data['oil'] = oil_df['Price USD per bbl'].dropna()
                print(f"    ✓ Oil: {len(all_data['oil'])} observations")
            except Exception as e:
                print(f"    ✗ Oil: Error loading data - {e}")
            
            # 5. Load GDP Data
            print("  → Loading GDP data...")
            try:
                gdp_df = pd.read_excel('National_GDP_Trends_1758199545276.xlsx')
                # Clean and convert year format
                gdp_df = gdp_df.dropna(subset=['Year'])  # Remove rows with NaN years
                gdp_df['Year'] = gdp_df['Year'].astype(str)  # Convert to string first
                # Extract first year from formats like "1950-51"
                gdp_df['Year_Clean'] = gdp_df['Year'].str.split('-').str[0]
                # Convert to numeric, handling any remaining issues
                gdp_df['Year_Num'] = pd.to_numeric(gdp_df['Year_Clean'], errors='coerce')
                gdp_df = gdp_df.dropna(subset=['Year_Num'])  # Remove invalid years
                gdp_df['Date'] = pd.to_datetime(gdp_df['Year_Num'], format='%Y')
                gdp_df.set_index('Date', inplace=True)
                gdp_df['Price (in Crores)'] = pd.to_numeric(gdp_df['Price (in Crores)'], errors='coerce')
                gdp_df.sort_index(inplace=True)
                all_data['gdp'] = gdp_df['Price (in Crores)'].dropna()
                print(f"    ✓ GDP: {len(all_data['gdp'])} observations")
            except Exception as e:
                print(f"    ✗ GDP: Error loading data - {e}")
            
            # 6. Load Industrial Production Index
            print("  → Loading industrial production data...")
            try:
                ind_df = pd.read_excel('Index_of_Industrial_Production_1758199767474.xlsx')
                # Process industrial production data (structure may vary)
                if 'Date' in ind_df.columns or 'Year' in ind_df.columns:
                    if 'Year' in ind_df.columns:
                        # Clean year data first
                        ind_df = ind_df.dropna(subset=['Year'])
                        ind_df['Year'] = ind_df['Year'].astype(str)
                        # Handle fiscal year formats
                        ind_df['Year_Clean'] = ind_df['Year'].str.split('-').str[0]
                        ind_df['Year_Num'] = pd.to_numeric(ind_df['Year_Clean'], errors='coerce')
                        ind_df = ind_df.dropna(subset=['Year_Num'])
                        ind_df['Date'] = pd.to_datetime(ind_df['Year_Num'], format='%Y', errors='coerce')
                    else:
                        ind_df['Date'] = pd.to_datetime(ind_df['Date'], errors='coerce')
                    
                    # Remove rows with invalid dates
                    ind_df = ind_df.dropna(subset=['Date'])
                    ind_df.set_index('Date', inplace=True)
                    
                    # Find the main index column (typically contains "Index" in name)
                    index_cols = [col for col in ind_df.columns if 'Index' in col or 'Production' in col]
                    if index_cols:
                        ind_df[index_cols[0]] = pd.to_numeric(ind_df[index_cols[0]], errors='coerce')
                        ind_df.sort_index(inplace=True)
                        clean_data = ind_df[index_cols[0]].dropna()
                        if len(clean_data) > 0:
                            all_data['industrial'] = clean_data
                            print(f"    ✓ Industrial Production: {len(all_data['industrial'])} observations")
                        else:
                            print("    ✗ Industrial Production: No valid data after cleaning")
                    else:
                        print("    ✗ Industrial Production: No suitable index column found")
                else:
                    print("    ✗ Industrial Production: No date column found")
            except Exception as e:
                print(f"    ✗ Industrial Production: Error - {e}")
            
            # 7. Load Gas Price Data
            print("  → Loading gas price data...")
            try:
                gas_df = pd.read_excel('Gas Prices Trend For Region.xlsx')
                # Process gas data (structure may vary)
                if len(gas_df) > 0 and len(gas_df.columns) >= 2:
                    # Assume first column is date/year, second is price
                    gas_df = gas_df.dropna(subset=[gas_df.columns[0]])  # Remove NaN dates
                    gas_df.iloc[:, 0] = pd.to_datetime(gas_df.iloc[:, 0], errors='coerce')
                    gas_df = gas_df.dropna(subset=[gas_df.columns[0]])  # Remove invalid dates
                    gas_df.set_index(gas_df.columns[0], inplace=True)
                    gas_df.iloc[:, 0] = pd.to_numeric(gas_df.iloc[:, 0], errors='coerce')
                    gas_df.sort_index(inplace=True)
                    clean_data = gas_df.iloc[:, 0].dropna()
                    if len(clean_data) > 0:
                        all_data['natgas'] = clean_data
                        print(f"    ✓ Natural Gas: {len(all_data['natgas'])} observations")
                    else:
                        print("    ✗ Natural Gas: No valid data after cleaning")
                else:
                    print("    ✗ Natural Gas: Insufficient data")
            except Exception as e:
                print(f"    ✗ Natural Gas: Error - {e}")
            
            # 8. Load Steel Production Data
            print("  → Loading steel production data...")
            try:
                steel_df = pd.read_excel('Iron & Steel Industrywise Capacity and Production_1758266144533.xlsx')
                # Process steel data (structure may vary)
                if len(steel_df) > 0:
                    # Look for date and production columns
                    date_cols = [col for col in steel_df.columns if any(x in str(col).lower() for x in ['year', 'date', 'time'])]
                    prod_cols = [col for col in steel_df.columns if any(x in str(col).lower() for x in ['production', 'capacity', 'steel'])]
                    
                    if date_cols and prod_cols:
                        # Clean date data
                        steel_df = steel_df.dropna(subset=[date_cols[0]])
                        steel_df[date_cols[0]] = pd.to_datetime(steel_df[date_cols[0]], errors='coerce')
                        steel_df = steel_df.dropna(subset=[date_cols[0]])  # Remove invalid dates
                        steel_df.set_index(date_cols[0], inplace=True)
                        steel_df[prod_cols[0]] = pd.to_numeric(steel_df[prod_cols[0]], errors='coerce')
                        steel_df.sort_index(inplace=True)
                        clean_data = steel_df[prod_cols[0]].dropna()
                        if len(clean_data) > 0:
                            all_data['steel'] = clean_data
                            print(f"    ✓ Steel: {len(all_data['steel'])} observations")
                        else:
                            print("    ✗ Steel: No valid data after cleaning")
                    else:
                        print("    ✗ Steel: Could not identify date/production columns")
                else:
                    print("    ✗ Steel: No data found")
            except Exception as e:
                print(f"    ✗ Steel: Error - {e}")
                
        except Exception as e:
            print(f"Critical error in main data loading: {e}")
            print("Attempting to load minimal dataset...")
            
            # Try to load at least coal data as fallback
            try:
                coal_df = pd.read_csv('Newcastle Coal Futures Historical Data.csv')
                coal_df['Date'] = pd.to_datetime(coal_df['Date'], format='%m/%d/%Y', errors='coerce')
                coal_df = coal_df.dropna(subset=['Date'])
                coal_df.set_index('Date', inplace=True)
                coal_df['Price'] = pd.to_numeric(coal_df['Price'], errors='coerce')
                coal_df.sort_index(inplace=True)
                all_data['coal'] = coal_df['Price'].dropna()
                print(f"    ✓ Minimal coal data loaded: {len(all_data['coal'])} observations")
            except Exception as e2:
                print(f"    ✗ Could not load any data: {e2}")
                return False
        
        if 'coal' not in all_data:
            print("CRITICAL: No coal data available")
            return False
        
        # Resample all data to monthly frequency and align dates
        print("\n  → Aligning data frequencies...")
        aligned_data = {}
        
        # Handle case where we only have coal data
        if len(all_data) == 1 and 'coal' in all_data:
            print("    Only coal data available - proceeding with single series analysis")
            coal_resampled = all_data['coal'].resample('M').last()
            if len(coal_resampled) > 12:
                aligned_data['coal'] = coal_resampled
                print(f"    ✓ coal: {len(aligned_data['coal'])} monthly observations")
        else:
            # Find common date range
            min_date = None
            max_date = None
            
            for name, series in all_data.items():
                if len(series) > 0:
                    series_min = series.index.min()
                    series_max = series.index.max()
                    
                    if min_date is None or series_min > min_date:
                        min_date = series_min
                    if max_date is None or series_max < max_date:
                        max_date = series_max
            
            if min_date is not None and max_date is not None:
                print(f"    Common date range: {min_date.date()} to {max_date.date()}")
                
                # Resample and align all series
                for name, series in all_data.items():
                    try:
                        # Ensure the series index contains only valid dates (no NaT values)
                        series = series[series.index.notna()]
                        
                        if len(series) == 0:
                            print(f"    ✗ {name}: No valid dates after cleaning")
                            continue
                        
                        # Resample to monthly frequency (last day of month)
                        if name == 'coal':
                            # Coal data is daily, resample to monthly
                            resampled = series.resample('M').last()
                        elif name in ['oil', 'gdp', 'industrial', 'steel']:
                            # Annual data, forward fill to monthly
                            resampled = series.resample('M').ffill()
                        else:
                            # Monthly data, just ensure monthly frequency
                            resampled = series.resample('M').last()
                        
                        # Filter to common date range and remove any remaining NaT values
                        resampled = resampled[(resampled.index >= min_date) & (resampled.index <= max_date)]
                        resampled = resampled[resampled.index.notna()]
                        
                        if len(resampled) > 6:  # At least 6 months of data
                            aligned_data[name] = resampled
                            print(f"    ✓ {name}: {len(aligned_data[name])} monthly observations")
                        else:
                            print(f"    ✗ {name}: Insufficient aligned data ({len(resampled)} points)")
                            
                    except Exception as e:
                        print(f"    ✗ {name}: Resampling error - {e}")
                        # Try alternative resampling approach
                        try:
                            clean_series = series[series.index.notna()]
                            if len(clean_series) > 0:
                                simple_resample = clean_series.resample('M').mean()
                                simple_resample = simple_resample[simple_resample.index.notna()]
                                if len(simple_resample) > 6:
                                    aligned_data[name] = simple_resample
                                    print(f"    ✓ {name}: {len(aligned_data[name])} observations (fallback method)")
                        except Exception as e2:
                            print(f"    ✗ {name}: Fallback resampling also failed - {e2}")
            else:
                print("    Could not determine common date range, using individual series")
                # Fallback: just resample each series individually
                for name, series in all_data.items():
                    try:
                        if name == 'coal':
                            resampled = series.resample('M').last()
                        else:
                            resampled = series.resample('M').mean()
                        
                        if len(resampled) > 6:
                            aligned_data[name] = resampled
                            print(f"    ✓ {name}: {len(aligned_data[name])} monthly observations")
                    except Exception as e:
                        print(f"    ✗ {name}: Error - {e}")
        
        # Combine into DataFrame
        if len(aligned_data) > 0:
            self.data = pd.DataFrame(aligned_data)
            # Only drop rows where ALL values are NaN
            self.data = self.data.dropna(how='all')
            
            print(f"\nFinal dataset: {len(self.data)} observations, {len(self.data.columns)} variables")
            if len(self.data) > 0:
                print(f"Date range: {self.data.index.min().date()} to {self.data.index.max().date()}")
                print(f"Available variables: {', '.join(self.data.columns)}")
                return True
            else:
                print("No aligned data available after processing!")
                return False
        else:
            print("No data could be processed successfully!")
            return False
    
    def analyze_structural_breaks(self):
        """Identify structural breaks in coal prices."""
        
        print(f"\n" + "="*50)
        print("STRUCTURAL BREAK ANALYSIS")
        print("="*50)
        
        coal_prices = self.data['coal']
        
        # Calculate rolling statistics to identify breaks
        window = min(12, len(coal_prices) // 4)  # Adjust window based on data length
        
        rolling_mean = coal_prices.rolling(window).mean()
        rolling_std = coal_prices.rolling(window).std()
        rolling_trend = coal_prices.rolling(window).apply(lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) >= 2 else np.nan)
        
        # Identify potential break points
        mean_changes = rolling_mean.pct_change().abs()
        std_changes = rolling_std.pct_change().abs()
        trend_changes = rolling_trend.diff().abs()
        
        # Find major breaks (top 5%)
        mean_breaks = mean_changes > mean_changes.quantile(0.95)
        vol_breaks = std_changes > std_changes.quantile(0.95)
        trend_breaks = trend_changes > trend_changes.quantile(0.95)
        
        break_dates = []
        
        # Identify significant break periods
        for break_type, break_series, name in [
            (mean_breaks, mean_changes, "Mean"),
            (vol_breaks, std_changes, "Volatility"), 
            (trend_breaks, trend_changes, "Trend")
        ]:
            if break_series.notna().sum() > 0:
                major_breaks = break_series[break_type].sort_values(ascending=False).head(5)
                print(f"\n{name} Breaks (Top 5):")
                for date, value in major_breaks.items():
                    print(f"  {date.strftime('%Y-%m')}: {value:.3f}")
                    break_dates.append((date, name, value))
        
        # Economic interpretation of breaks for India
        indian_events = {
            '2008': "Global Financial Crisis Impact",
            '2011': "Euro Crisis / High Inflation",
            '2013': "Taper Tantrum",
            '2016': "Demonetization",
            '2018': "Banking Crisis / NBFC Issues",
            '2020': "COVID-19 Pandemic",
            '2021': "Post-COVID Recovery",
            '2022': "Russia-Ukraine War Impact",
            '2023': "Global Economic Uncertainty"
        }
        
        print(f"\nPotential Indian Economic Events:")
        for year, event in indian_events.items():
            year_breaks = [b for b in break_dates if year in str(b[0].year)]
            if year_breaks:
                print(f"  {year} - {event}: {len(year_breaks)} structural changes detected")
        
        self.insights['structural_breaks'] = {
            'break_dates': break_dates,
            'rolling_stats': {
                'mean': rolling_mean,
                'std': rolling_std,
                'trend': rolling_trend
            }
        }
    
    def economic_relationship_analysis(self):
        """Analyze economic relationships and dependencies."""
        
        print(f"\n" + "="*50)
        print("ECONOMIC RELATIONSHIP ANALYSIS")
        print("="*50)
        
        # Calculate correlations
        correlations = self.data.corr()['coal'].sort_values(ascending=False)
        
        print("Coal Price Correlations:")
        for var, corr in correlations.items():
            if var != 'coal':
                print(f"  {var:<12}: {corr:>6.3f}")
        
        # Lead-lag relationships
        print(f"\nLead-Lag Analysis (Coal as dependent):")
        lead_lag_results = {}
        
        available_vars = [col for col in ['oil', 'natgas', 'industrial', 'steel', 'cpi', 'gdp', 'electricity'] 
                         if col in self.data.columns]
        
        for var in available_vars:
            max_corr = 0
            best_lag = 0
            max_lag = min(12, len(self.data) // 4)  # Up to 12 months or 1/4 of data
            
            for lag in range(-max_lag, max_lag + 1):
                if lag == 0:
                    continue
                try:
                    if lag > 0:
                        # Variable leads coal
                        if len(self.data['coal']) > lag:
                            corr = self.data['coal'].corr(self.data[var].shift(lag))
                    else:
                        # Variable lags coal
                        if len(self.data[var]) > -lag:
                            corr = self.data['coal'].shift(-lag).corr(self.data[var])
                    
                    if not np.isnan(corr) and abs(corr) > abs(max_corr):
                        max_corr = corr
                        best_lag = lag
                except:
                    continue
            
            lead_lag_results[var] = (best_lag, max_corr)
            
            if best_lag > 0:
                print(f"  {var:<12}: leads coal by {best_lag} months (corr: {max_corr:.3f})")
            elif best_lag < 0:
                print(f"  {var:<12}: lags coal by {-best_lag} months (corr: {max_corr:.3f})")
            else:
                print(f"  {var:<12}: contemporaneous (corr: {max_corr:.3f})")
        
        self.insights['relationships'] = {
            'correlations': correlations,
            'lead_lag': lead_lag_results
        }
    
    def cyclical_analysis(self):
        """Analyze cyclical patterns in coal prices."""
        
        print(f"\n" + "="*50)
        print("CYCLICAL PATTERN ANALYSIS")  
        print("="*50)
        
        coal_prices = self.data['coal']
        
        # Simple trend-cycle decomposition using moving averages
        trend_window = min(24, len(coal_prices) // 3)  # 2-year trend or 1/3 of data
        
        if trend_window >= 3:
            ma_trend = coal_prices.rolling(trend_window, center=True).mean()
            cycle = coal_prices - ma_trend
            
            # Cycle characteristics
            cycle_std = cycle.std()
            
            print(f"Business Cycle Analysis:")
            print(f"  Trend window: {trend_window} periods")
            print(f"  Cycle volatility: {cycle_std:.2f}")
            print(f"  Current cycle position: {cycle.iloc[-1]:.2f}")
            
            if cycle.iloc[-1] > cycle_std:
                print(f"  → Currently above trend (expansion phase)")
            elif cycle.iloc[-1] < -cycle_std:
                print(f"  → Currently below trend (contraction phase)")
            else:
                print(f"  → Currently near trend (neutral phase)")
            
            self.insights['cycles'] = {
                'cycle': cycle,
                'trend': ma_trend,
                'volatility': cycle_std,
                'trend_window': trend_window
            }
        else:
            print("Insufficient data for cyclical analysis")
            self.insights['cycles'] = {
                'cycle': pd.Series(),
                'trend': pd.Series(),
                'volatility': np.nan
            }
    
    def regime_identification(self):
        """Identify economic regimes using quantile-based approach."""
        
        print(f"\n" + "="*50)
        print("ECONOMIC REGIME IDENTIFICATION")
        print("="*50)
        
        coal_returns = self.data['coal'].pct_change().dropna()
        
        if len(coal_returns) < 12:
            print("Insufficient data for regime identification")
            return
        
        # Define regimes based on volatility and returns
        vol_window = min(12, len(coal_returns) // 3)  # 1 year or 1/3 of data
        rolling_vol = coal_returns.rolling(vol_window).std() * np.sqrt(12)  # Annualized
        rolling_mean = coal_returns.rolling(vol_window).mean() * 12  # Annualized
        
        # Remove NaN values
        valid_data = pd.DataFrame({'vol': rolling_vol, 'return': rolling_mean}).dropna()
        
        if len(valid_data) < 4:
            print("Insufficient valid data for regime classification")
            return
        
        # Classify regimes
        vol_high = valid_data['vol'] > valid_data['vol'].quantile(0.75)
        vol_low = valid_data['vol'] < valid_data['vol'].quantile(0.25)
        return_high = valid_data['return'] > valid_data['return'].quantile(0.75)
        return_low = valid_data['return'] < valid_data['return'].quantile(0.25)
        
        # Define regime states
        regimes = pd.Series('Normal', index=valid_data.index)
        regimes[(vol_high & return_high)] = 'Bull Market'
        regimes[(vol_high & return_low)] = 'Bear Market' 
        regimes[(vol_low & return_high)] = 'Steady Growth'
        regimes[(vol_low & return_low)] = 'Stagnation'
        
        regime_counts = regimes.value_counts()
        print("Regime Distribution:")
        for regime, count in regime_counts.items():
            pct = count / len(regimes) * 100
            print(f"  {regime:<15}: {count:>4} periods ({pct:>5.1f}%)")
        
        # Current regime
        if len(regimes) > 0:
            current_regime = regimes.iloc[-1]
            current_vol = valid_data['vol'].iloc[-1]
            current_return = valid_data['return'].iloc[-1]
            
            print(f"\nCurrent State:")
            print(f"  Regime: {current_regime}")
            print(f"  Volatility: {current_vol:.1%} (annualized)")
            print(f"  Return: {current_return:.1%} (annualized)")
            
            self.insights['regimes'] = {
                'regime_series': regimes,
                'volatility': rolling_vol,
                'returns': rolling_mean,
                'current': current_regime
            }
        else:
            print("Could not determine current regime")
    
    def create_insightful_visualizations(self):
        """Create economically meaningful visualizations for Indian data."""
        
        # Determine subplot layout based on available data
        n_vars = len(self.data.columns)
        if n_vars <= 3:
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            axes = axes.flatten()
        else:
            fig, axes = plt.subplots(3, 3, figsize=(20, 15))
            axes = axes.flatten()
        
        # 1. Coal prices with structural breaks
        ax_idx = 0
        coal_prices = self.data['coal']
        axes[ax_idx].plot(coal_prices.index, coal_prices.values, linewidth=1, color='darkred', alpha=0.8)
        
        if 'structural_breaks' in self.insights:
            breaks = self.insights['structural_breaks']['break_dates']
            major_breaks = sorted(breaks, key=lambda x: x[2], reverse=True)[:5]
            for date, break_type, magnitude in major_breaks:
                axes[ax_idx].axvline(date, color='red', alpha=0.6, linestyle='--')
        
        axes[ax_idx].set_title('Coal Prices with Structural Breaks (Indian Context)', fontweight='bold', fontsize=10)
        axes[ax_idx].set_ylabel('Coal Price (USD)')
        axes[ax_idx].grid(True, alpha=0.3)
        axes[ax_idx].tick_params(axis='x', rotation=45)
        
        # 2. Correlation heatmap
        ax_idx += 1
        if len(axes) > ax_idx:
            corr_matrix = self.data.corr()
            mask = np.triu(np.ones_like(corr_matrix))
            sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='RdBu_r', center=0,
                       square=True, ax=axes[ax_idx], cbar_kws={"shrink": .5}, fmt='.2f')
            axes[ax_idx].set_title('Indian Economic Variables Correlations', fontweight='bold', fontsize=10)
        
        # 3. Business cycle decomposition
        ax_idx += 1
        if len(axes) > ax_idx and 'cycles' in self.insights:
            cycle = self.insights['cycles']['cycle']
            trend = self.insights['cycles']['trend']
            
            if not cycle.empty and not trend.empty:
                ax_twin = axes[ax_idx].twinx()
                axes[ax_idx].plot(coal_prices.index, coal_prices.values, color='black', alpha=0.7, label='Prices', linewidth=1)
                ax_twin.plot(cycle.index, cycle.values, color='red', linewidth=2, label='Cycle')
                ax_twin.axhline(y=0, color='red', linestyle='--', alpha=0.5)
                
                axes[ax_idx].set_ylabel('Price Level', color='black', fontsize=8)
                ax_twin.set_ylabel('Cycle Component', color='red', fontsize=8)
                axes[ax_idx].set_title('Business Cycle Decomposition', fontweight='bold', fontsize=10)
                axes[ax_idx].grid(True, alpha=0.3)
                axes[ax_idx].tick_params(axis='x', rotation=45)
        
        # 4. Economic regimes over time
        ax_idx += 1
        if len(axes) > ax_idx and 'regimes' in self.insights:
            regimes = self.insights['regimes']['regime_series']
            
            # Color-code regimes
            regime_colors = {
                'Bull Market': 'green',
                'Bear Market': 'red', 
                'Steady Growth': 'blue',
                'Stagnation': 'gray',
                'Normal': 'orange'
            }
            
            for i, (date, regime) in enumerate(regimes.items()):
                if i < len(regimes) - 1:
                    next_date = regimes.index[i + 1]
                    axes[ax_idx].axvspan(date, next_date, alpha=0.3, 
                                       color=regime_colors.get(regime, 'lightgray'))
            
            axes[ax_idx].plot(coal_prices.index, coal_prices.values, color='black', linewidth=1, alpha=0.8)
            axes[ax_idx].set_title('Economic Regimes Over Time', fontweight='bold', fontsize=10)
            axes[ax_idx].set_ylabel('Coal Prices')
            axes[ax_idx].tick_params(axis='x', rotation=45)
        
        # 5. Coal vs other variables scatter plots
        available_vars = [col for col in ['oil', 'cpi', 'electricity'] if col in self.data.columns]
        for i, var in enumerate(available_vars[:2]):  # Show up to 2 relationships
            ax_idx += 1
            if len(axes) > ax_idx:
                axes[ax_idx].scatter(self.data[var], self.data['coal'], alpha=0.6, s=20, color='darkblue')
                
                # Add trend line
                valid_data = self.data[[var, 'coal']].dropna()
                if len(valid_data) > 1:
                    z = np.polyfit(valid_data[var], valid_data['coal'], 1)
                    p = np.poly1d(z)
                    axes[ax_idx].plot(valid_data[var], p(valid_data[var]), "r--", alpha=0.8)
                
                axes[ax_idx].set_xlabel(f'{var.title()} Index/Price')
                axes[ax_idx].set_ylabel('Coal Price')
                axes[ax_idx].set_title(f'Coal vs {var.title()} Relationship', fontweight='bold', fontsize=10)
                axes[ax_idx].grid(True, alpha=0.3)
        
        # 6. Price momentum analysis
        ax_idx += 1
        if len(axes) > ax_idx:
            returns = coal_prices.pct_change()
            momentum_3m = returns.rolling(3).sum()
            momentum_6m = returns.rolling(6).sum()
            
            valid_momentum = pd.DataFrame({'3m': momentum_3m, '6m': momentum_6m}).dropna()
            if len(valid_momentum) > 0:
                axes[ax_idx].scatter(valid_momentum['3m'], valid_momentum['6m'], alpha=0.6, s=20, c='purple')
                axes[ax_idx].axhline(y=0, color='black', linestyle='--', alpha=0.5)
                axes[ax_idx].axvline(x=0, color='black', linestyle='--', alpha=0.5)
                axes[ax_idx].set_xlabel('3-Month Momentum')
                axes[ax_idx].set_ylabel('6-Month Momentum')
                axes[ax_idx].set_title('Price Momentum Analysis', fontweight='bold', fontsize=10)
                axes[ax_idx].grid(True, alpha=0.3)
        
        # 7. Summary insights text
        ax_idx += 1
        if len(axes) > ax_idx:
            axes[ax_idx].axis('off')
            
            summary_text = []
            if 'relationships' in self.insights:
                corrs = self.insights['relationships']['correlations']
                available_corrs = corrs.drop('coal').dropna()
                if len(available_corrs) > 0:
                    top_corr = available_corrs.abs().max()
                    top_var = available_corrs.abs().idxmax()
                    summary_text.append(f"Strongest relationship: {top_var}")
                    summary_text.append(f"Correlation: {corrs[top_var]:.2f}")
            
            if 'regimes' in self.insights and 'current' in self.insights['regimes']:
                current_regime = self.insights['regimes']['current']
                summary_text.append(f"Current regime: {current_regime}")
            
            # Display summary
            axes[ax_idx].text(0.1, 0.8, "KEY INSIGHTS:", fontsize=12, fontweight='bold', transform=axes[ax_idx].transAxes)
            if summary_text:
                summary_str = "\n".join(summary_text)
                axes[ax_idx].text(0.1, 0.6, summary_str, fontsize=10, transform=axes[ax_idx].transAxes, 
                                verticalalignment='top', fontfamily='monospace')
            else:
                axes[ax_idx].text(0.1, 0.6, "Analysis completed with\navailable Indian data", 
                                fontsize=10, transform=axes[ax_idx].transAxes)
        
        # Hide unused subplots
        for i in range(ax_idx + 1, len(axes)):
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.suptitle('Indian Coal Price Economic Analysis', fontsize=16, fontweight='bold', y=1.02)
        
        return fig
    
    def generate_economic_insights(self):
        """Generate actionable economic insights for Indian context."""
        
        print(f"\n" + "="*60)
        print("ACTIONABLE ECONOMIC INSIGHTS - INDIAN CONTEXT")
        print("="*60)
        
        insights = []
        
        # Market structure insights
        if 'relationships' in self.insights:
            corrs = self.insights['relationships']['correlations']
            available_corrs = corrs.drop('coal').dropna()
            
            if len(available_corrs) > 0:
                strongest_pos = available_corrs[available_corrs > 0].max() if any(available_corrs > 0) else 0
                strongest_neg = available_corrs[available_corrs < 0].min() if any(available_corrs < 0) else 0
                
                if strongest_pos > 0.5:
                    pos_var = available_corrs[available_corrs == strongest_pos].index[0]
                    insights.append(f"Strong positive driver: {pos_var} (correlation: {strongest_pos:.2f})")
                    insights.append(f"  → {pos_var} increases predict coal price increases")
                
                if abs(strongest_neg) > 0.3:
                    neg_var = available_corrs[available_corrs == strongest_neg].index[0]  
                    insights.append(f"Key negative relationship: {neg_var} (correlation: {strongest_neg:.2f})")
                    insights.append(f"  → Higher {neg_var} may reduce coal demand/prices")
        
        # Regime insights
        if 'regimes' in self.insights and 'current' in self.insights['regimes']:
            regime_info = self.insights['regimes']
            current_regime = regime_info['current']
            
            insights.append(f"Current market state: {current_regime}")
            
            if 'volatility' in regime_info and not regime_info['volatility'].empty:
                current_vol = regime_info['volatility'].iloc[-1]
                insights.append(f"Current volatility: {current_vol:.1%} annualized")
            
            if current_regime == 'Bull Market':
                insights.append("  → High growth, high volatility - momentum likely")
                insights.append("  → Good for long positions, watch for reversal signals")
            elif current_regime == 'Bear Market':
                insights.append("  → Declining prices, high volatility - risk management critical")
                insights.append("  → Consider hedging strategies, wait for stabilization")
            elif current_regime == 'Steady Growth':
                insights.append("  → Stable upward trend - good for long positions")
                insights.append("  → Low volatility environment favorable for planning")
            elif current_regime == 'Stagnation':
                insights.append("  → Low growth, low volatility - range-bound trading")
                insights.append("  → Focus on cost optimization over growth")
        
        # Cyclical insights
        if 'cycles' in self.insights:
            cycle = self.insights['cycles']['cycle']
            if not cycle.empty and not np.isnan(cycle.iloc[-1]):
                current_position = cycle.iloc[-1]
                cycle_std = self.insights['cycles']['volatility']
                
                if not np.isnan(cycle_std):
                    if current_position > cycle_std:
                        insights.append("Cycle position: Above long-term trend")
                        insights.append("  → Prices may be overvalued, consider taking profits")
                    elif current_position < -cycle_std:
                        insights.append("Cycle position: Below long-term trend")  
                        insights.append("  → Prices may be undervalued, consider buying opportunity")
                    else:
                        insights.append("Cycle position: Near long-term trend")
                        insights.append("  → Prices fairly valued relative to cycle")
        
        # Indian-specific insights
        insights.append("\nIndian Market Specific Factors:")
        insights.append("• Monitor monsoon patterns affecting power demand")
        insights.append("• Watch industrial production trends") 
        insights.append("• Consider import duties and coal India policies")
        insights.append("• Track renewable energy adoption impact")
        
        if insights:
            print("\n".join(insights))
        else:
            print("Insights generation requires more complete data analysis")
        
        # Trading implications
        print(f"\nTRADING IMPLICATIONS FOR INDIAN MARKET:")
        
        if 'regimes' in self.insights and 'current' in self.insights['regimes']:
            current_regime = self.insights['regimes']['current']
            if current_regime in ['Bull Market', 'Steady Growth']:
                print("• Long bias strategies likely effective")
                print("• Monitor for seasonal demand patterns")
                print("• Watch power sector demand indicators")
            elif current_regime in ['Bear Market', 'Stagnation']:
                print("• Cautious approach recommended")
                print("• Focus on supply chain optimization")
                print("• Monitor government policy changes")
        else:
            print("• Detailed regime analysis requires more data")
            print("• Focus on correlation-based strategies")
        
        print("• Consider currency hedging for USD-denominated contracts")
        print("• Monitor regulatory changes in mining/environment policy")
        
        return insights

def main():
    """Run Indian coal price analysis."""
    
    print("INDIAN COAL PRICE ANALYSIS")
    print("="*50)
    print("Focus: Indian economic relationships and actionable insights")
    print()
    
    analyzer = IndianCoalAnalyzer()
    
    # Load Indian data
    if not analyzer.load_indian_data():
        print("Data loading failed - check file availability and formats")
        return None
    
    # Run economic analyses
    analyzer.analyze_structural_breaks()
    analyzer.economic_relationship_analysis() 
    analyzer.cyclical_analysis()
    analyzer.regime_identification()
    
    # Create insightful visualizations
    print(f"\nGenerating visualizations...")
    fig = analyzer.create_insightful_visualizations()
    plt.savefig('indian_coal_analysis.png', dpi=300, bbox_inches='tight')
    print(f"Analysis charts saved to: indian_coal_analysis.png")
    plt.show()
    
    # Generate actionable insights
    analyzer.generate_economic_insights()
    
    return analyzer

if __name__ == "__main__":
    analyzer = main()