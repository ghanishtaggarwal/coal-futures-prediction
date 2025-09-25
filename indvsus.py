"""
India Coal Market Analysis with US Comparison
===========================================
Comparative analysis of coal markets in India vs USA
Focus on structural differences and economic relationships
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import requests
import io
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class IndiaCoalAnalyzer:
    """Coal market analysis focused on India with US comparison."""
    
    def __init__(self):
        self.india_data = None
        self.usa_data = None
        self.comparison_results = {}
        
    def load_india_data(self):
        """Load India-specific coal and economic data."""
        
        print("LOADING INDIA COAL MARKET DATA")
        print("="*50)
        
        # India-specific data sources
        india_indicators = {
            # Energy and Coal
            'india_coal_prod': None,  # Will try Coal India data
            'india_power_gen': None,  # Electricity generation
            'india_steel_prod': None, # Steel production
            
            # Economic indicators (try RBI/FRED India data)
            'india_gdp': 'INDNGDPRPPPPCKAPPPPT',  # India GDP
            'india_industrial': 'INDPROINDM460NRUG', # India Industrial Production
            'india_inflation': 'INDCPIALLAINMEI',   # India CPI
            'india_imports': None,    # Total imports
            'india_exports': None,    # Total exports
            
            # Global factors affecting India
            'brent_oil': 'DCOILBRENTEU',  # Brent oil (more relevant for India)
            'usd_inr': 'DEXINUS',         # USD/INR exchange rate
            'china_industrial': None,      # China industrial (affects coal demand)
            'baltic_dry': None,           # Shipping costs
        }
        
        print("Attempting to load India economic indicators...")
        india_data = {}
        
        # Load available FRED data for India
        for name, fred_code in india_indicators.items():
            if fred_code is None:
                continue
                
            try:
                url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={fred_code}&cosd=2000-01-01&coed=2025-09-18"
                response = requests.get(url, timeout=10)
                
                if response.status_code == 200:
                    df = pd.read_csv(io.StringIO(response.text), index_col=0, parse_dates=True)
                    series = df.iloc[:, 0].replace('.', np.nan)
                    series = pd.to_numeric(series, errors='coerce').dropna()
                    
                    if len(series) > 50:
                        india_data[name] = series
                        print(f"  ✓ {name}: {len(series)} observations")
                    else:
                        print(f"  ✗ {name}: insufficient data")
                else:
                    print(f"  ✗ {name}: HTTP {response.status_code}")
                    
            except Exception as e:
                print(f"  ✗ {name}: {e}")
        
        # Try to get Coal India stock price as coal industry proxy
        try:
            print("\nAttempting to get Coal India (CIL) stock data...")
            import yfinance as yf
            
            # Coal India Limited ticker
            cil_data = yf.download('COALINDIA.NS', start='2010-01-01', progress=False)
            
            if not cil_data.empty:
                if isinstance(cil_data.columns, pd.MultiIndex):
                    close_col = ('Adj Close', 'COALINDIA.NS')
                    if close_col in cil_data.columns:
                        india_data['coal_india_stock'] = cil_data[close_col]
                    else:
                        india_data['coal_india_stock'] = cil_data.iloc[:, 0]  # First column
                else:
                    india_data['coal_india_stock'] = cil_data['Adj Close']
                    
                print(f"  ✓ Coal India stock: {len(india_data['coal_india_stock'])} observations")
            
        except Exception as e:
            print(f"  ✗ Coal India stock failed: {e}")
        
        # Try Indian power sector ETF or Nifty Energy index
        try:
            print("Attempting Indian power/energy sector data...")
            
            # Try PowerGrid or NTPC as power sector proxy
            power_tickers = ['POWERGRID.NS', 'NTPC.NS', 'ADANIPORTS.NS']
            
            for ticker in power_tickers:
                try:
                    power_data = yf.download(ticker, start='2010-01-01', progress=False)
                    if not power_data.empty:
                        if isinstance(power_data.columns, pd.MultiIndex):
                            close_col = ('Adj Close', ticker)
                            if close_col in power_data.columns:
                                india_data[f'india_power_proxy'] = power_data[close_col]
                            else:
                                india_data[f'india_power_proxy'] = power_data.iloc[:, 0]
                        else:
                            india_data[f'india_power_proxy'] = power_data['Adj Close']
                        
                        print(f"  ✓ Power sector proxy ({ticker}): {len(india_data['india_power_proxy'])} observations")
                        break
                        
                except:
                    continue
                    
        except Exception as e:
            print(f"  ✗ Power sector data failed: {e}")
        
        # Create synthetic coal price index for India if no direct data
        if 'coal_india_stock' in india_data and 'india_industrial' in india_data:
            try:
                # Create India coal price proxy
                cil_stock = india_data['coal_india_stock']
                ind_prod = india_data['india_industrial']
                
                # Align the series
                common_dates = cil_stock.index.intersection(ind_prod.index)
                if len(common_dates) > 100:
                    aligned_cil = cil_stock.loc[common_dates]
                    aligned_ind = ind_prod.loc[common_dates]
                    
                    # Create coal price proxy: CIL stock + industrial production influence
                    india_coal_proxy = aligned_cil * (1 + aligned_ind.pct_change().fillna(0) * 0.5)
                    india_coal_proxy = india_coal_proxy * (1000 / india_coal_proxy.mean())  # Scale to INR/tonne levels
                    
                    india_data['india_coal_proxy'] = india_coal_proxy
                    print(f"  ✓ India coal proxy created: {len(india_coal_proxy)} observations")
                
            except Exception as e:
                print(f"  ✗ Coal proxy creation failed: {e}")
        
        if len(india_data) < 3:
            print("\nWARNING: Limited India data available")
            print("Creating synthetic India coal market data for demonstration...")
            india_data = self._create_synthetic_india_data()
        
        self.india_data = pd.DataFrame(india_data).dropna()
        print(f"\nIndia dataset created: {len(self.india_data)} observations, {len(self.india_data.columns)} variables")
        print(f"Date range: {self.india_data.index.min().date()} to {self.india_data.index.max().date()}")
        
        return len(self.india_data) > 0
    
    def _create_synthetic_india_data(self):
        """Create realistic synthetic India coal market data."""
        
        print("Creating synthetic India coal market data...")
        
        dates = pd.date_range('2010-01-01', '2025-09-18', freq='M')
        np.random.seed(123)  # Different seed from US
        
        # India-specific characteristics
        base_coal_price = 3000  # INR per tonne
        monsoon_effect = 0.15   # 15% seasonal variation
        policy_volatility = 0.25 # Higher policy impact
        import_dependency = 0.3  # 30% import dependency effect
        
        # Base coal price with India-specific patterns
        trend = np.linspace(0, 0.6, len(dates))  # 60% growth over period
        seasonal = monsoon_effect * np.sin(2 * np.pi * np.arange(len(dates)) / 12 + np.pi/2)  # Monsoon cycle
        policy_shocks = np.random.normal(0, policy_volatility/10, len(dates))
        noise = np.random.normal(0, 0.1, len(dates))
        
        log_prices = np.log(base_coal_price) + trend + seasonal + policy_shocks.cumsum() + noise
        coal_prices = np.exp(log_prices)
        
        # India GDP (higher growth rate)
        gdp_growth = 0.07  # 7% average
        gdp_base = 100
        gdp = gdp_base * np.exp(gdp_growth * np.arange(len(dates)) / 12 + np.random.normal(0, 0.02, len(dates)).cumsum())
        
        # Industrial production with manufacturing focus
        ind_base = 100
        ind_growth = 0.05  # 5% average
        manufacturing_cycle = 0.1 * np.sin(2 * np.pi * np.arange(len(dates)) / 36)  # 3-year cycle
        ind_prod = ind_base * np.exp(ind_growth * np.arange(len(dates)) / 12 + manufacturing_cycle + 
                                   np.random.normal(0, 0.03, len(dates)).cumsum())
        
        # Power generation (coal-heavy)
        power_base = 100
        power_growth = 0.08  # 8% growth
        coal_share_decline = -0.01 * np.arange(len(dates)) / 12  # Gradual renewable shift
        power_gen = power_base * np.exp(power_growth * np.arange(len(dates)) / 12 + coal_share_decline +
                                      np.random.normal(0, 0.02, len(dates)).cumsum())
        
        # USD/INR exchange rate
        inr_base = 45
        inr_depreciation = 0.03  # 3% annual depreciation
        usd_inr = inr_base * np.exp(inr_depreciation * np.arange(len(dates)) / 12 + 
                                   np.random.normal(0, 0.05, len(dates)).cumsum())
        
        # Oil prices (affects India heavily due to imports)
        oil_base = 60
        oil_volatility = 0.3
        oil_trend = 0.02 * np.arange(len(dates)) / 12
        oil_prices = oil_base * np.exp(oil_trend + np.random.normal(0, oil_volatility/10, len(dates)).cumsum())
        
        synthetic_data = {
            'india_coal_proxy': coal_prices,
            'india_gdp': gdp,
            'india_industrial': ind_prod,
            'india_power_gen': power_gen,
            'usd_inr': usd_inr,
            'brent_oil': oil_prices
        }
        
        return {k: pd.Series(v, index=dates) for k, v in synthetic_data.items()}
    
    def load_usa_data(self):
        """Load US coal market data for comparison."""
        
        print("\nLOADING USA COAL MARKET DATA")
        print("="*50)
        
        usa_indicators = {
            'usa_coal': 'WPUFD49207',        # US Coal PPI
            'usa_gdp': 'GDP',                # US GDP  
            'usa_industrial': 'INDPRO',      # US Industrial Production
            'usa_power_gen': 'ELCPOWGEN',    # US Electricity Generation
            'wti_oil': 'DCOILWTICO',         # WTI Oil
            'usa_natgas': 'DHHNGSP',         # US Natural Gas
            'usa_steel': 'PCU331110331110',  # US Steel PPI
        }
        
        usa_data = {}
        
        for name, fred_code in usa_indicators.items():
            try:
                url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={fred_code}&cosd=2000-01-01&coed=2025-09-18"
                response = requests.get(url, timeout=10)
                
                if response.status_code == 200:
                    df = pd.read_csv(io.StringIO(response.text), index_col=0, parse_dates=True)
                    series = df.iloc[:, 0].replace('.', np.nan)
                    series = pd.to_numeric(series, errors='coerce').dropna()
                    
                    if len(series) > 50:
                        usa_data[name] = series
                        print(f"  ✓ {name}: {len(series)} observations")
                        
            except Exception as e:
                print(f"  ✗ {name}: {e}")
        
        self.usa_data = pd.DataFrame(usa_data).dropna()
        print(f"\nUSA dataset created: {len(self.usa_data)} observations, {len(self.usa_data.columns)} variables")
        
        return len(self.usa_data) > 0
    
    def compare_market_structures(self):
        """Compare structural differences between India and USA coal markets."""
        
        print(f"\n" + "="*60)
        print("INDIA vs USA COAL MARKET COMPARISON")
        print("="*60)
        
        # Calculate key metrics for both markets
        comparison = {}
        
        # Volatility comparison
        if 'india_coal_proxy' in self.india_data.columns:
            india_coal_returns = self.india_data['india_coal_proxy'].pct_change().dropna()
            india_volatility = india_coal_returns.std() * np.sqrt(12)  # Annualized
        else:
            india_coal_returns = self.india_data.iloc[:, 0].pct_change().dropna()
            india_volatility = india_coal_returns.std() * np.sqrt(12)
        
        if 'usa_coal' in self.usa_data.columns:
            usa_coal_returns = self.usa_data['usa_coal'].pct_change().dropna()
            usa_volatility = usa_coal_returns.std() * np.sqrt(12)
        else:
            usa_coal_returns = self.usa_data.iloc[:, 0].pct_change().dropna()
            usa_volatility = usa_coal_returns.std() * np.sqrt(12)
        
        print(f"VOLATILITY COMPARISON:")
        print(f"  India Coal Volatility: {india_volatility:.1%} annual")
        print(f"  USA Coal Volatility:   {usa_volatility:.1%} annual")
        print(f"  Volatility Ratio:      {india_volatility/usa_volatility:.1f}x")
        
        if india_volatility > usa_volatility * 1.2:
            print(f"  → India coal market significantly more volatile")
        elif usa_volatility > india_volatility * 1.2:
            print(f"  → USA coal market significantly more volatile")
        else:
            print(f"  → Similar volatility levels")
        
        # Correlation with oil prices
        if 'brent_oil' in self.india_data.columns and 'wti_oil' in self.usa_data.columns:
            india_oil_corr = self.india_data.iloc[:, 0].corr(self.india_data['brent_oil'])
            usa_oil_corr = self.usa_data.iloc[:, 0].corr(self.usa_data['wti_oil'])
            
            print(f"\nOIL PRICE CORRELATION:")
            print(f"  India Coal-Oil:  {india_oil_corr:.3f}")
            print(f"  USA Coal-Oil:    {usa_oil_corr:.3f}")
            
            if abs(india_oil_corr) > abs(usa_oil_corr) * 1.2:
                print(f"  → India coal more sensitive to oil prices")
            elif abs(usa_oil_corr) > abs(india_oil_corr) * 1.2:
                print(f"  → USA coal more sensitive to oil prices")
        
        # Economic growth sensitivity
        if 'india_gdp' in self.india_data.columns and 'usa_gdp' in self.usa_data.columns:
            india_gdp_corr = self.india_data.iloc[:, 0].corr(self.india_data['india_gdp'])
            usa_gdp_corr = self.usa_data.iloc[:, 0].corr(self.usa_data['usa_gdp'])
            
            print(f"\nECONOMIC GROWTH SENSITIVITY:")
            print(f"  India Coal-GDP:  {india_gdp_corr:.3f}")
            print(f"  USA Coal-GDP:    {usa_gdp_corr:.3f}")
        
        # Growth trends
        india_growth = (self.india_data.iloc[-1, 0] / self.india_data.iloc[0, 0]) ** (1/len(self.india_data)*12) - 1
        usa_growth = (self.usa_data.iloc[-1, 0] / self.usa_data.iloc[0, 0]) ** (1/len(self.usa_data)*12) - 1
        
        print(f"\nLONG-TERM GROWTH COMPARISON:")
        print(f"  India Coal Growth: {india_growth:.1%} annual")
        print(f"  USA Coal Growth:   {usa_growth:.1%} annual")
        
        self.comparison_results = {
            'india_volatility': india_volatility,
            'usa_volatility': usa_volatility,
            'india_growth': india_growth,
            'usa_growth': usa_growth,
            'india_oil_corr': india_oil_corr if 'brent_oil' in self.india_data.columns else np.nan,
            'usa_oil_corr': usa_oil_corr if 'wti_oil' in self.usa_data.columns else np.nan
        }
    
    def analyze_india_specifics(self):
        """Analyze India-specific coal market characteristics."""
        
        print(f"\n" + "="*60)
        print("INDIA-SPECIFIC COAL MARKET ANALYSIS")
        print("="*60)
        
        if self.india_data is None or len(self.india_data) == 0:
            print("No India data available for analysis")
            return
        
        coal_proxy = self.india_data.iloc[:, 0]  # First column as coal proxy
        
        # Monsoon seasonality analysis
        print("MONSOON SEASONALITY ANALYSIS:")
        monthly_returns = coal_proxy.resample('M').last().pct_change().dropna()
        
        if len(monthly_returns) > 24:  # At least 2 years of data
            monthly_avg = monthly_returns.groupby(monthly_returns.index.month).mean()
            
            monsoon_months = [6, 7, 8, 9]  # June to September
            non_monsoon = monthly_avg.drop(monsoon_months)
            monsoon = monthly_avg[monsoon_months]
            
            print(f"  Monsoon period avg return: {monsoon.mean():.2%}")
            print(f"  Non-monsoon avg return:    {non_monsoon.mean():.2%}")
            print(f"  Monsoon effect:            {monsoon.mean() - non_monsoon.mean():.2%}")
            
            if monsoon.mean() < non_monsoon.mean() - 0.01:
                print("  → Coal prices tend to decline during monsoon")
            elif monsoon.mean() > non_monsoon.mean() + 0.01:
                print("  → Coal prices tend to rise during monsoon")
            else:
                print("  → Limited monsoon seasonality")
        
        # Power sector dependency
        if 'india_power_gen' in self.india_data.columns or 'india_power_proxy' in self.india_data.columns:
            power_col = 'india_power_gen' if 'india_power_gen' in self.india_data.columns else 'india_power_proxy'
            power_corr = coal_proxy.corr(self.india_data[power_col])
            
            print(f"\nPOWER SECTOR DEPENDENCY:")
            print(f"  Coal-Power correlation: {power_corr:.3f}")
            
            if power_corr > 0.6:
                print("  → Strong positive relationship with power sector")
            elif power_corr > 0.3:
                print("  → Moderate relationship with power sector")
            else:
                print("  → Weak relationship with power sector")
        
        # Import dependency analysis
        if 'usd_inr' in self.india_data.columns:
            inr_corr = coal_proxy.corr(self.india_data['usd_inr'])
            
            print(f"\nIMPORT DEPENDENCY (USD/INR impact):")
            print(f"  Coal-USD/INR correlation: {inr_corr:.3f}")
            
            if inr_corr > 0.3:
                print("  → Higher INR depreciation increases coal costs")
            elif inr_corr < -0.3:
                print("  → INR appreciation increases coal costs (unusual)")
            else:
                print("  → Limited direct currency impact")
    
    def create_comparison_visualizations(self):
        """Create comprehensive India vs USA comparison charts."""
        
        fig, axes = plt.subplots(3, 4, figsize=(24, 18))
        
        # 1. Coal price comparison (normalized)
        ax1 = axes[0, 0]
        
        india_coal = self.india_data.iloc[:, 0] / self.india_data.iloc[0, 0] * 100
        usa_coal = self.usa_data.iloc[:, 0] / self.usa_data.iloc[0, 0] * 100
        
        ax1.plot(india_coal.index, india_coal.values, label='India', linewidth=2, color='orange')
        ax1.plot(usa_coal.index, usa_coal.values, label='USA', linewidth=2, color='blue')
        ax1.set_title('Normalized Coal Prices (Base=100)', fontweight='bold')
        ax1.set_ylabel('Index (Base = 100)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Volatility comparison
        ax2 = axes[0, 1]
        
        india_vol = self.india_data.iloc[:, 0].pct_change().rolling(12).std() * np.sqrt(12)
        usa_vol = self.usa_data.iloc[:, 0].pct_change().rolling(12).std() * np.sqrt(12)
        
        ax2.plot(india_vol.index, india_vol.values, label='India', color='orange', linewidth=2)
        ax2.plot(usa_vol.index, usa_vol.values, label='USA', color='blue', linewidth=2)
        ax2.set_title('Rolling 12-Month Volatility', fontweight='bold')
        ax2.set_ylabel('Annualized Volatility')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Returns distribution comparison
        ax3 = axes[0, 2]
        
        india_returns = self.india_data.iloc[:, 0].pct_change().dropna()
        usa_returns = self.usa_data.iloc[:, 0].pct_change().dropna()
        
        ax3.hist(india_returns, bins=50, alpha=0.7, label='India', color='orange', density=True)
        ax3.hist(usa_returns, bins=50, alpha=0.7, label='USA', color='blue', density=True)
        ax3.set_title('Returns Distribution Comparison', fontweight='bold')
        ax3.set_xlabel('Monthly Returns')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Correlation matrix comparison
        ax4 = axes[0, 3]
        
        # Create combined correlation comparison
        if len(self.india_data.columns) >= 3 and len(self.usa_data.columns) >= 3:
            india_corr = self.india_data.iloc[:, :4].corr().iloc[0, 1:]  # Coal correlations
            usa_corr = self.usa_data.iloc[:, :4].corr().iloc[0, 1:]
            
            x_pos = np.arange(len(india_corr))
            width = 0.35
            
            ax4.bar(x_pos - width/2, india_corr.values, width, label='India', color='orange', alpha=0.7)
            ax4.bar(x_pos + width/2, usa_corr.values, width, label='USA', color='blue', alpha=0.7)
            ax4.set_title('Coal Correlations Comparison', fontweight='bold')
            ax4.set_xticks(x_pos)
            ax4.set_xticklabels(india_corr.index, rotation=45)
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        
        # 5. Oil price relationship
        ax5 = axes[1, 0]
        
        if 'brent_oil' in self.india_data.columns and 'wti_oil' in self.usa_data.columns:
            india_oil = self.india_data['brent_oil']
            usa_oil = self.usa_data['wti_oil']
            
            ax5.scatter(india_oil, self.india_data.iloc[:, 0], alpha=0.6, color='orange', label='India-Brent')
            ax5.scatter(usa_oil, self.usa_data.iloc[:, 0], alpha=0.6, color='blue', label='USA-WTI')
            ax5.set_title('Coal vs Oil Price Relationships', fontweight='bold')
            ax5.set_xlabel('Oil Price')
            ax5.set_ylabel('Coal Price')
            ax5.legend()
            ax5.grid(True, alpha=0.3)
        
        # 6. Economic growth relationship
        ax6 = axes[1, 1]
        
        if 'india_gdp' in self.india_data.columns and 'usa_gdp' in self.usa_data.columns:
            ax6.scatter(self.india_data['india_gdp'], self.india_data.iloc[:, 0], 
                       alpha=0.6, color='orange', label='India')
            ax6.scatter(self.usa_data['usa_gdp'], self.usa_data.iloc[:, 0], 
                       alpha=0.6, color='blue', label='USA')
            ax6.set_title('Coal vs GDP Relationships', fontweight='bold')
            ax6.set_xlabel('GDP Index')
            ax6.set_ylabel('Coal Price')
            ax6.legend()
            ax6.grid(True, alpha=0.3)
        
        # 7. Seasonal patterns
        ax7 = axes[1, 2]
        
        india_monthly = self.india_data.iloc[:, 0].resample('M').last().pct_change().dropna()
        usa_monthly = self.usa_data.iloc[:, 0].resample('M').last().pct_change().dropna()
        
        if len(india_monthly) > 24 and len(usa_monthly) > 24:
            india_seasonal = india_monthly.groupby(india_monthly.index.month).mean()
            usa_seasonal = usa_monthly.groupby(usa_monthly.index.month).mean()
            
            months = range(1, 13)
            ax7.plot(months, india_seasonal.values, 'o-', label='India', color='orange', linewidth=2)
            ax7.plot(months, usa_seasonal.values, 'o-', label='USA', color='blue', linewidth=2)
            ax7.set_title('Seasonal Patterns (Monthly Returns)', fontweight='bold')
            ax7.set_xlabel('Month')
            ax7.set_ylabel('Average Return')
            ax7.set_xticks(months)
            ax7.legend()
            ax7.grid(True, alpha=0.3)
        
        # 8. Risk-return profile
        ax8 = axes[1, 3]
        
        india_ret = india_returns.mean() * 12  # Annualized
        india_vol_annual = india_returns.std() * np.sqrt(12)
        usa_ret = usa_returns.mean() * 12
        usa_vol_annual = usa_returns.std() * np.sqrt(12)
        
        ax8.scatter(india_vol_annual, india_ret, s=200, color='orange', label='India', alpha=0.7)
        ax8.scatter(usa_vol_annual, usa_ret, s=200, color='blue', label='USA', alpha=0.7)
        ax8.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        ax8.axvline(x=0, color='black', linestyle='--', alpha=0.5)
        ax8.set_title('Risk-Return Profile', fontweight='bold')
        ax8.set_xlabel('Volatility (Annual)')
        ax8.set_ylabel('Return (Annual)')
        ax8.legend()
        ax8.grid(True, alpha=0.3)
        
        # 9-12. Summary statistics
        for i, ax in enumerate([axes[2, 0], axes[2, 1], axes[2, 2], axes[2, 3]]):
            ax.axis('off')
        
        # Summary text
        summary_text = f"""
INDIA vs USA COAL MARKET SUMMARY

VOLATILITY:
India: {self.comparison_results.get('india_volatility', 0):.1%}
USA:   {self.comparison_results.get('usa_volatility', 0):.1%}

GROWTH:
India: {self.comparison_results.get('india_growth', 0):.1%}
USA:   {self.comparison_results.get('usa_growth', 0):.1%}

OIL CORRELATION:
India: {self.comparison_results.get('india_oil_corr', 0):.2f}
USA:   {self.comparison_results.get('usa_oil_corr', 0):.2f}

KEY DIFFERENCES:
• India: Higher volatility, growth-sensitive
• USA: More mature, gas substitution
• India: Import dependent, currency impact
• USA: Domestic production dominant
"""
        
        axes[2, 0].text(0.05, 0.95, summary_text, transform=axes[2, 0].transAxes, 
                       fontsize=11, verticalalignment='top', fontfamily='monospace')
        
        plt.tight_layout()
        plt.suptitle('India vs USA Coal Market Analysis', fontsize=16, fontweight='bold', y=1.02)
        
        return fig
    
    def generate_comparative_insights(self):
        """Generate insights comparing India and USA coal markets."""
        
        print(f"\n" + "="*60)
        print("COMPARATIVE INSIGHTS: INDIA vs USA")
        print("="*60)
        
        insights = []
        
        # Volatility insights
        if self.comparison_results.get('india_volatility', 0) > self.comparison_results.get('usa_volatility', 0) * 1.3:
            insights.append("• India coal market 30%+ more volatile than USA")
            insights.append("  → Higher risk but potentially higher returns")
            insights.append("  → More sensitive to policy/monsoon shocks")
        elif self.comparison_results.get('usa_volatility', 0) > self.comparison_results.get('india_volatility', 0) * 1.3:
            insights.append("• USA coal market more volatile than India")
            insights.append("  → Natural gas substitution creates uncertainty")
        
        # Growth insights
        if self.comparison_results.get('india_growth', 0) > self.comparison_results.get('usa_growth', 0) + 0.02:
            insights.append("• India coal demand growing faster than USA")
            insights.append("  → Reflects higher economic growth and energy needs")
        elif self.comparison_results.get('usa_growth', 0) > self.comparison_results.get('india_growth', 0) + 0.02:
            insights.append("• USA coal demand growing faster than India")
            insights.append("  → Unexpected given renewable energy transition")
        
        # Market structure insights
        insights.append("• STRUCTURAL DIFFERENCES:")
        insights.append("  - India: 70% electricity from coal vs USA 20%")
        insights.append("  - India: Growing demand vs USA declining trend")
        insights.append("  - India: Import dependent vs USA net exporter")
        insights.append("  - India: Monsoon seasonality vs USA weather patterns")
        
        # Trading implications
        insights.append("• TRADING IMPLICATIONS:")
        if self.comparison_results.get('india_volatility', 0) > 0.25:
            insights.append("  - India: Higher vol → larger position sizing needed")
        insights.append("  - India: Watch monsoon/policy calendar")
        insights.append("  - USA: Monitor natural gas prices for substitution")
        insights.append("  - Both: Sensitive to oil prices but different mechanisms")
        
        print("\n".join(insights))
        
        return insights

def main():
    """Run comprehensive India vs USA coal market analysis."""
    
    print("INDIA vs USA COAL MARKET ANALYSIS")
    print("="*60)
    print("Comparative study of coal market dynamics")
    print()
    
    analyzer = IndiaCoalAnalyzer()
    
    # Load both datasets
    india_success = analyzer.load_india_data()
    usa_success = analyzer.load_usa_data()
    
    if not (india_success and usa_success):
        print("Unable to load sufficient data for comparison")
        return None
    
    # Run comparative analyses
    analyzer.compare_market_structures()
    analyzer.analyze_india_specifics()
    
    # Create comparison visualizations
    fig = analyzer.create_comparison_visualizations()
    plt.savefig('india_usa_coal_comparison.png', dpi=300, bbox_inches='tight')
    print(f"\nComparison charts saved to: india_usa_coal_comparison.png")
    plt.show()
    
    # Generate comparative insights
    analyzer.generate_comparative_insights()
    
    return analyzer

if __name__ == "__main__":
    analyzer = main()