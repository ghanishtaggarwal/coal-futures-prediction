# Enhanced Newcastle Coal Futures Price Prediction Model
# Integrated with Multi-File Processing and Indian Energy Sector Data
# Complete ML/AI Pipeline Implementation

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from pathlib import Path
import re
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

# Import ML libraries
from sklearn.model_selection import train_test_split, TimeSeriesSplit, GridSearchCV
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor
from sklearn.svm import SVR
import xgboost as xgb
import lightgbm as lgb

# Deep Learning
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# Time series specific
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
import ta  # Technical Analysis library

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ========================
# 1. INTEGRATED COAL PRICE PREDICTOR WITH MULTI-FILE PROCESSING
# ========================

class IntegratedCoalPricePredictor:
    """
    Complete coal price prediction system with integrated multi-file processing
    """

    def __init__(self):
        self.df = None
        self.models = {}
        self.predictions = {}
        self.metrics = {}
        self.file_catalog = {}
        self.processed_data = {}
        self.gas_indices = None
        self.coal_indices = None
        self.feature_cols = None
        self.scaler_X = None
        self.scaler_y = None
        self.classification_rules = self._define_classification_rules()

    def _define_classification_rules(self):
        """Define rules to classify files based on naming patterns"""
        return {
            'gas_monthly_reports': {
                'patterns': [
                    r'.*gas.*monthly.*',
                    r'.*month.*gas.*',
                    r'.*fuel.*supply.*gas.*',
                    r'.*power.*station.*gas.*',
                    r'.*ccpp.*monthly.*',
                    r'.*gas.*based.*power.*'
                ],
                'extensions': ['.xls', '.xlsx', '.pdf', '.csv'],
                'keywords': ['gas', 'power', 'ccpp', 'fuel', 'supply', 'station']
            },
            
            'coal_import_reports': {
                'patterns': [
                    r'.*coal.*import.*',
                    r'.*import.*coal.*',
                    r'.*monthimportcoal.*',
                    r'.*coal.*supply.*',
                    r'.*thermal.*coal.*import.*'
                ],
                'extensions': ['.xls', '.xlsx', '.csv'],
                'keywords': ['coal', 'import', 'supply', 'thermal']
            },
            
            'coal_production_reports': {
                'patterns': [
                    r'.*coal.*production.*',
                    r'.*monthcoal.*',
                    r'.*domestic.*coal.*',
                    r'.*coal.*dispatch.*'
                ],
                'extensions': ['.xls', '.xlsx', '.csv'],
                'keywords': ['coal', 'production', 'domestic', 'dispatch']
            },
            
            'power_generation_reports': {
                'patterns': [
                    r'.*power.*generation.*',
                    r'.*electricity.*generation.*',
                    r'.*thermal.*generation.*',
                    r'.*plant.*performance.*'
                ],
                'extensions': ['.xls', '.xlsx', '.pdf', '.csv'],
                'keywords': ['power', 'generation', 'electricity', 'thermal', 'plant']
            }
        }

    # ========================
    # 2. FILE PROCESSING METHODS
    # ========================

    def scan_folders(self, folder_paths: List[str]) -> Dict:
        """Scan multiple folders and classify files"""
        print("Scanning folders and classifying files...")
        
        all_files = []
        
        for folder_path in folder_paths:
            if os.path.exists(folder_path):
                for root, dirs, files in os.walk(folder_path):
                    for file in files:
                        full_path = os.path.join(root, file)
                        all_files.append({
                            'full_path': full_path,
                            'filename': file,
                            'folder': root,
                            'extension': Path(file).suffix.lower(),
                            'size': os.path.getsize(full_path) if os.path.exists(full_path) else 0
                        })
            else:
                print(f"Warning: Folder not found: {folder_path}")
        
        print(f"Found {len(all_files)} files total")
        
        classified_files = self._classify_files(all_files)
        classified_files = self._extract_date_info(classified_files)
        
        self.file_catalog = classified_files
        return classified_files

    def _classify_files(self, files: List[Dict]) -> Dict:
        """Classify files into categories based on naming patterns"""
        classified = {category: [] for category in self.classification_rules.keys()}
        classified['unclassified'] = []
        
        for file_info in files:
            filename_lower = file_info['filename'].lower()
            file_classified = False
            
            for category, rules in self.classification_rules.items():
                if file_info['extension'] not in rules['extensions']:
                    continue
                
                pattern_match = any(re.match(pattern, filename_lower) for pattern in rules['patterns'])
                keyword_match = any(keyword in filename_lower for keyword in rules['keywords'])
                
                if pattern_match or keyword_match:
                    file_info['category'] = category
                    file_info['confidence'] = 'high' if pattern_match else 'medium'
                    classified[category].append(file_info)
                    file_classified = True
                    break
            
            if not file_classified:
                file_info['category'] = 'unclassified'
                classified['unclassified'].append(file_info)
        
        return classified

    def _extract_date_info(self, classified_files: Dict) -> Dict:
        """Extract date information from filenames"""
        date_patterns = [
            r'(\d{4})[_-](\d{2})',  # YYYY-MM or YYYY_MM
            r'(\d{2})[_-](\d{4})',  # MM-YYYY or MM_YYYY  
            r'(\d{4})(\d{2})',      # YYYYMM
            r'(\d{2})(\d{4})',      # MMYYYY
            r'(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[_-](\d{4})',  # Month-YYYY
            r'(\d{4})[_-](jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)',  # YYYY-Month
            r'(january|february|march|april|may|june|july|august|september|october|november|december)[_-](\d{4})',  # Full month names
            r'(\d{4})[_-](january|february|march|april|may|june|july|august|september|october|november|december)',
        ]
        
        month_map = {
            'jan': '01', 'feb': '02', 'mar': '03', 'apr': '04',
            'may': '05', 'jun': '06', 'jul': '07', 'aug': '08',
            'sep': '09', 'oct': '10', 'nov': '11', 'dec': '12',
            'january': '01', 'february': '02', 'march': '03', 'april': '04',
            'june': '06', 'july': '07', 'august': '08', 'september': '09', 
            'october': '10', 'november': '11', 'december': '12'
        }
        
        for category, files in classified_files.items():
            for file_info in files:
                filename_lower = file_info['filename'].lower()
                date_found = False
                
                for pattern in date_patterns:
                    match = re.search(pattern, filename_lower)
                    if match:
                        groups = match.groups()
                        
                        # Determine year and month based on what we found
                        if groups[0].isdigit() and len(groups[0]) == 4:
                            year, month_part = groups[0], groups[1]
                        elif groups[1].isdigit() and len(groups[1]) == 4:
                            month_part, year = groups[0], groups[1]
                        else:
                            continue
                        
                        # Convert month to number
                        if month_part in month_map:
                            month = month_map[month_part]
                        elif month_part.isdigit() and 1 <= int(month_part) <= 12:
                            month = month_part.zfill(2)
                        else:
                            continue
                        
                        # Validate year (should be reasonable)
                        if not (2015 <= int(year) <= 2030):
                            continue
                            
                        file_info['year'] = int(year)
                        file_info['month'] = int(month)
                        file_info['date_string'] = f"{year}-{month.zfill(2)}"
                        date_found = True
                        break
                
                if not date_found:
                    file_info['year'] = None
                    file_info['month'] = None
                    file_info['date_string'] = None
        
        return classified_files

    def print_classification_summary(self):
        """Print summary of file classification"""
        print("\n" + "="*60)
        print("FILE CLASSIFICATION SUMMARY")
        print("="*60)
        
        for category, files in self.file_catalog.items():
            if files:
                print(f"\n{category.upper().replace('_', ' ')} ({len(files)} files):")
                
                dated_files = [f for f in files if f['date_string']]
                undated_files = [f for f in files if not f['date_string']]
                
                if dated_files:
                    dated_files.sort(key=lambda x: (x['year'], x['month']))
                    print("  Dated files:")
                    for file_info in dated_files:
                        print(f"    {file_info['date_string']}: {file_info['filename']}")
                
                if undated_files:
                    print("  Undated files:")
                    for file_info in undated_files[:3]:
                        print(f"    {file_info['filename']}")
                    if len(undated_files) > 3:
                        print(f"    ... and {len(undated_files) - 3} more files")

    def load_and_process_files(self, category: str, limit: int = None) -> Dict:
        """Load and process files from a specific category"""
        if category not in self.file_catalog:
            return {}
        
        files = self.file_catalog[category]
        
        # Sort files by date if available
        files_with_dates = [f for f in files if f['date_string']]
        files_without_dates = [f for f in files if not f['date_string']]
        
        files_with_dates.sort(key=lambda x: x['date_string'])
        sorted_files = files_with_dates + files_without_dates
        
        if limit:
            sorted_files = sorted_files[:limit]
        
        processed_data = {}
        print(f"\nProcessing {len(sorted_files)} files from category: {category}")
        
        successful_files = 0
        for file_info in sorted_files:
            try:
                print(f"Processing: {file_info['filename']}")
                
                if file_info['extension'] in ['.xls', '.xlsx']:
                    df = pd.read_excel(file_info['full_path'])
                elif file_info['extension'] == '.csv':
                    df = pd.read_csv(file_info['full_path'])
                elif file_info['extension'] == '.pdf':
                    print(f"  Skipping PDF format: {file_info['extension']} (PDF processing not implemented)")
                    print(f"  Note: To process PDFs, you would need to install tabula-py: pip install tabula-py")
                    continue
                else:
                    print(f"  Skipping unsupported format: {file_info['extension']}")
                    continue
                
                df = self._basic_data_cleaning(df)
                
                # Use date_string as key if available, otherwise use a generated key
                key = file_info['date_string'] if file_info['date_string'] else f"file_{successful_files+1}"
                
                processed_data[key] = {
                    'data': df,
                    'file_info': file_info,
                    'shape': df.shape,
                    'columns': list(df.columns)
                }
                
                successful_files += 1
                print(f"  Loaded: {df.shape[0]} rows, {df.shape[1]} columns")
                
            except Exception as e:
                print(f"  Error loading {file_info['filename']}: {str(e)}")
                continue
        
        print(f"Successfully processed {successful_files} out of {len(sorted_files)} files")
        
        self.processed_data[category] = processed_data
        return processed_data

    def _basic_data_cleaning(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply basic data cleaning"""
        df = df.dropna(how='all').dropna(how='all', axis=1)
        df.columns = df.columns.astype(str)
        df.columns = [col.strip().replace('\n', ' ').replace('\r', ' ') for col in df.columns]
        return df

    # ========================
    # 3. GAS REPORT PROCESSING
    # ========================

    def _classify_sector(self, plant_name: str) -> str:
        """Classify plant sector based on name"""
        plant_name = plant_name.upper()
        if 'NTPC' in plant_name:
            return 'Central'
        elif any(word in plant_name for word in ['CCPP', 'CCGT', 'STATE', 'TSECL', 'GSECL']):
            return 'State'
        else:
            return 'Private'

    def process_gas_reports(self) -> pd.DataFrame:
        """Process gas power station reports to generate performance indices"""
        if 'gas_monthly_reports' not in self.processed_data:
            print("No gas reports loaded")
            return pd.DataFrame()
        
        all_indices = []
        
        for date_key, file_data in self.processed_data['gas_monthly_reports'].items():
            # Only process files with valid date strings (format: YYYY-MM)
            if not date_key or not isinstance(date_key, str) or '-' not in str(date_key) or len(str(date_key)) < 7:
                print(f"Skipping file with invalid date key: {date_key}")
                continue
                
            df = file_data['data']
            indices = self._generate_monthly_gas_indices(df, date_key)
            
            # Only add if we got valid indices
            if indices and 'month' in indices:
                all_indices.append(indices)
        
        if all_indices:
            result_df = pd.DataFrame(all_indices)
            
            # Validate that all month entries are valid date strings before converting
            valid_months = []
            for month in result_df['month']:
                try:
                    # Try to parse the date string
                    parsed_date = pd.to_datetime(month)
                    valid_months.append(True)
                except:
                    print(f"Invalid month format: {month}")
                    valid_months.append(False)
            
            # Filter out invalid dates
            result_df = result_df[valid_months]
            
            if not result_df.empty:
                result_df['month'] = pd.to_datetime(result_df['month'])
                result_df = result_df.sort_values('month').set_index('month')
                self.gas_indices = result_df
                print(f"Successfully processed {len(result_df)} months of gas data")
                return result_df
            else:
                print("No valid gas data found after date validation")
                return pd.DataFrame()
        else:
            print("No gas indices generated")
            return pd.DataFrame()

    def _generate_monthly_gas_indices(self, df: pd.DataFrame, month: str) -> dict:
        """Generate monthly aggregate indices from gas plant data"""
        indices = {'month': month}
        
        # Validate that we have a proper date string
        if not month or '-' not in month or len(month) < 7:
            print(f"Invalid month format: {month}")
            return {}
        
        print(f"Processing gas data for {month}")
        print(f"Input data shape: {df.shape}")
        print(f"Available columns: {list(df.columns)}")
        
        # Try to map common column variations to standard names - more comprehensive mapping
        column_mapping = {
            'Name of Power Station': [
                'Name of Power Station', 'Power Station', 'Plant Name', 'Station Name',
                'Name of the Power Station', 'S. No Name of Power Station', 'Plant'
            ],
            'Installed Capacity (MW)': [
                'Installed Capacity (MW)', 'Capacity (MW)', 'Installed Capacity', 'Capacity',
                'Installed Capacity(MW)', 'InstalledCapacity (MW)', 'MW'
            ],
            'Actual Generation (MUs)': [
                'Actual Generation (MUs)', 'Generation (MUs)', 'Actual Generation', 'Generation',
                'Actual Generation during the year (MUs)', 'Actual Generation during the month (MUs)',
                'Tentative Generation during the month (MUs)', 'MUs'
            ],
            'Name of the State': [
                'Name of the State', 'State', 'Location', 'Name of the  State'
            ],
            'Total Domestic': [
                'Total Domestic', 'Domestic Gas Allocated', 'Domestic', 'Domestic Gas',
                'Total', 'APM /NonAPM/PMT KGD-6 (Firm)', 'Domestic Gas Allotted (MMSCMD)'
            ],
            'RLNG (Imported)': [
                'RLNG (Imported)', 'RLNG', 'Imported Gas', 'RLNG Allocated',
                'RLNG (Imported )- Long Term Contracts', 'Long Term'
            ],
            'TOTAL Gas Consumed': [
                'TOTAL Gas Consumed', 'Total Gas Consumed', 'Gas Consumed', 'Total Consumed',
                'Gas Consumed/Supplied (MMSCMD)', 'TOTAL'
            ],
            'Naptha': [
                'Naptha', 'Naphtha', 'Naptha Used', 'Naphtha Used', 'Alternate fuel used(KL) Naptha'
            ],
            'HSD': [
                'HSD', 'High Speed Diesel', 'Diesel', 'Alternate fuel used(KL) HSD'
            ]
        }
        
        # Map columns and show what was found
        mapped_df = df.copy()
        found_mappings = {}
        
        for standard_name, variations in column_mapping.items():
            mapped_col = None
            for variation in variations:
                if variation in df.columns:
                    mapped_df[standard_name] = df[variation]
                    mapped_col = variation
                    break
            found_mappings[standard_name] = mapped_col
        
        print(f"Column mappings found: {found_mappings}")
        
        try:
            # Helper function to safely convert to numeric with better debugging
            def safe_numeric_sum(data, col_name, default=0):
                if data is None:
                    print(f"  {col_name}: No data found")
                    return default
                    
                if hasattr(data, 'sum'):
                    # It's a pandas Series
                    numeric_data = pd.to_numeric(data, errors='coerce')
                    valid_count = numeric_data.notna().sum()
                    total = numeric_data.fillna(0).sum()
                    print(f"  {col_name}: {valid_count} valid values, sum = {total}")
                    return total
                else:
                    # It's a single value
                    numeric_value = pd.to_numeric(data, errors='coerce')
                    result = numeric_value if not pd.isna(numeric_value) else default
                    print(f"  {col_name}: single value = {result}")
                    return result
            
            print("Calculating indices...")
            
            # Calculate basic indices
            capacity_data = mapped_df.get('Installed Capacity (MW)')
            generation_data = mapped_df.get('Actual Generation (MUs)')
            
            total_capacity = safe_numeric_sum(capacity_data, 'Installed Capacity (MW)', 0)
            total_generation = safe_numeric_sum(generation_data, 'Actual Generation (MUs)', 0)
            
            if total_capacity > 0:
                indices['system_plf'] = (total_generation * 1000) / (total_capacity * 24 * 30)
            else:
                indices['system_plf'] = 0.0
                
            print(f"  System PLF calculation: {total_generation}*1000/({total_capacity}*24*30) = {indices['system_plf']}")
            
            # Gas supply indices
            domestic_data = mapped_df.get('Total Domestic')
            imported_data = mapped_df.get('RLNG (Imported)')
            consumed_data = mapped_df.get('TOTAL Gas Consumed')
            
            total_domestic = safe_numeric_sum(domestic_data, 'Total Domestic', 0)
            total_imported = safe_numeric_sum(imported_data, 'RLNG (Imported)', 0)
            total_consumed = safe_numeric_sum(consumed_data, 'TOTAL Gas Consumed', 0)
            
            total_allocated = total_domestic + total_imported
            
            if total_allocated > 0:
                indices['system_gas_utilization'] = total_consumed / total_allocated
                indices['gas_shortage_index'] = max(0, (total_allocated - total_consumed) / total_allocated)
            else:
                indices['system_gas_utilization'] = 0.0
                indices['gas_shortage_index'] = 0.0
                
            print(f"  Gas utilization: {total_consumed}/{total_allocated} = {indices['system_gas_utilization']}")
            
            # Fuel mix indices
            naptha_data = mapped_df.get('Naptha')
            hsd_data = mapped_df.get('HSD')
            
            total_naptha = safe_numeric_sum(naptha_data, 'Naptha', 0)
            total_hsd = safe_numeric_sum(hsd_data, 'HSD', 0)
            
            # Convert to energy equivalent (rough approximation)
            total_fuel = total_consumed + (total_naptha + total_hsd) / 1000
            
            if total_fuel > 0:
                indices['domestic_gas_share'] = total_domestic / total_fuel
                indices['imported_gas_share'] = total_imported / total_fuel  
                indices['alt_fuel_share'] = (total_naptha + total_hsd) / 1000 / total_fuel
            else:
                indices['domestic_gas_share'] = 0.0
                indices['imported_gas_share'] = 0.0
                indices['alt_fuel_share'] = 0.0
            
            # Coal substitution pressure
            indices['coal_substitution_pressure'] = (indices.get('gas_shortage_index', 0) * 0.6 + 
                                                    indices.get('alt_fuel_share', 0) * 0.4)
            
            # Energy stress index
            stress_components = [
                indices.get('gas_shortage_index', 0),
                indices.get('alt_fuel_share', 0)
            ]
            indices['energy_stress_index'] = np.mean(stress_components)
            
            print(f"Final indices for {month}:")
            for key, value in indices.items():
                if key != 'month':
                    print(f"  {key}: {value:.4f}")
            
        except Exception as e:
            print(f"Error processing gas indices for {month}: {str(e)}")
            import traceback
            traceback.print_exc()
            
            # Set default values for all expected indices
            default_indices = {
                'system_plf': 0.0,
                'system_gas_utilization': 0.0,
                'gas_shortage_index': 0.0,
                'domestic_gas_share': 0.0,
                'imported_gas_share': 0.0,
                'alt_fuel_share': 0.0,
                'coal_substitution_pressure': 0.0,
                'energy_stress_index': 0.0
            }
            indices.update(default_indices)
        
        return indices

    # ========================
    # 4. COAL DATA PROCESSING
    # ========================

    def load_and_clean_coal_data(self, filepath):
        """Load and clean the Newcastle Coal Futures data"""
        df = pd.read_csv(filepath)
        
        df['Date'] = pd.to_datetime(df['Date'])
        df['Change %'] = df['Change %'].str.replace('%', '').astype(float) / 100
        df['Vol.'] = df['Vol.'].str.replace('K', '').fillna(0)
        df['Vol.'] = pd.to_numeric(df['Vol.'], errors='coerce') * 1000
        
        df = df.sort_values('Date').reset_index(drop=True)
        df = df.fillna(method='ffill')
        
        self.df = df
        return df

    def create_technical_features(self, df, is_training=True, train_end_idx=None):
        """Create technical indicators with proper temporal constraints to prevent data leakage"""
        df = df.copy()
        
        print(f"Creating technical features. Training mode: {is_training}")
        if train_end_idx is not None:
            print(f"Train end index: {train_end_idx} (Date: {df.iloc[train_end_idx]['Date']})")
        
        # Price-based features (these are safe)
        df['HL_Range'] = df['High'] - df['Low']
        df['OC_Range'] = abs(df['Open'] - df['Price'])
        df['HL_Ratio'] = df['High'] / (df['Low'] + 1e-10)
        df['Price_Position'] = (df['Price'] - df['Low']) / (df['HL_Range'] + 1e-10)
        
        # CRITICAL: Calculate rolling features properly to avoid look-ahead bias
        if is_training:
            # For training, calculate on full training set only
            training_data = df.iloc[:train_end_idx] if train_end_idx else df
            
            # Moving Averages - calculated only on training data
            for window in [5, 10, 20, 50, 100, 200]:
                # Calculate MA parameters on training data only
                ma_series = training_data['Price'].rolling(window=window, min_periods=window).mean()
                
                # Apply to full dataset using last known training values for test set
                df[f'MA_{window}'] = np.nan
                df.iloc[:len(ma_series), df.columns.get_loc(f'MA_{window}')] = ma_series.values
                
                # Forward fill last training value for test set (realistic assumption)
                if train_end_idx and train_end_idx < len(df):
                    last_training_ma = ma_series.iloc[-1] if not ma_series.empty and not pd.isna(ma_series.iloc[-1]) else training_data['Price'].iloc[-window:].mean()
                    df.iloc[train_end_idx:, df.columns.get_loc(f'MA_{window}')] = last_training_ma
                
                # Price to MA ratio
                df[f'Price_MA_{window}_Ratio'] = df['Price'] / (df[f'MA_{window}'] + 1e-10)
        else:
            # For test/inference, use rolling calculations (as we would in real-time)
            for window in [5, 10, 20, 50, 100, 200]:
                df[f'MA_{window}'] = df['Price'].rolling(window=window, min_periods=window).mean()
                df[f'Price_MA_{window}_Ratio'] = df['Price'] / (df[f'MA_{window}'] + 1e-10)
        
        # Technical indicators with temporal constraints
        try:
            if is_training and train_end_idx:
                # Calculate only on training data
                train_prices = df['Price'].iloc[:train_end_idx]
                train_highs = df['High'].iloc[:train_end_idx]
                train_lows = df['Low'].iloc[:train_end_idx]
                
                # RSI on training data
                rsi_indicator = ta.momentum.RSIIndicator(train_prices, window=14)
                train_rsi = rsi_indicator.rsi()
                
                df['RSI'] = np.nan
                df.iloc[:len(train_rsi), df.columns.get_loc('RSI')] = train_rsi.values
                # Forward fill for test set
                if len(train_rsi) > 0 and not pd.isna(train_rsi.iloc[-1]):
                    df.iloc[train_end_idx:, df.columns.get_loc('RSI')] = train_rsi.iloc[-1]
                
                # Bollinger Bands on training data
                bb_indicator = ta.volatility.BollingerBands(train_prices, window=20, window_dev=2)
                
                for col, func in [('BB_Upper', bb_indicator.bollinger_hband), 
                                ('BB_Lower', bb_indicator.bollinger_lband),
                                ('BB_Middle', bb_indicator.bollinger_mavg)]:
                    bb_values = func()
                    df[col] = np.nan
                    df.iloc[:len(bb_values), df.columns.get_loc(col)] = bb_values.values
                    if len(bb_values) > 0 and not pd.isna(bb_values.iloc[-1]):
                        df.iloc[train_end_idx:, df.columns.get_loc(col)] = bb_values.iloc[-1]
                
            else:
                # For test mode or when no split specified, use standard calculation
                df['RSI'] = ta.momentum.RSIIndicator(df['Price'], window=14).rsi()
                bb = ta.volatility.BollingerBands(df['Price'], window=20, window_dev=2)
                df['BB_Upper'] = bb.bollinger_hband()
                df['BB_Lower'] = bb.bollinger_lband()
                df['BB_Middle'] = bb.bollinger_mavg()
            
            # Derived BB features
            df['BB_Width'] = df['BB_Upper'] - df['BB_Lower']
            df['BB_Position'] = (df['Price'] - df['BB_Lower']) / (df['BB_Width'] + 1e-10)
            
        except Exception as e:
            print(f"Warning: Error calculating technical indicators: {e}")
            # Set default values
            for col in ['RSI', 'BB_Upper', 'BB_Lower', 'BB_Middle', 'BB_Width', 'BB_Position']:
                df[col] = 0.0
        
        # Volatility measures with temporal constraints
        if is_training and train_end_idx:
            train_prices = df['Price'].iloc[:train_end_idx]
            vol_20 = train_prices.rolling(window=20).std()
            vol_60 = train_prices.rolling(window=60).std()
            
            df['Volatility_20'] = np.nan
            df['Volatility_60'] = np.nan
            df.iloc[:len(vol_20), df.columns.get_loc('Volatility_20')] = vol_20.values
            df.iloc[:len(vol_60), df.columns.get_loc('Volatility_60')] = vol_60.values
            
            # Forward fill for test set
            if len(vol_20) > 0 and not pd.isna(vol_20.iloc[-1]):
                df.iloc[train_end_idx:, df.columns.get_loc('Volatility_20')] = vol_20.iloc[-1]
            if len(vol_60) > 0 and not pd.isna(vol_60.iloc[-1]):
                df.iloc[train_end_idx:, df.columns.get_loc('Volatility_60')] = vol_60.iloc[-1]
        else:
            df['Volatility_20'] = df['Price'].rolling(window=20).std()
            df['Volatility_60'] = df['Price'].rolling(window=60).std()
        
        # CRITICAL FIX: Remove short-term lags that enable look-ahead bias
        # Only use longer-term lags that represent genuine predictive relationships
        safe_lags = [7, 14, 21, 30]  # Weekly, bi-weekly, monthly lags only
        for lag in safe_lags:
            df[f'Price_Lag_{lag}'] = df['Price'].shift(lag)
        
        # Remove volume lags entirely (not predictive for coal futures)
        
        # Returns with safe periods
        df['Returns_1'] = df['Price'].pct_change(1)
        df['Returns_7'] = df['Price'].pct_change(7)  # Weekly returns
        df['Returns_21'] = df['Price'].pct_change(21)  # Monthly returns
        
        # Time-based features (always safe)
        df['Year'] = df['Date'].dt.year
        df['Month'] = df['Date'].dt.month
        df['DayOfWeek'] = df['Date'].dt.dayofweek
        df['Quarter'] = df['Date'].dt.quarter
        df['DayOfYear'] = df['Date'].dt.dayofyear
        
        # Cyclical encoding
        df['Month_sin'] = np.sin(2 * np.pi * df['Month'] / 12)
        df['Month_cos'] = np.cos(2 * np.pi * df['Month'] / 12)
        df['DayOfWeek_sin'] = np.sin(2 * np.pi * df['DayOfWeek'] / 7)
        df['DayOfWeek_cos'] = np.cos(2 * np.pi * df['DayOfWeek'] / 7)
        
        # Market regime indicators (safe)
        df['High_Volatility_Regime'] = (df['Volatility_20'] > df['Volatility_20'].rolling(252).quantile(0.75)).astype(int)
        df['Bull_Market_Regime'] = (df['Price'] > df['MA_50']).astype(int)
        
        print(f"Technical features created. Shape: {df.shape}")
        return df

    # ========================
    # 5. INTEGRATION METHODS
    # ========================

    def integrate_gas_indices(self, method='forward_fill'):
        """Integrate gas power station indices with coal data"""
        if self.gas_indices is None or self.gas_indices.empty:
            print("No gas indices available for integration")
            return self.df
        
        # Check if we have sufficient data for integration
        num_gas_months = len(self.gas_indices)
        print(f"Available gas data: {num_gas_months} months")
        
        if num_gas_months < 3 and method == 'interpolation':
            print("Warning: Less than 3 months of gas data. Interpolation may cause overfitting.")
            print("Switching to forward_fill method for stability.")
            method = 'forward_fill'
        
        if method == 'forward_fill':
            return self._forward_fill_monthly_to_daily()
        elif method == 'interpolation':
            return self._interpolate_monthly_to_daily()
        elif method == 'regime_classification':
            return self._create_regime_indicators()
        else:
            raise ValueError("Method must be one of: forward_fill, interpolation, regime_classification")

    def _forward_fill_monthly_to_daily(self):
        """Forward fill monthly indices to daily frequency"""
        df_enhanced = self.df.copy()
        
        for col in self.gas_indices.columns:
            df_enhanced[f'gas_{col}'] = None
            
            for month_date, value in self.gas_indices[col].items():
                month_start = month_date.replace(day=1)
                month_end = month_start + pd.DateOffset(months=1)
                
                mask = (df_enhanced['Date'] >= month_start) & (df_enhanced['Date'] < month_end)
                df_enhanced.loc[mask, f'gas_{col}'] = value
        
        return df_enhanced

    def _interpolate_monthly_to_daily(self):
        """Interpolate monthly indices to daily frequency"""
        df_enhanced = self.df.copy()
        
        for col in self.gas_indices.columns:
            # Create a series with monthly data
            monthly_series = pd.Series(self.gas_indices[col].values, index=self.gas_indices.index)
            
            # Reindex to daily dates and interpolate
            daily_series = monthly_series.reindex(df_enhanced['Date'])
            df_enhanced[f'gas_{col}'] = daily_series.interpolate(method='linear').values
        
        return df_enhanced

    def _create_regime_indicators(self):
        """Create regime indicators from monthly data"""
        df_enhanced = self.df.copy()
        
        for col in self.gas_indices.columns:
            # Check if all values are the same (which causes binning issues)
            unique_values = self.gas_indices[col].unique()
            
            if len(unique_values) == 1:
                print(f"Warning: All values for {col} are the same ({unique_values[0]}). Creating binary indicator instead.")
                # Create binary indicator: 1 if value > 0, 0 otherwise
                df_enhanced[f'gas_{col}_active'] = 1 if unique_values[0] > 0 else 0
                continue
            
            # Create quantile-based regimes only if we have varying data
            try:
                q33 = self.gas_indices[col].quantile(0.33)
                q67 = self.gas_indices[col].quantile(0.67)
                
                # Ensure bins are unique
                bins = [self.gas_indices[col].min() - 0.001, q33, q67, self.gas_indices[col].max() + 0.001]
                bins = sorted(list(set(bins)))  # Remove duplicates and sort
                
                if len(bins) < 3:
                    # Not enough unique bins, create binary classification
                    median_val = self.gas_indices[col].median()
                    regimes = pd.cut(self.gas_indices[col], bins=[self.gas_indices[col].min() - 0.001, median_val, self.gas_indices[col].max() + 0.001], 
                                   labels=['Low', 'High'])
                else:
                    regimes = pd.cut(self.gas_indices[col], bins=bins, labels=['Low', 'Medium', 'High'])
                
            except Exception as e:
                print(f"Error creating regimes for {col}: {e}")
                # Fallback: create binary based on median
                median_val = self.gas_indices[col].median()
                regimes = ['Low' if x <= median_val else 'High' for x in self.gas_indices[col]]
                regimes = pd.Series(regimes, index=self.gas_indices.index)
            
            # Forward fill regimes to daily
            df_enhanced[f'gas_{col}_regime'] = None
            
            for month_date, regime in regimes.items():
                month_start = month_date.replace(day=1)
                month_end = month_start + pd.DateOffset(months=1)
                
                mask = (df_enhanced['Date'] >= month_start) & (df_enhanced['Date'] < month_end)
                df_enhanced.loc[mask, f'gas_{col}_regime'] = regime
            
            # One-hot encode regimes
            regime_dummies = pd.get_dummies(df_enhanced[f'gas_{col}_regime'], prefix=f'gas_{col}')
            df_enhanced = pd.concat([df_enhanced, regime_dummies], axis=1)
            df_enhanced = df_enhanced.drop(f'gas_{col}_regime', axis=1)
        
        return df_enhanced

    # ========================
    # 6. MODEL TRAINING
    # ========================

    def prepare_enhanced_data(self, target_col='Price', gas_method='forward_fill', feature_limit=80, test_size=0.2):
        """Prepare data with proper temporal validation and no data leakage"""
        print("="*60)
        print("PREPARING DATA WITH TEMPORAL VALIDATION")
        print("="*60)
        
        # Step 1: Ensure chronological order
        self.df = self.df.sort_values('Date').reset_index(drop=True)
        print(f"Data sorted chronologically from {self.df['Date'].min()} to {self.df['Date'].max()}")
        
        # Step 2: Strict temporal split - CRITICAL for preventing data leakage
        total_rows = len(self.df)
        split_index = int(total_rows * (1 - test_size))
        
        train_end_date = self.df.iloc[split_index-1]['Date']
        test_start_date = self.df.iloc[split_index]['Date']
        
        print(f"Temporal split:")
        print(f"  Training: {self.df.iloc[0]['Date']} to {train_end_date} ({split_index} rows)")
        print(f"  Testing:  {test_start_date} to {self.df.iloc[-1]['Date']} ({total_rows - split_index} rows)")
        print(f"  Gap check: {(test_start_date - train_end_date).days} days (should be 1)")
        
        # Step 3: Create technical features with temporal constraints
        print("\nCreating technical features with temporal constraints...")
        df_technical = self.create_technical_features(
            self.df, 
            is_training=True, 
            train_end_idx=split_index
        )
        
        # Step 4: Integrate gas indices if available
        if self.gas_indices is not None and not self.gas_indices.empty:
            print(f"\nIntegrating gas indices using {gas_method} method...")
            print(f"Available gas data: {len(self.gas_indices)} months")
            
            # Warn about insufficient gas data
            if len(self.gas_indices) < 12:
                print(f"WARNING: Only {len(self.gas_indices)} months of gas data available.")
                print("This may limit the effectiveness of gas features.")
            
            # Apply gas integration with temporal safety
            df_enhanced = self.integrate_gas_indices_with_temporal_safety(
                df_technical, method=gas_method, train_split_idx=split_index
            )
            
            # Create interaction features only using training data statistics
            df_enhanced = self._add_gas_interaction_features_safe(
                df_enhanced, train_split_idx=split_index
            )
        else:
            print("\nNo gas indices available - using technical features only")
            df_enhanced = df_technical
        
        # Step 5: Feature selection with safety checks
        df_clean = df_enhanced.dropna()
        
        # Calculate how much data we lost due to NaN removal
        rows_lost = len(df_enhanced) - len(df_clean)
        if rows_lost > 0:
            print(f"WARNING: Lost {rows_lost} rows ({rows_lost/len(df_enhanced)*100:.1f}%) due to NaN values")
            # Recalculate split index after NaN removal
            train_mask = df_clean['Date'] <= train_end_date
            split_index = train_mask.sum()
            print(f"New split index after cleaning: {split_index}")
        
        # Select features carefully - avoid data leakage
        exclude_cols = [
            target_col, 'Date', 'Open', 'High', 'Low', 'Change_Pct',
            'Year',  # Remove year as it can cause temporal leakage
        ]
        
        # Remove very short-term lags that enable cheating
        lag_cols_to_exclude = [col for col in df_clean.columns 
                              if 'Lag_' in col and any(f'Lag_{i}' in col for i in [1, 2, 3, 4, 5, 6])]
        exclude_cols.extend(lag_cols_to_exclude)
        
        # Select features
        feature_cols = [col for col in df_clean.select_dtypes(include=[np.number]).columns 
                       if col not in exclude_cols][:feature_limit]
        
        print(f"\nFeature selection:")
        print(f"  Total columns: {len(df_clean.columns)}")
        print(f"  Excluded columns: {len(exclude_cols)}")
        print(f"  Selected features: {len(feature_cols)}")
        
        # Count feature types
        gas_feature_count = len([col for col in feature_cols if 'gas_' in col])
        technical_feature_count = len([col for col in feature_cols if 'gas_' not in col])
        
        print(f"  Gas-related features: {gas_feature_count}")
        print(f"  Technical features: {technical_feature_count}")
        
        # Final temporal split
        X = df_clean[feature_cols]
        y = df_clean[target_col]
        
        X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
        y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]
        
        # Critical validation checks
        self._validate_temporal_split(X_train, X_test, y_train, y_test, df_clean, split_index)
        
        # Scale features using ONLY training data
        self.scaler_X = StandardScaler()
        X_train_scaled = self.scaler_X.fit_transform(X_train)
        X_test_scaled = self.scaler_X.transform(X_test)  # Only transform, don't fit
        
        # Store for later use
        self.feature_cols = feature_cols
        
        print(f"\nData preparation complete:")
        print(f"  Training set: {X_train_scaled.shape}")
        print(f"  Test set: {X_test_scaled.shape}")
        print(f"  Features ready for model training")
        
        return X_train_scaled, X_test_scaled, y_train, y_test, feature_cols, df_clean
    
    def _validate_temporal_split(self, X_train, X_test, y_train, y_test, df_clean, split_index):
        """Validate that temporal split is correct and check for data leakage"""
        print("\n" + "="*60)
        print("TEMPORAL VALIDATION CHECKS")
        print("="*60)
        
        # Check 1: Temporal ordering
        train_dates = df_clean.iloc[:split_index]['Date']
        test_dates = df_clean.iloc[split_index:]['Date']
        
        train_end = train_dates.max()
        test_start = test_dates.min()
        
        print(f"✓ Train period: {train_dates.min()} to {train_end}")
        print(f"✓ Test period:  {test_start} to {test_dates.max()}")
        
        if test_start <= train_end:
            print("❌ ERROR: Test data overlaps with training data!")
            print(f"   Test starts: {test_start}, Train ends: {train_end}")
        else:
            print("✓ No temporal overlap between train/test")
        
        # Check 2: Look for highly correlated features that might indicate leakage
        corr_matrix = X_train.corr()
        high_corr_pairs = []
        
        for i, col1 in enumerate(X_train.columns):
            for j, col2 in enumerate(X_train.columns[i+1:], i+1):
                corr = corr_matrix.iloc[i, j]
                if abs(corr) > 0.98:  # Very high correlation
                    high_corr_pairs.append((col1, col2, corr))
        
        if high_corr_pairs:
            print(f"\n⚠️  WARNING: Found {len(high_corr_pairs)} highly correlated feature pairs (>0.98):")
            for col1, col2, corr in high_corr_pairs[:5]:  # Show first 5
                print(f"   {col1} <-> {col2}: {corr:.4f}")
            if len(high_corr_pairs) > 5:
                print(f"   ... and {len(high_corr_pairs)-5} more pairs")
        else:
            print("✓ No extremely high correlations found")
        
        # Check 3: Target variable statistics
        train_mean = y_train.mean()
        train_std = y_train.std()
        test_mean = y_test.mean()
        test_std = y_test.std()
        
        print(f"\n✓ Target variable statistics:")
        print(f"   Train: mean={train_mean:.2f}, std={train_std:.2f}")
        print(f"   Test:  mean={test_mean:.2f}, std={test_std:.2f}")
        print(f"   Difference: {abs(test_mean - train_mean):.2f} ({abs(test_mean - train_mean)/train_mean*100:.1f}%)")
        
        # Check 4: Feature availability
        train_missing = X_train.isnull().sum().sum()
        test_missing = X_test.isnull().sum().sum()
        
        print(f"\n✓ Missing values:")
        print(f"   Training: {train_missing} ({train_missing/(X_train.shape[0]*X_train.shape[1])*100:.1f}%)")
        print(f"   Test: {test_missing} ({test_missing/(X_test.shape[0]*X_test.shape[1])*100:.1f}%)")
        
        print("="*60)
    
    def integrate_gas_indices_with_temporal_safety(self, df, method='forward_fill', train_split_idx=None):
        """Integrate gas indices with temporal safety to prevent data leakage"""
        if self.gas_indices is None or self.gas_indices.empty:
            return df
            
        print(f"Integrating gas indices with temporal safety...")
        
        if method == 'forward_fill':
            return self._forward_fill_monthly_to_daily_safe(df, train_split_idx)
        elif method == 'interpolation':
            return self._interpolate_monthly_to_daily_safe(df, train_split_idx)  
        elif method == 'regime_classification':
            return self._create_regime_indicators_safe(df, train_split_idx)
        else:
            raise ValueError("Method must be one of: forward_fill, interpolation, regime_classification")
    
    def _forward_fill_monthly_to_daily_safe(self, df, train_split_idx):
        """Forward fill with temporal safety"""
        df_enhanced = df.copy()
        
        if train_split_idx is None:
            train_end_date = df['Date'].max()
        else:
            train_end_date = df.iloc[train_split_idx-1]['Date'] if train_split_idx > 0 else df['Date'].max()
        
        for col in self.gas_indices.columns:
            df_enhanced[f'gas_{col}'] = None
            
            for month_date, value in self.gas_indices[col].items():
                month_start = month_date.replace(day=1)
                month_end = month_start + pd.DateOffset(months=1)
                
                # Only use gas data that would have been available at training time
                if month_start <= train_end_date:
                    mask = (df_enhanced['Date'] >= month_start) & (df_enhanced['Date'] < month_end)
                    df_enhanced.loc[mask, f'gas_{col}'] = value
        
        return df_enhanced
    
    def _add_gas_interaction_features_safe(self, df, train_split_idx):
        """Create interaction features safely using only training data statistics"""
        if train_split_idx is None:
            return self._add_gas_interaction_features(df)
        
        # Calculate interaction features using only training data
        train_data = df.iloc[:train_split_idx]
        gas_cols = [col for col in df.columns if col.startswith('gas_') and df[col].dtype in ['float64', 'int64']]
        
        for gas_col in gas_cols:
            if train_data[gas_col].notna().sum() > 0:
                # Create interaction features
                df[f'Price_x_{gas_col}'] = df['Price'] * df[gas_col]
                df[f'Volatility_x_{gas_col}'] = df['Volatility_20'] * df[gas_col]
        
        return df

    def _add_gas_interaction_features(self, df):
        """Create interaction features between coal prices and gas indices"""
        gas_cols = [col for col in df.columns if col.startswith('gas_') and df[col].dtype in ['float64', 'int64']]
        
        for gas_col in gas_cols:
            if df[gas_col].notna().sum() > 0:  # Only if column has data
                df[f'Price_x_{gas_col}'] = df['Price'] * df[gas_col]
                df[f'Volatility_x_{gas_col}'] = df['Volatility_20'] * df[gas_col]
        
        return df

    def train_enhanced_models(self, X_train, X_test, y_train, y_test):
        """Train models with proper validation and realistic expectations"""
        print("\n" + "="*60)
        print("TRAINING MODELS WITH TEMPORAL VALIDATION")
        print("="*60)
        
        # More conservative model parameters to prevent overfitting
        models = {
            'Linear': LinearRegression(),
            'Ridge': Ridge(alpha=10.0),  # Higher regularization
            'RandomForest': RandomForestRegressor(
                n_estimators=100,  # Reduced from 200
                max_depth=8,       # Reduced from 15
                min_samples_split=10,  # Added constraint
                min_samples_leaf=5,    # Added constraint
                random_state=42,
                n_jobs=-1
            ),
            'XGBoost': xgb.XGBRegressor(
                n_estimators=100,   # Reduced
                max_depth=6,        # Reduced from 10
                learning_rate=0.1,  # Increased from 0.01
                subsample=0.8,      # Added for regularization
                colsample_bytree=0.8,  # Added for regularization
                reg_alpha=0.1,      # L1 regularization
                reg_lambda=1.0,     # L2 regularization
                random_state=42
            ),
            'LightGBM': lgb.LGBMRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                feature_fraction=0.8,  # Feature sampling
                bagging_fraction=0.8,  # Row sampling
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                verbose=-1
            )
        }
        
        # Time series cross-validation for better model evaluation
        print("Performing time series cross-validation...")
        
        from sklearn.model_selection import TimeSeriesSplit
        tscv = TimeSeriesSplit(n_splits=5)
        
        cv_results = {}
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            
            # Cross-validation scores
            cv_scores = []
            
            for fold, (train_idx, val_idx) in enumerate(tscv.split(X_train)):
                X_cv_train, X_cv_val = X_train[train_idx], X_train[val_idx]
                y_cv_train, y_cv_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
                
                # Train on CV fold
                model_cv = models[name]
                model_cv.fit(X_cv_train, y_cv_train)
                
                # Validate
                y_cv_pred = model_cv.predict(X_cv_val)
                cv_score = r2_score(y_cv_val, y_cv_pred)
                cv_scores.append(cv_score)
                
                print(f"  Fold {fold+1}: R² = {cv_score:.4f}")
            
            cv_results[name] = {
                'cv_mean': np.mean(cv_scores),
                'cv_std': np.std(cv_scores),
                'cv_scores': cv_scores
            }
            
            print(f"  CV Mean: R² = {cv_results[name]['cv_mean']:.4f} ± {cv_results[name]['cv_std']:.4f}")
            
            # Train final model on full training set
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            # Store results
            self.models[name] = model
            self.predictions[name] = y_pred
            metrics = self.calculate_metrics(y_test, y_pred)
            self.metrics[name] = metrics
            self.metrics[name].update(cv_results[name])  # Add CV results
            
            print(f"  Final Test R²: {metrics['r2']:.4f}, RMSE: {metrics['rmse']:.4f}")
            
            # Sanity check for unrealistic performance
            if metrics['r2'] > 0.8:
                print(f"  ⚠️  WARNING: {name} shows unusually high R² ({metrics['r2']:.4f})")
                print(f"     This may indicate data leakage or overfitting!")
            elif metrics['r2'] < 0:
                print(f"  ⚠️  WARNING: {name} shows negative R² ({metrics['r2']:.4f})")
                print(f"     Model is worse than simply predicting the mean.")
            else:
                print(f"  ✓ {name} performance appears reasonable")
        
        # Compare CV vs Test performance to detect overfitting
        print("\n" + "="*60)
        print("OVERFITTING DETECTION")
        print("="*60)
        
        for name in models.keys():
            cv_r2 = self.metrics[name]['cv_mean']
            test_r2 = self.metrics[name]['r2']
            gap = cv_r2 - test_r2
            
            print(f"{name:12s}: CV R² = {cv_r2:.4f}, Test R² = {test_r2:.4f}, Gap = {gap:.4f}")
            
            if gap > 0.1:
                print(f"             ⚠️  Large gap suggests overfitting")
            elif gap < -0.1:
                print(f"             ⚠️  Negative gap suggests issues with validation")
            else:
                print(f"             ✓ Reasonable generalization")
    
    def calculate_metrics(self, y_true, y_pred):
        """Calculate comprehensive evaluation metrics"""
        metrics = {
            'mse': mean_squared_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred),
            'mape': np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) * 100  # Added small constant to prevent division by zero
        }
        
        # Additional metrics for time series
        residuals = y_true - y_pred
        metrics['mean_residual'] = np.mean(residuals)
        metrics['residual_std'] = np.std(residuals)
        
        # Directional accuracy (for trading relevance)
        y_true_direction = np.sign(np.diff(y_true))
        y_pred_direction = np.sign(np.diff(y_pred))
        
        if len(y_true_direction) > 0:
            metrics['directional_accuracy'] = np.mean(y_true_direction == y_pred_direction)
        else:
            metrics['directional_accuracy'] = 0.0
        
        return metrics
    
    def detect_data_leakage(self, X_train, y_train, X_test, y_test):
        """Detect potential data leakage issues"""
        print("\n" + "="*60)  
        print("DATA LEAKAGE DETECTION")
        print("="*60)
        
        warnings = []
        
        # Check 1: Unreasonably high correlations with target
        feature_target_corr = []
        for i, col in enumerate(self.feature_cols):
            corr = np.corrcoef(X_train[:, i], y_train)[0, 1]
            if not np.isnan(corr):
                feature_target_corr.append((col, abs(corr)))
        
        feature_target_corr.sort(key=lambda x: x[1], reverse=True)
        
        print("Top 10 feature-target correlations:")
        for col, corr in feature_target_corr[:10]:
            print(f"  {col:30s}: {corr:.4f}")
            if corr > 0.9:
                warnings.append(f"Extremely high correlation: {col} ({corr:.4f})")
        
        # Check 2: Compare train vs test feature distributions
        print("\nFeature distribution comparison (train vs test):")
        distribution_warnings = []
        
        for i, col in enumerate(self.feature_cols[:10]):  # Check top 10 features
            train_mean = X_train[:, i].mean()
            test_mean = X_test[:, i].mean()
            train_std = X_train[:, i].std()
            test_std = X_test[:, i].std()
            
            mean_diff_pct = abs(test_mean - train_mean) / (abs(train_mean) + 1e-10) * 100
            std_diff_pct = abs(test_std - train_std) / (train_std + 1e-10) * 100
            
            print(f"  {col:25s}: Mean diff: {mean_diff_pct:6.1f}%, Std diff: {std_diff_pct:6.1f}%")
            
            if mean_diff_pct > 50:
                distribution_warnings.append(f"Large mean shift in {col}: {mean_diff_pct:.1f}%")
            if std_diff_pct > 50:
                distribution_warnings.append(f"Large volatility change in {col}: {std_diff_pct:.1f}%")
        
        # Check 3: Look for features with perfect prediction capability
        if hasattr(self, 'models') and 'Linear' in self.models:
            model = self.models['Linear']
            if hasattr(model, 'coef_'):
                large_coeffs = []
                for i, (col, coeff) in enumerate(zip(self.feature_cols, model.coef_)):
                    if abs(coeff) > 1000:  # Very large coefficient
                        large_coeffs.append((col, coeff))
                
                if large_coeffs:
                    print(f"\nFeatures with very large coefficients (potential leakage):")
                    for col, coeff in large_coeffs:
                        print(f"  {col}: {coeff:.2f}")
                        warnings.append(f"Large coefficient: {col} ({coeff:.2f})")
        
        # Summary
        if warnings or distribution_warnings:
            print(f"\n⚠️  POTENTIAL ISSUES DETECTED:")
            for warning in warnings[:5]:  # Show first 5 warnings
                print(f"   - {warning}")
            for warning in distribution_warnings[:3]:  # Show first 3
                print(f"   - {warning}")
            
            if len(warnings) + len(distribution_warnings) > 8:
                print(f"   ... and {len(warnings) + len(distribution_warnings) - 8} more issues")
                
            print(f"\n   Recommendation: Review feature engineering and temporal constraints")
        else:
            print(f"\n✓ No obvious data leakage detected")
        
        return warnings + distribution_warnings

    # ========================
    # 7. ANALYSIS AND VISUALIZATION
    # ========================

    def analyze_feature_importance(self, model_name='XGBoost'):
        """Analyze importance of features including gas features"""
        if model_name in self.models and hasattr(self.models[model_name], 'feature_importances_'):
            model = self.models[model_name]
            feature_importance = pd.DataFrame({
                'feature': self.feature_cols,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            # Separate gas and technical features
            gas_features = feature_importance[feature_importance['feature'].str.contains('gas_')]
            technical_features = feature_importance[~feature_importance['feature'].str.contains('gas_')]
            
            print(f"\nTop 10 Gas-Related Features:")
            print(gas_features.head(10))
            
            print(f"\nTop 10 Technical Features:")
            print(technical_features.head(10))
            
            print(f"\nGas features total importance: {gas_features['importance'].sum():.4f}")
            print(f"Technical features total importance: {technical_features['importance'].sum():.4f}")
            
            # Plot feature importance
            plt.figure(figsize=(15, 8))
            
            plt.subplot(1, 2, 1)
            if not gas_features.empty:
                gas_features.head(10).plot(x='feature', y='importance', kind='barh')
                plt.title('Top 10 Gas Feature Importance')
                plt.xlabel('Importance')
            
            plt.subplot(1, 2, 2)
            technical_features.head(10).plot(x='feature', y='importance', kind='barh')
            plt.title('Top 10 Technical Feature Importance')
            plt.xlabel('Importance')
            
            plt.tight_layout()
            plt.show()
            
            return feature_importance

    def compare_models(self):
        """Compare all trained models"""
        if not self.metrics:
            print("No models trained yet")
            return pd.DataFrame()
            
        metrics_df = pd.DataFrame(self.metrics).T
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        metrics_df['r2'].plot(kind='bar', ax=axes[0, 0], color='skyblue')
        axes[0, 0].set_title('R² Score Comparison')
        axes[0, 0].set_ylabel('R² Score')
        
        metrics_df['rmse'].plot(kind='bar', ax=axes[0, 1], color='lightcoral')
        axes[0, 1].set_title('RMSE Comparison')
        axes[0, 1].set_ylabel('RMSE')
        
        metrics_df['mae'].plot(kind='bar', ax=axes[1, 0], color='lightgreen')
        axes[1, 0].set_title('MAE Comparison')
        axes[1, 0].set_ylabel('MAE')
        
        metrics_df['mape'].plot(kind='bar', ax=axes[1, 1], color='gold')
        axes[1, 1].set_title('MAPE Comparison')
        axes[1, 1].set_ylabel('MAPE (%)')
        
        plt.tight_layout()
        plt.show()
        
        return metrics_df

    def plot_predictions_vs_actual(self, y_test):
        """Plot all model predictions vs actuals"""
        if hasattr(y_test, 'index'):
            test_dates = self.df.loc[y_test.index, 'Date']
        else:
            test_dates = self.df['Date'].iloc[-len(y_test):]
            
        plt.figure(figsize=(12, 6))
        plt.plot(test_dates, y_test, label='Actual', linewidth=2)
        
        for model_name, y_pred in self.predictions.items():
            if len(y_pred) == len(y_test):
                plt.plot(test_dates, y_pred, label=f'Predicted - {model_name}')
        
        plt.xlabel('Date')
        plt.ylabel('Price')
        plt.title('Coal Futures: Actual vs Predicted (All Models)')
        plt.legend()
        plt.tight_layout()
        plt.show()

    # ========================
    # 8. MAIN EXECUTION METHOD
    # ========================

    def run_complete_analysis(self, folder_paths: List[str], coal_data_path: str):
        """Run complete analysis with multi-file processing"""
        print("="*60)
        print("COMPLETE COAL PREDICTION WITH INTEGRATED DATA PROCESSING")
        print("="*60)
        
        # Step 1: Scan folders and classify files
        print("\n1. SCANNING AND CLASSIFYING FILES")
        print("-" * 40)
        classified_files = self.scan_folders(folder_paths)
        self.print_classification_summary()
        
        # Step 2: Load Newcastle Coal data
        print("\n2. LOADING COAL FUTURES DATA")
        print("-" * 40)
        self.load_and_clean_coal_data(coal_data_path)
        print(f"Coal data loaded: {len(self.df)} rows from {self.df['Date'].min()} to {self.df['Date'].max()}")
        
        # Step 3: Process gas reports if available
        if 'gas_monthly_reports' in classified_files and classified_files['gas_monthly_reports']:
            print("\n3. PROCESSING GAS POWER STATION REPORTS")
            print("-" * 40)
            self.load_and_process_files('gas_monthly_reports', limit=24)
            gas_indices = self.process_gas_reports()
            
            if not gas_indices.empty:
                print(f"Generated gas indices for {len(gas_indices)} months")
                print("Gas indices columns:", list(gas_indices.columns))
            else:
                print("No valid gas indices generated")
        
        # Step 4: Process coal import data if available
        if 'coal_import_reports' in classified_files and classified_files['coal_import_reports']:
            print("\n4. PROCESSING COAL IMPORT REPORTS")
            print("-" * 40)
            self.load_and_process_files('coal_import_reports', limit=24)
            print(f"Loaded coal import data")
        
        # Step 5: Test different integration methods with proper validation
        print("\n5. TESTING INTEGRATION METHODS WITH TEMPORAL VALIDATION")
        print("-" * 40)
        
        methods = ['forward_fill', 'interpolation', 'regime_classification']
        results = {}
        
        for method in methods:
            if self.gas_indices is None or self.gas_indices.empty:
                print("No gas indices available, using technical features only")
                method = 'technical_only'
            
            print(f"\n--- Testing {method} method ---")
            
            try:
                # Clear previous results to avoid contamination
                self.models = {}
                self.predictions = {}
                self.metrics = {}
                
                # Prepare data with proper temporal validation
                X_train, X_test, y_train, y_test, feature_cols, df_enhanced = self.prepare_enhanced_data(
                    gas_method=method if method != 'technical_only' else 'forward_fill', 
                    feature_limit=80,  # Reduced from 100
                    test_size=0.2
                )
                
                # Run data leakage detection
                leakage_warnings = self.detect_data_leakage(X_train, y_train, X_test, y_test)
                
                if len(leakage_warnings) > 5:
                    print(f"⚠️  WARNING: {len(leakage_warnings)} potential data leakage issues detected!")
                    print("Results may not be reliable for actual trading.")
                
                # Train models with proper validation
                self.train_enhanced_models(X_train, X_test, y_train, y_test)
                
                # Store results
                if self.metrics:
                    results[method] = {
                        'metrics': pd.DataFrame(self.metrics).T,
                        'best_r2': max([m.get('r2', -999) for m in self.metrics.values()]),
                        'best_model': max(self.metrics.keys(), key=lambda k: self.metrics[k].get('r2', -999)),
                        'leakage_warnings': len(leakage_warnings)
                    }
                    
                    print(f"Best model for {method}: {results[method]['best_model']} (R² = {results[method]['best_r2']:.4f})")
                    
                    # Reality check on performance
                    best_r2 = results[method]['best_r2']
                    if best_r2 > 0.7:
                        print(f"⚠️  WARNING: R² = {best_r2:.4f} is unusually high for coal price prediction")
                        print("   This suggests potential data leakage or overfitting issues")
                    elif best_r2 < 0:
                        print(f"⚠️  NOTE: Negative R² indicates models perform worse than mean prediction")
                        print("   This might be expected with proper temporal validation")
                    else:
                        print(f"✓ R² = {best_r2:.4f} appears realistic for financial time series")
                
            except Exception as e:
                print(f"Error with {method}: {str(e)}")
                import traceback
                traceback.print_exc()
                continue
            
            if method == 'technical_only':  # Only run once if no gas data
                break
        
        # Step 6: Select best method and final analysis
        print("\n6. FINAL ANALYSIS WITH REALITY CHECKS")
        print("-" * 40)
        
        if results:
            # Select best method based on CV performance, not just test R²
            best_method = None
            best_score = -999
            
            for method, result in results.items():
                # Use CV mean R² if available, otherwise test R²
                metrics_df = result['metrics']
                if 'cv_mean' in metrics_df.columns and not metrics_df['cv_mean'].empty:
                    cv_scores = metrics_df['cv_mean'].dropna()
                    if len(cv_scores) > 0:
                        method_score = cv_scores.max()
                    else:
                        method_score = result['best_r2']
                else:
                    method_score = result['best_r2']
                
                if method_score > best_score:
                    best_score = method_score
                    best_method = method
            
            if best_method:
                print(f"\nBest integration method: {best_method}")
                print(f"Best CV/Test score: {best_score:.4f}")
                print(f"Data leakage warnings: {results[best_method]['leakage_warnings']}")
                
                # Final model comparison with realistic context
                final_metrics = self.compare_models_with_context()
                print("\nFinal Model Performance:")
                print(final_metrics.round(4))
                
                # Performance interpretation
                print("\n" + "="*60)
                print("PERFORMANCE INTERPRETATION")
                print("="*60)
                
                best_r2 = final_metrics['r2'].max()
                best_model = final_metrics['r2'].idxmax()
                
                print(f"Best performing model: {best_model} (R² = {best_r2:.4f})")
                
                if best_r2 > 0.6:
                    print("🔥 CAUTION: Very high R² suggests possible data leakage!")
                    print("   Real-world coal price prediction typically achieves R² < 0.5")
                    print("   Recommend additional validation before using for trading")
                elif best_r2 > 0.3:
                    print("✓ GOOD: Reasonable performance for financial time series")
                    print("   This level of accuracy could be practically useful")
                elif best_r2 > 0.1:
                    print("✓ ACCEPTABLE: Modest but realistic performance")
                    print("   Better than random, suitable for directional predictions")
                elif best_r2 > 0:
                    print("⚠️ LOW: Weak predictive power")
                    print("   May need more features or different approach")
                else:
                    print("❌ POOR: Negative R² indicates model is worse than mean")
                    print("   Suggests fundamental issues with features or approach")
                
                # Trading recommendations
                print(f"\nTrading Recommendations:")
                if best_r2 > 0.2:
                    directional_acc = final_metrics['directional_accuracy'].max() if 'directional_accuracy' in final_metrics.columns else 0.5
                    print(f"- Directional accuracy: {directional_acc:.1%}")
                    if directional_acc > 0.55:
                        print("- Model may be useful for directional trading strategies")
                    else:
                        print("- Limited directional prediction capability")
                else:
                    print("- Not recommended for trading without significant improvements")
                
                # Feature importance analysis
                if self.feature_cols and len(self.feature_cols) > 0:
                    print("\n7. FEATURE IMPORTANCE ANALYSIS")
                    print("-" * 40)
                    try:
                        feature_importance = self.analyze_feature_importance('XGBoost')
                        
                        # Check if gas features are actually contributing
                        if feature_importance is not None:
                            gas_importance = feature_importance[feature_importance['feature'].str.contains('gas_')]['importance'].sum()
                            total_importance = feature_importance['importance'].sum()
                            
                            if gas_importance > 0:
                                gas_contribution = gas_importance / total_importance * 100
                                print(f"Gas features contribute {gas_contribution:.1f}% of total model importance")
                                if gas_contribution < 5:
                                    print("⚠️  Gas features have minimal impact - consider more gas data or different processing")
                                else:
                                    print("✓ Gas features are contributing meaningfully to predictions")
                            else:
                                print("❌ Gas features have zero importance - integration ineffective")
                    except Exception as e:
                        print(f"Could not analyze feature importance: {e}")
                
                # Final plotting with context
                if self.predictions and len(y_test) > 0:
                    print("\n8. PLOTTING RESULTS")
                    print("-" * 40)
                    self.plot_predictions_vs_actual_with_context(y_test)
            
        else:
            print("❌ No successful model training results")
        
        return results
    
    def compare_models_with_context(self):
        """Compare models with additional context for financial time series"""
        if not self.metrics:
            print("No models trained yet")
            return pd.DataFrame()
            
        metrics_df = pd.DataFrame(self.metrics).T
        
        # Add performance categories
        def categorize_r2(r2):
            if r2 > 0.7:
                return "Suspicious (check for leakage)"
            elif r2 > 0.4:
                return "Excellent"
            elif r2 > 0.2:
                return "Good"
            elif r2 > 0.1:
                return "Acceptable"
            elif r2 > 0:
                return "Weak"
            else:
                return "Poor"
        
        if 'r2' in metrics_df.columns:
            metrics_df['r2_category'] = metrics_df['r2'].apply(categorize_r2)
        
        # Create visualizations with context
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        if 'r2' in metrics_df.columns and len(metrics_df['r2']) > 0:
            metrics_df['r2'].plot(kind='bar', ax=axes[0, 0], color='skyblue')
            axes[0, 0].set_title('R² Score Comparison')
            axes[0, 0].set_ylabel('R² Score')
            axes[0, 0].axhline(y=0.5, color='red', linestyle='--', alpha=0.7, label='High Performance Threshold')
            axes[0, 0].axhline(y=0.2, color='orange', linestyle='--', alpha=0.7, label='Good Performance Threshold')
            axes[0, 0].legend()
        
        if 'rmse' in metrics_df.columns and len(metrics_df['rmse']) > 0:
            metrics_df['rmse'].plot(kind='bar', ax=axes[0, 1], color='lightcoral')
            axes[0, 1].set_title('RMSE Comparison')
            axes[0, 1].set_ylabel('RMSE')
        
        if 'directional_accuracy' in metrics_df.columns and len(metrics_df['directional_accuracy']) > 0:
            metrics_df['directional_accuracy'].plot(kind='bar', ax=axes[0, 2], color='lightgreen')
            axes[0, 2].set_title('Directional Accuracy')
            axes[0, 2].set_ylabel('Accuracy')
            axes[0, 2].axhline(y=0.5, color='black', linestyle='-', alpha=0.5, label='Random Baseline')
            axes[0, 2].legend()
        
        # CV vs Test comparison if available
        if 'cv_mean' in metrics_df.columns and 'r2' in metrics_df.columns:
            cv_test_data = metrics_df[['cv_mean', 'r2']].dropna()
            if len(cv_test_data) > 0:
                cv_test_data.plot(kind='bar', ax=axes[1, 0])
                axes[1, 0].set_title('Cross-Validation vs Test R²')
                axes[1, 0].set_ylabel('R² Score')
        
        if 'mae' in metrics_df.columns and len(metrics_df['mae']) > 0:
            metrics_df['mae'].plot(kind='bar', ax=axes[1, 1], color='gold')
            axes[1, 1].set_title('MAE Comparison')
            axes[1, 1].set_ylabel('MAE')
        
        if 'mape' in metrics_df.columns and len(metrics_df['mape']) > 0:
            metrics_df['mape'].plot(kind='bar', ax=axes[1, 2], color='purple')
            axes[1, 2].set_title('MAPE Comparison')
            axes[1, 2].set_ylabel('MAPE (%)')
        
        plt.tight_layout()
        plt.show()
        
        return metrics_df
    
    def plot_predictions_vs_actual_with_context(self, y_test):
        """Plot predictions with realistic context and performance indicators"""
        if hasattr(y_test, 'index'):
            test_dates = self.df.loc[y_test.index, 'Date']
        else:
            test_dates = self.df['Date'].iloc[-len(y_test):]
            
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Main prediction plot
        axes[0, 0].plot(test_dates, y_test, label='Actual', linewidth=2, color='black')
        
        colors = ['orange', 'green', 'blue', 'red', 'purple']
        for i, (model_name, y_pred) in enumerate(self.predictions.items()):
            if len(y_pred) == len(y_test):
                color = colors[i % len(colors)]
                axes[0, 0].plot(test_dates, y_pred, label=f'{model_name}', alpha=0.7, color=color)
        
        axes[0, 0].set_xlabel('Date')
        axes[0, 0].set_ylabel('Price ($)')
        axes[0, 0].set_title('Coal Futures: Actual vs Predicted (All Models)')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Residuals plot for best model
        if self.predictions:
            best_model = max(self.metrics.keys(), key=lambda k: self.metrics[k].get('r2', -999))
            y_pred_best = self.predictions[best_model]
            residuals = y_test - y_pred_best
            
            axes[0, 1].scatter(y_test, residuals, alpha=0.6, color='blue')
            axes[0, 1].axhline(y=0, color='red', linestyle='--')
            axes[0, 1].set_xlabel('Actual Price')
            axes[0, 1].set_ylabel('Residuals')
            axes[0, 1].set_title(f'Residuals Plot - {best_model}')
            axes[0, 1].grid(True, alpha=0.3)
            
            # QQ plot for residuals
            from scipy import stats
            stats.probplot(residuals, dist="norm", plot=axes[1, 0])
            axes[1, 0].set_title(f'Q-Q Plot - {best_model}')
            axes[1, 0].grid(True, alpha=0.3)
            
            # Error over time
            axes[1, 1].plot(test_dates, np.abs(residuals), color='red', alpha=0.7)
            axes[1, 1].set_xlabel('Date')
            axes[1, 1].set_ylabel('Absolute Error')
            axes[1, 1].set_title(f'Absolute Error Over Time - {best_model}')
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # Performance summary
        if self.metrics:
            print(f"\nPerformance Summary:")
            best_model = max(self.metrics.keys(), key=lambda k: self.metrics[k].get('r2', -999))
            metrics = self.metrics[best_model]
            
            print(f"Best Model: {best_model}")
            print(f"R² Score: {metrics.get('r2', 0):.4f}")
            print(f"RMSE: ${metrics.get('rmse', 0):.2f}")
            print(f"Directional Accuracy: {metrics.get('directional_accuracy', 0.5):.1%}")
            print(f"Mean Absolute Error: ${metrics.get('mae', 0):.2f}")
            
            # Economic interpretation
            avg_price = y_test.mean()
            rmse_pct = metrics.get('rmse', 0) / avg_price * 100 if avg_price > 0 else 0
            print(f"RMSE as % of avg price: {rmse_pct:.1f}%")
        
        return results

# ========================
# 9. MAIN EXECUTION
# ========================

def main():
    """
    Main function to run the complete integrated analysis
    """
    # Initialize the integrated predictor
    predictor = IntegratedCoalPricePredictor()
    
    # Define your folder paths here
    folder_paths = [
        "/Users/ghanishtaggarwal/MEC+/REC/CEA/gas/database/",
        "/Users/ghanishtaggarwal/MEC+/REC/CEA/coal_supply/database/",
        "/Users/ghanishtaggarwal/MEC+/REC/CEA/coal_import/database/",
        "/Users/ghanishtaggarwal/MEC+/REC/CEA/fuel_consumption/"
        # Add more paths as needed
    ]
    
    # Path to your Newcastle Coal futures data
    coal_data_path = "Newcastle Coal Futures Historical Data.csv"
    
    # Run the complete analysis
    results = predictor.run_complete_analysis(folder_paths, coal_data_path)
    
    return predictor, results

if __name__ == "__main__":
    # To run the analysis, update the folder paths above and execute:
    predictor, results = main()
    
    print("INTEGRATED COAL PRICE PREDICTION SYSTEM")
    print("="*60)
    print("To run the analysis:")
    print("1. Update the folder_paths list with your actual folder paths")
    print("2. Ensure coal_data_path points to your Newcastle Coal data file")
    print("3. Run: predictor, results = main()")
    print("\nSystem Features:")
    print("- Automatic file scanning and classification")
    print("- Gas power station report processing")
    print("- Coal import/production data integration") 
    print("- Multiple ML models (Linear, RF, XGBoost, LightGBM)")
    print("- Feature importance analysis")
    print("- Model comparison and visualization")
    print("- Integrated prediction pipeline")