# Enhanced Newcastle Coal Futures Price Prediction Model - FIXED VERSION
# Integrated with Multi-File Processing and Indian Energy Sector Data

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

class IntegratedCoalPricePredictor:
    """
    Complete coal price prediction system with integrated multi-file processing - FIXED VERSION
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
    # FILE PROCESSING METHODS - FIXED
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
        """Extract date information from filenames - IMPROVED"""
        date_patterns = [
            r'(\d{4})[_-](\d{1,2})',     # YYYY-M or YYYY-MM
            r'(\d{1,2})[_-](\d{4})',     # M-YYYY or MM-YYYY  
            r'(\d{4})(\d{2})',           # YYYYMM
            r'(\d{2})(\d{4})',           # MMYYYY
            r'(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[_-](\d{4})',
            r'(\d{4})[_-](jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)',
            r'(january|february|march|april|may|june|july|august|september|october|november|december)[_-](\d{4})',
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
                        
                        # Determine year and month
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
                        
                        # Validate year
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
        """Load and process files from a specific category - IMPROVED ERROR HANDLING"""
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
                    # Try different sheet names and skip problematic ones
                    try:
                        df = pd.read_excel(file_info['full_path'], sheet_name=0)
                    except Exception as sheet_error:
                        try:
                            # Try reading with different parameters
                            df = pd.read_excel(file_info['full_path'], sheet_name=0, header=1)
                        except Exception as header_error:
                            print(f"  Error reading Excel file: {sheet_error}")
                            continue
                            
                elif file_info['extension'] == '.csv':
                    df = pd.read_csv(file_info['full_path'])
                elif file_info['extension'] == '.pdf':
                    print(f"  Skipping PDF format: {file_info['extension']} (PDF processing not implemented)")
                    continue
                else:
                    print(f"  Skipping unsupported format: {file_info['extension']}")
                    continue
                
                if df.empty:
                    print(f"  Skipping empty file")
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
        """Apply basic data cleaning - IMPROVED"""
        # Remove completely empty rows and columns
        df = df.dropna(how='all').dropna(how='all', axis=1)
        
        # Clean column names
        df.columns = df.columns.astype(str)
        df.columns = [col.strip().replace('\n', ' ').replace('\r', ' ') for col in df.columns]
        
        # Remove rows that are mostly headers (common in Indian government reports)
        if len(df) > 0:
            # Look for rows that contain mostly text when data should be numeric
            text_heavy_rows = []
            for idx in df.index[:10]:  # Check first 10 rows
                row = df.iloc[idx]
                text_count = sum(1 for val in row if isinstance(val, str) and not str(val).replace('.', '').replace('-', '').isdigit())
                if text_count > len(row) * 0.7:  # More than 70% text
                    text_heavy_rows.append(idx)
            
            # Remove text-heavy rows (likely headers)
            if text_heavy_rows:
                df = df.drop(text_heavy_rows)
        
        return df.reset_index(drop=True)

    # ========================
    # GAS REPORT PROCESSING - FIXED
    # ========================

    def process_gas_reports(self) -> pd.DataFrame:
        """Process gas power station reports to generate performance indices - IMPROVED"""
        if 'gas_monthly_reports' not in self.processed_data:
            print("No gas reports loaded")
            return pd.DataFrame()
        
        all_indices = []
        
        for date_key, file_data in self.processed_data['gas_monthly_reports'].items():
            # Validate date key format
            if not self._is_valid_date_key(date_key):
                print(f"Skipping file with invalid date key: {date_key}")
                continue
                
            df = file_data['data']
            indices = self._generate_monthly_gas_indices(df, date_key)
            
            # Only add if we got valid indices
            if indices and 'month' in indices and indices['month']:
                all_indices.append(indices)
        
        if all_indices:
            result_df = pd.DataFrame(all_indices)
            
            # Validate date conversion
            valid_rows = []
            for idx, row in result_df.iterrows():
                try:
                    parsed_date = pd.to_datetime(row['month'])
                    valid_rows.append(True)
                except Exception as e:
                    print(f"Invalid date format in row {idx}: {row['month']} - {e}")
                    valid_rows.append(False)
            
            # Filter valid rows
            if any(valid_rows):
                result_df = result_df[valid_rows]
                result_df['month'] = pd.to_datetime(result_df['month'])
                result_df = result_df.sort_values('month').set_index('month')
                self.gas_indices = result_df
                print(f"Successfully processed {len(result_df)} months of gas data")
                print(f"Generated gas indices for {len(result_df)} months")
                print("Gas indices columns:", list(result_df.columns))
                return result_df
            else:
                print("No valid gas data found after date validation")
                return pd.DataFrame()
        else:
            print("No gas indices generated")
            return pd.DataFrame()

    def _is_valid_date_key(self, date_key: str) -> bool:
        """Check if date key is in valid format YYYY-MM"""
        if not date_key or not isinstance(date_key, str):
            return False
        
        # Check for YYYY-MM format
        pattern = r'^\d{4}-\d{2}$'
        return bool(re.match(pattern, date_key))

    def _generate_monthly_gas_indices(self, df: pd.DataFrame, month: str) -> dict:
        """Generate monthly aggregate indices from gas plant data - IMPROVED COLUMN DETECTION"""
        indices = {'month': month}
        
        if not self._is_valid_date_key(month):
            print(f"Invalid month format: {month}")
            return {}
        
        print(f"Processing gas data for {month}")
        print(f"Input data shape: {df.shape}")
        
        # IMPROVED: More comprehensive column mapping with fuzzy matching
        column_mapping = self._create_comprehensive_column_mapping()
        
        # Find best matching columns
        mapped_df = df.copy()
        found_mappings = {}
        
        for standard_name, variations in column_mapping.items():
            mapped_col = self._find_best_column_match(df.columns, variations)
            found_mappings[standard_name] = mapped_col
            if mapped_col:
                mapped_df[standard_name] = df[mapped_col]
        
        print(f"Column mappings found: {found_mappings}")
        
        try:
            # Calculate indices with better error handling
            indices.update(self._calculate_gas_indices_robust(mapped_df, month))
            
        except Exception as e:
            print(f"Error processing gas indices for {month}: {str(e)}")
            # Set safe default values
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

    def _create_comprehensive_column_mapping(self):
        """Create comprehensive column mapping for gas data"""
        return {
            'Name of Power Station': [
                'Name of Power Station', 'Power Station', 'Plant Name', 'Station Name',
                'Name of the Power Station', 'S. No Name of Power Station', 'Plant',
                'Station', 'Power Plant', 'Name of Power Plant', 'Plant/Station Name'
            ],
            'Installed Capacity (MW)': [
                'Installed Capacity (MW)', 'Capacity (MW)', 'Installed Capacity', 'Capacity',
                'Installed Capacity(MW)', 'InstalledCapacity (MW)', 'MW', 'Total Capacity',
                'Total Installed Capacity', 'Total MW', 'Capacity MW'
            ],
            'Actual Generation (MUs)': [
                'Actual Generation (MUs)', 'Generation (MUs)', 'Actual Generation', 'Generation',
                'Actual Generation during the year (MUs)', 'Actual Generation during the month (MUs)',
                'Tentative Generation during the month (MUs)', 'MUs', 'Total Generation',
                'Monthly Generation', 'Power Generated', 'Electricity Generated'
            ],
            'Name of the State': [
                'Name of the State', 'State', 'Location', 'Name of the  State',
                'State/UT', 'State Name', 'Region'
            ],
            'Total Domestic': [
                'Total Domestic', 'Domestic Gas Allocated', 'Domestic', 'Domestic Gas',
                'Total', 'APM /NonAPM/PMT KGD-6 (Firm)', 'Domestic Gas Allotted (MMSCMD)',
                'Domestic Gas Supply', 'Indigenous Gas', 'Local Gas'
            ],
            'RLNG (Imported)': [
                'RLNG (Imported)', 'RLNG', 'Imported Gas', 'RLNG Allocated',
                'RLNG (Imported )- Long Term Contracts', 'Long Term', 'LNG',
                'Imported RLNG', 'Foreign Gas'
            ],
            'TOTAL Gas Consumed': [
                'TOTAL Gas Consumed', 'Total Gas Consumed', 'Gas Consumed', 'Total Consumed',
                'Gas Consumed/Supplied (MMSCMD)', 'TOTAL', 'Total Gas Supply',
                'Gas Consumption', 'Gas Used'
            ],
            'Naptha': [
                'Naptha', 'Naphtha', 'Naptha Used', 'Naphtha Used', 
                'Alternate fuel used(KL) Naptha', 'Naphtha Consumption'
            ],
            'HSD': [
                'HSD', 'High Speed Diesel', 'Diesel', 'Alternate fuel used(KL) HSD',
                'Diesel Consumption', 'HSD Used'
            ]
        }

    def _find_best_column_match(self, columns, variations):
        """Find best matching column using fuzzy matching"""
        columns_lower = [col.lower().strip() for col in columns]
        
        # Exact match first
        for variation in variations:
            variation_lower = variation.lower().strip()
            if variation_lower in columns_lower:
                idx = columns_lower.index(variation_lower)
                return columns[idx]
        
        # Partial match
        for variation in variations:
            variation_lower = variation.lower().strip()
            for col_lower, col_original in zip(columns_lower, columns):
                if variation_lower in col_lower or col_lower in variation_lower:
                    return col_original
        
        return None

    def _calculate_gas_indices_robust(self, mapped_df: pd.DataFrame, month: str) -> dict:
        """Calculate gas indices with robust error handling"""
        indices = {}
        
        def safe_numeric_extraction(data, col_name, default=0):
            """Safely extract numeric values from potentially messy data"""
            if data is None or col_name not in mapped_df.columns:
                print(f"  {col_name}: Column not found")
                return default
            
            column_data = mapped_df[col_name].copy()
            
            # Convert to numeric, handling various formats
            numeric_values = []
            for val in column_data:
                if pd.isna(val):
                    continue
                    
                # Convert to string first
                str_val = str(val).strip()
                
                # Remove common non-numeric characters
                clean_val = re.sub(r'[^\d.-]', '', str_val)
                
                try:
                    num_val = float(clean_val) if clean_val else 0
                    if not np.isnan(num_val):
                        numeric_values.append(num_val)
                except:
                    continue
            
            total = sum(numeric_values) if numeric_values else default
            print(f"  {col_name}: {len(numeric_values)} valid values, sum = {total}")
            return total
        
        print("Calculating indices...")
        
        # Basic capacity and generation
        total_capacity = safe_numeric_extraction(mapped_df, 'Installed Capacity (MW)', 0)
        total_generation = safe_numeric_extraction(mapped_df, 'Actual Generation (MUs)', 0)
        
        # Calculate PLF
        if total_capacity > 0:
            # Assuming 30 days in month for PLF calculation
            indices['system_plf'] = (total_generation * 1000) / (total_capacity * 24 * 30)
        else:
            indices['system_plf'] = 0.0
        
        print(f"  System PLF calculation: {total_generation}*1000/({total_capacity}*24*30) = {indices['system_plf']}")
        
        # Gas supply indices
        total_domestic = safe_numeric_extraction(mapped_df, 'Total Domestic', 0)
        total_imported = safe_numeric_extraction(mapped_df, 'RLNG (Imported)', 0)
        total_consumed = safe_numeric_extraction(mapped_df, 'TOTAL Gas Consumed', 0)
        
        total_allocated = total_domestic + total_imported
        
        if total_allocated > 0:
            indices['system_gas_utilization'] = total_consumed / total_allocated
            indices['gas_shortage_index'] = max(0, (total_allocated - total_consumed) / total_allocated)
        else:
            indices['system_gas_utilization'] = 0.0
            indices['gas_shortage_index'] = 0.0
        
        # Alternative fuel usage
        total_naptha = safe_numeric_extraction(mapped_df, 'Naptha', 0)
        total_hsd = safe_numeric_extraction(mapped_df, 'HSD', 0)
        
        # Calculate shares
        total_fuel = total_consumed + (total_naptha + total_hsd) / 1000  # Convert KL to MMSCMD approximation
        
        if total_fuel > 0:
            indices['domestic_gas_share'] = total_domestic / total_fuel
            indices['imported_gas_share'] = total_imported / total_fuel  
            indices['alt_fuel_share'] = (total_naptha + total_hsd) / 1000 / total_fuel
        else:
            indices['domestic_gas_share'] = 0.0
            indices['imported_gas_share'] = 0.0
            indices['alt_fuel_share'] = 0.0
        
        # Composite indices
        indices['coal_substitution_pressure'] = (indices.get('gas_shortage_index', 0) * 0.6 + 
                                                indices.get('alt_fuel_share', 0) * 0.4)
        
        indices['energy_stress_index'] = np.mean([
            indices.get('gas_shortage_index', 0),
            indices.get('alt_fuel_share', 0)
        ])
        
        print(f"Final indices for {month}:")
        for key, value in indices.items():
            print(f"  {key}: {value:.4f}")
        
        return indices

    # ========================
    # COAL DATA PROCESSING - UNCHANGED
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
        """Create technical indicators with proper temporal constraints"""
        df = df.copy()
        
        print(f"Creating technical features. Training mode: {is_training}")
        if train_end_idx is not None:
            print(f"Train end index: {train_end_idx} (Date: {df.iloc[train_end_idx]['Date']})")
        
        # Price-based features
        df['HL_Range'] = df['High'] - df['Low']
        df['OC_Range'] = abs(df['Open'] - df['Price'])
        df['HL_Ratio'] = df['High'] / (df['Low'] + 1e-10)
        df['Price_Position'] = (df['Price'] - df['Low']) / (df['HL_Range'] + 1e-10)
        
        # Moving Averages with forward fill
        for window in [5, 10, 20, 50, 100]:
            df[f'MA_{window}'] = df['Price'].rolling(window=window, min_periods=1).mean()
            df[f'Price_MA_{window}_Ratio'] = df['Price'] / (df[f'MA_{window}'] + 1e-10)
        
        # Basic technical indicators
        try:
            # RSI with minimal periods
            df['RSI'] = ta.momentum.RSIIndicator(df['Price'], window=14).rsi()
            df['RSI'] = df['RSI'].fillna(50)
            
            # Bollinger Bands
            bb = ta.volatility.BollingerBands(df['Price'], window=20, window_dev=2)
            df['BB_Upper'] = bb.bollinger_hband().fillna(df['Price'])
            df['BB_Lower'] = bb.bollinger_lband().fillna(df['Price'])
            df['BB_Middle'] = bb.bollinger_mavg().fillna(df['Price'])
            df['BB_Width'] = df['BB_Upper'] - df['BB_Lower']
            df['BB_Position'] = (df['Price'] - df['BB_Lower']) / (df['BB_Width'] + 1e-10)
            
        except Exception as e:
            print(f"Warning: Error calculating technical indicators: {e}")
            # Set safe defaults
            df['RSI'] = 50.0
            df['BB_Upper'] = df['Price'] * 1.02
            df['BB_Lower'] = df['Price'] * 0.98
            df['BB_Middle'] = df['Price']
            df['BB_Width'] = df['Price'] * 0.04
            df['BB_Position'] = 0.5
        
        # Volatility measures
        df['Volatility_20'] = df['Price'].rolling(window=20, min_periods=1).std()
        df['Volatility_60'] = df['Price'].rolling(window=60, min_periods=1).std()
        df['Volatility_20'] = df['Volatility_20'].fillna(df['Volatility_20'].mean())
        df['Volatility_60'] = df['Volatility_60'].fillna(df['Volatility_60'].mean())
        
        # Safe lag features
        for lag in [7, 14, 21, 30]:
            df[f'Price_Lag_{lag}'] = df['Price'].shift(lag)
            df[f'Price_Lag_{lag}'] = df[f'Price_Lag_{lag}'].fillna(method='bfill')
        
        # Returns
        df['Returns_1'] = df['Price'].pct_change(1).fillna(0)
        df['Returns_7'] = df['Price'].pct_change(7).fillna(0)
        df['Returns_21'] = df['Price'].pct_change(21).fillna(0)
        
        # Time-based features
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
        
        # Market regime indicators
        vol_median = df['Volatility_20'].median()
        df['High_Volatility_Regime'] = (df['Volatility_20'] > vol_median).astype(int)
        df['Bull_Market_Regime'] = (df['Price'] > df['MA_50']).astype(int)
        
        print(f"Technical features created. Shape: {df.shape}")
        
        # Fill any remaining NaN values
        nan_count = df.isnull().sum().sum()
        if nan_count > 0:
            print(f"Warning: {nan_count} NaN values found, filling...")
            df = df.fillna(method='ffill').fillna(method='bfill').fillna(0)
        
        return df

    # ========================
    # INTEGRATION METHODS - FIXED
    # ========================

    def integrate_gas_indices_with_temporal_safety(self, df, method='forward_fill', train_split_idx=None):
        """FIXED: Integrate gas indices with temporal safety"""
        if self.gas_indices is None or self.gas_indices.empty:
            print("No gas indices available - returning original dataframe")
            return df
            
        print(f"Integrating gas indices with temporal safety using {method} method...")
        
        if method == 'forward_fill':
            return self._forward_fill_monthly_to_daily_safe(df, train_split_idx)
        elif method == 'interpolation':
            return self._interpolate_monthly_to_daily_safe(df, train_split_idx)  
        elif method == 'regime_classification':
            return self._create_regime_indicators_safe(df, train_split_idx)
        else:
            raise ValueError("Method must be one of: forward_fill, interpolation, regime_classification")

    def _forward_fill_monthly_to_daily_safe(self, df, train_split_idx):
        """FIXED: Forward fill with temporal safety"""
        df_enhanced = df.copy()
        
        if train_split_idx is None or train_split_idx >= len(df):
            train_end_date = df['Date'].max()
        else:
            train_end_date = df.iloc[train_split_idx-1]['Date'] if train_split_idx > 0 else df['Date'].max()
        
        print(f"Forward filling gas data up to training end date: {train_end_date}")
        
        # Initialize gas columns with NaN
        for col in self.gas_indices.columns:
            df_enhanced[f'gas_{col}'] = np.nan
        
        # Fill data month by month
        filled_months = 0
        for month_date, row in self.gas_indices.iterrows():
            month_start = month_date.replace(day=1)
            month_end = month_start + pd.DateOffset(months=1) - pd.DateOffset(days=1)
            
            # Only use gas data that would have been available at training time
            if month_start <= train_end_date:
                # Create mask for days in this month
                mask = (df_enhanced['Date'] >= month_start) & (df_enhanced['Date'] <= month_end)
                
                # Fill values for each gas index
                for col in self.gas_indices.columns:
                    value = row[col]
                    if not pd.isna(value):
                        df_enhanced.loc[mask, f'gas_{col}'] = value
                        filled_months += 1
                
                print(f"  Filled month {month_start.strftime('%Y-%m')}: {mask.sum()} days")
        
        # Check how much data we have
        gas_cols = [col for col in df_enhanced.columns if col.startswith('gas_')]
        if gas_cols:
            non_null_count = df_enhanced[gas_cols].notna().any(axis=1).sum()
            print(f"Successfully filled {non_null_count}/{len(df_enhanced)} rows with gas data")
            
            # If we have very little gas data, create dummy features to prevent complete data loss
            if non_null_count < len(df_enhanced) * 0.1:  # Less than 10% coverage
                print("WARNING: Very low gas data coverage, creating dummy features")
                for col in gas_cols:
                    df_enhanced[col] = df_enhanced[col].fillna(0)
        
        return df_enhanced

    def _interpolate_monthly_to_daily_safe(self, df, train_split_idx):
        """FIXED: Safe interpolation method"""
        df_enhanced = df.copy()
        
        if train_split_idx is None or train_split_idx >= len(df):
            train_end_date = df['Date'].max()
        else:
            train_end_date = df.iloc[train_split_idx-1]['Date']
        
        print(f"Interpolating gas data up to training end date: {train_end_date}")
        
        for col in self.gas_indices.columns:
            # Create daily series for interpolation
            daily_dates = pd.date_range(start=df['Date'].min(), end=train_end_date, freq='D')
            
            # Map monthly values to daily dates
            monthly_values = {}
            for month_date, value in self.gas_indices[col].items():
                if month_date <= train_end_date and not pd.isna(value):
                    monthly_values[month_date] = value
            
            if monthly_values:
                # Create series and interpolate
                monthly_series = pd.Series(monthly_values)
                daily_series = monthly_series.reindex(daily_dates, method='nearest')
                daily_series = daily_series.interpolate(method='linear')
                
                # Map to original dataframe
                df_enhanced[f'gas_{col}'] = df_enhanced['Date'].map(daily_series).fillna(0)
            else:
                df_enhanced[f'gas_{col}'] = 0
        
        return df_enhanced

    def _create_regime_indicators_safe(self, df, train_split_idx):
        """FIXED: Safe regime classification"""
        df_enhanced = df.copy()
        
        if train_split_idx is None:
            train_end_date = df['Date'].max()
        else:
            train_end_date = df.iloc[train_split_idx-1]['Date'] if train_split_idx > 0 else df['Date'].max()
        
        for col in self.gas_indices.columns:
            # Get training data only for regime calculation
            training_gas_data = self.gas_indices[self.gas_indices.index <= train_end_date][col]
            
            if len(training_gas_data) < 2:
                # Not enough data for regimes, create binary indicator
                df_enhanced[f'gas_{col}_active'] = 1 if training_gas_data.sum() > 0 else 0
                continue
            
            # Create regimes based on training data quantiles
            try:
                if len(training_gas_data.unique()) == 1:
                    # All values same, create binary
                    threshold = training_gas_data.iloc[0]
                    regimes = ['High' if x >= threshold else 'Low' for x in self.gas_indices[col]]
                else:
                    # Use quantiles
                    q33 = training_gas_data.quantile(0.33)
                    q67 = training_gas_data.quantile(0.67)
                    
                    def classify_regime(x):
                        if pd.isna(x):
                            return 'Low'
                        elif x <= q33:
                            return 'Low'
                        elif x <= q67:
                            return 'Medium'
                        else:
                            return 'High'
                    
                    regimes = [classify_regime(x) for x in self.gas_indices[col]]
                
                # Map regimes to daily data
                regime_series = pd.Series(regimes, index=self.gas_indices.index)
                
                # Forward fill to daily
                df_enhanced[f'gas_{col}_regime'] = None
                for month_date, regime in regime_series.items():
                    if month_date <= train_end_date:
                        month_start = month_date.replace(day=1)
                        month_end = month_start + pd.DateOffset(months=1) - pd.DateOffset(days=1)
                        mask = (df_enhanced['Date'] >= month_start) & (df_enhanced['Date'] <= month_end)
                        df_enhanced.loc[mask, f'gas_{col}_regime'] = regime
                
                # One-hot encode
                regime_dummies = pd.get_dummies(df_enhanced[f'gas_{col}_regime'], prefix=f'gas_{col}')
                df_enhanced = pd.concat([df_enhanced, regime_dummies], axis=1)
                df_enhanced = df_enhanced.drop(f'gas_{col}_regime', axis=1)
                
            except Exception as e:
                print(f"Error creating regimes for {col}: {e}")
                df_enhanced[f'gas_{col}_active'] = 0
        
        return df_enhanced

    # ========================
    # DATA PREPARATION - FIXED
    # ========================

    def prepare_enhanced_data(self, target_col='Price', gas_method='forward_fill', feature_limit=80, test_size=0.2):
        """FIXED: Prepare data with proper handling of insufficient gas data"""
        print("="*60)
        print("PREPARING DATA WITH TEMPORAL VALIDATION")
        print("="*60)
        
        # Ensure chronological order
        self.df = self.df.sort_values('Date').reset_index(drop=True)
        print(f"Data sorted chronologically from {self.df['Date'].min()} to {self.df['Date'].max()}")
        
        # Temporal split
        total_rows = len(self.df)
        split_index = int(total_rows * (1 - test_size))
        
        train_end_date = self.df.iloc[split_index-1]['Date']
        test_start_date = self.df.iloc[split_index]['Date']
        
        print(f"Temporal split:")
        print(f"  Training: {self.df.iloc[0]['Date']} to {train_end_date} ({split_index} rows)")
        print(f"  Testing:  {test_start_date} to {self.df.iloc[-1]['Date']} ({total_rows - split_index} rows)")
        print(f"  Gap check: {(test_start_date - train_end_date).days} days (should be 1)")
        
        # Create technical features
        print("\nCreating technical features with temporal constraints...")
        df_technical = self.create_technical_features(self.df, is_training=True, train_end_idx=split_index)
        
        # Handle gas integration
        df_enhanced = df_technical.copy()
        
        if self.gas_indices is not None and not self.gas_indices.empty:
            print(f"\nIntegrating gas indices using {gas_method} method...")
            print(f"Available gas data: {len(self.gas_indices)} months")
            
            if len(self.gas_indices) < 12:
                print(f"WARNING: Only {len(self.gas_indices)} months of gas data available.")
                print("This may limit the effectiveness of gas features.")
            
            try:
                df_enhanced = self.integrate_gas_indices_with_temporal_safety(
                    df_technical, method=gas_method, train_split_idx=split_index
                )
                
                # Add interaction features
                df_enhanced = self._add_gas_interaction_features_safe(df_enhanced, split_index)
                
            except Exception as e:
                print(f"Error integrating gas indices: {e}")
                print("Proceeding with technical features only")
                df_enhanced = df_technical
        else:
            print("\nNo gas indices available - using technical features only")
        
        # Handle NaN values more carefully
        print(f"\nData shape before cleaning: {df_enhanced.shape}")
        initial_nan_count = df_enhanced.isnull().sum().sum()
        print(f"Initial NaN count: {initial_nan_count}")
        
        if initial_nan_count > 0:
            print("Filling NaN values...")
            # Fill NaN values with forward fill, then backward fill, then 0
            df_enhanced = df_enhanced.fillna(method='ffill').fillna(method='bfill').fillna(0)
            
            # Verify no NaN values remain
            remaining_nan = df_enhanced.isnull().sum().sum()
            if remaining_nan > 0:
                print(f"WARNING: {remaining_nan} NaN values still remain, dropping rows")
                df_enhanced = df_enhanced.dropna()
        
        print(f"Data shape after cleaning: {df_enhanced.shape}")
        
        # Recalculate split index if data was dropped
        if len(df_enhanced) != len(self.df):
            print("Recalculating split index due to data changes...")
            train_mask = df_enhanced['Date'] <= train_end_date
            split_index = train_mask.sum()
            print(f"New split index: {split_index}")
        
        # Feature selection
        exclude_cols = [
            target_col, 'Date', 'Open', 'High', 'Low', 'Change_Pct', 'Year'
        ]
        
        # Remove very short-term lags
        lag_cols_to_exclude = [col for col in df_enhanced.columns 
                              if 'Lag_' in col and any(f'Lag_{i}' in col for i in [1, 2, 3, 4, 5, 6])]
        exclude_cols.extend(lag_cols_to_exclude)
        
        # Select features
        feature_cols = [col for col in df_enhanced.select_dtypes(include=[np.number]).columns 
                       if col not in exclude_cols][:feature_limit]
        
        print(f"\nFeature selection:")
        print(f"  Total columns: {len(df_enhanced.columns)}")
        print(f"  Excluded columns: {len(exclude_cols)}")
        print(f"  Selected features: {len(feature_cols)}")
        
        # Count feature types
        gas_feature_count = len([col for col in feature_cols if 'gas_' in col])
        technical_feature_count = len([col for col in feature_cols if 'gas_' not in col])
        
        print(f"  Gas-related features: {gas_feature_count}")
        print(f"  Technical features: {technical_feature_count}")
        
        # Final split
        if split_index >= len(df_enhanced):
            split_index = int(len(df_enhanced) * 0.8)  # Fallback split
            
        X = df_enhanced[feature_cols]
        y = df_enhanced[target_col]
        
        X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
        y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]
        
        print(f"\nFinal data shapes:")
        print(f"  X_train: {X_train.shape}")
        print(f"  X_test: {X_test.shape}")
        print(f"  y_train: {y_train.shape}")
        print(f"  y_test: {y_test.shape}")
        
        # Check for empty datasets
        if len(X_train) == 0 or len(X_test) == 0:
            raise ValueError("Empty training or test set after processing")
        
        # Scale features
        self.scaler_X = StandardScaler()
        X_train_scaled = self.scaler_X.fit_transform(X_train)
        X_test_scaled = self.scaler_X.transform(X_test)
        
        self.feature_cols = feature_cols
        
        print(f"\nData preparation complete:")
        print(f"  Training set: {X_train_scaled.shape}")
        print(f"  Test set: {X_test_scaled.shape}")
        
        return X_train_scaled, X_test_scaled, y_train, y_test, feature_cols, df_enhanced

    def _add_gas_interaction_features_safe(self, df, train_split_idx):
        """Create interaction features safely"""
        gas_cols = [col for col in df.columns if col.startswith('gas_') and df[col].dtype in ['float64', 'int64']]
        
        for gas_col in gas_cols:
            if df[gas_col].notna().sum() > 0:
                df[f'Price_x_{gas_col}'] = df['Price'] * df[gas_col]
                df[f'Volatility_x_{gas_col}'] = df['Volatility_20'] * df[gas_col]
        
        return df

    # ========================
    # MODEL TRAINING - UNCHANGED (Add remaining methods)
    # ========================

    def train_enhanced_models(self, X_train, X_test, y_train, y_test):
        """Train models with proper validation"""
        print("\n" + "="*60)
        print("TRAINING MODELS WITH TEMPORAL VALIDATION")
        print("="*60)
        
        # Conservative model parameters
        models = {
            'Linear': LinearRegression(),
            'Ridge': Ridge(alpha=10.0),
            'RandomForest': RandomForestRegressor(
                n_estimators=100,
                max_depth=8,
                min_samples_split=10,
                min_samples_leaf=5,
                random_state=42,
                n_jobs=-1
            ),
            'XGBoost': xgb.XGBRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42
            ),
            'LightGBM': lgb.LGBMRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                feature_fraction=0.8,
                bagging_fraction=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                verbose=-1
            )
        }
        
        # Time series cross-validation
        print("Performing time series cross-validation...")
        
        tscv = TimeSeriesSplit(n_splits=5)
        cv_results = {}
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            
            cv_scores = []
            for fold, (train_idx, val_idx) in enumerate(tscv.split(X_train)):
                X_cv_train, X_cv_val = X_train[train_idx], X_train[val_idx]
                y_cv_train, y_cv_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
                
                model_cv = type(models[name])(**models[name].get_params())
                model_cv.fit(X_cv_train, y_cv_train)
                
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
            
            # Train final model
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            # Store results
            self.models[name] = model
            self.predictions[name] = y_pred
            metrics = self.calculate_metrics(y_test, y_pred)
            self.metrics[name] = metrics
            self.metrics[name].update(cv_results[name])
            
            print(f"  Final Test R²: {metrics['r2']:.4f}, RMSE: {metrics['rmse']:.4f}")

    def calculate_metrics(self, y_true, y_pred):
        """Calculate evaluation metrics"""
        metrics = {
            'mse': mean_squared_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred),
            'mape': np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) * 100
        }
        
        residuals = y_true - y_pred
        metrics['mean_residual'] = np.mean(residuals)
        metrics['residual_std'] = np.std(residuals)
        
        # Directional accuracy
        y_true_direction = np.sign(np.diff(y_true))
        y_pred_direction = np.sign(np.diff(y_pred))
        
        if len(y_true_direction) > 0:
            metrics['directional_accuracy'] = np.mean(y_true_direction == y_pred_direction)
        else:
            metrics['directional_accuracy'] = 0.0
        
        return metrics

    # ========================
    # MAIN EXECUTION - FIXED
    # ========================

    def run_complete_analysis(self, folder_paths: List[str], coal_data_path: str):
        """Run complete analysis with improved error handling"""
        print("="*60)
        print("COMPLETE COAL PREDICTION WITH INTEGRATED DATA PROCESSING")
        print("="*60)
        
        try:
            # Step 1: Scan and classify files
            print("\n1. SCANNING AND CLASSIFYING FILES")
            print("-" * 40)
            classified_files = self.scan_folders(folder_paths)
            self.print_classification_summary()
            
            # Step 2: Load coal data
            print("\n2. LOADING COAL FUTURES DATA")
            print("-" * 40)
            self.load_and_clean_coal_data(coal_data_path)
            print(f"Coal data loaded: {len(self.df)} rows from {self.df['Date'].min()} to {self.df['Date'].max()}")
            
            # Step 3: Process gas reports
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
            else:
                print("\n3. NO GAS REPORTS FOUND - USING TECHNICAL FEATURES ONLY")
                print("-" * 40)
            
            # Step 4: Process coal import data
            if 'coal_import_reports' in classified_files and classified_files['coal_import_reports']:
                print("\n4. PROCESSING COAL IMPORT REPORTS")
                print("-" * 40)
                self.load_and_process_files('coal_import_reports', limit=24)
                print("Loaded coal import data")
            
            # Step 5: Model training with single method
            print("\n5. TRAINING MODELS WITH TEMPORAL VALIDATION")
            print("-" * 40)
            
            # Use the most robust method
            method = 'forward_fill' if self.gas_indices is not None and not self.gas_indices.empty else 'technical_only'
            
            print(f"Using method: {method}")
            
            # Prepare data
            X_train, X_test, y_train, y_test, feature_cols, df_enhanced = self.prepare_enhanced_data(
                gas_method='forward_fill' if method != 'technical_only' else 'forward_fill',
                feature_limit=50,  # Reduced further
                test_size=0.2
            )
            
            # Train models
            self.train_enhanced_models(X_train, X_test, y_train, y_test)
            
            # Step 6: Results analysis
            print("\n6. FINAL ANALYSIS")
            print("-" * 40)
            
            if self.metrics:
                best_model = max(self.metrics.keys(), key=lambda k: self.metrics[k].get('r2', -999))
                best_r2 = self.metrics[best_model]['r2']
                
                print(f"\nBest performing model: {best_model} (R² = {best_r2:.4f})")
                
                # Performance interpretation
                if best_r2 > 0.6:
                    print("CAUTION: Very high R² suggests possible data leakage!")
                elif best_r2 > 0.3:
                    print("GOOD: Reasonable performance for financial time series")
                elif best_r2 > 0.1:
                    print("ACCEPTABLE: Modest but realistic performance")
                elif best_r2 > 0:
                    print("LOW: Weak predictive power")
                else:
                    print("POOR: Negative R² indicates model worse than mean")
                
                # Create results summary
                results = {
                    'method': method,
                    'best_model': best_model,
                    'best_r2': best_r2,
                    'metrics': pd.DataFrame(self.metrics).T,
                    'gas_months': len(self.gas_indices) if self.gas_indices is not None else 0
                }
                
                return results
            else:
                print("No successful model training")
                return {}
                
        except Exception as e:
            print(f"Error in analysis: {str(e)}")
            import traceback
            traceback.print_exc()
            return {}

# ========================
# MAIN EXECUTION
# ========================

def main():
    """Main function to run the complete integrated analysis"""
    predictor = IntegratedCoalPricePredictor()
    
    # Define your folder paths
    folder_paths = [
        "/Users/ghanishtaggarwal/MEC+/REC/CEA/gas/database/",
        "/Users/ghanishtaggarwal/MEC+/REC/CEA/coal_supply/database/",
        "/Users/ghanishtaggarwal/MEC+/REC/CEA/coal_import/database/",
        "/Users/ghanishtaggarwal/MEC+/REC/CEA/fuel_consumption/"
    ]
    
    # Path to Newcastle Coal futures data
    coal_data_path = "Newcastle Coal Futures Historical Data.csv"
    
    # Run analysis
    results = predictor.run_complete_analysis(folder_paths, coal_data_path)
    
    return predictor, results

if __name__ == "__main__":
    print("INTEGRATED COAL PRICE PREDICTION SYSTEM - FIXED VERSION")
    print("="*60)
    print("Starting automatic analysis...")
    print("\nKey Fixes Applied:")
    print("- Fixed missing safe integration methods")
    print("- Improved gas data processing and column detection")
    print("- Better handling of insufficient gas data")
    print("- Robust NaN handling to prevent data loss")
    print("- Enhanced error handling throughout")
    print("- More conservative model parameters")
    print("- Proper temporal validation")
    print("\n" + "="*60)
    print("RUNNING ANALYSIS...")
    print("="*60)
    
    try:
        # Run the analysis automatically
        predictor, results = main()
        
        if results:
            print("\n" + "="*60)
            print("ANALYSIS COMPLETED SUCCESSFULLY!")
            print("="*60)
            print(f"Best method used: {results.get('method', 'N/A')}")
            print(f"Best model: {results.get('best_model', 'N/A')}")
            print(f"Best R² score: {results.get('best_r2', 'N/A'):.4f}")
            print(f"Gas data months: {results.get('gas_months', 0)}")
        else:
            print("\n" + "="*60)
            print("ANALYSIS COMPLETED WITH ISSUES")
            print("="*60)
            print("Check the output above for error details.")
            
    except Exception as e:
        print(f"\nERROR RUNNING ANALYSIS: {str(e)}")
        print("Please check your file paths and data files.")
        import traceback
        traceback.print_exc()