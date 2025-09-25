IMPORT_FOLDER = "/Users/ghanishtaggarwal/MEC+/REC/CEA/coal_import/database/"
DOMESTIC_FOLDER = "/Users/ghanishtaggarwal/MEC+/REC/CEA/coal_supply/database/"
"""
Complete Fixed Coal ETL - Separate Folders Structure
===================================================
Handles separate import and domestic folders with proper 25-column structure
"""

import pandas as pd
import numpy as np
from pathlib import Path
import re
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class CompleteCoalDataETL:
    def __init__(self, import_folder="folder1", domestic_folder="folder2"):
        self.import_folder = Path(import_folder)
        self.domestic_folder = Path(domestic_folder)
        self.month_map = {
            'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'may': 5, 'jun': 6,
            'jul': 7, 'aug': 8, 'sep': 9, 'oct': 10, 'nov': 11, 'dec': 12,
            'january': 1, 'february': 2, 'march': 3, 'april': 4,
            'may': 5, 'june': 6, 'july': 7, 'august': 8,
            'september': 9, 'october': 10, 'november': 11, 'december': 12
        }
    
    def extract_date_from_filename(self, filename):
        """Extract date from filename using various patterns"""
        filename_lower = filename.lower()
        
        # Enhanced patterns for different filename formats
        patterns = [
            r'(\d{4})-(\w{3,9})',    # 2024-May
            r'(\d{4})(\w{3,9})',     # 2024May
            r'(\w{3,9})-(\d{4})',    # May-2024
            r'(\w{3,9})(\d{4})',     # May2024
            r'(\d{4})_(\w{3,9})',    # 2024_May
            r'(\w{3,9})_(\d{4})',    # May_2024
            r'(\d{1,2})(\d{4})(\w{3,9})',  # 12024May
        ]
        
        for pattern in patterns:
            match = re.search(pattern, filename_lower)
            if match:
                groups = match.groups()
                
                if len(groups) == 2:
                    part1, part2 = groups
                    
                    # Determine which part is year and which is month
                    if part1.isdigit() and len(part1) == 4:
                        year, month_name = int(part1), part2
                    elif part2.isdigit() and len(part2) == 4:
                        month_name, year = part1, int(part2)
                    else:
                        continue
                        
                elif len(groups) == 3:  # Pattern like 12024May
                    _, year_part, month_name = groups
                    year = int(year_part)
                    
                # Convert month name to number
                month_name_clean = month_name.lower().strip()
                month = self.month_map.get(month_name_clean, 1)
                
                return datetime(year, month, 1)
        
        print(f"Warning: Could not extract date from filename: {filename}")
        return None
    
    def read_import_file(self, file_path, date):
        """Read import coal data from a single file"""
        try:
            df = pd.read_excel(file_path, sheet_name='monthlyCoalImport', header=None)
            
            # Find the header row
            header_row = None
            for i, row in df.iterrows():
                if 'S.No' in str(row.iloc[0]) or 'S. No' in str(row.iloc[0]):
                    header_row = i
                    break
            
            if header_row is None:
                print(f"Warning: No header found in {file_path}")
                return pd.DataFrame()
            
            # Extract data
            data_df = df.iloc[header_row+2:].copy()
            
            # Standardize column names based on typical import file structure
            if len(data_df.columns) >= 9:
                data_df.columns = ['SNo', 'PowerUtility', 'Capacity_MW', 'Current_Month_Import', 
                                 'Cumulative_Import', 'Previous_Year_Month', 'Previous_Year_Cumulative',
                                 'Growth_Monthly', 'Growth_Cumulative'] + [f'Extra_Col_{i}' for i in range(9, len(data_df.columns))]
            else:
                print(f"Warning: Unexpected column structure in {file_path}")
                return pd.DataFrame()
            
            # Clean data
            data_df = data_df.dropna(subset=['PowerUtility'])
            data_df = data_df[~data_df['PowerUtility'].astype(str).str.contains('Total|GRAND|total|grand', na=False, case=False)]
            
            # Convert numeric columns
            numeric_cols = ['Capacity_MW', 'Current_Month_Import', 'Cumulative_Import', 
                           'Previous_Year_Month', 'Previous_Year_Cumulative']
            for col in numeric_cols:
                if col in data_df.columns:
                    data_df[col] = pd.to_numeric(data_df[col], errors='coerce').fillna(0)
            
            # Clean growth rate columns
            for col in ['Growth_Monthly', 'Growth_Cumulative']:
                if col in data_df.columns:
                    data_df[col] = data_df[col].astype(str).str.replace('%', '').str.replace('NA', '0')
                    data_df[col] = pd.to_numeric(data_df[col], errors='coerce').fillna(0)
            
            # Add metadata
            data_df['Date'] = date
            data_df['Data_Source'] = 'Import'
            data_df['File_Path'] = str(file_path)
            
            return data_df
            
        except Exception as e:
            print(f"Error reading import file {file_path}: {e}")
            return pd.DataFrame()
    
    def read_domestic_file(self, file_path, date):
        """Read domestic coal data with FIXED 25-column structure handling"""
        try:
            df = pd.read_excel(file_path, sheet_name='coal_report_monthly', header=None)
            
            # Ensure we have the expected 25 columns
            if df.shape[1] != 25:
                print(f"Warning: Expected 25 columns but found {df.shape[1]} in {file_path.name}")
                # Pad with NaN columns if needed
                while df.shape[1] < 25:
                    df[f'Col_{df.shape[1]}'] = np.nan
                # Truncate if more than 25
                if df.shape[1] > 25:
                    df = df.iloc[:, :25]
            
            # Based on inspection, data starts around row 8
            # Skip header rows and regional dividers
            data_rows = []
            
            for i in range(8, len(df)):  # Start from row 8
                row = df.iloc[i]
                
                # Get the first cell value
                first_cell = str(row.iloc[0]).strip()
                
                # Skip regional headers, summary rows, and empty rows
                if first_cell in ['Northern', 'Western', 'Southern', 'Eastern', 'North Eastern', 'NULL', '', 'nan'] or \
                   'Total' in first_cell or 'GRAND' in first_cell or pd.isna(row.iloc[0]):
                    continue
                
                # Check if this looks like a plant row
                # Must have plant name and valid capacity
                if len(first_cell) > 3 and not pd.isna(row.iloc[2]):
                    try:
                        capacity = float(row.iloc[2])
                        if capacity > 0:  # Valid capacity indicates a real plant
                            data_rows.append(row.tolist())
                    except (ValueError, TypeError):
                        continue
            
            if not data_rows:
                print(f"No valid data rows found in {file_path.name}")
                return pd.DataFrame()
            
            # Create DataFrame from valid data rows
            data_df = pd.DataFrame(data_rows)
            
            # Ensure exactly 25 columns
            while data_df.shape[1] < 25:
                data_df[data_df.shape[1]] = np.nan
            if data_df.shape[1] > 25:
                data_df = data_df.iloc[:, :25]
            
            # Create proper column mapping for 25 columns based on file inspection
            column_names = [
                'PowerUtility',          # 0
                'Region_Info',           # 1  
                'Capacity_MW',           # 2
                'Col_3',                 # 3
                'Col_4',                 # 4
                'CIL_Receipt',           # 5
                'Col_6',                 # 6
                'SCCL_Receipt',          # 7
                'Captive_Receipt',       # 8
                'Col_9',                 # 9
                'Col_10',                # 10
                'E_Auction',             # 11
                'Col_12',                # 12
                'Import_Receipt',        # 13
                'Col_14',                # 14
                'Total_Receipt',         # 15
                'Total_Consumption',     # 16
                'Closing_Stock',         # 17
                'Col_18',                # 18
                'Col_19',                # 19
                'Col_20',                # 20
                'Col_21',                # 21
                'Col_22',                # 22
                'Col_23',                # 23
                'Col_24'                 # 24
            ]
            
            # Assign column names
            data_df.columns = column_names
            
            # Convert numeric columns
            numeric_cols = ['Capacity_MW', 'CIL_Receipt', 'SCCL_Receipt', 'Captive_Receipt', 
                           'E_Auction', 'Import_Receipt', 'Total_Receipt', 'Total_Consumption', 'Closing_Stock']
            
            for col in numeric_cols:
                if col in data_df.columns:
                    data_df[col] = pd.to_numeric(data_df[col], errors='coerce').fillna(0)
            
            # Calculate total domestic receipt (CIL + SCCL + Captive)
            data_df['Total_Domestic'] = (data_df.get('CIL_Receipt', 0) + 
                                        data_df.get('SCCL_Receipt', 0) + 
                                        data_df.get('Captive_Receipt', 0))
            
            # Add metadata
            data_df['Date'] = date
            data_df['Data_Source'] = 'Domestic'
            data_df['File_Path'] = str(file_path)
            
            print(f"Successfully processed {len(data_df)} domestic records from {file_path.name}")
            return data_df
            
        except Exception as e:
            print(f"Error reading domestic file {file_path}: {e}")
            import traceback
            traceback.print_exc()
            return pd.DataFrame()
    
    def clean_plant_name(self, name):
        """Standardize plant names for matching"""
        if pd.isna(name):
            return name
        
        # Remove common variations and standardize
        cleaned = str(name).upper()
        cleaned = re.sub(r'[^\w\s]', '', cleaned)  # Remove special characters
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()  # Normalize spaces
        
        # Common abbreviations and variations
        replacements = {
            'THERMAL POWER STATION': 'TPS',
            'THERMAL POWER PLANT': 'TPP',
            'SUPER THERMAL POWER STATION': 'STPS',
            'SUPER THERMAL POWER PLANT': 'STPP',
            'LIMITED': 'LTD',
            'PRIVATE LIMITED': 'PVT LTD',
            'CORPORATION': 'CORP',
        }
        
        for old, new in replacements.items():
            cleaned = cleaned.replace(old, new)
        
        return cleaned
    
    def process_all_files(self):
        """Process all files from both folders and create combined dataset"""
        all_data = []
        
        print("Processing Import Files...")
        print("=" * 30)
        
        # Process import files
        import_success_count = 0
        if self.import_folder.exists():
            import_files = list(self.import_folder.glob("*.xls*"))
            print(f"Found {len(import_files)} import files")
            
            for file_path in import_files:
                date = self.extract_date_from_filename(file_path.name)
                if date:
                    print(f"Processing: {file_path.name} -> {date.strftime('%B %Y')}")
                    df = self.read_import_file(file_path, date)
                    if not df.empty:
                        all_data.append(df)
                        import_success_count += 1
                    else:
                        print(f"  Warning: No data extracted from {file_path.name}")
                else:
                    print(f"  Warning: Could not parse date from {file_path.name}")
        else:
            print(f"Import folder {self.import_folder} not found!")
        
        print(f"Successfully processed {import_success_count} import files")
        
        print("\nProcessing Domestic Files...")
        print("=" * 30)
        
        # Process domestic files
        domestic_success_count = 0
        if self.domestic_folder.exists():
            domestic_files = list(self.domestic_folder.glob("*.xls*"))
            print(f"Found {len(domestic_files)} domestic files")
            
            for file_path in domestic_files:
                date = self.extract_date_from_filename(file_path.name)
                if date:
                    print(f"Processing: {file_path.name} -> {date.strftime('%B %Y')}")
                    df = self.read_domestic_file(file_path, date)
                    if not df.empty:
                        all_data.append(df)
                        domestic_success_count += 1
                    else:
                        print(f"  Warning: No data extracted from {file_path.name}")
                else:
                    print(f"  Warning: Could not parse date from {file_path.name}")
        else:
            print(f"Domestic folder {self.domestic_folder} not found!")
        
        print(f"Successfully processed {domestic_success_count} domestic files")
        
        if not all_data:
            print("No data found in either folder!")
            return pd.DataFrame()
        
        # Combine all data
        print(f"\nCombining data from {len(all_data)} files...")
        combined_df = pd.concat(all_data, ignore_index=True)
        
        # Clean plant names for better matching
        combined_df['Clean_Plant_Name'] = combined_df['PowerUtility'].apply(self.clean_plant_name)
        
        # Add derived date columns
        combined_df['Year'] = combined_df['Date'].dt.year
        combined_df['Month'] = combined_df['Date'].dt.month
        combined_df['Quarter'] = 'Q' + ((combined_df['Date'].dt.month - 1) // 3 + 1).astype(str)
        combined_df['Half_Year'] = combined_df['Date'].dt.month.apply(lambda x: 'H1' if x <= 6 else 'H2')
        combined_df['Month_Name'] = combined_df['Date'].dt.strftime('%B')
        combined_df['Year_Month'] = combined_df['Date'].dt.strftime('%Y-%m')
        
        print(f"Combined dataset created with {len(combined_df)} records")
        print(f"Date range: {combined_df['Date'].min().strftime('%B %Y')} to {combined_df['Date'].max().strftime('%B %Y')}")
        print(f"Unique plants: {combined_df['Clean_Plant_Name'].nunique()}")
        
        # Show data source breakdown
        source_counts = combined_df['Data_Source'].value_counts()
        print(f"Data sources: {source_counts.to_dict()}")
        
        return combined_df
    
    def create_monthly_summary(self, df):
        """Create monthly aggregated summary"""
        if df.empty:
            return pd.DataFrame()
        
        # Separate import and domestic data
        import_data = df[df['Data_Source'] == 'Import'].copy()
        domestic_data = df[df['Data_Source'] == 'Domestic'].copy()
        
        # Get all unique dates
        all_dates = sorted(df['Date'].unique())
        monthly_summaries = []
        
        for date in all_dates:
            summary_row = {'Date': date}
            
            # Import data for this date
            import_month = import_data[import_data['Date'] == date]
            if not import_month.empty:
                summary_row['Total_Import'] = import_month['Current_Month_Import'].sum()
                summary_row['Import_Capacity'] = import_month['Capacity_MW'].sum()
                summary_row['Import_Plants'] = len(import_month)
                summary_row['Avg_Import_Growth'] = import_month['Growth_Monthly'].mean()
            else:
                summary_row.update({
                    'Total_Import': 0, 'Import_Capacity': 0, 'Import_Plants': 0, 'Avg_Import_Growth': 0
                })
            
            # Domestic data for this date
            domestic_month = domestic_data[domestic_data['Date'] == date]
            if not domestic_month.empty:
                summary_row['Total_Domestic'] = domestic_month['Total_Domestic'].sum()
                summary_row['CIL_Total'] = domestic_month['CIL_Receipt'].sum()
                summary_row['SCCL_Total'] = domestic_month['SCCL_Receipt'].sum()
                summary_row['Captive_Total'] = domestic_month['Captive_Receipt'].sum()
                summary_row['E_Auction_Total'] = domestic_month['E_Auction'].sum()
                summary_row['Domestic_Capacity'] = domestic_month['Capacity_MW'].sum()
                summary_row['Domestic_Plants'] = len(domestic_month)
            else:
                summary_row.update({
                    'Total_Domestic': 0, 'CIL_Total': 0, 'SCCL_Total': 0, 'Captive_Total': 0,
                    'E_Auction_Total': 0, 'Domestic_Capacity': 0, 'Domestic_Plants': 0
                })
            
            # Combined metrics
            summary_row['Total_Coal'] = summary_row['Total_Import'] + summary_row['Total_Domestic']
            summary_row['Total_Capacity'] = summary_row['Import_Capacity'] + summary_row['Domestic_Capacity']
            summary_row['Total_Plants'] = summary_row['Import_Plants'] + summary_row['Domestic_Plants']
            
            if summary_row['Total_Coal'] > 0:
                summary_row['Import_Share'] = summary_row['Total_Import'] / summary_row['Total_Coal'] * 100
            else:
                summary_row['Import_Share'] = 0
            
            monthly_summaries.append(summary_row)
        
        monthly_df = pd.DataFrame(monthly_summaries)
        
        # Calculate month-over-month changes
        monthly_df = monthly_df.sort_values('Date')
        monthly_df['Import_MoM_Change'] = monthly_df['Total_Import'].pct_change() * 100
        monthly_df['Domestic_MoM_Change'] = monthly_df['Total_Domestic'].pct_change() * 100
        monthly_df['Total_MoM_Change'] = monthly_df['Total_Coal'].pct_change() * 100
        
        # Add date components
        monthly_df['Year'] = monthly_df['Date'].dt.year
        monthly_df['Month'] = monthly_df['Date'].dt.month
        monthly_df['Month_Name'] = monthly_df['Date'].dt.strftime('%B')
        
        return monthly_df
    
    def save_processed_data(self, df, output_file="complete_processed_coal_data.xlsx"):
        """Save processed data to Excel with multiple sheets"""
        if df.empty:
            print("No data to save")
            return
        
        try:
            with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
                # Main dataset
                df.to_excel(writer, sheet_name='All_Data', index=False)
                
                # Monthly summary
                monthly_summary = self.create_monthly_summary(df)
                if not monthly_summary.empty:
                    monthly_summary.to_excel(writer, sheet_name='Monthly_Summary', index=False)
                
                # Import data only
                import_data = df[df['Data_Source'] == 'Import']
                if not import_data.empty:
                    import_data.to_excel(writer, sheet_name='Import_Data', index=False)
                
                # Domestic data only
                domestic_data = df[df['Data_Source'] == 'Domestic']
                if not domestic_data.empty:
                    domestic_data.to_excel(writer, sheet_name='Domestic_Data', index=False)
                
                # Plant summary (shows which plants appear in which datasets)
                plant_summary = df.groupby(['Clean_Plant_Name', 'Data_Source']).agg({
                    'Date': ['min', 'max', 'count'],
                    'Capacity_MW': 'mean'
                }).round(2)
                plant_summary.to_excel(writer, sheet_name='Plant_Summary')
                
                # Data quality report
                quality_report = {
                    'Total_Records': len(df),
                    'Import_Records': len(df[df['Data_Source'] == 'Import']),
                    'Domestic_Records': len(df[df['Data_Source'] == 'Domestic']),
                    'Unique_Plants': df['Clean_Plant_Name'].nunique(),
                    'Date_Range_Start': df['Date'].min(),
                    'Date_Range_End': df['Date'].max(),
                    'Months_Covered': df['Date'].nunique(),
                    'Import_Files_Processed': len(df[df['Data_Source'] == 'Import']['File_Path'].unique()),
                    'Domestic_Files_Processed': len(df[df['Data_Source'] == 'Domestic']['File_Path'].unique())
                }
                
                quality_df = pd.DataFrame.from_dict(quality_report, orient='index', columns=['Value'])
                quality_df.to_excel(writer, sheet_name='Data_Quality_Report')
            
            print(f"Processed data saved to: {output_file}")
            
        except Exception as e:
            print(f"Error saving data: {e}")

def main():
    """Main ETL execution function"""
    print("Complete Coal Data ETL System")
    print("=" * 50)
    print("Processes import and domestic files from separate folders")
    print("=" * 50)
    
    print(f"\nUsing folders:")
    print(f"  Import: {IMPORT_FOLDER}")
    print(f"  Domestic: {DOMESTIC_FOLDER}")
    
    # Initialize ETL system
    etl = CompleteCoalDataETL(import_folder=IMPORT_FOLDER, domestic_folder=DOMESTIC_FOLDER)
    
    # Process all files
    combined_data = etl.process_all_files()
    
    if not combined_data.empty:
        # Save processed data
        etl.save_processed_data(combined_data)
        
        # Print summary statistics
        print("\n🎉 SUCCESS! Data Processing Summary:")
        print("=" * 40)
        print(f"Total records: {len(combined_data):,}")
        print(f"Date range: {combined_data['Date'].min()} to {combined_data['Date'].max()}")
        print(f"Number of months: {combined_data['Date'].nunique()}")
        print(f"Number of unique plants: {combined_data['Clean_Plant_Name'].nunique()}")
        
        # Data source breakdown
        print(f"\nData Source Breakdown:")
        source_counts = combined_data['Data_Source'].value_counts()
        for source, count in source_counts.items():
            print(f"  {source}: {count:,} records")
        
        # Monthly data availability
        print(f"\nMonthly Data Availability:")
        monthly_counts = combined_data.groupby(['Year_Month', 'Data_Source']).size().unstack(fill_value=0)
        print(monthly_counts)
        
        # Sample of combined data
        print(f"\nSample Combined Data:")
        print("Import Data Sample:")
        import_sample = combined_data[combined_data['Data_Source'] == 'Import'][['PowerUtility', 'Date', 'Current_Month_Import']].head(3)
        print(import_sample.to_string(index=False))
        
        print("\nDomestic Data Sample:")
        domestic_sample = combined_data[combined_data['Data_Source'] == 'Domestic'][['PowerUtility', 'Date', 'Total_Domestic']].head(3)
        print(domestic_sample.to_string(index=False))
        
        return combined_data
    else:
        print("❌ No data processed!")
        return pd.DataFrame()

if __name__ == "__main__":
    processed_data = main()