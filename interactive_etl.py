"""
Interactive Setup ETL System
============================
User defines column mappings once, system remembers forever
"""

import pandas as pd
import json
from pathlib import Path
import re
from datetime import datetime

class InteractiveCoalETL:
    def __init__(self, mapping_file='column_mappings.json'):
        self.mapping_file = mapping_file
        self.mappings = self.load_or_create_mappings()
    
    def load_or_create_mappings(self):
        """Load existing mappings or create new ones interactively"""
        if Path(self.mapping_file).exists():
            with open(self.mapping_file, 'r') as f:
                return json.load(f)
        else:
            return self.interactive_setup()
    
    def interactive_setup(self):
        """Interactive setup to define column mappings"""
        print("INTERACTIVE ETL SETUP")
        print("=" * 30)
        print("Let's analyze one sample file to understand the structure")
        
        # Find first Excel file
        database_folder = Path("database")
        excel_files = list(database_folder.glob("*.xls*")) if database_folder.exists() else []
        
        if not excel_files:
            print("No Excel files found. Please add files to 'database' folder first.")
            return {}
        
        sample_file = excel_files[0]
        print(f"Analyzing: {sample_file.name}")
        
        # Read and display structure
        df = pd.read_excel(sample_file, header=None)
        
        # Find GRAND TOTAL row
        grand_total_row = None
        grand_total_idx = None
        
        for idx, row in df.iterrows():
            if pd.notna(row.iloc[0]) and 'GRAND TOTAL' in str(row.iloc[0]).upper():
                grand_total_row = row
                grand_total_idx = idx
                break
        
        if grand_total_row is None:
            print("Could not find GRAND TOTAL row")
            return {}
        
        print(f"\nFound GRAND TOTAL at row {grand_total_idx}")
        print("Available columns with data:")
        
        # Show all columns with data
        columns_with_data = []
        for col_idx in range(len(grand_total_row)):
            value = grand_total_row.iloc[col_idx]
            if pd.notna(value):
                columns_with_data.append((col_idx, value))
                print(f"  Column {col_idx}: {value} (type: {type(value).__name__})")
        
        # Show a few rows above GRAND TOTAL for context
        print(f"\nContext (rows {max(0, grand_total_idx-3)} to {grand_total_idx-1}):")
        for i in range(max(0, grand_total_idx-3), grand_total_idx):
            row_preview = []
            for j in range(min(len(df.columns), 6)):
                val = df.iloc[i, j]
                if pd.isna(val):
                    row_preview.append("--")
                else:
                    row_preview.append(str(val)[:15])
            print(f"  Row {i}: {' | '.join(row_preview)}")
        
        # Interactive column selection
        print(f"\nPLEASE IDENTIFY COLUMNS:")
        mappings = {}
        
        # Import receipts column
        while True:
            try:
                import_col = input(f"Enter column number for IMPORT RECEIPTS (monthly varying data): ")
                import_col = int(import_col)
                if import_col in [col for col, _ in columns_with_data]:
                    mappings['import_receipts'] = {
                        'column': import_col,
                        'description': 'Monthly coal import receipts',
                        'sample_value': grand_total_row.iloc[import_col]
                    }
                    print(f"Set import receipts = Column {import_col} (sample: {grand_total_row.iloc[import_col]})")
                    break
                else:
                    print("Invalid column number")
            except ValueError:
                print("Please enter a valid number")
        
        # Optional: Capacity column
        capacity_col = input(f"Enter column number for CAPACITY (or press Enter to skip): ")
        if capacity_col.strip():
            try:
                capacity_col = int(capacity_col)
                mappings['capacity'] = {
                    'column': capacity_col,
                    'description': 'Installed capacity',
                    'sample_value': grand_total_row.iloc[capacity_col]
                }
                print(f"Set capacity = Column {capacity_col} (sample: {grand_total_row.iloc[capacity_col]})")
            except ValueError:
                print("Invalid number, skipping capacity")
        
        # Save mappings
        with open(self.mapping_file, 'w') as f:
            json.dump(mappings, f, indent=2)
        
        print(f"\nMappings saved to {self.mapping_file}")
        print("You can edit this file later or delete it to run setup again")
        
        return mappings
    
    def extract_month_year(self, filename):
        """Extract month/year from filename"""
        filename_lower = filename.lower()
        pattern = r'(\d{4})-(\w{3,9})'
        match = re.search(pattern, filename_lower)
        
        if match:
            year, month_name = match.groups()
            year = int(year)
            month_name = month_name.lower()
            
            month_map = {
                'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'may': 5, 'jun': 6,
                'jul': 7, 'aug': 8, 'sep': 9, 'oct': 10, 'nov': 11, 'dec': 12
            }
            
            month = month_map.get(month_name)
            if month:
                return datetime(year, month, 1)
        
        return None
    
    def process_all_files(self):
        """Process all files using saved mappings"""
        if not self.mappings:
            print("No mappings defined. Run interactive setup first.")
            return pd.DataFrame()
        
        folder = Path("database")
        if not folder.exists():
            print("Database folder not found")
            return pd.DataFrame()
        
        excel_files = list(folder.glob("*.xls*"))
        all_data = []
        
        print(f"Processing {len(excel_files)} files using saved mappings...")
        
        for file_path in excel_files:
            try:
                df = pd.read_excel(file_path, header=None)
                date = self.extract_month_year(file_path.name)
                
                if not date:
                    continue
                
                # Find GRAND TOTAL row
                for idx, row in df.iterrows():
                    if pd.notna(row.iloc[0]) and 'GRAND TOTAL' in str(row.iloc[0]).upper():
                        data_record = {
                            'date': date,
                            'file': file_path.name
                        }
                        
                        # Extract data using saved mappings
                        for field_name, mapping in self.mappings.items():
                            col_idx = mapping['column']
                            if col_idx < len(row) and pd.notna(row.iloc[col_idx]):
                                data_record[field_name] = row.iloc[col_idx]
                            else:
                                data_record[field_name] = None
                        
                        all_data.append(data_record)
                        print(f"  {file_path.name}: {date.strftime('%b %Y')} = {data_record.get('import_receipts', 'N/A')}")
                        break
                
            except Exception as e:
                print(f"Error processing {file_path.name}: {e}")
        
        return pd.DataFrame(all_data).sort_values('date') if all_data else pd.DataFrame()
    
    def show_current_mappings(self):
        """Display current column mappings"""
        if not self.mappings:
            print("No mappings defined")
            return
        
        print("CURRENT COLUMN MAPPINGS:")
        print("=" * 30)
        for field, mapping in self.mappings.items():
            print(f"{field}:")
            print(f"  Column: {mapping['column']}")
            print(f"  Description: {mapping['description']}")
            print(f"  Sample value: {mapping['sample_value']}")
            print()

def main():
    print("ROBUST COAL IMPORT ETL")
    print("=" * 30)
    
    etl = InteractiveCoalETL()
    
    # Show current mappings
    etl.show_current_mappings()
    
    # Option to reconfigure
    if etl.mappings:
        reconfigure = input("Reconfigure mappings? (y/n): ").lower().strip()
        if reconfigure == 'y':
            if Path(etl.mapping_file).exists():
                Path(etl.mapping_file).unlink()
            etl.mappings = etl.interactive_setup()
    
    # Process files
    df = etl.process_all_files()
    
    if not df.empty:
        print(f"\nSUCCESS: Extracted {len(df)} records")
        print("\nSample data:")
        for _, row in df.head().iterrows():
            print(f"  {row['date'].strftime('%b %Y')}: {row.get('import_receipts', 'N/A')} tonnes")
        
        # Simple visualization
        import matplotlib.pyplot as plt
        plt.figure(figsize=(12, 6))
        plt.plot(df['date'], df['import_receipts'], 'o-', linewidth=2, markersize=6)
        plt.title('Coal Import Receipts - Robust ETL')
        plt.ylabel('Import Receipts (Tonnes)')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('robust_coal_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    else:
        print("No data extracted")

if __name__ == "__main__":
    main()