"""
File Structure Inspector & Fixer
================================
Diagnoses and fixes file structure issues for coal data files
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

class FileStructureInspector:
    def __init__(self, folder_path):
        self.folder_path = Path(folder_path)
        
    def inspect_single_file(self, file_path, max_rows=20):
        """Inspect a single file structure in detail"""
        print(f"\n{'='*60}")
        print(f"INSPECTING: {file_path.name}")
        print(f"{'='*60}")
        
        try:
            # Try to get Excel file info
            excel_file = pd.ExcelFile(file_path)
            print(f"📁 Sheet names: {excel_file.sheet_names}")
            
            # Try each sheet
            for sheet_name in excel_file.sheet_names:
                print(f"\n--- SHEET: {sheet_name} ---")
                try:
                    df = pd.read_excel(file_path, sheet_name=sheet_name, header=None)
                    print(f"Shape: {df.shape} (rows × columns)")
                    
                    print(f"\nFirst {max_rows} rows:")
                    for i in range(min(max_rows, len(df))):
                        row_preview = []
                        for j, cell in enumerate(df.iloc[i]):
                            if j >= 15:  # Limit to first 15 columns for readability
                                row_preview.append("...")
                                break
                            if pd.isna(cell):
                                row_preview.append("NULL")
                            else:
                                cell_str = str(cell)[:20]  # Limit cell content length
                                if len(str(cell)) > 20:
                                    cell_str += "..."
                                row_preview.append(cell_str)
                        print(f"Row {i:2d}: {row_preview}")
                    
                    # Look for potential header rows
                    print(f"\n🔍 Looking for header indicators...")
                    for i in range(min(15, len(df))):
                        row_text = ' '.join([str(cell) for cell in df.iloc[i].fillna('')]).upper()
                        if any(term in row_text for term in ['NAME', 'TPS', 'CAPACITY', 'RECEIPT', 'S.NO', 'POWER']):
                            print(f"  → Potential header at row {i}: {row_text[:100]}...")
                    
                    # Check for data patterns
                    print(f"\n📊 Data patterns:")
                    numeric_cols = 0
                    text_cols = 0
                    for col in df.columns:
                        numeric_count = pd.to_numeric(df[col], errors='coerce').notna().sum()
                        if numeric_count > len(df) * 0.5:  # More than 50% numeric
                            numeric_cols += 1
                        else:
                            text_cols += 1
                    print(f"  → Estimated numeric columns: {numeric_cols}")
                    print(f"  → Estimated text columns: {text_cols}")
                    
                except Exception as e:
                    print(f"❌ Error reading sheet {sheet_name}: {e}")
            
            return True
            
        except Exception as e:
            print(f"❌ Error inspecting file: {e}")
            return False
    
    def inspect_all_files(self, file_pattern="*.xls*", max_files=5):
        """Inspect multiple files to understand patterns"""
        print(f"🔍 INSPECTING FILES IN: {self.folder_path}")
        print(f"Pattern: {file_pattern}")
        print("="*80)
        
        if not self.folder_path.exists():
            print(f"❌ Folder not found: {self.folder_path}")
            return
        
        files = list(self.folder_path.glob(file_pattern))
        if not files:
            print(f"❌ No files found matching pattern: {file_pattern}")
            return
        
        print(f"📁 Found {len(files)} files")
        
        # Inspect first few files
        for i, file_path in enumerate(files[:max_files]):
            success = self.inspect_single_file(file_path, max_rows=15)
            if not success:
                print(f"Skipping remaining files due to errors...")
                break
        
        if len(files) > max_files:
            print(f"\n... and {len(files) - max_files} more files")
    
    def compare_file_structures(self, file_pattern="*.xls*"):
        """Compare structures across multiple files"""
        print(f"📊 COMPARING FILE STRUCTURES")
        print("="*50)
        
        files = list(self.folder_path.glob(file_pattern))
        if len(files) < 2:
            print("Need at least 2 files to compare")
            return
        
        structures = []
        
        for file_path in files[:10]:  # Compare first 10 files
            try:
                excel_file = pd.ExcelFile(file_path)
                for sheet_name in excel_file.sheet_names:
                    df = pd.read_excel(file_path, sheet_name=sheet_name, header=None)
                    structures.append({
                        'file': file_path.name,
                        'sheet': sheet_name,
                        'shape': df.shape,
                        'columns': df.shape[1],
                        'rows': df.shape[0]
                    })
            except Exception as e:
                print(f"Error reading {file_path.name}: {e}")
        
        if structures:
            df_structures = pd.DataFrame(structures)
            print("\nFile Structure Summary:")
            print(df_structures)
            
            print(f"\nColumn count distribution:")
            col_counts = df_structures['columns'].value_counts().sort_index()
            for cols, count in col_counts.items():
                print(f"  {cols} columns: {count} files")
            
            print(f"\nRow count statistics:")
            print(f"  Min rows: {df_structures['rows'].min()}")
            print(f"  Max rows: {df_structures['rows'].max()}")
            print(f"  Avg rows: {df_structures['rows'].mean():.1f}")
    
    def suggest_fixes(self):
        """Suggest fixes based on inspection results"""
        print(f"\n🔧 SUGGESTED FIXES")
        print("="*30)
        print("Based on the inspection, here are potential solutions:")
        print()
        print("1. **Column Mismatch Issue**:")
        print("   - The ETL expects a certain number of columns but files have different counts")
        print("   - Solution: Make column assignment dynamic based on actual file structure")
        print()
        print("2. **Header Detection**:")
        print("   - Files may have different header row positions")
        print("   - Solution: Improve header detection logic")
        print()
        print("3. **Sheet Name Variations**:")
        print("   - Files may use different sheet names")
        print("   - Solution: Try multiple sheet names or use index-based selection")
        print()
        print("4. **Data Format Differences**:")
        print("   - Files may have different data layouts")
        print("   - Solution: Create adaptive parsing logic")

def main():
    """Main inspection function"""
    print("🔍 Coal Data File Structure Inspector")
    print("="*50)
    
    # Get folder to inspect
    folder_path = input("Enter folder path to inspect (or press Enter for 'database'): ").strip()
    if not folder_path:
        folder_path = "database"
    
    # Create inspector
    inspector = FileStructureInspector(folder_path)
    
    # Menu
    while True:
        print(f"\n{'='*60}")
        print("FILE INSPECTION MENU")
        print("="*60)
        print("1. Inspect all import files (monthImportCoal*.xls*)")
        print("2. Inspect all domestic files (monthCoal*.xls*)")
        print("3. Inspect a specific file")
        print("4. Compare file structures")
        print("5. Show suggested fixes")
        print("6. Exit")
        
        choice = input("\nEnter your choice (1-6): ").strip()
        
        if choice == "1":
            inspector.inspect_all_files("monthImportCoal*.xls*")
        elif choice == "2":
            inspector.inspect_all_files("monthCoal*.xls*")
        elif choice == "3":
            filename = input("Enter filename: ").strip()
            file_path = Path(folder_path) / filename
            if file_path.exists():
                inspector.inspect_single_file(file_path)
            else:
                print(f"File not found: {file_path}")
        elif choice == "4":
            pattern = input("Enter file pattern (or press Enter for '*.xls*'): ").strip()
            if not pattern:
                pattern = "*.xls*"
            inspector.compare_file_structures(pattern)
        elif choice == "5":
            inspector.suggest_fixes()
        elif choice == "6":
            print("Goodbye!")
            break
        else:
            print("Invalid choice. Please try again.")

if __name__ == "__main__":
    main()