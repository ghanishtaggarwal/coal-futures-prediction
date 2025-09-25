"""
Database Diagnostic Script
=========================
Troubleshoots database folder and file detection issues
"""

import os
import pandas as pd
from pathlib import Path
import re
from datetime import datetime

def check_database_setup():
    """Check database folder and files"""
    print("DATABASE DIAGNOSTIC")
    print("=" * 30)
    
    # Check current directory
    current_dir = Path(".")
    print(f"Current working directory: {current_dir.absolute()}")
    
    # List all files in current directory
    current_files = list(current_dir.glob("*"))
    print(f"\nFiles in current directory:")
    for file in current_files[:10]:  # Show first 10 files
        print(f"  {file.name}")
    if len(current_files) > 10:
        print(f"  ... and {len(current_files) - 10} more files")
    
    # Check database folder
    database_folder = Path("database")
    print(f"\nDatabase folder check:")
    print(f"  Path: {database_folder.absolute()}")
    print(f"  Exists: {database_folder.exists()}")
    
    if database_folder.exists():
        print(f"  Is directory: {database_folder.is_dir()}")
        
        # List all files in database folder
        all_files = list(database_folder.glob("*"))
        print(f"  Total files in database: {len(all_files)}")
        
        if all_files:
            print(f"  Files found:")
            for file in all_files:
                print(f"    {file.name}")
        
        # Check for Excel files specifically
        excel_files = list(database_folder.glob("*.xls*"))
        print(f"  Excel files (.xls/.xlsx): {len(excel_files)}")
        
        if excel_files:
            print(f"  Excel files found:")
            for file in excel_files:
                size_mb = file.stat().st_size / (1024 * 1024)
                print(f"    {file.name} ({size_mb:.2f} MB)")
        else:
            print("    No Excel files found!")
    else:
        print("  Database folder does not exist!")
        print("  Creating database folder...")
        database_folder.mkdir()
        print("  Created! Please add your Excel files to this folder.")

def test_file_reading():
    """Test reading Excel files"""
    print(f"\nFILE READING TEST")
    print("=" * 20)
    
    database_folder = Path("database")
    if not database_folder.exists():
        print("Database folder doesn't exist - skipping file reading test")
        return
    
    excel_files = list(database_folder.glob("*.xls*"))
    if not excel_files:
        print("No Excel files found - skipping file reading test")
        return
    
    print(f"Testing file reading on {len(excel_files)} Excel files:")
    
    for file in excel_files:
        print(f"\nTesting: {file.name}")
        try:
            # Try to read the file
            df = pd.read_excel(file, header=None)
            print(f"  ✅ File read successfully")
            print(f"  📊 Shape: {df.shape[0]} rows x {df.shape[1]} columns")
            
            # Look for GRAND TOTAL
            grand_total_found = False
            for idx, row in df.iterrows():
                if pd.notna(row.iloc[0]) and 'GRAND TOTAL' in str(row.iloc[0]).upper():
                    print(f"  ✅ 'GRAND TOTAL' found at row {idx}")
                    print(f"  📝 Row content: {row.iloc[0]}")
                    
                    # Check for numeric values in this row
                    numeric_values = []
                    for col in range(1, len(row)):
                        if pd.notna(row.iloc[col]) and isinstance(row.iloc[col], (int, float)):
                            numeric_values.append(row.iloc[col])
                    
                    if numeric_values:
                        print(f"  🔢 Numeric values found: {numeric_values}")
                        print(f"  🎯 Would extract: {numeric_values[0]}")
                    else:
                        print(f"  ❌ No numeric values found in GRAND TOTAL row")
                    
                    grand_total_found = True
                    break
            
            if not grand_total_found:
                print(f"  ❌ 'GRAND TOTAL' not found")
                print(f"  🔍 First few rows:")
                for i in range(min(5, len(df))):
                    print(f"    Row {i}: {df.iloc[i, 0]}")
                
                # Look for other potential total rows
                print(f"  🔍 Looking for alternative patterns:")
                for idx, row in df.iterrows():
                    if pd.notna(row.iloc[0]):
                        cell_text = str(row.iloc[0]).upper()
                        if any(word in cell_text for word in ['TOTAL', 'SUM', 'IMPORT']):
                            print(f"    Potential row {idx}: {row.iloc[0]}")
                            if idx >= 10:  # Don't show too many
                                break
            
        except Exception as e:
            print(f"  ❌ Error reading file: {e}")

def test_month_extraction():
    """Test month extraction from filenames"""
    print(f"\nMONTH EXTRACTION TEST")
    print("=" * 25)
    
    database_folder = Path("database")
    if not database_folder.exists():
        print("Database folder doesn't exist - skipping month extraction test")
        return
    
    excel_files = list(database_folder.glob("*.xls*"))
    if not excel_files:
        print("No Excel files found - skipping month extraction test")
        return
    
    def extract_month_year(filename):
        """Extract month and year from filename"""
        patterns = [
            r'(\d{4})(\w{3,9})',  # 2025May
            r'(\w{3,9})(\d{4})',  # May2025
        ]
        
        month_map = {
            'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'may': 5, 'jun': 6,
            'jul': 7, 'aug': 8, 'sep': 9, 'oct': 10, 'nov': 11, 'dec': 12,
            'january': 1, 'february': 2, 'march': 3, 'april': 4,
            'may': 5, 'june': 6, 'july': 7, 'august': 8,
            'september': 9, 'october': 10, 'november': 11, 'december': 12
        }
        
        for pattern in patterns:
            match = re.search(pattern, filename.lower())
            if match:
                part1, part2 = match.groups()
                
                if part1.isdigit():
                    year, month_name = int(part1), part2.lower()
                else:
                    month_name, year = part1.lower(), int(part2)
                
                month = month_map.get(month_name, None)
                if month:
                    return datetime(year, month, 1)
        
        return None
    
    print(f"Testing month extraction on {len(excel_files)} files:")
    
    for file in excel_files:
        extracted_date = extract_month_year(file.name)
        if extracted_date:
            print(f"  ✅ {file.name} → {extracted_date.strftime('%B %Y')}")
        else:
            print(f"  ❌ {file.name} → Could not extract month/year")

def create_test_fix():
    """Suggest fixes based on findings"""
    print(f"\nSUGGESTED FIXES")
    print("=" * 20)
    
    database_folder = Path("database")
    
    if not database_folder.exists():
        print("1. CREATE DATABASE FOLDER:")
        print("   mkdir database")
        print("   Then move your Excel files into this folder")
        return
    
    excel_files = list(database_folder.glob("*.xls*"))
    if not excel_files:
        print("1. ADD EXCEL FILES:")
        print("   Place your .xls or .xlsx files in the 'database' folder")
        print("   Example: monthImportCoal12025May.xls")
        return
    
    # Check if any files can be read
    readable_files = 0
    for file in excel_files:
        try:
            df = pd.read_excel(file, header=None)
            readable_files += 1
        except:
            pass
    
    if readable_files == 0:
        print("1. FILE FORMAT ISSUE:")
        print("   Excel files might be corrupted or in unsupported format")
        print("   Try opening them in Excel and re-saving")
        return
    
    print("Files detected successfully!")
    print("If you're still getting 'No data to analyze', the issue might be:")
    print("1. GRAND TOTAL row format is different than expected")
    print("2. File naming doesn't match the month extraction pattern")
    print("3. Check the test results above for specific issues")

def main():
    """Run complete diagnostic"""
    check_database_setup()
    test_file_reading()
    test_month_extraction()
    create_test_fix()
    
    print(f"\nDIAGNOSTIC COMPLETE")
    print("="*20)
    print("If issues persist, check the detailed output above")
    print("and ensure your Excel files contain 'GRAND TOTAL' rows with numeric data")

if __name__ == "__main__":
    main()