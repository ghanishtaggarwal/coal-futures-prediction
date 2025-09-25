"""
Update All Analysis Scripts to Use Robust ETL
===========================================
This script updates your existing analysis scripts to use the new ETL system
"""

import os
import re
from pathlib import Path

def create_new_load_function():
    """The new load function to replace in all scripts"""
    return '''from interactive_etl import InteractiveCoalETL

def load_coal_data():
    """Load data using robust ETL system"""
    etl = InteractiveCoalETL()
    df = etl.process_all_files()
    
    if df.empty:
        return pd.DataFrame()
    
    # Rename column for compatibility with existing analysis code
    df = df.rename(columns={'import_receipts': 'total_import'})
    
    # Add derived columns that analysis scripts expect
    df['month'] = df['date'].dt.month
    df['year'] = df['date'].dt.year
    df['quarter'] = 'Q' + ((df['date'].dt.month-1)//3 + 1).astype(str)
    df['half_year'] = df['date'].dt.month.apply(lambda x: 'H1' if x <= 6 else 'H2')
    
    return df'''

def update_script_file(file_path):
    """Update a single analysis script file"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Check if it's an analysis script
        if 'load_coal_data' not in content:
            return False
        
        print(f"Updating: {file_path}")
        
        # Remove old load_coal_data function
        # Pattern to match the entire function
        pattern = r'def load_coal_data\([^)]*\):.*?(?=\ndef|\nclass|\nif __name__|\Z)'
        
        # Find the function and replace it
        match = re.search(pattern, content, re.DOTALL)
        if match:
            # Replace the old function with new one
            new_content = content[:match.start()] + create_new_load_function() + content[match.end():]
            
            # Update function calls
            new_content = re.sub(r'load_coal_data\([^)]*\)', 'load_coal_data()', new_content)
            
            # Add import at the top if not present
            if 'from interactive_etl import InteractiveCoalETL' not in new_content:
                # Find where to insert import (after existing imports)
                import_pattern = r'(import [^\n]*\n|from [^\n]*\n)*'
                import_match = re.search(import_pattern, new_content)
                if import_match:
                    insert_pos = import_match.end()
                    new_content = (new_content[:insert_pos] + 
                                 'from interactive_etl import InteractiveCoalETL\n' +
                                 new_content[insert_pos:])
            
            # Save updated file
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(new_content)
            
            return True
        else:
            print(f"  Could not find load_coal_data function in {file_path}")
            return False
            
    except Exception as e:
        print(f"  Error updating {file_path}: {e}")
        return False

def main():
    """Update all analysis scripts in current directory"""
    print("UPDATING ANALYSIS SCRIPTS TO USE ROBUST ETL")
    print("=" * 50)
    
    # Find all Python files that might be analysis scripts
    analysis_scripts = [
        'trend_analysis.py',
        'seasonal_analysis.py',
        'growth_analysis.py', 
        'volatility_analysis.py',
        'comparative_analysis.py',
        'forecasting_analysis.py',
        'comparative_analysis.py'
    ]
    
    # Also check for any other Python files with 'analysis' in the name
    current_dir = Path('.')
    for py_file in current_dir.glob('*analysis*.py'):
        if py_file.name not in analysis_scripts:
            analysis_scripts.append(py_file.name)
    
    updated_count = 0
    
    for script_name in analysis_scripts:
        if Path(script_name).exists():
            if update_script_file(script_name):
                updated_count += 1
        else:
            print(f"Script not found: {script_name}")
    
    print(f"\nUPDATE COMPLETE")
    print(f"Updated {updated_count} analysis scripts")
    
    if updated_count > 0:
        print(f"\nNEXT STEPS:")
        print(f"1. Run interactive_etl.py first to set up column mappings")
        print(f"2. Then run any of your updated analysis scripts")
        print(f"3. All scripts now use the robust ETL system")
    
    print(f"\nUPDATED SCRIPTS:")
    for script_name in analysis_scripts:
        if Path(script_name).exists():
            print(f"  ✓ {script_name}")

if __name__ == "__main__":
    main()