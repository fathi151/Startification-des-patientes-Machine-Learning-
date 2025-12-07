"""
PDF Data Integration Module

This module extracts patient data from PDF files and integrates it
with the existing CSV dataset.

Author: Data Science Team
Date: December 2024
"""

import os
import re
import pandas as pd
import pdfplumber
from typing import Dict, List, Optional


def extract_pdf_data(pdf_path: str) -> List[Dict]:
    """
    Extract patient data from PDF file.
    
    Args:
        pdf_path: Path to the PDF file
        
    Returns:
        List of dictionaries containing patient data
    """
    patients = []
    
    try:
        with pdfplumber.open(pdf_path) as pdf:
            print(f"Opening PDF: {pdf_path}")
            print(f"Total pages: {len(pdf.pages)}")
            
            # Extract text from all pages
            full_text = ""
            for page_num, page in enumerate(pdf.pages):
                text = page.extract_text()
                if text:
                    full_text += f"\n--- Page {page_num + 1} ---\n{text}"
            
            print("\n" + "="*60)
            print("EXTRACTED TEXT FROM PDF")
            print("="*60)
            print(full_text[:1000] + "..." if len(full_text) > 1000 else full_text)
            
            # Extract tables
            for page_num, page in enumerate(pdf.pages):
                tables = page.extract_tables()
                if tables:
                    print(f"\n📊 Found {len(tables)} table(s) on page {page_num + 1}")
                    
                    for table_num, table in enumerate(tables):
                        print(f"\nTable {table_num + 1}:")
                        if table and len(table) > 0:
                            # Convert to DataFrame for better visualization
                            if len(table) > 1:
                                df_table = pd.DataFrame(table[1:], columns=table[0])
                                print(df_table.head())
                                
                                # Try to parse patient data from table
                                for idx, row in df_table.iterrows():
                                    patient = parse_patient_from_row(row, df_table.columns)
                                    if patient and patient.get('patient_id'):
                                        patients.append(patient)
            
            # Parse from text if no tables found
            if not patients:
                print("\n⚠️ No tables found. Attempting to parse from text...")
                patient = parse_patient_from_text(full_text)
                if patient and patient.get('patient_id'):
                    patients.append(patient)
            
    except FileNotFoundError:
        print(f"❌ PDF file not found: {pdf_path}")
    except Exception as e:
        print(f"❌ Error reading PDF: {e}")
    
    return patients


def parse_patient_from_row(row, columns) -> Optional[Dict]:
    """
    Parse patient data from a table row.
    
    Args:
        row: DataFrame row
        columns: Column names
        
    Returns:
        Dictionary containing patient data or None
    """
    patient = {
        'patient_id': None,
        'Age': None,
        'AMH': None,
        'n_Follicles': None,
        'E2_day5': None,
        'AFC': None,
        'cycle_number': None,
        'Protocol': None,
        'Patient Response': None
    }
    
    # Map column names to patient data fields
    column_mapping = {
        'patient': 'patient_id', 'patient_id': 'patient_id', 'name': 'patient_id',
        'age': 'Age', 'âge': 'Age',
        'amh': 'AMH', 'anti-müllerian': 'AMH',
        'follicles': 'n_Follicles', 'n_follicles': 'n_Follicles',
        'e2': 'E2_day5', 'estradiol': 'E2_day5', 'e2_day5': 'E2_day5',
        'afc': 'AFC',
        'cycle': 'cycle_number', 'cycle_number': 'cycle_number',
        'protocol': 'Protocol', 'protocole': 'Protocol',
        'response': 'Patient Response', 'réponse': 'Patient Response'
    }
    
    for col_name, value in row.items():
        if pd.isna(value) or value is None or str(value).strip() == '':
            continue
            
        col_lower = str(col_name).lower().strip()
        
        for key, field in column_mapping.items():
            if key in col_lower:
                try:
                    if field in ['Age', 'AMH', 'n_Follicles', 'E2_day5', 'AFC']:
                        patient[field] = float(str(value).replace(',', '.'))
                    elif field == 'cycle_number':
                        patient[field] = int(value)
                    else:
                        patient[field] = str(value).strip()
                except:
                    patient[field] = str(value).strip()
                break
    
    return patient if patient['patient_id'] else None


def parse_patient_from_text(text: str) -> Optional[Dict]:
    """
    Parse patient data from raw text using regex.
    
    Args:
        text: Raw text extracted from PDF
        
    Returns:
        Dictionary containing patient data or None
    """
    patient = {
        'patient_id': None,
        'Age': None,
        'AMH': None,
        'n_Follicles': None,
        'E2_day5': None,
        'AFC': None,
        'cycle_number': None,
        'Protocol': None,
        'Patient Response': None
    }
    
    text_lower = text.lower()
    
    # Regex patterns
    patterns = {
        'patient_id': r'(?:patient|name|nom)[:\s]*([A-Za-z\s]+?)(?:\n|age|âge)',
        'Age': r'(?:age|âge)[:\s]*(\d+)',
        'AMH': r'(?:amh|anti-müllerian)[:\s]*([\d.,]+)',
        'AFC': r'(?:afc|antral follicle)[:\s]*(\d+)',
        'n_Follicles': r'(?:follicles?|follicules?)[:\s]*(\d+)',
        'E2_day5': r'(?:e2|estradiol|œstradiol).*?[:\s]*([\d.,]+)',
        'Protocol': r'(?:protocol|protocole)[:\s]*([a-zA-Zé\s]+?)(?:\n|response|réponse)',
        'cycle_number': r'(?:cycle|tentative)[:\s]*(\d+)',
        'Patient Response': r'(?:response|réponse)[:\s]*(low|optimal|high|faible|normale|élevée)'
    }
    
    for field, pattern in patterns.items():
        match = re.search(pattern, text_lower, re.IGNORECASE | re.MULTILINE)
        if match:
            value = match.group(1).strip()
            try:
                if field in ['Age', 'AMH', 'n_Follicles', 'E2_day5', 'AFC']:
                    patient[field] = float(value.replace(',', '.'))
                elif field == 'cycle_number':
                    patient[field] = int(value)
                else:
                    patient[field] = value
            except:
                patient[field] = value
    
    return patient


def integrate_pdf_into_csv(pdf_path: str, csv_path: str, output_path: Optional[str] = None) -> pd.DataFrame:
    """
    Extract data from PDF and integrate it into existing CSV.
    
    Args:
        pdf_path: Path to the PDF file
        csv_path: Path to the existing CSV file
        output_path: Path to save merged data (if None, updates original CSV)
        
    Returns:
        Merged DataFrame
    """
    print("="*60)
    print("PDF DATA INTEGRATION")
    print("="*60)
    
    # Check if PDF exists
    if not os.path.exists(pdf_path):
        print(f"⚠️ PDF file not found: {pdf_path}")
        print("Skipping PDF extraction.")
        if os.path.exists(csv_path):
            return pd.read_csv(csv_path)
        return pd.DataFrame()
    
    # Extract patient data from PDF
    pdf_patients = extract_pdf_data(pdf_path)
    
    if not pdf_patients:
        print("\n⚠️ No patient data could be extracted from PDF")
        if os.path.exists(csv_path):
            return pd.read_csv(csv_path)
        return pd.DataFrame()
    
    print(f"\n✅ Successfully extracted {len(pdf_patients)} patient(s) from PDF")
    
    # Create DataFrame from PDF data
    df_pdf = pd.DataFrame(pdf_patients)
    
    print("\n📋 Extracted Patient Data:")
    print(df_pdf)
    
    # Load existing CSV
    if os.path.exists(csv_path):
        df_csv = pd.read_csv(csv_path)
        print(f"\n📄 Existing CSV has {len(df_csv)} patients")
        
        # Merge PDF data with CSV
        df_combined = pd.concat([df_csv, df_pdf], ignore_index=True)
        
        # Remove duplicates based on patient_id if it exists
        if 'patient_id' in df_combined.columns:
            before_dedup = len(df_combined)
            df_combined = df_combined.drop_duplicates(subset=['patient_id'], keep='first')
            after_dedup = len(df_combined)
            if before_dedup != after_dedup:
                print(f"⚠️ Removed {before_dedup - after_dedup} duplicate patient(s)")
        
        print(f"\n✅ Total patients after merge: {len(df_combined)}")
    else:
        print(f"\n⚠️ CSV file not found: {csv_path}")
        print("Creating new CSV with PDF data")
        df_combined = df_pdf
    
    # Save merged data
    if output_path is None:
        output_path = csv_path
    
    # Create directory if needed
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    df_combined.to_csv(output_path, index=False)
    print(f"\n✅ Merged data saved to: {output_path}")
    
    return df_combined


if __name__ == "__main__":
    import sys
    
    # Get project root
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    # Default paths
    pdf_path = os.path.join(project_root, 'data', 'raw', 'sample.pdf')
    csv_path = os.path.join(project_root, 'data', 'raw', 'patients.csv')
    output_path = os.path.join(project_root, 'data', 'raw', 'patients_with_pdf.csv')
    
    # Allow command line arguments
    if len(sys.argv) > 1:
        pdf_path = sys.argv[1]
    if len(sys.argv) > 2:
        csv_path = sys.argv[2]
    if len(sys.argv) > 3:
        output_path = sys.argv[3]
    
    # Integrate PDF data
    df_merged = integrate_pdf_into_csv(pdf_path, csv_path, output_path)
    
    if not df_merged.empty:
        print("\n" + "="*60)
        print("INTEGRATION COMPLETE")
        print("="*60)
        print(f"\nFinal dataset shape: {df_merged.shape}")
        print("\nSample of merged data:")
        print(df_merged.head())
    else:
        print("\n❌ No data available")
