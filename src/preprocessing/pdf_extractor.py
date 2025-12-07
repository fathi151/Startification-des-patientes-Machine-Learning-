"""
PDF Data Extractor for Medical Documents

This module extracts structured data from PDF files containing patient medical records.
It handles tables and text extraction for reproductive medicine data.

Author: Data Science Team
Date: December 2024
"""

import os
import re
import json
import pdfplumber
import pandas as pd
from typing import Dict, List, Optional, Tuple


class PDFMedicalExtractor:
    """
    Extract medical data from PDF files containing patient records.
    
    Attributes:
        pdf_path (str): Path to the PDF file
        extracted_data (dict): Dictionary containing extracted information
    """
    
    def __init__(self, pdf_path: str):
        """
        Initialize the PDF extractor.
        
        Args:
            pdf_path: Path to the PDF file to extract data from
        """
        self.pdf_path = pdf_path
        self.extracted_data = {}
        
    def extract_tables(self) -> List[pd.DataFrame]:
        """
        Extract all tables from the PDF.
        
        Returns:
            List of DataFrames containing extracted tables
        """
        tables = []
        try:
            with pdfplumber.open(self.pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    page_tables = page.extract_tables()
                    for table in page_tables:
                        if table:
                            # Convert to DataFrame
                            df = pd.DataFrame(table[1:], columns=table[0])
                            df['source_page'] = page_num + 1
                            tables.append(df)
            print(f"Extracted {len(tables)} tables from PDF")
        except Exception as e:
            print(f"Error extracting tables: {e}")
        return tables
    
    def extract_text(self) -> str:
        """
        Extract all text from the PDF.
        
        Returns:
            String containing all extracted text
        """
        full_text = ""
        try:
            with pdfplumber.open(self.pdf_path) as pdf:
                for page in pdf.pages:
                    text = page.extract_text()
                    if text:
                        full_text += text + "\n"
        except Exception as e:
            print(f"Error extracting text: {e}")
        return full_text
    
    def parse_patient_data(self, text: str) -> Dict:
        """
        Parse patient data from extracted text using regex patterns.
        
        Args:
            text: Extracted text from PDF
            
        Returns:
            Dictionary containing parsed patient information
        """
        patient_data = {
            'patient_id': None,
            'cycle_number': None,
            'Age': None,
            'Protocol': None,
            'AMH': None,
            'n_Follicles': None,
            'E2_day5': None,
            'AFC': None,
            'Patient Response': None
        }
        
        # Pattern matching for common medical data formats
        patterns = {
            'age': r'(?:age|âge)[:\s]*(\d+)',
            'amh': r'(?:AMH|Anti-Müllerian)[:\s]*([\d.]+)',
            'afc': r'(?:AFC|antral follicle)[:\s]*(\d+)',
            'follicles': r'(?:follicles?|follicules?)[:\s]*(\d+)',
            'e2': r'(?:E2|estradiol|œstradiol)[:\s]*([\d.]+)',
            'protocol': r'(?:protocol|protocole)[:\s]*([a-zA-Z\s]+)',
            'cycle': r'(?:cycle|tentative)[:\s]*(\d+)',
            'response': r'(?:response|réponse)[:\s]*(low|optimal|high|faible|normale|élevée)'
        }
        
        text_lower = text.lower()
        
        for key, pattern in patterns.items():
            match = re.search(pattern, text_lower, re.IGNORECASE)
            if match:
                value = match.group(1).strip()
                # Map to patient_data keys
                if key == 'age':
                    patient_data['Age'] = float(value)
                elif key == 'amh':
                    patient_data['AMH'] = float(value)
                elif key == 'afc':
                    patient_data['AFC'] = float(value)
                elif key == 'follicles':
                    patient_data['n_Follicles'] = float(value)
                elif key == 'e2':
                    patient_data['E2_day5'] = float(value)
                elif key == 'protocol':
                    patient_data['Protocol'] = self._normalize_protocol(value)
                elif key == 'cycle':
                    patient_data['cycle_number'] = int(value)
                elif key == 'response':
                    patient_data['Patient Response'] = self._normalize_response(value)
        
        return patient_data
    
    def _normalize_protocol(self, protocol: str) -> str:
        """
        Normalize protocol names to standard format.
        
        Args:
            protocol: Raw protocol string
            
        Returns:
            Normalized protocol name
        """
        protocol_lower = protocol.lower().strip()
        
        if 'agonist' in protocol_lower and 'antag' not in protocol_lower:
            return 'agonist'
        elif 'fixed' in protocol_lower or 'fixe' in protocol_lower:
            return 'fixed antagonist'
        elif 'flex' in protocol_lower:
            return 'flexible antagonist'
        elif 'antag' in protocol_lower:
            return 'flexible antagonist'  # Default antagonist
        
        return 'flexible antagonist'
    
    def _normalize_response(self, response: str) -> str:
        """
        Normalize response labels.
        
        Args:
            response: Raw response string
            
        Returns:
            Normalized response (low, optimal, high)
        """
        response_lower = response.lower().strip()
        
        if response_lower in ['low', 'faible', 'poor']:
            return 'low'
        elif response_lower in ['optimal', 'normale', 'normal']:
            return 'optimal'
        elif response_lower in ['high', 'élevée', 'elevated']:
            return 'high'
        
        return 'optimal'
    
    def extract_all(self) -> Dict:
        """
        Extract all data from the PDF (tables and text).
        
        Returns:
            Dictionary containing all extracted data
        """
        # Extract tables
        tables = self.extract_tables()
        
        # Extract text
        text = self.extract_text()
        
        # Parse patient data from text
        patient_data = self.parse_patient_data(text)
        
        self.extracted_data = {
            'tables': tables,
            'text': text,
            'patient_data': patient_data
        }
        
        return self.extracted_data
    
    def save_to_csv(self, output_path: str, patient_data: Dict) -> None:
        """
        Save extracted patient data to CSV.
        
        Args:
            output_path: Path to save the CSV file
            patient_data: Dictionary containing patient data
        """
        df = pd.DataFrame([patient_data])
        
        # Check if file exists to append or create new
        if os.path.exists(output_path):
            existing_df = pd.read_csv(output_path)
            df = pd.concat([existing_df, df], ignore_index=True)
        
        df.to_csv(output_path, index=False)
        print(f"Data saved to {output_path}")
    
    def save_to_json(self, output_path: str, patient_data: Dict) -> None:
        """
        Save extracted patient data to JSON.
        
        Args:
            output_path: Path to save the JSON file
            patient_data: Dictionary containing patient data
        """
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(patient_data, f, indent=2, ensure_ascii=False)
        print(f"Data saved to {output_path}")


def extract_from_pdf(pdf_path: str, output_dir: str) -> Dict:
    """
    Main function to extract data from a PDF file.
    
    Args:
        pdf_path: Path to the PDF file
        output_dir: Directory to save extracted data
        
    Returns:
        Dictionary containing extracted patient data
    """
    extractor = PDFMedicalExtractor(pdf_path)
    data = extractor.extract_all()
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Save extracted data
    if data['patient_data']:
        csv_path = os.path.join(output_dir, 'extracted_patient.csv')
        json_path = os.path.join(output_dir, 'extracted_patient.json')
        
        extractor.save_to_csv(csv_path, data['patient_data'])
        extractor.save_to_json(json_path, data['patient_data'])
    
    return data


if __name__ == "__main__":
    import sys
    
    # Default paths
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    # Check for command line argument or use default
    if len(sys.argv) > 1:
        pdf_path = sys.argv[1]
    else:
        # Try to find PDF in data/raw directory
        pdf_path = os.path.join(project_root, 'data', 'raw', 'sample.pdf')
    
    output_dir = os.path.join(project_root, 'data', 'processed')
    
    if os.path.exists(pdf_path):
        print(f"Extracting data from: {pdf_path}")
        result = extract_from_pdf(pdf_path, output_dir)
        print("\nExtracted Patient Data:")
        print(result['patient_data'])
    else:
        print(f"PDF file not found: {pdf_path}")
        print("Please provide a valid PDF path as argument or place sample.pdf in data/raw/")
        
        # Create sample data for demonstration
        sample_patient = {
            'patient_id': '25501',
            'cycle_number': 1,
            'Age': 32.0,
            'Protocol': 'flexible antagonist',
            'AMH': 2.5,
            'n_Follicles': 15.0,
            'E2_day5': 750.0,
            'AFC': 12.0,
            'Patient Response': 'optimal'
        }
        
        os.makedirs(output_dir, exist_ok=True)
        csv_path = os.path.join(output_dir, 'sample_extracted.csv')
        
        df = pd.DataFrame([sample_patient])
        df.to_csv(csv_path, index=False)
        print(f"\nCreated sample extracted data at: {csv_path}")
