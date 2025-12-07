# PDF Data Integration

This directory contains scripts to extract patient data from PDF files and integrate it with the existing CSV dataset.

## How It Works

The PDF integration pipeline:
1. **Extracts** data from PDF files using `pdfplumber`
2. **Parses** tables and text to identify patient information
3. **Merges** extracted data with existing CSV
4. **Removes duplicates** based on patient_id
5. **Updates** the main CSV file

## Usage

### Option 1: Using the Notebook

Run the first cell in `notebooks/model_training.ipynb`:
- Section "0. PDF Data Extraction & Integration"
- This will automatically extract PDF data and merge it

### Option 2: Using Python Script

```bash
# Extract PDF data and merge with CSV
python src/preprocessing/integrate_pdf_data.py

# Or specify custom paths
python src/preprocessing/integrate_pdf_data.py data/raw/sample.pdf data/raw/patients.csv data/raw/patients_with_pdf.csv
```

### Option 3: Using Setup Script

```bash
# Run the complete pipeline (includes PDF integration)
python setup_and_run.py
```

## PDF Format Requirements

The PDF should contain patient data in one of these formats:

### Format 1: Table Format
```
| Patient | Age | AMH | AFC | Follicles | E2_day5 | Protocol | Response |
|---------|-----|-----|-----|-----------|---------|----------|----------|
| John D  | 32  | 2.5 | 12  | 15        | 750     | flexible | optimal  |
```

### Format 2: Text Format
```
Patient: Jane Smith
Age: 28
AMH: 3.2 ng/mL
AFC: 18
Follicles: 20
E2 Day 5: 1200 pg/mL
Protocol: flexible antagonist
Response: high
```

## Supported Fields

The integration script can extract:
- `patient_id` - Patient name/identifier
- `Age` - Patient age
- `AMH` - Anti-Müllerian hormone level
- `AFC` - Antral Follicle Count
- `n_Follicles` - Number of follicles
- `E2_day5` - Estradiol level on day 5
- `cycle_number` - IVF cycle number
- `Protocol` - Stimulation protocol
- `Patient Response` - Response category (low/optimal/high)

## Example PDF Location

Place your PDF file at:
```
data/raw/sample.pdf
```

## Output

After integration:
- Original CSV: `data/raw/patients.csv` (updated with PDF data)
- Backup with PDF: `data/raw/patients_with_pdf.csv`
- Console output shows extraction details and merge statistics

## Troubleshooting

### PDF not found
- Make sure the PDF is in `data/raw/sample.pdf`
- Or specify the path when running the script

### No data extracted
- Check if PDF contains tables or structured text
- Verify the PDF is not password-protected or scanned image
- Review the console output to see what text was extracted

### Duplicate patients
- Duplicates are automatically removed based on `patient_id`
- The first occurrence is kept

## Next Steps

After PDF integration:
1. Data is automatically loaded in the notebook
2. Cleaning pipeline processes combined data
3. Models train on the complete dataset

## Dependencies

Required packages (already in requirements.txt):
```
pdfplumber>=0.10.0
pandas>=2.0.0
```

Install with:
```bash
pip install pdfplumber pandas
```
