# Data Directory

This directory contains the raw data files for the IVF Patient Response Stratification project.

## Files

- `patients.csv` - The main patient dataset with features for IVF response prediction
- `sample.pdf` - Sample PDF with patient medical records (for PDF extraction demonstration)

## Dataset Description

The CSV file contains the following features:

| Feature | Description |
|---------|-------------|
| patient_id | Patient identifier (anonymized) |
| cycle_number | Treatment cycle number |
| Age | Patient age in years |
| Protocol | Stimulation protocol type |
| AMH | Anti-Müllerian Hormone level (ng/mL) |
| n_Follicles | Number of follicles at last monitoring |
| E2_day5 | Estradiol level on day 5 (pg/mL) |
| AFC | Antral Follicle Count |
| Patient Response | Target variable (low, optimal, high) |

## Usage

Copy your data files to this directory before running the preprocessing scripts.
