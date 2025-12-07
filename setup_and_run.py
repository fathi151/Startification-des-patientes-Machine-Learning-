"""
Setup script to run the complete pipeline.

Usage:
    python setup_and_run.py

This will:
1. Install dependencies
2. Run data preprocessing
3. Train models
4. Evaluate models
5. Start the API (optional)
"""

import os
import sys
import subprocess


def run_command(cmd, description):
    """Run a command and print output."""
    print(f"\n{'='*60}")
    print(f"Running: {description}")
    print('='*60)
    
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print(result.stderr)
    
    if result.returncode != 0:
        print(f"Error: {description} failed")
        return False
    
    return True


def main():
    # Get project root
    project_root = os.path.dirname(os.path.abspath(__file__))
    os.chdir(project_root)
    
    print("\n" + "="*60)
    print("IVF Patient Response Stratification - Setup")
    print("="*60)
    
    # Step 1: Install dependencies
    print("\nStep 1: Installing dependencies...")
    run_command("pip install -r requirements.txt", "Installing packages")
    
    # Step 2: Run data preprocessing
    print("\nStep 2: Running data preprocessing...")
    
    # Check if raw data exists
    raw_data_path = os.path.join(project_root, 'data', 'raw', 'patients.csv')
    pdf_path = os.path.join(project_root, 'data', 'raw', 'sample.pdf')
    
    # Step 2a: Integrate PDF data if exists
    if os.path.exists(pdf_path):
        print("\nStep 2a: Integrating PDF data...")
        run_command(
            f"python src/preprocessing/integrate_pdf_data.py {pdf_path} {raw_data_path}",
            "PDF data integration"
        )
    else:
        print(f"No PDF found at {pdf_path}, skipping PDF integration")
    
    if not os.path.exists(raw_data_path):
        print(f"Warning: Raw data not found at {raw_data_path}")
        print("Please copy patients.csv to data/raw/ directory")
        return
    
    # Step 2b: Run cleaning
    run_command(
        f"python src/preprocessing/clean_dataset.py {raw_data_path} data/processed/patients_cleaned.csv",
        "Data cleaning"
    )
    
    # Step 3: Train models
    print("\nStep 3: Training models...")
    run_command(
        "python src/model/train.py",
        "Model training"
    )
    
    # Step 4: Evaluate models
    print("\nStep 4: Evaluating models...")
    run_command(
        "python src/model/evaluate.py",
        "Model evaluation"
    )
    
    print("\n" + "="*60)
    print("Setup Complete!")
    print("="*60)
    
    print("\nNext steps:")
    print("  1. Run API:  uvicorn src.api.app:app --reload")
    print("  2. Run UI:   streamlit run src/ui/streamlit_app.py")
    print("  3. Run notebook: jupyter notebook notebooks/model_training.ipynb")
    
    # Ask if user wants to start API
    response = input("\nStart the API server now? (y/n): ")
    if response.lower() == 'y':
        print("\nStarting API server...")
        print("API will be available at: http://localhost:8000")
        print("Documentation at: http://localhost:8000/docs")
        os.system("uvicorn src.api.app:app --reload --host 0.0.0.0 --port 8000")


if __name__ == "__main__":
    main()
