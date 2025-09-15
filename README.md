# Neuroblastoma Classification Project

A comprehensive machine learning pipeline for neuroblastoma data preparation, imputation, and classification. This project provides tools for analyzing neuroblastoma datasets with missing data handling, feature selection, and multiple classification algorithms.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Environment Variables](#environment-variables)
- [Data Setup](#data-setup)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Scripts](#scripts)
- [Testing](#testing)
- [Dependencies](#dependencies)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)

## Overview

This project implements a complete machine learning workflow for neuroblastoma classification, focusing on:

- **Data Analysis**: Comprehensive exploratory data analysis with visualizations
- **Missing Data Imputation**: Advanced imputation methods (MICE, KNN) with evaluation
- **Feature Selection**: Multiple feature selection strategies (Chi2, Mutual Information, LASSO, Random Forest)
- **Classification**: Various ML algorithms including ensemble methods
- **Model Explanation**: SHAP-based model interpretability
- **Data Balancing**: Handling imbalanced datasets with SMOTENC

The project supports two main target variables:
- **Survival Status**: Binary classification for patient survival prediction
- **Relapse Site**: Multi-class classification for relapse site prediction

## Features

- 🔍 **Comprehensive Data Analysis**: Automated EDA with correlation heatmaps, value distributions, and missing data analysis
- 🔧 **Advanced Imputation**: MICE and KNN imputation with performance evaluation
- 🎯 **Multiple ML Algorithms**: Support for 10+ classification algorithms including ensemble methods
- ⚖️ **Data Balancing**: SMOTENC for handling imbalanced datasets
- 📊 **Feature Selection**: Multiple feature selection strategies with Boruta integration
- 🧠 **Model Interpretability**: SHAP explanations for model understanding
- 📈 **Visualization**: Automated generation of plots and analysis charts
- 🔄 **Pipeline Tracking**: Comprehensive logging and result tracking

## Installation

### Prerequisites

- Python 3.9 or higher
- pip or conda package manager

### Method 1: Using pip (Recommended)

1. Clone the repository:
```bash
git clone <repository-url>
cd Neuroblastoma_Classification
```

2. Install the package in development mode:
```bash
pip install -e .
```

### Method 2: Using conda

1. Create a new conda environment:
```bash
conda create -n nb-classification python=3.9
conda activate nb-classification
```

2. Install the package:
```bash
pip install -e .
```

### Method 3: Manual Installation

1. Install dependencies manually:
```bash
pip install numpy==2.2.6 pandas==2.3.2 matplotlib==3.10.5 seaborn==0.13.2
pip install python-dotenv==1.1.1 openpyxl==3.1.5 scikit-learn==1.7.1
pip install statsmodels==0.14.5 imbalanced-learn==0.14.0 xgboost==3.0.4
pip install lightgbm==4.6.0 catboost==1.2.8 boruta==0.4.3 shap==0.48.0 tqdm==4.67.1
```

2. Install the package:
```bash
pip install -e .
```

## Environment Variables

Create a `.env` file in the project root directory to configure the following variables:

```bash
# Data Configuration
BASE_DATA_DIR=./data                    # Base directory for data files
RAW_DATA_TYPE=excel                     # Raw data format (excel or csv)
TARGET_VARIABLE=Survival Status         # Target variable (Survival Status or Relapse Site)
TEST_SIZE=0.25                          # Test set size (0.0 to 1.0)
RANDOM_STATE=42                         # Random seed for reproducibility
```

### Environment Variable Descriptions

- `BASE_DATA_DIR`: Path to the base data directory (default: `./data`)
- `RAW_DATA_TYPE`: Format of raw data files - `excel` or `csv` (default: `excel`)
- `TARGET_VARIABLE`: Target variable for classification - `Survival Status` or `Relapse Site` (default: `Survival Status`)
- `TEST_SIZE`: Proportion of data to use for testing (default: `0.25`)
- `RANDOM_STATE`: Random seed for reproducible results (default: `42`)

## Data Setup

### Raw Data Requirements

Place your raw data files in the `data/raw_data/` directory with the following naming convention:

- For Survival Status classification: `Survival Status.xlsx`
- For Relapse Site classification: `Relapse Site.xlsx`

### Data Format

The Excel files should contain the following columns:

**Required Columns:**
- `Age`: Patient age
- `Primary Tumor Site`: Primary tumor location
- `Stage`: Disease stage
- `Metastasis Site`: Metastasis location
- `Surgical Margin`: Surgical margin status
- `Extent of Tumor Resection`: Extent of resection
- `Differentiation`: Tumor differentiation
- `Tumor Size`: Size of the tumor
- `COG`: COG risk group

**Target Variables:**
- `Survival Status`: Binary classification target (for survival prediction)
- `Relapse Site`: Multi-class target (for relapse site prediction)

### Data Preprocessing

The system automatically performs the following preprocessing steps:

1. **Column Cleaning**: Strips whitespace from column names
2. **Data Cleaning**: 
   - Replaces value `5` with `4` in `Primary Tumor Site`
   - Removes `Lymphovascular invasion` column
   - Handles target variable-specific column removal
3. **Missing Data Handling**: Special indices are set to NaN for evaluation purposes

## Project Structure

```
Neuroblastoma_Classification/
├── data/                           # Data directory
│   ├── raw_data/                   # Raw data files
│   ├── analysis/                   # Analysis results
│   ├── imputation/                 # Imputed datasets
│   ├── results/                    # Classification results
│   ├── figures/                    # Generated plots
│   └── shap/                       # SHAP explanations
├── nb_classification/              # Main package
│   ├── data_handler/               # Data processing modules
│   ├── imputation/                 # Imputation algorithms
│   ├── models/                     # ML models and evaluation
│   ├── explain/                    # Model explanation tools
│   ├── settings/                   # Configuration settings
│   └── utils/                      # Utility functions
├── scripts/                        # Main execution scripts
│   ├── analyze_data.py            # Data analysis script
│   ├── impute_data.py             # Data imputation script
│   └── classification_main.py     # Classification script
├── tests/                          # Test files
├── pyproject.toml                  # Package configuration
└── README.md                       # This file
```

## Usage

### 1. Data Analysis

Run comprehensive data analysis to understand your dataset:

```bash
python scripts/analyze_data.py
```

This script generates:
- Value count distributions
- Missing data analysis
- Correlation heatmaps
- Categorical summaries
- Visualization plots

### 2. Data Imputation

Handle missing data using advanced imputation methods:

```bash
python scripts/impute_data.py
```

This script:
- Evaluates MICE and KNN imputation methods
- Selects the best imputation method
- Generates imputed datasets for training and testing
- Saves evaluation results

### 3. Classification

Run the complete classification pipeline:

```bash
python scripts/classification_main.py
```

This script performs:
- Multiple imputation methods
- Data balancing with SMOTENC
- Feature selection
- Model training and evaluation
- SHAP-based model explanation

## Scripts

### `analyze_data.py`

Performs comprehensive exploratory data analysis.

**Features:**
- Value count analysis
- Missing data visualization
- Correlation analysis
- Categorical variable summaries

**Output:**
- CSV files with statistical summaries
- PNG plots for visualizations
- Analysis results in `data/analysis/`

### `impute_data.py`

Handles missing data imputation and evaluation.

**Features:**
- MICE and KNN imputation
- Imputation method evaluation
- Best method selection
- Imputed dataset generation

**Output:**
- Evaluation results CSV
- Imputed training and test datasets
- Results saved in `data/imputation/`

### `classification_main.py`

Main classification pipeline with comprehensive ML workflow.

**Features:**
- Multiple imputation methods
- Data balancing strategies
- Feature selection methods
- Various ML algorithms
- SHAP explanations

**Output:**
- Model performance metrics
- SHAP explanation plots
- Classification results
- Results saved in `data/classification/`

## Testing

Run the test suite to verify installation and functionality:

```bash
# Run all tests
python -m pytest tests/

# Run specific test files
python -m pytest tests/test_imputation_engine.py
python -m pytest tests/test_mice_imputer.py
python -m pytest tests/test_knn_imputer.py
```

### Test Coverage

The test suite includes:
- Imputation engine tests
- Individual imputer tests (MICE, KNN)
- Data balancing tests
- Logger functionality tests

## Dependencies

### Core Dependencies

- **numpy==2.2.6**: Numerical computing
- **pandas==2.3.2**: Data manipulation and analysis
- **matplotlib==3.10.5**: Plotting and visualization
- **seaborn==0.13.2**: Statistical data visualization
- **scikit-learn==1.7.1**: Machine learning algorithms
- **python-dotenv==1.1.1**: Environment variable management

### ML and Analysis Dependencies

- **xgboost==3.0.4**: Gradient boosting framework
- **lightgbm==4.6.0**: Light gradient boosting
- **catboost==1.2.8**: Categorical boosting
- **imbalanced-learn==0.14.0**: Imbalanced dataset handling
- **boruta==0.4.3**: Feature selection
- **shap==0.48.0**: Model interpretability
- **statsmodels==0.14.5**: Statistical modeling

### Data Processing Dependencies

- **openpyxl==3.1.5**: Excel file handling
- **tqdm==4.67.1**: Progress bars

## Troubleshooting

### Common Issues

1. **Import Errors**
   ```bash
   # Ensure package is installed in development mode
   pip install -e .
   ```

2. **Missing Data Files**
   - Ensure raw data files are in `data/raw_data/` directory
   - Check file naming convention matches target variable

3. **Environment Variables**
   - Create `.env` file in project root
   - Verify all required variables are set

4. **Memory Issues**
   - Reduce dataset size for testing
   - Use smaller imputation evaluation iterations

5. **Dependency Conflicts**
   ```bash
   # Create clean environment
   conda create -n nb-classification python=3.9
   conda activate nb-classification
   pip install -e .
   ```

### Performance Optimization

- Use appropriate `RANDOM_STATE` for reproducibility
- Adjust `TEST_SIZE` based on dataset size
- Modify imputation evaluation parameters for faster execution
- Use feature selection to reduce dimensionality

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Setup

```bash
# Clone and install in development mode
git clone <repository-url>
cd Neuroblastoma_Classification
pip install -e .

# Install development dependencies
pip install pytest black flake8

# Run tests
python -m pytest tests/
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

**Author**: Mohammad Zarei  
**Email**: mrzarei14@gmail.com

## Acknowledgments

- Medical data analysis community
- Open source ML libraries contributors
- Neuroblastoma research community