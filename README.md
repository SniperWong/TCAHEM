# TCAHEM: Transfer Component Analysis for Human Essential MiRNA identification

## Project Overview

This repository contains the source code for the TCAHEM (Transfer Component Analysis for Human Essential MiRNA identification) method proposed in our research paper. The method combines Transfer Component Analysis (TCA) with rotation forest to identify human essential miRNA.

## Directory Structure

```
├── ablation study/          # Ablation studies to evaluate individual components
│   ├── Ablation studies-features.py  # Feature ablation experiments
│   ├── Ablation studies-modules.py   # Module ablation experiments
│   └── [data files]                   # Supporting data files
├── case study/              # Case study implementation and data
│   ├── casestudy.py         # Case study script
│   └── [data files]         # Supporting data files
├── comparative experiment/  # Comparative experiments with deep domain adaptation methods
│   ├── comparative experiment.py  # Comparison script
│   └── [data files]               # Supporting data files
├── correlation analysis experiment/  # Correlation analysis
│   ├── correlation analysis experiment.py  # Correlation analysis script
│   └── [data files]                        # Supporting data files
└── data/                    # Raw data files
    ├── Conservation score.xlsx  # Conservation score data
    ├── DSW score.xlsx           # DSW score data
    ├── hsa_feature.xlsx         # Human miRNA feature data
    ├── mmu_feature.xlsx         # Mouse miRNA feature data
    └── mmu_label.xlsx           # Mouse miRNA  label data
```

## Dependencies

The project requires the following Python libraries:

- numpy
- scipy
- scikit-learn
- pandas
- torch (for neural network implementations comparing with deep domain adaptation methods)
- openpyxl (for Excel file handling)

You can install the required dependencies using pip:

```bash
pip install numpy scipy scikit-learn pandas torch openpyxl
```

## Data Preparation

### Data Format

The data files are organized in the following structure:

1. **Feature files**:
   - `hsa_feature.xlsx` - Human miRNA features (source domain)
   - `mmu_feature.xlsx` - Mouse miRNA features (target domain)
   - Each feature file contains feature vectors for miRNA with dimensions 1913×18 and 182×18 respectively

2. **Label files**:
   - `mmu_label.xlsx` - Labels for mouse miRNA 

3. **Additional data**:
   - Conservation scores and DSW (Disease Spectrum Width) scores for evaluate the correlation analysis

### Preprocessing Steps

Before running the experiments, ensure that the data files are placed in the appropriate directories as shown in the directory structure. The code automatically loads these files when running the experiments.

## Core Methods

### Transfer Component Analysis (TCA)

TCA is used to reduce domain shift between the source (human) and target (mouse) domains. The implementation supports various kernel functions:

- Linear kernel
- RBF kernel
- Laplacian kernel

### Rotation Forest Ensemble

The Rotation Forest algorithm is used as the base classifier ensemble method. It works by:
1. Splitting features into subsets
2. Applying PCA to each subset
3. Rotating the feature space
4. Training decision tree classifiers on the rotated features
5. Combining predictions through ensemble voting

## Running Experiments

### 1. Comparative Experiments

To run the comparative experiments against baseline methods:

```bash
cd comparative experiment
python comparative experiment.py
```

This script compares the proposed TCAHEM method with several deep domain adaptation approaches and outputs performance metrics.

### 2. Ablation Studies

To evaluate the contribution of individual components:

```bash
cd ablation study
python Ablation studies-features.py  # For feature ablation
python Ablation studies-modules.py   # For module ablation
```

### 3. Correlation Analysis

To perform correlation analysis between features and prediction results:

```bash
cd correlation analysis experiment
python correlation analysis experiment.py
```

### 4. Case Study

To run the case study on specific protein examples:

```bash
cd case study
python casestudy.py
```

## Implementation Details

### Model Training Procedure

1. **Data Loading**:
   - Load source domain (human) features and target domain (mouse) features and labels
   - Preprocess and normalize the data if necessary

2. **Feature Transfer**:
   - Apply TCA to align the source and target domain features
   - Configure TCA parameters (kernel type, dimension, regularization parameter, etc.)

3. **Model Training**:
   - Train the Rotation Forest ensemble on the transferred source domain features
   - The ensemble consists of 500 decision tree classifiers with rotated feature spaces

4. **Prediction**:
   - Apply the same feature transfer to target domain features
   - Use the trained ensemble to make predictions on the target domain

### Key Parameters

- `kernel_type`: Type of kernel used in TCA (linear, rbf, laplacian)
- `dim`: Dimension of the transferred feature space
- `miu`: Regularization parameter for TCA
- `delta`/`gamma`: Kernel parameter
- `d`: Number of trees in the Rotation Forest ensemble

## Reproducing Results

To reproduce the results from the paper:

1. Ensure all data files are in the correct locations
2. Run the respective experiment scripts with default parameters
3. The scripts will output performance metrics and save results to appropriate files

