# AI-Based Alzheimer Research Classifier

A machine learning research project that explores the classification of Alzheimer's Disease (AD) and Control samples using blood gene-expression data.

## Project Overview

This project uses publicly available gene-expression datasets from the NCBI Gene Expression Omnibus (GEO) to develop a machine learning-based research classifier.

It combines three datasets:
- GSE140829
- GSE63060
- GSE63061

Four machine learning algorithms were explored:
- Logistic Regression
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)
- XGBoost

The final model is integrated into a Streamlit web application.

## Key Features

- Gene-expression data preprocessing
- Feature selection using SelectKBest
- Comparison of four machine learning algorithms
- Leave-One-Dataset-Out (LODO) validation
- Interactive Streamlit application
- CSV-based gene-expression input
- AD and Control prediction probabilities

## Model Details

- Final algorithm: Logistic Regression
- Input features: 13,324 genes
- Selected features: 8,000
- Validation strategy: Leave-One-Dataset-Out
- Mean LODO ROC-AUC: 0.7645

## Project Structure

```text
Alzheimer_Project/
├── app.py
├── models/
│   └── alzheimer_research_classifier.pkl
├── data/
│   └── Visualization images
├── nootebooks/
│   ├── 02_train_alzheimer_from_scratch.ipynb
│   └── Model evaluation results and plots
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Alzheimer_Project
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Dataset

The project uses publicly available gene-expression datasets from NCBI GEO. Raw datasets are not included in this repository.

## Disclaimer

This project is intended strictly for educational and research purposes. It is not a clinically validated diagnostic system and must not be used for medical diagnosis or treatment decisions.