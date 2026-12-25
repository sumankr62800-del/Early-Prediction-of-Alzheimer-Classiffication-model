# 🧠 AI-Based Alzheimer Research Classifier

A machine learning research project exploring Alzheimer's Disease (AD) and Control classification using blood gene-expression data.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Framework-Streamlit-red)](https://streamlit.io/)
[![Machine Learning](https://img.shields.io/badge/Domain-Machine%20Learning-green)](https://scikit-learn.org/)

## 📌 Project Overview

This project investigates the use of machine learning techniques to classify Alzheimer's Disease and Control samples using publicly available gene-expression datasets from the NCBI Gene Expression Omnibus (GEO).
Three datasets were combined:
- GSE140829
- GSE63060
- GSE63061
Four machine learning algorithms were explored, and a Logistic Regression model was selected for the final research application

## 🖥️ Dashboard Preview

The project includes an interactive web dashboard built using **Streamlit**, allowing users to upload gene-expression data and view Alzheimer’s Disease (AD) vs Control classification results.

![Alzheimer Research Classifier Dashboard](alzheimer-dashboard.webp)

### Dashboard Features
- **CSV Upload:** Upload gene-expression data with `Gene` and `Expression` columns.
- **Model Information:** View the expected number of genes and model ROC-AUC score.
- **Input Validation:** Check detected, matched, missing, and extra genes.
- **Prediction Visualization:** View AD vs Control prediction probabilities through a pie chart.
- **Model Prediction:** Display the final classification result.

**Live Demo:** https://alzheimer-gene-classifier.streamlit.app/

## ✨ Key Features

- Gene-expression data preprocessing
- Feature selection using SelectKBest
- Comparison of four machine learning algorithms
- Leave-One-Dataset-Out (LODO) validation
- Interactive Streamlit web application
- CSV-based gene-expression input
- AD and Control prediction probabilities

## 🧪 Model Performance

| Parameter | Value |
|---|---|
| Final Model | Logistic Regression |
| Total Input Features | 13,324 genes |
| Selected Features | 8,000 genes |
| Validation Strategy | Leave-One-Dataset-Out |
| Mean LODO ROC-AUC | 0.7645 |

### Algorithms Compared

1. Logistic Regression
2. Support Vector Machine (SVM)
3. K-Nearest Neighbors (KNN)
4. XGBoost

### Model Comparison

![Four Model ROC-AUC Comparison](nootebooks/Four_Models_ROC_AUC_Comparison.png)

## 📊 Exploratory Data Analysis

### Diagnosis Distribution

![Diagnosis Distribution](data/Diagnosis_Distribution_Three_Datasets.png)

### Combined Dataset PCA

![Combined PCA](data/Three_Datasets_Combined_PCA.png)

### Gene Expression Distribution

![Gene Expression Distribution](data/Gene_Expression_Distribution.png)

### AD vs Control Analysis

![AD Control Distribution](nootebooks/AD_Control_Sample_Distribution_Pie.png)

![AD Control Gene Expression](nootebooks/AD_Control_Gene_Expression_Boxplot.png)

## 🖥️ Application

The project includes a Streamlit web application that allows users to upload gene-expression data in CSV format and obtain research classification probabilities.

To launch the application:

```bash
streamlit run app.py
```

## 🛠️ Technology Stack

- Python
- NumPy
- Pandas
- Scikit-learn
- XGBoost
- Matplotlib
- Streamlit
- Joblib
- Jupyter Notebook

## 📁 Project Structure

```text
Alzheimer_Project/
│
├── app.py
├── requirements.txt
├── README.md
│
├── models/
│   └── alzheimer_research_classifier.pkl
│
├── data/
│   └── Visualization images
│
└── nootebooks/
    ├── 02_train_alzheimer_from_scratch.ipynb
    ├── Model evaluation plots
    └── Model comparison results
```

## 🚀 Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/sumankr62800-del/Early-Prediction-of-Alzheimer-Classiffication-model.git
```

### 2. Navigate to the project directory

```bash
cd Early-Prediction-of-Alzheimer-Classiffication-model
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

## 📚 Dataset Sources

The project uses publicly available gene-expression datasets from the NCBI Gene Expression Omnibus (GEO):

- GSE140829
- GSE63060
- GSE63061

Raw datasets are not included in this repository.

## ⚠️ Disclaimer

This project is intended strictly for educational and research purposes. It is not a clinically validated diagnostic system and must not be used for medical diagnosis or treatment decisions.

## 👨‍💻 Project Repository

[View the complete project on GitHub](https://github.com/sumankr62800-del/Early-Prediction-of-Alzheimer-Classiffication-model)
