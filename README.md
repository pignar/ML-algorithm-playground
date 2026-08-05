# ML Algorithm Playground

A hands-on portfolio project comparing classical machine learning algorithms across multiclass classification, binary classification, regression, and clustering tasks.

## Overview

This repository contains four self-contained Jupyter notebook case studies built with Python, pandas, NumPy, Matplotlib, SciPy, and scikit-learn.

Each notebook follows a complete analytical workflow:

1. load or generate the dataset;
2. inspect data quality and distributions;
3. define a reproducible evaluation strategy;
4. build preprocessing and modelling pipelines;
5. compare multiple algorithms;
6. interpret metrics, errors, and model limitations;
7. summarize the main technical lessons.

The goal is not to maximize a single score. The project focuses on understanding why algorithms behave differently, how preprocessing affects them, and how evaluation choices influence the conclusions.

## Motivation

This project was created to move from machine learning coursework to practical, reproducible analysis.

It demonstrates the ability to:

* organize a clean GitHub repository;
* work with Jupyter notebooks and Python virtual environments;
* perform exploratory data analysis;
* build leakage-safe scikit-learn pipelines;
* compare classical machine learning models using appropriate metrics;
* investigate overfitting, dimensionality reduction, threshold selection, and feature importance;
* communicate results and limitations clearly.

It is an educational and portfolio project rather than a production machine learning system.

## Repository Structure

```text
ML-algorithm-playground/
│
├── notebooks/
│   ├── 01_wine_classification.ipynb
│   ├── 02_breast_cancer_classification.ipynb
│   ├── 03_california_housing_regression.ipynb
│   └── 04_clustering_analysis.ipynb
│
├── data/
│   ├── raw/
│   └── processed/
│
├── reports/
│   └── figures/
│
├── src/
│
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

The datasets used in the supervised-learning notebooks are loaded directly through scikit-learn. The clustering dataset is generated inside its notebook. The remaining directories provide space for future reusable code, external data, and exported figures.

## Case Studies

| Notebook                                                                          | Task                      | Dataset                                     | Main focus                                                                                          |
| --------------------------------------------------------------------------------- | ------------------------- | ------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| [Wine Classification](notebooks/01_wine_classification.ipynb)                     | Multiclass classification | Wine dataset                                | Scaling, stratified cross-validation, model comparison, macro metrics, and overfitting              |
| [Breast Cancer Classification](notebooks/02_breast_cancer_classification.ipynb)   | Binary classification     | Breast Cancer Wisconsin dataset             | Recall, false negatives, ROC-AUC, PCA, confusion matrices, and decision-threshold analysis          |
| [California Housing Regression](notebooks/03_california_housing_regression.ipynb) | Regression                | California Housing dataset                  | Linear and tree-based models, PCA, hyperparameter tuning, residual analysis, and feature importance |
| [Clustering Analysis](notebooks/04_clustering_analysis.ipynb)                     | Unsupervised learning     | Synthetic moons, compact cluster, and noise | K-Means, DBSCAN, hierarchical clustering, internal metrics, scaling, and cluster geometry           |

## Algorithms Compared

### Classification

* Logistic Regression
* K-Nearest Neighbors
* Decision Tree
* Random Forest
* Support Vector Machine

### Regression

* Dummy Regressor
* Linear Regression
* Ridge Regression
* Lasso Regression
* Random Forest Regressor
* Gradient Boosting Regressor

### Clustering

* K-Means
* DBSCAN
* Agglomerative Clustering

  * single linkage
  * complete linkage
  * average linkage
  * Ward linkage

### Supporting techniques

* train-test splitting;
* stratified and standard K-fold cross-validation;
* scikit-learn pipelines;
* feature standardization;
* Principal Component Analysis;
* randomized hyperparameter search;
* confusion matrices and ROC curves;
* decision-threshold analysis;
* residual and prediction-error analysis;
* tree-based and permutation feature importance;
* elbow method, silhouette score, Adjusted Rand Index, and dendrograms.

## Key Results

Results from different tasks are not directly comparable, but each case study produced a clear technical conclusion.

### Wine Classification

Support Vector Machine achieved the strongest cross-validation performance:

* mean validation macro F1-score: **0.986 ± 0.017**;
* test accuracy: **0.972**;
* test macro F1-score: **0.971**;
* correctly classified observations: **35 out of 36**.

Logistic Regression and Random Forest produced similarly strong validation results, while the unrestricted Decision Tree showed the clearest overfitting.

### Breast Cancer Classification

Logistic Regression provided the best overall balance between performance, stability, and interpretability.

Using the recall-oriented threshold selected from out-of-fold training predictions, the independent test results were:

* accuracy: **0.982**;
* precision: **0.976**;
* malignant-class recall: **0.976**;
* specificity: **0.986**;
* F1-score: **0.976**;
* ROC-AUC: **0.996**.

PCA reduced the original 30 features to 10 components while retaining at least 95% of the variance, but it did not provide a decisive predictive advantage. The threshold analysis is educational and must not be interpreted as a clinically validated decision rule.

### California Housing Regression

The tuned Gradient Boosting model achieved the best balance between validation performance and generalization:

* cross-validation MAE: approximately **$32,200**;
* cross-validation RMSE: approximately **$47,800**;
* cross-validation R²: **0.829**;
* test MAE: approximately **$32,100**;
* test RMSE: approximately **$47,700**;
* test R²: **0.826**.

PCA reduced the feature space from eight variables to six components but worsened every evaluated model. Error analysis showed that the largest mistakes were more common for expensive areas, capped target values, and unusually small census block groups.

### Clustering Analysis

DBSCAN produced the most meaningful geometric partition for the synthetic dataset:

* detected clusters: **3**;
* observations labelled as noise: **28**;
* post-hoc Adjusted Rand Index: **0.9796**.

K-Means obtained a higher silhouette score than DBSCAN, despite failing to recover the two non-convex moon structures correctly. This demonstrated that internal clustering metrics can favour compact partitions that do not match the most meaningful underlying geometry.

## Key Lessons Learned

* Preprocessing should be fitted inside model pipelines to prevent data leakage.
* Training performance alone is not sufficient; validation performance and training-validation gaps are essential for identifying overfitting.
* Accuracy can hide important error asymmetries, especially when false negatives and false positives have different consequences.
* A decision threshold is part of the model-evaluation strategy and should be selected without using the final test set.
* Retaining most of the input variance with PCA does not guarantee that predictive information will be preserved.
* Tree ensembles can improve generalization over a single Decision Tree, but they may still overfit.
* Feature importance depends on the selected method and does not imply causality.
* Clustering metrics encode geometric assumptions and should be interpreted together with visual inspection and domain knowledge.
* Feature scaling can substantially alter distance-based models and should be justified rather than applied mechanically.

## Installation

The notebooks were developed using Python 3.13.

Clone the repository:

```bash
git clone https://github.com/pignar/ML-algorithm-playground.git
cd ML-algorithm-playground
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

Install the required packages:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Usage

Start Jupyter from the repository root:

```bash
jupyter notebook
```

Alternatively:

```bash
jupyter lab
```

Open the notebooks from the `notebooks/` directory and run them in numerical order.

The California Housing dataset is downloaded by scikit-learn the first time it is used. An internet connection may therefore be required during the first execution of that notebook.

Each notebook is self-contained and can also be run independently.

## Limitations

* The Wine and Breast Cancer datasets are small, curated educational datasets.
* The breast cancer analysis is not a medical device and has no clinical validity.
* The California Housing target is capped near $500,000, limiting the interpretation of high-value predictions.
* The California Housing random split does not measure generalization to completely separate geographical regions.
* The clustering dataset is synthetic, two-dimensional, and intentionally designed to make algorithm behaviour visible.
* Most classification models use baseline hyperparameters rather than exhaustive optimization.
* The repository focuses on analytical notebooks and does not include deployment code, automated tests, or a production data pipeline.
* Results are tied to the selected random seeds, data splits, and package versions.

## Future Improvements

* move reusable evaluation and plotting logic into the `src/` directory;
* add repeated or nested cross-validation for more robust model comparisons;
* investigate probability calibration and additional threshold-selection criteria;
* apply spatial validation strategies to the California Housing case study;
* evaluate clustering stability through resampling;
* extend the clustering workflow to a higher-dimensional real-world dataset;
* export selected figures and summary tables into the `reports/` directory;
* add lightweight automated checks for notebook execution and code quality.

## License

This project is released under the [MIT License](LICENSE).
