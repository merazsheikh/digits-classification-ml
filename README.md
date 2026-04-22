# Multiclass Handwritten Digit Classification — Classical ML Comparison

Comparative study of 8 classical machine learning algorithms on the scikit-learn Digits dataset — 10-class handwritten digit recognition, ~1,800 samples of 8×8 grayscale images.

## Context

Completed as coursework for Kingston University's MSc Data Science programme (CI7521 Machine Learning, Assignment 1).

- **Part I (notebook)** — Group work: Meraz Jalaluddin Sheikh, Hasnain Umar, Daniel Fernandes.
- **Part II (individual report)** — My 3-page individual analysis and discussion.

**My contribution:** Worked across all phases with the group — data preprocessing, model implementation, hyperparameter tuning, evaluation, and report writing. Collaborated on model comparison and findings.

## Methods compared

| # | Method | With LDA? |
|---|--------|-----------|
| 1 | Logistic Regression | — |
| 2 | Logistic Regression | ✓ |
| 3 | Support Vector Machine | — |
| 4 | Support Vector Machine | ✓ |
| 5 | K-Nearest Neighbors | — |
| 6 | Decision Tree | — |
| 7 | Random Forest | — |
| 8 | Gaussian Naive Bayes | — |

## Pipeline

1. StandardScaler preprocessing
2. 80/20 train-test split
3. Default model training → baseline metrics
4. GridSearchCV hyperparameter tuning → tuned metrics
5. Evaluation: accuracy, balanced accuracy, precision, recall, F1, macro-averaged ROC-AUC
6. Confusion matrices and learning curves for diagnostics

## Key findings

- **KNN won** — 98.33% accuracy after tuning (Manhattan distance, k=3, distance-weighted). Up from 96.39% default.
- **Gaussian Naive Bayes had the largest tuning gain** — 74.17% → 88.61%. The `var_smoothing` parameter compensates for violated Gaussian assumptions on pixel-intensity features.
- **Logistic Regression and Random Forest were already near-optimal** — tuning added <0.5 pp. When a model is already well-regularized or ensemble-averaged, grid search has little room to improve things.
- **All strong models reached AUC ≈ 1.00** — the dataset is genuinely easy (low-dimensional, clean, class-balanced). On MNIST at full resolution or noisier datasets, the separations would narrow.

## Files

- `notebook.ipynb` — full group submission with all 8 classifiers, tuning, and evaluation
- `individual-report.pdf` — my 3-page methodology and discussion (Part II)

## Tech

Python · Scikit-learn · Pandas · NumPy · Matplotlib · Seaborn · GridSearchCV