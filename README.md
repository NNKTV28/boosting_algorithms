# Boosting Algorithms — Predicting Diabetes

## Overview
This project uses **Gradient Boosting** to predict diabetes, building on the [Decision Tree](https://github.com/NNKTV28/decision_tree) and [Random Forest](https://github.com/NNKTV28/random_forest) projects. Uses the same Pima Indians Diabetes Database with identical preprocessing.

## Dataset
- **Source:** National Institute of Diabetes and Digestive and Kidney Diseases
- **768 patients**, 8 features, 1 binary target (Outcome)
- Features: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age
- Preprocessing: zeros in Glucose, BloodPressure, SkinThickness, Insulin, BMI replaced with column medians

## Methodology
1. Decision Tree and Random Forest baselines retrained for comparison
2. Gradient Boosting baseline (100 trees, lr=0.1, depth=3)
3. AdaBoost comparison
4. Hyperparameter analysis:
   - **n_estimators** (25–500): performance vs overfitting tradeoff
   - **learning_rate** (0.01–0.5): lower rates generalize better
   - **max_depth** (1–10): shallow trees (2–3) work best for boosting
   - **learning_rate × n_estimators heatmap**: interaction analysis
5. **GridSearchCV** optimization (384 parameter combinations)
6. Comprehensive 3-model comparison with per-class analysis
7. Model saved with pickle

## Results
| Model | Train Acc | Test Acc | Test F1 | AUC-ROC |
|-------|-----------|----------|---------|---------|
| Decision Tree (optimized) | 0.7622 | 0.7143 | **0.6765** | 0.8049 |
| Random Forest (optimized) | 0.8436 | **0.7403** | 0.5833 | 0.8067 |
| **Gradient Boosting (optimized)** | 0.8339 | 0.7338 | 0.5773 | **0.8209** |

**Best Parameters:** learning_rate=0.05, max_depth=2, min_samples_leaf=3, n_estimators=100, subsample=0.8

## Key Findings
- **Gradient Boosting achieves the highest AUC-ROC** (0.8209), making it the best overall discriminator
- **Decision Tree has the best F1 score** (0.6765) thanks to class_weight=balanced, which gives it much higher sensitivity (85.2% vs ~52%)
- Boosting with shallow trees (depth=2) prevents overfitting while maintaining discrimination power
- Lower learning rate (0.05) with fewer trees (100) generalizes better than aggressive settings
- **Glucose** remains the dominant feature across all three models (52-54% in DT and GB, 39% in RF)

## Model Selection Guide
- **Best AUC-ROC (ranking):** Gradient Boosting — best at distinguishing diabetic from non-diabetic
- **Best sensitivity (screening):** Decision Tree — catches 85% of diabetic patients
- **Best accuracy:** Random Forest — highest overall correct predictions

## Project Structure
```
boosting_algorithms/
├── data/
│   ├── raw/diabetes.csv
│   ├── interim/
│   └── processed/
├── models/gradient_boosting_diabetes.pkl
├── src/
│   ├── explore.ipynb
│   └── app.py
├── requirements.txt
└── README.md
```

## Usage
```bash
pip install -r requirements.txt
python src/app.py
```
