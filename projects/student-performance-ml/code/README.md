# Student Performance — Comparing ML Models (CE377)

Predicts whether a student passes all three exams (each score ≥ 60) using only demographic features.

| File | Purpose |
|---|---|
| `clean_data.py` | Cleans the raw Kaggle CSV, adds `total_score`, `overall_pass`, `performance_level` → `StudentsPerformance_Essential.csv` |
| `eda_visuals.py` | Score distributions, gender × test-prep, parental-education plots (uses the raw `StudentsPerformance.csv`) |
| `correlation_analysis.py` | Correlation of each demographic feature with total score |
| `compare_models.py` | Trains & compares Logistic Regression, Random Forest, Gradient Boosting, XGBoost |
| `StudentsPerformance_Essential.csv` | Cleaned dataset (1,000 students) |

```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn
python compare_models.py
```

**Best model:** Logistic Regression — 70.0% accuracy, F1 0.784, ROC-AUC 0.710 (baseline 60.3%).

Raw data: "Students Performance in Exams" dataset (Kaggle).
Team: Mohammad Alnaimat, Ahmad AbuMailish.
