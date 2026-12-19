import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
import time

df = pd.read_csv('StudentsPerformance_Essential.csv')

# Prepare DEMOGRAPHIC features 
X = pd.DataFrame()
X['lunch'] = df['lunch'].map({'standard': 0, 'free/reduced': 1})
X['test_prep'] = df['test_preparation_course'].map({'none': 0, 'completed': 1})

# Parental education
edu_order = ["some high school", "high school", "some college", 
             "associate's degree", "bachelor's degree", "master's degree"]
edu_mapping = {edu: i for i, edu in enumerate(edu_order)}
X['parent_edu'] = df['parental_level_of_education'].map(edu_mapping)

X['gender'] = df['gender'].map({'female': 0, 'male': 1})

# Target
y = df['overall_pass'].map({'Pass': 1, 'Fail': 0})

print(f"Features: {list(X.columns)}")
print(f"Pass rate: {y.mean():.1%} | Baseline accuracy: {max(y.mean(), 1-y.mean()):.1%}")
print()

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression

models = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'XGBoost': XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss'),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
}

from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

results = []

print("TOP 4 MODELS COMPARISON:")
print("-"*70)
print(f"{'Model':20} {'Accuracy':10} {'F1-Score':10} {'ROC-AUC':10} {'Time(s)':10}")
print("-"*70)

for name, model in models.items():
    start_time = time.time()
    
    # Train
    model.fit(X_train, y_train)
    
    # Predict
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    train_time = time.time() - start_time
    
    results.append({
        'Model': name,
        'Accuracy': accuracy,
        'F1-Score': f1,
        'ROC-AUC': roc_auc,
        'Time': train_time
    })
    
    print(f"{name:20} {accuracy:.4f}     {f1:.4f}     {roc_auc:.4f}     {train_time:.4f}")

results_df = pd.DataFrame(results).sort_values('F1-Score', ascending=False)

print("\n" + "="*70)
print("RANKING (Best to Worst):")
print("="*70)

for i, row in results_df.iterrows():
    rank = i + 1
    print(f"{rank}. {row['Model']:20} - F1: {row['F1-Score']:.4f} | Acc: {row['Accuracy']:.4f} | AUC: {row['ROC-AUC']:.4f}")



best_model = results_df.iloc[0]
print(f"\n BEST: {best_model['Model']}")
print(f"   • F1-Score: {best_model['F1-Score']:.4f}")
print(f"   • Accuracy: {best_model['Accuracy']:.4f} ({best_model['Accuracy']*100:.1f}%)")
print(f"   • Baseline: {max(y.mean(), 1-y.mean()):.4f} ({max(y.mean(), 1-y.mean())*100:.1f}%)")
print(f"   • Improvement over baseline: {(best_model['Accuracy'] - max(y.mean(), 1-y.mean()))*100:.1f}%")

print("\n" + "="*70)
print("FEATURE IMPORTANCE (from best model):")
print("="*70)

best_model_name = best_model['Model']
if best_model_name == 'Random Forest':
    feature_imp = models['Random Forest'].feature_importances_
elif best_model_name == 'XGBoost':
    feature_imp = models['XGBoost'].feature_importances_
elif best_model_name == 'Gradient Boosting':
    feature_imp = models['Gradient Boosting'].feature_importances_
elif best_model_name == 'Logistic Regression':
    feature_imp = abs(models['Logistic Regression'].coef_[0])
    feature_imp = feature_imp / feature_imp.sum()  # Normalize

importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': feature_imp
}).sort_values('Importance', ascending=False)

for _, row in importance_df.iterrows():
    print(f"  {row['Feature']:15}: {row['Importance']:.3f}")

