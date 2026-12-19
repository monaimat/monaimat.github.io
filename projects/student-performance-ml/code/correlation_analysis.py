import pandas as pd
import numpy as np


df = pd.read_csv('StudentsPerformance_Essential.csv')

print("="*60)
print(" CORRELATION TEST")
print("="*60)

if 'total_score' not in df.columns:
    df['total_score'] = df['math_score'] + df['reading_score'] + df['writing_score']
    print("Created total_score column")

# 1. Correlation with numerical features
print("\n1. Correlation with Total Score:")
print("-"*40)

correlations = {}
features_to_check = []

#2. Check which categorical features exist
for col in ['gender', 'test_preparation_course', 'parental_level_of_education', 
            'lunch', 'race_ethnicity']:
    if col in df.columns:
        features_to_check.append(col)
        # Quick encoding
        encoded = pd.factorize(df[col])[0]
        correlations[col] = np.corrcoef(encoded, df['total_score'])[0,1]

#3. Print correlations
for col in features_to_check:
    if col in correlations:
        print(f"{col:30}: {correlations[col]:.3f}")

# 4. Most predictive feature check
print("\n4. Feature Predictive Power Ranking:")
print("-"*40)
if correlations:
    sorted_corr = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)
    for col, corr in sorted_corr:
        direction = "positive" if corr > 0 else "negative"
        print(f"{col:30}: {abs(corr):.3f} ({direction} correlation)")