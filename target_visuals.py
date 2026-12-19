#!/usr/bin/env python3
"""
Data Visualization Script for Deep Learning Project
Creates essential visualizations for model development
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

df = pd.read_csv('StudentsPerformance_Essential.csv')

plt.figure(figsize=(12, 10))

df_encoded = df.copy()
label_encoders = {}

for column in ['gender', 'race_ethnicity', 'parental_level_of_education', 
               'lunch', 'test_preparation_course', 'overall_pass', 'performance_level']:
    le = LabelEncoder()
    df_encoded[column] = le.fit_transform(df[column])
    label_encoders[column] = le

corr_matrix = df_encoded.corr()

mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='coolwarm', 
            center=0, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
plt.title('Feature Correlation Heatmap (Crucial for Feature Selection)', 
          fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

pass_counts = df['overall_pass'].value_counts()
colors = ['#FF6B6B', '#4ECDC4']
axes[0].pie(pass_counts.values, labels=pass_counts.index, autopct='%1.1f%%', 
           colors=colors, startangle=90, wedgeprops={'edgecolor': 'black'})
axes[0].set_title('Overall Pass/Fail Distribution\n(Class Balance Check)', 
                 fontsize=14, fontweight='bold')

performance_counts = df['performance_level'].value_counts().sort_index()
sns.barplot(x=performance_counts.index, y=performance_counts.values, ax=axes[1], 
            palette='viridis', edgecolor='black')
axes[1].set_title('Performance Level Distribution\n(Multi-class Target)', 
                 fontsize=14, fontweight='bold')
axes[1].set_xlabel('Performance Level')
axes[1].set_ylabel('Count')
axes[1].tick_params(axis='x', rotation=45)

for i, v in enumerate(performance_counts.values):
    axes[1].text(i, v + 5, str(v), ha='center', fontweight='bold')

plt.suptitle('Target Variable Distribution Analysis', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('class_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

print("="*80)
print("DATA INSIGHTS FOR DEEP LEARNING PREPARATION")
print("="*80)

print("\nDATASET SHAPE:", df.shape)
print(f"   Samples: {df.shape[0]}, Features: {df.shape[1]}")

print("\nTARGET VARIABLES:")
print(f"   Overall Pass Rate: {(df['overall_pass'] == 'Pass').mean()*100:.1f}%")
print(f"   Performance Level Distribution:")
for level, count in df['performance_level'].value_counts().sort_index().items():
    print(f"     {level}: {count} samples ({count/len(df)*100:.1f}%)")

print("\nFEATURE CORRELATIONS WITH MATH SCORE (Target):")
correlations = df_encoded.corr()['math_score'].sort_values(ascending=False)
for feature, corr in correlations.items():
    if feature != 'math_score' and abs(corr) > 0.1:
        print(f"   {feature}: {corr:.3f}")

print("\nCLASS IMBALANCE ASSESSMENT:")
print(f"   Pass/Fail Ratio: {pass_counts['Pass']/pass_counts['Fail']:.2f}:1")
if not (0.8 < pass_counts['Pass']/pass_counts['Fail'] < 1.2):
    print("   Imbalanced dataset detected - class weighting recommended")
else:
    print("   Dataset is balanced")