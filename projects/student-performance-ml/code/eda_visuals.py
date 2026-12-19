import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

df = pd.read_csv('StudentsPerformance.csv')


fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Distribution of Student Scores by Subject', fontsize=16, fontweight='bold')

subjects = ['math score', 'reading score', 'writing score']

for idx, subject in enumerate(subjects):
    # histogram with KDE
    sns.histplot(data=df, x=subject, kde=True, ax=axes[idx], bins=20, alpha=0.7)
    
    #  mean and median lines
    mean_val = df[subject].mean()
    median_val = df[subject].median()
    
    axes[idx].axvline(mean_val, color='red', linestyle='--', linewidth=2, 
                     label=f'Mean: {mean_val:.1f}')
    axes[idx].axvline(median_val, color='green', linestyle='--', linewidth=2,
                     label=f'Median: {median_val:.1f}')
    
    axes[idx].set_title(subject.title(), fontsize=14, fontweight='bold')
    axes[idx].set_xlabel('Score')
    axes[idx].set_ylabel('Number of Students')
    axes[idx].legend(loc='upper left')

plt.tight_layout()
plt.savefig('1_score_distributions.png', dpi=100, bbox_inches='tight')
plt.show()

# melted dataframe for easier plotting

melted_df = df.melt(id_vars=['gender', 'test preparation course'],
                    value_vars=['math score', 'reading score', 'writing score'],
                    var_name='subject', value_name='score')

melted_df['subject'] = melted_df['subject'].str.replace(' score', '').str.title()

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Score Comparison by Gender and Test Preparation', fontsize=16, fontweight='bold')

subjects_display = ['Math', 'Reading', 'Writing']

for idx, subject in enumerate(subjects_display):
    subject_data = melted_df[melted_df['subject'] == subject]
    
    # Create grouped bar plot
    sns.barplot(data=subject_data, x='gender', y='score', 
                hue='test preparation course', ax=axes[idx], ci=None,
                order=['male', 'female'])
    
    axes[idx].set_title(f'{subject} Scores', fontsize=14, fontweight='bold')
    axes[idx].set_xlabel('Gender')
    axes[idx].set_ylabel('Average Score')
    
    if idx == 0:
        axes[idx].legend(title='Test Prep Course', loc='upper left')
    else:
        axes[idx].get_legend().remove()

plt.tight_layout()
plt.savefig('2_gender_testprep_comparison.png', dpi=100, bbox_inches='tight')
plt.show()

print("3. Creating parental education impact plot...")

# Define education level order
edu_order = ["some high school", "high school", "some college", 
             "associate's degree", "bachelor's degree", "master's degree"]

# Calculate average scores for each subject by parental education
edu_performance = df.groupby('parental level of education')[['math score', 'reading score', 'writing score']].mean()

edu_performance = edu_performance.reindex(edu_order)

plt.figure(figsize=(14, 7))

# Create grouped bar plot
bar_width = 0.2
x = np.arange(len(edu_order))

colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

# Plot each subject
for i, (subject, color) in enumerate(zip(['math score', 'reading score', 'writing score'], colors)):
    display_name = subject.replace(' score', '').title()
    plt.bar(x + i*bar_width, edu_performance[subject], 
            width=bar_width, label=display_name, color=color)

plt.title('Impact of Parental Education Level on Student Performance', 
          fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Parental Education Level', fontsize=12, fontweight='bold')
plt.ylabel('Average Score', fontsize=12, fontweight='bold')
plt.xticks(x + bar_width, edu_order, rotation=45, ha='right')
plt.legend(loc='upper left')
plt.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('3_parental_education_impact.png', dpi=100, bbox_inches='tight')
plt.show()



