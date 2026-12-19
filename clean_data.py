import pandas as pd

df = pd.read_csv('StudentsPerformance.csv')

print("Starting data cleaning and classification...")


df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_').str.replace('/', '_')


# 1.  total score
df['total_score'] = df['math_score'] + df['reading_score'] + df['writing_score']

# 2.  overall pass/fail (60 as passing threshold)
passing_score = 60
df['overall_pass'] = df.apply(lambda row: 'Pass' 
                              if (row['math_score'] >= passing_score and 
                                  row['reading_score'] >= passing_score and 
                                  row['writing_score'] >= passing_score) 
                              else 'Fail', axis=1)

# 3. Create performance level based on total score
def get_performance_level(total_score):
    if total_score >= 270:  # 90+ average
        return 'Excellent'
    elif total_score >= 240:  # 80+ average
        return 'Good'
    elif total_score >= 210:  # 70+ average
        return 'Average'
    elif total_score >= 180:  # 60+ average
        return 'Pass'
    else:
        return 'Fail'

df['performance_level'] = df['total_score'].apply(get_performance_level)


column_order = [
    'gender',
    'race_ethnicity',
    'parental_level_of_education',
    'lunch',
    'test_preparation_course',
    'math_score',
    'reading_score',
    'writing_score',
    'total_score',
    'overall_pass',
    'performance_level'
]

df = df[column_order]


output_filename = 'StudentsPerformance_Essential.csv'
df.to_csv(output_filename, index=False)

