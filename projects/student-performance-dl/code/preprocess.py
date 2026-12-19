# preprocess_demographic_data.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle

def preprocess_demographic_data(csv_path='StudentsPerformance_Essential.csv', 
                                test_size=0.2, random_state=42):
    """
    Preprocess demographic data for Pass/Fail prediction
    Only uses demographic features, no test scores
    """
    
    print("="*60)
    print("DEMOGRAPHIC DATA PREPROCESSING")
    print("="*60)
    
    # 1. LOAD DATA
    df = pd.read_csv(csv_path)
    print(f" Loaded dataset: {df.shape[0]} samples, {df.shape[1]} features")
    
    demographic_features = [
        'gender',
        'race_ethnicity', 
        'parental_level_of_education',
        'lunch',
        'test_preparation_course'
    ]
    
    target = 'overall_pass'
    
    X = df[demographic_features].copy()
    y = df[target].copy()
    
    print(f"\n Selected {len(demographic_features)} demographic features:")
    for feat in demographic_features:
        unique_vals = X[feat].nunique()
        print(f"   • {feat}: {unique_vals} unique values")
    

    y_encoded = y.map({'Pass': 1, 'Fail': 0})
    print(f"\n Target distribution:")
    print(f"   Pass: {(y_encoded == 1).sum()} samples ({(y_encoded == 1).mean()*100:.1f}%)")
    print(f"   Fail: {(y_encoded == 0).sum()} samples ({(y_encoded == 0).mean()*100:.1f}%)")
    
    print(f"\n Preparing categorical data for embedding layers...")
    
    label_encoders = {}
    X_encoded = X.copy()
    
    for feature in demographic_features:
        le = LabelEncoder()
        X_encoded[feature] = le.fit_transform(X[feature])
        label_encoders[feature] = le
        
        print(f"\n   {feature}:")
        for val, code in zip(le.classes_, le.transform(le.classes_)):
            print(f"     '{val}' → {code}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y_encoded, 
        test_size=test_size, 
        random_state=random_state,
        stratify=y_encoded
    )
    
    print(f"\n Data split:")
    print(f"   Training set: {X_train.shape[0]} samples")
    print(f"   Testing set:  {X_test.shape[0]} samples")
    
    print(f"\nCalculating embedding dimensions...")
    embedding_info = {}
    
    for feature in demographic_features:
        n_unique = X[feature].nunique()
        embedding_dim = min(50, max(2, (n_unique + 1) // 2))
        
        embedding_info[feature] = {
            'vocab_size': n_unique + 1,
            'embedding_dim': embedding_dim,
            'original_values': X[feature].unique().tolist()
        }
        
        print(f"   {feature}: {n_unique} categories → embedding_dim = {embedding_dim}")
    
    X_train_list = [X_train[feature].values for feature in demographic_features]
    X_test_list = [X_test[feature].values for feature in demographic_features]
    
    preprocessed_data = {
        'X_train': X_train_list,
        'X_test': X_test_list,
        'y_train': y_train.values,
        'y_test': y_test.values,
        'demographic_features': demographic_features,
        'label_encoders': label_encoders,
        'embedding_info': embedding_info,
        'feature_cardinalities': {feat: X[feat].nunique() for feat in demographic_features}
    }
    
    with open('preprocessed_demographic_data.pkl', 'wb') as f:
        pickle.dump(preprocessed_data, f)
    
    print(f"\n Saved preprocessed data to 'preprocessed_demographic_data.pkl'")
    
    # 9. DATA SUMMARY
    print(f"\n" + "="*60)
    print("PREPROCESSING COMPLETE - DATA SUMMARY")
    print("="*60)
    
    print(f"\n Final data shape:")
    print(f"   X_train: {len(X_train_list)} features, each with {len(X_train_list[0])} samples")
    print(f"   X_test:  {len(X_test_list)} features, each with {len(X_test_list[0])} samples")
    print(f"   y_train: {len(y_train)} samples")
    print(f"   y_test:  {len(y_test)} samples")
    
    print(f"\n Class balance in splits:")
    print(f"   Train - Pass: {(y_train == 1).mean()*100:.1f}%, Fail: {(y_train == 0).mean()*100:.1f}%")
    print(f"   Test  - Pass: {(y_test == 1).mean()*100:.1f}%, Fail: {(y_test == 0).mean()*100:.1f}%")
    
        
    return preprocessed_data

if __name__ == "__main__":
    preprocessed_data = preprocess_demographic_data()