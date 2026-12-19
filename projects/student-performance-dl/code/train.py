import pickle
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
from sklearn.utils.class_weight import compute_class_weight
import random
import os

SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
os.environ['TF_DETERMINISTIC_OPS'] = '1'
os.environ['TF_CUDNN_DETERMINISTIC'] = '1'

def load_preprocessed_data():
    with open('preprocessed_demographic_data.pkl', 'rb') as f:
        data = pickle.load(f)
    
    print("Loaded preprocessed data")
    print(f"Features: {data['demographic_features']}")
    print(f"Training samples: {len(data['y_train'])}")
    print(f"Testing samples: {len(data['y_test'])}")
    
    return data

def calculate_class_weights(y_train):
    class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    class_weight_dict = {0: class_weights[0], 1: class_weights[1]}
    
    print(f"Class weights - Fail: {class_weight_dict[0]:.3f}, Pass: {class_weight_dict[1]:.3f}")
    
    return class_weight_dict

def create_simple_model(embedding_info, feature_names):
    print("="*60)
    print("BUILDING MODEL")
    print("="*60)
    
    inputs = []
    embeddings = []
    
    print(f"Creating {len(feature_names)} embedding layers:")
    
    for feature in feature_names:
        vocab_size = embedding_info[feature]['vocab_size']
        embedding_dim = embedding_info[feature]['embedding_dim']
        
        input_layer = layers.Input(shape=(1,), name=f'{feature}_input')
        inputs.append(input_layer)
        
        embedding = layers.Embedding(input_dim=vocab_size, output_dim=embedding_dim, name=f'{feature}_embedding')(input_layer)
        embedding_flat = layers.Flatten()(embedding)
        embeddings.append(embedding_flat)
        
        print(f"{feature}: vocab={vocab_size}, emb_dim={embedding_dim}")
    
    concatenated = layers.Concatenate()(embeddings)
    
    x = layers.Dense(64, activation='relu')(concatenated)
    x = layers.Dropout(0.4)(x)
    x = layers.BatchNormalization()(x)
    
    x = layers.Dense(32, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    
    x = layers.Dense(16, activation='relu')(x)
    
    output = layers.Dense(1, activation='sigmoid')(x)
    
    model = models.Model(inputs=inputs, outputs=output)
    
    model.compile(
        optimizer=optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', 'Precision', 'Recall', 'AUC']
    )
    
    print(f"Model created with {model.count_params():,} parameters")
    return model

def train_model(model, X_train_list, y_train, X_test_list, y_test, class_weight_dict):
    print("="*60)
    print("TRAINING MODEL")
    print("="*60)
    
    callbacks_list = [
        callbacks.EarlyStopping(monitor='val_auc', mode='max', patience=15, restore_best_weights=True, verbose=1),
        callbacks.ModelCheckpoint('best_model.keras', monitor='val_auc', mode='max', save_best_only=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=8, min_lr=1e-6, verbose=1)
    ]
    
    print("Starting training...")
    history = model.fit(
        X_train_list,
        y_train,
        validation_data=(X_test_list, y_test),
        epochs=50,
        batch_size=32,
        callbacks=callbacks_list,
        class_weight=class_weight_dict,
        verbose=1
    )
    
    model = models.load_model('best_model.keras')
    print("Loaded best model")
    
    return model, history

def find_optimal_threshold(model, X_test_list, y_test):
    print("="*60)
    print("FINDING OPTIMAL THRESHOLD")
    print("="*60)
    
    y_pred_proba = model.predict(X_test_list, verbose=0).flatten()
    
    thresholds = np.arange(0.3, 0.8, 0.05)
    best_threshold = 0.5
    best_f1 = 0
    
    print("Testing thresholds:")
    print("Thresh | Acc | Prec | Recall | F1")
    print("-"*40)
    
    for threshold in thresholds:
        y_pred = (y_pred_proba > threshold).astype(int)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        print(f"{threshold:.2f} | {accuracy:.3f} | {precision:.3f} | {recall:.3f} | {f1:.3f}")
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    print(f"Optimal threshold: {best_threshold:.2f}, F1: {best_f1:.3f}")
    
    return best_threshold, y_pred_proba

def evaluate_model(model, X_test_list, y_test, threshold=0.5):
    print(f"="*60)
    print(f"EVALUATION (Threshold = {threshold})")
    print("="*60)
    
    y_pred_proba = model.predict(X_test_list, verbose=0).flatten()
    y_pred = (y_pred_proba > threshold).astype(int)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_pred_proba)
    
    print(f"Performance:")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"AUC-ROC:   {auc:.4f}")
    
    print(f"Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Fail', 'Pass'], zero_division=0))
    
    print(f"Prediction Distribution:")
    print(f"Avg probability: {y_pred_proba.mean():.3f}")
    print(f"Std: {y_pred_proba.std():.3f}")
    print(f"Predict Pass: {y_pred.sum()} ({y_pred.sum()/len(y_pred)*100:.1f}%)")
    print(f"Predict Fail: {len(y_pred)-y_pred.sum()} ({(len(y_pred)-y_pred.sum())/len(y_pred)*100:.1f}%)")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'threshold': threshold
    }

def main():
    print("="*60)
    print("DEMOGRAPHIC PASS/FAIL PREDICTION")
    print("="*60)
    
    data = load_preprocessed_data()
    
    class_weight_dict = calculate_class_weights(data['y_train'])
    
    model = create_simple_model(data['embedding_info'], data['demographic_features'])
    
    model, history = train_model(
        model,
        data['X_train'],
        data['y_train'],
        data['X_test'],
        data['y_test'],
        class_weight_dict
    )
    
    best_threshold, y_pred_proba = find_optimal_threshold(
        model,
        data['X_test'],
        data['y_test']
    )
    
    results = evaluate_model(
        model,
        data['X_test'],
        data['y_test'],
        best_threshold
    )
    
    with open('model_results.pkl', 'wb') as f:
        pickle.dump({
            'model': model,
            'results': results,
            'threshold': best_threshold,
            'features': data['demographic_features']
        }, f)
    
    print("="*60)
    print("FINAL RESULTS")
    print("="*60)
    print(f"Using only demographics:")
    print(f"Accuracy:  {results['accuracy']:.3f}")
    print(f"Precision: {results['precision']:.3f}")
    print(f"Recall:    {results['recall']:.3f}")
    print(f"F1-Score:  {results['f1']:.3f}")
    print(f"Threshold: {best_threshold:.2f}")
    print(f"Process complete! Model saved as 'best_model.keras'")
    
    return model, results, best_threshold

if __name__ == "__main__":
    model, results, threshold = main()