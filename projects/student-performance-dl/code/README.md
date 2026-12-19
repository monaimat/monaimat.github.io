# Student Outcome Prediction with Embeddings (CE561)

Keras network with one embedding layer per categorical demographic feature, predicting pass/fail.

| File | Purpose |
|---|---|
| `preprocess.py` | Label-encodes features, sizes embeddings, stratified split → `preprocessed_demographic_data.pkl` |
| `train.py` | Builds & trains the model (class weights, AUC early stopping), tunes the decision threshold, evaluates |
| `target_visuals.py` | Correlation heatmap and class-balance charts |
| `best_model.keras` | Trained model from our run |
| `StudentsPerformance_Essential.csv` | Cleaned dataset |

```bash
pip install tensorflow scikit-learn pandas numpy matplotlib seaborn
python preprocess.py
python train.py
```

**Results:** accuracy 0.672 · precision 0.684 · recall 0.872 · F1 0.767 · ROC-AUC 0.704 · threshold 0.45.

Team: Mohammad Alnaimat, Ahmad AbuMailish.
