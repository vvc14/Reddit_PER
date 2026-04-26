
import pandas as pd
import numpy as np
import os
import time
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, KFold
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings('ignore')

def main():
    print("--- Experiment: Optimizing PCA Components ---")
    
    # Paths
    DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
    TRAIN_PATH = os.path.join(DATA_DIR, 'train.csv')
    
    # 1. Load Data
    print("Loading data...")
    try:
        train = pd.read_csv(TRAIN_PATH, engine='python', on_bad_lines='skip').fillna('')
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # 2. Text Preprocessing (Minimal)
    print("Preprocessing text...")
    train['text_clean'] = train['title'] + " " + train['body']
    
    # Using default device (GPU if available) for maximum speed since DeBERTa is stopped
    print("Generating MiniLM Embeddings (Device: Auto)...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Standardize normalize_embeddings=True as per current pipeline
    embeddings = model.encode(train['text_clean'].tolist(), show_progress_bar=True, normalize_embeddings=True)
    
    y = np.log1p(train['score'].values)
    
    # 4. Sweep Components
    components_to_test = [32, 64, 128, 256]
    results = {}
    
    print("\n--- Starting Sweep ---")
    print(f"{'Components':<15} | {'Val MAE':<15} | {'Time (s)':<10}")
    print("-" * 45)
    
    for n in components_to_test:
        start_time = time.time()
        
        # PCA
        # Note: If n > 384, PCA will cap at 384. But MiniLM is 384.
        pca = PCA(n_components=n, random_state=42)
        X_pca = pca.fit_transform(embeddings)
        
        # Scaling (StandardScaler on PCA features helps LGBM slightly, sometimes)
        # Using raw PCA is usually fine for Trees, but consistent with pipeline
        # Our pipeline doesn't scale PCA output explicitly in preprocess.py, 
        # but train_ensemble.py scales ALL meta features. We should replicate that.
        scaler = StandardScaler()
        X_pca = scaler.fit_transform(X_pca)
        
        # Split (Same seed as always)
        X_tr, X_val, y_tr, y_val = train_test_split(X_pca, y, test_size=0.2, random_state=42)
        y_val_orig = np.expm1(y_val)
        
        # Train LightGBM (Fast settings for benchmarking)
        lgbm = LGBMRegressor(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )
        lgbm.fit(X_tr, y_tr)
        
        # Predict
        pred = np.expm1(lgbm.predict(X_val))
        mae = mean_absolute_error(y_val_orig, pred)
        
        elapsed = time.time() - start_time
        print(f"{n:<15} | {mae:.4f}          | {elapsed:.1f}s")
        results[n] = mae

    print("\n--- Summary ---")
    best_n = min(results, key=results.get)
    print(f"Best n_components: {best_n} (MAE: {results[best_n]:.4f})")
    
    baseline_mae = results.get(32, 9999)
    improvement = baseline_mae - results[best_n]
    print(f"Improvement over V7 Baseline (32): {improvement:.4f} points")

if __name__ == "__main__":
    main()
