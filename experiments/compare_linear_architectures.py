
import pandas as pd
import numpy as np
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split, KFold
from scipy.sparse import hstack

def main():
    print("--- Experiment: Comparing Advanced Linear Architectures ---")
    
    # Paths (Relative to experiments folder)
    DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
    TRAIN_PATH = os.path.join(DATA_DIR, 'train_processed.csv')
    
    if not os.path.exists(TRAIN_PATH):
        print(f"Error: Data not found at {TRAIN_PATH}")
        return

    # Load Data
    print("Loading data...")
    train = pd.read_csv(TRAIN_PATH)
    
    # Handle formatting
    train['text_clean'] = train['text_clean'].fillna("").astype(str)
    
    # Target (Log Transform to handle skew/MAE)
    y_train_log = np.log1p(train['score'].values)
    train['target_log'] = y_train_log

    # --- Feature Engineering ---

    # 1. Smoothed Target Encoding (K-Fold OOF)
    print("1. Target Encoding (Leak-Proof OOF)...")
    global_mean = np.mean(y_train_log)
    train['domain_encoded'] = np.nan
    
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    m = 10 
    
    for tr_idx, val_idx in kf.split(train):
        X_tr_fold, X_val_fold = train.iloc[tr_idx], train.iloc[val_idx]
        agg = X_tr_fold.groupby('domain_name')['target_log'].agg(['count', 'mean'])
        counts = agg['count']
        means = agg['mean']
        smooth = (counts * means + m * global_mean) / (counts + m)
        map_dict = smooth.to_dict()
        train.loc[val_idx, 'domain_encoded'] = X_val_fold['domain_name'].map(map_dict).fillna(global_mean)
    
    # Fill remaining NaNs (rare)
    train['domain_encoded'] = train['domain_encoded'].fillna(global_mean)

    # 2. Vectorization
    print("2. Vectorizing Text (Words + Chars)...")
    # Word n-grams
    word_vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), max_features=25000, stop_words='english')
    X_train_word = word_vec.fit_transform(train['text_clean'])
    
    # Char n-grams
    char_vec = TfidfVectorizer(sublinear_tf=True, analyzer='char', ngram_range=(2, 4), max_features=15000)
    X_train_char = char_vec.fit_transform(train['text_clean'])
    
    X_train_text = hstack([X_train_word, X_train_char])
    print(f"   Feature Space: {X_train_text.shape[1]} sparse features")

    # 3. Meta Features
    meta_cols = [
        'id_trend_norm', 'domain_encoded', 
        'sentiment_compound', 'sentiment_neg', 'sentiment_pos',
        'body_len', 'word_count', 'num_special_chars', 'num_tickers', 'title_len',
        'num_paragraphs', 'num_exclaim', 'num_question', 'has_url'
    ]
    # Add PCA columns if they exist
    pca_cols = [f'pca_{i}' for i in range(32) if f'pca_{i}' in train.columns]
    meta_cols += pca_cols
    
    X_train_meta = train[meta_cols].fillna(0).values
    scaler = StandardScaler()
    X_train_meta = scaler.fit_transform(X_train_meta)

    # Combine All
    X_full = hstack([X_train_text, X_train_meta]).tocsr()

    # --- Validation Split ---
    print("3. Splitting Data (80/20)...")
    X_tr, X_val, y_tr, y_val = train_test_split(X_full, y_train_log, test_size=0.2, random_state=42)
    y_val_orig = np.expm1(y_val)

    print("\n--- Model Benchmarks ---")
    
    # --- MODEL 1: Ridge (Baseline) ---
    print("Training Ridge (Standard Baseline)...")
    ridge = Ridge(alpha=2.0)
    ridge.fit(X_tr, y_tr)
    pred_ridge = np.expm1(ridge.predict(X_val))
    mae_ridge = mean_absolute_error(y_val_orig, pred_ridge)
    print(f" -> Ridge MAE: {mae_ridge:.4f}")

    # --- MODEL 2: SGD ElasticNet (L1 + L2 Regularization) ---
    print("\nTraining SGD ElasticNet (Feature Selecting + Correlated)...")
    # l1_ratio=0.15 means mostly L2 (Ridge) but some L1 (Lasso) to pick best words
    sgd_en = SGDRegressor(
        loss='squared_error', 
        penalty='elasticnet',
        l1_ratio=0.15, 
        alpha=0.0001,
        max_iter=5000, 
        early_stopping=True,
        random_state=42
    )
    sgd_en.fit(X_tr, y_tr)
    pred_en = np.expm1(sgd_en.predict(X_val))
    mae_en = mean_absolute_error(y_val_orig, pred_en)
    print(f" -> SGD ElasticNet MAE: {mae_en:.4f}")
    
    # --- MODEL 3: SGD Huber (Robust Loss - Ignoring Outliers) ---
    print("\nTraining SGD Huber (Robust Regressor)...")
    # Optimizes a loss closer to MAE, less sensitive to bad outliers
    sgd_huber = SGDRegressor(
        loss='huber', 
        epsilon=1.35,  # Tune this?
        penalty='l2',
        alpha=0.0001,
        max_iter=5000, 
        early_stopping=True, 
        random_state=42
    )
    sgd_huber.fit(X_tr, y_tr)
    pred_huber = np.expm1(sgd_huber.predict(X_val))
    mae_huber = mean_absolute_error(y_val_orig, pred_huber)
    print(f" -> SGD Huber MAE: {mae_huber:.4f}")


    # --- Summary ---
    print("\n" + "="*40)
    print("FINAL RESULTS (Validation MAE)")
    print("="*40)
    scores = {
        "Ridge (Baseline)": mae_ridge,
        "SGD ElasticNet": mae_en,
        "SGD Huber": mae_huber
    }
    sorted_scores = sorted(scores.items(), key=lambda x: x[1])
    
    for name, score in sorted_scores:
        diff = score - mae_ridge
        status = "WINNER" if diff < 0 else "Baseline" if diff == 0 else "Loser"
        print(f"{name:<20}: {score:.4f} ({diff:+.4f}) [{status}]")
    print("="*40)

if __name__ == "__main__":
    main()
