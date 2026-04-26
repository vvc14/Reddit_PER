
import pandas as pd
import numpy as np
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.svm import LinearSVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split, KFold
from scipy.sparse import hstack

def main():
    print("--- Experiment: Ridge vs LinearSVR vs Huber ---")
    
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
    
    # Target (Log Transform)
    y_train_log = np.log1p(train['score'].values)
    train['target_log'] = y_train_log

    # --- Feature Engineering (Identical to Main Pipeline) ---

    # 1. Target Encoding (K-Fold OOF)
    print("1. Target Encoding...")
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

    # 2. Vectorization
    print("2. Vectorizing Text...")
    # Word
    word_vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), max_features=20000, stop_words='english')
    X_train_word = word_vec.fit_transform(train['text_clean'])
    
    # Char
    char_vec = TfidfVectorizer(sublinear_tf=True, analyzer='char', ngram_range=(2, 4), max_features=10000)
    X_train_char = char_vec.fit_transform(train['text_clean'])
    
    X_train_text = hstack([X_train_word, X_train_char])

    # 3. Meta Features
    meta_cols = [
        'id_trend_norm', 'domain_encoded', 
        'sentiment_compound', 'sentiment_neg', 'sentiment_pos',
        'body_len', 'word_count', 'num_special_chars', 'num_tickers', 'title_len',
        'num_paragraphs', 'num_exclaim', 'num_question', 'has_url'
    ]
    # Add PCA columns if they exist in processing (Doing simplified check here)
    pca_cols = [f'pca_{i}' for i in range(32) if f'pca_{i}' in train.columns]
    meta_cols += pca_cols
    
    X_train_meta = train[meta_cols].fillna(0).values
    scaler = StandardScaler()
    X_train_meta = scaler.fit_transform(X_train_meta)

    # Combine All
    X_full = hstack([X_train_text, X_train_meta]).tocsr()

    # --- Validation Split ---
    print("3. Splitting and Training Models...")
    X_tr, X_val, y_tr, y_val = train_test_split(X_full, y_train_log, test_size=0.2, random_state=42)
    y_val_orig = np.expm1(y_val)

    # --- MODEL 1: Ridge (Baseline) ---
    print("\nTraining Ridge (Baseline)...")
    ridge = Ridge(alpha=2.0)
    ridge.fit(X_tr, y_tr)
    pred_ridge = np.expm1(ridge.predict(X_val))
    mae_ridge = mean_absolute_error(y_val_orig, pred_ridge)
    print(f"Ridge MAE: {mae_ridge:.4f}")

    # --- MODEL 2: SGD Huber (Fast Robust Regression) ---
    print("\nTraining SGD Huber (Approximates MAE)...")
    from sklearn.linear_model import SGDRegressor
    # SGD is O(samples * features), unlike BayesianRidge which is O(features^3)
    sgd_huber = SGDRegressor(
        loss='huber', 
        epsilon=1.1, 
        max_iter=5000, 
        tol=1e-4, 
        random_state=42,
        early_stopping=True
    )
    sgd_huber.fit(X_tr, y_tr)
    pred_huber = np.expm1(sgd_huber.predict(X_val))
    mae_huber = mean_absolute_error(y_val_orig, pred_huber)
    print(f"SGD (Huber) MAE: {mae_huber:.4f}")

    # --- MODEL 3: SGD Epsilon-Insensitive (Linear SVM approx) ---
    print("\nTraining SGD Epsilon-Insensitive (Linear SVM)...")
    sgd_svm = SGDRegressor(
        loss='epsilon_insensitive', 
        epsilon=0.01, 
        max_iter=5000, 
        tol=1e-4, 
        random_state=42,
        early_stopping=True
    )
    sgd_svm.fit(X_tr, y_tr)
    pred_svm = np.expm1(sgd_svm.predict(X_val))
    mae_svm = mean_absolute_error(y_val_orig, pred_svm)
    print(f"SGD (SVM-like) MAE: {mae_svm:.4f}")

    # --- Summary ---
    print("\n" + "="*40)
    print("EXPERIMENTAL RESULTS (Validation MAE)")
    print("="*40)
    print(f"Ridge (Baseline):       {mae_ridge:.4f}")
    print(f"SGD (Huber):            {mae_huber:.4f}  ({'WIN' if mae_huber < mae_ridge else 'LOSS'})")
    print(f"SGD (SVM-like):         {mae_svm:.4f}    ({'WIN' if mae_svm < mae_ridge else 'LOSS'})")
    print("="*40)

if __name__ == "__main__":
    main()
