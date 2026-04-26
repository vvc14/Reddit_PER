import pandas as pd
import numpy as np
import os
import optuna
import json
from sklearn.linear_model import Ridge
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split, KFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack, csr_matrix

def main():
    # Paths
    DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
    TRAIN_PATH = os.path.join(DATA_DIR, 'train_processed.csv')
    VAL_DEBERTA_PATH = os.path.join(DATA_DIR, 'val_deberta_new.csv')

    print("Loading data...")
    train = pd.read_csv(TRAIN_PATH)
    try:
        val_deberta_df = pd.read_csv(VAL_DEBERTA_PATH)
    except FileNotFoundError:
        print(f"Error: {VAL_DEBERTA_PATH} not found.")
        return

    # Target
    y_train_log = np.log1p(train['score'].values)

    # --- Feature Engineering (OOF Encoding) ---
    print("Encoding categorical features (OOF)...")
    train['target_log'] = y_train_log
    global_mean = np.mean(y_train_log)
    train['domain_encoded'] = np.nan
    kf_enc = KFold(n_splits=5, shuffle=True, random_state=42)
    m = 10
    for tr_idx, val_idx in kf_enc.split(train):
        X_tr_f, X_val_f = train.iloc[tr_idx], train.iloc[val_idx]
        agg = X_tr_f.groupby('domain_name')['target_log'].agg(['count', 'mean'])
        smooth = (agg['count'] * agg['mean'] + m * global_mean) / (agg['count'] + m)
        train.loc[val_idx, 'domain_encoded'] = X_val_f['domain_name'].map(smooth.to_dict()).fillna(global_mean)

    # --- Vectorization ---
    print("Vectorizing Text...")
    train['text_clean'] = train['text_clean'].fillna("").astype(str)
    word_vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), max_features=20000, stop_words='english')
    char_vec = TfidfVectorizer(sublinear_tf=True, analyzer='char', ngram_range=(2, 4), max_features=10000)
    X_word = word_vec.fit_transform(train['text_clean'])
    X_char = char_vec.fit_transform(train['text_clean'])
    X_text = hstack([X_word, X_char])

    # --- Meta Features ---
    meta_cols = [
        'id_trend_norm', 'domain_encoded', 'sentiment_compound', 'sentiment_neg', 'sentiment_pos',
        'body_len', 'word_count', 'num_special_chars', 'num_tickers', 'title_len',
        'num_paragraphs', 'num_exclaim', 'num_question', 'has_url'
    ] + [f'pca_{i}' for i in range(64)]
    X_meta = train[meta_cols].fillna(0).values
    scaler = StandardScaler()
    X_meta = scaler.fit_transform(X_meta)

    # --- Split (Matches y_val used in train_deberta) ---
    indices = np.arange(len(train))
    X_tr_text, X_val_text, X_tr_meta, X_val_meta, y_tr, y_val, idx_tr, idx_val = train_test_split(
        X_text, X_meta, y_train_log, indices, test_size=0.2, random_state=42
    )
    y_val_orig = np.expm1(y_val)
    
    # --- DeBERTa Alignment (Critical!) ---
    val_ids = train.iloc[idx_val]['id'].astype(str).values
    val_deberta_df['id'] = val_deberta_df['id'].astype(str)
    pred_map = dict(zip(val_deberta_df['id'], val_deberta_df['score_pred']))
    pred_deberta_val = np.array([pred_map.get(i, global_mean) for i in val_ids])
    
    print(f"Aligned {len(pred_deberta_val)} DeBERTa predictions.")

    # --- Pre-calculate Matrices for Performance ---
    print("Pre-calculating matrices...")
    X_tr_ridge = hstack([X_tr_text, X_tr_meta]).tocsr()
    X_val_ridge = hstack([X_val_text, X_val_meta]).tocsr()
    
    print("Running TruncatedSVD for LGBM...")
    svd = TruncatedSVD(n_components=128, random_state=42)
    X_tr_svd = svd.fit_transform(X_tr_text)
    X_val_svd = svd.transform(X_val_text)
    X_tr_lgb = np.hstack([X_tr_svd, X_tr_meta])
    X_val_lgb = np.hstack([X_val_svd, X_val_meta])
    
    print("\n--- Starting Optuna Study ---")

    def objective(trial):
        # 1. Ridge Params
        ridge_alpha = trial.suggest_float("ridge_alpha", 0.1, 20.0, log=True)
        
        # 2. LGBM Params
        lgbm_params = {
            "n_estimators": 1000,
            "learning_rate": trial.suggest_float("lgbm_lr", 0.01, 0.1, log=True),
            "num_leaves": trial.suggest_int("lgbm_leaves", 20, 100),
            "max_depth": trial.suggest_int("lgbm_depth", 3, 12),
            "min_child_samples": trial.suggest_int("lgbm_min_child", 5, 100),
            "feature_fraction": trial.suggest_float("lgbm_feature_frac", 0.5, 1.0),
            "random_state": 42,
            "verbose": -1
        }
        
        # 3. Blending Weights
        w_ridge = trial.suggest_float("w_ridge", 0.1, 0.8)
        w_lgbm = trial.suggest_float("w_lgbm", 0.1, 0.8)
        w_deberta = trial.suggest_float("w_deberta", 0.1, 0.8)
        
        # Normalize weights
        total_w = w_ridge + w_lgbm + w_deberta
        w_ridge /= total_w
        w_lgbm /= total_w
        w_deberta /= total_w
        
        # Fit Models
        ridge = Ridge(alpha=ridge_alpha)
        ridge.fit(X_tr_ridge, y_tr)
        pred_ridge = np.expm1(ridge.predict(X_val_ridge))
        
        lgbm = LGBMRegressor(**lgbm_params)
        lgbm.fit(X_tr_lgb, y_tr)
        pred_lgbm = np.expm1(lgbm.predict(X_val_lgb))
        
        # Ensemble
        final_pred = w_ridge * pred_ridge + w_lgbm * pred_lgbm + w_deberta * pred_deberta_val
        mae = mean_absolute_error(y_val_orig, final_pred)
        
        return mae

    study = optuna.create_study(direction="minimize")
    
    # Warm Start: Load previous best params if they exist
    PARAM_PATH = os.path.join(DATA_DIR, 'best_params_ensemble.json')
    if os.path.exists(PARAM_PATH):
        print(f"Loading previous best params from {PARAM_PATH} for warm start...")
        with open(PARAM_PATH, 'r') as f:
            best_params = json.load(f)
        study.enqueue_trial(best_params)
        
    study.optimize(objective, n_trials=50)

    print("\nBest params:", study.best_params)
    print("Best MAE:", study.best_value)
    
    # Save best params to a JSON file
    PARAM_PATH = os.path.join(DATA_DIR, 'best_params_ensemble.json')
    with open(PARAM_PATH, 'w') as f:
        json.dump(study.best_params, f, indent=4)
    print(f"Saved best params to {PARAM_PATH}")

if __name__ == "__main__":
    main()
