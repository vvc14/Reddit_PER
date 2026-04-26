import pandas as pd
import numpy as np
import os
import json
from sklearn.linear_model import Ridge
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split, KFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack

def main():
    # Paths
    DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
    TRAIN_PATH = os.path.join(DATA_DIR, 'train_processed.csv')
    VAL_DEBERTA_PATH = os.path.join(DATA_DIR, 'val_deberta_new.csv')
    PARAM_PATH = os.path.join(DATA_DIR, 'best_params_ensemble.json')

    print("Loading data...")
    train = pd.read_csv(TRAIN_PATH)
    val_deberta_df = pd.read_csv(VAL_DEBERTA_PATH)
    
    with open(PARAM_PATH, 'r') as f:
        best_params = json.load(f)
    print(f"Loaded params: {best_params}")

    # Target
    y_train_log = np.log1p(train['score'].values)

    # --- Feature Engineering (Same as ensemble) ---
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

    # --- Split (MUST MATCH train_deberta.py and tune_ensemble.py) ---
    indices = np.arange(len(train))
    X_tr_text, X_val_text, X_tr_meta, X_val_meta, y_tr, y_val, idx_tr, idx_val = train_test_split(
        X_text, X_meta, y_train_log, indices, test_size=0.2, random_state=42
    )
    y_val_orig = np.expm1(y_val)
    
    # ID Alignment for DeBERTa
    val_ids = train.iloc[idx_val]['id'].values
    val_deberta_df['id'] = val_deberta_df['id'].astype(str)
    val_ids_str = val_ids.astype(str)
    
    # Map predictions to the correct order of val_ids
    pred_map = dict(zip(val_deberta_df['id'], val_deberta_df['score_pred']))
    pred_deberta_val = np.array([pred_map.get(i, global_mean) for i in val_ids_str])

    # Pre-calculate
    print("Training Ridge...")
    X_tr_ridge = hstack([X_tr_text, X_tr_meta]).tocsr()
    X_val_ridge = hstack([X_val_text, X_val_meta]).tocsr()
    ridge = Ridge(alpha=best_params['ridge_alpha'])
    ridge.fit(X_tr_ridge, y_tr)
    pred_ridge = np.expm1(ridge.predict(X_val_ridge))

    print("Training LightGBM...")
    svd = TruncatedSVD(n_components=128, random_state=42)
    X_tr_svd = svd.fit_transform(X_tr_text)
    X_val_svd = svd.transform(X_val_text)
    X_tr_lgb = np.hstack([X_tr_svd, X_tr_meta])
    X_val_lgb = np.hstack([X_val_svd, X_val_meta])
    
    lgbm_params = {
        "n_estimators": 1000,
        "learning_rate": best_params['lgbm_lr'],
        "num_leaves": int(best_params['lgbm_leaves']),
        "max_depth": int(best_params['lgbm_depth']),
        "min_child_samples": int(best_params['lgbm_min_child']),
        "feature_fraction": best_params['lgbm_feature_frac'],
        "random_state": 42,
        "verbose": -1
    }
    lgbm = LGBMRegressor(**lgbm_params)
    lgbm.fit(X_tr_lgb, y_tr)
    pred_lgbm = np.expm1(lgbm.predict(X_val_lgb))

    # Weights
    w_ridge = best_params['w_ridge']
    w_lgbm = best_params['w_lgbm']
    w_deberta = best_params['w_deberta']
    total_w = w_ridge + w_lgbm + w_deberta
    w_ridge /= total_w
    w_lgbm /= total_w
    w_deberta /= total_w

    final_pred = w_ridge * pred_ridge + w_lgbm * pred_lgbm + w_deberta * pred_deberta_val
    mae = mean_absolute_error(y_val_orig, final_pred)
    
    print("\n" + "="*30)
    print(f"BENCHMARK RESULT (New DeBERTa + BGE-Large)")
    print(f"VAL MAE: {mae:.4f}")
    print("="*30)
    
    if mae < 1206.26:
        print("SUCCESS: Beat the previous best of 1206.26!")
    else:
        print("FAIL: Did not beat 1206.26. Optimization needed.")

if __name__ == "__main__":
    main()
