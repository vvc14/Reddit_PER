
import pandas as pd
import numpy as np
import os
import json
from sklearn.linear_model import Ridge
from lightgbm import LGBMRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import KFold

def main():
    # Paths
    DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
    TRAIN_PATH = os.path.join(DATA_DIR, 'train_processed.csv')
    TEST_PATH = os.path.join(DATA_DIR, 'test_processed.csv')
    PARAM_PATH = os.path.join(DATA_DIR, 'best_params_ensemble.json')
    DEBERTA_SUB_PATH = os.path.join(DATA_DIR, 'submission_deberta.csv')

    print("Loading optimized parameters...")
    with open(PARAM_PATH, 'r') as f:
        best_params = json.load(f)
    print(best_params)

    print("Loading data...")
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    
    # Load DeBERTa Test Predictions
    deberta_sub = pd.read_csv(DEBERTA_SUB_PATH)
    pred_deberta_test = deberta_sub['score'].values

    # Target
    y_train_log = np.log1p(train['score'].values)

    # --- Feature Engineering (OOF Encoding) ---
    print("Encoding categorical features (OOF)...")
    train['target_log'] = y_train_log
    global_mean = np.mean(y_train_log)
    
    # Train Encoding
    train['domain_encoded'] = np.nan
    kf_enc = KFold(n_splits=5, shuffle=True, random_state=42)
    m = 10
    for tr_idx, val_idx in kf_enc.split(train):
        X_tr_f, X_val_f = train.iloc[tr_idx], train.iloc[val_idx]
        agg = X_tr_f.groupby('domain_name')['target_log'].agg(['count', 'mean'])
        smooth = (agg['count'] * agg['mean'] + m * global_mean) / (agg['count'] + m)
        train.loc[val_idx, 'domain_encoded'] = X_val_f['domain_name'].map(smooth.to_dict()).fillna(global_mean)
        
    # Test Encoding (Full Train Stats)
    agg_full = train.groupby('domain_name')['target_log'].agg(['count', 'mean'])
    smooth_full = (agg_full['count'] * agg_full['mean'] + m * global_mean) / (agg_full['count'] + m)
    test['domain_encoded'] = test['domain_name'].map(smooth_full.to_dict()).fillna(global_mean)

    # --- Vectorization ---
    print("Vectorizing Text...")
    train['text_clean'] = train['text_clean'].fillna("").astype(str)
    test['text_clean'] = test['text_clean'].fillna("").astype(str)
    
    word_vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), max_features=20000, stop_words='english')
    char_vec = TfidfVectorizer(sublinear_tf=True, analyzer='char', ngram_range=(2, 4), max_features=10000)
    
    X_word_tr = word_vec.fit_transform(train['text_clean'])
    X_word_te = word_vec.transform(test['text_clean'])
    
    X_char_tr = char_vec.fit_transform(train['text_clean'])
    X_char_te = char_vec.transform(test['text_clean'])
    
    X_text_tr = hstack([X_word_tr, X_char_tr])
    X_text_te = hstack([X_word_te, X_char_te])

    # --- Meta Features ---
    meta_cols = [
        'id_trend_norm', 'domain_encoded', 'sentiment_compound', 'sentiment_neg', 'sentiment_pos',
        'body_len', 'word_count', 'num_special_chars', 'num_tickers', 'title_len',
        'num_paragraphs', 'num_exclaim', 'num_question', 'has_url'
    ] + [f'pca_{i}' for i in range(64)]
    
    X_meta_tr = train[meta_cols].fillna(0).values
    X_meta_te = test[meta_cols].fillna(0).values
    
    scaler = StandardScaler()
    X_meta_tr = scaler.fit_transform(X_meta_tr)
    X_meta_te = scaler.transform(X_meta_te)

    # --- Prepare Final Matrices ---
    # Ridge
    X_tr_ridge = hstack([X_text_tr, X_meta_tr]).tocsr()
    X_te_ridge = hstack([X_text_te, X_meta_te]).tocsr()
    
    # LGBM (SVD)
    print("Running SVD for LGBM...")
    svd = TruncatedSVD(n_components=128, random_state=42)
    X_svd_tr = svd.fit_transform(X_text_tr)
    X_svd_te = svd.transform(X_text_te)
    X_tr_lgb = np.hstack([X_svd_tr, X_meta_tr])
    X_te_lgb = np.hstack([X_svd_te, X_meta_te])

    # --- Training Final Models ---
    print("Training Optimized Ridge...")
    ridge = Ridge(alpha=best_params['ridge_alpha'])
    ridge.fit(X_tr_ridge, y_train_log)
    pred_ridge = np.expm1(ridge.predict(X_te_ridge))

    print("Training Optimized LightGBM...")
    lgbm_params = {
        "n_estimators": 1000,
        "learning_rate": best_params['lgbm_lr'],
        "num_leaves": best_params['lgbm_leaves'],
        "max_depth": best_params['lgbm_depth'],
        "min_child_samples": best_params['lgbm_min_child'],
        "feature_fraction": best_params['lgbm_feature_frac'],
        "random_state": 42,
        "verbose": -1
    }
    lgbm = LGBMRegressor(**lgbm_params)
    lgbm.fit(X_tr_lgb, y_train_log)
    pred_lgbm = np.expm1(lgbm.predict(X_te_lgb))

    # --- Final Ensemble ---
    print("Blending Predictions...")
    w_ridge = best_params['w_ridge']
    w_lgbm = best_params['w_lgbm']
    w_deberta = best_params['w_deberta']
    
    # Normalize weights
    total_w = w_ridge + w_lgbm + w_deberta
    w_ridge /= total_w
    w_lgbm /= total_w
    w_deberta /= total_w
    
    print(f"Final Weights -> Ridge: {w_ridge:.4f}, LGBM: {w_lgbm:.4f}, DeBERTa: {w_deberta:.4f}")
    
    final_preds = w_ridge * pred_ridge + w_lgbm * pred_lgbm + w_deberta * pred_deberta_test
    final_preds = np.maximum(0, np.round(final_preds))
    
    submission = pd.DataFrame({'id': test['id'], 'score': final_preds})
    SUB_PATH = os.path.join(DATA_DIR, 'submission_refined.csv')
    submission.to_csv(SUB_PATH, index=False)
    print(f"Refined Submission saved to {SUB_PATH}")

if __name__ == "__main__":
    main()
