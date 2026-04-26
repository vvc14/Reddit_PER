
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from scipy.sparse import hstack, csr_matrix
from lightgbm import LGBMRegressor
from sklearn.model_selection import KFold
import os

def main():
    # Paths
    DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
    TRAIN_PATH = os.path.join(DATA_DIR, 'train_processed.csv')
    TEST_PATH = os.path.join(DATA_DIR, 'test_processed.csv')
    SUBMISSION_PATH = os.path.join(DATA_DIR, 'submission_ensemble.csv')

    print("Loading data...")
    try:
        train = pd.read_csv(TRAIN_PATH)
        test = pd.read_csv(TEST_PATH)
    except FileNotFoundError:
        print("Processed data not found. Run preprocess.py first.")
        return

    # Handle formatting of text columns
    train['text_clean'] = train['text_clean'].fillna("").astype(str)
    test['text_clean'] = test['text_clean'].fillna("").astype(str)
    
    # Target
    y_train_log = np.log1p(train['score'].values)

    # --- Feature Engineering ---

    # 1. Smoothed Target Encoding (K-Fold OOF to prevent leakage)
    print("Encoding categorical features (Leak-Proof K-Fold)...")
    
    # Create temp column for aggregation
    train['target_log'] = y_train_log
    
    # Initialize with Global Mean
    global_mean = np.mean(y_train_log)
    train['domain_encoded'] = np.nan
    test['domain_encoded'] = np.nan # Will be updated with whole-train stats

    # K-Fold for Train (Blindfolding)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    m = 10 

    for tr_idx, val_idx in kf.split(train):
        X_tr_fold, X_val_fold = train.iloc[tr_idx], train.iloc[val_idx]
        
        # Calc stats on IN-FOLD data
        agg = X_tr_fold.groupby('domain_name')['target_log'].agg(['count', 'mean'])
        counts = agg['count']
        means = agg['mean']
        
        smooth = (counts * means + m * global_mean) / (counts + m)
        map_dict = smooth.to_dict()
        
        # Map to OUT-OF-FOLD data
        train.loc[val_idx, 'domain_encoded'] = X_val_fold['domain_name'].map(map_dict).fillna(global_mean)

    # For Test (Use full training data)
    agg_full = train.groupby('domain_name')['target_log'].agg(['count', 'mean'])
    counts_full = agg_full['count']
    means_full = agg_full['mean']
    smooth_full = (counts_full * means_full + m * global_mean) / (counts_full + m)
    map_dict_full = smooth_full.to_dict()
    
    test['domain_encoded'] = test['domain_name'].map(map_dict_full).fillna(global_mean)

    # 2. Vectorization (Word + Char)
    print("Vectorizing Text...")
    
    # Word n-grams
    word_vec = TfidfVectorizer(
        sublinear_tf=True, 
        ngram_range=(1, 2), 
        max_features=20000, 
        stop_words='english'
    )
    X_train_word = word_vec.fit_transform(train['text_clean'])
    X_test_word = word_vec.transform(test['text_clean'])

    # Char n-grams
    char_vec = TfidfVectorizer(
        sublinear_tf=True, 
        analyzer='char', 
        ngram_range=(2, 4), 
        max_features=10000
    )
    X_train_char = char_vec.fit_transform(train['text_clean'])
    X_test_char = char_vec.transform(test['text_clean'])
    
    # Combine Text
    X_train_text = hstack([X_train_word, X_train_char])
    X_test_text = hstack([X_test_word, X_test_char])

    # 3. Meta Features + Embeddings
    meta_cols = [
        'id_trend_norm', 'domain_encoded', 
        'sentiment_compound', 'sentiment_neg', 'sentiment_pos',
        'body_len', 'word_count', 'num_special_chars', 'num_tickers', 'title_len',
        'num_paragraphs', 'num_exclaim', 'num_question', 'has_url'
    ]
    # Add PCA columns
    pca_cols = [f'pca_{i}' for i in range(64)]
    meta_cols += pca_cols
    
    # Fill NA 
    X_train_meta = train[meta_cols].fillna(0).values
    X_test_meta = test[meta_cols].fillna(0).values

    scaler = StandardScaler()
    X_train_meta = scaler.fit_transform(X_train_meta)
    X_test_meta = scaler.transform(X_test_meta)

    # --- 80/20 Split Validation ---
    print("\n--- Running 80/20 Validation ---")
    X_tr_text, X_val_text, X_tr_meta, X_val_meta, y_tr, y_val = train_test_split(
        X_train_text, X_train_meta, y_train_log, test_size=0.2, random_state=42
    )

    # STREAM A: Ridge (Text + Meta)
    print("Training Ridge (Stream A)...")
    X_tr_ridge = hstack([X_tr_text, X_tr_meta]).tocsr()
    X_val_ridge = hstack([X_val_text, X_val_meta]).tocsr()
    
    ridge = Ridge(alpha=2.0)
    ridge.fit(X_tr_ridge, y_tr)
    pred_ridge_val = np.expm1(ridge.predict(X_val_ridge))

    # STREAM B: LightGBM (SVD(Text) + Meta)
    # Reverting to LGBM as requested (Faster & Better than sklearn GBM)
    from lightgbm import LGBMRegressor
    print("Training LightGBM (Stream B)...")
    print("  Running TruncatedSVD on text...")
    svd = TruncatedSVD(n_components=128, random_state=42)
    
    X_tr_svd = svd.fit_transform(X_tr_text)
    X_val_svd = svd.transform(X_val_text)
    
    X_tr_lgb = np.hstack([X_tr_svd, X_tr_meta])
    X_val_lgb = np.hstack([X_val_svd, X_val_meta])
    
    lgbm = LGBMRegressor(n_estimators=1000, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
    lgbm.fit(X_tr_lgb, y_tr)
    pred_lgbm_val = np.expm1(lgbm.predict(X_val_lgb))

    # Ensemble Validation
    final_pred_val = 0.6 * pred_ridge_val + 0.4 * pred_lgbm_val
    mae_val = mean_absolute_error(np.expm1(y_val), final_pred_val)
    print(f"Validation MAE: {mae_val:.4f}")
    
    print("-" * 30)
    print("Ridge  MAE: {:.4f}".format(mean_absolute_error(np.expm1(y_val), pred_ridge_val)))
    print("LightGBM MAE: {:.4f}".format(mean_absolute_error(np.expm1(y_val), pred_lgbm_val)))
    print("-" * 30)

    # --- Final Retraining ---
    print("\nRetraining on Full Data...")
    
    # Ridge
    X_train_ridge_full = hstack([X_train_text, X_train_meta]).tocsr()
    X_test_ridge_full = hstack([X_test_text, X_test_meta]).tocsr()
    ridge.fit(X_train_ridge_full, y_train_log)
    pred_ridge_test = np.expm1(ridge.predict(X_test_ridge_full))
    
    # LGBM
    # Refit SVD on full text
    svd = TruncatedSVD(n_components=128, random_state=42)
    X_train_svd_full = svd.fit_transform(X_train_text)
    X_test_svd_full = svd.transform(X_test_text)
    
    X_train_lgb_full = np.hstack([X_train_svd_full, X_train_meta])
    X_test_lgb_full = np.hstack([X_test_svd_full, X_test_meta])
    
    lgbm.fit(X_train_lgb_full, y_train_log)
    pred_lgbm_test = np.expm1(lgbm.predict(X_test_lgb_full))
    
    # Ensemble
    final_preds = 0.6 * pred_ridge_test + 0.4 * pred_lgbm_test
    final_preds = np.maximum(0, np.round(final_preds))

    
    # 3. Load DeBERTa Predictions (The "Platinum" Layer)
    DEBERTA_SUB_PATH = os.path.join(DATA_DIR, 'submission_deberta.csv')
    try:
        deberta_sub = pd.read_csv(DEBERTA_SUB_PATH)
        pred_deberta_test = deberta_sub['score'].values
        print(f"Loaded DeBERTa predictions from {DEBERTA_SUB_PATH}")
        
        # Platinum Ensemble: 0.4 * Ridge + 0.3 * LGBM + 0.3 * DeBERTa
        # (Original: 0.6 * Ridge + 0.4 * LGBM)
        # We re-weight: (0.6 * 0.7) R + (0.4 * 0.7) L + 0.3 D
        # = 0.42 Ridge + 0.28 LGBM + 0.30 DeBERTa
        
        final_preds_platinum = 0.42 * pred_ridge_test + 0.28 * pred_lgbm_test + 0.30 * pred_deberta_test
        final_preds_platinum = np.maximum(0, np.round(final_preds_platinum))
        
        PLATINUM_SUB_PATH = os.path.join(DATA_DIR, 'submission_platinum.csv')
        submission_plat = pd.DataFrame({'id': test['id'], 'score': final_preds_platinum})
        submission_plat.to_csv(PLATINUM_SUB_PATH, index=False)
        print(f"Platinum Ensemble saved to {PLATINUM_SUB_PATH}")
        
    except FileNotFoundError:
        print("DeBERTa submission not found. Skipping Platinum Ensemble.")

if __name__ == "__main__":
    main()
