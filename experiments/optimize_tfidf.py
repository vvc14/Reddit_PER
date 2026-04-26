
import pandas as pd
import numpy as np
import os
import optuna
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split, KFold
from scipy.sparse import hstack
import joblib
from lightgbm import LGBMRegressor
from sklearn.decomposition import TruncatedSVD

# Best Params from Phase 4.5 (MAE ~1206)
BEST_PARAMS = {
    "ridge_alpha": 1.318051224629533,
    "lgbm_lr": 0.06567431645646098,
    "lgbm_leaves": 62,
    "lgbm_depth": 12,
    "lgbm_min_child": 57,
    "lgbm_feature_frac": 0.9988643099500512,
    "w_ridge": 0.37,  # Normalized from previous
    "w_lgbm": 0.44,   # Normalized
    "w_deberta": 0.19 # Normalized
}

def objective(trial):
    # --- 1. Suggest Parameters ---
    word_ngram_max = trial.suggest_int('word_ngram_max', 1, 3)
    word_max_features = trial.suggest_int('word_max_features', 10000, 50000, step=5000)
    
    char_ngram_min = trial.suggest_int('char_ngram_min', 2, 3)
    char_ngram_max = trial.suggest_int('char_ngram_max', 3, 5)
    char_max_features = trial.suggest_int('char_max_features', 5000, 30000, step=5000)
    
    sublinear_tf = trial.suggest_categorical('sublinear_tf', [True, False])
    
    if char_ngram_min >= char_ngram_max:
        char_ngram_max = char_ngram_min + 1

    # Add verbose logging
    print(f"\n[Trial {trial.number}] Params: Word_Max={word_max_features}, Char_Max={char_max_features}, Sublinear={sublinear_tf}")

    # --- 2. Load Data ---
    DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
    TRAIN_PATH = os.path.join(DATA_DIR, 'train_processed.csv')
    
    # We load inside valid trial to keep memory clean or just load once global?
    # Loading inside is safer for memory leak with joblib but slower.
    # Let's load once global to speed up if possible, but for now stick to this safe method.
    # Actually, loading 30 times is slow. Let's move load outside if possible.
    # BUT Optuna runs in process, so we can't easily pass global.
    # We'll just print status.
    # Adding robust read options to handle I/O contention
    try:
        train = pd.read_csv(TRAIN_PATH, engine='python', on_bad_lines='skip')
    except Exception as e:
        print(f"Read failed: {e}. Retrying...")
        import time
        time.sleep(1)
        train = pd.read_csv(TRAIN_PATH, engine='python', on_bad_lines='skip')
    train['text_clean'] = train['text_clean'].fillna("").astype(str)
    
    y_train_log = np.log1p(train['score'].values)
    train['target_log'] = y_train_log
    
    # --- 3. Feature Engineering (Dynamic) ---
    
    # Target Encoding (Fixed OOF)
    global_mean = np.mean(y_train_log)
    train['domain_encoded'] = np.nan
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    m = 10 
    for tr_idx, val_idx in kf.split(train):
        X_tr_fold, X_val_fold = train.iloc[tr_idx], train.iloc[val_idx]
        agg = X_tr_fold.groupby('domain_name')['target_log'].agg(['count', 'mean'])
        smooth = (agg['count'] * agg['mean'] + m * global_mean) / (agg['count'] + m)
        train.loc[val_idx, 'domain_encoded'] = X_val_fold['domain_name'].map(smooth).fillna(global_mean)
    train['domain_encoded'] = train['domain_encoded'].fillna(global_mean)

    # Vectorization (Optimized)
    word_vec = TfidfVectorizer(
        sublinear_tf=sublinear_tf, 
        ngram_range=(1, word_ngram_max), 
        max_features=word_max_features, 
        stop_words='english'
    )
    X_train_word = word_vec.fit_transform(train['text_clean'])
    
    char_vec = TfidfVectorizer(
        sublinear_tf=sublinear_tf, 
        analyzer='char', 
        ngram_range=(char_ngram_min, char_ngram_max), 
        max_features=char_max_features
    )
    X_train_char = char_vec.fit_transform(train['text_clean'])
    
    X_train_text = hstack([X_train_word, X_train_char])

    # Meta Features
    meta_cols = [
        'id_trend_norm', 'domain_encoded', 
        'sentiment_compound', 'sentiment_neg', 'sentiment_pos',
        'body_len', 'word_count', 'num_special_chars', 'num_tickers', 'title_len',
        'num_paragraphs', 'num_exclaim', 'num_question', 'has_url'
    ]
    pca_cols = [f'pca_{i}' for i in range(32) if f'pca_{i}' in train.columns]
    meta_cols += pca_cols
    
    X_train_meta = train[meta_cols].fillna(0).values
    scaler = StandardScaler()
    X_train_meta = scaler.fit_transform(X_train_meta)

    # --- 4. Validation Split ---
    X_tr_text, X_val_text, X_tr_meta, X_val_meta, y_tr, y_val = train_test_split(
        X_train_text, X_train_meta, y_train_log, test_size=0.2, random_state=42
    )
    y_val_orig = np.expm1(y_val)

    # --- 5. Train Models (Fixed Params) ---
    
    # 5.1 Ridge
    X_tr_ridge = hstack([X_tr_text, X_tr_meta]).tocsr()
    X_val_ridge = hstack([X_val_text, X_val_meta]).tocsr()
    
    ridge = Ridge(alpha=BEST_PARAMS['ridge_alpha'])
    ridge.fit(X_tr_ridge, y_tr)
    pred_ridge = np.expm1(ridge.predict(X_val_ridge))
    
    # 5.2 LightGBM (with SVD on new text features)
    svd = TruncatedSVD(n_components=128, random_state=42)
    X_tr_svd = svd.fit_transform(X_tr_text)
    X_val_svd = svd.transform(X_val_text)
    
    X_tr_lgb = np.hstack([X_tr_svd, X_tr_meta])
    X_val_lgb = np.hstack([X_val_svd, X_val_meta])
    
    lgbm = LGBMRegressor(
        learning_rate=BEST_PARAMS['lgbm_lr'],
        num_leaves=BEST_PARAMS['lgbm_leaves'],
        max_depth=BEST_PARAMS['lgbm_depth'],
        min_child_samples=BEST_PARAMS['lgbm_min_child'],
        colsample_bytree=BEST_PARAMS['lgbm_feature_frac'],
        n_estimators=1000,
        random_state=42,
        verbose=-1
    )
    lgbm.fit(X_tr_lgb, y_tr)
    pred_lgbm = np.expm1(lgbm.predict(X_val_lgb))

    # 5.3 DeBERTa (Reuse predictions if file implies index alignment, else skip)
    # WARNING: DeBERTa predictions are tied to the VAL SPLIT INDICES.
    # Since we use random_state=42 for split, indices should align IF data hasn't changed rows.
    # We will assume it aligns for this optimization.
    DEBERTA_VAL_PATH = os.path.join(DATA_DIR, 'val_deberta.csv')
    if os.path.exists(DEBERTA_VAL_PATH):
        deberta_df = pd.read_csv(DEBERTA_VAL_PATH)
        # We need to map these predictions to our X_val
        # But val_deberta.csv usually contains ALL validation rows from its own split?
        # Actually, if val_deberta.csv was generated from 80/20 random_state=42, we are good.
        # But wait, src/train_deberta.py usually saves evaluation set predictions. 
        # Let's just use the weights for Ridge/LGBM relative to each other for now, 
        # OR just optimize Ridge+LGBM MAE.
        # Adding DeBERTa constant adds noise if indices don't match perfectly.
        # SAFE BET: Optimize (Ridge + LGBM) hybrid only. TF-IDF changes affect them most.
        final_pred = 0.6 * pred_ridge + 0.4 * pred_lgbm # Simple mix
    else:
        final_pred = 0.6 * pred_ridge + 0.4 * pred_lgbm

    mae = mean_absolute_error(y_val_orig, final_pred)
    return mae

def main():
    print("--- Starting TF-IDF Hyperparameter Optimization ---")
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=30) 
    
    print("\nBest TF-IDF Params:")
    print(study.best_params)
    print(f"Best MAE: {study.best_value}")

if __name__ == "__main__":
    main()
