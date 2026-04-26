
import pandas as pd
import numpy as np
import os
import html
import re
import tldextract
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from lightgbm import LGBMRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack
from sklearn.model_selection import KFold
from tqdm import tqdm

def preprocess_text_smart(text):
    if not isinstance(text, str): return ""
    text = html.unescape(text)
    text = text.replace('\u200b', '').replace('&nbsp;', ' ')
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def main():
    # --- 1. CONFIGURATION (1206.26 MAE VERSION) ---
    print("Initializing 1206.26 MAE Reproduction Script...")
    
    DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
    TRAIN_PATH = os.path.join(DATA_DIR, 'train.csv')
    TEST_PATH = os.path.join(DATA_DIR, 'test.csv')
    DEBERTA_SUB_PATH = os.path.join(DATA_DIR, 'submission_deberta.csv')
    
    # These are the exact parameters that hit 1206.26
    BEST_PARAMS = {
        "ridge_alpha": 0.5666376874763434,
        "lgbm_lr": 0.09221528094257708,
        "lgbm_leaves": 62,
        "lgbm_depth": 9,
        "lgbm_min_child": 65,
        "lgbm_feature_frac": 0.7986291634515643,
        "w_ridge": 0.14822312,
        "w_lgbm": 0.77776433,
        "w_deberta": 0.18193292 
    }

    # --- 2. DATA LOADING ---
    print("Loading raw data...")
    train = pd.read_csv(TRAIN_PATH).fillna('')
    test = pd.read_csv(TEST_PATH).fillna('')
    deberta_sub = pd.read_csv(DEBERTA_SUB_PATH)
    pred_deberta_test = deberta_sub['score'].values

    # --- 3. TEXT CLEANING ---
    print("Cleaning text...")
    train['text_clean'] = (train['title'] + " " + train['body']).apply(preprocess_text_smart)
    test['text_clean'] = (test['title'] + " " + test['body']).apply(preprocess_text_smart)

    # --- 4. FEATURE ENGINEERING ---
    print("Generating MiniLM-32 Embeddings...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    train_emb = model.encode(train['text_clean'].tolist(), show_progress_bar=True, normalize_embeddings=True)
    test_emb = model.encode(test['text_clean'].tolist(), show_progress_bar=True, normalize_embeddings=True)

    print("PCA (32 Components)...")
    pca = PCA(n_components=32, random_state=42)
    train_pca = pca.fit_transform(train_emb)
    test_pca = pca.transform(test_emb)
    pca_cols = [f'pca_{i}' for i in range(32)]
    
    # Meta Features
    def extract_meta(df):
        df['title_len'] = df['title'].str.len().fillna(0)
        df['body_len'] = df['body'].str.len().fillna(0)
        df['word_count'] = df['body'].str.split().str.len().fillna(0)
        df['caps_ratio'] = df['title'].str.findall(r'[A-Z]').str.len() / (df['title_len'] + 1)
        return df

    train = extract_meta(train)
    test = extract_meta(test)
    
    # OOF Encoding for Domain
    def get_domain(text):
        if not isinstance(text, str): return 'self'
        match = re.search(r'http[s]?://(\S+)', text)
        if match:
            try: return tldextract.extract(match.group(1)).domain
            except: return 'unknown'
        return 'self'

    train['domain_name'] = train['body'].apply(get_domain)
    test['domain_name'] = test['body'].apply(get_domain)
    
    y_log = np.log1p(train['score'])
    global_mean = y_log.mean()
    train['domain_encoded'] = np.nan
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for tr_idx, val_idx in kf.split(train):
        agg = train.iloc[tr_idx].groupby('domain_name')['score'].apply(lambda x: np.log1p(x).mean())
        train.loc[val_idx, 'domain_encoded'] = train.loc[val_idx, 'domain_name'].map(agg).fillna(global_mean)
    
    agg_full = train.groupby('domain_name')['score'].apply(lambda x: np.log1p(x).mean())
    test['domain_encoded'] = test['domain_name'].map(agg_full).fillna(global_mean)

    # --- 5. MODELING ---
    print("Vectorizing Text...")
    word_vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), max_features=20000, stop_words='english')
    char_vec = TfidfVectorizer(sublinear_tf=True, analyzer='char', ngram_range=(2, 4), max_features=10000)
    
    X_text_tr = hstack([word_vec.fit_transform(train['text_clean']), char_vec.fit_transform(train['text_clean'])])
    X_text_te = hstack([word_vec.transform(test['text_clean']), char_vec.transform(test['text_clean'])])

    meta_cols = ['title_len', 'body_len', 'word_count', 'caps_ratio', 'domain_encoded']
    X_meta_tr = np.hstack([train[meta_cols].values, train_pca])
    X_meta_te = np.hstack([test[meta_cols].values, test_pca])
    
    scaler = StandardScaler()
    X_meta_tr = scaler.fit_transform(X_meta_tr)
    X_meta_te = scaler.transform(X_meta_te)

    print("Training Ridge...")
    ridge = Ridge(alpha=BEST_PARAMS['ridge_alpha'])
    ridge.fit(hstack([X_text_tr, X_meta_tr]).tocsr(), y_log)
    pred_ridge = np.expm1(ridge.predict(hstack([X_text_te, X_meta_te]).tocsr()))

    print("Training LightGBM...")
    svd = TruncatedSVD(n_components=128, random_state=42)
    X_svd_tr = svd.fit_transform(X_text_tr)
    X_svd_te = svd.transform(X_text_te)
    X_lgb_tr = np.hstack([X_svd_tr, X_meta_tr])
    X_lgb_te = np.hstack([X_svd_te, X_meta_te])
    
    lgbm = LGBMRegressor(
        n_estimators=1000,
        learning_rate=BEST_PARAMS['lgbm_lr'],
        num_leaves=BEST_PARAMS['lgbm_leaves'],
        max_depth=BEST_PARAMS['lgbm_depth'],
        min_child_samples=BEST_PARAMS['lgbm_min_child'],
        feature_fraction=BEST_PARAMS['lgbm_feature_frac'],
        random_state=42, verbose=-1
    )
    lgbm.fit(X_lgb_tr, y_log)
    pred_lgbm = np.expm1(lgbm.predict(X_lgb_te))

    # --- 6. FINAL ENSEMBLE ---
    w_ridge, w_lgbm, w_deberta = BEST_PARAMS['w_ridge'], BEST_PARAMS['w_lgbm'], BEST_PARAMS['w_deberta']
    total_w = w_ridge + w_lgbm + w_deberta
    final_preds = (w_ridge/total_w)*pred_ridge + (w_lgbm/total_w)*pred_lgbm + (w_deberta/total_w)*pred_deberta_test
    final_preds = np.maximum(0, np.round(final_preds))
    
    submission = pd.DataFrame({'id': test['id'], 'score': final_preds})
    OUT_PATH = os.path.join(DATA_DIR, 'reproduce_1206_mae.csv')
    submission.to_csv(OUT_PATH, index=False)
    print(f"Success! Reproduction file saved to {OUT_PATH}")

if __name__ == "__main__":
    main()
