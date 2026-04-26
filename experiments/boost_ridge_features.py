
import pandas as pd
import numpy as np
import os
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split, KFold
from scipy.sparse import hstack

def extract_reddit_distribution_features(df):
    print("Extracting Reddit Distribution Features (Experimental)...")
    
    # 1. Emoji Analysis (Finance Specific)
    finance_emojis = ['🚀', '💎', '🙌', '🦍', '📈', '📉', '🐂', '🐻', '🌙']
    # Create one count per emoji or aggregate? Aggregate is safer for dimensionality.
    df['num_finance_emojis'] = df['body'].apply(lambda x: sum(x.count(e) for e in finance_emojis) if isinstance(x, str) else 0)
    
    # 2. Markdown Structure
    # Bold usage (**text**) often indicates emphasis in DD
    df['num_bold'] = df['body'].apply(lambda x: x.count('**') // 2 if isinstance(x, str) else 0)
    # Quote usage (>) often indicates replying or citing sources
    df['num_quotes'] = df['body'].apply(lambda x: x.count('&gt;') + x.count('>') if isinstance(x, str) else 0)
    # Lists (lines starting with - or *)
    df['num_list_items'] = df['body'].apply(lambda x: len(re.findall(r'^\s*[-*]\s+', str(x), re.MULTILINE)))
    
    # 3. Community Interaction
    # Mentions of users (u/) or subreddits (r/)
    df['num_mentions'] = df['body'].apply(lambda x: x.count('u/') + x.count('r/') if isinstance(x, str) else 0)
    
    # 4. Financial Density
    # Ratio of digits to text length (high digits = lots of numbers/prices)
    def digit_ratio(x):
        if not isinstance(x, str) or len(x) == 0: return 0
        return sum(c.isdigit() for c in x) / len(x)
    
    df['digit_density'] = df['body'].apply(digit_ratio)
    
    # 5. Caps Lock Screaming (Body)
    def caps_ratio(x):
        if not isinstance(x, str) or len(x) == 0: return 0
        uppercase = sum(1 for c in x if c.isupper())
        return uppercase / len(x)

    df['body_caps_ratio'] = df['body'].apply(caps_ratio)
    
    return df

def main():
    print("--- Experiment: Boosting Ridge with Reddit Features ---")
    
    DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
    TRAIN_PATH = os.path.join(DATA_DIR, 'train_processed.csv')
    
    if not os.path.exists(TRAIN_PATH):
        print(f"Error: Data not found at {TRAIN_PATH}")
        return

    print("Loading data...")
    train = pd.read_csv(TRAIN_PATH)
    train['text_clean'] = train['text_clean'].fillna("").astype(str)
    
    # Raw body needed for feature extraction (text_clean strips some chars)
    # Check if 'body' exists, else reload original train?
    # train_processed usually has 'body'. Let's check.
    if 'body' not in train.columns:
        print("Warning: 'body' column missing in processed data. Reloading raw train...")
        RAW_TRAIN = os.path.join(DATA_DIR, 'train.csv')
        raw_df = pd.read_csv(RAW_TRAIN)
        train['body'] = raw_df['body'].fillna("")

    y_train_log = np.log1p(train['score'].values)
    train['target_log'] = y_train_log

    # --- Feature Engineering (Standard) ---
    print("1. Standard Pipeline (Target Enc + TFIDF)...")
    
    # Target Encoding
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

    # TFIDF
    word_vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), max_features=25000, stop_words='english')
    X_train_word = word_vec.fit_transform(train['text_clean'])
    char_vec = TfidfVectorizer(sublinear_tf=True, analyzer='char', ngram_range=(2, 4), max_features=15000)
    X_train_char = char_vec.fit_transform(train['text_clean'])
    X_train_text = hstack([X_train_word, X_train_char])

    # Standard Meta
    meta_cols = [
        'id_trend_norm', 'domain_encoded', 
        'sentiment_compound', 'sentiment_neg', 'sentiment_pos',
        'body_len', 'word_count', 'num_special_chars', 'num_tickers', 'title_len',
        'num_paragraphs', 'num_exclaim', 'num_question', 'has_url'
    ]
    pca_cols = [f'pca_{i}' for i in range(32) if f'pca_{i}' in train.columns]
    meta_cols += pca_cols
    
    # --- NEW FEATURES ---
    train = extract_reddit_distribution_features(train)
    new_cols = ['num_finance_emojis', 'num_bold', 'num_quotes', 'num_list_items', 'num_mentions', 'digit_density', 'body_caps_ratio']
    
    print(f"Added {len(new_cols)} new features: {new_cols}")

    # Scaling
    # Baseline Meta
    X_meta_base = train[meta_cols].fillna(0).values
    scaler_base = StandardScaler()
    X_meta_base = scaler_base.fit_transform(X_meta_base)
    
    # Boosted Meta
    X_meta_boost = train[meta_cols + new_cols].fillna(0).values
    scaler_boost = StandardScaler()
    X_meta_boost = scaler_boost.fit_transform(X_meta_boost)

    # Combine
    X_full_base = hstack([X_train_text, X_meta_base]).tocsr()
    X_full_boost = hstack([X_train_text, X_meta_boost]).tocsr()

    # --- Validation ---
    print("\n--- Benchmarking ---")
    
    # Split using same seed
    X_tr_base, X_val_base, y_tr, y_val = train_test_split(X_full_base, y_train_log, test_size=0.2, random_state=42)
    X_tr_boost, X_val_boost, _, _ = train_test_split(X_full_boost, y_train_log, test_size=0.2, random_state=42)
    y_val_orig = np.expm1(y_val)

    # 1. Baseline Ridge
    ridge = Ridge(alpha=2.0)
    ridge.fit(X_tr_base, y_tr)
    pred_base = np.expm1(ridge.predict(X_val_base))
    mae_base = mean_absolute_error(y_val_orig, pred_base)
    print(f"Ridge Baseline MAE: {mae_base:.4f}")

    # 2. Boosted Ridge
    ridge_boost = Ridge(alpha=2.0)
    ridge_boost.fit(X_tr_boost, y_tr)
    pred_boost = np.expm1(ridge_boost.predict(X_val_boost))
    mae_boost = mean_absolute_error(y_val_orig, pred_boost)
    print(f"Ridge Boosted MAE:  {mae_boost:.4f} ({mae_boost - mae_base:+.4f})")
    
    if mae_boost < mae_base:
        print("\nSUCCESS: New features improved the model!")
    else:
        print("\nFAILURE: New features added noise/complexity.")

if __name__ == "__main__":
    main()
