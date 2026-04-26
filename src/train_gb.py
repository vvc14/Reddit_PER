
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import TargetEncoder
import os

def main():
    # Paths
    DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
    TRAIN_PATH = os.path.join(DATA_DIR, 'train_processed.csv')
    TEST_PATH = os.path.join(DATA_DIR, 'test_processed.csv')
    SUBMISSION_PATH = os.path.join(DATA_DIR, 'submission.csv')

    print("Loading data...")
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    # Features (V3 + PCA)
    # Note: 'body_len' etc are now log-transformed in the CSV, but names are same
    numeric_features = [
        'title_len', 'body_len', 'word_count', 'title_body_ratio',
        'num_exclaim', 'num_question', 'num_upper', 'title_caps_ratio',
        'num_special_chars', 'has_url', 'num_paragraphs',
        'sentiment_compound', 'sentiment_neg', 'sentiment_neu', 'sentiment_pos',
        'auth_age', 'auth_gender', 'is_aita', 
        'num_tickers', 'is_wsb_hype'
    ] # 3. PCA Features
    pca_cols = [f'pca_{i}' for i in range(64)]
    numeric_features += pca_cols
    
    # Smoothed Target Encoding for domain_name
    print("Encoding categorical features (Smoothed M-Estimate)...")
    m = 10 # Smoothing weight (trust average after 10 posts)
    global_mean = train['score_log'].mean()
    
    agg = train.groupby('domain_name')['score_log'].agg(['count', 'mean'])
    counts = agg['count']
    means = agg['mean']
    
    smooth_score = (counts * means + m * global_mean) / (counts + m)
    
    # Map and fill unknown with global mean
    train['domain_encoded'] = train['domain_name'].map(smooth_score).fillna(global_mean)
    test['domain_encoded'] = test['domain_name'].map(smooth_score).fillna(global_mean)

    features = numeric_features + ['domain_encoded']
    target = 'score_log'

    X = train[features]
    y = train[target]
    
    # Split
    print("Splitting data...")
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train
    print("Training Gradient Boosting Regressor...")
    model = GradientBoostingRegressor(
        n_estimators=100, 
        learning_rate=0.1, 
        max_depth=5, 
        random_state=42,
        verbose=1
    )
    model.fit(X_train, y_train)

    # Evaluate
    print("Evaluating...")
    val_preds_log = model.predict(X_val)
    val_preds = np.expm1(val_preds_log) # Inverse log
    y_val_actual = np.expm1(y_val)
    
    mae = mean_absolute_error(y_val_actual, val_preds)
    print(f"\nValidation MAE: {mae:.4f}")

    # Submission
    print("Generating submission...")
    test_preds_log = model.predict(test[features])
    test_preds = np.expm1(test_preds_log)
    
    submission = pd.DataFrame({'id': test['id'], 'score': test_preds})
    submission.to_csv(SUBMISSION_PATH, index=False)
    print(f"Submission saved to {SUBMISSION_PATH}")

if __name__ == "__main__":
    main()
