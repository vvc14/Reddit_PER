
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
from scipy.sparse import hstack
from sklearn.model_selection import KFold
import os

def main():
    # Paths
    DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
    TRAIN_PATH = os.path.join(DATA_DIR, 'train.csv')
    TEST_PATH = os.path.join(DATA_DIR, 'test.csv')
    SUBMISSION_PATH = os.path.join(DATA_DIR, 'submission_ridge.csv')

    print("Loading data...")
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    # 2. Target Transformation
    y_train_log = np.log1p(train['score'].values)

    # 3. Text Preprocessing - Dual Vectorizer
    print("Vectorizing...")
    # Word n-grams
    word_vec = TfidfVectorizer(
        sublinear_tf=True, 
        ngram_range=(1, 2), 
        max_features=20000, 
        stop_words='english'
    )

    # Char n-grams
    char_vec = TfidfVectorizer(
        sublinear_tf=True, 
        analyzer='char', 
        ngram_range=(2, 4), 
        max_features=10000
    )

    # Combine Title and Body
    train_text = train['title'].astype(str) + " " + train['body'].fillna('').astype(str)
    test_text = test['title'].astype(str) + " " + test['body'].fillna('').astype(str)

    print("Fitting Word Vectorizer...")
    X_train_word = word_vec.fit_transform(train_text)
    X_test_word = word_vec.transform(test_text)

    print("Fitting Char Vectorizer...")
    X_train_char = char_vec.fit_transform(train_text)
    X_test_char = char_vec.transform(test_text)

    # 4. Meta Features
    def extract_meta(df):
        f = pd.DataFrame()
        f['log_title_len'] = np.log1p(df['title'].str.len())
        f['log_body_len'] = np.log1p(df['body'].fillna('').str.len())
        f['has_body'] = df['body'].notnull().astype(int)
        f['upper_ratio'] = df['title'].apply(lambda x: sum(1 for c in str(x) if c.isupper()) / (len(str(x))+1))
        return f.values

    X_train_meta = extract_meta(train)
    X_test_meta = extract_meta(test)

    scaler = StandardScaler()
    X_train_meta = scaler.fit_transform(X_train_meta)
    X_test_meta = scaler.transform(X_test_meta)

    # 5. Combine All
    X_train = hstack([X_train_word, X_train_char, X_train_meta]).tocsr()
    X_test = hstack([X_test_word, X_test_char, X_test_meta]).tocsr()

    # 6. Ridge Regression
    print("Training Ridge...")
    model = Ridge(alpha=5.0, solver='auto', random_state=42)
    model.fit(X_train, y_train_log)

    # 7. Predictions
    print("Predicting...")
    # Training error (for sanity check vs friend's code)
    train_preds = np.expm1(model.predict(X_train))
    print(f"Training MAE (Optimistic): {mean_absolute_error(train['score'], train_preds):.4f}")

    # Real Validation (80/20 Split)
    from sklearn.model_selection import train_test_split
    print("Running 80/20 Split Validation...")
    
    X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
        X_train, y_train_log, test_size=0.2, random_state=42
    )
    
    model_val = Ridge(alpha=5.0)
    model_val.fit(X_train_split, y_train_split)
    
    val_preds_log = model_val.predict(X_val_split)
    val_preds = np.expm1(val_preds_log)
    val_mae = mean_absolute_error(np.expm1(y_val_split), val_preds)
    
    print(f"Validation MAE (80/20 Split): {val_mae:.4f}")

    # Generate Submission (Retrain on full data for best performance)
    print("Retraining on full data for submission...")
    model.fit(X_train, y_train_log)
    
    test_preds = np.expm1(model.predict(X_test))
    test_preds = np.maximum(0, np.round(test_preds))

    submission = pd.DataFrame({'id': test['id'], 'score': test_preds})
    submission.to_csv(SUBMISSION_PATH, index=False)
    print(f"Submission saved to {SUBMISSION_PATH}")

if __name__ == "__main__":
    main()
