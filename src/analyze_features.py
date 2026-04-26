
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import TargetEncoder
from sklearn.model_selection import train_test_split
import os

def main():
    # Paths
    DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
    TRAIN_PATH = os.path.join(DATA_DIR, 'train_processed.csv')
    
    print("Loading data...")
    try:
        train = pd.read_csv(TRAIN_PATH)
    except FileNotFoundError:
        print("train_processed.csv not found. Run preprocess.py first.")
        return

    # Features (V3 List)
    numeric_features = [
        'title_len', 'body_len', 'word_count', 'title_body_ratio',
        'num_exclaim', 'num_question', 'num_upper', 'title_caps_ratio',
        'num_special_chars', 'has_url',
        'sentiment_compound', 'sentiment_neg', 'sentiment_neu', 'sentiment_pos',
        'auth_age', 'auth_gender', 'is_aita', 
        'num_tickers', 'is_wsb_hype', 'id_trend_norm'
    ]
    
    categorical_features = ['domain_name']
    target = 'score_log'

    # --- 1. Correlation Analysis (Numeric Only) ---
    print("\n--- Correlation Analysis (Spearman) ---")
    corr_matrix = train[numeric_features].corr(method='spearman').abs()
    
    # Select upper triangle of correlation matrix
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    
    # Find features with correlation greater than 0.95
    to_drop = [column for column in upper.columns if any(upper[column] > 0.9)]
    
    if to_drop:
        print("High Comparison (>0.9):")
        for col in to_drop:
            # Find the feature it is correlated with
            correlated_with = upper.index[upper[col] > 0.9].tolist()
            print(f"  {col} <--> {correlated_with}")
    else:
        print("No dangerously high correlations found (>0.9).")

    # --- 2. Feature Importance (GBM) ---
    print("\n--- Feature Importance (Gradient Boosting) ---")
    
    # Handle Categorical
    train['domain_name'] = train['domain_name'].fillna('unknown')
    encoder = TargetEncoder()
    train['domain_encoded'] = encoder.fit_transform(train[['domain_name']], train[target])
    
    features = numeric_features + ['domain_encoded']
    X = train[features]
    y = train[target]
    
    # Quick Train
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = GradientBoostingRegressor(n_estimators=50, random_state=42) # Faster for analysis
    model.fit(X_train, y_train)
    
    # Get Importance
    importances = pd.DataFrame({
        'feature': features,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    with open('analysis_results.txt', 'w') as f:
        f.write("Feature Importances:\n")
        f.write(importances.to_string(index=False))
        f.write("\n\nHigh Correlations (>0.9):\n")
        if to_drop:
            for col in to_drop:
                 correlated_with = upper.index[upper[col] > 0.9].tolist()
                 f.write(f"  {col} <--> {correlated_with}\n")
        
    print("Analysis saved to analysis_results.txt")

if __name__ == "__main__":
    main()
