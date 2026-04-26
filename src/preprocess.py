import pandas as pd
import numpy as np
import html
import re
import tldextract
from textblob import TextBlob 
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.base import BaseEstimator, TransformerMixin
from tqdm import tqdm
import os
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
import torch

# Enable progress_apply
tqdm.pandas()

# --- 1. AITA Specific Logic ---
def extract_aita_demographics(text):
    """
    Extracts 'I (24M)' or 'My husband (30M)' patterns.
    Returns: (author_age, author_gender_code, is_aita_post)
    Gender Code: 1=M, 2=F, 0=Unknown
    """
    if not isinstance(text, str): return 0, 0, 0
    
    # 1. Check if it's likely an AITA post
    is_aita = 1 if re.search(r'\b(aita|wibta|asshole)\b', text, re.IGNORECASE) else 0
    if not is_aita: return 0, 0, 0
    
    # 2. Extract Author Age/Gender: "I (24M)", "I [24F]", "I, 24M"
    # Regex looks for "I" followed by parens/brackets with digits and M/F
    match = re.search(r'\bI\s*[\(\[]?[\s,]*(\d{1,2})\s*([MF])[\)\]]?', text, re.IGNORECASE)
    
    if match:
        age = int(match.group(1))
        # Map Gender to Number: Male=1, Female=2
        gender = 1 if match.group(2).upper() == 'M' else 2
        return age, gender, 1
        
    return 0, 0, 1 # Is AITA, but no demographics found

# --- 2. WSB Specific Logic ---
def extract_wsb_finance(text):
    """
    Extracts financial signals like Ticker Symbols ($GME).
    """
    if not isinstance(text, str): return 0, 0
    
    # Count Tickers ($GME, $AMC, or just 3-4 capital letters in a row like TSLA)
    # We blacklist common words that look like tickers (THE, AND, AITA)
    tickers = re.findall(r'\$[A-Za-z]{1,5}\b|\b[A-Z]{3,4}\b', text)
    
    blacklist = {'THE', 'AND', 'FOR', 'THAT', 'WITH', 'HAVE', 'THIS', 'JUST', 'AITA', 'WIBTA', 'EDIT', 'UPDATE'}
    valid_tickers = [t for t in tickers if t.replace('$','').upper() not in blacklist]
    
    num_tickers = len(valid_tickers)
    # "Diamond Hands" logic: specific keywords that act as multipliers
    has_hype_flair = 1 if re.search(r'\b(yolo|moon|ape|tendies|diamond|hands)\b', text, re.IGNORECASE) else 0
    
    return num_tickers, has_hype_flair

# --- 3. The Master Extractor ---
def extract_advanced_features(df):
    print("Extracting Advanced Community Features (AITA + WSB)...")
    
    # Combine title + body for extraction
    # (Assuming you have a 'text_raw' or similar column, otherwise use title+body)
    df['temp_text'] = df['title'].fillna('') + " " + df['body'].fillna('')
    
    # Apply AITA Logic
    # zip(*) unzips the tuple results into separate columns
    aita_results = df['temp_text'].progress_apply(extract_aita_demographics)
    df['auth_age'], df['auth_gender'], df['is_aita'] = zip(*aita_results)
    
    # Apply WSB Logic
    wsb_results = df['temp_text'].progress_apply(extract_wsb_finance)
    df['num_tickers'], df['is_wsb_hype'] = zip(*wsb_results)
    
    # Apply Reddit ID "Inflation" Index
    # We treat the base36 ID as a continuous integer to track "Global Trend"
    def safe_b36(x):
        try: return int(str(x), 36)
        except: return 0
    
    # Normalize: (Value - Min) / (Max - Min) -> 0 to 1 scale
    # This helps Gradient Boosting converge significantly faster
    raw_seq = df['id'].apply(safe_b36)
    df['id_trend_norm'] = (raw_seq - raw_seq.min()) / (raw_seq.max() - raw_seq.min() + 1e-9)
    
    df.drop(columns=['temp_text'], inplace=True)
    return df

# --- 1. Intelligent Text Cleaning (Transformer Friendly) ---

def simplify_url(match):
    """
    Turns 'https://www.bloomberg.com/news/...' into ' [LINK: bloomberg] '
    This lets the Transformer 'read' the source credibility.
    """
    url = match.group(0)
    try:
        ext = tldextract.extract(url)
        if ext.domain:
            return f" [LINK: {ext.domain}] "
    except:
        pass
    return " [LINK] "

def preprocess_text_smart(text):
    if not isinstance(text, str): return ""
    
    # 1. Standard Cleanup
    text = html.unescape(text)
    text = text.replace('\u200b', '').replace('&nbsp;', ' ')
    
    # 2. Smart URL Handling (Crucial for Transformer)
    text = re.sub(r'http[s]?://\S+', simplify_url, text)
    
    # 3. Markdown Cleanup (Keep the text, remove the syntax)
    text = re.sub(r'\^', '', text) # Remove superscripts formatting
    text = re.sub(r'\*\*', '', text) # Remove bolding syntax but keep text
    text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text) # Keep link text
    
    # 4. Whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # NOTE: We DO NOT remove emojis or lowercase here. 
    # RoBERTa/BERT need those to detect sentiment/urgency.
    return text

# --- 2. Vectorized Feature Extraction (GBM Friendly) ---

def extract_structural_features(df):
    print("Extracting Structural Features (Vectorized)...")
    
    # A. Lengths
    df['title_len'] = df['title'].str.len().fillna(0)
    df['body_len'] = df['body'].str.len().fillna(0)
    df['word_count'] = df['body'].str.split().str.len().fillna(0)
    
    # B. Ratios (GBM loves these)
    df['title_body_ratio'] = df['title_len'] / (df['body_len'] + 1)
    
    # C. Special Characters (Vectorized counts)
    # Exclamation/Questions (Hype detection)
    df['num_exclaim'] = df['title'].str.count('!')
    df['num_question'] = df['title'].str.count('\?')
    df['num_upper'] = df['title'].str.findall(r'[A-Z]').str.len()
    df['title_caps_ratio'] = df['num_upper'] / (df['title_len'] + 1)
    
    # D. "Rich" Elements
    df['num_special_chars'] = df['body'].apply(lambda x: len(re.findall(r'[^\w\s,.]', str(x)))) # measures "visual clutter" or "formatting density"
    df['has_url'] = df['body'].str.contains('http', case=False).astype(int)
    df['num_paragraphs'] = df['body'].str.count('\n\n') + 1
    
    return df

def extract_sentiment_features(df):
    print("Extracting Sentiment (VADER)...")
    analyzer = SentimentIntensityAnalyzer()
    
    # We apply this row-wise because VADER is not vectorized
    # But we only do it once on the combined text
    def get_vader(row):
        # Focus on Title for sentiment (it's the hook)
        text = str(row['title']) 
        scores = analyzer.polarity_scores(text)
        return pd.Series([scores['compound'], scores['neg'], scores['neu'], scores['pos']])

    df[['sentiment_compound', 'sentiment_neg', 'sentiment_neu', 'sentiment_pos']] = df.apply(get_vader, axis=1)
    return df

def extract_domain_features(df):
    print("Extracting Domain Source...")
    
    def get_domain(text):
        if not isinstance(text, str): return 'self'
        match = re.search(r'http[s]?://(\S+)', text)
        if match:
            try:
                return tldextract.extract(match.group(1)).domain
            except:
                return 'unknown'
        return 'self' # It's a text-only post

    df['domain_name'] = df['body'].apply(get_domain)
    
    # NOTE: You will Target Encode 'domain_name' later in the pipeline
    # Do not one-hot encode this (too many dimensions)
    return df

# --- 3. The "Time Travel" Fix ---

def fix_time_features(df):
    print("Processing Time (Sequence Only)...")
    # Fix mixed scales: 1.3B (Reddit IDs) vs 2M (Row IDs)

    def smart_decode(x):
        s = str(x)
        if s.isdigit(): 
            return 0 # It's just an index, no time info
        try: 
            return int(s, 36)
        except: 
            return 0
            
    df['id_sequence'] = df['id'].apply(smart_decode)
    return df

# --- Main Pipeline ---

def main():
    # Paths
    DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
    TRAIN_PATH = os.path.join(DATA_DIR, 'train.csv')
    TEST_PATH = os.path.join(DATA_DIR, 'test.csv')
    TRAIN_OUT = os.path.join(DATA_DIR, 'train_processed.csv')
    TEST_OUT = os.path.join(DATA_DIR, 'test_processed.csv')

    print(f"Loading data from {TRAIN_PATH} and {TEST_PATH}...")
    
    # 1. Load
    try:
        train = pd.read_csv(TRAIN_PATH).fillna('')
        test = pd.read_csv(TEST_PATH).fillna('')
    except FileNotFoundError as e:
        print(f"Error loading files: {e}")
        return
    
    # 2. Clean Text (For Transformer)
    print("Cleaning Text...")
    train['text_clean'] = (train['title'] + " " + train['body']).progress_apply(preprocess_text_smart)
    test['text_clean'] = (test['title'] + " " + test['body']).progress_apply(preprocess_text_smart)
    
    # 3. Extract Metadata (For GBM)
    for df in [train, test]:
        extract_structural_features(df)
        extract_sentiment_features(df)
        extract_domain_features(df)
        extract_advanced_features(df) # V3 features

    # --- 4. Pareto Optimization ---
    print("Applying Skew Correction (Log1p)...")
    skewed_cols = ['body_len', 'word_count', 'num_special_chars', 'num_tickers', 'num_paragraphs']
    for col in skewed_cols:
        if col in train.columns:
            train[col] = np.log1p(train[col])
            test[col] = np.log1p(test[col])

    print("Generating Embeddings (BGE-Large) & PCA...")
    # Load BAAI/bge-large-en-v1.5 (High Performance, 1024 dims)
    print("Loading SentenceTransformer model (BGE-Large) with FP16...")
    model = SentenceTransformer('BAAI/bge-large-en-v1.5', device='cuda')
    model.half() # Use Half Precision for 2x Speed
    
    # Generate embeddings (1024-dim)
    # Normalize is crucial for BGE / Cosine Similarity tasks
    # Increased batch size to 64 for speed (fp16 allows larger batches)
    train_emb = model.encode(train['text_clean'].tolist(), batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    test_emb = model.encode(test['text_clean'].tolist(), batch_size=64, show_progress_bar=True, normalize_embeddings=True)

    # PCA to 64 dims (Winner of Phase 8 Experiment)
    print("Running PCA...")
    pca = PCA(n_components=64, random_state=42)
    train_pca = pca.fit_transform(train_emb)
    test_pca = pca.transform(test_emb)

    pca_cols = [f'pca_{i}' for i in range(64)]
    train[pca_cols] = train_pca
    test[pca_cols] = test_pca
        
    # 5. Target Transformation
    if 'score' in train.columns:
        train['score_log'] = np.log1p(train['score'])

    # 5. Save for Modeling
    # We save EVERYTHING. 
    # The Transformer script will load 'text_clean' & 'score_log'.
    # The GBM script will load the rest.
    
    print(f"Saving processed data to {TRAIN_OUT} and {TEST_OUT}...")
    train.to_csv(TRAIN_OUT, index=False)
    test.to_csv(TEST_OUT, index=False)
    print("Done!")

if __name__ == "__main__":
    main()
