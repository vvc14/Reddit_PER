# Reddit Post Engagement Prediction

A machine learning project for predicting Reddit post engagement scores based on textual content, titles, and metadata features.

## 📋 Overview

This project was developed for a machine learning competition focused on predicting the engagement level (upvote scores) of Reddit posts. The challenge emphasizes robust modeling, generalization, and sound ML reasoning across diverse Reddit communities with varying participation patterns.

### Problem Statement

Given the titles and bodies of Reddit posts, predict the engagement scores. The test data comes from a different time period than the training data, ensuring predictions are made on unseen posts and requiring models to learn transferable textual signals rather than community-specific heuristics.

### Evaluation Metric

- **Mean Absolute Error (MAE)**
- Submission format: `id`, `score` columns

### Dataset

| Split | Size | Description |
|-------|------|-------------|
| Training | 40,000 posts | Posts with known scores |
| Test | 15,000 posts | Posts with hidden scores |

Each sample includes:
- `id`: Unique post identifier
- `title`: The post title
- `body`: The main body of the post
- `score`: The engagement score (training only)

> **⚠️ Data Access Notice**: The Reddit dataset used in this project is **not included** in this repository due to licensing and privacy restrictions. Users must obtain their own dataset in the expected format to run this code.

## 🏗️ Project Architecture

The solution employs a **multi-model ensemble** approach combining:

1. **DeBERTa-v3 Transformer** - Deep learning model for semantic understanding
2. **Ridge Regression** - Linear model with TF-IDF features
3. **LightGBM** - Gradient boosting for structured features

```
┌─────────────────────────────────────────────────────────────┐
│                     Input: Reddit Posts                      │
│                    (title + body text)                       │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    Preprocessing Pipeline                    │
│  • Text cleaning (HTML, URLs, Markdown)                      │
│  • Feature extraction (structural, sentiment, domain)        │
│  • BGE-Large embeddings + PCA (64 dims)                      │
│  • Target encoding for categorical features                  │
└─────────────────────────────────────────────────────────────┘
                              │
              ┌───────────────┼───────────────┐
              ▼               ▼               ▼
    ┌─────────────────┐ ┌─────────────┐ ┌─────────────┐
    │   DeBERTa-v3    │ │    Ridge    │ │  LightGBM   │
    │  (Transformer)  │ │ (TF-IDF +   │ │  (SVD +     │
    │                 │ │   Meta)     │ │   Meta)     │
    └─────────────────┘ └─────────────┘ └─────────────┘
              │               │               │
              └───────────────┼───────────────┘
                              ▼
    ┌─────────────────────────────────────────────────────────┐
    │              Platinum Ensemble                          │
    │    0.42 × Ridge + 0.28 × LightGBM + 0.30 × DeBERTa      │
    └─────────────────────────────────────────────────────────┘
                              │
                              ▼
    ┌─────────────────────────────────────────────────────────┐
    │                   Final Prediction                       │
    │                    (engagement score)                    │
    └─────────────────────────────────────────────────────────┘
```

## 📁 Project Structure

```
ML_Challenge_New/
├── src/                        # Main source code
│   ├── preprocess.py           # Data preprocessing & feature engineering
│   ├── train_deberta.py        # DeBERTa transformer training
│   ├── train_ridge.py          # Ridge regression baseline
│   ├── train_ensemble.py       # Ensemble model training
│   ├── train_optimized.py      # Optimized model pipeline
│   ├── train_gb.py             # Gradient boosting training
│   ├── train_final.py          # Final model training
│   ├── tune_ensemble.py        # Ensemble weight optimization
│   ├── analyze_features.py     # Feature importance analysis
│   ├── benchmark_new_deberta.py # DeBERTa benchmarking
│   ├── colab_train.py          # Colab-compatible training script
│   ├── kaggle_train.py         # Kaggle-compatible training script
│   └── export_deberta_val.py   # Export DeBERTa validation predictions
├── experiments/                # Experimental scripts
│   ├── boost_ridge_features.py # Feature augmentation experiments
│   ├── compare_linear_architectures.py # Architecture comparison
│   ├── compare_ridge_vs_svr.py # Model comparison
│   ├── optimize_pca.py         # PCA dimensionality optimization
│   └── optimize_tfidf.py       # TF-IDF parameter optimization
├── data/                       # Data directory
│   ├── train.csv               # Training data (raw)
│   ├── test.csv                # Test data (raw)
│   ├── sample_submissison.csv  # Sample submission format
│   └── *.csv                   # Generated submissions
├── deberta_checkpoints/        # Model checkpoints (gitignored)
├── temp/                       # Temporary files (gitignored)
├── .genkit/                    # Genkit runtime (gitignored)
├── requirements.txt            # Python dependencies
├── .gitignore                  # Git ignore rules
└── README.md                   # This file
```

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- CUDA-compatible GPU (recommended for DeBERTa training)
- 16GB+ RAM recommended

### Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd ML_Challenge_New

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download required NLTK data (for textblob)
python -c "import nltk; nltk.download('punkt'); nltk.download('averaged_perceptron_tagger')"
```

### Usage

#### 0. Prepare Your Data

Place your dataset files in the `data/` directory:

| File | Description |
|------|-------------|
| `train.csv` | Training data with columns: `id`, `title`, `body`, `score` |
| `test.csv` | Test data with columns: `id`, `title`, `body` |

> **Note**: The data directory includes a `.gitkeep` file with detailed format specifications.

#### 1. Preprocessing

```bash
python src/preprocess.py
```

This script:
- Cleans and normalizes text
- Extracts structural features (length, capitalization, etc.)
- Computes sentiment features (VADER)
- Extracts domain features with target encoding
- Generates BGE-Large embeddings with PCA reduction
- Saves processed data to `data/train_processed.csv` and `data/test_processed.csv`

#### 2. Train DeBERTa Model

```bash
python src/train_deberta.py
```

Trains the DeBERTa-v3 transformer model and saves:
- Checkpoints to `deberta_checkpoints/`
- Predictions to `data/submission_deberta.csv`

#### 3. Train Ensemble Model

```bash
python src/train_ensemble.py
```

Trains the Ridge + LightGBM ensemble and produces:
- `data/submission_ensemble.csv` - Basic ensemble
- `data/submission_platinum.csv` - Full ensemble with DeBERTa

#### 4. Full Pipeline

```bash
# Run all steps in sequence
python src/preprocess.py
python src/train_deberta.py
python src/train_ensemble.py
```

## 🔬 Feature Engineering

### Structural Features
- Title/body length, word count
- Capitalization ratios
- Special character counts
- Paragraph/exclamation/question counts

### Sentiment Features (VADER)
- Compound, positive, negative, neutral scores

### Domain Features
- Target-encoded domain names (e.g., bloomberg, reuters)

### Community-Specific Features
- AITA demographics extraction (age, gender patterns)
- WSB financial signals (ticker symbols, hype indicators)

### Embeddings
- BGE-Large-en-v1.5 (1024-dim) → PCA → 64-dim

## 📊 Model Details

### DeBERTa-v3 Small
- Max sequence length: 384 tokens
- Batch size: 16
- Learning rate: 2e-5
- Epochs: 2
- Early stopping patience: 3

### Ridge Regression
- TF-IDF: Word (1-2 grams, 20k features) + Char (2-4 grams, 10k features)
- Alpha: 2.0 (optimized)

### LightGBM
- SVD-reduced text features (128 components)
- 1000 estimators, learning rate: 0.05
- 31 leaves

### Ensemble Weights (Optimized)
| Model | Weight |
|-------|--------|
| Ridge | 0.42 |
| LightGBM | 0.28 |
| DeBERTa | 0.30 |

## 📈 Experiments

The `experiments/` directory contains scripts for:
- **boost_ridge_features.py**: Testing additional Reddit-specific features
- **compare_linear_architectures.py**: Comparing different linear models
- **compare_ridge_vs_svr.py**: Ridge vs SVR comparison
- **optimize_pca.py**: Finding optimal PCA dimensions
- **optimize_tfidf.py**: TF-IDF parameter tuning

## 📄 Output Files

| File | Description |
|------|-------------|
| `submission_ridge.csv` | Ridge-only predictions |
| `submission_ensemble.csv` | Ridge + LightGBM ensemble |
| `submission_deberta.csv` | DeBERTa-only predictions |
| `submission_platinum.csv` | Full 3-model ensemble (best) |
| `submission_optimized.csv` | Hyperparameter-optimized model |
| `best_params_ensemble.json` | Optimized hyperparameters |

## 🔧 Configuration

Key parameters can be adjusted in the source files:

### preprocess.py
```python
model = SentenceTransformer('BAAI/bge-large-en-v1.5', device='cuda')
pca = PCA(n_components=64, random_state=42)
```

### train_deberta.py
```python
MAX_LEN = 384
BATCH_SIZE = 16
LR = 2e-5
EPOCHS = 2
```

### train_ensemble.py
```python
ridge = Ridge(alpha=2.0)
lgbm = LGBMRegressor(n_estimators=1000, learning_rate=0.05)
```

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Dataset provided by the competition organizers
- Built with Hugging Face Transformers, scikit-learn, and LightGBM
- Sentiment analysis using VADER and TextBlob

## 📧 Contact

For questions or collaboration, please open an issue on this repository.
