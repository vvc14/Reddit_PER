export const projectInfo = {
  name: "Reddit Engagement Predictor",
  tagline: "Multi-model ensemble for predicting Reddit post engagement scores",
  metric: "MAE",
  dataset: {
    trainSize: 40000,
    testSize: 15000,
    columns: ["id", "title", "body", "score"],
  },
};

export const models = [
  {
    id: "deberta",
    name: "DeBERTa-v3 Small",
    type: "Transformer",
    description: "Deep learning model for semantic understanding of post content",
    color: "#8b5cf6",
    weight: 0.30,
    params: {
      maxLen: 384,
      batchSize: 16,
      learningRate: "2e-5",
      epochs: 2,
      earlyStopping: 3,
    },
    features: "Clean text (title + body)",
    icon: "brain",
  },
  {
    id: "ridge",
    name: "Ridge Regression",
    type: "Linear Model",
    description: "Linear model with TF-IDF word + character n-gram features",
    color: "#3b82f6",
    weight: 0.42,
    params: {
      alpha: 2.0,
      wordNgrams: "1-2",
      wordFeatures: "20,000",
      charNgrams: "2-4",
      charFeatures: "10,000",
    },
    features: "TF-IDF (word + char) + Meta features",
    icon: "chart-bar",
  },
  {
    id: "lgbm",
    name: "LightGBM",
    type: "Gradient Boosting",
    description: "Gradient boosting on SVD-reduced text + structured features",
    color: "#10b981",
    weight: 0.28,
    params: {
      nEstimators: 1000,
      learningRate: 0.05,
      numLeaves: 31,
      svdComponents: 128,
    },
    features: "SVD(text) + Meta + Embeddings",
    icon: "trending-up",
  },
];

export const featureImportances = [
  { feature: "id_trend_norm", importance: 0.818306, category: "Temporal" },
  { feature: "body_len", importance: 0.121577, category: "Structural" },
  { feature: "title_len", importance: 0.016202, category: "Structural" },
  { feature: "word_count", importance: 0.013973, category: "Structural" },
  { feature: "is_aita", importance: 0.011840, category: "Community" },
  { feature: "title_body_ratio", importance: 0.007190, category: "Structural" },
  { feature: "num_special_chars", importance: 0.004453, category: "Structural" },
  { feature: "num_question", importance: 0.002157, category: "Structural" },
  { feature: "domain_encoded", importance: 0.001786, category: "Domain" },
  { feature: "title_caps_ratio", importance: 0.000768, category: "Structural" },
  { feature: "num_tickers", importance: 0.000532, category: "Community" },
  { feature: "sentiment_pos", importance: 0.000305, category: "Sentiment" },
  { feature: "num_upper", importance: 0.000253, category: "Structural" },
  { feature: "sentiment_compound", importance: 0.000153, category: "Sentiment" },
  { feature: "sentiment_neu", importance: 0.000135, category: "Sentiment" },
  { feature: "auth_age", importance: 0.000114, category: "Community" },
  { feature: "sentiment_neg", importance: 0.000100, category: "Sentiment" },
  { feature: "auth_gender", importance: 0.000074, category: "Community" },
  { feature: "is_wsb_hype", importance: 0.000056, category: "Community" },
  { feature: "has_url", importance: 0.000028, category: "Structural" },
  { feature: "num_exclaim", importance: 0.000000, category: "Structural" },
];

export const featureCategories = [
  {
    name: "Structural",
    description: "Length, word count, capitalization, special characters",
    color: "#3b82f6",
    features: [
      "title_len",
      "body_len",
      "word_count",
      "title_body_ratio",
      "num_special_chars",
      "num_question",
      "num_exclaim",
      "num_upper",
      "title_caps_ratio",
      "has_url",
    ],
  },
  {
    name: "Sentiment",
    description: "VADER sentiment analysis scores from post titles",
    color: "#f59e0b",
    features: ["sentiment_compound", "sentiment_neg", "sentiment_neu", "sentiment_pos"],
  },
  {
    name: "Community",
    description: "AITA demographics, WSB financial signals, trend index",
    color: "#ec4899",
    features: ["is_aita", "auth_age", "auth_gender", "num_tickers", "is_wsb_hype"],
  },
  {
    name: "Domain",
    description: "Target-encoded domain names from linked URLs",
    color: "#10b981",
    features: ["domain_encoded"],
  },
  {
    name: "Temporal",
    description: "Reddit ID-based trend normalization (temporal signal)",
    color: "#8b5cf6",
    features: ["id_trend_norm"],
  },
  {
    name: "Embeddings",
    description: "BGE-Large-en-v1.5 → PCA(64 dims) semantic embeddings",
    color: "#ef4444",
    features: Array.from({ length: 64 }, (_, i) => `pca_${i}`),
  },
];

export const pipelineSteps = [
  {
    id: 1,
    name: "Input",
    description: "Raw Reddit posts with title + body text",
    icon: "file-text",
    color: "#6b7280",
  },
  {
    id: 2,
    name: "Preprocessing",
    description: "HTML/URL/Markdown cleanup, smart URL simplification",
    icon: "cleaning",
    color: "#f59e0b",
  },
  {
    id: 3,
    name: "Feature Extraction",
    description: "Structural, sentiment, domain, community features",
    icon: "extract",
    color: "#3b82f6",
  },
  {
    id: 4,
    name: "Embeddings",
    description: "BGE-Large-en-v1.5 (1024d) → PCA (64d)",
    icon: "vector",
    color: "#8b5cf6",
  },
  {
    id: 5,
    name: "Model Training",
    description: "Ridge + LightGBM + DeBERTa trained independently",
    icon: "model",
    color: "#10b981",
  },
  {
    id: 6,
    name: "Platinum Ensemble",
    description: "0.42×Ridge + 0.28×LGBM + 0.30×DeBERTa",
    icon: "merge",
    color: "#ef4444",
  },
  {
    id: 7,
    name: "Prediction",
    description: "Final engagement score output",
    icon: "target",
    color: "#ec4899",
  },
];

export const samplePosts = [
  {
    title: "AITA for telling my sister she can't bring her kids to my wedding?",
    body: "I (28M) am getting married in June. My sister (32F) has three kids under 5 and assumed they were invited. The venue has a strict no-children policy. I told her this and she got extremely upset, saying I'm excluding her family. I offered to pay for a babysitter but she said that's not the same. Now my parents are pressuring me to change venues.",
    expectedScore: 8542,
  },
  {
    title: "Just diamond handed GME through the dip 🚀🚀🚀",
    body: "YOLO! Bought 200 more shares at $45. Apes together strong! Tendies are coming. The squeeze has not been squoze. 💎🙌💎🙌",
    expectedScore: 3241,
  },
  {
    title: "What's the most useful skill you've learned during lockdown?",
    body: "Seriously asking - I've got so much free time and want to pick up something practical. Already tried sourdough and it's getting old. Thinking about coding or maybe a language?",
    expectedScore: 15678,
  },
  {
    title: "Bloomberg reports major tech layoffs continuing into Q2",
    body: "https://www.bloomberg.com/news/articles/tech-layoffs-2026 Q2 numbers are in and they're not pretty. Major companies continuing to trim workforce despite strong earnings.",
    expectedScore: 8934,
  },
];
