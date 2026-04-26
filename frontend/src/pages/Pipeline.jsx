export default function Pipeline() {
  const steps = [
    {
      id: 1,
      name: "Raw Input",
      subtitle: "Reddit Posts",
      description: "Raw Reddit posts with title + body text. 40K training, 15K test samples.",
      details: ["id: Unique post identifier", "title: Post title text", "body: Post body content", "score: Engagement score (train only)"],
      color: "#6b7280",
      icon: "📄",
    },
    {
      id: 2,
      name: "Text Cleaning",
      subtitle: "Transformer-Friendly",
      description: "Smart preprocessing that preserves semantic signals while removing noise.",
      details: ["HTML unescape & zero-width cleanup", "URL → [LINK: domain] simplification", "Markdown syntax removal (keep text)", "Preserve emojis & case for BERT/DeBERTa"],
      color: "#f59e0b",
      icon: "🧹",
    },
    {
      id: 3,
      name: "Feature Extraction",
      subtitle: "Multi-Source",
      description: "Extract structured, sentiment, domain, and community-specific features.",
      details: [
        "Structural: length, word count, caps ratio, special chars",
        "Sentiment: VADER compound/neg/neu/pos scores",
        "Domain: Target-encoded source domains",
        "Community: AITA demographics, WSB tickers/hype",
        "Temporal: Reddit ID trend normalization",
      ],
      color: "#3b82f6",
      icon: "⚙️",
    },
    {
      id: 4,
      name: "Embeddings",
      subtitle: "BGE-Large → PCA",
      description: "Semantic embeddings from BGE-Large-en-v1.5, reduced via PCA for efficiency.",
      details: [
        "Model: BAAI/bge-large-en-v1.5",
        "Raw: 1024-dimensional vectors",
        "FP16 encoding for 2× speed",
        "PCA reduction: 1024 → 64 dims",
        "Cosine normalization applied",
      ],
      color: "#8b5cf6",
      icon: "🧬",
    },
    {
      id: 5,
      name: "Three Model Paths",
      subtitle: "Independent Training",
      description: "Three diverse models trained independently on different feature representations.",
      details: [
        "Ridge: TF-IDF (word 1-2g + char 2-4g) + Meta → Linear",
        "LightGBM: SVD(128) + Meta + Embeddings → Boosting",
        "DeBERTa-v3: Clean text → Transformer (384 tokens)",
        "All models use log1p target transformation",
      ],
      color: "#10b981",
      icon: "🔀",
    },
    {
      id: 6,
      name: "Platinum Ensemble",
      subtitle: "Weighted Blend",
      description: "Optimized weighted combination of all three model predictions.",
      details: [
        "0.42 × Ridge Regression",
        "0.28 × LightGBM",
        "0.30 × DeBERTa-v3",
        "Weights optimized via validation MAE",
        "Final: max(0, round(blended))",
      ],
      color: "#ef4444",
      icon: "🏆",
    },
    {
      id: 7,
      name: "Final Prediction",
      subtitle: "Engagement Score",
      description: "Predicted upvote score for each test post, ready for submission.",
      details: [
        "Format: id, score columns",
        "Metric: Mean Absolute Error (MAE)",
        "Score clipped to ≥ 0",
        "Rounded to nearest integer",
      ],
      color: "#ec4899",
      icon: "🎯",
    },
  ];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-text-primary">ML Pipeline</h1>
        <p className="mt-1 text-sm text-text-secondary">
          End-to-end architecture from raw Reddit posts to engagement predictions
        </p>
      </div>

      {/* Architecture Flow */}
      <div className="relative">
        {/* Vertical connector line */}
        <div className="absolute left-8 top-0 bottom-0 w-px bg-border hidden md:block" />

        <div className="space-y-4">
          {steps.map((step, idx) => (
            <div key={step.id} className="relative">
              {/* Step card */}
              <div className="md:pl-20">
                <div
                  className="rounded-xl border border-border bg-surface-light overflow-hidden transition-all hover:border-opacity-60"
                  style={{ borderLeftColor: step.color, borderLeftWidth: "3px" }}
                >
                  {/* Step number badge - desktop */}
                  <div
                    className="absolute left-5 top-4 hidden md:flex h-6 w-6 items-center justify-center rounded-full text-xs font-bold text-white z-10"
                    style={{ background: step.color }}
                  >
                    {step.id}
                  </div>

                  <div className="p-5">
                    <div className="flex items-start gap-3">
                      {/* Mobile step number */}
                      <div
                        className="flex md:hidden h-8 w-8 shrink-0 items-center justify-center rounded-lg text-sm font-bold text-white"
                        style={{ background: step.color }}
                      >
                        {step.id}
                      </div>

                      <div className="flex-1 min-w-0">
                        <div className="flex items-center gap-2 flex-wrap">
                          <h3 className="text-sm font-semibold text-text-primary">
                            {step.name}
                          </h3>
                          <span
                            className="rounded-full px-2 py-0.5 text-xs font-medium"
                            style={{
                              background: `${step.color}20`,
                              color: step.color,
                            }}
                          >
                            {step.subtitle}
                          </span>
                        </div>
                        <p className="mt-1 text-xs text-text-secondary">
                          {step.description}
                        </p>

                        <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
                          {step.details.map((detail, dIdx) => (
                            <div
                              key={dIdx}
                              className="flex items-start gap-2 rounded-lg bg-surface p-2"
                            >
                              <span
                                className="mt-0.5 h-1.5 w-1.5 shrink-0 rounded-full"
                                style={{ background: step.color }}
                              />
                              <span className="text-xs text-text-secondary">
                                {detail}
                              </span>
                            </div>
                          ))}
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              </div>

              {/* Connector arrow */}
              {idx < steps.length - 1 && (
                <div className="flex justify-center md:justify-start md:pl-20 py-1">
                  <div className="flex flex-col items-center md:items-start md:pl-7">
                    <svg
                      className="h-4 w-4"
                      style={{ color: step.color }}
                      fill="none"
                      viewBox="0 0 24 24"
                      stroke="currentColor"
                      strokeWidth={2}
                    >
                      <path strokeLinecap="round" strokeLinejoin="round" d="M19 14l-7 7m0 0l-7-7m7 7V3" />
                    </svg>
                  </div>
                </div>
              )}
            </div>
          ))}
        </div>
      </div>

      {/* Three Model Paths Diagram */}
      <div className="rounded-xl border border-border bg-surface-light p-5">
        <h2 className="text-sm font-semibold text-text-primary mb-4">Model Fork Diagram</h2>
        <div className="flex flex-col items-center gap-2">
          {/* Input */}
          <div className="rounded-lg bg-surface-lighter px-6 py-2 text-xs font-medium text-text-primary border border-border">
            Preprocessed Data
          </div>
          <svg className="h-6 w-6 text-text-secondary" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M19 14l-7 7m0 0l-7-7" />
          </svg>

          {/* Fork */}
          <div className="flex items-start gap-2 w-full max-w-3xl">
            {/* Connector lines */}
            <div className="hidden lg:flex justify-center w-full -mb-2">
              <svg width="600" height="30" className="text-border">
                <line x1="300" y1="0" x2="100" y2="28" stroke="currentColor" strokeWidth="1" />
                <line x1="300" y1="0" x2="300" y2="28" stroke="currentColor" strokeWidth="1" />
                <line x1="300" y1="0" x2="500" y2="28" stroke="currentColor" strokeWidth="1" />
              </svg>
            </div>
          </div>

          <div className="grid w-full max-w-3xl grid-cols-1 gap-3 lg:grid-cols-3">
            {/* Ridge */}
            <div className="rounded-lg border-2 border-accent-blue/30 bg-accent-blue/5 p-4 text-center">
              <div className="text-lg font-bold text-accent-blue">Ridge</div>
              <div className="mt-1 text-xs text-text-secondary">TF-IDF + Meta</div>
              <div className="mt-2 text-xs font-mono text-accent-blue">α = 2.0</div>
              <div className="mt-1 text-xs text-text-secondary">Weight: 42%</div>
            </div>

            {/* LightGBM */}
            <div className="rounded-lg border-2 border-accent-green/30 bg-accent-green/5 p-4 text-center">
              <div className="text-lg font-bold text-accent-green">LightGBM</div>
              <div className="mt-1 text-xs text-text-secondary">SVD + Meta + Emb</div>
              <div className="mt-2 text-xs font-mono text-accent-green">lr=0.05, n=1000</div>
              <div className="mt-1 text-xs text-text-secondary">Weight: 28%</div>
            </div>

            {/* DeBERTa */}
            <div className="rounded-lg border-2 border-brand-500/30 bg-brand-500/5 p-4 text-center">
              <div className="text-lg font-bold text-brand-400">DeBERTa-v3</div>
              <div className="mt-1 text-xs text-text-secondary">Clean Text</div>
              <div className="mt-2 text-xs font-mono text-brand-400">lr=2e-5, ep=2</div>
              <div className="mt-1 text-xs text-text-secondary">Weight: 30%</div>
            </div>
          </div>

          {/* Merge */}
          <svg className="h-6 w-6 text-text-secondary" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M19 14l-7 7m0 0l-7-7" />
          </svg>
          <div className="rounded-lg bg-accent-red/10 border-2 border-accent-red/30 px-6 py-3 text-center">
            <div className="text-sm font-bold text-accent-red">Platinum Ensemble</div>
            <div className="mt-1 text-xs font-mono text-text-secondary">
              0.42×R + 0.28×L + 0.30×D
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
