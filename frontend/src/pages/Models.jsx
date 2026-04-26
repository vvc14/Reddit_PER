import { Brain, BarChart3, TrendingUp, Cpu, Database, Zap, Layers } from "lucide-react";
import { Card, CardHeader, CardContent, Badge } from "../components/UI";
import { models } from "../data/projectData";

const iconMap = {
  brain: Brain,
  "chart-bar": BarChart3,
  "trending-up": TrendingUp,
};

const modelDetails = [
  {
    ...models[0],
    architecture: "Transformer Encoder",
    trainingDetails: [
      "Model: microsoft/deberta-v3-small",
      "Max sequence length: 384 tokens",
      "Batch size: 16 (train), 32 (eval)",
      "Learning rate: 2e-5",
      "Epochs: 2 with early stopping (patience=3)",
      "FP16 mixed precision training",
      "HuggingFace Trainer API",
    ],
    featureFlow: [
      "Clean text (title + body combined)",
      "AutoTokenizer with padding & truncation",
      "Input IDs + Attention Mask → Model",
      "Single regression head (num_labels=1)",
      "Log1p target transformation",
    ],
  },
  {
    ...models[1],
    architecture: "Linear Regression (L2)",
    trainingDetails: [
      "Ridge with alpha=2.0 (optimized)",
      "TF-IDF Word: 1-2 grams, 20K features",
      "TF-IDF Char: 2-4 grams, 10K features",
      "Combined: 30K sparse features + 78 meta",
      "StandardScaler on meta features",
      "K-Fold target encoding (m=10 smoothing)",
    ],
    featureFlow: [
      "Text → TF-IDF (word + char n-grams)",
      "Meta features (14 structural/sentiment)",
      "PCA embeddings (64 dims)",
      "hstack([TF-IDF, Meta]) → Ridge",
      "Log1p target, expm1 inverse",
    ],
  },
  {
    ...models[2],
    architecture: "Gradient Boosted Trees",
    trainingDetails: [
      "LGBMRegressor (n_estimators=1000)",
      "Learning rate: 0.05",
      "Num leaves: 31",
      "TruncatedSVD: 128 components on TF-IDF",
      "Feature set: SVD + Meta + PCA Embeddings",
      "Random state: 42 (reproducible)",
    ],
    featureFlow: [
      "TF-IDF → TruncatedSVD (128 dims)",
      "Meta features (14 columns)",
      "PCA embeddings (64 dims)",
      "hstack([SVD, Meta]) → LightGBM",
      "Log1p target, expm1 inverse",
    ],
  },
];

export default function Models() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-text-primary">Models</h1>
        <p className="mt-1 text-sm text-text-secondary">
          Detailed comparison of the three ensemble models
        </p>
      </div>

      {/* Ensemble Overview */}
      <Card>
        <CardContent className="py-4">
          <div className="flex flex-col items-center gap-3 sm:flex-row sm:justify-center">
            <div className="flex items-center gap-6">
              {models.map((m) => (
                <div key={m.id} className="flex items-center gap-2">
                  <span
                    className="h-3 w-3 rounded-full"
                    style={{ background: m.color }}
                  />
                  <span className="text-sm font-medium text-text-primary">
                    {m.name}
                  </span>
                  <span className="text-xs text-text-secondary">
                    ({(m.weight * 100).toFixed(0)}%)
                  </span>
                </div>
              ))}
            </div>
            <div className="h-4 w-px bg-border hidden sm:block" />
            <div className="flex items-center gap-2">
              <Layers className="h-4 w-4 text-accent-red" />
              <span className="text-sm font-semibold text-accent-red">
                Platinum Ensemble
              </span>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Model Cards */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {modelDetails.map((model) => {
          const Icon = iconMap[model.icon] || Brain;

          return (
            <Card
              key={model.id}
              className="overflow-hidden"
            >
              {/* Header with color accent */}
              <div
                className="px-5 py-4"
                style={{
                  background: `linear-gradient(135deg, ${model.color}15, transparent)`,
                  borderBottom: `2px solid ${model.color}30`,
                }}
              >
                <div className="flex items-center gap-3">
                  <div
                    className="flex h-10 w-10 items-center justify-center rounded-lg"
                    style={{ background: `${model.color}20`, color: model.color }}
                  >
                    <Icon className="h-5 w-5" />
                  </div>
                  <div>
                    <h3 className="text-sm font-bold text-text-primary">
                      {model.name}
                    </h3>
                    <div className="flex items-center gap-2 mt-0.5">
                      <Badge color={model.id === "deberta" ? "brand" : model.id === "ridge" ? "blue" : "green"}>
                        {model.type}
                      </Badge>
                      <span className="text-xs text-text-secondary">
                        Weight: {(model.weight * 100).toFixed(0)}%
                      </span>
                    </div>
                  </div>
                </div>
                <p className="mt-3 text-xs text-text-secondary">
                  {model.description}
                </p>
              </div>

              <CardContent className="space-y-4">
                {/* Architecture */}
                <div>
                  <div className="flex items-center gap-2 mb-2">
                    <Cpu className="h-3.5 w-3.5 text-text-secondary" />
                    <h4 className="text-xs font-semibold text-text-primary uppercase tracking-wider">
                      Architecture
                    </h4>
                  </div>
                  <p className="text-xs text-text-secondary">{model.architecture}</p>
                </div>

                {/* Training Details */}
                <div>
                  <div className="flex items-center gap-2 mb-2">
                    <Zap className="h-3.5 w-3.5 text-text-secondary" />
                    <h4 className="text-xs font-semibold text-text-primary uppercase tracking-wider">
                      Training Config
                    </h4>
                  </div>
                  <div className="space-y-1.5">
                    {model.trainingDetails.map((detail, idx) => (
                      <div key={idx} className="flex items-start gap-2">
                        <span
                          className="mt-1 h-1.5 w-1.5 shrink-0 rounded-full"
                          style={{ background: model.color }}
                        />
                        <span className="text-xs text-text-secondary font-mono">
                          {detail}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Feature Flow */}
                <div>
                  <div className="flex items-center gap-2 mb-2">
                    <Database className="h-3.5 w-3.5 text-text-secondary" />
                    <h4 className="text-xs font-semibold text-text-primary uppercase tracking-wider">
                      Feature Flow
                    </h4>
                  </div>
                  <div className="space-y-1">
                    {model.featureFlow.map((step, idx) => (
                      <div key={idx} className="flex items-center gap-2">
                        <span
                          className="flex h-5 w-5 shrink-0 items-center justify-center rounded text-[10px] font-bold text-white"
                          style={{ background: model.color }}
                        >
                          {idx + 1}
                        </span>
                        <span className="text-xs text-text-secondary">{step}</span>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Key Parameters */}
                <div>
                  <div className="flex items-center gap-2 mb-2">
                    <Brain className="h-3.5 w-3.5 text-text-secondary" />
                    <h4 className="text-xs font-semibold text-text-primary uppercase tracking-wider">
                      Key Parameters
                    </h4>
                  </div>
                  <div className="grid grid-cols-2 gap-2">
                    {Object.entries(model.params).map(([key, val]) => (
                      <div
                        key={key}
                        className="rounded-lg bg-surface p-2"
                      >
                        <p className="text-[10px] text-text-secondary uppercase">
                          {key.replace(/([A-Z])/g, " $1").trim()}
                        </p>
                        <p className="text-xs font-mono font-medium text-text-primary">
                          {val}
                        </p>
                      </div>
                    ))}
                  </div>
                </div>
              </CardContent>
            </Card>
          );
        })}
      </div>
    </div>
  );
}
