import { useState } from "react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Cell,
  PieChart,
  Pie,
} from "recharts";
import { Card, CardHeader, CardContent, Badge } from "../components/UI";
import { featureImportances, featureCategories } from "../data/projectData";

const CustomTooltip = ({ active, payload, label }) => {
  if (active && payload?.length) {
    return (
      <div className="rounded-lg border border-border bg-surface-light px-3 py-2 text-xs shadow-xl">
        <p className="font-medium text-text-primary">{label}</p>
        <p className="text-text-secondary">
          Importance: {payload[0].value.toFixed(6)}
        </p>
        {payload[0].payload?.category && (
          <p className="text-text-secondary">
            Category: {payload[0].payload.category}
          </p>
        )}
      </div>
    );
  }
  return null;
};

const categoryColorMap = {
  Structural: "#3b82f6",
  Sentiment: "#f59e0b",
  Community: "#ec4899",
  Domain: "#10b981",
  Temporal: "#8b5cf6",
};

export default function Features() {
  const [activeCategory, setActiveCategory] = useState("All");

  const filteredFeatures =
    activeCategory === "All"
      ? featureImportances
      : featureImportances.filter((f) => f.category === activeCategory);

  const categoryTotals = featureImportances.reduce((acc, f) => {
    acc[f.category] = (acc[f.category] || 0) + f.importance;
    return acc;
  }, {});

  const pieData = Object.entries(categoryTotals).map(([name, value]) => ({
    name,
    value,
    color: categoryColorMap[name] || "#6b7280",
  }));

  const highCorrelations = [
    { pair: "word_count ↔ body_len", value: ">0.9" },
    { pair: "auth_gender ↔ auth_age", value: ">0.9" },
  ];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-text-primary">Feature Analysis</h1>
        <p className="mt-1 text-sm text-text-secondary">
          Feature importance scores and category breakdown from LightGBM
        </p>
      </div>

      {/* Category Filter */}
      <div className="flex flex-wrap gap-2">
        <button
          onClick={() => setActiveCategory("All")}
          className={`rounded-full border px-3 py-1.5 text-xs font-medium transition-all ${
            activeCategory === "All"
              ? "border-brand-600/50 bg-brand-600/15 text-brand-400"
              : "border-border bg-surface-light text-text-secondary hover:text-text-primary"
          }`}
        >
          All Features ({featureImportances.length})
        </button>
        {featureCategories.map((cat) => (
          <button
            key={cat.name}
            onClick={() => setActiveCategory(cat.name)}
            className={`rounded-full border px-3 py-1.5 text-xs font-medium transition-all ${
              activeCategory === cat.name
                ? "border-opacity-50 bg-opacity-15"
                : "border-border bg-surface-light text-text-secondary hover:text-text-primary"
            }`}
            style={
              activeCategory === cat.name
                ? {
                    borderColor: `${cat.color}80`,
                    background: `${cat.color}20`,
                    color: cat.color,
                  }
                : {}
            }
          >
            {cat.name} ({cat.features.length})
          </button>
        ))}
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        {/* Feature Importance Bar Chart */}
        <Card className="lg:col-span-2">
          <CardHeader>
            <h2 className="text-sm font-semibold text-text-primary">
              Feature Importances
              {activeCategory !== "All" && (
                <span className="ml-2 text-text-secondary font-normal">
                  — {activeCategory}
                </span>
              )}
            </h2>
          </CardHeader>
          <CardContent>
            <ResponsiveContainer width="100%" height={400}>
              <BarChart
                data={filteredFeatures}
                margin={{ top: 5, right: 5, bottom: 60, left: 0 }}
              >
                <XAxis
                  dataKey="feature"
                  tick={{ fill: "#9ca3af", fontSize: 10 }}
                  axisLine={{ stroke: "#2d2d4a" }}
                  tickLine={false}
                  angle={-45}
                  textAnchor="end"
                  height={80}
                />
                <YAxis
                  tick={{ fill: "#9ca3af", fontSize: 10 }}
                  axisLine={{ stroke: "#2d2d4a" }}
                  tickLine={false}
                />
                <Tooltip content={<CustomTooltip />} />
                <Bar dataKey="importance" radius={[4, 4, 0, 0]}>
                  {filteredFeatures.map((entry, idx) => (
                    <Cell
                      key={idx}
                      fill={categoryColorMap[entry.category] || "#6b7280"}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </CardContent>
        </Card>

        {/* Category Pie */}
        <Card>
          <CardHeader>
            <h2 className="text-sm font-semibold text-text-primary">
              Category Distribution
            </h2>
          </CardHeader>
          <CardContent className="flex flex-col items-center">
            <ResponsiveContainer width="100%" height={220}>
              <PieChart>
                <Pie
                  data={pieData}
                  cx="50%"
                  cy="50%"
                  innerRadius={50}
                  outerRadius={85}
                  paddingAngle={3}
                  dataKey="value"
                  stroke="none"
                >
                  {pieData.map((entry, idx) => (
                    <Cell key={idx} fill={entry.color} />
                  ))}
                </Pie>
                <Tooltip
                  formatter={(val) => val.toFixed(4)}
                  contentStyle={{
                    background: "#1a1a2e",
                    border: "1px solid #2d2d4a",
                    borderRadius: "8px",
                    fontSize: "12px",
                  }}
                />
              </PieChart>
            </ResponsiveContainer>
            <div className="mt-2 space-y-2 w-full">
              {pieData
                .sort((a, b) => b.value - a.value)
                .map((cat) => (
                  <div key={cat.name} className="flex items-center gap-2">
                    <span
                      className="h-2.5 w-2.5 shrink-0 rounded-full"
                      style={{ background: cat.color }}
                    />
                    <span className="flex-1 text-xs text-text-primary">{cat.name}</span>
                    <span className="text-xs font-mono text-text-secondary">
                      {cat.value.toFixed(4)}
                    </span>
                  </div>
                ))}
            </div>
          </CardContent>
        </Card>
      </div>

      {/* Feature Categories Detail + Correlations */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        {/* Feature Categories */}
        <Card className="lg:col-span-2">
          <CardHeader>
            <h2 className="text-sm font-semibold text-text-primary">
              Feature Category Details
            </h2>
          </CardHeader>
          <CardContent className="space-y-4">
            {featureCategories.map((cat) => (
              <div
                key={cat.name}
                className="rounded-lg border border-border bg-surface p-4"
              >
                <div className="flex items-center gap-3 mb-2">
                  <span
                    className="h-3 w-3 rounded-full"
                    style={{ background: cat.color }}
                  />
                  <h3 className="text-sm font-semibold text-text-primary">
                    {cat.name}
                  </h3>
                  <Badge
                    color={
                      cat.name === "Structural"
                        ? "blue"
                        : cat.name === "Sentiment"
                        ? "orange"
                        : cat.name === "Community"
                        ? "pink"
                        : cat.name === "Domain"
                        ? "green"
                        : cat.name === "Temporal"
                        ? "brand"
                        : "red"
                    }
                  >
                    {cat.features.length} features
                  </Badge>
                </div>
                <p className="text-xs text-text-secondary mb-3">{cat.description}</p>
                <div className="flex flex-wrap gap-1.5">
                  {cat.features.slice(0, 10).map((f) => (
                    <span
                      key={f}
                      className="rounded border border-border bg-surface-light px-2 py-0.5 text-[10px] font-mono text-text-secondary"
                    >
                      {f}
                    </span>
                  ))}
                  {cat.features.length > 10 && (
                    <span className="rounded border border-border bg-surface-lighter px-2 py-0.5 text-[10px] text-text-secondary">
                      +{cat.features.length - 10} more
                    </span>
                  )}
                </div>
              </div>
            ))}
          </CardContent>
        </Card>

        {/* Correlations & Notes */}
        <Card>
          <CardHeader>
            <h2 className="text-sm font-semibold text-text-primary">
              High Correlations
            </h2>
            <p className="mt-0.5 text-xs text-text-secondary">
              Feature pairs with &gt;0.9 correlation
            </p>
          </CardHeader>
          <CardContent className="space-y-3">
            {highCorrelations.map((corr, idx) => (
              <div
                key={idx}
                className="rounded-lg border border-accent-orange/30 bg-accent-orange/5 p-3"
              >
                <p className="text-xs font-mono font-medium text-text-primary">
                  {corr.pair}
                </p>
                <p className="mt-1 text-xs text-accent-orange">
                  Correlation: {corr.value}
                </p>
              </div>
            ))}

            <div className="mt-4 rounded-lg bg-surface p-3">
              <h3 className="text-xs font-semibold text-text-primary mb-2">
                Preprocessing Notes
              </h3>
              <div className="space-y-1.5">
                {[
                  "Log1p applied to skewed features (body_len, word_count, etc.)",
                  "Target encoding with K-Fold smoothing (m=10)",
                  "BGE embeddings normalized (cosine)",
                  "StandardScaler on meta features",
                  "Score target: log1p transformation",
                ].map((note, idx) => (
                  <div key={idx} className="flex items-start gap-2">
                    <span className="mt-1 h-1.5 w-1.5 shrink-0 rounded-full bg-brand-500" />
                    <span className="text-xs text-text-secondary">{note}</span>
                  </div>
                ))}
              </div>
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
