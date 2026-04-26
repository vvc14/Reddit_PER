import {
  Database,
  Brain,
  Target,
  TrendingUp,
  Layers,
  Zap,
  ArrowRight,
} from "lucide-react";
import { Link } from "react-router-dom";
import { StatCard, Card, CardHeader, CardContent, Badge } from "../components/UI";
import { projectInfo, models, featureImportances } from "../data/projectData";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
} from "recharts";

const topFeatures = featureImportances.slice(0, 8);

const ensembleData = models.map((m) => ({
  name: m.name.split(" ")[0],
  weight: m.weight,
  color: m.color,
}));

const categoryTotals = featureImportances.reduce((acc, f) => {
  acc[f.category] = (acc[f.category] || 0) + f.importance;
  return acc;
}, {});

const categoryData = Object.entries(categoryTotals).map(([name, value]) => {
  const colorMap = {
    Structural: "#3b82f6",
    Sentiment: "#f59e0b",
    Community: "#ec4899",
    Domain: "#10b981",
    Temporal: "#8b5cf6",
  };
  return { name, value, color: colorMap[name] || "#6b7280" };
});

const CustomTooltip = ({ active, payload, label }) => {
  if (active && payload?.length) {
    return (
      <div className="rounded-lg border border-border bg-surface-light px-3 py-2 text-xs shadow-xl">
        <p className="font-medium text-text-primary">{label}</p>
        <p className="text-text-secondary">
          Importance: {payload[0].value.toFixed(4)}
        </p>
      </div>
    );
  }
  return null;
};

export default function Dashboard() {
  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-2xl font-bold text-text-primary">Dashboard</h1>
        <p className="mt-1 text-sm text-text-secondary">
          {projectInfo.tagline}
        </p>
      </div>

      {/* Stats Grid */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          icon={Database}
          label="Training Posts"
          value="40,000"
          sub="With known engagement scores"
          color="blue"
        />
        <StatCard
          icon={Target}
          label="Test Posts"
          value="15,000"
          sub="Hidden scores for prediction"
          color="orange"
        />
        <StatCard
          icon={Layers}
          label="Ensemble Models"
          value="3"
          sub="Ridge + LightGBM + DeBERTa"
          color="green"
        />
        <StatCard
          icon={Zap}
          label="Metric"
          value="MAE"
          sub="Mean Absolute Error"
          color="brand"
        />
      </div>

      {/* Charts Row */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        {/* Feature Importance Chart */}
        <Card className="lg:col-span-2">
          <CardHeader>
            <div className="flex items-center justify-between">
              <div>
                <h2 className="text-sm font-semibold text-text-primary">
                  Top Feature Importances
                </h2>
                <p className="mt-0.5 text-xs text-text-secondary">
                  LightGBM feature importance scores
                </p>
              </div>
              <Link
                to="/features"
                className="flex items-center gap-1 text-xs text-brand-400 hover:text-brand-300"
              >
                View all <ArrowRight className="h-3 w-3" />
              </Link>
            </div>
          </CardHeader>
          <CardContent>
            <ResponsiveContainer width="100%" height={280}>
              <BarChart data={topFeatures} margin={{ top: 5, right: 5, bottom: 5, left: 0 }}>
                <XAxis
                  dataKey="feature"
                  tick={{ fill: "#9ca3af", fontSize: 10 }}
                  axisLine={{ stroke: "#2d2d4a" }}
                  tickLine={false}
                  angle={-30}
                  textAnchor="end"
                  height={60}
                />
                <YAxis
                  tick={{ fill: "#9ca3af", fontSize: 10 }}
                  axisLine={{ stroke: "#2d2d4a" }}
                  tickLine={false}
                />
                <Tooltip content={<CustomTooltip />} />
                <Bar dataKey="importance" radius={[4, 4, 0, 0]}>
                  {topFeatures.map((entry, idx) => (
                    <Cell
                      key={idx}
                      fill={
                        entry.category === "Temporal"
                          ? "#8b5cf6"
                          : entry.category === "Structural"
                          ? "#3b82f6"
                          : entry.category === "Community"
                          ? "#ec4899"
                          : entry.category === "Sentiment"
                          ? "#f59e0b"
                          : "#10b981"
                      }
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </CardContent>
        </Card>

        {/* Ensemble Weights Pie */}
        <Card>
          <CardHeader>
            <h2 className="text-sm font-semibold text-text-primary">
              Ensemble Weights
            </h2>
            <p className="mt-0.5 text-xs text-text-secondary">
              Platinum ensemble composition
            </p>
          </CardHeader>
          <CardContent className="flex flex-col items-center">
            <ResponsiveContainer width="100%" height={200}>
              <PieChart>
                <Pie
                  data={ensembleData}
                  cx="50%"
                  cy="50%"
                  innerRadius={55}
                  outerRadius={85}
                  paddingAngle={3}
                  dataKey="weight"
                  stroke="none"
                >
                  {ensembleData.map((entry, idx) => (
                    <Cell key={idx} fill={entry.color} />
                  ))}
                </Pie>
                <Tooltip
                  formatter={(val) => val.toFixed(2)}
                  contentStyle={{
                    background: "#1a1a2e",
                    border: "1px solid #2d2d4a",
                    borderRadius: "8px",
                    fontSize: "12px",
                  }}
                />
              </PieChart>
            </ResponsiveContainer>
            <div className="mt-2 flex flex-wrap justify-center gap-3">
              {ensembleData.map((m) => (
                <div key={m.name} className="flex items-center gap-1.5 text-xs">
                  <span
                    className="h-2.5 w-2.5 rounded-full"
                    style={{ background: m.color }}
                  />
                  <span className="text-text-secondary">
                    {m.name} ({(m.weight * 100).toFixed(0)}%)
                  </span>
                </div>
              ))}
            </div>
          </CardContent>
        </Card>
      </div>

      {/* Feature Categories + Quick Actions */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {/* Feature Category Breakdown */}
        <Card>
          <CardHeader>
            <h2 className="text-sm font-semibold text-text-primary">
              Feature Categories
            </h2>
            <p className="mt-0.5 text-xs text-text-secondary">
              Importance distribution across feature groups
            </p>
          </CardHeader>
          <CardContent>
            <div className="space-y-4">
              {categoryData
                .sort((a, b) => b.value - a.value)
                .map((cat) => (
                  <div key={cat.name} className="flex items-center gap-3">
                    <span
                      className="h-3 w-3 shrink-0 rounded-full"
                      style={{ background: cat.color }}
                    />
                    <span className="w-24 text-xs font-medium text-text-primary">
                      {cat.name}
                    </span>
                    <div className="flex-1">
                      <div className="h-2 w-full rounded-full bg-surface-lighter overflow-hidden">
                        <div
                          className="h-full rounded-full transition-all duration-700"
                          style={{
                            width: `${(cat.value / categoryData[0].value) * 100}%`,
                            background: cat.color,
                          }}
                        />
                      </div>
                    </div>
                    <span className="w-16 text-right text-xs font-mono text-text-secondary">
                      {cat.value.toFixed(4)}
                    </span>
                  </div>
                ))}
            </div>
          </CardContent>
        </Card>

        {/* Quick Actions */}
        <Card>
          <CardHeader>
            <h2 className="text-sm font-semibold text-text-primary">
              Quick Actions
            </h2>
            <p className="mt-0.5 text-xs text-text-secondary">
              Explore the platform
            </p>
          </CardHeader>
          <CardContent className="space-y-3">
            <Link
              to="/predict"
              className="group flex items-center gap-4 rounded-lg border border-border bg-surface p-4 transition-all hover:border-brand-600/50 hover:bg-brand-600/5"
            >
              <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-brand-600/15 text-brand-400 transition-colors group-hover:bg-brand-600/25">
                <Brain className="h-5 w-5" />
              </div>
              <div className="flex-1">
                <p className="text-sm font-medium text-text-primary">
                  Predict Engagement
                </p>
                <p className="text-xs text-text-secondary">
                  Enter a Reddit post and get a predicted score
                </p>
              </div>
              <ArrowRight className="h-4 w-4 text-text-secondary transition-transform group-hover:translate-x-1 group-hover:text-brand-400" />
            </Link>

            <Link
              to="/pipeline"
              className="group flex items-center gap-4 rounded-lg border border-border bg-surface p-4 transition-all hover:border-accent-blue/50 hover:bg-accent-blue/5"
            >
              <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-accent-blue/15 text-accent-blue transition-colors group-hover:bg-accent-blue/25">
                <TrendingUp className="h-5 w-5" />
              </div>
              <div className="flex-1">
                <p className="text-sm font-medium text-text-primary">
                  View Pipeline
                </p>
                <p className="text-xs text-text-secondary">
                  Explore the end-to-end ML architecture
                </p>
              </div>
              <ArrowRight className="h-4 w-4 text-text-secondary transition-transform group-hover:translate-x-1 group-hover:text-accent-blue" />
            </Link>

            <Link
              to="/models"
              className="group flex items-center gap-4 rounded-lg border border-border bg-surface p-4 transition-all hover:border-accent-green/50 hover:bg-accent-green/5"
            >
              <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-accent-green/15 text-accent-green transition-colors group-hover:bg-accent-green/25">
                <Layers className="h-5 w-5" />
              </div>
              <div className="flex-1">
                <p className="text-sm font-medium text-text-primary">
                  Compare Models
                </p>
                <p className="text-xs text-text-secondary">
                  Ridge, LightGBM, and DeBERTa details
                </p>
              </div>
              <ArrowRight className="h-4 w-4 text-text-secondary transition-transform group-hover:translate-x-1 group-hover:text-accent-green" />
            </Link>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
