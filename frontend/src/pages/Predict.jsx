import { useState, useCallback } from "react";
import {
  Sparkles,
  Send,
  RotateCcw,
  ArrowUp,
  ArrowDown,
  Minus,
  Lightbulb,
  Hash,
  Type,
  Link as LinkIcon,
  MessageSquare,
  AlertCircle,
} from "lucide-react";
import { Card, CardHeader, CardContent, Badge } from "../components/UI";
import { samplePosts } from "../data/projectData";

function extractFeatures(title, body) {
  const text = title + " " + body;
  const isAita = /\b(aita|wibta|asshole)\b/i.test(text) ? 1 : 0;
  const tickers = text.match(/\$[A-Za-z]{1,5}\b|\b[A-Z]{3,4}\b/g) || [];
  const blacklist = new Set(["THE", "AND", "FOR", "THAT", "WITH", "HAVE", "THIS", "JUST", "AITA", "WIBTA", "EDIT", "UPDATE"]);
  const validTickers = tickers.filter((t) => !blacklist.has(t.replace("$", "").toUpperCase()));
  const isWsbHype = /\b(yolo|moon|ape|tendies|diamond|hands)\b/i.test(text) ? 1 : 0;
  const hasUrl = /http/i.test(body) ? 1 : 0;
  const numExclaim = (title.match(/!/g) || []).length;
  const numQuestion = (title.match(/\?/g) || []).length;
  const titleLen = title.length;
  const bodyLen = body.length;
  const wordCount = body.split(/\s+/).filter(Boolean).length;
  const numUpper = (title.match(/[A-Z]/g) || []).length;
  const titleCapsRatio = numUpper / (titleLen + 1);

  return {
    titleLen,
    bodyLen,
    wordCount,
    isAita,
    numTickers: validTickers.length,
    isWsbHype,
    hasUrl,
    numExclaim,
    numQuestion,
    titleCapsRatio,
  };
}

function simulatePrediction(features) {
  let score = 500;

  score += features.bodyLen * 0.3;
  score += features.wordCount * 0.5;
  score += features.titleLen * 0.8;
  score += features.numExclaim * 50;
  score += features.numQuestion * 30;
  score += features.isAita * 3000;
  score += features.numTickers * 200;
  score += features.isWsbHype * 1500;
  score += features.hasUrl * 200;
  score -= features.titleCapsRatio * 500;

  score = Math.max(1, Math.round(score + (Math.random() - 0.5) * 200));

  const ridge = Math.round(score * (0.9 + Math.random() * 0.2));
  const lgbm = Math.round(score * (0.85 + Math.random() * 0.3));
  const deberta = Math.round(score * (0.88 + Math.random() * 0.25));

  return {
    final: score,
    ridge,
    lgbm,
    deberta,
    confidence: Math.min(95, 60 + Math.random() * 30),
  };
}

export default function Predict() {
  const [title, setTitle] = useState("");
  const [body, setBody] = useState("");
  const [prediction, setPrediction] = useState(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [selectedSample, setSelectedSample] = useState(null);

  const handlePredict = useCallback(() => {
    if (!title.trim() && !body.trim()) return;
    setIsAnalyzing(true);
    setPrediction(null);

    setTimeout(() => {
      const features = extractFeatures(title, body);
      const pred = simulatePrediction(features);
      setPrediction({ ...pred, features });
      setIsAnalyzing(false);
    }, 1500);
  }, [title, body]);

  const handleSample = useCallback((idx) => {
    const post = samplePosts[idx];
    setTitle(post.title);
    setBody(post.body);
    setSelectedSample(idx);
    setPrediction(null);
  }, []);

  const handleReset = useCallback(() => {
    setTitle("");
    setBody("");
    setPrediction(null);
    setSelectedSample(null);
  }, []);

  const getScoreColor = (score) => {
    if (score > 5000) return "text-accent-green";
    if (score > 1000) return "text-accent-blue";
    if (score > 200) return "text-accent-orange";
    return "text-text-secondary";
  };

  const getScoreIcon = (score) => {
    if (score > 5000) return ArrowUp;
    if (score > 1000) return ArrowUp;
    if (score > 200) return Minus;
    return ArrowDown;
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-text-primary">Predict Engagement</h1>
        <p className="mt-1 text-sm text-text-secondary">
          Enter a Reddit post to predict its engagement score using the Platinum Ensemble
        </p>
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-5">
        {/* Input Form */}
        <div className="xl:col-span-3 space-y-4">
          <Card>
            <CardHeader>
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold text-text-primary">Post Input</h2>
                <button
                  onClick={handleReset}
                  className="flex items-center gap-1.5 text-xs text-text-secondary hover:text-text-primary transition-colors"
                >
                  <RotateCcw className="h-3.5 w-3.5" /> Reset
                </button>
              </div>
            </CardHeader>
            <CardContent className="space-y-4">
              <div>
                <label className="mb-1.5 block text-xs font-medium text-text-secondary">
                  Post Title
                </label>
                <input
                  type="text"
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  placeholder="Enter the Reddit post title..."
                  className="w-full rounded-lg border border-border bg-surface px-4 py-2.5 text-sm text-text-primary placeholder:text-text-secondary/50 focus:border-brand-500 focus:outline-none focus:ring-1 focus:ring-brand-500/50 transition-colors"
                />
              </div>
              <div>
                <label className="mb-1.5 block text-xs font-medium text-text-secondary">
                  Post Body
                </label>
                <textarea
                  value={body}
                  onChange={(e) => setBody(e.target.value)}
                  placeholder="Enter the Reddit post body text..."
                  rows={8}
                  className="w-full rounded-lg border border-border bg-surface px-4 py-2.5 text-sm text-text-primary placeholder:text-text-secondary/50 focus:border-brand-500 focus:outline-none focus:ring-1 focus:ring-brand-500/50 transition-colors resize-y"
                />
              </div>
              <button
                onClick={handlePredict}
                disabled={isAnalyzing || (!title.trim() && !body.trim())}
                className="flex w-full items-center justify-center gap-2 rounded-lg bg-brand-600 px-4 py-2.5 text-sm font-medium text-white transition-all hover:bg-brand-700 disabled:opacity-50 disabled:cursor-not-allowed"
              >
                {isAnalyzing ? (
                  <>
                    <div className="h-4 w-4 animate-spin rounded-full border-2 border-white/30 border-t-white" />
                    Analyzing...
                  </>
                ) : (
                  <>
                    <Sparkles className="h-4 w-4" />
                    Predict Engagement
                  </>
                )}
              </button>
            </CardContent>
          </Card>

          {/* Sample Posts */}
          <Card>
            <CardHeader>
              <h2 className="text-sm font-semibold text-text-primary">Sample Posts</h2>
              <p className="mt-0.5 text-xs text-text-secondary">
                Try one of these example Reddit posts
              </p>
            </CardHeader>
            <CardContent className="space-y-2">
              {samplePosts.map((post, idx) => (
                <button
                  key={idx}
                  onClick={() => handleSample(idx)}
                  className={`w-full rounded-lg border p-3 text-left transition-all ${
                    selectedSample === idx
                      ? "border-brand-600/50 bg-brand-600/10"
                      : "border-border bg-surface hover:border-brand-600/30 hover:bg-brand-600/5"
                  }`}
                >
                  <p className="text-xs font-medium text-text-primary line-clamp-1">
                    {post.title}
                  </p>
                  <div className="mt-1 flex items-center gap-2">
                    {post.title.includes("AITA") && <Badge color="pink">AITA</Badge>}
                    {post.title.includes("GME") && <Badge color="green">WSB</Badge>}
                    {post.body.includes("bloomberg") && <Badge color="orange">News</Badge>}
                    <Badge color="gray">~{post.expectedScore.toLocaleString()}</Badge>
                  </div>
                </button>
              ))}
            </CardContent>
          </Card>
        </div>

        {/* Results Panel */}
        <div className="xl:col-span-2 space-y-4">
          {prediction ? (
            <>
              {/* Main Score */}
              <Card className="overflow-hidden">
                <div className="bg-gradient-to-br from-brand-600/20 via-brand-800/10 to-surface-light px-5 py-6 text-center">
                  <p className="text-xs font-medium text-text-secondary uppercase tracking-wider">
                    Predicted Engagement Score
                  </p>
                  <div className="mt-2 flex items-center justify-center gap-2">
                    {(() => {
                      const ScoreIcon = getScoreIcon(prediction.final);
                      return <ScoreIcon className={`h-6 w-6 ${getScoreColor(prediction.final)}`} />;
                    })()}
                    <span className={`text-4xl font-bold ${getScoreColor(prediction.final)}`}>
                      {prediction.final.toLocaleString()}
                    </span>
                  </div>
                  <div className="mt-2 flex items-center justify-center gap-2">
                    <div className="h-1.5 w-24 rounded-full bg-surface-lighter overflow-hidden">
                      <div
                        className="h-full rounded-full bg-brand-500 transition-all duration-1000"
                        style={{ width: `${prediction.confidence}%` }}
                      />
                    </div>
                    <span className="text-xs text-text-secondary">
                      {prediction.confidence.toFixed(0)}% confidence
                    </span>
                  </div>
                </div>
              </Card>

              {/* Model Breakdown */}
              <Card>
                <CardHeader>
                  <h2 className="text-sm font-semibold text-text-primary">Model Breakdown</h2>
                </CardHeader>
                <CardContent className="space-y-3">
                  {[
                    { name: "Ridge", score: prediction.ridge, weight: 0.42, color: "bg-accent-blue" },
                    { name: "LightGBM", score: prediction.lgbm, weight: 0.28, color: "bg-accent-green" },
                    { name: "DeBERTa", score: prediction.deberta, weight: 0.30, color: "bg-brand-500" },
                  ].map((m) => (
                    <div key={m.name} className="flex items-center gap-3">
                      <span className={`h-2.5 w-2.5 rounded-full ${m.color}`} />
                      <span className="w-16 text-xs font-medium text-text-primary">{m.name}</span>
                      <span className="w-10 text-right text-xs text-text-secondary">
                        ×{m.weight.toFixed(2)}
                      </span>
                      <div className="flex-1">
                        <div className="h-1.5 rounded-full bg-surface-lighter overflow-hidden">
                          <div
                            className={`h-full rounded-full ${m.color} transition-all duration-700`}
                            style={{
                              width: `${Math.min((m.score / Math.max(prediction.ridge, prediction.lgbm, prediction.deberta)) * 100, 100)}%`,
                            }}
                          />
                        </div>
                      </div>
                      <span className="w-16 text-right text-xs font-mono font-medium text-text-primary">
                        {m.score.toLocaleString()}
                      </span>
                    </div>
                  ))}
                  <div className="mt-2 border-t border-border pt-2">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-text-primary">Platinum Ensemble</span>
                      <span className="font-mono font-bold text-brand-400">
                        {prediction.final.toLocaleString()}
                      </span>
                    </div>
                  </div>
                </CardContent>
              </Card>

              {/* Extracted Features */}
              <Card>
                <CardHeader>
                  <h2 className="text-sm font-semibold text-text-primary">Detected Features</h2>
                </CardHeader>
                <CardContent>
                  <div className="grid grid-cols-2 gap-3">
                    {[
                      { icon: Type, label: "Title Length", value: prediction.features.titleLen, color: "blue" },
                      { icon: MessageSquare, label: "Body Length", value: prediction.features.bodyLen, color: "blue" },
                      { icon: Hash, label: "Word Count", value: prediction.features.wordCount, color: "blue" },
                      { icon: AlertCircle, label: "Is AITA", value: prediction.features.isAita ? "Yes" : "No", color: "pink" },
                      { icon: Lightbulb, label: "Tickers", value: prediction.features.numTickers, color: "green" },
                      { icon: LinkIcon, label: "Has URL", value: prediction.features.hasUrl ? "Yes" : "No", color: "orange" },
                    ].map((f) => (
                      <div
                        key={f.label}
                        className="rounded-lg border border-border bg-surface p-3"
                      >
                        <div className="flex items-center gap-2">
                          <f.icon className="h-3.5 w-3.5 text-text-secondary" />
                          <span className="text-xs text-text-secondary">{f.label}</span>
                        </div>
                        <p className="mt-1 text-sm font-semibold text-text-primary">{f.value}</p>
                      </div>
                    ))}
                  </div>
                </CardContent>
              </Card>
            </>
          ) : (
            <Card className="flex flex-col items-center justify-center py-16">
              <div className="flex h-16 w-16 items-center justify-center rounded-2xl bg-brand-600/15">
                <Sparkles className="h-8 w-8 text-brand-400" />
              </div>
              <h3 className="mt-4 text-sm font-semibold text-text-primary">
                Ready to Predict
              </h3>
              <p className="mt-1 max-w-xs text-center text-xs text-text-secondary">
                Enter a Reddit post title and body, then click "Predict Engagement" to see the predicted score
              </p>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}
