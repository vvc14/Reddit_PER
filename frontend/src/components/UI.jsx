export function StatCard({ icon: Icon, label, value, sub, color = "brand" }) {
  const colorMap = {
    brand: "bg-brand-600/15 text-brand-400",
    green: "bg-accent-green/15 text-accent-green",
    blue: "bg-accent-blue/15 text-accent-blue",
    orange: "bg-accent-orange/15 text-accent-orange",
    red: "bg-accent-red/15 text-accent-red",
    pink: "bg-accent-pink/15 text-accent-pink",
  };

  return (
    <div className="rounded-xl border border-border bg-surface-light p-5 transition-shadow hover:shadow-lg hover:shadow-brand-500/5">
      <div className="flex items-center gap-3">
        <div className={`flex h-10 w-10 items-center justify-center rounded-lg ${colorMap[color]}`}>
          <Icon className="h-5 w-5" />
        </div>
        <div className="flex-1 min-w-0">
          <p className="text-xs font-medium text-text-secondary uppercase tracking-wider">{label}</p>
          <p className="mt-0.5 text-2xl font-bold text-text-primary">{value}</p>
        </div>
      </div>
      {sub && <p className="mt-2 text-xs text-text-secondary">{sub}</p>}
    </div>
  );
}

export function Card({ children, className = "", ...props }) {
  return (
    <div
      className={`rounded-xl border border-border bg-surface-light ${className}`}
      {...props}
    >
      {children}
    </div>
  );
}

export function CardHeader({ children, className = "" }) {
  return (
    <div className={`border-b border-border px-5 py-4 ${className}`}>
      {children}
    </div>
  );
}

export function CardContent({ children, className = "" }) {
  return <div className={`p-5 ${className}`}>{children}</div>;
}

export function Badge({ children, color = "brand", className = "" }) {
  const colorMap = {
    brand: "bg-brand-600/15 text-brand-400 border-brand-600/30",
    green: "bg-accent-green/15 text-accent-green border-accent-green/30",
    blue: "bg-accent-blue/15 text-accent-blue border-accent-blue/30",
    orange: "bg-accent-orange/15 text-accent-orange border-accent-orange/30",
    red: "bg-accent-red/15 text-accent-red border-accent-red/30",
    pink: "bg-accent-pink/15 text-accent-pink border-accent-pink/30",
    gray: "bg-surface-lighter text-text-secondary border-border",
  };

  return (
    <span
      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-medium ${colorMap[color]} ${className}`}
    >
      {children}
    </span>
  );
}

export function ProgressBar({ value, max = 100, color = "brand", label, showValue = true }) {
  const pct = Math.min((value / max) * 100, 100);
  const colorMap = {
    brand: "bg-brand-500",
    green: "bg-accent-green",
    blue: "bg-accent-blue",
    orange: "bg-accent-orange",
    red: "bg-accent-red",
    pink: "bg-accent-pink",
  };

  return (
    <div className="w-full">
      {(label || showValue) && (
        <div className="mb-1 flex items-center justify-between text-xs">
          {label && <span className="text-text-secondary">{label}</span>}
          {showValue && <span className="font-medium text-text-primary">{value.toFixed(4)}</span>}
        </div>
      )}
      <div className="h-2 w-full rounded-full bg-surface-lighter overflow-hidden">
        <div
          className={`h-full rounded-full transition-all duration-500 ${colorMap[color]}`}
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}
