import { NavLink, Outlet } from "react-router-dom";
import {
  LayoutDashboard,
  Sparkles,
  GitBranch,
  Boxes,
  BarChart3,
  Brain,
  Menu,
  X,
} from "lucide-react";
import { useState } from "react";

const navItems = [
  { to: "/", icon: LayoutDashboard, label: "Dashboard" },
  { to: "/predict", icon: Sparkles, label: "Predict" },
  { to: "/pipeline", icon: GitBranch, label: "Pipeline" },
  { to: "/models", icon: Boxes, label: "Models" },
  { to: "/features", icon: BarChart3, label: "Features" },
];

export default function Layout() {
  const [sidebarOpen, setSidebarOpen] = useState(false);

  return (
    <div className="flex min-h-screen bg-surface">
      {/* Mobile overlay */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-40 bg-black/50 lg:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* Sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-50 flex w-64 flex-col border-r border-border bg-surface-light transition-transform duration-300 lg:static lg:translate-x-0 ${
          sidebarOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        {/* Logo */}
        <div className="flex h-16 items-center gap-3 border-b border-border px-5">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-brand-600">
            <Brain className="h-5 w-5 text-white" />
          </div>
          <div className="flex-1 overflow-hidden">
            <h1 className="truncate text-sm font-semibold text-text-primary">
              Reddit Predictor
            </h1>
            <p className="truncate text-xs text-text-secondary">
              ML Engagement Engine
            </p>
          </div>
          <button
            className="rounded-md p-1 text-text-secondary hover:text-text-primary lg:hidden"
            onClick={() => setSidebarOpen(false)}
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Navigation */}
        <nav className="flex-1 space-y-1 px-3 py-4">
          {navItems.map(({ to, icon: Icon, label }) => (
            <NavLink
              key={to}
              to={to}
              end={to === "/"}
              onClick={() => setSidebarOpen(false)}
              className={({ isActive }) =>
                `flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-all duration-150 ${
                  isActive
                    ? "bg-brand-600/15 text-brand-400"
                    : "text-text-secondary hover:bg-surface-lighter hover:text-text-primary"
                }`
              }
            >
              <Icon className="h-5 w-5 shrink-0" />
              {label}
            </NavLink>
          ))}
        </nav>

        {/* Footer */}
        <div className="border-t border-border p-4">
          <div className="rounded-lg bg-surface-lighter p-3">
            <p className="text-xs font-medium text-text-primary">Platinum Ensemble</p>
            <p className="mt-1 text-xs text-text-secondary">
              0.42×Ridge + 0.28×LGBM + 0.30×DeBERTa
            </p>
            <div className="mt-2 flex gap-1">
              <span className="h-1.5 w-[42%] rounded-full bg-accent-blue" />
              <span className="h-1.5 w-[28%] rounded-full bg-accent-green" />
              <span className="h-1.5 w-[30%] rounded-full bg-brand-500" />
            </div>
          </div>
        </div>
      </aside>

      {/* Main content */}
      <div className="flex flex-1 flex-col min-w-0">
        {/* Top bar */}
        <header className="flex h-16 items-center gap-4 border-b border-border bg-surface-light px-4 lg:px-6">
          <button
            className="rounded-md p-2 text-text-secondary hover:text-text-primary lg:hidden"
            onClick={() => setSidebarOpen(true)}
          >
            <Menu className="h-5 w-5" />
          </button>
          <div className="flex-1" />
          <div className="flex items-center gap-3">
            <span className="hidden sm:inline-flex items-center gap-1.5 rounded-full bg-accent-green/15 px-3 py-1 text-xs font-medium text-accent-green">
              <span className="h-1.5 w-1.5 rounded-full bg-accent-green animate-pulse" />
              System Online
            </span>
          </div>
        </header>

        {/* Page content */}
        <main className="flex-1 overflow-y-auto p-4 lg:p-6">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
