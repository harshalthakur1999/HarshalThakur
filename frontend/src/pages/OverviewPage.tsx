import React from "react";
import { motion } from "framer-motion";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  Activity,
  ArrowUpRight,
  Brain,
  Database,
  DollarSign,
  ShieldCheck,
  Sparkles,
  TrendingUp,
} from "lucide-react";
import { AnimatedCounter, ArchitecturePulse, QualityRing } from "../components/AnimatedPrimitives";

export const OverviewPage: React.FC<{
  overview: any;
  onNavigate: (tab: string) => void;
}> = ({ overview, onNavigate }) => {
  const kpis = overview?.financials?.kpis || {};
  const trends = overview?.financials?.monthly_trends || [];
  const regions = overview?.financials?.by_region || [];
  const evalData = overview?.evaluation || {};
  const recs = overview?.recommendations || [];
  const qualityScore = overview?.profile?.quality?.overall_score || 0;

  const cards = [
    {
      label: "Total Enterprise Revenue",
      val: kpis.total_revenue || 0,
      prefix: "$",
      decimals: 0,
      sub: kpis.trend_direction || "Active Telemetry",
      icon: DollarSign,
      color: "text-cyan-400",
      glow: "from-cyan-500/20 to-blue-500/5",
    },
    {
      label: "Net Operating Profit",
      val: kpis.total_profit || 0,
      prefix: "$",
      decimals: 0,
      sub: `${kpis.profit_margin_pct || 0}% Operating Margin`,
      icon: TrendingUp,
      color: "text-emerald-400",
      glow: "from-emerald-500/20 to-teal-500/5",
    },
    {
      label: "Data Quality Score",
      val: qualityScore,
      suffix: "%",
      decimals: 1,
      sub: `${overview?.profile?.shape?.rows || 0} Records Profiled`,
      icon: ShieldCheck,
      color: "text-violet-400",
      glow: "from-violet-500/20 to-purple-500/5",
    },
    {
      label: "Enterprise AI Readiness",
      val: evalData.enterprise_ai_readiness || 0,
      suffix: "%",
      decimals: 1,
      sub: `${overview?.rag_inventory?.total_chunks || 0} Vector Chunks Indexed`,
      icon: Brain,
      color: "text-amber-400",
      glow: "from-amber-500/20 to-orange-500/5",
    },
  ];

  return (
    <div className="space-y-6">
      {/* Hero Banner */}
      <motion.div
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        className="glass-card relative overflow-hidden rounded-2xl p-6"
      >
        <div className="pointer-events-none absolute -right-16 -top-16 h-60 w-60 rounded-full bg-cyan-500/15 blur-3xl" />
        <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-center">
          <div>
            <div className="mb-2 inline-flex items-center gap-2 rounded-full border border-cyan-500/30 bg-cyan-500/10 px-3 py-1 text-xs font-medium text-cyan-300">
              <Sparkles className="h-3.5 w-3.5 animate-pulse" />
              HMT Enterprise AI Intelligence & Decision Platform
            </div>
            <h1 className="text-2xl font-bold tracking-tight text-white md:text-3xl">
              Autonomous Financial, ML & <span className="gradient-text">GenAI Command Center</span>
            </h1>
            <p className="mt-1 max-w-2xl text-sm text-slate-400">
              Unified Pandas Profiling, Scikit-Learn Prediction, PyTorch Deep Learning, FAISS Vector RAG,
              and LangGraph Multi-Agent Decision Intelligence.
            </p>
          </div>
          <div className="flex flex-wrap gap-2.5">
            <button
              onClick={() => onNavigate("agent")}
              className="shimmer-btn flex items-center gap-2 rounded-xl px-4 py-2.5 text-sm font-semibold text-white shadow-lg"
            >
              <Activity className="h-4 w-4" /> Launch LangGraph Agent
            </button>
            <button
              onClick={() => onNavigate("chatbot")}
              className="rounded-xl border border-cyan-500/30 bg-slate-900/80 px-4 py-2.5 text-sm font-semibold text-cyan-300 transition hover:bg-cyan-500/10"
            >
              Ask AI Copilot
            </button>
          </div>
        </div>
      </motion.div>

      {/* KPI Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {cards.map((c, idx) => {
          const Icon = c.icon;
          return (
            <motion.div
              key={c.label}
              initial={{ opacity: 0, y: 16 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: idx * 0.08 }}
              className={`glass-card glass-card-hover relative overflow-hidden rounded-2xl bg-gradient-to-br ${c.glow} p-5`}
            >
              <div className="flex items-start justify-between">
                <div>
                  <p className="text-xs font-medium uppercase tracking-wider text-slate-400">{c.label}</p>
                  <p className="mt-2 text-2xl font-extrabold text-white">
                    <AnimatedCounter
                      value={c.val}
                      prefix={c.prefix}
                      suffix={c.suffix}
                      decimals={c.decimals}
                    />
                  </p>
                </div>
                <div className={`rounded-xl bg-slate-900/80 p-2.5 ${c.color}`}>
                  <Icon className="h-5 w-5" />
                </div>
              </div>
              <div className="mt-3 flex items-center gap-1 text-xs text-slate-300">
                <ArrowUpRight className="h-3.5 w-3.5 text-emerald-400" />
                <span>{c.sub}</span>
              </div>
            </motion.div>
          );
        })}
      </div>

      {/* Live Architecture Strip */}
      <div>
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300">
            Live Platform Architecture Pipeline
          </h2>
          <span className="flex items-center gap-1.5 text-xs text-emerald-400">
            <span className="h-2 w-2 animate-ping rounded-full bg-emerald-400" />
            All Engines Operational
          </span>
        </div>
        <ArchitecturePulse />
      </div>

      {/* Financial Charts */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-3">
        <motion.div
          initial={{ opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          className="glass-card rounded-2xl p-5 xl:col-span-2"
        >
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h3 className="text-base font-semibold text-white">Revenue & Profit Trajectory</h3>
              <p className="text-xs text-slate-400">Monthly financial performance trend</p>
            </div>
            <button
              onClick={() => onNavigate("data")}
              className="text-xs font-medium text-cyan-400 hover:underline"
            >
              Explore EDA →
            </button>
          </div>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={trends}>
                <defs>
                  <linearGradient id="revGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#22d3ee" stopOpacity={0.45} />
                    <stop offset="95%" stopColor="#22d3ee" stopOpacity={0} />
                  </linearGradient>
                  <linearGradient id="profGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#10b981" stopOpacity={0.45} />
                    <stop offset="95%" stopColor="#10b981" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="period" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0b1124",
                    borderColor: "rgba(34,211,238,0.3)",
                    borderRadius: "12px",
                  }}
                />
                <Area type="monotone" dataKey="revenue" stroke="#22d3ee" fill="url(#revGrad)" strokeWidth={2.5} />
                <Area type="monotone" dataKey="profit" stroke="#10b981" fill="url(#profGrad)" strokeWidth={2.5} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </motion.div>

        <motion.div
          initial={{ opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.1 }}
          className="glass-card flex flex-col justify-between rounded-2xl p-5"
        >
          <div>
            <h3 className="text-base font-semibold text-white">AI & Data Readiness</h3>
            <p className="text-xs text-slate-400">Live composite governance gauges</p>
          </div>
          <div className="my-4 flex items-center justify-around">
            <QualityRing score={qualityScore} label="Data Quality" color="#22d3ee" />
            <QualityRing score={evalData.ml_score || 0} label="ML Score" color="#a78bfa" />
          </div>
          <div className="space-y-2 rounded-xl bg-slate-900/70 p-3 text-xs">
            <div className="flex justify-between">
              <span className="text-slate-400">PyTorch DL Score</span>
              <span className="font-semibold text-emerald-400">{evalData.dl_score || 0}%</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">RAG Grounding</span>
              <span className="font-semibold text-cyan-400">{evalData.rag_grounding_score || 0}%</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">Vector Backend</span>
              <span className="font-semibold text-violet-300">
                <Database className="mr-1 inline h-3 w-3" />
                {overview?.health?.vector_backend}
              </span>
            </div>
          </div>
        </motion.div>
      </div>

      {/* Regional Breakdown & AI Recommendations */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <div className="glass-card rounded-2xl p-5">
          <h3 className="mb-1 text-base font-semibold text-white">Revenue by Region</h3>
          <p className="mb-4 text-xs text-slate-400">Top performing geographical markets</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={regions}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="label" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0b1124",
                    borderColor: "rgba(34,211,238,0.3)",
                    borderRadius: "12px",
                  }}
                />
                <Bar dataKey="revenue" fill="#38bdf8" radius={[6, 6, 0, 0]} />
                <Bar dataKey="profit" fill="#10b981" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="glass-card rounded-2xl p-5">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h3 className="text-base font-semibold text-white">AI Decision Recommendations</h3>
              <p className="text-xs text-slate-400">Auto-synthesized from data, ML, and RAG signals</p>
            </div>
            <button onClick={() => onNavigate("agent")} className="text-xs font-medium text-cyan-400 hover:underline">
              Open Agent →
            </button>
          </div>
          <div className="space-y-3">
            {recs.slice(0, 3).map((r: any, idx: number) => (
              <motion.div
                key={r.title}
                initial={{ opacity: 0, x: -10 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{ delay: idx * 0.08 }}
                className="rounded-xl border border-slate-700/60 bg-slate-900/60 p-3.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-semibold text-white">{r.title}</span>
                  <span
                    className={`rounded-full px-2 py-0.5 text-[10px] font-bold uppercase ${
                      r.priority === "Critical"
                        ? "bg-rose-500/20 text-rose-300"
                        : r.priority === "High"
                        ? "bg-amber-500/20 text-amber-300"
                        : "bg-cyan-500/20 text-cyan-300"
                    }`}
                  >
                    {r.priority}
                  </span>
                </div>
                <p className="mt-1 text-xs text-slate-400">{r.rationale}</p>
                <div className="mt-1.5 text-[11px] font-medium text-emerald-400">Impact: {r.impact}</div>
              </motion.div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
