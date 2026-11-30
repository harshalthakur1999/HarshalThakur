import React, { useState } from "react";
import { motion } from "framer-motion";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { AlertTriangle, CheckCircle, Database, RefreshCw, Sparkles, UploadCloud, Wand2 } from "lucide-react";
import { api } from "../api/client";
import { QualityRing } from "../components/AnimatedPrimitives";

export const DataIntelligencePage: React.FC<{
  profile: any;
  financials: any;
  onRefresh: () => Promise<void>;
  notify: (msg: string) => void;
}> = ({ profile, financials, onRefresh, notify }) => {
  const [busy, setBusy] = useState(false);
  const [cleanReport, setCleanReport] = useState<any>(null);

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setBusy(true);
    try {
      const res = await api.uploadFile(file);
      await onRefresh();
      notify(`Ingested ${res.filename || file.name} successfully!`);
    } catch (err: any) {
      notify(err.message || "Upload failed");
    } finally {
      setBusy(false);
    }
  };

  const handleClean = async () => {
    setBusy(true);
    try {
      const res = await api.cleanData({
        drop_duplicates: true,
        numeric_strategy: "median",
        categorical_strategy: "mode",
        trim_strings: true,
      });
      setCleanReport(res.cleaning_report);
      await onRefresh();
      notify("Dataset cleaned & re-profiled!");
    } catch (err: any) {
      notify(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleLoadSample = async () => {
    setBusy(true);
    try {
      await api.loadSample();
      setCleanReport(null);
      await onRefresh();
      notify("Enterprise sample dataset & PDF reloaded!");
    } catch (err: any) {
      notify(err.message);
    } finally {
      setBusy(false);
    }
  };

  const quality = profile?.quality || {};
  const cols = profile?.columns || [];
  const corr = profile?.correlations || { columns: [], matrix: [] };
  const preview = profile?.preview || [];
  const segments = financials?.by_segment || [];
  const categories = financials?.by_category || [];

  return (
    <div className="space-y-6">
      {/* Header & Upload Zone */}
      <div className="glass-card rounded-2xl p-5">
        <div className="flex flex-col justify-between gap-4 md:flex-row md:items-center">
          <div>
            <h2 className="text-xl font-bold text-white">Data Intelligence & Auto-Profiling</h2>
            <p className="text-xs text-slate-400">
              Active Dataset: <span className="font-semibold text-cyan-300">{profile?.dataset_name || "None"}</span> ·{" "}
              {profile?.shape?.rows || 0} rows × {profile?.shape?.columns || 0} columns
            </p>
          </div>
          <div className="flex flex-wrap gap-2.5">
            <label className="shimmer-btn flex cursor-pointer items-center gap-2 rounded-xl px-4 py-2 text-xs font-semibold text-white">
              <UploadCloud className="h-4 w-4" />
              {busy ? "Processing..." : "Upload CSV / Excel / PDF"}
              <input type="file" accept=".csv,.xlsx,.xls,.pdf,.txt" className="hidden" onChange={handleUpload} />
            </label>
            <button
              onClick={handleClean}
              disabled={busy}
              className="flex items-center gap-2 rounded-xl border border-emerald-500/40 bg-emerald-500/10 px-4 py-2 text-xs font-semibold text-emerald-300 transition hover:bg-emerald-500/20"
            >
              <Wand2 className="h-4 w-4" /> Auto-Clean Dataset
            </button>
            <button
              onClick={handleLoadSample}
              disabled={busy}
              className="flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-900 px-4 py-2 text-xs font-semibold text-slate-300 hover:border-cyan-500/40"
            >
              <RefreshCw className="h-4 w-4" /> Reset Sample
            </button>
          </div>
        </div>

        {cleanReport && (
          <motion.div
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: "auto" }}
            className="mt-4 flex flex-wrap items-center gap-4 rounded-xl border border-emerald-500/30 bg-emerald-950/30 p-3 text-xs text-emerald-200"
          >
            <CheckCircle className="h-4 w-4 text-emerald-400" />
            <span>Rows: {cleanReport.rows_before} → {cleanReport.rows_after}</span>
            <span>Duplicates Removed: <b>{cleanReport.duplicates_removed}</b></span>
            <span>Missing Values Imputed: <b>{cleanReport.missing_before - cleanReport.missing_after}</b></span>
          </motion.div>
        )}
      </div>

      {/* Quality Gauges & Alerts */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        <div className="glass-card flex items-center justify-around rounded-2xl p-5">
          <QualityRing score={quality.overall_score || 0} label="Quality" color="#22d3ee" />
          <QualityRing score={quality.completeness_pct || 0} label="Complete" color="#10b981" />
          <QualityRing score={quality.uniqueness_pct || 0} label="Unique" color="#a78bfa" />
        </div>

        <div className="glass-card rounded-2xl p-5 lg:col-span-2">
          <h3 className="mb-3 flex items-center gap-2 text-sm font-semibold text-white">
            <Sparkles className="h-4 w-4 text-cyan-400" /> Data Quality Diagnostics
          </h3>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div className="rounded-xl bg-slate-900/70 p-3">
              <div className="text-[11px] text-slate-400">Missing Cells</div>
              <div className="mt-1 text-lg font-bold text-amber-400">{quality.total_missing ?? 0}</div>
            </div>
            <div className="rounded-xl bg-slate-900/70 p-3">
              <div className="text-[11px] text-slate-400">Duplicate Rows</div>
              <div className="mt-1 text-lg font-bold text-rose-400">{quality.duplicate_rows ?? 0}</div>
            </div>
            <div className="rounded-xl bg-slate-900/70 p-3">
              <div className="text-[11px] text-slate-400">Memory Footprint</div>
              <div className="mt-1 text-lg font-bold text-cyan-300">{quality.memory_kb ?? 0} KB</div>
            </div>
            <div className="rounded-xl bg-slate-900/70 p-3">
              <div className="text-[11px] text-slate-400">Features</div>
              <div className="mt-1 text-lg font-bold text-violet-300">{cols.length}</div>
            </div>
          </div>
          <div className="mt-3 space-y-1.5">
            {(quality.alerts || []).map((a: string) => (
              <div key={a} className="flex items-center gap-2 text-xs text-slate-300">
                <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />
                <span>{a}</span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Segment & Category Revenue EDA */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <div className="glass-card rounded-2xl p-5">
          <h3 className="mb-3 text-sm font-semibold text-white">Revenue by Customer Segment</h3>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={segments}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="label" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip contentStyle={{ backgroundColor: "#0b1124", borderRadius: "12px" }} />
                <Bar dataKey="revenue" fill="#818cf8" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="glass-card rounded-2xl p-5">
          <h3 className="mb-3 text-sm font-semibold text-white">Revenue by Product Category</h3>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={categories}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="label" stroke="#94a3b8" fontSize={10} />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip contentStyle={{ backgroundColor: "#0b1124", borderRadius: "12px" }} />
                <Bar dataKey="revenue" fill="#22d3ee" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Column Schema Profile */}
      <div className="glass-card overflow-hidden rounded-2xl p-5">
        <h3 className="mb-3 flex items-center gap-2 text-sm font-semibold text-white">
          <Database className="h-4 w-4 text-cyan-400" /> Column-Level Profiling & Statistics
        </h3>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 text-slate-400">
              <tr>
                <th className="py-2 pr-4">Column</th>
                <th className="py-2 pr-4">Type</th>
                <th className="py-2 pr-4">Missing</th>
                <th className="py-2 pr-4">Unique</th>
                <th className="py-2 pr-4">Mean / Top</th>
                <th className="py-2 pr-4">Std / Min–Max</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {cols.map((c: any) => (
                <tr key={c.name} className="hover:bg-slate-800/30">
                  <td className="py-2 pr-4 font-semibold text-cyan-200">{c.name}</td>
                  <td className="py-2 pr-4 font-mono text-slate-400">{c.dtype}</td>
                  <td className="py-2 pr-4">
                    <span className={c.missing_count > 0 ? "text-amber-400" : "text-emerald-400"}>
                      {c.missing_count} ({c.missing_pct}%)
                    </span>
                  </td>
                  <td className="py-2 pr-4 text-slate-300">{c.unique_count}</td>
                  <td className="py-2 pr-4 text-slate-300">
                    {c.is_numeric
                      ? c.mean?.toLocaleString()
                      : c.top_values?.[0]?.value || "-"}
                  </td>
                  <td className="py-2 pr-4 text-slate-400">
                    {c.is_numeric ? `${c.min} .. ${c.max}` : "Categorical"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Correlation Top Pairs & Preview */}
      {corr.top_pairs?.length > 0 && (
        <div className="glass-card rounded-2xl p-5">
          <h3 className="mb-3 text-sm font-semibold text-white">Strongest Feature Correlations (EDA)</h3>
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
            {corr.top_pairs.map((p: any) => (
              <div key={`${p.feature_a}-${p.feature_b}`} className="flex items-center justify-between rounded-xl bg-slate-900/70 px-3.5 py-2.5 text-xs">
                <span className="text-slate-300">
                  {p.feature_a} ↔ {p.feature_b}
                </span>
                <span className={`font-mono font-bold ${p.correlation >= 0 ? "text-emerald-400" : "text-rose-400"}`}>
                  {p.correlation}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Dataset Preview */}
      {preview.length > 0 && (
        <div className="glass-card overflow-hidden rounded-2xl p-5">
          <h3 className="mb-3 text-sm font-semibold text-white">Dataset Preview (Top 10 Rows)</h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  {Object.keys(preview[0]).map((k) => (
                    <th key={k} className="whitespace-nowrap py-2 pr-4">{k}</th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {preview.slice(0, 10).map((row: any, idx: number) => (
                  <tr key={idx} className="hover:bg-slate-800/30">
                    {Object.values(row).map((v: any, j: number) => (
                      <td key={j} className="whitespace-nowrap py-1.5 pr-4 text-slate-300">
                        {v === null || v === undefined ? <span className="text-amber-400">NULL</span> : String(v)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
