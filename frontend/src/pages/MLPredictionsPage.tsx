import React, { useEffect, useState } from "react";
import { motion } from "framer-motion";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { BrainCircuit, Play, Sparkles, TrendingUp, Users } from "lucide-react";
import { api } from "../api/client";

export const MLPredictionsPage: React.FC<{
  profile: any;
  initialMl: any;
  onRefresh: () => Promise<void>;
  notify: (msg: string) => void;
}> = ({ profile, initialMl, onRefresh, notify }) => {
  const columns = (profile?.columns || []).map((c: any) => c.name);
  const [target, setTarget] = useState(initialMl?.target_column || "Churned");
  const [taskType, setTaskType] = useState("auto");
  const [estimators, setEstimators] = useState(120);
  const [mlData, setMlData] = useState<any>(initialMl);
  const [featureInputs, setFeatureInputs] = useState<Record<string, any>>(initialMl?.sample_input || {});
  const [prediction, setPrediction] = useState<any>(null);
  const [forecast, setForecast] = useState<any>(null);
  const [segments, setSegments] = useState<any>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (initialMl && !mlData) {
      setMlData(initialMl);
      setFeatureInputs(initialMl.sample_input || {});
    }
  }, [initialMl]);

  useEffect(() => {
    api.forecastSeries({ value_column: "Revenue", date_column: "Date", horizon: 6 }).then(setForecast).catch(() => {});
    api.segmentCustomers(4).then(setSegments).catch(() => {});
  }, []);

  const handleTrain = async () => {
    setBusy(true);
    try {
      const res = await api.trainML({
        target_column: target,
        task_type: taskType,
        n_estimators: estimators,
        test_size: 0.2,
      });
      setMlData(res);
      setFeatureInputs(res.sample_input || {});
      setPrediction(null);
      await onRefresh();
      notify(`Trained ${res.model_name} on '${target}'!`);
    } catch (err: any) {
      notify(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handlePredict = async () => {
    try {
      const res = await api.predictML(featureInputs);
      setPrediction(res);
    } catch (err: any) {
      notify(err.message);
    }
  };

  const combinedForecast = [
    ...(forecast?.history || []).map((h: any) => ({ period: h.period, actual: h.actual, predicted: h.fitted })),
    ...(forecast?.forecast || []).map((f: any) => ({
      period: f.period,
      predicted: f.predicted,
      upper: f.upper_bound,
      lower: f.lower_bound,
    })),
  ];

  return (
    <div className="space-y-6">
      {/* Training Controls */}
      <div className="glass-card rounded-2xl p-5">
        <div className="mb-4 flex items-center justify-between">
          <div>
            <h2 className="text-xl font-bold text-white">Scikit-Learn ML Prediction Engine</h2>
            <p className="text-xs text-slate-400">
              Classification, Regression, Time-Series Forecasting & K-Means Customer Segmentation
            </p>
          </div>
          <span className="rounded-full bg-cyan-500/15 px-3 py-1 text-xs font-semibold text-cyan-300">
            {mlData?.model_name || "Ready"}
          </span>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
          <div>
            <label className="mb-1 block text-xs text-slate-400">Target Column</label>
            <select
              value={target}
              onChange={(e) => setTarget(e.target.value)}
              className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-white"
            >
              {columns.map((c: string) => (
                <option key={c} value={c}>{c}</option>
              ))}
            </select>
          </div>
          <div>
            <label className="mb-1 block text-xs text-slate-400">Task Mode</label>
            <select
              value={taskType}
              onChange={(e) => setTaskType(e.target.value)}
              className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-white"
            >
              <option value="auto">Auto Detect</option>
              <option value="classification">Classification</option>
              <option value="regression">Regression</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-xs text-slate-400">Trees ({estimators})</label>
            <input
              type="range"
              min={20}
              max={300}
              step={10}
              value={estimators}
              onChange={(e) => setEstimators(Number(e.target.value))}
              className="mt-2 w-full accent-cyan-400"
            />
          </div>
          <div className="flex items-end">
            <button
              onClick={handleTrain}
              disabled={busy}
              className="shimmer-btn flex w-full items-center justify-center gap-2 rounded-xl px-4 py-2.5 text-sm font-semibold text-white"
            >
              <Play className="h-4 w-4" /> {busy ? "Training..." : "Train ML Pipeline"}
            </button>
          </div>
        </div>

        {mlData?.metrics && (
          <div className="mt-5 grid grid-cols-2 gap-3 sm:grid-cols-5">
            {Object.entries(mlData.metrics).map(([k, v]) => (
              <motion.div
                key={k}
                initial={{ opacity: 0, scale: 0.95 }}
                animate={{ opacity: 1, scale: 1 }}
                className="rounded-xl border border-cyan-500/20 bg-slate-900/70 p-3"
              >
                <div className="text-[11px] uppercase text-slate-400">{k.replace("_", " ")}</div>
                <div className="mt-1 text-lg font-bold text-cyan-300">{v === null ? "N/A" : String(v)}</div>
              </motion.div>
            ))}
          </div>
        )}
      </div>

      {/* Feature Importance + Real-Time Predictor */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <div className="glass-card rounded-2xl p-5">
          <h3 className="mb-3 flex items-center gap-2 text-sm font-semibold text-white">
            <BrainCircuit className="h-4 w-4 text-violet-400" /> Top Feature Drivers
          </h3>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={(mlData?.feature_importance || []).slice(0, 8)} layout="vertical">
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis type="number" stroke="#94a3b8" fontSize={11} />
                <YAxis type="category" dataKey="feature" width={135} stroke="#94a3b8" fontSize={10} />
                <Tooltip contentStyle={{ backgroundColor: "#0b1124", borderRadius: "12px" }} />
                <Bar dataKey="importance" fill="#a78bfa" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="glass-card rounded-2xl p-5">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="flex items-center gap-2 text-sm font-semibold text-white">
              <Sparkles className="h-4 w-4 text-emerald-400" /> Real-Time Inference Simulator
            </h3>
            <button
              onClick={handlePredict}
              className="rounded-lg bg-emerald-500/20 px-3 py-1.5 text-xs font-semibold text-emerald-300 hover:bg-emerald-500/30"
            >
              Run Prediction
            </button>
          </div>
          <div className="grid max-h-56 grid-cols-2 gap-2.5 overflow-y-auto pr-1">
            {Object.entries(featureInputs).map(([k, v]) => (
              <div key={k}>
                <label className="block truncate text-[11px] text-slate-400">{k}</label>
                <input
                  value={String(v ?? "")}
                  onChange={(e) => setFeatureInputs({ ...featureInputs, [k]: e.target.value })}
                  className="mt-0.5 w-full rounded-lg border border-slate-700 bg-slate-900/90 px-2.5 py-1.5 text-xs text-white"
                />
              </div>
            ))}
          </div>
          {prediction && (
            <motion.div
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              className="mt-4 rounded-xl border border-emerald-500/40 bg-emerald-950/30 p-3.5"
            >
              <div className="text-xs text-slate-300">
                Predicted <span className="font-semibold text-white">{prediction.target_column}</span>:
              </div>
              <div className="mt-1 flex items-center justify-between">
                <span className="text-2xl font-extrabold text-emerald-400">{String(prediction.prediction)}</span>
                {prediction.confidence && (
                  <span className="rounded-full bg-emerald-500/20 px-3 py-1 text-xs font-semibold text-emerald-300">
                    Confidence: {(prediction.confidence * 100).toFixed(1)}%
                  </span>
                )}
              </div>
            </motion.div>
          )}
        </div>
      </div>

      {/* Forecasting & Segmentation */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <div className="glass-card rounded-2xl p-5">
          <h3 className="mb-1 flex items-center gap-2 text-sm font-semibold text-white">
            <TrendingUp className="h-4 w-4 text-cyan-400" /> 6-Period Revenue Forecast
          </h3>
          <p className="mb-3 text-xs text-slate-400">
            Harmonic Ridge Time-Series Fit (R² = {forecast?.r2_fit ?? "—"})
          </p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={combinedForecast}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="period" stroke="#94a3b8" fontSize={10} />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip contentStyle={{ backgroundColor: "#0b1124", borderRadius: "12px" }} />
                <Area type="monotone" dataKey="actual" stroke="#22d3ee" fill="rgba(34,211,238,0.18)" strokeWidth={2} />
                <Area type="monotone" dataKey="predicted" stroke="#f59e0b" fill="rgba(245,158,11,0.18)" strokeWidth={2} strokeDasharray="5 3" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="glass-card rounded-2xl p-5">
          <h3 className="mb-1 flex items-center gap-2 text-sm font-semibold text-white">
            <Users className="h-4 w-4 text-violet-400" /> K-Means Customer Segmentation (PCA 2D)
          </h3>
          <p className="mb-3 text-xs text-slate-400">
            Silhouette Score: <span className="font-semibold text-cyan-300">{segments?.silhouette_score ?? "—"}</span>
          </p>
          <div className="h-44">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="x" name="PCA-1" stroke="#94a3b8" fontSize={10} />
                <YAxis dataKey="y" name="PCA-2" stroke="#94a3b8" fontSize={10} />
                <Tooltip contentStyle={{ backgroundColor: "#0b1124", borderRadius: "12px" }} />
                {[0, 1, 2, 3].map((cid, i) => (
                  <Scatter
                    key={cid}
                    name={`Cluster ${cid}`}
                    data={(segments?.scatter_points || []).filter((p: any) => p.cluster === cid)}
                    fill={["#22d3ee", "#a78bfa", "#10b981", "#f59e0b"][i]}
                  />
                ))}
              </ScatterChart>
            </ResponsiveContainer>
          </div>
          <div className="mt-3 grid grid-cols-2 gap-2">
            {(segments?.clusters || []).map((cl: any) => (
              <div key={cl.cluster_id} className="rounded-lg bg-slate-900/75 px-3 py-2 text-xs">
                <div className="font-semibold text-white">{cl.persona}</div>
                <div className="text-slate-400">{cl.count} accounts ({cl.share_pct}%)</div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
