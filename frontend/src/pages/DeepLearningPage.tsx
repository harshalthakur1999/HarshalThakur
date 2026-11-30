import React, { useState } from "react";
import { motion } from "framer-motion";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Cpu, Play, Sparkles } from "lucide-react";
import { api } from "../api/client";
import { NeuralNetVisualizer } from "../components/AnimatedPrimitives";

export const DeepLearningPage: React.FC<{
  profile: any;
  initialDl: any;
  onRefresh: () => Promise<void>;
  notify: (msg: string) => void;
}> = ({ profile, initialDl, onRefresh, notify }) => {
  const columns = (profile?.columns || []).map((c: any) => c.name);
  const [target, setTarget] = useState(initialDl?.target_column || "Churned");
  const [epochs, setEpochs] = useState(30);
  const [hiddenDim, setHiddenDim] = useState(64);
  const [dlData, setDlData] = useState<any>(initialDl);
  const [busy, setBusy] = useState(false);

  const handleTrain = async () => {
    setBusy(true);
    try {
      const res = await api.trainDL({
        target_column: target,
        epochs,
        hidden_dim: hiddenDim,
        learning_rate: 0.005,
      });
      setDlData(res);
      await onRefresh();
      notify(`Trained ${res.engine} Neural Network (${res.parameter_count} params)!`);
    } catch (err: any) {
      notify(err.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="glass-card rounded-2xl p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-xl font-bold text-white">PyTorch Deep Learning Studio</h2>
            <p className="text-xs text-slate-400">
              Multi-Layer Perceptron with LayerNorm, GELU Activations, Dropout & AdamW Optimization
            </p>
          </div>
          <span className="flex items-center gap-1.5 rounded-full border border-violet-500/40 bg-violet-500/15 px-3 py-1 text-xs font-semibold text-violet-300">
            <Cpu className="h-3.5 w-3.5" /> {dlData?.engine || "PyTorch"} · {dlData?.parameter_count?.toLocaleString() || 0} params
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
            <label className="mb-1 block text-xs text-slate-400">Epochs ({epochs})</label>
            <input
              type="range"
              min={10}
              max={80}
              step={5}
              value={epochs}
              onChange={(e) => setEpochs(Number(e.target.value))}
              className="mt-2 w-full accent-violet-400"
            />
          </div>
          <div>
            <label className="mb-1 block text-xs text-slate-400">Hidden Units ({hiddenDim})</label>
            <input
              type="range"
              min={24}
              max={128}
              step={16}
              value={hiddenDim}
              onChange={(e) => setHiddenDim(Number(e.target.value))}
              className="mt-2 w-full accent-cyan-400"
            />
          </div>
          <div className="flex items-end">
            <button
              onClick={handleTrain}
              disabled={busy}
              className="shimmer-btn flex w-full items-center justify-center gap-2 rounded-xl px-4 py-2.5 text-sm font-semibold text-white"
            >
              <Play className="h-4 w-4" /> {busy ? "Training Epochs..." : "Train Neural Network"}
            </button>
          </div>
        </div>

        {dlData?.metrics && (
          <div className="mt-4 grid grid-cols-3 gap-3">
            {Object.entries(dlData.metrics).map(([k, v]) => (
              <motion.div
                key={k}
                initial={{ opacity: 0, y: 6 }}
                animate={{ opacity: 1, y: 0 }}
                className="rounded-xl border border-violet-500/25 bg-slate-900/75 p-3"
              >
                <div className="text-[11px] uppercase text-slate-400">{k.replace(/_/g, " ")}</div>
                <div className="mt-1 text-lg font-bold text-violet-300">{String(v)}</div>
              </motion.div>
            ))}
          </div>
        )}
      </div>

      {/* Neural Network Topology + Loss Curve */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <div className="glass-card rounded-2xl p-5">
          <h3 className="mb-3 flex items-center gap-2 text-sm font-semibold text-white">
            <Sparkles className="h-4 w-4 text-cyan-400" /> Animated Network Architecture
          </h3>
          <NeuralNetVisualizer architecture={dlData?.architecture} isTraining={busy} />
        </div>

        <div className="glass-card rounded-2xl p-5">
          <h3 className="mb-1 text-sm font-semibold text-white">Epoch Training & Validation Curves</h3>
          <p className="mb-3 text-xs text-slate-400">Loss convergence & validation score trajectory</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={dlData?.history || []}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="epoch" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip contentStyle={{ backgroundColor: "#0b1124", borderRadius: "12px" }} />
                <Line type="monotone" dataKey="train_loss" name="Train Loss" stroke="#22d3ee" strokeWidth={2.2} dot={false} />
                <Line type="monotone" dataKey="val_loss" name="Val Loss" stroke="#f43f5e" strokeWidth={2.2} dot={false} />
                <Line type="monotone" dataKey="val_score" name="Val Score" stroke="#10b981" strokeWidth={2.2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
};
