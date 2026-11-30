import React, { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Activity, KeyRound, Save, ShieldCheck } from "lucide-react";
import { api } from "../api/client";
import { QualityRing } from "../components/AnimatedPrimitives";

export const ModelPerformancePage: React.FC<{ notify: (msg: string) => void }> = ({ notify }) => {
  const [report, setReport] = useState<any>(null);

  useEffect(() => {
    api.getEvaluation().then(setReport).catch((e) => notify(e.message));
  }, []);

  const ml = report?.ml_details;
  const cm = ml?.confusion_matrix || [];
  const labels = ml?.class_labels || [];

  return (
    <div className="space-y-6">
      <div className="glass-card rounded-2xl p-5">
        <h2 className="text-xl font-bold text-white">Model Performance & Evaluation Engine</h2>
        <p className="text-xs text-slate-400">
          Unified evaluation across Data Quality, Scikit-Learn ML, PyTorch Deep Learning & RAG Grounding
        </p>

        <div className="mt-6 grid grid-cols-2 gap-4 md:grid-cols-4">
          <div className="flex justify-center">
            <QualityRing score={report?.enterprise_ai_readiness || 0} label="AI Readiness" color="#22d3ee" />
          </div>
          <div className="flex justify-center">
            <QualityRing score={report?.ml_score || 0} label="ML Score" color="#a78bfa" />
          </div>
          <div className="flex justify-center">
            <QualityRing score={report?.dl_score || 0} label="PyTorch DL" color="#10b981" />
          </div>
          <div className="flex justify-center">
            <QualityRing score={report?.rag_grounding_score || 0} label="RAG Ground" color="#f59e0b" />
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <div className="glass-card rounded-2xl p-5">
          <h3 className="mb-3 flex items-center gap-2 text-sm font-semibold text-white">
            <Activity className="h-4 w-4 text-cyan-400" /> ML vs Deep Learning Benchmark
          </h3>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={report?.model_comparison || []}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="model" stroke="#94a3b8" fontSize={11} />
                <YAxis domain={[0, 100]} stroke="#94a3b8" fontSize={11} />
                <Tooltip contentStyle={{ backgroundColor: "#0b1124", borderRadius: "12px" }} />
                <Bar dataKey="primary_score" name="Score (%)" fill="#22d3ee" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="glass-card rounded-2xl p-5">
          <h3 className="mb-3 flex items-center gap-2 text-sm font-semibold text-white">
            <ShieldCheck className="h-4 w-4 text-emerald-400" /> Classification Confusion Matrix
          </h3>
          {cm.length > 0 ? (
            <div className="overflow-x-auto">
              <table className="w-full text-center text-xs">
                <thead>
                  <tr className="text-slate-400">
                    <th className="p-2 text-left">Actual \ Pred</th>
                    {labels.map((l: string) => (
                      <th key={l} className="p-2">Pred: {l}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {cm.map((row: number[], ri: number) => (
                    <tr key={ri}>
                      <td className="p-2 text-left font-semibold text-cyan-300">Actual: {labels[ri]}</td>
                      {row.map((val: number, ci: number) => (
                        <td key={ci} className="p-1.5">
                          <div
                            className={`rounded-lg py-3 font-mono text-sm font-bold ${
                              ri === ci
                                ? "border border-emerald-500/40 bg-emerald-500/20 text-emerald-300"
                                : "border border-rose-500/30 bg-rose-500/10 text-rose-300"
                            }`}
                          >
                            {val}
                          </div>
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="text-xs text-slate-400">Train a classification model to view its confusion matrix.</p>
          )}
        </div>
      </div>

      {/* RAG & Agent Audit Logs */}
      <div className="glass-card rounded-2xl p-5">
        <h3 className="mb-3 text-sm font-semibold text-white">Recent RAG & Agent Grounding Evaluations</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 text-slate-400">
              <tr>
                <th className="py-2 pr-4">Query</th>
                <th className="py-2 pr-4">Grounding</th>
                <th className="py-2 pr-4">Avg Similarity</th>
                <th className="py-2 pr-4">Citations</th>
                <th className="py-2 pr-4">Latency</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {(report?.rag_eval_history || []).map((item: any, idx: number) => (
                <tr key={idx}>
                  <td className="max-w-md truncate py-2 pr-4 text-slate-200">{item.query}</td>
                  <td className="py-2 pr-4 font-semibold text-emerald-400">
                    {(item.grounding_score * 100).toFixed(1)}%
                  </td>
                  <td className="py-2 pr-4 text-cyan-300">{item.rag_avg_similarity}</td>
                  <td className="py-2 pr-4 text-slate-300">{item.citations_used}</td>
                  <td className="py-2 pr-4 font-mono text-slate-400">{item.latency_ms} ms</td>
                </tr>
              ))}
              {(!report?.rag_eval_history || report.rag_eval_history.length === 0) && (
                <tr>
                  <td colSpan={5} className="py-4 text-center text-slate-400">
                    Run a query in AI Chatbot or AI Agent to log live RAG evaluation telemetry.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};

export const SettingsPage: React.FC<{
  onRefresh: () => Promise<void>;
  notify: (msg: string) => void;
}> = ({ onRefresh, notify }) => {
  const [form, setForm] = useState({
    openai_api_key: "",
    openai_model: "gpt-4o-mini",
    openai_base_url: "https://api.openai.com/v1",
    vector_db_backend: "auto",
  });
  const [status, setStatus] = useState<any>(null);

  useEffect(() => {
    api.getSettings().then((s) => {
      setStatus(s);
      setForm((prev) => ({
        ...prev,
        openai_model: s.openai_model || "gpt-4o-mini",
        openai_base_url: s.openai_base_url || "https://api.openai.com/v1",
        vector_db_backend: s.vector_db_backend || "auto",
      }));
    });
  }, []);

  const handleSave = async () => {
    try {
      const payload: any = {
        openai_model: form.openai_model,
        openai_base_url: form.openai_base_url,
        vector_db_backend: form.vector_db_backend,
      };
      if (form.openai_api_key.trim()) {
        payload.openai_api_key = form.openai_api_key.trim();
      }
      const res = await api.updateSettings(payload);
      setStatus(res.settings);
      await onRefresh();
      notify("Platform settings saved & applied live!");
    } catch (err: any) {
      notify(err.message);
    }
  };

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <div className="glass-card rounded-2xl p-6">
        <div className="mb-4 flex items-center gap-2">
          <KeyRound className="h-5 w-5 text-cyan-400" />
          <div>
            <h2 className="text-xl font-bold text-white">Platform & LLM Settings</h2>
            <p className="text-xs text-slate-400">
              Platform runs 100% locally in Intelligent Analytical Mode by default; add an OpenAI key to enable GPT-4o LangChain calls.
            </p>
          </div>
        </div>

        <div className="space-y-4">
          <div>
            <label className="mb-1 block text-xs text-slate-400">
              OpenAI API Key {status?.openai_configured ? `(Configured: ${status.openai_key_masked})` : "(Optional)"}
            </label>
            <input
              type="password"
              value={form.openai_api_key}
              onChange={(e) => setForm({ ...form, openai_api_key: e.target.value })}
              placeholder="sk-..."
              className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3.5 py-2.5 text-sm text-white"
            />
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div>
              <label className="mb-1 block text-xs text-slate-400">LLM Model</label>
              <input
                value={form.openai_model}
                onChange={(e) => setForm({ ...form, openai_model: e.target.value })}
                className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3.5 py-2.5 text-sm text-white"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs text-slate-400">Vector Database Backend</label>
              <select
                value={form.vector_db_backend}
                onChange={(e) => setForm({ ...form, vector_db_backend: e.target.value })}
                className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3.5 py-2.5 text-sm text-white"
              >
                <option value="auto">Auto (FAISS IndexFlatIP)</option>
                <option value="local">NumPy Cosine Vector Store</option>
              </select>
            </div>
          </div>

          <div>
            <label className="mb-1 block text-xs text-slate-400">OpenAI-Compatible Base URL</label>
            <input
              value={form.openai_base_url}
              onChange={(e) => setForm({ ...form, openai_base_url: e.target.value })}
              className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3.5 py-2.5 text-sm text-white"
            />
          </div>

          <button
            onClick={handleSave}
            className="shimmer-btn flex items-center gap-2 rounded-xl px-5 py-2.5 text-sm font-semibold text-white"
          >
            <Save className="h-4 w-4" /> Save Configuration
          </button>
        </div>
      </div>
    </div>
  );
};
