import React, { useState } from "react";
import { motion } from "framer-motion";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { FileText, Sparkles, Tag, UploadCloud } from "lucide-react";
import { api } from "../api/client";

export const DocumentIntelligencePage: React.FC<{
  ragInventory: any;
  initialNlp: any;
  onRefresh: () => Promise<void>;
  notify: (msg: string) => void;
}> = ({ ragInventory, initialNlp, onRefresh, notify }) => {
  const [nlp, setNlp] = useState<any>(initialNlp);
  const [customText, setCustomText] = useState(
    "HMT Enterprise achieved 24.8% revenue growth across North America and India while expanding operating margins to 37.4%. Proactive RAG automation reduced support tickets by 28%."
  );
  const [busy, setBusy] = useState(false);

  const handleDocUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setBusy(true);
    try {
      const res = await api.uploadFile(file);
      if (res.nlp) setNlp(res.nlp);
      await onRefresh();
      notify(`Document '${file.name}' indexed into RAG & analyzed with NLP!`);
    } catch (err: any) {
      notify(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleAnalyzeText = async () => {
    if (!customText.trim()) return;
    setBusy(true);
    try {
      const res = await api.analyzeNLP(customText);
      setNlp(res);
      notify("NLP sentiment & entity extraction complete!");
    } catch (err: any) {
      notify(err.message);
    } finally {
      setBusy(false);
    }
  };

  const sentiment = nlp?.sentiment || {};
  const entities = nlp?.entities || {};
  const stats = nlp?.stats || {};

  return (
    <div className="space-y-6">
      <div className="glass-card rounded-2xl p-5">
        <div className="flex flex-col justify-between gap-4 md:flex-row md:items-center">
          <div>
            <h2 className="text-xl font-bold text-white">Document Intelligence & NLP Studio</h2>
            <p className="text-xs text-slate-400">
              PDF, Excel & CSV Extraction, Financial Sentiment Scoring, Entity Recognition & Summarization
            </p>
          </div>
          <label className="shimmer-btn flex cursor-pointer items-center gap-2 rounded-xl px-4 py-2.5 text-xs font-semibold text-white">
            <UploadCloud className="h-4 w-4" />
            {busy ? "Extracting..." : "Upload Document (PDF / Excel / CSV)"}
            <input type="file" accept=".pdf,.csv,.xlsx,.xls,.txt,.md" className="hidden" onChange={handleDocUpload} />
          </label>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-3">
          <div className="lg:col-span-2">
            <label className="mb-1 block text-xs text-slate-400">Analyze Custom Financial / Business Text</label>
            <textarea
              rows={3}
              value={customText}
              onChange={(e) => setCustomText(e.target.value)}
              className="w-full rounded-xl border border-slate-700 bg-slate-900/90 p-3 text-xs text-white focus:border-cyan-400 focus:outline-none"
            />
            <button
              onClick={handleAnalyzeText}
              disabled={busy}
              className="mt-2 flex items-center gap-2 rounded-xl bg-cyan-500/20 px-4 py-2 text-xs font-semibold text-cyan-300 hover:bg-cyan-500/30"
            >
              <Sparkles className="h-3.5 w-3.5" /> Run NLP Pipeline
            </button>
          </div>

          <div className="rounded-xl border border-cyan-500/20 bg-slate-900/75 p-4">
            <div className="text-xs text-slate-400">Sentiment Classification</div>
            <div className="mt-2 flex items-center justify-between">
              <span
                className={`text-2xl font-extrabold ${
                  sentiment.label === "Positive"
                    ? "text-emerald-400"
                    : sentiment.label === "Negative"
                    ? "text-rose-400"
                    : "text-amber-300"
                }`}
              >
                {sentiment.label || "Neutral"}
              </span>
              <span className="rounded-full bg-slate-800 px-2.5 py-1 text-xs text-cyan-300">
                Conf: {((sentiment.confidence || 0) * 100).toFixed(1)}%
              </span>
            </div>
            <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-slate-800">
              <motion.div
                initial={{ width: 0 }}
                animate={{ width: `${Math.min(100, Math.max(5, ((sentiment.polarity || 0) + 1) * 50))}%` }}
                transition={{ duration: 0.7 }}
                className="h-full bg-gradient-to-r from-rose-500 via-amber-400 to-emerald-400"
              />
            </div>
            <div className="mt-2 flex justify-between text-[11px] text-slate-400">
              <span>Words: {stats.words || 0}</span>
              <span>Polarity: {sentiment.polarity ?? 0}</span>
            </div>
          </div>
        </div>
      </div>

      {/* Extractive Summary & Entities */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <div className="glass-card rounded-2xl p-5">
          <h3 className="mb-2 flex items-center gap-2 text-sm font-semibold text-white">
            <FileText className="h-4 w-4 text-cyan-400" /> AI Extractive Summary
          </h3>
          <p className="rounded-xl bg-slate-900/70 p-4 text-xs leading-relaxed text-slate-200">
            {nlp?.summary || "Upload a PDF or run NLP analysis to generate a structured summary."}
          </p>

          <h4 className="mb-2 mt-4 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
            <Tag className="h-3.5 w-3.5 text-violet-400" /> Extracted Entities & Financial Signals
          </h4>
          <div className="flex flex-wrap gap-2">
            {(entities.percentages || []).map((p: string) => (
              <span key={p} className="rounded-full bg-emerald-500/15 px-2.5 py-1 text-xs font-semibold text-emerald-300">
                {p}
              </span>
            ))}
            {(entities.financial_figures || []).map((f: string) => (
              <span key={f} className="rounded-full bg-cyan-500/15 px-2.5 py-1 text-xs font-semibold text-cyan-300">
                {f}
              </span>
            ))}
            {(entities.key_entities || []).slice(0, 8).map((e: string) => (
              <span key={e} className="rounded-full bg-violet-500/15 px-2.5 py-1 text-xs text-violet-300">
                {e}
              </span>
            ))}
          </div>
        </div>

        <div className="glass-card rounded-2xl p-5">
          <h3 className="mb-3 text-sm font-semibold text-white">Top Keyword Frequency</h3>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={entities.top_keywords || []}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="term" stroke="#94a3b8" fontSize={10} />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip contentStyle={{ backgroundColor: "#0b1124", borderRadius: "12px" }} />
                <Bar dataKey="count" fill="#38bdf8" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Indexed Vector Documents */}
      <div className="glass-card rounded-2xl p-5">
        <div className="mb-3 flex items-center justify-between">
          <h3 className="text-sm font-semibold text-white">Indexed Knowledge Base Documents</h3>
          <span className="text-xs text-cyan-300">
            {ragInventory?.total_documents || 0} docs · {ragInventory?.total_chunks || 0} chunks ({ragInventory?.vector_backend})
          </span>
        </div>
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-3">
          {(ragInventory?.documents || []).map((doc: any) => (
            <div key={doc.source_name} className="rounded-xl border border-slate-700/60 bg-slate-900/70 p-3.5 text-xs">
              <div className="flex items-center justify-between">
                <span className="truncate font-semibold text-white">{doc.source_name}</span>
                <span className="rounded bg-cyan-500/15 px-2 py-0.5 text-[10px] uppercase text-cyan-300">
                  {doc.file_type}
                </span>
              </div>
              <div className="mt-1 text-slate-400">
                {doc.chunk_count} chunks · {doc.total_chars?.toLocaleString()} chars
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
